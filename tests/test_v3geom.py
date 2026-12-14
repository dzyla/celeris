# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D viewer tools' arithmetic (web/v3geom.js, run with node): file voxels <-> the viewer's box units for any crop
and load size, the projection against volume.js's ray (the shader's ro + t rd passes through the point at the pixel
it is drawn at), distance and angle, the histogram's same-volume level and sigma levels, the rock, the video size and
the WebM file's structure. The page itself is checked in a browser (scripts/dashboard_layout.py --open-3d)."""
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "v3geom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = v3geom, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_voxels_and_box_round_trip():
    """A file voxel is at the same box point whatever the load size: the payload's shape changes, its crop (file
    voxels) does not; the round trip is exact; the crop's corners are the box's faces (voxel centres at i)."""
    crop_start, crop_size = [10, 20, 30], [100, 120, 80]          # z, y, x in file voxels
    heads = [dict(shape=[s * 100 // 120, s, s * 80 // 120], crop_start=crop_start, crop_size=crop_size) for s in (96, 160, 256, 384)]
    vox = [[40.0, 75.0, 33.0], [30 - 0.5, 20 - 0.5, 10 - 0.5], [109.5, 139.5, 109.5]]
    got = run("return D.heads.map(h => D.vox.map(v => { const p = G.voxToBox(v, h); return [p, G.boxToVox(p, h)]; }));", dict(heads=heads, vox=vox))
    for per_head in got:
        for (p, back), v in zip(per_head, vox):
            assert np.allclose(back, v, atol=1e-9)
    # the same box point at every size (up to the payload shape's rounding of the aspect)
    assert all(np.allclose(g[0][0], got[0][0][0], atol=0.01) for g in got)
    # the crop's low corner is the box's low face, its high corner the high face: ext = shape (x, y, z) / max
    p_lo, p_hi = got[-1][1][0], got[-1][2][0]
    sh = heads[-1]["shape"]
    ext = [sh[2] / max(sh), sh[1] / max(sh), sh[0] / max(sh)]
    assert np.allclose(p_lo, [-e / 2 for e in ext]) and np.allclose(p_hi, [e / 2 for e in ext])


def _mat3_from_quat(q):
    x, y, z, w = q
    return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
            2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
            2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]


def test_projection_is_on_the_ray():
    """volume.js: ro = ctr + R (-pan, dist), rd = R (u aspect, v, -1.8) (R column-major); a point projected to the
    pixel (x, y) lies on that pixel's ray, in a full canvas and in a side-by-side tile."""
    rng = np.random.default_rng(1)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    cam = dict(rot=_mat3_from_quat(q.tolist()), dist=2.3, pan=[0.07, -0.04], ctr=[0.02, -0.01, 0.03])
    pts = rng.uniform(-0.4, 0.4, (6, 3)).tolist()
    rects = [dict(x=0, y=0, w=640, h=480), dict(x=320, y=0, w=320, h=480)]
    got = run("return D.rects.map(r => D.pts.map(p => G.project(D.cam, p, r)));", dict(cam=cam, pts=pts, rects=rects))
    R = np.array(cam["rot"]).reshape(3, 3).T           # column-major -> R[i, j]
    ro = np.array(cam["ctr"]) + R @ np.array([-cam["pan"][0], -cam["pan"][1], cam["dist"]])
    for r, per in zip(rects, got):
        for p, s in zip(pts, per):
            assert s["front"]
            u = (s["x"] - r["x"]) / r["w"] * 2 - 1
            v = 1 - (s["y"] - r["y"]) / r["h"] * 2
            rd = R @ np.array([u * r["w"] / r["h"], v, -1.8])
            d = np.array(p) - ro
            assert np.linalg.norm(np.cross(d, rd)) / (np.linalg.norm(d) * np.linalg.norm(rd)) < 1e-9
            assert d @ rd > 0
    # behind the eye: not drawn
    behind = (ro + (ro - np.array(cam["ctr"]))).tolist()
    assert not run("return G.project(D.cam, D.p, {x: 0, y: 0, w: 10, h: 10});", dict(cam=cam, p=behind))["front"]


def test_distance_angle():
    got = run("return [G.distance([0, 0, 0], [3, 4, 12]), G.angle([1, 0, 0], [0, 0, 0], [0, 2, 0]), G.angle([1, 0, 0], [0, 0, 0], [-1, 1e-12, 0]),"
              " G.angle([1, 1, 0], [0, 0, 0], [1, 1, 0]), G.angle([0, 0, 0], [0, 0, 0], [1, 0, 0])];")
    assert got[0] == 13 and abs(got[1] - 90) < 1e-9 and abs(got[2] - 180) < 1e-6 and abs(got[3]) < 1e-5 and got[4] is None


def test_level_for_volume():
    """The level whose voxels at or above it make a volume: against counting the 8-bit values directly."""
    rng = np.random.default_rng(2)
    vals = np.clip(rng.normal(60, 40, 40000), 0, 255).astype(np.uint8)
    head = dict(min=-1.0, max=4.0, apix=2.0)
    got = run("""const h = G.histogram(D.b); const out = {hist: h, lv: D.vols.map(v => G.levelForVolume(h, D.head, v))};
                 out.two = G.histogram([1, 9, 2, 9, 3, 9], 2, 1); return out;""",
              dict(b=vals.tolist(), head=head, vols=[1000 * 8.0, 5000 * 8.0, 1e9]))
    assert got["hist"] == np.bincount(vals, minlength=256).tolist()
    assert got["two"][9] == 3 and sum(got["two"]) == 3
    for lv, n in zip(got["lv"][:2], (1000, 5000)):
        b = (lv - head["min"]) / (head["max"] - head["min"]) * 255
        above = int((vals >= math.ceil(b - 1e-9)).sum())
        assert abs(above - n) <= np.bincount(vals, minlength=256)[int(b)]   # within the bin it falls in
    assert got["lv"][2] is None


def test_sigma_levels():
    got = run("return [G.sigmaLevels({noise: {mean: 0.1, sd: 0.5}}), G.sigmaLevels({levels: {'3σ': 1.0, '5σ': 2.0}}),"
              " G.sigmaLevels({levels: {'10%': 1}}), G.sigmaLevels({noise: {mean: 0, sd: 0}})];")
    assert [round(s["v"], 9) for s in got[0]] == [0.6, 1.6, 2.6] and [s["label"] for s in got[0]] == ["1σ", "3σ", "5σ"]
    assert [round(s["v"], 9) for s in got[1]] == [0.0, 1.0, 2.0]
    assert got[2] == [] and got[3] == []


def test_rock_and_video_size():
    """The rock's peak angular speed is `speed` (amp sin(t s / amp): derivative s at t = 0) and it stays in +-amp; the
    video keeps the view's aspect with even sides."""
    got = run("const a = [], dt = 1e-4; for (let t = 0; t < 20; t += 0.01) a.push(G.rockAngle(t, 15, 30));"
              " return {a, d0: (G.rockAngle(dt, 15, 30) - G.rockAngle(0, 15, 30)) / dt,"
              " sizes: [G.videoSize(563, 480, 720), G.videoSize(480, 900, 1080), G.videoSize(101, 99, 480)]};")
    assert max(got["a"]) <= 15 + 1e-9 and min(got["a"]) >= -15 - 1e-9 and max(got["a"]) > 14.9
    assert abs(got["d0"] - 30) < 1e-3
    for (w, h), (a, b, L) in zip(got["sizes"], [(563, 480, 720), (480, 900, 1080), (101, 99, 480)]):
        assert w % 2 == 0 and h % 2 == 0 and max(w, h) == L and abs(w / h - a / b) < 0.01


def test_quaternions():
    """qaxis / qmul as volume.js's: a quarter turn about y twice is a half turn."""
    got = run("const q = G.qaxis([0, 1, 0], Math.PI / 2); return [G.qmul(q, q), G.qmul(q, [0, 0, 0, 1])];")
    assert np.allclose(got[0], [0, 1, 0, 0], atol=1e-12) and np.allclose(got[1], [0, math.sin(math.pi / 4), 0, math.cos(math.pi / 4)])


def test_webm_structure():
    """EBML header, a Segment with Info, Tracks (one VP8 video track of the given size) and a Cluster per key frame,
    each frame a SimpleBlock of track 1 at its time relative to the cluster; the walk of the file covers it exactly."""
    frames = [dict(data=[i % 256] * (10 + i), key=(i % 30 == 0), ts=i * 1000 / 30) for i in range(75)]
    got = run("""const f = D.frames.map(x => ({data: new Uint8Array(x.data), key: x.key, ts: x.ts}));
                 const b = G.webm(f, {width: 480, height: 410, codec: 'vp8', fps: 30});
                 const w = G.ebmlWalk(b);
                 const blocks = w.filter(e => e.id === 'a3').map(e => [b[e.at], (b[e.at + 1] << 8) | b[e.at + 2], b[e.at + 3], e.size, b[e.at + 4]]);
                 const ints = id => w.filter(e => e.id === id).map(e => { let v = 0; for (let i = 0; i < e.size; i++) v = v * 256 + b[e.at + i]; return v; });
                 const top = w.filter(e => e.id === '1a45dfa3' || e.id === '18538067');
                 return {n: b.length, top: top.map(e => [e.id, e.at + e.size]), blocks, w: ints('b0'), h: ints('ba'), times: ints('e7'),
                         codec: w.filter(e => e.id === '86').map(e => String.fromCharCode(...b.slice(e.at, e.at + e.size)))};""",
              dict(frames=frames))
    assert [t[0] for t in got["top"]] == ["1a45dfa3", "18538067"] and got["top"][-1][1] == got["n"]
    assert got["w"] == [480] and got["h"] == [410] and got["codec"] == ["V_VP8"]
    assert got["times"] == [0, 1000, 2000]                  # a cluster per key frame (every 30th)
    assert len(got["blocks"]) == 75
    for i, (track, rel, flags, size, first) in enumerate(got["blocks"]):
        ts = round(i * 1000 / 30)
        assert track == 0x81 and rel == ts - (i // 30) * 1000 and flags == (0x80 if i % 30 == 0 else 0)
        assert size == 4 + 10 + i and first == i % 256


def test_trace_badge_stops_its_clock_when_done():
    """The Studio's path-tracing badge: while tracing, samples so far, seconds and the time left;
    once the target is reached 'path traced: N samples in T s' with T the trace's own time, not counting on while the
    view rests; a new trace (fewer samples: the view moved) or another phase starts the clock again."""
    got = run("""
      const c = {}, b = (ph, n, t, s) => G.traceBadge(c, ph, n, t, 1000 * s);
      return [b('prep', 0, 1, 0), b('prep', 0, 1, 3), b('trace', 0, 128, 3), b('trace', 64, 128, 23), b('trace', 128, 128, 43),
              b('trace', 128, 128, 44), b('trace', 128, 128, 200), b('trace', 2, 128, 201), b('trace', 128, 128, 230),
              b('export', 10, 20, 231), b('export', 20, 20, 241), b('export', 20, 20, 300)];""")
    texts = [g["text"] for g in got]
    assert texts[1] == "preparing the path tracer… 3 s" and got[1]["spin"]
    assert texts[3] == "path tracing 64 / 128 · 20 s · about 20 s left" and got[3]["spin"]
    assert texts[4] == texts[5] == texts[6] == "path traced: 128 samples in 40 s", texts
    assert not got[4]["spin"] and not got[6]["spin"]
    assert texts[7].startswith("path tracing 2 / 128 · 0 s")
    assert texts[8] == "path traced: 128 samples in 29 s"
    assert texts[10] == texts[11] == "exporting 20 / 20 · 10 s"


def test_mask_style_parsing():
    """The mask's look: defaults are the shell as it was (level 0.5, the old orange, opacity 0.5); values are clamped,
    strings from localStorage read as numbers, bad colours / styles keep the base's, short hex colours expand."""
    got = run("""return [G.maskStyle(), G.maskStyle({level: '0.3', color: '#ABCDEF', style: 'Outline', opacity: '0.8'}),
                         G.maskStyle({level: 5, opacity: -1, color: 'red', style: 'cloud'}), G.maskStyle({level: 0, color: '#f80'}),
                         G.maskStyle({level: '', opacity: true}, {level: 0.2, color: '#000000', style: 'surface', opacity: 0.9}), G.MASK_STYLES];""")
    assert got[0] == dict(level=0.5, color="#ffc759", style="shell", opacity=0.5)
    assert got[1] == dict(level=0.3, color="#abcdef", style="outline", opacity=0.8)
    assert got[2] == dict(level=0.99, color="#ffc759", style="shell", opacity=0.0)
    assert got[3]["level"] == 0.01 and got[3]["color"] == "#ff8800"
    assert got[4] == dict(level=0.2, color="#000000", style="surface", opacity=0.9)
    assert got[5] == ["shell", "outline", "surface"]
    # volume.js keeps its own copy of the rule (used when v3geom.js is not loaded): the same defaults and styles
    src = open(os.path.join(os.path.dirname(JS), "volume.js"), encoding="utf-8").read()
    assert "MASK_DEFAULT = Object.freeze({level: 0.5, color: '#ffc759', style: 'shell', opacity: 0.5})" in src
    assert "MASK_STYLES = ['shell', 'outline', 'surface']" in src


def test_mask_volume_at_level():
    """The volume inside a mask at a level, from its 8-bit payload's histogram: a soft-edged sphere's volume at level
    0.5 is the sphere at the edge's middle radius (to the grid's precision), it falls as the level rises, and a level
    exactly on a byte boundary counts the voxels at or above it (bins spread over [b, b + 1))."""
    n, r0, w, apix = 64, 18.0, 6.0, 1.7
    z, y, x = np.mgrid[:n, :n, :n] - (n - 1) / 2
    r = np.sqrt(x * x + y * y + z * z)
    m = np.clip((r0 + w / 2 - r) / w, 0, 1)                          # 1 inside r0 - w/2, 0 outside r0 + w/2, linear
    b = (np.clip(m, 0, 1) * 255).astype(np.uint8)                   # as gallery.volume_payload encodes a mask: truncated
    hist = np.bincount(b.ravel(), minlength=256).tolist()
    got = run("return [0.5, 0.2, 0.8].map(l => G.maskVolume(D.hist, l, D.apix)).concat([G.maskVolume([0, 0, 3, 5].concat(Array(252).fill(0)), 2 / 255, 1)]);",
              dict(hist=hist, apix=apix))
    v50, v20, v80, edge = got
    true50 = 4 / 3 * math.pi * r0 ** 3 * apix ** 3
    assert abs(v50 / true50 - 1) < 0.02
    assert v20 > v50 > v80
    assert abs(v20 / (4 / 3 * math.pi * (r0 + 0.3 * w) ** 3 * apix ** 3) - 1) < 0.03
    assert edge == 8                                                  # bytes 2 and 3: all of bin 2 counts at level 2 / 255


def test_mask_range_and_fitted_level():
    """The levels a mask can show: from its lowest to its highest byte (the drawn field is trilinear between bytes), at
    least 0.01 and at most 0.99; a mask of two values is hard. A level outside the range is fitted: 0.5 when that is
    inside, else the middle; one inside stays (a remembered 0.95 on a mask whose top is 0.80 drew nothing)."""
    def hist(values):
        h = [0] * 256
        for v in values:
            h[v] += 1
        return h
    soft, top80, binary, raised = hist(range(256)), hist(range(205)), hist([0] * 50 + [255] * 9), hist(range(60, 120))
    got = run("""return D.h.map(h => G.maskRange(h)).concat([[G.maskFitLevel(0.95, G.maskRange(D.h[1])), G.maskFitLevel(0.3, G.maskRange(D.h[1])),
                     G.maskFitLevel(0.95, G.maskRange(D.h[3])), G.maskFitLevel(0.6, G.maskRange(D.h[0])), G.maskFitLevel(0.5, G.maskRange(D.h[2]))]]);""",
              dict(h=[soft, top80, binary, raised]))
    assert got[0]["lo"] == 0.01 and got[0]["hi"] == 0.99 and not got[0]["hard"]
    assert got[1]["hi"] == 0.8 and abs(got[1]["max"] - 204 / 255) < 1e-9
    assert got[2]["hard"] and got[2]["lo"] == 0.01 and got[2]["hi"] == 0.99
    assert got[3]["lo"] == round(np.ceil(60 / 255 * 100) / 100, 2) and got[3]["hi"] == 0.46
    assert got[4] == [0.5, 0.3, round((got[3]["lo"] + 0.46) / 2, 2), 0.6, 0.5]
