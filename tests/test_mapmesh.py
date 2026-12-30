# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Coot's mesh for the model pages (web/mapmesh.js, run with node), in its two styles. 'triangles' (extract's default):
every edge of the isosurface's triangles, each once - a sphere's mesh is one closed triangulated surface (V - E +
triangles = 2, every edge on two triangles), the grid contours plus the polygons' diagonals (segments off the grid
planes), no line twice on a field full of saddles. 'grid': the map contoured on its grid planes (the chicken-wire cage:
every segment in one x, y or z grid plane, no diagonals; V - E + polygons = 2, every vertex on four segments). In both,
a torus has characteristic 0, every vertex lies on the level (to the linear interpolation's error), the sphere culling
and the sub-box's start in file voxels are applied, the clip sphere cuts the lines exactly on it and leaves out the
stray pieces it cuts off (pieces wholly inside are kept), and a 70^3 box of busy density takes tens of milliseconds at
most. Fine: 'grid' with planes 2 keeps the file's grid planes with smoother contours, 'triangles' the finer triangle
mesh. The page's setting: Automatic by default (triangles unless the drawn region is large, decided per map with a
margin, so it never switches back and forth), kept in the browser's mesh settings; volume.js's whole-map lines follow
it."""
import json
import os
import shutil
import subprocess

import pytest

import volumejs

JS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web", "mapmesh.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

PRE = """
const M = require(process.argv[1]);
function grid(n, f) { const d = new Float32Array(n * n * n); for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) d[(z * n + y) * n + x] = f(x, y, z); return d; }
const key = (a, b, c) => a.toFixed(4) + ',' + b.toFixed(4) + ',' + c.toFixed(4);
function topo(r) {
  const V = new Map(), E = new Set(); let dup = 0;
  for (let i = 0; i < r.n; i++) {
    const p = key(r.seg[6 * i], r.seg[6 * i + 1], r.seg[6 * i + 2]), q = key(r.seg[6 * i + 3], r.seg[6 * i + 4], r.seg[6 * i + 5]);
    V.set(p, (V.get(p) || 0) + 1); V.set(q, (V.get(q) || 0) + 1); const e = p < q ? p + '|' + q : q + '|' + p; if (E.has(e)) dup++; E.add(e);
  }
  const deg = {}; for (const d of V.values()) deg[d] = (deg[d] || 0) + 1;
  const F = r.style === 'grid' ? r.polygons : r.triangles;     // (the faces: the cage's cells, or the triangles)
  return {V: V.size, E: E.size, F, euler: V.size - E.size + F, dup, n: r.n, deg};
}
// segments that lie in no grid plane (start s, spacing h): both ends share no axis whose coordinate is on the grid
function offPlane(r, s = [0, 0, 0], h = 1) {
  let bad = 0;
  for (let i = 0; i < r.n; i++) {
    let on = false;
    for (let a = 0; a < 3; a++) {
      const u = (r.seg[6 * i + a] - s[a]) / h, w = (r.seg[6 * i + 3 + a] - s[a]) / h;
      if (Math.abs(u - Math.round(u)) < 1e-4 && Math.abs(w - u) < 1e-4) on = true;
    }
    if (!on) bad++;
  }
  return bad;
}
"""


def run(body):
    r = subprocess.run([NODE, "-e", PRE + f"process.stdout.write(JSON.stringify((() => {{ {body} }})()));", JS],
                       capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_sphere_is_closed_without_duplicates():
    t = run("""const n = 40, c = 19.3, r = M.extract(grid(n, (x, y, z) => 8.7 - Math.hypot(x - c, y - c - 0.4, z - c + 0.2)), [n, n, n], [0, 0, 0], 0, {style: 'grid'});
               return Object.assign(topo(r), {off: offPlane(r), tri: r.triangles});""")
    assert t["euler"] == 2 and t["dup"] == 0 and t["E"] == t["n"] and t["F"] > 500
    # the cage: every vertex (a crossing on a cell edge) on the four grid-plane faces around that edge, every segment in
    # a grid plane - no fan diagonals (a marching-cubes polygon of k vertices drew k - 3 of them)
    assert t["deg"] == {"4": t["V"]} and t["off"] == 0
    assert t["n"] == 2 * t["V"] and t["tri"] > t["F"]


def test_torus_and_saddles():
    # a torus (genus 1): characteristic 0; its inner ring passes saddle faces
    t = run("""const n = 48, c = 23.4; return topo(M.extract(grid(n, (x, y, z) => { const q = Math.hypot(x - c, y - c) - 12; return 4.2 - Math.hypot(q, z - c + 0.3); }),
             [n, n, n], [0, 0, 0], 0, {style: 'grid'}));""")
    assert t["euler"] == 0 and t["dup"] == 0 and t["deg"] == {"4": t["V"]}
    tt = run("""const n = 48, c = 23.4; return topo(M.extract(grid(n, (x, y, z) => { const q = Math.hypot(x - c, y - c) - 12; return 4.2 - Math.hypot(q, z - c + 0.3); }),
             [n, n, n], [0, 0, 0], 0));""")
    assert tt["euler"] == 0 and tt["dup"] == 0 and 2 * tt["E"] == 3 * tt["F"]
    # every cube configuration with a crossing has polygons (its face segments closed into cycles) and only face segments
    # (and every pairing of its saddle faces - tableOf(cfg, join): each crossing edge on exactly two face segments)
    bad = run("""let bad = 0, n = 0; for (let cfg = 1; cfg < 255; cfg++) { const amb = M.TABLE[cfg].amb; for (let j = amb; ; j = (j - 1) & amb) { const T = M.tableOf(cfg, j); n++;
                   const k2 = {}; for (let k = 0; k < T.seg.length; k += 3) for (const e of [T.seg[k], T.seg[k + 1]]) k2[e] = (k2[e] || 0) + 1;
                   for (const [, a, b] of T.hi) for (const e of [a, b]) k2[e] = (k2[e] || 0) + 1;
                   if (!(T.poly > 0 && T.tri >= T.poly) || T.seg.length % 3 || T.seg.some((v, k) => k % 3 === 2 && v % 2) || Object.values(k2).some(v => v !== 2)
                       || T.cyc.reduce((a, c) => a + c.length - 2, 0) + (T.poly - T.cyc.length) !== T.tri || T.cyc.some(c => c.length < 4)) bad++;
                   if (!j) break; } } return [bad, n];""")
    assert bad[0] == 0 and bad[1] > 256


def test_vertices_on_the_level_and_in_file_voxels():
    # a linear ramp along x: every vertex at x = level exactly; the start offsets the vertices into file voxels
    for style in ("triangles", "grid"):
        out = run(f"""const n = 12, d = grid(n, (x, y, z) => x + 0.1 * y), r = M.extract(d, [n, n, n], [5, 6, 7], 4.35, {{style: '{style}'}});
                     let err = 0; for (let i = 0; i < 2 * r.n; i++) {{ const x = r.seg[3 * i] - 7, y = r.seg[3 * i + 1] - 6; err = Math.max(err, Math.abs(x + 0.1 * y - 4.35)); }}
                     let zmin = 1e9; for (let i = 0; i < 2 * r.n; i++) zmin = Math.min(zmin, r.seg[3 * i + 2]);
                     return {{err, n: r.n, zmin}};""")
        assert out["n"] > 0 and out["err"] < 1e-5 and out["zmin"] >= 5, style


def test_sphere_culling():
    # cells outside the given sphere (file voxels) are left out
    out = run("""const n = 40, d = grid(n, (x, y, z) => Math.sin(0.5 * x) + Math.cos(0.43 * y) + Math.sin(0.37 * z));
                 const all = M.extract(d, [n, n, n], [0, 0, 0], 0.3), C = [20, 20, 20], R = 8;
                 const cut = M.extract(d, [n, n, n], [0, 0, 0], 0.3, {centre: C, radius: R});
                 let far = 0; for (let i = 0; i < 2 * cut.n; i++) far = Math.max(far, Math.hypot(cut.seg[3 * i] - 20, cut.seg[3 * i + 1] - 20, cut.seg[3 * i + 2] - 20));
                 return {all: all.n, cut: cut.n, far};""")
    assert 0 < out["cut"] < out["all"] / 4 and out["far"] < 8 + 0.9 + 1.8


def test_speed():
    for style, least in (("grid", 60000), ("triangles", 200000)):
        out = run(f"""const m = 70, d = grid(m, (x, y, z) => Math.sin(x * 0.5) * Math.cos(y * 0.43) + Math.sin(z * 0.37 + x * 0.1));
                     M.extract(d, [m, m, m], [0, 0, 0], 0.3, {{style: '{style}'}}); const t = [];
                     let r; for (let k = 0; k < 3; k++) {{ r = M.extract(d, [m, m, m], [0, 0, 0], 0.3 + 0.01 * k, {{style: '{style}'}}); t.push(r.ms); }}
                     t.sort((a, b) => a - b); return {{ms: t[1], n: r.n}};""")
        assert out["n"] > least and out["ms"] < 400, (style, out)   # ~15-30 ms here; generous for a loaded CI runner


def test_half_voxel_sampling():
    # refine2 keeps the file's values at the even points and is exact for a cubic along each axis inside the box; the
    # mesh of the fine grid (step 0.5) lies in the same file voxels: a sphere's vertices at its radius, closer than the
    # coarse mesh's (the linear interpolation's error halves), still one closed surface
    out = run("""const n = 10, f = (x, y, z) => 0.01 * x * x * x - 0.2 * y * y + z, d = grid(n, f), r = M.refine2(d, [n, n, n]);
                 const m = 2 * n - 1; let keep = 0, mid = 0;
                 for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) keep = Math.max(keep, Math.abs(r.data[(2 * z * m + 2 * y) * m + 2 * x] - d[(z * n + y) * n + x]));
                 for (let z = 2; z < m - 3; z++) for (let y = 2; y < m - 3; y++) for (let x = 2; x < m - 3; x++) mid = Math.max(mid, Math.abs(r.data[(z * m + y) * m + x] - f(x / 2, y / 2, z / 2)));
                 return {size: r.size, keep, mid};""")
    assert out["size"] == [19, 19, 19] and out["keep"] < 1e-6 and out["mid"] < 1e-4
    sph = run("""const n = 30, c = 14.3, R = 6.2, f = (x, y, z) => R - Math.hypot(x - c, y - c, z - c), d = grid(n, f);
                 const err = r => { let e = 0; for (let i = 0; i < 2 * r.n; i++) e = Math.max(e, Math.abs(Math.hypot(r.seg[3 * i] - 3 - c, r.seg[3 * i + 1] - 2 - c, r.seg[3 * i + 2] - 1 - c) - R)); return e; };
                 const a = M.extract(d, [n, n, n], [1, 2, 3], 0, {style: 'grid'}), g = M.refine2(d, [n, n, n]), b = M.extract(g.data, g.size, [1, 2, 3], 0, {step: 0.5, style: 'grid'});
                 return {coarse: err(a), fine: err(b), na: a.n, nb: b.n, t: topo(b)};""")
    assert sph["fine"] < sph["coarse"] and sph["fine"] < 0.02 and sph["nb"] > 3 * sph["na"]
    assert sph["t"]["euler"] == 2 and sph["t"]["dup"] == 0


def test_fine_keeps_the_file_grid_planes():
    # Fine (refine2 + step 0.5 + planes 2): the contours lie on the file's grid planes only (the coarse cage's planes,
    # no finer cage), each traced over the half-voxel grid - closer to the level's true curve, about 2 x the coarse
    # mesh's segments (planes 1 on the fine grid: about 4 x), no duplicates
    out = run("""const n = 30, c = 14.3, R = 6.2, f = (x, y, z) => R - Math.hypot(x - c, y - c, z - c), d = grid(n, f), st = [1, 2, 3];
                 const err = r => { let e = 0; for (let i = 0; i < 2 * r.n; i++) e = Math.max(e, Math.abs(Math.hypot(r.seg[3 * i] - 3 - c, r.seg[3 * i + 1] - 2 - c, r.seg[3 * i + 2] - 1 - c) - R)); return e; };
                 const a = M.extract(d, [n, n, n], st, 0, {style: 'grid'}), g = M.refine2(d, [n, n, n]);
                 const b = M.extract(g.data, g.size, st, 0, {step: 0.5, planes: 2, style: 'grid'}), b1 = M.extract(g.data, g.size, st, 0, {step: 0.5, style: 'grid'});
                 // (triangles on the fine grid: the finer triangle mesh - planes is the grid style's alone)
                 const t = M.extract(g.data, g.size, st, 0, {step: 0.5}), t2 = M.extract(g.data, g.size, st, 0, {step: 0.5, planes: 2}), ta = M.extract(d, [n, n, n], st, 0);
                 return {na: a.n, nb: b.n, nb1: b1.n, offA: offPlane(a, [3, 2, 1]), offB: offPlane(b, [3, 2, 1]), offB1: offPlane(b1, [3, 2, 1]),
                         halfB1: offPlane(b1, [3, 2, 1], 0.5), ea: err(a), eb: err(b), dup: topo(b).dup, polyB: b.polygons, polyB1: b1.polygons,
                         nt: t.n, nt2: t2.n, nta: ta.n, et: err(t), tt: topo(t)};""")
    assert out["offA"] == 0 and out["offB"] == 0 and out["dup"] == 0
    assert out["offB1"] > 0 and out["halfB1"] == 0         # (planes 1 on the fine grid: also the half-voxel planes)
    assert 1.6 * out["na"] < out["nb"] < 2.5 * out["na"] and out["nb1"] > 3.4 * out["na"]
    assert out["eb"] < out["ea"] and out["eb"] < 0.02 and out["polyB"] == out["polyB1"]
    assert out["nt"] == out["nt2"] and 3.4 * out["nta"] < out["nt"] < 5 * out["nta"] and out["et"] < 0.02
    assert out["tt"]["euler"] == 2 and out["tt"]["dup"] == 0


@pytest.mark.parametrize("style", ["triangles", "grid"])
def test_clip_cuts_on_the_sphere_and_drops_stray_pieces(style):
    # three balls about a clip sphere (radius 7 about C): one wholly inside and small (kept: density in the zone), one
    # whose cap just reaches inside (cut off: a stray piece, left out), one the sphere cuts through its middle (kept, its
    # lines ending on the sphere); every end within the radius, the cut ends on it, each clipped line part of an unclipped one
    out = run("""const S = '""" + style + """', n = 44, C = [21.2, 20.7, 22.1], ball = (p, r) => (x, y, z) => r - Math.hypot(x - p[0], y - p[1], z - p[2]);
                 const A = [C[0] + 2.5, C[1], C[2]], B = [C[0], C[1] + 7 + 2.1 - 0.4, C[2]], D = [C[0], C[1], C[2] - 7];
                 const fs = [ball(A, 1.6), ball(B, 2.1), ball(D, 4.3)], d = grid(n, (x, y, z) => Math.max(...fs.map(f => f(x, y, z))));
                 const all = M.extract(d, [n, n, n], [0, 0, 0], 0, {style: S}), R = 7;
                 const keep = M.extract(d, [n, n, n], [0, 0, 0], 0, {style: S, clip: {centre: C, radius: R}});
                 const cut = M.extract(d, [n, n, n], [0, 0, 0], 0, {style: S, clip: {centre: C, radius: R, dust: 10}});
                 const near = (r, p, q) => { let c = 0; for (let i = 0; i < r.n; i++) { const m = [0, 1, 2].map(a => 0.5 * (r.seg[6 * i + a] + r.seg[6 * i + 3 + a])); if (Math.hypot(m[0] - p[0], m[1] - p[1], m[2] - p[2]) < q) c++; } return c; };
                 let far = 0, onS = 0; for (let i = 0; i < 2 * cut.n; i++) { const r = Math.hypot(cut.seg[3 * i] - C[0], cut.seg[3 * i + 1] - C[1], cut.seg[3 * i + 2] - C[2]); far = Math.max(far, r); if (Math.abs(r - R) < 1e-4) onS++; }
                 // each clipped segment on an unclipped one: its ends on the line through that segment, between its ends
                 let off = 0;
                 for (let i = 0; i < cut.n; i++) {
                   const p = [0, 1, 2].map(a => cut.seg[6 * i + a]), q = [0, 1, 2].map(a => cut.seg[6 * i + 3 + a]); let found = false;
                   for (let j = 0; j < all.n && !found; j++) {
                     const a = [0, 1, 2].map(k => all.seg[6 * j + k]), b = [0, 1, 2].map(k => all.seg[6 * j + 3 + k]), L = Math.hypot(...a.map((v, k) => b[k] - v));
                     const on = x => Math.abs(Math.hypot(...a.map((v, k) => x[k] - v)) + Math.hypot(...b.map((v, k) => x[k] - v)) - L) < 1e-4;
                     found = on(p) && on(q);
                   }
                   if (!found) off++;
                 }
                 return {all: all.n, keep: keep.n, cut: cut.n, dropped: cut.dropped, keepDropped: keep.dropped, far, onS, off, off2: offPlane(cut),
                         aIn: near(cut, A, 2.5), bKeep: near(keep, B, 3), bCut: near(cut, B, 3), dCut: near(cut, D, 5)};""")
    assert out["far"] <= 7 + 1e-4 and out["onS"] > 10 and out["off"] == 0
    assert out["off2"] == 0 if style == "grid" else out["off2"] > 0.2 * out["cut"]   # (triangles: the diagonals too)
    assert out["keepDropped"] == 0 and out["bKeep"] > 0                 # (no dust given: nothing left out)
    # (the stray pieces: the cap, and any arc of the cut ball that dips inside alone)
    assert out["dropped"] >= out["bKeep"] and out["bCut"] == 0 and out["keep"] - out["cut"] == out["dropped"]
    assert out["aIn"] > 20 and out["dCut"] > 50                         # the small ball inside and the cut ball kept


def test_clip_chords_pad_and_budget():
    # (1) a segment with both ends outside that passes through the sphere keeps its chord;
    # (2) pad: lines reach radius + pad, the stray pieces still judged by their line inside the radius; (3) maxSegments
    # counts only the segments kept (a clip rejecting candidates is not "over")
    out = run("""const d = new Float32Array(8); for (let c = 0; c < 8; c++) d[c] = (c & 1) ? 1 : -1;     // one cell, a plane x = 0.5
                 // the plane's contours: x = 0.5 on the y = 0 / 1 and z = 0 / 1 faces; a sphere about (0.5, 0.5, -0.05) of radius 0.3
                 // reaches the z = 0 face's segment (y 0..1) between its ends only
                 const c = M.extract(d, [2, 2, 2], [0, 0, 0], 0, {style: 'grid', clip: {centre: [0.5, 0.5, -0.05], radius: 0.3}});
                 const cd = M.extract(d, [2, 2, 2], [0, 0, 0], 0, {style: 'grid', clip: {centre: [0.5, 0.5, -0.05], radius: 0.3, dust: 0.5}});
                 const cd2 = M.extract(d, [2, 2, 2], [0, 0, 0], 0, {style: 'grid', clip: {centre: [0.5, 0.5, -0.05], radius: 0.3, dust: 2}});
                 const n = 40, C = [20.3, 19.6, 20.9], f = (x, y, z) => Math.sin(0.5 * x) + Math.cos(0.43 * y) + Math.sin(0.37 * z);
                 const g = grid(n, f), base = M.extract(g, [n, n, n], [0, 0, 0], 0.3, {clip: {centre: C, radius: 6}});
                 const padded = M.extract(g, [n, n, n], [0, 0, 0], 0.3, {clip: {centre: C, radius: 6, pad: 1.5}});
                 const far = r => { let m = 0; for (let i = 0; i < 2 * r.n; i++) m = Math.max(m, Math.hypot(r.seg[3 * i] - C[0], r.seg[3 * i + 1] - C[1], r.seg[3 * i + 2] - C[2])); return m; };
                 const capped = M.extract(g, [n, n, n], [0, 0, 0], 0.3, {clip: {centre: C, radius: 6}, maxSegments: base.n});
                 const under = M.extract(g, [n, n, n], [0, 0, 0], 0.3, {clip: {centre: C, radius: 6}, maxSegments: base.n - 1});
                 const len = r => r.n ? Math.hypot(r.seg[3] - r.seg[0], r.seg[4] - r.seg[1], r.seg[5] - r.seg[2]) : 0;
                 return {cn: c.n, clen: len(c), cdn: cd.n, cd2n: cd2.n, cd2drop: cd2.dropped, fb: far(base), fp: far(padded), nb: base.n, np: padded.n,
                         cap: [capped.n, !!capped.over], under: !!under.over};""")
    assert out["cn"] == 1 and abs(out["clen"] - 2 * (0.3 ** 2 - 0.05 ** 2) ** 0.5) < 1e-4
    assert out["cdn"] == 1 and out["cd2n"] == 0 and out["cd2drop"] == 1
    assert out["fb"] <= 6 + 1e-4 and 6.5 < out["fp"] <= 7.5 + 1e-4 and out["np"] > out["nb"]
    assert out["cap"] == [out["nb"], False] and out["under"]


def test_fine_grid_in_file_voxels():
    # a sampled map's sub-box (modelmaps.subbox sampling s: start in the map file's voxels, not whole, step 1 / s): the
    # mesh's vertices are in the file's voxels - a plane x = c of a linear field on a grid of step 1/3 starting at
    # 10.333 lies at x = c exactly (no extra offset, no scaling), and a sphere's vertices at its radius about its centre
    out = run("""const s = 3, h = 1 / s, st = [5 + 2 / 3, 7.5, 10 + 1 / 3], n = 40, c = 17.37, d = new Float32Array(n * n * n);
                 for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) d[(z * n + y) * n + x] = st[2] + h * x - c;
                 const r = M.extract(d, [n, n, n], st, 0, {step: h}); let e = 0, ylo = 1e9, yhi = -1e9;
                 for (let i = 0; i < 2 * r.n; i++) { e = Math.max(e, Math.abs(r.seg[3 * i] - c)); ylo = Math.min(ylo, r.seg[3 * i + 1]); yhi = Math.max(yhi, r.seg[3 * i + 1]); }
                 const C = [16.1, 13.9, 12.3], R = 3.1, g = new Float32Array(n * n * n);
                 for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) g[(z * n + y) * n + x] = R - Math.hypot(st[2] + h * x - C[0], st[1] + h * y - C[1], st[0] + h * z - C[2]);
                 const q = M.extract(g, [n, n, n], st, 0, {step: h, style: 'grid'}); let es = 0;
                 for (let i = 0; i < 2 * q.n; i++) es = Math.max(es, Math.abs(Math.hypot(q.seg[3 * i] - C[0], q.seg[3 * i + 1] - C[1], q.seg[3 * i + 2] - C[2]) - R));
                 return {n: r.n, e, ylo, yhi, es, t: topo(q)};""")
    assert out["n"] > 100 and out["e"] < 1e-5
    assert abs(out["ylo"] - 7.5) < 1e-5 and abs(out["yhi"] - (7.5 + 39 / 3)) < 1e-5
    assert out["es"] < 0.01 and out["t"]["euler"] == 2 and out["t"]["dup"] == 0


def test_triangles_are_the_default_each_edge_once():
    """extract's default style is 'triangles': a sphere's mesh is one closed triangulated surface (V - E + triangles = 2,
    every edge on two triangles: 2 E = 3 T), its lines are the grid contours (the 'grid' style's segments, every one of
    them) plus the polygons' diagonals - segments in no grid plane, no grid-plane-only constraint -, each polygon of k
    vertices k - 3 of them; on a field full of saddles (uniform noise) no line is drawn twice (ends compared to 1e-6)."""
    t = run("""const n = 40, c = 19.3, d = grid(n, (x, y, z) => 8.7 - Math.hypot(x - c, y - c - 0.4, z - c + 0.2));
               const r = M.extract(d, [n, n, n], [0, 0, 0], 0), g = M.extract(d, [n, n, n], [0, 0, 0], 0, {style: 'grid'});
               const e = new Set(); for (let i = 0; i < r.n; i++) { const p = key(r.seg[6 * i], r.seg[6 * i + 1], r.seg[6 * i + 2]), q = key(r.seg[6 * i + 3], r.seg[6 * i + 4], r.seg[6 * i + 5]); e.add(p < q ? p + '|' + q : q + '|' + p); }
               let missing = 0; for (let i = 0; i < g.n; i++) { const p = key(g.seg[6 * i], g.seg[6 * i + 1], g.seg[6 * i + 2]), q = key(g.seg[6 * i + 3], g.seg[6 * i + 4], g.seg[6 * i + 5]); if (!e.has(p < q ? p + '|' + q : q + '|' + p)) missing++; }
               let sd = 7; const rnd = () => (sd = (sd * 16807) % 2147483647) / 2147483647, m = 30, z = new Float32Array(m * m * m).map(() => rnd() - 0.5);
               const w = M.extract(z, [m, m, m], [0, 0, 0], 0), k6 = (a, b, c) => a.toFixed(6) + ',' + b.toFixed(6) + ',' + c.toFixed(6), E = new Set(); let dup = 0;
               for (let i = 0; i < w.n; i++) { const p = k6(w.seg[6 * i], w.seg[6 * i + 1], w.seg[6 * i + 2]), q = k6(w.seg[6 * i + 3], w.seg[6 * i + 4], w.seg[6 * i + 5]), s = p < q ? p + '|' + q : q + '|' + p; if (E.has(s)) dup++; E.add(s); }
               const wg = M.extract(z, [m, m, m], [0, 0, 0], 0, {style: 'grid'});
               return {style: r.style, def: M.extract(d, [n, n, n], [0, 0, 0], 0, {style: 'anything'}).style, t: topo(r), off: offPlane(r), ng: g.n, missing,
                       diag: r.n - g.n, tri: r.triangles, poly: r.polygons, wdup: dup, wn: w.n, wg: wg.n, wtri: w.triangles, wpoly: w.polygons};""")
    assert t["style"] == "triangles" and t["def"] == "triangles"
    assert t["t"]["euler"] == 2 and t["t"]["dup"] == 0 and 2 * t["t"]["E"] == 3 * t["t"]["F"] and t["t"]["E"] == t["t"]["n"]
    assert t["missing"] == 0 and t["off"] > 0.2 * t["t"]["n"]
    # each polygon of k vertices: k - 3 diagonals (triangles - polygons in all)
    assert t["diag"] == t["tri"] - t["poly"]
    # (noise: a few diagonals lie in a face plane where a saddle face joins two segments of one polygon, and the cell
    # beyond makes the same one - drawn once)
    assert t["wdup"] == 0 and 0 <= (t["wtri"] - t["wpoly"]) - (t["wn"] - t["wg"]) < 0.002 * (t["wtri"] - t["wpoly"]) and t["wn"] - t["wg"] > 1000


def test_automatic_style():
    """The page's setting: STYLES auto / triangles / grid, Automatic by default (an unknown value: Automatic), kept in the
    browser's mesh settings (celeris-mr-mesh {s}: a fresh page reads it). Automatic is a pure function of the drawn
    region's cells: triangles up to AUTO.cells, the grid contours above - so a radius swept across the limit switches
    exactly there, and a level drag (the same cells) never switches; a set style is kept whatever the cells."""
    out = run("""const A = M.AUTO, sweep = [];
      for (const f of [0.5, 0.99, 1, 1.0001, 1.5, 1, 0.7]) sweep.push(M.autoStyle('auto', f * A.cells));
      const lv = []; for (let k = 0; k < 20; k++) lv.push(M.autoStyle('auto', 0.95 * A.cells));
      return {styles: M.STYLES, def: M.DEFAULT_STYLE, norm: ['grid', 'triangles', 'auto', 'x', null].map(M.styleOf), limit: A.cells, sweep, lv: [...new Set(lv)],
              set: [M.autoStyle('triangles', 10 * A.cells), M.autoStyle('grid', 1), M.autoStyle('nonsense', 1)], api: ['chooser', 'drawer', 'commit', 'onCommit', 'LRU', 'autoPick'].filter(k => k in M),
              sph: Math.round(M.sphereCells(10, 0.5)), pageStyle: M.style()};""")
    assert out["styles"] == ["auto", "triangles", "grid"] and out["def"] == "auto" and out["pageStyle"] == "auto"
    assert out["norm"] == ["grid", "triangles", "auto", "auto", "auto"] and out["limit"] == 70000
    assert out["sweep"] == ["triangles", "triangles", "triangles", "grid", "grid", "triangles", "triangles"] and out["lv"] == ["triangles"]
    assert out["set"] == ["triangles", "grid", "triangles"] and out["api"] == []      # (no history, no commit machinery)
    assert out["sph"] == round(4 / 3 * 3.141592653589793 * 20 ** 3)
    # kept per browser: the mesh settings' s (a fresh page reads it; setStyle the control's choice; anything else: auto)
    kept = run("""const store = {'celeris-mr-mesh': JSON.stringify({w: 1.25, s: 'grid'})};
      global.window = {localStorage: {getItem: k => store[k] ?? null}};
      const fresh = () => { delete require.cache[require.resolve(process.argv[1])]; return require(process.argv[1]); };
      const a = fresh().style(); store['celeris-mr-mesh'] = JSON.stringify({s: 'triangles'}); const b = fresh().style();
      store['celeris-mr-mesh'] = '{bad'; const c = fresh().style(); delete store['celeris-mr-mesh']; const d = fresh();
      const e = [d.style(), d.setStyle('grid'), d.style(), d.setStyle('nonsense'), d.style()];
      return {a, b, c, e};""")
    assert kept == {"a": "grid", "b": "triangles", "c": "auto", "e": ["auto", "grid", "grid", "auto", "auto"]}


def test_automatic_region_clipped_to_the_map():
    """The model page's region for Automatic (mappanel.js meshCells) is the radius sphere clipped per axis to the map's
    grid (the sub-box, cut at the map's edges): a 24^3 map at 1 A/voxel with a 25 A radius is 13,824 cells - triangles -
    not the unclipped sphere's ~78 k (grid); a large map at the same radius is the sphere's cells (grid), and Fine on
    the small map counts its half-voxel grid (8 x: 110,592 - grid)."""
    web = os.path.dirname(JS)
    src = ("const P = require(process.argv[1]), M = require(process.argv[2]);"
           "const small = {centre: [12, 12, 12], r: 25, step: 1, size: [24, 24, 24]}, big = {centre: [100, 100, 100], r: 25, step: 1, size: [72, 72, 72]};"
           "const c = (B, fine) => P.meshCells(B, {apix: 1, radius_a: 25, fine});"
           "const out = {small: c(small), big: c(big), fine: c(small, true), nosize: c({step: 1})};"
           "out.styles = [out.small, out.big, out.fine].map(x => M.autoStyle('auto', x));"
           "process.stdout.write(JSON.stringify(out));")
    p = subprocess.run([NODE, "-e", src, os.path.join(web, "mappanel.js"), JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    sphere = 4 / 3 * 3.141592653589793 * 26.5 ** 3
    assert out["small"] == 24 ** 3 and abs(out["big"] - sphere) < 1e-6 * sphere and abs(out["nosize"] - sphere) < 1e-6 * sphere
    assert out["fine"] == 48 ** 3 and out["styles"] == ["triangles", "grid", "grid"], out


def test_whole_map_lines_follow_the_setting():
    """volume.js's whole-map lines (the map views, the model view's own, Studio's) are made in the page's style:
    meshStyleFor resolves it (Automatic over the whole grid: a large region - the grid contours - unless the map is
    small), meshFor tells lines of another style or setting
    apart (made again), meshLinesOf makes them in it."""
    web = os.path.dirname(JS)
    src = ("global.window = {CelerisMapMesh: require(process.argv[2])}; require(process.argv[1]); const V = window.CelerisVolume, M = window.CelerisMapMesh;"
           "const sh = [17, 18, 19], d = new Uint8Array(sh[0] * sh[1] * sh[2]); let i = 0;"
           "for (let z = 0; z < sh[0]; z++) for (let y = 0; y < sh[1]; y++) for (let x = 0; x < sh[2]; x++, i++)"
           "  d[i] = Math.max(0, Math.min(255, Math.round(128 + 20 * (6 - Math.hypot(x - 8, y - 8, z - 8)))));"
           "const big = [80, 80, 80], out = {}, S = s => V.meshStyleFor(s).style;"
           "out.small = S(sh); out.large = S(big);"
           "M.setStyle('triangles'); out.setT = [S(sh), S(big)];"
           "M.setStyle('grid'); out.setG = S(sh); out.full = V.meshStyleFor(sh); M.setStyle('auto');"
           "out.back = [S(sh), S(big)];"
           "const t = V.meshLinesOf(d, sh, 128 / 255, 1e7, {}, 'triangles'), g = V.meshLinesOf(d, sh, 128 / 255, 1e7, {}, 'grid'), n = V.meshLinesOf(d, sh, 128 / 255);"
           "out.lines = [t.style, g.style, n.style, t.n > g.n];"
           "out.mfor = [V.meshFor({src: d, iso: 0.5, shp: String(sh), sty: 'grid'}, d, 0.5, sh, 'grid'), V.meshFor({src: d, iso: 0.5, shp: String(sh), sty: 'grid'}, d, 0.5, sh, 'triangles'),"
           "  V.meshFor({src: d, iso: 0.5, shp: String(sh), sty: 'grid'}, d, 0.5, sh), V.meshFor({src: d, iso: 0.5, shp: String(sh), sty: 'grid', set: 'auto'}, d, 0.5, sh, 'grid', 'grid')];"
           "process.stdout.write(JSON.stringify(out));")
    p = subprocess.run([NODE, "-e", src, volumejs.bundle(), JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["small"] == "triangles" and out["large"] == "grid"
    assert out["setT"] == ["triangles", "triangles"] and out["setG"] == "grid" and out["back"] == ["triangles", "grid"]
    assert out["full"] == {"style": "grid", "setting": "grid"}
    assert out["lines"] == ["triangles", "grid", "triangles", True]
    assert out["mfor"] == [True, False, True, False]


SADDLES = """
const k6 = (a, b, c) => a.toFixed(6) + ',' + b.toFixed(6) + ',' + c.toFixed(6);
const segKey = (r, i) => { const p = k6(r.seg[6 * i], r.seg[6 * i + 1], r.seg[6 * i + 2]), q = k6(r.seg[6 * i + 3], r.seg[6 * i + 4], r.seg[6 * i + 5]); return p < q ? p + '|' + q : q + '|' + p; };
// every face segment of r (grid-plane segments joining two perpendicular cell edges of one face) on a saddle face of d
// (n^3, level 0): the corner it cuts off must lie on the other side of the level than the face's bilinear saddle value
// (a c - b d) / (a + c - b - d) - the asymptotic decider. -> {saddle: segments checked, bad, faces: saddle faces in d}
// (only: a Set of segment keys - k6 - to check, e.g. the grid contours within a 'triangles' mesh, whose face-plane
// diagonals join two face segments' vertices across a face and cut no corner)
function saddles(r, d, n, only = null) {
  const at = (x, y, z) => d[(z * n + y) * n + x], frac = v => Math.abs(v - Math.round(v)) > 1e-6;
  let saddle = 0, bad = 0, faces = 0;
  for (let i = 0; i < r.n; i++) {
    const p = [0, 1, 2].map(a => r.seg[6 * i + a]), q = [0, 1, 2].map(a => r.seg[6 * i + 3 + a]);
    if (only && !only.has(segKey(r, i))) continue;
    const ap = [0, 1, 2].filter(a => frac(p[a])), aq = [0, 1, 2].filter(a => frac(q[a]));
    if (ap.length !== 1 || aq.length !== 1 || ap[0] === aq[0]) continue;
    const a = 3 - ap[0] - aq[0];                       // the face's plane: axis a, both ends on it
    if (Math.abs(p[a] - q[a]) > 1e-6) continue;
    const lo = [0, 0, 0]; lo[a] = Math.round(p[a]); lo[ap[0]] = Math.floor(p[ap[0]]); lo[aq[0]] = Math.floor(q[aq[0]]);
    const cut = [0, 0, 0]; cut[a] = lo[a]; cut[ap[0]] = Math.round(q[ap[0]]); cut[aq[0]] = Math.round(p[aq[0]]);
    const u = [0, 0, 0], w = [0, 0, 0]; u[ap[0]] = 1; w[aq[0]] = 1;
    const c4 = [lo, lo.map((v, k) => v + u[k]), lo.map((v, k) => v + u[k] + w[k]), lo.map((v, k) => v + w[k])].map(c => at(...c));
    const s4 = c4.map(v => v >= 0);
    if (!(s4[0] === s4[2] && s4[1] === s4[3] && s4[0] !== s4[1])) continue;
    saddle++;
    const centre = (c4[0] * c4[2] - c4[1] * c4[3]) / (c4[0] + c4[2] - c4[1] - c4[3]);
    if ((at(...cut) >= 0) === (centre >= 0)) bad++;
  }
  for (let z = 0; z < n; z++) for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) {
    const s4 = [at(x, y, z), at(x + 1, y, z), at(x + 1, y + 1, z), at(x, y + 1, z)].map(v => v >= 0);
    if (s4[0] === s4[2] && s4[1] === s4[3] && s4[0] !== s4[1]) faces++;
  }
  return {saddle, bad, faces};
}
"""


def test_saddle_faces_by_the_asymptotic_decider():
    """A saddle face (corners alternating about the level) is paired by its bilinear value at the saddle point: one cell
    with [3, -1, -1, 3] on both z faces (corners 0..3 and 4..7 in x, y order; level 0) has its saddle above the level, so
    the positive corners 0 and 3 are joined through the face and the negative corners 1 and 2 cut off - every segment,
    face segments and diagonals alike, lies about corner 1 (x >= 0.75, y <= 0.25) or about corner 2; [1, -3, -3, 1]
    puts the saddle below: corners 0 and 3 cut off. On fields full of saddle faces (uniform noise, a jittered
    checkerboard), every face segment on a saddle face cuts off the corner on the other side of the level than the
    saddle value, in both styles, and the cells sharing a face agree (no line twice)."""
    t = run(SADDLES + """const side = (r, f) => { let a = 0, b = 0, bad = 0; for (let i = 0; i < r.n; i++) { const s = [0, 1].map(e => f(r.seg[6 * i + 3 * e], r.seg[6 * i + 3 * e + 1]));
                                                 if (s[0] !== s[1] || s[0] === 0) bad++; else if (s[0] === 1) a++; else b++; } return [a, b, bad]; };
      const one = (v, st) => M.extract(new Float32Array(v.concat(v)), [2, 2, 2], [0, 0, 0], 0, {style: st});
      const out = {};
      for (const st of ['grid', 'triangles']) {
        const j = one([3, -1, -1, 3], st), c = one([1, -3, -3, 1], st);
        out[st] = {joined: side(j, (x, y) => (x >= 0.75 - 1e-6 && y <= 0.25 + 1e-6 ? 1 : x <= 0.25 + 1e-6 && y >= 0.75 - 1e-6 ? 2 : 0)), jn: j.n, jpoly: j.polygons,
                   cut: side(c, (x, y) => (x <= 0.25 + 1e-6 && y <= 0.25 + 1e-6 ? 1 : x >= 0.75 - 1e-6 && y >= 0.75 - 1e-6 ? 2 : 0)), cn: c.n};
      }
      let sd = 11; const rnd = () => (sd = (sd * 16807) % 2147483647) / 2147483647, n = 26;
      const noise = new Float32Array(n * n * n).map(() => rnd() - 0.5);
      const chk = grid(n, (x, y, z) => ((x + y + z) % 2 ? 1 : -1) * (0.3 + rnd()));
      for (const [nm, d] of [['noise', noise], ['chk', chk]]) {
        let gk = null;
        for (const st of ['grid', 'triangles']) {
          const r = M.extract(d, [n, n, n], [0, 0, 0], 0, {style: st}), E = new Set(); let dup = 0;
          for (let i = 0; i < r.n; i++) { const s = segKey(r, i); if (E.has(s)) dup++; E.add(s); }
          const missing = gk ? [...gk].filter(k => !E.has(k)).length : 0;     // ('triangles' holds every grid contour)
          out[nm + '_' + st] = Object.assign(saddles(r, d, n, gk), {dup, missing});
          if (!gk) gk = E;
        }
      }
      return out;""")
    for st in ("grid", "triangles"):
        assert t[st]["joined"][2] == 0 and t[st]["joined"][0] > 0 and t[st]["joined"][1] > 0 and t[st]["jpoly"] == 2, (st, t[st])
        assert t[st]["cut"][2] == 0 and t[st]["cut"][0] > 0 and t[st]["cut"][1] > 0, (st, t[st])
    assert t["triangles"]["jn"] == t["grid"]["jn"] + 2                   # (two quads: a diagonal each)
    for nm in ("noise", "chk"):
        for st in ("grid", "triangles"):
            r = t[f"{nm}_{st}"]
            assert r["faces"] > 300 and r["saddle"] > 600 and r["bad"] == 0 and r["dup"] == 0 and r["missing"] == 0, (nm, st, r)


def test_level_on_a_grid_point_one_vertex():
    """A value exactly at the level (a quantized map) is one vertex for every edge through it: one cell
    [1, 0, -1, -1, -1, -1, -1, -1] at level 0 is one triangle - three segments, none of zero length, none twice - in
    both styles; a byte map of a sphere contoured at one of its values has no zero-length or repeated segment."""
    t = run("""const out = {}, zero = r => { let z = 0; for (let i = 0; i < r.n; i++) if (Math.hypot(r.seg[6 * i] - r.seg[6 * i + 3], r.seg[6 * i + 1] - r.seg[6 * i + 4], r.seg[6 * i + 2] - r.seg[6 * i + 5]) < 1e-9) z++; return z; };
      const n = 30, d = new Uint8Array(n * n * n); let i = 0;
      for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, i++) d[i] = Math.max(0, Math.min(255, Math.round(128 + 6 * (9 - Math.hypot(x - 14.2, y - 14.6, z - 15.1)))));
      let exact = 0; for (const v of d) if (v === 128) exact++;
      for (const st of ['grid', 'triangles']) {
        const r = M.extract(new Float32Array([1, 0, -1, -1, -1, -1, -1, -1]), [2, 2, 2], [0, 0, 0], 0, {style: st});
        const s = M.extract(d, [n, n, n], [0, 0, 0], 128, {style: st}), ts = topo(s);
        out[st] = {n: r.n, zero: zero(r), dup: topo(r).dup, sn: s.n, szero: zero(s), sdup: ts.dup};
      }
      out.exact = exact; return out;""")
    assert t["exact"] > 50
    for st in ("grid", "triangles"):
        assert t[st]["n"] == 3 and t[st]["zero"] == 0 and t[st]["dup"] == 0, (st, t[st])
        assert t[st]["sn"] > 500 and t[st]["szero"] == 0 and t[st]["sdup"] == 0, (st, t[st])


def test_dust_counts_diagonals_and_both_styles_drop_the_same_pieces():
    """The dust measure: a 'triangles' diagonal cut by the sphere at both ends is a piece of its own, measured by its line
    inside - the plane x = 0.5 in one cell clipped to radius 0.2 about the cell's centre keeps its diagonal's 0.4 chord
    with dust 0.1 (the grid contours lie outside: none), drops it with dust 0.5. On a field of many pieces cut by a clip
    sphere, the grid contours 'triangles' keeps are exactly those 'grid' keeps (the pieces are the grid contours')."""
    t = run("""const d = new Float32Array(8); for (let c = 0; c < 8; c++) d[c] = (c & 1) ? 1 : -1;
      const ex = (st, dust) => M.extract(d, [2, 2, 2], [0, 0, 0], 0, {style: st, clip: {centre: [0.5, 0.5, 0.5], radius: 0.2, dust}});
      const tk = ex('triangles', 0.1), tg = ex('grid', 0.1), td = ex('triangles', 0.5);
      const len = r => r.n ? Math.hypot(r.seg[3] - r.seg[0], r.seg[4] - r.seg[1], r.seg[5] - r.seg[2]) : 0;
      const n = 36, C = [17.6, 18.1, 17.3], f = (x, y, z) => Math.sin(0.9 * x) * Math.cos(0.8 * y) + Math.sin(0.7 * z + 0.3 * x) - 0.6;
      const g = grid(n, f), o = {clip: {centre: C, radius: 7, dust: 2.5}};
      const G = M.extract(g, [n, n, n], [0, 0, 0], 0, Object.assign({style: 'grid'}, o)), T = M.extract(g, [n, n, n], [0, 0, 0], 0, Object.assign({style: 'triangles'}, o));
      const Gall = M.extract(g, [n, n, n], [0, 0, 0], 0, {style: 'grid', clip: {centre: C, radius: 7}});
      const k6 = (r, i) => { const p = key(r.seg[6 * i], r.seg[6 * i + 1], r.seg[6 * i + 2]), q = key(r.seg[6 * i + 3], r.seg[6 * i + 4], r.seg[6 * i + 5]); return p < q ? p + '|' + q : q + '|' + p; };
      const gk = new Set(), tset = new Set(), allg = new Set(); for (let i = 0; i < G.n; i++) gk.add(k6(G, i)); for (let i = 0; i < T.n; i++) tset.add(k6(T, i)); for (let i = 0; i < Gall.n; i++) allg.add(k6(Gall, i));
      let tg2 = 0, miss = 0; for (const k of tset) if (allg.has(k)) { tg2++; if (!gk.has(k)) miss++; } for (const k of gk) if (!tset.has(k)) miss++;
      return {tk: tk.n, tlen: len(tk), tg: tg.n, td: td.n, tdd: td.dropped, gn: G.n, gdrop: G.dropped, tg2, miss};""")
    assert t["tk"] == 1 and abs(t["tlen"] - 0.4) < 1e-5 and t["tg"] == 0 and t["td"] == 0 and t["tdd"] == 1
    assert t["gdrop"] > 0 and t["gn"] > 200 and t["miss"] == 0 and t["tg2"] == t["gn"], t


def test_exact_level_diagonals_never_take_a_face_segments_place():
    """With vertices exactly on grid points (the level a voxel's value), a polygon's diagonal can join the same two
    vertices as a face segment of a later cell; the diagonals from such vertices are emitted after every face segment,
    so the face segment is the one kept - it joins its piece and counts its length for the dust measure - and both
    styles keep the same grid contours (review case: a 3 x 3 x 3 map at level 0, cut by a small sphere)."""
    out = run("""const d = new Float32Array(27).fill(1); for (const i of [10, 12, 21]) d[i] = -1; for (const i of [13, 22]) d[i] = 0;
      const o = s => M.extract(d, [3, 3, 3], [0, 0, 0], 0, {style: s, clip: {centre: [1.25, 1.19, 1.13], radius: 0.96, dust: 0.95}});
      const keys = r => { const K = new Set(); for (let i = 0; i < r.n; i++) { const p = Array.from(r.seg.slice(6 * i, 6 * i + 6)).map(v => v.toFixed(4));
        const a = p.slice(0, 3).join(','), b = p.slice(3).join(','); K.add(a < b ? a + '|' + b : b + '|' + a); } return K; };
      const g = o('grid'), t = o('triangles'), G = keys(g), T = keys(t);
      return {g: g.n, t: t.n, gd: g.dropped || 0, td: t.dropped || 0, missing: [...G].filter(k => !T.has(k)), seg: G.has('1.0000,1.0000,1.0000|1.0000,1.0000,2.0000')};""")
    assert out["g"] > 0 and out["seg"], out
    assert out["missing"] == [] and out["gd"] == out["td"], out
