# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Place molecules ray tracer's scene (web/placegeom.js meshBlas / packBlas / sceneTlas / traceRay, run with node):
a two-level BVH - one tree per mesh in its own Å, one over the copies with each copy's inverse transform - finds the
same nearest hit as every triangle of every copy carried into the tomogram's box (instanceBuffer's x = X + M r), the
outward winding culls a see-through copy's far side, the packed copy data (transform, colour, id, flags) come back out,
and the level of detail traced is never coarser than the 64 grid. The GLSL traversal in web/placescene.js FS_TRACE is
the same code; its renderer check is scripts/placemol_raytrace_check.py."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import gallery

WEB = os.path.join(os.path.dirname(gallery.__file__), "web")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

# a closed mesh (an icosphere-like UV sphere of radius r Å, outward normals) and a long box: JS that defines mesh(...)
MESHES = r"""
  function sphere(r, nu, nv, c) {
    const V = [], N = [], I = [];
    for (let i = 0; i <= nv; i++) for (let j = 0; j < nu; j++) {
      const th = Math.PI * i / nv, ph = 2 * Math.PI * j / nu, n = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
      V.push(c[0] + r * n[0], c[1] + r * n[1], c[2] + r * n[2]); N.push(...n.map(x => Math.round(127 * x)));
    }
    for (let i = 0; i < nv; i++) for (let j = 0; j < nu; j++) {
      const a = i * nu + j, b = i * nu + (j + 1) % nu, cc = (i + 1) * nu + j, d = (i + 1) * nu + (j + 1) % nu;
      if (i % 2) I.push(a, cc, b, b, cc, d); else I.push(a, b, cc, b, d, cc);     // mixed winding on purpose
    }
    return {V: new Float32Array(V), N: new Int8Array(N), I: new Uint32Array(I)};
  }
  let s = 11; const R = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
  const head = {shape: [60, 200, 200]}, unit = {apix: 10, origin_a: [-1000, -1000, -300]};
  function copies(n, spread) {
    const xyz = [], q = [];
    for (let i = 0; i < n; i++) {
      xyz.push((R() - .5) * spread, (R() - .5) * spread, (R() - .5) * 400);
      let w = R() - .5, x = R() - .5, y = R() - .5, z = R() - .5; const L = Math.hypot(w, x, y, z); q.push(w / L, x / L, y / L, z / L);
    }
    return {n, xyz, q};
  }
"""


def run(body):
    src = (f"const G = require(process.argv[1]);\n{MESHES}\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "placegeom.js")], capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_two_level_bvh_matches_every_triangle():
    out = run(r"""
      const A = sphere(60, 18, 9, [0, 0, 0]), B = sphere(40, 12, 6, [30, 0, 0]);
      const bA = G.meshBlas(A.V, A.I, A.N, null), bB = G.meshBlas(B.V, B.I, B.N, null);
      const P = G.packBlas([bA, bB]);
      const iA = copies(300, 1400), iB = copies(200, 1400);
      const bufA = G.instanceBuffer(iA, head, unit), bufB = G.instanceBuffer(iB, head, unit);
      const groups = [{buf: bufA, n: 300, rgba: new Uint8Array([255, 0, 0, 255]), base: 0, blas: 0, opacity: 1},
                      {buf: bufB, n: 200, rgba: new Uint8Array(800).fill(77), base: 1048576, blas: 1, opacity: 0.4, mode: 2}];
      const T = G.sceneTlas(groups, [bA, bB], P.roots);
      // every triangle of every copy in world (box) units: the brute force
      const world = [];
      for (const [g, M, buf] of [[0, A, bufA], [1, B, bufB]]) for (let i = 0; i < groups[g].n; i++) {
        const q = 12 * i, X = [buf[q], buf[q + 1], buf[q + 2]];
        const W = k => { const r = [M.V[3 * k], M.V[3 * k + 1], M.V[3 * k + 2]];
          return [0, 1, 2].map(c => X[c] + buf[q + 3 + c] * r[0] + buf[q + 6 + c] * r[1] + buf[q + 9 + c] * r[2]); };
        for (let t = 0; t < M.I.length; t += 3) world.push([W(M.I[t]), W(M.I[t + 1]), W(M.I[t + 2]), g, i]);
      }
      const tri = (o, d, a, b, c) => { const e1 = a.map((x, k) => b[k] - x), e2 = a.map((x, k) => c[k] - x);
        const pv = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if (Math.abs(det) < 1e-20) return -1; const sv = o.map((x, k) => x - a[k]), u = (sv[0] * pv[0] + sv[1] * pv[1] + sv[2] * pv[2]) / det;
        if (u < 0 || u > 1) return -1; const qv = [sv[1] * e1[2] - sv[2] * e1[1], sv[2] * e1[0] - sv[0] * e1[2], sv[0] * e1[1] - sv[1] * e1[0]];
        const v = (d[0] * qv[0] + d[1] * qv[1] + d[2] * qv[2]) / det; if (v < 0 || u + v > 1) return -1;
        return (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det; };
      let bad = 0, hits = 0, tests = 0, who = 0;
      for (let r = 0; r < 300; r++) {
        const o = [(R() - .5) * 0.8, (R() - .5) * 0.8, 1.5], tg = [(R() - .5) * 0.7, (R() - .5) * 0.7, (R() - .5) * 0.1];
        let d = tg.map((x, i) => x - o[i]); const L = Math.hypot(...d); d = d.map(x => x / L);
        const h = G.traceRay(T, P, o, d); tests += h.tests;
        let best = 1e9, bg = -1, bi = -1;
        for (const w of world) { const t = tri(o, d, w[0], w[1], w[2]); if (t > 1e-9 && t < best) { best = t; bg = w[3]; bi = w[4]; } }
        if (best < 1e9) hits++;
        if (Math.abs((best < 1e9 ? best : -1) - h.t) > 1e-5 * Math.max(1, best)) bad++;
        else if (h.copy >= 0 && (T.index[2 * h.copy] !== bg || T.index[2 * h.copy + 1] !== bi)) who++;
      }
      // the packed copy data: the inverse undoes the transform, colours, ids, flags
      let inv = 0, col = 0, fl = 0;
      for (let j = 0; j < T.n; j++) {
        const g = T.index[2 * j], i = T.index[2 * j + 1], buf = g ? bufB : bufA, q = 12 * i, I = T.inst, o = 16 * j;
        const r = [10, -20, 30], w = [0, 1, 2].map(c => buf[q + c] + buf[q + 3 + c] * r[0] + buf[q + 6 + c] * r[1] + buf[q + 9 + c] * r[2]);
        const back = [0, 1, 2].map(k => I[o + 4 * k] * (w[0] - I[o + 3]) + I[o + 4 * k + 1] * (w[1] - I[o + 7]) + I[o + 4 * k + 2] * (w[2] - I[o + 11]));
        inv = Math.max(inv, Math.hypot(back[0] - r[0], back[1] - r[1], back[2] - r[2]));
        if (I[o + 13] !== (g ? 0x4d4d4d : 0xff0000) || I[o + 14] !== (g ? 1048576 : 0) + i || I[o + 12] !== P.roots[g]) col++;
        if (I[o + 15] !== (g ? Math.round(0.4 * 255) + 512 : 255)) fl++;
      }
      return {n: T.n, bad, who, hits, tests_per_ray: tests / 300, brute: world.length, inv, col, fl, depth: T.depth, rows: [T.rowsI, P.rowsP]};
    """)
    assert out["n"] == 500
    assert out["bad"] == 0 and out["who"] == 0 and out["hits"] > 60, out
    assert out["tests_per_ray"] < out["brute"] / 50, out
    assert out["inv"] < 1e-3 and out["col"] == 0 and out["fl"] == 0, out


def test_outward_winding_culls_the_far_side():
    """A ray through a copy's centre: without culling it meets the near surface; culled (a see-through copy) it skips
    the far side's inward-facing triangles and meets nothing else - the near face is outward, so it is still hit."""
    out = run(r"""
      const A = sphere(60, 24, 12, [0, 0, 0]), b = G.meshBlas(A.V, A.I, A.N, null), P = G.packBlas([b]);
      // the winding agrees with the vertex normals for every triangle (outward)
      let wrong = 0;
      for (let j = 0; j < b.n; j++) { const p = b.prims, o = 16 * j, v = k => [p[o + 4 * k], p[o + 4 * k + 1], p[o + 4 * k + 2]];
        const a = v(0), bb = v(1), c = v(2), e1 = bb.map((x, k) => x - a[k]), e2 = c.map((x, k) => x - a[k]);
        const g = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        const m = [0, 1, 2].map(k => (a[k] + bb[k] + c[k]) / 3); if (g[0] * m[0] + g[1] * m[1] + g[2] * m[2] < 0) wrong++; }
      const one = {n: 1, xyz: [0, 0, 0], q: [1, 0, 0, 0]}, buf = G.instanceBuffer(one, head, unit);
      const T = G.sceneTlas([{buf, n: 1, rgba: new Uint8Array(4), blas: 0}], [b], P.roots);
      const o = [buf[0] + 0.0013, buf[1] + 0.0007, 2], d = [0, 0, -1];
      const plain = G.traceRay(T, P, o, d), culled = G.traceRay(T, P, o, d, 1e9, () => true);
      // from inside the copy: the near face seen from inside is a back face - culled, nothing hit
      const c = [buf[0] + 0.0013, buf[1] + 0.0007, buf[2]];         // (off the poles' fans of the UV sphere)
      const inside = G.traceRay(T, P, c, d, 1e9, () => true), inside0 = G.traceRay(T, P, c, d);
      const k = G.boxPerA(head, unit)[2];
      return {wrong, plain: plain.t, culled: culled.t, expect: 2 - buf[2] - 60 * k, inside: inside.t, inside0: inside0.t, r: 60 * k};
    """)
    assert out["wrong"] == 0
    assert out["plain"] == pytest.approx(out["expect"], rel=0, abs=0.02 * out["r"])
    assert out["culled"] == pytest.approx(out["plain"])
    assert out["inside"] == -1 and out["inside0"] == pytest.approx(out["r"], rel=0.03)


def test_trace_lod_and_empty_scene():
    out = run(r"""
      const lods = [{grid: 128, triangles: 300000}, {grid: 64, triangles: 50000}, {grid: 32, triangles: 9000}, {grid: 16, triangles: 1500}];
      const far = G.traceLod(lods, 0.02, 130), near = G.traceLod(lods, 5, 130), two = G.traceLod(lods.slice(2), 0.02, 130);
      const P = G.packBlas([G.meshBlas(new Float32Array(0), new Uint32Array(0), null, null)]);
      const T = G.sceneTlas([], [], P.roots), h = G.traceRay(T, P, [0, 0, 2], [0, 0, -1]);
      return {far, near, two, none: G.traceLod([], 1, 1), empty: [T.n, h.copy, h.t]};
    """)
    assert out["far"] == 1 and out["near"] == 0 and out["none"] == -1
    assert out["two"] == 0                              # (only 32 and 16 grids: the finer one)
    assert out["empty"] == [0, -1, -1]
