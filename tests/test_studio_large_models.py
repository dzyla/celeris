# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Large models in the Studio (node, no GPU): what a restyle may keep. The path tracer's BVH depends on the shapes alone,
so the same shapes in new colours are packed again in the old leaf order (modelgeom tracePack) and give exactly the
primitives a new build gives; the shapes' fingerprint (traceShapeKey) ignores colours and materials and sees any move.
The model view's revisions compare arrays (sameArray, sameAlpha). A focus fog follows a click that centres the view
(studiocmd focusFollowLine, run by studio.js after a middle click, the roving detail, Centre on the selection and a
list's row): its line moves the fog's centre and keeps its other settings; the browser half of this check is
scripts/studio_scale_bench.py's middle_click task."""
import json
import os
import subprocess

import pytest

from test_modelgeom import JS, NODE, run
from test_studio_panelcmd import node as cmd_node
from test_studiocmd import WEB

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

SCENE = r"""
let seed = 11; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
function scene(nc, nt, colSeed) {
  const caps = new Float32Array(7 * nc), tris = new Float32Array(9 * nt), triNrm = new Float32Array(9 * nt);
  for (let k = 0; k < nc; k++) { const x = rnd(), y = rnd(), z = rnd(); caps.set([x, y, z, x + 0.01 * rnd(), y + 0.01 * rnd(), z, 0.002 + 0.003 * rnd()], 7 * k); }
  for (let k = 0; k < nt; k++) { const x = rnd(), y = rnd(), z = rnd(); tris.set([x, y, z, x + 0.01, y, z, x, y + 0.01, z + 0.005 * rnd()], 9 * k);
    for (let v = 0; v < 3; v++) triNrm.set([rnd() - 0.5, rnd() - 0.5, 1], 9 * k + 3 * v); }
  let s2 = colSeed; const c = () => { s2 = (s2 * 48271) % 2147483647; return s2 % 0x1000000; };
  const capCol = Uint32Array.from({length: 2 * nc}, c), triCol = Uint32Array.from({length: 3 * nt}, c);
  const capMat = Float32Array.from({length: nc}, () => c() % 300), triMat = Float32Array.from({length: nt}, () => c() % 300);
  return {caps, capCol, tris, triNrm, triCol, capMat, triMat};
}
"""


def test_recoloured_scene_packs_as_a_new_build():
    got = run(SCENE + r"""
      const A = scene(3000, 2000, 5), S = G.traceScene(A);
      const B = Object.assign({}, A);                                  // the same shapes, new colours and materials
      const s = scene(3000, 2000, 77); B.capCol = s.capCol; B.triCol = s.triCol; B.capMat = s.capMat; B.triMat = s.triMat;
      const S2 = G.traceScene(B), P = G.tracePack(B, S.order);
      let diff = 0; for (let i = 0; i < P.length; i++) if (P[i] !== S2.prims[i] && !(isNaN(P[i]) && isNaN(S2.prims[i]))) diff++;
      let nd = 0; for (let i = 0; i < S.nodes.length; i++) if (S.nodes[i] !== S2.nodes[i]) nd++;
      let cd = 0; for (let i = 0; i < P.length; i++) if (P[i] !== S.prims[i]) cd++;
      const empty = G.traceScene({}), pe = G.tracePack({}, empty.order);
      return {diff, nd, cd, len: [P.length, S2.prims.length], order: S.order.length, empty: [pe.length, empty.prims.length]};""", {})
    assert got["diff"] == 0 and got["nd"] == 0 and got["len"][0] == got["len"][1]
    assert got["order"] == 5000 and got["cd"] > 0                     # (the colours did change the packed primitives)
    assert got["empty"][0] == got["empty"][1]


def test_shape_key_sees_moves_not_colours():
    got = run(SCENE + r"""
      const A = scene(500, 400, 5), k0 = G.traceShapeKey(A);
      const B = Object.assign({}, A, {capCol: A.capCol.map(x => x ^ 0xff), triCol: A.triCol.map(x => x ^ 0xff00), capMat: null, triNrm: A.triNrm.map(x => -x)});
      const C = Object.assign({}, A, {caps: A.caps.slice()}); C.caps[7 * 123 + 6] *= 1.0001;       // one radius
      const D_ = Object.assign({}, A, {tris: A.tris.slice()}); D_.tris[9 * 399 + 8] += 1e-7;        // one vertex
      const E = Object.assign({}, A, {tris: A.tris.subarray(0, 9 * 399)});                          // one triangle fewer
      return [k0 === G.traceShapeKey(B), k0 === G.traceShapeKey(C), k0 === G.traceShapeKey(D_), k0 === G.traceShapeKey(E), k0 === G.traceShapeKey({})];""", {})
    assert got == [True, False, False, False, False]


def test_same_array_and_alpha():
    got = run(r"""
      const a = Uint8Array.from([1, 2, 3, 255, 4, 5, 6, 0]), b = a.slice(), c = a.slice(); c[0] = 9; const d = a.slice(); d[7] = 1;
      return [G.sameArray(a, b), G.sameArray(a, c), G.sameArray(a, a.subarray(0, 4)), G.sameArray(null, null), G.sameArray(a, null),
              G.sameAlpha(a, c), G.sameAlpha(a, d), G.sameAlpha(null, a), G.sameArray(Float32Array.from([0.5, 1]), Float32Array.from([0.5, 1])),
              G.sameArray(Uint8Array.from([1, 2, 3, 4, 5, 6, 7]), Uint8Array.from([1, 2, 3, 4, 5, 6, 8])),     // (the bytes past the last 4)
              G.sameArray(a.subarray(1, 8), b.subarray(1, 8)), G.sameArray(Uint8Array.from([1, 0, 0, 0]), Float32Array.from([1]))];""", {})
    assert got == [True, False, False, True, False, True, False, False, True, False, True, False]


def test_focus_fog_follows_a_recentre():
    """The line the page runs after a click centres the view: residues or a point; nothing without a focus fog or when
    it is there already; run on the scene it moves the focus and keeps radius, softness, strength and fade."""
    got = cmd_node(r"""
      const L = (ff, t) => C.focusFollowLine(ff, t);
      const lines = [L(null, {spec: '#1/A:30'}), L({select: '/A:10-12', radius: 8}, {}), L({select: '/A:10-12'}, {spec: '#1/A:30'}),
                     L({select: '#1/A:30'}, {spec: '#1/A:30'}), L({select: 'A:5'}, {center: [1.234, -5, 7.5]}),
                     L({center: [1.23, -5, 7.5]}, {center: [1.234, -5, 7.5]}), L({center: [1, 2, 3]}, {spec: 'sel'})];
      const sp = {objects: [{type: 'model'}], graphics: {}}, c = pageCtx(sp), out = [];
      for (const l of ['fog focus /A:10-12 radius 8 softness 4 strength 0.6 fade desaturate', L(sp.focus_fog || {select: '/A:10-12'}, {spec: '/B:40'})]) out.push(await C.run(l, c));
      const after = JSON.parse(JSON.stringify(sp.focus_fog));
      await C.run(C.focusFollowLine(sp.focus_fog, {center: [4, 5, 6]}), c);
      const atPoint = JSON.parse(JSON.stringify(sp.focus_fog));
      await C.run(C.focusFollowLine(sp.focus_fog, {spec: '/A:7'}), c);
      return {lines, after, atPoint, back: sp.focus_fog};""")
    assert got["lines"] == ["", "", "fog focus #1/A:30", "", "fog focus center 1.23,-5,7.5", "", "fog focus sel"]
    keep = {"radius": 8, "softness": 4, "strength": 0.6, "fade": "desaturate"}
    assert got["after"] == dict(keep, select="B:40")
    assert got["atPoint"] == dict(keep, center=[4, 5, 6])
    assert got["back"] == dict(keep, select="A:7")
