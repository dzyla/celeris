# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Structures panel's arithmetic and geometry (web/structpanel.js on web/modelgeom.js, run with node): view
transforms compose, invert and move a trace's voxels through A and back; residue colours by one colour, by chain (offset
per structure), by B and by a comparison's distances (no partner: grey); the geometry modelview.js setOthers draws - a
ribbon as a triangle soup, the C-alpha trace and sticks as capsules - carries residue id -1 everywhere (never picked) and
opaque colours; merge joins several; the kept rows are checked field by field; chain pairs need as many chains a side."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import modelval as mv

from test_modelrefine import frag

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    src = ("const G = require(process.argv[1]); const SP = require(process.argv[2]);"
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           f"process.stdout.write(JSON.stringify((() => {{ {body} }})()));")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "modelgeom.js"), os.path.join(WEB, "structpanel.js")],
                       input=json.dumps(data), capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.fixture(scope="module")
def trace():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    t = mv.trace_dict(m, 1.25, [10.0, -4.0, 2.0], "map.mrc")
    t["residues"]["b"] = [10.0 + k for k in range(len(t["residues"]["key"]))]
    return t


def test_transforms_round_trip():
    out = run("""
      const c = Math.cos(0.7), s = Math.sin(0.7);
      const A = {R: [[c, -s, 0], [s, c, 0], [0, 0, 1]], t: [4, -2, 9]}, B = {R: [1, 0, 0, 0, c, -s, 0, s, c], t: [1, 2, 3]};
      const AB = SP.compose(A, B), back = SP.compose(SP.invert(AB), AB);
      const fr = {apix: 1.25, origin: [10, -4, 2]}, x = [3, 4, 5, -1, 0, 2];
      const m1 = SP.moveXyz(SP.moveXyz(x, fr, B), fr, A), m2 = SP.moveXyz(x, fr, AB), m0 = SP.moveXyz(SP.moveXyz(x, fr, A), fr, SP.invert(A));
      // the point in A: (x * apix + origin) moved by A, back in voxels
      const p = [3 * 1.25 + 10, 4 * 1.25 - 4, 5 * 1.25 + 2], q = [c * p[0] - s * p[1] + 4, s * p[0] + c * p[1] - 2, p[2] + 9];
      return {back: back, d12: Math.max(...m1.map((v, k) => Math.abs(v - m2[k]))), d0: Math.max(...m0.map((v, k) => Math.abs(v - x[k]))),
              first: Array.from(SP.moveXyz(x, fr, A).slice(0, 3)), want: [(q[0] - 10) / 1.25, (q[1] + 4) / 1.25, (q[2] - 2) / 1.25],
              id: SP.isIdentity(back), none: SP.isIdentity(null), size: SP.moveSize(A)};
    """)
    assert out["id"] and out["none"] and out["d12"] < 1e-4 and out["d0"] < 1e-4
    assert np.allclose(out["first"], out["want"], atol=1e-4)
    assert abs(out["size"]["deg"] - np.degrees(0.7)) < 1e-6 and abs(out["size"]["a"] - np.sqrt(16 + 4 + 81)) < 1e-9


def test_colours(trace):
    out = run("""
      const T = D, n = T.residues.key.length;
      const one = SP.residueColours(G, T, 'single', {single: 'cyan'}), c0 = SP.residueColours(G, T, 'chain', {offset: 0}), c1 = SP.residueColours(G, T, 'chain', {offset: 1});
      const b = SP.residueColours(G, T, 'b', {}), q = SP.residueColours(G, T, 'q', {});
      const k0 = T.residues.key[0].split(':').slice(0, 2).join(':');
      const d = SP.residueColours(G, T, 'dist', {dist: new Map([[k0, 0.1]])});
      return {n, one: Array.from(one.slice(0, 3)), c0: Array.from(c0.slice(0, 3)), c1: Array.from(c1.slice(0, 3)), b0: Array.from(b.slice(0, 3)), bl: Array.from(b.slice(-3)),
              q0: Array.from(q.slice(0, 3)), d0: Array.from(d.slice(0, 3)), d1: Array.from(d.slice(3, 6)), cyan: SP.rgbOf('cyan')};
    """, trace)
    assert out["one"] == out["cyan"]
    assert out["c0"] != out["c1"]                         # two structures by chain: not the same colours
    assert out["b0"] != out["bl"]                         # B on the ramp, low to high
    assert out["q0"] == [120, 124, 130]                   # no Q: grey
    assert out["d1"] == [120, 124, 130] and out["d0"] != out["d1"]   # no partner: grey


def test_geometry_styles_and_merge(trace):
    out = run("""
      const T = Object.assign({}, D, {xyz: Float32Array.from(D.xyz)}), n = T.residues.key.length;
      const rc = SP.residueColours(G, T, 'single', {single: 'lime'});
      const rib = SP.geometry(G, T, 'ribbon', rc), tr = SP.geometry(G, T, 'trace', rc), st = SP.geometry(G, T, 'sticks', rc);
      const all = SP.merge([rib, tr, st]);
      const ids = g => { let bad = 0; for (let k = 0; k < g.n; k++) if (g.geo[9 * k + 7] !== -1 || g.geo[9 * k + 8] !== -1) bad++; return bad; };
      const alpha = g => { let bad = 0; for (let k = 0; k < g.n; k++) if (g.col[8 * k + 3] !== 255 || g.col[8 * k + 7] !== 255) bad++; return bad; };
      const segs = G.segments(T).reduce((a, s) => a + Math.max(1, s.length - 1), 0);
      const moved = SP.moveXyz(T.xyz, {apix: T.apix, origin: T.origin}, {R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [T.apix * 2, 0, 0]});
      return {ribV: rib.tris.pos.length / 3, ribRes: Array.from(new Set(rib.tris.res)), ribA: rib.tris.col.filter((v, i) => i % 4 === 3).every(v => v === 255),
              trN: tr.caps.n, segs, trIds: ids(tr.caps), stN: st.caps.n, bonds: T.bonds.length / 2, stIds: ids(st.caps), stA: alpha(st.caps), trA: alpha(tr.caps),
              allV: all.tris.pos.length / 3, allC: all.caps.n, dx: moved[0] - T.xyz[0]};
    """, trace)
    assert out["ribV"] > 0 and out["ribV"] % 3 == 0 and out["ribRes"] == [-1] and out["ribA"]
    assert out["trN"] == out["segs"] and out["trIds"] == 0 and out["trA"] == 0
    assert out["stN"] >= out["bonds"] and out["stIds"] == 0 and out["stA"] == 0
    assert out["allV"] == out["ribV"] and out["allC"] == out["trN"] + out["stN"]   # (the ribbon's ligands: none here)
    assert abs(out["dx"] - 2.0) < 1e-4


def test_coarse_ribbon_for_moving_frames(trace):
    """opts.coarse: a second, coarser ribbon (fewer triangles, same colours, ids -1); merge gives every part's coarse
    ribbon - or its own triangles where it has none - in lo; without coarse no lo."""
    out = run("""
      const T = Object.assign({}, D, {xyz: Float32Array.from(D.xyz)});
      const rc = SP.residueColours(G, T, 'single', {single: 'lime'});
      const fine = SP.geometry(G, T, 'ribbon', rc, {lod: {sub: 10, ring: 16}, coarse: true}), plain = SP.geometry(G, T, 'ribbon', rc);
      const other = SP.geometry(G, T, 'ribbon', rc, {lod: {sub: 4, ring: 10}});
      const m = SP.merge([fine, other]), m0 = SP.merge([plain, other]);
      return {fv: fine.tris.pos.length / 3, lv: fine.lo ? fine.lo.pos.length / 3 : 0, plainLo: !!plain.lo,
              ov: other.tris.pos.length / 3, mlo: m.lo ? m.lo.pos.length / 3 : 0, m0lo: !!m0.lo,
              col: fine.lo ? Array.from(fine.lo.col.slice(0, 4)) : null, want: Array.from(fine.tris.col.slice(0, 4))};
    """, trace)
    assert 0 < out["lv"] < out["fv"] / 3 and out["lv"] % 3 == 0, out
    assert not out["plainLo"] and not out["m0lo"]
    assert out["mlo"] == out["lv"] + out["ov"]
    assert out["col"] == out["want"]


def test_rows_and_chain_pairs():
    out = run("""
      const rows = SP.normalize([{id: 'a.cif', style: 'cartoon', colour: 'rainbow', single: 'nope', T: {R: [1, 0, 0], t: [0, 0, 0]}},
        {id: 'a.cif'}, {id: 'gone.cif'}, {id: 'mine.cif', added: true}, {id: ''}, null], ['a.cif']);
      let err = ''; try { SP.chainPairs(['A', 'B'], ['C']); } catch (e) { err = e.message; }
      return {rows, pairs: SP.chainPairs(['B', 'C'], ['A', 'D']), none: SP.chainPairs([], ['A']), err,
              next: SP.nextColour([{single: 'magenta'}, {single: 'lime'}])};
    """)
    r = out["rows"]
    assert [x["id"] for x in r] == ["a.cif", "mine.cif"]
    assert r[0]["style"] == "ribbon" and r[0]["colour"] == "single" and r[0]["T"] is None and r[0]["single"] != "nope"
    assert out["pairs"] == [["B", "A"], ["C", "D"]] and out["none"] is None and "as many chains" in out["err"]
    assert out["next"] == "cyan"
