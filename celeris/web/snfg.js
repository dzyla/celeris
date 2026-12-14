// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Glycans as 3D-SNFG symbols (the Studio's 'snfg' style): each sugar residue a solid of the Symbol Nomenclature for
// Glycans (Varki et al. 2015; the 2019 update, Neelamegham et al.) at its ring's centre, turned with the ring and sized
// to it (3D-SNFG, Thieker et al. 2016): a sphere for a hexose, a cube for a HexNAc, a cube half white for a hexosamine, a
// diamond half white for a hexuronate, a cone for a deoxyhexose (half white: its NAc), a flat box for a dideoxyhexose, a
// star for a pentose, a diamond for a nonulosonate (Neu5Ac purple, Neu5Gc light blue, Kdn green), a flat diamond for a
// dideoxynonulosonate, a hexagonal prism for the "unknown" class (Kdo, MurNAc ...) and a pentagonal one for the
// assigned ketoses (Fru ...), in the SNFG colours. The links between sugars (and to the protein) are given for sticks.
// No DOM, no GL: node runs it (tests/test_snfg.py). The codes of each monosaccharide: sugars.js (loaded first).
//   CelerisSNFG.typeOf(resName) -> {name, cls, color, shape, half} | null (PDB chemical component codes: sugars.js CODES)
//   CelerisSNFG.build(T, list, {size}) -> {pos, nrm, col (RGBA bytes), res, n (vertices), symbols: [{r, name, centre}]}
//     T: a model trace (xyz in its grid's voxels, apix, res, name, residues.key); list: residue indices to draw
//   CelerisSNFG.links(T, list) -> [[r1, r2], ...] the bonded pairs among them (glycosidic links) and to other residues
//   CelerisSNFG.legend(names) -> [{name, color, shape, half}] the types present, in the table's order
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisSNFG = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  // the SNFG colours (2019): white, blue, green, yellow, orange, pink, purple, light blue, brown, red
  const C = {white: '#FFFFFF', blue: '#0072BC', green: '#00A651', yellow: '#FFD400', orange: '#F47920', pink: '#F69EA1',
    purple: '#A54399', lightblue: '#8FCCE9', brown: '#A17A4D', red: '#ED1C24'};
  // a class's 3D shape and whether its symbol is divided (half white)
  const CLASS = {
    hexose: {shape: 'sphere'}, hexnac: {shape: 'cube'}, hexosamine: {shape: 'cube', half: true}, hexuronate: {shape: 'diamond', half: true},
    deoxyhexose: {shape: 'cone'}, deoxyhexnac: {shape: 'cone', half: true}, dideoxyhexose: {shape: 'flatbox'}, pentose: {shape: 'star'},
    nonulosonate: {shape: 'diamond'}, dideoxynonulosonate: {shape: 'flatdiamond'}, unknown: {shape: 'hexagon'}, assigned: {shape: 'pentagon'}};
  // monosaccharide -> [class, colour]
  const MONO = {
    Glc: ['hexose', 'blue'], Man: ['hexose', 'green'], Gal: ['hexose', 'yellow'], Gul: ['hexose', 'orange'], Alt: ['hexose', 'pink'],
    All: ['hexose', 'purple'], Tal: ['hexose', 'lightblue'], Ido: ['hexose', 'brown'],
    GlcNAc: ['hexnac', 'blue'], ManNAc: ['hexnac', 'green'], GalNAc: ['hexnac', 'yellow'],
    GlcN: ['hexosamine', 'blue'], ManN: ['hexosamine', 'green'], GalN: ['hexosamine', 'yellow'],
    GlcA: ['hexuronate', 'blue'], ManA: ['hexuronate', 'green'], GalA: ['hexuronate', 'yellow'], IdoA: ['hexuronate', 'brown'],
    Qui: ['deoxyhexose', 'blue'], Rha: ['deoxyhexose', 'green'], Fuc: ['deoxyhexose', 'red'],
    QuiNAc: ['deoxyhexnac', 'blue'], RhaNAc: ['deoxyhexnac', 'green'], FucNAc: ['deoxyhexnac', 'red'],
    Oli: ['dideoxyhexose', 'blue'], Tyv: ['dideoxyhexose', 'green'], Abe: ['dideoxyhexose', 'orange'], Par: ['dideoxyhexose', 'pink'],
    Dig: ['dideoxyhexose', 'purple'], Col: ['dideoxyhexose', 'lightblue'],
    Ara: ['pentose', 'green'], Lyx: ['pentose', 'yellow'], Xyl: ['pentose', 'orange'], Rib: ['pentose', 'pink'],
    Kdn: ['nonulosonate', 'green'], Neu5Ac: ['nonulosonate', 'purple'], Neu5Gc: ['nonulosonate', 'lightblue'], Neu: ['nonulosonate', 'brown'],
    Pse: ['dideoxynonulosonate', 'green'], Leg: ['dideoxynonulosonate', 'yellow'],
    Bac: ['unknown', 'blue'], LDmanHep: ['unknown', 'green'], Kdo: ['unknown', 'yellow'], DDmanHep: ['unknown', 'pink'],
    MurNAc: ['unknown', 'purple'], MurNGc: ['unknown', 'lightblue'], Mur: ['unknown', 'brown'],
    Api: ['assigned', 'blue'], Fru: ['assigned', 'green'], Tag: ['assigned', 'yellow'], Sor: ['assigned', 'orange'], Psi: ['assigned', 'pink']};
  // the PDB codes of each monosaccharide: sugars.js (one table with modelgeom.js's sugar kind)
  const SG = typeof module === 'object' && module.exports ? require('./sugars.js') : (typeof self !== 'undefined' ? self : this).CelerisSugars;
  if (!SG) throw new Error('snfg.js needs sugars.js loaded first');
  const CODES = SG.CODES;
  const ORDER = Object.keys(MONO);
  function typeOf(resName) {
    const m = CODES[String(resName || '').trim().toUpperCase()];
    if (!m) return null;
    const [cls, col] = MONO[m], K = CLASS[cls];
    return {name: m, cls, color: C[col], shape: K.shape, half: !!K.half};
  }
  const resName = key => { const s = String(key); const i = s.lastIndexOf(':'); return i < 0 ? s : s.slice(i + 1).trim().toUpperCase(); };
  // the ring's atoms by name: a pyranose's C1 - C5, O5; a furanose's C1 - C4, O4; a nonulosonate's C2 - C6, O6;
  // a ketose's (Fru) C2 - C5, O5 (furanose) or C2 - C6, O6 (pyranose)
  const RINGS = [['C1', 'C2', 'C3', 'C4', 'C5', 'O5'], ['C2', 'C3', 'C4', 'C5', 'C6', 'O6'], ['C1', 'C2', 'C3', 'C4', 'O4'], ['C2', 'C3', 'C4', 'C5', 'O5']];
  const hexToRgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = a => { const l = Math.hypot(...a) || 1; return mul(a, 1 / l); };
  // the frame of residue r: ring centre, normal n, u toward the anomeric carbon (in the trace's voxels)
  function frameOf(T, atoms) {
    const name = i => T.name ? String(T.name[i]).toUpperCase() : '', P = i => [T.xyz[3 * i], T.xyz[3 * i + 1], T.xyz[3 * i + 2]];
    const by = new Map(atoms.map(i => [name(i), i]));
    let ring = null;
    for (const R of RINGS) if (R.every(n => by.has(n))) { ring = R.map(n => by.get(n)); break; }
    const heavy = atoms.filter(i => String(T.element[i]).toUpperCase() !== 'H');
    const pts = (ring || heavy).map(P);
    if (pts.length < 3) return null;
    const c = mul(pts.reduce(add, [0, 0, 0]), 1 / pts.length);
    let n = [0, 0, 0];
    for (let k = 0; k < pts.length; k++) n = add(n, cross(sub(pts[k], c), sub(pts[(k + 1) % pts.length], c)));
    if (Math.hypot(...n) < 1e-9) n = [0, 0, 1];
    n = unit(n);
    const a1 = ring ? pts[0] : pts.reduce((b, p) => (Math.hypot(...sub(p, c)) > Math.hypot(...sub(b, c)) ? p : b), pts[0]);
    let u = sub(a1, c); u = sub(u, mul(n, dot(u, n)));
    if (Math.hypot(...u) < 1e-9) u = Math.abs(n[0]) < 0.9 ? cross(n, [1, 0, 0]) : cross(n, [0, 1, 0]);
    u = unit(u);
    return {c, u, v: cross(n, u), n, ringRadius: ring ? pts.reduce((s, p) => s + Math.hypot(...sub(p, c)), 0) / pts.length : null};
  }
  // ---------------------------------------------------------------- the solids (unit size, local axes u v n)
  // each a list of triangles [[p0, p1, p2], normal or null (smooth: the point's direction), side] - side +1 / -1 for a
  // divided symbol's coloured / white half (0: whole)
  function prism(poly, h) {                       // a flat prism of a 2D outline (counter-clockwise), half height h
    const T = [], m = poly.length;
    for (let i = 1; i + 1 < m; i++) {
      T.push([[[...poly[0], h], [...poly[i], h], [...poly[i + 1], h]], [0, 0, 1], 0]);
      T.push([[[...poly[0], -h], [...poly[i + 1], -h], [...poly[i], -h]], [0, 0, -1], 0]);
    }
    for (let i = 0; i < m; i++) {
      const a = poly[i], b = poly[(i + 1) % m], nn = unit([b[1] - a[1], -(b[0] - a[0]), 0]);
      T.push([[[...a, -h], [...b, -h], [...b, h]], nn, 0]); T.push([[[...a, -h], [...b, h], [...a, h]], nn, 0]);
    }
    return T;
  }
  const SOLIDS = {};
  SOLIDS.sphere = (() => {                         // an icosahedron split twice: 320 faces
    const t = (1 + Math.sqrt(5)) / 2;
    let V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(unit);
    let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let k = 0; k < 2; k++) {
      const F2 = [], mid = new Map(), m = (a, b) => { const key = a < b ? a + ',' + b : b + ',' + a; if (!mid.has(key)) { mid.set(key, V.length); V.push(unit(mul(add(V[a], V[b]), 0.5))); } return mid.get(key); };
      for (const [a, b, c] of F) { const ab = m(a, b), bc = m(b, c), ca = m(c, a); F2.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      F = F2;
    }
    return F.map(([a, b, c]) => [[V[a], V[b], V[c]], null, 0]);
  })();
  SOLIDS.cube = (() => {                           // split along the diagonal plane u = v when divided (the crossed square)
    const T = [], s = [-1, 1];
    const quad = (a, b, c, d, nn) => { T.push([[a, b, c], nn, 0]); T.push([[a, c, d], nn, 0]); };
    quad([1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1], [1, 0, 0]); quad([-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1], [-1, 0, 0]);
    quad([-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1], [0, 1, 0]); quad([-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1], [0, -1, 0]);
    // the caps cut along the diagonal (-1, -1) - (1, 1)
    for (const z of s) {
      const nn = [0, 0, z];
      T.push([z > 0 ? [[-1, -1, z], [1, -1, z], [1, 1, z]] : [[-1, -1, z], [1, 1, z], [1, -1, z]], nn, 0]);
      T.push([z > 0 ? [[-1, -1, z], [1, 1, z], [-1, 1, z]] : [[-1, -1, z], [-1, 1, z], [1, 1, z]], nn, 0]);
    }
    return T.map(([p, nn]) => [p.map(q => mul(q, 0.78)), nn, 0]);
  })();
  const octa = (a, b, c) => {                     // a bipyramid on a square: half widths a (u), b (v), c (n)
    const V = [[a, 0, 0], [-a, 0, 0], [0, b, 0], [0, -b, 0], [0, 0, c], [0, 0, -c]], F = [];
    for (const x of [0, 1]) for (const y of [2, 3]) for (const z of [4, 5]) {
      const tri = [V[x], V[y], V[z]], nn = unit(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0])));
      F.push([dot(nn, add(add(tri[0], tri[1]), tri[2])) < 0 ? [tri[0], tri[2], tri[1]] : tri, null, 0]);
    }
    return F.map(([p]) => [p, unit(cross(sub(p[1], p[0]), sub(p[2], p[0]))), 0]);
  };
  SOLIDS.diamond = octa(1.15, 1.15, 0.8);
  SOLIDS.flatdiamond = octa(1.15, 0.6, 0.6);
  SOLIDS.cone = (() => {                           // its tip toward the anomeric carbon (u); its sides cut at v = 0 when divided
    const T = [], k = 24, h = 1.2, r = 0.95, tip = [h, 0, 0], base = -0.75;
    for (let i = 0; i < k; i++) {
      const a0 = 2 * Math.PI * i / k, a1 = 2 * Math.PI * (i + 1) / k;
      const p0 = [base, r * Math.cos(a0), r * Math.sin(a0)], p1 = [base, r * Math.cos(a1), r * Math.sin(a1)];
      let nn = unit(cross(sub(p1, tip), sub(p0, tip)));
      if (dot(nn, add(p0, p1)) - 2 * base * nn[0] < 0) nn = mul(nn, -1);          // (outward)
      T.push([[tip, p1, p0], nn, 0]);
      T.push([[[base, 0, 0], p0, p1], [-1, 0, 0], 0]);
    }
    return T;
  })();
  SOLIDS.flatbox = prism([[-1.25, -0.55], [1.25, -0.55], [1.25, 0.55], [-1.25, 0.55]], 0.55);
  SOLIDS.star = prism(Array.from({length: 10}, (_, i) => { const a = Math.PI / 2 + i * Math.PI / 5, r = i % 2 ? 0.5 : 1.25; return [r * Math.cos(a), r * Math.sin(a)]; }), 0.42);
  SOLIDS.hexagon = prism(Array.from({length: 6}, (_, i) => { const a = i * Math.PI / 3; return [1.1 * Math.cos(a), 1.1 * Math.sin(a)]; }), 0.5);
  SOLIDS.pentagon = prism(Array.from({length: 5}, (_, i) => { const a = Math.PI / 2 + i * 2 * Math.PI / 5; return [1.15 * Math.cos(a), 1.15 * Math.sin(a)]; }), 0.5);
  // which half a divided symbol's triangle lies in (+1 coloured, -1 white)
  const SIDE = {cube: p => (p[0] - p[1] < 0 ? 1 : -1), diamond: p => (p[1] > 0 ? 1 : -1), cone: p => (p[2] > 0 ? 1 : -1)};

  // the symbols of residues `list` (indices) of trace T: one solid per sugar of the table (others: none)
  function build(T, list, opt = {}) {
    const R = T.residues, ap = T.apix || 1, size = (opt.size || 1.75) / ap, n = R.key.length;
    const by = new Array(n);
    for (let i = 0; i < T.n_atoms; i++) { const r = T.res[i]; (by[r] || (by[r] = [])).push(i); }
    const pos = [], nrm = [], col = [], res = [], symbols = [];
    const white = [255, 255, 255];
    for (const r of list) {
      if (r < 0 || r >= n || !by[r]) continue;
      const t = typeOf(resName(R.key[r])); if (!t) continue;
      const F = frameOf(T, by[r]); if (!F) continue;
      const s = (F.ringRadius ? Math.max(0.8, Math.min(1.4, F.ringRadius * ap / 1.45)) : 1) * size;
      const rgb = hexToRgb(t.color), side = SIDE[t.shape];
      const toW = q => add(F.c, add(add(mul(F.u, q[0] * s), mul(F.v, q[1] * s)), mul(F.n, q[2] * s)));
      const dirW = q => unit(add(add(mul(F.u, q[0]), mul(F.v, q[1])), mul(F.n, q[2])));
      for (const [tri, nn] of SOLIDS[t.shape]) {
        const cen = mul(add(add(tri[0], tri[1]), tri[2]), 1 / 3);
        const c = t.half && side && side(cen) < 0 ? white : rgb;
        for (const q of tri) {
          pos.push(...toW(q));
          const nl = nn === null ? q : nn;
          nrm.push(...dirW(nl));
          col.push(c[0], c[1], c[2], 255); res.push(r);
        }
      }
      symbols.push({r, name: t.name, color: t.color, shape: t.shape, half: t.half, centre: F.c});
    }
    return {pos: new Float32Array(pos), nrm: new Float32Array(nrm), col: new Uint8Array(col), res: new Float32Array(res), n: pos.length / 3, symbols};
  }
  // the bonded residue pairs (T.bonds) with at least one end in list: [r1, r2] once each (links between symbols, or a
  // sugar to the protein: an N- or O-glycosylation site)
  function links(T, list) {
    const on = new Set(list), out = [], seen = new Set(), B = T.bonds || [];
    for (let k = 0; k + 1 < B.length; k += 2) {
      const r1 = T.res[B[k]], r2 = T.res[B[k + 1]];
      if (r1 === r2 || !(on.has(r1) || on.has(r2))) continue;
      const key = Math.min(r1, r2) + ',' + Math.max(r1, r2);
      if (!seen.has(key)) { seen.add(key); out.push([r1, r2, B[k], B[k + 1]]); }
    }
    return out;
  }
  function legend(names) {
    const have = new Set(names);
    return ORDER.filter(n => have.has(n)).map(n => { const [cls, col] = MONO[n], K = CLASS[cls]; return {name: n, color: C[col], shape: K.shape, half: !!K.half}; });
  }
  const isSugar = name => !!typeOf(name);
  return {typeOf, isSugar, build, links, legend, CODES, MONO, CLASS, COLORS: C};
});
