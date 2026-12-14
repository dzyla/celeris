// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Structures panel's arithmetic and geometry (web/modelstructs.js draws the panel; modelstructs.py serves the
// structures): no DOM, no GL, so node runs it (tests/test_structpanel_js.py).
//   rows / state: the panel's rows {id, visible, style ('ribbon' | 'trace' | 'sticks'), colour ('chain' | 'single' | 'b' |
//     'q' | 'dist'), single (PALETTE name), T ({R, t} in A: the view transform, x' = R x + t; null: as in the file)},
//     the active id (the page's own model: its numbers, residue list and Checks), the panel kept per job in the browser
//   moveXyz(xyz, frame, T): a trace's voxel coordinates (frame {apix, origin}) moved by T in A, back in voxels
//   compose(A, B): the transform A after B; invert(T)
//   residueColours(G, T, how, opts): 3 bytes per residue (G = modelgeom.js)
//   geometry(G, T, style, rc, opts): {tris: {pos, nrm, col, res}, caps: {geo, col, n}} - the triangles (a ribbon as a
//     triangle soup) and capsules (sticks, the C-alpha trace) modelview.js setOthers draws; every residue id -1 (never
//     picked: the page's residue list and checks are the active model's)
//   merge(parts): one soup + one capsule set of several structures
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisStructPanel = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  // single colours of a structure (the first is the active model's highlight; the rest in order for the others)
  const PALETTE = [['white', 'White', [235, 235, 235]], ['magenta', 'Magenta', [255, 79, 216]], ['lime', 'Lime', [180, 255, 58]],
    ['cyan', 'Cyan', [58, 242, 255]], ['yellow', 'Yellow', [255, 225, 77]], ['orange', 'Orange', [255, 138, 61]],
    ['violet', 'Violet', [169, 139, 255]], ['mint', 'Mint', [92, 255, 168]], ['salmon', 'Salmon', [255, 128, 128]], ['grey', 'Grey', [160, 168, 176]]];
  const STYLES = [['ribbon', 'Ribbon'], ['trace', 'C-alpha trace'], ['sticks', 'Sticks']];
  const COLOURS = [['single', 'One colour'], ['chain', 'By chain'], ['b', 'By B'], ['q', 'By Q'], ['dist', 'By distance']];
  const DIST_RANGE = [3, 0];                         // distance colouring: 0 A blue (the ramp's good end), >= 3 A red
  const TRACE_R = 0.35, STICK_R = 0.17;             // capsule radii (A)
  const rgbOf = name => (PALETTE.find(p => p[0] === name) || PALETTE[1])[2];
  const nextColour = rows => { const used = new Set(rows.map(r => r.single)); const p = PALETTE.slice(1).find(x => !used.has(x[0])); return (p || PALETTE[1 + rows.length % (PALETTE.length - 1)])[0]; };

  // ---------------------------------------------------------------- transforms (A)
  const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const flat = R => (Array.isArray(R[0]) ? [].concat(...R) : Array.from(R));
  function norm(T) {
    if (!T || !T.R || !T.t) return null;
    const R = flat(T.R), t = Array.from(T.t);
    return R.length === 9 && t.length === 3 && R.concat(t).every(Number.isFinite) ? {R, t} : null;
  }
  function isIdentity(T) {
    const n = norm(T); if (!n) return true;
    return n.R.every((v, k) => Math.abs(v - I3[k]) < 1e-9) && n.t.every(v => Math.abs(v) < 1e-6);
  }
  // A after B: x -> A.R (B.R x + B.t) + A.t
  function compose(A, B) {
    const a = norm(A) || {R: I3, t: [0, 0, 0]}, b = norm(B) || {R: I3, t: [0, 0, 0]}, R = new Array(9), t = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) R[3 * i + j] = a.R[3 * i] * b.R[j] + a.R[3 * i + 1] * b.R[3 + j] + a.R[3 * i + 2] * b.R[6 + j];
      t[i] = a.R[3 * i] * b.t[0] + a.R[3 * i + 1] * b.t[1] + a.R[3 * i + 2] * b.t[2] + a.t[i];
    }
    return {R, t};
  }
  function invert(T) {
    const n = norm(T) || {R: I3, t: [0, 0, 0]}, R = [n.R[0], n.R[3], n.R[6], n.R[1], n.R[4], n.R[7], n.R[2], n.R[5], n.R[8]];
    return {R, t: [0, 1, 2].map(i => -(R[3 * i] * n.t[0] + R[3 * i + 1] * n.t[1] + R[3 * i + 2] * n.t[2]))};
  }
  // voxels of the page's frame -> A -> moved -> voxels
  function moveXyz(xyz, frame, T) {
    const n = norm(T), out = Float32Array.from(xyz);
    if (!n || isIdentity(n)) return out;
    const ap = (frame && frame.apix) || 1, o = (frame && frame.origin) || [0, 0, 0], R = n.R, t = n.t;
    for (let i = 0; i + 2 < out.length; i += 3) {
      const x = xyz[i] * ap + o[0], y = xyz[i + 1] * ap + o[1], z = xyz[i + 2] * ap + o[2];
      out[i] = (R[0] * x + R[1] * y + R[2] * z + t[0] - o[0]) / ap;
      out[i + 1] = (R[3] * x + R[4] * y + R[5] * z + t[1] - o[1]) / ap;
      out[i + 2] = (R[6] * x + R[7] * y + R[8] * z + t[2] - o[2]) / ap;
    }
    return out;
  }
  // a rotation's angle (deg) and the shift's length (A): how far a superposition moved a structure
  function moveSize(T) {
    const n = norm(T); if (!n) return {deg: 0, a: 0};
    const c = Math.max(-1, Math.min(1, (n.R[0] + n.R[4] + n.R[8] - 1) / 2));
    return {deg: Math.acos(c) * 180 / Math.PI, a: Math.hypot(...n.t)};
  }

  // ---------------------------------------------------------------- colours
  // per residue, 3 bytes. how: single (opts.single: a PALETTE name), chain (modelgeom's chain colours from opts.offset on,
  // so two structures by chain differ), b / q (the trace's residues.b / .q on modelgeom's ramp; none: grey), dist (opts.dist:
  // a Map residue 'chain:number' -> distance in A, from a comparison; residues without a partner grey)
  // residues without a value: this panel's grey (modelgeom's no-value colour is lighter, close to the ramp's middle)
  const greyed = (out, vals, grey) => { for (let r = 0; r < vals.length; r++) if (vals[r] == null || !Number.isFinite(+vals[r])) out.set(grey, 3 * r); return out; };
  function residueColours(G, T, how, opts = {}) {
    const R = T.residues || {}, n = (R.key || []).length, out = new Uint8Array(3 * n);
    const grey = [120, 124, 130];
    if (how === 'b' || how === 'q') {
      if (!R[how] || !R[how].some(v => v != null)) { for (let r = 0; r < n; r++) out.set(grey, 3 * r); return out; }
      return greyed(G.residueColors(T, how, null, G.rangeOf(R, how)), R[how], grey);
    }
    if (how === 'dist') {
      const D = opts.dist, vals = (R.key || []).map(k => { if (!D) return null; const c = String(k).split(':').slice(0, 2).join(':'); return D.has(c) ? D.get(c) : null; });
      if (!vals.some(v => v != null)) { for (let r = 0; r < n; r++) out.set(grey, 3 * r); return out; }
      return greyed(G.residueColors({residues: Object.assign({}, R, {dist: vals})}, 'dist', null, opts.range || DIST_RANGE), vals, grey);
    }
    if (how === 'chain') {
      const idx = new Map(), off = opts.offset || 0;
      for (let r = 0; r < n; r++) { const k = R.chain[r]; if (!idx.has(k)) idx.set(k, idx.size); out.set(G.hex(G.CHAIN[(idx.get(k) + off) % G.CHAIN.length]), 3 * r); }
      return out;
    }
    const c = rgbOf(opts.single);
    for (let r = 0; r < n; r++) out.set(c, 3 * r);
    return out;
  }

  // ---------------------------------------------------------------- geometry
  const COARSE_LOD = {sub: 2, ring: 6};             // the moving frames' ribbon of a large other structure (software rendering)
  const ELEM_RGB = {N: [70, 110, 255], O: [255, 60, 50], S: [240, 210, 60], P: [255, 150, 40]};
  // style: ribbon (the cartoon of its chains, ligands / sugars / ions in sticks), trace (C-alpha / P capsules along each
  // chain's runs), sticks (every heavy atom but waters). rc: residue colours. opts.lod: modelgeom ribbonLod
  function geometry(G, T, style, rc, opts = {}) {
    const nres = (T.residues.key || []).length, kinds = G.kinds(T);
    const tris = {pos: new Float32Array(0), nrm: new Float32Array(0), col: new Uint8Array(0), res: new Float32Array(0)};
    let caps = {n: 0, geo: new Float32Array(0), col: new Uint8Array(0)};
    const atomCol = (a, own) => { const e = T.element[a]; return own || !ELEM_RGB[e] ? [rc[3 * T.res[a]], rc[3 * T.res[a] + 1], rc[3 * T.res[a] + 2]] : ELEM_RGB[e]; };
    const fromSticks = (mask, own) => {
      if (!mask.some(v => v)) return {n: 0, geo: new Float32Array(0), col: new Uint8Array(0)};
      const s = G.sticks(T, mask, kinds, {stickR: STICK_R});
      const col = new Uint8Array(8 * s.n);
      for (let k = 0; k < s.n; k++) {
        const a = s.a0[k], b = s.a1[k], pk = s.part[k], ca = atomCol(a, own), cb = atomCol(b, own);
        // (a bond drawn whole: each half its own atom's colour, as FS_CAP takes c0 for the half nearer p0)
        const c0 = pk === 2 ? cb : ca, c1 = pk === 1 ? ca : cb;
        col.set(c0, 8 * k); col[8 * k + 3] = 255; col.set(c1, 8 * k + 4); col[8 * k + 7] = 255;
        s.geo[9 * k + 7] = -1; s.geo[9 * k + 8] = -1;
      }
      return {n: s.n, geo: s.geo, col};
    };
    let lo = null;
    if (style === 'ribbon' && (T.ca || []).length > 1) {
      const ss = G.secondary(T), lod = opts.lod || G.ribbonLod((T.ca || []).length, !!opts.software);
      const soup = L => {
        const r = G.ribbon(T, ss, L);
        const ni = r.ni || (r.idx ? r.idx.length : 0), I = r.idx, P = r.pos, N = r.nrm, RS = r.res;
        const pos = new Float32Array(3 * ni), nrm = new Float32Array(3 * ni), col = new Uint8Array(4 * ni), res = new Float32Array(ni).fill(-1);
        for (let k = 0; k < ni; k++) {
          const v = I[k], rr = Math.max(0, Math.min(nres - 1, Math.round(RS[v])));
          pos[3 * k] = P[3 * v]; pos[3 * k + 1] = P[3 * v + 1]; pos[3 * k + 2] = P[3 * v + 2];
          nrm[3 * k] = N[3 * v]; nrm[3 * k + 1] = N[3 * v + 1]; nrm[3 * k + 2] = N[3 * v + 2];
          col[4 * k] = rc[3 * rr]; col[4 * k + 1] = rc[3 * rr + 1]; col[4 * k + 2] = rc[3 * rr + 2]; col[4 * k + 3] = 255;
        }
        return {pos, nrm, col, res};
      };
      const {pos, nrm, col, res} = soup(lod);
      // opts.coarse: also a coarser ribbon (COARSE_LOD), drawn instead while the view moves (modelview setOthers lo)
      if (opts.coarse && (lod.sub > COARSE_LOD.sub || lod.ring > COARSE_LOD.ring)) lo = soup(COARSE_LOD);
      Object.assign(tris, {pos, nrm, col, res});
      const m = new Uint8Array(T.n_atoms);                 // ligands, sugars, ions beside the cartoon
      for (let i = 0; i < T.n_atoms; i++) { const k = kinds[T.res[i]]; m[i] = k === G.LIGAND || k === G.SUGAR || k === G.ION ? 1 : 0; }
      caps = fromSticks(m, false);
    } else if (style === 'sticks' || (style === 'ribbon')) {     // (a ribbon of fewer than 2 C-alphas: its atoms)
      const m = new Uint8Array(T.n_atoms);
      for (let i = 0; i < T.n_atoms; i++) m[i] = kinds[T.res[i]] === G.WATER ? 0 : 1;
      caps = fromSticks(m, false);
    } else {                                               // trace
      const geo = [], col = [];
      for (const sg of G.segments(T)) {
        for (let k = 1; k < sg.length; k++) {
          const a = sg[k - 1], b = sg[k];
          geo.push(T.xyz[3 * a], T.xyz[3 * a + 1], T.xyz[3 * a + 2], T.xyz[3 * b], T.xyz[3 * b + 1], T.xyz[3 * b + 2], TRACE_R, -1, -1);
          const ca = atomCol(a, true), cb = atomCol(b, true); col.push(ca[0], ca[1], ca[2], 255, cb[0], cb[1], cb[2], 255);
        }
        if (sg.length === 1) { const a = sg[0]; geo.push(T.xyz[3 * a], T.xyz[3 * a + 1], T.xyz[3 * a + 2], T.xyz[3 * a], T.xyz[3 * a + 1], T.xyz[3 * a + 2], TRACE_R * 1.4, -1, -1); const c = atomCol(a, true); col.push(c[0], c[1], c[2], 255, c[0], c[1], c[2], 255); }
      }
      caps = {n: geo.length / 9, geo: new Float32Array(geo), col: new Uint8Array(col)};
    }
    return lo ? {tris, caps, lo} : {tris, caps};
  }
  // parts merged into one draw; lo (the moving frames' triangles): every part's coarse ribbon, or its own where it has none
  function merge(parts) {
    let nv = 0, nc = 0;
    for (const p of parts) { nv += p.tris.pos.length / 3; nc += p.caps.n; }
    const out = {tris: {pos: new Float32Array(3 * nv), nrm: new Float32Array(3 * nv), col: new Uint8Array(4 * nv), res: new Float32Array(nv)},
      caps: {n: nc, geo: new Float32Array(9 * nc), col: new Uint8Array(8 * nc)}};
    let v = 0, c = 0;
    for (const p of parts) {
      const k = p.tris.pos.length / 3;
      out.tris.pos.set(p.tris.pos, 3 * v); out.tris.nrm.set(p.tris.nrm, 3 * v); out.tris.col.set(p.tris.col, 4 * v); out.tris.res.set(p.tris.res, v);
      out.caps.geo.set(p.caps.geo, 9 * c); out.caps.col.set(p.caps.col, 8 * c);
      v += k; c += p.caps.n;
    }
    if (parts.some(p => p.lo)) {
      const L = parts.map(p => p.lo || p.tris), nl = L.reduce((a, t) => a + t.pos.length / 3, 0);
      const lo = {pos: new Float32Array(3 * nl), nrm: new Float32Array(3 * nl), col: new Uint8Array(4 * nl), res: new Float32Array(nl).fill(-1)};
      let w = 0;
      for (const t of L) { lo.pos.set(t.pos, 3 * w); lo.nrm.set(t.nrm, 3 * w); lo.col.set(t.col, 4 * w); w += t.pos.length / 3; }
      out.lo = lo;
    }
    return out;
  }
  // a trace with its xyz replaced (moved), keeping the rest (the geometry builders read T.xyz alone)
  const withXyz = (T, xyz) => Object.assign({}, T, {xyz});

  // ---------------------------------------------------------------- the panel's rows
  function row(id, over = {}, rows = []) {
    return Object.assign({id, visible: true, style: 'ribbon', colour: 'single', single: nextColour(rows), T: null}, over);
  }
  // rows kept for a job: only those the list still has (and files added by hand), each field checked
  function normalize(rows, known) {
    const ok = new Set(known || []), out = [];
    for (const r of rows || []) {
      if (!r || typeof r.id !== 'string' || !r.id || (known && !ok.has(r.id) && !r.added)) continue;
      if (out.some(x => x.id === r.id)) continue;
      out.push({id: r.id, visible: r.visible !== false, style: STYLES.some(s => s[0] === r.style) ? r.style : 'ribbon',
        colour: COLOURS.some(s => s[0] === r.colour) ? r.colour : 'single', single: PALETTE.some(p => p[0] === r.single) ? r.single : nextColour(out),
        T: norm(r.T), added: !!r.added, label: typeof r.label === 'string' ? r.label.slice(0, 200) : undefined});
    }
    return out;
  }
  // chain pairs for a chain-to-chain superposition: the chains picked on each side, in order (equal numbers), else null
  function chainPairs(a, b) {
    a = (a || []).filter(Boolean); b = (b || []).filter(Boolean);
    if (!a.length || !b.length) return null;
    if (a.length !== b.length) throw new Error(`pick as many chains on each side (${a.length} and ${b.length})`);
    return a.map((x, k) => [x, b[k]]);
  }
  // the comparison's per residue distances as a Map 'chain:number' -> A (of structure b)
  const distMap = cmp => { const m = new Map(); if (cmp && cmp.residues) cmp.residues.b.forEach((k, i) => m.set(k, cmp.residues.dist[i])); return m; };
  const fmtA = v => (v == null || !Number.isFinite(+v) ? '–' : `${(+v).toFixed(2)} Å`);
  return {PALETTE, STYLES, COLOURS, DIST_RANGE, rgbOf, nextColour, norm, isIdentity, compose, invert, moveXyz, moveSize, residueColours, geometry, merge,
          withXyz, row, normalize, chainPairs, distMap, fmtA};
});
