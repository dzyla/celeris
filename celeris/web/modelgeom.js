// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The atomic model as data for the 3D view (modelview.js): no DOM, no GL, so node runs it too (tests/test_modelgeom.py).
// Input: model_trace.json (modelval.write_trace): xyz in map-file voxels, element, res, ca, bonds, residues {key "A:735:HIS",
// chain, q, cc}. Nothing here needs more than that, so every older job's trace works.
//   kinds(T): each residue protein / nucleic / water / ion / sugar / ligand (by its name; alone in a residue: ion)
//   segments(T): runs of consecutive CA / P atoms of one chain
//   secondary(T): 0 coil, 1 helix, 2 strand per residue, from the C-alpha geometry (P-SEA, Labesse 1997: its distances;
//     a strand also needs a neighbour strand within 5.6 A: a lone stretched loop is no sheet)
//   ribbon(T, ss, lod, shape): a triangle mesh (voxels), ring by ring along each segment; shape: the cartoon's form
//     (CARTOON: sizes in A, cross-section, tube helices, arrows), one for all or {styles: [...], of: style per residue}
//   ribbonCaps(rib, shown), bridges(T, rib, shown, stick): where a residue's ribbon meets a neighbour that is not on it
//   backboneLeft(T, kinds, show, cartoon): the layered display's rule - a residue's backbone left to its cartoon, the
//     side chain tethered to the ribbon's centre point (ribbon().centre)
//   sticks(T, mask, ...): capsules (bonds) and spheres (lone atoms) of the atoms in a mask, focus and context sides
//   CONTEXT, contextOf, contextFog: how the model around a residue in focus is drawn
//   nearResidues(T, r, radius_a, n): the residues around a residue
//   nearPoint(T, p, radius_a): the residues around a point (the view's centre)
//   zoneWeights(T, mask, radius_a, head): the map's zone as weights on the shown grid, only the box they need
//   badResidues(R, q_expected): the report's residues to check, each problem by modelgeom.py's rules (residueProblems, PROBLEMS);
//   modelProblems(S, restrained, R): the whole model's numbers outside their range (Rama-Z, rmsZ, clash score)
//   fixesFor(items): the editor's tools for a residue's problems, the one to try first at [0]; nextProblem: n / p's step
//   waterSites(sites, f, placed): Find waters' candidates that pass the sliders, waters added since counted
//   waterBreaks(W, f): the model's waters (check_waters numbers) that break a slider's rule, each rule with its numbers
//   nucleotides(T), baseFrame, basePairs, nucleicGeometry, baseColours: nucleic-acid bases as slabs, filled rings, a ladder
//     of base pairs or stubs over the backbone tube (Studio's nucleotides; modelview buildNuc)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisModelGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const PROTEIN = 0, NUCLEIC = 1, WATER = 2, ION = 3, SUGAR = 4, LIGAND = 5;
  const AA = new Set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE SEC PYL HYP SEP TPO PTR CSO MLY UNK'.split(' '));
  const NA = new Set('A C G U T I N DA DC DG DT DU DI DN PSU 5MC 5MU 7MG 1MA 2MG M2G OMC OMG H2U YYG'.split(' '));
  const WAT = new Set('HOH WAT H2O DOD SOL'.split(' '));
  // the sugar codes: sugars.js (the same table as snfg.js's symbols)
  const SGM = typeof module === 'object' && module.exports ? require('./sugars.js') : (typeof self !== 'undefined' ? self : this).CelerisSugars;
  if (!SGM) throw new Error('modelgeom.js needs sugars.js loaded first');
  const SUG = new Set(Object.keys(SGM.CODES));

  const resName = key => { const s = String(key); const i = s.lastIndexOf(':'); return i < 0 ? s : s.slice(i + 1).trim().toUpperCase(); };

  // the atoms of each residue: start[r] .. start[r + 1] into order
  function atomsByResidue(T) {
    const nr = (T.residues.key || []).length, start = new Int32Array(nr + 2), res = T.res;
    for (let i = 0; i < T.n_atoms; i++) start[res[i] + 1]++;
    for (let r = 0; r <= nr; r++) start[r + 1] += start[r];
    const fill = start.slice(), order = new Int32Array(T.n_atoms);
    for (let i = 0; i < T.n_atoms; i++) order[fill[res[i]]++] = i;
    return {start, order};
  }

  function kinds(T) {
    const keys = T.residues.key || [], out = new Uint8Array(keys.length), by = atomsByResidue(T);
    const bb = new Map();
    for (const a of T.ca || []) bb.set(T.res[a], T.element[a]);
    for (let r = 0; r < keys.length; r++) {
      const n = resName(keys[r]), na = by.start[r + 1] - by.start[r];
      if (WAT.has(n)) out[r] = WATER;
      else if (bb.has(r)) out[r] = bb.get(r) === 'P' ? NUCLEIC : PROTEIN;
      else if (AA.has(n)) out[r] = PROTEIN;
      else if (NA.has(n)) out[r] = NUCLEIC;
      else if (SUG.has(n)) out[r] = SUGAR;
      else out[r] = na === 1 ? ION : LIGAND;
    }
    return out;
  }

  const dist3 = (X, a, b) => Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]);

  // runs of backbone atoms: same chain, next atom within 4.6 A (CA) / 8 A (P). T.segments given: those (modelview.js
  // setFrames: the frames of a motion with the breaks of all of them, so every frame's ribbon has the same mesh)
  function segments(T) {
    if (T.segments) return T.segments;
    const out = [], ca = T.ca || [], chain = T.residues.chain || [], ap = T.apix || 1;
    let cur = [];
    for (let k = 0; k < ca.length; k++) {
      const a = ca[k];
      if (cur.length) {
        const b = cur[cur.length - 1];
        const lim = T.element[b] === 'P' ? 8.0 : 4.6;
        if (chain[T.res[a]] !== chain[T.res[b]] || dist3(T.xyz, a, b) * ap > lim) { out.push(cur); cur = []; }
      }
      cur.push(a);
    }
    if (cur.length) out.push(cur);
    return out;
  }

  // a grid over points (Float64 or plain [x, y, z, ...]) for neighbour searches; cell in the points' units
  function grid(P, idx, cell) {
    const m = new Map(), key = (x, y, z) => (Math.floor(x / cell) + 1024) * 4194304 + (Math.floor(y / cell) + 1024) * 2048 + (Math.floor(z / cell) + 1024);
    for (const i of idx) { const k = key(P[3 * i], P[3 * i + 1], P[3 * i + 2]); const c = m.get(k); if (c) c.push(i); else m.set(k, [i]); }
    return {
      near(x, y, z, fn) {
        const cx = Math.floor(x / cell), cy = Math.floor(y / cell), cz = Math.floor(z / cell);
        for (let a = cx - 1; a <= cx + 1; a++) for (let b = cy - 1; b <= cy + 1; b++) for (let c = cz - 1; c <= cz + 1; c++) {
          const l = m.get((a + 1024) * 4194304 + (b + 1024) * 2048 + (c + 1024));
          if (l) for (let i = 0; i < l.length; i++) fn(l[i]);
        }
      },
    };
  }

  function secondary(T, {hw = [0.7, 0.8, 1.0], sw = [0.8, 1.2, 1.4], pair = 5.6} = {}) {
    const nr = (T.residues.key || []).length, ss = new Uint8Array(nr), ap = T.apix || 1, X = T.xyz;
    const strandAt = [];                         // strand candidates, as positions of the segments
    const inRange = (d, c, w) => Math.abs(d - c) <= w;
    const candidates = [];
    for (const seg of segments(T)) {
      if (T.element[seg[0]] === 'P' || seg.length < 4) continue;
      const n = seg.length, D = (i, j) => dist3(X, seg[i], seg[j]) * ap;
      const hl = new Uint8Array(n), st = new Uint8Array(n);
      for (let i = 0; i + 3 < n; i++) {
        const d2 = D(i, i + 2), d3 = D(i, i + 3), d4 = i + 4 < n ? D(i, i + 4) : null;
        if (inRange(d2, 5.5, hw[0]) && inRange(d3, 5.3, hw[1]) && (d4 === null || inRange(d4, 6.4, hw[2]))) hl[i] = 1;
        if (inRange(d2, 6.7, sw[0]) && inRange(d3, 9.9, sw[1]) && (d4 === null || inRange(d4, 12.4, sw[2]))) st[i] = 1;
      }
      const mark = (i0, i1, v) => { for (let i = i0; i <= i1 && i < n; i++) ss[T.res[seg[i]]] = v; };
      let i = 0;
      while (i < n) {                            // runs of two or more: helix i .. i + 3 at each
        if (!hl[i]) { i++; continue; }
        let j = i; while (j + 1 < n && hl[j + 1]) j++;
        if (j > i) mark(i, j + 3, 1);
        i = j + 1;
      }
      i = 0;
      while (i < n) {
        if (!st[i]) { i++; continue; }
        let j = i; while (j + 1 < n && st[j + 1]) j++;
        if (j > i) for (let k = i; k <= Math.min(n - 1, j + 2); k++) if (!ss[T.res[seg[k]]]) { candidates.push(seg[k]); }
        i = j + 1;
      }
    }
    // a strand has a neighbour: a C-alpha of another stretch within 4.0 - 5.6 A, more than 2 residues along or another chain
    const g = grid(X.map ? X : Array.from(X), candidates, (pair + 0.4) / ap);
    const chain = T.residues.chain || [];
    const paired = new Set();
    for (const a of candidates) {
      g.near(X[3 * a], X[3 * a + 1], X[3 * a + 2], b => {
        if (a === b) return;
        const ra = T.res[a], rb = T.res[b];
        if (chain[ra] === chain[rb] && Math.abs(ra - rb) <= 2) return;
        const d = dist3(X, a, b) * ap;
        if (d >= 4.0 && d <= pair) { paired.add(a); paired.add(b); }
      });
    }
    for (const a of candidates) if (paired.has(a)) ss[T.res[a]] = 2;
    // a lone strand residue between coils is none; a one-residue gap in a strand or helix is closed
    for (const seg of segments(T)) {
      const R = seg.map(a => T.res[a]);
      for (let i = 1; i + 1 < R.length; i++) if (ss[R[i]] === 0 && ss[R[i - 1]] && ss[R[i - 1]] === ss[R[i + 1]]) ss[R[i]] = ss[R[i - 1]];
      for (let i = 0; i < R.length;) {
        const v = ss[R[i]]; let j = i; while (j + 1 < R.length && ss[R[j + 1]] === v) j++;
        if (v === 2 && j - i + 1 < 3) for (let k = i; k <= j; k++) ss[R[k]] = 0;
        if (v === 1 && j - i + 1 < 4) for (let k = i; k <= j; k++) ss[R[k]] = 0;
        i = j + 1;
      }
    }
    return ss;
  }

  const norm = v => { const L = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / L, v[1] / L, v[2] / L]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

  // detail by size: rings per residue, points per ring (even: the cross-section's two round edges, ring / 2 points each).
  // Triangles = residues x sub x ring x 2: 1BRS (400 residues) 128 k, beta-gal 6CVM (4,092) 590 k, 30,000 residues 2.4 M.
  // At 6 x 8 below 10,000 residues (the earlier setting) the strands' and helices' edges showed facets
  // and the coil was an octagon at a close-up
  function ribbonLod(nres, software = false) {
    if (software) return nres > 6000 ? {sub: 2, ring: 8} : {sub: 4, ring: 10};
    return nres > 30000 ? {sub: 3, ring: 8} : nres > 10000 ? {sub: 4, ring: 10} : nres > 3000 ? {sub: 6, ring: 12} : {sub: 10, ring: 16};
  }

  // half width, half thickness (A): coil, helix, strand. The cross-section is a stadium: flat faces and round edges of the
  // half thickness (a circle when both are equal - the coil), so a helix or strand reads as a thin band with a crisp face
  // and edge. Before model-render-quality: an ellipse 2.4 x 0.52 A (a lens: no flat face, a bright line along the middle)
  // and a coil of 0.64 A across
  // The cartoon's form (A, full sizes; a model's own: ribbon's shape, the Studio's cartoon style): helices and strands
  // width x thickness (the half sizes above), the coil's and the nucleic-acid tube's diameter, a strand's arrow (its width
  // at the shoulder), the cross-section of helices and strands (stadium; oval: an ellipse, the look before
  // model-render-quality; rect: a rounded rectangle, a superellipse of power 6), helices as flat ribbons or as tubes (a
  // cylinder of diameter tube along the helix's axis)
  const CARTOON = Object.freeze({width: 2.3, thickness: 0.44, coil: 0.48, nucleic: 1.4, arrows: true, arrow_width: 4.0,
    xsection: 'stadium', helix: 'ribbon', tube: 4.0});
  const XSECTION = {stadium: 0, oval: 2, rect: 6};    // (a ring's profile: 0 the stadium, else the superellipse's power)

  // the axis points of a helix's C-alphas C[i .. e] (a run of 4+): each C-alpha moved along the bisector of its bonds
  // (unit u_j, toward the axis) by the radius r; r from consecutive bisectors, r = |d - (d.h) h| / |u_j+1 - u_j| (d the
  // step between the C-alphas, h the axis's direction u_j x u_j+1): 2.3 A for an alpha helix, 1.9 A for a 3-10 one. Only
  // where the C-alpha angle is helical (|bisector| > 0.8, the angle below ~133 deg) and r is within 1.4 .. 3.2 A; the run's
  // median r for all; the points between taken from their neighbours and the ends continued from the next two. Fewer
  // than three quarters of the pairs that can have bisectors helical (a run set to helix by hand on extended residues):
  // the C-alphas themselves
  function tubeAxis(C, i, e, ap) {
    const U = [], ok = [];
    for (let j = i; j <= e; j++) {
      if (j < 1 || j + 1 >= C.length) { U[j] = null; continue; }
      const b = add3(norm(sub(C[j - 1], C[j])), norm(sub(C[j + 1], C[j]))), L = Math.hypot(...b);
      U[j] = L > 0.8 ? b.map(v => v / L) : null;
    }
    const rs = [];
    for (let j = i; j < e; j++) {
      if (!U[j] || !U[j + 1]) continue;
      const hx = norm(cross(U[j], U[j + 1])), d = sub(C[j + 1], C[j]).map(v => v * ap), dh = dot(d, hx);
      const perp = Math.hypot(d[0] - hx[0] * dh, d[1] - hx[1] * dh, d[2] - hx[2] * dh), du = Math.hypot(...sub(U[j + 1], U[j]));
      const r = du > 1e-3 ? perp / du : 0;
      if (r >= 1.4 && r <= 3.2) { rs.push(r); ok[j] = ok[j + 1] = true; }
    }
    // (of the pairs that can have both bisectors: a chain's end residue has none - a helix at the end of a chain is judged
    // by its inner residues, the ends then continued from them)
    let can = 0; for (let j = i; j < e; j++) if (j >= 1 && j + 2 < C.length) can++;
    const A = [];
    if (!can || rs.length < 0.75 * can) { for (let j = i; j <= e; j++) A[j] = C[j].slice(); return A; }
    rs.sort((a, b) => a - b);
    const r = rs[rs.length >> 1] / ap;
    for (let j = i; j <= e; j++) A[j] = ok[j] ? [0, 1, 2].map(k => C[j][k] + U[j][k] * r) : null;
    for (let j = i; j <= e; j++) {                  // (a point between: from its nearest axis points on either side)
      if (A[j]) continue;
      let a = j - 1, b = j + 1; while (a >= i && !A[a]) a--; while (b <= e && !A[b]) b++;
      if (a >= i && b <= e) { const t = (j - a) / (b - a); A[j] = [0, 1, 2].map(k => A[a][k] * (1 - t) + A[b][k] * t); }
    }
    let f = i; while (!A[f]) f++;
    let l = e; while (!A[l]) l--;
    for (let j = f - 1; j >= i; j--) A[j] = [0, 1, 2].map(k => 2 * A[j + 1][k] - A[j + 2][k]);
    for (let j = l + 1; j <= e; j++) A[j] = [0, 1, 2].map(k => 2 * A[j - 1][k] - A[j - 2][k]);
    return A;
  }

  // ---------------------------------------------------------------- the modern cartoon (style 'modern')
  // The flat bands above (style 'flat_band', read also as 'classic') stay as they were (scenes saved before the modern one draw with them, pixel for pixel). The modern
  // one: the same Catmull-Rom spline through the C-alphas (a residue in sticks still meets its ribbon at its C-alpha), but
  //   - frames: a rotation-minimising frame along the samples (double reflection, Wang et al. 2008) and each residue's side
  //     (its peptide plane) as an angle in it, unwrapped modulo 180 deg (a band is the same turned over) and interpolated
  //     with the spline: no flip, no twist faster in the middle of a residue (the flat bands' lerp of side vectors);
  //   - strands straightened through the pleat (smooth 0 .. 1: 1-2-1 over the strand and its ends, then once more inside)
  //     and their sides smoothed; arrowheads with a flat back face (own vertices: a crisp edge) and side normals tilted by
  //     the taper;
  //   - one ring layout for every cross-section (MODERN_XS): rounded rectangle (rect: corners of radius bevel), stadium,
  //     oval, barbell (round edges, a bar of bar_scale x thickness), the coil's circle - so a helix flows into the coil
  //     through rings that blend (smoothstep) without a cap or crack inside, normals tilted by the change of width;
  //   - helices as ribbons or tubes (tubeAxis), coil as round tubes; colour sharp (each residue its own, two rings at the
  //     boundary) or blended (C-alpha to C-alpha);
  //   - quality: auto (by size, as ribbonLod) or low / medium / high / max (MODERN_QUALITY: rings per residue, points
  //     per corner).
  // Triangles = residues x sub x (4 q + 2 f) x 2 (f: a barbell's points per face).
  const CARTOON_MODERN = Object.freeze({style: 'modern', width: 2.4, thickness: 0.7, coil: 0.7, nucleic: 1.4, arrows: true,
    arrow_width: 4.0, xsection: 'rect', helix: 'ribbon', tube: 4.0, bevel: 0.3, bar_scale: 0.5, smooth: 1, colors: 'sharp',
    quality: 'auto'});
  const MODERN_QUALITY = {low: {sub: 4, q: 2}, medium: {sub: 6, q: 3}, high: {sub: 10, q: 4}, max: {sub: 16, q: 6}};
  // the tube look: the backbone as one uniform tube through the C-alphas (phosphates for
  // nucleic acids) - the modern builder's coil with a constant radius, no helices, strands or arrows (every residue of
  // the look drawn as coil); radius in A (a thin trace: 0.25 - 0.4)
  const CARTOON_TUBE = Object.freeze(Object.assign({}, CARTOON_MODERN, {style: 'tube', radius: 0.8, arrows: false}));
  const CARTOON_STYLES = ['modern', 'flat_band', 'tube'];
  const CARTOON_ALIASES = {classic: 'flat_band'};        // (viewspec.py CHOICE_ALIASES: a style's old name)
  // a style's sizes and choices: the given over its style's defaults (CARTOON: flat_band, CARTOON_MODERN: modern,
  // CARTOON_TUBE: tube - its coil and nucleic-acid tube both 2 x radius)
  const cartoonOf = x => {
    if (x && Object.hasOwn(CARTOON_ALIASES, x.style)) x = Object.assign({}, x, {style: CARTOON_ALIASES[x.style]});
    const s = Object.assign({}, x && x.style === 'flat_band' ? CARTOON : x && x.style === 'tube' ? CARTOON_TUBE : CARTOON_MODERN, x || {});
    if (s.style === 'tube') { const r = Math.max(0.05, +s.radius || CARTOON_TUBE.radius); s.coil = s.nucleic = 2 * r; s.helix = 'ribbon'; s.arrows = false; }
    return s;
  };

  // the ring's profile: 4 q + 2 f points, in order: corner (+x +y) q, top face f (x from + to -), corner (-x +y) q,
  // corner (-x -y) q, bottom face f, corner (+x -y) q. kind 0: rounded rectangle (w, h, corner radius rc; the stadium:
  // rc = h), 1: ellipse (the coil's circle: w = h), 2: barbell (round edges of radius h, the bar's half thickness bar x h).
  // Out: x, y, nx, ny per point (A)
  function modernProfile(kind, w, h, rc, bar, q, f, out) {
    const M = 4 * q + 2 * f;
    if (kind === 1) {                            // (evenly over the ring; the first point just above +x)
      for (let m = 0; m < M; m++) {
        const b = 2 * Math.PI * (m + 0.5) / M, c = Math.cos(b), s = Math.sin(b), gx = c / w, gy = s / h, L = Math.hypot(gx, gy);
        out[4 * m] = w * c; out[4 * m + 1] = h * s; out[4 * m + 2] = gx / L; out[4 * m + 3] = gy / L;
      }
      return out;
    }
    if (kind === 2) rc = h;
    rc = Math.max(1e-4, Math.min(rc, w, h));
    const SX = [1, -1, -1, 1], SY = [1, 1, -1, -1], ex = w - rc, ey = h - rc;
    let m = 0;
    const face = top => {
      for (let k = 1; k <= f; k++) {
        const x = (top ? 1 : -1) * ex * (1 - 2 * k / (f + 1));
        let y = h, nx = 0, ny = 1;
        if (kind === 2 && ex > 1e-6) {
          // the bar: from the edge's top (y = h, level) down to bar x h in the middle, a smoothstep in |x| / ex
          const d = Math.abs(x) / ex, g = Math.max(0, Math.min(1, (d - 0.3) / 0.7)), e = g * g * (3 - 2 * g);
          const de = (d > 0.3 && d < 1) ? 6 * g * (1 - g) / 0.7 : 0;
          y = h * (bar + (1 - bar) * e);
          const slope = h * (1 - bar) * de / ex * Math.sign(x);     // dy/dx
          const L = Math.hypot(slope, 1); nx = -slope / L; ny = 1 / L;
        }
        if (!top) { y = -y; ny = -ny; }
        out[4 * m] = x; out[4 * m + 1] = y; out[4 * m + 2] = nx; out[4 * m + 3] = ny; m++;   // (bottom: the top mirrored in y)
      }
    };
    for (let c = 0; c < 4; c++) {
      for (let j = 0; j < q; j++) {
        const a = (c + (q > 1 ? j / (q - 1) : 0.5)) * Math.PI / 2, ca = Math.cos(a), sa = Math.sin(a);
        out[4 * m] = SX[c] * ex + rc * ca; out[4 * m + 1] = SY[c] * ey + rc * sa; out[4 * m + 2] = ca; out[4 * m + 3] = sa; m++;
      }
      if (c === 0) face(true);
      if (c === 2) face(false);
    }
    return out;
  }
  const MODERN_XS = {rect: 0, stadium: 0, oval: 1, barbell: 2};

  // one segment's modern ribbon into the ribbon's arrays (o: pos, nrm, res, idx, cuts, nv, mix, anchor); see above
  function modernSegment(o, T, seg, ss, sty, lod, firstO) {
    const X = T.xyz, ap = T.apix || 1, n = seg.length, R = seg.map(a => T.res[a]);
    const nuc = T.element[seg[0]] === 'P', s0 = sty(R[0]);
    // (auto: the level of detail's points per ring as 4 q + 2 f - 16: 4 a corner; 10: 2 a corner and a point on each face)
    const Q = s0.quality && MODERN_QUALITY[s0.quality] && !lod.preview ? MODERN_QUALITY[s0.quality]
      : {sub: lod.sub, q: Math.max(1, Math.floor(lod.ring / 4)), f: Math.max(0, (lod.ring - 4 * Math.max(1, Math.floor(lod.ring / 4))) >> 1)};
    const K = Math.max(1, Q.sub), q = Q.q;
    let bars = false;
    for (let i = 0; i < n && !bars; i++) { const t = ss[R[i]]; bars = !nuc && (t === 1 || t === 2) && sty(R[i]).xsection === 'barbell'; }
    const f = bars ? Math.max(3, q + 1, Q.f || 0) : Q.f || 0, M = 4 * q + 2 * f;
    const P = a => [X[3 * a], X[3 * a + 1], X[3 * a + 2]];
    const C0 = seg.map(P), C = C0.map(p => p.slice()), isS = i => !nuc && ss[R[i]] === 2;
    // strands straightened: 1-2-1 over each strand residue (its ends with their coil neighbours), then once more over the
    // strand's inner residues; smooth (0 .. 1) of the way from the C-alphas to that
    if (!nuc) {
      const C1 = C0.map(p => p.slice());
      for (let i = 1; i + 1 < n; i++) if (isS(i)) for (let k = 0; k < 3; k++) C1[i][k] = 0.25 * C0[i - 1][k] + 0.5 * C0[i][k] + 0.25 * C0[i + 1][k];
      const C2 = C1.map(p => p.slice());
      for (let i = 1; i + 1 < n; i++) if (isS(i) && isS(i - 1) && isS(i + 1)) for (let k = 0; k < 3; k++) C2[i][k] = 0.25 * C1[i - 1][k] + 0.5 * C1[i][k] + 0.25 * C1[i + 1][k];
      for (let i = 0; i < n; i++) if (isS(i)) {
        const s = Math.max(0, Math.min(1, +sty(R[i]).smooth));
        for (let k = 0; k < 3; k++) C[i][k] = C0[i][k] + s * (C2[i][k] - C0[i][k]);
      }
    }
    // tube helices (as classic: the axis by tubeAxis, smoothed 1 2 1)
    const tubeRes = new Uint8Array(n);
    if (!nuc) for (let i = 0; i < n; i++) {
      if (ss[R[i]] !== 1 || sty(R[i]).helix !== 'tube' || (i > 0 && ss[R[i - 1]] === 1 && sty(R[i - 1]).helix === 'tube')) continue;
      let e = i; while (e + 1 < n && ss[R[e + 1]] === 1 && sty(R[e + 1]).helix === 'tube') e++;
      if (e - i + 1 >= 4) {
        const A = tubeAxis(C0, i, e, ap);
        for (let j = i; j <= e; j++) C[j] = j === i || j === e ? A[j] : [0, 1, 2].map(k => 0.25 * A[j - 1][k] + 0.5 * A[j][k] + 0.25 * A[j + 1][k]);
        for (let j = i; j <= e; j++) tubeRes[j] = 1;
      }
      i = e;
    }
    // each residue's side: in its peptide plane across the chain (its first O); without one (a C-alpha trace, nucleic
    // acids) along the normal of the C-alphas' bend (a helix's axis: the band's face then looks outward, as with the O)
    const S = [];
    for (let i = 0; i < n; i++) {
      const a = i + 1 < n ? sub(C[i + 1], C[i]) : sub(C[i], C[i - 1]);
      const ob = nuc ? -1 : firstO(R[i]);
      let side = null;
      if (ob >= 0) side = cross(cross(a, sub(P(ob), C0[i])), a);
      else if (i > 0 && i + 1 < n) { const nn = cross(sub(C0[i], C0[i - 1]), sub(C0[i + 1], C0[i])); const ta = norm(a), d = dot(nn, ta); side = [nn[0] - ta[0] * d, nn[1] - ta[1] * d, nn[2] - ta[2] * d]; }
      if (!side || Math.hypot(...side) < 1e-6) side = S.length ? S[S.length - 1] : cross(a, Math.abs(a[0]) < 0.9 * Math.hypot(...a) ? [1, 0, 0] : [0, 1, 0]);
      side = norm(side);
      if (S.length && dot(side, S[S.length - 1]) < 0) side = side.map(x => -x);
      S.push(side);
    }
    if (!nuc) {                                     // (a strand's sides smoothed through the pleat, 1-2-1)
      const S0 = S.map(s => s.slice());
      for (let i = 1; i + 1 < n; i++) if (isS(i) && isS(i - 1) && isS(i + 1)) S[i] = norm([0, 1, 2].map(k => S0[i - 1][k] + 2 * S0[i][k] + S0[i + 1][k]));
    }
    // the profile of residue i: [kind, w, h, rc, bar] (A, half sizes)
    const spec = i => {
      const st = sty(R[i]), t = ss[R[i]];
      if (nuc) return [1, st.nucleic / 2, st.nucleic / 2, 0, 1];
      if (tubeRes[i]) return [1, st.tube / 2, st.tube / 2, 0, 1];
      if (t === 1 || t === 2) {
        const w = st.width / 2, h = Math.min(st.thickness / 2, w), x = st.xsection;
        const kind = MODERN_XS[x] != null ? MODERN_XS[x] : 0;
        return [kind, w, h, x === 'stadium' ? h : Math.max(0.02, +st.bevel || 0), Math.max(0.1, Math.min(1, +st.bar_scale || 0.5))];
      }
      return [1, st.coil / 2, st.coil / 2, 0, 1];
    };
    const cache = new Map(), profOf = sp => {
      const k = sp.join(',');
      let p = cache.get(k);
      if (!p) { p = modernProfile(sp[0], sp[1], sp[2], sp[3], sp[4], q, f, new Float64Array(4 * M)); cache.set(k, p); }
      return p;
    };
    const SP = []; for (let i = 0; i < n; i++) SP.push(spec(i));
    const PR = SP.map(profOf);
    // the samples: per residue step i, u = k / K (and 0.5: the residues' boundary), u = 1 at the segment's end
    const us = [];
    for (let k = 0; k < K; k++) { if (K % 2 && k === (K + 1) / 2) us.push(0.5); us.push(k / K); }
    if (K % 2 && K === 1) us.push(0.5);
    const ns = (n - 1) * us.length + 1;
    const sp_ = new Float64Array(3 * ns), st_ = new Float64Array(3 * ns), sl = new Float64Array(ns), si = new Int32Array(ns), su = new Float64Array(ns);
    let S_ = 0;
    for (let i = 0; i + 1 < n; i++) {
      const p0 = C[Math.max(0, i - 1)], p1 = C[i], p2 = C[i + 1], p3 = C[Math.min(n - 1, i + 2)];
      const last = i + 2 === n, list = last ? us.concat([1]) : us;
      for (const u of list) {
        const u2 = u * u, u3 = u2 * u;
        let L = 0;
        for (let c = 0; c < 3; c++) {
          const a1 = p2[c] - p0[c], a2 = 2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c], a3 = 3 * p1[c] - p0[c] - 3 * p2[c] + p3[c];
          sp_[3 * S_ + c] = 0.5 * (2 * p1[c] + a1 * u + a2 * u2 + a3 * u3);
          const d = 0.5 * (a1 + 2 * a2 * u + 3 * a3 * u2); st_[3 * S_ + c] = d; L += d * d;
        }
        L = Math.sqrt(L) || 1;
        for (let c = 0; c < 3; c++) st_[3 * S_ + c] /= L;
        sl[S_] = L * ap; si[S_] = i; su[S_] = u; S_++;
      }
    }
    // the rotation-minimising frame (r: the reference side) by double reflection, from residue 0's side
    const rf = new Float64Array(3 * ns);
    {
      const t0 = [st_[0], st_[1], st_[2]], d = dot(S[0], t0);
      let r = [S[0][0] - t0[0] * d, S[0][1] - t0[1] * d, S[0][2] - t0[2] * d];
      if (Math.hypot(...r) < 1e-6) r = cross(t0, Math.abs(t0[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
      r = norm(r);
      rf[0] = r[0]; rf[1] = r[1]; rf[2] = r[2];
      let rx = r[0], ry = r[1], rz = r[2];
      for (let k = 0; k + 1 < ns; k++) {
        const k3 = 3 * k, v1x = sp_[k3 + 3] - sp_[k3], v1y = sp_[k3 + 4] - sp_[k3 + 1], v1z = sp_[k3 + 5] - sp_[k3 + 2], c1 = v1x * v1x + v1y * v1y + v1z * v1z;
        let lx = rx, ly = ry, lz = rz, tx = st_[k3], ty = st_[k3 + 1], tz = st_[k3 + 2];
        const nx = st_[k3 + 3], ny = st_[k3 + 4], nz = st_[k3 + 5];
        if (c1 > 1e-12) {
          const a = 2 / c1 * (v1x * rx + v1y * ry + v1z * rz), b = 2 / c1 * (v1x * tx + v1y * ty + v1z * tz);
          lx -= a * v1x; ly -= a * v1y; lz -= a * v1z; tx -= b * v1x; ty -= b * v1y; tz -= b * v1z;
        }
        const v2x = nx - tx, v2y = ny - ty, v2z = nz - tz, c2 = v2x * v2x + v2y * v2y + v2z * v2z;
        if (c2 > 1e-12) { const a = 2 / c2 * (v2x * lx + v2y * ly + v2z * lz); lx -= a * v2x; ly -= a * v2y; lz -= a * v2z; }
        const dd = lx * nx + ly * ny + lz * nz;     // (kept exactly perpendicular and unit)
        lx -= nx * dd; ly -= ny * dd; lz -= nz * dd;
        const L = Math.hypot(lx, ly, lz) || 1; rx = lx / L; ry = ly / L; rz = lz / L;
        rf[k3 + 3] = rx; rf[k3 + 4] = ry; rf[k3 + 5] = rz;
      }
    }
    // each residue's side as an angle in that frame (at its own sample), unwrapped modulo pi; a tube helix's held. With
    // a reference (ribbon's ref: the side this residue was drawn with before) the angle is turned by pi where its side
    // points away from that one (o.facing), so a motion's frames keep their bands' signs
    const th = new Float64Array(n), at = i => (i + 1 < n ? i * us.length : ns - 1);
    for (let i = 0; i < n; i++) {
      const k = at(i), t = [st_[3 * k], st_[3 * k + 1], st_[3 * k + 2]], r = [rf[3 * k], rf[3 * k + 1], rf[3 * k + 2]], b = cross(t, r);
      let a = Math.atan2(dot(S[i], b), dot(S[i], r));
      const held = i > 0 && tubeRes[i] && tubeRes[i - 1];
      if (i > 0) { a -= Math.PI * Math.round((a - th[i - 1]) / Math.PI); if (held) a = th[i - 1]; }
      if (!held) {
        const d = [0, 1, 2].map(c => Math.cos(a) * r[c] + Math.sin(a) * b[c]);
        if (o.facing(d, R[i], d) !== d) a += i > 0 && a < th[i - 1] ? Math.PI : -Math.PI;
      }
      o.side(R[i], [0, 1, 2].map(c => Math.cos(a) * r[c] + Math.sin(a) * b[c]));
      th[i] = a;
    }
    const pos = o.pos, nrm = o.nrm, res = o.res, idx = o.idx;
    const blendOn = s0.colors === 'blend';
    // a ring at sample k: profile pr (and its change per A along the curve, dpr, or null), side angle a; fn: one normal
    // for all (a flat face across the tube); r its residue, (r2, w) the colour's blend
    const ring = (k, pr, dpr, a, r, fn, r2, w) => {
      const px = sp_[3 * k], py = sp_[3 * k + 1], pz = sp_[3 * k + 2], tx = st_[3 * k], ty = st_[3 * k + 1], tz = st_[3 * k + 2];
      const rx = rf[3 * k], ry = rf[3 * k + 1], rz = rf[3 * k + 2];
      const bx = ty * rz - tz * ry, by = tz * rx - tx * rz, bz = tx * ry - ty * rx, ca = Math.cos(a), sa = Math.sin(a);
      const sx = ca * rx + sa * bx, sy = ca * ry + sa * by, sz = ca * rz + sa * bz;      // the side (x of the profile)
      const yx = ty * sz - tz * sy, yy = tz * sx - tx * sz, yz = tx * sy - ty * sx;       // t x side (y of the profile)
      const v0 = o.nv;
      for (let m = 0; m < M; m++) {
        const x = pr[4 * m] / ap, y = pr[4 * m + 1] / ap;
        pos.push(px + sx * x + yx * y, py + sy * x + yy * y, pz + sz * x + yz * y);
        if (fn) nrm.push(fn[0], fn[1], fn[2]);
        else {
          const nx = pr[4 * m + 2], ny = pr[4 * m + 3];
          let qx = sx * nx + yx * ny, qy = sy * nx + yy * ny, qz = sz * nx + yz * ny;
          if (dpr) {                                  // (the surface leans with the profile's growth along the curve)
            const g = nx * dpr[4 * m] + ny * dpr[4 * m + 1];
            qx -= g * tx; qy -= g * ty; qz -= g * tz;
            const L = Math.hypot(qx, qy, qz) || 1; qx /= L; qy /= L; qz /= L;
          }
          nrm.push(qx, qy, qz);
        }
        res.push(r);
      }
      if ((blendOn || w >= 1) && w > 0 && r2 !== r) for (let m = 0; m < M; m++) o.mix.push(v0 + m, r2, w);
      o.nv += M;
      return v0;
    };
    const quads = (a, b) => { for (let m = 0; m < M; m++) { const nn = (m + 1) % M; idx.push(a + m, b + m, a + nn, b + m, b + nn, a + nn); } };
    const cap = (k, pr, a, r, flip) => {
      const t = [st_[3 * k], st_[3 * k + 1], st_[3 * k + 2]], fn = flip ? t.map(x => -x) : t, c = o.nv;
      pos.push(sp_[3 * k], sp_[3 * k + 1], sp_[3 * k + 2]); nrm.push(fn[0], fn[1], fn[2]); res.push(r); o.nv++;
      const first = ring(k, pr, null, a, r, fn, r, 0);
      for (let m = 0; m < M; m++) { const nn = (m + 1) % M; if (flip) idx.push(c, first + m, first + nn); else idx.push(c, first + nn, first + m); }
    };
    const anchor = (i, k, a) => {
      const A = o.anchor, r = R[i];
      if (!A || 9 * r + 8 >= A.length) return;
      const t = [st_[3 * k], st_[3 * k + 1], st_[3 * k + 2]], rr = [rf[3 * k], rf[3 * k + 1], rf[3 * k + 2]], b = cross(t, rr);
      for (let c = 0; c < 3; c++) { A[9 * r + c] = sp_[3 * k + c]; A[9 * r + 3 + c] = t[c]; A[9 * r + 6 + c] = Math.cos(a) * rr[c] + Math.sin(a) * b[c]; }
    };
    const tmp = new Float64Array(4 * M), tmp2 = new Float64Array(4 * M), dtmp = new Float64Array(4 * M);
    const lerpProf = (A, B, s, out) => { for (let j = 0; j < 4 * M; j++) out[j] = A[j] + (B[j] - A[j]) * s; if (A !== B) for (let m = 0; m < M; m++) { const L = Math.hypot(out[4 * m + 2], out[4 * m + 3]) || 1; out[4 * m + 2] /= L; out[4 * m + 3] /= L; } return out; };
    const thAt = (i, u) => {                         // (the side's angle: Catmull-Rom through the residues' angles)
      const a0 = th[Math.max(0, i - 1)], a1 = th[i], a2 = th[Math.min(n - 1, i + 1)], a3 = th[Math.min(n - 1, i + 2)], u2 = u * u, u3 = u2 * u;
      return 0.5 * (2 * a1 + (a2 - a0) * u + (2 * a0 - 5 * a1 + 4 * a2 - a3) * u2 + (3 * a1 - a0 - 3 * a2 + a3) * u3);
    };
    let prev = -1, firstK = 0, firstPr = PR[0], lastPr = PR[n - 1];
    for (let k = 0; k < ns; k++) {
      const i = si[k], u = su[k], j = Math.min(n - 1, i + 1), a = thAt(i, u), st = sty(R[i]);
      if (u === 0) anchor(i, k, a);
      if (k === ns - 1) anchor(n - 1, k, a);
      const own = u < 0.5 ? R[i] : R[j], other = u < 0.5 ? R[j] : R[i], w = u < 0.5 ? u : 1 - u;
      const arrow = isS(i) && !isS(j) && j !== i && st.arrows !== false;
      let pr, dpr = null;
      if (arrow) {
        const sa = SP[i], sb = SP[j], aw = Math.max(st.arrow_width / 2, sa[1]), tip = sb[1];
        const head = uu => modernProfile(sa[0] === 1 ? 1 : 0, aw + (tip - aw) * uu, sa[2] + (sb[2] - sa[2]) * uu, sa[0] === 1 ? 0 : sa[3] + (Math.min(sb[2], sb[1]) - sa[3]) * uu * uu, 1, q, f, uu === u ? tmp : tmp2);
        pr = head(u);
        const e = 1e-3, p2 = head(Math.min(1, u + e)), du = Math.min(1, u + e) - u;
        if (du > 0) { for (let x = 0; x < 4 * M; x++) dtmp[x] = (p2[x] - pr[x]) / (du * sl[k]); dpr = dtmp; }
        if (u === 0) {
          // the shoulder: the strand's ring, then the flat back of the head (strand outline and head outline, facing back
          // along the strand, their own vertices: a sharp edge), then the head's ring
          const back = [-st_[3 * k], -st_[3 * k + 1], -st_[3 * k + 2]];
          const v = ring(k, PR[i], null, a, own, null, other, blendOn ? w : 0); if (prev >= 0) quads(prev, v); o.rings.push(v);
          if (prev < 0) firstPr = PR[i];
          const b0 = ring(k, PR[i], null, a, own, back, other, 0), b1 = ring(k, pr, null, a, own, back, other, 0); quads(b0, b1);
          prev = ring(k, pr, dpr, a, own, null, other, 0); o.rings.push(prev);
          lastPr = PR[n - 1];
          continue;
        }
      } else if (PR[i] === PR[j]) pr = PR[i];
      else {
        const s = u * u * (3 - 2 * u), ds = 6 * u * (1 - u);
        pr = lerpProf(PR[i], PR[j], s, tmp);
        if (ds > 0) { for (let x = 0; x < 4 * M; x++) dtmp[x] = (PR[j][x] - PR[i][x]) * ds / sl[k]; dpr = dtmp; }
      }
      if (u === 0.5 && j !== i) {
        // the residues' boundary: the ring that ends residue i (its cut for ribbonCaps), with sharp colours a second ring
        // at the same place for residue i + 1; then the caps' two centres
        const A = ring(k, pr, dpr, a, blendOn ? R[j] : R[i], null, R[i], blendOn ? 0.5 : 0);
        if (prev >= 0) quads(prev, A);
        let B = A; o.rings.push(A);
        if (!blendOn) { B = ring(k, pr, dpr, a, R[j], null, R[i], arrow ? 1 : 0); o.rings.push(B); }
        const t = [st_[3 * k], st_[3 * k + 1], st_[3 * k + 2]], p = [sp_[3 * k], sp_[3 * k + 1], sp_[3 * k + 2]];
        o.cuts.push(A, o.nv, o.nv + 1, R[i], R[j], M);
        pos.push(p[0], p[1], p[2], p[0], p[1], p[2]); nrm.push(t[0], t[1], t[2], -t[0], -t[1], -t[2]); res.push(R[i], R[j]); o.nv += 2;
        prev = B;
        continue;
      }
      // (sharp colours: an arrowhead all in its strand's colour - its half past the boundary belongs to the next residue)
      const v = ring(k, pr, dpr, a, own, null, other, blendOn ? w : arrow && own === R[j] ? 1 : 0); o.rings.push(v);
      if (prev >= 0) quads(prev, v); else { firstK = k; firstPr = pr === tmp ? Float64Array.from(pr) : pr; }
      prev = v;
      if (k === ns - 1) lastPr = pr === tmp ? Float64Array.from(pr) : pr;
    }
    o.rings.push(-M);                              // (the segment's end: minus its points per ring)
    if (prev >= 0) {
      cap(firstK, firstPr, thAt(0, 0), R[0], true);
      cap(ns - 1, lastPr, thAt(n - 2, 1), R[n - 1], false);
    }
  }

  // the ribbon of every segment. Helices and sheets flat, their faces from the peptide planes (the first O of the residue:
  // N, CA, C, O is the order of every model file), strands ending in an arrow; nucleic acids a round tube through the P atoms
  // shape null / without a style: the modern cartoon (CARTOON_MODERN); style flat_band: the flat bands (CARTOON), a
  // segment at a time (a chain's style: its first residue's). Out: also cuts [ring, centre i, centre i + 1, residue i,
  // residue i + 1, points per ring] per residues' boundary, mix [vertex, residue, weight] (blended colours: the vertex's
  // colour that far toward the residue's), rings (the modern segments' rings along the curve, each segment ended by minus
  // its points per ring), anchor (9 per residue: the ribbon's point at the residue's C-alpha / control
  // point (voxels), its tangent and side (unit); NaN off the ribbon - ribbonAnchor), sides (3 per residue: the side each
  // residue's band was built on, unit; NaN off the ribbon).
  // ref: another ribbon's sides (the same model's previous frame or coordinates: setFrames, an edit). A side's sign is a
  // choice (the band is the same either way up) and without ref it is carried from the chain's first residue, so two
  // frames of a motion could take opposite signs from some residue on; blending their vertices (blendFrames) then put
  // each ring's points on a line through its centre: the band thinned, vanished and came back while playing. With ref
  // each residue takes the sign nearer its side in ref (|cos| >= REF_SIDE_MIN; else the chain's, as without ref).
  const REF_SIDE_MIN = 0.3;
  function ribbon(T, ss, lod, shape = null, ref = null) {
    const X = T.xyz, ap = T.apix || 1, by = atomsByResidue(T);
    const styles = (shape && shape.styles ? shape.styles : [shape]).map(cartoonOf);
    const of = shape && shape.of, sty = r => styles[of ? of[r] || 0 : 0] || styles[0];
    if (styles.some(x => x.style === 'tube')) {     // (the tube look: its residues drawn as coil - no helix, strand or arrow)
      const s2 = Uint8Array.from(ss || []); for (let r = 0; r < s2.length; r++) if (sty(r).style === 'tube') s2[r] = 0; ss = s2;
    }
    const firstO = r => { for (let k = by.start[r]; k < by.start[r + 1]; k++) if (T.element[by.order[k]] === 'O') return by.order[k]; return -1; };
    const P = a => [X[3 * a], X[3 * a + 1], X[3 * a + 2]];
    const K = lod.sub, M = lod.ring;
    const pos = [], nrm = [], res = [], idx = [], cuts = [];
    // each residue's point on the ribbon's centre line (its ring at the control point; NaN off the ribbon): where a
    // residue's side chain is tethered when its backbone is left to the cartoon (modelview layered display)
    let nres0 = ((T.residues || {}).key || []).length;
    if (!nres0 && T.res) for (let i = 0; i < T.res.length; i++) nres0 = Math.max(nres0, T.res[i] + 1);
    const centre = new Float32Array(3 * nres0).fill(NaN);
    const nres = (T.residues && T.residues.key || []).length, anchor = new Float32Array(9 * nres).fill(NaN);
    const sides = new Float32Array(3 * nres0).fill(NaN);
    const facing = (side, r, prev) => {
      if (ref && 3 * r + 2 < ref.length && ref[3 * r] === ref[3 * r]) {
        const d = side[0] * ref[3 * r] + side[1] * ref[3 * r + 1] + side[2] * ref[3 * r + 2];
        if (Math.abs(d) >= REF_SIDE_MIN) return d < 0 ? side.map(x => -x) : side;
      }
      return prev && dot(side, prev) < 0 ? side.map(x => -x) : side;
    };
    const keepSide = (r, side) => { if (r < nres0) sides.set(side, 3 * r); };
    const o = {pos, nrm, res, idx, cuts, nv: 0, mix: [], anchor, rings: [], facing, side: keepSide};
    let nv = 0;
    // the stadium's points: ring / 2 on each round edge (angle from -90 to 90 deg on the +side edge, 90 to 270 on the other);
    // the last point of one edge and the first of the next share their normal, so the face between them is flat
    const ka = M / 2 - 1, PROF = [], PROF2 = [];
    for (let m = 0; m < M; m++) {
      const e = m <= ka ? 1 : -1, j = m <= ka ? m : m - ka - 1, a = (e > 0 ? -0.5 : 0.5) * Math.PI + Math.PI * j / ka;
      PROF.push([e, Math.cos(a), Math.sin(a)]);
      // the oval's and rect's points: the same sides (0 .. ka on the +side), evenly spread over each half without its two
      // crown points (the stadium's pairs at 90 and 270 deg would coincide on a curve: zero-area triangles along the ridges)
      const a2 = (e > 0 ? -0.5 : 0.5) * Math.PI + Math.PI * (j + 0.5) / (ka + 1);
      PROF2.push([Math.cos(a2), Math.sin(a2)]);
    }
    // a ring of the stadium w x h (half width, half thickness, A); fn: one normal for every point (a flat face across the
    // tube: the arrow's shoulder, an end cap)
    // xs: the profile (XSECTION): 0 the stadium; else |x/w|^xs + |y/h|^xs = 1 (2 an ellipse), its points at the stadium's
    // angles so that rings of either kind join without a twist
    const ringAt = (p, tan, side, w, h, r, fn = null, xs = 0) => {
      const bin = norm(cross(tan, side)), s2 = norm(cross(bin, tan)), rr = Math.min(h, w), off = Math.max(0, w - rr), ex = xs ? 2 / xs : 1;
      for (let m = 0; m < M; m++) {
        const [e, c, s] = PROF[m];
        let x, y;
        if (!xs) { x = (e * off + c * rr) / ap; y = s * rr / ap; }
        else { const [c2, s2_] = PROF2[m]; x = Math.sign(c2) * Math.pow(Math.abs(c2), ex) * w / ap; y = Math.sign(s2_) * Math.pow(Math.abs(s2_), ex) * h / ap; }
        pos.push(p[0] + s2[0] * x + bin[0] * y, p[1] + s2[1] * x + bin[1] * y, p[2] + s2[2] * x + bin[2] * y);
        if (fn) nrm.push(fn[0], fn[1], fn[2]);
        else if (!xs) nrm.push(s2[0] * c + bin[0] * s, s2[1] * c + bin[1] * s, s2[2] * c + bin[2] * s);
        else {
          const [c2, s2_] = PROF2[m];
          const gc = Math.sign(c2) * Math.pow(Math.abs(c2), 2 - ex) / w, gs = Math.sign(s2_) * Math.pow(Math.abs(s2_), 2 - ex) / h;
          const q = norm([s2[0] * gc + bin[0] * gs, s2[1] * gc + bin[1] * gs, s2[2] * gc + bin[2] * gs]); nrm.push(q[0], q[1], q[2]);
        }
        res.push(r);
      }
      nv += M;
    };
    // a quad's two triangles both end on ring a (the earlier ring): WebGL takes a flat varying from the last vertex, so every
    // triangle belongs to the residue of its earlier ring and a residue's piece is cut exactly at a ring (modelview.js hides
    // the residues in sticks by that flat value: no interpolated edge, no slanted cut through a triangle)
    const quads = (a, b) => { for (let m = 0; m < M; m++) { const n = (m + 1) % M; idx.push(a + m, b + m, a + n, b + m, b + n, a + n); } };
    // a flat end: the end ring again with the tube's direction as its normal (the ring's own normals smeared the shading
    // across the end before), its points fanned to a centre
    const capAt = (g, flip) => {
      const [p, tan, side, w, h, r, xs = 0] = g, f = flip ? tan.map(x => -x) : tan, c = nv;
      pos.push(p[0], p[1], p[2]); nrm.push(f[0], f[1], f[2]); res.push(r); nv++;
      const first = nv; ringAt(p, tan, side, w, h, r, f, xs);
      for (let m = 0; m < M; m++) { const n = (m + 1) % M; if (flip) idx.push(c, first + m, first + n); else idx.push(c, first + n, first + m); }
    };
    for (const seg of segments(T)) {
      const n = seg.length;
      if (n < 2) continue;
      if (!['flat_band', 'classic'].includes(sty(T.res[seg[0]]).style)) { o.nv = nv; modernSegment(o, T, seg, ss, sty, lod, firstO); nv = o.nv; continue; }
      const nuc = T.element[seg[0]] === 'P';
      const R = seg.map(a => T.res[a]);
      // the control points: a strand's middle straightened (its pleats averaged)
      const C = seg.map(P), tubeRes = new Set();
      if (!nuc) {
        const C0 = C.map(p => p.slice());
        for (let i = 1; i + 1 < n; i++) if (ss[R[i]] === 2 && ss[R[i - 1]] === 2 && ss[R[i + 1]] === 2)
          for (let k = 0; k < 3; k++) C[i][k] = 0.25 * C0[i - 1][k] + 0.5 * C0[i][k] + 0.25 * C0[i + 1][k];
        // a tube helix (a run of 4 or more helix residues): its control points on the axis (tubeAxis), else on the
        // C-alpha trace smoothed (1 2 1) where the run is not helical (set to helix by hand on extended residues)
        for (let i = 0; i < n; i++) {
          if (ss[R[i]] !== 1 || sty(R[i]).helix !== 'tube' || (i > 0 && ss[R[i - 1]] === 1 && sty(R[i - 1]).helix === 'tube')) continue;
          let e = i; while (e + 1 < n && ss[R[e + 1]] === 1 && sty(R[e + 1]).helix === 'tube') e++;
          if (e - i + 1 >= 4) {
            const A = tubeAxis(C0, i, e, ap);
            for (let j = i; j <= e; j++) C[j] = j === i || j === e ? A[j] : [0, 1, 2].map(k => 0.25 * A[j - 1][k] + 0.5 * A[j][k] + 0.25 * A[j + 1][k]);
            for (let j = i; j <= e; j++) tubeRes.add(j);
          }
          i = e;
        }
      }
      for (let i = 0; i < n; i++) if (R[i] < nres0) centre.set(C[i], 3 * R[i]);
      // the side direction per residue: in the peptide plane, across the chain; kept from flipping
      const S = [];
      for (let i = 0; i < n; i++) {
        const a = i + 1 < n ? sub(C[i + 1], C[i]) : sub(C[i], C[i - 1]);
        const o = nuc ? -1 : firstO(R[i]);
        let side;
        if (tubeRes.has(i) && tubeRes.has(i - 1) && S.length) {     // (in a tube: the last side carried along the axis, no spiral)
          const pr = S[S.length - 1], ta = norm(a), d = dot(pr, ta); side = [pr[0] - ta[0] * d, pr[1] - ta[1] * d, pr[2] - ta[2] * d];
        } else if (o >= 0) { const nn = cross(a, sub(P(o), C[i])); side = cross(nn, a); }
        else if (i > 0 && i + 1 < n) { const nn = cross(sub(C[i], C[i - 1]), sub(C[i + 1], C[i])); side = cross(nn, a); }
        else side = null;
        if (!side || Math.hypot(...side) < 1e-6) side = S.length ? S[S.length - 1] : cross(a, Math.abs(a[0]) < 0.9 * Math.hypot(...a) ? [1, 0, 0] : [0, 1, 0]);
        side = facing(norm(side), R[i], S.length ? S[S.length - 1] : null);
        S.push(side); keepSide(R[i], side);
      }
      // half width, half thickness and the profile (XSECTION) of residue i's rings
      const wh = i => {
        const q = sty(R[i]), t = ss[R[i]];
        if (nuc) return [q.nucleic / 2, q.nucleic / 2, 0];
        if (tubeRes.has(i)) return [q.tube / 2, q.tube / 2, 2];
        if (t === 1 || t === 2) return [q.width / 2, q.thickness / 2, XSECTION[q.xsection] || 0];
        return [q.coil / 2, q.coil / 2, 0];
      };
      let prev = -1, firstG = null, lastG = null;
      for (let i = 0; i + 1 < n; i++) {
        const p0 = C[Math.max(0, i - 1)], p1 = C[i], p2 = C[i + 1], p3 = C[Math.min(n - 1, i + 2)];
        const arrow = !nuc && ss[R[i]] === 2 && ss[R[i + 1]] !== 2 && sty(R[i]).arrows !== false;
        const aw = sty(R[i]).arrow_width / 2, tip = sty(R[i]).coil / 2;
        const steps = i + 2 === n ? K + 1 : K;
        const us = [];
        for (let k = 0; k < steps; k++) { if (K % 2 && k === (K + 1) / 2) us.push(0.5); us.push(k / K); }   // a ring at the residues' boundary
        for (let k = 0; k < us.length; k++) {
          const u = us[k], u2 = u * u, u3 = u2 * u;
          const p = [0, 1, 2].map(c => 0.5 * (2 * p1[c] + (p2[c] - p0[c]) * u + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * u2 + (3 * p1[c] - p0[c] - 3 * p2[c] + p3[c]) * u3));
          const t = norm([0, 1, 2].map(c => 0.5 * ((p2[c] - p0[c]) + 2 * (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * u + 3 * (3 * p1[c] - p0[c] - 3 * p2[c] + p3[c]) * u2)));
          const side = norm([0, 1, 2].map(c => S[i][c] * (1 - u) + S[i + 1][c] * u));
          const a = wh(i), b = wh(i + 1), r = u < 0.5 ? R[i] : R[i + 1];
          if (u === 0 || u === 1) { const q = 9 * R[u ? i + 1 : i]; if (q + 8 < anchor.length) for (let c = 0; c < 3; c++) { anchor[q + c] = p[c]; anchor[q + 3 + c] = t[c]; anchor[q + 6 + c] = side[c]; } }
          if (arrow && k === 0) {
            // the arrow's shoulder: the strand's ring, then the flat back of the head (the strand's outline and the head's,
            // both facing back along the strand, their own vertices: a sharp edge), then the head's ring
            ringAt(p, t, side, a[0], a[1], r, null, a[2]); if (prev >= 0) quads(prev, nv - M);
            if (!firstG) firstG = [p, t, side, a[0], a[1], r, a[2]];
            const back = t.map(x => -x);
            ringAt(p, t, side, a[0], a[1], r, back, a[2]); const s0 = nv - M;
            ringAt(p, t, side, aw, a[1], r, back, a[2]); quads(s0, nv - M);
            ringAt(p, t, side, aw, a[1], r, null, a[2]); prev = nv - M; lastG = [p, t, side, aw, a[1], R[n - 1], a[2]];
            continue;
          }
          const w = arrow ? aw + (tip - aw) * u : a[0] + (b[0] - a[0]) * u, h = a[1] + (b[1] - a[1]) * u;
          const xs = arrow || u < 0.5 ? a[2] : b[2];
          ringAt(p, t, side, w, h, r, null, xs);
          const ring = nv - M;
          if (prev >= 0) quads(prev, ring);
          if (!firstG) firstG = [p, t, side, w, h, R[0], xs];
          if (u === 0.5) {                        // residue i ends and i + 1 starts at this ring: a cap centre for either side
            cuts.push(ring, nv, nv + 1, R[i], R[i + 1], M);
            pos.push(p[0], p[1], p[2], p[0], p[1], p[2]); nrm.push(t[0], t[1], t[2], -t[0], -t[1], -t[2]); res.push(R[i], R[i + 1]); nv += 2;
          }
          prev = ring; lastG = [p, t, side, w, h, R[n - 1], xs];
        }
      }
      if (prev >= 0 && firstG && lastG) {
        capAt([firstG[0], firstG[1], firstG[2], firstG[3], firstG[4], R[0], firstG[6]], true);
        capAt(lastG, false);
      }
    }
    return {pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), res: Float32Array.from(res), idx: Uint32Array.from(idx), nv, ni: idx.length,
            cuts: Int32Array.from(cuts), ring: M, mix: Float32Array.from(o.mix), anchor, rings: Int32Array.from(o.rings), centre, sides};
  }

  // the ribbon's point and frame at residue r (ribbon's anchor): {p (voxels), t (tangent), side (across the band), n (the
  // band's face normal, t x side)}, or null where the residue is not on the ribbon
  function ribbonAnchor(rib, r) {
    const A = rib && rib.anchor;
    if (!A || 9 * r + 8 >= A.length || !(A[9 * r] === A[9 * r])) return null;
    const v = k => [A[9 * r + k], A[9 * r + k + 1], A[9 * r + k + 2]], t = v(3), s = v(6);
    return {p: v(0), t, side: s, n: cross(t, s)};
  }

  // the caps of a ribbon cut where one residue is drawn and its neighbour is not (the residues in sticks around a residue in
  // focus): triangles onto the cut's ring and the shown side's centre vertex, which comes last (the flat residue: that side's)
  function ribbonCaps(rib, shown) {
    const C = rib.cuts || [], out = [];
    for (let k = 0; k + 5 < C.length; k += 6) {
      const v = C[k], a = shown[C[k + 3]], b = shown[C[k + 4]], M = C[k + 5];
      if (a && !b) for (let m = 0; m < M; m++) out.push(v + (m + 1) % M, v + m, C[k + 1]);
      else if (b && !a) for (let m = 0; m < M; m++) out.push(v + m, v + (m + 1) % M, C[k + 2]);
    }
    return Uint32Array.from(out);
  }

  // where the ribbon of a residue meets its neighbour drawn in sticks: [atom, ribbon vertex, ribbon residue, ...] - the stick
  // residue's atom bonded to the ribbon's residue (C or N of the peptide, O3' or P), else its C-alpha / P, to the cap's centre
  // vertex of the cut between them. modelview.js draws each as a bond, half in the atom's style and half in the ribbon's,
  // so the ribbon runs on into the residue's sticks without a gap.
  function bridges(T, rib, shown, stick) {
    const C = rib.cuts || [], res = T.res, out = [];
    if (!C.length) return out;
    const want = new Map();                       // (stick residue, ribbon residue) -> [ribbon vertex, ribbon residue]
    for (let k = 0; k + 5 < C.length; k += 6) {
      const r0 = C[k + 3], r1 = C[k + 4];
      if (shown[r0] && !shown[r1] && stick[r1]) want.set(r1 + ':' + r0, [C[k + 1], r0]);
      if (shown[r1] && !shown[r0] && stick[r0]) want.set(r0 + ':' + r1, [C[k + 2], r1]);
    }
    if (!want.size) return out;
    const B = T.bonds || [], found = new Map();
    for (let k = 0; k + 1 < B.length; k += 2) {
      const a = B[k], b = B[k + 1], ra = res[a], rb = res[b];
      if (ra === rb) continue;
      if (want.has(ra + ':' + rb) && !found.has(ra + ':' + rb)) found.set(ra + ':' + rb, a);
      if (want.has(rb + ':' + ra) && !found.has(rb + ':' + ra)) found.set(rb + ':' + ra, b);
    }
    const caOf = new Map(); for (const a of T.ca || []) caOf.set(res[a], a);
    for (const [key, [v, rr]] of want) {
      const sr = +key.split(':')[0], a = found.has(key) ? found.get(key) : caOf.get(sr);
      if (a !== undefined) out.push(a, v, rr);
    }
    return out;
  }

  // Layered display (ChimeraX's model: cartoon, atoms and surface drawn independently; the Studio's scenes). A residue whose
  // atoms are shown while its cartoon is drawn leaves its backbone to the cartoon (ChimeraX 'cartoon suppressBackboneDisplay'):
  // a protein residue keeps its side chain from the C-alpha (CA - CB onward; proline its N too, closing the ring; a residue
  // without a side chain - glycine, a C-alpha model - nothing), a nucleotide its sugar and base (the phosphate backbone
  // left to the tube; modelview draws the P - C4' rung). The C-alpha is tethered to the ribbon's point of its residue
  // (ribbon().centre): a stick from the centre line, so the side chain leaves the cartoon's surface wherever smoothing
  // (strands, tube helices) moved the ribbon off the atom. Without atom names nothing is left out.
  //   backboneLeft(T, kindsOf, show, cartoon, by) -> {hide (per atom: 1 = left to the cartoon), tethers [CA atom, residue, ...]}
  //   show / cartoon: per residue, 1 = its atoms shown / its cartoon drawn
  const PROT_BB = new Set(['N', 'C', 'O', 'OXT', 'H', 'H1', 'H2', 'H3', 'HN', 'HA', 'HA2', 'HA3', 'HXT', 'D', 'DA', 'DA2', 'DA3']);
  const NA_BB = new Set(['P', 'OP1', 'OP2', 'OP3', 'O1P', 'O2P', 'O3P', "O5'", "C5'", "O3'", 'HO3\'', 'HOP2', 'HOP3', "H5'", "H5''", "H5'1", "H5'2"]);
  const RING_N = new Set(['PRO', 'HYP', 'DPR']);       // (its N bonded to its side chain: drawn with it)
  const atomName = nm => String(nm).trim().replace(/\*/g, "'").toUpperCase();
  // keep (per residue, optional): 1 = its whole backbone drawn although its cartoon is (an interface bond to a backbone
  // N / O: the atom the bond's line ends on; ChimeraX shows such atoms too), its C-alpha still tethered to the ribbon
  function backboneLeft(T, kindsOf, show, cartoon, by = null, keep = null) {
    const n = T.n_atoms, hide = new Uint8Array(n), tethers = [];
    if (!T.name) return {hide, tethers};
    by = by || atomsByResidue(T);
    const keys = (T.residues || {}).key || [];
    for (let r = 0; r < keys.length; r++) {
      if (!show[r] || !cartoon[r]) continue;
      const k = kindsOf ? kindsOf[r] : PROTEIN;
      if (keep && keep[r]) {                         // (all its atoms; the C-alpha joined to the ribbon)
        if (k === PROTEIN) for (let q = by.start[r]; q < by.start[r + 1]; q++) { const a = by.order[q]; if (atomName(T.name[a]) === 'CA') { tethers.push(a, r); break; } }
        continue;
      }
      if (k === NUCLEIC) {
        for (let q = by.start[r]; q < by.start[r + 1]; q++) { const a = by.order[q]; if (NA_BB.has(atomName(T.name[a]))) hide[a] = 1; }
        continue;
      }
      if (k !== PROTEIN) continue;
      const ring = RING_N.has(resName(keys[r]));
      let ca = -1, side = false;
      for (let q = by.start[r]; q < by.start[r + 1]; q++) {
        const a = by.order[q], nm = atomName(T.name[a]);
        if (nm === 'CA') ca = a;
        else if (!PROT_BB.has(nm) && String(T.element[a]).toUpperCase() !== 'H' && String(T.element[a]).toUpperCase() !== 'D') side = true;
      }
      for (let q = by.start[r]; q < by.start[r + 1]; q++) {
        const a = by.order[q], nm = atomName(T.name[a]);
        if (!side) { hide[a] = 1; continue; }           // (glycine, a C-alpha model: nothing beside the cartoon)
        if (nm === 'N' && ring) continue;
        if (PROT_BB.has(nm)) hide[a] = 1;
      }
      if (side && ca >= 0) tethers.push(ca, r);
    }
    return {hide, tethers};
  }

  // the model around a residue in focus (modelview.js; the Coot look: the focus at full colour and weight, the rest still drawn
  // as context): off = not drawn; faint = desaturated toward grey (desat), toward the background (bg), sticks thinner
  // (scale) and fading with depth from the centre (depth: the strength at the fade's end); normal = as the focus (the
  // earlier look: a ribbon behind the zone dimmed by the look's dim)
  const CONTEXT = {
    off: {show: false, desat: 0, bg: 0, scale: 1, depth: 0},
    faint: {show: true, desat: 0.8, bg: 0.45, scale: 0.6, depth: 0.6},
    normal: {show: true, desat: 0, bg: 0, scale: 1, depth: 0, dim: true},
    // grey sticks (shows whether something occupies the volume or it is empty): every other residue
    // as thin grey sticks, all its atoms, whatever the mode (no ribbon behind the focus)
    grey: {show: true, desat: 1, bg: 0.3, scale: 0.55, depth: 0.45, sticks: true},
  };
  const contextOf = name => CONTEXT[name] || CONTEXT.faint;
  // the context's depth fade (as fogRange): from the centre to where the focus's fog ends, at least ctx.depth of the
  // background there (the focus keeps its own fog: fogRange)
  function contextFog(o, ctx) {
    const d = +(ctx && ctx.depth) || 0, f = fogRange(Object.assign({}, o, {fog: Math.max(+o.fog || 0, d)}));
    if (!(f[2] > 0) || d <= 0) return [0, 0, 0];
    return [o.dist, f[1], Math.max(Math.min(1, +o.fog || 0), d)];
  }

  // atoms bonded by distance (covalent radii + 0.45 A), for a trace without bonds (over 120k atoms): only among the mask
  const COV = {H: 0.31, C: 0.76, N: 0.71, O: 0.66, S: 1.05, P: 1.07, SE: 1.20, F: 0.57, CL: 1.02, BR: 1.20, I: 1.39};
  function bondsNear(T, atoms) {
    const X = T.xyz, ap = T.apix || 1, out = [], g = grid(X, atoms, 2.6 / ap);
    // a water bonds to nothing outside itself (one placed into a residue's density was drawn bonded to it)
    const names = T.residues && T.residues.key, wat = r => names && WAT.has(resName(names[r]));
    const rad = i => COV[String(T.element[i]).toUpperCase()] || 0;
    for (const a of atoms) {
      const ra = rad(a); if (!ra) continue;
      g.near(X[3 * a], X[3 * a + 1], X[3 * a + 2], b => {
        if (b <= a) return;
        const rb = rad(b); if (!rb) return;
        if (T.res && T.res[a] !== T.res[b] && (wat(T.res[a]) || wat(T.res[b]))) return;
        if (dist3(X, a, b) * ap < ra + rb + 0.45) out.push(a, b);
      });
    }
    return out;
  }

  // capsules: per item p0, p1 (voxels), [radius A, residue 0, residue 1], the atom at either end (for colours). A lone atom's
  // sphere has p0 = p1. mask: per atom 1 = drawn; radii: {stick, sphere: per kind}. side (per atom 0 / 1, optional): the focus
  // and its context, bonds of side s at sideR[s], spheres x soloK[s]; a bond between the two sides is two capsules, each
  // half at its own atom's radius (part 1: atom 0 to the middle, 2: the middle to atom 1; 0 a whole bond). lone (per atom,
  // optional): 0 = no sphere for an atom without bonds
  function sticks(T, mask, kindsOf, {bonds = null, stickR = 0.17, waterR = 0.3, ionR = 0.75, soloR = 0.32, side = null, sideR = null, soloK = null, lone = null} = {}) {
    const X = T.xyz, res = T.res;
    let B = bonds || T.bonds || [];
    if (!B.length && T.n_atoms) { const at = []; for (let i = 0; i < T.n_atoms; i++) if (mask[i]) at.push(i); B = bondsNear(T, at); }
    const has = new Uint8Array(T.n_atoms), a0 = [], a1 = [], part = [], rad = [];
    const rOf = a => side ? (sideR || [stickR, stickR])[side[a] ? 1 : 0] : stickR;
    for (let k = 0; k + 1 < B.length; k += 2) {
      const a = B[k], b = B[k + 1];
      if (!mask[a] || !mask[b]) continue;
      has[a] = has[b] = 1;
      if (side && (side[a] ? 1 : 0) !== (side[b] ? 1 : 0)) { a0.push(a, a); a1.push(b, b); part.push(1, 2); rad.push(rOf(a), rOf(b)); }
      else { a0.push(a); a1.push(b); part.push(0); rad.push(rOf(a)); }
    }
    const nb = a0.length;
    for (let i = 0; i < T.n_atoms; i++) if (mask[i] && !has[i] && (!lone || lone[i])) {
      const kd = kindsOf ? kindsOf[res[i]] : PROTEIN;
      a0.push(i); a1.push(i); part.push(0); rad.push((kd === WATER ? waterR : kd === ION ? ionR : soloR) * (side && soloK ? soloK[side[i] ? 1 : 0] : 1));
    }
    const n = a0.length, geo = new Float32Array(9 * n);
    for (let k = 0; k < n; k++) {
      const a = a0[k], b = a1[k], o = 9 * k, pk = part[k];
      for (let c = 0; c < 3; c++) {
        const xa = X[3 * a + c], xb = X[3 * b + c], m = 0.5 * (xa + xb);
        geo[o + c] = pk === 2 ? m : xa; geo[o + 3 + c] = pk === 1 ? m : xb;
      }
      geo[o + 6] = rad[k];
      geo[o + 7] = res[pk === 2 ? b : a]; geo[o + 8] = res[pk === 1 ? a : b];
    }
    return {geo, a0: Int32Array.from(a0), a1: Int32Array.from(a1), part: Int8Array.from(part), n, nb};
  }

  // the residues around residue r: every atom within radius_a of its atoms, and n along its chain either side
  function nearResidues(T, r, radius_a = 4, n = 1, by = null) {
    const nr = (T.residues.key || []).length, out = new Uint8Array(nr), X = T.xyz, ap = T.apix || 1, res = T.res;
    if (r < 0 || r >= nr) return out;
    by = by || atomsByResidue(T);
    const chain = T.residues.chain || [];
    for (let k = Math.max(0, r - n); k <= Math.min(nr - 1, r + n); k++) if (chain[k] === chain[r]) out[k] = 1;
    const lim = (radius_a / ap) ** 2;
    if (radius_a > 0) {
      const A = [];
      for (let k = by.start[r]; k < by.start[r + 1]; k++) A.push(by.order[k]);
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const a of A) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], X[3 * a + c]); hi[c] = Math.max(hi[c], X[3 * a + c]); }
      const m = radius_a / ap;
      for (let i = 0; i < T.n_atoms; i++) {
        const x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
        if (x < lo[0] - m || x > hi[0] + m || y < lo[1] - m || y > hi[1] + m || z < lo[2] - m || z > hi[2] + m) continue;
        if (out[res[i]]) continue;
        for (const a of A) {
          const d2 = (x - X[3 * a]) ** 2 + (y - X[3 * a + 1]) ** 2 + (z - X[3 * a + 2]) ** 2;
          if (d2 <= lim) { out[res[i]] = 1; break; }
        }
      }
    }
    return out;
  }
  // the residues with an atom within radius_a of a point (voxels): the active area about the view's centre
  function nearPoint(T, p, radius_a = 8) {
    const nr = (T.residues.key || []).length, out = new Uint8Array(nr), X = T.xyz, res = T.res, m = radius_a / (T.apix || 1), lim = m * m;
    for (let i = 0; i < T.n_atoms; i++) {
      const dx = X[3 * i] - p[0], dy = X[3 * i + 1] - p[1], dz = X[3 * i + 2] - p[2];
      if (dx > m || dx < -m || dy > m || dy < -m || dz > m || dz < -m) continue;
      if (dx * dx + dy * dy + dz * dz <= lim) out[res[i]] = 1;
    }
    return out;
  }

  // the viewer's grid: shape (z, y, x), the shown cube in the map file (crop start / size), the box's extent
  function gridOf(hd) {
    const sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
    const cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || (hd.crop ? [hd.crop, hd.crop, hd.crop] : sh);
    return {sh, ext, cs, cz};
  }
  // a map-file voxel (x, y, z) in the box's units about its centre: scale and offset per axis (x, y, z)
  function voxToBox(hd) {
    const {ext, cs, cz} = gridOf(hd);
    const s = [ext[0] / cz[2], ext[1] / cz[1], ext[2] / cz[0]];
    const o = [((0.5 - cs[2]) / cz[2] - 0.5) * ext[0], ((0.5 - cs[1]) / cz[1] - 0.5) * ext[1], ((0.5 - cs[0]) / cz[0] - 0.5) * ext[2]];
    return {s, o};
  }

  // weights on the viewer's grid (Uint8: 255 within radius of an atom of the mask, a cosine edge to 0), only over the part
  // of the grid they touch: {w, start: [z, y, x], size: [z, y, x]} (null: none in the box). lo, hi: the same part in the box's units
  // others (optional, per atom): atoms a voxel may be nearer to - a voxel nearer (by 0.5 A) to one of them than to the
  // zone's atoms gets none (a surface layer of one chain: not the neighbour chain's surface beside it; the Studio's)
  function zoneWeights(T, mask, radius, hd, apix, others = null) {
    const {sh, cs, cz} = gridOf(hd), ap = apix || hd.apix_file || T.apix || 1, X = T.xyz;
    const f = [cz[2] / sh[2], cz[1] / sh[1], cz[0] / sh[0]], va = f.map(x => x * ap);   // file voxels, A per shown voxel
    const soft = Math.max(1.0, 1.2 * Math.max(...va)), Rm = Math.min(25, radius + soft), R2 = Rm * Rm;
    const [NZ, NY, NX] = sh;
    const lo = [NZ, NY, NX], hi = [-1, -1, -1], at = [];
    for (let i = 0; i < T.n_atoms; i++) {
      if (!mask[i]) continue;
      const px = (X[3 * i] + 0.5 - cs[2]) / f[0] - 0.5, py = (X[3 * i + 1] + 0.5 - cs[1]) / f[1] - 0.5, pz = (X[3 * i + 2] + 0.5 - cs[0]) / f[2] - 0.5;
      at.push(px, py, pz);
      const rz = Rm / va[2], ry = Rm / va[1], rx = Rm / va[0];
      lo[0] = Math.min(lo[0], Math.ceil(pz - rz)); hi[0] = Math.max(hi[0], Math.floor(pz + rz));
      lo[1] = Math.min(lo[1], Math.ceil(py - ry)); hi[1] = Math.max(hi[1], Math.floor(py + ry));
      lo[2] = Math.min(lo[2], Math.ceil(px - rx)); hi[2] = Math.max(hi[2], Math.floor(px + rx));
    }
    for (let k = 0; k < 3; k++) { lo[k] = Math.max(0, lo[k]); hi[k] = Math.min(sh[k] - 1, hi[k]); }
    if (hi[0] < lo[0] || hi[1] < lo[1] || hi[2] < lo[2]) return null;
    const size = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
    const D = new Uint8Array(size[0] * size[1] * size[2]).fill(255);   // the nearest atom (0.1 A, up to 25.4 A)
    for (let a = 0; a < at.length; a += 3) {
      const px = at[a], py = at[a + 1], pz = at[a + 2];
      const z0 = Math.max(lo[0], Math.ceil(pz - Rm / va[2])), z1 = Math.min(hi[0], Math.floor(pz + Rm / va[2]));
      const y0 = Math.max(lo[1], Math.ceil(py - Rm / va[1])), y1 = Math.min(hi[1], Math.floor(py + Rm / va[1]));
      const x0 = Math.max(lo[2], Math.ceil(px - Rm / va[0])), x1 = Math.min(hi[2], Math.floor(px + Rm / va[0]));
      for (let z = z0; z <= z1; z++) {
        const dz = (z - pz) * va[2], dz2 = dz * dz;
        for (let y = y0; y <= y1; y++) {
          const dy = (y - py) * va[1], dyz = dy * dy + dz2;
          if (dyz > R2) continue;
          const row = ((z - lo[0]) * size[1] + (y - lo[1])) * size[2] - lo[2];
          for (let x = x0; x <= x1; x++) {
            const dx = (x - px) * va[0], d2 = dx * dx + dyz;
            if (d2 > R2) continue;
            const q = Math.sqrt(d2) * 10 | 0;
            if (q < D[row + x]) D[row + x] = q;
          }
        }
      }
    }
    if (others) {                                    // the nearest of the others, where the zone reaches
      const O = new Uint8Array(D.length).fill(255);
      for (let i = 0; i < T.n_atoms; i++) {
        if (!others[i] || mask[i]) continue;
        const px = (X[3 * i] + 0.5 - cs[2]) / f[0] - 0.5, py = (X[3 * i + 1] + 0.5 - cs[1]) / f[1] - 0.5, pz = (X[3 * i + 2] + 0.5 - cs[0]) / f[2] - 0.5;
        const z0 = Math.max(lo[0], Math.ceil(pz - Rm / va[2])), z1 = Math.min(hi[0], Math.floor(pz + Rm / va[2]));
        const y0 = Math.max(lo[1], Math.ceil(py - Rm / va[1])), y1 = Math.min(hi[1], Math.floor(py + Rm / va[1]));
        const x0 = Math.max(lo[2], Math.ceil(px - Rm / va[0])), x1 = Math.min(hi[2], Math.floor(px + Rm / va[0]));
        for (let z = z0; z <= z1; z++) {
          const dz = (z - pz) * va[2], dz2 = dz * dz;
          for (let y = y0; y <= y1; y++) {
            const dy = (y - py) * va[1], dyz = dy * dy + dz2;
            if (dyz > R2) continue;
            const row = ((z - lo[0]) * size[1] + (y - lo[1])) * size[2] - lo[2];
            for (let x = x0; x <= x1; x++) {
              if (D[row + x] === 255) continue;
              const dx = (x - px) * va[0], d2 = dx * dx + dyz;
              if (d2 > R2) continue;
              const q = Math.sqrt(d2) * 10 | 0;
              if (q < O[row + x]) O[row + x] = q;
            }
          }
        }
      }
      for (let i = 0; i < D.length; i++) if (O[i] + 5 < D[i]) D[i] = 255;
    }
    const lut = new Uint8Array(256);
    for (let q = 0; q < 255; q++) { const d = q / 10; lut[q] = d <= radius ? 255 : d >= Rm ? 0 : Math.round(127.5 * (1 + Math.cos(Math.PI * (d - radius) / (Rm - radius)))); }
    for (let i = 0; i < D.length; i++) D[i] = lut[D[i]];
    return {w: D, start: lo, size};
  }

  // the map coloured by the model (ChimeraX color zone): each voxel of a coarse grid over the shown map (<= 160 a side,
  // k shown voxels per cell) takes the colour of its nearest heavy atom (rgbOf(atom) -> [r, g, b] 0..255) within radius Å,
  // alpha 255 there and falling to 0 over one cell beyond; 0 elsewhere (the map's own colour). sq: texture coordinate
  // scale from the shown grid's [0, 1] to this one (it covers ceil(sh / k) k voxels per axis), (x, y, z).
  // keep(i) (optional): only atoms it keeps take part (the nearest of them colours a cell); wantOwner: also the nearest
  // atom of each cell (owner, -1: none), for a field's colours over the surface (modelview surfaceField)
  function colourZone(T, rgbOf, radius, hd, apix, keep = null, wantOwner = false) {
    const {sh, cs, cz} = gridOf(hd), ap = apix || hd.apix_file || T.apix || 1, X = T.xyz;
    const f = [cz[2] / sh[2], cz[1] / sh[1], cz[0] / sh[0]], va = f.map(x => x * ap);   // (x, y, z): file voxels, A per shown voxel
    const k = Math.max(1, Math.ceil(Math.max(...sh) / 160));
    const N = [Math.ceil(sh[2] / k), Math.ceil(sh[1] / k), Math.ceil(sh[0] / k)];          // (x, y, z) cells
    const vc = va.map(v => v * k), soft = Math.max(...vc), Rm = radius + soft, R2 = Rm * Rm;
    const D = new Float32Array(N[0] * N[1] * N[2]).fill(1e30), C = new Uint8Array(4 * N[0] * N[1] * N[2]);
    const owner = wantOwner ? new Int32Array(N[0] * N[1] * N[2]).fill(-1) : null;
    const el = T.element || [];
    for (let i = 0; i < T.n_atoms; i++) {
      const e = String(el[i] || '').toUpperCase();
      if (e === 'H' || e === 'D' || (keep && !keep(i))) continue;
      const c = [0, 1, 2].map(d => (((X[3 * i + d] + 0.5 - cs[2 - d]) / f[d] - 0.5) + 0.5) / k - 0.5);   // cell coordinates
      const lo = c.map((v, d) => Math.max(0, Math.ceil(v - Rm / vc[d]))), hi = c.map((v, d) => Math.min(N[d] - 1, Math.floor(v + Rm / vc[d])));
      let rgb = null;
      for (let z = lo[2]; z <= hi[2]; z++) {
        const dz = (z - c[2]) * vc[2], dz2 = dz * dz;
        for (let y = lo[1]; y <= hi[1]; y++) {
          const dy = (y - c[1]) * vc[1], dyz = dy * dy + dz2;
          if (dyz > R2) continue;
          const row = (z * N[1] + y) * N[0];
          for (let x = lo[0]; x <= hi[0]; x++) {
            const dx = (x - c[0]) * vc[0], d2 = dx * dx + dyz;
            if (d2 > R2 || d2 >= D[row + x]) continue;
            D[row + x] = d2;
            if (owner) owner[row + x] = i;
            rgb = rgb || rgbOf(i);
            const o = 4 * (row + x); C[o] = rgb[0]; C[o + 1] = rgb[1]; C[o + 2] = rgb[2];
          }
        }
      }
    }
    for (let v = 0; v < D.length; v++) {
      const d = Math.sqrt(D[v]);
      C[4 * v + 3] = d <= radius ? 255 : d >= Rm ? 0 : Math.round(255 * (Rm - d) / (Rm - radius));
    }
    return {rgba: C, size: N, sq: [sh[2] / (N[0] * k), sh[1] / (N[1] * k), sh[0] / (N[2] * k)], owner, k, sh};
  }

  // ---------------------------------------------------------------- problems per residue: modelgeom.py's residue_problems
  // on report.json's residue table, the same kinds, thresholds and texts (tests/test_problem_kinds.py runs both on one
  // report). [kind, chip label, help, minor]; a minor kind is listed and counted, never a problem (not in All).
  const PROBLEMS = [
    ['rama', 'Rama', 'Ramachandran outliers: φ / ψ outside the allowed contours of their Top8000 class (Lovell et al. 2003)', false],
    ['ramaa', 'Rama allowed', 'allowed, not favoured φ / ψ: the residues that lower "Ramachandran favoured"', true],
    ['rotamer', 'Rotamer', 'side chains below the 0.3rd percentile of the Top8000 rotamers', false],
    ['cablam', 'CaBLAM', 'CaBLAM outliers: carbonyl directions unusual for the Cα trace (below 1 % of the reference; Williams et al. 2018)', false],
    ['cageom', 'Cα geometry', 'Cα geometry outliers: the Cα trace itself unusual (below 0.5 % of the reference; CaBLAM)', false],
    ['cbeta', 'Cβ', 'Cβ ≥ 0.25 Å from its ideal position from N, Cα, C (Lovell et al. 2003): a strained backbone or a wrong side chain; ≥ 1 Å: the Cα hand may be inverted', false],
    ['cis', 'cis', 'cis peptides not before a proline (rare in proteins: ~0.03 %)', false],
    ['cispro', 'cis-Pro', 'cis peptides before a proline (~5 % of prolines): check the density', true],
    ['twisted', 'Twisted', 'peptides with ω 30 - 150° from cis: neither cis nor trans', false],
    ['bond', 'Bond', 'bond lengths more than 4 σ from Engh & Huber (backbone, Cβ); counted bond by bond', false],
    ['angle', 'Angle', 'bond angles more than 4 σ from Engh & Huber (backbone, Cβ); counted angle by angle', false],
    ['disulfide', 'Disulfide', 'cysteine pairs that can close a disulfide but are not bonded (SG-SG ≤ 4.5 Å, Cβ-Cβ ≤ 5 Å, both χ1 able to reach it), or recorded as one and now apart', false],
    ['ssgeom', 'SS geometry', 'disulfides with SG-SG more than 0.1 Å from 2.05 Å, a Cβ-SG-SG angle more than 16° from 103.5°, or |χ3| below 40°', false],
    ['pucker', 'Pucker', 'RNA nucleotides whose sugar pucker (δ) disagrees with the distance of the 3′ phosphate from the glycosidic bond (≥ 2.9 Å: C3′-endo, below: C2′-endo; MolProbity, Chen et al. 2010)', false],
    ['clash', 'Clash', 'residues with a clash: two atoms overlapping by 0.4 Å or more (MolProbity\'s all-atom rule, hydrogens placed)', false],
    ['water', 'Water', 'waters nearer than 2.2 Å to an N / O or 2.8 Å to a C / S of another residue: inside that residue\'s density, not a water there', false],
    ['q', 'Density', 'Q-score more than 0.3 below the expected Q at the map\'s resolution (Pintilie et al. 2020)', false],
    ['missing', 'Missing', 'residues lacking heavy atoms of their amino acid', false]];
  const LIMITS = {ROT_OUTLIER: 0.003, CABLAM_OUTLIER: 0.01, CABLAM_CA_OUTLIER: 0.005, CBETA_OUTLIER_A: 0.25, CBETA_HAND_A: 1.0,
    OUTLIER_SIGMA: 4.0, Q_BELOW: 0.3, RAMA_Z_LIMIT: 2.0, RMSZ_LIMIT: 1.0, CLASHSCORE_LIMIT: 10.0, HEAVY_CONTACTS_LIMIT: 5.0, RAMA_Z_SHOW: 8, CLASH_PEERS_FROM: 1.5,
    SS_D: 2.050, SS_A: 103.5, SS_OUT_D: 0.1, SS_OUT_ANGLE: 16.0, SS_CHI3_MIN: 40.0};
  // the deposited cryo-EM models' clashscore by resolution (modelgeom.py CLASHSCORE_PEERS: wwPDB validation reports,
  // scripts/clashscore_wwpdb_percentiles.py): [upper resolution edge in Å, clashscore at CLASH_POINTS]
  const CLASH_POINTS = [10, 25, 50, 75, 90, 95, 99];
  const CLASHSCORE_PEERS = [[2.0, [0.8, 1.8, 3.2, 5.4, 7.4, 8.9, 16.8]], [2.5, [1.4, 2.8, 4.6, 6.9, 9.9, 13.0, 19.8]],
    [3.0, [2.2, 3.8, 5.9, 8.6, 12.0, 14.9, 24.9]], [3.5, [2.6, 4.5, 6.8, 9.9, 14.1, 18.0, 35.6]],
    [4.0, [2.9, 5.0, 7.9, 12.1, 17.7, 23.2, 44.2]], [5.0, [2.6, 5.4, 8.9, 14.8, 24.6, 33.7, 70.9]],
    [10.0, [1.0, 3.9, 9.4, 19.6, 37.6, 59.4, 144.7]]];
  const MINOR = new Set(PROBLEMS.filter(p => p[3]).map(p => p[0]));
  const fin = v => (v === null || v === undefined || v === '' || typeof v === 'boolean') ? null : (isFinite(+v) ? +v : null);
  const col = (R, k, i) => { const c = R[k]; return c && i < c.length ? fin(c[i]) : null; };
  const str = (R, k, i) => { const c = R[k]; return c && i < c.length && c[i] != null ? String(c[i]) : ''; };
  // residue i's problems [{kind, text}] in PROBLEMS order (a column the table lacks is not judged)
  function residueProblems(R, i, qExpected) {
    const L = LIMITS, f = {};
    const name = R.name ? str(R, 'name', i) : resName((R.key || [])[i]);
    if (WAT.has(name)) {                       // a water: only whether it sits where it cannot be (modelgeom.water_contacts)
      const d = col(R, 'water_close', i);
      return d !== null ? [{kind: 'water', text: `${d.toFixed(2)} Å from ${str(R, 'water_partner', i) || 'an atom'}`}] : [];
    }
    const rama = col(R, 'rama', i);
    if (rama === 0 || rama === 1) {
      const phi = col(R, 'phi', i), psi = col(R, 'psi', i);
      const where = phi !== null && psi !== null ? ` (${str(R, 'rama_class', i)}: φ ${phi.toFixed(0)}°, ψ ${psi.toFixed(0)}°)` : '';
      f[rama === 0 ? 'rama' : 'ramaa'] = (rama === 0 ? 'Ramachandran outlier' : 'Ramachandran allowed') + where;
    }
    const p = col(R, 'rotamer', i);
    if (p !== null && p < L.ROT_OUTLIER) f.rotamer = `rotamer outlier (${(100 * p).toFixed(2)} % of Top8000)`;
    let c = col(R, 'cablam', i);
    if (c !== null && c < L.CABLAM_OUTLIER) f.cablam = `CaBLAM outlier (${(100 * c).toFixed(2)} %)`;
    c = col(R, 'cablam_ca', i);
    if (c !== null && c < L.CABLAM_CA_OUTLIER) f.cageom = `Cα geometry outlier (${(100 * c).toFixed(2)} %)`;
    const d = col(R, 'cbeta_dev', i);
    if (d !== null && d >= L.CBETA_OUTLIER_A) f.cbeta = `Cβ ${d.toFixed(2)} Å off` + (d >= L.CBETA_HAND_A ? ' (the Cα hand inverted?)' : '');
    const cis = col(R, 'cis', i);
    if (cis === 1 || cis === 2) {
      const om = col(R, 'omega', i), w = om !== null ? ` (ω ${om.toFixed(0)}°)` : '';
      if (cis === 2) f.twisted = `twisted peptide${w}`;
      else {
        const nx = R.name ? str(R, 'name', i + 1) : '';
        const pro = R.cis_pro ? !!(R.cis_pro[i]) : (nx === 'PRO' || nx === 'HYP');
        f[pro ? 'cispro' : 'cis'] = (pro ? 'cis-Pro peptide' : 'cis peptide') + w;
      }
    }
    if (R.bond_out) {
      for (const kind of ['bond', 'angle']) {
        const n = col(R, `${kind}_out`, i) || 0;
        if (n) f[kind] = `${str(R, `${kind}_ww`, i) || kind} ${(col(R, `${kind}_wz`, i) || 0).toFixed(1)} σ` + (n > 1 ? ` (+${n - 1} more)` : '');
      }
    } else {                                   // (an older report: the residue's worst bond or angle alone)
      const z = col(R, 'bond_z', i);
      if (z !== null && z > L.OUTLIER_SIGMA) { const what = str(R, 'bond_what', i) || 'bond'; f[/^angle/.test(what) ? 'angle' : 'bond'] = `${what} ${z.toFixed(1)} σ`; }
    }
    const st = str(R, 'ss_state', i);
    if (st) {
      const p = str(R, 'ss_partner', i) || '?', d = col(R, 'ss_d', i), dd = d !== null ? `SG-SG ${d.toFixed(2)} Å` : 'SG-SG ?';
      if (st === 'open') f.disulfide = `disulfide not formed with ${p} (${dd})`;
      else if (st === 'broken') f.disulfide = `disulfide broken: recorded with ${p}, ${dd}`;
      else if (st === 'formed') {
        const a1 = col(R, 'ss_a1', i), a2 = col(R, 'ss_a2', i), c3 = col(R, 'ss_chi3', i);
        if (d !== null && a1 !== null && a2 !== null && c3 !== null && (Math.abs(d - L.SS_D) > L.SS_OUT_D ||
            Math.max(Math.abs(a1 - L.SS_A), Math.abs(a2 - L.SS_A)) > L.SS_OUT_ANGLE || Math.abs(c3) < L.SS_CHI3_MIN))
          f.ssgeom = `disulfide with ${p}: ${dd}, Cβ-SG-SG ${a1.toFixed(0)}° / ${a2.toFixed(0)}°, χ3 ${c3.toFixed(0)}°`;
      }
    }
    if (col(R, 'pucker', i)) f.pucker = str(R, 'pucker_what', i) || 'sugar pucker against the base - phosphate distance';
    let n = col(R, 'clashes', i) || 0;
    if (n > 0) f.clash = `${n} clash${n > 1 ? 'es' : ''}`;
    const q = col(R, 'q', i);
    if (qExpected != null && q !== null && q < qExpected - L.Q_BELOW) f.q = `low Q ${q.toFixed(2)} (expected ${(+qExpected).toFixed(2)})`;
    n = col(R, 'missing', i) || 0;
    if (n > 0) { const nm = str(R, 'missing_names', i); f.missing = `${n} atom${n > 1 ? 's' : ''} missing` + (nm ? ` (${nm})` : ''); }
    return PROBLEMS.filter(([k]) => k in f).map(([k]) => ({kind: k, text: f[k]}));
  }
  // how many the report counts for one residue's problem: bond / angle outliers one by one, other kinds one per residue
  const problemWeight = (kind, text) => { if (kind !== 'bond' && kind !== 'angle') return 1; const m = /\(\+(\d+) more\)/.exec(String(text || '')); return m ? 1 + +m[1] : 1; };
  // the report's residues to check: {i, key, q, items: [{kind, text}], why: [texts], kinds: [kinds]}, worst Q first
  function badResidues(R, qExpected) {
    const out = [], n = (R.key || []).length;
    for (let i = 0; i < n; i++) {
      const items = residueProblems(R, i, qExpected);
      if (items.length) out.push({i, key: R.key[i], q: R.q ? R.q[i] : null, items, why: items.map(x => x.text), kinds: items.map(x => x.kind)});
    }
    out.sort((a, b) => (a.q ?? 9) - (b.q ?? 9));
    return out;
  }
  // {kind: count} over the list (problemWeight each)
  function problemCounts(L) {
    const out = Object.fromEntries(PROBLEMS.map(p => [p[0], 0]));
    for (const b of L || []) for (const x of b.items || []) out[x.kind] = (out[x.kind] || 0) + problemWeight(x.kind, x.text);
    return out;
  }
  // the whole model's numbers outside their range: modelgeom.py's model_problems on the report's summary S
  // modelgeom.py clash_percentile / clash_percentile_text: an all-atom clashscore among the cryo-EM models deposited
  // at a similar resolution ({pct, open, lo, hi} | null; the sentence, '' without a resolution in 1.5 - 10 Å)
  function clashPercentile(score, resolutionA) {
    const v = fin(score), r = fin(resolutionA);
    if (v === null || r === null || r < LIMITS.CLASH_PEERS_FROM || r >= CLASHSCORE_PEERS[CLASHSCORE_PEERS.length - 1][0]) return null;
    let lo = LIMITS.CLASH_PEERS_FROM, hi = 0, pts = null;
    for (const [h, p] of CLASHSCORE_PEERS) { hi = h; pts = p; if (r < h) break; lo = h; }
    const n = pts.length;
    if (v < pts[0]) return {pct: CLASH_POINTS[0], open: 'below', lo, hi};
    if (v >= pts[n - 1]) return {pct: CLASH_POINTS[n - 1], open: 'above', lo, hi};
    for (let i = 0; i < n - 1; i++) if (v < pts[i + 1]) {
      const f = (v - pts[i]) / (pts[i + 1] - pts[i]);
      return {pct: Math.floor(CLASH_POINTS[i] + f * (CLASH_POINTS[i + 1] - CLASH_POINTS[i]) + 0.5), open: '', lo, hi};
    }
    return null;
  }
  function clashPercentileText(score, resolutionA) {
    const c = clashPercentile(score, resolutionA);
    if (!c) return '';
    const much = c.open === 'below' ? 'fewer than ' : c.open === 'above' ? 'more than ' : '';
    return `higher than that of ${much}${c.pct} % of the cryo-EM models deposited at ${c.lo.toFixed(1)} - ${c.hi.toFixed(1)} Å`;
  }
  function modelProblems(S, restrained, R) {
    S = S || {}; const L = LIMITS, out = [];
    for (const [part, code] of [['whole', 'W'], ['helix', 'H'], ['sheet', 'S'], ['loop', 'L']]) {
      const z = fin(S[`rama_z_${part}`]);
      if (z === null || Math.abs(z) <= L.RAMA_Z_LIMIT) continue;
      const n = S[`rama_z_${part}_n`], sd = fin(S[`rama_z_${part}_sd`]);
      const head = `Rama-Z (${part}) ${z >= 0 ? '+' : '-'}${Math.abs(z).toFixed(2)}` + (sd !== null ? ` ± ${sd.toFixed(2)}` : '') + (n ? `, ${n} residues` : '');
      let keys = [], text, fix;
      if (z < 0) {
        text = `${head}: more residues in sparse regions of the Ramachandran plot than reference structures have (negative: an unusual φ / ψ distribution; Sobolev et al. 2020)`;
        fix = 'review the residues listed, least likely φ / ψ first: a peptide flip or backrub where the density allows, then refine';
        if (R && R.rama_z) {
          const sc = [];
          for (let i = 0; i < R.key.length; i++) { const v = fin(R.rama_z[i]); if (v !== null && (code === 'W' || (R.ss && R.ss[i] === code))) sc.push([v, String(R.key[i])]); }
          sc.sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
          keys = sc.slice(0, L.RAMA_Z_SHOW).map(x => x[1]);
        }
      } else {
        text = `${head}: φ / ψ crowd the most populated regions more than reference structures do (positive: suspiciously ideal, as a model held there by Ramachandran restraints)`;
        fix = 're-refine with a lower Ramachandran restraint weight (or none) and judge it by the map; no residue is wrong on its own';
      }
      if (restrained) text += '; refined under the same Top8000 tables, so it mostly reports the restraints';
      out.push({kind: `rama_z_${part}`, label: `Rama-Z (${part})`, value: Math.round(z * 100) / 100, text, fix, residues: keys});
    }
    for (const [k, label, what, chip] of [['bond_rmsz', 'Bond rmsZ', 'bond lengths', 'Bond'], ['angle_rmsz', 'Angle rmsZ', 'bond angles', 'Angle']]) {
      const v = fin(S[k]);
      if (v !== null && v > L.RMSZ_LIMIT) out.push({kind: k, label, value: Math.round(v * 100) / 100, residues: [],
        text: `${label} ${v.toFixed(2)}: the ${what} spread wider than the Engh & Huber library's own sd (rmsZ 1)`,
        fix: `regularize or refine the residues of the ${chip} filter; with many, refine the whole model at a lower map weight`});
    }
    const [v, kind] = clashNumber(S);
    if (kind === 'all-atom' && v > L.CLASHSCORE_LIMIT) out.push({kind: 'clash_score', label: 'Clashscore', value: Math.round(v * 10) / 10, residues: [],
      text: `Clashscore ${v.toFixed(1)}: above ${L.CLASHSCORE_LIMIT} clashes per 1000 atoms (MolProbity's all-atom clashscore: hydrogens placed, overlaps of 0.4 Å or more)`
        + (clashPercentileText(v, S.resolution_a) ? `; ${clashPercentileText(v, S.resolution_a)}` : ''),
      fix: 'the Clash filter lists the residues: rotamer auto-fit for side chains, refine here for the rest'});
    else if (kind === 'heavy' && v > L.HEAVY_CONTACTS_LIMIT) out.push({kind: 'clash_score', label: 'Heavy-atom contacts', value: Math.round(v * 10) / 10, residues: [],
      text: `Heavy-atom contacts ${v.toFixed(1)} per 1000 atoms: above ${L.HEAVY_CONTACTS_LIMIT} (no hydrogens placed: not a clashscore, which counts more pairs)`,
      fix: 'the Clash filter lists the residues: rotamer auto-fit for side chains, refine here for the rest'});
    return out;
  }
  // a summary's clash number [value, kind] (modelgeom.clash_number): 'all-atom' = MolProbity's clashscore (clash_kind, or the
  // clashscore key of older reports), 'heavy' = heavy-atom contacts per 1000 heavy atoms (a quick or older summary), else [null, null]
  function clashNumber(S) {
    S = S || {};
    if (S.clash_kind === 'all-atom' && fin(S.clash_score) !== null) return [fin(S.clash_score), 'all-atom'];
    if (fin(S.clashscore) !== null) return [fin(S.clashscore), 'all-atom'];
    const v = fin(S.clash_score);
    return v !== null ? [v, 'heavy'] : [null, null];
  }
  // the label and hint of a clash number of that kind (every page's wording)
  function clashLabel(kind) {
    return kind === 'heavy'
      ? ['Heavy-atom contacts', 'heavy-atom pairs overlapping by 0.4 Å or more, per 1000 heavy atoms: no hydrogens placed, so not a clashscore (which counts more pairs)']
      : ['Clashscore', 'MolProbity\'s all-atom clashscore: hydrogens placed as Reduce places them, atom pairs overlapping by 0.4 Å or more (Probe\'s rules), per 1000 atoms'];
  }

  // the editor's tools for a residue's problems (modeltools.Checks items {kind, text, status}; the fixed ones left out),
  // the one to try first at [0] (key s), the others after it, each with the reason for it. op is modeledit.js's: fill
  // (complete the side chain), fit (auto-fit rotamer), cis (cis <-> trans of the peptide after it), flip / flipb (pepflip
  // after / before), rub (backrub), rebuild (the residue ± 2 rebuilt, ends held: modelrebuild), refine (the sphere around it, live), reg (regularize), tug (tug mode). FIX_RULES is
  // fixqueue.py's: the first rule whose kind is open gives the first fix.
  const FIX_RULES = [
    ['missing', 'fill', 'atoms are missing: built first, nothing else can be judged without them'],
    ['disulfide', 'ssform', 'two cysteines that can close a disulfide: bonded and refined - check that the density joins the SG atoms'],
    ['cis', 'cis', 'cis peptides not before a proline are rare: turned trans, the map decides'],
    ['twisted', 'refine', 'a twisted peptide: refined under the peptide-plane restraints it comes back planar'],
    ['ssgeom', 'refine', 'a disulfide off its geometry: refined in the map under the disulfide restraints'],
    ['rotamer', 'fit', 'a rotamer outlier: the library rotamer that fits the map best'],
    ['hand', 'refine', 'a Cβ over 1 Å off: the Cα hand may be inverted; refinement restores it under the chirality restraint - check the density'],
    ['rama', 'rebuild', 'a Ramachandran outlier: the residue ± 2 rebuilt from the Ramachandran densities with its ends held (a flipped peptide either side included)'],
    ['rama', 'flipb', 'a Ramachandran outlier is most often a peptide plane flipped about the Cα - Cα axis (here the one before the residue)'],
    ['rama', 'flip', 'the other peptide of the residue (after it)'],
    ['rama', 'rub', 'backrub: the residue and both peptides turned together'],
    ['cablam', 'flipb', 'a CaBLAM outlier: a carbonyl points against the Cα trace, most often a flipped peptide (here the one before the residue)'],
    ['cablam', 'flip', 'the other carbonyl CaBLAM reads (the peptide after the residue)'],
    ['cablam', 'rebuild', 'the stretch rebuilt with its ends held, where the flips leave it'],
    ['cablam', 'rub', 'backrub: both peptides turned together'],
    ['cbeta', 'refine', 'a Cβ off its ideal place: a strained backbone or side chain, relaxed by refining the zone'],
    ['cbeta', 'fit', 'a wrong side chain can push the Cβ off: the best library rotamer'],
    ['cageom', 'rebuild', 'the Cα trace itself is unusual: the residue ± 2 rebuilt with the residues either side held and fitted to the map'],
    ['cageom', 'refine', 'or the zone refined in the map'],
    ['ramaa', 'rebuild', 'allowed, not favoured: the residue ± 2 rebuilt from the Ramachandran densities with its ends held'],
    ['ramaa', 'rub', 'allowed, not favoured: backrub moves the residue with both peptides'],
    ['ramaa', 'flip', 'or the peptide after it flipped'],
    ['cispro', 'cis', 'a cis-Pro is often right (~5 % of prolines): turn it trans only where the density says so'],
    ['pucker', 'refine', 'a sugar pucker against its phosphate: the zone refined in the map - the pucker restraint follows the present δ, so a sugar the density puts in the other pucker stays flagged: check the density and the base - phosphate geometry'],
    ['bond', 'refine', 'a bond outlier: refined in the map under the restraints'],
    ['angle', 'refine', 'an angle outlier: refined in the map under the restraints'],
    ['clash', 'refine', 'clashing atoms: refining the zone pushes them apart'],
    ['water', 'delw', 'a water inside a residue\'s density (nearer than a hydrogen bond): delete it; Find waters places waters 2.4 - 3.4 Å from an N or O'],
    ['q', 'refine', 'outside its density: refine the zone into the map'],
    ['clash', 'fit', 'a side chain in the wrong place often clashes: the best library rotamer'],
    ['q', 'fit', 'a side chain outside the density: the best library rotamer'],
    ['q', 'tug', 'far from the density: drag it in'],
    ['q', 'rub', 'backrub: the residue moved with its peptides'],
    ['bond', 'reg', 'geometry alone (no map), if the map holds it strained'],
    ['angle', 'reg', 'geometry alone (no map), if the map holds it strained'],
    ['twisted', 'reg', 'geometry alone (no map), if the map holds it twisted'],
    ['*', 'refine', 'the sphere around it refined in the map']];
  const FIX = {fill: ['Fill side chain', 'k', 'the missing side-chain atoms from the library, fitted in the map'],
    fit: ['Auto-fit rotamer', 'j', 'the library rotamer that fits the map best, refined with the residue alone'],
    cis: ['Cis ↔ trans', '', 'the peptide after this residue turned cis ↔ trans, then refined'],
    flip: ['Pepflip after', 'q', 'the peptide after this residue turned 180°, the four residues around it refined'],
    flipb: ['Pepflip before', '', 'the peptide before this residue turned 180°, the four residues around it refined'],
    rub: ['Backrub', '', 'the residue turned with its two peptides about its neighbours\' C-alphas (±30°), best in the map, then refined'],
    rebuild: ['Rebuild', 'Shift+Y', 'the residue ± 2 rebuilt with the residues either side held: backbones sampled from the Ramachandran densities, closed onto them, the best in the map with side chains fitted, then refined'],
    refine: ['Refine here', '', 'the sphere around it refined in the map, running until Accept'],
    reg: ['Regularize', '', 'the sphere around it, geometry only (no map)'],
    delw: ['Delete water', '', 'the water removed (one edit: Undo brings it back)'],
    tug: ['Tug', 'u', 'tug mode: drag an atom into the density (the zone refines around it)'],
    ssform: ['Form disulfide', 'Shift+S', 'the cysteine and its partner bonded (SG-SG 2.05 Å, Cβ-SG-SG 103.5°, χ3 ±90°), the SG atoms put where they reach, then refined with their neighbours until Accept']};
  function openKinds(open) {
    const k = new Set();
    for (const x of open) {
      let kind = x.kind; const text = String(x.text || '').toLowerCase();
      if (kind === 'cis' && /twisted/.test(text)) kind = 'twisted';
      else if (kind === 'geometry') kind = /^angle/.test(text) ? 'angle' : 'bond';
      k.add(kind);
      if (kind === 'cbeta' && /hand/.test(text)) k.add('hand');
    }
    return k;
  }
  function fixesFor(items) {
    const open = (items || []).filter(x => x && x.status !== 'fixed');
    if (!open.length) return [];
    const k = openKinds(open), seen = new Set(), out = [];
    for (const [kind, op, reason] of FIX_RULES) {
      if ((kind === '*' || k.has(kind)) && !seen.has(op)) { seen.add(op); out.push({op, label: FIX[op][0], key: FIX[op][1], why: FIX[op][2], reason, kind}); }
    }
    return out;
  }

  // the next / previous problem from here (n / p): order = the residues of the list as shown; at = the problem chosen (-1:
  // none), cur = the residue chosen (-1: none). On the list: the next one round; off it: the first one after cur (before, d < 0)
  function nextProblem(order, at, cur, d) {
    const L = order || [], n = L.length;
    if (!n) return -1;
    let k = L.indexOf(at >= 0 ? at : cur);
    if (k < 0) { k = L.findIndex(r => r > cur); k = d > 0 ? (k < 0 ? 0 : k) : (k < 0 ? n - 1 : (k - 1 + n) % n); }
    else k = (k + (d > 0 ? 1 : -1) + n) % n;
    return L[k];
  }
  // Find waters' list (modeledit.js): the candidate sites (modelbuild.find_waters, highest first) that pass the sliders f
  // {sigma, dmin, dmax, hb, carbon, spacing}, H-bond partners counted within dmin - dmax. placed: the points (A) of waters
  // added since the search - an atom a site must not clash with and is spaced from like a kept site (as from the model's
  // waters at the search, the site's d_water: Check placed's spacing rule), never a partner
  // that lets a site pass (else Add all brings a second shell of sites bound only to the waters just added; a new Find,
  // which counts the model's waters, is the way to look for those). A site the user dismissed
  // (not_water) is left out and crowds no other
  function waterSites(sites, f, placed = []) {
    const keep = [], dd = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]), anyMin = Math.min(f.dmin, 2.4);
    for (const s of sites || []) {
      if (s.not_water) continue;
      const pw = placed.map(p => dd(p, s.point)), dw = Math.min(pw.length ? Math.min(...pw) : Infinity, s.d_water ?? Infinity), dAny = Math.min(s.d_any, dw);
      if (s.height < f.sigma || s.d_polar < f.dmin || s.d_polar > f.dmax || dAny < anyMin || s.d_carbon < f.carbon || dw < f.spacing) continue;
      const pd = s.partner_d || [], pn = s.partners || [];
      const hit = pd.map(d => d >= f.dmin && d <= f.dmax), hbn = hit.filter(Boolean).length;
      if (hbn < f.hb) continue;
      if (keep.some(k => dd(k.point, s.point) < f.spacing)) continue;
      keep.push(Object.assign({}, s, {hbonds: hbn, partners: pn.filter((_, i) => hit[i]), d_any: dAny}));
    }
    return keep;
  }

  // Check placed waters (modeledit.js): the model's waters W (modelbuild.water_numbers, numbers as a site's) that break
  // any of waterSites' rules for the sliders f - [{...w, hbonds, breaks: [{rule, text}]}]. Spacing as for sites (higher
  // first): of two waters nearer than f.spacing only the one on less density breaks it
  function waterBreaks(W, f) {
    const out = [], anyMin = Math.min(f.dmin, 2.4), x2 = v => (+v).toFixed(2), x1 = v => (+v).toFixed(1);
    (W || []).forEach((w, i) => {
      const B = [], pd = w.partner_d || [], hbn = pd.filter(d => d >= f.dmin && d <= f.dmax).length;
      if (w.height < f.sigma) B.push({rule: 'sigma', text: `density ${x1(w.height)} σ < ${x1(f.sigma)} σ`});
      if (w.d_polar < f.dmin) B.push({rule: 'dmin', text: `N / O ${x2(w.d_polar)} Å < ${x2(f.dmin)} Å (${w.partner})`});
      else if (w.d_polar > f.dmax) B.push({rule: 'dmax', text: `nearest N / O ${w.d_polar >= 99 ? 'none' : x2(w.d_polar) + ' Å'} > ${x2(f.dmax)} Å`});
      if (w.d_any < anyMin && w.d_any < Math.min(w.d_polar, w.d_carbon)) B.push({rule: 'atom', text: `an atom ${x2(w.d_any)} Å < ${x2(anyMin)} Å`});
      if (w.d_carbon < f.carbon) B.push({rule: 'carbon', text: `C ${x2(w.d_carbon)} Å < ${x2(f.carbon)} Å`});
      if (hbn < f.hb) B.push({rule: 'hb', text: `${hbn} H-bond partner${hbn === 1 ? '' : 's'} < ${f.hb}`});
      const nw = (w.near_w || []).find(([j, d]) => d < f.spacing && W[j] && (W[j].height > w.height || (W[j].height === w.height && j < i)));
      if (nw) B.push({rule: 'spacing', text: `${x2(nw[1])} Å from water ${String(W[nw[0]].key).replace(/:/g, ' ')} (more density) < ${x2(f.spacing)} Å`});
      if (B.length) out.push(Object.assign({}, w, {hbonds: hbn, breaks: B}));
    });
    return out;
  }

  // chain + residue number -> residue index ("735", "A 735", "A:735"), -1 when it is not there
  function findResidue(keys, chain, text) {
    const t = String(text).trim().replace(/[:\s]+/g, ' ');
    const m = t.match(/^(?:([A-Za-z0-9]+)\s+)?(-?\d+)[A-Za-z]?$/);
    if (!m) return -1;
    const c = m[1] || chain, num = m[2];
    for (let i = 0; i < keys.length; i++) {
      const p = String(keys[i]).split(':');
      if (p[1] === num && (!c || p[0] === c)) return i;
    }
    return -1;
  }

  // ligands: the residues a model page shows beside the chains (kind LIGAND / SUGAR; ions too with ions = true; never
  // waters), in trace order. A model with up to LIGANDS_SHOWN of them shows them all from the start (ligandsShown):
  // a bound inhibitor is what one opens such a model to see; more (a glycan shell, a fragment screen) stay near the
  // chosen residue until the Ligands box is ticked.
  const LIGANDS_SHOWN = 50;
  const isLigandKind = (k, ions = true) => k === LIGAND || k === SUGAR || (ions && k === ION);
  function ligandResidues(T, kindsOf, ions = false) {
    const k = kindsOf || kinds(T), out = [];
    for (let r = 0; r < k.length; r++) if (isLigandKind(k[r], ions)) out.push(r);
    return out;
  }
  function ligandsShown(T, kindsOf, saved = null, max = LIGANDS_SHOWN) {
    if (saved === '1' || saved === true) return true;
    if (saved === '0' || saved === false) return false;
    const n = ligandResidues(T, kindsOf).length;
    return n > 0 && n <= max;
  }
  // per chain its ligands, sugars and ions: {chain: [{ti, name, num, kind}]} (the chain bar's "L · 201 aa + YRE 301")
  function chainLigands(T, kindsOf) {
    const keys = (T.residues || {}).key || [], chain = (T.residues || {}).chain || [], k = kindsOf || kinds(T), out = {};
    for (const r of ligandResidues(T, k, true)) {
      const p = String(keys[r]).split(':'), c = chain[r] ?? p[0];
      (out[c] = out[c] || []).push({ti: r, name: resName(keys[r]), num: p[1] || '', kind: k[r]});
    }
    return out;
  }
  // a chain's ligands as text: "YRE 301", "NAG 401, NAG 402 + 5 more"
  function ligandText(list, max = 3) {
    if (!list || !list.length) return '';
    const s = list.slice(0, max).map(x => `${x.name} ${x.num}`).join(', ');
    return list.length > max ? `${s} + ${list.length - max} more` : s;
  }
  // the sequence line's tail: what a chain holds besides the polymer residues its line shows (shown: a Set of the
  // trace indices the polymer line has; null: every protein / nucleic residue counts as shown), so that nothing in the
  // model is missing from the sequence viewer. {chain: [{ti, name, num, kind}]} in file order, waters too.
  const WATERS_GROUPED = 20;
  function chainTail(T, kindsOf, shown = null) {
    const keys = (T.residues || {}).key || [], chain = (T.residues || {}).chain || [], k = kindsOf || kinds(T), out = {};
    for (let r = 0; r < keys.length; r++) {
      if (shown ? shown.has(r) : (k[r] === PROTEIN || k[r] === NUCLEIC)) continue;
      const p = String(keys[r]).split(':'), c = chain[r] ?? p[0];
      (out[c] = out[c] || []).push({ti: r, name: resName(keys[r]), num: p[1] || '', kind: k[r]});
    }
    return out;
  }
  // a tail as the cells the line draws: ligands and sugars first (with any residue the polymer line left out), then
  // ions, then waters, each in file order; more than max waters are one cell {group: true, n, members, ti: the first}
  // unless expanded
  const tailRank = k => k === ION ? 1 : k === WATER ? 2 : 0;
  function tailCells(list, expanded = false, max = WATERS_GROUPED) {
    const L = (list || []).map((x, i) => [tailRank(x.kind), i, x]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(a => a[2]);
    const w = L.filter(x => x.kind === WATER);
    if (expanded || w.length <= max) return L;
    return L.filter(x => x.kind !== WATER).concat([{ti: w[0].ti, name: w[0].name, num: '', kind: WATER, group: true, n: w.length, members: w.map(x => x.ti)}]);
  }
  // the chains with a tail and no polymer line (a chain of ligands, ions or waters only), in file order
  function tailChains(tail, polymer) {
    const has = new Set(polymer || []);
    return Object.keys(tail || {}).filter(c => !has.has(c) && tail[c].length).sort((a, b) => tail[a][0].ti - tail[b][0].ti);
  }
  // a tail as text for the chain's chip: ligands by name ("YRE 301, 2 ions, 523 waters"), or counted (names false:
  // "3 ligands, 1 ion")
  function tailText(list, names = true, max = 3) {
    if (!list || !list.length) return '';
    const lig = list.filter(x => tailRank(x.kind) === 0), ni = list.filter(x => x.kind === ION).length, nw = list.length - lig.length - ni;
    const n = (k, w) => `${k} ${w}${k === 1 ? '' : 's'}`;
    return [lig.length ? (names ? ligandText(lig, max) : n(lig.length, 'ligand')) : '', ni ? n(ni, 'ion') : '', nw ? n(nw, 'water') : '']
      .filter(Boolean).join(', ');
  }

  const ELEM = {C: '#c8c8c8', N: '#4f7dff', O: '#ff4a42', S: '#ffd53f', P: '#ff9f40', SE: '#ffa040', MG: '#6bdc6b', NA: '#a070ff', K: '#a070ff', CL: '#60e060', ZN: '#8a8ad0', FE: '#e07030', CA: '#6bdc6b', MN: '#b070c0', F: '#90e050', BR: '#b05030', I: '#a040c0'};
  // chains: no blue, red, yellow or orange (a stick's carbons take this colour next to N, O, S, P)
  const CHAIN = ['#46c2a8', '#c39bea', '#a9cf5a', '#ee9cb6', '#7fd6e8', '#d9c47a', '#7fd68a', '#b0a7f0', '#e8a67c', '#9ac3c9'];
  const LOW = [208, 59, 59], MID = [250, 178, 25], HIGH = [57, 135, 229], GREY = [138, 143, 153];
  const hex = h => { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const lerp = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
  const ramp = t => { const x = Math.max(0, Math.min(1, t)); return x < 0.5 ? lerp(LOW, MID, 2 * x) : lerp(MID, HIGH, 2 * x - 1); };
  // a residue's colours (RGB per residue, Uint8Array): chain, or a score on the ramp (low: red, high: blue), its range [a, b]
  function residueColors(T, by, chainOf, range) {
    const R = T.residues, n = (R.key || []).length, out = new Uint8Array(3 * n);
    const idx = new Map();
    for (let r = 0; r < n; r++) {
      let c;
      if (by === 'chain' || by === 'element' || !R[by]) {
        const k = R.chain[r]; if (!idx.has(k)) idx.set(k, idx.size);
        c = hex(CHAIN[idx.get(k) % CHAIN.length]);
      } else {
        const v = R[by][r];
        const d = range[1] - range[0];
        c = v == null ? GREY : ramp((v - range[0]) / (Math.abs(d) < 1e-9 ? 1 : d));
      }
      out[3 * r] = c[0]; out[3 * r + 1] = c[1]; out[3 * r + 2] = c[2];
    }
    return out;
  }
  const RAMP = Array.from({length: 16}, (_, k) => { const c = ramp(k / 15); return `rgb(${c[0]},${c[1]},${c[2]})`; });
  // a score's range: fixed for Q and CC; B from the data, low B (well ordered) blue
  const RANGE = {q: [0.1, 0.8], cc: [0.2, 0.9]};
  function rangeOf(R, by) {
    if (RANGE[by]) return RANGE[by];
    const v = (R[by] || []).filter(x => x != null).sort((a, b) => a - b);
    if (!v.length) return [0, 1];
    const hi = v[Math.floor(0.95 * (v.length - 1))], lo = v[Math.floor(0.05 * (v.length - 1))];
    return [hi, lo];                             // reversed: high B at the red end
  }

  // ------------------------------------------------------------------ the editor's environment of a residue: its distances to the atoms around it
  // atom names: T.name (the editor fills it from its worker); without them every N / O counts as donor and acceptor
  const VDW = {H: 1.10, C: 1.70, N: 1.55, O: 1.52, S: 1.80, P: 1.80, SE: 1.90, F: 1.47, CL: 1.75};
  // the "too close" rule's radii (modelgeom.heavy_radii: Probe's, a C=O carbon 1.65 - a residue's main-chain C, Asp / Asn CG,
  // Glu / Gln CD); 0: not counted (hydrogens, other elements, waters). With Bondi's O 1.52 the backbone O(i) ... C(i+1) of a
  // tight turn (2.7 - 2.8 A) was drawn as a clash, which MolProbity does not count
  const HEAVY_R = {C: 1.70, N: 1.55, O: 1.40, S: 1.80, P: 1.80, SE: 1.90, F: 1.30, CL: 1.77}, R_CARBONYL = 1.65;
  const CARBONYL_SIDE = {ASP: 'CG', ASN: 'CG', GLU: 'CD', GLN: 'CD'};
  const AA_EXTRA = {MSE: 'MET', SEP: 'SER', TPO: 'THR', PTR: 'TYR', HYP: 'PRO', CSO: 'CYS', MLY: 'LYS', HIE: 'HIS', HID: 'HIS', HIP: 'HIS',
    CYX: 'CYS', ASH: 'ASP', GLH: 'GLU', CME: 'CYS', KCX: 'LYS', ALY: 'LYS', M3L: 'LYS'};
  const AA20 = new Set(['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']);
  function heavyRadius(el, name, rname, kind) {
    if (kind === WATER) return 0;
    const r = HEAVY_R[el];
    if (r === undefined) return 0;
    if (el === 'C' && name) {
      const std = AA_EXTRA[rname] || rname;
      if (AA20.has(std) && (name === 'C' || CARBONYL_SIDE[std] === name)) return R_CARBONYL;
    }
    return r;
  }
  const CLASH_OVERLAP = 0.4, HBOND_MIN = 2.2, HB_MAX = 3.5, HB_MIN = 2.5;
  // bonded neighbours per atom from T.bonds (cached on the trace's bonds array)
  function adjacency(T) {
    const B = T.bonds || [];
    if (T._adj && T._adjOf === B && T._adj.length === T.n_atoms) return T._adj;
    const adj = Array.from({length: T.n_atoms}, () => []);
    for (let k = 0; k + 1 < B.length; k += 2) { adj[B[k]].push(B[k + 1]); adj[B[k + 1]].push(B[k]); }
    Object.defineProperty(T, '_adj', {value: adj, writable: true, configurable: true, enumerable: false});
    Object.defineProperty(T, '_adjOf', {value: B, writable: true, configurable: true, enumerable: false});
    return adj;
  }
  function within3(adj, a, b) {                  // b within three bonds of a
    if (a === b) return true;
    let front = [a]; const seen = new Set([a]);
    for (let d = 0; d < 3; d++) {
      const nx = [];
      for (const x of front) for (const y of adj[x]) { if (y === b) return true; if (!seen.has(y)) { seen.add(y); nx.push(y); } }
      front = nx;
    }
    return false;
  }
  const ACC_ONLY_O = new Set(['O', 'OXT', 'OD1', 'OD2', 'OE1', 'OE2', 'O1P', 'O2P', 'OP1', 'OP2', 'O4\'', 'O3P']);
  // donor / acceptor of an N or O (heavy atoms; no hydrogens in the model): a main-chain N donates (not Pro's), its O accepts; His N both;
  // hydroxyls, waters, ligands' and nucleic acids' N / O both; carboxylate / carbonyl O accept only
  function polarRole(el, name, rname, kind) {
    if (el === 'O') {
      if (kind === WATER) return 3;
      if (kind === PROTEIN && ACC_ONLY_O.has(name)) return 2;
      return name ? (ACC_ONLY_O.has(name) && kind !== LIGAND && kind !== SUGAR ? 2 : 3) : 3;
    }
    if (el === 'N') {
      if (kind === PROTEIN) {
        if (name === 'N') return rname === 'PRO' ? 0 : 1;
        if (rname === 'HIS' || rname === 'HIE' || rname === 'HID' || rname === 'HIP') return 3;
        return name ? 1 : 3;
      }
      return 3;
    }
    return 0;                                     // 1 donor, 2 acceptor, 3 both
  }
  // hydrogen bonds and too-close pairs of these atoms with every other atom (clashes: modelgeom.heavy_contacts' rule - heavy atoms,
  // Probe's radii (heavyRadius) summed less the distance >= 0.4 A, not within three bonds, N / O pairs only below 2.2 A, waters,
  // hydrogens and unknown elements out; a quick rule for moving coordinates, not MolProbity's clash list, which needs hydrogens;
  // H-bonds: a donor and an acceptor 2.5 - 3.5 A apart, not within three bonds, each bonded heavy neighbour at >= 90 deg).
  // opts.inside: pairs among the given atoms too (each once: an area, not one residue); opts.contact_a > 0: every other pair
  // closer than that, not within three bonds, in .contacts
  function environment(T, atoms, kindsOf = null, opts = {}) {
    const X = T.xyz, ap = T.apix || 1, n = T.n_atoms, res = T.res, adj = adjacency(T);
    const kd = kindsOf || kinds(T), names = T.name || null;
    const el = i => { const e = String(T.element[i]).toUpperCase(); return e === 'D' ? 'H' : e; };
    const rn = i => resName((T.residues.key || [])[res[i]]);
    const mine = new Set(atoms);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const a of atoms) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], X[3 * a + c]); hi[c] = Math.max(hi[c], X[3 * a + c]); }
    const cmax = Math.max(0, +opts.contact_a || 0), reach = Math.max(4.0, cmax), m = reach / ap, near = [];
    const inside = !!opts.inside;
    for (let i = 0; i < n; i++) {
      if (mine.has(i) && !inside) continue;
      const x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
      if (x < lo[0] - m || x > hi[0] + m || y < lo[1] - m || y > hi[1] + m || z < lo[2] - m || z > hi[2] + m) continue;
      near.push(i);
    }
    const hb = [], cl = [], ct = [];
    const angOk = (d, a) => {                     // every heavy neighbour X of d: the angle X - d ... a >= 90 deg
      for (const x of adj[d]) {
        if (el(x) === 'H') continue;
        const u = [0, 1, 2].map(c => X[3 * x + c] - X[3 * d + c]), v = [0, 1, 2].map(c => X[3 * a + c] - X[3 * d + c]);
        if (u[0] * v[0] + u[1] * v[1] + u[2] * v[2] > 0) return false;
      }
      return true;
    };
    for (const a of atoms) {
      const ea = el(a), ka = kd[res[a]], va = heavyRadius(ea, names ? String(names[a]).trim() : '', rn(a), ka), ua = va > 0;
      const ra = (ea === 'N' || ea === 'O') ? polarRole(ea, names ? names[a] : '', rn(a), ka) : 0;
      for (const b of near) {
        if (b === a || (inside && b < a && mine.has(b))) continue;        // a pair inside the set once
        const d = dist3(X, a, b) * ap;
        if (d > reach) continue;
        const eb = el(b), kb = kd[res[b]];
        const vb = heavyRadius(eb, names ? String(names[b]).trim() : '', rn(b), kb), ub = vb > 0;
        const polar = (ea === 'N' || ea === 'O') && (eb === 'N' || eb === 'O');
        if (ua && ub) {
          const ov = va + vb - d;
          const hit = polar ? d < HBOND_MIN : ov >= CLASH_OVERLAP;
          if (hit && d <= 4.0 && !within3(adj, a, b)) { cl.push({a, b, d, overlap: ov}); continue; }
        }
        let rb = 0;
        if (polar && ra && d >= HB_MIN && d <= HB_MAX && (rb = polarRole(eb, names ? names[b] : '', rn(b), kb))) {
          const ab = (ra & 1) && (rb & 2) && angOk(a, b) && angOk(b, a), ba = (rb & 1) && (ra & 2) && angOk(b, a) && angOk(a, b);
          if ((ab || ba) && !within3(adj, a, b)) { hb.push({a, b, d, donor: ab ? a : b}); continue; }
        }
        if (cmax && d <= cmax && ea !== 'H' && eb !== 'H' && !within3(adj, a, b)) ct.push({a, b, d});
      }
    }
    return {hbonds: hb, clashes: cl, contacts: ct};
  }
  // the atom nearest a point (voxels) among atoms not of these kinds, within maxA: {atom, d (A)} or null
  function nearestAtom(T, p, maxA = 3, skip = null) {
    const X = T.xyz, ap = T.apix || 1;
    let best = -1, bd = (maxA / ap) ** 2;
    for (let i = 0; i < T.n_atoms; i++) {
      if (skip && skip(i)) continue;
      const d = (X[3 * i] - p[0]) ** 2 + (X[3 * i + 1] - p[1]) ** 2 + (X[3 * i + 2] - p[2]) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
    return best < 0 ? null : {atom: best, d: Math.sqrt(bd) * ap};
  }
  // an NCS copy's atoms put over another chain (op: R row-major 3x3, t: on the map file's voxels, x' = R x + t), only those
  // within radius (voxels) of a point: {xyz: voxels, pairs: local bonded pairs, atoms: their indices}
  function ghost(T, atoms, op, centre = null, radius = Infinity) {
    const X = T.xyz, R = op.R, t = op.t, keep = new Map(), xyz = [], idx = [];
    const r2 = radius * radius;
    for (const a of atoms) {
      const x = X[3 * a], y = X[3 * a + 1], z = X[3 * a + 2];
      const p = [R[0] * x + R[1] * y + R[2] * z + t[0], R[3] * x + R[4] * y + R[5] * z + t[1], R[6] * x + R[7] * y + R[8] * z + t[2]];
      if (centre && (p[0] - centre[0]) ** 2 + (p[1] - centre[1]) ** 2 + (p[2] - centre[2]) ** 2 > r2) continue;
      keep.set(a, idx.length); idx.push(a); xyz.push(p[0], p[1], p[2]);
    }
    const pairs = [], B = T.bonds || [];
    for (let k = 0; k + 1 < B.length; k += 2) {
      const i = keep.get(B[k]), j = keep.get(B[k + 1]);
      if (i !== undefined && j !== undefined) pairs.push(i, j);
    }
    return {xyz: Float32Array.from(xyz), pairs: Int32Array.from(pairs), atoms: Int32Array.from(idx)};
  }
  // a restraint's colour by how far it is from its target, in sigmas: green within 1, yellow at 2, red from 3
  function restraintColor(z) {
    const a = Math.min(3, Math.abs(z));
    const c = a < 1 ? [80, 220, 120] : a < 2 ? lerp([80, 220, 120], [250, 210, 60], a - 1) : lerp([250, 210, 60], [255, 70, 70], a - 2);
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  // the depth cue of the model view (modelview.js, every look; model, map and mesh alike): [start, end, strength] in view
  // depth (box units). o: {fog (0..1), focused, dist (the eye to the centre), ka (box units per A), from_a, len_a, radius
  // (the model's, box units)}. A residue in focus: full colour up to from_a behind the centre, then the fade over len_a;
  // the whole model: from the centre over 1.5 x its radius. [0, 0, 0]: no fog.
  function fogRange(o) {
    const F = Math.min(1, +o.fog || 0); if (F <= 0) return [0, 0, 0];
    let z0, z1;
    if (o.focused) { z0 = o.dist + Math.max(0, +o.from_a || 0) * o.ka; z1 = z0 + Math.max(0.5, +o.len_a || 0) * o.ka; }
    else { z0 = o.dist; z1 = o.dist + 1.5 * (o.radius || 0.4); }
    return [z0, Math.max(z1, z0 + 1e-3), F];
  }
  // the share of the background colour at view depth z (the shaders' fogOf: a smooth rise, the background itself at the end)
  function fogAt(f, z) {
    if (!(f[2] > 0)) return 0;
    const t = Math.min(1, Math.max(0, (z - f[0]) / Math.max(f[1] - f[0], 1e-5)));
    return f[2] * t * t * (3 - 2 * t);
  }

  // ------------------------------------------------------------------ the model for the ray tracer (modelview.js FS_TRACE)
  // One list of primitives in the box's units: capsules (bonds; a sphere when both ends are one point) and triangles (the
  // ribbon), each 4 RGBA32F texels in a texture of TRACE_W texels a row, ordered as the BVH's leaves reach them:
  //   capsule:  (a, r > 0) (b, colour a) (colour b, 0, 0, 0) (0, 0, 0, 0)
  //   triangle: (v0, -1 - colour 0) (v1, colour 1) (v2, colour 2) (normal 0, normal 1, normal 2, 0)
  // colours are 0xRRGGBB integers (exact in a float), normals octahedral, 12 bits a component (octNormal). The BVH: binned
  // SAH (16 bins, <= TRACE_LEAF primitives a leaf), nodes in depth-first order, 2 texels each: (lo, a) (hi, b); a leaf has
  // b = its count and a = its first primitive, an inner node b = 0 and a = its second child (the first is the next node).
  const TRACE_W = 4096, TRACE_LEAF = 4, TRACE_BINS = 16;
  const now_ = () => (typeof performance !== 'undefined' ? performance : Date).now();
  function octNormal(x, y, z) {
    const L = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
    let u = x / L, v = y / L;
    if (z < 0) { const u0 = u; u = (1 - Math.abs(v)) * (u0 >= 0 ? 1 : -1); v = (1 - Math.abs(u0)) * (v >= 0 ? 1 : -1); }
    const q = c => Math.max(0, Math.min(4095, Math.round((c * 0.5 + 0.5) * 4095)));
    return q(u) * 4096 + q(v);
  }
  function octDecode(f) {                       // octNormal's inverse (the shader's octN)
    let u = Math.floor(f / 4096) / 4095 * 2 - 1, v = (f % 4096) / 4095 * 2 - 1;
    const z = 1 - Math.abs(u) - Math.abs(v);
    if (z < 0) { const u0 = u; u = (1 - Math.abs(v)) * (u0 >= 0 ? 1 : -1); v = (1 - Math.abs(u0)) * (v >= 0 ? 1 : -1); }
    const L = Math.hypot(u, v, z) || 1;
    return [u / L, v / L, z / L];
  }
  // lo, hi: Float32Array(3 n) of the primitives' bounds -> {nodes: Float32Array(8 m), order: Uint32Array(n), m, depth}
  function bvhBuild(lo, hi, n) {
    const order = new Uint32Array(n), cen = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { order[i] = i; for (let c = 0; c < 3; c++) cen[3 * i + c] = 0.5 * (lo[3 * i + c] + hi[3 * i + c]); }
    let cap = Math.max(16, n + 8), nodes = new Float32Array(8 * cap), m = 0, depth = 0;
    const binN = new Int32Array(TRACE_BINS), binB = new Float64Array(6 * TRACE_BINS), right = new Float64Array(TRACE_BINS), bid = new Uint8Array(n);
    const area = (x0, y0, z0, x1, y1, z1) => { const a = x1 - x0, b = y1 - y0, c = z1 - z0; return a < 0 ? 0 : a * b + b * c + c * a; };
    const alloc = () => {
      if (m >= cap) { cap *= 2; const N2 = new Float32Array(8 * cap); N2.set(nodes); nodes = N2; }
      return m++;
    };
    const stack = [[0, n, 0, -1]];               // [start, end, depth, the parent whose second child this is (-1: none)]
    while (stack.length) {
      const [s, e, d, parent] = stack.pop();
      const i = alloc();
      if (parent >= 0) nodes[8 * parent + 3] = i;
      if (d > depth) depth = d;
      let bx0 = Infinity, by0 = Infinity, bz0 = Infinity, bx1 = -Infinity, by1 = -Infinity, bz1 = -Infinity;
      let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
      for (let k = s; k < e; k++) {
        const q = 3 * order[k];
        if (lo[q] < bx0) bx0 = lo[q]; if (lo[q + 1] < by0) by0 = lo[q + 1]; if (lo[q + 2] < bz0) bz0 = lo[q + 2];
        if (hi[q] > bx1) bx1 = hi[q]; if (hi[q + 1] > by1) by1 = hi[q + 1]; if (hi[q + 2] > bz1) bz1 = hi[q + 2];
        const x = cen[q], y = cen[q + 1], z = cen[q + 2];
        if (x < cx0) cx0 = x; if (y < cy0) cy0 = y; if (z < cz0) cz0 = z;
        if (x > cx1) cx1 = x; if (y > cy1) cy1 = y; if (z > cz1) cz1 = z;
      }
      const o = 8 * i, cnt = e - s;
      nodes[o] = bx0; nodes[o + 1] = by0; nodes[o + 2] = bz0; nodes[o + 4] = bx1; nodes[o + 5] = by1; nodes[o + 6] = bz1;
      if (cnt <= TRACE_LEAF) { nodes[o + 3] = s; nodes[o + 7] = cnt; continue; }
      const ex = cx1 - cx0, ey = cy1 - cy0, ez = cz1 - cz0, ax = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
      const c0 = [cx0, cy0, cz0][ax], w = [ex, ey, ez][ax];
      let mid = -1;
      if (w > 1e-12) {
        binN.fill(0);
        for (let b = 0; b < TRACE_BINS; b++) { binB[6 * b] = binB[6 * b + 1] = binB[6 * b + 2] = Infinity; binB[6 * b + 3] = binB[6 * b + 4] = binB[6 * b + 5] = -Infinity; }
        const kb = TRACE_BINS * (1 - 1e-6) / w;
        for (let k = s; k < e; k++) {
          const p = order[k], q = 3 * p, b = Math.min(TRACE_BINS - 1, (cen[q + ax] - c0) * kb | 0), B = 6 * b;
          bid[p] = b; binN[b]++;
          if (lo[q] < binB[B]) binB[B] = lo[q]; if (lo[q + 1] < binB[B + 1]) binB[B + 1] = lo[q + 1]; if (lo[q + 2] < binB[B + 2]) binB[B + 2] = lo[q + 2];
          if (hi[q] > binB[B + 3]) binB[B + 3] = hi[q]; if (hi[q + 1] > binB[B + 4]) binB[B + 4] = hi[q + 1]; if (hi[q + 2] > binB[B + 5]) binB[B + 5] = hi[q + 2];
        }
        // the surface-area cost of every split between bins, the cheapest kept
        let r0 = Infinity, r1 = Infinity, r2 = Infinity, r3 = -Infinity, r4 = -Infinity, r5 = -Infinity, rn = 0;
        for (let b = TRACE_BINS - 1; b > 0; b--) {
          const B = 6 * b; rn += binN[b];
          if (binN[b]) {
            r0 = Math.min(r0, binB[B]); r1 = Math.min(r1, binB[B + 1]); r2 = Math.min(r2, binB[B + 2]);
            r3 = Math.max(r3, binB[B + 3]); r4 = Math.max(r4, binB[B + 4]); r5 = Math.max(r5, binB[B + 5]);
          }
          right[b] = rn ? area(r0, r1, r2, r3, r4, r5) * rn : 0;
        }
        let l0 = Infinity, l1 = Infinity, l2 = Infinity, l3 = -Infinity, l4 = -Infinity, l5 = -Infinity, ln = 0, best = Infinity;
        for (let b = 0; b < TRACE_BINS - 1; b++) {
          const B = 6 * b; ln += binN[b];
          if (binN[b]) {
            l0 = Math.min(l0, binB[B]); l1 = Math.min(l1, binB[B + 1]); l2 = Math.min(l2, binB[B + 2]);
            l3 = Math.max(l3, binB[B + 3]); l4 = Math.max(l4, binB[B + 4]); l5 = Math.max(l5, binB[B + 5]);
          }
          if (!ln || ln === cnt) continue;
          const cost = area(l0, l1, l2, l3, l4, l5) * ln + right[b + 1];
          if (cost < best) { best = cost; mid = b; }
        }
      }
      let split = s + (cnt >> 1);                  // (every centroid at one point: halves by index)
      if (mid >= 0 && d < 32) {                    // (deeper: halves by index, so no tree is deeper than 32 + log2 n)
        let a = s, b = e - 1;
        while (a <= b) {
          if (bid[order[a]] <= mid) a++;
          else { const t = order[a]; order[a] = order[b]; order[b] = t; b--; }
        }
        if (a > s && a < e) split = a;
      }
      // depth-first order: the first child is the next node, so the second (its index goes into this node's 'a') waits
      nodes[o + 3] = 0; nodes[o + 7] = 0;
      stack.push([split, e, d + 1, i]);
      stack.push([s, split, d + 1, -1]);
    }
    return {nodes: nodes.subarray(0, 8 * m), order, m, depth};
  }
  // the scene -> the textures' data. caps: Float32Array(7 k) (a, b, radius; box units) + capCol: Uint32Array(2 k) (0xRRGGBB);
  // tris: Float32Array(9 t) (box units) + triNrm: Float32Array(9 t) + triCol: Uint32Array(3 t). Returns {prims, nodes
  // (rows of TRACE_W texels, zero-padded), n, m, rowsP, rowsN, depth, ms}
  // capMat / triMat (optional): a finish code per primitive in its 16th float (0: the scene's; the Studio's per-object
  // roughness / reflectivity, modelview materials: 1 + round(255 roughness) + 256 round(255 reflectivity))
  function traceScene({caps = new Float32Array(0), capCol = new Uint32Array(0), tris = new Float32Array(0), triNrm = new Float32Array(0), triCol = new Uint32Array(0), capMat = null, triMat = null} = {}) {
    const t0 = now_();
    const nc = Math.floor(caps.length / 7), nt = Math.floor(tris.length / 9), n = nc + nt;
    const lo = new Float32Array(3 * n), hi = new Float32Array(3 * n);
    for (let k = 0; k < nc; k++) {
      const g = 7 * k, r = caps[g + 6];
      for (let c = 0; c < 3; c++) { const a = caps[g + c], b = caps[g + 3 + c]; lo[3 * k + c] = Math.min(a, b) - r; hi[3 * k + c] = Math.max(a, b) + r; }
    }
    for (let k = 0; k < nt; k++) {
      const g = 9 * k, q = 3 * (nc + k);
      for (let c = 0; c < 3; c++) {
        const a = tris[g + c], b = tris[g + 3 + c], d = tris[g + 6 + c];
        lo[q + c] = Math.min(a, b, d) - 1e-6; hi[q + c] = Math.max(a, b, d) + 1e-6;
      }
    }
    let B;
    if (n) B = bvhBuild(lo, hi, n);
    else {                                         // nothing to draw: one empty leaf whose box no ray enters
      B = {nodes: new Float32Array([1, 1, 1, 0, -1, -1, -1, 0]), order: new Uint32Array(0), m: 1, depth: 0};
    }
    const rowsP = Math.max(1, Math.ceil(4 * Math.max(n, 1) / TRACE_W)), rowsN = Math.max(1, Math.ceil(2 * B.m / TRACE_W));
    const nodes = new Float32Array(4 * TRACE_W * rowsN);
    nodes.set(B.nodes);
    if (!n) nodes[7] = 1;                         // (a leaf of one zero primitive inside an empty box)
    const prims = tracePack({caps, capCol, tris, triNrm, triCol, capMat, triMat}, B.order);
    return {prims, nodes, order: B.order, n, m: B.m, rowsP, rowsN, depth: B.depth, ms: now_() - t0};
  }
  // the primitives' texture data in a BVH's leaf order (traceScene's; order[j]: the primitive at place j). The same
  // shapes in new colours (a colour, a selection, a material changed): packed again in the order of before - the BVH
  // depends on the shapes alone, so its nodes stay (modelview ensureBvh)
  function tracePack({caps = new Float32Array(0), capCol = new Uint32Array(0), tris = new Float32Array(0), triNrm = new Float32Array(0), triCol = new Uint32Array(0), capMat = null, triMat = null} = {}, order) {
    const nc = Math.floor(caps.length / 7), nt = Math.floor(tris.length / 9), n = nc + nt;
    const rowsP = Math.max(1, Math.ceil(4 * Math.max(n, 1) / TRACE_W)), prims = new Float32Array(4 * TRACE_W * rowsP);
    for (let j = 0; j < n; j++) {
      const p = order[j], o = 16 * j;
      if (p < nc) {
        const g = 7 * p;
        prims[o] = caps[g]; prims[o + 1] = caps[g + 1]; prims[o + 2] = caps[g + 2]; prims[o + 3] = Math.max(caps[g + 6], 1e-9);
        prims[o + 4] = caps[g + 3]; prims[o + 5] = caps[g + 4]; prims[o + 6] = caps[g + 5]; prims[o + 7] = capCol[2 * p];
        prims[o + 8] = capCol[2 * p + 1];
        if (capMat) prims[o + 15] = capMat[p];
      } else {
        const k = p - nc, g = 9 * k;
        for (let v = 0; v < 3; v++) { prims[o + 4 * v] = tris[g + 3 * v]; prims[o + 4 * v + 1] = tris[g + 3 * v + 1]; prims[o + 4 * v + 2] = tris[g + 3 * v + 2]; }
        prims[o + 3] = -1 - triCol[3 * k]; prims[o + 7] = triCol[3 * k + 1]; prims[o + 11] = triCol[3 * k + 2];
        for (let v = 0; v < 3; v++) prims[o + 12 + v] = octNormal(triNrm[g + 3 * v], triNrm[g + 3 * v + 1], triNrm[g + 3 * v + 2]);
        if (triMat) prims[o + 15] = triMat[k];
      }
    }
    return prims;
  }
  // a fingerprint of the tracer's shapes (what its BVH depends on: capsules, triangles; not colours or materials): two
  // 32-bit hashes of the arrays' bits and their lengths (equal fingerprints: the same shapes, but for a 2^-64 chance)
  function traceShapeKey({caps = new Float32Array(0), tris = new Float32Array(0)} = {}) {
    let h1 = 0x811c9dc5 | 0, h2 = 0x9e3779b9 | 0;
    for (const a of [caps, tris]) {
      const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
      h1 = Math.imul(h1 ^ u.length, 0x01000193); h2 = Math.imul(h2 ^ u.length, 0x85ebca6b);
      for (let i = 0; i < u.length; i++) {
        const x = u[i];
        h1 = Math.imul(h1 ^ x, 0x01000193);
        h2 = Math.imul((h2 << 5 | h2 >>> 27) ^ x, 0xc2b2ae35);
      }
    }
    return (h1 >>> 0).toString(16) + ':' + (h2 >>> 0).toString(16) + ':' + caps.length + ':' + tris.length;
  }
  // two typed arrays (or nulls) with the same values, element by element (the model view's revisions: what was drawn
  // before against what is made now)
  function sameArray(a, b) {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    // (typed arrays of one kind: their bytes 4 at a time - a ribosome's ribbon colours, 15 M bytes, in ~4 ms not ~13)
    if (a.buffer && b.buffer && a.BYTES_PER_ELEMENT === b.BYTES_PER_ELEMENT && a.constructor === b.constructor && !(a.byteOffset & 3) && !(b.byteOffset & 3)) {
      const n4 = a.byteLength >> 2, A = new Int32Array(a.buffer, a.byteOffset, n4), B = new Int32Array(b.buffer, b.byteOffset, n4);
      for (let i = 0; i < n4; i++) if (A[i] !== B[i]) return false;
      for (let i = n4 * 4 / a.BYTES_PER_ELEMENT; i < a.length; i++) if (a[i] !== b[i]) return false;
      return true;
    }
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  // two RGBA byte arrays with the same alphas (every fourth byte)
  function sameAlpha(a, b) {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 3; i < a.length; i += 4) if (a[i] !== b[i]) return false;
    return true;
  }
  // the model lighting's directions (modelview.js FS_MSL): n points of a Fibonacci sphere, ordered so that every prefix is
  // spread over the sphere (each next one the farthest from those before): a moving view uses the first 16 of them
  function shadowDirections(n = 64) {
    const P = [], ga = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < n; i++) {
      const z = 1 - 2 * (i + 0.5) / n, r = Math.sqrt(Math.max(0, 1 - z * z)), a = i * ga;
      P.push([r * Math.cos(a), r * Math.sin(a), z]);
    }
    const out = [P[0]], used = new Uint8Array(n), near = new Float64Array(n).fill(Infinity);
    used[0] = 1;
    for (let k = 1; k < n; k++) {
      const L = out[k - 1]; let best = -1, bd = -1;
      for (let i = 0; i < n; i++) {
        if (used[i]) continue;
        near[i] = Math.min(near[i], 1 - dot(P[i], L));
        if (near[i] > bd) { bd = near[i]; best = i; }
      }
      used[best] = 1; out.push(P[best]);
    }
    return out;
  }
  // a direction's light frame: columns x, y and the direction (FS_MSL basisU computes the same x)
  function lightBasis(d) {
    const a = Math.abs(d[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0], u = norm(cross(a, d)), v = cross(d, u);
    return [u[0], u[1], u[2], v[0], v[1], v[2], d[0], d[1], d[2]];
  }
  // the shader's tests in JS (tests/test_modelgeom.py checks the BVH against every primitive): ray o + t d, |d| = 1
  function raySphere(oc, d) { const b = dot(oc, d), h = b * b - dot(oc, oc) + 1; return h > 0 ? -b - Math.sqrt(h) : -1e9; }
  // capsule a-b of radius r (modelview FS_CAP's, Quilez), about the point of the ray nearest its middle, in radii: -1 for none
  function rayCapsule(o, d, a, b, r) {
    const t0 = (0.5 * (a[0] + b[0]) - o[0]) * d[0] + (0.5 * (a[1] + b[1]) - o[1]) * d[1] + (0.5 * (a[2] + b[2]) - o[2]) * d[2];
    const base = [o[0] + d[0] * t0, o[1] + d[1] * t0, o[2] + d[2] * t0];
    const A = [0, 1, 2].map(c => (a[c] - base[c]) / r), Bv = [0, 1, 2].map(c => (b[c] - base[c]) / r);
    const ba = sub(Bv, A), oa = A.map(x => -x), ob = Bv.map(x => -x), baba = dot(ba, ba);
    let tl;
    if (baba < 1e-6) tl = raySphere(oa, d);
    else {
      const bard = dot(ba, d), baoa = dot(ba, oa), Aq = baba - bard * bard;
      if (Aq < 1e-5 * baba) { const t1 = raySphere(oa, d), t2 = raySphere(ob, d); tl = t1 < -1e8 ? t2 : t2 < -1e8 ? t1 : Math.min(t1, t2); }
      else {
        const Bq = baba * dot(d, oa) - baoa * bard, Cq = baba * dot(oa, oa) - baoa * baoa - baba, h = Bq * Bq - Aq * Cq;
        if (h < 0) tl = -1e9;
        else {
          const t = (-Bq - Math.sqrt(h)) / Aq, y = baoa + t * bard;
          tl = y > 0 && y < baba ? t : raySphere(y <= 0 ? oa : ob, d);
        }
      }
    }
    return tl < -1e8 ? -1 : t0 + r * tl;
  }
  function rayTriangle(o, d, v0, v1, v2) {        // Moller-Trumbore, both faces; -1 for none
    const e1 = sub(v1, v0), e2 = sub(v2, v0), pv = cross(d, e2), det = dot(e1, pv);
    if (Math.abs(det) < 1e-20) return -1;
    const s = sub(o, v0), u = dot(s, pv) / det; if (u < 0 || u > 1) return -1;
    const qv = cross(s, e1), v = dot(d, qv) / det; if (v < 0 || u + v > 1) return -1;
    return dot(e2, qv) / det;
  }
  // the nearest primitive along the ray (traceScene's data, BVH order) between tmin and tmax: {t, prim} (prim -1: none);
  // tests: how many primitives were tested (the BVH's work)
  function traceRay(S, o, d, tmin = 1e-7, tmax = 1e9) {
    const P = S.prims, N = S.nodes, inv = d.map(x => 1 / (Math.abs(x) < 1e-12 ? (x < 0 ? -1e-12 : 1e-12) : x));
    const slab = i => {
      const q = 8 * i; let a = tmin, b = tmax;
      for (let c = 0; c < 3; c++) { const t1 = (N[q + c] - o[c]) * inv[c], t2 = (N[q + 4 + c] - o[c]) * inv[c]; a = Math.max(a, Math.min(t1, t2)); b = Math.min(b, Math.max(t1, t2)); }
      return a <= b ? a : Infinity;
    };
    let best = tmax, prim = -1, tests = 0;
    const stk = [0];
    while (stk.length) {
      const i = stk.pop(); if (slab(i) > best) continue;
      const q = 8 * i, cnt = N[q + 7];
      if (cnt > 0) {
        for (let j = N[q + 3]; j < N[q + 3] + cnt; j++) {
          const o16 = 16 * j, pv = k => [P[o16 + 4 * k], P[o16 + 4 * k + 1], P[o16 + 4 * k + 2]];
          const t = P[o16 + 3] > 0 ? rayCapsule(o, d, pv(0), pv(1), P[o16 + 3]) : rayTriangle(o, d, pv(0), pv(1), pv(2));
          tests++;
          if (t > tmin && t < best) { best = t; prim = j; }
        }
      } else { stk.push(N[q + 3]); stk.push(i + 1); }
    }
    return {t: prim < 0 ? -1 : best, prim, tests};
  }

  // labels of dashed lines (distances, bonds) without overlaps: each centred on its line's midpoint pushed off the line
  // along its screen normal by `offset` px (either side), else along the line; a label that would cover one placed before
  // it is dropped (shown: false; the page shows it on hover). items: [{x0, y0, x1, y1 (the line's ends, px), w, h}],
  // placed in the order given. Returns per item {x, y (the box's left / top), w, h, shown}
  function placeLabels(items, {offset = 9, gap = 2} = {}) {
    const placed = [], out = [];
    const hit = b => placed.some(q => b.x < q.x + q.w + gap && q.x < b.x + b.w + gap && b.y < q.y + q.h + gap && q.y < b.y + b.h + gap);
    for (const it of items) {
      const mx = (it.x0 + it.x1) / 2, my = (it.y0 + it.y1) / 2, dx = it.x1 - it.x0, dy = it.y1 - it.y0, L = Math.hypot(dx, dy) || 1;
      let nx = -dy / L, ny = dx / L;
      if (ny > 0) { nx = -nx; ny = -ny; }                       // (the side above the line first)
      const ux = dx / L, uy = dy / L, half = Math.abs(nx) * it.w / 2 + Math.abs(ny) * it.h / 2;   // (the box clears the line)
      const cands = [[nx, ny, 1], [-nx, -ny, 1], [nx + ux, ny + uy, 1], [nx - ux, ny - uy, 1], [-nx + ux, -ny + uy, 1], [-nx - ux, -ny - uy, 1]];
      let box = null;
      for (const [cx, cy] of cands) {
        const k = offset + half;
        const b = {x: mx + cx * k - it.w / 2, y: my + cy * k - it.h / 2, w: it.w, h: it.h};
        if (!hit(b)) { box = b; break; }
      }
      if (box) { placed.push(box); out.push(Object.assign(box, {shown: true})); }
      else out.push({x: mx + nx * (offset + half) - it.w / 2, y: my + ny * (offset + half) - it.h / 2, w: it.w, h: it.h, shown: false});
    }
    return out;
  }
  // ---------------------------------------------------------------- nucleotides: the bases over the backbone tube
  // (ChimeraX's nucleotides styles as what users expect; sticks on a ribosome were unreadable)
  //   nucleotides(T, kinds?) -> NT, cached per trace and its names: per nucleotide k its residue NT.res[k], NT.of[r] the
  //     nucleotide of residue r (-1); its atoms by name in NT.A[NSLOT k + SLOT[name]] (-1: none); ok[k] 1 when its base's
  //     6-ring is complete; purine[k] (the 5-ring C4 C5 N7 C8 N9 too); base[k] by its atoms (BASE: A C G U T, R another
  //     purine, Y another pyrimidine: a modified base reads as its parent - PSU as U, 7MG as G); glyc[k] the ring atom
  //     nearest C1' (N9 / N1; C5 of a pseudouridine); tip[k] the pairing face's N (N1 of a purine, N3 of a pyrimidine).
  //     Names: T.name (Studio, the editor) or T.na_names at T.na_atoms (modelval.trace_dict: the nucleic atoms' names);
  //     a trace without names (an older job's) has no ok nucleotide: its nucleotides stay sticks
  //   baseFrame(X, NT, k) -> {c, n, u, v, ring6, ring5}: the base's centre, plane normal (Newell's, of the 6-ring), in-plane
  //     axes (u from the glycosidic atom to the centre), ring atoms
  //   basePairs(T, NT) -> {partner (Int32Array per nucleotide, -1), pairs: [k, l, kind 0 Watson-Crick | 1 wobble, H-bonds]}
  //     by geometry: the pair's donor - acceptor distances (G-C N1-N3 with O6-N4 or N2-O2; A-U / A-T N1-N3 and N6-O4; G-U
  //     wobble N1-O2 and O6-N3, each <= 3.6 A), C1' - C1' 8 - 12.5 A, the base planes within 45 deg; each base at most once
  //     (the pair with more H-bonds, then the shorter ones, first)
  //   nucleicGeometry(T, NT, code(k), opts) -> {mesh {pos, nrm, res, idx, nv, ni, fill (per vertex 1: a filled ring)},
  //     caps {geo: 9 per capsule (p0, p1 voxels, radius A, residue, residue), n}, hide (per nucleotide 1: none of its atoms
  //     drawn), stats}. code: NA_STYLE per nucleotide (0 / sticks / rungs: none here - the atoms' sticks)
  const BASE = ['A', 'C', 'G', 'U', 'T', 'R', 'Y'];
  // by base (A red, C yellow, G green, U cyan, T blue - the usual nucleotide colours, softened to sit with chain colours)
  const BASE_COLORS = {A: '#E5685D', C: '#EFC23F', G: '#58B865', U: '#45AEDB', T: '#5B7FE0', R: '#C99A9A', Y: '#9AB0C9'};
  // the styles (codes in modelview's per-residue list): sticks (the earlier default: sugar and base atoms, a rung from the
  // tube to C4'), slab (a rounded box over the base, a tube from the backbone through C1'), rings (the slab's shape the
  // base's own rings), fill (sticks and the rings filled, the sugar's too), ladder (a rung per base pair, a stub for an
  // unpaired base), stubs (a rod from the backbone to the base's pairing face), rungs (the Illustrative preset's of
  // before: a stick from P to N1 / N3), off (the tube alone)
  const NA_STYLE = {sticks: 1, slab: 2, rings: 3, fill: 4, ladder: 5, stubs: 6, rungs: 7, off: 8};
  const SLOT = {P: 0, "C4'": 1, "C1'": 2, "O4'": 3, "C2'": 4, "C3'": 5, N1: 6, C2: 7, N3: 8, C4: 9, C5: 10, C6: 11, N7: 12, C8: 13,
    N9: 14, O6: 15, N6: 16, N2: 17, N4: 18, O2: 19, O4: 20, C7: 21, C5M: 21};
  const NSLOT = 22, R6 = [6, 7, 8, 9, 10, 11], R5 = [9, 10, 12, 13, 14], SUGAR_RING = [2, 4, 5, 1, 3];   // (C1' C2' C3' C4' O4')
  const naName = s => { const t = String(s == null ? '' : s).trim().toUpperCase(); return t.indexOf('*') < 0 ? t : t.replace(/\*/g, "'"); };
  const NA_NAMES = new WeakMap(), NT_CACHE = new WeakMap();
  function atomNames(T) {
    if (T.name) return T.name;
    if (!T.na_atoms || !T.na_names) return null;
    let a = NA_NAMES.get(T);
    if (!a || a.length !== T.n_atoms) {
      a = new Array(T.n_atoms).fill('');
      for (let k = 0; k < T.na_atoms.length; k++) if (T.na_atoms[k] < T.n_atoms) a[T.na_atoms[k]] = T.na_names[k];
      NA_NAMES.set(T, a);
    }
    return a;
  }
  function nucleotides(T, kd = null) {
    const names = atomNames(T), c = NT_CACHE.get(T);
    if (c && c.names === names && c.nA === T.n_atoms) return c;
    kd = kd || kinds(T);
    const nres = kd.length, of = new Int32Array(nres).fill(-1), list = [];
    for (let r = 0; r < nres; r++) if (kd[r] === NUCLEIC) { of[r] = list.length; list.push(r); }
    const n = list.length, A = new Int32Array(NSLOT * n).fill(-1), X = T.xyz;
    if (names) for (let i = 0; i < T.n_atoms; i++) {
      const k = of[T.res[i]]; if (k < 0) continue;
      const s = SLOT[naName(names[i])]; if (s !== undefined && A[NSLOT * k + s] < 0) A[NSLOT * k + s] = i;
    }
    const base = new Uint8Array(n).fill(255), purine = new Uint8Array(n), ok = new Uint8Array(n), glyc = new Int32Array(n).fill(-1), tip = new Int32Array(n).fill(-1);
    const keys = T.residues.key || [];
    for (let k = 0; k < n; k++) {
      const a = s => A[NSLOT * k + s];
      if (!R6.every(s => a(s) >= 0)) continue;
      const pur = R5.every(s => a(s) >= 0), rn = resName(keys[list[k]]);
      purine[k] = pur ? 1 : 0;
      base[k] = pur ? (a(15) >= 0 ? 2 : a(16) >= 0 ? 0 : 5) : a(18) >= 0 ? 1 : a(20) >= 0 ? (a(21) >= 0 || rn === 'DT' || rn === 'T' ? 4 : 3) : 6;
      let g = pur ? a(14) : a(6);
      const c1 = a(2);
      if (c1 >= 0) {                              // (the ring atom bonded to C1': a pseudouridine's is C5)
        let best = Infinity;
        for (const s of pur ? R6.concat(R5) : R6) { const d = dist3(X, c1, a(s)); if (d < best) { best = d; g = a(s); } }
      }
      glyc[k] = g; tip[k] = pur ? a(6) : a(8); ok[k] = 1;
    }
    const out = {n, res: Int32Array.from(list), of, A, base, purine, ok, glyc, tip, names, nA: T.n_atoms};
    NT_CACHE.set(T, out);
    return out;
  }
  const at3 = (X, i) => [X[3 * i], X[3 * i + 1], X[3 * i + 2]];
  // Newell's normal of a closed polygon of atoms (unit; [0, 0, 1] when degenerate)
  function newell(X, ids) {
    let nx = 0, ny = 0, nz = 0;
    for (let j = 0; j < ids.length; j++) {
      const p = at3(X, ids[j]), q = at3(X, ids[(j + 1) % ids.length]);
      nx += (p[1] - q[1]) * (p[2] + q[2]); ny += (p[2] - q[2]) * (p[0] + q[0]); nz += (p[0] - q[0]) * (p[1] + q[1]);
    }
    const L = Math.hypot(nx, ny, nz);
    return L > 1e-12 ? [nx / L, ny / L, nz / L] : [0, 0, 1];
  }
  function baseFrame(X, NT, k) {
    const a = s => NT.A[NSLOT * k + s], ring6 = R6.map(a), ring5 = NT.purine[k] ? R5.map(a) : [];
    const n = newell(X, ring6), all = ring6.concat(ring5.slice(2)), c = [0, 0, 0];
    for (const i of all) for (let j = 0; j < 3; j++) c[j] += X[3 * i + j] / all.length;
    let d = sub(c, at3(X, NT.glyc[k]));
    let dn = dot(d, n); d = [d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]];
    if (Math.hypot(...d) < 1e-9) { d = sub(at3(X, ring6[0]), c); dn = dot(d, n); d = [d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]]; }
    const u = norm(d), v = cross(n, u);
    return {c, n, u, v, ring6, ring5};
  }
  // the H-bonds of a pair: [slot on the purine (or G of a G-U pair), slot on the pyrimidine] - the first one required
  const PAIR_HB = {
    GC: [[6, 8], [15, 18], [17, 19]],             // G N1 - C N3, G O6 - C N4, G N2 - C O2
    AU: [[6, 8], [16, 20]], AT: [[6, 8], [16, 20]],   // A N1 - U N3, A N6 - U O4
    GU: [[6, 19], [15, 8]], GT: [[6, 19], [15, 8]],   // wobble: G N1 - U O2, G O6 - U N3
  };
  function basePairs(T, NT, {hb = 3.6, c1 = [8.0, 12.5], angle = 45} = {}) {
    const X = T.xyz, ap = T.apix || 1, n = NT.n, partner = new Int32Array(n).fill(-1), pairs = [];
    const cand = [];
    for (let k = 0; k < n; k++) if (NT.ok[k] && NT.base[k] <= 4 && NT.A[NSLOT * k + 2] >= 0) cand.push(k);
    if (!cand.length) return {partner, pairs};
    const c1a = k => NT.A[NSLOT * k + 2], nrm = new Map(), cosMax = Math.cos(angle * Math.PI / 180);
    const nOf = k => { let v = nrm.get(k); if (!v) { v = newell(X, R6.map(s => NT.A[NSLOT * k + s])); nrm.set(k, v); } return v; };
    const byAtom = new Map(cand.map(k => [c1a(k), k]));
    const g = grid(X, cand.map(c1a), c1[1] / ap), found = [];
    for (const k of cand) {
      const a = c1a(k);
      g.near(X[3 * a], X[3 * a + 1], X[3 * a + 2], b => {
        const l = byAtom.get(b); if (l === undefined || l <= k) return;
        const d = dist3(X, a, b) * ap; if (d < c1[0] || d > c1[1]) return;
        const bk = BASE[NT.base[k]], bl = BASE[NT.base[l]];
        let p = k, q = l, kind = 0, H = PAIR_HB[bk + bl];
        if (!H) { H = PAIR_HB[bl + bk]; p = l; q = k; }
        if (!H) return;
        if ((bk === 'G' || bl === 'G') && (bk + bl).match(/[UT]/)) kind = 1;
        if (Math.abs(dot(nOf(k), nOf(l))) < cosMax) return;
        let nh = 0, sum = 0;
        for (let j = 0; j < H.length; j++) {
          const x = NT.A[NSLOT * p + H[j][0]], y = NT.A[NSLOT * q + H[j][1]];
          const dd = x >= 0 && y >= 0 ? dist3(X, x, y) * ap : Infinity;
          if (dd <= hb) { nh++; sum += dd; } else if (j === 0) return;
        }
        if (nh < 2) return;
        found.push([k, l, kind, nh, sum]);
      });
    }
    found.sort((x, y) => y[3] - x[3] || x[4] - y[4]);
    for (const [k, l, kind, nh] of found) if (partner[k] < 0 && partner[l] < 0) { partner[k] = l; partner[l] = k; pairs.push(k, l, kind, nh); }
    return {partner, pairs};
  }
  // a slab's detail by the number of slabs: points per corner arc, rings across the rounded edge
  const slabLod = (count, software = false) => (software || count > 3000 ? {arc: 1, edge: 2} : count > 600 ? {arc: 2, edge: 3} : {arc: 3, edge: 4});
  // the shapes over the tube. opts: nucleic (the tube's diameter, A; or radius per residue: tube(r) -> diameter), thick
  // (a slab's thickness, A; or per nucleotide: thick(k) -> A), pad (a box beyond its ring atoms, A), lod ({arc, edge}; slabLod's by default), pairs (basePairs'
  // result: made here when a ladder needs it), plate (a filled ring's thickness, A)
  function nucleicGeometry(T, NT, code, opts = {}) {
    const t0 = now_(), X = T.xyz, ap = T.apix || 1, n = NT.n;
    const thickOf = typeof opts.thick === 'function' ? opts.thick : () => opts.thick || 1.0, pad = opts.pad != null ? opts.pad : 0.6, plate = opts.plate || 0.2;
    const tubeOf = typeof opts.tube === 'function' ? opts.tube : () => opts.nucleic || CARTOON.nucleic;
    const codes = new Uint8Array(n); let meshN = 0, wantPairs = false;
    for (let k = 0; k < n; k++) {
      const c = NT.ok[k] ? code(k) | 0 : 0; codes[k] = c;
      if (c === NA_STYLE.slab || c === NA_STYLE.rings || c === NA_STYLE.fill) meshN++;
      if (c === NA_STYLE.ladder) wantPairs = true;
    }
    const lod = opts.lod || slabLod(meshN, !!opts.software);
    const pairs = wantPairs ? (opts.pairs || basePairs(T, NT)) : null;
    // the tube's point for each residue: the spline (modelgeom ribbon: Catmull-Rom through the P atoms) half way to the next
    // P - where the sugar hangs; the last of a segment at its P; a nucleotide off the tube (no P, a lone one): its C4'
    const anchor = new Map();
    for (const seg of segments(T)) {
      const m = seg.length;
      if (m < 2 || T.element[seg[0]] !== 'P') continue;
      for (let i = 0; i < m; i++) {
        const r = T.res[seg[i]];
        if (i + 1 >= m) { anchor.set(r, at3(X, seg[i])); continue; }
        const p0 = 3 * seg[Math.max(0, i - 1)], p1 = 3 * seg[i], p2 = 3 * seg[i + 1], p3 = 3 * seg[Math.min(m - 1, i + 2)];
        anchor.set(r, [0, 1, 2].map(j => (-X[p0 + j] + 9 * X[p1 + j] + 9 * X[p2 + j] - X[p3 + j]) / 16));
      }
    }
    // (vertices into typed arrays grown by doubling: a ribosome's 4,600 slabs are ~150 k vertices)
    let cap0 = 4096, pos = new Float32Array(3 * cap0), nrm = new Float32Array(3 * cap0), res = new Float32Array(cap0), fill = new Uint8Array(cap0);
    let idx = new Uint32Array(3 * cap0), ni = 0, nv = 0;
    const cg = [], hide = new Uint8Array(n);
    const stats = {slabs: 0, rings: 0, plates: 0, rungs: 0, stubs: 0, tubes: 0, pairs: pairs ? pairs.pairs.length / 4 : 0};
    const growV = () => {
      cap0 *= 2;
      const p2 = new Float32Array(3 * cap0), n2 = new Float32Array(3 * cap0), r2 = new Float32Array(cap0), f2 = new Uint8Array(cap0);
      p2.set(pos); n2.set(nrm); r2.set(res); f2.set(fill); pos = p2; nrm = n2; res = r2; fill = f2;
    };
    const vtx = (x, y, z, a, b, c, r, f) => {
      if (nv >= cap0) growV();
      const o = 3 * nv; pos[o] = x; pos[o + 1] = y; pos[o + 2] = z; nrm[o] = a; nrm[o + 1] = b; nrm[o + 2] = c; res[nv] = r; fill[nv] = f;
      return nv++;
    };
    const vert = (p, q, r, f) => vtx(p[0], p[1], p[2], q[0], q[1], q[2], r, f);
    const tri = (a, b, c) => {
      if (ni + 3 > idx.length) { const i2 = new Uint32Array(2 * idx.length); i2.set(idx); idx = i2; }
      idx[ni++] = a; idx[ni++] = b; idx[ni++] = c;
    };
    const cap = (p, q, rad, r) => { cg.push(p[0], p[1], p[2], q[0], q[1], q[2], rad, r, r); };
    // a convex polygon (2D in the frame u, v about c, counter-clockwise about nn) swept by a sphere of radius t (voxels):
    // flat faces at +-t, the edge a half-round, each corner an arc of `arc` steps
    const E = lod.edge, CP = [], SP = [];
    for (let l = 0; l <= E; l++) { const ph = -0.5 * Math.PI + Math.PI * l / E; CP.push(Math.cos(ph)); SP.push(Math.sin(ph)); }
    const Qx = [], Qy = [], Qm = [], Qn = [];
    const prism = (poly, F, t, r) => {
      const c = F.c, u = F.u, v = F.v, nn = F.n, m = poly.length;
      let nq = 0;
      for (let k = 0; k < m; k++) {
        const pv = poly[(k + m - 1) % m], cu = poly[k], nx = poly[(k + 1) % m];
        const a0 = Math.atan2(-(cu[0] - pv[0]), cu[1] - pv[1]);
        let a1 = Math.atan2(-(nx[0] - cu[0]), nx[1] - cu[1]);
        while (a1 < a0) a1 += 2 * Math.PI;
        for (let j = 0; j <= lod.arc; j++) { const th = a0 + (a1 - a0) * j / lod.arc; Qx[nq] = cu[0]; Qy[nq] = cu[1]; Qm[nq] = Math.cos(th); Qn[nq] = Math.sin(th); nq++; }
      }
      const b0 = nv;
      for (let l = 0; l <= E; l++) {
        const cp = CP[l], sp = SP[l];
        for (let i = 0; i < nq; i++) {
          const mx = Qm[i], my = Qn[i];
          const N0 = cp * (mx * u[0] + my * v[0]) + sp * nn[0], N1 = cp * (mx * u[1] + my * v[1]) + sp * nn[1], N2 = cp * (mx * u[2] + my * v[2]) + sp * nn[2];
          const qx = Qx[i], qy = Qy[i];
          vtx(c[0] + qx * u[0] + qy * v[0] + t * N0, c[1] + qx * u[1] + qy * v[1] + t * N1, c[2] + qx * u[2] + qy * v[2] + t * N2, N0, N1, N2, r, 0);
        }
      }
      for (let l = 0; l < E; l++) for (let i = 0; i < nq; i++) {
        const a = b0 + l * nq + i, a2 = b0 + l * nq + (i + 1) % nq;
        tri(a, a2, a + nq); tri(a2, a2 + nq, a + nq);
      }
      let cx = 0, cy = 0; for (const p of poly) { cx += p[0] / m; cy += p[1] / m; }
      for (let s = 1; s >= -1; s -= 2) {          // the flat faces: a fan from the centre (each corner's arc: one point)
        const h = s * t, N0 = s * nn[0], N1 = s * nn[1], N2 = s * nn[2];
        const ce = vtx(c[0] + cx * u[0] + cy * v[0] + h * nn[0], c[1] + cx * u[1] + cy * v[1] + h * nn[1], c[2] + cx * u[2] + cy * v[2] + h * nn[2], N0, N1, N2, r, 0), f0 = nv;
        for (let k = 0; k < m; k++) { const qx = poly[k][0], qy = poly[k][1]; vtx(c[0] + qx * u[0] + qy * v[0] + h * nn[0], c[1] + qx * u[1] + qy * v[1] + h * nn[1], c[2] + qx * u[2] + qy * v[2] + h * nn[2], N0, N1, N2, r, 0); }
        for (let k = 0; k < m; k++) if (s > 0) tri(ce, f0 + k, f0 + (k + 1) % m); else tri(ce, f0 + (k + 1) % m, f0 + k);
      }
    };
    const in2 = (F, i) => { const d = sub(at3(X, i), F.c); return [dot(d, F.u), dot(d, F.v)]; };
    const ccw = P => { let s = 0; for (let k = 0; k < P.length; k++) { const a = P[k], b = P[(k + 1) % P.length]; s += a[0] * b[1] - b[0] * a[1]; } return s < 0 ? P.reverse() : P; };
    // a filled ring: the ring's atoms as they are (a sugar's pucker too), a thin plate either side of its mean plane
    const platen = (ids, r) => {
      const nn = newell(X, ids), h = 0.5 * plate / ap, m = ids.length;
      let c0 = 0, c1 = 0, c2 = 0;
      for (const i of ids) { c0 += X[3 * i] / m; c1 += X[3 * i + 1] / m; c2 += X[3 * i + 2] / m; }
      for (let s = 1; s >= -1; s -= 2) {
        const N0 = s * nn[0], N1 = s * nn[1], N2 = s * nn[2], o0 = h * N0, o1 = h * N1, o2 = h * N2;
        const ce = vtx(c0 + o0, c1 + o1, c2 + o2, N0, N1, N2, r, 1), f0 = nv;
        for (const i of ids) vtx(X[3 * i] + o0, X[3 * i + 1] + o1, X[3 * i + 2] + o2, N0, N1, N2, r, 1);
        for (let k = 0; k < m; k++) if (s > 0) tri(ce, f0 + k, f0 + (k + 1) % m); else tri(ce, f0 + (k + 1) % m, f0 + k);
      }
      const b0 = nv;                              // its edge: one quad per bond, facing out
      for (let k = 0; k < m; k++) {
        const p = 3 * ids[k], q = 3 * ids[(k + 1) % m];
        const e0 = X[q] - X[p], e1 = X[q + 1] - X[p + 1], e2 = X[q + 2] - X[p + 2];
        let a0 = e1 * nn[2] - e2 * nn[1], a1 = e2 * nn[0] - e0 * nn[2], a2 = e0 * nn[1] - e1 * nn[0];
        const L = Math.hypot(a0, a1, a2) || 1, sg = (a0 * (0.5 * (X[p] + X[q]) - c0) + a1 * (0.5 * (X[p + 1] + X[q + 1]) - c1) + a2 * (0.5 * (X[p + 2] + X[q + 2]) - c2)) < 0 ? -1 : 1;
        a0 *= sg / L; a1 *= sg / L; a2 *= sg / L;
        for (const P of [p, q]) for (let s = 1; s >= -1; s -= 2) vtx(X[P] + s * h * nn[0], X[P + 1] + s * h * nn[1], X[P + 2] + s * h * nn[2], a0, a1, a2, r, 1);
        const v0 = b0 + 4 * k; tri(v0, v0 + 1, v0 + 2); tri(v0 + 1, v0 + 3, v0 + 2);
      }
      stats.plates++;
    };
    for (let k = 0; k < n; k++) {
      const c = codes[k]; if (!c || c === NA_STYLE.sticks || c === NA_STYLE.rungs) continue;
      const r = NT.res[k], a = s => NT.A[NSLOT * k + s], tube = tubeOf(r), rad = 0.3 * tube;
      if (c === NA_STYLE.fill) {
        platen(R6.map(a), r);
        if (NT.purine[k]) platen(R5.map(a), r);
        if (SUGAR_RING.every(s => a(s) >= 0)) platen(SUGAR_RING.map(a), r);
        continue;
      }
      hide[k] = 1;
      if (c === NA_STYLE.off) continue;
      const c1 = a(2), tipP = at3(X, NT.tip[k]);
      const an = anchor.get(r) || (a(1) >= 0 ? at3(X, a(1)) : c1 >= 0 ? at3(X, c1) : null);
      if (c === NA_STYLE.slab || c === NA_STYLE.rings) {
        const F = baseFrame(X, NT, k), t = 0.5 * thickOf(k) / ap, g = at3(X, NT.glyc[k]);
        if (an && c1 >= 0) { cap(an, at3(X, c1), rad, r); cap(at3(X, c1), g, rad, r); stats.tubes++; }
        else if (an) { cap(an, g, rad, r); stats.tubes++; }
        if (c === NA_STYLE.slab) {
          const e = Math.max(0, pad / ap - t);
          let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
          for (const L of [F.ring6, F.ring5]) for (const i of L) {
            const dx = X[3 * i] - F.c[0], dy = X[3 * i + 1] - F.c[1], dz = X[3 * i + 2] - F.c[2];
            const pu = dx * F.u[0] + dy * F.u[1] + dz * F.u[2], pv = dx * F.v[0] + dy * F.v[1] + dz * F.v[2];
            if (pu < u0) u0 = pu; if (pu > u1) u1 = pu; if (pv < v0) v0 = pv; if (pv > v1) v1 = pv;
          }
          u0 -= e; u1 += e; v0 -= e; v1 += e;
          prism([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], F, t, r); stats.slabs++;
        } else {
          prism(ccw(F.ring6.map(i => in2(F, i))), F, t, r);
          if (F.ring5.length) prism(ccw(F.ring5.map(i => in2(F, i))), F, 0.97 * t, r);   // (a hair thinner: its faces not on the 6-ring's)
          stats.rings++;
        }
      } else if (c === NA_STYLE.ladder || c === NA_STYLE.stubs) {
        if (!an) continue;
        const l = c === NA_STYLE.ladder ? pairs.partner[k] : -1;
        if (l >= 0) {                             // each base its half of the rung: the backbone to the pair's middle
          const q = at3(X, NT.tip[l]), mid = [0, 1, 2].map(j => 0.5 * (tipP[j] + q[j]));
          cap(an, mid, rad, r); stats.rungs++;
        } else { cap(an, tipP, rad, r); stats.stubs++; }
      }
    }
    stats.rungs = stats.rungs / 2;
    const geo = Float32Array.from(cg);
    stats.triangles = ni / 3; stats.capsules = geo.length / 9; stats.ms = now_() - t0; stats.lod = lod;
    return {mesh: {pos: pos.slice(0, 3 * nv), nrm: nrm.slice(0, 3 * nv), res: res.slice(0, nv), idx: idx.slice(0, ni), fill: fill.slice(0, nv), nv, ni},
            caps: {geo, n: geo.length / 9}, hide, codes, pairs, stats};
  }
  // each residue's base colour (RGB bytes, 3 per residue; alpha 0 in a 4th byte when not a nucleotide with a known base)
  function baseColours(T, NT) {
    const nres = (T.residues.key || []).length, out = new Uint8Array(4 * nres), H = {};
    for (const b of BASE) H[b] = hex(BASE_COLORS[b]);
    for (let k = 0; k < NT.n; k++) {
      if (NT.base[k] === 255) continue;
      const r = NT.res[k], c = H[BASE[NT.base[k]]];
      out[4 * r] = c[0]; out[4 * r + 1] = c[1]; out[4 * r + 2] = c[2]; out[4 * r + 3] = 255;
    }
    return out;
  }
  // a live refinement frame's coordinates (modeledit.js pump): "xyz" a list, or fmt 'f32' "xyz_f32" = base64 of
  // little-endian float32 x y z (modelzone.Live.frame; a 46k-atom model's frame as JSON numbers was 1.2 MB and ~60 ms of
  // encoding between the editor's process and the dashboard); null unless it holds x y z of each of the run's n atoms,
  // all finite: a bad frame is never drawn
  function frameXyz(f, n) {
    let x = (f && f.xyz) || null;
    if (!x && f && f.xyz_f32) {
      const b = atob(f.xyz_f32);
      if (b.length !== 12 * n) return null;
      const u = new Uint8Array(b.length);
      for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
      x = new Float32Array(u.buffer);
    }
    if (!x || x.length !== 3 * n) return null;
    for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) return null;
    return x;
  }
  // the distance (px) of a point from a segment
  function segDist(px, py, x0, y0, x1, y1) {
    const dx = x1 - x0, dy = y1 - y0, L2 = dx * dx + dy * dy || 1, t = Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / L2));
    return Math.hypot(px - x0 - t * dx, py - y0 - t * dy);
  }
  return {PROTEIN, NUCLEIC, WATER, ION, SUGAR, LIGAND, kinds, segments, secondary, ribbon, CARTOON, CARTOON_MODERN, CARTOON_TUBE, CARTOON_STYLES, CARTOON_ALIASES, MODERN_QUALITY, cartoonOf, modernProfile, ribbonAnchor, ribbonLod, ribbonCaps, bridges, backboneLeft, CONTEXT, contextOf, contextFog, sticks, bondsNear, atomsByResidue, nearResidues, nearPoint,
          gridOf, voxToBox, zoneWeights, colourZone, badResidues, residueProblems, problemWeight, problemCounts, modelProblems, PROBLEMS, LIMITS, MINOR, FIX_RULES, fixesFor, nextProblem, waterSites, waterBreaks, findResidue, LIGANDS_SHOWN, isLigandKind, ligandResidues, ligandsShown, chainLigands, ligandText, WATERS_GROUPED, chainTail, tailCells, tailChains, tailText, residueColors, rangeOf, resName, hex, ELEM, CHAIN, RANGE, RAMP, scoreRamp: ramp,
          environment, nearestAtom, ghost, restraintColor, polarRole, VDW, HEAVY_R, heavyRadius, clashNumber, clashLabel, clashPercentile, clashPercentileText, CLASHSCORE_PEERS, CLASH_POINTS, fogRange, fogAt,
          TRACE_W, octNormal, octDecode, bvhBuild, traceScene, tracePack, traceShapeKey, sameArray, sameAlpha, rayCapsule, rayTriangle, traceRay, placeLabels, segDist, frameXyz,
          shadowDirections, lightBasis,
          nucleotides, baseFrame, basePairs, nucleicGeometry, baseColours, slabLod, atomNames, NA_STYLE, NSLOT, SLOT, BASE, BASE_COLORS};
});
