// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The model pages' map mesh (Coot's look: its blue cage) as line segments for modelview.js / volume.js to draw, in one of
// two styles (the page's setting, STYLES: 'auto' - the default: triangles unless the drawn region is large, then grid
// (autoStyle: by the region's cells) -, 'triangles' or 'grid'; style() / setStyle(), kept with the other mesh settings in localStorage
// celeris-mr-mesh, key s):
//   'triangles': every edge of the isosurface's marching-cubes triangles, each drawn once - the face
//     segments and, inside each cell's polygon, its diagonals (each polygon cut into triangles by the shortest diagonal
//     first, so no fan of slivers); a wire mesh of the surface (earlier versions cut each polygon as a fixed fan)
//   'grid': the map contoured on the three sets of grid planes (x, y and z = const; marching squares on each grid slice
//     at the level) - the face segments of marching cubes alone, no diagonals: the chicken wire
// No DOM, no GL: node runs it (tests/test_mapmesh.py).
//   CelerisMapMesh.extract(data, size [z, y, x], start [z, y, x], level, {style, centre: [x, y, z] voxels, radius: voxels,
//     step, planes, clip: {centre, radius, pad, dust}, maxSegments}) -> {seg: Float32Array (x0 y0 z0 x1 y1 z1 per segment, voxels of
//     the map file), n: segments, style, polygons (one per marching-cubes polygon), triangles, cells, ms, over
//     (more than maxSegments: stopped, seg empty), dropped (segments of stray pieces at the clip sphere), cacheBytes}.
//     The vertex cache holds two z-slices of edges (24 NX NY bytes; the whole box's, 12 NX NY NZ bytes, was 200 MB for a
//     256^3 map)
//     style: 'triangles' | 'grid' (anything else: 'triangles'); extract never reads the page's setting - callers resolve
//       it (autoStyle) and pass it
//     step: the grid's spacing in voxels of the map file (0.5 for refine2's grid; start stays in the file's voxels)
//     centre / radius: cells wholly outside this sphere are skipped (a cull: lines reach up to a cell past it)
//     planes ('grid' only): k - contours only on every k-th grid plane of each axis (index from the sub-box's start), each
//       traced over the whole grid: refine2's grid with planes 2 = the file's grid planes with smoother contours (2 x the
//       segments of the file's grid, not 8 x). 'triangles' on refine2's grid is the finer triangle mesh (about 4 x)
//     clip: {centre, radius, pad, dust} (voxels of the file): the lines cut exactly at radius + pad (pad 0 by default);
//       a piece of the mesh reaching outside radius with less than dust of line inside radius is left out - the stubs
//       and specks at the zone's edge (the pieces and their line are the grid contours', so both styles leave out the same
//       pieces; a 'triangles' diagonal goes with the pieces at its ends, or, cut at both ends, is measured on its own).
//       Pieces wholly inside are kept, however small (density in the zone)
//   CelerisMapMesh.refine2(data, size) -> {data, size}: the sub-box at half its voxel size (2n - 1 points per axis), the
//     file's values kept at the even points, Catmull-Rom (cubic, interpolating) in between, axis by axis
// The cell table is made here from the cube's faces instead of being typed in: on every face whose corners change sign
// the crossings are paired (two crossings: one segment; four, the saddle: by the face's bilinear value at its saddle
// point - the asymptotic decider, TABLE below; a rule of the face alone, so the cells sharing a face always agree and the
// cage has no gaps), each crossing edge then lies on
// exactly two face segments of the cell, so they close into polygons (the marching-cubes polygon of the cell; 'grid':
// counted, not drawn). Vertices lie on the cell edges where the trilinear map crosses the level (linear interpolation, as
// Coot and every marching cubes; a crossing exactly on a grid point is one vertex for every edge through it, so no
// zero-length or repeated segment). Each face segment is emitted by one of the two cells sharing its face (the cell on the
// face's high side), a polygon's diagonals by its own cell (one lying in a face plane, which the cell beyond could also
// draw, is checked against those drawn), so no line is drawn twice.
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisMapMesh = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  // corner c of a cell at (c & 1, c >> 1 & 1, c >> 2 & 1) = (x, y, z); edges 0-3 along x, 4-7 along y, 8-11 along z
  const EDGE = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  const AXIS = EDGE.map((_, e) => (e / 4) | 0);
  // faces with their corners in cyclic order; 0, 2, 4 are the low faces (x = 0, y = 0, z = 0), 1, 3, 5 the high ones;
  // face f lies on a plane of axis f >> 1 (0: x = const, 1: y, 2: z)
  const FACE = [[0, 2, 6, 4], [1, 3, 7, 5], [0, 1, 5, 4], [2, 3, 7, 6], [0, 1, 3, 2], [4, 5, 7, 6]];
  const edgeOf = (a, b) => EDGE.findIndex(([p, q]) => (p === a && q === b) || (p === b && q === a));
  // the faces each edge lies on (a bit per face): two edges with a common bit lie in one face plane
  const EFACE = EDGE.map(([a, b]) => FACE.reduce((m, f, fi) => (f.includes(a) && f.includes(b) ? m | (1 << fi) : m), 0));
  // TABLE[cfg] = {seg: [e, e, face, ...] segments on the cell's low faces (drawn by this cell), hi: [[face, e, e], ...]
  // segments on its high faces (drawn only where no neighbouring cell will), poly: its polygons, tri: their triangles,
  // cyc: the polygons of 4 or more vertices as edge cycles in order ('triangles' cuts them by their diagonals), amb: a bit
  // per saddle face (four crossings)}. A saddle face's crossings are paired by the face's bilinear value at its saddle
  // point (the asymptotic decider): with the corners a b c d in cyclic order and values less the level, the saddle value
  // is (a c - b d) / (a + c - b - d), so the inside corners are joined across the face when the product of the inside
  // pair is at least the outside pair's, and cut off one by one otherwise. TABLE[cfg] is the cut-off pairing on every
  // saddle face; tableOf(cfg, join) the cell with the saddle faces of bit mask join joined (made once each). Each face's
  // choice reads the face's corners alone, so the two cells sharing it agree (sign-only pairing put the diagonals on the
  // wrong sheet where the saddle was inside)
  function build(cfg, join) {
    const inside = c => (cfg >> c) & 1;
    const pairs = [];                                   // [e1, e2, face]
    let amb = 0;
    FACE.forEach((f, fi) => {
      const ed = [0, 1, 2, 3].map(k => edgeOf(f[k], f[(k + 1) % 4]));
      const cr = [0, 1, 2, 3].filter(k => inside(f[k]) !== inside(f[(k + 1) % 4]));
      if (cr.length === 2) pairs.push([ed[cr[0]], ed[cr[1]], fi]);
      else if (cr.length === 4) {                       // a saddle: corners f0, f2 cut off one by one, or f1, f3
        amb |= 1 << fi;
        if (!!inside(f[0]) !== !!((join >> fi) & 1)) { pairs.push([ed[3], ed[0], fi]); pairs.push([ed[1], ed[2], fi]); }
        else { pairs.push([ed[0], ed[1], fi]); pairs.push([ed[2], ed[3], fi]); }
      }
    });
    const adj = new Map();
    for (const [a, b] of pairs) { (adj.get(a) || adj.set(a, []).get(a)).push(b); (adj.get(b) || adj.set(b, []).get(b)).push(a); }
    const seg = [], hi = [], used = new Set();
    for (const [a, b, fi] of pairs) { if (fi % 2 === 0) seg.push(a, b, fi); else hi.push([fi, a, b]); }
    let tri = 0, poly = 0;
    const cyc = [];
    for (const s of adj.keys()) {                       // the polygons: walk each cycle once
      if (used.has(s)) continue;
      const c = [s]; used.add(s);
      let prev = -1, cur = s;
      for (;;) {
        const nx = adj.get(cur).find(v => v !== prev && !used.has(v));
        if (nx === undefined) break;
        c.push(nx); used.add(nx); prev = cur; cur = nx;
      }
      poly++; tri += Math.max(0, c.length - 2);
      if (c.length > 3) cyc.push(c);
    }
    return {seg, hi, poly, tri, cyc, amb};
  }
  const TABLE = Array.from({length: 256}, (_, cfg) => build(cfg, 0));
  const JOINED = new Array(256 * 64);
  const tableOf = (cfg, join) => (join ? JOINED[(cfg << 6) | join] || (JOINED[(cfg << 6) | join] = build(cfg, join)) : TABLE[cfg]);
  // the saddle faces of cell cfg whose inside corners are joined (bit mask of TABLE[cfg].amb): v - the corners' values
  // less the level, in corner order
  function joinOf(cfg, v) {
    let join = 0;
    for (let fi = 0, m = TABLE[cfg].amb; m; fi++, m >>= 1) {
      if (!(m & 1)) continue;
      const f = FACE[fi], p = v[f[0]] * v[f[2]], q = v[f[1]] * v[f[3]];
      if ((cfg >> f[0]) & 1 ? p >= q : q >= p) join |= 1 << fi;
    }
    return join;
  }

  // the mesh's styles (the page's setting): 'auto' (the default), 'triangles', 'grid'. style(): read once from the
  // browser's mesh settings (localStorage celeris-mr-mesh, key s) unless set; setStyle: the model page's control (which
  // keeps it there)
  const STYLES = ['auto', 'triangles', 'grid'], DEFAULT_STYLE = 'auto';
  const styleOf = v => (v === 'grid' || v === 'triangles' ? v : DEFAULT_STYLE);
  let pageStyle = null;
  function storedStyle() {
    try {
      const ls = typeof window !== 'undefined' && window.localStorage;
      return styleOf(ls ? (JSON.parse(ls.getItem('celeris-mr-mesh') || '{}') || {}).s : null);
    } catch (e) { return DEFAULT_STYLE; }
  }
  const style = () => pageStyle || (pageStyle = storedStyle());
  const setStyle = v => (pageStyle = styleOf(v));
  // Automatic: a pure function of the drawn region's cells, known before extraction - triangles up to AUTO.cells cells
  // of the extraction grid in the region (the map radius' sphere and its pad at the Fine step, or the whole grid), the
  // grid contours above. A level drag never changes the cells, so never the style; a radius or Fine change switches
  // exactly where the cells cross the limit. Limit: triangle extraction within one 60 Hz frame - Chromium, a test map at
  // 1.0 A/px: 20 A radius (42 k cells) 11.2 ms, 25 A (78 k) 17.1 ms; 70 k cells is a radius of 24 A, Fine 11 A
  const AUTO = {cells: 70000};
  // the style a drawer uses: the page's setting, Automatic resolved by the region's cells
  const autoStyle = (setting, cells) => {
    const s = styleOf(setting);
    return s !== 'auto' ? s : cells <= AUTO.cells ? 'triangles' : 'grid';
  };
  // the cells of a grid of step (voxels of the file) within a sphere of radius (voxels of the file; 0: none - cells given)
  const sphereCells = (radius, step = 1) => (4 / 3) * Math.PI * (radius / (step > 0 ? step : 1)) ** 3;

  let cache = null;                                     // edge -> vertex index: two z-slices, kept between calls
  const now = () => (typeof performance !== 'undefined' ? performance : Date).now();
  function extract(data, size, start, level, opts = {}) {
    const t0 = now();
    const [NZ, NY, NX] = size, [z0, y0, x0] = start || [0, 0, 0], h = opts.step > 0 ? +opts.step : 1;
    const N = NZ * NY * NX, sy = NX, sz = NX * NY, maxSeg = opts.maxSegments > 0 ? opts.maxSegments : Infinity;
    const TRI = opts.style !== 'grid', K = !TRI && opts.planes > 1 ? Math.round(opts.planes) : 1;
    const style = TRI ? 'triangles' : 'grid';
    if (!(NZ > 1 && NY > 1 && NX > 1) || data.length < N) return {seg: new Float32Array(0), n: 0, style, polygons: 0, triangles: 0, cells: 0, dropped: 0, ms: 0};
    if (!cache || cache.length < 6 * sz) cache = new Int32Array(6 * sz);
    cache.fill(-1, 0, 6 * sz);
    const inn = new Uint8Array(N);                      // (a byte per voxel, as the shown data itself)
    for (let i = 0; i < N; i++) inn[i] = data[i] >= level ? 1 : 0;
    let vx = new Float32Array(1 << 16), nv = 0;
    let seg = new Float32Array(1 << 17), ns = 0, npoly = 0, ntri = 0, ncell = 0;
    // the clip sphere (voxels of the file): lines cut on it (radius + pad: the zone's sphere radius, the pad a band past
    // it the line pass cuts per pixel - a view starting to move finds lines there before the next extraction); per
    // segment its vertex ids (-1: an end cut on the sphere) and a union-find over the vertices find the pieces the
    // zone's sphere cuts off, each measured by its line inside the zone's sphere
    const CL = opts.clip && opts.clip.radius > 0 && opts.clip.centre ? opts.clip : null;
    const cx = CL ? +CL.centre[0] : 0, cy = CL ? +CL.centre[1] : 0, cz = CL ? +CL.centre[2] : 0;
    const ri = CL ? +CL.radius : 0, ri2 = ri * ri, cr = CL ? ri + Math.max(0, +CL.pad || 0) : 0, cr2 = cr * cr;
    const dust = CL && CL.dust > 0 ? +CL.dust : 0;
    let sv = dust ? new Int32Array(1 << 16) : null, par = dust ? new Int32Array(1 << 15) : null, segIn = dust ? new Float32Array(1 << 16) : null;
    // the part of segment p -> p + u inside the sphere about the clip centre of squared radius r2: [t0, t1] of 0..1, or null
    const inside = (px, py, pz, ux, uy, uz, r2) => {
      const A = ux * ux + uy * uy + uz * uz, B = ux * (px - cx) + uy * (py - cy) + uz * (pz - cz);
      const Cq = (px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 - r2;
      if (!(A > 0)) return Cq <= 0 ? [0, 1] : null;
      const D = B * B - A * Cq;
      if (D <= 0) return null;
      const q = Math.sqrt(D), t0 = Math.max(0, (-B - q) / A), t1 = Math.min(1, (-B + q) / A);
      return t1 > t0 ? [t0, t1] : null;
    };
    // a sphere about the centre (voxels of the file): cells wholly outside are skipped (the clip sphere's when none given)
    const C = opts.radius > 0 && opts.centre ? opts.centre : CL ? [cx, cy, cz] : null;
    const R = opts.radius > 0 && opts.centre ? opts.radius + 0.9 : CL ? cr + 0.9 * h : 0, R2 = R * R;
    const vert = (x, y, z, e) => {                     // the vertex on edge e of cell (x, y, z), made once
      const [a, b] = EDGE[e], ax = AXIS[e];
      const xa = x + (a & 1), ya = y + ((a >> 1) & 1), za = z + ((a >> 2) & 1);
      const ia = za * sz + ya * sy + xa, key = 3 * ((za & 1) * sz + ya * sy + xa) + ax;   // (slice za's half of the cache)
      let v = cache[key];
      if (v >= 0) return v;
      const ib = z + ((b >> 2) & 1) === za ? (y + ((b >> 1) & 1) === ya ? ia + 1 : ia + sy) : ia + sz;
      const fa = data[ia], fb = data[ib], d = fb - fa;
      const t = d !== 0 ? Math.min(1, Math.max(0, (level - fa) / d)) : 0.5;
      if (t === 0 || t === 1) {                         // on a grid point (a value exactly at the level): one vertex there
        const g = t === 0 ? ia : ib, w = (onGrid || (onGrid = new Map())).get(g);
        if (w !== undefined) { cache[key] = w; return w; }
        onGrid.set(g, nv); gridV.add(nv);
      }
      if (3 * nv + 3 > vx.length) { const g = new Float32Array(vx.length * 2); g.set(vx); vx = g; }
      vx[3 * nv] = x0 + h * (xa + (ax === 0 ? t : 0)); vx[3 * nv + 1] = y0 + h * (ya + (ax === 1 ? t : 0)); vx[3 * nv + 2] = z0 + h * (za + (ax === 2 ? t : 0));
      if (par) { if (nv >= par.length) { const g = new Int32Array(par.length * 2); g.set(par); par = g; } par[nv] = nv; }
      cache[key] = nv;
      return nv++;
    };
    let onGrid = null, gridSeg = null;                 // grid point -> its vertex; the segments drawn from such vertices
    const gridV = new Set();
    const find = v => { while (par[v] !== v) { par[v] = par[par[v]]; v = par[v]; } return v; };
    let over = false;
    // the segment between two vertices (ids), clipped, kept; diag: a polygon's diagonal ('triangles') - it joins no
    // pieces for the dust measure (the pieces are the grid contours', so both styles leave out the same ones) and goes
    // with the pieces at its ends; a diagonal cut by the sphere at both ends is a piece of its own, measured by its line
    // inside. Zero length (two edges' vertices on one grid point) or drawn already from such a vertex: not drawn again; a
    // diagonal from such a vertex waits (late) until every face segment is out, so it never takes a face segment's place
    // (the face segment joins its piece and counts its line; a diagonal does neither)
    const late = [];
    const putV = (va, vb, diag = false, now = false) => {
      if (va === vb) return;
      if (onGrid && (gridV.has(va) || gridV.has(vb))) {
        if (diag && !now) { late.push(va, vb); return; }
        const key = va < vb ? va * 67108864 + vb : vb * 67108864 + va;
        if ((gridSeg || (gridSeg = new Set())).has(key)) return;
        gridSeg.add(key);
      }
      let ax = vx[3 * va], ay = vx[3 * va + 1], az = vx[3 * va + 2], bx = vx[3 * vb], by = vx[3 * vb + 1], bz = vx[3 * vb + 2];
      let inLen = 0, out = false;
      if (CL) {
        const da = (ax - cx) ** 2 + (ay - cy) ** 2 + (az - cz) ** 2, db = (bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2;
        if (da > cr2 || db > cr2) {                     // an end outside: the part inside (none, or cut at one or both ends)
          const ux = bx - ax, uy = by - ay, uz = bz - az, T = inside(ax, ay, az, ux, uy, uz, cr2);
          if (!T) return;
          if (da > cr2) va = -1;
          if (db > cr2) vb = -1;
          const t0 = da > cr2 ? T[0] : 0, t1 = db > cr2 ? T[1] : 1;
          const nax = ax + t0 * ux, nay = ay + t0 * uy, naz = az + t0 * uz;
          bx = ax + t1 * ux; by = ay + t1 * uy; bz = az + t1 * uz; ax = nax; ay = nay; az = naz;
        }
        if (dust) {                                     // its line inside the zone's sphere; any part outside it: cut
          const ux = bx - ax, uy = by - ay, uz = bz - az, T = inside(ax, ay, az, ux, uy, uz, ri2);
          inLen = T ? (T[1] - T[0]) * Math.hypot(ux, uy, uz) : 0;
          out = va < 0 || vb < 0 || (ax - cx) ** 2 + (ay - cy) ** 2 + (az - cz) ** 2 > ri2 || (bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2 > ri2;
        }
      }
      if (ns >= maxSeg) { over = true; return; }
      if (6 * ns + 6 > seg.length) { const g = new Float32Array(seg.length * 2); g.set(seg); seg = g; }
      seg[6 * ns] = ax; seg[6 * ns + 1] = ay; seg[6 * ns + 2] = az; seg[6 * ns + 3] = bx; seg[6 * ns + 4] = by; seg[6 * ns + 5] = bz;
      if (sv) {
        if (2 * ns + 2 > sv.length) { const g = new Int32Array(sv.length * 2); g.set(sv); sv = g; }
        if (2 * ns + 2 > segIn.length) { const g = new Float32Array(segIn.length * 2); g.set(segIn); segIn = g; }
        sv[2 * ns] = va; sv[2 * ns + 1] = vb; segIn[2 * ns] = inLen; segIn[2 * ns + 1] = (out ? 1 : 0) | (diag ? 2 : 0);
        if (!diag && va >= 0 && vb >= 0) { const ra = find(va), rb = find(vb); if (ra !== rb) par[ra] = rb; }
      }
      ns++;
    };
    const put = (x, y, z, ea, eb) => putV(vert(x, y, z, ea), vert(x, y, z, eb));
    // 'triangles': a polygon's diagonals - the ear whose new diagonal is the shortest cut off first, until a triangle
    // is left (k - 3 diagonals, as a fan, but no fan of slivers from one corner); a diagonal in a face plane only when
    // no other is left, and drawn only once (the cell beyond that face could make the same one)
    const OFF = [0, 1, sy, sy + 1, sz, sz + 1, sz + sy, sz + sy + 1], cv = new Float64Array(8);
    const pid = new Int32Array(16), pe = new Int32Array(16), faceDiag = TRI ? new Set() : null;
    const diagonals = (x, y, z, c) => {
      let k = c.length;
      for (let i = 0; i < k; i++) { pe[i] = c[i]; pid[i] = vert(x, y, z, c[i]); }
      while (k > 3) {
        let best = 0, bd = Infinity, bf = true;
        for (let i = 0; i < k; i++) {
          const p = (i + k - 1) % k, q = (i + 1) % k, a = 3 * pid[p], b = 3 * pid[q];
          const d = (vx[a] - vx[b]) ** 2 + (vx[a + 1] - vx[b + 1]) ** 2 + (vx[a + 2] - vx[b + 2]) ** 2;
          const f = (EFACE[pe[p]] & EFACE[pe[q]]) !== 0;
          if ((bf && !f) || (f === bf && d < bd)) { best = i; bd = d; bf = f; }
        }
        const va = pid[(best + k - 1) % k], vb = pid[(best + 1) % k];
        let draw = true;
        if (bf) { const key = va < vb ? va * 67108864 + vb : vb * 67108864 + va; if (faceDiag.has(key)) draw = false; else faceDiag.add(key); }
        if (draw) putV(va, vb, true);
        for (let i = best; i < k - 1; i++) { pid[i] = pid[i + 1]; pe[i] = pe[i + 1]; }
        k--;
      }
    };
    for (let z = 0; z < NZ - 1 && !over; z++) {
      if (z > 0) cache.fill(-1, 3 * ((z + 1) & 1) * sz, 3 * (((z + 1) & 1) + 1) * sz);   // slice z + 1 takes slice z - 1's half
      const dz = C ? z0 + h * (z + 0.5) - C[2] : 0, zOn = z % K === 0, zHi = z === NZ - 2 && (z + 1) % K === 0;
      for (let y = 0; y < NY - 1; y++) {
        const dy = C ? y0 + h * (y + 0.5) - C[1] : 0, yOn = y % K === 0, yHi = y === NY - 2 && (y + 1) % K === 0;
        if (R && dz * dz + dy * dy > R2) continue;
        let i = z * sz + y * sy;
        for (let x = 0; x < NX - 1; x++, i++) {
          const cfg = inn[i] | (inn[i + 1] << 1) | (inn[i + sy] << 2) | (inn[i + sy + 1] << 3) |
                      (inn[i + sz] << 4) | (inn[i + sz + 1] << 5) | (inn[i + sz + sy] << 6) | (inn[i + sz + sy + 1] << 7);
          if (cfg === 0 || cfg === 255) continue;
          if (R) { const dx = x0 + h * (x + 0.5) - C[0]; if (dx * dx + dy * dy + dz * dz > R2) continue; }
          let T = TABLE[cfg];
          if (T.amb) {                                   // saddle faces: the asymptotic decider (joinOf)
            for (let c = 0; c < 8; c++) cv[c] = data[i + OFF[c]] - level;
            const j = joinOf(cfg, cv);
            if (j) T = tableOf(cfg, j);
          }
          ncell++; npoly += T.poly; ntri += T.tri;
          const s = T.seg;
          if (K === 1) { for (let k = 0; k < s.length; k += 3) put(x, y, z, s[k], s[k + 1]); }
          else {
            const xOn = x % K === 0;
            for (let k = 0; k < s.length; k += 3) { const f = s[k + 2]; if (f === 0 ? xOn : f === 2 ? yOn : zOn) put(x, y, z, s[k], s[k + 1]); }
          }
          for (const [fi, ea, eb] of T.hi) {             // a high face no cell beyond will draw: the sub-box's last layer
            if ((fi === 1 && x === NX - 2 && (x + 1) % K === 0) || (fi === 3 && yHi) || (fi === 5 && zHi)) put(x, y, z, ea, eb);
          }
          if (TRI) for (const c of T.cyc) diagonals(x, y, z, c);
        }
      }
    }
    for (let k = 0; k < late.length && !over; k += 2) putV(late[k], late[k + 1], true, true);
    let dropped = 0;
    if (dust && !over && ns) {                          // the pieces the zone's sphere cuts off: little line inside it
      const len = new Float64Array(nv + 1), cut = new Uint8Array(nv + 1), root = new Int32Array(ns);
      for (let k = 0; k < ns; k++) {
        const va = sv[2 * k], vb = sv[2 * k + 1], fl = segIn[2 * k + 1];
        if (fl & 2) { root[k] = -2; continue; }          // (a diagonal: with the pieces at its ends, below)
        if (va < 0 && vb < 0) { root[k] = -1; continue; }   // (a chord cut at both ends: a piece of its own)
        const r = find(va >= 0 ? va : vb);
        root[k] = r; len[r] += segIn[2 * k]; if (fl & 1) cut[r] = 1;
      }
      const gone = v => { const r = find(v); return cut[r] && len[r] < dust; };
      let m = 0;
      for (let k = 0; k < ns; k++) {
        const r = root[k], va = sv[2 * k], vb = sv[2 * k + 1];
        const drop = r === -2 ? (va < 0 && vb < 0 ? segIn[2 * k] < dust : (va >= 0 && gone(va)) || (vb >= 0 && gone(vb)))
          : r < 0 ? segIn[2 * k] < dust : cut[r] && len[r] < dust;
        if (drop) { dropped++; continue; }
        if (m !== k) seg.copyWithin(6 * m, 6 * k, 6 * k + 6);
        m++;
      }
      ns = m;
    }
    const t1 = now();
    if (over) return {seg: new Float32Array(0), n: 0, over: true, style, polygons: npoly, triangles: ntri, vertices: nv, cells: ncell, dropped: 0, ms: t1 - t0, cacheBytes: cache.byteLength};
    return {seg: seg.subarray(0, 6 * ns), n: ns, style, polygons: npoly, triangles: ntri, vertices: nv, cells: ncell, dropped, ms: t1 - t0, cacheBytes: cache.byteLength};
  }
  // half-voxel resampling, separable: along x, then y, then z; a new point between i and i + 1 is
  // (-f[i-1] + 9 f[i] + 9 f[i+1] - f[i+2]) / 16 (Catmull-Rom at the midpoint; ends repeated)
  function refine2(data, size) {
    let cur = data, [NZ, NY, NX] = size;
    const pass = (src, nz, ny, nx, axis) => {
      const n = [nz, ny, nx][axis], m = 2 * n - 1;
      const oz = axis === 0 ? m : nz, oy = axis === 1 ? m : ny, ox = axis === 2 ? m : nx;
      const out = new Float32Array(oz * oy * ox);
      const sIn = axis === 2 ? 1 : axis === 1 ? nx : nx * ny, sOut = axis === 2 ? 1 : axis === 1 ? ox : ox * oy;
      // every line along the axis: its start in the input and the output
      const lines = axis === 2 ? nz * ny : axis === 1 ? nz * nx : ny * nx;
      for (let L = 0; L < lines; L++) {
        let a, b;
        if (axis === 2) { const z = (L / ny) | 0, y = L % ny; a = (z * ny + y) * nx; b = (z * oy + y) * ox; }
        else if (axis === 1) { const z = (L / nx) | 0, x = L % nx; a = z * ny * nx + x; b = z * oy * ox + x; }
        else { a = L; b = L; }
        for (let i = 0; i < n; i++) {
          const f1 = src[a + i * sIn];
          out[b + 2 * i * sOut] = f1;
          if (i < n - 1) {
            const f0 = src[a + Math.max(0, i - 1) * sIn], f2 = src[a + (i + 1) * sIn], f3 = src[a + Math.min(n - 1, i + 2) * sIn];
            out[b + (2 * i + 1) * sOut] = (-f0 + 9 * f1 + 9 * f2 - f3) / 16;
          }
        }
      }
      return {out, nz: oz, ny: oy, nx: ox};
    };
    let r = pass(cur, NZ, NY, NX, 2); r = pass(r.out, r.nz, r.ny, r.nx, 1); r = pass(r.out, r.nz, r.ny, r.nx, 0);
    return {data: r.out, size: [r.nz, r.ny, r.nx]};
  }
  return {extract, refine2, TABLE, tableOf, joinOf, FACE, EDGE, STYLES, DEFAULT_STYLE, styleOf, style, setStyle, storedStyle, AUTO, autoStyle, sphereCells};
});
