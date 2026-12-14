// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Traced membranes' arithmetic for the Pick / ManualPick pages (web/membraneview.js), with no DOM so node runs it too
// (tests/test_memgeom.py). d = /api/project/membranes's answer (membranepick.payload): curves [{i, xy [[x, y] A],
// n [outward normal deg], s [saliency / threshold], peak, saliency, length_a, decided, grouped}], lobes [[curve, stronger]],
// floor, floor_length_a, wa [y, x], bilayer_a, diameter_a, min_dist_frac.
//   select(d, threshold, minLen)          the curves kept (indices, ascending): peak >= threshold, length >= minLen,
//                                         strongest first (grouped before plain curves), a side lobe of a kept stronger curve left out (membranes2d.select)
//   index(d, kept)                        the kept curves' points as one list (for nearest), cached by the caller
//   nearest(ix, xy, wa)                   {dist (A, + outside; NaN beyond MAX_DIST_A), normal (deg), curve, foot [x, y],
//                                         decided}: membranes2d.MembraneMap.near on the points themselves
//   along(d, kept, offset, step, undecided)  candidates [{xy, normal, curve, decided, foot}] as membranes2d.along_points
//   rangeOf(mode, bilayer, diameter, lo, hi)  [nearest, farthest] of outside / inside (membranes2d.distance_range)
//   ok(mode, dist, bilayer, diameter, lo, hi) the mode's rule for one pick (membranes2d.pick_columns' membrane_ok)
//   chains(pts, gap)                      a curve's points (pixel order) as polylines [[index...]] for drawing
//   side(dist)                            'outside' / 'inside' / 'on' (|dist| < 1 A) / '' (no membrane)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisMemGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const MAX_DIST_A = 2000;
  const DECIDED = ['circle', 'concave'];

  function select(d, threshold, minLen) {
    const cs = d.curves || [], th = +threshold, ml = +minLen;          // (the file holds nothing below its floor)
    const stronger = {};
    (d.lobes || []).forEach(([a, b]) => { (stronger[a] = stronger[a] || []).push(b); });
    const order = cs.map((c, i) => i).sort((a, b) => ((cs[b].grouped ? 1 : 0) - (cs[a].grouped ? 1 : 0)) || (cs[b].saliency - cs[a].saliency) || (a - b));
    const kept = new Set();
    order.forEach(i => {
      const c = cs[i];
      if (c.peak >= th - 1e-6 && c.length_a >= ml - 1e-6 && !(stronger[i] || []).some(j => kept.has(j))) kept.add(i);
    });
    return [...kept].sort((a, b) => a - b);
  }

  // the kept curves' points in one flat list, with a coarse grid so nearest() looks at a few cells
  function index(d, kept, cell = 200) {
    const xs = [], ys = [], ns = [], cu = [], de = [];
    kept.forEach(i => {
      const c = d.curves[i];
      c.xy.forEach((q, k) => { xs.push(q[0]); ys.push(q[1]); ns.push(c.n[k]); cu.push(i); de.push(!!c.decided); });
    });
    const grid = new Map(), key = (gx, gy) => gx * 100003 + gy;
    xs.forEach((x, k) => { const g = key(Math.floor(x / cell), Math.floor(ys[k] / cell)); if (!grid.has(g)) grid.set(g, []); grid.get(g).push(k); });
    return {xs, ys, ns, cu, de, grid, cell, key, n: xs.length};
  }

  function nearest(ix, xy, wa) {
    const none = {dist: NaN, normal: NaN, curve: -1, foot: null, decided: false};
    if (!ix || !ix.n) return none;
    const [x, y] = xy, gx = Math.floor(x / ix.cell), gy = Math.floor(y / ix.cell);
    let best = -1, bd = Infinity;
    const scan = r => {                                     // rings of cells until the best found cannot be beaten
      for (let a = gx - r; a <= gx + r; a++) for (let b = gy - r; b <= gy + r; b++) {
        if (Math.max(Math.abs(a - gx), Math.abs(b - gy)) !== r) continue;
        const L = ix.grid.get(ix.key(a, b)); if (!L) continue;
        for (const k of L) { const dd = (ix.xs[k] - x) ** 2 + (ix.ys[k] - y) ** 2; if (dd < bd) { bd = dd; best = k; } }
      }
    };
    const R = Math.ceil(MAX_DIST_A / ix.cell) + 1;
    for (let r = 0; r <= R; r++) { scan(r); if (best >= 0 && Math.sqrt(bd) <= r * ix.cell) break; }
    if (best < 0 || Math.sqrt(bd) > MAX_DIST_A) return none;
    const dx = x - ix.xs[best], dy = y - ix.ys[best], t = ix.ns[best] * Math.PI / 180;
    const alongN = dx * Math.cos(t) + dy * Math.sin(t), tang = Math.abs(-dx * Math.sin(t) + dy * Math.cos(t));
    const w = Math.max(...(wa || [0, 0]).map(Number));
    const e = Math.hypot(dx, dy), end = tang > 1.5 * w;
    return {dist: end ? (alongN >= 0 ? e : -e) : alongN, normal: ix.ns[best], curve: ix.cu[best],
            foot: [ix.xs[best], ix.ys[best]], decided: ix.de[best]};
  }

  // greedy: best saliency first (ties by index), none closer than dist to a kept one (picking.dedup)
  function dedup(pts, score, dist) {
    const keep = pts.map(() => true);
    if (pts.length < 2 || !(dist > 0)) return keep;
    const order = pts.map((p, i) => i).sort((a, b) => (score[b] - score[a]) || (a - b));
    const d2 = dist * dist;
    order.forEach(i => {
      if (!keep[i]) return;
      for (let j = 0; j < pts.length; j++) if (j !== i && keep[j] && (pts[j][0] - pts[i][0]) ** 2 + (pts[j][1] - pts[i][1]) ** 2 <= d2) keep[j] = false;
    });
    return keep;
  }

  function along(d, kept, offset, step, undecided = 'drop') {
    const out = [];
    offset = +offset || 0;
    kept.forEach(ci => {
      const c = d.curves[ci], dec = !!c.decided;
      if (!dec && offset !== 0 && undecided === 'drop') return;
      const keep = dedup(c.xy, c.s, step);
      const sides = !dec && offset !== 0 && undecided === 'both' ? [1, -1] : [1];
      sides.forEach(sg => c.xy.forEach((q, k) => {
        if (!keep[k]) return;
        const t = c.n[k] * Math.PI / 180;
        out.push({xy: [q[0] + sg * offset * Math.cos(t), q[1] + sg * offset * Math.sin(t)],
                  normal: ((c.n[k] + (sg > 0 ? 0 : 180)) % 360 + 360) % 360, curve: ci, decided: dec, foot: q});
      }));
    });
    return out;
  }

  function rangeOf(mode, bilayer, diameter, lo, hi) {
    const a = lo > 0 ? +lo : 0.5 * bilayer + 0.5 * diameter, b = hi > 0 ? +hi : 0.5 * bilayer + diameter;
    return [a, Math.max(a, b)];
  }

  function ok(mode, dist, bilayer, diameter, lo, hi) {
    if (mode === 'avoid') return !(Math.abs(dist) < 0.5 * bilayer + 0.25 * diameter);     // NaN: kept
    if (mode === 'outside' || mode === 'inside') {
      const [a, b] = rangeOf(mode, bilayer, diameter, lo, hi), s = mode === 'outside' ? dist : -dist;
      return s >= a && s <= b;
    }
    return true;
  }

  // a curve's points as polylines: walk from an end to the nearest unvisited point within gap, again from what is left
  function chains(pts, gap) {
    const n = pts.length, used = new Uint8Array(n), out = [], g2 = gap * gap;
    const near = i => { let b = -1, bd = Infinity; for (let j = 0; j < n; j++) if (!used[j]) { const dd = (pts[j][0] - pts[i][0]) ** 2 + (pts[j][1] - pts[i][1]) ** 2; if (dd < bd) { bd = dd; b = j; } } return bd <= g2 ? b : -1; };
    const nb = i => { let c = 0; for (let j = 0; j < n; j++) if (j !== i && (pts[j][0] - pts[i][0]) ** 2 + (pts[j][1] - pts[i][1]) ** 2 <= g2) c++; return c; };
    while (true) {
      let s = -1, sc = Infinity;
      for (let i = 0; i < n; i++) if (!used[i]) { const c = nb(i); if (c < sc) { sc = c; s = i; } if (c <= 1) break; }
      if (s < 0) break;
      const line = [s]; used[s] = 1;
      for (let k = near(s); k >= 0; k = near(line[line.length - 1])) { used[k] = 1; line.push(k); }
      if (line.length > 2) {                       // a closed vesicle: join the ends when they meet
        const a = pts[line[0]], b = pts[line[line.length - 1]];
        if ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= g2) line.push(line[0]);
      }
      out.push(line);
    }
    return out;
  }

  const side = dist => !Number.isFinite(dist) ? '' : Math.abs(dist) < 1 ? 'on' : dist > 0 ? 'outside' : 'inside';

  return {select, index, nearest, dedup, along, rangeOf, ok, chains, side, MAX_DIST_A, DECIDED};
});
