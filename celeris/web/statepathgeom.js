// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Landscape and pathway page's arithmetic (web/statepath.js; no DOM, node runs it: tests/test_statepathgeom.py): the
// landscape's grid (landscape.json: grid {lo, step, n}, G and labels nested as the grid, C order), the curve and the
// basins' stretches of a 1D landscape, the plane shown for a 2D / 3D one (3D: the lowest G over the third coordinate,
// and where it is), the value of any grid quantity at a point, and the latent point a landscape point is (a linear
// model's z by mode number: statepath.latent_volume).
(function (root) {
  'use strict';
  const M = {};
  const isn = v => typeof v === 'number' && Number.isFinite(v);

  // the coordinates of grid axis k
  M.axis = (grid, k) => Array.from({length: grid.n[k]}, (_, i) => grid.lo[k] + grid.step[k] * i);

  // G for drawing: values at or above cap (not resolved: statepath.G_CAP) and non-numbers as null
  M.capped = (arr, cap = 12) => arr.map(v => Array.isArray(v) ? M.capped(v, cap) : (isn(v) && v < cap ? v : null));

  // the stretches of a 1D label array with one basin (label >= 0): [{k, i0, i1}], i1 inclusive
  M.runs = labels => {
    const out = [];
    for (let i = 0; i < labels.length; i++) {
      const k = labels[i];
      if (!(k >= 0)) continue;
      const last = out[out.length - 1];
      if (last && last.k === k && last.i1 === i - 1) last.i1 = i; else out.push({k, i0: i, i1: i});
    }
    return out;
  };

  // the plane a 2D / 3D landscape is drawn on: {G: [n0][n1], labels: [n0][n1], arg: [n0][n1] | null} - for 3D the
  // lowest G over the third coordinate (null where every value is null), its label, and the index where it is
  M.plane = (G, labels, n) => {
    if (n.length === 2) return {G, labels, arg: null};
    const Gp = [], Lp = [], A = [];
    for (let i = 0; i < n[0]; i++) {
      const gr = [], lr = [], ar = [];
      for (let j = 0; j < n[1]; j++) {
        let best = null, bk = -1, bl = -1;
        for (let k = 0; k < n[2]; k++) {
          const v = G[i][j][k];
          if (isn(v) && (best === null || v < best)) { best = v; bk = k; bl = labels ? labels[i][j][k] : -1; }
        }
        gr.push(best); lr.push(bl); ar.push(bk);
      }
      Gp.push(gr); Lp.push(lr); A.push(ar);
    }
    return {G: Gp, labels: Lp, arg: A};
  };

  // the grid index nearest a point (clipped to the grid)
  M.index = (grid, p) => grid.n.map((n, k) => Math.max(0, Math.min(n - 1, Math.round(((p[k] ?? 0) - grid.lo[k]) / grid.step[k]))));

  // a nested grid quantity at the grid point nearest p
  M.at = (grid, arr, p) => M.index(grid, p).reduce((a, i) => (a == null ? a : a[i]), arr);

  // a 1D curve's value at x by linear interpolation between grid points (null next to a null)
  M.interp = (grid, ys, x) => {
    const t = (x - grid.lo[0]) / grid.step[0], i = Math.floor(t);
    if (i < 0 || i >= ys.length - 1) return (i === ys.length - 1 && t - i < 1e-9) ? ys[i] : null;
    const a = ys[i], b = ys[i + 1];
    return isn(a) && isn(b) ? a + (b - a) * (t - i) : null;
  };

  // inside the grid?
  M.inside = (grid, p) => grid.n.every((n, k) => p[k] >= grid.lo[k] - grid.step[k] / 2 && p[k] <= grid.lo[k] + grid.step[k] * (n - 0.5));

  // a point of the plane (x, y) as a full landscape point: a 3D landscape's third coordinate where G is lowest (plane.arg)
  M.full = (grid, plane, xy) => {
    if (grid.n.length < 3) return xy.slice(0, grid.n.length);
    const [i, j] = M.index({lo: grid.lo.slice(0, 2), step: grid.step.slice(0, 2), n: grid.n.slice(0, 2)}, xy);
    const k = plane.arg && plane.arg[i][j] >= 0 ? plane.arg[i][j] : Math.floor(grid.n[2] / 2);
    return [xy[0], xy[1], grid.lo[2] + grid.step[2] * k];
  };

  // each basin's lowest grid point: [{k (0-based label), point, G}]
  M.minima = (grid, G, labels) => {
    const best = new Map();
    const walk = (g, l, idx) => {
      if (Array.isArray(g)) { g.forEach((x, i) => walk(x, l[i], idx.concat(i))); return; }
      if (!(l >= 0) || !isn(g)) return;
      const b = best.get(l);
      if (!b || g < b.G) best.set(l, {k: l, G: g, point: idx.map((i, d) => grid.lo[d] + grid.step[d] * i)});
    };
    walk(G, labels, []);
    return [...best.values()].sort((a, b) => a.k - b.k);
  };

  // the latent model's coordinates of a landscape point (a linear model: z by mode number, the other modes 0, as
  // statepath.latent_volume); modes past nModes (the browser holds 7) cannot be shown: null
  M.latentZ = (axes, p, nModes) => {
    const z = new Array(nModes).fill(0);
    for (let i = 0; i < axes.length; i++) {
      const m = axes[i].mode;
      if (!(m >= 1) || m > nModes) return null;
      z[m - 1] = p[i] ?? 0;
    }
    return z;
  };

  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisStateGeom = M;
})(typeof self !== 'undefined' ? self : this);
