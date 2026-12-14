// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The oblique slicer's arithmetic (the Tomogram view's Oblique mode in tomoview.js), with no DOM, so node runs it too
// (tests/test_tomoslice.py checks it against tomoview.oblique_frame / oblique_rect). Positions are in view voxels (x, y,
// z; voxel i at i); the box is that of the voxel centres, 0 to n - 1 on each axis (an XY plane through it samples the
// voxels themselves, as the orthogonal views do).
//   frame(rot, tilt, psi)       the plane's frame M = Rz(rot) Ry(tilt) Rz(psi) (degrees) as its columns {u, v, n}: u along
//                               the picture's rows (left to right), v down its columns, n the normal (u x v). (0, 0, 0)
//                               is the XY slice (u = x, v = y); tilt is the normal's angle from z, rot its direction
//                               in xy, psi turns the picture in its plane (RELION's ZYZ Euler angles of the particle
//                               whose z axis is n)
//   angles(M)                   {rot, tilt, psi} of a frame (inverse of frame; tilt 0 / 180: rot 0)
//   PRESETS                     the angles that give the orthogonal views' pictures: xy, xz (rows z, columns x), yz
//                               (rows y, columns z)
//   across(axis, M) / along(axis, M)   the frame whose normal is the axis (the plane across it) / whose plane holds the
//                               axis, pointing up in the picture; each keeps the picture as close to M's as it can
//   toPlane(X, c, M)            [a, b, d]: X in the plane's coordinates about the centre c (a along u, b along v, d along n)
//   fromPlane(a, b, c, M)       the point a u + b v + c
//   polygon(c, M, dims)         where the plane through c meets the box (dims = [nx, ny, nz]), as 3D points in order
//                               around the plane; [] when it misses the box
//   rect(c, M, dims, maxPx, step)   the picture the server samples (tomoview.oblique_rect): {a0, b0, step, w, h}, pixel
//                               (i, j) at a0 + i step, b0 + j step; step at least 1 (or the given step) and at most
//                               maxPx pixels on the long side; null when the plane misses the box
//   inset(dims, size)           a fixed oblique view of the box for the small 3D picture: {proj(X) -> [x, y], edges}
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisTomoSlice = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const rad = d => d * Math.PI / 180, deg = r => r * 180 / Math.PI;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const l = Math.hypot(a[0], a[1], a[2]); return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : null; };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b, s = 1) => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];

  function frame(rot, tilt, psi) {
    const ca = Math.cos(rad(rot)), sa = Math.sin(rad(rot)), cb = Math.cos(rad(tilt)), sb = Math.sin(rad(tilt));
    const cg = Math.cos(rad(psi)), sg = Math.sin(rad(psi));
    // Rz(a) Ry(b) Rz(g), rows of the matrix
    const R = [[ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
               [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
               [-sb * cg, sb * sg, cb]];
    return {u: [R[0][0], R[1][0], R[2][0]], v: [R[0][1], R[1][1], R[2][1]], n: [R[0][2], R[1][2], R[2][2]]};
  }

  function angles(M) {
    const {u, v, n} = M;                              // R = [u v n]: R[i][j] = column j's component i
    const tilt = deg(Math.acos(Math.max(-1, Math.min(1, n[2]))));
    if (Math.hypot(n[0], n[1]) < 1e-9) {              // tilt 0 or 180: only rot + psi (0) or psi - rot (180) is fixed
      const psi = n[2] > 0 ? deg(Math.atan2(u[1], u[0])) : deg(Math.atan2(v[0], -u[0]));
      return {rot: 0, tilt: n[2] > 0 ? 0 : 180, psi};
    }
    return {rot: deg(Math.atan2(n[1], n[0])), tilt, psi: deg(Math.atan2(v[2], -u[2]))};
  }

  const PRESETS = {xy: [0, 0, 0], xz: [-90, 90, 90], yz: [180, 90, 180]};

  // a unit vector at right angles to n, as close to `want` as it can be
  function perp(want, n) {
    let w = norm(add(want, n, -dot(want, n)));
    if (!w) {                                         // want is along n: the axis least along n
      const k = [0, 1, 2].sort((i, j) => Math.abs(n[i]) - Math.abs(n[j]))[0], e = [0, 0, 0];
      e[k] = 1; w = norm(add(e, n, -dot(e, n)));
    }
    return w;
  }

  function across(axis, M) {
    const n = norm(axis), u = perp(M.u, n);
    return {u, v: cross(n, u), n};
  }

  function along(axis, M) {
    const a = norm(axis), v = [-a[0], -a[1], -a[2]];  // the axis up in the picture (v points down)
    const n = perp(M.n, v);
    return {u: cross(v, n), v, n};
  }

  function toPlane(X, c, M) { const d = sub(X, c); return [dot(d, M.u), dot(d, M.v), dot(d, M.n)]; }
  function fromPlane(a, b, c, M) { return add(add(c, M.u, a), M.v, b); }

  function polygon(c, M, dims) {
    const lo = [0, 0, 0], hi = [dims[0] - 1, dims[1] - 1, dims[2] - 1];
    const corner = k => [k & 1 ? hi[0] : lo[0], k & 2 ? hi[1] : lo[1], k & 4 ? hi[2] : lo[2]];
    const pts = [];
    for (let k = 0; k < 8; k++) for (const bit of [1, 2, 4]) {
      if (k & bit) continue;                          // the 12 edges: corner k to corner k | bit
      const P = corner(k), Q = corner(k | bit), dp = dot(sub(P, c), M.n), dq = dot(sub(Q, c), M.n);
      if (dp === 0 && dq === 0) { pts.push(P, Q); continue; }
      if ((dp <= 0 && dq >= 0) || (dp >= 0 && dq <= 0)) { const t = dp / (dp - dq); pts.push(add(P, sub(Q, P), t)); }
    }
    if (pts.length < 3) return [];
    const ab = pts.map(X => toPlane(X, c, M)), ca = ab.reduce((s, p) => s + p[0], 0) / ab.length, cb = ab.reduce((s, p) => s + p[1], 0) / ab.length;
    const idx = ab.map((p, i) => [Math.atan2(p[1] - cb, p[0] - ca), i]).sort((x, y) => x[0] - y[0]);
    const out = [];
    for (const [, i] of idx) if (!out.length || Math.hypot(...sub(pts[i], out[out.length - 1])) > 1e-6) out.push(pts[i]);
    if (out.length > 1 && Math.hypot(...sub(out[0], out[out.length - 1])) <= 1e-6) out.pop();
    return out.length >= 3 ? out : [];
  }

  function rect(c, M, dims, maxPx = 1024, step = 0) {
    const poly = polygon(c, M, dims);
    if (!poly.length) return null;
    const ab = poly.map(X => toPlane(X, c, M));
    const a0 = Math.min(...ab.map(p => p[0])), a1 = Math.max(...ab.map(p => p[0]));
    const b0 = Math.min(...ab.map(p => p[1])), b1 = Math.max(...ab.map(p => p[1]));
    const s = Math.max(step || 1, Math.max(a1 - a0, b1 - b0) / Math.max(1, maxPx - 1));
    const r = x => Math.round(x * 1000) / 1000;       // (short query strings; the server samples what it is sent)
    return {a0: r(a0), b0: r(b0), step: r(s), w: Math.max(1, Math.floor((a1 - a0) / s) + 1), h: Math.max(1, Math.floor((b1 - b0) / s) + 1)};
  }

  function inset(dims, size) {
    const m = Math.max(dims[0], dims[1], dims[2]), sc = 0.62 * size / m, ctr = dims.map(x => (x - 1) / 2);
    const rz = rad(-30), rx = rad(-62), cz = Math.cos(rz), sz = Math.sin(rz), cx = Math.cos(rx), sx = Math.sin(rx);
    const proj = X => {
      const p = sub(X, ctr), x1 = cz * p[0] - sz * p[1], y1 = sz * p[0] + cz * p[1], y2 = cx * y1 - sx * p[2];
      return [size / 2 + sc * x1, size / 2 - sc * y2];
    };
    const lo = [0, 0, 0], hi = [dims[0] - 1, dims[1] - 1, dims[2] - 1], edges = [];
    const corner = k => [k & 1 ? hi[0] : lo[0], k & 2 ? hi[1] : lo[1], k & 4 ? hi[2] : lo[2]];
    for (let k = 0; k < 8; k++) for (const bit of [1, 2, 4]) if (!(k & bit)) edges.push([corner(k), corner(k | bit)]);
    return {proj, edges};
  }

  return {frame, angles, PRESETS, across, along, toPlane, fromPlane, polygon, rect, inset, dot, cross, norm};
});
