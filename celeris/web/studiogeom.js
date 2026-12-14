// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's geometry (web/studioannot.js draws and measures with it): no DOM and no GL, so node runs it too
// (tests/test_studiogeom.py). Points are [x, y, z] arrays (Å, the models' coordinates).
//   centroid(P)                       the mean of the points
//   eigen3(m)                         a symmetric 3 x 3 matrix (row-major, 9 numbers) -> {values (largest first), vectors
//                                     (unit, one per value)}: cyclic Jacobi rotations
//   principalAxis(P)                  the line of least squares through the points (ChimeraX define axis): {centre, dir
//                                     (unit), lo, hi (the points' extent along dir from the centre), spread [3 eigenvalues
//                                     of the covariance, Å²]}; dir's sign: toward the points' second half (their order -
//                                     N to C along a chain), unless the caller turns it
//   bestPlane(P)                      the plane of least squares: {centre, normal (unit; its sign: along the first two
//                                     points' cross product about the centre, else +z), radius (the points' largest
//                                     distance from the centre within the plane), rms (their distance from the plane)}
//   angle(a, b, c) / dihedral(a, b, c, d)   degrees (the angle at b; the dihedral about b - c, -180 .. 180, IUPAC sign)
//   lineAngle(u, w)                   the angle between two directions, 0 .. 180
//   linePlaneAngle(u, n)              the angle between a line and a plane (normal n), 0 .. 90
//   closestApproach(p, u, q, w)       two lines (a point and a direction each) -> {distance, pa, pb (the closest points),
//                                     parallel}
//   segmentClosest(a0, a1, b0, b1)    two segments' closest points {distance, pa, pb}
//   pointPlane(p, plane) / pointLine(p, c, u)   signed distance to the plane (along its normal) / distance to the line
//   Mesh(): .sphere(c, r, rgba, detail) .cylinder(a, b, r, rgba, caps) .cone(base, tip, r, rgba) .disc(c, n, r, thick,
//           rgba) .arrow(a, b, shaft, headLength, headRadius, rgba) .torusArc(...) -> .arrays(xform) {pos, nrm, col}:
//           a triangle soup (three vertices a triangle, outward normals; RGBA bytes); xform maps a point (Å) to the
//           renderer's coordinates and is applied as an isotropic scale + offset
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisStudioGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => Math.hypot(a[0], a[1], a[2]);
  const unit = a => { const n = norm(a); return n > 0 ? [a[0] / n, a[1] / n, a[2] / n] : [0, 0, 0]; };
  const DEG = 180 / Math.PI;
  const clamp1 = x => Math.max(-1, Math.min(1, x));

  function centroid(P) {
    if (!P || !P.length) return null;
    const c = [0, 0, 0];
    for (const p of P) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
    return mul(c, 1 / P.length);
  }
  // the covariance of the points about their centre (row-major), divided by their number
  function covariance(P, c) {
    const m = new Array(9).fill(0);
    for (const p of P) {
      const d = sub(p, c);
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) m[3 * i + j] += d[i] * d[j];
    }
    return m.map(x => x / Math.max(1, P.length));
  }
  function eigen3(m0) {
    const a = m0.slice(), v = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    for (let sweep = 0; sweep < 50; sweep++) {
      const off = Math.abs(a[1]) + Math.abs(a[2]) + Math.abs(a[5]);
      if (off < 1e-14 * (Math.abs(a[0]) + Math.abs(a[4]) + Math.abs(a[8]) + 1e-300)) break;
      for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
        const apq = a[3 * p + q]; if (Math.abs(apq) < 1e-300) continue;
        const app = a[3 * p + p], aqq = a[3 * q + q], th = (aqq - app) / (2 * apq);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < 3; k++) {                  // a <- J^T a J (rows / columns p, q)
          const akp = a[3 * k + p], akq = a[3 * k + q];
          a[3 * k + p] = c * akp - s * akq; a[3 * k + q] = s * akp + c * akq;
        }
        for (let k = 0; k < 3; k++) {
          const apk = a[3 * p + k], aqk = a[3 * q + k];
          a[3 * p + k] = c * apk - s * aqk; a[3 * q + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 3; k++) {
          const vkp = v[3 * k + p], vkq = v[3 * k + q];
          v[3 * k + p] = c * vkp - s * vkq; v[3 * k + q] = s * vkp + c * vkq;
        }
      }
    }
    const out = [0, 1, 2].map(i => ({value: a[4 * i], vector: unit([v[i], v[3 + i], v[6 + i]])}));
    out.sort((x, y) => y.value - x.value);
    return {values: out.map(x => x.value), vectors: out.map(x => x.vector)};
  }
  function principalAxis(P) {
    if (!P || P.length < 2) return null;
    const c = centroid(P), E = eigen3(covariance(P, c));
    let u = E.vectors[0];
    // the sign: from the first half of the points toward the second (a chain's N- to C-terminal way)
    const h = Math.floor(P.length / 2), c1 = centroid(P.slice(0, Math.max(1, h))), c2 = centroid(P.slice(h));
    if (dot(sub(c2, c1), u) < 0) u = mul(u, -1);
    let lo = Infinity, hi = -Infinity;
    for (const p of P) { const t = dot(sub(p, c), u); lo = Math.min(lo, t); hi = Math.max(hi, t); }
    return {centre: c, dir: u, lo, hi, spread: E.values};
  }
  function bestPlane(P) {
    if (!P || P.length < 3) return null;
    const c = centroid(P), E = eigen3(covariance(P, c));
    let n = E.vectors[2];
    const ref = cross(sub(P[0], c), sub(P[1], c));
    if (norm(ref) > 1e-9 ? dot(ref, n) < 0 : n[2] < 0) n = mul(n, -1);
    let r = 0, s2 = 0;
    for (const p of P) { const d = sub(p, c), z = dot(d, n); s2 += z * z; r = Math.max(r, Math.sqrt(Math.max(0, dot(d, d) - z * z))); }
    return {centre: c, normal: n, radius: r, rms: Math.sqrt(s2 / P.length), spread: E.values};
  }
  function angle(a, b, c) {
    const u = sub(a, b), w = sub(c, b), nu = norm(u), nw = norm(w);
    if (!nu || !nw) return NaN;
    return Math.acos(clamp1(dot(u, w) / (nu * nw))) * DEG;
  }
  function dihedral(a, b, c, d) {
    const b0 = sub(a, b), b1 = sub(c, b), b2 = sub(d, c), u = unit(b1);
    const v = sub(b0, mul(u, dot(b0, u))), w = sub(b2, mul(u, dot(b2, u)));
    if (!norm(v) || !norm(w) || !norm(b1)) return NaN;
    const x = dot(v, w), y = dot(cross(u, v), w);
    return Math.atan2(y, x) * DEG;
  }
  const lineAngle = (u, w) => { const a = norm(u), b = norm(w); return a && b ? Math.acos(clamp1(dot(u, w) / (a * b))) * DEG : NaN; };
  const linePlaneAngle = (u, n) => { const a = norm(u), b = norm(n); return a && b ? Math.asin(Math.min(1, Math.abs(dot(u, n)) / (a * b))) * DEG : NaN; };
  function closestApproach(p, u, q, w) {
    u = unit(u); w = unit(w);
    const r = sub(p, q), b = dot(u, w), d = dot(u, r), e = dot(w, r), den = 1 - b * b;
    if (den < 1e-10) {                               // parallel: the distance between the lines, at p
      const pb = add(q, mul(w, e));
      return {distance: norm(sub(p, pb)), pa: p, pb, parallel: true};
    }
    const s = (b * e - d) / den, t = (e - b * d) / den;
    const pa = add(p, mul(u, s)), pb = add(q, mul(w, t));
    return {distance: norm(sub(pa, pb)), pa, pb, parallel: false};
  }
  // the closest points of two segments [a0, a1] and [b0, b1]: {distance, pa, pb}
  function segmentClosest(a0, a1, b0, b1) {
    const d1 = sub(a1, a0), d2 = sub(b1, b0), r = sub(a0, b0), a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    let s = 0, t = 0;
    if (a < 1e-12 && e < 1e-12) { s = t = 0; }
    else if (a < 1e-12) { s = 0; t = Math.max(0, Math.min(1, f / e)); }
    else {
      const c = dot(d1, r);
      if (e < 1e-12) { t = 0; s = Math.max(0, Math.min(1, -c / a)); }
      else {
        const b = dot(d1, d2), den = a * e - b * b;
        s = den > 1e-12 ? Math.max(0, Math.min(1, (b * f - c * e) / den)) : 0;
        t = (b * s + f) / e;
        if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -c / a)); } else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - c) / a)); }
      }
    }
    const pa = add(a0, mul(d1, s)), pb = add(b0, mul(d2, t));
    return {distance: norm(sub(pa, pb)), pa, pb};
  }
  const pointPlane = (p, pl) => dot(sub(p, pl.centre), unit(pl.normal));
  const pointLine = (p, c, u) => { const d = sub(p, c), k = unit(u); return norm(sub(d, mul(k, dot(d, k)))); };
  // two unit vectors at right angles to u (a frame about a direction)
  function basis(u) {
    u = unit(u);
    const a = Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], v = unit(cross(u, a));
    return [v, cross(u, v)];
  }

  // ------------------------------------------------------------------ meshes
  // the unit sphere: an icosahedron split k times (0: 20 faces, 1: 80, 2: 320)
  const SPHERES = {};
  function unitSphere(k) {
    if (SPHERES[k]) return SPHERES[k];
    const t = (1 + Math.sqrt(5)) / 2;
    let V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(unit);
    let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let s = 0; s < k; s++) {
      const mid = new Map(), F2 = [];
      const m = (a, b) => { const key = a < b ? a + ',' + b : b + ',' + a; if (!mid.has(key)) { V.push(unit(mul(add(V[a], V[b]), 0.5))); mid.set(key, V.length - 1); } return mid.get(key); };
      for (const [a, b, c] of F) { const ab = m(a, b), bc = m(b, c), ca = m(c, a); F2.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      F = F2;
    }
    return (SPHERES[k] = {V, F});
  }
  function Mesh() {
    const pos = [], nrm = [], col = [];
    const vert = (p, n, c) => { pos.push(p[0], p[1], p[2]); nrm.push(n[0], n[1], n[2]); col.push(c[0], c[1], c[2], c.length > 3 ? c[3] : 255); };
    const tri = (a, b, c, na, nb, nc, rgba) => { vert(a, na, rgba); vert(b, nb, rgba); vert(c, nc, rgba); };
    const M = {
      get triangles() { return pos.length / 9; },
      sphere(c, r, rgba, detail = 2) {
        const S = unitSphere(detail);
        for (const [a, b, d] of S.F) tri(add(c, mul(S.V[a], r)), add(c, mul(S.V[b], r)), add(c, mul(S.V[d], r)), S.V[a], S.V[b], S.V[d], rgba);
        return M;
      },
      // a cylinder from a to b (sides: n segments; caps: flat ends)
      cylinder(a, b, r, rgba, caps = true, n = 20) {
        const ax = sub(b, a); if (!(norm(ax) > 0)) return M;
        const u = unit(ax), [v, w] = basis(u), ring = [];
        for (let k = 0; k <= n; k++) { const t = 2 * Math.PI * k / n; ring.push(add(mul(v, Math.cos(t)), mul(w, Math.sin(t)))); }
        for (let k = 0; k < n; k++) {
          const e0 = ring[k], e1 = ring[k + 1], p0 = add(a, mul(e0, r)), p1 = add(a, mul(e1, r)), q0 = add(b, mul(e0, r)), q1 = add(b, mul(e1, r));
          tri(p0, p1, q1, e0, e1, e1, rgba); tri(p0, q1, q0, e0, e1, e0, rgba);
          if (caps) {
            const mu = mul(u, -1);
            tri(a, p1, p0, mu, mu, mu, rgba); tri(b, q0, q1, u, u, u, rgba);
          }
        }
        return M;
      },
      // a cone from a disc of radius r at base to its tip (closed at the base)
      cone(base, tip, r, rgba, n = 24) {
        const ax = sub(tip, base), L = norm(ax); if (!(L > 0)) return M;
        const u = unit(ax), [v, w] = basis(u), k0 = r / Math.hypot(L, r), k1 = L / Math.hypot(L, r);
        for (let k = 0; k < n; k++) {
          const t0 = 2 * Math.PI * k / n, t1 = 2 * Math.PI * (k + 1) / n, tm = (t0 + t1) / 2;
          const e0 = add(mul(v, Math.cos(t0)), mul(w, Math.sin(t0))), e1 = add(mul(v, Math.cos(t1)), mul(w, Math.sin(t1))), em = add(mul(v, Math.cos(tm)), mul(w, Math.sin(tm)));
          const n0 = add(mul(e0, k1), mul(u, k0)), n1 = add(mul(e1, k1), mul(u, k0)), nm = add(mul(em, k1), mul(u, k0));
          const p0 = add(base, mul(e0, r)), p1 = add(base, mul(e1, r)), mu = mul(u, -1);
          tri(p0, p1, tip, n0, n1, nm, rgba);
          tri(base, p1, p0, mu, mu, mu, rgba);
        }
        return M;
      },
      // a flat disc (a short closed cylinder) about c, normal n
      disc(c, n, r, thick, rgba, seg = 48) {
        const u = unit(n), h = mul(u, Math.max(0.01, thick) / 2);
        return M.cylinder(sub(c, h), add(c, h), r, rgba, true, seg);
      },
      // an arrow from a to b: a shaft of radius `shaft` and a cone `headLength` long, `headRadius` wide, ending at b
      arrow(a, b, shaft, headLength, headRadius, rgba) {
        const ax = sub(b, a), L = norm(ax); if (!(L > 0)) return M;
        const u = unit(ax), hl = Math.min(headLength, 0.6 * L), base = sub(b, mul(u, hl));
        M.cylinder(a, base, shaft, rgba, true);
        if (hl > 0) M.cone(base, b, Math.max(headRadius, shaft * 1.2), rgba);
        return M;
      },
      // the triangles in the renderer's coordinates: p -> (p - origin) / scale (the trace's voxels: origin, apix)
      arrays(origin = [0, 0, 0], scale = 1) {
        const P = new Float32Array(pos.length);
        for (let i = 0; i < pos.length; i += 3) for (let a = 0; a < 3; a++) P[i + a] = (pos[i + a] - origin[a]) / scale;
        return {pos: P, nrm: new Float32Array(nrm), col: new Uint8Array(col), n: pos.length / 3};
      },
    };
    return M;
  }
  // points along an arc about centre c from direction u toward w (both unit, at right angles or not), radius r
  function arc(c, u, w, r, n = 24) {
    u = unit(u); w = unit(w);
    const th = Math.acos(clamp1(dot(u, w)));
    let v = sub(w, mul(u, dot(u, w)));
    if (norm(v) < 1e-9) v = basis(u)[0];
    v = unit(v);
    const out = [];
    for (let k = 0; k <= n; k++) { const t = th * k / n; out.push(add(c, add(mul(u, r * Math.cos(t)), mul(v, r * Math.sin(t))))); }
    return out;
  }
  return {sub, add, mul, dot, cross, norm, unit, centroid, covariance, eigen3, principalAxis, bestPlane, angle, dihedral, lineAngle,
    linePlaneAngle, closestApproach, segmentClosest, pointPlane, pointLine, basis, Mesh, arc, unitSphere};
});
