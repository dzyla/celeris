// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The tomogram picker's live geometry, with no DOM, so node runs it too (tests/test_tomogeom_js.py checks it against
// celeris/tomogeom.py, the source of truth). Positions are in Angstrom (alignment frame) unless a name says view voxels.
//   fitSphere(P)           {centre, radius, rms, rms_a, planar} | {error}: Kasa's algebraic fit refined by Gauss-Newton
//                          (a circle in the plane when every click lies in one slice)
//   fitEllipsoid(P)        {centre, radii (descending), axes (3 x 3, the axes as columns), rms, rms_a, aligned} | {error}
//                          (algebraic quadric; axis-aligned form below 9 distinct points; clicks within MIN_SEP_A
//                          merged, and clicks leaving the quadric undetermined - RANK_TOL - refused, as Python)
//   curve3d(P, spacing)    points every spacing of arc length along the centripetal Catmull-Rom curve through P, both ends
//                          included; [] when fewer than 2 distinct points
//   sliceCut(model, axis, atA, thickA)   the model's outline in the slice at atA along axis 'x' | 'y' | 'z', as polylines
//                          of 3D points: model = {kind: 'sphere', fit} | {kind: 'ellipsoid', fit} (circle / ellipse
//                          section; closed: the first point repeated at the end) | {kind: 'curve', points, spacing_a}
//                          (runs of the curve's points within thickA / 2) | {kind: 'surface', contours} (the contours
//                          drawn in slices of this orientation within thickA / 2)
//   toA(v, info, f) / toV(A, info, f)    view voxels <-> Angstrom for a view binned by f (info.origin_a: Angstrom of the
//                          file's voxel (0, 0, 0), info.apix_file; the arithmetic of tomoview.js toV)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisTomoGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const PLANAR_FRAC = 0.01, MIN_SEP_A = 1.0, CIRCLE_POINTS = 128;
  const RANK_TOL = 1e-6;            // celeris/tomogeom.py RANK_TOL: an ellipsoid's scaled design matrix below it is refused
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

  // --- small linear algebra
  // least squares of A x = b (rows of A) by Householder QR
  function lstsq(A, b) {
    const m = A.length, n = A[0].length, R = A.map(r => r.slice()), y = b.slice();
    for (let k = 0; k < n; k++) {
      let nrm = 0;
      for (let i = k; i < m; i++) nrm += R[i][k] * R[i][k];
      nrm = Math.sqrt(nrm);
      if (nrm < 1e-300) continue;
      const alpha = R[k][k] > 0 ? -nrm : nrm;
      const v = new Array(m).fill(0);
      for (let i = k; i < m; i++) v[i] = R[i][k];
      v[k] -= alpha;
      let vv = 0;
      for (let i = k; i < m; i++) vv += v[i] * v[i];
      if (vv < 1e-300) continue;
      for (let j = k; j < n; j++) {
        let d = 0;
        for (let i = k; i < m; i++) d += v[i] * R[i][j];
        d = 2 * d / vv;
        for (let i = k; i < m; i++) R[i][j] -= d * v[i];
      }
      let d = 0;
      for (let i = k; i < m; i++) d += v[i] * y[i];
      d = 2 * d / vv;
      for (let i = k; i < m; i++) y[i] -= d * v[i];
    }
    const x = new Array(n).fill(0);
    for (let k = n - 1; k >= 0; k--) {
      let s = y[k];
      for (let j = k + 1; j < n; j++) s -= R[k][j] * x[j];
      x[k] = Math.abs(R[k][k]) > 1e-300 ? s / R[k][k] : 0;
    }
    return x;
  }
  // eigen decomposition of a symmetric matrix (Jacobi): {w (ascending), V (columns the eigenvectors)}
  function eigh(S) {
    const n = S.length, A = S.map(r => r.slice());
    const V = Array.from({length: n}, (_, i) => Array.from({length: n}, (_, j) => (i === j ? 1 : 0)));
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
      if (off < 1e-300) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    const idx = [...Array(n).keys()].sort((a, b) => A[a][a] - A[b][b]);
    return {w: idx.map(i => A[i][i]), V: V.map(r => idx.map(i => r[i]))};
  }
  const solve3 = (M, b) => lstsq(M, b);
  // singular values (descending) and right vectors (rows) of the centred points
  function svd3(Q) {
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const q of Q) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i][j] += q[i] * q[j];
    const {w, V} = eigh(C);
    const order = [2, 1, 0];
    return {s: order.map(i => Math.sqrt(Math.max(w[i], 0))), vt: order.map(i => [V[0][i], V[1][i], V[2][i]])};
  }
  const mean = P => [0, 1, 2].map(k => P.reduce((s, p) => s + p[k], 0) / P.length);

  function merge(P) {
    const keep = [];
    for (const p of P) if (keep.every(q => dist(p, q) >= MIN_SEP_A)) keep.push(p);
    return keep;
  }
  const rms = r => Math.sqrt(r.reduce((s, x) => s + x * x, 0) / r.length);

  function fitSphere(P) {
    const few = 'a sphere needs at least 4 rim points in different places';
    if (!P || P.length < 4) return {error: few};
    let Q = merge(P);
    const mean0 = mean(Q);
    const {s, vt} = svd3(Q.map(q => [q[0] - mean0[0], q[1] - mean0[1], q[2] - mean0[2]]));
    if (s[0] < MIN_SEP_A) return {error: 'the rim points are all in the same place'};
    if (Q.length < 4) return {error: few};
    if (s[1] < PLANAR_FRAC * s[0]) return {error: 'the rim points lie on a line: add points around the rim'};
    Q = Q.map(q => [q[0] - mean0[0], q[1] - mean0[1], q[2] - mean0[2]]);
    if (s[2] < PLANAR_FRAC * s[0]) {
      const xy = Q.map(q => [0, 1].map(i => q[0] * vt[i][0] + q[1] * vt[i][1] + q[2] * vt[i][2]));
      const [a, b, c] = lstsq(xy.map(p => [2 * p[0], 2 * p[1], 1]), xy.map(p => p[0] * p[0] + p[1] * p[1]));
      const r = Math.sqrt(Math.max(c + a * a + b * b, 0));
      const centre = [0, 1, 2].map(k => mean0[k] + a * vt[0][k] + b * vt[1][k]);
      const rr = rms(xy.map(p => Math.hypot(p[0] - a, p[1] - b) - r));
      return {centre, radius: r, rms: rr, rms_a: rr, planar: true};
    }
    const sol = lstsq(Q.map(q => [2 * q[0], 2 * q[1], 2 * q[2], 1]), Q.map(q => q[0] * q[0] + q[1] * q[1] + q[2] * q[2]));
    let c = sol.slice(0, 3), r = Math.sqrt(Math.max(sol[3] + c[0] * c[0] + c[1] * c[1] + c[2] * c[2], 0));
    for (let it = 0; it < 10; it++) {
      const J = [], rhs = [];
      for (const q of Q) {
        const v = [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
        const d = Math.max(Math.hypot(v[0], v[1], v[2]), 1e-12);
        J.push([-v[0] / d, -v[1] / d, -v[2] / d, -1]);
        rhs.push(-(d - r));
      }
      const st = lstsq(J, rhs);
      c = [c[0] + st[0], c[1] + st[1], c[2] + st[2]];
      r += st[3];
    }
    const rr = rms(Q.map(q => Math.hypot(q[0] - c[0], q[1] - c[1], q[2] - c[2]) - r));
    return {centre: [c[0] + mean0[0], c[1] + mean0[1], c[2] + mean0[2]], radius: r, rms: rr, rms_a: rr, planar: false};
  }

  const design = (Q, aligned) => Q.map(([x, y, z]) => aligned ? [x * x, y * y, z * z, 2 * x, 2 * y, 2 * z]
    : [x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z]);
  function fitEllipsoid(P) {
    const few = {error: 'an ellipsoid needs at least 6 rim points in different places (9 for a turned one)'};
    if (!P || P.length < 6) return few;
    P = merge(P);                                       // (repeated clicks: one)
    if (P.length < 6) return few;
    const mean0 = mean(P);
    const Q = P.map(p => [p[0] - mean0[0], p[1] - mean0[1], p[2] - mean0[2]]);
    const s = svd3(Q).s;
    if (s[0] < MIN_SEP_A || s[2] < PLANAR_FRAC * s[0]) return {error: 'add rim points in other slices'};
    const aligned = Q.length < 9, ones = Q.map(() => 1);
    // rank: the design matrix on coordinates scaled to their rms extent, eigenvalues of its normal matrix (as Python)
    const L = Math.sqrt(Q.reduce((t, q) => t + q[0] * q[0] + q[1] * q[1] + q[2] * q[2], 0) / Q.length);
    const D = design(Q.map(q => q.map(v => v / L)), aligned), k = D[0].length;
    const N = Array.from({length: k}, (_, i) => Array.from({length: k}, (_, j) => D.reduce((t, r) => t + r[i] * r[j], 0)));
    const ev = eigh(N).w;
    if (!(ev[k - 1] > 0) || Math.max(ev[0], 0) < RANK_TOL * RANK_TOL * ev[k - 1])
      return {error: 'these rim points leave the ellipsoid undetermined (clicks in only two slices?): add rim points in other slices'};
    const A = design(Q, aligned);
    let M, gv;
    if (aligned) {
      const [a, b, c, g, h, i] = lstsq(A, ones);
      M = [[a, 0, 0], [0, b, 0], [0, 0, c]]; gv = [g, h, i];
    } else {
      const [a, b, c, d, e, f, g, h, i] = lstsq(A, ones);
      M = [[a, d, e], [d, b, f], [e, f, c]]; gv = [g, h, i];
    }
    const {w, V} = eigh(M);
    const bad = {error: 'these points do not lie on an ellipsoid'};
    if (w.some(x => x <= 0)) return bad;
    const Mg = solve3(M, gv);
    const centre = Mg.map(x => -x);
    const scale = 1 + gv[0] * Mg[0] + gv[1] * Mg[1] + gv[2] * Mg[2];
    if (scale <= 0) return bad;
    const radii0 = w.map(x => Math.sqrt(scale / x));
    const order = [0, 1, 2].sort((a, b) => radii0[b] - radii0[a]);
    const radii = order.map(i => radii0[i]);
    const axes = V.map(r => order.map(i => r[i]));
    const res = Q.map(q => {
      const d = [q[0] - centre[0], q[1] - centre[1], q[2] - centre[2]];
      let qq = 0;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) qq += d[i] * M[i][j] * d[j];
      qq /= scale;
      return Math.hypot(d[0], d[1], d[2]) * (1 - 1 / Math.sqrt(Math.max(qq, 1e-12)));
    });
    const rr = rms(res);
    return {centre: [centre[0] + mean0[0], centre[1] + mean0[1], centre[2] + mean0[2]], radii, axes,
            rms: rr, rms_a: rr, aligned};
  }

  // --- curve
  function dense(points, perSpan = 64) {
    const P = merge(points);
    if (P.length < 2) return null;
    const lerp = (a, b, t) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
    if (P.length === 2) {
      const out = [];
      for (let i = 0; i <= perSpan; i++) out.push(lerp(P[0], P[1], i / perSpan));
      return out;
    }
    const n = P.length;
    const E = [P[0].map((x, k) => 2 * x - P[1][k]), ...P, P[n - 1].map((x, k) => 2 * x - P[n - 2][k])];
    const out = [];
    const mix = (a, b, wa, wb) => [wa * a[0] + wb * b[0], wa * a[1] + wb * b[1], wa * a[2] + wb * b[2]];
    for (let i = 0; i < n - 1; i++) {
      const p0 = E[i], p1 = E[i + 1], p2 = E[i + 2], p3 = E[i + 3];
      const t0 = 0, t1 = t0 + Math.sqrt(Math.max(dist(p1, p0), 1e-9)), t2 = t1 + Math.sqrt(Math.max(dist(p2, p1), 1e-9)),
            t3 = t2 + Math.sqrt(Math.max(dist(p3, p2), 1e-9));
      for (let j = 0; j < perSpan; j++) {
        const t = t1 + (j / perSpan) * (t2 - t1);
        const A1 = mix(p0, p1, (t1 - t) / (t1 - t0), (t - t0) / (t1 - t0));
        const A2 = mix(p1, p2, (t2 - t) / (t2 - t1), (t - t1) / (t2 - t1));
        const A3 = mix(p2, p3, (t3 - t) / (t3 - t2), (t - t2) / (t3 - t2));
        const B1 = mix(A1, A2, (t2 - t) / (t2 - t0), (t - t0) / (t2 - t0));
        const B2 = mix(A2, A3, (t3 - t) / (t3 - t1), (t - t1) / (t3 - t1));
        out.push(mix(B1, B2, (t2 - t) / (t2 - t1), (t - t1) / (t2 - t1)));
      }
    }
    out.push(P[n - 1].slice());
    return out;
  }
  function curve3d(points, spacing) {
    const D = dense(points || []);
    if (!D) return [];
    const d = [0];
    for (let i = 1; i < D.length; i++) d.push(d[i - 1] + dist(D[i], D[i - 1]));
    const L = d[d.length - 1], step = Math.max(spacing, 1e-6);
    const s = [];
    for (let k = 0; k * step < L; k++) s.push(k * step);
    if (L - s[s.length - 1] > 1e-6) s.push(L);
    let seg = 0;                                           // np.interp: s is ascending
    return s.map(x => {
      while (seg < D.length - 2 && d[seg + 1] < x) seg++;
      const span = d[seg + 1] - d[seg];
      const t = span > 0 ? Math.min(Math.max((x - d[seg]) / span, 0), 1) : 0;
      return [0, 1, 2].map(k => D[seg][k] + t * (D[seg + 1][k] - D[seg][k]));
    });
  }

  // --- the model in a slice
  const AX = {x: 0, y: 1, z: 2};
  function quadricCut(centre, Q, k, at) {
    const [a, b] = [0, 1, 2].filter(i => i !== k), h = at - centre[k];
    const Qaa = [[Q[a][a], Q[a][b]], [Q[b][a], Q[b][b]]], q = [Q[a][k], Q[b][k]];
    const det = Qaa[0][0] * Qaa[1][1] - Qaa[0][1] * Qaa[1][0];
    if (!(det > 0)) return [];
    const inv = [[Qaa[1][1] / det, -Qaa[0][1] / det], [-Qaa[1][0] / det, Qaa[0][0] / det]];
    const iq = [inv[0][0] * q[0] + inv[0][1] * q[1], inv[1][0] * q[0] + inv[1][1] * q[1]];
    const d0 = [-h * iq[0], -h * iq[1]];
    const f = 1 - h * h * Q[k][k] + h * h * (q[0] * iq[0] + q[1] * iq[1]);
    if (f <= 0) return [];
    // Qaa = L L^T; d - d0 = sqrt(f) L^-T (cos t, sin t)
    const l11 = Math.sqrt(Qaa[0][0]), l21 = Qaa[1][0] / l11, l22 = Math.sqrt(Qaa[1][1] - l21 * l21);
    const ring = [];
    for (let i = 0; i <= CIRCLE_POINTS; i++) {
      const t = 2 * Math.PI * (i % CIRCLE_POINTS) / CIRCLE_POINTS, u = [Math.cos(t), Math.sin(t)];
      const y1 = u[1] / l22, y0 = (u[0] - l21 * y1) / l11;     // L^T y = u
      const p = [0, 0, 0];
      p[a] = centre[a] + d0[0] + Math.sqrt(f) * y0;
      p[b] = centre[b] + d0[1] + Math.sqrt(f) * y1;
      p[k] = at;
      ring.push(p);
    }
    return [ring];
  }
  function sliceCut(model, axis, atA, thickA) {
    const k = AX[axis];
    if (k === undefined || !model) return [];
    const half = (thickA || 0) / 2;
    if (model.kind === 'sphere' && model.fit) {
      const q = 1 / (model.fit.radius * model.fit.radius);
      return quadricCut(model.fit.centre, [[q, 0, 0], [0, q, 0], [0, 0, q]], k, atA);
    }
    if (model.kind === 'ellipsoid' && model.fit) {
      const {radii, axes, centre} = model.fit, Q = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
        for (let m = 0; m < 3; m++) Q[i][j] += axes[i][m] * axes[j][m] / (radii[m] * radii[m]);
      return quadricCut(centre, Q, k, atA);
    }
    if (model.kind === 'curve') {
      const runs = [];
      let cur = null;
      for (const p of curve3d(model.points || [], model.spacing_a || 20)) {
        if (Math.abs(p[k] - atA) <= half + 1e-9) { if (!cur) runs.push(cur = []); cur.push(p); } else cur = null;
      }
      return runs;
    }
    if (model.kind === 'surface') {
      return (model.contours || []).filter(c => c.axis === axis && Math.abs(c.at - atA) <= half + 1e-9 && (c.pts || []).length)
        .map(c => { const pts = c.pts.map(p => p.slice()); if (c.closed) pts.push(pts[0].slice()); return pts; });
    }
    return [];
  }

  // --- view voxels <-> Angstrom (tomoview.js: voxel i of a view binned by f covers file voxels i f .. i f + f - 1)
  const binOf = (info, f) => (f || info.bin || 1);
  function toV(A, info, f) {
    f = binOf(info, f);
    return [0, 1, 2].map(k => ((A[k] - info.origin_a[k]) / info.apix_file - (f - 1) / 2) / f);
  }
  function toA(v, info, f) {
    f = binOf(info, f);
    return [0, 1, 2].map(k => info.origin_a[k] + (v[k] * f + (f - 1) / 2) * info.apix_file);
  }

  return {fitSphere, fitEllipsoid, curve3d, sliceCut, toA, toV};
});
