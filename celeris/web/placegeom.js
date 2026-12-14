// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Arithmetic of the Place molecules scene (web/placescene.js, web/placemol.js), no DOM: node runs it
// (tests/test_placegeom.py). Frames: a copy's pose is x = X + M r (r: Å about its map's centre, X: Å in the tomogram's
// frame, M from the quaternion w x y z); the viewer's box units come from the tomogram payload's header
// (gallery / tomoview.payload3d: file voxel v -> box s v + o per axis, CelerisModelGeom.voxToBox's rule).
//   quatToMat(q)               3x3 row-major
//   matToQuat(m)               w x y z, w >= 0
//   slerp(a, b, t)             unit quaternions (x y z w, the viewer's order)
//   instanceBuffer(inst, head, unit, opts)   Float32Array, 12 floats a copy: position (box), 3 columns of M scaled
//                              to box units per Å (the vertex shader: p = X + c0 r.x + c1 r.y + c2 r.z)
//   lodFor(lods, pxPerA, radiusA, n, budget)  the level of detail of a type: the finest whose triangles a copy's
//                              size on the screen needs (about one triangle per 1.2 px^2 of its disc) within the budget
//   colours(mode, inst, type, opts) Uint8Array RGBA a copy: type / class / score / depth / orientation / membrane / half
//   ramp(name, t)              [r, g, b] 0..1 (viridis, turbo, cool-warm)
//   orientationRGB(ax)         a direction as a colour: hue = its direction in the xy plane, light / dark = up / down
//   cameraAt(keys, t)          a camera between keyframes {q (x y z w), dist, pan, ctr, t (0..1)}: slerp + smoothstep
//   viewToJson(cam) / jsonToView(o)   the scene's camera (the API's and scene.json's) <-> the viewer's state
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.CelerisPlaceGeom = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  function quatToMat(q) {                          // w x y z -> row-major 3x3
    const [w, x, y, z] = q;
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  }
  function matToQuat(m) {
    const t = m[0] + m[4] + m[8];
    let w, x, y, z;
    if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (m[7] - m[5]) / s; y = (m[2] - m[6]) / s; z = (m[3] - m[1]) / s; }
    else if (m[0] > m[4] && m[0] > m[8]) { const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2; w = (m[7] - m[5]) / s; x = s / 4; y = (m[1] + m[3]) / s; z = (m[2] + m[6]) / s; }
    else if (m[4] > m[8]) { const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2; w = (m[2] - m[6]) / s; x = (m[1] + m[3]) / s; y = s / 4; z = (m[5] + m[7]) / s; }
    else { const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2; w = (m[3] - m[1]) / s; x = (m[2] + m[6]) / s; y = (m[5] + m[7]) / s; z = s / 4; }
    const n = Math.hypot(w, x, y, z) || 1, sg = w < 0 ? -1 : 1;
    return [sg * w / n, sg * x / n, sg * y / n, sg * z / n];
  }
  function slerp(a, b, t) {                        // x y z w
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    const bb = d < 0 ? b.map(v => -v) : b.slice(); d = Math.abs(d);
    if (d > 0.9995) { const r = a.map((v, i) => v + t * (bb[i] - v)); const n = Math.hypot(...r); return r.map(v => v / n); }
    const th = Math.acos(Math.min(1, d)), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
    return a.map((v, i) => wa * v + wb * bb[i]);
  }
  // the tomogram's box: file voxel (x, y, z) -> box units, per axis (scale s, offset o)
  function voxToBox(head) {
    const sh = head.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
    const cs = head.crop_start || [0, 0, 0], cz = head.crop_size || sh;
    const s = [ext[0] / cz[2], ext[1] / cz[1], ext[2] / cz[0]];
    const o = [((0.5 - cs[2]) / cz[2] - 0.5) * ext[0], ((0.5 - cs[1]) / cz[1] - 0.5) * ext[1], ((0.5 - cs[0]) / cz[0] - 0.5) * ext[2]];
    return {s, o, ext};
  }
  // Å in the unit's frame -> box units (origin_a: the file's voxel 0, apix: the file's voxel size)
  function aToBox(p, head, unit) {
    const {s, o} = voxToBox(head), ap = unit.apix;
    return [0, 1, 2].map(k => ((p[k] - unit.origin_a[k]) / ap) * s[k] + o[k]);
  }
  function boxPerA(head, unit) { const {s} = voxToBox(head); return s.map(v => v / unit.apix); }
  function instanceBuffer(inst, head, unit, opts = {}) {
    const n = inst.n, out = new Float32Array(12 * n), k = boxPerA(head, unit), keep = opts.keep;
    let j = 0;
    for (let i = 0; i < n; i++) {
      if (keep && !keep[i]) continue;
      const p = aToBox([inst.xyz[3 * i], inst.xyz[3 * i + 1], inst.xyz[3 * i + 2]], head, unit);
      const R = quatToMat([inst.q[4 * i], inst.q[4 * i + 1], inst.q[4 * i + 2], inst.q[4 * i + 3]]);
      out.set([p[0], p[1], p[2], R[0] * k[0], R[3] * k[1], R[6] * k[2], R[1] * k[0], R[4] * k[1], R[7] * k[2], R[2] * k[0], R[5] * k[1], R[8] * k[2]], 12 * j);
      j++;
    }
    return j === n ? out : out.subarray(0, 12 * j);
  }
  // a level of detail: about one triangle per `pxPerTri` px^2 of a copy's disc on the screen (front and back), the finest within budget
  function lodFor(lods, pxPerA, radiusA, n, budget = 3e7, pxPerTri = 1.2) {
    if (!lods || !lods.length) return -1;
    const area = Math.PI * Math.pow(Math.max(radiusA * pxPerA, 0.5), 2), want = 2 * area / pxPerTri;   // (both sides)
    let k = lods.length - 1;
    for (let i = 0; i < lods.length; i++) {
      if (lods[i].triangles <= Math.max(want, 1) * 1.5 && lods[i].triangles * n <= budget) { k = i; break; }
    }
    while (k < lods.length - 1 && lods[k].triangles * n > budget) k++;
    return k;
  }
  const VIRIDIS = [[0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530], [0.207, 0.372, 0.553], [0.164, 0.471, 0.558],
                   [0.128, 0.567, 0.551], [0.135, 0.659, 0.518], [0.267, 0.749, 0.441], [0.478, 0.821, 0.318], [0.741, 0.873, 0.150], [0.993, 0.906, 0.144]];
  const TURBO = [[0.190, 0.072, 0.232], [0.276, 0.421, 0.891], [0.158, 0.736, 0.923], [0.197, 0.949, 0.595], [0.644, 0.990, 0.234],
                 [0.932, 0.812, 0.227], [0.983, 0.497, 0.118], [0.796, 0.204, 0.020], [0.480, 0.016, 0.011]];
  const COOLWARM = [[0.230, 0.299, 0.754], [0.552, 0.690, 0.996], [0.866, 0.866, 0.866], [0.957, 0.604, 0.482], [0.706, 0.016, 0.150]];
  function ramp(name, t) {
    const R = name === 'turbo' ? TURBO : name === 'coolwarm' ? COOLWARM : VIRIDIS;
    const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (R.length - 1), i = Math.min(R.length - 2, Math.floor(x)), f = x - i;
    return [0, 1, 2].map(c => R[i][c] + f * (R[i + 1][c] - R[i][c]));
  }
  function hsl(h, s, l) {
    const a = s * Math.min(l, 1 - l), f = n => { const k = (n + h * 12) % 12; return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
    return [f(0), f(8), f(4)];
  }
  // a direction (tomogram frame): hue = its angle in the xy plane, lightness = how much it points up (+z) or down
  function orientationRGB(ax) {
    const n = Math.hypot(ax[0], ax[1], ax[2]) || 1, x = ax[0] / n, y = ax[1] / n, z = ax[2] / n;
    const h = ((Math.atan2(y, x) / (2 * Math.PI)) + 1) % 1;
    return hsl(h, 0.75 * Math.sqrt(Math.max(0, 1 - z * z)) + 0.1, 0.5 + 0.32 * z);
  }
  function hex(h) { const v = parseInt(String(h).slice(1), 16); return [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255]; }
  const CLASSCOL = ['#e8a33d', '#4fa3e0', '#6cc17a', '#e0605e', '#b28ad6', '#e6d35a', '#5fd0c4', '#f29bb5', '#9fb3c8', '#c98a5a'];
  function rangeOf(vals) {
    const v = vals.filter(x => x != null && Number.isFinite(x)).sort((a, b) => a - b);
    if (!v.length) return [0, 1];
    const lo = v[Math.floor(0.02 * (v.length - 1))], hi = v[Math.ceil(0.98 * (v.length - 1))];
    return hi > lo ? [lo, hi] : [lo - 1, lo + 1];
  }
  // a colour per copy (RGBA 0..255); opts.range for the numbers (else 2 - 98 % of them), opts.ramp, opts.unit (depth: z)
  function colours(mode, inst, type, opts = {}) {
    const n = inst.n, out = new Uint8Array(4 * n), base = hex(type.color || '#cccccc');
    let vals = null;
    if (mode === 'score') vals = inst.score || [];
    else if (mode === 'depth') vals = Array.from({length: n}, (_, i) => inst.xyz[3 * i + 2]);
    else if (mode === 'membrane') vals = inst.membrane_a || [];
    const rg = vals ? (opts.range || rangeOf(vals)) : null;
    for (let i = 0; i < n; i++) {
      let c = base;
      if (mode === 'class') c = hex(CLASSCOL[((inst.cls && inst.cls[i]) || 0) % CLASSCOL.length]);
      else if (mode === 'half') c = (inst.half && inst.half[i] === 2) ? [0.36, 0.62, 0.95] : [0.95, 0.55, 0.25];
      else if (mode === 'orientation') {
        const R = quatToMat([inst.q[4 * i], inst.q[4 * i + 1], inst.q[4 * i + 2], inst.q[4 * i + 3]]);
        c = orientationRGB([R[2], R[5], R[8]]);
      } else if (vals) {
        const v = vals[i];
        c = v == null || !Number.isFinite(v) ? [0.45, 0.45, 0.45] : ramp(opts.ramp || (mode === 'membrane' ? 'coolwarm' : 'viridis'), (v - rg[0]) / (rg[1] - rg[0]));
        if (mode === 'membrane' && opts.reverse !== false && v != null) c = ramp('coolwarm', 1 - (v - rg[0]) / (rg[1] - rg[0]));
      }
      out[4 * i] = Math.round(255 * c[0]); out[4 * i + 1] = Math.round(255 * c[1]); out[4 * i + 2] = Math.round(255 * c[2]); out[4 * i + 3] = 255;
    }
    return {rgba: out, range: rg};
  }
  const smooth = t => t * t * (3 - 2 * t);
  // keys: [{t (0..1, increasing), q (x y z w), dist, pan [x, y], ctr [x, y, z]}]
  function cameraAt(keys, t, ease = true) {          // ease: slow in and out of each keyframe; false: constant speed (turns)
    if (!keys.length) return null;
    if (t <= keys[0].t) return keys[0];
    for (let i = 1; i < keys.length; i++) {
      const a = keys[i - 1], b = keys[i];
      if (t <= b.t) {
        const f = (t - a.t) / Math.max(b.t - a.t, 1e-9), u = ease ? smooth(f) : f, L = (x, y) => x + u * (y - x);
        return {t, q: slerp(a.q, b.q, u), dist: Math.exp(L(Math.log(a.dist), Math.log(b.dist))),
                pan: [L(a.pan[0], b.pan[0]), L(a.pan[1], b.pan[1])], ctr: [0, 1, 2].map(k => L(a.ctr[k], b.ctr[k]))};
      }
    }
    return keys[keys.length - 1];
  }
  // the scene's camera {q: [x, y, z, w], dist, pan, ctr} with an optional {axis: 'z'|'y'|'x'|'side', turn_deg, tilt_deg, zoom}
  function qaxis(ax, ang) { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; }
  function qmul(a, b) {
    return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  }
  function jsonToView(o, home = 1.9) {
    o = o || {};
    let q = o.q ? o.q.slice(0, 4) : null;
    if (!q) {
      const ax = o.axis || 'tilted';
      q = ax === 'z' ? [0, 0, 0, 1] : ax === 'y' ? qaxis([1, 0, 0], -Math.PI / 2) : ax === 'x' ? qmul(qaxis([0, 1, 0], -Math.PI / 2), qaxis([1, 0, 0], -Math.PI / 2))
        : ax === 'side' ? qaxis([1, 0, 0], -Math.PI / 2 + 0.25) : qaxis([1, 0, 0], -0.6);
    }
    if (o.turn_deg) q = qmul(q, qaxis([0, 0, 1], o.turn_deg * Math.PI / 180));
    if (o.tilt_deg) q = qmul(qaxis([1, 0, 0], -o.tilt_deg * Math.PI / 180), q);
    const dist = o.dist || home / Math.max(o.zoom || 1, 1e-3);
    return {q, dist, pan: (o.pan || [0, 0]).slice(0, 2), ctr: (o.ctr || [0, 0, 0]).slice(0, 3)};
  }
  function viewToJson(cam) {
    const r = x => Math.round(x * 1e5) / 1e5;
    return {q: cam.q.map(r), dist: r(cam.dist), pan: cam.pan.map(r), ctr: cam.ctr.map(r)};
  }
  // ------------------------------------------------------------------ the ray tracer's scene (placescene.js FS_TRACE)
  // A two-level BVH: one bottom-level tree (BLAS) per mesh - a type's surface at one level of detail, a segmentation's
  // surface - in the mesh's own Å, and one top-level tree (TLAS) over every copy's box in the tomogram's box units, each
  // copy its affine transform's inverse, so a ray is carried into a copy's frame (o' = A^-1 (o - X), d' = A^-1 d, not
  // normalised: t is the same in both frames) and meets the shared mesh there. Both trees are CelerisModelGeom.bvhBuild's
  // (binned SAH, <= 4 per leaf, depth-first, 2 RGBA32F texels a node: (lo, a) (hi, b); leaf: a = first, b = count; inner:
  // a = second child, b = 0), in textures of TRACE_W texels a row:
  //   BLAS triangles, 4 texels: (v0, oct n0) (v1, oct n1) (v2, oct n2) (value 0..1, 0, 0, 0), winding turned so that
  //            cross(v1 - v0, v2 - v0) points along the vertex normals (outward: a see-through copy's far side is culled)
  //   BLAS nodes of all meshes in one texture; leaves' first and inner nodes' second child already offset (absolute)
  //   copies, 4 texels: (A^-1 row 0, X.x) (row 1, X.y) (row 2, X.z) (BLAS root node, colour 0xRRGGBB, copy id, flags)
  //            flags = opacity 0..255 + 256 x colour mode (0 the copy's colour, 1 local resolution ramp, 2 label hue)
  //   TLAS nodes over the copies' world boxes (the BLAS root box's 8 corners carried by the copy's transform)
  const TRACE_W = 4096;
  const tnow = () => (typeof performance !== 'undefined' ? performance : Date).now();
  function bvhBuild(lo, hi, n) {
    const MG = typeof module === 'object' && module.exports ? require('./modelgeom.js') : self.CelerisModelGeom;
    if (!MG || !MG.bvhBuild) throw new Error('the ray tracer needs modelgeom.js');
    return MG.bvhBuild(lo, hi, n);
  }
  function octNormal(x, y, z) {                  // modelgeom's octNormal (12 bits a component, exact in a float)
    const L = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
    let u = x / L, v = y / L;
    if (z < 0) { const u0 = u; u = (1 - Math.abs(v)) * (u0 >= 0 ? 1 : -1); v = (1 - Math.abs(u0)) * (v >= 0 ? 1 : -1); }
    const q = c => Math.max(0, Math.min(4095, Math.round((c * 0.5 + 0.5) * 4095)));
    return q(u) * 4096 + q(v);
  }
  // one mesh -> a BLAS. V Float32Array(3 nv) Å, I Uint32Array(3 nt), N Int8Array(3 nv) (x 127) or null, L Uint8Array(nv) or
  // null (labels: the triangle's first vertex's; local resolution: the mean of its three) -> {prims Float32Array(16 nt),
  // nodes Float32Array(8 m), n, m, depth, lo, hi, ms}
  function meshBlas(V, I, N, L, labels = false) {
    const t0 = tnow(), nt = Math.floor(I.length / 3), lo = new Float32Array(3 * nt), hi = new Float32Array(3 * nt);
    for (let k = 0; k < nt; k++) for (let c = 0; c < 3; c++) {
      const a = V[3 * I[3 * k] + c], b = V[3 * I[3 * k + 1] + c], d = V[3 * I[3 * k + 2] + c];
      lo[3 * k + c] = Math.min(a, b, d) - 1e-4; hi[3 * k + c] = Math.max(a, b, d) + 1e-4;
    }
    const B = nt ? bvhBuild(lo, hi, nt) : {nodes: new Float32Array([1, 1, 1, 0, -1, -1, -1, 1]), order: new Uint32Array(0), m: 1, depth: 0};
    const prims = new Float32Array(16 * Math.max(nt, 1));
    const nrm = i => N ? [N[3 * i] / 127, N[3 * i + 1] / 127, N[3 * i + 2] / 127] : null;
    for (let j = 0; j < nt; j++) {
      const k = B.order[j], o = 16 * j;
      let i0 = I[3 * k], i1 = I[3 * k + 1], i2 = I[3 * k + 2];
      const p = i => [V[3 * i], V[3 * i + 1], V[3 * i + 2]];
      const a = p(i0), b = p(i1), d = p(i2);
      const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
      const g = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      let ns = [0, 0, 0];
      if (N) for (const i of [i0, i1, i2]) { const q = nrm(i); ns = [ns[0] + q[0], ns[1] + q[1], ns[2] + q[2]]; }
      if (N && g[0] * ns[0] + g[1] * ns[1] + g[2] * ns[2] < 0) { const x = i1; i1 = i2; i2 = x; }
      [i0, i1, i2].forEach((i, v) => {
        prims[o + 4 * v] = V[3 * i]; prims[o + 4 * v + 1] = V[3 * i + 1]; prims[o + 4 * v + 2] = V[3 * i + 2];
        const q = N ? nrm(i) : null, gn = Math.hypot(g[0], g[1], g[2]) || 1;
        prims[o + 4 * v + 3] = q ? octNormal(q[0], q[1], q[2]) : octNormal(g[0] / gn, g[1] / gn, g[2] / gn);
      });
      prims[o + 12] = L ? (labels ? L[i0] : (L[i0] + L[i1] + L[i2]) / 3) / 255 : 0.5;
    }
    let bl = [Infinity, Infinity, Infinity], bh = [-Infinity, -Infinity, -Infinity];
    if (nt) { bl = [B.nodes[0], B.nodes[1], B.nodes[2]]; bh = [B.nodes[4], B.nodes[5], B.nodes[6]]; }
    return {prims, nodes: B.nodes, n: nt, m: B.m, depth: B.depth, lo: bl, hi: bh, ms: tnow() - t0};
  }
  const rowsOf = texels => Math.max(1, Math.ceil(texels / TRACE_W));
  // BLASes -> one node texture and one triangle texture (absolute indices); roots[i] = BLAS i's root node
  function packBlas(list) {
    let nn = 0, np = 0;
    for (const b of list) { nn += b.m; np += b.n; }
    const nodes = new Float32Array(4 * TRACE_W * rowsOf(2 * Math.max(nn, 1))), prims = new Float32Array(4 * TRACE_W * rowsOf(4 * Math.max(np, 1)));
    const roots = [];
    let no = 0, po = 0;
    for (const b of list) {
      roots.push(no);
      for (let i = 0; i < b.m; i++) {
        const q = 8 * i, Q = 8 * (no + i);
        for (let c = 0; c < 8; c++) nodes[Q + c] = b.nodes[q + c];
        nodes[Q + 3] = b.nodes[q + 3] + (b.nodes[q + 7] > 0 ? po : no);
      }
      prims.set(b.prims.subarray(0, 16 * b.n), 16 * po);
      no += b.m; po += b.n;
    }
    return {nodes, prims, roots, rowsN: rowsOf(2 * Math.max(nn, 1)), rowsP: rowsOf(4 * Math.max(np, 1)), m: nn, n: np};
  }
  function inv3(c0, c1, c2) {                    // the inverse of the matrix with columns c0 c1 c2, as rows
    const a = c0[0], b = c1[0], c = c2[0], d = c0[1], e = c1[1], f = c2[1], g = c0[2], h = c1[2], i = c2[2];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C || 1e-30;
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
  }
  // the copies -> the TLAS. groups: [{buf (instanceBuffer: 12 floats a copy), n, rgba (Uint8Array 4 n; or one colour for
  // all), base (the first copy id), blas (index into roots / boxes), opacity 0..1, mode 0 / 1 / 2, keep(i) -> bool}],
  // blas: [{lo, hi}] (packBlas's order), roots. -> {inst Float32Array, nodes, n, m, rowsI, rowsN, depth, ms, index: Int32Array
  // (the texture's copy j -> [group, copy])}
  function sceneTlas(groups, blas, roots) {
    const t0 = tnow();
    let n = 0;
    for (const G of groups) n += G.n;
    const lo = new Float32Array(3 * n), hi = new Float32Array(3 * n), data = new Float32Array(16 * Math.max(n, 1)), src = new Int32Array(2 * n);
    let k = 0;
    for (let gi = 0; gi < groups.length; gi++) {
      const G = groups[gi], bx = blas[G.blas];
      if (!bx || !(bx.hi[0] >= bx.lo[0])) continue;
      const flags = Math.round(255 * Math.min(1, Math.max(0, G.opacity ?? 1))) + 256 * (G.mode || 0);
      for (let i = 0; i < G.n; i++) {
        if (G.keep && !G.keep(i)) continue;
        const b = G.buf, q = 12 * i, X = [b[q], b[q + 1], b[q + 2]], c0 = [b[q + 3], b[q + 4], b[q + 5]], c1 = [b[q + 6], b[q + 7], b[q + 8]], c2 = [b[q + 9], b[q + 10], b[q + 11]];
        let l0 = Infinity, l1 = Infinity, l2 = Infinity, h0 = -Infinity, h1 = -Infinity, h2 = -Infinity;
        for (let s = 0; s < 8; s++) {
          const r = [(s & 1) ? bx.hi[0] : bx.lo[0], (s & 2) ? bx.hi[1] : bx.lo[1], (s & 4) ? bx.hi[2] : bx.lo[2]];
          const w0 = X[0] + c0[0] * r[0] + c1[0] * r[1] + c2[0] * r[2], w1 = X[1] + c0[1] * r[0] + c1[1] * r[1] + c2[1] * r[2], w2 = X[2] + c0[2] * r[0] + c1[2] * r[1] + c2[2] * r[2];
          if (w0 < l0) l0 = w0; if (w1 < l1) l1 = w1; if (w2 < l2) l2 = w2; if (w0 > h0) h0 = w0; if (w1 > h1) h1 = w1; if (w2 > h2) h2 = w2;
        }
        lo[3 * k] = l0; lo[3 * k + 1] = l1; lo[3 * k + 2] = l2; hi[3 * k] = h0; hi[3 * k + 1] = h1; hi[3 * k + 2] = h2;
        const R = inv3(c0, c1, c2), o = 16 * k, rgba = G.rgba, ci = rgba && rgba.length >= 4 * G.n ? 4 * i : 0;
        for (let r = 0; r < 3; r++) { data[o + 4 * r] = R[r][0]; data[o + 4 * r + 1] = R[r][1]; data[o + 4 * r + 2] = R[r][2]; data[o + 4 * r + 3] = X[r]; }
        data[o + 12] = roots[G.blas];
        data[o + 13] = rgba && rgba.length >= 4 ? (rgba[ci] << 16) | (rgba[ci + 1] << 8) | rgba[ci + 2] : 0xcccccc;
        data[o + 14] = (G.base || 0) + i; data[o + 15] = flags;
        src[2 * k] = gi; src[2 * k + 1] = i;
        k++;
      }
    }
    n = k;
    const B = n ? bvhBuild(lo.subarray(0, 3 * n), hi.subarray(0, 3 * n), n) : {nodes: new Float32Array([1, 1, 1, 0, -1, -1, -1, 0]), order: new Uint32Array(0), m: 1, depth: 0};
    const rowsI = rowsOf(4 * Math.max(n, 1)), rowsN = rowsOf(2 * B.m);
    const inst = new Float32Array(4 * TRACE_W * rowsI), nodes = new Float32Array(4 * TRACE_W * rowsN), index = new Int32Array(2 * n);
    nodes.set(B.nodes);
    for (let j = 0; j < n; j++) { const p = B.order[j]; inst.set(data.subarray(16 * p, 16 * p + 16), 16 * j); index[2 * j] = src[2 * p]; index[2 * j + 1] = src[2 * p + 1]; }
    return {inst, nodes, n, m: B.m, rowsI, rowsN, depth: B.depth, index, ms: tnow() - t0};
  }
  // the shader's traversal in JS (tests/test_placegeom_trace.py): the nearest triangle of any copy along o + t d (d unit),
  // through the TLAS and each copy's BLAS. cull(copy) -> true: that copy's back faces (its far side) are not hit.
  // -> {t, copy (texture index), prim, tests}. cut {n, lo, hi, caps} (placescene's slab: FS_TRACE's rule for copies whose
  // flags hold mode + 4): such a copy is hit only within the slab (lo .. hi along n), and where its first hit there is a
  // back face behind the ray's entry into the slab, the hit is that entry - a cap on the plane ({cap: true, normal})
  function traceRay(T, Bp, o, d, tmax = 1e9, cull = null, cut = null) {
    const box = (N, i, oo, inv, best) => {
      const q = 8 * i; let a = 0, b = best;
      for (let c = 0; c < 3; c++) { const t1 = (N[q + c] - oo[c]) * inv[c], t2 = (N[q + 4 + c] - oo[c]) * inv[c]; a = Math.max(a, Math.min(t1, t2)); b = Math.min(b, Math.max(t1, t2)); }
      return a <= b ? a : Infinity;
    };
    const safeInv = v => v.map(x => 1 / (Math.abs(x) < 1e-12 ? (x < 0 ? -1e-12 : 1e-12) : x));
    let best = tmax, copy = -1, prim = -1, tests = 0, cap = false;
    if (!T.n) return {t: -1, copy, prim, tests, cap};
    const invW = safeInv(d), stk = [0], TN = T.nodes, BN = Bp.nodes, P = Bp.prims, I = T.inst;
    while (stk.length) {
      const i = stk.pop(); if (box(TN, i, o, invW, best) > best) continue;
      const q = 8 * i;
      if (TN[q + 7] > 0) {
        for (let j = TN[q + 3]; j < TN[q + 3] + TN[q + 7]; j++) {
          const g = 16 * j, rel = [o[0] - I[g + 3], o[1] - I[g + 7], o[2] - I[g + 11]];
          const ol = [0, 1, 2].map(r => I[g + 4 * r] * rel[0] + I[g + 4 * r + 1] * rel[1] + I[g + 4 * r + 2] * rel[2]);
          const dl = [0, 1, 2].map(r => I[g + 4 * r] * d[0] + I[g + 4 * r + 1] * d[1] + I[g + 4 * r + 2] * d[2]);
          const isCut = !!cut && I[g + 15] >= 1023.5;
          const cu = cull && !isCut ? cull(j) : false, s2 = [I[g + 12]], invL = safeInv(dl);
          let tmin = 1e-9, tfar = Infinity, keep = best, hitHere = false, back = false;
          if (isCut) {                                   // (the nearest crossing past the slab's entry, wherever it is)
            const on = o[0] * cut.n[0] + o[1] * cut.n[1] + o[2] * cut.n[2], dn = d[0] * cut.n[0] + d[1] * cut.n[1] + d[2] * cut.n[2];
            if (Math.abs(dn) < 1e-12) { if (on < cut.lo || on > cut.hi) continue; }
            else { const ta = (cut.lo - on) / dn, tb = (cut.hi - on) / dn; tmin = Math.max(0, Math.min(ta, tb)); tfar = Math.max(ta, tb); }
            if (tfar <= tmin || tmin >= best) continue;
            best = Infinity;
          }
          const keepCopy = copy, keepPrim = prim, keepCap = cap;
          while (s2.length) {
            const b = s2.pop(); if (box(BN, b, ol, invL, best) > best) continue;
            const r8 = 8 * b;
            if (BN[r8 + 7] > 0) {
              for (let p = BN[r8 + 3]; p < BN[r8 + 3] + BN[r8 + 7]; p++) {
                const h = 16 * p, v0 = [P[h], P[h + 1], P[h + 2]], v1 = [P[h + 4], P[h + 5], P[h + 6]], v2 = [P[h + 8], P[h + 9], P[h + 10]];
                tests++;
                const e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]], e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                const pv = [dl[1] * e2[2] - dl[2] * e2[1], dl[2] * e2[0] - dl[0] * e2[2], dl[0] * e2[1] - dl[1] * e2[0]];
                const det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
                if (Math.abs(det) < 1e-20 || (cu && det <= 0)) continue;
                const s = [ol[0] - v0[0], ol[1] - v0[1], ol[2] - v0[2]], u = (s[0] * pv[0] + s[1] * pv[1] + s[2] * pv[2]) / det;
                if (u < 0 || u > 1) continue;
                const qv = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
                const v = (dl[0] * qv[0] + dl[1] * qv[1] + dl[2] * qv[2]) / det;
                if (v < 0 || u + v > 1) continue;
                const t = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
                if (t > Math.max(tmin, 1e-9) && t < best) { best = t; copy = j; prim = p; hitHere = true; back = det < 0; cap = false; }
              }
            } else { s2.push(BN[r8 + 3]); s2.push(b + 1); }
          }
          if (isCut) {                                   // in the slab: drawn (a back face: the cap); past it: a back face's cap only
            const capHit = hitHere && back && cut.caps !== false && tmin > 0, tc = capHit ? tmin : best;
            if (!hitHere || (best > tfar && !capHit) || tc >= keep) { best = keep; if (hitHere) { copy = keepCopy; prim = keepPrim; cap = keepCap; } }
            else { best = tc; cap = capHit; }
          }
        }
      } else { stk.push(TN[q + 3]); stk.push(i + 1); }
    }
    const out = {t: copy < 0 ? -1 : best, copy, prim, tests, cap};
    if (cap) { const dn = d[0] * cut.n[0] + d[1] * cut.n[1] + d[2] * cut.n[2]; out.normal = cut.n.map(x => (dn > 0 ? -x : x)); }
    return out;
  }
  // the level of detail a type is traced at: the coarsest whose grid has >= TRACE_GRID voxels (the 64 grid: a copy's
  // surface finer than a pixel across the whole tomogram, ~50k triangles a type), the finest when one copy fills enough of
  // the screen to need it (lodFor of a single copy); lods without grids: the second finest; none: -1
  const TRACE_GRID = 60;
  function traceLod(lods, pxPerA, radiusA) {
    if (!lods || !lods.length) return -1;
    let k = Math.min(1, lods.length - 1);
    if (lods.every(l => l.grid)) { k = 0; lods.forEach((l, i) => { if (l.grid >= TRACE_GRID) k = i; }); }
    return Math.min(k, lodFor(lods, pxPerA, radiusA, 1, Infinity));
  }

  return {quatToMat, matToQuat, slerp, voxToBox, aToBox, boxPerA, instanceBuffer, lodFor, ramp, orientationRGB, hex, colours, rangeOf,
          cameraAt, jsonToView, viewToJson, qaxis, qmul, CLASSCOL,
          TRACE_W, meshBlas, packBlas, sceneTlas, traceRay, traceLod, inv3, octNormal};
});
