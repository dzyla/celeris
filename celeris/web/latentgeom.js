// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The volume explorer's arithmetic (web/latent.js), with no DOM and no GL so node runs it too (tests/test_latentgeom.py):
//   decode(b64)                         base64 float32 columns of /api/project/latent -> Float32Array
//   robustRange(v, q)                   the q .. 1 - q quantiles of the finite values, padded 4 %
//   ticks(lo, hi, n)                    round axis ticks
//   bin(xs, ys, view, nx, ny, w)        counts per cell (and, with w, the sum of w per cell) of the points in view
//   blur(a, nx, ny)                     a 3x3 smoothing of a grid (the density's look)
//   inPolygon(x, y, poly) / selectPolygon(xs, ys, poly) / selectBox(xs, ys, box)    the lasso and the box
//   pathLength(P) / resamplePath(P, n) / along(P, t)    a path through latent points (any number of dimensions)
//   weights(head, z, level)             the linear model's field for volume.js (setMulti lin): map(z) = mean + sum_k
//                                       z_k sd_k u_k as w . channels + c, 0.5 = the level; dw / dc: the change alone
//   sampleIndex(n, m) / mapValues(chans, idx, head, z) / levelFor(values, count)   the level that keeps the enclosed
//                                       volume of the mean (the "follow" option), on a sample of the voxels
//   ramp(t) / diverging(t) / catColor(k)                                            colours
//   nlTensors(head, f32) / nlDecode(head, T, z) / nlWeights(head, coef)   a nonlinear model (manifold.browser_payload):
//                                       its decoder run here (SiLU MLP: coefficients c and, kind deform, control-point
//                                       displacements u), the channels' weights for volume.js setNonlinear
// head: the basis payload's header (latent.basis_payload): lo / hi per channel (value = lo + q (hi - lo), q = byte / 255),
// channel 0 the mean, 1..K the unit-norm modes, sd per mode.
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisLatentGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function decode(b64) {
    let bytes;
    if (typeof atob === 'function') {
      const s = atob(b64); bytes = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    } else bytes = new Uint8Array(Buffer.from(b64, 'base64'));
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }

  function robustRange(v, q = 0.005) {
    const f = [];
    for (let i = 0; i < v.length; i++) if (Number.isFinite(v[i])) f.push(v[i]);
    if (!f.length) return [-1, 1];
    f.sort((a, b) => a - b);
    let lo = f[Math.floor(q * (f.length - 1))], hi = f[Math.ceil((1 - q) * (f.length - 1))];
    if (!(hi > lo)) { lo -= 1; hi += 1; }
    const p = 0.04 * (hi - lo);
    return [lo - p, hi + p];
  }

  function ticks(lo, hi, n = 5) {
    const span = hi - lo; if (!(span > 0)) return [lo];
    const raw = span / Math.max(1, n), p = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / p;
    const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * p;
    const out = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9 * span; t += step) out.push(Math.abs(t) < 1e-12 * span ? 0 : +t.toPrecision(12));
    return out;
  }

  // view: {x0, x1, y0, y1}; cell (i, j): i along x, j along y (row j = 0 at y0)
  function bin(xs, ys, view, nx, ny, w = null, keep = null) {
    const cnt = new Float32Array(nx * ny), sum = w ? new Float32Array(nx * ny) : null;
    const kx = nx / (view.x1 - view.x0), ky = ny / (view.y1 - view.y0);
    for (let p = 0; p < xs.length; p++) {
      if (keep && !keep[p]) continue;
      const i = Math.floor((xs[p] - view.x0) * kx), j = Math.floor((ys[p] - view.y0) * ky);
      if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
      const c = j * nx + i;
      if (w) { const v = w[p]; if (!Number.isFinite(v)) continue; sum[c] += v; }
      cnt[c] += 1;
    }
    return {cnt, sum};
  }

  function blur(a, nx, ny) {
    const o = new Float32Array(a.length);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      let s = 0, ws = 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const x = i + di, y = j + dj; if (x < 0 || y < 0 || x >= nx || y >= ny) continue;
        const w = (di ? 1 : 2) * (dj ? 1 : 2); s += w * a[y * nx + x]; ws += w;
      }
      o[j * nx + i] = s / ws;
    }
    return o;
  }

  function inPolygon(x, y, poly) {                // even-odd rule; poly: [[x, y], ...]
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  function selectPolygon(xs, ys, poly) {
    const out = new Uint8Array(xs.length);
    if (!poly || poly.length < 3) return out;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [x, y] of poly) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    for (let p = 0; p < xs.length; p++) {
      const x = xs[p], y = ys[p];
      if (x < x0 || x > x1 || y < y0 || y > y1) continue;
      if (inPolygon(x, y, poly)) out[p] = 1;
    }
    return out;
  }
  function selectBox(xs, ys, b) {                 // b: {x0, x1, y0, y1} in any order
    const out = new Uint8Array(xs.length);
    const xa = Math.min(b.x0, b.x1), xb = Math.max(b.x0, b.x1), ya = Math.min(b.y0, b.y1), yb = Math.max(b.y0, b.y1);
    for (let p = 0; p < xs.length; p++) if (xs[p] >= xa && xs[p] <= xb && ys[p] >= ya && ys[p] <= yb) out[p] = 1;
    return out;
  }
  const count = sel => { let n = 0; for (let i = 0; i < sel.length; i++) n += sel[i]; return n; };
  const rowsOf = sel => { const r = []; for (let i = 0; i < sel.length; i++) if (sel[i]) r.push(i); return r; };

  // a path: points of any dimension; its length and n points evenly spaced along it (latent.resample_path)
  const dist = (a, b) => Math.sqrt(a.reduce((s, x, k) => s + (x - b[k]) ** 2, 0));
  function cumulative(P) { const s = [0]; for (let i = 1; i < P.length; i++) s.push(s[i - 1] + dist(P[i - 1], P[i])); return s; }
  function pathLength(P) { return P.length < 2 ? 0 : cumulative(P)[P.length - 1]; }
  function along(P, t) {                           // the point at fraction t (0..1) of the length
    if (!P.length) return [];
    if (P.length === 1) return P[0].slice();
    const s = cumulative(P), L = s[s.length - 1];
    if (!(L > 0)) return P[0].slice();
    const d = Math.min(1, Math.max(0, t)) * L;
    let i = 1; while (i < s.length - 1 && s[i] < d) i++;
    const f = (d - s[i - 1]) / Math.max(s[i] - s[i - 1], 1e-30);
    return P[i - 1].map((x, k) => x + f * (P[i][k] - x));
  }
  function resamplePath(P, n) { return Array.from({length: n}, (_, i) => along(P, n > 1 ? i / (n - 1) : 0)); }

  // the linear field: value_c = lo_c + q_c (hi_c - lo_c), map = value_0 + sum_k z_k sd_k value_k; volume.js draws
  // 0.5 + w . q + c with q in 0..1, so w_c = coef_c (hi_c - lo_c) / R and c = (sum coef_c lo_c - level) / R, R the mean's
  // range (gradients in the mean's units). dw / dc: the change alone, scaled so 1 = changeScale of the level
  function weights(head, z, level, changeScale = 0.5) {
    const n = head.n, R = Math.max(head.hi[0] - head.lo[0], 1e-30);
    const coef = Array.from({length: n}, (_, c) => c === 0 ? 1 : (z[c - 1] || 0) * (head.sd[c - 1] || 0));
    const w = Array(8).fill(0), dw = Array(8).fill(0);
    let c0 = -level, dcs = 0;
    for (let c = 0; c < n; c++) {
      w[c] = coef[c] * (head.hi[c] - head.lo[c]) / R;
      c0 += coef[c] * head.lo[c];
      if (c > 0) { dw[c] = w[c]; dcs += coef[c] * head.lo[c]; }
    }
    const ds = Math.max(changeScale * Math.abs(level - head.lo[0]) / R, 1e-6);
    return {w, c: c0 / R, dw: dw.map(x => x / ds), dc: dcs / R / ds};
  }

  // the map's value at sampled voxels (chans: one or two RGBA Uint8Arrays, channel c in block c >> 2, slot c & 3)
  // ---------------------------------------------------------------- a nonlinear model (manifold.browser_payload)
  function nlTensors(head, f32) {                 // name -> {W: Float32Array, shape}
    const T = {};
    for (const t of head.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      T[t.name] = {W: f32.subarray(t.offset, t.offset + n), shape: t.shape};
    }
    return T;
  }
  function affine(t, b, x) {                      // torch Linear: W (out, in) x + b
    const [no, ni] = t.shape, y = new Float32Array(no), W = t.W;
    for (let o = 0; o < no; o++) {
      let s = b.W[o];
      const r = o * ni;
      for (let i = 0; i < ni; i++) s += W[r + i] * x[i];
      y[o] = s;
    }
    return y;
  }
  const silu = v => { for (let i = 0; i < v.length; i++) v[i] = v[i] / (1 + Math.exp(-v[i])); return v; };
  // z (d) -> {coef: [1, R c] (the channels' coefficients), u: Float32Array (n, n, n, 4) xyz displacements in working-box
  // voxels, RGBA order for a 3D texture (x fastest) or null}; as flex.FlexDecoder / manifold.Decoder.forward
  function nlDecode(head, T, z) {
    const cfg = head.config, zz = Float32Array.from(z.slice(0, cfg.d).concat(Array(Math.max(0, cfg.d - z.length)).fill(0)));
    const deform = head.model === 'deform', pre = deform ? 'trunk' : 'mlp';
    let f = zz;
    for (let k = 0; k < cfg.layers; k++) f = silu(affine(T[`${pre}.${2 * k}.weight`], T[`${pre}.${2 * k}.bias`], f));
    const lin = affine(T['lin.weight'], T['lin.bias'], zz);
    const last = deform ? affine(T['head_c.weight'], T['head_c.bias'], f)
      : affine(T[`mlp.${2 * cfg.layers}.weight`], T[`mlp.${2 * cfg.layers}.bias`], f);
    const c = lin.map((v, i) => v + last[i]);
    const coef = [1];
    for (const row of head.R) { let s = 0; for (let m = 0; m < row.length; m++) s += row[m] * c[m]; coef.push(s); }
    let u = null;
    if (deform && head.warp) {
      const n = cfg.n_ctrl, n3 = n * n * n, raw = affine(T['head_u.weight'], T['head_u.bias'], f);
      u = new Float32Array(n3 * 4);
      for (let a = 0; a < 3; a++) for (let i = 0; i < n3; i++) u[4 * i + a] = cfg.u_scale * raw[a * n3 + i];
    }
    return {coef, u};
  }
  // value = sum_k coef_k (lo_k + q_k (hi_k - lo_k)) = c0 + sum_k w_k q_k (q = the texture's 0..1)
  function nlWeights(head, coef) {
    const w = coef.map((c, k) => c * (head.hi[k] - head.lo[k]));
    return {w, c0: coef.reduce((s, c, k) => s + c * head.lo[k], 0)};
  }

  function sampleIndex(nvox, m = 200000) {
    const step = Math.max(1, Math.floor(nvox / m)), out = new Uint32Array(Math.ceil(nvox / step));
    for (let i = 0, k = 0; i < nvox; i += step, k++) out[k] = i;
    return out;
  }
  function mapValues(chans, idx, head, z) {
    const n = head.n, out = new Float32Array(idx.length);
    const coef = Array.from({length: n}, (_, c) => c === 0 ? 1 : (z[c - 1] || 0) * (head.sd[c - 1] || 0));
    const a = coef.map((x, c) => x * (head.hi[c] - head.lo[c]) / 255);
    const b0 = coef.reduce((s, x, c) => s + x * head.lo[c], 0);
    for (let p = 0; p < idx.length; p++) {
      const i = 4 * idx[p];
      let v = b0;
      for (let c = 0; c < n; c++) v += a[c] * chans[c >> 2][i + (c & 3)];
      out[p] = v;
    }
    return out;
  }
  function countAbove(values, level) { let n = 0; for (let i = 0; i < values.length; i++) if (values[i] >= level) n++; return n; }
  function levelFor(values, count) {               // the level with `count` of these values at or above it
    const s = Float32Array.from(values).sort();
    const k = Math.min(s.length - 1, Math.max(0, s.length - Math.max(1, Math.round(count))));
    return s[k];
  }

  // colours: a perceptual ramp (viridis-like), a diverging one (blue - grey - red), categories (plotstyle.py series, as volume.js MAPCOLORS)
  const VIR = [[68, 1, 84], [72, 40, 120], [62, 73, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37]];
  function lerp(st, t) {
    const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (st.length - 1), i = Math.min(st.length - 2, Math.floor(x)), f = x - i;
    return st[i].map((c, k) => Math.round(c + f * (st[i + 1][k] - c)));
  }
  const ramp = t => lerp(VIR, t);
  const DIV = [[49, 99, 206], [128, 160, 220], [190, 192, 198], [232, 140, 110], [205, 58, 48]];
  const diverging = t => lerp(DIV, t);
  const CAT = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767', '#9c755f', '#bab0ac'];
  const catColor = k => { const h = CAT[((k % CAT.length) + CAT.length) % CAT.length]; return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)); };

  return {decode, robustRange, ticks, bin, blur, inPolygon, selectPolygon, selectBox, count, rowsOf, pathLength, along, resamplePath,
          weights, sampleIndex, mapValues, countAbove, levelFor, ramp, diverging, catColor, CAT, nlTensors, nlDecode, nlWeights};
});
