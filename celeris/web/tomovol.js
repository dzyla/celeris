// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Tomogram view's planes cut in the browser (tomoview.js): the 8-bit view volume (tomoview.view_volume) fetched in z
// bricks of full x and y (/api/project/tomo/brick, raw uint8) and a coarse copy (/tomo/coarse: binned in x, y and z),
// kept in memory and in IndexedDB, and every plane cut here - z, y and x planes with their slab means, oblique planes -
// with the server's arithmetic, so a plane is the same picture as /tomo/slice.png and /tomo/oblique.png (byte for byte
// for z / y / x planes; tests/test_tomovol.py) and picks and clicks land on the same voxels. Over a slow link (VPN, an
// ssh tunnel: 100 - 300 ms a request) a plane is then drawn at once instead of one request per wheel step.
// Pure part (node runs it, no DOM):
//   volume(head)                  V = {nx, ny, nz, planes, n, bricks[n], coarse, id} from /tomo/bricks's answer
//   setBrick(V, i, bytes) / setCoarse(V, bytes)   a brick's / the coarse copy's raw uint8 (z, y, x)
//   plane(V, axis, index, thick)  {data (uint8 w x h), w, h, ext [across, down] in view voxels, full, need [bricks]}:
//                                 slice_u8's picture (rows y, columns x for z; rows z, columns x for y; rows y, columns z
//                                 for x); full = every voxel from the bricks (else coarse rows / the coarse plane); null
//                                 without a coarse copy and the bricks it needs
//   oblique(V, c, M, thick, rect) {data, w, h, full, need}: tomoview.slice_oblique + oblique_u8 at rect's pixels (M: a
//                                 tomoslice.js frame), from the bricks when they hold every plane it reads, else the
//                                 coarse copy; null without either
//   order(V, z, dir, around, ahead)   bricks to fetch for z: nearest first, more of them ahead in the scroll direction
//   percentile(at, n, q)          numpy's percentile (linear) of n sorted values at(k)
// Page part (DOM): CelerisTomoVol.open({head, brickUrl(i), coarseUrl(), key, onChange, onStale, budgetMB}) -> loader
//   {V, want(list), all(onProgress) -> Promise, cancel(), bytesHere(), canvas(p) -> canvas with .ext}
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisTomoVol = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const f32 = Math.fround;

  function volume(head) {
    const [nz, ny, nx] = head.shape, c = head.coarse || {};
    return {nx, ny, nz, planes: head.planes, n: head.n, id: head.id, bricks: new Array(head.n).fill(null), coarse: null,
      cshape: c.shape || null, cbin: c.bin || 1};
  }
  function setBrick(V, i, bytes) {
    const z0 = i * V.planes, z1 = Math.min(V.nz, z0 + V.planes), want = (z1 - z0) * V.ny * V.nx;
    const a = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (a.length !== want) throw new Error(`brick ${i}: ${a.length} bytes, ${want} expected`);
    V.bricks[i] = a;
  }
  function setCoarse(V, bytes) {
    const [cz, cy, cx] = V.cshape, a = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (a.length !== cz * cy * cx) throw new Error(`coarse copy: ${a.length} bytes, ${cz * cy * cx} expected`);
    V.coarse = {nz: cz, ny: cy, nx: cx, f: V.cbin, data: a};
  }
  // plane z of the bricks: [array, offset] or null
  function at(V, z) {
    const b = V.bricks[(z / V.planes) | 0];
    return b ? [b, (z % V.planes) * V.ny * V.nx] : null;
  }
  const brickOf = (V, z) => (z / V.planes) | 0;

  // numpy.percentile(values, q) (method linear) of n ascending values at(k): numpy's virtual index, float32
  // difference and float64 interpolation (_lerp), so the stretch is the server's to the last bit
  function percentile(at, n, q) {
    const vi = (n - 1) * (q / 100);                  // (numpy linear: (n - 1) q)
    if (vi >= n - 1) return at(n - 1);                 // (numpy: both neighbours the last value)
    if (vi < 0) return at(0);
    const p = Math.floor(vi), g = vi - p;
    const a = at(p), b = at(p + 1), d = f32(b - a);
    return g >= 0.5 ? b - d * (1 - g) : a + d * g;
  }

  // a picture from integer slab sums (every pixel the sum of cnt uint8 values): the float32 mean, its 0.5 / 99.5
  // percentiles, (mean - lo) / max(hi - lo, 1e-6) * 255 clipped and truncated - tomoview.slice_u8
  function stretchSums(sum, cnt) {
    const n = sum.length;
    let top = 0;
    for (let i = 0; i < n; i++) if (sum[i] > top) top = sum[i];
    const hist = new Uint32Array(top + 1);
    for (let i = 0; i < n; i++) hist[sum[i]]++;
    const cum = new Float64Array(top + 2);              // cum[s]: values below sum s
    for (let s = 0; s <= top; s++) cum[s + 1] = cum[s] + hist[s];
    const kth = k => {                                  // the k-th smallest sum (binary search over cum)
      let lo = 0, hi = top;
      while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m + 1] > k) hi = m; else lo = m + 1; }
      return lo;
    };
    const val = s => f32(s / cnt);
    const lo = percentile(k => val(kth(k)), n, 0.5), hi = percentile(k => val(kth(k)), n, 99.5);
    const d = Math.max(hi - lo, 1e-6), lut = new Uint8Array(top + 1);
    for (let s = 0; s <= top; s++) { const x = (val(s) - lo) / d * 255; lut[s] = x <= 0 ? 0 : x >= 255 ? 255 : x | 0; }
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = lut[sum[i]];
    return out;
  }

  // the coarse copy's plane (its own grid, drawn over ext view voxels): slab of round(thick / f) coarse planes
  function coarsePlane(V, axis, index, thick) {
    const C = V.coarse; if (!C) return null;
    const f = C.f, tc = Math.max(1, Math.round(thick / f)), h = tc >> 1, d = C.data;
    const ax = {z: 0, y: 1, x: 2}[axis], nC = [C.nz, C.ny, C.nx][ax];
    const j = Math.min(nC - 1, Math.max(0, Math.floor(index / f))), j0 = Math.max(0, j - h), j1 = Math.min(nC - 1, j + h), cnt = j1 - j0 + 1;
    let w, ht, sum;
    if (axis === 'z') {
      w = C.nx; ht = C.ny; sum = new Uint32Array(w * ht);
      for (let z = j0; z <= j1; z++) { const o = z * C.ny * C.nx; for (let i = 0; i < w * ht; i++) sum[i] += d[o + i]; }
    } else if (axis === 'y') {
      w = C.nx; ht = C.nz; sum = new Uint32Array(w * ht);
      for (let z = 0; z < C.nz; z++) for (let y = j0; y <= j1; y++) { const o = (z * C.ny + y) * C.nx; for (let x = 0; x < w; x++) sum[z * w + x] += d[o + x]; }
    } else {
      w = C.nz; ht = C.ny; sum = new Uint32Array(w * ht);
      for (let z = 0; z < C.nz; z++) for (let y = 0; y < C.ny; y++) { const o = (z * C.ny + y) * C.nx; for (let x = j0; x <= j1; x++) sum[y * w + z] += d[o + x]; }
    }
    return {data: stretchSums(sum, cnt), w, h: ht, ext: [w * f, ht * f], full: false};
  }
  // a coarse voxel for a view voxel (nearest; the remainder past the binned extent takes the last one)
  function coarseAt(C, z, y, x) {
    const f = C.f;
    return C.data[(Math.min(C.nz - 1, (z / f) | 0) * C.ny + Math.min(C.ny - 1, (y / f) | 0)) * C.nx + Math.min(C.nx - 1, (x / f) | 0)];
  }

  function plane(V, axis, index, thick) {
    const ax = {z: 0, y: 1, x: 2}[axis], n = [V.nz, V.ny, V.nx][ax];
    index = Math.min(Math.max(Math.round(index), 0), n - 1);
    const h = Math.max(0, (thick | 0) >> 1), i0 = Math.max(0, index - h), i1 = Math.min(n, index + h + 1) - 1, cnt = i1 - i0 + 1;
    const {nx, ny, nz} = V, P = nx * ny;
    const need = [];
    if (axis === 'z') {
      for (let z = i0; z <= i1; z++) { const b = brickOf(V, z); if (!V.bricks[b] && !need.includes(b)) need.push(b); }
      if (need.length) { const c = coarsePlane(V, axis, index, thick); return c ? Object.assign(c, {need}) : null; }
      const sum = new Uint32Array(P);
      for (let z = i0; z <= i1; z++) { const [a, o] = at(V, z); for (let i = 0; i < P; i++) sum[i] += a[o + i]; }
      return {data: stretchSums(sum, cnt), w: nx, h: ny, ext: [nx, ny], full: true, need};
    }
    for (let b = 0; b < V.n; b++) if (!V.bricks[b]) need.push(b);
    if (need.length === V.n) { const c = coarsePlane(V, axis, index, thick); return c ? Object.assign(c, {need}) : null; }
    if (need.length && !V.coarse) return null;
    const C = V.coarse, mid = index;
    if (axis === 'y') {                               // rows z, columns x
      const sum = new Uint32Array(nz * nx);
      for (let z = 0; z < nz; z++) {
        const p = at(V, z), r = z * nx;
        if (p) { const [a, o] = p; for (let y = i0; y <= i1; y++) { const q = o + y * nx; for (let x = 0; x < nx; x++) sum[r + x] += a[q + x]; } }
        else for (let x = 0; x < nx; x++) sum[r + x] = cnt * coarseAt(C, z, mid, x);
      }
      return {data: stretchSums(sum, cnt), w: nx, h: nz, ext: [nx, nz], full: !need.length, need};
    }
    const sum = new Uint32Array(ny * nz);             // x: rows y, columns z
    for (let z = 0; z < nz; z++) {
      const p = at(V, z);
      if (p) { const [a, o] = p; for (let y = 0; y < ny; y++) { const q = o + y * nx; let s = 0; for (let x = i0; x <= i1; x++) s += a[q + x]; sum[y * nz + z] = s; } }
      else for (let y = 0; y < ny; y++) sum[y * nz + z] = cnt * coarseAt(C, z, y, mid);
    }
    return {data: stretchSums(sum, cnt), w: nz, h: ny, ext: [nz, ny], full: !need.length, need};
  }

  // every brick a full plane reads is here (plane(...).full without cutting it)
  function planeReady(V, axis, index, thick) {
    if (axis !== 'z') return V.bricks.every(Boolean);
    const h = Math.max(0, (thick | 0) >> 1), i = Math.min(Math.max(Math.round(index), 0), V.nz - 1);
    for (let b = brickOf(V, Math.max(0, i - h)); b <= brickOf(V, Math.min(V.nz - 1, i + h)); b++) if (!V.bricks[b]) return false;
    return true;
  }
  // a server picture's answer (w: the plane it was asked for) over the picture shown (img) while the view wants cur:
  // taken when it is the plane wanted now and not already shown at full quality, or when the picture shown is itself
  // of an older plane than w (a late answer never replaces a newer picture). Planes: {key, gen}, pictures: {key, gen, q}
  function accept(img, w, cur) {
    if (!cur || !w) return false;
    if (w.key === cur.key) return !(img && img.key === w.key && img.q > 2);
    return !img || (img.key !== cur.key && (img.gen || 0) < (w.gen || 0));
  }

  // ---- oblique planes (tomoview.slice_oblique): trilinear as scipy map_coordinates order 1, mode nearest
  const OBLIQUE_PLANES = 9;
  function linspace(a, b, k) {                       // numpy.linspace(a, b, k)
    if (k === 1) return [a];
    const step = (b - a) / (k - 1), out = [];
    for (let i = 0; i < k; i++) out.push(i * step + a);
    out[k - 1] = b;
    return out;
  }
  // the volume as a sampler: s(z, y, x) at integer voxels (clamped), from the bricks (planes[z] = [array, offset])
  function sampler(V, coarse) {
    if (coarse) {
      const C = V.coarse, d = C.data;
      return {nz: C.nz, ny: C.ny, nx: C.nx, get: (z, y, x) => d[(z * C.ny + y) * C.nx + x]};
    }
    const arr = new Array(V.nz), off = new Int32Array(V.nz), ny = V.ny, nx = V.nx;
    for (let z = 0; z < V.nz; z++) { const p = at(V, z); if (p) { arr[z] = p[0]; off[z] = p[1]; } }
    return {nz: V.nz, ny, nx, get: (z, y, x) => arr[z][off[z] + y * nx + x]};
  }
  function trilinear(S, cz, cy, cx) {
    const cl = (i, n) => i < 0 ? 0 : i >= n ? n - 1 : i;
    const z0 = Math.floor(cz), y0 = Math.floor(cy), x0 = Math.floor(cx);
    const tz = cz - z0, ty = cy - y0, tx = cx - x0;
    const wz = [1 - tz, tz], wy = [1 - ty, ty], wx = [1 - tx, tx];
    const zi = [cl(z0, S.nz), cl(z0 + 1, S.nz)], yi = [cl(y0, S.ny), cl(y0 + 1, S.ny)], xi = [cl(x0, S.nx), cl(x0 + 1, S.nx)];
    let t = 0;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++) {
      let coeff = S.get(zi[a], yi[b], xi[c]);
      coeff *= wz[a]; coeff *= wy[b]; coeff *= wx[c];
      t += coeff;
    }
    return t;
  }
  // the z range (view voxels) the oblique picture reads
  function obliqueZ(V, c, M, thick, rect) {
    const t = Math.max(1, thick | 0), e = (t - 1) / 2;
    let lo = Infinity, hi = -Infinity;
    for (const a of [rect.a0, rect.a0 + rect.step * (rect.w - 1)]) for (const b of [rect.b0, rect.b0 + rect.step * (rect.h - 1)]) for (const d of [-e, e]) {
      const z = c[2] + M.u[2] * a + M.v[2] * b + M.n[2] * d; lo = Math.min(lo, z); hi = Math.max(hi, z);
    }
    return [Math.max(0, Math.floor(lo) - 1), Math.min(V.nz - 1, Math.ceil(hi) + 1)];
  }
  function oblique(V, c, M, thick, rect) {
    const [zl, zh] = obliqueZ(V, c, M, thick, rect), need = [];
    for (let b = brickOf(V, zl); b <= brickOf(V, zh); b++) if (!V.bricks[b]) need.push(b);
    const coarse = need.length > 0;
    if (coarse && !V.coarse) return null;
    const S = sampler(V, coarse), f = coarse ? V.coarse.f : 1, sh = (f - 1) / 2;
    const w = rect.w | 0, h = rect.h | 0, step = +rect.step, t = Math.max(1, thick | 0), k = Math.min(t, OBLIQUE_PLANES);
    const offs = k > 1 ? linspace(-(t - 1) / 2, (t - 1) / 2, k) : [0];
    const topZ = V.nz - 1, topY = V.ny - 1, topX = V.nx - 1, E = 1e-3;
    const acc = new Float32Array(w * h), cnt = new Float32Array(w * h);
    const u = M.u, v = M.v, nn = M.n;
    for (let j = 0; j < h; j++) {
      const b = +rect.b0 + step * j;
      for (let i = 0; i < w; i++) {
        const a = +rect.a0 + step * i;
        // (c + u a) + v b, as numpy's broadcast sum
        const X0 = c[0] + u[0] * a + v[0] * b, X1 = c[1] + u[1] * a + v[1] * b, X2 = c[2] + u[2] * a + v[2] * b;
        const p = j * w + i;
        for (const d of offs) {
          const pz = d ? X2 + nn[2] * d : X2, py = d ? X1 + nn[1] * d : X1, px = d ? X0 + nn[0] * d : X0;
          if (!(pz > -E && pz < topZ + E && py > -E && py < topY + E && px > -E && px < topX + E)) continue;
          const s = coarse ? trilinear(S, (pz - sh) / f, (py - sh) / f, (px - sh) / f) : trilinear(S, pz, py, px);
          acc[p] = f32(acc[p] + f32(s)); cnt[p] += 1;
        }
      }
    }
    // oblique_u8: NaN outside; the 0.5 / 99.5 percentiles of every k-th pixel inside
    const vals = [];
    for (let p = 0; p < w * h; p++) if (cnt[p] > 0) vals.push(f32(acc[p] / cnt[p]));
    const out = new Uint8Array(w * h);
    if (!vals.length) return {data: out, w, h, full: !coarse, need};
    const kk = Math.max(1, Math.floor(vals.length / 250000)), smp = [];
    for (let i = 0; i < vals.length; i += kk) smp.push(vals[i]);
    const sorted = Float32Array.from(smp).sort();
    const lo = percentile(q => sorted[q], sorted.length, 0.5), hi = percentile(q => sorted[q], sorted.length, 99.5);
    const dd = Math.max(hi - lo, 1e-6);
    for (let p = 0; p < w * h; p++) {
      if (!(cnt[p] > 0)) continue;
      const x = (f32(acc[p] / cnt[p]) - lo) / dd * 255;
      out[p] = x <= 0 ? 0 : x >= 255 ? 255 : x | 0;
    }
    return {data: out, w, h, full: !coarse, need};
  }

  // bricks to fetch for plane z: the one holding it, then the nearest, `ahead` more in the scroll direction dir (+1 / -1)
  function order(V, z, dir = 0, around = 2, ahead = 4) {
    const b = brickOf(V, Math.min(V.nz - 1, Math.max(0, Math.round(z)))), out = [];
    const lo = Math.max(0, b - (dir < 0 ? ahead : around)), hi = Math.min(V.n - 1, b + (dir > 0 ? ahead : around));
    for (let i = lo; i <= hi; i++) out.push(i);
    // nearest first; ahead of the scroll counts half its distance
    return out.sort((p, q) => {
      const dp = Math.abs(p - b) * (dir && Math.sign(p - b) === dir ? 0.5 : 1), dq = Math.abs(q - b) * (dir && Math.sign(q - b) === dir ? 0.5 : 1);
      return dp - dq || (dir ? (q - p) * dir : p - q);   // (a tie: the one ahead)
    });
  }

  const pure = {volume, setBrick, setCoarse, plane, planeReady, accept, oblique, obliqueZ, order, percentile, stretchSums, brickOf};
  if (typeof document === 'undefined') return pure;

  // ------------------------------------------------------------------ the page: fetching, IndexedDB, canvases
  const IDB_NAME = 'celeris-tomo-bricks', IDB_CAP = 2048 * 1024 * 1024;     // at most this many bytes of bricks kept
  let dbp = null;
  function db() {
    if (dbp) return dbp;
    dbp = new Promise(res => {
      try {
        if (!window.indexedDB) return res(null);
        const rq = indexedDB.open(IDB_NAME, 1);
        rq.onupgradeneeded = () => { const d = rq.result; d.createObjectStore('data'); d.createObjectStore('meta', {keyPath: 'k'}).createIndex('t', 't'); };
        rq.onsuccess = () => res(rq.result);
        rq.onerror = () => res(null);
        rq.onblocked = () => res(null);
      } catch (e) { res(null); }
    });
    return dbp;
  }
  const done = rq => new Promise(res => { rq.onsuccess = () => res(rq.result); rq.onerror = () => res(null); });
  async function idbGet(k) {
    try {
      const d = await db(); if (!d) return null;
      const tx = d.transaction(['data', 'meta'], 'readwrite');
      const buf = await done(tx.objectStore('data').get(k));
      if (buf) tx.objectStore('meta').put({k, n: buf.byteLength, t: Date.now()});
      return buf || null;
    } catch (e) { return null; }
  }
  let idbTotal = null;
  async function idbPut(k, buf) {
    try {
      const d = await db(); if (!d) return;
      if (idbTotal == null) {                          // (the sizes, once a page)
        idbTotal = 0;
        const all = await done(d.transaction('meta').objectStore('meta').getAll());
        for (const m of all || []) idbTotal += m.n;
      }
      const tx = d.transaction(['data', 'meta'], 'readwrite'), meta = tx.objectStore('meta');
      const ok = new Promise(res => { tx.oncomplete = () => res(true); tx.onabort = tx.onerror = () => res(false); });
      const old = await done(meta.get(k));          // (an overwrite replaces its old size)
      tx.objectStore('data').put(buf, k); meta.put({k, n: buf.byteLength, t: Date.now()});
      if (await ok) idbTotal += buf.byteLength - (old ? old.n : 0);     // (an aborted put - quota - adds nothing)
      if (idbTotal > IDB_CAP) await idbEvict(d, IDB_CAP * 0.85);
    } catch (e) { /* a cache only */ }
  }
  async function idbEvict(d, keep) {                 // least recently used first
    try {
      const tx = d.transaction(['data', 'meta'], 'readwrite'), meta = tx.objectStore('meta'), data = tx.objectStore('data');
      await new Promise(res => {
        const cur = meta.index('t').openCursor();
        cur.onsuccess = () => {
          const c = cur.result;
          if (!c || idbTotal <= keep) return res();
          idbTotal -= c.value.n; data.delete(c.value.k); c.delete(); c.continue();
        };
        cur.onerror = () => res();
      });
    } catch (e) { /* a cache only */ }
  }
  // the whole cache removed (the page's Log out: nothing of the project stays in this browser)
  async function clear() {
    try {
      if (dbp) { const d = await dbp; if (d) d.close(); }
      dbp = null; idbTotal = null;
      if (!window.indexedDB) return;
      await new Promise(res => { const rq = indexedDB.deleteDatabase(IDB_NAME); rq.onsuccess = rq.onerror = rq.onblocked = () => res(); });
    } catch (e) { /* a cache only */ }
  }
  async function idbDropOthers(prefix, keepId) {     // this tomogram's bricks of an older identity
    try {
      const d = await db(); if (!d) return;
      const tx = d.transaction(['data', 'meta'], 'readwrite'), meta = tx.objectStore('meta'), data = tx.objectStore('data');
      const cur = meta.openCursor(IDBKeyRange.bound(prefix + '|', prefix + '|￿'));
      cur.onsuccess = () => {
        const c = cur.result; if (!c) return;
        if (!c.value.k.startsWith(prefix + '|' + keepId + '|')) { if (idbTotal != null) idbTotal -= c.value.n; data.delete(c.value.k); c.delete(); }
        c.continue();
      };
    } catch (e) { /* a cache only */ }
  }

  // the browser's memory for one tomogram's bricks: a quarter of navigator.deviceMemory (Chrome; capped there at 8 GB)
  // up to 2 GB, else 1 GB
  function budgetMB() {
    const dm = navigator.deviceMemory;
    return dm ? Math.min(2048, Math.max(256, dm * 1024 / 4)) : 1024;
  }

  function canvas(p) {
    const cv = document.createElement('canvas');
    cv.width = p.w; cv.height = p.h;
    const g = cv.getContext('2d'), im = g.createImageData(p.w, p.h), d = im.data, s = p.data;
    for (let i = 0, j = 0; i < s.length; i++, j += 4) { const v = s[i]; d[j] = v; d[j + 1] = v; d[j + 2] = v; d[j + 3] = 255; }
    g.putImageData(im, 0, 0);
    cv.ext = p.ext || [p.w, p.h];
    cv.full = !!p.full;
    return cv;
  }

  // o: {head, brickUrl(i), coarseUrl(), key: 'project|job|ts|denoised', onChange(what), onStale(), budgetMB}
  function open(o) {
    const V = volume(o.head), key = o.key + '|' + V.id, budget = (o.budgetMB || budgetMB()) * 1024 * 1024;
    // 2 bricks at a time: on a thin link a brick for a plane left behind holds the line for the next one wanted
    const L = {V, budget, inflight: new Map(), queue: [], max: 2, loadAll: false, cancelled: false, dead: false, ready: false,
      used: new Map(), fetched: 0, fromCache: 0, errors: 0};
    idbDropOthers(o.key, V.id);
    const stale = () => { if (!L.dead) { L.dead = true; if (o.onStale) o.onStale(); } };
    const get = async (url, k, n) => {             // IndexedDB, else the network (and kept in IndexedDB)
      const hit = await idbGet(k);
      if (hit && hit.byteLength === n) { L.fromCache += n; return hit; }
      const r = await fetch(url, {credentials: 'same-origin'});
      if (r.status === 409 && !r.headers.get('X-Celeris-Project-Closed')) { stale(); throw new Error('the tomogram was made again'); }
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      const buf = await r.arrayBuffer();
      if (buf.byteLength !== n) throw new Error(`${buf.byteLength} bytes, ${n} expected`);
      L.fetched += n;
      idbPut(k, buf);
      return buf;
    };
    const brickBytes = i => (Math.min(V.nz, (i + 1) * V.planes) - i * V.planes) * V.ny * V.nx;
    const memBytes = () => V.bricks.reduce((s, b) => s + (b ? b.length : 0), 0);
    const evict = keep => {                          // least recently used bricks out (not those wanted now)
      if (L.loadAll) return;
      let m = memBytes();
      const ids = [...L.used.entries()].sort((a, b) => a[1] - b[1]).map(x => x[0]);
      for (const i of ids) { if (m <= budget) break; if (keep.has(i) || !V.bricks[i]) continue; m -= V.bricks[i].length; V.bricks[i] = null; L.used.delete(i); }
    };
    // a brick that fails is asked for again up to TRIES times, a second, then 2, 4 s later (a dashboard restarting,
    // a dropped connection); after that it is left out (L.failed) and Load all ends with an error
    const TRIES = 4;
    // (L.wanted: the bricks the view asked for last - a retry is queued only while it is still wanted or Load all runs;
    // a brick given up (L.failed, with its time) is tried again when wanted RETRY_AFTER_MS later)
    const RETRY_AFTER_MS = 30000;
    L.tries = new Map(); L.failed = new Map(); L.retrying = new Set(); L.lastError = ''; L.wanted = new Set();
    const pump = () => {
      while (!L.dead && L.ready && L.inflight.size < L.max && L.queue.length) {
        const i = L.queue.shift();
        if (V.bricks[i] || L.inflight.has(i) || L.failed.has(i)) continue;
        const p = get(o.brickUrl(i), key + '|' + i, brickBytes(i)).then(buf => {
          if (L.dead) return;
          setBrick(V, i, buf); L.used.set(i, performance.now()); L.tries.delete(i);
          if (o.onChange) o.onChange({brick: i});
        }).catch(e => {
          L.errors++; L.lastError = e && e.message || 'failed';
          const n = (L.tries.get(i) || 0) + 1; L.tries.set(i, n);
          if (L.dead) return;
          if (n >= TRIES) { L.failed.set(i, performance.now()); L.tries.delete(i); if (o.onChange) o.onChange({failed: i}); return; }
          L.retrying.add(i);
          setTimeout(() => {
            L.retrying.delete(i);
            const still = L.loadAll ? !L.cancelled : L.wanted.has(i);     // (not after Cancel, nor once the view moved on)
            if (!L.dead && still && !V.bricks[i] && !L.queue.includes(i)) { L.queue.unshift(i); pump(); }
            else L.tries.delete(i);
          }, 1000 * 2 ** (n - 1));
        }).finally(() => { L.inflight.delete(i); pump(); });
        L.inflight.set(i, p);
      }
    };
    L.coarse = get(o.coarseUrl(), key + '|c', V.cshape[0] * V.cshape[1] * V.cshape[2]).then(buf => {
      if (L.dead) return; setCoarse(V, buf); if (o.onChange) o.onChange({coarse: true});
    }).catch(() => {}).finally(() => { L.ready = true; pump(); });     // (bricks after the coarse copy: it shows every plane)
    L.want = list => {                                // these bricks first (in this order); the rest of the queue after
      if (L.dead) return;
      const now = performance.now();
      list.forEach(i => { if (V.bricks[i]) L.used.set(i, now); });
      L.wanted = new Set(list);
      list.forEach(i => { if (L.failed.has(i) && now - L.failed.get(i) > RETRY_AFTER_MS) L.failed.delete(i); });
      const ask = list.filter(i => !V.bricks[i] && !L.inflight.has(i) && !L.failed.has(i) && !L.retrying.has(i));
      L.queue = ask.concat(L.loadAll ? L.queue.filter(i => !ask.includes(i)) : []);
      evict(new Set(list));
      pump();
    };
    L.all = onProgress => {                           // every brick (Load all): resolves true when all are here, false
      L.loadAll = true; L.cancelled = false; L.failed.clear(); L.tries.clear();      // when cancelled or a brick failed
      const missing = [];
      for (let i = 0; i < V.n; i++) if (!V.bricks[i]) missing.push(i);
      L.queue = L.queue.filter(i => !missing.includes(i)).concat(missing);
      pump();
      return new Promise(res => {
        const tick = () => {
          const have = V.bricks.filter(Boolean).length;
          if (onProgress) onProgress(have, V.n, L.fetched);
          if (L.dead || L.cancelled || have === V.n) return res(have === V.n);
          if (L.failed.size && !L.inflight.size && !L.queue.length && !L.retrying.size) { L.loadAll = false; return res(false); }   // (given up)
          setTimeout(tick, 200);
        };
        tick();
      });
    };
    L.cancel = () => { L.cancelled = true; L.loadAll = false; L.queue = []; };
    L.close = () => { L.dead = true; L.queue = []; };
    L.complete = () => V.bricks.every(Boolean);
    L.bytesHere = memBytes;
    return L;
  }

  return Object.assign({}, pure, {open, canvas, budgetMB, clear});
});
