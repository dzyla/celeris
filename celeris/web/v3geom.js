// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The 3D viewer tools' arithmetic (web/v3tools.js), with no DOM and no GL so node runs it too (tests/test_v3geom.py):
//   voxToBox(vox, head) / boxToVox(p, head)    a map file's voxel (x, y, z; voxel i at i) <-> the viewer's box units (the
//                                              shown cube centred on 0, its longest side 1: volume.js's ext); head: the
//                                              payload's header (shape, crop_start / crop_size in file voxels, z y x)
//   project(cam, p, rect)                      a box point -> CSS px on the canvas (rect {x, y, w, h}: the canvas, or a
//                                              side-by-side tile), its depth, in front or not; cam = viewer.camera()
//   distance(a, b) / angle(a, b, c)            Å between two points in Å, the angle at b in degrees
//   histogram(bytes, stride, chan)             counts of the 8-bit values (256 bins)
//   levelForVolume(hist, head, volumeA3)       the level whose voxels at or above it make that volume (head.apix: Å per
//                                              shown voxel)
//   maskStyle(o, base)                         the solvent mask's look parsed: {level 0.01-0.99, color '#rrggbb', style
//                                              'shell' | 'outline' | 'surface', opacity 0-1}; bad or missing fields
//                                              keep base's (default: volume.js MASK_DEFAULT, the shell as it was)
//   maskVolume(hist, level, apix)              Å^3 inside the mask at a level (0..1) from its bytes' histogram (bins
//                                              spread evenly over [b, b + 1), as levelForVolume); apix: Å per shown voxel
//   maskRange(hist)                            the levels a mask can show: {lo, hi} (0.01 - 0.99; the drawn field is
//                                              trilinear between bytes, so it takes every value from its lowest to its
//                                              highest byte), {min, max} its byte range / 255, hard: only two values
//                                              (a 0 / 1 mask: its enclosed volume is the same at every level)
//   maskFitLevel(level, range)                 a level fitted to a mask: kept inside its range, else 0.5 when 0.5 is
//                                              inside, else the middle of the range
//   sigmaLevels(head)                          1 / 3 / 5 sigma of the box corners' noise (head.noise, else from the
//                                              payload's 3σ / 5σ levels), [] for a masked map (no noise there)
//   rockAngle(t, amp, speed)                   a rock's angle at t s: amp sin(...), peak angular speed `speed` (deg/s)
//   videoSize(w, h, longEdge)                  even width and height with that long edge, the view's aspect
//   webm(frames, {width, height, codec})       a WebM file (Uint8Array) of encoded frames [{data, key, ts (ms)}] (WebCodecs)
//   traceBadge(clock, phase, n, target, now)   the path tracer's progress badge (Studio): {spin, text} for a phase
//                                              ('prep', 'trace', 'export-prep', 'export'), n of target samples, now in ms;
//                                              clock {} kept by the caller between calls; secs(ms) -> '12 s' / '1 min 05 s'
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisV3Geom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const extOf = sh => { const m = Math.max(...sh); return [sh[2] / m, sh[1] / m, sh[0] / m]; };
  const cropOf = h => [h.crop_start || [0, 0, 0], h.crop_size || [h.crop, h.crop, h.crop]];

  function voxToBox(vox, head) {
    const [cs, cz] = cropOf(head), e = extOf(head.shape);
    return [0, 1, 2].map(k => ((vox[k] + 0.5 - cs[2 - k]) / cz[2 - k] - 0.5) * e[k]);
  }
  function boxToVox(p, head) {
    const [cs, cz] = cropOf(head), e = extOf(head.shape);
    return [0, 1, 2].map(k => cs[2 - k] + (p[k] / e[k] + 0.5) * cz[2 - k] - 0.5);
  }
  // volume.js's camera: the eye at ctr + R (-pan, dist), a ray through screen (u x aspect, v, -focal) in camera axes (focal: 1.8 unless the view's fov changed);
  // R column-major (rot[3j + i] = R_ij), so camera coordinates of p are R^T (p - eye)
  function project(cam, p, rect) {
    const R = cam.rot, d = [p[0] - cam.ctr[0], p[1] - cam.ctr[1], p[2] - cam.ctr[2]];
    const c = [0, 1, 2].map(j => R[3 * j] * d[0] + R[3 * j + 1] * d[1] + R[3 * j + 2] * d[2]);
    c[0] += cam.pan[0]; c[1] += cam.pan[1]; c[2] -= cam.dist;
    const z = -c[2], a = rect.w / Math.max(rect.h, 1e-9);
    if (z <= 1e-6) return {x: NaN, y: NaN, z, front: false};
    const F = cam.focal || 1.8, u = F * c[0] / (z * a), v = F * c[1] / z;
    return {x: rect.x + (u + 1) / 2 * rect.w, y: rect.y + (1 - v) / 2 * rect.h, z, front: true};
  }
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  function angle(a, b, c) {
    const u = [a[0] - b[0], a[1] - b[1], a[2] - b[2]], w = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    const nu = Math.hypot(...u), nw = Math.hypot(...w);
    if (!nu || !nw) return NaN;
    const cs = (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / (nu * nw);
    return Math.acos(Math.min(1, Math.max(-1, cs))) * 180 / Math.PI;
  }
  function histogram(bytes, stride = 1, chan = 0) {
    const h = new Array(256).fill(0);
    for (let i = chan; i < bytes.length; i += stride) h[bytes[i]]++;
    return h;
  }
  const byteToLevel = (b, head) => head.min + b / 255 * (head.max - head.min);
  function levelForVolume(hist, head, volumeA3) {
    const want = volumeA3 / Math.pow(head.apix, 3);
    let s = 0;
    for (let b = 255; b >= 1; b--) {
      const s2 = s + hist[b];
      if (s2 >= want) {                          // between bytes b and b + 1: the fraction of bin b that is needed
        const f = hist[b] ? (want - s) / hist[b] : 0;
        return byteToLevel(b + 1 - f, head);
      }
      s = s2;
    }
    return null;                                 // more than all the voxels above the lowest value: not in this box
  }
  const MASK_STYLES = ['shell', 'outline', 'surface'];
  const MASK_DEFAULT = Object.freeze({level: 0.5, color: '#ffc759', style: 'shell', opacity: 0.5});
  function maskStyle(o, base) {
    const b = base || MASK_DEFAULT, x = o || {};
    const num = (v, d) => (v === '' || v == null || typeof v === 'boolean' || !isFinite(+v) ? d : +v);
    const col = String(x.color == null ? '' : x.color).trim();
    return {level: Math.min(0.99, Math.max(0.01, num(x.level, b.level))),
            color: /^#[0-9a-f]{6}$/i.test(col) ? col.toLowerCase() : /^#[0-9a-f]{3}$/i.test(col) ? ('#' + [1, 2, 3].map(i => col[i] + col[i]).join('')).toLowerCase() : b.color,
            style: MASK_STYLES.includes(String(x.style).toLowerCase()) ? String(x.style).toLowerCase() : b.style,
            opacity: Math.min(1, Math.max(0, num(x.opacity, b.opacity)))};
  }
  function maskVolume(hist, level, apix) {
    const v = Math.min(255, Math.max(0, level * 255)), k = Math.min(255, Math.floor(v));
    let n = (hist[k] || 0) * (k + 1 - v);
    for (let b = k + 1; b < 256; b++) n += hist[b] || 0;
    return n * Math.pow(apix, 3);
  }
  function maskRange(hist) {
    let a = 0, b = 255, n = 0;
    while (a < 255 && !hist[a]) a++;
    while (b > 0 && !hist[b]) b--;
    for (let i = 0; i < 256; i++) if (hist[i]) n++;
    const c = x => Math.min(0.99, Math.max(0.01, x));
    const lo = c(Math.ceil(a / 255 * 100) / 100), hi = Math.max(lo, c(Math.floor(b / 255 * 100) / 100));
    return {lo, hi, min: a / 255, max: b / 255, hard: n <= 2};
  }
  function maskFitLevel(level, r) {
    if (level >= r.lo && level <= r.hi) return level;
    return r.lo <= 0.5 && 0.5 <= r.hi ? 0.5 : Math.round((r.lo + r.hi) * 50) / 100;
  }
  function sigmaLevels(head) {
    let mu, sd;
    if (head.noise && head.noise.sd > 0) { mu = head.noise.mean; sd = head.noise.sd; }
    else {
      const L = head.levels || {};
      if (L['3σ'] == null || L['5σ'] == null) return [];
      sd = (L['5σ'] - L['3σ']) / 2; mu = L['3σ'] - 3 * sd;
      if (!(sd > 0)) return [];
    }
    return [1, 3, 5].map(k => ({label: k + 'σ', v: mu + k * sd}));
  }
  const rockAngle = (t, amp, speed) => amp * Math.sin(t * speed / Math.max(amp, 1e-9));
  function videoSize(w, h, longEdge) {
    const k = longEdge / Math.max(w, h, 1), ev = x => Math.max(2, 2 * Math.round(x * k / 2));
    return [ev(w), ev(h)];
  }

  // ---- WebM (Matroska): EBML elements, sizes as 8-byte vints, one video track, a cluster per key frame
  function ebml(id, body) {                     // id: the element ID's bytes; body: Uint8Array
    const out = new Uint8Array(id.length + 8 + body.length);
    out.set(id, 0);
    let n = body.length;
    out[id.length] = 0x01;
    for (let i = 7; i >= 1; i--) { out[id.length + i] = n % 256; n = Math.floor(n / 256); }
    out.set(body, id.length + 8);
    return out;
  }
  const cat = parts => { const n = parts.reduce((a, p) => a + p.length, 0), o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o; };
  const uint = v => { const b = []; do { b.unshift(v % 256); v = Math.floor(v / 256); } while (v > 0); return new Uint8Array(b); };
  const str = s => new TextEncoder().encode(s);
  const f64 = v => { const b = new Uint8Array(8); new DataView(b.buffer).setFloat64(0, v, false); return b; };
  const ID = {EBML: [0x1A, 0x45, 0xDF, 0xA3], Segment: [0x18, 0x53, 0x80, 0x67], Info: [0x15, 0x49, 0xA9, 0x66], Tracks: [0x16, 0x54, 0xAE, 0x6B],
              Cluster: [0x1F, 0x43, 0xB6, 0x75]};
  function webm(frames, {width, height, codec = 'vp8', fps = 30}) {
    const el = (id, body) => ebml(id, body);
    const head = el(ID.EBML, cat([el([0x42, 0x86], uint(1)), el([0x42, 0xF7], uint(1)), el([0x42, 0xF2], uint(4)), el([0x42, 0xF3], uint(8)),
      el([0x42, 0x82], str('webm')), el([0x42, 0x87], uint(2)), el([0x42, 0x85], uint(2))]));
    const last = frames.length ? frames[frames.length - 1].ts : 0;
    const info = el(ID.Info, cat([el([0x2A, 0xD7, 0xB1], uint(1000000)), el([0x4D, 0x80], str('Celeris')), el([0x57, 0x41], str('Celeris')),
      el([0x44, 0x89], f64(last + 1000 / fps))]));
    const video = el([0xE0], cat([el([0xB0], uint(width)), el([0xBA], uint(height))]));
    const tracks = el(ID.Tracks, el([0xAE], cat([el([0xD7], uint(1)), el([0x73, 0xC5], uint(1)), el([0x83], uint(1)), el([0x9C], uint(0)),
      el([0x86], str(codec === 'vp9' ? 'V_VP9' : 'V_VP8')), el([0x23, 0xE3, 0x83], uint(Math.round(1e9 / fps))), video])));
    const clusters = [];
    let cur = null, t0 = 0;
    const close = () => { if (cur) clusters.push(el(ID.Cluster, cat(cur))); cur = null; };
    for (const f of frames) {
      const ts = Math.round(f.ts);
      if (!cur || f.key || ts - t0 > 30000) { close(); t0 = ts; cur = [el([0xE7], uint(ts))]; }
      const rel = ts - t0, blk = new Uint8Array(4 + f.data.length);
      blk[0] = 0x81; blk[1] = (rel >> 8) & 255; blk[2] = rel & 255; blk[3] = f.key ? 0x80 : 0x00;
      blk.set(f.data, 4);
      cur.push(el([0xA3], blk));
    }
    close();
    return cat([head, el(ID.Segment, cat([info, tracks, ...clusters]))]);
  }
  // read back a WebM's elements (tests): [{id: hex, size, at}] of the top level and inside the given masters
  function ebmlWalk(b, at = 0, end = b.length, masters = ['18538067', '1f43b675', '1654ae6b', 'ae', '1549a966', 'e0']) {
    const out = [];
    while (at < end) {
      let len = 1; const b0 = b[at];
      while (len <= 4 && !(b0 & (0x80 >> (len - 1)))) len++;
      const id = Array.from(b.slice(at, at + len)).map(x => x.toString(16).padStart(2, '0')).join('');
      let p = at + len, sl = 1; const s0 = b[p];
      while (sl <= 8 && !(s0 & (0x80 >> (sl - 1)))) sl++;
      let size = s0 & (0xFF >> sl);
      for (let i = 1; i < sl; i++) size = size * 256 + b[p + i];
      p += sl;
      out.push({id, size, at: p});
      if (masters.includes(id)) out.push(...ebmlWalk(b, p, p + size, masters));
      at = p + size;
    }
    return out;
  }
  // quaternions [x, y, z, w] as volume.js's: qmul(a, b) = a then b in the view's frame, qaxis(axis, radians)
  function qmul(a, b) {
    return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  }
  const qaxis = (ax, ang) => { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; };
  // the path tracer's progress: seconds so far and the time left; its clock restarts when the phase does or the samples
  // fall (a new trace), and stops when the target is reached (the tracer then rests at it: the time is the trace's own)
  const secs = ms => { const s = ms / 1000; return s < 60 ? `${s.toFixed(0)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`; };
  function traceBadge(clock, phase, n, target, now) {
    if (phase !== clock.phase || n < clock.n) Object.assign(clock, {phase, t0: now, done: 0});
    clock.n = n;
    if (n < target) clock.done = 0; else if (!clock.done) clock.done = now;
    const dt = (clock.done || now) - clock.t0, left = n >= 2 && n < target ? dt / n * (target - n) : 0;
    if (phase === 'trace' && n >= target) return {spin: false, text: `path traced: ${target} samples in ${secs(dt)}`};
    return {spin: phase === 'prep' || phase === 'export-prep' || n < target, text:
      phase === 'prep' ? `preparing the path tracer… ${secs(dt)}`
      : phase === 'export-prep' ? `exporting: preparing… ${secs(dt)}`
      : (phase === 'export' ? 'exporting' : 'path tracing') + ` ${Math.min(n, target)} / ${target} · ${secs(dt)}` + (left ? ` · about ${secs(left)} left` : '')};
  }
  return {voxToBox, boxToVox, project, distance, angle, histogram, byteToLevel, levelForVolume, sigmaLevels, maskStyle, maskVolume, maskRange, maskFitLevel, MASK_DEFAULT, MASK_STYLES, rockAngle, videoSize, webm, ebmlWalk,
          qmul, qaxis, traceBadge, secs};
});
