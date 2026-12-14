// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The micrograph tools' arithmetic (web/mictools.js), with no DOM so node runs it too (tests/test_micgeom.py):
//   contentRect(box, natW, natH, fit)        the picture inside an element's box (CSS px): the whole box, or the
//                                            letterboxed rectangle of object-fit: contain
//   toClient(pA, m, r, w, h) / toA(x, y, ...) a point in micrograph Å <-> CSS px on the page, through the viewer's map
//                                            m {k, x0, y0} (element pixel = (Å - x0) k; element w x h pixels shown in r)
//   zoomAt(v, f, px, py, W, H, zmax)         the CSS zoom {z, tx, ty} (translate then scale, origin top-left, layout
//                                            px of a W x H box) times f with the layout point (px, py) kept in place
//   clampView(v, W, H)                       the zoomed picture always covers the box (z >= 1)
//   clipInset(v, W, H)                       clip-path inset (top right bottom left, local px) that shows only the box
//   distance(a, b) / angleDeg(a, b)          Å between two points in Å; a line's direction in degrees from +x,
//                                            counter-clockwise on the screen (image y points down), -90 .. 90
//   circle(a, b)                             the circle with a-b as its diameter: centre, diameter, area, the area's
//                                            equivalent (equal-area) diameter = the diameter
//   niceBar(widthA) / barLabel(a)            a scale bar about a fifth of the width: 1, 2 or 5 x 10^n (starred.nice_bar_a,
//                                            stars.js core.niceBar)
//   lenText(a) / measureText(m)              "123 Å · 12.3 nm"; one measurement as text
//   copyText(list)                           measurements as tab-separated lines (kind, value, unit, ends in Å)
//   hiresSize(shownPx, z, fullW)             the preview width to ask for at a zoom (1024 / 2048 / 4096, at most the
//                                            micrograph's): enough pixels that one of them is <= ~1.5 screen pixels
//   fileName(...parts)                       a safe PNG name from the job and the micrograph (job_stem.png)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisMicGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  function contentRect(box, natW, natH, fit) {
    if (fit !== 'contain' || !(natW > 0 && natH > 0) || !(box.w > 0 && box.h > 0)) return {x: box.x, y: box.y, w: box.w, h: box.h};
    const s = Math.min(box.w / natW, box.h / natH), w = natW * s, h = natH * s;
    return {x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h};
  }
  const toClient = (pA, m, r, w, h) => [r.x + (pA[0] - m.x0) * m.k * r.w / w, r.y + (pA[1] - m.y0) * m.k * r.h / h];
  const toA = (cx, cy, m, r, w, h) => [m.x0 + (cx - r.x) * w / r.w / m.k, m.y0 + (cy - r.y) * h / r.h / m.k];
  function clampView(v, W, H) {
    const z = Math.max(1, v.z);
    return {z, tx: Math.min(0, Math.max(W * (1 - z), v.tx)), ty: Math.min(0, Math.max(H * (1 - z), v.ty))};
  }
  function zoomAt(v, f, px, py, W, H, zmax = 16) {
    const z = Math.min(zmax, Math.max(1, v.z * f)), g = z / v.z;
    return clampView({z, tx: px - (px - v.tx) * g, ty: py - (py - v.ty) * g}, W, H);
  }
  function clipInset(v, W, H) {
    const l = -v.tx / v.z, t = -v.ty / v.z;
    return [t, W - (W - v.tx) / v.z, H - (H - v.ty) / v.z, l].map(x => Math.max(0, x));
  }
  const distance = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
  function angleDeg(a, b) {
    let d = Math.atan2(-(b[1] - a[1]), b[0] - a[0]) * 180 / Math.PI;    // a line has no direction: -90 .. 90
    if (d > 90) d -= 180; else if (d <= -90) d += 180;
    return d;
  }
  function circle(a, b) {
    const d = distance(a, b);
    return {c: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], d, r: d / 2, area: Math.PI * d * d / 4};
  }
  function niceBar(widthA) {
    if (!(widthA > 0)) return 0;
    const t = widthA / 5, e = Math.pow(10, Math.floor(Math.log10(t)));
    for (const m of [5, 2, 1]) if (m * e <= t) return m * e;
    return e;
  }
  const barLabel = a => a >= 10 ? `${+(a / 10).toPrecision(6)} nm` : `${+a.toPrecision(6)} Å`;
  const num = (v, d) => (+v).toFixed(d);
  const lenText = a => !isFinite(a) ? '–' : a >= 10 ? `${num(a, a < 100 ? 1 : 0)} Å · ${num(a / 10, a < 1000 ? 1 : 0)} nm` : `${num(a, 2)} Å`;
  function measureText(m) {
    if (m.kind === 'circle') { const c = circle(m.a, m.b); return `⌀ ${lenText(c.d)}`; }
    return `${lenText(distance(m.a, m.b))} · ${num(angleDeg(m.a, m.b), 1)}°`;
  }
  function copyText(list) {
    const r = v => num(v, 1);
    return list.map(m => {
      if (m.kind === 'circle') { const c = circle(m.a, m.b); return ['diameter', r(c.d), 'Å', `centre ${r(c.c[0])}, ${r(c.c[1])} Å`, `area ${Math.round(c.area)} Å²`].join('\t'); }
      return ['distance', r(distance(m.a, m.b)), 'Å', `${num(angleDeg(m.a, m.b), 1)}°`, `from ${r(m.a[0])}, ${r(m.a[1])} to ${r(m.b[0])}, ${r(m.b[1])} Å`].join('\t');
    }).join('\n');
  }
  function hiresSize(shownPx, z, fullW) {
    const want = shownPx * z / 1.5;                       // preview pixels across the box at this zoom
    let s = 1024;
    while (s < 4096 && s < want) s *= 2;
    return fullW > 0 ? Math.min(s, fullW) : s;            // never more than the micrograph has
  }
  const fileName = (...parts) => parts.filter(p => p != null && p !== '').map(p => String(p).replace(/[^A-Za-z0-9._-]+/g, '_')).join('_').replace(/_+/g, '_') + '.png';
  return {contentRect, toClient, toA, zoomAt, clampView, clipInset, distance, angleDeg, circle, niceBar, barLabel, lenText,
    measureText, copyText, hiresSize, fileName};
});
