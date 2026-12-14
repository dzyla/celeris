// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The arithmetic of the view-limit control (tiltlimit.js), no DOM: node runs it (tests/test_tiltgeom.py). Tilt is RELION's
// second Euler angle (0 = top view, 90 = side view, 180 = bottom view). Refine3D limit_tilt_deg X (RELION's --limit_tilt):
// X > 0 keeps tilt X..180 - X (side views), X < 0 keeps tilt 0..|X| and 180 - |X|..180 (top and bottom views), 0 keeps all.
// A helical refinement keeps tilt 90 +- helical_tilt_range_deg: the same band as X = 90 - range.
// limit_tilt_min_deg / limit_tilt_max_deg (0: from X) replace the two edges (viewlimit.edges): {mode, lo, hi}.
'use strict';
(function (root) {
  const rad = d => d * Math.PI / 180;
  const clampX = x => Math.max(-89, Math.min(89, +x || 0));

  // the share of the sphere of view directions kept (abinitio.tilt_share)
  function share(x) {
    x = +x || 0;
    if (!x) return 1;
    const c = Math.cos(rad(Math.abs(x)));
    return x > 0 ? c : 1 - c;
  }

  // the kept tilt ranges [[lo, hi], ...] in deg
  function ranges(x) {
    x = +x || 0;
    if (!x) return [[0, 180]];
    const a = Math.abs(x);
    return x > 0 ? [[a, 180 - a]] : [[0, a], [180 - a, 180]];
  }

  const fmt = v => String(Math.round(v * 10) / 10);
  // "searches tilt 30-150° (87 % of the sphere)"
  function describe(x) {
    x = +x || 0;
    const pct = Math.round(share(x) * 100);
    if (!x) return 'searches the whole sphere of views (100 % of it)';
    const a = Math.abs(x);
    const where = x > 0 ? `tilt ${fmt(a)}–${fmt(180 - a)}° (side views)` : `tilt 0–${fmt(a)}° and ${fmt(180 - a)}–180° (top and bottom views)`;
    return `searches ${where}, ${pct} % of the sphere`;
  }

  // the helical band 90 +- range as a limit_tilt value (range >= 90: the whole sphere, 0)
  const helicalLimit = range => { const r = Math.max(0, +range || 0); return r >= 90 ? 0 : 90 - r; };

  // {mode: 'side' | 'top', lo, hi} of limit_tilt x with the optional edges mn / mx (0: from x); null when x is 0
  function edges(x, mn, mx) {
    x = clampX(x);
    if (!x) return null;
    const a = Math.abs(x);
    return {mode: x > 0 ? 'side' : 'top', lo: +mn > 0 ? +mn : a, hi: +mx > 0 ? +mx : 180 - a};
  }
  // the share of the sphere inside the edges (each pose as stored; viewlimit.ViewLimit.share_c1)
  function shareOf(e) {
    if (!e) return 1;
    const c = d => Math.cos(rad(d));
    return e.mode === 'side' ? (c(e.lo) - c(e.hi)) / 2 : (2 - c(e.lo) + c(e.hi)) / 2;
  }
  const insideOf = (t, e) => !e || (e.mode === 'side' ? t >= e.lo && t <= e.hi : t <= e.lo || t >= e.hi);
  function describeEdges(e) {
    if (!e) return describe(0);
    const pct = Math.round(shareOf(e) * 100);
    const where = e.mode === 'side' ? `tilt ${fmt(e.lo)}–${fmt(e.hi)}° (side views)` : `tilt 0–${fmt(e.lo)}° and ${fmt(e.hi)}–180° (top and bottom views)`;
    return `searches ${where}, ${pct} % of the sphere`;
  }

  // SVG pieces of a side view of the sphere (axis vertical, top pole up) in a box w x h: the circle, the band edges as
  // ellipses (chords seen slightly from above) and the excluded parts as paths. e: edges() (null: nothing excluded)
  function sphereEdges(e, w, h) {
    const r = Math.min(w, h) / 2 - 10, cx = w / 2, cy = h / 2;
    const out = {cx, cy, r, edges: [], excluded: []};
    if (!e) return out;
    const P = v => Math.round(v * 100) / 100;
    const at = t => ({s: r * Math.sin(rad(t)), y: cy - r * Math.cos(rad(t))});
    const a = at(e.lo), b = at(e.hi);
    out.edges = [{cx: P(cx), cy: P(a.y), rx: P(a.s), ry: P(0.22 * a.s)}, {cx: P(cx), cy: P(b.y), rx: P(b.s), ry: P(0.22 * b.s)}];
    if (e.mode === 'side') {      // the caps about the poles are not searched
      out.excluded = [`M${P(cx - a.s)},${P(a.y)} A${P(r)},${P(r)} 0 0 1 ${P(cx + a.s)},${P(a.y)} Z`,
                      `M${P(cx + b.s)},${P(b.y)} A${P(r)},${P(r)} 0 0 1 ${P(cx - b.s)},${P(b.y)} Z`];
    } else {                      // the band about the equator is not searched
      out.excluded = [`M${P(cx - a.s)},${P(a.y)} A${P(r)},${P(r)} 0 0 0 ${P(cx - b.s)},${P(b.y)} L${P(cx + b.s)},${P(b.y)} ` +
                      `A${P(r)},${P(r)} 0 0 0 ${P(cx + a.s)},${P(a.y)} Z`];
    }
    return out;
  }
  // x as limit_tilt (helical: helicalLimit)
  const sphere = (x, w, h) => sphereEdges(edges(x), w, h);

  // a drag of one edge on the views map: the new {x, mn, mx} settings. t: the tilt dragged to (deg), which: 'lo' or
  // 'hi', cur: the edges now (null: off - the drag turns on side views). Whole degrees, the edges >= 1 deg apart; a
  // symmetric pair is written as x alone (the overrides cleared), else x keeps its sign and the overrides hold the edges.
  function dragTo(t, which, cur) {
    const e = cur || {mode: 'side', lo: 30, hi: 150};
    let lo = e.lo, hi = e.hi;
    t = Math.round(Math.max(0, Math.min(180, t)));
    if (which === 'lo') lo = Math.max(1, Math.min(t, Math.floor(hi) - 1)); else hi = Math.min(179, Math.max(t, Math.ceil(lo) + 1));
    const sign = e.mode === 'side' ? 1 : -1;
    if (Math.abs(lo - (180 - hi)) < 0.5 && lo < 90) return {x: sign * lo, mn: 0, mx: 0};
    return {x: sign * Math.max(1, Math.min(89, Math.min(lo, 180 - hi))), mn: lo, mx: hi};
  }

  const api = {share, ranges, describe, helicalLimit, sphere, clampX, edges, shareOf, insideOf, describeEdges,
               sphereEdges, dragTo};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisTiltGeom = api;
})(typeof window !== 'undefined' ? window : this);
