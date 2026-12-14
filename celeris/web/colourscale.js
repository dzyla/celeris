// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The colour scale of a numeric colouring in a saved picture (an exported image of a map
// coloured by local resolution keeps its scale): a horizontal bar with the colour ramp exactly as the renderer maps it (the
// same range, clamping, reversal and colour map: volume.js ramp() / PAL_STOPS / turbo, a page's own ramp function), its
// tick values, the range's ends and a title with the unit ("Local resolution (Å)"). One bar per scale, each named after
// its map or model when there are several. Drawn by every image export of a 3D view - the map viewer's Save image and
// Export PNG (raster and path traced: v3tools.js), the model pages (their score colouring), the standalone view and
// render.py (view.js), the Studio (studioscene.js, its colour key's ramps) and Place molecules - so all look the same.
// Placement never covers the picture's content: the corner with nothing drawn in it (the page's preferred corner first,
// then bottom right, bottom left, top right, top left), else a band added below the picture. Sizes follow the picture
// (legible at 1x and at 4x print exports). Inks are the theme's (plotstyle._TOKENS: tests/test_colour_scale.py checks
// they match): the dark theme's ink on a dark background, the light theme's on a light one; on a transparent background
// the bar sits on a light-theme plate.
//   CelerisColourScale.item(o) -> a scale {title, unit, name, range: [a, b], stops | cmap | colourAt, decimals, ends,
//     lowPrefix}; .colourOf(item, v) -> [r, g, b] (0..255); .ticks(lo, hi, n); .labels(item, len, measure);
//   .layout(items, W, H, measure); .place(W, H, box, img, o); .draw(g, items, L, at, o);
//   .fromVolume(viewer, o) -> the volume viewer's colouring as a scale (null: none, or not numeric);
//   .provide(viewer, key, fn) / .collect(viewer, o) -> every scale shown in a viewer (its own and the pages');
//   .compose(url, items, o) -> Promise {url, placement} (the PNG with the scale); .enabled() / .setEnabled(on).
(function (root) {
  'use strict';
  // the theme tokens (plotstyle._TOKENS dark / light: ink, ink2, surface, line)
  const THEMES = {
    dark: {ink: '#f0efec', ink2: '#a0a3ad', surface: '#16181f', line: '#2a2e3a'},
    light: {ink: '#0b0b0b', ink2: '#52514e', surface: '#fcfcfb', line: '#c3c2b7'},
  };
  const FONT = '"Atkinson Hyperlegible Next", "Atkinson Hyperlegible", system-ui, -apple-system, "Segoe UI", sans-serif';
  const PREF = 'celeris-v3-scale';                 // localStorage: '0' = no scale in saved pictures
  const ORDER = ['bottom-right', 'bottom-left', 'top-right', 'top-left'];
  const CLEAN = 0.002;                             // at most this share of a corner's area drawn on: free
  const BG_TOL = 12;                               // a row's end pixel within this of the background colour: that row's background

  const hexRGB = h => { const s = String(h).replace('#', ''); return [0, 2, 4].map(i => parseInt(s.slice(i, i + 2), 16)); };
  const rgbOf = c => (Array.isArray(c) ? c.slice(0, 3).map(Math.round) : /^rgb/.test(String(c)) ? String(c).match(/[\d.]+/g).slice(0, 3).map(Number) : hexRGB(c));
  // Turbo (Mikhailov 2019): the shaders' polynomial (volume.js turbo()), clamped to the display's range
  function turbo(x) {
    const r = [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
      g = [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
      b = [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973];
    return [r, g, b].map(c => Math.round(255 * Math.max(0, Math.min(1, c.reduce((s, k, i) => s + k * x ** i, 0)))));
  }
  // stops evenly spaced over 0..1, linear between them in the display's values (as the shaders' mix())
  function piecewise(stops, t) {
    const S = stops.map(rgbOf), n = S.length - 1, x = Math.max(0, Math.min(1, t)) * n, k = Math.min(n - 1, Math.floor(x)), u = x - k;
    return S[k].map((a, i) => Math.round(a + (S[k + 1][i] - a) * u));
  }
  // a scale: title, unit, name (its map / model: said when there are several), range [a, b] (a: the colour at t = 0; a >
  // b runs the colours the other way, as the renderers do), the colours as stops (low to high), a volume.js colour map
  // name (cmap: 'turbo', 'rdylbu', 'viridis_r' ...: the shader's own) or colourAt(t) -> [r, g, b]; decimals of the
  // labels (default from the tick step); ends: words for the two ends instead of numbers (['N', 'C']: no ticks);
  // lowPrefix: before the low end's number ('≤ ' at Nyquist)
  function item(o) {
    const a = +o.range[0], b = +o.range[1];
    return {title: o.title || '', unit: o.unit || '', name: o.name || '', range: [a, b], stops: o.stops || null, cmap: o.cmap || null,
      colourAt: o.colourAt || null, decimals: o.decimals, ends: o.ends || null, lowPrefix: o.lowPrefix || ''};
  }
  function sampler(it) {
    if (it.colourAt) return t => rgbOf(it.colourAt(Math.max(0, Math.min(1, t))));
    if (it.cmap) {
      const s = String(it.cmap).toLowerCase(), rev = s.endsWith('_r'), base = rev ? s.slice(0, -2) : s;
      const V = root.CelerisVolume, st = base === 'turbo' ? null : ((V && V.RAMPS && V.RAMPS[base]) || (V && V.RAMPS && V.RAMPS.rdylbu));
      const f = base === 'turbo' ? turbo : t => piecewise(st || it.stops || ['#000000', '#ffffff'], t);
      return t => f(rev ? 1 - Math.max(0, Math.min(1, t)) : Math.max(0, Math.min(1, t)));
    }
    return t => piecewise(it.stops || ['#000000', '#ffffff'], t);
  }
  // the colour the renderer gives value v: t = (v - a) / (b - a), clamped to the range's ends
  function colourOf(it, v) {
    const [a, b] = it.range, d = b - a;
    return sampler(it)(Math.abs(d) < 1e-12 ? 0 : (v - a) / d);
  }

  // ------------------------------------------------------------------ ticks
  function niceStep(span, n) {
    const raw = Math.abs(span) / Math.max(1, n), p = 10 ** Math.floor(Math.log10(raw || 1)), m = raw / p;
    return p * (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10);
  }
  const decimalsOf = step => Math.max(0, Math.min(6, Math.ceil(-Math.log10(step) - 1e-9) + (Math.abs(step / 10 ** Math.floor(Math.log10(step)) - 2.5) < 1e-9 ? 1 : 0)));
  // round values of a nice step strictly inside (lo, hi), at most about n + 1 of them
  function ticks(lo, hi, n = 4) {
    if (!(hi > lo)) return [];
    const s = niceStep(hi - lo, n), out = [], eps = s * 1e-6;
    for (let k = 0, v = Math.ceil((lo + eps) / s) * s; v < hi - eps && k < 64; k++) {
      out.push(+v.toFixed(10));
      if (!(v + s > v)) break;                    // (a step lost to rounding at a large magnitude)
      v += s;
    }
    return out;
  }
  const fmt = (v, d) => { const s = (+v).toFixed(d); return s === '-0' || /^-0\.0*$/.test(s) ? s.slice(1) : s; };
  // the labels along a bar of len px that runs from range[0] (left) to range[1] (right), as the pages' own bars run (a
  // B-factor's range is high to low: red at the left): [{v, x (px from the left), text, end, anchor}], the two ends
  // always, the round values between them that do not crowd an end or each other; measure(text) -> its width in px
  function labels(it, len, measure, n = 4) {
    const [a, b] = it.range, lo = Math.min(a, b), hi = Math.max(a, b), span = hi - lo || 1;
    const xOf = v => (Math.abs(b - a) < 1e-12 ? 0 : (v - a) / (b - a) * len);
    if (it.ends) return [{v: a, x: 0, text: String(it.ends[0]), end: true, anchor: 'left'}, {v: b, x: len, text: String(it.ends[1]), end: true, anchor: 'right'}];
    // (the ticks: round values, as many decimals as their step needs; the ends: the scale's decimals, else one finer)
    const step = niceStep(span, n), T = ticks(lo, hi, n);
    const d = decimalsOf(step), dEnd = it.decimals != null ? it.decimals : Math.max(d, decimalsOf(niceStep(span, 10)));
    const endText = v => (v === lo && it.lowPrefix ? it.lowPrefix : '') + fmt(v, dEnd);
    const L = {v: a, x: 0, text: endText(a), end: true, anchor: 'left'}, R = {v: b, x: len, text: endText(b), end: true, anchor: 'right'};
    const gap = measure('0') * 1.2, out = [L];
    let left = measure(L.text) + gap;              // the first free x
    const rightEdge = len - measure(R.text) - gap;
    for (const v of T.map(v => [xOf(v), v]).sort((p, q) => p[0] - q[0]).map(p => p[1])) {
      const x = xOf(v), t = fmt(v, d), w = measure(t);
      if (x - w / 2 >= left && x + w / 2 <= rightEdge && t !== L.text && t !== R.text) { out.push({v, x, text: t, end: false, anchor: 'center'}); left = x + w / 2 + gap; }
    }
    out.push(R);
    return out;
  }

  // ------------------------------------------------------------------ size and place
  // sizes from the picture's: u = the label's font size (px), legible at 1x (a 900 px view: ~14 px) and the same share
  // of a 4x print export; the bar 18 u long (at most 45 % of the width), 0.85 u high
  const unitOf = (W, H) => Math.max(10, Math.min(W, H) / 52);
  const titleOf = (it, many) => (it.title || '') + (it.unit ? ` (${it.unit})` : '') + (many && it.name ? ` · ${it.name}` : '');
  function layout(items, W, H, measure) {
    const u = unitOf(W, H), many = items.length > 1;
    const m = measure || ((t, px) => 0.56 * (px || u) * String(t).length);
    const len = Math.round(Math.max(Math.min(18 * u, 0.45 * W), Math.min(10 * u, 0.8 * W)));
    const pad = Math.round(0.75 * u), rowH = Math.round(3.9 * u), rows = [];
    let w = len;
    items.forEach((it, k) => {
      const title = titleOf(it, many), tw = m(title, u * 1.05);
      w = Math.max(w, Math.min(tw, 0.9 * W));
      rows.push({title, y: pad + k * rowH, labels: labels(it, len, t => m(t, u * 0.95))});
    });
    return {u, len, pad, rowH, rows, w: Math.round(w + 2 * pad), h: Math.round(pad + items.length * rowH), margin: Math.round(0.9 * u)};
  }
  // the share of a rectangle (picture px) drawn on, from a small copy of the picture (img {data RGBA, w, h, sx: its px per
  // picture px}): transparent - any covered pixel; else a pixel unlike the background of its row - of the row's two end
  // pixels the one nearer the background colour (o.bg, else the colour most of the picture's four corners have): a
  // gradient background changes down the picture, not across it, and a map may touch one edge
  function covered(img, r, o = {}) {
    const s = img.sx, x0 = Math.max(0, Math.floor(r.x * s)), y0 = Math.max(0, Math.floor(r.y * s));
    const x1 = Math.min(img.w, Math.ceil((r.x + r.w) * s)), y1 = Math.min(img.h, Math.ceil((r.y + r.h) * s));
    if (x1 <= x0 || y1 <= y0) return 1;
    const D = img.data, at = (x, y) => 4 * (y * img.w + x), px = i => [D[i], D[i + 1], D[i + 2]];
    const near = (i, c) => Math.max(Math.abs(D[i] - c[0]), Math.abs(D[i + 1] - c[1]), Math.abs(D[i + 2] - c[2]));
    let bg = o.bg ? rgbOf(o.bg) : null;
    const bot = o.bg && o.bgBottom ? rgbOf(o.bgBottom) : null;     // (the shown background's gradient: its bottom colour)
    if (!bg && !o.transparent) {
      const C = [at(0, 0), at(img.w - 1, 0), at(0, img.h - 1), at(img.w - 1, img.h - 1)];
      const votes = C.map(i => C.filter(j => near(j, px(i)) <= 18).length);
      bg = px(C[votes.indexOf(Math.max(...votes))]);
    }
    let n = 0;
    for (let y = y0; y < y1; y++) {
      // (the background drawn on this row: o.bg, down a gradient to o.bgBottom - volume.js bgAt, linear in y; an end
      // pixel unlike it - the map reaches both edges - leaves that colour itself; no o.bg: the nearer end pixel)
      const rb = bot ? bg.map((c, k) => c + (bot[k] - c) * (y + 0.5) / img.h) : bg;
      const L = at(0, y), R = at(img.w - 1, y), e = o.transparent ? null : near(L, rb) <= near(R, rb) ? L : R;
      const ref = o.transparent ? null : !o.bg || near(e, rb) <= BG_TOL ? px(e) : rb;
      for (let x = x0; x < x1; x++) {
        const i = at(x, y);
        if (o.transparent ? D[i + 3] > 3 : near(i, ref) > 18) n++;
      }
    }
    return n / ((x1 - x0) * (y1 - y0));
  }
  // where the scale goes: {where: corner | 'band', x, y, band (px added below)}; box {w, h, margin}; o.prefer: a corner
  // tried first, o.forbid: corners taken (the Studio's other keys); no picture copy: the band
  function place(W, H, box, img, o = {}) {
    const m = box.margin, forbid = new Set(o.forbid || []);
    const order = [o.prefer].concat(ORDER).filter((c, i, A) => c && ORDER.includes(c) && A.indexOf(c) === i && !forbid.has(c));
    if (img && box.w + 2 * m <= W && box.h + 2 * m <= H * 0.5) {
      for (const c of order) {
        const x = c.endsWith('left') ? m : W - m - box.w, y = c.startsWith('top') ? m : H - m - box.h;
        // (the box and a margin about it: nothing drawn there)
        const share = covered(img, {x: x - m / 2, y: y - m / 2, w: box.w + m, h: box.h + m}, o);
        if (share <= CLEAN) return {where: c, x, y, band: 0, share};
      }
    }
    if (box.w + 2 * m > W) return null;            // (too narrow a picture for any scale)
    const band = box.h + 2 * m;
    const x = (o.prefer || 'bottom-right').endsWith('left') ? m : Math.max(m, W - m - box.w);
    return {where: 'band', x: Math.min(x, Math.max(0, W - box.w)), y: H + m, band};
  }

  // ------------------------------------------------------------------ draw
  // the scales at (at.x, at.y) on a 2D context; o.theme 'dark' | 'light' (the inks), o.plate: a plate under them
  function draw(g, items, L, at, o = {}) {
    const T = THEMES[o.theme === 'light' ? 'light' : 'dark'], u = L.u, x0 = at.x, y0 = at.y;
    g.save();
    if (o.plate) {
      const P = THEMES[o.plate === 'dark' ? 'dark' : 'light'];
      g.globalAlpha = 0.92; g.fillStyle = P.surface;
      g.beginPath(); if (g.roundRect) g.roundRect(x0, y0, L.w, L.h, 0.5 * u); else g.rect(x0, y0, L.w, L.h); g.fill();
      g.globalAlpha = 1; g.strokeStyle = P.line; g.lineWidth = Math.max(1, u / 14); g.stroke();
    }
    g.textBaseline = 'alphabetic';
    items.forEach((it, k) => {
      const row = L.rows[k], x = x0 + L.pad, y = y0 + row.y, f = sampler(it);
      const by = y + 1.35 * u, bh = Math.round(0.85 * u);
      g.fillStyle = T.ink; g.textAlign = 'left'; g.font = `600 ${(1.05 * u).toFixed(1)}px ${FONT}`;
      g.fillText(row.title, x, y + 1.0 * u, L.w - 2 * L.pad);
      // the ramp, one column a pixel: value a + (i + 0.5) / len (b - a), coloured as the renderer colours it
      for (let i = 0; i < L.len; i++) {
        const c = f((i + 0.5) / L.len);
        g.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; g.fillRect(x + i, by, 1, bh);
      }
      g.strokeStyle = T.ink2; g.lineWidth = Math.max(1, u / 16); g.strokeRect(x + 0.5, by + 0.5, L.len - 1, bh - 1);
      g.font = `${(0.95 * u).toFixed(1)}px ${FONT}`; g.fillStyle = T.ink;
      for (const l of row.labels) {
        const tx = x + l.x;
        g.beginPath(); g.moveTo(Math.round(tx) + 0.5, by + bh); g.lineTo(Math.round(tx) + 0.5, by + bh + 0.35 * u); g.stroke();
        g.textAlign = l.anchor; g.fillText(l.text, tx, by + bh + 1.4 * u);
      }
    });
    g.restore();
  }

  // ------------------------------------------------------------------ what a viewer shows
  // the volume viewer's own colouring (local resolution from its payload; a page's colour field with o.title / o.unit):
  // its range in the colour volume's units from the viewer's crange, its colour map; null when off, several maps at once
  // (no colouring there) or regions (categories)
  function fromVolume(v, o = {}) {
    const st = v && v.state, c = st && st.head && st.head.color;
    if (!st || !st.useCol || !c || st.multi || c.field === 'regions') return null;
    const k = st.cmap >= 32 ? st.cmap - 32 : st.cmap, V = root.CelerisVolume, names = (V && V.CMAPS) || ['rdylbu', 'turbo'];
    if (names[k] === 'regions') return null;
    // (the shader widens a shown range narrower than 1e-4 of the colour volume's to that: the same here)
    const w0 = st.crange[1] - st.crange[0], w = Math.abs(w0) < 1e-4 ? (w0 < 0 ? -1e-4 : 1e-4) : w0;
    const span = c.hi - c.lo, a = c.lo + st.crange[0] * span, b = a + w * span;
    const lr = !c.field || c.field === 'localres';
    return item({title: o.title || (lr ? 'Local resolution' : 'Values'), unit: o.unit != null ? o.unit : lr ? 'Å' : '', name: o.name || (st.head.name || ''),
      range: [a, b], cmap: (names[k] || 'rdylbu') + (st.cmap >= 32 ? '_r' : ''), decimals: o.decimals != null ? o.decimals : lr ? 1 : undefined,
      lowPrefix: lr && c.nyquist && Math.min(a, b) <= 1.1 * c.nyquist ? '≤ ' : ''});
  }
  const providers = new WeakMap();
  // a page's own scales on a viewer (a model's score colouring): fn() -> item(s) or null, under a key (replaced)
  function provide(v, key, fn) {
    if (!v) return;
    let m = providers.get(v); if (!m) providers.set(v, m = new Map());
    if (fn) m.set(key, fn); else m.delete(key);
  }
  function collect(v, o = {}) {
    const out = [];
    if (!o.noVolume) { const s = fromVolume(v, o.volume || {}); if (s) out.push(s); }
    for (const fn of (providers.get(v) || new Map()).values()) {
      let r = null; try { r = fn(); } catch (e) { r = null; }
      (Array.isArray(r) ? r : r ? [r] : []).forEach(x => out.push(x.range ? item(x) : x));
    }
    return out;
  }
  // a scale worth drawing: word ends (N / C), or a range with two different ends (a constant colouring has no scale)
  const usable = it => !!it && (!!it.ends || (Array.isArray(it.range) && isFinite(it.range[0]) && isFinite(it.range[1]) &&
    it.range[1] !== it.range[0]));
  const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  // the PNG (data URL) with the scales drawn: o.background 'shown' | 'white' | 'transparent'; o.bg the background
  // colour drawn (#rrggbb); o.prefer / o.forbid corners. -> {url, placement: {where, band, x, y, w, h, u}}
  async function compose(url, items, o = {}) {
    items = (items || []).filter(usable);
    if (!items.length) return {url, placement: null};
    // (a picture the scale cannot be drawn on - decode or canvas failure, too large a canvas - is kept as rendered)
    try { return await composeOn(url, items, o); } catch (e) { return {url, placement: null, error: String(e && e.message || e)}; }
  }
  async function composeOn(url, items, o) {
    const img = new Image(); img.src = url; await img.decode();
    const W = img.naturalWidth, H = img.naturalHeight, transparent = o.background === 'transparent';
    const probe = document.createElement('canvas').getContext('2d');
    const measure = (t, px) => { probe.font = `${px.toFixed(1)}px ${FONT}`; return probe.measureText(String(t)).width; };
    const L = layout(items, W, H, measure);
    // a small copy to look for free corners in (at most 1024 px across: a one-pixel line of a 4x export still shows)
    const sx = Math.min(1, 1024 / Math.max(W, H)), sw = Math.max(1, Math.round(W * sx)), sh = Math.max(1, Math.round(H * sx));
    const sc = document.createElement('canvas'); sc.width = sw; sc.height = sh;
    const sg = sc.getContext('2d', {willReadFrequently: true}); sg.imageSmoothingEnabled = true; sg.drawImage(img, 0, 0, sw, sh);
    const small = {data: sg.getImageData(0, 0, sw, sh).data, w: sw, h: sh, sx: sw / W};
    const P = place(W, H, L, small, {transparent, bg: o.bg, bgBottom: o.bgBottom, prefer: o.prefer, forbid: o.forbid});
    if (!P) return {url, placement: null};
    const out = document.createElement('canvas'); out.width = W; out.height = H + P.band;
    const g = out.getContext('2d');
    // the band: the picture's own background continued (its bottom row's colour at the edge), or transparent
    let under = null;
    if (P.band && !transparent) {
      // (of the bottom row's two end pixels the one nearer the background colour drawn: a map touching one corner)
      const D = small.data, i = 4 * ((sh - 1) * sw), j = i + 4 * (sw - 1), c0 = [D[i], D[i + 1], D[i + 2]], c1 = [D[j], D[j + 1], D[j + 2]];
      const ref = o.bg ? rgbOf(transparent ? o.bg : o.bgBottom || o.bg) : c0, dist = c => Math.max(...c.map((x, k) => Math.abs(x - ref[k])));
      under = dist(c0) <= dist(c1) ? c0 : c1;
      g.fillStyle = `rgb(${under.join(',')})`; g.fillRect(0, H, W, P.band);
    }
    g.drawImage(img, 0, 0);
    if (!transparent && !under) {                  // the corner's own background
      const D = small.data, x = Math.min(sw - 1, Math.round((P.x + L.w / 2) * small.sx)), y = Math.min(sh - 1, Math.round((P.y + L.h / 2) * small.sx));
      const row = 4 * (y * sw), e = x < sw / 2 ? row : row + 4 * (sw - 1);
      under = [D[e], D[e + 1], D[e + 2]];
    }
    const theme = transparent ? 'light' : lum(under) > 0.5 ? 'light' : 'dark';
    draw(g, items, L, P, {theme, plate: transparent ? 'light' : null});
    const res = out.toDataURL('image/png');
    if (!res || res.length < 32 || !res.startsWith('data:image/png')) throw new Error('canvas too large');
    return {url: res, placement: {where: P.where, band: P.band, x: Math.round(P.x), y: Math.round(P.y), w: L.w, h: L.h, u: +L.u.toFixed(2), len: L.len, theme}};
  }
  let held = null;                                 // (the choice when the browser keeps no storage)
  function enabled() {
    if (held != null) return held;
    try { return root.localStorage ? root.localStorage.getItem(PREF) !== '0' : true; } catch (e) { return true; }
  }
  function setEnabled(on) {
    try { if (!root.localStorage) throw new Error('no storage'); root.localStorage.setItem(PREF, on ? '1' : '0'); held = null; }
    catch (e) { held = !!on; }                     // (private mode: this page's choice)
  }

  const api = {THEMES, FONT, PREF, item, colourOf, sampler, turbo, piecewise, niceStep, ticks, labels, layout, covered, place, draw,
    fromVolume, provide, collect, compose, usable, enabled, setEnabled, unitOf, titleOf};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.CelerisColourScale = api;
})(typeof window !== 'undefined' ? window : globalThis);
