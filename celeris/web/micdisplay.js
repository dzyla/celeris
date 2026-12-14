// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// How every page shows a micrograph (the micrograph panel, Curate, the Pick-size page, ReviewPicks, ManualPick,
// FilamentPick, TemplateMatch, the Starred gallery, the tilt viewer): one implementation of the low-pass and the grey
// levels. The arithmetic has no DOM, so node runs it (tests/test_micdisplay.py); celeris/micdisplay.py is its Python
// twin for the server's pictures (starred.render_png: Save image, the gallery's zip, the Whole micrograph download).
//
// The picture the server sends (micview.raw_png) is the binned micrograph in 8 bits (median +- 4 sd), unfiltered. Here:
//   1. grey(rgba) -> floats; gaussBlur(f, w, h, sigma): the low-pass in floats (three box passes, edges repeated:
//      O(1) per pixel at any sigma). The old canvas blur rounded to 8 bits after the filter and darkened the edges:
//      the ice of one of our micrographs kept 73 - 127 of its 256 levels after the stretch (banding).
//   2. levels from the main population of the picture (`robust`: median and 1.4826 MAD of a sample of the inside,
//      the window clipped to +- 3 of them and the two measured again, 5 times), not from its 0.5 - 99.5 % range: carbon,
//      contamination, the hole edge or gold no longer set the range, they go black or white and the ice keeps it.
//   3. flatten (default on): the slow grey-level changes (ice thickness, the carbon's dark side, illumination) taken out
//      - the picture minus its Gaussian background at max(400 A, 2.5 particle diameters), the background made from the
//      picture clipped to the population's +- 3 sd about the local level (a first background), so contamination leaves
//      no bright halo in the ice beside it; on a binned copy - then the levels again.
//   4. the window: Auto = centre -+ 2.6 sd (= the 0.5 - 99.5 % of a Gaussian: a clean micrograph looks as before),
//      Range = the 0.5 - 99.5 % of the inside (the old stretch, without the banding); the black / white points move
//      inside it (fractions b, w of the window: 0, 1), Contrast narrows it about its middle, Invert swaps it.
// One of our sets (13 hard micrographs, 20 A low-pass): grey-level difference of the picked particles from their surroundings
// 3.2 - 25.5 -> 6.4 - 39.7 levels; clean beta-gal / CB1 / T20S / stain about as before.
//
//   process(f, w, h, o) -> {out, lo, hi, base, c, s, hist}   o: {sigma, flatPx, mode, flat, invert, black, white, contrast}
//   toRGBA(out, lo, hi, invert, data)                         the grey levels into an ImageData's bytes
//   draw(canvas, img, o) -> the same stats                   (DOM) img: an image / canvas, drawn at canvas.width x height
//   settings() / save(patch) / controls(el, onChange)         (DOM) the shared choice (localStorage celeris-micdisplay)
//                                                             and its control row: Levels, Flatten, Invert, histogram
//   query()                                                   that choice as the server pictures' query parameters
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisMicDisplay = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const DEF = {mode: 'auto', flat: true, invert: false, black: 0, white: 1};
  const K = 2.576;                    // Auto's half window in sd (0.5 - 99.5 % of a Gaussian)
  const FLAT_A = 400;                 // the flattening's smallest Gaussian sigma (A)
  const MAX_SAMPLE = 200000;

  function grey(rgba, n) {
    const f = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) f[i] = rgba[j];
    return f;
  }

  // three box widths whose passes make a Gaussian of sigma (W. M. Wells 1986; I. Kutskir's construction)
  function boxes(sigma, n = 3) {
    const wi = Math.sqrt(12 * sigma * sigma / n + 1);
    let wl = Math.floor(wi); if (wl % 2 === 0) wl--;
    const wu = wl + 2, m = Math.round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4));
    const out = [];
    for (let i = 0; i < n; i++) out.push(((i < m ? wl : wu) - 1) / 2);
    return out;
  }
  const clampI = (i, n) => i < 0 ? 0 : i >= n ? n - 1 : i;
  function boxH(src, dst, w, h, r) {                 // running mean of 2r + 1 along rows, edges repeated
    const k = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
      const o = y * w;
      let s = 0;
      for (let j = -r; j <= r; j++) s += src[o + clampI(j, w)];
      for (let x = 0; x < w; x++) {
        dst[o + x] = s * k;
        s += src[o + clampI(x + r + 1, w)] - src[o + clampI(x - r, w)];
      }
    }
  }
  function boxV(src, dst, w, h, r) {                 // the same along columns, a row at a time (cache-friendly)
    const k = 1 / (2 * r + 1), s = new Float64Array(w);
    for (let j = -r; j <= r; j++) { const o = clampI(j, h) * w; for (let x = 0; x < w; x++) s[x] += src[o + x]; }
    for (let y = 0; y < h; y++) {
      const o = y * w, a = clampI(y + r + 1, h) * w, b = clampI(y - r, h) * w;
      for (let x = 0; x < w; x++) { dst[o + x] = s[x] * k; s[x] += src[a + x] - src[b + x]; }
    }
  }
  function gaussBlur(f, w, h, sigma) {
    if (!(sigma > 0.3)) return f;
    const a = Float32Array.from(f), b = new Float32Array(f.length);
    for (const r of boxes(sigma)) { if (r < 1) continue; boxH(a, b, w, h, r); boxV(b, a, w, h, r); }
    return a;
  }

  // a sorted sample of the inside (3 % margins: blurred and cut edges left out), on a regular grid
  function sample(f, w, h) {
    const m = Math.max(2, Math.round(Math.min(w, h) * 0.03)), x0 = Math.min(m, w >> 2), y0 = Math.min(m, h >> 2);
    const iw = w - 2 * x0, ih = h - 2 * y0, st = Math.max(1, Math.ceil(Math.sqrt(iw * ih / MAX_SAMPLE)));
    const out = new Float32Array(Math.ceil(iw / st) * Math.ceil(ih / st));
    let n = 0;
    for (let y = y0; y < h - y0; y += st) for (let x = x0; x < w - x0; x += st) { const v = f[y * w + x]; if (v === v) out[n++] = v; }
    return out.subarray(0, n).sort();
  }
  function lowerBound(s, v, a = 0, b = s.length) { while (a < b) { const m = (a + b) >> 1; if (s[m] < v) a = m + 1; else b = m; } return a; }
  function upperBound(s, v, a = 0, b = s.length) { while (a < b) { const m = (a + b) >> 1; if (s[m] <= v) a = m + 1; else b = m; } return a; }
  const medianOf = (s, a, b) => { const n = b - a, i = a + (n >> 1); return n % 2 ? s[i] : 0.5 * (s[i - 1] + s[i]); };
  // the median absolute deviation about c of the sorted s[a..b): the d with half of them within c -+ d (bisection)
  function madOf(s, a, b, c) {
    const half = (b - a) / 2;
    let lo = 0, hi = Math.max(c - s[a], s[b - 1] - c);
    for (let it = 0; it < 48 && hi - lo > 1e-7 * (Math.abs(c) + hi); it++) {
      const d = 0.5 * (lo + hi), cnt = upperBound(s, c + d, a, b) - lowerBound(s, c - d, a, b);
      if (cnt >= half) hi = d; else lo = d;
    }
    return 0.5 * (lo + hi);
  }
  // centre and spread of the main population: median / 1.4826 MAD, the window clipped to -+ z of them, again
  function robust(s, iters = 5, z = 3) {
    if (!s.length) return {c: 0, s: 1};
    let a = 0, b = s.length, c = medianOf(s, a, b), sd = 1.4826 * madOf(s, a, b, c);
    for (let it = 0; it < iters && sd > 0; it++) {
      const na = lowerBound(s, c - z * sd), nb = upperBound(s, c + z * sd);
      if (nb - na < 16) break;
      a = na; b = nb; c = medianOf(s, a, b); sd = 1.4826 * madOf(s, a, b, c);
    }
    if (!(sd > 0)) sd = (s[s.length - 1] - s[0]) / 6 || 1;
    return {c, s: sd};
  }
  const pct = (s, p) => s.length ? s[Math.min(s.length - 1, Math.max(0, Math.round(p / 100 * (s.length - 1))))] : 0;

  // the slow background: a normalised convolution of the pixels inside [lo, hi] (about ref, per pixel, when given) -
  // outliers left out, not averaged in, so ice beside contamination keeps its level - with the clipped picture as a weak
  // (1 %) fallback where a whole neighbourhood is outside; on a copy block-binned by q, back to full size (bilinear)
  function background(f, w, h, sigma, lo, hi, ref) {
    const q = Math.max(1, Math.floor(sigma / 6)), bw = Math.ceil(w / q), bh = Math.ceil(h / q), n = bw * bh;
    let sIn = new Float32Array(n), nIn = new Float32Array(n), sAll = new Float32Array(n), nAll = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const o = y * w, oo = ((y / q) | 0) * bw;
      for (let x = 0; x < w; x++) {
        const v = f[o + x], l = ref ? ref[o + x] + lo : lo, u = ref ? ref[o + x] + hi : hi, i = oo + ((x / q) | 0);
        if (v >= l && v <= u) { sIn[i] += v; nIn[i]++; sAll[i] += v; } else sAll[i] += v < l ? l : u;
        nAll[i]++;
      }
    }
    const sg = sigma / q, e = 0.01;
    sIn = gaussBlur(sIn, bw, bh, sg); nIn = gaussBlur(nIn, bw, bh, sg); sAll = gaussBlur(sAll, bw, bh, sg); nAll = gaussBlur(nAll, bw, bh, sg);
    const sm = new Float32Array(n);
    for (let i = 0; i < n; i++) sm[i] = (sIn[i] + e * sAll[i]) / Math.max(nIn[i] + e * nAll[i], 1e-12);
    const b = sm, out = new Float32Array(w * h);
    const xs = new Int32Array(w), fx = new Float32Array(w);
    for (let x = 0; x < w; x++) { const u = Math.min(bw - 1, Math.max(0, (x - (q - 1) / 2) / q)); xs[x] = Math.min(bw - 2, Math.floor(u)); fx[x] = u - xs[x]; if (bw < 2) { xs[x] = 0; fx[x] = 0; } }
    for (let y = 0; y < h; y++) {
      const v = Math.min(bh - 1, Math.max(0, (y - (q - 1) / 2) / q)), y0 = bh < 2 ? 0 : Math.min(bh - 2, Math.floor(v)), fy = bh < 2 ? 0 : v - y0;
      const r0 = y0 * bw, r1 = Math.min(bh - 1, y0 + 1) * bw, o = y * w;
      for (let x = 0; x < w; x++) {
        const i = xs[x], t = fx[x], j = Math.min(bw - 1, i + 1);
        const a0 = b[r0 + i] + t * (b[r0 + j] - b[r0 + i]), a1 = b[r1 + i] + t * (b[r1 + j] - b[r1 + i]);
        out[o + x] = a0 + fy * (a1 - a0);
      }
    }
    return out;
  }

  function opts(o) { return Object.assign({}, DEF, {sigma: 0, flatPx: 0, contrast: 1}, o || {}); }

  // the picture's grey levels: the filtered (and flattened) floats, the window [lo, hi], its base window and histogram
  function process(f, w, h, o) {
    o = opts(o);
    let out = gaussBlur(f, w, h, o.sigma);
    let s = sample(out, w, h), st = robust(s);
    if (o.flat && o.flatPx > 1) {
      // twice: the first background (clipped about the whole picture's population) is the local level, the second
      // clips about it, so a dark blob in the ice leaves (almost) no bright rim beside it
      let bg = background(out, w, h, o.flatPx, st.c - 3 * st.s, st.c + 3 * st.s);
      const r1 = new Float32Array(out.length);
      for (let i = 0; i < out.length; i++) r1[i] = out[i] - bg[i];
      const s1 = robust(sample(r1, w, h));
      bg = background(out, w, h, o.flatPx, s1.c - 3 * s1.s, s1.c + 3 * s1.s, bg);
      if (out === f) out = Float32Array.from(f);
      for (let i = 0; i < out.length; i++) out[i] = out[i] - bg[i] + st.c;
      s = sample(out, w, h); st = robust(s);
    }
    const base = o.mode === 'range' ? [pct(s, 0.5), pct(s, 99.5)] : [st.c - K * st.s, st.c + K * st.s];
    if (!(base[1] > base[0])) base[1] = base[0] + 1;
    const span = base[1] - base[0], b = Number.isFinite(+o.black) ? +o.black : 0, wt = Number.isFinite(+o.white) ? +o.white : 1;
    let lo = base[0] + Math.min(b, wt - 0.01) * span, hi = base[0] + Math.max(wt, b + 0.01) * span;
    const mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo) / Math.max(+o.contrast || 1, 0.05);
    lo = mid - half; hi = mid + half;
    return {out, lo, hi, base, c: st.c, s: st.s, hist: histogram(s, base), w, h};
  }
  // 96 bins over the base window and half of it either side
  function histogram(s, base) {
    const span = base[1] - base[0], x0 = base[0] - 0.5 * span, x1 = base[1] + 0.5 * span, n = 96, c = new Float64Array(n);
    for (let i = 0; i < s.length; i++) { const k = Math.floor((s[i] - x0) / (x1 - x0) * n); if (k >= 0 && k < n) c[k]++; }
    return {x0, x1, counts: Array.from(c)};
  }
  function toRGBA(out, lo, hi, invert, data) {
    const k = 255 / Math.max(hi - lo, 1e-12);
    for (let i = 0, j = 0; i < out.length; i++, j += 4) {
      let v = (out[i] - lo) * k; v = v < 0 ? 0 : v > 255 ? 255 : v;
      if (invert) v = 255 - v;
      data[j] = data[j + 1] = data[j + 2] = v; data[j + 3] = 255;
    }
    return data;
  }
  // the flattening's sigma in pixels of a picture of px A per pixel (diameter_a: the particle's, if known)
  const flatSigma = (px, diameter_a) => px > 0 ? Math.max(FLAT_A, 2.5 * (+diameter_a || 0)) / px : 0;

  // ------------------------------------------------------------------------------------------------ DOM
  const KEY = 'celeris-micdisplay';
  function settings() {
    let s = {};
    try {
      s = JSON.parse(localStorage.getItem(KEY) || 'null') || {};
      if (!('flat' in s) && localStorage.getItem('celeris-mp-flat') === '0') s.flat = false;     // (the pickers' old box)
    } catch (e) { s = {}; }
    const out = Object.assign({}, DEF, s);
    if (out.mode !== 'range') out.mode = 'auto';
    return out;
  }
  const subs = new Set();
  function save(patch) {
    const s = Object.assign(settings(), patch);
    try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) {}
    subs.forEach(f => { try { f(s); } catch (e) {} });
    return s;
  }

  // the choice as query parameters of the server's pictures (starred image / zip, micimage.png: micdisplay.py)
  function query() {
    const s = settings();
    return {levels: s.mode, flat: s.flat ? 1 : 0, invert: s.invert ? 1 : 0, black: +(+s.black).toFixed(4), white: +(+s.white).toFixed(4)};
  }

  // draws img (an image or canvas, natural size or W x H) into canvas, processed; returns process()'s stats (no out)
  let scratch = null;
  function draw(canvas, img, o) {
    o = Object.assign(settings(), o || {});
    const W = o.width || img.naturalWidth || img.width, H = o.height || img.naturalHeight || img.height;
    if (!W || !H) return null;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const g = canvas.getContext('2d', {willReadFrequently: true});
    g.filter = 'none'; g.imageSmoothingEnabled = true; g.drawImage(img, 0, 0, W, H);
    const id = g.getImageData(0, 0, W, H);
    const r = process(grey(id.data, W * H), W, H, o);
    toRGBA(r.out, r.lo, r.hi, !!o.invert, id.data);
    g.putImageData(id, 0, 0);
    delete r.out;
    return r;
  }

  // the control row: Levels Auto / Range, Flatten, Invert and the histogram with the black and white points (drag; a
  // double click puts them back). onChange(settings) after every change; .update(stats) draws the histogram.
  function controls(el, onChange, o = {}) {
    if (!el) return {update() {}, settings};
    const s0 = settings();
    el.classList.add('mdc');
    el.innerHTML = `<label class="mdc-l" title="grey levels: Auto = from the ice (the main population), so carbon, contamination or gold go black or white; Range = 0.5 - 99.5 % of the whole picture">Levels
        <select class="mdc-mode"><option value="auto">Auto</option><option value="range">Range</option></select></label>
      ${o.noFlat ? '' : '<label class="tog mdc-t" title="display only: slow grey-level changes (ice thickness, the carbon\'s side, uneven illumination) taken out"><input type="checkbox" class="mdc-flat"> Flatten</label>'}
      <label class="tog mdc-t" title="display only: dark and light swapped"><input type="checkbox" class="mdc-inv"> Invert</label>
      <canvas class="mdc-h" width="132" height="22" title="histogram of the picture: drag the black / white points; double click: back to Auto's"></canvas>`;
    const sel = el.querySelector('.mdc-mode'), fl = el.querySelector('.mdc-flat'), inv = el.querySelector('.mdc-inv'), hc = el.querySelector('.mdc-h');
    const sync = s => { sel.value = s.mode; if (fl) fl.checked = !!s.flat; inv.checked = !!s.invert; };
    sync(s0);
    const fire = patch => { const s = save(patch); sync(s); paint(); if (onChange) onChange(s); };
    sel.onchange = () => fire({mode: sel.value, black: 0, white: 1});
    if (fl) fl.onchange = () => fire({flat: fl.checked});
    inv.onchange = () => fire({invert: inv.checked});
    let last = null, drag = null, pending = false;
    const css = n => (getComputedStyle(el).getPropertyValue(n) || '').trim();
    const xOf = v => last ? (v - last.hist.x0) / (last.hist.x1 - last.hist.x0) * hc.width : 0;
    const vOf = x => last ? last.hist.x0 + x / hc.width * (last.hist.x1 - last.hist.x0) : 0;
    function paint() {
      const g = hc.getContext('2d'), Wc = hc.width, Hc = hc.height;
      g.clearRect(0, 0, Wc, Hc);
      if (!last) return;
      const s = settings(), span = last.base[1] - last.base[0];
      const bx = xOf(last.base[0] + s.black * span), wx = xOf(last.base[0] + s.white * span);
      const gr = g.createLinearGradient(bx, 0, wx, 0);
      gr.addColorStop(0, s.invert ? '#fff' : '#000'); gr.addColorStop(1, s.invert ? '#000' : '#fff');
      g.fillStyle = s.invert ? '#fff' : '#000'; g.fillRect(0, Hc - 4, bx, 4);
      g.fillStyle = gr; g.fillRect(bx, Hc - 4, Math.max(1, wx - bx), 4);
      g.fillStyle = s.invert ? '#000' : '#fff'; g.fillRect(wx, Hc - 4, Wc - wx, 4);
      const c = last.hist.counts, mx = Math.max(1, ...c.map(Math.sqrt));
      g.fillStyle = css('--ink3') || '#8a93a0';
      c.forEach((v, i) => { const hh = Math.sqrt(v) / mx * (Hc - 6); g.fillRect(i * Wc / c.length, Hc - 5 - hh, Wc / c.length, hh); });
      g.fillStyle = css('--data') || '#4ea1ff';
      [bx, wx].forEach(x => { g.fillRect(Math.round(x) - 1, 0, 2, Hc); });
    }
    const pos = e => { const r = hc.getBoundingClientRect(); return (e.clientX - r.left) * hc.width / Math.max(1, r.width); };
    hc.addEventListener('pointerdown', e => {
      if (!last) return;
      const s = settings(), span = last.base[1] - last.base[0], x = pos(e);
      const bx = xOf(last.base[0] + s.black * span), wx = xOf(last.base[0] + s.white * span);
      drag = Math.abs(x - bx) <= Math.abs(x - wx) ? 'black' : 'white';
      try { hc.setPointerCapture(e.pointerId); } catch (er) {}
      e.preventDefault();
    });
    hc.addEventListener('pointermove', e => {
      if (!drag || !last) return;
      const span = last.base[1] - last.base[0], v = (vOf(pos(e)) - last.base[0]) / span, s = settings();
      const p = drag === 'black' ? {black: Math.min(v, s.white - 0.02)} : {white: Math.max(v, s.black + 0.02)};
      save(p); paint();
      if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; if (onChange) onChange(settings()); }); }
    });
    const end = () => { drag = null; };
    hc.addEventListener('pointerup', end); hc.addEventListener('pointercancel', end);
    hc.addEventListener('dblclick', () => fire({black: 0, white: 1}));
    const sub = s => { if (!el.isConnected) { subs.delete(sub); return; } sync(s); paint(); };
    subs.add(sub);
    return {update(stats) { if (stats) last = stats; paint(); }, settings};
  }

  return {DEF, K, FLAT_A, grey, boxes, gaussBlur, sample, robust, madOf, pct, background, process, histogram, toRGBA,
          flatSigma, settings, save, query, draw, controls};
});
