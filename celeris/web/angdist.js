// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The angular distribution of a job, drawn in the page from the counts its figure keeps (x.plot.json "angdist":
// celeris/angdist.py - particles per bin of equal solid angle, rot x cos(tilt)): an equal-area (Mollweide) map,
// longitude = rot, latitude = 90° - tilt, each bin coloured by its density - relative to uniform (1 = uniform) or
// particles per steradian - in the colour map, scale (log / linear) and bin size the user chooses; the choice is kept
// (localStorage celeris-angdist) for every job. Save figure asks the server for the same map as a file for a paper
// (angdist.render: PNG at a chosen width and dpi, SVG, PDF; white or dark page; POST /api/project/angdist/image).
// The numbers follow angdist.py (rebin, density, scale_of, values) and the colour stops matplotlib's maps
// (tests/test_angdist_plot.py runs both).
//   CelerisAngDist.mount(host, data, opts) -> {redraw, state}; data: {sym, panels: [{label, n, counts}]};
//     opts: {captions (a label over one map too), title, name (the saved file's), post(body) -> Promise<Response>, columns, font, figure (a link to the
//     job's own picture: its latitude bars, view limit and numbers)}
//   CelerisAngDist.fromBins(idx, nlon, nlat, label) -> a panel from the server's bin of each pick (template matching)
//   .rebin .density .scaleOf .values .colourAt .binAt .COLORMAPS (pure, for tests)
(function (root) {
  'use strict';
  const NLON = 72, NLAT = 36, REL_STOPS = 3, MAX_STOPS = 16;
  const COLORMAPS = ['celeris', 'viridis', 'cividis', 'magma', 'inferno', 'plasma', 'turbo', 'greys'];
  const NAMES = {celeris: 'Celeris', viridis: 'Viridis', cividis: 'Cividis', magma: 'Magma', inferno: 'Inferno', plasma: 'Plasma', turbo: 'Turbo', greys: 'Greys'};
  // 33 colours along each of matplotlib's maps (angdist.stops), six hex digits each
  const MPL = {
    viridis: '440154470d6048186a482374472d7b4537814240863e49893b528b375b8d33638d2f6b8e2c728e297a8e26828e23898e21918c1f988b1fa08822a78528ae8032b67a3fbc734ec36b5ec96270cf5784d44b98d83eaddc30c2df23d8e219ece51bfde725',
    cividis: '00224e00285b002e6a0533711a386f273e6e32436d3b496c434e6c4b546c535a6d5a5f6e61656f686a716f70737676767d7c788482798c8878938e789b9476a39a74aba072b4a76fbcae6cc4b468cdbb63d5c25edec958e7d150f0d846f9e03afee838',
    magma: '0000040303120a0822130d341d114729115a36106b440f7651127c5d177f6a1c81762181832681902a819c2e7faa337db73779c43c75d0416fdc4869e75263ef5d5ef56b5cf9795dfc8961fd9869fea772feb67cfec488fed395fde2a3fcf0b2fcfdbf',
    inferno: '0000040403120b0724150b37210c4a2f0a5b3d09654a0c6b57106e64156e71196e7d1e6d8a226a972766a32c61b0315bbc3754c73e4cd24644db503be45a31eb6628f1731df68013f98e09fb9d07fcac11fbbc21f9cb35f5db4cf2ea69f3f68afcffa4',
    plasma: '0d08872206903105973f049c4c02a15901a56600a77201a87e03a88a09a59511a1a01a9caa2395b32c8ebc3587c43e7fcc4778d35171da5a6ae06363e66c5ceb7655f0804ef58b47f89540fba139fdac33feb82cfdc527fcd225f8df25f4ed27f0f921',
    turbo: '30123b392a734040a24456c7466be34680f64294ff37a8fa28bceb1ccdd818ddc21fe9af32f2984ef97d6dfe628bff4ba4fc3cb9f635cdec34dfdf37eecf3af8be39fdac34fe962bfb7e21f46617eb500edf3f08d02f05be2102a91601920b017a0403',
    greys_dark: '0000000909091313131c1c1c2525253030303c3c3c4747475252525b5b5b6363636b6b6b7373737c7c7c8585858e8e8e979797a0a0a0aaaaaab4b4b4bebebec5c5c5ccccccd3d3d3dadadadfdfdfe5e5e5ebebebf0f0f0f4f4f4f8f8f8fcfcfcffffff',
    greys_light: 'fffffffbfbfbf7f7f7f4f4f4f0f0f0eaeaeae4e4e4dfdfdfd9d9d9d2d2d2cbcbcbc4c4c4bdbdbdb3b3b3a9a9a99f9f9f9595958d8d8d8484847b7b7b7272726a6a6a6262625a5a5a5151514646463a3a3a2f2f2f2424241b1b1b111111080808000000',
  };
  // the themes' own maps (plotstyle._TOKENS views / ramp): about uniform on the log scale, sequential otherwise
  const OWN = {
    dark: {views: ['#04525a', '#07707b', '#10919e', '#929c9d', '#dfa75a', '#febf59', '#fee5ac'], ramp: ['#1d2029', '#104281', '#256abf', '#3987e5', '#86b6ef', '#cde2fb'],
      surface: '#16181f', ink: '#f0efec', ink2: '#a0a3ad', ink3: '#767a86', line: '#2a2e3a'},
    light: {views: ['#aee8f0', '#78d3e3', '#52b7d0', '#928d86', '#a06602', '#844d01', '#683601'], ramp: ['#f0efec', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'],
      surface: '#fcfcfb', ink: '#0b0b0b', ink2: '#52514e', ink3: '#898781', line: '#c3c2b7'},
  };
  const QUANTITY_LABEL = {uniform: 'particles per equal-area bin, relative to uniform over the whole sphere (1 = uniform)', sr: 'particles per steradian'};
  const rgb = h => [parseInt(h.slice(-6, -4), 16), parseInt(h.slice(-4, -2), 16), parseInt(h.slice(-2), 16)];
  const _stops = {};
  function stopsOf(name, theme, scale, quantity) {
    const key = name === 'celeris' ? `c${theme}${scale === 'log' && quantity === 'uniform' ? 'v' : 'r'}` : name === 'greys' ? 'greys_' + theme : name;
    if (!_stops[key]) {
      if (name === 'celeris') _stops[key] = OWN[theme][key.endsWith('v') ? 'views' : 'ramp'].map(rgb);
      else { const s = MPL[key] || MPL.viridis; _stops[key] = Array.from({length: s.length / 6}, (_, i) => rgb(s.slice(6 * i, 6 * i + 6))); }
    }
    return _stops[key];
  }
  // the colour at t in 0..1 along a map (linear between its stops, as matplotlib's LinearSegmentedColormap)
  function colourAt(name, t, theme = 'dark', scale = 'log', quantity = 'uniform') {
    const S = stopsOf(name, theme, scale, quantity), x = Math.max(0, Math.min(1, t)) * (S.length - 1), i = Math.min(S.length - 2, Math.floor(x)), f = x - i;
    return [0, 1, 2].map(k => Math.round(S[i][k] + f * (S[i + 1][k] - S[i][k])));
  }
  // ---- the numbers (angdist.py)
  function rebin(H, f) {
    if (f === 1) return H;
    const a = H.length / f, b = H[0].length / f, out = [];
    for (let i = 0; i < a; i++) { const r = new Array(b).fill(0); for (let j = 0; j < b; j++) { let s = 0; for (let u = 0; u < f; u++) for (let v = 0; v < f; v++) s += H[i * f + u][j * f + v]; r[j] = s; } out.push(r); }
    return out;
  }
  const total = H => H.reduce((s, r) => s + r.reduce((u, v) => u + v, 0), 0);
  function density(H, quantity = 'uniform') {
    const n = H.length * H[0].length, d = quantity === 'sr' ? 4 * Math.PI / n : Math.max(total(H) / n, 1e-30);
    return H.map(r => r.map(v => v / d));
  }
  const nice = x => { const e = x > 0 ? 10 ** Math.floor(Math.log10(x)) : 1; return [1, 2, 5, 10].map(m => m * e).find(v => v >= x - 1e-12); };
  const g = x => String(+x.toPrecision(6));
  function scaleOf(Hs, scale = 'log', quantity = 'uniform', full = false) {
    const D = Hs.map(H => density(H, quantity));
    let top = 0, low = Infinity;
    D.forEach(d => d.forEach(r => r.forEach(v => { if (v > top) top = v; if (v > 0 && v < low) low = v; })));
    const label = QUANTITY_LABEL[quantity];
    if (scale === 'log' && quantity === 'uniform') {
      let n = REL_STOPS;
      if (full && top > 0) n = Math.min(MAX_STOPS, Math.max(REL_STOPS, Math.ceil(Math.log2(top) - 1e-9)));
      const t = []; for (let k = -n; k <= n; k += n <= 4 ? 1 : 2) t.push(k);
      return {vmin: -n, vmax: n, ticks: t, log: true, label, ticklabels: t.map(k => (k < 0 ? '1/' + 2 ** -k : String(2 ** k)) + '×')};
    }
    if (scale === 'log') {
      const lo = isFinite(low) ? Math.floor(Math.log10(low)) : 0, hi = Math.max(top > 0 ? Math.ceil(Math.log10(top)) : 1, lo + 1), t = [];
      for (let k = lo; k <= hi; k++) t.push(k);
      return {vmin: lo, vmax: hi, ticks: t, log: true, label, ticklabels: t.map(k => k >= -3 && k <= 4 ? g(10 ** k) : '1e' + k)};
    }
    top = top || 1;
    const step = nice(top / 4), t = [];
    for (let k = 0; k <= Math.floor(top / step + 1e-9); k++) t.push(+(k * step).toFixed(10));
    return {vmin: 0, vmax: top, ticks: t, log: false, label, ticklabels: t.map(x => g(x) + (quantity === 'uniform' ? '×' : ''))};
  }
  // a map's values on the scale; log: a bin with no view is null (hatched: none is not few)
  function values(H, scale = 'log', quantity = 'uniform', sc = null) {
    const d = density(H, quantity);
    if (scale !== 'log') return d;
    const n = sc ? sc.vmax : REL_STOPS;
    return d.map(r => r.map(v => v > 0 ? (quantity === 'uniform' ? Math.max(-n, Math.min(n, Math.log2(v))) : Math.log10(v)) : null));
  }
  // a panel from the bins the server gave each particle (angdist.bin_index: the one rule - the page bins no angle):
  // idx >= 0 its bin (i * nlat + j), -1 no angle (counted nowhere), -2 / -3 the cap at tilt 0 / 180, where rot names no
  // direction: such a particle is 1 / nlon in every bin of the pole's row (angdist.counts)
  function fromBins(idx, nlon = NLON, nlat = NLAT, label = '') {
    const H = Array.from({length: nlon}, () => new Array(nlat).fill(0));
    let n = 0, north = 0, south = 0;
    for (let k = 0; k < idx.length; k++) {
      const v = idx[k];
      if (typeof v !== 'number' || !Number.isInteger(v)) continue;      // (null, a string: missing - never bin 0)
      if (v === -2) { north++; n++; } else if (v === -3) { south++; n++; }
      else if (v >= 0 && v < nlon * nlat) { H[Math.floor(v / nlat)][v % nlat]++; n++; }
    }
    if (north || south) for (let i = 0; i < nlon; i++) { H[i][nlat - 1] += north / nlon; H[i][0] += south / nlon; }
    return {label, n, counts: H};
  }
  // particles as a number: whole as it is, a sum of shares (class probabilities, polar particles) to one decimal
  const countText = n => Math.abs(n - Math.round(n)) < 0.05 ? Math.round(n).toLocaleString() : n.toLocaleString(undefined, {minimumFractionDigits: 1, maximumFractionDigits: 1});
  // the rotations of a point group (angdist.sym_order) and what a symmetric particle's map shows (angdist.sym_note)
  function symOrder(sym) {
    const s = String(sym || 'C1').trim().toUpperCase(), n = parseInt(s.slice(1), 10);
    if (s[0] === 'C') return n >= 1 ? n : 1;
    if (s[0] === 'D') return n >= 1 ? 2 * n : 1;
    return {T: 12, O: 24, I: 60}[s[0]] || 1;
  }
  function symNote(sym) {
    const s = String(sym || 'C1').trim().toUpperCase(), n = symOrder(s);
    return n <= 1 ? '' : `symmetry ${s}: each particle at the pose it was given, one of its ${n} symmetry-equivalent views (not copied to the others); uniform is over the whole sphere, so views spread evenly over one asymmetric unit read ${n}× uniform`;
  }
  // the bin under a place of the map: u, v in -1..1 across and up the map's ellipse -> [i, j] or null (outside)
  function binAt(u, v, nlon, nlat) {
    if (v < -1 || v > 1) return null;
    const th = Math.asin(v), c = Math.cos(th);
    if (Math.abs(u) > c + 1e-9) return null;
    const lam = c > 1e-9 ? Math.PI * u / c : 0, z = (2 * th + Math.sin(2 * th)) / Math.PI;      // z = sin(latitude) = cos(tilt)
    return [Math.min(nlon - 1, Math.max(0, Math.floor((lam + Math.PI) / (2 * Math.PI) * nlon))), Math.min(nlat - 1, Math.max(0, Math.floor((z + 1) / 2 * nlat)))];
  }
  // sin(theta) of a latitude (deg) on the map: 2 theta + sin 2 theta = pi sin(lat)
  function thetaOf(latDeg) {
    const s = Math.PI * Math.sin(latDeg * Math.PI / 180); let th = latDeg * Math.PI / 180;
    for (let k = 0; k < 30; k++) { const d = 2 + 2 * Math.cos(2 * th); if (Math.abs(d) < 1e-9) break; th -= (2 * th + Math.sin(2 * th) - s) / d; }
    return th;
  }
  // ---- the page
  const KEY = 'celeris-angdist';
  const DEFAULTS = {cmap: 'celeris', scale: 'log', quantity: 'uniform', bin: 5, full: false, format: 'png', dpi: 600, width: 180, theme: 'light', caption: true};
  function saved() {
    let s = {};
    try { s = JSON.parse(root.localStorage.getItem(KEY) || '{}') || {}; } catch (e) {}
    const o = Object.assign({}, DEFAULTS, s);
    if (!COLORMAPS.includes(o.cmap)) o.cmap = DEFAULTS.cmap;
    return o;
  }
  const keep = s => { try { root.localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) {} };
  const CSS = `.angd{font-size:12px;color:var(--ink2)}.angd .angc{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;padding:4px 2px 6px}
.angd label{display:inline-flex;gap:4px;align-items:center;white-space:nowrap}.angd select,.angd button{font:inherit;color:var(--ink);background:var(--well);border:1px solid var(--line);border-radius:6px;padding:2px 6px}
.angd button{cursor:pointer}.angd button[disabled]{opacity:.6;cursor:default}.angd .angm{display:flex;gap:8px;align-items:stretch}.angd .angp{display:grid;gap:6px 10px;flex:1;min-width:0}
.angd .angp figure{margin:0;min-width:0;position:relative}.angd .angp figcaption{font-size:11.5px;color:var(--ink2);padding:0 0 2px 2px}.angd .angp canvas{display:block;width:100%}.angd a{color:inherit;text-decoration:underline}
.angd canvas.angb{display:block;flex:0 0 74px;width:74px}.angd .angn{font-size:11px;color:var(--ink3);padding:4px 2px 0;line-height:1.35}.angd .angt{position:absolute;pointer-events:none;background:var(--well);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:2px 6px;font-size:11px;white-space:nowrap;z-index:3;display:none}
.angd details.angs{margin:2px 0 0}.angd details.angs>summary{cursor:pointer;color:var(--ink2);padding:2px}.angd .angmsg{color:var(--ink3)}.angd .angmsg.bad{color:var(--bad,#ec835a)}`;
  function style(doc) {
    if (doc.getElementById('angd-css')) return;
    const s = doc.createElement('style'); s.id = 'angd-css'; s.textContent = CSS; doc.head.appendChild(s);
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  function themeOf(el) {
    const cs = root.getComputedStyle ? root.getComputedStyle(el) : null, v = k => (cs && cs.getPropertyValue(k).trim()) || '';
    const surface = v('--surface') || OWN.dark.surface;
    let name = 'dark';
    if (/^#[0-9a-f]{6}$/i.test(surface)) { const c = rgb(surface); name = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 140 ? 'light' : 'dark'; }
    const o = OWN[name];
    return {name, surface, ink: v('--ink') || o.ink, ink2: v('--ink2') || o.ink2, ink3: v('--ink3') || o.ink3, line: v('--line') || o.line};
  }
  // one map on a canvas: the bins by the pixel (the inverse projection), graticule and labels on top
  function drawMap(cv, V, sc, st, T, labels) {
    const dpr = Math.min(2, root.devicePixelRatio || 1), wCss = cv.clientWidth || 480, pad = labels ? 46 : 6;
    const a = Math.max(60, (wCss - pad - 6) / 2), b = a / 2, hCss = Math.round(2 * b + 10);
    cv.width = Math.round(wCss * dpr); cv.height = Math.round(hCss * dpr); cv.style.height = hCss + 'px';
    const g2 = cv.getContext('2d'), W = cv.width, Hh = cv.height, cx = (pad + a) * dpr, cy = (b + 5) * dpr, A = a * dpr, B = b * dpr;
    const img = g2.createImageData(W, Hh), D = img.data, nlon = V.length, nlat = V[0].length, span = sc.vmax - sc.vmin || 1;
    const ink3 = /^#[0-9a-f]{6}$/i.test(T.ink3) ? rgb(T.ink3) : rgb(OWN[T.name].ink3), hatch = Math.max(5, Math.round(6 * dpr));
    const lut = Array.from({length: 256}, (_, k) => colourAt(st.cmap, k / 255, T.name, st.scale, st.quantity));
    for (let y = 0; y < Hh; y++) {
      const v = -(y + 0.5 - cy) / B;
      for (let x = 0; x < W; x++) {
        const ij = binAt((x + 0.5 - cx) / A, v, nlon, nlat); if (!ij) continue;
        const val = V[ij[0]][ij[1]], p = 4 * (y * W + x);
        if (val == null) { if ((x + y) % hatch === 0) { D[p] = ink3[0]; D[p + 1] = ink3[1]; D[p + 2] = ink3[2]; D[p + 3] = 150; } continue; }
        const c = lut[Math.max(0, Math.min(255, Math.round(255 * (val - sc.vmin) / span)))];
        D[p] = c[0]; D[p + 1] = c[1]; D[p + 2] = c[2]; D[p + 3] = 255;
      }
    }
    g2.putImageData(img, 0, 0);
    g2.lineWidth = dpr * 0.6; g2.strokeStyle = T.ink3; g2.globalAlpha = 0.45;
    [-60, -30, 0, 30, 60].forEach(lat => { const th = thetaOf(lat), y = cy - B * Math.sin(th), hw = A * Math.cos(th); g2.beginPath(); g2.moveTo(cx - hw, y); g2.lineTo(cx + hw, y); g2.stroke(); });
    [-120, -60, 0, 60, 120].forEach(lon => { g2.beginPath(); if (lon === 0) { g2.moveTo(cx, cy - B); g2.lineTo(cx, cy + B); } else g2.ellipse(cx, cy, A * Math.abs(lon) / 180, B, 0, lon > 0 ? -Math.PI / 2 : Math.PI / 2, lon > 0 ? Math.PI / 2 : 3 * Math.PI / 2); g2.stroke(); });
    g2.globalAlpha = 1; g2.strokeStyle = T.line; g2.lineWidth = dpr; g2.beginPath(); g2.ellipse(cx, cy, A, B, 0, 0, 2 * Math.PI); g2.stroke();
    if (labels) {
      g2.font = `${10.5 * dpr}px ${T.font || 'system-ui, sans-serif'}`; g2.fillStyle = T.ink2; g2.textAlign = 'right'; g2.textBaseline = 'middle';
      [[60, '30°'], [30, '60°'], [0, 'tilt 90°'], [-30, '120°'], [-60, '150°']].forEach(([lat, s]) => { const th = thetaOf(lat); g2.fillText(s, cx - A * Math.cos(th) - 4 * dpr, cy - B * Math.sin(th)); });
      g2.textAlign = 'center';
      (a >= 190 ? [-120, -60, 0, 60, 120] : a >= 130 ? [-120, 0, 120] : [0]).forEach(lon => {   // (a side card's small map: one label)
        const s = lon === 0 ? 'rot 0°' : (lon < 0 ? '−' : '') + Math.abs(lon) + '°', x = cx + A * lon / 180, w = g2.measureText(s).width + 6 * dpr;
        g2.globalAlpha = 0.8; g2.fillStyle = T.surface; g2.fillRect(x - w / 2, cy - 7.5 * dpr, w, 15 * dpr); g2.globalAlpha = 1; g2.fillStyle = T.ink; g2.fillText(s, x, cy);
      });
    }
    cv._geo = {cx: cx / dpr, cy: cy / dpr, a, b};
  }
  function drawBar(cv, sc, st, T, h) {
    const dpr = Math.min(2, root.devicePixelRatio || 1), wCss = 74, hCss = Math.max(120, Math.min(300, h));
    cv.width = wCss * dpr; cv.height = hCss * dpr; cv.style.width = wCss + 'px'; cv.style.height = hCss + 'px';
    const g2 = cv.getContext('2d'); g2.scale(dpr, dpr);
    const top = 8, bot = hCss - (sc.log ? 30 : 10), x0 = 2, bw = 10;
    for (let y = top; y < bot; y++) { const c = colourAt(st.cmap, 1 - (y - top) / (bot - top - 1), T.name, st.scale, st.quantity); g2.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; g2.fillRect(x0, y, bw, 1.5); }
    g2.font = `10.5px ${T.font || 'system-ui, sans-serif'}`; g2.fillStyle = T.ink2; g2.strokeStyle = T.ink3; g2.textBaseline = 'middle'; g2.lineWidth = 1;
    sc.ticks.forEach((t, k) => { const y = bot - (t - sc.vmin) / (sc.vmax - sc.vmin || 1) * (bot - top); g2.beginPath(); g2.moveTo(x0 + bw, y); g2.lineTo(x0 + bw + 3, y); g2.stroke(); g2.fillText(sc.ticklabels[k], x0 + bw + 6, y); });
    if (sc.log) {
      g2.strokeRect(x0 + 0.5, hCss - 18.5, bw, 12); g2.save(); g2.beginPath(); g2.rect(x0, hCss - 19, bw, 12); g2.clip();
      for (let k = -12; k < 14; k += 4) { g2.beginPath(); g2.moveTo(x0 + k, hCss - 6); g2.lineTo(x0 + k + 12, hCss - 19); g2.stroke(); }
      g2.restore(); g2.fillText('none', x0 + bw + 6, hCss - 12);
    }
  }
  function mount(host, data, opts = {}) {
    const doc = host.ownerDocument; style(doc);
    const panels = (data && data.panels || []).filter(p => p && Array.isArray(p.counts) && p.counts.length && Array.isArray(p.counts[0]));
    if (!panels.length) { host.innerHTML = '<span class="muted">no angular distribution in this figure\'s data</span>'; return null; }
    const st = saved(), nlon = panels[0].counts.length, nlat = panels[0].counts[0].length, base = 360 / nlon;
    const bins = [1, 2, 3, 4, 6].filter(f => nlon % f === 0 && nlat % f === 0);
    const sel = (id, items, cur) => `<select data-k="${id}">${items.map(([v, s]) => `<option value="${v}"${String(v) === String(cur) ? ' selected' : ''}>${esc(s)}</option>`).join('')}</select>`;
    const capOf = (p, i) => `${esc(p.label || String(i + 1))} · ${countText(total(p.counts))}`;
    const many = panels.length > 1, cols = many ? Math.min(opts.columns || 3, panels.length) : 1;
    host.innerHTML = `<div class="angd"><div class="angc" role="group" aria-label="how the angular distribution is drawn">
        <label title="the colour map; kept for every job">Colours ${sel('cmap', COLORMAPS.map(c => [c, NAMES[c]]), st.cmap)}</label>
        <label title="log: equal steps for equal ratios; linear: from 0 to the busiest bin">Scale ${sel('scale', [['log', 'log'], ['linear', 'linear']], st.scale)}</label>
        <label title="relative to uniform: particles per bin / the count a distribution uniform over the whole sphere gives every bin (1 = uniform); or particles per steradian">Show ${sel('quantity', [['uniform', '× uniform'], ['sr', 'per steradian']], st.quantity)}</label>
        <label title="the width of a bin in rot; every bin holds the same solid angle (equal steps of rot and of cos tilt)">Bins ${sel('bin', bins.map(f => [f * base, g(f * base) + '°']), st.bin)}</label>
        <label class="angfull" title="log scale of × uniform: to the busiest bin, not the fixed 1/8× to 8× of every job's figure"><input type="checkbox" data-k="full"${st.full ? ' checked' : ''}> full range</label>
      </div>
      <div class="angm"><div class="angp" style="grid-template-columns:repeat(${cols},minmax(0,1fr))">${panels.map((p, i) => `<figure>${many || opts.captions ? `<figcaption>${capOf(p, i)}</figcaption>` : ''}<canvas role="img" aria-label="angular distribution${p.label ? ' of ' + esc(p.label) : ''}: rot across, tilt down"></canvas><div class="angt"></div></figure>`).join('')}</div>
        <canvas class="angb" aria-hidden="true"></canvas></div>
      <div class="angn"></div>
      <details class="angs"><summary>Save figure for a paper</summary><div class="angc">
        <label title="SVG and PDF: axes, labels and text as vector, the coloured bins one picture at 600 dpi">Format ${sel('format', [['png', 'PNG'], ['svg', 'SVG'], ['pdf', 'PDF']], st.format)}</label>
        <label title="the figure's width on the page: one column 85 mm, 1.5 columns 120 mm, two columns 180 mm">Width ${sel('width', [[85, '85 mm'], [120, '120 mm'], [180, '180 mm']], st.width)}</label>
        <label class="angdpi" title="pixels per inch of the PNG at that width">Resolution ${sel('dpi', [[150, '150 dpi'], [300, '300 dpi'], [600, '600 dpi'], [1200, '1200 dpi']], st.dpi)}</label>
        <label>Page ${sel('theme', [['light', 'white'], ['dark', 'dark']], st.theme)}</label>
        <label title="the projection, the angles' convention and the bins under the map"><input type="checkbox" data-k="caption"${st.caption ? ' checked' : ''}> caption</label>
        <button type="button" class="angsave">Save figure</button><span class="angmsg" role="status"></span></div></details></div>`;
    const q = s => host.querySelector(s), cvs = [...host.querySelectorAll('.angp canvas')];
    const T = Object.assign(themeOf(host), {font: opts.font});
    let Hs = [], sc = null, Vs = [];
    function redraw() {
      const f = Math.max(1, Math.round(st.bin / base)), ff = bins.includes(f) ? f : 1;
      Hs = panels.map(p => rebin(p.counts, ff));
      sc = scaleOf(Hs, st.scale, st.quantity, st.full);
      Vs = Hs.map(H => values(H, st.scale, st.quantity, sc));
      cvs.forEach((cv, i) => drawMap(cv, Vs[i], sc, st, T, !many || cvs[0].clientWidth >= 300));
      drawBar(q('.angb'), sc, st, T, cvs[0].clientHeight * (many ? Math.min(2, Math.ceil(panels.length / cols)) : 1));
      q('.angfull').style.display = st.scale === 'log' && st.quantity === 'uniform' ? '' : 'none';
      q('.angdpi').style.display = st.format === 'png' ? '' : 'none';
      const nb = Hs[0].length * Hs[0][0].length, sym = String(data.sym || '').toUpperCase();
      q('.angn').textContent = `${QUANTITY_LABEL[st.quantity][0].toUpperCase() + QUANTITY_LABEL[st.quantity].slice(1)}. Equal-area (Mollweide) map: rot across, tilt down (RELION Euler angles); ${nb.toLocaleString()} bins of equal solid angle`
        + (sc.log ? '; hatched: no particle' : '') + '.' + (symNote(sym) ? ' ' + symNote(sym)[0].toUpperCase() + symNote(sym).slice(1) + '.' : '');
      if (opts.figure) { const a = doc.createElement('a'); a.href = opts.figure; a.target = '_blank'; a.rel = 'noopener'; a.textContent = 'The job\'s own figure'; q('.angn').append(' ', a, '.'); }
    }
    host.querySelectorAll('[data-k]').forEach(el => el.addEventListener('change', () => {
      const k = el.dataset.k; st[k] = el.type === 'checkbox' ? el.checked : (['bin', 'dpi', 'width'].includes(k) ? +el.value : el.value);
      keep(st); redraw();
    }));
    cvs.forEach((cv, i) => {
      const tip = cv.parentNode.querySelector('.angt');
      cv.addEventListener('mousemove', e => {
        const G = cv._geo, r = cv.getBoundingClientRect(); if (!G) return;
        const x = e.clientX - r.left, y = e.clientY - r.top, H = Hs[i], ij = binAt((x - G.cx) / G.a, -(y - G.cy) / G.b, H.length, H[0].length);
        if (!ij) { tip.style.display = 'none'; return; }
        const [a, b] = ij, n = H[a][b], d = density(H, st.quantity)[a][b], w = 360 / H.length, t = z => Math.acos(Math.max(-1, Math.min(1, z))) * 180 / Math.PI;
        tip.textContent = `rot ${g(-180 + a * w)}° to ${g(-180 + (a + 1) * w)}°, tilt ${t(-1 + 2 * (b + 1) / H[0].length).toFixed(0)}° to ${t(-1 + 2 * b / H[0].length).toFixed(0)}°: ${countText(n)} particle${n === 1 ? '' : 's'}, ${st.quantity === 'sr' ? g(+d.toPrecision(3)) + ' per sr' : g(+d.toPrecision(3)) + '× uniform'}`;
        tip.style.display = 'block'; tip.style.left = Math.max(0, Math.min(x + 12, r.width - tip.offsetWidth - 2)) + 'px'; tip.style.top = (cv.offsetTop + y + 14) + 'px';
      });
      cv.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    });
    q('.angsave').addEventListener('click', async () => {
      const btn = q('.angsave'), msg = q('.angmsg'); if (btn.disabled) return;
      const body = {panels: panels.map(p => ({label: p.label || '', counts: p.counts})), cmap: st.cmap, scale: st.scale, quantity: st.quantity, bin_deg: st.bin, full: !!st.full,
        format: st.format, dpi: st.dpi, width_mm: st.width, theme: st.theme, caption: !!st.caption, title: opts.title || '', sym: data.sym || ''};
      btn.disabled = true; msg.className = 'angmsg'; msg.textContent = 'Drawing…';
      try {
        const r = await (opts.post ? opts.post(body) : root.fetch('/api/project/angdist/image', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}));
        if (!r.ok) { let m = ''; try { const j = await r.json(); m = typeof j.detail === 'string' ? j.detail : ''; } catch (e) {} throw new Error(m || `HTTP ${r.status}`); }
        const blob = await r.blob(), a = doc.createElement('a'), u = root.URL.createObjectURL(blob);
        a.href = u; a.download = `${opts.name || 'angular_distribution'}_${st.cmap}.${st.format}`; doc.body.appendChild(a); a.click(); a.remove();
        root.setTimeout(() => root.URL.revokeObjectURL(u), 60000); msg.textContent = 'Saved.';
      } catch (e) { msg.className = 'angmsg bad'; msg.textContent = 'Not saved: ' + e.message; }
      btn.disabled = false;
    });
    redraw();
    if (root.ResizeObserver) { let w0 = host.clientWidth; const ro = new root.ResizeObserver(() => { if (!host.isConnected) { ro.disconnect(); return; } if (Math.abs(host.clientWidth - w0) > 4) { w0 = host.clientWidth; redraw(); } }); ro.observe(host); }
    return {redraw, state: st, setPanels(ps) {   // other counts on the same maps (as many panels)
      panels.length = 0; ps.forEach(p => panels.push(p));
      host.querySelectorAll('.angp figcaption').forEach((c, i) => { if (panels[i]) c.innerHTML = capOf(panels[i], i); });
      redraw();
    }};
  }
  const api = {mount, fromBins, symNote, symOrder, countText, rebin, density, scaleOf, values, colourAt, binAt, thetaOf, COLORMAPS, DEFAULTS, saved, KEY};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.CelerisAngDist = api;
})(typeof window !== 'undefined' ? window : globalThis);
