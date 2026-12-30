// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Interactive figures of the wiki ({{demo name "caption"}}, celeris/wiki.py). No library and no request: every picture is
// computed here from the example protein (wikimodel.js) with the same formulas as the program
// (tests/test_wiki_demo.py compares them). A demo is a function (stage element) => void in `demos`.
'use strict';
var CelerisWikiDemo = (() => {
  // ------------------------------------------------------------------------------------------------ image formation
  const wavelength = kv => { const v = kv * 1e3; return 12.2643247 / Math.sqrt(v * (1 + 0.978466e-6 * v)); };   // Å
  // the CTF at spatial frequency s (1/Å), as celeris.engine.ctf_2d without astigmatism: defocus in Å (underfocus > 0)
  const ctf = (s, defocus, kv, csMm = 2.7, q0 = 0.1, phaseDeg = 0, b = 0) => {
    const l = wavelength(kv), s2 = s * s;
    const chi = Math.PI * l * defocus * s2 - 0.5 * Math.PI * csMm * 1e7 * l ** 3 * s2 * s2 + Math.asin(q0) + Math.PI * phaseDeg / 180;
    return Math.sin(chi) * (b ? Math.exp(-b * s2 / 4) : 1);
  };
  // First strictly positive zero. Throughout the slider range the rising branch of chi reaches
  // the next multiple of pi. Solve a*s² - c*s⁴ = gap without cancellation, including Cs = 0.
  function firstZero(defocus, kv, csMm, q0, phaseDeg) {
    const l = wavelength(kv), a = l * defocus, c = 0.5 * csMm * 1e7 * l ** 3;
    const gap = 1 - (Math.asin(q0) / Math.PI + phaseDeg / 180) % 1;
    return Math.sqrt(2 * gap / (a + Math.sqrt(a * a - 4 * c * gap)));
  }
  // the frequencies up to smax where nothing passes
  const zeros = (defocus, kv, smax) => {
    const out = [], n = 4000;
    let a = ctf(0, defocus, kv);
    for (let i = 1; i <= n; i++) {
      const b = ctf(i * smax / n, defocus, kv);
      if (a * b < 0 || b === 0) out.push((i - 1 + a / (a - b)) * smax / n);
      a = b;
    }
    return out;
  };
  // in-place complex FFT of n points at offset o, step d (n a power of 2), as a function (re, im, o, d)
  function fftLine(n, inv) {
    const c = new Float64Array(n / 2), s = new Float64Array(n / 2), r = new Float64Array(n), q = new Float64Array(n), rev = new Uint32Array(n);
    for (let i = 0; i < n / 2; i++) { c[i] = Math.cos(2 * Math.PI * i / n); s[i] = (inv ? 1 : -1) * Math.sin(2 * Math.PI * i / n); }
    for (let i = 1; i < n; i++) rev[i] = (rev[i >> 1] >> 1) | (i & 1 ? n >> 1 : 0);
    return (re, im, o, d) => {
      for (let i = 0; i < n; i++) { r[rev[i]] = re[o + i * d]; q[rev[i]] = im[o + i * d]; }
      for (let len = 2; len <= n; len *= 2) {
        const h = len / 2, st = n / len;
        for (let i = 0; i < n; i += len) for (let j = 0; j < h; j++) {
          const a = i + j, b = a + h, wr = c[j * st], wi = s[j * st], xr = r[b] * wr - q[b] * wi, xi = r[b] * wi + q[b] * wr;
          r[b] = r[a] - xr; q[b] = q[a] - xi; r[a] += xr; q[a] += xi;
        }
      }
      for (let i = 0; i < n; i++) { re[o + i * d] = r[i]; im[o + i * d] = q[i]; }
    };
  }
  // in-place FFT of an n x n image or n x n x n map; inv: the inverse, scaled by 1 / points
  function fft2(re, im, n, inv = false) {
    const line = fftLine(n, inv);
    for (let y = 0; y < n; y++) line(re, im, y * n, 1);
    for (let x = 0; x < n; x++) line(re, im, x, n);
    if (inv) for (let i = 0; i < n * n; i++) { re[i] /= n * n; im[i] /= n * n; }
  }
  function fft3(re, im, n, inv = false) {
    const line = fftLine(n, inv), m = n * n;
    for (const [o1, o2, d] of [[m, n, 1], [m, 1, n], [n, 1, m]])
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) line(re, im, a * o1 + b * o2, d);
    if (inv) for (let i = 0; i < m * n; i++) { re[i] /= m * n; im[i] /= m * n; }
  }
  // the atoms (one per residue) of the tetramer, or of one chain, in Å: x y z x y z ...
  function atoms(model, chains = 4) {
    const out = new Float32Array(model.length * chains);
    [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]].slice(0, chains).forEach((s, c) => {
      for (let i = 0; i < model.length; i++) out[c * model.length + i] = s[i % 3] * model[i] / 10;
    });
    return out;
  }
  const centred = xyz => { const m = [0, 0, 0]; xyz.forEach((v, i) => { m[i % 3] += 3 * v / xyz.length; }); return xyz.map((v, i) => v - m[i % 3]); };
  // RELION's A = Rz(psi) Ry(tilt) Rz(rot), degrees, as 9 numbers (rows): image point = A @ map point (celeris.abinitio)
  function euler(rot, tilt, psi) {
    const [a, b, g] = [rot, tilt, psi].map(v => v * Math.PI / 180), ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), cg = Math.cos(g), sg = Math.sin(g);
    return [cg * cb * ca - sg * sa, cg * cb * sa + sg * ca, -cg * sb, -sg * cb * ca - cg * sa, -sg * cb * sa + cg * ca, sg * sb, sb * ca, sb * sa, cb];
  }
  const FRONT = euler(0, 90, 90);          // along the thinnest direction, the long axis across the image
  // the atoms summed along the beam at orientation A: n x n pixels of apix Å, one Gaussian per residue
  function project(xyz, A, n, apix, sigma, keep = null) {
    const out = new Float32Array(n * n), R = Math.ceil(3.5 * sigma / apix), gx = new Float64Array(2 * R + 1), gy = new Float64Array(2 * R + 1);
    for (let i = 0; i < xyz.length; i += 3) {
      const X = xyz[i], Y = xyz[i + 1], Z = xyz[i + 2];
      if (keep && !keep(X, Y, Z)) continue;
      const x = (A[0] * X + A[1] * Y + A[2] * Z) / apix + n / 2, y = (A[3] * X + A[4] * Y + A[5] * Z) / apix + n / 2, ix = Math.round(x), iy = Math.round(y);
      if (ix < R || iy < R || ix + R >= n || iy + R >= n) continue;
      for (let k = -R; k <= R; k++) {
        gx[k + R] = Math.exp(-(((ix + k - x) * apix / sigma) ** 2) / 2);
        gy[k + R] = Math.exp(-(((iy + k - y) * apix / sigma) ** 2) / 2);
      }
      for (let j = 0; j <= 2 * R; j++) for (let k = 0; k <= 2 * R; k++) out[(iy + j - R) * n + ix + k - R] += gy[j] * gx[k];
    }
    return out;
  }
  // an n x n image turned by deg and moved by (dx, dy) pixels (bilinear; 0 outside)
  function turned(img, n, deg, dx = 0, dy = 0, out = new Float32Array(n * n)) {
    const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180), h = n / 2;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const u = x - h - dx, v = y - h - dy, a = c * u + s * v + h, b = -s * u + c * v + h, i = Math.floor(a), j = Math.floor(b);
      if (i < 0 || j < 0 || i >= n - 1 || j >= n - 1) { out[y * n + x] = 0; continue; }
      const p = a - i, q = b - j, k = j * n + i;
      out[y * n + x] = (1 - q) * ((1 - p) * img[k] + p * img[k + 1]) + q * ((1 - p) * img[k + n] + p * img[k + n + 1]);
    }
    return out;
  }
  const correlation = (a, b) => {
    let ma = 0, mb = 0, ab = 0, aa = 0, bb = 0;
    for (let i = 0; i < a.length; i++) { ma += a[i]; mb += b[i]; }
    ma /= a.length; mb /= a.length;
    for (let i = 0; i < a.length; i++) { const x = a[i] - ma, y = b[i] - mb; ab += x * y; aa += x * x; bb += y * y; }
    return ab / Math.sqrt(aa) / Math.sqrt(bb);
  };
  function random(seed) {                           // mulberry32: the same noise on every visit
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const normal = rnd => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

  // ------------------------------------------------------------------------------------------------ page pieces
  const el = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) if (k in e && k !== 'list') e[k] = v; else e.setAttribute(k, v);
    e.append(...kids);
    return e;
  };
  const light = () => window.matchMedia('(prefers-color-scheme: light)').matches;
  const ink = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const panel = (title, px, label) => {
    const cv = el('canvas', {width: px, height: px, role: 'img'}), t = el('div', {className: 'dt', textContent: title});
    cv.setAttribute('aria-label', label);
    return {box: el('div', {className: 'dp'}, t, cv), cv, t};
  };
  const slider = (label, min, max, step, value, show, on) => {
    const out = el('output', {textContent: show(value)}), inp = el('input', {type: 'range', min, max, step, value});
    inp.setAttribute('aria-label', label);
    inp.addEventListener('input', () => { out.textContent = show(+inp.value); inp.setAttribute('aria-valuetext', show(+inp.value)); on(+inp.value); });
    inp.setAttribute('aria-valuetext', show(value));
    const box = el('label', {className: 'dslide'}, el('span', {textContent: label}), out, inp);
    box.set = v => { inp.value = v; out.textContent = show(v); inp.setAttribute('aria-valuetext', show(v)); };      // moved by other means (dragging)
    return box;
  };
  const choice = (label, options, value, on) => {
    const name = 'd' + Math.random().toString(36).slice(2), set = el('fieldset', {className: 'dseg'}, el('legend', {textContent: label}));
    for (const [v, text] of options) {
      const r = el('input', {type: 'radio', name, value: v, checked: v === value});
      r.addEventListener('change', () => on(v));
      set.append(el('label', {}, r, el('span', {textContent: text})));
    }
    return set;
  };
  // one redraw per frame, however fast the slider moves
  const perFrame = fn => { let due = false; return () => { if (!due) { due = true; requestAnimationFrame(() => { due = false; fn(); }); } }; };
  // the central m x m pixels of an n x n image in grey, value 0 at mid grey and +-scale at white / black
  function grey(cv, img, n, m, scale) {
    const t = el('canvas', {width: m, height: m}), c = t.getContext('2d'), d = c.createImageData(m, m), o = (n - m) / 2;
    for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
      const v = 127.5 * (1 + img[(y + o) * n + x + o] / scale), i = 4 * (y * m + x);
      d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255;
    }
    c.putImageData(d, 0, 0);
    const g = cv.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.drawImage(t, 0, 0, cv.width, cv.height);
  }

  const button = (text, on) => { const b = el('button', {type: 'button', className: 'dbtn', textContent: text}); b.addEventListener('click', on); return b; };
  const sentence = () => { const p = el('p', {className: 'dsay'}); p.setAttribute('aria-live', 'polite'); return p; };
  const key = (...items) => el('div', {className: 'dkey'}, ...items.map(([cls, text]) => el('span', {className: 'k ' + cls, textContent: text})));
  const onTheme = fn => window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', fn);
  const hue = i => (light() ? ['#2a78d6', '#eb6834', '#1baf7a', '#eda100'] : ['#3987e5', '#d95926', '#199e70', '#c98500'])[i];
  const scaleBar = (cv, pxPerA, a = 100) => {
    const g = cv.getContext('2d'), P = cv.height;
    g.fillStyle = '#fff'; g.fillRect(24, P - 34, a * pxPerA, 6); g.font = '24px system-ui, sans-serif'; g.fillText(a + ' Å', 24, P - 46);
  };
  // a line plot: x, y = [from, to]; xt, yt = [[value, label]]; series = [{p: [[x, y]], c: colour, w: width, dash}]; level = a
  // dashed line with its label; at = x of the marker (on the first series); marks = [{x, t, sub}] labelled vertical
  // lines; band = [from, to] a shaded range of x; fill = {a, b, c} the area between two curves; notes = [{x, y, d, from, t: [lines]}]
  // numbered points (badge d pixels from the point, or from the height `from`) with their texts at notesY left of room
  function lines(cv, o) {
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight, g = cv.getContext('2d'), M = {l: 46, r: 14, t: 12, b: 40};
    if (!W) return;
    cv.width = W * dpr; cv.height = H * dpr; g.scale(dpr, dpr);
    const X = v => M.l + (v - o.x[0]) / (o.x[1] - o.x[0]) * (W - M.l - M.r), Y = v => M.t + (o.y[1] - v) / (o.y[1] - o.y[0]) * (H - M.t - M.b);
    g.font = '12px system-ui, sans-serif'; g.fillStyle = ink('--ink3'); g.strokeStyle = ink('--line'); g.lineWidth = 1;
    const stroke = (a, b, c, d) => { g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); };
    g.textAlign = 'center';
    for (const [v, t] of o.xt) { stroke(X(v), M.t, X(v), H - M.b); g.fillText(t, Math.min(X(v), W - g.measureText(t).width / 2 - 1), H - M.b + 16); }
    g.fillText(o.xl, M.l + (W - M.l - M.r) / 2, H - 6);
    g.textAlign = 'right';
    for (const [v, t] of o.yt) { stroke(M.l, Y(v), W - M.r, Y(v)); g.fillText(t, M.l - 8, Y(v) + 4); }
    if (o.band) { g.fillStyle = ink('--line'); g.globalAlpha = 0.6; g.fillRect(X(o.band[0]), M.t, X(o.band[1]) - X(o.band[0]), H - M.t - M.b); g.globalAlpha = 1; }
    g.fillStyle = ink('--ink3');
    if (o.level) {
      g.setLineDash([5, 4]); g.strokeStyle = ink('--ink3'); stroke(M.l, Y(o.level[0]), W - M.r, Y(o.level[0])); g.setLineDash([]);
      // (its label at the right end with a third entry; at the left it steps past the vertical lines of a plot with marks)
      let lx = M.l + 6; const lw = g.measureText(o.level[1]).width, ups = o.marks ? [...o.marks.map(q => X(q.x)), ...(o.at ? [X(o.at[0])] : [])].sort((a, b) => a - b) : [];
      for (const u of ups) if (u > lx - 5 && u < lx + lw + 5) lx = u + 6;
      g.textAlign = o.level[2] ? 'right' : 'left'; g.fillText(o.level[1], o.level[2] ? W - M.r - 4 : lx, Y(o.level[0]) - 5);
    }
    for (const q of o.marks || []) { g.setLineDash([6, 3]); g.strokeStyle = ink('--ink3'); stroke(X(q.x), M.t, X(q.x), H - M.b); g.setLineDash([]); }
    g.save(); g.beginPath(); g.rect(M.l, M.t - 4, W - M.l - M.r + 4, H - M.t - M.b + 8); g.clip();
    if (o.fill) {                                         // the area between two curves
      g.beginPath(); o.fill.a.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](X(x), Y(y))); [...o.fill.b].reverse().forEach(([x, y]) => g.lineTo(X(x), Y(y)));
      g.closePath(); g.fillStyle = o.fill.c; g.globalAlpha = 0.22; g.fill(); g.globalAlpha = 1;
    }
    for (const q of [...o.series].reverse()) {
      g.beginPath(); q.p.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](X(x), Y(y)));
      g.strokeStyle = q.c; g.lineWidth = q.w || 2; g.lineJoin = 'round'; g.setLineDash(q.dash || []); g.stroke(); g.setLineDash([]);
    }
    g.restore();
    if (o.at) {
      g.strokeStyle = ink('--ink3'); g.lineWidth = 1; stroke(X(o.at[0]), M.t, X(o.at[0]), H - M.b);
      g.beginPath(); g.arc(X(o.at[0]), Y(o.at[1]), 5, 0, 7); g.fillStyle = o.marker || o.series[0].c; g.fill(); g.strokeStyle = ink('--bg'); g.lineWidth = 2; g.stroke();
    }
    for (const q of o.marks || []) {                      // the vertical lines' labels (with a subscript), on the side the marker leaves free
      g.font = '600 13px system-ui, sans-serif'; const w = g.measureText(q.t).width, near = o.at && X(o.at[0]) - X(q.x) > -3 && X(o.at[0]) - X(q.x) < w + 18, left = X(q.x) - w - 12, x0 = !near ? X(q.x) + 5 : left >= M.l + 30 ? left : X(o.at[0]) + 6;      // (never at the frame: past the marker instead)
      g.textAlign = 'left'; g.fillStyle = ink('--ink'); g.fillText(q.t, x0, M.t + 12); g.font = '600 10px system-ui, sans-serif'; g.fillText(q.sub || '', x0 + w, M.t + 15);
    }
    // numbered points of the first curve: a badge beside each ([dx, dy] pixels from the point) and, where the plot has room
    // left of `room` (an x value), their texts there; returns whether the texts were drawn
    let told = false;
    if (o.notes && o.notes.length) {
      g.font = '12px system-ui, sans-serif';
      const lines_ = o.notes.flatMap((q, i) => q.t.map((t, j) => [j ? '' : String(i + 1), t])), wide = Math.max(...lines_.map(l => g.measureText(l[1]).width)) + 26, x0 = M.l + 10;
      told = x0 + wide < X(o.room) - 30;
      o.notes.forEach((q, i) => {
        const px = X(q.x), py = Y(q.y), bx = px + q.d[0], by = (q.from === undefined ? py : Y(q.from)) + q.d[1];
        g.strokeStyle = ink('--ink'); g.lineWidth = 1.2; stroke(px, py, bx, by);
        g.beginPath(); g.arc(bx, by, 8.5, 0, 7); g.fillStyle = ink('--bg'); g.fill(); g.stroke();
        g.fillStyle = ink('--ink'); g.font = '600 11px system-ui, sans-serif'; g.textAlign = 'center'; g.fillText(String(i + 1), bx, by + 4);
      });
      if (told) lines_.forEach(([nr, t], i) => {
        const y = Y(o.notesY) + 17 * i + (lines_.slice(0, i + 1).filter(l => l[0]).length - 1) * 7;
        if (nr) { g.beginPath(); g.arc(x0 + 8, y - 4, 8.5, 0, 7); g.strokeStyle = ink('--ink'); g.lineWidth = 1.2; g.stroke(); g.font = '600 11px system-ui, sans-serif'; g.textAlign = 'center'; g.fillStyle = ink('--ink'); g.fillText(nr, x0 + 8, y); }
        g.font = '12px system-ui, sans-serif'; g.textAlign = 'left'; g.fillStyle = ink('--ink'); g.fillText(t, x0 + 24, y);
      });
    }
    return told;
  }
  // turning by hand: dragging over the canvases changes st.rot and st.tilt (degrees); fn after each change
  function turnable(cvs, st, fn) {
    for (const cv of cvs) {
      cv.classList.add('dturn');
      cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); cv._at = [e.clientX, e.clientY]; });
      cv.addEventListener('pointermove', e => {
        if (!cv._at) return;
        st.tilt = Math.min(180, Math.max(0, st.tilt + 0.5 * (e.clientY - cv._at[1])));
        st.rot = ((st.rot - 0.5 * (e.clientX - cv._at[0])) % 360 + 540) % 360 - 180;
        cv._at = [e.clientX, e.clientY];
        fn();
      });
      for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { cv._at = null; });
    }
  }

  // ------------------------------------------------------------------------------------------------ the CTF
  const N = 256, APIX = 2, SHOWN = 160, SMAX = 1 / 5, COPIES = 10, SPREAD = 0.4, NOISE = 0.2;   // noise: sd per pixel, the protein's peak = 1
  // the defocus values of the images combined: one, or COPIES spread over +-SPREAD of the slider's (golden-ratio steps:
  // evenly spaced values bring their rings back in step at some detail size)
  const defoci = (df, mode) => mode !== 'many' ? [df] : Array.from({length: COPIES}, (_, i) => df * (1 - SPREAD + 2 * SPREAD * ((0.5 + i * 0.6180339887) % 1)));
  // what share of each detail is left in the picture on show
  function transfer(s, st) {
    if (st.mode !== 'many') { const c = ctf(s, st.df, st.kv); return st.mode === 'flip' ? Math.abs(c) : c; }
    let w = 0;
    for (const d of defoci(st.df, 'many')) w += ctf(s, d, st.kv) ** 2;
    return w / (w + tau(st));
  }
  const tau = st => st.noise ? 0.8 : 0.15;             // the Wiener filter's noise term

  // how strongly the protein stands out at a defocus: the strength of its image over that of the protein itself (1: every detail
  // comes through whole), counting what the eye sees in a noisy image, detail coarser than 20 Å. power: [[s, the protein's power]]
  const contrast = (power, df, kv) => { let a = 0, b = 0; for (const [s, p] of power) if (s < 1 / 20) { a += p * ctf(s, df, kv) ** 2; b += p; } return Math.sqrt(a / b); };
  function phaseContrastDemo(stage) {
    const n = 512, smax = .2, volts = [120, 200, 300];
    const plot = el('canvas', {className: 'dplot', role: 'img'});
    const rings = panel('Thon rings · CTF²', n, 'Simulated Thon rings');
    const ctx = rings.cv.getContext('2d'), image = ctx.createImageData(n, n);
    // The radius of an edge midpoint is the right edge of the curve. Tabulate the radial
    // model out to the corners once per frame, reusing the pixel-to-radius map.
    const radius = Uint16Array.from({length: n * n}, (_, i) =>
      Math.round(Math.hypot(i % n + .5 - n / 2, Math.floor(i / n) + .5 - n / 2) * 16));
    const report = sentence(), update = perFrame(draw);
    const controls = el('div', {className: 'dctl two'}), state = {};
    const fields = [
      ['phase', 'Phase shift', 0, 180, 1, 60, v => v + '°'],
      ['df', 'Defocus', .2, 4, .01, 1, v => v.toFixed(2) + ' µm'],
      ['voltage', 'Voltage', 0, 2, 1, 2, v => volts[v] + ' kV'],
      ['cs', 'Spherical aberration (Cs)', 0, 5, .01, 2.7, v => v.toFixed(2) + ' mm'],
      ['q', 'Amplitude contrast', 0, .3, .01, .1, v => v.toFixed(2)],
      ['b', 'B-factor envelope', 0, 200, 1, 30, v => v + ' Å²']
    ];
    const inputs = fields.map(([k, label, min, max, step, initial, show]) => {
      state[k] = initial;
      return slider(label, min, max, step, initial, show, v => { state[k] = v; update(); });
    });
    const reset = button('Reset', () => {
      fields.forEach(([k, , , , , initial], i) => inputs[i].set(state[k] = initial));
      update();
    });
    controls.append(...inputs.slice(2));
    stage.append(el('div', {className: 'dctl two'}, ...inputs.slice(0, 2)),
      el('div', {className: 'phase-views'}, el('div', {}, el('div', {className: 'dt'}, 'Signed contrast transfer'), plot), rings.box),
      el('div', {className: 'phase-readout'}, report, reset), controls);

    function draw() {
      const {df, voltage, cs, q, phase, b} = state, kv = volts[voltage];
      const at = s => ctf(s, df * 1e4, kv, cs, q, phase, b);
      const zero = firstZero(df * 1e4, kv, cs, q, phase), low = at(0);
      const marker = light() ? '#b75006' : '#ffb455';
      const ticks = plot.clientWidth < 380 ? [0, .1, .2] : [0, .05, .1, .15, .2];
      lines(plot, {x: [0, smax], y: [-1, 1], xt: ticks.map(s => [s, String(s)]), xl: 'Spatial frequency (Å⁻¹)',
        yt: [[-1, '−1'], [-.5, '−0.5'], [0, '0'], [.5, '0.5'], [1, '1']], level: [0, ''],
        series: [{p: Array.from({length: 1601}, (_, i) => { const s = i * smax / 1600; return [s, at(s)]; }), c: ink('--data')}],
        at: [zero, 0], marker});
      const power = Uint8ClampedArray.from({length: Math.ceil(n * 8 * Math.SQRT2) + 1}, (_, i) => 255 * at(i * smax / (n * 8)) ** 2);
      const d = image.data;
      for (let i = 0; i < radius.length; i++) {
        const j = i * 4;
        d[j] = d[j + 1] = d[j + 2] = power[radius[i]];
        d[j + 3] = 255;
      }
      ctx.putImageData(image, 0, 0);
      ctx.beginPath(); ctx.arc(n / 2, n / 2, n / 2 * zero / smax, 0, 2 * Math.PI);
      ctx.setLineDash([10, 7]); ctx.strokeStyle = '#ffb455'; ctx.lineWidth = 4; ctx.stroke();
      const where = zero.toFixed(4) + ' Å⁻¹ (' + (1 / zero).toFixed(1) + ' Å)';
      const gain = (Math.abs(low) < .0005 ? 0 : low).toFixed(3);
      report.textContent = 'First zero at ' + where + '. Low-frequency transfer ' + gain + '.';
      plot.setAttribute('aria-label', 'Signed CTF. ' + report.textContent);
      rings.cv.setAttribute('aria-label', 'Squared CTF. The dashed circle marks the first dark ring at ' + where + '.');
    }
    new ResizeObserver(update).observe(plot);
    onTheme(update);
    draw();
  }

  function ctfDemo(stage) {
    const st = {df: 15000, kv: 300, mode: 'raw', noise: false};
    const obj = project(atoms(CELERIS_WIKI_MODEL), FRONT, N, APIX, 2.4), top = obj.reduce((a, b) => Math.max(a, b), 0);
    const F = {re: Float64Array.from(obj, v => v / top), im: new Float64Array(N * N)};
    fft2(F.re, F.im, N);
    const freq = new Float32Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++)
      freq[y * N + x] = Math.hypot(x < N / 2 ? x : x - N, y < N / 2 ? y : y - N) / (N * APIX);
    const power = (() => { const h = new Map(); for (let k = 1; k < N * N; k++) { const b = Math.round(freq[k] * 2000); h.set(b, (h.get(b) || 0) + F.re[k] ** 2 + F.im[k] ** 2); } return [...h].map(([b, p]) => [b / 2000, p]); })(), strength = el('canvas', {className: 'dplot low', role: 'img'}); strength.setAttribute('aria-label', 'The contrast of the protein against the defocus');
    const stands = () => { const at = contrast(power, st.df, st.kv); lines(strength, {x: [0, 3], y: [0, 0.3], xt: [0, 0.5, 1, 1.5, 2, 2.5, 3].map(v => [v, v ? v + ' µm' : '0']), yt: [[0, '0 %'], [0.1, '10 %'], [0.2, '20 %'], [0.3, '30 %']], xl: 'defocus', series: [{p: Array.from({length: 121}, (_, i) => [i / 40, contrast(power, i * 250, st.kv)]), c: hue(0)}], at: [st.df / 1e4, at]}); return at; };
    const noises = [];                                  // spectra of the images' noise, made when first needed
    const noiseOf = i => {
      if (!noises[i]) {
        const g = random(11 + i), re = new Float64Array(N * N), im = new Float64Array(N * N);
        for (let k = 0; k < re.length; k++) re[k] = NOISE * normal(g);
        fft2(re, im, N);
        noises[i] = {re, im};
      }
      return noises[i];
    };
    const P = 2 * 264;
    const a = panel('The protein', P, 'The protein seen from one side: beta-galactosidase'),
      b = panel('', P, 'The image at the chosen defocus'), r = panel('Which details get through', P, 'Rings: bright where a detail passes, black where it is lost');
    const plot = el('canvas', {className: 'dplot', tabIndex: 0}), say = el('p', {className: 'dsay'});
    say.setAttribute('aria-live', 'polite');
    plot.setAttribute('role', 'img');
    plot.setAttribute('aria-label', 'The contrast transfer function against detail size; the left and right arrow keys read it');
    let at = null;                                      // the frequency under the pointer

    function pictures() {
      const dfs = defoci(st.df, st.mode), re = new Float64Array(N * N), im = new Float64Array(N * N), t = tau(st);
      const lut = dfs.map(d => Float64Array.from({length: 4096}, (_, i) => ctf(i / 4095 * 0.36, d, st.kv)));
      const ns = st.noise ? dfs.map((_, i) => noiseOf(i)) : null;
      for (let k = 0; k < re.length; k++) {
        const q = Math.round(freq[k] / 0.36 * 4095);
        let x = 0, y = 0, w = 0;
        for (let i = 0; i < dfs.length; i++) {
          const c = lut[i][q], m = st.mode === 'raw' ? 1 : st.mode === 'flip' ? Math.sign(c) : c;
          x += m * (c * F.re[k] + (ns ? ns[i].re[k] : 0));
          y += m * (c * F.im[k] + (ns ? ns[i].im[k] : 0));
          w += c * c;
        }
        const g = st.mode === 'many' ? 1 / (w + t) : 1;
        re[k] = x * g; im[k] = y * g;
      }
      fft2(re, im, N, true);
      // one grey scale for every defocus, so a fainter picture is a fainter protein; combined images are restored to the
      // protein's own scale
      grey(b.cv, re, N, SHOWN, st.mode === 'many' ? 1 : st.noise ? 0.7 : 0.45);
      b.t.textContent = {raw: 'What the microscope records', flip: 'The same image, swaps undone', many: 'Ten images combined'}[st.mode];
    }
    function rings() {
      const g = r.cv.getContext('2d'), n = r.cv.width, d = g.createImageData(n, n), dfs = defoci(st.df, st.mode);
      const lut = Float64Array.from({length: 2048}, (_, i) => dfs.reduce((v, f) => v + ctf(i / 2047 * 1.5 * SMAX, f, st.kv) ** 2, 0) / dfs.length);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const s = Math.hypot(x + 0.5 - n / 2, y + 0.5 - n / 2) / (n / 2) * SMAX, i = 4 * (y * n + x);
        d.data[i] = d.data[i + 1] = d.data[i + 2] = 235 * lut[Math.round(s / (1.5 * SMAX) * 2047)]; d.data[i + 3] = 255 * Math.min(1, Math.max(0, (SMAX - s) / SMAX * n / 2));   // a disc down to 5 Å
      }
      g.putImageData(d, 0, 0);
      if (at !== null) { g.strokeStyle = '#f2b33d'; g.lineWidth = 3; g.beginPath(); g.arc(n / 2, n / 2, at / SMAX * n / 2, 0, 7); g.stroke(); }
    }
    const M = {l: 46, r: 12, t: 12, b: 40};
    function curve() {
      const dpr = window.devicePixelRatio || 1, W = plot.clientWidth, H = plot.clientHeight, g = plot.getContext('2d');
      if (!W) return;
      plot.width = W * dpr; plot.height = H * dpr;
      g.scale(dpr, dpr);
      const X = s => M.l + s / SMAX * (W - M.l - M.r), Y = v => M.t + (1 - v) / 2 * (H - M.t - M.b), w = W - M.l - M.r;
      const blue = light() ? '#2a78d6' : '#3987e5', red = light() ? '#e34948' : '#e66767';
      g.font = '12px system-ui, sans-serif';
      g.fillStyle = ink('--ink3'); g.strokeStyle = ink('--line'); g.lineWidth = 1;
      g.textAlign = 'center';
      for (const a_ of [40, 20, 10, 7, 5]) {
        g.beginPath(); g.moveTo(X(1 / a_), M.t); g.lineTo(X(1 / a_), H - M.b); g.stroke();
        g.textAlign = a_ === 5 ? 'right' : 'center';
        g.fillText(a_ + ' Å', X(1 / a_) + (a_ === 5 ? 8 : 0), H - M.b + 16);
      }
      g.textAlign = 'center'; g.fillText('coarse  ←  size of the detail  →  fine', M.l + w / 2, H - 6);
      g.textAlign = 'right';
      for (const [v, t] of [[1, 'all'], [0, 'none'], [-1, 'all']]) g.fillText(t, M.l - 8, Y(v) + 4);
      const ys = Array.from({length: Math.round(w * 2) + 1}, (_, i) => transfer(i / Math.round(w * 2) * SMAX, st));
      for (const [sign, col] of [[1, blue], [-1, red]]) {
        g.beginPath(); g.moveTo(M.l, Y(0));
        ys.forEach((v, i) => g.lineTo(M.l + i / 2, Y(sign * Math.max(0, sign * v))));
        g.lineTo(M.l + w, Y(0)); g.closePath();
        g.globalAlpha = 0.28; g.fillStyle = col; g.fill(); g.globalAlpha = 1;
        g.save(); g.beginPath(); g.rect(M.l, sign > 0 ? 0 : Y(0), w, sign > 0 ? Y(0) : H); g.clip();
        g.beginPath(); ys.forEach((v, i) => g[i ? 'lineTo' : 'moveTo'](M.l + i / 2, Y(v)));
        g.strokeStyle = col; g.lineWidth = 2; g.lineJoin = 'round'; g.stroke(); g.restore();
      }
      g.strokeStyle = ink('--ink3'); g.lineWidth = 1; g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + w, Y(0)); g.stroke();
      if (at !== null) {
        const v = transfer(at, st);
        g.strokeStyle = ink('--ink'); g.beginPath(); g.moveTo(X(at), M.t); g.lineTo(X(at), H - M.b); g.stroke();
        g.beginPath(); g.arc(X(at), Y(v), 5, 0, 7); g.fillStyle = v < 0 ? red : blue; g.fill(); g.strokeStyle = ink('--bg'); g.lineWidth = 2; g.stroke();
      }
    }
    function words() {
      const um = (st.df / 1e4).toFixed(2), z = zeros(st.df, st.kv, SMAX), pc = Math.round(100 * stands());
      if (at !== null) {
        const v = transfer(at, st), p = Math.round(100 * Math.abs(v)), size = (1 / at).toFixed(1);
        say.textContent = p < 5 ? `Details of ${size} Å: almost nothing gets through.` :
          `Details of ${size} Å: ${p}\u00a0% gets through, ${v < 0 ? 'with bright and dark swapped' : 'the right way round'}.`;
      } else if (st.mode === 'many') say.textContent = `Ten images between ${(st.df * (1 - SPREAD) / 1e4).toFixed(2)} and ${(st.df * (1 + SPREAD) / 1e4).toFixed(2)} µm defocus: what one of them loses, others have.`;
      else if (!st.df) say.textContent = `In focus the protein has only ${pc} % of its full contrast. Electrons pass through it almost unchanged, and a sharp image of something transparent shows nearly nothing.`;
      else if (!z.length) say.textContent = `At ${um} µm the contrast is ${pc} %, and nothing coarser than 5 Å is lost completely.`;
      else say.textContent = `At ${um} µm the contrast is ${pc} %. The first detail size that is lost completely is ${(1 / z[0]).toFixed(1)} Å, and ${z.length === 1 ? 'it is the only one' : `there are ${z.length} of them`} down to 5 Å.`;
    }
    const all = perFrame(() => { pictures(); rings(); curve(); words(); }), probe = perFrame(() => { rings(); curve(); words(); });
    const set = k => v => { st[k] = v; all(); };
    const noise = el('input', {type: 'checkbox'});
    noise.addEventListener('change', () => set('noise')(noise.checked));
    stage.replaceChildren(
      el('div', {className: 'dctl'},
        slider('Defocus', 0, 3, 0.05, st.df / 1e4, v => v ? v.toFixed(2) + ' µm' : 'in focus', v => set('df')(v * 1e4)),
        choice('Show', [['raw', 'As recorded'], ['flip', 'Swaps undone'], ['many', 'Ten images combined']], st.mode, set('mode')),
        choice('Microscope', [['300', '300 kV'], ['200', '200 kV']], '300', v => set('kv')(+v)),
        el('label', {className: 'dchk'}, noise, el('span', {textContent: 'Add noise'}))),
      el('div', {className: 'drow'}, a.box, b.box, r.box),
      el('div', {className: 'dkey'}, el('span', {className: 'k up', textContent: 'right way round'}), el('span', {className: 'k dn', textContent: 'bright and dark swapped'})),
      plot, ...steps('How strongly the protein stands out in one picture (contrast)'), strength, say);
    grey(a.cv, obj.map(v => v / top), N, SHOWN, 1);
    const bar = a.cv.getContext('2d'), u = P / SHOWN / APIX;            // a scale bar of 100 Å
    bar.fillStyle = '#fff'; bar.fillRect(24, P - 34, 100 * u, 6); bar.font = '24px system-ui, sans-serif'; bar.fillText('100 Å', 24, P - 46);
    const point = s => { at = s === null ? null : Math.min(SMAX, Math.max(1 / 200, s)); probe(); };
    for (const t of ['pointerdown', 'pointermove']) plot.addEventListener(t, e => { const q = plot.getBoundingClientRect(); point((e.clientX - q.left - M.l) / (q.width - M.l - M.r) * SMAX); });
    for (const t of ['pointerdown', 'pointermove']) r.cv.addEventListener(t, e => {
      const q = r.cv.getBoundingClientRect(), s = Math.hypot(e.clientX - q.left - q.width / 2, e.clientY - q.top - q.height / 2) / (q.width / 2) * SMAX;
      point(s > SMAX ? null : s);
    });
    for (const c of [plot, r.cv]) c.addEventListener('pointerleave', () => point(null));
    plot.addEventListener('blur', () => point(null));
    plot.addEventListener('keydown', e => {
      const d = {ArrowRight: 1, ArrowLeft: -1}[e.key];
      if (d) { e.preventDefault(); point((at === null ? 0.05 : at) + d * 0.001); }
    });
    new ResizeObserver(probe).observe(plot); new ResizeObserver(() => stands()).observe(strength);
    window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', all);
    all();
  }

  // ------------------------------------------------------------------------------------------------ averaging
  const STEPS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000];
  const ERRORS = {good: [0, 0], small: [8, 5], none: [null, 10]};      // sd of the angle (degrees; null: any) and shift (Å)
  // the averages of the first STEPS[k] noisy copies of img: the noise as the running sum of independent noise, the
  // misplaced copies one by one up to 500 (their mean has settled by then)
  function averages(img, n, apix, snr, mode, seed = 5) {
    const g = random(seed), [sa, ss] = ERRORS[mode], sd = Math.sqrt(variance(img) / snr), sig = new Float64Array(n * n), noise = new Float64Array(n * n), t = new Float32Array(n * n), out = [];
    let have = 0, done = 0;
    for (const N_ of STEPS) {
      for (; mode !== 'good' && have < Math.min(N_, 500); have++) {
        turned(img, n, sa === null ? 360 * g() : sa * normal(g), ss / apix * normal(g), ss / apix * normal(g), t);
        for (let i = 0; i < sig.length; i++) sig[i] += t[i];
      }
      const w = sd * Math.sqrt(N_ - done);
      for (let i = 0; i < noise.length; i++) noise[i] += w * normal(g);
      done = N_;
      out.push(Float32Array.from(noise, (v, i) => (mode === 'good' ? img[i] : sig[i] / have) + v / N_));
    }
    return out;
  }
  // only the detail between 50 and 10 Å: what tells one view of the protein from a disc of its size
  function detail(img, n, apix) {
    const re = Float64Array.from(img), im = new Float64Array(n * n);
    fft2(re, im, n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const s = Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n) / (n * apix), w = +(s > 1 / 50 && s < 1 / 10);
      re[y * n + x] *= w; im[y * n + x] *= w;
    }
    fft2(re, im, n, true);
    return re;
  }
  const variance = a => { let m = 0, v = 0; for (const x of a) m += x; m /= a.length; for (const x of a) v += (x - m) ** 2; return v / a.length; };

  function averagingDemo(stage) {
    const n = 128, apix = 2, st = {k: 0, mode: 'good'}, cache = {};
    const img = project(atoms(CELERIS_WIKI_MODEL), FRONT, n, apix, 2.4), top = img.reduce((a, b) => Math.max(a, b), 0);
    for (let i = 0; i < img.length; i++) img[i] /= top;
    const fine = detail(img, n, apix);
    const get = m => cache[m] || (cache[m] = averages(img, n, apix, 0.02, m).map(a => ({a, cc: Math.max(0, correlation(detail(a, n, apix), fine))})));
    const P = 528, a = panel('One particle image', P, 'One noisy image of the protein'), b = panel('', P, 'The average of the chosen number of images'), c = panel('The protein', P, 'The protein without noise');
    const plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence();
    plot.setAttribute('aria-label', 'How much the average looks like the protein, against the number of images');
    const draw = perFrame(() => {
      const all = get(st.mode), N_ = STEPS[st.k], num = N_.toLocaleString('en-US');
      b.t.textContent = N_ === 1 ? 'Nothing averaged yet' : `${num} images averaged`;
      grey(b.cv, all[st.k].a, n, n, Math.max(1, 2.5 * Math.sqrt(variance(all[st.k].a))));
      const pts = x => x.map((v, i) => [Math.log10(STEPS[i]), v.cc]);
      lines(plot, {x: [0, 4], y: [0, 1], xt: [[0, '1'], [1, '10'], [2, '100'], [3, '1,000'], [4, '10,000']], yt: [[0, 'none'], [0.5, 'half'], [1, 'full']],
        xl: 'number of images averaged', at: [Math.log10(N_), all[st.k].cc],
        series: [{p: pts(all), c: hue(0)}, ...(st.mode === 'good' ? [] : [{p: pts(get('good')), c: ink('--ink3'), dash: [4, 4]}])]});
      const less = Math.sqrt(N_), fade = `${num} images: the noise is ${less < 10 ? less.toFixed(1) : Math.round(less)} times weaker than in one image.`;
      say.textContent = N_ === 1 ? 'One image: the noise hides the protein.' : st.mode === 'good' ? fade :
        fade + (st.mode === 'small' ? ' The fine detail stays blurred, because the images do not lie exactly on top of each other.' : ' But the protein is smeared into a disc, however many images are added.');
    });
    stage.replaceChildren(
      el('div', {className: 'dctl'},
        slider('Images averaged', 0, STEPS.length - 1, 1, 0, v => STEPS[v].toLocaleString('en-US'), v => { st.k = v; draw(); }),
        choice('How well the images are lined up', [['good', 'Perfectly'], ['small', 'Small errors'], ['none', 'Not at all']], st.mode, v => { st.mode = v; draw(); })),
      el('div', {className: 'drow'}, a.box, b.box, c.box), key(['up', 'likeness to the protein, in details of 10 to 50 Å'], ['ref', 'if lined up perfectly']), plot, say);
    const one = get('good')[0].a;
    grey(a.cv, one, n, n, 2.5 * Math.sqrt(variance(one)));
    grey(c.cv, img, n, n, 1); scaleBar(c.cv, P / n / apix);
    new ResizeObserver(draw).observe(plot); onTheme(draw); draw();
  }

  // ------------------------------------------------------------------------------------------------ projections
  // the backbone seen along the beam: the image's x to the right and y down, so the beam goes into the screen
  function backbone(cv, xyz, per, A, pxPerA) {
    const g = cv.getContext('2d'), P = cv.width, seg = [];
    g.clearRect(0, 0, P, P);
    let before = null;
    for (let i = 0; i < xyz.length; i += 3) {
      const [X, Y, Z] = [xyz[i], xyz[i + 1], xyz[i + 2]], q = [A[0] * X + A[1] * Y + A[2] * Z, A[3] * X + A[4] * Y + A[5] * Z, A[6] * X + A[7] * Y + A[8] * Z];
      if (before && i % per && Math.hypot(X - xyz[i - 3], Y - xyz[i - 2], Z - xyz[i - 1]) < 4.5) seg.push([before, q, Math.floor(i / per)]);
      before = q;
    }
    seg.sort((a, b) => b[0][2] - a[0][2]);
    g.lineCap = 'round';
    for (const [a, b, c] of seg) {
      const near = Math.min(1, Math.max(0, 0.5 - a[2] / 180));        // 0 far .. 1 near
      g.globalAlpha = 0.25 + 0.75 * near; g.strokeStyle = hue(c); g.lineWidth = 3 + 4 * near;
      g.beginPath(); g.moveTo(P / 2 + a[0] * pxPerA, P / 2 + a[1] * pxPerA); g.lineTo(P / 2 + b[0] * pxPerA, P / 2 + b[1] * pxPerA); g.stroke();
    }
    g.globalAlpha = 1;
  }
  // a globe seen from a fixed place, for things given in the map's frame; fn(point) -> [x, y, depth < 0 = in front]
  const GLOBE = euler(35, 68, 90);
  function globe(cv) {
    const g = cv.getContext('2d'), P = cv.width, R = 0.44 * P;
    const at = ([X, Y, Z]) => { const A = GLOBE; return [P / 2 + R * (A[0] * X + A[1] * Y + A[2] * Z), P / 2 + R * (A[3] * X + A[4] * Y + A[5] * Z), A[6] * X + A[7] * Y + A[8] * Z]; };
    g.clearRect(0, 0, P, P); g.lineWidth = 2; g.strokeStyle = ink('--line');
    g.beginPath(); g.arc(P / 2, P / 2, R, 0, 7); g.stroke();
    for (const f of [t => [Math.cos(t), Math.sin(t), 0], t => [0, Math.cos(t), Math.sin(t)], t => [Math.cos(t), 0, Math.sin(t)]]) {
      g.beginPath(); for (let i = 0; i <= 72; i++) { const [x, y] = at(f(i * Math.PI / 36)); g[i ? 'lineTo' : 'moveTo'](x, y); } g.stroke();
    }
    return {g, at};
  }
  // the plane through the centre that the image at orientation A fills
  function plane(G, A, alpha) {
    const {g, at} = G;
    g.beginPath();
    for (let i = 0; i <= 72; i++) { const c = Math.cos(i * Math.PI / 36), s = Math.sin(i * Math.PI / 36), [x, y] = at([c * A[0] + s * A[3], c * A[1] + s * A[4], c * A[2] + s * A[5]]); g[i ? 'lineTo' : 'moveTo'](x, y); }
    g.globalAlpha = alpha; g.fillStyle = hue(0); g.fill(); g.globalAlpha = Math.min(1, 2.5 * alpha); g.strokeStyle = hue(0); g.lineWidth = 2; g.stroke(); g.globalAlpha = 1;
  }

  function projectionDemo(stage) {
    const n = 128, apix = 1.8, st = {rot: 0, tilt: 90, chains: 4}, sets = {4: atoms(CELERIS_WIKI_MODEL), 1: centred(atoms(CELERIS_WIKI_MODEL, 1))}, kept = [], per = CELERIS_WIKI_MODEL.length;
    const P = 528, a = panel('The protein (drag to turn it)', P, 'The protein in 3D'), b = panel('Its picture', P, 'The projection of the protein'), c = panel('The slice this picture measures', P, 'A globe with the plane that the picture fills');
    const say = sentence();
    const draw = perFrame(() => {
      const A = euler(st.rot, st.tilt, 90), xyz = sets[st.chains];
      backbone(a.cv, xyz, per, A, P / n / apix);
      const img = project(xyz, A, n, apix, 2.4);
      grey(b.cv, img, n, n, st.chains === 4 ? 24 : 16);
      const G = globe(c.cv);
      kept.forEach(K => plane(G, K, 0.1));
      plane(G, A, 0.35);
      turn.set(Math.round(st.rot)); tip.set(Math.round(st.tilt));
      say.textContent = kept.length ? `${kept.length + 1} pictures: ${kept.length + 1} slices through the same centre. Enough of them fill the whole ball.` : 'One picture measures one flat slice through the centre of the ball, and nothing above or below it.';
    });
    const turn = slider('Turn', -180, 180, 1, 0, v => v + '°', v => { st.rot = v; draw(); }), tip = slider('Tip', 0, 180, 1, 90, v => v + '°', v => { st.tilt = v; draw(); });
    stage.replaceChildren(
      el('div', {className: 'dctl two'}, turn, tip,
        choice('Protein', [['4', 'All four chains'], ['1', 'One chain']], '4', v => { st.chains = +v; draw(); }),
        button('Keep this slice', () => { kept.push(euler(st.rot, st.tilt, 90)); draw(); }), button('Clear', () => { kept.length = 0; draw(); })),
      el('div', {className: 'drow'}, a.box, b.box, c.box), say);
    turnable([a.cv], st, draw); onTheme(draw); draw();
  }

  // ------------------------------------------------------------------------------------------------ 2D classification
  // expectation-maximisation over class and in-plane angle (no shifts, no CTF, known noise): images x, n x n each
  const ANGLES = 72, angleAt = h => (h % ANGLES + 0.5) * 360 / ANGLES;      // half a step off: at 0, 90, .. degrees nothing is interpolated, and noise would score differently
  class EM {
    constructor({n, images, sd, K, seed}) {
      Object.assign(this, {n, images, sd, K, round: 0});
      this.px = [];
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (Math.hypot(x - n / 2, y - n / 2) < n / 2 - 1) this.px.push(y * n + x);
      this.flat = images.map(im => Float32Array.from(this.px, i => im[i]));
      const g = random(seed);
      this.classes = Array.from({length: K}, () => {       // the start: 12 images averaged as they lie
        const c = new Float32Array(n * n);
        for (let k = 0; k < 12; k++) { const im = images[Math.floor(g() * images.length)]; for (const i of this.px) c[i] += im[i] / 12; }
        return c;
      });
      this.share = new Array(K).fill(1 / K);
    }
    prepare() {                                              // every class at every angle, and empty sums
      const {n, px, K} = this, M = px.length, H = K * ANGLES, t = new Float32Array(n * n); Object.assign(this, {refs: [], half: new Float64Array(H), sums: [], w: new Float64Array(H), best: []});
      for (let h = 0; h < H; h++) {
        turned(this.classes[Math.floor(h / ANGLES)], n, angleAt(h), 0, 0, t);
        const r = Float32Array.from(px, i => t[i]);
        let p = 0; for (let i = 0; i < M; i++) p += r[i] * r[i];
        this.refs.push(r); this.half[h] = p / 2; this.sums.push(new Float32Array(M));
      }
    }
    judge(i) {                                               // the log-likelihood of image i for every class and angle, and its shares
      const x = this.flat[i], H = this.refs.length, lp = new Float64Array(H), v = this.sd * this.sd, q = new Float64Array(H), share = new Array(this.K).fill(0); let top = -Infinity, at = 0, z = 0;
      for (let h = 0; h < H; h++) { const r = this.refs[h]; let d = 0; for (let k = 0; k < x.length; k++) d += x[k] * r[k]; lp[h] = (d - this.half[h]) / v; if (lp[h] > top) { top = lp[h]; at = h; } }
      for (let h = 0; h < H; h++) { q[h] = Math.exp(lp[h] - top); z += q[h]; } const least = 1e-3 * z; z = 0; for (let h = 0; h < H; h++) { if (q[h] < least) q[h] = 0; z += q[h]; }      // shares below 0.1 % are left out, the others add up to 1
      for (let h = 0; h < H; h++) { q[h] /= z; share[Math.floor(h / ANGLES)] += q[h]; }
      return {lp, at, q, share};
    }
    add(i, {q, at}) { const x = this.flat[i]; this.best[i] = at; for (let h = 0; h < q.length; h++) { this.w[h] += q[h]; if (q[h]) { const s = this.sums[h]; for (let k = 0; k < x.length; k++) s[k] += q[h] * x[k]; } } }
    weight(k) { let W = 0; for (let a = 0; a < ANGLES; a++) W += this.w[k * ANGLES + a]; return W; }
    partial() {                                              // the averages so far: every image turned back by each angle, by its probability
      const {n, px} = this, t = new Float32Array(n * n);
      return this.classes.map((_, k) => {
        const c = new Float32Array(n * n), W = this.weight(k);
        for (let a = 0; a < ANGLES; a++) {
          const h = k * ANGLES + a; if (!this.w[h]) continue;
          t.fill(0); px.forEach((i, j) => { t[i] = this.sums[h][j]; });
          const b = turned(t, n, -angleAt(a)); for (let i = 0; i < c.length; i++) c[i] += b[i];
        }
        return c.map(v => v / (W + 1));
      });
    }
    finish() { this.classes = this.partial(); this.share = this.classes.map((_, k) => this.weight(k) / this.flat.length); this.round++; }
    step() { this.prepare(); this.flat.forEach((_, i) => this.add(i, this.judge(i))); this.finish(); }
  }
  const VIEWS = [['front', FRONT], ['side', euler(90, 90, 0)], ['top', euler(0, 0, 90)]];
  // `each` images of every view at random in-plane angles, with noise
  function viewImages(model, n, apix, snr, each, seed = 3) {
    const g = random(seed), xyz = atoms(model), views = VIEWS.map(([, A]) => { const v = project(xyz, A, n, apix, 4), m = v.reduce((a, b) => a + b, 0) / v.length; return v.map(x => x - m); });
    const sd = Math.sqrt(variance(views[0]) / snr), images = [], truth = [];
    for (let i = 0; i < each * views.length; i++) {
      const im = turned(views[i % views.length], n, 360 * g());
      for (let k = 0; k < im.length; k++) im[k] += sd * normal(g);
      images.push(im); truth.push(i % views.length);
    }
    return {images, truth, sd, views};
  }

  function classDemo(stage) {
    const n = 48, apix = 4.5, EACH = 100, ROUNDS = 25, P = 320, st = {K: 3, snr: 0.1, seed: 4, i: 1, turn: 0};
    let em = null, data = null, B = null, upTo = ANGLES, added = 0, cls = [], sums = [];
    const a = panel('', P, 'One noisy picture'), back = panel('', P, 'The picture turned back'), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence(), top = el('div', {className: 'drow'}), low = el('div', {className: 'drow'}), [one, two] = steps('Compare one picture with every class, turned to every angle', ''), legend = el('div', {className: 'dkey'});
    plot.setAttribute('aria-label', 'How well the picture fits each class at each angle');
    const show = (p, v) => grey(p.cv, v, n, n, 4 * Math.sqrt(variance(v)) || 1), pc = v => Math.round(100 * v) + ' %';
    const refs = () => cls.forEach((c, k) => { show(c, turned(em.classes[k], n, st.turn)); c.t.textContent = `Class ${k + 1}, turned ${st.turn}°`; });
    const curve = () => { if (!B) return; const lo = Math.min(...B.lp), hi = Math.max(...B.lp), y = v => (v - lo) / (hi - lo), k0 = Math.floor(B.at / ANGLES), s = Array.from({length: st.K}, (_, k) => ({p: Array.from({length: upTo}, (_, j) => [angleAt(j), y(B.lp[k * ANGLES + j])]), c: hue(k)})); if (upTo === ANGLES) s.unshift(s.splice(k0, 1)[0]); lines(plot, {x: [0, 360], y: [-0.05, 1.12], xt: [0, 90, 180, 270, 360].map(v => [v, v + '°']), yt: [[0, 'worst'], [1, 'best']], xl: 'the class turned by this angle', series: s, at: upTo === ANGLES ? [angleAt(B.at), 1] : null}); };
    const averages_ = () => { const now = em.partial(); sums.forEach((c, k) => { const w = Math.round(em.weight(k)); if (w) { show(c, now[k]); c.t.textContent = `New average ${k + 1}: ${many(w, 'picture')}`; } else { const g = c.cv.getContext('2d'); g.fillStyle = light() ? '#e4e8ec' : '#1b2228'; g.fillRect(0, 0, P, P); c.t.textContent = `New average ${k + 1}: empty`; } }); two.textContent = `Turn it back and add it to the new averages (${added} of ${em.flat.length} pictures added)`; };
    const meet = () => { B = em.judge(st.i); show(a, data.images[st.i]); a.t.textContent = `Picture ${st.i + 1} of ${em.flat.length}`; };
    const turnBack = () => { show(back, turned(data.images[st.i], n, -angleAt(B.at))); back.t.textContent = `Picture turned back by ${angleAt(B.at)}°`; };
    const verdict = () => `Picture ${st.i + 1} fits class ${Math.floor(B.at / ANGLES) + 1} best, turned by ${angleAt(B.at)}°. Probability of each class: ${B.share.map((v, k) => `${k + 1}: ${pc(v)}`).join(', ')}. The picture is shared out in these parts.`;
    function* watch() {
      if (added >= em.flat.length) next(); st.i = added; meet(); say.textContent = `Every class is turned through ${ANGLES} angles. At each one the program asks how well it explains the picture.`;
      for (upTo = 1; upTo < ANGLES; upTo++) { st.turn = angleAt(upTo - 1); refs(); curve(); yield 28; }
      upTo = ANGLES; st.turn = angleAt(B.at); refs(); curve(); turnBack(); say.textContent = verdict(); yield 500; em.add(st.i, B); added++; averages_();
    }
    function next() { em.finish(); em.prepare(); added = 0; }          // the new averages become the classes
    function* round() {
      if (added >= em.flat.length) { next(); averages_(); refs(); yield 250; }
      upTo = ANGLES; while (added < em.flat.length) { st.i = added; B = em.judge(st.i); em.add(st.i, B); added++; if (added % 20 === 0) { meet(); st.turn = angleAt(B.at); refs(); curve(); turnBack(); averages_(); say.textContent = `Round ${em.round + 1}: ${added} pictures have been compared, turned back and added.`; yield 20; } }
      say.textContent = `Round ${em.round + 1} is complete. The new averages are the classes of the next round.`; yield 450;
    }
    function* rounds() { while (em.round < ROUNDS - 1) yield* round(); yield* round(); say.textContent = 'Finished. Each average holds the pictures that fitted it, all turned the same way round.'; }
    const idle = fn => () => { if (!run.busy) fn(); }, go = button('Watch one picture', () => { if (run.busy) return halt(); run.start(watch()); }), run = runner(go, ['Watch one picture', 'Stop']), halt = () => { run.stop(); upTo = ANGLES; meet(); st.turn = angleAt(B.at); refs(); curve(); turnBack(); averages_(); say.textContent = `Stopped. ${added} of ${em.flat.length} pictures are in the new averages. ${verdict()}`; };
    function fresh(newData = false) {
      run.stop(); if (newData || !data) data = viewImages(CELERIS_WIKI_MODEL, n, apix, st.snr, EACH);
      em = new EM({n, images: data.images, sd: data.sd, K: st.K, seed: st.seed}); em.prepare(); added = 0; st.i = 0; upTo = ANGLES;
      if (cls.length !== st.K) { cls = Array.from({length: st.K}, () => panel('', P, 'A class, turned')); sums = cls.map(() => panel('', P, 'A new average')); for (const r of [top, low]) r.className = 'drow ' + ['', '', '', 'four', 'five'][st.K]; top.replaceChildren(a.box, ...cls.map(c => c.box)); low.replaceChildren(back.box, ...sums.map(c => c.box)); legend.replaceChildren(...cls.map((_, k) => { const s = el('span', {className: 'k', textContent: `class ${k + 1}`}); s.style.setProperty('--k', hue(k)); return s; })); }
      meet(); st.turn = angleAt(B.at); refs(); curve(); turnBack(); averages_(); say.textContent = 'The first classes are 12 random pictures each, averaged as they lie, so they are only blurs. ' + verdict();
    }
    stage.replaceChildren(
      el('div', {className: 'dctl'}, go, button('All pictures: one round', idle(() => run.start(round()))), button('Run to the end', idle(() => { if (em.round >= ROUNDS - 1 && added >= em.flat.length) fresh(); run.start(rounds()); })), button('New first guess', () => { st.seed++; fresh(); }),
        choice('Classes', [['2', '2'], ['3', '3'], ['4', '4']], '3', v => { st.K = +v; fresh(); }), choice('Noise', [['0.3', 'Little'], ['0.1', 'Medium'], ['0.01', 'Too much']], '0.1', v => { st.snr = +v; fresh(true); })),
      one, top, legend, plot, two, low, say);
    new ResizeObserver(curve).observe(plot); onTheme(() => { curve(); averages_(); }); fresh(true);
  }

  // ------------------------------------------------------------------------------------------------ reconstruction
  const RN = 64, RAPIX = 4, VIEWSTEPS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 400];
  // orientation i of a set: every direction, a ring of side views about the map's z axis, or within 12 degrees of one view
  function orientation(kind, g) {
    const psi = 360 * g();
    if (kind === 'ring') return euler(360 * g(), 90, psi);
    if (kind === 'all') return euler(360 * g(), Math.acos(2 * g() - 1) * 180 / Math.PI, psi);
    const r = 12 * Math.sqrt(g()), a = 2 * Math.PI * g();
    return euler(r * Math.cos(a), 90 + r * Math.sin(a), psi);
  }
  const shell = (x, y, z, n) => Math.min(n - 1, Math.round(Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n, z < n / 2 ? z : z - n)));
  // the images' transforms (centre at the origin), with white noise of sd `noise` x the projection's
  function slices(xyz, kind, count, noise, seed = 9) {
    const g = random(seed), n = RN, out = [], pw = new Float64Array(n), ct = new Float64Array(n);
    let nv = 0;
    for (let i = 0; i < count; i++) {
      const A = orientation(kind, g), im = project(xyz, A, n, RAPIX, 4), sd = noise * Math.sqrt(variance(im)), re = Float64Array.from(im, v => v + (noise ? sd * normal(g) : 0)), q = new Float64Array(n * n);
      fft2(re, q, n);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if ((x + y) & 1) { re[y * n + x] *= -1; q[y * n + x] *= -1; }
      nv += sd * sd * n * n / count;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const k = shell(x, y, 0, n), j = y * n + x; pw[k] += re[j] ** 2 + q[j] ** 2; ct[k]++; }
      out.push({A, re, im: q, nv: sd * sd * n * n});
    }
    // the Wiener term per shell: the noise's power over the signal's, the signal's = what the images have above the noise
    out.nv = nv;                                      // the noise's power per frequency, the mean of the images'
    out.wiener = pw.map((v, k) => 0.1 + Math.min(1e3, nv / Math.max(v / Math.max(1, ct[k]) - nv, 1e-3 * nv + 1e-12)));
    return out;
  }
  // back-projection: the first `count` slices into the 3D transform at their orientations (trilinear), divided by the weight
  function reconstruct(sl, count = sl.length, lim = RN / 2 - 2, wiener = sl.wiener) {
    const n = RN, m = n * n, re = new Float64Array(m * n), im = new Float64Array(m * n), w = new Float64Array(m * n), rmax = Math.ceil(lim);
    for (const {A, re: a, im: b, w: part = 1} of sl.slice(0, count)) for (let y = -rmax; y <= rmax; y++) for (let x = -rmax; x <= rmax; x++) {
      if (x * x + y * y > lim * lim) continue;
      const i = ((y + n) % n) * n + (x + n) % n, X = A[0] * x + A[3] * y + n, Y = A[1] * x + A[4] * y + n, Z = A[2] * x + A[5] * y + n, fx = Math.floor(X), fy = Math.floor(Y), fz = Math.floor(Z), dx = X - fx, dy = Y - fy, dz = Z - fz;
      for (let c = 0; c < 8; c++) {
        const p = c & 1, q = (c >> 1) & 1, r = c >> 2, t = part * (p ? dx : 1 - dx) * (q ? dy : 1 - dy) * (r ? dz : 1 - dz), k = ((fz + r) % n) * m + ((fy + q) % n) * n + (fx + p) % n;
        re[k] += t * a[i]; im[k] += t * b[i]; w[k] += t;
      }
    }
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) { const s = ((x + y + z) & 1 ? -1 : 1) / (w[k] + wiener[shell(x, y, z, n)]); re[k] *= s; im[k] *= s; }
    fft3(re, im, n, true);
    const sinc2 = Float64Array.from({length: n}, (_, i) => { const u = Math.PI * (i - n / 2) / n; return u ? (Math.sin(u) / u) ** 2 : 1; });      // the interpolation's fall-off
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) re[k] = Math.hypot(x - n / 2, y - n / 2, z - n / 2) < n / 2 - 2 ? re[k] / (sinc2[x] * sinc2[y] * sinc2[z]) : 0;
    return re;
  }
  function density(xyz, sigma = 4) {
    const n = RN, v = new Float64Array(n ** 3), R = 4;
    for (let i = 0; i < xyz.length; i += 3) {
      const c = [0, 1, 2].map(k => xyz[i + k] / RAPIX + n / 2), o = c.map(Math.round), e = c.map((u, k) => Float64Array.from({length: 2 * R + 1}, (_, j) => Math.exp(-(((o[k] + j - R - u) * RAPIX / sigma) ** 2) / 2)));
      for (let z = 0; z <= 2 * R; z++) for (let y = 0; y <= 2 * R; y++) for (let x = 0; x <= 2 * R; x++) v[((o[2] + z - R) * n + o[1] + y - R) * n + o[0] + x - R] += e[2][z] * e[1][y] * e[0][x];
    }
    return v;
  }
  // the value above which `count` voxels lie: every map is drawn with the same volume
  const levelFor = (v, count) => Float64Array.from(v).sort()[v.length - count];
  // the surface of map v at `level`, lit from the viewer's upper left, at orientation A (the beam into the screen)
  function surface(cv, v, level, A) {
    const n = RN, G = 176, m = n * n, t = el('canvas', {width: G, height: G}), c = t.getContext('2d'), d = c.createImageData(G, G), R = 27, rgb = light() ? [86, 140, 196] : [122, 176, 226];
    const at = (x, y, z) => {
      const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
      if (i < 0 || j < 0 || k < 0 || i > n - 2 || j > n - 2 || k > n - 2) return 0;
      const a = x - i, b = y - j, e = z - k, q = (k * n + j) * n + i;
      return (1 - e) * ((1 - b) * ((1 - a) * v[q] + a * v[q + 1]) + b * ((1 - a) * v[q + n] + a * v[q + n + 1])) + e * ((1 - b) * ((1 - a) * v[q + m] + a * v[q + m + 1]) + b * ((1 - a) * v[q + m + n] + a * v[q + m + n + 1]));
    };
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const u = (x + 0.5 - G / 2) / G * 2 * R, s = (y + 0.5 - G / 2) / G * 2 * R, far = R * R - u * u - s * s;
      if (far <= 0) continue;
      const W = Math.sqrt(far), ox = A[0] * u + A[3] * s + n / 2, oy = A[1] * u + A[4] * s + n / 2, oz = A[2] * u + A[5] * s + n / 2;
      let last = 0;
      for (let w = -W; w <= W; w += 0.7) {
        const f = at(ox + A[6] * w, oy + A[7] * w, oz + A[8] * w);
        if (f < level) { last = f; continue; }
        const h = w - 0.7 * (f - level) / Math.max(1e-9, f - last), X = ox + A[6] * h, Y = oy + A[7] * h, Z = oz + A[8] * h;
        const gx = at(X - 1, Y, Z) - at(X + 1, Y, Z), gy = at(X, Y - 1, Z) - at(X, Y + 1, Z), gz = at(X, Y, Z - 1) - at(X, Y, Z + 1), l = Math.hypot(gx, gy, gz) || 1;
        const nx = (A[0] * gx + A[1] * gy + A[2] * gz) / l, ny = (A[3] * gx + A[4] * gy + A[5] * gz) / l, nz = (A[6] * gx + A[7] * gy + A[8] * gz) / l;
        const lit = (0.28 + 0.8 * Math.max(0, -0.4 * nx - 0.5 * ny - 0.77 * nz)) * (0.72 - 0.28 * h / R), i = 4 * (y * G + x);
        for (let k = 0; k < 3; k++) d.data[i + k] = rgb[k] * lit * 1.25;
        d.data[i + 3] = 255;
        break;
      }
    }
    c.putImageData(d, 0, 0);
    const g = cv.getContext('2d'); g.clearRect(0, 0, cv.width, cv.height); g.imageSmoothingQuality = 'high'; g.drawImage(t, 0, 0, cv.width, cv.height);
  }

  function reconstructDemo(stage) {
    const xyz = atoms(CELERIS_WIKI_MODEL), st = {k: 0, kind: 'all', noise: true, rot: 0, tilt: 90}, cache = {}, truth = density(xyz), VOX = 9000, tl = levelFor(truth, VOX);
    const P = 528, a = panel('Where the pictures were taken from', P, 'A globe with one dot per viewing direction'), b = panel('', P, 'The map made from the pictures'), c = panel('The real protein (drag to turn)', P, 'The map of the protein itself'), say = sentence();
    let map = null, ml = 0, cc = 0;
    const get = () => { const id = st.kind + st.noise; return cache[id] || (cache[id] = slices(xyz, st.kind, VIEWSTEPS.at(-1), st.noise ? 1.5 : 0)); };
    const show = () => {
      const A = euler(st.rot, st.tilt, 90), N_ = VIEWSTEPS[st.k], {g, at} = globe(a.cv);
      for (const s of get().slice(0, N_)) {
        const [x, y, z] = at([s.A[6], s.A[7], s.A[8]]);
        g.globalAlpha = z < 0 ? 1 : 0.3; g.fillStyle = hue(0); g.beginPath(); g.arc(x, y, N_ > 50 ? 6 : 9, 0, 7); g.fill();
      }
      g.globalAlpha = 1;
      surface(b.cv, map, ml, A); surface(c.cv, truth, tl, A);
    };
    const turn = perFrame(show), make = perFrame(() => {
      const N_ = VIEWSTEPS[st.k];
      map = reconstruct(get(), N_); ml = levelFor(map, VOX); cc = correlation(map, truth);
      b.t.textContent = `Your map, from ${N_} picture${N_ > 1 ? 's' : ''}`;
      say.textContent = `The map and the real protein agree to ${Math.round(100 * cc)}\u00a0%. ` + (N_ === 1 ? 'One picture says nothing about depth.' : st.kind === 'one' && N_ >= 50 ? 'More pictures from the same side do not add what is missing: turn the map to see it stretched.' : '');
      show();
    });
    const noise = el('input', {type: 'checkbox', checked: true});
    noise.addEventListener('change', () => { st.noise = noise.checked; make(); });
    stage.replaceChildren(
      el('div', {className: 'dctl'},
        slider('Pictures', 0, VIEWSTEPS.length - 1, 1, 0, v => String(VIEWSTEPS[v]), v => { st.k = v; make(); }),
        choice('Taken from', [['all', 'Every direction'], ['ring', 'A ring around it'], ['one', 'One side only']], 'all', v => { st.kind = v; make(); }),
        el('label', {className: 'dchk'}, noise, el('span', {textContent: 'Noise'})),
        button('Turn left', () => { st.rot -= 30; turn(); }), button('Turn right', () => { st.rot += 30; turn(); })),
      el('div', {className: 'drow'}, a.box, b.box, c.box), say);
    turnable([b.cv, c.cv], st, turn); onTheme(() => map && turn()); make();
  }

  // ------------------------------------------------------------------------------------------------ resolution
  const FN = 256, FAPIX = 1.2, FB = 175, FC = 8e-4;
  // the signal-to-noise ratio of a half map at frequency s: falls with a B-factor of FB, higher for the coarse shape
  const halfSnr = (particles, s) => particles / 2 * FC * Math.exp(-FB * s * s / 2) * (1 + 60 * Math.exp(-s * s / 0.004));
  // correlation of two spectra per ring of radius k (cycles per box), as the FSC per shell
  function ringCorrelation(a, b, n) {
    const ab = new Float64Array(n / 2), aa = new Float64Array(n / 2), bb = new Float64Array(n / 2);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const k = Math.round(Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n)), i = y * n + x;
      if (k < n / 2) { ab[k] += a.re[i] * b.re[i] + a.im[i] * b.im[i]; aa[k] += a.re[i] ** 2 + a.im[i] ** 2; bb[k] += b.re[i] ** 2 + b.im[i] ** 2; }
    }
    return Array.from(ab, (v, k) => v / (Math.sqrt(aa[k]) * Math.sqrt(bb[k]) || 1));
  }
  // the last ring before the curve first falls below the threshold (celeris.maputil.resolution_from_fsc), or null: it never does
  const firstBelow = (f, t = 0.143) => { for (let k = 1; k < f.length; k++) if (f[k] < t) return k - 1; return null; };
  // a slab of the protein, its spectrum, three noise spectra with the protein's power per ring, and the two masks
  function fscWorld(model) {
    const n = FN, spec = img => { const s = {re: Float64Array.from(img), im: new Float64Array(n * n)}; fft2(s.re, s.im, n); return s; };
    const img = project(atoms(model), FRONT, n, FAPIX, 1.1, X => Math.abs(X) < 9), F = spec(img), ring = new Uint16Array(n * n), pw = new Float64Array(n), ct = new Float64Array(n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = y * n + x, k = Math.round(Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n)); ring[i] = k; pw[k] += F.re[i] ** 2 + F.im[i] ** 2; ct[k]++; }
    const noise = [21, 22, 23].map(seed => {
      const g = random(seed), w = spec(Float64Array.from({length: n * n}, () => normal(g)));
      for (let i = 0; i < n * n; i++) { const s = Math.sqrt(pw[Math.max(1, ring[i])] / ct[Math.max(1, ring[i])]) / n; w.re[i] *= s; w.im[i] *= s; }
      return w;
    });
    const blur = sigma => { const s = spec(img); for (let i = 0; i < n * n; i++) { const e = Math.exp(-2 * (Math.PI * sigma * ring[i] / (n * FAPIX)) ** 2); s.re[i] *= e; s.im[i] *= e; } fft2(s.re, s.im, n, true); return s.re; };
    const wide = blur(8), fine = blur(1.6), wm = wide.reduce((a, b) => Math.max(a, b), 0), fm = fine.reduce((a, b) => Math.max(a, b), 0);
    return {F, ring, noise, masks: {none: null, good: wide.map(v => { const u = Math.min(1, Math.max(0, (v / wm - 0.02) / 0.1)); return u * u * (3 - 2 * u); }), tight: fine.map(v => +(v / fm > 0.42))}};
  }
  // half maps from `particles` particles, their FSC under the mask, and the curve their average's likeness to the truth means
  function halves(world, {particles, mask, shared}) {
    const n = FN, {F, ring, noise, masks} = world, amp = Float64Array.from({length: n}, (_, k) => Math.min(12, 1 / Math.sqrt(halfSnr(particles, k / (n * FAPIX))))), f = shared ? 0.5 : 0, u = Math.sqrt(1 - f), c = Math.sqrt(f);
    const H = [0, 1].map(h => { const s = {re: new Float64Array(n * n), im: new Float64Array(n * n)}; for (const q of ['re', 'im']) for (let i = 0; i < n * n; i++) s[q][i] = F[q][i] + amp[ring[i]] * (u * noise[h][q][i] + c * noise[2][q][i]); return s; });
    const real = s => { const o = {re: Float64Array.from(s.re), im: Float64Array.from(s.im)}; fft2(o.re, o.im, n, true); return o.re; };
    const masked = (r, m) => { const o = {re: m ? r.map((v, i) => v * m[i]) : Float64Array.from(r), im: new Float64Array(n * n)}; fft2(o.re, o.im, n); return o; };
    const maps = H.map(real), m = masks[mask], honest = mask === 'tight' ? masks.good : m, fsc = ringCorrelation(masked(maps[0], m), masked(maps[1], m), n);
    const mean = maps[0].map((v, i) => (v + maps[1][i]) / 2), cref = ringCorrelation(masked(mean, honest), masked(real(F), honest), n);
    return {maps, mean, fsc, truth: cref.map(v => v > 0 ? v * v / (2 - v * v) : 0), k: firstBelow(fsc), mask: m};
  }

  function fscDemo(stage) {
    const st = {lg: 4, mask: 'none', shared: false}, world = fscWorld(CELERIS_WIKI_MODEL), n = FN, box = n * FAPIX, P = 528, m = 160;
    const a = panel('Half map 1', P, 'A slice of the first half map'), b = panel('Half map 2', P, 'A slice of the second half map'), c = panel('', P, 'Both halves together, filtered'), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence();
    plot.setAttribute('aria-label', 'The agreement of the two half maps against detail size');
    const draw = perFrame(() => {
      const particles = Math.round(+(10 ** st.lg).toPrecision(2)), r = halves(world, {particles, mask: st.mask, shared: st.shared}), k = r.k === null ? n / 2 - 1 : Math.max(2, r.k), kt = firstBelow(r.truth) ?? n / 2 - 1;
      const low = s => { const o = {re: Float64Array.from(s), im: new Float64Array(n * n)}; fft2(o.re, o.im, n); for (let i = 0; i < n * n; i++) { const e = 1 / (1 + Math.exp((world.ring[i] - k) / 1.5)); o.re[i] *= e; o.im[i] *= e; } fft2(o.re, o.im, n, true); return r.mask ? o.re.map((v, i) => v * r.mask[i]) : o.re; };
      const half = x => r.mask ? x.map((v, i) => v * r.mask[i]) : x, f = low(r.mean), sc = x => 4 * Math.sqrt(variance(x));
      const s = sc(half(r.maps[0]));
      grey(a.cv, half(r.maps[0]), n, m, s); grey(b.cv, half(r.maps[1]), n, m, s); grey(c.cv, f, n, m, sc(f));
      const res = (box / k).toFixed(1), nyq = r.k === null;
      c.t.textContent = `Both together, down to ${res} Å`;
      lines(plot, {x: [0, n / 2 / box], y: [-0.15, 1], xt: [20, 10, 6, 4, 3, 2.5].map(d => [1 / d, d + ' Å']), yt: [[0, '0'], [0.5, '0.5'], [1, '1']], level: [0.143, '0.143'], xl: 'coarse  ←  size of the detail  →  fine',
        series: [{p: r.fsc.slice(1).map((v, i) => [(i + 1) / box, v]), c: hue(0)}, {p: r.truth.slice(1).map((v, i) => [(i + 1) / box, v]), c: ink('--ink3'), w: 1.5, dash: [4, 4]}], at: [k / box, r.fsc[k]]});
      say.textContent = nyq ? `The curve never falls below 0.143, so it claims the finest detail the pixels can hold. The map is really good to ${(box / kt).toFixed(1)} Å. A curve that does not come down is a warning.` :
        `The two halves agree down to ${res} Å with ${particles.toLocaleString('en-US')} particles.` + (box / k < 0.93 * box / kt ? ` The map is really good to only ${(box / kt).toFixed(1)} Å.` : '');
    });
    const sh = el('input', {type: 'checkbox'});
    sh.addEventListener('change', () => { st.shared = sh.checked; draw(); });
    stage.replaceChildren(
      el('div', {className: 'dctl'},
        slider('Particles', 3, 6, 0.1, st.lg, v => Math.round(+(10 ** v).toPrecision(2)).toLocaleString('en-US'), v => { st.lg = v; draw(); }),
        choice('Mask', [['none', 'None'], ['good', 'Soft, around the protein'], ['tight', 'Too tight']], 'none', v => { st.mask = v; draw(); }),
        el('label', {className: 'dchk'}, sh, el('span', {textContent: 'The halves share some noise'}))),
      el('div', {className: 'drow'}, a.box, b.box, c.box), key(['up', 'agreement of the two halves'], ['ref', 'what the likeness to the real protein would give']), plot, say);
    new ResizeObserver(draw).observe(plot); onTheme(draw); draw();
  }

  // ------------------------------------------------------------------------------------------------ the mask correction
  // The correction of a masked FSC by phase randomisation (Chen et al. 2013), with the rules of
  // celeris.abinitio.corrected_masked_fsc: rings of an image (dim 2) or shells of a map (dim 3).
  const RAND_AT = 0.8, FSC_AT = 0.143, F_R_SKIP = 0.66;
  // the ring (shell) of every Fourier coefficient of an n^dim grid
  function ringIndex(n, dim = 2) {
    const f = i => (i < n / 2 ? i : i - n) ** 2, out = new Uint16Array(n ** dim);
    for (let i = 0; i < out.length; i++) out[i] = Math.round(Math.sqrt(f(i % n) + f(Math.floor(i / n) % n) + (dim === 3 ? f(Math.floor(i / n / n)) : 0)));
    return out;
  }
  // correlation of two spectra per ring, rings 0 .. n / 2 (abinitio._fsc_spectra with the weights of the whole spectrum)
  function ringFsc(a, b, ring, nb) {
    const ab = new Float64Array(nb), aa = new Float64Array(nb), bb = new Float64Array(nb);
    for (let i = 0; i < ring.length; i++) { const k = ring[i]; if (k < nb) { ab[k] += a.re[i] * b.re[i] + a.im[i] * b.im[i]; aa[k] += a.re[i] ** 2 + a.im[i] ** 2; bb[k] += b.re[i] ** 2 + b.im[i] ** 2; } }
    return Array.from(ab, (v, k) => v / Math.max(Math.sqrt(aa[k]) * Math.sqrt(bb[k]), 1e-30));
  }
  // the ring the randomisation starts from: the first one from 1 on where the unmasked FSC is below 0.8 (abinitio.randomise_from)
  const randomiseFrom = un => { for (let k = 1; k < un.length; k++) if (un[k] < RAND_AT) return k; return un.length - 1; };
  // The corrected FSC of two half maps (real arrays of n^dim values) in a mask. noise: i => a white-noise array, whose
  // transform gives the random phases (draw d uses noise(2 d) for half 1 and noise(2 d + 1) for half 2, independent
  // of each other). draws: how many randomised pairs are averaged. kr: randomise from this ring (null: the rule).
  // second: also the correction from k_l, the first ring after k_r where the unmasked FSC is below 0.143 - run only
  // when k_l > k_r + 1 (the one-shell rule for its first two rings). keep: also return the spectra of the first draw
  // (the figure's dials). Returned kl: the ring of a second correction that ran; below: that ring whether it ran or not.
  function maskCorrection({halves: H, mask, n, dim = 2, noise, draws = 4, kr = null, second = true, keep = false}) {
    const size = n ** dim, nb = n / 2 + 1, ring = ringIndex(n, dim), fft = dim === 3 ? fft3 : fft2;
    const spec = (v, m) => { const s = {re: new Float64Array(size), im: new Float64Array(size)}; if (m) for (let i = 0; i < size; i++) s.re[i] = v[i] * m[i]; else s.re.set(v); fft(s.re, s.im, n); return s; };
    const F = H.map(h => spec(h)), M = H.map(h => spec(h, mask)), un = ringFsc(F[0], F[1], ring, nb), masked = ringFsc(M[0], M[1], ring, nb), auto = randomiseFrom(un), k_r = kr ?? auto;
    const amp = F.map(f => { const a = new Float64Array(size); for (let q = 0; q < size; q++) a[q] = Math.hypot(f.re[q], f.im[q]); return a; });
    const known = noise.phases || (noise.phases = {});                  // (kept with the noise: a slider moves, the draws stay)
    const phases = Array.from({length: 2 * draws}, (_, i) => known[i] || (known[i] = (() => { const p = spec(noise(i)); for (let q = 0; q < size; q++) { const a = Math.max(Math.hypot(p.re[q], p.im[q]), 1e-30); p.re[q] /= a; p.im[q] /= a; } return p; })()));
    let sample = null;
    // the mean FSC, in the mask, of the halves whose phases are random from ring `from` on (their amplitudes kept)
    const randomised = (from, take) => {
      const sum = new Float64Array(nb);
      for (let d = 0; d < draws; d++) {
        const R = F.map((f, j) => { const p = phases[2 * d + j], a = amp[j], s = {re: Float64Array.from(f.re), im: Float64Array.from(f.im)};
          for (let q = 0; q < size; q++) if (ring[q] >= from) { s.re[q] = a[q] * p.re[q]; s.im[q] = a[q] * p.im[q]; }
          return s; });
        const maps = R.map(s => { const o = {re: Float64Array.from(s.re), im: Float64Array.from(s.im)}; fft(o.re, o.im, n, true); return o.re; }), RM = maps.map(v => spec(v, mask));
        if (take && d === 0) sample = {random: R, randomMasked: RM, maps};
        ringFsc(RM[0], RM[1], ring, nb).forEach((v, k) => { sum[k] += v / draws; });
      }
      return Array.from(sum);
    };
    const formula = (r, from) => masked.map((m, k) => k >= from ? (m - r[k]) / Math.max(1 - r[k], 1e-6) : m);
    const rand = randomised(k_r, keep), first = formula(rand, k_r + 1), out = {un, masked, rand, first, corrected: first.slice(), kr: k_r, auto, kl: null, below: null, rand2: null, second: null, flagged: null, skipped: [], taken: 0, ring, nb};
    if (keep) Object.assign(out, {spectra: F, maskedSpectra: M, sample});
    // a mask too tight to correct: right past k_r, while the randomised halves still correlate at 0.66 or more, a
    // corrected value below 0.143 is not a measurement, and the curve used is the unmasked one (maputil.tight_mask_dip)
    let j = k_r + 1;
    while (j < nb && rand[j] >= F_R_SKIP) j++;
    if (k_r >= 1 && first.slice(k_r + 1, j).some(v => v < FSC_AT)) { out.flagged = [k_r + 1, j - 1]; out.corrected = un.slice(); return out; }
    let kl = null;
    for (let k = k_r + 1; k < nb; k++) if (un[k] < FSC_AT) { kl = k; break; }
    out.below = kl;
    if (!second || kl === null || kl <= k_r + 1) return out;
    const rand2 = randomised(kl, false), f2 = formula(rand2, 0);
    for (let k = kl; k < nb; k++) {
      const dip = k <= kl + 1 && k < nb - 2 && f2[k] < FSC_AT && Math.min(f2[k + 1], f2[k + 2]) >= FSC_AT;      // the mask's leakage into the first randomised rings
      if (dip) out.skipped.push(k);
      else if (f2[k] < out.corrected[k]) { out.corrected[k] = f2[k]; out.taken++; }
    }
    return Object.assign(out, {kl, rand2, second: f2});
  }
  // exact distance (pixels) of every pixel of an n x n image to the nearest one that is set
  function distanceTo(set, n) {
    const INF = 1e12, g = Float64Array.from(set, v => v ? 0 : INF), f = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
    const line = (o, st) => {
      for (let i = 0; i < n; i++) f[i] = g[o + i * st];
      let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
      for (let q = 1; q < n; q++) {
        let s;
        for (;;) { const p = v[k]; s = (f[q] + q * q - f[p] - p * p) / (2 * q - 2 * p); if (s <= z[k] && k > 0) k--; else break; }
        k++; v[k] = q; z[k] = s; z[k + 1] = INF;
      }
      for (let q = 0, k = 0; q < n; q++) { while (z[k + 1] < q) k++; g[o + q * st] = (q - v[k]) ** 2 + f[v[k]]; }
    };
    for (let y = 0; y < n; y++) line(y * n, 1);
    for (let x = 0; x < n; x++) line(x, n);
    return g.map(Math.sqrt);
  }
  // the protein's outline (the slab blurred to PCORE Å, cut at PLEVEL of its maximum) and every pixel's distance to it
  // in Å: positive outside, negative inside
  const PCORE = 2.5, PLEVEL = 0.3, PPART = 3e4;
  function outline(world, core = PCORE, level = PLEVEL) {
    const n = FN, b = filtered(world.F, n, r => Math.exp(-2 * (Math.PI * core * r / (n * FAPIX)) ** 2)), top = b.reduce((a, c) => Math.max(a, c), 0), inside = Array.from(b, v => v > level * top);
    const out = distanceTo(inside, n), inn = distanceTo(inside.map(v => !v), n);
    return Float64Array.from(out, (d, i) => (inside[i] ? 0.5 - inn[i] : d - 0.5) * FAPIX);
  }
  // a mask from the outline: 1 out to `grow` Å from it (negative: cut into the protein), then a raised-cosine edge `edge` Å wide
  const edgeMask = (dist, grow, edge) => Float64Array.from(dist, d => d <= grow ? 1 : d >= grow + edge ? 0 : 0.5 * (1 + Math.cos(Math.PI * (d - grow) / edge)));
  // white-noise images for the random phases, the same on every visit: image i of a seed
  const phaseNoise = (seed, size) => { const made = {}; return i => made[i] || (made[i] = (g => { const o = new Float64Array(size); for (let q = 0; q < size; q++) o[q] = normal(g); return o; })(random(7919 * seed + i + 1))); };
  // the mask's contours over a panel drawn by grey(): [level, opacity] each
  function contours(cv, mask, n, m, levels) {
    const t = el('canvas', {width: m, height: m}), c = t.getContext('2d'), d = c.createImageData(m, m), o = (n - m) / 2;
    for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
      const i = (y + o) * n + x + o, v = mask[i];
      for (const [lv, a] of levels) if (v >= lv && (mask[i - 1] < lv || mask[i + 1] < lv || mask[i - n] < lv || mask[i + n] < lv)) { const j = 4 * (y * m + x); d.data[j] = 242; d.data[j + 1] = 179; d.data[j + 2] = 61; d.data[j + 3] = 255 * a; }
    }
    c.putImageData(d, 0, 0);
    cv.getContext('2d').drawImage(t, 0, 0, cv.width, cv.height);
  }
  // The phase differences of two spectra on ring k: a dot per coefficient (upper half plane) at the angle of the difference,
  // further out the stronger the coefficient; the bar is the ring's correlation, which is returned.
  function dial(cv, a, b, ring, n, k, colour) {
    const g = cv.getContext('2d'), P = cv.width, c = P / 2, R = 0.36 * P, at = [];
    let ab = 0, aa = 0, bb = 0, top = 0;
    for (let y = 0; y <= n / 2; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x;
      if (ring[i] !== k || (y === 0 && x > n / 2)) continue;
      const w = Math.sqrt(Math.hypot(a.re[i], a.im[i]) * Math.hypot(b.re[i], b.im[i]));
      ab += a.re[i] * b.re[i] + a.im[i] * b.im[i]; aa += a.re[i] ** 2 + a.im[i] ** 2; bb += b.re[i] ** 2 + b.im[i] ** 2; top = Math.max(top, w);
      at.push([Math.atan2(a.im[i], a.re[i]) - Math.atan2(b.im[i], b.re[i]), w]);
    }
    const f = ab / Math.max(Math.sqrt(aa) * Math.sqrt(bb), 1e-30);
    g.clearRect(0, 0, P, P); g.lineWidth = 2; g.strokeStyle = ink('--line');
    g.beginPath(); g.arc(c, c, R, 0, 7); g.moveTo(c - R, c); g.lineTo(c + R, c); g.stroke();
    g.fillStyle = colour; g.globalAlpha = 0.55;
    for (const [p, w] of at) { const r = R * (0.3 + 0.7 * Math.sqrt(w / top)); g.beginPath(); g.arc(c + r * Math.cos(p), c - r * Math.sin(p), 4.5, 0, 7); g.fill(); }
    g.globalAlpha = 1; g.strokeStyle = ink('--ink'); g.lineWidth = 9; g.lineCap = 'round';
    g.beginPath(); g.moveTo(c, c); g.lineTo(c + f * R, c); g.stroke(); g.lineCap = 'butt';
    g.fillStyle = ink('--ink3'); g.font = '21px system-ui, sans-serif'; g.textAlign = 'right'; g.fillText('same phase', P - 4, c + R + 34); g.textAlign = 'left'; g.fillText('opposite', 4, c + R + 34);
    return f;
  }
  const PMASKS = [['loose', 'Loose and soft', 8, 10], ['tight', 'Tight, hard edge', 0, 0], ['cut', 'Cuts into the protein', -3, 0]];
  function phaseDemo(stage) {
    const world = fscWorld(CELERIS_WIKI_MODEL), n = FN, box = n * FAPIX, P = 528, m = 208, H = halves(world, {particles: PPART, mask: 'none', shared: false}).maps, dist = outline(world);
    const st = {grow: -3, edge: 0, kr: null, look: null, draws: 4, seed: 1, second: true, gap: true};
    let R = null, mask = null, noise = null, seed = 0;
    const maps = ['A slice of half map 1 with the outline of the mask', 'Half map 1 multiplied by the mask', 'Half map 1 with random phases for the fine detail', 'The map with random phases, multiplied by the mask'].map(t => panel('', P, t));
    const dials = ['no mask', 'in the mask', 'random phases, no mask', 'random phases, in the mask'].map(t => panel('', 300, 'Phase differences of the two halves: ' + t));
    const plot = el('canvas', {className: 'dplot tall', role: 'img'}), gain = el('canvas', {className: 'dplot low', role: 'img'}), gainSay = el('div', {className: 'dstep'}), notesSay = el('div', {className: 'dstep'}), say = sentence(), legend = el('div', {className: 'dkey'}), step = el('div', {className: 'dstep'});
    gain.setAttribute('aria-label', 'How many times the correction multiplies the gap between the masked and the randomised curve, ring by ring');
    plot.setAttribute('aria-label', 'The FSC without a mask, in the mask, with random phases in the mask, and corrected');
    const A = k => (box / Math.max(1, k)).toFixed(1), num = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '−'), res = c => { const k = firstBelow(c); return k === null ? null : A(k); };
    const compute = () => {
      if (seed !== st.seed) { noise = phaseNoise(st.seed, n * n); seed = st.seed; }
      mask = edgeMask(dist, st.grow, st.edge);
      R = maskCorrection({halves: H, mask, n, noise, draws: st.draws, kr: st.kr, second: st.second, keep: true});
    };
    const show = () => {
      const k = st.look ?? Math.min(R.nb - 2, R.kr + 4), sc = 4 * Math.sqrt(variance(H[0])), inMask = v => v.map((x, i) => x * mask[i]), lv = st.edge > 0 ? [[0.5, 1], [0.02, 0.5], [0.98, 0.5]] : [[0.5, 1]];
      grey(maps[0].cv, H[0], n, m, sc); contours(maps[0].cv, mask, n, m, lv); grey(maps[1].cv, inMask(H[0]), n, m, sc);
      grey(maps[2].cv, R.sample.maps[0], n, m, sc); grey(maps[3].cv, inMask(R.sample.maps[0]), n, m, sc);
      maps[0].t.textContent = 'Half map 1 and the mask'; maps[1].t.textContent = 'Half map 1 in the mask'; maps[2].t.textContent = `Random phases from ${A(R.kr)} Å`; maps[3].t.textContent = 'The same, in the mask';
      const S = [R.spectra, R.maskedSpectra, R.sample.random, R.sample.randomMasked], col = [ink('--ink3'), hue(1), ink('--ink3'), hue(2)];
      const f = S.map((s, i) => dial(dials[i].cv, s[0], s[1], R.ring, n, k, col[i]));
      ['As they are', 'In the mask', 'Random phases', 'Random, in the mask'].forEach((t, i) => { dials[i].t.textContent = `${t}: ${num(f[i])}`; });
      step.textContent = `The phase differences of the two halves at ${A(k)} Å. Each dot is one Fourier coefficient, further out the stronger it is; the bar is the correlation of the ring. The random phases shown are those of the first draw.`;
      const pts = c => c.slice(1).map((v, i) => [(i + 1) / box, Math.max(-0.4, Math.min(1.2, v))]), x = j => j / box, both = R.second && !R.flagged, used = R.corrected;
      const series = [{p: pts(used), c: hue(0), w: 2.6}, {p: pts(R.masked), c: hue(1)}, {p: pts(R.rand), c: hue(2)}, {p: pts(R.un), c: ink('--ink3'), w: 1.5, dash: [2, 3]}];
      if (both) series.push({p: pts(R.first), c: hue(0), w: 1.3, dash: [2, 3]}, {p: pts(R.rand2).slice(R.kl - 1), c: hue(2), w: 1.3, dash: [5, 4]});
      if (R.flagged) series.push({p: pts(R.first), c: hue(0), w: 1.3, dash: [2, 3]});
      let j = R.kr + 1; while (j < R.nb && R.rand[j] >= F_R_SKIP) j++;
      const marks = [{x: x(R.kr), t: 'k', sub: 'r'}]; if (both) marks.push({x: x(R.kl), t: 'k', sub: 'l'});
      // where the spike comes from: the step at the first corrected ring, and the climb back from the lowest ring after it
      const F1 = R.first, a1 = R.kr + 1, notes = [], xt = [20, 10, 6, 4, 3, 2.5].map(d => [1 / d, d + ' Å']), shown = R.flagged ? F1 : used;
      if (a1 + 22 < R.nb && R.masked[a1] - F1[a1] >= 0.06) {
        notes.push({x: x(a1), y: F1[a1], d: [-20, 24], t: ['the step: the masked FSC', 'ends, the corrected begins']});
        let lo = a1, hi; for (let q = a1; q < a1 + 10; q++) if (F1[q] < F1[lo]) lo = q;
        hi = lo; for (let q = lo; q <= lo + 12; q++) if (F1[q] > F1[hi]) hi = q;
        if (F1[hi] - F1[lo] >= 0.08) notes.push({x: x(hi), y: F1[hi], from: Math.max(F1[hi], R.masked[hi]), d: [9, -17], t: ['the climb back: the gap', 'widens, the factor falls']});
      }
      const after = c => pts(c).slice(R.kr), told = lines(plot, {x: [0, n / 2 / box], y: [-0.3, 1.14], xt, yt: [[0, '0'], [0.5, '0.5'], [1, '1']], level: [0.143, '0.143'], xl: 'coarse  ←  size of the detail  →  fine',
        series, at: [x(k), Math.max(-0.3, shown[k])], marks, band: j > R.kr + 1 ? [x(R.kr + 0.5), x(j - 0.5)] : null, fill: st.gap ? {a: after(R.masked), b: after(R.rand), c: hue(1)} : null, notes, room: x(R.kr), notesY: 0.6});
      plot.dataset.notes = notes.map((q, i) => ['step', 'climb'][i]).join(' ');
      // the marks' texts stay on the page for a screen reader when the plot has room to draw them itself
      notesSay.textContent = notes.length ? 'Marked on the plot: ' + notes.map((q, i) => `(${i + 1}) ${q.t.join(' ')}`).join('; ') + '.' : '';
      notesSay.classList.toggle('dsr', told); notesSay.hidden = !notes.length;
      // the division of the formula, ring by ring, on a logarithmic axis that holds its true value (1 through k_r, where
      // the curve is not corrected); dashed from k_l: the second correction's
      const fac = v => 1 / Math.max(1 - v, 1e-6), times = v => '×' + (v >= 99.95 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1)), lg = v => Math.log10(Math.max(v, 0.1));
      const amp = R.rand.map((v, q) => q > R.kr ? fac(v) : 1), amp2 = both ? R.rand2.map(fac) : null, top = Math.max(...amp), topAt = amp.indexOf(top), all = Math.max(top, ...(amp2 ? amp2.slice(R.kl) : []));
      const hi = [10, 100, 1e3, 1e4, 1e5, 1e6].find(t => t >= all), yt = (hi > 10 ? [1, 10, 100, 1e3, 1e4, 1e5, 1e6] : [1, 3, 10]).filter(t => t <= hi).map(t => [lg(t), '×' + (t < 1000 ? t : '10' + '³⁴⁵⁶'[Math.round(Math.log10(t)) - 3])]);
      const fseries = [{p: amp.slice(1).map((v, i) => [(i + 1) / box, lg(v)]), c: hue(2), w: 2.2}];
      if (amp2) fseries.push({p: amp2.map((v, i) => [i / box, lg(v)]).slice(R.kl), c: hue(2), w: 1.3, dash: [5, 4]});
      lines(gain, {x: [0, n / 2 / box], y: [lg(0.8), lg(hi) + 0.04], xt, yt, xl: '', level: [lg(fac(F_R_SKIP)), 'randomised FSC 0.66', true], series: fseries, at: [x(k), lg(amp[k])], marks: marks.map(q => ({x: q.x, t: ''})),
        band: j > R.kr + 1 ? [x(R.kr + 0.5), x(j - 0.5)] : null});
      const sub = t => `k<sub>${t}</sub>`, here = k > R.kr ? `${times(amp[k])} at ${A(k)} Å` : `no correction at ${A(k)} Å`;
      gainSay.innerHTML = `Through ${sub('r')} the corrected curve is the FSC in the mask. From the next ring on, the first correction is the ${st.gap ? 'shaded ' : ''}gap between the masked and the randomised curve, multiplied by 1 / (1 − randomised FSC).`
        + (both ? ` From ${sub('l')} on, the curve keeps the lower of that value and the second correction's, which has a gap and a factor of its own (dashed).` : '')
        + (R.flagged ? ' This mask is too tight to correct, so the curve used is the one without a mask and these values are not used.' : '')
        + ` The factor, ring by ring, on a logarithmic scale (${here}${top <= 1 ? '' : k === topAt ? ', the largest' : `; largest ${times(top)} at ${A(topAt)} Å`}):`;
      gain.dataset.top = top.toFixed(2);
      gain.setAttribute('aria-label', `How many times the correction multiplies the gap between the masked and the randomised curve, ring by ring, on a logarithmic scale: ${here}; largest ${times(top)} at ${A(topAt)} Å`);
      const item = (c, t, dash) => { const s = el('span', {className: dash ? 'k dash' : 'k', innerHTML: t}); s.style.setProperty('--k', c); return s; }, withRes = (t, c) => { const r = res(c); return r ? `${t}: ${r} Å` : `${t}: never below 0.143`; };
      legend.replaceChildren(item(hue(0), withRes(R.flagged ? 'used (no mask: the mask is too tight)' : 'corrected', used)), item(hue(1), withRes('in the mask', R.masked)), item(hue(2), 'phases randomised, in the mask'), item(ink('--ink3'), withRes('no mask', R.un), true),
        ...(R.flagged ? [item(hue(0), 'corrected in the mask (not used)', true)] : []), ...(both ? [item(hue(0), withRes('first correction only', R.first), true), item(hue(2), 'phases randomised from k<sub>l</sub>, in the mask', true)] : []));
      // the sentence: what the corrected curve is at the ring looked at, by the rule that decides it there
      const fm = R.masked[k], fr = R.rand[k], kr = `${sub('r')} (${A(R.kr)} Å)`, second2 = both && k >= R.kl, skip = second2 && R.skipped.includes(k), lower = second2 && !skip && R.second[k] < F1[k];
      const dg = fr >= 0.99 ? 4 : fr >= 0.9 ? 3 : 2, nd = v => v < -0.005 ? `(${num(v)})` : dg === 2 ? num(v) : v.toFixed(dg), b = (v, on) => on ? `<b>${num(v)}</b>` : num(v), formula = `(${nd(fm)} − ${nd(fr)}) / (1 − ${nd(fr)})`;
      let text = k < R.kr ? `At ${A(k)} Å the phases are kept: this ring lies below ${kr}, and the corrected curve is the FSC in the mask, ${b(fm, !R.flagged)}.`
        : k === R.kr ? `${A(k)} Å is ${sub('r')}, the first ring with random phases: with them the halves still agree at ${num(fr)} in the mask. The corrected curve keeps the FSC in the mask through this ring, ${b(fm, !R.flagged)}; the formula, which would give ${formula} = ${num((fm - fr) / Math.max(1 - fr, 1e-6))} here, is applied from the next ring on.`
        : `At ${A(k)} Å the halves agree at ${num(fm)} in the mask. With random phases they still agree at ${num(fr)}: that much the mask carried over from the rings below ${kr}. ${st.second ? 'First correction' : 'Corrected'}: ${formula} = ${b(F1[k], !R.flagged && !lower)}.`;
      if (k > R.kr && fr >= F_R_SKIP) text += ` With the randomised curve this high, the division multiplies every small difference by ${times(fac(fr)).slice(1)}.`;
      if (second2) text += ` The second correction, with random phases from ${sub('l')} (${A(R.kl)} Å) on, reads ${num(R.second[k])} here`
        + (skip ? `: a dip of one of its first two rings that the next two rings leave again, which is not taken. The first correction's value stays.` : lower ? `, and the lower value is kept: <b>${num(used[k])}</b>.` : `, which is not lower, and the first correction's value stays.`);
      if (st.second && !R.flagged && !both) text += R.below === null ? ` There is no second correction: past ${sub('r')} the FSC without a mask never falls below 0.143.`
        : ` There is no second correction: the FSC without a mask is already below 0.143 in the ring right after ${sub('r')}, and a second correction needs at least one ring between ${sub('r')} and ${sub('l')}.`;
      if (R.flagged) text += ` In the unbroken run of rings right after ${sub('r')} where the randomised halves agree at 0.66 or more (${A(R.flagged[0])} to ${A(R.flagged[1])} Å, shaded), a corrected value falls below 0.143. This mask is too tight for the correction, and the curve used is the one without a mask: <b>${num(R.un[k])}</b> here.`;
      say.innerHTML = text;
    };
    const draw = perFrame(() => { compute(); show(); }), look = perFrame(show);
    const ring = slider('Ring looked at', 6, n / 2 - 2, 1, 46, v => A(v) + ' Å', v => { st.look = v; look(); });
    const from = slider('Phases random from', 6, 110, 1, 42, v => A(v) + ' Å' + (R && v === R.auto ? ' (the rule)' : ''), v => { st.kr = v; draw(); });
    const grow = slider('Mask edge, from the protein', -8, 16, 1, st.grow, v => v ? `${Math.abs(v)} Å ${v > 0 ? 'outside' : 'inside'}` : 'at its outline', v => { st.grow = v; draw(); });
    const edge = slider('Soft edge of the mask', 0, 16, 1, st.edge, v => v ? v + ' Å' : 'none (hard)', v => { st.edge = v; draw(); });
    const sec = el('input', {type: 'checkbox', checked: true});
    sec.addEventListener('change', () => { st.second = sec.checked; draw(); });
    const byRule = button('', () => { st.kr = R.auto; from.set(R.auto); draw(); });
    byRule.innerHTML = 'k<sub>r</sub> by the rule';
    const pick = e => { const q = e.currentTarget.getBoundingClientRect(), k = Math.round((e.clientX - q.left - 46) / (q.width - 60) * (n / 2)); if (k >= 6 && k <= n / 2 - 2) { st.look = k; ring.set(k); look(); } };
    for (const c of [plot, gain]) {
      c.classList.add('dturn');
      c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); c._on = true; pick(e); });
      c.addEventListener('pointermove', e => { if (c._on) pick(e); });
      for (const t of ['pointerup', 'pointercancel']) c.addEventListener(t, () => { c._on = false; });
    }
    const gap = el('input', {type: 'checkbox', checked: true});
    gap.addEventListener('change', () => { st.gap = gap.checked; look(); });
    compute(); st.kr = R.auto; st.look = R.auto + 4; from.set(R.auto); ring.set(st.look);
    stage.replaceChildren(
      el('div', {className: 'dctl'}, ...PMASKS.map(([, text, g, e]) => button(text, () => { st.grow = g; st.edge = e; grow.set(g); edge.set(e); draw(); }))),
      el('div', {className: 'dctl two'}, grow, edge, from, ring),
      el('div', {className: 'dctl'},
        choice('Random draws averaged', [[1, '1'], [4, '4'], [16, '16']], 4, v => { st.draws = v; draw(); }),
        button('Draw again', () => { st.seed++; draw(); }), byRule,
        el('label', {className: 'dchk'}, sec, el('span', {textContent: 'Second correction'})), el('label', {className: 'dchk'}, gap, el('span', {textContent: 'Show the gap'}))),
      el('div', {className: 'drow four'}, ...maps.map(p => p.box)), step, el('div', {className: 'drow four'}, ...dials.map(p => p.box)), legend, plot, notesSay, gainSay, gain, say);
    new ResizeObserver(look).observe(plot); onTheme(look); show();
  }

  // ------------------------------------------------------------------------------------------------ waves
  const ringOf = (x, y, n) => Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n);
  const spectrum = img => { const n = Math.round(Math.sqrt(img.length)), s = {re: Float64Array.from(img), im: new Float64Array(n * n)}; fft2(s.re, s.im, n); return s; };
  // a spectrum times w(frequency in cycles per box, x, y), back as an image
  function filtered(S, n, w) {
    const re = Float64Array.from(S.re), im = Float64Array.from(S.im);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const f = w(ringOf(x, y, n), x, y), i = y * n + x; re[i] *= f; im[i] *= f; }
    fft2(re, im, n, true);
    return re;
  }
  // which waves are kept at cutoff k: 'low' the broader ones, 'high' the finer ones, 'ring' a ring about k; soft edges
  const keepWave = (kind, k) => r => { const low = c => 1 / (1 + Math.exp((r - c) / Math.max(0.6, 0.04 * k))); return kind === 'low' ? low(k) : kind === 'high' ? 1 - low(k) : low(1.15 * k) - low(0.87 * k); };
  // the logarithm of a spectrum's strength, zero frequency in the middle, in grey; waves not kept are dim
  function drawSpectrum(cv, S, n, keep) {
    const t = el('canvas', {width: n, height: n}), c = t.getContext('2d'), d = c.createImageData(n, n), v = new Float64Array(n * n);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n * n; i++) { v[i] = Math.log(1e-9 + Math.hypot(S.re[i], S.im[i])); if (i) hi = Math.max(hi, v[i]); }
    lo = hi - 9;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = ((y + n / 2) % n) * n + (x + n / 2) % n, g = 255 * Math.max(0, (v[i] - lo) / (hi - lo)), w = keep ? 0.15 + 0.85 * keep(ringOf((x + n / 2) % n, (y + n / 2) % n, n)) : 1, o = 4 * (y * n + x);
      d.data[o] = d.data[o + 1] = d.data[o + 2] = g * w; d.data[o + 3] = 255;
    }
    c.putImageData(d, 0, 0);
    const g = cv.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(t, 0, 0, cv.width, cv.height);
  }
  function fourierDemo(stage) {
    const n = 256, apix = 1.2, box = n * apix, P = 528, st = {lg: Math.log(20), kind: 'low'}, img = project(atoms(CELERIS_WIKI_MODEL), FRONT, n, apix, 1.3, X => Math.abs(X) < 12), S = spectrum(img);
    const a = panel('The picture', P, 'The protein'), b = panel('Its waves, the broad ones inside', P, 'The Fourier transform, the kept waves bright'), c = panel('The waves you keep, added up', P, 'The picture made of the kept waves'), say = sentence();
    const draw = perFrame(() => {
      const d = Math.exp(st.lg), k = box / d, w = keepWave(st.kind, k), f = filtered(S, n, w);
      let kept = 0; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) kept += w(ringOf(x, y, n)) > 0.5;
      grey(c.cv, f, n, 192, st.kind === 'low' ? top : Math.max(0.15 * top, 3.5 * Math.sqrt(variance(f))));
      drawSpectrum(b.cv, S, n, w);
      const pc = 100 * kept / n / n, share = pc < 1 ? 'less than 1 %' : Math.round(pc) + ' %', size = d < 10 ? d.toFixed(1) : Math.round(d);
      say.textContent = {low: `Only waves broader than ${size} Å: ${share} of all waves. `, high: `Only waves finer than ${size} Å: ${share} of all waves. `, ring: `Only waves of about ${size} Å: ${share} of all waves. `}[st.kind] +
        (st.kind === 'low' ? (d > 25 ? 'The outline is there, and nothing else.' : d > 8 ? 'The shape is clear, the chain is not.' : 'The single parts of the chain can be seen.') : st.kind === 'high' ? (d > 25 ? 'Nearly everything is still there.' : 'The edges and the fine texture are left, the body is gone.') : 'One size of detail, wherever it occurs in the picture.');
    }), top = img.reduce((x, y) => Math.max(x, y), 0);
    stage.replaceChildren(
      el('div', {className: 'dctl'}, slider('Size of the waves', -Math.log(80), -Math.log(3), 0.02, -st.lg, v => { const d = Math.exp(-v); return (d < 10 ? d.toFixed(1) : Math.round(d)) + ' Å'; }, v => { st.lg = -v; draw(); }),
        choice('Keep', [['low', 'The broader ones'], ['high', 'The finer ones'], ['ring', 'Only this size']], 'low', v => { st.kind = v; draw(); })),
      el('div', {className: 'drow'}, a.box, b.box, c.box), say);
    grey(a.cv, img, n, 192, top); scaleBar(a.cv, P / 192 / apix); draw();
  }

  // ------------------------------------------------------------------------------------------------ motion
  const FRAMES = 24;
  // where the sample is in each frame, in Å: fast at first, then slower, on a bent path of length `total`
  const driftPath = total => {
    const p = Array.from({length: FRAMES}, (_, f) => { const u = 1 - Math.exp(-3 * f / (FRAMES - 1)), v = u / (1 - Math.exp(-3)); return [total * 0.9 * v, total * 0.45 * v * v]; });
    const m = [0, 1].map(k => p.reduce((s, q) => s + q[k], 0) / FRAMES);
    return p.map(q => [q[0] - m[0], q[1] - m[1]]);
  };
  // a field of particles in many orientations
  function field(model, n, apix, count, gap, sigma, seed = 4) {
    const g = random(seed), xyz = atoms(model), out = new Float32Array(n * n), at = [], m = 2 * Math.ceil(125 / apix), h = m / 2;
    for (let t = 0; at.length < count && t < 5000; t++) {
      const x = Math.round(h + g() * (n - m - 1)), y = Math.round(h + g() * (n - m - 1));
      if (at.some(q => Math.hypot(q[0] - x, q[1] - y) * apix < gap)) continue;
      const p = project(xyz, orientation('all', g), m, apix, sigma);
      for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) out[(y + j - h) * n + x + i - h] += p[j * m + i];
      at.push([x, y]);
    }
    return {img: out, at};
  }
  // the movie's frames (spectra) with noise, and the smooth path found by sliding each frame against the sum of the others
  function movie(S, n, apix, path, sd, seed = 8) {
    const g = random(seed), frames = path.map(([dx, dy]) => {
      const w = spectrum(Float64Array.from({length: n * n}, () => sd * normal(g)));
      return moved(S, n, dx / apix, dy / apix, w);
    });
    let found = path.map(() => [0, 0]);
    for (let it = 0; it < 6; it++) {
      const here = frames.map((F, f) => moved(F, n, -found[f][0] / apix, -found[f][1] / apix)), sum = {re: new Float64Array(n * n), im: new Float64Array(n * n)};
      for (const F of here) for (let i = 0; i < n * n; i++) { sum.re[i] += F.re[i]; sum.im[i] += F.im[i]; }
      found = here.map((F, f) => {
        const re = new Float64Array(n * n), im = new Float64Array(n * n);
        for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
          const i = y * n + x, s = ringOf(x, y, n) / (n * apix), w = i ? Math.exp(-((15 * s) ** 2)) : 0, a = sum.re[i] - F.re[i], b = sum.im[i] - F.im[i];
          re[i] = w * (F.re[i] * a + F.im[i] * b); im[i] = w * (F.im[i] * a - F.re[i] * b);
        }
        fft2(re, im, n, true);
        let best = 0; for (let i = 1; i < n * n; i++) if (re[i] > re[best]) best = i;
        const X = best % n, Y = Math.floor(best / n), v = (x, y) => re[((y + n) % n) * n + (x + n) % n], sub = (l, c, r) => (l - r) / (2 * (l - 2 * c + r) || 1), c = v(X, Y);
        return [found[f][0] + ((X < n / 2 ? X : X - n) + sub(v(X - 1, Y), c, v(X + 1, Y))) * apix, found[f][1] + ((Y < n / 2 ? Y : Y - n) + sub(v(X, Y - 1), c, v(X, Y + 1))) * apix];
      });
      const m = [0, 1].map(k => found.reduce((s, q) => s + q[k], 0) / found.length), X = smooth(found.map(q => q[0] - m[0])), Y = smooth(found.map(q => q[1] - m[1]));
      found = X.map((x, f) => [x, Y[f]]);
    }
    return {frames, found};
  }
  // the least-squares polynomial (degree 4) through one value per frame: the sample moves smoothly
  function smooth(v) {
    const m = 5, t = v.map((_, f) => 2 * f / (v.length - 1) - 1), A = Array.from({length: m}, (_, i) => [...Array.from({length: m}, (_, j) => t.reduce((s, x) => s + x ** (i + j), 0)), t.reduce((s, x, f) => s + v[f] * x ** i, 0)]);
    for (let i = 0; i < m; i++) for (let k = 0; k < m; k++) if (k !== i) { const q = A[k][i] / A[i][i]; for (let j = i; j <= m; j++) A[k][j] -= q * A[i][j]; }
    return t.map(x => A.reduce((s, a, i) => s + a[m] / a[i] * x ** i, 0));
  }
  // a spectrum moved by (dx, dy) pixels, plus another one
  function moved(S, n, dx, dy, add = null) {
    const re = new Float64Array(n * n), im = new Float64Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, p = -2 * Math.PI * ((x < n / 2 ? x : x - n) * dx + (y < n / 2 ? y : y - n) * dy) / n, c = Math.cos(p), s = Math.sin(p);
      re[i] = S.re[i] * c - S.im[i] * s + (add ? add.re[i] : 0); im[i] = S.re[i] * s + S.im[i] * c + (add ? add.im[i] : 0);
    }
    return {re, im};
  }
  const frameMean = (frames, n, shifts, apix) => {
    const s = {re: new Float64Array(n * n), im: new Float64Array(n * n)};
    frames.forEach((F, f) => { const q = shifts ? moved(F, n, -shifts[f][0] / apix, -shifts[f][1] / apix) : F; for (let i = 0; i < n * n; i++) { s.re[i] += q.re[i] / frames.length; s.im[i] += q.im[i] / frames.length; } });
    fft2(s.re, s.im, n, true);
    return s.re;
  };
  // how much of the detail at frequency s is left when frames displaced by `err` (Å) are added, over all directions
  const blurLeft = (err, s) => { let t = 0; for (let a = 0; a < 18; a++) { const c = Math.cos(a * Math.PI / 18), q = Math.sin(a * Math.PI / 18); let re = 0, im = 0; for (const [x, y] of err) { const p = 2 * Math.PI * s * (c * x + q * y); re += Math.cos(p); im += Math.sin(p); } t += Math.hypot(re, im) / err.length / 18; } return t; };

  function motionDemo(stage) {
    const n = 128, apix = 4, P = 528, st = {total: 25, frame: 0}, F0 = field(CELERIS_WIKI_MODEL, n, apix, 4, 170, 3), top = F0.img.reduce((a, b) => Math.max(a, b), 0), S = spectrum(F0.img.map(v => v / top)), SD = 0.9;
    const a = panel('', P, 'One frame of the movie'), b = panel('Frames added as they are', P, 'The blurred sum'), c = panel('Frames lined up, then added', P, 'The corrected sum'), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence();
    plot.setAttribute('aria-label', 'How much of each detail size is left');
    let m = null, path = null, timer = null;
    const one = () => {
      const r = Float64Array.from(m.frames[st.frame].re), q = Float64Array.from(m.frames[st.frame].im); fft2(r, q, n, true);
      grey(a.cv, r, n, n, 2.8 * SD); a.t.textContent = `Frame ${st.frame + 1} of ${FRAMES}, and the path`;
      const g = a.cv.getContext('2d'), u = 5 * P / n / apix, o = [P * 0.5, P * 0.5];                 // the path, five times enlarged
      const line = (pts, col, w, dash) => { g.beginPath(); pts.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](o[0] + u * x, o[1] + u * y)); g.strokeStyle = col; g.lineWidth = w; g.setLineDash(dash || []); g.stroke(); g.setLineDash([]); };
      line(path, '#fff', 9); line(path, '#1b2328', 5); line(m.found, '#f2b33d', 4);
      const [x, y] = path[st.frame]; g.beginPath(); g.arc(o[0] + u * x, o[1] + u * y, 11, 0, 7); g.fillStyle = '#f2b33d'; g.fill(); g.strokeStyle = '#1b2328'; g.lineWidth = 3; g.stroke();
    };
    const draw = perFrame(() => {
      path = driftPath(st.total); m = movie(S, n, apix, path, SD);
      const sc = 0.85;
      grey(b.cv, frameMean(m.frames, n, null, apix), n, n, sc); grey(c.cv, frameMean(m.frames, n, m.found, apix), n, n, sc); scaleBar(c.cv, P / n / apix);
      one(); curves();
      const err = path.map((p, f) => [p[0] - m.found[f][0], p[1] - m.found[f][1]]), rms = Math.sqrt(err.reduce((s, e) => s + e[0] ** 2 + e[1] ** 2, 0) / FRAMES);
      say.textContent = st.total < 1 ? 'The sample does not move, so there is nothing to correct.' : `The sample moved ${Math.round(st.total)} Å during the movie. Its path was found to within ${rms.toFixed(1)} Å, from the noisy frames alone.`;
    });
    const curves = () => {
      if (!m) return;
      const err = path.map((p, f) => [p[0] - m.found[f][0], p[1] - m.found[f][1]]), xs = Array.from({length: 120}, (_, i) => i / 119 / 4);
      lines(plot, {x: [0, 0.25], y: [0, 1], xt: [20, 10, 6, 5, 4].map(d => [1 / d, d + ' Å']), yt: [[0, 'none'], [0.5, 'half'], [1, 'all']], xl: 'coarse  ←  size of the detail  →  fine',
        series: [{p: xs.map(s => [s, blurLeft(err, s)]), c: hue(0)}, {p: xs.map(s => [s, blurLeft(path, s)]), c: hue(1)}]});
    };
    const play = button('Play the movie', () => { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play the movie'; return; } play.textContent = 'Stop'; timer = setInterval(() => { st.frame = (st.frame + 1) % FRAMES; one(); }, 140); });
    stage.replaceChildren(
      el('div', {className: 'dctl'}, slider('How far the sample moves', 0, 60, 1, st.total, v => v + ' Å', v => { st.total = v; draw(); }), play),
      el('div', {className: 'drow'}, a.box, b.box, c.box), key(['up', 'detail left after lining up'], ['two', 'detail left without']), plot, say);
    new ResizeObserver(curves).observe(plot); onTheme(curves); draw();
  }

  // ------------------------------------------------------------------------------------------------ picking
  // a micrograph with particles, ice and noise; what is where
  function micrograph(model, n, apix, sd, seed = 6) {
    const F0 = field(model, n, apix, 24, 200, 5, seed), g = random(seed + 50), top = F0.img.reduce((a, b) => Math.max(a, b), 0), img = Float64Array.from(F0.img, v => v / top), ice = [];
    for (let t = 0; ice.length < 2 && t < 2000; t++) {
      const x = 25 + g() * (n - 50), y = 25 + g() * (n - 50), r = (45 + 25 * g()) / apix;
      if (F0.at.some(q => Math.hypot(q[0] - x, q[1] - y) * apix < 190)) continue;
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) img[j * n + i] += 1.8 / (1 + Math.exp((Math.hypot(i - x, j - y) - r) / 1.2));
      ice.push([x, y]);
    }
    for (let i = 0; i < img.length; i++) img[i] += sd * normal(g);
    return {img, at: F0.at, ice};
  }
  // the match with a disc of `size` Å (minus the ring around it), in standard deviations, and its peaks at least 0.7 size apart
  function discPicks(S, n, apix, size) {
    const d = new Float64Array(n * n), R = size / 2 / apix; let inn = 0, out = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const r = ringOf(x, y, n); if (r <= R) inn++; else if (r <= 1.41 * R) out++; }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const r = ringOf(x, y, n); d[y * n + x] = r <= R ? 1 / inn : r <= 1.41 * R ? -1 / out : 0; }
    const D = spectrum(d), re = new Float64Array(n * n), im = new Float64Array(n * n);
    for (let i = 0; i < n * n; i++) { re[i] = S.re[i] * D.re[i] + S.im[i] * D.im[i]; im[i] = S.im[i] * D.re[i] - S.re[i] * D.im[i]; }
    fft2(re, im, n, true);
    const med = Float64Array.from(re).sort(), m = med[med.length >> 1], sd = (med[Math.floor(0.5 * med.length)] - med[Math.floor(0.1587 * med.length)]) || 1, score = re.map(v => (v - m) / sd), cand = [], keep = [];
    const b = Math.ceil(40 / apix);
    for (let y = b; y < n - b; y++) for (let x = b; x < n - b; x++) { const v = score[y * n + x]; if (v > 0.5 && v >= score[y * n + x - 1] && v >= score[y * n + x + 1] && v >= score[(y - 1) * n + x] && v >= score[(y + 1) * n + x]) cand.push([x, y, v]); }
    cand.sort((p, q) => q[2] - p[2]);
    for (const c of cand) if (!keep.some(k => Math.hypot(k[0] - c[0], k[1] - c[1]) * apix < 0.7 * size)) keep.push(c);
    return {score, picks: keep, raw: k => re[k]};
  }
  // found, wrong, missed at a threshold: a pick within 50 Å of a particle's centre is that particle
  function judge(picks, at, apix, thr) {
    const used = new Set(), rows = picks.filter(p => p[2] >= thr).map(p => { const k = at.findIndex((q, i) => !used.has(i) && Math.hypot(q[0] - p[0], q[1] - p[1]) * apix < 50); if (k >= 0) used.add(k); return {p, ok: k >= 0}; });
    return {rows, found: used.size, wrong: rows.length - used.size, missed: at.filter((_, i) => !used.has(i))};
  }
  // a map of scores in one hue: the page's ground at `lo` and below, bright at `hi`
  function heat(cv, v, n, lo, hi, rows = n) {
    const t = el('canvas', {width: n, height: n}), c = t.getContext('2d'), d = c.createImageData(n, n), a = light() ? [236, 240, 244] : [20, 28, 36], b = light() ? [16, 84, 180] : [130, 200, 255];
    for (let i = 0; i < n * rows; i++) { const f = Math.max(0, Math.min(1, (v[i] - lo) / (hi - lo))); for (let k = 0; k < 3; k++) d.data[4 * i + k] = a[k] + f * (b[k] - a[k]); d.data[4 * i + 3] = 255; }
    c.putImageData(d, 0, 0); const g = cv.getContext('2d'); g.clearRect(0, 0, cv.width, cv.height); g.imageSmoothingQuality = 'high'; g.drawImage(t, 0, 0, cv.width, cv.height);
  }
  function pickDemo(stage) {
    const n = 256, apix = 5, P = 820, Q = 264, st = {size: 150, thr: 2, sd: 1.2, answers: false, at: null}, cache = {}, rows = {n};
    const a = panel('The micrograph and the picks', P, 'A simulated micrograph with the picks circled'), b = panel('The correlation map', P, 'How well the disc matches at every place; the peaks above the threshold are marked'), c = panel('Under the disc', Q, 'The cut-out of the micrograph under the disc'), d = panel('The template', Q, 'The template: a bright disc in a dark ring'), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence(), [one, two] = steps('The score at one place', 'The scores along the yellow line');
    plot.setAttribute('aria-label', 'The correlation along the yellow line, with the threshold'); let res = null, j = null;
    const mic = () => cache[st.sd] || (cache[st.sd] = (m => Object.assign(m, {S: spectrum(m.img)}))(micrograph(CELERIS_WIKI_MODEL, n, apix, st.sd))), R = () => st.size / 2 / apix, scoreAt = () => res.score[Math.round(st.at[1]) * n + Math.round(st.at[0])];
    const line = () => { if (!res) return; const y = Math.round(st.at[1]), top = 1.1 * Math.max(6, ...res.picks.slice(1, 8).map(p => p[2])); lines(plot, {x: [0, n * apix], y: [-3, top], xt: [0, 250, 500, 750, 1000, 1250].map(v => [v, v + ' Å']), yt: [[0, '0'], [5, '5']], xl: 'position along the yellow line', level: [st.thr, 'threshold'], series: [{p: Array.from({length: rows.n > y ? n : 0}, (_, x) => [x * apix, res.score[y * n + x]]), c: hue(0)}], at: rows.n > y ? [st.at[0] * apix, scoreAt()] : null}); };
    const draw = perFrame(() => {
      const M = mic(), u = P / n, [X, Y] = st.at, r = R(), whole = rows.n === n; j = judge(res.picks, M.at, apix, st.thr);
      grey(a.cv, M.img, n, n, 2.6 * Math.sqrt(variance(M.img))); heat(b.cv, res.score, n, 0, Math.max(5, res.picks.length > 6 ? res.picks[3][2] : 5), rows.n);
      const ga = a.cv.getContext('2d'), gb = b.cv.getContext('2d'), ring = (g, x, y, rad, col, w = 4, dash = []) => { g.beginPath(); g.arc(x * u, y * u, rad * u, 0, 7); g.setLineDash(dash); g.strokeStyle = col; g.lineWidth = w; g.stroke(); g.setLineDash([]); };
      if (whole) for (const {p, ok} of j.rows) { const col = !st.answers ? '#3987e5' : ok ? '#1baf7a' : '#e66767'; ring(ga, p[0], p[1], r, col); ring(gb, p[0], p[1], 2.6, st.answers ? col : hue(1), 5); }
      if (whole && st.answers) for (const q of j.missed) ring(ga, q[0], q[1], r, YELLOW, 4, [12, 9]);
      for (const g of [ga, gb]) { g.strokeStyle = YELLOW; g.globalAlpha = 0.8; g.lineWidth = 2; g.beginPath(); g.moveTo(0, Y * u); g.lineTo(P, Y * u); g.stroke(); g.globalAlpha = 1; } ring(ga, X, Y, r, YELLOW, 6); ring(gb, X, Y, 4, YELLOW, 4);
      const m = 2 * Math.ceil(1.6 * r / 2) * 2, cut = new Float64Array(m * m), tem = new Float64Array(m * m); for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { const ix = Math.round(X) + x - m / 2, iy = Math.round(Y) + y - m / 2, q = Math.hypot(x - m / 2, y - m / 2); cut[y * m + x] = ix >= 0 && iy >= 0 && ix < n && iy < n ? M.img[iy * n + ix] : 0; tem[y * m + x] = q <= r ? 1 : q <= 1.41 * r ? -1 : 0; }
      grey(c.cv, cut, m, m, 2.6 * Math.sqrt(variance(M.img))); grey(d.cv, tem, m, m, 1.3); const gc = c.cv.getContext('2d'); gc.strokeStyle = YELLOW; gc.lineWidth = 3; gc.beginPath(); gc.arc(Q / 2, Q / 2, r / m * Q, 0, 7); gc.stroke();
      line(); legend.style.visibility = st.answers ? 'visible' : 'hidden'; if (!whole) return;
      const s = scoreAt(), here = `At the yellow circle the disc is ${res.raw(Math.round(Y) * n + Math.round(X)) > 0 ? 'brighter' : 'darker'} than the ring around it: score ${s.toFixed(1).replace('-', '−')}. `;
      say.textContent = here + (st.answers ? `${j.rows.length} peaks are above the threshold: ${j.found} of the ${M.at.length} particles are found, ${j.missed.length} missed, and ${j.wrong === 1 ? '1 pick is not a particle' : j.wrong + ' picks are not particles'}.` : `${j.rows.length} peaks of the map are above the threshold, and each becomes a pick.`);
    });
    const again = perFrame(() => { res = discPicks(mic().S, n, apix, st.size); st.at = (st.at || res.picks[3].slice(0, 2)).map(inner); draw(); });
    function* scan() { const keep = st.at.slice(); say.textContent = 'The disc visits every place of the micrograph. Each time its score becomes one point of the map on the right.'; for (let y = 0; y < n; y += 16) for (let x = 0; x < n; x += 32) { rows.n = Math.min(n - 1, y + Math.round(16 * x / n)); st.at = [x, y]; draw(); yield 24; } rows.n = n; st.at = keep; draw(); }
    const go = button('Slide the disc over the micrograph', () => { if (run.busy) { run.stop(); rows.n = n; draw(); } else run.start(scan()); }), run = runner(go, ['Slide the disc over the micrograph', 'Stop']);
    const ans = el('input', {type: 'checkbox'}); ans.addEventListener('change', () => { st.answers = ans.checked; draw(); });
    const legend = key(['tru', 'a particle'], ['dn', 'not a particle'], ['miss', 'a particle that was missed']), stop = fn => v => { run.stop(); rows.n = n; fn(v); };
    const mix = el('div', {className: 'dmix'}, c.box, d.box, el('div', {}, two, plot));
    stage.replaceChildren(
      el('div', {className: 'dctl two'}, slider('Size of the disc', 60, 300, 5, st.size, v => v + ' Å', stop(v => { st.size = v; again(); })), slider('Lowest score for a pick (threshold)', 0.5, 6, 0.1, st.thr, v => v.toFixed(1), stop(v => { st.thr = v; draw(); })),
        go, choice('Noise', [['0.6', 'Little'], ['1.2', 'Medium'], ['2.5', 'Strong']], '1.2', stop(v => { st.sd = +v; again(); })), el('label', {className: 'dchk'}, ans, el('span', {textContent: 'Show the answers'}))),
      el('div', {className: 'drow pair'}, a.box, b.box), legend, one, mix, say);
    const inner = v => { const e = Math.ceil(1.41 * R()) + 1; return Math.max(e, Math.min(n - 1 - e, v)); };      // the whole template lies on the micrograph
    for (const cv of [a.cv, b.cv]) { cv.tabIndex = 0; cv.addEventListener('keydown', e => { const d = {ArrowLeft: [-3, 0], ArrowRight: [3, 0], ArrowUp: [0, -3], ArrowDown: [0, 3]}[e.key]; if (!d || run.busy) return; e.preventDefault(); st.at = st.at.map((v, k) => inner(v + d[k])); draw(); }); cv.style.cursor = 'crosshair'; const to = e => { if (run.busy) return; const q = cv.getBoundingClientRect(), f = inner; st.at = [f((e.clientX - q.left) / q.width * n), f((e.clientY - q.top) / q.height * n)]; draw(); }; cv.addEventListener('pointerdown', to); cv.addEventListener('pointermove', e => { if (e.pointerType === 'mouse' || e.buttons) to(e); }); }
    new ResizeObserver(line).observe(plot); onTheme(draw); again();
  }

  // ------------------------------------------------------------------------------------------------ a reference in noise
  // reference pictures, n x n, mean 0 and variance 1 inside the disc that is compared
  function references(model, n) {
    const prot = project(atoms(model), FRONT, n, 216 / n, 5), face = new Float32Array(n * n), u = n / 2;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const X = (x - u) / u, Y = (y - u) / u, r = Math.hypot(X, Y), s = (d, w) => 1 / (1 + Math.exp((Math.abs(d) - w) * u / 0.5)), a = Math.atan2(Y, X);
      face[y * n + x] = s(r - 0.72, 0.07) + s(Math.hypot(X - 0.25, Y + 0.22), 0.1) + s(Math.hypot(X + 0.25, Y + 0.22), 0.1) + s(r - 0.42, 0.06) * (a > 0.35 && a < Math.PI - 0.35);
    }
    return {protein: prot, smiley: face};
  }
  // every image is turned and moved to where it fits the reference best, and added; noise only, or the protein in noise
  class Aligner {
    constructor(ref, n, truth = null, seed = 2) {
      Object.assign(this, {n, truth, g: random(seed), sum: new Float64Array(n * n), count: 0, px: []});
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (Math.hypot(x - n / 2, y - n / 2) < n / 2 - 3) this.px.push(y * n + x);
      const m = this.px.reduce((s, i) => s + ref[i], 0) / this.px.length, sd = Math.sqrt(this.px.reduce((s, i) => s + (ref[i] - m) ** 2, 0) / this.px.length);
      this.ref = ref.map(v => (v - m) / sd); this.refs = Array.from({length: 60}, (_, a) => { const t = turned(this.ref, n, 6 * a); return Float32Array.from(this.px, i => t[i]); });
    }
    add(N_) {
      const {n, px, g} = this;
      for (let k = 0; k < N_; k++) {
        const im = new Float32Array(n * n);
        if (this.truth) { const t = turned(this.truth, n, 360 * g()); for (let i = 0; i < im.length; i++) im[i] = t[i]; }
        for (let i = 0; i < im.length; i++) im[i] += normal(g);
        let top = -Infinity, at = null;
        for (let a = 0; a < 60; a++) for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const r = this.refs[a], o = dy * n + dx; let c = 0; for (let i = 0; i < px.length; i++) c += r[i] * im[px[i] + o]; if (c > top) { top = c; at = [a, dx, dy]; } }
        const s = new Float32Array(n * n); for (const i of px) s[i] = im[i + at[2] * n + at[1]];
        const b = turned(s, n, -6 * at[0]); for (let i = 0; i < b.length; i++) this.sum[i] += b[i];
        this.count++;
      }
    }
    likeness() { const a = Float64Array.from(this.px, i => this.sum[i]), b = Float64Array.from(this.px, i => this.ref[i]); return this.count ? correlation(a, b) : 0; }
  }
  function biasDemo(stage) {
    const n = 36, P = 528, MAX = 1000, refs = references(CELERIS_WIKI_MODEL, n), st = {ref: 'smiley', data: 'noise'};
    const a = panel('What you expect (the reference)', P, 'The reference picture'), b = panel('', P, 'One image'), c = panel('', P, 'The average of the aligned images'), say = sentence();
    let A = null, timer = null;
    const stop = () => { clearTimeout(timer); timer = null; go.textContent = 'Add images'; };
    const show = () => {
      const mean = A.sum.map(v => v / Math.max(1, A.count)); grey(c.cv, mean, n, n, A.count ? 3 * Math.sqrt(variance(mean)) : 1);
      c.t.textContent = A.count ? `${A.count} images, lined up and averaged` : 'The average: nothing yet';
      const like = Math.round(100 * A.likeness());
      say.textContent = !A.count ? (st.data === 'noise' ? 'The images hold nothing but noise. Press "Add images".' : 'Every image holds the protein, hidden in noise. Press "Add images".') :
        `The average resembles the reference to ${like}\u00a0%. ` + (st.data === 'noise' ? 'Yet there is nothing in the images: each was turned and moved until its noise looked most like the reference.' : st.ref === 'protein' ? 'Here it is real, but this number alone could not tell you so.' : 'The protein is in every image, but the wrong reference left its mark.');
    };
    const fresh = () => {
      stop();
      const R = refs[st.ref], t = refs.protein, m = t.reduce((x, y) => x + y, 0) / t.length, sd = Math.sqrt(variance(t)), truth = st.data === 'noise' ? null : t.map(v => 0.45 * (v - m) / sd);
      A = new Aligner(R, n, truth); grey(a.cv, A.ref, n, n, 3);
      const g = random(77), im = Float32Array.from({length: n * n}, (_, i) => (truth ? truth[i] : 0) + normal(g)); grey(b.cv, im, n, n, 3);
      b.t.textContent = st.data === 'noise' ? 'One image: only noise' : 'One image: protein and noise'; show();
    };
    const go = button('Add images', () => { if (timer) return stop(); if (A.count >= MAX) fresh(); go.textContent = 'Pause'; const step = () => { A.add(Math.min(A.count < 20 ? 2 : 20, MAX - A.count)); show(); if (A.count < MAX) timer = setTimeout(step, 60); else stop(); }; timer = setTimeout(step, 30); });
    stage.replaceChildren(
      el('div', {className: 'dctl'}, go, button('Start again', fresh), choice('Reference', [['smiley', 'A smiley'], ['protein', 'The protein']], 'smiley', v => { st.ref = v; fresh(); }), choice('What is in the images', [['noise', 'Only noise'], ['protein', 'The protein, in noise']], 'noise', v => { st.data = v; fresh(); })),
      el('div', {className: 'drow'}, a.box, b.box, c.box), say);
    fresh();
  }

  // ------------------------------------------------------------------------------------------------ sharpening
  const BLUR = 150;                                           // the B-factor (Å^2) the map was blurred with
  // the mean of two half maps of `particles`, blurred by BLUR and sharpened by B, with or without weighting by the FSC
  // (`what`: 'map', or 'signal': the protein's part of it alone, known here)
  function sharpened(world, H, B, weight, what = 'map') {
    const n = FN, S = what === 'signal' ? world.F : spectrum(H.mean), w = H.fsc.map((f, k) => !weight ? 1 : H.k !== null && k > H.k ? 0 : Math.sqrt(Math.max(0, 2 * f / (1 + f))));
    return filtered(S, n, r => { const k = Math.round(r), s = r / (n * FAPIX); return k < n / 2 ? w[k] * Math.exp((B - BLUR) * s * s / 4) : 0; });
  }
  // how strong detail of 6 Å is (1 = as in the protein) and which share of the map's variance is noise
  function sharpness(world, H, B, weight) {
    const map = sharpened(world, H, B, weight), sig = sharpened(world, H, B, weight, 'signal'), k0 = Math.round(FN * FAPIX / 6), S = spectrum(sig), T = world.F; let a = 0, b = 0;
    for (let i = 0; i < FN * FN; i++) if (Math.abs(world.ring[i] - k0) < 3) { a += S.re[i] ** 2 + S.im[i] ** 2; b += T.re[i] ** 2 + T.im[i] ** 2; }
    const d = variance(map.map((v, i) => v - sig[i]));
    return {map, strength: Math.sqrt(a / b), noise: d / (d + variance(sig))};
  }
  function sharpenDemo(stage) {
    const world = fscWorld(CELERIS_WIKI_MODEL), n = FN, P = 528, m = 160, st = {B: 0, weight: false}, H = halves(world, {particles: 2e5, mask: 'none', shared: false}), truth = filtered(world.F, n, r => +(r < n * FAPIX / 3.5));
    const a = panel('Straight from the refinement', P, 'The blurred map'), b = panel('', P, 'The sharpened map'), c = panel('The real protein', P, 'The protein itself'), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence(), sc = x => 4.5 * Math.sqrt(variance(x));
    plot.setAttribute('aria-label', 'The strength of each detail size in the map and in the protein');
    const power = img => { const S = spectrum(img), p = new Float64Array(n / 2), q = new Float64Array(n / 2); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const k = Math.round(ringOf(x, y, n)), i = y * n + x; if (k < n / 2) { p[k] += S.re[i] ** 2 + S.im[i] ** 2; q[k]++; } } return Array.from(p, (v, k) => Math.log10(1e-12 + v / q[k]) / 2); };
    const pt = power(filtered(world.F, n, () => 1)), box = n * FAPIX, pts = p => p.slice(6, 120).map((v, i) => [(i + 6) / box, Math.max(-3, v - pt[6])]);
    const draw = perFrame(() => {
      const q = sharpness(world, H, st.B, st.weight), f = q.map, pc = v => Math.round(100 * v);
      grey(b.cv, f, n, m, sc(f)); b.t.textContent = st.B ? `Sharpened by ${st.B} Å²` : 'Not sharpened yet';
      lines(plot, {x: [0, 0.4], y: [-3, 0.6], xt: [20, 10, 6, 4, 3, 2.5].map(d => [1 / d, d + ' Å']), yt: [[0, 'strong'], [-2.8, 'weak']], xl: 'coarse  ←  size of the detail  →  fine', series: [{p: pts(power(f)), c: hue(0)}, {p: pts(pt), c: ink('--ink3'), w: 1.5, dash: [4, 4]}]});
say.textContent = `Detail of 6 Å has ${pc(q.strength)}\u00a0% of its real strength, and ${pc(q.noise)}\u00a0% of what you see is noise. `.replace(/ 0\u00a0%/, ' less than 1\u00a0%') + (q.noise > 0.5 ? 'Too much: the noise drowns the protein.' : q.strength < 0.7 ? 'The fine detail is too weak.' : q.strength <= 1.3 ? (q.noise > 0.25 ? 'The fine detail is as strong as it should be, but a lot of noise came with it.' : 'The fine detail is about as strong as it should be.') : 'Too much: the fine detail is stronger than in the protein.');
    });
    const w = el('input', {type: 'checkbox'}); w.addEventListener('change', () => { st.weight = w.checked; draw(); });
    stage.replaceChildren(
      el('div', {className: 'dctl'}, slider('Sharpening (B-factor)', 0, 400, 10, 0, v => v + ' Å²', v => { st.B = v; draw(); }), el('label', {className: 'dchk'}, w, el('span', {textContent: 'Leave out what the two half maps do not agree on'}))),
      el('div', {className: 'drow'}, a.box, b.box, c.box), key(['up', 'your map'], ['ref', 'the real protein']), plot, say);
    const raw = sharpened(world, H, 0, false); grey(a.cv, raw, n, m, sc(raw)); grey(c.cv, truth, n, m, sc(truth)); scaleBar(c.cv, P / m / FAPIX);
    new ResizeObserver(draw).observe(plot); onTheme(draw); draw();
  }

  // ------------------------------------------------------------------------------------------------ helices
  const TMV = {rise: 1.41, twist: 22.03}, HN = 128, HAPIX = 3.4;
  const SUBUNIT = [[28, 0, 0], [38, 4, 3], [48, -3, 5], [58, 3, 1], [68, -2, -4], [78, 5, -2], [84, -4, 4]];      // radius (Å), angle (degrees), height (Å)
  // the blobs of a right-handed helix about z: subunit k turned by k x twist and raised by k x rise
  function helix(rise, twist, half = HN * HAPIX / 2 + 12) {
    const K = Math.ceil(half / rise), out = new Float32Array(3 * SUBUNIT.length * (2 * K + 1)); let o = 0;
    for (let k = -K; k <= K; k++) for (const [r, a, z] of SUBUNIT) { const t = (k * twist + a) * Math.PI / 180; out[o++] = r * Math.cos(t); out[o++] = r * Math.sin(t); out[o++] = k * rise + z; }
    return out;
  }
  const SIDE = [1, 0, 0, 0, 0, -1, 0, 1, 0];                  // from the side: x to the right, the axis upwards, y into the screen
  // the side view's spectrum of strengths, ends faded out, the strength per subunit the same for every rise
  function helixPower(rise, twist) {
    const n = HN, img = project(helix(rise, twist), SIDE, n, HAPIX, 3.4), w = Float64Array.from({length: n}, (_, i) => Math.sin(Math.PI * (i + 0.5) / n) ** 2), S = spectrum(img.map((v, i) => v * rise * w[Math.floor(i / n)]));
    return {img, p: S.re.map((v, i) => Math.hypot(v, S.im[i]))};
  }
  // likeness of two patterns between 60 and 7.5 Å, off the equator
  function patternLikeness(p, q) {
    const a = [], b = []; for (let y = 2; y < HN / 2; y++) for (let x = 0; x < HN; x++) { const s = ringOf(x, y, HN) / (HN * HAPIX); if (s > 1 / 60 && s < 1 / 7.5) { a.push(Math.sqrt(p[y * HN + x])); b.push(Math.sqrt(q[y * HN + x])); } }
    return correlation(a, b);
  }
  function helixDemo(stage) {
    const st = {rise: 2, twist: 30}, P = 528, n = HN, T = helixPower(TMV.rise, TMV.twist);
    const a = panel('Your helix', P, 'The helix with your rise and twist'), b = panel('Its picture from the side', P, 'The projection'), c = panel('Left: the virus. Right: yours', P, 'The two diffraction patterns'), say = sentence();
    const top = T.p.reduce((m, v, i) => (Math.floor(i / n) > 1 && Math.floor(i / n) < n - 1 ? Math.max(m, v) : m), 0);
    const draw = perFrame(() => {
      const g = a.cv.getContext('2d'), u = P / (HN * HAPIX), H = helixPower(st.rise, st.twist), K = Math.ceil(240 / st.rise), pts = [];
      g.clearRect(0, 0, P, P);
      for (let k = -K; k <= K; k++) { const t = (k * st.twist - 90) * Math.PI / 180; pts.push([84 * Math.cos(t), 84 * Math.sin(t), k * st.rise, k]); }
      pts.sort((p, q) => q[1] - p[1]);
      for (const [x, y, z, k] of pts) { if (y > 30) continue; const near = 0.5 - y / 180; g.globalAlpha = 0.25 + 0.75 * near; g.fillStyle = k === 0 ? '#f2b33d' : k === 1 ? hue(1) : hue(0); g.beginPath(); g.arc(P / 2 + x * u, P / 2 - z * u, 6 + 7 * near + 3 * (k === 0 || k === 1), 0, 7); g.fill(); g.strokeStyle = ink('--bg'); g.lineWidth = 1.5; g.stroke(); }
      g.globalAlpha = 1;
      const m = H.img.reduce((x, y) => x + y, 0) / H.img.length; grey(b.cv, H.img.map(v => v - m), n, n, 3 * Math.sqrt(variance(H.img)));
      const t = el('canvas', {width: n, height: n}), q = t.getContext('2d'), d = q.createImageData(n, n);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = ((y + n / 2) % n) * n + Math.min(n / 2 - 1, Math.abs(x - n / 2)), v = 255 * Math.min(1, (x < n / 2 ? T.p : H.p)[i] / top) ** 0.42, o = 4 * (y * n + x); d.data[o] = d.data[o + 1] = d.data[o + 2] = v; d.data[o + 3] = 255; }
      q.putImageData(d, 0, 0); const e = c.cv.getContext('2d'); e.imageSmoothingQuality = 'high'; e.drawImage(t, 0, 0, P, P); e.fillStyle = '#f2b33d'; e.fillRect(P / 2 - 1, 0, 2, P);
      const cc = patternLikeness(T.p, H.p), pitch = 360 / st.twist * st.rise, right = Math.abs(st.rise - TMV.rise) < 0.016 && Math.abs(st.twist - TMV.twist) < 0.11;
      say.textContent = `One turn holds ${(360 / st.twist).toFixed(1)} subunits and climbs ${pitch.toFixed(1)} Å. The patterns agree to ${Math.max(0, Math.round(100 * cc))}\u00a0%. ` + (right ? 'You have found the symmetry of the virus.' : Math.abs(pitch - TMV.rise * 360 / TMV.twist) < 0.4 ? 'The lines are at the right heights, but their shapes must match too.' : '');
    });
    const R = slider('Rise: how far up the next subunit sits', 0.8, 4, 0.01, st.rise, v => v.toFixed(2) + ' Å', v => { st.rise = v; draw(); }), W = slider('Twist: how far round it sits', 12, 45, 0.05, st.twist, v => v.toFixed(2) + '°', v => { st.twist = v; draw(); });
    stage.replaceChildren(el('div', {className: 'dctl two'}, R, W, button('Show the answer', () => { Object.assign(st, TMV); R.set(st.rise); W.set(st.twist); draw(); })), el('div', {className: 'drow'}, a.box, b.box, c.box), say);
    onTheme(draw); draw();
  }

  // ------------------------------------------------------------------------------------------------ the missing wedge
  // a slice through a cell-like object, the beam from above: a vesicle with dots, two filaments and a flat membrane
  function cellSlice(n) {
    const out = new Float64Array(n * n), soft = (d, w) => 1 / (1 + Math.exp((Math.abs(d) - w) / 0.5)), dots = [[-0.12, 0.1], [0.05, -0.12], [0.13, 0.09], [0.5, -0.7], [0.48, -0.36], [0.5, 0.12], [-0.62, -0.62]];
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const X = 2 * x / n - 1, Y = 2 * y / n - 1, px = n / 2, r = Math.hypot(X + 0.05, Y) * px; let v = 0;
      v += soft(r - 0.36 * px, 1.3);
      for (const [a, b] of dots) v += 1.2 * soft(Math.hypot(X - a, Y - b) * px, 3.2);
      if (Math.abs(X) < 0.75) v += soft((Y - 0.66) * px, 1.3);
      if (Math.abs(Y) < 0.5) v += soft((X - 0.74) * px, 1.3);
      if (Math.abs(Y) < 0.4) v += soft((X + 0.68 - 0.35 * Y) * px, 1.3);
      out[y * n + x] = v;
    }
    return out;
  }
  // the lines of the slice's transform that tilts from -max to max in steps fill (the beam along y at tilt 0): weight 0 .. 1
  function tiltCoverage(n, max, step) {
    const w = new Float64Array(n * n), ang = []; for (let a = 0; a <= max + 1e-9; a += step) { ang.push(a); if (a && a < 90) ang.push(-a); }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const X = x < n / 2 ? x : x - n, Y = y < n / 2 ? y : y - n; let t = 0;
      if (Math.hypot(X, Y) < n / 2) for (const a of ang) { const d = Math.abs(-X * Math.sin(a * Math.PI / 180) + Y * Math.cos(a * Math.PI / 180)); if (d < 1) t = Math.max(t, 1 - d); }
      w[y * n + x] = t;
    }
    return {w, tilts: ang.length};
  }
  function wedgeDemo(stage) {
    const n = 128, P = 528, st = {max: 60, step: 3}, obj = cellSlice(n), m = obj.reduce((a, b) => a + b, 0) / obj.length, S = spectrum(obj.map(v => v - m));
    const a = panel('The sample, cut open', P, 'The object'), b = panel('What the tilts measure', P, 'The filled part of the transform'), c = panel('The tomogram, cut the same way', P, 'The reconstruction'), say = sentence();
    const draw = perFrame(() => {
      const C = tiltCoverage(n, st.max, st.step), f = filtered(S, n, (r, x, y) => C.w[y * n + x]);
      grey(c.cv, f, n, n, 4 * Math.sqrt(variance(f)));
      const t = el('canvas', {width: n, height: n}), q = t.getContext('2d'), d = q.createImageData(n, n), col = light() ? [42, 120, 214] : [57, 135, 229];
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = ((y + n / 2) % n) * n + (x + n / 2) % n, o = 4 * (y * n + x); for (let k = 0; k < 3; k++) d.data[o + k] = col[k]; d.data[o + 3] = 255 * C.w[i]; }
      q.putImageData(d, 0, 0); const g = b.cv.getContext('2d'); g.clearRect(0, 0, P, P); g.imageSmoothingQuality = 'high'; g.drawImage(t, 0, 0, P, P); g.strokeStyle = ink('--line'); g.lineWidth = 2; g.beginPath(); g.arc(P / 2, P / 2, P / 2 - 2, 0, 7); g.stroke();
      const miss = Math.round(100 * (90 - st.max) / 90);
      say.textContent = `${C.tilts} pictures, up to ${st.max}° to each side. ` + (miss ? `${miss}\u00a0% of the directions are missing` : 'No direction is missing') + `; the tomogram resembles the sample to ${Math.round(100 * correlation(f, obj))}\u00a0%.`;
    });
    stage.replaceChildren(
      el('div', {className: 'dctl two'}, slider('Highest tilt', 10, 90, 1, st.max, v => '±' + v + '°', v => { st.max = v; draw(); }), slider('Step between tilts', 1, 15, 1, st.step, v => v + '°', v => { st.step = v; draw(); })), el('div', {className: 'drow'}, a.box, b.box, c.box), say);
    grey(a.cv, obj.map(v => v - m), n, n, 4 * Math.sqrt(variance(obj)));
    const g = a.cv.getContext('2d'); g.strokeStyle = g.fillStyle = '#f2b33d'; g.lineWidth = 5; g.beginPath(); g.moveTo(40, 16); g.lineTo(40, 84); g.stroke(); g.beginPath(); g.moveTo(26, 76); g.lineTo(54, 76); g.lineTo(40, 102); g.fill(); g.font = '24px system-ui, sans-serif'; g.fillText('beam', 62, 60);
    onTheme(draw); draw();
  }

  // ------------------------------------------------------------------------------------------------ 3D refinement
  const mul = (A, B) => Array.from({length: 9}, (_, i) => { const r = 3 * Math.floor(i / 3), c = i % 3; return A[r] * B[c] + A[r + 1] * B[c + 3] + A[r + 2] * B[c + 6]; });
  const transpose = A => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
  const angleOf = R => Math.acos(Math.max(-1, Math.min(1, (R[0] + R[4] + R[8] - 1) / 2))) * 180 / Math.PI;
  const D2 = [[1, 0, 0, 0, 1, 0, 0, 0, 1], [1, 0, 0, 0, -1, 0, 0, 0, -1], [-1, 0, 0, 0, 1, 0, 0, 0, -1], [-1, 0, 0, 0, -1, 0, 0, 0, 1]];
  // viewing directions about `step` degrees apart over the sphere, each with every in-plane angle
  function poseGrid(step) {
    const nd = Math.round(41253 / step / step), np = Math.round(360 / step), out = [];
    for (let i = 0; i < nd; i++) { const tilt = Math.acos(1 - 2 * (i + 0.5) / nd) * 180 / Math.PI, rot = (i * 137.50776) % 360; for (let p = 0; p < np; p++) out.push(euler(rot, tilt, p * 360 / np + 7 * i)); }
    return out;
  }
  // the frequencies compared: half of the plane (the other half is its mirror image), rings 2 .. lim
  const halfPlane = lim => { const o = [], R = Math.floor(lim); for (let y = -R; y <= R; y++) for (let x = 0; x <= R; x++) if ((x || y > 0) && x * x + y * y <= lim * lim && x * x + y * y >= 4) o.push([x, y]); return o; };
  // the transform of a map (zero frequency at index 0, the origin in the box's middle), the interpolation's fall-off undone
  function transformOf(map) {
    const n = RN, re = Float64Array.from(map), im = new Float64Array(map.length), g = Float64Array.from({length: n}, (_, i) => { const u = Math.PI * (i - n / 2) / n; return u ? (u / Math.sin(u)) ** 2 : 1; });
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) if (re[k]) re[k] *= g[x] * g[y] * g[z];
    fft3(re, im, n);
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) if ((x + y + z) & 1) { re[k] *= -1; im[k] *= -1; }
    return {re, im};
  }
  // the slice of a transform at orientation A, at the frequencies pts, into re / im from offset o; returns its power
  function sliceAt(F, A, pts, re, im, o = 0) {
    const n = RN, m = n * n; let pw = 0;
    for (let j = 0; j < pts.length; j++) {
      const x = pts[j][0], y = pts[j][1], X = A[0] * x + A[3] * y + n, Y = A[1] * x + A[4] * y + n, Z = A[2] * x + A[5] * y + n, fx = Math.floor(X), fy = Math.floor(Y), fz = Math.floor(Z), dx = X - fx, dy = Y - fy, dz = Z - fz;
      const x0 = fx % n, x1 = (fx + 1) % n, y0 = (fy % n) * n, y1 = ((fy + 1) % n) * n, z0 = (fz % n) * m, z1 = ((fz + 1) % n) * m, f = V => (1 - dz) * ((1 - dy) * ((1 - dx) * V[z0 + y0 + x0] + dx * V[z0 + y0 + x1]) + dy * ((1 - dx) * V[z0 + y1 + x0] + dx * V[z0 + y1 + x1])) + dz * ((1 - dy) * ((1 - dx) * V[z1 + y0 + x0] + dx * V[z1 + y0 + x1]) + dy * ((1 - dx) * V[z1 + y1 + x0] + dx * V[z1 + y1 + x1]));
      const a = f(F.re), b = f(F.im); re[o + j] = a; im[o + j] = b; pw += a * a + b * b;
    }
    return pw;
  }
  // blobs of random size and weight in the particle's sphere: the start of an ab initio map
  function randomBlobs(seed, radius = 80) {
    const g = random(seed), b = Array.from({length: 40}, () => { let p; do p = [0, 1, 2].map(() => 2 * g() - 1); while (Math.hypot(...p) > 1); return [...p.map(v => v * radius), 10 + 12 * g(), 0.3 + g()]; });
    return Float64Array.from({length: RN ** 3}, (_, k) => { const x = (k % RN - RN / 2) * RAPIX, y = (Math.floor(k / RN) % RN - RN / 2) * RAPIX, z = (Math.floor(k / RN / RN) - RN / 2) * RAPIX; let v = 0; for (const [a, c, d, s, w] of b) { const q = ((x - a) ** 2 + (y - c) ** 2 + (z - d) ** 2) / (2 * s * s); if (q < 12) v += w * Math.exp(-q); } return v; });
  }
  // a map without detail finer than lim rings, and nothing outside the particle's sphere
  function coarse(map, lim, radius = 112) {
    const n = RN, re = Float64Array.from(map), im = new Float64Array(map.length); fft3(re, im, n);
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) { const r = Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n, z < n / 2 ? z : z - n), f = 1 / (1 + Math.exp((r - lim) / 0.5)); re[k] *= f; im[k] *= f; }
    fft3(re, im, n, true);
    return sphere(re, radius);
  }
  const sphere = (v, radius = 112) => { for (let z = 0, k = 0; z < RN; z++) for (let y = 0; y < RN; y++) for (let x = 0; x < RN; x++, k++) if (Math.hypot(x - RN / 2, y - RN / 2, z - RN / 2) * RAPIX > radius) v[k] = 0; return v; };
  // projection matching: every image is compared with views of the map from everywhere, placed where it fits best, and
  // the map is made again. `match`: one image; `finish`: the round's map
  class Solver3D {
    constructor(images, map, {step = 15} = {}) { Object.assign(this, {images, map, step, poses: images.map(() => null), sets: [], round: 0}); }
    prepare(lim) {                                    // the views of the map that a round compares with (this.only: of which directions)
      const pts = halfPlane(lim), all = poseGrid(this.step), grid = this.only ? all.filter(this.only) : all, m = pts.length, re = new Float32Array(grid.length * m), im = new Float32Array(grid.length * m), F = transformOf(this.map), pw = grid.map((A, i) => sliceAt(F, A, pts, re, im, i * m));
      this.views = {lim, pts, grid, m, re, im, pw, F};
    }
    data(i) { const {pts} = this.views, s = this.images[i], a = new Float32Array(pts.length), b = new Float32Array(pts.length); pts.forEach(([x, y], j) => { const k = ((y + RN) % RN) * RN + x; a[j] = s.re[k]; b[j] = s.im[k]; }); return [a, b]; }
    scan(i) {                                         // how well picture i fits every view of the grid
      const {grid, m, re, im, pw} = this.views, [a, b] = this.data(i), out = new Float32Array(grid.length);
      for (let g = 0, o = 0; g < grid.length; g++, o += m) { let c = 0; for (let j = 0; j < m; j++) c += a[j] * re[o + j] + b[j] * im[o + j]; out[g] = c / (Math.sqrt(pw[g]) || 1); }
      return out;
    }
    match(i, fine = 2) {                              // the best of the grid, then closer and closer around it
      const {pts, grid, m, F} = this.views, [a, b] = this.data(i), c_ = this.scan(i); let at = 0; for (let g = 1; g < c_.length; g++) if (c_[g] > c_[at]) at = g;
      let A = grid[at], top = c_[at]; const u = new Float32Array(m), v = new Float32Array(m);
      for (let h = this.step / 2, k = 0; k < fine; k++, h /= 2) { const base = A; for (let p = -1; p <= 1; p++) for (let q = -1; q <= 1; q++) for (let r = -1; r <= 1; r++) { if (!p && !q && !r) continue; const B = mul(small(p * h, q * h, r * h), base), w = sliceAt(F, B, pts, u, v); let c = 0; for (let j = 0; j < m; j++) c += a[j] * u[j] + b[j] * v[j]; c /= Math.sqrt(w) || 1; if (c > top) { top = c; A = B; } } }
      this.poses[i] = A; this.sets[i] = null;
      return top;
    }
    share(i, keep = 8) {                              // the best `keep` orientations with their probabilities
      const c = this.scan(i), grid = this.views.grid, best = Array.from(c.keys()).sort((p, q) => c[q] - c[p]).slice(0, keep), w = best.map(g => Math.exp((Math.max(0, c[g]) ** 2 - c[best[0]] ** 2) / this.images[i].nv)), t = w.reduce((p, q) => p + q, 0);
      const kept = best.map((g, k) => ({A: grid[g], w: w[k] / t})).filter(h => h.w > 0.01), sum = kept.reduce((p, h) => p + h.w, 0); for (const h of kept) h.w /= sum;
      this.poses[i] = grid[best[0]]; this.sets[i] = kept;
      return c;
    }
    finish(used, lim, rate = 1) {
      const list = used.flatMap(i => (this.sets[i] || [{A: this.poses[i], w: 1}]).map(h => ({...this.images[i], ...h}))), map = sphere(reconstruct(list, list.length, lim, this.images.wiener));
      this.said = map; this.map = rate < 1 ? this.map.map((v, i) => (1 - rate) * v + rate * map[i]) : map; this.round++;
    }
  }
  // a turn by small angles (degrees) about the image's three axes
  const small = (a, b, c) => { const [x, y, z] = [a, b, c].map(v => v * Math.PI / 180), l = Math.hypot(x, y, z), s = l ? Math.sin(l) / l : 1, k = l ? (1 - Math.cos(l)) / l / l : 0.5, C = Math.cos(l); return [C + k * x * x, k * x * y - s * z, k * x * z + s * y, k * x * y + s * z, C + k * y * y, k * y * z - s * x, k * x * z - s * y, k * y * z + s * x, C + k * z * z]; };
  // how the found orientations compare with the true ones, up to one common turn, the hand and the protein's symmetry:
  // the turn R (found = true x R), the hand, and the share of images within `tol` degrees
  function placed(poses, images, tol = 12, free = true) {
    const idx = poses.map((p, i) => i).filter(i => poses[i]); let best = {n: -1};
    for (const hand of free ? [1, -1] : [1]) {
      const T = idx.map(i => hand > 0 ? images[i].A : images[i].A.map((v, k) => k < 6 ? -v : v)), err = R => idx.map((i, k) => Math.min(...D2.map(S => angleOf(mul(transpose(poses[i]), mul(T[k], mul(S, R)))))));
      for (const R of free ? idx.slice(0, 60).map((i, k) => mul(transpose(T[k]), poses[i])) : [D2[0]]) { const e = err(R), n = e.filter(v => v < tol).length; if (n > best.n) best = {n, R, hand, share: n / idx.length, median: e.sort((a, b) => a - b)[e.length >> 1]}; }
    }
    return best;
  }
  // a map turned back into the protein's frame: value at p = map at R^T p (mirrored for the other hand)
  function inFrame(map, R, hand) {
    const n = RN, h = n / 2, m = n * n, out = new Float64Array(map.length);
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) {
      const a = hand * (x - h), b = hand * (y - h), c = hand * (z - h), X = R[0] * a + R[3] * b + R[6] * c + h, Y = R[1] * a + R[4] * b + R[7] * c + h, Z = R[2] * a + R[5] * b + R[8] * c + h, i = Math.floor(X), j = Math.floor(Y), l = Math.floor(Z);
      if (i < 0 || j < 0 || l < 0 || i > n - 2 || j > n - 2 || l > n - 2) continue;
      const p = X - i, q = Y - j, r = Z - l, o = (l * n + j) * n + i;
      out[k] = (1 - r) * ((1 - q) * ((1 - p) * map[o] + p * map[o + 1]) + q * ((1 - p) * map[o + n] + p * map[o + n + 1])) + r * ((1 - q) * ((1 - p) * map[o + m] + p * map[o + m + 1]) + q * ((1 - p) * map[o + m + n] + p * map[o + m + n + 1]));
    }
    return out;
  }

  // the resolution in Å of a correlation whose first ring below the threshold is k: the last ring above it
  const finest = k => RN * RAPIX / Math.max(1, k - 1);
  // the correlation of two maps ring by ring (FSC)
  function shellCorrelation(a, b) {
    const n = RN, T = [a, b].map(v => { const re = Float64Array.from(v), im = new Float64Array(v.length); fft3(re, im, n); return {re, im}; }), ab = new Float64Array(n), aa = new Float64Array(n), bb = new Float64Array(n);
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) { const s = shell(x, y, z, n), p = T[0], q = T[1]; ab[s] += p.re[k] * q.re[k] + p.im[k] * q.im[k]; aa[s] += p.re[k] ** 2 + p.im[k] ** 2; bb[s] += q.re[k] ** 2 + q.im[k] ** 2; }
    return Array.from(ab.subarray(0, n / 2), (v, k) => v / (Math.sqrt(aa[k]) * Math.sqrt(bb[k]) || 1));
  }
  // a map with every ring weighted
  function weighted(map, w) {
    const n = RN, re = Float64Array.from(map), im = new Float64Array(map.length); fft3(re, im, n);
    for (let z = 0, k = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, k++) { const f = w[shell(x, y, z, n)] || 0; re[k] *= f; im[k] *= f; }
    fft3(re, im, n, true);
    return re;
  }
  // a refinement with two half sets: every image against its own half's map, the resolution of the next round (at most
  // 3 rings finer than before) and the weights of the references from the FSC between the halves
  class Refinement {
    constructor(images, start) {
      const part = h => { const l = images.filter((_, i) => i % 2 === h); l.wiener = images.wiener; l.nv = images.nv; return l; };
      Object.assign(this, {images, lim: 4, round: 0, fsc: null, history: [], map: start, half: [0, 1].map(h => new Solver3D(part(h), start))});
    }
    prepare() { this.half.forEach(S => S.prepare(Math.min(14, this.lim))); }
    match(i) { return this.half[i % 2].match(i >> 1); }
    pose(i) { return this.half[i % 2].poses[i >> 1]; }
    finish() {
      this.half.forEach(S => S.finish(S.images.map((_, i) => i), 24));
      const [a, b] = this.half, f = shellCorrelation(a.map, b.map), end = f.findIndex((v, i) => i > 1 && v < 0.143), seen = end < 0 ? f.length : end, k = Math.min(this.lim + 3, seen), w = f.map((v, i) => i < 2 ? 1 : i >= k ? 0 : Math.sqrt(Math.max(0, 2 * v / (1 + v))));
      this.fsc = f; this.k = seen; this.history.push(f); this.round++; this.lim = Math.max(4, k);
      this.map = weighted(a.map.map((v, i) => (v + b.map[i]) / 2), w);
      for (const S of this.half) S.map = weighted(S.map, w);
    }
  }
  // 3D classification: every image against the map of every class, at its orientation or (search) also around it
  class Classes3D {
    constructor(images, K, {search = false, seed = 3, soft = true} = {}) {
      const g = random(seed); Object.assign(this, {images, K, search, soft, round: 0, poses: images.map(s => s.A0 || s.A), label: images.map(() => Math.floor(K * g())), p: null, lim: 14});
      this.p = this.label.map(l => Array.from({length: K}, (_, k) => +(k === l))); this.make();
    }
    make() { this.maps = Array.from({length: this.K}, (_, k) => { const l = this.images.map((s, i) => ({re: s.re, im: s.im, A: this.poses[i], w: this.p[i][k]})).filter(s => s.w > 0.01); return l.length ? sphere(reconstruct(l, l.length, this.lim + 2, this.images.wiener)) : new Float64Array(RN ** 3); }); }
    step(temper = 1) { this.compare(temper); this.make(); this.round++; }
    compare(temper = 1) {                              // every picture with every map: L the log-likelihoods, p the shares
      this.L = []; const pts = halfPlane(this.lim), m = pts.length, F = this.maps.map(transformOf), u = new Float32Array(m), v = new Float32Array(m);
      this.images.forEach((s, i) => {
        const a = pts.map(([x, y]) => ((y + RN) % RN) * RN + x), score = (f, A) => { sliceAt(f, A, pts, u, v); let e = 0; for (let j = 0; j < m; j++) e += (s.re[a[j]] - u[j]) ** 2 + (s.im[a[j]] - v[j]) ** 2; return -e / s.nv; };
        const L = F.map(f => score(f, this.poses[i])), P = F.map(() => this.poses[i]);
        if (this.search) F.forEach((f, k) => { for (let h = 6; h > 1; h /= 2) { const b = P[k]; for (const d of [[h, 0, 0], [-h, 0, 0], [0, h, 0], [0, -h, 0], [0, 0, h], [0, 0, -h]]) { const A = mul(small(...d), b), l = score(f, A); if (l > L[k]) { L[k] = l; P[k] = A; } } } });
        const top = Math.max(...L), q = L.map(l => Math.exp((l - top) / temper)), t = q.reduce((x, y) => x + y, 0);
        this.L[i] = L; this.p[i] = q.map(x => x / t); this.label[i] = L.indexOf(top); this.poses[i] = P[this.label[i]];
      });
    }
  }

  // ------------------------------------------------------------------------------------------------ local regularisation
  // a layer of a small protein (the ordered core) in a belt that has only coarse detail, as detergent around a membrane
  // protein; two half maps of it with independent noise
  const LN = 256, LAPIX = 0.9;
  function beltWorld(model) {
    const n = LN, core = project(centred(atoms(model, 1)), FRONT, n, LAPIX, 1.1, X => Math.abs(X) < 9), S = spectrum(core), g = random(31);
    const body = filtered(S, n, r => Math.exp(-2 * (Math.PI * 6 * r / (n * LAPIX)) ** 2)), top = body.reduce((a, b) => Math.max(a, b), 0), inside = body.map(v => +(v > 0.12 * top));
    const wide = k => filtered(spectrum(inside), n, r => Math.exp(-2 * (Math.PI * k * r / (n * LAPIX)) ** 2)), near = wide(5), far = wide(16), tex = filtered(spectrum(Float64Array.from({length: n * n}, () => normal(g))), n, r => Math.exp(-2 * (Math.PI * 6 * r / (n * LAPIX)) ** 2)), ts = Math.sqrt(variance(tex));
    const step = (v, a, b) => { const u = Math.min(1, Math.max(0, (v - a) / (b - a))); return u * u * (3 - 2 * u); };
    const belt = far.map((v, i) => step(v, 0.1, 0.16) * (1 - step(near[i], 0.3, 0.6))), sd = Math.sqrt(core.reduce((a, v, i) => a + inside[i] * v * v, 0) / inside.reduce((a, b) => a + b, 0)), soft = filtered(S, n, r => Math.exp(-40 * (r / (n * LAPIX)) ** 2 / 4));
    const truth = soft.map((v, i) => v / sd + belt[i] * (0.75 + 0.22 * tex[i] / ts)), mask = far.map(v => step(v, 0.05, 0.1));
    return {truth, mask, core: near.map(v => +(v > 0.6)), belt: belt.map(v => +(v > 0.8)), noise: [41, 42].map(s => { const q = random(s); return Float64Array.from({length: n * n}, () => normal(q)); })};
  }
  const BANDS = (() => { const ks = [LN * LAPIX / 25]; while (ks.at(-1) < LN * LAPIX / 2.6) ks.push(ks.at(-1) * 2 ** 0.25); return ks; })();
  // band j of the partition of unity: cos^2 in log k between the neighbouring centres (celeris.localreg.band_filter)
  const bandOf = j => r => { const d = 4 * Math.log2(Math.max(r, 1e-6) / BANDS[0]) - j; return (j === 0 && d < 0) || (j === BANDS.length - 1 && d > 0) ? 1 : Math.abs(d) >= 1 ? 0 : Math.cos(Math.PI * d / 2) ** 2; };
  // celeris.localreg.local_regularise at its defaults, in two dimensions: a half map h regularised band by band and place
  // by place from its own local power; fsc: the halves' correlation in the mask, the one curve they share
  function localRegularise(h, mask, fsc, {window: win = 1, kappa = 3} = {}) {
    const n = LN, H = spectrum(h), Hm = spectrum(h.map((v, i) => v * mask[i])), F = r => Math.max(0, Math.min(1, fsc[Math.min(n / 2 - 1, Math.round(r))] || 0)), m2 = mask.reduce((a, v) => a + v * v, 0);
    const out = filtered(H, n, r => bandOf(0)(r) * Math.sqrt(2 * F(r) / (1 + F(r)))), gains = [];
    for (let j = 1; j < BANDS.length; j++) {
      const phi = bandOf(j), b = filtered(H, n, phi), e = filtered(Hm, n, r => phi(r) * Math.sqrt(1 - F(r))), N_ = e.reduce((a, v, i) => a + (mask[i] * v) ** 2, 0) / m2, sig = win * n / BANDS[j];
      const gauss = s => r => Math.exp(-2 * (Math.PI * s * r / n) ** 2), P_ = filtered(spectrum(b.map(v => v * v)), n, gauss(sig));
      const one = {re: new Float64Array(n * n).fill(1), im: new Float64Array(n * n)}, rho = filtered(one, n, r => phi(r) ** 2), gg = filtered(one, n, gauss(sig * Math.SQRT2)), K = 1 / gg.reduce((a, v, i) => a + v * (rho[i] / rho[0]) ** 2, 0);
      const gain = P_.map(p => { const s = Math.max(0, p / N_ - 1 - kappa * Math.sqrt(2 / K)); return 2 * s / (1 + 2 * s); });
      for (let i = 0; i < out.length; i++) out[i] += gain[i] * b[i];
      gains.push(gain);
    }
    return {map: out.map((v, i) => v * mask[i]), gains};
  }
  // the half maps at a noise level, their FSC in the mask, and half map 1 filtered in both ways
  function beltMaps(world, sd) {
    const n = LN, H = world.noise.map(w => world.truth.map((v, i) => v + sd * w[i])), M = H.map(h => spectrum(h.map((v, i) => v * world.mask[i]))), fsc = ringCorrelation(M[0], M[1], n), k = firstBelow(fsc) ?? n / 2 - 1, f = fsc.map((v, i) => i < k ? Math.max(0, v) : 0);
    const uniform = filtered(spectrum(H[0]), n, r => { const v = f[Math.round(r)] || 0; return Math.sqrt(2 * v / (1 + v)); }).map((v, i) => v * world.mask[i]), L = localRegularise(H[0], world.mask, f);
    const fine = filtered(spectrum(L.map), n, r => +(r <= k));
    return {half: H[0], fsc: f, k, uniform, local: fine, gains: L.gains};
  }
  // the error of a map in a region, detail finer than 8 Å only
  function fineError(world, map, region) {
    const d = filtered(spectrum(map.map((v, i) => v - world.truth[i] * world.mask[i])), LN, r => +(r > LN * LAPIX / 8)); let a = 0, b = 0;
    for (let i = 0; i < d.length; i++) if (region[i]) { a += d[i] ** 2; b++; }
    return a / b;
  }

  // ------------------------------------------------------------------------------------------------ a model in a map
  const MN = 128, MA = 0.4, BOND = 3.8;                       // the map: pixels, Å per pixel; the beads' distance in the chain
  const CHAIN = (() => { const turn = [0, 62, 58, 55, -20, -62, -58, -50, 18, 60, 62, 52, -15, -58, -60, -48], p = [[-17.2, -8.5]]; let a = -68; for (const t of turn) { a += t; const q = p.at(-1); p.push([q[0] + BOND * Math.cos(a * Math.PI / 180), q[1] + BOND * Math.sin(a * Math.PI / 180)]); } const c = [0, 1].map(k => p.reduce((s, q) => s + q[k], 0) / p.length); return p.map(q => [q[0] - c[0], q[1] - c[1]]); })();
  // the density of the true chain with noise, blurred as for resolution d (Å) with sigma 0.225 d, in standard deviations at
  // the beads (celeris.modelrefine's levels)
  function chainMap(noise, d, seed = 12) {
    const n = MN, g = random(seed), v = new Float64Array(n * n), w = Float64Array.from({length: n * n}, () => normal(g));
    for (const [x, y] of CHAIN) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) v[j * n + i] += Math.exp(-(((i - n / 2) * MA - x) ** 2 + ((j - n / 2) * MA - y) ** 2) / (2 * 0.8 ** 2));
    const grain = filtered(spectrum(w), n, r => Math.exp(-2 * (Math.PI * 0.7 * r / (n * MA)) ** 2)), s = Math.sqrt(variance(grain)), m = v.map((q, i) => q + noise * grain[i] / s), b = filtered(spectrum(m), n, r => Math.exp(-2 * (Math.PI * 0.225 * d * r / (n * MA)) ** 2));
    const med = Float64Array.from(b).sort()[b.length >> 1], top = CHAIN.reduce((a, p) => a + valueAt(b, p)[0], 0) / CHAIN.length;
    return b.map(q => 3 * (q - med) / (top - med));
  }
  // a map's value and slope at a point (Å), bilinear
  function valueAt(v, [x, y]) {
    const n = MN, a = Math.min(n - 2, Math.max(0, x / MA + n / 2)), b = Math.min(n - 2, Math.max(0, y / MA + n / 2)), i = Math.floor(a), j = Math.floor(b), p = a - i, q = b - j, k = j * n + i, [c, d, e, f] = [v[k], v[k + 1], v[k + n], v[k + n + 1]];
    return [(1 - q) * ((1 - p) * c + p * d) + q * ((1 - p) * e + p * f), ((1 - q) * (d - c) + q * (f - e)) / MA, ((1 - p) * (e - c) + p * (f - d)) / MA];
  }
  // the forces on the beads: the chemistry (bonds, next neighbours 5.2 - 7.2 Å apart, nothing closer than 4.6 Å) and the map
  function chainForces(X, map, w) {
    const G = X.map(() => [0, 0]), pull = X.map(p => { const [, a, b] = valueAt(map, p); return [w * a, w * b]; });
    const pair = (i, j, lo, hi, s) => { const dx = X[j][0] - X[i][0], dy = X[j][1] - X[i][1], d = Math.hypot(dx, dy) || 1e-6, e = d < lo ? d - lo : d > hi ? d - hi : 0; if (!e) return; const f = 2 * e / s / s / d; G[i][0] += f * dx; G[i][1] += f * dy; G[j][0] -= f * dx; G[j][1] -= f * dy; };
    for (let i = 0; i < X.length; i++) for (let j = i + 1; j < X.length; j++) j === i + 1 ? pair(i, j, BOND, BOND, 0.1) : j === i + 2 ? pair(i, j, 5.2, 7.2, 0.2) : pair(i, j, 4.6, 99, 0.2);
    return {chemistry: G, pull};
  }
  // `steps` small moves downhill; held: a bead that does not move (the one being dragged)
  function relax(X, map, w, steps, held = -1) {
    for (let k = 0; k < steps; k++) { const {chemistry: G, pull} = chainForces(X, map, w); X.forEach((p, i) => { if (i === held) return; const fx = G[i][0] + pull[i][0], fy = G[i][1] + pull[i][1], c = Math.min(1, 0.1 / (0.0016 * Math.hypot(fx, fy) || 1)); p[0] += 0.0016 * c * fx; p[1] += 0.0016 * c * fy; }); }
    return X;
  }
  const offBy = X => Math.sqrt(X.reduce((s, p, i) => s + (p[0] - CHAIN[i][0]) ** 2 + (p[1] - CHAIN[i][1]) ** 2, 0) / X.length);
  const bondsOff = X => Math.sqrt(X.slice(1).reduce((s, p, i) => s + (Math.hypot(p[0] - X[i][0], p[1] - X[i][1]) - BOND) ** 2, 0) / (X.length - 1));
  // a start with the right course and errors of a few Å
  const bentChain = (amp, seed = 1) => { const g = random(seed), a = 6.28 * g(), b = 6.28 * g(); return CHAIN.map(([x, y], i) => [x + amp * Math.sin(0.55 * i + a), y + amp * Math.cos(0.42 * i + b)]); };

  // ------------------------------------------------------------------------------------------------ slices and the common line
  // a value of a centred transform at (x, y) rings, bilinear
  const waveAt = (s, x, y) => { const n = RN, a = x + n, b = y + n, i = Math.floor(a), j = Math.floor(b), p = a - i, q = b - j, f = v => (1 - q) * ((1 - p) * v[(j % n) * n + i % n] + p * v[(j % n) * n + (i + 1) % n]) + q * ((1 - p) * v[((j + 1) % n) * n + i % n] + p * v[((j + 1) % n) * n + (i + 1) % n]); return [f(s.re), f(s.im)]; };
  // the direction in which the slices at A and B cross, in the plane of each
  function commonLine(A, B) {
    const c = [A[7] * B[8] - A[8] * B[7], A[8] * B[6] - A[6] * B[8], A[6] * B[7] - A[7] * B[6]], l = Math.hypot(...c) || 1, d = c.map(v => v / l), on = M => [M[0] * d[0] + M[1] * d[1] + M[2] * d[2], M[3] * d[0] + M[4] * d[1] + M[5] * d[2]];
    return {d, a: on(A), b: on(B), ok: l > 0.02};
  }
  const alongLine = (s, [x, y], R = 22) => Array.from({length: 4 * R + 1}, (_, i) => waveAt(s, (i / 2 - R) * x, (i / 2 - R) * y));
  // how well two lines of evened waves agree, leaving out the broadest
  function lineAgreement(p, q) { let ab = 0, aa = 0, bb = 0; p.forEach((u, i) => { if (Math.abs(i - (p.length - 1) / 2) < 6) return; const v = q[i]; ab += u[0] * v[0] + u[1] * v[1]; aa += u[0] ** 2 + u[1] ** 2; bb += v[0] ** 2 + v[1] ** 2; }); return ab / Math.sqrt(aa) / Math.sqrt(bb); }
  // the usual strength of a transform's waves ring by ring, smoothed, and the transform divided by it: fine waves are far weaker than broad ones
  const ringStrength = s => { const n = RN, a = new Float64Array(n), c = new Float64Array(n); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const k = shell(x, y, 0, n), i = y * n + x; a[k] += s.re[i] ** 2 + s.im[i] ** 2; c[k]++; } return a.map((v, k) => Math.sqrt(v / Math.max(1, c[k]))); };
  const evened = (s, w) => { const n = RN, f = v => v.map((q, i) => q / (w[shell(i % n, Math.floor(i / n), 0, n)] || 1)); return {re: f(s.re), im: f(s.im)}; };
  function slicesDemo(stage) {
    const P = 528, xyz = centred(atoms(CELERIS_WIKI_MODEL, 1)), g0 = random(5), st = {rot: 60, tilt: 55, off: 0, noise: false, view: {rot: 35, tilt: 62}}, extra = [], say = sentence(), plot = el('canvas', {className: 'dplot', role: 'img'});
    plot.setAttribute('aria-label', 'The waves of both pictures along the marked line');
    const a = panel('Picture 1, as waves', P, 'The transform of picture 1'), b = panel('The slices in the ball (drag it)', P, 'The slices in three dimensions'), c = panel('Picture 2, as waves', P, 'The transform of picture 2');
    const wave = (A, seed) => {
      const n = RN, im = project(xyz, A, n, RAPIX, 4), g = random(seed), sd = st.noise ? 3 * Math.sqrt(variance(im)) : 0, re = Float64Array.from(im, v => v + (sd ? sd * normal(g) : 0)), q = new Float64Array(n * n); fft2(re, q, n);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if ((x + y) & 1) { re[y * n + x] *= -1; q[y * n + x] *= -1; }
      return {A, re, im: q, ...waveLook({re, im: q}), move: 0};
    };
    let one, two;
    const flat = (p, s, i, line) => { const h = sliceFlat(p.cv, s.pic, tint(i)); h.strokeStyle = YELLOW; h.lineWidth = 6; h.beginPath(); h.moveTo(P / 2 - line[0] * P / 2.1, P / 2 - line[1] * P / 2.1); h.lineTo(P / 2 + line[0] * P / 2.1, P / 2 + line[1] * P / 2.1); h.stroke(); };
    function ball(L) {
      const V = viewer(st.view), {h, z} = sliceBall(b.cv, V, [one, two, ...extra].map((s, i) => Object.assign(s, {col: tint(Math.min(i, 2))}))); if (!L.ok) return;
      const p = [0, 3].map(r => V[r] * L.d[0] + V[r + 1] * L.d[1] + V[r + 2] * L.d[2]); h.strokeStyle = YELLOW; h.lineWidth = 5; h.beginPath(); h.moveTo(P / 2 - p[0] * z, P / 2 - p[1] * z); h.lineTo(P / 2 + p[0] * z, P / 2 + p[1] * z); h.stroke();
    }
    let data = null;
    const curve = () => { if (!data) return; const [p, q] = data, m = Math.max(...p.map(v => Math.abs(v[0])), ...q.map(v => Math.abs(v[0]))) || 1; lines(plot, {x: [-22, 22], y: [-1.1, 1.1], xt: [-20, -10, 10, 20].map(k => [k, Math.round(RN * RAPIX / Math.abs(k)) + ' Å']), yt: [[0, '0']], xl: 'along the yellow line: fine  ←  coarse  →  fine', series: [{p: p.map((v, i) => [i / 2 - 22, v[0] / m]), c: hue(0)}, {p: q.map((v, i) => [i / 2 - 22, v[0] / m]), c: hue(1), dash: [6, 4]}]}); };
    const draw = perFrame(() => {
      const L = commonLine(one.A, two.A), t = st.off * Math.PI / 180, turn = ([x, y]) => [x * Math.cos(t) - y * Math.sin(t), x * Math.sin(t) + y * Math.cos(t)], la = turn(L.a), lb = turn(L.b);
      flat(a, one, 0, la); flat(c, two, 1, lb); ball(L); const usual = one.strong.map((v, k) => (v + two.strong[k]) / 2); data = [alongLine(evened(one, usual), la), alongLine(evened(two, usual), lb)]; curve();
      const cc = Math.max(0, Math.round(100 * lineAgreement(...data))), n_ = extra.length + 2;
      say.textContent = `Along the yellow line the two pictures agree to ${cc} %. ` + (st.off ? 'These lines do not lie on top of each other in the ball, so there is no reason for them to agree.' : st.noise ? 'It is still the same line, but in two noisy pictures it can hardly be recognised.' : 'It is the line where their slices cross, and both have measured it.') + (n_ > 2 ? ` ${n_} slices, and every two of them share a line.` : '');
    });
    const make = () => { one = wave(euler(0, 90, 90), 1); two = wave(euler(st.rot, st.tilt, 90), 2); extra.forEach((s, i) => { extra[i] = wave(s.A, 10 + i); }); draw(); };
    const noise = el('input', {type: 'checkbox'}); noise.addEventListener('change', () => { st.noise = noise.checked; make(); });
    const add = button('Insert another picture', () => { if (extra.length >= 40) return; const s = wave(orientation('all', g0), 10 + extra.length), t0 = performance.now(); s.move = 1.6; extra.push(s); const go = () => { const u = Math.min(1, (performance.now() - t0) / 700); s.move = 1.6 * (1 - u) ** 2; draw(); if (u < 1) requestAnimationFrame(go); }; go(); });
    stage.replaceChildren(
      el('div', {className: 'dctl two'}, slider('Turn picture 2', 5, 175, 1, st.rot, v => v + '°', v => { st.rot = v; make(); }), slider('Tip picture 2', 5, 175, 1, st.tilt, v => v + '°', v => { st.tilt = v; make(); }),
        slider('Compare another line instead', -90, 90, 1, 0, v => v ? v + '° off' : 'the crossing', v => { st.off = v; draw(); }), el('label', {className: 'dchk'}, noise, el('span', {textContent: 'Noise'})), add, button('Only two', () => { extra.length = 0; draw(); })),
      el('div', {className: 'drow'}, a.box, b.box, c.box), key(['up', 'picture 1'], ['two', 'picture 2']), plot, say);
    turnable([b.cv], st.view, draw); new ResizeObserver(curve).observe(plot); onTheme(draw); make();
  }

  // ------------------------------------------------------------------------------------------------ directions and slices, drawn
  // a transform as a picture: bright where its waves are strong, fine waves lifted
  function waveLook({re, im}) {
    const n = RN, strong = ringStrength({re, im}), pic = new Float32Array(n * n); let top = 0; for (let i = 1; i < n * n; i++) top = Math.max(top, Math.hypot(re[i], im[i]));
    for (let i = 0; i < n * n; i++) { const v = Math.hypot(re[i], im[i]); pic[i] = Math.min(1, 0.55 * Math.max(0, Math.min(1, 1 + Math.log(1e-9 + v / top) / 5.5)) + 0.3 * Math.min(1.6, v / (strong[shell(i % n, Math.floor(i / n), 0, n)] || 1))); }
    return {pic, strong};
  }
  const lookAt = (v, x, y) => { const n = RN, a = x + n, b = y + n, i = Math.floor(a), j = Math.floor(b), p = a - i, q = b - j; return (1 - q) * ((1 - p) * v[(j % n) * n + i % n] + p * v[(j % n) * n + (i + 1) % n]) + q * ((1 - p) * v[((j + 1) % n) * n + i % n] + p * v[((j + 1) % n) * n + (i + 1) % n]); };
  const BALL = 26, tint = i => [light() ? [42, 120, 214] : [72, 150, 240], [235, 104, 52], [130, 165, 160]][i];
  function sliceFlat(cv, pic, col) {                              // one slice from the front
    const R = BALL, G = 132, P = cv.width, t = el('canvas', {width: G, height: G}), q = t.getContext('2d'), d = q.createImageData(G, G);
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) { const u = (x + 0.5 - G / 2) / G * 2.1 * R, v = (y + 0.5 - G / 2) / G * 2.1 * R, o = 4 * (y * G + x); if (Math.hypot(u, v) > R) continue; const w = 0.2 + 1.1 * lookAt(pic, u, v); for (let k = 0; k < 3; k++) d.data[o + k] = col[k] * w; d.data[o + 3] = 255; }
    q.putImageData(d, 0, 0); const h = cv.getContext('2d'); h.clearRect(0, 0, P, P); h.drawImage(t, 0, 0, P, P);
    return h;
  }
  // slices [{A, pic, col, move}] in the ball of waves seen at V; move: still that far (in radii) outside along its direction
  function sliceBall(cv, V, all) {
    const R = BALL, G = 240, P = cv.width, t = el('canvas', {width: G, height: G}), q = t.getContext('2d'), d = q.createImageData(G, G), E = all.map(s => { const z = [s.A[6], s.A[7], s.A[8]]; return [0, 3, 6].map(r => V[r] * z[0] + V[r + 1] * z[1] + V[r + 2] * z[2]); }), F = 2.15 * R;
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const u = (x + 0.5 - G / 2) / G * F, v = (y + 0.5 - G / 2) / G * F; let near = Infinity, hit = -1, hx = 0, hy = 0;
      for (let i = 0; i < all.length; i++) {
        const e = E[i]; if (Math.abs(e[2]) < 1e-3) continue;
        const w = ((all[i].move || 0) * R - u * e[0] - v * e[1]) / e[2]; if (w >= near) continue;
        const X = V[0] * u + V[3] * v + V[6] * w, Y = V[1] * u + V[4] * v + V[7] * w, Z = V[2] * u + V[5] * v + V[8] * w, A = all[i].A, p = A[0] * X + A[1] * Y + A[2] * Z, r = A[3] * X + A[4] * Y + A[5] * Z;
        if (p * p + r * r < R * R) { near = w; hit = i; hx = p; hy = r; }
      }
      if (hit < 0) continue;
      const col = all[hit].col, w = (0.2 + 1.1 * lookAt(all[hit].pic, hx, hy)) * (0.85 + 0.15 * Math.abs(E[hit][2])), o = 4 * (y * G + x); for (let k = 0; k < 3; k++) d.data[o + k] = col[k] * w; d.data[o + 3] = 255;
    }
    q.putImageData(d, 0, 0); const h = cv.getContext('2d'), z = P / F; h.clearRect(0, 0, P, P); h.imageSmoothingQuality = 'high'; h.drawImage(t, 0, 0, P, P);
    h.strokeStyle = ink('--line'); h.lineWidth = 2; h.beginPath(); h.arc(P / 2, P / 2, R * z, 0, 7); h.stroke();
    return {h, z: R * z};
  }
  const YELLOW = '#f2b33d', viewer = v => euler(v.rot, v.tilt, 90);
  // turn a view so that the direction of A lies near the front, a little off the middle (its slice is then seen at an angle)
  const face = (v, A) => { v.tilt = Math.acos(-A[8]) * 180 / Math.PI; v.tilt += v.tilt > 90 ? -38 : 38; v.rot = Math.atan2(-A[7], -A[6]) * 180 / Math.PI + 18; };
  // the direction of A as a pin on the ball
  const pin = ({h, z}, V, A) => { const P = h.canvas.width, q = [0, 3, 6].map(r => V[r] * A[6] + V[r + 1] * A[7] + V[r + 2] * A[8]); if (q[2] > 0) return; h.strokeStyle = h.fillStyle = YELLOW; h.lineWidth = 5; h.beginPath(); h.moveTo(P / 2, P / 2); h.lineTo(P / 2 + z * q[0], P / 2 + z * q[1]); h.stroke(); h.beginPath(); h.arc(P / 2 + z * q[0], P / 2 + z * q[1], 10, 0, 7); h.fill(); };
  // the globe of viewing directions seen at V: every place in the colour of the nearest of `dirs`; value(e): 0 .. 1, null = not
  // tried yet, -1 = never tried. Returns a function that rings a direction
  function scoreGlobe(cv, V, dirs, value) {
    const G = 150, P = cv.width, t = el('canvas', {width: G, height: G}), q = t.getContext('2d'), d = q.createImageData(G, G), F = 2.12, lo = light() ? [222, 230, 238] : [30, 44, 56], hi = light() ? [16, 84, 180] : [120, 190, 255], none = light() ? [246, 247, 248] : [17, 22, 26], vals = dirs.map((_, e) => value(e));
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const u = (x + 0.5 - G / 2) / G * F, v = (y + 0.5 - G / 2) / G * F, r = u * u + v * v; if (r > 1) continue;
      const w = -Math.sqrt(1 - r), X = V[0] * u + V[3] * v + V[6] * w, Y = V[1] * u + V[4] * v + V[7] * w, Z = V[2] * u + V[5] * v + V[8] * w; let top = -2, at = 0;
      for (let e = 0; e < dirs.length; e++) { const c = dirs[e][0] * X + dirs[e][1] * Y + dirs[e][2] * Z; if (c > top) { top = c; at = e; } }
      const s = vals[at], o = 4 * (y * G + x), shade = 0.86 - 0.14 * w; let c = s === null ? none : s < 0 ? none : lo.map((a, k) => a + (hi[k] - a) * s);
      if (s === -1 && (x + y) % 8 < 2) c = light() ? [205, 208, 212] : [48, 54, 60];
      for (let k = 0; k < 3; k++) d.data[o + k] = c[k] * (light() ? 1 : shade); d.data[o + 3] = 255;
    }
    q.putImageData(d, 0, 0); const h = cv.getContext('2d'), R = P / F; h.clearRect(0, 0, P, P); h.imageSmoothingQuality = 'high'; h.drawImage(t, 0, 0, P, P);
    h.strokeStyle = ink('--ink3'); h.lineWidth = 2; h.beginPath(); h.arc(P / 2, P / 2, R, 0, 7); h.stroke();
    return (A, {r = 16, col = YELLOW, w = 5} = {}) => { const z = V[6] * A[6] + V[7] * A[7] + V[8] * A[8]; if (z > 0.1) return; h.strokeStyle = col; h.lineWidth = w; h.beginPath(); h.arc(P / 2 + R * (V[0] * A[6] + V[1] * A[7] + V[2] * A[8]), P / 2 + R * (V[3] * A[6] + V[4] * A[7] + V[5] * A[8]), r, 0, 7); h.stroke(); };
  }
  // the direction of `dirs` under a point of the globe (client coordinates), or -1
  function directionAt(cv, e, V, dirs) {
    const b = cv.getBoundingClientRect(), u = ((e.clientX - b.left) / b.width - 0.5) * 2.12, v = ((e.clientY - b.top) / b.height - 0.5) * 2.12, r = u * u + v * v; if (r > 1) return -1;
    const w = -Math.sqrt(1 - r), p = [0, 1, 2].map(k => V[k] * u + V[3 + k] * v + V[6 + k] * w); let top = -2, at = -1; dirs.forEach((d, i) => { const c = d[0] * p[0] + d[1] * p[1] + d[2] * p[2]; if (c > top) { top = c; at = i; } });
    return at;
  }
  // a click without a drag
  const tapped = (cv, fn) => { let from = null; cv.addEventListener('pointerdown', e => { from = [e.clientX, e.clientY]; }); cv.addEventListener('pointerup', e => { if (from && Math.hypot(e.clientX - from[0], e.clientY - from[1]) < 5) fn(e); from = null; }); };
  // a picture's scores by viewing direction: the best in-plane angle of each, its place in the grid, how likely (tempered: the
  // grid is coarse and the map imperfect), and how well it agrees with the picture
  function byDirection(S, i, c = S.scan(i)) {
    const np = Math.round(360 / S.step), nd = c.length / np, at = Array.from({length: nd}, (_, e) => { let b = e * np; for (let g = b; g < (e + 1) * np; g++) if (c[g] > c[b]) b = g; return b; }), [a, b] = S.data(i), size = Math.sqrt(a.reduce((s, v, j) => s + v * v + b[j] * b[j], 0)), hi = Math.max(...at.map(g => c[g]));
    return {at, dirs: at.map(g => S.views.grid[g].slice(6)), agree: at.map(g => c[g] / size), fit: at.map(g => Math.exp((Math.max(0, c[g]) ** 2 - hi ** 2) / (8 * S.images[i].nv)))};
  }
  // the view at A of a map whose transform is F, with detail up to lim rings; a picture with no more than that
  const bandPoints = (lim, from = 0) => { const o = [], R = Math.floor(lim); for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) if (x * x + y * y <= lim * lim && x * x + y * y >= from) o.push([x, y]); return o; };
  function viewFrom(F, A, lim, from = 0) {
    const n = RN, pts = bandPoints(lim, from), a = new Float64Array(pts.length), b = new Float64Array(pts.length), s = {re: new Float64Array(n * n), im: new Float64Array(n * n)}; sliceAt(F, A, pts, a, b);
    pts.forEach(([x, y], j) => { const k = ((y + n) % n) * n + (x + n) % n; s.re[k] = a[j]; s.im[k] = b[j]; });
    return pictureOf(s);
  }
  function bandPicture(p, lim, from = 1) { const n = RN, s = {re: new Float64Array(n * n), im: new Float64Array(n * n)}; for (const [x, y] of bandPoints(lim, from)) { const k = ((y + n) % n) * n + (x + n) % n; s.re[k] = p.re[k]; s.im[k] = p.im[k]; } return pictureOf(s); }
  const steps = (...t) => t.map(x => el('div', {className: 'dstep', textContent: x}));
  const many = (n, thing) => `${n} ${thing}${n === 1 ? '' : 's'}`;
  const strongest = v => v.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-12);

  // ------------------------------------------------------------------------------------------------ refinement, live
  // work in small portions so that the page stays alive: `job` is a generator, each yield gives the browser a turn (and waits the
  // milliseconds it yields)
  function runner(button_, labels) {
    let token = 0, busy = false;
    const set = b => { busy = b; button_.textContent = labels[+b]; };
    return {stop() { token++; set(false); }, get busy() { return busy; }, start(job) { const me = ++token; set(true); const go = () => { if (me !== token) return; const q = job.next(); if (q.done) { if (me === token) set(false); return; } setTimeout(go, q.value || 0); }; go(); }};
  }
  const pictureOf = s => { const n = RN, re = Float64Array.from(s.re), im = Float64Array.from(s.im); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if ((x + y) & 1) { re[y * n + x] *= -1; im[y * n + x] *= -1; } fft2(re, im, n, true); return re; };
  const VOXELS = 9000;
  function refineDemo(stage) {
    const P = 528, xyz = atoms(CELERIS_WIKI_MODEL), truth = density(xyz), start = coarse(truth, 2.5), st = {N: 600, noise: 2, i: 2, as: 'raw', map: {rot: 0, tilt: 90}, globe: {rot: 35, tilt: 62}}, MAXR = 12, SHOW = 60;
    const a = panel('', P, 'One noisy picture'), b = panel('', P, 'The map seen from the direction that is tried'), c = panel('How well each direction fits', P, 'A globe of directions, coloured by how well the map fits the picture from there; click it to try a direction'), d = panel('The picture as waves', P, 'The transform of the picture'), e = panel('', P, 'The slices in the ball of waves'), f = panel('', P, 'The map'), say = sentence(), [one, two] = steps('Find the direction of one picture', 'Put it into the new map');
    let R = null, sl = null, level = 0, B = null, pose = null, seen = Infinity, probe = -1, inside = [], cache = new Map();
    const solver = () => R.half[st.i % 2], look = i => { if (!cache.has(i)) cache.set(i, waveLook(sl[i]).pic); return cache.get(i); }, rings = () => Math.min(14, R.lim);
    const picture = () => { const p = st.as === 'raw' ? pictureOf(sl[st.i]) : bandPicture(sl[st.i], rings()); grey(a.cv, p, RN, RN, 2.8 * Math.sqrt(variance(p))); a.t.textContent = `Picture ${st.i + 1} of ${st.N}`; };
    const tried = () => { const S = solver(), A = probe < 0 ? pose : S.views.grid[B.at[probe]], v = viewFrom(S.views.F, A, rings()); grey(b.cv, v, RN, RN, strongest(v)); b.t.textContent = probe < 0 ? 'The map from the best direction' : `The map from here: ${Math.max(0, Math.round(100 * B.agree[probe]))} % alike`; };
    const directions = () => { const ring = scoreGlobe(c.cv, viewer(st.globe), B.dirs, k => k <= seen ? B.fit[k] : null); if (probe >= 0) ring([0, 0, 0, 0, 0, 0, ...B.dirs[probe]], {col: hue(1)}); if (seen === Infinity) ring(pose); };
    const ball = () => { const V = viewer(st.globe), G = sliceBall(e.cv, V, inside.slice(-SHOW)), last = inside[inside.length - 1]; if (last && !inside.count) pin(G, V, last.A); e.t.textContent = inside.length ? `Slices inserted: ${inside.count || inside.length}` : 'The ball of waves, still empty'; };
    const solid = perFrame(() => { surface(f.cv, R.map, level, euler(st.map.rot, st.map.tilt, 90)); f.t.textContent = R.round ? `The map after round ${R.round}` : 'The map you start from'; });
    const meet = () => { const S = solver(), k = st.i >> 1, keep = S.poses[k]; B = byDirection(S, k); S.match(k); pose = S.poses[k]; face(st.globe, pose); S.poses[k] = keep; seen = Infinity; probe = -1; picture(); tried(); directions(); sliceFlat(d.cv, look(st.i), tint(0)); };
    const fits = () => B.fit.filter(v => v > 0.5).length;
    const result = () => fits() === 1 ? 'One direction fits this picture clearly best (the ring).' : `${fits()} of the ${B.dirs.length} directions score close to the best for this picture. The ring marks the best one.`;
    const detail = () => Math.round(RN * RAPIX / rings());
    function* watch() {                                         // one picture: try every direction, then insert it
      st.i = (st.i + 7) % st.N; meet(); if (inside.count) inside = []; ball();
      say.textContent = `The map is turned to all ${B.dirs.length} directions, in 24 steps each. Every time it is compared with the picture. Only detail coarser than ${detail()} Å counts in this round.`;
      for (seen = 0; seen < B.dirs.length; seen += 2) { probe = Math.min(seen, B.dirs.length - 1); tried(); directions(); yield 22; }
      seen = Infinity; probe = -1; tried(); directions(); say.textContent = result(); yield 900;
      const s = {A: pose, pic: look(st.i), col: tint(0), move: 1.6}; inside.forEach(q => { q.col = tint(2); }); inside.push(s); say.textContent = result() + ' The picture, taken apart into waves, is one slice through the centre of the ball. The direction says how the slice must lie.';
      for (let k = 0; k <= 24; k++) { s.move = 1.6 * (1 - k / 24) ** 2; ball(); yield 25; }
    }
    function* round() {                                         // all pictures, then a new map
      R.prepare(); inside = []; inside.count = 0;
      for (let i = 0; i < st.N; i++) {
        R.match(i); inside.count++; if (i % Math.max(1, Math.floor(st.N / SHOW)) === 0) inside.push({A: R.pose(i), pic: look(i), col: tint(2)});
        if (i % 20 === 19) { ball(); say.textContent = `Round ${R.round + 1}: picture ${i + 1} of ${st.N} has found its direction and is inserted as a slice.`; yield; }
      }
      R.finish(); R.prepare(); level = levelFor(R.map, VOXELS); solid(); meet(); ball();
      const q = placed(sl.map((_, i) => R.pose(i)), sl, 15, false);
      say.textContent = `Round ${R.round}: the filled ball was turned back into a map. The two halves agree down to ${Math.round(finest(R.k))} Å, and ${Math.round(100 * q.share)} % of the pictures are within 15° of their true direction. With this map, ${fits() === 1 ? `one direction fits picture ${st.i + 1} clearly best` : `${fits()} of ${B.dirs.length} directions score close to the best for picture ${st.i + 1}`}.`; yield 600;
    }
    function* rounds(n_) { for (let k = 0; k < n_ && R.round < MAXR; k++) yield* round(); }
    const go = button('Watch one picture', () => { if (run.busy) return halt(); run.start(watch()); }), run = runner(go, ['Watch one picture', 'Stop']);
    const halt = () => { const part = inside.count; run.stop(); R.prepare(); if (part) inside = []; else if (inside.length) inside[inside.length - 1].move = 0; meet(); ball(); say.textContent = (part ? 'Stopped. The round was not finished, so the map is still the one from before. ' : 'Stopped. ') + result(); };
    const fresh = () => { run.stop(); sl = slices(xyz, 'all', st.N, st.noise); cache.clear(); R = new Refinement(sl, start); R.prepare(); st.i = 2; level = levelFor(R.map, VOXELS); meet(); inside = [{A: pose, pic: look(st.i), col: tint(0)}]; ball(); solid(); say.textContent = `The map is still a blurred blob. ${result()}`; };
    stage.replaceChildren(
      el('div', {className: 'dctl'}, go, button('All pictures: one round', () => { if (!run.busy) run.start(round()); }), button('Six rounds', () => { if (!run.busy) run.start(rounds(6)); }), button('Start again', fresh),
        choice('Show the picture', [['raw', 'As recorded'], ['band', 'As compared']], 'raw', v => { st.as = v; picture(); }), choice('Pictures', [['60', '60'], ['600', '600']], '600', v => { st.N = +v; fresh(); }), choice('Noise', [['1', 'Little'], ['2', 'Medium'], ['4', 'Strong']], '2', v => { st.noise = +v; fresh(); })),
      one, el('div', {className: 'drow'}, a.box, b.box, c.box), two, el('div', {className: 'drow'}, d.box, e.box, f.box), say);
    turnable([c.cv, e.cv], st.globe, perFrame(() => { directions(); ball(); })); turnable([f.cv], st.map, solid);
    const tryHere = k => { probe = k; tried(); directions(); say.textContent = `From this direction the map and the picture are ${Math.max(0, Math.round(100 * B.agree[k]))} % alike; from the best one, ${Math.round(100 * Math.max(...B.agree))} %. The picture is mostly noise, so even the right direction gives a low number.`; };
    tapped(c.cv, ev => { if (run.busy) return; const k = directionAt(c.cv, ev, viewer(st.globe), B.dirs); if (k >= 0) tryHere(k); });
    c.cv.tabIndex = 0; c.cv.addEventListener('keydown', ev => {             // the arrow keys step to the next direction that way
      const to = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[ev.key]; if (!to || run.busy) return; ev.preventDefault(); const V = viewer(st.globe), on = d => [0, 3, 6].map(r => V[r] * d[0] + V[r + 1] * d[1] + V[r + 2] * d[2]), p = on(probe < 0 ? pose.slice(6) : B.dirs[probe]); let best = -1, low = 1e9;
      B.dirs.forEach((d, k) => { const q = on(d), x = q[0] - p[0], y = q[1] - p[1], f = x * to[0] + y * to[1], side = Math.abs(x * to[1] + y * to[0]); if (q[2] > 0 || f < 0.04) return; const cost = f + 2 * side; if (cost < low) { low = cost; best = k; } }); if (best >= 0) tryHere(best);
    });
    onTheme(() => { meet(); ball(); solid(); }); fresh();
  }

  // ------------------------------------------------------------------------------------------------ a map from nothing
  const NAB = 300, ABSTEP = 18, ABSEEDS = [6, 1, 2, 3, 4, 5];
  // one round: 'groups' a small random group moves the map half of the way, the groups and the detail grow; 'all' every picture
  // at once. f: the share of the run done
  const sample = (n, k, g) => { const a = Array.from({length: n}, (_, i) => i); for (let i = 0; i < k; i++) { const j = i + Math.floor(g() * (n - i)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, k); };      // k of n, none twice
  function abinitioRound(S, way, f, g) {
    const lim = way === 'groups' ? 4 + 6 * f : 4 + 8 * f, n_ = S.images.length, use = way === 'groups' ? sample(n_, Math.round(30 + 50 * f), g) : S.images.map((_, i) => i);
    S.prepare(lim); use.forEach(i => way === 'groups' ? S.share(i) : S.match(i, 1)); S.finish(use, lim + 2, way === 'groups' ? 0.5 : 1);
    if (way === 'groups' && f < 0.4) for (let k = 0; k < S.map.length; k++) if (S.map[k] < 0) S.map[k] = 0;
    S.used = use;
    return use.length;
  }
  function abinitioDemo(stage) {
    const P = 528, xyz = atoms(CELERIS_WIKI_MODEL), truth = density(xyz), tl = levelFor(truth, VOXELS), sl = slices(xyz, 'all', NAB, 3), st = {way: 'groups', from: 'blobs', s: 0, map: {rot: 20, tilt: 80}, globe: {rot: 35, tilt: 62}}, TOTAL = {groups: 60, all: 12}, cache = new Map();
    const a = panel('', P, 'One noisy picture'), b = panel('', P, 'The map seen from the best direction'), c = panel('', P, 'A globe of directions, coloured by how well they fit'), e = panel('', P, 'The slices of this picture in the ball of waves'), m = ['The map before this round', 'The map made of the slices of this round', 'The new map'].map(x => panel('', P, x)), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence(), [one, two, three] = steps('One picture of this round', 'What the round does to the map', 'Pictures placed right');
    plot.setAttribute('aria-label', 'The share of pictures placed right against the number of pictures compared');
    let S = null, g = null, work = 0, curves_ = {}, maps = [], B = null, i0 = 0, done = false;
    const look = i => { if (!cache.has(i)) cache.set(i, waveLook(sl[i]).pic); return cache.get(i); };
    const solid = perFrame(() => { const A = euler(st.map.rot, st.map.tilt, 90); maps.forEach((x, k) => surface(m[k].cv, x.v, x.l, A)); });
    const hyps = () => S.sets[i0] || [{A: S.poses[i0], w: 1}], dim = (c, w) => c.map(v => v * (0.35 + 0.65 * Math.sqrt(w)));
    const ball = () => { const H = hyps(), V = viewer(st.globe), top = Math.max(...H.map(h => h.w)); pin(sliceBall(e.cv, V, H.map((h, k) => ({A: h.A, pic: look(i0), col: dim(k ? tint(2) : tint(0), h.w / top)}))), V, H[0].A); };
    const directions = () => { const ring = scoreGlobe(c.cv, viewer(st.globe), B.dirs, k => B.fit[k]); for (const h of hyps()) ring(h.A, {r: 7 + 13 * Math.sqrt(h.w), w: 4}); };
    const curve = () => lines(plot, {x: [0, 3700], y: [0, 1], xt: [0, 1000, 2000, 3000].map(v => [v, v.toLocaleString('en')]), yt: [[0, '0 %'], [0.5, '50 %'], [1, '100 %']], xl: 'pictures compared with the map so far', series: [{p: curves_.groups || [], c: hue(0)}, {p: curves_.all || [], c: hue(1)}]});
    const solidOf = v => ({v, l: levelFor(v, VOXELS)});
    function oneRound() {
      const T = TOTAL[st.way], before = maps[2] || solidOf(S.map), r = S.round; work += abinitioRound(S, st.way, r / (T - 1), g);
      const use = S.used, group = st.way === 'groups'; i0 = use[0]; B = byDirection(S, i0); maps = [before, solidOf(S.said), solidOf(S.map)]; face(st.globe, S.poses[i0]);
      const p = pictureOf(sl[i0]), v = viewFrom(S.views.F, S.poses[i0], S.views.lim); grey(a.cv, p, RN, RN, 2.8 * Math.sqrt(variance(p))); grey(b.cv, v, RN, RN, strongest(v));
      a.t.textContent = `Picture ${i0 + 1}`; b.t.textContent = 'The map from its best side'; c.t.textContent = 'How well each direction fits'; e.t.textContent = hyps().length > 1 ? `Inserted as ${hyps().length} slices` : 'Inserted as one slice';
      m[0].t.textContent = r ? `A: the map after round ${r}` : st.from === 'blobs' ? 'A: the start, random blobs' : 'A: the start, a rough map'; m[1].t.textContent = group ? `B: the map from ${use.length} random pictures` : `B: the map from all ${use.length} pictures`; m[2].t.textContent = group ? 'New map: half A, half B' : 'New map: B alone';
      directions(); ball(); solid();
      const q = placed(S.poses, sl, 15), line = curves_[st.way] || (curves_[st.way] = [[0, 0]]); if (!group || r % 3 === 2) { line.push([work, q.share]); curve(); }
      const n_ = B.fit.filter(v_ => v_ > 0.5).length; say.textContent = `Round ${r + 1} of ${T}. ${n_} of ${B.dirs.length} directions ${n_ === 1 ? 'fits' : 'score close to the best for'} picture ${i0 + 1}${n_ === 1 ? ' well' : ''}` + (group ? (hyps().length > 1 ? `, and it is inserted at ${hyps().length} orientations, each with a part of its weight.` : ', but one orientation is clearly the best.') : '. It is inserted at the best one only.');
      if (S.round >= T) finish();
    }
    function finish() {
      done = true; S.prepare(S.views.lim); sl.forEach((_, i) => S.match(i, 1)); const q = placed(S.poses, sl, 15), line = curves_[st.way]; line[line.length - 1] = [work, q.share]; curve();
      const home = v => solidOf(inFrame(v, q.R, q.share < 0.6 ? 1 : q.hand)); maps = [{v: truth, l: tl}, home(S.said), home(S.map)]; m[0].t.textContent = 'The real protein'; m[2].t.textContent = q.share >= 0.6 && q.hand < 0 ? 'Final map, turned and mirrored' : 'Final map, turned to compare'; solid();
      say.textContent = `Finished: ${Math.round(100 * q.share)} % of all pictures are placed right. ` + (q.share < 0.6 ? 'This run got stuck on a wrong shape. ' : st.from === 'blobs' ? 'The shape was found from nothing but the pictures. ' : '') + (q.share >= 0.6 && q.hand < 0 ? 'The map came out as the mirror image, which fits the pictures just as well; it is shown mirrored back.' : '');
    }
    function* all() { while (!done) { oneRound(); yield 30; } }
    const go = button('Run', () => { if (run.busy) return run.stop(); if (done) begin(); run.start(all()); }), run = runner(go, ['Run', 'Pause']);
    const begin = () => { run.stop(); done = false; S = new Solver3D(sl, st.from === 'blobs' ? randomBlobs(ABSEEDS[st.s]) : coarse(truth, 2.5), {step: ABSTEP}); g = random(100 + ABSEEDS[st.s]); work = 0; maps = []; curves_[st.way] = null; curve(); oneRound(); };
    stage.replaceChildren(
      el('div', {className: 'dctl'}, go, button('One round', () => { if (run.busy) return; if (done) begin(); else oneRound(); }), button('Start again', begin),
        choice('Method', [['groups', 'Ab initio'], ['all', 'Refinement']], 'groups', v => { st.way = v; begin(); }), choice('Start from', [['blobs', 'Random blobs'], ['rough', 'A rough map']], 'blobs', v => { st.from = v; curves_ = {}; begin(); }), button('Other random blobs', () => { st.s = (st.s + 1) % ABSEEDS.length; curves_ = {}; begin(); })),
      one, el('div', {className: 'drow four'}, a.box, b.box, c.box, e.box), two, el('div', {className: 'drow'}, ...m.map(x => x.box)), three, key(['up', 'ab initio'], ['two', 'refinement']), plot, say);
    turnable([c.cv, e.cv], st.globe, perFrame(() => { directions(); ball(); })); turnable(m.map(x => x.cv), st.map, solid); new ResizeObserver(curve).observe(plot); onTheme(() => { directions(); ball(); solid(); curve(); }); begin();
  }

  // ------------------------------------------------------------------------------------------------ 3D classes
  // pictures of the whole protein and of one without half a chain, with directions up to 6 degrees off; truth: the state
  function mixture(model, kind, noise = 2, count = 300) {
    const x = atoms(model), per = model.length / 3, less = x.filter((_, i) => { const r = Math.floor(i / 3) - 3 * per; return !(r >= 0 && r < per / 2); }), sets = kind === 'two' ? [slices(x, 'all', count / 2, noise, 9), slices(less, 'all', count / 2, noise, 10)] : [slices(x, 'all', count, noise, 9)], g = random(5), out = sets.flat();
    out.wiener = sets[0].wiener; out.nv = sets.reduce((s, l) => s + l.nv, 0) / sets.length; out.truth = sets.flatMap((l, k) => l.map(() => k)); out.states = [density(x), density(less)];
    for (const s of out) s.A0 = mul(small(...[0, 1, 2].map(() => 12 * g() - 6)), s.A);
    return out;
  }
  const cooling = r => Math.max(1, 16 * 0.7 ** r);
  // the share of pictures two sortings put together in the same way, for the best pairing of their classes
  function sameSorting(a, b, K) { const perms = K === 2 ? [[0, 1], [1, 0]] : [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]; return Math.max(...perms.map(p => a.filter((l, i) => p[l] === b[i]).length / a.length)); }
  // how picture i is judged between two maps: the maps' views at its direction, where they differ, and every pixel's vote (their
  // sum is the log of the odds for the first map)
  function votes(C, i) {
    const n = RN, lim = C.lim, F = C.F || (C.F = C.maps.map(transformOf)), s = C.images[i], x = bandPicture(s, lim, 4), v = F.map(f => viewFrom(f, C.poses[i], lim, 4)), k = n * n / 2 / s.nv;
    return {x, v, diff: v[0].map((a, j) => a - v[1][j]), vote: v[0].map((a, j) => k * (a - v[1][j]) * (2 * x[j] - a - v[1][j]))};
  }
  // blue where v > 0, orange where v < 0, the page's ground at 0
  function twoColours(cv, v, n, scale) {
    const t = el('canvas', {width: n, height: n}), c = t.getContext('2d'), d = c.createImageData(n, n), zero = light() ? [240, 241, 242] : [30, 34, 38], pos = tint(0), neg = tint(1);
    for (let i = 0; i < n * n; i++) { const a = Math.max(-1, Math.min(1, v[i] / scale)), to = a > 0 ? pos : neg; for (let k = 0; k < 3; k++) d.data[4 * i + k] = zero[k] + Math.abs(a) * (to[k] - zero[k]); d.data[4 * i + 3] = 255; }
    c.putImageData(d, 0, 0); const g = cv.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(t, 0, 0, cv.width, cv.height);
  }
  function classes3dDemo(stage) {
    const st = {kind: 'two', seed: 4, i: 4, answers: false, map: {rot: 0, tilt: 90}}, P = 528, data = {}, ROUNDS = 14, EDGE = 80, say = sentence(), legend = key(['tru', 'the whole protein'], ['arr', 'half a chain missing']), plot = el('canvas', {className: 'dplot', role: 'img'}), [one, two, three] = steps('One picture votes', 'All pictures', 'The two maps');
    plot.setAttribute('aria-label', 'How many pictures vote how strongly for each map');
    const p = ['One noisy picture', 'Map 1 seen from the direction of the picture', 'Map 2 seen from the same direction', 'Where the two views differ', 'The votes of the pixels'].map(x => panel('', P, x)), m = [1, 2].map(k => panel('', P, `Map ${k}`));
    let C = null, before = null, level = 0;
    const get = () => data[st.kind] || (data[st.kind] = mixture(CELERIS_WIKI_MODEL, st.kind)), temper = () => cooling(C.round), odds = i => C.L[i][0] - C.L[i][1];
    const solid = perFrame(() => { const A = euler(st.map.rot, st.map.tilt, 90); C.maps.forEach((v, k) => surface(m[k].cv, v, level, A)); });
    const onePicture = () => {
      const q = votes(C, st.i), top = Math.max(strongest(q.v[0]), strongest(q.v[1])), o = odds(st.i), early = temper(), last = C.round >= ROUNDS; grey(p[0].cv, q.x, RN, RN, 2.8 * Math.sqrt(variance(q.x))); q.v.forEach((v, k) => grey(p[k + 1].cv, v, RN, RN, top)); twoColours(p[3].cv, q.diff, RN, 0.4 * top); twoColours(p[4].cv, q.vote, RN, 0.5 * strongest(q.vote));
      ['Picture ' + (st.i + 1), 'Map 1 from there', 'Map 2 from there', 'Where they differ', 'Its votes'].forEach((t, k) => { p[k].t.textContent = t; });
      const w = Math.round(100 * C.p[st.i][0]);
      return `Picture ${st.i + 1} votes for map ${o > 0 ? 1 : 2}: the sum of its votes is ${o > 0 ? '+' : '−'}${Math.abs(o).toFixed(1)}. ` + (last ? 'This judges the finished maps; no new maps are made from it.' : `${early > 1 ? `Early votes are not trusted yet and count only 1/${early.toFixed(early < 3 ? 1 : 0)}. ` : ''}${w} % of the picture goes into the next map 1 and ${100 - w} % into map 2.`);
    };
    const chart = () => {
      if (!C) return;
      const dpr = window.devicePixelRatio || 1, W = plot.clientWidth, H = plot.clientHeight, g = plot.getContext('2d'), M = {l: 46, r: 14, t: 18, b: 40}, BINS = 40, T = get().truth, h = Array.from({length: BINS}, () => [0, 0]); if (!W) return;
      plot.width = W * dpr; plot.height = H * dpr; g.scale(dpr, dpr); C.L.forEach((_, i) => { const v = Math.max(-EDGE, Math.min(EDGE - 1e-6, -odds(i))); h[Math.floor((v + EDGE) / 2 / EDGE * BINS)][T[i]]++; });
      const X = v => M.l + (v + EDGE) / 2 / EDGE * (W - M.l - M.r), top = Math.max(20, ...h.map(([a, b]) => a + b)), Y = v => H - M.b - v / top * (H - M.t - M.b), bw = (W - M.l - M.r) / BINS;
      h.forEach(([a, b], k) => { const x = M.l + k * bw + 1, put = (from, n_, col) => { if (n_) { g.fillStyle = col; g.fillRect(x, Y(from + n_), bw - 2, Y(from) - Y(from + n_)); } }; if (st.answers) { put(0, a, '#1baf7a'); put(a, b, YELLOW); } else put(0, a + b, ink('--ink3')); });
      g.strokeStyle = ink('--ink3'); g.lineWidth = 1; g.beginPath(); g.moveTo(M.l, H - M.b); g.lineTo(W - M.r, H - M.b); g.moveTo(X(0), M.t); g.lineTo(X(0), H - M.b); g.stroke();
      g.font = '12px system-ui, sans-serif'; g.fillStyle = ink('--ink3'); g.textAlign = 'center'; for (const v of [-60, -40, -20, 0, 20, 40, 60]) g.fillText(v ? Math.abs(v) : '0', X(v), H - M.b + 16); g.textAlign = 'left'; g.fillText('← votes for map 1', M.l, H - 6); g.textAlign = 'right'; g.fillText('votes for map 2 →', W - M.r, H - 6); g.fillText(top, M.l - 8, Y(top) + 4); g.textAlign = 'center'; g.fillText('undecided', X(0), 12);
      const x = X(Math.max(-EDGE, Math.min(EDGE, -odds(st.i)))); g.strokeStyle = ink('--ink'); g.lineWidth = 3; g.beginPath(); g.moveTo(x, M.t + 4); g.lineTo(x, H - M.b); g.stroke();
    };
    const show = text => {
      const line = onePicture(), n_ = C.label.length; level = levelFor(C.maps[0].map((v, i) => (v + C.maps[1][i]) / 2), VOXELS); solid(); chart(); legend.style.visibility = st.answers ? 'visible' : 'hidden';
      m.forEach((c, k) => { c.t.textContent = C.round ? `Map ${k + 1} after round ${C.round}` : `Map ${k + 1}, from a random half of the pictures`; });
      two.textContent = `How all ${n_} pictures vote on the two maps below`; say.textContent = text || line;
    };
    const round = () => { C.make(); C.F = null; C.round++; C.compare(temper()); };
    const finished = () => 'Finished. ' + (before ? `The two sortings from different random starts agree on ${Math.round(100 * sameSorting(before, C.label, 2))} % of the pictures; chance alone would give about 50 %.` : 'Is it right? Sort again from another random start and see whether the same pictures end up together.');
    function* sort() { while (C.round < ROUNDS) { round(); show(C.round === ROUNDS ? finished() : `Round ${C.round}: the maps were made again from the votes. Where they now differ a little more, the next votes are a little clearer.`); yield 350; } }
    const go = button('Sort', () => { if (run.busy) return run.stop(); if (C.round >= ROUNDS) begin(); run.start(sort()); }), run = runner(go, ['Sort', 'Pause']);
    const begin = (keep = false) => { run.stop(); if (!keep) before = null; C = new Classes3D(get(), 2, {seed: st.seed}); C.compare(temper()); show('The pictures were split at random, so both maps show nearly the same mixture and differ mostly by noise. Each picture still votes for the map it was used for, because it finds its own noise there. The program therefore gives these first votes little weight.'); };
    const ans = el('input', {type: 'checkbox'}); ans.addEventListener('change', () => { st.answers = ans.checked; legend.style.visibility = st.answers ? 'visible' : 'hidden'; chart(); });
    stage.replaceChildren(
      el('div', {className: 'dctl'}, go, button('One round', () => { if (run.busy) return; if (C.round >= ROUNDS) return begin(); round(); show(C.round === ROUNDS ? finished() : ''); }), button('Another picture', () => { st.i = (st.i + 37) % C.images.length; say.textContent = onePicture(); chart(); }), button('Sort from another random start', () => { const done = C.round >= ROUNDS ? C.label.slice() : null; st.seed = st.seed === 4 ? 6 : st.seed === 6 ? 3 : 4; before = done; begin(true); run.start(sort()); }),
        choice('In the sample', [['two', 'Two states'], ['one', 'One state only']], 'two', v => { st.kind = v; begin(); }), el('label', {className: 'dchk'}, ans, el('span', {textContent: 'Show which state each picture is'}))),
      one, el('div', {className: 'drow five'}, ...p.map(x => x.box)), two, legend, plot, three, el('div', {className: 'drow pair'}, ...m.map(x => x.box)), say);
    turnable(m.map(x => x.cv), st.map, solid); new ResizeObserver(chart).observe(plot); onTheme(() => show()); begin();
  }

  // ------------------------------------------------------------------------------------------------ local regularisation
  function localregDemo(stage) {
    const world = beltWorld(CELERIS_WIKI_MODEL), n = LN, m = 184, P = 440, st = {sd: Math.log2(0.3), at: [128, 120]}, cells = ['Half map 1, as it is', 'One filter for all', 'Region by region', 'The truth'].map((t, i) => panel(t, P, t)), plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence();
    plot.setAttribute('aria-label', 'How much of each detail size is kept at the chosen place');
    let M_ = null;
    const mark = () => {
      [M_.half, M_.uniform, M_.local, world.truth].forEach((v, i) => { const cv = cells[i].cv, g = cv.getContext('2d'), u = P / m, o = (n - m) / 2, x = (st.at[0] - o + 0.5) * u, y = (st.at[1] - o + 0.5) * u; grey(cv, v, n, m, 2.6); g.strokeStyle = '#f2b33d'; g.lineWidth = 5; g.beginPath(); g.arc(x, y, 22, 0, 7); g.stroke(); });
      curve();
    };
    const curve = () => {
      if (!M_) return;
      const k = st.at[1] * n + st.at[0], box = n * LAPIX, f = M_.fsc, one = r => { const i = Math.floor(r), w = j => Math.sqrt(2 * (f[j] || 0) / (1 + (f[j] || 0))); return (1 - r + i) * w(i) + (r - i) * w(i + 1); }, gain = r => { let s = bandOf(0)(r) * one(r); M_.gains.forEach((g, j) => { s += bandOf(j + 1)(r) * g[k]; }); return r <= M_.k ? s : 0; }, xs = Array.from({length: 220}, (_, i) => 3 + i * (box / 3 - 3) / 219);
      lines(plot, {x: [0, 1 / 3], y: [0, 1], xt: [25, 12, 8, 6, 5, 4, 3.5].map(d => [1 / d, d + ' Å']), yt: [[0, 'none'], [0.5, 'half'], [1, 'all']], xl: 'coarse  ←  size of the detail  →  fine', series: [{p: xs.map(r => [r / box, gain(r)]), c: hue(0)}, {p: xs.map(r => [r / box, r < M_.k ? one(r) : 0]), c: hue(1)}]});
      let last = 25; M_.gains.forEach((g, j) => { if (g[k] >= 0.5 && BANDS[j + 1] <= M_.k) last = box / BANDS[j + 1]; });
      const where = world.core[k] ? 'in the core' : world.belt[k] ? 'in the belt' : world.mask[k] > 0.5 ? 'at the border between core and belt' : 'outside the mask', e = (v, r) => fineError(world, v, r);
      if (!M_.say) { const b = e(M_.uniform, world.belt) / e(M_.local, world.belt), c = e(M_.local, world.core) / e(M_.uniform, world.core) - 1; M_.say = `Finer than 8 Å, the error in the belt is ${b.toFixed(1)} times smaller than with one filter; in the core it ${Math.abs(c) < 0.03 ? 'stays the same' : `is ${Math.round(100 * Math.abs(c))} % ${c > 0 ? 'larger' : 'smaller'}`}.`; }
      say.textContent = (world.mask[k] < 0.5 ? 'You are looking outside the mask, where everything is removed. ' : `You are looking ${where}: detail down to ${last < 10 ? last.toFixed(1) : Math.round(last)} Å is kept here. `) + M_.say;
    };
    const make = perFrame(() => { M_ = beltMaps(world, 2 ** st.sd); mark(); });
    for (const c of cells) { c.cv.style.cursor = 'crosshair'; const pick = e => { const r = c.cv.getBoundingClientRect(), o = (n - m) / 2, q = v => Math.max(o, Math.min(n - o - 1, Math.round(v))); st.at = [q(o + (e.clientX - r.left) / r.width * m), q(o + (e.clientY - r.top) / r.height * m)]; mark(); }; c.cv.addEventListener('pointerdown', pick); c.cv.addEventListener('pointermove', e => { if (e.buttons) pick(e); }); }
    const centreOf = r => { let best = [128, 128], top = -1; for (let y = 60; y < 196; y += 4) for (let x = 60; x < 196; x += 4) { let s = 0; for (let j = -24; j <= 24; j += 4) for (let i = -24; i <= 24; i += 4) s += (Math.abs(i) < 9 && Math.abs(j) < 9 ? 20 : 1) * r[(y + j) * n + x + i]; if (s > top) { top = s; best = [x, y]; } } return best; }, spots = {core: centreOf(world.core), belt: centreOf(world.belt)};
    st.at = spots.core;
    stage.replaceChildren(
      el('div', {className: 'dctl'}, slider('Noise in the half maps', -2.3, 0.6, 0.1, st.sd, v => Math.round(100 * 2 ** v) + ' %', v => { st.sd = v; make(); }), button('Look at the core', () => { st.at = spots.core; mark(); }), button('Look at the belt', () => { st.at = spots.belt; mark(); })),
      el('div', {className: 'drow four'}, ...cells.map(c => c.box)), key(['up', 'kept here, region by region'], ['two', 'kept everywhere with one filter']), plot, say);
    new ResizeObserver(curve).observe(plot); onTheme(curve); make();
  }

  // ------------------------------------------------------------------------------------------------ a model in its map
  function modelDemo(stage) {
    const P = 820, st = {lw: Math.log10(10), noise: 0.1, steps: true, forces: true}, LEVELS = [8, 5.6, 4], a = panel('', P, 'The map the beads feel, with the model'), b = panel('The sharp map, with the true chain', P, 'The sharp map, the model and the true chain'), say = sentence(), VIEW = 92, z = P / (VIEW * MA), to = ([x, y]) => [P / 2 + x * z, P / 2 + y * z];
    let maps = null, X = null, level = 0, left = 0, held = -1, seed = 3, raf = 0, fresh_ = true;
    const draw = () => {
      const w = 10 ** st.lw, now = maps[level], F = chainForces(X, now, w);
      grey(a.cv, now, MN, VIEW, 3.4); grey(b.cv, maps[2], MN, VIEW, 3.4);
      a.t.textContent = left > 0 && st.steps ? `What the beads feel now: the map at ${LEVELS[level]} Å (drag a bead)` : `The map at ${LEVELS[level]} Å (drag a bead)`;
      const chain = (g, pts, col, width) => { g.strokeStyle = col; g.lineWidth = width; g.lineJoin = 'round'; g.beginPath(); pts.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...to(p))); g.stroke(); };
      for (const cv of [a.cv, b.cv]) {
        const g = cv.getContext('2d');
        if (cv === b.cv) { chain(g, CHAIN, '#1baf7a', 6); CHAIN.forEach(p => { g.beginPath(); g.arc(...to(p), 8, 0, 7); g.fillStyle = '#1baf7a'; g.fill(); }); }
        for (let i = 1; i < X.length; i++) { const d = Math.abs(Math.hypot(X[i][0] - X[i - 1][0], X[i][1] - X[i - 1][1]) - BOND), bad = Math.min(1, d / 0.4); g.strokeStyle = `rgb(${Math.round(57 + 173 * bad)}, ${Math.round(135 - 32 * bad)}, ${Math.round(229 - 126 * bad)})`; g.lineWidth = 8; g.beginPath(); g.moveTo(...to(X[i - 1])); g.lineTo(...to(X[i])); g.stroke(); }
        X.forEach((p, i) => { g.beginPath(); g.arc(...to(p), i === held ? 17 : 13, 0, 7); g.fillStyle = '#3987e5'; g.fill(); g.strokeStyle = '#fff'; g.lineWidth = 3; g.stroke(); });
        if (cv === a.cv) X.forEach((p, i) => { const [fx, fy] = F.pull[i], l = Math.hypot(fx, fy) / w, s = Math.min(3.4, 2.2 * l); if (s < 0.25) return; const u = [fx / l / w, fy / l / w], [x, y] = to(p), [q, r] = to([p[0] + u[0] * s, p[1] + u[1] * s]); g.strokeStyle = g.fillStyle = '#f2b33d'; g.lineWidth = 5; g.beginPath(); g.moveTo(x, y); g.lineTo(q, r); g.stroke(); g.beginPath(); g.moveTo(q + 14 * u[0], r + 14 * u[1]); g.lineTo(q - 9 * u[1], r + 9 * u[0]); g.lineTo(q + 9 * u[1], r - 9 * u[0]); g.fill(); });
      }
      const o = offBy(X), s = bondsOff(X);
      say.textContent = `The beads are ${o.toFixed(1)} Å from their true places, and the bonds are off by ${s.toFixed(2)} Å. ` + (left > 0 || held >= 0 ? '' : fresh_ ? 'The model has the right course, but its beads are off and its bonds are strained. Press "Refine".' : s > 0.15 ? 'The map pulls so hard that the chemistry breaks.' : o < 0.5 ? 'The model fits the map and the chemistry is intact.' : 'It has come to rest, but not in the right place.');
    };
    const tick = () => {
      raf = 0; if (left <= 0 && held < 0) return;
      relax(X, maps[level], 10 ** st.lw, 40, held);
      if (held < 0) { left--; if (st.steps) level = left > 80 ? 0 : left > 40 ? 1 : 2; } if (left <= 0 && held < 0) level = 2;
      draw(); raf = requestAnimationFrame(tick);
    };
    const wake = () => { fresh_ = false; if (!raf) raf = requestAnimationFrame(tick); }, go = () => { left = 120; level = st.steps ? 0 : 2; wake(); };
    const fresh = () => { left = 0; level = 2; fresh_ = true; X = bentChain(3, seed); draw(); }, remap = () => { maps = LEVELS.map(d => chainMap(st.noise, d)); draw(); };
    const near = e => { const r = a.cv.getBoundingClientRect(), w = VIEW * MA; return [(e.clientX - r.left) / r.width * w - w / 2, (e.clientY - r.top) / r.height * w - w / 2]; };
    a.cv.classList.add('dturn');
    a.cv.addEventListener('pointerdown', e => { const p = near(e), d = X.map(q => Math.hypot(q[0] - p[0], q[1] - p[1])), i = d.indexOf(Math.min(...d)); if (d[i] > 3) return; a.cv.setPointerCapture(e.pointerId); held = i; left = 0; X[i] = p; wake(); });
    a.cv.addEventListener('pointermove', e => { if (held >= 0) { const p = near(e), h = VIEW * MA / 2 - 1; X[held] = p.map(v => Math.max(-h, Math.min(h, v))); } });
    for (const t of ['pointerup', 'pointercancel']) a.cv.addEventListener(t, () => { if (held >= 0) { held = -1; left = 40; level = 2; wake(); } });
    const steps = el('input', {type: 'checkbox', checked: true}); steps.addEventListener('change', () => { st.steps = steps.checked; });
    stage.replaceChildren(
      el('div', {className: 'dctl'}, slider('How hard the map pulls (weight)', -1, 3, 0.1, st.lw, v => { const q = 10 ** v; return q < 1 ? q.toFixed(1) : String(Math.round(q)); }, v => { st.lw = v; if (left <= 0) { left = 40; level = 2; } wake(); }), button('Refine', go), button('Bend the model', () => { seed = seed % 3 + 1; fresh(); }),
        choice('Noise in the map', [['0.03', 'Little'], ['0.1', 'Medium'], ['0.25', 'Strong']], '0.1', v => { st.noise = +v; remap(); }), el('label', {className: 'dchk'}, steps, el('span', {textContent: 'Start on a blurred map'}))),
      el('div', {className: 'drow pair'}, a.box, b.box), key(['up', 'your model (red where a bond is strained)'], ['tru', 'the true chain'], ['arr', 'the pull of the map']), say);
    X = bentChain(3, seed); level = 2; remap();
  }

  // ------------------------------------------------------------------------------------------------ symmetry
  const aboutZ = d => { const c = Math.cos(d * Math.PI / 180), s = Math.sin(d * Math.PI / 180); return [c, -s, 0, s, c, 0, 0, 0, 1]; };
  const GROUPS = {C1: [aboutZ(0)], C2: [0, 180].map(aboutZ), D2, C3: [0, 120, 240].map(aboutZ), C4: [0, 90, 180, 270].map(aboutZ)};
  // the mean of a map and its copies turned by every rotation of a group
  function symmetrised(map, group) {
    const ops = GROUPS[group], out = new Float64Array(map.length); if (ops.length === 1) return Float64Array.from(map);
    for (const R of ops) { const q = inFrame(map, R, 1); for (let i = 0; i < out.length; i++) out[i] += q[i] / ops.length; }
    return out;
  }
  // the directions a search in a group has to try: of every set of copies the one nearest a fixed direction (the asymmetric unit)
  const MIDDLE = (v => v.map(x => x / Math.hypot(...v)))([-0.62, -0.5, -0.6]);
  const inUnit = (d, group) => { const at = R => (R[0] * d[0] + R[3] * d[1] + R[6] * d[2]) * MIDDLE[0] + (R[1] * d[0] + R[4] * d[1] + R[7] * d[2]) * MIDDLE[1] + (R[2] * d[0] + R[5] * d[1] + R[8] * d[2]) * MIDDLE[2], own = at(D2[0]); return GROUPS[group].every(R => at(R) <= own + 1e-9); };
  // pictures of the whole protein or of one with half a chain missing, the protein, and a coarse map to compare them with
  function symmetryWorld(model, kind, count = 200, noise = 2) {
    const x = atoms(model), per = model.length / 3, xyz = kind === 'alike' ? x : x.filter((_, i) => { const r = Math.floor(i / 3) - 3 * per; return !(r >= 0 && r < per / 2); }), truth = density(xyz);
    return {xyz, truth, images: slices(xyz, 'all', count, noise), coarse: coarse(truth, 8)};
  }
  // one round with a symmetry imposed: the map gets it, only its unit of directions is searched, every picture is inserted once for
  // each copy. Agreement of the two half maps (0.143) and with the protein (0.5), in Å
  class Symmetric {
    constructor(world, group) {
      Object.assign(this, {world, group, ops: GROUPS[group], S: new Solver3D(world.images, symmetrised(world.coarse, group))}); this.S.only = A => inUnit(A.slice(6), group); this.S.prepare(8); this.tried = this.S.views.grid.length;
      const all = poseGrid(this.S.step), np = Math.round(360 / this.S.step); this.all = all.length; this.dirs = all.filter((_, k) => k % np === 0).map(A => A.slice(6)); let k = 0; this.at = this.dirs.map(d => inUnit(d, group) ? k++ : -1);
    }
    place(i) { if (!this.S.poses[i]) { this.S.match(i, 2); const A = this.S.poses[i]; this.S.poses[i] = this.ops.map(R => mul(A, R)).find(B => inUnit(B.slice(6), this.group)) || A; } return this.ops.map(R => mul(this.S.poses[i], R)); }      // the fine search can step over the unit's edge: the copy inside is taken
    judged(i) { const B = byDirection(this.S, i); return this.at.map(k => k < 0 ? -1 : B.fit[k]); }      // how well each direction fits, -1: not searched
    build(count) {
      const im = this.world.images, half = h => { const l = []; for (let i = h; i < count; i += 2) for (const A of this.place(i)) l.push({...im[i], A}); return sphere(reconstruct(l, l.length, 24, im.wiener)); }, [a, b] = [half(0), half(1)], map = a.map((v, i) => (v + b[i]) / 2), at = (f, t) => { const k = f.findIndex((v, i) => i > 1 && v < t); return finest(k < 0 ? f.length : k); };
      return {map, resolution: at(shellCorrelation(a, b), 0.143), real: at(shellCorrelation(map, this.world.truth), 0.5)};
    }
  }
  function symmetryDemo(stage) {
    const P = 528, st = {g: 'C1', kind: 'alike', N: 200, i: 37, map: {rot: 0, tilt: 90}, globe: {rot: 0, tilt: 0}}, worlds = {}, runs = {}, say = sentence(), cache = new Map(), four = el('div', {className: 'drow four'}), [one, two, three] = steps('', '', '');
    const a = panel('', P, 'One noisy picture'), c = panel('', P, 'A globe of directions: those that are searched are coloured by how well they fit, the others are hatched'), e = panel('', P, 'The slices of this picture in the ball of waves'), v = [0, 1, 2, 3].map(k => panel('', P, `The protein from marked direction ${k + 1}`)), f = panel('', P, 'Your map'), t = panel('The real protein (drag to turn)', P, 'The protein itself');
    face(st.globe, [0, 0, 0, 0, 0, 0, ...MIDDLE]); st.globe.rot -= 18; st.globe.tilt -= 20; const home = {...st.globe}, turnTo = A => { Object.assign(st.globe, home); const V = viewer(home); if (V[6] * A[6] + V[7] * A[7] + V[8] * A[8] > -0.1) face(st.globe, A); };      // the searched part in front, or the direction found when it lies behind
    let W = null, R = null, B = null, poses = [], made = null, la = 0, lb = 0, move = 0;
    const look = i => { const s = W.images[i]; if (!cache.has(s)) cache.set(s, waveLook(s).pic); return cache.get(s); };
    const solid = perFrame(() => { const A = euler(st.map.rot, st.map.tilt, 90); surface(f.cv, made.map, la, A); surface(t.cv, W.truth, lb, A); });
    const directions = () => { const V = viewer(st.globe), ring = scoreGlobe(c.cv, V, R.dirs, k => B[k]); poses.forEach((A, k) => ring(A, {col: k ? hue(1) : YELLOW})); };
    const ball = () => { const V = viewer(st.globe); pin(sliceBall(e.cv, V, poses.map((A, k) => ({A, pic: look(st.i), col: tint(k ? 1 : 0), move: k ? move : 0}))), V, poses[0]); };
    const picture = (turn = true) => {
      if (turn) turnTo(R.place(st.i)[0]); poses = R.place(st.i); B = R.judged(st.i); const p = pictureOf(W.images[st.i]); grey(a.cv, p, RN, RN, 2.8 * Math.sqrt(variance(p))); a.t.textContent = `Picture ${st.i + 1}`; const n_ = poses.length;
      c.t.textContent = n_ > 1 ? `1/${n_} of the directions is searched` : 'All directions are searched'; e.t.textContent = n_ > 1 ? `Inserted as ${n_} slices` : 'Inserted as one slice'; one.textContent = `One picture: ${R.tried.toLocaleString('en')} orientations to try`;
      const im = poses.map(A => project(W.xyz, A, RN, RAPIX, 6)), top = Math.max(...im.map(strongest)); v.forEach((q, k) => { q.box.style.display = k < n_ ? '' : 'none'; if (k < n_) { grey(q.cv, im[k], RN, RN, top); q.t.textContent = k ? `From copy ${k} (orange ring)` : 'From the direction found'; } });
      two.textContent = n_ > 1 ? 'Is it allowed? The real protein from each marked direction' : 'The real protein from the direction found'; directions(); ball();
      return n_ === 1 ? '' : Math.min(...im.slice(1).map(q => correlation(q, im[0])));
    };
    const words = like => {
      const s = `With ${st.N} pictures the two halves agree down to ${Math.round(made.resolution)} Å, and the map agrees with the real protein down to ${Math.round(made.real)} Å. `;
      return (st.g === 'C1' ? 'Every direction is tried and every picture is used once. ' : st.g === 'C3' || st.g === 'C4' ? 'The protein does not look the same from the marked directions, so the picture is put where it does not belong. ' : st.kind === 'gap' ? 'With the gap, the protein looks almost the same from the marked directions, but not quite. Inserting the picture at each of them smears the gap over all copies. ' : 'The protein looks the same from every marked direction. The picture shows all of them at once, so it may be inserted at each. ') + s;
    };
    const build = () => { made = R.build(st.N); la = levelFor(made.map, VOXELS); lb = levelFor(W.truth, VOXELS); f.t.textContent = `Your map from ${st.N} pictures = ${(st.N * R.ops.length).toLocaleString('en')} slices`; three.textContent = 'The map after one round'; solid(); };
    function* fly() { for (let k = 0; k <= 24; k++) { move = 1.5 * (1 - k / 24) ** 2; ball(); yield 30; } move = 0; ball(); }
    let busy = true; const run = runner({}, ['', '']);
    function* work() {                                           // the state and everything shown from it, in portions
      busy = true; st.i %= st.N; say.textContent = 'Computing …'; yield 20; W = worlds[st.kind] || (worlds[st.kind] = symmetryWorld(CELERIS_WIKI_MODEL, st.kind)); yield; const id = st.kind + st.g; R = runs[id] || (runs[id] = new Symmetric(W, st.g)); yield;
      for (let i = 0; i < st.N; i++) { R.place(i); if (i % 20 === 19) yield; }
      const like = picture(); yield; build(); say.textContent = words(like); busy = false; if (poses.length > 1) yield* fly();
    }
    const make = () => { busy = true; move = 0; run.start(work()); };
    stage.replaceChildren(
      el('div', {className: 'dctl'}, choice('Tell the program', [['C1', 'No symmetry (C1)'], ['C2', 'C2'], ['D2', 'D2 (right)'], ['C3', 'C3 (wrong)'], ['C4', 'C4 (wrong)']], 'C1', x => { st.g = x; make(); }), button('Another picture', () => { st.i = (st.i + 5) % st.N; if (busy) return; picture(); if (poses.length > 1) run.start(fly()); }),
        choice('Pictures', [['20', '20'], ['200', '200']], '200', x => { st.N = +x; make(); }), choice('The four copies are', [['alike', 'Alike'], ['gap', 'One has a gap']], 'alike', x => { st.kind = x; make(); })),
      one, el('div', {className: 'drow'}, a.box, c.box, e.box), two, four, three, el('div', {className: 'drow pair'}, f.box, t.box), say);
    four.append(...v.map(q => q.box)); turnable([c.cv, e.cv], st.globe, perFrame(() => { if (!busy) { directions(); ball(); } })); turnable([f.cv, t.cv], st.map, perFrame(() => { if (!busy) solid(); })); onTheme(() => { if (!busy) { picture(false); solid(); } }); make();
  }

  // ------------------------------------------------------------------------------------------------ a moving part
  const SN = 128, SAPIX = 2.6, HINGE = [72, 58];        // pixels; the hinge is the origin of CELERIS_WIKI_SPIKE
  function swung(img, deg) {                                     // turned about the hinge
    const n = SN, c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180), o = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const u = x - HINGE[0], v = y - HINGE[1], a = c * u + s * v + HINGE[0], b = -s * u + c * v + HINGE[1], i = Math.floor(a), j = Math.floor(b); if (i < 0 || j < 0 || i >= n - 1 || j >= n - 1) continue;
      const p = a - i, q = b - j, k = j * n + i; o[y * n + x] = (1 - q) * ((1 - p) * img[k] + p * img[k + 1]) + q * ((1 - p) * img[k + n] + p * img[k + n + 1]);
    }
    return o;
  }
  // 200 pictures of the spike at rest with its receptor-binding domain (and the receptor on it) swinging about the hinge. Each round
  // makes the part's reference from the pictures turned back, and scores every swing of every picture inside the mask
  class SwingingSpike {
    constructor(spike, {part = 'both', noise = 4, swing = 12, remove = true, count = 200, seed = 3} = {}) {
      const n = SN, g = random(seed), at = v => { const o = new Float32Array(v.length / 2 * 3); for (let i = 0; i < v.length / 2; i++) { o[3 * i] = v[2 * i] + (HINGE[0] - n / 2) * SAPIX; o[3 * i + 1] = v[2 * i + 1] + (HINGE[1] - n / 2) * SAPIX; } return o; }, draw = v => project(at(v), [1, 0, 0, 0, 1, 0, 0, 0, 1], n, SAPIX, 5);
      this.body = draw(spike.body); this.part = draw(part === 'both' ? [...spike.rbd, ...spike.ace2] : spike.rbd); this.sd = noise * Math.sqrt(variance(this.body)); this.swing = swing; this.round = 0;
      const [cx, cy, r] = part === 'both' ? [6, -62, 62] : [-8, -34, 40]; this.ring = [HINGE[0] + cx / SAPIX, HINGE[1] + cy / SAPIX, r / SAPIX]; this.mask = Float32Array.from({length: n * n}, (_, i) => Math.max(0, Math.min(1, (this.ring[2] + 2 - Math.hypot(i % n - this.ring[0], Math.floor(i / n) - this.ring[1])) / 4)));
      this.angles = Array.from({length: count}, () => swing * normal(g)); this.found = new Float64Array(count); this.images = this.angles.map(t => swung(this.part, t).map((v, i) => v + this.body[i] + this.sd * normal(g)));
      this.whole = this.average(); this.bare = remove ? this.images.map(p => p.map((v, k) => v - this.body[k])) : this.images; this.prepare();      // the spike at rest, known from the sharp part of the map, removed from every picture
    }
    truth(deg = 0) { return swung(this.part, deg).map((v, i) => v + this.body[i]); }
    average(from = this.images) { const s = new Float64Array(SN * SN); from.forEach((p, i) => { const q = this.found[i] ? swung(p, -this.found[i]) : p; for (let k = 0; k < s.length; k++) s[k] += q[k] / this.images.length; }); return s; }
    prepare() {                                                  // the reference, turned by every swing that is tried
      const lim = this.round < 2 ? 8 : 14, m = this.average(this.bare).map((v, k) => v * this.mask[k]); this.ref = filtered(spectrum(m), SN, r => +(r < lim)).map((v, k) => v * this.mask[k]); this.views = [];
      const R = 3 * Math.max(4, this.swing); for (let a = -2 * Math.round(R / 2); a <= R + 1; a += 2) { const w = swung(this.ref, a); this.views.push([a, w, w.reduce((s, v) => s + v * v, 0)]); }
    }
    scores(i) { const p = this.bare[i], v0 = this.sd ** 2, w0 = Math.max(1, this.swing) ** 2; return this.views.map(([a, w, pw]) => { let s = 0; for (let k = 0; k < p.length; k++) s += w[k] * p[k]; return [a, (s - pw / 2) / v0 - a * a / 2 / w0]; }); }
    step() { this.prepare(); this.images.forEach((_, i) => { this.found[i] = this.scores(i).reduce((b, q) => q[1] > b[1] ? q : b)[0]; }); this.round++; }
    // the share of pictures whose swing is found to within 5 degrees, up to a turn common to all (the median error)
    common(found = this.found) { return this.angles.map((t, i) => found[i] - t).sort((a, b) => a - b)[found.length >> 1]; }
    share(found = this.found) { const d = this.angles.map((t, i) => found[i] - t), m = this.common(found); return d.filter(v => Math.abs(v - m) <= 5).length / d.length; }
  }
  function movingDemo(stage) {
    const P = 440, st = {part: 'both', noise: 4, remove: true, i: 0}, ROUNDS = 6, plot = el('canvas', {className: 'dplot', role: 'img'}), say = sentence(), [one, two] = steps('How it moves, and the average of 200 pictures', 'Find the swing of one picture');
    const a = panel('How the arm moves', P, 'The spike, its arm swinging, without noise'), b = panel('Lined up by the spike', P, 'The average of all pictures, lined up by the whole'), c = panel('', P, 'One noisy picture'), d = panel('', P, 'The picture without the part outside the mask'), e = panel('', P, 'The reference of the arm at the swing that is tried'), f = panel('', P, 'The average lined up by the arm'), h = panel('Found / true swing', P, 'One dot for each picture');
    plot.setAttribute('aria-label', 'How well each swing fits the picture'); let W = null, S = null, upTo = Infinity, top = 1, clock = 0;
    const ring = cv => { const g = cv.getContext('2d'), z = P / SN; g.strokeStyle = g.fillStyle = YELLOW; g.lineWidth = 4; g.beginPath(); g.arc(W.ring[0] * z, W.ring[1] * z, W.ring[2] * z, 0, 7); g.stroke(); g.beginPath(); g.arc(HINGE[0] * z, HINGE[1] * z, 7, 0, 7); g.fill(); };
    const wave = () => { const t = W.swing * 1.4 * Math.sin(clock); grey(a.cv, W.truth(t), SN, SN, top); };
    const best = () => S.reduce((p, q) => q[1] > p[1] ? q : p), curve = () => { if (!S) return; const hi = best()[1], lo = Math.min(...S.map(q => q[1])), R = W.views[W.views.length - 1][0], y = v => (v - lo) / (hi - lo), t = W.angles[st.i], s = [{p: S.slice(0, upTo).map(([x, v]) => [x, y(v)]), c: hue(0)}, {p: [[t, 0], [t, 1.08]], c: '#1baf7a', dash: [6, 4]}]; lines(plot, {x: [-R, R], y: [-0.05, 1.15], xt: [-30, -15, 0, 15, 30].filter(v => Math.abs(v) <= R).map(v => [v, (v < 0 ? '−' : '') + Math.abs(v) + '°']), yt: [[0, 'worst'], [1, 'best']], xl: 'swing that is tried', series: s, at: upTo === Infinity ? [best()[0], 1] : null}); };
    const tryAt = k => { const [x, w] = W.views[k]; grey(e.cv, w, SN, SN, strongest(W.ref)); ring(e.cv); e.t.textContent = `The arm, swung by ${x < 0 ? '−' : ''}${Math.abs(x)}°`; };
    const meet = () => { S = W.scores(st.i); const s = 2.8 * Math.sqrt(variance(W.images[st.i])); grey(c.cv, W.images[st.i], SN, SN, s); grey(d.cv, W.bare[st.i], SN, SN, s); ring(d.cv); c.t.textContent = `Picture ${st.i + 1}`; d.t.textContent = st.remove ? 'The known spike subtracted' : 'The spike is still there'; tryAt(W.views.findIndex(v => v[0] === best()[0])); curve(); };
    const result = () => { const g = h.cv.getContext('2d'), R = 45, at = v => P / 2 + Math.max(-R, Math.min(R, v)) / R * (P / 2 - 20); grey(f.cv, W.average(), SN, SN, top); ring(f.cv); f.t.textContent = W.round ? `Lined up by the arm, round ${W.round}` : 'Lined up by the arm: not yet'; g.clearRect(0, 0, P, P); g.strokeStyle = ink('--line'); g.lineWidth = 2; g.strokeRect(1, 1, P - 2, P - 2); g.beginPath(); g.moveTo(at(-R), at(R)); g.lineTo(at(R), at(-R)); g.stroke(); g.fillStyle = hue(0); g.globalAlpha = 0.65; W.angles.forEach((t, i) => { g.beginPath(); g.arc(at(t), at(-W.found[i]), 6, 0, 7); g.fill(); }); g.globalAlpha = 1; };
    const pc = v => Math.round(100 * v) + ' %', none = () => W.share(W.angles.map(() => 0)), verdict = () => { const q = W.share(), n_ = none(); const all_ = Math.round(W.common()); return `Round ${W.round}: the arms of ${pc(q)} of the pictures are lined up with one another to within 5°; before, it was ${pc(n_)}. ` + (Math.abs(all_) > 5 ? `But all of them are turned too far by the same ${Math.abs(all_)}°, towards the spike that was not removed. ` : '') + (W.round < ROUNDS ? '' : q > 0.85 ? 'The arm is now clear, and the spike is blurred instead.' : q > n_ + 0.1 ? 'The other pictures are lined up wrongly and blur the arm.' : st.remove ? 'Little is gained: the arm is too small to be recognised in such noisy pictures.' : 'Little is gained: the spike, which does not swing, holds the arm back.'); };
    function* watch() { st.i = (st.i + 1) % W.images.length; meet(); say.textContent = 'The program knows how the whole spike lies. It turns only the arm about the hinge (the yellow dot), by small angles, and compares each with the picture.'; for (upTo = 1; upTo <= W.views.length; upTo++) { tryAt(upTo - 1); curve(); yield 90; } upTo = Infinity; meet(); say.textContent = `A swing of ${Math.round(best()[0])}° fits picture ${st.i + 1} best. The true swing is ${Math.round(W.angles[st.i])}° (green).`.replace(/-(\d)/g, '−$1'); }
    function* rounds() { while (W.round < ROUNDS) { W.step(); result(); say.textContent = verdict(); yield 250; } W.prepare(); meet(); }
    const go = button('Watch one picture', () => { if (run.busy) { run.stop(); upTo = Infinity; W.prepare(); meet(); } else run.start(watch()); }), run = runner(go, ['Watch one picture', 'Stop']);
    const fresh = () => { run.stop(); upTo = Infinity; W = new SwingingSpike(CELERIS_WIKI_SPIKE, st); st.i = 0; top = strongest(W.truth()); wave(); grey(b.cv, W.whole, SN, SN, top); ring(b.cv); meet(); result(); say.textContent = `The pictures are lined up by the spike, so its arm is blurred. In ${pc(W.angles.filter(v => Math.abs(v) <= 5).length / W.angles.length)} of them it happens to be within 5° of its middle position.`; };
    const all = button('Line up all pictures', () => { if (run.busy) return; if (W.round >= ROUNDS) { W.round = 0; W.found.fill(0); W.prepare(); } run.start(rounds()); });
    const rem = el('input', {type: 'checkbox', checked: true}); rem.addEventListener('change', () => { st.remove = rem.checked; fresh(); });
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches, seen = {on: false}; new IntersectionObserver(q => { const was = seen.on; seen.on = q[0].isIntersecting; if (seen.on && !was && !still) tick(); }).observe(a.cv); const tick = () => { clearTimeout(seen.t); if (!seen.on) return; clock += 0.09; wave(); seen.t = setTimeout(tick, 60); };
    stage.replaceChildren(
      el('div', {className: 'dctl'}, go, all, button('Start again', fresh), choice('What is bound', [['both', 'The receptor'], ['rbd', 'Nothing']], 'both', v => { st.part = v; fresh(); }), choice('Noise', [['2', 'Little'], ['4', 'Medium'], ['8', 'Strong']], '4', v => { st.noise = +v; fresh(); }), el('label', {className: 'dchk'}, rem, el('span', {textContent: 'Remove the spike first'}))),
      one, el('div', {className: 'drow'}, a.box, b.box, f.box), two, el('div', {className: 'drow'}, c.box, d.box, e.box), el('div', {className: 'dside'}, el('div', {}, key(['up', 'how well each swing fits'], ['tru', 'the true swing']), plot), h.box), say);
    new ResizeObserver(curve).observe(plot); onTheme(() => { wave(); meet(); result(); }); fresh();
  }

  // ------------------------------------------------------------------------------------------------ modes of variation
  // Modes3D on pictures of the spike whose receptor-binding domain (with the receptor) is swung about its hinge by a different
  // angle in each. Every picture shows the same side and has no CTF, so a picture is the mean plus its change plus white noise
  // and the projection of a mode is the mode: the steps are those of celeris.covmodes with Q_i = 1 / sigma. Pixels stand for the
  // real and imaginary parts of the Fourier coefficients (white noise is white in both).
  const MODES = {count: 400, swing: 20, noise: 3, seed: 11, passes: 12, near: 40, n: SN / 2};
  // an n x n picture on half as many pixels (the working box: detail finer than the filter is not loaded)
  const binned = (img, n) => { const m = n / 2, o = new Float32Array(m * m); for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { const k = 2 * y * n + 2 * x; o[y * m + x] = (img[k] + img[k + 1] + img[k + n] + img[k + n + 1]) / 4; } return o; };
  // the second moments of the whitened residuals applied to a picture x, without their diagonal: sum_i (rho_i rho_i^T - diag(rho_i^2)) x
  // (white noise adds to the diagonal only; covmodes.plain_grad with power: its gradient is minus this, per picture)
  function modeOperator(rhos, x) {
    const y = new Float64Array(x.length);
    for (const r of rhos) { let d = 0; for (let k = 0; k < x.length; k++) d += r[k] * x[k]; for (let k = 0; k < x.length; k++) y[k] += r[k] * (d - r[k] * x[k]); }
    return y;
  }
  // a picture blurred over its neighbours (twice a 3 x 3 mean; symmetric, so it is its own adjoint): the modes' band limit
  function blurred(v, n) {
    let u = v;
    for (let q = 0; q < 2; q++) { const o = new Float64Array(n * n); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let a = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const i = x + dx, j = y + dy; if (i >= 0 && j >= 0 && i < n && j < n) a += u[j * n + i]; } o[y * n + x] = a / 9; } u = o; }
    return u;
  }
  // the leading mode of whitened residuals by power iteration on modeOperator from a random picture. The mode is u = blurred(v):
  // its band limit is part of how it is written, as the mask and the low-pass are in covmodes, and the iteration runs on v.
  // Returns {u: the unit mode, its largest pixel positive, s: its standard deviation in units of the noise} (u.Op(u) = N s^2)
  function leadingMode(rhos, n, seed, passes = MODES.passes) {
    const g = random(seed), unit = v => { const l = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1; return v.map(q => q / l); }; let v = unit(Float64Array.from({length: n * n}, () => normal(g)));
    for (let p = 0; p < passes; p++) v = unit(blurred(modeOperator(rhos, blurred(v, n)), n));
    let u = unit(blurred(v, n)), top = 0; for (let k = 1; k < u.length; k++) if (Math.abs(u[k]) > Math.abs(u[top])) top = k;
    if (u[top] < 0) u = u.map(q => -q);
    return {u, s: Math.sqrt(Math.max(modeOperator(rhos, u).reduce((a, q, k) => a + q * u[k], 0), 0) / rhos.length)};
  }
  // a picture's coordinate on the mode b = s u (noise units) and its variance, under the prior N(0, 1): the ridge solve
  // z = (1 + b.b)^-1 b.rho of covmodes.solve, for one mode
  const modeCoordinate = (rho, u, s) => { let d = 0; for (let k = 0; k < u.length; k++) d += rho[k] * u[k]; return [s * d / (1 + s * s), 1 / (1 + s * s)]; };
  class MovingSpike {
    constructor(spike, {kind = 'moves', noise = MODES.noise, count = MODES.count, seed = MODES.seed, swing = MODES.swing} = {}) {
      const N = SN, n = this.n = MODES.n, g = random(seed), at = v => { const o = new Float32Array(v.length / 2 * 3); for (let i = 0; i < v.length / 2; i++) { o[3 * i] = v[2 * i] + (HINGE[0] - N / 2) * SAPIX; o[3 * i + 1] = v[2 * i + 1] + (HINGE[1] - N / 2) * SAPIX; } return o; }, draw = v => project(at(v), [1, 0, 0, 0, 1, 0, 0, 0, 1], N, SAPIX, 5);
      this.body = draw(spike.body); this.part = draw([...spike.rbd, ...spike.ace2]); this.swing = kind === 'moves' ? swing : 0; this.noise = noise * Math.sqrt(variance(binned(this.body, N)));
      this.angles = Array.from({length: count}, () => this.swing * (2 * g() - 1));
      this.images = this.angles.map(t => binned(this.truth(t), N).map(v => v + this.noise * normal(g)));
      const solve = (rows, sd) => { const mean = new Float64Array(n * n); for (const i of rows) for (let k = 0; k < mean.length; k++) mean[k] += this.images[i][k] / rows.length; const rhos = rows.map(i => Float64Array.from(this.images[i], (v, k) => (v - mean[k]) / this.noise)); return {mean, rhos, ...leadingMode(rhos, n, sd)}; };
      const all = this.angles.map((_, i) => i); Object.assign(this, solve(all, seed + 1));
      // the half check: each half of the pictures solved alone, from its own start, and the two modes correlated
      this.halves = [0, 1].map(h => solve(all.filter(i => i % 2 === h), seed + 2 + h)); this.halfCc = Math.abs(this.halves[0].u.reduce((a, v, k) => a + v * this.halves[1].u[k], 0));
      this.z = this.rhos.map(r => modeCoordinate(r, this.u, this.s)[0]); this.spread = Math.sqrt(variance(this.z)) || 1;
    }
    truth(deg = 0) { return swung(this.part, deg).map((v, i) => v + this.body[i]); }               // without noise, on SN pixels
    along(a) { return Float64Array.from(this.mean, (m, k) => m + a * this.spread * this.s * this.noise * this.u[k]); }      // the model's density at the coordinate a (in standard deviations of all coordinates, as near takes it): the mean + z s u, z = a spread
    // the pictures whose coordinates (in standard deviations of all coordinates) are nearest a, and their average
    near(a, count = MODES.near) { const by = this.z.map((z, i) => [Math.abs(z / this.spread - a), i]).sort((p, q) => p[0] - q[0]).slice(0, count).map(q => q[1]), m = new Float64Array(this.n * this.n); for (const i of by) for (let k = 0; k < m.length; k++) m[k] += this.images[i][k] / by.length; return {rows: by, mean: m, angle: by.reduce((s, i) => s + this.angles[i], 0) / by.length}; }
    // the correlation of the coordinates with the true swing
    follows() { const a = this.angles, z = this.z; return this.swing ? correlation(Float64Array.from(a), Float64Array.from(z)) : 0; }
  }
  function modesDemo(stage) {
    const P = 440, st = {kind: 'moves', noise: MODES.noise, i: 0, a: 0}, n = MODES.n, say = sentence(), plot = el('canvas', {className: 'dplot', role: 'img'}), [one, two, three] = steps('What the pictures hold', 'What is found from all of them', 'Where each picture lies on the mode');
    const a = panel('How the arm moves', P, 'The spike with its arm swinging, without noise'), b = panel('', P, 'One noisy picture'), c = panel('', P, 'The average of all pictures'), d = panel('Mode 1: what changes', P, 'The main change between the pictures: more density in blue, less in orange'), e = panel('', P, 'The average plus the mode, as far as the slider says'), f = panel('', P, 'The average of the pictures whose coordinates are nearest the slider'), h = panel('Coordinate / true swing', P, 'One dot for each picture');
    plot.setAttribute('aria-label', 'How many pictures lie where on the mode'); let W = null, top = 1, clock = 0;
    const sign = v => v < 0 ? '−' : v > 0 ? '+' : '', deg = v => { const r = Math.round(v); return `${sign(r)}${Math.abs(r)}°`; }, num = v => { const r = Math.round(10 * v) / 10; return `${sign(r)}${Math.abs(r).toFixed(1)}`; }, coord = i => W.z[i] / W.spread;
    const wave = () => grey(a.cv, W.truth(W.swing * Math.sin(clock)), SN, SN, top);
    const frame = () => {
      const q = W.near(st.a); grey(e.cv, W.along(st.a), n, n, top); grey(f.cv, q.mean, n, n, top);
      e.t.textContent = `Average ${st.a < 0 ? '−' : '+'} ${Math.abs(st.a).toFixed(1)} × mode 1`; f.t.textContent = `The ${MODES.near} pictures nearest ${num(st.a)}, averaged`;
      return q;
    };
    const chart = () => {
      if (!W) return;
      const dpr = window.devicePixelRatio || 1, Wd = plot.clientWidth, H = plot.clientHeight, g = plot.getContext('2d'), M = {l: 46, r: 14, t: 18, b: 40}, BINS = 36, R = 3, hist = new Array(BINS).fill(0); if (!Wd) return;
      plot.width = Wd * dpr; plot.height = H * dpr; g.scale(dpr, dpr); W.z.forEach((_, i) => { hist[Math.floor((Math.max(-R, Math.min(R - 1e-6, coord(i))) + R) / 2 / R * BINS)]++; });
      const X = v => M.l + (Math.max(-R, Math.min(R, v)) + R) / 2 / R * (Wd - M.l - M.r), hi = Math.max(10, ...hist), Y = v => H - M.b - v / hi * (H - M.t - M.b), bw = (Wd - M.l - M.r) / BINS;
      g.fillStyle = ink('--ink3'); hist.forEach((v, k) => { if (v) g.fillRect(M.l + k * bw + 1, Y(v), bw - 2, Y(0) - Y(v)); });
      g.strokeStyle = ink('--ink3'); g.lineWidth = 1; g.beginPath(); g.moveTo(M.l, H - M.b); g.lineTo(Wd - M.r, H - M.b); g.stroke();
      g.font = '12px system-ui, sans-serif'; g.textAlign = 'center'; for (const v of [-3, -2, -1, 0, 1, 2, 3]) g.fillText(v < 0 ? '−' + -v : String(v), X(v), H - M.b + 16);
      g.fillText('coordinate on mode 1 (standard deviations)', M.l + (Wd - M.l - M.r) / 2, H - 6); g.textAlign = 'right'; g.fillText(hi, M.l - 8, Y(hi) + 4);
      g.strokeStyle = YELLOW; g.lineWidth = 3; g.beginPath(); g.moveTo(X(st.a), M.t); g.lineTo(X(st.a), H - M.b); g.stroke();
      g.beginPath(); g.arc(X(coord(st.i)), H - M.b - 9, 7, 0, 7); g.fillStyle = hue(0); g.fill(); g.strokeStyle = ink('--bg'); g.lineWidth = 2; g.stroke();
    };
    const scatter = () => {
      const g = h.cv.getContext('2d'), R = 3, S = Math.max(W.swing, 20) * 1.1, x = v => P / 2 + v / S * (P / 2 - 24), y = v => P / 2 - Math.max(-R, Math.min(R, v)) / R * (P / 2 - 24);
      g.clearRect(0, 0, P, P); g.strokeStyle = ink('--line'); g.lineWidth = 2; g.strokeRect(1, 1, P - 2, P - 2); g.beginPath(); g.moveTo(x(-S), y(0)); g.lineTo(x(S), y(0)); g.moveTo(x(0), y(-R)); g.lineTo(x(0), y(R)); g.stroke();
      g.fillStyle = ink('--ink3'); g.globalAlpha = 0.55; W.angles.forEach((t, i) => { g.beginPath(); g.arc(x(t), y(coord(i)), 5, 0, 7); g.fill(); }); g.globalAlpha = 1;
      g.strokeStyle = YELLOW; g.lineWidth = 3; g.beginPath(); g.moveTo(x(-S), y(st.a)); g.lineTo(x(S), y(st.a)); g.stroke();
      g.beginPath(); g.arc(x(W.angles[st.i]), y(coord(st.i)), 10, 0, 7); g.fillStyle = hue(0); g.fill(); g.strokeStyle = ink('--bg'); g.lineWidth = 3; g.stroke();
      g.fillStyle = ink('--ink3'); g.font = '22px system-ui, sans-serif'; g.textAlign = 'center'; g.fillText('true swing of the arm →', P / 2, P - 14); g.save(); g.translate(26, P / 2); g.rotate(-Math.PI / 2); g.fillText('coordinate →', 0, 0); g.restore();
    };
    const picture = () => { grey(b.cv, W.images[st.i], n, n, 2.8 * Math.sqrt(variance(W.images[st.i]))); b.t.textContent = `Picture ${st.i + 1} of ${W.images.length}`; };
    const verdict = () => `The two halves of the pictures, solved separately, give modes that agree with a correlation of ${W.halfCc.toFixed(2)}: ` + (W.halfCc >= 0.5 ? 'the change is in the pictures.' : 'this mode is noise, although it looks like a change.');
    const tell = q => { say.textContent = `Picture ${st.i + 1} lies at ${num(coord(st.i))} on the mode` + (W.swing ? ` (its arm is swung by ${deg(W.angles[st.i])})` : '') + `. At ${num(st.a)}, the pictures nearby have ` + (W.swing ? `arms swung by ${deg(q.angle)} on average. ` : 'the same arm as all others. ') + verdict(); };
    const move = perFrame(() => { const q = frame(); chart(); scatter(); tell(q); });
    const along = slider('Along mode 1', -2, 2, 0.1, 0, v => num(v) + ' sd', v => { st.a = v; move(); });
    const goto = i => { st.i = i; st.a = Math.max(-2, Math.min(2, Math.round(10 * coord(i)) / 10)); along.set(st.a); picture(); move(); };
    const fresh = () => { W = new MovingSpike(CELERIS_WIKI_SPIKE, st); top = strongest(W.truth()); wave(); grey(c.cv, W.mean, n, n, top); c.t.textContent = `The average of ${W.images.length} pictures`; twoColours(d.cv, W.u, n, 0.6 * strongest(W.u)); h.t.textContent = W.swing ? `Coordinate / true swing: correlation ${Math.abs(W.follows()).toFixed(2)}` : 'Coordinate / true swing: nothing swings'; goto(0); };
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches, seen = {on: false}; new IntersectionObserver(q => { const was = seen.on; seen.on = q[0].isIntersecting; if (seen.on && !was && !still) tick(); }).observe(a.cv); const tick = () => { clearTimeout(seen.t); if (!seen.on) return; clock += 0.09; wave(); seen.t = setTimeout(tick, 60); };
    stage.replaceChildren(
      el('div', {className: 'dctl'}, along, button('Another picture', () => goto((st.i + 37) % W.images.length)), choice('In the sample', [['moves', 'The arm swings'], ['still', 'Nothing moves']], 'moves', v => { st.kind = v; fresh(); }), choice('Noise', [['1.5', 'Little'], ['3', 'Medium'], ['6', 'Strong']], '3', v => { st.noise = +v; fresh(); })),
      one, el('div', {className: 'drow'}, a.box, b.box, c.box), two, el('div', {className: 'drow'}, d.box, e.box, f.box), three, el('div', {className: 'dside'}, el('div', {}, key(['arr', 'the slider'], ['up', 'the picture shown']), plot), h.box), say);
    new ResizeObserver(chart).observe(plot); onTheme(() => { wave(); picture(); grey(c.cv, W.mean, n, n, top); twoColours(d.cv, W.u, n, 0.6 * strongest(W.u)); move(); }); fresh();
  }

  // ------------------------------------------------------------------------------------------------ the simple figures
  // three steps, one at a time: pages = [[name, node, enter]]; enter runs each time its step is opened
  function walk(stage, pages, say) {
    const body = el('div', {className: 'dwalk'}), tabs = pages.map(([t], k) => button(`${k + 1}. ${t}`, () => open(k))), on = button('', () => open(at + 1)); let at = 0;
    const open = k => { at = k; tabs.forEach((b, j) => b.setAttribute('aria-pressed', String(j === k))); body.replaceChildren(pages[k][1]); on.style.display = k + 1 < pages.length ? '' : 'none'; if (k + 1 < pages.length) on.textContent = `Next: ${pages[k + 1][0].toLowerCase()}`; pages[k][2](); };
    stage.replaceChildren(el('div', {className: 'dctl dtabs'}, ...tabs), body, say, on); on.classList.add('dnext');
    return open;
  }
  const row = (cls, ...p) => el('div', {className: 'drow ' + cls}, ...p.map(x => x.box || x));
  // a bar 0 .. 1 with its text, under a panel
  function meter() { const fill = el('i'), t = el('span'), box = el('div', {className: 'dmeter'}, el('div', {}, fill), t); return {box, set(v, text, col) { fill.style.width = `${100 * Math.max(0, Math.min(1, v))}%`; fill.style.background = col || 'var(--ink3)'; t.textContent = text; }}; }
  const pct = v => Math.max(0, Math.round(100 * v)) + ' %';
  // the map with pictures standing around it, each where its shadow falls: [{A, cv}]
  function shadows(cv, V, map, level, list) {
    const P = cv.width, g = cv.getContext('2d'), on = (v, k) => [0, 3].map(r => V[r] * v[k] + V[r + 1] * v[k + 1] + V[r + 2] * v[k + 2]), deep = s => V[6] * s.A[6] + V[7] * s.A[7] + V[8] * s.A[8], t = el('canvas', {width: 264, height: 264}); surface(t, map, level, V);
    const card = s => { const [a, b, d] = [on(s.A, 0), on(s.A, 3), on(s.A, 6)], z = 0.2 * P, R = 0.35 * P; g.save(); g.globalAlpha = deep(s) < 0 ? 0.55 : 1; g.transform(a[0], a[1], b[0], b[1], P / 2 + R * d[0], P / 2 + R * d[1]); g.drawImage(s.cv, -z / 1.6, -z / 1.6, 1.25 * z, 1.25 * z); g.strokeStyle = s.mark ? YELLOW : ink('--ink3'); g.lineWidth = s.mark ? 6 : 2; g.strokeRect(-z / 1.6, -z / 1.6, 1.25 * z, 1.25 * z); g.restore(); };
    g.clearRect(0, 0, P, P); const L = [...list].sort((a, b) => deep(b) - deep(a)); L.filter(s => deep(s) >= 0).forEach(card); g.drawImage(t, 0.24 * P, 0.24 * P, 0.52 * P, 0.52 * P); L.filter(s => deep(s) < 0).forEach(card);
  }

  // refinement: which side is it, put every picture in its place, compare again
  const SIDES = {N: 100, noise: 1, start: 2.5, lims: [4, 7, 11, 14], fine: 4, i: 3};
  function sidesWorld(model) {
    const xyz = atoms(model), images = slices(xyz, 'all', SIDES.N, SIDES.noise), S = new Solver3D(images, coarse(density(xyz), SIDES.start)); S.prepare(SIDES.lims[0]); return {xyz, images, S};
  }
  // the orientation found for picture i, and five others that are unlike it and each other
  function sixSides(S, i) {
    S.match(i, SIDES.fine); const A = S.poses[i], lim = S.views.lim, look = B => viewFrom(S.views.F, B, lim, 1), out = [{A, v: look(A)}], g = random(21);
    const pool = Array.from({length: 150}, () => { const B = orientation('all', g); return {A: B, v: look(B)}; }), near = o => Math.max(...out.map(q => correlation(q.v, o.v)));
    while (out.length < 6) out.push(pool.reduce((b, o) => near(o) < near(b) ? o : b));      // the one least like those chosen already
    return [3, 1, 0, 4, 2, 5].map(k => ({...out[k], right: !k}));
  }
  function sidesDemo(stage) {
    const {images, S} = sidesWorld(CELERIS_WIKI_MODEL), P = 396, i = SIDES.i, say = sentence(), x0 = bandPicture(images[i], SIDES.lims[0]), raw = pictureOf(images[i]), six = sixSides(S, i), like = six.map(o => correlation(o.v, x0)), NAMES = 'ABCDEF', D0 = S.poses[i], st = {rot: Math.atan2(D0[7], D0[6]) * 180 / Math.PI + 30, tilt: Math.max(25, Math.min(155, Math.acos(D0[8]) * 180 / Math.PI + (D0[8] < 0 ? -18 : 18)))};      // seen so that the picture hangs behind the map, a little aside
    const maps = [{v: S.map, l: levelFor(S.map, VOXELS), F: S.views.F, lim: S.views.lim, A: S.poses[i]}], poses = []; let chosen = -1, used = 0;
    const pic = (p, v, s = strongest(v)) => grey(p.cv, v, RN, RN, s), thumb = k => { const c = el('canvas', {width: 96, height: 96}), v = pictureOf(images[k]); grey(c, v, RN, RN, 2.8 * Math.sqrt(variance(v))); return c; };
    // 1
    const one = panel('The picture', P, 'One picture of the protein, with noise'), cand = six.map((o, k) => { const p = panel(`View ${NAMES[k]}`, 264, `The rough map seen from side ${NAMES[k]}`), m = meter(); p.box.append(m.box); const b = el('button', {type: 'button', className: 'dpick'}, p.box); b.setAttribute('aria-label', `Choose view ${NAMES[k]}`); b.addEventListener('click', () => choose(k)); return {b, p, m}; });
    const best = six.findIndex(o => o.right), choose = k => {
      chosen = k; cand.forEach((c, j) => { c.m.set(like[j], pct(like[j]) + ' alike', j === best ? hue(0) : null); c.b.setAttribute('aria-pressed', String(j === k)); });
      say.textContent = (k === best ? `Yes, view ${NAMES[k]} fits best. ` : `View ${NAMES[best]} fits better: ${pct(like[best])} alike, against ${pct(like[k])}. `) + `So the protein was seen from side ${NAMES[best]}. The program makes the same comparison with ${S.views.grid.length.toLocaleString('en')} views.`;
    };
    const first = () => { pic(one, raw, 2.8 * Math.sqrt(variance(raw))); six.forEach((o, k) => pic(cand[k].p, o.v)); if (chosen < 0) say.textContent = 'The large picture shows a protein. The six small ones show a rough map of it, each from another side. Which of them shows the same side as the picture? Click it.'; else choose(chosen); };
    // 2
    const around = panel('Every picture on its side (drag to turn)', 528, 'The rough map with pictures standing around it'), made = panel('', 528, 'The map made of the pictures'), STEPS_ = [1, 2, 3, 5, 8, 12, 20, 35, 60, SIDES.N], cards = [i, ...images.keys()].filter((k, j) => !j || k !== i);
    let shown = [], now = null;
    const scene = perFrame(() => { const V = viewer(st); shadows(around.cv, V, maps[0].v, maps[0].l, shown); if (now) surface(made.cv, now.v, now.l, V); else made.cv.getContext('2d').clearRect(0, 0, 528, 528); });
    const build = n_ => { used = n_; const l = cards.slice(0, n_).map(k => ({...images[k], A: poses[k]})), v = sphere(reconstruct(l, l.length, SIDES.lims[1] + 2, images.wiener)); now = {v, l: levelFor(v, VOXELS)}; shown = cards.slice(0, Math.min(14, n_)).map((k, j) => ({A: poses[k], cv: thumb(k), mark: !j})); made.t.textContent = `New map from ${many(n_, 'picture')}`; scene(); };
    function* fill() {
      S.map = maps[0].v; S.prepare(SIDES.lims[0]); for (const k of images.keys()) { if (!poses[k]) { S.match(k, SIDES.fine); poses[k] = S.poses[k]; } if (k % 20 === 19) yield; }
      for (const n_ of STEPS_) { build(n_); say.textContent = n_ === 1 ? 'Your picture (yellow) stands on the side that was found. One picture alone says nothing about the depth, so the new map is only smeared out.' : n_ < SIDES.N ? `${n_} pictures. Each shows the protein from another side, and together they fix its shape.` : `All ${n_} pictures are in their places (14 are drawn). Together they give a new map, with more detail than the rough one.`; yield n_ < 4 ? 1300 : 700; }
    }
    const add = button('Add the pictures', () => { if (run.busy) { run.stop(); return; } run.start(fill()); }), run = runner(add, ['Add the pictures', 'Pause']);
    const second = () => { made.t.textContent = used ? `New map from ${many(used, 'picture')}` : 'New map: no picture yet'; scene(); say.textContent = used ? `The new map holds ${many(used, 'picture')}.` : 'In the middle is the rough map. Press "Add the pictures": each is compared like yours and put on its side, like a shadow on a wall.'; };
    // 3
    const col = [0, 1, 2, 3].map(k => [panel(k ? `Round ${k}` : 'The rough map', P, `The map after round ${k}`), panel('', P, `The map after round ${k}, from the side of the picture`)]), mine = panel('The picture', P, 'The picture as before');
    const draw3 = () => { pic(mine, raw, 2.8 * Math.sqrt(variance(raw))); col.forEach(([m, v], k) => { const q = maps[k]; for (const p of [m, v]) p.cv.style.visibility = q ? '' : 'hidden'; v.t.textContent = ''; if (!q) return; surface(m.cv, q.v, q.l, viewer(st)); pic(v, viewFrom(q.F, q.A, q.lim, 1)); v.t.textContent = 'Its best view'; }); };
    const solids = perFrame(() => maps.forEach((q, k) => surface(col[k][0].cv, q.v, q.l, viewer(st))));
    const errors = [], aim = k => { S.map = maps[k].v; S.prepare(SIDES.lims[k]); images.forEach((_, j) => S.match(j, SIDES.fine)); errors[k] = placed(S.poses, images, 15, false).median; maps[k].A = S.poses[i]; };      // every picture on its best side of map k, and how far off it typically is
    function round(k) { if (errors[k - 1] === undefined || k === 1) aim(k - 1); else { S.map = maps[k - 1].v; S.prepare(SIDES.lims[k - 1]); } S.finish([...images.keys()], SIDES.lims[k] + 2); maps[k] = {v: S.map, l: levelFor(S.map, VOXELS), F: null, lim: SIDES.lims[k], A: null}; aim(k); maps[k].F = S.views.F; }
    const off = () => `With ${maps.length > 2 ? 'this map' : 'the new map'} a picture is typically ${Math.round(errors[maps.length - 1])}° off its true direction; before this round it was ${Math.round(errors[maps.length - 2])}°. `, told = () => maps.length === 1 ? 'Now the same again and again, each time with the newest map. Press "One more round".' : off() + (maps.length < 4 ? 'The map has more detail, so it shows more exactly from which side a picture was taken.' : 'Compare, put in place, build, and again: this is a refinement. It ends when nothing improves any more.');
    const more = button('One more round', () => { if (maps.length >= 4) { maps.length = errors.length = 1; } else round(maps.length); more.textContent = maps.length >= 4 ? 'Start again' : 'One more round'; draw3(); say.textContent = told(); });
    const p2 = el('div', {}, el('div', {className: 'dctl'}, add), row('pair', around, made)), p3 = el('div', {}, el('div', {className: 'dctl'}, more), row('four', ...col.map(c => c[0])), row('five', mine, ...col.map(c => c[1])));
    turnable([around.cv, made.cv], st, scene); turnable(col.map(c => c[0].cv), st, solids);
    let page = 0; const enter = (k, fn) => () => { page = k; run.stop(); fn(); }, pages = [['Find the side', el('div', {className: 'dgame'}, one.box, el('div', {className: 'drow'}, ...cand.map(c => c.b))), enter(0, first)], ['Build a new map', p2, enter(1, second)], ['Repeat', p3, enter(2, () => { draw3(); say.textContent = told(); })]], open = walk(stage, pages, say);
    onTheme(() => pages[page][2]()); open(0);
  }

  // 2D classification: which guess and which way round, turn back and add, repeat
  const PILES = {n: 48, apix: 4.5, snr: 0.25, each: 40, seed: 3, i: 5, from: 2, cols: [0, 1, 2, 3, 5]};
  function pilesWorld(model) {
    const d = viewImages(model, PILES.n, PILES.apix, PILES.snr, PILES.each), keep = d.truth.map((t, i) => i).filter(i => d.truth[i] < 2), images = keep.map(i => d.images[i]);
    return {images, truth: keep.map(i => d.truth[i]), em: new EM({n: PILES.n, images, sd: d.sd, K: 2, seed: PILES.seed})};
  }
  function pilesDemo(stage) {
    const {images, em} = pilesWorld(CELERIS_WIKI_MODEL), n = PILES.n, P = 396, i = PILES.i, say = sentence(), past = [em.classes]; for (let k = 0; k < PILES.from; k++) { em.step(); past.push(em.classes); } em.prepare();
    const B = em.judge(i), k0 = B.share[0] > B.share[1] ? 0 : 1, at = [0, 1].map(k => { let b = k * ANGLES; for (let h = b; h < (k + 1) * ANGLES; h++) if (B.lp[h] > B.lp[b]) b = h; return angleAt(b); }), show = (p, v) => grey(p.cv, v, n, n, 4 * Math.sqrt(variance(v)) || 1), NAME = ['A', 'B'], inside = v => Float64Array.from(em.px, j => v[j]), x = inside(images[i]), alike = (k, t) => correlation(inside(turned(em.classes[k], n, t)), x);
    let turn = (at[k0] + 90) % 360;
    // 1
    const a = panel('The picture', P, 'One picture, turned at random'), g = [0, 1].map(k => { const p = panel('', P, `Guess ${NAME[k]}, turned`), m = meter(); p.box.append(m.box); return {...p, m}; });
    const ask = 'The program has two guesses of what the pictures show. Does the picture look like guess A or guess B, and how must the guess be turned? Move the slider until one of them fits.', top = at.map((t, k) => alike(k, t)), turnTo = t => { turn = t; dial.set(t); g.forEach((p, k) => { show(p, turned(em.classes[k], n, t)); p.t.textContent = `Guess ${NAME[k]}`; const c = alike(k, t); p.m.set(c, pct(c) + ' alike', hue(k)); }); };
    const found = () => `Best is guess ${NAME[k0]}, turned by ${Math.round(at[k0])}°: ${pct(top[k0])} alike. Guess ${NAME[1 - k0]} reaches ${pct(top[1 - k0])} at most. So the picture belongs to group ${NAME[k0]}, and we know how it is turned.`;
    const dial = slider('Turn both guesses', 0, 360, 5, turn, v => Math.round(v) + '°', perDial); function perDial(v) { run1.stop(); turnTo(v); const c = alike(k0, v), near = Math.abs(((v - at[k0]) % 360 + 540) % 360 - 180) < 8; say.textContent = near ? found() : c > 0.96 * top[k0] ? `Guess ${NAME[k0]} fits well here: ${pct(c)} alike. Half a turn further it fits about as well, because this view looks almost the same upside down.` : ask; }
    function* sweep() { for (let h = 0; h < ANGLES; h++) { turnTo(angleAt(h)); yield 45; } turnTo(at[k0]); say.textContent = found(); }
    const seek = button('Let the program try all', () => { if (run1.busy) run1.stop(); else run1.start(sweep()); }), run1 = runner(seek, ['Let the program try all', 'Stop']);
    const first = () => { show(a, images[i]); turnTo(turn); say.textContent = ask; };
    // 2
    const back = panel('', P, 'The picture turned back'), sum = [0, 1].map(k => { const p = panel('', P, `The new average ${NAME[k]}`), m = meter(); p.box.append(m.box); return {...p, m}; }); let added = 0;
    const order = [i, ...images.keys()].filter((k, j) => !j || k !== i), empty = p => { const q = p.cv.getContext('2d'); q.fillStyle = light() ? '#e4e8ec' : '#1b2228'; q.fillRect(0, 0, P, P); };
    const put = () => { const last = order[Math.max(0, added - 1)], J = em.judge(last); show(back, turned(images[last], n, -angleAt(J.at))); back.t.textContent = `Picture ${Math.max(1, added)}, turned back`; const avg = added ? em.partial() : null; sum.forEach((p, k) => { const w = em.weight(k); if (avg && w > 0.01) show(p, avg[k]); else empty(p); p.t.textContent = `New average ${NAME[k]}`; p.m.set(w / images.length, w < 0.05 && !added ? 'empty' : `holds ${w < 10 && w % 1 > 0.02 && w % 1 < 0.98 ? w.toFixed(1) : Math.round(w)} pictures`, hue(k)); }); };
    const clear = () => { em.prepare(); added = 0; };
    function* pile() { if (added >= order.length) clear(); while (added < order.length) { em.add(order[added], em.judge(order[added])); added++; if (added < 8 || added % 4 === 0 || added === order.length) { put(); say.textContent = added < 8 ? 'Each picture is turned back and added to the group it fits. One picture is mostly noise.' : added < order.length ? `${added} pictures added. The noise is different in each and cancels; the protein is the same and adds up.` : `All ${added} pictures are added. The averages are much clearer than any single picture. A picture that fits both groups would be shared between them.`; yield added < 8 ? 650 : 110; } } }
    const add = button('Add the pictures', () => { if (run2.busy) run2.stop(); else run2.start(pile()); }), run2 = runner(add, ['Add the pictures', 'Pause']);
    const second = () => { put(); say.textContent = added ? `${added} of ${images.length} pictures are added.` : 'Now we know how the picture is turned, so it can be turned back. Press "Add the pictures" to do this with all of them.'; };
    // 3
    const strip = [0, 1].map(k => PILES.cols.map(r => panel('', 264, `Guess ${NAME[k]} after ${r} rounds`))); let upTo = 0;
    const third = () => { strip.forEach((s, k) => s.forEach((p, c) => { const r = PILES.cols[c]; p.t.textContent = `${NAME[k]}: ${r ? `round ${r}` : 'start'}`; if (r <= upTo) show(p, past[r][k]); else empty(p); })); say.textContent = !upTo ? 'How did the guesses come about? At the very start each was the average of a few random pictures, all turned differently: only a blur. Press "Repeat the rounds".' : upTo < 5 ? `Round ${upTo}: sharper guesses make the comparison surer, and a surer comparison makes sharper guesses.` : 'From two blurs to two views of the protein. Nobody told the program what to look for: it only compared, turned back, added, and repeated.'; };
    function* rounds() { const e = pilesWorld(CELERIS_WIKI_MODEL).em; past.length = 1; for (upTo = 0; upTo < 5;) { third(); yield 900; e.step(); past.push(e.classes); upTo++; if (upTo === 4) { e.step(); past.push(e.classes); upTo++; } } third(); }
    const go = button('Repeat the rounds', () => { if (run3.busy) run3.stop(); else run3.start(rounds()); }), run3 = runner(go, ['Repeat the rounds', 'Pause']);
    let page = 0; const enter = (k, fn) => () => { page = k; run1.stop(); run2.stop(); run3.stop(); fn(); };
    const pages = [['Find group and angle', el('div', {}, el('div', {className: 'dctl two'}, dial, seek), row('', a, ...g)), enter(0, first)], ['Turn back and add', el('div', {}, el('div', {className: 'dctl'}, add), row('', back, ...sum)), enter(1, second)], ['Repeat', el('div', {}, el('div', {className: 'dctl'}, go), row('five', ...strip[0]), row('five', ...strip[1])), enter(2, third)]], open = walk(stage, pages, say);
    onTheme(() => pages[page][2]()); open(0);
  }

  // 3D classification: which map explains the picture, sort all pictures, sort again
  const SORT = {noise: 1.5, count: 200, seed: 4, again: 6, rounds: 14, mid: 5};
  function sortDemo(stage) {
    const P = 396, say = sentence(), data = {}, st = {rot: 0, tilt: 90, kind: 'two'}, NAME = ['A', 'B'], GREEN = '#1baf7a', get = kind => data[kind] || (data[kind] = mixture(CELERIS_WIKI_MODEL, kind, SORT.noise, SORT.count)), begin = (kind, seed) => new Classes3D(get(kind), 2, {seed});
    const dots = (cv, cols) => { const g = cv.getContext('2d'), W = cv.width, n_ = 14, u = W / (n_ + 1); g.fillStyle = light() ? '#eef1f4' : '#1b2228'; g.fillRect(0, 0, W, cv.height); cols.forEach((c, k) => { g.fillStyle = c; g.beginPath(); g.arc(u * (k % n_ + 1), u * (Math.floor(k / n_) + 1), 0.36 * u, 0, 7); g.fill(); }); };
    // 1: a sorting that has run for a few rounds
    const M = begin('two', SORT.seed); for (let r = 0; r < SORT.mid; r++) M.step(cooling(r)); M.compare(1);
    const odds = M.L.map(l => l[0] - l[1]), by = [...odds.keys()].sort((p, q) => odds[q] - odds[p]), weak = [...odds.keys()].sort((p, q) => Math.abs(odds[p]) - Math.abs(odds[q])), list = [by[4], by[by.length - 5], weak[0], by[20], by[by.length - 21]], SEEN = 9; let at = 0, open_ = false;
    const a = panel('The picture', P, 'One picture'), v = [0, 1].map(k => { const p = panel(`Map ${NAME[k]}, same side`, P, `Map ${NAME[k]} seen from the side of the picture`), m = meter(), b = el('button', {type: 'button', className: 'dpick'}, p.box); p.box.append(m.box); b.setAttribute('aria-label', `Choose map ${NAME[k]}`); b.addEventListener('click', () => answer(k)); return {...p, m, b}; });
    const outline = (cv, d) => { const G = 198, z = RN / G, top = strongest(d), q = cv.getContext('2d'), s = cv.width / G, val = (x, y) => Math.abs(lookAt(d, Math.max(0, x * z - 0.5), Math.max(0, y * z - 0.5))) > 0.5 * top; q.fillStyle = YELLOW; for (let y = 1; y < G - 1; y++) for (let x = 1; x < G - 1; x++) if (val(x, y) && !(val(x - 1, y) && val(x + 1, y) && val(x, y - 1) && val(x, y + 1))) q.fillRect(x * s - 1, y * s - 1, s + 2, s + 2); };
    const F = M.maps.map(transformOf), paint = () => { const j = list[at], x = bandPicture(M.images[j], SEEN), w = F.map(f => viewFrom(f, M.poses[j], SEEN, 1)), top = Math.max(...w.map(strongest)); grey(a.cv, x, RN, RN, 0.8 * strongest(x)); w.forEach((y, k) => grey(v[k].cv, y, RN, RN, top)); if (open_) [a, ...v].forEach(p => outline(p.cv, w[0].map((y, k) => y - w[1][k]))); v.forEach((p, k) => p.m.set(open_ ? M.p[list[at]][k] : 0, open_ ? `probability ${pct(M.p[list[at]][k])}` : ' ', hue(k))); };
    const answer = k => { open_ = true; paint(); v.forEach((p, j) => p.b.setAttribute('aria-pressed', String(j === k))); const o = odds[list[at]], w = o > 0 ? 0 : 1; say.textContent = (Math.max(...M.p[list[at]]) < 0.95 ? 'Hard to say, also for the program: both maps explain this picture about as well, and it is shared between them. ' : k === w ? `Yes, map ${NAME[w]} explains the picture better. ` : `Map ${NAME[w]} explains the picture better. `) + 'The yellow lines show where the two maps differ most. Everywhere else they predict nearly the same, and the picture says little about which is right.'; };
    const ask = () => { open_ = false; v.forEach(p => p.b.setAttribute('aria-pressed', 'false')); paint(); say.textContent = 'The picture was taken from a known side, and both maps are shown from that side. Which map explains the picture better? Click it.'; };
    const other = button('Another picture', () => { at = (at + 1) % list.length; ask(); });
    // 2
    const map = [0, 1].map(k => panel('', P, `Map ${NAME[k]}`)), box = [0, 1].map(k => panel('', 528, `The pictures in group ${NAME[k]}, one dot each`)); let C = null, level = 0;
    const solid = perFrame(() => { if (C) C.maps.forEach((m, k) => surface(map[k].cv, m, level, viewer(st))); });
    const piles = () => { const T = C.images.truth; level = levelFor(C.maps[0].map((x, j) => (x + C.maps[1][j]) / 2), VOXELS); solid(); box.forEach((b, k) => { const l = [...C.label.keys()].filter(i => C.label[i] === k); dots(b.cv, l.map(i => T[i] ? YELLOW : GREEN)); b.t.textContent = `Group ${NAME[k]}: ${l.length} pictures`; map[k].t.textContent = `Map ${NAME[k]}, made from group ${NAME[k]}`; }); };
    const told = () => { const T = C.images.truth, s = [0, 1].map(k => { const l = [...C.label.keys()].filter(i => C.label[i] === k); return l.length ? l.filter(i => T[i]).length / l.length : 0; }); return !C.round ? 'The pictures were dealt out at random, so both groups are mixed and both maps look alike. By chance, one group has a few more yellow dots. Press "One round".' : C.round < SORT.rounds ? `Round ${C.round}: every picture was compared with both maps and moved to the one that explains it better. Then the maps were made again. Yellow dots: ${pct(s[0])} of group A, ${pct(s[1])} of group B.` : `The small difference at the start has grown until the groups are separate (yellow dots: ${pct(s[0])} of group A, ${pct(s[1])} of group B). The program never saw the colours.`; };
    const step = () => { C.step(cooling(C.round)); piles(); say.textContent = told(); };
    function* sort() { while (C.round < SORT.rounds) { step(); yield 450; } }
    const fresh = () => { run.stop(); C = begin('two', SORT.seed); piles(); say.textContent = told(); }, go = button('Sort to the end', () => { if (run.busy) return run.stop(); if (C.round >= SORT.rounds) fresh(); run.start(sort()); }), run = runner(go, ['Sort to the end', 'Pause']);
    // 3
    const four = ['First sorting, group A', 'First sorting, group B', 'Second sorting, group A', 'Second sorting, group B'].map(t => panel(t, 528, t)); let two = [null, null];
    const compare = () => four.forEach((p, k) => { const L = two[k >> 1]; dots(p.cv, L ? [...L.keys()].filter(i => L[i] === k % 2).sort((i, j) => two[0][i] - two[0][j]).map(i => hue(two[0][i])) : []); });
    function* twice() { two = [null, null]; compare(); for (const j of [0, 1]) { const Q = begin(st.kind, j ? SORT.again : SORT.seed); while (Q.round < SORT.rounds) { Q.step(cooling(Q.round)); say.textContent = `Sorting ${j + 1} of 2, round ${Q.round} of ${SORT.rounds}.`; yield; } two[j] = Q.label.slice(); if (j && sameSorting(two[0], two[1], 2) > two[0].filter((l, i) => l === two[1][i]).length / two[0].length + 1e-9) two[1] = two[1].map(l => 1 - l); compare(); yield 300; } say.textContent = verdict(); }
    const verdict = () => { const s = sameSorting(two[0], two[1], 2); return `${pct(s)} of the pictures end up together again; chance alone gives about 50 %. ` + (s > 0.85 ? 'Each group keeps its colour. This speaks for two real groups.' : 'The colours are mixed, so this split means little. The program returned two groups because it was asked for two.'); };
    const again = button('Sort twice', () => { if (run3.busy) { run3.stop(); two = [null, null]; third(); } else run3.start(twice()); }), run3 = runner(again, ['Sort twice', 'Stop']);
    const third = () => { compare(); say.textContent = two[1] ? verdict() : 'Can you trust the two groups? Sort the same pictures twice, from different random starts. The colour of a dot is its group in the first sorting. Real groups keep their colour.'; };
    let page = 0; const enter = (k, fn) => () => { page = k; run.stop(); run3.stop(); fn(); };
    const pages = [['Compare one picture', el('div', {}, el('div', {className: 'dctl'}, other), row('', a, v[0].b, v[1].b)), enter(0, () => { if (open_) paint(); else ask(); })],
      ['Sort all pictures', el('div', {}, el('div', {className: 'dctl'}, button('One round', () => { if (run.busy) return; if (C.round >= SORT.rounds) fresh(); else step(); }), go, button('Start again', () => fresh())), row('four', map[0], box[0], map[1], box[1]), key(['tru', 'a picture of the whole protein'], ['arr', 'a picture of one with half a chain missing'])), enter(1, () => { if (C) { piles(); say.textContent = told(); } else fresh(); })],
      ['Check it', el('div', {}, el('div', {className: 'dctl'}, again, choice('In the sample', [['two', 'Two states'], ['one', 'One state only']], 'two', x => { run3.stop(); st.kind = x; two = [null, null]; third(); })), row('four', ...four), key(['up', 'group A in the first sorting'], ['two', 'group B in the first sorting'])), enter(2, third)]], open = walk(stage, pages, say);
    turnable(map.map(m => m.cv), st, solid); onTheme(() => pages[page][2]()); open(0);
  }

  const demos = {ctf: ctfDemo, 'phase-contrast': phaseContrastDemo, averaging: averagingDemo, projection: projectionDemo, class2d: classDemo, reconstruct: reconstructDemo, fsc: fscDemo, 'phase-randomisation': phaseDemo, fourier: fourierDemo, motion: motionDemo, pick: pickDemo,
    bias: biasDemo, sharpen: sharpenDemo, helix: helixDemo, wedge: wedgeDemo, slices: slicesDemo, refine: refineDemo,
    abinitio: abinitioDemo, classes3d: classes3dDemo, localreg: localregDemo, model: modelDemo, symmetry: symmetryDemo, moving: movingDemo, modes: modesDemo, sides: sidesDemo, piles: pilesDemo, sorting: sortDemo};
  function mount() {
    for (const f of document.querySelectorAll('figure.wdemo')) {
      const stage = f.querySelector('.stage');
      const begin = () => { try { demos[f.dataset.demo](stage); } catch (e) { stage.textContent = 'This interactive figure could not start in this browser.'; console.error(e); } };
      const near = new IntersectionObserver(q => { if (q.some(x => x.isIntersecting)) { near.disconnect(); begin(); } }, {rootMargin: '500px'}); near.observe(f);      // each starts when the reader comes near
    }
  }
  if (typeof document !== 'undefined') mount();
  return {demos, wavelength, ctf, zeros, firstZero, fft2, fft3, atoms, euler, project, turned, correlation, variance, transfer, averages, detail, STEPS, EM, viewImages,
    slices, reconstruct, density, orientation, ringCorrelation, firstBelow, fscWorld, halves, ringIndex, ringFsc, randomiseFrom, maskCorrection, distanceTo, outline, edgeMask, phaseNoise, PPART, spectrum, filtered, keepWave, driftPath, field, movie,
    micrograph, discPicks, judge, references, Aligner, sharpened, sharpness, BLUR, TMV, helixPower, patternLikeness, cellSlice, tiltCoverage, mul, transpose, small,
    angleOf, poseGrid, transformOf, sliceAt, halfPlane, randomBlobs, coarse, Solver3D, placed, inFrame, shellCorrelation, weighted,
    Refinement, Classes3D, beltWorld, BANDS,
    bandOf, localRegularise, beltMaps, fineError, CHAIN, chainMap, relax, offBy, bondsOff, bentChain, commonLine, alongLine, lineAgreement,
    abinitioRound, ABSEEDS, ABSTEP, NAB, mixture, cooling, sameSorting, random,
    GROUPS, symmetrised, symmetryWorld, Symmetric, inUnit, votes, byDirection, viewFrom, SwingingSpike, MODES, MovingSpike, modeOperator, leadingMode, modeCoordinate, binned, blurred, contrast, finest, sample, SIDES, sidesWorld, sixSides, PILES, pilesWorld, SORT, bandPicture, pictureOf};
})();
if (typeof module !== 'undefined') module.exports = CelerisWikiDemo;
