// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Interactive versions of the saved figures: x.plot.json (figjson.py) drawn with Plotly in the same layout, colours
// and axes as x.png, with zoom, pan and hover. window.CelerisPlots.render(div, spec, theme) -> Promise.
(function () {
  'use strict';
  let loading = null;
  // Plotly's {responsive: true} follows the window only: a plot whose card changes width while the window does not
  // (the 3D view opened beside the side cards, the Learn panel, the rail folded) kept its old width and stuck out of
  // its card over the next one. Every responsive plot is watched by one ResizeObserver and resized to its div.
  // a plot as one named figure (WCAG 1.1.1): its title, else its card's heading; its WebGL canvases repeat the picture
  // the figure already is, so assistive technology skips them
  function nameFigure(el, lay) {
    if (!el.isConnected) return;
    const t = lay && lay.title ? (typeof lay.title === 'string' ? lay.title : lay.title.text || '') : '';
    const card = el.closest('.card, .panel, .vcard, section'), h = card && card.querySelector('h2, h3, h4, b');
    const name = String(t || (h && h.textContent) || 'plot').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 120);
    if (!el.getAttribute('role')) el.setAttribute('role', 'figure');
    if (!el.getAttribute('aria-label') && !el.getAttribute('aria-labelledby')) el.setAttribute('aria-label', name);
    el.querySelectorAll('canvas').forEach(c => c.setAttribute('aria-hidden', 'true'));
  }
  // Figures whose div left the page: Plotly keeps a window resize handler per responsive figure until the figure is
  // purged, so a div replaced by innerHTML (a page switch, a running 3D job's side plots made again at every update:
  // three to five a step) stayed in memory with its data, and a scattergl figure with its WebGL context. Every div a
  // figure is drawn into is remembered; sweep() purges those no longer in the document - seen out of it twice,
  // SWEEP_MS apart, so a div held out of the page for a moment keeps its figure. It runs every SWEEP_MS while any
  // figure is remembered (a few elements looked at), from the first figure drawn.
  // the WebGL contexts a figure's regl instances hold (Plotly: _fullLayout._glcanvas, a selection whose data carry
  // .regl once the canvas has a context); never a context made here
  function heldContexts(gd) {
    const out = [];
    try {
      const sel = gd && gd._fullLayout && gd._fullLayout._glcanvas, data = sel && typeof sel.data === 'function' ? sel.data() : [];
      for (const d of data || []) { const g = d && d.regl && d.regl._gl; if (g && !out.includes(g)) out.push(g); }
    } catch (e) { /* no GL layers */ }
    // a 3D scene's (scatter3d, surface: _fullLayout[scene]._scene.glplot.gl): purge disposes the scene and keeps its
    // context - one left on a canvas off the page at every visit of a page with a 3D figure
    try {
      const fl = gd && gd._fullLayout, ids = (fl && fl._subplots && fl._subplots.gl3d) || [];
      for (const id of ids) { const sc = fl[id] && fl[id]._scene, g = sc && sc.glplot && sc.glplot.gl; if (g && !out.includes(g)) out.push(g); }
    } catch (e) { /* no 3D scene */ }
    return out;
  }
  const DRAWN = new Set(), SWEEP_MS = 2000;
  let sweepT = 0;
  function sweep(now = Date.now()) {
    sweepT = 0;
    let again = false, n = 0;
    for (const el of DRAWN) {
      if (el.isConnected) { el._cfGone = 0; continue; }
      if (!el._cfGone) { el._cfGone = now; again = true; }
      else if (now - el._cfGone >= SWEEP_MS) { DRAWN.delete(el); el._cfGone = 0; release(el); n++; }
      else again = true;
    }
    // (while any figure is remembered: a div can leave the page with no figure drawn after it and no page change
    // the dashboard sees - a tab's pane replaced - and stayed until the next of either)
    if (again || DRAWN.size) sweepSoon();
    return n;
  }
  function sweepSoon() {
    if (sweepT) return;
    sweepT = setTimeout(sweep, SWEEP_MS + 50);
    if (sweepT && sweepT.unref) sweepT.unref();      // (node, the tests: a waiting sweep keeps no process running)
  }
  function followWidth(P) {
    if (!P || P._celerisFollow || typeof ResizeObserver !== 'function') return P;
    P._celerisFollow = true;
    const ro = new ResizeObserver(es => es.forEach(e => {
      const gd = e.target, w = Math.round(e.contentRect.width), fl = gd._fullLayout;
      if (!gd.isConnected) { ro.unobserve(gd); gd._cfWatched = false; return; }
      if (!w || !fl || Math.abs(w - fl.width) < 2) return;
      clearTimeout(gd._cfT);
      gd._cfT = setTimeout(() => { if (gd.isConnected && gd._fullLayout) Promise.resolve(P.Plots.resize(gd)).catch(() => {}); }, 120);
    }));
    for (const k of ['newPlot', 'react']) {
      const f = P[k];
      P[k] = function (gd, ...rest) {
        const obj = rest[0] && typeof rest[0] === 'object' && !Array.isArray(rest[0]) ? rest[0] : null;
        const cfg = rest.length >= 3 ? rest[2] : (obj ? obj.config : null);
        const lay = rest.length >= 2 ? rest[1] : (obj ? obj.layout : null);
        const out = f.call(this, gd, ...rest);
        const el = typeof gd === 'string' ? document.getElementById(gd) : gd;
        if (el && typeof el === 'object') { DRAWN.add(el); el._cfGone = 0; sweepSoon(); }
        if (el && cfg && cfg.responsive && !el._cfWatched) { el._cfWatched = true; ro.observe(el); }
        // a responsive plot draws into a container of height 100 %: a div whose height comes from its content (a grid
        // cell, a card with a min-height) then took its min-height and cut the figure's foot (the micrograph panel's
        // plots were 120 px of 200). A div marked data-fit-height (opt-in: other pages' plots sit in wrappers of fixed
        // height) is never shorter than the height the layout asks for; release() undoes it.
        if (el && el.dataset && 'fitHeight' in el.dataset && cfg && cfg.responsive && lay && +lay.height > 0) {
          const cs = getComputedStyle(el), frame = cs.boxSizing === 'border-box'      // (min-height counts a border-box's frame)
            ? ['borderTopWidth', 'borderBottomWidth', 'paddingTop', 'paddingBottom'].reduce((a, k) => a + (parseFloat(cs[k]) || 0), 0) : 0;
          el.style.minHeight = Math.ceil(+lay.height + frame) + 'px';
          Promise.resolve(out).then(() => {      // (Plotly may draw a pixel or two taller than asked)
            const fh = el._fullLayout && el._fullLayout.height;
            if (fh > +lay.height) el.style.minHeight = Math.ceil(fh + frame) + 'px';
          }).catch(() => {});
        }
        if (el) Promise.resolve(out).then(() => nameFigure(el, lay)).catch(() => {});
        return out;
      };
    }
    P._celerisRelease = gd => {
      DRAWN.delete(gd);
      clearTimeout(gd._cfT); ro.unobserve(gd); gd._cfWatched = false;
      // (a scattergl figure's WebGL contexts: purge frees their objects and keeps the contexts until the garbage
      // collector finds the canvases - a browser holds about 16, the 3D view's among them)
      // Only the contexts Plotly holds (heldContexts): asking a canvas for one makes it where there is none - the
      // pick canvas of a scattergl figure has none - and a context made at the browser's limit takes a shown 3D
      // view's away
      const gls = heldContexts(gd);
      try { P.purge(gd); } catch (e) { /* nothing drawn */ }
      for (const g of gls) { try { const x = g.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); } catch (e) { /* gone */ } }
      gd.style.minHeight = '';
    };
    return P;
  }
  // a plot's div given back for other content (a note in place of the plot): the figure purged, no longer followed by
  // the ResizeObserver (which would draw the old figure again over it) and its min-height dropped
  function release(gd) {
    if (!gd) return gd;
    const P = window.Plotly;
    if (P && P._celerisRelease) P._celerisRelease(gd);
    else { try { if (P) P.purge(gd); } catch (e) { /* nothing drawn */ } gd.style.minHeight = ''; }
    return gd;
  }
  function plotly() {
    if (window.Plotly) return Promise.resolve(followWidth(window.Plotly));
    if (!loading) loading = new Promise((ok, bad) => {
      const s = document.createElement('script');
      s.src = '/web/plotly.js';
      s.onload = () => ok(followWidth(window.Plotly));
      s.onerror = () => bad(new Error('Plotly could not be loaded'));
      document.head.appendChild(s);
    });
    return loading;
  }
  const DASH = {'--': 'dash', 'dashed': 'dash', ':': 'dot', 'dotted': 'dot', '-.': 'dashdot', 'dashdot': 'dashdot'};
  // (x and + are strokes in matplotlib: Plotly's "x" and "cross" are filled shapes, matplotlib's X and P)
  const SYMBOL = {'o': 'circle', 's': 'square', '^': 'triangle-up', 'v': 'triangle-down', '<': 'triangle-left', '>': 'triangle-right',
                  'D': 'diamond', 'd': 'diamond-tall', 'x': 'x-thin-open', '+': 'cross-thin-open', 'X': 'x', 'P': 'cross', '*': 'star', '.': 'circle'};
  const STROKE = {'x': 1, '+': 1};
  const symbolOf = (m, open) => { const s = SYMBOL[m] || 'circle'; return open && !s.endsWith('-open') ? s + '-open' : s; };
  const STEP = {pre: 'vh', post: 'hv', mid: 'hvh'};
  // a limit across the panel (axvline / axhline): which axis it stands on, 'x' / 'y'. Figures saved before figjson said
  // so (version 1) hold it as a two-point line from 0 to 1 on the other side.
  function limitOf(l, version) {
    if (l.yfrac) return 'x';
    if (l.xfrac) return 'y';
    if (version >= 2 || !l.x || l.x.length !== 2 || l.y.length !== 2) return null;
    if (l.y[0] === 0 && l.y[1] === 1 && l.x[0] === l.x[1] && l.x[0] != null) return 'x';
    if (l.x[0] === 0 && l.x[1] === 1 && l.y[0] === l.y[1] && l.y[0] != null) return 'y';
    return null;
  }
  // a number as read in a hover box: whole numbers with thousands separators, others with four figures. (One formatter
  // for the page: toLocaleString per point made a formatter each time - 5.5 us against 0.19 us; a Modes3D page's
  // heatmaps froze the page 3.3 s at every visit)
  const WHOLE = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
  function num(v) {
    if (v == null || !isFinite(v)) return 'not measured';
    const a = Math.abs(v);
    if (a >= 1e7 || (a > 0 && a < 1e-4)) return v.toExponential(3).replace(/\.?0+e/, 'e').replace('e+', 'e');
    if (a >= 1000 || Number.isInteger(v)) return WHOLE.format(Math.round(v));
    return String(+v.toPrecision(4));
  }
  // an axis for hover: its name and unit from its label ("resolution (Å)"), and how a position reads on it. An axis of
  // spatial frequency or Fourier shells labelled in Å (tick position x tick label = one constant) reads in Å; named
  // ticks (classes, movies) read as their name.
  const UNITS = /^(deg|degrees|nm|um|s|min|h|px|kT|mrad|rad|kDa|Da|nats|MB|GB|e\/Å²)$/;
  function reader(label, ticks) {
    const m = /^(.*?)\s*[(\[]([^()\[\]]+)[)\]]\s*$/.exec(label || ''), isUnit = m && (UNITS.test(m[2]) || (m[2].length <= 8 && /^\S*[Å°%²µ]\S*$/.test(m[2])));
    const name = (isUnit ? m[1] : label || '').trim(), unit = isUnit ? m[2] : '';      // ("(relative)" is a note, not a unit)
    const v = (ticks && ticks.v) || [], t = (ticks && ticks.text) || [];
    const pair = v.map((q, i) => [q, t[i]]).filter(q => q[1] != null && String(q[1]).trim() !== '');
    const n = pair.map(([q, x]) => [q, Number(String(x).replace(/[−–]/g, '-').replace(/,/g, ''))]);
    const inv = n.filter(([q, x]) => q > 0 && x > 0), k = inv.map(([q, x]) => q * x);
    // (few ticks: only an axis of 1/Å, position x label = 1)
    // (two ticks of shells labelled in Å: position x label = the box, one constant)
    const one = inv.length > 0 && k.every(x => Math.abs(x - 1) < 0.03) && inv.some(([q, x]) => Math.abs(x - q) > 0.1)
      || inv.length === 2 && unit === 'Å' && Math.max(...k) / Math.min(...k) < 1.03 && inv.every(([q, x]) => Math.abs(x - q) > 0.1 * Math.max(q, x));
    const recip = one && n.every(([q, x]) => isFinite(x) || q <= 0) || inv.length >= 3 && n.every(([q, x]) => isFinite(x) || q <= 0) && Math.max(...k) / Math.min(...k) < 1.03
      && Math.max(...inv.map(q => q[1])) > 1.01 * Math.min(...inv.map(q => q[1]));
    const K = recip ? k.slice().sort((a, b) => a - b)[k.length >> 1] : 0;
    // (an axis of 1/d² labelled in Å, a Guinier plot: position x label² = one constant - reads in Å, not as 1/d²)
    const k2 = inv.map(([q, x]) => q * x * x);
    const inA = unit === 'Å' || /\(Å\)/.test(label || '');      // ("resolution (Å), on a 1/d² axis": the unit before a note)
    const said = inA && /on a 1\/d² axis/.test(label || '');      // (the label names the axis: no ticks needed, q = 1/d²)
    const sq = !recip && inv.length >= 2 && inA && n.every(([q, x]) => isFinite(x) || q <= 0)
      && Math.max(...k2) / Math.min(...k2) < 1.03 && inv.some(([q, x]) => Math.abs(x - q) > 0.1 * Math.max(q, x));
    const K2 = said ? 1 : sq ? k2.slice().sort((a, b) => a - b)[k2.length >> 1] : 0;
    const named = !recip && pair.length && n.some(q => !isFinite(q[1])) && !/[⁰¹²³⁴⁵⁶⁷⁸⁹]|10\^/.test(pair.map(q => q[1]).join(''));
    return {name: sq || said ? String(label).replace(/\s*\(Å\).*$/, '').trim() : name, unit: sq || said ? 'Å' : unit, recip: recip || sq || said, read(q) {
      if (said) return q > 0 ? num(Math.sqrt(K2 / q)) + ' Å' : '∞';
      if (recip) return q > 0 ? num(K / q) + (unit ? ' ' + unit : '') : '∞';
      if (sq) return q > 0 ? num(Math.sqrt(K2 / q)) + ' Å' : '∞';
      if (named) { const hit = pair.find(x => Math.abs(x[0] - q) < 0.26); if (hit) return String(hit[1]); }
      return num(q) + (unit ? (/^[%°]/.test(unit) ? '' : ' ') + unit : '');
    }};
  }
  const say = (r, v, other) => ((r.name ? r.name + ' ' : other ? other + ' ' : '') + r.read(v));
  const KEY = {line: '━━', '--': '╍╍', ':': '┅┅', '-.': '╍╍', marker: '●', area: '■', s: '■', '^': '▲', v: '▼', D: '◆', d: '◆', x: '×', X: '✖', '+': '+', P: '✚', '*': '★', '<': '◀', '>': '▶'};
  const keyOf = it => (it.kind === 'marker' ? KEY[it.marker] || KEY.marker : it.kind === 'area' ? KEY.area : KEY[it.dash] || KEY.line);
  const px = pt => pt * 96 / 72;                       // matplotlib points -> CSS pixels

  // matplotlib placed the tick labels for the figure's own size; drawn smaller (a card of a board, a narrow page) the
  // text stays at reading size and neighbours ran into each other (Polish's 1/resolution axis: "30" over "15"). Ticks
  // are kept from the axis' start only where a label stands 2 px clear of the last one kept. A label's box as the
  // browser measures it: 0.62 em a character + 0.5 em across ("30" at 9.7 px: 17 px wide), 1.35 em along a vertical
  // axis; len = the axis' length in px, fpx the tick labels' size.
  const em = l => [...l].reduce((w, c) => w + (/[a-z ]/.test(c) ? 0.52 : 0.62), 0);      // (letters are narrower than digits)
  function thinTicks(ticks, lim, scaleT, len, horiz, fpx) {
    if (!ticks || !Array.isArray(ticks.v) || ticks.v.length < 2 || !(len > 0) || !lim) return ticks;
    const f = v => scaleT === 'log' ? Math.log10(Math.max(v, 1e-30)) : v;
    const a = f(lim[0]), b = f(lim[1]);
    if (!isFinite(a) || !isFinite(b) || a === b) return ticks;
    const at = ticks.v.map(v => (f(v) - a) / (b - a) * len);
    const ext = i => horiz ? fpx * (Math.max(0.62, ...String((ticks.text || [])[i] ?? '').split('\n').map(em)) + 0.5) : 1.35 * fpx;
    const order = ticks.v.map((_, i) => i).filter(i => at[i] >= -0.5 && at[i] <= len + 0.5).sort((i, k) => at[i] - at[k]);
    const keep = [];
    for (const i of order) {
      const last = keep[keep.length - 1];
      if (last === undefined || at[i] - at[last] >= (ext(i) + ext(last)) / 2 + 2) keep.push(i);
    }
    if (keep.length === order.length) return ticks;
    keep.sort((i, k) => i - k);
    return {v: keep.map(i => ticks.v[i]), text: keep.map(i => (ticks.text || [])[i])};
  }
  // the figure's own text lines (its title, a subtitle) and the panels' titles kept at reading size in a figure drawn
  // smaller than saved: the lines stacked so none runs into the next, and the panels moved down (a margin over them)
  // by what the last line needs (Import's beam-tilt figure in a 420 px card: its subtitle over the first panel's title)
  function roomForTitles(figTexts, titles, layout, width) {
    if (!figTexts.length || !titles.length) return;
    const H = layout.height, lines = a => String(a.text).split('<br>');
    const span = a => [a.x * width, a.x * width + 0.6 * a.font.size * Math.max(...lines(a).map(l => l.replace(/<[^>]*>/g, '').length))];
    let cursor = 0;
    const placed = figTexts.slice().sort((p, q) => q.y - p.y).map(a => {
      const nat = (1 - a.y) * H, top = Math.max(nat, cursor);
      cursor = top + lines(a).length * a.font.size * 1.25;
      return {a, shift: top - nat, bottom: cursor, span: span(a)};
    });
    let extra = 0;
    for (const t of titles) {
      const top = (1 - t.y) * H - (t.yshift || 0) - t.font.size * 1.3, s = span(t);
      for (const p of placed) if (Math.min(s[1], p.span[1]) > Math.max(s[0], p.span[0])) extra = Math.max(extra, p.bottom + 2 - top);
    }
    extra = Math.ceil(extra);
    if (extra <= 0 && placed.every(p => !p.shift)) return;
    extra = Math.max(0, extra);
    placed.forEach(p => { p.a.yshift = extra - p.shift; });
    layout.margin = Object.assign({}, layout.margin, {t: (layout.margin.t || 0) + extra});
    layout.height = H + extra;
  }
  // opts.minFont: no text smaller (px; a figure drawn small, e.g. beside the map viewer); opts.noTitles: without the
  // figure's own title lines (the card says what it is)
  function build(spec, theme, width, opts = {}) {
    // geo: the figure's size follows the width; scale: text, lines and markers too, but no larger than
    // opts.maxFontScale (a panel of a board drawn on its own card's width would get 18 px tick labels)
    const geo = width / (spec.width * 96);
    const scale = opts.maxFontScale ? Math.min(geo, opts.maxFontScale) : geo;
    const F = v => Math.max(opts.minFont || 0, v);
    const traces = [], ann = [], images = [], shapes = [];
    const layout = {
      width, height: Math.round(spec.height * 96 * geo), margin: {l: 0, r: 0, t: 0, b: 0},
      paper_bgcolor: theme.surface, plot_bgcolor: theme.surface, showlegend: false, hovermode: 'closest',
      font: {family: theme.font, size: F(Math.max(9, 11 * scale)), color: theme.ink2},
      hoverlabel: {bgcolor: theme.well, bordercolor: theme.line, font: {color: theme.ink, family: theme.font}},
      dragmode: 'zoom',
    };
    (opts.noTitles ? [] : spec.texts || []).forEach(t => ann.push({
      text: /^(bold|semibold|[6-9]00)$/.test(t.weight || '') ? '<b>' + esc(t.text).replace(/\n/g, '<br>') + '</b>' : esc(t.text).replace(/\n/g, '<br>'),
      xref: 'paper', yref: 'paper', x: t.x, y: t.y, xanchor: 'left',
      yanchor: 'top', showarrow: false, align: 'left',
      font: {size: F(px(t.size) * scale), color: t.color || theme.ink, family: theme.font},
    }));
    const figTexts = ann.slice(), titles = [];
    spec.panels.forEach((p, i) => {
      if (p.error || !p.pos) return;
      if (p.raster) {                                   // a picture of the panel (projections, meshes, colour bars)
        images.push({source: p.raster, xref: 'paper', yref: 'paper', x: p.pos[0], y: p.pos[3], sizex: p.pos[2] - p.pos[0],
          sizey: p.pos[3] - p.pos[1], sizing: 'stretch', layer: 'above', xanchor: 'left', yanchor: 'top'});
        return;
      }
      const n = i + 1, ya = 'yaxis' + (n > 1 ? n : ''), yr = 'y' + (n > 1 ? n : '');
      const host = p.twin != null && spec.panels[p.twin] && !spec.panels[p.twin].raster ? p.twin + 1 : 0;   // twinx: its x axis
      const xn = host || n, xa = 'xaxis' + (xn > 1 ? xn : ''), xr = 'x' + (xn > 1 ? xn : '');
      const hasData = p.lines.length + p.scatter.length + p.bars.length + p.fills.length + p.segments.length + p.images.length;
      // a picture (micrograph, projection: square pixels, no axes) - not a heatmap stretched to its panel with its
      // axes (aspect auto: frame weights over frame x resolution), which keeps its axes and fills the panel
      // (figures saved before figjson recorded the aspect: an image panel with labelled axes is such a heatmap)
      const stretched = stretchedOf(p);
      // frames: unfilled rectangles (outline in figjson), and in older figure files any rectangle on a picture
      // (a frame round a particle image was drawn as a solid blue square)
      const frame = b => b.outline || (p.images.length && !p.lines.length && !p.scatter.length);
      const nBars = p.bars.filter(b => !frame(b)).length;
      const onlyImage = p.images.length && !(p.lines.length + p.scatter.length + nBars) && !stretched;
      const axis = (lim, scaleT, label, ticks, dom, other, horiz) => {
        ticks = thinTicks(ticks, lim, scaleT, (dom[1] - dom[0]) * (horiz ? width : layout.height), horiz, F(Math.max(8, 10 * scale)));
        const a = {domain: dom, anchor: other, range: scaleT === 'log' ? lim.map(v => Math.log10(Math.max(v, 1e-30))) : lim,
                   type: scaleT === 'log' ? 'log' : 'linear', showgrid: false, zeroline: false,
                   linecolor: theme.axis, tickcolor: theme.ink3, ticks: 'outside', ticklen: 3,
                   tickfont: {color: theme.ink2, size: F(Math.max(8, 10 * scale))},
                   title: label ? {text: esc(label), font: {color: theme.ink2, size: F(Math.max(9, 11 * scale))}, standoff: 4} : undefined,
                   showline: true, automargin: false, fixedrange: false};
        if (ticks) { a.tickvals = ticks.v; a.ticktext = ticks.text.map(t => esc(t).replace(/\n/g, '<br>')); }
        if (p.frame_off) a.showline = false;
        if (!p.axis_on || onlyImage) Object.assign(a, {visible: false});
        return a;
      };
      if (!host) layout[xa] = axis(p.xlim, p.xscale, p.xlabel, p.xticks, [p.pos[0], p.pos[2]], yr, true);
      layout[ya] = axis(p.ylim, p.yscale, p.ylabel, p.yticks, [p.pos[1], p.pos[3]], xr, false);
      if (host) Object.assign(layout[ya], {overlaying: 'y' + (host > 1 ? host : ''), domain: undefined});
      if (p.yside === 'right') layout[ya].side = 'right';
      if (p.xaxis_off && !host) layout[xa].visible = false;
      if (p.grid_y) Object.assign(layout[ya], {showgrid: true, gridcolor: theme.grid});
      if (onlyImage) { layout[ya].scaleanchor = xr; layout[ya].constrain = 'domain'; layout[xa].constrain = 'domain'; }
      if (onlyImage && p.axis_on && p.ylabel) ann.push({text: esc(p.ylabel), textangle: -90, xref: 'paper', yref: 'paper',
        x: p.pos[0], y: (p.pos[1] + p.pos[3]) / 2, xanchor: 'right', yanchor: 'middle', xshift: -3, showarrow: false,
        font: {size: F(Math.max(9, 11 * scale)), color: theme.ink2}});     // (a picture's axes are hidden: its row label)
      if (onlyImage && p.axis_on && p.xlabel) ann.push({text: esc(p.xlabel), xref: 'paper', yref: 'paper',
        x: (p.pos[0] + p.pos[2]) / 2, y: p.pos[1], xanchor: 'center', yanchor: 'top', yshift: -3, showarrow: false,
        font: {size: F(Math.max(9, 11 * scale)), color: theme.ink2}});
      if (p.title) ann.push({text: '<b>' + esc(p.title).replace(/\n/g, '<br>') + '</b>', xref: 'paper', yref: 'paper', x: p.pos[0],
        y: p.pos[3], xanchor: 'left', yanchor: 'bottom', showarrow: false, yshift: 4,
        font: {size: F(Math.max(10, 13.5 * scale)), color: theme.ink}});
      if (p.title) titles.push(ann[ann.length - 1]);
      // the panel's notes (also on a panel with nothing else: Import's "no beam shifts" was lost)
      const texts = () => (p.texts || []).forEach(t => {
        const fr = t.ref === 'axes', lg = (v, s) => (s === 'log' ? Math.log10(v) : v);      // (an annotation on a logarithmic axis: the exponent)
        if (!fr && ((host ? spec.panels[p.twin] : p).xscale === 'log' && !(t.x > 0) || p.yscale === 'log' && !(t.y > 0))) return;
        ann.push({text: esc(t.text).replace(/\n/g, '<br>'), showarrow: false,
          xref: fr ? 'paper' : xr, yref: fr ? 'paper' : yr,
          x: fr ? p.pos[0] + (p.pos[2] - p.pos[0]) * t.x : lg(t.x, (host ? spec.panels[p.twin] : p).xscale), y: fr ? p.pos[1] + (p.pos[3] - p.pos[1]) * t.y : lg(t.y, p.yscale),
          xanchor: {left: 'left', right: 'right', center: 'center'}[t.ha] || 'left',
          yanchor: {top: 'top', bottom: 'bottom', center: 'middle', baseline: 'bottom', center_baseline: 'middle'}[t.va] || 'middle',
          align: t.ha === 'right' ? 'right' : 'left', ...(t.rotation ? {textangle: -t.rotation} : {}),
          ...(t.dx || t.dy ? {xshift: px(t.dx || 0) * scale, yshift: px(t.dy || 0) * scale} : {}),
          font: {size: F(Math.max(8, px(t.size) * scale)), color: t.color || theme.ink2}});
      });
      if (!hasData) { texts(); return; }
      const common = {xaxis: xr, yaxis: yr, legendgroup: 'p' + n};
      p.fills.forEach(f => traces.push(Object.assign({type: 'scatter', mode: 'lines', x: f.x, y: f.y, fill: 'toself',
        fillcolor: rgba(f.color, f.alpha == null ? 0.3 : f.alpha), line: {width: 0}, hoverinfo: 'skip',
        name: f.label || ''}, common)));
      p.bars.filter(frame).forEach(b => shapes.push({type: 'rect', xref: xr, yref: yr, x0: b.x, x1: b.x + b.w, y0: b.y, y1: b.y + b.h,
        line: {color: b.color || theme.ink2, width: Math.max(1, px(b.lw || 1) * scale)}, fillcolor: 'rgba(0,0,0,0)', layer: 'above'}));
      // spans (axvspan / axhspan: one side in panel fractions) as shapes under the data; a lone rectangle 0-1 high behind
      // lines in a figure saved before figjson marked spans is one too (Subtract's shaded band was an opaque block)
      const span = b => b.yfrac || b.xfrac || (!('alpha' in b) && p.bars.length === 1 && p.lines.length && b.y === 0 && b.h === 1 && !b.horiz);
      p.bars.filter(b => !frame(b) && span(b)).forEach(b => shapes.push({type: 'rect', layer: 'below', line: {width: 0},
        xref: b.xfrac ? xr + ' domain' : xr, yref: b.xfrac ? yr : yr + ' domain', x0: b.x, x1: b.x + b.w, y0: b.y, y1: b.y + b.h,
        fillcolor: rgba(b.color, b.alpha ?? 0.3)}));
      const host_ = host ? spec.panels[p.twin] : p, rx = reader(host_.xlabel, host_.xticks), ry = reader(p.ylabel, p.yticks);
      const at = (x, y) => esc(say(rx, x)) + '<br>' + esc(say(ry, y));
      const hover = (xs, ys, label, more, says) => ({customdata: Array.from(xs, (x, i) => says && says[i] != null ? esc(says[i]) : at(x, ys[i]) + (more ? more(i) : '')),
        hovertemplate: (label ? '<b>' + esc(label) + '</b><br>' : '') + '%{customdata}<extra></extra>'});
      const limits = p.lines.filter(l => limitOf(l, spec.version || 1));
      limits.forEach(l => {
        const on = limitOf(l, spec.version || 1), pos = on === 'x' ? l.x : l.y, along = on === 'x' ? l.y : l.x;
        shapes.push({type: 'line', layer: 'above', opacity: l.alpha == null ? 1 : l.alpha,
          xref: on === 'x' ? xr : xr + ' domain', yref: on === 'x' ? yr + ' domain' : yr,
          x0: on === 'x' ? pos[0] : along[0], x1: on === 'x' ? pos[0] : along[along.length - 1],
          y0: on === 'x' ? along[0] : pos[0], y1: on === 'x' ? along[along.length - 1] : pos[0],
          line: {color: l.color, width: Math.max(0.5, px(l.width) * scale), dash: DASH[l.dash] || 'solid'}});
        // (a shape has no hover: unseen points along it say its value)
        const lim = on === 'x' ? p.ylim : host_.xlim, lg = (on === 'x' ? p.yscale : host_.xscale) === 'log' && lim[0] > 0 && lim[1] > 0;
        const run = Array.from({length: 41}, (_, k) => lg ? lim[0] * Math.pow(lim[1] / lim[0], k / 40) : lim[0] + (lim[1] - lim[0]) * k / 40);
        const same = run.map(() => pos[0]);
        traces.push(Object.assign({type: 'scatter', mode: 'markers', x: on === 'x' ? same : run, y: on === 'x' ? run : same,
          marker: {opacity: 0, size: 8}, hovertemplate: (l.label ? '<b>' + esc(l.label) + '</b><br>' : '')
            + esc(say(on === 'x' ? rx : ry, pos[0])) + '<extra></extra>'}, common));
      });
      const filled = p.bars.filter(b => !frame(b) && !span(b));
      if (filled.length) {
        const byColor = {};
        filled.forEach(b => { const k = (b.horiz ? 'h' : 'v') + b.color + '/' + (b.alpha ?? 1) + '/' + (b.edge || '') + (b.hatch ? '#' : ''); (byColor[k] = byColor[k] || []).push(b); });
        // a histogram's bar reads as its range, any other bar as its name or position
        const bins = bs => bs.length > 2 && bs.every((b, i) => !i || Math.abs(b.x - bs[i - 1].x - bs[i - 1].w) < 1e-3 * Math.abs(b.w || 1));
        const rng = (r, a, b) => r.recip ? say(r, (a + b) / 2) : (r.name ? r.name + ' ' : '') + num(a) + ' to ' + r.read(b);
        Object.values(byColor).forEach(bs => traces.push(Object.assign(bs[0].horiz ? {type: 'bar', orientation: 'h',   // barh: the value is the width
          y: bs.map(b => b.y + b.h / 2), x: bs.map(b => b.w), base: bs.map(b => b.x), width: bs.map(b => Math.abs(b.h)),
          customdata: bs.map(b => esc(say(ry, b.y + b.h / 2)) + '<br>' + esc(say(rx, b.w))), hovertemplate: '%{customdata}<extra></extra>'} : {type: 'bar',
          x: bs.map(b => b.x + b.w / 2), y: bs.map(b => b.h), base: bs.map(b => b.y), width: bs.map(b => Math.abs(b.w)),
          customdata: bs.map((b, i, all) => esc(bins(all) ? rng(rx, b.x, b.x + b.w) : say(rx, b.x + b.w / 2)) + '<br>' + esc(say(ry, b.h))), hovertemplate: '%{customdata}<extra></extra>'},
          {marker: bs[0].edge ? {color: rgba(bs[0].color, bs[0].alpha ?? 1), line: {color: bs[0].edge, width: Math.max(1, px(bs[0].elw || 1) * scale)},
              ...(bs[0].hatch ? {pattern: {shape: '/', fgcolor: bs[0].edge, bgcolor: 'rgba(0,0,0,0)', size: 7, solidity: 0.2}} : {})}
            : {color: bs[0].color, opacity: bs[0].alpha ?? 1, line: {width: 0}}}, common)));
        layout.barmode = 'overlay';
      }
      p.segments.forEach(sg => traces.push(Object.assign({type: 'scattergl', mode: 'lines', x: sg.x, y: sg.y,
        line: {color: sg.color, width: px(sg.width) * scale, dash: DASH[sg.dash] || 'solid'}, opacity: sg.alpha == null ? 1 : sg.alpha,
        hoverinfo: 'skip'}, common)));
      p.lines.filter(l => !limits.includes(l)).forEach(l => {
        const hasMarker = l.marker && l.marker !== 'None' && l.marker !== '' && l.marker !== ' ';
        const hasLine = l.dash !== 'None' && l.dash !== '' && l.width > 0;
        const mode = [hasLine ? 'lines' : '', hasMarker ? 'markers' : ''].filter(Boolean).join('+') || 'lines';
        traces.push(Object.assign({type: l.x.length > 3000 ? 'scattergl' : 'scatter', mode, x: l.x, y: l.y,
          name: l.label || '', opacity: l.alpha == null ? 1 : l.alpha,
          line: {color: l.color, width: Math.max(0.5, px(l.width) * scale), dash: DASH[l.dash] || 'solid', ...(l.step ? {shape: STEP[l.step] || 'hv'} : {})},
          marker: {color: l.color, size: Math.max(3, px(l.size) * scale), symbol: symbolOf(l.marker, l.open),
            ...(l.open ? {color: l.edge || l.color, line: {color: l.edge || l.color, width: Math.max(1, px(l.ew || 1) * scale)}} : STROKE[l.marker] ? {line: {color: l.color, width: Math.max(1, 1.4 * scale)}} : {})},
          ...hover(l.x, l.y, l.label, null, l.says)}, common));     // (says: the point's own words - an off-scale mark's value)
      });
      p.scatter.forEach(sc => {
        const per = sc.colors.length > 1, dia = s => Math.max(2, Math.sqrt(s || 9) * px(1) * scale);
        const col = per ? sc.colors : sc.colors[0];
        traces.push(Object.assign({type: sc.x.length > 2000 ? 'scattergl' : 'scatter', mode: 'markers', x: sc.x, y: sc.y,
          name: sc.label || '', marker: {color: col, opacity: sc.alpha == null ? 1 : sc.alpha, symbol: symbolOf(sc.marker, sc.open),
            ...(sc.open ? {line: {color: col, width: Math.max(1, px(sc.ew || 1) * scale)}}
              : sc.edge ? {line: {color: sc.edge, width: Math.max(0.5, px(sc.ew || 1) * scale)}} : {}),
            size: sc.sizes.length > 1 ? sc.sizes.map(dia) : dia(sc.sizes[0])},
          ...hover(sc.x, sc.y, sc.label, sc.values ? i => '<br>colour value ' + num(sc.values[i]) : null)}, common));
      });
      p.images.forEach(im => {
        const [l, r, b, t] = im.extent;
        const yTop = p.ylim[1] >= p.ylim[0] ? Math.max(t, b) : Math.min(t, b);   // the value at the visual top
        images.push({source: im.src, xref: xr, yref: yr, x: Math.min(l, r), y: yTop, sizex: Math.abs(r - l), sizey: Math.abs(t - b),
          sizing: 'stretch', layer: onlyImage && !p.segments.length && !p.fills.length ? 'above' : 'below', xanchor: 'left', yanchor: 'top'});
        if (im.z) {                                       // small heatmaps: the values for hover
          const h = im.z.length, w = im.z[0].length;
          const xs = Array.from({length: w}, (_, k) => l + (k + 0.5) * (r - l) / w);
          const ys = Array.from({length: h}, (_, k) => (im.origin === 'lower' ? b + (k + 0.5) * (t - b) / h : t - (k + 0.5) * (t - b) / h));
          traces.push(Object.assign({type: 'heatmap', x: xs, y: ys, z: im.z, opacity: 0, showscale: false,
            customdata: im.z.map((row, j) => row.map((z, k) => at(xs[k], ys[j]) + '<br>value ' + num(z))),
            hovertemplate: '%{customdata}<extra></extra>'}, common));
        }
      });
      if (p.legend && p.legend.items && p.legend.items.length) {     // the legend where matplotlib put it
        const L = p.legend;
        const rows = (L.title ? [`<span style="color:${theme.ink3}">${esc(L.title)}</span>`] : [])
          .concat(L.items.map(it => `<span style="color:${it.color || theme.ink2}">${keyOf(it)}</span> ${esc(it.label)}`));
        ann.push({text: rows.join('<br>'), xref: 'paper', yref: 'paper', x: L.box[0], y: L.box[3], xanchor: 'left',
          yanchor: 'top', showarrow: false, align: 'left', font: {size: F(Math.max(8, 11 * scale)), color: theme.ink2}});
      }
      texts();
    });
    if (!layout.xaxis) layout.xaxis = {visible: false};      // a picture-only first panel: no default axes
    if (!layout.yaxis) layout.yaxis = {visible: false};
    roomForTitles(figTexts, titles, layout, width);
    layout.annotations = ann;
    layout.images = images;
    layout.shapes = shapes;
    return {traces, layout};
  }
  function esc(s) { return String(s).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c])); }
  function rgba(hex, a) {
    if (!hex) return `rgba(128,128,128,${a})`;
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
  }
  // matplotlib mathtext in labels ($\\mathdefault{10^{-2}}$, $\\AA$) as plain text
  const SUP = {'0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻', '+': '⁺', '.': '·'};
  function mathtext(s) {
    return s.replace(/\$([^$]*)\$/g, (_, m) => m.replace(/\\mathdefault\{([^}]*)\}/g, '$1')
      .replace(/\^\{([^}]*)\}/g, (__, e) => [...e].map(c => SUP[c] || c).join('')).replace(/\^(\w)/g, (__, e) => SUP[e] || e)
      .replace(/\\AA/g, 'Å').replace(/\\times/g, '×').replace(/\\pm/g, '±').replace(/\\circ/g, '°').replace(/\\/g, '').replace(/[{}]/g, ''));
  }
  function plain(o) {
    if (typeof o === 'string') return o.includes('$') ? mathtext(o) : o;
    if (Array.isArray(o)) return o.map(plain);
    if (o && typeof o === 'object') { const r = {}; for (const k in o) r[k] = k === 'src' ? o[k] : plain(o[k]); return r; }
    return o;
  }
  // a figure is laid out for its card's width (its fonts and lines scale with it), so it is drawn again when the card's
  // width changes (window, rail, side panel): watched by one ResizeObserver, redrawn 150 ms after the last change
  const resized = typeof ResizeObserver === 'function' ? new ResizeObserver(es => es.forEach(e => {
    const d = e.target, w = Math.round(e.contentRect.width), c = d._cp;
    if (!c || !w || Math.abs(w - c.w) < 24) return;
    clearTimeout(c.t);
    c.t = setTimeout(() => { if (d.isConnected && d._cp === c) render(d, c.opts.relayout && w > 150 ? c.opts.relayout(Math.min(w, 900) / IN) : c.spec, c.theme, c.opts); else resized.unobserve(d); }, 150);
  })) : null;
  // opts.maxHeight: a tall figure (a grid of projections) drawn narrower so that it is no taller (px): a hero's figure
  // fits the window; without it no figure is drawn taller than the window less its head (a card in Results)
  // a small heatmap's PNG holds one pixel per cell, and the browser smooths a stretched picture across its cells (two
  // states drew as one gradient): it is enlarged here first by nearest-neighbour sampling, once per picture
  const blocky = new Map();
  function cells(src) {
    if (blocky.has(src)) return blocky.get(src);
    if (blocky.size > 200) blocky.clear();
    const pr = new Promise(res => {
      const img = new Image();
      img.onload = () => {
        const k = Math.max(1, Math.ceil(512 / Math.max(img.width, img.height, 1)));
        const c = document.createElement('canvas'); c.width = img.width * k; c.height = img.height * k;
        const g = c.getContext('2d'); g.imageSmoothingEnabled = false; g.drawImage(img, 0, 0, c.width, c.height);
        try { res(c.toDataURL('image/png')); } catch (e) { res(src); }
      };
      img.onerror = () => res(src);
      img.src = src;
    });
    blocky.set(src, pr);
    return pr;
  }
  // opts.noTitles: the band above every panel that held the figure's own title is taken off too (an angular
  // distribution in a card under the map had ~130 px of empty card above it)
  function cropTop(sp) {
    const ps = (sp.panels || []).filter(p => p.pos && !p.error);
    if (!ps.length || !(sp.height > 0)) return sp;
    const top = Math.max(...ps.map(p => p.pos[3])) + (ps.some(p => p.title) ? 0.32 : 0.12) / sp.height;   // inches: a panel title / a tick label
    if (top > 0.92) return sp;
    sp.height *= top;
    ps.forEach(p => { p.pos = [p.pos[0], p.pos[1] / top, p.pos[2], p.pos[3] / top]; });
    return sp;
  }
  async function render(div, spec, theme, opts = {}) {
    const P = await plotly();
    const sp = opts.noTitles ? cropTop(plain(spec)) : plain(spec);
    let width = Math.max(opts.minWidth ?? 320, div.clientWidth || 900);
    const mh = typeof opts.maxHeight === 'function' ? opts.maxHeight() : opts.maxHeight ?? Math.max(360, (window.innerHeight || 900) - 120);
    if (mh > 0 && sp.width > 0 && sp.height > 0 && width * sp.height / sp.width > mh)
      width = Math.max(opts.minWidth ?? 320, Math.floor(mh * sp.width / sp.height));
    await Promise.all((sp.panels || []).flatMap(p => (p.images || []).filter(im => im.z && im.src)
      .map(async im => { im.src = await cells(im.src); })));
    const {traces, layout} = build(sp, theme, width, opts);
    await P.react(div, traces, layout, {displaylogo: false, responsive: false, scrollZoom: false,
      modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d', 'toggleSpikelines'],
      toImageButtonOptions: {format: 'svg', filename: 'celeris_plot'}});
    div._cp = {spec, theme, opts, w: div.clientWidth};
    if (resized && !div._cpWatched) { div._cpWatched = true; resized.observe(div); }
    return div;
  }
  // ---- a figure of many panels as a board of cards: each plot its own card (its title the card's), pictures of one
  // row (central sections, projections) together, a colour bar with the panel it belongs to. A matplotlib figure of
  // eight panels drawn at the width of a page squeezed its titles into each other; as cards each panel is drawn at a
  // card's width with text at reading size, and the cards wrap with the page.
  // split(spec) -> [{title, spec, pictures}] or null (fewer than three cards: draw the figure whole)
  const IN = 96;
  // a picture: images and nothing drawn over them, not a heatmap stretched to its panel with its axes (aspect auto;
  // before figjson recorded the aspect: one with labelled axes). An axis title on a picture is a row / column label
  // ("along z" left of a gallery's first column: TomoClass3D, Class3D map views) - split those off as plots and the
  // gallery fell apart into cards of uneven sizes.
  const stretchedOf = p => p.aspect ? p.aspect === 'auto' : !!(p.axis_on && (p.xlabel || p.ylabel));
  function isPicture(p) {
    const bars = (p.bars || []).filter(b => !b.outline && (p.lines || []).length + (p.scatter || []).length).length;  // frames do not count
    return !!(p.images && p.images.length && !((p.lines || []).length + (p.scatter || []).length + bars) && !stretchedOf(p));
  }
  const gapOf = (a, b) => Math.max(0, a[0] - b[2], b[0] - a[2]) + Math.max(0, a[1] - b[3], b[1] - a[3]);
  const union = bs => [Math.min(...bs.map(b => b[0])), Math.min(...bs.map(b => b[1])), Math.max(...bs.map(b => b[2])), Math.max(...bs.map(b => b[3]))];
  function split(spec, opts = {}) {
    if (!spec || !Array.isArray(spec.panels) || words(spec).side.length) return null;      // labels beside the panels name the rows: whole
    const P = spec.panels, groups = [];
    P.forEach((p, i) => {
      if (p.error || !p.pos || p.raster || (p.twin != null && P[p.twin] && !P[p.twin].raster)) return;
      const has = (p.lines || []).length + (p.scatter || []).length + (p.bars || []).length + (p.fills || []).length
        + (p.segments || []).length + (p.images || []).length + (p.texts || []).length;
      if (!has && !p.title) return;
      const pic = isPicture(p);
      // pictures of one row (their heights overlapping by half) go together, as in the figure
      const row = pic && groups.find(g => g.pic && Math.min(g.box[3], p.pos[3]) - Math.max(g.box[1], p.pos[1]) > 0.5 * Math.min(g.box[3] - g.box[1], p.pos[3] - p.pos[1]));
      if (row) { row.idx.push(i); row.box = union([row.box, p.pos]); } else groups.push({idx: [i], box: p.pos.slice(), pic});
    });
    // rows of pictures in the same columns are one grid (Subtract: particle | model | result, a row per example)
    for (let a = 0; a < groups.length; a++) for (let b = a + 1; b < groups.length; b++) {
      const A = groups[a], B = groups[b];
      if (!A.pic || !B.pic || Math.abs(A.box[0] - B.box[0]) > 0.03 || Math.abs(A.box[2] - B.box[2]) > 0.03) continue;
      A.idx.push(...B.idx); A.box = union([A.box, B.box]); groups.splice(b, 1); b = a;
    }
    P.forEach((p, i) => {                       // twin axes with their host
      if (p.twin != null && P[p.twin] && !P[p.twin].raster && p.pos) { const g = groups.find(g => g.idx.includes(p.twin)); if (g) g.idx.push(i); }
    });
    P.forEach((p, i) => {                       // pictures of panels (colour bars, meshes): with the nearest card, else a card
      if (!p.raster || !p.pos) return;
      let best = null, d = Infinity;
      groups.forEach(g => { const e = gapOf(p.pos, g.box); if (e < d) { d = e; best = g; } });
      if (best && d < 0.1) { best.idx.push(i); best.box = union([best.box, p.pos]); } else groups.push({idx: [i], box: p.pos.slice(), pic: true});
    });
    if (groups.length < (opts.min || 3)) return null;
    return groups.map(g => {
      const ps = g.idx.map(i => P[i]), main = ps[0], one = !g.pic || g.idx.length === 1;
      const title = one ? main.title || '' : '';
      // room for the tick labels and axis titles around the panels (inches), as matplotlib had it outside them
      const lab = ps.some(p => !p.raster && p.axis_on && !isPicture(p));
      const right = ps.some(p => p.yside === 'right' || p.twin != null) ? 0.62 : 0.14;
      const m = lab ? {l: ps.some(p => p.ylabel) ? 0.62 : 0.45, b: ps.some(p => p.xlabel) ? 0.5 : 0.3, r: right, t: 0.12}
        : {l: ps.some(p => p.axis_on && p.ylabel) ? 0.3 : 0.04, b: ps.some(p => p.axis_on && p.xlabel) ? 0.3 : 0.04, r: 0.04,
           t: g.idx.length > 1 && ps.some(p => p.title) ? 0.45 : 0.04};          // (room for row / column labels)
      const legends = ps.filter(p => p.legend && p.legend.box).map(p => p.legend.box);
      const b = union([g.box, ...legends]);
      const W = spec.width, H = spec.height;
      // a plot (axes, no square pixels) takes a card's shape: laid out for the card's width in inches (inches = px / 96,
      // so text and margins stay at their sizes: scaled down from the figure's 8 in, the margins shrank and the tick
      // labels ran into the axis titles) and between 0.45 and 0.8 of it tall (a tall narrow histogram was 550 px)
      const inW = W * (b[2] - b[0]), inH = H * (b[3] - b[1]);
      const free = !g.pic && !ps.some(p => p.aspect === 'equal' || (p.images || []).length);
      const make = cardIn => {
        const Wn = free && cardIn > m.l + m.r + 1 ? cardIn : inW + m.l + m.r, kx = (Wn - m.l - m.r) / inW;
        const Hn = free ? Math.min(Math.max(inH + m.t + m.b, 0.45 * Wn), 0.8 * Wn) : inH + m.t + m.b;
        const k = Math.max(0.05, Hn - m.t - m.b) / inH;
        const fx = x => (m.l + (x - b[0]) * W * kx) / Wn, fy = y => (m.b + (y - b[1]) * H * k) / Hn;
        const map = new Map(g.idx.map((i, k) => [i, k]));
        const panels = ps.map(p => {
          const q = Object.assign({}, p, {pos: [fx(p.pos[0]), fy(p.pos[1]), fx(p.pos[2]), fy(p.pos[3])]});
          if (one && !p.raster) q.title = '';
          if (p.twin != null) q.twin = map.has(p.twin) ? map.get(p.twin) : null;
          if (p.legend && p.legend.box) q.legend = Object.assign({}, p.legend, {box: [fx(p.legend.box[0]), fy(p.legend.box[1]), fx(p.legend.box[2]), fy(p.legend.box[3])]});
          return q;
        });
        return {version: spec.version, width: Wn, height: Hn, texts: [], panels};
      };
      return {title, pictures: g.pic, free, make, spec: make(0)};
    });
  }
  // a figure's own texts by their place: above its panels (the title left out), below them, beside them (row labels)
  function words(spec) {
    const ps = (spec.panels || []).filter(p => p.pos && !p.error), hi = Math.max(...ps.map(p => p.pos[3])), lo = Math.min(...ps.map(p => p.pos[1]));
    const out = {sub: [], side: [], warn: []};
    (spec.texts || []).forEach(t => {
      if (t.size >= 12 && t.weight === 'bold') return;
      (/^(⚠|Note:)/.test(t.text) || t.y <= lo ? out.warn : t.y >= hi ? out.sub : out.side).push(String(t.text));
    });
    return out;
  }
  // board(div, spec, theme, opts) -> the cards drawn, or false when the figure is better drawn whole (render it)
  async function board(div, spec, theme, opts = {}) {
    const parts = split(spec, opts);
    if (!parts) return false;
    const esc2 = t => esc(plain(t));
    div.classList.add('pboard');
    // the figure's own words: its subtitle above the cards, its warnings and notes below them
    const {sub, warn} = words(spec);
    const row = (t, c) => t.length ? `<p class="pbtext ${c}">${t.map(x => esc2(x).replace(/\n/g, '<br>')).join('<br>')}</p>` : '';
    div.innerHTML = row(sub, 'muted') + parts.map((c, k) => `<figure class="pbc${c.spec.width / c.spec.height > 2.3 ? ' wide' : ''}${c.pictures ? ' pics' : ''}">`
      + `${c.title ? `<figcaption>${esc2(c.title).replace(/\n/g, '<br>')}</figcaption>` : ''}<div class="pbp" data-k="${k}"></div></figure>`).join('') + row(warn, 'pbwarn');
    const cap = typeof opts.cardHeight === 'function' ? opts.cardHeight() : opts.cardHeight || 420;
    await Promise.all(parts.map((c, k) => {
      const box = div.querySelector(`.pbp[data-k="${k}"]`), w = box.clientWidth;
      return render(box, c.free && w > 150 ? c.make(Math.min(w, 900) / IN) : c.spec, theme,
        {maxFontScale: 1.1, minFont: 9.5, maxHeight: cap, minWidth: 200, relayout: c.free ? c.make : null});
    }));
    return true;
  }
  // figure data of version 1 left out circles, step histograms and hatched bars: the figures that draw them, by name. The
  // saved picture has every mark, so the pages show that one (python -m celeris.redraw draws some of them again)
  const OLDMARKS = /(^|_)(latent|variance|multibody|gain_estimate|overlay|check|baited\w*|picks(_.*)?)$/;
  const lacksMarks = (spec, path) => !(spec.version >= 2) && OLDMARKS.test(String(path).split('/').pop().replace(/^j\d+_/, '').replace(/(\.plot\.json|\.png)$/, ''));
  window.CelerisPlots = {render, build, plotly, split, board, release, sweep, sweepSoon, heldContexts, drawn: () => DRAWN.size, limitOf, lacksMarks, words};
})();
