// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 2D plots on the "Select particles by their values" page (filtersel.py, valueplot_api.py): any two of a particle
// job's values against each other - a density (2D histogram, log counts) for many particles, points (WebGL) for
// fewer - with histograms on the margins. Box / lasso regions drawn on a plot add to or take from the selection
// (with the page's ranges: AND); two plots side by side are linked - the particles chosen on one are highlighted on
// the other. The server bins and tests the polygons: the browser never gets more than 50,000 points.
//   CelerisValuePlot.mount(el, {job, columns, n, api, theme, rules: () => [...], regions, invert, onChange})
//     -> {regions(), invert(), refresh(), setJob}
//   columns: /api/project/values' (name, label, categorical, levels, positive, ...); onChange(): the regions changed
(function () {
'use strict';
const STYLE = `
.vp { display: flex; flex-direction: column; gap: 10px; padding: 0 28px 14px; container-type: inline-size; }
.vp.flush { padding: 0; }
.vp [hidden], .vp[hidden] { display: none !important; }
.vp-bar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; font-size: 12.5px; color: var(--ink2); }
.vp-bar .seg button { padding: 4px 10px; font-size: 12.5px; }
.vp-bar .seg button.on.sub { color: var(--bad); }
.vp-bar label { display: inline-flex; gap: 5px; align-items: center; }
.vp-regs { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 12px; }
.vp-reg { display: inline-flex; gap: 6px; align-items: center; background: var(--well); border: 1px solid var(--line);
  border-radius: 14px; padding: 2px 4px 2px 10px; }
.vp-reg.add { border-color: color-mix(in srgb, var(--data) 55%, var(--line)); }
.vp-reg.sub { border-color: color-mix(in srgb, var(--bad) 60%, var(--line)); }
.vp-reg b { font-weight: 700; } .vp-reg.add b { color: var(--data); } .vp-reg.sub b { color: var(--bad); }
.vp-reg button { padding: 0 7px; border-radius: 10px; font-size: 12px; line-height: 18px; }
.vp-plots { display: grid; grid-template-columns: repeat(var(--vp-cols, 1), minmax(0, 1fr)); gap: 12px; }
@container (min-width: 60rem) { .vp-plots.two { --vp-cols: 2; } }
.vp-card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card, 10px); padding: 10px 12px 8px;
  min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.vp-ax { display: grid; grid-template-columns: auto minmax(0, 1fr) auto auto; gap: 5px 8px; align-items: center; font-size: 12.5px; color: var(--ink2); }
.vp-ax select { min-width: 0; width: 100%; }
.vp-ax label { display: inline-flex; gap: 4px; align-items: center; white-space: nowrap; }
.vp-ax .vp-swap { padding: 2px 8px; grid-row: span 2; }
.vp-ax .vp-more { grid-column: 1 / -1; display: flex; gap: 6px 8px; flex-wrap: wrap; align-items: center; }
.vp-ax .vp-more select { width: auto; } .vp-ax .vp-more .vp-col { flex: 1 1 10rem; min-width: 0; max-width: 18rem; }
.vp-plot { width: 100%; min-height: 300px; }
.vp-foot { display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: center; font-size: 11.5px; color: var(--ink3); min-height: 16px; }
.vp-foot .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
.vp-foot .grad { display: inline-block; width: 90px; height: 8px; border-radius: 2px; vertical-align: 0; margin: 0 4px; }
.vp-gal { display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); gap: 6px; background: #000;
  border-radius: 10px; padding: 8px; }
.vp-gal figure { margin: 0; } .vp-gal img { width: 100%; aspect-ratio: 1; display: block; border-radius: 4px; }
.vp-gal figcaption { font-size: 10.5px; color: var(--ink3); text-align: center; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.vp-galbar { display: flex; gap: 8px; align-items: center; font-size: 12.5px; color: var(--ink2); flex-wrap: wrap; }
`;
const SERIES = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767'];   // plotstyle dark
const RAMP = ['#1d2029', '#104281', '#256abf', '#3987e5', '#86b6ef', '#cde2fb'];                             // plotstyle dark
const MAX_POINTS = 50000;
const E = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const num = v => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0)) ? (+v).toExponential(2) : String(+(+v).toPrecision(4));
const scale = cols => cols.map((c, i) => [i / (cols.length - 1), c]);
const store = (k, v) => { try { if (v === undefined) return JSON.parse(localStorage.getItem(k) || 'null'); localStorage.setItem(k, JSON.stringify(v)); } catch (e) { return null; } };

function decode(b64, Type) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Type(u.buffer);
}
// ticks of a log axis (plot units are log10): 1, 2, 5 x 10^k inside the range (every integer x 10^k for < 1 decade)
function logTicks(lo, hi) {
  const ms = hi - lo < 1.2 ? [1, 2, 3, 4, 5, 6, 7, 8, 9] : hi - lo < 4 ? [1, 2, 5] : [1];
  const v = [];
  for (let k = Math.floor(lo) - 1; k <= Math.ceil(hi); k++) ms.forEach(m => { const t = Math.log10(m) + k; if (t >= lo && t <= hi) v.push(t); });
  return {tickvals: v, ticktext: v.map(t => num(Math.pow(10, t)))};
}
// sensible first plots: latent modes, defocus against pick score, views
const PAIRS = [['mode_1', 'mode_2'], ['z', 'defocus'], ['defocus', 'score'], ['ctf_fit_res', 'score'], ['defocus', 'maxprob'],
  ['defocus_offset_a', 'score'], ['local_std', 'score'], ['x_a', 'y_a']];
const PAIRS_B = [['rot', 'tilt'], ['mode_2', 'mode_3'], ['ctf_fit_res', 'defocus'], ['track_len_a', 'score'], ['ice_a', 'score'], ['x_a', 'y_a']];

function mount(el, o) {
  if (!document.getElementById('vp-style')) {
    const s = document.createElement('style'); s.id = 'vp-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const T = o.theme, cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const C = {data: cssv('--data') || '#3CCFE0', dataDim: cssv('--data-dim') || '#0F2E35', bad: cssv('--bad') || '#E5484D',
    you: cssv('--you') || '#F2B33D', axis: T.axis, ink: T.ink, ink2: T.ink2, ink3: T.ink3, well: T.well, line: T.line, surface: T.surface};
  let job = o.job, cols = o.columns, N = o.n;
  const byName = () => Object.fromEntries(cols.map(c => [c.name, c]));
  let col = byName();
  const preview = !!o.preview;                             // a finished Select's page: look, zoom, change axes; no drawing
  const st = {tool: preview ? 'zoom' : 'lasso', op: 'add', bins: 120, regions: (o.regions || []).map(r => Object.assign({}, r)), invert: !!o.invert, two: !preview};
  const saved = preview ? {} : store('celeris-vplot') || {};
  if (saved.bins) st.bins = saved.bins;
  if (saved.two === false) st.two = false;
  const pick = (pairs, not) => {
    for (const [a, b] of pairs) if (col[a] && col[b] && !(not && not.x === a && not.y === b)) return {x: a, y: b};
    const names = cols.map(c => c.name);
    return {x: names[0], y: names[1] || names[0]};
  };
  const mk = (p, keep) => Object.assign({x: p.x, y: p.y, xlog: false, ylog: false, color: '', view: 'auto', range: 'robust', zoom: null, seq: 0}, keep || {});
  const restore = (p, i) => {                              // the axes chosen last time, when this source has them
    const s = (saved.plots || [])[i];
    return s && col[s.x] && col[s.y] ? mk(s, {xlog: !!s.xlog && col[s.x].positive, ylog: !!s.ylog && col[s.y].positive, color: col[s.color] ? s.color : '', view: s.view || 'auto', range: s.range || 'robust'}) : mk(p);
  };
  const a0 = pick(PAIRS), r0 = st.regions[0];
  const plots = [preview && r0 ? mk(r0, {xlog: !!r0.xlog, ylog: !!r0.ylog}) : restore(a0, 0), restore(pick(PAIRS_B, a0), 1)];
  const remember = () => preview || store('celeris-vplot', {bins: st.bins, two: st.two, plots: plots.map(p => ({x: p.x, y: p.y, xlog: p.xlog, ylog: p.ylog, color: p.color, view: p.view, range: p.range}))});

  const opts = (sel, withNone) => (withNone ? `<option value="">${E(withNone)}</option>` : '') +
    cols.map(c => `<option value="${E(c.name)}" ${c.name === sel ? 'selected' : ''}>${withNone ? 'colour: ' : ''}${E(c.label)}</option>`).join('');
  const card = i => `<div class="vp-card" data-p="${i}">
      <div class="vp-ax">
        <span>X</span><select data-k="x" aria-label="x axis">${opts(plots[i].x)}</select>
        <label><input type="checkbox" data-k="xlog" ${plots[i].xlog ? 'checked' : ''}> log</label>
        <button class="quiet vp-swap" data-k="swap" title="swap the axes">⇄</button>
        <span>Y</span><select data-k="y" aria-label="y axis">${opts(plots[i].y)}</select>
        <label><input type="checkbox" data-k="ylog" ${plots[i].ylog ? 'checked' : ''}> log</label>
        <div class="vp-more"><select class="vp-col" data-k="color" aria-label="colour" title="colour the plot by a third value (a group label: one colour per group)">${opts(plots[i].color, 'colour: particles per bin')}</select>
        <select data-k="view" aria-label="view" title="density: a 2D histogram of every particle; points: each particle (at most ${MAX_POINTS.toLocaleString()}, a random sample beyond); auto: points up to ${MAX_POINTS.toLocaleString()} particles">
          ${[['auto', 'Auto'], ['density', 'Density'], ['points', 'Points']].map(([v, l]) => `<option value="${v}" ${plots[i].view === v ? 'selected' : ''}>${l}</option>`).join('')}</select>
        <select data-k="range" aria-label="axis range" title="robust: 0.5 - 99.5 % of the values on each axis (the rest off the plot); all: every value">
          ${[['robust', '0.5–99.5 %'], ['all', 'All values']].map(([v, l]) => `<option value="${v}" ${plots[i].range === v ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
      </div>
      <div class="vp-plot" id="vp-plot${i}"></div>
      <div class="vp-foot" id="vp-foot${i}"></div></div>`;
  el.innerHTML = `<div class="vp ${preview ? 'flush' : ''}">
    <div class="vp-bar">
      <span class="seg" role="group" aria-label="drawing tool">${[['box', 'Box'], ['lasso', 'Lasso'], ['zoom', 'Zoom']].map(([v, l]) => `<button data-tool="${v}" class="${st.tool === v ? 'on' : ''}">${l}</button>`).join('')}</span>
      <span class="seg" role="group" aria-label="what a region drawn does" title="a region drawn adds its particles to the selection, or takes them out of it (hold Alt to take out)">
        <button data-op="add" class="${st.op === 'add' ? 'on' : ''}">Draw adds</button><button data-op="sub" class="sub ${st.op === 'sub' ? 'on' : ''}">Draw removes</button></span>
      <label title="keep the particles outside the regions instead"><input type="checkbox" id="vp-inv" ${st.invert ? 'checked' : ''}> Invert regions</label>
      <button class="quiet" id="vp-clear">Clear regions</button>
      <label>Bins <select id="vp-bins">${[60, 120, 200].map(b => `<option ${b === st.bins ? 'selected' : ''}>${b}</option>`).join('')}</select></label>
      <label title="a second plot, linked: the particles chosen on one are highlighted on the other"><input type="checkbox" id="vp-two" ${st.two ? 'checked' : ''}> Second plot</label>
      <button id="vp-galb" title="a random handful of the selected particles' images">Show selected particles</button>
    </div>
    <div class="vp-regs" id="vp-regs"></div>
    <div class="vp-plots ${st.two ? 'two' : ''}" id="vp-plots">${card(0)}${card(1)}</div>
    <div id="vp-galw" hidden><div class="vp-galbar"><b id="vp-galn"></b><button class="quiet" id="vp-galm">Others</button>
      <label>Low-pass <select id="vp-lp"><option value="0">none</option><option value="20" selected>20 Å</option><option value="10">10 Å</option></select></label>
      <button class="quiet" id="vp-galx">Hide</button></div><div class="vp-gal" id="vp-gal"></div></div></div>`;
  const $q = s => el.querySelector(s);
  const cardEl = i => el.querySelector(`.vp-card[data-p="${i}"]`);
  const showTwo = () => { cardEl(1).hidden = !st.two; $q('#vp-plots').classList.toggle('two', st.two); };
  showTwo();
  if (preview) $q('.vp-bar').hidden = true;

  const body = extra => Object.assign({job, rules: o.rules(), regions: st.regions, invert: st.invert}, extra);
  const selActive = () => o.rules().length > 0 || st.regions.length > 0;
  const viewOf = p => p.view === 'auto' ? (N <= MAX_POINTS ? 'points' : 'density') : p.view;

  // a region as a path in a plot's units (drawn on every plot of the same two values, either way round)
  function regionPath(r, p) {
    const sw = r.x === p.y && r.y === p.x && r.x !== r.y;
    if (!(sw || (r.x === p.x && r.y === p.y))) return null;
    const u = (v, log) => log ? Math.log10(Math.max(v, 1e-300)) : v;
    const pts = r.poly.map(([a, b]) => sw ? [u(b, p.xlog), u(a, p.ylog)] : [u(a, p.xlog), u(b, p.ylog)]);
    return 'M' + pts.map(q => q[0] + ',' + q[1]).join('L') + 'Z';
  }

  async function draw(i) {
    const p = plots[i], div = $q('#vp-plot' + i), foot = $q('#vp-foot' + i);
    if (i === 1 && !st.two) return;
    const seq = ++p.seq, view = viewOf(p), sel = selActive();
    const P = await CelerisPlots.plotly();
    let d, pts = null;
    const req = body({x: p.x, y: p.y, xlog: p.xlog, ylog: p.ylog, bins: st.bins, range: p.range, color: view === 'density' ? p.color : '',
      xr: p.zoom && p.zoom.xr, yr: p.zoom && p.zoom.yr});
    try {
      [d, pts] = await Promise.all([o.api('/api/project/valueplot/density', req),
        view === 'points' ? o.api('/api/project/valueplot/points', body({x: p.x, y: p.y, xlog: p.xlog, ylog: p.ylog, color: p.color, max: MAX_POINTS})) : null]);
    } catch (e) { if (seq === p.seq) foot.textContent = e.message; return; }
    if (seq !== p.seq || !div.isConnected) return;
    const cx = col[p.x] || {}, cy = col[p.y] || {}, cc = col[p.color];
    const nb = d.bins, xe = d.xedges, ye = d.yedges, counts = d.counts, scnt = d.sel;
    const cxs = xe.slice(0, -1).map((v, k) => 0.5 * (v + xe[k + 1])), cys = ye.slice(0, -1).map((v, k) => 0.5 * (v + ye[k + 1]));
    const traces = [];
    const logz = a => a.map(r => r.map(v => v > 0 ? Math.log10(v) + 1 : null));
    const catColour = k => SERIES[k % SERIES.length];
    const cats = cc && cc.levels ? cc.levels : null;
    const catName = v => p.color === 'cls' || p.color === 'model' ? `${p.color === 'cls' ? 'class' : 'model'} ${v + 1}` : `${cc.label} ${v}`;
    let legend = '';
    if (view === 'density') {
      const grey = scale([C.well, C.axis, C.ink3, C.ink2]), cyan = scale([C.dataDim, '#1d7f8c', C.data, '#d6f6fa']);
      // a selection: every particle in grey, the selected ones in colour (coloured by a value over the selected only)
      if (sel || !(p.color && d.cvalue)) traces.push({type: 'heatmap', x: xe, y: ye, z: logz(counts), colorscale: sel ? grey : cyan,
        showscale: false, zsmooth: false, text: counts, hovertemplate: '%{text} particles<extra></extra>'});
      const of = sel ? ' selected' : '';
      if (p.color && d.cvalue && cats) {                 // the most common group per bin
        const K = d.levels.length;
        const cs = []; d.levels.forEach((_, k) => { cs.push([k / K, catColour(k)], [(k + 1) / K, catColour(k)]); });
        traces.push({type: 'heatmap', x: xe, y: ye, z: d.cvalue, zmin: -0.5, zmax: K - 0.5, colorscale: cs, showscale: false, zsmooth: false,
          text: sel && scnt ? scnt : counts, hovertemplate: `%{text}${of} particles<extra></extra>`});
        legend = d.levels.map((v, k) => `<span><span class="sw" style="background:${catColour(k)}"></span>${E(catName(v))}</span>`).join('') + `<span>(the most common in each bin${of ? ', of the selected' : ''})</span>`;
      } else if (p.color && d.cvalue) {                  // the mean of a value per bin
        traces.push({type: 'heatmap', x: xe, y: ye, z: d.cvalue, zmin: d.crange[0], zmax: d.crange[1], colorscale: scale(RAMP.slice(2)),
          showscale: false, zsmooth: false, text: sel && scnt ? scnt : counts,
          hovertemplate: `mean ${E(cc.label)} %{z:.4g}<br>%{text}${of} particles<extra></extra>`});
        legend = `<span>mean ${E(cc.label)}${of ? ' of the selected' : ''}: ${num(d.crange[0])}<span class="grad" style="background:linear-gradient(90deg,${RAMP.slice(2).join(',')})"></span>${num(d.crange[1])}</span>`;
      } else if (sel && scnt) traces.push({type: 'heatmap', x: xe, y: ye, z: logz(scnt), colorscale: cyan,
        showscale: false, zsmooth: false, text: scnt, hovertemplate: '%{text} selected<extra></extra>'});
      // the bin centres, invisible: something for box / lasso to select on (the regions come from the outline drawn)
      const sx = [], sy = [];
      for (let r = 0; r < nb; r++) for (let k = 0; k < nb; k++) if (counts[r][k] > 0) { sx.push(cxs[k]); sy.push(cys[r]); }
      traces.push({type: 'scattergl', mode: 'markers', x: sx, y: sy, marker: {size: 2, opacity: 0}, hoverinfo: 'skip',
        selected: {marker: {opacity: 0}}, unselected: {marker: {opacity: 0}}});
    } else {
      const X = decode(pts.x, Float32Array), Y = decode(pts.y, Float32Array);
      const S = pts.sel ? decode(pts.sel, Uint8Array) : null, Cv = pts.c ? decode(pts.c, Float32Array) : null;
      const size = pts.count > 20000 ? 2.5 : pts.count > 3000 ? 3.5 : 5;
      const split = (f) => { const xs = [], ys = [], cs = []; for (let k = 0; k < X.length; k++) if (f(k)) { xs.push(X[k]); ys.push(Y[k]); if (Cv) cs.push(Cv[k]); } return [xs, ys, cs]; };
      const pt = (xs, ys, color, extra) => Object.assign({type: 'scattergl', mode: 'markers', x: xs, y: ys, marker: Object.assign({size, color}, extra || {}),
        hovertemplate: '%{x:.4g}, %{y:.4g}<extra></extra>'}, {});
      if (sel && S) { const [xs, ys] = split(k => !S[k]); traces.push(pt(xs, ys, C.axis, {opacity: 0.55})); }
      const chosen = sel && S ? k => S[k] : () => true;
      if (Cv && pts.levels) {
        pts.levels.forEach((v, li) => { const [xs, ys] = split(k => chosen(k) && Cv[k] === v); traces.push(Object.assign(pt(xs, ys, catColour(li), {opacity: 0.85}), {name: catName(v)})); });
        legend = pts.levels.map((v, k) => `<span><span class="sw" style="background:${catColour(k)}"></span>${E(catName(v))}</span>`).join('');
      } else if (Cv) {
        const [xs, ys, cs] = split(chosen);
        const srt = Float32Array.from(cs.filter(Number.isFinite)).sort(), q = f => srt.length ? srt[Math.min(srt.length - 1, Math.floor(f * srt.length))] : 0;
        traces.push(pt(xs, ys, cs, {colorscale: scale(RAMP.slice(2)), cmin: q(0.01), cmax: q(0.99), opacity: 0.85}));
        legend = `<span>${E(cc.label)}: ${num(q(0.01))}<span class="grad" style="background:linear-gradient(90deg,${RAMP.slice(2).join(',')})"></span>${num(q(0.99))}</span>`;
      } else {
        const [xs, ys] = split(chosen);
        traces.push(pt(xs, ys, C.data, {opacity: pts.count > 20000 ? 0.5 : 0.75}));
      }
    }
    // histograms on the margins (all particles, and the selected ones)
    const colSum = a => xe.slice(0, -1).map((_, k) => a.reduce((s, r) => s + r[k], 0)), rowSum = a => a.map(r => r.reduce((s, v) => s + v, 0));
    const stepX = c => ({x: xe, y: [...c, c[c.length - 1]]}), stepY = c => ({y: ye, x: [...c, c[c.length - 1]]});
    const mtop = (c, color, fill) => Object.assign({type: 'scatter', mode: 'lines', xaxis: 'x', yaxis: 'y2', line: {shape: 'hv', width: 1, color},
      fill: 'tozeroy', fillcolor: fill, hoverinfo: 'skip'}, stepX(c));
    const mright = (c, color, fill) => Object.assign({type: 'scatter', mode: 'lines', xaxis: 'x2', yaxis: 'y', line: {shape: 'vh', width: 1, color},
      fill: 'tozerox', fillcolor: fill, hoverinfo: 'skip'}, stepY(c));
    const greyF = 'rgba(163,169,181,0.25)', dataF = C.data + '55';
    traces.push(mtop(colSum(counts), sel ? C.ink3 : C.data, sel ? greyF : dataF), mright(rowSum(counts), sel ? C.ink3 : C.data, sel ? greyF : dataF));
    if (sel && scnt) traces.push(mtop(colSum(scnt), C.data, dataF), mright(rowSum(scnt), C.data, dataF));
    const ax = (label, log, r, dom) => Object.assign({domain: dom, range: r, title: {text: E(label) + (log ? ' (log)' : ''), font: {size: 11.5, color: T.ink2}, standoff: 6},
      gridcolor: T.line, zeroline: false, linecolor: T.axis, tickcolor: T.ink3, ticks: 'outside', ticklen: 3, tickfont: {size: 10.5, color: T.ink2},
      showline: true, automargin: true}, log ? logTicks(r[0], r[1]) : {});
    const shapes = st.regions.map(r => { const path = regionPath(r, p); return path && {type: 'path', path, xref: 'x', yref: 'y',
      line: {color: r.op === 'sub' ? C.bad : C.you, width: 1.6, dash: r.op === 'sub' ? 'dot' : 'solid'}, fillcolor: 'rgba(0,0,0,0)'}; }).filter(Boolean);
    const w = Math.max(280, div.clientWidth || 480);
    // o.maxHeight (px, or a function): a plot in a page's hero stays inside the window
    const mh = typeof o.maxHeight === 'function' ? o.maxHeight() : o.maxHeight || 600;
    const h = Math.round(Math.min(Math.max(w * 0.78, 300), 600, Math.max(300, mh)));
    const layout = {width: w, height: h, paper_bgcolor: T.surface, plot_bgcolor: T.surface, font: {family: T.font, size: 11, color: T.ink2},
      margin: {l: 58, r: 8, t: 6, b: 46}, showlegend: false, hovermode: 'closest', dragmode: st.tool === 'zoom' ? 'zoom' : st.tool === 'box' ? 'select' : 'lasso',
      hoverlabel: {bgcolor: T.well, bordercolor: T.line, font: {color: T.ink, family: T.font}},
      xaxis: ax(cx.label || p.x, p.xlog, d.xr, [0, 0.84]), yaxis: ax(cy.label || p.y, p.ylog, d.yr, [0, 0.84]),
      yaxis2: {domain: [0.86, 1], anchor: 'x', showticklabels: false, showgrid: false, zeroline: false, fixedrange: true, rangemode: 'tozero'},
      xaxis2: {domain: [0.86, 1], anchor: 'y', showticklabels: false, showgrid: false, zeroline: false, fixedrange: true, rangemode: 'tozero'},
      shapes, selections: [], newselection: {line: {color: st.op === 'sub' ? C.bad : C.you, width: 1.5, dash: 'dot'}}, selectdirection: 'any'};
    await P.react(div, traces, layout, {displaylogo: false, displayModeBar: false, scrollZoom: false, doubleClick: 'reset'});
    if (!div._vpBound) bind(div, i, P);
    const off = d.n - d.shown;
    foot.innerHTML = `<span>${d.shown.toLocaleString()} of ${d.n.toLocaleString()} particles on the plot${off ? ` (${off.toLocaleString()} outside ${p.zoom ? 'the zoomed view' : 'its range'}${d.not_positive ? `, ${d.not_positive.toLocaleString()} not above 0 on a log axis` : ''})` : ''}</span>` +
      (sel && d.kept != null ? `<span style="color:${C.data}">${d.kept.toLocaleString()} selected (${(100 * d.kept / Math.max(d.n, 1)).toFixed(1)} %)</span>` : '') +
      (pts && pts.sampled ? `<span>points: a random ${pts.count.toLocaleString()}</span>` : '') +
      (view === 'density' ? `<span>density: ${nb} × ${nb} bins, log counts</span>` : '') + legend +
      (p.zoom ? '<span>double-click: whole range</span>' : '');
  }

  function bind(div, i, P) {
    div._vpBound = true;
    div.on('plotly_selected', ev => {
      if (!ev) return;
      const p = plots[i];
      let poly = null, kind = 'lasso';
      if (ev.lassoPoints && ev.lassoPoints.x && ev.lassoPoints.y && ev.lassoPoints.x.length >= 3) poly = ev.lassoPoints.x.map((x, k) => [x, ev.lassoPoints.y[k]]);
      else if (ev.range && ev.range.x && ev.range.y) {
        const [x0, x1] = ev.range.x, [y0, y1] = ev.range.y;
        poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]; kind = 'box';
      }
      if (!poly) return;
      const back = (v, log) => log ? Math.pow(10, v) : v;
      st.regions.push({x: p.x, y: p.y, xlog: p.xlog, ylog: p.ylog, op: (ev.event && ev.event.altKey) || st.op === 'sub' ? 'sub' : 'add', kind,
        poly: poly.map(([a, b]) => [back(+a, p.xlog), back(+b, p.ylog)])});
      changed();
    });
    div.on('plotly_relayout', ev => {
      const p = plots[i];
      if (ev['xaxis.autorange'] || ev['yaxis.autorange']) { if (p.zoom) { p.zoom = null; draw(i); } return; }
      const x0 = ev['xaxis.range[0]'], x1 = ev['xaxis.range[1]'], y0 = ev['yaxis.range[0]'], y1 = ev['yaxis.range[1]'];
      if (x0 == null && y0 == null) return;
      const lay = div.layout;
      p.zoom = {xr: x0 != null ? [x0, x1] : lay.xaxis.range.slice(), yr: y0 != null ? [y0, y1] : lay.yaxis.range.slice()};
      draw(i);
    });
  }

  function chips() {
    const lab = n => (col[n] || {}).label || n;
    $q('#vp-regs').innerHTML = st.regions.length ? st.regions.map((r, k) => `<span class="vp-reg ${r.op}"><b>${r.op === 'sub' ? '−' : '+'}</b>${E(r.kind)} on ${E(lab(r.x))} × ${E(lab(r.y))}
        ${preview ? '' : `<button class="quiet" data-flip="${k}" title="${r.op === 'sub' ? 'add these particles instead' : 'take these particles out instead'}">${r.op === 'sub' ? 'make +' : 'make −'}</button><button class="quiet" data-del="${k}" title="remove this region">×</button>`}</span>`).join('')
        + (st.invert ? '<span class="muted">inverted: the particles outside are kept</span>' : '')
      : preview ? '' : '<span class="muted">Draw a box or lasso around particles on a plot to select them; ranges on the histograms below apply too.</span>';
    el.querySelectorAll('[data-del]').forEach(b => b.onclick = () => { st.regions.splice(+b.dataset.del, 1); changed(); });
    el.querySelectorAll('[data-flip]').forEach(b => b.onclick = () => { const r = st.regions[+b.dataset.flip]; r.op = r.op === 'sub' ? 'add' : 'sub'; changed(); });
  }
  function changed() { chips(); o.onChange && o.onChange(); }
  function refresh() { chips(); draw(0); draw(1); if (!$q('#vp-galw').hidden) gallery(); }

  el.querySelectorAll('.vp-card').forEach(c => {
    const i = +c.dataset.p, p = plots[i];
    const sync = () => { c.querySelector('[data-k="xlog"]').disabled = !(col[p.x] || {}).positive; c.querySelector('[data-k="ylog"]').disabled = !(col[p.y] || {}).positive; };
    sync();
    c.querySelectorAll('select[data-k], input[data-k]').forEach(inp => inp.onchange = () => {
      const k = inp.dataset.k;
      p[k] = inp.type === 'checkbox' ? inp.checked : inp.value;
      if (k === 'x' || k === 'y') { p[k + 'log'] = false; c.querySelector(`[data-k="${k}log"]`).checked = false; }
      if (k !== 'color' && k !== 'view') p.zoom = null;
      sync(); remember(); draw(i);
    });
    c.querySelector('[data-k="swap"]').onclick = () => {
      [p.x, p.y, p.xlog, p.ylog] = [p.y, p.x, p.ylog, p.xlog]; p.zoom = null;
      c.querySelector('[data-k="x"]').value = p.x; c.querySelector('[data-k="y"]').value = p.y;
      c.querySelector('[data-k="xlog"]').checked = p.xlog; c.querySelector('[data-k="ylog"]').checked = p.ylog;
      sync(); remember(); draw(i);
    };
  });
  el.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => {
    st.tool = b.dataset.tool; el.querySelectorAll('[data-tool]').forEach(x => x.classList.toggle('on', x === b));
    plots.forEach((_, i) => { const div = $q('#vp-plot' + i); if (div._vpBound) CelerisPlots.plotly().then(P => P.relayout(div, {dragmode: st.tool === 'zoom' ? 'zoom' : st.tool === 'box' ? 'select' : 'lasso'})); });
  });
  el.querySelectorAll('[data-op]').forEach(b => b.onclick = () => {
    st.op = b.dataset.op; el.querySelectorAll('[data-op]').forEach(x => x.classList.toggle('on', x === b));
    plots.forEach((_, i) => { const div = $q('#vp-plot' + i); if (div._vpBound) CelerisPlots.plotly().then(P => P.relayout(div, {'newselection.line.color': st.op === 'sub' ? C.bad : C.you})); });
  });
  $q('#vp-inv').onchange = e => { st.invert = e.target.checked; changed(); };
  $q('#vp-clear').onclick = () => { if (!st.regions.length) return; st.regions = []; changed(); };
  $q('#vp-bins').onchange = e => { st.bins = +e.target.value; remember(); draw(0); draw(1); };
  $q('#vp-two').onchange = e => { st.two = e.target.checked; remember(); showTwo(); if (st.two) draw(1); else draw(0); };

  let galSeed = 0;
  async function gallery() {
    const w = $q('#vp-galw'); w.hidden = false;
    $q('#vp-galn').textContent = 'loading…';
    let g;
    try { g = await o.api('/api/project/valueplot/gallery', body({n: 24, seed: galSeed, lowpass: +$q('#vp-lp').value})); }
    catch (e) { $q('#vp-galn').textContent = e.message; return; }
    $q('#vp-galn').textContent = `${g.tiles.length} of the ${(g.selected || 0).toLocaleString()} ${selActive() ? 'selected' : ''} particles, at random`;
    $q('#vp-gal').innerHTML = g.tiles.map(t => `<figure><img src="${t.src}" alt="particle on ${E(t.stem)}"><figcaption title="${E(t.stem)}">${E(t.stem)}${t.score != null ? ' · ' + (+t.score).toFixed(2) : ''}</figcaption></figure>`).join('');
  }
  $q('#vp-galb').onclick = () => { galSeed = 0; gallery(); };
  $q('#vp-galm').onclick = () => { galSeed++; gallery(); };
  $q('#vp-lp').onchange = () => gallery();
  $q('#vp-galx').onclick = () => { $q('#vp-galw').hidden = true; };

  // drawn again for a new width (the page's own, not the window's)
  let lastW = 0;
  const ro = new ResizeObserver(() => { const w = $q('#vp-plots').clientWidth; if (Math.abs(w - lastW) > 24) { lastW = w; draw(0); draw(1); } });
  ro.observe($q('#vp-plots'));
  chips();
  return {regions: () => st.regions.map(r => Object.assign({}, r)), invert: () => st.invert && st.regions.length > 0, refresh};
}
window.CelerisValuePlot = {mount, logTicks};
})();
