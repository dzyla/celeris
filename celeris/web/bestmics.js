// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Best micrographs job's page (bestmics.py, bestmics_api.py): which micrographs gave the good particles.
// Hero: good particles over the ranked micrographs with the n slider | the set (numbers, resolution, actions).
// Below: the resolution chart (predicted line, measured best-first and random), where good particles come from
// (micrograph features, cross-validated, with limits to apply), grid squares, the purge (histogram with its
// threshold, dry run, typed confirmation, quarantines), the micrograph table (windowed) and the best / worst ones.
//   CelerisBestMics.mount(el, {job, api, css, theme, plotLayout, withProject, open, reload})
(function () {
'use strict';
const STYLE = `
.bm-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
@container jp (min-width: 56rem) { .bm-hero { grid-template-columns: minmax(0, 1fr) var(--side-w); } }
.bm-side { display: grid; gap: var(--gap); align-content: start; min-width: 0; }
.bm-plot { width: 100%; min-height: 220px; }
.bm-cum { height: clamp(240px, calc(var(--hero-h, 640px) - 250px), 520px); }
.bm-n { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 6px; }
.bm-n input[type=range] { flex: 1 1 220px; min-width: 0; }
.bm-n input[type=number] { width: 6.5rem; }
.bm-n .v { font-weight: 600; color: var(--you); }
.bm-kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); gap: 6px 14px; margin: 0 0 8px; }
.bm-kv dt { color: var(--ink3); font-size: 11.5px; } .bm-kv dd { margin: 0; font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.bm-btns { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.bm-note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin: 6px 0 0; }
.bm-note.warn { color: var(--serious); }
.bm-says { font-size: 13.5px; line-height: 1.5; margin: 0 0 6px; }
.bm-says.big { font-size: 14.5px; font-weight: 600; }
.bm-grid { display: grid; gap: var(--gap); margin-top: var(--gap); grid-template-columns: repeat(auto-fill, minmax(min(100%, 26rem), 1fr)); align-items: start; }
.bm-grid > .wide { grid-column: 1 / -1; }
.bm-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.bm-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.bm-t td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.bm-t th:first-child, .bm-t td:first-child { text-align: left; }
.bm-t tr.pick { cursor: pointer; } .bm-t tr.pick:hover td { background: var(--well); }
.bm-t tr.on td { background: var(--data-dim); }
.bm-t tr.weak td { color: var(--ink3); }
.bm-tw { overflow-x: auto; }
.bm-list { position: relative; overflow: auto; height: clamp(14rem, calc(var(--hero-h, 640px) * .5), 30rem); border: 1px solid var(--line); border-radius: 8px; }

.bm-list thead th { position: sticky; top: 0; background: var(--surface); z-index: 1; cursor: pointer; user-select: none; }
.bm-list thead th.s::after { content: " ▾"; } .bm-list thead th.s.up::after { content: " ▴"; }
.bm-list td.st { max-width: 18rem; overflow: hidden; text-overflow: ellipsis; text-align: left; }
.bm-list tr.out td { color: var(--ink3); } .bm-list tr.gone td { text-decoration: line-through; color: var(--ink3); }
.bm-list tr.sel td { background: var(--you-dim); }
.bm-view { display: grid; gap: 6px; }
.bm-view img { width: 100%; max-height: calc(var(--hero-h, 640px) - 160px); object-fit: contain; background: #000; border-radius: 8px; display: block; }
.bm-thumbs { display: grid; grid-template-columns: repeat(auto-fill, minmax(8.5rem, 1fr)); gap: 6px; }
.bm-thumbs figure { margin: 0; cursor: pointer; } .bm-thumbs img { width: 100%; aspect-ratio: 1; object-fit: cover; background: #000; border-radius: 6px; display: block; }
.bm-thumbs figcaption { font-size: 11px; color: var(--ink3); text-align: center; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bm-tag { display: inline-block; padding: 1px 8px; border-radius: 9px; font-size: 11.5px; font-weight: 600; background: var(--well); color: var(--ink2); white-space: nowrap; }
.bm-tag.none { background: var(--well); color: var(--ink3); } .bm-tag.strong, .bm-tag.moderate { background: var(--data-dim); color: var(--data); }
.bm-tag.held { background: var(--you-dim); color: var(--you); }
.bm-purge { display: grid; gap: 8px; }
.bm-purge .row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12.5px; }
.bm-purge input[type=text] { width: 7rem; }
.bm-q { display: grid; gap: 6px; }
.bm-q .qrow { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; font-size: 12.5px; border-top: 1px solid var(--line); padding-top: 6px; }
.bm-q .qrow input { width: 6rem; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const n0 = v => typeof v === 'number' && isFinite(v) ? Math.round(v).toLocaleString() : '–';
const f2 = v => typeof v === 'number' && isFinite(v) ? v.toFixed(2) : '–';
const f1 = v => typeof v === 'number' && isFinite(v) ? v.toFixed(1) : '–';
const gb = b => typeof b === 'number' ? (b >= 1e12 ? (b / 1e12).toFixed(2) + ' TB' : b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : (b / 1e6).toFixed(0) + ' MB') : '–';
const pct = (a, b) => b > 0 ? (100 * a / b).toFixed(1) + ' %' : '–';
// the set as bestmics.choose makes it: the first n of the ranking among micrographs with >= minGood good particles
const minGoodOf = p => (p && p.min_good != null && p.min_good !== '' && isFinite(+p.min_good)) ? Math.max(0, +p.min_good) : 1;
const eligible = (order, good, minGood) => order.filter(r => (good[r] || 0) >= minGood);
const setOf = (order, good, minGood, n) => { const e = eligible(order, good, minGood); return n > 0 ? e.slice(0, n) : e; };
const lineD = (p, n) => { if (!p || !p.m || !(n > 0)) return null; const y = p.m * Math.log(n) + p.c; return y > 0 ? 1 / Math.sqrt(y) : null; };
const COLS = [['rank', '#'], ['stem', 'micrograph'], ['good', 'good'], ['picks', 'picks'], ['share', 'kept %'], ['quality', 'quality'],
  ['ctf_fit_a', 'CTF fit Å'], ['defocus_a', 'defocus µm'], ['ice_a', 'ice Å'], ['drift_a', 'drift Å']];

async function mount(st, o) {
  if (!document.getElementById('bm-style')) {
    const s = document.createElement('style'); s.id = 'bm-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, api = o.api, css = o.css, T = typeof o.theme === 'function' ? o.theme() : o.theme;
  st.className = 'stage';
  st.innerHTML = window.skeleton ? skeleton('Loading the ranking') : '<div class="launch">loading the ranking…</div>';
  let d;
  try { d = await api('/api/project/bestmics?job=' + encodeURIComponent(j.name)); }
  catch (e) { st.innerHTML = `<div class="warn err">${esc(e.message)}</div>`; return; }
  if (!st.isConnected) return;
  const S = d.summary || {}, C = d.columns, M = C.movie_id.length, order = d.order, cum = d.cumulative;
  const total = cum[cum.length - 1] || 0, pred = d.prediction, meas = (d.measured || []).filter(r => r.best_a);
  const purged = new Set(d.purged || []);
  const fig = (j.files || []).find(f => /best_micrographs\.png$/.test(f.path));
  j._heroFigs = fig ? [fig.path] : [];
  const rankOf = new Int32Array(M); order.forEach((r, i) => { rankOf[r] = i; });
  const minGood = minGoodOf(d.params);             // (0 is a value: every micrograph may be in the set)
  const elig = eligible(order, C.good, minGood);   // what the buttons' set is taken from (bestmics.choose)
  const eligPos = new Int32Array(M).fill(-1); elig.forEach((r, i) => { eligPos[r] = i; });
  const maxN = Math.max(1, elig.length);
  let N = Math.min(S.set_micrographs || maxN, maxN);
  const picksJob = S.picks_job || S.micrographs_job;
  const micUrl = (stem, size) => o.withProject(`/api/project/mic.png?job=${encodeURIComponent(picksJob)}&stem=${encodeURIComponent(stem)}&size=${size}`);
  const used = (d.users || []).length > 0;
  st.innerHTML = `
    <div class="bm-hero">
      <div class="panel"><h3>Good particles over the ranked micrographs <span class="muted">ranked by ${esc(S.rank === 'quality' ? 'quality (' + (S.weight || '') + ')' : 'good particles')} · ${n0(total)} good particles on ${n0(M)} micrographs</span></h3>
        <div id="bm-cum" class="bm-plot bm-cum"></div>
        <div class="bm-n"><span>The best</span><input type="range" id="bm-nr" min="1" max="${maxN}" step="1" value="${N}" aria-label="micrographs in the set">
          <input type="number" id="bm-nn" min="1" max="${maxN}" value="${N}" aria-label="micrographs in the set (number)"><span>micrographs</span></div></div>
      <aside class="bm-side" aria-label="the set">
        <div class="panel"><h3>The best <span id="bm-nh"></span> micrographs</h3>
          <dl class="bm-kv" id="bm-kv"></dl>
          <p class="bm-note" id="bm-res"></p>
          <div class="bm-btns">
            <button class="go" id="bm-set" title="${used ? 'jobs that started with this set keep it: a new Best micrographs job holds the new one' : 'this job\'s micrograph set (what Pick and the other pickers take) becomes these'}">Make micrograph set</button>
            <button class="quiet" id="bm-sub" title="a Select of the good particles on these micrographs, with the refinement's poses">Make particle subset</button>
            <button class="quiet" id="bm-ref" title="that particle subset, then a 3D refinement of it queued (from these poses and half maps)">Refine these</button></div>
          <p class="bm-note" id="bm-msg"></p></div>
        <div class="panel"><h3>Resolution <span class="muted">vs micrographs, best first</span></h3><div id="bm-res-plot" class="bm-plot" style="min-height:230px"></div>
          <p class="bm-note">${esc(pred ? 'Line: ' + pred.source + '.' : 'No line for predictions.')} ${meas.length ? 'Points: measured at fixed poses (corrected masked FSC 0.143); squares: as many particles from random micrographs.' : ''}</p>
          ${S.note_fixed_poses ? `<p class="bm-note warn">⚠ ${esc(S.note_fixed_poses)}</p>` : ''}</div>
      </aside>
    </div>
    <div class="bm-grid" data-below-ok>
      <div class="panel" id="bm-feat"></div>
      <div class="panel" id="bm-purge"></div>
      <div class="panel wide"><h3>Every micrograph <span class="muted" id="bm-lsum"></span></h3>
        <div class="bm-hero" style="margin-top:0"><div class="bm-list" id="bm-list" tabindex="0" aria-label="micrographs"><table class="bm-t"><thead><tr>${COLS.map(([k, l]) => `<th data-k="${k}">${l}</th>`).join('')}</tr></thead><tbody></tbody></table></div>
          <div class="bm-view" id="bm-view"><p class="bm-note">Click a micrograph to see it with its picks.</p></div></div></div>
      <div class="panel wide"><h3>Best and worst micrographs <span class="muted">most good particles · fewest, among those picked</span></h3><div class="bm-thumbs" id="bm-thumbs"></div></div>
      <div class="panel" id="bm-groups" hidden></div>
    </div>`;
  const q = s => st.querySelector(s);
  let P = null;
  const plotly = async () => P || (P = await CelerisPlots.plotly());
  const cfg = {displaylogo: false, responsive: true, displayModeBar: false};

  // ---------------------------------------------------------------- n: the cumulative curve, the set's numbers
  const xs = cum.map((_, i) => i + 1);
  const cumTr = {type: 'scatter', mode: 'lines', x: xs, y: cum, name: 'good particles, best first', line: {color: css('--s1'), width: 2},
    hovertemplate: '%{x} micrographs: %{y:,} good particles<extra></extra>'};
  const sharesAt = [0.5, 0.8, 0.9].map(s => ({s, k: S['mics_' + Math.round(s * 100)]}));
  const drawCum = async () => {
    const Pl = await plotly();
    const L = o.plotLayout(T, '', {height: Math.max(220, q('#bm-cum').clientHeight || 300), margin: {l: 60, r: 12, t: 10, b: 40}, showlegend: false,
      xaxis: {title: {text: 'micrographs, ranked', standoff: 4}, range: [0, M + 1]}, yaxis: {title: {text: 'good particles', standoff: 4}, rangemode: 'tozero'},
      shapes: [{type: 'line', x0: N, x1: N, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2}}]
        .concat(sharesAt.filter(a => a.k).map(a => ({type: 'line', x0: 0, x1: a.k, y0: a.s * total, y1: a.s * total, line: {color: T.ink3, width: 1, dash: 'dot'}}))),
      annotations: sharesAt.filter(a => a.k).map(a => ({x: a.k, y: a.s * total, text: `${Math.round(a.s * 100)} %: ${a.k.toLocaleString()}`, showarrow: false, xanchor: 'left', yanchor: 'top', font: {size: 10.5, color: T.ink3}}))});
    await Pl.react(q('#bm-cum'), [cumTr], L, cfg);
    if (!q('#bm-cum')._bm) { q('#bm-cum')._bm = 1; q('#bm-cum').on('plotly_click', ev => { if (ev.points && ev.points.length) setN(Math.round(ev.points[0].x)); }); }
  };
  const resPts = () => {
    const tr = [];
    if (pred) {
      const x = [], y = [];
      for (let i = 0; i < cum.length; i += Math.max(1, Math.floor(cum.length / 400))) { const v = lineD(pred, cum[i]); if (v) { x.push(i + 1); y.push(v); } }
      tr.push({type: 'scatter', mode: 'lines', x, y, name: 'predicted', line: {color: T.ink2, width: 1.5}, hovertemplate: '%{x} micrographs: %{y:.2f} Å (line)<extra></extra>'});
    }
    if (meas.length) {
      tr.push({type: 'scatter', mode: 'markers', x: meas.map(r => r.mics), y: meas.map(r => r.best_a), name: 'measured, best first', marker: {color: css('--s1'), size: 9},
        customdata: meas.map(r => r.particles), hovertemplate: '%{x} micrographs (%{customdata:,} particles): %{y:.2f} Å<extra></extra>'});
      // a random set that failed (50 Å or worse) stands at the top of the plot as an arrow with its value: drawn at its
      // place it would flatten every other point
      const all = meas.flatMap(r => (r.random_a || []).map(v => [r.mics, v, r.particles])), rr = all.filter(a => a[1] < 50), 
        far = meas.map(r => [r.mics, (r.random_a || []).filter(v => v >= 50), r.particles]).filter(a => a[1].length);      // one arrow per count, every value on it
      if (rr.length) tr.push({type: 'scatter', mode: 'markers', x: rr.map(a => a[0]), y: rr.map(a => a[1]), name: 'random micrographs', marker: {color: css('--serious'), size: 8, symbol: 'square-open'},
        customdata: rr.map(a => a[2]), hovertemplate: 'random, %{customdata:,} particles: %{y:.2f} Å<extra></extra>'});
      const top = 1.08 * Math.max(...meas.map(r => r.best_a), ...rr.map(a => a[1]), ...tr[0].y);
      if (far.length) tr.push({type: 'scatter', mode: 'markers+text', x: far.map(a => a[0]), y: far.map(() => top), name: 'random, off the scale', marker: {color: css('--serious'), size: 9, symbol: 'triangle-up-open'},
        text: far.map(a => a[1].map(v => v.toFixed(0)).join(', ') + ' Å'), textposition: 'bottom center', textfont: {size: 10.5, color: T.ink2}, customdata: far.map(a => [a[2], a[1].map(v => v.toFixed(1)).join(', ')]),
        hovertemplate: 'random, %{customdata[0]:,} particles: %{customdata[1]} Å (off the scale)<extra></extra>'});
    }
    return tr;
  };
  const drawRes = async () => {
    const tr = resPts();
    if (!tr.length) { q('#bm-res-plot').innerHTML = '<p class="bm-note">Nothing measured and no line.</p>'; return; }
    const Pl = await plotly();
    const L = o.plotLayout(T, '', {height: 240, margin: {l: 50, r: 10, t: 8, b: 38}, legend: {orientation: 'h', x: 1, xanchor: 'right', y: 1.02, yanchor: 'bottom', font: {size: 10.5}},
      xaxis: {title: {text: 'micrographs, ranked', standoff: 2}, type: 'log'}, yaxis: {title: {text: 'Å', standoff: 2}},
      shapes: [{type: 'line', x0: N, x1: N, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2}}]});
    await Pl.react(q('#bm-res-plot'), tr, L, cfg);
  };
  const near = n => meas.find(r => r.mics === n);
  const numbers = () => {
    const chosen = elig.slice(0, N);                // (rank quality: not the ranking's first N - those with too few are skipped)
    const g = chosen.reduce((a, r) => a + (C.good[r] || 0), 0);
    const pk = C.picks ? chosen.reduce((a, r) => a + (C.picks[r] || 0), 0) : null;
    const dP = lineD(pred, g), m = near(N);
    q('#bm-nh').textContent = N.toLocaleString();
    q('#bm-kv').innerHTML = `<div><dt>good particles</dt><dd>${n0(g)} <span class="muted">${pct(g, total)}</span></dd></div>
      <div><dt>micrographs</dt><dd>${n0(N)} <span class="muted">${pct(N, M)}</span></dd></div>
      ${pk != null ? `<div><dt>picks there</dt><dd>${n0(pk)}</dd></div>` : ''}
      <div><dt>predicted</dt><dd>${dP ? f2(dP) + ' Å' : '–'}</dd></div>
      ${m ? `<div><dt>measured (fixed poses)</dt><dd>${f2(m.best_a)} Å</dd></div><div><dt>random micrographs</dt><dd>${(m.random_a || []).map(v => v < 50 ? f2(v) : f2(v) + ' (off the scale)').join(' / ') || '–'} Å</dd></div>` : ''}
      ${typeof S.full_set_resolution_a === 'number' ? `<div><dt>all, this mask</dt><dd>${f2(S.full_set_resolution_a)} Å</dd></div>` : ''}`;
    const inSet = S.set_micrographs;
    q('#bm-res').textContent = (inSet ? `This job's set now: ${inSet.toLocaleString()} micrographs, ${n0(S.set_particles)} good particles` +
      (S.set_measured_a ? `, measured ${f2(S.set_measured_a)} Å` : S.set_predicted_a ? `, predicted ${f2(S.set_predicted_a)} Å` : '') + '.' : '') +
      (N !== inSet ? ' The slider is not the set until you make it.' : '') + (used ? ` Used by ${d.users.join(', ')}: making the set makes a new job.` : '');
  };
  const setN = n => {
    N = Math.max(1, Math.min(maxN, Math.round(+n || 1)));
    q('#bm-nr').value = N; q('#bm-nn').value = N;
    numbers();
    plotly().then(Pl => {
      for (const id of ['#bm-cum', '#bm-res-plot']) { const el = q(id); if (el && el.layout && el.layout.shapes) Pl.relayout(el, {'shapes[0].x0': N, 'shapes[0].x1': N}); }
    });
    drawList();
  };
  q('#bm-nr').addEventListener('input', e => setN(e.target.value));
  q('#bm-nn').addEventListener('change', e => setN(e.target.value));
  const msg = (t, err) => { const m = q('#bm-msg'); m.textContent = t; m.classList.toggle('warn', !!err); };
  const act = async (url, body, done) => {
    st.querySelectorAll('.bm-btns button').forEach(b => { b.disabled = true; });
    try { const r = await api(url, body); done(r); }
    catch (e) { msg(e.message, true); }
    finally { st.querySelectorAll('.bm-btns button').forEach(b => { b.disabled = false; }); }
  };
  q('#bm-set').onclick = () => act('/api/project/bestmics/set', {job: j.name, n: N, min_good: minGood}, r => {
    msg(r.new ? `${r.job} holds the best ${N.toLocaleString()} micrographs (this job's set is in use).` : `The set is now the best ${N.toLocaleString()} micrographs.`);
    if (r.new && o.open) o.open(r.job); else if (o.reload) o.reload();
  });
  q('#bm-sub').onclick = () => act('/api/project/bestmics/subset', {job: j.name, n: N, min_good: minGood}, r => {
    msg(`${r.job}: ${r.particles.toLocaleString()} good particles with their poses.`); if (o.open) o.open(r.job);
  });
  q('#bm-ref').onclick = () => act('/api/project/bestmics/refine', {job: j.name, n: N, min_good: minGood}, r => {
    msg(`${r.select} (${r.particles.toLocaleString()} particles) and ${r.refine} queued.`); if (o.open) o.open(r.refine);
  });

  // ---------------------------------------------------------------- features: where good particles come from
  const F = d.features, sug = d.suggestion || {};
  let featKey = F && F.features && F.features.length ? (F.features.find(r => r.key !== 'picks') || F.features[0]).key : null;
  const drawFeat = async () => {
    const box = q('#bm-feat');
    if (!F) { box.innerHTML = '<h3>Where the good particles come from</h3><p class="bm-note">No feature analysis (too few micrographs with values).</p>'; return; }
    const fs = F.features || [];
    box.innerHTML = `<h3>Where the good particles come from <span class="bm-tag ${esc(F.verdict)}">${F.verdict === 'none' ? 'nothing predicts it' : esc(F.verdict)}</span></h3>
      <p class="bm-says ${F.verdict === 'none' ? 'big' : ''}">${esc(F.says)}</p>
      ${F.where ? `<p class="bm-says">${esc(F.where)}.</p>` : ''}
      <div class="bm-tw"><table class="bm-t"><thead><tr><th>feature</th><th title="share of the spread of good particles per micrograph this feature explains on held-out micrographs (5 folds, binned)">explains</th><th title="rank correlation with good particles per micrograph">ρ</th><th title="the range holding 80 % of the good particles">80 % of good in</th></tr></thead>
        <tbody>${fs.map(r => `<tr class="pick ${r.key === featKey ? 'on' : ''} ${r.r2_cv < 0.05 ? 'weak' : ''}" data-k="${esc(r.key)}"><td>${esc(r.name)}${r.key === 'picks' ? ' <span class="muted" title="the good particles are some of the picks: shown, never used for the verdict or limits">(by construction)</span>' : ''}</td>
          <td>${Math.max(0, 100 * r.r2_cv).toFixed(0)} %</td><td>${r.rho == null ? '–' : r.rho.toFixed(2)}</td><td>${f1(r.range80[0])} – ${f1(r.range80[1])} ${esc(r.unit)}</td></tr>`).join('')}
          ${(F.groups || []).map(g => `<tr class="weak"><td>${esc(g.name)} <span class="muted">(${g.groups} groups)</span></td><td>${Math.max(0, 100 * g.r2_cv).toFixed(0)} %</td><td>–</td><td>–</td></tr>`).join('')}
          ${F.tree ? `<tr class="weak"><td>shallow tree on ${F.tree.features.length} features</td><td>${Math.max(0, 100 * F.tree.r2_cv).toFixed(0)} %</td><td>–</td><td>–</td></tr>` : ''}</tbody></table></div>
      <div id="bm-fplot" class="bm-plot" style="min-height:200px"></div>
      ${(sug.lines || []).length ? `<p class="bm-says"><b>Suggested limits:</b> ${sug.lines.map(esc).join('; ')}. They keep ${n0(sug.kept_micrographs)} of ${n0(sug.of_micrographs)} micrographs and ${n0(sug.kept_good)} of ${n0(sug.of_good)} good particles (${pct(sug.kept_good, sug.of_good)})${sug.predicted_a ? `, predicted ${f2(sug.predicted_a)} Å` : ''}.</p>
        <div class="bm-btns">${Object.keys(sug.curate || {}).length ? '<button class="quiet" id="bm-cur" title="a Curate job of these micrographs with the default limits and these over them (you review it)">Curate with these limits</button>' : ''}
          ${(sug.gate || []).length ? '<button class="quiet" id="bm-gate" title="these limits as the Live session\'s particle filter rules (applied to the particles before each 2D round)">Use as Live particle filter rules</button>' : ''}</div>
        <p class="bm-note" id="bm-fmsg"></p>` : `<p class="bm-note">No limits suggested: no feature both explains at least 5 % of the yield on held-out micrographs and has a side that loses under 5 % of the good particles.</p>`}
      <p class="bm-note">Held-out: each feature's bins (or the tree) are fitted on 4/5 of the micrographs and scored on the rest. Correlation is not cause: thick ice and a poor CTF fit often come together.</p>`;
    box.querySelectorAll('tr.pick').forEach(tr => tr.onclick = () => { featKey = tr.dataset.k; drawFeat(); });
    const fb = (msgT, err) => { const m = q('#bm-fmsg'); if (m) { m.textContent = msgT; m.classList.toggle('warn', !!err); } };
    if (q('#bm-cur')) q('#bm-cur').onclick = async () => { try { const r = await api('/api/project/bestmics/curate', {job: j.name}); fb(`${r.job} queued: review it, then pick from it.`); if (o.open) o.open(r.job); } catch (e) { fb(e.message, true); } };
    if (q('#bm-gate')) q('#bm-gate').onclick = async () => { try { const r = await api('/api/project/bestmics/gate', {job: j.name}); fb(`Live particle filter rules now: ${r.rules.length}.`); } catch (e) { fb(e.message, true); } };
    const r = fs.find(x => x.key === featKey);
    if (!r) return;
    const Pl = await plotly();
    const b = r.bins, x = b.map(v => 0.5 * (v.lo + v.hi));
    const tr = [{type: 'bar', x, y: b.map(v => v.good), width: b.map(v => 0.9 * (v.hi - v.lo)), name: 'good particles', marker: {color: css('--s1')}, opacity: 0.45, yaxis: 'y2',
                 hovertemplate: '%{x:.3g}: %{y:,} good particles<extra></extra>'},
                {type: 'scatter', mode: 'lines+markers', x, y: b.map(v => v.median), name: 'median per micrograph', line: {color: T.ink, width: 1.6},
                 error_y: {type: 'data', symmetric: false, array: b.map(v => v.q75 - v.median), arrayminus: b.map(v => v.median - v.q25), color: T.ink3, thickness: 1},
                 customdata: b.map(v => v.n), hovertemplate: '%{x:.3g}: median %{y:.1f} (%{customdata} micrographs)<extra></extra>'}];
    const lim = (sug.limits || {})[r.key];
    const shapes = [{type: 'rect', x0: r.range80[0], x1: r.range80[1], yref: 'paper', y0: 0, y1: 1, fillcolor: css('--s1'), opacity: 0.07, line: {width: 0}}]
      .concat(lim ? lim.filter(v => v != null).map(v => ({type: 'line', x0: v, x1: v, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2, dash: 'dash'}})) : []);
    const L = o.plotLayout(T, '', {height: 220, margin: {l: 48, r: 48, t: 8, b: 36}, shapes, legend: {orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: {size: 10.5}},
      xaxis: {title: {text: `${r.name}${r.unit ? ' (' + r.unit + ')' : ''}`, standoff: 2}}, yaxis: {title: {text: 'good per micrograph', standoff: 2}, rangemode: 'tozero'},
      yaxis2: {overlaying: 'y', side: 'right', showgrid: false, rangemode: 'tozero', title: {text: 'good, all', font: {size: 10.5}}, tickfont: {size: 10}, color: T.ink3}});
    await Pl.react(q('#bm-fplot'), tr, L, cfg);
  };
  // grid squares / exposure groups
  const drawGroups = async () => {
    const gs = (F && F.groups) || [];
    if (!gs.length) return;
    const box = q('#bm-groups'); box.hidden = false;
    const g = gs.find(x => x.key === 'square') || gs[0];
    const rows = g.rows.slice(0, 40);
    box.innerHTML = `<h3>Good particles per ${esc(g.name)} <span class="muted">${g.groups} in all · the 40 with most · explains ${Math.max(0, 100 * g.r2_cv).toFixed(0)} % held out</span></h3><div id="bm-gplot" class="bm-plot"></div>`;
    const Pl = await plotly();
    await Pl.react(q('#bm-gplot'), [{type: 'bar', x: rows.map(r => r.name), y: rows.map(r => r.mean), marker: {color: css('--s1')},
      customdata: rows.map(r => [r.n, r.good]), hovertemplate: '%{x}: %{y:.1f} good per micrograph, %{customdata[0]} micrographs, %{customdata[1]:,} good<extra></extra>'}],
      o.plotLayout(T, '', {height: 240, margin: {l: 48, r: 10, t: 8, b: 70}, xaxis: {type: 'category', tickangle: -45, tickfont: {size: 9}}, yaxis: {title: {text: 'good per micrograph', standoff: 2}}}), cfg);
  };

  // ---------------------------------------------------------------- purge
  const goodMax = Math.max(...C.good, 1);
  let below = (d.params && d.params.purge_below != null) ? d.params.purge_below : 2, outside = false, raw = false, plan = null, tPlan = 0;
  const drawPurge = () => {
    const box = q('#bm-purge');
    const qs = d.quarantines || [];
    box.innerHTML = `<h3>Purge micrographs that gave (almost) nothing <span class="muted">their files to a quarantine first</span></h3>
      <div class="bm-purge">
        <div id="bm-hist" class="bm-plot" style="min-height:190px"></div>
        <div class="row"><span>Micrographs with fewer good particles than</span><input type="range" id="bm-pb" min="0" max="${Math.min(goodMax, 200)}" step="1" value="${below}" aria-label="purge below"><b id="bm-pbv">${below}</b></div>
        <div class="row"><label><input type="checkbox" id="bm-po" ${outside ? 'checked' : ''}> and every micrograph outside the best ${N.toLocaleString()}</label>
          <label title="the movies are the raw data: only if you are sure, and only files you own in folders you own"><input type="checkbox" id="bm-raw" ${raw ? 'checked' : ''}> also raw movies</label></div>
        <div id="bm-plan" class="bm-note">…</div>
        <div class="row"><span>Type the number of micrographs to purge</span><input type="text" id="bm-conf" inputmode="numeric" autocomplete="off" aria-label="number of micrographs, typed to confirm"><button class="danger" id="bm-pgo" disabled>Move to quarantine</button></div>
        <p class="bm-note">Nothing is deleted here: the files are renamed into Purged/ (or a .celeris_purged folder beside them on another disk) with a manifest, and the micrographs are marked purged. Restore puts them back; Empty is the only permanent delete. Maps, poses and tables already made stay; re-extracting or polishing purged micrographs is refused.</p>
        <p class="bm-note" id="bm-pmsg"></p>
        ${qs.length ? `<div class="bm-q"><b style="font-size:12.5px">Quarantines</b>${qs.map(x => `<div class="qrow"><span class="bm-tag ${x.state === 'held' ? 'held' : ''}">${esc(x.state)}</span><b>${esc(x.tag)}</b>
          <span>${x.micrographs.toLocaleString()} micrographs · ${x.quarantined.toLocaleString()} files held ${gb(x.bytes_held)}${x.deleted ? ` · ${x.deleted.toLocaleString()} deleted ${gb(x.bytes_deleted)}` : ''}</span>
          ${x.state === 'held' ? `<button class="quiet" data-r="${esc(x.tag)}">Restore</button><input type="text" data-c="${esc(x.tag)}" placeholder="${x.quarantined}" aria-label="files held, typed to confirm"><button class="danger" data-e="${esc(x.tag)}">Empty (delete)</button>` : ''}</div>`).join('')}</div>` : ''}
      </div>`;
    q('#bm-pb').oninput = e => { below = +e.target.value; q('#bm-pbv').textContent = below; drawHist(); askPlan(); };
    q('#bm-po').onchange = e => { outside = e.target.checked; askPlan(); };
    q('#bm-raw').onchange = e => { raw = e.target.checked; askPlan(); };
    q('#bm-conf').oninput = () => { q('#bm-pgo').disabled = !(plan && plan.micrographs > 0 && q('#bm-conf').value.replace(/[ ,]/g, '') === String(plan.micrographs)); };
    q('#bm-pgo').onclick = async () => {
      q('#bm-pgo').disabled = true;
      const pm = q('#bm-pmsg');
      try {
        const r = await api('/api/project/bestmics/purge', {job: j.name, confirm: q('#bm-conf').value, below, outside, n: outside ? N : undefined, min_good: minGood, raw});
        pm.textContent = `${r.tag}: ${r.moved.toLocaleString()} files of ${r.micrographs.toLocaleString()} micrographs moved (${gb(r.bytes)})${r.n_failed ? `, ${r.n_failed} failed` : ''}.`;
        await refresh();
      } catch (e) { pm.textContent = e.message; pm.classList.add('warn'); }
    };
    box.querySelectorAll('[data-r]').forEach(b => b.onclick = async () => {
      try { await api('/api/project/purged/restore', {tag: b.dataset.r}); await refresh(); } catch (e) { q('#bm-pmsg').textContent = e.message; }
    });
    box.querySelectorAll('[data-e]').forEach(b => b.onclick = async () => {
      const c = box.querySelector(`[data-c="${CSS.escape(b.dataset.e)}"]`).value;
      try { await api('/api/project/purged/empty', {tag: b.dataset.e, confirm: c}); await refresh(); } catch (e) { q('#bm-pmsg').textContent = e.message; }
    });
    drawHist(); askPlan();
  };
  const drawHist = async () => {
    const top = Math.min(goodMax, 200), cnt = new Array(top + 2).fill(0);
    C.good.forEach(v => { cnt[Math.min(v, top + 1)]++; });
    const x = cnt.map((_, i) => i);
    const Pl = await plotly(), el = q('#bm-hist');
    if (!el) return;
    await Pl.react(el, [{type: 'bar', x, y: cnt, marker: {color: x.map(v => v < below ? css('--bad') : css('--s1'))}, hovertemplate: '%{x} good: %{y} micrographs<extra></extra>'}],
      o.plotLayout(T, '', {height: 190, bargap: 0.05, margin: {l: 48, r: 10, t: 6, b: 34}, xaxis: {title: {text: 'good particles on a micrograph' + (goodMax > top ? ` (${top + 1}: ${top + 1} or more)` : ''), standoff: 2}},
        yaxis: {title: {text: 'micrographs', standoff: 2}, type: 'log'},
        shapes: [{type: 'line', x0: below - 0.5, x1: below - 0.5, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2}}]}), cfg);
    if (!el._bm) { el._bm = 1; el.on('plotly_click', ev => { if (ev.points && ev.points.length) { below = Math.round(ev.points[0].x); q('#bm-pb').value = below; q('#bm-pbv').textContent = below; drawHist(); askPlan(); } }); }
  };
  const askPlan = () => {
    clearTimeout(tPlan);
    tPlan = setTimeout(async () => {
      const el = q('#bm-plan'); if (!el) return;
      el.textContent = 'dry run…';
      try {
        plan = await api(`/api/project/bestmics/plan?job=${encodeURIComponent(j.name)}&below=${below}&outside=${outside ? 1 : 0}&n=${N}&min_good=${minGood}&raw=${raw ? 1 : 0}`);
      } catch (e) { el.textContent = e.message; return; }
      const bk = plan.by_kind || {};
      el.innerHTML = `<b>Dry run:</b> ${plan.micrographs.toLocaleString()} micrographs (${n0(plan.good_lost)} good particles${plan.picks_lost != null ? `, ${n0(plan.picks_lost)} picks` : ''})${plan.already ? `, ${plan.already.toLocaleString()} purged already` : ''}:
        ${plan.files.toLocaleString()} files, <b>${gb(plan.bytes)}</b> freed in the project (${Object.entries(bk).map(([k, v]) => `${k} ${v.files.toLocaleString()} · ${gb(v.bytes)}`).join(', ')}).
        ${!raw && plan.raw_movies ? `Raw movies: ${plan.raw_movies.toLocaleString()} more, ${gb(plan.raw_bytes)}.` : ''}
        ${plan.refused ? `<br><span class="warn">Left where they are: ${Object.entries(plan.refused_why || {}).map(([w, c]) => `${c.toLocaleString()} ${esc(w)}`).join('; ')}.</span>` : ''}
        ${plan.remote ? '<br><span class="warn">Refused on a cluster node.</span>' : ''}`;
      q('#bm-conf').dispatchEvent(new Event('input'));
    }, 250);
  };
  const refresh = async () => {
    try { const r = await api('/api/project/bestmics?job=' + encodeURIComponent(j.name)); d.quarantines = r.quarantines; purged.clear(); (r.purged || []).forEach(m => purged.add(m)); }
    catch (e) { /* the page stays */ }
    drawPurge(); drawList();
  };

  // ---------------------------------------------------------------- the micrograph table: only the visible rows drawn
  let sortK = 'rank', sortUp = true, rows = order.slice(), sel = -1;
  const val = (r, k) => k === 'rank' ? rankOf[r] : k === 'stem' ? C.stem[r] : (C[k] ? C[k][r] : null);
  const resort = () => {
    rows = order.slice();
    if (sortK !== 'rank') rows.sort((a, b) => { const x = val(a, sortK), y = val(b, sortK); if (x == null) return 1; if (y == null) return -1; return (x < y ? -1 : x > y ? 1 : 0) * (sortUp ? 1 : -1); });
    else if (!sortUp) rows.reverse();
  };
  const RH = 26;
  const cell = (r, k) => {
    const v = val(r, k);
    if (k === 'rank') return String(v + 1);
    if (k === 'stem') return `<td class="st" title="${esc(v)}">${esc(v)}</td>`;
    if (k === 'share') return v == null ? '–' : (100 * v).toFixed(0);
    if (k === 'defocus_a') return v == null ? '–' : (v / 1e4).toFixed(2);
    if (k === 'quality') return v == null ? '–' : v.toFixed(1);
    if (k === 'good' || k === 'picks') return n0(v);
    return v == null ? '–' : f1(v);
  };
  const drawList = () => {
    const box = q('#bm-list'); if (!box) return;
    const tb = box.querySelector('tbody'), tab = box.querySelector('table');
    const top = box.scrollTop, h = box.clientHeight || 400;
    const i0 = Math.max(0, Math.floor(top / RH) - 10), i1 = Math.min(rows.length, Math.ceil((top + h) / RH) + 10);
    tab.style.top = '0';
    tb.innerHTML = `<tr style="height:${i0 * RH}px"></tr>` + rows.slice(i0, i1).map(r => {
      const cls = [eligPos[r] < 0 || eligPos[r] >= N ? 'out' : '', purged.has(C.movie_id[r]) ? 'gone' : '', r === sel ? 'sel' : ''].join(' ');
      return `<tr class="pick ${cls}" data-r="${r}" style="height:${RH}px">${COLS.map(([k]) => { const c = cell(r, k); return c.startsWith('<td') ? c : `<td>${c}</td>`; }).join('')}</tr>`;
    }).join('') + `<tr style="height:${(rows.length - i1) * RH}px"></tr>`;
    box.querySelectorAll('thead th').forEach(th => { th.classList.toggle('s', th.dataset.k === sortK); th.classList.toggle('up', th.dataset.k === sortK && sortUp); });
    q('#bm-lsum').textContent = `${M.toLocaleString()} · rank, good particles and features · grey: outside the best ${N.toLocaleString()} · struck: purged · click a row to see it`;
  };
  const show = r => {
    sel = r; drawList();
    const stem = C.stem[r], v = q('#bm-view');
    v.innerHTML = `<b style="font-size:13px">${esc(stem)}</b><span class="muted" style="font-size:12px">rank ${rankOf[r] + 1} · ${n0(C.good[r])} good${C.picks ? ` of ${n0(C.picks[r])} picks` : ''} · CTF ${f1(C.ctf_fit_a ? C.ctf_fit_a[r] : null)} Å${C.ice_a ? ` · ice ${f1(C.ice_a[r])} Å` : ''}${purged.has(C.movie_id[r]) ? ' · purged' : ''}</span>
      <img alt="${esc(stem)} with its picks" src="${micUrl(stem, 1024)}">`;
    // the micrograph tools (web/mictools.js): measure, zoom, scale bar, save image; the pixel size from the micrograph's stats
    const vi = v.querySelector('img');
    if (window.CelerisMicTools) {
      let det = null;
      o.api(`/api/project/micdetail?job=${encodeURIComponent(picksJob)}&stem=${encodeURIComponent(stem)}`).then(d => { det = d; }).catch(() => {});
      CelerisMicTools.attach({el: vi, key: () => picksJob + ':' + stem, name: () => [picksJob, stem],
        apix: () => det && det.apix && det.shape && vi.naturalWidth ? det.apix * det.shape[1] / vi.naturalWidth : 0,
        full: () => ({job: picksJob, stem, lowpass: 20}), fullWidth: () => (det && det.shape ? det.shape[1] : 0),
        hires: s => { vi.src = micUrl(stem, Math.min(s, 2048)); }});
    }
    v.querySelector('img').onerror = async () => {
      try { const s = await api(`/api/project/micstate?job=${encodeURIComponent(picksJob)}&stem=${encodeURIComponent(stem)}`); v.querySelector('img').replaceWith(Object.assign(document.createElement('p'), {className: 'bm-note warn', textContent: s.message || 'not available'})); } catch (e) { /* */ }
    };
  };
  const lb = q('#bm-list');
  let raf = 0;
  lb.addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; drawList(); }); });
  lb.addEventListener('click', e => {
    const th = e.target.closest('th');
    if (th) { if (sortK === th.dataset.k) sortUp = !sortUp; else { sortK = th.dataset.k; sortUp = th.dataset.k === 'rank' || th.dataset.k === 'stem'; } resort(); drawList(); return; }
    const tr = e.target.closest('tr[data-r]'); if (tr) show(+tr.dataset.r);
  });
  lb.addEventListener('keydown', e => {
    if (!['ArrowDown', 'ArrowUp'].includes(e.key)) return;
    e.preventDefault();
    const i = Math.max(0, Math.min(rows.length - 1, rows.indexOf(sel) + (e.key === 'ArrowDown' ? 1 : -1)));
    show(rows[i]);
    if (i * RH < lb.scrollTop || (i + 1) * RH > lb.scrollTop + lb.clientHeight - RH) lb.scrollTop = Math.max(0, i * RH - lb.clientHeight / 2);
  });
  // best and worst
  const thumbs = () => {
    const picked = order.filter(r => !C.picks || (C.picks[r] || 0) > 0);
    const best = picked.slice(0, 6), worst = picked.slice(-6).reverse();
    q('#bm-thumbs').innerHTML = best.concat(worst).map((r, i) => `<figure data-r="${r}"><img loading="lazy" alt="${esc(C.stem[r])}" src="${micUrl(C.stem[r], 384)}">
      <figcaption>${i < best.length ? 'best' : 'worst'} · ${n0(C.good[r])} good · ${esc(C.stem[r])}</figcaption></figure>`).join('');
    q('#bm-thumbs').querySelectorAll('figure').forEach(f => f.onclick = () => { show(+f.dataset.r); q('#bm-view').scrollIntoView({block: 'nearest'}); });
    q('#bm-thumbs').querySelectorAll('img').forEach(im => im.onerror = () => { im.replaceWith(Object.assign(document.createElement('div'), {className: 'bm-note', textContent: 'no picture'})); });
  };

  numbers(); drawList(); drawPurge(); thumbs();
  await drawCum(); await drawRes(); await drawFeat(); await drawGroups();
  if (window.ResizeObserver) {
    let w = st.clientWidth;
    new ResizeObserver(() => { if (Math.abs(st.clientWidth - w) > 20) { w = st.clientWidth; drawCum(); } }).observe(st);
  }
}
const API = {mount, setOf, minGoodOf};
if (typeof window !== 'undefined') window.CelerisBestMics = API;
if (typeof module !== 'undefined' && module.exports) module.exports = API;      // (node: tests/test_best_micrographs.py)
})();
