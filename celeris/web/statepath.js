// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Landscape and pathway job's page (statepath.py, statepath_api.py; arithmetic in statepathgeom.js), in the order a
// reader needs it:
//   1. the result in one sentence, the facts it rests on, and "How to read this page" (folded) with the wiki link;
//   2. the landscape, interactive: the free-energy curve (1D) or surface (2D; 3D: the lowest G over the third
//      coordinate) with its bootstrap band, the states' basins, saddles and route, beside the latent model's map at
//      the pointer - a linear model's mean + modes are uploaded once (/api/project/latent/basis of the latent job, as
//      the volume explorer: volume.js setMulti lin), so moving costs one frame; click pins the point, and a click in a
//      basin also shows that state below;
//   3. the states: chips, the chosen state's map (its reconstruction, else the latent map at its centre) with the
//      model that sits in it in the dashboard's 3D viewer (openViewer + modelview.js; /api/project/statepath/scene puts
//      both on one grid, mirrored when the model fits the other hand), its numbers, files and actions, and the table;
//   4. order and anchor, what changes (tables), the route figure (two states or more), how reliable (tidy tables),
//      the symmetry copies, assumptions, details and files.
// A figure is drawn by plots.js inside a card of bounded width, never a PNG stretched over the page; a panel with
// nothing to show is left out (one state: one line says why). A job of an earlier version is shown with what
// /api/project/statepath/extras computed for it (on request, in a process of its own) - never computed on a poll.
//   CelerisPathway.mount(el, {job, file, api, withProject, openViewer, getViewer, drawFigure, theme, plotLayout, gallery,
//                             reload, open, form})
(function () {
'use strict';
const STYLE = `
.sp { display: grid; gap: var(--gap); min-width: 0; }
.sp .panel { min-width: 0; }
.sp h3 { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: baseline; }
.sp h3 .muted { font-weight: 400; font-size: 12px; }
.sp-verdict .sp-vt { font-size: 16px; line-height: 1.45; font-weight: 500; max-width: 80rem; }
.sp-facts { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.sp-fact { border: 1px solid var(--line); border-radius: 12px; padding: 1px 9px; font-size: 12px; color: var(--ink2); white-space: nowrap; font-variant-numeric: tabular-nums; }
.sp-fact b { color: var(--ink); font-weight: 600; }
.sp-fact.good { border-color: var(--good, #59c26e); } .sp-fact.warn { border-color: var(--serious); color: var(--serious); }
.sp-vm { color: var(--ink2); font-size: 13px; line-height: 1.5; margin: 8px 0 0; max-width: 80rem; }
details.sp-how { margin-top: 8px; }
details.sp-how > summary, details.sp-fold > summary { cursor: pointer; font-weight: 600; font-size: 13.5px; padding: 2px 0; }
details.sp-how ul { margin: 6px 0 0; padding-left: 18px; color: var(--ink2); font-size: 13px; line-height: 1.5; max-width: 80rem; }
details.sp-how li { margin: 3px 0; }
.sp-old { border-left: 3px solid var(--serious); padding-left: 10px; }
.sp-ex { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); align-items: stretch; }
@container jp (max-width: 56rem) { .sp-ex { grid-template-columns: minmax(0, 1fr); } }
.sp-pw { position: relative; min-width: 0; height: clamp(300px, calc(var(--hero-h, 700px) * .52), 480px); }
.sp-pw .sp-plot { position: absolute; inset: 0; cursor: crosshair; }
.sp-x { position: absolute; pointer-events: none; display: none; }
.sp-x.line { width: 0; border-left: 1.5px solid var(--data, #3ccfe0); }
.sp-x.dot { width: 12px; height: 12px; margin: -6px 0 0 -6px; border-radius: 50%; border: 2px solid var(--data, #3ccfe0); box-shadow: 0 0 0 2px #000a; }
.sp-x.dot.pin { background: var(--data, #3ccfe0); }
.sp-v3 { position: relative; min-width: 0; height: clamp(300px, calc(var(--hero-h, 700px) * .52), 480px); background: #000; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.sp-v3 canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; cursor: grab; }
.sp-v3.busy::before { content: "Loading the latent model's mean and modes…"; position: absolute; inset: 0; display: grid; place-items: center; z-index: 1; color: var(--ink2); font-size: 13px; }
.sp-v3 .sp-note { position: absolute; inset: 0; display: grid; place-items: center; padding: 16px; text-align: center; margin: 0; }
.sp-hud { position: absolute; left: 8px; right: 8px; bottom: 6px; font-size: 11.5px; color: #cfd5de; pointer-events: none; text-shadow: 0 1px 2px #000; font-variant-numeric: tabular-nums; }
.sp-cap { position: absolute; left: 8px; top: 6px; right: 8px; font-size: 11.5px; color: #cfd5de; pointer-events: none; text-shadow: 0 1px 2px #000; }
.sp-read { font-size: 12.5px; color: var(--ink2); font-variant-numeric: tabular-nums; min-height: 1.4em; margin-top: 4px; }
.sp-read b { color: var(--ink); font-weight: 600; }
.sp-read .x { color: var(--serious); }
.sp-bar { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin-top: 8px; font-size: 12.5px; }
.sp-bar .grow { flex: 1; }
.sp-bar label { display: inline-flex; align-items: center; gap: 5px; color: var(--ink2); }
.sp-bar input[type=range] { width: clamp(6rem, 14cqi, 12rem); }
.sp-chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.sp-chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--line); border-radius: 14px; padding: 3px 11px; font-size: 12.5px; background: var(--surface); color: var(--ink); cursor: pointer; font-variant-numeric: tabular-nums; }
.sp-chip.on { border-color: var(--data, #3ccfe0); background: var(--data-dim, #0f2e35); }
.sp-chip .muted { font-size: 11.5px; }
.sp-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; flex: none; }
.sp-sv { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); margin-top: 8px; }
.sp-svhost { min-width: 0; min-height: 12rem; }
.sp-sinfo { display: grid; gap: 4px 14px; grid-template-columns: repeat(auto-fit, minmax(min(100%, 20rem), 1fr)); font-size: 12.5px; }
.sp-sinfo dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 3px 10px; margin: 0; }
.sp-sinfo dt { color: var(--ink3); } .sp-sinfo dd { margin: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.sp-acts { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.sp-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.sp-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.sp-t td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.sp-t th:first-child, .sp-t td:first-child { text-align: left; }
.sp-t td.l, .sp-t th.l { text-align: left; }
.sp-t td.w { white-space: normal; min-width: 12rem; }
.sp-t tr.on td { background: var(--data-dim, #0f2e35); }
.sp-t tr.used td { background: var(--you-dim); }
.sp-t tr[data-k] { cursor: pointer; }
.sp-t td.no { color: var(--serious); }
.sp-tw { overflow-x: auto; }
.sp-note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin: 6px 0 0; }
.sp-cards { display: grid; gap: var(--gap); grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr)); align-items: start; }
.sp-cards h4 { margin: 0 0 6px; font-size: 13px; font-weight: 600; }
.sp-caveats { margin: 8px 0 0; padding-left: 18px; color: var(--ink2); font-size: 12.5px; line-height: 1.45; }
.sp-route { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; margin: 2px 0 4px; overflow-wrap: anywhere; }
.sp-anchor { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 8px; font-size: 12.5px; }
.sp-anchor select { max-width: 12rem; }
.sp-dl { display: flex; flex-wrap: wrap; gap: 6px; }
.sp-fig { max-width: 62rem; }
.sp-bars { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin-bottom: 6px; }
.sp-bars input[type=range] { flex: 1 1 10rem; min-width: 8rem; }
.sp-fr { font-variant-numeric: tabular-nums; width: 11rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sp-mini { display: flex; flex-wrap: wrap; gap: 4px; }
.sp-mini .sp-tag { border: 1px solid var(--line); border-radius: 10px; padding: 0 7px; font-size: 11.5px; white-space: nowrap; }
.sp-mini .sp-tag.no { border-color: var(--serious); color: var(--serious); }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const isn = v => typeof v === 'number' && Number.isFinite(v);
const num = (v, d = 2) => isn(v) ? v.toFixed(d) : '–';
const pm = (v, e, d = 2) => isn(v) ? `${num(v, d)}${isn(e) ? ` ± ${num(e, d)}` : ''}` : '–';
const pct = (v, e, d = 1) => isn(v) ? `${(100 * v).toFixed(d)}${isn(e) ? ` ± ${(100 * e).toFixed(d)}` : ''} %` : '–';
const big = n => isn(n) ? n.toLocaleString() : '–';
const cname = (c, n, k = 34) => `${esc(c)}${n ? ` <span class="muted">${esc(n.length > k ? n.slice(0, k - 1) + '…' : n)}</span>` : ''}`;
const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const enc = encodeURIComponent;
const pref = (k, d) => { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } };
const keep = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* no storage */ } };
const G_CAP = 12;                  // statepath.G_CAP: free energies at or above it are not resolved

function routeText(S) {
  const r = S.route || [];
  if (r.length < 2) return 'one state';
  return r.map(x => `state ${x}`).join(S.directed ? ' → ' : ' – ');
}

// a job of an earlier version with its extras: the corrected numbers over the job's own
function merged(S, X) {
  if (!X) return S;
  const D = Object.assign({}, S);
  for (const k of ['class_table', 'saddles', 'verdict', 'sensitivity', 'uncertainty', 'observed_barriers', 'route_profile', 'assumptions', 'class_table_note', 'experimental'])
    if (X[k] !== undefined) D[k] = X[k];
  if (X.class3d) D.class3d = X.class3d;
  if (S.models || X.models) D.models = Object.assign({}, S.models || {}, X.models || {});
  return D;
}

// a state's colour: the volume explorer's category colours (latentgeom.js), state k (1-based)
const colour = k => { const G = window.CelerisLatentGeom; return G ? `rgb(${G.catColor(k - 1).join(',')})` : '#3987e5'; };
const colourA = (k, a) => { const G = window.CelerisLatentGeom; return G ? `rgba(${G.catColor(k - 1).join(',')},${a})` : `rgba(57,135,229,${a})`; };

// "How to read this page": what the numbers and the pictures mean, in plain words (the wiki has the equations)
function howTo(S, P, nb) {
  const d = S.dims || 1, floor = num(P.min_barrier_kt ?? 0.5, 2);
  return `<details class="sp-how" id="sphow"><summary>How to read this page</summary><ul>
    <li><b>Free energy.</b> The ${d === 1 ? 'curve' : 'surface'} is G = −kT ln p, where p is the density of the particles' coordinates in the latent model (after the measurement noise of each particle is deconvolved). Low G means many particles; 1 kT more means e ≈ 2.7 times fewer.</li>
    <li><b>Error band.</b> ± 1 standard deviation of G over bootstrap replicas (micrographs resampled). The dashed curve is the measured coordinates' own density without the deconvolution: its dips are shallower.</li>
    <li><b>States, basins and barriers.</b> A state is a basin of G (shaded and numbered): a minimum separated from its neighbours by a dip in density of at least the dip floor (${floor} kT for this job). A saddle (▼ / ×) is the lowest point between two basins; its height above a basin is the depth of the dip, not a kinetic barrier, since rates need a pre-factor these data do not measure.</li>
    <li><b>Route.</b> The states are joined by their distances in the latent space (or in the order set in the job), by straight lines between their centres. G along the route is read off the landscape; it does not choose which states are joined.</li>
    <li><b>Populations.</b> A state's population is its share of the density. ΔG = −kT ln (population / the largest population) holds only under the equilibrium assumption below.</li>
    <li><b>The map beside the landscape</b> is the latent model's map at the point under the pointer: moving along the coordinate shows what the coordinate changes (coloured by the change from the mean when <i>By change</i> is on). Click to pin a point; a click in a basin also shows that state's own map${nb ? ' and model' : ''} under <i>States</i>. Outside the measured range the map is extrapolated.</li>
    <li><b>Assumption.</b> The particles were in equilibrium before vitrification and cooling froze that ensemble faster than the states exchange (equilibrium quench). The order of the states along the route has no direction unless an end is anchored.</li>
    </ul><p class="sp-note"><a href="/docs/wiki/statepathway" target="_blank" rel="noopener">How it works</a>: the model, the deconvolution, the uncertainty and the pitfalls, with the equations.</p></details>`;
}

async function mount(st, o) {
  if (!document.getElementById('sp-style')) {
    const s = document.createElement('style'); s.id = 'sp-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S0 = j.summary || {}, P = j.params || {};
  const files = j.files || [];
  const base = p => p.split('/').pop().replace(/^j\d+_/, '');      // (result files carry the jNNN_ prefix)
  const has = n => files.find(f => base(f.path) === n && !/\/frames\//.test(f.path) && !/statepath_view/.test(f.path));
  const v2 = (S0.version || 1) >= 2;
  // set before the first await: dash.js's Results grid reads it right after mount starts. Every figure is drawn here
  // (the interactive landscape, the route figure) or replaced by a table (states, changes); All figures keeps them.
  j._heroFigs = ['route.png', 'changes.png', 'landscape.png', 'states.png'].map(has).filter(Boolean).map(f => f.path);
  const withProject = o.withProject || (u => u);
  let xs = null;
  if (!v2) { try { xs = await o.api(`/api/project/statepath/extras?job=${enc(j.name)}`); } catch (e) { xs = {status: 'none', error: e.message}; } }
  const X = xs && xs.status === 'ready' ? xs.data : null;
  const S = merged(S0, X);
  const routeFig = v2 ? has('route.png') : (X && X.route_figure ? {path: X.route_figure, extra: true} : null);
  // M: the models an older job fitted itself; PR: a newer job's presence (the input model docked once,
  // the same placement measured in every state's map; its models are a Model along a motion job: S.models_job)
  const T = S.class_table || [], M = S.models || null, PR = M ? null : (S.presence || null), MP = M || PR, route = S.route || [];
  const nb = T.length;
  const ends = route.length >= 2 ? [route[0], route[route.length - 1]] : [];
  const occ = (MP && MP.occupancy) || {};
  const chains = Object.keys(occ);
  const kcal = S.kt_kcal || 0.55;
  const axes = S.axes || [];
  const axisName = axes.map(a => a.label).join(' × ') || 'the coordinates';
  const V = S.verdict || null;
  const MR = (MP && MP.route) || {};
  const resA = MR.frames_res_a || (MP && MP.frames_res_a);
  const unit = S.copies ? 'symmetry copies' : 'particles';
  const pmax = Math.max(...T.map(r => r.population || 0), 1e-9);
  const top = T.find(r => r.population === pmax);
  const linear = (S.latent_kind || 'linear') === 'linear';

  // ---------- 1. the result in one sentence, the facts, how to read it
  const U = S.uncertainty || {}, SV = S.sensitivity || null;
  const mb = (SV && SV.min_barrier) || [], smo = (SV && SV.smoothing) || [];
  const allSame = mb.concat(smo).every(r => r.states === nb);
  const facts = [];
  facts.push(`<span class="sp-fact"><b>${nb}</b> state${nb === 1 ? '' : 's'}</span>`);
  facts.push(`<span class="sp-fact"><b>${big(S.used || S.particles)}</b> ${unit}${S.copies ? ` of ${big(S.copies.particles)} particles` : ''}</span>`);
  facts.push(`<span class="sp-fact">${esc(axisName)} of <a href="#" data-open="${esc(S.latent || '')}">${esc(S.latent || '–')}</a></span>`);
  if (S.temperature_k) facts.push(`<span class="sp-fact">${esc(S.temperature_k)} K · 1 kT = ${num(kcal, 3)} kcal/mol</span>`);
  if (U.halves_found) facts.push(`<span class="sp-fact ${U.halves_found.every(Boolean) ? 'good' : 'warn'}">${U.halves_found.every(Boolean) ? 'both half sets find it' : U.halves_found.some(Boolean) ? 'one half set finds it' : 'no half set alone finds it'}</span>`);
  if (U.bootstrap) facts.push(`<span class="sp-fact ${U.bootstrap_found >= 0.9 * U.bootstrap ? 'good' : 'warn'}">${big(U.bootstrap_found)} of ${big(U.bootstrap)} bootstrap replicas</span>`);
  if (SV) facts.push(`<span class="sp-fact ${allSame ? 'good' : 'warn'}">${allSame ? 'same states at every dip floor and smoothing tried' : 'the number of states depends on the settings (see How reliable)'}</span>`);
  let meaning = '';
  if (nb === 1) {
    const at = mb.map(r => num(r.min_barrier_kt, 2)).join(', '), ws = smo.map(r => num(r.smooth, 1)).join(', ');
    meaning = `One state: along ${esc(axisName)} the ${unit}' coordinates form a single basin at this precision, so there is no route, order or barrier to report.`
      + (SV ? (allSame ? ` Every dip floor tried (${at} kT) and every smoothing width (${ws} grid points) gives one state.`
        : ` Other settings give other numbers of states: see <i>How reliable</i>.`) : '')
      + ' The landscape still shows where the coordinates lie and how the latent map changes along them; the state\'s own map is under <i>States</i>.';
  } else if (V) meaning = 'Populations are the headline: a free-energy difference (−kT ln of their ratio) needs the equilibrium assumption.';
  if (X) meaning += ` Recomputed ${esc(X.made || '')} from this job's files with the corrected error analysis; the job itself reported ${T.map(r => `state ${r.cls} ${pct(r.population_in_job, r.population_err_in_job)}`).join(', ')}.`;
  let head = '';
  if (V || nb) head = `<div class="panel sp-verdict"><div class="sp-vt">${esc(V ? V.text : `${nb} states`)}</div>
      <div class="sp-facts">${facts.join('')}</div>${meaning ? `<p class="sp-vm">${meaning}</p>` : ''}${howTo(S, P, !!MP)}</div>`;
  if (!v2 && !X) {
    const run = xs && xs.status === 'running', fail = xs && xs.status === 'failed';
    head += `<div class="panel sp-old"><h3>Made before the corrected analysis</h3>
      <p class="sp-note">This job held each state's boundary fixed when it estimated errors (on a flat ridge that leaves out most of the uncertainty), measured chain presence on the latent maps rather than the states' own reconstructions, and has no sensitivity test or route figure. They can be computed from its files on the CPU (about a minute for a ribosome; nothing of the job changes).</p>
      <div class="sp-anchor"><button type="button" id="spextra"${run ? ' disabled' : ''}>${run ? 'Computing…' : fail ? 'Try again' : 'Compute the corrected analysis'}</button>
      <span class="muted" id="spxlog">${esc(run ? (xs.log || []).slice(-1)[0] || '' : fail ? (xs.error || '').split('\n')[0] : '')}</span></div></div>`;
  }

  // ---------- 2. the landscape beside the latent map
  const landFile = has('landscape.json');
  const exHtml = landFile ? `<div class="panel" id="spexp"><h3>Landscape <span class="muted">G / kT over ${esc(axisName)} · move the pointer: the latent model's map there · click: pin</span></h3>
      <div class="sp-bar" style="margin:0 0 8px">
        <span class="sp-chips">${T.map(r => `<button type="button" class="sp-chip" data-go="${r.cls}" title="the latent map at state ${r.cls}'s centre (and its own map under States)"><span class="sp-dot" style="background:${colour(r.cls)}"></span>State ${r.cls} <span class="muted">${pct(r.population, null, 1)}</span></button>`).join('')}
          <button type="button" class="sp-chip" data-go="0" title="every coordinate 0: the latent model's mean map">Mean</button></span>
        <span class="grow"></span>
        ${linear ? `<label>Level <input type="range" id="splv_l" min="0" max="1000" aria-label="contour level of the latent map"></label>
        <span class="seg" role="radiogroup" aria-label="contour level as the map changes"><button type="button" role="radio" data-lvm="fixed" title="one density level for every point: a part that loses density shrinks">Fixed</button><button type="button" role="radio" data-lvm="follow" title="the level that encloses the same volume as the mean at this level">Same volume</button></span>
        <label class="tog" style="margin:0" title="colour the surface by the change from the mean: warm = more density, blue = less"><input type="checkbox" id="splchg"> By change</label>` : ''}
      </div>
      <div class="sp-ex">
        <div><div class="sp-pw" id="sppw"><div class="sp-plot" id="spland" aria-label="free-energy landscape"></div><div class="sp-x line" id="spxl"></div><div class="sp-x dot" id="spxd"></div></div>
          <div class="sp-read" id="spread" aria-live="polite"></div></div>
        <div class="sp-v3" id="spv3">${linear ? '<canvas id="splv" aria-label="the latent model\'s map at the chosen point"></canvas><div class="sp-cap" id="splcap"></div><div class="sp-hud" id="splhud"></div>'
          : '<p class="sp-note">The latent model is nonlinear: its maps are computed on the server, not at the pointer here. Choose a state under <i>States</i> to see its map.</p>'}</div>
      </div></div>` : '';

  // ---------- 3. the states: chips, the chosen state's map and model, its numbers, the table
  const order = route.length ? route : T.map(r => r.cls);
  const rows = order.map(k => T.find(r => r.cls === k)).filter(Boolean);
  const mst = (M && M.states) || [];
  const smap = k => (S.state_maps || [])[k - 1] || {};
  const absentOf = k => chains.filter(c => occ[c].present && occ[c].present[k - 1] === false && occ[c].present.some(Boolean));
  const tableHtml = `<div class="sp-tw"><table class="sp-t" id="spstab"><thead><tr><th>state</th><th>population</th><th title="the population of each half set analysed alone">half sets</th><th title="5-95 % of the bootstrap replicas' populations">bootstrap</th>
      <th title="−ln of the population ratio to the most populated state; under the equilibrium assumption">ΔG (kT)</th><th>ΔG (kcal/mol)</th><th title="particles whose probability of this state is at least the core threshold">core ${unit}</th>
      <th title="corrected masked FSC 0.143 of the core's reconstruction">map</th>${MP ? '<th class="l">model</th>' : ''}<th title="the basin's centre on the coordinates">centre</th></tr></thead><tbody>
      ${rows.map(r => {
        const k = r.cls, ms = mst.find(x => x.state === k) || {}, sm = smap(k);
        const half = (r.population_halves || []).length === 2 ? `${pct(r.population_halves[0], null, 1)} / ${pct(r.population_halves[1], null, 1)}` : '–';
        const boot = r.population_boot_range ? `${pct(r.population_boot_range[0], null, 1)} – ${pct(r.population_boot_range[1], null, 1)}` : '–';
        const model = M ? `${esc(ms.level || r.model_level || '–')}${isn(ms.cc_mask ?? r.cc_mask) ? ` · CC_mask ${num(ms.cc_mask ?? r.cc_mask, 3)}` : ''}${isn(ms.q_mean ?? r.q_mean) ? ` · Q ${num(ms.q_mean ?? r.q_mean, 3)}` : ''}`
          : PR ? (absentOf(k).length ? `absent: ${absentOf(k).slice(0, 6).map(esc).join(', ')}` : 'every chain present') : '';
        return `<tr data-k="${k}" tabindex="0"><td><span class="sp-dot" style="background:${colour(k)};margin-right:6px"></span>${k}${S.first === k ? ' <span class="muted">first</span>' : ''}</td>
          <td>${pct(r.population, r.population_err)}</td><td>${half}</td><td>${boot}</td><td>${pm(r.dG_kT, r.dG_err_kT)}</td>
          <td>${isn(r.dG_kT) ? pm(r.dG_kT * kcal, isn(r.dG_err_kT) ? r.dG_err_kT * kcal : null) : '–'}</td><td>${big(r.particles)}${isn(r.share) ? ` <span class="muted">(${pct(r.share, null, 1)})</span>` : ''}</td>
          <td>${r.resolution_a ? `${num(r.resolution_a)} Å${isn(sm.resolution_unmasked_a || r.resolution_unmasked_a) ? ` <span class="muted">(unmasked ${num(sm.resolution_unmasked_a || r.resolution_unmasked_a)})</span>` : ''}` : '<span class="muted">latent map</span>'}</td>
          ${MP ? `<td class="l">${model}</td>` : ''}<td>${(r.centre || []).map(x => num(x)).join(', ')}</td></tr>`;
      }).join('')}</tbody></table></div>
      ${S.class_table_note ? `<p class="sp-note">${esc(S.class_table_note)}</p>` : ''}
      ${S.experimental ? `<p class="sp-note warn"><b>Experimental:</b> ${esc(S.experimental)}</p>` : ''}`;
  const hasTrace = !!(M && has('model_trace.json') && window.CelerisMorph);
  const statesHtml = nb ? `<div class="panel" id="spstates"><h3>States <span class="muted">${nb === 1 ? "the state's map" : "each state's map"}${MP ? ' with the model that sits in it' : ''} · click a state</span></h3>
      <div class="sp-bar" style="margin-top:2px">
        <span class="sp-chips" role="radiogroup" aria-label="the state shown">${rows.map(r => `<button type="button" class="sp-chip" role="radio" data-st="${r.cls}"><span class="sp-dot" style="background:${colour(r.cls)}"></span>State ${r.cls} <span class="muted">${pct(r.population, null, 1)}${r.resolution_a ? ` · ${num(r.resolution_a)} Å` : ''}</span></button>`).join('')}
          ${hasTrace ? '<button type="button" class="sp-chip" role="radio" data-st="route" title="the models fitted along the route, played frame by frame">Models along the route</button>' : ''}</span>
        <span class="grow"></span>
        <span id="spmodelctl" hidden><label>Model <span class="seg" role="radiogroup" aria-label="model style">${[['ribbon', 'Ribbon'], ['sticks', 'Sticks'], ['off', 'Off']].map(([k, l]) => `<button type="button" role="radio" data-mm="${k}">${l}</button>`).join('')}</span></label>
          <label>Map <span class="seg" role="radiogroup" aria-label="map surface">${[['transparent', 'See-through'], ['solid', 'Solid'], ['mesh', 'Mesh']].map(([k, l]) => `<button type="button" role="radio" data-ms="${k}">${l}</button>`).join('')}</span></label></span>
      </div>
      <div class="sp-sv"><div class="sp-sinfo" id="spsinfo"></div><div class="sp-svhost" id="sphost"></div><div id="sproutebar"></div></div>
      ${nb === 1 ? `<p class="sp-note">One state: nothing changes between states, so there is no comparison of chains, models or contacts to show.${axes.length === 1 && o.form ? ' The motion within the basin along its mode can still be followed with a model: a Model along a motion job on this job takes bins along the mode as its frames.' : ''}</p>
        ${axes.length === 1 && o.form ? '<div class="sp-acts"><button type="button" class="quiet" id="spmm1" title="a Model along a motion job with this job as its frames (bins along its mode)">Model along the mode…</button></div>' : ''}` : ''}
      <details class="sp-fold" style="margin-top:8px" ${nb > 1 ? 'open' : ''}><summary>The states in numbers</summary>${tableHtml}</details></div>` : '';

  // ---------- 4. order and anchor (two states or more)
  const anchorHtml = ends.length ? `<div class="panel"><h3>Order</h3><div class="sp-route" id="sproute">${esc(routeText(S))}</div>
      <p class="sp-note" id="spreason">${esc(S.direction_reason || '')}</p>
      <div class="sp-anchor"><span>Anchor:</span>
        ${ends.map(k => `<button type="button" class="quiet" data-anchor="${k}" title="the user knows this state comes first (e.g. the apo state, or a chain that binds later is absent)">state ${k} first</button>`).join('')}
        ${chains.length ? `<span>or the end with chain</span><select id="spchain">${chains.map(c => `<option value="${esc(c)}"${P.anchor_chain === c ? ' selected' : ''}>${esc(c)}${occ[c].name ? ` · ${esc(occ[c].name.slice(0, 24))}` : ''}</option>`).join('')}</select>
          <select id="spend"><option value="first"${P.anchor_chain_end !== 'last' ? ' selected' : ''}>first</option><option value="last"${P.anchor_chain_end === 'last' ? ' selected' : ''}>last</option></select>
          <button type="button" class="quiet" id="spchainset">Use</button>` : ''}
        ${S.directed ? '<button type="button" class="quiet" id="spclear">Clear anchor</button>' : ''}</div>
      <p class="sp-note">${esc(S.no_arrow_note || '')}</p></div>` : '';
  const modelsHtml = route.length >= 2 ? `<div class="panel"><h3>Models of the states</h3><p class="sp-note">An atomic model fitted into each state's ${(S.state_maps || []).some(Boolean) ? 'reconstruction (its own particles, half maps: cross-validated, with a noise floor for what changes)' : 'map'} in the route's order, as a Model along a motion job: bodies, hinges, interfaces, and the hydrogen bonds, salt bridges and contacts that change from state to state.</p>
      ${S.models_job ? `<p class="sp-note">This job queued <a href="#" id="spmmjob">${esc(S.models_job)}</a> with its model.</p>` : S.models_note ? `<div class="warn">${esc(S.models_note)}</div>` : ''}
      <div class="sp-dl"><button type="button" id="spmm"${S.models_job ? ' class="quiet"' : ''}>${S.models_job ? 'Models of the states again…' : 'Models of the states'}</button></div><div id="spmmmsg"></div></div>` : '';

  // ---------- 5. what changes (two states or more; tables)
  const sad = S.saddles || [];
  const obs = S.observed_barriers || [];
  let changesHtml = '';
  if (MP && nb > 1) {
    const bodies = (MR.motion && MR.motion.bodies) || [];
    const bn = MP.bodies_named || [];
    const bodyRows = bn.map(b => {
      const mb_ = bodies.find(x => x.body === b.body);
      const ang = mb_ ? mb_.angle_deg[mb_.angle_deg.length - 1] : b.angle_deg;
      return `<tr><td>${b.body}</td><td>${big(b.residues)}</td><td>${(b.relative_to || '').startsWith('the map frame') ? 'reference' : `${num(ang, 1)}°`}</td>
        <td class="l w">${b.chains.slice(0, 6).map(c => `${cname(c.chain, c.name, 26)} ${Math.round(100 * c.share)} %`).join(' · ')}${b.chains.length > 6 ? ` · <span class="muted">${b.chains.length - 6} more</span>` : ''}</td></tr>`;
    }).join('');
    const cm = (MP.chain_motions || []).slice(0, 10);
    const var_ = (MP.occupancy_varying || []).slice(0, 14)        // (older jobs without extras: chain names)
      .map(v => typeof v === 'string' ? {chain: v, name: (occ[v] || {}).name, level: (occ[v] || {}).states} : v);
    const ch = MP.changes || {}, steps = ch.steps || [], fl = ch.floor;
    const incl = (v, i) => { const x = ((occ[v.chain] || {}).inclusion || [])[i]; return isn(x) ? `; ${Math.round(100 * x)} % of its atoms inside the state map's contour` : ''; };
    const stepRow = (lab, x) => `<tr><td>${lab}</td><td>${num(x.rms_a)} Å</td><td>${num(x.spring_rms_a)} Å</td><td>${big(x.chain_pairs_changed)}</td><td>${big(x.residue_pairs_formed)} / ${big(x.residue_pairs_broken)}</td><td>${isn(x.buried_median_abs_change_a2) ? `${num(x.buried_median_abs_change_a2, 0)} Å²` : '–'}</td></tr>`;
    const parts = [];
    if (bn.length) parts.push(`<div class="panel"><h3>Rigid bodies <span class="muted">found from the models' motion along the route</span></h3><div class="sp-tw"><table class="sp-t"><thead><tr><th>body</th><th>residues</th><th title="turn from the first frame at the route's end, relative to body 1 (a lower bound)">turn</th><th class="l">chains (share of each chain in the body)</th></tr></thead><tbody>${bodyRows}</tbody></table></div>
        ${(MP.split_chains || []).length ? `<p class="sp-note">Chains split between bodies: ${MP.split_chains.slice(0, 8).map(c => `${cname(c.chain, c.name, 24)} (${Object.entries(c.shares).map(([b, s]) => `body ${b} ${Math.round(100 * s)} %`).join(', ')})`).join('; ')}.</p>` : ''}</div>`);
    if (cm.length) parts.push(`<div class="panel"><h3>Chains moving within their body <span class="muted">${esc(MP.chain_motion_reference || '')}</span></h3><div class="sp-tw"><table class="sp-t"><thead><tr><th>chain</th><th>body</th><th title="share of the chain's residues in that body">in body</th><th>turn</th><th>shift</th><th title="rms of the chain's residues about its own rigid motion">rms after fit</th></tr></thead><tbody>
        ${cm.map(c => `<tr><td>${cname(c.chain, c.name, 26)}</td><td>${c.body}</td><td>${Math.round(100 * c.share_in_body)} %</td><td>${num(c.angle_deg, 1)}°</td><td>${num(c.translation_a, 1)} Å</td><td>${num(c.rms_after_fit_a, 1)} Å</td></tr>`).join('')}</tbody></table></div>
        <p class="sp-note">Turns between the two most different frames of the route; lower bounds, like every angle here.</p></div>`);
    if (var_.length) parts.push(`<div class="panel"><h3>Chains whose density changes <span class="muted">${esc(MP.occupancy_source || '')}</span></h3><div class="sp-tw"><table class="sp-t"><thead><tr><th>chain</th>${T.map(r => `<th title="density in the chain's zone of state ${r.cls}'s map / the typical chain's">state ${r.cls}</th>`).join('')}</tr></thead><tbody>
        ${var_.map(v => `<tr><td>${cname(v.chain, v.name, 30)}</td>${(v.level || v.states || []).map((x, i) => `<td class="${v.present && v.present[i] === false ? 'no' : ''}" title="level ${num(x)}${incl(v, i)}">${num(x)}${v.present && v.present[i] === false ? ' absent' : ''}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
        <p class="sp-note">${M ? "Mean density in each chain's zone of that state's own fitted model (so a chain that only moves keeps its density)" : "Mean density in each chain's zone of the docked input model, one placement for every state (the maps low-passed, so a chain that moves a few Å keeps most of it)"}, divided by the typical chain's in the same map. Absent: below half the chain's highest level, or below a quarter of the typical chain.${PR ? ' The share of the chain’s atoms inside each state map’s contour is in each cell’s tooltip.' : ''}</p></div>`);
    else if (PR) parts.push(`<div class="panel"><h3>Chains in the states <span class="muted">${esc(PR.occupancy_source || '')}</span></h3><p class="sp-note">${big(chains.length)} chain${chains.length === 1 ? '' : 's'} of the docked input model measured in every state: none changes its density between the states.</p></div>`);
    if (steps.length) parts.push(`<div class="panel"><h3>State to state <span class="muted">against what fitting alone changes</span></h3><div class="sp-tw"><table class="sp-t"><thead><tr><th></th><th>rms</th><th title="rms change of a 15 Å elastic-network spring">spring rms</th><th title="chain pairs whose residue contacts change">chain pairs</th><th>contacts made / lost</th><th title="median absolute change of a chain pair's buried area">buried |Δ|</th></tr></thead><tbody>
        ${steps.map(x => stepRow(`${x.a} → ${x.b}`, x)).join('')}${fl ? stepRow(`<span class="muted">fit alone (input → ${fl.state})</span>`, fl) : ''}</tbody></table></div>
        <p class="sp-note">“Fit alone” is the docked input model against the state the fit started in: how much these measures move from fitting the same particles' map. A step no larger than it is not a change of the structure.${ch.clashes ? ` Clashes: input ${big(ch.clashes.input)}, states ${(ch.clashes.states || []).map(big).join(' / ')}.` : ''}</p></div>`);
    if (parts.length) changesHtml = `<div><h3 style="margin:0 0 6px">What changes between the states</h3><div class="sp-cards">${parts.join('')}</div></div>`;
  }
  // the route figure (two states or more): G, the bodies' turns and the chains' density on one x, at a bounded width
  const caveats = [];
  if (M && (MR.motion || M.bodies_named)) caveats.push(`Angles and displacements are lower bounds: the model is fitted into the latent model's maps${resA ? ` at ${num(resA, 0)} Å` : ''} with restraints (rigid bodies at twice that resolution, an elastic network, each frame from its neighbour), so it follows the maps only part of the way.`);
  if (MR.density) caveats.push('The chains’ density is that of the latent maps (exact for a linear model: the map is linear in the coordinate). Below zero, or outside the measured coordinates’ 1–99 % range (shaded), the map is extrapolated: it shows the direction of the change, not a structure.');
  if (sad.length) caveats.push(`The dip in G is in the density of particles along ${esc(axisName.toLowerCase())}, not a kinetic barrier (rates need a pre-factor these data do not measure)${obs.length ? `; without the noise deconvolution (dashed) it is ${obs.map(x => `${num(x.barrier_from_a_kT)} / ${num(x.barrier_from_b_kT)} kT`).join(', ')}` : ''}.`);
  const routeHtml = routeFig && nb > 1 ? `<div class="panel"><h3>Along the route <span class="muted">${esc(axisName)} · ${big(S.used || 0)} ${unit}</span></h3>
      <div class="sp-fig" id="sproutefig"></div>${caveats.length ? `<ul class="sp-caveats">${caveats.map(c => `<li>${c}</li>`).join('')}</ul>` : ''}</div>` : '';

  // ---------- 6. how reliable: tidy tables
  const rel = [];
  if (U.method) rel.push(`<div><h4>Half sets and bootstrap</h4><p class="sp-note" style="margin:0">${U.halves_found ? (U.halves_found.every(Boolean) ? 'Both half sets, each analysed alone, find these states' : U.halves_found.some(Boolean) ? 'Only one half set, analysed alone, finds these states' : 'Neither half set alone finds these states') : ''}${U.bootstrap ? `; ${U.bootstrap_found} of ${U.bootstrap} bootstrap replicas (micrographs resampled) do` : ''}. Errors: the larger of the bootstrap spread and half the difference between the halves, each replica and half with its own boundary between the states.</p></div>`);
  if (SV) {
    const bd = SV.boundary || [];
    const used = r => Math.abs(r.min_barrier_kt - (P.min_barrier_kt ?? 0.5)) < 1e-9;
    rel.push(`<div><h4>Sensitivity <span class="muted" style="font-weight:400">states found with other settings</span></h4>
      <div class="sp-tw"><table class="sp-t"><thead><tr><th>dip floor (kT)</th><th>states</th></tr></thead><tbody>
        ${mb.map(r => `<tr${used(r) ? ' class="used"' : ''}><td>${num(r.min_barrier_kt, 2)}${used(r) ? ' <span class="muted">(this job)</span>' : ''}</td><td class="${r.states !== nb ? 'no' : ''}">${r.states}</td></tr>`).join('')}</tbody></table></div>
      <div class="sp-tw" style="margin-top:8px"><table class="sp-t"><thead><tr><th>smoothing (grid points)</th><th>states</th>${T.map(r => `<th>state ${r.cls}</th>`).join('')}</tr></thead><tbody>
        ${smo.map(r => { const u = Math.abs(r.smooth - (S.smoothing || 0)) < 1e-9; return `<tr${u ? ' class="used"' : ''}><td>${num(r.smooth, 1)}${u ? ' <span class="muted">(used)</span>' : ''}</td><td class="${r.states !== nb ? 'no' : ''}">${r.states}</td>${(r.populations || []).map(p => `<td>${pct(p)}</td>`).join('')}</tr>`; }).join('')}</tbody></table></div>
      <p class="sp-note">The number of states at other dip floors and smoothing widths, with the populations' boundaries flooded from the same minima. Highlighted: this job's settings; red: a different number of states.</p>
      ${bd.length ? `<p class="sp-note">Where the boundary lies: the free energy is within 0.25 / 0.5 kT of the saddle over a stretch of the coordinate. Had the boundary been anywhere in it, ${bd.filter(x => x.within_kT === 0.25).map(x => `state ${x.a} would hold ${pct(x.population_a[0])}–${pct(x.population_a[1])}`).join('; ')} (0.25 kT) and ${bd.filter(x => x.within_kT === 0.5).map(x => `${pct(x.population_a[0])}–${pct(x.population_a[1])}`).join('; ')} (0.5 kT).</p>` : ''}</div>`);
  }
  if (S.class3d && !S.class3d.error) {
    const c3 = S.class3d;
    rel.push(`<div><h4>Against <a href="#" data-open="${esc(c3.job)}">${esc(c3.job)}</a> <span class="muted" style="font-weight:400">reported, not forced to agree</span></h4><div class="sp-tw"><table class="sp-t"><thead><tr><th>class</th>${c3.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>
      ${c3.classes.map((k, i) => `<tr><td>${k}</td>${c3.counts[i].map(v => `<td>${v.toLocaleString()}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <p class="sp-note">${c3.shared.toLocaleString()} shared ${unit}.${isn(c3.nmi) ? ` Normalised mutual information ${num(c3.nmi, 3)} (${esc(c3.nmi_definition || 'of class and state over the cores')}).` : nb === 1 ? ' With one state the mutual information is not defined.' : ''}${(c3.best_class || []).length ? ` ${c3.best_class.map(b => `State ${b.state}'s core is ${pct(b.share, null, 0)} class ${b.cls}`).join('; ')}.` : ''}</p></div>`);
  }
  const val = S0.validation || S0.validation_scope;
  if (val) rel.push(`<div><h4>Half sets</h4><p class="sp-note" style="margin:0">Half sets of the states' maps: <b>${esc(({not_assessed: 'not assessed', verified: 'kept apart, not a test of the map', unknown: 'unknown', compromised: 'compromised'})[val.status] || val.status)}</b>. ${esc(val.summary || '')}</p></div>`);
  const relHtml = rel.length ? `<div class="panel"><h3>How reliable</h3><div class="sp-cards">${rel.join('')}</div></div>` : '';

  // ---------- 7. the symmetry copies, assumptions, details and files
  const CP = S.copies;
  const copiesHtml = CP ? `<div class="panel"><h3>Symmetry copies <span class="muted">one point per copy</span></h3><div class="sp-tw"><table class="sp-t" style="width:auto"><tbody>
      <tr><td>symmetry</td><td class="l">${esc(CP.group || '–')}</td></tr><tr><td>copies</td><td class="l">${big(CP.rows)} of ${big(CP.particles)} particles (${num(CP.per_particle, 1)} per particle)</td></tr>
      <tr><td>mask</td><td class="l">${CP.focused ? 'focused' : 'whole particle'}${isn(CP.mask_overlap) ? `; ${pct(CP.mask_overlap, null, 0)} of it overlaps its symmetry mates` : ''}</td></tr></tbody></table></div>
      <p class="sp-note">${esc(CP.note || '')}</p></div>` : '';
  const A = S.assumptions || (S0.equilibrium_note ? [{key: 'equilibrium', text: S0.equilibrium_note}] : []);
  const saddleTable = sad.length ? `<div class="sp-tw"><table class="sp-t"><thead><tr><th>between</th><th>dip from the first</th><th>from the second</th><th>at</th></tr></thead><tbody>
      ${sad.map(x => `<tr><td>${x.a} – ${x.b}</td><td>${pm(x.barrier_from_a_kT, x.barrier_from_a_err_kT)} kT</td><td>${pm(x.barrier_from_b_kT, x.barrier_from_b_err_kT)} kT</td><td>${(x.point || []).map((v, i) => pm(v, (x.point_err || [])[i])).join(', ')}</td></tr>`).join('')}</tbody></table></div>` : '';
  const fileBtns = [['path.cxc', 'ChimeraX: the latent maps along the route'], ['pathway.cxc', 'ChimeraX: the models and maps along the route'], ['report.json', 'Every number of the job'], ['landscape.json', 'The landscape on its grid']].map(([n, t]) => has(n) ? `<a class="btn quiet" href="${o.file(has(n).path)}" download title="${esc(t)}">${n}</a>` : '').join('');
  const xbtn = X ? `<a class="btn quiet" href="${o.file(X.route_figure ? X.route_figure.replace(/route\.png$/, 'extras.json') : '')}" download title="the corrected analysis of this older job">extras.json</a>` : '';
  const detailsHtml = `<div class="panel"><details class="sp-fold"><summary>Assumptions</summary><ol class="sp-caveats">${A.map(a => `<li>${esc(a.text)}</li>`).join('')}</ol>
      <p class="sp-note">${esc(S.no_arrow_note || '')}</p></details></div>
    <div class="panel"><details class="sp-fold" id="spdet"><summary>Details and files</summary>${saddleTable}
      <p class="sp-note">${S.temperature_k ? `${S.temperature_k} K, 1 kT = ${num(kcal, 3)} kcal/mol. ` : ''}Noise: ${esc(S.noise_source || '–')}${S.deconvolved ? ', deconvolved' : ', not deconvolved'}; smoothing ${num(S.smoothing, 1)} grid points.${(S.left_out || []).length ? ` Left out: ${S.left_out.map(x => `${esc(x.key)} (${esc(x.why)})`).join('; ')}.` : ''}</p>
      <div class="sp-dl" style="margin-top:8px">${nb > 1 && o.gallery ? '<button type="button" id="spgal">States’ maps side by side</button>' : ''}${fileBtns}${xbtn}</div>
      <p class="sp-note">The .cxc scripts open the frames beside them: run them in the job's folder.</p></details></div>`;

  st.className = 'stage';
  // (the verdict and the landscape are the page's head; the rest is read by scrolling: data-below-ok for dashboard_layout.py)
  st.innerHTML = `<div class="sp">${head}${exHtml}<div class="sp" data-below-ok>${statesHtml}${anchorHtml}${modelsHtml}${changesHtml}${routeHtml}${relHtml}${copiesHtml}${detailsHtml}</div></div>`;
  const root = st.querySelector('.sp');
  const $ = s => root.querySelector(s);
  const alive = () => root.isConnected;
  root.querySelectorAll('a[data-open]').forEach(a => a.onclick = e => { e.preventDefault(); if (o.open && a.dataset.open) o.open(a.dataset.open); });
  if (routeFig && nb > 1 && o.drawFigure) {
    const box = $('#sproutefig');
    if (routeFig.extra) o.drawFigure(box, routeFig, {files: [{path: routeFig.path.replace(/\.png$/, '.plot.json')}]}, {maxHeight: () => Math.max(360, (window.innerHeight || 900) * 0.8)});
    else o.drawFigure(box, routeFig, j, {maxHeight: () => Math.max(360, (window.innerHeight || 900) * 0.8)});
  }

  // ---------------------------------------------------------------------------------------------- the states' view
  let curState = null, ov = null, svGen = 0, scene = null;
  let modelMode = pref('celeris-sp-model', 'ribbon'), mapSurf = pref('celeris-sp-surface', 'transparent');
  const markSeg = () => {
    root.querySelectorAll('[data-mm]').forEach(b => { const on = b.dataset.mm === modelMode; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
    root.querySelectorAll('[data-ms]').forEach(b => { const on = b.dataset.ms === mapSurf; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
  };
  const applyModel = () => {
    if (!ov) return;
    try { ov.set({mode: modelMode, surface: modelMode === 'off' ? 'solid' : mapSurf}); } catch (e) { /* an older modelview */ }
    const vw = o.getViewer && o.getViewer(); if (vw && vw.redraw) vw.redraw();
  };
  const markState = k => {
    root.querySelectorAll('[data-st]').forEach(b => { const on = String(b.dataset.st) === String(k); b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
    root.querySelectorAll('#spstab tr[data-k]').forEach(tr => tr.classList.toggle('on', +tr.dataset.k === k));
  };
  const stateInfo = (k, sc) => {
    const r = T.find(x => x.cls === k) || {}, ms = mst.find(x => x.state === k) || {}, absent = absentOf(k);
    const dl = (p, l, t) => p ? `<a class="btn quiet" href="${o.file(p)}" download title="${esc(t || '')}">${esc(l)}</a>` : '';
    const half = n => { const f = has(`class${String(k).padStart(2, '0')}_half${n}_unfil.mrc`); return f ? f.path : null; };
    const mask = has(`class${String(k).padStart(2, '0')}_mask.mrc`);
    return `<dl>
        <dt>population</dt><dd><b>${pct(r.population, r.population_err)}</b>${top && top.cls !== k ? ` · ${num(r.population / pmax)} × state ${top.cls}'s` : ''}${isn(r.dG_kT) && nb > 1 ? ` · ΔG ${pm(r.dG_kT, r.dG_err_kT)} kT` : ''}</dd>
        <dt>core</dt><dd>${big(r.particles)} ${unit}${isn(r.share) ? ` (${pct(r.share, null, 1)} of all)` : ''}</dd>
        <dt>map</dt><dd>${sc && sc.kind === 'reconstruction' ? `its reconstruction, <b>${num(r.resolution_a)} Å</b>${isn(smap(k).resolution_unmasked_a || r.resolution_unmasked_a) ? ` <span class="muted">(unmasked ${num(smap(k).resolution_unmasked_a || r.resolution_unmasked_a)} Å)</span>` : ''}` : 'the latent model\'s map at the state\'s centre (no reconstruction of its own)'}${sc && sc.mirrored ? ' · <b>shown mirrored</b>: the model fits the other hand' : ''}</dd>
      </dl><dl>
        <dt>model</dt><dd>${sc && sc.model ? esc(sc.model_how || '') : esc((sc && sc.note) || (MP ? 'no model file for this state' : 'this job was given no model'))}</dd>
        ${M ? `<dt>fit</dt><dd>${esc(ms.level || r.model_level || '–')} level · CC_mask ${num(ms.cc_mask ?? r.cc_mask, 3)} · Q ${num(ms.q_mean ?? r.q_mean, 3)}${isn(ms.rms_from_input_a) ? ` · ${num(ms.rms_from_input_a)} Å rms from the docked input` : ''}</dd>` : ''}
        ${chains.length ? `<dt>chains</dt><dd>${absent.length ? `<span class="sp-mini">${absent.slice(0, 8).map(c => `<span class="sp-tag no" title="${esc(occ[c].name || '')}">${esc(c)} absent</span>`).join('')}</span>` : 'every chain\'s density is there'}</dd>` : ''}
      </dl>
      <div class="sp-acts">${nb > 1 ? `<button type="button" id="spsel" title="a Select job of this state's core ${unit}: a particle input for Refine3D, Class3D and the other jobs">Select its ${unit === 'particles' ? 'particles' : 'copies'}</button>` : ''}
        ${dl(sc && sc.map_file, 'Map', 'the state\'s map as the job wrote it')}${dl(half(1), 'Half map 1')}${dl(half(2), 'Half map 2')}${dl(mask && mask.path, 'Mask')}${dl(sc && sc.model_file, 'Model', 'the model file')}
        <span class="muted" id="spselmsg"></span></div>`;
  };
  const showState = async k => {
    if (!nb) return;
    curState = k; markState(k);
    const gen = ++svGen, host = $('#sphost'), info = $('#spsinfo');
    $('#sproutebar').innerHTML = '';
    info.innerHTML = stateInfo(k, null) ;
    let sc;
    try { sc = await o.api(`/api/project/statepath/scene?job=${enc(j.name)}&state=${k}`); }
    catch (e) { if (gen === svGen) host.innerHTML = `<p class="sp-note">${esc(e.message)}</p>`; return; }
    if (gen !== svGen || !alive()) return;
    scene = sc;
    info.innerHTML = stateInfo(k, sc); wireInfo(k);
    if (ov) { try { ov.dispose(); } catch (e) { /* gone */ } ov = null; }
    const old = o.getViewer && o.getViewer(); if (old && old.dispose) { try { old.dispose(); } catch (e) { /* gone */ } }
    // (a job copy without its class table: openViewer would size a classification's viewer to the window and scroll to it)
    await o.openViewer(host, Object.assign({}, j, {summary: Object.assign({}, j.summary, {class_table: []})}), [{path: sc.map}], {smooth: false});
    for (let i = 0; i < 200 && !(o.getViewer() && o.getViewer().head); i++) await new Promise(r => setTimeout(r, 100));
    if (gen !== svGen || !alive()) return;
    const vw = o.getViewer(), canvas = host.querySelector('canvas');
    $('#spmodelctl').hidden = !sc.model;
    if (!sc.model || !vw || !vw.head || !canvas || !window.CelerisModelView) return;
    try {
      const trace = await o.api(`/api/project/view/trace?path=${enc(sc.model)}&map=${enc(sc.map)}`);
      if (gen !== svGen || !alive()) return;
      if (trace.residues && trace.residues.b && !trace.residues.b.some(x => x != null)) delete trace.residues.b;
      ov = window.CelerisModelView.attach(vw, canvas, trace, {});
      ov.set({mode: modelMode, colorBy: 'chain', surface: modelMode === 'off' ? 'solid' : mapSurf, look: 'bright'});
      const d0 = vw.state && vw.state.dist;           // the whole particle as the map viewer frames it, or the model if wider (view.js)
      if (ov.home) ov.home();
      if (d0 && vw.state.dist < d0 && vw.setDist) vw.setDist(d0);
      window.__sp = Object.assign(window.__sp || {}, {stateModel: trace.n_atoms || 0, state: k});
    } catch (e) { info.insertAdjacentHTML('beforeend', `<p class="sp-note">The model could not be drawn here (${esc(e.message)}): the map alone.</p>`); }
  };
  const wireInfo = k => {
    const b = $('#spsel');
    if (b) b.onclick = async () => {
      b.disabled = true; const msg = $('#spselmsg'); msg.textContent = 'making the Select job…';
      try {
        const d = await o.api('/api/project/select', {job: j.name, classes: [k]});
        msg.innerHTML = `Made <a href="#" data-j="${esc(d.job)}">${esc(d.job)}</a>: state ${k}'s core ${unit}.`;
        msg.querySelector('a').onclick = e => { e.preventDefault(); if (o.open) o.open(d.job); };
      } catch (e) { msg.textContent = e.message; b.disabled = false; }
    };
  };
  // the models along the route of an older job (morphview.js's scene and player in the same host)
  const showRoute = async () => {
    const tr = has('model_trace.json'), host = $('#sphost'), gen = ++svGen;
    curState = 'route'; markState('route'); $('#spmodelctl').hidden = true;
    $('#spsinfo').innerHTML = `<p class="sp-note">${M.start_frame ? `The input model fits ${esc(M.start_frame.label)} best; the fit along the route started there. ` : ''}The models follow the latent maps only part of the way (lower bounds).</p><p class="sp-note" id="spmir" hidden>The model fits the mirrored hand of these maps, so the frames are shown mirrored (z about the centre voxel), as the fit used them; the reconstructions keep their own hand.</p>`;
    $('#sproutebar').innerHTML = `<div class="sp-bars"><button type="button" id="spplay" class="mv-play" title="play the route">▶</button><input type="range" id="spf" min="0" max="${Math.max((S.frames || []).length - 1, 0)}" value="0" aria-label="frame"><span class="sp-fr" id="spfl"></span>${CelerisMorph.controls ? CelerisMorph.controls('sp') : ''}</div>`;
    let trace;
    try {
      trace = await (await fetch(o.file(tr.path))).json();
      let fm = null;
      try { fm = await o.api(`/api/project/statepath/frames?job=${enc(j.name)}`); } catch (e) { fm = null; }
      if (fm && fm.maps && fm.maps.length === (trace.frame_maps || []).length) trace.frame_maps = fm.maps;
      if (fm && fm.mirrored) $('#spmir').hidden = false;
    } catch (e) { host.innerHTML = `<p class="sp-note">${esc(e.message)}</p>`; return; }
    if (gen !== svGen) return;
    if (ov) { try { ov.dispose(); } catch (e) { /* gone */ } ov = null; }
    const fr = $('#spf'), lab = $('#spfl');
    const mark = f => { lab.textContent = `${f + 1} of ${trace.frames} · ${(trace.labels || [])[f] || ''}`; lab.title = lab.textContent; };
    const sc = await CelerisMorph.scene(o, host, j, trace, mark);
    if (!sc) return;
    mark(0);
    CelerisMorph.player(sc, {button: $('#spplay'), slider: fr, speed: $('#spspd') || root.querySelector('#spsp'), mode: root.querySelector('#spmd'), root: st});
  };
  root.querySelectorAll('[data-st]').forEach(b => b.onclick = () => b.dataset.st === 'route' ? showRoute() : showState(+b.dataset.st));
  root.querySelectorAll('#spstab tr[data-k]').forEach(tr => {
    const go = () => showState(+tr.dataset.k);
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter') go(); };
  });
  root.querySelectorAll('[data-mm]').forEach(b => b.onclick = () => { modelMode = b.dataset.mm; keep('celeris-sp-model', modelMode); markSeg(); applyModel(); });
  root.querySelectorAll('[data-ms]').forEach(b => b.onclick = () => { mapSurf = b.dataset.ms; keep('celeris-sp-surface', mapSurf); markSeg(); applyModel(); });
  markSeg();

  // ---------------------------------------------------------------------------------------------- the landscape
  if (landFile) explorer().catch(e => { const r = $('#spread'); if (r) r.textContent = e.message; });
  async function explorer() {
    const SG = window.CelerisStateGeom, GG = window.CelerisLatentGeom;
    if (!SG || !window.CelerisPlots) return;
    const L = await (await fetch(o.file(landFile.path))).json();
    if (!alive()) return;
    const grid = L.grid, d = grid.n.length;
    const T_ = o.theme || {surface: cssv('--surface'), ink: cssv('--ink'), ink2: cssv('--ink2'), ink3: cssv('--ink3'), line: cssv('--line'), axis: cssv('--axis'), well: cssv('--well'), font: cssv('--font')};
    const acc = cssv('--data') || '#3ccfe0', you = cssv('--you') || '#f2b33d';
    const Pl = await CelerisPlots.plotly();
    if (!alive()) return;
    const gd = $('#spland');
    const prof = L.route_profile || S.route_profile || {};
    const rng = d === 1 ? prof.data_range : null;
    const minima = SG.minima(grid, L.G, L.labels);
    const plane = d >= 2 ? SG.plane(L.G, L.labels, grid.n) : null;
    const Gc = d === 1 ? SG.capped(L.G, G_CAP) : SG.capped(plane.G, G_CAP);
    const sdv = d === 1 && L.G_sd ? L.G_sd : null;
    const base = {paper_bgcolor: T_.surface, plot_bgcolor: T_.surface, font: {family: T_.font, size: 11, color: T_.ink2},
      margin: {l: 52, r: d === 1 ? 12 : 8, t: 30, b: 40}, showlegend: d === 1, hovermode: false, dragmode: false,
      legend: {orientation: 'h', x: 0, xanchor: 'left', y: 1.02, yanchor: 'bottom', font: {size: 10.5}, bgcolor: 'rgba(0,0,0,0)'}};
    const ax = (title, extra) => Object.assign({title: {text: esc(title), font: {size: 11}, standoff: 4}, gridcolor: T_.line, zeroline: false, linecolor: T_.axis, tickfont: {size: 10.5}, fixedrange: true}, extra || {});
    const traces = [], shapes = [];
    let yr = null;
    if (d === 1) {
      const xs = SG.axis(grid, 0);
      const gv = Gc.filter(v => v != null);
      const ytop = Math.min(G_CAP, (gv.length ? Math.max(...gv) : 1) + 0.8);
      yr = [-0.6, ytop];
      SG.runs(L.labels).forEach(r => shapes.push({type: 'rect', xref: 'x', yref: 'paper', x0: xs[r.i0] - grid.step[0] / 2, x1: xs[r.i1] + grid.step[0] / 2, y0: 0, y1: 1, fillcolor: colourA(r.k + 1, 0.08), line: {width: 0}, layer: 'below'}));
      if (rng) {
        if (rng[0] > xs[0]) shapes.push({type: 'rect', xref: 'x', yref: 'paper', x0: xs[0], x1: rng[0], y0: 0, y1: 1, fillcolor: 'rgba(128,128,128,0.16)', line: {width: 0}, layer: 'below'});
        if (rng[1] < xs[xs.length - 1]) shapes.push({type: 'rect', xref: 'x', yref: 'paper', x0: rng[1], x1: xs[xs.length - 1], y0: 0, y1: 1, fillcolor: 'rgba(128,128,128,0.16)', line: {width: 0}, layer: 'below'});
      }
      if (sdv) {
        traces.push({x: xs, y: Gc.map((v, i) => v == null ? null : v + sdv[i]), mode: 'lines', line: {width: 0}, hoverinfo: 'skip', showlegend: false});
        traces.push({x: xs, y: Gc.map((v, i) => v == null ? null : v - sdv[i]), mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: 'rgba(78,159,229,0.25)', hoverinfo: 'skip', name: '± 1 sd (bootstrap)'});
      }
      if (L.G_obs) {
        const go = SG.capped(L.G_obs, 1e9), m = Math.min(...go.filter(v => v != null));
        traces.push({x: xs, y: go.map(v => v == null ? null : (v - m < G_CAP ? v - m : null)), mode: 'lines', line: {width: 1.2, dash: 'dash', color: T_.ink3}, hoverinfo: 'skip', name: 'no deconvolution'});
      }
      traces.push({x: xs, y: Gc, mode: 'lines', line: {width: 2.2, color: '#3987e5'}, hoverinfo: 'skip', name: 'G, noise deconvolved'});
      traces.push({x: minima.map(m => m.point[0]), y: minima.map(m => m.G), mode: 'markers+text', text: minima.map(m => `<b>${m.k + 1}</b>`), textposition: 'top center',
        textfont: {color: T_.ink, size: 13}, marker: {size: 10, color: minima.map(m => colour(m.k + 1)), line: {color: '#000', width: 1}}, hoverinfo: 'skip', showlegend: false});
      if (sad.length) traces.push({x: sad.map(s => s.point[0]), y: sad.map(s => s.G_kT), mode: 'markers', marker: {symbol: 'triangle-down', size: 11, color: you}, hoverinfo: 'skip', name: 'saddle'});
    } else {
      const xs = SG.axis(grid, 0), ys = SG.axis(grid, 1);
      const zT = ys.map((_, jj) => xs.map((__, ii) => Gc[ii][jj]));
      const gv = zT.flat().filter(v => v != null), zmax = Math.min(G_CAP, gv.length ? Math.max(...gv) : 1);
      traces.push({type: 'heatmap', x: xs, y: ys, z: zT, zmin: 0, zmax, colorscale: 'Viridis', reversescale: true, hoverinfo: 'skip',
        colorbar: {title: {text: d > 2 ? 'G / kT (lowest over ' + esc(axes[2] ? axes[2].label : 'the 3rd') + ')' : 'G / kT', side: 'right', font: {size: 10.5}}, thickness: 10, len: 0.9, tickfont: {size: 10}, outlinewidth: 0}});
      traces.push({type: 'contour', x: xs, y: ys, z: zT, showscale: false, hoverinfo: 'skip', contours: {coloring: 'none', start: 1, end: zmax, size: 1}, line: {color: 'rgba(255,255,255,0.35)', width: 0.7}});
      if ((L.path || []).length >= 2) traces.push({x: L.path.map(p => p[0]), y: L.path.map(p => p[1]), mode: 'lines', line: {color: you, width: 2.2}, hoverinfo: 'skip', name: 'route'});
      traces.push({x: minima.map(m => m.point[0]), y: minima.map(m => m.point[1]), mode: 'markers+text', text: minima.map(m => `<b>${m.k + 1}</b>`), textposition: 'top right',
        textfont: {color: '#fff', size: 13}, marker: {size: 11, color: minima.map(m => colour(m.k + 1)), line: {color: '#000', width: 1.2}}, hoverinfo: 'skip'});
      if (sad.length) traces.push({x: sad.map(s => s.point[0]), y: sad.map(s => s.point[1]), mode: 'markers', marker: {symbol: 'x', size: 10, color: you, line: {color: '#000', width: 1}}, hoverinfo: 'skip'});
    }
    const layout = Object.assign({}, base, {shapes,
      xaxis: ax(`${axes[0] ? axes[0].label : 'coordinate 1'} (prior sd units)`),
      yaxis: d === 1 ? ax('G / kT', {range: yr}) : ax(`${axes[1] ? axes[1].label : 'coordinate 2'} (prior sd units)`, {scaleanchor: 'x', scaleratio: 1, constrain: 'domain'})});
    if (d >= 2) layout.xaxis.constrain = 'domain';
    await Pl.newPlot(gd, traces, layout, {displayModeBar: false, responsive: true, staticPlot: false, scrollZoom: false, doubleClick: false});
    if (!alive()) return;
    // the pointer: plot pixels <-> landscape coordinates (Plotly's axes), the marker drawn over the plot
    const xl = $('#spxl'), xd = $('#spxd');
    const geo = () => { const fl = gd._fullLayout; return fl && fl.xaxis && fl.yaxis ? {xa: fl.xaxis, ya: fl.yaxis} : null; };
    const toData = e => {
      const g = geo(); if (!g) return null;
      const r = gd.getBoundingClientRect(), px = e.clientX - r.left - g.xa._offset, py = e.clientY - r.top - g.ya._offset;
      if (px < 0 || py < 0 || px > g.xa._length || py > g.ya._length) return null;
      return [g.xa.p2c(px), g.ya.p2c(py)];
    };
    const E = {p: d === 1 ? [0] : d === 2 ? [0, 0] : [0, 0, 0], pinned: false};
    const drawMark = () => {
      const g = geo(); if (!g) return;
      const x = E.p[0], X = g.xa._offset + g.xa.c2p(x);
      if (d === 1) {
        const gy = SG.interp(grid, Gc, x);
        xl.style.display = 'block'; xl.style.left = X + 'px'; xl.style.top = g.ya._offset + 'px'; xl.style.height = g.ya._length + 'px';
        if (gy != null) { xd.style.display = 'block'; xd.style.left = X + 'px'; xd.style.top = (g.ya._offset + g.ya.c2p(gy)) + 'px'; } else xd.style.display = 'none';
      } else {
        xl.style.display = 'none';
        xd.style.display = 'block'; xd.style.left = X + 'px'; xd.style.top = (g.ya._offset + g.ya.c2p(E.p[1])) + 'px';
      }
      xd.classList.toggle('pin', E.pinned);
    };
    const readout = () => {
      const p = E.p, lab = SG.at(grid, L.labels, p), gval = d === 1 ? SG.interp(grid, Gc, p[0]) : SG.at(grid, d === 2 ? L.G : L.G, p);
      const sd_ = sdv ? SG.interp(grid, sdv, p[0]) : null;
      const outside = !SG.inside(grid, p) || (rng && (p[0] < rng[0] || p[0] > rng[1]));
      const where = lab >= 0 ? `in <b>state ${lab + 1}</b>'s basin` : 'between basins';
      const gs = isn(gval) && gval < G_CAP ? `G <b>${num(gval)}</b>${isn(sd_) ? ` ± ${num(sd_)}` : ''} kT` : 'G not resolved here (too few particles)';
      $('#spread').innerHTML = `${axes.slice(0, d).map((a, i) => `${esc(a.label)} <b>${num(p[i])}</b>`).join(' · ')} · ${gs} · ${where}${E.pinned ? ' · pinned (click to follow the pointer)' : ''}`
        + (outside ? ' · <span class="x">outside the measured range: the map is extrapolated</span>' : '');
    };
    // the latent map at the point (a linear model: mean + modes in the shader)
    let viewer = null, head = null, chans = null, sampleIdx = null, meanCount = 0, lvlo = 0, lvhi = 1;
    const V3 = {level: null, follow: pref('celeris-lx-follow', '0') === '1', change: pref('celeris-lx-change', '1') !== '0'};
    const hud = $('#splhud');
    const zNow = () => head ? SG.latentZ(axes, E.p, head.modes) : null;
    const applyMap = () => {
      if (!viewer || !head || !chans) return;
      const z = zNow();
      if (!z) { hud.textContent = 'a mode of this landscape is not among the modes the browser holds: no map here'; return; }
      let lvl = V3.level;
      if (V3.follow) lvl = GG.levelFor(GG.mapValues(chans, sampleIdx, head, z), meanCount);
      viewer.setMulti({lin: Object.assign(GG.weights(head, z, lvl), {color: V3.change ? 1 : 0})});
      hud.textContent = `latent map at ${axes.slice(0, d).map((a, i) => `${a.label} ${num(E.p[i])}`).join(', ')}${V3.follow ? ` · level ${+lvl.toPrecision(3)} (same volume)` : ''}`;
      viewer.scrub && viewer.scrub();
      window.__sp = Object.assign(window.__sp || {}, {moves: ((window.__sp || {}).moves || 0) + 1, z});
    };
    const setPoint = (p, pin) => {
      E.p = d === 3 ? SG.full(grid, plane, p) : p.slice(0, d);
      if (pin != null) E.pinned = pin;
      drawMark(); readout(); applyMap();
    };
    gd.addEventListener('mousemove', e => { if (E.pinned && !E.drag) return; const q = toData(e); if (q) setPoint(q); });
    gd.addEventListener('mousedown', e => { const q = toData(e); if (!q) return; E.drag = true; E.down = [e.clientX, e.clientY]; setPoint(q); });
    window.addEventListener('mouseup', e => {
      if (!E.drag) return;
      E.drag = false;
      const moved = E.down && Math.hypot(e.clientX - E.down[0], e.clientY - E.down[1]) > 4;
      const q = toData(e);
      if (!q) return;
      if (moved) { setPoint(q, true); return; }                 // a drag ends pinned where it was let go
      E.pinned = !E.pinned; setPoint(q);
      const lab = SG.at(grid, L.labels, E.p);
      if (E.pinned && lab >= 0 && T.some(r => r.cls === lab + 1) && curState !== lab + 1) showState(lab + 1);   // a click in a basin: that state below
    });
    gd.addEventListener('mouseleave', () => { if (!E.pinned) readout(); });
    root.querySelectorAll('[data-go]').forEach(b => b.onclick = () => {
      const k = +b.dataset.go;
      if (!k) { setPoint(new Array(d).fill(0), true); return; }
      const r = T.find(x => x.cls === k);
      if (r && r.centre) setPoint(r.centre.slice(0, Math.min(2, d)).concat(d === 3 ? [r.centre[2]] : []), true);
      if (curState !== k) showState(k);
    });
    const ro = new ResizeObserver(() => { if (!alive()) { ro.disconnect(); return; } drawMark(); });
    ro.observe(gd);
    // the start: the most populated state's centre; the pointer takes over as it moves (a click pins)
    const start = top && top.centre ? top.centre.slice(0, d) : new Array(d).fill(0);
    E.p = d === 3 ? SG.full(grid, plane, start) : start; E.pinned = false; drawMark(); readout();
    if (!linear) return;
    try {
      viewer = CelerisVolume.create($('#splv'), {bg: '#000000'});
      let sceneLook = null; try { sceneLook = JSON.parse(pref('celeris-v3-appearance', 'null'))?.scene || null; } catch (e) { sceneLook = null; }
      const sty = sceneLook?.style || pref('celeris-v3-style', 'default'); if (CelerisVolume.STYLES[sty] && !CelerisVolume.STYLES[sty].needs) viewer.setStyle(sty);
      viewer.setLighting(sceneLook?.light || pref('celeris-v3-light', 'simple'));
      viewer.setColors(sceneLook?.colors ? {base: sceneLook.colors.base || '', bg: sceneLook.colors.bg || ''} : {base: pref('celeris-v3-base', ''), bg: pref('celeris-v3-bg', '')});
    } catch (e) { hud.textContent = e.message; return; }
    // the viewer is the page's own: given back when the page shows something else
    const gone = setInterval(() => { if (!alive()) { clearInterval(gone); try { viewer.dispose(); } catch (e) { /* gone */ } } }, 2000);
    const pane = $('#spv3'); pane.classList.add('busy');
    let ab;
    try {
      const size = ['96', '128', '160', '200'].includes(pref('celeris-lx-size', '160')) ? pref('celeris-lx-size', '160') : '160';
      const r = await fetch(withProject(`/api/project/latent/basis?job=${enc(S.latent)}&size=${size}`));
      if (!r.ok) throw new Error((await r.text()) || r.statusText);
      ab = await r.arrayBuffer();
    } catch (e) { pane.classList.remove('busy'); hud.textContent = `the latent map could not be loaded: ${e.message}`; return; }
    pane.classList.remove('busy');
    if (!alive()) return;
    const n = new DataView(ab).getUint32(0, true);
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
    if (head.kind !== 'linear') { hud.textContent = 'the latent model is not linear: no map at the pointer'; head = null; return; }
    const size = head.shape[0] * head.shape[1] * head.shape[2];
    chans = Array.from({length: Math.ceil(head.n / 4)}, (_, g) => new Uint8Array(ab, 4 + n + g * size * 4, size * 4));
    sampleIdx = GG.sampleIndex(size, 150000);
    const R0 = head.hi[0] - head.lo[0]; lvlo = Math.max(head.lo[0], 0) + 0.02 * R0; lvhi = head.hi[0];
    V3.level = head.level;
    meanCount = GG.countAbove(GG.mapValues(chans, sampleIdx, head, []), V3.level);
    await viewer.loadMulti(ab);
    viewer.setMulti({mode: 'linear'});
    $('#splcap').textContent = `${S.latent} · the map at the point`;
    const sl = $('#splv_l');
    sl.value = Math.round(1000 * (V3.level - lvlo) / Math.max(lvhi - lvlo, 1e-30));
    sl.oninput = () => {
      V3.level = lvlo + (lvhi - lvlo) * sl.value / 1000;
      if (V3.follow) meanCount = GG.countAbove(GG.mapValues(chans, sampleIdx, head, []), V3.level);
      applyMap();
    };
    const showLv = () => root.querySelectorAll('[data-lvm]').forEach(b => { const on = (b.dataset.lvm === 'follow') === V3.follow; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
    root.querySelectorAll('[data-lvm]').forEach(b => b.onclick = () => { V3.follow = b.dataset.lvm === 'follow'; keep('celeris-lx-follow', V3.follow ? '1' : '0'); showLv(); applyMap(); });
    showLv();
    const chg = $('#splchg'); chg.checked = V3.change;
    chg.onchange = () => { V3.change = chg.checked; keep('celeris-lx-change', V3.change ? '1' : '0'); applyMap(); };
    window.__sp = Object.assign(window.__sp || {}, {viewer, head});
    applyMap();
  }

  // the first state shown: the most populated
  if (nb) showState((top || T[0]).cls);

  // ---------------------------------------------------------------------------------------------- the other actions
  const xb = $('#spextra');
  if (xb) {
    const poll = async () => {
      let r;
      try { r = await o.api(`/api/project/statepath/extras?job=${enc(j.name)}`); } catch (e) { $('#spxlog').textContent = e.message; return; }
      if (!st.isConnected) return;
      if (r.status === 'ready') { mount(st, o); return; }
      if (r.status === 'failed') { xb.disabled = false; xb.textContent = 'Try again'; $('#spxlog').textContent = (r.error || '').split('\n')[0]; return; }
      $('#spxlog').textContent = (r.log || []).slice(-1)[0] || 'computing…';
      setTimeout(poll, document.hidden ? 15000 : 3000);
    };
    xb.onclick = async () => {
      xb.disabled = true; xb.textContent = 'Computing…';
      try { await o.api('/api/project/statepath/extras', {job: j.name}); } catch (e) { $('#spxlog').textContent = e.message; xb.disabled = false; return; }
      poll();
    };
    if (xs && xs.status === 'running') poll();
  }
  const mmj = $('#spmmjob');
  if (mmj && o.open) mmj.onclick = e => { e.preventDefault(); o.open(S.models_job); };
  const mmb = $('#spmm');           // a ModelMorph job on these states (modelmorph.queue_from_states)
  if (mmb) mmb.onclick = async () => {
    const msg = $('#spmmmsg');
    mmb.disabled = true; msg.innerHTML = '<p class="sp-note">queueing…</p>';
    try {
      const d = await o.api('/api/project/latent/morph/states', {job: j.name});
      msg.innerHTML = `<p class="sp-note">Queued <a href="#" id="spmmgo">${esc(d.job)}</a>: the model fitted into each state in the route's order.</p>`;
      const a = msg.querySelector('#spmmgo'); if (a && o.open) a.onclick = e => { e.preventDefault(); o.open(d.job); };
    } catch (e) {
      mmb.disabled = false;
      if (o.form && /choose the model/.test(e.message)) { msg.innerHTML = ''; o.form('ModelMorph', {frames: parseInt(j.name, 10)}); }
      else msg.innerHTML = `<p class="sp-note">${esc(e.message)}</p>`;
    }
  };
  const mm1 = $('#spmm1');          // one state: the motion within the basin (modelmorph._one_state_frames)
  if (mm1) mm1.onclick = () => o.form('ModelMorph', {frames: parseInt(j.name, 10)});
  const gal = $('#spgal');
  if (gal && o.gallery) gal.onclick = () => o.gallery();
  const setAnchor = async body => {
    try {
      const r = await o.api('/api/project/statepath/anchor', Object.assign({job: j.name}, body));
      $('#sproute').textContent = routeText(Object.assign({}, S, r));
      $('#spreason').textContent = r.reason;
      if (o.reload) o.reload();
    } catch (e) { $('#spreason').textContent = e.message; }
  };
  root.querySelectorAll('[data-anchor]').forEach(b => b.onclick = () => setAnchor({state: +b.dataset.anchor}));
  const cs = $('#spchainset');
  if (cs) cs.onclick = () => setAnchor({state: 0, chain: $('#spchain').value, end: $('#spend').value});
  const cl = $('#spclear');
  if (cl) cl.onclick = () => setAnchor({state: 0, chain: ''});
}

window.CelerisPathway = {mount};
})();
