// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Gains by step (gainattr.py): which step of a chain of CTF refinement, polishing and refinement improved the map, measured
// at fixed poses in one mask and fixed bands, each gain with its jackknife noise. An AttributeGains job's page (the steps
// above the figure), and a card in #jcards of a RefineChain page whose chain ran one (summary.attribution).
//   CelerisGainAttr.mountStage(st, {job, drawFigure, open})       the AttributeGains page
//   CelerisGainAttr.wants(job), CelerisGainAttr.mount(host, {job, open}) -> Promise<bool>   the RefineChain card
(function () {
'use strict';
const STYLE = `
.ga { grid-column: 1 / -1; display: grid; gap: 10px; }
.ga-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
.ga-hero > .panel { min-width: 0; }
.ga-hero > .ga { grid-column: auto; }
.ga > h3 { margin: 0; display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.ga .gas { font-size: 13.5px; line-height: 1.5; padding: 8px 10px; border-radius: 8px; background: var(--well); margin: 0; }
.ga .gas.mm { font-size: 13px; }
.ga .gatw { overflow-x: auto; }
.ga table { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; width: 100%; }
.ga th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.ga td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.ga th:first-child, .ga td:first-child { text-align: left; white-space: normal; }
.ga td.noise { color: var(--ink3); }
.ga td.loss { color: var(--serious); }
.ga tr.sum td { font-weight: 600; }
.ga tr.own td { color: var(--ink2); }
.ga .gan { font-size: 12.5px; color: var(--ink2); line-height: 1.45; margin: 0; }
.ga .gav { display: inline-block; padding: 0 6px; border-radius: 8px; font-size: 11px; background: var(--well); color: var(--ink2); margin-left: 4px; }
.ga details > summary { cursor: pointer; font-size: 12.5px; color: var(--ink2); }
.ga button.link { background: none; border: 0; padding: 0; color: var(--accent, inherit); text-decoration: underline; cursor: pointer; font: inherit; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const sgn = (v, d) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
const VCLS = {'within noise': 'noise', loss: 'loss', coarser: 'loss'};

// one metric's cell: the gain ± its standard error, its verdict as the cell's class
function cell(g, d = 3, unit = '') {
  if (!g || typeof g.gain !== 'number') return '<td>–</td>';
  if (typeof g.se === 'number' && g.se > 0 && g.se < 0.5 * 10 ** -d) d += 1;   // never "± 0.000"
  const se = typeof g.se === 'number' && g.se > 0 ? ` ± ${g.se.toFixed(d)}` : '';
  return `<td class="${VCLS[g.verdict] || ''}" title="${esc(g.verdict || '')}">${sgn(g.gain, d)}${se}${unit}</td>`;
}

function data(j) {
  const S = j.summary || {};
  if (j.type === 'AttributeGains') return S.steps ? S : null;
  const a = S.attribution;
  return a && a.steps ? a : null;
}

function wants(j) { return !!j && j.type === 'RefineChain' && j.status === 'finished' && !!data(j); }

function style() {
  if (!document.getElementById('ga-style')) { const s = document.createElement('style'); s.id = 'ga-style'; s.textContent = STYLE; document.head.appendChild(s); }
}

// the steps: sentence, table, how they were measured, the states (folded), and (warn: the RefineChain card; a job page
// shows its summary's warnings in its head) the warnings
function body(j, A, warn = true) {
  const band = A.band_a || [], mid = A.band_mid_a || [];
  const hasMM = (A.steps || []).some(s => s.mm_top);
  const head = `<tr><th>Step</th><th title="mean corrected masked FSC over the top band">FSC ${esc(band[0])}–${esc(band[1])} Å</th>
    <th title="mean corrected masked FSC over the middle band">FSC ${esc(mid[0])}–${esc(mid[1])} Å</th>
    <th title="interpolated 0.143 crossing; negative = finer">0.143 crossing</th>${hasMM ? `<th title="map-model FSC over the top band">map-model ${esc(band[0])}–${esc(band[1])} Å</th>` : ''}</tr>`;
  const row = (label, s, cls = '') => `<tr class="${cls}"><td>${label}</td>${cell(s.top)}${cell(s.mid)}${cell(s.res_a, 3, ' Å')}${hasMM ? cell(s.mm_top) : ''}</tr>`;
  const rows = (A.steps || []).map(s => row(`${esc(s.label)}${(s.top || {}).verdict === 'within noise' ? '<span class="gav">within noise</span>' : ''}`, s));
  if (A.total) rows.push(row('Sum of the steps (first to last state)', A.total, 'sum'));
  const ch = A.chain || {};
  if (ch.top) {
    const own = k => ch[k] ? {gain: ch[k].gain, se: 0} : null;
    rows.push(row("The refinements' own half maps", {top: own('top'), mid: own('mid'), res_a: own('res_a'), mm_top: own('mm_top')}, 'own'));
    const res = k => ch[k] ? {gain: ch[k].residual, se: ch[k].se, verdict: ch[k].verdict === 'differs' ? 'loss' : 'within noise'} : null;
    rows.push(row('Residual (own minus sum)', {top: res('top'), mid: res('mid'), res_a: res('res_a'), mm_top: res('mm_top')}, 'own'));
  }
  const states = (A.states || []).map(s => `<tr><td>${esc(s.state)}: ${esc(s.step)}</td><td>${esc(s.images)}</td><td>${esc(s.poses)}</td>
    <td>${typeof s.top === 'number' ? s.top.toFixed(4) : '–'}</td><td>${typeof s.res_a === 'number' ? s.res_a.toFixed(3) + ' Å' : '–'}</td>
    ${hasMM ? `<td>${typeof s.mm_top === 'number' ? s.mm_top.toFixed(4) : '–'}</td>` : ''}</tr>`).join('');
  const left = A.particles_left_out || {};
  return `${A.sentence ? `<p class="gas">${esc(A.sentence)}</p>` : ''}
    ${A.sentence_model ? `<p class="gas mm">${esc(A.sentence_model)}</p>` : ''}
    <div class="gatw"><table>${head}${rows.join('')}</table></div>
    <p class="gan">Order: ${esc(A.order_text || A.order || '')}. ${esc(A.note_interact || '')}</p>
    <p class="gan">Each step: the change between two states reconstructed the same way at fixed poses (${esc(A.sym || '')}, box ${esc(A.box)} at
      ${esc(A.apix)} Å/px, pad ${esc(A.pad)}), ${(+A.particles || 0).toLocaleString()} particles in the same half set in every state, one mask (${esc(A.mask || '')}).
      ± one standard error: ${esc(A.groups)} groups of ${esc(A.groups_by || 'micrograph')}s left out in turn (jackknife), and ${esc(A.draws)} phase randomisations;
      grey = within ${esc(A.z_noise)} standard errors of zero.${left.half_changed ? ` ${(+left.half_changed).toLocaleString()} particles in another half set in some state were left out.` : ''}</p>
    ${states ? `<details><summary>States</summary><div class="gatw"><table><tr><th>State</th><th>Images</th><th>Poses</th><th>FSC ${esc(band[0])}–${esc(band[1])} Å</th><th>0.143</th>${hasMM ? '<th>map-model</th>' : ''}</tr>${states}</table></div></details>` : ''}
    ${warn && (A.warnings || []).length ? `<p class="gan">⚠ ${(A.warnings || []).map(esc).join(' ⚠ ')}</p>` : ''}`;
}

async function mount(host, o) {
  const j = o.job, A = data(j);
  if (!A || !host) return false;
  style();
  const card = document.createElement('section');
  card.className = 'card pad ga'; card.setAttribute('aria-label', 'gains by step');
  const via = A.job ? ` <span class="muted">measured by <button class="link" data-open="${esc(A.job)}">${esc(A.job)}</button></span>` : '';
  card.innerHTML = `<h3>Gains by step${via}</h3>${body(j, A)}`;
  card.querySelectorAll('[data-open]').forEach(b => b.onclick = () => o.open && o.open(b.dataset.open));
  host.appendChild(card);
  return true;
}

function mountStage(st, o) {
  const j = o.job, A = data(j);
  style();
  st.className = 'stage';
  if (!A) { st.innerHTML = ''; return; }
  const fig = (j.files || []).find(f => /gains\.png$/.test(f.path));
  j._heroFigs = fig ? [fig.path] : [];                 // shown here, not again under Results
  st.innerHTML = `<div class="ga-hero">
      <div class="panel ga" aria-label="gains by step"><h3>Gains by step <span class="muted">${esc(A.start || '')} → ${esc(A.final || '')}</span></h3>${body(j, A, false)}</div>
      ${fig ? '<div class="panel"><h3>Gains and the states\' FSC <span class="muted">± 2 standard errors</span></h3><div class="vplot" id="gafig"></div></div>' : ''}
    </div>`;
  const tall = () => Math.max(320, (parseFloat(getComputedStyle(document.querySelector('#main') || document.body).getPropertyValue('--hero-h')) || 700) - 70);
  if (fig && o.drawFigure) o.drawFigure(st.querySelector('#gafig'), fig, j, {maxHeight: tall, maxFontScale: 1.15, noTitles: true});
}

window.CelerisGainAttr = {wants, mount, mountStage};
})();
