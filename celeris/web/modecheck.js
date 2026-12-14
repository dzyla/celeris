// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Is a mode an artefact (modecheck.py): each mode's (and each cluster's / bin's) coordinates against the particles'
// own values - defocus, astigmatism, ice, micrograph, collection order, beam-tilt / optics group, viewing direction,
// pose confidence, contrast scale, pick score, 2D class, half set. A flag on each mode's slider in the volume explorer
// (latent.js modeRow: `flag(axis)`), a short card in its side panel (`side`), and the full table in a card below the
// page (#jcards: `mount`). An older job without the check in its summary gets it computed on request (GET
// /api/project/latent/check: on the dashboard's CPU, cached in data/NNN/modecheck/), once per page.
//   CelerisModeCheck.wants(job), .flag(axis), .side(el, {job, api, onRows}), .mount(host, {job, api}) -> Promise<bool>
(function () {
'use strict';
const STYLE = `
.mcx-flag { display: inline-block; margin-left: 4px; padding: 0 5px; border-radius: 8px; font-size: 10.5px; font-weight: 600; line-height: 1.5; cursor: help; }
.mcx-flag.artefact { background: color-mix(in srgb, var(--bad) 22%, transparent); color: var(--bad); }
.mcx-flag.check { background: color-mix(in srgb, var(--serious) 22%, transparent); color: var(--serious); }
.mcx-flag.note { background: var(--well); color: var(--ink2); font-weight: 500; }
.mcx-v { font-size: 12px; line-height: 1.4; margin: 3px 0; padding-left: 7px; border-left: 3px solid var(--line); }
.mcx-v.artefact { border-left-color: var(--bad); } .mcx-v.check { border-left-color: var(--serious); }
.mcx-v.clear { border-left-color: var(--good); }
.mcx-v b { font-weight: 600; }
.mcx-note { font-size: 11.5px; color: var(--ink3); line-height: 1.4; margin-top: 4px; }
.mcx { grid-column: 1 / -1; }
.mcx > h3 { margin: 0 0 6px; display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.mcx > h3 .muted { font-weight: 400; font-size: 12px; }
.mcx .mcxg { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 24rem), 1fr)); gap: 10px 14px; }
.mcx table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.mcx td, .mcx th { padding: 2px 5px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
.mcx th { color: var(--ink3); font-weight: 500; }
.mcx td:first-child, .mcx th:first-child { text-align: left; white-space: normal; }
.mcx tr.sig td { color: var(--ink); } .mcx tr:not(.sig) td { color: var(--ink3); }
.mcx tr.sig.artefact td:first-child { box-shadow: inset 3px 0 0 var(--bad); }
.mcx tr.sig.check td:first-child { box-shadow: inset 3px 0 0 var(--serious); }
.mcx details summary { cursor: pointer; font-size: 12px; color: var(--ink2); margin-top: 3px; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const TYPES = ['Modes3D', 'ModeMaps'];
const WORD = {artefact: 'artefact?', check: 'check'};     // a "note" (follows the 2D class / scale / fit) is no flag
const style = () => { if (!document.getElementById('mcx-style')) { const s = document.createElement('style'); s.id = 'mcx-style'; s.textContent = STYLE; document.head.appendChild(s); } };
const pct = x => x == null ? '–' : (100 * x).toFixed(x < 0.1 ? 1 : 0) + ' %';
const pfmt = p => p == null ? '–' : p >= 0.995 ? '1' : p < 1e-4 ? '<1e-4' : (+p).toPrecision(2);

function wants(j) {
  if (!j || !TYPES.includes(j.type) || j.status !== 'finished') return false;
  const s = j.summary || {};
  return j.type === 'Modes3D' ? Array.isArray(s.modes) && s.modes.length > 0 : ['clusters', 'bins'].includes(s.kind);
}

// one request per job and page: the side card and the page's card share it
const pending = {};
function fetchCheck(api, name) {
  if (!pending[name]) pending[name] = api('/api/project/latent/check?job=' + encodeURIComponent(name)).catch(e => { delete pending[name]; throw e; });
  return pending[name];
}

function flag(a) {
  const r = a && a.artefact;
  if (!r || !WORD[r.level]) return '';
  style();
  return ` <span class="mcx-flag ${r.level}" title="${esc(r.verdict)}">${WORD[r.level]}</span>`;
}

const verdictLine = (r, short) => `<div class="mcx-v ${esc(r.level)}" title="${esc(r.verdict)}"><b>${esc(r.name.replace(/^\w/, c => c.toUpperCase()))}</b>: ${esc(short && r.short ? r.short : r.verdict)}</div>`;

// the side panel's card: one line per mode / cluster
async function side(el, o) {
  if (!el) return;
  style();
  el.innerHTML = '<h3>Artefact check <span class="muted">modes vs the particles\' values</span></h3><div class="mcx-note">Checking…</div>';
  let d;
  try { d = await fetchCheck(o.api, o.job.name); }
  catch (e) { el.innerHTML = `<h3>Artefact check</h3><div class="mcx-note">Not available: ${esc(e.message || e)}</div>`; return; }
  if (o.alive && !o.alive()) return;
  const rows = d.rows || [], cl = d.clusters || [];
  const flagged = rows.concat(cl).filter(r => r.level === 'artefact' || r.level === 'check').length;
  el.innerHTML = `<h3>Artefact check <span class="muted">${flagged ? `${flagged} flagged` : 'nothing flagged'} · ${d.tests || 0} tests</span></h3>
    ${rows.concat(cl).map(r => verdictLine(r, true)).join('')}
    ${(d.combined || []).map(c => `<div class="mcx-v artefact"><b>A mix of modes</b> (${c.weights.map((w, i) => `${w >= 0 ? '+' : '−'}${Math.abs(w).toFixed(2)}·${i + 1}`).join(' ')}) tracks ${esc(c.label)}: ${pct(c.eps2)} of its variance (one mode alone ${pct(c.best_single)})</div>`).join('')}
    <div class="mcx-note">A flag: the mode follows something that is not the particle's structure. Hover a line for the whole sentence; the full table is below the page.</div>`;
  if (o.onRows) o.onRows(rows);
}

// the page's card (#jcards): per mode / cluster every value tested, largest share first
async function mount(host, o) {
  if (!host || !wants(o.job)) return false;
  style();
  const card = document.createElement('section');
  card.className = 'panel mcx'; card.setAttribute('aria-label', 'artefact check of the modes');
  card.innerHTML = '<h3>Artefact check</h3><div class="mcx-note">Checking…</div>';
  host.appendChild(card);
  let d;
  try { d = await fetchCheck(o.api, o.job.name); }
  catch (e) { card.innerHTML = `<h3>Artefact check</h3><div class="mcx-note">Not available: ${esc(e.message || e)}</div>`; return true; }
  const alpha = d.alpha ?? 0.01, weak = d.weak ?? 0.03;
  const tbl = m => {
    const sig = t => t.p_adj != null && t.p_adj < alpha && (t.eps2 ?? 0) >= weak;
    const row = t => `<tr class="${sig(t) ? 'sig ' + (t.role === 'artefact' ? (t.eps2 >= (d.strong ?? 0.1) ? 'artefact' : 'check') : '') : ''}"
      title="${esc(t.level === 'micrograph' ? `per micrograph (${t.micrographs ?? '?'} micrographs; p by permuting the values among them)` : 'per particle (one-way analysis of variance)')}${t.role !== 'artefact' ? ' - a real state can follow this too: not counted as an artefact' : ''}">
      <td>${esc(t.label)}</td><td>${pct(Math.max(0, t.eps2 ?? 0))}</td><td>${t.r != null ? `${(+t.r).toFixed(2)} <span class="muted">[${(+t.r_lo).toFixed(2)}, ${(+t.r_hi).toFixed(2)}]</span>` : '–'}</td><td>${pfmt(t.p_adj)}</td></tr>`;
    const head = '<thead><tr><th>Value</th><th title="share of the mode\'s variance the value explains, above chance">Share</th><th title="Spearman r with a 95 % interval (per micrograph values: micrographs as the units)">r</th><th title="Holm-corrected over every test of the job">p</th></tr></thead>';
    const top = m.tests.slice(0, 5), rest = m.tests.slice(5);
    return `<div>${verdictLine(m, false)}<table>${head}<tbody>${top.map(row).join('')}</tbody></table>
      ${rest.length ? `<details><summary>${rest.length} more</summary><table>${head}<tbody>${rest.map(row).join('')}</tbody></table></details>` : ''}</div>`;
  };
  const parts = (d.tests_table || []).concat(d.clusters_table || []);
  card.innerHTML = `<h3>Artefact check <span class="muted">each ${d.clusters_table && d.clusters_table.length ? 'mode and cluster' : 'mode'} against the particles' own values · ${d.source === 'request' ? 'computed for this page' : 'made by the job'}</span></h3>
    ${parts.length ? `<div class="mcxg">${parts.map(tbl).join('')}</div>` : `<div class="mcx-note">${esc(d.note || 'Nothing to test.')}</div>`}
    <div class="mcx-note">Share = the part of a mode's variance the value explains, above what chance gives (per-particle values by a one-way analysis of variance; values that are one per micrograph by permuting them among the micrographs, so a mode's own micrograph-to-micrograph spread is not read as a link). p values are Holm-corrected over all ${d.tests || 0} tests; a mode is flagged when an artefact value explains ≥ ${pct(d.strong ?? 0.1)} (likely an artefact) or ≥ ${pct(weak)} (check) with p &lt; ${alpha}. Not counted as artefacts: the 2D class, the contrast scale and the pose confidence (a real state moves them too).</div>
    ${(d.skipped || []).length ? `<div class="mcx-note">Not tested: ${(d.skipped || []).map(esc).join('; ')}.</div>` : ''}`;
  return true;
}

window.CelerisModeCheck = {wants, flag, side, mount};
})();
