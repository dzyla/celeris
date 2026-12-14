// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The gain card of a MotionCtf page (gainest.py, gaincheck_api.py): the fixed-pattern check every run makes - the
// per-pixel pattern that reproduces between two halves of the movies (counting noise does not), as frames are read and
// with the gain the job uses, per window of movies - its verdict, the gain estimated from the movies (gain estimate:
// groups, segments between re-gains, precision, files to reuse) and the gain's defects. A gain that leaves a pattern
// gets "Estimate a correction…": the MotionCtf form with gain estimate on top of that gain (a new job; nothing is
// applied to this one).
//   CelerisGainCheck.wants(job), CelerisGainCheck.mount(host, {job, api, file, form}) -> Promise<bool>
(function () {
'use strict';
const STYLE = `
.gck { grid-column: 1 / -1; display: grid; gap: 10px; }
.gck > h3 { margin: 0; }
.gck .gckv { font-size: 13px; line-height: 1.45; padding: 8px 10px; border-radius: 8px; background: var(--well); }
.gck .gckv.bad { border-left: 3px solid var(--warn, #d9822b); }
.gck .gckv.ok { border-left: 3px solid var(--good, #3c9d5d); }
.gck table { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.gck th, .gck td { padding: 3px 10px 3px 0; text-align: right; white-space: nowrap; }
.gck th:first-child, .gck td:first-child { text-align: left; }
.gck .gckt { overflow-x: auto; }
.gck .gckn { font-size: 12.5px; color: var(--ink2); line-height: 1.45; }
.gck .gckn code { font-size: 12px; word-break: break-all; }
.gck .gckf { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr)); gap: var(--gap, 10px); }
.gck .gckf img { width: auto; max-width: 100%; height: auto; max-height: min(640px, 80vh); border-radius: 8px; display: block; }   /* a lone wide figure in a short window: inside the window */
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const pc = v => v == null ? '–' : `${(+v).toFixed(+v < 1 ? 2 : 1)} %`;
const VERDICT = {
  corrected: 'The movies look gain-corrected: no fixed detector pattern above what a gain leaves.',
  uncorrected: 'No gain was given, but the movies carry a fixed detector pattern: they are probably not gain-corrected.',
  residual: 'The gain leaves a residual fixed pattern: a stale gain (another session) or the wrong one.',
  adds: 'The gain makes the fixed pattern stronger and does not describe the movies\' own pattern: wrong orientation, another detector\'s gain, or movies corrected already.',
  noisy_gain: 'The gain describes the movies\' fixed pattern; what is left with it is the gain\'s own pattern (mostly the reference\'s own counting noise), not the movies\'.',
  estimated: 'The gain was estimated from these movies.',
  unknown: 'Not measured yet.',
};

function wants(j) { return !!j && j.type === 'MotionCtf' && ['finished', 'running', 'cancelled', 'failed'].includes(j.status); }

async function mount(host, o) {
  const j = o.job;
  if (!document.getElementById('gck-style')) { const s = document.createElement('style'); s.id = 'gck-style'; s.textContent = STYLE; document.head.appendChild(s); }
  const d = await o.api('/api/project/gaincheck?job=' + encodeURIComponent(j.name));
  const fp = d.fixed_pattern, est = d.estimate;
  if (d.gain_off && !fp && !est && !d.gain_defects) {     // gain "none" (a quick run): said, so that no verdict reads as "corrected"
    const c = document.createElement('section');
    c.className = 'card pad gck'; c.setAttribute('aria-label', 'gain and fixed pattern');
    c.innerHTML = `<h3>Gain and fixed pattern</h3><div class="gckv">The gain was turned off for this job (gain <code>none</code>, a quick run): no gain was applied, no orientation was searched, and the movies were not checked for a fixed detector pattern. Whether they needed a gain was not measured.</div>`;
    host.appendChild(c);
    return true;
  }
  if (!fp && !est && !d.gain_defects) return false;
  const card = document.createElement('section');
  card.className = 'card pad gck'; card.setAttribute('aria-label', 'gain and fixed pattern');
  const warn = d.warning || '';
  const v = fp ? fp.verdict : 'unknown', bad = ['uncorrected', 'residual', 'adds'].includes(v) || (v === 'noisy_gain' && !!warn);
  const groups = Object.entries((d.check || {}).groups || {});
  const rows = [];
  groups.forEach(([shape, g]) => {
    const ev = (g.windows || []).slice();
    if (g.current && !ev.some(w => w.t === g.current.t)) ev.push(Object.assign({}, g.current, {partial: true}));
    ev.forEach((w, k) => rows.push(`<tr><td>${groups.length > 1 ? esc(shape) + ' · ' : ''}${w.partial ? 'so far' : 'window ' + (k + 1)}</td>
      <td>${(+w.movies || 0).toLocaleString()}</td><td>${pc((w.raw || {}).rms_pct)}</td><td>${w.corrected ? pc(w.corrected.rms_pct) : '–'}</td>
      <td>${w.corrected && w.corrected.match != null ? `${Math.round(100 * w.corrected.match)} %` : '–'}</td><td>${w.corrected ? pc(w.corrected.own_pct) : '–'}</td>
      <td>${((w.corrected || w.raw || {}).r ?? 0).toFixed(3)}</td><td>${(w.corrected || w.raw || {}).poisson_pct != null ? pc((w.corrected || w.raw).poisson_pct) : '–'}</td>
      <td>${esc(w.verdict || '')}</td></tr>`));
  });
  const gainTxt = d.gain === 'estimate' ? 'estimated from the movies' + (d.gain_base ? ` (a correction of ${esc(d.gain_base.split('/').pop())})` : '')
    : d.gain ? `<code>${esc(d.gain)}</code>${d.orientation ? ` (${esc(d.orientation)})` : ''}` : 'none (the movies are taken as gain-corrected)';
  let estHtml = '';
  if (est) {
    const segRows = [];
    (est.groups || []).forEach(g => (g.segments || []).forEach(s => {
      const i = s.info || {};
      segRows.push(`<tr><td>${esc(g.key)}${g.segments.length > 1 ? ' · segment ' + (s.index + 1) : ''}</td><td>${(+s.movies).toLocaleString()}</td>
        <td>${pc(i.pattern_pct)}</td><td>${pc(i.pixel_noise_pct)}</td><td>${pc(i.residual_pct)}</td><td>${i.counts_per_pixel != null ? Math.round(i.counts_per_pixel).toLocaleString() : '–'}</td>
        <td>${(i.defects || 0).toLocaleString()}</td></tr>`);
    }));
    const changes = (est.groups || []).flatMap(g => (g.changes || []).map(c => `${esc(g.key)}: between movies ${c.between[0]} and ${c.between[1]} (cross-correlation ${(+c.ratio).toFixed(2)} of the within-segment one)`));
    const files = (est.groups || []).flatMap(g => (g.segments || []).map(s => s.path)).filter(Boolean);
    estHtml = `<h4 style="margin:4px 0 0">Estimated gain</h4>
      <div class="gckn">From ${(+est.movies_used).toLocaleString()} of ${(+est.movies_available).toLocaleString()} movies, spread over the session (order: ${esc(est.order || '')}). Pattern = the detector's
        fixed pattern in the movies; noise = the per-pixel error of an estimate without shrinkage (counting); residual = the error expected after each part (columns, rows, pixels) is shrunk by how well it reproduces.</div>
      <div class="gckt"><table><thead><tr><th>Frames (px)</th><th>Movies</th><th>Pattern</th><th>Noise</th><th>Residual</th><th>e⁻ / px</th><th>Defects</th></tr></thead><tbody>${segRows.join('')}</tbody></table></div>
      ${changes.length ? `<div class="gckv bad">The detector's pattern changed during the session (a re-gain or a detector change): ${changes.join('; ')}. One gain per segment.</div>` : ''}
      <div class="gckn">Gain file${files.length > 1 ? 's' : ''} (another job's gain setting can take ${files.length > 1 ? 'them' : 'it'}; the movies' own row order): ${files.map(f => `<code>${esc(f)}</code>`).join(', ')}</div>`;
  }
  const offer = ['residual', 'adds'].includes(v) && d.gain && d.gain !== 'estimate';
  const figs = [d.figures.estimate && ['Estimated gain', d.figures.estimate], d.figures.defects && ['Gain defects', d.figures.defects]].filter(Boolean);
  const gd = d.gain_defects;
  card.innerHTML = `<h3>Gain and fixed pattern</h3>
    <div class="gckv ${bad ? 'bad' : v === 'corrected' || v === 'estimated' ? 'ok' : ''}">${esc(VERDICT[v] || v)}${warn ? `<div style="margin-top:4px">${esc(warn)}</div>` : ''}
      ${offer ? `<div style="margin-top:6px"><button type="button" class="quiet" id="gckfix" title="a new MotionCtf job: gain estimate with this gain as gain_base - the estimate corrects it">Estimate a correction…</button></div>` : ''}</div>
    <div class="gckn">Gain: ${gainTxt}.${gd ? ` Defect pixels in it: ${(+gd.defects || 0).toLocaleString()}.` : ''}</div>
    ${rows.length ? `<div class="gckn">Fixed pattern = the per-pixel structure that reproduces between two halves of the movies (counting noise does not), rms in % of the mean at the micrographs' pixel size;
      a window is ${d.thresholds.window} movies. Flagged at ${d.thresholds.uncorrected_pct} % without a gain, ${d.thresholds.residual_pct} % of the movies' pattern left by a gain;
      a gain matching under ${Math.round(100 * (d.thresholds.match_min ?? 0.3))} % of the movies' pattern is not theirs. A gain's own pattern (its counting noise) is flagged only when it adds
      ${Math.round(100 * (d.thresholds.noisy_gain ?? 0.25))} % to a micrograph's noise variance.</div>
      <div class="gckt"><table><thead><tr><th></th><th>Movies</th><th>As read</th><th>With the gain</th><th title="share of the movies' own pattern the gain describes">Gain matches</th><th title="the gain's own pattern, which the movies do not have (its counting noise)">Gain's own</th><th>r halves</th><th>Counting noise</th><th>Verdict</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>` : ''}
    ${estHtml}
    ${figs.length ? `<div class="gckf">${figs.map(([t, p]) => `<figure style="margin:0"><img loading="lazy" alt="${esc(t)}" src="${o.file(p)}"><figcaption class="gckn">${esc(t)}</figcaption></figure>`).join('')}</div>` : ''}`;
  host.appendChild(card);
  const fix = card.querySelector('#gckfix');
  if (fix && o.form) fix.onclick = () => o.form('MotionCtf', Object.assign({}, j.params || {}, {gain: 'estimate', gain_base: d.gain}));
  return true;
}

window.CelerisGainCheck = {wants, mount};
})();
