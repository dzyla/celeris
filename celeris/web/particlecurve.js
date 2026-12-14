// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Particles vs resolution job's page (particlecurve.py): the plot (1/d^2 against ln N, fit, points left out) beside what
// it says in plain words and the predicted particles per target; below, every count, the fit's limits and the notes.
//   CelerisParticleCurve.mount(el, {job, drawFigure})
(function () {
'use strict';
const STYLE = `
.pc-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
.pc-hero > .pside { display: grid; gap: var(--gap); align-items: start; min-width: 0; }
@container jp (min-width: 56rem) { .pc-hero { grid-template-columns: minmax(0, 1fr) clamp(22rem, 34cqi, 38rem); } }
.pc-says { font-size: 13.5px; line-height: 1.5; margin: 0 0 8px; }
.pc-says.big { font-size: 15px; font-weight: 600; }
.pc-tag { display: inline-block; padding: 1px 8px; border-radius: 9px; font-size: 11.5px; font-weight: 600; background: var(--well); color: var(--ink2); white-space: nowrap; }
.pc-tag.flat, .pc-tag.flattening { background: var(--serious); color: #1a0f0a; }
.pc-tag.ex { color: var(--serious); }
.pc-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.pc-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); }
.pc-t td { text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--line); }
.pc-t th:first-child, .pc-t td:first-child { text-align: left; }
.pc-t tr.you td { background: var(--data-dim); }
.pc-t tr.out td { color: var(--ink3); }
.pc-tw { overflow-x: auto; }
.pc-bs { display: grid; grid-template-columns: repeat(auto-fit, minmax(10rem, 1fr)); gap: 6px 14px; margin: 0 0 8px; }
.pc-bs dt { color: var(--ink3); font-size: 11.5px; } .pc-bs dd { margin: 0; font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.pc-note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin: 6px 0 0; }
.pc-below { display: grid; gap: var(--gap); margin-top: var(--gap); grid-template-columns: repeat(auto-fit, minmax(min(100%, 26rem), 1fr)); align-items: start; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const num = n => {
  if (typeof n !== 'number') return '–';
  if (n >= 1e12) return n.toExponential(1).replace('e+', ' × 10^');
  if (n >= 1e9) return (n / 1e9).toPrecision(3) + ' billion';
  if (n >= 1e6) return (n / 1e6).toPrecision(3) + ' million';
  return (n >= 1000 ? Math.round(n / 100) * 100 : Math.round(n)).toLocaleString();
};
const f2 = v => typeof v === 'number' ? v.toFixed(2) : '–';
const f0 = v => typeof v === 'number' ? String(Math.round(v)) : '–';

function mount(st, o) {
  if (!document.getElementById('pc-style')) {
    const s = document.createElement('style'); s.id = 'pc-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  const fig = (j.files || []).find(f => /particle_curve\.png$/.test(f.path));
  j._heroFigs = fig ? [fig.path] : [];                 // shown here, not again under Results
  st.className = 'stage';
  const hasB = typeof S.b_a2 === 'number';
  const last = S.last_doubling || null, gu = S.guinier || null, ref = S.refined || null;
  const lastText = last ? `The last doubling (${last.n_from.toLocaleString()} → ${last.n_to.toLocaleString()} particles) moved the resolution from ${f2(last.d_from_a)} to ${f2(last.d_to_a)} Å` +
    (typeof last.line_d_from_a === 'number' ? `; the line predicts a start at ${f2(last.line_d_from_a)} Å.` : '.') : '';
  const used = S.counts_used || [];
  const rows = S.rows || [], tg = S.targets || [];
  const hiCol = tg.some(t => typeof t.n_high_part === 'number');
  st.innerHTML = `<div class="pc-hero">
      <div class="panel"><h3>Particles vs resolution <span class="muted">1/d² against ln N · line fitted through the counts in the limits</span></h3><div class="vplot" id="pcfig"></div></div>
      <aside class="pside" aria-label="what the curve says">
        <div class="panel"><h3>What this says <span class="pc-tag ${esc(S.straightness)}">${esc(S.straightness || '')}</span></h3>
          <dl class="pc-bs">
            <div><dt>B from this curve (fixed poses)</dt><dd>${hasB ? `${f0(S.b_a2)} ± ${f0(S.b_se_a2)} Å²` : 'no line'}</dd></div>
            <div><dt title="the slopes of the lower and upper half of the counts in the fit">B low-N / high-N part</dt><dd>${f0(S.b_low_n_a2)} / ${f0(S.b_high_n_a2)} Å²</dd></div>
            ${gu ? `<div><dt title="fit to the map's amplitudes, from ${esc(gu.job)}">Map's Guinier B (another measure)</dt><dd>${f0(gu.b_a2)} Å²</dd></div>` : ''}
          </dl>
          ${hasB ? '' : `<p class="pc-says big">No line fitted: ${esc(S.why_no_fit || '')}.</p>`}
          <p class="pc-says">${esc(S.straightness_text || '')}</p>
          ${lastText ? `<p class="pc-says">${esc(lastText)}</p>` : ''}
          ${gu ? `<p class="pc-note">The curve's B says how fast resolution costs particles; the Guinier B is a fit to the map's amplitudes. They measure different things and need not agree.</p>` : ''}
          <p class="pc-note">⚠ ${esc(S.note_fixed_poses || '')}</p>
        </div>
        ${tg.length ? `<div class="panel"><h3>Particles to reach a resolution <span class="muted">from the line${hiCol ? ' and from its high-N part alone' : ''}</span></h3><div class="pc-tw"><table class="pc-t">
          <thead><tr><th>target</th><th title="on the whole line; ± 2 standard errors">N (range)</th>${hiCol ? '<th title="on the line through the high-N part: the safer one when the curve flattens">N high-N part</th>' : ''}<th></th></tr></thead>
          <tbody>${tg.map(t => `<tr class="${t.user ? 'you' : ''}"><td>${t.d_a} Å${t.user ? ' (yours)' : ''}</td><td>${num(t.n)} <span class="muted">(${num(t.n_lo)} – ${num(t.n_hi)})</span></td>${hiCol ? `<td>${typeof t.n_high_part === 'number' ? num(t.n_high_part) : '–'}</td>` : ''}<td><span class="pc-tag ${t.kind === 'extrapolation' ? 'ex' : ''}">${t.kind === 'extrapolation' ? 'extrapolation' : 'interpolation'}</span>${t.beyond_nyquist ? ' <span class="pc-tag ex" title="past the particles\' Nyquist (twice their pixel size): not reachable with these images, whatever the number of particles">past Nyquist</span>' : ''}</td></tr>`).join('')}</tbody></table></div>
          <p class="pc-note">Extrapolations assume the line goes on and nothing else limits the map. An estimate, not a promise.</p></div>` : ''}
      </aside>
    </div>
    <div class="pc-below">
      <div class="panel"><h3>Every count <span class="muted">${used.length} of ${rows.length} in the fit (${esc((S.fit_limits_a || [])[0])} – ${esc((S.fit_limits_a || [])[1])} Å)</span></h3><div class="pc-tw"><table class="pc-t">
        <thead><tr><th>particles</th><th>resolution</th><th title="the draws' range">range</th><th>draws</th>${ref ? '<th title="the first draw refined locally from its own half maps">refined</th>' : ''}<th>fit</th></tr></thead>
        <tbody>${rows.map(r => { const rr = ref ? (ref.rows || []).find(x => x.n === r.n) : null; return `<tr class="${r.used ? '' : 'out'}"><td>${r.n.toLocaleString()}</td><td>${f2(r.d_a)} Å</td><td>${f2(r.d_min_a)} – ${f2(r.d_max_a)}</td><td>${r.draws}</td>${ref ? `<td>${rr ? `${f2(rr.refined_a)} Å` : '–'}</td>` : ''}<td>${r.used ? 'used' : esc(r.excluded)}</td></tr>`; }).join('')}</tbody></table></div>
        <p class="pc-note">Resolution: corrected masked FSC 0.143, fractional crossing. Same mask for every count (${esc(S.mask)}, ${typeof S.mask_share === 'number' ? (100 * S.mask_share).toFixed(1) : '–'} % of the box), ${esc(S.sym)}, box ${esc(S.box)} at ${esc(S.apix)} Å/px, halves ${esc(S.halves)}${S.half_counts ? ` (${S.half_counts.map(v => v.toLocaleString()).join(' / ')})` : ''}.</p></div>
      <div class="panel"><h3>How to read it</h3>
        <p class="pc-note">${esc(S.note_count || '')} ${typeof S.asu_per_particle === 'number' ? `Here each particle is ${S.asu_per_particle} asymmetric unit${S.asu_per_particle === 1 ? '' : 's'} (${(S.asymmetric_units || 0).toLocaleString()} in all): that moves the line up or down, not its slope.` : ''}</p>
        ${typeof S.duplicates_removed === 'number' && S.duplicates_removed ? `<p class="pc-note">${S.duplicates_removed.toLocaleString()} duplicates (centres closer than ${esc(S.duplicate_distance_a)} Å) were left out.</p>` : ''}
        ${ref ? `<p class="pc-note">Subsets refined locally (${esc(ref.iters)} iterations from poses moved ${esc(ref.perturb_deg)}°, maps low-passed to 8 Å, ${f0(ref.seconds)} s in all): B ${f0(ref.b_a2)} Å² vs ${f0(S.b_a2)} at fixed poses. The full set's own line in that column is the control: how far this refinement gets back with all particles.</p>` : ''}
        <p class="pc-note">${typeof S.seconds === 'number' ? `Took ${f0(S.seconds)} s: back-projection ${f0(S.seconds_insert)} s, solving ${f0(S.seconds_solve)} s, FSC ${f0(S.seconds_fsc)} s.` : ''}</p>
      </div>
    </div>`;
  // the plot inside the window (the hero's height), its text at reading size, without the figure's own title lines
  // (the card's heading and the key numbers say them): drawn at a 1100 px page width it was 1000 px tall, 20 px text
  const tall = () => Math.max(320, (parseFloat(getComputedStyle(document.querySelector('#main') || document.body).getPropertyValue('--hero-h')) || 700) - 70);
  if (fig) o.drawFigure(st.querySelector('#pcfig'), fig, j, {maxHeight: tall, maxFontScale: 1.15, noTitles: true});
}
window.CelerisParticleCurve = {mount};
})();
