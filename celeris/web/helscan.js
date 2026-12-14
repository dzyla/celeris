// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The helical symmetry scan's page (helscanjob.py): the ranked candidates with their score, its error, the share of the
// observed layer lines each explains and what the class averages cannot tell apart (ties, the hand, lattices of one
// pitch, multiples), the landscape figure beside them. Choose… stores a candidate as the job's symmetry (the job then
// holds "helix": the Helical symmetry from input of a refinement) through CelerisHelSpectra.choose; "Refine3D (lattice
// start)" and "Other hand" open a helical refinement of the segments from a lattice start with the candidate's values.
//   CelerisHelScan.mount(el, {job, file, api, jobForm, reload})
(function () {
'use strict';
const STYLE = `
.hsc { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
@container jp (min-width: 72rem) { .hsc { grid-template-columns: minmax(0, 1fr) clamp(24rem, 34cqi, 34rem); } }
.hsc-tw { max-height: clamp(220px, calc(var(--hero-h, 700px) - 140px), 640px); overflow: auto; }
.hsc-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.hsc-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; position: sticky; top: 0; background: var(--panel, var(--bg)); }
.hsc-t td { text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.hsc-t th.l, .hsc-t td.l { text-align: left; }
.hsc-t td.n { white-space: normal; color: var(--ink2); min-width: 14rem; }
.hsc-t tr.tie td { background: var(--well); }
.hsc-t tr.on td { background: var(--data-dim); }
.hsc-b { display: flex; gap: 6px; flex-wrap: wrap; }
.hsc-warn { color: var(--serious, #ec835a); font-size: 12.5px; margin: 4px 0 0; }
.hsc-fig img { width: 100%; height: auto; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const f = (v, d) => typeof v === 'number' ? v.toFixed(d) : '–';

async function mount(st, o) {
  if (!document.getElementById('hsc-style')) {
    const s = document.createElement('style'); s.id = 'hsc-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  j._heroFigs = (j.files || []).filter(x => /helscan_landscape(\.light)?\.png$/.test(x.path)).map(x => x.path);
  st.className = 'stage';
  const fdata = (j.files || []).find(x => /helscan_candidates\.json$/.test(x.path));
  if (!fdata) { st.innerHTML = '<div class="launch">no candidate table in this job</div>'; return; }
  let d;
  try { d = await (await fetch(o.file(fdata.path))).json(); } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  let state = {};
  try { state = await o.api(`/api/project/helindex/state?job=${encodeURIComponent(j.name)}`); } catch (e) { /* (no choice shown) */ }
  const parts = state.particles, chosen = state.chosen;
  const rows = d.candidates || [];
  const fig = (j.files || []).find(x => /helscan_landscape\.png$/.test(x.path));
  const head = `<tr><th class="l">#</th><th>sym</th><th title="rise per subunit">rise (Å)</th><th title="|twist| per subunit, inside the scanned range: the hand is not seen in projections">|twist| (°)</th><th title="pitch of the 1-start helix">pitch (Å)</th><th title="leave-one-view-out score of the class averages (mean over classes)">score</th><th title="standard error over the classes">± se</th><th title="share of the observed layer lines this lattice explains">lines</th><th class="l">what the class averages cannot tell apart</th><th class="l"></th></tr>`;
  const body = rows.map(c => {
    const tw = Math.abs(c.twist_in_range ?? c.twist_deg);
    const notes = [c.tie_with_best ? `tied with #1 (${f(c.behind_best, 3)} ± ${f(c.behind_se, 3)} behind)` : '', ...(c.notes || [])].filter(Boolean);
    return `<tr class="${c.tie_with_best ? 'tie' : ''}${chosen && Math.abs(chosen.rise_a - c.rise_a) < 1e-3 && Math.abs(Math.abs(chosen.twist_deg) - tw) < 1e-3 ? ' on' : ''}">
      <td class="l">${c.rank}</td><td>${esc(c.sym)}</td><td>${f(c.rise_a, 3)}</td><td>${f(tw, 2)}</td><td>${f(c.pitch_a, 1)}</td>
      <td>${f(c.score, 3)}</td><td>${f(c.se, 3)}</td><td>${typeof c.lines_explained === 'number' ? Math.round(100 * c.lines_explained) + ' %' : '–'}</td>
      <td class="l n">${esc(notes.join('; '))}</td>
      <td class="l"><div class="hsc-b"><button class="go lv-small" data-ch="${c.rank}" title="choose this candidate as the job's helical symmetry (asked first): a helical refinement then takes this job as its input">Choose…</button>${parts ? `<button class="lv-small" data-lat="${c.rank}" title="a helical 3D refinement of these segments from a lattice start with this candidate (twist as listed)">Refine3D (lattice start)</button><button class="lv-small" data-oth="${c.rank}" title="the same with the twist's sign changed: the hand is not determined by the class averages">Other hand</button>` : ''}</div></td></tr>`;
  }).join('');
  const warns = (S.warnings || d.warnings || []).map(w => `<p class="hsc-warn">${esc(w)}</p>`).join('');
  st.innerHTML = `<div class="hsc">
    <div class="panel"><h3>Candidates <span class="muted">${(S.classes || 0)} class averages of ${(S.segments || 0).toLocaleString()} segments · ${S.lines ?? 0} layer lines · ${f(S.seconds, 1)} s</span></h3>
      ${chosen ? `<p>Chosen: rise ${f(+chosen.rise_a, 4)} Å · twist ${f(+chosen.twist_deg, 3)}° · ${esc(chosen.sym)}</p>` : '<p class="muted">Nothing chosen yet: the job proposes, the symmetry is your choice.</p>'}
      <div class="hsc-tw"><table class="hsc-t"><thead>${head}</thead><tbody>${body}</tbody></table></div>${warns}</div>
    ${fig ? `<div class="panel hsc-fig"><h3>Score landscape</h3><div id="hscfig"><img alt="landscape" src="${o.file(fig.path)}"></div></div>` : ''}
  </div>`;
  if (fig && o.drawFigure) o.drawFigure(st.querySelector('#hscfig'), fig, j);     // (with its key: what the colour and the numbered circles are)
  const get = k => rows.find(c => c.rank === +k);
  // the rise / twist search's bounds for the run from the candidate's own uncertainty: +- 3 grid steps of the scan
  // (rise_step_a / twist_step_deg), within 1 - 10 % of the rise and 1 - 10 deg; older scans: the refinement's
  // default (0 = +- 3 % / +- 3 deg)
  const bounds = (c, tw) => {
    if (!(c.rise_step_a > 0 && c.twist_step_deg > 0)) return {};
    const hr = Math.min(Math.max(3 * c.rise_step_a, 0.01 * c.rise_a), 0.1 * c.rise_a);
    const ht = Math.min(Math.max(3 * c.twist_step_deg, 1), 10);
    const r4 = x => +x.toFixed(4), r3 = x => +x.toFixed(3);
    return {helical_rise_min_a: r4(c.rise_a - hr), helical_rise_max_a: r4(c.rise_a + hr),
      helical_twist_min_deg: r3(tw - ht), helical_twist_max_deg: r3(tw + ht)};
  };
  const lattice = (c, sign) => { const tw = sign * Math.abs(c.twist_in_range ?? c.twist_deg); return o.jobForm && o.jobForm('Refine3D', {particles: parts, poses: 'none', helical_rise_a: c.rise_a,
    helical_twist_deg: tw, helical_sym: c.sym, helical_start: 'lattice', helical_search: true, ...bounds(c, tw)}); };
  st.querySelectorAll('[data-lat]').forEach(b => b.onclick = () => lattice(get(b.dataset.lat), 1));
  st.querySelectorAll('[data-oth]').forEach(b => b.onclick = () => lattice(get(b.dataset.oth), -1));
  st.querySelectorAll('[data-ch]').forEach(b => b.onclick = async () => {
    const c = get(b.dataset.ch);
    if (!window.CelerisHelSpectra) return;
    const r = await CelerisHelSpectra.choose(o.api, j.name, {rise_a: c.rise_a, twist_deg: Math.abs(c.twist_in_range ?? c.twist_deg), sym: c.sym, source: `scan #${c.rank}`});
    if (r && o.reload) o.reload();
  });
}

window.CelerisHelScan = {mount};
})();
