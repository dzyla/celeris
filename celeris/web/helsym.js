// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Helical symmetry job's page (helsymjob.py): the symmetry the job holds (chosen, else a map search's best family)
// with "Use in refinement" and a tab bar: All candidates (the first: one table of every method's candidates - layer
// lines of the segments and of the map, the scan of the class averages, the map search's families; the column "agrees
// with" lists the other methods that found the same lattice, hand aside), then one tab per method that ran, each the
// page of the earlier job type it replaces: Layer lines (web/helspectra.js viewer), Scan (web/helscan.js), Map search (web/helsearch.js). The tabs are
// given the job with its summary's part and its files (`part`), so they read what they read on their own jobs.
//   CelerisHelSym.mount(el, {job, file, theme, plotLayout, openViewer, jobForm, suggest, api, reload, open})
(function () {
'use strict';
const jidOf = j => typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
const STYLE = `
.hy { display: grid; gap: var(--gap); }
.hy-held { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; font-size: 13px; }
.hy-held.on { border-color: var(--data); }
.hy-tw { max-height: clamp(180px, calc(100vh - 540px), 460px); overflow: auto; }   /* the table scrolls on its own: the page head stays in the window */
.hy-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.hy-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; position: sticky; top: 0; background: var(--panel, var(--bg)); }
.hy-t td { text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.hy-t th.l, .hy-t td.l { text-align: left; }
.hy-t td.n { white-space: normal; color: var(--ink2); min-width: 10rem; }
.hy-t tr.on td { background: var(--data-dim); }
.hy-b { display: flex; gap: 4px; flex-wrap: nowrap; }
.hy-src { display: inline-block; border: 1px solid currentColor; border-radius: 4px; padding: 0 5px; font-size: 11.5px; font-weight: 600; }
.hy-head { display: grid; gap: 8px; }
.hy-head > h3 { margin: 0; }
.hy-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
.hy-tabs button.on { border-color: var(--data); color: var(--data); }
.hy-pane[hidden] { display: none; }
.hy-map { margin-top: var(--gap); }
.hy-map > h3 { margin: 0 0 6px; }
`;
const ROUTES = {layer_lines: 'Layer lines', scan: 'Scan', map_search: 'Map search'};
const COL = {layer_lines: '#3987e5', scan: '#d95926', map_search: '#199e70'};
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const f = (v, d) => typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '–';
const base = p => p.split('/').pop().replace(/^j\d+_/, '');
// the files of each method (the rest - figures of the run, the map search's maps - by elimination)
const LL_FILES = /^(helical_index_(segments|map)\.json|helical_spectra(_map)?(\.light)?\.(npz|png)(\.plot\.json)?|layer_lines(\.light)?\.png|lags(\.light)?\.png|map_views(\.light)?\.png|layer_lines_map\.mrc)$/;
const SCAN_FILES = /^(helscan_.*|helical_spectra_scan(\.light)?\.(npz|png)(\.plot\.json)?)$/;
const part = (j, route) => {
  const S = j.summary || {}, files = j.files || [];
  const keep = route === 'scan' ? x => SCAN_FILES.test(base(x.path)) : route === 'layer_lines' ? x => LL_FILES.test(base(x.path))
    : x => !SCAN_FILES.test(base(x.path)) && !LL_FILES.test(base(x.path));
  return {...j, files: files.filter(keep), summary: {...(S[route] || {}), chosen: S.chosen, chosen_history: S.chosen_history}};
};
// the same lattice (hand aside: layer lines and the scan give |twist|), as helindexjob._same
const same = (a, b) => String(a.sym || 'C1').toUpperCase() === String(b.sym || 'C1').toUpperCase()
  && Math.abs(a.rise_a - b.rise_a) <= 0.01 * b.rise_a && Math.abs(Math.abs(a.twist_deg) - Math.abs(b.twist_deg)) <= 0.5;
const from = r => r.route === 'map_search' ? `family ${r.family}` : r.route === 'scan' ? `scan #${r.rank}` : `${r.source} #${r.rank}`;
const measure = r => r.route === 'map_search'
  ? `score ${f(r.score, 3)} · covers ${typeof r.coverage === 'number' ? Math.round(100 * r.coverage) + ' %' : '–'}${typeof r.symmetry_cc === 'number' ? ` · cc ${f(r.symmetry_cc, 3)}` : ''}`
  : r.route === 'scan' ? `score ${f(r.score, 3)} ± ${f(r.se, 3)}${typeof r.lines_explained === 'number' ? ` · lines ${Math.round(100 * r.lines_explained)} %` : ''}`
  : `lines explained ${typeof r.explained === 'number' ? Math.round(100 * r.explained) + ' %' : '–'}${typeof r.missing === 'number' ? ` · ${r.missing} missing` : ''}`;
const twistOf = r => r.route === 'scan' ? (r.twist_in_range ?? r.twist_deg) : r.twist_deg;

async function mount(st, o) {
  if (!document.getElementById('hy-style')) {
    const s = document.createElement('style'); s.id = 'hy-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  // the method pages' own figures are drawn in their tabs: not repeated under Results
  j._heroFigs = (j.files || []).filter(x => /(^|_)landscape(\.light)?\.png$/.test(base(x.path))).map(x => x.path);
  st.className = 'stage';
  let hx = {};
  try { hx = await o.api(`/api/project/helindex/state?job=${encodeURIComponent(j.name)}`); } catch (e) { /* (no choice shown) */ }
  const chosen = hx.chosen || S.chosen, parts = hx.particles;
  const held = chosen || (typeof S.rise_a === 'number' ? {rise_a: S.rise_a, twist_deg: S.twist_deg, sym: S.helical_sym || 'C1', source: "the map search's best family"} : null);
  const rows = (hx.merged || S.candidates || []).map((r, i) => ({...r, i}));
  const agree = r => [...new Set(rows.filter(q => q.route !== r.route && same(q, {...r, twist_deg: twistOf(r)})).map(q => ROUTES[q.route]))];
  const routes = (S.routes || []).filter(r => ROUTES[r]);
  const users = hx.users || [];
  const hist = ((hx.history || S.chosen_history || []).slice(0, -1)).reverse();
  // the head: what the job holds and one tab bar - every method's candidates in one table (the first tab), then each
  // method's own page; the run's warnings are in the page's warning bar above
  const table = rows.length ? `<div class="hy-tw"><table class="hy-t"><thead><tr><th class="l">method</th><th class="l">from</th><th>sym</th><th title="rise per subunit">rise (Å)</th><th title="twist per subunit; ± : the hand is not seen in layer lines or class averages">twist (°)</th><th title="pitch of the 1-start helix">pitch (Å)</th><th class="l" title="each method's own measure">measure</th><th class="l" title="the other methods that list the same lattice (hand aside)">agrees with</th><th class="l"></th></tr></thead>
        <tbody>${rows.map(r => { const tw = twistOf(r), ag = agree(r), on = chosen && same(chosen, {...r, twist_deg: tw});
          return `<tr data-i="${r.i}" class="${on ? 'on' : ''}"><td class="l"><span class="hy-src" style="color:${COL[r.route]}">${ROUTES[r.route]}</span></td><td class="l">${esc(from(r))}</td><td>${esc(r.sym)}</td>
            <td>${f(r.rise_a, 3)}</td><td>${r.route === 'map_search' ? f(tw, 3) : '±' + f(Math.abs(tw), 2)}</td><td>${f(r.pitch_a, 1)}</td><td class="l n">${esc(measure(r))}</td><td class="l n">${esc(ag.join(', '))}</td>
            <td class="l"><div class="hy-b">${on ? '' : `<button class="go lv-small" data-ch="${r.i}" title="choose this candidate as the job's helical symmetry (asked first): a helical refinement then takes this job as its input">Choose…</button>`}${parts ? `<button class="lv-small" data-lat="${r.i}" title="a helical 3D refinement of the segments from a cylinder carrying this lattice (no map needed), twist as listed">Lattice start…</button><button class="lv-small" data-oth="${r.i}" title="the same with the twist's sign changed: layer lines and class averages do not show the hand">Other hand</button>` : ''}</div></td></tr>`; }).join('')}</tbody></table></div>` : '<p class="muted">No candidate.</p>';
  const tabs = ['candidates', ...routes];
  st.innerHTML = `<div class="hy">
    <div class="panel hy-head"><h3>Helical symmetry <span class="muted">${routes.map(r => ROUTES[r]).join(' · ') || 'no method ran'}${typeof S.seconds === 'number' ? ` · ${f(S.seconds, 1)} s` : ''}</span></h3>
      <div class="hy-held hsxch ${chosen ? 'on' : ''}">${held ? `<b>${chosen ? 'Chosen' : 'Held'}:</b> rise ${f(+held.rise_a, 4)} Å · twist ${f(+held.twist_deg, 3)}° · ${esc(held.sym || 'C1')}
          <span class="muted">(${esc(held.source || 'typed')}${chosen ? '' : '; nothing chosen yet'})</span>
          <button class="go lv-small" id="hyuse" title="a helical 3D refinement with this job as its Helical symmetry from input: the rise, twist and point group filled in">Use in refinement…</button>
          ${users.length ? `<span class="muted">used by ${users.map(u => esc(u.name)).join(', ')}</span>` : ''}
          ${hist.length ? `<span class="muted">earlier: ${hist.map(h => `${f(+h.rise_a, 4)} Å / ${f(+h.twist_deg, 3)}° ${esc(h.sym || 'C1')}`).join('; ')}</span>` : ''}`
        : `<b>Nothing chosen yet.</b> <span class="muted">Choose one of the candidates; a helical refinement can then take this job as its input. Layer lines and class averages show |twist|, not the hand.</span>`}</div>
      <div class="hy-tabs" role="tablist">${tabs.map(r => `<button role="tab" class="lv-small" data-tab="${r}">${r === 'candidates' ? `All candidates (${rows.length})` : ROUTES[r]}</button>`).join('')}</div>
    </div>
    <div class="hy-pane" data-pane="candidates" hidden><div class="panel">${table}</div></div>
    ${routes.map(r => `<div class="hy-pane" data-pane="${r}" hidden></div>`).join('')}
  </div>`;
  const reload = o.reload || (() => {});
  const ch = async (r, source) => {
    if (!window.CelerisHelSpectra) return;
    let res;
    try { res = await CelerisHelSpectra.choose(o.api, j.name, {rise_a: r.rise_a, twist_deg: r.route === 'map_search' ? r.twist_deg : Math.abs(twistOf(r)), sym: r.sym, source}); }
    catch (e) { if (window.tell) window.tell(e.message); return; }
    if (!res) return;
    if (res.copied && o.open) o.open(res.job); else reload();
  };
  st.querySelectorAll('[data-ch]').forEach(b => b.onclick = () => { const r = rows[+b.dataset.ch]; ch(r, `${ROUTES[r.route].toLowerCase()} ${from(r)}`); });
  const lattice = (r, sign) => o.jobForm && o.jobForm('Refine3D', {particles: parts, poses: 'none', helical_rise_a: r.rise_a, helical_twist_deg: sign * twistOf(r), helical_sym: r.sym, helical_start: 'lattice', helical_search: true});
  st.querySelectorAll('[data-lat]').forEach(b => b.onclick = () => lattice(rows[+b.dataset.lat], 1));
  st.querySelectorAll('[data-oth]').forEach(b => b.onclick = () => lattice(rows[+b.dataset.oth], -1));
  const use = st.querySelector('#hyuse');
  if (use) use.onclick = async () => {
    let ins = {helix: jidOf(j)};
    try { const sug = ((o.suggest ? await o.suggest(j) : []) || []).find(x => x.type === 'Refine3D' && (x.inputs || {}).helix); if (sug) ins = {...sug.inputs, ...(sug.settings || {})}; } catch (e) {}
    o.jobForm && o.jobForm('Refine3D', {...ins, __from: jidOf(j)});
  };
  // the tabs: each method's own page, mounted the first time it is opened
  const done = {};
  const show = async r => {
    st.querySelectorAll('.hy-tabs [data-tab]').forEach(b => { b.classList.toggle('on', b.dataset.tab === r); b.setAttribute('aria-selected', b.dataset.tab === r); });
    st.querySelectorAll('.hy-pane').forEach(p => { p.hidden = p.dataset.pane !== r; });
    if (done[r] || r === 'candidates') return;
    done[r] = true;
    const pane = st.querySelector(`.hy-pane[data-pane="${r}"]`), inner = document.createElement('div');
    pane.appendChild(inner);
    const pj = part(j, r);
    try {
      if (r === 'map_search' && window.CelerisHelSearch) await CelerisHelSearch.mount(inner, {...o, job: pj, reload});
      else if (r === 'scan' && window.CelerisHelScan) await CelerisHelScan.mount(inner, {...o, job: pj, reload});
      else if (r === 'layer_lines' && window.CelerisHelSpectra) {
        await CelerisHelSpectra.viewer(inner, {...o, job: j, hx, reload, chosen: false});
        const m = (pj.files || []).find(x => base(x.path) === 'layer_lines_map.mrc') || (!routes.includes('map_search') && (j.files || []).find(x => base(x.path) === 'aligned.mrc'));
        if (m && o.openViewer) {
          const ax = (hx.map || {}).axis, sec = document.createElement('section');
          sec.className = 'panel hy-map';
          sec.innerHTML = `<h3>The map <span class="muted">with its helical axis on z${ax && ax.tilt_deg != null ? ` (its density's long axis was ${ax.tilt_deg}° from z)` : ''}: the side views were projected about this axis</span></h3><div class="hy-v3 v3host"></div>`;
          pane.appendChild(sec);
          try { await o.openViewer(sec.querySelector('.hy-v3'), j, [{path: m.path}]); } catch (e) {}
        }
      }
    } catch (e) { inner.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; }
  };
  st.querySelectorAll('.hy-tabs [data-tab]').forEach(b => b.onclick = () => show(b.dataset.tab));
  await show('candidates');
}

window.CelerisHelSym = {mount};
})();
