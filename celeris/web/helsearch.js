// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The helical symmetry search job's page (helsearch.py): the score landscape (rise vs twist) with the candidate
// families beside it; click a candidate to see it on the landscape, its numbers and, for a family's generator, its
// symmetrised map in the 3D viewer below; "Use in refinement" opens a helical 3D refinement with it filled in.
//   CelerisHelSearch.mount(el, {job, file, theme, plotLayout, openViewer, jobForm, suggest, api, reload, open})
//   suggest(job) -> the job's next-step suggestions (its Refine3D one gives the inputs of "Use in refinement");
//   Choose… makes a candidate the symmetry the job holds (helix: the Helical symmetry from input of a refinement;
//   without a choice it holds its best family) through CelerisHelSpectra.choose
(function () {
'use strict';
// a job's number: the job list's rows carry id, the job page's payload only its name ("084_...")
const jidOf = j => typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
const STYLE = `
/* landscape | candidates and the chosen family from 72rem of page width (layout.css: container jp); narrower, the
   landscape takes the row and the two panels share the next one */
.hs-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
.hs-hero > .hside { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr)); gap: var(--gap); align-items: start; }
@container jp (min-width: 72rem) { .hs-hero { grid-template-columns: minmax(0, 1fr) clamp(26rem, 32cqi, 36rem); } .hs-hero > .hside { grid-template-columns: minmax(0, 1fr); } }
.hs-land { min-height: 300px; }
/* the landscape takes under half the hero so the candidates and "Use in refinement" are in view below it */
.hs-land .plot { height: clamp(240px, min(calc(var(--hero-h, 700px) * 0.45), 40cqi), 620px); }
.hs-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.hs-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.hs-t th:first-child, .hs-t td:first-child { text-align: left; }
.hs-t td { text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.hs-t tr.c { cursor: pointer; } .hs-t tr.c:hover td { background: var(--well); }
.hs-t tr.on td { background: var(--data-dim); }
.hs-t tr.mem td { color: var(--ink2); } .hs-t tr.mem td:first-child { padding-left: 18px; }
.hs-t .fam { display: inline-block; min-width: 18px; height: 18px; line-height: 18px; border-radius: 9px; text-align: center; font-weight: 700; font-size: 11px; color: #06222a; margin-right: 6px; }
.hs-tw { max-height: clamp(140px, calc(var(--hero-h, 700px) * 0.55 - 150px), 420px); overflow: auto; }
.hs-det table { width: 100%; font-size: 13px; border-collapse: collapse; }
.hs-det td { padding: 2px 0; } .hs-det td:first-child { color: var(--ink2); padding-right: 10px; } .hs-det td:last-child { text-align: right; }
.hs-det .note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin: 8px 0 0; }
.hs-det .btns { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.hs-det .btns.top { margin: 0 0 10px; }   /* above the numbers: in view beside the landscape */
.hs-warn { color: var(--serious, #ec835a); font-size: 12.5px; margin: 6px 0 0; }
.hs-map { margin-top: var(--gap); }   /* below the landscape and the candidates by design (data-below-ok): its viewer fits the window when scrolled to */
.hs-map .v3host { min-height: 360px; }
.hs-map .v3 canvas { min-height: clamp(360px, calc(var(--hero-h, 700px) - 120px), 760px); }
`;
const SERIES = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767'];
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const f3 = v => typeof v === 'number' ? v.toFixed(3) : '–';
const f2 = v => typeof v === 'number' ? v.toFixed(2) : '–';
const f1 = v => typeof v === 'number' ? v.toFixed(1) : '–';
// a screw's layer-line indexing: the observed lines it explains as Bessel order n and line number m
// (Z = n twist / (360 rise) + m / rise)
const llText = r => (r.ll_index || []).slice(0, 6).map(l => `(${l.n}, ${l.m})`).join(' ');

// the second stage (helmodel.py): every screw scored by real-space models against random screws, the map's
// layer-line candidates among them; a second opinion beside the families, the user chooses
function modelPanel(d) {
  const m = d.model;
  if (!m || !(m.ranked || []).length) return '';
  const nl = m.null || {};
  const ntOf = (o, k) => o && o[k] ? `${f3(o[k].mean)} ± ${f3(o[k].sd)} (95th percentile ${f3(o[k].p95)}, ${o[k].n} screws)` : '–';
  const nt = k => ntOf(nl, k);
  const groups = Object.keys(m.null_by_group || {});
  return `<div class="panel"><h3>Model scores <span class="muted">second stage: each screw against random screws, the screws that symmetrise the halves as well as the best first, by the mock model; the families above are not reordered</span></h3>
    <div class="hs-tw"><table class="hs-t"><thead><tr><th>#</th><th>rise Å</th><th>twist °</th><th title="point group about the axis this screw was scored with (beside a detected Cn, the C1 search's screws too)">pg</th><th title="where the screw came from">from</th><th title="the search's family (× multiple); C1 n: family n of the C1 search beside a detected Cn">family</th><th title="cross-validated symmetrisation (cc, z)">cv</th><th title="mock lattice model (cc, z)">mock</th><th title="the mock model's continuous line through the lattice points alone">line</th><th title="share of the observed layer lines' weight it explains; (n, m) of the first lines">layer lines</th></tr></thead>
    <tbody>${m.ranked.slice(0, 12).map(x => `<tr><td>${x.model_rank}</td><td>${f3(x.rise_a)}</td><td>${f3(x.twist_deg)}</td><td>${esc(x.sym || '')}</td><td>${esc(x.source || '')}</td><td>${x.family ? x.family + (x.multiple > 1 ? ' × ' + x.multiple : '') : x.c1_family ? 'C1 ' + x.c1_family + (x.multiple > 1 ? ' × ' + x.multiple : '') : '–'}</td>
      <td>${f3(x.cv_cc)} (${f1(x.cv_z)})</td><td>${f3(x.mock_cc)} (${f1(x.mock_z)})</td><td>${f3(x.mock_line)}</td><td title="${esc(llText(x))}">${typeof x.ll_explained === 'number' ? Math.round(100 * x.ll_explained) + ' %' : '–'}</td></tr>`).join('')}</tbody></table></div>
    <p class="note">${groups.length > 1 ? 'Random screws (each refined locally), per point group: ' + groups.map(g => `${esc(g)} cv ${ntOf(m.null_by_group[g], 'cv')}; mock ${ntOf(m.null_by_group[g], 'mock')}`).join(' · ') + '.' : `Random screws (each refined locally): cv ${nt('cv')}; mock ${nt('mock')}.`} z ranks a screw against them; it is not a p-value.${typeof m.identity === 'number' ? ` Half maps without symmetry: cc ${f3(m.identity)}.` : ''}${m.control ? ` The best screw's rise without twist: mock ${f3(m.control.mock_cc)}${typeof m.control.cv_cc === 'number' ? `, cv ${f3(m.control.cv_cc)}` : ''}.` : ''} ${(m.notes || []).map(esc).join(' ')}</p></div>`;
}

// the coarse operator's fine candidates scored on this map, the power-spectrum index's candidates scored on it, and
// the refinement the search queued (then_refine)
function extraPanel(d, S) {
  const tab = (list, cols) => `<div class="hs-tw"><table class="hs-t"><thead><tr>${cols.map(c => `<th>${c[0]}</th>`).join('')}</tr></thead><tbody>${list.slice(0, 12).map(x => `<tr>${cols.map(c => `<td>${c[1](x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  let h = '';
  if (d.coarse && d.coarse.length) h += `<div class="panel"><h3>Fine candidates of the coarse operator <span class="muted">${f3((S.coarse || {}).rise_a)} Å / ${f3((S.coarse || {}).twist_deg)}°: rise / k, (twist + 360 m) / k, scored on this map</span></h3>`
    + tab(d.coarse, [['k', x => x.k], ['m', x => x.m], ['rise Å', x => f3(x.rise_a)], ['twist °', x => f3(x.twist_deg)], ['score', x => f3(x.score)], ['covers', x => Math.round(100 * x.coverage) + ' %'], ['peaks', x => Math.round(100 * x.peaks) + ' %']]) + '</div>';
  if (d.index && d.index.length) h += `<div class="panel"><h3>Candidates of the 2D index <span class="muted">${esc((d.index_info || {}).job || '')}: each scored on this map (both hands)</span></h3>`
    + tab(d.index, [['index #', x => x.rank], ['rise Å', x => f3(x.rise_a)], ['twist °', x => f3(x.twist_deg)], ['score', x => f3(x.score)], ['covers', x => Math.round(100 * x.coverage) + ' %'], ['peaks', x => Math.round(100 * x.peaks) + ' %']]) + '</div>';
  const t = S.then;
  if (t) h += `<div class="panel"><h3>Queued after the search</h3><p class="note">${t.kind === 'coarse_first'
    ? `Coarse first (${esc(t.why)}): job ${String(t.refine).padStart(3, '0')} refines ${t.k ? t.k + ' subunits as one' : 'a lattice point of the map'} (${f3(t.rise_a)} Å / ${f3(t.twist_deg)}°), then job ${String(t.search).padStart(3, '0')} searches its map among the ${t.k ? t.k + ' fine candidates' : 'fine candidates for every k'} and queues the fine refinement.`
    : t.kind === 'lattice' ? `Job ${String(t.refine).padStart(3, '0')}: the helical refinement of the index's segments from a lattice start with ${f3(t.rise_a)} Å / ${f3(t.twist_deg)}° ${esc(t.sym)} (${esc(t.why)}).`
    : `Job ${String(t.refine).padStart(3, '0')}: the helical refinement with ${f3(t.rise_a)} Å / ${f3(t.twist_deg)}° ${esc(t.sym)} (${esc(t.why)}).`}</p></div>`;
  return h;
}

async function mount(st, o) {
  if (!document.getElementById('hs-style')) {
    const s = document.createElement('style'); s.id = 'hs-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  // shown in the hero: the landscape is not repeated under Results (set before the first await: the results are
  // drawn while this page loads its data)
  // (file names without the job's jNNN_ prefix compared whole: a Helical symmetry job also holds helscan_*.png / json)
  const bn = p => p.split('/').pop().replace(/^j\d+_/, '');
  j._heroFigs = (j.files || []).filter(f => /^landscape(\.light)?\.png$/.test(bn(f.path))).map(f => f.path);
  st.className = 'stage';
  const fdata = (j.files || []).find(f => bn(f.path) === 'candidates.json');
  if (!fdata) { st.innerHTML = '<div class="launch">no candidate table in this job</div>'; return; }
  st.innerHTML = window.skeleton ? skeleton('Loading the candidates') : '<div class="launch">loading the candidates…</div>';
  let d;
  try { d = await (await fetch(o.file(fdata.path))).json(); } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  const rows = d.rows || [];
  const mapFile = name => (j.files || []).find(f => f.path.split('/').pop().replace(/^j\d+_/, '') === name);
  const maps = (j.files || []).filter(f => /\.mrc$/.test(f.path) && !/half[12]/.test(f.path) && bn(f.path) !== 'layer_lines_map.mrc');
  const rank = p => { const b = p.split('/').pop().replace(/^j\d+_/, ''); return b === 'map.mrc' ? 0 : /^family/.test(b) ? 1 : 2; };
  maps.sort((a, b) => rank(a.path) - rank(b.path) || a.path.localeCompare(b.path));
  const warns = S.warnings || [];
  const held = S.chosen || (typeof S.rise_a === 'number' ? {rise_a: S.rise_a, twist_deg: S.twist_deg, sym: S.helical_sym || 'C1', source: 'best family'} : null);
  const same = (a, b) => a && b && String(a.sym || 'C1').toUpperCase() === String(b.sym || 'C1').toUpperCase() && Math.abs(a.rise_a - b.rise_a) <= 5e-4 * b.rise_a + 1e-6 && Math.abs(Math.abs(a.twist_deg) - Math.abs(b.twist_deg)) <= 5e-3;
  st.innerHTML = `<div class="hs-hero">
      <div class="panel hs-land"><h3>Score landscape <span class="muted">correlation of the map with its copy moved one screw step (rise, twist); circles: families</span></h3><div class="plot" id="hsland"></div></div>
      <aside class="hside" aria-label="candidates">
        <div class="panel"><h3>Candidates <span class="muted">families: a generator and its multiples · click one</span></h3>
          ${held ? `<p class="note" id="hsheld">Held for refinement (the Helical symmetry from input): <b>${held.rise_a.toFixed(4)} Å, ${held.twist_deg.toFixed(3)}°, ${esc(held.sym)}</b> · ${S.chosen ? `chosen${S.chosen.source ? ' (' + esc(S.chosen.source) + ')' : ''}` : 'the best family (nothing chosen)'}</p>` : ''}
          <div class="hs-tw"><table class="hs-t"><thead><tr><th>family</th><th title="rise per subunit">rise Å</th><th title="twist per subunit; positive: right-handed">twist °</th><th title="symmetry about the axis">sym</th><th title="mean correlation at every screw step">score</th><th title="share of the map's strongest correlation peaks that are among its steps">covers</th><th title="symmetrised map vs the input, central part">cc</th><th title="second stage: the screws that symmetrise the half maps within one null sd of the best, by the mock model's z; then the rest">model #</th><th title="cross-validated symmetrisation: half map 1 symmetrised against half map 2 and back, as z against random screws">cv z</th><th title="mock model: blobs shaped like the map's subunit at every lattice point (phase fitted), its correlation with the map (with half maps: fitted on one, scored on the other), as z against random screws">mock z</th></tr></thead>
          <tbody>${rows.map((r, i) => `<tr class="c ${r.role === 'generator' ? '' : 'mem'}" data-i="${i}"><td>${r.role === 'generator' ? `<span class="fam" style="background:${SERIES[(r.family - 1) % SERIES.length]}">${r.family}</span>generator` : esc(r.role)}</td>
            <td>${f3(r.rise_a)}</td><td>${f3(r.twist_deg)}</td><td>${esc(r.sym)}</td><td>${f3(r.score)}</td><td>${typeof r.coverage === 'number' ? Math.round(100 * r.coverage) + ' %' : '–'}</td><td>${f3(r.symmetry_cc)}</td><td>${r.model_rank ?? '–'}</td><td>${f1(r.cv_z)}</td><td>${f1(r.mock_z)}</td></tr>`).join('')}</tbody></table></div>
          ${warns.map(w => `<p class="hs-warn">⚠ ${esc(w)}</p>`).join('')}
        </div>
        <div class="panel hs-det" id="hsdet"></div>
        ${modelPanel(d)}
        ${extraPanel(d, S)}
      </aside>
    </div>
    <div class="panel hs-map" data-below-ok><h3>Map <span class="muted" id="hsmapname">the input with its axis on z (aligned.mrc) and the symmetrised maps</span></h3><div id="hsv3" class="v3host"></div></div>`;
  let sel = 0, plot = null;
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const P = window.CelerisPlots ? await window.CelerisPlots.plotly().catch(() => null) : null;
  const L = d.landscape || {};
  const T = o.theme;
  const drawLand = () => {
    const host = st.querySelector('#hsland');
    if (!P || !host || !L.values) { if (host) host.innerHTML = `<img src="${o.file((j.files.find(f => bn(f.path) === 'landscape.png') || {}).path || '')}" alt="score landscape" style="width:100%">`; return; }
    const r = rows[sel] || {};
    const traces = [{type: 'heatmap', x: L.twist_axis, y: L.rise_axis, z: L.values, colorscale: [[0, T.surface], [0.25, '#104281'], [0.5, '#256abf'], [0.75, '#3987e5'], [1, '#cde2fb']],
      zmin: 0, colorbar: {thickness: 10, len: 0.6, tickfont: {size: 10, color: T.ink2}, outlinewidth: 0}, hovertemplate: 'twist %{x:.2f}°<br>rise %{y:.3f} Å<br>one-step score %{z:.3f}<extra></extra>'}];
    const fams = [...new Set(rows.map(x => x.family))];
    // each generator's number beside its circle; one that would stand on an earlier family's label (two generators a
    // few px apart at this plot's size: "4" was drawn over "5" in a 1280 px window) joins that label as "4/5"
    const ext = (axis, vals) => { const v = [...(axis || []), ...vals].filter(Number.isFinite); return v.length ? [Math.min(...v), Math.max(...v)] : [0, 1]; };
    const [x0, x1] = ext(L.twist_axis, rows.map(x => x.twist_deg)), [y0, y1] = ext(L.rise_axis, rows.map(x => x.rise_a));
    const pw = Math.max(100, (host.clientWidth || 600) - 56 - 10 - 40), ph = Math.max(80, (host.clientHeight || 420) - 54);
    const label = {}, kept = [];
    fams.forEach(fm => {
      const g = rows.find(x => x.family === fm && x.role === 'generator');
      if (!g) return;
      const p = [(g.twist_deg - x0) / ((x1 - x0) || 1) * pw, (y1 - g.rise_a) / ((y1 - y0) || 1) * ph];
      const near = kept.find(k => Math.abs(k.p[0] - p[0]) < 16 && Math.abs(k.p[1] - p[1]) < 16);
      if (near) { label[near.fm] += '/' + fm; label[fm] = ''; } else { label[fm] = String(fm); kept.push({fm, p}); }
    });
    fams.forEach(fm => {
      const rr = rows.map((x, i) => [x, i]).filter(([x]) => x.family === fm);
      traces.push({type: 'scatter', mode: 'markers+text', x: rr.map(([x]) => x.twist_deg), y: rr.map(([x]) => x.rise_a),
        text: rr.map(([x]) => x.role === 'generator' ? label[fm] ?? String(fm) : ''), textposition: 'top right', textfont: {color: SERIES[(fm - 1) % SERIES.length], size: 12},
        marker: {symbol: 'circle-open', size: rr.map(([x]) => x.role === 'generator' ? 14 : 8), line: {width: 2}, color: SERIES[(fm - 1) % SERIES.length]},
        customdata: rr.map(([, i]) => i), name: `family ${fm}`, hovertemplate: `family ${fm}<br>%{y:.4f} Å, %{x:.4f}°<extra></extra>`});
    });
    if (r.rise_a !== undefined) traces.push({type: 'scatter', mode: 'markers', x: [r.twist_deg], y: [r.rise_a], hoverinfo: 'skip', showlegend: false,
      marker: {symbol: 'circle-open', size: 24, line: {width: 2.5}, color: css('--you') || '#F2B33D'}});
    const lay = o.plotLayout(T, '', {height: host.clientHeight || 420, margin: {l: 56, r: 10, t: 10, b: 44}, showlegend: false,
      xaxis: {title: {text: 'twist (°)'}}, yaxis: {title: {text: 'rise (Å)'}}});
    P.react(host, traces, lay, {displaylogo: false, responsive: true});
    if (!plot) { host.on('plotly_click', ev => { const p = ev.points && ev.points[0]; if (p && p.customdata !== undefined) choose(+p.customdata); }); plot = host; }
  };
  const showMap = r => {
    const name = r && r.map ? (d.maps || {})[String(r.map)] : null;
    const f = name && mapFile(name);
    const selm = st.querySelector('#v3m');
    if (f && selm && selm.value !== f.path) { selm.value = f.path; selm.dispatchEvent(new Event('change')); }
    const cap = st.querySelector('#hsmapname');
    if (cap) cap.textContent = f ? `family ${r.family}'s generator: ${f3(r.rise_a)} Å, ${f3(r.twist_deg)}°, ${r.sym}${typeof r.symmetry_cc === 'number' ? ` · cc with the input ${f3(r.symmetry_cc)}` : ''}` : 'no symmetrised map for this candidate (only the best families get one: Symmetrised maps in the settings)';
  };
  const refine = async (r, flip) => {
    const tw = flip ? -r.twist_deg : r.twist_deg;
    // the inputs of the page's own suggestion (jobinputs.suggest_next: the map's refinement and its poses, else this
    // symmetrised map as the reference), the settings of the candidate chosen
    let ins = {reference: jidOf(j)};
    try { const sug = (await o.suggest(j)).find(x => x.type === 'Refine3D'); if (sug) ins = sug.inputs || ins; } catch (e) {}
    // the helix input carries the symmetry the job holds: only for that candidate (another one is typed in)
    if (!same(r, held)) { ins = {...ins}; delete ins.helix; }
    o.jobForm('Refine3D', {...ins, helical_rise_a: r.rise_a, helical_twist_deg: +tw.toFixed(4), helical_sym: r.sym,
      helical_search: true, __from: jidOf(j)});
  };
  const choose = i => {
    sel = i;
    st.querySelectorAll('.hs-t tr.c').forEach(tr => tr.classList.toggle('on', +tr.dataset.i === i));
    const r = rows[i];
    if (!r) return;
    const rel = r.role === 'generator' ? `family ${r.family}'s generator` : `family ${r.family}: ${r.role}`;
    st.querySelector('#hsdet').innerHTML = `<h3>${esc(rel)}</h3>
      <div class="btns top"><button class="go" id="hsuse" title="a helical 3D refinement with this rise, twist and symmetry">Use in refinement</button>
        <button id="hsuse2" title="the same with the twist's sign changed: the other hand">Other hand (${(-r.twist_deg).toFixed(3)}°)</button>
        ${o.api && window.CelerisHelSpectra && !(S.chosen && same(r, S.chosen)) ? `<button id="hschoose" title="make this candidate the symmetry the job holds (asked first): a refinement made later takes it through its Helical symmetry from input">Choose…</button>` : ''}</div><table>
      <tr><td>rise</td><td>${r.rise_a.toFixed(4)} Å</td></tr>
      <tr><td>twist</td><td>${r.twist_deg.toFixed(4)}° (${esc(r.handedness)}-handed)</td></tr>
      <tr><td>symmetry about the axis</td><td>${esc(r.sym)}</td></tr>
      <tr><td>subunits per turn · pitch</td><td>${f2(r.subunits_per_turn)} · ${f2(r.pitch_a)} Å</td></tr>
      <tr title="mean correlation of the map with its copy moved k screw steps, k = 1..${r.k_max}"><td>score (${r.k_max} steps)</td><td>${f3(r.score)}</td></tr>
      <tr title="share of the map's strongest correlation peaks that are among this screw's steps"><td>strong peaks covered</td><td>${Math.round(100 * r.coverage)} %</td></tr>
      <tr title="share of its steps that are peaks along its own path (subunits, not a continuous groove)"><td>steps that are peaks</td><td>${Math.round(100 * (r.peaks ?? 1))} %</td></tr>
      ${typeof r.symmetry_cc === 'number' ? `<tr><td>symmetrised map vs input</td><td>${f3(r.symmetry_cc)}</td></tr>` : ''}
      ${typeof r.model_rank === 'number' ? `<tr title="second stage: rank among every screw it scored (the screws that symmetrise the half maps as well as the best first, by the mock model's z); z = the mock model's z against random screws"><td>model scores: rank · z</td><td>${r.model_rank} · ${f1(r.model_z)}</td></tr>` : ''}
      ${typeof r.cv_cc === 'number' ? `<tr title="half map 1 symmetrised with this screw against half map 2, and back (cylindrical average removed)"><td>cross-validated symmetrisation</td><td>${f3(r.cv_cc)} (z ${f1(r.cv_z)})</td></tr>` : ''}
      ${typeof r.mock_cc === 'number' ? `<tr title="a lattice of blobs shaped like the map's subunit at this screw's points, phase fitted, against the map"><td>mock lattice model</td><td>${f3(r.mock_cc)} (z ${f1(r.mock_z)})</td></tr>` : ''}
      ${(r.ll_index || []).length ? `<tr title="the observed layer lines this screw explains, as (Bessel order n, line number m)"><td>layer lines (n, m)</td><td>${esc(llText(r))}</td></tr>` : ''}
      ${typeof r.layer_line_pct === 'number' ? `<tr title="layer lines of the map's side view: the share of all (rise, |twist|) on a grid that explain them better"><td>layer lines: better on the grid</td><td>${r.layer_line_pct} %</td></tr>` : ''}
      </table>${r.note ? `<p class="note">${esc(r.note)}</p>` : ''}
      <p class="note">The hand of a map from ab initio is arbitrary: if the filament is known to have the other hand, refine with the twist's sign changed (the start map is then mirrored).</p>
`;
    st.querySelector('#hsuse').onclick = () => refine(r, false);
    st.querySelector('#hsuse2').onclick = () => refine(r, true);
    const ch = st.querySelector('#hschoose');
    if (ch) ch.onclick = async () => {
      let res;
      try { res = await CelerisHelSpectra.choose(o.api, j.name, {rise_a: r.rise_a, twist_deg: r.twist_deg, sym: r.sym, source: r.role === 'generator' ? `family ${r.family}` : `family ${r.family}: ${r.role}`}); }
      catch (e) { if (window.tell) window.tell(e.message); return; }
      if (!res) return;
      if (res.copied && o.open) o.open(res.job); else if (o.reload) o.reload();
    };
    drawLand();
    showMap(r);
  };
  st.querySelectorAll('.hs-t tr.c').forEach(tr => tr.onclick = () => choose(+tr.dataset.i));
  if (maps.length) await o.openViewer(st.querySelector('#hsv3'), j, maps);
  choose(0);
  new ResizeObserver(() => { if (plot && P && plot.isConnected && plot.offsetParent) try { P.Plots.resize(plot); } catch (e) {} })
    .observe(st.querySelector('#hsland'));
}
window.CelerisHelSearch = {mount};
})();
