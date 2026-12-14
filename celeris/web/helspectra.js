// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Helical power spectra (helspectra.py) on a filament Class2D or Extract page: for a chosen class (or all segments)
// the average, the sum of the segments' power spectra and the power spectrum of the sum, side by side, the same size
// and orientation (filament axis vertical, meridian vertical, layer lines horizontal), log scale with levels, the
// background over the ring median on or off; under the cursor the layer-line height Z (1/Å), R and 1/d, the same Z
// marked on both spectra; layer lines predicted from a rise / twist (a helical refinement's or a symmetry search's of
// the project) drawn over both. A job without stored spectra (older Class2D, every Extract) computes them from its
// segments on request (a process of the dashboard's: helspectra.start), finer than the Class2D's box if asked.
//   CelerisHelSpectra.wants(job), CelerisHelSpectra.mount(host, {job, api}) -> Promise<bool> (false: not filaments)
// The viewer itself is the page of a HelicalIndex job ("Helical symmetry from layer lines", helindexjob.py: its spectra
// of the segments and / or of a map's side views, its index, the symmetry chosen there); a filament Class2D / Extract
// page shows one line instead, opening that job or the form for a new one:
//   CelerisHelSpectra.mountIndex(stage, {job, api, jobForm, openViewer, suggest, open, reload})
//   CelerisHelSpectra.choose(api, jobName, {rise_a, twist_deg, sym, source}) -> Promise<result | null> (asks first)
(function () {
'use strict';
// a job's number: the job list's rows carry id, the job page's payload only its name ("084_...")
const jidOf = j => typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
const STYLE = `
.hsx { grid-column: 1 / -1; display: grid; gap: 10px; }
.hsx > h3 { margin: 0; }
.hsx .hsxt { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; font-size: 12.5px; }
.hsx .hsxt .lp { width: clamp(120px, 14cqi, 170px); }
.hsx .hsxt select { max-width: 16rem; }
.hsx .hsxs { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 4px; scrollbar-width: thin; }
.hsx .hsxs button { flex: 0 0 auto; display: grid; justify-items: center; gap: 2px; padding: 3px; border-radius: 8px; border: 1px solid var(--line); background: #000; color: var(--ink2); font-size: 11px; }
.hsx .hsxs button img { width: clamp(44px, 4.2cqi, 64px); height: auto; display: block; border-radius: 5px; }
.hsx .hsxs button span { background: var(--surface); width: 100%; text-align: center; border-radius: 0 0 5px 5px; padding: 1px 0; }
.hsx .hsxs button.on { border-color: var(--data); color: var(--ink); box-shadow: 0 0 0 1px var(--data); }
.hsx .hsxg { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--gap); justify-content: center;
  max-width: calc(3 * max(240px, var(--hero-h, 700px) - 150px) + 2 * var(--gap)); margin: 0 auto; width: 100%; }
@container jp (max-width: 44rem) { .hsx .hsxg { grid-template-columns: minmax(0, 1fr); max-width: 30rem; } }
.hsx figure { margin: 0; min-width: 0; }
.hsx .hsxc { position: relative; width: 100%; aspect-ratio: 1; background: #000; border-radius: 8px; overflow: hidden; cursor: crosshair; }
.hsx .hsxc canvas, .hsx .hsxc svg { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.hsx .hsxc svg { pointer-events: none; }
.hsx figcaption { font-size: 12.5px; color: var(--ink2); margin-top: 5px; line-height: 1.35; }
.hsx figcaption b { color: var(--ink); font-weight: 600; }
.hsx .hsxr { font-size: 12.5px; color: var(--ink2); min-height: 2.6em; font-variant-numeric: tabular-nums; line-height: 1.4; }
.hsx .hsxr b { color: var(--ink); }
.hsx .hsxp { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; font-size: 12.5px; color: var(--ink2); }
.hsx .hsxp input[type=number] { width: 6.5em; }
.hsx .hsxn { font-size: 12.5px; color: var(--ink2); line-height: 1.45; }
.hsx .hsxn.cmp, .hsx .hsxf { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; }
.hsx .hsxf label, .hsx .hsxn.cmp label { display: inline-flex; gap: 6px; align-items: center; }
.hsx .hsxbar { height: 4px; background: var(--well); border-radius: 2px; overflow: hidden; max-width: 30rem; }
.hsx .hsxbar > div { height: 100%; background: var(--data); width: 0; }
.hsx .hsxch { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; font-size: 12.5px; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--line); background: var(--well); }
.hsx .hsxch.on { border-color: var(--data); }
.hsx .hixw { overflow-x: auto; }
.hsx .hixt { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; color: var(--ink); }
.hsx .hixt th { text-align: right; font-weight: 600; font-size: 11.5px; color: var(--ink3); padding: 4px 9px; border-bottom: 1px solid var(--axis); white-space: nowrap; }
.hsx .hixt td { text-align: right; padding: 4px 9px; border-bottom: 1px solid var(--line); white-space: nowrap; vertical-align: middle; }
.hsx .hixt .l { text-align: left; } .hsx .hixt .c { text-align: center; }
.hsx .hixt .hixa { display: flex; gap: 4px; flex-wrap: nowrap; }
.hsx .hixt tbody tr:hover > td { background: var(--raise); }
.hsx .hixt tbody tr.on > td { background: var(--data-dim); }
.hsx .hixt tr.sub > td { background: var(--well); white-space: normal; text-align: left; color: var(--ink2); line-height: 2; }
.hsx .hixsym { display: inline-block; min-width: 2.3em; text-align: center; border: 1px solid currentColor; border-radius: 4px; padding: 0 4px; font-weight: 700; font-size: 11.5px; }
.hsx .hixbar { display: inline-block; width: 56px; height: 6px; background: var(--well); border-radius: 3px; vertical-align: middle; margin-right: 6px; overflow: hidden; }
.hsx .hixbar i { display: block; height: 100%; background: var(--data); }
.hsx .hixnote { color: var(--ink3); font-size: 11.5px; white-space: nowrap; }
.hsx .hixf { display: flex; flex-wrap: wrap; gap: 4px 6px; align-items: center; margin: 8px 0 4px; }
.hsx .hixf button.on { border-color: var(--data); color: var(--data); }
.hsx .hixgh { margin: 12px 0 4px; color: var(--ink); font-weight: 600; }
.hsxe { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; font-size: 12.5px; padding: 10px 14px; }
.hsxe a { cursor: pointer; }
.hixmap { margin-top: var(--gap); }
.hixmap > h3 { margin: 0 0 6px; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const TYPES = ['Class2D', 'Extract'];
const store = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) {} return null; };
const LUTS = {
  gray: v => [v, v, v],
  inverted: v => [255 - v, 255 - v, 255 - v],
  inferno: v => { const s = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
    const x = v / 255 * (s.length - 1), i = Math.min(Math.floor(x), s.length - 2), f = x - i; return [0, 1, 2].map(c => s[i][c] + (s[i + 1][c] - s[i][c]) * f); },
};
// first maximum of J_n (first zero of J_n'): n + 0.8086 n^(1/3) + 0.0725 n^(-1/3) (n >= 1), 0 for n = 0
const besselMax = n => { n = Math.abs(n); return n ? n + 0.8086165 * Math.cbrt(n) + 0.07249 / Math.cbrt(n) : 0; };

function wants(j) { return !!j && TYPES.includes(j.type) && j.status === 'finished'; }
const styled = () => { if (!document.getElementById('hsx-style')) { const s = document.createElement('style'); s.id = 'hsx-style'; s.textContent = STYLE; document.head.appendChild(s); } };
const f4 = x => (+x).toFixed(4), f3 = x => (+x).toFixed(3);
const symText = c => `rise ${f4(c.rise_a)} Å · twist ${f3(c.twist_deg)}° · ${esc(c.sym || 'C1')}`;
const say = m => window.tell ? window.tell(m) : Promise.resolve(alert(m));

// the user's choice of a symmetry on a HelicalSymmetry / HelicalIndex / HelicalScan / HelicalSearch job (helindex_api
// /choose): asked first; when jobs
// already use the job's earlier choice, asked again whether a copy of the job should carry the new one
async function choose(api, job, c) {
  const sym = String(c.sym || 'C1').toUpperCase();
  const ok = await window.ask(`Use rise ${f4(c.rise_a)} Å, twist ${f3(c.twist_deg)}°, ${sym} for helical refinement? This job will then offer them as an input (Helical symmetry from, on the 3D refinement form). The sign of the twist (the hand) stays yours to set there.`, {ok: 'Choose'});
  if (!ok) return null;
  const body = {job, rise_a: +c.rise_a, twist_deg: +c.twist_deg, sym, source: c.source || 'typed'};
  let r = await api('/api/project/helindex/choose', body);
  if (r.needs_choice) {
    const n = (r.users || []).length, used = (r.users || []).map(u => `${u.type} ${String(u.id).padStart(3, '0')}`).join(', ');
    const cp = await window.ask(`${used} ${n > 1 ? 'were' : 'was'} made with this job's choice (${r.chosen ? symText(r.chosen) : ''}), which stays as it is for ${n > 1 ? 'them' : 'it'}. Make a copy of this job (its spectra and candidates, a new number) that carries the new choice?`, {ok: 'Make a copy'});
    if (!cp) return null;
    r = await api('/api/project/helindex/choose', {...body, copy: true});
  }
  return r;
}

// a filament Class2D / Extract page: one line - the Helical symmetry (and older HelicalIndex) jobs on it, or the form
// for one
async function mount(host, o) {
  const j = o.job, api = o.api;
  styled();
  const e = await api('/api/project/helindex/entry?job=' + encodeURIComponent(j.name));
  if (!e.helical) return false;
  const card = document.createElement('section');
  card.className = 'panel hsxe'; card.setAttribute('aria-label', 'layer lines and helical symmetry');
  const done = (e.jobs || []).filter(x => x.status !== 'failed');
  const item = x => `<a data-open="${esc(x.job)}" title="open the job">${esc(x.job)}</a> <span class="muted">${x.status !== 'finished' ? esc(x.status) : x.chosen ? 'chosen: ' + symText(x.chosen) : x.best ? 'not chosen yet · best ' + symText({...x.best, twist_deg: Math.abs(x.best.twist_deg)}) : 'no candidate'}</span>`;
  card.innerHTML = `<b>Layer lines and helical symmetry</b>
    ${done.length ? done.slice(0, 3).map(item).join(' · ') : `<span class="muted">the sum of the segments' power spectra, its layer lines indexed for candidate rise, twist and point group, on a job of its own (no map needed)</span>`}
    <button class="${done.length ? '' : 'go '}lv-small" id="hsxnew" title="a Helical symmetry job on these segments: their layer lines indexed (and a 2D classification's class averages scanned)">${done.length ? 'Index again…' : 'Index…'}</button>`;
  host.appendChild(card);
  card.querySelectorAll('[data-open]').forEach(a => a.onclick = () => o.open && o.open(a.dataset.open));
  card.querySelector('#hsxnew').onclick = () => o.jobForm && o.jobForm('HelicalSymmetry', {segments: jidOf(j)});
  return true;
}

// a HelicalIndex job's page: the layer-line viewer (its own spectra), the index with Choose…, the map with its axis
async function mountIndex(stage, o) {
  const j = o.job, api = o.api;
  styled();
  stage.className = 'stage';
  stage.innerHTML = '<div class="launch">loading the layer lines…</div>';
  let hx;
  try { hx = await api('/api/project/helindex/state?job=' + encodeURIComponent(j.name)); }
  catch (e) { stage.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return false; }
  stage.innerHTML = '';
  const ok = await viewer(stage, {...o, hx});
  const aligned = (j.files || []).find(f => /aligned\.mrc$/.test(f.path));
  if (aligned && o.openViewer) {
    const sec = document.createElement('section');
    const ax = hx.map && hx.map.axis;
    sec.className = 'panel hixmap';
    sec.innerHTML = `<h3>The map <span class="muted">with its helical axis on z${ax && ax.tilt_deg != null ? ` (its density's long axis was ${ax.tilt_deg}° from z)` : ''}: the side views were projected about this axis</span></h3><div class="hixv3"></div>`;
    stage.appendChild(sec);
    try { await o.openViewer(sec.querySelector('.hixv3'), j, [{path: aligned.path}]); } catch (e) {}
  }
  return ok;
}

// (o.chosen false: the chosen line is left out - a Helical symmetry page shows it above its tabs)
async function viewer(host, o) {
  const j = o.job, api = o.api, own = ['HelicalIndex', 'HelicalSymmetry'].includes(j.type), hx = o.hx || null;
  styled();
  let st = await api('/api/project/helspectra/state?job=' + encodeURIComponent(j.name));
  if (!st.helical) { if (own) host.innerHTML = `<div class="launch">No spectra in this job${(st.missing || []).length ? `: ${st.missing.map(esc).join(' and ')} ${st.missing.length > 1 ? 'are' : 'is'} not in its data folder (deleted, or a copy of the project without it). Running the job again makes ${st.missing.length > 1 ? 'them' : 'it'} again.` : '.'}</div>`; return false; }
  const card = document.createElement('section');
  card.className = 'panel hsx'; card.setAttribute('aria-label', 'helical power spectra');
  host.appendChild(card);
  const ext = j.type === 'Extract';
  let tag = null, group = 0, bg = store('celeris-hsx-bg') !== '0', lut = store('celeris-hsx-lut') || 'gray';
  if (!LUTS[lut]) lut = 'gray';
  let lo = +(store('celeris-hsx-lo') ?? 0), hi = +(store('celeris-hsx-hi') ?? 100);
  let zoom = +(store('celeris-hsx-zoom') || 1); if (![1, 2, 4].includes(zoom)) zoom = 1;
  let v = null, imgs = {}, poll = null, pred = null, guide = null;
  const alive = () => document.contains(card);

  const isMap = () => own && ((st.variants.find(x => x.tag === tag) || {}).kind === 'map');
  const groups = () => (st.variant_groups && st.variant_groups[tag]) || st.groups;
  function header() {
    return `<h3>Layer lines <span class="muted">sum of power spectra · power spectrum of the sum${ext ? ' · all segments at their psi priors' : ''}${isMap() ? " · of the map's side views about its axis" : ''}</span></h3>${own && o.chosen !== false ? chosenHtml() : ''}`;
  }
  // the symmetry chosen on this job (its summary's chosen), its history, the jobs made with it
  function chosenHtml() {
    const c = hx && hx.chosen, users = (hx && hx.users) || [], hist = ((hx && hx.history) || []).slice(0, -1).reverse();
    return `<div class="hsxch ${c ? 'on' : ''}" id="hsxch">${c ? `<b>Chosen:</b> ${symText(c)} <span class="muted">(${esc(c.source || 'typed')})</span>
        <button class="go lv-small" id="hsxuse" title="a helical 3D refinement with this job as its Helical symmetry from input: the rise, twist and point group filled in">Use in refinement…</button>
        ${users.length ? `<span class="muted">used by ${users.map(u => esc(u.name)).join(', ')}</span>` : ''}
        ${hist.length ? `<span class="muted">earlier: ${hist.map(h => symText(h)).join('; ')}</span>` : ''}`
      : `<b>Nothing chosen yet.</b> <span class="muted">The job proposes the candidates below; choose one (Choose… in its row, or the values typed under Predicted layer lines), and a helical refinement can take this job as its input. A power spectrum shows |twist|, not the hand.</span>`}
      ${hx && hx.copied_from ? `<span class="muted">a copy of job ${String(hx.copied_from).padStart(3, '0')}</span>` : ''}</div>`;
  }
  function wireChosen() {
    const b = card.querySelector('#hsxuse'); if (!b) return;
    b.onclick = async () => {
      let ins = {helix: jidOf(j)};
      try { const sug = ((o.suggest ? await o.suggest(j) : []) || []).find(x => x.type === 'Refine3D' && (x.inputs || {}).helix); if (sug) ins = {...sug.inputs, ...(sug.settings || {})}; } catch (e) {}
      o.jobForm && o.jobForm('Refine3D', {...ins, __from: jidOf(j)});
    };
  }
  async function chooseRow(c) {
    let r;
    try { r = await choose(api, j.name, c); } catch (e) { await say(e.message); return; }
    if (!r) return;
    if (r.copied && o.open) { o.open(r.job); return; }
    if (o.reload) o.reload(); else { hx.chosen = r.chosen; build(); }
  }
  // nothing stored yet: what computing it does, and the button
  function drawEmpty(msg) {
    const p = st.progress || {};
    const run = p.state === 'running';
    card.innerHTML = `${header()}
      <div class="hsxn">${msg || (ext ? 'The power spectra of every segment, each turned by its psi prior so the filament axis is vertical, summed; beside them the power spectrum of the segments\' plain average.'
        : 'For each class: the power spectra of its segments, each turned into the class\'s frame with the axis vertical, summed; beside them the power spectrum of the class average.')}
        ${run ? '' : ' Reads the job\'s segments once; then it is kept.'}</div>
      ${p.state === 'failed' ? `<div class="warn err">${esc(p.error || 'failed')}</div>` : ''}
      ${run ? `<div class="hsxn" id="hsxpg">Reading the segments…</div><div class="hsxbar"><div id="hsxpb"></div></div>` : `<div class="hsxf">${fineForm(true)}</div>`}`;
    wireFine();
    if (run) watch();
  }
  function fineForm(first) {
    const nq = st.stack_nyquist_a, cur = (st.variants[0] || {}).nyquist_a;
    const def = ext ? Math.max(nq || 0, 2.5) : (first ? 0 : Math.max(nq || 0, Math.min(4, (cur || 8) / 2)));
    const shown = def ? (Math.ceil(def * 10 - 1e-6) / 10).toFixed(1) : '';
    return `${!first || ext ? `<label title="Nyquist of the spectra's grid: finer shows more layer lines (grid at most 512 with the padding)">Nyquist
      <input type="number" id="hsxres" min="${nq || 1}" step="0.1" value="${shown}" placeholder="the classes'" style="width:6em"> Å</label>` : ''}
      <button class="${first ? 'go' : ''}" id="hsxgo">${first ? 'Compute the spectra' : 'Compute finer from the particle images'}</button>
      ${nq ? `<span class="muted">the particle images reach ${nq.toFixed(2)} Å</span>` : ''}`;
  }
  function wireFine() {
    const b = card.querySelector('#hsxgo'); if (!b) return;
    b.onclick = async () => {
      b.disabled = true;
      const r = card.querySelector('#hsxres');
      try { st.progress = await api('/api/project/helspectra/compute', {job: j.name, res_a: r && r.value ? +r.value : 0}); }
      catch (e) { b.disabled = false; alert(e.message); return; }
      if (st.variants.length) { const n = card.querySelector('.hsxn.cmp'); if (n) n.innerHTML = 'Computing… <span id="hsxpg"></span><div class="hsxbar"><div id="hsxpb"></div></div>'; watch(); }
      else drawEmpty();
    };
  }
  function watch() {
    clearTimeout(poll);
    poll = setTimeout(async () => {
      if (!alive()) return;
      let s; try { s = await api('/api/project/helspectra/state?job=' + encodeURIComponent(j.name)); } catch (e) { watch(); return; }
      const p = s.progress || {};
      const pg = card.querySelector('#hsxpg'), pb = card.querySelector('#hsxpb');
      if (p.state === 'running') {
        if (pg) pg.textContent = p.total ? `${(p.done || 0).toLocaleString()} of ${p.total.toLocaleString()} segments read` : 'starting…';
        if (pb && p.total) pb.style.width = (100 * (p.done || 0) / p.total).toFixed(1) + '%';
        watch(); return;
      }
      const before = st.variants.length; st = s;
      if (p.state === 'failed') { if (!before) drawEmpty(); else { const n = card.querySelector('.hsxn.cmp'); if (n) n.innerHTML = `<span class="err">${esc(p.error || 'failed')}</span>`; } return; }
      if (st.variants.length) { tag = st.variants.length > 1 ? st.variants[st.variants.length > before ? pickNewest() : 0].tag : st.variants[0].tag; build(); }
    }, 1500);
  }
  const pickNewest = () => { const p = (st.progress || {}).path; const k = st.variants.findIndex(x => p && x.tag + '.npz' === p); return k >= 0 ? k : 0; };

  function build() {
    const vs = st.variants;
    if (!tag || !vs.some(x => x.tag === tag)) tag = vs[0].tag;
    if (!groups().some(g => g.group === group)) group = 0;
    const vname = x => (x.tag === 'segments' ? `segments of ${x.job || 'the input'}` : x.tag === 'map' ? `side views of the map ${x.job || ''}` :
      x.tag === 'job' ? 'as classified' : 'from the particle images') + ` · ${x.nyquist_a.toFixed(1)} Å`;
    const sym = st.symmetries || [];
    const s0 = sym[0] || {};
    card.innerHTML = `${header()}
      <div class="hsxt">
        ${vs.length > 1 ? `<select id="hsxv" aria-label="which spectra">${vs.map(x => `<option value="${esc(x.tag)}" ${x.tag === tag ? 'selected' : ''}>${esc(vname(x))}</option>`).join('')}</select>` : `<span class="muted">${esc(vname(vs[0]))}</span>`}
        <span class="seg" role="group" aria-label="background"><button data-bg="1" class="${bg ? 'on' : ''}" title="each spectrum divided by its ring median (the median over every |k| shell): the Thon rings and the falling envelope go, the layer lines stay">background removed</button><button data-bg="0" class="${bg ? '' : 'on'}" title="log of the power">raw</button></span>
        <label class="lp" title="the darkest level shown (share of the display range)"><span>Black</span><b id="hsxlov"></b><input type="range" id="hsxlo" min="0" max="95" value="${lo}"></label>
        <label class="lp" title="the brightest level shown"><span>White</span><b id="hsxhiv"></b><input type="range" id="hsxhi" min="5" max="100" value="${hi}"></label>
        <span class="seg" role="group" aria-label="zoom on the spectra" title="the spectra's centre enlarged (low resolution, near the meridian)">${[1, 2, 4].map(z => `<button data-z="${z}" class="${z === zoom ? 'on' : ''}">${z}×</button>`).join('')}</span>
        <select id="hsxlut" aria-label="colours">${Object.keys(LUTS).map(k => `<option ${k === lut ? 'selected' : ''}>${k}</option>`).join('')}</select>
      </div>
      ${groups().length > 1 ? `<div class="hsxs" role="listbox" aria-label="${isMap() ? 'side views' : 'class'}">${groups().map(g => `<button role="option" data-g="${g.group}" class="${g.group === group ? 'on' : ''}" title="${g.name ? esc(g.name) : g.group ? 'class ' + g.cls : 'all segments'} · ${g.n.toLocaleString()} ${isMap() ? 'side views' : 'segments'}"><img src="${g.thumb}" alt=""><span>${isMap() ? (g.group ? esc(g.name || g.group) : 'all') : `${g.group ? g.cls : 'all'} · ${(100 * g.share).toFixed(g.share < 0.1 ? 1 : 0)}%`}</span></button>`).join('')}</div>` : ''}
      <div class="hsxg">
        <figure><div class="hsxc" data-k="avg"><canvas></canvas><svg></svg></div><figcaption id="hsxca"></figcaption></figure>
        <figure><div class="hsxc" data-k="sum"><canvas></canvas><svg></svg></div><figcaption><b>Sum of power spectra</b> <span id="hsxcs"></span></figcaption></figure>
        <figure><div class="hsxc" data-k="psum"><canvas></canvas><svg></svg></div><figcaption><b>Power spectrum of the sum</b> <span id="hsxcp"></span></figcaption></figure>
      </div>
      <div class="hsxr" id="hsxr" aria-live="polite">Point at a spectrum: the layer-line height Z, its repeat 1 / Z and the resolution there.</div>
      <div class="hsxp"><b style="color:var(--ink)">Predicted layer lines</b>
        <label>rise <input type="number" id="hsxrise" step="0.0001" min="0" value="${s0.rise_a != null ? s0.rise_a : ''}" placeholder="Å"> Å</label>
        <label>twist <input type="number" id="hsxtw" step="0.001" value="${s0.twist_deg != null ? s0.twist_deg : ''}" placeholder="°"> °</label>
        <label title="the filament's outer radius sets where along R each Bessel order J_n first peaks">radius <input type="number" id="hsxrad" step="1" min="1" value="${st.filament_width_a ? Math.round(st.filament_width_a / 2) : ''}" placeholder="Å"> Å</label>
        <label title="Bessel orders up to this">|n| ≤ <input type="number" id="hsxn" step="1" min="0" max="60" value="16" style="width:4.5em"></label>
        ${sym.length ? `<select id="hsxsym" aria-label="symmetry from a job"><option value="">from a job…</option>${sym.map((x, i) => `<option value="${i}">${esc(x.job)} ${esc(x.type)} · ${x.rise_a.toFixed(4)} Å / ${x.twist_deg.toFixed(3)}°</option>`).join('')}</select>` : ''}
        <label class="tog"><input type="checkbox" id="hsxpon" ${store('celeris-hsx-pred') === '1' ? 'checked' : ''}> show</label>
        ${own ? `<label title="the point group about the axis of the values typed">sym <input id="hsxsy" value="C1" style="width:3.5em" aria-label="point group"></label>
          <button class="lv-small" id="hsxtyped" title="choose the rise, twist and point group typed here as this job's symmetry">Choose these values…</button>` : ''}
      </div>
      <div class="hsxi" id="hsxi">${indexForm()}</div>
      ${own ? '' : `<div class="hsxn cmp">${fineForm(false)}</div>`}`;
    const lv = () => { card.querySelector('#hsxlov').textContent = lo + '%'; card.querySelector('#hsxhiv').textContent = hi + '%'; };
    lv();
    card.querySelectorAll('[data-bg]').forEach(b => b.onclick = () => { bg = b.dataset.bg === '1'; store('celeris-hsx-bg', bg ? '1' : '0'); card.querySelectorAll('[data-bg]').forEach(x => x.classList.toggle('on', x === b)); load(); });
    card.querySelector('#hsxlo').oninput = e => { lo = Math.min(+e.target.value, hi - 5); e.target.value = lo; store('celeris-hsx-lo', lo); lv(); paint(); };
    card.querySelector('#hsxhi').oninput = e => { hi = Math.max(+e.target.value, lo + 5); e.target.value = hi; store('celeris-hsx-hi', hi); lv(); paint(); };
    card.querySelector('#hsxlut').onchange = e => { lut = e.target.value; store('celeris-hsx-lut', lut); paint(); };
    card.querySelectorAll('[data-z]').forEach(b => b.onclick = () => { zoom = +b.dataset.z; store('celeris-hsx-zoom', zoom); card.querySelectorAll('[data-z]').forEach(x => x.classList.toggle('on', x === b)); paint(); zoomTo(); });
    if (card.querySelector('#hsxv')) card.querySelector('#hsxv').onchange = e => { tag = e.target.value; if (own) build(); else load(); };
    card.querySelectorAll('.hsxs [data-g]').forEach(b => b.onclick = () => { group = +b.dataset.g; card.querySelectorAll('.hsxs [data-g]').forEach(x => x.classList.toggle('on', x === b)); load(); });
    const predIn = ['#hsxrise', '#hsxtw', '#hsxrad', '#hsxn', '#hsxpon'];
    predIn.forEach(s => { const e = card.querySelector(s); if (e) e.addEventListener(s === '#hsxpon' ? 'change' : 'input', () => { if (s === '#hsxpon') store('celeris-hsx-pred', e.checked ? '1' : '0'); else if (e.value) card.querySelector('#hsxpon').checked = true; overlay(); }); });
    if (card.querySelector('#hsxsym')) card.querySelector('#hsxsym').onchange = e => {
      const x = sym[+e.target.value]; if (!x) return;
      card.querySelector('#hsxrise').value = x.rise_a; card.querySelector('#hsxtw').value = x.twist_deg; card.querySelector('#hsxpon').checked = true; store('celeris-hsx-pred', '1'); overlay();
    };
    card.querySelectorAll('.hsxc').forEach(c => {
      c.onmousemove = e => hover(c, e);
      c.onmouseleave = () => { guide = null; overlay(); };
    });
    wireFine();
    wireIndex();
    wireChosen();
    const ty = card.querySelector('#hsxtyped');
    if (ty) ty.onclick = () => {
      const rise = +card.querySelector('#hsxrise').value, tw = card.querySelector('#hsxtw').value;
      if (!(rise > 0) || tw === '' || !isFinite(+tw)) { say('Type the rise (Å) and the twist (°) first.'); return; }
      chooseRow({rise_a: rise, twist_deg: +tw, sym: card.querySelector('#hsxsy').value || 'C1', source: 'typed'});
    };
    if (own) card.querySelector('#hsxigo').click();          // the job's own index, at its settings (cached)
    if ((st.progress || {}).state === 'running') { const n = card.querySelector('.hsxn.cmp'); n.innerHTML = 'Computing… <span id="hsxpg"></span><div class="hsxbar"><div id="hsxpb"></div></div>'; watch(); }
    load();
  }

  // indexing (helindex.py): the observed layer lines, candidate rise / twist / Cn ranked, each with its coarse
  // operators (k subunits as one, usable at the resolution given) and buttons that fill the predicted lines, open a
  // helical refinement from the lattice or a symmetry search with this index
  function indexForm() {
    const js = (hx && hx.settings) || {};
    const rad = js.radius_a ? js.radius_a : isMap() ? '' : st.filament_width_a ? Math.round(st.filament_width_a / 2) : '';
    return `<div class="hsxp"><b style="color:var(--ink)">Index the layer lines</b>
      <label title="rises searched (Å per subunit)">rise <input type="number" id="hsxilo" step="0.1" min="0.1" value="${js.rise_min_a || 1}" style="width:4.5em"> – <input type="number" id="hsxihi" step="1" min="1" value="${js.rise_max_a || 30}" style="width:4.5em"> Å</label>
      <label title="the filament's outer radius: where each Bessel order can first peak (empty: the filament width of the picking, else from the class average; for a map, its radial density profile)">radius <input type="number" id="hsxirad" step="1" min="0" value="${rad}" placeholder="auto" style="width:5em"> Å</label>
      <label title="the point groups about the axis indexed: search = every Cn up to C${js.cn_max || 6}, the best lattice of each listed below the table; or one fixed group (C1 for a C1 map): only its lattices">sym <select id="hsxipg">${pgOptions(js.point_group || 'search', js.cn_max || 6)}</select></label>
      <label title="the coarse operators listed are coarser than this (a C1 map's resolution; empty: the spectra's Nyquist)">for a map at <input type="number" id="hsxires" step="0.5" min="0" value="${js.coarse_res_a || ''}" placeholder="Å" style="width:5em"> Å</label>
      <button class="go" id="hsxigo" title="find the layer lines of this group's sum of power spectra and the helical lattices that explain them">Index</button></div>
      <div id="hsxiout" class="hsxn"></div>`;
  }
  function pgOptions(sel, cnMax) {
    const opts = [['search', `search C1–C${cnMax}`]].concat(Array.from({length: 12}, (_, i) => [`C${i + 1}`, `C${i + 1}${i ? '' : ' (none)'}`]));
    if (!opts.some(o => o[0] === sel)) opts.push([sel, sel]);
    return opts.map(([v, t]) => `<option value="${esc(v)}"${v === sel ? ' selected' : ''}>${esc(t)}</option>`).join('');
  }
  function wireIndex() {
    const b = card.querySelector('#hsxigo'); if (!b) return;
    b.onclick = async () => {
      const out = card.querySelector('#hsxiout'), q = id => card.querySelector(id).value;
      out.textContent = 'Indexing…'; b.disabled = true;
      try {
        const js = (hx && hx.settings) || {};
        const r = await api(`/api/project/helspectra/index?job=${encodeURIComponent(j.name)}&tag=${encodeURIComponent(tag || '')}&group=${group}&rise_min=${+q('#hsxilo') || 1}&rise_max=${+q('#hsxihi') || 30}&radius=${+q('#hsxirad') || 0}&res=${+q('#hsxires') || 0}&point_group=${encodeURIComponent(q('#hsxipg') || 'search')}${own ? `&cn_max=${js.cn_max || 6}&consensus=${js.consensus === false ? 0 : 1}` : ''}`);
        if (alive()) showIndex(r);
      } catch (e) { out.innerHTML = `<span class="err">${esc(e.message)}</span>`; }
      b.disabled = false;
    };
  }
  // the candidates table: one row per family (generator), numbers right-aligned to fixed decimals, the point group as a
  // coloured tag (its name always written: colour is not the only cue), the share of the lines as a bar, the coarse
  // operators in a row folded under each candidate; a filter by point group above it, the best of each group below
  const SYM_COL = ['', '#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#9085e9'];
  const symTag = s => { const n = +String(s).slice(1); return `<span class="hixsym" style="color:${SYM_COL[n] || 'var(--ink2)'}">${esc(s)}</span>`; };
  const num = (x, d) => x == null || !isFinite(x) ? '<span class="muted">–</span>' : (+x).toFixed(d);
  const bar = x => `<span class="hixbar"><i style="width:${Math.max(0, Math.min(100, 100 * x)).toFixed(0)}%"></i></span>${(100 * x).toFixed(0)} %`;
  function showIndex(r) {
    const out = card.querySelector('#hsxiout');
    const lines = (r.lines || []).slice(0, 12).map(l => `${l.spacing_a.toFixed(1)} Å${l.meridional ? ' (meridional)' : ` |n| ${l.n_min}–${l.n_max}`}`).join(' · ');
    const fam = (r.families || []).slice(0, 10);
    // the segments: a Class2D's extraction (a Refine3D takes no Class2D as particles), an Extract itself
    const parts = own ? (hx || {}).particles : j.type === 'Class2D' ? (j.params || {}).particles : jidOf(j);
    const COLS = 11;
    const row = f => { const g = f.generator;
      const notes = [];
      if (f.order_shift_of) notes.push([`≡ #${f.order_shift_of.rank}, orders ${f.order_shift_of.shift > 0 ? '+' : ''}${f.order_shift_of.shift}`, `the same line positions as #${f.order_shift_of.rank} with every Bessel order shifted by ${f.order_shift_of.shift}: told apart only by the filament radius (score both on a map)`]);
      if ((f.members || []).length) notes.push([`also ${f.members.map(m => m.multiple + '×').join(', ')}`, `multiples of this screw that explain the lines as well (${f.members.map(m => `${m.multiple}× = ${m.rise_a.toFixed(3)} Å / ${m.twist_deg.toFixed(2)}°`).join('; ')})`]);
      const co = f.coarse || [];
      return `<tr data-row="${f.rank}" data-sym="${esc(g.sym)}">
        <td>${f.rank}</td><td class="c">${symTag(g.sym)}</td>
        <td title="${g.rise_a}"><b>${num(g.rise_a, 3)}</b></td><td title="${g.twist_deg}"><b>${num(g.twist_deg, 2)}</b></td>
        <td>${num(g.subunits_per_turn, 2)}</td><td>${num(g.pitch_a, 1)}</td>
        <td class="l">${bar(g.explained)}</td><td>${g.missing}</td><td>${num(g.radius_implied_a, 0)}</td>
        <td class="l hixnote">${notes.map(([t, h]) => `<span title="${esc(h)}">${esc(t)}</span>`).join('<br>')}</td>
        <td class="l"><div class="hixa">${own ? `<button class="go lv-small" data-ich="${f.rank}" title="choose this candidate as the job's helical symmetry (asked first): a helical refinement then takes this job as its input">Choose…</button>` : ''}<button class="lv-small" data-ishow="${f.rank}" title="draw this lattice's layer lines on the spectra">Show</button>${parts ? `<button class="lv-small" data-ilat="${f.rank}" title="a helical 3D refinement of these segments from a cylinder carrying this lattice (no map needed); the hand is not known from 2D: try both twists">Lattice start…</button>` : ''}${parts && co.length ? `<button class="lv-small quiet" data-imore="${f.rank}" title="coarse operators: k subunits taken as one screw, usable when the map is coarser than the fine lattice">Coarse ▸</button>` : ''}</div></td></tr>
        ${parts && co.length ? `<tr class="sub" data-sub="${f.rank}" hidden><td></td><td colspan="${COLS - 1}">Coarse operators of #${f.rank} (k subunits as one screw), each a lattice start: ${co.map((c, i) => `<button class="lv-small" data-ico="${f.rank}:${i}" title="${esc(c.why)}: a helical refinement from the lattice with this coarse operator; its ${c.k} fine candidates are then told apart on that map (a symmetry search with coarse k ${c.k})">${c.k}× = ${c.rise_a.toFixed(2)} Å / ${c.twist_deg.toFixed(2)}°</button>`).join(' ')}</td></tr>` : ''}`; };
    const syms = [...new Set(fam.map(f => f.generator.sym))];
    const filt = syms.length > 1 ? `<div class="hixf"><span class="muted">Show</span><button class="lv-small on" data-ifl="">all ${fam.length}</button>${syms.map(s => `<button class="lv-small" data-ifl="${esc(s)}">${esc(s)} · ${fam.filter(f => f.generator.sym === s).length}</button>`).join('')}</div>` : '';
    const head = `<tr><th>#</th><th class="c">sym</th><th title="rise per subunit">rise (Å)</th><th title="|twist| per subunit: the hand is not known from a power spectrum">|twist| (°)</th><th title="subunits per turn of the 1-start helix">units/turn</th><th title="pitch of the 1-start helix">pitch (Å)</th><th class="l" title="share of the observed lines' weight this lattice explains">lines explained</th><th title="predicted lines not observed">missing</th><th title="the filament radius its high Bessel orders imply">radius (Å)</th><th class="l">note</th><th class="l"></th></tr>`;
    out.innerHTML = `<div>${(r.lines || []).length} layer lines (radius ${r.radius_a != null ? r.radius_a : '?'} Å): ${esc(lines)}</div>
      ${fam.length ? `${filt}<div class="hixw"><table class="hixt"><thead>${head}</thead><tbody>${fam.map(row).join('')}</tbody></table></div>` : ''}
      ${perGroup(r)}
      ${(r.warnings || []).map(w => `<div class="muted">⚠ ${esc(w)}</div>`).join('')}
      <div class="muted">A power spectrum shows |twist|, not the hand. Rank by how well each lattice explains the lines; lattices of the same pitch whose Bessel orders differ by one are told apart only by the radius, so score the first few on a map: <button class="lv-small" id="hsxisearch" title="a helical symmetry search on a map of these segments (a C1 refinement) with this index's candidates">Search a map with this index…</button></div>`;
    const mark = sel => { out.querySelectorAll('tr.on').forEach(t => t.classList.remove('on')); if (sel) sel.classList.add('on'); };
    const fill = (rise, tw) => { card.querySelector('#hsxrise').value = rise; card.querySelector('#hsxtw').value = tw; card.querySelector('#hsxpon').checked = true; store('celeris-hsx-pred', '1'); overlay(); };
    const lattice = (rise, tw, sym) => o.jobForm && o.jobForm('Refine3D', {...(parts ? {particles: parts} : {}), poses: 'none', helical_rise_a: rise, helical_twist_deg: tw, helical_sym: sym, helical_start: 'lattice', helical_search: true});
    out.querySelectorAll('[data-ifl]').forEach(b => b.onclick = () => {
      out.querySelectorAll('[data-ifl]').forEach(x => x.classList.toggle('on', x === b));
      out.querySelectorAll('tr[data-row]').forEach(t => { const hide = b.dataset.ifl && t.dataset.sym !== b.dataset.ifl; t.hidden = hide; const s = out.querySelector(`tr[data-sub="${t.dataset.row}"]`); if (s && hide) s.hidden = true; });
    });
    out.querySelectorAll('[data-imore]').forEach(b => b.onclick = () => { const s = out.querySelector(`tr[data-sub="${b.dataset.imore}"]`); s.hidden = !s.hidden; b.textContent = s.hidden ? 'Coarse ▸' : 'Coarse ▾'; });
    out.querySelectorAll('[data-ipg]').forEach(b => b.onclick = () => { const sel = card.querySelector('#hsxipg'); sel.value = b.dataset.ipg; card.querySelector('#hsxigo').click(); });
    out.querySelectorAll('[data-ipgshow]').forEach(b => b.onclick = () => { const g = (r.per_group || [])[+b.dataset.ipgshow]; fill(g.rise_a, g.twist_deg); mark(b.closest('tr')); });
    out.querySelectorAll('[data-ishow]').forEach(b => b.onclick = () => { const g = fam.find(f => f.rank === +b.dataset.ishow).generator; fill(g.rise_a, g.twist_deg); mark(b.closest('tr')); });
    out.querySelectorAll('[data-ich]').forEach(b => b.onclick = () => { const g = fam.find(f => f.rank === +b.dataset.ich).generator;
      chooseRow({rise_a: g.rise_a, twist_deg: g.twist_deg, sym: g.sym, source: `${tag === 'map' ? 'map' : 'segments'} #${b.dataset.ich}`}); });
    out.querySelectorAll('[data-ilat]').forEach(b => b.onclick = () => { const g = fam.find(f => f.rank === +b.dataset.ilat).generator; lattice(g.rise_a, g.twist_deg, g.sym); });
    out.querySelectorAll('[data-ico]').forEach(b => b.onclick = () => { const [k, i] = b.dataset.ico.split(':').map(Number); const f = fam.find(x => x.rank === k), c = f.coarse[i]; lattice(c.rise_a, c.twist_deg, f.generator.sym); });
    // (a Helical symmetry job on the map with this job's candidates: what a HelicalSearch with this index ran)
    const sb = out.querySelector('#hsxisearch'); if (sb) sb.onclick = () => o.jobForm && o.jobForm('HelicalSymmetry', {index: jidOf(j), ...(own && hx && hx.map_job ? {map: hx.map_job} : {}), map_layer_lines: false, scan: 'off', rise_min_a: +card.querySelector('#hsxilo').value || 1, rise_max_a: +card.querySelector('#hsxihi').value || 30});
  }

  // the best lattice of each point group indexed (a search lists them all; one fixed group: that group alone), as a
  // small table in the same columns as the candidates
  function perGroup(r) {
    const pg = r.per_group || [];
    if (!pg.length) return '';
    const fixed = (r.point_groups || []).length === 1;
    if (fixed) return `<div class="muted" style="margin:.35em 0">Indexed in ${esc(pg[0].sym)} only (sym: search lists the best lattice of every group).</div>`;
    const best = Math.max(...pg.map(g => g.explained));
    const tie = pg.filter(g => g.explained >= best - 0.02).length > 1;
    const tr = (g, i) => `<tr><td class="c">${symTag(g.sym)}</td><td title="${g.rise_a}">${num(g.rise_a, 3)}</td><td title="${g.twist_deg}">${num(g.twist_deg, 2)}</td><td>${num(g.pitch_a, 1)}</td>
      <td class="l">${bar(g.explained)}</td><td>${g.missing}</td><td>${g.family ? '#' + g.family : '<span class="muted">not in the table</span>'}</td>
      <td class="l"><div class="hixa"><button class="lv-small" data-ipgshow="${i}" title="draw this lattice's layer lines on the spectra">Show</button><button class="lv-small" data-ipg="${esc(g.sym)}" title="index again with ${esc(g.sym)} only: its lattices ranked, with their coarse operators and buttons">${esc(g.sym)} only</button></div></td></tr>`;
    return `<div class="hixgh">Best lattice of each point group${tie ? ' <span class="muted">· several explain the lines equally: the power spectrum does not decide the symmetry, a map does</span>' : ''}</div>
      <div class="hixw"><table class="hixt hixpg"><thead><tr><th class="c">sym</th><th>rise (Å)</th><th>|twist| (°)</th><th>pitch (Å)</th><th class="l">lines explained</th><th>missing</th><th>in table</th><th class="l"></th></tr></thead>
      <tbody>${pg.map(tr).join('')}</tbody></table></div>`;
  }

  async function load() {
    let d;
    try { d = await api(`/api/project/helspectra/view?job=${encodeURIComponent(j.name)}&tag=${encodeURIComponent(tag)}&group=${group}&bg=${bg ? 1 : 0}`); }
    catch (e) { const r = card.querySelector('#hsxr'); if (r) r.innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
    if (!alive()) return;
    v = d;
    const m = d.meta, mp = m.kind === 'map', gn = (m.group_names || [])[group];
    const gname = mp ? (gn || 'all azimuths') : group ? `class ${m.classes[group]}` : (ext ? 'all segments' : 'all classes');
    card.querySelector('#hsxca').innerHTML = mp ? `<b>Mean side view</b> · ${esc(gname)}, axis vertical` : `<b>${ext ? 'Average of the segments' : group ? 'Class average' : 'Average of the class averages'}</b> · ${esc(gname)}, axis vertical${ext ? ' (not aligned along the axis)' : ''}`;
    card.querySelector('#hsxcs').textContent = `· ${d.n.toLocaleString()} ${mp ? 'side views' : 'segments'}`;
    card.querySelector('#hsxcp').textContent = `· ${mp ? 'of their mean' : ext ? 'of their plain average' : 'of the ' + (group ? 'class average' : 'averages')}${m.class_nyquist_a && m.class_nyquist_a > m.nyquist_a + 0.05 ? `, empty beyond ${m.class_nyquist_a.toFixed(1)} Å` : ''}`;
    const srcs = {avg: d.avg.src, sum: d.sum.src, psum: d.psum.src};
    await Promise.all(Object.entries(srcs).map(([k, s]) => new Promise(res => { const im = new Image(); im.onload = () => { imgs[k] = im; res(); }; im.onerror = res; im.src = s; })));
    if (!alive()) return;
    paint();
    zoomTo();
    overlay();
  }
  // the spectra's centre enlarged (CSS scale about the centre; hover() maps the cursor back)
  function zoomTo() {
    card.querySelectorAll('.hsxc').forEach(c => {
      const z = c.dataset.k === 'avg' ? 1 : zoom;
      c.querySelectorAll('canvas, svg').forEach(e => { e.style.transform = z > 1 ? `scale(${z})` : ''; e.style.transformOrigin = '50% 50%'; });
      c.querySelector('canvas').style.imageRendering = z > 1 ? 'pixelated' : '';
    });
  }
  function paint() {
    const L = LUTS[lut], a = 255 * lo / 100, b = 255 * hi / 100, tab = new Uint8ClampedArray(768);
    for (let x = 0; x < 256; x++) { const y = Math.max(0, Math.min(255, (x - a) / Math.max(b - a, 1) * 255)); const c = L(y); tab[3 * x] = c[0]; tab[3 * x + 1] = c[1]; tab[3 * x + 2] = c[2]; }
    card.querySelectorAll('.hsxc').forEach(c => {
      const im = imgs[c.dataset.k]; if (!im) return;
      const n = im.naturalWidth, off = document.createElement('canvas'); off.width = n; off.height = im.naturalHeight;
      const g = off.getContext('2d'); g.drawImage(im, 0, 0);
      if (c.dataset.k !== 'avg') {                          // the average: as it is (its own grey range)
        const px = g.getImageData(0, 0, off.width, off.height), p = px.data;
        for (let k = 0; k < p.length; k += 4) { const q = p[k]; p[k] = tab[3 * q]; p[k + 1] = tab[3 * q + 1]; p[k + 2] = tab[3 * q + 2]; }
        g.putImageData(px, 0, 0);
      }
      // shown smaller than the grid: resampled here with good smoothing (a canvas scaled down by CSS aliases into
      // stripes); zoomed in: the grid's own pixels
      const z = c.dataset.k === 'avg' ? 1 : zoom, want = Math.round((c.clientWidth || n) * (window.devicePixelRatio || 1) * z);
      const cv = c.querySelector('canvas'), s = Math.min(n, Math.max(64, want));
      cv.width = s; cv.height = s;
      const h = cv.getContext('2d'); h.imageSmoothingEnabled = true; h.imageSmoothingQuality = 'high';
      h.drawImage(off, 0, 0, s, s);
    });
  }
  // the predicted lines: Z = n twist / (360 rise) + m / rise, each at R = x_n / (2 pi r) (J_n's first maximum)
  function predicted() {
    const on = card.querySelector('#hsxpon'), rise = +card.querySelector('#hsxrise').value, tw = +card.querySelector('#hsxtw').value;
    const rad = +card.querySelector('#hsxrad').value || 0, nmax = Math.max(0, Math.min(60, +card.querySelector('#hsxn').value || 0));
    if (!on || !on.checked || !(rise > 0) || !isFinite(tw) || !v) return [];
    const m = v.meta, zmax = (m.grid / 2) * m.dk, out = [];
    for (let n = -nmax; n <= nmax; n++) {
      const R = rad > 0 ? besselMax(n) / (2 * Math.PI * rad) : 0;
      if (R > zmax) continue;
      for (let mm = -Math.ceil(zmax * rise) - 2; mm <= Math.ceil(zmax * rise) + 2; mm++) {
        const Z = n * Math.abs(tw) / (360 * rise) + mm / rise;
        if (Z <= 1e-9 || Z > zmax || Math.hypot(Z, R) > zmax) continue;
        out.push({n, m: mm, Z, R});
      }
    }
    return out;
  }
  function overlay() {
    if (!v) return;
    const m = v.meta, P = m.grid, c0 = P / 2, f = 1 / m.dk;     // Fourier px per 1/A
    pred = predicted();
    card.querySelectorAll('.hsxc').forEach(c => {
      const svg = c.querySelector('svg'), k = c.dataset.k;
      if (k === 'avg') { svg.innerHTML = ''; return; }
      svg.setAttribute('viewBox', `0 0 ${P} ${P}`);
      let h = '';
      const w = Math.max(1, P / 300);
      for (const p of pred) {
        const low = Math.abs(p.n) <= 3, col = low ? '#ffb347' : 'rgba(255,179,71,0.55)', L = Math.max(3, P / 90) * (low ? 1.6 : 1);
        for (const sz of [1, -1]) for (const sr of (p.R ? [1, -1] : [1])) {
          const x = c0 + sr * p.R * f, y = c0 - sz * p.Z * f;
          h += `<line x1="${(x - L).toFixed(1)}" x2="${(x + L).toFixed(1)}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${col}" stroke-width="${(low ? 1.6 : 1) * w}"/>`;
        }
      }
      if (guide) for (const sz of [1, -1]) {
        const y = c0 - sz * guide.Z * f;
        h += `<line x1="0" x2="${P}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#4fd1e8" stroke-width="${w}" stroke-dasharray="${4 * w} ${4 * w}" opacity="0.8"/>`;
        if (guide.k === k) h += `<circle cx="${(c0 + guide.R * f).toFixed(1)}" cy="${(c0 - guide.Zs * f).toFixed(1)}" r="${3 * w}" fill="none" stroke="#4fd1e8" stroke-width="${w}"/>`;
      }
      svg.innerHTML = h;
    });
  }
  function hover(c, e) {
    if (!v) return;
    const m = v.meta, r = c.getBoundingClientRect(), k = c.dataset.k;
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    const out = card.querySelector('#hsxr');
    if (k === 'avg') {
      const b = m.box, a = m.apix, x = (fx * b - b / 2) * a, y = (b / 2 - fy * b) * a;
      out.innerHTML = `<b>${y.toFixed(0)} Å</b> along the axis, <b>${x.toFixed(0)} Å</b> across it, from the centre · ${a.toFixed(2)} Å/px, box ${(b * a).toFixed(0)} Å`;
      guide = null; overlay(); return;
    }
    const zx = (fx - 0.5) / zoom + 0.5, zy = (fy - 0.5) / zoom + 0.5;
    const P = m.grid, kx = (zx * P - P / 2) * m.dk, kz = (P / 2 - zy * P) * m.dk, Z = Math.abs(kz), R = Math.abs(kx), K = Math.hypot(kx, kz);
    guide = {Z, Zs: kz, R: kx, k};
    let near = '';
    if (pred && pred.length) {
      let best = null, bd = 3 * m.dk;
      for (const p of pred) { const d = Math.hypot(Math.abs(p.Z) - Z, p.R - R); if (d < bd) { bd = d; best = p; } }
      if (best) near = ` · predicted line n = ${best.n}, m = ${best.m}`;
    }
    out.innerHTML = `Z <b>${Z.toFixed(4)} Å⁻¹</b>${Z > m.dk / 2 ? ` (repeat 1/Z = <b>${(1 / Z).toFixed(Z > 0.1 ? 2 : 1)} Å</b>: the pitch if it is the first line of a one-start helix)` : ' (the equator)'}
      · R ${R.toFixed(4)} Å⁻¹ · resolution 1/|k| = <b>${K > 0 ? (1 / K).toFixed(K > 0.1 ? 2 : 1) + ' Å' : '∞'}</b>${near}
      <br><span class="muted">grid ${P} (${m.pad}× padded box of ${m.box}), layer-line sampling ${m.dk.toFixed(5)} Å⁻¹ = 1/${(1 / m.dk).toFixed(0)} Å, Nyquist ${m.nyquist_a.toFixed(2)} Å</span>`;
    overlay();
  }

  if (st.variants.length) build(); else if (own) card.innerHTML = '<div class="launch">no spectra in this job</div>'; else drawEmpty();
  // drawn for the pictures' size: again when the card's width changes
  let lastW = 0, rt = null;
  if (window.ResizeObserver) new ResizeObserver(() => {
    const w = card.clientWidth; if (!alive() || Math.abs(w - lastW) < 24) return;
    lastW = w; clearTimeout(rt); rt = setTimeout(() => { if (v) paint(); }, 150);
  }).observe(card);
  return true;
}

window.CelerisHelSpectra = {wants, mount, mountIndex, viewer, choose};
})();
