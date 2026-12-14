// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Exemplar from the New job list (Atomic models: "Exemplar · open a model and a map"): the model editor opened on a model
// and a map straight away, as one opens files in a model-building program - no docking or fitting job first.
//   model  a PDB / AlphaFold DB id, a file of this computer (Upload…) or of the machine (Browse…), or a model a job of
//          this project holds (the chips: modelcatalog's list, /api/project/models);
//   map    a map job of this project (RefineModel's map candidates), an EMDB id or a map file (an Import a map job,
//          the file linked), the PDB entry's own EMDB map (Import a map with the entry: map and model), or none: a map
//          calculated from the model (a Model map job; geometry work only - Q and CC then say nothing);
//   no model, a map: a model built into it from the sequence (Model from sequence), Exemplar then opens on it.
// The editor needs a finished job to keep its edits in (data/NNN/model_edit/): a Refine model in map job of the model as
// given (score_only: written and scored, not refined; all_atom off - the quick report; a job saved from the editor has
// the full one). A model that is already a finished Fit / Refine / Model from sequence job of the chosen map opens at
// once. Each step is an ordinary job of the queue (the provenance and the audit trail as any job); the page follows them
// and opens #NNN/exemplar-full when the model's job has finished (the editor itself: the user asked for it). Uses
// dash.js's globals ($, esc, api, jobs, types, load, current, renderList, pathDialog, uploadFile, keyText, icon,
// CelerisRoute) and inputs.js's candidatesOf.
(function () {
'use strict';
const CSS = `
.exo { max-width: 60rem; padding: 18px 22px; display: flex; flex-direction: column; gap: 14px; }
.exo h1 { margin: 0; font-size: 20px; }
.exo .sub { color: var(--ink2); margin: 2px 0 0; line-height: 1.5; }
.exo .exrow { display: grid; grid-template-columns: 8.5rem minmax(0, 1fr); gap: 6px 12px; align-items: start; }
.exo .exrow > label { padding-top: 7px; font-weight: 600; }
.exo .exrow > .exin { grid-column: 2; }
.exo [hidden] { display: none !important; }
.exo .exin { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; min-width: 0; }
.exo .exin input[type=text], .exo .exin select { flex: 1 1 16rem; min-width: 0; }
.exo .exin textarea { flex: 1 1 100%; min-height: 5rem; font: 12px ui-monospace, monospace; background: var(--well); color: var(--ink);
  border: 1px solid var(--line); border-radius: 7px; padding: 6px 8px; }
.exo .exhelp { grid-column: 2; color: var(--ink3); font-size: 12.5px; line-height: 1.45; }
.exo .exchips { grid-column: 2; display: flex; flex-wrap: wrap; gap: 5px; }
.exo .exchips button { border-radius: 999px; padding: 2px 10px; font-size: 12px; }
.exo .exchips button.on { border-color: var(--data); color: var(--data); }
.exo .exacts { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.exo .exsteps { display: flex; flex-direction: column; gap: 4px; margin: 0; padding: 0; list-style: none; }
.exo .exsteps li { display: grid; grid-template-columns: 1.4rem minmax(0, 1fr); gap: 6px; font-size: 13px; }
.exo .exsteps li.done b::after { content: " ✓"; color: var(--good); }
.exo .exsteps li.bad { color: var(--bad); }
.exo .exsteps a { cursor: pointer; }
.exo .err { color: var(--bad); }
.jt.exo-card .jtn b { color: var(--data); }
@media (max-width: 640px) { .exo { padding: 12px 16px; } .exo .exrow { grid-template-columns: minmax(0, 1fr); } .exo .exrow > label { padding: 0; } .exo .exhelp, .exo .exchips, .exo .exrow > .exin { grid-column: 1; } }
`;
const EDIT_JOBS = ['RefineModel', 'FitModel', 'ModelFromSequence', 'Structor'];     // modelzone.EDIT_JOBS
const MODEL_EXT = '.pdb,.cif,.mmcif,.ent,.pdb.gz,.cif.gz,.mmcif.gz,.ent.gz';
const MAP_EXT = '.mrc,.map,.ccp4,.mrc.gz,.map.gz';
const n3 = id => String(id).padStart(3, '0');
const isPdb = v => /^\d[a-z0-9]{3}$/i.test(v) || /^pdb_/i.test(v);
const isId = v => isPdb(v) || /^af-/i.test(v);
const isEmdb = v => /^(emd[-_]?)?\d{4,5}$/i.test(v);
// the settings of the job Exemplar opens on: the model as given, scored, not refined (modelrefine score_only)
const SCORE = {score_only: true, all_atom: false, rotamers: false, peptide_flips: false, adp: false, build_side_chains: false, morph: 'off'};

function style() {
  if (document.getElementById('exo-style')) return;
  const s = document.createElement('style'); s.id = 'exo-style'; s.textContent = CSS; document.head.appendChild(s);
}

// the card in the New job list, first in Atomic models; the list's search and goals filter it like a job type's
function pickerCard(pane) {
  if (!pane) return;
  style();
  const box = pane.querySelector('.jtg[data-group="Atomic models"] .jts');
  if (!box || box.querySelector('.exo-card')) return;
  const c = document.createElement('div');
  c.className = 'jt exo-card'; c.setAttribute('role', 'button'); c.tabIndex = 0; c.dataset.exo = '1';
  c.innerHTML = `${typeof icon === 'function' ? icon('RefineModel') : ''}<span class="jtn"><b>Exemplar</b> · open a model and a map</span>
    <span class="jtb">The model editor on a model (PDB id, file) and a map (a map job, EMDB id, file) at once: inspect and edit without a docking or fitting job first.</span>
    <span class="jtneed">A model, a map, or both</span>`;
  c.onclick = () => page();
  c.onkeydown = e => { if ((e.key === 'Enter' || e.key === ' ') && e.target === c) { e.preventDefault(); page(); } };
  box.insertBefore(c, box.firstChild);
  // the list's search and goal buttons (dash.js filter: its cards by data-t), after them: this card by its own words
  const q = pane.querySelector('#jtq'), words = 'exemplar model editor open model map pdb emdb coot edit inspect atomic models';
  const filt = () => {
    const v = (q && q.value || '').trim().toLowerCase(), g = pane.querySelector('[data-goal][aria-pressed="true"]');
    const goal = g ? g.dataset.goal : '';
    const on = (!goal || goal === 'Atomic models') && (!v || words.includes(v) || v.split(/\s+/).every(w => words.includes(w)));
    c.style.display = on ? '' : 'none';
    const sec = c.closest('.jtg');
    if (sec) sec.style.display = [...sec.querySelectorAll('.jt')].some(b => b.style.display !== 'none') ? '' : 'none';
  };
  if (q) q.addEventListener('input', () => setTimeout(filt, 0));
  pane.querySelectorAll('[data-goal]').forEach(b => b.addEventListener('click', () => setTimeout(filt, 0)));
}

let state = null;          // the page's open request: {steps: [{label, job}], target, timer}

async function page(pre = {}) {
  style();
  if (typeof current !== 'undefined') { current = null; renderList(); }
  if (state && state.timer) clearInterval(state.timer);
  state = null;
  const main = $('#main');
  main.innerHTML = `<div class="exo" id="exo">
    <div><h1>Exemplar · open a model and a map</h1>
      <p class="sub">The model editor opens on the model in the map: Fix, Whole model, Build and the Deposition check, with every
      edit kept as in any editing job. Nothing is docked or refined first: the model is scored in the map as it is
      (a <b>Refine model in map</b> job with score only), so it must already sit in the map's frame; a model that does not
      is placed by a <b>Fit model into map</b> job.</p></div>
    <div class="exrow"><label for="exo-model">Model</label>
      <div class="exin"><input type="text" id="exo-model" placeholder="PDB id (6CVM), AlphaFold id (AF-P00722-F1) or a file" spellcheck="false" autocomplete="off">
        <button type="button" id="exo-mbrowse">Browse…</button><button type="button" id="exo-mupload" title="copy a .pdb / .cif file from this computer into the project (models/)">Upload…</button></div>
      <div class="exchips" id="exo-models"></div>
      <div class="exhelp" id="exo-mhelp">Empty: a model is built into the map from the sequence (Model from sequence), and Exemplar opens on it.</div></div>
    <div class="exrow"><label for="exo-mapsel">Map</label>
      <div class="exin"><select id="exo-mapsel"><option value="">reading the project's maps…</option></select></div>
      <div class="exin" id="exo-mapfile" hidden><input type="text" id="exo-map" placeholder="EMDB id (EMD-7770) or a map file (.mrc / .map)" spellcheck="false" autocomplete="off">
        <button type="button" id="exo-pbrowse">Browse…</button><button type="button" id="exo-pupload" title="copy a map from this computer into the project">Upload…</button></div>
      <div class="exhelp" id="exo-maphelp"></div></div>
    <div class="exrow"><label for="exo-res">Resolution (Å)</label>
      <div class="exin"><input type="number" id="exo-res" min="0" step="0.01" style="width:8rem" placeholder="the map's"></div>
      <div class="exhelp">Needed when the map has none: a map file or an EMDB entry without half maps.</div></div>
    <div class="exrow" id="exo-seqrow" hidden><label for="exo-fasta">Sequence</label>
      <div class="exin"><textarea id="exo-fasta" placeholder=">A&#10;MTMITDSLAVVLQRRDWENPGVTQLNRLAAHPPFASWRNSEEARTDRPSQQLRSLNGEWRF…" spellcheck="false"></textarea></div>
      <div class="exhelp">FASTA of the chains to build (one entry per chain; copies=N in a header for copies). Empty: the sample's sequences (Project › Sample).</div></div>
    <div class="exacts"><button class="go" id="exo-go">Open in Exemplar</button><button class="quiet" id="exo-back">Back to New job</button>
      <span class="err" id="exo-err" role="alert"></span></div>
    <ul class="exsteps" id="exo-steps" aria-live="polite"></ul></div>`;
  const mi = $('#exo-model'), sel = $('#exo-mapsel'), mf = $('#exo-map');
  $('#exo-back').onclick = () => { if (typeof jobPicker === 'function') jobPicker(); };
  $('#exo-mbrowse').onclick = () => pathDialog(mi, 'file', MODEL_EXT);
  $('#exo-mupload').onclick = () => uploadFile(mi, $('#exo-mupload'), 'model');
  $('#exo-pbrowse').onclick = () => pathDialog(mf, 'file', MAP_EXT);
  $('#exo-pupload').onclick = () => uploadFile(mf, $('#exo-pupload'), 'map');
  let models = [], chosen = null;                       // chosen: a model record of the project (a job's model)
  const drawChips = () => {
    const v = mi.value.trim();
    $('#exo-models').innerHTML = models.slice(0, 8).map((m, k) => `<button type="button" data-k="${k}" class="${chosen === m ? 'on' : ''}" title="${esc([m.label, m.file, m.atoms ? (+m.atoms).toLocaleString() + ' atoms' : ''].filter(Boolean).join(' · '))}">${esc(m.job_id ? `${n3(m.job_id)} · ${(types[m.type] || {}).name || m.type}` : m.pdb_id || m.file)}</button>`).join('');
    $('#exo-models').querySelectorAll('[data-k]').forEach(b => b.onclick = () => { const m = models[+b.dataset.k]; chosen = m; mi.value = m.job_id ? `job ${n3(m.job_id)}` : m.value;
      if (m.map_job) { const o = [...sel.options].find(x => x.value === String(m.map_job)); if (o) sel.value = o.value; }
      drawChips(); sync(); });
    $('#exo-mhelp').textContent = !v ? 'Empty: a model is built into the map from the sequence (Model from sequence), and Exemplar opens on it.'
      : chosen && chosen.job_id ? `the model of job ${n3(chosen.job_id)}${EDIT_JOBS.includes(chosen.type) ? ' (opens at once in its own map)' : ''}`
      : isId(v) ? 'downloaded from the RCSB / PDBe or the AlphaFold DB into models/' : 'a model file in the map\'s frame';
  };
  mi.addEventListener('input', () => { if (chosen && mi.value.trim() !== `job ${n3(chosen.job_id)}` && mi.value.trim() !== chosen.value) chosen = null; drawChips(); sync(); });
  mi.addEventListener('change', () => { drawChips(); sync(); });
  const sync = () => {
    const v = mi.value.trim(), s = sel.value;
    $('#exo-mapfile').hidden = s !== 'file';
    $('#exo-seqrow').hidden = !!v;
    const pdbMap = sel.querySelector('option[value="pdb"]');
    if (pdbMap) pdbMap.disabled = !isPdb(v);
    if (s === 'pdb' && !isPdb(v)) sel.value = sel.options[0] ? sel.options[0].value : '';
    const calc = sel.querySelector('option[value="calc"]');
    if (calc) calc.disabled = !v;
    $('#exo-maphelp').textContent = s === 'file' ? 'An Import a map job links the file (or downloads the EMDB entry with its half maps).'
      : s === 'pdb' ? 'An Import a map job with the PDB entry: its model and the EMDB map it names (with the half maps).'
      : s === 'calc' ? 'No experimental map: a map calculated from the model (Model map, at the resolution above, 3 Å when empty). Geometry fixes work; Q-scores and CC only measure the model against itself.'
      : s ? 'A map of this project.' : '';
  };
  sel.onchange = sync;
  mf.addEventListener('input', sync);
  $('#exo-go').onclick = () => start().catch(e => { $('#exo-err').textContent = e.message || String(e); $('#exo-go').disabled = false; });
  try { models = await api('/api/project/models'); } catch (e) { models = []; }
  let maps = [];
  try { maps = typeof candidatesOf === 'function' ? await candidatesOf('RefineModel', 'map') : []; } catch (e) { maps = []; }
  if (!document.getElementById('exo')) return;
  const jobName = id => { const j = jobs.find(x => x.id === +id); return j ? `${n3(j.id)} · ${(types[j.type] || {}).name || j.type}${j.label ? ' · ' + j.label : ''}` : n3(id); };
  sel.innerHTML = maps.map(c => `<option value="${esc(String(c.id))}">${esc(jobName(c.id))}</option>`).join('')
    + `<option value="file">An EMDB entry or a map file…</option><option value="pdb">The PDB entry's own map (EMDB)</option><option value="calc">None: a map calculated from the model</option>`;
  if (!maps.length) sel.value = 'file';
  if (pre.model) mi.value = pre.model;
  if (pre.map) { if ([...sel.options].some(o => o.value === String(pre.map))) sel.value = String(pre.map); else { sel.value = 'file'; mf.value = pre.map; } }
  drawChips(); sync();
  mi.focus();
}

// the requests, in order (each an ordinary job of the queue); then the page follows them
async function start() {
  const err = $('#exo-err'); err.textContent = '';
  const v = $('#exo-model').value.trim(), s = $('#exo-mapsel').value, mfile = $('#exo-map').value.trim();
  const res = +$('#exo-res').value || 0;
  const chosen = (() => { const m = /^job (\d+)$/.exec(v); return m ? +m[1] : 0; })();
  const steps = [];
  if (!v && (!s || s === 'calc' || s === 'pdb')) throw new Error('Give a model, a map, or both');
  if (s === 'file' && !mfile) throw new Error('Give the EMDB id or the map file');
  $('#exo-go').disabled = true;
  // a model that is already an editing job of this map: Exemplar opens on it now
  const cj = chosen && jobs.find(x => x.id === chosen);
  if (cj && EDIT_JOBS.includes(cj.type) && cj.status === 'finished' && (!s || s === 'calc' || mapOf(cj) === +s || !/^\d+$/.test(s))) {
    openEditor(cj.name);
    return;
  }
  let mapJob = /^\d+$/.test(s) ? +s : 0, modelJob = chosen || 0;
  const importMap = async body => { const r = await api('/api/project/importmap', body); steps.push({label: r.reused ? 'the map (imported before)' : 'importing the map', job: r.name}); return r.id; };
  if (s === 'file') mapJob = await importMap(isEmdb(mfile) ? {emdb_id: mfile, resolution_a: res || undefined, label: 'exemplar'} : {path: mfile, link: true, resolution_a: res || undefined, label: 'exemplar'});
  else if (s === 'pdb') mapJob = await importMap({pdb_id: v.toUpperCase(), resolution_a: res || undefined, label: 'exemplar'});   // (its map; the model: the id below)
  else if (s === 'calc') {
    const st = {resolution_a: res || 3.0, filter: 'gaussian'};
    if (!modelJob) st.model = isId(v) ? v.toUpperCase() : v;
    const r = await newJob('ModelMap', modelJob ? {model_job: modelJob} : {}, st, 'exemplar_model_map');
    steps.push({label: 'the map calculated from the model', job: r.job}); mapJob = jobs.find(x => x.name === r.job) ? jobs.find(x => x.name === r.job).id : await idOf(r.job);
  }
  let target;
  if (!v) {                                               // a map alone: a model built into it first
    const fasta = $('#exo-fasta').value.trim();
    const r = await newJob('ModelFromSequence', {map: mapJob}, Object.assign(fasta ? {fasta} : {}, res ? {resolution_a: res} : {}), 'exemplar_build');
    steps.push({label: 'building a model from the sequence', job: r.job}); target = r.job;
  } else {
    const st = Object.assign({}, SCORE, res ? {resolution_a: res} : {});
    if (!modelJob) st.model = isId(v) ? v.toUpperCase() : v;
    const inputs = {map: mapJob};
    if (modelJob && !st.model) inputs.model_job = modelJob;
    const r = await newJob('RefineModel', inputs, st, 'exemplar');
    steps.push({label: 'scoring the model in the map (not refined)', job: r.job}); target = r.job;
  }
  follow(steps, target);
}

// the user asked for the editor (Open in Exemplar here, and waited for the jobs): it opens at once, not on the job's light
// first screen an address with /exemplar alone shows (dash.js CelerisRoute.open)
function openEditor(name) {
  if (window.CelerisRoute && CelerisRoute.open) CelerisRoute.open(name, 'exemplar-full');
  else location.hash = `#${name.slice(0, 3)}/exemplar-full`;
}
const mapOf = j => { const p = j.params || {}; return +(p.map || 0) || 0; };
async function idOf(name) { await load(); const j = jobs.find(x => x.name === name); if (!j) throw new Error(`job ${name} is not in the list`); return j.id; }
async function newJob(type, inputs, settings, label) {
  return api('/api/project/new', {type, inputs, settings, label, request_id: `exo-${type}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`});
}

// the steps' jobs as they run; Exemplar opens on the target when it has finished
function follow(steps, target) {
  state = {steps, target, t0: performance.now()};
  const draw = () => {
    const el = $('#exo-steps'); if (!el) { clearInterval(state.timer); return; }
    let bad = '';
    el.innerHTML = steps.map((s, k) => {
      const j = jobs.find(x => x.name === s.job), st = j ? j.status : 'queued';
      if (!['queued', 'waiting', 'running', 'finished'].includes(st)) bad = `${s.job}: ${st} - see its log`;   // (failed, stopped, cancelled)
      return `<li class="${st === 'finished' ? 'done' : !['queued', 'waiting', 'running'].includes(st) ? 'bad' : ''}"><span>${k + 1}.</span><span><b>${esc(s.label)}</b> · <a data-j="${esc(s.job)}">job ${esc(s.job.slice(0, 3))}</a> · ${esc(j && typeof keyText === 'function' && st !== 'finished' ? (keyText(j) || st) : st)}</span></li>`;
    }).join('');
    el.querySelectorAll('[data-j]').forEach(a => a.onclick = () => { location.hash = '#' + a.dataset.j.slice(0, 3); });
    if (bad) { $('#exo-err').textContent = bad; clearInterval(state.timer); $('#exo-go').disabled = false; return; }
    const t = jobs.find(x => x.name === target);
    if (t && t.status === 'finished') {
      clearInterval(state.timer);
      openEditor(target);
    }
  };
  draw();
  let n = 0;
  state.timer = setInterval(async () => { if (n++ % 2 === 0) { try { await load(); } catch (e) { /* the next tick */ } } draw(); }, 600);
}

window.CelerisExemplarOpen = {pickerCard, page};
})();
