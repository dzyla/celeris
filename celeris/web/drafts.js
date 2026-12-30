// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// New job forms not queued yet, kept as drafts: a form the user has changed is saved as they go (its type, settings,
// chosen inputs, label, where it runs) in this browser's localStorage, one list per project, and listed in the rail's
// Queue as "Draft: <type> (not queued)" with Open (the form again, every value as left) and Discard. Add to the queue
// removes it. Only new jobs: a queued job's Change settings… edits the job itself. Uses dash.js's globals ($, esc,
// PROJECT, types, icon, jobForm, renderQueue).
(function () {
'use strict';
const MAX = 20;                                   // drafts kept per project (the oldest go)
const css = `.q.qdraft .who { color: var(--ink2); } .q.qdraft .who .qn { font-style: italic; }
  .q.qdraft .qdb { display: flex; gap: 4px; } .q.qdraft .qdb button { padding: 1px 8px; }`;
const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
const key = () => 'celeris-drafts|' + ((typeof PROJECT !== 'undefined' && PROJECT) || '');
function read() {
  try { const d = JSON.parse(localStorage.getItem(key()) || '{}'); return d && typeof d === 'object' && !Array.isArray(d) ? d : {}; }
  catch (e) { return {}; }
}
function write(all) {
  try {
    const ids = Object.keys(all).sort((a, b) => (all[b].t || 0) - (all[a].t || 0));
    ids.slice(MAX).forEach(i => delete all[i]);
    if (ids.length) localStorage.setItem(key(), JSON.stringify(all)); else localStorage.removeItem(key());
  } catch (e) {}
}
const list = () => Object.values(read()).filter(d => d && d.type).sort((a, b) => (b.t || 0) - (a.t || 0));
const tn = t => ((typeof types !== 'undefined' && types[t]) || {}).name || t;
const ago = t => { const s = (Date.now() - t) / 1000; return s < 90 ? 'just now' : s < 5400 ? Math.round(s / 60) + ' min ago' : s < 129600 ? Math.round(s / 3600) + ' h ago' : Math.round(s / 86400) + ' days ago'; };
const redraw = () => { if (typeof renderQueue === 'function') try { renderQueue(); } catch (e) {} };

// the form as it stands, as jobForm's params: settings by name, inputs by name (their references as the form holds
// them: "12", "25:2", "1, 4", "none"), the label, follow, the lane and the GPU sharing
function capture(t, type) {
  const p = {}, g = id => document.getElementById(id);
  (t.settings || []).forEach(f => {
    const el = g('f_' + f.name); if (!el) return;
    if (f.name === 'sym' && !el.dataset.given) return;   // (the inputs' symmetry: found again when the draft opens; kept, it
                                                         // would open as given and one job per class would send it to all)
    if (f.kind === 'bool') p[f.name] = el.checked;
    else if (el.classList.contains('checks')) p[f.name] = [...el.querySelectorAll('input:checked')].map(c => c.value);
    else p[f.name] = f.job_types && f.job_types.length && /^\d+$/.test(el.value) ? +el.value : el.value;   // (a job select: its number)
  });
  (t.inputs || []).forEach(i => {   // (a job the form came with and cannot use: kept, the draft opens refusing it again)
    const el = g('in_' + i.name), o = el && el.selectedOptions && el.selectedOptions[0];
    if (el) p[i.name] = o && o.dataset.refused && o.dataset.ref ? o.dataset.ref : el.value;
  });
  if (g('flabel')) p.__label = g('flabel').value;
  const fw = document.querySelector('#fwsec input[name=fw]:checked');
  if (fw) p.follow = fw.value === '1';
  try { if (typeof runOnValue === 'function') { const l = runOnValue(type); if (l) p.lane = l; } } catch (e) {}
  if (g('f_jpg') && +g('f_jpg').value) p.jobs_per_gpu = +g('f_jpg').value;
  if (g('f_busyok') && g('f_busyok').checked) p.gpu_busy_ok = true;
  return p;
}

let cur = null;                                   // the form shown: {id, t, type, from, touched, form}
// after jobForm has drawn a new job's form: saved once the user changes something in it (a key, a click, a choice in
// the inputs' chooser or the mask editor), then on every change
function attach(t, type, params) {
  const form = document.querySelector('#main .form2');
  if (!form) { cur = null; return; }
  const me = cur = {id: params.__draft || null, t, type, from: params.__from ?? null, touched: !!params.__draft, form};
  let timer = 0;
  const save = () => {
    clearTimeout(timer);
    if (cur !== me || !me.touched || !form.isConnected) return;
    const all = read();
    if (!me.id) me.id = 'd' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
    const p = capture(t, type);
    if (me.from != null) p.__from = me.from;
    all[me.id] = {id: me.id, type, params: p, label: p.__label || '', t: Date.now()};
    write(all); redraw();
  };
  me.flush = save;
  const later = () => { if (cur !== me || !form.isConnected) return; clearTimeout(timer); timer = setTimeout(save, 300); };
  const user = e => { if (e.isTrusted && cur === me) me.touched = true; };
  form.addEventListener('pointerdown', user, true);
  form.addEventListener('keydown', user, true);
  form.addEventListener('input', e => { user(e); later(); });
  form.addEventListener('change', e => { user(e); later(); });
  // a choice made in the inputs' chooser (inputs.js) or a mask made in the editor (maskedit.js): their dialogs lie
  // outside the form and set its fields from code
  const outside = e => {
    if (cur !== me || !form.isConnected) { document.removeEventListener('pointerdown', outside, true); return; }
    if (e.isTrusted && e.target.closest && e.target.closest('#indlg, .me-ov')) me.touched = true;
  };
  document.addEventListener('pointerdown', outside, true);
  if (me.touched) later();
}
// the form's job was queued
function done() {
  if (!cur) return;
  const all = read();
  if (cur.id && all[cur.id]) { delete all[cur.id]; write(all); }
  cur.touched = false; cur.id = null; cur = null;
  redraw();
}
function discard(id) {
  const all = read(); delete all[id]; write(all);
  if (cur && cur.id === id) { cur.id = null; cur.touched = false; }
  redraw();
}
function openDraft(id) {
  const d = read()[id];
  if (!d) return redraw();
  if (typeof types !== 'undefined' && !types[d.type]) { if (typeof tell === 'function') tell(`A draft of ${d.type}: that job type is not known here any more.`); return; }
  if (typeof liveReturn !== 'undefined') liveReturn = null;
  if (typeof liveStream !== 'undefined') liveStream = null;     // (a new job: not a Save of the running Live stream's form)
  jobForm(d.type, Object.assign({}, d.params, {__draft: d.id}));
}
// the rail's Queue rows
function rows(ds) {
  const e = typeof esc === 'function' ? esc : String;
  return ds.map(d => `<div class="q qdraft"><span class="who" data-dopen="${e(d.id)}" title="a new job's form, not queued yet: saved ${e(ago(d.t))} in this browser${d.label ? ' · label ' + e(d.label) : ''}">${typeof icon === 'function' ? icon(d.type) : ''}<span class="qn">Draft: ${e(tn(d.type))}${d.label ? ' · ' + e(d.label) : ''}</span> <span class="muted">(not queued)</span></span>`
    + `<span class="qdb"><button class="quiet" data-dopen="${e(d.id)}" title="the form again, as you left it">Open</button><button class="quiet" data-ddel="${e(d.id)}" title="forget this draft">Discard</button></span></div>`).join('');
}
function wire(box) {
  box.querySelectorAll('[data-dopen]').forEach(b => b.onclick = () => openDraft(b.dataset.dopen));
  box.querySelectorAll('[data-ddel]').forEach(b => b.onclick = async ev => {
    ev.stopPropagation();
    const d = read()[b.dataset.ddel];
    if (d && typeof ask === 'function' && !await ask(`Discard the draft ${tn(d.type)}${d.label ? ' (' + d.label + ')' : ''}? Its settings are not kept.`, {ok: 'Discard', danger: true})) return;
    discard(b.dataset.ddel);
  });
}
window.addEventListener('pagehide', () => { if (cur && cur.flush) cur.flush(); });     // a reload or a closed tab: what was typed last
window.CelerisDrafts = {list, rows, wire, attach, done, discard, open: openDraft, capture};
})();
