// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// settings presets in every job form (jobpresets.py, docs/presets.md), one pattern for every job type: a row of cards at
// the top of the form - Default (the job's defaults), the built-in presets, then yours and this project's, each with its
// one line (jobpresets.when_of) - and Save as preset… / Undo preset / Paste settings under them. A job type with no
// preset shows no cards, only those buttons. Choosing a card writes only the fields it names (highlighted; everything
// else stays as the user left it - presetmerge.js); Default / Undo preset puts back what it changed. The active card is
// marked: chosen, chosen and then changed (· changed), or - on a job's edit form and any form opened with settings -
// the preset the settings match (PresetMerge.status). Your own cards have Rename / Delete. The server remembers the
// last preset used per job type (queued with it) and a fresh form starts from it.
'use strict';
const PSET = {t: null, type: '', list: [], applied: '', fresh: false, layer: {}};

// the cards: built-in ones come with the job type (uimeta presets), yours / this project's once read (presetLoad)
function presetCards() {
  const tt = types[PSET.type] || {};
  const builtin = PSET.loaded ? PSET.list.filter(p => p.scope === 'builtin') : (tt.presets || []).map(p => ({...p, scope: 'builtin'}));
  const own = PSET.list.filter(p => p.scope !== 'builtin');
  return {builtin, own, any: builtin.length + own.length > 0};
}
function presetCardsHtml() {
  const {builtin, own, any} = presetCards();
  if (!any) return '';
  const st = PSET.state || {};
  const card = (p, scope) => {
    const on = st.on === p.name && (scope === 'builtin' || st.scope === scope), how = on ? st.how : '';
    const tag = p.level === 'experimental' ? '<i class="pstag">experimental</i>' : scope === 'user' ? '<i class="pstag">yours</i>' : scope === 'project' ? '<i class="pstag">this project</i>' : '';
    const bad = (p.problems || []).length ? `<span class="err">${p.problems.length} setting${p.problems.length > 1 ? 's' : ''} no longer apply</span>` : '';
    return `<div class="pscard ${on ? 'on ' + how : ''}"><button type="button" class="pschoose" data-p="${esc(p.name)}" data-scope="${scope}" aria-pressed="${on}" title="${esc(p.description || '')}"><b>${esc(p.name)}${how === 'changed' ? ' <span class="psmod">· changed</span>' : how === 'match' ? ' <span class="psmod">· matches</span>' : ''}</b><span class="muted">${esc(p.when || p.description || '')}</span>${tag}${bad}</button>${scope === 'user' || scope === 'project' ? `<span class="psown"><button type="button" class="quiet" data-ren="${esc(p.name)}" data-scope="${scope}">Rename</button><button type="button" class="quiet danger" data-del="${esc(p.name)}" data-scope="${scope}">Delete</button></span>` : ''}</div>`;
  };
  const def = {name: 'Default', when: (types[PSET.type] || {}).default_when || "The job's defaults.", description: 'No preset: what a preset changed goes back to what you had.'};
  return `<div class="pscards" role="group" aria-label="settings presets">${card(def, 'default')}${builtin.map(p => card(p, 'builtin')).join('')}${own.map(p => card(p, p.scope)).join('')}</div>`;
}
function presetBarHtml(type, edit) {
  const tt = types[type] || {};
  return `<section class="psbox ${(tt.presets || []).length ? '' : 'psnone'}" id="psbox" aria-label="settings presets">
    <div id="pscardbox">${(tt.presets || []).length ? presetCardsHtml() : ''}</div>
    <div class="psdesc muted" id="psdesc"></div><div class="psnote" id="psnote"></div>
    <div class="psbar"><button type="button" class="quiet" id="preset0" hidden title="put back what the preset changed">Undo preset</button>
      <button type="button" class="quiet" id="psave" title="keep this form's settings that differ from the defaults under a name">Save as preset…</button>
      <button type="button" class="quiet" id="ppaste" hidden>Paste settings</button></div>
    <div class="psavebox" id="psavebox" hidden>
      <div class="fr"><label for="ps_name">Preset name</label><div><input id="ps_name" placeholder="e.g. Our Krios K3" list="ps_names"><datalist id="ps_names"></datalist>
        <div class="help">The settings that differ from the defaults are kept (not the inputs, nor settings that name jobs). A name of yours is replaced.</div></div></div>
      <div class="fr"><label for="ps_desc">When to use it</label><div><input id="ps_desc" placeholder="one line, e.g. 300 kV, super-resolution, EER"></div></div>
      <div class="fr"><label for="ps_scope">Keep it for</label><div><select id="ps_scope"><option value="user">all my projects</option><option value="project">only this project</option></select></div></div>
      <p class="frun" style="margin-top:10px"><button type="button" class="go" id="ps_ok">Save preset</button><button type="button" class="quiet" id="ps_cancel">Cancel</button><span class="err" id="ps_err"></span></p></div></section>`;
}

// which card is active (PresetMerge.status): the chosen one (changed or not), else the one the settings match, else
// Default when every setting is at its default; drawn again after every change of the form
function presetStatus() {
  const t = PSET.t; if (!t || !$('#psbox')) return;
  const owned = typeof inputOwnedFields === 'function' ? inputOwnedFields(t) : new Set();
  const cur = presetFormSettings(t), defaults = {};
  // (not the settings that name a job of this project - a mask, the surfaces -: a preset never holds them)
  t.settings.forEach(f => { if (!owned.has(f.name) && f.name !== 'gpus' && !(f.job_types || []).length) defaults[f.name] = f.default; });
  const st = PresetMerge.status(PSET.list, PSET.applied, PSET.appliedScope || '', PSET.written || {}, cur, defaults, !!PSET.pasted);
  PSET.state = st;
  const box = $('#pscardbox'), {any} = presetCards();
  $('#psbox').classList.toggle('psnone', !any);
  if (box) { box.innerHTML = presetCardsHtml(); presetWireCards(); }
  const byName = Object.fromEntries(t.settings.map(f => [f.name, f])), lab = n => (byName[n] || {}).label || n;
  const p = st.on === 'Default' ? null : PSET.list.find(x => x.name === st.on && (x.scope === st.scope || !st.scope));
  $('#psdesc').textContent = !any ? '' : st.how === 'pasted' ? `${PSET.pasted}: a one-off preset made from another job.`
    : st.how === 'changed' ? `${st.on}, then changed by you: ${st.changed.map(lab).join(', ')}.`
    : st.how === 'match' ? `These settings match the preset ${st.on}.${p ? ' ' + p.description : ''}`
    : st.how === 'default' ? (PSET.applied ? '' : 'Default: every setting at its default.')
    : st.how === 'custom' ? `Your own settings: ${st.changed.length} ${st.changed.length === 1 ? 'differs' : 'differ'} from the defaults (${st.changed.slice(0, 6).map(lab).join(', ')}${st.changed.length > 6 ? ', …' : ''}).`
    : p ? p.description : '';
  if (st.how === 'match' && st.changed.length) $('#psdesc').textContent += ` Yours besides: ${st.changed.slice(0, 6).map(lab).join(', ')}${st.changed.length > 6 ? ', …' : ''}.`;
}

function presetWireCards() {
  const box = $('#pscardbox'); if (!box) return;
  box.querySelectorAll('.pschoose').forEach(b => b.onclick = () => presetApply(b.dataset.p === 'Default' && b.dataset.scope === 'default' ? '' : b.dataset.p, '', null, b.dataset.scope));
  box.querySelectorAll('[data-del]').forEach(b => b.onclick = async ev => {
    ev.stopPropagation();
    if (!await ask(`Delete your preset "${b.dataset.del}"?`)) return;
    try { await api('/api/project/presets/delete', {type: PSET.type, name: b.dataset.del, scope: b.dataset.scope}); }
    catch (e) { alert(e.message); return; }
    if (PSET.applied === b.dataset.del) { PSET.applied = ''; PSET.layer = {}; $('#preset0').hidden = true; }
    await presetLoad();
  });
  box.querySelectorAll('[data-ren]').forEach(b => b.onclick = async ev => {
    ev.stopPropagation();
    const p = PSET.list.find(x => x.name === b.dataset.ren && x.scope === b.dataset.scope);
    const nn = (prompt('New name of the preset', p.name) || '').trim();
    if (!nn || nn === p.name) return;
    try { await api('/api/project/presets/save', {type: PSET.type, name: nn, old_name: p.name, values: p.values, ask: p.ask, special: p.special, description: p.description, scope: p.scope}); }
    catch (e) { alert(e.message); return; }
    if (PSET.applied === p.name) PSET.applied = nn;
    await presetLoad();
  });
}

// the form's settings as the Add button sends them (strings, booleans, comma lists)
function presetFormSettings(t) {
  const settings = {};
  t.settings.forEach(f => {
    const el = $('#f_' + f.name);
    if (!el) return;
    settings[f.name] = f.kind === 'bool' && el.type !== 'hidden' ? el.checked
      : el.classList.contains('checks') ? [...el.querySelectorAll('input:checked')].map(c => c.value).join(',') : el.value;
  });
  return settings;
}

// settings a preset never writes, even if a saved one names them: those an input stands for (a list of maps, the class
// of a "job:class" choice) - the input cards own them
function presetKeeps(t, f) {
  const owned = typeof inputOwnedFields === 'function' ? inputOwnedFields(t) : new Set();
  return owned.has(f.name);
}

const _blankZero = {Extract: ['particle_a', 'raw_box', 'box_px'], Pick: ['diameter_a'], ManualPick: ['diameter_a']};
function presetSetField(type, f, v) {
  const el = $('#f_' + f.name);
  if (!el) return;
  if (f.kind === 'bool' && el.type === 'hidden') el.value = String(v === true || v === 'true' || v === 1);   // (a setting off the form: read by value)
  else if (f.kind === 'bool') { el.checked = v === true || v === 'true' || v === 1; if (el.nextElementSibling) el.nextElementSibling.textContent = el.checked ? 'on' : 'off'; }
  else if (el.classList.contains('checks')) { const L = (Array.isArray(v) ? v : String(v ?? '').split(',')).map(x => String(x).trim()); el.querySelectorAll('input').forEach(c => c.checked = L.includes(c.value)); }
  else if (el.tagName === 'SELECT') {
    let s = String(v ?? '');
    const mw = s.trim().toLowerCase();                 // (a word the setting stores as a choice, uimeta.MEANS:
    if (f.means && Object.prototype.hasOwnProperty.call(f.means, mw)) s = String(f.means[mw]);   // flip_y "" is no)
    const hc = (f.hidden_choices || []).find(([cv]) => String(cv) === s);   // (a choice off the
    if (hc && ![...el.options].some(o => o.value === s)) el.add(new Option(`${hc[1]} (hidden: ${hc[2]})`, s));   // list)
    if (s && ![...el.options].some(o => o.value === s) && (f.accepts || []).map(x => String(x).toLowerCase()).includes(s.toLowerCase()))
      el.add(new Option(`${s} (as given)`, s));       // (a spelling the job reads but the list does not offer)
    if ([...el.options].some(o => o.value === s)) el.value = s;
  }
  else if (v !== null && typeof v === 'object' && (f.multiline || !Array.isArray(v) || v.some(x => x !== null && typeof x === 'object')))
    el.value = JSON.stringify(v, null, 1);             // (structured: as the form shows it first - SubtomoRefine's rounds)
  else el.value = (_blankZero[type] || []).includes(f.name) && !(+v > 0) ? '' : Array.isArray(v) ? v.join(', ') : (v ?? '');
  el.dispatchEvent(new Event('change', {bubbles: true}));
}
const _same = (a, b) => PresetMerge.same(a, b);

function presetMark(changed, ask) {
  document.querySelectorAll('.form2 .fr.pschg, .form2 .fr.psask').forEach(r => r.classList.remove('pschg', 'psask'));
  changed.forEach(n => { const r = $('#f_' + n) && $('#f_' + n).closest('.fr'); if (r) r.classList.add('pschg'); });
  ask.forEach(n => { const r = $('#f_' + n) && $('#f_' + n).closest('.fr'); if (r) r.classList.add('psask'); });
  if (typeof formReveal === 'function') formReveal([...changed, ...ask]);
}

// the form as the preset layer sees it: every setting (presetFormSettings) and, as "in:<name>", the many inputs a
// preset may add special values to (HeteroRefine's decoys)
function presetFormValues(t) {
  const cur = presetFormSettings(t);
  t.inputs.filter(i => i.many && (i.special || []).length).forEach(i => { const el = $('#in_' + i.name); if (el) cur['in:' + i.name] = String(el.value); });
  return cur;
}

// choose a preset (name '' = none): only the settings its values name are written; every other setting, the inputs,
// the label and where the job runs stay as the user left them. Settings the last preset wrote and this one does not
// go back to what they held before it (their default if the user never set them), unless the user changed them since
// (presetmerge.js, tests/test_preset_merge.py)
// given = pasted settings ({values, label, notes}; workflows.js wirePaste): applied as a layer like a preset's, "Undo paste"
async function presetApply(name, why = '', given = null, scope = '') {
  const t = PSET.t, type = PSET.type;
  let r = {values: {}, special: {}, ask: [], notes: [], problems: []};
  if (given) { r = {values: given.values || {}, special: {}, ask: [], notes: given.notes || [], problems: []}; name = ''; }
  else if (name) {
    const settings = presetFormSettings(t), inputs = typeof inputValues === 'function' ? inputValues(t, {...settings}) : {};
    try { r = await api('/api/project/presets/values', {type, name, scope, inputs, settings}); }   // (scope: the card
                                                                // chosen - a user and a project preset may share a name)
    catch (e) { $('#psnote').innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
    if (t !== PSET.t) return;                                   // another form was opened meanwhile
  }
  const byName = Object.fromEntries(t.settings.map(f => [f.name, f]));
  const cur = presetFormValues(t), values = {}, defaults = {};
  Object.entries(r.values || {}).forEach(([n, v]) => {
    const f = byName[n];
    if (!f || !$('#f_' + n) || presetKeeps(t, f)) return;
    values[n] = v; defaults[n] = f.default;
  });
  const added = Object.entries(r.special || {}).filter(([k]) =>   // e.g. decoy references after the chosen maps
    t.inputs.some(x => x.name === k) && $('#in_' + k) && typeof setMany === 'function');
  added.forEach(([k, add]) => { values['in:' + k] = PresetMerge.withSpecial(PresetMerge.startOf(PSET.layer, cur, 'in:' + k), add).join(', '); });
  const pl = PresetMerge.plan(PSET.layer, cur, values, defaults);
  const symSet = (PSET.layer || {}).set || {};      // the symmetry still the last preset's (plan keeps its base)
  const symUntouched = 'sym' in symSet && PresetMerge.same(cur.sym, symSet.sym);
  Object.entries(pl.writes).forEach(([n, v]) => {
    if (n.startsWith('in:')) {
      const i = t.inputs.find(x => x.name === n.slice(3));
      if (i) setMany(t, i, String(v ?? '').split(/[\s,;]+/).filter(Boolean));
    } else if (byName[n]) {
      presetSetField(type, byName[n], v);
    }
  });
  const fs = $('#f_sym');                      // its mark: the preset's (not replaced by an input's), given back by Undo
  if (fs) {                                    // - also when the value put back was the same and not written
    const was = fs.dataset.given || '', g = PresetMerge.symGiven(was, fs.dataset.givenBefore, pl.mine, pl.restored, symUntouched);
    if (g.given) fs.dataset.given = g.given; else delete fs.dataset.given;
    if (g.before) fs.dataset.givenBefore = g.before; else delete fs.dataset.givenBefore;
    if (g.given !== was) fs.dispatchEvent(new Event('change', {bubbles: true}));   // (a draft saves the new mark)
  }
  const now = presetFormValues(t);
  PSET.layer = {base: pl.base, set: Object.fromEntries(pl.mine.map(n => [n, now[n]]))};
  PSET.written = Object.fromEntries(pl.mine.filter(n => !n.startsWith('in:')).map(n => [n, now[n]]));   // (status: changed since)
  if (type === 'Extract' && $('#f_particle_a')) $('#f_particle_a').dispatchEvent(new Event('input'));   // extractbox.js redraws
  if ($('#f_diameter_a')) $('#f_diameter_a').dispatchEvent(new Event('input'));                         // Pick: its note
  const setting = n => !n.startsWith('in:');
  const changed = pl.mine.filter(setting).filter(n => !_same(now[n], pl.base[n]));
  presetMark(changed, r.ask || []);
  if (typeof fsecAfterPreset === 'function' && t.sections) { fsecAfterPreset(t); formReveal([...changed, ...(r.ask || [])]); }
  PSET.applied = name; PSET.appliedScope = name ? scope || ((PSET.list.find(x => x.name === name) || {}).scope || '') : '';
  PSET.pasted = given ? given.label || 'Pasted settings' : '';
  $('#preset0').hidden = !name && !PSET.pasted;
  $('#preset0').textContent = PSET.pasted ? 'Undo paste' : 'Undo preset';
  presetStatus();
  const lab = n => (byName[n] || {}).label || n, labs = L => L.filter(setting).map(lab).join(', ');
  const back = pl.restored.filter(setting).filter(n => !_same(now[n], cur[n])), kept = pl.kept.filter(setting);
  const lines = [];
  if (why) lines.push(why);
  if (name || given) lines.push(changed.length ? `It set: ${labs(changed)}. Everything else is as you left it.`
    : added.length ? 'Your settings are as you left them.' : 'It changes nothing here: your settings and inputs are as you left them.');
  if (back.length) lines.push(`Back to what you had before the last preset: ${labs(back)}.`);
  pl.restored.filter(n => !setting(n) && !_same(now[n], cur[n])).forEach(n => lines.push(`${n.slice(3)}: the preset's additions taken out again.`));
  if (kept.length) lines.push(`Kept as you changed them: ${labs(kept)}.`);
  if ((r.ask || []).length) lines.push(`Set yourself: ${r.ask.map(lab).join(', ')}.`);
  added.forEach(([k, v]) => lines.push(`Added to ${k}: ${v.join(', ')}.`));
  (r.notes || []).forEach(x => lines.push(x));
  const probs = (r.problems || []).map(x => `<div class="err">Not used: ${esc(x)}</div>`).join('');
  $('#psnote').innerHTML = lines.map(x => `<div>${esc(x)}</div>`).join('') + probs;
}

async function presetLoad() {
  const type = PSET.type, d = await api('/api/project/presets?type=' + encodeURIComponent(type));
  if (type !== PSET.type) return d;                       // another form was opened meanwhile
  PSET.list = d.presets || []; PSET.loaded = true;
  const dl = $('#ps_names');
  if (dl) dl.innerHTML = PSET.list.filter(p => p.scope !== 'builtin').map(p => `<option value="${esc(p.name)}">`).join('');
  presetStatus();                                          // the cards with yours, the active one marked
  return d;
}

// after the form is drawn: presets of the type; a fresh form (no settings given, not editing a job) starts from the
// last preset used for this type
async function wirePresets(t, type, params, edit) {
  if (!$('#psbox')) return;
  Object.assign(PSET, {t, type, list: [], applied: '', appliedScope: '', pasted: '', loaded: false, layer: {}, written: {}, state: null});
  if (window.CelerisWorkflows) CelerisWorkflows.wirePaste(t, type);
  const given = t.settings.some(f => params[f.name] !== undefined);
  PSET.fresh = !edit && !given;
  presetWireCards();
  if (!PSET.wired) {                                 // once per page: the active card follows every change of a form
    PSET.wired = true;
    let tm = null;
    const later = ev => { if (!$('#psbox') || (ev.target && ev.target.closest && ev.target.closest('#psbox'))) return; clearTimeout(tm); tm = setTimeout(presetStatus, 150); };
    document.addEventListener('input', later); document.addEventListener('change', later);
  }
  $('#preset0').onclick = () => presetApply('');
  $('#psave').onclick = () => {
    const box = $('#psavebox'); box.hidden = !box.hidden;
    const mine = PSET.list.find(p => p.name === PSET.applied && p.scope !== 'builtin');
    if (!box.hidden) { $('#ps_name').value = mine ? mine.name : ''; $('#ps_desc').value = mine ? mine.description : ''; $('#ps_scope').value = mine ? mine.scope : 'user'; $('#ps_err').textContent = ''; $('#ps_name').focus(); }
  };
  $('#ps_cancel').onclick = () => { $('#psavebox').hidden = true; };
  $('#ps_ok').onclick = async () => {
    const name = $('#ps_name').value.trim(), scope = $('#ps_scope').value;
    if (!name) { $('#ps_err').textContent = 'Give the preset a name.'; return; }
    if (PSET.list.some(p => p.name.toLowerCase() === name.toLowerCase() && p.scope === scope) && !await ask(`Replace your preset "${name}"?`)) return;
    const settings = presetFormSettings(t), special = {};
    t.inputs.filter(i => i.many && (i.special || []).length).forEach(i => {      // e.g. decoy references
      const el = $('#in_' + i.name), L = el ? String(el.value).split(/[\s,;]+/).filter(x => (i.special || []).includes(x)) : [];
      if (L.length) special[i.name] = L;
    });
    t.inputs.filter(i => i.setting).forEach(i => { delete settings[i.name]; });
    try {
      const r = await api('/api/project/presets/save', {type, name, description: $('#ps_desc').value.trim(), scope, settings, special});
      $('#psavebox').hidden = true;
      await presetLoad();
      PSET.applied = r.preset.name; PSET.appliedScope = scope; PSET.pasted = ''; PSET.layer = {}; PSET.written = Object.fromEntries(Object.keys(r.preset.values || {}).map(n => [n, settings[n]])); $('#preset0').textContent = 'Undo preset'; $('#preset0').hidden = false; presetStatus();
      const n = Object.keys(r.preset.values || {}).length;
      $('#psnote').innerHTML = `<div>Saved "${esc(r.preset.name)}" (${n} setting${n === 1 ? '' : 's'} from the defaults${scope === 'project' ? ', this project only' : ''}).</div>` +
        ((r.left_out || []).length ? `<div class="muted">Not kept (they name jobs of this project): ${esc(r.left_out.join(', '))}.</div>` : '');
    } catch (e) { $('#ps_err').textContent = e.message; }
  };
  let d;
  try { d = await presetLoad(); } catch (e) { $('#psdesc').textContent = 'Presets could not be read: ' + e.message; return; }
  // a suggestion's built-in preset (inputs.js openSuggestion): applied as if chosen, then the suggestion's own values
  // over any the preset names (e.g. a fit band widened for a coarse map)
  if (params.__preset && PSET.list.some(p => p.name === params.__preset && p.scope === 'builtin')) {
    await presetApply(params.__preset, 'The preset of the suggestion this form was opened from.', null, 'builtin');
    if (t !== PSET.t) return;
    const byName = Object.fromEntries(t.settings.map(f => [f.name, f])), now = presetFormValues(t);
    Object.entries(params.__preset_own || {}).forEach(([n, v]) => {
      if (byName[n] && !_same(now[n], v)) presetSetField(type, byName[n], v);
    });
    return;
  }
  // d.last is today's name of the remembered preset (the server resolves a retired name to its replacement, d.last_was)
  if (PSET.fresh && d.last && PSET.list.some(p => p.name === d.last)) {
    await presetApply(d.last, d.last_was ? `The preset you used last, "${d.last_was}", was taken out or renamed: ${d.last} instead.`
      : 'The preset you used last for this job type.');
    if (typeof contextAfterPreset === 'function') contextAfterPreset(type);     // (inputs.js: EMPIAR's values stay)
  }
}
// the preset the job is made with ('' = none), for the Add button
const presetChosen = () => PSET.applied || '';
