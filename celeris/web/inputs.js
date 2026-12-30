// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The job form's inputs (jobinputs.py, docs/job-inputs.md): particles come with their alignments (a refinement or
// classification gives its particles and poses), maps may be one class of a job with classes, some inputs take
// several maps. They are chosen from cards - a snapshot of the map and what the job holds - and the newest
// alignments are filled in when the form opens. Loaded after dash.js (its helpers: $, esc, api, withProject, jobs,
// types, icon, ago).
'use strict';

// an input and the file setting that replaces it: the same pairs as jobinputs.EXCLUSIVE (tests/test_job_fidelity.py)
const FILE_PAIRS = [['map', 'map_path'], ['reference', 'reference_path'], ['reference', 'reference_map'],
  ['template', 'template_file'], ['templates', 'template_file'], ['start', 'start_file']];
// an input and a setting naming a job that replaces it, also in jobinputs.EXCLUSIVE (DeepPick: the network of an
// earlier job instead of good particles to train on; 0 = none)
const JOB_PAIRS = [['positives', 'network']];
const pairFilled = fb => { const v = String((fb && fb.value) || '').trim(); return v !== '' && v !== '0'; };
const CHOSEN_KINDS = ['particles', 'map', 'mask'];  // chosen from cards; poses / plain job inputs: a select
// a plain job input that takes particles or classes (DeepPick's good particles, ClassAverages' classes, Select's
// source ...): cards too, so a selection shows its classes and Selected / Rejected as a particles input does
// (not a picks input: Extract's picks, which also takes alignments to re-centre on, stays a select - extractbox.js
// reads its option groups)
const holdsOf = t => (types[t] || {}).holds || [];
const particleJob = i => i.kind === 'job' && !(i.types || []).some(t => holdsOf(t).includes('picks'))
  && (i.types || []).some(t => holdsOf(t).some(h => h === 'images' || h === 'classes'));
const chosenByCards = i => CHOSEN_KINDS.includes(i.kind) || i.many || particleJob(i);
const snapUrl = ref => withProject('/api/project/snapshot?ref=' + encodeURIComponent(ref) + '&frame=' + v3frame());
const classSnapUrl = id => withProject('/api/project/classpreview?job=' + id);
const maskSnapUrl = (ref, path) => withProject('/api/project/masksnapshot?ref=' + encodeURIComponent(ref) + '&frame=' + v3frame() + (path ? '&path=' + encodeURIComponent(path) : ''));
const jobOf = ref => jobs.find(y => y.id === +String(ref).split(':')[0]);
const holdsMap = x => !!x && ((types[x.type] || {}).holds || []).includes('map');
const tname = t => (types[t] || {}).name || t;
const refTitle = ref => {
  if (ref === 'decoy' || ref === 'lattice') return ref;
  const [id, k] = String(ref).split(':'), x = jobOf(id);
  return `${String(+id).padStart(3, '0')} · ${x ? tname(x.type) : 'job'}${k ? ' · class ' + (+k) : ''}`;
};
// several particle jobs for one input (i.join: jobinputs.joinable): the hidden field holds "12, 15" and the job is
// made on their join (jobinputs.make_join: a ParticleSets job, each particle once). Every job joined must have
// finished and have the box and pixel size of the first one ticked
const refsOf = v => String(v == null ? '' : v).split(/[\s,;]+/).filter(Boolean);
const joined = (i, v) => !!i.join && refsOf(v).length > 1;
const pad3 = id => String(+id).padStart(3, '0');
const limitsOf = i => ({min: i.min_count ?? (i.optional ? 0 : 1),
  max: i.max_count === undefined ? (i.many || i.join ? null : 1) : i.max_count, repeats: !!i.allow_repeats});
// what an input takes, in words: "one map", "two or more maps (a map may repeat)", "one or more particle sets (joined)";
// '' for the common case of one job, where the form's own Choose / Connect already says it
const NOUN = {particles: ['particle set', 'particle sets'], poses: ['alignment', 'alignments'], map: ['map', 'maps'],
  mask: ['mask', 'masks']};
const NUM = ['no', 'one', 'two', 'three', 'four'];
function countText(i) {
  const l = limitsOf(i), [one, more] = NOUN[i.kind] || ['job', 'jobs'];
  if (l.max === 1) return l.min ? '' : 'optional';
  const n = NUM[l.min] || String(l.min);
  return (l.min ? `${n} or more ${more}` : `optional: any number of ${more}`)
    + (i.join ? ' (several are joined)' : l.repeats ? ` (a ${one} may come more than once)` : '');
}
function inputRequirements(i) {
  const c = countText(i);
  return `<div class="inrequirements" id="ireq_${esc(i.name)}">${c ? `<span>${esc(c)}</span>` : ''}
    <span class="instate" id="istate_${esc(i.name)}" role="status"></span></div>`;
}
// Requirements describe connections, not the number of particles or files inside a dataset.
function connectionState(t, i) {
  const el = $('#in_' + i.name), v = el ? el.value.trim() : '', l = limitsOf(i);
  const refs = refsOf(v).filter(r => !['0', 'none'].includes(r)), n = refs.length;
  const alternative = FILE_PAIRS.concat(JOB_PAIRS).find(([a, b]) => a === i.name && pairFilled($('#f_' + b)));
  const auto = !v && i.auto_from_particles && t.inputs.some(p => p.kind === 'particles' && pairFilled($('#in_' + p.name)));
  const [one, more] = NOUN[i.kind] || ['job', 'jobs'];
  let error = l.max !== null && n > l.max ? (l.max === 1 ? `Only one ${one} can be used here.` : `At most ${l.max} ${more}.`)
    : !l.repeats && new Set(refs.map(r => /^\d+(?::\d+)?$/.test(r) ? r.split(':').map(Number).join(':') : r)).size < n ? `A ${one} is in the list twice: remove the repeat.`
    : n < l.min && !auto && !alternative ? (l.min === 1 ? `Choose the ${one}.` : `Choose at least ${NUM[l.min] || l.min} ${more} (${n} so far).`) : '';
  return {error, text: alternative ? 'Using ' + alternative[1].replace(/_/g, ' ') : auto ? 'From particles' : n ? `${n} chosen` : '', n};
}
function refreshRequirements(t) {
  t.inputs.forEach(i => {
    const s = connectionState(t, i), b = $('#istate_' + i.name), row = $('#in_' + i.name)?.closest('.fr');
    if (b) { b.textContent = s.text; b.title = s.error; }
    if (row) { row.classList.toggle('inmissing', !!s.error); row.classList.toggle('inconnected', !s.error && !!s.n); }
  });
}
function inputProblem(t) {
  for (const i of t.inputs) {
    const s = connectionState(t, i);
    if (s.error) return `${i.label || i.name}: ${s.error}`;
  }
  const bad = t.inputs.map(i => $('#inote_' + i.name)).find(el => el && el.classList.contains('bad'));
  return bad ? bad.textContent : '';
}
// why card c cannot be joined with base ('' when it can); each (One job per class): no join is made, so box and pixel
// size need not match (each job is checked on its own: /api/project/resolve each, jobeach.resolve)
function joinWhy(c, base, each = false) {
  if (c.status !== 'finished') return 'not finished: it can be joined once it has finished';
  if (!(c.holds || []).some(h => h === 'images' || h === 'poses')) return 'a 2D classification: join selections of its classes';
  if (base && base.id !== c.id && !each) {
    if (c.box && base.box && +c.box !== +base.box) return `box ${c.box} px, not ${base.box} px as ${pad3(base.id)}: extract with the same box first`;
    if (c.apix && base.apix && Math.abs(c.apix - base.apix) > 1e-4 * base.apix) return `${(+c.apix).toFixed(3)} Å/px, not ${(+base.apix).toFixed(3)} as ${pad3(base.id)}: extract with the same pixel size first`;
  }
  return '';
}
// the form's inputs as the server reads them (lists for several jobs joined)
function formInputs(t) {
  const ins = {};
  t.inputs.forEach(i => { const el = $('#in_' + i.name); if (el && el.value) ins[i.name] = joined(i, el.value) ? refsOf(el.value) : el.value; });
  return ins;
}
const candCache = new Map();                       // type/input -> Promise of the candidate cards (one form)
function candidatesOf(type, name) {
  const k = type + '/' + name;
  if (!candCache.has(k)) candCache.set(k, api(`/api/project/candidates?type=${encodeURIComponent(type)}&input=${encodeURIComponent(name)}`).catch(() => { candCache.delete(k); return []; }));
  return candCache.get(k);
}
// the settings field a "job:class" reference of this input sets (hidden when it is a single class number)
function classFieldOf(t, i) {
  const names = t.settings.map(f => f.name);
  if (!i.classes || i.many) return null;
  if ((i.kind === 'particles' || i.any_particles) && !(i.require || []).includes('poses')) return names.includes('classes') ? 'classes' : null;
  if (i.name === 'reference' && names.includes('reference_class')) return 'reference_class';
  if (names.includes(i.name + '_class')) return i.name + '_class';           // TemplateMatch: template_class
  if (names.includes('cls')) return 'cls';
  if (names.includes('reference_class')) return 'reference_class';
  return null;
}
// the settings rows an input stands for (not shown as settings): the list a many input keeps there, a class number
function inputOwnedFields(t) {
  const out = new Set(), seen = new Set();
  t.inputs.forEach(i => {
    if (i.setting) out.add(i.name);
    const f = chosenByCards(i) ? classFieldOf(t, i) : null;
    if (f && f !== 'classes' && !seen.has(f)) { out.add(f); seen.add(f); }
  });
  return out;
}
// an input's value as the form starts: a "job:class" reference when the job's class number is in its own setting
function initialRef(t, i, params) {
  const v = params[i.name];
  if (i.many) return Array.isArray(v) ? v.map(String) : String(v || '').split(/[\s,;]+/).filter(Boolean);
  if (v == null || v === '' || v === 0) return '';
  const f = classFieldOf(t, i);
  if (String(v).includes(':') || !f || f === 'classes') return String(v);
  const k = +(params[f] || 0);
  return k > 0 ? `${v}:${k}` : String(v);
}

// ---------------------------------------------------------------------------------------------- the form's rows
// the job connection page opened on this one input: every job type it takes, and why others are refused
const feedsLink = (t, i) => t && t.type ? ` <a class="guidelink" href="/docs/job-connections#matrix/${encodeURIComponent(t.type + '.' + i.name)}" target="_blank" rel="noopener" title="every job type this input takes, and why others are refused (job connections)">Which jobs feed this input</a>` : '';
function inputRow(t, i, params, fixed) {
  const id = esc(i.name), lab = `<label for="in_${id}">${esc(i.label || i.name)}${i.optional ? '' : ' *'}</label>`;
  if (i.many) {
    const L = initialRef(t, i, params);
    return `<div class="fr ingroup">${lab}<div>${inputRequirements(i)}<input type="hidden" id="in_${id}" value="${esc(L.join(', '))}">
      <div class="tray" id="tray_${id}"></div>
      <div class="cprow">${fixed ? '' : `<button type="button" class="go" data-add="${id}">Add ${i.kind === 'map' ? 'maps' : 'jobs'}…</button>`}
        ${(i.special || []).map(s => fixed ? '' : `<button type="button" class="quiet" data-special="${esc(s)}" data-in="${id}" title="${s === 'decoy' ? 'a junk class: the first map\'s size and power with its structure scrambled, so particles that fit no structure gather there' : ''}">+ ${esc(s)}</button>`).join('')}</div>
      <div class="help">${esc(i.help || i.doc)}${feedsLink(t, i)}</div></div></div>`;
  }
  if (chosenByCards(i)) {
    return `<div class="fr ingroup">${lab}<div>${inputRequirements(i)}<input type="hidden" id="in_${id}" value="${esc(initialRef(t, i, params))}"${fixed ? ' data-fixed="1"' : ''}${i.join && params.each ? ' data-each="1"' : ''}>
      <div class="insel" id="iv_${id}"></div>
      <div class="innote" id="inote_${id}"></div>
      <div class="help">${esc(i.help || i.doc)}${feedsLink(t, i)}</div></div></div>`;
  }
  return null;                                      // dash.js draws its select
}
// a select's options for a poses input: the particles job's own poses first
function posesOptions(i, ok, pre) {
  return `<option value="" ${pre == null || pre === '' ? 'selected' : ''} data-own="1">from the particles job</option>`
    + (i.optional ? `<option value="none" ${pre === 'none' ? 'selected' : ''}>none: search from the reference map</option>` : '')
    + ok.map(x => `<option value="${x.id}" ${+pre === x.id ? 'selected' : ''}>${x.final ? '★ ' : ''}${String(x.id).padStart(3, '0')} · ${esc(tname(x.type))}${x.label ? ' · ' + esc(x.label) : ''}${x.status !== 'finished' ? ' (' + (['cancelled', 'failed'].includes(x.status) ? (x.status === 'failed' ? 'failed' : 'stopped') + ': what it made so far' : x.status) + ')' : x.key ? ' · ' + esc(x.key) : ''}</option>`).join('');
}

// the chosen job of a single input, as a small card
async function drawSelected(t, i, fixed) {
  const box = $('#iv_' + i.name), inEl = $('#in_' + i.name); if (!box || !inEl) return;
  const ref = inEl.value;
  const btn = fixed ? '' : `<button type="button" data-choose="${esc(i.name)}">${ref ? 'Replace…' : 'Connect…'}</button>${ref && i.join ? `<button type="button" data-append="${esc(i.name)}">Add particles…</button>` : ''}${ref ? ` <button type="button" class="quiet" data-clear="${esc(i.name)}">Clear</button>` : ''}`;
  if (!ref) {
    box.innerHTML = `<div class="insel-empty"><span class="muted">${i.optional ? (i.name === 'reference' ? 'Default: the map of the job the poses come from.' : 'None chosen.') : 'Choose one.'}</span> ${btn}</div>`;
    wireSel(t, i, fixed); return;
  }
  const cards = await candidatesOf(t.type, i.name);
  if (!box.isConnected || inEl.value !== ref) return; // a newer choice or another form owns the display now
  if (joined(i, ref)) {                             // several jobs, joined: a line each; the note below has the total
    const rows = refsOf(ref).map(r => {
      const [id, kk] = r.split(':'), c = cards.find(x => x.id === +id) || {}, x = jobOf(id);
      const cl = kk && c.classes ? c.classes.find(y => y.cls === +kk) : null;
      const meta = [c.box ? `${c.box} px` : '', c.apix ? `${(+c.apix).toFixed(3)} Å/px` : ''].filter(Boolean).join(' · ');
      return `<li><b>${esc(refTitle(r))}</b>${x && x.label ? ` <span class="muted">${esc(x.label)}</span>` : ''}${c.selection ? ` <span class="isel ${esc(c.selection)}">${c.selection === 'rejected' ? '✕ Rejected' : '✓ Selected'}</span>` : ''}
        <div class="muted">${esc([cl ? classText(cl) : c.text || (x ? x.key : ''), meta].filter(Boolean).join(' · '))}</div>
        ${fixed ? '' : `<button type="button" class="quiet" data-remove-ref="${esc(r)}" aria-label="Remove ${esc(refTitle(r))}">Remove</button>`}</li>`;
    }).join('');
    // or one job per reference (jobeach.py, /api/project/new each): Refine3D on five classes = five Refine3D jobs
    const n = refsOf(ref).length, each = inEl.dataset.each === '1', per = refsOf(ref).every(r => r.includes(':')) ? 'class' : 'input';
    const sw = fixed ? '' : `<span class="seg ineach" role="group" aria-label="one job or one job each"><button type="button" data-each="0" class="${each ? '' : 'on'}" aria-pressed="${!each}">Join into one job</button><button type="button" data-each="1" class="${each ? 'on' : ''}" aria-pressed="${each}" title="${n} jobs, each made as if from its ${per} alone (its particles, poses and map), with these settings">One job per ${per}</button></span>`;
    box.innerHTML = `<div class="inpick injoin"><span class="snap none">${icon(each ? t.type : 'ParticleSets')}<span>${each ? `${n} jobs` : 'joined'}</span></span><div class="inpt"><b>${each ? `${n} ${per === 'class' ? 'classes' : 'inputs'}: one ${esc(tname(t.type))} job each` : `${n} jobs joined`}</b> ${sw}
        <ul class="jlist">${rows}</ul></div><div class="inpb">${btn}</div></div>`;
    wireSel(t, i, fixed); return;
  }
  const [jid, k] = ref.split(':');
  const c = cards.find(x => x.id === +jid) || {}, x = jobOf(jid);
  const cl = k && c.classes ? c.classes.find(y => y.cls === +k) : null;
  const meta = c.id ? [c.resolution_a && !cl ? `${(+c.resolution_a).toFixed(2)} Å` : '', c.sym, c.box ? `${c.box} px` : '', c.apix ? `${(+c.apix).toFixed(3)} Å/px` : ''].filter(Boolean).join(' · ') : '';
  const text = [cl ? classText(cl) : c.text || (x ? x.key : ''), meta].filter(Boolean).join(' · ');
  const img = c.class_preview && !cl ? `<img class="snap classes" loading="lazy" src="${classSnapUrl(c.id)}" alt="">` : (i.kind === 'mask' || holdsMap(x)) && (x && x.status === 'finished') ? `<img class="snap" loading="lazy" src="${i.kind === 'mask' ? maskSnapUrl(ref) : snapUrl(ref)}" alt="" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'snap none',textContent:'no map'}))">` : `<span class="snap none">${icon(x ? x.type : '')}</span>`;
  box.innerHTML = `<div class="inpick">${img}<div class="inpt"><b>${esc(refTitle(ref))}</b>${x && x.label ? ` <span class="muted">${esc(x.label)}</span>` : ''}${c.selection ? ` <span class="isel ${esc(c.selection)}">${c.selection === 'rejected' ? '✕ Rejected' : '✓ Selected'}</span>` : ''}
      <div class="muted">${esc(text)}</div></div><div class="inpb">${btn}</div></div>`;
  wireSel(t, i, fixed);
}
function wireSel(t, i, fixed) {
  const box = $('#iv_' + i.name);
  box.querySelectorAll('[data-choose]').forEach(b => b.onclick = () => openChooser(t, i));
  box.querySelectorAll('[data-append]').forEach(b => b.onclick = () => openChooser(t, i, true));
  box.querySelectorAll('[data-remove-ref]').forEach(b => b.onclick = () => setInput(t, i, refsOf($('#in_' + i.name).value).filter(r => r !== b.dataset.removeRef).join(', ')));
  box.querySelectorAll('[data-clear]').forEach(b => b.onclick = () => setInput(t, i, ''));
  box.querySelectorAll('[data-each]').forEach(b => b.onclick = () => {
    const el = $('#in_' + i.name); el.dataset.each = b.dataset.each; drawSelected(t, i, fixed);
    el.dispatchEvent(new Event('change', {bubbles: true}));            // the note: the join, or each job checked
  });
}
// whether the form makes one job per reference of its joined input (the switch above): /api/project/new {each: true}
function eachValue(t) {
  return t.inputs.some(i => { const el = $('#in_' + i.name); return !!(el && el.dataset.each === '1' && joined(i, el.value)); });
}
// the settings a new job is sent with: with one job per class / input, a symmetry not given (typed, chosen, copied
// with the job, a preset's: dataset.given) is left out, so each job takes its own input refinement's (jobeach.plan,
// jobinputs.with_input_symmetry), as the API and MCP do; the field shows one value for all of them
function formSettingsToSend(t, settings) {
  const f = $('#f_sym');
  if (!('sym' in settings) || !f || f.dataset.given || !eachValue(t)) return settings;
  const {sym, ...rest} = settings;
  return rest;
}
function setInput(t, i, ref) {
  const el = $('#in_' + i.name);
  el.value = ref;
  const f = classFieldOf(t, i), k = joined(i, ref) ? '' : String(ref).split(':')[1];
  // the class chosen: shown in the settings; another particles card (a whole job) clears a class left from before (a
  // draft or the last card: a Modes3D kept "4" from a Class3D card after a Refine3D was chosen)
  if (f === 'classes' && $('#f_classes')) $('#f_classes').value = k || '';
  if (t.inputs.some(x => x.kind === 'poses') && i.kind === 'particles' && $('#in_poses') && ref) $('#in_poses').value = '';
  drawSelected(t, i, false);
  el.dispatchEvent(new Event('change', {bubbles: true}));
}
const classText = c => [c.particles != null ? `${(+c.particles).toLocaleString()} particles` : '', c.share != null ? `${(100 * c.share).toFixed(0)} %` : '',
  c.resolution_a ? `${(+c.resolution_a).toFixed(2)} Å` : ''].filter(Boolean).join(' · ');

// the tray of a many input: the maps chosen so far, in order (repeats allowed where the input has special values)
function drawTray(t, i, fixed) {
  const box = $('#tray_' + i.name); if (!box || !$('#in_' + i.name)) return;
  const L = String($('#in_' + i.name).value).split(/[\s,;]+/).filter(Boolean);
  box.innerHTML = L.length ? `<ol>${L.map((r, n) => `<li>${(i.special || []).includes(r) ? `<span class="snap mini none">${esc(r)}</span>` : i.kind !== 'map' ? `<span class="snap mini none">${icon(jobOf(r) ? jobOf(r).type : '')}</span>` : `<img class="snap mini" loading="lazy" src="${snapUrl(r)}" alt="">`}
      <span class="rn">${n + 1}</span><span class="trt"><b>${esc(refTitle(r))}</b>${r === 'decoy' ? ' <span class="muted">junk catcher, from the first map</span>' : ''}</span>
      ${fixed ? '' : `<button type="button" class="quiet rx" data-i="${n}" aria-label="remove">×</button>`}</li>`).join('')}</ol>`
    : `<div class="muted cphint">${i.optional ? 'None yet.' : i.kind === 'map' ? 'None yet: add the maps, one per class.' : 'None yet: add one or more jobs.'}</div>`;
  box.querySelectorAll('.rx').forEach(b => b.onclick = () => { L.splice(+b.dataset.i, 1); setMany(t, i, L); });
}
function setMany(t, i, L) {
  const sp = i.special || [];
  $('#in_' + i.name).value = [...L.filter(r => !sp.includes(r)), ...L.filter(r => sp.includes(r))].join(', ');   // decoys last
  drawTray(t, i, false);
  $('#in_' + i.name).dispatchEvent(new Event('change', {bubbles: true}));
}

// ---------------------------------------------------------------------------------------------- the chooser
function chooserDialog() {
  let d = $('#indlg');
  if (!d) {
    d = document.createElement('dialog'); d.className = 'pdlg indlg'; d.id = 'indlg'; d.setAttribute('aria-labelledby', 'indlgt');
    d.innerHTML = `<div class="pdh"><h2 id="indlgt"></h2><input id="indq" placeholder="Search: number, type, label" aria-label="search the jobs"><button class="quiet" id="indx" aria-label="close">✕</button></div>
      <div class="inchips" id="indc"></div><div class="pdb" id="indb"></div><div class="pdf" id="indf"></div>`;
    document.body.appendChild(d);
    $('#indx').onclick = () => d.close();
  }
  return d;
}
const FILTERS = [['all', 'All'], ['star', '★ Starred'], ['poses', 'With poses'], ['map', 'With a map'], ['classes', 'With classes'], ['images', 'Particles only']];
// a starred job: marked final (★, the job page's menu); the chooser's ★ Starred shows only these
const starred = c => !!(jobOf(c.id) || {}).final;
async function openChooser(t, i, append = false) {
  const d = chooserDialog(), many = !!i.many, sp = i.special || [], repeats = !!i.allow_repeats;
  const el = $('#in_' + i.name);
  let pending = refsOf(el.value);                   // Cancel leaves the form's connections untouched
  const list = () => pending;
  $('#indlgt').textContent = `${many ? 'Add' : 'Choose'} ${String(i.label || i.name).toLowerCase()} · ${t.name || t.type}`;
  $('#indq').value = '';
  $('#indb').innerHTML = '<div class="muted">reading the jobs…</div>';
  if (!d.open) d.showModal();
  const cards = await candidatesOf(t.type, i.name);
  let filt = 'all';
  const kinds = new Set(cards.flatMap(c => c.holds || []).concat(cards.some(c => c.classes) ? ['classes'] : [], cards.some(starred) ? ['star'] : []));
  const chips = FILTERS.filter(([k]) => k === 'all' || kinds.has(k));
  $('#indc').innerHTML = chips.length > 2 || kinds.has('star') ? chips.map(([k, l]) => `<button type="button" class="chip ${k === filt ? 'on' : ''}" data-f="${k}">${l}</button>`).join('') : '';
  const pickedN = ref => list().filter(r => r === ref).length;
  // several particle jobs joined (i.join): ticked cards, the first one's box and pixel size for all of them; a plain
  // click still chooses one job alone, Ctrl- / Shift-click ticks (and any click once one is ticked)
  const join = !many && !!i.join, each = join && el.dataset.each === '1';   // each: One job per class (no join)
  const picked = join && append ? refsOf(el.value) : [];
  const cardOf = ref => cards.find(c => c.id === +String(ref).split(':')[0]);
  const baseCard = () => picked.length ? cardOf(picked[0]) : null;
  let joinMsg = '', joinRes = null, joinSeq = 0;
  const isOn = ref => many ? pickedN(ref) > 0 : join && picked.length ? picked.includes(ref) : el.value === ref;
  const tickHtml = (c, ref) => {
    if (!join) return '';
    const on = picked.includes(ref), why = on ? '' : joinWhy(c, baseCard(), each);
    return `<label class="jtick" title="${esc(why || 'tick several jobs to join their particles (Ctrl-click a card does the same)')}"><input type="checkbox" data-jt="${esc(ref)}" ${on ? 'checked' : ''} ${why ? 'disabled' : ''} aria-label="join ${esc(refTitle(ref))}"> join</label>`;
  };
  const whyHtml = c => {
    const why = join && picked.length && !picked.some(r => cardOf(r) === c) ? joinWhy(c, baseCard(), each) : '';
    return why ? `<div class="jwhy">${esc(why)}</div>` : '';
  };
  const mapOf = c => (c.holds || []).includes('map') && c.status === 'finished';
  const cardHtml = c => {
    const ref = c.ref, n = many ? pickedN(ref) : 0;
    const res = c.resolution_a ? `<span class="ires">${(+c.resolution_a).toFixed(2)} Å</span>` : '';
    const meta = [c.sym, c.box ? `${c.box} px` : '', c.apix ? `${(+c.apix).toFixed(3)} Å/px` : '', c.updated ? ago(c.updated) : ''].filter(Boolean).join(' · ');
    const img = i.kind === 'mask' && c.status === 'finished' ? `<img class="snap" loading="lazy" src="${maskSnapUrl(ref)}" alt="mask of ${esc(c.name)}">`
      : mapOf(c) ? `<img class="snap" loading="lazy" src="${snapUrl(ref)}" alt="map of ${esc(c.name)}" data-info="${esc(ref)}">`
      : c.class_preview ? `<img class="snap classes" loading="lazy" src="${classSnapUrl(c.id)}" alt="classes of ${esc(c.name)}">`
      : `<div class="snap none">${icon(c.type)}<span>${c.status !== 'finished' ? esc(['cancelled', 'failed'].includes(c.status) ? (c.status === 'failed' ? 'failed' : 'stopped') + ': what it made so far' : c.status) : (c.holds || []).includes('images') ? 'particle images' : ''}</span></div>`;
    const side = c.selection ? `<span class="isel ${esc(c.selection)}">${c.selection === 'rejected' ? `✕ Rejected${c.rejected_by ? ' by ' + String(c.rejected_by).padStart(3, '0') : ''}` : '✓ Selected'}</span>` : '';
    const ncl = c.classes && c.classes.length && i.classes ? `<button type="button" class="quiet clsb" data-cls="${c.id}">${c.classes.length} classes ▾</button>` : '';
    const jw = whyHtml(c);
    return `<div class="icard ${isOn(ref) ? 'on' : ''}${jw ? ' jno' : ''} st-${esc(c.status)}" role="button" tabindex="0" data-ref="${esc(ref)}" data-q="${esc(`${c.id} ${String(c.id).padStart(3, '0')} ${c.type} ${tname(c.type)} ${c.label || ''}`.toLowerCase())}" data-h="${esc((c.holds || []).join(' ') + (c.classes ? ' classes' : ''))}">
      ${img}<div class="ich"><b>${starred(c) ? `<span class="istar" title="starred: marked final${esc((jobOf(c.id) || {}).final_note ? ': ' + jobOf(c.id).final_note : '')}">★</span> ` : ''}${String(c.id).padStart(3, '0')} · ${esc(tname(c.type))}</b>${res}${tickHtml(c, ref)}</div>
      ${side}${c.label ? `<div class="ilab">${esc(c.label)}</div>` : ''}
      <div class="itx">${esc(c.text || '')}</div><div class="imeta"><span>${esc(meta)}</span><span class="imask"></span>${n ? `<b class="incount">in the list ${n}×</b>` : ''}</div>${jw}${ncl}</div>`;
  };
  const classCards = c => `<div class="iclasses" data-of="${c.id}">${c.classes.map(k => {
      const ref = `${c.id}:${k.cls}`, n = many ? pickedN(ref) : 0;
      return `<div class="icard cl ${isOn(ref) ? 'on' : ''}" role="button" tabindex="0" data-ref="${ref}">
        <img class="snap" loading="lazy" src="${snapUrl(ref)}" alt="class ${k.cls}"><div class="ich"><b>Class ${k.cls}</b>${k.resolution_a ? `<span class="ires">${(+k.resolution_a).toFixed(2)} Å</span>` : ''}${tickHtml(c, ref)}</div>
        <div class="itx">${esc(classText(k))}</div>${n ? `<div class="imeta"><b class="incount">in the list ${n}×</b></div>` : ''}</div>`; }).join('')}</div>`;
  // ticking: a card that cannot join the first one ticked says why; the server's line (/api/project/resolve: the
  // union counted, poses, box) under the ticked ones
  const toggle = ref => {
    const k = picked.indexOf(ref);
    if (k >= 0) picked.splice(k, 1);
    else {
      const cur = el.value;                         // the job chosen alone so far starts the list
      if (!picked.length && cur && !joined(i, cur) && cur !== ref && cardOf(cur) && !joinWhy(cardOf(cur), null)) picked.push(cur);
      const c = cardOf(ref), why = c ? joinWhy(c, baseCard(), each) : '';
      if (why) { joinMsg = `${refTitle(ref)}: ${why}`; drawFoot(); return; }
      picked.push(ref);
    }
    joinMsg = ''; joinRes = null; draw(); joinCheck();
  };
  const joinCheck = async () => {
    const n = ++joinSeq;
    if (picked.length < 2) { joinRes = null; drawFoot(); return; }
    const settings = $('#f_start') ? {start: $('#f_start').value} : {};
    let r;
    try { r = await api('/api/project/resolve', {type: t.type, inputs: {[i.name]: picked.slice()}, settings, ...(each ? {each: true} : {})}); } catch (e) { r = {[i.name]: e.message, __join: {[i.name]: {ok: false}}}; }
    if (n !== joinSeq || !d.open) return;
    joinRes = {text: r[i.name] || '', ok: !!((r.__each || r.__join || {})[i.name] || {}).ok};
    drawFoot();
  };
  const footJoin = () => `<span class="muted jsum" style="margin-right:auto">${joinMsg ? `<span class="jerr">${esc(joinMsg)}</span> ` : ''}<b>${picked.length} ticked</b>: ${picked.map(r => esc(refTitle(r))).join(' + ')}
      ${picked.length < 2 ? ' · add another dataset to combine particles' : joinRes ? ` · <span class="${joinRes.ok ? '' : 'jerr'}">${esc(joinRes.text)}</span>` : ' · checking compatibility…'}</span>
    <button type="button" class="quiet" id="juntick">Untick all</button><button id="indcancel">Cancel</button>
    <button class="go" id="injoin" ${picked.length > 1 && (!joinRes || !joinRes.ok) ? 'disabled' : ''}>Connect ${picked.length} dataset${picked.length === 1 ? '' : 's'}</button>`;
  function drawFoot() {
    if (!join || view !== 'jobs') return;
    if (!picked.length) {
      $('#indf').innerHTML = `<span class="muted" style="margin-right:auto">${joinMsg ? `<span class="jerr">${esc(joinMsg)}</span> ` : ''}${cards.length} job${cards.length === 1 ? '' : 's'}, newest first. Click one to use it; tick <b>join</b> on several (or Ctrl-click) to join their particles - the same box and pixel size, each particle once. ${i.classes && cards.some(c => c.classes) ? 'Open a job\'s classes to take one class.' : ''}</span><button id="indcancel">Cancel</button>`;
    } else $('#indf').innerHTML = footJoin();
    wireFoot();
  }
  const open = new Set();
  // map inputs: also every map file of the project (the map catalog) and the user's own file, each made an
  // "Import a map" job when it is not what a job reference loads (so it is tracked like every other map)
  const isMap = i.kind === 'map';
  let view = 'jobs', files = null, fkind = 'maps', fres = '';
  const choose = ref => {
    const c0 = cardOf(ref);                         // models built independently: one class, never the whole job
    if (c0 && c0.need_class && !String(ref).includes(':')) {    // (jobinputs.candidates; the server refuses it)
      if (i.classes && (c0.classes || []).length > 1) { open.add(c0.id); draw(); return; }
      alert(c0.need_class); return;
    }
    if (!many) { setInput(t, i, ref); d.close(); return; }
    const c = cardOf(ref);                          // a whole job with several class maps: which class? (the server
    if (i.classes && !String(ref).includes(':') && c && (c.classes || []).length > 1) {   // refuses it at submit)
      open.add(c.id); draw(); return;
    }
    const L = list();
    if (!repeats && L.includes(ref)) L.splice(L.indexOf(ref), 1); else L.push(ref);
    pending = L; draw();
  };
  const importFile = async (body, btn) => {
    if (btn) { btn.disabled = true; btn.textContent = 'importing…'; }
    try {
      const r = await api('/api/project/importmap', body);
      candCache.clear(); await load();
      choose(String(r.id));
    } catch (e) { alert(e.message); if (btn) { btn.disabled = false; btn.textContent = 'Import'; } }
  };
  const MAPKINDS = [['maps', 'Maps (not masks, half maps)'], ['all', 'All kinds'], ['map', 'map'], ['masked', 'masked'], ['sharpened', 'sharpened'],
    ['half1', 'half map 1'], ['half2', 'half map 2'], ['imported', 'imported'], ['composite', 'composite'], ['mask', 'mask'], ['local_resolution', 'local resolution'], ['other', 'other']];
  const drawFiles = async () => {
    if (files === null) {
      $('#indb').innerHTML = '<div class="muted">reading the map catalog…</div>';
      try { files = await api(`/api/project/maps?type=${encodeURIComponent(t.type)}&input=${encodeURIComponent(i.name)}`); } catch (e) { files = []; }
      if (view !== 'files') return;
    }
    const q = $('#indq').value.trim().toLowerCase(), rmax = parseFloat(fres);
    const shown = files.filter(r => (fkind === 'all' || (fkind === 'maps' ? !['mask', 'local_resolution', 'half1', 'half2', 'other'].includes(r.kind) : r.kind === fkind))
      && (!(rmax > 0) || (r.resolution_a && r.resolution_a <= rmax))
      && (!q || `${r.job_id} ${String(r.job_id).padStart(3, '0')} ${r.type} ${tname(r.type)} ${r.label || ''} ${r.file} ${r.kind}`.toLowerCase().includes(q)));
    $('#indb').innerHTML = `<div class="mfilt"><label>Kind <select id="mfk">${MAPKINDS.map(([k, l]) => `<option value="${k}" ${k === fkind ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select></label>
        <label>Resolution better than <input id="mfr" type="number" min="0" step="0.1" value="${esc(fres)}" placeholder="any" style="width:70px"> Å</label>
        <span class="muted">${shown.length} of ${files.length} map files · the search box filters by job and file</span></div>
      ${shown.length ? `<table class="mtab"><thead><tr><th>Job</th><th>Class</th><th>Kind</th><th>File</th><th>Resolution</th><th>Box</th><th>Pixel</th><th>Sym</th><th></th></tr></thead><tbody>
      ${shown.map((r, n) => `<tr class="${r.ref && isOn(r.ref) ? 'on' : ''}" data-n="${files.indexOf(r)}" tabindex="0">
        <td><b>${String(r.job_id).padStart(3, '0')} · ${esc(tname(r.type))}</b>${r.label ? ` <span class="muted">${esc(r.label)}</span>` : ''}</td><td>${r.cls || ''}</td><td>${esc(r.kind.replace('_', ' '))}</td>
        <td class="mfile" title="${esc(r.path)}">${esc(r.file)}</td><td>${r.resolution_a ? (+r.resolution_a).toFixed(2) + ' Å' : ''}</td><td>${r.box}</td><td>${(+r.apix).toFixed(3)} Å</td><td>${esc(r.sym || '')}</td>
        <td>${r.ref ? '<button type="button" class="quiet">Use</button>' : '<button type="button" class="quiet" title="makes an Import a map job of this file (a copy: it stays when its job is deleted)">Import &amp; use</button>'}</td></tr>`).join('')}</tbody></table>`
      : `<div class="muted">No map file matches.</div>`}`;
    $('#mfk').onchange = e => { fkind = e.target.value; drawFiles(); };
    $('#mfr').onchange = e => { fres = e.target.value; drawFiles(); };
    $('#indb').querySelectorAll('tr[data-n]').forEach(tr => {
      const r = files[+tr.dataset.n];
      const act = () => r.ref ? choose(r.ref) : importFile({path: r.path, link: false, label: `${String(r.job_id).padStart(3, '0')}_${r.file.replace(/\.mrc$/, '')}`}, tr.querySelector('button'));
      tr.onclick = act; tr.onkeydown = e => { if (e.key === 'Enter') act(); };
    });
  };
  const drawOwn = () => {
    const row = (k, lab, ph) => `<div class="fr"><label for="own_${k}">${lab}</label><div><div class="pathin" data-upkind="map"><input id="own_${k}" placeholder="${ph}" spellcheck="false"><button type="button" data-ob="${k}">Browse…</button>${uploadButton('map')}</div></div></div>`;
    $('#indb').innerHTML = `<div class="ownmap"><p class="muted">A map file (.mrc, .map, .ccp4) becomes an <b>Import a map</b> job (pixel size from its header), so it is kept in the project's map catalog like every other map. <b>Browse…</b> finds files on the dashboard's machine; <b>Upload…</b> (or a file dropped on a field) copies one from this computer into the project.</p>
      ${row('path', 'Map file *', '/path/to/map.mrc')}${row('half1', 'Half map 1', 'optional')}${row('half2', 'Half map 2', 'optional')}${row('mask', 'Mask', 'optional')}
      <div class="fr"><label for="own_link">Link instead of copy</label><div><input type="checkbox" id="own_link"> <span class="muted">saves disk; the file must stay where it is</span></div></div>
      <div class="cprow"><button type="button" class="go" id="own_go">Import</button></div></div>`;
    $('#indb').querySelectorAll('[data-ob]').forEach(b => b.onclick = () => pathDialog($('#own_' + b.dataset.ob), 'file', '.mrc,.map,.ccp4,.mrc.gz,.map.gz,.ccp4.gz'));
    $('#own_go').onclick = () => {
      const body = {link: $('#own_link').checked};
      ['path', 'half1', 'half2', 'mask'].forEach(k => { const v = $('#own_' + k).value.trim(); if (v) body[k] = v; });
      if (!body.path) { alert('Give the map file.'); return; }
      importFile(body, $('#own_go'));
    };
  };
  const draw = () => {
    if (isMap) {
      $('#indc').querySelectorAll('[data-v]').forEach(b => b.classList.toggle('on', b.dataset.v === view));
      $('#indc').querySelectorAll('.chip[data-f]').forEach(b => { b.hidden = view !== 'jobs'; });
    }
    if (view === 'files') { drawFiles(); $('#indf').innerHTML = `<span class="muted" style="margin-right:auto">Every map file of the project's finished jobs (the map catalog). A file that is not its job's map is imported first.</span><button id="indcancel">Cancel</button>${many ? '<button class="go" id="indok">Done</button>' : ''}`; wireFoot(); return; }
    if (view === 'own') { drawOwn(); $('#indf').innerHTML = '<button id="indcancel">Cancel</button>'; wireFoot(); return; }
    const q = $('#indq').value.trim().toLowerCase();
    const shown = cards.filter(c => (filt === 'all' || (filt === 'star' ? starred(c) : (c.holds || []).includes(filt) || (filt === 'classes' && c.classes)))
      && (!q || `${c.id} ${String(c.id).padStart(3, '0')} ${c.type} ${tname(c.type)} ${c.label || ''} ${starred(c) ? 'starred final ★' : ''}`.toLowerCase().includes(q)));
    const sel = list().map(r => r);
    $('#indb').innerHTML = shown.length ? `<div class="igrid">${shown.map(c => cardHtml(c) + (open.has(c.id) ? classCards(c) : '')).join('')}</div>`
      : `<div class="muted">No job can be this input yet${q ? ' (or none matches the search)' : ''}.</div>`;
    $('#indf').innerHTML = many
      ? `<span class="muted" style="margin-right:auto">${countText(i) ? esc(countText(i)) + ' · ' : ''}${sel.length} chosen${sel.length ? ': ' + sel.map(refTitle).map(esc).join(', ') : '. Click maps to add them; a job with classes opens them, to add one class.'}</span>
         ${sp.map(s => `<button type="button" class="quiet" data-sp="${esc(s)}">+ ${esc(s)}</button>`).join('')}<button id="indcancel">Cancel</button><button class="go" id="indok">Done</button>`
      : `<span class="muted" style="margin-right:auto">${cards.length} job${cards.length === 1 ? '' : 's'}, newest first. ${i.classes && cards.some(c => c.classes) ? 'Open a job\'s classes to take one class.' : ''}</span><button id="indcancel">Cancel</button>`;
    $('#indb').querySelectorAll('.icard').forEach(b => {
      const act = e => {
        if (e && (e.target.closest('.clsb') || e.target.closest('.jtick'))) return;
        if (join && (picked.length || (e && (e.ctrlKey || e.metaKey || e.shiftKey)))) { toggle(b.dataset.ref); return; }
        choose(b.dataset.ref);
      };
      b.onclick = act; b.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act(e); } };
    });
    $('#indb').querySelectorAll('input[data-jt]').forEach(x => {
      x.onclick = e => e.stopPropagation();
      x.onchange = () => toggle(x.dataset.jt);
    });
    if (join) drawFoot();
    $('#indb').querySelectorAll('.clsb').forEach(b => b.onclick = e => { e.stopPropagation(); const id = +b.dataset.cls; open.has(id) ? open.delete(id) : open.add(id); draw(); });
    $('#indb').querySelectorAll('img[data-info]').forEach(im => im.addEventListener('load', async () => {      // mask, file
      try {
        const m = await api('/api/project/mapinfo?ref=' + encodeURIComponent(im.dataset.info) + '&frame=' + v3frame());
        const s = im.closest('.icard').querySelector('.imask'); if (s) s.textContent = m.mask ? ' · mask' : '';
        im.title = `${m.path || m.file} · ${m.box} px · ${(+m.apix).toFixed(3)} Å/px`;
      } catch (e) {}
    }, {once: true}));
    $('#indb').querySelectorAll('img.snap').forEach(im => im.onerror = () => { const s = document.createElement('div'); s.className = 'snap none'; s.textContent = im.classList.contains('classes') ? 'particle images' : 'no map file'; im.replaceWith(s); });
    wireFoot();
  };
  function wireFoot() {
    if ($('#indok')) $('#indok').onclick = () => { if (many) setMany(t, i, pending); d.close(); };
    if ($('#indcancel')) $('#indcancel').onclick = () => d.close();
    if ($('#juntick')) $('#juntick').onclick = () => { picked.length = 0; joinMsg = ''; joinRes = null; draw(); };
    if ($('#injoin')) $('#injoin').onclick = () => { if (picked.length === 1 || picked.length > 1 && joinRes?.ok) { setInput(t, i, picked.join(', ')); d.close(); } };
    $('#indf').querySelectorAll('[data-sp]').forEach(b => b.onclick = () => { pending = [...list(), b.dataset.sp]; draw(); });
  }
  if (isMap) {
    $('#indc').innerHTML = `<span class="vsw" role="group" aria-label="what to choose from"><button type="button" class="chip on" data-v="jobs">Jobs</button><button type="button" class="chip" data-v="files">All map files</button><button type="button" class="chip" data-v="own">Own map file…</button></span>` + $('#indc').innerHTML;
    $('#indc').querySelectorAll('[data-v]').forEach(b => b.onclick = () => { view = b.dataset.v; draw(); });
  }
  $('#indc').querySelectorAll('.chip[data-f]').forEach(b => b.onclick = () => { filt = b.dataset.f; $('#indc').querySelectorAll('.chip[data-f]').forEach(x => x.classList.toggle('on', x === b)); draw(); });
  $('#indq').oninput = draw;
  draw();
  if (join && picked.length > 1) joinCheck();
  $('#indq').focus();
}

// ---------------------------------------------------------------------------------------------- mask settings
// A setting that takes a mask (a keyword, a job number or a path): the field stays, with Make one… (maskedit.js) and
// Browse…; Choose… picks from the project's masks as cards, and the mask chosen is shown under the field.
function maskChoosers(t) {
  let all = null;
  const list = async () => { if (!all) all = await api('/api/project/masks').catch(() => []); return all; };
  const title = m => `${String(m.job_id).padStart(3, '0')} · ${tname(m.type)}${m.cls ? ' · class ' + m.cls : ''}`;
  const meta = m => [m.file === 'mask.mrc' ? '' : m.file, m.sym, m.box ? `${m.box} px` : '', m.apix ? `${(+m.apix).toFixed(3)} Å/px` : '', m.status !== 'finished' ? m.status : ''].filter(Boolean).join(' · ');
  const pic = m => m.status === 'finished' ? `<img class="snap" loading="lazy" src="${maskSnapUrl(m.job_id, m.path)}" alt="mask of ${esc(m.job)}">` : `<span class="snap none">${icon(m.type)}</span>`;
  (t.settings || []).filter(f => (f.job_types || []).includes('MaskCreate')).forEach(f => {
    const el = $('#f_' + f.name); if (!el) return;
    if (f.kind === 'str') {
      const row = el.closest('.fr');
      row.classList.add('ingroup');
      const req = document.createElement('div'); req.className = 'inrequirements';
      req.innerHTML = '<span class="instate" role="status"></span>';
      row.querySelector(':scope > div').prepend(req);
      const state = () => {
        const v = String(el.value).trim().toLowerCase();
        req.querySelector('.instate').textContent = ({'': 'Default', '0': 'None', none: 'None', auto: 'Automatic mask',
          refine: 'From input map', sphere: 'Spherical mask'})[v] || 'Mask chosen';
      };
      el.addEventListener('input', state); el.addEventListener('change', state); state();
    }
    const shown = document.createElement('div');
    shown.className = 'insel'; shown.style.marginTop = '6px';
    (el.closest('.pathin') || el).insertAdjacentElement('afterend', shown);
    const draw = async () => {
      const v = String(el.value).trim();
      if (!/^\d+$/.test(v) && !/\.mrc$/i.test(v)) { shown.innerHTML = ''; return; }
      const ms = await list(), m = ms.find(x => x.value === v || x.path === v);
      if (String(el.value).trim() !== v || !shown.isConnected) return;
      shown.innerHTML = m ? `<div class="inpick">${pic(m)}<div class="inpt"><b>${esc(title(m))}</b>${m.label ? ` <span class="muted">${esc(m.label)}</span>` : ''}<div class="muted">${esc(meta(m))}</div></div></div>` : '';
    };
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'me-choose'; b.textContent = 'Choose…'; b.dataset.maskchoose = f.name;
    b.title = 'choose from the masks of this project';
    el.insertAdjacentElement('afterend', b);
    b.onclick = async () => {
      all = null;
      const d = chooserDialog();
      $('#indlgt').textContent = `Choose ${String(f.label || f.name).toLowerCase()} · ${t.name || t.type}`;
      $('#indq').value = ''; $('#indc').innerHTML = '';
      $('#indb').innerHTML = '<div class="muted">reading the masks…</div>';
      $('#indf').innerHTML = '<button id="indcancel">Cancel</button>';
      $('#indcancel').onclick = () => d.close();
      if (!d.open) d.showModal();
      const ms = await list();
      const pick = v => {
        if (el.tagName === 'SELECT' && ![...el.options].some(o => o.value === v)) el.add(new Option(v, v));
        el.value = v;
        el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
        d.close();
      };
      const drawCards = () => {
        const q = $('#indq').value.trim().toLowerCase(), cur = String(el.value).trim();
        const show = ms.filter(m => !q || `${m.job_id} ${String(m.job_id).padStart(3, '0')} ${m.type} ${tname(m.type)} ${m.label || ''} ${m.file}`.toLowerCase().includes(q));
        $('#indb').innerHTML = show.length ? `<div class="igrid">${show.map(m => `<div class="icard ${m.value === cur || m.path === cur ? 'on' : ''}" role="button" tabindex="0" data-v="${esc(m.value)}">${pic(m).replace('<span class="snap none">', '<div class="snap none">').replace(/<\/span>$/, '</div>')}
            <div class="ich"><b>${esc(title(m))}</b></div>${m.label ? `<div class="ilab">${esc(m.label)}</div>` : ''}<div class="imeta"><span>${esc(meta(m))}</span></div></div>`).join('')}</div>`
          : `<div class="muted">${ms.length ? 'No mask matches the search.' : 'No masks in this project yet: Make one… or Browse… for a file.'}</div>`;
        $('#indb').querySelectorAll('.icard').forEach(c => {
          c.onclick = () => pick(c.dataset.v);
          c.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(c.dataset.v); } };
        });
      };
      $('#indq').oninput = drawCards;
      drawCards();
      $('#indq').focus();
    };
    el.addEventListener('input', () => { all = null; draw(); });
    el.addEventListener('change', () => { all = null; draw(); });
    draw();
  });
}

// ---------------------------------------------------------------------------------------------- model settings
// A setting that takes an atomic model (PATHFIELDS 'model': a PDB / AlphaFold id or a .pdb / .cif path): the field
// stays (typing an id, Browse…, Upload…, "from sample"), with Choose… listing the project's models
// (/api/project/models, modelcatalog.py: the models jobs made, models/, files earlier jobs used) and the model chosen
// shown under the field as a card. Nothing is filled in by itself: an empty field shows the newest few, one click away.
// A job's model on a form with a model-job input (RefineModel, ModelValidate, ModelMap, ModelMorph) is chosen as that
// input (the fit's mirrored map comes with it) and the field is emptied; any other model empties that input.
const MODEL_QUICK = 5;
function modelChoosers(t) {
  let all = null;
  const list = async (fresh) => { if (!all || fresh) all = await api('/api/project/models').catch(() => []); return all; };
  const n3 = id => String(id).padStart(3, '0');
  const idName = m => m.pdb_id ? (/^AF-/.test(m.pdb_id) ? m.pdb_id : 'PDB ' + m.pdb_id) : '';
  const title = m => m.job_id ? `${n3(m.job_id)} · ${tname(m.type)}` : idName(m) || m.file;
  const whence = m => m.job_id ? [m.label, m.file].filter(Boolean).join(' · ') : m.source === 'models' ? `models/${m.file}` : m.path;
  const meta = m => [m.atoms ? `${(+m.atoms).toLocaleString()} atoms` : '', m.chains ? `${m.chains} chain${m.chains === 1 ? '' : 's'}` : '', m.key,
    m.map_job ? `in map ${n3(m.map_job)}` : '', m.bytes ? `${(m.bytes / 1e6).toFixed(1)} MB` : '',
    m.used_by && m.used_by.length ? `used by ${m.used_by.length} job${m.used_by.length === 1 ? '' : 's'}` : '', m.t ? ago(m.t) : ''].filter(Boolean).join(' · ');
  const srcName = m => m.source === 'job' ? 'made by a job' : m.source === 'models' ? "the project's models/ folder" : 'used by an earlier job';
  (t.settings || []).filter(f => PATHFIELDS[f.name] === 'model').forEach(f => {
    const el = $('#f_' + f.name); if (!el || el.dataset.mdc) return;
    el.dataset.mdc = '1';
    const fileOnly = f.name === 'start_file', modelInput = fileOnly ? 'start' : 'model_job';
    const modelSpec = (t.inputs || []).find(i => i.name === modelInput);
    const mjEl = () => modelSpec ? $('#in_' + modelInput) : null;
    const fire = x => { x.dispatchEvent(new Event('input', {bubbles: true})); x.dispatchEvent(new Event('change', {bubbles: true})); };
    const takes = (sel, id) => sel && !sel.disabled && [...sel.options].some(o => o.value === String(id));   // (inputs of an edited job stay)
    const fileExts = BROWSE_EXT.start_file.split(',');
    const models = async fresh => {
      const ms = await list(fresh);
      if (!fileOnly) return ms;
      const mj = mjEl();
      return ms.flatMap(m => {
        if (m.job_id) return takes(mj, m.job_id) ? [m] : [];
        const path = m.path || m.value || '';
        return fileExts.some(ext => path.toLowerCase().endsWith(ext)) ? [{...m, value: path}] : [];
      });
    };
    const pick = m => {
      const mj = mjEl();
      if (fileOnly && (!el.isConnected || (m.job_id && !takes(mj, m.job_id)))) return;
      if (m.job_id && takes(mj, m.job_id)) {          // the job itself as the model input
        el.value = ''; fire(el); mj.value = String(m.job_id); fire(mj);
      } else {
        el.value = m.value; fire(el);
        if (mj && mj.value && takes(mj, '')) { mj.value = ''; fire(mj); }
      }
      draw();
    };
    const pathin = el.closest('.pathin') || el;
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = 'Choose…'; b.dataset.modelchoose = f.name;
    b.title = "choose from this project's models: the ones jobs made, models/, and files earlier jobs used";
    el.insertAdjacentElement('afterend', b);
    const shown = document.createElement('div');
    shown.className = 'insel mdsel'; shown.style.marginTop = '6px';
    pathin.insertAdjacentElement('afterend', shown);
    const card = (m, head, sub, extra) => `<div class="inpick"><span class="snap none mdico">${icon(m && m.type ? m.type : 'FitModel')}</span>
      <div class="inpt"><b>${esc(head)}</b>${sub ? ` <span class="muted">${esc(sub)}</span>` : ''}<div class="muted">${esc(extra || '')}</div></div>
      <div class="inpb"><button type="button" data-mdchange>Change…</button> <button type="button" class="quiet" data-mdclear>Clear</button></div></div>`;
    async function draw() {
      const v = String(el.value).trim(), mj = mjEl(), mv = mj && mj.value ? +mj.value : 0;
      const ms = await models();
      if (!shown.isConnected || String(el.value).trim() !== v) return;
      let html;
      if (v) {
        const m = ms.find(x => x.value === v || x.path === v || (x.pdb_id && x.pdb_id === v.toUpperCase()));
        html = m ? card(m, title(m), whence(m), meta(m))
          : !fileOnly && (/^[0-9][A-Za-z0-9]{3}$/.test(v) || /^pdb_/i.test(v)) ? card(null, 'PDB ' + v.toUpperCase(), '', 'downloaded from the RCSB / PDBe into models/ when the job runs')
          : !fileOnly && /^AF-/i.test(v) ? card(null, v.toUpperCase(), '', 'downloaded from the AlphaFold DB into models/ when the job runs')
          : card(null, v.split('/').pop(), '', v.includes('/') ? v : '');
      } else if (mv) {
        const m = ms.find(x => x.job_id === mv), x = jobOf(mv);
        html = card(m || x, m ? title(m) : refTitle(String(mv)), `the ${String(modelSpec.label || 'model job').toLowerCase()} input above`, m ? [m.label, meta(m)].filter(Boolean).join(' · ') : (x && x.label) || '');
      } else {
        const q = ms.slice(0, MODEL_QUICK);
        html = `<div class="insel-empty mdquick"><span class="muted">${ms.length ? 'No model chosen. In this project:' : fileOnly ? 'Browse… or Upload… a model file.' : 'No model chosen, and none in this project yet: type a PDB id, Browse… or Upload… a file.'}</span>
          ${q.map((m, n) => `<button type="button" class="quiet mdq" data-mdq="${n}" title="${esc([whence(m), meta(m)].filter(Boolean).join(' · '))}">${esc(title(m))}${m.job_id && m.label ? ` <span class="muted">${esc(m.label)}</span>` : ''}</button>`).join('')}
          ${ms.length > q.length ? `<button type="button" data-mdchange>All ${ms.length}…</button>` : ''}</div>`;
      }
      shown.innerHTML = html;
      shown.querySelectorAll('[data-mdq]').forEach(x => x.onclick = () => pick(ms[+x.dataset.mdq]));
      shown.querySelectorAll('[data-mdchange]').forEach(x => x.onclick = choose);
      shown.querySelectorAll('[data-mdclear]').forEach(x => x.onclick = () => {
        el.value = ''; fire(el);
        if (mj && mj.value && takes(mj, '')) { mj.value = ''; fire(mj); }
        draw();
      });
    }
    async function choose() {
      const d = chooserDialog();
      $('#indlgt').textContent = `Choose ${String(f.label || f.name).toLowerCase()} · ${t.name || t.type}`;
      $('#indq').value = ''; $('#indq').placeholder = 'Search: job number, type, label, file';
      $('#indb').innerHTML = '<div class="muted">reading the models…</div>';
      $('#indf').innerHTML = '<button id="indcancel">Cancel</button>';
      $('#indcancel').onclick = () => d.close();
      if (!d.open) d.showModal();
      d.addEventListener('close', () => { $('#indq').placeholder = 'Search: number, type, label'; }, {once: true});
      const ms = await models(true);
      let src = 'all';
      const CH = [['all', 'All'], ['job', 'Made by jobs'], ['models', 'models/ folder'], ['file', 'Used before']].filter(([k]) => k === 'all' || ms.some(m => m.source === k));
      $('#indc').innerHTML = CH.length > 2 ? CH.map(([k, l]) => `<button type="button" class="chip ${k === src ? 'on' : ''}" data-mf="${k}">${l}</button>`).join('') : '';
      $('#indc').querySelectorAll('[data-mf]').forEach(c => c.onclick = () => { src = c.dataset.mf; $('#indc').querySelectorAll('[data-mf]').forEach(x => x.classList.toggle('on', x === c)); rows(); });
      const curV = () => String(el.value).trim(), curJ = () => { const mj = mjEl(); return !curV() && mj && mj.value ? +mj.value : 0; };
      const isOn = m => (curV() && (m.value === curV() || m.path === curV())) || (m.job_id && m.job_id === curJ());
      const done = m => { d.close(); pick(m); };
      function rows() {
        const q = $('#indq').value.trim().toLowerCase();
        const show = ms.filter(m => (src === 'all' || m.source === src) && (!q || `${m.job_id || ''} ${m.job_id ? n3(m.job_id) : ''} ${m.type || ''} ${m.type ? tname(m.type) : ''} ${m.label || ''} ${m.file} ${m.path} ${m.pdb_id || ''}`.toLowerCase().includes(q)));
        $('#indb').innerHTML = show.length ? `<table class="mtab mdtab"><thead><tr><th>Model</th><th>From</th><th>Contents</th><th>Fit</th><th>Used by</th><th>When</th><th></th></tr></thead><tbody>
          ${show.map(m => `<tr class="${isOn(m) ? 'on' : ''}" data-n="${ms.indexOf(m)}" tabindex="0">
            <td><b>${esc(title(m))}</b>${m.job_id && m.label ? ` <span class="muted">${esc(m.label)}</span>` : ''}<div class="mfile muted" title="${esc(m.path)}">${esc(m.job_id ? m.file : m.source === 'models' ? 'models/' + m.file : m.path)}</div></td>
            <td class="muted">${esc(srcName(m))}${m.map_job ? `<div>in map ${n3(m.map_job)}</div>` : ''}</td>
            <td>${esc([m.atoms ? `${(+m.atoms).toLocaleString()} atoms` : '', m.chains ? `${m.chains} ch` : ''].filter(Boolean).join(' · ') || (m.bytes ? `${(m.bytes / 1e6).toFixed(1)} MB` : ''))}</td>
            <td>${esc(m.key || '')}</td>
            <td class="muted" title="${esc((m.used_by || []).map(n3).join(', '))}">${m.used_by && m.used_by.length ? esc(m.used_by.slice(0, 3).map(n3).join(', ') + (m.used_by.length > 3 ? ` +${m.used_by.length - 3}` : '')) : ''}</td>
            <td class="muted">${m.t ? esc(ago(m.t)) : ''}</td><td><button type="button" class="quiet">Use</button></td></tr>`).join('')}</tbody></table>`
          : `<div class="muted">${ms.length ? 'No model matches.' : fileOnly ? 'Browse… or Upload… a model file.' : 'No models in this project yet: type a PDB id below, Browse… or Upload… a file.'}</div>`;
        $('#indb').querySelectorAll('tr[data-n]').forEach(tr => {
          const m = ms[+tr.dataset.n];
          tr.onclick = () => done(m); tr.onkeydown = e => { if (e.key === 'Enter') done(m); };
        });
      }
      $('#indf').innerHTML = `${fileOnly ? '' : '<span class="mdid"><input id="mdid" placeholder="PDB id, e.g. 6CVM, or AF-P00722-F1" aria-label="a PDB or AlphaFold DB id" spellcheck="false"><button type="button" id="mdidgo">Use id</button></span>'}
        <span class="muted" style="margin-right:auto">${ms.length} model${ms.length === 1 ? '' : 's'}, newest first</span>
        <button type="button" id="mdbrowse">Browse…</button><button type="button" id="mdupload" title="copy a .pdb / .cif file from this computer into the project (models/)">Upload…</button><button id="indcancel">Cancel</button>`;
      $('#indcancel').onclick = () => d.close();
      if (!fileOnly) {
        const useId = () => { const v = $('#mdid').value.trim(); if (!v) return; d.close(); pick({value: /^af-/i.test(v) || /^\d[a-z0-9]{3}$/i.test(v) ? v.toUpperCase() : v}); };
        $('#mdidgo').onclick = useId; $('#mdid').onkeydown = e => { if (e.key === 'Enter') useId(); };
      }
      $('#mdbrowse').onclick = () => { d.close(); pathDialog(el, 'file', BROWSE_EXT.model, fileOnly); };
      $('#mdupload').onclick = () => { d.close(); uploadModel(el, b); };
      $('#indq').oninput = rows;
      rows();
      $('#indq').focus();
    }
    b.onclick = choose;
    el.addEventListener('change', () => { all = null; draw(); });
    let typing = null;
    el.addEventListener('input', () => { clearTimeout(typing); typing = setTimeout(draw, 250); });
    const mj = mjEl(); if (mj) mj.addEventListener('change', draw);
    draw();
  });
}

// ---------------------------------------------------------------------------------------------- wiring a form
// the selects of poses and plain job inputs list jobs by type: prune them to the jobs the input takes (the server's
// candidates = jobinputs.input_refusal, make's own rule), so what the form offers is what can be made. A job the form
// was opened with (a copy's or an edit's input, params) that the input cannot take is not replaced by the next job in
// the list: nothing is chosen, and the select says so (a TomoExtract copied from a Select it refuses took the TomoPick
// behind it, every particle, unseen)
function pruneSelects(t, params = {}) {
  t.inputs.filter(i => !chosenByCards(i)).forEach(i => {
    const el = $('#in_' + i.name);
    if (!el || el.tagName !== 'SELECT') return;
    candidatesOf(t.type, i.name).then(cs => {
      if (!el.isConnected) return;
      const ok = new Set(cs.map(c => String(c.id))), was = el.value;
      [...el.querySelectorAll('option')].forEach(o => { if (o.value && o.value !== 'none' && !ok.has(o.value)) o.remove(); });
      el.querySelectorAll('optgroup').forEach(g => { if (!g.querySelector('option')) g.remove(); });
      if (!el.querySelector('option')) el.innerHTML = '<option value="">no such job yet</option>';
      const given = params[i.name] != null && was !== '' && +String(params[i.name]).split(':')[0] === +String(was).split(':')[0];
      const keeps = typeof liveStream !== 'undefined' && liveStream;   // (a running Live stream's Save keeps its inputs)
      if (was && el.value !== was && given && i.kind !== 'poses' && !keeps) {   // (poses: '' is "from the particles job")
        el.insertAdjacentHTML('afterbegin', `<option value="" data-refused="1" data-ref="${esc(was)}">${esc(refTitle(was))} cannot be used here: choose another job</option>`);
        el.value = '';
      }
      if (el.value !== was) el.dispatchEvent(new Event('change', {bubbles: true}));
    });
  });
}
// after dash.js has drawn the form: the chosen inputs' cards, the trays, the poses select's own-poses label, the
// plain line per particles input ("41,000 particles · poses from Refine3D 051 (2.88 Å)"), and for a new job the
// newest alignments filled in (params.__from: the job the form was opened from)
function wireInputs(t, params, edit, fixed) {
  candCache.clear();
  t.inputs.forEach(i => {
    const el = $('#in_' + i.name);
    if (el) el.addEventListener('change', () => refreshRequirements(t));
  });
  FILE_PAIRS.concat(JOB_PAIRS).forEach(([, b]) => {
    const el = $('#f_' + b);
    if (el) { el.addEventListener('input', () => refreshRequirements(t)); el.addEventListener('change', () => refreshRequirements(t)); }
  });
  refreshRequirements(t);
  t.inputs.forEach(i => {
    if (i.many) {
      drawTray(t, i, fixed);
      document.querySelectorAll(`[data-add="${i.name}"]`).forEach(b => b.onclick = () => openChooser(t, i));
      document.querySelectorAll(`[data-special][data-in="${i.name}"]`).forEach(b => b.onclick = () => {
        setMany(t, i, [...String($('#in_' + i.name).value).split(/[\s,;]+/).filter(Boolean), b.dataset.special]); });
    } else if (chosenByCards(i)) drawSelected(t, i, fixed);
  });
  t.inputs.filter(i => i.kind === 'mask' && !i.many).forEach(i => {
    const el = $('#in_' + i.name); if (!el) return;
    el.addEventListener('change', () => { candCache.delete(t.type + '/' + i.name); drawSelected(t, i, fixed); });   // Make one… fills it
    // Focus masks are chosen explicitly: the newest mask may belong to a different map or region.
  });
  // a plain job input shown as cards starts on the newest job it takes, as its select did (a selection's rejected
  // particles only when chosen by hand)
  t.inputs.filter(i => particleJob(i) && !i.many).forEach(i => {
    const el = $('#in_' + i.name);
    const other = FILE_PAIRS.concat(JOB_PAIRS).find(([x]) => x === i.name);       // (a setting that replaces it, filled: none)
    if (el && !el.value && !edit && !fixed && params[i.name] == null && !(other && pairFilled($('#f_' + other[1]))))
      candidatesOf(t.type, i.name).then(cs => { const c = cs.find(x => x.selection !== 'rejected') || cs[0]; if (c && !el.value && el.isConnected) setInput(t, i, c.ref); });
  });
  // an input and the file setting that replaces it (jobinputs.EXCLUSIVE): giving one clears the other, so the form
  // never sends both (the job is refused then: the run would use only the file, and the prefilled card looked used)
  if (!fixed) FILE_PAIRS.concat(JOB_PAIRS).forEach(([a, b]) => {
    const i = t.inputs.find(x => x.name === a), el = $('#in_' + a), fb = $('#f_' + b);
    if (!i || !el || !fb) return;
    const clearCard = () => { if (pairFilled(fb) && el.value) setInput(t, i, ''); };
    fb.addEventListener('input', clearCard); fb.addEventListener('change', clearCard);
    el.addEventListener('change', () => { if (el.value && pairFilled(fb)) { fb.value = fb.tagName === 'SELECT' ? '0' : ''; fb.dispatchEvent(new Event('input', {bubbles: true})); } });
  });
  if (!fixed) pruneSelects(t, params || {});
  maskChoosers(t);
  modelChoosers(t);
  if (typeof templateChoosers === 'function') templateChoosers(t);   // templatepick.js: Pick's templates
  const parts = t.inputs.filter(i => (i.kind === 'particles' || i.join) && !i.many);
  const owner = $('#frun');
  // search_new follows an InitialModel input (note below) only on a new form not given that setting; the user's own
  // change is seen from the start, before any answer of the server
  const sn = $('#f_search_new'), snAuto = !!sn && !edit && !fixed && !(params && 'search_new' in params);
  if (snAuto) sn.addEventListener('change', () => { sn.dataset.touched = '1'; });
  let seq = 0;
  const note = async () => {
    if (!parts.length || $('#frun') !== owner) return;
    const n = ++seq, ins = formInputs(t);
    let r = {};
    // One job per class on: each job checked as if made alone (jobeach.resolve), no join planned or described
    const each = eachValue(t);
    try { r = await api('/api/project/resolve', {type: t.type, inputs: ins, settings: $('#f_start') ? {start: $('#f_start').value} : {}, ...(each ? {each: true, label: ($('#flabel') || {}).value || ''} : {})}); } catch (e) { return; }
    if (n !== seq || $('#frun') !== owner) return;
    // several jobs joined: what the join comes to (union counted, poses, box), red when it cannot be made
    parts.forEach(i => { const b = $('#inote_' + i.name), jn = (r.__each || r.__join || {})[i.name]; if (b) { b.textContent = r[i.name] || ''; b.classList.toggle('bad', !!jn && !jn.ok); } });
    // "Use only classes" names classes of the poses job: hidden and emptied when that job has none (a Refine3D's
    // particles and poses: a class "4" copied from an earlier job's settings made a Modes3D fail)
    const fc = $('#f_classes'), fr = fc && fc.closest('.fr');
    if (fc && fc.type !== 'hidden' && '__pose_classes' in r) {
      if (!r.__pose_classes) fc.value = '';
      if (fr) fr.hidden = !r.__pose_classes;
    }
    // poses of an InitialModel that drew max_particles at random: "Particles without poses search" on, so every
    // particle of its input is refined (jobinputs.make_drawn / apply do the same when it is not given); never over a
    // value the form was opened with (a copied job, a suggestion) or one the user set (snAuto)
    if (sn && snAuto && !sn.dataset.touched) {
      if (r.__search_new) { if (!sn.checked) { sn.checked = true; sn.dataset.auto = '1'; } }
      else if (sn.dataset.auto) { sn.checked = false; delete sn.dataset.auto; }
    }
    const ps = $('#in_poses'), own = ps && ps.querySelector('option[data-own]');
    if (own) {
      const pv = parts.length ? $('#in_' + parts[0].name).value : '';
      const jn = (r.__join || {})[parts[0].name], ea = (r.__each || {})[parts[0].name];
      const x = pv && !jn && !ea ? jobOf(pv) : null;
      const has = x && ((types[x.type] || {}).holds || []).includes('poses');
      own.textContent = !pv ? 'from the particles job' : ea ? 'from the particles of each job' : jn ? (jn.poses ? `from the joined particles: ${pad3(jn.poses.id)} · ${tname(jn.poses.type)}` : 'from the joined particles (they have no common poses)') : has ? `from the particles: ${refTitle(pv.split(':')[0])}` : `from the particles job (${r[parts[0].name] && /no 3D poses/.test(r[parts[0].name]) ? 'it has none' : 'if it has any'})`;
    }
  };
  let noteTimer;
  const scheduleNote = () => { ++seq; clearTimeout(noteTimer); noteTimer = setTimeout(note, 120); };
  t.inputs.forEach(i => { const el = $('#in_' + i.name); if (el) el.addEventListener('change', scheduleNote); });
  if ($('#f_start') && parts.some(i => i.join && i.kind === 'job')) $('#f_start').addEventListener('change', note);   // (InitialModel: classes or particles)
  if (!edit && !fixed) {
    t.inputs.forEach(i => { const el = $('#in_' + i.name); if (el) el.addEventListener('change', () => { contextSettings(t); symChip(t); }); });
    const fsym = $('#f_sym');                // a symmetry the form was opened with (a copy, a suggestion's) or you set
    if (fsym) {                              // is yours: the input refinement's never replaces it (contextSettings)
      if (params && params.sym !== undefined) fsym.dataset.given = '1';
      ['input', 'change'].forEach(ev => fsym.addEventListener(ev, e => { if (e.isTrusted) fsym.dataset.given = '1'; }));
    }
    contextSettings(t); symChip(t);      // (the chip also when the context request fails: a form missing a required input)
    setTimeout(() => symChip(t), 1500);  // (and after the form's own hooks redraw its rows: LocalRefine's fulcrum, presets)
    ['resolution_a', 'map_path', 'source'].forEach(nm => { const el = $('#f_' + nm);
      if (el && RES_TYPES.includes(t.type)) ['input', 'change'].forEach(ev => el.addEventListener(ev, () => resolutionMark(t))); });
  }
  if (!edit && !fixed) {
    const given = {};
    t.inputs.forEach(i => { const el = $('#in_' + i.name); if (el && el.value) given[i.name] = el.value; });
    const formEl = $('#frun'), touched = new Set();
    t.inputs.forEach(i => { const el = $('#in_' + i.name); if (el) el.addEventListener('change', () => touched.add(i.name)); });
    api('/api/project/prefill', {type: t.type, inputs: given, from: params.__from || null}).then(r => {
      if (!r || !r.inputs) return;
      if ($('#frun') !== formEl) return;
      if (touched.size) { note(); return; }        // a user's new particles also change which poses are appropriate
      let moved = false;
      t.inputs.forEach(i => {
        const v = r.inputs[i.name], el = $('#in_' + i.name);
        if (v == null || !el || touched.has(i.name) || String(el.value) === String(v)) return;
        if (el.tagName === 'SELECT' && ![...el.options].some(o => o.value === String(v))) return;
        if (el.tagName === 'SELECT' && el.selectedOptions[0] && el.selectedOptions[0].dataset.refused) return;   // (the
        // job the form came with cannot be used: the user chooses another, prefill does not)
        if (FILE_PAIRS.some(([a, b]) => a === i.name && $('#f_' + b) && String($('#f_' + b).value || '').trim())) return;   // its file is given
        el.value = String(v); moved = true;
        if (chosenByCards(i) && !i.many) {
          const f = classFieldOf(t, i), k = String(v).split(':')[1];
          if (f === 'classes' && k && $('#f_classes') && !$('#f_classes').value) $('#f_classes').value = k;
          drawSelected(t, i, fixed);
        }
      });
      refreshRequirements(t);
      note();
      if (moved) { contextSettings(t); symChip(t); }   // (inputs set here fire no change: their context again)
      if (moved && $('#fnote') && !$('#fnote').dataset.pre) { $('#fnote').dataset.pre = 1; }
    }).catch(() => note());
  } else note();
}
// settings a new job starts from because of its inputs (stain.py: negative-stain micrographs): filled in where the
// field still holds its default (or an earlier context value), marked like a preset's, with a note naming the source
let ctxSeq = 0;
async function contextSettings(t) {
  const n = ++ctxSeq, ins = formInputs(t);
  let r;
  try { r = await api('/api/project/context', {type: t.type, inputs: ins}); } catch (e) { return; }
  if (n !== ctxSeq) return;
  const set = (r && r.settings) || {}, done = [], why = (r && r.why) || {};
  const hx = $('#f_helical_rise_a'), hxIn = $('#in_helix') || $('#f_helix');   // (a helical job: its own helical
  if ((r && r.from_sym || []).includes('sym') && ((hx && String(hx.value).split(/[\s,;]+/).some(x => parseFloat(x) > 0))
      || (hxIn && !['', '0', 'none'].includes(String(hxIn.value || '').trim())))) delete set.sym;   // parameters, no point group)
  t.settings.forEach(f => {
    const el = $('#f_' + f.name); if (!el) return;
    const cur = String(f.kind === 'bool' ? el.checked : el.value), was = el.dataset.ctx;
    const atDefault = was !== undefined ? cur === was : cur === String(f.default ?? '') || (cur === '' && !f.default);   // (Pick's size shows 0 as empty)
    if (f.name in set && atDefault && !(f.name === 'sym' && el.dataset.given)) {   // (a symmetry of yours stays)
      if (typeof presetSetField === 'function') presetSetField(t.type, f, set[f.name]);
      if (why[f.name] && why[f.name] !== 'stain') el.dispatchEvent(new Event('input', {bubbles: true}));   // (Extract's box, Pick's note redraw)
      el.dataset.ctx = String(f.kind === 'bool' ? el.checked : el.value); done.push(f.name);
    } else if (!(f.name in set) && was !== undefined && cur === was && !(f.name === 'sym' && el.dataset.given)) {   // other inputs: back to the default
      if (typeof presetSetField === 'function') presetSetField(t.type, f, f.default);
      delete el.dataset.ctx;
      const row = el.closest('.fr'); if (row) row.classList.remove('ctxchg');
    }
  });
  const fromEmp = (r && r.from_empiar) || [], fromHx = (r && r.from_helix) || [];   // (empiar.form_defaults: values EMPIAR / EMDB state, to check; a helix input's chosen symmetry)
  const fromJob = (r && r.from_job) || [];           // (ctfrefit.form_defaults: a CTF refit starts from its source's)
  const fromSym = (r && r.from_sym) || [];           // (jobinputs.input_symmetry: the refinement's own symmetry)
  done.forEach(nm => { const row = $('#f_' + nm) && $('#f_' + nm).closest('.fr');
    if (row && fromJob.includes(nm)) { row.title = 'as in ' + why[nm]; return; }   // (not marked: the source's values)
    if (row && fromSym.includes(nm)) { row.title = why[nm]; return; }              // (said beside the field: symChip)
    if (row) { row.classList.add('ctxchg'); row.classList.toggle('smpctx', !!why[nm] && why[nm] !== 'stain' && !fromEmp.includes(nm) && !fromHx.includes(nm));
      row.classList.toggle('empctx', fromEmp.includes(nm)); row.classList.toggle('hxctx', fromHx.includes(nm));
      if (fromEmp.includes(nm) || fromHx.includes(nm)) row.title = 'from ' + why[nm]; } });   // (label tag: stain / sample / EMPIAR)
  if (typeof formReveal === 'function') formReveal(done);
  if (typeof fsecContext === 'function' && t.sections) fsecContext(t, r);
  let box = $('#ctxnote');
  if (!box && done.length) {
    box = document.createElement('p'); box.id = 'ctxnote'; box.className = 'muted typ';
    const sec = document.querySelector('.form2 section'); if (sec) sec.before(box);
  }
  // stain.defaults and the project's sample (sample.form_defaults: the particle size) each name what they set
  const lab = nm => (t.settings.find(f => f.name === nm) || {}).label || nm;
  const stain = done.filter(nm => (why[nm] || 'stain') === 'stain'), emp = done.filter(nm => fromEmp.includes(nm)),
    job = done.filter(nm => fromJob.includes(nm)), symd = done.filter(nm => fromSym.includes(nm)),
    smp = done.filter(nm => why[nm] && why[nm] !== 'stain' && !emp.includes(nm) && !fromHx.includes(nm) && !job.includes(nm) && !symd.includes(nm));
  if (box && !done.some(nm => !symd.includes(nm))) { box.textContent = ''; ctxLast = {type: t.type, t, r}; symChip(t); resolutionMark(t); return; }
  if (box) box.textContent = [stain.length ? `Negative-stain defaults from ${r.source}: ${stain.map(lab).join(', ')}.` : '',
    smp.length ? `From the sample (${r.sample_source || 'Project > Sample'}): ${smp.map(nm => `${lab(nm)} = ${why[nm]}`).join(', ')}.` : '',
    fromHx.length ? `From ${r.helix_source} (the symmetry chosen there): ${fromHx.map(nm => `${lab(nm)} ${set[nm]}`).join(', ')}; the twist's sign (the hand) may be changed.` : '',
    emp.length ? `From ${r.empiar_source}, as the depositors state them - check them against the paper: ` + [...new Set(emp.map(nm => why[nm]))].map(src =>
      `${emp.filter(nm => why[nm] === src).map(nm => nm === 'gain' ? lab(nm) : `${lab(nm)} ${(r.settings || {})[nm]}`).join(', ')} (${src})`).join('; ') + '.' : '',
    job.length ? `The CTF settings ${r.job_source} ran with: change the ones to fit differently (motion correction is kept, no movie is read).` : '']
    .filter(Boolean).join(' ') + (done.length > job.length + symd.length ? ' (marked; change them as you like)' : '');
  ctxLast = {type: t.type, t, r};
  symChip(t);
  resolutionMark(t);
}
// The symmetry the chosen input job ran in, beside the form's Symmetry field. A new job starts with it (the context's
// from_sym, jobinputs.input_symmetry: "from job 059"); a value you set stays, and an input changed
// after that offers its job's as a chip: "059 was refined in O · use O" (the user's own earlier choice, never detected). From the poses job (an empty poses select: the particles job), else the
// particles, reference or map input; a selection of a refinement (Select of Class3D, a ParticleSets) leads to the job it
// came from (up to 4 steps through jobs that hold poses or a map).
const SYM_INPUTS = ['poses', 'particles', 'reference', 'reference_map', 'map', 'consensus'];
const SYM_VERB = {Refine3D: 'was refined in', LocalRefine: 'was refined in', HeteroRefine: 'was refined in', Class3D: 'was classified in',
  InitialModel: 'was made in', Reconstruct: 'was reconstructed in', MultiBody: 'was refined in'};
function symSource(ref) {
  let x = ref ? jobOf(ref) : null;
  for (let k = 0; x && k < 4; k++) {
    if (x.type === 'SymExpand') return {stop: true};   // (its group is the expansion's: the expanded poses are C1)
    const sym = String(((x.summary || {}).sym) || '').trim();
    if (sym) return {x, sym};
    const holds = (types[x.type] || {}).holds || [];
    if (!(holds.includes('poses') || holds.includes('map') || x.type === 'Select' || x.type === 'ParticleSets')) return null;
    const up = (x.inputs || [])[0];
    x = up ? jobs.find(y => y.name === up) : null;
  }
  return null;
}
function symChip(t) {
  const f = $('#f_sym');
  if (!f || f.type === 'hidden' || !t || !t.inputs) return;
  let chip = $('#symchip');
  if (chip && chip.previousElementSibling !== f) { chip.remove(); chip = null; }   // (its field's row was drawn again)
  const refOf = n => { const el = $('#in_' + n); return el ? refsOf(el.value).filter(r => r !== 'none')[0] || '' : ''; };
  let src = null;
  for (const n of SYM_INPUTS) {
    if (!t.inputs.some(i => i.name === n)) continue;
    src = symSource(refOf(n));
    if (src) break;
  }
  if (src && src.stop) src = null;               // (expanded poses: no group to offer, not even a reference's)
  const same = src && src.sym.toUpperCase() === String(f.value || '').trim().toUpperCase();
  const r = ctxLast && ctxLast.t === t ? ctxLast.r || {} : {};
  const val = String(f.value || '').trim().toUpperCase();
  const filled = (r.from_sym || []).includes('sym') && !f.dataset.given && f.dataset.ctx !== undefined
    && String(f.dataset.ctx).toUpperCase() === val && val === String((r.settings || {}).sym || '').toUpperCase();
  if (filled) {                                  // (filled from the input refinement: said, nothing to click)
    if (chip && chip.tagName === 'BUTTON') { chip.remove(); chip = null; }
    if (!chip) { chip = document.createElement('span'); chip.id = 'symchip'; chip.className = 'muted symchip'; f.insertAdjacentElement('afterend', chip);
      f.addEventListener('input', () => symChip(t)); }
    chip.hidden = false; chip.onclick = null; delete chip.dataset.sym;
    chip.textContent = `from job ${r.sym_source}`; chip.title = (r.why || {}).sym || '';
    return;
  }
  if (!src || same) { if (chip) chip.hidden = true; return; }
  if (chip && chip.tagName !== 'BUTTON') { chip.remove(); chip = null; }
  if (!chip) {
    chip = document.createElement('button');
    chip.type = 'button'; chip.id = 'symchip'; chip.className = 'quiet symchip';
    f.insertAdjacentElement('afterend', chip);
    f.addEventListener('input', () => symChip(t));
    chip.onclick = () => {
      f.value = chip.dataset.sym; f.dataset.given = '1';   // (chosen: yours from now on)
      f.dispatchEvent(new Event('input', {bubbles: true})); f.dispatchEvent(new Event('change', {bubbles: true}));
      chip.hidden = true;
    };
  }
  chip.dataset.sym = src.sym; chip.hidden = false;
  chip.textContent = `${src.x.name.slice(0, 3)} ${SYM_VERB[src.x.type] || 'used'} ${src.sym} · use ${src.sym}`;
  chip.title = `the symmetry you chose for ${src.x.name.slice(0, 3)} (${tname(src.x.type)}); this form keeps ${f.value || 'its own'} until you click`;
}
// a model job that needs its map's resolution (jobinputs.need_resolution: Structor, RefineModel, Model from sequence
// traced by Structor): when the map input has none known (context's map_resolution) or the map is a file (map_path),
// resolution_a is required - the row marked, Create refused with the server's words; a known one is said beside it
const RES_TYPES = ['Structor', 'RefineModel', 'ModelFromSequence'];
function resolutionUnknown(t) {           // the map in words when its resolution is not known, else ''
  if (!RES_TYPES.includes(t.type) || !$('#f_resolution_a')) return '';
  if (t.type === 'ModelFromSequence' && ($('#f_source') || {}).value !== 'structor') return '';
  const inp = $('#in_map'), ref = inp ? String(inp.value || '') : '';
  if (ref && ref !== '0' && ref !== 'none') {
    const mr = ctxLast && ctxLast.t === t ? (ctxLast.r || {}).map_resolution : null;
    return mr && mr.known === null ? mr.map : '';     // (not answered yet: the server refuses it if it must)
  }
  const mp = String(($('#f_map_path') || {}).value || '').trim();
  return mp ? mp.split(/[\\/]/).pop() : '';
}
function resolutionProblem(t) {
  const el = $('#f_resolution_a');
  if (!el || parseFloat(el.value) > 0) return '';
  const name = resolutionUnknown(t);
  return name ? `The resolution of ${name} is not known: enter the map's resolution (resolution_a).` : '';
}
function resolutionMark(t) {
  const el = $('#f_resolution_a'); if (!el || !RES_TYPES.includes(t.type)) return;
  const row = el.closest('.fr'), name = resolutionUnknown(t), empty = !(parseFloat(el.value) > 0);
  const mr = ctxLast && ctxLast.t === t ? (ctxLast.r || {}).map_resolution : null;
  if (!row) return;
  row.classList.toggle('resneed', !!name); row.classList.toggle('resmissing', !!name && empty);
  let note = row.querySelector('.resnote');
  const text = name ? `Required: the resolution of ${name} is not known.`
    : mr && typeof mr.known === 'number' && empty ? `0 = the map's resolution, ${mr.known} Å (${mr.map}).` : '';
  if (!note && text) { note = document.createElement('div'); note.className = 'resnote'; el.after(note); }
  if (note) note.textContent = text;
  if (name && typeof formReveal === 'function') formReveal(['resolution_a']);
}
// the remembered preset a fresh form applies by itself (presets.js) comes after the context values and would put back
// the facts of the data EMPIAR states (pixel size, voltage, Cs, dose, gain) with a preset's: those go in again over it
let ctxLast = null;
function contextAfterPreset(type) {
  if (!ctxLast || ctxLast.type !== type) return;
  const {t, r} = ctxLast, set = r.settings || {};
  (r.from_empiar || []).forEach(nm => {
    const f = t.settings.find(x => x.name === nm), el = $('#f_' + nm);
    if (!f || !el || typeof presetSetField !== 'function') return;
    if (nm === 'gain' && String(el.value) === 'none') return;   // (gain off chosen: a gain file the entry holds does not replace it)
    presetSetField(t.type, f, set[nm]);
    el.dataset.ctx = String(el.value);
    const row = el.closest('.fr'); if (row) { row.classList.remove('pschg'); row.classList.add('ctxchg', 'empctx'); }
  });
}
// the form's input values to send: references as text ("12", "25:2", "none"), lists for many inputs; and the class
// numbers the references name, into their hidden settings
function inputValues(t, settings) {
  const inputs = {};
  t.inputs.forEach(i => {
    const el = $('#in_' + i.name); if (!el) return;
    const v = el.value;
    if (i.many) { inputs[i.name] = String(v).split(/[\s,;]+/).filter(Boolean); return; }
    if (v === '' || v == null) return;
    const f = chosenByCards(i) ? classFieldOf(t, i) : null;
    if (joined(i, v)) {                             // several jobs, joined (jobinputs.make_join): their classes are in
      inputs[i.name] = refsOf(v);                   // the references; a class setting of one input does not apply
      if (f && f !== 'classes' && settings && f in settings) settings[f] = 0;
      return;
    }
    // a class list typed in the settings wins over the class of the card chosen
    const own = f === 'classes' && settings && String(settings.classes || '').trim() && String(v).includes(':')
      && String(settings.classes).trim() !== String(v).split(':')[1];
    inputs[i.name] = own ? Number(String(v).split(':')[0]) : /^\d+$/.test(v) ? Number(v) : v;
    if (f && f !== 'classes' && settings && f in settings) settings[f] = String(v).includes(':') ? +String(v).split(':')[1] : 0;
  });
  t.inputs.filter(i => i.setting).forEach(i => { if (settings) delete settings[i.name]; });
  return inputs;
}

// ---------------------------------------------------------------------------------------------- next steps
const suggestCache = new Map();
// limit: how many the server sends (its default 6; the job page asks for more: its short menu is picked from them by
// each row's `menu` place, jobrules.COMMON_NEXT)
async function suggestionsFor(job, limit = 6) {
  if (!Object.keys(types).length) await loadTypes();         // (the home page may be drawn before the job types)
  const k = PROJECT + '|' + job.name + '|' + job.status + '|' + (job.updated || '') + '|' + limit;
  if (!suggestCache.has(k)) suggestCache.set(k, api('/api/project/suggest?job=' + encodeURIComponent(job.name) + (limit !== 6 ? '&limit=' + limit : '')).catch(() => { suggestCache.delete(k); return []; }));
  return suggestCache.get(k);
}
function suggestionCards(sug) {
  return sug.map((s, i) => `<button class="jt ${s.warn ? 'warnj' : ''}" data-suggestion="${i}">${icon(s.type)}<span class="jtn">${esc(s.title || tname(s.type))}</span><span class="jtb">${esc(s.why || '')}</span></button>`).join('');
}
// a suggestion shown: a job type of this version not hidden, or a workflow (type "workflow": web/workflows.js)
function shownSuggestion(x) {
  return x.type === 'workflow' ? !!(x.workflow && window.CelerisWorkflows) : !!(types[x.type] && !types[x.type].hidden);
}
// a suggestion opens the New job form with its inputs and settings, from the job it follows; a workflow its page,
// the slots and asked settings filled in
// A suggestion with a built-in preset (s.preset) opens on its own values only; the form then applies the preset
// (presets.js wirePresets: __preset), so the job is made with that preset, its questions asked and Undo preset works
function openSuggestion(s, from) {                   // (a suggestion with a title of its own names the form so)
  if (s.type === 'workflow') return CelerisWorkflows.applyPage(s.workflow, {inputs: s.inputs, settings: s.settings});
  const own = {...(s.settings || {})};
  if (s.preset) (s.preset_keys || []).forEach(k => { delete own[k]; });
  (s.auto_keys || []).forEach(k => { delete own[k]; });   // (filled from the inputs: the form's context does it again)
  jobForm(s.type, {...own, ...(s.inputs || {}), __from: from.id, ...(s.title ? {__title: s.title, __why: s.why} : {}),
                   ...(s.preset ? {__preset: s.preset, __preset_own: own} : {})});
}
