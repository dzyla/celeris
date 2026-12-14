// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// foldable settings sections of a job form (uimeta.py "sections": the 3D refinement forms): the advanced settings by
// topic, each section with one line of help and a live count of its values that differ from the default; which ones are
// open is remembered per job type. A section with `apart` (Helical) stands outside More settings behind a switch: off =
// out of the way, but a non-default value is never hidden - the switch turns on by itself when one appears (a preset,
// "Use in refinement", a rerun), turning it off clears them (turning it on again brings them back), and the job form
// refuses a helical setting without a rise, as refine3d_job would (the switch alone, rise 0, is an ordinary refinement:
// the C1 first step of a filament).
'use strict';
const FSEC = {t: null, on: {}, user: {}, stash: {}, filament: '', busy: false};
const _fsecKey = type => 'celeris-form-sections-' + type;
function _fsecLoad(type) { try { return JSON.parse(localStorage.getItem(_fsecKey(type)) || '{}') || {}; } catch (e) { return {}; } }
function _fsecSave(type) {
  const st = {};
  document.querySelectorAll('.form2 details[data-sec]').forEach(d => { st[d.dataset.sec] = d.open; });
  try { localStorage.setItem(_fsecKey(type), JSON.stringify(st)); } catch (e) { /* the state is only a convenience */ }
}
const _fsecId = name => String(name).replace(/\W+/g, '_');

function fsecHtml(t, adv, row) {
  const secs = t.sections, known = new Set(secs.map(s => s.name));
  const inSec = n => adv.filter(f => f.section === n).map(row).join('');
  const link = s => s.guide ? `<a class="guidelink" href="${esc(s.guide)}" target="_blank" rel="noopener" title="${esc('this section of the user guide')}">Guide</a>` : '';
  const stray = adv.filter(f => !known.has(f.section));          // a new setting not listed yet: still on the form
  const fold = secs.filter(s => !s.apart && inSec(s.name)).map(s => `<details class="fsec" data-sec="${esc(s.name)}"><summary><b>${esc(s.name)}</b> <span class="fsecn" data-n="${esc(s.name)}"></span> <span class="muted fsech">${esc(s.help)}</span> ${link(s)}</summary>${inSec(s.name)}</details>`).join('');
  const apart = secs.filter(s => s.apart && inSec(s.name)).map(s => { const id = _fsecId(s.name);
    return `<section class="fapart" data-apart="${esc(s.name)}"><div class="fr"><label for="fsw_${id}">${esc(s.switch)}</label><div><label class="sw"><input type="checkbox" id="fsw_${id}"><span>off</span></label> <span class="fsecn" data-n="${esc(s.name)}"></span> ${link(s)}<div class="help">${esc(s.help)}</div><div class="help fapstat" id="fst_${id}"></div></div></div>
      <div class="fapbody" id="fap_${id}" hidden>${inSec(s.name)}</div></section>`; }).join('');
  const more = adv.filter(f => { const s = secs.find(x => x.name === f.section); return !(s && s.apart); }).length;
  return `${apart}<details class="adv fmore" data-sec="__more"><summary>More settings <span class="muted">${more}</span> <span class="fsecn" data-n="__more"></span></summary>${fold}${stray.length ? `<section><h4>Other</h4>${stray.map(row).join('')}</section>` : ''}</details>`;
}

function _fsecValue(f) {
  const el = $('#f_' + f.name);
  if (!el) return undefined;
  if (f.kind === 'bool') return el.checked;
  return el.classList.contains('checks') ? [...el.querySelectorAll('input:checked')].map(c => c.value) : el.value;
}
// does the form hold another value than the default ("2, 4" = [2, 4], 15.0 = 15; empty = the default on the server)
function fsecChanged(f) {
  const v = _fsecValue(f);
  if (v === undefined) return false;
  if (f.kind === 'bool') return !!v !== !!f.default;
  const norm = x => (Array.isArray(x) ? x.join(',') : String(x ?? '')).replace(/\s+/g, '');
  const a = norm(v), b = norm(f.default);
  if (a === b || a === '') return false;
  return a !== '' && b !== '' && !isNaN(+a) && !isNaN(+b) ? +a !== +b : true;
}
const _fsecFields = (t, n) => t.settings.filter(f => f.section === n && f.level === 'advanced'
  && !$('#f_' + f.name)?.closest('.jobinputs'));

function _fapSet(s, on) {
  const id = _fsecId(s.name), sw = $('#fsw_' + id), body = $('#fap_' + id);
  if (!sw || !body) return;
  sw.checked = on; if (sw.nextElementSibling) sw.nextElementSibling.textContent = on ? 'on' : 'off';
  body.hidden = !on; FSEC.on[s.name] = on;
  // a single-particle form shows its helix input (a HelicalSearch job's symmetry) only with the Helical section on,
  // or when one is chosen already
  const hx = $('#in_helix'), row = hx && hx.closest('.fr');
  if (row) row.hidden = !on && !String(hx.value || '').trim();
}

// a rise field holds one number, or one per class ("4.75, 2.37" in a multi-model refinement): the first counts
function _fsecNum(v) { const x = parseFloat(String(v == null ? '' : v).split(/[\s,;]+/).find(w => w !== '') || ''); return isFinite(x) ? x : 0; }

function _fsecStatus(t, s) {
  const box = $('#fst_' + _fsecId(s.name));
  if (!box) return;
  const rise = _fsecNum(($('#f_helical_rise_a') || {}).value), tw = ($('#f_helical_twist_deg') || {}).value || 0;
  const n = _fsecFields(t, s.name).filter(fsecChanged).length, stashed = Object.keys(FSEC.stash[s.name] || {}).length, on = FSEC.on[s.name];
  const fil = FSEC.filament ? `These particles are filament segments (${FSEC.filament}). ` : '';
  box.classList.remove('err');
  if (!on) box.textContent = stashed ? `Off: ${stashed} helical setting${stashed > 1 ? 's' : ''} cleared; turn it on to bring ${stashed > 1 ? 'them' : 'it'} back.` : fil ? fil + 'Turn on for a helical refinement.' : '';
  else if (rise > 0) box.textContent = `Helical: rise ${rise} Å, twist ${tw}°. Leave Symmetry at C1.`;
  else if (n) { box.classList.add('err'); box.textContent = 'Set the helical rise and twist below, or turn this off: the job is refused without a rise.'; }
  else box.textContent = fil + 'Rise 0: this runs as an ordinary refinement (the C1 first step of a filament). Give the rise and twist for a helical one.';
}

// the counts, the changed rows' marks and the switch (never a non-default value hidden behind it)
function fsecRefresh() {
  const t = FSEC.t;
  if (!t || FSEC.busy || !document.querySelector('.form2 [data-n]')) return;
  let more = 0;
  t.sections.forEach(s => {
    const fs = _fsecFields(t, s.name);
    let n = 0;
    fs.forEach(f => { const c = fsecChanged(f); n += c ? 1 : 0; const el = $('#f_' + f.name), r = el && el.closest('.fr'); if (r) r.classList.toggle('fchg', c); });
    if (s.apart && n && !FSEC.on[s.name]) { _fapSet(s, true); delete FSEC.stash[s.name]; }
    const b = document.querySelector(`.fsecn[data-n="${CSS.escape(s.name)}"]`);
    if (b) b.textContent = n ? `${n} changed` : '';
    if (!s.apart) more += n;
    if (s.apart) _fsecStatus(t, s);
  });
  const stray = t.settings.filter(f => f.level === 'advanced' && !t.sections.some(s => s.name === f.section)).filter(fsecChanged).length;
  const m = document.querySelector('.fsecn[data-n="__more"]');
  if (m) m.textContent = more + stray ? `${more + stray} changed` : '';
  // the job's guide: its helical section while the switch is on
  const g = document.querySelector('.head .sub .guidelink'), hs = t.sections.find(s => s.apart);
  if (g && hs && t.guide_helical) g.href = FSEC.on[hs.name] ? t.guide_helical : t.guide;
}

// show these settings: every folded section around them opened, an apart section's switch on
function formReveal(names) {
  names.forEach(n => {
    const el = $('#f_' + n); if (!el) return;
    const ap = el.closest('[data-apart]');
    if (ap && FSEC.t) { const s = FSEC.t.sections.find(x => x.name === ap.dataset.apart); if (s) _fapSet(s, true); }
    for (let d = el.closest('details'); d; d = d.parentElement.closest('details')) d.open = true;
  });
  fsecRefresh();
}

function _fsecToggle(t, s, on) {
  FSEC.user[s.name] = true;
  const fs = _fsecFields(t, s.name);
  FSEC.busy = true;
  if (on) {
    const st = FSEC.stash[s.name] || {};
    fs.forEach(f => { if (f.name in st) presetSetField(t.type, f, st[f.name]); });
    delete FSEC.stash[s.name];
  } else {
    const st = {};
    fs.filter(fsecChanged).forEach(f => { st[f.name] = _fsecValue(f); presetSetField(t.type, f, f.default);
      const r = $('#f_' + f.name).closest('.fr'); if (r) r.classList.remove('pschg', 'psask', 'ctxchg'); });
    if (Object.keys(st).length) FSEC.stash[s.name] = st;
  }
  FSEC.busy = false;
  _fapSet(s, on);
  fsecRefresh();
}

function fsecWire(t, params, edit) {
  Object.assign(FSEC, {t, on: {}, user: {}, stash: {}, filament: '', busy: false});
  const saved = _fsecLoad(t.type), form = document.querySelector('.form2');
  document.querySelectorAll('.form2 details[data-sec]').forEach(d => {
    if (saved[d.dataset.sec]) d.open = true;
    d.querySelector(':scope > summary').addEventListener('click', ev => { if (!ev.target.closest('a')) setTimeout(() => _fsecSave(t.type), 0); });
  });
  t.sections.filter(s => s.apart).forEach(s => {
    const sw = $('#fsw_' + _fsecId(s.name));
    if (sw) sw.addEventListener('change', () => _fsecToggle(t, s, sw.checked));
  });
  form.addEventListener('change', ev => { if (!String(ev.target.id).startsWith('fsw_')) fsecRefresh(); });
  form.addEventListener('input', () => fsecRefresh());
  const changed = t.settings.filter(f => f.level === 'advanced').filter(fsecChanged).map(f => f.name);
  formReveal(changed);                     // a rerun, Use in refinement, a queued job's settings: where they are
  fsecRefresh();
}

// the inputs changed (/api/project/context): filament segments show the section, others fold it again if it was only
// shown for that reason
function fsecContext(t, r) {
  const hs = FSEC.t === t ? t.sections.find(s => s.apart) : null;
  if (!hs) return;
  FSEC.filament = (r && r.filament) || '';
  if (!FSEC.user[hs.name]) _fapSet(hs, !!FSEC.filament || _fsecFields(t, hs.name).some(fsecChanged));
  fsecRefresh();
}

// after a preset: the switch follows the settings unless the user set it
function fsecAfterPreset(t) {
  const hs = FSEC.t === t ? t.sections.find(s => s.apart) : null;
  if (!hs || FSEC.user[hs.name]) return;
  _fapSet(hs, !!FSEC.filament || _fsecFields(t, hs.name).some(fsecChanged));
  fsecRefresh();
}

// why the form may not be sent ('' = it may): helical settings without a rise would run an ordinary refinement
function fsecRefuse(t) {
  const hs = FSEC.t === t && t.sections ? t.sections.find(s => s.apart) : null;
  if (!hs) return '';
  const rise = _fsecNum(($('#f_helical_rise_a') || {}).value);
  if (rise > 0 || !_fsecFields(t, hs.name).some(fsecChanged)) return '';
  formReveal(['helical_rise_a']);
  const el = $('#f_helical_rise_a'); if (el) el.focus();
  return 'Helical settings are set but the helical rise is 0: give the rise and twist, or turn Helical refinement off.';
}
