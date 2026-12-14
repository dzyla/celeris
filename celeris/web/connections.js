// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A job page's connections: what went in, what the job made, and what uses it -
// each input with the role it has in this job (its input or setting label: Particles, Reference map, Solvent mask ...),
// each job that uses this one with the role it has there (the job payload's dependents_as: the dependent's settings
// that name this job, webapp.project_job). One band under the job's header at every width (the input cards beside the
// key numbers were hidden below 1280 px). Uses dash.js's globals ($, esc, jobs, types, icon, keyText, resolution,
// tname) and inputs.js's snapUrl / classSnapUrl. Loaded after both.
'use strict';
window.CelerisConn = (() => {
  const STYLE = `
  .conn { position: relative; display: grid; grid-template-columns: minmax(0, 1.3fr) 16px minmax(0, .8fr) 16px minmax(0, 1.3fr); gap: 0 4px; align-items: start;
    margin: 0 0 var(--gap, 12px); padding: 8px 10px; background: var(--surface); border: 1px solid var(--line); border-radius: 12px; }
  .conn h3 { margin: 2px 6px 4px; font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--ink3); }
  .conn-col { min-width: 0; display: flex; flex-direction: column; gap: 1px; }
  .conn-arrow { align-self: stretch; display: grid; place-items: center; color: var(--ink3); font-size: 16px; text-align: center; }
  .conn-row { display: grid; grid-template-columns: 26px minmax(0, 1fr) auto; gap: 0 8px; align-items: center; padding: 3px 6px; border-radius: 8px;
    color: var(--ink); text-decoration: none; border: 1px solid transparent; }
  .conn-row:hover, .conn-row:focus-visible { background: var(--well); border-color: var(--line); outline: none; }
  .conn-row:focus-visible { outline: 2px solid var(--data); outline-offset: -2px; }   /* the keyboard's place: not the hover look alone */
  .conn-row .cth { position: relative; width: 26px; height: 26px; border-radius: 6px; overflow: hidden; display: grid; place-items: center; background: var(--well); }
  /* a map's snapshot is two views side by side (gallery.map_snapshot: front | tilted, 2:1), a 2D job's preview 4 x 2
     classes (class_preview): the square shows the left part - the front view (centred, it showed half of each view) */
  .conn-row .cth img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: 0 50%; z-index: 1; background: var(--well); }
  .conn-row .cth .ico { transform: scale(.9); }
  .conn-row .ctx { min-width: 0; display: flex; flex-direction: column; line-height: 1.25; }
  .conn-row .crole { font-size: 11.5px; color: var(--ink3); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .conn-row .cname { font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .conn-row .cname b { font-family: var(--mono, ui-monospace, monospace); font-weight: 600; margin-right: 4px; color: var(--ink2); }
  .conn-row .ckey { font-size: 12px; color: var(--ink2); white-space: nowrap; max-width: 12rem; overflow: hidden; text-overflow: ellipsis; }
  .conn-row .dot { margin-right: 4px; }
  .conn-made { display: flex; flex-wrap: wrap; gap: 5px; align-content: flex-start; padding: 2px 6px; }
  .conn-chip { display: inline-flex; gap: 6px; align-items: baseline; padding: 4px 9px; border-radius: 999px; background: var(--well); border: 1px solid var(--line);
    font-size: 12.5px; color: var(--ink); white-space: nowrap; }
  .conn-chip b { font-weight: 650; }
  .conn-chip.future { color: var(--ink3); border-style: dashed; background: transparent; }
  .conn-none { font-size: 12.5px; color: var(--ink3); padding: 4px 6px; }
  .conn-more { font-size: 12px; padding: 2px 6px; display: inline-block; min-height: 24px; line-height: 20px; color: var(--data); text-decoration: none; }
  .conn-fold { position: absolute; top: 4px; right: 6px; z-index: 2; font-size: 11.5px; padding: 1px 8px; color: var(--ink3); background: transparent; border: 1px solid transparent; border-radius: 6px; }
  .conn-fold:hover, .conn-fold:focus-visible { color: var(--ink); border-color: var(--line); }
  .conn-sum { display: none; font-size: 12.5px; color: var(--ink2); padding: 2px 70px 2px 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .conn-sum b { color: var(--ink); font-weight: 600; }
  .conn.folded { display: block; padding: 6px 10px; }
  .conn.folded > .conn-col, .conn.folded > .conn-arrow { display: none; }
  .conn.folded .conn-sum { display: block; }
  @container jp (max-width: 72rem) { .conn-row { grid-template-columns: 26px minmax(0, 1fr); } .conn-row .ckey { display: none; } }
  @container jp (max-width: 40rem) {
    .conn { grid-template-columns: minmax(0, 1fr); gap: 8px; }
    .conn-arrow { display: none; }
  }`;
  const ensureStyle = () => {
    if (document.getElementById('conn-style')) return;
    const s = document.createElement('style'); s.id = 'conn-style'; s.textContent = STYLE; document.head.appendChild(s);
  };
  const pretty = k => String(k).replace(/_/g, ' ').replace(/^./, c => c.toUpperCase());
  const short = l => String(l).replace(/\s+from$/i, '');           // "Half maps from" -> "Half maps" (after "as")
  // the label of a job type's input or job setting named key (Particles, Reference map, Solvent mask ...)
  function roleOf(type, key) {
    const t = types[type] || {};
    const i = (t.inputs || []).find(x => x.name === key);
    const f = i ? null : (t.settings || []).find(x => x.name === key);
    return short(i ? i.label || pretty(i.name) : f ? f.label || pretty(f.name) : pretty(key));
  }
  const FOLD = 'celeris-conn-folded';
  const folded = () => { try { return localStorage.getItem(FOLD) === '1'; } catch (e) { return false; } };
  const clsText = ks => { const k = [...new Set(ks)].filter(x => x > 0); return k.length ? ` · class ${k.join(', ')}` : ''; };
  // which of job j's own settings name the input job x ({label, classes}); [] when none does (an input by lineage)
  function rolesIn(j, x) {
    const out = [];
    for (const [k, v] of Object.entries(j.params || {})) {
      if (/^run_|^settings_version$/.test(k)) continue;
      const t = types[j.type] || {};
      const isInput = (t.inputs || []).some(i => i.name === k) || (t.settings || []).some(f => f.name === k && (f.job_types || []).length);
      if (!isInput) continue;
      const vs = Array.isArray(v) ? v : String(v ?? '').split(/[\s,;]+/);
      const ks = vs.map(String).map(s => s.match(/^0*(\d+)(?:_\w*)?(?::(\d+))?$/)).filter(m => m && +m[1] === x.id).map(m => +(m[2] || 0));
      if (ks.length) out.push(roleOf(j.type, k) + clsText(ks));
    }
    return out;
  }
  const holdsOf = t => (types[t] || {}).holds || [];
  const thumb = (x, asMap) => {
    if (x.status === 'finished' && asMap && holdsOf(x.type).includes('map') && typeof snapUrl === 'function')
      return `<img loading="lazy" alt="" src="${snapUrl(String(x.id))}" onerror="this.remove()">${icon(x.type)}`;
    if (x.status === 'finished' && ['Class2D'].includes(x.type) && typeof classSnapUrl === 'function')
      return `<img loading="lazy" alt="" src="${classSnapUrl(x.id)}" onerror="this.remove()">${icon(x.type)}`;
    return icon(x.type);
  };
  const keyOf = x => x.status === 'finished' ? (x.key || '') : keyText(x);
  function row(x, role, asMap) {
    return `<a class="conn-row" href="#${esc(x.name.slice(0, 3))}" data-n="${esc(x.name)}" title="${esc(`${x.name}: ${role}${keyOf(x) ? ' · ' + keyOf(x) : ''}`)}">
      <span class="cth">${thumb(x, asMap)}</span>
      <span class="ctx"><span class="crole">${esc(role)}</span><span class="cname"><span class="dot ${esc(x.status)}"></span><b>${esc(x.name.slice(0, 3))}</b>${esc(tname(x.type))}</span></span>
      <span class="ckey">${esc(keyOf(x))}</span></a>`;
  }
  const n = v => typeof v === 'number' ? v.toLocaleString() : v;
  // what the job made (or will make): its declared outputs (jobinputs holds) with the numbers its summary has
  function madeChips(j) {
    const s = j.summary || {}, h = Array.isArray(j.holds) ? j.holds : holdsOf(j.type), done = j.status === 'finished';   // (the job's own: an imported map without halves)
    const res = resolution(s), parts = s.particles_used ?? s.particles;
    const chips = [];
    const add = (label, v) => chips.push(`<span class="conn-chip${done ? '' : ' future'}">${v != null && v !== '' ? `<b>${esc(String(v))}</b>` : ''}${esc(label)}</span>`);
    if (h.includes('map')) add(s.class_table && s.class_table.length > 1 ? `class maps` : 'map', typeof res === 'number' ? `${typeof fixA === 'function' ? fixA(res) : res.toFixed(2)} Å` : s.class_table && s.class_table.length > 1 ? s.class_table.length : '');
    if (h.includes('halves')) add('half maps', '');
    if (h.includes('images')) add('particles', typeof parts === 'number' ? n(parts) : '');
    if (h.includes('poses')) add(h.includes('images') ? 'with poses' : 'poses', '');
    const ncls = typeof s.classes === 'number' ? s.classes : Array.isArray(s.classes) ? s.classes.length : '';
    if (h.includes('classes2d')) add('2D classes', ncls);
    else if (h.includes('classes')) add('classes', ncls);
    if (h.includes('modes')) add('modes of variation', typeof s.modes === 'number' ? s.modes : typeof s.n_modes === 'number' ? s.n_modes : '');
    if (h.includes('templates')) add('templates', '');
    if (h.includes('picks')) add('picks', typeof s.picks === 'number' ? n(s.picks) : '');
    if (h.includes('micrographs')) {       // (a job that chooses: the micrographs in its set, not those it read)
      const kept = s.accepted ?? s.set_micrographs ?? s.in_set;
      add(typeof kept === 'number' && typeof s.micrographs === 'number' && kept !== s.micrographs ? `of ${n(s.micrographs)} micrographs` : 'micrographs',
        typeof kept === 'number' ? n(kept) : typeof s.micrographs === 'number' ? n(s.micrographs) : '');
    }
    if (h.includes('movies')) add('movies', typeof s.movies === 'number' ? n(s.movies) : '');
    if (h.includes('mask')) add('mask', '');
    if (h.includes('model')) add('atomic model', typeof s.atoms === 'number' ? `${n(s.atoms)} atoms ·` : '');
    if (h.includes('tilts') || h.includes('tomograms')) add(h.includes('tomograms') ? 'tomograms' : 'tilt series', typeof s.tomograms === 'number' ? s.tomograms : typeof s.tilt_series === 'number' ? s.tilt_series : '');
    if (!chips.length) {
      const k = keyOf(j.summary ? {...(jobs.find(x => x.name === j.name) || {}), status: j.status} : j);
      if (k) chips.push(`<span class="conn-chip">${esc(k)}</span>`);
    }
    return chips.join('') || `<span class="conn-none">${done ? 'nothing other jobs read' : 'not made yet'}</span>`;
  }
  // the band: In (this job's inputs, by role) -> Made -> Used by (each dependent with its role there)
  function html(j) {
    ensureStyle();
    const meta = jobs.find(x => x.name === j.name) || {};
    const ins = (meta.inputs || []).map(nm => jobs.find(x => x.name === nm)).filter(Boolean);
    const deps = (j.dependents || []).map(nm => jobs.find(x => x.name === nm)).filter(Boolean).sort((a, b) => a.id - b.id);
    const as = j.dependents_as || {};
    if (!ins.length && !deps.length && !holdsOf(j.type).length) return '';
    const inRows = ins.map(x => {
      let r = rolesIn(j, x);
      if (!r.length) {                              // an input by lineage: the job type's input that takes this kind of job
        const i = ((types[j.type] || {}).inputs || []).find(y => (y.types || []).includes(x.type));
        if (i) r = [short(i.label || pretty(i.name))];
      }
      return row(x, r.length ? r.join(' · ') : 'input', r.some(t => /map|reference|half/i.test(t)));
    }).join('') || `<div class="conn-none">${j.type === 'Import' || j.type === 'ImportParticles' || /^Import|Download/.test(j.type) ? 'files from outside the project' : 'no input job'}</div>`;
    const MAX = 4;
    const depRows = deps.slice(0, MAX).map(x => {
      const ks = Object.entries(as[x.name] || {}).map(([k, c]) => roleOf(x.type, k) + clsText(c));
      return row(x, ks.length ? 'as ' + ks.join(' · ') : 'uses it', false);
    }).join('') + (deps.length > MAX ? `<a href="#" class="conn-more flowlink">and ${deps.length - MAX} more: its flow</a>` : '');
    const outBody = depRows || `<div class="conn-none">${j.status === 'finished' ? 'Nothing uses it yet: Next, or ⋯ Schedule a job after this' : 'Jobs made from it will be listed here'}</div>`;
    const made = madeChips(j).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
    const sum = `<div class="conn-sum"><b>In</b> ${ins.length ? ins.map(x => esc(x.name.slice(0, 3))).join(', ') : '–'} · <b>${j.status === 'finished' ? 'Made' : 'Makes'}</b> ${esc(made)} · <b>Used by</b> ${deps.length ? deps.slice(0, 6).map(x => esc(x.name.slice(0, 3))).join(', ') + (deps.length > 6 ? ' …' : '') : '–'}</div>`;
    return `<section class="conn${folded() ? ' folded' : ''}" aria-label="what goes in, what it made, what uses it">
      <button type="button" class="conn-fold" aria-expanded="${!folded()}" title="${folded() ? 'show what goes in, what it made and what uses it' : 'fold to one line (kept for every job page)'}">${folded() ? 'Show' : 'Hide'}</button>${sum}
      <div class="conn-col conn-in"><h3>In${ins.length ? ` · ${ins.length}` : ''}</h3>${inRows}</div>
      <div class="conn-arrow" aria-hidden="true">→</div>
      <div class="conn-col conn-mid"><h3>${j.status === 'finished' ? 'Made' : 'Makes'}</h3><div class="conn-made">${madeChips(j)}</div></div>
      <div class="conn-arrow" aria-hidden="true">→</div>
      <div class="conn-col conn-out"><h3>Used by${deps.length ? ` · ${deps.length}` : ''}</h3>${outBody}</div></section>`;
  }
  function wire(root, open) {
    (root || document).querySelectorAll('.conn .conn-fold').forEach(b => b.onclick = () => {
      const sec = b.closest('.conn'), f = !sec.classList.contains('folded');
      sec.classList.toggle('folded', f);
      try { localStorage.setItem(FOLD, f ? '1' : '0'); } catch (e) {}
      b.textContent = f ? 'Show' : 'Hide'; b.setAttribute('aria-expanded', !f);
      b.title = f ? 'show what goes in, what it made and what uses it' : 'fold to one line (kept for every job page)';
    });
    (root || document).querySelectorAll('.conn .conn-row[data-n]').forEach(a => a.onclick = e => {
      if (e.ctrlKey || e.metaKey || e.button === 1) return;            // a new tab: the link itself
      e.preventDefault(); open(a.dataset.n);
    });
  }
  return {html, wire, rolesIn, roleOf};
})();

// A job form's summary above Add to the queue: what the job will read (each
// chosen input job with its role), what it makes (the type's holds), the settings changed from their defaults, and
// where it runs - read from the form's own fields whenever they change, so it says what will be queued.
window.CelerisFormSum = (() => {
  const STYLE = `
  .fsum { flex: 1 1 100%; display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12.5px; color: var(--ink2); line-height: 1.5; }
  .fsum > span { min-width: 0; }
  .fsum b { color: var(--ink); font-weight: 600; }
  .fsum .fsk { color: var(--ink3); text-transform: uppercase; font-size: 10.5px; letter-spacing: .06em; margin-right: 6px; }
  .fsum .fsch { font-family: var(--mono, ui-monospace, monospace); font-size: 12px; }
  .fsum .fsno { color: var(--serious, #e5484d); }`;
  const fmtV = v => Array.isArray(v) ? v.join(', ') : String(v ?? '');
  function value(f) {
    const el = document.getElementById('f_' + f.name); if (!el) return undefined;
    if (el.type === 'checkbox') return el.checked;
    return el.value;
  }
  const same = (v, d) => {
    if (typeof d === 'boolean') return !!v === d;
    if (typeof d === 'number') return v !== '' && Number(v) === d;
    return fmtV(v).trim() === fmtV(d).trim();
  };
  function draw(t, box) {
    const ins = (t.inputs || []).map(i => {
      const el = document.getElementById('in_' + i.name); if (!el) return null;
      const refs = String(el.value || '').split(/[\s,;]+/).filter(Boolean).filter(r => r !== 'none');
      // an empty poses select stands for "from the particles job" (its first option, inputs.js posesOptions): the
      // option's own words, as the input card shows them - "Starting poses from: not chosen" sat under a card that said
      // "from the particles: 059" (LocalRefine, Class3D's Consensus poses)
      const own = !refs.length && el.tagName === 'SELECT' && el.selectedOptions[0] && el.selectedOptions[0].dataset.own ? el.selectedOptions[0].textContent.trim() : '';
      const role = String(i.label || i.name).replace(/\s+from$/i, '');
      if (own && /^from the particles: /.test(own))
        return `<b>${esc(own.replace(/^from the particles: /, '').replace(/ · .*/, ''))}</b> ${esc(own.replace(/^from the particles: [^·]*· ?/, ''))} <span class="muted">as ${esc(role)}, the particles' own</span>`;
      if (own) return `<span class="${/it has none|no common poses/.test(own) ? 'fsno' : ''}">${esc(role)}: ${esc(own)}</span>`;
      if (!refs.length) return i.optional ? null : `<span class="fsno">${esc(i.label || i.name)}: not chosen</span>`;
      return refs.map(r => {
        const [id, k] = r.split(':'), x = jobs.find(y => y.id === +id);
        return `<b>${esc(x ? x.name.slice(0, 3) : r)}</b> ${esc(x ? tname(x.type) : '')}${k ? ` class ${+k}` : ''} <span class="muted">as ${esc(String(i.label || i.name).replace(/\s+from$/i, ''))}</span>`;
      }).join(', ');
    }).filter(Boolean);
    const changed = (t.settings || []).filter(f => !/^(run_|settings_version$)/.test(f.name)).map(f => [f, value(f)])
      .filter(([f, v]) => v !== undefined && !same(v, f.default) && document.getElementById('f_' + f.name).type !== 'hidden');
    const ch = changed.slice(0, 4).map(([f, v]) => `<span class="fsch">${esc(f.label || f.name)} ${esc(typeof v === 'boolean' ? (v ? 'on' : 'off') : fmtV(v))}</span>`).join(', ')
      + (changed.length > 4 ? ` and ${changed.length - 4} more` : '');
    const holds = (t.holds || []).filter(h => h !== 'helix').map(h => ({images: 'particles', classes2d: '2D classes', halves: 'half maps', tilts: 'tilt series', modes: 'modes'}[h] || h));
    const ro = document.getElementById('f_runon');
    let where = ro && ro.selectedOptions[0] ? ro.selectedOptions[0].textContent.trim() : '';
    const hs = where && ro.value !== 'local' && typeof nodePickValue === 'function' ? nodePickValue('ro') || [] : [];
    if (hs.length) where += ` · node${hs.length > 1 ? 's' : ''} ${hs.join(', ')}`;     // (compute.js: the nodes chosen)
    box.innerHTML = [
      ins.length ? `<span><span class="fsk">Reads</span>${ins.join(' · ')}</span>` : '',
      holds.length ? `<span><span class="fsk">Makes</span>${esc(holds.join(', '))}</span>` : '',
      `<span><span class="fsk">Changed</span>${changed.length ? ch : 'defaults'}</span>`,
      where ? `<span><span class="fsk">Runs on</span>${esc(where)}</span>` : ''].filter(Boolean).join('');
  }
  function attach(t) {
    if (!document.getElementById('fsum-style')) { const s = document.createElement('style'); s.id = 'fsum-style'; s.textContent = STYLE; document.head.appendChild(s); }
    const run = document.getElementById('frun'), bar = run && run.closest('.frun'); if (!bar || !t) return;
    let box = document.getElementById('fsum');
    if (!box) { box = document.createElement('div'); box.id = 'fsum'; box.className = 'fsum'; box.setAttribute('aria-live', 'polite'); bar.prepend(box); }
    let tm = 0;
    const later = () => { clearTimeout(tm); tm = setTimeout(() => { if (document.body.contains(box)) draw(t, box); }, 120); };
    const form = document.querySelector('#main .form2');
    if (form) { form.addEventListener('input', later); form.addEventListener('change', later); }
    // an input chosen in the chooser sets a hidden field (no input event): watch the fields' values as well
    (t.inputs || []).forEach(i => { const el = document.getElementById('in_' + i.name); if (el) new MutationObserver(later).observe(el, {attributes: true, attributeFilter: ['value']}); });
    setTimeout(later, 300);                            // presets, drafts and the chooser's defaults fill in after the form
  }
  return {attach};
})();
