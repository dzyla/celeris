// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Structures panel of a model page (modelreport.js's Structures tab; Exemplar takes the same pane as a tab of its
// own): the counterpart of the Maps panel for atomic models. Every structure relevant to the job - this job's own model
// files (a Structor job: the refined model, the C-alpha trace, the model built before refinement, the pruned candidates),
// its input model, the project's other model jobs and the files in models/, a file or a PDB id added by hand - listed
// with its source job, chains and atoms; any of them shown beside the job's model, each with its own style (ribbon,
// C-alpha trace, sticks) and colour (one colour, by chain, by B, by Q, by its distance to another structure).
// The active structure is the job's own model: the page's numbers, residue list and Checks are its report's, and its row
// drives the page's own Model controls (Display > Model). The others are drawn by modelview.js setOthers (their own
// triangle soup and capsules, never picked), fetched when first shown (/api/project/modelstructs/trace: the structure on
// the page's voxel frame) and built once per style and colour; a superposition moves the built geometry (no rebuild).
// Superpose: one structure moved onto another, the whole model (chains paired by their sequences) or chain to chain
// (the chains picked on each side, in order), C-alphas paired by sequence alignment and fitted with ChimeraX matchmaker's
// pruning (modelstructs.compare); RMSD over the pruned pairs and over all, per chain pair; the move is a view transform
// kept in this browser (celeris-mr-structs-<job>), never written into a file - Save aligned copy writes one into models/.
// Compare: the same pairing without a move (structures already in one frame: a Structor job's trace, built and refined
// models), per residue C-alpha distance, and colour the structure by it.
//   CelerisModelStructs.attach({root, host, job, api, ov, active: {mode(), setMode(m), colour(), setColour(c), colours}})
//     -> {refresh, reload, state, rows, compare(a, b, opts), superpose(b, a, opts), show(id, on), close}
(function (root) {
'use strict';
const STYLE = `.ms-panel { display: flex; flex-direction: column; gap: 6px; font-size: 12px; min-width: 0; }
.ms-panel .ms-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 8px; }
.ms-panel .ms-head b { font-size: 12.5px; }
.ms-panel .ms-head .muted { color: var(--ink3, #889); font-size: 11.5px; }
.ms-panel select, .ms-panel input[type=text] { font-size: 11.5px; padding: 1px 3px; min-width: 0; }
.ms-panel details.ms-g > summary { cursor: pointer; font-weight: 600; font-size: 11.5px; color: var(--ink2, #9aa); padding: 2px 0; }
.ms-panel .ms-list { display: flex; flex-direction: column; gap: 3px; }
.ms-row { border: 1px solid transparent; border-radius: 7px; padding: 3px 5px; background: var(--well, rgba(127,127,127,.08)); min-width: 0; }
.ms-row.act { border-color: var(--data, #3aa6b9); }
.ms-row .l1 { display: flex; align-items: center; gap: 5px; min-width: 0; }
.ms-row .nm { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; cursor: pointer; border: 0; background: transparent; color: inherit; text-align: left; padding: 2px 0; font-size: 12px; }
.ms-row .sw { flex: none; width: 11px; height: 11px; border-radius: 3px; display: inline-block; box-shadow: inset 0 0 0 1px rgba(0,0,0,.35); }
.ms-row .sw.multi { background: linear-gradient(90deg, #46c2a8 33%, #c39bea 33% 66%, #a9cf5a 66%); }
.ms-row .sw.ramp { background: linear-gradient(90deg, #d33 0%, #eb3 50%, #39f 100%); }
.ms-row .tag { flex: none; font-size: 10.5px; color: var(--you, #d0a040); font-weight: 600; }
.ms-row .inf { color: var(--ink3, #889); font-size: 11px; overflow-wrap: anywhere; margin: 1px 0 0 20px; }
.ms-row .l2 { display: none; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin: 3px 0 0 20px; }
.ms-row.on .l2 { display: flex; }
.ms-row .l2 button { padding: 0 6px; font-size: 11px; line-height: 1.5; }
.ms-panel .ms-sec { border-top: 1px solid var(--line, rgba(127,127,127,.25)); padding-top: 6px; display: flex; flex-direction: column; gap: 5px; }
.ms-panel .ms-sec h5 { margin: 0; font-size: 12px; }
.ms-panel .ms-r { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; min-width: 0; }
.ms-panel .ms-r > select { flex: 1 1 8rem; width: 0; }
.ms-panel .ms-r label { display: inline-flex; align-items: center; gap: 3px; }
.ms-panel .ms-chips { display: flex; flex-wrap: wrap; gap: 3px; align-items: center; }
.ms-panel .ms-chips .l { color: var(--ink3, #889); font-size: 11px; min-width: 3.2em; }
.ms-panel .ms-chips button { padding: 0 6px; font-size: 11px; line-height: 1.6; border-radius: 10px; }
.ms-panel .ms-chips button.on { background: var(--data, #3aa6b9); color: #fff; border-color: transparent; }
.ms-panel .ms-res { font-size: 11.5px; line-height: 1.4; overflow-wrap: anywhere; }
.ms-panel .ms-res .ms-tw { overflow-x: auto; max-width: 100%; }
.ms-panel .ms-res table { border-collapse: collapse; font-size: 11px; margin-top: 3px; width: 100%; }
.ms-panel .ms-res td, .ms-panel .ms-res th { padding: 1px 4px; text-align: right; white-space: nowrap; }
.ms-panel .ms-res th { color: var(--ink3, #889); font-weight: 500; }
.ms-panel .ms-res td:first-child, .ms-panel .ms-res th:first-child { text-align: left; }
.ms-panel .ms-note { font-size: 11.5px; color: var(--ink3, #889); overflow-wrap: anywhere; min-height: 1em; }
.ms-panel .ms-note.err { color: var(--serious, #d0603a); }
.ms-panel .ms-addrow { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.ms-panel .ms-addrow input[type=text] { flex: 1 1 9rem; width: 0; }
.ms-panel .ms-addrow button { padding: 2px 7px; font-size: 11.5px; }`;
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) { return null; } return null; };
const COARSE_RES = 1500;                              // residues above which a shown structure gets a coarse moving-frame ribbon
const hexOf = c => '#' + c.map(x => x.toString(16).padStart(2, '0')).join('');

function attach(o) {
  const SP = root.CelerisStructPanel, G = root.CelerisModelGeom;
  if (!SP || !G || !o.ov || !o.ov.setOthers || !o.host) return null;
  if (!document.getElementById('ms-css')) { const s = document.createElement('style'); s.id = 'ms-css'; s.textContent = STYLE; document.head.appendChild(s); }
  const {job, api, ov} = o, A = o.active || {};
  const key = `celeris-mr-structs-${job}`;
  let groups = [], ent = new Map(), active = null, frame = {apix: 1, origin: [0, 0, 0]}, rows = [], added = [], alive = true;
  let cmp = null, busy = false, openRow = null, activeHidden = null, drawn = [], home = null, scoring = null;
  const traces = new Map(), loading = new Map(), built = new Map(), placed = new Map();
  const pick = {a: [], b: []};                               // chain to chain: the chains picked on each side, in order
  let form = {mob: '', tgt: '', mode: 'whole'};
  const el = document.createElement('section'); el.className = 'ms-panel'; el.id = 'mspanel'; el.setAttribute('aria-label', 'Structures');
  el.innerHTML = `<div class="ms-head"><b>Structures</b><span class="muted" id="mscount"></span></div>
    <div id="mslist"></div>
    <div class="ms-addrow pathin" data-upkind="model"><input type="text" id="mspath" placeholder="add: a model file of the project, or a PDB id" aria-label="a model to add" title="a model file of the project (a path inside it), a PDB id (6CVM) or an AlphaFold DB id (AF-P00722-F1, downloaded once into models/), then Enter; Upload… copies a file from this computer into models/"><button type="button" id="msbrowse" title="choose a model file of the project">Browse…</button><button type="button" id="msup" data-upload title="copy a .pdb / .cif file from this computer into the project (models/), then add it">Upload…</button></div>
    <div class="ms-sec" id="msalign"></div>
    <div class="ms-note" id="msnote" aria-live="polite"></div>`;
  o.host.innerHTML = ''; o.host.appendChild(el);
  const Q = s => el.querySelector(s);
  const note = (t, err = false) => { const n = Q('#msnote'); n.textContent = t || ''; n.classList.toggle('err', !!err); };
  const rowOf = id => rows.find(r => r.id === id);
  const nameOf = id => { const e = ent.get(id); return e ? e.name : String(id || '').split('/').pop(); };
  const shown = () => rows.filter(r => r.visible && r.id !== active);
  const save = () => ls(key, JSON.stringify({rows: rows.filter(r => r.id !== active).map(r => ({id: r.id, visible: r.visible, style: r.style, colour: r.colour, single: r.single, T: r.T, added: !!r.added, label: r.label})),
    added: added.map(e => ({id: e.id, name: e.name, chains: e.chains, atoms: e.atoms, residues: e.residues}))}));

  // ---------------------------------------------------------------- the list
  const meta = e => {
    if (!e) return '';
    const ch = e.chains || [], bits = [];
    if (e.job && e.group !== 'own') bits.push(`${e.job_type || 'job'} ${e.job}`);
    if (ch.length) bits.push(`${ch.length > 1 ? 'chains' : 'chain'} ${ch.slice(0, 12).join(', ')}${ch.length > 12 ? ` … (${ch.length})` : ''}`);
    if (e.atoms != null) bits.push(`${(+e.atoms).toLocaleString()} atoms`);
    if (e.residues != null) bits.push(`${(+e.residues).toLocaleString()} residues`);
    if (e.key_text) bits.push(e.key_text);
    if (e.error) bits.push(`unreadable: ${e.error}`);
    return bits.join(' · ');
  };
  const swatch = r => r.colour === 'single' ? `<span class="sw" style="background:${hexOf(SP.rgbOf(r.single))}"></span>` : `<span class="sw ${r.colour === 'chain' ? 'multi' : 'ramp'}"></span>`;
  const opts = (L, v) => L.map(([k, l]) => `<option value="${k}" ${k === v ? 'selected' : ''}>${esc(l)}</option>`).join('');
  const rowHtml = e => {
    const isA = e.id === active, r = rowOf(e.id), on = isA ? activeHidden === null : !!(r && r.visible);
    const st = traces.has(e.id) ? '' : loading.has(e.id) ? ' · loading…' : '';
    const moved = r && r.T && !SP.isIdentity(r.T) ? (() => { const m = SP.moveSize(r.T); return ` · moved ${m.deg.toFixed(1)}°, ${m.a.toFixed(1)} Å (view only)`; })() : '';
    const l2 = isA ? `<label title="the page's Model style (Display > Model)">Style <select data-a="asty">${opts([['ribbon', 'Ribbon'], ['trace', 'C-alpha trace'], ['sticks', 'Sticks']], A.mode ? A.mode() : 'ribbon')}</select></label>
        <label title="the page's Model colour (Display > Model)">Colour <select data-a="acol">${opts(A.colours || [['chain', 'Chain']], A.colour ? A.colour() : 'chain')}</select></label>`
      : r ? `<label>Style <select data-a="sty">${opts(SP.STYLES, r.style)}</select></label>
        <label>Colour <select data-a="col">${opts(SP.COLOURS.filter(([k]) => k !== 'dist' || (cmp && cmp.b === e.id)), r.colour)}</select></label>
        ${r.colour === 'single' ? `<select data-a="one" aria-label="the colour">${opts(SP.PALETTE.map(p => [p[0], p[1]]), r.single)}</select>` : ''}
        <button type="button" data-a="frame" title="centre the view on it">Centre</button>
        ${o.onActivate ? `<button type="button" data-a="mkact" ${scoring ? 'disabled' : ''} title="${e.id === home ? 'back to the job\'s own model and its report' : 'make it the active structure: the numbers, To check and the residue list become its own, scored in this job\'s map as the job\'s model was (computed once, in the background)'}">${e.id === home ? 'Back to the job\'s model' : 'Make active'}</button>` : ''}
        ${r.T && !SP.isIdentity(r.T) ? '<button type="button" data-a="reset" title="back where its file puts it">Reset position</button><button type="button" data-a="savecp" title="a copy of it as it is drawn now, in models/ (the original stays as it is)">Save aligned copy</button>' : ''}` : '';
    return `<div class="ms-row${isA ? ' act' : ''}${on && (isA || openRow === e.id) ? ' on' : ''}" role="listitem" data-id="${esc(e.id)}">
      <div class="l1"><input type="checkbox" data-a="vis" ${on ? 'checked' : ''} aria-label="show ${esc(e.name)}" title="shown / hidden">
        ${isA ? '<span class="sw multi"></span>' : r ? swatch(r) : '<span class="sw" style="opacity:.3"></span>'}
        <button type="button" class="nm" data-a="open" title="${esc(e.id)}">${esc(e.name)}</button>
        ${isA ? '<span class="tag" title="the page\'s numbers, residue list and Checks are this model\'s (its report)">active</span>' : ''}</div>
      <div class="inf">${esc(meta(e) + st + moved)}</div>
      <div class="l2">${l2}</div></div>`;
  };
  const draw = () => {
    if (!alive) return;
    const n = shown().length + (activeHidden === null ? 1 : 0);
    Q('#mscount').textContent = `${n} shown · ${ent.size} known`;
    const gs = groups.concat(added.length ? [{key: 'added', label: 'Added here', items: added}] : []);
    const openG = JSON.parse(ls(key + '-g') || '{}');
    Q('#mslist').innerHTML = gs.map(g => `<details class="ms-g" data-g="${g.key}" ${(openG[g.key] ?? (g.key === 'own' || g.key === 'input' || g.key === 'added')) || g.items.some(e => (rowOf(e.id) || {}).visible) ? 'open' : ''}>
      <summary>${esc(g.label)} <span class="muted">(${g.items.length})</span></summary><div class="ms-list" role="list">${g.items.map(rowHtml).join('') || '<span class="muted">none</span>'}</div></details>`).join('');
    Q('#mslist').querySelectorAll('details.ms-g').forEach(d => d.addEventListener('toggle', () => { const m = JSON.parse(ls(key + '-g') || '{}'); m[d.dataset.g] = d.open; ls(key + '-g', JSON.stringify(m)); }));
    Q('#mslist').querySelectorAll('.ms-row').forEach(rw => {
      const id = rw.dataset.id, A_ = a => rw.querySelector(`[data-a="${a}"]`);
      A_('vis').onchange = e => show(id, e.target.checked);
      A_('open').onclick = () => { if (id === active) return; const r = rowOf(id); if (!r || !r.visible) { show(id, true); openRow = id; return; } openRow = openRow === id ? null : id; draw(); };
      if (A_('asty')) A_('asty').onchange = e => { if (A.setMode) A.setMode(e.target.value); };
      if (A_('acol')) A_('acol').onchange = e => { if (A.setColour) A.setColour(e.target.value); };
      if (A_('sty')) A_('sty').onchange = e => setRow(id, {style: e.target.value});
      if (A_('col')) A_('col').onchange = e => setRow(id, {colour: e.target.value});
      if (A_('one')) A_('one').onchange = e => setRow(id, {single: e.target.value});
      if (A_('frame')) A_('frame').onclick = () => centre(id);
      if (A_('mkact')) A_('mkact').onclick = () => activate(id);
      if (A_('reset')) A_('reset').onclick = () => { setRow(id, {T: null}); if (cmp && cmp.b === id) { cmp = null; drawAlign(); } note(`${nameOf(id)}: back where its file puts it`); };
      if (A_('savecp')) A_('savecp').onclick = () => saveCopy(id);
    });
    drawAlign();
  };

  // ---------------------------------------------------------------- showing
  const fetchTrace = id => {
    if (traces.has(id)) return Promise.resolve(traces.get(id));
    if (loading.has(id)) return loading.get(id);
    const p = api(`/api/project/modelstructs/trace?job=${encodeURIComponent(job)}&id=${encodeURIComponent(id)}`).then(t => {
      if (!t || !t.xyz) throw new Error('no atoms');
      t.xyz = Float32Array.from(t.xyz); t.res = Int32Array.from(t.res); traces.set(id, t); return t;
    }).finally(() => loading.delete(id));
    loading.set(id, p); return p;
  };
  const geomKey = r => [r.style, r.colour, r.single, r.colour === 'dist' && cmp && cmp.b === r.id ? cmp.rev : ''].join('|');
  const chainOffset = id => { let k = 1; for (const r of rows) { if (r.id === id) break; if (r.visible) k += 3; } return k; };
  function partOf(r) {
    const T = traces.get(r.id); if (!T) return null;
    const gk = geomKey(r);
    let b = built.get(r.id);
    if (!b || b.key !== gk) {
      const t0 = performance.now();
      const rc = SP.residueColours(G, T, r.colour, {single: r.single, offset: chainOffset(r.id), dist: r.colour === 'dist' && cmp && cmp.b === r.id ? SP.distMap(cmp) : null});
      const sw = !!(ov.caps && ov.caps.software);           // (software rendering: a coarse ribbon for the moving frames too)
      b = {key: gk, part: SP.geometry(G, T, r.style, rc, {software: sw, coarse: sw && (T.ca || []).length > COARSE_RES}), ms: performance.now() - t0};
      built.set(r.id, b); placed.delete(r.id);
    }
    const tk = JSON.stringify(r.T || null);
    let p = placed.get(r.id);
    if (!p || p.key !== tk || p.src !== b) { p = {key: tk, src: b, part: moved(b.part, r.T)}; placed.set(r.id, p); }
    return p.part;
  }
  // the built geometry moved by a view transform (positions as atoms, normals and nothing else turned)
  function moved(part, T) {
    if (!T || SP.isIdentity(T)) return part;
    const n = SP.norm(T), R = n.R;
    const pos = SP.moveXyz(part.tris.pos, frame, T), nrm = Float32Array.from(part.tris.nrm);
    for (let i = 0; i + 2 < nrm.length; i += 3) { const x = part.tris.nrm[i], y = part.tris.nrm[i + 1], z = part.tris.nrm[i + 2]; nrm[i] = R[0] * x + R[1] * y + R[2] * z; nrm[i + 1] = R[3] * x + R[4] * y + R[5] * z; nrm[i + 2] = R[6] * x + R[7] * y + R[8] * z; }
    const geo = Float32Array.from(part.caps.geo), ends = new Float32Array(6 * part.caps.n);
    for (let k = 0; k < part.caps.n; k++) for (let c = 0; c < 6; c++) ends[6 * k + c] = part.caps.geo[9 * k + c];
    const me = SP.moveXyz(ends, frame, T);
    for (let k = 0; k < part.caps.n; k++) for (let c = 0; c < 6; c++) geo[9 * k + c] = me[6 * k + c];
    const out = {tris: Object.assign({}, part.tris, {pos, nrm}), caps: Object.assign({}, part.caps, {geo})};
    if (part.lo) {
      const ln = Float32Array.from(part.lo.nrm);
      for (let i = 0; i + 2 < ln.length; i += 3) { const x = part.lo.nrm[i], y = part.lo.nrm[i + 1], z = part.lo.nrm[i + 2]; ln[i] = R[0] * x + R[1] * y + R[2] * z; ln[i + 1] = R[3] * x + R[4] * y + R[5] * z; ln[i + 2] = R[6] * x + R[7] * y + R[8] * z; }
      out.lo = Object.assign({}, part.lo, {pos: SP.moveXyz(part.lo.pos, frame, T), nrm: ln});
    }
    return out;
  }
  let refreshing = 0;
  async function refresh() {
    if (!document.contains(el)) { alive = false; return; }   // (the page was drawn again: its view went with it)
    const my = ++refreshing, want = shown();
    await Promise.all(want.map(r => fetchTrace(r.id).catch(e => { note(`${nameOf(r.id)}: ${e.message}`, true); r.visible = false; })));
    if (!alive || my !== refreshing) return;
    const t0 = performance.now();
    const on = shown().filter(r => traces.has(r.id)), parts = on.map(partOf).filter(Boolean);
    ov.setOthers(parts.length ? SP.merge(parts) : null);
    drawn = on.map(r => r.id);
    el.dataset.geoms = (performance.now() - t0).toFixed(1);
    draw();
  }
  function show(id, on) {
    if (id === active) {
      if (!on && activeHidden === null) { activeHidden = A.mode ? A.mode() : 'ribbon'; if (A.setMode) A.setMode('off'); }
      else if (on && activeHidden !== null) { if (A.setMode) A.setMode(activeHidden === 'off' ? 'ribbon' : activeHidden); activeHidden = null; }
      draw(); return;
    }
    let r = rowOf(id);
    if (!r) {                                           // (a C-alpha-only file - a Structor trace - opens as a trace)
      const e = ent.get(id), caOnly = e && e.atoms && e.residues && e.atoms <= 1.2 * e.residues;
      r = SP.row(id, caOnly ? {style: 'trace'} : {}, rows); if (e && e.added) r.added = true; rows.push(r);
    }
    r.visible = !!on;
    if (on) openRow = id;
    save(); draw(); refresh();
  }
  function setRow(id, ch) { const r = rowOf(id); if (!r) return; Object.assign(r, ch); save(); refresh(); }
  function centre(id) {
    const T = traces.get(id), r = rowOf(id); if (!T || !ov.centreAt) return;
    const X = SP.moveXyz(T.xyz, frame, r && r.T), c = [0, 0, 0], n = X.length / 3;
    let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = X[3 * i + k]; c[k] += v / n; lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); }
    ov.centreAt(c, {span_a: Math.max(20, Math.max(...hi.map((h, k) => h - lo[k])) * (frame.apix || 1))});
  }

  // ---------------------------------------------------------------- superpose / compare
  const chainsOf = id => { const e = ent.get(id); return (e && e.chains) || (traces.get(id) ? [...new Set(traces.get(id).residues.chain)] : []); };
  const choices = (incActive) => [...(incActive && active ? [active] : []), ...rows.filter(r => r.visible && r.id !== active).map(r => r.id)];
  function drawAlign() {
    const box = Q('#msalign'); if (!box) return;
    const mobs = choices(false), tgts = choices(true);
    if (!mobs.includes(form.mob)) form.mob = mobs[0] || '';
    if (!tgts.includes(form.tgt) || form.tgt === form.mob) form.tgt = tgts.find(x => x !== form.mob) || '';
    const so = (L, v) => L.map(id => `<option value="${esc(id)}" ${id === v ? 'selected' : ''}>${esc(nameOf(id))}${id === active ? ' (active)' : ''}</option>`).join('');
    const chips = (side, id) => `<div class="ms-chips" data-side="${side}"><span class="l">${side === 'b' ? 'move' : 'onto'}</span>${chainsOf(id).map(c => { const k = pick[side].indexOf(c); return `<button type="button" data-ch="${esc(c)}" class="${k >= 0 ? 'on' : ''}" aria-pressed="${k >= 0}" title="chain ${esc(c)}${k >= 0 ? ` (pair ${k + 1})` : ''}">${esc(c)}${k >= 0 ? `<sup>${k + 1}</sup>` : ''}</button>`; }).join('') || '<span class="muted">no chains</span>'}</div>`;
    const ok = form.mob && form.tgt && form.mob !== form.tgt;
    box.innerHTML = `<h5>Superpose and compare</h5>
      ${mobs.length ? `<div class="ms-r"><label for="msmob">Move</label><select id="msmob" aria-label="the structure moved">${so(mobs, form.mob)}</select></div>
      <div class="ms-r"><label for="mstgt">onto</label><select id="mstgt" aria-label="the structure it is fitted onto">${so(tgts.filter(x => x !== form.mob), form.tgt)}</select></div>
      <div class="ms-r" role="radiogroup"><label><input type="radio" name="msmode-${esc(job)}" value="whole" ${form.mode === 'whole' ? 'checked' : ''}> whole model</label>
        <label title="pick the chains to pair, in order on each side: the first picked on one side pairs with the first on the other"><input type="radio" name="msmode-${esc(job)}" value="chain" ${form.mode === 'chain' ? 'checked' : ''}> chain to chain</label></div>
      ${form.mode === 'chain' && ok ? chips('b', form.mob) + chips('a', form.tgt) : ''}
      <div class="ms-r"><button type="button" class="go" id="msfit" ${ok && !busy ? '' : 'disabled'} title="C-alphas paired by sequence alignment (chains without a sequence: by distance), fitted by least squares with matchmaker's pruning (pairs beyond 2 Å dropped, at most 10 % a round). A view transform: the file stays as it is">Superpose</button>
        <button type="button" id="mscmp" ${ok && !busy ? '' : 'disabled'} title="the same pairing without moving anything: per residue C-alpha distance as the two are drawn now (models in one frame - a Structor trace, the built and the refined model)">Compare as placed</button></div>`
      : '<p class="ms-note">Show another structure (tick it above) to superpose it on this model or compare them.</p>'}
      <div class="ms-res" id="msres">${resultHtml()}</div>`;
    const m = Q('#msmob'), t = Q('#mstgt');
    if (m) m.onchange = e => { form.mob = e.target.value; pick.a = []; pick.b = []; drawAlign(); };
    if (t) t.onchange = e => { form.tgt = e.target.value; pick.a = []; pick.b = []; drawAlign(); };
    box.querySelectorAll(`input[name="msmode-${CSS.escape(job)}"]`).forEach(x => x.onchange = () => { form.mode = x.value; drawAlign(); });
    box.querySelectorAll('.ms-chips').forEach(cs => cs.querySelectorAll('[data-ch]').forEach(b => b.onclick = () => {
      const s = cs.dataset.side, c = b.dataset.ch, k = pick[s].indexOf(c);
      if (k >= 0) pick[s].splice(k, 1); else pick[s].push(c);
      drawAlign();
    }));
    if (Q('#msfit')) Q('#msfit').onclick = () => run(true);
    if (Q('#mscmp')) Q('#mscmp').onclick = () => run(false);
    if (Q('#msdist')) Q('#msdist').onclick = () => { if (cmp) setRow(cmp.b, {colour: 'dist'}); };
    if (Q('#msundo')) Q('#msundo').onclick = () => { if (cmp && cmp.before !== undefined) { setRow(cmp.b, {T: cmp.before}); note(`${nameOf(cmp.b)}: back where it was`); cmp = null; drawAlign(); } };
  }
  function resultHtml() {
    if (!cmp) return '';
    const c = cmp, f = SP.fmtA, pc = c.per_chain || [];
    const head = c.fit ? `<b>RMSD ${f(c.rmsd)}</b> over ${c.n_pruned} pruned C-alpha pairs (all ${c.n_pairs} pairs: ${f(c.rmsd_all)})`
      : `<b>C-alpha distance</b> as placed: RMSD ${f(c.rmsd_all)} over ${c.n_pairs} pairs, median ${f(c.median_a)}`;
    const within = c.within ? ` · within 1 / 2 / 3 Å: ${c.within['1']} / ${c.within['2']} / ${c.within['3']}` : '';
    return `<div>${esc(nameOf(c.b))} ${c.fit ? 'onto' : 'vs'} ${esc(nameOf(c.a))}: ${head}${esc(within)}${c.identity != null ? ` · sequence identity ${(100 * c.identity).toFixed(0)} %` : ''}</div>
      ${pc.length ? `<div class="ms-tw"><table><thead><tr><th>chains</th><th>paired by</th><th title="${c.fit ? 'pairs kept by the pruning / all pairs' : 'C-alpha pairs'}">pairs</th><th title="${c.fit ? 'over the pairs kept, then (all pairs)' : 'all pairs, as placed'}">RMSD</th></tr></thead><tbody>${pc.map(x => `<tr><td title="moved → onto">${esc(x.b)} → ${esc(x.a)}</td><td>${x.by === 'sequence' ? 'seq.' : esc(x.by)}${x.identity != null ? ` ${(100 * x.identity).toFixed(0)} %` : ''}</td><td>${c.fit ? `${x.n_pruned} / ${x.n_pairs}` : x.n_pairs}</td><td>${c.fit ? `${f(x.rmsd)} (${f(x.rmsd_all)})` : f(x.rmsd_all)}</td></tr>`).join('')}</tbody></table></div>` : ''}
      ${(c.notes || []).map(n => `<div class="muted">${esc(n)}</div>`).join('')}
      <div class="ms-r" style="margin-top:4px"><button type="button" id="msdist" title="colour ${esc(nameOf(c.b))} by each residue's C-alpha distance to its partner (blue 0 Å, red 3 Å or more; grey: no partner)">Colour by distance</button>${c.fit && c.before !== undefined ? '<button type="button" id="msundo" title="the moved structure back where it was before this superposition">Undo move</button>' : ''}</div>`;
  }
  async function run(fit) {
    if (busy) return;
    const a = form.tgt, b = form.mob;
    let cp = null;
    if (form.mode === 'chain') {
      try { cp = SP.chainPairs(pick.b, pick.a); } catch (e) { note(e.message, true); return; }
      if (!cp) { note('chain to chain: pick at least one chain on each side', true); return; }
      cp = cp.map(([x, y]) => [y, x]);                    // [a chain, b chain]
    }
    busy = true; drawAlign(); note(fit ? 'superposing…' : 'comparing…');
    try {
      const rb = rowOf(b), ra = a === active ? null : rowOf(a);
      const out = await api('/api/project/modelstructs/compare', {job, a, b, ta: ra && ra.T, tb: rb && rb.T, chain_pairs: cp, fit});
      out.rev = Date.now();
      if (fit && out.transform) { out.before = rb ? rb.T : null; if (rb) rb.T = out.transform; }
      cmp = out; save();
      note(fit ? `moved ${nameOf(b)} onto ${nameOf(a)} (in this view; its file is unchanged)` : '');
      await refresh();
    } catch (e) { note(e.message, true); }
    finally { busy = false; drawAlign(); }
  }
  async function saveCopy(id) {
    const r = rowOf(id); if (!r || !r.T) return;
    try {
      const out = await api('/api/project/modelstructs/save', {job, id, transform: r.T});
      note(`saved ${out.file} in models/ (the structure as drawn now)`);
      await reload();
    } catch (e) { note(e.message, true); }
  }

  // ---------------------------------------------------------------- another structure made active (o.onActivate: the
  // page mounts again on its report - modelstructs.report_state / start_report - or, the job's model, on the job's own)
  async function activate(id) {
    if (!o.onActivate || scoring) return;
    if (id === home) { o.onActivate(id, null, nameOf(id)); return; }
    scoring = id; draw();
    const t0 = Date.now(), url = `/api/project/modelstructs/report?job=${encodeURIComponent(job)}&id=${encodeURIComponent(id)}`;
    try {
      let s = await api('/api/project/modelstructs/report', {job, id});
      while (alive && s.state === 'running') {
        note(`scoring ${nameOf(id)} in this job's map… ${Math.round((Date.now() - t0) / 1000)} s (Q-scores, fit, geometry)`);
        await new Promise(r => setTimeout(r, 2000));
        s = await api(url);
      }
      if (!alive) return;
      if (s.state !== 'done') throw new Error(s.error || `the report of ${nameOf(id)} could not be made`);
      note('');
      o.onActivate(id, s.files, nameOf(id));
    } catch (e) { note(e.message, true); }
    finally { scoring = null; if (alive) draw(); }
  }

  // ---------------------------------------------------------------- adding
  const addSpec = async () => {
    const v = Q('#mspath').value.trim(); if (!v) return;
    note('adding…');
    try {
      const e = await api('/api/project/modelstructs/add', {job, spec: v});
      if (!ent.has(e.id)) { added.push(e); ent.set(e.id, e); }
      Q('#mspath').value = ''; note('');
      show(e.id, true);
    } catch (e) { note(e.message, true); }
  };
  Q('#mspath').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); addSpec(); } });
  Q('#mspath').addEventListener('change', addSpec);
  Q('#msbrowse').hidden = typeof pathDialog !== 'function'; Q('#msup').hidden = typeof uploadFile !== 'function';
  Q('#msbrowse').onclick = () => { if (typeof pathDialog === 'function') pathDialog(Q('#mspath'), 'file', '.cif,.pdb,.mmcif,.ent,.gz'); };
  Q('#msup').onclick = () => { if (typeof uploadFile === 'function') uploadFile(Q('#mspath'), Q('#msup'), 'model'); };

  // ---------------------------------------------------------------- loading
  async function reload() {
    let d;
    try { d = await api(`/api/project/modelstructs?job=${encodeURIComponent(job)}`); }
    catch (e) { note(`the structures could not be listed: ${e.message}`, true); return; }
    if (!alive) return;
    groups = d.groups || []; home = d.active; active = o.activeId || d.active; frame = d.frame || frame;
    ent = new Map(); for (const g of groups) for (const e of g.items) ent.set(e.id, e);
    let saved = {};
    try { saved = JSON.parse(ls(key) || '{}') || {}; } catch (e) { saved = {}; }
    added = (saved.added || []).filter(e => e && e.id && !ent.has(e.id)).map(e => Object.assign({group: 'added', added: true}, e));
    for (const e of added) ent.set(e.id, e);
    const keepT = new Map(rows.map(r => [r.id, r]));
    rows = SP.normalize(saved.rows || [], [...ent.keys()]).filter(r => r.id !== active);
    for (const r of rows) { const k = keepT.get(r.id); if (k) Object.assign(r, {visible: k.visible, T: k.T}); }
    draw(); refresh();
  }
  reload();
  return {
    refresh, reload, show, compare: (a, b, opt = {}) => { form = {mob: b, tgt: a, mode: opt.mode || 'whole'}; pick.a = opt.a || []; pick.b = opt.b || []; return run(false); },
    superpose: (b, a, opt = {}) => { form = {mob: b, tgt: a, mode: opt.mode || 'whole'}; pick.a = opt.a || []; pick.b = opt.b || []; return run(true); },
    activate, get state() { return {active, home, scoring, rows: rows.map(r => Object.assign({}, r)), groups: groups.map(g => ({key: g.key, label: g.label, ids: g.items.map(e => e.id)})), cmp, others: ov.others, drawn: drawn.slice(), ms: +(el.dataset.geoms || 0), busy}; },
    close() { alive = false; try { ov.setOthers(null); } catch (e) { /* the view is gone */ } el.remove(); },
  };
}
root.CelerisModelStructs = {attach};
})(typeof self !== 'undefined' ? self : this);
