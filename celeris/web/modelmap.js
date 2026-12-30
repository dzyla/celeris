// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Maps panel of a model page (modelreport.js; Exemplar puts it in its Maps tab): the maps loaded for the job, each drawn
// with its own contour level, colour, B and visibility, the one the 3D view holds, and the one the model editor refines
// against. Data: /api/project/modelzone/maps | map | mapbox | mapspanel (modelzone_api.py -> modelmaps.py); the panel's
// state (mappanel.js, pure) is kept on the server per job (maps_panel.json), so a reload or another browser opens the same
// maps; the browser keeps viewing preferences only.
//   CelerisModelMap.attach({bar, root, job, api, vw, ov, sigmaOf, levelNow, setLevel, editable, editor, levelNote})
//     bar: the Density row of the page's bar; root: the page (finds #v3m, the viewer's map menu, and #mrdisp, the Display
//     pane the panel goes in); editor(): the model editor (modeledit.js) or null; returns {apply, stats, state, panel, add,
//     remove, setTarget, setStyle, setVisible, setLevel, setColour, setB, wheel, target, second, secondState, close}
// Every map is put on the job's map grid by the server (resampled exactly, mirrored when the job's map is), so atoms, the
// view and the editor stay in one frame. B < 0 sharpens (low-passed at the map's resolution), B > 0 blurs.
// Rendering: the 3D view raymarches one map at a time - the view's map, drawn as a solid / transparent surface (style
// surface) or as Coot's mesh (style mesh, the Density bar's Mesh) at the view's level. Every other visible map is a mesh
// of its own (modelview.js setMeshLayer 'mm:<id>'): within the map radius about the view's centre, its own float32
// sub-box (radius + 6 A margin, fetched again only when the centre has left the margin, the radius, B or sampling changed
// and the view is not moving; one fetch at a time across the maps), extracted at its own level (sigma x the standard
// deviation of the map file, from zero) in its own colour; a level change only extracts again (~2-10 ms). The difference map of the present model
// (the editor's op difference) is a row too: +level green, -level red, in its noise (z).
// Shared by every map, by design: the map radius (Density bar: one sphere about the view's centre in the renderer), the
// mesh sampling (Coot's map sampling rate: the grid of every mesh, display only) and the mesh's width / depth cue / Fine
// (Display). Per map: B (each row is its own prepared file: the same map sharpened and blurred are two rows), level,
// colour, visibility, style.
// Refine against: one row is the editor's target (radio); a change is an undoable edit on the server
// (modelzone.target_entry), refused while an edit is open; a use_half job refines against its own half only. Validation
// numbers (Q, CC mask, the checks) stay measured in the job's map: a separate scoring map would leave the job-start ->
// now comparison and the fix queue without one reference.
(function (root) {
'use strict';
const STYLE = `.mm-panel { display: flex; flex-direction: column; gap: 6px; font-size: 12px; min-width: 0; }
.mm-panel .mm-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; }
.mm-panel .mm-head b { font-size: 12.5px; }
.mm-panel .mm-head label { display: inline-flex; gap: 4px; align-items: center; color: var(--ink2, #9aa); margin-left: auto; }
.mm-panel select, .mm-panel input[type=number], .mm-panel input[type=text] { font-size: 11.5px; padding: 1px 3px; min-width: 0; }
.mm-panel .mm-tgt { color: var(--ink2, #9aa); font-size: 11.5px; line-height: 1.35; overflow-wrap: anywhere; }
.mm-panel .mm-tgt b { color: var(--ink, inherit); font-weight: 600; }
.mm-panel .mm-list { display: flex; flex-direction: column; gap: 3px; }
.mm-row { border: 1px solid transparent; border-radius: 7px; padding: 3px 5px; background: var(--well, rgba(127,127,127,.08)); min-width: 0; }
.mm-row.on { border-color: var(--data, #3aa6b9); }
.mm-row .l1 { display: flex; align-items: center; gap: 5px; min-width: 0; }
.mm-row .nm { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; cursor: pointer; border: 0; background: transparent; color: inherit; text-align: left; padding: 2px 0; font-size: 12px; }
.mm-row .sw { flex: none; width: 11px; height: 11px; border-radius: 3px; display: inline-block; box-shadow: inset 0 0 0 1px rgba(0,0,0,.35); }
.mm-row .sw.diff { background: linear-gradient(90deg, #3bd16e 50%, #ff5252 50%); }
.mm-row .sg { width: 4.4em; flex: none; }
.mm-row .tg { flex: none; display: inline-flex; align-items: center; gap: 2px; font-size: 11px; color: var(--ink2, #9aa); }
.mm-row .tg.on { color: var(--you, #d0a040); font-weight: 600; }
.mm-row .x, .mm-row .mv { flex: none; padding: 0 5px; font-size: 11px; line-height: 1.5; }
.mm-row .l2 { display: none; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin-top: 3px; }
.mm-row.on .l2 { display: flex; }
.mm-row .l2 input[type=range] { width: 6.5rem; min-width: 0; }
.mm-row .l2 label { display: inline-flex; align-items: center; gap: 3px; }
.mm-row .l2 .bv { width: 4.2em; }
.mm-row .inf { flex: 1 1 100%; color: var(--ink3, #889); font-size: 11px; overflow-wrap: anywhere; }
.mm-row.hid .nm { opacity: .55; }
.mm-panel .mm-add { display: flex; flex-direction: column; gap: 4px; border-top: 1px solid var(--line, rgba(127,127,127,.25)); padding-top: 6px; }
.mm-panel .mm-addrow { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; min-width: 0; }
.mm-panel .mm-addrow select, .mm-panel .mm-addrow input[type=text] { flex: 1 1 9rem; min-width: 0; width: 0; }
.mm-panel .mm-addrow button { padding: 2px 7px; font-size: 11.5px; }
.mm-panel .mm-note { font-size: 11.5px; color: var(--ink3, #889); overflow-wrap: anywhere; min-height: 1em; }
.mm-panel .mm-note.err { color: var(--serious, #d0603a); }`;
const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) { return null; } return null; };
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const MARGIN_A = 6;                                     // modelmaps.MARGIN_A: the sub-box reaches this far past the radius
const project = u => (typeof withProject === 'function' ? withProject(u) : u);   // (dash.js)
const hdrs = () => (typeof PROJECT !== 'undefined' && PROJECT ? {'X-Celeris-Project': encodeURIComponent(PROJECT)} : {});   // (dash.js)
const EMPTY = new Float32Array(0);
const DIFF_COL = {'+': [0.23, 0.82, 0.43], '-': [1.0, 0.32, 0.32]};

async function getBox(job, key, b, c, r, sm, s) {
  const u = `/api/project/modelzone/mapbox?job=${encodeURIComponent(job)}&key=${encodeURIComponent(key)}&b=${b}&x=${c[0].toFixed(2)}&y=${c[1].toFixed(2)}&z=${c[2].toFixed(2)}&r=${r}&smooth=${sm}&s=${s}`;
  const t0 = performance.now(), resp = await fetch(project(u), {headers: hdrs()});
  if (!resp.ok) { let d = ''; try { d = (await resp.json()).detail; } catch (e) { /* not json */ } throw new Error(d || resp.statusText); }
  const ab = await resp.arrayBuffer(), dv = new DataView(ab), hl = dv.getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, hl)));
  return {head, data: new Float32Array(ab, 4 + hl, (ab.byteLength - 4 - hl) / 4), ms: performance.now() - t0, server_ms: +(resp.headers.get('X-Server-Ms') || 0), bytes: ab.byteLength};
}

function attach(o) {
  const {bar, root: page, job, api, vw, ov} = o;
  const PM = root.CelerisMapPanel;
  if (!PM) return null;
  if (!document.getElementById('mr-map-css')) { const s = document.createElement('style'); s.id = 'mr-map-css'; s.textContent = STYLE; document.head.appendChild(s); }
  const editable = o.editable !== false;
  const legacyKey = `celeris-mr-map-${job}`;
  const viewKey = 'celeris-mr-surface';                 // (viewing preference: solid or transparent for a surface)
  let panel = PM.defaults(), choices = [], samplings = [], workHalf = 0, applied = {map: 'job', b: 0}, loaded = false, alive = true, refName = null;
  let surfMode = ls(viewKey) === 'solid' ? 'solid' : 'transparent';
  const rt = {};                                        // per row id: {info (prepare's answer), box, lastL, lastFine, seg, path, rev, err}
  const R_ = id => (rt[id] = rt[id] || {});
  const el = document.createElement('section'); el.className = 'mm-panel'; el.id = 'mmpanel'; el.setAttribute('aria-label', 'Maps');
  el.innerHTML = `<div class="mm-head"><b>Maps</b><span class="mm-count" id="mmcount"></span>
      <label title="the grid of every mesh: the map interpolated in Fourier space (values and rmsd unchanged, so a level in σ means the same) on a grid 1.5 - 3 times finer, as Coot's map sampling rate (Emsley et al. 2010). Display only: the editor refines on the map's own grid, and the solid / transparent surface stays on it">Mesh sampling <select id="mmsamp"><option value="1">×1</option></select></label></div>
    <div class="mm-tgt" id="mmtgt" aria-live="polite"></div>
    <div class="mm-list" id="mmlist" role="list"></div>
    <div class="mm-add">
      <div class="mm-addrow"><select id="mmadd" aria-label="a map to add" title="this job's map, its refinement's sharpened / unmasked / half maps, Sharpen and DensityModify of it, any map of the project, or the difference map of the present model: each put on this job's map grid"></select><button type="button" id="mmaddgo">Add</button></div>
      <div class="mm-addrow"><button type="button" id="mmsh" title="the chosen map again, sharpened by B −60 Å² (low-passed at the map's resolution), as a mesh of its own">+ Sharpened</button><button type="button" id="mmbl" title="the chosen map again, blurred by B +80 Å², as a mesh of its own">+ Blurred</button></div>
      <div class="mm-addrow pathin" data-upkind="map"><input type="text" id="mmpath" placeholder="a map file in the project (.mrc, .map)" aria-label="a map file to add" title="a map file of the project (a path inside it), then Enter; Upload… copies one from this computer into the project (uploads/maps/)"><button type="button" id="mmbrowse" title="choose a map file of the project">Browse…</button><button type="button" id="mmup" title="copy a .mrc / .map file from this computer into the project (uploads/maps/), then add it">Upload…</button></div>
    </div>
    <div class="mm-note" id="mmnote" aria-live="polite"></div>`;
  const host = page.querySelector('#mrdisp');
  if (host) host.prepend(el); else bar.after(el);
  const Q = s => el.querySelector(s);
  const note = (t, err = false) => { const n = Q('#mmnote'); n.textContent = t || ''; n.classList.toggle('err', !!err); };
  const editor = () => (o.editor && o.editor()) || null;
  const viewRow = () => PM.byId(panel, panel.view);
  const sigmaNow = () => { const v = o.levelNow(), s = o.sigmaOf(); return v !== null && s ? v / s : null; };
  const nameOf = r => {
    if (!r) return '';
    if (r.key === PM.DIFF) return 'difference map (model)';
    const c = choices.find(x => x.key === r.key);
    const base = r.key === 'job' ? (workHalf ? `half map ${workHalf} (this job's)` : "this job's map") : (c ? c.label : (r.label || r.key.split('/').pop()));
    return base + (r.b ? ` · B ${r.b > 0 ? '+' : '−'}${Math.abs(r.b)}` : '');
  };
  const tellHeader = (t, pending) => { try { window.dispatchEvent(new CustomEvent('celeris-map-target', {detail: {job, target: t, pending: !!pending, from: 'panel'}})); } catch (e) { /* old browsers */ } };

  // ---------------------------------------------------------------- saving (the server keeps the panel per job)
  // (the save goes to the project the panel was opened in - dash.js api.bound: sent as the panel closes, the tab may
  // show another project by then, where a job of the same name would take this panel)
  const apiKept = typeof api.bound === 'function' ? api.bound() : api;
  let saveT = 0, saving = null, saveDue = false;
  const snapshot = () => {
    const p = PM.stored(panel), v = p.maps.find(r => r.id === panel.view), s = sigmaNow();
    if (v && s !== null && isFinite(s)) v.sigma = +s.toFixed(3);
    p.target_pending = !!panel.target_pending;
    return p;
  };
  const saveNow = async () => {
    clearTimeout(saveT); saveDue = false;
    if (!loaded || !alive) return;
    const body = {job, panel: snapshot()};
    try { saving = apiKept('/api/project/modelzone/mapspanel', body); await saving; }
    catch (e) { if (alive) note(`the maps could not be kept: ${e.message}`, true); }      // (closed: the page is gone, or its job)
    finally { saving = null; }
  };
  const save = (ms = 600) => { clearTimeout(saveT); saveDue = true; saveT = setTimeout(saveNow, ms); };

  // ---------------------------------------------------------------- drawing the list
  const COLOPTS = PM.PALETTE.map(([k, l]) => `<option value="${k}">${esc(l)}</option>`).join('');
  const levelText = r => {
    if (r.id === panel.view) { const s = sigmaNow(); return s === null ? '' : s.toFixed(2); }
    return r.sigma === null ? (r.key === PM.DIFF ? '3' : '1') : String(r.sigma);
  };
  const infoText = r => {
    const I = R_(r.id).info, c = choices.find(x => x.key === r.key), bits = [];
    if (r.key === PM.DIFF) { const d = R_(r.id).diff; bits.push(d ? `${d.n_blobs} blobs · ${d.halves ? 'half maps\' noise' : 'no half maps'} · level in z` : (editor() ? 'computed when shown' : 'needs the model editor')); return bits.join(' · '); }
    if (c && c.group) bits.push(c.group === 'This job' ? 'this job' : c.group === 'Its refinement' ? `its refinement (${c.what || c.kind || ''})` : `${c.job || 'project'}${c.what ? ` · ${c.what}` : ''}`);
    else if (r.key !== 'job') bits.push('a file of the project');
    const res = c && c.resolution_a; if (res) bits.push(`${(+res).toFixed(2)} Å`);
    if (I) {
      if (r.key !== 'job' && I.cc_job != null) bits.push(`cc ${(+I.cc_job).toFixed(2)} with the job's map`);
      if (I.flipped) bits.push('mirrored as the job\'s map'); if (I.resampled) bits.push('resampled onto its grid');
    }
    if (r.id === panel.view) bits.push(r.style === 'surface' ? `the 3D view's ${ov.surface === 'solid' ? 'solid' : 'transparent'} surface` : "the 3D view's mesh");
    if (R_(r.id).err) bits.push(R_(r.id).err);
    return bits.join(' · ');
  };
  const draw = () => {
    if (!alive) return;
    Q('#mmcount').textContent = `${panel.maps.length} of ${PM.MAX}`;
    const t = PM.byId(panel, panel.target_id);
    Q('#mmtgt').innerHTML = !editable ? 'Q-score and CC mask are measured in the job\'s map.'
      : `Refining against: <b>${esc(t ? nameOf(t) : (applied.label || "the job's map"))}</b>${panel.target_pending ? ' (applied when the editor starts)' : ''}. Q, CC mask and the checks are measured in the job's map.`;
    Q('#mmlist').innerHTML = panel.maps.map((r, k) => {
      const isT = r.id === panel.target_id, isV = r.id === panel.view, diff = r.key === PM.DIFF;
      const canT = editable && !diff && !(workHalf && r.key !== 'job');
      return `<div class="mm-row${r.id === panel.active ? ' on' : ''}${r.visible ? '' : ' hid'}" role="listitem" data-id="${r.id}">
        <div class="l1"><input type="checkbox" data-a="vis" ${r.visible ? 'checked' : ''} aria-label="show ${esc(nameOf(r))}" title="shown / hidden">
          <span class="sw${diff ? ' diff' : ''}" style="${diff ? '' : `background:${PM.hex(r.colour)}`}"></span>
          <button type="button" class="nm" data-a="pick" title="${esc(nameOf(r))}${isV ? ' - in the 3D view' : ''}: choose it (the wheel and + / − then set its level)">${isV ? '◉ ' : ''}${esc(nameOf(r))}</button>
          <input type="number" class="sg" data-a="sg" step="0.1" value="${esc(levelText(r))}" aria-label="contour level (σ)" title="contour level in the map file's standard deviation (σ)${diff ? '; the difference map: z, at + and −' : ''}">σ
          ${editable ? `<label class="tg${isT ? ' on' : ''}" title="${canT ? 'Refine against this map: Live, Refine zone, rotamers and waters use it (an edit of its own: Undo goes back)' : diff ? 'the difference map is never refined against' : 'this job refined against one half map: other maps hold the other half (its FSC_free test)'}"><input type="radio" name="mmtg-${esc(job)}" data-a="tg" ${isT ? 'checked' : ''} ${canT ? '' : 'disabled'} aria-label="refine against ${esc(nameOf(r))}">refine</label>` : ''}
          <button type="button" class="x" data-a="rm" ${isT || (!diff && panel.maps.filter(x => x.key !== PM.DIFF).length <= 1) ? 'disabled' : ''} title="${isT ? 'the map refined against stays: choose another first' : 'remove it from the panel'}" aria-label="remove ${esc(nameOf(r))}">✕</button></div>
        <div class="l2"><label title="contour level (σ)"><input type="range" data-a="sgr" min="${diff ? 1 : -2}" max="${diff ? 10 : 8}" step="0.05" value="${esc(levelText(r) || (diff ? 3 : 1))}" aria-label="level"></label>
          ${diff ? '' : `<label title="B factor (Å²): negative sharpens (low-passed at the map's resolution), positive blurs; applied on Enter / leaving the field">B <input type="number" class="bv" data-a="b" min="-400" max="400" step="10" value="${r.b}"></label>`}
          <label title="colour of its mesh (and of the surface for the 3D view's map)"><select data-a="col" ${diff ? 'disabled' : ''} aria-label="colour">${COLOPTS}</select></label>
          <label title="mesh: drawn as lines within the map radius; surface: the 3D view's raymarched solid / transparent surface (one map at a time - choosing it moves the 3D view to this map)"><select data-a="sty" aria-label="style"><option value="mesh">mesh</option><option value="surface" ${diff ? 'disabled' : ''}>surface</option></select></label>
          <button type="button" class="mv" data-a="up" ${k === 0 ? 'disabled' : ''} title="up: drawn over the maps below it where their lines coincide">▲</button><button type="button" class="mv" data-a="dn" ${k === panel.maps.length - 1 ? 'disabled' : ''} title="down">▼</button>
          ${!isV && !diff ? '<button type="button" class="mv" data-a="view" title="the 3D view holds this map (as a mesh, or as the surface with style surface)">to view</button>' : ''}
          <span class="inf">${esc(infoText(r))}</span></div></div>`;
    }).join('');
    for (const r of panel.maps) { const row = Q(`.mm-row[data-id="${r.id}"]`); const c = row && row.querySelector('[data-a="col"]'); if (c) c.value = r.colour; const s = row && row.querySelector('[data-a="sty"]'); if (s) s.value = r.style; }
    Q('#mmaddgo').disabled = Q('#mmsh').disabled = Q('#mmbl').disabled = panel.maps.length >= PM.MAX;
    Q('#mmsamp').value = String(panel.sampling);
    layerOrder();
  };
  const refreshLevels = () => {                         // (the view's level moves with its slider and the wheel)
    const r = viewRow(); if (!r) return;
    const row = Q(`.mm-row[data-id="${r.id}"]`); if (!row) return;
    const s = sigmaNow(); if (s === null) return;
    const n = row.querySelector('[data-a="sg"]'), g = row.querySelector('[data-a="sgr"]');
    if (n && document.activeElement !== n) n.value = s.toFixed(2);
    if (g && document.activeElement !== g) g.value = s.toFixed(2);
  };

  // ---------------------------------------------------------------- the menu of maps to add
  const fillAdd = () => {
    const groups = new Map();
    for (const c of choices) { if (!groups.has(c.group)) groups.set(c.group, []); groups.get(c.group).push(c); }
    Q('#mmadd').innerHTML = [...groups].map(([g, list]) => `<optgroup label="${esc(g)}">${list.map(c => `<option value="${esc(c.key)}" title="${esc(c.what ? c.what + ' · ' : '')}${esc(c.job || '')}${c.box ? ` · ${c.box} px at ${(+c.apix).toFixed(3)} Å` : ''}">${esc(c.label)}${c.resolution_a ? ` · ${(+c.resolution_a).toFixed(2)} Å` : ''}</option>`).join('')}</optgroup>`).join('')
      + (editable && !workHalf ? `<optgroup label="The model"><option value="${PM.DIFF}" title="the map minus the present model's map, scaled per resolution band, in the half maps' noise: green where the map holds density the model does not explain, red where the model has atoms the map does not support">difference map (model)</option></optgroup>` : '');
    const browse = Q('#mmbrowse'), up = Q('#mmup');
    browse.hidden = typeof pathDialog !== 'function' || !!workHalf; up.hidden = typeof uploadFile !== 'function' || !!workHalf;
    Q('#mmpath').closest('.mm-addrow').hidden = !!workHalf;
  };

  // ---------------------------------------------------------------- the view's map: the server's file in the viewer, the level kept in sigma
  const stats = {fetches: 0, fetch_ms: null, server_ms: null, extract_ms: null, segments: 0, polygons: 0, dropped: 0, clipped: false, box: null, level: null, layers: {}};
  const cur = {key: 'job', b: 0, s: 1, rel: null, info: null, shown: {key: 'job', b: 0, rel: null, s: 1}};
  let gen = 0, viewLoads = 0;                          // (viewLoads: the view's map changing - its lines come after)
  const loadView = async (...a) => { viewLoads++; try { return await loadView0(...a); } finally { viewLoads--; } };
  const loadView0 = async ({sigma} = {}) => {
    const v = viewRow(); if (!v) return null;
    const g = ++gen, keepSig = sigma ?? (v.sigma ?? sigmaNow());
    const k = v.key, b = v.b, s = panel.sampling;
    cur.key = k; cur.b = b; cur.s = s;
    note('preparing the map…');
    let r;
    try { r = await api('/api/project/modelzone/map', {job, key: k, b}); }
    catch (e) { if (g === gen) { R_(v.id).err = `could not prepare it: ${e.message}`; note(`could not prepare ${nameOf(v)}: ${e.message}`, true); draw(); } return null; }
    if (g !== gen) return null;
    R_(v.id).info = r; R_(v.id).err = '';
    Object.assign(cur, {rel: r.rel, info: r});
    const name = r.rel.split('/').pop(), vs = page.querySelector('#v3m');
    if (vs) {
      let opt = [...vs.options].find(x => x.value === r.rel);
      if (!opt) { opt = new Option(k === 'job' && !b ? name : `${r.label || name}${b ? ` B ${b > 0 ? '+' : ''}${b}` : ''}`, r.rel); vs.add(opt); }
      if (vs.value !== r.rel || !(vw.head && vw.head.name === name)) { vs.value = r.rel; vs.dispatchEvent(new Event('change')); }
    }
    for (let i = 0; i < 600 && !(vw.head && vw.head.name === name && !vw.head.preview); i++) { await sleep(100); if (g !== gen) return null; }
    if (keepSig !== null && keepSig !== undefined && isFinite(keepSig)) { const sg = o.sigmaOf(); if (sg) o.setLevel(keepSig * sg); }
    cur.shown = {key: k, b, rel: r.rel, s}; box = null; lastLevel = null;
    note(`${nameOf(v)} in the 3D view · ${(+r.seconds || 0).toFixed(r.seconds < 0.1 ? 2 : 1)} s${r.cached ? ' (cached)' : ''}`);
    draw();
    return r;
  };
  // (tests, the check scripts and older callers: the view's map set to this key and B)
  const apply = async (k, b, opts = {}) => {
    const v = viewRow(), old = {key: v.key, b: v.b};
    if (opts.s !== undefined) panel.sampling = PM.SAMPLINGS.includes(+opts.s) ? +opts.s : 1;
    v.key = k || 'job'; v.b = Math.round(+b || 0); R_(v.id).info = null;
    if (v.id === panel.target_id && editable && (v.key !== old.key || v.b !== old.b)) {      // (the view's map is the target)
      try { await retarget(v); }
      catch (e) { Object.assign(v, old); note(`${nameOf(v)}: ${e.message}`, true); draw(); return null; }
    }
    draw(); save();
    return loadView({sigma: opts.sigma});
  };

  // ---------------------------------------------------------------- the view's mesh: a sub-box, extracted at the view's level
  let box = null, fetching = false, boxFailed = false, lastLevel = null, lastFine = false, lastCut = '', lastSet = '', viewHidden = false;
  // the lines' cut about the view's centre (PM.meshCut: exact at the map radius at rest, the margin while it moves)
  let prevC = null;
  const atRest = c => { const r = PM.centreRests(prevC, c); prevC = c.slice(); return r; };
  const cutOf = (B, fine, c, rest, ap, style) => PM.meshCut(B, {fine, centre: c, rest, apix: ap, radius_a: ov.mapRadius, margin_a: MARGIN_A, style});
  // the mesh's style: the page's setting (mapmesh.js style(): Automatic, Triangles, Grid contours); Automatic by the
  // drawn region's cells alone (PM.meshCells at the Fine step, known before the lines are made; mapmesh.js autoStyle).
  // page._meshShown hears what the view's lines use
  let shownWas = '';
  const styleSet = () => window.CelerisMapMesh.style();
  // one mesh's lines now (last: the ones made - {ok, L, fine, ck, set}; ext(src, opts): makes them) -> {sty, keep: true}
  // (the lines made stand) or {sty, res, ck, set, cells}
  const linesFor = (B, fine, c, rest, ap, L, last, ext) => {
    const set = styleSet(), cells = PM.meshCells(B, {fine, apix: ap, radius_a: ov.mapRadius}), sty = window.CelerisMapMesh.autoStyle(set, cells);
    const cut = cutOf(B, fine, c, rest, ap, sty);
    if (last.ok && L === last.L && fine === last.fine && cut.key === last.ck && set === last.set) return {sty, keep: true};
    // Fine: the sub-box resampled at half a voxel (Catmull-Rom, made once per box) - smoother contours on the same grid
    // planes (grid) or the finer triangle mesh (triangles); a sampled map's box is already on its finer grid (step 1 / s)
    if (fine && !B.fine) B.fine = window.CelerisMapMesh.refine2(B.data, B.size);
    const src = fine ? B.fine : {data: B.data, size: B.size};
    return {sty, res: ext(src, cut.opts), ck: cut.key, set, cells, clip: !!cut.opts.clip};
  };
  const shown = sty => {                                // (the setting and the style the view's lines are drawn in)
    const set = window.CelerisMapMesh ? styleSet() : 'auto', k = `${set}:${sty || ''}`;
    if (k === shownWas) return;
    shownWas = k; stats.style = sty || null; stats.style_setting = set;
    if (typeof page._meshShown === 'function') page._meshShown({setting: set, style: sty || null});
  };
  // (the model view told whether this page's lines are on their way: it makes the whole map's own meanwhile only when not)
  const coming = on => { if (ov.linesComing) ov.linesComing(on); };
  // lines this page gives in the mesh look (a map radius; a solid / transparent surface too: on to the mesh, none of the
  // whole map's are made before its own come)
  const mine = () => !boxFailed && ov.mapRadius > 0 && !!window.CelerisMapMesh;
  // (only the page's own lines are released: ok; the shown map's own - meshLines.auto - stay as they are, not remade)
  const off = () => { if (ov.meshLines && ov.meshLines.ok) ov.setMeshLines(null, 0); lastLevel = null; };
  // the 3D view's smoothing of a rough map (gallery.volume_payload: a Gaussian of one shown voxel, its Smooth tick): the
  // mesh's box is smoothed the same on the server, so mesh and solid / transparent surface agree at a level
  const smoothOf = () => { const h = vw.head; return h && h.smooth_a > 0 ? +h.smooth_a : 0; };
  const shownName = () => (cur.shown.rel ? cur.shown.rel.split('/').pop() : refName);
  const fetchBox = async (c, r) => {
    fetching = true;
    const sm = smoothOf(), sh = cur.shown, want = {key: sh.key, b: sh.b, s: panel.sampling, r, sm};
    try {
      const x = await getBox(job, sh.key, sh.b, c, r, sm, panel.sampling);
      if (sh !== cur.shown || want.s !== panel.sampling) return;
      box = Object.assign(want, {centre: c.slice(), start: x.head.start, size: x.head.size, apix: x.head.apix, step: x.head.step > 0 ? +x.head.step : 1, sampling: x.head.sampling || 1, data: x.data});
      Object.assign(stats, {fetches: stats.fetches + 1, fetch_ms: +x.ms.toFixed(1), server_ms: x.server_ms, box: x.head.size, step: box.step, sampling: box.sampling, bytes: x.bytes});
      lastLevel = null; boxFailed = false;
    } catch (e) { console.warn('mesh box', e); boxFailed = true; }       // (none coming: the shown map's own lines meanwhile)
    finally { fetching = false; }
  };
  const viewTick = () => {
    const hd = vw.head, v = viewRow();
    if (v && !v.visible) {                              // hidden: the raymarcher skips the map (mesh look, no lines)
      if (!viewHidden) { viewHidden = true; if (ov.surface !== 'mesh') ov.setSurface('mesh'); ov.setMeshLines(EMPTY, 0); }
      return;
    }
    if (viewHidden) { viewHidden = false; ov.setSurface(v && v.style === 'surface' ? surfMode : 'mesh'); off(); }
    if (!hd || ov.surface !== 'mesh' || !(ov.mapRadius > 0) || hd.name !== shownName() || !window.CelerisMapMesh) {
      // (this page's lines on their way, also while its map list or the view's map loads; none: radius 0, another map shown)
      const other = !!hd && loaded && !viewLoads && !hd.preview && hd.name !== shownName();
      coming(mine() && !other); off();
      shown(ov.surface === 'mesh' && ov.meshLines ? ov.meshLines.style : null); return;   // (the whole map's own lines: modelview's)
    }
    coming(!boxFailed);
    const r = Math.round(ov.mapRadius), c = ov.sphereCentreVox(), ap = hd.apix_file || hd.apix || 1;
    if (!c) return;
    const away = box ? Math.hypot(c[0] - box.centre[0], c[1] - box.centre[1], c[2] - box.centre[2]) * ap : 1e9;
    const stale = !box || box.key !== cur.shown.key || box.b !== cur.shown.b || box.s !== panel.sampling || box.r !== r || box.sm !== smoothOf() || away > 0.8 * MARGIN_A;
    if (stale && !fetching && !vw.state.moving) fetchBox(c, r);
    const rest = atRest(c);
    if (!box) { off(); return; }
    const L = hd.min + vw.state.iso * (hd.max - hd.min), fine = !!page._meshFine && !(box.step < 1);
    const B = box, out = linesFor(B, fine, c, rest, ap, L, {ok: ov.meshLines.ok, L: lastLevel, fine: lastFine, ck: lastCut, set: lastSet},
      (src, opts) => window.CelerisMapMesh.extract(src.data, src.size, B.start, L, opts));
    shown(out.sty);
    if (out.keep) return;
    const m = out.res;
    lastFine = fine; lastCut = out.ck; lastSet = out.set;
    ov.setMeshLines(m.seg, m.n, {setting: out.set});         // (the setting they are made under: modelview.js draws none of another)
    lastLevel = L; Object.assign(stats, {extract_ms: +m.ms.toFixed(1), segments: m.n, polygons: m.polygons, dropped: m.dropped || 0, clipped: out.clip, level: L, cells: Math.round(out.cells)});
  };

  // ---------------------------------------------------------------- the other maps: a mesh each (modelview mesh layers)
  let layerFetching = false, layerPrevC = null;
  const layerRest = c => { const r = PM.centreRests(layerPrevC, c); layerPrevC = c.slice(); return r; };
  const layerIds = r => (r.key === PM.DIFF ? [`mm:${r.id}+`, `mm:${r.id}-`] : [`mm:${r.id}`]);
  const layerOff = r => { if (ov.setMeshLayer) for (const id of layerIds(r)) ov.setMeshLayer(id, null, 0); const R = R_(r.id); R.lastL = null; R.drawn = false; };
  const layerOrder = () => {
    if (!ov.meshOrder) return;
    const ids = [];
    for (const id of PM.drawOrder(panel)) { if (id === '__main') ids.push('__main'); else { const r = PM.byId(panel, id); if (r) ids.push(...layerIds(r)); } }
    ov.meshOrder(ids);
  };
  const keyOfBox = r => (r.key === PM.DIFF ? R_(r.id).path : r.key);
  const fetchLayer = async (r, c, rad) => {
    layerFetching = true;
    const R = R_(r.id), k = keyOfBox(r), want = {key: k, b: r.b, s: panel.sampling, r: rad, rev: R.rev};
    try {
      const x = await getBox(job, k, r.b, c, rad, 0, panel.sampling);
      if (!PM.byId(panel, r.id) || k !== keyOfBox(r) || want.b !== r.b || want.s !== panel.sampling || want.rev !== R.rev) return;
      R.box = Object.assign(want, {centre: c.slice(), start: x.head.start, size: x.head.size, rms: x.head.rms || 1, mean: x.head.mean || 0, step: x.head.step > 0 ? +x.head.step : 1, data: x.data});
      R.lastL = null; R.err = '';
      stats.layers[r.id] = {fetch_ms: +x.ms.toFixed(1), box: x.head.size, step: R.box.step};
    } catch (e) { R.err = e.message; R.box = null; R.failed = Date.now(); note(`${nameOf(r)}: ${e.message}`, true); }
    finally { layerFetching = false; }
  };
  const layersTick = () => {
    const hd = vw.head;
    const on = !!(hd && ov.mapRadius > 0 && window.CelerisMapMesh && ov.setMeshLayer);
    const c = on ? ov.sphereCentreVox() : null, rad = Math.round(ov.mapRadius || 0), ap = hd ? hd.apix_file || hd.apix || 1 : 1;
    const rest = !!c && layerRest(c);
    for (const r of panel.maps) {
      if (r.id === panel.view) continue;
      const R = R_(r.id);
      if (!on || !r.visible || !c) { if (R.drawn || R.lastL !== null) layerOff(r); continue; }
      if (r.key === PM.DIFF && !R.path) { diffSoon(r); continue; }
      const B = R.box, away = B ? Math.hypot(c[0] - B.centre[0], c[1] - B.centre[1], c[2] - B.centre[2]) * ap : 1e9;
      const stale = !B || B.key !== keyOfBox(r) || B.b !== r.b || B.s !== panel.sampling || B.r !== rad || B.rev !== R.rev || away > 0.8 * MARGIN_A;
      if (stale && !layerFetching && !vw.state.moving && !(R.failed && Date.now() - R.failed < 5000)) fetchLayer(r, c, rad);
      if (!R.box) continue;
      const diff = r.key === PM.DIFF, sg = r.sigma === null ? (diff ? 3 : 1) : r.sigma;
      const L = diff ? Math.abs(sg) : PM.levelOf(sg, R.box), fine = !!page._meshFine && !(R.box.step < 1);
      const LB = R.box, MM = window.CelerisMapMesh;
      const out = linesFor(LB, fine, c, rest, ap, L, {ok: R.drawn && R.col === r.colour, L: R.lastL, fine: R.lastFine, ck: R.lastCut, set: R.lastSet},
        (src, opts) => {
          if (!diff) return MM.extract(src.data, src.size, LB.start, L, opts);
          const p = MM.extract(src.data, src.size, LB.start, L, opts), m = MM.extract(src.data, src.size, LB.start, -L, opts);
          return {p, m, n: p.n + m.n, ms: p.ms + m.ms};
        });
      if (out.keep) continue;
      const set = out.set, x = out.res;
      if (diff) { ov.setMeshLayer(`mm:${r.id}+`, x.p.seg, x.p.n, DIFF_COL['+'], {setting: set}); ov.setMeshLayer(`mm:${r.id}-`, x.m.seg, x.m.n, DIFF_COL['-'], {setting: set}); }
      else ov.setMeshLayer(`mm:${r.id}`, x.seg, x.n, PM.rgb(r.colour), {setting: set});
      Object.assign(stats.layers[r.id] || (stats.layers[r.id] = {}), {segments: x.n, level: L, extract_ms: +x.ms.toFixed(1), style: out.sty});
      R.lastL = L; R.lastFine = fine; R.lastCut = out.ck; R.lastSet = set; R.drawn = true; R.col = r.colour;
    }
  };
  // the difference map of the present model: the editor's op difference (once per row; Find blobs makes it again)
  const diffSoon = r => {
    const R = R_(r.id), ed = editor();
    if (R.diffBusy || !ed || !ed.difference || !(ed.info) || (R.failed && Date.now() - R.failed < 15000)) return;
    R.diffBusy = true;
    ed.difference().then(out => { if (out && out.z_map) { R.path = out.z_map; R.rev = out.z_rev; R.diff = out; R.box = null; draw(); } else { R.failed = Date.now(); R.err = 'no difference map'; } })
      .catch(e => { R.failed = Date.now(); R.err = e.message; draw(); }).finally(() => { R.diffBusy = false; });
  };
  let lastSig = null;
  // a mesh style change (modelreport.js meshApply): every line of this page made again at once, in the same task, so no
  // frame shows the old style's lines (modelview.js would not draw them: they say the setting they were made under)
  page._meshRestyle = () => { if (alive) { viewTick(); layersTick(); } };
  coming(mine());                                       // (at once: no whole-map lines before the first tick)
  // (the page gone without a close(): the panel closes itself - its timer, its listeners and what they hold, the
  // disposed view's volume, the mesh box, the trace; it ran on for every model page visited)
  const timer = setInterval(() => {
    if (!alive) return;
    if (!page.isConnected) { self.close(true); return; }
    viewTick(); layersTick();
    const s = sigmaNow(); if (s !== null && s !== lastSig) { lastSig = s; refreshLevels(); }
  }, 120);

  // ---------------------------------------------------------------- what the rows do
  const prepInfo = async r => {                         // rmsd, cc with the job's map, hand (modelmaps.prepare; cached)
    if (r.key === PM.DIFF || r.id === panel.view) return;
    try { R_(r.id).info = await api('/api/project/modelzone/map', {job, key: r.key, b: r.b}); R_(r.id).err = ''; }
    catch (e) { R_(r.id).err = e.message; }
    draw();
  };
  const setActive = id => { if (!PM.byId(panel, id)) return; panel.active = id; draw(); save(); };
  const setVisible = (id, v) => {
    const r = PM.byId(panel, id); if (!r) return;
    r.visible = !!v; if (!v && id !== panel.view) layerOff(r);
    draw(); save();
  };
  const setColour = (id, col) => {
    const r = PM.byId(panel, id); if (!r || !PM.NAMES.includes(col)) return;
    r.colour = col; R_(id).col = null;
    if (id === panel.view) { const m = page.querySelector('#mmc'); if (m && [...m.options].some(x => x.value === col) && m.value !== col) { m.value = col; m.dispatchEvent(new Event('change')); } }
    draw(); save();
  };
  const setLevel = (id, sigma) => {
    const r = PM.byId(panel, id); if (!r || !isFinite(+sigma)) return;
    if (id === panel.view) { const sg = o.sigmaOf(); if (sg) o.setLevel(+sigma * sg); }
    else { r.sigma = +(+sigma).toFixed(3); R_(id).lastL = null; }
    save();
  };
  const setSampling = s => { panel.sampling = PM.SAMPLINGS.includes(+s) ? +s : 1; box = null; lastLevel = null; for (const r of panel.maps) R_(r.id).box = null;
    note(panel.sampling > 1 ? `every mesh on a grid ${panel.sampling} times finer (display only)${ov.surface !== 'mesh' ? '; the solid / transparent surface stays on the map\'s grid' : ''}` : ''); draw(); save(); };
  // the target row's map or B changed (already in the row): the editor refines against it (an undoable edit; it may refuse)
  const retarget = async r => {
    const ed = editor(); if (!ed || !ed.chooseTarget) return null;
    const out = await ed.chooseTarget({key: r.key, b: r.b});
    panel.target_pending = !!(out && out.deferred); if (out && out.target) applied = out.target;
    return out;
  };
  // "Refine against": an undoable edit on the server (modelzone.target_entry) when the editor runs, else applied when it starts
  const setTarget = async id => {
    const r = PM.byId(panel, id); if (!r) return {error: 'no such map'};
    const x = PM.setTarget(panel, id, {workHalf});
    if (x.error) { note(x.error, true); draw(); return x; }
    const ed = editor();
    if (!ed || !ed.chooseTarget) { note('the model editor is not ready yet', true); draw(); return {error: 'no editor'}; }
    note(`refining against ${nameOf(r)}…`);
    let out;
    try { out = await ed.chooseTarget({key: r.key, b: r.b}); }
    catch (e) { note(`not refined against ${nameOf(r)}: ${e.message}`, true); draw(); return {error: e.message}; }
    panel = PM.setTarget(panel, id, {workHalf}).panel;
    panel.target_pending = !!(out && out.deferred);
    if (out && !out.deferred && out.target) applied = out.target;
    tellHeader({map: r.key, b: r.b, label: nameOf(r)}, panel.target_pending);
    note(panel.target_pending ? `${nameOf(r)}: refined against once the editor starts` : `refining against ${nameOf(r)}${out && out.entry ? ' (Undo goes back)' : ''}`);
    draw(); save(200);
    return out || {};
  };
  const setB = async (id, b) => {
    const r = PM.byId(panel, id); if (!r || r.key === PM.DIFF) return;
    b = Math.round(Math.max(-PM.B_LIMIT, Math.min(PM.B_LIMIT, +b || 0)));
    if (b === r.b) return;
    const old = r.b;
    r.b = b;                                            // (first: the editor's answer then names this row)
    if (id === panel.target_id && editable) {           // the target's B is the target: the editor first (it may refuse)
      try { await retarget(r); }
      catch (e) { r.b = old; note(`B ${b}: ${e.message}`, true); draw(); return; }
    }
    R_(id).info = null; R_(id).box = null;
    if (id === panel.target_id) tellHeader({map: r.key, b, label: nameOf(r)}, panel.target_pending);
    draw(); save();
    if (id === panel.view) await loadView(); else prepInfo(r);
  };
  const setStyle = async (id, style) => {
    const x = PM.setStyle(panel, id, style);
    if (x.error) { note(x.error, true); draw(); return x; }
    const oldView = panel.view;
    panel = x.panel;
    if (x.loadView) { const old = PM.byId(panel, oldView); if (old) { R_(old.id).box = null; R_(old.id).lastL = null; } layerOff(PM.byId(panel, panel.view)); }
    const ms = style === 'surface' ? surfMode : 'mesh';
    if (panel.view === id) { const b = page.querySelector(`[data-ms="${ms}"]`); if (b && ov.surface !== ms) b.click(); }
    draw(); save();
    if (x.loadView) await loadView();
    return x;
  };
  const toView = async id => {
    const x = PM.setView(panel, id);
    if (x.error) { note(x.error, true); return x; }
    const oldView = panel.view; panel = x.panel;
    const old = PM.byId(panel, oldView); if (old) { R_(old.id).box = null; R_(old.id).lastL = null; }
    layerOff(PM.byId(panel, panel.view));
    const v = viewRow(), ms = v.style === 'surface' ? surfMode : 'mesh', b = page.querySelector(`[data-ms="${ms}"]`); if (b && ov.surface !== ms) b.click();
    draw(); save();
    return loadView();
  };
  const remove = id => {
    const r = PM.byId(panel, id); if (!r) return {error: 'no such map'};
    const x = PM.remove(panel, id);
    if (x.error) { note(x.error, true); return x; }
    layerOff(r); delete rt[id]; delete stats.layers[id];
    panel = x.panel;
    if (x.viewChanged) { layerOff(viewRow()); loadView(); }
    draw(); save();
    return x;
  };
  const move = (id, d) => { panel = PM.move(panel, id, d); draw(); save(); };
  const add = async (m, {quiet} = {}) => {
    const x = PM.add(panel, m, {workHalf});
    if (x.error) { note(x.error, true); return x; }
    if (m.key !== PM.DIFF) {                            // checked by the server first: a map the job may show, on its grid
      try { R_(x.id).info = await api('/api/project/modelzone/map', {job, key: m.key, b: m.b || 0}); }
      catch (e) { delete rt[x.id]; note(`not added: ${e.message}`, true); return {error: e.message}; }
      const I = R_(x.id).info, key = m.key !== 'job' && I && I.source ? I.source : m.key;
      const q = PM.byId(x.panel, x.id); q.key = key; if (!q.label) q.label = I && I.label || '';
    }
    panel = x.panel;
    const r = PM.byId(panel, x.id);
    if (r.sigma === null && r.key !== PM.DIFF) { const v = viewRow(); r.sigma = +(sigmaNow() ?? (v && v.sigma) ?? 1).toFixed(2); }
    if (r.key === PM.DIFF && r.sigma === null) r.sigma = 3;
    if (!quiet) note(`${nameOf(r)} added as a mesh${ov.mapRadius > 0 ? '' : ' (set the map Radius above 0 to draw it)'}`);
    draw(); save();
    return {id: x.id};
  };

  // ---------------------------------------------------------------- events
  Q('#mmlist').addEventListener('click', e => {
    const row = e.target.closest('.mm-row'); if (!row) return;
    const id = row.dataset.id, a = e.target.dataset.a;
    if (a === 'rm') remove(id);
    else if (a === 'up') move(id, -1);
    else if (a === 'dn') move(id, 1);
    else if (a === 'view') toView(id);
    else if (a === 'pick' || (!a && !e.target.closest('input, select, button, label'))) setActive(id);
  });
  Q('#mmlist').addEventListener('change', e => {
    const row = e.target.closest('.mm-row'); if (!row) return;
    const id = row.dataset.id, a = e.target.dataset.a;
    if (a === 'vis') setVisible(id, e.target.checked);
    else if (a === 'tg' && e.target.checked) setTarget(id);
    else if (a === 'col') setColour(id, e.target.value);
    else if (a === 'sty') setStyle(id, e.target.value);
    else if (a === 'b') setB(id, e.target.value);
    else if (a === 'sg' || a === 'sgr') { setLevel(id, +e.target.value); if (panel.active !== id) setActive(id); }
  });
  Q('#mmlist').addEventListener('input', e => {             // (the level follows the slider while it moves)
    const row = e.target.closest('.mm-row'); if (!row || e.target.dataset.a !== 'sgr') return;
    const id = row.dataset.id, v = +e.target.value, n = row.querySelector('[data-a="sg"]'); if (n) n.value = v.toFixed(2);
    const r = PM.byId(panel, id); if (!r) return;
    if (id === panel.view) { const sg = o.sigmaOf(); if (sg) o.setLevel(v * sg); } else { r.sigma = v; R_(id).lastL = null; }
  });
  Q('#mmsamp').onchange = e => setSampling(+e.target.value);
  Q('#mmaddgo').onclick = () => { const v = Q('#mmadd').value; if (!v) return; const c = choices.find(x => x.key === v); add({key: v, b: 0, label: c ? c.label : ''}); };
  const quick = b => { const a = PM.byId(panel, panel.active), r = a && a.key !== PM.DIFF ? a : viewRow(); add({key: r.key, b, label: r.label, colour: undefined}); };
  Q('#mmsh').onclick = () => quick(-60); Q('#mmbl').onclick = () => quick(80);
  const addPath = () => { const v = Q('#mmpath').value.trim(); if (!v) return; add({key: v, b: 0}).then(x => { if (x && x.id) Q('#mmpath').value = ''; }); };
  Q('#mmpath').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); addPath(); } });
  Q('#mmpath').addEventListener('change', addPath);       // (Browse… and Upload… fill the field and send change)
  Q('#mmbrowse').onclick = () => { if (typeof pathDialog === 'function') pathDialog(Q('#mmpath'), 'file', '.mrc,.map,.ccp4'); };
  Q('#mmup').onclick = () => { if (typeof uploadFile === 'function') uploadFile(Q('#mmpath'), Q('#mmup'), 'map'); };
  // the Density bar's Solid / Transparent / Mesh: the view's map's style
  const onSeg = e => {
    const b = e.target.closest && e.target.closest('[data-ms]'); if (!b || !loaded) return;
    const v = viewRow(); if (!v) return;
    const m = b.dataset.ms;
    if (m !== 'mesh') { surfMode = m; ls(viewKey, m); }
    v.visible = true; viewHidden = false;
    const style = m === 'mesh' ? 'mesh' : 'surface';
    if (v.style !== style) { if (style === 'surface') for (const x of panel.maps) if (x.style === 'surface') x.style = 'mesh'; v.style = style; save(); }
    draw();
  };
  page.addEventListener('click', onSeg);
  // the Display panel's map colour: the view's map's colour
  const mmc = page.querySelector('#mmc');
  const onMmc = () => { const v = viewRow(); if (v && PM.NAMES.includes(mmc.value) && v.colour !== mmc.value) { v.colour = mmc.value; draw(); save(); } };
  if (mmc) mmc.addEventListener('change', onMmc);
  // the editor's own record (undo / redo of a change of map, a session reopened): the panel follows it
  const onTarget = e => {
    const d = e.detail || {};
    if (d.job !== job || d.from !== 'editor' || !d.target || !loaded) return;
    applied = d.target;
    const t = {map: d.target.map, b: Math.round(+d.target.b || 0)};
    const wish = PM.byId(panel, panel.target_id);
    if (panel.target_pending && wish && !PM.same(PM.targetOf(wish), t)) return;   // (the page's choice is on its way)
    const x = PM.followTarget(panel, t, d.target.label || '');
    panel = x.panel; panel.target_pending = false;
    if (x.error) note(x.error, true);
    else if (x.added) { prepInfo(PM.byId(panel, x.id)); note(`the editor refines against ${nameOf(PM.byId(panel, x.id))}: added to the panel`); }
    draw(); save();
  };
  window.addEventListener('celeris-map-target', onTarget);
  // the level's note while the wheel turns (modelreport's), the active map's name in it
  const wheel = s => {
    const r = PM.byId(panel, panel.active);
    if (!r || r.id === panel.view || !loaded) return false;
    r.sigma = PM.wheelSigma(r.sigma === null ? (r.key === PM.DIFF ? 3 : 1) : r.sigma, s); R_(r.id).lastL = null;
    const row = Q(`.mm-row[data-id="${r.id}"]`);
    if (row) { const n = row.querySelector('[data-a="sg"]'), g = row.querySelector('[data-a="sgr"]'); if (n) n.value = String(r.sigma); if (g) g.value = String(r.sigma); }
    if (o.levelNote) o.levelNote(`${nameOf(r)}: ${r.sigma.toFixed(2)} ${r.key === PM.DIFF ? 'z (±)' : 'σ'}`);
    save(800);
    return true;
  };

  // ---------------------------------------------------------------- start: the job's saved panel, else the job's map alone
  (async () => {
    let m;
    try { m = await api(`/api/project/modelzone/maps?job=${encodeURIComponent(job)}`); }
    catch (e) { note(`no map list: ${e.message}`, true); boxFailed = true; coming(false); return; }     // (no lines from here: the shown map's own)
    if (!alive) return;
    choices = m.choices || []; samplings = m.samplings || []; workHalf = +m.work_half || 0; refName = (m.ref || '').split('/').pop();
    applied = m.target || {map: 'job', b: 0};
    Q('#mmsamp').innerHTML = '<option value="1">×1</option>' + samplings.map(x => `<option value="${x.s}" title="${x.grid_a ? `mesh grid ${(+x.grid_a).toFixed(2)} Å` : ''}">×${x.s}</option>`).join('');
    let p = m.panel, migrated = false;
    if (!p) {                                           // (the browser's map state from before the panel, once)
      let old = null; try { old = JSON.parse(ls(legacyKey) || 'null'); } catch (e) { old = null; }
      p = PM.fromLegacy(old) || PM.defaults(); migrated = !!old;
      if (migrated) p.maps = p.maps.filter(r => r.key === 'job' || choices.some(c => c.key === r.key));
    }
    panel = PM.normalize(p, {workHalf});
    panel.target_pending = !!(m.panel && m.panel.target_pending);
    if (m.panel && m.panel.dropped && m.panel.dropped.length) note(`left out (no longer in the project): ${m.panel.dropped.map(d => d.key.split('/').pop()).join(', ')}`, true);
    // the editor's record decides the target, unless the page chose one the editor has not applied yet
    const wish = PM.byId(panel, panel.target_id);
    if (!(panel.target_pending && wish)) { const x = PM.followTarget(panel, applied, applied.label || ''); panel = x.panel; panel.target_pending = false; }
    loaded = true;
    fillAdd(); draw();
    const v = viewRow();
    if (v.style === 'mesh') { const b = page.querySelector('[data-ms="mesh"]'); if (b && ov.surface !== 'mesh') b.click(); }
    const name = vw.head && vw.head.name;
    if (v.key !== 'job' || v.b || (refName && name !== refName)) await loadView({sigma: v.sigma});
    else {
      cur.shown = {key: 'job', b: 0, rel: null, s: panel.sampling};
      if (v.sigma !== null) {                           // (after modelreport's own start of the level, from this browser)
        for (let i = 0; i < 100 && !o.sigmaOf(); i++) await sleep(100);
        await sleep(400); const sg = o.sigmaOf(); if (sg && alive) o.setLevel(v.sigma * sg);
      }
    }
    if (!alive) return;
    const ed = editor();
    if (panel.target_pending && wish && ed && ed.setMap) ed.setMap({key: wish.key, b: wish.b});
    const t = PM.byId(panel, panel.target_id);
    tellHeader(t ? {map: t.key, b: t.b, label: nameOf(t)} : applied, panel.target_pending);
    for (const r of panel.maps) if (r.id !== panel.view && r.key !== PM.DIFF) await prepInfo(r);
    if (migrated) { await saveNow(); ls(legacyKey, null); }
    draw();
  })();
  const self = {
    apply, stats, add, remove, setTarget, setStyle, setVisible, setLevel, setColour, setB, setSampling, toView, wheel, move,
    get loaded() { return loaded; },
    get panel() { return JSON.parse(JSON.stringify(panel)); },
    get applied() { return Object.assign({}, applied); },
    // what the editor is asked to refine against when it is mounted after the panel: the page's choice not applied yet, else
    // nothing (the editor keeps its own record)
    get target() { const w = PM.byId(panel, panel.target_id); return loaded && panel.target_pending && w ? {key: w.key, b: w.b} : null; },
    get state() { const v = viewRow(); return {key: v ? v.key : 'job', b: v ? v.b : 0, s: panel.sampling, rel: cur.rel, shown: Object.assign({}, cur.shown), info: cur.info, samplings: samplings.slice(),
                          view: panel.view, active: panel.active, target_id: panel.target_id,
                          box: box && {start: box.start, size: box.size, centre: box.centre, r: box.r, step: box.step, sampling: box.sampling},
                          layers: Object.fromEntries(panel.maps.filter(r => r.id !== panel.view).map(r => [r.id, R_(r.id).box ? {size: R_(r.id).box.size, step: R_(r.id).box.step, rms: R_(r.id).box.rms, drawn: !!R_(r.id).drawn} : null]))}; },
    refresh() { box = null; lastLevel = null; for (const r of panel.maps) R_(r.id).box = null; },
    save: () => saveNow(),
    // a new difference map (the editor's Go to blob): every difference row follows it
    differenceChanged(out) { if (!out || !out.z_map) return; for (const r of panel.maps) if (r.key === PM.DIFF) { const R = R_(r.id); R.path = out.z_map; R.rev = out.z_rev; R.diff = out; R.box = null; } draw(); },
    // (older callers: the + Map second mesh = a row added as a mesh)
    second: k => (k ? add(k === '__diff' ? {key: PM.DIFF} : {key: k === '__self' ? viewRow().key : k, b: 0}) : null),
    get secondState() { const r = panel.maps.find(x => x.id !== panel.view); return {key: r ? r.key : '', b: r ? r.b : 0, sigma: r ? r.sigma : null, layers: ov.meshLayers || null}; },
    // (quiet: the page was left or mounted again - the timer and the listeners end, the view's layers are not touched:
    // the view is disposed, or already another mount's)
    close(quiet = false) {
      if (!alive) return;
      // (a change waiting for its save - a colour chosen, the page left within the 600 ms: sent now, not dropped)
      if (saveDue) saveNow().catch(() => {});
      alive = false; clearInterval(timer); clearTimeout(saveT);
      if (page._meshRestyle) delete page._meshRestyle;
      window.removeEventListener('celeris-map-target', onTarget); page.removeEventListener('click', onSeg); if (mmc) mmc.removeEventListener('change', onMmc);
      if (!quiet) {
        coming(false);                                   // (no lines from this page any more)
        for (const r of panel.maps) if (r.id !== panel.view) layerOff(r);
        if (ov.meshOrder) ov.meshOrder(null);
      }
      el.remove();
    },
  };
  return self;
}
root.CelerisModelMap = {attach};
})(window);
