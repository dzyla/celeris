// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio page (GET /studio; studio.py, studio_api.py): models and maps of a project, files or PDB / AlphaFold DB /
// EMDB entries as one scene for figures. The scene is a view spec with objects (viewspec.py); web/studioscene.js draws
// it (the same engine draws it for cel.render). This file is the page around it: opening entries and files, the models
// and maps with their styles and colours, the graphics panel, selections, labels, interfaces, scenes, the export, the
// command line (web/studiocmd.js) and undo. Every change goes through change(fn): the panels and the command line call
// the same functions.
//   ?project=<root>  ?load=<PDB / AlphaFold DB / EMDB id | project path>[,...]  ?job=<n>[,...]  ?scene=<saved scene>
//   Without a project (none open on the server and none named) the Studio works in its own (studio.home_project).
//   window.celerisStudio = {scene, spec(), apply(spec), add(obj), exportPng(opts), command(line), draw, busy, drawn}
(function () {
  'use strict';
  const qs = new URLSearchParams(location.search);
  let project = qs.get('project') || '';
  const withProject = u => project ? u + (u.includes('?') ? '&' : '?') + 'project=' + encodeURIComponent(project) : u;
  const hdr = () => project ? {'X-Celeris-Project': encodeURIComponent(project)} : {};
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  // a colour as <input type=color> takes it (#rrggbb: a name, #rgb or '' set there gave black, or nothing; colourOf's names)
  const hex6 = (v, dflt) => { const c = v ? (CMD && CMD.colourOf ? CMD.colourOf(v) : /^#[0-9a-f]{6}$/i.test(String(v)) ? String(v).toLowerCase() : null) : null; return c || dflt; };
  const clone = o => JSON.parse(JSON.stringify(o));
  const SC = window.CelerisStudioScene, CMD = window.CelerisStudioCmd, SENT = window.CelerisStudioSentence, V = window.CelerisVolume;
  const AT = window.CelerisStudioAttr || null, AL = window.CelerisStudioAlign || null;     // (studioattr.js, studioalign.js)
  const SY = window.CelerisStudioSym || null;                // (studiosym.js: assemblies, symmetry mates, point groups, the cell)
  const MOV = window.CelerisStudioMovie || null;                                            // (studiomovie.js: movies, morph, fade)
  const MOV_DEFAULTS = MOV ? JSON.parse(JSON.stringify(MOV.state.settings)) : null;                // (movieFromScene)
  const STS = window.CelerisStudioStates || null;             // (studiostates.js: the states of multi-model files)
  const SCR = window.CelerisStudioScript || null;                                           // (studioscript.js: command scripts)
  if (MOV) MOV.register(window.CelerisStudioCmd);
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { /* no storage */ } return null; };
  // the project this page works in: the one its address names, else the server's open one, else the Studio's own
  // (/api/studio/home). Every request waits for that answer: a scene applied, an entry fetched or a file dropped before
  // it went out without a project - on a dashboard with none open a 404, and the first scene was never drawn
  // No answer in HOME_WAIT (10 s; a test may shorten it) or a failed request: said on the page, asked once more; then
  // the page goes on without a project named (the server's open one serves its requests, if any)
  const HOME_WAIT = +window.celerisStudioHomeWait || 10000;
  const projectReady = project ? Promise.resolve() : (async () => {
    const ask = () => Promise.race([fetch('/api/studio/home').then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }),
      new Promise((_, no) => setTimeout(() => no(new Error('no answer')), HOME_WAIT))]);
    for (let k = 0; k < 2; k++) {
      try { const h = await ask(); if (h && h.root) project = h.root; if (k) { status(''); $('#toast').hidden = true; } return; }
      catch (e) {
        const t = k ? 'The dashboard did not answer which project to work in; going on without one (the dashboard\'s open project, if any).'
          : 'The dashboard did not answer which project to work in; retrying…';
        status(t, !!k); toast(t);
      }
    }
  })();

  // what is being waited for (a timer for every element that takes time - a complete assembly takes a while to
  // build): each command, server request and scene rebuild while it runs; a chip with
  // a spinning ring, the oldest one's name and its seconds shows once one has taken over 0.4 s (#workchip)
  const work = new Map(); let workSeq = 0;
  const workStart = label => { const id = ++workSeq; work.set(id, {label, t0: performance.now()}); return id; };
  const workEnd = id => work.delete(id);
  const WORK_PATHS = [['/studio/resolve', 'Preparing the scene'], ['/studio/fetch', 'Downloading'], ['/studio/upload', 'Reading the file'],
    ['/studio/interfaces', 'Finding the interfaces'], ['/studio/analysis', 'Computing'], ['/studio/align', 'Aligning'],
    ['/studio/map', 'Loading the map'], ['/studio/fit', 'Fitting'], ['/studio/movie', 'Rendering the movie'], ['/studio/export', 'Exporting'],
    ['/studio/', 'Working']];
  const workLabel = path => (WORK_PATHS.find(([k]) => String(path).includes(k)) || [0, 'Working'])[1];
  async function api(path, body) {
    const wid = workStart(workLabel(path));
    try { return await apiCall(path, body); } finally { workEnd(wid); }
  }
  async function apiCall(path, body) {
    await projectReady;
    const r = await fetch(withProject(path), body === undefined ? {headers: hdr()}
      : {method: 'POST', headers: Object.assign({'Content-Type': 'application/json'}, hdr()), body: JSON.stringify(body)});
    if (!r.ok) {
      let t = await r.text();
      try { const j = JSON.parse(t); t = j.detail || t; } catch (e) { /* plain text */ }
      throw new Error(typeof t === 'string' ? t : JSON.stringify(t));
    }
    return r.json();
  }
  const status = (t, err) => { const s = $('#status'); s.textContent = t || ''; s.classList.toggle('err', !!err); s.title = t || ''; };
  function toast(t) { $('#toastt').textContent = t; $('#toast').hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { $('#toast').hidden = true; }, 12000); }
  $('#toastx').onclick = () => { $('#toast').hidden = true; };
  let busyN = 0;
  let busyT0 = 0;
  function busyOn(t) { if (!busyN) busyT0 = performance.now(); busyN++; $('#busyt').textContent = t || 'Loading…'; $('#busy').hidden = false; }
  function busyOff() { busyN = Math.max(0, busyN - 1); if (!busyN) $('#busy').hidden = true; }
  const secsOf = ms => { const s = ms / 1000; return s < 60 ? `${s.toFixed(0)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`; };
  setInterval(() => {                               // the waiting's seconds: the first scene's overlay and the work chip
    const now = performance.now();
    if (busyN) $('#busysec').textContent = secsOf(now - busyT0);
    let old = null; for (const w of work.values()) if (!old || w.t0 < old.t0) old = w;
    const el = $('#workchip'); if (!el) return;
    if (!old || busyN || now - old.t0 < 400) { el.hidden = true; return; }
    $('#workt').textContent = `${old.label} · ${secsOf(now - old.t0)}${work.size > 1 ? ` · ${work.size - 1} more` : ''}`;
    el.hidden = false;
  }, 250);

  // ---------------------------------------------------------------- theme (the page; a new scene's background follows it)
  const THEME_KEY = 'celeris-studio-theme';
  const isDark = () => getComputedStyle(document.documentElement).colorScheme.trim() !== 'light';
  const themeBg = () => isDark() ? '#0e1014' : '#ffffff';
  function setTheme(t) { if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme; }
  setTheme(store(THEME_KEY) || '');
  $('#theme').onclick = () => {
    const before = themeBg(), now = document.documentElement.dataset.theme || '', next = now === '' ? (isDark() ? 'light' : 'dark') : now === 'light' ? 'dark' : '';
    setTheme(next); store(THEME_KEY, next);
    if (spec.objects.length && spec.colors && spec.colors.bg === before) { spec.colors.bg = themeBg(); draw(); }     // (the background that followed the page keeps following it)
  };

  // ---------------------------------------------------------------- state, undo
  const IFL = window.CelerisStudioIfLabels;       // the interface's labels and commands (web/studioiflabels.js)
  const SPEC_VERSION = 16;                         // = viewspec.SPEC_VERSION (tests/test_studio_maps.py checks it)
  let sources = null, spec = blank(), selObj = -1, tool = '', pick1 = null, ifList = null, ifObj = -1, applied = false, exporting = null;
  let selRes = new Set(), lastTrace = null;
  // a new scene starts in Crisp (not the viewer's own look); a scene
  // opened keeps its own preset, none included (openSpec)
  function blank() { return {objects: [], reps: [], labels: [], distances: [], interface: null, graphics: {}, render_mode: 'crisp', version: SPEC_VERSION}; }
  const S = SC.create($('#vp'), {api, url: withProject, onPick, onDouble: (r, e) => onDouble(r, e),
    onAnalysis: () => renderAnalysis(), onDetail: () => renderDetail(), onMiddle: r => { if (r == null || r < 0 || !S.trace) return false; const w = resSpec(r); command(`roving detail at ${w}`).then(() => fogFollow({spec: w}), () => {}); return true; },
    onCentred: r => { if (S.trace) fogFollow({spec: resSpec(r)}); }, onStatus: t => { if (t) { status(t); if (busyN) $('#busyt').textContent = t[0].toUpperCase() + t.slice(1); } }});
  const resolved = () => S.resolved;
  const nameOf = i => { const r = resolved(); return (r && r.objects[i] && r.objects[i].name) || (spec.objects[i] && spec.objects[i].name) || `object ${i + 1}`; };
  const undoStack = [], redoStack = [];
  let group = null;                               // a recipe running (expand): its commands' changes one undo step, one draw
  const snap = () => JSON.stringify(spec);
  function pushUndo() { undoStack.push(snap()); if (undoStack.length > 60) undoStack.shift(); redoStack.length = 0; syncUndo(); }
  function syncUndo() { $('#undo').disabled = !undoStack.length; $('#redo').disabled = !redoStack.length; }
  async function undo() {
    if (!undoStack.length) return 'nothing to undo';
    redoStack.push(snap()); spec = JSON.parse(undoStack.pop()); fixSel(); syncUndo(); await draw(); syncRender(); return 'undone';   // (the export panel too: its values are the scene's)
  }
  async function redo() {
    if (!redoStack.length) return 'nothing to redo';
    undoStack.push(snap()); spec = JSON.parse(redoStack.pop()); fixSel(); syncUndo(); await draw(); syncRender(); return 'redone';
  }
  const fixSel = () => { if (selObj >= spec.objects.length) selObj = spec.objects.length - 1; };
  $('#undo').onclick = () => command('undo').catch(() => {}); $('#redo').onclick = () => command('redo').catch(() => {});
  // a change of the scene: fn(next spec) -> message; applied on a copy (a failing change leaves the scene as it was)
  async function change(fn, what = '', {quiet = false} = {}) {
    if (group) { const next = clone(spec), msg = fn(next); spec = next; group.dirty = true; return msg || what; }   // (a recipe's: expand draws once)
    const next = clone(spec), msg = fn(next);
    const surf = s => s.objects.filter(o => o.type === 'model' && o.visible !== false && o.style === 'surface').length;
    const grew = surf(next) > surf(spec);           // (a molecular surface shown: it reaches past the atoms - framed again)
    const prev = spec;
    pushUndo(); spec = next;
    if (quiet && S.quiet(clone(spec))) { renderSide(); return msg || what; }
    await draw();
    // a change the scene could not be drawn with (a file that does not open, a selection the server refuses): the scene
    // as it was, and the command fails with the reason - it neither reports success nor leaves an object no draw takes
    if (drawError) {
      const e = drawError; spec = prev; undoStack.pop(); syncUndo(); await draw(); throw e;
    }
    if (grew && applied) S.frame();
    return msg || what;
  }

  let busy = 0, drawn = 0, drawError = null;
  async function draw() {
    busy++;
    const first = !applied && spec.objects.length, wid = workStart('Updating the scene');
    if (first) busyOn('Preparing the scene…');
    try { await drawNow(); } finally { busy--; drawn++; workEnd(wid); if (first) busyOff(); }
  }
  async function drawNow() {
    $('#hint').hidden = !!spec.objects.length;
    drawError = null;
    if (!spec.objects.length) { S.dispose(); applied = false; renderSide(); return; }
    try {
      const out = applied ? await S.restyle(spec) : await S.apply(spec);
      if (out.stale) return;                                    // (a newer draw follows)
      applied = true;
      spec = clone(out.resolved.spec); delete spec.camera;       // (the camera is the view's: S.spec() adds it)
      migrateFocus();
      const fr = out.resolved.frame;
      const nm = spec.objects.filter(o => o.type === 'model').length, np = spec.objects.filter(o => o.type === 'placement').length, nv = spec.objects.length - nm - np, pl = (n, w) => n ? `${n} ${w}${n > 1 ? 's' : ''}` : '';
      const pc = fr.kind === 'placement' ? (() => { const u = fr.units.find(x => x.name === fr.unit) || {}; return `${Object.values(u.counts || {}).reduce((a, b) => a + b, 0).toLocaleString()} copies of ${fr.types.length} type${fr.types.length === 1 ? '' : 's'} in ${fr.unit}`; })() : '';
      status(out.warnings.length ? out.warnings.join(' · ') : fr.kind === 'placement' ? pc : [pl(nm, 'model'), pl(nv, 'map')].filter(Boolean).join(', ') + (fr.kind === 'surface' && !fr.hidden ? ' · molecular surface' : ''), false);
    } catch (e) { drawError = e; status(e.message, true); toast(e.message); }
    if (S.trace !== lastTrace) { lastTrace = S.trace; selRes = new Set(); showSelection(); }
    renderSequence(); renderSaved(); renderRoving();
    renderSide();
  }
  // a scene from before the focus in A (graphics / raytrace focus: box units, the panel shows focusA only): the offset
  // moved into focusA in A of the scene's box once the view knows it, in the spec itself - what the panel shows, saves
  // and undoes is what is drawn (the view moves its own the same way: volume.js migrateFocus). Part of loading: no undo
  // step of its own (the step before the scene opened is the previous scene's)
  function migrateFocus() {
    const v = S.viewer; if (!v || !v.legacyFocusA) return;
    let below = 0;
    for (const k of ['graphics', 'raytrace']) {
      const g = spec[k]; if (!g || typeof g !== 'object') continue;
      if ('focusA' in g) below = g.focusA;
      if (!g.focus) continue;
      const a = v.legacyFocusA(g.focus, 'focusA' in g ? g.focusA : below); if (a == null) continue;
      g.focusA = a; delete g.focus; below = a;
    }
  }
  // the panels drawn again from the scene; the control that had the keyboard keeps it (found again by its id: a panel's
  // controls are made anew) and the side columns keep their scroll - before, a change made from a panel's field or button
  // left the focus on the page's body and Tab started from the top
  function renderSide() {
    const a = document.activeElement, side = a && a.id && a.closest ? a.closest('.side') : null, id = side ? a.id : '';
    let range = null; try { if (id && typeof a.selectionStart === 'number') range = [a.selectionStart, a.selectionEnd]; } catch (e) { range = null; }
    const cols = [...document.querySelectorAll('.side')], tops = cols.map(e => e.scrollTop);
    renderObjects(); renderReps(); renderAnn(); renderGeom(); renderIfModels(); renderIfDetail(); syncGraphics(); if (AL) AL.render(); renderColours(); renderAnalysis(); renderDetail(); if (MOV) MOV.render(); renderLigSite();
    cols.forEach((e, i) => { if (e.scrollTop !== tops[i]) e.scrollTop = tops[i]; });
    if (!id || document.activeElement === a) return;
    const b = document.getElementById(id);
    if (b && b.closest('.side') && !b.disabled && (document.activeElement === document.body || document.activeElement == null)) {
      b.focus({preventScroll: true});
      if (range) try { b.setSelectionRange(range[0], range[1]); } catch (e) { /* (a number input: no range) */ }
    }
  }
  // an interface's bonds as a table (kind, atom 1, atom 2, Å; a row's click: click(bond)) - the Interfaces tab's and the
  // roving detail's site
  const BOND_KINDS = {hbond: 'H-bond', salt_bridge: 'salt bridge', disulfide: 'disulfide', contact: 'contact', clash: 'clash'};
  function bondTable(box, bonds, click) {
    if (!box) return;
    box.innerHTML = `<table><thead><tr><th>Kind</th><th>Atom 1</th><th>Atom 2</th><th>Å</th></tr></thead><tbody>${
      bonds.map((b, k) => `<tr tabindex="0" class="click" data-b="${k}"><td>${BOND_KINDS[b.kind] || esc(b.kind)}</td><td>${esc(String(b.r1).replace(/:([A-Z0-9]+)$/, ' $1'))} ${esc(b.n1)}</td><td>${esc(String(b.r2).replace(/:([A-Z0-9]+)$/, ' $1'))} ${esc(b.n2)}</td><td>${b.d.toFixed(2)}</td></tr>`).join('')}</tbody></table>`;
    box.querySelectorAll('tr[data-b]').forEach(tr => tr.onclick = () => click(bonds[+tr.dataset.b]));
  }
  // the Analysis tab (web/studioanalysis.js): hydrogen bonds, contacts, clashes, areas - each control runs its command
  const ANL = window.CelerisStudioAnalysis;
  function renderAnalysis() {
    const box = $('#analysis'); if (!ANL || !box) return;
    const T = S.trace, R = T ? T.residues : null, an = S.analysis;
    ANL.panel(box, {spec: () => spec, run: line => command(line), state: id => (an ? an.get(id) : null),
      selection: () => { try { return selText(); } catch (e) { return ''; } }, status: (t, bad) => status(t, bad),
      residueText: r => (R && r < R.key.length ? residueText(r) : String(r)), residueName: r => (R && r < R.key.length ? String(R.name[r]) : ''),
      atomText: i => (T && i < T.n_atoms ? S.atomText(i) : String(i)),
      centreOn: atoms => { const c = atomsCentre(atoms); if (c) viewFollow(`center ${c.map(v => +v.toFixed(2)).join(',')}`, {center: c}); },
      viewResidue: r => viewFollow(resSpec(r), {spec: resSpec(r)})});
  }
  // a focus fog follows the view to where a click centred it - a middle click, the roving detail, Centre on the
  // selection, a residue or bond of a list (studiocmd focusFollowLine: its line, logged; the fog's other settings kept).
  // Never the 'view' command itself: a script's lines do what they say. (The Interfaces panel's rows leave it: its fog
  // is the interface's)
  function fogFollow(target) {
    const line = CMD.focusFollowLine(spec.focus_fog, target);
    return line ? command(line, {quiet: true}).catch(() => {}) : Promise.resolve();
  }
  const viewFollow = (what, target) => command(`view ${what}`).then(() => fogFollow(target), () => {});
  // the centre of atoms in A (the view's frame: view center)
  function atomsCentre(atoms) {
    const T = S.trace; if (!T || !atoms.length || !S.viewer || !S.viewer.head) return null;
    const vb = window.CelerisModelGeom.voxToBox(S.viewer.head);
    return S.aOfBox([0, 1, 2].map(a => atoms.reduce((s0, i) => s0 + T.xyz[3 * i + a] * vb.s[a] + vb.o[a], 0) / atoms.length));
  }
  // the roving detail's row (Selection tab): page state - its toggle, radius, interactions and fade run its command
  function renderDetail() {
    if (!$('#rdon')) return;
    const d = S.detailState || {on: false};
    $('#rdon').checked = !!d.on; $('#rdkeep').disabled = !d.on;
    if (d.on) { $('#rdr').value = d.radius; $('#rdint').value = d.interactions.includes('contacts') ? 'all' : d.interactions.includes('hbonds') ? 'hb' : 'salt'; $('#rdfade').checked = !!d.fade; }
    $('#rdnote').textContent = d.on ? `${d.residues.length} residues, ${d.pairs.filter(p => p.kind === 'hbond').length} H-bonds, ${d.pairs.filter(p => p.kind === 'salt_bridge').length} salt bridges${d.pairs.some(p => p.kind === 'disulfide') ? ', ' + d.pairs.filter(p => p.kind === 'disulfide').length + ' disulfides' : ''}${d.pairs.some(p => p.kind === 'contact') ? ', ' + d.pairs.filter(p => p.kind === 'contact').length + ' contacts' : ''} · middle-click a residue (Esc ends)` : '';
    $('#rdlab').hidden = !d.on;
    if (d.on) { $('#rdstyle').value = d.style || 'res3'; $('#rdwhich').value = d.which || 'bonded'; $('#rdatoms').checked = d.atoms !== false; $('#rdlen').checked = d.lengths !== false; }
    // the site's bonds as the Interfaces tab lists an interface's (a row's click centres on it: view center, logged)
    const bonds = d.on ? d.bonds.filter(b => b.kind !== 'contact') : [];
    $('#rdbonds').hidden = !bonds.length;
    if (bonds.length) bondTable($('#rdbonds'), bonds, b => { const c = atomsCentre([b.t1, b.t2]); if (c) viewFollow(`center ${c.map(v => +v.toFixed(2)).join(',')}`, {center: c}); });
  }
  const detailLine = () => `roving detail on radius ${+$('#rdr').value || 8} interactions ${{hb: 'hbonds,saltbridges', salt: 'saltbridges', all: 'hbonds,saltbridges,contacts'}[$('#rdint').value]}${$('#rdfade').checked ? ' fade true' : ''}`;
  if ($('#rdon')) {
    $('#rdon').onchange = () => command($('#rdon').checked ? detailLine() : 'roving detail off').catch(() => {});
    for (const id of ['#rdr', '#rdint', '#rdfade']) $(id).onchange = () => { if ((S.detailState || {}).on) command(detailLine()).catch(() => {}); };
    $('#rdkeep').onclick = () => command('roving detail keep').catch(() => {});
    $('#rdstyle').onchange = () => command(`roving detail label style ${$('#rdstyle').value === 'res3' ? 'Arg256' : {res1: 'R256', 'chain-num-res': '"B 256 ARG"', 'res3-chain': '"Arg256 (B)"', 'chain-res1': 'B:R256'}[$('#rdstyle').value]}`).catch(() => {});
    $('#rdwhich').onchange = () => command(`roving detail label labels ${$('#rdwhich').value}`).catch(() => {});
    $('#rdatoms').onchange = () => command(`roving detail label atoms ${$('#rdatoms').checked}`).catch(() => {});
    $('#rdlen').onchange = () => command(`roving detail label lengths ${$('#rdlen').checked}`).catch(() => {});
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && (S.detailState || {}).on && !e.target.closest('input, textarea, select')) command('roving detail off').catch(() => {}); });
  }
  // the Colours tab (web/studiocolour.js): drawn while it shows (each change runs a command, so the log shows it)
  const SCol = window.CelerisStudioColour;
  let themeCache = null;
  async function myThemes(fresh = false) {
    if (themeCache && !fresh) return themeCache;
    try { const d = await api('/api/project/studio/themes'); themeCache = Object.fromEntries((d.themes || []).map(t => [t.name, t.theme])); }
    catch (e) { themeCache = {}; }
    return themeCache;
  }
  // a word of a command line: quoted when it has a space (a name, a path)
  const qw = t => (/[\s"]/.test(String(t)) || t === '' ? `"${String(t).replace(/"/g, "'")}"` : String(t));
  // a selection's text (the Studio's: 'A:30-40, A:52', '#2/B') as a command's specification that selects exactly it, else
  // null (studiocmd parseSpec / toSelect: the command stores what the panel would)
  function specFor(text) {
    const t = String(text || '').trim(); if (!t) return null;
    for (const c of [cmdSpec(t), /^#\d+\//.test(t) || /^[*~]/.test(t) ? t : '/' + t, t]) {
      if (!c || c === 'sel' || /\s/.test(c)) continue;
      try { if (CMD.toSelect(CMD.parseSpec(c)) === t) return c; } catch (e) { /* not a specification */ }
    }
    return null;
  }
  // a panel change no command expresses exactly (a selection text no specification gives): done as before, the log says so
  const noCommand = (what, fn, name) => change(fn, name).then(m => { logLine(`(${what}: no command gives exactly this - done in the panel)`, 'ok'); return m; });
  const resSpec = r => { const Rr = S.trace.residues; return `#${(Rr.obj[r] || 0) + 1}/${Rr.chain0[r]}:${Rr.num[r]}`; };   // (the model named: the same chain and number in another model is not this residue)
  function renderColours() {
    const box = $('#colours'); if (!SCol || !box || box.closest('.pane').hidden) return;
    SCol.panel(box, {spec: () => spec, run: line => command(line), selection: () => { try { return selText(); } catch (e) { return ''; } },
      selSpec: () => cmdSpec(), objects: () => ctx.objects(), nameOf, status: (t, bad) => status(t, bad), themes: () => myThemes(),
      chains: k => chainsOf(k).map(x => ({id: x.id, kind: x.kind, n: x.nKind, entity: x.entity, colour: S.residueColour(x.r0)})),
      tool: t => { setTool(t); renderColours(); }, toolNow: () => tool});
  }
  // markers, axes, planes and measurements (web/studioannot.js: the Labels tab's own part)
  function renderGeom() {
    const A = window.CelerisStudioAnnot; if (!A || !$('#annot')) return;
    A.panel($('#annot'), {spec: () => spec, change, values: () => S.annotations, selection: () => { try { return selText(); } catch (e) { return ''; } },
      run: line => command(line), status: (t, bad) => status(t, bad)});
  }

  // ---------------------------------------------------------------- the project (or the Studio's own)
  async function loadSources() {
    sources = await api('/api/project/studio/sources');
    $('#proj').innerHTML = sources.own ? '<b>Studio files</b> <span class="muted">(no project)</span>' : `<b>${esc(sources.name)}</b>`;
    $('#proj').title = sources.own ? `Files and entries are kept in ${sources.root}` : sources.root;
    $('#home').href = withProject('/project');
    const opt = (v, t) => `<option value="${esc(v)}">${esc(t)}</option>`;
    const groups = [
      ['Model jobs', sources.models.map(j => opt('mjob:' + j.job, `${j.name} (${j.type})`))],
      ['Map jobs', sources.maps.map(j => opt('vjob:' + j.job, `${j.name} (${j.type})`))],
      ['Placed molecules', (sources.placements || []).map(j => opt('pjob:' + j.job, `${j.name}${j.label ? '' : ' (Place molecules)'}`))],
      ['Model files', sources.model_files.map(f => opt('mpath:' + f.path, f.path))],
      ['Map files', sources.map_files.map(f => opt('vpath:' + f.path, f.path))],
    ].filter(g => g[1].length);
    $('#src').innerHTML = groups.map(([g, o]) => `<optgroup label="${g}">${o.join('')}</optgroup>`).join('');
    $('#fromprj').hidden = !groups.length;
    $('#fetch').disabled = !!sources.view_only; $('#scsave').disabled = !!sources.view_only;
    renderScenes(); renderSettings();
  }
  function objectOf(v) {
    const [k, ...rest] = String(v).split(':'), x = rest.join(':');
    if (k === 'mjob') return {model: {job: x}};
    if (k === 'vjob') return {map: {job: x}};
    if (k === 'mpath') return {model: {path: x}};
    if (k === 'vpath') return {map: {path: x}};
    if (k === 'pjob') return placementObject(x);
    return null;
  }
  // a placement as a new object: the illustration's colours and the scene drawn as its molecules (no tomogram greys)
  const placementObject = job => ({placement: {job: String(job)}, palette: 'cellular'});
  async function add(objs) {
    const first = !spec.objects.some(o => o.type === 'model') && [].concat(objs).some(o => o.model);
    await change(sp => {
      if (!sp.objects.length) {                     // a new scene: its preset (blank: Crisp), the page's background
        sp.render_mode = sp.render_mode || 'soft_outline';
        sp.colors = Object.assign({bg: themeBg()}, sp.colors || {});
        if ([].concat(objs).some(o => o.placement)) { sp.render_mode = 'cellular'; delete sp.colors; }   // (placed molecules: a cellular landscape's look, its own white)
      }
      for (const o of [].concat(objs)) {
        // a second map: drawn as a mesh over the first in a scene with a model (studioscene overlays), else hidden at first
        if (o.map && sp.objects.some(e => e.type === 'map' && e.visible !== false)) {
          if (sp.objects.some(e => e.type === 'model' || e.model)) o.surface = o.surface || 'mesh'; else o.visible = o.visible ?? false;
        }
        if (o.map && !o.surface && sp.objects.some(e => e.type === 'model' || e.model)) o.surface = 'transparent';   // (the model inside it seen)
        sp.objects.push(o);
      }
    }, 'open');
    selObj = spec.objects.length - 1;
    renderObjects();
    if (first) await startupRun();
  }
  // the user's startup script (studioscript.js startup; studio_startup.cxc in the Celeris folder): run when a scene
  // gets its first model - a default look for every structure; its lines logged as a script's, an error said and left
  let startupInfo = null;
  async function startupRun() {
    if (!SCR) return;
    try { startupInfo = await api('/api/project/studio/startup'); } catch (e) { startupInfo = null; return; }
    renderScenes();
    if (!startupInfo.on) return;
    const sc = SCR.parse(startupInfo.text || '', 'startup');
    if (!sc.lines.length) return;
    logLine(`startup script (${startupInfo.path}): ${sc.lines.length} command${sc.lines.length === 1 ? '' : 's'} - startup off turns it off`, 'ok');
    try { await SCR.runScript(sc, line => command(line, {script: true}), {key: 'startup'}); }
    catch (e) { logLine(e.message, 'bad'); status(e.message, true); }
  }
  // the project's job or file: the command that opens it (open job:31 model, open job:12 map, open job:40, open models/x.cif)
  function openLine(v) {
    const [k, ...rest] = String(v).split(':'), x = rest.join(':');
    if (k === 'mjob') return `open job:${x} model`;
    if (k === 'vjob') return `open job:${x} map`;
    if (k === 'pjob') return `open job:${x}`;
    if ((k === 'mpath' && /\.(cif|mmcif|pdb|ent)$/i.test(x)) || (k === 'vpath' && /\.(mrc|map|ccp4)$/i.test(x))) return `open ${qw(x)}`;
    return null;
  }
  $('#add').onclick = () => { const v = $('#src').value, line = openLine(v), o = objectOf(v); if (line) command(line).catch(() => {}); else if (o) add(o); };
  const isEmdb = id => /^EMD-?\d{3,6}$/i.test(id) || /^\d{3}$|^\d{5,6}$/.test(id);
  const isEntry = id => isEmdb(id) || /^[0-9][A-Za-z0-9]{3}$/.test(id) || /^pdb_[A-Za-z0-9]{8}$/i.test(id) || /^AF-/i.test(id);
  // emdbFile: which of an EMDB entry's maps (primary, half1, half2, additionalN, maskN: studio.emdb_file_key)
  async function fetchEntry(id, withMap, assembly = '', emdbFile = '') {
    const emdb = isEmdb(id);
    busyOn(`Downloading ${id}${emdbFile && emdbFile !== 'primary' ? ' ' + emdbFile : ''}…`); status(`downloading ${id}…`);
    try {
      const d = await api('/api/project/studio/fetch', emdb ? Object.assign({emdb: id.toUpperCase().replace(/^EMD-?/, '')}, emdbFile ? {emdb_file: emdbFile} : {}) : Object.assign({pdb: id, with_map: withMap}, assembly ? {assembly} : {}));
      // (the Add list gains the files: refreshed beside the first picture, not before it - a project's list of jobs and
      // files is read again for it)
      loadSources().catch(() => {});
      if (d.notes && d.notes.length) status(d.notes.join(' · '));
      return d.objects;
    } catch (e) {
      const m = String(e.message).replace(new RegExp('^' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ':\\s*', 'i'), '');
      throw new Error(`Could not download ${id}: ${m}`);
    } finally { busyOff(); }
  }
  // an entry id or a project path -> objects added (the command line's open, ?load=, the Fetch box)
  // flag: 'map' - an entry with its map, a job's map; 'model' - a job's model (open 7A4M map, open job:31 model)
  // extra: {assembly} - the model drawn as that biological assembly (open 1STM assembly 1)
  async function open(x, flag = null, extra = {}) {
    x = String(x).trim();
    const withMap = flag === 'map' || flag === true, asm = (extra && extra.assembly) || '';
    if (isEntry(x) && extra && extra.files && extra.files.length) {      // (an EMDB entry's chosen maps: open EMD-7770 map half1 half2)
      if (!isEmdb(x)) throw new Error(`${x}: half maps, additional maps and masks are an EMDB entry's (open EMD-7770 map half1)`);
      const objs = [];
      for (const f of extra.files) objs.push(...await fetchEntry(x, false, '', f));
      await add(objs);
      return `opened ${objs.map(o => o.name || x).join(', ')}`;
    }
    if (isEntry(x)) {
      if (asm && isEmdb(x)) throw new Error(`${x}: a map has no biological assemblies`);
      const o = await fetchEntry(x, withMap, asm); await add(o);
      // (with its map only when one came: an entry without an EMDB map opens its model alone - the server's note says why)
      const gotMap = o.some(e => e && e.map);
      return `opened ${x}${withMap ? (gotMap ? ' with its map' : ' without a map') : ''}${asm ? (o.some(e => e.assembly) ? ` as assembly ${asm}` : ` (RCSB's assembly ${asm} file)`) : ''}`;
    }
    if (/\.(mrc|map|ccp4)$/i.test(x)) { if (asm) throw new Error(`${x}: a map has no biological assemblies`); await add({map: {path: x}}); return `opened ${x}`; }
    if (/\.(cif|mmcif|pdb|ent)$/i.test(x)) { await add(Object.assign({model: {path: x}}, asm ? {assembly: asm} : {})); return `opened ${x}${asm ? ' as assembly ' + asm : ''}`; }
    if (asm) throw new Error(`${x}: assembly N goes with a PDB entry or a model file (open 1STM assembly 1)`);
    const jm = /^job:?\s*(\d+)$/i.exec(x);
    if (jm) {                                       // job:31 - a finished job of the project: its placed molecules, model or map
      const id = +jm[1], pl = (sources.placements || []).some(j => j.job === id), m = sources.models.some(j => j.job === id), v = sources.maps.some(j => j.job === id);
      if (pl && !flag) { await add(placementObject(id)); return `opened job ${id} (placed molecules)`; }
      if (flag === 'map' && v) { await add({map: {job: String(id)}}); return `opened job ${id}'s map`; }
      if (flag === 'model' && m) { await add({model: {job: String(id)}}); return `opened job ${id}'s model`; }
      if (flag) throw new Error(`job ${id}: no ${flag}`);
      if (m || v) { await add(m ? {model: {job: String(id)}} : {map: {job: String(id)}}); return `opened job ${id}`; }
      throw new Error(`job ${id}: not a finished job with placed molecules, a model or a map`);
    }
    if (/\.(fasta|fa|faa|a3m|sto|stockholm|aln)$/i.test(x)) {
      await projectReady;
      const r = await fetch(withProject('/api/project/file?path=' + encodeURIComponent(x)), {headers: hdr()});
      if (!r.ok) throw new Error(`no file ${x} in the project`);
      return addAlignment(x.split('/').pop(), await r.text());
    }
    throw new Error(`${x}: not a PDB / AlphaFold DB / EMDB id or a model, map or alignment file`);
  }
  // an EMDB id typed: the entry's maps listed (primary, half maps, additional maps, masks with their sizes; the EMDB's
  // archive - studio.emdb_listing), the ones ticked fetched - open EMD-N, or open EMD-N map half1 half2 ...
  let emdbList = null, emdbAsk = 0;
  const KIND_NAME = {primary: 'Primary map', half: 'Half map', additional: 'Additional map', mask: 'Mask'};
  const mb = b => b == null ? '' : b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? Math.round(b / 1e6) + ' MB' : Math.max(1, Math.round(b / 1e3)) + ' kB';
  function emdbBox() {
    const box = $('#femdb'), L = emdbList;
    box.hidden = !L; $('#fmaprow').hidden = !!L || isEmdb($('#fid').value.trim());
    if (!L) return;
    if (L.loading || L.error) { box.innerHTML = `<div class="note">${L.loading ? `Listing EMD-${esc(L.id)}'s maps…` : esc(L.error)}</div>`; return; }
    box.innerHTML = `<div class="note">EMD-${esc(L.id)}${L.title ? ': ' + esc(L.title) : ''} - the maps to download</div>` + L.files.map(f =>
      `<label class="emf" title="${esc(f.name)}${f.unpacked ? ' · ' + mb(f.unpacked) + ' unpacked' : ''}"><input type="checkbox" data-k="${esc(f.key)}" ${L.pick.has(f.key) ? 'checked' : ''}>
        <span>${KIND_NAME[f.kind] || f.kind}${f.kind === 'primary' ? '' : ' ' + f.n}</span><span class="muted">${mb(f.bytes)}</span><span class="emd">${esc(f.label || '')}</span></label>`).join('');
    box.querySelectorAll('[data-k]').forEach(c => c.onchange = () => { if (c.checked) L.pick.add(c.dataset.k); else L.pick.delete(c.dataset.k); });
  }
  async function emdbListFor(id) {
    const n = ++emdbAsk, e = id.toUpperCase().replace(/^EMD-?/, '');
    emdbList = {id: e, loading: true, pick: new Set(['primary'])}; emdbBox();
    try {
      const d = await api('/api/project/studio/emdb_files', {emdb: e});
      if (n !== emdbAsk) return;
      emdbList = {id: e, title: d.title || '', files: d.files || [], pick: new Set(['primary'])};
    } catch (er) { if (n !== emdbAsk) return; emdbList = {id: e, error: `EMD-${e}: ${er.message}`, pick: new Set(['primary'])}; }
    emdbBox();
  }
  let fidT = null;
  $('#fid').oninput = () => {
    clearTimeout(fidT);
    const id = $('#fid').value.trim();
    if (!isEmdb(id)) { emdbAsk++; emdbList = null; emdbBox(); return; }
    if (emdbList && emdbList.id === id.toUpperCase().replace(/^EMD-?/, '')) return;
    $('#fmaprow').hidden = true;
    fidT = setTimeout(() => emdbListFor(id), 450);
  };
  $('#fetch').onclick = async () => {
    const id = $('#fid').value.trim(); if (!id) return;
    const L = emdbList && isEmdb(id) && emdbList.id === id.toUpperCase().replace(/^EMD-?/, '') && emdbList.files ? emdbList : null;
    const keys = L ? L.files.map(f => f.key).filter(k => L.pick.has(k)) : ['primary'];
    if (L && !keys.length) { status('Tick the maps to download.', true); return; }
    // (the primary map alone: open EMD-N as before; others: open EMD-N map half1 additional 1 ...)
    const what = keys.length === 1 && keys[0] === 'primary' ? '' : ' map ' + keys.map(k => k.replace(/^(additional|mask)(\d+)$/, '$1 $2')).join(' ');
    $('#fetch').disabled = true;
    try { await command(`open ${qw(id)}${isEmdb(id) ? what : $('#fmap').checked ? ' map' : ''}`); $('#fid').value = ''; emdbAsk++; emdbList = null; emdbBox(); } catch (e) { status(e.message, true); toast(e.message); }
    $('#fetch').disabled = !!(sources && sources.view_only);
  };
  $('#fid').onkeydown = e => { if (e.key === 'Enter') { clearTimeout(fidT); $('#fetch').click(); } };

  // ---------------------------------------------------------------- files: picker and drag and drop
  const ALN = /\.(fasta|fa|faa|a3m|sto|stockholm|aln)$/i, ATTR = /\.(csv|tsv|defattr)$/i;
  async function openFiles(list) {
    for (const f of list) {
      try {
        if (ALN.test(f.name)) { status(await addAlignment(f.name, await f.text())); continue; }
        if (SCR && SCR.SCRIPT.test(f.name)) { status(await runDropped(f)); continue; }
        if (ATTR.test(f.name)) { status(await loadAttr(f, spec.objects[selObj] && spec.objects[selObj].type === 'model' ? selObj : null)); continue; }
        if (!/\.(cif|mmcif|pdb|ent|mrc|map|ccp4)$/i.test(f.name)) throw new Error(`${f.name}: not a model (.cif, .pdb), map (.mrc, .map), alignment (.fasta, .a3m, .sto) or command script (.cxc, .txt) file`);
        busyOn(`Reading ${f.name}…`);
        try {
          await projectReady;
          const r = await fetch(withProject('/api/project/studio/upload?name=' + encodeURIComponent(f.name)), {method: 'POST', headers: hdr(), body: f});
          if (!r.ok) { let t = await r.text(); try { t = JSON.parse(t).detail || t; } catch (e) { /* text */ } throw new Error(`${f.name}: ${typeof t === 'string' ? t : JSON.stringify(t)}`); }
          const d = await r.json();
          await loadSources();
          // (uploaded into the project: the command that opens it from there)
          if (/\.(cif|mmcif|pdb|ent|mrc|map|ccp4)$/i.test(d.path)) await command(`open ${qw(d.path)}`);
          else await add(d.kind === 'map' ? {map: {path: d.path}} : {model: {path: d.path}});
          if (d.renamed) status(`${f.name}: another file of that name is in the project, so this one was saved as ${d.path.split('/').pop()}.`);
        } finally { busyOff(); }
      } catch (e) { status(e.message, true); toast(e.message); }
    }
  }
  // a command script dropped or picked (.cxc, .txt): read here, not uploaded; its lines run as a script's (each logged)
  async function runDropped(f) {
    if (f.size > SCR.MAX_BYTES) throw new Error(`${f.name}: larger than ${SCR.MAX_BYTES / 1024} kB - a script is a short text`);
    const sc = SCR.parse(await f.text(), f.name);
    logLine(`script ${f.name} (a file of this computer): ${sc.lines.length} command${sc.lines.length === 1 ? '' : 's'}`, 'ok');
    const r = await SCR.runScript(sc, line => command(line, {script: true}), {key: 'drop:' + f.name});
    return `${f.name}: ${r.ran} command${r.ran === 1 ? '' : 's'} run`;
  }
  $('#pick').onclick = () => $('#files').click();
  $('#pick').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#files').click(); } };
  $('#files').onchange = e => { const l = [...e.target.files]; e.target.value = ''; openFiles(l); };
  let dragN = 0;
  window.addEventListener('dragenter', e => { if ([...(e.dataTransfer?.types || [])].includes('Files')) { dragN++; $('#dropzone').hidden = false; e.preventDefault(); } });
  window.addEventListener('dragover', e => { if ([...(e.dataTransfer?.types || [])].includes('Files')) e.preventDefault(); });
  window.addEventListener('dragleave', () => { dragN = Math.max(0, dragN - 1); if (!dragN) $('#dropzone').hidden = true; });
  window.addEventListener('drop', e => { e.preventDefault(); dragN = 0; $('#dropzone').hidden = true; if (e.dataTransfer && e.dataTransfer.files.length) openFiles([...e.dataTransfer.files]); });

  // ---------------------------------------------------------------- attribute files (studio_attr.parse; studioattr.js)
  // the file read on the server into rows kept in the scene (spec attributes: saved with it); k: the model it is for
  // (null: each row's own model, else every model) - that model is then coloured by it
  async function loadAttr(f, k) {
    const text = await f.text();
    const r = await api('/api/project/studio/attribute/parse', {text, filename: f.name});
    const msg = await change(sp => {
      sp.attributes = (sp.attributes || []).filter(a => a.name !== r.name).concat([{name: r.name, object: k, rows: r.rows, file: f.name}]);
      if (k != null && sp.objects[k]) { const o = sp.objects[k]; o.color_by = 'attribute'; o.attribute = r.name; delete o.palette; delete o.color_range; }
      return `attribute ${r.name}: ${r.rows.length} residues from ${f.name}` + (k != null ? `, #${k + 1} coloured by it` : ' (color byattribute ' + r.name + ')');
    }, 'attribute');
    return [msg].concat(r.notes || []).join(' · ');
  }

  // ---------------------------------------------------------------- alignments (conservation)
  // name: the alignment's name (a file name's extension dropped); filename: the file it came from (its extension gives
  // the format; the name itself when not given), format: fasta | a3m | stockholm when the user chose one
  async function addAlignment(name, text, objIndex = null, {filename = null, format = ''} = {}) {
    const nm = String(name).replace(/\.(fasta|fa|faa|fas|a3m|sto|stockholm|stk|aln|clustal|clw|txt)$/i, '').replace(/[^\w .-]/g, '_').slice(0, 80) || 'alignment';
    const d = await api('/api/project/studio/alignment/save', {name: nm, text, filename: filename ?? String(name), format});
    S.invalidate();                                  // (the same name with new contents: conservation resolved again)
    await loadSources();
    const k = objIndex ?? (spec.objects[selObj] && spec.objects[selObj].type === 'model' ? selObj : spec.objects.findIndex(o => o.type === 'model'));
    if (k >= 0) await command(`set #${k + 1} alignment ${qw(d.name)}`);      // (the log shows it)
    return `alignment ${d.name} (${String(d.format).toUpperCase()}): ${d.sequences} sequences, ${d.columns} columns (first: ${d.reference}, ${d.reference_length} residues)` + (k >= 0 ? `; #${k + 1} coloured by conservation` : '');
  }
  function alignmentDialog(k) {
    let file = '';                                   // (the chosen file's own name: its extension gives the format)
    $('#alnerr').textContent = ''; $('#alntext').value = ''; $('#alnfile').value = ''; $('#alnname').value = ''; $('#alnfmt').value = '';
    $('#alnm').hidden = false; $('#alnname').focus();
    $('#alnfile').onchange = async e => {
      const f = e.target.files[0]; if (!f) return;
      $('#alntext').value = await f.text(); file = f.name;
      if (!$('#alnname').value) $('#alnname').value = f.name.replace(/\.[^.]+$/, '');
      // the file's format shown and kept (an edit of the text keeps it; the user may choose another)
      const ext = (f.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
      const fmt = {'.a3m': 'a3m', '.fasta': 'fasta', '.fa': 'fasta', '.faa': 'fasta', '.fas': 'fasta', '.aln': 'fasta', '.sto': 'stockholm', '.stockholm': 'stockholm', '.stk': 'stockholm', '.clustal': 'clustal', '.clw': 'clustal'}[ext];
      $('#alnfmt').value = fmt || '';                // (an extension that says nothing: back to automatic, never the last file's)
    };
    $('#alncancel').onclick = () => { $('#alnm').hidden = true; };
    $('#alnsave').onclick = async () => {
      try { status(await addAlignment($('#alnname').value.trim() || 'alignment', $('#alntext').value, k, {filename: file, format: $('#alnfmt').value})); $('#alnm').hidden = true; }
      catch (e) { $('#alnerr').textContent = e.message; }
    };
  }

  // ---------------------------------------------------------------- models and maps
  function swatch(o, i) {
    if (o.type === 'map') return o.color || '#3CCFE0';
    if (o.type === 'placement') { const f = placeFrame(i); const t = f && f.types[0]; return t ? placeColours(o, f)[t.key] : '#8E6BBF'; }
    const CH = SC.scheme(SC.effective(spec).chain_colors);
    if (o.color_by === 'single') return o.color || CH[i % CH.length];
    return o.color_by === 'element' ? '#9AA3AF' : CH[0];
  }
  // the model panel's Cartoon section: the shape of the selected model's cartoon (spec objects[i].cartoon) and its
  // secondary structure set by hand (objects[i].ss); sliders preview while dragged and are one undo step when let go
  // (the defaults of a model's look: modelgeom CARTOON_MODERN, or CARTOON for flat_band - its own style, else the scene's
  // cartoon_style, else modern)
  const MG = window.CelerisModelGeom;
  const cartLook = o => (l => MG.CARTOON_ALIASES[l] || l)((o && o.cartoon && o.cartoon.style) || spec.cartoon_style || 'modern');
  const cartDef = o => MG.cartoonOf({style: cartLook(o)});
  // [id, key, min, max, step, label, tip, unit, modern only]
  const CART_SLIDERS = [['cw', 'width', 0.4, 6, 0.1, 'Width', 'helices and strands, across'], ['ct', 'thickness', 0.1, 2, 0.02, 'Thickness', 'helices and strands'],
    ['cbv', 'bevel', 0, 1, 0.02, 'Bevel', "a rounded rectangle's corners: their radius", 'Å', true],
    ['cbs', 'bar_scale', 0.1, 1, 0.05, 'Bar', "a barbell's bar: its thickness, x the band's", '×', true],
    ['cc', 'coil', 0.2, 2.5, 0.02, 'Coil', "the loops' diameter"], ['cn', 'nucleic', 0.4, 4, 0.1, 'Nucleic acid', 'the tube through the phosphates: its diameter'],
    ['ctu', 'tube', 1, 8, 0.1, 'Tube', 'tube helices: their diameter'], ['caw', 'arrow_width', 0.5, 8, 0.1, 'Arrow', "a strand's arrow: its width"],
    ['csm', 'smooth', 0, 1, 0.05, 'Strands', 'strands straightened through their pleat: 0 on the C-alphas, 1 smooth', '', true]];
  const CART_XS = {modern: [['rect', 'rounded rectangle'], ['stadium', 'flat, round edges'], ['oval', 'oval'], ['barbell', 'barbell']],
    flat_band: [['stadium', 'flat, round edges'], ['oval', 'oval'], ['rect', 'rounded rectangle']]};
  // the tube look's radius (the model panel under Style, and the Cartoon section): a slider whose drag previews, its
  // end runs cartoon style #N radius r (cartoonWire: data-ck)
  function tubeRow(o, id = 'crad') {
    const r = Object.assign(cartDef(o), o.cartoon || {}).radius;
    return `<div class="row"><label for="${id}" title="the tube's radius (Å): a thin trace 0.3, the default 0.8">Radius</label><input type="range" id="${id}" data-ck="radius" data-unit="Å" min="0.1" max="3" step="0.05" value="${r}" style="flex:1"><output id="${id}v" style="min-width:44px">${(+r).toFixed(2)} Å</output></div>`;
  }
  function cartoonRows(o) {
    const look = cartLook(o), modern = look !== 'flat_band', c = Object.assign(cartDef(o), o.cartoon || {}), nss = (o.ss || []).length;
    const opt0 = (v, t, cur) => `<option value="${v}" ${cur === v ? 'selected' : ''}>${t}</option>`;
    if (look === 'tube') return `<details class="cartoon" ${o.cartoon || o.nucleotides || nss ? 'open' : ''}><summary>Cartoon shape${o.cartoon || o.nucleotides ? ' ●' : ''}</summary>
      <div class="row"><label for="clook" title="tube: one uniform tube through the C-alphas and phosphates, no helices, strands or arrows">Look</label><select id="clook">${opt0('modern', 'Bevelled (default)', look)}${opt0('flat_band', 'Flat bands', look)}${opt0('tube', 'Tube (trace)', look)}</select></div>
      <div class="note">The radius is set under Style; a worm (size #N byattribute bfactor target cartoon) follows this radius.</div>
      ${nucRows(o)}
      <div class="row"><button id="creset" ${o.cartoon ? '' : 'disabled'} title="the default shape">Default shape</button>
        <button id="cssreset" ${nss ? '' : 'disabled'} title="secondary structure as computed from the C-alpha geometry">Computed secondary structure</button></div>
    </details>`;
    const hide = k => (k === 'tube' && c.helix !== 'tube') || (k === 'arrow_width' && !c.arrows) || (k === 'bevel' && c.xsection !== 'rect')
      || (k === 'bar_scale' && c.xsection !== 'barbell');
    const rng = ([id, k, lo, hi, st, lab, tip, unit = 'Å', mod = false]) => (mod && !modern ? '' : `<div class="row" ${hide(k) ? 'hidden' : ''}><label for="${id}" title="${esc(tip)}">${lab}</label><input type="range" id="${id}" data-ck="${k}" data-unit="${unit}" min="${lo}" max="${hi}" step="${st}" value="${c[k]}" style="flex:1"><output id="${id}v" style="min-width:44px">${(+c[k]).toFixed(2)}${unit ? ' ' + unit : ''}</output></div>`);
    const opt = (v, t, cur) => `<option value="${v}" ${cur === v ? 'selected' : ''}>${t}</option>`;
    return `<details class="cartoon" ${o.cartoon || o.nucleotides || nss ? 'open' : ''}><summary>Cartoon shape${o.cartoon || o.nucleotides ? ' ●' : ''}</summary>
      <div class="row"><label for="clook" title="Bevelled: smooth frames, bevelled bands, strands straightened (the default); Flat bands: thin flat bands with linearly interpolated sides; Tube: a uniform tube through the C-alphas">Look</label><select id="clook">${opt('modern', 'Bevelled (default)', look)}${opt('flat_band', 'Flat bands', look)}${opt('tube', 'Tube (trace)', look)}</select>
        ${modern ? `<select id="cqual" aria-label="cartoon quality" title="rings per residue and points around them: auto by the model's size">${[['auto', 'auto quality'], ['low', 'low'], ['medium', 'medium'], ['high', 'high'], ['max', 'max']].map(([v, t]) => opt(v, t, c.quality)).join('')}</select>` : ''}</div>
      ${CART_SLIDERS.map(rng).join('')}
      <div class="row"><label for="cxs">Cross-section</label><select id="cxs">${CART_XS[modern ? 'modern' : 'flat_band'].map(([v, t]) => opt(v, t, c.xsection)).join('')}</select></div>
      <div class="row"><label for="chx">Helices</label><select id="chx"><option value="ribbon" ${c.helix === 'ribbon' ? 'selected' : ''}>ribbons</option><option value="tube" ${c.helix === 'tube' ? 'selected' : ''}>tubes</option></select>
        <label class="muted" style="min-width:0"><input type="checkbox" id="carr" ${c.arrows ? 'checked' : ''}> arrows</label></div>
      ${modern ? `<div class="row"><label for="ccol" title="sharp: each residue its own colour; blend: from one C-alpha to the next">Colours</label><select id="ccol">${opt('sharp', 'sharp per residue', c.colors)}${opt('blend', 'blended', c.colors)}</select></div>` : ''}
      ${nucRows(o)}
      <div class="row"><button id="creset" ${o.cartoon ? '' : 'disabled'} title="the default shape">Default shape</button>
        <button id="cssreset" ${nss ? '' : 'disabled'} title="secondary structure as computed from the C-alpha geometry">Computed secondary structure</button></div>
      ${nss ? `<div class="note">${nss} secondary-structure setting${nss === 1 ? '' : 's'} by hand: ${esc(o.ss.slice(-3).map(e => e.select + ' ' + e.type).join('; '))}${nss > 3 ? ' …' : ''}</div>` : ''}
    </details>`;
  }
  // the model's nucleotides (objects[i].nucleotides; the nucleotides command): style and colour, '' the scene's default
  const NUC_OPTS = [['', 'default'], ['slab', 'slabs'], ['slab:ring', 'rings'], ['fill', 'filled'], ['ladder', 'ladder'], ['stubs', 'stubs'],
    ['sticks', 'sticks'], ['off', 'tube only']];
  function nucRows(o) {
    const d = o.nucleotides || {}, cur = d.style ? d.style + (d.style === 'slab' && d.shape === 'ring' ? ':ring' : '') : '';
    return `<div class="row"><label for="cnuc" title="nucleic-acid bases: slabs over the backbone tube, filled rings, a ladder of base pairs (Watson-Crick and wobble, found by H-bond geometry), stubs or sticks">Nucleotides</label><select id="cnuc">${NUC_OPTS.map(([v, t]) => `<option value="${v}" ${v === cur ? 'selected' : ''}>${t}</option>`).join('')}</select>
      <select id="cnucc" aria-label="nucleotide colour" title="the bases' colour: the model's (its colour scheme) or each base its own (A, C, G, U, T)"><option value="model" ${d.color !== 'base' ? 'selected' : ''}>model</option><option value="base" ${d.color === 'base' ? 'selected' : ''}>by base</option></select></div>`;
  }
  const nucSet = (o, patch) => {
    const d = Object.assign({}, o.nucleotides, patch);
    for (const k of Object.keys(d)) if (d[k] == null || d[k] === '' || (k === 'color' && d[k] === 'model')) delete d[k];
    if (Object.keys(d).length) o.nucleotides = d; else delete o.nucleotides;
  };
  const cartSet = (o, k, v) => {
    const c = Object.assign({}, o.cartoon, {[k]: v});
    if (k === 'style') { if (v === (spec.cartoon_style || 'modern')) delete c.style; }
    else if (c[k] === cartDef(o)[k]) delete c[k];
    if (Object.keys(c).length) o.cartoon = c; else delete o.cartoon;
  };
  // a cartoon slider's drag: one preview per frame (the latest value; coarser for large models), the full ribbon at
  // rest - 250 ms after the last input, still dragging - and the end of the drag at whichever comes first of change,
  // pointerup / pointercancel / lostpointercapture, keyup, the window's blur (a change event does not come when the
  // slider ends where it began, or the pointer is let go outside the window): one undo step if the value changed, else the
  // scene's own cartoon again at full detail. Each step is idempotent.
  let cartRaf = 0, cartIdle = 0, cartDrag = null;
  const CART_OPT = {bar_scale: 'barScale', arrow_width: 'arrowWidth'};      // (the cartoon command's names of the spec's keys)
  const cartCmd = (k, v) => command(`cartoon style #${selObj + 1} ${k === 'style' ? v : (CART_OPT[k] || k) + ' ' + v}`).catch(() => {});
  const cartSpec = () => { const sp2 = clone(spec); cartSet(sp2.objects[selObj], cartDrag.k, cartDrag.v); return sp2; };
  function cartFinish() {
    if (!cartDrag) return;
    const d = cartDrag; cartDrag = null;
    if (cartRaf) { cancelAnimationFrame(cartRaf); cartRaf = 0; }
    clearTimeout(cartIdle);
    if (d.v !== d.v0) command(`cartoon style #${selObj + 1} ${CART_OPT[d.k] || d.k} ${d.v}`).catch(() => {});
    else S.cartoonPreview(clone(spec), false);
  }
  window.addEventListener('blur', cartFinish);
  function cartoonWire() {
    document.querySelectorAll('#objset input[data-ck]').forEach(el => {
      const k = el.dataset.ck, out = $('#' + el.id + 'v');
      el.oninput = () => {
        out.textContent = (+el.value).toFixed(2) + (el.dataset.unit ? ' ' + el.dataset.unit : '');
        if (!cartDrag || cartDrag.k !== k) { cartFinish(); const o = spec.objects[selObj] || {}; cartDrag = {k, v0: Object.assign(cartDef(o), o.cartoon)[k], v: +el.value}; }
        cartDrag.v = +el.value;
        if (!cartRaf) cartRaf = requestAnimationFrame(() => { cartRaf = 0; if (cartDrag) S.cartoonPreview(cartSpec(), true); });
        clearTimeout(cartIdle);
        // (the rest's full draw never before the frame's preview: a frame slower than the rest - SwiftShader on a
        // loaded machine - drew full detail, then the late preview over it; the rest waits for that frame)
        cartIdle = setTimeout(function rest() { if (!cartDrag) return; if (cartRaf) { cartIdle = setTimeout(rest, 50); return; } S.cartoonPreview(cartSpec(), false); }, 250);
      };
      for (const ev of ['change', 'pointerup', 'pointercancel', 'lostpointercapture', 'keyup']) el.addEventListener(ev, cartFinish);
    });
    if (!$('#clook')) return;
    // (each runs its command: cartoon style #N ..., set #N nucleotides ..., ss #N reset - the log shows it)
    $('#clook').onchange = e => cartCmd('style', e.target.value);
    if ($('#cxs')) $('#cxs').onchange = e => cartCmd('xsection', e.target.value);
    if ($('#chx')) $('#chx').onchange = e => cartCmd('helix', e.target.value);
    if ($('#carr')) $('#carr').onchange = e => cartCmd('arrows', e.target.checked);
    if ($('#cqual')) $('#cqual').onchange = e => cartCmd('quality', e.target.value);
    if ($('#ccol')) $('#ccol').onchange = e => cartCmd('colors', e.target.value);
    $('#creset').onclick = () => command(`cartoon style #${selObj + 1} reset`).catch(() => {});
    if ($('#cnuc')) {
      const NUC_WORD = {'': 'default', 'slab:ring': 'rings'};
      $('#cnuc').onchange = e => command(`set #${selObj + 1} nucleotides ${NUC_WORD[e.target.value] || e.target.value}`).catch(() => {});
      $('#cnucc').onchange = e => command(`set #${selObj + 1} nucleotideColor ${e.target.value}`).catch(() => {});
    }
    $('#cssreset').onclick = () => command(`ss #${selObj + 1} reset`).catch(() => {});
  }
  // the selection's secondary structure set by hand (the Selection tab, ss sel helix): one entry per model it is in
  function ssSelection(type) {
    const T = S.trace; if (!T || !selRes.size) throw new Error('nothing is selected');
    const R = T.residues, per = new Map();
    for (const r of selRes) { const o = R.obj[r]; if (!per.has(o)) per.set(o, new Set()); per.get(o).add(r); }
    return change(sp => {
      for (const [o, set] of per) {
        const x = sp.objects[o]; if (!x || x.type !== 'model') continue;
        const t = selText(set).replace(/#\d+\//g, '');
        x.ss = (x.ss || []).concat([{select: t, type}]).slice(-200);
      }
      return `${selRes.size} residue${selRes.size === 1 ? '' : 's'}: ${type}`;
    }, 'secondary structure');
  }
  // the molecular surface's detail (molecular_surface.spacing, A; '' the size-chosen grid, about 1 A)
  const SURF_DETAIL = [['', 'standard (about 1 Å)'], ['0.7', 'fine (0.7 Å)'], ['0.5', 'finer (0.5 Å)'], ['0.35', 'finest (0.35 Å)']];
  const STYLE_NAMES = {cartoon: 'cartoon', sticks: 'sticks', ball: 'ball and stick', spheres: 'spheres', surface: 'surface'};
  function renderObjects() {
    const had = document.activeElement && document.activeElement.closest && document.activeElement.closest('#objs li[data-i]');
    const hadI = had ? had.dataset.i : null;
    const kind = o => o.type === 'map' ? 'map' : o.type === 'placement' ? 'molecules' : (STYLE_NAMES[o.style] || 'cartoon');
    $('#objs').innerHTML = spec.objects.map((o, i) => `<li data-i="${i}" class="${i === selObj ? 'sel' : ''}" tabindex="0" role="option" aria-selected="${i === selObj}" aria-label="${esc(nameOf(i))}, ${esc(kind(o))}${o.visible === false ? ', hidden' : ''}">
      <button class="eye ${o.visible === false ? 'off' : ''}" data-eye="${i}" aria-pressed="${o.visible !== false}" title="${o.visible === false ? 'Show' : 'Hide'} it">${o.visible === false ? '◌' : '●'}</button>
      <span class="sw" style="background:${esc(swatch(o, i))}"></span><span class="nm" title="${esc(nameOf(i))}">#${i + 1} ${esc(nameOf(i))}</span>
      <span class="kd">${esc(kind(o))}</span><button class="x quiet" data-x="${i}" title="Remove it from the scene" aria-label="remove">×</button>${STS ? STS.rows(o, i, resolved() && resolved().objects && resolved().objects[i], esc) : ''}</li>`).join('')
      || '<li class="muted" style="cursor:default;display:block">Nothing open yet.</li>';
    $('#objs').querySelectorAll('li[data-i]').forEach(li => {
      li.onclick = e => { if (e.target.closest('button')) return; selObj = +li.dataset.i; renderObjects(); const x = $(`#objs li[data-i="${selObj}"]`); if (x) x.focus(); };
      li.onkeydown = e => {
        if (e.target !== li) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); li.click(); }
        else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); const n = li[e.key === 'ArrowDown' ? 'nextElementSibling' : 'previousElementSibling']; if (n) n.focus(); }
      };
    });
    if (hadI != null) { const x = $(`#objs li[data-i="${hadI}"]`); if (x) x.focus(); }
    $('#objs').querySelectorAll('[data-eye]').forEach(b => b.onclick = () => {
      const i = +b.dataset.eye;
      command(`${spec.objects[i].visible === false ? 'show' : 'hide'} #${i + 1} models`).catch(() => {});
    });
    $('#objs').querySelectorAll('[data-x]').forEach(b => b.onclick = () => removeObject(+b.dataset.x));
    // (a multi-model object's states: each control its state command; the slider shows a state while it is dragged)
    if (STS) STS.wire($('#objs'), line => command(line).catch(() => {}), (k, st) => { if (applied && S.stateShow) S.stateShow(k, st); });
    renderSettings();
  }
  // (close #N: the others' layers, labels, alignments and attribute files kept, renumbered - studiocmd removeObjects)
  function removeObject(i) {
    ifList = null;
    if (selObj >= spec.objects.length - 1) selObj = spec.objects.length - 2;     // (the panel drawn during the change: the one left)
    return command(`close #${i + 1}`).then(m => { fixSel(); renderObjects(); return m; }).catch(() => { fixSel(); renderObjects(); return ''; });
  }
  const RAMP_KEYS = ['b', 'q', 'cc', 'hydrophobicity', 'coulombic', 'conservation'];
  const COLOR_BY = [['chain', 'Chain'], ['entity', 'Entity (same sequence, same colour)'], ['ss', 'Secondary structure'], ['element', 'Element'],
    ['rainbow', 'Rainbow, N to C in each chain'], ['rainbow_model', 'Rainbow, N to C over the model'],
    ['hydrophobicity', 'Hydrophobicity (Kyte-Doolittle)'], ['coulombic', 'Charge (Coulombic potential)'], ['conservation', 'Conservation (from an alignment)'],
    ['restype', 'Residue type (charge, polarity)'], ['clustal', 'Clustal X colours'], ['resname', 'Residue name'], ['contact', 'Contacts (the partner chain)'],
    ['burial', 'Burial (relative SASA)'], ['distance', 'Distance from a part …'], ['depth', 'Distance from the centre'], ['alternate', 'Alternating residues'],
    ['b', 'B-factor'], ['q', 'Q-score'], ['cc', 'CC'], ['attribute', 'Attribute (pLDDT, deviation, a file …)'], ['copy', 'Copy (assembly, symmetry)'], ['single', 'One colour']];
  // the Colour by menu's schemes that run as commands (the log shows them)
  const COLOR_CMD = {chain: 'bychain', entity: 'bypolymer', ss: 'bysecondary', rainbow: 'rainbow', rainbow_model: 'rainbow model', hydrophobicity: 'byhydrophobicity',
    b: 'bfactor', restype: 'byrestype', clustal: 'clustal', resname: 'byresname', contact: 'bycontact', burial: 'byburial', depth: 'bydepth', alternate: 'alternate',
    copy: 'bycopy'};
  function renderSettings() {
    const box = $('#objset'), o = spec.objects[selObj];
    if (!o) { box.innerHTML = ''; return; }
    const sel = (id, opts, v) => `<select id="${id}">${opts.map(([a, b]) => `<option value="${esc(a)}" ${a === v ? 'selected' : ''}>${esc(b)}</option>`).join('')}</select>`;
    if (o.type === 'model') {
      const ramp = RAMP_KEYS.includes(o.color_by), sch = SC.RAMPS[o.color_by], rng = o.color_range || (sch && sch.range) || null;
      const ms = Object.assign({kind: 'gaussian', probe: 1.4, per_chain: false}, spec.molecular_surface || {});
      const alns = (sources && sources.alignments) || [];
      const fld = S.field;
      box.innerHTML = `<div class="card"><h2>#${selObj + 1} ${esc(nameOf(selObj))}</h2>
        <div class="row"><label for="ostyle">Style</label>${sel('ostyle', Object.entries(STYLE_NAMES).map(([k, v]) => [k, k === 'surface' ? 'molecular surface' : v]).concat([['tube', 'tube (trace)']]), o.style === 'cartoon' && cartLook(o) === 'tube' ? 'tube' : o.style)}</div>
        ${o.style === 'cartoon' && cartLook(o) === 'tube' ? tubeRow(o) : ''}
        <div class="row stack"><label for="ocby">Colour by</label>${sel('ocby', COLOR_BY, o.color_by)}</div>
        <div class="row" ${o.color_by === 'single' ? '' : 'hidden'}><label for="ocol">Colour</label><input type="color" id="ocol" value="${esc(hex6(o.color || swatch(o, selObj), '#888888'))}"></div>${AT ? AT.rows(o, selObj, resolved(), esc) : ''}
        <div class="row stack" ${ramp && o.color_by !== 'coulombic' || (o.color_by === 'coulombic' && o.style === 'surface') ? '' : 'hidden'}><label title="the colour ramp's ends">Range${sch && sch.unit ? ` (${esc(sch.unit)})` : ''}</label>
          <input id="olo" type="number" step="any" value="${rng ? rng[0] : ''}" placeholder="auto" style="width:66px;flex:none" aria-label="low end"><span class="muted">to</span>
          <input id="ohi" type="number" step="any" value="${rng ? rng[1] : ''}" placeholder="auto" style="width:66px;flex:none" aria-label="high end">
          <button class="quiet" id="orng" title="the scheme's own range" ${o.color_range ? '' : 'disabled'}>auto</button></div>
        <div class="note" ${o.color_by === 'coulombic' ? '' : 'hidden'}>${o.style === 'surface'
          ? `Potential 1.4 Å outside the surface from formal charges (Asp, Glu −1; Lys, Arg +1; free termini; metal and halide ions), dielectric 4r, in kT/e. Other ligands (ATP, heme, ...) carry no charge here.${fld ? ` ${fld.charges} charged atoms, net ${fld.net > 0 ? '+' : ''}${fld.net} e.` : ''}`
          : 'Cartoon and atoms show each residue\'s formal charge; the potential is drawn on the molecular surface (Style: molecular surface).'}</div>
        <div ${o.color_by === 'conservation' || o.alignment ? '' : 'hidden'}>
          <div class="row"><label for="oaln">Alignment</label>${sel('oaln', [['', alns.length ? 'choose…' : 'none yet'], ...alns.map(a => [a.name, a.name])], o.alignment || '')}<button id="oalnadd" title="Paste or upload a FASTA, A3M or Stockholm alignment">Add…</button></div>
          <div class="note">Entropy of each alignment column, with sequence weights; white: variable, purple: conserved; grey: no matching column.</div>
        </div>
        <div class="row" ${o.style === 'surface' ? '' : 'hidden'}><label for="otr">Transparency</label><input type="range" id="otr" min="0" max="0.9" step="0.05" value="${o.transparency ?? 0}" style="flex:1"></div>
        <div ${o.style === 'surface' ? '' : 'hidden'}>
          <div class="row"><label for="mskind">Surface</label>${sel('mskind', [['gaussian', 'Smooth (Gaussian)'], ['ses', 'Solvent excluded']], ms.kind)}</div>
          <div class="row" ${ms.kind === 'ses' ? '' : 'hidden'}><label for="msprobe">Probe radius</label><input id="msprobe" type="number" min="0.5" max="3" step="0.1" value="${ms.probe}" style="max-width:70px"><span class="muted">Å</span></div>
          <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="mschain" ${ms.per_chain ? 'checked' : ''}> One surface per chain</label></div>
          <div class="row"><label for="msgrid" title="the surface's grid: finer shows smaller grooves and bumps (and takes longer to make)">Detail</label>${sel('msgrid', SURF_DETAIL.concat(ms.spacing && !SURF_DETAIL.some(x => +x[0] === ms.spacing) ? [[String(ms.spacing), ms.spacing + ' Å']] : []), ms.spacing ? String(ms.spacing) : '')}</div>
        </div>${cartoonRows(o)}${SY ? SY.rows(o, selObj, resolved() && resolved().objects[selObj], esc) : ''}${chainRows(selObj)}${FT ? FT.rows(o, selObj) : ''}${finishRows(o)}</div>`;
      chainWire(selObj); cartoonWire(); if (FT) FT.wire(selObj);
      if (SY) SY.wire(selObj, $, line => command(line).catch(() => {}));
      if (AT) AT.wire(selObj, change, $, loadAttr, line => command(line));
      // (each runs its command: style #N stick, surface #N, color #N ..., set #N colorBy ..., set #N range ... - the log shows it)
      const N = `#${selObj + 1}`, run = line => command(line).catch(() => {});
      $('#ostyle').onchange = e => {
        const v = e.target.value;
        // (tube: the cartoon's tube look; cartoon from the tube look: the scene's look again)
        if (v === 'cartoon' && cartLook(o) === 'tube' && o.style === 'cartoon') { run(`cartoon style ${N} ${spec.cartoon_style && spec.cartoon_style !== 'tube' ? spec.cartoon_style : 'modern'}`); return; }
        run(v === 'surface' ? `surface ${N}` : `style ${N} ${{sticks: 'stick', spheres: 'sphere'}[v] || v}`);
      };
      $('#ocby').onchange = e => {
        const v = e.target.value;
        if (v === 'conservation' && !o.alignment) { if (alns.length === 1) run(`set ${N} alignment ${qw(alns[0].name)}`); else alignmentDialog(selObj); return; }
        if (COLOR_CMD[v]) { command(`color #${selObj + 1} ${COLOR_CMD[v]}`).catch(() => {}); return; }
        if (v === 'distance') { const f = (window.prompt('Distance from which atoms? (ligand, /B, :ATP)', 'ligand') || '').trim(); if (f) command(`color #${selObj + 1} bydistance from ${qw(f)}`).catch(() => renderSettings()); else renderSettings(); return; }
        run(`set ${N} colorBy ${v}`);
      };
      $('#ocol').onchange = e => run(`set ${N} color ${e.target.value}`);
      const setRange = () => { const a = parseFloat($('#olo').value), b = parseFloat($('#ohi').value); if (isFinite(a) && isFinite(b) && a !== b) run(`set ${N} range ${a},${b}`); };
      $('#olo').onchange = setRange; $('#ohi').onchange = setRange;
      $('#orng').onclick = () => run(`set ${N} range auto`);
      $('#oaln').onchange = e => { const v = e.target.value; if (v) run(`set ${N} alignment ${qw(v)}`); };
      $('#oalnadd').onclick = () => alignmentDialog(selObj);
      $('#otr').onchange = e => run(`set ${N} transparency ${+e.target.value}`);
      // (the molecular surface: surface #N gaussian / probeRadius / perChain / gridSpacing)
      $('#mskind').onchange = e => run(`surface ${N} gaussian ${e.target.value === 'gaussian'}`);
      $('#msprobe').onchange = e => { const p = parseFloat(e.target.value); if (p >= 0.5 && p <= 3) run(`surface ${N} probeRadius ${p}`); };
      $('#mschain').onchange = e => run(`surface ${N} perChain ${e.target.checked}`);
      $('#msgrid').onchange = e => run(`surface ${N} gridSpacing ${e.target.value ? +e.target.value : 'auto'}`);
    } else if (o.type === 'placement') {
      placePanel(box, o, sel); return;
    } else {
      mapPanel(box, o, sel);
    }
    finishWire();
  }
  // ---------------------------------------------------------------- a placement's panel (placed molecules)
  // The job's tomogram, the types' palette and colouring, each type (shown, colour, opacity, outline, smooth surface,
  // which copies - all, membrane-bound or free - and the bound ones' own colour), each membrane (shown, colour, opacity,
  // a colour per piece), the slab (axis or across the view, position, thickness, cut faces closed), the surfaces' detail
  // and the tomogram's greys; viewspec PLACEMENT_KEYS, each change one undo step (sliders: when let go)
  // (the labels of the Colours panel's library - studiocolour.js LIBRARY - for the same names)
  const PLACE_PAL = [['cellular', 'Cellular'], ['illustrative', 'Illustrative'], ['goodsell', 'Goodsell pastel'], ['okabe_ito', 'Okabe-Ito (colour-blind safe)'],
    ['tol_bright', 'Tol bright (colour-blind safe)'], ['ibm', 'IBM (colour-blind safe)'], ['pastel', 'Pastel'], ['muted', 'Tol muted (colour-blind safe)'], ['vivid', 'Vivid'], ['studio', 'Studio bright'], ['job', 'The job\'s own']];
  const PLACE_BY = [['type', 'Type'], ['class', 'Class'], ['score', 'Score'], ['depth', 'Depth (z)'], ['membrane', 'Distance to a membrane'], ['orientation', 'Orientation'], ['half', 'Half set'], ['localres', 'Local resolution']];
  const SMOOTH = [['', 'as the map'], ['10', 'smooth (10 Å)'], ['15', 'smoother (15 Å)'], ['20', 'smooth blobs (20 Å)'], ['30', 'rounded (30 Å)']];
  function placeFrame(i) { const r = resolved(); return r && r.frame && r.frame.kind === 'placement' && r.frame.object === i ? r.frame : null; }
  function placeColours(o, f) { return window.CelerisStudioPlace.typeColours(f.types, o.palette || 'job', o.types || {}, (f.edits || {}).colors || {}); }
  function placePanel(box, o, sel) {
    const f = placeFrame(selObj), k = selObj;
    if (!f) { box.innerHTML = `<div class="card"><h2>#${k + 1} ${esc(nameOf(k))}</h2><div class="note">${o.visible === false ? 'Hidden.' : 'Loading the placement…'}</div></div>`; return; }
    const cols = placeColours(o, f), hidden = new Set((f.edits || {}).hidden || []), mem = !!f.membranes, unit = f.units.find(u => u.name === f.unit) || {};
    const T = key => (o.types || {})[key] || {}, G = key => (o.segments || {})[key] || {};
    const pct = v => Math.round(100 * (v ?? 1));
    const typeRows = f.types.map(t => {
      const e = T(t.key), n = (unit.counts || {})[t.key] ?? t.n ?? 0, op = e.opacity ?? (f.edits.opacity || {})[t.key] ?? t.opacity ?? 1;
      const bad = t.check && t.check.verdict && t.check.verdict !== 'placed';
      return `<div class="ptype" data-t="${esc(t.key)}">
        <div class="row"><input type="checkbox" class="pvis" ${e.visible ?? !hidden.has(t.key) ? 'checked' : ''} aria-label="show ${esc(t.label)}">
          <input type="color" class="pcol" value="${esc(cols[t.key])}" aria-label="colour of ${esc(t.label)}"><span class="nm" title="${esc(t.label)} (${esc(t.key)})">${esc(t.label)}</span>
          <span class="muted">${Number(n).toLocaleString()}</span></div>
        ${bad ? `<div class="note warn">Placement check: ${esc(t.check.verdict)} (z ${(+t.check.z || 0).toFixed(1)}).</div>` : ''}
        <div class="row"><label>Opacity</label><input type="range" class="pop" min="0" max="100" step="5" value="${pct(op)}" style="flex:1"><output>${pct(op)} %</output></div>
        <div class="row"><label>Surface</label>${`<select class="psm">${SMOOTH.map(([a, b]) => `<option value="${a}" ${String(e.smooth_a || '') === a ? 'selected' : ''}>${b}</option>`).join('')}${e.smooth_a && !SMOOTH.some(x => +x[0] === e.smooth_a) ? `<option selected value="${e.smooth_a}">${e.smooth_a} Å</option>` : ''}</select>`}
          <label class="muted" style="min-width:0"><input type="checkbox" class="pol" ${e.outline === false ? '' : 'checked'}> outline</label></div>
        ${mem ? `<div class="row"><label>Copies</label><select class="pshow">${[['all', 'all'], ['bound', 'membrane-bound'], ['free', 'free']].map(([a, b]) => `<option value="${a}" ${(e.show || 'all') === a ? 'selected' : ''}>${b}</option>`).join('')}</select>
          <label class="muted" style="min-width:0" title="the membrane-bound copies in a colour of their own"><input type="checkbox" class="pbon" ${e.bound_color ? 'checked' : ''}> bound</label><input type="color" class="pbcol" value="${esc(e.bound_color || '#d9714a')}" ${e.bound_color ? '' : 'hidden'} aria-label="colour of the membrane-bound copies"></div>` : ''}
      </div>`;
    }).join('');
    const segRows = f.segments.map(g => {
      const e = G(g.key), op = e.opacity ?? (f.edits.opacity || {})[g.key] ?? g.opacity ?? 1, has = !!(g.units || {})[f.unit];
      const c = e.color || (o.palette && o.palette !== 'job' ? window.CelerisStudioPlace.MEMBRANE[o.palette] : null) || (f.edits.colors || {})[g.key] || g.color || '#eee4cc';
      return `<div class="ptype" data-s="${esc(g.key)}">
        <div class="row"><input type="checkbox" class="svis" ${e.visible ?? !hidden.has(g.key) ? 'checked' : ''} aria-label="show ${esc(g.label)}">
          <input type="color" class="scol" value="${esc(c)}" aria-label="colour of ${esc(g.label)}"><span class="nm">${esc(g.label)}</span><span class="muted">${has ? '' : 'not in ' + esc(f.unit)}</span></div>
        <div class="row"><label>Opacity</label><input type="range" class="sop" min="0" max="100" step="5" value="${pct(op)}" style="flex:1"><output>${pct(op)} %</output></div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" class="sbl" ${e.by_label ?? (o.palette && o.palette !== 'job' ? false : true) ? 'checked' : ''}> a colour per piece</label>
          <label class="muted" style="min-width:0"><input type="checkbox" class="sol" ${e.outline === false ? '' : 'checked'}> outline</label></div>
        <div class="row"><label>Surface</label><select class="ssm">${[['', 'as segmented'], ['10', 'smoothed'], ['30', 'smooth'], ['80', 'very smooth']].map(([a, b]) => `<option value="${a}" ${String(e.smooth || '') === a ? 'selected' : ''}>${b}</option>`).join('')}${e.smooth && ![10, 30, 80].includes(e.smooth) ? `<option selected value="${e.smooth}">${e.smooth} rounds</option>` : ''}</select></div></div>`;
    }).join('');
    const sl = o.slab || null, tm = Object.assign({mode: 'off', axis: 'z', pos: 0.5, thick_a: 40}, o.tomo || {});
    box.innerHTML = `<div class="card"><h2>#${k + 1} ${esc(nameOf(k))}</h2>
      <div class="row"><label for="ptomo">Tomogram</label>${sel('ptomo', f.units.map(u => [u.name, u.name]), f.unit)}</div>
      <div class="row stack"><label for="ppal">Colours</label>${sel('ppal', PLACE_PAL, o.palette || 'job')}</div>
      <div class="row stack"><label for="pcby">Colour by</label>${sel('pcby', PLACE_BY, o.color_by || 'type')}</div>
      <h3 class="sub">Molecules</h3>${typeRows || '<div class="note">No types.</div>'}
      ${mem ? `<div class="row"><label for="pbd" title="a copy whose centre lies within this distance of a membrane is membrane-bound">Bound within</label><input id="pbd" type="number" min="1" max="1000" step="5" value="${o.bound_a || ''}" placeholder="1.2 × radius" style="max-width:90px"><span class="muted">Å</span></div>` : ''}
      ${segRows ? `<h3 class="sub">Membranes</h3>${segRows}` : ''}
      <h3 class="sub">Slab</h3>
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="pslab" ${sl ? 'checked' : ''}> a slab through the scene</label></div>
      <div ${sl ? '' : 'hidden'}>
        <div class="row"><label for="psax">Across</label>${sel('psax', [['z', 'z (the tomogram\'s thickness)'], ['y', 'y'], ['x', 'x'], ['view', 'the view now']], sl && sl.normal ? 'view' : (sl && sl.axis) || 'z')}</div>
        <div class="row"><label for="pspos">Position</label><input type="range" id="pspos" min="-1" max="1" step="0.01" value="${sl ? sl.pos : 0}" style="flex:1"><output>${sl ? (+sl.pos).toFixed(2) : '0'}</output></div>
        <div class="row"><label for="psth">Thickness</label><input type="number" id="psth" min="1" max="100000" step="10" value="${sl ? Math.round(sl.thick_a) : 400}" style="max-width:90px"><span class="muted">Å</span></div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="pscap" ${!sl || sl.caps !== false ? 'checked' : ''}> close the membranes' cut faces</label></div>
      </div>
      <h3 class="sub">Tomogram</h3>
      <div class="row"><label for="ptm">Greys</label>${sel('ptm', [['off', 'off (molecules alone)'], ['slice', 'a slice'], ['slab', 'a slab']], tm.mode)}</div>
      <div class="row" ${tm.mode === 'off' ? 'hidden' : ''}><label for="ptmpos">Position</label><input type="range" id="ptmpos" min="0" max="1" step="0.01" value="${tm.pos}" style="flex:1"></div>
      <div class="row"><label for="pdet" title="the surfaces' level of detail over what the view needs (figures: 2)">Detail</label>${sel('pdet', [['1', 'as the view needs'], ['1.5', '1.5 ×'], ['2', '2 × (figures)'], ['3', '3 ×']], String(o.detail || 1))}
        <label class="muted" style="min-width:0"><input type="checkbox" id="pbox" ${o.box ? 'checked' : ''}> box edges</label></div>
      <div class="note">${Object.values(unit.counts || {}).reduce((a, b) => a + b, 0).toLocaleString()} copies of ${f.types.length} type${f.types.length === 1 ? '' : 's'} in ${esc(f.unit)}${mem ? '' : '; no membranes (the job has no segmentation)'}.</div></div>`;
    // (each runs its command: molecules #N ..., slab #N ... - the log shows it)
    const M = `molecules #${k + 1}`, run = line => command(line).catch(() => {});
    $('#ptomo').onchange = e => run(`${M} tomogram ${qw(e.target.value)}`);
    $('#ppal').onchange = e => run(`${M} palette ${e.target.value}`);
    $('#pcby').onchange = e => run(`${M} colorBy ${e.target.value}`);
    box.querySelectorAll('.ptype[data-t]').forEach(row => {
      const key = row.dataset.t, q = c => row.querySelector(c), T = opt => run(`${M} type ${qw(key)} ${opt}`);
      q('.pvis').onchange = e => T(`visible ${e.target.checked}`);
      q('.pcol').onchange = e => T(`color ${e.target.value}`);
      q('.pop').oninput = e => { q('.pop + output').textContent = e.target.value + ' %'; };
      q('.pop').onchange = e => T(`opacity ${+e.target.value / 100}`);
      q('.psm').onchange = e => T(`smooth ${e.target.value ? +e.target.value : 'off'}`);
      q('.pol').onchange = e => T(`outline ${e.target.checked}`);
      if (q('.pshow')) q('.pshow').onchange = e => T(`copies ${e.target.value}`);
      if (q('.pbon')) q('.pbon').onchange = e => T(`boundColor ${e.target.checked ? q('.pbcol').value : 'off'}`);
      if (q('.pbcol')) q('.pbcol').onchange = e => T(`boundColor ${e.target.value}`);
    });
    box.querySelectorAll('.ptype[data-s]').forEach(row => {
      const key = row.dataset.s, q = c => row.querySelector(c), G = opt => run(`${M} membrane ${qw(key)} ${opt}`);
      q('.svis').onchange = e => G(`visible ${e.target.checked}`);
      q('.scol').onchange = e => G(`color ${e.target.value}`);
      q('.sop').oninput = e => { q('.sop + output').textContent = e.target.value + ' %'; };
      q('.sop').onchange = e => G(`opacity ${+e.target.value / 100}`);
      q('.sbl').onchange = e => G(`byLabel ${e.target.checked}`);
      q('.sol').onchange = e => G(`outline ${e.target.checked}`);
      q('.ssm').onchange = e => G(`smooth ${e.target.value ? +e.target.value : 'off'}`);
    });
    if ($('#pbd')) $('#pbd').onchange = e => { const v = parseFloat(e.target.value); run(`${M} boundDistance ${v >= 1 && v <= 1000 ? v : 'default'}`); };
    const SL = `slab #${k + 1}`;
    $('#pslab').onchange = e => run(e.target.checked ? SL : `${SL} off`);
    $('#psax').onchange = e => run(`${SL} axis ${e.target.value}`);
    $('#pspos').oninput = e => { $('#pspos + output').textContent = (+e.target.value).toFixed(2); };
    $('#pspos').onchange = e => run(`${SL} position ${+e.target.value}`);
    $('#psth').onchange = e => { const v = parseFloat(e.target.value); if (v >= 1) run(`${SL} thickness ${v}`); };
    $('#pscap').onchange = e => run(`${SL} caps ${e.target.checked}`);
    $('#ptm').onchange = e => run(`${M} greys ${e.target.value}`);
    $('#ptmpos').onchange = e => run(`${M} greys ${tm.mode === 'off' ? 'slice' : tm.mode} position ${+e.target.value}`);
    $('#pdet').onchange = e => run(`${M} detail ${+e.target.value}`);
    $('#pbox').onchange = e => run(`${M} box ${e.target.checked}`);
  }
  // the view's direction in the tomogram's axes (toward the viewer): a slab across the view
  function viewAxis() {
    const v = S.viewer; if (!v) return null;
    const R = v.camera().rot; return [R[6], R[7], R[8]].map(x => +x.toFixed(6));
  }
  // ---------------------------------------------------------------- a map's panel
  // Every map setting of the dashboard's 3D view, per map (viewspec MAP_OWN): the threshold (slider and boxes in
  // map units and in sigma, live while dragged, over the map's histogram with its suggested levels), style and
  // transparency, colour or colouring (local resolution, the model, a second map) with its range and colours, the zone
  // about residues, dust, smoothing, load size, cut and section, the solvent mask, the box's outline and a display-only
  // sharpening / low-pass. The first visible map is drawn as set; the others are meshes over it (with a model).
  const MAP_BY = [['single', 'One colour'], ['localres', 'Local resolution'], ['model', 'The model (nearest atom; a zone)'], ['map', 'Another map\'s values'],
    ['radial', 'Distance from a centre (radial)'], ['cylindrical', 'Distance from an axis (cylindrical)'], ['height', 'Height along an axis'], ['electrostatic', 'The models\' electrostatic potential']];
  const MP = window.CelerisStudioMaps || null, FT = window.CelerisStudioFit || null;      // (studiomaps.js, studiofit.js)
  function mapPanel(box, o, sel) {
    const k = selObj, r = resolved(), f = r && r.frame, drawn = !!(f && f.kind === 'map' && f.object === k);
    const st = S.mapStats ? S.mapStats(k) : null, rms = st ? st.rms : 0;
    const L = o.level, mode = L === 'default' || L == null ? 'default' : typeof L === 'number' ? 'abs' : 'sigma';
    const lv = st ? (mode === 'abs' ? L : mode === 'sigma' ? L.sigma * rms : st.level) : null;
    const fmt = x => x == null || !isFinite(x) ? '' : Math.abs(x) >= 100 ? x.toFixed(1) : Math.abs(x) >= 1 ? x.toFixed(3) : x.toPrecision(3);
    const others = spec.objects.map((e, i) => [e, i]).filter(([e, i]) => e.type === 'map' && i !== k);
    const by = o.color_by || 'single', cut = o.cut || null;
    const role = !o.visible ? 'hidden' : drawn ? 'drawn as set' : (r && (r.frame.overlays || []).some(x => x.object === k) ? 'a mesh over the first map' : 'not drawn');
    const filtered = !!(o.sharpen || o.lowpass || o.blur);
    box.innerHTML = `<div class="card"><h2>#${k + 1} ${esc(nameOf(k))}</h2>
      <div class="note">Map · ${esc(role)}${st && st.filter ? ' · display filter on' : ''}</div>
      <h3 class="sub">Threshold</h3>
      <canvas id="mhist" class="mhist" height="70" aria-label="histogram of the map's values; drag to set the threshold" title="the map's values (log counts); drag to set the threshold. Marks: the recommended level and 1, 3, 5 σ (rmsd)"></canvas>
      <input type="range" id="mlr" min="0" max="1000" step="1" value="${st && lv != null ? Math.round(1000 * (lv - st.min) / Math.max(st.max - st.min, 1e-12)) : 500}" style="width:100%" aria-label="threshold" ${st ? '' : 'disabled'}>
      <div class="row"><label for="mabs" style="min-width:0">Level</label><input id="mabs" type="number" step="any" value="${fmt(lv)}" style="width:78px;flex:none" aria-label="level in map units">
        <input id="msig" type="number" step="0.1" value="${st && rms && lv != null ? (lv / rms).toFixed(2) : ''}" style="width:58px;flex:none" aria-label="level in sigma"><span class="muted">σ</span>
        <button class="quiet" id="mdef" title="the map's recommended level (its clean level, or its job's contour)" ${mode === 'default' ? 'disabled' : ''}>auto</button></div>
      <div class="note" id="mlvnote">${st ? `rmsd ${fmt(rms)}; range ${fmt(st.min)} .. ${fmt(st.max)}${mode === 'default' ? ' · recommended level' : ''}` : 'The map\'s values appear when it is drawn.'}</div>
      <h3 class="sub">Look</h3>
      <div class="row"><label for="osurf">Style</label>${sel('osurf', [['solid', 'solid surface'], ['transparent', 'transparent surface'], ['mesh', 'mesh']], o.surface || 'solid')}</div>
      <div class="row" ${o.surface === 'transparent' ? '' : 'hidden'}><label for="otr">Transparency</label><input type="range" id="otr" min="0" max="0.9" step="0.05" value="${o.transparency ?? 0.7}" style="flex:1"></div>
      <div class="row" ${o.surface === 'mesh' ? '' : 'hidden'} title="every layer of the mesh's lines, front and back, or only those on the surface you see (the scene's: Graphics, Mesh)"><label for="olayers">Mesh layers</label>${sel('olayers', [['all', 'all layers'], ['front', 'front layer only']], window.CelerisStudioScene.effective(spec).graphics.meshLayers || 'all')}</div>
      <div class="row stack"><label for="mby">Colour by</label>${sel('mby', MAP_BY, by)}</div>
      <div class="row" ${by === 'single' ? '' : 'hidden'}><label for="ocol">Colour</label><input type="color" id="ocol" value="${esc(hex6(o.color, '#3ccfe0'))}"></div>
      <div class="row" ${by === 'map' ? '' : 'hidden'}><label for="mcmap">Values of</label>${sel('mcmap', [['', others.length ? 'choose a map…' : 'add another map first'], ...others.map(([e, i]) => [String(i), `#${i + 1} ${nameOf(i)}`])],
        o.color_map ? String(others.findIndex(([e]) => JSON.stringify(e.source) === JSON.stringify(o.color_map)) >= 0 ? others.find(([e]) => JSON.stringify(e.source) === JSON.stringify(o.color_map))[1] : '') : '')}</div>
      <div class="row" ${by === 'model' ? '' : 'hidden'}><label for="mmr">Reach</label><input id="mmr" type="number" min="1" max="20" step="0.5" value="${o.model_radius || 5}" style="max-width:66px"><span class="muted">Å from an atom</span></div>
      ${MP ? MP.colourRows(o) : ''}
      <div ${by === 'localres' || by === 'map' || (MP && MP.owns(by)) ? '' : 'hidden'}>
        <div class="row"><label title="the colours' ends" style="min-width:0">Range${by === 'localres' || ['radial', 'cylindrical', 'height'].includes(by) ? ' (Å)' : by === 'electrostatic' ? ' (kT/e)' : ''}</label><input id="mlo" type="number" step="any" value="${o.color_range ? o.color_range[0] : ''}" placeholder="auto" style="width:62px;flex:none" aria-label="low end"><span class="muted">to</span>
          <input id="mhi" type="number" step="any" value="${o.color_range ? o.color_range[1] : ''}" placeholder="auto" style="width:62px;flex:none" aria-label="high end"><button class="quiet" id="mrng" ${o.color_range ? '' : 'disabled'}>auto</button></div>
        ${MP ? '' : `<div class="row"><label for="mcm">Colours</label>${sel('mcm', [['rdylbu', 'red-yellow-blue'], ['turbo', 'turbo']], o.colormap || 'rdylbu')}</div>`}
        <div class="note">${drawn ? 'Drawn on the surface of the shown map.' : 'Colours are drawn on the first visible map.'}${by === 'electrostatic' ? ' The models\' Coulombic potential 1.4 Å outside the surface at the drawn level (formal charges, dielectric 4r); made again when the level changes.' : ''}</div></div>
      <h3 class="sub">Where</h3>
      <div class="row"><label for="oz" title="Show the map only within a distance of some residues">Only near</label><input id="oz" placeholder="A:30-40" value="${esc(o.zone ? o.zone.select : '')}"><input id="ozr" type="number" min="0.5" max="30" step="0.5" value="${o.zone ? o.zone.radius : 3}" style="max-width:56px" aria-label="distance (Å)" title="distance (Å)"></div>
      <div class="row"><button id="ozset">Apply</button><button id="ozclr" ${o.zone ? '' : 'disabled'}>Whole map</button></div>
      <div class="row"><label for="mcut">Cut</label>${sel('mcut', [['surface', 'whole map'], ['cut', 'cut open'], ['section', 'section']], cut ? cut.mode : 'surface')}</div>
      <div class="row" ${cut ? '' : 'hidden'}><input type="range" id="mdepth" min="-1" max="1" step="0.01" value="${cut ? cut.depth : 0}" style="flex:1" aria-label="depth of the cut (back to front)" title="depth of the plane: left = back, right = front"></div>
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="mdust" ${o.dust ?? spec.dust ?? true ? 'checked' : ''}> Hide dust</label>
        <label class="muted" style="min-width:0"><input type="checkbox" id="mbox" ${o.box ? 'checked' : ''}> Box outline</label>
        <label class="muted" style="min-width:0" title="the refinement's solvent mask as a see-through shell (when its job has one)"><input type="checkbox" id="mmask" ${o.mask ? 'checked' : ''} ${f && drawn && !f.mask ? 'disabled' : ''}> Mask</label></div>
      <div class="row"><label for="msm">Smooth</label>${sel('msm', [['auto', 'automatic'], ['true', 'on (one voxel)'], ['false', 'off']], String(o.smooth ?? spec.smooth ?? 'auto'))}</div>
      <div class="row"><label for="msz" title="voxels across the particle's cube: finer is slower">Detail</label>${sel('msz', [['96', 'quick (96)'], ['160', 'fast (160)'], ['256', 'standard (256)'], ['384', 'full (384)']], String(o.size || spec.size || 256))}</div>
      <h3 class="sub">Display filter <span class="badge" title="These change only what is drawn: the map file stays as it is, and exports record the filter">display only</span></h3>
      ${MP ? MP.filterRows(o) : `<div class="row"><label for="mshp" title="B-factor applied to the shown map (Å²): negative sharpens, positive blurs">Sharpen B</label><input id="mshp" type="number" step="10" min="-1000" max="1000" value="${o.sharpen || ''}" placeholder="none" style="max-width:76px"><span class="muted">Å²</span></div>
      <div class="row"><label for="mlp" title="low-pass filter of the shown map at this resolution">Low-pass</label><input id="mlp" type="number" step="0.5" min="1" max="100" value="${o.lowpass || ''}" placeholder="none" style="max-width:76px"><span class="muted">Å</span></div>`}
      <div class="note" ${filtered ? '' : 'hidden'}>Shown ${[o.sharpen ? `with B ${o.sharpen} Å²` : '', o.blur ? `blurred by a ${o.blur} Å Gaussian` : '', o.lowpass ? `low-passed at ${o.lowpass} Å` : ''].filter(Boolean).join(' and ')}, for the view only; exported images and their records say so.</div>
      ${MP && drawn ? MP.toolRows(o, k, spec.objects.map((e, i) => (e.type === 'map' ? i : -1)).filter(i => i >= 0), nameOf, MP.segInfo(S.viewer)) : ''}
      ${finishRows(o)}</div>`;
    // the threshold: live while dragged (S.liveLevel: the viewer's level or the mesh again), one undo step when let go
    const setLevelUi = v => {
      if (!st) return;
      $('#mabs').value = fmt(v); $('#msig').value = rms ? (v / rms).toFixed(2) : '';
      $('#mlr').value = Math.round(1000 * (v - st.min) / Math.max(st.max - st.min, 1e-12));
      drawHist(v);
    };
    const asLevel = v => mode === 'sigma' && rms ? {sigma: +(v / rms).toFixed(3)} : +v.toPrecision(5);
    let dragFrom = null;
    const live = v => { if (dragFrom === null) dragFrom = clone(spec.objects[k].level); S.liveLevel(k, asLevel(v)); setLevelUi(v); };
    // (each runs its command: volume #N level ..., style, colorBy ... - the log shows it; the threshold's drag: one at its end)
    const V_ = `volume #${k + 1}`, run = (line, o) => command(line, o).catch(() => {});
    // (quiet: the look only - unless the map's colouring is made on its surface: the potential there, a distance's range
    // from the surface - then the full update, as a level typed in)
    const onSurface = () => ['electrostatic', 'radial', 'cylindrical', 'height'].includes(spec.objects[k] && spec.objects[k].color_by);
    const commit = v => { const lvl = asLevel(v), same = JSON.stringify(lvl) === JSON.stringify(dragFrom); dragFrom = null; if (same) return; run(typeof lvl === 'number' ? `${V_} level ${lvl}` : `${V_} sdLevel ${lvl.sigma}`, {quiet: !onSurface()}); };
    const fromSlider = () => st.min + (+$('#mlr').value / 1000) * (st.max - st.min);
    $('#mlr').oninput = () => live(fromSlider());
    $('#mlr').onchange = () => commit(fromSlider());
    $('#mabs').onchange = e => { const v = parseFloat(e.target.value); if (isFinite(v)) run(`${V_} level ${v}`); };
    $('#msig').onchange = e => { const v = parseFloat(e.target.value); if (isFinite(v) && v >= 0) run(`${V_} sdLevel ${v}`); };
    $('#mdef').onclick = () => run(`${V_} level default`);
    function drawHist(level) {
      const cv = $('#mhist'); if (!cv) return;
      const W = cv.clientWidth || 260, H = 70, dpr = window.devicePixelRatio || 1; cv.width = W * dpr; cv.height = H * dpr;
      const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();
      if (!st) { g.fillStyle = css('--ink3'); g.font = '12px sans-serif'; g.fillText('drawn maps show their values here', 8, 38); return; }
      const h = st.hist, lg = Array.from(h, x => Math.log1p(x)), top = Math.max(...lg.slice(1), 1), bot = Math.min(...lg.slice(1).filter(x => x > 0), top) * 0.8;
      g.fillStyle = css('--ink3') || '#888'; g.globalAlpha = 0.55;
      for (let b = 1; b < 256; b++) { if (!h[b]) continue; const x = b / 255 * W, y = H - 4 - (H - 14) * (lg[b] - bot) / Math.max(top - bot, 1e-9); g.fillRect(x, y, Math.max(1, W / 255), H - 4 - y); }
      g.globalAlpha = 1;
      const X = v => (v - st.min) / Math.max(st.max - st.min, 1e-12) * W;
      g.strokeStyle = css('--ink3'); g.setLineDash([2, 3]); g.lineWidth = 1;
      for (const s of [1, 3, 5]) if (rms) { const x = X(s * rms); if (x > 0 && x < W) { g.beginPath(); g.moveTo(x, 10); g.lineTo(x, H); g.stroke(); g.fillStyle = css('--ink3'); g.font = '10px sans-serif'; g.fillText(s + 'σ', x + 2, 9); } }
      g.setLineDash([]);
      const rec = st.contour != null ? st.contour : (st.levels && st.levels.clean);
      if (rec != null) { const x = X(rec); g.strokeStyle = css('--ink2'); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
      if (level != null) { const x = X(level); g.strokeStyle = css('--data'); g.lineWidth = 2; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
    }
    drawHist(lv);
    const hv = $('#mhist');
    const atX = e => { const b = hv.getBoundingClientRect(); return st.min + Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * (st.max - st.min); };
    hv.onpointerdown = e => { if (!st) return; hv.setPointerCapture(e.pointerId); live(atX(e)); };
    hv.onpointermove = e => { if (st && dragFrom !== null && hv.hasPointerCapture(e.pointerId)) live(atX(e)); };
    hv.onpointerup = e => { if (st && dragFrom !== null) commit(atX(e)); };
    // the look
    // (the user's pick: ends a lost context's fallback to the mesh - volume.js surfacePicked)
    $('#osurf').onchange = e => { if (window.CelerisVolume && CelerisVolume.surfacePicked) CelerisVolume.surfacePicked(); run(`${V_} style ${e.target.value}`); };
    $('#otr').onchange = e => run(`${V_} transparency ${+e.target.value}`);
    $('#olayers').onchange = e => panelRun(`graphics meshLayers ${e.target.value}`, {quiet: true});
    $('#mby').onchange = e => {
      const v = e.target.value;
      if (v === 'map' && !o.color_map) { if (others.length === 1) run(`${V_} colorBy map colorMap #${others[0][1] + 1}`); else { renderSettingsWith(k, {by: 'map'}); } return; }
      if (MP && MP.owns(v)) { run(`${V_} color ${v}`); return; }
      run(`${V_} colorBy ${v}`);
    };
    $('#ocol').onchange = e => run(`${V_} color ${e.target.value}`);
    $('#mcmap').onchange = e => { const i = e.target.value; if (i !== '') run(`${V_} colorBy map colorMap #${+i + 1}`); };
    $('#mmr').onchange = e => { const v = parseFloat(e.target.value); if (v >= 1 && v <= 20) run(`${V_} modelRadius ${v}`); };
    const setRange = () => { const a = parseFloat($('#mlo').value), b = parseFloat($('#mhi').value); if (isFinite(a) && isFinite(b) && a !== b) run(`${V_} range ${a},${b}`); };
    $('#mlo').onchange = setRange; $('#mhi').onchange = setRange;
    $('#mrng').onclick = () => run(`${V_} range auto`);
    if ($('#mcm')) $('#mcm').onchange = e => run(`${V_} colormap ${e.target.value}`);
    // where (the zone: a specification that stores the text as typed, else the text itself - quoted)
    const zoneOf = z => { try { return CMD.toSelect(CMD.parseSpec(z)) || z; } catch (er) { return z; } };
    $('#ozset').onclick = () => {
      const q = $('#oz').value.trim(), r = +$('#ozr').value || 3; if (!q) return;
      const w = [specFor(q), q].find(c => c && zoneOf(c) === q);
      if (w) run(`${V_} zone ${qw(w)} radius ${r}`); else noCommand('the zone', sp => { sp.objects[k].zone = {select: q, radius: r}; }, 'zone');
    };
    $('#ozclr').onclick = () => run(`${V_} zone off`);
    $('#mcut').onchange = e => run(`${V_} cut ${e.target.value}`);
    $('#mdepth').oninput = e => { if (!S.liveCut || !S.liveCut(k, +e.target.value)) return; };
    $('#mdepth').onchange = e => { if (spec.objects[k].cut) run(`${V_} depth ${+e.target.value}`); };
    $('#mdust').onchange = e => run(`${V_} dust ${e.target.checked}`);
    $('#mbox').onchange = e => run(`${V_} box ${e.target.checked}`);
    $('#mmask').onchange = e => run(`${V_} mask ${e.target.checked}`);
    $('#msm').onchange = e => run(`${V_} smooth ${e.target.value}`);
    $('#msz').onchange = e => run(`${V_} size ${+e.target.value}`);
    if (MP) { MP.wireColour(k, o, run, $); MP.wireFilter(k, o, run, $, mapScene); MP.wireTools(k, o, run, $); return; }
    $('#mshp').onchange = e => { const v = parseFloat(e.target.value); run(`${V_} sharpen ${isFinite(v) && v && Math.abs(v) <= 1000 ? v : 0}`); };
    $('#mlp').onchange = e => { const v = parseFloat(e.target.value); run(`${V_} lowpass ${isFinite(v) && v >= 1 && v <= 100 ? v : 0}`); };
  }
  // what studiomaps.js's live filter reads of the scene (the drawn map's viewer, the resolved frame, the project's urls)
  const mapScene = {get viewer() { return S.viewer; }, get resolved() { return S.resolved; }, url: u => withProject(u), status: (t, e) => status(t, e), onLive: null};
  // the panel shown with a choice not yet in the spec (colour by another map: the map to take is chosen next)
  function renderSettingsWith(k, o) { renderSettings(); if (o.by === 'map') { const r = $('#mcmap'); if (r) { r.closest('.row').hidden = false; r.focus(); } } }
  // a model's chains: id, entity, kind and residues; each a colour, shown or hidden and a style of its own - a layer named
  // 'chain #k/X' (select '#k/X'), so the chain's settings go over the model's and under later layers
  const CHAIN_STYLES = [['keep', 'as the model'], ['cartoon', 'cartoon'], ['sticks', 'sticks'], ['ball', 'ball and stick'], ['spheres', 'spheres'], ['surface', 'surface']];
  function chainsOf(k) {
    const T = S.trace; if (!T) return [];
    const R = T.residues, out = new Map(), kinds = window.CelerisModelGeom.kinds(T), KN = ['protein', 'nucleic', 'water', 'ion', 'sugar', 'ligand'];
    for (let r = 0; r < R.key.length; r++) {
      if (R.obj[r] !== k) continue;
      const c = R.chain0[r]; if (!out.has(c)) out.set(c, {id: c, r0: r, n: 0, entity: R.entity ? R.entity[r] : null, kinds: new Map()});
      const x = out.get(c); x.n++; const kk = KN[kinds[r]] || 'other'; x.kinds.set(kk, (x.kinds.get(kk) || 0) + 1);
    }
    // its kind: its polymer when it has one (a chain's waters and ligands are counted apart), else the most common
    return [...out.values()].map(x => {
      const poly = ['protein', 'nucleic'].find(kk => x.kinds.has(kk)), kind = poly || [...x.kinds.entries()].sort((a, b) => b[1] - a[1])[0][0];
      return Object.assign(x, {kind, nKind: x.kinds.get(kind), nOther: x.n - x.kinds.get(kind)});
    });
  }
  const chainLayer = (k, c) => `chain #${k + 1}/${c}`;
  function chainRows(k) {
    const C = chainsOf(k); if (!C.length) return '';
    const L = spec.reps || [], lay = c => L.find(e => e.name === chainLayer(k, c));
    return `<h3 class="sub">Chains</h3><table class="stchains"><tbody>${C.map(x => { const e = lay(x.id), col = (e && e.color) || S.residueColour(x.r0) || '#888888';
      return `<tr data-ch="${esc(x.id)}"><td><input type="checkbox" data-chv ${e && e.style === 'hidden' ? '' : 'checked'} aria-label="chain ${esc(x.id)} shown" title="shown"></td>
        <td><b>${esc(x.id)}</b></td><td class="muted" title="${esc(x.kind)}${x.nOther ? ` and ${x.nOther} other residues (waters, ligands)` : ''}${x.entity ? ', entity ' + x.entity : ''}">${x.nKind} ${esc(x.kind === 'protein' ? 'aa' : x.kind === 'nucleic' ? 'nt' : x.kind)}${x.nOther ? ' +' + x.nOther : ''}${x.entity ? ' · e' + x.entity : ''}</td>
        <td><input type="color" data-chc value="${esc(hex6(col, '#888888'))}" aria-label="chain ${esc(x.id)} colour"></td>
        <td><select data-chs aria-label="chain ${esc(x.id)} style">${CHAIN_STYLES.map(([v, t]) => `<option value="${v}" ${(e && e.style === v) || (!e && v === 'keep') ? 'selected' : ''}>${t}</option>`).join('')}</select></td></tr>
        ${surfRow(k, x, e, col)}`; }).join('')}</tbody></table>`;
  }
  // a chain's surface apart: shown, its colour (the surface alone; ↺ the chain's again) and
  // its transparency - the chain's layer keys surface / surface_color / transparency (layer chain #k/X surface ...)
  function surfRow(k, x, e, col) {
    const o = spec.objects[k] || {}, on = e && e.surface != null ? e.surface : o.style === 'surface' || !!(e && e.style === 'surface');
    const t = (e && e.transparency) || 0, sc = e && e.surface_color;
    return `<tr class="chsurf" data-chsurf="${esc(x.id)}"><td></td><td colspan="4"><div class="chsrow">
        <label class="muted" title="chain ${esc(x.id)}'s molecular surface"><input type="checkbox" data-chsv ${on ? 'checked' : ''} aria-label="chain ${esc(x.id)} surface shown"> surface</label>
        <input type="color" data-chsc value="${esc(hex6(sc || col, '#888888'))}" aria-label="chain ${esc(x.id)} surface colour" title="${sc ? 'the surface\'s own colour' : 'the surface takes the chain\'s colour; pick one for the surface alone'}">
        <button type="button" class="quiet" data-chsx ${sc ? '' : 'hidden'} title="the surface in the chain's colour again" aria-label="chain ${esc(x.id)} surface colour as the chain">↺</button>
        <input type="range" data-chst min="0" max="0.9" step="0.05" value="${t}" aria-label="chain ${esc(x.id)} surface transparency" title="transparency of chain ${esc(x.id)}'s surface">
        <span class="muted" data-chstv>${Math.round(t * 100)} %</span></div></td></tr>`;
  }
  function chainWire(k) {
    document.querySelectorAll('.stchains tr[data-ch]').forEach(tr => {
      const c = tr.dataset.ch, name = chainLayer(k, c);
      // (the chain's own layer, first: later layers go over it - layer chain #k/X color | style | shown, studiocmd layerCmd)
      const put = opt => (/^[A-Za-z0-9]{1,4}$/.test(c) ? command(`layer ${name} ${opt}`) : Promise.reject(new Error(`chain ${c}: no command names it`))).catch(() => {});
      tr.querySelector('[data-chc]').onchange = ev => put(`color ${ev.target.value}`);
      tr.querySelector('[data-chs]').onchange = ev => put(`style ${ev.target.value}`);
      tr.querySelector('[data-chv]').onchange = ev => put(`shown ${ev.target.checked}`);
      const sr = document.querySelector(`.stchains tr[data-chsurf="${CSS.escape(c)}"]`);
      if (!sr) return;
      sr.querySelector('[data-chsv]').onchange = ev => put(`surface ${ev.target.checked}`);
      sr.querySelector('[data-chsc]').onchange = ev => put(`surfaceColor ${ev.target.value}`);
      sr.querySelector('[data-chsx]').onclick = () => put('surfaceColor none');
      const rg = sr.querySelector('[data-chst]'); let was = +rg.value;
      rg.oninput = () => { sr.querySelector('[data-chstv]').textContent = Math.round(+rg.value * 100) + ' %'; };
      rg.onchange = () => { const v = +rg.value; if (v !== was) { was = v; put(`transparency ${v}`); } };     // (a drag ending where it began: nothing)
    });
  }
  // an object's own finish when path traced (roughness / reflectivity over the scene's: the Graphics panel's)
  const OFIN = {matte: [1, 0], satin: [0.5, 0.04], glossy: [0.25, 0.08], metal: [0.3, 0.6]};
  function finishRows(o) {
    const own = o.roughness != null || o.reflectivity != null;
    const name = own ? (Object.keys(OFIN).find(k => OFIN[k][0] === o.roughness && OFIN[k][1] === o.reflectivity) || 'custom') : '';
    return `<div class="row" title="Its surface when path traced (the scene's: the Graphics panel's finish)"><label for="ofin">Finish</label><select id="ofin">
        <option value="" ${own ? '' : 'selected'}>the scene's</option>${Object.keys(OFIN).map(k => `<option value="${k}" ${name === k ? 'selected' : ''}>${k}</option>`).join('')}<option value="custom" ${name === 'custom' ? 'selected' : ''} disabled>custom</option></select></div>
      <div class="row" ${own ? '' : 'hidden'}><label for="orough">Roughness</label><input type="range" id="orough" min="0.04" max="1" step="0.01" value="${o.roughness ?? 0.8}" style="flex:1" aria-label="roughness"></div>`;
  }
  function finishWire() {
    $('#ofin').onchange = e => { const v = e.target.value; if (!v || OFIN[v]) command(`set #${selObj + 1} finish ${v || 'scene'}`).catch(() => {}); };
    $('#orough').onchange = e => command(`set #${selObj + 1} roughness ${+e.target.value}`).catch(() => {});
  }

  // ---------------------------------------------------------------- tabs
  const tabs = [...document.querySelectorAll('.tabs button')];
  function showTab(b) {
    tabs.forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', String(x === b)); x.tabIndex = x === b ? 0 : -1; });
    document.querySelectorAll('.pane').forEach(p => { p.hidden = p.dataset.p !== b.dataset.t; });
    if (b.dataset.t === 'col') renderColours();
    // (the Interfaces tab opened on a model whose interfaces were not found yet: found at once - the tab's first step,
    // a click less; the server keeps them per file, so the tab opened again asks nothing)
    if (b.dataset.t === 'ifc' && !ifList && !$('#iffind').disabled && !$('#ifjoin').value.trim()) $('#iffind').click();
    setTimeout(() => syncHandles());              // (the lights' handles show with the Graphics tab)
  }
  tabs.forEach((b, k) => {
    b.onclick = () => showTab(b);
    b.onkeydown = e => {
      const j = {ArrowRight: k + 1, ArrowLeft: k - 1, Home: 0, End: tabs.length - 1}[e.key];
      if (j == null) return;
      e.preventDefault(); const t = tabs[(j + tabs.length) % tabs.length]; showTab(t); t.focus();
    };
  });
  showTab(tabs.find(b => b.classList.contains('on')) || tabs[0]);
  const tabOf = t => tabs.find(b => b.dataset.t === t);
  document.addEventListener('keydown', e => {
    const tr = e.target && e.target.closest && e.target.closest('tr.click');
    if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); tr.click(); }
  });

  // ---------------------------------------------------------------- the graphics panel
  // A preset (a complete look, studioscene.js STUDIO_MODES) and every setting of the renderers over it, grouped, with
  // lighting presets and the key light's dome (lightpad.js). A setting the scene sets itself is marked (●: click to give
  // it back to the preset); "Reset to preset" drops them all. Settings of the screen and the lights apply at once
  // (S.regraph: the path tracer keeps its samples when only its screen pass reads them), the others redraw the scene.
  // Everything is in the spec (graphics, lighting, outlines, material, look, fog, chain_colors, colors): saved scenes and
  // celeris render draw the same picture. Each change can be undone.
  const opt = (v, t) => [v, t];
  const RG = [
    ['Lighting', [
      {k: 'lightpreset', w: 'special', t: 'presets', l: 'presets', tip: 'a lighting set-up: one click, then adjust (both renderers)'},
      {k: 'lightpad', w: 'special', t: 'pad', l: 'key light', tip: 'drag the dot: the centre is straight above the scene, the bottom edge toward you'},
      {k: 'lighting', w: 'top', t: 'select', l: 'lighting', o: [opt('simple', 'simple: one light'), opt('soft', 'soft: occlusion'), opt('full', 'full: occlusion, shadows')], tip: 'the interactive renderer\'s light: one light, soft (ambient occlusion, a mild key light) or full (occlusion and the key light\'s shadows)'},
      {k: 'azimuth', l: 'key direction', min: -180, max: 180, step: 1, u: '°', tip: 'where the key light comes from, around the view (degrees; 0 = from the viewer)'},
      {k: 'elevation', l: 'key height', min: 5, max: 85, step: 1, u: '°', tip: 'how high the key light stands above the view\'s horizon (degrees)'},
      {k: 'key', l: 'key light', min: 0, max: 2, step: 0.05, tip: 'the key light\'s strength (0: ambient light alone)'},
      {k: 'ambient', l: 'ambient light', min: 0.25, max: 2, step: 0.05, tip: 'light from all around (the path tracer: the environment dome\'s share)'},
      {k: 'specular', l: 'highlights', min: 0, max: 2, step: 0.05, tip: 'the interactive renderer\'s highlights (the path tracer: Reflectivity)'},
      {k: 'rtLights', rt: 1, t: 'select', l: 'light rig', o: [opt('studio', 'Key, fill and rim (default)'), opt('soft', 'Overcast: few shadows'), opt('sun', 'Sun: one hard light'), opt('key_dome', 'One key light and a sky dome')], tip: 'the path tracer\'s lights: a key, a fill and a rim light under a neutral dome; an overcast sky (few shadows); one strong light (crisp shadows); or one key light with a sky dome (the tracer\'s first estimator)'},
      {k: 'rtFill', rt: 1, l: 'fill light', min: 0, max: 4, step: 0.05, tip: 'the rig\'s fill light (opposite the key, low) relative to the key'},
      {k: 'rtRim', rt: 1, l: 'rim light', min: 0, max: 4, step: 0.05, tip: 'the rig\'s rim light (behind the scene) relative to the key'},
      {k: 'rtLightSize', rt: 1, l: 'light size', min: 0, max: 0.5, step: 0.01, tip: 'the key light\'s angular radius: larger, softer shadow edges'},
      {k: 'rtEnvironment', rt: 1, l: 'environment', min: 0, max: 2, step: 0.05, tip: 'the dome\'s brightness: light reaching into crevices and shadows'}]],
    ['Material', [
      {k: 'material', w: 'top', t: 'select', l: 'model shading', o: [opt('flat', 'Flat: no shading'), opt('matte', 'Matte'), opt('soft', 'Soft: matte with occlusion'), opt('standard', 'Plastic: highlights, no occlusion'), opt('full', 'Shiny with occlusion')], tip: 'how the interactive renderer shades models: flat colour, matte, matte with occlusion, plastic with highlights, or shiny with occlusion'},
      {k: 'look', w: 'top', t: 'select', l: 'model look', o: [opt('bright', 'Bright (default)'), opt('dim_rim', 'Dim, strong rim light'), opt('coot', 'Coot'), opt('cootchain', 'Coot, by chain')], tip: 'the model\'s light balance in the interactive renderer (Coot: Coot\'s colours, Emsley et al. 2010)'},
      {k: 'finish', w: 'finish', rt: 1, t: 'select', l: 'finish', o: [opt('custom', 'custom'), opt('soft_satin', 'Soft satin'), opt('matte', 'Matte'), opt('satin', 'Satin'), opt('glossy', 'Glossy')], tip: 'the path tracer\'s surface: soft satin, matte (no highlights), satin, glossy (sharp highlights); sets roughness and reflectivity'},
      {k: 'rtRoughness', rt: 1, l: 'roughness', min: 0.04, max: 1, step: 0.01, tip: 'micro-roughness: 1 is chalk, 0.2 polished plastic (path tracer; an object can have its own: its settings on the left)'},
      {k: 'rtReflectivity', rt: 1, l: 'reflectivity', min: 0, max: 1, step: 0.01, tip: 'how much light the surface mirrors (0: none; plastics about 0.04 - 0.1)'}]],
    ['Ambient occlusion & shadows', [
      {k: 'aoon', w: 'aoon', t: 'check', l: 'occlusion on', tip: 'darken crevices and contacts (interactive renderer; switches lighting to soft when it is simple)'},
      {k: 'ao', l: 'occlusion', min: 0, max: 2, step: 0.05, tip: 'how dark crevices and buried parts get (interactive renderer, lighting soft / full; 0: off)'},
      {k: 'radius', l: 'occlusion reach', min: 0.25, max: 3, step: 0.05, tip: 'how far the occlusion looks (interactive renderer): small, fine creases; large, whole grooves'},
      {k: 'shadow', l: 'shadows', min: 0, max: 1, step: 0.05, tip: 'the key light\'s shadows (interactive renderer, lighting full)'},
      {k: 'softness', l: 'shadow softness', min: 0.25, max: 3, step: 0.05, tip: 'the shadows\' soft edge (interactive renderer)'},
      {k: 'rtAoRadius', rt: 1, t: 'number', l: 'occlusion reach Å', min: 0, max: 500, step: 1, tip: 'the path tracer\'s occlusion: light from the dome is blocked only by what lies within this distance (Å; 0 = any distance: deep pockets go dark)'},
      {k: 'rtAoStrength', rt: 1, l: 'occlusion', min: 0, max: 1, step: 0.05, tip: 'the path tracer\'s occlusion strength (1: physical)'}]],
    ['Outlines', [
      {k: 'outlines', w: 'top', t: 'check', l: 'outlines', tip: 'silhouette lines where the depth steps (both renderers)'},
      {k: 'outlineWidth', l: 'width', min: 0.5, max: 4, step: 0.1, u: ' px', tip: 'line width (pixels at the view\'s size; exports keep the look)'},
      {k: 'outlineSensitivity', l: 'sensitivity', min: 0.002, max: 0.05, step: 0.001, tip: 'the smallest depth step drawn: lower, more inner lines'},
      {k: 'outlineColor', t: 'color', l: 'colour', tip: 'the lines\' colour'},
      {k: 'outlineTint', l: 'own colour', min: 0, max: 1, step: 0.05, tip: 'toward each surface\'s own darker colour instead of the line colour (1: the surface\'s own)'}]],
    ['Camera', [
      {k: 'projection', t: 'select', l: 'projection', o: [opt('perspective', 'perspective'), opt('orthographic', 'orthographic')], tip: 'perspective, or orthographic (no foreshortening: sizes comparable across the picture)'},
      {k: 'fov', l: 'field of view', min: 5, max: 100, step: 1, u: '°', tip: 'the lens: narrow (20 - 35°) flattens perspective as figures do; the centre keeps its size'},
      {k: 'dof', l: 'depth of field', min: 0, max: 1, step: 0.02, tip: 'the lens\'s aperture: parts away from the focus blur (0: all sharp)'},
      {k: 'focusA', l: 'focus offset Å', min: -100, max: 100, step: 0.5, tip: 'where the picture is sharp: Å from the focus point (the centre of rotation, or a point picked with Ctrl / Cmd + click); negative toward you'},
      {k: 'pickfocus', w: 'special', t: 'pickfocus', l: 'focus', tip: 'click a point in the view: the lens focuses there (the focus offset above: graphics focusA)'},
      {k: 'focusRangeA', l: 'sharp depth Å', min: 0, max: 100, step: 0.5, tip: 'how deep the sharp zone is, in Å (0: an older scene\'s own focus range, relative to the box)'},
      {k: 'blur', l: 'blur', min: 0, max: 12, step: 0.5, tip: 'the interactive renderer\'s blur outside the focus (pixels)'}]],
    ['Atmosphere', [
      {k: 'fog', w: 'top', l: 'depth cue', min: 0, max: 1, step: 0.05, tip: 'models: far parts fade into the background (0: none; 1: the far side gone)'},
      {k: 'fog', l: 'fog', min: 0, max: 1, step: 0.05, tip: 'haze over the whole picture with depth (screen pass)'},
      {k: 'fogStart', l: 'fog start', min: -1, max: 1, step: 0.05, tip: 'where the haze begins: -1 front .. 1 back'}]],
    ['Colour', [
      {k: 'bg', w: 'colors', t: 'color', l: 'background', tip: 'the background colour (the export can make it white or transparent)'},
      {k: 'base', w: 'colors', t: 'color', l: 'map colour', tip: 'the colour of maps without their own (an object\'s colour comes first)'},
      {k: 'chain_colors', w: 'top', t: 'select', l: 'chain colours', o: (SCol ? SCol.LIBRARY : [['studio', 'Studio bright']]).map(([n, l, note]) => opt(n, note ? `${l} (${note})` : l)), tip: 'the colours of chains, entities and models (objects coloured by chain, entity or one colour without their own); the same list as the Colours tab'},
      {k: 'exposure', l: 'exposure', min: -2, max: 2, step: 0.05, u: ' EV', tip: 'brightness in stops (both renderers)'},
      {k: 'contrast', l: 'contrast', min: 0.5, max: 2, step: 0.01, tip: 'contrast about the middle grey'},
      {k: 'saturation', l: 'saturation', min: 0, max: 2, step: 0.01, tip: 'colour strength (0: greys)'},
      {k: 'rtTone', rt: 1, t: 'select', l: 'tone', o: [opt('filmic', 'Filmic'), opt('agx', 'Soft highlights (AgX)'), opt('neutral', 'Neutral: clips at white'), opt('exponential', 'Exponential: flattened highlights')], tip: 'how traced light becomes screen colour: filmic keeps a lit colour as itself, AgX rolls highlights off softly toward white, neutral clips at white, exponential flattens highlights'}]],
    ['Effects', [
      {k: 'rtEnv', rt: 1, t: 'select', l: 'environment', o: [opt('dome', 'Neutral dome'), opt('studio', 'Bright top'), opt('sunset', 'Sunset: warm low, blue high'), opt('cool', 'Cool'), opt('overcast', 'Overcast: even'), opt('dark', 'Dark')], tip: 'the light from all around (path tracing): a gradient from below to above'},
      {k: 'rtEnvStrength', rt: 1, l: 'environment strength', min: 0, max: 4, step: 0.05, tip: 'how bright the surroundings are'},
      {k: 'rtFloor', rt: 1, t: 'select', l: 'floor', o: [opt('off', 'none'), opt('catcher', 'shadow catcher'), opt('floor', 'floor')], tip: 'a floor under the scene (path tracing): a shadow catcher keeps the background and adds the scene\'s shadow; a floor is a pale surface'},
      {k: 'rtFloorY', rt: 1, l: 'floor height', min: -3, max: 0, step: 0.05, tip: 'how far below the centre (in the scene\'s radius)'},
      {k: 'bloom', l: 'bloom', min: 0, max: 1, step: 0.02, tip: 'a soft glow about the brightest parts (both renderers)'},
      {k: 'bgGradient', t: 'colornone', l: 'background gradient', tip: 'the background fades from this colour at the bottom to the background colour at the top'}]],
    // volumetric media (path tracing only): shown while the path tracer is on, each medium's
    // settings while it is on (dep: the v3tools rule - a control is shown only when it acts)
    ['Volumetric', [
      {k: 'rtCloud', rt: 1, t: 'select', l: 'density cloud', o: [opt('off', 'off'), opt('surface', 'about the surface'), opt('alone', 'cloud alone')], dep: g => g.raytrace === 'progressive', tip: 'the map\'s density as a glowing cloud: about the contour surface (the weaker density around it), or the cloud alone without the surface'},
      {k: 'rtCloudDensity', rt: 1, l: 'cloud density', min: 0, max: 10, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'how opaque the cloud is: the optical depth of 10 Å of density at the top of its range'},
      {k: 'rtCloudLo', rt: 1, l: 'cloud from', min: 0, max: 2, step: 0.01, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'the density where the cloud begins, as a fraction of the contour level (0.4: 40 % of it)'},
      {k: 'rtCloudHi', rt: 1, l: 'cloud full at', min: 0.05, max: 4, step: 0.01, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'the density where the cloud is thickest, as a fraction of the contour level (1: at the surface)'},
      {k: 'rtCloudColor', rt: 1, t: 'colornone', l: 'cloud colour', dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'the cloud\'s colour; unticked, the map\'s own colour (or its colouring, such as local resolution)'},
      {k: 'rtCloudG', rt: 1, l: 'cloud anisotropy', min: -0.9, max: 0.9, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'how the cloud scatters light: 0 evenly, above 0 forward (glows when lit from behind), below 0 back toward the light'},
      {k: 'rtHaze', rt: 1, t: 'select', l: 'light shafts', o: [opt('off', 'off'), opt('on', 'on: haze')], dep: g => g.raytrace === 'progressive', tip: 'a thin haze around the scene lit by the lights: the scene\'s shadows in it show as light shafts (clearest with the sun rig and a small light behind the scene)'},
      {k: 'rtHazeDensity', rt: 1, l: 'haze density', min: 0, max: 4, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtHaze === 'on', tip: 'how thick the haze is: its optical depth across the particle'},
      {k: 'rtHazeColor', rt: 1, t: 'color', l: 'haze colour', dep: g => g.raytrace === 'progressive' && g.rtHaze === 'on', tip: 'the haze\'s colour'},
      {k: 'rtHazeG', rt: 1, l: 'haze anisotropy', min: -0.9, max: 0.9, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtHaze === 'on', tip: 'how the haze scatters light: above 0 forward (bright toward a light behind the scene), 0 evenly'},
      // specks: tiny particles floating about the scene, glowing or reflecting the lights
      {k: 'rtSpecks', rt: 1, t: 'select', l: 'specks', o: [opt('off', 'off'), opt('on', 'on: floating specks')], dep: g => g.raytrace === 'progressive', tip: 'tiny particles floating about the scene, like dust in a light beam: some glow, the others catch the lights (they sparkle when lit from behind); out of focus with depth of field they become soft discs'},
      ...[['rtSpeckAmount', 'speck amount', 0, 4, 0.05, 'how many: 1 is about 3000 in the region'],
        ['rtSpeckSize', 'speck size', 0.1, 40, 0.1, 'their mean diameter, a soft glow at half its peak (in Å, or in pixels of the view - unit below); each is 0.5 - 1.5 times it'],
        ['rtSpeckGlow', 'speck glow', 0, 1, 0.05, 'the share that glow (0: all reflect the lights, 1: all glow)'],
        ['rtSpeckBright', 'speck brightness', 0, 20, 0.1, 'how bright the glowing ones are (the reflecting ones: up to white) - and the light they cast'],
        ['rtSpeckLight', 'speck light', 0, 50, 0.5, 'the light the glowing specks cast on the scene, times their glow: 0 none, 1 as much as specks that bright would cast (little: they are small), 10 by default']].map(([k, l, min, max, step, tip]) =>
        ({k, rt: 1, l, min, max, step, dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip})),
      {k: 'rtSpeckUnit', rt: 1, t: 'select', l: 'speck size in', o: [opt('px', 'pixels of the view'), opt('A', 'Å')], dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'Å: specks nearer the camera look larger; pixels: the same size on screen at any depth'},
      {k: 'rtSpeckColor', rt: 1, t: 'colornone', l: 'speck colour', dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'the specks\' colour; unticked, the light\'s (glowing ones the haze\'s colour, reflecting ones white)'},
      {k: 'rtSpeckSpread', rt: 1, t: 'select', l: 'speck spread', o: [opt('haze', 'in the haze'), opt('shell', 'shell about the molecule')], dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'where they float: through the haze\'s layer across the view (fading sideways), or in a shell around the molecule'},
      {k: 'rtSpeckSeed', rt: 1, t: 'number', l: 'speck seed', min: 0, max: 99999, step: 1, dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'another arrangement of the specks (the same seed: the same specks)'}]],
    ['Mesh', [
      {k: 'meshLayers', t: 'select', l: 'mesh layers', o: [opt('all', 'all layers'), opt('front', 'front layer only')], tip: 'a map drawn as a mesh: every layer of its lines, front and back (Coot\'s, Emsley et al. 2010), or only those on the surface you see - the near layer, for figures'}]],
    ['Path tracing', [
      {k: 'raytrace', t: 'select', l: 'path tracing', o: [opt('off', 'off: interactive'), opt('progressive', 'on: progressive')], tip: 'trace light physically (shadows, occlusion and light between objects); the view refines while it rests'},
      {k: 'rtQuality', rt: 1, t: 'select', l: 'quality', o: [opt('custom', 'custom'), opt('preview', 'preview: 32 samples'), opt('figure', 'figure: 128, denoised'), opt('poster', 'poster: 1024')], tip: 'samples, bounces and denoiser together'},
      {k: 'rtSamples', rt: 1, t: 'number', l: 'samples', min: 1, max: 16384, step: 1, tip: 'samples per pixel (the view and exports; the export can ask for its own)'},
      {k: 'rtDenoise', rt: 1, l: 'denoise', min: 0, max: 1, step: 0.05, tip: 'the edge-aware denoiser\'s share (0: the raw samples)'},
      {k: 'rtBounces', rt: 1, t: 'select', l: 'bounces', o: [opt(1, '1'), opt(2, '2')], tip: 'light bounces: 2 lets light reflect between surfaces'},
      {k: 'rtQmc', rt: 1, t: 'check', l: 'stratified', tip: 'Sobol sample points (less noise for the same samples)'},
      {k: 'quality', t: 'select', l: 'interactive', o: [opt('fast', 'fast'), opt('auto', 'auto'), opt('high', 'high'), opt('ultra', 'ultra')], tip: 'the interactive renderer\'s occlusion and shadow samples (ultra: also supersampled)'}]],
  ];
  const FINISH = {soft_satin: [0.55, 0.04], matte: [1, 0], satin: [0.5, 0.04], glossy: [0.25, 0.08]};
  const finishName = (r, f) => Object.keys(FINISH).find(k => Math.abs(FINISH[k][0] - r) < 1e-6 && Math.abs(FINISH[k][1] - f) < 1e-6) || 'custom';
  const frameObj = () => { const r = resolved(); return r && r.frame && r.frame.kind === 'map' ? spec.objects[r.frame.object] : null; };
  const eff = () => SC.effective(spec, frameObj());
  // a control's value (effective) and whether the scene sets it itself
  function ctlGet(c, E) {
    if (c.w === 'top') return c.k === 'fog' ? E.fog : E[c.k];
    if (c.w === 'colors') return E[c.k];
    if (c.w === 'finish') return finishName(E.graphics.rtRoughness, E.graphics.rtReflectivity);
    if (c.w === 'aoon') return E.graphics.ao > 0 && E.lighting !== 'simple';
    return E.graphics[c.k];
  }
  // the spec's raytrace layer (over graphics: a scene from render.py or a file); the panel's own keys are in graphics
  const rtLayer = () => (spec.raytrace && typeof spec.raytrace === 'object' ? spec.raytrace : {});
  function ctlOwn(c) {
    const g = Object.assign({}, spec.graphics || {}, rtLayer());
    if (c.w === 'top') return spec[c.k] != null;
    if (c.w === 'colors') return !!(spec.colors && spec.colors[c.k]);
    if (c.w === 'finish') return 'rtRoughness' in g || 'rtReflectivity' in g;
    if (c.w === 'aoon') return 'ao' in g;
    return c.k in g;
  }
  // a control's name in the command line (graphics <name> <value>: studiocmd.js panelKeys)
  const TOP_NAME = {fog: 'depthCue', chain_colors: 'chainColors'}, COLOR_NAME = {bg: 'background', base: 'mapColor'};
  const panelKey = c => (c.w === 'top' ? TOP_NAME[c.k] || c.k : c.w === 'colors' ? COLOR_NAME[c.k] : c.w === 'aoon' ? 'aoOn' : c.k);
  // the panel's change of one setting (studiocmd.js panelSet: the command graphics <name> <value> does the same)
  function ctlSet(c, v) { CMD.panelSet(spec, panelKey(c), v, eff()); }
  // the command that does what the control did (a change in a side panel shows its command in the log): the
  // control's change runs it, so the log shows it and typing it again does the same
  const ctlLine = (c, v) => CMD.panelLine(panelKey(c), v);
  const layerRules = (sp, g0, touched) => CMD.layerRules(sp, g0, touched);   // (studiocmd.js: the command line's rule)
  const LIVE = c => !c.w || c.w === 'colors' || c.w === 'finish' || c.w === 'aoon' || (c.w === 'top' && ['lighting', 'outlines'].includes(c.k));
  const fmt = (c, v) => typeof v !== 'number' ? '' : (Math.abs(v) >= 100 || c.step >= 1 ? String(Math.round(v)) : c.step < 0.01 ? v.toFixed(3) : v.toFixed(2)) + (c.u || '');
  // undo: the scene before the first change of an edit (a slider's drag is one change)
  let editFrom = null;
  const editStart = () => { if (!editFrom) editFrom = snap(); };
  function editEnd() {
    if (editFrom && editFrom !== snap()) { undoStack.push(editFrom); if (undoStack.length > 60) undoStack.shift(); redoStack.length = 0; syncUndo(); }
    editFrom = null;
  }
  // a panel's change through the command line: logged ('› line') and run as if typed. quiet: the
  // screen's and the lights' settings alone (S.quiet: no restyle - the path tracer keeps its samples when only its
  // screen pass reads them). from: a drag's scene before it - the live preview is set back first, so the command's
  // change is the drag's one undo step (a drag that ends where it began runs nothing)
  function panelRun(line, {quiet = false, from = null} = {}) {
    editFrom = null;
    if (from) { if (from === snap()) return Promise.resolve(''); spec = JSON.parse(from); }
    return command(line, {quiet}).catch(() => '');
  }
  // a change of panel settings: the viewer at once when only the screen and the lights change, else a redraw
  function applyEdit(live, redraw) {
    if (!redraw) { S.regraph(spec); S.drawKey(); if (!live) syncGraphics(); }
    else if (!live) draw().then(syncGraphics);
  }
  let pad = null;
  function applyLightPreset(k) {
    const p = (V.LIGHT_PRESETS || {})[k]; if (!p) return '';
    editStart();
    ctlSet({w: 'top', k: 'lighting'}, p.light);
    for (const [key, v] of Object.entries(p.graphics)) ctlSet({k: key}, v);
    editEnd(); applyEdit(false, false);
    return `lighting: ${p.label}`;
  }
  function buildRender() {
    const opened = new Set([...document.querySelectorAll('#rctl details[open]')].map(d => d.dataset.g));
    if (!document.querySelector('#rctl details')) { opened.add('Lighting'); opened.add('Ambient occlusion & shadows'); }
    $('#rctl').innerHTML = RG.map(([g, list], gi) => `<details class="rg" data-g="${esc(g)}" ${opened.has(g) ? 'open' : ''}><summary>${esc(g)} <span class="own" data-own="${gi}"></span></summary>${list.map((c, ci) => {
      const id = `rc_${gi}_${ci}`, lab = `<label for="${id}" title="${esc(c.tip)}">${esc(c.l)}${c.rt ? '<span class="rt" title="path tracing">RT</span>' : ''}</label>`;
      if (c.t === 'presets') return `<div class="rc wide" data-c="${gi}:${ci}" data-k="${c.k}"><span class="btns" style="grid-column:1/5">${Object.entries(V.LIGHT_PRESETS || {}).map(([k, p]) => `<button type="button" data-lp="${k}" title="${esc(c.tip)}">${esc(p.label)}</button>`).join('')}</span></div>`;
      if (c.t === 'pickfocus') return `<div class="rc wide" data-c="${gi}:${ci}" data-k="${c.k}"><label title="${esc(c.tip)}">${esc(c.l)}</label><span style="grid-column:2/5"><button type="button" id="pickfocus" title="${esc(c.tip)}">Focus at a click</button></span></div>`;
      if (c.t === 'pad') return `<div class="rc wide" data-c="${gi}:${ci}" data-k="${c.k}"><label title="${esc(c.tip)}">${esc(c.l)}<br><button type="button" class="quiet" id="lpview" style="padding:2px 0;font-size:11.5px" title="put the key light at the viewer">from the viewer</button></label><span id="lpad" style="grid-column:2/5"></span></div>`;
      let inp;
      if (c.t === 'select') inp = `<select id="${id}" title="${esc(c.tip)}">${c.o.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('')}</select>`;
      else if (c.t === 'check') inp = `<span><input type="checkbox" id="${id}" title="${esc(c.tip)}"></span>`;
      else if (c.t === 'color') inp = `<span><input type="color" id="${id}" title="${esc(c.tip)}"></span>`;
      else if (c.t === 'colornone') inp = `<span><input type="checkbox" id="${id}_on" title="${esc(c.tip)}" aria-label="${esc(c.l)} on"> <input type="color" id="${id}" title="${esc(c.tip)}"></span>`;
      else if (c.t === 'number') inp = `<input type="number" id="${id}" min="${c.min}" max="${c.max}" step="${c.step}" title="${esc(c.tip)}">`;
      else inp = `<input type="range" id="${id}" min="${c.min}" max="${c.max}" step="${c.step}" title="${esc(c.tip)}">`;
      return `<div class="rc" data-c="${gi}:${ci}" data-k="${esc((c.w ? c.w + ':' : '') + c.k)}">${lab}${inp}<span class="v"></span><button class="ov" title="your own value: click to use the preset's" aria-label="use the preset's ${esc(c.l)}">●</button></div>`;
    }).join('')}</details>`).join('');
    $('#rctl').querySelectorAll('.rc:not(.wide)').forEach(row => {
      const [gi, ci] = row.dataset.c.split(':').map(Number), c = RG[gi][1][ci], el = row.querySelector(c.t === 'colornone' ? 'input[type=color]' : 'input, select');
      const read = () => c.t === 'check' ? el.checked : c.t === 'select' ? (c.k === 'rtBounces' ? +el.value : el.value) : c.t === 'color' ? el.value
        : c.t === 'colornone' ? (row.querySelector('input[type=checkbox]').checked ? el.value : '') : +el.value;
      if (c.t === 'colornone') {
        // (the swatch always opens its picker: a colour picked while unticked ticks it - a disabled swatch would open none)
        const on = row.querySelector('input[type=checkbox]');
        on.addEventListener('change', () => commit(false));
        for (const ev of ['input', 'change']) el.addEventListener(ev, () => { on.checked = true; el.classList.remove('unset'); });
      }
      // a drag previews live; its end (change) runs the command that sets the value - one log line, one undo step
      const commit = live => {
        if (live) { editStart(); ctlSet(c, read()); applyEdit(true, !LIVE(c)); }
        else panelRun(ctlLine(c, read()), {quiet: LIVE(c), from: editFrom});
        row.querySelector('.v').textContent = fmt(c, read());
      };
      el.addEventListener('input', () => { if (c.t !== 'select' && c.t !== 'check' && c.t !== 'number') commit(true); });
      el.addEventListener('change', () => commit(false));
      row.querySelector('.ov').onclick = () => panelRun(ctlLine(c, null), {quiet: LIVE(c)});
    });
    // a lighting preset through the command line (the log shows lighting rim ...)
    const LP_WORD = {studio_soft: 'key-light', three_point: 'three-point', top: 'top', rim: 'rim', flat: 'figure'};
    $('#rctl').querySelectorAll('[data-lp]').forEach(b => { b.onclick = () => {
      const w = LP_WORD[b.dataset.lp];
      if (w) command(`lighting ${w}`).then(m => status(m || '')).catch(e => status(e.message, true)); else status(applyLightPreset(b.dataset.lp));
    }; });
    if (window.CelerisLightPad && $('#lpad')) {
      pad = window.CelerisLightPad.create($('#lpad'), {
        onInput: (a, e) => { editStart(); ctlSet({k: 'azimuth'}, a); ctlSet({k: 'elevation'}, e); applyEdit(true, false); },
        onChange: (a, e) => panelRun(`lighting azimuth ${a} elevation ${e}`, {quiet: true, from: editFrom})});
    }
    if ($('#pickfocus')) $('#pickfocus').onclick = () => arm(armed === 'focus' ? null : 'focus');
    $('#lpview').onclick = () => panelRun('lighting azimuth 0 elevation 8', {quiet: true});
  }
  function renderLooks() {
    const E = eff(), m = SC.modeOf(spec.render_mode);
    $('#rmode').value = SC.presetKey(spec.render_mode) || '';
    $('#rdesc').textContent = m ? (m.description || '') : 'No preset: the viewer\'s own look.';
    let own = 0;
    RG.forEach(([g, list], gi) => {
      let k = 0;
      list.forEach((c, ci) => {
        if (c.w === 'special') return;
        const row = $(`#rctl .rc[data-c="${gi}:${ci}"]`); if (!row) return;
        const el = row.querySelector('input, select'), v = ctlGet(c, E), o = ctlOwn(c);
        if (document.activeElement !== el) {
          if (c.t === 'colornone') { el.checked = !!v; const ci = row.querySelector('input[type=color]'); ci.value = hex6(v, '#202838'); ci.classList.toggle('unset', !v); }
          else if (c.t === 'check') el.checked = !!v; else if (c.t === 'color') el.value = hex6(v, '#000000'); else el.value = String(v);
        }
        row.querySelector('.v').textContent = c.t ? '' : fmt(c, v);
        row.classList.toggle('own', o); if (o) k++;
        row.style.opacity = c.rt && E.graphics.raytrace !== 'progressive' ? 0.55 : '';
        if (c.dep) row.hidden = !c.dep(E.graphics);      // (shown only when it acts: the volumetric media's)
      });
      const sp_ = $(`#rctl [data-own="${gi}"]`); if (sp_) sp_.textContent = k ? `· ${k} own` : '';
      if (list.every(c => c.dep)) $(`#rctl details[data-g="${g}"]`).hidden = list.every(c => !c.dep(E.graphics));   // (a group of such controls: none acts, none shown)
      own += k;
    });
    if (spec.depth_fog) own++;                       // (a depth fog of the scene's own: Reset to preset clears it too)
    $('#rown').textContent = own ? `${own} setting${own > 1 ? 's' : ''} of your own over the preset (●).` : '';
    $('#rreset').disabled = !own;
    $('#rsampnote').textContent = E.graphics.raytrace === 'progressive' ? `(the look: ${E.graphics.rtSamples})` : '(path tracing off)';
    if (pad) pad.set(E.graphics.azimuth, E.graphics.elevation);
    $('#vproj').setAttribute('aria-pressed', String(E.graphics.projection === 'orthographic'));
    { const on = E.graphics.raytrace === 'progressive';   // the path-tracing switches (Look's and the view's Trace)
      $('#rtsw').checked = on; $('#vtrace').setAttribute('aria-pressed', String(on));
      const soft = on && S.viewer && S.viewer.raytrace && S.viewer.raytrace.screen === false;   // (a software renderer: exports only)
      $('#rtswnote').textContent = soft ? 'traced on export: no GPU' : on ? `${E.graphics.rtSamples || ''} samples · Path tracing below` : 'off: the interactive renderer'; }
    sizeNote();
  }
  const syncGraphics = () => { renderLooks(); lightsBox(); syncHandles(); };
  // one setting by its key (the view's toolbar): as the panel's control does
  function setGraphic(k, v) {
    const c = RG.flatMap(([, l]) => l).find(x => !x.w && x.k === k) || {k};
    return panelRun(ctlLine(c, v), {quiet: LIVE(c)});
  }
  const current = k => eff().graphics[k];
  const groups = {};
  for (const p of SC.presets()) (groups[p.group] = groups[p.group] || []).push(p);
  $('#rmode').innerHTML = '<option value="">none (the viewer\'s own)</option>' + Object.entries(groups).map(([g, list]) => `<optgroup label="${esc(g)}">${list.map(p => `<option value="${esc(p.name)}" title="${esc(p.description)}">${esc(p.label)}</option>`).join('')}</optgroup>`).join('');
  // a new preset: the scene's own render settings are dropped (the preset is a complete look); the objects keep theirs
  // (the page's background stays when it followed the page: a new scene's)
  function resetLook(sp = spec) {
    const m = SC.modeOf(sp.render_mode), keepBg = sp.colors && sp.colors.bg === themeBg() && !(m && m.colors && m.colors.bg);
    for (const k of ['lighting', 'outlines', 'material', 'look', 'fog', 'chain_colors', 'palette', 'depth_fog']) delete sp[k];   // (depth_fog: a preset sets one)
    sp.colors = keepBg ? {bg: themeBg()} : {}; sp.graphics = {}; sp.style = 'default'; sp.raytrace = false;
  }
  // every graphics setting as a new scene has it: its preset (Crisp; placed molecules: Cellular), no
  // lights of the scene's own, no media, no path tracing, the page's background; the objects keep their styles and colours
  function resetAllLook(sp) {
    const placed = (sp.objects || []).some(o => o.placement);
    sp.render_mode = placed ? 'cellular' : 'crisp';
    resetLook(sp);
    delete sp.lights; delete sp.focus_fog; delete sp.depth_fog;      // (the soft focus about a site too)
    sp.colors = placed ? {} : {bg: themeBg()};
  }
  $('#rmode').onchange = e => panelRun(`graphics preset ${e.target.value || 'none'}`);
  $('#rreset').onclick = () => command('graphics reset').catch(() => {});
  $('#rresetall').onclick = () => command('graphics reset all').catch(() => {});
  // the path tracer's progress in the view: a spinning ring and the seconds so far while it prepares (compiling - the
  // volumetric programs take seconds), traces or exports, and the time left once samples come in
  const rtClock = {}, rtBadge = (phase, n, target) => window.CelerisV3Geom.traceBadge(rtClock, phase, n, target, performance.now());
  S.rtExport = null;                               // the export's progress ({samples, target}: exportPng's onProgress)
  setInterval(() => {
    const v = S.viewer, b = $('#rtbadge');
    let st = null;
    if (exporting && S.rtExport && S.rtExport.target) st = rtBadge('export', S.rtExport.samples || 0, S.rtExport.target);
    else if (exporting) st = (v && v.graphics.raytrace === 'progressive') || S.rtExport ? rtBadge('export-prep', 0, 1) : null;
    else if (v && v.graphics.raytrace === 'progressive') {
      const r = v.raytrace;
      st = r.preparing ? rtBadge('prep', 0, 1) : r.active ? rtBadge('trace', r.samples, r.target) : {spin: false, text: r.reason || r.screenNote || ''};
    }
    if (!st || !st.text) { b.hidden = true; rtClock.phase = ''; return; }
    b.hidden = false;
    const html = (st.spin ? '<span class="rtspin"></span>' : '') + esc(st.text);
    if (b.innerHTML !== html) b.innerHTML = html;
  }, 250);

  // ---------------------------------------------------------------- selection: click in the view, or text
  function selText(set = selRes) {
    const T = S.trace; if (!T || !set.size) return '';
    // runs of selected residues in each chain's own order (the trace's), their ends as numbered - insertion codes kept
    // (A:100A), so the text selects these residues and no others (a run stops at a residue left out, and at a gap in
    // the numbering: unmodelled residues are not named)
    const Rr = T.residues, nObj = spec.objects.filter(o => o.type === 'model').length, groups = new Map();
    const keyOf = r => (nObj > 1 ? `#${Rr.obj[r] + 1}/` : '') + Rr.chain0[r];
    for (const r of set) { const k = keyOf(r); if (!groups.has(k)) groups.set(k, null); }
    const runs = new Map(), open = new Map();
    for (let r = 0; r < Rr.key.length; r++) {
      const k = keyOf(r); if (!groups.has(k)) continue;
      if (set.has(r)) { const o = open.get(k), d = o ? parseInt(Rr.num[r], 10) - parseInt(Rr.num[o[1]], 10) : -1; if (o && d >= 0 && d <= 1) o[1] = r; else { const x = [r, r]; open.set(k, x); if (!runs.has(k)) runs.set(k, []); runs.get(k).push(x); } }
      else open.delete(k);
    }
    const out = [];
    for (const [k, list] of runs)
      for (const [a, b] of list) out.push(`${k}:${a === b ? String(Rr.num[a]).trim() : String(Rr.num[a]).trim() + '-' + String(Rr.num[b]).trim()}`);
    return out.join(', ');
  }
  function showSelection() {
    const T = S.trace, n = selRes.size;
    if (S.model) S.model.selection([...selRes]);
    $('#selbar').hidden = !n;
    let txt = '';
    if (n === 1 && T) { const r = [...selRes][0], Rr = T.residues; txt = `${Rr.obj[r] && spec.objects.length > 1 ? '#' + (Rr.obj[r] + 1) + '/' : ''}${Rr.chain0[r]}:${Rr.num[r]} ${Rr.name[r]}`; }
    else if (n) txt = `${n} residues: ${selText()}`;
    $('#seltext').textContent = n ? 'Selected ' + (txt.length > 90 ? txt.slice(0, 88) + '…' : txt) : '';
    $('#selsum').textContent = n ? `Selected: ${txt}` : 'Nothing selected. Click a residue in the view, or select by text below.';
    $('#selsum').className = n ? '' : 'muted';
    // the inspector: residues, atoms and the chains they are in
    let ins = '';
    if (n && T) {
      const R0 = T.residues, by = new Map(); let na = 0;
      for (const r of selRes) { const c = (R0.obj[r] && spec.objects.length > 1 ? '#' + (R0.obj[r] + 1) + '/' : '') + R0.chain0[r]; by.set(c, (by.get(c) || 0) + 1); }
      for (let i = 0; i < T.n_atoms; i++) if (selRes.has(T.res[i])) na++;
      ins = `${n} residue${n === 1 ? '' : 's'}, ${na} atom${na === 1 ? '' : 's'} · chains ${[...by].map(([c, k]) => `${c} (${k})`).join(', ')}`;
    }
    if ($('#selins')) { $('#selins').textContent = ins; $('#selins').hidden = !ins; }
    markSequence();
    document.querySelectorAll('#selstyles button, #selcolgo, #selfocus, #sellabel, #selzone').forEach(b => { b.disabled = !n; });
    ligOfSelection();
  }
  function selectText(q) {
    q = String(q || '').trim();
    if (!q) { selRes = new Set(); showSelection(); return 'selection cleared'; }
    if (!S.trace) throw new Error('nothing to select: open a model first');
    const s = S.select(q === 'all' ? 'all' : q), set = new Set();
    for (let r = 0; r < s.length; r++) if (s[r]) set.add(r);
    if (!set.size) throw new Error(`nothing matches '${q}'`);
    selRes = set; showSelection();
    return `${set.size} residue${set.size === 1 ? '' : 's'} selected`;
  }
  $('#selgo').onclick = () => { try { status(selectText($('#selq').value)); } catch (e) { status(e.message, true); } };
  $('#selq').onkeydown = e => { if (e.key === 'Enter') $('#selgo').click(); };
  $('#selclr').onclick = () => selectText('');
  const needSel = () => { const t = selText(); if (!t) throw new Error('nothing is selected'); return t; };
  // the selection as a command's specification: one chain's residues as ChimeraX writes them (#1/A:30-40,52), else sel
  function cmdSpec(t = selText()) {
    const items = String(t || '').split(',').map(x => x.trim()).filter(Boolean), by = new Map();
    for (const it of items) {
      const m = /^(#\d+\/)?([A-Za-z0-9]{1,4}):(-?\d+(?:--?\d+)?)$/.exec(it);
      if (!m) return 'sel';
      const k = (m[1] ? m[1].slice(0, -1) : '') + '/' + m[2]; if (!by.has(k)) by.set(k, []); by.get(k).push(m[3]);
    }
    if (by.size !== 1) return 'sel';
    const [[k, r]] = [...by]; return `${k}:${r.join(',')}`;
  }
  // the selection's buttons run commands (the log shows them): ChimeraX's displays, each apart - Cartoon draws the
  // cartoon, Sticks / Ball and stick / Spheres show the atoms in that style (on the cartoon: the side chains), Surface a
  // surface layer, the Hide buttons each display or the whole part
  const SEL_CMD = {cartoon: 'show {s} cartoons', sticks: 'style {s} stick', ball: 'style {s} ball', spheres: 'style {s} sphere', surface: 'surface {s}',
    snfg: 'style {s} snfg', snfg_sticks: 'style {s} snfgSticks', hide_atoms: 'hide {s} atoms', hide_cartoon: 'hide {s} cartoons', hidden: 'hide {s}'};
  document.querySelectorAll('#selstyles button').forEach(b => b.onclick = () => {
    try { needSel(); } catch (e) { status(e.message, true); return; }
    command(SEL_CMD[b.dataset.st].replace('{s}', cmdSpec())).catch(() => {});
  });
  // (each runs its command, on the selection's specification - or sel: color sel #hex, label sel, view sel, volume #N zone ...)
  const selWord = () => { const t = needSel(); return specFor(t) || 'sel'; };
  $('#selcolgo').onclick = () => { try { command(`color ${selWord()} ${$('#selcol').value}`).catch(() => {}); } catch (e) { status(e.message, true); } };
  $('#selfocus').onclick = () => { try { const w = selWord(); viewFollow(w, {spec: w}); } catch (e) { status(e.message, true); } };
  $('#sellabel').onclick = () => { try { command(`label ${selWord()}`).catch(() => {}); } catch (e) { status(e.message, true); } };
  $('#selzone').onclick = () => {
    const k = spec.objects.findIndex(o => o.type === 'map' && o.visible !== false);
    if (k < 0) { status('There is no visible map to show around the selection.', true); return; }
    let t; try { t = needSel(); } catch (e) { status(e.message, true); return; }
    const zoneOf = z => { try { return CMD.toSelect(CMD.parseSpec(z)) || z; } catch (er) { return z; } };
    const w = [specFor(t), t].find(c => c && zoneOf(c) === t);
    if (w) command(`volume #${k + 1} zone ${qw(w)} radius 3`).catch(() => {}); else noCommand('the zone', sp => { sp.objects[k].zone = {select: t, radius: 3}; }, 'zone');
  };
  function focusSel(q) {
    const s = S.select(q), T = S.trace; if (!T) return 'nothing open';
    const at = []; for (let i = 0; i < T.n_atoms; i++) if (s[T.res[i]]) at.push(i);
    if (!at.length) throw new Error(`nothing matches '${q}'`);
    S.focusAtoms(at, Math.max(14, Math.min(60, 6 * Math.cbrt(at.length))));
    return `centred on ${q}`;
  }
  function chipList(box, list, text, onDel) {
    box.innerHTML = list.map((e, i) => `<div class="chip"><span title="${esc(text(e))}">${esc(text(e))}</span><button class="quiet" data-d="${i}" aria-label="remove">×</button></div>`).join('') || '<span class="muted">None yet.</span>';
    box.querySelectorAll('[data-d]').forEach(b => b.onclick = () => onDel(+b.dataset.d));
  }

  // ---------------------------------------------------------------- selection: clicks, box / lasso, sequence, extend
  // A click selects a residue (replaces), Shift-click adds, Ctrl / Cmd-click toggles, a click on empty space clears,
  // a double-click selects the residue's chain (Shift: adds it). Ctrl / Cmd-drag selects in a box, Alt-drag in a lasso
  // (Shift with either: adds). Only residues drawn count. The sequence strip under the view (Sequence) takes clicks and
  // drags along a chain the same way. Every style, colour and surface button acts on the selection; each is a command.
  const selMode = e => (e.shiftKey ? 'add' : (e.ctrlKey || e.metaKey) ? 'toggle' : 'replace');
  function setSel(list, mode = 'replace') {
    if (mode === 'replace') selRes = new Set(list);
    else for (const r of list) { if (mode === 'add') selRes.add(r); else if (mode === 'subtract') selRes.delete(r); else if (selRes.has(r)) selRes.delete(r); else selRes.add(r); }
    showSelection();
    return `${selRes.size} residue${selRes.size === 1 ? '' : 's'} selected`;
  }
  const chainOf = r => { const R = S.trace.residues, out = []; for (let i = 0; i < R.key.length; i++) if (R.obj[i] === R.obj[r] && R.chain0[i] === R.chain0[r]) out.push(i); return out; };
  function onDouble(r, e) { if (!S.trace || tool) return; setSel(chainOf(r), e && e.shiftKey ? 'add' : 'replace'); }
  // the residues inside a box or a lasso (CSS px in the view): the drawn ones whose C-alpha (or first atom) is inside
  function residuesInside(poly) {
    const P = S.residueScreens(), shown = S.shownResidues(); if (!P) return [];
    const xs = poly.map(p => p[0]), ys = poly.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const inPoly = (x, y) => { let c = false; for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j]; if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c; } return c; };
    const out = [];
    for (let r = 0; r < P.length / 2; r++) {
      const x = P[2 * r], y = P[2 * r + 1];
      if (!(x >= x0 && x <= x1 && y >= y0 && y <= y1) || (shown && !shown[r])) continue;
      if (inPoly(x, y)) out.push(r);
    }
    return out;
  }
  let lasso = null;
  function selectionPointer() {
    const vp = $('#vp');
    let svg = null;
    const drawLasso = () => {
      if (!svg) { svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.id = 'lassosvg'; vp.appendChild(svg); }
      const pts = lasso.box ? (() => { const [a, b] = [lasso.pts[0], lasso.pts[lasso.pts.length - 1]]; return [a, [b[0], a[1]], b, [a[0], b[1]]]; })() : lasso.pts;
      svg.innerHTML = `<polygon points="${pts.map(p => p.join(',')).join(' ')}"/>`;
    };
    const local = e => { const b = vp.querySelector('canvas').getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    let click = null;
    vp.addEventListener('pointerdown', e => {
      if (e.button !== 0 || armed || tool || !S.trace) return;
      if (e.ctrlKey || e.metaKey || e.altKey) {          // a box (Ctrl / Cmd) or a lasso (Alt): not a turn of the view
        e.stopPropagation(); e.preventDefault();
        lasso = {box: !e.altKey, add: e.shiftKey, pts: [local(e)], id: e.pointerId, x: e.clientX, y: e.clientY};
        try { vp.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ }
        return;
      }
      click = {x: e.clientX, y: e.clientY, t: performance.now(), mods: e.shiftKey};
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!lasso || e.pointerId !== lasso.id) return;
      e.stopPropagation();
      const p = local(e), q = lasso.pts[lasso.pts.length - 1];
      if (lasso.box) lasso.pts[1] = p; else if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 3) lasso.pts.push(p);
      drawLasso();
    }, true);
    vp.addEventListener('pointerup', e => {
      if (lasso && e.pointerId === lasso.id) {
        e.stopPropagation();
        const L = lasso; lasso = null; if (svg) { svg.remove(); svg = null; }
        if (Math.hypot(e.clientX - L.x, e.clientY - L.y) < 4) {           // Ctrl / Cmd-click: toggles the residue
          const r = S.model ? S.model.pickAt(e.clientX, e.clientY) : -1;
          if (r >= 0) status(setSel([r], L.add ? 'add' : 'toggle'));
          return;
        }
        let poly = L.pts;
        if (L.box) { const [a, b] = [L.pts[0], L.pts[L.pts.length - 1]]; poly = [a, [b[0], a[1]], b, [a[0], b[1]]]; }
        if (poly.length < 3) return;
        const list = residuesInside(poly);
        status(list.length ? setSel(list, L.add ? 'add' : 'replace') : 'nothing drawn inside');
        return;
      }
      // a click on empty space (no residue under it, no modifier): the selection cleared
      const c = click; click = null;
      if (!c || armed || tool || c.mods || Math.hypot(e.clientX - c.x, e.clientY - c.y) > 4 || performance.now() - c.t > 600) return;
      if (S.model && S.model.pickAt(e.clientX, e.clientY) < 0 && selRes.size) setSel([], 'replace');
    }, true);
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && lasso) { lasso = null; if (svg) { svg.remove(); svg = null; } } });
  }
  // extend / shrink / invert / by value: the selection changed by an operation (the Selection tab and select commands)
  const ONE = {ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I', LEU: 'L', LYS: 'K', MET: 'M',
    PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V', MSE: 'M', SEC: 'U', PYL: 'O', A: 'A', C: 'C', G: 'G', U: 'U', T: 'T', I: 'I',
    DA: 'A', DC: 'C', DG: 'G', DT: 'T', DU: 'U', DI: 'I'};
  const FIELDS = {b: 'b', bfactor: 'b', q: 'q', qscore: 'q', cc: 'cc', hydrophobicity: 'hydro', hydro: 'hydro', charge: 'charge'};
  function selectOp(op, arg) {
    const T = S.trace; if (!T) throw new Error('nothing to select: open a model first');
    const R = T.residues, n = R.key.length, sel = [...selRes], same = (a, b) => R.obj[a] === R.obj[b] && R.chain0[a] === R.chain0[b];
    const visible = r => (spec.objects[R.obj[r]] || {}).visible !== false;
    if (op === 'invert') { const out = []; for (let r = 0; r < n; r++) if (!selRes.has(r) && visible(r)) out.push(r); return setSel(out); }
    if (!sel.length && op !== 'value') throw new Error('nothing is selected');
    if (op === 'grow' || op === 'more') {
      const k = Math.max(1, Math.round(+arg || 1)), out = new Set(selRes);
      for (let s = 0; s < k; s++) for (const r of [...out]) for (const q of [r - 1, r + 1]) if (q >= 0 && q < n && same(q, r)) out.add(q);
      return setSel(out);
    }
    if (op === 'shrink' || op === 'less') {
      const k = Math.max(1, Math.round(+arg || 1)); let out = new Set(selRes);
      for (let s = 0; s < k; s++) out = new Set([...out].filter(r => [r - 1, r + 1].every(q => q < 0 || q >= n || !same(q, r) || out.has(q))));
      return setSel(out);
    }
    if (op === 'chains' || op === 'chain') {           // (one pass over the trace: the chains the selection touches)
      const R = S.trace.residues, want = new Set([...sel].map(r => R.obj[r] + '|' + R.chain0[r])), out = new Set();
      for (let i = 0; i < R.key.length; i++) if (want.has(R.obj[i] + '|' + R.chain0[i])) out.add(i);
      return setSel(out);
    }
    if (op === 'entity') {
      if (!R.entity) throw new Error('this model names no entities');
      const want = new Set(sel.map(r => R.obj[r] + '|' + R.entity[r])), out = [];
      for (let r = 0; r < n; r++) if (want.has(R.obj[r] + '|' + R.entity[r])) out.push(r);
      return setSel(out);
    }
    // (studioscene select reads 'within d of X' per comma item: each item of the selection gets its own)
    if (op === 'within') { const d = +arg || 5; return selectText(nearText(selText(), d)); }
    if (op === 'value') {
      const f = FIELDS[String(arg.field).toLowerCase()], v = R[f];
      if (!f) throw new Error(`select by: b, q, cc, hydrophobicity or charge, not '${arg.field}'`);
      if (!v || !v.some(x => x != null)) throw new Error(`this model has no ${arg.field} values`);
      const cmp = {'>': (a, b) => a > b, '<': (a, b) => a < b, '>=': (a, b) => a >= b, '<=': (a, b) => a <= b, '=': (a, b) => a === b}[arg.op];
      if (!cmp) throw new Error(`select by: > < >= <= or =, not '${arg.op}'`);
      const out = []; for (let r = 0; r < n; r++) if (v[r] != null && visible(r) && cmp(v[r], arg.value)) out.push(r);
      return setSel(out, arg.mode || 'replace');
    }
    throw new Error(`select ${op}: not an operation`);
  }
  // named selections (spec selections): saved from the current one, chosen again by name
  // the selection combined with a selection's text (select add / subtract / intersect)
  function combine(op, text) {
    if (!S.trace) throw new Error('nothing to select: open a model first');
    const s2 = S.select(text || 'all'), list = []; for (let r = 0; r < s2.length; r++) if (s2[r]) list.push(r);
    if (op === 'intersect') return setSel(list.filter(r => selRes.has(r)));
    return setSel(list, op === 'add' ? 'add' : 'subtract');
  }
  function saveSelection(name) {
    name = String(name || '').trim();
    const t = selText(); checkNamed(name, t);
    change(sp => { sp.selections = Object.assign({}, sp.selections, {[name]: t}); }, 'selection ' + name);
    return `selection ${name} saved (${selRes.size} residues)`;
  }
  const savedSelection = name => (spec.selections || {})[String(name || '').trim()] || null;
  // a named selection's name and text: the scene's rule (viewspec selections, SELECT_LONG), for the panel and the commands
  const SELECT_NAME = /^[\w][\w .-]{0,39}$/, SELECT_LONG = new RegExp("^[\\w\\s,:#/'*.+~-]{1,4000}$");
  function checkNamed(name, text) {
    if (!SELECT_NAME.test(name)) throw new Error('a selection\'s name: letters, digits, space, ".", "-", "_" (40 characters)');
    if (!text) throw new Error('nothing is selected');
    if (text.length > 4000) throw new Error('this selection is too long to save by name (over 4000 characters as text)');
    if (!SELECT_LONG.test(text)) throw new Error(`'${text.slice(0, 60)}' is not a selection to save by name`);
  }
  function renderSaved() {
    const box = $('#selsaved'); if (!box) return;
    const L = Object.entries(spec.selections || {});
    box.innerHTML = L.map(([k, t]) => `<div class="chip"><span title="${esc(t)}">${esc(k)}</span><button data-sn="${esc(k)}" title="select it">Select</button><button class="quiet" data-sx="${esc(k)}" aria-label="remove">×</button></div>`).join('')
      || '<span class="muted">None saved.</span>';
    box.querySelectorAll('[data-sn]').forEach(b => b.onclick = () => { try { status(selectText(spec.selections[b.dataset.sn])); } catch (e) { status(e.message, true); } });
    box.querySelectorAll('[data-sx]').forEach(b => b.onclick = () => command(`name delete ${qw(b.dataset.sx)}`).catch(() => {}));
  }
  // the sequence strip: one row per polymer chain, a letter per residue (helix and strand marked), click or drag along a
  // row to select (Shift adds, Ctrl / Cmd toggles), a chain's name selects the chain
  let seqSpans = null, seqFor = null, hoverSet = null;
  // the alignment viewer (spec sequence_view: web/studioseq.js) in place of the strip's rows while an alignment is shown
  const SQ = window.CelerisStudioSeq;
  const SQV = SQ && $('#seqaln') ? SQ.viewer($('#seqaln'), {api, spec: () => spec, trace: () => S.trace, selected: () => selRes,
    setSel: (list, mode) => status(setSel(list, mode)), selMode: e => selMode(e), status: (t, bad) => status(t, bad), run: line => command(line).catch(() => {}),
    hover: list => { hoverSet = list && list.length ? list : null; if (S.model) S.model.selection(hoverSet ? [...new Set([...selRes, ...hoverSet])] : [...selRes]); }}) : null;
  function renderSequence() {
    const box = $('#seqrows'); if (!box || $('#seqstrip').hidden) return;
    const aligned = !!(SQV && spec.sequence_view);
    $('#seqstrip').classList.toggle('aligned', aligned); box.hidden = aligned; $('#seqaln').hidden = !aligned;
    if (aligned) { SQV.render(); seqFor = null; seqSpans = null; return; }
    if (SQV) SQV.dispose();
    const T = S.trace; if (!T) { box.innerHTML = '<span class="muted">No model.</span>'; seqSpans = null; seqFor = null; return; }
    if (seqFor === T) { markSequence(); return; }
    const R = T.residues, K = S.kinds(), ss = S.secondary(), rows = new Map();
    for (let r = 0; r < R.key.length; r++) {
      if (!K || (K.k[r] !== window.CelerisModelGeom.PROTEIN && K.k[r] !== window.CelerisModelGeom.NUCLEIC)) continue;
      const c = R.obj[r] + '/' + R.chain0[r]; if (!rows.has(c)) rows.set(c, []); rows.get(c).push(r);
    }
    const multi = spec.objects.filter(o => o.type === 'model').length > 1;
    box.innerHTML = [...rows].map(([c, list]) => {
      const [o, ch] = c.split('/');
      return `<div class="seqrow"><span class="seqlab" data-ch="${list[0]}" title="select chain ${esc(ch)}">${multi ? '#' + (+o + 1) + '/' : ''}${esc(ch)}</span><span class="seqres">${list.map((r, i) => {
        const nm = String(R.name[r] || '').toUpperCase(), one = ONE[nm] || 'X', s2 = ss ? ss[r] : 0;
        return `${i % 10 === 0 ? `<b>${esc(String(R.num[r]))}</b>` : ''}<i data-r="${r}" class="${s2 === 1 ? 'h' : s2 === 2 ? 's' : ''}" title="${esc(ch + ':' + R.num[r] + ' ' + nm)}">${one}</i>`;
      }).join('')}</span></div>`;
    }).join('') || '<span class="muted">No protein or nucleic acid chains.</span>';
    seqSpans = new Map([...box.querySelectorAll('i[data-r]')].map(x => [+x.dataset.r, x]));
    seqFor = T;
    markSequence();
  }
  function markSequence() { if (seqSpans) for (const [r, x] of seqSpans) x.classList.toggle('on', selRes.has(r)); if (SQV && spec.sequence_view && !$('#seqstrip').hidden) SQV.mark(); }
  function sequencePointer() {
    const box = $('#seqrows');
    let drag = null;
    const rOf = el => (el && el.dataset && el.dataset.r != null ? +el.dataset.r : null);
    const range = (a, b) => { const R = S.trace.residues, out = []; for (let r = Math.min(a, b); r <= Math.max(a, b); r++) if (R.obj[r] === R.obj[a] && R.chain0[r] === R.chain0[a]) out.push(r); return out; };
    box.addEventListener('pointerdown', e => {
      const lab = e.target.closest('.seqlab');
      if (lab) { status(setSel(chainOf(+lab.dataset.ch), selMode(e))); return; }
      const r = rOf(e.target.closest('i[data-r]')); if (r == null) return;
      e.preventDefault(); drag = {a: r, b: r, mode: selMode(e)};
      try { box.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ }
      if (seqSpans) for (const [q, x] of seqSpans) x.classList.toggle('pre', q === r);
    });
    box.addEventListener('pointermove', e => {
      if (!drag) return;
      const el = document.elementFromPoint(e.clientX, e.clientY), r = rOf(el && el.closest ? el.closest('i[data-r]') : null);
      if (r == null || r === drag.b) return;
      drag.b = r; const on = new Set(range(drag.a, r));
      if (seqSpans) for (const [q, x] of seqSpans) x.classList.toggle('pre', on.has(q));
    });
    const end = () => {
      if (!drag) return;
      const d = drag; drag = null;
      if (seqSpans) for (const x of seqSpans.values()) x.classList.remove('pre');
      status(setSel(range(d.a, d.b), d.mode));
    };
    box.addEventListener('pointerup', end); box.addEventListener('pointercancel', end);
    $('#vseq').onclick = () => command(`sequence ${$('#seqstrip').hidden ? 'on' : 'off'}`).catch(() => {});
    try { if (localStorage.getItem('celeris-studio-seq') === '1') { $('#seqstrip').hidden = false; $('#vseq').setAttribute('aria-pressed', 'true'); } } catch (x) { /* none */ }
  }
  // roving detail (spec roving): the panel's rows from the scene, and back
  function renderRoving() {
    const rv = spec.roving, on = !!rv, model = spec.objects.some(o => o.type === 'model');
    if (!$('#rovon')) return;
    ['#rovon', '#rovr', '#rovst', '#rovmap'].forEach(id => { $(id).disabled = !model && !on; });   // (a model to rove over)
    $('#rovon').checked = on; $('#rovmap').checked = !!(rv && rv.map);
    if (rv) { $('#rovr').value = rv.radius; $('#rovst').value = rv.style; }
  }
  function rovingFromPanel() {
    const on = $('#rovon').checked, r = Math.max(3, Math.min(20, parseFloat($('#rovr').value) || 8));
    command(on ? `roving on radius ${r} style ${$('#rovst').value} map ${$('#rovmap').checked}` : 'roving off').catch(() => {});
  }
  // the Selection tab's extend / by value / saved rows
  function selectionPanel() {
    // (the radius or style changed, or the map box ticked, with roving off: roving on with them; the map box cleared
    // with roving off: nothing to change)
    ['#rovon', '#rovr', '#rovst', '#rovmap'].forEach(id => { $(id).onchange = () => {
      if (id === '#rovmap' && !$('#rovmap').checked && !$('#rovon').checked) return;
      if (id !== '#rovon' && !$('#rovon').checked) $('#rovon').checked = true;
      rovingFromPanel();
    }; });
    document.querySelectorAll('#selext [data-op]').forEach(b => b.onclick = () => { try { status(selectOp(b.dataset.op, b.dataset.arg)); } catch (e) { status(e.message, true); } });
    document.querySelectorAll('#selss [data-ss]').forEach(b => b.onclick = () => { try { status(ssSelection(b.dataset.ss)); } catch (e) { status(e.message, true); } });
    $('#selbygo').onclick = () => { try { status(selectOp('value', {field: $('#selbyf').value, op: $('#selbyop').value, value: parseFloat($('#selbyv').value)})); } catch (e) { status(e.message, true); } };
    $('#selsave').onclick = () => { const n = $('#selname').value.trim(); if (!n) { status('give the selection a name', true); return; } command(`select save ${qw(n)}`).then(() => { $('#selname').value = ''; }).catch(() => {}); };
  }

  const REP_NAMES = {cartoon: 'cartoon', sticks: 'sticks', ball: 'ball and stick', spheres: 'spheres', hidden: 'hidden', keep: 'colour', surface: 'surface', snfg: 'SNFG symbols', snfg_sticks: 'SNFG symbols + sticks'};
  // what a layer does: its style and its displays (viewspec version 10: cartoon / atoms / surface on or off apart)
  const layerWhat = e => [e.style ? REP_NAMES[e.style] || e.style : '', ...['cartoon', 'atoms', 'surface'].filter(k => e[k] != null).map(k => `${k} ${e[k] ? 'on' : 'off'}`)].filter(Boolean).join(', ');
  // quick selections, near, the one-click looks, colour copy / paste
  document.querySelectorAll('#selquick [data-q]').forEach(b => b.onclick = () => { try { status(selectText(b.dataset.q)); } catch (e) { status(e.message, true); } });
  // the ligand site (studioligsite.js): the shown ligands listed; the buttons run ligand site ... / ligand site off
  let lsTrace = null, lsVis = "";
  function renderLigSite() {
    const box = $('#lslig'); if (!box || !window.CelerisStudioLigSite) return;
    // (the shown models' ligands: a model hidden or shown changes the list)
    const T = S.trace, vis = spec.objects.map(o => o.visible !== false).join(); if (T === lsTrace && vis === lsVis && box.options.length) return;
    lsTrace = T; lsVis = vis;
    let ls = []; try { ls = ctx.ligands(); } catch (e) { ls = []; }
    const was = box.value;
    box.innerHTML = ls.length ? ls.map(x => `<option value="${esc(x.spec)}">${esc(x.name)} ${esc(x.text)} · ${x.atoms} atoms</option>`).join('') : '<option value="">no ligand</option>';
    if (ls.some(x => x.spec === was)) box.value = was;
    else if (ls.length) box.value = ls.slice().sort((a, b) => b.atoms - a.atoms || a.order - b.order)[0].spec;
    $('#lsgo').disabled = !ls.length;
    ligOfSelection();
  }
  // a ligand clicked (selected) is the one the ligand site's list shows: Show the ligand site draws that one, not the
  // largest (the list's own choice when nothing in it is selected)
  function ligOfSelection() {
    const box = $('#lslig'), T = S.trace; if (!box || !T || !selRes.size || !box.options.length) return;
    const R = T.residues, want = new Set([...selRes].map(r => `${R.obj[r]}|${R.chain0[r]}|${R.num[r]}`));
    let ls = []; try { ls = ctx.ligands(); } catch (e) { return; }
    const hit = ls.find(x => want.has(`${x.object}|${x.chain}|${x.num}`));
    if (hit && [...box.options].some(o => o.value === hit.spec)) box.value = hit.spec;
  }
  $('#lsgo').onclick = () => {
    const v = $('#lslig').value, d = +$('#lsd').value || 5, sf = $('#lssurf').value;
    if (!v) { status('There is no ligand in the shown models.', true); return; }
    command(`ligand site ${v} within ${d}${sf !== 'off' ? ' surface ' + sf : ''}`).catch(() => {});
  };
  $('#lsoff').onclick = () => command('ligand site off').catch(() => {});
  const nearText = (t, d) => String(t).split(',').map(x => x.trim()).filter(Boolean).map(x => `within ${d} of ${x}`).join(', ');
  $('#selnear').onclick = () => { try { const t = needSel(), d = +$('#selnearr').value || 5; status(selectText(nearText(t, d))); } catch (e) { status(e.message, true); } };
  const EXAMPLES = {
    snfg: () => [{select: 'glycans', style: 'snfg', name: 'glycans as symbols'}],
    gsurf: () => [{select: 'glycans', style: 'surface', color: '#8fb3d9', name: 'glycan surface'}],
    gsym: () => [{select: 'glycans', style: 'surface', transparency: 0.55, color: '#c8d6e6', name: 'glycan surface'}, {select: 'glycans', style: 'snfg', name: 'glycans as symbols'}],
    pepred: () => [{select: 'peptides', style: 'keep', color: '#e0302a', name: 'peptides red'}],
    ligsticks: () => [{select: 'ligands', style: 'sticks', name: 'ligands as sticks'}],
  };
  document.querySelectorAll('#selex [data-ex]').forEach(b => b.onclick = () => {
    const k = b.dataset.ex;
    if (k === 'ifsticks') { if (!spec.interface) { status('Choose an interface first (Interfaces tab).', true); return; } command('interface residues true').catch(() => {}); return; }
    const S0 = S.trace, need = {snfg: 'glycans', gsurf: 'glycans', gsym: 'glycans', pepred: 'peptides', ligsticks: 'ligands'}[k];
    if (S0 && !S.select(need).some(x => x)) { status(`This scene has no ${need}.`, true); return; }
    // (each layer by its command: layer add ... name "..." replaces the layer of that name)
    (async () => { for (const e of EXAMPLES[k]()) await command(`layer add ${e.select} style ${e.style}${e.color ? ' color ' + e.color : ''}${e.transparency ? ' transparency ' + e.transparency : ''} name ${qw(e.name)}`); })().catch(() => {});
  });
  $('#colcopy').onclick = async () => {
    // (version 2: the colour model's theme - web/studiocolour.js themeOf: palette and order, elements, waters, ions, each
    // model's scheme, the colour layers; version 1, copied before: its own fields, still pasted)
    if (SCol) { try { await navigator.clipboard.writeText(JSON.stringify({celeris_colours: 2, theme: SCol.themeOf(spec)})); status('Colours copied: paste them into another scene.'); } catch (e) { status('The clipboard is not available here.', true); } return; }
    const c = {celeris_colours: 1, chain_colors: spec.chain_colors || null, layers: (spec.reps || []).filter(e => e.style === 'keep' && e.color),
      objects: spec.objects.map(o => o.type === 'model' ? {type: 'model', color_by: o.color_by, color: o.color || null, color_range: o.color_range || null} : {type: 'map', color: o.color || null, color_by: o.color_by || null})};
    try { await navigator.clipboard.writeText(JSON.stringify(c)); status('Colours copied: paste them into another scene.'); } catch (e) { status('The clipboard is not available here.', true); }
  };
  $('#colpaste').onclick = async () => {
    let c;
    try { c = JSON.parse(await navigator.clipboard.readText()); } catch (e) { status('The clipboard holds no colours (copy them from a scene first).', true); return; }
    if (c && c.celeris_colours === 2 && SCol && c.theme) { change(sp => { SCol.applyTheme(sp, c.theme); return 'colours pasted'; }, 'colours').then(m => status(m)); return; }
    if (!c || c.celeris_colours !== 1) { status('The clipboard holds no colours (copy them from a scene first).', true); return; }
    change(sp => {
      if (c.chain_colors) sp.chain_colors = c.chain_colors; else delete sp.chain_colors;
      sp.reps = (sp.reps || []).filter(e => !(e.style === 'keep' && e.color)).concat(c.layers || []);
      (c.objects || []).forEach((x, i) => { const o = sp.objects[i]; if (!o || o.type !== x.type) return;
        if (x.type === 'model') { o.color_by = x.color_by || 'chain'; if (x.color) o.color = x.color; if (x.color_range) o.color_range = x.color_range; else delete o.color_range; }
        else if (x.color) o.color = x.color; });
      return 'colours pasted';
    }, 'colours').then(m => status(m));
  };
  // the layers (spec reps): named, in order (a later one wins where they overlap), each moved, renamed, its surface's
  // transparency set or removed
  function renderReps() {
    const L = spec.reps || [], box = $('#reps');
    box.innerHTML = L.map((e, i) => `<div class="stlayer" data-i="${i}">
        <button class="quiet" data-up="${i}" title="earlier (under the others)" aria-label="move up" ${i ? '' : 'disabled'}>▲</button><button class="quiet" data-dn="${i}" title="later (over the others)" aria-label="move down" ${i < L.length - 1 ? '' : 'disabled'}>▼</button>
        <input data-nm="${i}" value="${esc(e.name || '')}" placeholder="${esc(e.select)}" aria-label="layer name" title="the layer's name">
        <span class="sw" style="background:${esc(e.color || 'transparent')}" title="${esc(e.color || 'its own colours')}"></span><button class="quiet" data-d="${i}" aria-label="remove" title="remove the layer">×</button>
        <span class="sub">${esc(e.select)} · ${esc(layerWhat(e))}${e.style === 'surface' ? ` · <label>transparency <input type="range" data-tr="${i}" min="0" max="0.9" step="0.05" value="${e.transparency ?? 0}" style="width:80px;vertical-align:middle"></label>` : ''}</span></div>`).join('')
      || '<span class="muted">None yet: draw or colour a selection.</span>';
    // (each runs its command: layer N up | down | delete | name | transparency - the log shows it)
    const run = line => command(line).catch(() => {});
    box.querySelectorAll('[data-up]').forEach(b => b.onclick = () => run(`layer ${+b.dataset.up + 1} up`));
    box.querySelectorAll('[data-dn]').forEach(b => b.onclick = () => run(`layer ${+b.dataset.dn + 1} down`));
    box.querySelectorAll('[data-d]').forEach(b => b.onclick = () => run(`layer ${+b.dataset.d + 1} delete`));
    box.querySelectorAll('[data-nm]').forEach(x => x.onchange = () => run(`layer ${+x.dataset.nm + 1} name ${qw(x.value.trim().slice(0, 60))}`));
    box.querySelectorAll('[data-tr]').forEach(x => x.onchange = () => run(`layer ${+x.dataset.tr + 1} transparency ${+x.value}`));
  }

  // ---------------------------------------------------------------- labels, distances, the colour key
  let lastKeyPlace = 'bottom-right';               // (the key's corner before Include colour scale turned it off)
  function renderAnn() {
    chipList($('#labs'), spec.labels || [], e => `${e.select}${e.text ? ' "' + e.text + '"' : ''}`, i => command(`label delete ${i + 1}`).catch(() => {}));
    chipList($('#dists'), spec.distances || [], e => {
      const a = S.atomOf(e.a), b = S.atomOf(e.b);
      return `${e.a} – ${e.b}${a >= 0 && b >= 0 ? ' · ' + S.dist(a, b).toFixed(2) + ' Å' : ''}`;
    }, i => command(`distance delete ${i + 1}`).catch(() => {}));
    $('#dlab').checked = spec.distance_labels !== false;
    $('#keypos').value = spec.legend === false ? 'false' : spec.legend || 'bottom-right';
    if ($('#rscale')) $('#rscale').checked = spec.legend !== false;
    if (spec.legend) lastKeyPlace = spec.legend;
  }
  $('#keypos').onchange = e => command(`key ${e.target.value}`).catch(() => {});
  // the Export panel's Include colour scale: the scene's colour key on (its last corner) or off - the same setting
  if ($('#rscale')) $('#rscale').onchange = e => command(`key ${e.target.checked ? lastKeyPlace : 'false'}`).catch(() => {});
  // a label: label <spec> [text "..."] [color c] when a specification selects what was typed, else as before (logged)
  const labelLine = (q, text, color) => { const w = specFor(q); return w ? `label ${w}${text ? ' text ' + qw(text) : ''}${color ? ' color ' + color : ''}` : null; };
  $('#labadd').onclick = () => {
    const q = $('#labq').value.trim(); if (!q) return;
    const e = {select: q}; if ($('#labt').value.trim()) e.text = $('#labt').value.trim();
    if ($('#labc').value.toLowerCase() !== '#ffffff') e.color = $('#labc').value;
    const line = labelLine(q, e.text, e.color);
    if (line) command(line).catch(() => {}); else noCommand('the label', sp => { sp.labels = (sp.labels || []).concat([e]); }, 'label');
  };
  function setTool(t) {
    tool = tool === t ? '' : t; pick1 = null;
    pickN = [];
    $('#labclick').classList.toggle('on', tool === 'label'); $('#measure').classList.toggle('on', tool === 'measure');
    if ($('#mangle')) { $('#mangle').classList.toggle('on', tool === 'angle'); $('#mdihed').classList.toggle('on', tool === 'dihedral'); }
    $('#tool').textContent = tool === 'label' ? 'Click residues to label them (Esc ends)' : tool === 'measure' ? 'Click two atoms (Esc ends)'
      : tool === 'angle' ? 'Click three atoms: the angle is at the second (Esc ends)' : tool === 'dihedral' ? 'Click four atoms (Esc ends)'
      : tool === 'take' ? 'Click a residue: its colour becomes the Colours tab\'s (Esc ends)' : tool === 'paint' ? `Click residues to colour them ${SCol ? SCol.current : ''} (Esc ends)` : '';
    $('#mnote').textContent = '';
  }
  $('#labclick').onclick = () => setTool('label');
  $('#measure').onclick = () => setTool('measure');
  let pickN = [];
  if ($('#mangle')) { $('#mangle').onclick = () => setTool('angle'); $('#mdihed').onclick = () => setTool('dihedral'); }
  function residueText(r) {
    const Rr = S.trace.residues;
    return `${Rr.obj[r] ? '#' + (Rr.obj[r] + 1) + '/' : ''}${Rr.chain0[r]}:${Rr.num[r]}`;
  }
  function onPick(p) {
    if (p && 'placement' in p) {                     // a placed copy: what it is (no residue selection)
      const h = p.placement;
      if (!h) { status(''); return; }
      status(h.segment ? `${h.label}: membrane` : `${h.label}${h.uid != null ? ' · particle ' + h.uid : ''}${h.at_a ? ' · at ' + h.at_a.join(', ') + ' Å' : ''}${h.membrane_a != null && isFinite(h.membrane_a) ? ` · ${Math.round(h.membrane_a)} Å from a membrane` : ''}${h.score != null ? ' · score ' + (+h.score).toFixed(3) : ''}`);
      return;
    }
    if (!S.trace) return;
    if (!tool) {                                     // select: a click replaces, Shift-click adds or removes
      const r = p.residue; if (r == null || r < 0) return;
      const e = p.event || {};
      setSel([r], selMode(e)); return;                   // (a click replaces, Shift adds, Ctrl / Cmd toggles)
    }
    if (tool === 'label') { const t = residueText(p.residue), line = labelLine(t); if (line) command(line).catch(() => {}); else noCommand('the label', sp => { sp.labels = (sp.labels || []).concat([{select: t}]); }, 'label'); return; }
    if ((tool === 'take' || tool === 'paint') && SCol) {     // the eyedropper: take a residue's colour, or give it the tab's
      const r = p.residue; if (r == null || r < 0) return;
      if (tool === 'take') {
        const c = S.residueBase(r) || S.residueColour(r); if (!c) return;
        SCol.setCurrent(c); logLine(`colour of ${resSpec(r)}: ${c}`, 'ok'); setTool('take'); renderColours(); return;
      }
      command(`color ${resSpec(r)} ${SCol.current}`).catch(() => {}); return;
    }
    if (!p.atom) return;
    const a = S.atomText(p.atom.atom);
    // (the atoms as the command names them, /A:161@NZ, when that gives them back exactly)
    const atomSpec = t => { const m = /^(#\d+\/)?([^:]+):([^:]+):(.+)$/.exec(t); if (!m) return null; const w = `${m[1] || '/'}${m[2]}:${m[3]}@${m[4]}`; try { return CMD.toAtom(w) === t ? w : null; } catch (e) { return null; } };
    if (tool === 'angle' || tool === 'dihedral') {   // three / four atoms: measure angle | dihedral (an annotation; the log shows it)
      const need = tool === 'angle' ? 3 : 4, w = atomSpec(a);
      if (!w) { status(`${a}: no specification names this atom alone`, true); return; }
      if (pickN.includes(w)) return;
      pickN.push(w);
      if (pickN.length < need) { const t = `${pickN.join(' – ')}: click atom ${pickN.length + 1} of ${need}`; $('#mnote').textContent = t; $('#tool').textContent = t; return; }
      const line = `measure ${tool} ${pickN.join(' ')}`; pickN = [];
      $('#mnote').textContent = ''; $('#tool').textContent = tool === 'angle' ? 'Click three atoms: the angle is at the second (Esc ends)' : 'Click four atoms (Esc ends)';
      command(line).catch(() => {}); return;
    }
    if (!pick1) { pick1 = a; $('#mnote').textContent = `${a}: click the second atom`; $('#tool').textContent = `${a}: click the second atom`; return; }
    const b = pick1; pick1 = null;
    $('#mnote').textContent = ''; $('#tool').textContent = 'Click two atoms (Esc ends)';
    // (distance /A:161@NZ /B:22@OD1)
    const wa = atomSpec(b), wb = atomSpec(a);
    if (wa && wb) command(`distance ${wa} ${wb}`).catch(() => {});
    else noCommand('the distance', sp => { sp.distances = (sp.distances || []).concat([{a: b, b: a}]); }, 'distance');
  }
  $('#dlab').onchange = e => command(`distance labels ${e.target.checked}`).catch(() => {});

  // ---------------------------------------------------------------- interfaces
  function renderIfModels() {
    const cur = $('#ifmodel').value;
    $('#ifmodel').innerHTML = spec.objects.map((o, i) => o.type === 'model' ? `<option value="${i}">#${i + 1} ${esc(nameOf(i))}</option>` : '').join('')
      || '<option value="">no model</option>';
    if (cur && [...$('#ifmodel').options].some(x => x.value === cur)) $('#ifmodel').value = cur;
    $('#iffind').disabled = !spec.objects.some(o => o.type === 'model');
  }
  $('#iffind').onclick = async () => {
    const i = +$('#ifmodel').value, o = spec.objects[i]; if (!o) return;
    $('#iffind').disabled = true; $('#ifnote').textContent = 'Finding the interfaces…';
    try {
      const join = $('#ifjoin').value.trim();
      const cp = (resolved() && resolved().objects[i] && resolved().objects[i].copies) || null;     // (an expanded model: its copies' interfaces)
      const d = await api('/api/project/studio/interfaces', Object.assign({source: o.source}, join ? {groups: join} : {}, cp ? {copies: cp.key} : {}));
      ifList = d; ifObj = i;
      const joined = (d.groups || []).map(g => g.join('+')).join(', ');
      $('#ifnote').textContent = d.interfaces.length ? `${d.interfaces.length} interface${d.interfaces.length > 1 ? 's' : ''} between ${d.molecules.length} molecules${joined ? ` (joined: ${joined})` : ''} (${d.seconds} s). Click one to show it.`
        : 'No interfaces: one molecule, or none touching.';
      renderIfList();
    } catch (e) { $('#ifnote').textContent = e.message; }
    $('#iffind').disabled = false;
  };
  function renderIfList() {
    const box = $('#iflist'), d = ifList; box.hidden = !d || !d.interfaces.length; if (box.hidden) return;
    const cur = spec.interface && spec.interface.object === ifObj ? [spec.interface.a, spec.interface.b].sort().join('|') : '';
    box.innerHTML = `<table><thead><tr><th>Interface</th><th title="interface area (half the buried area)">Å²</th><th title="hydrogen bonds">HB</th><th title="salt bridges">SB</th><th title="solvation energy gain (kcal/mol)">ΔG</th></tr></thead><tbody>${
      d.interfaces.map((f, k) => `<tr tabindex="0" class="click ${[...f.labels].sort().join('|') === cur ? 'on' : ''}" data-k="${k}"><td>${esc(f.label)}</td><td>${f.area}</td><td>${f.n_hbonds}</td><td>${f.n_salt_bridges}</td><td>${f.dg ?? ''}</td></tr>`).join('')}</tbody></table>`;
    box.querySelectorAll('tr[data-k]').forEach(tr => tr.onclick = async () => {
      const f = d.interfaces[+tr.dataset.k], q = w => (/\s/.test(w) ? `"${w}"` : w);
      const groups = (d.groups || []).map(g => g.join('+')).join(', ');
      try { await command(`interface show #${ifObj + 1} ${q(f.labels[0])} ${q(f.labels[1])}${groups ? ` groups "${groups}"` : ''}`); } catch (e) { return; }
      renderIfList();
      if (resolved() && resolved().interface) command('view interface').catch(() => {});      // (centred on it: logged)
    });
  }
  // every control of the tab runs its command (the log shows it, as for every panel)
  const ifRun = line => command(line).catch(() => {});
  for (const [id, k] of [['#ifres', 'residues'], ['#ifbonds', 'bonds'], ['#iflen', 'lengths']])
    $(id).onchange = () => { if (spec.interface) ifRun(`interface ${k} ${$(id).checked}`); };
  const ifLabels = () => Object.assign({}, IFL.DEFAULTS, (spec.interface && spec.interface.labels) || {});
  const ifLabelSet = (k, v) => ifRun(`interface label ${k} ${v}`);
  $('#ifl-on').onchange = () => ifRun(`interface label ${$('#ifl-on').checked ? 'on' : 'off'}`);
  $('#ifl-style').onchange = () => ifLabelSet('style', `"${IFL.FORMATS[$('#ifl-style').value].label}"`.replace(/^"([^ ]*)"$/, '$1'));
  $('#ifl-which').onchange = () => ifRun($('#ifl-which').value === 'bsa' ? `interface label which bsa bsa ${+$('#ifl-bsa').value || 20}` : `interface label which ${$('#ifl-which').value}`);
  $('#ifl-bsa').onchange = () => ifRun(`interface label bsa ${+$('#ifl-bsa').value || 0}`);
  $('#ifl-sides').onchange = () => ifLabelSet('sides', $('#ifl-sides').value);
  $('#ifl-atoms').onchange = () => ifLabelSet('atoms', $('#ifl-atoms').checked);
  $('#ifl-color').onchange = () => ifLabelSet('color', $('#ifl-color').value === 'one' ? $('#ifl-col').value : $('#ifl-color').value);
  $('#ifl-col').onchange = () => ifLabelSet('color', $('#ifl-col').value);
  $('#ifl-size').onchange = () => ifLabelSet('size', Math.max(6, Math.min(72, +$('#ifl-size').value || 11)));
  for (const [id, k] of [['#ifl-bold', 'bold'], ['#ifl-box', 'box'], ['#ifl-lead', 'leaders']]) $(id).onchange = () => ifLabelSet(k, $(id).checked);
  $('#ifl-reset').onclick = () => ifRun('interface label reset');
  $('#ifv-edge').onclick = () => ifRun('interface view edge');
  $('#ifv-face').onclick = () => ifRun('interface view face');
  $('#ifv-clipon').onclick = () => ifRun(`interface clip ${Math.max(1, +$('#ifv-clip').value || 16)}`);
  $('#ifv-clip').onchange = () => { if (spec.clip) ifRun(`interface clip ${Math.max(1, +$('#ifv-clip').value || 16)}`); };
  $('#ifv-clipoff').onclick = () => ifRun('interface clip off');
  $('#ifv-cliparound').onclick = () => ifRun('clip around interface pad 3');
  $('#ifv-fog').onchange = () => ifRun(`interface fog ${$('#ifv-fog').value}${$('#ifv-fade').value !== 'background' ? ' fade ' + $('#ifv-fade').value : ''}`);
  $('#ifv-fade').onchange = $('#ifv-fog').onchange;
  $('#ifv-fogoff').onclick = () => ifRun('interface fog off');
  $('#ifv-depth').onchange = () => ifRun($('#ifv-depth').checked ? 'interface fog depth' : 'fog off depth');
  $('#ifv-ctx').onchange = () => ifRun(`interface context ${$('#ifv-ctx').value}`);
  const sidesCmd = () => ifRun($('#ifv-sides').checked ? `interface colors ${$('#ifv-c1').value} ${$('#ifv-c2').value}` : 'interface colors off');
  $('#ifv-sides').onchange = sidesCmd; $('#ifv-c1').onchange = () => { $('#ifv-sides').checked = true; sidesCmd(); }; $('#ifv-c2').onchange = $('#ifv-c1').onchange;
  // a label key ('B:256:ARG', 'B:256:ARG@NZ') as the command line names it (/B:256, /B:256@NZ)
  const ifSpecOf = key => { const [r, at] = String(key).split('@'), p = r.split(':'); return `/${p[0]}:${p[1]}${at ? '@' + at : ''}`; };
  const ifQuote = t => (t.includes('"') ? `'${t.replace(/'/g, '')}'` : `"${t}"`);
  function renderIfDetail() {
    const f = resolved() && resolved().interface, box = $('#ifdetail');
    box.hidden = !f || !spec.interface; if (box.hidden) return;
    const meta = ifList && ifList.interfaces.find(x => x.label === f.label) || f;
    $('#iftitle').textContent = f.label;
    $('#ifkv').innerHTML = `<span>Interface area</span><b>${meta.area} Å²</b><span>Solvation ΔG</span><b>${meta.dg ?? '–'} kcal/mol</b>
      <span>P-value</span><b>${meta.p_value ?? '–'}</b><span>Hydrogen bonds</span><b>${meta.n_hbonds}</b><span>Salt bridges</span><b>${meta.n_salt_bridges}</b>
      <span>Residues</span><b>${meta.n_res1} + ${meta.n_res2}</b>`;
    const fi = spec.interface, L = ifLabels(), on = !!fi.labels && L.on !== false;
    $('#ifres').checked = fi.residues !== false; $('#ifbonds').checked = fi.bonds !== false; $('#iflen').checked = fi.lengths !== false;
    $('#ifl-on').checked = on; $('#ifl-style').value = L.format; $('#ifl-which').value = L.which; $('#ifl-bsa').value = L.min_bsa;
    $('#ifl-sides').value = L.sides; $('#ifl-atoms').checked = !!L.atoms; $('#ifl-size').value = L.size;
    $('#ifl-color').value = L.color === 'chain' || L.color === 'side' ? L.color : 'one'; if (/^#/.test(L.color)) $('#ifl-col').value = hex6(L.color, '#222222');
    $('#ifl-bold').checked = !!L.bold; $('#ifl-box').checked = !!L.box; $('#ifl-lead').checked = L.leaders !== false;
    // (the rest: the interface's own display, or the colour fade of all but the interface - fade interface)
    const fd = spec.coloring && spec.coloring.fade && spec.coloring.fade.select === 'interface' ? spec.coloring.fade : null;
    $('#ifv-ctx').value = fi.context || (fd ? (fd.to === 'desaturate' ? 'grey' : 'fade') : 'keep'); $('#ifv-sides').checked = !!fi.side_colors;
    if (fi.side_colors) { $('#ifv-c1').value = hex6(fi.side_colors[0], '#4d8ff0'); $('#ifv-c2').value = hex6(fi.side_colors[1], '#f2b33d'); }
    { const P = SC.planesOf(spec.clip); if (P && P.front !== null && P.back !== null) $('#ifv-clip').value = +(P.back - P.front).toFixed(1); }
    if (spec.focus_fog) { $('#ifv-fog').value = spec.focus_fog.strength; $('#ifv-fade').value = spec.focus_fog.fade || 'background'; }
    $('#ifv-depth').checked = !!(spec.depth_fog && spec.depth_fog.unit === 'a');
    bondTable($('#ifbondt'), f.bonds, b => { const c = atomsCentre([b.t1, b.t2]); if (c) command(`view center ${c.map(v => +v.toFixed(2)).join(',')}`).catch(() => {}); });
    // the residues with their labels (shown ones: the text as drawn, editable here; the box: shown or hidden)
    const rows = (f.residues || []).slice().sort((a, b) => a.side - b.side || (b.bsa || 0) - (a.bsa || 0));
    const shown = new Map(IFL.items(f, L).filter(x => !x.atom).map(x => [x.key, x])), ed = L.edits || {};
    $('#ifrest').innerHTML = `<table><thead><tr><th>Side</th><th>Residue</th><th title="buried surface area">BSA Å²</th>${on ? '<th title="the label: its text (empty: as made); the box: shown">Label</th>' : ''}</tr></thead><tbody>${
      rows.map((x, k) => { const it = shown.get(x.key), e = ed[x.key] || {};
        return `<tr tabindex="0" class="click" data-r="${k}"><td>${x.side}</td><td>${esc(x.key.replace(/:/g, ' '))}</td><td>${x.bsa}</td>${on ? `<td class="iflab">${it
          ? `<input type="checkbox" data-show="${k}" ${e.hidden ? '' : 'checked'} aria-label="label shown"><input data-t="${k}" value="${esc(e.text != null ? e.text : '')}" placeholder="${esc(it.auto)}" spellcheck="false" style="max-width:96px" aria-label="label text">`
          : '<span class="muted">–</span>'}</td>` : ''}</tr>`; }).join('')}</tbody></table>`;
    $('#ifrest').querySelectorAll('tr[data-r]').forEach(tr => tr.onclick = e => {
      if (e.target.closest('.iflab')) return;
      command(`view ${spec.objects.length > 1 ? '#' + (f.object + 1) : ''}${ifSpecOf(rows[+tr.dataset.r].key)}`).catch(() => {});
    });
    $('#ifrest').querySelectorAll('input[data-t]').forEach(inp => {
      inp.onkeydown = e => { if (e.key === 'Enter') inp.blur(); if (e.key === 'Escape') { inp.value = (ed[rows[+inp.dataset.t].key] || {}).text || ''; inp.blur(); } e.stopPropagation(); };
      inp.onchange = () => ifRun(`interface label ${ifSpecOf(rows[+inp.dataset.t].key)} text ${ifQuote(inp.value.trim())}`);
    });
    $('#ifrest').querySelectorAll('input[data-show]').forEach(cb => cb.onchange = () => ifRun(`interface label ${ifSpecOf(rows[+cb.dataset.show].key)} ${cb.checked ? 'show' : 'hide'}`));
  }
  // labels in the view: a click edits one's text in place (Enter keeps it, Esc leaves it), a drag moves it (its offset
  // from its atom kept in the scene); both through the command line
  (function ifLabelPointer() {
    const vp = $('#vp'); let drag = null, editor = null;
    const local = e => { const c = S.viewer && S.viewer.gl && S.viewer.gl.canvas; const r = (c || vp).getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const over = e => (applied && spec.interface && S.ifLabelAt ? S.ifLabelAt(...local(e)) : null);
    vp.addEventListener('pointerdown', e => {
      if (e.button !== 0 || editor) return;
      const key = over(e); if (!key) return;
      const [x, y] = local(e), b = S.ifLabelBoxes.find(q => q.key === key); if (!b) return;
      e.stopPropagation(); e.preventDefault();
      drag = {key, id: e.pointerId, x0: x, y0: y, b, moved: false, dx: 0, dy: 0};
      try { vp.setPointerCapture(e.pointerId); } catch (er) { /* synthetic */ }
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!drag) { if (applied && spec.interface && S.ifLabelBoxes.length) vp.classList.toggle('iflabhover', !!over(e)); return; }
      if (e.pointerId !== drag.id) return;
      e.stopPropagation();
      const [x, y] = local(e), b = drag.b;
      if (!drag.moved && Math.hypot(x - drag.x0, y - drag.y0) < 3) return;
      drag.moved = true;
      drag.dx = Math.round(b.x + b.w / 2 + x - drag.x0 - b.ax); drag.dy = Math.round(b.y + b.h / 2 + y - drag.y0 - b.ay);
      S.ifLabelMove({key: drag.key, dx: drag.dx, dy: drag.dy});
    }, true);
    const up = e => {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation();
      const d = drag; drag = null;
      if (d.moved) ifRun(`interface label ${ifSpecOf(d.key)} offset ${d.dx},${d.dy}`).then(() => S.ifLabelMove(null));
      else edit(d.key, d.b);
    };
    vp.addEventListener('pointerup', up, true); vp.addEventListener('pointercancel', up, true);
    vp.addEventListener('dblclick', e => { if (over(e) || editor) e.stopPropagation(); }, true);
    function edit(key, b) {
      const c = S.viewer && S.viewer.gl && S.viewer.gl.canvas; if (!c) return;
      const host = c.parentElement, L = ifLabels(), e0 = (L.edits || {})[key] || {};
      const it = IFL.items(resolved().interface, L).find(x => x.key === key);
      editor = document.createElement('input'); editor.className = 'iflabedit'; editor.spellcheck = false;
      editor.value = it ? it.text : ''; editor.placeholder = it ? it.auto : '';
      editor.style.cssText = `position:absolute;left:${b.x - 2}px;top:${b.y - 2}px;width:${Math.max(70, b.w + 30)}px;height:${b.h + 4}px;z-index:5;font:600 13px system-ui,sans-serif`;
      host.appendChild(editor); editor.focus(); editor.select();
      let done = false;
      const finish = keep => {
        if (done) return; done = true;
        const v = editor.value.trim(); editor.remove(); editor = null;
        if (keep && v !== (e0.text != null ? e0.text : (it ? it.auto : ''))) ifRun(`interface label ${ifSpecOf(key)} text ${ifQuote(v === (it && it.auto) ? '' : v)}`);
      };
      editor.onkeydown = ev => { ev.stopPropagation(); if (ev.key === 'Enter') finish(true); else if (ev.key === 'Escape') finish(false); };
      editor.onblur = () => finish(true);
    }
  })();
  // ---------------------------------------------------------------- lights (path traced) and fog
  // The scene's own lights over the key light (the dome above) and the rig's fill and rim: sun, point, spot and area, each
  // with its colour or temperature, intensity (1 = the default key light where it points) and softness. Path tracing draws
  // them; the interactive view shows their handles (drag one to move it) and lights the scene with the key light alone.
  // "Add at click" puts a light just off the surface clicked, facing it. Fog (both renderers): by depth, and about a focus
  // (a site stays sharp, its surroundings fade). Each change can be undone; all of it is in the spec.
  const LIGHT_KINDS = [['point', 'Point'], ['spot', 'Spot'], ['area', 'Area'], ['sun', 'Sun']];
  let lightSel = -1, armed = null;            // armed: 'light:<kind>' | 'focus' | 'fogcentre' - the next click in the view places it
  const LIGHT_DIST = 30;                      // A off the surface clicked (less when its handle would leave the view)
  function newLight(kind, at) {
    const L = {kind, on: true, intensity: kind === 'sun' ? 0.6 : 1, color: '#ffffff'};
    if (kind === 'sun') return Object.assign(L, {azimuth: -60, elevation: 35, angle: 3});
    const T = at ? at.position : (S.viewer && S.viewer.head ? S.aOfBox(S.viewer.state.ctr) : [0, 0, 0]);
    let n = at ? at.normal : null;
    if (!n) { const R = S.viewer.camera().rot; n = [R[6] + 0.5 * R[3], R[7] + 0.5 * R[4], R[8] + 0.5 * R[5]]; const l = Math.hypot(...n); n = n.map(x => x / l); }
    // its handle on the screen: the distance shortened until it is (a close view put 30 A beside the camera)
    let dd = LIGHT_DIST;
    const cam = S.viewer.camera(), b = S.viewer.gl.canvas.getBoundingClientRect(), rect = {x: 0, y: 0, w: b.width, h: b.height};
    for (let k = 0; k < 12; k++) {
      const q = window.CelerisV3Geom.project(cam, S.boxOfA(T.map((x, i) => x + n[i] * dd)), rect);
      if (q.front && q.x > 20 && q.y > 20 && q.x < rect.w - 20 && q.y < rect.h - 20) break;
      dd *= 0.8;
    }
    const P = T.map((x, i) => +(x + n[i] * Math.max(4, dd)).toFixed(2));
    Object.assign(L, {position: P, target: T.map(x => +x.toFixed(2))});
    if (kind === 'point') L.radius = 3;
    if (kind === 'spot') Object.assign(L, {radius: 2, cone: 40, blend: 0.3});
    if (kind === 'area') Object.assign(L, {shape: 'rect', size: [24, 24]});
    return L;
  }
  function lightsBox() {
    const box = $('#lightsbox'); if (!box) return;
    const L = spec.lights || [];
    if (lightSel >= L.length) lightSel = L.length - 1;
    const x = L[lightSel];
    const traced = eff().graphics.raytrace === 'progressive';
    box.innerHTML = `<details class="rg" data-g="Lights" open><summary>Scene lights <span class="rt" title="path tracing">RT</span></summary>
      <div class="note">${traced ? 'Path tracing draws these lights.' : 'Path tracing draws these lights; the interactive view shows their handles and lights the scene with the key light alone (turn path tracing on to see them).'}</div>
      ${rigRows()}
      <div class="stlights" role="listbox" aria-label="scene lights">${L.map((l, i) => `<div class="stlrow ${i === lightSel ? 'sel' : ''}" data-l="${i}" role="option" aria-selected="${i === lightSel}" tabindex="0">
        <input type="checkbox" data-lon="${i}" ${l.on !== false ? 'checked' : ''} aria-label="on" title="on / off">
        <span class="stlsw" style="background:${esc(l.temperature ? '#ffd9a8' : l.color || '#ffffff')}"></span><span class="stlname">${esc(l.name || l.kind + ' ' + (i + 1))}</span><span class="muted">${esc(l.kind)}</span>
        <button class="quiet" data-ldup="${i}" title="duplicate" aria-label="duplicate">⧉</button><button class="quiet" data-ldel="${i}" title="remove" aria-label="remove">×</button></div>`).join('') || '<div class="muted">None: the key light (above) and the rig light the scene.</div>'}</div>
      <div class="row"><select id="lkind" aria-label="kind of light">${LIGHT_KINDS.map(([k, t]) => `<option value="${k}">${t}</option>`).join('')}</select>
        <button id="ladd" title="add a light of this kind (a point, spot or area light in front of the view's centre)">Add</button>
        <button id="laddc" class="${armed && armed.startsWith('light:') ? 'on' : ''}" title="click a surface in the view: the light is put ${LIGHT_DIST} Å off it, facing it">Add at click</button></div>
      ${x ? lightEditor(x) : ''}
      </details>
      <details class="rg" data-g="Fog" open><summary>Fog and clipping</summary>${fogEditor()}${clipEditor()}</details>`;
    box.querySelectorAll('[data-l]').forEach(r => { r.onclick = e => { if (e.target.closest('button, input')) return; lightSel = +r.dataset.l; lightsBox(); syncHandles(); }; });
    // (each runs its command: light N on, light duplicate N, light delete N, light add ... - the log shows it)
    box.querySelectorAll('[data-lon]').forEach(c => { c.onchange = () => lightRun(`light ${+c.dataset.lon + 1} ${c.checked ? 'on' : 'off'}`); });
    // (the light chosen before the command: the panel is drawn during its change)
    box.querySelectorAll('[data-ldup]').forEach(b => { b.onclick = () => { const k = +b.dataset.ldup; lightSel = k + 1; lightRun(`light duplicate ${k + 1}`); }; });
    box.querySelectorAll('[data-ldel]').forEach(b => { b.onclick = () => { lightSel = Math.min(lightSel, (spec.lights || []).length - 2); lightRun(`light delete ${+b.dataset.ldel + 1}`); }; });
    wireRig();
    $('#ladd').onclick = () => addLight(newLight($('#lkind').value, null));
    $('#laddc').onclick = () => { const k = $('#lkind').value; if (k === 'sun') { $('#ladd').click(); return; } arm(armed === 'light:' + k ? null : 'light:' + k); };
    if (x) wireLightEditor(x);
    wireFog();
  }
  // the rig the lighting presets set (key: the dome above; fill and rim: path tracing), as the list's first rows - a
  // preset fills them, so the list shows every light of a scene and a scene of before draws as it did
  const RIG = [['key', 'Key light', 'the key light (its direction: the dome above; both renderers)', 1],
               ['rtFill', 'Fill light', 'the rig\'s fill: low on the other side (path tracing)', 1], ['rtRim', 'Rim light', 'the rig\'s rim: behind, above (path tracing)', 1]];
  function rigRows() {
    const g = eff().graphics;
    return `<div class="stlights">${RIG.map(([k, l, tip]) => { const v = g[k] ?? 1;
      return `<div class="stlrow" title="${esc(tip)}"><input type="checkbox" data-rigon="${k}" ${v > 0 ? 'checked' : ''} aria-label="${esc(l)} on"><span class="stlsw" style="background:#fff"></span>
        <span class="stlname">${esc(l)}</span><input type="range" data-rig="${k}" min="0" max="${k === 'key' ? 2 : 4}" step="0.05" value="${v}" style="width:80px" aria-label="${esc(l)} strength"><span class="muted" style="grid-column:span 2">${(+v).toFixed(2)}</span></div>`; }).join('')}</div>`;
  }
  function wireRig() {
    document.querySelectorAll('[data-rig]').forEach(x => {
      x.oninput = () => { editStart(); ctlSet({k: x.dataset.rig}, +x.value); applyEdit(true, false); x.nextElementSibling.textContent = (+x.value).toFixed(2); };
      x.onchange = () => panelRun(ctlLine({k: x.dataset.rig}, +x.value), {quiet: true, from: editFrom});
    });
    document.querySelectorAll('[data-rigon]').forEach(x => x.onchange = () => panelRun(ctlLine({k: x.dataset.rigon}, x.checked ? 1 : 0), {quiet: true}));
  }
  function lightEditor(l) {
    const num = (id, v, lo, hi, st, unit, tip) => `<div class="g"><label for="${id}" title="${esc(tip || '')}">${esc(unit[0])}</label><input type="range" id="${id}" min="${lo}" max="${hi}" step="${st}" value="${v}"><output id="${id}v">${(+v).toFixed(st < 1 ? 2 : 0)}${unit[1] || ''}</output></div>`;
    const temp = l.temperature != null;
    let own = '';
    if (l.kind === 'sun') own = num('laz', l.azimuth ?? -60, -180, 180, 1, ['direction', '°'], 'around the view (0 = from the viewer)') + num('lel', l.elevation ?? 35, -90, 90, 1, ['height', '°'])
      + num('lang', l.angle ?? 3, 0, 20, 0.5, ['size', '°'], 'the sun\'s disc: larger, softer shadows');
    else {
      const d = Math.hypot(...l.position.map((v, i) => v - l.target[i]));
      own = num('ldist', d.toFixed(1), 0, 300, 0.5, ['distance', ' Å'], 'from what it lights (its target), along the same line; 0: at it (its brightness then holds 4 Å from it)');
      if (l.kind !== 'area') own += num('lrad', l.radius ?? 2, 0, 50, 0.5, ['size', ' Å'], 'the light\'s ball: larger, softer shadows');
      if (l.kind === 'spot') own += num('lcone', l.cone ?? 40, 1, 90, 1, ['cone', '°'], 'the beam\'s opening angle') + num('lblend', l.blend ?? 0.3, 0, 1, 0.05, ['edge', ''], 'the beam edge\'s softness');
      if (l.kind === 'area') own += `<div class="g"><label for="lshape">shape</label><select id="lshape"><option value="rect" ${l.shape !== 'disk' ? 'selected' : ''}>rectangle</option><option value="disk" ${l.shape === 'disk' ? 'selected' : ''}>disc</option></select></div>`
        + num('lw', (l.size || [24, 24])[0], 1, 300, 1, ['width', ' Å']) + num('lh', (l.size || [24, 24])[1], 1, 300, 1, ['height', ' Å']);
      own += `<div class="row"><button id="laim" title="point it at the centre of the view">Aim at the centre</button><button id="lplace" class="${armed === 'move' ? 'on' : ''}" title="click a surface: the light moves there (off it, facing it)">Place at click</button></div>
        <div class="note">At ${l.position.map(v => v.toFixed(1)).join(', ')} Å, lighting ${l.target.map(v => v.toFixed(1)).join(', ')} Å. Drag its handle in the view to move it.</div>`;
    }
    return `<div class="card stlight"><div class="row"><label for="lname">Name</label><input id="lname" value="${esc(l.name || '')}" placeholder="${esc(l.kind + ' ' + (lightSel + 1))}"></div>
      <div class="row"><label for="lcol">Colour</label><input type="color" id="lcol" value="${esc(hex6(l.color, '#ffffff'))}" ${temp ? 'class="unset" title="by temperature now: a colour picked replaces it"' : ''}>
        <label class="muted" style="min-width:0"><input type="checkbox" id="ltemp" ${temp ? 'checked' : ''}> by temperature</label>
        <input type="number" id="lk" min="1000" max="12000" step="100" value="${l.temperature ?? 5500}" style="width:72px;flex:none" ${temp ? '' : 'hidden'} aria-label="temperature (K)"><span class="muted" ${temp ? '' : 'hidden'}>K</span></div>
      ${num('lint', l.intensity ?? 1, 0, 10, 0.05, ['intensity', '×'], '1 = as bright where it points as the default key light')}
      ${own}</div>`;
  }
  // a change to a light: the viewer's lights at once (S.regraph: no server, the samples start again), one undo step
  function lightChange(fn, what, live = false) {
    editStart();                                    // (a drag's first input: the scene before it; its change pushes the step)
    spec.lights = clone(spec.lights || []);
    fn(spec);
    if (!spec.lights.length) delete spec.lights;
    S.regraph(clone(spec));
    if (!live) { editEnd(); lightsBox(); }
    syncHandles();
    return what;
  }
  // a light's change through the command line (light N ...: the log shows it), quiet (the lights only: no restyle);
  // from: a slider's or a handle's drag - its live preview set back first, one undo step
  const lightRun = (line, from = null) => panelRun(line, {quiet: true, from});
  const q3 = v => v.map(x => +(+x).toFixed(2)).join(',');
  const quoted = t => `"${String(t).replace(/"/g, "'")}"`;
  // a new light (newLight: in front of the view, or off a surface clicked) as the command that adds it where it is
  function addLight(L) {
    const line = L.kind === 'sun' ? 'light add sun' : `light add ${L.kind} position ${L.position.join(',')} target ${L.target.join(',')}`;
    lightSel = (spec.lights || []).length;          // (the new one, chosen before the change draws the panel)
    return lightRun(line).then(() => { lightSel = Math.min(lightSel, (spec.lights || []).length - 1); lightsBox(); syncHandles(); });
  }
  function wireLightEditor(l) {
    const k = lightSel, N = k + 1, set = (fn, live) => lightChange(sp => fn(sp.lights[k]), 'light', live);
    // a slider previews live (set), its end runs light N <field> <value> (line(v))
    const rng = (id, fn, line) => { const el = $('#' + id); if (!el) return; el.oninput = () => { $('#' + id + 'v').textContent = (+el.value).toFixed(+el.step < 1 ? 2 : 0) + ($('#' + id + 'v').textContent.replace(/^[-\d.]+/, '')); set(x => fn(x, +el.value), true); };
      el.onchange = () => lightRun(`light ${N} ${line(+el.value)}`, editFrom); };
    $('#lname').onchange = e => lightRun(`light ${N} name ${quoted(e.target.value.trim().slice(0, 40))}`);
    $('#lcol').onchange = e => lightRun(`light ${N} color ${e.target.value}`);
    $('#ltemp').onchange = e => lightRun(`light ${N} temperature ${e.target.checked ? +$('#lk').value || 5500 : 'off'}`);
    $('#lk').onchange = e => { const v = +e.target.value; if (v >= 1000 && v <= 12000) lightRun(`light ${N} temperature ${v}`); };
    rng('lint', (x, v) => { x.intensity = v; }, v => `intensity ${v}`);
    rng('laz', (x, v) => { x.azimuth = v; }, v => `azimuth ${v}`); rng('lel', (x, v) => { x.elevation = v; }, v => `elevation ${v}`); rng('lang', (x, v) => { x.angle = v; }, v => `angle ${v}`);
    rng('lrad', (x, v) => { x.radius = v; }, v => `radius ${v}`); rng('lcone', (x, v) => { x.cone = v; }, v => `cone ${v}`); rng('lblend', (x, v) => { x.blend = v; }, v => `blend ${v}`);
    rng('lw', (x, v) => { x.size = [v, (x.size || [24, 24])[1]]; }, v => `size ${v},${(l.size || [24, 24])[1]}`);
    rng('lh', (x, v) => { x.size = [(x.size || [24, 24])[0], v]; }, v => `size ${(l.size || [24, 24])[0]},${v}`);
    rng('ldist', (x, v) => {                       // (a light at its target - distance 0 - keeps a direction to move out along: the view's)
      let d = x.position.map((p, i) => p - x.target[i]), n = Math.hypot(...d);
      if (n < 1e-6) { const R = S.viewer.camera().rot; d = [R[6], R[7], R[8]]; n = Math.hypot(...d) || 1; }
      x.position = x.target.map((t, i) => +(t + d[i] / n * Math.max(0, v)).toFixed(2)); }, v => `distance ${v}`);
    if ($('#lshape')) $('#lshape').onchange = e => lightRun(`light ${N} shape ${e.target.value}`);
    if ($('#laim')) $('#laim').onclick = () => lightRun(`light ${N} target ${q3(S.aOfBox(S.viewer.state.ctr))}`);
    if ($('#lplace')) $('#lplace').onclick = () => arm(armed === 'move' ? null : 'move');
  }
  // fog
  function fogEditor() {
    const df = spec.depth_fog, ff = spec.focus_fog;
    const num = (id, v, lo, hi, st, lab, u = '', tip = '') => `<div class="g"><label for="${id}" title="${esc(tip)}">${esc(lab)}</label><input type="range" id="${id}" min="${lo}" max="${hi}" step="${st}" value="${v}"><output id="${id}v">${(+v).toFixed(st < 1 ? 2 : 0)}${u}</output></div>`;
    const sel = (id, opts, v) => `<select id="${id}">${opts.map(([a, b]) => `<option value="${a}" ${a === v ? 'selected' : ''}>${esc(b)}</option>`).join('')}</select>`;
    return `<div class="note">Both renderers draw the fog the same way, from the picture's depth (no extra noise when path traced).</div>
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="dfon" ${df ? 'checked' : ''}> Depth fog</label></div>
      ${df ? num('dfs', df.unit === 'a' ? df.start : df.start, df.unit === 'a' ? -300 : -1, df.unit === 'a' ? 300 : 1, df.unit === 'a' ? 1 : 0.02, 'starts', df.unit === 'a' ? ' Å' : '', 'where it begins: behind (+) or in front of (-) the centre of rotation, as a share of the scene\'s radius')
        + num('dfe', df.end, df.unit === 'a' ? -300 : -1, df.unit === 'a' ? 300 : 1, df.unit === 'a' ? 1 : 0.02, 'complete', df.unit === 'a' ? ' Å' : '', 'where it reaches its density')
        + num('dfd', df.density, 0, 1, 0.02, 'density', '', 'how much it hides at its end')
        + `<div class="g"><label for="dff">falloff</label>${sel('dff', [['linear', 'linear'], ['smooth', 'smooth'], ['exp', 'exponential']], df.falloff)}</div>
        <div class="g"><label for="dfu">units</label>${sel('dfu', [['fraction', 'share of the scene'], ['a', 'Å']], df.unit)}</div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="dfcon" ${df.color ? 'checked' : ''}> own colour</label><input type="color" id="dfc" value="${esc(hex6(df.color, '#ffffff'))}" ${df.color ? '' : 'class="unset"'} aria-label="depth fog colour"></div>` : ''}
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="ffon" ${ff ? 'checked' : ''}> Focus fog</label>
        <button id="ffsel" title="the residues selected (Selection tab) are the focus">on the selection</button>${spec.interface ? '<button id="ffif" title="the chosen interface\'s residues are the focus (fog focus interface)">on the interface</button>' : ''}<button id="ffclk" class="${armed === 'fogcentre' ? 'on' : ''}" title="click a point in the view: the focus">at a click</button></div>
      ${ff ? `<div class="note">Focus: ${ff.select ? esc(ff.select) : ff.center ? ff.center.map(v => v.toFixed(1)).join(', ') + ' Å' : '–'}</div>`
        + num('ffr', ff.radius, 0, 100, 0.5, 'radius', ' Å', 'sharp within this distance of the focus')
        + num('ffs', ff.softness, 0.5, 100, 0.5, 'softness', ' Å', 'the width of the fade')
        + num('ffk', ff.strength, 0, 1, 0.02, 'strength', '', 'how far the fade goes')
        + `<div class="g"><label for="fff">fade to</label>${sel('fff', [['background', 'the background'], ['desaturate', 'grey (desaturated)'], ['transparent', 'transparency']], ff.fade)}</div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="ffcon" ${ff.color ? 'checked' : ''}> own colour</label><input type="color" id="ffc" value="${esc(hex6(ff.color, '#ffffff'))}" ${ff.color ? '' : 'class="unset"'} aria-label="focus fog colour"></div>` : ''}`;
  }
  // the clip of the view (spec clip): front and back planes (`clip front d | off`, `clip back d | off`; a slab is both:
  // `clip slab thickness t depth d`; `clip around <spec> [pad p]`) or a section (`clip section thickness t depth d`), `clip
  // off` - the one clipping: the Interfaces tab's slab / focus, the wheel (Shift: front, Ctrl / Alt + Shift: back) run the
  // same commands. Sliders preview at once (S.liveClip: no undo step) and run their command when let go
  const CLIP_GAP = 1;
  const clipExt = () => (applied && S && S.clipExtent ? S.clipExtent(null) : null);   // (the drawn atoms' depth extent along the view)
  // (the value of one plane kept clear of the other's: the front at least CLIP_GAP in front of the back)
  const clipFit = (k, v, P) => k === 'front' ? (P.back !== null ? Math.min(v, P.back - CLIP_GAP) : v) : (P.front !== null ? Math.max(v, P.front + CLIP_GAP) : v);
  // (rounded to 1 / q A, still clear of the other plane: a rounding up past the gap would be refused by the command)
  const clipRound = (k, v, P, q = 10) => {
    const r = Math.round(clipFit(k, v, P) * q) / q;
    if (k === 'front' && P.back !== null && r > P.back - CLIP_GAP) return Math.floor((P.back - CLIP_GAP) * q + 1e-9) / q;
    if (k === 'back' && P.front !== null && r < P.front + CLIP_GAP) return Math.ceil((P.front + CLIP_GAP) * q - 1e-9) / q;
    return r;
  };
  // Shift + wheel in the view: the front plane; Ctrl / Cmd / Alt + Shift + wheel: the back one (the wheel alone zooms,
  // as before; a plane off starts at the drawn atoms' near / far side). 1 Å a notch (100 px), the wheel turned down (toward
  // you) moves the plane away from you, into the screen; previewed at once and ONE `clip front d` / `clip back d` when the wheel
  // rests (350 ms): logged, one undo step. A section takes no wheel (the view zooms)
  const clipWheelKey = e => e.shiftKey ? ((e.ctrlKey || e.metaKey || e.altKey) ? 'back' : 'front') : null;
  let cwheel = null;
  function clipWheel() {
    const host = $('#vp'); if (!host) return;
    host.addEventListener('wheel', e => {
      const k = clipWheelKey(e);
      if (!k || !(e.target && e.target.tagName === 'CANVAS') || !applied || !S.liveClip || !S.model || (spec.clip && spec.clip.mode === 'section')) return;
      e.preventDefault(); e.stopPropagation();
      // (the other plane's burst ended by a change of keys: its value stands for that plane until its command lands)
      const prev = cwheel && cwheel.k !== k ? Object.assign({}, cwheel.P, {[cwheel.k]: clipRound(cwheel.k, cwheel.v, cwheel.P)}) : null;
      if (prev) clipWheelEnd();
      if (!cwheel) {
        const P = prev || SC.planesOf(spec.clip) || {front: null, back: null}, E = clipExt();
        cwheel = {k, P, v: P[k] !== null ? P[k] : E ? (k === 'front' ? E.front : E.back) : 0, t: 0};
      }
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
      cwheel.v = clipFit(k, cwheel.v + (e.deltaY || e.deltaX) * unit / 100, cwheel.P);
      const Q = Object.assign({}, cwheel.P, {[k]: cwheel.v});
      S.liveClip({mode: 'planes', front_a: Q.front, back_a: Q.back}); clipGauge(Q);
      clearTimeout(cwheel.t); cwheel.t = setTimeout(clipWheelEnd, 350);
    }, {capture: true, passive: false});
  }
  function clipWheelEnd() {
    const c = cwheel; cwheel = null; if (!c) return;
    clearTimeout(c.t); clipGauge(null);
    const v = clipRound(c.k, c.v, c.P);
    if (v === c.P[c.k]) { S.liveClip(spec.clip || null); return; }
    command(`clip ${c.k} ${v}`).catch(() => S.liveClip(spec.clip || null));
  }
  function clipRange() {                           // (the sliders' range: the drawn atoms' extent along the view now, 10 A past it)
    const E = clipExt(), P = SC.planesOf(spec.clip) || {};
    let lo = E ? E.front - 10 : -60, hi = E ? E.back + 10 : 60;
    for (const v of [P.front, P.back]) if (v !== null && v !== undefined) { lo = Math.min(lo, v - 5); hi = Math.max(hi, v + 5); }
    return {lo: Math.floor(lo), hi: Math.ceil(hi), E};
  }
  function clipEditor() {
    const c = spec.clip, sec = !!(c && c.mode === 'section'), P = SC.planesOf(c) || {front: null, back: null}, R = clipRange();
    const sel = (id, opts, v) => `<select id="${id}">${opts.map(([a, b]) => `<option value="${a}" ${a === v ? 'selected' : ''}>${esc(b)}</option>`).join('')}</select>`;
    const plane = (k, lab, tip) => { const v = P[k], on = v !== null; return `<div class="row clrow"><label class="muted" style="min-width:0" title="${esc(tip)}"><input type="checkbox" id="cl${k[0]}on" ${on ? 'checked' : ''}> ${lab}</label>`
      + `<input type="range" id="cl${k[0]}" min="${R.lo}" max="${R.hi}" step="0.5" value="${on ? v : (k === 'front' ? R.lo : R.hi)}" ${on ? '' : 'disabled'} aria-label="${lab} plane, Å from the centre of rotation" title="${esc(tip)}">`
      + `<input type="number" id="cl${k[0]}n" min="-10000" max="10000" step="0.5" value="${on ? v : ''}" placeholder="off" style="max-width:64px;min-width:52px" aria-label="${lab} plane, Å"><span class="muted">Å</span></div>`; };
    return `<div class="g"><label for="clm" title="front and back planes of the view (only what lies between them is drawn, picked and traced), or the map's plane in greys with the model cut on it (section)">clip</label>${sel('clm', [['off', 'off'], ['planes', 'front / back planes'], ['section', 'section']], sec ? 'section' : (P.front !== null || P.back !== null) ? 'planes' : 'off')}</div>`
      + (sec ? `<div class="g"><label for="clt" title="the section's thickness, Å">thickness Å</label><input type="number" id="clt" min="1" max="5000" step="1" value="${c.thick_a}"></div>
        <div class="g"><label for="cld" title="the section's plane: Å from the centre of rotation, positive toward the viewer">depth Å</label><input type="number" id="cld" min="-5000" max="5000" step="0.5" value="${c.depth_a}"></div>`
      : plane('front', 'Front', 'removes what lies in front of this plane; Å from the centre of rotation along the view, negative toward you (Shift + wheel in the view)')
        + plane('back', 'Back', 'removes what lies behind this plane; Å from the centre of rotation along the view (Ctrl + Shift + wheel in the view)')
        + `<div class="row"><button id="clsel" title="front and back at the selected residues' extent along the view, 2 Å outside it (clip around sel pad 2)">around the selection</button>${spec.interface ? '<button id="clif" title="front and back at the interface residues\' extent along the view, 3 Å outside it (clip around interface pad 3)">around the interface</button>' : ''}</div>
        <div class="row"><label for="clt" class="muted" style="min-width:0" title="both planes: a slab this thick about its middle (clip slab thickness t depth d)">slab Å</label><input type="number" id="clt" min="1" max="5000" step="1" value="${P.front !== null && P.back !== null ? +(P.back - P.front).toFixed(2) : 20}" style="max-width:56px;min-width:48px" aria-label="slab thickness, Å">
          <label for="cld" class="muted" style="min-width:0" title="the slab's middle: Å from the centre of rotation, positive toward you">at</label><input type="number" id="cld" min="-5000" max="5000" step="0.5" value="${P.front !== null && P.back !== null ? +(-(P.front + P.back) / 2).toFixed(2) : 0}" style="max-width:56px;min-width:48px" aria-label="slab middle, Å toward you"><button id="clslab">Slab</button></div>`);
  }
  function wireClip() {
    const run = line => command(line).catch(() => {});
    $('#clm').onchange = e => { const m = e.target.value;
      run(m === 'off' ? 'clip off' : m === 'section' ? 'clip section thickness 4 depth 0' : 'clip front -10 back 10'); };
    if (spec.clip && spec.clip.mode === 'section') {
      for (const id of ['#clt', '#cld']) $(id).onchange = () => run(`clip section thickness ${Math.max(1, +$('#clt').value || 4)} depth ${+$('#cld').value || 0}`);
      return;
    }
    const P0 = () => SC.planesOf(spec.clip) || {front: null, back: null}, fit = clipFit;
    for (const k of ['front', 'back']) {
      const c = k[0], sl = $(`#cl${c}`), nb = $(`#cl${c}n`), on = $(`#cl${c}on`);
      const line = v => `clip ${k} ${v === null ? 'off' : +(+v).toFixed(2)}`;
      on.onchange = () => {
        const P = P0(), R = clipRange();
        if (!on.checked) { run(line(null)); return; }
        // (turned on: at the drawn atoms' near (front) / far (back) side - nothing cut yet - or 20 A from the other plane)
        const other = k === 'front' ? P.back : P.front;
        let v = other !== null ? other + (k === 'front' ? -20 : 20) : R.E ? (k === 'front' ? R.E.front : R.E.back) : 0;
        run(line(clipRound(k, v, P)));
      };
      sl.onpointerdown = () => { const R = clipRange(); sl.min = R.lo; sl.max = R.hi; };
      sl.oninput = () => { const P = P0(), v = fit(k, +sl.value, P); nb.value = v; const Q = Object.assign({}, P, {[k]: v});
        S.liveClip({mode: 'planes', front_a: Q.front, back_a: Q.back}); clipGauge(Q); };
      sl.onchange = () => { const P = P0(), v = clipRound(k, +sl.value, P, 100); clipGauge(null); if (v === P[k]) { S.liveClip(spec.clip || null); return; } run(line(v)); };
      nb.onchange = () => { const t = nb.value.trim(); run(line(t === '' || /^off$/i.test(t) ? null : +t)); };
    }
    $('#clsel').onclick = () => { const t = selText(); if (!t) { status('Select residues first (click them in the view).', true); return; } run(`clip around ${specFor(t) || 'sel'} pad 2`); };
    if ($('#clif')) $('#clif').onclick = () => run('clip around interface pad 3');
    $('#clslab').onclick = () => run(`clip slab thickness ${Math.max(1, +$('#clt').value || 20)} depth ${+$('#cld').value || 0}`);
  }
  // the depth gauge (while a plane moves): the view's axis from the eye (left) to behind (right), the drawn atoms' extent
  // along it, the centre of rotation, the planes and what they keep. P: {front, back} (null: hidden soon)
  let gaugeT = 0;
  function clipGauge(P) {
    const host = $('#vp'); if (!host) return;
    let cv = $('#clgauge');
    if (!P) { clearTimeout(gaugeT); gaugeT = setTimeout(() => { if (cv) cv.hidden = true; }, 900); return; }
    clearTimeout(gaugeT);
    if (!cv) { cv = document.createElement('canvas'); cv.id = 'clgauge'; cv.setAttribute('aria-hidden', 'true'); host.appendChild(cv); }
    const E = clipExt(), dpr = window.devicePixelRatio || 1, W = 240, H = 46;
    cv.hidden = false; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    const g = cv.getContext('2d'); g.scale(dpr, dpr);
    const css = getComputedStyle(document.documentElement), col = (n, f) => (css.getPropertyValue(n) || '').trim() || f;
    const fg = col('--ink', '#e8eef5'), mute = col('--ink3', '#8a919e'), acc = col('--data', '#4d8ff0'), bg = col('--glass', 'rgba(20,22,27,.85)');
    const vals = [0, ...(E ? [E.front, E.back] : []), ...[P.front, P.back].filter(v => v !== null)];
    const lo = Math.min(...vals) - 4, hi = Math.max(...vals) + 4, x = v => 10 + (v - lo) / (hi - lo) * (W - 20), y0 = 16, y1 = 30;
    g.fillStyle = bg; g.fillRect(0, 0, W, H);
    if (E) { g.fillStyle = mute; g.globalAlpha = 0.45; g.fillRect(x(E.front), y0, Math.max(1, x(E.back) - x(E.front)), y1 - y0); g.globalAlpha = 1; }
    const kf = P.front !== null ? x(P.front) : 4, kb = P.back !== null ? x(P.back) : W - 4;
    g.fillStyle = acc; g.globalAlpha = 0.35; g.fillRect(kf, y0, Math.max(1, kb - kf), y1 - y0); g.globalAlpha = 1;
    g.strokeStyle = fg; g.lineWidth = 1; g.beginPath(); g.moveTo(x(0), y0 - 3); g.lineTo(x(0), y1 + 3); g.stroke();
    g.font = '10px system-ui, sans-serif'; g.textBaseline = 'top'; g.fillStyle = fg;
    g.textAlign = 'left'; g.fillText('eye', 2, 2); g.textAlign = 'right'; g.fillText('behind', W - 2, 2); g.textAlign = 'center'; g.fillText('centre', x(0), 2);
    g.strokeStyle = acc; g.lineWidth = 2; g.fillStyle = fg;
    for (const [v, t] of [[P.front, 'front'], [P.back, 'back']]) if (v !== null) {
      g.beginPath(); g.moveTo(x(v), y0 - 2); g.lineTo(x(v), y1 + 2); g.stroke();
      g.textAlign = t === 'front' ? 'right' : 'left'; g.fillText(`${t} ${(+v).toFixed(1)} Å`, Math.min(W - 2, Math.max(2, x(v) + (t === 'front' ? -3 : 3))), y1 + 3);
    }
  }
  function fogChange(fn, live = false) {
    editStart();
    fn(spec);
    S.regraph(clone(spec));
    if (!live) { editEnd(); lightsBox(); }
  }
  function wireFog() {
    // each change runs its command (fog depth ..., fog focus ..., fog off ...: the log shows it); sliders preview live
    const fogRun = (line, from = null) => panelRun(line, {quiet: true, from});
    const rng = (id, key, fogKey) => { const el = $('#' + id); if (!el) return;
      el.oninput = () => { $('#' + id + 'v').textContent = (+el.value).toFixed(+el.step < 1 ? 2 : 0); fogChange(sp => { sp[fogKey] = Object.assign({}, sp[fogKey], {[key]: +el.value}); }, true); };
      el.onchange = () => {
        const v = +el.value;
        if (fogKey === 'focus_fog') { fogRun(`fog focus ${key} ${v}`, editFrom); return; }
        // (the depth fog's end kept past its start: start and end as they come out)
        const f = Object.assign({}, spec.depth_fog, {[key]: v}); if (f.end <= f.start) f.end = f.start + (f.unit === 'a' ? 1 : 0.02);
        const fixEnd = (spec.depth_fog || {}).end !== f.end;   // (the panel kept the end past the start for any slider)
        fogRun(key === 'density' ? `fog depth density ${v}${fixEnd ? ` end ${f.end}` : ''}` : `fog depth start ${f.start} end ${f.end}`, editFrom);
      }; };
    $('#dfon').onchange = e => fogRun(e.target.checked ? 'fog depth' : 'fog off depth');
    rng('dfs', 'start', 'depth_fog'); rng('dfe', 'end', 'depth_fog'); rng('dfd', 'density', 'depth_fog');
    if ($('#dff')) $('#dff').onchange = e => fogRun(`fog depth falloff ${e.target.value}`);
    if ($('#dfu')) $('#dfu').onchange = e => fogRun(`fog depth unit ${e.target.value === 'a' ? 'A' : 'fraction'}`);
    if ($('#dfcon')) $('#dfcon').onchange = e => fogRun(`fog depth color ${e.target.checked ? $('#dfc').value : 'none'}`);
    if ($('#dfc')) $('#dfc').onchange = e => fogRun(`fog depth color ${e.target.value}`);
    $('#ffon').onchange = e => { if (!e.target.checked) fogRun('fog off focus'); else if (selText()) $('#ffsel').click(); else arm('fogcentre'); };
    $('#ffsel').onclick = () => { const t = selText(); if (!t) { status('Select residues first (click them in the view), or put the focus at a click.', true); return; }
      fogRun(`fog focus ${specFor(t) || 'sel'}`); };
    $('#ffclk').onclick = () => arm(armed === 'fogcentre' ? null : 'fogcentre');
    if ($('#ffif')) $('#ffif').onclick = () => fogRun('fog focus interface');
    wireClip();
    rng('ffr', 'radius', 'focus_fog'); rng('ffs', 'softness', 'focus_fog'); rng('ffk', 'strength', 'focus_fog');
    if ($('#fff')) $('#fff').onchange = e => fogRun(`fog focus fade ${e.target.value}`);
    if ($('#ffcon')) $('#ffcon').onchange = e => fogRun(`fog focus color ${e.target.checked ? $('#ffc').value : 'none'}`);
    if ($('#ffc')) $('#ffc').onchange = e => fogRun(`fog focus color ${e.target.value}`);
  }
  // the next click in the view places something (a light, the focus of the fog or of the lens); Escape stops
  function arm(what) {
    armed = what;
    $('#vp').classList.toggle('arming', !!armed);
    if (armed) status(armed === 'focus' ? 'Click the point to focus on.' : armed === 'fogcentre' ? 'Click the point the fog keeps sharp.' : armed === 'move' ? 'Click a surface: the light moves off it, facing it.' : 'Click a surface: the light goes there, facing it.');
    lightsBox(); syncHandles();
  }
  function syncHandles() {
    const show = !!(spec.lights && spec.lights.length) && !$('#gfx').hidden;
    S.handles = {on: show, sel: lightSel};
  }
  // clicks and drags in the view for the lights (capture phase: before the viewer turns the view)
  let drag = null;
  function lightPointer() {
    const vp = $('#vp');
    vp.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      if (armed) {
        e.stopPropagation(); e.preventDefault();
        const what = armed, at = S.surfaceAt(e.clientX, e.clientY);
        if (!at) { status('Nothing there: click on a surface.', true); return; }
        armed = null; vp.classList.remove('arming');
        // (each runs its command: light add ... position ... target ..., light N target ... position ..., fog focus center ...)
        if (what.startsWith('light:')) addLight(newLight(what.slice(6), at));
        else if (what === 'move') { const l = spec.lights[lightSel], d = Math.hypot(...l.position.map((v, i) => v - l.target[i])) || LIGHT_DIST;
          lightRun(`light ${lightSel + 1} target ${at.position.join(',')} position ${at.position.map((v, i) => +(v + at.normal[i] * d).toFixed(2)).join(',')}`); }
        else if (what === 'fogcentre') panelRun(`fog focus center ${at.position.join(',')}`, {quiet: true});
        else if (what === 'focus') {
          const cam = S.viewer.camera(), R = cam.rot, eye = [0, 1, 2].map(i => cam.ctr[i] - R[i] * cam.pan[0] - R[3 + i] * cam.pan[1] + R[6 + i] * cam.dist);
          // (its depth along the view: both renderers focus on a plane across the view - the distance to the point was
          // deeper than the plane for a point off the picture's centre)
          const t = -[0, 1, 2].reduce((s, i) => s + (at.box[i] - eye[i]) * R[6 + i], 0);
          // the clicked point's distance from the focus point as focusA (Å) - the value the Camera group's 'focus offset Å'
          // shows and sets - and an older look's box-unit focus cleared: the renderer adds the two, so a click left the
          // slider's offset on top of it and the slider moved a clicked focus (the click and the camera's
          // depth of field would not work together)
          const a = S.viewer.legacyFocusA ? S.viewer.legacyFocusA(t - cam.dist, 0) : null;
          if (a != null) panelRun(`graphics focusA ${+a.toFixed(1)}${eff().graphics.focus ? ' focus 0' : ''}${eff().graphics.dof > 0 ? '' : ' dof 0.3'}`, {quiet: true});
        }
        status(''); return;
      }
      const k = S.handles.on ? S.lightAt(e.clientX, e.clientY) : -1;
      if (k < 0) return;
      e.stopPropagation(); e.preventDefault();
      lightSel = k; editStart(); drag = {k, id: e.pointerId}; vp.setPointerCapture(e.pointerId); lightsBox();
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation();
      const l = spec.lights[drag.k], b = vp.querySelector('canvas').getBoundingClientRect();
      const cam = S.viewer.camera(), R = cam.rot, W = b.width, H = b.height, u = (e.clientX - b.left) / W * 2 - 1, v = 1 - (e.clientY - b.top) / H * 2;
      if (l.kind === 'sun') {
        const x = Math.max(-0.99, Math.min(0.99, u * W / Math.min(W, H) / 0.84)), y = Math.max(-0.99, Math.min(0.99, v * H / Math.min(W, H) / 0.84));
        const el = Math.asin(y), az = Math.asin(Math.max(-1, Math.min(1, x / Math.max(Math.cos(el), 1e-3))));
        lightChange(sp => { Object.assign(sp.lights[drag.k], {azimuth: +(az * 180 / Math.PI).toFixed(1), elevation: +(el * 180 / Math.PI).toFixed(1)}); }, 'light', true);
        return;
      }
      // the handle moves in the screen's plane at its own depth
      const P = S.boxOfA(l.position), eye = [0, 1, 2].map(i => cam.ctr[i] - R[i] * cam.pan[0] - R[3 + i] * cam.pan[1] + R[6 + i] * cam.dist);
      const d = P.map((x, i) => x - eye[i]), z = -(R[6] * d[0] + R[7] * d[1] + R[8] * d[2]);
      if (!(z > 1e-4)) return;
      const F = cam.focal || 1.8, a = W / Math.max(H, 1), cx = u * a * z / F, cy = v * z / F;
      const Pn = [0, 1, 2].map(i => eye[i] + R[i] * cx + R[3 + i] * cy - R[6 + i] * z);
      lightChange(sp => { sp.lights[drag.k].position = S.aOfBox(Pn).map(x => +x.toFixed(2)); }, 'light', true);
    }, true);
    // a handle's drag ends in the command that puts the light there (light N position x,y,z; a sun: azimuth, elevation)
    const end = e => {
      if (!drag || e.pointerId !== drag.id) return; e.stopPropagation();
      const k = drag.k, l = spec.lights[k]; drag = null;
      lightRun(l.kind === 'sun' ? `light ${k + 1} azimuth ${l.azimuth} elevation ${l.elevation}` : `light ${k + 1} position ${l.position.join(',')}`, editFrom).then(() => lightsBox());
    };
    vp.addEventListener('pointerup', end, true); vp.addEventListener('pointercancel', end, true);
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && armed) { arm(null); status(''); } });
  }
  // the chosen interface's geometry: its residues' atoms (box units), their centre, each side's centre, the reach (A: 95 %
  // of its atoms within it of the centre) and the centre in A - for the view, the slab and the fog
  function ifGeom() {
    const f = resolved() && resolved().interface, T = S.trace;
    if (!f || !T || !S.viewer || !S.viewer.head) return null;
    const want = new Set((f.residues || []).map(x => S.residueIndex(f.object, x.key)).filter(r => r != null));
    const at = []; for (let i = 0; i < T.n_atoms; i++) if (want.has(T.res[i])) at.push(i);
    if (!at.length) return null;
    const hd = S.viewer.head, vb = window.CelerisModelGeom.voxToBox(hd), box = i => [0, 1, 2].map(a => T.xyz[3 * i + a] * vb.s[a] + vb.o[a]);
    const pts = at.map(box), c = [0, 1, 2].map(a => pts.reduce((s0, p) => s0 + p[a], 0) / pts.length);
    const perA = vb.s[0] / (hd.apix_file || 1);
    const sideOf = new Map((f.residues || []).map(x => [S.residueIndex(f.object, x.key), x.side]));
    const cs = [1, 2].map(sd => { const q = at.filter(i => sideOf.get(T.res[i]) === sd).map(box); return q.length ? [0, 1, 2].map(a2 => q.reduce((s0, p) => s0 + p[a2], 0) / q.length) : null; });
    const dA = pts.map(p => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) / perA).sort((x, y) => x - y), reach = dA[Math.floor(0.95 * (dA.length - 1))];
    return {f, at, pts, c, cs, perA, reach, center: S.aOfBox(c)};
  }
  // the view turned so the interface is seen edge-on (the line between the two sides' centres across the screen, side 1
  // left) or face-on (looking along that line), keeping the view's direction as far as that allows
  function ifOrient(G, mode) {
    if (!G.cs[0] || !G.cs[1]) return false;
    const unit = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); }, dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const ax = unit(G.cs[1].map((x, i) => x - G.cs[0][i])), R0 = S.viewer.camera().rot, t0 = [R0[6], R0[7], R0[8]], r0 = [R0[0], R0[1], R0[2]];
    let right, tw;
    if (mode === 'face') {
      tw = dot(t0, ax) >= 0 ? ax : ax.map(x => -x);            // (toward the viewer: the side already nearer stays so)
      right = r0.map((x, i) => x - tw[i] * dot(r0, tw));
      if (Math.hypot(...right) < 1e-3) right = cross([0, 1, 0], tw);
      right = unit(right);
    } else {
      // the interface's long direction within its plane (the atoms' main spread across the line between the sides): along
      // the picture's long side - a landscape picture has the sides above and below (side 1 on top), a portrait one left
      // and right (side 1 left); seen from the side nearer the view's direction
      const P = G.pts.map(p => { const d = p.map((x, i) => x - G.c[i]), k = dot(d, ax); return d.map((x, i) => x - ax[i] * k); });
      let e = r0.map((x, i) => x - ax[i] * dot(r0, ax)); if (Math.hypot(...e) < 1e-3) e = cross(ax, [0, 0, 1]); e = unit(e);
      for (let it = 0; it < 30; it++) {                      // (power iteration on the in-plane spread)
        const n = [0, 0, 0]; for (const q of P) { const k = dot(q, e); for (let i = 0; i < 3; i++) n[i] += q[i] * k; }
        const nn = n.map((x, i) => x - ax[i] * dot(n, ax)); if (Math.hypot(...nn) < 1e-9) break; e = unit(nn);
      }
      const aExp = (+$('#rw').value || 2400) / (+$('#rh').value || 1600);
      let up;
      if (aExp >= 1) { right = e; up = ax.map(x => -x); } else { right = ax; up = e; }
      tw = cross(right, up);
      if (dot(tw, t0) < 0) { if (aExp >= 1) right = right.map(x => -x); else up = up.map(x => -x); tw = cross(right, up); }
      tw = unit(tw);
    }
    const up = cross(tw, right), M = [[right[0], up[0], tw[0]], [right[1], up[1], tw[1]], [right[2], up[2], tw[2]]];
    const tr = M[0][0] + M[1][1] + M[2][2];
    let q;
    if (tr > 0) { const k = 0.5 / Math.sqrt(tr + 1); q = [(M[2][1] - M[1][2]) * k, (M[0][2] - M[2][0]) * k, (M[1][0] - M[0][1]) * k, 0.25 / k]; }
    else if (M[0][0] > M[1][1] && M[0][0] > M[2][2]) { const k = 2 * Math.sqrt(1 + M[0][0] - M[1][1] - M[2][2]); q = [0.25 * k, (M[0][1] + M[1][0]) / k, (M[0][2] + M[2][0]) / k, (M[2][1] - M[1][2]) / k]; }
    else if (M[1][1] > M[2][2]) { const k = 2 * Math.sqrt(1 + M[1][1] - M[0][0] - M[2][2]); q = [(M[0][1] + M[1][0]) / k, 0.25 * k, (M[1][2] + M[2][1]) / k, (M[0][2] - M[2][0]) / k]; }
    else { const k = 2 * Math.sqrt(1 + M[2][2] - M[0][0] - M[1][1]); q = [(M[0][2] + M[2][0]) / k, (M[1][2] + M[2][1]) / k, 0.25 * k, (M[1][0] - M[0][1]) / k]; }
    S.viewer.orientation = q.map(x => x / Math.hypot(...q));
    return true;
  }
  // centred on the interface: the middle of its atoms' extent across the screen (not their mean: a side with more atoms
  // pulled the picture over), the pan dropped; at the distance where they fill 72 % of the exported picture - its height,
  // or its width where that is tighter (the export keeps the view's height and has its own shape; the rest is the labels'
  // margin) - and no more than 88 % of the page's view: solved on their projection (perspective included), then given to
  // centreAt as its span (dist = 1.1 span / A per box unit)
  function ifFrame(G, fit = true) {
    const hd = S.viewer.head, VG = window.CelerisV3Geom, cam0 = S.viewer.camera(), R = cam0.rot, kLens = cam0.dist / Math.max(S.viewer.state.dist, 1e-9);
    const right = [R[0], R[1], R[2]], up = [R[3], R[4], R[5]], dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const ext = v => v.reduce((m, x) => [Math.min(m[0], x), Math.max(m[1], x)], [Infinity, -Infinity]);      // (no spread: many points)
    const span = (ax) => { const e = ext(G.pts.map(p => dot(p, ax))); return (e[0] + e[1]) / 2; };
    const mr = span(right) - dot(G.c, right), mu = span(up) - dot(G.c, up);
    const ctr = G.c.map((x, i) => x + right[i] * mr + up[i] * mu);
    const cv = S.viewer.gl.canvas, aPage = (cv.clientWidth || 1) / Math.max(cv.clientHeight || 1, 1);
    const aExp = (+$('#rw').value || 2400) / (+$('#rh').value || 1600);          // (the export panel's pixels: the picture's shape)
    const fill = (d, a) => {
      const cam = {rot: R, ctr, pan: [0, 0], dist: d * kLens, focal: cam0.focal}, q = G.pts.map(p => VG.project(cam, p, {x: 0, y: 0, w: a, h: 1}));
      if (q.some(p => !p.front)) return 9;
      const xs = q.map(p => p.x), ys = q.map(p => p.y);
      const ex = ext(xs), ey = ext(ys);
      return Math.max((ex[1] - ex[0]) / a, ey[1] - ey[0]);
    };
    let d = S.viewer.state.dist;
    if (fit) for (let it = 0; it < 30; it++) { const s0 = Math.max(fill(d, aExp) / 0.72, fill(d, aPage) / 0.88); if (Math.abs(s0 - 1) < 0.004) break; d *= Math.min(4, Math.max(0.25, s0)); }
    // (centreAt's distance is 1.1 span x box units per A - modelview's boxA from the grid, its extent not always 1)
    const MG = window.CelerisModelGeom, gr = MG.gridOf(hd), boxA = (hd.apix_file || 1) * Math.max(...gr.cz), ka = Math.max(...gr.ext) / boxA, vb = MG.voxToBox(hd);
    S.model.centreAt([0, 1, 2].map(k => (ctr[k] - vb.o[k]) / vb.s[k]), {span_a: d / (1.1 * ka), animate: false});
  }
  // centred on the interface at the view's own distance (a slab or depth fog through its centre)
  function ifCentre(G) { ifFrame(G, false); }
  // ---------------------------------------------------------------- scenes
  function renderScenes() {
    const list = (sources && sources.scenes) || [];
    $('#scenes').innerHTML = list.map(s => `<div class="chip"><span>${esc(s.name)}</span><button data-o="${esc(s.name)}">Open</button><button class="quiet" data-del="${esc(s.name)}" aria-label="delete" ${sources.view_only ? 'disabled' : ''}>×</button></div>`).join('')
      || '<span class="muted">No saved scenes.</span>';
    // (scene open NAME, scene delete NAME: the log shows them)
    $('#scenes').querySelectorAll('[data-o]').forEach(b => b.onclick = () => command(`scene open ${b.dataset.o}`).catch(() => {}));
    $('#scenes').querySelectorAll('[data-del]').forEach(b => b.onclick = () => {
      if (!confirm(`Delete the scene ${b.dataset.del}?`)) return;
      command(`scene delete ${b.dataset.del}`).catch(() => {});
    });
    renderScripts();
  }
  // the project's command scripts (studio/, studio/scripts/) and the user's startup script: every control a command
  function renderScripts() {
    if (!$('#scripts')) return;
    const list = (sources && sources.scripts) || [], ro = !!(sources && sources.view_only);
    $('#scripts').innerHTML = list.map(s0 => `<div class="chip"><span title="${esc(s0.path)}">${esc(s0.name)}</span><button data-run="${esc(s0.path)}" title="run ${esc(s0.path)}">Run</button><button class="quiet" data-sdel="${esc(s0.path)}" aria-label="delete" ${ro ? 'disabled' : ''}>×</button></div>`).join('')
      || '<span class="muted">No scripts in the project\'s studio/ folder.</span>';
    $('#scripts').querySelectorAll('[data-run]').forEach(b => b.onclick = () => command(`run ${qw(b.dataset.run)}`).catch(() => {}));
    $('#scripts').querySelectorAll('[data-sdel]').forEach(b => b.onclick = () => {
      if (!confirm(`Delete the script ${b.dataset.sdel}?`)) return;
      command(`script delete ${qw(b.dataset.sdel)}`).catch(() => {});
    });
    $('#scrsave').disabled = ro;
    const st = startupInfo, n = st && SCR ? SCR.parse(st.text || '').lines.length : 0;
    $('#startuprow').innerHTML = `<label class="muted" style="min-width:0" title="${esc(st ? st.path : 'studio_startup.cxc in your Celeris folder')}"><input type="checkbox" id="stupon" ${st && st.on ? 'checked' : ''} ${ro || !n ? 'disabled' : ''}> Startup script</label>
      <span class="muted">${st ? `${n} command${n === 1 ? '' : 's'}` : ''}</span><button id="stupsave" class="quiet" ${ro ? 'disabled' : ''} title="The session's log as the startup script: startup save">Use the log</button><button id="stupclear" class="quiet" ${ro || !n ? 'disabled' : ''} title="startup clear">Clear</button>`;
    $('#stupon').onchange = e => command(`startup ${e.target.checked ? 'on' : 'off'}`).catch(() => {});
    $('#stupsave').onclick = () => command('startup save').catch(() => {});
    $('#stupclear').onclick = () => command('startup clear').catch(() => {});
  }
  $('#scrsave').onclick = () => { const n = $('#scrname').value.trim(); if (!n) { status('give the script a name', true); return; } command(`save script ${qw(n)}`).catch(() => {}); };
  async function openSpec(sp) {
    if (spec.objects.length) pushUndo();
    if (STS && STS.stopPlay) STS.stopPlay();   // (a state playback writes to the models it was started on: not to the new scene's)
    // (an imported scene keeps its version - none: an old scene, migrated by the server; graphics and raytrace stay two
    // layers, raytrace over graphics: the panel's edits clear the same keys in it - ctlSet)
    spec = Object.assign(blank(), {render_mode: null}, clone(sp)); applied = false; selObj = spec.objects.length ? 0 : -1; ifList = null;
    // (old names: their new ones - viewspec.py CHOICE_ALIASES; a scene file of this computer is not normalised by the server)
    if (spec.render_mode) spec.render_mode = SC.presetKey(spec.render_mode);
    if (spec.look === 'classic') spec.look = 'dim_rim';
    if (spec.chain_colors === 'classic') spec.chain_colors = 'named';
    if (spec.cartoon_style === 'classic') spec.cartoon_style = 'flat_band';
    // (a lens stored with the camera - viewspec camera.projection / fov_deg, the dashboard viewer's form - is Studio's
    // graphics projection / fov: drawn and saved there; the graphics' own, when given, win)
    if (spec.camera && (spec.camera.projection || spec.camera.fov_deg != null)) {
      const g = spec.graphics = Object.assign({}, spec.graphics);
      if (spec.camera.projection && g.projection == null) g.projection = spec.camera.projection;
      if (spec.camera.fov_deg != null && g.fov == null) g.fov = spec.camera.fov_deg;
      spec.camera = Object.assign({}, spec.camera); delete spec.camera.projection; delete spec.camera.fov_deg;
    }
    if (MOV) { movieFromScene(spec.movie); delete spec.movie; }   // (the movie's script is the Movie panel's; saved back with the scene)
    if (!sp || !('version' in sp)) delete spec.version;
    syncRender();
    await draw();
  }
  // strict: the error thrown (the scene command), else shown
  async function openScene(name, strict = false) {
    try { const rec = await api('/api/project/studio/scene?name=' + encodeURIComponent(name)); $('#scname').value = rec.name; await openSpec(rec.spec); return `scene ${rec.name} opened`; }
    catch (e) { if (strict) throw e; status(e.message, true); return ''; }
  }
  // the scene as saved: the page's spec (its export and other settings made since the last draw) with the view's camera
  const sceneSpec = () => Object.assign(clone(spec), {camera: S.camera()}, MOV ? movieOfScene() : {});
  async function saveScene(name) {
    name = String(name || '').trim();
    if (!name) throw new Error('give the scene a name');
    if (!applied) throw new Error('nothing to save: open a model or map first');
    const d = await api('/api/project/studio/scene/save', {name, spec: sceneSpec()});
    await loadSources();
    return `saved ${d.path}`;
  }
  $('#scsave').onclick = () => { const n = $('#scname').value.trim(); if (!n) { status('give the scene a name', true); return; } command(`save ${qw(n + '.json')}`).catch(() => {}); };
  $('#spdown').onclick = () => {
    if (!applied) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(sceneSpec(), null, 1)], {type: 'application/json'}));
    a.download = ($('#scname').value.trim() || 'studio_scene') + '.json'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };
  $('#spcopy').onclick = async () => {
    if (!applied) return;
    try { await navigator.clipboard.writeText(JSON.stringify(sceneSpec(), null, 1)); status('Scene copied.'); } catch (e) { status('The clipboard is not available here.', true); }
  };
  $('#spfile').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    try { let j = JSON.parse(await f.text()); if (j.spec && j.saved) j = j.spec; await openSpec(j); logLine(`(the scene file ${f.name} opened: a file of this computer, no command opens it - save NAME.json keeps it in the project, scene open NAME opens it)`, 'ok'); } catch (err) { status('Not a scene file: ' + err.message, true); }
    e.target.value = '';
  };

  // ---------------------------------------------------------------- export
  // the size: a journal column at a print resolution, or pixels; the shape as the view or a ratio; the dpi written into
  // the PNG; after the export the page states whether the tracer ran all its samples
  function viewAspect() { const v = $('#vp'); return Math.max(0.2, Math.min(5, (v.clientWidth || 4) / Math.max(1, v.clientHeight || 3))); }
  function sizeFromPreset() {
    const sz = $('#rsize').value, asp = $('#rasp').value === 'view' ? viewAspect() : +$('#rasp').value;
    const times = viewTimes(sz);
    if (times) {                                     // (n x the view: its pixels on the screen n times, its shape)
      const v = $('#vp'); $('#rasp').value = 'view';
      $('#rw').value = Math.min(8192, Math.round((v.clientWidth || 800) * times)); $('#rh').value = Math.min(8192, Math.round((v.clientHeight || 600) * times));
      saveExport(); return;
    }
    if (sz !== 'custom') {
      const [mm, dpi] = sz.split(':').map(Number), w = Math.round(mm / 25.4 * dpi);
      $('#rw').value = w; $('#rdpi').value = dpi;
    }
    $('#rh').value = Math.max(16, Math.round(+$('#rw').value / asp));
    saveExport();
  }
  const viewTimes = sz => { const m = /^view:(\d+)$/.exec(sz || ''); return m ? +m[1] : 0; };
  function sizeNote() {
    const w = +$('#rw').value, h = +$('#rh').value, d = +$('#rdpi').value || 300;
    $('#rphys').textContent = `${w} × ${h} px = ${(w / d * 25.4).toFixed(0)} × ${(h / d * 25.4).toFixed(0)} mm at ${d} dpi` + (w * h > 16e6 ? ' · above 16 M pixels: a traced export is refused' : '');
  }
  function saveExport() {
    const ex = {width: +$('#rw').value || 2400, height: +$('#rh').value || 1600, dpi: +$('#rdpi').value || 300, fit: $('#rfit').checked};
    const n = parseInt($('#rsamp').value, 10); if (n > 0) ex.samples = Math.min(16384, n);
    if ($('#rexbg').value) ex.background = $('#rexbg').value;          // (empty: the look's background)
    if ($('#rtrace').checked) ex.trace = true;                         // (path trace the export: kept with the scene)
    spec.export = ex; sizeNote();
  }
  function syncRender() {                            // the export's settings from the scene (a scene opened)
    const ex = spec.export || {};
    if (ex.width) $('#rw').value = ex.width;
    if (ex.height) $('#rh').value = ex.height;
    if (ex.dpi) $('#rdpi').value = ex.dpi;
    $('#rsamp').value = ex.samples || '';
    if (ex.fit != null) $('#rfit').checked = !!ex.fit;
    $('#rexbg').value = (spec.export && spec.export.background) || '';
    $('#rtrace').checked = !!ex.trace;
    renderLooks();
  }
  // the export command (export width .. height .. dpi ..): the panel's inputs and spec.export (no undo step, as the panel)
  function exportSettings(ex) {
    if (ex.width != null) $('#rw').value = ex.width;
    if (ex.height != null) $('#rh').value = ex.height;
    if (ex.dpi != null) $('#rdpi').value = ex.dpi;
    if (ex.fit != null) $('#rfit').checked = ex.fit;
    if ('samples' in ex) $('#rsamp').value = ex.samples || '';
    if (ex.background != null) $('#rexbg').value = ex.background;
    if (ex.trace != null) $('#rtrace').checked = ex.trace;
    const cur = $('#rsize').value;                   // (a journal size the pixels and dpi no longer match: custom)
    if (viewTimes(cur)) { const v = $('#vp'), t = viewTimes(cur); if (Math.round((v.clientWidth || 800) * t) !== +$('#rw').value || Math.round((v.clientHeight || 600) * t) !== +$('#rh').value) $('#rsize').value = 'custom'; }
    else if (cur !== 'custom') { const [mm, d] = cur.split(':').map(Number); if (Math.round(mm / 25.4 * d) !== +$('#rw').value || d !== +$('#rdpi').value) $('#rsize').value = 'custom'; }
    saveExport();
    const e = spec.export;
    return `export ${e.width} × ${e.height} px at ${e.dpi} dpi${e.samples ? `, ${e.samples} samples` : ''}${e.background ? ', background ' + e.background : ''}${e.fit ? '' : ', the view as shown'}${$('#rtrace').checked ? ', path traced' : ''}`;
  }
  // each change of the panel: the command that gives the settings it leaves (the log shows it)
  const exportRun = keys => {
    const e = spec.export, w = {size: `width ${e.width} height ${e.height} dpi ${e.dpi}`, samples: `samples ${e.samples || 'look'}`, background: `background ${e.background || 'look'}`,
      fit: `fit ${!!e.fit}`, trace: `trace ${$('#rtrace').checked}`};
    command('export ' + keys.map(k => w[k]).join(' ')).catch(() => {});
  };
  $('#rsize').onchange = () => { sizeFromPreset(); exportRun(['size']); }; $('#rasp').onchange = () => { sizeFromPreset(); exportRun(['size']); };
  $('#rw').onchange = () => { $('#rsize').value = 'custom'; if ($('#rasp').value !== 'view') sizeFromPreset(); else saveExport(); exportRun(['size']); };
  $('#rh').onchange = () => { $('#rsize').value = 'custom'; $('#rasp').value = 'view'; saveExport(); exportRun(['size']); };
  $('#rdpi').onchange = () => { $('#rsize').value = 'custom'; saveExport(); exportRun(['size']); };
  $('#rsamp').onchange = () => { saveExport(); exportRun(['samples']); }; $('#rfit').onchange = () => { saveExport(); exportRun(['fit']); };
  $('#rexbg').onchange = () => { saveExport(); exportRun(['background']); };
  $('#rtrace').onchange = () => { saveExport(); exportRun(['trace']); };
  function verifiedNote(e) {
    const el = $('#rver');
    el.className = 'note ' + (!e ? '' : e.traced ? 'ok' : e.asked ? 'warn' : '');
    if (!e) { el.textContent = ''; return; }
    el.textContent = e.traced ? `✓ Path traced, verified by the tracer: ${e.samples} of ${e.target} samples${e.denoised ? ', denoised' : ''} (${(e.trace_ms / 1000).toFixed(1)} s).`
      : e.asked ? `⚠ Not path traced: ${e.reason} The interactive renderer drew this picture.`
      : 'Drawn by the interactive renderer (path tracing is off in this look).';
  }
  // trace: true / false path traces the export or not whatever the look (null: as the look); supersample: drawn at n
  // times the size and averaged down; dpi: written into the PNG. Returns the PNG's data URL, or null (the reason in the
  // panel's note)
  // a PNG data URL's width and height (its IHDR chunk), or null
  function pngSize(url) {
    try {
      const b = atob(String(url).split(',')[1].slice(0, 44)), u = i => ((b.charCodeAt(i) << 24) | (b.charCodeAt(i + 1) << 16) | (b.charCodeAt(i + 2) << 8) | b.charCodeAt(i + 3)) >>> 0;
      return b.slice(12, 16) === 'IHDR' ? [u(16), u(20)] : null;
    } catch (e) { return null; }
  }
  async function exportPng({width, height, samples, background, download = true, fit = true, dpi = 0, name = '', supersample = 1, trace = null} = {}) {
    if (!applied || exporting) return null;
    exporting = new AbortController();
    $('#rexport').disabled = true; $('#rcancel').hidden = false; $('#prog').style.display = 'block';
    const t0 = performance.now(), vw = S.viewer, was = vw.graphics.raytrace;
    try {
      if (trace != null && (trace ? 'progressive' : 'off') !== was) vw.setGraphics({raytrace: trace ? 'progressive' : 'off'});
      const ss = Math.max(1, Math.min(4, supersample | 0));
      let url = await S.snapshot({width: width * ss, height: height * ss, samples, background, fit, signal: exporting.signal,
        onProgress: p => { S.rtExport = {samples: p.samples, target: p.target}; $('#prog > i').style.width = `${Math.round(100 * p.samples / Math.max(1, p.target))}%`; }});
      if (ss > 1) {                                  // supersampled: drawn at n x the size, averaged down
        const img = new Image(); img.src = url; await img.decode();
        let c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight; c.getContext('2d').drawImage(img, 0, 0);
        while (c.width > width * 1.5) {
          const d = document.createElement('canvas'); d.width = Math.max(width, Math.round(c.width / 2)); d.height = Math.max(height, Math.round(c.height / 2));
          const g = d.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(c, 0, 0, d.width, d.height); c = d;
        }
        if (c.width !== width || c.height !== height) { const d = document.createElement('canvas'); d.width = width; d.height = height; const g = d.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(c, 0, 0, width, height); c = d; }
        url = c.toDataURL('image/png');
      }
      if (dpi) url = SC.pngDpi(url, dpi);
      const img = $('#shot'); img.src = url; img.style.display = 'block';
      // (the file's own size, from its header: the view's whole-pixel shape can make it a pixel off the one asked for)
      const got = pngSize(url), [gw, gh] = got || [width, height], asked = gw !== width || gh !== height ? ` (asked: ${width} × ${height})` : '';
      $('#rnote').textContent = `${gw} × ${gh} px${asked}${dpi ? ` (${(gw / dpi * 25.4).toFixed(0)} × ${(gh / dpi * 25.4).toFixed(0)} mm at ${dpi} dpi)` : ''} in ${((performance.now() - t0) / 1000).toFixed(1)} s` + (ss > 1 ? `, supersampled ${ss}×` : '');
      verifiedNote(S.lastExport);
      const F = (S.lastExport && S.lastExport.display_filters) || [];
      if (F.length) $('#rnote').textContent += ' · Display filter, written into the PNG: ' + SC.filterText(F);
      if (download) { const a = document.createElement('a'); a.href = url; a.download = name || (($('#scname').value.trim() || 'studio') + '.png'); a.click(); }
      return url;
    } catch (e) { $('#rnote').textContent = e.name === 'AbortError' ? 'Cancelled.' : e.message; verifiedNote(null); return null; }
    finally {
      if (S.viewer && S.viewer.graphics.raytrace !== was) S.viewer.setGraphics({raytrace: was});
      exporting = null; S.rtExport = null; $('#rexport').disabled = false; $('#rcancel').hidden = true; $('#prog').style.display = 'none'; $('#prog > i').style.width = '0';
    }
  }
  // the panel's export (its button): the size, samples, dpi and background as set now
  function exportTab({download = true} = {}) {
    saveExport(); const ex = spec.export;
    // (the background resolved from the page's spec now: the scene's may still hold an override just cleared)
    return exportPng({width: ex.width, height: ex.height, samples: ex.samples || 0, background: $('#rexbg').value || SC.effective(spec).background || 'shown',
      fit: ex.fit, dpi: ex.dpi, download, trace: $('#rtrace').checked ? true : null});
  }
  // the Export button: save NAME.png at the export's size (trace true: path traced whatever the look) - the log shows it
  $('#rexport').onclick = () => { if (viewTimes($('#rsize').value)) sizeFromPreset(); saveExport(); const ex = spec.export; command(`save ${qw(($('#scname').value.trim() || 'studio') + '.png')} width ${ex.width} height ${ex.height}${$('#rtrace').checked ? ' trace true' : ''}`).catch(() => {}); };
  $('#rcancel').onclick = () => { if (exporting) exporting.abort(); };
  async function copyImage(url) {
    const blob = await (await fetch(url)).blob();
    await navigator.clipboard.write([new ClipboardItem({'image/png': blob})]);
  }
  // copy image (the view as shown) | copy export (the picture exported last): the toolbar's and the Export panel's Copy
  async function copyPicture(which) {
    if (which === 'export') { const u = $('#shot').src; if (!u || $('#shot').style.display === 'none') throw new Error('export a picture first'); await copyImage(u); return 'the exported picture copied'; }
    if (!applied) throw new Error('nothing to copy yet');
    await copyImage(await S.snapshot({scale: window.devicePixelRatio || 1})); return 'the picture as shown copied to the clipboard';
  }
  $('#rcopy').onclick = () => command('copy export').catch(() => {});
  buildRender();

  // ---------------------------------------------------------------- the view's toolbar
  // Fit and Reset leave a residue's focus too (otherwise the view stays stuck to the local focus)
  // (view, view reset, view <selection>, camera ortho | mono, raytrace on | off, copy image, sequence on | off: the log shows them)
  $('#fit').onclick = () => { if (applied) command('view').catch(() => {}); };
  $('#vreset').onclick = () => { if (applied) command('view reset').catch(() => {}); };
  $('#focusx').onclick = () => command('focus off').catch(() => {});
  setInterval(() => {                              // the chip saying a residue is in focus, and how to leave it
    const r = applied ? S.focused : -1, el = $('#focuschip');
    if (r < 0 || !S.trace) { el.hidden = true; return; }
    const k = String((S.trace.residues.key || [])[r] || '').replace(/:/g, ' ');
    if ($('#focust').textContent !== k) $('#focust').textContent = k;
    el.hidden = false;
  }, 250);
  $('#vcentre').onclick = () => { try { const w = selWord(); viewFollow(w, {spec: w}); } catch (e) { status(e.message, true); } };
  $('#vproj').onclick = () => setGraphic('projection', current('projection') === 'orthographic' ? 'perspective' : 'orthographic');
  // path tracing on / off (on the toolbar, not only in the closed Path tracing group): through the command line,
  // so the log shows the command that does the same
  const traceSwitch = on => command(on ? 'raytrace on' : 'raytrace off').catch(() => {});
  $('#rtsw').onchange = e => traceSwitch(e.target.checked);
  $('#vtrace').onclick = () => traceSwitch(current('raytrace') !== 'progressive');
  $('#vcopy').onclick = () => command('copy image').catch(() => {});
  // (a view's size followed: n x the view at the time of the export, the window may have changed since it was chosen)
  $('#vsave').onclick = () => { if (!applied) { status('Open a model or map first.', true); return; } if (viewTimes($('#rsize').value)) sizeFromPreset(); $('#rexport').click(); };
  const help = on => { $('#helpm').hidden = !on; if (on) $('#helpx').focus(); };
  $('#vhelp').onclick = () => help(true); $('#helpb').onclick = () => help(true); $('#helpx').onclick = () => help(false);
  $('#helpm').onclick = e => { if (e.target === $('#helpm')) help(false); };

  // ---------------------------------------------------------------- the side panels' widths (drag their inner edges)
  // --sl / --sr on main.studio, kept in this browser; the viewer between keeps at least VIEW_MIN px (its canvas follows its
  // box: volume.js ResizeObserver); double-click a handle: the page's width again
  (() => {
    const main = document.querySelector('main.studio'); if (!main) return;
    const KEY = 'celeris-studio-panels', VIEW_MIN = 360, MIN = 200, MAX = 720;
    const asides = {left: main.querySelector('aside.side:not(.right)'), right: main.querySelector('aside.side.right')};
    const sizers = [...main.querySelectorAll('.sizer')];
    let saved = {}; try { saved = JSON.parse(store(KEY) || '{}') || {}; } catch (e) { saved = {}; }
    const varOf = side => (side === 'left' ? '--sl' : '--sr');
    const place = () => {
      const mb = main.getBoundingClientRect();
      for (const z of sizers) {
        const a = asides[z.dataset.side]; if (!a) continue;
        const b = a.getBoundingClientRect();
        z.style.left = ((z.dataset.side === 'left' ? b.right : b.left) - mb.left) + 'px';
        z.hidden = a.offsetParent === null;              // (a hidden panel: no handle)
      }
    };
    const clamp = (side, w) => {
      const other = asides[side === 'left' ? 'right' : 'left'], ow = other ? other.getBoundingClientRect().width : 0;
      return Math.round(Math.max(MIN, Math.min(MAX, w, main.getBoundingClientRect().width - ow - VIEW_MIN)));
    };
    const set = (side, w) => { if (w == null) main.style.removeProperty(varOf(side)); else main.style.setProperty(varOf(side), w + 'px'); place(); };
    for (const side of ['left', 'right']) if (Number.isFinite(saved[side])) set(side, clamp(side, saved[side]));
    for (const z of sizers) {
      z.addEventListener('pointerdown', e => {
        e.preventDefault(); z.setPointerCapture(e.pointerId); z.classList.add('drag'); document.body.classList.add('sizing');
        const side = z.dataset.side, mb = main.getBoundingClientRect();
        const move = ev => set(side, clamp(side, side === 'left' ? ev.clientX - mb.left : mb.right - ev.clientX));
        const up = () => {
          z.removeEventListener('pointermove', move); z.removeEventListener('pointerup', up); z.removeEventListener('pointercancel', up);
          z.classList.remove('drag'); document.body.classList.remove('sizing');
          const w = parseFloat(main.style.getPropertyValue(varOf(side)));
          if (Number.isFinite(w)) { saved[side] = w; store(KEY, JSON.stringify(saved)); }
        };
        z.addEventListener('pointermove', move); z.addEventListener('pointerup', up); z.addEventListener('pointercancel', up);
      });
      z.addEventListener('dblclick', () => { delete saved[z.dataset.side]; store(KEY, JSON.stringify(saved)); set(z.dataset.side, null); });
    }
    new ResizeObserver(place).observe(main);
    window.addEventListener('resize', () => { for (const side of ['left', 'right']) if (Number.isFinite(saved[side])) set(side, clamp(side, saved[side])); });
    place();
  })();

  // ---------------------------------------------------------------- the command panel's size and state
  // #cmdpanel data-mode: normal (the log at --cmdh px), collapsed (the input line alone), large (half the page's
  // height), closed (none; the view's Log button, L, Shift+L or / bring it back); the height and the mode kept in this
  // browser. The log's box keeps its height as lines come in (it scrolls inside): only these change the view's size.
  const cmdPanel = (() => {
    const P = $('#cmdpanel'), Lg = $('#cmdlog'), KEY = 'celeris-studio-cmdpanel', H0 = 96, MODES = ['normal', 'collapsed', 'large', 'closed'];
    let st = {h: H0, mode: 'normal'}, was = null;           // (was: the mode before Shift+L made it large)
    try { const v = JSON.parse(store(KEY) || 'null'); if (v && typeof v === 'object') st = {h: Number.isFinite(v.h) ? v.h : H0, mode: MODES.includes(v.mode) ? v.mode : 'normal'}; } catch (e) { /* defaults */ }
    const maxH = () => Math.max(60, Math.round(0.8 * ((P.parentElement && P.parentElement.getBoundingClientRect().height) || 600) - 60));
    const sync = () => {
      P.dataset.mode = st.mode; P.style.setProperty('--cmdh', Math.max(36, Math.min(maxH(), st.h)) + 'px');
      $('#cmdcol').setAttribute('aria-pressed', String(st.mode === 'collapsed')); $('#cmdcol').textContent = st.mode === 'collapsed' ? '▴' : '▾';
      $('#cmdcol').title = st.mode === 'collapsed' ? 'Show the log again (L)' : 'The log hidden: the input line alone (L)';
      $('#cmdbig').setAttribute('aria-pressed', String(st.mode === 'large'));
      $('#vcmd').setAttribute('aria-pressed', String(st.mode !== 'closed'));
      if (st.mode !== 'collapsed' && st.mode !== 'closed') Lg.scrollTop = Lg.scrollHeight;
    };
    const set = (o, keep = true) => { Object.assign(st, o); sync(); if (keep) store(KEY, JSON.stringify(st)); return st.mode; };
    $('#cmdcol').onclick = () => set({mode: st.mode === 'collapsed' ? 'normal' : 'collapsed'});
    $('#cmdbig').onclick = () => set({mode: st.mode === 'large' ? 'normal' : 'large'});
    $('#cmdx').onclick = () => { set({mode: 'closed'}); status('Command line closed: the view\'s Log button, L or / brings it back.'); };
    $('#vcmd').onclick = () => set({mode: st.mode === 'closed' ? 'normal' : 'closed'});
    // (the top edge: dragged, the log's height - from collapsed or large too; double-click: the default height)
    const z = P.querySelector('.cmdsizer');
    z.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      e.preventDefault(); try { z.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ }
      const y0 = e.clientY, h0 = st.mode === 'collapsed' ? 0 : Lg.getBoundingClientRect().height;
      z.classList.add('drag'); document.body.classList.add('vsizing');
      const move = ev => set({mode: 'normal', h: Math.round(Math.max(36, Math.min(maxH(), h0 + (y0 - ev.clientY))))}, false);
      const up = () => { z.removeEventListener('pointermove', move); z.removeEventListener('pointerup', up); z.removeEventListener('pointercancel', up);
        z.classList.remove('drag'); document.body.classList.remove('vsizing'); set({}); };
      z.addEventListener('pointermove', move); z.addEventListener('pointerup', up); z.addEventListener('pointercancel', up);
    });
    z.addEventListener('dblclick', () => set({mode: 'normal', h: H0}));
    window.addEventListener('resize', sync);
    sync();
    return {set, get mode() { return st.mode; }, get height() { return st.h; },
      // the keys: L the log shown / collapsed, Shift+L large / as before, '/' the command line (opened when closed)
      key(e) {
        if (e.key === 'l' || e.key === 'L') {
          if (e.shiftKey) { if (st.mode === 'large') set({mode: was || 'normal'}); else { was = st.mode === 'closed' ? 'normal' : st.mode; set({mode: 'large'}); } }
          else set({mode: st.mode === 'normal' || st.mode === 'large' ? 'collapsed' : 'normal'});
          return true;
        }
        if ((e.key === '/' || e.key === ':') && st.mode === 'closed') set({mode: 'normal'});      // (the log with it: what runs is seen)
        return false;
      }};
  })();

  // a recipe (interface view / focus / clip / fog / context): its underlying commands logged and run as one step - undo
  // takes them back together, the scene is drawn once; a failing one leaves the scene as it was
  async function expand(lines, cx) {
    const outer = !group, msgs = [];
    if (outer) { pushUndo(); group = {dirty: false}; }
    try {
      for (const l of lines) { logLine('→ ' + l, 'tr'); msgs.push(await CMD.run(l, cx)); }
    } catch (e) {
      if (outer) { group = null; spec = JSON.parse(undoStack.pop()); syncUndo(); await draw(); }
      throw e;
    }
    // (changed: by a change() or directly - export fit false writes spec.export; a view alone: no undo step)
    if (outer) { const g = group; group = null; if (g.dirty || snap() !== undoStack[undoStack.length - 1]) await draw(); else { undoStack.pop(); syncUndo(); } }
    return msgs.filter(Boolean).join(' · ');
  }
  // objects ks at state st (studiostates.js): quiet - no undo step, no full redraw (the atoms moved; their followers
  // restyled by the scene), the page's spec kept in step; else one change (an undo step)
  async function stateSet(ks, st, quiet) {
    if (quiet && applied && S.stateShow) {
      for (const k of ks) { if (!spec.objects[k]) continue; if (st === 1) delete spec.objects[k].state; else spec.objects[k].state = st; S.stateShow(k, st); }
      renderStateBars(); return '';
    }
    return change(sp => { for (const k of ks) { if (!sp.objects[k]) continue; if (st === 1) delete sp.objects[k].state; else sp.objects[k].state = st; } return ''; }, 'state');
  }
  // the object rows' state controls updated in place (a play: no list redrawn a frame)
  function renderStateBars() {
    document.querySelectorAll('#objs .stbar').forEach(b => {
      const k = +b.dataset.st, o = spec.objects[k]; if (!o) return;
      const s0 = o.state === 'all' ? 'all' : o.state || 1, sl = b.querySelector('[data-sts]'), t = b.querySelector('.stn');
      if (sl && s0 !== 'all' && document.activeElement !== sl) sl.value = s0;
      if (t && sl) t.textContent = `${s0} / ${sl.max}`;
      const pl = b.querySelector('[data-stl]'), on = !!STS && STS.playing.includes(k);
      if (pl) { pl.setAttribute('aria-pressed', String(on)); pl.textContent = on ? '■' : '⏵'; pl.title = on ? 'state stop' : `state #${k + 1} play: the states in turn`; }
    });
  }
  // the interface's geometry worked on the view, the view put back after (fn(G) -> its answer)
  function ifaceTry(fn) {
    const G = applied ? ifGeom() : null; if (!G) return null;
    const v0 = viewState();
    try { return fn(G); } finally { if (v0) ctx.setView(v0); }
  }

  // ---------------------------------------------------------------- the command line
  const HIST_KEY = 'celeris-studio-history';
  let hist = []; try { hist = JSON.parse(store(HIST_KEY) || '[]'); } catch (e) { hist = []; }
  const sessionLog = [];                      // the commands run in this page, as run (save script NAME: studioscript.js)
  let hpos = hist.length;
  function logLine(text, cls) {
    const d = document.createElement('div'); d.className = cls; d.textContent = text;
    const L = $('#cmdlog'); L.appendChild(d); while (L.childNodes.length > 200) L.removeChild(L.firstChild); L.scrollTop = L.scrollHeight;
  }
  const colourCanvas = document.createElement('canvas').getContext('2d');
  let touched = null;                         // the graphics keys a command sets (ctx.graphics), while it runs
  const ctx = {
    spec: () => clone(spec),
    // command scripts (studioscript.js; celeris/studio_script.py): read / saved / deleted in the project's studio/
    // folder, each line run as a command of its own; the session's log; the user's startup script
    scriptRead: what => api('/api/project/studio/script?path=' + encodeURIComponent(what)),
    scriptExec: line => command(line, {script: true}),
    scriptSave: async (name, text) => { const d = await api('/api/project/studio/script/save', {name, text}); await loadSources(); return d; },
    scriptDelete: async what => { await api('/api/project/studio/script/delete', {path: what}); await loadSources(); },
    scripts: () => (sources && sources.scripts) || [],
    sessionLog: () => sessionLog.slice(),
    startup: () => api('/api/project/studio/startup'),
    startupSave: async b => { const d = await api('/api/project/studio/startup/save', b); startupInfo = d; renderScenes(); return d; },
    // a command's change with the panel's rule for the raytrace layer (a scene's imported layer lies over graphics:
    // the keys a command sets go from it, a quality takes its samples / bounces / denoiser, path tracing off drops it)
    // opts: ownLayer - the command left the layer as the panel does (graphics <name> <value>: studiocmd panelSet);
    // quiet - the screen and the lights alone (a panel's command: S.quiet, no restyle)
    change: (fn, what, opts = {}) => change(sp => {
      const g0 = clone(sp.graphics || {}), was = touched; touched = new Set();
      try { const m = fn(sp); if (sp.graphics) sp.graphics = Object.assign({}, sp.graphics); if (!opts.ownLayer) layerRules(sp, g0, touched); return m; }
      finally { touched = was; }
    }, what, {quiet: !!opts.quiet}),
    // the look drawn for a scene (the panel's occlusion on takes its strength: graphics aoOn true)
    effective: sp => { const r = resolved(); return SC.effective(sp, r && r.frame && r.frame.kind === 'map' ? sp.objects[r.frame.object] : null); },
    presets: () => SC.presets(true).map(p => p.name), presetAliases: () => SC.PRESET_ALIASES, resetLook: sp => resetLook(sp),
    // the panels' commands (each action shows its command)
    resetView: () => { if (!applied) throw new Error('nothing open'); S.unfocus(); S.viewer.view('z'); S.frame(); },
    exportSettings: ex => exportSettings(ex), copyImage: w => copyPicture(w),
    sequence: on => { const s0 = $('#seqstrip'); s0.hidden = !on; $('#vseq').setAttribute('aria-pressed', String(on)); try { localStorage.setItem('celeris-studio-seq', on ? '1' : '0'); } catch (x) { /* none */ } renderSequence(); return `sequence strip ${on ? 'shown' : 'hidden'}`; },
    scenes: () => ((sources && sources.scenes) || []).map(x => x.name), openScene: name => openScene(name, true),
    deleteScene: async name => { await api('/api/project/studio/scene/delete', {name}); await loadSources(); return `scene ${name} deleted`; },
    cartoonDefaults: look => MG.cartoonOf({style: look}),
    // the states of multi-model objects as resolved {k: {n, ids, shown, missing}} (studiostates.js)
    statesOf: () => { const r = resolved(), out = {}; ((r && r.objects) || []).forEach((o, k) => { if (o && o.states) out[k] = o.states; }); return out; },
    // objects shown at state s: quiet - the page's spec and the scene's atoms only (a play, a movie's step), else a change
    stateSet: (ks, st, quiet) => stateSet(ks, st, quiet), stateBars: () => renderStateBars(),
    maxObjects: 32,
    // a model's copies as resolved (assemblies, crystal, copies) and the scene's warnings about it (studiosym.js)
    copiesOf: k => { const r = resolved(); return r && r.objects && r.objects[k] ? r.objects[k] : null; },
    warningsOf: k => { const r = resolved(), nm = r && r.objects && r.objects[k] && r.objects[k].name; if (!r || !nm) return [];
      return (r.warnings || []).filter(w => w.startsWith(nm + ': ') && /assembl|symmetr|symexp|mates|cell|copies|centre|center|crystal/.test(w)); },
    defaultAttribute: k => (AT ? AT.defaultAttribute(resolved(), k) : undefined),
    // the scene's graphics for a command to write into: a copy that records each key set or deleted (layerRules)
    graphics: sp => {
      const t = touched, P = new Proxy(Object.assign({}, sp.graphics || {}), {
        set(o, k, v) { if (t) t.add(k); o[k] = v; return true; }, deleteProperty(o, k) { if (t) t.add(k); delete o[k]; return true; }});
      sp.graphics = P; return P;
    },
    objects: () => spec.objects.map((o, i) => ({type: o.type, name: nameOf(i), style: o.style, alignment: o.alignment || null})),
    // a placement's types, membranes and tomograms (the molecules command names them by key or name)
    placement: i => { const f = placeFrame(i); return f ? {types: f.types.map(t => ({key: t.key, label: t.label})), segments: f.segments.map(g => ({key: g.key, label: g.label})), units: f.units.map(u => u.name)} : null; },
    viewAxis: () => viewAxis(),
    // graphics reset [all]: the preset's look again (the scene's own settings dropped), or every setting as a new scene's
    resetGraphics: all => ctx.change(sp => {
      if (all) { resetAllLook(sp); if (applied) S.unfocus(); }     // (and a residue's focus: its neighbours in sticks, the rest faded)
      else resetLook(sp);
      return all ? `graphics as a new scene's: ${sp.render_mode}, no added lights, no focus or fog, no path tracing` : `graphics: the preset's (${sp.render_mode || 'none'})`;
    }, 'look'),
    open: (x, flag, extra) => open(x, flag, extra), fit: () => { if (!applied) throw new Error('nothing open'); S.unfocus(); S.frame(); },
    unfocus: () => { if (!applied) throw new Error('nothing open'); return S.unfocus(); },
    focus: q => focusSel(q),
    // a standard view (view top ...): the scene's axes seen from that side, the camera's distance and centre kept
    orient: side => { if (!applied) throw new Error('nothing open'); const h = Math.SQRT1_2;
      S.viewer.orientation = {front: [0, 0, 0, 1], back: [0, 1, 0, 0], top: [-h, 0, 0, h], bottom: [h, 0, 0, h], left: [0, -h, 0, h], right: [0, h, 0, h]}[side]; },
    // the view's axes in the scene's (Å) frame: x right, y up, z toward the viewer (light N move ... screen true)
    screenAxes: () => { if (!applied) throw new Error('nothing open'); const R = S.viewer.camera().rot; return [[R[0], R[1], R[2]], [R[3], R[4], R[5]], [R[6], R[7], R[8]]]; },
    // the centre of a selection's atoms in the lights' frame (light N at spec)
    pointOf: sel => {
      const list = S.select(sel), T = S.trace, pts = [];
      if (T) for (let i = 0; i < T.n_atoms; i++) if (list[T.res[i]]) pts.push(i);
      if (!pts.length) throw new Error(`${sel}: nothing selected`);
      const vb = window.CelerisModelGeom.voxToBox(S.viewer.head);
      return S.aOfBox([0, 1, 2].map(a => pts.reduce((s0, i) => s0 + T.xyz[3 * i + a] * vb.s[a] + vb.o[a], 0) / pts.length));
    },
    // the shown models' ligands (studioligsite.js): residues of the kind ligands that are no ion or water (glycans when
    // asked), each with its command spec (#N/ with several models, as selText writes them), Studio text and heavy atoms
    ligands: (o = {}) => {
      const T = S.trace; if (!T) return [];
      const L = S.select('ligands'), I = S.select('ions'), W = S.select('waters'), Gl = S.select('glycans'), R = T.residues;
      const nObj = spec.objects.filter(x => x.type === 'model').length, n = new Int32Array(R.key.length), out = [];
      for (let i = 0; i < T.n_atoms; i++) n[T.res[i]]++;
      for (let r = 0; r < R.key.length; r++) {
        if (!L[r] || I[r] || W[r] || (Gl[r] && !o.glycans) || (spec.objects[R.obj[r]] || {}).visible === false) continue;
        const pre = nObj > 1 ? `#${R.obj[r] + 1}/` : '';
        out.push({object: R.obj[r], chain: String(R.chain0[r]), num: String(R.num[r]), name: String(R.name[r] || ''), atoms: n[r], order: out.length,
          spec: `${nObj > 1 ? pre : '/'}${R.chain0[r]}:${R.num[r]}`, text: `${pre}${R.chain0[r]}:${R.num[r]}`});
      }
      return out;
    },
    // a selection's atoms: their centre (Å) and reach (Å: 95 % of them within it of the centre) - the ligand site's slab
    siteOf: sel => {
      const s = S.select(sel), T = S.trace, hd = S.viewer && S.viewer.head; if (!T || !hd) return null;
      const vb = window.CelerisModelGeom.voxToBox(hd), perA = vb.s[0] / (hd.apix_file || 1), pts = [];
      for (let i = 0; i < T.n_atoms; i++) if (s[T.res[i]]) pts.push([0, 1, 2].map(a => T.xyz[3 * i + a] * vb.s[a] + vb.o[a]));
      if (!pts.length) return null;
      const c = [0, 1, 2].map(a => pts.reduce((s0, p) => s0 + p[a], 0) / pts.length);
      const dA = pts.map(p => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) / perA).sort((x, y) => x - y);
      return {center: S.aOfBox(c), reach: dA[Math.floor(0.95 * (dA.length - 1))], atoms: pts.length};
    },
    turn: (ax, deg) => { if (!applied) throw new Error('nothing open'); S.viewer.turn(deg * Math.PI / 180, {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1]}[ax]); },
    // move / zoom / view center / view camera (the mouse's moves logged as these: viewState, viewWatch)
    moveView: (dx, dy) => { if (!applied) throw new Error('nothing open'); const k = boxPerA(), p = S.viewer.state.pan; S.viewer.setPan(p[0] + dx * k, p[1] + dy * k); },
    zoomView: f => { if (!applied) throw new Error('nothing open'); S.viewer.setDist(S.viewer.state.dist / f); },
    centreView: c => { if (!applied) throw new Error('nothing open'); S.viewer.setCenter(S.boxOfA(c)); S.viewer.setPan(0, 0); },
    setView: cam => {
      if (!applied) throw new Error('nothing open');
      const k = boxPerA(), v = S.viewer;
      if (cam.rotation) v.orientation = cam.rotation;
      if (cam.center) v.setCenter(S.boxOfA(cam.center));
      if (cam.shift) v.setPan(cam.shift[0] * k, cam.shift[1] * k);
      if (cam.distance != null) v.setDist(cam.distance * k);
    },
    exportPng: async o => {
      saveExport();
      const ex = spec.export, w0 = ex.width, h0 = ex.height, w = o.width || (o.height ? Math.round(o.height * w0 / h0) : w0), h = o.height || Math.round(w * h0 / w0);
      const url = await exportPng({width: w, height: h, samples: o.samples || ex.samples || 0, background: o.transparent ? 'transparent' : ($('#rexbg').value || SC.effective(spec).background || 'shown'),
        fit: ex.fit, dpi: ex.dpi, name: o.name, supersample: o.supersample, trace: o.trace != null ? o.trace : ($('#rtrace').checked ? true : null)});
      if (!url) throw new Error(`the export did not finish: ${$('#rnote').textContent || 'an export is running'}`);
      return `saved ${o.name} (${w} × ${h} px)`;
    },
    lightPreset: k => (V.LIGHT_PRESETS || {})[k] || null,
    // a new light (studio newLight): in front of the view's centre, or off the atoms of a selection (their centre, toward the viewer)
    newLight: (kind, sel, dist) => {
      if (!applied || !S.viewer) throw new Error('nothing open');
      let at = null;
      if (sel) {
        const list = S.select(sel), T = S.trace, pts = [];
        if (T) for (let i = 0; i < T.n_atoms; i++) if (list[T.res[i]]) pts.push(i);
        if (!pts.length) throw new Error(`light: ${sel}: nothing selected`);
        const hd = S.viewer.head, vb = window.CelerisModelGeom.voxToBox(hd), c = [0, 1, 2].map(a => pts.reduce((s0, i) => s0 + T.xyz[3 * i + a] * vb.s[a] + vb.o[a], 0) / pts.length);
        const R = S.viewer.camera().rot; at = {position: S.aOfBox(c), normal: [R[6], R[7], R[8]]};
      }
      const L = newLight(kind, at);
      if (dist != null && L.position) { const d = L.position.map((v, i) => v - L.target[i]), n = Math.hypot(...d) || 1; L.position = L.target.map((t, i) => +(t + d[i] / n * dist).toFixed(2)); }
      return L;
    },
    // the chosen interface (web/studioiflabels.js commands): as resolved, its geometry (centre in A, reach), the view
    iface: () => (resolved() && resolved().interface) || null,
    ifaceGeom: () => { const G = applied ? ifGeom() : null; return G ? {center: G.center, reach: G.reach} : null; },
    // (the interface's recipes, studioiflabels: the camera edge-on / face-on as one view camera line, the point the view
    // centres on for its slab and depth fog - worked out on the view and the view put back: nothing moves until the
    // commands run)
    ifaceCamera: mode => ifaceTry(G => { const turned = ifOrient(G, mode); ifFrame(G); return {line: CMD.cameraLine(viewState()), turned}; }),
    ifaceCentre: () => ifaceTry(G => { ifCentre(G); return viewState().center; }),
    // the depth extent along the view of the drawn atoms or a selection's (clip around; the Graphics panel's ranges)
    clipExtent: t => (applied && S.clipExtent ? S.clipExtent(t || null) : null),
    // a recipe's commands (studiocmd runLines): each logged '→ line' and run; one undo step, one redraw at the end
    expand: (lines, cx) => expand(lines, cx || ctx),
    saveScene, select: q => selectText(q), selection: () => selText(), undo, redo,
    // a measurement's value as drawn (web/studioannot.js), else why it has none; every value by id
    annotValue: id => { const r = S.annotations; if (!r) return null; const v = r.values.find(x => x.id === id); return v ? v.text : r.warnings.find(w => w.startsWith(id + ':')) || null; },
    annotValues: () => Object.fromEntries(((S.annotations || {}).values || []).map(v => [v.id, v.text])),
    // the analyses (web/studioanalysis.js): a result once the scene drawn has it; as it is now
    analysisResult: id => S.analysisWait(id), analysisNow: id => (S.analysis ? S.analysis.get(id) : null),
    // the roving detail: page state, never the scene's (o null: off; at: a residue's Studio text to centre on)
    rovingDetail: (o, at) => {
      if (!applied || !S.trace) throw new Error('nothing open');
      const was = S.detailState;
      if (!o) { if (!was.on) return 'roving detail was off'; S.detail(null); renderDetail(); return 'roving detail off: the scene as it was'; }
      const r = at != null ? S.residueOf(at) : -1;
      if (at != null && r < 0) throw new Error(`roving detail at: no residue ${at}`);
      S.detail(Object.assign({}, was.on ? {radius: was.radius, interactions: was.interactions, fade: was.fade, style: was.style, which: was.which, atoms: was.atoms, lengths: was.lengths} : {}, o), r >= 0 ? r : null);
      renderDetail();
      const d = S.detailState;
      return at != null ? `roving detail at ${at}: within ${d.radius} Å` : `roving detail on: within ${d.radius} Å of the centre, ${d.interactions.map(x => ({hbonds: 'hydrogen bonds', salt: 'salt bridges', contacts: 'contacts'}[x])).join(', ')}${d.fade ? ', the rest faded' : ''} (a middle click centres on a residue; Esc ends; not saved with the scene - roving detail keep)`;
    },
    rovingDetailNow: () => { const d = S.detailState; return d.on ? {radius: d.radius, interactions: d.interactions, fade: d.fade, style: d.style, which: d.which, atoms: d.atoms, lengths: d.lengths} : null; },
    rovingDetailKeep: () => {
      const d = S.detailState; if (!d.on || !d.residues.length) return null;
      const Rr = S.trace.residues, multi = spec.objects.length > 1;
      const sel = d.residues.map(r => `${multi ? '#' + (Rr.obj[r] + 1) + '/' : ''}${Rr.chain0[r]}:${Rr.num[r]}`).join(', ');
      return {select: sel, n: d.residues.length, salt: d.interactions.includes('salt'), contacts: d.interactions.includes('contacts'), style: d.style, which: d.which, atoms: d.atoms, lengths: d.lengths};
    },
    // the sequence viewer (web/studioseq.js): the alignment of the scene drawn; a Pfam seed saved in the project
    sequenceResult: async () => { if (!SQV) return null; renderSequence(); await SQV.load(); return SQV.error ? {error: SQV.error} : SQV.data ? {result: SQV.data} : null; },
    fetchAlignment: async acc => { const d = await api('/api/project/studio/sequence/fetch', {pfam: acc}); await loadSources(); return `${d.sequences} sequences, ${d.columns} columns, saved as ${d.name}`; },
    attributes: () => (resolved() && resolved().attributes) || null,           // (studioattr.js commands)
    align: o => AL.run(o), alignReset: k => AL.reset(k),                       // (studioalign.js: the align command)
    // a model's drawn atoms' centre (A): move #N / turn #N turn about it unless given a centre (studiofit.js)
    objectCentre: k => {
      const T = S.trace, hd = S.viewer && S.viewer.head; if (!T || !hd) throw new Error(`#${k + 1}: not drawn yet (give center x,y,z)`);
      const R = T.residues.obj, ap = hd.apix_file || T.apix || 1, o = hd.origin || [0, 0, 0], s0 = [0, 0, 0]; let n = 0;
      for (let i = 0; i < T.n_atoms; i++) if (R[T.res[i]] === k) { for (let a = 0; a < 3; a++) s0[a] += T.xyz[3 * i + a]; n++; }
      if (!n) throw new Error(`#${k + 1}: no atoms drawn`);
      return s0.map((v, a) => +(o[a] + ap * v / n).toFixed(3));
    },
    selectOp: (op, arg) => (op === 'save' ? saveSelection(arg) : op === 'add' || op === 'subtract' || op === 'intersect' ? combine(op, arg) : selectOp(op, arg)),
    ssSelection, savedSelection, nameSelection: (name, text) => { checkNamed(name, text); return change(sp => { sp.selections = Object.assign({}, sp.selections, {[name]: text}); return `selection ${name}: ${text}`; }, 'name'); },
    colour: name => { colourCanvas.fillStyle = '#010203'; colourCanvas.fillStyle = name; const c = colourCanvas.fillStyle; return c === '#010203' || !/^#[0-9a-f]{6}$/i.test(c) ? null : c; },
    // the colour drawn at a selection's first residue, before the fade (color /B like /A)
    colourAt: q => { if (!S.trace) return null; const s = S.select(q); const r = s.findIndex(v => v); return r < 0 ? null : (S.residueBase(r) || S.residueColour(r)); },
    // the user's colour themes (studio_colour.py: the Celeris folder's studio-themes.json)
    themes: () => myThemes(true),
    saveTheme: async (name, theme) => { const r = await api('/api/project/studio/themes/save', {name, theme}); themeCache = null; return r; },
    deleteTheme: async name => { const r = await api('/api/project/studio/themes/delete', {name}); themeCache = null; return !!r.ok; },
  };
  // suggestions (web/studiosuggest.js): a small model learned in this browser from the commands run here (stored
  // under SUG_KEY; nothing is sent anywhere), ranking recipes and the user's own commands by the command before, the
  // scene and what is typed - a command's start, or plain words ("white background")
  const SUG = window.CelerisStudioSuggest, SUG_KEY = 'celeris-studio-suggest-v1';
  let sugModel = null; try { sugModel = SUG && JSON.parse(store(SUG_KEY) || 'null'); } catch (e) { sugModel = null; }
  if (SUG && !SUG.usable(sugModel)) sugModel = SUG.empty();
  let sugList = [], sugIdx = -1, sugQuery = '', fromPhrase = '', staged = '';
  const KIND_NAMES = ['protein', 'nucleic', 'water', 'ion', 'sugar', 'ligand'];
  let kindsOf = {trace: null, set: new Set(), chains: []}, lastRun = '';
  function sceneInfo() {
    const T = S.trace;
    if (T && kindsOf.trace !== T) {
      const set = new Set(); try { for (const c of window.CelerisModelGeom.kinds(T)) set.add(KIND_NAMES[c]); } catch (e) { /* no kinds */ }
      kindsOf = {trace: T, set, chains: [...new Set(T.residues.chain0)].slice(0, 50)};
    }
    let sel = false; try { sel = !!selText(); } catch (e) { sel = false; }
    return {objects: ctx.objects(), kinds: T ? kindsOf.set : new Set(), chains: T ? kindsOf.chains : [], selection: sel, commands: CMD.COMMANDS, interface: !!spec.interface,
      raytrace: !!spec.raytrace || ((spec.graphics || {}).raytrace === 'progressive'), prev: lastRun,
      lights: (spec.lights || []).map(l => ({kind: l.kind, intensity: l.intensity ?? 1})), key: (spec.graphics || {}).key ?? 1, colour: ctx.colour};
  }
  let sugUsage = null;
  function drawSug() {
    const box = $('#cmdsug'); if (!box) return;
    const u = sugUsage;
    box.hidden = !sugList.length && !u;
    // the command's usage (SUG.usage): its syntax, what it does, examples to put into the line, the specification forms
    // the syntax with the options given dimmed and the one waiting for its value marked; a line saying what it takes
    const marked = u ? (u.used || []).reduce((h, k) => h.replace(new RegExp('\\[' + k + '\\s[^\\]]*\\]'), m => `<span class="ugu">${m}</span>`),
      esc(u.syntax)).replace(u.expect ? new RegExp('<span class="ugu">(\\[' + u.expect.name + '\\s[^\\]]*\\])</span>') : /^\b$/, '<b class="ugn">$1</b>') : '';
    const head = u ? `<div class="ug"><code class="ugs">${marked}</code>` +
      (u.expect ? `<div class="ugw">now: <b>${esc(u.expect.name)}</b> - ${esc(u.expect.hint)}</div>` : '') +
      (u.short ? `<div class="ugt">→ <code>${esc(u.short)}</code></div>` : u.error && u.read ? `<div class="ugt bad">understood: ${esc(u.read)} - ${esc(u.error)}</div>` : '') +
      `<div class="uga">${esc(u.about)}</div>` +
      ((u.sentences || []).length ? `<div class="ugx">say ${u.sentences.map(([x, k]) => `<button type="button" class="quiet ex" data-ex="${esc(x)}" title="→ ${esc(k)}">${esc(x)}</button><code class="ugk">→ ${esc(k)}</code>`).join(' ')}</div>` : '') +
      (u.what ? `<div class="ugp"><b>What:</b> ${esc(u.what)}</div>` : '') +
      (u.examples.length ? `<div class="ugx">e.g. ${u.examples.map(x => `<button type="button" class="quiet ex" data-ex="${esc(x)}">${esc(x)}</button>`).join(' ')}</div>` : '') +
      (u.spec ? `<div class="ugp"><b>Atoms:</b> ${esc(u.spec)}</div>` : '') + '</div>' : '';
    box.innerHTML = head + sugList.map((s, i) => `<div class="sg${i === sugIdx ? ' on' : ''}" data-i="${i}" role="option" aria-selected="${i === sugIdx}"><code>${esc(s.line.trim() + (s.arg ? ' …' : ''))}</code>${s.why ? `<span>${esc(s.why)}</span>` : ''}</div>`).join('');
    box.querySelectorAll('.sg').forEach(d => { d.onmousedown = ev => { ev.preventDefault(); takeSug(+d.dataset.i, true); }; });
    box.querySelectorAll('.ex').forEach(b => { b.onmousedown = ev => { ev.preventDefault(); const el = $('#cmd');
      el.value = b.dataset.ex; staged = ''; fromPhrase = ''; el.focus(); refreshSug(); }; });    // (into the line, not run)
  }
  function refreshSug() {
    if (!SUG) return;
    sugQuery = $('#cmd').value;
    try { const info = sceneInfo(); sugList = SUG.suggest(sugQuery, sugModel, info, 5);
      sugUsage = SUG.usage ? SUG.usage(sugQuery, CMD.COMMANDS, info) : null; }
    catch (e) { sugList = []; sugUsage = null; console.warn(e); }
    sugIdx = -1; drawSug();
  }
  const closeSug = () => { sugList = []; sugUsage = null; sugIdx = -1; drawSug(); };
  // a suggestion taken: into the line (run at once when chosen with Enter or a click and it needs nothing more)
  function takeSug(i, run) {
    const s = sugList[i]; if (!s) return;
    const el = $('#cmd'), q = sugQuery;
    fromPhrase = q && !SUG.VERBS.has((CMD.tokens(q)[0] || '').toLowerCase()) ? q : '';
    el.value = s.arg ? s.line : s.line.trim(); staged = el.value; closeSug(); el.focus();
    if (run && !s.fill) { el.value = ''; command(s.line).catch(() => {}); }
    else if (run && !s.arg) logLine(`${s.line.trim()}: press Enter to run`, 'ok');
    else if (s.arg) refreshSug();                       // (a parameter filled in: what comes next)
  }
  function learnSug(line, prev, said) {
    if (!SUG) return;
    try {
      SUG.learn(sugModel, line, Object.assign(sceneInfo(), {prev}), said || fromPhrase || null);
      if (sugModel.n % 10 === 0) SUG.prune(sugModel);
      store(SUG_KEY, JSON.stringify(sugModel));
    } catch (e) { console.warn(e); }
    fromPhrase = '';
  }
  // ---------------------------------------------------------------- the view's mouse moves as commands
  // (turning, shifting, zooming are logged as commands) One gesture - a drag, a pinch, a wheel burst
  // (ends after 300 ms without a wheel event), a click that centres (its flight) - from the camera at its start to the
  // camera once it rests: ONE line (studiocmd viewLine: turn, move, zoom, view center or view camera) in the log and the
  // history, which typed from the start gives the end view. Commands' own view changes are not watched: a command
  // closes a gesture first (viewFlush). Nothing for a click that moves nothing.
  const boxPerA = () => { const a = S.boxOfA([0, 0, 0]), b = S.boxOfA([1, 0, 0]); return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) || 1; };
  function viewState() {
    const v = S.viewer; if (!applied || !v || !v.head) return null;
    const k = boxPerA(), st = v.state;
    return {rotation: [...v.orientation], center: S.aOfBox(st.ctr), shift: [st.pan[0] / k, st.pan[1] / k], distance: st.dist / k};
  }
  let gesture = null;                          // {cam0, ptrs, timer, last, t0}
  const downPtrs = new Set();                  // (the view's pointers down now, gesture or not)
  const sameView = (a, b) => !!a && !!b && JSON.stringify(a) === JSON.stringify(b);
  function viewBegin() {
    if (!gesture) { const c = viewState(); if (!c) return null; gesture = {cam0: c, ptrs: new Set(), timer: 0, last: null, t0: 0}; }
    clearTimeout(gesture.timer); return gesture;
  }
  function viewSoon(ms) { if (!gesture) return; clearTimeout(gesture.timer); gesture.t0 = performance.now(); gesture.last = null; gesture.timer = setTimeout(viewSettle, ms); }
  function viewSettle() {                      // (the end: the camera the same on two looks 60 ms apart, or 3 s on)
    const g = gesture; if (!g || g.ptrs.size) return;
    const c = viewState();
    if (sameView(c, g.last) || performance.now() - g.t0 > 3000) viewFlush(c);
    else { g.last = c; g.timer = setTimeout(viewSettle, 60); }
  }
  function viewFlush(c) {
    const g = gesture; if (!g) return;
    clearTimeout(g.timer); gesture = null;
    const line = CMD.viewLine ? CMD.viewLine(g.cam0, c || viewState()) : '';
    if (!line) return;
    logLine('› ' + line, 'in view');
    sessionLog.push(line);
    if (MOV) MOV.recorded([line]);
    if (hist[hist.length - 1] !== line) { hist.push(line); hist = hist.slice(-200); store(HIST_KEY, JSON.stringify(hist)); }
    hpos = hist.length; lastRun = line;
  }
  function viewWatch() {
    const host = $('#vp'); if (!host) return;
    const inView = e => e.target && e.target.tagName === 'CANVAS';
    host.addEventListener('pointerdown', e => { if (!inView(e)) return; downPtrs.add(e.pointerId); if (viewBegin()) gesture.ptrs.add(e.pointerId); }, true);
    const up = e => { downPtrs.delete(e.pointerId); if (gesture && gesture.ptrs.delete(e.pointerId) && !gesture.ptrs.size) viewSoon(60); };
    window.addEventListener('pointerup', up, true); window.addEventListener('pointercancel', up, true);
    host.addEventListener('wheel', e => { if (inView(e) && !e.defaultPrevented && viewBegin()) viewSoon(300); }, {capture: true, passive: true});
    host.addEventListener('dblclick', e => { if (inView(e) && viewBegin()) viewSoon(60); }, true);
    for (const t of ['gesturestart', 'gesturechange', 'gestureend']) host.addEventListener(t, () => { if (viewBegin()) viewSoon(t === 'gestureend' ? 60 : 300); }, true);
  }
  // quiet: a panel's command of the screen's or the lights' settings (its changes S.quiet - no restyle)
  // script: a line of a command script (studioscript.js) - logged '› line' (class sc), not in the history or the session log
  async function command(line, {quiet = false, script = false} = {}) {
    line = String(line || '').trim(); if (!line) return '';
    // (a gesture before it: its line first - the command's own moves are not one; a drag still held goes on as a new
    // gesture from the view the command leaves)
    let held = null;
    if (gesture) { held = gesture.ptrs.size ? new Set(gesture.ptrs) : null; viewFlush(); }
    const wid = workStart(line.length > 48 ? line.slice(0, 47) + '…' : line);
    try { return await commandRun(line, quiet, script); }
    finally {
      workEnd(wid);
      const still = held ? [...held].filter(id => downPtrs.has(id)) : [];
      if (still.length && !gesture && viewBegin()) for (const id of still) gesture.ptrs.add(id);
    }
  }
  async function commandRun(line, quiet, script) {
    const cx = quiet ? Object.assign({}, ctx, {change: (fn, what, o = {}) => ctx.change(fn, what, Object.assign({}, o, {quiet: true}))}) : ctx;
    logLine('› ' + line, script ? 'in sc' : 'in');
    const prev = hist[hist.length - 1] || '';
    if (!script && hist[hist.length - 1] !== line) { hist.push(line); hist = hist.slice(-200); store(HIST_KEY, JSON.stringify(hist)); }
    if (!script) hpos = hist.length;
    // (the session's log, kept as run: the line first - the startup script an open runs comes after it -, taken out
    // again when it fails; a script that ran to its end stands for its lines, one that failed leaves those that ran)
    const at = sessionLog.length; sessionLog.push(line);
    // a sentence (web/studiosentence.js): its precise commands shown and run; the model learns those, with the sentence's words
    try {
      const r = SENT ? await SENT.runLine(line, cx, sceneInfo(), t => logLine(t, 'tr')) : {message: await CMD.run(line, cx), commands: [line]};
      if (r.message) logLine(r.message, 'ok');
      if (SCR && SCR.collapses(line)) sessionLog.length = at + 1;
      let p = lastRun || prev;
      for (const c of r.commands) { learnSug(c, p, c !== line ? line : null); p = c; }
      lastRun = r.commands[r.commands.length - 1] || lastRun;
      // (movie record: the commands make the movie - a script's lines, each recorded as it ran, not its run line)
      if (MOV) MOV.recorded(SCR ? r.commands.filter(c => !SCR.runsScript(c)) : r.commands);
      return r.message;
    }
    catch (e) { logLine(e.message, 'bad'); fromPhrase = ''; if (sessionLog[at] === line) sessionLog.splice(at, 1); throw e; }
    finally { if (document.activeElement === $('#cmd')) refreshSug(); }
  }
  $('#cmd').oninput = () => { if ($('#cmd').value !== staged) { fromPhrase = ''; staged = ''; } refreshSug(); };   // (a staged phrase's words go only with that line)
  $('#cmd').onfocus = () => refreshSug();
  $('#cmd').onblur = () => closeSug();
  $('#cmd').onkeydown = e => {
    const el = e.target, open = sugList.length > 0;
    if (e.key === 'Enter') {
      if (open && sugIdx >= 0) { e.preventDefault(); takeSug(sugIdx, true); return; }
      // plain words, not a command: the best suggestion goes into the line to be checked and run with Enter again
      const first = (CMD.tokens(el.value)[0] || '').toLowerCase();
      const reads = SENT && SENT.startsWithVerb(el.value) && !!SENT.parse(el.value, sceneInfo()).commands;
      if (open && el.value.trim() && !SUG.VERBS.has(first) && !reads) { e.preventDefault(); takeSug(0, false); logLine(`suggested for "${sugQuery.trim()}": press Enter to run`, 'ok'); return; }
      const v = el.value; el.value = ''; closeSug(); command(v).catch(() => {});
    }
    else if (e.key === 'ArrowDown' && open && (sugIdx >= 0 || !el.value || hpos >= hist.length)) { e.preventDefault(); sugIdx = Math.min(sugList.length - 1, sugIdx + 1); drawSug(); }
    else if (e.key === 'ArrowUp' && open && sugIdx >= 0) { e.preventDefault(); sugIdx--; drawSug(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); if (hpos > 0) { hpos--; el.value = hist[hpos] || ''; closeSug(); } }
    else if (e.key === 'ArrowDown') { e.preventDefault(); if (hpos < hist.length) { hpos++; el.value = hist[hpos] || ''; closeSug(); } }
    else if (e.key === 'Tab') {
      e.preventDefault();
      if (open && sugIdx >= 0) { takeSug(sugIdx, false); return; }
      const first = (CMD.tokens(el.value)[0] || '').toLowerCase();
      if (open && el.value.trim() && !SUG.VERBS.has(first) && !CMD.complete(el.value, ctx).length) { takeSug(0, false); return; }
      const c = CMD.complete(el.value, ctx); if (!c.length) return;
      const t = CMD.tokens(el.value), cur = /\s$/.test(el.value) ? '' : (t[t.length - 1] || '');
      let pre = c[0]; for (const x of c) while (!x.toLowerCase().startsWith(pre.toLowerCase())) pre = pre.slice(0, -1);
      const base = el.value.slice(0, el.value.length - cur.length);
      if (c.length === 1) el.value = base + c[0] + ' ';
      else { if (pre.length > cur.length) el.value = base + pre; logLine(c.join('  '), 'ok'); }
      refreshSug();
    } else if (e.key === 'Escape') { if (open) closeSug(); else el.blur(); }
  };

  // ---------------------------------------------------------------- keys
  document.addEventListener('keydown', e => {
    const typing = e.target && (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable);
    if (e.key === 'Escape') {
      if (!$('#helpm').hidden) { help(false); return; }
      if (!$('#alnm').hidden) { $('#alnm').hidden = true; return; }
      if (tool) { setTool(tool); return; }
      if (!typing && selRes.size) { selectText(''); return; }
      if (!typing && applied && S.focused >= 0) { command('focus off').catch(() => {}); return; }   // (then the residue's focus)
    }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === 'z' || e.key === 'Z' || e.key === 'y')) {
      if (typing && e.target.id !== 'cmd') return;
      e.preventDefault();
      command(e.key === 'y' || e.shiftKey ? 'redo' : 'undo').catch(() => {});
      return;
    }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    if (cmdPanel.key(e)) { e.preventDefault(); return; }
    if (e.key === '?') { e.preventDefault(); help(true); }
    else if (e.key === '/' || e.key === ':') { e.preventDefault(); $('#cmd').focus(); }
    else if (e.key === 'f' || e.key === 'F') { if (applied) command('view').catch(() => {}); }
  });

  // ---------------------------------------------------------------- the view as text (web/viewmatrix.js)
  // a set view is exported as it is (fit to visible off); ?view= (or #view=) in the address is set after the first draw
  const VM = window.CelerisViewMatrix.bind({viewer: () => S.viewer, model: () => S.model,
    frame: () => { const f = (resolved() || {}).frame, T = S.trace; return f && f.origin ? {origin: f.origin, apix: f.apix} : T ? {origin: T.origin, apix: T.apix} : null; },
    fingerprint: () => { const f = (resolved() || {}).frame || {}, T = S.trace, hd = (S.viewer && S.viewer.head) || {};
      return {atoms: T ? T.n_atoms : 0, map: f.kind === 'map' && hd.box ? {box: hd.box, apix: hd.apix_file} : null}; },
    // a view's clip through the clip commands (logged; the scene keeps it): planes, a slab (its planes), a section; none
    planes: true,
    setClip: cl => {
      const P = SC.planesOf(spec.clip);
      if (!cl && !spec.clip) return;
      if (cl && cl.mode === 'planes' && P && P.front === (cl.front ?? null) && P.back === (cl.back ?? null)) return;
      const line = !cl ? 'clip off' : cl.mode === 'planes' ? `clip front ${cl.front ?? 'off'} back ${cl.back ?? 'off'}`
        : cl.mode === 'slab' ? `clip slab thickness ${Math.max(1, cl.thick)} depth ${cl.depth}` : cl.mode === 'section' ? `clip section thickness ${Math.max(1, cl.thick)} depth ${cl.depth}` : '';
      if (line) command(line).catch(() => {});
    },
    // the view's lens into the scene (a saved scene and the next restyle keep it), the export as the view is
    applied: v => {
      $('#rfit').checked = false;
      spec.graphics = Object.assign({}, spec.graphics, {projection: v.projection}, v.projection === 'perspective' ? {fov: v.fov} : {});
      draw();
    },
    // the scene as shown (its objects' files), not the address it was opened with
    link: text => window.CelerisViewMatrix.sceneLink(location.href, ((resolved() || {}).objects || []).map(o => o.path), text)});
  VM.panel($('#vmat'));
  if (AL) AL.mount({api, change, spec: () => clone(spec), resolved, nameOf, toast, status, esc, $, loadAttr});
  // ---------------------------------------------------------------- movies, morphs, fades (web/studiomovie.js, studiomorph.js)
  // A movie playing or rendering changes the scene frame by frame without undo steps (its start is put back first);
  // typed, a morph's set-up and a fade's end are one undo step each
  function movieOfScene() {
    const st = MOV.state; if (!st.script.length) return {};
    const S0 = st.settings, out = {script: st.script.slice(), fps: S0.fps, width: S0.width, height: S0.height, quality: S0.quality, samples: S0.samples, name: S0.name};
    if (S0.trace != null) out.trace = S0.trace;
    if (S0.supersample > 1) out.supersample = S0.supersample;
    if (S0.denoise === 'temporal') out.denoise = 'temporal';
    if (st.start) out.start = Object.assign(clone(st.start.spec), {camera: st.start.box});
    return {movie: out};
  }
  // a scene opened replaces the movie too: one without a movie leaves none (the last scene's script, start and
  // settings do not carry over), one with a movie sets every setting it does not name back to the default
  function movieFromScene(m) {
    Object.assign(MOV.state.settings, clone(MOV_DEFAULTS));
    if (!m || !(m.script || []).length) { MOV.load([], null); MOV.state.start = null; return; }
    for (const k of ['fps', 'width', 'height', 'quality', 'samples', 'trace', 'supersample', 'denoise', 'name']) if (m[k] != null) MOV.state.settings[k] = m[k];
    const st = m.start ? {spec: Object.assign(clone(m.start), {camera: undefined}), camera: null, box: m.start.camera || null} : null;
    if (st) delete st.spec.camera;
    MOV.load(m.script, st);
  }
  if (MOV) {
    const playing = () => MOV.mode !== 'idle';
    const setQuiet = async fn => { fn(spec); await draw(); };
    const putBox = c => { const v = S.viewer; if (!c || !v) return; v.orientation = c.quat; v.setCenter(c.center); v.setPan(c.pan[0], c.pan[1]); v.setDist(c.dist); };
    let frameTrace = null;
    MOV.mount({
      run: line => command(line), api, url: withProject, log: (t, c) => logLine(t, c || 'ok'),
      // (a movie played or rendered: the undo steps its commands made dropped, one step back to the scene before it)
      undoMark: () => ({n: undoStack.length, snap: snap()}),
      // (nothing changed - a seek back to where it was - leaves the history and redo as they were)
      undoRestore: m => {
        if (!m || undoStack.length < m.n) return;
        const same = snap() === m.snap;
        if (same && undoStack.length === m.n) return;
        undoStack.length = m.n;
        if (!same) { if (undoStack[undoStack.length - 1] !== m.snap) undoStack.push(m.snap); if (undoStack.length > 60) undoStack.shift(); redoStack.length = 0; }
        syncUndo();
      },
      clearFades: () => { for (const k of S.fades.keys()) S.fade(k, null); },
      // the states of multi-model objects (studiostates.js: state #1 1-10 frames 40 in a movie; the Morph states row)
      statesInfo: () => Object.entries(ctx.statesOf()).map(([k, v]) => ({k: +k, n: v.n, name: nameOf(+k)})),
      stateTargets: sel => { const info = ctx.statesOf(); const ks = sel ? String(sel).split(',').map(x => x.trim().replace(/^#/, '')).filter(Boolean).map(x => +x - 1) : Object.keys(info).map(Number);
        for (const k of ks) if (!info[k] || info[k].n < 2) throw new Error(`state: #${k + 1} has no states`); return ks; },
      stateBegin: (ks, st) => (playing() ? stateSet(ks, st, true) : stateSet(ks, st, false)),
      stateSet: (ks, st) => stateSet(ks, st, true),
      viewer: () => S.viewer, camera: () => viewState(), setCamera: c => ctx.setView(c),
      turn: (ax, d) => ctx.turn(ax, d), move: (dx, dy) => ctx.moveView(dx, dy), zoom: f => ctx.zoomView(f),
      views: () => spec.views || {},
      saveView: name => { if (!applied) throw new Error('nothing open'); return change(sp => { sp.views = Object.assign({}, sp.views, {[name]: viewState()}); return `view ${name} saved (view ${name} frames 60 goes to it)`; }, 'view name'); },
      deleteView: name => { if (!(spec.views || {})[name]) throw new Error(`no view ${name}`); return change(sp => { const v = Object.assign({}, sp.views); delete v[name]; sp.views = v; return `view ${name} deleted`; }, 'view'); },
      snapshotState: async () => { if (!applied) throw new Error('nothing open: open a model or map first'); return {spec: clone(spec), camera: viewState(), box: S.camera()}; },
      restore: async st => {
        for (const k of S.fades.keys()) S.fade(k, null);
        spec = clone(st.spec); fixSel(); await draw();
        if (st.camera) ctx.setView(st.camera); else putBox(st.box);
      },
      morphSetup: async (recipe, s0) => {
        const m = Object.assign({}, recipe, {position: s0 || 0}), info = ctx.statesOf();
        for (const k of m.models) if (!spec.objects[k] || spec.objects[k].type !== 'model') throw new Error(`morph: #${k + 1} is not a model of the scene`);
        (m.states || []).forEach((st, i) => { const k = m.models[i], n = info[k] ? info[k].n : 1;
          if (st != null && st > n) throw new Error(`morph: #${k + 1} has ${n === 1 ? 'one state' : 'states 1 - ' + n}, not ${st}`);
          if (st != null && spec.objects[k].state === 'all') throw new Error(`morph: #${k + 1} shows all its states (state #${k + 1} 1 first)`); });
        for (const k of m.maps || []) if (!spec.objects[k] || spec.objects[k].type !== 'map') throw new Error(`morph maps: #${k + 1} is not a map of the scene`);
        if (playing()) await setQuiet(sp => { sp.morph = m; });
        else await change(sp => { sp.morph = m; return 'morph set up'; }, 'morph');
        const e = S.morphInfo(); if (e && e.error) throw new Error(e.error);
      },
      // (live: a drag of the Movie panel's slider - its panel is not drawn again under the pointer; the change at its end is)
      morphAt: async (s, o) => { if (!spec.morph) throw new Error('no morph in the scene: morph #1 #2 first'); spec.morph.position = s; await S.morphAt(s); if (!(o && o.live)) MOV.render(); },
      morphOff: async () => { if (!spec.morph) return 'no morph'; await change(sp => { delete sp.morph; return 'morph off: the models as they are'; }, 'morph'); return 'morph off'; },
      morphInfo: () => S.morphInfo(),
      morphState: () => { const m = spec.morph; if (!m) return null; const i = S.morphInfo() || {};
        return {models: m.models, states: m.states || null, method: m.method || 'corkscrew', position: +m.position || 0, error: i.error || '',
          label: m.models.map((k, j) => `#${k + 1}${m.states && m.states[j] ? '.' + m.states[j] : ''} ${nameOf(k)}`).join(' → ') + (i.matched ? ` · ${i.matched.map(x => x.residues).join(', ')} residues matched` : '')}; },
      fadeBegin: async (k, dir) => {
        const o = spec.objects[k]; if (!o) throw new Error(`fade: no object #${k + 1}`);
        S.fade(k, dir === 'in' ? 0 : 1);
        if (dir === 'in' && !o.visible) { if (playing()) await setQuiet(sp => { sp.objects[k].visible = true; }); else await change(sp => { sp.objects[k].visible = true; return `#${k + 1} shown`; }, 'fade'); }
      },
      fade: async (k, a, last) => {
        S.fade(k, a);
        if (!last) return;
        if (a <= 0) { if (playing()) await setQuiet(sp => { sp.objects[k].visible = false; }); else await change(sp => { sp.objects[k].visible = false; return `#${k + 1} hidden`; }, 'fade'); }
        S.fade(k, null);
      },
      // a movie's frames: the view sized to the movie's shape once, path traced or not as asked, the tracer's scene built
      // for each frame at once (modelview eagerTrace); frameShot: one frame at the movie's width (studioscene snapshot)
      frameBegin: async ({width, height, trace}) => {
        if (!applied) throw new Error('nothing open');
        const host = $('#vp'), old = {w: host.style.width, h: host.style.height}, vw = S.viewer, was = vw.graphics.raytrace;
        // (the view's CSS size a whole multiple of the picture's shape - 16 x 9 for 1920 x 1080 - so the frames come out at
        // exactly width x height; a shape with no small whole ratio: the nearest)
        const gcd = (a, b) => (b ? gcd(b, a % b) : a), g = gcd(width, height), uw = width / g, uh = height / g;
        const m = Math.floor(Math.min((host.clientWidth || 800) / uw, (host.clientHeight || 600) / uh));
        const k = Math.min((host.clientWidth || 800) / width, (host.clientHeight || 600) / height);
        host.style.width = (m >= 1 ? uw * m : Math.max(16, Math.round(width * k))) + 'px'; host.style.height = (m >= 1 ? uh * m : Math.max(16, Math.round(height * k))) + 'px';
        frameTrace = trace == null ? null : !!trace;
        if (frameTrace != null) vw.setGraphics({raytrace: frameTrace ? 'progressive' : 'off'});
        if (S.model && S.model.eagerTrace) S.model.eagerTrace(true);
        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
        return async () => {
          host.style.width = old.w; host.style.height = old.h; frameTrace = null;
          if (S.model && S.model.eagerTrace) S.model.eagerTrace(false);
          if (S.viewer && S.viewer.graphics.raytrace !== was) S.viewer.setGraphics({raytrace: was});
        };
      },
      lastExport: () => S.lastExport,                  // (a frame's record: traced or not, and why)
      frameShot: async ({width, samples, supersample, signal}) => {
        const vw = S.viewer;
        if (frameTrace != null && (vw.graphics.raytrace === 'progressive') !== frameTrace) vw.setGraphics({raytrace: frameTrace ? 'progressive' : 'off'});
        if (S.model && S.model.eagerTrace) S.model.eagerTrace(true);       // (a restyle may have made a new model view)
        return S.snapshot({width, samples, background: $('#rexbg').value || SC.effective(spec).background || 'shown', rest: false, supersample: supersample || 1, signal, frame: true});
      },
    });
    MOV.panel($('#movie'));
  }
  // the map tools and fitting (studiomaps.js, studiofit.js): what they read of the page
  const drawnMap = () => { const r = resolved(); return r && r.frame && r.frame.kind === 'map' ? r.frame.object : null; };
  const levelOf = k => { const v = S.viewer, hd = v && v.head; return drawnMap() === k && hd ? v.state.iso * (hd.max - hd.min) + hd.min : null; };
  function atomsA(sel) {
    const T = S.trace, hd = S.viewer && S.viewer.head; if (!T || !hd) return [];
    const L = S.select(sel), ap = hd.apix_file || T.apix || 1, o = hd.origin || [0, 0, 0], out = [];
    for (let i = 0; i < T.n_atoms; i++) if (L[T.res[i]]) out.push([0, 1, 2].map(a => +(o[a] + ap * T.xyz[3 * i + a]).toFixed(3)));
    return out;
  }
  if (MP) MP.mount({api, change, spec: () => clone(spec), resolved, status, levelOf, atomsA,
    segState: () => MP.segInfo(S.viewer),
    selectRegions: (k, ids) => { if (drawnMap() !== k) throw new Error('segment select: the map must be the drawn one'); const m = MP.selectRegions(S.viewer, ids); renderSettings(); return m; },
    regionMask: async (k, ids, name) => {
      const r = resolved(), hd = S.viewer && S.viewer.head, sg = spec.objects[k].segment; if (drawnMap() !== k || !hd || !sg) throw new Error('segment mask: the segmented map must be the drawn one');
      const fo = spec.objects[k], bf = MP.bfacOf(fo), out = await api('/api/project/studio/segment/mask', {map: r.frame.path, crop: {crop_start: hd.crop_start, crop_size: hd.crop_size, shape: hd.shape},
        level: sg.level, regions: sg.regions || 0, smooth: sg.smooth || 0, filt: bf || fo.lowpass ? [bf, fo.lowpass || 0] : null, shown_smooth: !!hd.smooth_a, keep: ids, name});
      loadSources().catch(() => {});
      return `regions ${ids.join(', ')} saved as a mask: ${out.path} (${out.voxels.toLocaleString()} voxels)`;
    }});
  if (FT) FT.mount({api, command: line => command(line), change, spec: () => clone(spec), resolved, S, status, toast, $, esc, nameOf, vp: $('#vp'), levelOf, drawnMap,
    aPerPx: H => { const c = S.viewer.camera(); return 2 * c.dist / (c.focal || 1.8) / Math.max(H, 1) / boxPerA(); },
    onMode: () => { renderSettings(); }});
  // a click on a segmented map's surface (no atom under it): that region selected (Shift: added or taken away)
  (function regionClicks() {
    const vp = $('#vp'); let down = null;
    vp.addEventListener('pointerdown', e => { down = e.button === 0 && !tool && !(FT && FT.mode) ? {x: e.clientX, y: e.clientY, t: performance.now()} : null; }, true);
    vp.addEventListener('pointerup', e => {
      const d = down; down = null; const k = drawnMap();
      if (!d || !MP || k == null || !spec.objects[k] || !spec.objects[k].segment || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4 || performance.now() - d.t > 600) return;
      if (S.model && S.model.pickAt && S.model.pickAt(e.clientX, e.clientY) >= 0) return;
      const at = S.surfaceAt(e.clientX, e.clientY), id = at ? MP.regionAt(S.viewer, at.box) : 0;
      const st = MP.segInfo(S.viewer); if (!st) return;
      const s0 = new Set(st.selected);
      if (!id) { if (s0.size && !e.shiftKey) command(`segment #${k + 1} select none`).catch(() => {}); return; }
      if (e.shiftKey) { if (s0.has(id)) s0.delete(id); else s0.add(id); } else { s0.clear(); s0.add(id); }
      command(`segment #${k + 1} select ${s0.size ? [...s0].join(',') : 'none'}`).catch(() => {});
    }, true);
  })();
  VM.fromUrl(() => applied && !busy && drawn > 0 && S.viewer && S.viewer.head, out => status(out.error ? `view in the address: ${out.error}` : out.warning || 'view set from the address', !!out.error));

  // ---------------------------------------------------------------- start
  async function start() {
    syncUndo(); showSelection(); syncGraphics();
    await projectReady;                              // (none named: the open one, else the Studio's own)
    try { await loadSources(); } catch (e) { status(e.message, true); $('#hint').textContent = e.message; return; }
    if (SCR) api('/api/project/studio/startup').then(d => { startupInfo = d; renderScripts(); }).catch(() => {});
    if (qs.get('scene')) return openScene(qs.get('scene'));
    const load = (qs.get('load') || '').split(',').map(s => s.trim()).filter(Boolean), objs = [];
    // ?job=<number>[,...]: jobs of the project (the dashboard's Open in Studio); a number is never an entry id here
    for (const x of (qs.get('job') || '').split(',').map(s => s.trim()).filter(Boolean)) {
      const id = parseInt(x, 10), m = sources.models.some(j => j.job === id), v = sources.maps.some(j => j.job === id);
      const pl = (sources.placements || []).some(j => j.job === id);
      if (pl) objs.push(placementObject(id));
      if (m) objs.push({model: {job: String(id)}});
      if (v) objs.push({map: {job: String(id)}, visible: !m});
      if (!m && !v && !pl) status(`Job ${x} is not a finished job with a model, a map or placed molecules.`, true);
    }
    for (const x of load) {
      try {
        if (isEntry(x)) objs.push(...await fetchEntry(isEmdb(x) ? x.toUpperCase().replace(/^EMD-?/, 'EMD-') : x, qs.get('map') === '1'));
        else if (/\.(mrc|map|ccp4)$/i.test(x)) objs.push({map: {path: x}});
        else if (/\.(cif|mmcif|pdb|ent)$/i.test(x)) objs.push({model: {path: x}});
        else status(`${x}: not an entry id or a model / map file`, true);
      } catch (e) { status(e.message, true); toast(e.message); }
    }
    if (objs.length) await add(objs); else renderSide();
  }
  lightPointer(); clipWheel(); viewWatch();      // (clipWheel first: a wheel it takes - defaultPrevented - is no view gesture)
  selectionPointer(); sequencePointer(); selectionPanel();
  $('#iffocus').onclick = () => ifRun('interface focus');
  window.celerisStudio = {get scene() { return S; }, get selected() { return [...selRes].sort((x, y) => x - y); }, spec: () => clone(spec), apply: openSpec, add, exportPng, exportTab, draw, command, change,
    get lastExport() { return S.lastExport; },
    select: selectText, get selection() { return selText(); }, undo, redo,
    get busy() { return busy > 0; }, get drawn() { return drawn; }, get movie() { return MOV; }};
  start();
})();
