// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 1 of studio.js: the scene's state and what follows a change (pageState(page), run by
// studio.js) - the spec, the scene engine, undo / redo, change(fn), draw, the side panels' lists (analysis, roving
// detail, colours, geometry) and a pick in the view (onPick: the engine takes it when it is made).
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageState = function (page) {
  'use strict';
  const {withProject, $, esc, clone, SC, CMD, AL, MOV, workStart, workEnd, api, status, toast, busyOn,
    busyOff} = page;
  // ---------------------------------------------------------------- state, undo
  const IFL = window.CelerisStudioIfLabels;       // the interface's labels and commands (web/studioiflabels.js)
  const SPEC_VERSION = 16;                         // = viewspec.SPEC_VERSION (tests/test_studio_maps.py checks it)
  let sources = null, spec = blank(), selObj = -1, tool = '', pick1 = null, ifList = null, ifObj = -1, applied = false, exporting = null;
  let selRes = new Set(), selAtoms = null, lastTrace = null;      // (the selection: its residues and atoms - stpselect.js)
  // a new scene starts in Crisp (not the viewer's own look); a scene
  // opened keeps its own preset, none included (openSpec)
  function blank() { return {objects: [], reps: [], labels: [], distances: [], interface: null, graphics: {}, render_mode: 'crisp', version: SPEC_VERSION}; }
  const S = SC.create($('#vp'), {api, url: withProject, onPick, onDouble: (r, e) => page.onDouble(r, e),
    onAnalysis: () => renderAnalysis(), onDetail: () => renderDetail(), onMiddle: r => { if (r == null || r < 0 || !S.trace) return false; const w = resSpec(r); page.command(`roving detail at ${w}`).then(() => fogFollow({spec: w}), () => {}); return true; },
    onCentred: r => { if (S.trace) fogFollow({spec: resSpec(r)}); }, onStatus: t => { if (t) { status(t); if (page.busyN) $('#busyt').textContent = t[0].toUpperCase() + t.slice(1); } }});
  const resolved = () => S.resolved;
  const nameOf = i => { const r = resolved(); return (r && r.objects[i] && r.objects[i].name) || (spec.objects[i] && spec.objects[i].name) || `object ${i + 1}`; };
  const undoStack = [], redoStack = [];
  let group = null;                               // a recipe running (expand): its commands' changes one undo step, one draw
  const snap = () => JSON.stringify(spec);
  function pushUndo() { undoStack.push(snap()); if (undoStack.length > 60) undoStack.shift(); redoStack.length = 0; syncUndo(); }
  function syncUndo() { $('#undo').disabled = !undoStack.length; $('#redo').disabled = !redoStack.length; }
  // (a step that changed the selection alone - spec selection: the selection set again, nothing drawn anew)
  const selOnly = (a, b) => { const x = Object.assign({}, a, {selection: ''}), y = Object.assign({}, b, {selection: ''}); return JSON.stringify(x) === JSON.stringify(y); };
  async function undo() {
    if (!undoStack.length) return 'nothing to undo';
    redoStack.push(snap()); const next = JSON.parse(undoStack.pop());
    if (applied && selOnly(next, spec)) { spec = next; syncUndo(); page.restoreSelection(); return 'selection undone'; }
    spec = next; fixSel(); syncUndo(); await draw(); page.syncRender(); return 'undone';   // (the export panel too: its values are the scene's)
  }
  async function redo() {
    if (!redoStack.length) return 'nothing to redo';
    undoStack.push(snap()); const next = JSON.parse(redoStack.pop());
    if (applied && selOnly(next, spec)) { spec = next; syncUndo(); page.restoreSelection(); return 'selection redone'; }
    spec = next; fixSel(); syncUndo(); await draw(); page.syncRender(); return 'redone';
  }
  // the selection changed (stpselect.js): an undo step of its own and the scene's spec selection, nothing drawn anew (a
  // recipe's: part of its one step)
  function selChange(text) {
    const t = String(text || '');
    if ((spec.selection || '') === t) return;
    if (!group) pushUndo();
    spec.selection = t; S.selection = t;
  }
  const fixSel = () => { if (selObj >= spec.objects.length) selObj = spec.objects.length - 1; };
  $('#undo').onclick = () => page.command('undo').catch(() => {}); $('#redo').onclick = () => page.command('redo').catch(() => {});
  // the last model closed: what was attached to its atoms goes with it - analyses, labels, layers, annotations placed
  // on atoms, the interface, the colour fade, a fog about residues, distances, the sequence viewer's alignment, a morph -
  // so the model opened next starts clean (before, the closed model's hydrogen bonds were computed again on the next
  // model). The scene's look (graphics, lights, colours, clip, saved views, named selections) stays. A model closed
  // while others stay: annotations naming it (#0 once closed - studiocmd removeObjects) go, and those built on them.
  const modelsIn = sp => (sp.objects || []).filter(o => o && o.type === 'model').length;
  const onAtoms = v => {                            // (an annotation's place or definition reads atoms: a selection or an atom)
    if (Array.isArray(v)) return v.some(onAtoms);
    if (!v || typeof v !== 'object') return false;
    return Object.entries(v).some(([k, x]) => ((k === 'select' || k === 'atom') && typeof x === 'string') || (x && typeof x === 'object' && onAtoms(x)));
  };
  const refsOf = v => {                             // (the annotations an annotation is built on: {ref: id})
    if (Array.isArray(v)) return v.flatMap(refsOf);
    if (!v || typeof v !== 'object') return [];
    return Object.entries(v).flatMap(([k, x]) => (k === 'ref' && typeof x === 'string' ? [x] : x && typeof x === 'object' ? refsOf(x) : []));
  };
  const namesClosed = v => {
    if (Array.isArray(v)) return v.some(namesClosed);
    if (!v || typeof v !== 'object') return false;
    return Object.entries(v).some(([k, x]) => ((k === 'select' || k === 'atom') && typeof x === 'string' && /(^|[\s,~(])#0\b/.test(x)) || (x && typeof x === 'object' && namesClosed(x)));
  };
  function dropAttached(next, prev) {
    if (!modelsIn(prev) || modelsIn(next) >= modelsIn(prev)) return;
    const none = !modelsIn(next);
    let ann = (next.annotations || []).filter(a => !(none ? onAtoms(a) : namesClosed(a)));
    for (;;) {                                      // (built on one that went: goes too)
      const ids = new Set(ann.map(a => a.id)), keep = ann.filter(a => refsOf(a).every(r => ids.has(r)));
      if (keep.length === ann.length) break;
      ann = keep;
    }
    if (next.annotations || ann.length) next.annotations = ann;
    if (!none) return;
    next.analysis = []; next.labels = []; next.reps = []; next.distances = []; next.interface = null;
    for (const k of ['nucleotides', 'comparisons', 'attributes']) if (Array.isArray(next[k]) && next[k].length) next[k] = [];
    // (a map's zone about atoms of the closed model, or its colour zone: the map shown whole, coloured by every atom)
    for (const o of next.objects || []) { if (o && o.zone) delete o.zone; if (o && o.model_select) delete o.model_select; }
    if (next.coloring && next.coloring.fade) { next.coloring = Object.assign({}, next.coloring); delete next.coloring.fade; }
    if (next.focus_fog && next.focus_fog.select) next.focus_fog = null;
    delete next.sequence_view; delete next.morph;
    // (the views the ligand site and the interface keep to go back to: theirs, gone with them)
    if (next.views) next.views = Object.fromEntries(Object.entries(next.views).filter(([k]) => !/^before-(ligand-site(\.fit)?|interface(\.fit)?(\.clip)?(\.fog)?)$/.test(k)));
  }
  // objects about to be closed while a movie uses the scene: a movie being rendered refuses (its frames would come from
  // another scene); one playing, or timed commands running, stop first
  const closing = next => !!MOV && !(page.movieLine > 0) && (next.objects || []).length < (spec.objects || []).length;
  async function movieBeforeClose() {
    if (MOV.mode === 'render') throw new Error('a movie is being rendered from this scene: stop it first (movie stop), then close');
    if (MOV.mode === 'play' && MOV.state.abort) {
      MOV.state.abort.abort();
      for (let k = 0; k < 200 && MOV.mode !== 'idle'; k++) await new Promise(r => setTimeout(r, 25));
    }
    if (MOV.liveStop) MOV.liveStop();
  }
  // a change of the scene: fn(next spec) -> message; applied on a copy (a failing change leaves the scene as it was)
  async function change(fn, what = '', {quiet = false} = {}) {
    if (group) { const next = clone(spec), msg = fn(next); dropAttached(next, spec); if (closing(next)) await movieBeforeClose(); spec = next; group.dirty = true; return msg || what; }   // (a recipe's: expand draws once)
    let next = clone(spec), msg = fn(next);
    dropAttached(next, spec);
    if (closing(next)) {                            // (a movie stopped first: the change made again on the scene it left)
      await movieBeforeClose();
      next = clone(spec); msg = fn(next); dropAttached(next, spec);
    }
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

  let busy = 0, drawn = 0, drawError = null, movieLine = 0;   // (movieLine: stpmovie.js counts the lines it runs)
  async function draw() {
    busy++;
    const first = !applied && spec.objects.length, wid = workStart('Updating the scene');
    if (first) busyOn('Preparing the scene…');
    try { await drawNow(); } finally { busy--; drawn++; workEnd(wid); if (first) busyOff(); }
  }
  async function drawNow() {
    $('#hint').hidden = !!spec.objects.length;
    drawError = null;
    if (!spec.objects.length) { S.dispose(); applied = false; renderSide(); if (page.autosaveSoon) page.autosaveSoon(); return; }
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
    // (the selection of the spec on the atoms drawn now: a new trace, or an undo step that changed it with the scene)
    if (S.trace !== lastTrace || (spec.selection || '') !== page.selShown) { lastTrace = S.trace; page.restoreSelection(); }
    page.renderSequence(); page.renderSaved(); page.renderRoving();
    renderSide();
    if (!drawError && page.autosaveSoon) page.autosaveSoon();       // (the working scene kept by this browser: stpexport.js; not a scene that failed to draw)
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
    page.renderObjects(); page.renderReps(); page.renderAnn(); renderGeom(); page.renderIfModels(); page.renderIfDetail(); page.syncGraphics(); if (AL) AL.render(); renderColours(); renderAnalysis(); renderDetail(); if (MOV) MOV.render(); page.renderLigSite();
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
    ANL.panel(box, {spec: () => spec, run: line => page.command(line), state: id => (an ? an.get(id) : null),
      selection: () => { try { return page.selText(); } catch (e) { return ''; } }, status: (t, bad) => status(t, bad),
      residueText: r => (R && r < R.key.length ? page.residueText(r) : String(r)), residueName: r => (R && r < R.key.length ? String(R.name[r]) : ''),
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
    return line ? page.command(line, {quiet: true}).catch(() => {}) : Promise.resolve();
  }
  const viewFollow = (what, target) => page.command(`view ${what}`).then(() => fogFollow(target), () => {});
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
    $('#rdon').onchange = () => page.command($('#rdon').checked ? detailLine() : 'roving detail off').catch(() => {});
    for (const id of ['#rdr', '#rdint', '#rdfade']) $(id).onchange = () => { if ((S.detailState || {}).on) page.command(detailLine()).catch(() => {}); };
    $('#rdkeep').onclick = () => page.command('roving detail keep').catch(() => {});
    $('#rdstyle').onchange = () => page.command(`roving detail label style ${$('#rdstyle').value === 'res3' ? 'Arg256' : {res1: 'R256', 'chain-num-res': '"B 256 ARG"', 'res3-chain': '"Arg256 (B)"', 'chain-res1': 'B:R256'}[$('#rdstyle').value]}`).catch(() => {});
    $('#rdwhich').onchange = () => page.command(`roving detail label labels ${$('#rdwhich').value}`).catch(() => {});
    $('#rdatoms').onchange = () => page.command(`roving detail label atoms ${$('#rdatoms').checked}`).catch(() => {});
    $('#rdlen').onchange = () => page.command(`roving detail label lengths ${$('#rdlen').checked}`).catch(() => {});
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && (S.detailState || {}).on && !e.target.closest('input, textarea, select')) page.command('roving detail off').catch(() => {}); });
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
    for (const c of [page.cmdSpec(t), /^#\d+\//.test(t) || /^[*~]/.test(t) ? t : '/' + t, t]) {
      if (!c || c === 'sel' || /\s/.test(c)) continue;
      try { if (CMD.toSelect(CMD.parseSpec(c)) === t) return c; } catch (e) { /* not a specification */ }
    }
    return null;
  }
  // a panel change no command expresses exactly (a selection text no specification gives): done as before, the log says so
  const noCommand = (what, fn, name) => change(fn, name).then(m => { page.logLine(`(${what}: no command gives exactly this - done in the panel)`, 'ok'); return m; });
  const resSpec = r => { const Rr = S.trace.residues; return `#${(Rr.obj[r] || 0) + 1}/${Rr.chain0[r]}:${Rr.num[r]}`; };   // (the model named: the same chain and number in another model is not this residue)
  function renderColours() {
    const box = $('#colours'); if (!SCol || !box || box.closest('.pane').hidden) return;
    SCol.panel(box, {spec: () => spec, run: line => page.command(line), selection: () => { try { return page.selText(); } catch (e) { return ''; } },
      selSpec: () => page.cmdSpec(), objects: () => page.ctx.objects(), nameOf, status: (t, bad) => status(t, bad), themes: () => myThemes(),
      chains: k => page.chainsOf(k).map(x => ({id: x.id, kind: x.kind, n: x.nKind, entity: x.entity, colour: S.residueColour(x.r0)})),
      tool: t => { page.setTool(t); renderColours(); }, toolNow: () => tool});
  }
  // markers, axes, planes and measurements (web/studioannot.js: the Labels tab's own part)
  function renderGeom() {
    const A = window.CelerisStudioAnnot; if (!A || !$('#annot')) return;
    A.panel($('#annot'), {spec: () => spec, change, values: () => S.annotations, selection: () => { try { return page.selText(); } catch (e) { return ''; } },
      run: line => page.command(line), status: (t, bad) => status(t, bad)});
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
      page.setSel([r], page.selMode(e)); return;                   // (a click replaces, Shift adds, Ctrl / Cmd toggles)
    }
    if (tool === 'label') { const t = page.residueText(p.residue), line = page.labelLine(t); if (line) page.command(line).catch(() => {}); else noCommand('the label', sp => { sp.labels = (sp.labels || []).concat([{select: t}]); }, 'label'); return; }
    if ((tool === 'take' || tool === 'paint') && SCol) {     // the eyedropper: take a residue's colour, or give it the tab's
      const r = p.residue; if (r == null || r < 0) return;
      if (tool === 'take') {
        const c = S.residueBase(r) || S.residueColour(r); if (!c) return;
        SCol.setCurrent(c); page.logLine(`colour of ${resSpec(r)}: ${c}`, 'ok'); page.setTool('take'); renderColours(); return;
      }
      page.command(`color ${resSpec(r)} ${SCol.current}`).catch(() => {}); return;
    }
    if (!p.atom) return;
    const a = S.atomText(p.atom.atom);
    // (the atoms as the command names them, /A:161@NZ, when that gives them back exactly)
    const atomSpec = t => { const m = /^(#\d+\/)?([^:]+):([^:]+):(.+)$/.exec(t); if (!m) return null; const w = `${m[1] || '/'}${m[2]}:${m[3]}@${m[4]}`; try { return CMD.toAtom(w) === t ? w : null; } catch (e) { return null; } };
    if (tool === 'angle' || tool === 'dihedral') {   // three / four atoms: measure angle | dihedral (an annotation; the log shows it)
      const need = tool === 'angle' ? 3 : 4, w = atomSpec(a);
      if (!w) { status(`${a}: no specification names this atom alone`, true); return; }
      if (page.pickN.includes(w)) return;
      page.pickN.push(w);
      if (page.pickN.length < need) { const t = `${page.pickN.join(' – ')}: click atom ${page.pickN.length + 1} of ${need}`; $('#mnote').textContent = t; $('#tool').textContent = t; return; }
      const line = `measure ${tool} ${page.pickN.join(' ')}`; page.pickN = [];
      $('#mnote').textContent = ''; $('#tool').textContent = tool === 'angle' ? 'Click three atoms: the angle is at the second (Esc ends)' : 'Click four atoms (Esc ends)';
      page.command(line).catch(() => {}); return;
    }
    if (!pick1) { pick1 = a; $('#mnote').textContent = `${a}: click the second atom`; $('#tool').textContent = `${a}: click the second atom`; return; }
    const b = pick1; pick1 = null;
    $('#mnote').textContent = ''; $('#tool').textContent = 'Click two atoms (Esc ends)';
    // (distance /A:161@NZ /B:22@OD1)
    const wa = atomSpec(b), wb = atomSpec(a);
    if (wa && wb) page.command(`distance ${wa} ${wb}`).catch(() => {});
    else noCommand('the distance', sp => { sp.distances = (sp.distances || []).concat([{a: b, b: a}]); }, 'distance');
  }
  Object.assign(page, {IFL, blank, S, resolved, nameOf, undoStack, redoStack, snap, pushUndo, syncUndo, undo, redo,
    fixSel, change, selChange, draw, renderSide, bondTable, viewFollow, atomsCentre, renderDetail, SCol, myThemes, qw, specFor,
    noCommand, renderColours});
  Object.defineProperties(page, {
    sources: {get: () => sources, set: v_ => { sources = v_; }}, spec: {get: () => spec, set: v_ => { spec = v_; }},
    selObj: {get: () => selObj, set: v_ => { selObj = v_; }}, tool: {get: () => tool, set: v_ => { tool = v_; }},
    pick1: {get: () => pick1, set: v_ => { pick1 = v_; }}, ifList: {get: () => ifList, set: v_ => { ifList = v_; }},
    ifObj: {get: () => ifObj, set: v_ => { ifObj = v_; }},
    applied: {get: () => applied, set: v_ => { applied = v_; }}, drawError: {get: () => drawError, set: v_ => { drawError = v_; }},
    exporting: {get: () => exporting, set: v_ => { exporting = v_; }},
    selRes: {get: () => selRes, set: v_ => { selRes = v_; }}, group: {get: () => group, set: v_ => { group = v_; }},
    selAtoms: {get: () => selAtoms, set: v_ => { selAtoms = v_; }},
    busy: {get: () => busy, set: v_ => { busy = v_; }}, drawn: {get: () => drawn, set: v_ => { drawn = v_; }},
    themeCache: {get: () => themeCache, set: v_ => { themeCache = v_; }},
    movieLine: {get: () => movieLine, set: v_ => { movieLine = v_; }},
  });
};
