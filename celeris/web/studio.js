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
//   window.celerisStudio = {scene, spec(), apply(spec), add(obj), exportPng(opts), command(line), result(line) -> {status:
//     done | warning | refused, message, warnings}, lastResult, draw, busy, drawn}
//
// The page is one script in twelve files. The eleven before this one each hold one function,
// window.CelerisStudioParts.pageX(page), with a section of the script as it was; this file, the last, runs them in
// order between its first lines and its last ones, so the page starts in one go as one script did (no handler or
// timer of an early part runs before a later part is there). A page lists the files in this order
// (webfiles.STUDIO_JS; tests/test_script_parts.py):
//   stpstate.js     the spec, the scene engine, undo, change(), draw, side lists      pageState(page)
//   stpopen.js      sources, entries, files, attributes, alignments                  pageOpen(page)
//   stpobjects.js   the object list, a model's rows, settings, a placement's panel    pageObjects(page)
//   stpmaps.js      a map's panel, chain rows, finishes, the tool tabs                pageMaps(page)
//   stpgraphics.js  the Graphics panel, looks and presets                             pageGraphics(page)
//   stpselect.js    selections, the sequence, roving, the ligand site, style rules    pageSelect(page)
//   stpannot.js     labels, distances, the colour key, interfaces                     pageAnnot(page)
//   stplights.js    lights, fog, clipping, the interface's view                       pageLights(page)
//   stpexport.js    scenes, scripts, the export, the view's toolbar                   pageExport(page)
//   stpcommand.js   panel widths, the command panel and line, suggestions, keys       pageCommand(page)
//   stpmovie.js     the view as text, movies and morphs, the maps' and fit panels     pageMovie(page)
//   studio.js       the page's helpers (api, toast, busy, theme), the parts above, the start, window.celerisStudio
// The parts share one object, `page`: a part's first lines take the earlier parts' names (const {...} = page), its
// last give its own (Object.assign(page, {...})). A name of a LATER part is written page.name where it is used; a
// variable that is set after it is made (spec, selRes, tool, busy ...) stays a variable of the part that declares
// it, which gives the others page.name as a getter / setter of it (Object.defineProperties).
(function () {
  'use strict';
  const page = {};                                  // what the page's parts share (the header: how)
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
  const status = (t, err) => { const s = $('#status'); s.textContent = t || ''; s.classList.toggle('err', !!err); s.classList.remove('warn'); s.title = t || ''; };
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
    if (page.spec.objects.length && page.spec.colors && page.spec.colors.bg === before) { page.spec.colors.bg = themeBg(); page.draw(); }     // (the background that followed the page keeps following it)
  };

  Object.assign(page, {withProject, hdr, $, esc, hex6, clone, SC, CMD, SENT, V, AT, AL, SY, MOV, MOV_DEFAULTS, STS,
    SCR, store, projectReady, workStart, workEnd, api, status, toast, busyOn, busyOff, themeBg});
  Object.defineProperties(page, {
    busyN: {get: () => busyN, set: v_ => { busyN = v_; }},
  });
  const PARTS = window.CelerisStudioParts;          // the parts (the header: the list), run here in order, as one script
  delete window.CelerisStudioParts;
  PARTS.pageState(page); PARTS.pageOpen(page); PARTS.pageObjects(page); PARTS.pageMaps(page);
  PARTS.pageGraphics(page); PARTS.pageSelect(page); PARTS.pageAnnot(page); PARTS.pageLights(page);
  PARTS.pageExport(page); PARTS.pageCommand(page); PARTS.pageMovie(page);
  const {S, syncUndo, undo, redo, change, draw, renderSide, loadSources, placementObject, add, isEmdb, isEntry,
    fetchEntry, syncGraphics, selText, showSelection, selectText, selectionPointer, sequencePointer, selectionPanel,
    ifRun, clipWheel, lightPointer, renderScripts, openSpec, openScene, exportPng, exportTab, viewWatch,
    command} = page;
  // ---------------------------------------------------------------- start
  async function start() {
    syncUndo(); showSelection(); syncGraphics();
    await projectReady;                              // (none named: the open one, else the Studio's own)
    try { await loadSources(); } catch (e) { status(e.message, true); $('#hint').textContent = e.message; return; }
    if (SCR) api('/api/project/studio/startup').then(d => { page.startupInfo = d; renderScripts(); }).catch(() => {});
    // (the working scene this browser keeps of the project - stpexport restoreWorking: opened again when the address
    // names nothing to open; else the scene the address opens becomes it, the one before kept apart once)
    if (qs.get('scene')) { await openScene(qs.get('scene')); return page.restoreWorking({explicit: true}); }
    const load = (qs.get('load') || '').split(',').map(s => s.trim()).filter(Boolean), objs = [];
    const jobs = (qs.get('job') || '').split(',').map(s => s.trim()).filter(Boolean);
    // ?job=<number>[,...]: jobs of the project (the dashboard's Open in Studio); a number is never an entry id here
    for (const x of jobs) {
      const id = parseInt(x, 10), m = page.sources.models.some(j => j.job === id), v = page.sources.maps.some(j => j.job === id);
      const pl = (page.sources.placements || []).some(j => j.job === id);
      if (pl) objs.push(placementObject(id));
      if (m) objs.push({model: {job: String(id)}});
      if (v) objs.push({map: {job: String(id)}, visible: !m});
      if (!m && !v && !pl) status(`Job ${x} is not a finished job with a model, a map or placed molecules.`, true);
    }
    for (const x of load) {
      try {
        if (isEntry(x)) objs.push(...await fetchEntry(isEmdb(x) ? x.toUpperCase().replace(/^EMD-?/, 'EMD-') : x, qs.get('map') === '1'));
        else if (/\.(mrc|map|ccp4)$/i.test(x)) objs.push({map: {path: x}, name: x.split(/[\\/]/).pop()});
        else if (/\.(cif|mmcif|pdb|ent)$/i.test(x)) objs.push({model: {path: x}, name: x.split(/[\\/]/).pop()});
        else status(`${x}: not an entry id or a model / map file`, true);
      } catch (e) { status(e.message, true); toast(e.message); }
    }
    // (finally: the working scene kept from now on even when an entry of the address failed to open)
    try { if (objs.length) await add(objs); else renderSide(); }
    catch (e) { status(e.message, true); }
    finally { await page.restoreWorking({explicit: !!(load.length || jobs.length)}); }
  }
  lightPointer(); clipWheel(); viewWatch();      // (clipWheel first: a wheel it takes - defaultPrevented - is no view gesture)
  selectionPointer(); sequencePointer(); selectionPanel();
  $('#iffocus').onclick = () => ifRun('interface focus');
  // The 3D view's and the ray tracers' programs compiled while the page is idle (volume.js prewarm, as the dashboard
  // does): a Studio opened by a link or a bookmark compiled every program at its first view and its first traced
  // picture. Not on the page a render is made in (view.html does not load this file)
  if (window.CelerisVolume && window.CelerisVolume.prewarm) {
    setTimeout(() => (window.requestIdleCallback || (f => setTimeout(f, 0)))(() => {
      window.CelerisVolume.prewarm().then(r => { if (/[?&]rtdebug=1\b/.test(location.search)) console.log('[rt] warm-up', r); });
    }, {timeout: 15000}), 3000);
  }
  window.celerisStudio = {get scene() { return S; }, get selected() { return [...page.selRes].sort((x, y) => x - y); }, spec: () => clone(page.spec), apply: openSpec, add, exportPng, exportTab, draw, command, change,
    result: (line, o) => page.commandResult(line, o), get lastResult() { return page.lastResult; },
    get lastExport() { return S.lastExport; },
    select: selectText, get selection() { return selText(); }, undo, redo,
    get busy() { return page.busy > 0; }, get drawn() { return page.drawn; }, get movie() { return MOV; }};
  start();
})();
