// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 9 of studio.js: scenes and pictures (pageExport(page), run by studio.js) - saved scenes and
// scripts, the export's size and settings, exportPng, the clipboard, the view's toolbar.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageExport = function (page) {
  'use strict';
  const {$, esc, clone, SC, MOV, STS, SCR, api, status, blank, S, pushUndo, draw, viewFollow, qw, loadSources,
    buildRender, renderLooks, setGraphic, current, selWord} = page;
  // ---------------------------------------------------------------- scenes
  function renderScenes() {
    const list = (page.sources && page.sources.scenes) || [];
    $('#scenes').innerHTML = list.map(s => `<div class="chip"><span>${esc(s.name)}</span><button data-o="${esc(s.name)}">Open</button><button class="quiet" data-del="${esc(s.name)}" aria-label="delete" ${page.sources.view_only ? 'disabled' : ''}>×</button></div>`).join('')
      || '<span class="muted">No saved scenes.</span>';
    // (scene open NAME, scene delete NAME: the log shows them)
    $('#scenes').querySelectorAll('[data-o]').forEach(b => b.onclick = () => page.command(`scene open ${b.dataset.o}`).catch(() => {}));
    $('#scenes').querySelectorAll('[data-del]').forEach(b => b.onclick = () => {
      if (!confirm(`Delete the scene ${b.dataset.del}?`)) return;
      page.command(`scene delete ${b.dataset.del}`).catch(() => {});
    });
    renderScripts();
  }
  // the project's command scripts (studio/, studio/scripts/) and the user's startup script: every control a command
  function renderScripts() {
    if (!$('#scripts')) return;
    const list = (page.sources && page.sources.scripts) || [], ro = !!(page.sources && page.sources.view_only);
    $('#scripts').innerHTML = list.map(s0 => `<div class="chip"><span title="${esc(s0.path)}">${esc(s0.name)}</span><button data-run="${esc(s0.path)}" title="run ${esc(s0.path)}">Run</button><button class="quiet" data-sdel="${esc(s0.path)}" aria-label="delete" ${ro ? 'disabled' : ''}>×</button></div>`).join('')
      || '<span class="muted">No scripts in the project\'s studio/ folder.</span>';
    $('#scripts').querySelectorAll('[data-run]').forEach(b => b.onclick = () => page.command(`run ${qw(b.dataset.run)}`).catch(() => {}));
    $('#scripts').querySelectorAll('[data-sdel]').forEach(b => b.onclick = () => {
      if (!confirm(`Delete the script ${b.dataset.sdel}?`)) return;
      page.command(`script delete ${qw(b.dataset.sdel)}`).catch(() => {});
    });
    $('#scrsave').disabled = ro;
    const st = page.startupInfo, n = st && SCR ? SCR.parse(st.text || '').lines.length : 0;
    $('#startuprow').innerHTML = `<label class="muted" style="min-width:0" title="${esc(st ? st.path : 'studio_startup.cxc in your Celeris folder')}"><input type="checkbox" id="stupon" ${st && st.on ? 'checked' : ''} ${ro || !n ? 'disabled' : ''}> Startup script</label>
      <span class="muted">${st ? `${n} command${n === 1 ? '' : 's'}` : ''}</span><button id="stupsave" class="quiet" ${ro ? 'disabled' : ''} title="The session's log as the startup script: startup save">Use the log</button><button id="stupclear" class="quiet" ${ro || !n ? 'disabled' : ''} title="startup clear">Clear</button>`;
    $('#stupon').onchange = e => page.command(`startup ${e.target.checked ? 'on' : 'off'}`).catch(() => {});
    $('#stupsave').onclick = () => page.command('startup save').catch(() => {});
    $('#stupclear').onclick = () => page.command('startup clear').catch(() => {});
  }
  $('#scrsave').onclick = () => { const n = $('#scrname').value.trim(); if (!n) { status('give the script a name', true); return; } page.command(`save script ${qw(n)}`).catch(() => {}); };
  async function openSpec(sp) {
    if (page.spec.objects.length) pushUndo();
    if (STS && STS.stopPlay) STS.stopPlay();   // (a state playback writes to the models it was started on: not to the new scene's)
    // (an imported scene keeps its version - none: an old scene, migrated by the server; graphics and raytrace stay two
    // layers, raytrace over graphics: the panel's edits clear the same keys in it - ctlSet)
    page.spec = Object.assign(blank(), {render_mode: null}, clone(sp)); page.applied = false; page.selObj = page.spec.objects.length ? 0 : -1; page.ifList = null;
    // (old names: their new ones - viewspec.py CHOICE_ALIASES; a scene file of this computer is not normalised by the server)
    if (page.spec.render_mode) page.spec.render_mode = SC.presetKey(page.spec.render_mode);
    if (page.spec.look === 'classic') page.spec.look = 'dim_rim';
    if (page.spec.chain_colors === 'classic') page.spec.chain_colors = 'named';
    if (page.spec.cartoon_style === 'classic') page.spec.cartoon_style = 'flat_band';
    // (a lens stored with the camera - viewspec camera.projection / fov_deg, the dashboard viewer's form - is Studio's
    // graphics projection / fov: drawn and saved there; the graphics' own, when given, win)
    if (page.spec.camera && (page.spec.camera.projection || page.spec.camera.fov_deg != null)) {
      const g = page.spec.graphics = Object.assign({}, page.spec.graphics);
      if (page.spec.camera.projection && g.projection == null) g.projection = page.spec.camera.projection;
      if (page.spec.camera.fov_deg != null && g.fov == null) g.fov = page.spec.camera.fov_deg;
      page.spec.camera = Object.assign({}, page.spec.camera); delete page.spec.camera.projection; delete page.spec.camera.fov_deg;
    }
    if (MOV) { page.movieFromScene(page.spec.movie); delete page.spec.movie; }   // (the movie's script is the Movie panel's; saved back with the scene)
    if (!sp || !('version' in sp)) delete page.spec.version;
    syncRender();
    await draw();
  }
  // strict: the error thrown (the scene command), else shown
  async function openScene(name, strict = false) {
    try { const rec = await api('/api/project/studio/scene?name=' + encodeURIComponent(name)); $('#scname').value = rec.name; await openSpec(rec.spec); return `scene ${rec.name} opened`; }
    catch (e) { if (strict) throw e; status(e.message, true); return ''; }
  }
  // the scene as saved: the page's spec (its export and other settings made since the last draw) with the view's camera
  const sceneSpec = () => Object.assign(clone(page.spec), {camera: S.camera()}, MOV ? page.movieOfScene() : {});
  async function saveScene(name) {
    name = String(name || '').trim();
    if (!name) throw new Error('give the scene a name');
    if (!page.applied) throw new Error('nothing to save: open a model or map first');
    const d = await api('/api/project/studio/scene/save', {name, spec: sceneSpec()});
    await loadSources();
    return `saved ${d.path}`;
  }
  $('#scsave').onclick = () => { const n = $('#scname').value.trim(); if (!n) { status('give the scene a name', true); return; } page.command(`save ${qw(n + '.json')}`).catch(() => {}); };
  $('#spdown').onclick = () => {
    if (!page.applied) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(sceneSpec(), null, 1)], {type: 'application/json'}));
    a.download = ($('#scname').value.trim() || 'studio_scene') + '.json'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };
  $('#spcopy').onclick = async () => {
    if (!page.applied) return;
    try { await navigator.clipboard.writeText(JSON.stringify(sceneSpec(), null, 1)); status('Scene copied.'); } catch (e) { status('The clipboard is not available here.', true); }
  };
  $('#spfile').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    try { let j = JSON.parse(await f.text()); if (j.spec && j.saved) j = j.spec; await openSpec(j); page.logLine(`(the scene file ${f.name} opened: a file of this computer, no command opens it - save NAME.json keeps it in the project, scene open NAME opens it)`, 'ok'); } catch (err) { status('Not a scene file: ' + err.message, true); }
    e.target.value = '';
  };

  // ---------------------------------------------------------------- the working scene, kept by this browser
  // Every change of the scene, the camera and the selection is written to this browser's storage, one record per project
  // (localStorage 'celeris-studio-working:<project root>'); a page opened without ?scene, ?load or ?job opens it again
  // (restoreWorking, from studio.js start). Start empty (the restore's chip, the Scenes panel) runs close: every model
  // and map closed, an undo step; an empty scene clears the record. Nothing is written into the project: a view-only
  // dashboard keeps its users' working scenes apart, each in their own browser. Records of other projects are dropped,
  // oldest first, when the storage is full (at most AUTO_KEEP of them are kept).
  const AUTO = 'celeris-studio-working:', AUTO_KEEP = 12, AUTO_EVERY = 1500;
  // autoSeen: the record as this page last wrote or read it - an empty scene clears the record only while it is still
  // that one (another tab of the project may have written a newer one meanwhile)
  let autoArmed = false, autoLast = '', autoSeen = null, autoTimer = 0, autoWarned = false, chipTimer = 0;
  const autoKey = () => AUTO + ((page.sources && page.sources.root) || '');
  const storage = () => { try { return window.localStorage; } catch (e) { return null; } };
  function autoRead() {
    const ls = storage(); if (!ls) return null;
    try {
      const raw = ls.getItem(autoKey()), j = JSON.parse(raw || 'null');
      if (!(j && j.spec && Array.isArray(j.spec.objects) && j.spec.objects.length)) return null;
      autoSeen = raw; return j;
    } catch (e) { return null; }
  }
  // the other projects' records, oldest first
  function autoOthers(ls) {
    const out = [];
    for (let i = 0; i < ls.length; i++) {
      const k = ls.key(i); if (!k || !k.startsWith(AUTO) || k === autoKey()) continue;
      let t = 0; try { t = +JSON.parse(ls.getItem(k)).saved || 0; } catch (e) { t = 0; }
      out.push([t, k]);
    }
    return out.sort((a, b) => a[0] - b[0]).map(x => x[1]);
  }
  function autoText() {
    let sel = ''; try { sel = page.selRes && page.selRes.size ? page.selText() : ''; } catch (e) { sel = ''; }
    return JSON.stringify({spec: sceneSpec(), selection: sel});
  }
  // the record written now (not while a draw is on its way: the spec is the one drawn); '' = nothing to keep
  function autoWrite() {
    clearTimeout(autoTimer); autoTimer = 0;
    const ls = storage(); if (!autoArmed || !ls) return;
    if (page.busy) { autosaveSoon(); return; }
    if (!page.spec.objects.length) {
      if (autoLast !== '') { try { if (ls.getItem(autoKey()) === autoSeen) ls.removeItem(autoKey()); } catch (e) { /* (no storage) */ } autoLast = ''; autoSeen = null; }
      return;
    }
    if (!page.applied || page.drawError) return;   // (a scene that did not draw: the record before it stays)
    let body; try { body = autoText(); } catch (e) { return; }
    if (body === autoLast) return;
    const rec = `{"saved":${Date.now()},${body.slice(1)}`;
    for (let k = 0; ; k++) {
      try { ls.setItem(autoKey(), rec); autoLast = body; autoSeen = rec; return; }
      catch (e) {
        const old = autoOthers(ls);
        if (!old.length || k > AUTO_KEEP) {
          if (!autoWarned) { autoWarned = true; status('This browser\'s storage is full: the working scene is not kept for the next visit (save it as a scene to keep it).', true); }
          return;
        }
        try { ls.removeItem(old[0]); } catch (x) { return; }
      }
    }
  }
  function autosaveSoon() { if (autoArmed && !autoTimer) autoTimer = setTimeout(autoWrite, 300); }
  // the camera and the selection change without a draw: looked at every AUTO_EVERY ms; a page left writes at once
  setInterval(() => { if (autoArmed && page.applied && !page.busy && !autoTimer) autoWrite(); }, AUTO_EVERY);
  window.addEventListener('pagehide', () => autoWrite());
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') autoWrite(); });
  function armAutosave() {
    autoArmed = true;
    const ls = storage();
    if (ls) { const old = autoOthers(ls); for (const k of old.slice(0, Math.max(0, old.length - (AUTO_KEEP - 1)))) try { ls.removeItem(k); } catch (e) { /* (no storage) */ } }
    autosaveSoon();
  }
  // a chip over the view: what happened, one button (its action), a close box; gone after a while or with the next change
  function restoreChip(text, button, act) {
    let el = $('#workingchip');
    if (!el) {
      el = document.createElement('div'); el.id = 'workingchip'; el.setAttribute('role', 'status');
      el.style.cssText = 'position:absolute;right:12px;top:54px;z-index:5;background:rgba(14,16,20,.86);color:#ECEEF1;border:1px solid #3A404C;border-radius:8px;padding:3px 4px 3px 9px;font-size:12px;display:flex;gap:8px;align-items:center;max-width:70%';
      ($('#vp').parentElement || document.body).appendChild(el);
    }
    el.innerHTML = `<span>${esc(text)}</span><button id="workingact" style="font-size:11.5px;padding:1px 7px">${esc(button)}</button><button id="workingx" class="quiet" aria-label="close" style="font-size:11.5px;padding:1px 6px">×</button>`;
    el.style.display = 'flex';                      // (an inline display: the hidden attribute would not hide it)
    const hide = () => { el.style.display = 'none'; clearTimeout(chipTimer); };
    $('#workingact').onclick = () => { hide(); act(); };
    $('#workingx').onclick = hide;
    clearTimeout(chipTimer); chipTimer = setTimeout(hide, 30000);
  }
  const startEmpty = () => page.command('close').catch(() => {});
  // a kept record opened: its scene, then its selection; a movie script that no longer reads is left out (said) rather
  // than losing the scene with it. true when the scene was drawn
  async function openRecord(rec) {
    try { await openSpec(rec.spec); }
    catch (e) {
      if (!rec.spec.movie) throw e;
      const sp = Object.assign({}, rec.spec); delete sp.movie;
      const mid = page.undoStack ? page.undoStack.length : null;
      await openSpec(sp);
      // (the undo step the retry made holds the half-opened scene: dropped, Undo goes back to the scene before)
      if (mid != null && page.undoStack.length > mid) { page.undoStack.splice(mid, 1); page.syncUndo(); }
      status(`The kept scene's movie script could not be read and was left out: ${e.message}`, true);
    }
    if (!page.applied) return false;
    if (!sameObjects(rec)) return null;             // (another scene opened meanwhile - a script's apply: it stays)
    try { page.selectText(rec.selection || ''); } catch (e) { /* (the residues are gone) */ }
    return true;
  }
  const sameObjects = rec => JSON.stringify(page.spec.objects.map(o => o.source)) === JSON.stringify(rec.spec.objects.map(o => o.source));
  // the page's start (studio.js): the project's working scene opened again when the address names nothing to open and
  // nothing was opened meanwhile (a script's apply); true when it was. explicit: the address opened something - the
  // record follows the new scene from now on
  async function restoreWorking({explicit = false} = {}) {
    const rec = autoRead();
    if (explicit) {                                 // (the scene before kept apart once: the chip opens it, an undo step)
      const ls = storage();
      if (rec && ls && page.spec.objects.length) {
        try { ls.setItem(autoKey() + ':previous', JSON.stringify(rec)); } catch (e) { /* (no room: not kept) */ }
        restoreChip('The working scene from before is kept.', 'Open it', () => openRecord(rec).then(ok => { if (ok) page.logLine('(the working scene from before opened again: this browser kept it - Undo goes back)', 'ok'); }, e => status(e.message, true)));
      }
      armAutosave(); return false;
    }
    if (!rec || page.spec.objects.length) { armAutosave(); return false; }
    let got = false;
    try { got = await openRecord(rec); } catch (e) { status(e.message, true); }
    if (got === null || (!page.applied && page.spec.objects.length && !sameObjects(rec))) { armAutosave(); return false; }
    if (!page.applied) {                            // (a file of it gone, a job deleted: said; the record kept until a change)
      autoLast = '\u0000';                         // (Start empty clears it)
      restoreChip('The last working scene could not be opened.', 'Start empty', startEmpty);
      armAutosave(); return true;
    }
    try { autoLast = autoText(); } catch (e) { autoLast = ''; }
    page.logLine('(the last working scene of this project opened again: this browser keeps it - Start empty closes everything)', 'ok');
    restoreChip('The last working scene was opened again.', 'Start empty', startEmpty);
    armAutosave(); return true;
  }
  if ($('#scsave') && !$('#scempty')) {
    const b = document.createElement('button'); b.id = 'scempty'; b.className = 'quiet'; b.textContent = 'Start empty';
    b.title = 'Close every model and map (close): the scene starts empty and this browser keeps no working scene of the project; Undo brings it back';
    b.onclick = () => { if (page.spec.objects.length) startEmpty(); };
    $('#scsave').parentElement.appendChild(b);
  }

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
    page.spec.export = ex; sizeNote();
  }
  function syncRender() {                            // the export's settings from the scene (a scene opened)
    const ex = page.spec.export || {};
    if (ex.width) $('#rw').value = ex.width;
    if (ex.height) $('#rh').value = ex.height;
    if (ex.dpi) $('#rdpi').value = ex.dpi;
    $('#rsamp').value = ex.samples || '';
    $('#rfit').checked = !!ex.fit;                   // (the view as shown unless the scene asks for fitting)
    $('#rexbg').value = (page.spec.export && page.spec.export.background) || '';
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
    const e = page.spec.export;
    return `export ${e.width} × ${e.height} px at ${e.dpi} dpi${e.samples ? `, ${e.samples} samples` : ''}${e.background ? ', background ' + e.background : ''}${e.fit ? '' : ', the view as shown'}${$('#rtrace').checked ? ', path traced' : ''}`;
  }
  // each change of the panel: the command that gives the settings it leaves (the log shows it)
  const exportRun = keys => {
    const e = page.spec.export, w = {size: `width ${e.width} height ${e.height} dpi ${e.dpi}`, samples: `samples ${e.samples || 'look'}`, background: `background ${e.background || 'look'}`,
      fit: `fit ${!!e.fit}`, trace: `trace ${$('#rtrace').checked}`};
    page.command('export ' + keys.map(k => w[k]).join(' ')).catch(() => {});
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
  async function exportPng({width, height, samples, background, download = true, fit = false, dpi = 0, name = '', supersample = 1, trace = null} = {}) {
    if (!page.applied || page.exporting) return null;
    page.exporting = new AbortController();
    $('#rexport').disabled = true; $('#rcancel').hidden = false; $('#prog').style.display = 'block';
    const t0 = performance.now(), vw = S.viewer, was = vw.graphics.raytrace;
    try {
      if (trace != null && (trace ? 'progressive' : 'off') !== was) vw.setGraphics({raytrace: trace ? 'progressive' : 'off'});
      const ss = Math.max(1, Math.min(4, supersample | 0));
      let url = await S.snapshot({width: width * ss, height: height * ss, samples, background, fit, signal: page.exporting.signal,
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
      page.exporting = null; S.rtExport = null; $('#rexport').disabled = false; $('#rcancel').hidden = true; $('#prog').style.display = 'none'; $('#prog > i').style.width = '0';
    }
  }
  // the panel's export (its button): the size, samples, dpi and background as set now
  function exportTab({download = true} = {}) {
    saveExport(); const ex = page.spec.export;
    // (the background resolved from the page's spec now: the scene's may still hold an override just cleared)
    return exportPng({width: ex.width, height: ex.height, samples: ex.samples || 0, background: $('#rexbg').value || SC.effective(page.spec).background || 'shown',
      fit: ex.fit, dpi: ex.dpi, download, trace: $('#rtrace').checked ? true : null});
  }
  // the Export button: save NAME.png at the export's size (trace true: path traced whatever the look) - the log shows it
  $('#rexport').onclick = () => { if (viewTimes($('#rsize').value)) sizeFromPreset(); saveExport(); const ex = page.spec.export; page.command(`save ${qw(($('#scname').value.trim() || 'studio') + '.png')} width ${ex.width} height ${ex.height}${$('#rtrace').checked ? ' trace true' : ''}`).catch(() => {}); };
  $('#rcancel').onclick = () => { if (page.exporting) page.exporting.abort(); };
  async function copyImage(url) {
    const blob = await (await fetch(url)).blob();
    await navigator.clipboard.write([new ClipboardItem({'image/png': blob})]);
  }
  // copy image (the view as shown) | copy export (the picture exported last): the toolbar's and the Export panel's Copy
  async function copyPicture(which) {
    if (which === 'export') { const u = $('#shot').src; if (!u || $('#shot').style.display === 'none') throw new Error('export a picture first'); await copyImage(u); return 'the exported picture copied'; }
    if (!page.applied) throw new Error('nothing to copy yet');
    await copyImage(await S.snapshot({scale: window.devicePixelRatio || 1})); return 'the picture as shown copied to the clipboard';
  }
  $('#rcopy').onclick = () => page.command('copy export').catch(() => {});
  buildRender();

  // ---------------------------------------------------------------- the view's toolbar
  // Fit and Reset leave a residue's focus too (otherwise the view stays stuck to the local focus)
  // (view, view reset, view <selection>, camera ortho | mono, raytrace on | off, copy image, sequence on | off: the log shows them)
  $('#fit').onclick = () => { if (page.applied) page.command('view').catch(() => {}); };
  $('#vreset').onclick = () => { if (page.applied) page.command('view reset').catch(() => {}); };
  $('#focusx').onclick = () => page.command('focus off').catch(() => {});
  setInterval(() => {                              // the chip saying a residue is in focus, and how to leave it
    const r = page.applied ? S.focused : -1, el = $('#focuschip');
    if (r < 0 || !S.trace) { el.hidden = true; return; }
    const k = String((S.trace.residues.key || [])[r] || '').replace(/:/g, ' ');
    if ($('#focust').textContent !== k) $('#focust').textContent = k;
    el.hidden = false;
  }, 250);
  $('#vcentre').onclick = () => { try { const w = selWord(); viewFollow(w, {spec: w}); } catch (e) { status(e.message, true); } };
  $('#vproj').onclick = () => setGraphic('projection', current('projection') === 'orthographic' ? 'perspective' : 'orthographic');
  // path tracing on / off (on the toolbar, not only in the closed Path tracing group): through the command line,
  // so the log shows the command that does the same
  const traceSwitch = on => page.command(on ? 'raytrace on' : 'raytrace off').catch(() => {});
  $('#rtsw').onchange = e => traceSwitch(e.target.checked);
  $('#vtrace').onclick = () => traceSwitch(current('raytrace') !== 'progressive');
  $('#vcopy').onclick = () => page.command('copy image').catch(() => {});
  // (a view's size followed: n x the view at the time of the export, the window may have changed since it was chosen)
  $('#vsave').onclick = () => { if (!page.applied) { status('Open a model or map first.', true); return; } if (viewTimes($('#rsize').value)) sizeFromPreset(); $('#rexport').click(); };
  const help = on => { $('#helpm').hidden = !on; if (on) $('#helpx').focus(); };
  $('#vhelp').onclick = () => help(true); $('#helpb').onclick = () => help(true); $('#helpx').onclick = () => help(false);
  $('#helpm').onclick = e => { if (e.target === $('#helpm')) help(false); };

  Object.assign(page, {renderScenes, renderScripts, openSpec, openScene, saveScene, sizeNote, saveExport, syncRender,
    exportSettings, exportPng, exportTab, copyPicture, help, autosaveSoon, restoreWorking});
};
