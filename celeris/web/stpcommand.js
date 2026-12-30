// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 10 of studio.js: the command line (pageCommand(page), run by studio.js) - the side panels'
// widths, the command panel, recipes and state bars, the commands' context (ctx), suggestions, the view's mouse
// moves as commands, command() and the keys.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageCommand = function (page) {
  'use strict';
  const {$, esc, clone, SC, CMD, SENT, V, AT, AL, MOV, STS, SCR, store, workStart, workEnd, api, status, S, resolved,
    nameOf, undoStack, snap, pushUndo, syncUndo, undo, redo, change, draw, renderDetail, myThemes, loadSources, open,
    MG, ssSelection, placeFrame, viewAxis, layerRules, resetLook, resetAllLook, selText, selectText, focusSel,
    selectOp, combine, saveSelection, savedSelection, checkNamed, SQV, renderSequence, setTool, newLight, ifGeom,
    ifOrient, ifFrame, ifCentre, renderScenes, openScene, saveScene, saveExport, exportSettings, exportPng,
    copyPicture, help} = page;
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
    const outer = !page.group, msgs = [];
    if (outer) { pushUndo(); page.group = {dirty: false}; }
    try {
      for (const l of lines) { logLine('→ ' + l, 'tr'); msgs.push(await CMD.run(l, cx)); }
    } catch (e) {
      if (outer) { page.group = null; page.spec = JSON.parse(undoStack.pop()); syncUndo(); await draw(); }
      throw e;
    }
    // (changed: by a change() or directly - export fit false writes spec.export; a view alone: no undo step)
    if (outer) { const g = page.group; page.group = null; if (g.dirty || snap() !== undoStack[undoStack.length - 1]) await draw(); else { undoStack.pop(); syncUndo(); } }
    return msgs.filter(Boolean).join(' · ');
  }
  // objects ks at state st (studiostates.js): quiet - no undo step, no full redraw (the atoms moved; their followers
  // restyled by the scene), the page's spec kept in step; else one change (an undo step)
  async function stateSet(ks, st, quiet) {
    if (quiet && page.applied && S.stateShow) {
      for (const k of ks) { if (!page.spec.objects[k]) continue; if (st === 1) delete page.spec.objects[k].state; else page.spec.objects[k].state = st; S.stateShow(k, st); }
      renderStateBars(); return '';
    }
    return change(sp => { for (const k of ks) { if (!sp.objects[k]) continue; if (st === 1) delete sp.objects[k].state; else sp.objects[k].state = st; } return ''; }, 'state');
  }
  // the object rows' state controls updated in place (a play: no list redrawn a frame)
  function renderStateBars() {
    document.querySelectorAll('#objs .stbar').forEach(b => {
      const k = +b.dataset.st, o = page.spec.objects[k]; if (!o) return;
      const s0 = o.state === 'all' ? 'all' : o.state || 1, sl = b.querySelector('[data-sts]'), t = b.querySelector('.stn');
      if (sl && s0 !== 'all' && document.activeElement !== sl) sl.value = s0;
      if (t && sl) t.textContent = `${s0} / ${sl.max}`;
      const pl = b.querySelector('[data-stl]'), on = !!STS && STS.playing.includes(k);
      if (pl) { pl.setAttribute('aria-pressed', String(on)); pl.textContent = on ? '■' : '⏵'; pl.title = on ? 'state stop' : `state #${k + 1} play: the states in turn`; }
    });
  }
  // the interface's geometry worked on the view, the view put back after (fn(G) -> its answer)
  function ifaceTry(fn) {
    const G = page.applied ? ifGeom() : null; if (!G) return null;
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
    spec: () => clone(page.spec),
    // command scripts (studioscript.js; celeris/studio_script.py): read / saved / deleted in the project's studio/
    // folder, each line run as a command of its own; the session's log; the user's startup script
    scriptRead: what => api('/api/project/studio/script?path=' + encodeURIComponent(what)),
    scriptExec: line => command(line, {script: true}),
    scriptSave: async (name, text) => { const d = await api('/api/project/studio/script/save', {name, text}); await loadSources(); return d; },
    scriptDelete: async what => { await api('/api/project/studio/script/delete', {path: what}); await loadSources(); },
    scripts: () => (page.sources && page.sources.scripts) || [],
    sessionLog: () => sessionLog.slice(),
    startup: () => api('/api/project/studio/startup'),
    startupSave: async b => { const d = await api('/api/project/studio/startup/save', b); page.startupInfo = d; renderScenes(); return d; },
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
    resetView: () => { if (!page.applied) throw new Error('nothing open'); S.unfocus(); S.viewer.view('z'); S.frame(); },
    exportSettings: ex => exportSettings(ex), copyImage: w => copyPicture(w),
    sequence: on => { const s0 = $('#seqstrip'); s0.hidden = !on; $('#vseq').setAttribute('aria-pressed', String(on)); try { localStorage.setItem('celeris-studio-seq', on ? '1' : '0'); } catch (x) { /* none */ } renderSequence(); return `sequence strip ${on ? 'shown' : 'hidden'}`; },
    scenes: () => ((page.sources && page.sources.scenes) || []).map(x => x.name), openScene: name => openScene(name, true),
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
    objects: () => page.spec.objects.map((o, i) => ({type: o.type, name: nameOf(i), style: o.style, alignment: o.alignment || null})),
    // a placement's types, membranes and tomograms (the molecules command names them by key or name)
    placement: i => { const f = placeFrame(i); return f ? {types: f.types.map(t => ({key: t.key, label: t.label})), segments: f.segments.map(g => ({key: g.key, label: g.label})), units: f.units.map(u => u.name)} : null; },
    viewAxis: () => viewAxis(),
    // graphics reset [all]: the preset's look again (the scene's own settings dropped), or every setting as a new scene's
    resetGraphics: all => ctx.change(sp => {
      if (all) { resetAllLook(sp); if (page.applied) S.unfocus(); }     // (and a residue's focus: its neighbours in sticks, the rest faded)
      else resetLook(sp);
      return all ? `graphics as a new scene's: ${sp.render_mode}, no added lights, no focus or fog, no path tracing` : `graphics: the preset's (${sp.render_mode || 'none'})`;
    }, 'look'),
    open: (x, flag, extra) => open(x, flag, extra), fit: () => { if (!page.applied) throw new Error('nothing open'); S.unfocus(); S.frame(); },
    unfocus: () => { if (!page.applied) throw new Error('nothing open'); return S.unfocus(); },
    focus: q => focusSel(q),
    // a standard view (view top ...): the scene's axes seen from that side, the camera's distance and centre kept
    orient: side => { if (!page.applied) throw new Error('nothing open'); const h = Math.SQRT1_2;
      S.viewer.orientation = {front: [0, 0, 0, 1], back: [0, 1, 0, 0], top: [-h, 0, 0, h], bottom: [h, 0, 0, h], left: [0, -h, 0, h], right: [0, h, 0, h]}[side]; },
    // the view's axes in the scene's (Å) frame: x right, y up, z toward the viewer (light N move ... screen true)
    screenAxes: () => { if (!page.applied) throw new Error('nothing open'); const R = S.viewer.camera().rot; return [[R[0], R[1], R[2]], [R[3], R[4], R[5]], [R[6], R[7], R[8]]]; },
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
      const nObj = page.spec.objects.filter(x => x.type === 'model').length, n = new Int32Array(R.key.length), out = [];
      for (let i = 0; i < T.n_atoms; i++) n[T.res[i]]++;
      for (let r = 0; r < R.key.length; r++) {
        if (!L[r] || I[r] || W[r] || (Gl[r] && !o.glycans) || (page.spec.objects[R.obj[r]] || {}).visible === false) continue;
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
    turn: (ax, deg) => { if (!page.applied) throw new Error('nothing open'); S.viewer.turn(deg * Math.PI / 180, {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1]}[ax]); },
    // move / zoom / view center / view camera (the mouse's moves logged as these: viewState, viewWatch)
    moveView: (dx, dy) => { if (!page.applied) throw new Error('nothing open'); const k = boxPerA(), p = S.viewer.state.pan; S.viewer.setPan(p[0] + dx * k, p[1] + dy * k); },
    zoomView: f => { if (!page.applied) throw new Error('nothing open'); S.viewer.setDist(S.viewer.state.dist / f); },
    centreView: c => { if (!page.applied) throw new Error('nothing open'); S.viewer.setCenter(S.boxOfA(c)); S.viewer.setPan(0, 0); },
    setView: cam => {
      if (!page.applied) throw new Error('nothing open');
      const k = boxPerA(), v = S.viewer;
      if (S.model && S.model.stopFly) S.model.stopFly();          // (a centring's flight still running: stopped)
      if (cam.rotation) v.orientation = cam.rotation;
      if (cam.center) v.setCenter(S.boxOfA(cam.center));
      if (cam.shift) v.setPan(cam.shift[0] * k, cam.shift[1] * k);
      if (cam.distance != null) v.setDist(cam.distance * k);
    },
    exportPng: async o => {
      saveExport();
      const ex = page.spec.export, w0 = ex.width, h0 = ex.height, w = o.width || (o.height ? Math.round(o.height * w0 / h0) : w0), h = o.height || Math.round(w * h0 / w0);
      const url = await exportPng({width: w, height: h, samples: o.samples || ex.samples || 0, background: o.transparent ? 'transparent' : ($('#rexbg').value || SC.effective(page.spec).background || 'shown'),
        fit: ex.fit, dpi: ex.dpi, name: o.name, supersample: o.supersample, trace: o.trace != null ? o.trace : ($('#rtrace').checked ? true : null)});
      if (!url) throw new Error(`the export did not finish: ${$('#rnote').textContent || 'an export is running'}`);
      return `saved ${o.name} (${w} × ${h} px)`;
    },
    lightPreset: k => (V.LIGHT_PRESETS || {})[k] || null,
    // a new light (studio newLight): in front of the view's centre, or off the atoms of a selection (their centre, toward the viewer)
    newLight: (kind, sel, dist) => {
      if (!page.applied || !S.viewer) throw new Error('nothing open');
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
    ifaceGeom: () => { const G = page.applied ? ifGeom() : null; return G ? {center: G.center, reach: G.reach} : null; },
    // (the interface's recipes, studioiflabels: the camera edge-on / face-on as one view camera line, the point the view
    // centres on for its slab and depth fog - worked out on the view and the view put back: nothing moves until the
    // commands run)
    ifaceCamera: mode => ifaceTry(G => { const turned = ifOrient(G, mode); ifFrame(G); return {line: CMD.cameraLine(viewState()), turned}; }),
    ifaceCentre: () => ifaceTry(G => { ifCentre(G); return viewState().center; }),
    // the depth extent along the view of the drawn atoms or a selection's (clip around; the Graphics panel's ranges)
    clipExtent: t => (page.applied && S.clipExtent ? S.clipExtent(t || null) : null),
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
      if (!page.applied || !S.trace) throw new Error('nothing open');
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
      const Rr = S.trace.residues, multi = page.spec.objects.length > 1;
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
    // what the scene drawn has, for a command's honest answer (studiocmd: a part that matches nothing, atoms that do not
    // exist, a style asked of a map that is not the drawn volume); null: nothing drawn to ask
    matches: text => {
      if (!page.applied || !S.trace) return null;
      try { const s = S.select(text); let n = 0; for (let r = 0; r < s.length; r++) if (s[r]) n++; return n; } catch (e) { return null; }
    },
    atomOf: text => (page.applied && S.trace ? S.atomOf(text) : null),
    residueName: text => { if (!page.applied || !S.trace) return ''; const r = S.residueOf(text); return r < 0 ? '' : String(S.trace.residues.name[r] || ''); },
    volumeFrame: () => { const r = resolved(); return r && r.frame ? {kind: r.frame.kind, object: r.frame.object} : null; },
    themes: () => myThemes(true),
    saveTheme: async (name, theme) => { const r = await api('/api/project/studio/themes/save', {name, theme}); page.themeCache = null; return r; },
    deleteTheme: async name => { const r = await api('/api/project/studio/themes/delete', {name}); page.themeCache = null; return !!r.ok; },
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
    const sel = !!(page.selRes && page.selRes.size);
    return {objects: ctx.objects(), kinds: T ? kindsOf.set : new Set(), chains: T ? kindsOf.chains : [], selection: sel, commands: CMD.COMMANDS, interface: !!page.spec.interface,
      raytrace: !!page.spec.raytrace || ((page.spec.graphics || {}).raytrace === 'progressive'), prev: lastRun,
      lights: (page.spec.lights || []).map(l => ({kind: l.kind, intensity: l.intensity ?? 1})), key: (page.spec.graphics || {}).key ?? 1, colour: ctx.colour};
  }
  let sugUsage = null;
  // the suggestion line (one line under the input, never over the view; studio.html .sugline): what the line reads as -
  // a sentence's translation, or the value the command waits for -, the command's form with the options given dimmed
  // and the one waiting for its value marked, the suggested commands (Up / Down choose, Enter runs, Tab puts one into
  // the line; why each is offered in its tooltip), examples (a click puts one into the line) and More (the full usage -
  // what it does, sentences, the ways to name atoms - written to the log)
  function drawSug() {
    const box = $('#cmdsug'); if (!box) return;
    const u = sugUsage;
    box.hidden = !sugList.length && !u;
    const marked = u ? (u.used || []).reduce((h, k) => h.replace(new RegExp('\\[' + k + '\\s[^\\]]*\\]'), m => `<span class="ugu">${m}</span>`),
      esc(u.syntax)).replace(u.expect ? new RegExp('<span class="ugu">(\\[' + u.expect.name + '\\s[^\\]]*\\])</span>') : /^\b$/, '<b class="ugn">$1</b>') : '';
    const sep = '<i class="sep" aria-hidden="true"></i>', parts = [];
    if (u) {
      if (u.expect) parts.push(`<span class="ugw" title="${esc(u.expect.hint)}">now: <b>${esc(u.expect.name)}</b> - ${esc(u.expect.hint)}</span>`);
      if (u.short) parts.push(`<span class="ugt">→ <code>${esc(u.short)}</code></span>`);
      else if (u.error && u.read) parts.push(`<span class="ugt bad" title="${esc(u.error)}">understood: ${esc(u.read)} - ${esc(u.error)}</span>`);
      parts.push(`<code class="ugs" title="${esc(u.syntax + (u.about ? '\n' + u.about : ''))}">${marked}</code>`);
    }
    if (sugList.length) { if (parts.length) parts.push(sep);
      parts.push(`<span class="sgl" role="listbox" id="cmdsugl" aria-label="suggested commands">${sugList.map((s, i) => `<span class="sg${i === sugIdx ? ' on' : ''}" data-i="${i}" role="option" id="cmdsug-${i}" aria-selected="${i === sugIdx}"${s.why ? ` title="${esc(s.why)}"` : ''}><code>${esc(s.line.trim() + (s.arg ? ' …' : ''))}</code></span>`).join('')}</span>`); }
    if (u && ((u.examples || []).length || (u.sentences || []).length)) {
      if (parts.length) parts.push(sep);
      if ((u.examples || []).length) parts.push('<span class="ugl">e.g.</span>', ...u.examples.slice(0, 3).map(x => `<button type="button" class="ex" tabindex="-1" data-ex="${esc(x)}">${esc(x)}</button>`));
      else parts.push('<span class="ugl">say</span>', ...u.sentences.slice(0, 2).map(([x, k]) => `<button type="button" class="ex" tabindex="-1" data-ex="${esc(x)}" title="→ ${esc(k)}">${esc(x)}</button>`));
    }
    if (u && (u.about || u.what || u.spec || (u.sentences || []).length)) parts.push('<button type="button" class="more" tabindex="-1" title="The command\'s full usage, written to the log (F1)">More</button>');
    box.innerHTML = parts.join('');
    $('#cmd').setAttribute('aria-activedescendant', sugIdx >= 0 && sugList.length ? 'cmdsug-' + sugIdx : '');
    box.querySelectorAll('.sg').forEach(d => { d.onmousedown = ev => { ev.preventDefault(); takeSug(+d.dataset.i, true); }; });
    box.querySelectorAll('.ex').forEach(b => { b.onmousedown = ev => { ev.preventDefault(); const el = $('#cmd');
      el.value = b.dataset.ex; staged = ''; fromPhrase = ''; el.focus(); refreshSug(); }; });    // (into the line, not run)
    const more = box.querySelector('.more'); if (more) more.onmousedown = ev => { ev.preventDefault(); usageToLog(u); };
    const on = box.querySelector('.sg.on'); if (on) on.scrollIntoView({block: 'nearest', inline: 'nearest'}); else box.scrollLeft = 0;
  }
  function usageToLog(u) {
    if (!u) return;
    const out = [u.syntax, u.about];
    if ((u.sentences || []).length) out.push('say: ' + u.sentences.map(([x, k]) => `${x} → ${k}`).join('; '));
    if (u.what) out.push('What: ' + u.what);
    if ((u.examples || []).length) out.push('e.g. ' + u.examples.join('; '));
    if (u.spec) out.push('Atoms: ' + u.spec);
    logLine(out.filter(Boolean).join('\n'), 'ok');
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
    const v = S.viewer; if (!page.applied || !v || !v.head) return null;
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
  // ---------------------------------------------------------------- a command's result
  // Every command ends done, warning or refused (CMD.result): the log prints the message, each warning (class warn) and
  // a refusal (class bad); the header only mirrors the last result. Warnings come from the command itself (lib.warn) and
  // from the scene's draw: a warning the scene had not before the command (a molecular surface waiting for the map to be
  // hidden, no local-resolution map, no such interface or atoms) is that command's - before, these went only to the
  // header line, which the next action overwrote, while the log said the command was done.
  // (the draws' warnings: the scene engine's apply / restyle answers, read where they pass - stpstate's draw takes them)
  // A draw warning is a command's when its change's draw gives it and the draw before did not, or when the same line
  // that first drew it asks again (surface #1 twice while a map is shown: both said, not only the first).
  let drawWarnings = [];
  const warnOwner = new Map();
  for (const k of ['apply', 'restyle']) {
    const f = S[k]; if (typeof f !== 'function') continue;
    S[k] = (...a) => f(...a).then(out => { if (out && !out.stale && Array.isArray(out.warnings)) drawWarnings = out.warnings.slice(); return out; });
  }
  let lastResult = null;
  function showResult(res) {
    const st = $('#status');
    if (res.status === 'refused') status(res.message, true);
    else status(res.warnings.length ? res.warnings.join(' · ') : res.message, false);
    if (st) st.classList.toggle('warn', res.status === 'warning');
  }
  // quiet: a panel's command of the screen's or the lights' settings (its changes S.quiet - no restyle)
  // script: a line of a command script (studioscript.js) - logged '› line' (class sc), not in the history or the session log
  // hint: a command the suggestions offered for a line that is no command (said with its refusal, never run for it)
  // -> the result {status, message, warnings, commands}; never throws
  async function commandResult(line, {quiet = false, script = false, hint = ''} = {}) {
    line = String(line || '').trim(); if (!line) return {status: 'done', message: '', warnings: [], commands: []};
    // (a gesture before it: its line first - the command's own moves are not one; a drag still held goes on as a new
    // gesture from the view the command leaves)
    let held = null;
    if (gesture) { held = gesture.ptrs.size ? new Set(gesture.ptrs) : null; viewFlush(); }
    const wid = workStart(line.length > 48 ? line.slice(0, 47) + '…' : line);
    try { return await commandRun(line, quiet, script, hint); }
    finally {
      workEnd(wid);
      const still = held ? [...held].filter(id => downPtrs.has(id)) : [];
      if (still.length && !gesture && viewBegin()) for (const id of still) gesture.ptrs.add(id);
    }
  }
  // the page's callers (panels, scripts, keys): the message, or the refusal thrown as an Error (as before)
  async function command(line, opts = {}) {
    const res = await commandResult(line, opts);
    if (res.status === 'refused') throw new Error(res.message);
    return res.message;
  }
  async function commandRun(line, quiet, script, hint) {
    const base = quiet ? (fn, what, o = {}) => ctx.change(fn, what, Object.assign({}, o, {quiet: true})) : ctx.change;
    const mine = [];
    const cx = Object.assign({}, ctx, {change: async (fn, what, o) => {
      const b = new Set(drawWarnings), m = await base(fn, what, o);
      for (const w of drawWarnings) if ((!b.has(w) || warnOwner.get(w) === line) && !mine.includes(w)) { mine.push(w); warnOwner.set(w, line); }
      for (const w of [...warnOwner.keys()]) if (!drawWarnings.includes(w)) warnOwner.delete(w);
      return m;
    }});
    logLine('› ' + line, script ? 'in sc' : 'in');
    const prev = hist[hist.length - 1] || '';
    if (!script && hist[hist.length - 1] !== line) { hist.push(line); hist = hist.slice(-200); store(HIST_KEY, JSON.stringify(hist)); }
    if (!script) hpos = hist.length;
    // (the session's log, kept as run: the line first - the startup script an open runs comes after it -, taken out
    // again when it fails; a script that ran to its end stands for its lines, one that failed leaves those that ran)
    const at = sessionLog.length; sessionLog.push(line);
    // a sentence (web/studiosentence.js): its precise commands shown and run; the model learns those, with the sentence's words
    const res = await CMD.result(line, cx, (l, c) => (SENT ? SENT.runLine(l, c, sceneInfo(), t => logLine(t, 'tr')) : CMD.run(l, c).then(m => ({message: m, commands: [l]}))));
    try {
      if (res.status === 'refused') {
        const said = res.message + (hint && /^unknown command /.test(res.message) ? ` The suggestions offer: ${hint}.` : '');
        res.message = said;
        logLine(said, 'bad'); fromPhrase = ''; if (sessionLog[at] === line) sessionLog.splice(at, 1);
        return res;
      }
      // (the warnings of the draws of this command's changes)
      for (const w of mine) if (!res.warnings.includes(w)) res.warnings.push(w);
      if (res.warnings.length) res.status = 'warning';
      // (a warned command's message in the warning's colour too: no plain 'done' line for what is not drawn as asked)
      if (res.message) logLine(res.message, res.warnings.length ? 'warn' : 'ok');
      for (const w of res.warnings) logLine('warning: ' + w, 'warn');
      const cmds = res.commands || [line];
      if (SCR && SCR.collapses(line)) sessionLog.length = at + 1;
      let p = lastRun || prev;
      for (const c of cmds) { learnSug(c, p, c !== line ? line : null); p = c; }
      lastRun = cmds[cmds.length - 1] || lastRun;
      // (movie record: the commands make the movie - a script's lines, each recorded as it ran, not its run line)
      if (MOV) MOV.recorded(SCR ? cmds.filter(c => !SCR.runsScript(c)) : cmds);
      return res;
    }
    finally {
      lastResult = {status: res.status, message: res.message, warnings: res.warnings.slice(), line};
      showResult(res);
      // (the suggestion line opens again on typing or Tab, not after each command; what was typed meanwhile keeps its line)
      if (!$('#cmd').value) closeSug(); else if (document.activeElement === $('#cmd')) refreshSug();
    }
  }
  $('#cmd').oninput = () => { if ($('#cmd').value !== staged) { fromPhrase = ''; staged = ''; } refreshSug(); };   // (a staged phrase's words go only with that line)
  $('#cmd').onblur = () => closeSug();
  $('#cmd').onkeydown = e => {
    const el = e.target, open = sugList.length > 0;
    if (e.key === 'Enter') {
      if (open && sugIdx >= 0) { e.preventDefault(); takeSug(sugIdx, true); return; }
      // the line typed runs as it is - plain words that are no command are refused with the reason; the best suggestion
      // is named in the refusal, never run for it (before, Enter put a suggestion into the line and a second Enter ran
      // it, often an unrelated one). A suggestion runs when chosen: arrows + Enter, a click, Tab
      const first = (CMD.tokens(el.value)[0] || '').toLowerCase();
      // (named only when it matches at least half the words typed - a stray '#1' or 'x' names no command)
      const typed = el.value.toLowerCase().split(/\s+/).filter(w => /^[a-z]{3,}$/.test(w));
      const covers = x => { const m = /^matches "(.*)"$/.exec(x.why || ''); if (!m) return false;
        const got = m[1].split(' ').filter(Boolean), n = typed.filter(t => got.some(g => t.startsWith(g) || g.startsWith(t))).length;
        return n > 0 && 2 * n >= typed.length; };
      const hit = open && el.value.trim() && SUG && !SUG.VERBS.has(first) ? sugList.find(covers) : null;
      const hint = hit ? hit.line.trim() : '';
      const v = el.value; el.value = ''; closeSug(); commandResult(v, {hint});
    }
    else if (e.key === 'ArrowDown' && open && (sugIdx >= 0 || !el.value || hpos >= hist.length)) { e.preventDefault(); sugIdx = Math.min(sugList.length - 1, sugIdx + 1); drawSug(); }
    else if (e.key === 'ArrowUp' && open && sugIdx >= 0) { e.preventDefault(); sugIdx--; drawSug(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); if (hpos > 0) { hpos--; el.value = hist[hpos] || ''; closeSug(); } }
    else if (e.key === 'ArrowDown') { e.preventDefault(); if (hpos < hist.length) { hpos++; el.value = hist[hpos] || ''; closeSug(); } }
    else if (e.key === 'Tab') {
      e.preventDefault();
      if (open && sugIdx >= 0) { takeSug(sugIdx, false); return; }
      if (!open && !el.value.trim()) { refreshSug(); return; }      // (an empty line: Tab opens the suggestions)
      const first = (CMD.tokens(el.value)[0] || '').toLowerCase();
      if (open && el.value.trim() && !SUG.VERBS.has(first) && !CMD.complete(el.value, ctx).length) { takeSug(0, false); return; }
      const c = CMD.complete(el.value, ctx); if (!c.length) { if (!open) refreshSug(); return; }
      const t = CMD.tokens(el.value), cur = /\s$/.test(el.value) ? '' : (t[t.length - 1] || '');
      let pre = c[0]; for (const x of c) while (!x.toLowerCase().startsWith(pre.toLowerCase())) pre = pre.slice(0, -1);
      const base = el.value.slice(0, el.value.length - cur.length);
      if (c.length === 1) el.value = base + c[0] + ' ';
      else { if (pre.length > cur.length) el.value = base + pre; logLine(c.join('  '), 'ok'); }
      refreshSug();
    } else if (e.key === 'F1') { e.preventDefault(); if (!sugUsage) refreshSug(); usageToLog(sugUsage); }     // (the command's full usage, in the log)
    else if (e.key === 'Escape') { if (!$('#cmdsug').hidden) closeSug(); else el.blur(); }
  };

  // ---------------------------------------------------------------- keys
  document.addEventListener('keydown', e => {
    const typing = e.target && (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable);
    if (e.key === 'Escape') {
      if (!$('#helpm').hidden) { help(false); return; }
      if (!$('#alnm').hidden) { $('#alnm').hidden = true; return; }
      if (page.tool) { setTool(page.tool); return; }
      if (!typing && page.selRes.size) { selectText(''); return; }
      if (!typing && page.applied && S.focused >= 0) { command('focus off').catch(() => {}); return; }   // (then the residue's focus)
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
    else if (e.key === 'f' || e.key === 'F') { if (page.applied) command('view').catch(() => {}); }
  });

  Object.assign(page, {stateSet, logLine, ctx, boxPerA, viewState, viewWatch, command, commandResult});
  Object.defineProperties(page, {
    lastResult: {get: () => lastResult, set: v_ => { lastResult = v_; }},
  });
};
