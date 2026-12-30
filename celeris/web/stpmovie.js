// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 11 of studio.js: the view as text and movies (pageMovie(page), run by studio.js) - Copy / Set
// view, the alignment mount, movies, morphs and fades, the maps' and fit panels, clicks on a segmented map.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageMovie = function (page) {
  'use strict';
  const {withProject, $, esc, clone, SC, AL, MOV, MOV_DEFAULTS, api, status, toast, S, resolved, nameOf, undoStack,
    redoStack, snap, syncUndo, fixSel, change, draw, loadSources, loadAttr, renderSettings, MP, FT, stateSet, logLine,
    ctx, boxPerA, viewState, command} = page;
  // ---------------------------------------------------------------- the view as text (web/viewmatrix.js)
  // a set view is exported as it is (fit to visible off); ?view= (or #view=) in the address is set after the first draw
  const VM = window.CelerisViewMatrix.bind({viewer: () => S.viewer, model: () => S.model,
    frame: () => { const f = (resolved() || {}).frame, T = S.trace; return f && f.origin ? {origin: f.origin, apix: f.apix} : T ? {origin: T.origin, apix: T.apix} : null; },
    fingerprint: () => { const f = (resolved() || {}).frame || {}, T = S.trace, hd = (S.viewer && S.viewer.head) || {};
      return {atoms: T ? T.n_atoms : 0, map: f.kind === 'map' && hd.box ? {box: hd.box, apix: hd.apix_file} : null}; },
    // a view's clip through the clip commands (logged; the scene keeps it): planes, a slab (its planes), a section; none
    planes: true,
    setClip: cl => {
      const P = SC.planesOf(page.spec.clip);
      if (!cl && !page.spec.clip) return;
      if (cl && cl.mode === 'planes' && P && P.front === (cl.front ?? null) && P.back === (cl.back ?? null)) return;
      const line = !cl ? 'clip off' : cl.mode === 'planes' ? `clip front ${cl.front ?? 'off'} back ${cl.back ?? 'off'}`
        : cl.mode === 'slab' ? `clip slab thickness ${Math.max(1, cl.thick)} depth ${cl.depth}` : cl.mode === 'section' ? `clip section thickness ${Math.max(1, cl.thick)} depth ${cl.depth}` : '';
      if (line) command(line).catch(() => {});
    },
    // the view's lens into the scene (a saved scene and the next restyle keep it), the export as the view is
    applied: v => {
      $('#rfit').checked = false;
      page.spec.graphics = Object.assign({}, page.spec.graphics, {projection: v.projection}, v.projection === 'perspective' ? {fov: v.fov} : {});
      draw();
    },
    // the scene as shown (its objects' files), not the address it was opened with
    link: text => window.CelerisViewMatrix.sceneLink(location.href, ((resolved() || {}).objects || []).map(o => o.path), text)});
  VM.panel($('#vmat'));
  if (AL) AL.mount({api, change, spec: () => clone(page.spec), resolved, nameOf, toast, status, esc, $, loadAttr});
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
    const setQuiet = async fn => { fn(page.spec); await draw(); };
    const putBox = c => { const v = S.viewer; if (!c || !v) return; v.orientation = c.quat; v.setCenter(c.center); v.setPan(c.pan[0], c.pan[1]); v.setDist(c.dist); };
    let frameTrace = null;
    MOV.mount({
      // (page.movieLine: a line run while the movie plays or renders is its own - its close is not one to stop the movie
      // for: stpstate.js; the panel's movie play / encode start while it is idle)
      run: async (line, o) => { const own = MOV.mode === 'play' || MOV.mode === 'render'; if (!own) return command(line, o);
        page.movieLine = (page.movieLine || 0) + 1; try { return await command(line, o); } finally { page.movieLine--; } }, api, url: withProject, log: (t, c) => logLine(t, c || 'ok'),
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
      views: () => page.spec.views || {},
      saveView: name => { if (!page.applied) throw new Error('nothing open'); return change(sp => { sp.views = Object.assign({}, sp.views, {[name]: viewState()}); return `view ${name} saved (view ${name} frames 60 goes to it)`; }, 'view name'); },
      deleteView: name => { if (!(page.spec.views || {})[name]) throw new Error(`no view ${name}`); return change(sp => { const v = Object.assign({}, sp.views); delete v[name]; sp.views = v; return `view ${name} deleted`; }, 'view'); },
      snapshotState: async () => { if (!page.applied) throw new Error('nothing open: open a model or map first'); return {spec: clone(page.spec), camera: viewState(), box: S.camera()}; },
      restore: async st => {
        for (const k of S.fades.keys()) S.fade(k, null);
        page.spec = clone(st.spec); fixSel(); await draw();
        if (st.camera) ctx.setView(st.camera); else putBox(st.box);
      },
      morphSetup: async (recipe, s0) => {
        const m = Object.assign({}, recipe, {position: s0 || 0}), info = ctx.statesOf();
        for (const k of m.models) if (!page.spec.objects[k] || page.spec.objects[k].type !== 'model') throw new Error(`morph: #${k + 1} is not a model of the scene`);
        (m.states || []).forEach((st, i) => { const k = m.models[i], n = info[k] ? info[k].n : 1;
          if (st != null && st > n) throw new Error(`morph: #${k + 1} has ${n === 1 ? 'one state' : 'states 1 - ' + n}, not ${st}`);
          if (st != null && page.spec.objects[k].state === 'all') throw new Error(`morph: #${k + 1} shows all its states (state #${k + 1} 1 first)`); });
        for (const k of m.maps || []) if (!page.spec.objects[k] || page.spec.objects[k].type !== 'map') throw new Error(`morph maps: #${k + 1} is not a map of the scene`);
        if (playing()) await setQuiet(sp => { sp.morph = m; });
        else await change(sp => { sp.morph = m; return 'morph set up'; }, 'morph');
        const e = S.morphInfo(); if (e && e.error) throw new Error(e.error);
      },
      // (live: a drag of the Movie panel's slider - its panel is not drawn again under the pointer; the change at its end is)
      morphAt: async (s, o) => { if (!page.spec.morph) throw new Error('no morph in the scene: morph #1 #2 first'); page.spec.morph.position = s; await S.morphAt(s); if (!(o && o.live)) MOV.render(); },
      morphOff: async () => { if (!page.spec.morph) return 'no morph'; await change(sp => { delete sp.morph; return 'morph off: the models as they are'; }, 'morph'); return 'morph off'; },
      morphInfo: () => S.morphInfo(),
      morphState: () => { const m = page.spec.morph; if (!m) return null; const i = S.morphInfo() || {};
        return {models: m.models, states: m.states || null, method: m.method || 'corkscrew', position: +m.position || 0, error: i.error || '',
          label: m.models.map((k, j) => `#${k + 1}${m.states && m.states[j] ? '.' + m.states[j] : ''} ${nameOf(k)}`).join(' → ') + (i.matched ? ` · ${i.matched.map(x => x.residues).join(', ')} residues matched` : '')}; },
      fadeBegin: async (k, dir) => {
        const o = page.spec.objects[k]; if (!o) throw new Error(`fade: no object #${k + 1}`);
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
        if (!page.applied) throw new Error('nothing open');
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
      frameKey: () => $('#rexbg').value || SC.effective(page.spec).background || 'shown',   // (frameShot's background: in the render's key)
      frameShot: async ({width, samples, supersample, signal}) => {
        const vw = S.viewer;
        if (frameTrace != null && (vw.graphics.raytrace === 'progressive') !== frameTrace) vw.setGraphics({raytrace: frameTrace ? 'progressive' : 'off'});
        if (S.model && S.model.eagerTrace) S.model.eagerTrace(true);       // (a restyle may have made a new model view)
        // (a video keeps no alpha - H.264 / VP9 yuv420p: a frame on the export's transparent background came out on
        // black, so a movie's frames are drawn on the background as shown)
        const bg = $('#rexbg').value || SC.effective(page.spec).background || 'shown';
        return S.snapshot({width, samples, background: bg === 'transparent' ? 'shown' : bg, rest: false, supersample: supersample || 1, signal, frame: true});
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
  if (MP) MP.mount({api, change, spec: () => clone(page.spec), resolved, status, levelOf, atomsA,
    segState: () => MP.segInfo(S.viewer),
    selectRegions: (k, ids) => { if (drawnMap() !== k) throw new Error('segment select: the map must be the drawn one'); const m = MP.selectRegions(S.viewer, ids); renderSettings(); return m; },
    regionMask: async (k, ids, name) => {
      const r = resolved(), hd = S.viewer && S.viewer.head, sg = page.spec.objects[k].segment; if (drawnMap() !== k || !hd || !sg) throw new Error('segment mask: the segmented map must be the drawn one');
      const fo = page.spec.objects[k], bf = MP.bfacOf(fo), out = await api('/api/project/studio/segment/mask', {map: r.frame.path, crop: {crop_start: hd.crop_start, crop_size: hd.crop_size, shape: hd.shape},
        level: sg.level, regions: sg.regions || 0, smooth: sg.smooth || 0, filt: bf || fo.lowpass ? [bf, fo.lowpass || 0] : null, shown_smooth: !!hd.smooth_a, keep: ids, name});
      loadSources().catch(() => {});
      return `regions ${ids.join(', ')} saved as a mask: ${out.path} (${out.voxels.toLocaleString()} voxels)`;
    }});
  if (FT) FT.mount({api, command: line => command(line), change, spec: () => clone(page.spec), resolved, S, status, toast, $, esc, nameOf, vp: $('#vp'), levelOf, drawnMap,
    aPerPx: H => { const c = S.viewer.camera(); return 2 * c.dist / (c.focal || 1.8) / Math.max(H, 1) / boxPerA(); },
    onMode: () => { renderSettings(); }});
  // a click on a segmented map's surface (no atom under it): that region selected (Shift: added or taken away)
  (function regionClicks() {
    const vp = $('#vp'); let down = null;
    vp.addEventListener('pointerdown', e => { down = e.button === 0 && !page.tool && !(FT && FT.mode) ? {x: e.clientX, y: e.clientY, t: performance.now()} : null; }, true);
    vp.addEventListener('pointerup', e => {
      const d = down; down = null; const k = drawnMap();
      if (!d || !MP || k == null || !page.spec.objects[k] || !page.spec.objects[k].segment || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4 || performance.now() - d.t > 600) return;
      if (S.model && S.model.pickAt && S.model.pickAt(e.clientX, e.clientY) >= 0) return;
      const at = S.surfaceAt(e.clientX, e.clientY), id = at ? MP.regionAt(S.viewer, at.box) : 0;
      const st = MP.segInfo(S.viewer); if (!st) return;
      const s0 = new Set(st.selected);
      if (!id) { if (s0.size && !e.shiftKey) command(`segment #${k + 1} select none`).catch(() => {}); return; }
      if (e.shiftKey) { if (s0.has(id)) s0.delete(id); else s0.add(id); } else { s0.clear(); s0.add(id); }
      command(`segment #${k + 1} select ${s0.size ? [...s0].join(',') : 'none'}`).catch(() => {});
    }, true);
  })();
  VM.fromUrl(() => page.applied && !page.busy && page.drawn > 0 && S.viewer && S.viewer.head, out => status(out.error ? `view in the address: ${out.error}` : out.warning || 'view set from the address', !!out.error));

  Object.assign(page, {movieOfScene, movieFromScene});
};
