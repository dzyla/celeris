// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio scene, part 6 of studioscene.js: a scene's drawing and pictures (sceneDraw(scene), called by create()) -
// what is drawn over the view each frame, the colour key, the Coulombic potential, the camera, apply / restyle /
// regraph and snapshot().
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts;       // this script's parts so far (studioscene.js: the list)
  const {V, RAMPS, hex, rampColour, drawLegend, sleep, frames, modeOf, effective, pngText, displayFilters,
    filterText} = SSP;
  function sceneDraw(scene) {
    const {host, opt, placementNow, status, fades, keyOfServer, rovingTick, paintResLabels, select, residueOf,
      centroid, paintAnnotations, paintIfLabels, vstHidden, mapsReady, volumeUrl, load, margin, frameView, finishes,
      style, lightsFog, drawLightHandles} = scene;
    // ---------------------------------------------------------------- drawn over the view each frame
    // the maps' box outlines (box: true; in exports too) and the lights' handles (gizmos: never in a picture)
    let gizCanvas = null, gizHook = null, gizmoFn = null;
    function boxEdges(hd) {                          // the map file's whole box, in the viewer's box units
      const VG = window.CelerisV3Geom; if (!VG || !hd) return [];
      const n = hd.box || Math.max(...hd.shape), lo = -0.5, hi = n - 0.5;
      const c = [];
      for (let i = 0; i < 8; i++) c.push(VG.voxToBox([i & 1 ? hi : lo, i & 2 ? hi : lo, i & 4 ? hi : lo], hd));
      const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
      return E.map(([a, b]) => [c[a], c[b]]);
    }
    function drawBoxes(g, W, H, scale = 1) {
      if (!scene.sp || !scene.rs || scene.rs.frame.kind !== 'map' || !scene.viewer || !scene.viewer.head) return false;
      const fo = scene.sp.objects[scene.rs.frame.object];
      if (!fo || !fo.box || fo.visible === false) return false;
      const VG = window.CelerisV3Geom, cam = scene.viewer.camera(), rect = {x: 0, y: 0, w: W, h: H};
      g.save(); g.lineWidth = 1.25 * scale; g.strokeStyle = bgDark() ? 'rgba(235,240,248,0.75)' : 'rgba(30,36,46,0.7)';
      g.beginPath();
      for (const [a, b] of boxEdges(scene.viewer.head)) {
        const P = VG.project(cam, a, rect), Q = VG.project(cam, b, rect);
        if (!P.front || !Q.front) continue;
        g.moveTo(P.x, P.y); g.lineTo(Q.x, Q.y);
      }
      g.stroke(); g.restore();
      return true;
    }
    let overDrawn = false;                         // (nothing over the view: no work per frame)
    function drawOver() {
      if (!host || !scene.viewer) return;
      const fo = scene.sp && scene.rs && scene.rs.frame && scene.rs.frame.kind === 'map' ? scene.sp.objects[scene.rs.frame.object] : null;
      const any = !!(fo && fo.box) || !!(scene.handles.on && scene.sp && scene.sp.lights && scene.sp.lights.length) || !!gizmoFn || !!(scene.annRes && scene.mv) || !!(scene.ifLab && scene.mv) || !!(scene.bondLab && scene.mv);
      if (!any && !overDrawn) return;
      overDrawn = any;
      if (!gizCanvas || !gizCanvas.isConnected) {
        gizCanvas = document.createElement('canvas'); gizCanvas.className = 'st-giz';
        gizCanvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2';
        host.appendChild(gizCanvas);
      }
      const W = host.clientWidth || 1, H = host.clientHeight || 1, dpr = window.devicePixelRatio || 1;
      if (gizCanvas.width !== Math.round(W * dpr) || gizCanvas.height !== Math.round(H * dpr)) { gizCanvas.width = Math.round(W * dpr); gizCanvas.height = Math.round(H * dpr); }
      const g = gizCanvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      drawBoxes(g, W, H);
      paintAnnotations(g, W, H);
      scene.ifBoxes = (!vstHidden() && paintIfLabels(g, W, H)) || [];
      if (!vstHidden()) paintResLabels(g, W, H);
      drawLightHandles(g, W, H);
      if (gizmoFn) gizmoFn(g, W, H);
    }
    function hookOver() {
      if (gizHook || !scene.viewer || !scene.viewer.addFrame) return;
      gizHook = scene.viewer.addFrame(() => drawOver());
    }

    // ---------------------------------------------------------------- the colour key on the view
    let keyCanvas = null;
    const bgDark = () => { const c = hex((scene.viewer && scene.viewer.background) || '#000000'); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 128; };
    function drawKey() {
      if (!keyCanvas || !keyCanvas.isConnected) {
        keyCanvas = document.createElement('canvas'); keyCanvas.className = 'st-key';
        keyCanvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2';
        host.appendChild(keyCanvas);
      }
      const dpr = window.devicePixelRatio || 1, W = host.clientWidth || 1, H = host.clientHeight || 1;
      if (keyCanvas.width !== Math.round(W * dpr) || keyCanvas.height !== Math.round(H * dpr)) { keyCanvas.width = Math.round(W * dpr); keyCanvas.height = Math.round(H * dpr); }
      const g = keyCanvas.getContext('2d'); g.clearRect(0, 0, keyCanvas.width, keyCanvas.height);
      const place = scene.sp && scene.sp.legend === false ? null : (scene.sp && scene.sp.legend) || 'bottom-right';
      drawLegend(g, keyCanvas.width, keyCanvas.height, scene.legendItems, place, dpr, bgDark());
    }
    if (window.ResizeObserver) new ResizeObserver(() => { if (scene.sp) drawKey(); }).observe(host);

    // ---------------------------------------------------------------- the Coulombic potential over the molecular surface
    const fields = new Map();                      // surface key -> {values, size, lo, hi}
    let fieldSig = '';
    // per residue: 1 where the last colour layer over it colours by the Coulombic potential (lay: the colour layers)
    function coulLayers(lay) {
      const T = scene.mv.trace, n = T.residues.key.length, out = new Uint8Array(n);
      for (const e of lay) { const s = select(e.select, e.object); for (let r = 0; r < n; r++) if (s[r]) out[r] = e.color_by === 'coulombic' ? 1 : 0; }
      return out.some(Boolean) ? out : null;
    }
    async function updateField(r) {
      if (!scene.mv) return;
      const f = r.frame, objs = scene.sp.objects;
      const on = objs.map(o => o.type === 'model' && o.visible && o.style === 'surface' && o.color_by === 'coulombic');
      // (a part coloured coulombic - a colour layer, color /A:30-40 coulombic: its residues' surface by the potential;
      // the last colour layer over a residue decides, as residueColours)
      const L0 = (scene.sp.reps || []).filter(e => e.color_by || e.color), lay = L0.some(e => e.color_by === 'coulombic') ? coulLayers(L0) : null;
      if (f.kind !== 'surface' || f.hidden || !(on.some(Boolean) || lay)) { if (fieldSig) { scene.mv.surfaceField(null); fieldSig = ''; } return; }
      const ranges = objs.map(o => o.color_range || RAMPS.coulombic.range);     // (each model its own range)
      const sig = JSON.stringify([f.key, on, ranges.filter((_, i) => on[i]), lay ? L0.map(e => [e.select, e.object ?? null, e.color_by || '']) : null]);
      if (sig === fieldSig) return;
      let d = fields.get(f.key);
      if (!d) {
        status('computing the Coulombic potential…');
        const j = await opt.api('/api/project/studio/coulombic', {key: f.key});
        const bin = atob(j.data), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
        for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
        const i16 = new Int16Array(buf), values = new Float32Array(i16.length);
        for (let i = 0; i < i16.length; i++) values[i] = i16[i] * j.scale;
        d = {values, size: j.size, lo: j.lo, hi: j.hi, charges: j.charges, net: j.net};
        fields.set(f.key, d);
        status('');
      }
      if (!scene.mv || !scene.rs || scene.rs.frame.key !== f.key) return;
      const T = scene.mv.trace, R = T.residues, atoms = new Uint8Array(T.n_atoms);
      for (let i = 0; i < T.n_atoms; i++) atoms[i] = on[R.obj[T.res[i]]] || (lay && lay[T.res[i]]) ? 1 : 0;
      const stops = RAMPS.coulombic.stops;
      // (a range across 0: white at 0; otherwise the ramp across lo .. hi)
      const t = (v, lo, hi) => lo < 0 && hi > 0 ? (v < 0 ? 0.5 * (1 - v / lo) : 0.5 + 0.5 * v / hi) : (v - lo) / (hi - lo);
      scene.mv.surfaceField({values: d.values, size: d.size, atoms, colour: (v, a) => {
        const rg = ranges[R.obj[T.res[a]]] || RAMPS.coulombic.range;
        return rampColour(stops, t(v, rg[0], rg[1]));
      }});
      fieldSig = sig;
      scene.viewer.redraw();
    }

    function applyCamera(fresh) {
      const cam = scene.sp.camera || {};
      if (fresh) { frameView(); scene.homeDist = scene.viewer.state.dist; }
      else if (cam.quat || cam.axis || cam.dist || cam.zoom) { scene.viewer.setCenter([0, 0, 0], 0.03); scene.viewer.setPan(0, 0); scene.viewer.setDist(scene.homeDist); }
      if (cam.quat) scene.viewer.orientation = cam.quat;
      else if (cam.axis) scene.viewer.view(cam.axis);
      if (cam.turn_deg) [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((ax, k) => { if (cam.turn_deg[k]) scene.viewer.turn(cam.turn_deg[k] * Math.PI / 180, ax); });
      if (cam.residue && scene.mv) {
        const r = residueOf(cam.residue);
        if (r >= 0) focusResidue(r, cam.span_a || 18, false);
      }
      if (cam.center) scene.viewer.setCenter(cam.center, 0.01);
      if (cam.pan) scene.viewer.setPan(cam.pan[0], cam.pan[1]);
      if (cam.dist) scene.viewer.setDist(cam.dist);
      else if (cam.zoom) scene.viewer.setDist(scene.viewer.state.dist / cam.zoom);
    }

    function focusResidue(r, span = 18, animate = true) {
      if (!scene.mv) return;
      const T = scene.mv.trace, at = []; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r) at.push(i);
      const c = centroid(at); if (c) scene.mv.centreAt(c, {span_a: span, animate});
    }
    function focusAtoms(list, span = 14) { if (scene.mv) { const c = centroid(list); if (c) scene.mv.centreAt(c, {span_a: span}); } }

    // updates one at a time, in the order asked: one superseded by a newer request before it got its answer is dropped
    // (an older answer never overwrites a newer scene); restyle goes through the same queue
    let gen = 0, queue = Promise.resolve(), lastExport = null;
    const stale = () => ({ok: false, stale: true, warnings: [], resolved: scene.rs});
    function enqueue(fn) { const g = ++gen, p = queue.then(() => fn(g)); queue = p.catch(() => {}); return p; }
    // (a scene opened: no fade of the one before carries over to its objects)
    const apply = (spec, o = {}) => { fades.clear(); return enqueue(g => applyNow(spec, o, g)); };
    async function applyNow(spec, {resolved = null, keepCamera = false} = {}, g = gen) {
      if (g !== gen) return stale();
      status('preparing the scene…');
      let r = resolved;
      if (!r) {
        r = await opt.api('/api/project/studio/resolve', {spec, binary: 1});
        if (g !== gen) return stale();
        if (r && r.traces) { status('reading the models…'); await scene.fetchTraces(r); }   // (each object's atoms, once)
      }
      if (g !== gen) return stale();
      scene.rs = r; scene.sp = r.spec; scene.serverKey = keyOfServer(scene.sp);
      const fresh = await load(r);
      if (fresh) fieldSig = '';
      const warnings = style(r, fresh);
      try { await updateField(r); } catch (e) { warnings.push('Coulombic potential: ' + e.message); }
      if (!keepCamera || fresh) applyCamera(fresh && !keepCamera ? true : fresh);
      rovingTick(true);                              // (roving about the scene's camera, not the one before it)
      if (scene.mv && scene.mv.mapByModelState && scene.mv.mapByModelState.on) for (let k = 0; k < 60 && !(scene.mv.mapByModelState.ms > 0); k++) await sleep(50);
      await mapsReady();
      scene.viewer.redraw();
      await frames(2);
      status('');
      return {ok: true, warnings, resolved: r, renderer: scene.viewer.software ? 'software' : 'gpu', residues: scene.mv ? scene.mv.residues : 0, frame: r.frame};
    }
    // a change of looks only (no new objects, visibility, surfaces or interface): no server round trip
    const restyle = spec => enqueue(g => restyleNow(spec, g));
    async function restyleNow(spec, g) {
      if (g !== gen) return stale();
      if (!scene.rs || keyOfServer(spec) !== scene.serverKey) return applyNow(Object.assign({}, spec, {camera: camera()}), {keepCamera: true}, g);
      scene.sp = spec; scene.rs.spec = spec;
      scene.placeOwn(spec);                          // (an object moved: its atoms here, no server answer)
      // (a name changed - rename #N: the list shows the spec's name, else the server's own for it)
      (scene.rs.objects || []).forEach((e, k) => { const o = spec.objects[k]; if (!e || !o) return; if (e.name0 === undefined) e.name0 = e.name; e.name = o.name || e.name0; });
      // (a map setting its payload holds - load size, dust, smoothing, colouring, mask, sharpen / blur / low-pass: the
      // map loaded again; before, these waited for the next change that asked the server)
      let fresh = false;
      if (scene.rs.frame.kind !== 'placement' && volumeUrl(scene.rs) !== scene.frameUrl) { fresh = await load(scene.rs); if (g !== gen) return stale(); if (fresh) fieldSig = ''; }
      const warnings = style(scene.rs, fresh);
      try { await updateField(scene.rs); } catch (e) { warnings.push('Coulombic potential: ' + e.message); }
      await mapsReady();
      scene.viewer.redraw();
      return {ok: true, warnings, resolved: scene.rs};
    }

    // the screen's and the lights' settings alone (graphics, lighting, outlines, background and map colours): applied at
    // once, the model untouched (the path tracer keeps its samples when only its screen pass reads the change). false:
    // anything else changed - restyle it
    function regraph(spec) {
      if (!scene.rs || !scene.viewer || keyOfServer(spec) !== scene.serverKey) return false;
      scene.sp = spec; scene.rs.spec = spec;
      if (scene.place && scene.rs.frame.kind === 'placement') {      // (the look only: lights, outlines, background - the placement's own)
        const E = effective(scene.sp, null);
        if ((scene.viewer.colors.own.bg || '') !== (E.bg || '')) scene.viewer.setColors({bg: E.bg});
        if (scene.viewer.state.light !== E.lighting) scene.viewer.setLighting(E.lighting);
        scene.viewer.setGraphics(Object.assign({}, E.graphics));
        scene.place.style(scene.sp.objects[scene.rs.frame.object], E, null);
        lightsFog(null);
        return true;
      }
      const f = scene.rs.frame, fo = f.kind === 'map' ? scene.sp.objects[f.object] : null, E = effective(scene.sp, fo);
      const mc = (modeOf(scene.sp.render_mode) || {}).colors || {}, pal = scene.sp.palette ? V.PALETTES.find(p => p.name === scene.sp.palette) : null;
      const base = f.kind === 'map' ? E.base : ((scene.sp.colors && scene.sp.colors.base) || (pal ? pal.base : '') || mc.base || ''), own = scene.viewer.colors.own;
      if ((own.base || '') !== (base || '') || (own.bg || '') !== (E.bg || '')) scene.viewer.setColors({base, bg: E.bg});
      if (scene.viewer.state.light !== E.lighting) scene.viewer.setLighting(E.lighting);
      if (scene.viewer.state.outline !== E.outlines) scene.viewer.setOutlines(E.outlines);
      const g = Object.assign({}, E.graphics);
      finishes(f, fo, g);
      scene.viewer.setGraphics(g);
      lightsFog(null);
      return true;
    }

    function camera() {
      if (!scene.viewer) return {};
      const s = scene.viewer.state, r = a => a.map(x => +x.toFixed(6));
      return {quat: r(scene.viewer.orientation), dist: +s.dist.toFixed(6), pan: r(s.pan), center: r(s.ctr)};
    }
    function specNow() {
      if (!scene.sp) return null;
      const out = JSON.parse(JSON.stringify(scene.sp));
      out.camera = camera();
      return out;
    }

    // fit: the drawn models framed for the picture's own shape (5 % margins, the view's direction kept; the view is put
    // back after), else the view exactly as it is
    // rest: let a model restyled just before rest first (its tracer scene built: a still); supersample: snapshotAsync's
    // (0: its default; 1: none - a movie's frames)
    async function snapshot({scale = 2, background = null, samples = 0, width = 0, height = 0, onProgress = null, signal = null, fit = false, rest = true, supersample = 0, frame = false} = {}) {
      if (scene.viewer && scene.viewer.state) scene.viewer.state.levelLive = 0;      // (an export draws the mesh's lines, never the drag's stand-in)
      if (!scene.viewer || !scene.viewer.head) throw new Error('nothing loaded');
      const bg = background || effective(scene.sp).background || 'shown';
      const old = {w: host.style.width, h: host.style.height}, st0 = scene.viewer.state, cam0 = {ctr: st0.ctr.slice(), dist: st0.dist, pan: st0.pan.slice()};
      const v0 = scene.viewer;                               // (another scene opened meanwhile has its own viewer: its view is left alone)
      let fitted = false;
      try {
        if (width && height) {                         // the output's shape: the view resized for the export
          const W = host.clientWidth || 800, H = host.clientHeight || 600, k = Math.min(W / width, H / height);
          host.style.width = Math.max(16, Math.round(width * k)) + 'px'; host.style.height = Math.max(16, Math.round(height * k)) + 'px';
          await frames(3);
          scale = width / Math.max(16, Math.round(width * k));
        } else if (width) scale = width / Math.max(16, host.clientWidth);
        rovingTick(true); scene.rovHold = true;            // (roving: the user's centre, not the export's framing)
        if (placementNow()) await placementNow().settle(120000);   // (a placement: every surface the picture's size wants, loaded)
        if (fit && (scene.mv || placementNow())) { fitted = frameView(margin() - 0.02); if (!fitted) { scene.viewer.setCenter(cam0.ctr, 0.03); scene.viewer.setPan(...cam0.pan); scene.viewer.setDist(cam0.dist); } await frames(2); }
        scene.canvas.dispatchEvent(new PointerEvent('pointerleave'));       // (no hover label in the picture)
        if (scene.occluderNow) scene.occluderNow();      // (a model moved or hidden just before: its shadows where it is now)
        const asked = scene.viewer.graphics.raytrace === 'progressive', t0 = performance.now();   // (snapshotAsync draws the regular picture when it cannot trace)
        // the tracer compiles and builds its scene first (the regular picture meanwhile): waited for, as view.js does
        if (asked) for (let k = 0; k < 2400 && scene.viewer.raytrace.preparing; k++) { if (signal && signal.aborted) break; await sleep(100); }
        const before = scene.viewer.raytrace.lastExport, why = asked ? scene.viewer.raytrace.reason : '';
        let url = null;
        const camAt = scene.viewer.camera();                // (the camera of the picture: its record says where things land)
        if (asked && scene.viewer.snapshotAsync) {
          // a model changed just before (colours, styles) is built into the tracer's scene once it rests 250 ms
          // (modelview ensureBvh), and that rebuild's redraw cancels an export under way: the scene is let rest first,
          // and an export cancelled by the view itself (not by the page) is run again
          const wait = rest ? 320 - (performance.now() - scene.styledAt) : 0;
          if (wait > 0 && scene.mv) { await sleep(wait); scene.viewer.redraw(); await frames(3); await sleep(300); }
          for (let k = 0; ; k++) {
            try { url = await scene.viewer.snapshotAsync({background: bg, scale, samples, onProgress, signal, supersample}); break; }
            catch (err) { if (err.name !== 'AbortError' || (signal && signal.aborted) || k >= 3) throw err; await sleep(350); }
          }
        } else url = scene.viewer.snapshot({background: bg, scale, supersample});
        // verified: the tracer itself says it ran this export to its sample count (its lastExport is new and complete)
        const e = scene.viewer.raytrace.lastExport, target = samples > 0 ? Math.round(samples) : scene.viewer.graphics.rtSamples;
        const traced = asked && !!e && e !== before && e.samples >= target;
        const ex = lastExport = {camera: {rot: camAt.rot, ctr: camAt.ctr, pan: camAt.pan, dist: camAt.dist, focal: camAt.focal},
          asked, traced, samples: traced ? e.samples : 0, target: asked ? target : 0, denoised: traced && !!e.denoised,
          trace_ms: traced ? e.ms : 0, ms: 0, w: 0, h: 0, renderer: scene.viewer.software ? 'software' : 'gpu',
          reason: asked && !traced ? (why || scene.viewer.raytrace.reason || 'the tracer did not finish this picture') : ''};
        const gl = scene.viewer.gl;
        if (gl && (gl.drawingBufferWidth < scene.viewer.state.sw || gl.drawingBufferHeight < scene.viewer.state.shh))
          throw new Error(`the browser limits the image to ${gl.drawingBufferWidth} x ${gl.drawingBufferHeight} px: ask for a smaller one`);
        // (the labels' layer only when the scene puts anything there - labels, distances, an interface's bonds: a movie's
        // frames skipped a PNG decode and encode each, ~0.3 s at 1280 x 720)
        const labelled = scene.overlayN > 0;
        const lab = labelled ? host.querySelector('canvas.mv-labels') : null;
        const place = scene.sp && scene.sp.legend === false ? null : (scene.sp && scene.sp.legend) || 'bottom-right';
        // the key's ramps (numeric colourings: B-factor, Q, local resolution, a map's distance colouring ...) drawn by
        // colourscale.js as every other export draws them - never over the picture (a free corner, the key's own corner
        // first, else a band below); its other entries (swatches, glycan symbols) as before, in the key's corner. A
        // movie's frame (frame): the whole key in its corner, as on screen - every frame the same size
        const CS = window.CelerisColourScale;
        const ramps = CS && place && !frame ? scene.legendItems.filter(it => !it.kind && Array.isArray(it.stops) && Array.isArray(it.range)) : [];
        const others = scene.legendItems.filter(it => !ramps.includes(it));
        const withKey = !!(place && others.length), fo0 = scene.rs && scene.rs.frame.kind === 'map' ? scene.sp.objects[scene.rs.frame.object] : null;
        const withBox = !!(fo0 && fo0.box && fo0.visible !== false), withAnn = !!(scene.annRes && scene.mv), withIf = !!(scene.ifLab && scene.mv) && !vstHidden();
        const withRes = !!(scene.bondLab && scene.mv) && !vstHidden();     // (the analyses' and the roving detail's residue labels)
        if ((lab && lab.width && scene.mv) || withKey || withBox || withAnn || withIf || withRes) {
          if (scene.mv) { scene.mv.redraw(); await frames(1); }
          const img = new Image(); img.src = url; await img.decode();
          const out = document.createElement('canvas'); out.width = img.naturalWidth; out.height = img.naturalHeight;
          const g = out.getContext('2d'); g.drawImage(img, 0, 0);
          if (lab && lab.width && scene.mv) g.drawImage(lab, 0, 0, out.width, out.height);
          if (withBox) drawBoxes(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1));
          if (withAnn) paintAnnotations(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1));
          if (withIf) paintIfLabels(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1), Math.max(0.8, out.width / 7 / 72 * 6.5 / 11));
          if (withRes) paintResLabels(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1), Math.max(0.8, out.width / 7 / 72 * 6.5 / 11));   // (text for print: size 11 = 6.5 pt when the picture is printed 7 in wide - 21 px at 1600 px; lengths 85 %)
          // the key drawn at the picture's resolution (its size follows the view's: CSS px x the export's scale)
          if (withKey) {
            const dark = bg === 'white' ? false : bg === 'transparent' ? bgDark() : bgDark();
            drawLegend(g, out.width, out.height, others, place, out.width / Math.max(16, host.clientWidth || 1), dark);
          }
          url = out.toDataURL('image/png');
        }
        if (ramps.length) {
          const r = await CS.compose(url, ramps.map(it => CS.item(it)), {background: bg, bg: bg === 'white' ? '#ffffff' : scene.viewer.background,
            bgBottom: bg === 'shown' && scene.viewer.graphics ? scene.viewer.graphics.bgGradient || null : null, prefer: place, forbid: withKey ? [place] : []});
          url = r.url; ex.colour_scale = r.placement;
        }
        const ihdr = u => { const hb = atob(u.slice(22, 22 + 44)), u32 = k => ((hb.charCodeAt(k) << 24) | (hb.charCodeAt(k + 1) << 16) | (hb.charCodeAt(k + 2) << 8) | hb.charCodeAt(k + 3)) >>> 0; return [u32(16), u32(20)]; };
        // the size asked exactly: the view's CSS size is rounded to whole pixels before the scale, so a shape that does
        // not divide evenly came out a pixel off (2400 x 1598 asked, 2400 x 1599 written); resampled by at most 2 px
        let [pw, ph] = ihdr(url);
        const want = [Math.round(width || 0), Math.round(height || 0)];   // (volume.js supersample averages down to this size)
        if (want[0] && want[1] && (pw !== want[0] || ph !== want[1]) && Math.abs(pw - want[0]) <= 2 && Math.abs(ph - want[1]) <= 2) {
          const img = new Image(); img.src = url; await img.decode();
          const c = document.createElement('canvas'); c.width = want[0]; c.height = want[1];
          const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, c.width, c.height);
          url = c.toDataURL('image/png'); [pw, ph] = want;
        }
        Object.assign(ex, {ms: Math.round(performance.now() - t0), w: pw, h: ph});    // (the PNG's IHDR)
        const F = displayFilters(scene.sp);
        ex.display_filters = F;
        lastExport = ex;                               // (this picture's record, also when another export ran meanwhile)
        if (F.length) url = pngText(url, 'Comment', 'Celeris Studio: ' + filterText(F));
        return url;
      } finally {
        host.style.width = old.w; host.style.height = old.h;
        if (fitted && scene.viewer && scene.viewer === v0) { scene.viewer.setCenter(cam0.ctr, 0.03); scene.viewer.setPan(cam0.pan[0], cam0.pan[1]); scene.viewer.setDist(cam0.dist); }
        scene.rovHold = false;
        if (scene.viewer) scene.viewer.redraw();
      }
    }

    Object.assign(scene, {drawOver, hookOver, bgDark, drawKey, fields, focusResidue, focusAtoms, apply, restyle,
      regraph, camera, specNow, snapshot});
    Object.defineProperties(scene, {
      gizHook: {get: () => gizHook, set: v_ => { gizHook = v_; }},
      gizmoFn: {get: () => gizmoFn, set: v_ => { gizmoFn = v_; }},
      fieldSig: {get: () => fieldSig, set: v_ => { fieldSig = v_; }}, gen: {get: () => gen, set: v_ => { gen = v_; }},
      lastExport: {get: () => lastExport, set: v_ => { lastExport = v_; }},
    });
  }
  Object.assign(SSP, {sceneDraw});
})();
