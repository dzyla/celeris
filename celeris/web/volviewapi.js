// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 10 of volume.js: a view's methods (viewApi(view), called by create()) - the object
// CelerisVolume.create returns: loading maps, levels, colours, masks, cuts, styles, graphics, snapshots, picking,
// several maps, frames, dispose.
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {MIN_DIST, GRAPHICS_RANGES, graphicsSettings, volumetricOf, volVariant, lensOf, surfaceAllowed,
    graphicsBudget, VS, lineLayerDepths, cmapIndex, STYLES, MAPCOLORS, DIFFCOLORS, mat3FromQuat, qmul, qaxis,
    MASK_DEFAULT, maskStyleOf, LIVE} = VP;
  function viewApi(view) {
    const {canvas, gl, rtT, rtStart, rtp, prog, progOcc, progOmip, progPost, progLine, MLN, tex, texRGBA, dummyR,
      dummyRGBA, dummy2, renderer, software, MOTION_MODES, st, surfCtx, ray, sceneTr, postOnly, rayTarget, volNow,
      rayReason, SOFT_TRACE_NOTE, screenOff, dropRay, BL, bloomDrop, raySpecs, rtSupportSpecs, rl, rtLoadNote,
      rlReset, BG, rtPrewarm, setLook, occKey, dropTileOcc, makeOcc, occLater, dropFrames, mixFrames, bakeFrames,
      gpuTimer, stripFences, drawStrips, fences, reducedNote, meshOwn, dropSZ, surfaceDepth, boxAOf, focusLens,
      setLabels, onLabelKey, ssFactor, glErrors, drawnAt, downsampled, draw, redraw, onLost, onRestored, onVisible,
      moving, frameHome, homeDist, ro, regionMasked} = view;
    const api = {
      // url: the payload's address, or the payload itself (an ArrayBuffer): a coarse preview first, then the full one
      async load(url) {
        let ab = url;
        if (!(url instanceof ArrayBuffer)) {
          const r = await fetch(url);
          if (!r.ok) throw new Error((await r.text()) || r.statusText);
          ab = await r.arrayBuffer();
        }
        await view.viewPrograms();                  // (the view's programs, compiled meanwhile: volume.js)
        if (view.gone()) return null;               // (disposed, or its context lost, while they compiled: nothing made)
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const size = head.shape[0] * head.shape[1] * head.shape[2];
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) gl.deleteTexture(st[k]);
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.multi = null; st.mdata = null; dropFrames();
        st.data = new Uint8Array(ab, 4 + n, size); st.data0 = null; st.rmask = null; st.zoneW = null;
        st.texV = tex(0, st.data, head.shape);
        st.texC = head.color ? tex(1, new Uint8Array(ab, 4 + n + size, size), head.shape) : null;
        st.maskData = head.mask ? new Uint8Array(ab, 4 + n + size * (head.color ? 2 : 1), size) : null;
        st.texM = st.maskData ? tex(2, st.maskData, head.shape) : null;
        frameHome(head);
        st.head = head; st.oIso = -1;               // the old occupancy belongs to another map
        if (head.color) this.setColorRange(head.color.min, head.color.max);
        if (st.home && !st.zoomed) st.dist = homeDist();
        redraw(); rtPrewarm('map');
        return head;
      },
      // several maps (gallery.compare_payload: url or ArrayBuffer): shown together, each in its colour, at its level
      async loadMulti(url) {
        let ab = url;
        if (!(url instanceof ArrayBuffer)) {
          const r = await fetch(url);
          if (!r.ok) throw new Error((await r.text()) || r.statusText);
          ab = await r.arrayBuffer();
        }
        await view.viewPrograms();                  // (the view's programs, compiled meanwhile: volume.js)
        if (view.gone()) return null;               // (disposed, or its context lost, while they compiled: nothing made)
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const size = head.shape[0] * head.shape[1] * head.shape[2], groups = Math.ceil(head.n / 4);
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) { gl.deleteTexture(st[k]); st[k] = null; }
        st.maskData = null;
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.mdata = []; st.data = null; st.useCol = false; dropFrames();
        for (let g = 0; g < groups; g++) {
          const d = new Uint8Array(ab, 4 + n + g * size * 4, size * 4);
          st.mdata.push(d); st.mv.push(texRGBA(5 + g, d, head.shape));
        }
        const hist = [];                          // per map: voxels at each 8-bit value (levels by enclosed volume)
        for (let k = 0; k < head.n; k++) {
          const h = new Uint32Array(256), d = st.mdata[k >> 2], c = k & 3;
          for (let i = c; i < d.length; i += 4) h[d[i]]++;
          hist.push(h);
        }
        const old = st.multi;
        st.multi = {n: head.n, head, hist, mode: old ? old.mode : 'all', tiles: old ? old.tiles : false,
                    on: Array.from({length: head.n}, () => true), a: 0, b: Math.min(1, head.n - 1), t: 0,
                    colors: head.kind === 'diff' ? DIFFCOLORS.slice() : MAPCOLORS.slice(0, head.n),
                    lv: head.levels.map((L, i) => Math.min(1, Math.max(0, (L - head.lo[i]) / Math.max(head.hi[i] - head.lo[i], 1e-12))))};
        if (head.kind === 'diff') st.multi.mode = 'diff';
        else if (head.kind === 'linear') st.multi.mode = 'linear';
        else if (st.multi.mode === 'diff' || st.multi.mode === 'linear') st.multi.mode = 'all';
        frameHome(head);
        st.head = Object.assign({}, head, {min: 0, max: 1, level: 0.5}); st.oIso = -1; st.oKey = '';
        dropTileOcc();                            // (other maps: per-tile occupancies of the last comparison are stale)
        if (st.home && !st.zoomed) st.dist = homeDist();
        occLater(0); redraw();
        return head;
      },
      // a motion's frames (gallery.compare_payload: one grid, every frame scaled to the first, one 8-bit range; url or
      // ArrayBuffer), kept on the GPU; setFrame(a, b, t) shows (1 - t) frame a + t frame b as the viewer's one map, so a
      // page plays a series at the display's rate with one threshold for every frame (the range never changes), and what
      // reads the one map (modelview.js's scene, pick, cut, zone, the histogram) works as with any map. Returns the head
      // (min / max = the range, levels = the first frame's clean level, frames = n, frame_levels / frame_names)
      async loadFrames(url) {
        let ab = url;
        if (!(url instanceof ArrayBuffer)) {
          const r = await fetch(url);
          if (!r.ok) throw new Error((await r.text()) || r.statusText);
          ab = await r.arrayBuffer();
        }
        if (st.dead) return null;
        await view.viewPrograms();                  // (the view's programs, compiled meanwhile: volume.js)
        if (view.gone()) return null;               // (disposed, or its context lost, while they compiled: nothing made)
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const sh = head.shape, size = sh[0] * sh[1] * sh[2], groups = Math.ceil(head.n / 4);
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) { gl.deleteTexture(st[k]); st[k] = null; }
        st.maskData = null;
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.multi = null; st.mdata = null; st.useCol = false; dropFrames();
        const data = [], tx = [];
        for (let g = 0; g < groups; g++) {
          const d = new Uint8Array(ab, 4 + n + g * size * 4, size * 4);
          data.push(d); tx.push(texRGBA(12, d, sh));
        }
        st.fr = {head, n: head.n, data, tex: tx, a: 0, b: 0, t: 0, sync: 0, stale: false};
        st.data = new Uint8Array(size); st.data0 = null;
        mixFrames();
        st.texV = tex(0, st.data, sh);
        frameHome(head);
        st.head = Object.assign({}, head, {min: head.lo[0], max: head.hi[0], level: head.levels[0], levels: {clean: head.levels[0]},
                                           name: `${head.n} frames`, frames: head.n, frame_levels: head.levels, frame_names: head.names});
        st.oIso = -1; st.oKey = '';
        if (st.home && !st.zoomed) st.dist = homeDist();
        occLater(0); redraw();
        return st.head;
      },
      // the frames' mix shown: a, b frame indices, t 0..1 from a to b (a GPU pass and the occupancy at once; the bytes on
      // the CPU follow when it rests. Software renderers: on the CPU, the occupancy when it rests)
      setFrame(a, b = a, t = 0) {
        const F = st.fr; if (!F || st.dead) return;
        const c = k => Math.max(0, Math.min(F.n - 1, k | 0));
        a = c(a); b = c(b); t = Math.min(1, Math.max(0, +t || 0));
        if (t >= 1) { a = b; t = 0; }
        if (a === b || t <= 0) { b = a; t = 0; }
        if (a === F.a && b === F.b && Math.abs(t - F.t) < 1e-3) return;
        F.a = a; F.b = b; F.t = t; st.data0 = null;
        moving();                                 // drawn as while turning (coarse only where a still frame is slow)
        if (!software) {
          bakeFrames(); makeOcc();
          clearTimeout(F.sync); F.sync = setTimeout(() => { if (st.fr === F && F.stale) mixFrames(); }, 250);
        } else {
          mixFrames();
          const sh = st.head.shape;
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
          gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, sh[2], sh[1], sh[0], gl.RED, gl.UNSIGNED_BYTE, st.data);
          st.oIso = -1; occLater(140);
        }
        redraw();
      },
      get frames() { const F = st.fr; return F && {n: F.n, a: F.a, b: F.b, t: F.t, head: F.head}; },
      // the comparison's state: {on: [bool], levels: [in the maps' units], colors: ['#rrggbb'], mode: 'all' | 'morph' |
      // 'diff' | 'linear', tiles: bool (side by side), a, b, t (morph: A, B, 0..1), lin (linear: {w: [8], c, dw: [8], dc,
      // color: 0 plain / 1 by the change}: the field 0.5 + w . channels(0..1) + c, latentgeom.weights)}; any subset.
      // A linear field changing (a latent point moving) remakes the occupancy once it settles; meanwhile no empty-space skip
      setMulti(o = {}) {
        const m = st.multi; if (!m) return;
        if (o.lin) m.lin = Object.assign({w: [0, 0, 0, 0, 0, 0, 0, 0], c: 0, dw: [0, 0, 0, 0, 0, 0, 0, 0], dc: 0, color: 0}, m.lin || {}, o.lin);
        if (o.on) m.on = m.on.map((v, i) => o.on[i] ?? v);
        if (o.levels) m.lv = m.lv.map((v, i) => o.levels[i] == null ? v : Math.min(1, Math.max(0, (o.levels[i] - m.head.lo[i]) / Math.max(m.head.hi[i] - m.head.lo[i], 1e-12))));
        if (o.colors) m.colors = m.colors.map((v, i) => o.colors[i] || v);
        for (const k of ['mode', 'tiles', 'a', 'b', 't']) if (o[k] !== undefined) m[k] = o[k];
        if (st.home && !st.zoomed) st.dist = homeDist();   // (tiles or the maps shown changed: framed again)
        if (occKey() !== st.oKey) occLater(m.mode === 'morph' ? 220 : 140);
        redraw();
      },
      get multi() { const m = st.multi; return m && {n: m.n, head: m.head, on: m.on.slice(), colors: m.colors.slice(), mode: m.mode, tiles: m.tiles, a: m.a, b: m.b, t: m.t,
        levels: m.lv.map((x, i) => m.head.lo[i] + x * (m.head.hi[i] - m.head.lo[i]))}; },
      // map k's voxels at or above a level (its units), and the level that encloses that many voxels in map i
      voxelsAbove(k, L) { const m = st.multi, h = m.hist[k], b = Math.ceil(255 * (L - m.head.lo[k]) / Math.max(m.head.hi[k] - m.head.lo[k], 1e-12)); let s = 0; for (let v = Math.max(1, b); v < 256; v++) s += h[v]; return s; },
      levelFor(i, count) { const m = st.multi, h = m.hist[i]; let s = 0, v = 255; for (; v > 1; v--) { s += h[v]; if (s >= count) break; } return m.head.lo[i] + v / 255 * (m.head.hi[i] - m.head.lo[i]); },
      // side by side: where each map's tile is (fractions of the canvas, from the top left)
      get tiles() { return (st.tileRects || []).slice(); },
      // the map is changing under the user's hand (a latent point moving): draw coarse until it settles, as while turning
      scrub() { moving(); redraw(); },
      // a page scene's full-screen pass (modelview.js composite): in measured strips on a low-end GPU, one draw elsewhere
      drawStrips(x, y, w, h, key = 'scene') { drawStrips(x, y, w, h, key); },
      // the scene changes in a stream (a refinement's coordinates, a pulled atom): its frames follow the motion ladder as
      // a drag's do (fewer pixels / lighter shading when they finish late, never the path tracer or Ultra), and 250 ms
      // after the last call the still frame is drawn at full quality
      busy() {
        if (ray.exporting) return;                  // (an export draws the scene as it is; a change still ends it by redraw)
        st.busy = true; clearTimeout(st.busyTimer);
        st.busyTimer = setTimeout(() => { st.busy = false; if (!st.dead) redraw(); }, 250);
      },
      setLevel(v) {
        if (!st.head) return;
        // a level at or above the map's top is just above 1: nothing is inside. (Clamped to 1, the voxels at the top byte
        // stayed "inside", and where two of them touch, trilinear filtering's rounding drew a thin hatched line - an
        // RNA close-up showed one beside a sugar at any high level; rt-quality)
        const x = (v - st.head.min) / (st.head.max - st.head.min);
        st.iso = x >= 1 ? 1 + 1 / 512 : Math.max(0, x);
        // after the slider settles; the first once the first frame is on the screen (it held the first picture of a
        // 256^3 map back by 1.3 s on a 5080), and none for a coarse preview (the full map replaces it in seconds)
        if (st.iso !== st.oIso && !(st.head && st.head.preview)) {
          if (st.oIso >= 0) occLater(140);
          else { clearTimeout(st.oTimer); st.oTimer = -1; requestAnimationFrame(() => requestAnimationFrame(() => { if (st.oTimer === -1 && !st.dead) makeOcc(); })); }
        }
        redraw();
      },
      setColor(on) { st.useCol = !!on; redraw(); },
      setMask(on) { st.useMask = !!on; redraw(); },
      // the mask's look: {level (the mask's units, 0.01 - 0.99; 0.5), color ('#rrggbb'), style ('shell': see-through,
      // stronger at grazing angles; 'outline': its silhouette only; 'surface': one opacity), opacity (0 - 1; 0.5 = the
      // shell as it always was)}; fields not given keep their values, null: the defaults. Returns the look now. A
      // difference of two maps keeps its own shell (map A's colour, at A's level). The section's outline uses it too
      setMaskStyle(o) { st.maskStyle = maskStyleOf(o, o === null ? MASK_DEFAULT : st.maskStyle); redraw(); return Object.assign({}, st.maskStyle); },
      get maskStyle() { return Object.assign({}, st.maskStyle); },
      // the shown mask's bytes (0..255 = 0..1 on the map's shown grid, z y x), null without a mask (volume at a level:
      // v3geom.maskVolume)
      get maskData() { return st.maskData; },
      // mode 'surface' | 'cut' (cut open at a plane across the view) | 'section' (only that plane); depth -1 (back) .. 1
      // (front) of the map's half diagonal
      setCut(mode, depth) { st.cut = {cut: 1, section: 2}[mode] || 0; st.depth = depth * 0.5 * Math.sqrt(3); redraw(); },
      setColorRange(a, b) {                     // in the colour volume's units (A): its lo..hi were mapped to 0..1
        const c = st.head && st.head.color; if (!c) return;
        const f = x => (x - c.lo) / Math.max(c.hi - c.lo, 1e-9);
        st.crange = [f(a), f(b)]; redraw();
      },
      setColormap(name) { st.cmap = cmapIndex(name); redraw(); },
      // a colour volume made by the page (studiomaps.js: radial, cylindrical, height, electrostatic, regions) instead of
      // the payload's: data Uint8 (z, y, x; any shape - it spans the shown box), 0..255 = lo..hi; nearest: no blending
      // between voxels (regions). null: none (a payload's own colour volume is never replaced: it comes back on load)
      setColorField(data, shape, o = {}) {
        if (!st.head) return false;
        if (st.texC && st.head.color && st.head.color.field) { gl.deleteTexture(st.texC); st.texC = null; st.head.color = null; }
        if (!data) { st.useCol = false; redraw(); return true; }
        if (st.head.color) return false;
        st.texC = tex(1, data, shape);
        if (o.nearest) for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
        st.head.color = {lo: o.lo ?? 0, hi: o.hi ?? 1, min: o.lo ?? 0, max: o.hi ?? 1, field: o.kind || 'field', shape: shape.slice()};
        this.setColorRange(o.lo ?? 0, o.hi ?? 1);
        return true;
      },
      // a part of a page's colour field changed (setColorField's data, the same shape, edited in place): only the
      // sub-box [z0, y0, x0, z1, y1, x1) (ends exclusive) uploaded again - the mask editor's eraser preview, per frame;
      // o.moving: drawn as while turning (a drag of the page's own: coarse only where a still frame is slow)
      updateColorField(data, box, o = {}) {
        const c = st.head && st.head.color, sh = c && c.shape;
        if (!st.texC || !c || !c.field || !sh || !data || data.length !== sh[0] * sh[1] * sh[2]) return false;
        const b = box || [0, 0, 0, sh[0], sh[1], sh[2]];
        const lo = [0, 1, 2].map(k => Math.max(0, Math.min(sh[k], Math.floor(b[k])))), hi = [0, 1, 2].map(k => Math.max(lo[k], Math.min(sh[k], Math.ceil(b[k + 3]))));
        if (hi.some((v, k) => v <= lo[k])) return true;
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, st.texC);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, sh[2]); gl.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, sh[1]);
        gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, lo[2]); gl.pixelStorei(gl.UNPACK_SKIP_ROWS, lo[1]); gl.pixelStorei(gl.UNPACK_SKIP_IMAGES, lo[0]);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, lo[2], lo[1], lo[0], hi[2] - lo[2], hi[1] - lo[1], hi[0] - lo[0], gl.RED, gl.UNSIGNED_BYTE, data);
        for (const p of [gl.UNPACK_ROW_LENGTH, gl.UNPACK_IMAGE_HEIGHT, gl.UNPACK_SKIP_PIXELS, gl.UNPACK_SKIP_ROWS, gl.UNPACK_SKIP_IMAGES]) gl.pixelStorei(p, 0);
        gl.activeTexture(gl.TEXTURE0);
        if (o.moving) moving();
        redraw();
        return true;
      },
      // the shown map's voxels replaced (the same shape; the Studio's live sharpen / blur preview): data Uint8, the
      // header's min / max of the new values; the threshold is the caller's (setLevel after)
      setData(data, o = {}) {
        if (!st.head || st.multi || !data || data.length !== st.data.length) return false;
        st.data = data; st.data0 = null;
        if (o.min != null) st.head.min = o.min;
        if (o.max != null) st.head.max = o.max;
        const sh = st.head.shape, w = st.rmask ? regionMasked(data) : data;
        if (w !== data) { st.data0 = data; st.data = w; }
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, sh[2], sh[1], sh[0], gl.RED, gl.UNSIGNED_BYTE, st.data);
        st.oIso = -1; occLater(0); redraw();
        return true;
      },
      // voxels hidden by the page (a segmentation's hidden regions: Uint8 on the shown grid, 0 = hidden), on top of a
      // zone's weights (setZone); null: none
      setRegionMask(m) {
        if (!st.head || !st.data || st.multi) return false;
        st.rmask = m && m.length === (st.data0 || st.data).length ? m : null;
        return this.setZone(st.zoneW || null);
      },
      setLighting(mode) { st.light = ['simple', 'soft', 'full'].includes(mode) ? mode : 'simple'; for (const fn of st.graphicsFns) fn({...st.graphics}); redraw(); },
      setGraphics(patch) {
        const before = st.graphics; st.graphics = graphicsSettings(patch, before);
        if (st.graphics.raytrace !== before.raytrace) {
          if (st.graphics.raytrace !== 'progressive') rtT.t0 = 0;
          else { rtStart('raytrace on'); try { localStorage.setItem('celeris-v3-rt-used', '1'); } catch (e) { /* no storage */ } }
          rlReset();                                 // (the loading note and a give-up: off and on tries again)
        } else if (st.graphics.raytrace === 'progressive') {
          // (a medium turned on or off: the tracer's other variant - VOLUMETRIC 1 / 0, rayPrograms - starts as the tracer
          // does, in the background with its warming draw; the timeline records it)
          // (the specks the same: VOLUMETRIC + SPECKS)
          const vb = volVariant(volumetricOf(before)), va = volVariant(volumetricOf(st.graphics));
          if (vb !== va) { rtStart(va === 2 ? 'specks on' : vb === 2 && va ? 'specks off' : va ? 'media on' : 'media off'); if (!BG.t && !BG.queued) rl.t0 = 0; }
        }
        for (const fn of st.graphicsFns) fn({...st.graphics});
        const changed = Object.keys(st.graphics).filter(k => st.graphics[k] !== before[k]);
        const po = postOnly();
        if (changed.length && ray.count > 0 && !ray.exporting && changed.every(k => po.includes(k))) {   // the samples stay
          ray.dirty = ray.blend; st.rev++; st.settle = 2; if (!st.raf) st.raf = requestAnimationFrame(draw);
        } else redraw();
      },
      get graphics() { return {...st.graphics}; },
      // the scene's own lights for the path tracer (RAY_GLSL rtLP / rtLC / rtLD / rtLE, at most 8): each {P, C, D, E} as
      // four numbers (studioscene.js lightsOf converts the Studio's lights); a change starts the samples again
      setLights(list) {
        const L = (list || []).slice(0, 8).map(x => ({P: x.P.slice(0, 4), C: x.C.slice(0, 4), D: x.D.slice(0, 4), E: x.E.slice(0, 4)}));
        if (JSON.stringify(L) === JSON.stringify(st.rtLights || [])) return;
        st.rtLights = L; redraw();
      },
      get lights() { return (st.rtLights || []).map(x => ({...x})); },
      // the Studio's fog, drawn by the screen pass (both renderers alike): {depth: {start, end (depth behind the centre of
      // rotation, box units), density, falloff 0 linear | 1 smooth | 2 exp, color [r, g, b] | null (the background)},
      // focus: {centre [x, y, z] (box units), radius, softness, strength, fade 0 background | 1 desaturate | 2 transparent,
      // color}} or null; the traced samples stay
      setFog(o) {
        const v = o && (o.depth || o.focus) ? {depth: o.depth || null, focus: o.focus || null} : null;
        if (JSON.stringify(v) === JSON.stringify(st.post || null)) return;
        st.post = v;
        if (ray.count > 0 && !ray.exporting) { ray.dirty = ray.blend; st.settle = 2; if (!st.raf) st.raf = requestAnimationFrame(draw); } else redraw();
      },
      get fog() { return st.post ? JSON.parse(JSON.stringify(st.post)) : null; },
      get raytrace() {
        const reason=rayReason(),requested=st.graphics.raytrace==='progressive',off=screenOff();
        // screen: whether the view itself is traced (false on a software renderer: exports only, screenNote says so)
        return {lastExport:ray.lastExport||null,exporting:!!ray.exporting,sums:!!ray.blend,supported:ray.floatTargets&&!ray.error,active:requested&&!reason&&!off&&!st.moving&&!ray.preparing,samples:ray.count,target:rayTarget(),
          screen:!off,screenNote:requested&&!reason&&off ? SOFT_TRACE_NOTE : '',
          preparing:requested&&!reason&&!off&&!!ray.preparing,timeline:rtT.marks.slice(),programs:rtp.size,
          note:requested&&!reason ? [sceneTr()&&sceneTr().note ? sceneTr().note() : '',(()=>{const V=volumetricOf(st.graphics);return volVariant(V)&&!volNow() ? 'The density cloud, the haze and the specks are not traced in this scene.' : '';})()].filter(Boolean).join(' ') : '',
          reason:requested ? (reason || (st.moving?'Paused during interaction.':ray.preparing?'Preparing the ray tracer on this GPU; the regular picture is shown until it is ready.':'')) : 'Ray tracing is off.'};
      },
      onGraphics(fn) { st.graphicsFns.push(fn); return () => { st.graphicsFns = st.graphicsFns.filter(f => f !== fn); }; },
      setOutlines(on) { st.outline = !!on; for (const fn of st.graphicsFns) fn({...st.graphics}); redraw(); },
      // a look from STYLES (colour, background, specular, rim, depth colours); lighting and outlines are set apart, so
      // a page can keep the user's own choice of those
      setStyle(name) { st.style = STYLES[name] ? name : 'default'; setLook(STYLES[st.style]); redraw(); },
      // the user's own colours over the style: {base, bg} as '#rrggbb', '' or null = the style's own
      setColors({base = st.over.base, bg = st.over.bg} = {}) { st.over = {base: base || '', bg: bg || ''}; setLook(st.styleDef); redraw(); },
      get colors() { return {base: st.look.baseHex, bg: st.look.bgHex, own: Object.assign({}, st.over)}; },
      get background() { return st.look.bgHex; },
      view(axis) {
        // 'side': from the side with z up, turned a little about z so x and y both show (the shift preview, mapshift.js)
        st.q = axis === 'z' ? [0, 0, 0, 1] : axis === 'y' ? qaxis([1, 0, 0], -Math.PI / 2)
          : axis === 'side' ? qmul(qaxis([1, 0, 0], Math.PI / 2), qaxis([0, 1, 0], 0.5)) : qaxis([0, 1, 0], Math.PI / 2);
        redraw();
      },
      // the view as a PNG data URL in the present look; background 'shown' | 'white' | 'transparent'; scale: device
      // pixels per CSS pixel (2: a sharper picture for papers)
      // supersample: the picture drawn at k x its size and averaged down (default 2 on a GPU, when it fits the size
      // limits; 1 = as before): edges and outlines come out smooth, as a figure needs (at
      // 1, a saved picture has the screen's stair-stepped edges and 2 px outlines)
      snapshot({background = 'shown', scale = 0, supersample = 0} = {}) {
        st.levelLive = 0; clearTimeout(MLN.settle);  // (a picture draws the mesh's lines, never the drag's stand-in)
        if (st.oTimer) makeOcc();                   // a level still settling: its own shading
        st.moving = false; st.bgOut = background;
        st.forceStill = true;                       // (full quality, also within a stream's busy() time)
        const s0 = scale || Math.min(window.devicePixelRatio || 1, 2) * graphicsBudget(st.graphics, false, software).scale;
        const W = Math.max(1, Math.round(canvas.clientWidth * s0)), H = Math.max(1, Math.round(canvas.clientHeight * s0));
        const k = ssFactor(W, H, supersample, false);
        let url = null;
        try {
          if (k > 1) {                              // (an allocation that fails - GL_OUT_OF_MEMORY, an incomplete target,
            try {                                   // a canvas the browser keeps smaller, a lost context: the 1x picture)
              glErrors(); st.scale = s0 * k; draw();
              url = drawnAt(W * k, H * k) ? downsampled(W, H) : null;
            } catch (e) { console.warn('the supersampled picture failed; drawn at 1x', e); url = null; }
            if (!url) { st.ssFailed = (st.ssFailed || 0) + 1; if (st.releaseExportTargets) st.releaseExportTargets(); }
            st.lastSupersample = url ? k : 1;
          } else st.lastSupersample = 1;
          if (!url) { st.scale = scale || 0; draw(); url = canvas.toDataURL('image/png'); }
          return url;
        } finally { st.forceStill = false; st.bgOut = null; st.scale = 0; if (!st.dead && !gl.isContextLost()) draw(); }
      },
      // a full-quality frame drawn now, in this task (level 0, no stream reduction): a page's own screenshot reads the
      // canvas right after (modelview.js snapshot)
      still() { st.levelLive = 0; clearTimeout(MLN.settle); st.forceStill = true; try { draw(); } finally { st.forceStill = false; } },   // (a video frame: the mesh's lines)
      // samples: this export's own count (a movie's frames); capture(canvas): called right after the last sample, in the same
      // task (the drawing buffer is still there), its result returned instead of the PNG
      // supersample (still pictures, not a movie's capture): traced at 2 x the size and averaged down when that stays
      // within 8 M pixels (the edges' and outlines' stair steps and the speckle along outlines - the outline read from a
      // partly covered pixel's mean depth - go; ~4 x the time: 1BRS 900 x 700, 256 samples, RTX 5080 1.3 -> 4.4 s)
      async snapshotAsync({background='shown',scale=0,signal,onProgress,samples=0,capture=null,supersample=0}={}) {
        if(signal?.aborted || st.dead) throw new DOMException('Export cancelled.','AbortError');
        if(st.graphics.raytrace!=='progressive' || rayReason()) return api.snapshot({background,scale,supersample});
        if(ray.exporting) throw new Error('A ray-traced export is already running.');
        if(st.oTimer) makeOcc();
        clearTimeout(view.still); // Settle the transient motion timer before yielding between samples.
        // (and a stream's: a ray-traced export just after an atom update was blocked by busy and then cancelled by the
        // busy timer's redraw)
        clearTimeout(st.busyTimer); st.busy = false;
        // (and the threshold's: the mesh's lines made now - the settling timer's redraw cancelled an export started
        // just after a level change)
        clearTimeout(MLN.settle); st.levelLive = 0;
        const old={background:st.bgOut,scale:st.scale,moving:false},epoch=ray.epoch;
        const s0=scale||Math.min(window.devicePixelRatio||1,2)*graphicsBudget(st.graphics,false,software).scale;
        const W0=Math.max(1,Math.round(canvas.clientWidth*s0)),H0=Math.max(1,Math.round(canvas.clientHeight*s0));
        const ssk0=capture?1:ssFactor(W0,H0,supersample,true);
        // the samples asked for are per output pixel: supersampled k x k, each sub-pixel gets N / k^2 (at least 1) - the
        // same samples per output pixel, the same noise and about the same time as the 1x export (N per
        // sub-pixel would be 4N per output pixel, 4x the time)
        const N=samples>0?Math.round(samples):rayTarget(),err0=ray.error;
        let ssk=ssk0;
        ray.exporting=true;st.moving=false;st.bgOut=background;ray.count=0;ray.key='';
        const abort=()=>{if(signal?.aborted || st.dead || ray.epoch!==epoch) throw new DOMException('Ray-traced export cancelled.','AbortError');};
        // each sample waits for the GPU (a fence) before the next is queued: hundreds of samples queued at once held the
        // GPU past its watchdog - a lost context gave a black picture, or the page hung (exports above 256 samples)
        // (a queue of fences: the GPU keeps up to 3 samples in hand; yields through a MessageChannel, which a browser does
        // not clamp to 4 ms as it does nested setTimeout(0) - that cost ~4 ms a sample)
        const fences=[];
        const yieldNow=()=>new Promise(resolve=>{const ch=new MessageChannel();ch.port1.onmessage=()=>resolve();ch.port2.postMessage(0);});
        const idle=async(depth)=>{
          fences.push(gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0));gl.flush();
          while(fences.length>depth) {
            const f=fences[0];
            for(let i=0;;i++) { const r=gl.clientWaitSync(f,0,0);
              if(r===gl.ALREADY_SIGNALED||r===gl.CONDITION_SATISFIED||r===gl.WAIT_FAILED||gl.isContextLost()) break;
              await (i<200?yieldNow():new Promise(resolve=>setTimeout(resolve,2))); }
            gl.deleteSync(fences.shift());
          }
          if(performance.now()-lastYield>50) { lastYield=performance.now(); await new Promise(resolve=>setTimeout(resolve,0)); }   // (the page stays responsive)
        };
        let lastYield=performance.now();
        const lost=()=>{if(gl.isContextLost()) throw new Error('The browser lost the WebGL context during the ray-traced export (the GPU was reset); try fewer pixels.');};
        const t0=performance.now();
        // one export at k x k (k 1: as asked)
        const run=async k=>{
          ssk=k;st.scale=k>1?s0*k:(scale||0);ray.count=0;ray.key='';
          ray.target=k>1?Math.max(1,Math.ceil(N/(k*k))):(samples>0?Math.round(samples):0);
          if(k>1) glErrors();
          for(let first=true;;first=false) {
            abort();draw();lost();if(rayReason()) throw new Error(rayReason());
            if(first && st.scale>0) {                // the size asked for, or an explicit refusal (it was cut silently)
              const W=Math.round(canvas.clientWidth*st.scale),H=Math.round(canvas.clientHeight*st.scale);
              if(Math.abs(canvas.width-W)>1||Math.abs(canvas.height-H)>1||gl.drawingBufferWidth<canvas.width||gl.drawingBufferHeight<canvas.height||(k>1&&!drawnAt(W,H)))
                throw new Error(`A ray-traced export is limited to ${Math.min(canvas.width,gl.drawingBufferWidth)} x ${Math.min(canvas.height,gl.drawingBufferHeight)} px here (16 M pixels, the GPU's texture size, the browser's canvas); ${W} x ${H} px were asked for.`);
            }
            onProgress?.(k>1?{samples:Math.min(N,ray.count*k*k),target:N}:{samples:ray.count,target:rayTarget()});
            if(ray.count>=rayTarget()) break;
            await idle(3);lost();
          }
          abort();lost();                          // (no await before the capture: the drawing buffer is this task's)
          const out=capture ? capture(canvas) : k>1 ? downsampled(W0,H0) : canvas.toDataURL('image/png');
          if(!out) throw new Error('the supersampled picture could not be read');
          ray.lastExport={samples:ray.count*k*k,subSamples:ray.count,ms:Math.round(performance.now()-t0),w:k>1?W0:canvas.width,h:k>1?H0:canvas.height,denoised:ray.blend&&st.graphics.rtDenoise>0,supersample:k};
          return out;
        };
        try {
          abort();
          try { return await run(ssk0); }
          catch(e) {
            // supersampled and failed (an allocation, the browser's canvas, the GPU): the export at 1x, as asked
            if(ssk0<=1||e.name==='AbortError'||st.dead||gl.isContextLost()) throw e;
            console.warn('the supersampled ray-traced export failed; traced at 1x',e);st.ssFailed=(st.ssFailed||0)+1;
            fences.forEach(f=>gl.deleteSync(f));fences.length=0;
            if(ray.error!==err0){ray.error=err0;dropRay();}   // (the 2x buffers that could not be allocated: not this view's fault)
            dropRay();if(st.releaseExportTargets) st.releaseExportTargets();   // (the 2x buffers and a page's 2x targets freed before the 1x try)
            return await run(1);
          }
        } finally {
          fences.forEach(f=>gl.deleteSync(f));
          ray.exporting=false;ray.target=0;st.bgOut=old.background;st.scale=old.scale;if(ray.epoch===epoch)st.moving=old.moving;
          ray.count=0;ray.key='';if(!st.dead) redraw();
        }
      },
      // ms per frame (sharp and while moving) over n frames, the GPU waited for each time; and the occupancy's ms
      timing(n = 20) {
        const one = () => { draw(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); };
        const run = mv => { st.moving = mv; st.forceCoarse = mv; one(); const t0 = performance.now(); for (let i = 0; i < n; i++) one(); return (performance.now() - t0) / n; };
        const out = {sharp: run(false), w: canvas.width, h: canvas.height};
        out.moving = run(true);
        st.moving = false; st.forceCoarse = false;
        st.timeOcc = true; makeOcc(); st.timeOcc = false; out.occupancy = st.oMs; out.path = st.oPath;
        draw();
        return out;
      },
      // the surface point under a pointer position (client px), as the shader finds it (the same ray, cut and level; the
      // crossing refined on the trilinear density, as the shader does): {q: [x, y, z] 0..1 of the shown cube, vox: [x, y,
      // z] voxel of the map file (voxel i at i), apix, tile} or null. Several maps: the surface of the shown field (the
      // union, morph, difference, linear); side by side: the map of the tile under the pointer (tile = its map's index)
      pick(cx, cy) {
        const hd = st.head; if (!hd || (!st.data && !st.mdata)) return null;
        const rc = canvas.getBoundingClientRect(), m = st.multi;
        let fx = (cx - rc.left) / Math.max(rc.width, 1), fy = (cy - rc.top) / Math.max(rc.height, 1), W = rc.width, H = rc.height, tile = -1;
        if (m && m.tiles && m.mode === 'all') {
          const t = (st.tileRects || []).find(r => fx >= r.x && fx < r.x + r.w && fy >= r.y && fy < r.y + r.h);
          if (!t) return null;
          tile = t.map; fx = (fx - t.x) / t.w; fy = (fy - t.y) / t.h; W *= t.w; H *= t.h;
        }
        const ux = fx * 2 - 1, uy = 1 - fy * 2;
        const R = mat3FromQuat(st.q);                 // column-major, as uniformMatrix3fv reads it
        const mv = v => [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2], R[2] * v[0] + R[5] * v[1] + R[8] * v[2]];
        const sh = hd.shape, mx = Math.max(...sh), ext = [sh[2] / mx, sh[1] / mx, sh[0] / mx];
        const lens = lensOf(st.graphics);
        const ro = mv([-st.pan[0], -st.pan[1], st.dist * lens.k]).map((x, k) => x + st.ctr[k]);
        let rd = mv([ux * W / Math.max(H, 1), uy, -lens.focal]);
        const L = Math.hypot(...rd); rd = rd.map(x => x / L);
        let tn = -Infinity, tf = Infinity;
        for (let k = 0; k < 3; k++) {
          const a = (-ext[k] / 2 - ro[k]) / rd[k], b = (ext[k] / 2 - ro[k]) / rd[k];
          tn = Math.max(tn, Math.min(a, b)); tf = Math.min(tf, Math.max(a, b));
        }
        if (tf < Math.max(tn, 0)) return null;
        tn = Math.max(tn, 0);
        const fwd = mv([0, 0, 1]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        const at = t => [0, 1, 2].map(k => (ro[k] + rd[k] * t) / ext[k] + 0.5);
        // trilinear byte values (0..1) of channel c of an interleaved array (stride 1 or 4), as LINEAR filtering reads them
        const tri = (arr, stride, c, q) => {
          const p = [q[0] * sh[2] - 0.5, q[1] * sh[1] - 0.5, q[2] * sh[0] - 0.5], n = [sh[2], sh[1], sh[0]];
          const i0 = p.map((x, k) => Math.min(n[k] - 1, Math.max(0, Math.floor(x)))), i1 = i0.map((x, k) => Math.min(n[k] - 1, x + 1));
          const f = p.map((x, k) => Math.min(1, Math.max(0, x - i0[k])));
          const g = (x, y, z) => arr[((z * sh[1] + y) * sh[2] + x) * stride + c];
          const l = (y, z) => g(i0[0], y, z) * (1 - f[0]) + g(i1[0], y, z) * f[0];
          return ((l(i0[1], i0[2]) * (1 - f[1]) + l(i1[1], i0[2]) * f[1]) * (1 - f[2]) + (l(i0[1], i1[2]) * (1 - f[1]) + l(i1[1], i1[2]) * f[1]) * f[2]) / 255;
        };
        // the field above its level (>= 0: inside), as the shader's d(q) >= iso / fieldv >= 0.5
        const ch = (k, q) => tri(st.mdata[k >> 2], 4, k & 3, q);
        const field = q => {
          if (!m) return tri(st.data, 1, 0, q) - st.iso;
          if (tile >= 0) return ch(tile, q) - m.lv[tile];
          if (m.mode === 'linear') { const Lw = m.lin || {w: [], c: -1}; let v = Lw.c; for (let k = 0; k < m.n; k++) v += (Lw.w[k] || 0) * ch(k, q); return v; }
          if (m.mode === 'morph') return (1 - m.t) * (ch(m.a, q) - m.lv[m.a]) + m.t * (ch(m.b, q) - m.lv[m.b]);
          let best = -2;
          for (let k = 0; k < m.n; k++) if (m.on[k] && !(m.mode === 'diff' && k === 0)) best = Math.max(best, ch(k, q) - m.lv[k]);
          return best;
        };
        let hit = null;
        if (st.cut > 0) {
          const tc = (st.depth + dot(st.ctr, fwd) - dot(ro, fwd)) / dot(rd, fwd);
          if (st.cut === 2) { if (tc >= tn && tc <= tf) hit = at(tc); }
          else if (tc > tn) tn = tc;
        }
        if (!hit) {
          const dt = Math.hypot(...ext) / Math.min(900, 3 * mx);
          for (let t = tn; t <= tf; t += dt) {
            if (field(at(t)) < 0) continue;
            let a = Math.max(tn, t - dt), b = t;      // refine the crossing, as the shader does
            if (t > tn) for (let k = 0; k < 8; k++) { const c = 0.5 * (a + b); if (field(at(c)) >= 0) b = c; else a = c; }
            hit = at(b); break;
          }
        }
        if (!hit) return null;
        const cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || [hd.crop, hd.crop, hd.crop];
        return {q: hit, vox: [cs[2] + hit[0] * cz[2] - 0.5, cs[1] + hit[1] * cz[1] - 0.5, cs[0] + hit[2] * cz[0] - 0.5],
                apix: hd.apix_file, tile};
      },
      // more overlays drawn after every frame (besides onFrame): addFrame(fn) -> a function that removes it
      addFrame(fn) { st.frameFns.push(fn); return () => { st.frameFns = st.frameFns.filter(f => f !== fn); }; },
      // the view's turn as a quaternion [x, y, z, w]; turn(rad): about the view's vertical axis (as a sideways drag)
      get orientation() { return st.q.slice(); },
      set orientation(q) { st.q = q.slice(0, 4); redraw(); },
      turn(rad, axis = [0, 1, 0]) { st.q = qmul(st.q, qaxis(axis, rad)); redraw(); },
      // one sharp frame now, at `scale` device pixels per CSS pixel and with this background ('shown' | 'white' |
      // 'transparent'), for a video's frames (v3tools.js); frames(null) puts the screen's back
      frame(o) {
        if (!o) { st.bgOut = null; st.scale = 0; st.moving = false; redraw(); return; }
        if (st.oTimer) makeOcc();
        clearTimeout(view.still); st.moving = false; st.bgOut = o.background || 'shown'; st.scale = o.scale || 0;
        cancelAnimationFrame(st.raf); st.raf = 0;
        clearTimeout(ray.wait); ray.wait = 0;
        st.videoFrame=true;try{draw();}finally{st.videoFrame=false;}
      },
      get head() { return st.head; },
      get state() { return st; },
      // the ray tracer's program sources on this GPU (prewarm): the running mean / denoiser's, and the map tracer's
      // or - source given (a page scene tracer's source function, modelview traceSource) - that scene tracer's
      // (vol: volVariant - 0 plain, 1 with the media, 2 with the specks too)
      raySources(source, vol = 0) {
        const tr = source ? {source, label: 'scene tracer'} : null;
        return rtSupportSpecs().concat(raySpecs(tr, !tr, vol)).map(([src, name]) => ({vs: VS, src, name}));
      },
      // hooks for overlays drawn over the map (modeloverlay.js): called after every frame; the camera of that frame
      // (rot: column-major, as the shader's rot; a box point p is at rot^T p in the camera frame, the eye at
      // (-pan, dist), the screen at z = -1.8 in front of it); the scene's depth code per device pixel ((t - dist + 1)
      // / 2 in alpha, 255 = nothing; row 0 at the bottom); moving the view
      set onFrame(fn) { st.onFrame = fn || null; redraw(); },
      // a page's own scene pass (w, h): called with the scene target bound instead of the surface program, it writes colour
      // + depth code in alpha there and leaves the GL state as it found it. this.gl, state.software / texV / texO: what it needs
      set scenePass(fn) { st.scenePass = fn || null; redraw(); },
      // a page's own path tracer for its scene (modelview.js): {source() -> GLSL (RAY_GLSL + its own main), bind(program,
      // {w, h, software}) -> true when it set its textures / uniforms (false: not ready, nothing drawn), reason() -> '' or
      // why its scene now keeps the interactive renderer, note() -> what the traced picture leaves out}. volume.js compiles
      // source() once (prog), sets the common ray uniforms, accumulates the samples and keeps the export / progress as for a map
      set sceneTracer(t) {
        // (its programs stay in the cache by their source: rtPrograms; set again, the same scene compiles nothing)
        st.tracer = t || null; redraw(); if (t && st.head) rtPrewarm('scene tracer');
      },
      get gl() { return gl; },
      get software() { return software; },
      get renderer() { return renderer; },
      // dist: the eye's distance (the framing distance st.dist x the lens's k), focal: the lens (1.8 unless fov / projection)
      camera() { const L = lensOf(st.graphics); return {rot: Array.from(mat3FromQuat(st.q)), dist: st.dist * L.k, focal: L.focal, frame: st.dist, pan: st.pan.slice(), ctr: st.ctr.slice(), w: st.sw, h: st.shh, moving: !!st.moving}; },
      // the lens of both renderers: {focal, k (eye distance / framing distance), eye (the eye's distance now)}
      get lens() { const L = lensOf(st.graphics); return {...L, eye: st.dist * L.k}; },
      readDepth() {
        if (!st.scene || !st.sw) return null;
        const d = new Uint8Array(st.sw * st.shh * 4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo); gl.readPixels(0, 0, st.sw, st.shh, gl.RGBA, gl.UNSIGNED_BYTE, d);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return {w: st.sw, h: st.shh, data: d};
      },
      setPan(x, y) { st.pan = [x, y]; redraw(); },
      setDist(d) { st.dist = Math.min(6, Math.max(MIN_DIST, d)); st.zoomed = true; redraw(); },
      // the centre of rotation (box units about the box's centre; [0, 0, 0] the box's centre) and the nearest zoom:
      // focus on a part (a residue) and turn about it
      setCenter(c, minDist) { st.ctr = (c || [0, 0, 0]).slice(0, 3); st.focusPt = null; if (minDist) st.minDist = minDist; redraw(); },
      // the focus of depth of field: a point (box units) or null (the centre of rotation); focusAt(clientX, clientY) puts it
      // on what is under the pointer (st.pointAt - a model view's atom -, else the map's surface) and returns it or null;
      // pickFocus(on): the next click sets it (the Focus here tool)
      setFocusPoint(p) { st.focusPt = p ? [+p[0], +p[1], +p[2]] : null; for (const fn of st.graphicsFns) fn({...st.graphics}); redraw(); },
      get focusPoint() { return st.focusPt ? st.focusPt.slice() : null; },
      get focusLens() { return st.head ? focusLens(st.graphics) : null; },
      // an older look's focus offset (box units) as A in this view's box, clamped as focusA (null: no map yet) - Studio
      // moves its scene's own graphics with it (migrateFocus does the view's)
      legacyFocusA(focus, focusA = 0) { if (!st.head) return null; const r = GRAPHICS_RANGES.focusA; return Math.max(r[0], Math.min(r[1], (+focusA || 0) + (+focus || 0) * boxAOf(st.head))); },
      focusAt(cx, cy) {
        let p = st.pointAt ? st.pointAt(cx, cy) : null;
        if (!p) { const h = api.pick(cx, cy), sh = st.head && st.head.shape; if (h && sh) { const m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m]; p = h.q.map((x, k) => (x - 0.5) * ext[k]); } }
        st.focusPick = false; canvas.style.cursor = '';
        if (p) api.setFocusPoint(p); else for (const fn of st.graphicsFns) fn({...st.graphics});
        return p;
      },
      pickFocus(on = true) { st.focusPick = !!on; canvas.style.cursor = on ? 'crosshair' : ''; for (const fn of st.graphicsFns) fn({...st.graphics}); },
      get focusPicking() { return !!st.focusPick; },
      // labels (residue labels, measurement labels, the overlays' text): shown or not, in the page and in exports
      setLabels, get labelsShown() { return !st.hideLabels; }, onLabels(fn) { st.labelFns.push(fn); return () => { st.labelFns = st.labelFns.filter(f => f !== fn); }; },
      // surface: 'solid' | 'mesh' (the isosurface's triangle edges or grid-plane contours as lines, VS_MLINE; see-through) | 'transparent' (faint
      // over the background, so what is drawn over it reads)
      setSurface(mode, transparency) {
        mode = surfaceAllowed(mode);                // (this session fell back to the mesh after a lost context)
        st.surfaceMode=['solid','transparent','mesh'].includes(mode)?mode:'solid';st.mesh=st.surfaceMode==='mesh'?1:0;
        const value=typeof transparency==='number'&&Number.isFinite(transparency)?Math.max(0,Math.min(0.9,transparency)):st.surfaceMode==='transparent'?0.65:0;
        st.salpha=st.surfaceMode==='solid'?1:1-value;for(const fn of st.graphicsFns)fn({...st.graphics});redraw();
      },
      get surfaceContext(){return surfCtx;},
      get surface(){return {mode:st.surfaceMode||(st.mesh?'mesh':st.salpha<1?'transparent':'solid'),transparency:1-st.salpha};},
      // a zone: each voxel's density pulled to 0 by a weight (Uint8Array on the shown grid, 255 = kept as it is;
      // null: the whole map again). The threshold is untouched; the occupancy is remade
      setZone(w) {
        if (!st.head || !st.data || st.multi) return false;
        if (!st.data0) st.data0 = st.data;
        const src = st.data0;
        let out = src;
        st.zoneW = w && w.length === src.length ? w : null;
        if (w && w.length === src.length) {
          const z = Math.round(255 * Math.min(1, Math.max(0, -st.head.min / (st.head.max - st.head.min)))), R = st.rmask;
          out = new Uint8Array(src.length);
          for (let i = 0; i < src.length; i++) { const v = src[i]; out[i] = R && !R[i] ? Math.min(v, z) : v > z ? z + (((v - z) * w[i] + 127) / 255 | 0) : v; }
        } else if (st.rmask) out = regionMasked(src);
        st.data = out;
        const sh = st.head.shape;
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, sh[2], sh[1], sh[0], gl.RED, gl.UNSIGNED_BYTE, out);
        st.oIso = -1; occLater(0); redraw();
        return true;
      },
      redraw() { redraw(); },
      surfaceDepth,                                 // (modelview.js: the mesh's front layer in a model view)
      meshLayerDepths: () => (MLN.tex ? lineLayerDepths(gl, MLN.fbo, MLN.w, MLN.h) : null),
      // the mesh's lines drawn now: {own: this view's (a map alone), n segments, ms to extract them}
      get meshLines() { const own = meshOwn() && !!st.meshNow; return {own, n: own ? MLN.n : 0, ms: MLN.ms, made: MLN.made || 0, over: !!(st.mesh && MLN.data === st.data && !MLN.ok), fbFail: MLN.fbFail || '', style: MLN.sty || null}; },
      get motion() { return view.MOTION; },
      setMotion(mode) {                             // 'sharp' | 'auto' | 'coarse' while turning; remembered per browser
        if (!MOTION_MODES.includes(mode)) return;
        view.MOTION = mode; st.mLevel = st.mStart = mode === 'coarse' ? 3 : 0; st.mIv = []; st.mDrag = false;
        try { localStorage.setItem('celeris-v3-motion', mode); } catch (e) { /* no storage: this view only */ }
        redraw();
      },
      dispose() {
        for (const r of LIVE) if (r.deref() === api) LIVE.delete(r);
        if (typeof window !== 'undefined') window.removeEventListener('keydown', onLabelKey);
        st.dead = true;clearTimeout(view.still);clearTimeout(st.settleTimer);canvas.removeEventListener('webglcontextlost', onLost);canvas.removeEventListener('webglcontextrestored', onRestored);if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);if (view.lostNote) view.lostNote.remove();dropRay();rtp.drop();bloomDrop();clearTimeout(BL.poll);if(view.majTex)gl.deleteTexture(view.majTex); ro.disconnect(); clearTimeout(st.oTimer); cancelAnimationFrame(st.raf); dropFrames(); gpuTimer.dispose();
        clearTimeout(st.rtPause); clearTimeout(st.busyTimer); clearTimeout(view.fencePoll); for (const x of fences.splice(0).concat(stripFences.splice(0))) gl.deleteSync(x.f); if (view.reducedEl) { reducedNote(false); view.reducedEl.remove(); } rtLoadNote(''); if (rl.el) rl.el.remove(); if (st.lostNoteEl) st.lostNoteEl.remove();
        for (const k of ['texV', 'texC', 'texM', 'texO', 'texOs', 'scene', 'sceneAux']) if (st[k]) gl.deleteTexture(st[k]);
        dropTileOcc();
        for (const t of [MLN.tex, MLN.ztex]) if (t) gl.deleteTexture(t); if (MLN.depth) gl.deleteRenderbuffer(MLN.depth); gl.deleteFramebuffer(MLN.fbo);
        dropSZ();
        gl.deleteBuffer(MLN.seg); gl.deleteBuffer(MLN.corner); gl.deleteVertexArray(MLN.vao); gl.deleteProgram(progLine);
        st.mv.forEach(t => gl.deleteTexture(t)); gl.deleteTexture(dummyR); gl.deleteTexture(dummyRGBA); gl.deleteTexture(dummy2);
        for (const p of [prog, progOcc, progOmip, progPost]) gl.deleteProgram(p);
        gl.deleteFramebuffer(st.fbo); gl.deleteFramebuffer(st.fboOcc);
        // the context given back: a browser keeps about 16 WebGL contexts and takes the oldest view's away past that,
        // and a disposed view's stayed until the garbage collector found its canvas (one per job page or Studio scene
        // visited). Only for a canvas that has left the page: one still shown may get a new view, whose context
        // would be this one
        setTimeout(() => {
          try { if (!canvas.isConnected) { const x = gl.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); } }
          catch (e) { /* gone already */ }
        }, 500);
      },
    };
    Object.assign(view, {api});
  }
  Object.assign(VP, {viewApi});
})();
