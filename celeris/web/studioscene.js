// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A Studio scene drawn in the dashboard's viewer (volume.js + modelview.js): several models joined into one trace on the
// frame's grid (studio.py resolve), each object's style and colours as per-residue representations / colours over
// modelview's ribbon (modelview reps / customColors), one volume (the first visible map, else the models' molecular
// surface coloured by the model), labels, distances and an interface's bonds on the labels layer. Used by the Studio
// page (studio.js) and by the standalone view (view.js) for a spec with `objects`, so cel.render renders saved scenes.
//   s = CelerisStudioScene.create(host, {api(path, body) -> Promise of JSON, url(path) -> URL with the project, onPick(info),
//       onStatus(text)})
//   s.apply(spec) -> Promise of {ok, warnings, resolved}; s.restyle(spec) (no server round trip when the objects, their
//   visibility, surfaces and the interface are unchanged); s.camera(); s.spec(); s.snapshot({scale, background, samples,
//   width, height, onProgress}) -> Promise of a PNG data URL (ray traced when graphics.raytrace is 'progressive', with
//   the labels layer); s.select(text, object) -> Uint8Array per residue (s.selectAtoms: the atoms, web/studiosel.js); s.residueOf(spec) / s.atomOf(spec); s.focusResidue(r)
//   CelerisStudioScene.CHAIN: the scene's chain colours (the dashboard's accent cyan, amber, the job-kind colours)
//
// The scene is one script in seven files that share window.CelerisStudioSceneParts while they load (removed at the
// end of this file, the last one). A page lists them in this order (webfiles.STUDIOSCENE_JS;
// tests/test_script_parts.py):
//   ssbase.js        colours, schemes, the Studio's looks, legends, PNG text, map statistics, zones (no scene yet)
//   ssviewsel.js     a scene's residues, selections, roving detail, bond and label layout   sceneSel(scene)
//   ssviewcolour.js  a scene's colours, representations, the interface, labels              sceneColours(scene)
//   ssviewload.js    a scene's frame and trace, states, morphs and fades                    sceneLoad(scene)
//   ssviewlook.js    a scene's look, the other maps, lights and fog                         sceneLook(scene)
//   ssviewdraw.js    a scene's overlay drawing, colour key, potential, camera, snapshot     sceneDraw(scene)
//   studioscene.js   create() (the scene's state, then the parts above, then its methods), the export
// A file takes what it needs from the earlier ones in its first lines (const {...} = SSP) and gives what later ones
// use in its last (Object.assign(SSP, {...})). create() does the same with `scene`, the one object a scene's parts
// share: a part's first lines take the earlier parts' names, its last give its own. A name of a LATER part is
// written scene.name where it is used; a variable that is set after it is made (the viewer, the model view mv,
// the resolved scene rs, the spec sp ...) stays a variable of the part that declares it, which gives the others
// scene.name as a getter / setter of it (Object.defineProperties), so they read and set the one variable.
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts;       // this script's parts (the header: the list)
  const {G, CHAIN, BOND, SCHEMES, SEQ, seqColours, STUDIO_MODES, PRESET_ALIASES, presetKey, RAMPS, rampColour,
    drawLegend, rowsHash, maxOf, planesOf, modeOf, presets, effective, scheme, pngDpi, pngText, displayFilters,
    filterText, histOf, rmsOf, within, zoneStep, numRange, levelValue} = SSP;
  function create(host, opt = {}) {
    const scene = {};                               // what this view's parts share (the header: how)
    let viewer = null, mv = null, canvas = null, rs = null, sp = null, frameUrl = '', frameBase = '', traceKey = '', serverKey = '';
    let place = null;                                // (a placement: studioplace.js on the viewer, no model view)
    const placementNow = () => place;                // (snapshot has a 'place' of its own: the colour key's)
    let resIdx = null, caOf = null, homeDist = 1.9;
    let zoneSig = null;
    const zoneRevOf = (list, kind, T) => (zoneSig = zoneStep(zoneSig, list, kind, T, !!morphNow)).rev;
    const status = t => { if (opt.onStatus) opt.onStatus(t); };
    // a morph's drawn state (web/studiomorph.js hook: spec.morph's position on the atoms) and objects fading (fade #N:
    // object -> 0..1, a movie's transient state, not in the spec)
    let morphNow = null, morphHook = null, framesOf = '', overlayN = 1;
    const MH = () => morphHook || (window.CelerisStudioMorph ? (morphHook = window.CelerisStudioMorph.hook()) : null);
    const fades = new Map();

    function freshCanvas() {
      if (place) { try { place.dispose(); } catch (e) { /* gone */ } place = null; }
      if (mv) { try { mv.dispose(); } catch (e) { /* gone */ } mv = null; }
      if (viewer) { try { viewer.dispose(); } catch (e) { /* gone */ } viewer = null; }
      host.querySelectorAll('canvas').forEach(c => c.remove());
      canvas = document.createElement('canvas');
      canvas.setAttribute('aria-label', 'Studio scene');
      canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block';
      host.appendChild(canvas);
      frameUrl = ''; traceKey = '';
      for (const e of scene.ovl.values()) e.drawn = '';   // (the new model view has no overlay meshes: drawn again from the data kept)
      return canvas;
    }
    // (a multi-model object's state: the page moves its atoms itself - studiostates.js -; the server only for all states
    // overlaid, a molecular surface drawn of it, or its interface)
    const surfObjs = s => new Set((s.reps || []).filter(e => e.style === 'surface' || e.surface === true).map(e => e.object ?? -1));
    // (a model object the page draws and places itself - its trace in its file's frame, no copies, states or surface,
    // in no comparison and no local resolution read at its atoms: hidden, shown or moved without the server)
    // (a transform the server takes: 12 finite numbers, its 3 x 3 part a rotation - studio_align.check_transform; any
    // other goes to the server, which refuses it)
    const rotation = T => {
      if (T == null) return true;
      if (!Array.isArray(T) || T.length !== 12 || !T.every(Number.isFinite) || [3, 7, 11].some(i => Math.abs(T[i]) > 1e5)) return false;
      const R = [[T[0], T[1], T[2]], [T[4], T[5], T[6]], [T[8], T[9], T[10]]];
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (Math.abs(R[0][i] * R[0][j] + R[1][i] * R[1][j] + R[2][i] * R[2][j] - (i === j ? 1 : 0)) > 2e-3) return false;
      return R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]) > 0;
    };
    const ownObj = (s, so, o, i) => !!(o.type === 'model' && rotation(o.transform) && rs && rs.traces && rs.traces[i] && !rs.traces[i].moved && rs.placed && i in rs.placed
      && !(o.assembly || o.symmetry || o.mates || o.cell) && o.style !== 'surface' && !so.has(i) && !so.has(-1) && o.state !== 'all'
      && !(rs.objects && rs.objects[i] && rs.objects[i].states) && !(s.comparisons || []).some(c => c && (c.ref === i || c.mob === i))
      && !(rs.objects || []).some(e => e && e.type === 'map' && e.localres));
    const keyOfServer = s => { const so = surfObjs(s); return JSON.stringify([s.objects.map((o, i) => { const own = ownObj(s, so, o, i); return [o.type, o.source, own ? null : o.visible, o.type === 'model' && o.style === 'surface', o.alignment || o.tomogram || null,
      o.type === 'map' && o.color_by === 'map' ? o.color_map || null : null, own ? null : o.transform || null,
      o.type === 'model' && (o.assembly || o.symmetry || o.mates || o.cell) ? [o.assembly || null, o.symmetry || null, o.mates || null, !!o.cell] : null,   // (copies: studio_symmetry)
      o.state === 'all' ? 'all' : o.state > 1 && (o.style === 'surface' || so.has(i) || so.has(-1) || (s.interface && s.interface.object === i)) ? o.state : null]; }),
      s.interface ? [s.interface.object, s.interface.a, s.interface.b, s.interface.groups || null] : null, s.molecular_surface || null,   // (an interface's look and labels: no new answer)
      (s.reps || []).filter(e => e.style === 'surface' || e.surface === true).map(e => e.object ?? null), s.comparisons || null,   // (moves, alignments and attribute files: studio_align / studio_attr)
      (s.attributes || []).map(a => [a.name, a.object, a.rows.length, rowsHash(a.rows)]),     // (every row: a value edited in the middle is a new answer)
      s.morph && s.morph.maps ? s.morph.maps : null]); };        // (a morph's maps: loaded together as frames - load)

    Object.assign(scene, {host, opt, placementNow, zoneRevOf, status, MH, fades, freshCanvas, keyOfServer});
    Object.defineProperties(scene, {
      viewer: {get: () => viewer, set: v_ => { viewer = v_; }}, mv: {get: () => mv, set: v_ => { mv = v_; }},
      canvas: {get: () => canvas, set: v_ => { canvas = v_; }}, rs: {get: () => rs, set: v_ => { rs = v_; }},
      sp: {get: () => sp, set: v_ => { sp = v_; }}, frameUrl: {get: () => frameUrl, set: v_ => { frameUrl = v_; }},
      frameBase: {get: () => frameBase, set: v_ => { frameBase = v_; }},
      traceKey: {get: () => traceKey, set: v_ => { traceKey = v_; }},
      serverKey: {get: () => serverKey, set: v_ => { serverKey = v_; }},
      place: {get: () => place, set: v_ => { place = v_; }}, resIdx: {get: () => resIdx, set: v_ => { resIdx = v_; }},
      caOf: {get: () => caOf, set: v_ => { caOf = v_; }},
      homeDist: {get: () => homeDist, set: v_ => { homeDist = v_; }},
      morphNow: {get: () => morphNow, set: v_ => { morphNow = v_; }},
      framesOf: {get: () => framesOf, set: v_ => { framesOf = v_; }},
      overlayN: {get: () => overlayN, set: v_ => { overlayN = v_; }},
    });
    SSP.sceneSel(scene); SSP.sceneColours(scene); SSP.sceneLoad(scene); SSP.sceneLook(scene); SSP.sceneDraw(scene);
    const {kindsOf, firstAtoms, cartoon, detailSet, detailInfo, select, residueOf, atomOf, atomText, analysisRunner,
      dist, stateCount, stateXyz, stateShow, morphAt, fade, frameView, ovl, liveLevel, mapStats, clipOpts, boxOfA,
      aOfBox, perA, lightsOf, fogOf, drawOver, drawKey, fields, focusResidue, focusAtoms, apply, restyle, regraph,
      camera, specNow, snapshot} = scene;
    return {apply, restyle, regraph: spec => regraph(spec) || (restyle(spec), false), camera, spec: specNow, snapshot, morphAt, fade,
      stateShow, stateCount, stateXyz,
      morphInfo: () => { const H = MH(); return H ? H.info() : null; }, get morphState() { return morphNow; }, get fades() { return new Map(fades); },
      frame: () => { frameView(); viewer.redraw(); }, select, residueOf, atomOf, atomText, focusResidue, focusAtoms,
      // the selection language on the drawn atoms (web/studiosel.js): a text's atoms, why a text does not read, the atoms'
      // table; the page's selection now (the 'sel' of a text: set at each selection, before the spec has it)
      selectAtoms: (text, object) => scene.selectAtoms(text, object), selectError: text => scene.selectError(text),
      selModel: () => (mv && mv.trace ? scene.selModel(mv.trace) : null), set selection(t) { scene.selNow = t == null ? null : String(t); }, unfocus: () => { if (mv && mv.chosen >= 0) { mv.unfocus(); return true; } return false; },
      get focused() { return mv ? mv.chosen : -1; }, dist,
      get viewer() { return viewer; }, get model() { return mv; }, get resolved() { return rs; }, get trace() { return mv && mv.trace; },
      get lastExport() { return scene.lastExport; }, effective: () => effective(sp, rs && rs.frame && rs.frame.kind === 'map' ? sp.objects[rs.frame.object] : null),
      // the server's answer out of date (an alignment saved again under its name): the next update resolves again
      invalidate() { serverKey = ''; },
      get fieldSig() { return scene.fieldSig; },
      // a change of the screen's and the lights' settings alone (regraph), with the colour key redrawn (its background);
      // false: anything else changed (the caller draws the scene)
      quiet(spec) { const ok = regraph(spec); if (ok) drawKey(); return ok; },
      liveLevel, mapStats,
      // the residues as drawn (styles, hidden objects and selections; those under a molecular surface count), 1: shown
      shownResidues: () => (scene.seen ? scene.seen.slice() : null),
      // each residue's place on the screen (CSS px in the view; NaN behind the eye): its C-alpha (P), else its first atom
      residueScreens() {
        const T = mv && mv.trace; if (!T) return null;
        const n = T.residues.key.length, out = new Float32Array(2 * n).fill(NaN);
        let first = firstAtoms.get(T);                 // (each residue's first atom: once per trace)
        if (!first) { first = new Int32Array(n).fill(-1); for (let i = 0; i < T.n_atoms; i++) if (first[T.res[i]] < 0) first[T.res[i]] = i; firstAtoms.set(T, first); }
        for (let r = 0; r < n; r++) {
          const a = caOf && caOf[r] >= 0 ? caOf[r] : first[r]; if (a < 0) continue;
          const q = mv.screenOf(a); if (q && isFinite(q.x)) { out[2 * r] = q.x; out[2 * r + 1] = q.y; }
        }
        return out;
      },
      // secondary structure per residue (modelgeom: 0 coil, 1 helix, 2 strand) and the residues' kinds
      secondary: () => (mv && mv.trace ? (mv.secondary || G.secondary(mv.trace)) : null),
      // a cartoon's shape while a slider is dragged (the scene's spec unchanged until it is let go)
      cartoonPreview: (sp, preview = true) => { if (mv && mv.trace) cartoon(mv.trace, sp, preview); },
      // roving detail: the residues it draws now (0: off) and where it last looked (the trace's voxels)
      get roving() { return {on: !!scene.rov, residues: scene.rovN, at: scene.rovAt, hooked: !!scene.rovHook}; },
      get styledAt() { return scene.styledAt; },          // (the last change of styles: a traced export rests after it)
      kinds: () => (mv && mv.trace ? kindsOf(mv.trace) : null),
      // where residues landed in the last export (its camera, its size): their atoms' centroid and extent as shares of
      // the picture ({cx, cy} 0..1 from the top left; {fw, fh} the extent's share of the width / height)
      exportPlace(residues) {
        const e = scene.lastExport, T = mv && mv.trace, VG = window.CelerisV3Geom;
        if (!e || !e.camera || !e.w || !T || !VG) return null;
        const on = new Set(residues), {s: vs, o} = G.voxToBox(viewer.head), rect = {x: 0, y: 0, w: e.w, h: e.h};
        const P = []; for (let i = 0; i < T.n_atoms; i++) if (on.has(T.res[i])) P.push([0, 1, 2].map(a => T.xyz[3 * i + a] * vs[a] + o[a]));
        if (!P.length) return null;
        const c = [0, 1, 2].map(a => P.reduce((s0, p) => s0 + p[a], 0) / P.length), q = VG.project(e.camera, c, rect);
        const pts = P.map(p => VG.project(e.camera, p, rect)).filter(p => p.front);
        const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
        return {cx: q.x / e.w, cy: q.y / e.h, fw: (maxOf(xs) + maxOf(xs, x => -x)) / e.w, fh: (maxOf(ys) + maxOf(ys, y => -y)) / e.h, atoms: P.length};
      },
      // residue r's colour as drawn ('#rrggbb'), null before a model is drawn
      residueColour(r) { if (!scene.lastCols || r < 0 || 3 * r + 2 >= scene.lastCols.length) return null; return '#' + [0, 1, 2].map(i => scene.lastCols[3 * r + i].toString(16).padStart(2, '0')).join(''); },
      // (a residue's colour before the fade: color /B like /A copies it)
      residueBase(r) { const L = scene.lastPre || scene.lastCols; if (!L || r < 0 || 3 * r + 2 >= L.length) return null; return '#' + [0, 1, 2].map(i => L[3 * r + i].toString(16).padStart(2, '0')).join(''); },
      get atomColours() { return scene.lastAtomCols; }, lightsOf: () => lightsOf(sp && sp.lights), fogOf,
      set handles(o) { scene.handles = Object.assign({on: false, sel: -1}, o || {}); drawOver(); }, get handles() { return Object.assign({}, scene.handles); },
      // the light whose handle is under (x, y) (CSS px in the view), -1: none
      lightAt(x, y) {
        const b = host.getBoundingClientRect(), L = (sp && sp.lights) || [];
        for (let i = L.length - 1; i >= 0; i--) { const s0 = scene.lightScreen[i]; if (s0 && Math.hypot(s0.x - (x - b.left), s0.y - (y - b.top)) < 13) return i; }
        return -1;
      },
      // a surface point under (x, y): its place (A) and the outward normal there (the density's gradient of the drawn
      // volume - map or molecular surface - else from the models' centre), null where nothing is drawn
      surfaceAt(x, y) {
        if (!viewer || !viewer.head) return null;
        // the drawn atom under the pointer first (modelview's pointAt, as the viewer's own Ctrl-click focus takes it), then a
        // shown map's surface; never the model's own hidden map (a focus click off the atoms
        // would take that map's surface - 40 Å in front of the molecule - and blur the whole picture)
        let box = viewer.state && viewer.state.pointAt ? viewer.state.pointAt(x, y) : null;
        // (a residue drawn under the pointer whose nearest atom lies past pointAt's 24 px - a ribbon's edge, a close
        // view: its nearest atom all the same; 'Nothing there' only where nothing is drawn - the click focus's browser
        // test took such a pixel about one run in three)
        if (!box && mv && mv.atomAt) { const a = mv.atomAt(x, y, 1e5); if (a) { const T = mv.trace, {s: vs, o} = G.voxToBox(viewer.head); box = [0, 1, 2].map(i => T.xyz[3 * a.atom + i] * vs[i] + o[i]); } }
        const mapShown = (sp && sp.objects || []).some(o => o.type === 'map' && o.visible !== false);
        if (!box && (!mv || mapShown)) {
          const hit = viewer.pick(x, y);
          if (hit && hit.box) box = hit.box;
          else if (hit && hit.vox) box = window.CelerisV3Geom.voxToBox(hit.vox, viewer.head);
        }
        if (!box) return null;
        const hd = viewer.head, d = viewer.state.data0 || viewer.state.data, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
        const at = q => { const v = [0, 1, 2].map(i => Math.round((q[i] / ext[i] + 0.5) * sh[2 - i] - 0.5)); if (v.some((x, i) => x < 0 || x >= sh[2 - i])) return 0; return d[(v[2] * sh[1] + v[1]) * sh[2] + v[0]]; };
        const e = 1.5 / m;
        let n = [0, 1, 2].map(i => { const a = box.slice(), c = box.slice(); a[i] += e; c[i] -= e; return at(c) - at(a); });   // (toward lower density: outward)
        let ln = Math.hypot(...n);
        if (!(ln > 0)) { const c = viewer.state.ctr; n = [0, 1, 2].map(i => box[i] - c[i]); ln = Math.hypot(...n) || 1; }
        n = n.map(x => x / ln);
        const cam = viewer.camera(), R = cam.rot, toEye = [R[6], R[7], R[8]];          // (the normal on the viewer's side)
        if (n[0] * toEye[0] + n[1] * toEye[1] + n[2] * toEye[2] < -0.2) n = n.map(x => -x);
        const pa = aOfBox(box), k = perA();
        return {position: pa.map(v => +v.toFixed(2)), normal: n, box, aPerBox: 1 / k};
      },
      boxOfA: a => boxOfA(a), aOfBox: b => aOfBox(b), redrawOver: drawOver, set gizmos(fn) { scene.gizmoFn = fn; drawOver(); },
      // the clip shown at once while a control or the wheel moves it (no restyle, no undo step: the command at the end
      // makes the step; the scene's spec untouched - the next restyle draws its own clip); c: a spec clip or null
      liveClip(c) {
        if (!mv || !sp) return false;
        mv.set(Object.assign({clip: 'off'}, clipOpts(c) || {}));
        return true;
      },
      // the depth extent along the view of the visible atoms (text: of a selection's), A from the centre of rotation
      // along the view, negative toward the viewer - as the clip planes: {front (nearest the viewer), back}; null: none
      clipExtent(text = null) {
        if (!mv || !viewer || !viewer.head) return null;
        const T = mv.trace, hd = viewer.head, {s, o} = G.voxToBox(hd), X = T.xyz, kinds = G.kinds(T), k = perA();
        const cam = viewer.camera(), r = cam.rot, c = cam.ctr;
        const m = text ? select(text) : null;
        if (m && !m.some(Boolean)) return null;
        const on = m ? i => m[T.res[i]] === 1 : i => (!scene.seen || scene.seen[T.res[i]]) && kinds[T.res[i]] !== G.WATER;
        const step = m ? 1 : Math.max(1, Math.floor(T.n_atoms / 50000));
        let lo = Infinity, hi = -Infinity;
        for (let i = 0; i < T.n_atoms; i += step) {
          if (!on(i)) continue;
          let z = 0; for (let a = 0; a < 3; a++) z += (X[3 * i + a] * s[a] + o[a] - c[a]) * r[6 + a];
          z = -z / k; if (z < lo) lo = z; if (z > hi) hi = z;
        }
        return lo <= hi ? {front: lo, back: hi} : null;
      },
      liveCut(k, depth) { if (!rs || rs.frame.kind !== 'map' || rs.frame.object !== k || mv || !sp.objects[k].cut) return false; viewer.setCut(sp.objects[k].cut.mode, depth); return true; }, get overlays() { return [...ovl].map(([k, e]) => ({object: k, segments: e.n || 0, level: e.level, ready: !!e.data})); },
      get legend() { return scene.legendItems.slice(); },
      // the annotations as resolved at the last restyle (studioannot resolve: byId, values, warnings), null: none
      get annotations() { return scene.annRes; },
      // the analyses (web/studioanalysis.js runner: get, wait, all) and the roving detail (a transient overlay)
      get analysis() { return analysisRunner(); }, analysisWait: id => (analysisRunner() ? scene.anl.wait(id) : Promise.resolve(null)),
      detail: (o, at) => detailSet(o, at), get detailState() { return detailInfo(); }, displayFilters: () => displayFilters(sp), get field() { return rs && rs.frame && scene.fieldSig ? fields.get(rs.frame.key) || null : null; },
      drawKey,
      residueIndex: (obj, key) => resIdx ? resIdx.get(obj + '|' + key) : undefined,
      // the interface's labels as drawn in the view (CSS px: key, box, anchor), the one under a point, and a label moved
      // while it is dragged (dx, dy: its box's centre from its anchor, view px; null: as in the spec)
      get ifLabelBoxes() { return scene.ifBoxes.slice(); }, ifLabelAt: (x, y) => { const FL = window.CelerisStudioIfLabels; return FL ? FL.hit(scene.ifBoxes, x, y) : null; },
      ifLabelMove(m) { scene.ifMove = m || null; drawOver(); }, get ifLabels() { return scene.ifLab; },
      get placement() { return place; },
      // (an empty scene: a draw still waiting for its answer is dropped - it would make a viewer again and hand back the
      // scene before - and the next scene loads its map and overlays afresh)
      dispose() {
        scene.gen++;
        if (place) place.dispose(); if (mv) mv.dispose(); if (viewer) viewer.dispose(); mv = viewer = place = null;
        rs = null; frameUrl = ''; framesOf = ''; traceKey = ''; serverKey = ''; ovl.clear();
      }};
  }
  window.CelerisStudioScene = {create, numRange, zoneStep, histOf, rmsOf, within, levelValue, planesOf, SEQ, seqColours, pngText, filterText, CHAIN, BOND, SCHEMES, scheme, presets, modeOf, presetKey, PRESET_ALIASES, effective, pngDpi, STUDIO_MODES, RAMPS, rampColour, drawLegend};
  delete window.CelerisStudioSceneParts;
})();
