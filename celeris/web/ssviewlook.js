// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio scene, part 5 of studioscene.js: a scene's look (sceneLook(scene), called by create()) - finishes and
// style(), the other visible maps as meshes, live levels, lights and fog and the lights' handles.
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts;       // this script's parts so far (studioscene.js: the list)
  const {V, G, ATTR, STUDIO_MODES, presetKey, hex, planesOf, modeOf, effective, naView, histOf, levelValue} = SSP;
  function sceneLook(scene) {
    const {opt, zoneRevOf, status, fades, cartoon, rovingSet, detailColours, select, centroid, residueColours,
      surfaceLook, reps, nucleotideStyles, analysisRunner, annotations, cellShapes, glycanSymbols, overlays, bfacOf,
      mapKey, mapOpts, sigmaRms, sigmaMean, statePlace, morphPlace, morphDisplay, morphColours, morphFrame} = scene;
    // ---------------------------------------------------------------- the look
    // an object's own finish when path traced: [roughness, reflectivity] (the scene's for the one not given), else null
    function finishOf(o, g) {
      if (!o || (o.roughness == null && o.reflectivity == null)) return null;
      return [Math.max(0.04, Math.min(1, o.roughness != null ? o.roughness : g.rtRoughness)), Math.max(0, Math.min(1, o.reflectivity != null ? o.reflectivity : g.rtReflectivity))];
    }
    // the tracer's finishes: the frame map's, each object's (their inherited part is the scene's now: style and regraph
    // both call this, so a scene-level change reaches them) and, for a molecular surface of several models, each
    // surface's own (surfaceMaterials: per model under each point). A map alone: its finish is the view's (g)
    function finishes(f, fo, g, model = true) {
      const own = finishOf(f.kind === 'map' ? fo : null, g);
      if (!scene.mv) { if (own) { g.rtRoughness = own[0]; g.rtReflectivity = own[1]; } return; }
      if (!scene.mv.materials || !model) return;
      const R = scene.mv.trace.residues, n = R.key.length, codes = new Float32Array(n), surf = new Float32Array(n);
      const code = x => 1 + Math.round(255 * x[0]) + 256 * Math.round(255 * x[1]);
      const fins = scene.sp.objects.map(o => finishOf(o, g)), isSurf = o => !!o && o.type === 'model' && o.visible && o.style === 'surface';
      const surfOwn = f.kind === 'surface' && scene.sp.objects.some((o, k) => isSurf(o) && fins[k]);
      for (let r = 0; r < n; r++) {
        const k = R.obj[r], x = fins[k];
        if (x) codes[r] = code(x);
        if (surfOwn && isSurf(scene.sp.objects[k]) && (!scene.surfaceOf || scene.surfaceOf[r])) surf[r] = code(x || [g.rtRoughness, g.rtReflectivity]);   // (the surface's residues: none hidden by a selection)
      }
      scene.mv.materials(codes); scene.mv.mapMaterial(own);
      if (scene.mv.surfaceMaterials) scene.mv.surfaceMaterials(surfOwn ? surf : null);
    }
    let styledAt = 0;
    function stylePlacement(r) {
      const warn = new Set(r.warnings || []), f = r.frame, E = effective(scene.sp, null);
      scene.viewer.setStyle(E.style);
      scene.viewer.setColors({bg: E.bg});
      scene.viewer.setLighting(E.lighting);
      scene.viewer.setGraphics(Object.assign({}, E.graphics));
      scene.place.style(scene.sp.objects[f.object], E, warn);
      lightsFog(warn);
      scene.legendItems = scene.place.legend();
      scene.drawKey();
      return [...warn];
    }
    function style(r, fresh) {
      styledAt = performance.now();
      if (r.frame.kind === 'placement') return stylePlacement(r);
      const warn = new Set(r.warnings || []), f = r.frame;
      const fo = f.kind === 'map' ? scene.sp.objects[f.object] : null;
      const E = effective(scene.sp, fo);
      let st = E.style;
      if (st === 'localres' && !(scene.viewer.head && scene.viewer.head.color)) st = 'default';
      scene.viewer.setStyle(st);
      const mc = (modeOf(scene.sp.render_mode) || {}).colors || {}, pal = scene.sp.palette ? V.PALETTES.find(p => p.name === scene.sp.palette) : null;
      const base = f.kind === 'map' ? E.base : ((scene.sp.colors && scene.sp.colors.base) || (pal ? pal.base : '') || mc.base || '');
      scene.viewer.setColors({base, bg: E.bg});
      scene.viewer.setLighting(E.lighting);
      scene.viewer.setOutlines(E.outlines);
      const g = Object.assign({}, E.graphics);
      finishes(f, fo, g, false);                    // (the map alone; the models' after their styles: reps())
      scene.viewer.setGraphics(g);
      // the drawn map's colouring by a second volume (its local resolution or another map's values), mask and cut
      const mo = f.kind === 'map' ? mapOpts(f, fo) : null;
      const MP = window.CelerisStudioMaps, mapsOwn = !!(MP && mo && fo && (fo.segment || MP.owns(fo.color_by)));   // (studiomaps.js: its colourings, regions)
      if (mapsOwn) { /* (apply below, once the level is set) */ }
      else if (scene.viewer.head && scene.viewer.head.color && !scene.viewer.head.color.field) {
        scene.viewer.setColor(!!mo && (mo.by === 'localres' || mo.by === 'map'));
        const cr = (fo && fo.color_range) || (mo && mo.by === 'localres' && scene.sp.localres_range) || null, hc = scene.viewer.head.color;
        if (cr) scene.viewer.setColorRange(cr[0], cr[1]); else scene.viewer.setColorRange(hc.min, hc.max);
        scene.viewer.setColormap((fo && fo.colormap) || scene.sp.colormap || 'rdylbu');
      } else if (mo && mo.color === '' && (mo.by === 'localres' || mo.by === 'map')) {
        warn.add(mo.by === 'localres' ? 'colour by local resolution: this map has no local-resolution map beside it' : 'colour by map: no second map chosen');
      } else if (mo && mo.color && !(scene.viewer.head && scene.viewer.head.color)) warn.add('colour by map: the two maps\' boxes differ (the colouring map must have the same box and pixel size)');
      scene.viewer.setMask(!!(mo && mo.mask && scene.viewer.head && scene.viewer.head.mask));
      if (mo && mo.mask === '' && fo && fo.mask) warn.add('mask: this map\'s job has no solvent mask beside it');
      const cut = fo && fo.cut ? fo.cut : scene.sp.cut && f.kind === 'map' ? scene.sp.cut : null;
      // the level
      const hd = scene.viewer.head;
      let level;
      if (f.kind === 'surface') level = f.contour || 1;
      else {
        const L = fo.level, dflt = f.contour != null ? f.contour : hd.level;
        level = L === 'default' || L == null ? dflt : levelValue(L, sigmaRms(), sigmaMean());
        if (level == null) level = dflt;
      }
      scene.viewer.setLevel(level);
      // the drawn map's colourings of studiomaps.js (radial, cylindrical, height, electrostatic, regions) - or none left
      if (MP && f.kind === 'map' && scene.viewer.setColorField)
        MP.apply({viewer: scene.viewer, mv: scene.mv, sp: scene.sp, rs: r, f, fo, select: (q, o) => select(q, o), warn, url: opt.url, level, status, redrawKey: () => { mapKey(fo); scene.drawKey(); },
          onSegment: () => { if (opt.onSegment) opt.onSegment(); }});
      // the model
      let surface = 'solid', transparency = null;
      if (f.kind === 'map') { surface = fo.surface || 'solid'; transparency = fo.transparency; }
      else {
        const so = scene.sp.objects.filter(o => o.type === 'model' && o.visible && o.style === 'surface' && o.transparency != null);
        const sr = (scene.sp.reps || []).filter(e => (e.style === 'surface' || e.surface === true) && e.transparency != null);
        if (so.length) { surface = 'transparent'; transparency = so[0].transparency; }
        else if (sr.length) { surface = 'transparent'; transparency = sr[sr.length - 1].transparency; }
      }
      if (f.kind === 'map' && fades.has(f.object)) {     // (fade #N of the drawn map: see-through toward nothing)
        const a = fades.get(f.object), t0 = surface === 'transparent' && transparency != null ? transparency : 0;
        surface = a >= 0.999 && fo.surface !== 'transparent' ? surface : 'transparent'; transparency = Math.min(0.97, 1 - a * (1 - t0));
      }
      morphFrame(r);
      if (scene.mv) {
        const T = scene.mv.trace;
        // the cut with a model: the model view's slab (cut open: everything behind the plane) or section
        const bA = (scene.viewer.head.crop || Math.max(...scene.viewer.head.shape)) * (scene.viewer.head.apix_file || 1), dA = cut ? cut.depth * 0.5 * Math.sqrt(3) * bA : 0;
        const clip = sceneClip();
        const cl = clip ? clip : cut && cut.mode === 'cut' ? {clip: 'slab', clip_depth_a: dA - bA, clip_thick_a: 2 * bA}
          : cut && cut.mode === 'section' ? {clip: 'section', clip_depth_a: dA, clip_thick_a: 4} : {clip: 'off'};
        scene.mv.set(Object.assign({mode: 'ribbon', ligands: true, waters: false, surface, material: E.material, look: E.look, fog: E.fog, atoms: E.atoms,
          selectionMark: 'outline',      // (the selection outlined, its colours kept - ChimeraX's; none in exports)
          naBases: naView(E.nucleotides, 'box', E), stickScale: E.stickScale}, cl,
          transparency != null ? {transparency} : {}));
        if (scene.mv.nucleotides) scene.mv.nucleotides(nucleotideStyles(T, E) || {}, {rebuild: false});
        statePlace(T);                               // (each multi-model object at its state: web/studiostates.js)
        scene.morphNow = morphPlace(T, warn);              // (spec.morph's position on the atoms, before the cartoon, labels and analyses)
        if (analysisRunner()) scene.anl.update();
        scene.lastRep = reps(T);
        if (scene.morphNow || fades.size) scene.lastRep = morphDisplay(scene.lastRep, T);
        surfaceLook(f, transparency);
        glycanSymbols(T);
        cartoon(T, scene.sp);
        finishes(f, fo, g);
        scene.mv.display({atoms: scene.lastRep.atoms, cartoon: scene.lastRep.cart, keep: scene.lastRep.keep});
        if (scene.mv.radiusScale) {                            // (size byattribute; the waters' and ions' sizes: coloring waters / ions)
          let f = ATTR() ? ATTR().radiusScale(scene.sp, scene.rs, T.residues.key.length, T.residues.obj) : null;
          if (scene.wiScale) f = f ? Float32Array.from(f, (v, r) => v * scene.wiScale[r]) : scene.wiScale;
          scene.mv.radiusScale(f);
        }
        rovingSet(scene.sp.roving || null, f);
        scene.lastCols = residueColours(T, warn);
        if (scene.morphNow || fades.size) scene.lastCols = morphColours(scene.lastCols, T);
        if (scene.mv.atomColors) scene.mv.atomColors(scene.lastAtomCols, false);    // (each atom's own colour; customColors rebuilds)
        scene.mv.customColors(detailColours(scene.lastCols));
        scene.mv.hideMap(!!f.hidden || (f.kind === 'surface' && !!scene.surfaceOf && !scene.surfaceOf.some(x => x)));   // (a surface cut to no residue)
        // (a hidden surface frame - models alone - is not coloured: nothing of it is drawn; 1.3 s of a ribosome's open
        // and of each of its changes)
        scene.mv.mapByModel(f.kind === 'surface' && f.hidden ? {on: false, keep: null} : f.kind === 'surface' ? {on: true, radius: 5, keep: null} : mo && mo.by === 'model' && !(fo && fo.segment) ? {on: true, radius: fo.model_radius || 5,
          keep: fo.model_select ? select(fo.model_select) : null}      // (a colour zone: those atoms alone - volume #N color zone #1)
          : scene.sp.map_by_model ? {on: true, radius: scene.sp.map_by_model.radius, keep: null} : {on: false, keep: null});
        if (fo && fo.model_select && mo && mo.by === 'model' && !select(fo.model_select).some(v => v)) warn.add(`colour zone ${fo.model_select}: nothing selected`);
        if (mo && mo.by === 'model' && !T.n_atoms) warn.add('colour by model: the scene has no model');
        // a map's zone about a selection
        const z = fo && fo.zone;
        if (z) {
          const list = select(z.select, z.object);
          if (!list.some(v => v)) warn.add(`zone ${z.select}: nothing selected`);
          scene.mv.zone({on: true, scope: 'list', list, radius_a: z.radius, own: false, rev: zoneRevOf(list, 'zone', T)});
        } else if (f.kind === 'surface' && scene.surfaceOf) scene.mv.zone({on: true, scope: 'list', list: scene.surfaceOf, radius_a: 3.0, own: true, rev: zoneRevOf(scene.surfaceOf, 'surface', T)});   // (own: the layer's residues' surface, not a neighbour's beside it)
        else scene.mv.zone({on: false});
        overlays(warn);
        annotations(T, warn);
        cellShapes(T);
      } else {
        scene.viewer.setSurface(surface, transparency != null ? transparency : undefined);
        if (f.hidden) scene.viewer.setLevel(hd.max + Math.abs(hd.max - hd.min));
        if (cut) scene.viewer.setCut(cut.mode, cut.depth || 0); else scene.viewer.setCut('surface', 0);
        
      }
      mapOverlays(r, warn);
      lightsFog(warn);
      if (!scene.mv) { scene.legendItems = []; scene.annRes = null; }
      if (MP && f.kind === 'map') mapKey(fo);
      scene.drawKey();
      return [...warn];
    }

    // ---------------------------------------------------------------- the other visible maps (overlays)
    // Each visible map after the drawn one is a mesh of its own (modelview.js setMeshLayer 'ov:<object>'), on the drawn
    // map's shown grid (/api/project/studio/overlay samples it there in A), with its own level and colour. A level change
    // only extracts the mesh again (mapmesh.js, a few ms; in the page's mesh style); a new grid or filter fetches it again.
    const ovl = new Map();                         // object -> {key, head, data, drawn: level|colour|grid, pending}
    function overlayLevel(o, h) {
      const L = o.level;
      if (L === 'default' || L == null) return h.contour != null ? h.contour : h.level;
      const v = levelValue(L, h.sd, h.mean);
      return v == null ? (h.contour != null ? h.contour : h.level) : v;
    }
    const OVERLAY_MAX = 256 ** 3;                   // (studio.py OVERLAY_MAX: an overlay's samples at most)
    // A map being faded (fade #N, a movie's crossfade) that is not drawn as a mesh is traced as a surface that grows
    // see-through with the fade, as the drawn map's fade does (modelview.js setMapSurfaces); its lines are drawn only
    // in the regular picture, their colour toward the background. Before, it stayed a mesh of lines at full strength
    // over the traced picture while the drawn map faded.
    function overlayMesh(k, e, live = null) {     // (live: a level being dragged, not in the spec yet)
      const o = scene.sp.objects[k], h = e.head, hd = scene.viewer.head, sh = h.shape;
      const lv = overlayLevel(live ? {level: live} : o, Object.assign({contour: e.contour}, h));
      const col = hex(o.color || ['#f0a030', '#e04080', '#40c060', '#a070f0'][k % 4]).map(x => x / 255);
      // (the mesh style: the page's setting - mapmesh.js style(), the model pages' control -, Automatic by the overlay
      // map's grid cells - mapmesh.js autoStyle)
      const MM = window.CelerisMapMesh, set = MM.style ? MM.style() : 'triangles';
      const sty = MM.autoStyle ? MM.autoStyle(set, sh[0] * sh[1] * sh[2]) : 'triangles';
      const sig = [lv, o.color, e.key, o.surface, sty, set].join('|'), geo = [lv, e.key, o.surface, sty].join('|');
      const fresh = e.drawn !== sig;
      const L8 = (lv - h.min) / Math.max(h.max - h.min, 1e-12) * 255;
      let made = false;
      if (fresh && (e.geo !== geo || !e.seg)) {    // (a colour alone: the same lines)
        const r = MM.extract(e.data, sh, [0, 0, 0], L8, {maxSegments: 3e6, style: sty});
        const cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || [hd.crop, hd.crop, hd.crop], seg = r.seg;
        const f = [2, 1, 0].map(a => cz[a] / sh[a]), off = [2, 1, 0].map((a, i) => cs[a] + 0.5 * f[i] - 0.5);
        for (let i = 0; i < 6 * r.n; i++) { const a = i % 3; seg[i] = off[a] + seg[i] * f[a]; }
        e.geo = geo; e.seg = seg; e.n = r.n; e.level = lv; made = true;
      }
      e.drawn = sig;
      const a = fades.has(k) ? fades.get(k) : 1, surf = a < 1 && o.surface !== 'mesh';
      const bg = hex(scene.viewer.colors.bg || '#000000').map(x => x / 255), shown = a < 1 ? col.map((c, i) => a * c + (1 - a) * bg[i]) : col;
      const look = shown.join(',') + '|' + surf;
      if (made || fresh || e.look !== look) { scene.mv.setMeshLayer('ov:' + k, e.seg, e.n, shown, {traced: !surf, setting: set}); e.look = look; }
      e.surf = surf ? {data: e.data, level: L8, alpha: a, colour: col} : null;
    }
    function overlaySurfaces() {
      if (!scene.mv || !scene.mv.setMapSurfaces) return;
      const L = [...ovl.values()].filter(e => e.surf && e.data).map(e => e.surf);
      const was = scene.mv.mapSurfaces;
      if (!L.length && !was.n) return;
      scene.mv.setMapSurfaces(L);
    }
    function mapOverlays(r, warn) {
      const want = (r.frame.overlays || []).filter(x => scene.sp.objects[x.object] && scene.sp.objects[x.object].visible !== false);
      const ids = new Set(want.map(x => x.object));
      for (const [k] of ovl) if (!ids.has(k)) { if (scene.mv && scene.mv.setMeshLayer) scene.mv.setMeshLayer('ov:' + k, null, 0); ovl.delete(k); }   // (null: its GPU buffer freed)
      if (!want.length) { overlaySurfaces(); if (scene.mv && scene.mv.setMapRadius && scene.mv.mapRadius >= 1e5) scene.mv.setMapRadius(0); return; }
      if (!scene.mv || !scene.mv.setMeshLayer || !window.CelerisMapMesh) { warn.add(`${want.length} more map${want.length > 1 ? 's' : ''} shown: this browser cannot draw them as meshes over the first`); return; }
      if (scene.mv.mapRadius < 1e5 && !scene.rovRadiusSet) scene.mv.setMapRadius(1e6);   // (the layers are drawn within the map radius: everywhere, roving's map aside)
      const hd = scene.viewer.head, fpath = r.frame.path;
      // (the overlay's grid: the drawn map's, coarser where that has more samples than the server gives - studio.py
      // OVERLAY_MAX 256^3: Detail full (384) on a large box; overlayMesh scales any grid onto the drawn box)
      const nsh = hd.shape.reduce((a, b) => a * b, 1), shr = nsh > OVERLAY_MAX ? Math.cbrt(OVERLAY_MAX / nsh) : 1;
      const osh = hd.shape.map(n => Math.max(2, Math.floor(n * shr)));
      for (const x of want) {
        const o = scene.sp.objects[x.object];
        const key = [x.path, fpath, (hd.crop_start || []).join(','), (hd.crop_size || []).join(','), osh.join(','), bfacOf(o), o.lowpass || 0].join('|');
        let e = ovl.get(x.object);
        if (e && e.key === key && e.data) { overlayMesh(x.object, e); continue; }
        if (e && e.pending === key) continue;
        e = {key: '', pending: key, contour: x.contour}; ovl.set(x.object, e);
        const url = opt.url(`/api/project/studio/overlay?path=${encodeURIComponent(x.path)}&frame=${encodeURIComponent(fpath)}`
          + `&cs=${(hd.crop_start || [0, 0, 0]).join(',')}&cz=${(hd.crop_size || [hd.crop, hd.crop, hd.crop]).join(',')}&shape=${osh.join(',')}`
          + (bfacOf(o) ? '&bfac=' + bfacOf(o) : '') + (o.lowpass ? '&lowpass=' + o.lowpass : ''));
        fetch(url, {credentials: 'same-origin'}).then(async res => {
          if (!res.ok) throw new Error((await res.text()).slice(0, 200) || res.statusText);
          const buf = await res.arrayBuffer(), n = new DataView(buf).getUint32(0, true);
          const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
          if (ovl.get(x.object) !== e || !scene.mv) return;
          Object.assign(e, {key, pending: '', head, data: new Uint8Array(buf, 4 + n)});
          if (!head.inside) status(`${x.name}: no part of it lies in the drawn map's box`);
          overlayMesh(x.object, e); overlaySurfaces(); scene.viewer.redraw();
        }).catch(err => { if (ovl.get(x.object) === e) { e.pending = ''; status(`${x.name}: ${err.message}`); } });
      }
      overlaySurfaces();
    }
    // a map's level while its slider is dragged: the drawn map's (viewer) or an overlay's mesh; nothing else redrawn
    function liveLevel(k, level) {                  // (the spec is the page's to change: one step when the drag ends)
      if (!scene.sp || !scene.sp.objects[k]) return false;
      if (scene.rs && scene.rs.frame.kind === 'map' && scene.rs.frame.object === k) {
        const hd = scene.viewer.head;
        scene.viewer.state.levelLive = performance.now();   // (the mesh's lines wait until the drag rests: volume.js meshSettle)
        scene.viewer.setLevel(typeof level === 'number' ? level : level === 'default' || level == null ? (scene.rs.frame.contour != null ? scene.rs.frame.contour : hd.level)
          : (levelValue(level, sigmaRms(), sigmaMean()) ?? hd.level));
        return true;
      }
      const e = ovl.get(k);
      // (a drag: one extraction per frame at most, the last level asked)
      if (e && e.data) { e.liveWant = level; if (!e.liveRaf) e.liveRaf = requestAnimationFrame(() => { e.liveRaf = 0; if (ovl.get(k) === e && scene.mv) overlayMesh(k, e, e.liveWant); }); return true; }
      return false;
    }
    // the drawn map's histogram (256 bins of its 8-bit values over [min, max]), its rmsd and levels, for the panel
    function mapStats(k) {
      if (scene.rs && scene.rs.frame.kind === 'map' && scene.rs.frame.object === k && scene.viewer && scene.viewer.head) {
        const hd = scene.viewer.head, d = scene.viewer.state.data0 || scene.viewer.state.data, h = histOf(d);
        return {min: hd.min, max: hd.max, rms: sigmaRms(), mean: sigmaMean(), hist: h, level: scene.viewer.state.iso * (hd.max - hd.min) + hd.min,
                levels: hd.levels || {}, contour: scene.rs.frame.contour, noise: hd.noise || null, filter: hd.filter || null, drawn: true};
      }
      const e = ovl.get(k);
      if (e && e.data) {
        const h = histOf(e.data);
        return {min: e.head.min, max: e.head.max, rms: e.head.sd, mean: Number.isFinite(+e.head.mean) ? +e.head.mean : 0, hist: h, level: e.level, levels: e.head.levels || {}, contour: e.contour, filter: e.head.filter || null, drawn: false, mesh: true};
      }
      return null;
    }
    // the scene's clip (spec clip: the front / back planes - a slab is its two -, or a section) as the model view takes it
    // - null: none
    function clipOpts(c) {
      const P = planesOf(c);
      if (P) return {clip: 'planes', clip_front_a: P.front, clip_back_a: P.back};
      if (c && c.mode === 'section') return {clip: 'section', clip_depth_a: c.depth_a || 0, clip_thick_a: c.thick_a || 20};
      return null;
    }
    function sceneClip(c = scene.sp && scene.sp.clip) {
      return clipOpts(c);
    }

    // ---------------------------------------------------------------- lights and fog (viewspec lights / depth_fog / focus_fog)
    // The spec's A (the models' coordinates) -> the viewer's box units: A -> the frame's file voxels (its origin, pixel size)
    // -> modelgeom voxToBox. Intensity 1 = the default key light (the studio rig's key, 0.85) where the light points.
    const KEY_UNIT = 0.85;
    function boxOfA(a) {
      const hd = scene.viewer.head, ap = hd.apix_file || 1, org = hd.origin || [0, 0, 0], {s: k, o} = G.voxToBox(hd);
      return [0, 1, 2].map(i => ((a[i] - org[i]) / ap) * k[i] + o[i]);
    }
    function aOfBox(b) {
      const hd = scene.viewer.head, ap = hd.apix_file || 1, org = hd.origin || [0, 0, 0], {s: k, o} = G.voxToBox(hd);
      return [0, 1, 2].map(i => org[i] + ap * (b[i] - o[i]) / k[i]);
    }
    const perA = () => { const hd = scene.viewer.head, {s: k} = G.voxToBox(hd); return k[0] / (hd.apix_file || 1); };   // box units per A
    // a colour temperature (K) as linear RGB of luminance 1 (Planck's locus, Helland's fit)
    function kelvin(K) {
      const t = K / 100, c = x => Math.max(0, Math.min(255, x)) / 255;
      const r = t <= 66 ? 1 : c(329.698727446 * Math.pow(t - 60, -0.1332047592));
      const g = t <= 66 ? c(99.4708025861 * Math.log(t) - 161.1195681661) : c(288.1221695283 * Math.pow(t - 60, -0.0755148492));
      const b = t >= 66 ? 1 : t <= 19 ? 0 : c(138.5177312231 * Math.log(t - 10) - 305.0447927307);
      const lin = [r, g, b].map(x => Math.pow(x, 2.2)), l = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
      return lin.map(x => x / Math.max(l, 1e-6));
    }
    const lightRgb = L => L.temperature ? kelvin(L.temperature) : hex(L.color || '#ffffff').map(x => Math.pow(x / 255, 2.2));
    const lightName = (L, i) => L.name || `${L.kind} ${i + 1}`;
    const LIGHT_REF_A = 4;                         // (Å) the nearest distance a light's intensity is defined at
    function lightsOf(list) {
      if (!scene.viewer || !scene.viewer.head) return [];
      const out = [], k = perA();
      for (const L of list || []) {
        if (L.on === false) continue;
        const rgb = lightRgb(L).map(x => x * (L.intensity ?? 1) * KEY_UNIT);
        if (L.kind === 'sun') {
          const a = (L.azimuth ?? -60) * Math.PI / 180, e = (L.elevation ?? 30) * Math.PI / 180;
          out.push({P: [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e), 0], C: [...rgb, (L.angle ?? 3) * Math.PI / 180], D: [0, 0, 1, 0], E: [0, 0, 0, 0]});
          continue;
        }
        // d: the distance at which the intensity holds (its target's: f = d^2 / r^2 in the tracer), at least LIGHT_REF_A - a
        // light put at its target (distance 0) would give d = 0 and no light at all; its axis then the view's
        const P = boxOfA(L.position), T = boxOfA(L.target), v = [0, 1, 2].map(i => T[i] - P[i]), d0 = Math.hypot(...v);
        const ax = d0 > 1e-6 ? v.map(x => x / d0) : [0, 0, -1], d = Math.max(d0, LIGHT_REF_A * k);
        const kind = {point: 1, spot: 2, area: 3}[L.kind];
        const half = (L.cone ?? 30) / 2 * Math.PI / 180;
        const D = L.kind === 'area' ? [...ax, (L.size ? L.size[0] : 20) / 2 * k] : [...ax, Math.cos(half)];
        const E = L.kind === 'area' ? [(L.size ? L.size[1] : 20) / 2 * k, L.shape === 'disk' ? 1 : 0, d, 0]
          : [Math.cos(half * (1 - (L.blend ?? 0.3))), 0, d, 0];
        out.push({P: [...P, kind], C: [...rgb, (L.radius ?? 2) * k], D, E});
      }
      return out;
    }
    // the fog's settings in box units (null: none); a focus on a selection: the centre of its atoms
    function fogOf() {
      if (!scene.viewer || !scene.viewer.head || !scene.sp) return null;
      const k = perA(), out = {};
      const rad = () => {                            // the drawn scene's radius about the centre of rotation (box units)
        if (scene.mv && scene.mv.trace && scene.mv.trace.n_atoms) {
          const T = scene.mv.trace, {s: vs, o} = G.voxToBox(scene.viewer.head), c = scene.viewer.state.ctr; let r = 0;
          for (let i = 0; i < T.n_atoms; i += Math.max(1, Math.floor(T.n_atoms / 4000)))
            r = Math.max(r, Math.hypot(...[0, 1, 2].map(a => T.xyz[3 * i + a] * vs[a] + o[a] - c[a])));
          return r || 0.5;
        }
        return 0.5 * Math.max(0.2, scene.viewer.head.extent || 1);
      };
      // (the scene's depth fog, else its preset's: an illustration's haze into the background)
      const pm = STUDIO_MODES[presetKey(scene.sp.render_mode)], df = scene.sp.depth_fog || (pm && pm.depth_fog) || null;
      if (df) {
        const u = df.unit === 'a' ? k : rad();
        out.depth = {start: df.start * u, end: df.end * u, density: df.density, falloff: {linear: 0, smooth: 1, exp: 2}[df.falloff] ?? 1,
                     color: df.color ? hex(df.color).map(x => x / 255) : null, flat: !!df.flat};   // (flat: a scene from before version 5)
      }
      const ff = scene.sp.focus_fog;
      if (ff) {
        let c = null;
        if (ff.select && scene.mv && scene.mv.trace) {
          const list = select(ff.select, ff.object ?? null), T = scene.mv.trace, at = [];
          for (let i = 0; i < T.n_atoms; i++) if (list[T.res[i]]) at.push(i);
          const v = centroid(at);
          if (v) { const {s: vs, o} = G.voxToBox(scene.viewer.head); c = [0, 1, 2].map(a => v[a] * vs[a] + o[a]); }
        } else if (ff.center) c = boxOfA(ff.center);
        if (c) out.focus = {centre: c, radius: ff.radius * k, softness: Math.max(0.5, ff.softness) * k, strength: ff.strength,
                            fade: {background: 0, desaturate: 1, transparent: 2}[ff.fade] ?? 0, color: ff.color ? hex(ff.color).map(x => x / 255) : null};
      }
      return out.depth || out.focus ? out : null;
    }
    function lightsFog(warn) {
      if (!scene.viewer || !scene.viewer.setLights) return;
      scene.viewer.setLights(lightsOf(scene.sp.lights));
      scene.viewer.setFog(fogOf());
      if (warn && scene.sp.focus_fog && scene.sp.focus_fog.select && !(fogOf() || {}).focus) warn.add(`focus fog ${scene.sp.focus_fog.select}: nothing selected`);
      scene.drawOver();
    }
    // the lights' handles over the view (never in a picture): a disc for a point / spot / area at its place with a line to
    // what it lights, an arrow from the edge for a sun; the selected one ringed
    let handles = {on: false, sel: -1};
    // each light's handle position on the screen (CSS px), by light index: kept here, never on the spec (the spec goes to
    // the server, whose check refuses keys it does not know)
    let lightScreen = [];
    function drawLightHandles(g, W, H) {
      lightScreen = [];
      if (!handles.on || !scene.sp || !scene.sp.lights || !scene.sp.lights.length || !scene.viewer || !scene.viewer.head) return;
      const VG = window.CelerisV3Geom, cam = scene.viewer.camera(), rect = {x: 0, y: 0, w: W, h: H};
      scene.sp.lights.forEach((L, i) => {
        const rgb = L.temperature ? kelvin(L.temperature).map(x => Math.round(255 * Math.min(1, Math.pow(x / Math.max(...kelvin(L.temperature)), 1 / 2.2)))) : hex(L.color || '#ffffff');
        const col = `rgb(${rgb.join(',')})`, on = L.on !== false, sel = i === handles.sel;
        g.save(); g.globalAlpha = on ? 1 : 0.45; g.lineWidth = sel ? 2.5 : 1.5;
        if (L.kind === 'sun') {
          const a = (L.azimuth ?? -60) * Math.PI / 180, e = (L.elevation ?? 30) * Math.PI / 180;
          const dx = Math.sin(a) * Math.cos(e), dy = Math.sin(e), len = Math.hypot(dx, dy) || 1, x = W / 2 + dx / len * (Math.min(W, H) * 0.42), y = H / 2 - dy / len * (Math.min(W, H) * 0.42);
          g.strokeStyle = '#00000088'; g.fillStyle = col; g.beginPath(); g.arc(x, y, sel ? 11 : 9, 0, 6.2832); g.fill(); g.stroke();
          for (let r = 0; r < 8; r++) { const t = r * Math.PI / 4; g.beginPath(); g.moveTo(x + 13 * Math.cos(t), y + 13 * Math.sin(t)); g.lineTo(x + 18 * Math.cos(t), y + 18 * Math.sin(t)); g.strokeStyle = col; g.stroke(); }
          lightScreen[i] = {x, y};
        } else {
          const P = VG.project(cam, boxOfA(L.position), rect), T = VG.project(cam, boxOfA(L.target), rect);
          if (!P.front) { lightScreen[i] = null; g.restore(); return; }
          if (T.front) { g.setLineDash([4, 4]); g.strokeStyle = col; g.beginPath(); g.moveTo(P.x, P.y); g.lineTo(T.x, T.y); g.stroke(); g.setLineDash([]); }
          g.fillStyle = col; g.strokeStyle = sel ? '#1e90ff' : '#000000aa'; g.beginPath();
          if (L.kind === 'area') g.rect(P.x - 9, P.y - 9, 18, 18); else g.arc(P.x, P.y, 9, 0, 6.2832);
          g.fill(); g.stroke();
          if (L.kind === 'spot') { g.beginPath(); g.moveTo(P.x - 6, P.y + 12); g.lineTo(P.x, P.y + 4); g.lineTo(P.x + 6, P.y + 12); g.stroke(); }
          lightScreen[i] = {x: P.x, y: P.y};
        }
        if (sel) { g.font = '12px sans-serif'; g.fillStyle = scene.bgDark() ? '#fff' : '#111'; g.fillText(lightName(L, i), lightScreen[i].x + 14, lightScreen[i].y - 10); }
        g.restore();
      });
    }

    Object.assign(scene, {finishes, style, ovl, liveLevel, mapStats, clipOpts, boxOfA, aOfBox, perA, lightsOf, fogOf,
      lightsFog, drawLightHandles});
    Object.defineProperties(scene, {
      styledAt: {get: () => styledAt, set: v_ => { styledAt = v_; }},
      handles: {get: () => handles, set: v_ => { handles = v_; }},
      lightScreen: {get: () => lightScreen, set: v_ => { lightScreen = v_; }},
    });
  }
  Object.assign(SSP, {sceneLook});
})();
