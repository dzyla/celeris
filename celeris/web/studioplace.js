// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A placement in the Studio (a PlaceMolecules job: placemol.py; studio.py resolve_placement): the job's molecules at
// their poses in one of its tomograms, drawn by placescene.js in the Studio's viewer (volume.js: its camera, screen pass,
// path tracer, exports), with the scene spec's settings - each type's visibility, colour (palettes), opacity, outline,
// level, smooth surface (a low-passed map: smooth_a) and which copies (all, membrane-bound, free); each segmentation's
// visibility, colour, opacity and cut faces; the slab (any direction, its centre and thickness; the copies whose centre
// lies in it, the membranes cut at its faces and capped); the tomogram's greys (off by default: a figure's molecules on
// the background). The look (lights, occlusion, shadows, outlines, background, path tracing) is the scene's
// (studioscene.js effective). Data from the placemol routes (/api/project/placemol/scene, instances, mesh, segmesh, volume).
//   p = CelerisStudioPlace.create(viewer, canvas, {url(path) -> URL with the project, onStatus(text), onFrame(stats)})
//   await p.load(frame, object)        frame: resolve's (kind placement); loads the tomogram, copies and surfaces once per
//                                     job / tomogram, the surfaces again when a level or smoothing changes
//   p.style(object, E, warn)           E: studioscene effective(spec); warn: a Set of warnings
//   await p.settle(ms)                 every surface the view (and the tracer) wants loaded: before an export
//   p.pick(x, y) -> {type, label, index, ...} | null; p.legend() -> colour-key items; p.dispose()
//   CelerisStudioPlace.PALETTES, typeColours(types, palette, own), slabCut(slab, head, unit) (node tests)
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./placegeom.js'));
  else root.CelerisStudioPlace = factory(root.CelerisPlaceGeom);
})(typeof self !== 'undefined' ? self : this, function (PG) {
  'use strict';
  // the types' colours in their order (a type's own colour wins). cellular: an illustration's flat, distinct colours
  // (purple, gold, teal, dark green, pink, blue, orange, olive: Goodsell-like cellular landscapes), its membranes cream;
  // the others as the Studio's chain schemes (studioscene.js SCHEMES: colour-blind safe okabe_ito, tol_bright, ibm)
  const PALETTES = {
    cellular: ['#8E6BBF', '#E3A33B', '#3FA9A0', '#4E8A55', '#E88FB2', '#6A97D6', '#D9714A', '#A7B85A', '#C77DCB', '#7FB8D9'],
    illustrative: ['#8FD3C1', '#9DBCE6', '#B3D9A0', '#A3D3E6', '#BDB4E6', '#93C6D6', '#CFDDA3', '#AFBDEB', '#9FD6B4', '#A9C7E3'],
    goodsell: ['#F49A88', '#8EC0E4', '#F6D27A', '#A3D39C', '#CFA6E0', '#F6B26B', '#8FD3C9', '#E3E09A', '#F0A3B6', '#B3C2F2'],
    pastel: ['#8DB6E0', '#F2B880', '#E79BB0', '#A6D49A', '#C3A8E3', '#F2D57E', '#86CFC4', '#E8A17E', '#B5C5D8', '#D9C38E'],
    okabe_ito: ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#999999'],
    tol_bright: ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB'],
    ibm: ['#648FFF', '#DC267F', '#FFB000', '#785EF0', '#FE6100', '#2A9D8F', '#9A9A9A'],
    muted: ['#6699CC', '#CC6677', '#DDCC77', '#44AA99', '#AA4499', '#88CCEE', '#999933', '#882255', '#117733', '#332288'],
    vivid: ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD', '#17BECF', '#E377C2', '#8C564B', '#BCBD22', '#7F7F7F'],
    studio: ['#3CCFE0', '#F2B33D', '#DE6FB6', '#A2C548', '#4D8FF0', '#9D7FF2', '#2FB8A8', '#EC835A', '#3FB37F', '#EE6267'],
  };
  // membranes (segmentations) under a palette: one quiet colour that the molecules stand out from
  const MEMBRANE = {cellular: '#EEE4CC', illustrative: '#EDE6D6', goodsell: '#F3E3C3', pastel: '#E9E2D2', okabe_ito: '#D9D2C3',
                    tol_bright: '#DDD5C5', ibm: '#DDD6C8', muted: '#DDD6C6', vivid: '#D8D2C6', studio: '#C9D1DB'};
  // each type's colour: its own (the scene's), else the palette's in the types' order, else (palette 'job' or none) the
  // job's own colour (the job page's saved colours first)
  function typeColours(types, palette, own = {}, saved = {}) {
    const P = palette && palette !== 'job' ? PALETTES[palette] : null;
    const out = {};
    types.forEach((t, i) => { out[t.key] = (own[t.key] && own[t.key].color) || (P ? P[i % P.length] : saved[t.key] || t.color || '#cccccc'); });
    return out;
  }
  // the slab (the spec's {axis | normal, pos -1 .. 1, thick_a, caps}) in the viewer's box units: {n, lo, hi, caps}; the
  // tomogram's axes are the box's (x, y, z); pos: the centre along n as a share of the box's half extent along n
  function slabCut(slab, head, unit) {
    if (!slab || !head) return null;
    const sh = head.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
    let n = slab.normal ? slab.normal.slice() : {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1]}[slab.axis || 'z'];
    const ln = Math.hypot(...n) || 1; n = n.map(v => v / ln);
    const half = 0.5 * (ext[0] * Math.abs(n[0]) + ext[1] * Math.abs(n[1]) + ext[2] * Math.abs(n[2]));
    const k = PG ? PG.boxPerA(head, unit) : [1, 1, 1], kn = Math.abs(n[0]) * k[0] + Math.abs(n[1]) * k[1] + Math.abs(n[2]) * k[2];
    const c = (slab.pos || 0) * half, hw = 0.5 * (slab.thick_a || 400) * kn;
    return {n, lo: c - hw, hi: c + hw, caps: slab.caps !== false};
  }
  // which copies of a type are kept: all, the membrane-bound (centre within bound_a of a membrane) or the free ones;
  // no membrane distances: all (and why)
  function keepOf(inst, show, boundA) {
    if (!show || show === 'all') return {keep: null, why: ''};
    const d = inst.membrane_a;
    if (!d || !d.length) return {keep: null, why: 'no membrane distances (the job has no segmentation)'};
    const keep = new Uint8Array(inst.n);
    for (let i = 0; i < inst.n; i++) { const b = d[i] != null && isFinite(d[i]) && Math.abs(d[i]) <= boundA; keep[i] = show === 'bound' ? (b ? 1 : 0) : (b ? 0 : 1); }
    return {keep, why: ''};
  }
  const hex = h => { const v = parseInt(String(h || '#cccccc').slice(1), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; };

  function create(viewer, canvas, opt = {}) {
    const G = PG || window.CelerisPlaceGeom;
    const scene = window.CelerisPlaceScene.attach(viewer, canvas, {outlineLayer: true, onFrame: st => onFrame(st)});
    const status = t => opt.onStatus && opt.onStatus(t);
    const getJSON = async u => { const r = await fetch(opt.url(u)); if (!r.ok) throw new Error((await r.text()) || r.statusText); return r.json(); };
    const getBin = async u => { const r = await fetch(opt.url(u)); if (!r.ok) throw new Error((await r.text()) || r.statusText); return r.arrayBuffer(); };
    let F = null, ob = null, unitKey = '', insts = null, unit = null, dead = false, lastLegend = [];
    const S = {loaded: new Map(), pending: new Map(), meshKey: {}, errors: []};
    const sizeVol = viewer.software ? 192 : 320;
    const enc = encodeURIComponent;
    const typeOf = k => F.types.find(t => t.key === k);
    const own = (name, k) => ((ob && ob[name]) || {})[k] || {};
    // a type's surface: its level (the scene's, the job page's saved one, the job's) and smoothing
    const levelOf = t => own('types', t.key).level ?? (F.edits.levels || {})[t.key] ?? t.level;
    const smoothOf = t => own('types', t.key).smooth_a || 0;
    const meshId = t => `${levelOf(t)}|${smoothOf(t)}`;

    // (the job is part of the id and of the late-answer check: type keys t1, t2 ... are the same in every job)
    async function fetchMesh(t, lod) {
      if (lod < 0 || dead) return;
      const job = F.job, mk = meshId(t), id = job + ':' + t.key + ':' + lod + ':' + mk;
      if (S.loaded.get(id) || S.pending.has(id)) return S.pending.get(id);
      const p = (async () => {
        try {
          const sm = smoothOf(t);
          const ab = await getBin(`/api/project/placemol/mesh?job=${enc(job)}&type=${enc(t.key)}&lod=${lod}&level=${levelOf(t)}${sm ? '&smooth=' + sm : ''}`);
          if (dead || F.job !== job || S.meshKey[t.key] !== mk) return;   // (another job, a level / smoothing changed meanwhile)
          scene.setMesh(t.key, lod, ab); S.loaded.set(id, true);
        } catch (e) { S.errors.push(`${t.label}: ${e.message}`); status(`${t.label}: ${e.message}`); }
        finally { S.pending.delete(id); }
      })();
      S.pending.set(id, p);
      return p;
    }
    function meshesFor(t) {                          // the coarsest two levels at once; finer ones as the view wants them
      const mk = meshId(t);
      if (S.meshKey[t.key] !== mk) {
        S.meshKey[t.key] = mk; scene.clearMeshes(t.key);
        for (const id of [...S.loaded.keys()]) if (id.startsWith(F.job + ':' + t.key + ':')) S.loaded.delete(id);
      }
      const n = (t.lods || []).length;
      return fetchMesh(t, n - 1).then(() => fetchMesh(t, Math.max(0, n - 2)));
    }
    // a membrane's surface: its smoothing (Taubin rounds, placeseg.seg_mesh) is part of what is loaded
    const segSmooth = g => Math.round(own('segments', g.key).smooth || 0);
    const segKey = {}, lastKeep = {};
    async function loadSegments(name, only = null) {
      const uk = unitKey, job = F.job;               // (a load of another job or tomogram meanwhile: this one stops)
      for (const g of F.segments) {
        if (unitKey !== uk || dead) return;
        if (only && g.key !== only) continue;
        const e = (g.units || {})[name], sm = segSmooth(g);
        segKey[g.key] = name + '|' + sm;
        scene.clearMeshes(g.key);
        if (!e) { scene.setInstances(g.key, new Float32Array(0), new Uint8Array(0), null); continue; }
        scene.setType(g.key, {lods: e.lods, radius_a: e.radius_a, color: g.color, segment: true, outline: false});
        scene.setInstances(g.key, G.instanceBuffer({n: 1, xyz: [0, 0, 0], q: [1, 0, 0, 0]}, viewer.head, unit), new Uint8Array(4), null);
        for (let lod = e.lods.length - 1; lod >= 0 && !dead; lod--) {
          try { const ab = await getBin(g.project
                  ? `/api/project/studio/membranes?placement=${enc(job)}&job=${g.job}&unit=${enc(name)}&lod=${lod}${sm ? '&smooth=' + sm : ''}`
                  : `/api/project/placemol/segmesh?job=${enc(job)}&key=${enc(g.key)}&unit=${enc(name)}&lod=${lod}${sm ? '&smooth=' + sm : ''}`);
                if (unitKey !== uk) return;
                if (segKey[g.key] === name + '|' + sm) scene.setMesh(g.key, lod, ab); }
          catch (err) { S.errors.push(`${g.label}: ${err.message}`); }
        }
      }
    }
    // the job's tomogram, copies and surfaces (once per job and tomogram)
    async function load(frame, object) {
      F = frame; ob = object;
      const key = F.job + '|' + F.unit;
      if (key === unitKey && insts) return false;
      unitKey = key; S.loaded.clear(); S.pending.clear(); S.meshKey = {}; S.errors = []; insts = null;
      // what another job drew and this one does not have (its types and membranes): emptied and hidden
      const mine = new Set([...F.types, ...F.segments].map(t => t.key));
      for (const k of [...scene.state.types.keys()]) if (!mine.has(k)) {
        scene.clearMeshes(k); scene.setInstances(k, new Float32Array(0), new Uint8Array(0), null); scene.setVisible(k, false);
        delete lastKeep[k]; delete segKey[k];
      }
      unit = F.units.find(u => u.name === F.unit);
      status(`loading ${F.unit}…`);
      const job = F.job, here = () => !dead && unitKey === key;   // (another job or tomogram loaded meanwhile: it wins)
      await viewer.load(opt.url(`/api/project/placemol/volume?job=${enc(job)}&unit=${enc(F.unit)}&size=${sizeVol}`));
      if (!here()) return false;
      scene.setUnit(unit);
      const got = await getJSON(`/api/project/placemol/instances?job=${enc(job)}&unit=${enc(F.unit)}`);
      if (!here()) return false;
      insts = got;
      for (const t of F.types) scene.setType(t.key, {lods: t.lods, radius_a: t.radius_a, color: t.color});
      copies(null);
      status('loading the surfaces…');
      const segs = loadSegments(F.unit);
      await Promise.all(F.types.map(t => meshesFor(t)));
      await segs;
      if (!here()) return false;
      status('');
      return true;
    }
    // each type's copies (the ones kept) and their colours
    function copies(warn) {
      if (!insts) return;
      const pal = ob.palette || 'job', cols = typeColours(F.types, pal, ob.types || {}, F.edits.colors || {}), mode = ob.color_by || 'type';
      let rng = null;
      if (['score', 'depth', 'membrane'].includes(mode)) {
        const all = F.types.flatMap(x => { const d = insts.types[x.key]; if (!d) return [];
          return mode === 'score' ? (d.score || []) : mode === 'depth' ? Array.from({length: d.n}, (_, i) => d.xyz[3 * i + 2]) : (d.membrane_a || []); });
        rng = G.rangeOf(all);
      }
      lastLegend = rng ? [{title: {score: 'Score', depth: 'Depth (z)', membrane: 'Distance to a membrane'}[mode], unit: mode === 'score' ? '' : 'Å',
        stops: mode === 'membrane' ? ['#B40426', '#DDDDDD', '#3B4CC0'] : ['#440154', '#21918C', '#FDE725'], range: rng,
        // (the key's bar: placegeom's own ramp the copies are coloured with - viridis, cool-warm reversed for membranes)
        colourAt: t => G.ramp(mode === 'membrane' ? 'coolwarm' : 'viridis', mode === 'membrane' ? 1 - t : t).map(v => Math.round(255 * v))}] : [];
      for (const t of F.types) {
        const inst = insts.types[t.key] || {n: 0, xyz: [], q: []}, o = own('types', t.key);
        const boundA = ob.bound_a || 1.2 * (t.radius_a || 50);
        const K = keepOf(inst, o.show, boundA);
        if (K.why && warn) warn.add(`${t.label}: ${o.show} copies - ${K.why}; all shown`);
        const sig = [o.show || 'all', boundA, inst.n].join('|');
        const idx = []; if (K.keep) for (let i = 0; i < inst.n; i++) if (K.keep[i]) idx.push(i);
        const n = K.keep ? idx.length : inst.n;
        // colours per copy: the type's (mode type / localres), else placegeom's colouring; membrane-bound copies their own
        const t2 = Object.assign({}, t, {color: cols[t.key]});
        const full = mode === 'type' || mode === 'localres' ? null : G.colours(mode, inst, t2, {range: rng || undefined}).rgba;
        const base = hex(cols[t.key]), bc = o.bound_color ? hex(o.bound_color) : null, d = inst.membrane_a || [];
        const rgba = new Uint8Array(4 * n);
        for (let j = 0; j < n; j++) {
          const i = K.keep ? idx[j] : j;
          let c = full ? [full[4 * i], full[4 * i + 1], full[4 * i + 2]] : base;
          if (bc && d[i] != null && isFinite(d[i]) && Math.abs(d[i]) <= boundA) c = bc;
          rgba[4 * j] = c[0]; rgba[4 * j + 1] = c[1]; rgba[4 * j + 2] = c[2]; rgba[4 * j + 3] = 255;
        }
        if (lastKeep[t.key] !== sig + '|' + unitKey) {
          scene.setInstances(t.key, G.instanceBuffer(inst, viewer.head, unit, {keep: K.keep}), rgba, K.keep ? Int32Array.from(idx) : null);
          lastKeep[t.key] = sig + '|' + unitKey;
        } else scene.setColours(t.key, rgba);
        scene.setType(t.key, {color: cols[t.key]});
      }
      return cols;
    }
    // the scene's settings onto the placement (no server round trip: the surfaces are fetched when a level or smoothing
    // changes)
    function style(object, E, warn) {
      ob = object;
      if (!F || !insts) return;
      const g = E.graphics, light = E.lighting;
      viewer.setOutlines(false);                     // (the outlines: placescene's layer, by copy - over the traced picture too)
      const oc = hex(g.outlineColor || '#000000').map(v => v / 255);
      const tomo = Object.assign({mode: 'off', axis: 'z', pos: 0.5, thick_a: 40, slab_a: 600, invert: false, alpha: 1}, ob.tomo || {});
      scene.set({ao: light !== 'simple' && g.ao > 0, shadows: light === 'full' && g.shadow > 0, light: light === 'simple' ? 0 : 1,
                 graphicsLight: true, outlines: !!E.outlines, outline_px: g.outlineWidth || 1,
                 edge: {px: g.outlineWidth || 1, color: oc, tint: g.outlineTint != null ? g.outlineTint : 0, dark: 0.42},
                 tomo: tomo.mode, axis: tomo.axis, pos: tomo.pos, thick_a: tomo.thick_a, slab_a: tomo.slab_a,
                 contrast: tomo.contrast || [0.2, 0.85], invert: !!tomo.invert, alpha: tomo.alpha, box: !!ob.box, clip: false,
                 detail: ob.detail || 1, cut: slabCut(ob.slab, viewer.head, unit), fog: 0, colorLR: ob.color_by === 'localres'});
      const cols = copies(warn);
      const hidden = new Set(F.edits.hidden || []);
      for (const t of F.types) {
        const o = own('types', t.key);
        scene.setVisible(t.key, o.visible ?? !hidden.has(t.key));
        scene.setOpacity(t.key, o.opacity ?? (F.edits.opacity || {})[t.key] ?? t.opacity ?? 1);
        scene.setType(t.key, {outline: o.outline !== false});
        if (S.meshKey[t.key] !== meshId(t)) meshesFor(t);
      }
      const pal = ob.palette || 'job', mem = pal !== 'job' ? MEMBRANE[pal] : null;
      for (const s of F.segments) {
        if ((s.units || {})[F.unit] && segKey[s.key] !== F.unit + '|' + segSmooth(s)) loadSegments(F.unit, s.key);
        const o = own('segments', s.key), c = hex(o.color || mem || (F.edits.colors || {})[s.key] || s.color || '#cfc6b3');
        scene.setType(s.key, {byLabel: o.by_label ?? (pal === 'job' ? (F.edits.by_label || {})[s.key] !== false : false), outline: o.outline !== false});
        scene.setColours(s.key, new Uint8Array([c[0], c[1], c[2], 255]));
        scene.setVisible(s.key, o.visible ?? !hidden.has(s.key));
        scene.setOpacity(s.key, o.opacity ?? (F.edits.opacity || {})[s.key] ?? s.opacity ?? 1);
      }
      for (const k of Object.keys(ob.types || {})) if (!typeOf(k)) warn && warn.add(`placement: no type ${k} in ${F.job}`);
      if (S.errors.length && warn) S.errors.slice(-3).forEach(e => warn.add(e));
      return cols;
    }
    // the finer levels of detail the view (and the tracer) wants, fetched once the view rests
    let lodTimer = null;
    function onFrame(st) {
      if (opt.onFrame) try { opt.onFrame(st); } catch (e) { /* the page's */ }
      clearTimeout(lodTimer);
      lodTimer = setTimeout(wantedNow, 300);
    }
    function wantedNow() {
      if (!F || dead) return [];
      const w = scene.wanted(), out = [];
      for (const t of F.types) if (w[t.key] >= 0) out.push(fetchMesh(t, w[t.key]));
      return out;
    }
    // every surface wanted for the picture as it is now (an export: its size): fetched and drawn, a few rounds
    async function settle(ms = 60000) {
      const t0 = performance.now();
      for (let k = 0; k < 40 && performance.now() - t0 < ms; k++) {
        viewer.redraw(); await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
        const p = wantedNow().filter(Boolean), q = [...S.pending.values()];
        if (!p.length && !q.length) break;
        await Promise.all([...p, ...q]);
      }
    }
    function pick(x, y) {
      const p = scene.pick(x, y); if (!p) { scene.highlight(null); return null; }
      const g = F.segments.find(s => s.key === p.type);
      if (g) { scene.highlight(null); return {type: p.type, label: g.label, segment: true}; }
      const t = typeOf(p.type), d = insts && insts.types[p.type], i = p.index;
      scene.highlight(p.id);
      return {type: p.type, label: t ? t.label : p.type, index: i, uid: d && d.uid ? d.uid[i] : null,
              at_a: d ? [0, 1, 2].map(k => Math.round(d.xyz[3 * i + k])) : null, membrane_a: d && d.membrane_a ? d.membrane_a[i] : null,
              score: d && d.score ? d.score[i] : null};
    }
    // the drawn copies' centres and the shown membranes' vertices (box units), those in the slab, at most about n: framing
    function points(n = 20000) {
      const st = scene.state, cut = st.cut, out = [];
      const inCut = (x, y, z) => !cut || ((v => v >= cut.lo && v <= cut.hi)(x * cut.n[0] + y * cut.n[1] + z * cut.n[2]));
      let total = 0; for (const T of st.types.values()) if (T.visible && T.n && T.opacity > 0) total += T.segment ? 4000 : T.n;
      const step = Math.max(1, Math.ceil(total / n));
      for (const T of st.types.values()) {
        if (!T.visible || !T.n || !(T.opacity > 0) || !T.buf) continue;
        const B = T.buf;
        if (T.segment) {
          let mesh = null; for (let k = T.meshes.length - 1; k >= 0 && !mesh; k--) if (T.meshes[k] && T.meshes[k].V) mesh = T.meshes[k];
          if (!mesh) continue;
          const V = mesh.V, sv = Math.max(1, Math.floor(mesh.nv / 4000));
          for (let v = 0; v < mesh.nv; v += sv) {
            const x = V[3 * v], y = V[3 * v + 1], z = V[3 * v + 2];
            const w = [0, 1, 2].map(a => B[a] + B[3 + a] * x + B[6 + a] * y + B[9 + a] * z);
            if (inCut(...w)) out.push(w);
          }
          continue;
        }
        for (let i = 0; i < T.n; i += step) { const q = 12 * i; if (inCut(B[q], B[q + 1], B[q + 2])) out.push([B[q], B[q + 1], B[q + 2]]); }
      }
      return out;
    }
    return {load, style, settle, pick, points, get scene() { return scene; }, get frame() { return F; }, get instances() { return insts; },
      get unit() { return unit; }, get pending() { return S.pending.size; }, legend: () => lastLegend.slice(),
      counts() { const out = {}; for (const [k, T] of scene.state.types) out[k] = T.n; return out; },
      dispose() { dead = true; clearTimeout(lodTimer); try { scene.dispose(); } catch (e) { /* gone */ } }};
  }
  return {create, PALETTES, MEMBRANE, typeColours, slabCut, keepOf};
});
