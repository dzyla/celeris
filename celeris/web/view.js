// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The standalone 3D view (GET /view; celeris/view_api.py, celeris/viewspec.py; render.py drives it in headless Chromium):
// maps and an atomic model in the dashboard's viewer (volume.js; the model through modelview.js, as the model pages attach
// it), every setting from one JSON view spec. The server resolves the spec (POST /api/project/view/resolve: map files,
// local-resolution / mask companions, the model's trace and contour); the maps come from the dashboard's own
// /api/project/volume and /api/project/compare (gallery.volume_payload / compare_payload).
//   window.celerisView = {apply(spec) -> Promise of {ok, maps, model, warnings, level}, snapshot({scale, background}) ->
//                         Promise of a PNG data URL (with the colour scale of a numeric colouring: lastColourScale), camera() -> the spec's camera of the view as it stands, spec() -> the whole spec
//                         with that camera, ready (Promise of the first apply), error}
// ?spec=<URL-encoded JSON> applies it on load; ?project=<root> names the project (the dashboard's which_project middleware);
// ?bare=1 hides the bar (render.py).
(function () {
  'use strict';
  const qs = new URLSearchParams(location.search);
  const project = qs.get('project') || '';
  const withProject = u => project ? u + (u.includes('?') ? '&' : '?') + 'project=' + encodeURIComponent(project) : u;
  const hdr = project ? {'X-Celeris-Project': encodeURIComponent(project)} : {};
  const $ = s => document.querySelector(s);
  const msg = (t, err) => { const m = $('#msg'); m.textContent = t || ''; m.classList.toggle('err', !!err); };
  if (qs.get('bare') === '1') document.body.classList.add('bare');

  let viewer = null, mv = null, loadedKey = '', resolved = null, curSpec = null, head = null, trace = null, homeDist = 1.9;
  let studio = null;                  // a Studio scene (a spec with objects: web/studioscene.js draws it)
  const V = window.CelerisVolume, G = window.CelerisModelGeom;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const frames = n => new Promise(r => { const f = k => k <= 0 ? r() : requestAnimationFrame(() => f(k - 1)); f(n); });

  async function api(path, body) {
    const r = await fetch(withProject(path), body === undefined ? {headers: hdr}
      : {method: 'POST', headers: Object.assign({'Content-Type': 'application/json'}, hdr), body: JSON.stringify(body)});
    if (!r.ok) {
      let t = await r.text();
      try { const j = JSON.parse(t); t = j.detail || t; } catch (e) { /* plain text */ }
      throw new Error(typeof t === 'string' ? t : JSON.stringify(t));
    }
    return r.json();
  }

  function freshCanvas() {
    if (studio) { studio.dispose(); studio = null; document.querySelectorAll('#wrap canvas').forEach(c => c.remove()); $('#wrap').innerHTML = '<canvas id="c" aria-label="3D view"></canvas>'; }
    if (mv) { try { mv.dispose(); } catch (e) { /* gone */ } mv = null; }
    if (viewer) { try { viewer.dispose(); } catch (e) { /* gone */ } viewer = null; }
    const old = $('#c'), c = document.createElement('canvas');
    c.id = 'c'; c.setAttribute('aria-label', '3D view');
    old.replaceWith(c);
    return c;
  }

  const smoothArg = s => s === 'auto' ? -1 : s ? 1 : 0;
  const volumeUrl = (m, sp) => withProject(`/api/project/volume?path=${encodeURIComponent(m.path)}&size=${sp.size}&dust=${sp.dust ? 1 : 0}&smooth=${smoothArg(sp.smooth)}`
    + (m.localres ? '&color=' + encodeURIComponent(m.localres) : '') + (sp.mask && m.mask ? '&mask=' + encodeURIComponent(m.mask) : ''));
  const compareUrl = (maps, sp) => withProject(`/api/project/compare?paths=${encodeURIComponent(maps.map(m => m.path).join('\n'))}&size=${Math.min(256, sp.size)}&dust=${sp.dust ? 1 : 0}&smooth=${smoothArg(sp.smooth)}`);

  // a map's sigma: the standard deviation of its file (gallery.map_sd in the payload's header; several maps: one
  // each, in the payload's common units); a {sigma: k} level is the file's mean + k sd and {rms: k} k x its rms about
  // zero, as the Studio's (ChimeraX's sdLevel / rmsLevel; a comparison's payload has no means: counted from zero)
  function sdOf(head, i) {
    const s = Array.isArray(head.sd) ? head.sd[i] : head.sd;
    if (!(s > 0)) throw new Error('view spec: a level in sd needs the map\'s standard deviation, and this payload has none');
    return s;
  }
  const meanOf = (head, i) => { const m = Array.isArray(head.mean) ? head.mean[i] : head.mean; return Number.isFinite(+m) ? +m : 0; };
  const levelValue = (L, dflt, rms, mean = () => 0) => {
    if (L === 'default' || L == null) return dflt;
    if (typeof L === 'number') return L;
    const s = rms(), mu = mean();
    return L.rms != null ? L.rms * Math.sqrt(mu * mu + s * s) : mu + L.sigma * s;
  };

  function residueIndex(text) {
    const keys = (trace && trace.residues && trace.residues.key) || [];
    const t = String(text).trim().replace(/:[A-Za-z]{1,4}$/, '');
    return G.findResidue(keys, '', t);
  }

  async function load(sp, rs) {
    const key = JSON.stringify([rs.maps.map(m => [m.path, m.localres, m.mask]), rs.model && rs.model.query, sp.size, sp.dust, sp.smooth, sp.mask]);
    if (key === loadedKey && viewer) return false;
    const c = freshCanvas();
    viewer = V.create(c, {bg: '#000000'});
    trace = null; head = null;
    if (rs.maps.length > 1) head = await viewer.loadMulti(compareUrl(rs.maps, sp));
    else head = await viewer.load(volumeUrl(rs.maps[0], sp));
    if (!head) throw new Error('the 3D view was closed or lost its graphics context while the map loaded');
    if (rs.model) {
      trace = await api('/api/project/view/trace?' + rs.model.query);
      if (trace.residues && trace.residues.b && !trace.residues.b.some(x => x != null)) delete trace.residues.b;
      try { mv = window.CelerisModelView.attach(viewer, c, trace, {}); }
      catch (e) { mv = null; rs.warnings.push('the model could not be drawn here (' + e.message + '): the map alone'); }
    }
    loadedKey = key;
    return true;
  }

  function frameModel() {
    if (!mv) return;
    const h0 = viewer.head, cz = h0.crop_size || [h0.crop || 0], span = Math.max(...cz) * (h0.apix_file || 1);
    let ext = 0;
    if (trace.n_atoms) {
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      for (let i = 0; i < trace.n_atoms; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], trace.xyz[3 * i + k]); hi[k] = Math.max(hi[k], trace.xyz[3 * i + k]); }
      ext = Math.max(...hi.map((h, k) => h - lo[k])) * (trace.apix || 1);
    }
    if (ext && span && ext < 0.45 * span) { mv.frame(); return; }       // as the model pages: a small model framed on itself
    const d0 = viewer.state.dist;                // else the whole particle as the map viewer frames it, or the model if wider
    if (mv.home) mv.home();
    if (viewer.state.dist < d0) viewer.setDist(d0);
  }

  // a Studio scene (studio.py): its own engine on the same viewer, in this page's frame
  async function studioApply(spec) {
    if (!window.CelerisStudioScene) throw new Error('this page has no Studio scene engine (web/studioscene.js)');
    if (!studio) {
      freshCanvas();
      if (mv) { try { mv.dispose(); } catch (e) { /* gone */ } mv = null; }
      if (viewer) { try { viewer.dispose(); } catch (e) { /* gone */ } viewer = null; }
      $('#wrap').innerHTML = ''; loadedKey = '';
      studio = window.CelerisStudioScene.create($('#wrap'), {api, url: withProject, onStatus: t => { if (t) msg(t); }});
    }
    const out = await studio.apply(spec);
    viewer = studio.viewer; mv = studio.model; curSpec = out.resolved.spec; resolved = {maps: [{name: 'studio'}], studio: true};
    $('#info').textContent = out.resolved.objects.map(o => o.name).join(', ');
    document.title = 'Studio scene · Celeris 3D view';
    msg(out.warnings.join('\n'));
    return {ok: true, studio: true, objects: out.resolved.objects, frame: out.frame, warnings: out.warnings, renderer: out.renderer, residues: out.residues};
  }

  async function apply(spec) {
    if (spec && typeof spec === 'object' && Array.isArray(spec.objects) && spec.objects.length) return studioApply(spec);
    msg('loading…');
    const rs = await api('/api/project/view/resolve', {spec});
    const sp = rs.spec;
    rs.warnings = rs.warnings || [];
    const fresh = await load(sp, rs);
    resolved = rs; curSpec = sp;
    const S = V.STYLES, multi = !!viewer.multi;
    // the look: style, palette / colours over it, lighting, outlines
    let style = sp.style;
    const hasCol = !multi && !!(viewer.head && viewer.head.color);
    if (style === 'localres' && !hasCol) style = 'default';
    viewer.setStyle(style);
    const pal = sp.palette ? V.PALETTES.find(p => p.name === sp.palette) : null;
    viewer.setColors({base: (sp.colors && sp.colors.base) || (pal ? pal.base : ''), bg: (sp.colors && sp.colors.bg) || (pal ? pal.bg : '')});
    viewer.setLighting(sp.lighting || S[style].light);
    viewer.setOutlines(sp.outlines != null ? sp.outlines : !!S[style].outline);
    // local resolution
    if (hasCol) {
      viewer.setColor(!!sp.localres || style === 'localres');
      viewer.setColormap(sp.colormap || 'rdylbu');
      if (sp.localres_range) viewer.setColorRange(sp.localres_range[0], sp.localres_range[1]);
      else viewer.setColorRange(viewer.head.color.min, viewer.head.color.max);
    }
    if (!multi) viewer.setMask(!!(sp.mask && viewer.head && viewer.head.mask));
    const cut = sp.cut || {mode: 'surface', depth: 0};
    viewer.setCut(cut.mode, cut.depth);
    // levels
    let level = null;
    if (multi) {
      const m = viewer.multi, st = viewer.state.multi;
      const levels = rs.maps.map((e, i) => levelValue(sp.maps[i].level ?? sp.level, m.head.levels[i], () => sdOf(m.head, i), () => meanOf(m.head, i)));
      const colors = rs.maps.map((e, i) => sp.maps[i].color || sp.map_colors[i] || m.colors[i]);
      viewer.setMulti({mode: 'all', tiles: sp.compare === 'tiles', levels, colors, on: rs.maps.map(() => true)});
      level = levels;
    } else {
      const hd = viewer.head, d = viewer.state.data0 || viewer.state.data;
      const dflt = rs.model && typeof rs.model.contour === 'number' ? rs.model.contour : hd.level;
      level = levelValue(sp.maps[0] && sp.maps[0].level != null ? sp.maps[0].level : sp.level, dflt, () => sdOf(hd, 0), () => meanOf(hd, 0));
      viewer.setLevel(level);
    }
    // surface and the model
    const surface = sp.surface || (mv ? 'transparent' : 'solid');
    if (mv) {
      mv.set(Object.assign({mode: sp.model_mode, colorBy: sp.color_by, material: sp.material || 'soft', look: sp.look || 'bright', ligands: sp.ligands, waters: sp.waters,
        surface}, sp.transparency != null ? {transparency: sp.transparency} : {}, sp.fog != null ? {fog: sp.fog} : {}));
      if (sp.color_by === 'b' && !(trace.residues && trace.residues.b)) rs.warnings.push('color_by b: this model has no B per residue');
      if (mv.mapByModel) mv.mapByModel(sp.map_by_model ? {on: true, radius: sp.map_by_model.radius} : {on: false});
      else if (sp.map_by_model) rs.warnings.push('map_by_model: this viewer has no map colouring by the model');
    } else viewer.setSurface(surface);
    // graphics: the spec's own (over the defaults: a second apply does not keep the first's), the lens, path tracing
    const cam = sp.camera || {};
    const gx = Object.assign({}, sp.graphics || {}, cam.fov_deg ? {fov: cam.fov_deg} : {}, cam.projection ? {projection: cam.projection} : {},
      sp.raytrace ? sp.raytrace : {raytrace: 'off'});
    viewer.setGraphics(V.graphicsSettings(gx));
    // the camera: framed as the pages frame it, then the spec's turn, residue, centre, pan, distance
    if (fresh) { viewer.setCenter([0, 0, 0], 0.03); viewer.setPan(0, 0); frameModel(); homeDist = viewer.state.dist; }
    else { viewer.setCenter([0, 0, 0], 0.03); viewer.setPan(0, 0); viewer.setDist(homeDist); if (mv && cam.quat == null && cam.axis == null) frameModel(); }
    if (cam.quat) viewer.orientation = cam.quat;
    else if (cam.axis) viewer.view(cam.axis);
    if (cam.turn_deg) [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((ax, k) => { if (cam.turn_deg[k]) viewer.turn(cam.turn_deg[k] * Math.PI / 180, ax); });
    if (cam.residue) {
      const r = mv ? residueIndex(cam.residue) : -1;
      if (r < 0) rs.warnings.push(`camera.residue: no residue ${cam.residue} in the model`);
      else mv.focus(r, {span_a: cam.span_a || 18, animate: false});
    } else if (mv && mv.state.focused >= 0) mv.unfocus();
    if (cam.center) viewer.setCenter(cam.center, 0.01);
    if (cam.pan) viewer.setPan(cam.pan[0], cam.pan[1]);
    if (cam.dist) viewer.setDist(cam.dist);
    else if (cam.zoom) viewer.setDist(viewer.state.dist / cam.zoom);
    // settled: the map coloured by the model is made on a timer; the occupancy is made by snapshot() if still due
    if (mv && sp.map_by_model && mv.mapByModelState) for (let k = 0; k < 100 && !(mv.mapByModelState.ms > 0); k++) await sleep(50);
    viewer.redraw();
    await frames(2);
    const hd = viewer.head;
    $('#info').textContent = `${rs.maps.map(m => m.name).join(', ')}${rs.model ? ' · ' + (rs.model.job || 'model') : ''}`;
    document.title = `${rs.maps[0].name} · Celeris 3D view`;
    msg(rs.warnings.join('\n'));
    return {ok: true, maps: rs.maps, model: rs.model, warnings: rs.warnings, level, head: hd && {name: hd.name, box: hd.box, apix: hd.apix_file, shape: hd.shape, levels: hd.levels},
            renderer: viewer.software ? 'software' : 'gpu', residues: mv ? mv.residues : 0};
  }

  function camera() {
    if (studio) return studio.camera();
    if (!viewer) return {};
    const s = viewer.state;
    const r = a => a.map(x => +x.toFixed(6));
    const g = viewer.graphics, out = {quat: r(viewer.orientation), dist: +s.dist.toFixed(6), pan: r(s.pan), center: r(s.ctr)};
    if (g.projection === 'orthographic') out.projection = 'orthographic';
    else if (Math.abs(g.fov - V.FOV0) > 0.01) out.fov_deg = g.fov;
    return out;
  }

  function specNow() {
    if (studio) return studio.spec();
    if (!curSpec) return null;
    const out = JSON.parse(JSON.stringify(curSpec));
    out.camera = camera();
    if (!out.maps.length) delete out.maps;
    return out;
  }

  // the colour scales of the view's numeric colourings (local resolution; the model's Q / CC / B, as modelview colours
  // them): colourscale.js items, none when the spec says colour_scale false
  function scales() {
    const CS = window.CelerisColourScale;
    if (!CS || !viewer || (curSpec && curSpec.colour_scale === false)) return [];
    const out = [], lr = CS.fromVolume(viewer, {name: resolved && resolved.maps && resolved.maps[0] ? resolved.maps[0].name : ''});
    if (lr) out.push(lr);
    const by = mv && mv.state && mv.state.colorBy;
    if (mv && trace && trace.residues && ['q', 'cc', 'b'].includes(by) && trace.residues[by] && mv.state.mode !== 'off')
      out.push(CS.item({title: {q: 'Q-score', cc: 'CC', b: 'B-factor'}[by], unit: by === 'b' ? 'Å²' : '', name: (resolved && resolved.model && resolved.model.job) || 'model',
        range: G.rangeOf(trace.residues, by), colourAt: G.scoreRamp, decimals: by === 'b' ? 0 : 1}));
    return out;
  }
  // the picture with its colour scales (in a free corner or a band below: lastColourScale says which, render.py reads it)
  async function withScales(url, bg) {
    const CS = window.CelerisColourScale, items = scales();
    window.celerisView.lastColourScale = null;
    if (!items.length) return url;
    const r = await CS.compose(url, items, {background: bg, bg: bg === 'white' ? '#ffffff' : viewer.background, bgBottom: bg === 'shown' && viewer.graphics ? viewer.graphics.bgGradient || null : null});
    window.celerisView.lastColourScale = r.placement;
    return r.url;
  }

  async function snapshot({scale = 2, background = null, samples = 0} = {}) {
    if (studio) return studio.snapshot({scale, background, samples});          // (a Promise: render.py awaits it)
    if (!viewer || !viewer.head) throw new Error('nothing loaded');
    const bg = background || (curSpec && curSpec.background) || 'shown';
    const url = viewer.snapshot({background: bg, scale});
    const gl = viewer.gl;
    if (gl && (gl.drawingBufferWidth < viewer.state.sw || gl.drawingBufferHeight < viewer.state.shh))
      throw new Error(`the browser limits the image to ${gl.drawingBufferWidth} x ${gl.drawingBufferHeight} px: ask for a smaller one`);
    return withScales(url, bg);
  }

  // path traced (spec raytrace): waits for the tracer (compiling, building its scene), then exports its samples (volume.js
  // snapshotAsync); a view the tracer cannot draw is drawn by the regular renderer and `reason` says why.
  // -> {url, samples, ms, reason, w, h}
  async function snapshotAsync({scale = 2, background = null, samples = 0, fit = false} = {}) {
    if (studio) {                                  // a Studio scene: its own export (labels layer, its verified trace)
      // (export.trace: the scene's export is path traced whatever its look - as the page's Path trace the export)
      const ex = ((studio.spec() || {}).export) || {}, vw = studio.viewer, was = vw && vw.graphics.raytrace;
      const turn = !!(ex.trace && vw && vw.setGraphics && was !== 'progressive');
      if (turn) vw.setGraphics({raytrace: 'progressive'});
      let url;
      const t0 = performance.now();
      try { url = await studio.snapshot({scale, background, samples, fit}); } finally { if (turn && studio && studio.viewer === vw) vw.setGraphics({raytrace: was}); }
      const e = studio.lastExport || {};
      return {url, reason: e.reason || (e.asked ? '' : 'Ray tracing is off.'), samples: e.samples || 0, traced: !!e.traced, target: e.target || 0,
              ms: Math.round(performance.now() - t0), w: e.w, h: e.h, denoised: !!e.denoised, display_filters: e.display_filters || [],
              colour_scale: e.colour_scale || null};
    }
    if (!viewer || !viewer.head) throw new Error('nothing loaded');
    const bg = background || (curSpec && curSpec.background) || 'shown', t0 = performance.now();
    for (let k = 0; k < 2400 && viewer.raytrace.preparing; k++) await sleep(100);
    const r0 = viewer.raytrace, reason = r0.active || r0.preparing ? '' : r0.reason;
    const url = await withScales(await viewer.snapshotAsync({background: bg, scale, samples}), bg);
    const e = viewer.raytrace.lastExport || {}, cs = window.celerisView.lastColourScale;
    // (the size: the PNG's own, from its IHDR - with the scale's band, at the export's scale)
    const hb = atob(url.slice(22, 22 + 44)), u32 = k => ((hb.charCodeAt(k) << 24) | (hb.charCodeAt(k + 1) << 16) | (hb.charCodeAt(k + 2) << 8) | hb.charCodeAt(k + 3)) >>> 0;
    return {url, reason, samples: reason ? 0 : e.samples, ms: Math.round(performance.now() - t0), w: u32(16), h: u32(20),
            denoised: !!e.denoised, colour_scale: cs};
  }

  window.celerisView = {apply: s => { const p = apply(s); p.catch(e => { window.celerisView.error = e.message; msg(e.message, true); }); return p; },
    snapshot, snapshotAsync, camera, spec: specNow, get viewer() { return viewer; }, get model() { return mv; }, ready: null, error: null,
    lastColourScale: null, scales: () => scales()};

  $('#copy').onclick = async () => {
    const t = JSON.stringify(specNow(), null, 1);
    try { await navigator.clipboard.writeText(t); msg('view spec copied'); } catch (e) { msg(t); }
  };
  $('#save').onclick = async () => {
    const a = document.createElement('a');
    a.href = await snapshot({scale: 2, background: $('#sbg').value});
    a.download = ((resolved && resolved.maps[0].name) || 'view').replace(/\.mrc$/, '') + '_3d.png';
    a.click();
  };
  const s0 = qs.get('spec');
  if (s0) {
    let spec = null;
    try { spec = JSON.parse(s0); } catch (e) { msg('?spec= is not JSON: ' + e.message, true); }
    if (spec) window.celerisView.ready = window.celerisView.apply(spec);
  } else msg('no ?spec= given: window.celerisView.apply({maps: ["<job>"]}) shows a view');
})();
