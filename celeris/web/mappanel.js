// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Maps panel's state (modelmap.js draws it and renders the maps; the server keeps it: modelmaps.panel_clean /
// write_panel, data/NNN/model_edit/maps_panel.json). No DOM, no GL: node runs it (tests/test_mappanel_js.py).
//   panel = {version: 1, maps: [row, ...], view: id, active: id, target_id: id | null, sampling: 1 | 1.5 | 2 | 2.5 | 3}
//   row   = {id, key ('job', a project path, or '__diff'), b (A^2), visible, style ('mesh' | 'surface'), colour (PALETTE
//            name), sigma (contour level in the map file's standard deviation, null: not set yet), label}
// view: the map the 3D view holds (raymarched as a solid / transparent surface when its style is 'surface', else drawn as
// its mesh): one at a time, as the renderer raymarches one map. Every other visible row is a mesh of its own (its own
// sub-box, level and colour). active: the row the wheel and + / - change. target_id: the row the editor refines against
// (the page's choice; the editor's own record wins: followTarget). The difference map ('__diff') is never the target or
// the view. Draw order (drawOrder): the list from the bottom up, so a row higher in the list is drawn over one below it
// where their lines coincide (elsewhere the depth test decides).
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisMapPanel = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  // name, label, rgb 0..1 (modelmaps.PANEL_COLOURS: the same names in the same order; the first seven are modelreport.js's
  // MESH_COLS, the Display panel's map colour)
  const PALETTE = [['coot', 'Coot blue', [0.38, 0.62, 1.0]], ['orange', 'Orange', [1.0, 0.62, 0.25]], ['green', 'Green', [0.45, 0.92, 0.5]],
    ['magenta', 'Magenta', [0.95, 0.42, 0.85]], ['yellow', 'Yellow', [0.98, 0.86, 0.35]], ['cyan', 'Cyan', [0.3, 0.9, 0.95]],
    ['red', 'Red', [1.0, 0.35, 0.35]], ['grey', 'Grey', [0.78, 0.78, 0.8]], ['white', 'White', [0.96, 0.96, 0.96]], ['light', 'Light blue', [0.62, 0.82, 1.0]]];
  const NAMES = PALETTE.map(p => p[0]);
  const MAX = 8, B_LIMIT = 400, SIGMA_LIMIT = 50, SAMPLINGS = [1, 1.5, 2, 2.5, 3], DIFF = '__diff';
  const rgb = name => (PALETTE.find(p => p[0] === name) || PALETTE[0])[2].slice();
  const hex = name => '#' + rgb(name).map(x => Math.round(255 * Math.min(1, Math.max(0, x))).toString(16).padStart(2, '0')).join('');
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const fin = v => typeof v === 'number' && isFinite(v);
  const row0 = () => ({id: 'm1', key: 'job', b: 0, visible: true, style: 'surface', colour: 'coot', sigma: null, label: ''});
  function defaults() { return {version: 1, maps: [row0()], view: 'm1', active: 'm1', target_id: 'm1', sampling: 1}; }
  const copy = p => JSON.parse(JSON.stringify(p));
  const byId = (p, id) => p.maps.find(r => r.id === id) || null;
  function nextId(p) { const have = new Set(p.maps.map(r => r.id)); for (let k = 1; ; k++) if (!have.has(`m${k}`)) return `m${k}`; }
  function nextColour(p) {
    const used = new Set(p.maps.map(r => r.colour));
    return NAMES.find(n => !used.has(n)) || NAMES[p.maps.length % NAMES.length];
  }
  // the panel's state put in order (as the server's panel_clean, without the check of the keys against the project)
  function normalize(p, o = {}) {
    const max = o.max || MAX, wh = +o.workHalf || 0;
    p = p && typeof p === 'object' ? copy(p) : {};
    const ids = new Set(), maps = [];
    for (const r of Array.isArray(p.maps) ? p.maps : []) {
      if (!r || typeof r !== 'object' || maps.length >= max) continue;
      const key = String(r.key || 'job');
      let id = String(r.id || '');
      if (!/^[A-Za-z0-9_-]{1,16}$/.test(id) || ids.has(id)) { for (let k = 1; ; k++) if (!ids.has(`m${k}`)) { id = `m${k}`; break; } }
      ids.add(id);
      const b = fin(+r.b) ? Math.round(clamp(+r.b, -B_LIMIT, B_LIMIT)) : 0;
      const sg = r.sigma === null || r.sigma === undefined || r.sigma === '' || !fin(+r.sigma) ? null : +clamp(+r.sigma, -SIGMA_LIMIT, SIGMA_LIMIT).toFixed(3);
      maps.push({id, key, b: key === DIFF ? 0 : b, visible: r.visible !== false, style: r.style === 'surface' && key !== DIFF ? 'surface' : 'mesh',
                 colour: NAMES.includes(r.colour) ? r.colour : NAMES[maps.length % NAMES.length], sigma: sg, label: String(r.label || '').slice(0, 200)});
    }
    if (!maps.length) maps.push(row0());
    const surf = maps.filter(r => r.style === 'surface');
    for (const r of surf.slice(1)) r.style = 'mesh';
    let view = surf.length ? surf[0].id : (maps.some(r => r.id === p.view && r.key !== DIFF) ? p.view : null);
    if (view === null) { const r = maps.find(x => x.key !== DIFF); view = r ? r.id : null; }
    if (view === null) { const r = row0(); r.id = (() => { for (let k = 1; ; k++) if (!ids.has(`m${k}`)) return `m${k}`; })(); maps.unshift(r); view = r.id; }
    const has = id => maps.some(r => r.id === id);
    let tid = has(p.target_id) ? p.target_id : null;
    if (tid !== null) { const t = maps.find(r => r.id === tid); if (t.key === DIFF || (wh && t.key !== 'job')) tid = null; }
    const sampling = SAMPLINGS.includes(+p.sampling) ? +p.sampling : 1;
    return {version: 1, maps, view, active: has(p.active) ? p.active : view, target_id: tid, sampling};
  }
  const targetOf = r => r ? {map: r.key, b: Math.round(+r.b || 0)} : null;
  const same = (a, b) => !!a && !!b && String(a.map) === String(b.map) && Math.round(+a.b || 0) === Math.round(+b.b || 0);
  // the row a target ({map, b}) is: the target row when it is that map, else the first row of that map and B, else null
  function matchTarget(p, t) {
    if (!t) return null;
    const cur = byId(p, p.target_id);
    if (cur && same(targetOf(cur), t)) return cur.id;
    const r = p.maps.find(x => x.key !== DIFF && same(targetOf(x), t));
    return r ? r.id : null;
  }
  // the editor's own record of its target (undo / redo of a change, a reopened session): the panel follows it, adding the
  // map when no row holds it (then visible, as a mesh). Returns {panel, id, added} or {panel, error} when the panel is full
  function followTarget(p, t, label = '') {
    p = copy(p);
    let id = matchTarget(p, t);
    if (id) { p.target_id = id; return {panel: p, id, added: false}; }
    if (p.maps.length >= MAX) { p.target_id = null; return {panel: p, error: `the panel holds ${MAX} maps: remove one to show the map the editor refines against`}; }
    id = nextId(p);
    p.maps.push({id, key: t.map, b: Math.round(+t.b || 0), visible: true, style: 'mesh', colour: nextColour(p), sigma: null, label});
    p.target_id = id;
    return {panel: p, id, added: true};
  }
  // a map added (from the menu, a file, the difference map): a mesh of its own, a colour not used yet, the level given
  function add(p, m, o = {}) {
    const max = o.max || MAX;
    if (p.maps.length >= max) return {panel: p, error: `the panel holds ${max} maps at most: remove one first`};
    if (+o.workHalf && m.key !== 'job') return {panel: p, error: 'this job refined against one half map: other maps hold the other half (its FSC_free test)'};
    p = copy(p);
    const id = nextId(p), key = String(m.key || 'job');
    p.maps.push({id, key, b: key === DIFF ? 0 : Math.round(clamp(+m.b || 0, -B_LIMIT, B_LIMIT)), visible: true, style: 'mesh',
                 colour: m.colour && NAMES.includes(m.colour) ? m.colour : nextColour(p), sigma: fin(m.sigma) ? +m.sigma : null, label: String(m.label || '')});
    p.active = id;
    return {panel: p, id};
  }
  // removed: never the map refined against (choose another first) nor the last map the view can hold; the view's map
  // removed: the view takes the target row (else the first map)
  function remove(p, id) {
    const r = byId(p, id);
    if (!r) return {panel: p, error: 'no such map'};
    if (id === p.target_id) return {panel: p, error: 'the map refined against stays: choose another map to refine against first'};
    if (r.key !== DIFF && p.maps.filter(x => x.key !== DIFF).length <= 1) return {panel: p, error: 'the 3D view needs one map'};
    p = copy(p);
    p.maps = p.maps.filter(x => x.id !== id);
    let viewChanged = false;
    if (p.view === id) {
      const t = byId(p, p.target_id), nv = t && t.key !== DIFF ? t : p.maps.find(x => x.key !== DIFF);
      p.view = nv.id; viewChanged = true;
      if (r.style === 'surface') nv.style = 'surface';
    }
    if (p.active === id) p.active = p.view;
    return {panel: p, viewChanged};
  }
  function move(p, id, d) {
    const i = p.maps.findIndex(r => r.id === id), j = i + (d < 0 ? -1 : 1);
    if (i < 0 || j < 0 || j >= p.maps.length) return p;
    p = copy(p);
    const [r] = p.maps.splice(i, 1); p.maps.splice(j, 0, r);
    return p;
  }
  function setTarget(p, id, o = {}) {
    const r = byId(p, id);
    if (!r) return {panel: p, error: 'no such map'};
    if (r.key === DIFF) return {panel: p, error: 'the difference map is shown, never refined against'};
    if (+o.workHalf && r.key !== 'job') return {panel: p, error: 'this job refined against one half map: only that half can be refined against'};
    p = copy(p); p.target_id = id;
    return {panel: p};
  }
  // style: 'surface' makes the row the 3D view's map (the one surface; the view's map before becomes a mesh);
  // 'mesh' draws it as a mesh (the view's map too: the view in its mesh look). Returns {panel, loadView: the view moved}
  function setStyle(p, id, style) {
    const r = byId(p, id);
    if (!r) return {panel: p, error: 'no such map'};
    if (style === 'surface' && r.key === DIFF) return {panel: p, error: 'the difference map is drawn as a mesh (green +, red −)'};
    p = copy(p);
    const q = byId(p, id);
    if (style === 'surface') {
      for (const x of p.maps) if (x.style === 'surface') x.style = 'mesh';
      q.style = 'surface'; q.visible = true;
      const moved = p.view !== id; p.view = id;
      return {panel: p, loadView: moved};
    }
    q.style = 'mesh';
    return {panel: p, loadView: false};
  }
  // the view takes another row's map (its style kept: the view shows a mesh row as its mesh)
  function setView(p, id) {
    const r = byId(p, id);
    if (!r || r.key === DIFF) return {panel: p, error: 'not a map the 3D view can hold'};
    p = copy(p);
    const old = byId(p, p.view), q = byId(p, id);
    if (old && old.style === 'surface' && old.id !== id) { old.style = 'mesh'; q.style = 'surface'; }
    p.view = id;
    return {panel: p, loadView: true};
  }
  // ids in draw order: the list from the bottom up ('__main' stands for the view's map, drawn by the view itself)
  function drawOrder(p) {
    return p.maps.slice().reverse().filter(r => r.visible).map(r => r.id === p.view ? '__main' : r.id);
  }
  // a level in sd: k x the map file's standard deviation (st.rms), measured from zero - the one form of the view's map,
  // the Studio's sd levels and a view spec's {sigma: k}; the map's mean is not added
  const levelOf = (sigma, st) => (fin(sigma) ? sigma : 1) * (st && st.rms > 0 ? st.rms : 1);
  const sigmaFrom = (level, st) => st && st.rms > 0 ? level / st.rms : null;
  // the wheel / + / - on a mesh row: 0.1 rmsd a step (as on the view's map; mvviewpick sends one step per 50 px of wheel)
  const wheelSigma = (sigma, steps) => +clamp((fin(sigma) ? sigma : 1) + 0.1 * steps, -SIGMA_LIMIT, SIGMA_LIMIT).toFixed(2);
  // the state the page kept in the browser before the panel (celeris-mr-map-<job>: the map shown, its B and sampling, the
  // + Map second mesh): the same maps as a panel, once
  function fromLegacy(s) {
    if (!s || typeof s !== 'object') return null;
    const key = s.key || 'job', b = Math.round(+s.b || 0);
    const p = {version: 1, maps: [{id: 'm1', key, b, visible: true, style: 'surface', colour: 'coot', sigma: fin(s.sigma) ? s.sigma : null, label: ''}],
               view: 'm1', active: 'm1', target_id: null, sampling: SAMPLINGS.includes(+s.s) ? +s.s : 1};
    if (key === 'job' && !b) p.target_id = 'm1';
    if (s.k2 && s.k2 !== DIFF) p.maps.push({id: 'm2', key: s.k2 === '__self' ? key : s.k2, b: Math.round(+s.b2 || 0), visible: true, style: 'mesh',
                                            colour: 'orange', sigma: fin(+s.s2) && +s.s2 > 0 ? +s.s2 : 1, label: ''});
    if (p.target_id === null) {             // the job's map is the target of a new session: it joins the list (hidden)
      p.maps.push({id: `m${p.maps.length + 1}`, key: 'job', b: 0, visible: false, style: 'mesh', colour: 'light', sigma: null, label: ''});
      p.target_id = p.maps[p.maps.length - 1].id;
    }
    return p;
  }
  // A mesh's extraction (mapmesh.js extract options) for a sub-box B ({centre: the map file's voxels, r: the radius in A it
  // was cut for, step}) about the view's centre (file voxels): at rest the contours are cut PAD_A past the map radius'
  // sphere (the line pass cuts at the sphere itself per pixel; a view starting to move finds lines in that band before
  // the next extraction) and the pieces the sphere cuts off with less than DUST_A of line inside it are left out (no
  // stubs or specks at the zone's edge); while the centre moves, the cells within the radius + the margin about the box's centre, which the line
  // pass cuts per pixel at the moving sphere (no lines missing ahead of it until the next extraction). style: the one to
  // draw ('triangles' | 'grid', the page's setting resolved: mapmesh.js autoStyle over meshCells). Fine: refine2's half-voxel
  // grid - 'grid' contoured on the file's grid planes only (planes 2: smoother lines, the same cage), 'triangles' the
  // finer triangle mesh (planes 1: the earlier Fine). key changes when the cut or the style does (the lines are
  // made again)
  const DUST_A = 2.5, PAD_A = 1.5;
  function meshCut(B, {fine = false, centre = null, rest = false, apix = 1, radius_a = 0, margin_a = 6, style = 'triangles'} = {}) {
    const sty = style === 'grid' ? 'grid' : 'triangles';
    const o = {style: sty, step: fine ? 0.5 : B.step, planes: fine && sty === 'grid' ? 2 : 1}, rad = (+radius_a || 0) / apix;
    if (rest && centre && rad > 0) o.clip = {centre: centre.slice(), radius: rad, pad: PAD_A / apix, dust: DUST_A / apix};
    else { o.centre = B.centre; o.radius = (B.r + margin_a) / apix; }
    const key = (o.clip ? `c${o.clip.centre}:${rad}:${o.planes}` : `m${B.centre}:${B.r}:${o.planes}`) + `:${o.step}:${sty}`;   // (exact: any move cuts again)
    return {opts: o, key};
  }
  // the cells of the extraction grid in the drawn region (the map radius' sphere and its pad) - what Automatic
  // (mapmesh.js autoStyle) weighs for a sub-box B: the same for a map and radius wherever the centre is, moving or not;
  // never more than the sphere's bounding box clipped per axis to B's grid (B.size: the sub-box, cut at the map's edges -
  // a 24^3 map at a 25 A radius is its 13.8 k cells, not the sphere's 78 k)
  function meshCells(B, {fine = false, apix = 1, radius_a = 0} = {}) {
    const step = fine ? 0.5 : B.step > 0 ? +B.step : 1, rad = ((+radius_a || 0) + PAD_A) / apix / step;
    if (!(radius_a > 0)) return 0;
    const sphere = (4 / 3) * Math.PI * rad * rad * rad;
    if (!Array.isArray(B.size) || B.size.length !== 3) return sphere;
    const bs = B.step > 0 ? +B.step : 1;                   // (B's grid in file voxels; its size in steps of the extraction)
    return Math.min(sphere, B.size.reduce((p, n) => p * Math.min(2 * rad, n * bs / step), 1));
  }
  // the view's centre held still since the tick before (file voxels; prev null: not known)
  const centreRests = (prev, c) => !!prev && !!c && Math.hypot(c[0] - prev[0], c[1] - prev[1], c[2] - prev[2]) < 0.01;
  // what the server keeps (modelmaps.write_panel)
  const stored = p => ({version: 1, maps: p.maps.map(r => ({id: r.id, key: r.key, b: r.b, visible: r.visible, style: r.style, colour: r.colour, sigma: r.sigma, label: r.label})),
                        view: p.view, active: p.active, target_id: p.target_id, sampling: p.sampling});
  return {PALETTE, NAMES, MAX, SAMPLINGS, DIFF, B_LIMIT, rgb, hex, defaults, normalize, nextId, nextColour, byId, targetOf, same, matchTarget,
          followTarget, add, remove, move, setTarget, setStyle, setView, drawOrder, levelOf, sigmaFrom, wheelSigma, fromLegacy, stored,
          DUST_A, PAD_A, meshCut, meshCells, centreRests};
});
