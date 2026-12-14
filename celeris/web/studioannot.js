// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's annotations and measurements (spec `annotations`, viewspec version 8): markers, dots, arrows, pointers,
// axes, planes and centroids drawn as shapes in the scene (studioscene.js passes the triangles to modelview setShapes:
// the interactive renderer, its outlines and the path tracer draw them as the SNFG symbols), and measurements - distance,
// angle, dihedral, axis-axis / axis-plane angles with the axes' closest approach - drawn as dashed lines, arcs and values
// over the view (and into exports). Every object is defined by selections, atoms, other annotations or points (Å), so
// it follows the models; nothing is stored but the definition. Math: web/studiogeom.js. Used by studioscene.js (resolve,
// mesh, paint), studiocmd.js (the commands: extend), studio.js (the panel in the Labels tab).
//   A = CelerisStudioAnnot
//   A.resolve(list, env) -> {byId: Map id -> resolved, values: [{id, kind, of, value, unit, text, extra}], warnings}
//     env: {T (the trace), select(text) -> Uint8Array per residue, atomOf('[#N/]A:161:NZ') -> atom index (-1: none)}
//   A.mesh(res, env) -> {pos, nrm, col, res, n} (the trace's voxels) or null; A.paint(g, res, project, scale)
//   A.commands(lib) -> {COMMANDS, ALIASES, run(cmd, args, ctx), words(cmd, ctx)}; A.register(CelerisStudioCmd): each
//   command through studiocmd.extend; A.panel(box, host)
(function (root, factory) {
  const geom = typeof module === 'object' && module.exports ? require('./studiogeom.js') : root.CelerisStudioGeom;
  const M = factory(geom);
  if (typeof module === 'object' && module.exports) module.exports = M;
  else {
    root.CelerisStudioAnnot = M;
    M.register(root.CelerisStudioCmd);
  }
})(typeof self !== 'undefined' ? self : this, function (Gm) {
  'use strict';
  const {sub, add, mul, dot, norm, unit, centroid} = Gm;
  const SHAPES = ['marker', 'centroid', 'dots', 'arrow', 'pointer', 'axis', 'plane'];
  const MEASURES = ['distance', 'angle', 'dihedral'];
  const KINDS = SHAPES.concat(MEASURES);
  // each kind's default colour (the dashboard's chain colours) and size (Å: a sphere's radius, a shaft's, a disc's -
  // 0: fitted -, a pointer's length)
  const COLOR = {marker: '#f2b33d', centroid: '#e8d44d', dots: '#de6fb6', arrow: '#ee6267', pointer: '#ee6267', axis: '#4d8ff0',
    plane: '#9d7ff2', distance: '#f2b33d', angle: '#3ccfe0', dihedral: '#de6fb6'};
  const SIZE = {marker: 1.5, centroid: 1.0, dots: 0.8, arrow: 0.4, pointer: 12, axis: 1.0, plane: 0};
  const PREFIX = {marker: 'm', centroid: 'c', dots: 'dots', arrow: 'arrow', pointer: 'ptr', axis: 'axis', plane: 'plane', distance: 'dist', angle: 'ang', dihedral: 'dih'};
  const ID = /^[A-Za-z][A-Za-z0-9_]{0,15}$/;
  const MAX = 200, MAX_DOTS = 20000;
  const hexRgb = h => { const s = String(h || '').replace('#', ''); return [0, 2, 4].map(i => parseInt(s.slice(i, i + 2), 16) || 0); };
  const fmt = (x, d = 1) => (isFinite(x) ? x.toFixed(d) : '–');

  // ------------------------------------------------------------------ resolving the definitions against a trace
  function resolve(list, env) {
    list = Array.isArray(list) ? list : [];
    const T = env && env.T, warnings = [], byId = new Map(), defs = new Map(list.map(a => [a.id, a])), state = new Map();
    if (!T || !T.n_atoms) return {byId, values: [], warnings: list.length ? ['annotations: the scene has no model'] : []};
    const ap = T.apix || 1, o = T.origin || [0, 0, 0], X = T.xyz;
    const atomA = i => [X[3 * i] * ap + o[0], X[3 * i + 1] * ap + o[1], X[3 * i + 2] * ap + o[2]];
    // (each residue's C-alpha: the trace's ca list)
    const caOf = new Int32Array(T.residues.key.length).fill(-1);
    for (const a of T.ca || []) caOf[T.res[a]] = a;
    const selMemo = new Map();
    // the atoms of a selection as points (Å) in the trace's order: all, or each residue's C-alpha (residues without one
    // - ligands, sugars - left out unless none has one), or each residue's centre (residue)
    function pointsOf(text, mode = 'all') {
      const key = mode + '|' + text; if (selMemo.has(key)) return selMemo.get(key);
      const m = env.select(text || 'all'), out = [], res = [];
      if (mode === 'ca') {
        for (let r = 0; r < m.length; r++) if (m[r] && caOf[r] >= 0) { out.push(atomA(caOf[r])); res.push(r); }
      }
      if (mode === 'residue' || (mode === 'ca' && !out.length)) {
        const acc = new Map();
        for (let i = 0; i < T.n_atoms; i++) { const r = T.res[i]; if (!m[r]) continue; let e = acc.get(r); if (!e) acc.set(r, e = []); e.push(atomA(i)); }
        for (const [r, P] of [...acc].sort((x, y) => x[0] - y[0])) { out.push(centroid(P)); res.push(r); }
      } else if (mode === 'all') {
        for (let i = 0; i < T.n_atoms; i++) if (m[T.res[i]]) { out.push(atomA(i)); res.push(T.res[i]); }
      } else if (mode === 'each') {
        // (dots: each selected residue's C-alpha, its centre where it has none - a ligand beside protein residues gets one too)
        const acc = new Map();
        for (let i = 0; i < T.n_atoms; i++) { const r = T.res[i]; if (!m[r] || caOf[r] >= 0) continue; let e = acc.get(r); if (!e) acc.set(r, e = []); e.push(atomA(i)); }
        for (let r = 0; r < m.length; r++) {
          if (!m[r]) continue;
          if (caOf[r] >= 0) { out.push(atomA(caOf[r])); res.push(r); } else if (acc.has(r)) { out.push(centroid(acc.get(r))); res.push(r); }
        }
      }
      const v = {P: out, res};
      selMemo.set(key, v); return v;
    }
    let sceneC = null;
    const sceneCentre = () => sceneC || (sceneC = centroid(pointsOf('all', 'ca').P) || [0, 0, 0]);
    // a place: {xyz} | {atom} | {select, atoms} | {ref} -> {type: point | line | plane, p, (u, lo, hi | n, r)}
    function place(P, who) {
      if (!P || typeof P !== 'object') { warnings.push(`${who}: no place given`); return null; }
      if (Array.isArray(P.xyz)) return {type: 'point', p: P.xyz.map(Number)};
      if (P.atom) {
        const i = env.atomOf(P.atom);
        if (i < 0) { warnings.push(`${who}: no atom ${P.atom}`); return null; }
        return {type: 'point', p: atomA(i), r: T.res[i]};
      }
      if (P.ref) {
        const R = get(P.ref, who); if (!R) return null;
        if (R.line) return {type: 'line', p: R.line.c, u: R.line.u, lo: R.line.lo, hi: R.line.hi, ref: R};
        if (R.plane) return {type: 'plane', p: R.plane.c, n: R.plane.n, r: R.plane.r, ref: R};
        if (R.point) return {type: 'point', p: R.point, ref: R};
        if (R.points && R.points.length) return {type: 'point', p: centroid(R.points), ref: R};
        warnings.push(`${who}: ${P.ref} is not a place`); return null;
      }
      if (P.select != null) {
        const {P: pts, res} = pointsOf(P.select, P.atoms || 'all');
        if (!pts.length) { warnings.push(`${who}: ${P.select || 'all'}: nothing selected`); return null; }
        return {type: 'point', p: centroid(pts), r: res[0]};
      }
      warnings.push(`${who}: no place given`); return null;
    }
    const pointPlace = (P, who) => { const q = place(P, who); return q ? q.p : null; };
    function get(id, who = id) {
      if (byId.has(id)) return byId.get(id);
      const a = defs.get(id);
      if (!a) { warnings.push(`${who}: no annotation ${id}`); return null; }
      if (state.get(id) === 'busy') { warnings.push(`${id}: it refers to itself`); return null; }
      state.set(id, 'busy');
      let R = null;
      try { R = build(a); } catch (e) { warnings.push(`${id}: ${e.message}`); R = null; }
      state.set(id, 'done');
      byId.set(id, R);
      return R;
    }
    function build(a) {
      const id = a.id, R = {a, id, kind: a.kind, color: a.color || COLOR[a.kind], visible: a.visible !== false, draw: null};
      const size = a.radius != null ? +a.radius : SIZE[a.kind];
      switch (a.kind) {
        case 'marker': case 'centroid': {
          const p = pointPlace(a.at, id); if (!p) return null;
          R.point = p; R.radius = size; return R;
        }
        case 'dots': {
          let pts;
          if (Array.isArray(a.points)) pts = a.points.map(q => q.map(Number));
          else pts = pointsOf(a.select, !a.atoms || a.atoms === 'ca' ? 'each' : a.atoms).P;
          if (!pts.length) { warnings.push(`${id}: ${a.select || 'all'}: nothing selected`); return null; }
          if (pts.length > MAX_DOTS) { warnings.push(`${id}: ${pts.length} places, the first ${MAX_DOTS} drawn`); pts = pts.slice(0, MAX_DOTS); }
          R.points = pts; R.radius = size; return R;
        }
        case 'arrow': {
          const p = pointPlace(a.from, id), q = pointPlace(a.to, id); if (!p || !q) return null;
          if (!(norm(sub(q, p)) > 1e-6)) { warnings.push(`${id}: its two ends are the same place`); return null; }
          R.from = p; R.to = q; R.radius = size; R.head = a.head != null ? +a.head : Math.max(2.0, 5 * size);
          if (a.text) R.draw = {labels: [{at: p, text: a.text, color: R.color}]};
          return R;
        }
        case 'pointer': {
          const t = place(a.at, id); if (!t) return null;
          let u = unit(sub(t.p, sceneCentre()));
          if (!(norm(u) > 0)) u = [0, 1, 0];
          const len = a.length != null ? +a.length : SIZE.pointer;
          R.to = t.p; R.from = add(t.p, mul(u, len)); R.radius = a.radius != null ? +a.radius : 0.3; R.head = Math.max(1.5, 5 * R.radius);
          R.point = t.p;
          if (a.text) R.draw = {labels: [{at: R.from, text: a.text, color: R.color, tail: true}]};
          return R;
        }
        case 'axis': {
          const {P} = pointsOf(a.select, a.atoms || 'ca');
          if (P.length < 2) { warnings.push(`${id}: ${a.select || 'all'}: ${P.length ? 'one point' : 'nothing selected'} (an axis needs two)`); return null; }
          const ax = Gm.principalAxis(P); let u = ax.dir;
          let flip = !!a.reverse;
          if (a.toward) { const q = pointPlace(a.toward, id); if (q && dot(sub(q, ax.centre), u) < 0) flip = !flip; }
          let lo = ax.lo, hi = ax.hi;
          if (flip) { u = mul(u, -1); [lo, hi] = [-hi, -lo]; }
          const ext = a.extend != null ? +a.extend : 2;
          R.line = {c: ax.centre, u, lo: lo - ext, hi: hi + ext};
          R.radius = size; R.style = a.style || 'rod'; R.points = P.length; R.spread = ax.spread;
          return R;
        }
        case 'plane': {
          const {P} = pointsOf(a.select, a.atoms || 'ca');
          if (P.length < 3) { warnings.push(`${id}: ${a.select || 'all'}: ${P.length} point${P.length === 1 ? '' : 's'} (a plane needs three)`); return null; }
          const pl = Gm.bestPlane(P); let n = pl.normal;
          let flip = !!a.reverse;
          if (a.toward) { const q = pointPlace(a.toward, id); if (q && dot(sub(q, pl.centre), n) < 0) flip = !flip; }
          if (flip) n = mul(n, -1);
          R.plane = {c: pl.centre, n, r: size > 0 ? size : pl.radius + 1.5, rms: pl.rms};
          R.thickness = a.thickness != null ? +a.thickness : 0.5;
          return R;
        }
        case 'distance': return distance(a, R);
        case 'angle': return angleOf(a, R);
        case 'dihedral': {
          const p = ['a', 'b', 'c', 'd'].map(k => pointPlace(a[k], id)); if (p.some(x => !x)) return null;
          R.value = Gm.dihedral(...p); R.unit = '°';
          R.text = `${fmt(R.value)}°`;
          R.draw = {segs: [[p[0], p[1]], [p[1], p[2]], [p[2], p[3]]], labels: [{at: mul(add(p[1], p[2]), 0.5), text: R.text, color: R.color}]};
          return R;
        }
      }
      warnings.push(`${id}: unknown kind ${a.kind}`); return null;
    }
    function distance(a, R) {
      const A = place(a.a, a.id), B = place(a.b, a.id); if (!A || !B) return null;
      const foot = (p, L) => add(L.p, mul(L.u, dot(sub(p, L.p), L.u)));
      let seg, d, extra = null;
      const t = A.type + '-' + B.type;
      if (t === 'point-point') { seg = [A.p, B.p]; d = norm(sub(A.p, B.p)); }
      else if (t === 'point-line' || t === 'line-point') { const [P, L] = A.type === 'point' ? [A, B] : [B, A]; const f = foot(P.p, L); seg = [P.p, f]; d = norm(sub(P.p, f)); }
      else if (t === 'line-line') { const c = Gm.closestApproach(A.p, A.u, B.p, B.u); seg = [c.pa, c.pb]; d = c.distance; extra = {parallel: c.parallel}; }
      else {                                          // a plane with a point, a line (its centre) or a plane (its centre)
        const [Q, Pl] = B.type === 'plane' ? [A, B] : [B, A];
        const s = dot(sub(Q.p, Pl.p), Pl.n); seg = [Q.p, sub(Q.p, mul(Pl.n, s))]; d = Math.abs(s); extra = {signed: s};
      }
      R.value = d; R.unit = 'Å'; R.text = `${fmt(d, d < 10 ? 2 : 1)} Å`; R.extra = extra;
      R.draw = {segs: [seg], labels: [{at: mul(add(seg[0], seg[1]), 0.5), text: R.text, color: R.color}]};
      return R;
    }
    function angleOf(a, R) {
      const id = a.id;
      if (a.c) {                                      // three places: the angle at b
        const p = ['a', 'b', 'c'].map(k => pointPlace(a[k], id)); if (p.some(x => !x)) return null;
        R.value = Gm.angle(p[0], p[1], p[2]); R.unit = '°'; R.text = `${fmt(R.value)}°`;
        const u = sub(p[0], p[1]), w = sub(p[2], p[1]), r = Math.min(6, 0.35 * Math.min(norm(u), norm(w)));
        const arc = Gm.arc(p[1], u, w, r);
        R.draw = {segs: [[p[1], p[0]], [p[1], p[2]]], arcs: [arc], labels: [{at: arc[Math.floor(arc.length / 2)], text: R.text, color: R.color}]};
        return R;
      }
      const A = place(a.a, id), B = place(a.b, id); if (!A || !B) return null;
      const dirOf = X => (X.type === 'line' ? X.u : X.type === 'plane' ? X.n : null);
      if (!dirOf(A) || !dirOf(B)) { warnings.push(`${id}: an angle of two needs axes or planes (three places: the angle at the second)`); return null; }
      const len = X => (X.type === 'line' ? Math.max(4, X.hi - X.lo) : Math.max(4, 2 * X.r));
      const r = Math.max(3, Math.min(12, 0.25 * Math.min(len(A), len(B))));
      if (A.type === 'line' && B.type === 'line') {
        // the value: the lines' angle and how far apart they pass (closest approach of the infinite lines); drawn where
        // the two axes as drawn come closest (the lines' closest points may lie far past the drawn rods)
        const c = Gm.closestApproach(A.p, A.u, B.p, B.u), end = (X, k) => add(X.p, mul(X.u, k ? X.hi : X.lo));
        const s2 = Gm.segmentClosest(end(A, 0), end(A, 1), end(B, 0), end(B, 1)), mid = mul(add(s2.pa, s2.pb), 0.5);
        R.value = Gm.lineAngle(A.u, B.u); R.unit = '°'; R.extra = {crossing: c.distance, parallel: c.parallel};
        R.text = `${fmt(R.value)}° · ${fmt(c.distance)} Å apart`;
        const arc = Gm.arc(mid, A.u, B.u, r);
        R.draw = {segs: [[s2.pa, s2.pb], [mid, add(mid, mul(A.u, r * 1.3))], [mid, add(mid, mul(B.u, r * 1.3))]], arcs: [arc],
          labels: [{at: arc[Math.floor(arc.length / 2)], text: R.text, color: R.color}]};
        return R;
      }
      if (A.type === 'plane' && B.type === 'plane') {
        R.value = Gm.lineAngle(A.n, B.n); R.unit = '°'; R.text = `${fmt(R.value)}°`;
        const mid = mul(add(A.p, B.p), 0.5), arc = Gm.arc(mid, A.n, B.n, r);
        R.draw = {segs: [[mid, add(mid, mul(A.n, r * 1.3))], [mid, add(mid, mul(B.n, r * 1.3))]], arcs: [arc], labels: [{at: arc[Math.floor(arc.length / 2)], text: R.text, color: R.color}]};
        return R;
      }
      const [L, Pl] = A.type === 'line' ? [A, B] : [B, A];
      R.value = Gm.linePlaneAngle(L.u, Pl.n); R.unit = '°'; R.text = `${fmt(R.value)}°`;
      // where the line meets the plane (parallel: the line's centre), the arc from the line to its shadow on the plane
      const den = dot(L.u, Pl.n), s = Math.abs(den) > 1e-6 ? dot(sub(Pl.p, L.p), Pl.n) / den : 0, X0 = add(L.p, mul(L.u, s));
      let u = L.u; if (dot(u, Pl.n) < 0) u = mul(u, -1);
      let w = sub(u, mul(Pl.n, dot(u, Pl.n))); if (!(norm(w) > 1e-6)) w = Gm.basis(Pl.n)[0];
      const arc = Gm.arc(X0, w, u, r);
      R.draw = {segs: [[X0, add(X0, mul(unit(w), r * 1.3))]], arcs: [arc], labels: [{at: arc[Math.floor(arc.length / 2)], text: R.text, color: R.color}]};
      return R;
    }
    for (const a of list) if (a && a.id) get(a.id);
    const values = [];
    for (const a of list) {
      const R = byId.get(a.id); if (!R || !MEASURES.includes(a.kind)) continue;
      values.push({id: a.id, kind: a.kind, of: describe(a), value: R.value, unit: R.unit, text: R.text, extra: R.extra || null});
    }
    return {byId, values, warnings};
  }
  // a place as text: the selection, the atom, the annotation or the point
  function placeText(P) {
    if (!P) return '?';
    if (P.ref) return P.ref;
    if (P.atom) return P.atom;
    if (Array.isArray(P.xyz)) return P.xyz.map(x => +(+x).toFixed(1)).join(',');
    if (P.select != null) return (P.select || 'all') + (P.atoms && P.atoms !== 'all' ? ` (${P.atoms})` : '');
    return '?';
  }
  function describe(a) {
    switch (a.kind) {
      case 'marker': case 'centroid': case 'pointer': return placeText(a.at) + (a.text ? ` "${a.text}"` : '');
      case 'dots': return Array.isArray(a.points) ? `${a.points.length} points` : `${a.select || 'all'} (${a.atoms || 'ca'})`;
      case 'arrow': return `${placeText(a.from)} → ${placeText(a.to)}`;
      case 'axis': case 'plane': return `${a.select || 'all'}${a.atoms === 'all' ? ' (all atoms)' : ''}`;
      default: return ['a', 'b', 'c', 'd'].filter(k => a[k]).map(k => placeText(a[k])).join(' – ');
    }
  }

  // ------------------------------------------------------------------ shapes (triangles in the trace's voxels)
  function mesh(res, env) {
    const T = env && env.T; if (!T || !res) return null;
    const ap = T.apix || 1, o = T.origin || [0, 0, 0], mk = Gm.Mesh();
    for (const R of res.byId.values()) {
      if (!R || !R.visible || MEASURES.includes(R.kind)) continue;
      const c = hexRgb(R.color);
      switch (R.kind) {
        case 'marker': case 'centroid': mk.sphere(R.point, R.radius, c, 2); break;
        case 'dots': { const det = R.points.length > 2000 ? 0 : R.points.length > 200 ? 1 : 2; for (const p of R.points) mk.sphere(p, R.radius, c, det); break; }
        case 'arrow': case 'pointer': mk.arrow(R.from, R.to, R.radius, R.head, Math.max(R.radius * 2.6, 0.8), c); break;
        case 'axis': {
          const L = R.line, a = add(L.c, mul(L.u, L.lo)), b = add(L.c, mul(L.u, L.hi));
          if (R.style === 'arrow') mk.arrow(a, b, R.radius, Math.max(3, 3.5 * R.radius), 2.2 * R.radius, c); else mk.cylinder(a, b, R.radius, c, true, 24);
          break;
        }
        case 'plane': mk.disc(R.plane.c, R.plane.n, R.plane.r, R.thickness, c, 64); break;
      }
    }
    if (!mk.triangles) return null;
    const m = mk.arrays(o, ap);
    m.res = new Float32Array(m.n).fill(-1);          // (no residue: a click on a shape picks nothing)
    return m;
  }

  // the places a framing should hold (Å): the shapes' ends and the measurements' labels
  function extent(res) {
    const out = [];
    if (!res) return out;
    for (const R of res.byId.values()) {
      if (!R || !R.visible) continue;
      if (R.point) out.push(R.point);
      if (R.from) out.push(R.from, R.to);
      if (R.line) out.push(add(R.line.c, mul(R.line.u, R.line.lo)), add(R.line.c, mul(R.line.u, R.line.hi)));
      if (R.plane) for (const v of Gm.basis(R.plane.n)) out.push(add(R.plane.c, mul(v, R.plane.r)), sub(R.plane.c, mul(v, R.plane.r)));
      if (Array.isArray(R.points)) { const k = Math.max(1, Math.floor(R.points.length / 200)); for (let i = 0; i < R.points.length; i += k) out.push(R.points[i]); }
      if (R.draw) for (const L of R.draw.labels || []) out.push(L.at);
    }
    return out;
  }

  // ------------------------------------------------------------------ measurements and pointer labels over the view
  // project(p in Å) -> {x, y, front} in the canvas's pixels; scale: the export's pixels per CSS pixel
  function paint(g, res, project, scale = 1, W = Infinity, H = Infinity) {
    if (!res) return 0;
    let k = 0;
    const pills = [];
    g.save();
    g.lineCap = 'round';
    for (const R of res.byId.values()) {
      if (!R || !R.visible || !R.draw) continue;
      const D = R.draw;
      g.strokeStyle = R.color; g.lineWidth = 1.6 * scale; g.setLineDash([5 * scale, 4 * scale]);
      for (const [p, q] of D.segs || []) {
        const P = project(p), Q = project(q); if (!P.front || !Q.front) continue;
        g.beginPath(); g.moveTo(P.x, P.y); g.lineTo(Q.x, Q.y); g.stroke(); k++;
      }
      g.setLineDash([]); g.lineWidth = 2 * scale;
      for (const arc of D.arcs || []) {
        const S = arc.map(project); if (S.some(s => !s.front)) continue;
        g.beginPath(); S.forEach((s, i) => (i ? g.lineTo(s.x, s.y) : g.moveTo(s.x, s.y))); g.stroke(); k++;
      }
      for (const L of D.labels || []) { const P = project(L.at); if (P.front) pills.push({x: P.x, y: P.y, z: P.z, t: L.text, col: L.color, tail: !!L.tail}); }
    }
    // the values: dark pills (as the distances'), nearest first; one that would cover an earlier one moves down
    g.font = `600 ${Math.round(11 * scale)}px system-ui, sans-serif`; g.textBaseline = 'middle';
    pills.sort((a, b) => a.z - b.z);
    const boxes = [], h = 15 * scale;
    for (const L of pills) {
      const w = g.measureText(L.t).width + 8 * scale;
      let x = L.tail ? L.x - w / 2 : L.x + 6 * scale, y = L.tail ? L.y - h - 4 * scale : L.y - h / 2;
      if (x + w > W - 2 * scale) x = L.tail ? W - 2 * scale - w : L.x - 6 * scale - w;     // (kept inside the picture)
      x = Math.max(2 * scale, x); y = Math.max(2 * scale, Math.min(y, H - h - 2 * scale));
      for (let n = 0; n < 6 && boxes.some(b => x < b.x + b.w && b.x < x + w && y < b.y + b.h && b.y < y + h); n++) y += h + 2 * scale;
      boxes.push({x, y, w, h});
      // (a dark colour on a light pill, a light one on a dark pill: the text stays readable on any background)
      const [r0, g0, b0] = hexRgb(L.col), light = (0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0) / 255 < 0.5;
      g.fillStyle = light ? 'rgba(255,255,255,0.88)' : 'rgba(0,0,0,0.6)'; g.fillRect(x, y, w, h);
      if (light) { g.strokeStyle = 'rgba(0,0,0,0.25)'; g.lineWidth = scale; g.strokeRect(x + 0.5 * scale, y + 0.5 * scale, w - scale, h - scale); }
      g.fillStyle = L.col; g.fillText(L.t, x + 4 * scale, y + h / 2); k++;
    }
    g.restore();
    return k;
  }

  // ------------------------------------------------------------------ the commands (studiocmd.extend)
  function commands(lib) {
    const {parseSpec, toSelect, toAtom, colourOf, num, truthy, options, unknown, selText, isSpec} = lib;
    const COMMANDS = {
      marker: ['marker <spec | x,y,z | id> [radius r] [color c] [name id]', 'A sphere at an atom (/A:161@NZ), the centre of a residue or selection (/A:161, /H,L), an annotation, or a point in Å (10,20,30).'],
      dots: ['dots <spec> [atoms ca | residue | all] [radius r] [color c] [name id]', 'Spheres of one size at many places: each selected residue\'s C-alpha (ca, the default), each residue\'s centre, or every atom (dots glycosites, dots :ASN atoms residue).'],
      arrow: ['arrow <from> <to> [radius r] [head h] [color c] [text "words"] [name id]', 'An arrow between two places (atoms, centres of selections, annotations, points x,y,z); radius: the shaft\'s, head: the head\'s length (Å); text: a label at its tail.'],
      pointer: ['pointer <spec> text "words" [length l] [radius r] [color c] [name id]', 'A label with an arrow to an atom or the centre of a selection, l Å away (12 by default), outward from the scene\'s centre.'],
      define: ['define axis | plane | centroid <spec> [atoms ca | all] [style rod | arrow] [radius r] [extend e] [thickness t] [toward spec] [reverse true] [color c] [name id]',
        'The principal axis of a selection through its centre (least squares through its C-alpha atoms, or all atoms; drawn over its extent + e Å, as a rod or an arrow pointing N to C, toward a place, or reversed), its least-squares plane as a disc (radius 0: fitted), or its centre (a point other objects refer to).'],
      measure: ['measure distance A B | measure angle A B C | measure angle axis1 axis2 | measure angle axis1 plane1 | measure dihedral A B C D [color c] [name id]',
        'Measure between atoms, centres of selections and annotations: distance (an atom or centre to another, to a plane or an axis; two axes: their closest approach), angle (at B; two axes: their angle and how far apart they pass; an axis and a plane; two planes), dihedral (about B - C). Drawn in the view; values in the Labels panel (CSV).'],
      annotation: ['annotation list | annotation delete <id | all> | annotation <id> show | hide [color c] [radius r] [length l] [text "words"]', 'List, change or remove markers, dots, arrows, pointers, axes, planes, centroids and measurements.'],
    };
    const ALIASES = {'~annotation': 'annotation_delete', '~measure': 'measure_delete', '~define': 'define_delete', markers: 'marker'};
    const list = sp => (sp.annotations || []);
    const ids = sp => new Set(list(sp).map(a => a.id));
    function newId(sp, kind, asked) {
      const have = ids(sp);
      if (asked != null) {
        const nm = String(asked);
        if (!ID.test(nm)) throw new Error(`name ${nm}: letters, digits and _ (a letter first, at most 16)`);
        if (have.has(nm)) throw new Error(`name ${nm}: already taken (annotation delete ${nm} first)`);
        if (isSpec(nm) || KINDS.includes(nm.toLowerCase()) || /^(all|sel)$/i.test(nm)) throw new Error(`name ${nm}: that word means something else here`);
        return nm;
      }
      for (let k = 1; ; k++) if (!have.has(PREFIX[kind] + k)) return PREFIX[kind] + k;
    }
    // a word -> a place: x,y,z (Å) | an annotation's id | one atom (/A:161@NZ) | a selection's centre
    function placeOf(word, ctx, sp, atomsMode) {
      const w = String(word || '');
      if (/^-?[\d.]+(?:e-?\d+)?,-?[\d.]+(?:e-?\d+)?,-?[\d.]+(?:e-?\d+)?$/i.test(w)) {
        const xyz = w.split(',').map(Number); if (xyz.some(x => !isFinite(x) || Math.abs(x) > 1e6)) throw new Error(`'${w}': a point is x,y,z in Å`);
        return {xyz};
      }
      if (ids(sp).has(w)) return {ref: w};
      if (!isSpec(w)) throw new Error(`'${w}' is not an atom specification (/A:161@NZ, /H,L), an annotation (${[...ids(sp)].join(', ') || 'none yet'}) or a point x,y,z`);
      const p = parseSpec(w);
      if (p.atoms && p.atoms.length === 1 && p.chains && p.chains.length === 1 && p.residues && p.residues.length === 1) return {atom: toAtom(w)};
      const s = selText(p, ctx) || 'all';
      return atomsMode ? {select: s, atoms: atomsMode} : {select: s};
    }
    const colour = (v, ctx) => { const c = colourOf(v, ctx); if (!c) throw new Error(`color: '${v}' is not a colour`); return c; };
    const add1 = (ctx, a, msg) => ctx.change(sp => {
      sp.annotations = list(sp).concat([a]);
      if (sp.annotations.length > MAX) throw new Error(`at most ${MAX} annotations in a scene`);
      return msg;
    }, a.kind).then(async m => {                    // (the page's value, once drawn: studio.js annotValue)
      if (MEASURES.includes(a.kind) && ctx.annotValue) { const v = await ctx.annotValue(a.id); if (v) return `${m}: ${v}`; }
      return m;
    });
    async function run(cmd, args, ctx) {
      const sp = ctx.spec();
      if (cmd === 'annotation_delete' || cmd === 'measure_delete' || cmd === 'define_delete') { cmd = 'annotation'; args = ['delete'].concat(args.length ? args : ['all']); }
      switch (cmd) {
        case 'marker': {
          const [opt, rest] = options(args, ['radius', 'color', 'name', 'position'], cmd);
          const where = opt.position != null ? [opt.position] : rest;
          if (where.length !== 1) throw new Error('marker: one place - an atom (/A:161@NZ), a selection (/A:161), an annotation or x,y,z (marker /A:161 radius 2)');
          const a = {id: newId(sp, 'marker', opt.name), kind: 'marker', at: placeOf(where[0], ctx, sp)};
          if (opt.radius != null) a.radius = num(opt.radius, 'radius', 0.1, 50);
          if (opt.color != null) a.color = colour(opt.color, ctx);
          return add1(ctx, a, `marker ${a.id} at ${placeText(a.at)}`);
        }
        case 'dots': {
          const [opt, rest] = options(args, ['atoms', 'radius', 'color', 'name'], cmd);
          if (rest.length !== 1) throw new Error('dots: one selection (dots glycosites, dots /A atoms ca)');
          const P = placeOf(rest[0], ctx, sp);
          if (!P.select && !P.atom) throw new Error('dots: a selection (an atom: use marker)');
          const at = opt.atoms != null ? String(opt.atoms).toLowerCase() : 'ca';
          if (!['ca', 'residue', 'all'].includes(at)) throw new Error('dots atoms: ca, residue or all');
          const a = {id: newId(sp, 'dots', opt.name), kind: 'dots', select: P.select || P.atom.split(':').slice(0, 2).join(':'), atoms: at};
          if (opt.radius != null) a.radius = num(opt.radius, 'radius', 0.1, 20);
          if (opt.color != null) a.color = colour(opt.color, ctx);
          return add1(ctx, a, `dots ${a.id} on ${a.select} (${at})`);
        }
        case 'arrow': {
          const [opt, rest] = options(args, ['radius', 'head', 'color', 'text', 'name', 'start', 'end'], cmd);
          const ends = opt.start != null || opt.end != null ? [opt.start, opt.end] : rest;
          if (ends.length !== 2 || ends.some(x => x == null)) throw new Error('arrow: two places, from and to (arrow /H,L /A, arrow c1 c2, arrow 0,0,0 10,0,0)');
          const a = {id: newId(sp, 'arrow', opt.name), kind: 'arrow', from: placeOf(ends[0], ctx, sp), to: placeOf(ends[1], ctx, sp)};
          if (opt.radius != null) a.radius = num(opt.radius, 'radius', 0.05, 10);
          if (opt.head != null) a.head = num(opt.head, 'head', 0, 50);
          if (opt.color != null) a.color = colour(opt.color, ctx);
          if (opt.text != null) a.text = String(opt.text).slice(0, 80);
          return add1(ctx, a, `arrow ${a.id}: ${placeText(a.from)} → ${placeText(a.to)}`);
        }
        case 'pointer': {
          const [opt, rest] = options(args, ['text', 'length', 'radius', 'color', 'name'], cmd);
          if (rest.length !== 1 || opt.text == null) throw new Error('pointer: a place and its text (pointer /A:161 text "K161")');
          const a = {id: newId(sp, 'pointer', opt.name), kind: 'pointer', at: placeOf(rest[0], ctx, sp), text: String(opt.text).slice(0, 80)};
          if (opt.length != null) a.length = num(opt.length, 'length', 1, 500);
          if (opt.radius != null) a.radius = num(opt.radius, 'radius', 0.05, 10);
          if (opt.color != null) a.color = colour(opt.color, ctx);
          return add1(ctx, a, `pointer ${a.id} to ${placeText(a.at)}`);
        }
        case 'define': {
          const what = String(args[0] || '').toLowerCase();
          if (!['axis', 'plane', 'centroid', 'center', 'centre'].includes(what)) throw new Error('define: axis, plane or centroid (define axis /H,L)');
          const kind = what === 'axis' || what === 'plane' ? what : 'centroid';
          const [opt, rest] = options(args.slice(1), ['atoms', 'style', 'radius', 'extend', 'thickness', 'toward', 'reverse', 'color', 'name', 'massWeighting'], cmd);
          if (opt.massWeighting != null) throw new Error('define: massWeighting is not available (every atom counts the same)');
          if (rest.length > 1) unknown(cmd, rest.slice(1));
          const P = placeOf(rest[0] || 'sel', ctx, sp);
          const at = opt.atoms != null ? String(opt.atoms).toLowerCase() : (kind === 'centroid' ? 'all' : 'ca');
          if (!['ca', 'all'].includes(at)) throw new Error(`define ${kind} atoms: ca or all`);
          const a = {id: newId(sp, kind, opt.name), kind};
          if (kind === 'centroid') a.at = P.ref || P.atom || P.xyz ? P : Object.assign({}, P, at !== 'all' ? {atoms: at} : {});
          else {
            if (!P.select) throw new Error(`define ${kind}: a selection (define ${kind} /H,L), not ${placeText(P)}`);
            a.select = P.select; if (at !== 'ca') a.atoms = at;
          }
          if (opt.style != null) { const s = String(opt.style).toLowerCase(); if (kind !== 'axis' || !['rod', 'arrow'].includes(s)) throw new Error('style: rod or arrow (axes)'); a.style = s; }
          if (opt.radius != null) a.radius = num(opt.radius, 'radius', kind === 'plane' ? 0 : 0.05, kind === 'plane' ? 500 : 20);
          if (opt.extend != null) { if (kind !== 'axis') throw new Error('extend: for axes'); a.extend = num(opt.extend, 'extend', -100, 500); }
          if (opt.thickness != null) { if (kind !== 'plane') throw new Error('thickness: for planes'); a.thickness = num(opt.thickness, 'thickness', 0.05, 10); }
          if (opt.toward != null) { if (kind === 'centroid') throw new Error('toward: for axes and planes'); a.toward = placeOf(opt.toward, ctx, sp); }
          if (opt.reverse != null) { if (kind === 'centroid') throw new Error('reverse: for axes and planes'); if (truthy(opt.reverse, 'reverse')) a.reverse = true; }
          if (opt.color != null) a.color = colour(opt.color, ctx);
          return add1(ctx, a, `${kind} ${a.id} of ${a.select || placeText(a.at)}`);
        }
        case 'measure': {
          const what = String(args[0] || '').toLowerCase();
          const [opt, rest] = options(args.slice(1), ['color', 'name'], cmd);
          const need = {distance: [2], angle: [2, 3], dihedral: [4], torsion: [4]}[what];
          if (!need) throw new Error('measure: distance, angle or dihedral (measure angle axis1 axis2)');
          const kind = what === 'torsion' ? 'dihedral' : what;
          if (!need.includes(rest.length)) throw new Error(`measure ${what}: ${need.join(' or ')} places (${COMMANDS.measure[0]})`);
          const a = {id: newId(sp, kind, opt.name), kind};
          rest.forEach((w, i) => { a['abcd'[i]] = placeOf(w, ctx, sp); });
          if (kind === 'angle' && rest.length === 2) {
            const K = x => (x.ref ? (list(sp).find(e => e.id === x.ref) || {}).kind : null);
            if (!['axis', 'plane'].includes(K(a.a)) || !['axis', 'plane'].includes(K(a.b)))
              throw new Error('measure angle: three places (the angle at the second), or two axes / planes (define axis first)');
          }
          if (opt.color != null) a.color = colour(opt.color, ctx);
          return add1(ctx, a, `${kind} ${a.id}: ${describe(a)}`);
        }
        case 'annotation': {
          const sub0 = String(args[0] || 'list');
          if (sub0.toLowerCase() === 'list') {
            const L = list(sp); if (!L.length) return 'no annotations (marker, dots, arrow, pointer, define, measure)';
            const vals = ctx.annotValues ? ctx.annotValues() : {};
            return L.map(a => `${a.id}: ${a.kind} ${describe(a)}${vals[a.id] ? ' = ' + vals[a.id] : ''}${a.visible === false ? ' (hidden)' : ''}`).join(' · ');
          }
          if (sub0.toLowerCase() === 'delete') {
            const w = args.slice(1);
            if (!w.length) throw new Error('annotation delete: an id or all');
            return ctx.change(s => {
              if (w.length === 1 && w[0].toLowerCase() === 'all') { const k = list(s).length; s.annotations = []; return `${k} annotation${k === 1 ? '' : 's'} removed`; }
              const have = ids(s); for (const x of w) if (!have.has(x)) throw new Error(`annotation delete: no ${x} (${[...have].join(', ') || 'none'})`);
              // (what refers to a removed annotation goes with it: a measurement of a deleted marker can be neither drawn nor saved)
              const gone = new Set(w), dep = [];
              for (let more = true; more;) {
                more = false;
                for (const a of list(s)) if (!gone.has(a.id) && refs(a).some(r => gone.has(r))) { gone.add(a.id); dep.push(a.id); more = true; }
              }
              s.annotations = list(s).filter(a => !gone.has(a.id));
              return `removed ${w.join(', ')}${dep.length ? ` and ${dep.join(', ')}, which referred to ${w.length > 1 ? 'them' : 'it'}` : ''}`;
            }, 'annotation');
          }
          if (!ids(sp).has(sub0)) throw new Error(`annotation: no ${sub0} (${[...ids(sp)].join(', ') || 'none yet'}): list, delete or an annotation's id`);
          const [opt, rest] = options(args.slice(1), ['color', 'radius', 'length', 'text'], cmd);
          const flags = rest.map(x => x.toLowerCase());
          for (const f of flags) if (!['show', 'hide'].includes(f)) unknown(cmd, [f], 'show, hide, color, radius, length, text');
          return ctx.change(s => {
            const a = list(s).find(e => e.id === sub0);
            if (opt.color != null) a.color = colour(opt.color, ctx);
            if (opt.radius != null) a.radius = num(opt.radius, 'radius', 0, 500);
            if (opt.length != null) a.length = num(opt.length, 'length', 1, 500);
            if (opt.text != null) a.text = String(opt.text).slice(0, 80);
            if (flags.includes('show')) delete a.visible;
            if (flags.includes('hide')) a.visible = false;
            return `${sub0} updated`;
          }, 'annotation');
        }
      }
      throw new Error(`unknown command ${cmd}`);
    }
    const WORDS = {marker: ['radius', 'color', 'name', 'position'], dots: ['atoms', 'ca', 'residue', 'all', 'radius', 'color', 'name'],
      arrow: ['radius', 'head', 'color', 'text', 'name'], pointer: ['text', 'length', 'radius', 'color', 'name'],
      define: ['axis', 'plane', 'centroid', 'atoms', 'ca', 'all', 'style', 'rod', 'arrow', 'radius', 'extend', 'thickness', 'toward', 'reverse', 'color', 'name'],
      measure: ['distance', 'angle', 'dihedral', 'color', 'name'], annotation: ['list', 'delete', 'all', 'show', 'hide', 'color', 'radius', 'length', 'text']};
    // the scene's annotation ids complete too (studiocmd complete)
    const words = (cmd, ctx) => (WORDS[cmd] || []).concat(ctx && ctx.spec ? list(ctx.spec()).map(a => a.id) : []);
    return {COMMANDS, ALIASES, run, words};
  }
  // the commands on the command line (studiocmd.extend, once): each by name with its aliases (markers), and the ~ forms
  // (~measure, ~define, ~annotation: annotation delete) as hidden commands
  function register(C) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'measure')) return;
    const m = commands(C.lib);
    for (const [name, [usage, help]] of Object.entries(m.COMMANDS))
      C.extend(name, {usage, help, run: (args, ctx) => m.run(name, args, ctx), words: ctx => m.words(name, ctx),
        aliases: Object.keys(m.ALIASES).filter(a => m.ALIASES[a] === name)});
    for (const [a, to] of Object.entries(m.ALIASES))
      if (!Object.hasOwn(m.COMMANDS, to)) C.extend(a, {hidden: true, run: (args, ctx) => m.run(to, args, ctx)});
  }
  // the annotations an annotation refers to
  function refs(a) {
    const out = [];
    for (const k of ['at', 'from', 'to', 'toward', 'a', 'b', 'c', 'd']) if (a[k] && a[k].ref) out.push(a[k].ref);
    return out;
  }

  // ------------------------------------------------------------------ the panel (studio.js: the Labels tab)
  // host: {spec(), change(fn, what), run(line) (the command line), values() -> the scene's resolve() (or null), selection()}
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const NAMES = {marker: 'marker', centroid: 'centre', dots: 'dots', arrow: 'arrow', pointer: 'pointer', axis: 'axis', plane: 'plane', distance: 'distance', angle: 'angle', dihedral: 'dihedral'};
  const SIZE_OF = {marker: ['radius', 'radius (Å)'], centroid: ['radius', 'radius (Å)'], dots: ['radius', 'radius (Å)'], arrow: ['radius', 'shaft radius (Å)'],
    pointer: ['length', 'length (Å)'], axis: ['radius', 'radius (Å)'], plane: ['radius', 'disc radius (Å; 0: fitted)']};
  function csv(values) {
    const q = s => (/[",\n]/.test(String(s)) ? `"${String(s).replace(/"/g, '""')}"` : String(s));
    const rows = [['id', 'kind', 'of', 'value', 'unit', 'crossing_A']];
    for (const v of values) rows.push([v.id, v.kind, v.of, isFinite(v.value) ? +v.value.toFixed(3) : '', v.unit || '', v.extra && v.extra.crossing != null ? +v.extra.crossing.toFixed(3) : '']);
    return rows.map(r => r.map(q).join(',')).join('\n') + '\n';
  }
  function panel(box, host) {
    if (!box) return;
    const sp = host.spec(), L = sp.annotations || [], res = host.values ? host.values() : null;
    const shapes = L.filter(a => SHAPES.includes(a.kind)), meas = L.filter(a => MEASURES.includes(a.kind));
    const val = new Map(((res && res.values) || []).map(v => [v.id, v]));
    const missing = id => !(res && res.byId && res.byId.get(id));
    const row = (a, inner) => `<div class="annrow" data-id="${esc(a.id)}"><label class="muted" title="shown"><input type="checkbox" data-av="${esc(a.id)}"${a.visible === false ? '' : ' checked'}></label>` +
      `<b title="${esc(a.id)}">${esc(a.id)}</b><span class="annof${missing(a.id) ? ' bad' : ''}" title="${esc(describe(a))}">${esc(NAMES[a.kind])} · ${esc(describe(a))}</span>${inner}` +
      `<input type="color" data-ac="${esc(a.id)}" value="${esc(a.color || COLOR[a.kind])}" aria-label="colour of ${esc(a.id)}"><button class="quiet" data-ax="${esc(a.id)}" title="remove ${esc(a.id)}" aria-label="remove ${esc(a.id)}">×</button></div>`;
    const sizeIn = a => { const [k, t] = SIZE_OF[a.kind]; const v = a[k] != null ? a[k] : SIZE[a.kind]; return `<input type="number" data-as="${esc(a.id)}" data-k="${k}" min="0" step="0.1" value="${v}" title="${esc(t)}" aria-label="${esc(t)} of ${esc(a.id)}" style="width:54px;flex:none">`; };
    box.innerHTML =
      '<h2>Markers, axes and planes</h2>' +
      '<div class="btns" id="annquick" role="group" aria-label="from the selection"><button data-q="define axis sel" title="the principal axis of the selected residues (their C-alpha atoms)">Axis of the selection</button>' +
      '<button data-q="define plane sel" title="the least-squares plane of the selected residues as a disc">Plane</button><button data-q="define centroid sel" title="the centre of the selected atoms: a point to measure from">Centre</button>' +
      '<button data-q="marker sel">Marker</button><button data-q="dots sel">Dots</button></div>' +
      `<div id="annshapes">${shapes.map(a => row(a, sizeIn(a))).join('') || '<div class="note">None yet. With the command line: <code>define axis /H,L</code>, <code>arrow c1 c2</code>, <code>pointer /A:161 text "K161"</code>, <code>dots glycosites</code>.</div>'}</div>` +
      '<h2>Measurements</h2>' +
      `<div id="annmeas">${meas.map(a => row(a, `<span class="annval" data-mv="${esc(a.id)}">${esc(val.has(a.id) ? val.get(a.id).text : '–')}</span>`)).join('') || '<div class="note">None yet: <code>measure angle axis1 axis2</code>, <code>measure distance c1 /A:161@NZ</code>, <code>measure dihedral …</code>.</div>'}</div>` +
      (meas.length ? '<div class="row"><button id="anncsv" title="the measurements as CSV (id, kind, of, value, unit)">Download CSV</button><button id="anncopy">Copy CSV</button></div>' : '');
    const act = (fn, what) => host.change(s => { const a = (s.annotations || []).find(e => e.id === what); if (a) fn(a, s); }, 'annotation');
    box.querySelectorAll('[data-q]').forEach(b => b.onclick = () => {
      if (!host.selection()) { host.status && host.status('select residues first (click, Ctrl-drag, or Select by text)', true); return; }
      host.run(b.dataset.q).catch(() => {});
    });
    // (each row's change runs its command - annotation ID show | hide | color | radius | length, annotation delete ID: the log
    // shows it; a page without a command line changes the scene as before)
    const run = (line, fn, id) => (host.run ? host.run(line).catch(() => {}) : act(fn, id));
    box.querySelectorAll('[data-av]').forEach(x => x.onchange = () => run(`annotation ${x.dataset.av} ${x.checked ? 'show' : 'hide'}`, a => { if (x.checked) delete a.visible; else a.visible = false; }, x.dataset.av));
    box.querySelectorAll('[data-ac]').forEach(x => x.onchange = () => run(`annotation ${x.dataset.ac} color ${x.value.toLowerCase()}`, a => { a.color = x.value.toLowerCase(); }, x.dataset.ac));
    box.querySelectorAll('[data-as]').forEach(x => x.onchange = () => { const v = +x.value; if (!isFinite(v) || v < 0) return; run(`annotation ${x.dataset.as} ${x.dataset.k} ${v}`, a => { a[x.dataset.k] = v; }, x.dataset.as); });
    box.querySelectorAll('[data-ax]').forEach(b => b.onclick = () => (host.run ? host.run(`annotation delete ${b.dataset.ax}`).catch(() => {}) : host.change(s => { s.annotations = (s.annotations || []).filter(a => a.id !== b.dataset.ax); }, 'annotation')));
    const text = () => csv(meas.map(a => val.get(a.id) || {id: a.id, kind: a.kind, of: describe(a), value: NaN}));
    const dl = box.querySelector('#anncsv');
    if (dl) dl.onclick = () => { const u = URL.createObjectURL(new Blob([text()], {type: 'text/csv'})), e = document.createElement('a'); e.href = u; e.download = 'measurements.csv'; document.body.appendChild(e); e.click(); e.remove(); setTimeout(() => URL.revokeObjectURL(u), 2000); };
    const cp = box.querySelector('#anncopy');
    if (cp) cp.onclick = () => { try { navigator.clipboard.writeText(text()); host.status && host.status('measurements copied as CSV'); } catch (e) { host.status && host.status('the clipboard is not available here', true); } };
  }
  return {resolve, mesh, paint, extent, commands, register, panel, csv, describe, placeText, refs, KINDS, SHAPES, MEASURES, COLOR, SIZE, ID};
});
