// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Picking by hand on the Tomogram view (a TomoHandPick job, tomohandpick.py, its routes in tomohandpick_api.py): points
// (Shift-click gives a direction: Dynamo's dipole), spheres and ellipsoids from rim clicks, filaments along a clicked
// path, surfaces from contours drawn in parallel slices; with a candidates job, its picks reviewed (circles of the
// diameter coloured by score, a click accepts / rejects one, a threshold per tomogram or for all, the next unseen
// tomogram). A side panel (the tools with their keys, the models, the selected model's spacing and in-plane angles,
// the Review, Confirm / Reopen), each model's cut with the slice in its colour, its
// particles within half the slab as dots with their direction, and the shape being drawn with its live fit
// (web/tomogeom.js: previews only - the particles always come from the server's answer).
// tomoview.js calls it in six places: create, panel html, bind, the slice overlay, a click on a slice, a key:
//   const hp = await CelerisTomoPick.create({job, type, ts, api, q, url, info, redraw, alive, reload})  -> null for other jobs
//   hp.html  hp.bind(host)  hp.draw(g, v, toScreen, slice)  hp.click(v, A, e) -> taken  hp.key(e) -> taken  hp.tools
// The tools are a state machine with no DOM, run by node in tests/test_tomopick_js.py:
//   init({job, ts, status, models}) -> state;  reduce(state, event) -> {state, request | null, handled}
// events: {type: 'key', key, shift, alt, ctrl, meta} | {type: 'tool', tool} | {type: 'click', A: [x, y, z] Å, view:
// {axis, at (Å), half (Å)}, shift, alt, hit: null | {model, point}} | {type: 'select', id} | {type: 'set', id, values} |
// {type: 'delete', id} | {type: 'models', models} | the server's answer {type: 'saved', model} | {type: 'deleted', id} |
// {type: 'failed', error}. A request is {url, body} for POST; while one is out (state.busy) edits wait for it - except
// points: a point is drawn at once and its model's save queued ({url, body, point: true, tmp}; state.pend counts those
// out), so picking does not wait for the server (100 - 300 ms a request over a VPN); a new point model has a temporary
// negative id until its first save answers (the page sends the later saves with the server's id), an answer while later
// saves of the model are still out keeps the clicks drawn (they are newer), and the other edits wait for the points.
// Reviewing a candidates job's picks (the Review panel): {type: 'candidates', candidates, seq} (the server's
// candidates of this series: uid strings - 63-bit ids lose digits as numbers -, X, score, keep0, state 1 kept / 0 left
// by the threshold / -1 rejected, edits {th, off, on, seen}; an answer to a request older than the last one is
// ignored), a click with hit {cand: i} (Select or Point tool) toggles it accepted <-> rejected, {type: 'threshold',
// value, all} sets this tomogram's threshold (all: every tomogram's, their own cleared). Both are drawn at once and
// sent as {url, body, seq} without waiting (state.busy is for the shapes only).
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisTomoPick = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const BASE = '/api/project/tomo/handpick';
  const TOOLS = {p: 'point', s: 'sphere', e: 'ellipsoid', f: 'filament', m: 'surface'};
  const KEYS = {point: 'P', sphere: 'S', ellipsoid: 'E', filament: 'F', surface: 'M', select: 'Esc'};
  const NAMES = {point: 'Point', sphere: 'Sphere', ellipsoid: 'Ellipsoid', filament: 'Filament', surface: 'Surface', select: 'Select'};
  const DRAWN = ['sphere', 'ellipsoid', 'filament'];                  // shapes from clicks in any slices
  const MIN = {sphere: 4, ellipsoid: 6, filament: 2};
  const NEED = {sphere: 'a sphere needs at least 4 rim points (more fit better)',
    ellipsoid: 'an ellipsoid needs at least 6 rim points (9 for a turned one)',
    filament: 'a filament needs at least 2 points along its path'};
  const HELP = {
    point: 'click: a point · click on a point: remove it · Shift-click: the direction of the last point (Shift-click a point first to choose another one)',
    sphere: 'click points on the rim in any slices (the fit is drawn from 4 on) · Enter: save · Backspace: the last click again',
    ellipsoid: 'click points on the rim in any slices (the fit from 6 on, 9 for a turned one) · Enter: save · Backspace: the last click again',
    filament: 'click along the filament in any slices · Enter: save · Backspace: the last click again',
    surface: 'click the contour in this slice · C: close it · move to another slice (wheel) and draw the next · Alt-click: the side the particles sit on · Enter: save',
    select: 'click a shape: select it · Delete: remove it · with a shape selected, its tool key (S, E, F, M) edits its clicks'};
  const KEEP = ['id', 'key', 'kind', 'ts', 'clicks', 'dir', 'side', 'spacing_a', 'inplane', 'angle_deg', 'twist_deg', 'contours', 'source', 'rejected', 'accepted'];
  const SETTABLE = ['spacing_a', 'inplane', 'angle_deg', 'twist_deg', 'rejected', 'accepted'];
  const AXN = {x: 0, y: 1, z: 2}, VIEW = {z: 'XY', y: 'XZ', x: 'YZ'}, EPS = 0.01;
  const PAL = ['#3CCFE0', '#F2B33D', '#E5484D', '#3FB37F', '#9D7AE5', '#EC835A', '#5B8DEF', '#D16BA5', '#8BC34A', '#C0A16B'];

  // the save queues of the pages open per job + series (create waits for an earlier one's: QUEUES), new models' keys
  const QUEUES = new Map(), DRAIN_MS = 8000, HOLD_MS = 60000;   // (HOLD_MS: a held page freed this late at most)
  const newKeyBase = () => { try { return 'p' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8); } catch (e) { return ''; } };
  // ------------------------------------------------------------------ the tools (pure)
  const pt3 = p => [0, 1, 2].map(k => +p[k]);
  const strip = m => { const o = Object.assign({}, m); delete o.samples; return o; };
  function init(o) {
    o = o || {};
    return {job: o.job, ts: o.ts, status: o.status || 'waiting', readonly: (o.status || 'waiting') !== 'waiting',
      tool: 'select', models: (o.models || []).map(strip), sel: null, clicks: [], contours: [], cur: null, side: null,
      edit: null, pointId: null, armed: null, last: null, busy: false, error: null, cand: null, cseq: 0, pend: 0, tmp: 0,
      kbase: o.kbase || ''};             // (kbase: this page's prefix of new models' keys - the server makes a key's model once)
  }
  const next = (s, o) => Object.assign({}, s, {error: null}, o || {});
  const res = (state, request = null, handled = true) => ({state, request, handled});
  const byId = (s, id) => s.models.find(m => m.id === id) || null;
  const cleared = {clicks: [], contours: [], cur: null, side: null, edit: null, armed: null, last: null};
  function modelReq(s, m) {
    const model = {};
    for (const k of KEEP) if (m[k] !== undefined) model[k] = m[k];
    return {url: BASE + '/model', body: {job: s.job, model}};
  }
  const delReq = (s, id) => ({url: BASE + '/model/delete', body: {job: s.job, id}});
  const send = (s, req, o) => res(next(s, Object.assign({busy: true}, o || {})), req);
  const saving = s => s.busy || s.pend > 0;
  // a point model's save: drawn now (the model replaced in state.models), the request queued behind any still out
  function sendPoint(s, m, o) {
    let id = m.id, tmp = s.tmp;
    let key = m.key;
    if (id == null) { tmp = s.tmp - 1; id = tmp; if (s.kbase && !key) key = `${s.kbase}.${-tmp}`; }   // (a new model: a temporary id until the server gives one)
    const model = Object.assign({}, m, {id}, key ? {key} : {}), req = modelReq(s, model);
    req.point = true;
    if (id < 0) { delete req.body.model.id; req.tmp = id; }
    const models = s.models.filter(x => x.id !== id).concat([model]).sort((a, b) => a.id - b.id);
    return res(next(s, Object.assign({models, pend: s.pend + 1, tmp, pointId: id}, o || {})), req);
  }
  const refuse = (s, error, handled = true) => res(Object.assign({}, s, {error}), null, handled);
  const SAVING = 'saving the last change: a moment';
  const HELD = 'an earlier change to this tomogram is still being saved (a slow or dropped connection): changes wait for it (at most a minute), then the shapes are read again · reload the page to edit now';
  const RO = s => s.held ? HELD : `this job is ${s.status}: open it again (Reopen) to change its shapes`;
  const lastPointModel = s => { const p = s.models.filter(m => m.kind === 'point' && m.ts === s.ts); return p.length ? p[p.length - 1].id : null; };

  // ------------------------------------------------------------------ reviewing candidates (pure)
  const counted = st => ({accepted: st.filter(x => x === 1).length, rejected: st.filter(x => x === -1).length, candidate: st.filter(x => x === 0).length});
  // each candidate's state from the threshold (null: the input's own keep) and the hand decisions by uid
  function candStates(c, th) {
    const off = new Set(c.edits.off), on = new Set(c.edits.on);
    return c.uid.map((u, i) => off.has(u) ? -1 : on.has(u) ? 1 : th == null ? (c.keep0[i] ? 1 : 0) : (c.score[i] != null && c.score[i] >= th ? 1 : 0));
  }
  // (spheres: their states come with the server's answer - a sphere's hand decision is on its model)
  const withStates = (c, o) => { const d = Object.assign({}, c, o); if (d.kind === 'spheres') return d; d.state = candStates(d, d.threshold); d.counts = counted(d.state); return d; };
  function toggleCand(s, i) {
    const c = s.cand, u = c.uid[i];
    if (u == null) return refuse(s, 'no such candidate');
    const to = c.state[i] === 1 ? 'off' : 'on', other = to === 'off' ? 'on' : 'off';
    const edits = Object.assign({}, c.edits, {[other]: c.edits[other].filter(x => x !== u), [to]: c.edits[to].filter(x => x !== u).concat([u])});
    const seq = s.cseq + 1;
    return res(next(s, {cand: withStates(c, {edits}), cseq: seq}), {url: BASE + '/edit', body: {job: s.job, ts: s.ts, edit: {[to]: [u]}}, seq});
  }
  function setThreshold(s, value, all) {
    if (s.readonly) return refuse(s, RO(s));
    if (!s.cand) return refuse(s, 'no candidates to threshold');
    const v = value == null || value === '' || !isFinite(+value) ? null : +value, seq = s.cseq + 1;
    const edits = all ? Object.assign({}, s.cand.edits, {th: null}) : Object.assign({}, s.cand.edits, {th: v});
    const cand = withStates(s.cand, {edits, th: all ? null : v, threshold: v, threshold_all: all ? v : s.cand.threshold_all});
    const body = all ? {job: s.job, threshold: v, clear: true} : {job: s.job, ts: s.ts, threshold: v, clear: false};
    return res(next(s, {cand, cseq: seq}), {url: BASE + '/threshold', body, seq});
  }

  function setTool(s, tool) {
    if (!(tool in KEYS)) return res(s, null, false);
    if (s.readonly && tool !== 'select') return refuse(next(s, {tool: 'select'}), RO(s));
    if (tool === s.tool) {
      if (tool === 'select' && s.sel != null) return res(next(s, {sel: null}));
      return res(next(s));
    }
    const o = Object.assign({tool}, cleared);
    const m = s.sel != null ? byId(s, s.sel) : null;
    if (m && m.kind === tool && tool !== 'point') {             // the selected shape's clicks taken up again
      Object.assign(o, {edit: m.id, clicks: (m.clicks || []).map(pt3), side: m.side ? pt3(m.side) : null,
        contours: (m.contours || []).map(c => Object.assign({}, c, {pts: c.pts.map(pt3)}))});
    }
    if (tool === 'point') o.pointId = m && m.kind === 'point' ? m.id : lastPointModel(s);
    return res(next(s, o));
  }

  function save(s) {
    if (saving(s)) return refuse(s, SAVING);
    const base = s.edit != null ? byId(s, s.edit) : null;
    if (DRAWN.includes(s.tool)) {
      if (s.clicks.length < MIN[s.tool]) return refuse(s, NEED[s.tool]);
      return send(s, modelReq(s, Object.assign({}, base || {kind: s.tool, ts: s.ts}, {clicks: s.clicks})));
    }
    if (s.tool === 'surface') {
      const contours = s.contours.slice();
      if (s.cur && s.cur.pts.length >= 2) contours.push(ended(s.cur, contours));
      if (contours.length < 2) return refuse(s, 'a surface needs contours in at least 2 slices: move to another slice (the wheel) and draw the next one');
      if (!s.side) return refuse(s, 'click the side the particles sit on (Alt-click) before saving the surface');
      return send(s, modelReq(s, Object.assign({}, base || {kind: 'surface', ts: s.ts}, {contours, side: s.side})), {contours, cur: null});
    }
    return res(s, null, false);
  }
  // a contour ended by moving the slice or saving: closed when every contour before it was closed (one model's are all
  // open or all closed)
  const ended = (cur, before) => Object.assign({}, cur, {closed: before.length > 0 && before.every(c => c.closed)});

  function clickPoint(s, A, e) {
    const hit = e.hit && e.hit.point != null && byId(s, e.hit.model) && byId(s, e.hit.model).kind === 'point' ? e.hit : null;
    const pm = s.pointId != null ? byId(s, s.pointId) : null;
    if (e.shift && hit) return res(next(s, {armed: {model: hit.model, point: hit.point}}));
    if (e.shift) {
      const a = s.armed || (pm && s.last ? {model: pm.id, point: s.last.point} : null);
      const m = a && byId(s, a.model);
      if (!m || a.point >= m.clicks.length) return refuse(s, 'click a point first: a Shift-click then gives its direction');
      const dir = (m.dir || m.clicks.map(() => null)).slice();
      dir[a.point] = A;
      return sendPoint(s, Object.assign({}, m, {dir}), {armed: null, last: {point: a.point}});
    }
    if (hit) {
      const m = byId(s, hit.model);
      if (m.clicks.length <= 1) return s.pend > 0 ? refuse(s, SAVING) : send(s, delReq(s, m.id), {armed: null, last: null});
      const keep = (_, k) => k !== hit.point;
      return sendPoint(s, Object.assign({}, m, {clicks: m.clicks.filter(keep), dir: (m.dir || m.clicks.map(() => null)).filter(keep)}),
        {armed: null, last: null});
    }
    const C = pm ? pm.clicks.map(pt3) : [], D = pm ? (pm.dir || pm.clicks.map(() => null)).slice() : [];
    const m = Object.assign({}, pm || {kind: 'point', ts: s.ts}, {clicks: C.concat([A]), dir: D.concat([null])});
    return sendPoint(s, m, {armed: null, last: {point: C.length}});
  }

  function clickSurface(s, A, e) {
    if (e.alt) return res(next(s, {side: A}));
    const view = e.view || {}, axis = view.axis, at = +view.at;
    if (!(axis in AXN)) return refuse(s, 'contours are drawn in the XY, XZ or YZ slices');
    const first = s.contours[0] || s.cur;
    if (first && first.axis !== axis) {
      return refuse(s, `every contour of a surface lies in slices of one orientation: this one's are ${VIEW[first.axis]} slices, ` +
        `the click was in the ${VIEW[axis]} view (save it, or Esc, before drawing in another orientation)`);
    }
    const P = A.slice(); P[AXN[axis]] = at;
    const contours = s.contours.slice();
    let cur = s.cur, note = null;
    if (cur && Math.abs(cur.at - at) > EPS) {                   // the slice moved: that contour ends
      if (cur.pts.length >= 2) contours.push(ended(cur, contours)); else note = 'a contour of one point was left out';
      cur = null;
    }
    if (!cur) {
      if (contours.some(c => Math.abs(c.at - at) <= EPS)) return refuse(s, 'this slice has a contour already: move to another slice (the wheel), or Backspace to take it up again');
      cur = {axis, at, closed: false, pts: []};
    }
    cur = Object.assign({}, cur, {pts: cur.pts.concat([P])});
    return res(next(s, {contours, cur, error: note}));
  }

  function undo(s) {
    if (DRAWN.includes(s.tool) && s.clicks.length) return res(next(s, {clicks: s.clicks.slice(0, -1)}));
    if (s.tool === 'surface') {
      if (s.cur && s.cur.pts.length > 1) return res(next(s, {cur: Object.assign({}, s.cur, {pts: s.cur.pts.slice(0, -1)})}));
      if (s.cur) return res(next(s, {cur: null}));
      if (s.contours.length) { const c = s.contours[s.contours.length - 1]; return res(next(s, {contours: s.contours.slice(0, -1), cur: Object.assign({}, c, {closed: false})})); }
    }
    return res(s, null, false);
  }

  function reduce(s, e) {
    e = e || {};
    switch (e.type) {
      case 'models': {
        const models = (e.models || []).map(strip), has = id => models.some(m => m.id === id);
        return res(next(s, {models, sel: has(s.sel) ? s.sel : null, pointId: has(s.pointId) ? s.pointId : null}));
      }
      case 'saved': {
        const m = strip(e.model);
        if (m.kind === 'point') {                                         // (a queued point save's answer)
          const pend = Math.max(0, s.pend - 1), was = e.tmp != null ? e.tmp : s.pointId != null && s.pointId < 0 ? s.pointId : m.id, local = byId(s, was) || byId(s, m.id);
          const nm = pend > 0 && local ? Object.assign({}, local, {id: m.id}) : m;     // later saves out: the clicks drawn are newer
          const models = s.models.filter(x => x.id !== m.id && x.id !== was).concat([nm]).sort((a, b) => a.id - b.id);
          const ren = id => id === was ? m.id : id;
          return res(next(s, {models, pend, pointId: s.pointId == null ? m.id : ren(s.pointId), sel: ren(s.sel),
            armed: s.armed ? Object.assign({}, s.armed, {model: ren(s.armed.model)}) : null}));
        }
        const models = s.models.filter(x => x.id !== m.id).concat([m]).sort((a, b) => a.id - b.id);
        return res(next(s, Object.assign({models, busy: false, sel: m.id}, cleared)));
      }
      case 'deleted':
        return res(next(s, {models: s.models.filter(m => m.id !== e.id), busy: false, sel: s.sel === e.id ? null : s.sel,
          pointId: s.pointId === e.id ? null : s.pointId, edit: s.edit === e.id ? null : s.edit}));
      case 'failed':
        if (e.point) return res(Object.assign({}, s, {pend: Math.max(0, s.pend - 1), error: e.error || 'not saved'}));
        return res(Object.assign({}, s, {busy: false, error: e.error || 'not saved'}));
      case 'superseded':                              // (a queued point save left out: a later one of the model sends its clicks)
        return res(Object.assign({}, s, {pend: Math.max(0, s.pend - 1)}));
      case 'candidates':
        if (e.seq != null && e.seq < s.cseq) return res(s);               // (an answer to an older request)
        return res(Object.assign({}, s, {cand: e.candidates && e.candidates.source ? e.candidates : null}));
      case 'threshold':
        return setThreshold(s, e.value, !!e.all);
      case 'select':
        return res(next(s, {sel: byId(s, e.id) ? e.id : null}));
      case 'tool':
        return setTool(s, e.tool);
      case 'set': {
        const m = byId(s, e.id);
        if (!m) return refuse(s, `no shape ${e.id}`);
        if (s.readonly) return refuse(s, RO(s));
        if (saving(s)) return refuse(s, SAVING);
        const v = {};
        for (const k of SETTABLE) if (e.values && e.values[k] !== undefined) v[k] = e.values[k];
        return send(s, modelReq(s, Object.assign({}, m, v)));
      }
      case 'delete': {
        if (!byId(s, e.id)) return refuse(s, `no shape ${e.id}`);
        if (s.readonly) return refuse(s, RO(s));
        if (saving(s)) return refuse(s, SAVING);
        return send(s, delReq(s, e.id));
      }
      case 'key': {
        if (e.ctrl || e.meta) return res(s, null, false);
        const k = (e.key || '').length === 1 ? e.key.toLowerCase() : e.key;
        if (TOOLS[k] && !e.alt) return setTool(s, TOOLS[k]);
        if (k === 'Escape') return setTool(s, 'select');
        if (k === 'Enter') return save(s);
        if (k === 'c' && s.tool === 'surface') {
          if (saving(s)) return refuse(s, SAVING);
          if (!s.cur || s.cur.pts.length < 3) return refuse(s, 'a closed contour needs at least 3 points in this slice');
          return res(next(s, {contours: s.contours.concat([Object.assign({}, s.cur, {closed: true})]), cur: null}));
        }
        if (k === 'Delete' && s.tool === 'select' && s.sel != null) return reduce(s, {type: 'delete', id: s.sel});
        if (k === 'Backspace') return undo(s);
        return res(s, null, false);
      }
      case 'click': {
        const A = pt3(e.A);
        if (e.hit && e.hit.cand != null && s.cand && !s.readonly && (s.tool === 'select' || s.tool === 'point')) return toggleCand(s, e.hit.cand);
        if (s.tool === 'select' || s.readonly) {
          if (e.hit && e.hit.model != null && byId(s, e.hit.model)) return res(next(s, {sel: e.hit.model}));
          return res(next(s, {sel: null}), null, false);
        }
        if (s.tool === 'point' && !s.busy) return clickPoint(s, A, e);    // (points: queued behind earlier points)
        if (saving(s)) return refuse(s, SAVING);
        if (s.tool === 'surface') return clickSurface(s, A, e);
        return res(next(s, {clicks: s.clicks.concat([A])}));
      }
    }
    return res(s, null, false);
  }

  // ------------------------------------------------------------------ the page (DOM)
  const esc = v => String(v ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const colOf = id => PAL[(((id || 1) - 1) % PAL.length + PAL.length) % PAL.length];
  // a candidate's colour by its score (0..1 along the range): dark blue -> teal -> yellow
  const RAMP = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  const ramp = t => { t = Math.max(0, Math.min(1, isFinite(t) ? t : 0)) * (RAMP.length - 1); const i = Math.min(RAMP.length - 2, Math.floor(t)), f = t - i;
    return `rgb(${[0, 1, 2].map(k => Math.round(RAMP[i][k] + f * (RAMP[i + 1][k] - RAMP[i][k]))).join(',')})`; };
  const fmt = (v, d = 0) => v == null || !isFinite(v) ? '–' : (+v).toFixed(d);
  // a saved model as tomogeom.js sliceCut takes it
  const shapeOf = m => m.kind === 'sphere' && m.params && m.params.radius ? {kind: 'sphere', fit: m.params}
    : m.kind === 'ellipsoid' && m.params && m.params.radii ? {kind: 'ellipsoid', fit: m.params}
      : m.kind === 'filament' ? {kind: 'curve', points: m.clicks, spacing_a: Math.max(2, (m.spacing_a || 60) / 4)}
        : m.kind === 'surface' ? {kind: 'surface', contours: m.contours} : null;
  const segDist = (p, a, b) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy;
    const t = L > 0 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L)) : 0;
    return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
  };

  // the job's state could not be read: a panel that says why, with Retry (the page again), and no tools
  function failed(o, name, why) {
    return {
      tools: [], failed: why,
      html: `<div class="panel" id="thp"><h3>Pick by hand <span class="muted">${esc(name)}</span></h3>
        <div class="warn err" style="font-size:12px">The picking state of this job could not be read (${esc(why)}): its shapes and tools are not shown.</div>
        <div class="row" style="margin-top:6px"><button id="hpretry" title="read it again">Retry</button><span class="muted" id="hpretrymsg" style="font-size:12px;margin-left:6px"></span></div></div>`,
      bind(host) {
        const b = host && host.querySelector('#hpretry');
        if (!b) return;
        b.onclick = async () => {
          b.disabled = true;
          try { await o.api(o.q('handpick/state')); if (o.reload) return o.reload(); host.querySelector('#hpretrymsg').textContent = 'readable again: open the job again'; }
          catch (e) { host.querySelector('#hpretrymsg').textContent = e.message; }
          b.disabled = false;
        };
      },
      draw() {}, click: () => false, key: () => false,
    };
  }

  async function create(o) {
    if (o.type !== 'TomoHandPick') return null;
    const G = (typeof window !== 'undefined' && window.CelerisTomoGeom) || null;
    const name = (o.info && o.info.series) || '';
    // an earlier page of this job and series (the view opened again: Denoised, browser cutting, a remade tomogram)
    // may still be saving: its queue first, so the shapes read here hold its last clicks
    // - for at most DRAIN_MS (a save stalled by a dropped link has no time-out of its own): then the page opens with a
    // note, and a later save of the same model is safe (the server makes a new model's key once)
    const qk = `${o.job}|${name}`, prevQ = QUEUES.get(qk);
    let stalled = false;
    if (prevQ) {
      let tm = null;
      stalled = await Promise.race([prevQ.catch(() => {}).then(() => false), new Promise(r => { tm = setTimeout(() => r(true), o.drainMs ?? DRAIN_MS); })]);
      clearTimeout(tm);
    }
    let head, loadErr = '';
    const serP = o.api(o.q('handpick/series', {ts: name})).catch(e => { loadErr = e.message; return {models: []}; });   // (beside the state)
    try { head = await o.api(o.q('handpick/state')); } catch (e) { return failed(o, name, e.message); }
    const ser = await serP;
    let s = init({job: o.job, ts: name, status: head.status, models: ser.models || [], kbase: newKeyBase()});
    if (ser.candidates) s = reduce(s, {type: 'candidates', candidates: ser.candidates, seq: 0}).state;
    // every change goes to the server one after another, in the order made (decided): candidate decisions and
    // thresholds each name a target ({off: [u]}, then {on: [u]}), and two requests handled in the other order would
    // leave the server's the older one; shape saves / removals too, and Confirm / Reopen wait behind all of them (a
    // change still out when the job finishes would be refused and missing from the picks). failures counts the
    // changes the server did not take, so Confirm / Reopen stop when one sent before them failed.
    let decided = Promise.resolve(), failures = 0, closing = '';
    const ids = new Map(), latest = {};                  // point saves: temporary id -> the server's; the latest per model
    const queued = new Map();                            // point saves not answered yet: the latest request per model
    let qseq = 0, gone = false;
    const keep = () => { QUEUES.set(qk, decided); decided.then(() => { if (QUEUES.get(qk) === decided) QUEUES.delete(qk); if (!queued.size && (gone || host && !host.isConnected)) off(); }); };
    // the page closed or reloaded while point saves are out: the latest of each sent as a beacon (the server makes a
    // new model's key once, so one already on its way is not made twice); without beacons the browser asks first
    const bodyOf = req => { const b = JSON.parse(JSON.stringify(req.body)); if (req.tmp != null && ids.has(req.tmp)) b.model.id = ids.get(req.tmp); return b; };
    const flush = e => {
      if (!queued.size) { if (host && !host.isConnected) off(); if (s.busy && e && e.type === 'beforeunload') { e.preventDefault(); e.returnValue = ''; } return; }
      // one beacon per model, its latest save: a new model's early save ('t-1') and a later one under its id ('m7')
      // would otherwise race, the older landing last
      const model = req => req.tmp != null && ids.has(req.tmp) ? 'm' + ids.get(req.tmp) : req.tmp != null ? 't' + req.tmp : 'm' + req.body.model.id;
      const last = new Map();
      for (const req of queued.values()) { const m = model(req), had = last.get(m); if (!had || had.seq < req.seq) last.set(m, req); }
      let sent = true;
      for (const req of last.values()) {
        const u = typeof withProject === 'function' ? withProject(req.url) : req.url;     // (the project this page shows)
        try { sent = navigator.sendBeacon(u, new Blob([JSON.stringify(bodyOf(req))], {type: 'application/json'})) && sent; } catch (er) { sent = false; }
      }
      if (sent) queued.clear(); else if (e) { e.preventDefault(); e.returnValue = ''; }
    };
    const W = typeof window !== 'undefined' && window.addEventListener ? window : null;   // (node tests: none)
    const off = () => { if (W) { W.removeEventListener('beforeunload', flush); W.removeEventListener('pagehide', flush); } };
    if (W) { W.addEventListener('beforeunload', flush); W.addEventListener('pagehide', flush); }
    const seriesList = head.series || [];
    if (s.cand && !s.readonly && !s.cand.edits.seen) {         // this tomogram has been looked at ("next unseen")
      decided = decided.then(() => o.api(BASE + '/edit', {job: o.job, ts: name, edit: {seen: true}})).catch(() => {}); keep();
      seriesList.forEach(x => { if (x.name === name) x.seen = true; });
    }
    const samples = new Map((ser.models || []).map(m => [m.id, m.samples || null]));
    const set = head.settings || {};
    const diam = +set.diameter_a || 0;
    const views = {};                                  // per view: toScreen, slice, hits of the last draw
    let host = null, info = loadErr ? `the shapes could not be read: ${loadErr}`
      : stalled ? HELD : '';
    // a model not saved yet (temporary id < 0): the colour of the id it will most likely get, its number "…"
    const colM = id => colOf(id > 0 ? id : Math.max(0, ...s.models.map(x => x.id)) - id);
    const idText = id => id > 0 ? String(id) : '…';

    const apply = ev => {
      const r = reduce(s, ev);
      if (r.state === s && !r.request) return r;                // (a key it does not use: nothing changed)
      s = r.state;
      if (r.request) post(r.request);
      render();
      if (o.alive && !o.alive()) return r;
      o.redraw();
      return r;
    };
    const reread = seq => o.api(o.q('handpick/series', {ts: name})).then(a => apply({type: 'candidates', candidates: a.candidates, seq}));
    const post = req => {
      if (/\/(edit|threshold)$/.test(req.url)) {                 // candidate decisions: in order (decided), the answer wins
        decided = decided.then(() => o.api(req.url, req.body)
          .then(ans => /\/edit$/.test(req.url) ? apply({type: 'candidates', candidates: ans.candidates, seq: req.seq}) : reread(req.seq))
          .catch(err => { failures++; s = Object.assign({}, s, {error: `not saved: ${err.message}`}); return reread(req.seq).catch(() => render()); }));
        return;
      }
      if (req.point) {                                           // a point model: in order, temp ids mapped, the latest only
        const k = req.tmp != null ? 't' + req.tmp : 'm' + req.body.model.id, my = (latest[k] = (latest[k] || 0) + 1);
        req.seq = ++qseq; queued.set(k, req);
        decided = decided.then(() => {
          if (latest[k] !== my) return apply({type: 'superseded'});
          return o.api(req.url, bodyOf(req)).then(ans => {
            if (queued.get(k) === req) queued.delete(k);
            if (req.tmp != null) ids.set(req.tmp, ans.id);
            samples.set(ans.id, ans.samples || null);
            apply({type: 'saved', model: ans, tmp: req.tmp, point: true});
          }).catch(err => {
            if (queued.get(k) === req) queued.delete(k);
            failures++; apply({type: 'failed', error: `not saved: ${err.message}`, point: true});
            return o.api(o.q('handpick/series', {ts: name})).then(a => apply({type: 'models', models: a.models || []})).catch(() => {});
          });
        });
        keep();
        return;
      }
      decided = decided.then(() => o.api(req.url, req.body).then(ans => {        // a shape saved / removed: in order too
        if (/\/delete$/.test(req.url)) { samples.delete(req.body.id); apply({type: 'deleted', id: req.body.id}); if (s.cand && s.cand.kind === 'spheres') reread(s.cseq).catch(() => {}); return; }
        samples.set(ans.id, ans.samples || null);
        info = ans.samples && ans.samples.outside ? `${ans.samples.outside} of its particles fall outside the tomogram (kept: Extract tilt stacks cut those they can)` : '';
        apply({type: 'saved', model: ans});
        if (s.cand && s.cand.kind === 'spheres') reread(s.cseq).catch(() => {});     // (a sphere kept / rejected: the counts)
      }).catch(err => { failures++; apply({type: 'failed', error: err.message}); }));
      keep();
    };

    // ---- the panel
    const toolBtns = () => Object.keys(KEYS).map(t => `<button data-hpt="${t}" class="${s.tool === t ? 'on' : ''}" ${s.readonly && t !== 'select' ? 'disabled' : ''} title="${esc(HELP[t])}">${NAMES[t]} <span class="muted">${KEYS[t]}</span></button>`).join('');
    const nSamples = m => { const x = samples.get(m.id); return x && x.X ? x.X.length : m.n_samples; };
    const listHtml = () => {
      const ms = s.models.filter(m => m.ts === s.ts);
      if (!ms.length) return '<div class="muted" style="font-size:12px">no shapes on this tomogram yet</div>';
      return `<table class="tn">${ms.map(m => `<tr data-hpm="${m.id}" style="cursor:pointer${m.id === s.sel ? ';outline:1px solid var(--you)' : ''}">` +
        `<td><span style="color:${colM(m.id)}">●</span> ${idText(m.id)}</td><td>${esc(m.kind)}${m.rejected ? ' (left out)' : ''}</td>` +
        `<td title="particles placed on it (those outside the tomogram included: Extract tilt stacks cut those they can)">${fmt(nSamples(m))}</td></tr>`).join('')}</table>`;
    };
    const fitText = () => {
      if (!G || !DRAWN.includes(s.tool) || s.clicks.length < MIN[s.tool]) return '';
      if (s.tool === 'sphere') { const f = G.fitSphere(s.clicks); return f.error ? f.error : `fit: radius ${fmt(f.radius)} Å, rms ${fmt(f.rms_a, 1)} Å${f.planar ? ' (one slice: a circle in the plane)' : ''}`; }
      if (s.tool === 'ellipsoid') { const f = G.fitEllipsoid(s.clicks); return f.error ? f.error : `fit: radii ${f.radii.map(r => fmt(r)).join(' × ')} Å, rms ${fmt(f.rms_a, 1)} Å${f.aligned ? ' (axes along x, y, z below 9 points)' : ''}`; }
      if (s.tool === 'filament') { const c = G.curve3d(s.clicks, 5); let L = 0; for (let i = 1; i < c.length; i++) L += Math.hypot(c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1], c[i][2] - c[i - 1][2]); return `length ${fmt(L)} Å`; }
      return '';
    };
    const drawingText = () => {
      if (s.tool === 'point') return s.armed ? `point ${s.armed.point + 1} of shape ${s.armed.model} chosen: Shift-click its direction` : '';
      if (DRAWN.includes(s.tool)) return `${s.edit != null ? `editing shape ${s.edit}: ` : ''}${s.clicks.length} click${s.clicks.length === 1 ? '' : 's'}`;
      if (s.tool === 'surface') return `${s.edit != null ? `editing shape ${s.edit}: ` : ''}${s.contours.length} contour${s.contours.length === 1 ? '' : 's'} done` +
        (s.cur ? `, drawing one with ${s.cur.pts.length} point${s.cur.pts.length === 1 ? '' : 's'}` : '') + (s.side ? ' · side set' : ' · side not set (Alt-click)');
      return '';
    };
    // a shape's state as it will be written: rejected -1; a sphere of a spheres job as the threshold leaves it (0: left
    // out) unless accepted; any other shape kept (1)
    const shapeState = m => {
      if (m.rejected) return -1;
      if (m.source && !m.accepted && s.cand && s.cand.kind === 'spheres') { const x = s.cand.spheres.find(y => y.id === m.id); if (x) return x.state; }
      return 1;
    };
    const selHtml = () => {
      const m = s.sel != null ? byId(s, s.sel) : null;
      if (!m) return '';
      const p = m.params || {};
      const geo = m.kind === 'sphere' ? `radius ${fmt(p.radius)} Å, rms ${fmt(p.rms_a, 1)} Å` : m.kind === 'ellipsoid' ? `radii ${(p.radii || []).map(r => fmt(r)).join(' × ')} Å`
        : m.kind === 'filament' ? `length ${fmt(p.length_a)} Å` : m.kind === 'surface' ? `area ${fmt((p.area_a2 || 0) / 100)} nm², ${(m.contours || []).length} contours` : `${(m.clicks || []).length} points`;
      const dis = s.readonly ? 'disabled' : '';
      return `<div style="margin-top:8px;border-top:1px solid var(--line);padding-top:6px"><div><b>Shape ${idText(m.id)}</b> <span class="muted">${esc(m.kind)} · ${geo}</span></div>
        <div class="ctl"><span title="distance between the particles placed on it">Spacing (Å)</span><input type="number" id="hpsp" min="1" step="1" value="${esc(m.spacing_a)}" style="width:80px" ${dis}><b></b>
          <span title="the angle about each particle's direction">In-plane</span><select id="hpip" ${dis}>${['random', 'fixed'].concat(m.kind === 'filament' ? ['helical'] : []).map(x => `<option ${x === m.inplane ? 'selected' : ''}>${x}</option>`).join('')}</select><b></b>
          <span title="fixed: the angle of every particle">Angle (°)</span><input type="number" id="hpan" step="1" value="${esc(m.angle_deg || 0)}" style="width:80px" ${dis}><b></b>
          ${m.kind === 'filament' ? `<span title="helical: the turn from one segment to the next">Twist (°)</span><input type="number" id="hptw" step="0.1" value="${esc(m.twist_deg || 0)}" style="width:80px" ${dis}><b></b>` : ''}</div>
        ${m.source ? `<div class="muted" style="font-size:12px">sphere ${esc(m.source.sphere)} of ${esc(m.source.job)}, score ${fmt(m.source.score, 3)}</div>` : ''}
        <div class="row" style="margin-top:6px;gap:6px"><button id="hpset" ${dis}>Apply</button><button id="hpkeep" ${dis} title="${shapeState(m) === 1 ? 'left out: written as rejected' : 'keep its particles'}">${shapeState(m) === 1 ? 'Reject' : 'Accept'}</button><button id="hpdel" ${dis} title="Delete">Remove the shape</button></div></div>`;
    };
    const scoreRange = () => {
      const c = s.cand, v = (c.kind === 'spheres' ? c.spheres.map(x => x.score) : c.score).filter(x => x != null && isFinite(x));
      return v.length ? [Math.min(...v), Math.max(...v)] : [0, 1];
    };
    const nextUnseen = () => {
      const i = seriesList.findIndex(x => x.name === name), n = seriesList.length;
      for (let k = 1; k < n; k++) { const x = seriesList[(i + k + n) % n]; if (!x.seen) return x; }
      return null;
    };
    const reviewHtml = () => {
      const c = s.cand;
      if (!c) return '';
      const [lo, hi] = scoreRange(), th = c.threshold, n = c.counts || {};
      const dis = s.readonly ? 'disabled' : '', nu = nextUnseen();
      const what = c.kind === 'spheres' ? 'spheres' : 'candidates';
      const thText = th == null ? "none: the input's own picks" : `${(+th).toPrecision(4)}${c.th == null ? ' (every tomogram)' : ' (this tomogram)'}`;
      return `<div style="margin-top:8px;border-top:1px solid var(--line);padding-top:6px"><div><b>Review</b> <span class="muted">${esc(what)} of ${esc(c.source)}</span></div>
        <div style="font-size:12px;margin-top:4px"><span style="color:#3FB37F">${fmt(n.accepted)} accepted</span> · <span style="color:#E5484D">${fmt(n.rejected)} rejected</span> · <span class="muted">${fmt(n.candidate)} candidates left out</span>${c.missing ? ` · <span class="muted" title="decisions on candidates the input no longer has (it was thresholded again): ignored">${fmt(c.missing)} gone from the input</span>` : ''}</div>
        <div class="ctl"><span title="candidates scoring at least this are kept on this tomogram (your accepted / rejected ones stay as you set them)">Threshold</span><input type="range" id="hpth" min="0" max="1000" value="${th == null ? 0 : Math.round(1000 * (th - lo) / Math.max(hi - lo, 1e-12))}" ${dis} aria-label="score threshold"><b id="hpthv">${esc(thText)}</b></div>
        <div class="row" style="margin-top:6px;gap:6px;flex-wrap:wrap"><button id="hpthall" ${dis} title="this threshold on every tomogram (their own thresholds removed)">Apply to all</button><button id="hpthclear" ${dis} title="no threshold: the input's own picks, on every tomogram">Input's picks</button>
          <button id="hpnext" ${nu ? '' : 'disabled'} title="${nu ? esc('open ' + nu.name) : 'every tomogram has been opened'}">Next unseen tomogram</button></div>
        <div class="muted" style="font-size:12px;margin-top:4px">${c.kind === 'spheres' ? 'each sphere is a shape: select it (click) to keep or reject it, S to move or resize it' : 'click a circle (Select or Point tool): accepted ↔ rejected · Point tool on empty space: a new point'}</div></div>`;
    };
    const statusHtml = () => closing
      ? `<div class="row" style="margin-top:8px;gap:6px"><span class="muted" style="flex:1;font-size:12px">${esc(closing)}</span></div>`
      : s.readonly
      ? `<div class="row" style="margin-top:8px;gap:6px"><span class="muted" style="flex:1;font-size:12px">The picks are written (${esc(s.status)}). Reopen to change them, as long as no job has used them.</span><button id="hpreopen">Reopen</button></div>`
      : `<div class="row" style="margin-top:8px;gap:6px"><span class="muted" style="flex:1;font-size:12px">${diam > 0 ? `particle diameter ${fmt(diam)} Å` : 'set the particle diameter (Change settings) before confirming'}</span><button class="go" id="hpconfirm" ${saving(s) ? 'disabled' : ''} title="${saving(s) ? 'a shape is being saved' : "every shape sampled into particles and written as this job's picks"}">Confirm picks</button></div>`;
    const panel = () => `<div class="row" style="flex-wrap:wrap;gap:4px;margin-bottom:6px" role="toolbar" aria-label="picking tools">${toolBtns()}</div>
      <div class="muted" style="font-size:12px;line-height:1.4">${esc(HELP[s.tool])}</div>
      <div style="font-size:12px;margin-top:4px">${esc(drawingText())} <span class="muted">${esc(fitText())}</span></div>
      ${!s.readonly && s.tool !== 'select' && s.tool !== 'point' ? `<div class="row" style="margin-top:6px;gap:6px"><button id="hpsave">Save <span class="muted">Enter</span></button><button id="hpundo">Undo click <span class="muted">⌫</span></button>${s.tool === 'surface' ? '<button id="hpclose">Close contour <span class="muted">C</span></button>' : ''}</div>` : ''}
      <div id="hpmsg" style="font-size:12px;margin-top:4px;color:${s.error ? 'var(--bad, #E5484D)' : 'inherit'}">${esc(s.error || (s.busy ? 'saving…' : s.pend ? `saving ${s.pend} point change${s.pend > 1 ? 's' : ''}…` : info))}</div>
      <div style="margin-top:8px"><div class="muted" style="font-size:12px;margin-bottom:2px">shapes on this tomogram (click one to select it)</div>${listHtml()}</div>
      ${selHtml()}
      <div id="hpreview">${reviewHtml()}</div>
      ${statusHtml()}`;
    const render = () => {
      const el = host && host.querySelector('#thpbody');
      if (!el) return;
      el.innerHTML = panel();
      wire(el);
    };
    const wire = el => {
      const $ = q => el.querySelector(q);
      const blurred = fn => e => { e.currentTarget.blur(); fn(e); };     // (Enter on a focused button would press it again)
      el.querySelectorAll('[data-hpt]').forEach(b => b.onclick = blurred(() => apply({type: 'tool', tool: b.dataset.hpt})));
      el.querySelectorAll('[data-hpm]').forEach(r => r.onclick = () => apply({type: 'select', id: +r.dataset.hpm}));
      if ($('#hpsave')) $('#hpsave').onclick = blurred(() => apply({type: 'key', key: 'Enter'}));
      if ($('#hpundo')) $('#hpundo').onclick = blurred(() => apply({type: 'key', key: 'Backspace'}));
      if ($('#hpclose')) $('#hpclose').onclick = blurred(() => apply({type: 'key', key: 'c'}));
      if ($('#hpset')) $('#hpset').onclick = blurred(() => {
        const v = {spacing_a: +$('#hpsp').value, inplane: $('#hpip').value, angle_deg: +$('#hpan').value};
        if ($('#hptw')) v.twist_deg = +$('#hptw').value;
        apply({type: 'set', id: s.sel, values: v});
      });
      if ($('#hpdel')) $('#hpdel').onclick = blurred(() => apply({type: 'delete', id: s.sel}));
      if ($('#hpkeep')) $('#hpkeep').onclick = blurred(() => { const m = byId(s, s.sel); if (!m) return; const keep = shapeState(m) !== 1; apply({type: 'set', id: m.id, values: {rejected: !keep, accepted: keep}}); });
      if ($('#hpth')) {
        const slider = $('#hpth'), val = () => { const [lo, hi] = scoreRange(); return lo + (hi - lo) * (+slider.value) / 1000; };
        slider.oninput = () => { $('#hpthv').textContent = `${val().toPrecision(4)} (this tomogram)`; };
        slider.onchange = () => apply({type: 'threshold', value: val()});
        $('#hpthall').onclick = blurred(() => apply({type: 'threshold', value: s.cand.threshold, all: true}));
        $('#hpthclear').onclick = blurred(() => apply({type: 'threshold', value: null, all: true}));
      }
      if ($('#hpnext')) $('#hpnext').onclick = blurred(() => {
        const x = nextUnseen(), stg = host && host.closest('.stage');
        if (x && stg && stg._tomoGo) stg._tomoGo('tomo', x.index);
      });
      // Confirm / Reopen: after every change sent before it (the decided chain; Confirm is also disabled while a shape is
      // being saved); the page takes no new change until the answer (readonly, closing)
      const life = (id, path, what) => {
        const b = $(id); if (!b) return;
        b.onclick = async () => {
          if (closing) return;
          const ro = s.readonly, fails = failures;
          b.disabled = true; closing = what; s = next(s, {readonly: true}); render();
          const done = decided.then(() => {
            if (failures > fails) throw new Error(`${path === '/confirm' ? 'not confirmed' : 'not reopened'}: a change made before it was not saved (see above); try again`);
            return o.api(BASE + path, {job: o.job});
          });
          decided = done.catch(() => {}); keep();
          try { await done; closing = ''; if (o.reload) return o.reload(); info = 'done: open the job again to see it'; }
          catch (err) { closing = ''; s = Object.assign({}, s, {readonly: ro, error: err.message}); }
          render();
        };
      };
      life('#hpconfirm', '/confirm', 'writing the picks…');
      life('#hpreopen', '/reopen', 'opening it again…');
    };

    // ---- the slice overlay: each shape's cut with the slice, its particles within half the slab, the shape being drawn
    const line = (g, P, toScreen, close) => {
      if (P.length < 2) return [];
      const S = P.map(toScreen);
      g.beginPath(); S.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); if (close) g.closePath(); g.stroke();
      return S;
    };
    const twoTone = (g, draw, col, w, alpha = 1, dash = []) => {     // a dark outline under the colour (the pick look)
      g.globalAlpha = alpha; g.setLineDash(dash); g.lineWidth = w + 2; g.strokeStyle = 'rgba(0,0,0,.55)'; draw();
      g.lineWidth = w; g.strokeStyle = col; draw();
      g.globalAlpha = 1; g.setLineDash([]);
    };
    const dot = (g, p, r, col, alpha = 1) => { g.globalAlpha = alpha; g.beginPath(); g.arc(p[0], p[1], r + 1, 0, 2 * Math.PI); g.fillStyle = 'rgba(0,0,0,.6)'; g.fill(); g.beginPath(); g.arc(p[0], p[1], r, 0, 2 * Math.PI); g.fillStyle = col; g.fill(); g.globalAlpha = 1; };
    const draw = (g, v, toScreen, sl) => {
      if (!G || !sl) return;
      const k = AXN[sl.axis], half = sl.half, near = X => Math.abs(X[k] - sl.at) <= half + 1e-6;
      const hits = [];
      views[v] = {toScreen, sl, hits};
      const tube = Math.max(2 * half, diam || 0, 1);
      const sphState = new Map(s.cand && s.cand.kind === 'spheres' ? s.cand.spheres.map(x => [x.id, x.state]) : []);
      if (s.cand && s.cand.kind === 'points' && !s.readonly) {     // the candidates: circles of the diameter, by score
        const c = s.cand, R = (diam || 60) / 2, [lo, hi] = scoreRange();
        c.X.forEach((X, i) => {
          const dd = Math.abs(X[k] - sl.at);
          if (dd > Math.max(R, half)) return;
          const p = toScreen(X), r = Math.max(4, Math.sqrt(Math.max(R * R - dd * dd, 0)) * sl.pxA), st = c.state[i];
          const col = st === -1 ? '#E5484D' : st === 1 ? ramp((c.score[i] - lo) / Math.max(hi - lo, 1e-12)) : '#9AA0A6';
          twoTone(g, () => { g.beginPath(); g.arc(p[0], p[1], r, 0, 2 * Math.PI); g.stroke(); }, col, st === 1 ? 1.8 : 1.2, st === 0 ? 0.55 : 1, st === 0 ? [3, 3] : []);
          if (st === -1) twoTone(g, () => { const q = r * 0.5; g.beginPath(); g.moveTo(p[0] - q, p[1] - q); g.lineTo(p[0] + q, p[1] + q); g.moveTo(p[0] + q, p[1] - q); g.lineTo(p[0] - q, p[1] + q); g.stroke(); }, col, 1.5);
          hits.push({cand: i, p, r: Math.max(r, 6)});
        });
      }
      for (const m of s.models) {
        if (m.ts !== s.ts) continue;
        const col = colM(m.id), selected = m.id === s.sel, w = selected ? 2.6 : 1.5, alpha = m.rejected || sphState.get(m.id) === 0 ? 0.4 : 1;
        if (m.id === s.edit) continue;                           // (being edited: drawn as the drawing below)
        const shape = shapeOf(m);
        if (shape) {
          for (const P of G.sliceCut(shape, sl.axis, sl.at, shape.kind === 'curve' ? tube : 2 * half)) {
            const S = P.map(toScreen);
            twoTone(g, () => { g.beginPath(); S.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.stroke(); }, col, w, alpha);
            hits.push({model: m.id, line: S});
          }
        }
        if (m.kind === 'point') {
          const R = (diam || 60) / 2;
          (m.clicks || []).forEach((X, i) => {
            const dd = Math.abs(X[k] - sl.at);
            if (dd > Math.max(R, half)) return;
            const p = toScreen(X), r = Math.max(4, Math.sqrt(Math.max(R * R - dd * dd, 0)) * sl.pxA);
            const armed = s.armed && s.armed.model === m.id && s.armed.point === i;
            twoTone(g, () => { g.beginPath(); g.arc(p[0], p[1], r, 0, 2 * Math.PI); g.stroke(); }, armed ? '#FFFFFF' : col, armed || selected ? 2.6 : 1.5, alpha);
            const d = m.dir && m.dir[i];
            if (d) { const q = toScreen(d), L = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1, e = [p[0] + (q[0] - p[0]) / L * r * 1.4, p[1] + (q[1] - p[1]) / L * r * 1.4];
              twoTone(g, () => { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(e[0], e[1]); g.stroke(); }, col, 1.5, alpha); }
            hits.push({model: m.id, point: i, p, r: Math.max(r, 6)});
          });
          continue;
        }
        if (s.readonly) continue;                                 // (finished: the view draws the written picks)
        const smp = samples.get(m.id);
        if (!smp || !smp.X) continue;
        const L = 0.5 * Math.max(diam || 0, m.spacing_a || 60);
        smp.X.forEach((X, i) => {
          if (!near(X)) return;
          const p = toScreen(X), n = smp.normals && smp.normals[i];
          if (n && (n[0] || n[1] || n[2])) {
            const q = toScreen([X[0] + n[0] * L, X[1] + n[1] * L, X[2] + n[2] * L]);
            twoTone(g, () => { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); }, col, 1, 0.8 * alpha);
          }
          dot(g, p, selected ? 2.6 : 2, col, alpha);
          hits.push({model: m.id, p, r: 6});
        });
      }
      // the shape being drawn: its clicks (those in other slices faint), its live fit, the contours, the side
      const live = '#FFFFFF', amber = '#F2B33D';
      if (DRAWN.includes(s.tool) && s.clicks.length) {
        let shape = null;
        if (s.tool === 'sphere' && s.clicks.length >= MIN.sphere) { const f = G.fitSphere(s.clicks); if (!f.error) shape = {kind: 'sphere', fit: f}; }
        if (s.tool === 'ellipsoid' && s.clicks.length >= MIN.ellipsoid) { const f = G.fitEllipsoid(s.clicks); if (!f.error) shape = {kind: 'ellipsoid', fit: f}; }
        if (s.tool === 'filament' && s.clicks.length >= 2) {
          const all = G.curve3d(s.clicks, 5);
          twoTone(g, () => line(g, all, toScreen), amber, 1, 0.35, [4, 4]);     // the whole path, projected
          shape = {kind: 'curve', points: s.clicks, spacing_a: 5};
        }
        if (shape) for (const P of G.sliceCut(shape, sl.axis, sl.at, shape.kind === 'curve' ? tube : 2 * half)) twoTone(g, () => line(g, P, toScreen), amber, 2, 1, [6, 4]);
        s.clicks.forEach(X => dot(g, toScreen(X), near(X) ? 3.5 : 2.5, live, near(X) ? 1 : 0.4));
      }
      if (s.tool === 'surface') {
        for (const c of s.contours) {
          const here = c.axis === sl.axis && Math.abs(c.at - sl.at) <= half + 1e-6;
          twoTone(g, () => line(g, c.pts, toScreen, c.closed), amber, here ? 2 : 1, here ? 1 : 0.35);
        }
        if (s.cur) {
          twoTone(g, () => line(g, s.cur.pts, toScreen), live, 2);
          s.cur.pts.forEach(X => dot(g, toScreen(X), 3, live));
        }
        if (s.side) { const p = toScreen(s.side), a = near(s.side) ? 1 : 0.45; g.globalAlpha = a; g.font = 'bold 14px sans-serif'; g.fillStyle = amber; g.fillText('◆ side', p[0] - 6, p[1] + 5); g.globalAlpha = 1; }
      }
    };
    const hitAt = (v, A) => {
      const w = views[v];
      if (!w) return null;
      const p = w.toScreen(A);
      let best = null, bd = Infinity;
      for (const h of w.hits) {
        let d;
        if (h.line) { d = Infinity; for (let i = 1; i < h.line.length; i++) d = Math.min(d, segDist(p, h.line[i - 1], h.line[i])); if (d > 6) continue; }
        else { d = Math.hypot(h.p[0] - p[0], h.p[1] - p[1]); if (d > h.r) continue; if (h.point != null) d -= 100; else if (h.cand != null) d -= 50; }   // (a point first, then a candidate)
        if (d < bd) { bd = d; best = h; }
      }
      return best ? (best.cand != null ? {cand: best.cand} : best.point != null ? {model: best.model, point: best.point} : {model: best.model}) : null;
    };

    // the earlier page's saves still out after DRAIN_MS: this page shows the shapes but takes no change (held: a save
    // made here from them would overwrite that page's last clicks); once its queue settles the shapes are read again
    if (stalled) {
      s = next(s, {readonly: true, held: true});
      const free = () => next(s, {readonly: head.status !== 'waiting', held: false});
      // (the earlier queue settled, or HOLD_MS passed - a link that stays down: the page edits again from the shapes
      // the server has then; the earlier page's late save, if it ever lands, is that model's key - one model)
      let tm = null;
      const waited = Promise.race([prevQ.catch(() => {}), new Promise(r => { tm = setTimeout(r, o.holdMs ?? HOLD_MS); })]);
      waited.then(() => { clearTimeout(tm); return o.api(o.q('handpick/series', {ts: name})); }).then(a => {
        (a.models || []).forEach(m => samples.set(m.id, m.samples || null));
        s = free(); info = '';
        apply({type: 'models', models: a.models || []});
      }).catch(e => { s = free(); info = `the shapes could not be read again: ${e.message}`; render(); });
    }
    const tools = Object.keys(KEYS).map(t => ({tool: t, key: KEYS[t], name: NAMES[t], help: HELP[t]}));
    return {
      tools,
      // the page went away: its close listeners off now when nothing is out, else when its queue drains (keep)
      dispose() { gone = true; if (!queued.size && !s.busy) off(); },
      get state() { return s; },
      html: `<div class="panel" id="thp"><h3>Pick by hand <span class="muted">${esc(name)}</span></h3><div id="thpbody"></div></div>`,
      bind(h) { host = h; render(); },
      draw,
      click(v, A, e) {
        const w = views[v];
        if (!w) return false;
        return apply({type: 'click', A, view: w.sl, shift: !!e.shiftKey, alt: !!e.altKey, hit: hitAt(v, A)}).handled;
      },
      key(e) {
        return apply({type: 'key', key: e.key, shift: !!e.shiftKey, alt: !!e.altKey, ctrl: !!e.ctrlKey, meta: !!e.metaKey}).handled;
      },
    };
  }

  return {init, reduce, create, candStates, TOOLS, KEYS, PAL};
});
