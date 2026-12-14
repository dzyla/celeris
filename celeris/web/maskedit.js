// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The mask editor (maskedit.py, maskedit_api.py): a Create mask job's settings chosen with the mask drawn on the map.
// It opens on the suggested mask (the automatic one: threshold from the half maps' noise, the large pieces, +3 Å, a
// 6 Å soft edge) and says what it chose; every change is recomputed on the server (debounced, one request at a time,
// the last few kept here and there) and drawn again: the mask as an orange see-through shell over the map, its 0.5
// contour on sections (Cut), optionally the map coloured by the mask (blue inside, yellow in the soft edge, red cut
// off) or by segment. Save mask queues the Create mask job with exactly these settings (its mask.mrc is this preview
// at full size) and hands it back to where the editor was opened from.
// Taking out or keeping a domain: the bar under the map. Remove / Keep mark a point on the map's surface (click; a drag
// still turns the view): as a domain (masking.domain_split: that domain, cut at its neck from the rest) or a sphere;
// markers are dragged along the surface, deleted (right click, Delete, the list) and undone (Ctrl+Z). Trim mask / Paint
// back brush balls at the surface under the pointer. Erase density: a see-through sphere
// placed by a click on the map (at first the box centre), dragged across the view at its depth, pushed deeper / pulled
// nearer (Shift+wheel, the bar's buttons), sized by the wheel over it or the slider; Erase inside / Erase outside set the
// map to 0 there - at once in the shown map (the same sphere in Å as the server: masking.erased_voxels), then the
// mask is made again on the erased map. All of it is in the settings as text (markers, strokes, erase; Å from the map's
// corner, voxel i at i x pixel size, as the fulcrum), drawn on a canvas over the map with the viewer's camera.
//   CelerisMaskEdit.open({ref, job, settings, onSave, from})   ref: "25" or "41:2" (none: choose the map first); job:
//     a Create mask job to start from; settings: form values; onSave(job record): instead of showing the new job;
//     from: where Back returns to ("the form", "job 025"): Back / Esc leave without saving (asked first when the mask
//     was changed), the page under it as it was; a recompute still running is aborted and its answer ignored
//   maskEditForm(type, t, params)   dash.js jobForm's hook: "Open the mask editor…" on the Create mask form, "Make
//     one…" beside every mask setting / input of other forms
//   maskEditAction(j)               dash.js showJob's hook: "Make a mask…" on a finished map job's page
(function () {
'use strict';
const STYLE = `
.me-ov { position: fixed; inset: 0; z-index: 60; background: var(--plane); display: grid; grid-template-rows: auto minmax(0, 1fr); }
.me-top { display: flex; align-items: center; gap: 12px; padding: 8px 14px; border-bottom: 1px solid var(--line); background: var(--surface); flex-wrap: nowrap; min-width: 0; }
.me-top h2 { margin: 0; font-size: 16px; font-weight: 700; white-space: nowrap; }
.me-top select { max-width: 300px; min-width: 120px; flex: 0 1 auto; }
.me-top .me-info { color: var(--ink3); font-size: 12.5px; flex: 1 1 0; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.me-top .me-st { font-size: 12.5px; color: var(--ink2); white-space: nowrap; text-align: right; overflow: hidden; text-overflow: ellipsis; flex: 0 1 auto; min-width: 0; }
.me-top .me-st.busy { color: var(--you); }
.me-top input.me-lab { width: 130px; flex: none; }
.me-top button, .me-top h2 { flex: none; }
.me-top .me-back { font-weight: 600; }
.me-body { display: grid; grid-template-columns: minmax(0, 1fr) 390px; min-height: 0; }
@media (min-width: 1700px) { .me-body { grid-template-columns: minmax(0, 1fr) 450px; } }
.me-view { position: relative; min-width: 0; min-height: 0; background: #000; }
.me-view canvas { width: 100%; height: 100%; display: block; touch-action: none; }
.me-view .me-hint { position: absolute; left: 10px; bottom: 8px; font-size: 11.5px; color: rgba(255,255,255,.55); pointer-events: none; }
.me-view .me-legend { position: absolute; left: 10px; top: 10px; display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: #dfe3ea;
  background: rgba(10,12,16,.72); border-radius: 8px; padding: 7px 10px; pointer-events: none; max-width: 60%; }
.me-legend i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.me-view .me-pickn { position: absolute; left: 50%; top: 10px; transform: translateX(-50%); background: var(--you); color: #1b1404; font-weight: 700;
  border-radius: 999px; padding: 4px 14px; font-size: 12.5px; }
.me-view .me-tools { position: absolute; right: 10px; top: 10px; display: flex; flex-direction: column; gap: 6px; align-items: flex-end;
  background: rgba(10,12,16,.72); border-radius: 10px; padding: 8px 10px; color: #dfe3ea; font-size: 12px; width: 236px; }
.me-tools .r { display: flex; gap: 6px; align-items: center; width: 100%; } .me-tools .r > span:first-child { width: 64px; color: #aab1bd; flex: none; }
.me-tools .r[hidden] { display: none; }
.me-tools input[type=range] { flex: 1; min-width: 0; } .me-tools select { flex: 1; min-width: 0; padding: 3px 6px; font-size: 12px; }
.me-tools button { padding: 3px 9px; font-size: 12px; }
.me-side { overflow-y: auto; border-left: 1px solid var(--line); background: var(--surface); padding: 10px 12px 40px; display: flex; flex-direction: column; gap: 10px; }
.me-card { background: var(--well); border: 1px solid var(--line); border-radius: 10px; padding: 9px 11px; }
.me-card h3 { margin: 0 0 6px; font-size: 13px; font-weight: 600; color: var(--ink); display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.me-card h3 .muted { text-transform: none; letter-spacing: 0; }
.me-sug { font-size: 13px; line-height: 1.45; color: var(--ink2); } .me-sug b { color: var(--ink); }
.me-kpi { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.me-kpi div { background: var(--surface); border-radius: 8px; padding: 6px 8px; min-width: 0; }
.me-kpi .v { font-size: 17px; font-weight: 600; } .me-kpi .c { font-size: 11px; color: var(--ink3); line-height: 1.3; }
.me-kpi .v.bad { color: var(--bad); } .me-kpi .v.ok { color: var(--good); }
.me-warn { margin-top: 7px; font-size: 12.5px; line-height: 1.4; color: var(--serious); } .me-warn div + div { margin-top: 4px; }
.me-row { display: grid; grid-template-columns: 100px minmax(0, 1fr) 86px; gap: 8px; align-items: center; margin: 5px 0; font-size: 12.5px; }
.me-row > label { color: var(--ink2); } .me-row input[type=number] { width: 100%; padding: 3px 6px; }
.me-row input[type=range] { width: 100%; }
.me-hist { width: 100%; height: 92px; display: block; cursor: ew-resize; border-radius: 6px; background: var(--surface); touch-action: none; }
.me-hn { display: flex; justify-content: space-between; font-size: 11px; color: var(--ink3); margin-top: 2px; gap: 6px; }
.me-mode { font-size: 11.5px; color: var(--ink3); margin-top: 3px; }
.me-chk { display: flex; gap: 7px; align-items: center; font-size: 12.5px; color: var(--ink2); margin: 6px 0; }
.me-reg { display: grid; grid-template-columns: 82px 82px minmax(0, 1fr) auto auto; gap: 4px; align-items: center; margin: 4px 0; }
.me-reg select, .me-reg input { padding: 3px 5px; font-size: 12px; min-width: 0; }
.me-reg button { padding: 2px 7px; font-size: 12px; }
.me-segs { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
.me-segs label { display: flex; align-items: center; gap: 4px; font-size: 12px; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 2px 6px; cursor: pointer; }
.me-segs label i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.me-segs label.on { border-color: var(--data); }
.me-help { font-size: 11.5px; color: var(--ink3); line-height: 1.4; margin-top: 4px; }
.me-toast { position: fixed; right: 18px; bottom: 18px; z-index: 70; background: var(--raise); border: 1px solid var(--data); border-radius: 10px; padding: 10px 14px; font-size: 13px; }
.me-make { margin-left: 8px; padding: 3px 10px; font-size: 12.5px; }
.me-ovl { position: absolute; inset: 0; pointer-events: none; }
.me-edit { position: absolute; left: 50%; bottom: 30px; transform: translateX(-50%); display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 10px; align-items: center;
  background: rgba(10,12,16,.86); border-radius: 10px; padding: 7px 10px; color: #dfe3ea; font-size: 12px; width: max-content; max-width: calc(100% - 20px); }
.me-edit .sg { display: inline-flex; flex-direction: row; gap: 0; border: 1px solid #3a414e; border-radius: 7px; overflow: hidden; }
.me-edit .sg button { border: 0; border-radius: 0; background: transparent; color: #cfd4dc; padding: 4px 10px; font-size: 12px; min-height: 0; }
.me-edit .sg button + button { border-left: 1px solid #3a414e; }
.me-edit .sg button.on { background: #e8ebf0; color: #14171c; font-weight: 700; }
.me-edit .sg button.on[data-tool=remove], .me-edit .sg button.on[data-tool=erase], .me-edit .sg button.on[data-tool=eraser] { background: var(--bad); color: #1a0606; }
.me-edit .sg button.on[data-tool=keep], .me-edit .sg button.on[data-tool=paint] { background: var(--good); color: #04180c; }
.me-edit label { display: inline-flex; gap: 5px; align-items: center; color: #aab1bd; white-space: nowrap; }
.me-edit input[type=range] { width: 90px; }
.me-edit button.q { padding: 4px 8px; font-size: 12px; min-height: 0; }
.me-edit .me-ers { display: inline-flex; gap: 6px; align-items: center; } .me-edit .me-ers[hidden] { display: none; }
.me-edit .me-ers button.go { padding: 4px 10px; font-size: 12px; min-height: 0; }
.me-edit .me-dep { color: #aab1bd; white-space: nowrap; font-variant-numeric: tabular-nums; }
.me-mark { display: grid; grid-template-columns: 20px 82px 82px 58px minmax(0, 1fr) auto; gap: 4px; align-items: center; margin: 3px 0; font-size: 12px; }
.me-mark select, .me-mark input { padding: 3px 5px; font-size: 12px; min-width: 0; width: 100%; }
.me-mark button { padding: 2px 7px; font-size: 12px; }
.me-mark i { font-style: normal; font-weight: 700; text-align: center; }
.me-mark .rm { color: var(--bad); } .me-mark .kp { color: var(--good); }
.me-mark.sel { outline: 1px solid var(--you); outline-offset: 1px; border-radius: 4px; }
.me-mark .pos { color: var(--ink3); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 11px; }
`;
const $q = (s, el = document) => el.querySelector(s);
const escH = s => (typeof esc === 'function' ? esc(s) : String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]));
const proj = () => (typeof PROJECT !== 'undefined' && PROJECT) || '';
const withP = u => (typeof withProject === 'function' ? withProject(u) : u);
const hdrs = () => (proj() ? {'X-Celeris-Project': encodeURIComponent(proj())} : {});
async function getJSON(url, body) { if (typeof api === 'function') return api(url, body); const r = await fetch(url, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}); const d = await r.json(); if (!r.ok) throw new Error(d.detail || r.statusText); return d; }
async function getBin(url, body, signal) {
  const r = await fetch(url, body === undefined ? {headers: hdrs(), signal} : {method: 'POST', headers: {...hdrs(), 'Content-Type': 'application/json'}, body: JSON.stringify(body), signal});
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) {} throw new Error(m); }
  return r.arrayBuffer();
}
function head(ab) { const n = new DataView(ab).getUint32(0, true); return [JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n))), 4 + n]; }
function turbo(x) {             // as volume.js's shader
  const p = [1, x, x * x, x * x * x], q = [p[2] * p[2], p[2] * p[3]];
  const r = 0.13572138 + 4.61539260 * x - 42.66032258 * p[2] + 132.13108234 * p[3] - 152.94239396 * q[0] + 59.28637943 * q[1];
  const g = 0.09140261 + 2.19418839 * x + 4.84296658 * p[2] - 14.18503333 * p[3] + 4.27729857 * q[0] + 2.82956604 * q[1];
  const b = 0.10667330 + 12.64194608 * x - 60.58204836 * p[2] + 110.36276771 * p[3] - 89.90310912 * q[0] + 27.34824973 * q[1];
  const c = v => Math.round(255 * Math.min(1, Math.max(0, v)));
  return `rgb(${c(r)},${c(g)},${c(b)})`;
}
const fmtV = a3 => a3 >= 1e6 ? (a3 / 1e6).toFixed(2) + " M Å³" : a3 >= 1e4 ? Math.round(a3 / 1e3) + " k Å³" : Math.round(a3).toLocaleString() + " Å³";
const pct = x => x == null ? '–' : (100 * x).toFixed(x > 0.999 && x < 1 ? 1 : x < 0.1 ? 1 : 0) + ' %';
const num = (x, d = 3) => x == null ? '–' : (+x).toPrecision(d);
function parseMark(text) {
  const p = String(text).replace(/,/g, ' ').trim().split(/\s+/);
  return {action: p[0], mode: p[1], xyz: p.slice(2, 5).map(Number), r: +p[5]};
}
const fmtMark = m => `${m.action} ${m.mode} ${m.xyz.map(x => +(+x).toFixed(1)).join(' ')} ${+(+m.r).toFixed(1)}`;
function parseStroke(text) {
  const p = String(text).replace(/,/g, ' ').trim().split(/\s+/), pts = [];
  for (let i = 1; i + 3 < p.length; i += 4) pts.push([+p[i], +p[i + 1], +p[i + 2], +p[i + 3]]);
  return {action: p[0], pts};
}
const REGION_SHAPES = {sphere: ['x', 'y', 'z', 'r'], box: ['x0', 'y0', 'z0', 'x1', 'y1', 'z1'], cylinder: ['x', 'y', 'r', 'z0', 'z1']};

function style() {
  if ($q('#me-style')) return;
  const s = document.createElement('style'); s.id = 'me-style'; s.textContent = STYLE; document.head.appendChild(s);
}
function toast(html, ms = 7000) {
  const t = document.createElement('div'); t.className = 'me-toast'; t.innerHTML = html; document.body.appendChild(t);
  setTimeout(() => t.remove(), ms); return t;
}
function parseRegion(text) {
  const p = String(text).replace(/,/g, ' ').trim().split(/\s+/);
  const shape = (p[0] || '').toLowerCase();
  return REGION_SHAPES[shape] ? {shape, vals: p.slice(1).map(Number)} : null;
}

// ------------------------------------------------------------------------------------------------ the editor
async function open(o = {}) {
  style();
  if (window.CelerisMaskEdit.current) window.CelerisMaskEdit.current.close();     // one editor at a time
  if ($q('.me-ov')) $q('.me-ov').remove();
  const ov = document.createElement('div');
  ov.className = 'me-ov'; ov.setAttribute('role', 'dialog'); ov.setAttribute('aria-modal', 'true'); ov.setAttribute('aria-label', 'mask editor');
  ov.innerHTML = `<div class="me-top"><button class="me-back" id="me-x" title="leave the mask editor without saving (Esc)">← Back${o.from ? ' to ' + escH(o.from) : ''}</button><h2>Mask editor</h2>
      <select id="me-map" aria-label="the map to mask" title="the map the mask is made on"><option value="">loading the maps…</option></select>
      <select id="me-cls" aria-label="class" hidden></select>
      <span class="me-info" id="me-info"></span>
      <span class="me-st" id="me-st" aria-live="polite"></span>
      <input class="me-lab" id="me-lab" placeholder="label (optional)" aria-label="label of the new job">
      <button class="go" id="me-save" disabled title="queue a Create mask job with exactly these settings (it runs on the CPU, beside any GPU job)">Save mask</button></div>
    <div class="me-body"><div class="me-view" id="me-view"><canvas id="me-c" aria-label="the map with the mask"></canvas>
        <canvas class="me-ovl" id="me-ovl" aria-hidden="true"></canvas>
        <div class="me-legend" id="me-leg"></div><div class="me-hint" id="me-hint"></div>
        <div class="me-edit" id="me-edit" role="toolbar" aria-label="mark or paint on the map">
          <span class="sg" role="group" aria-label="tool"><button data-tool="view" title="turn the view (markers can still be dragged)">Turn</button><button data-tool="remove" title="click the map: take that domain out of the mask">Remove</button><button data-tool="keep" title="click the map: hold that domain in the mask (alone: only the marked domains stay)">Keep</button><button data-tool="erase" title="brush: drag on the map to paint density out of the mask (the map itself is kept)">Trim mask</button><button data-tool="paint" title="brush: drag on the map to paint density back into the mask">Paint back</button><button data-tool="eraser" title="a sphere you place, move and size: erase the map's density inside or outside it; the mask is then made on the erased map (E)">Erase density</button></span>
          <span class="sg" id="me-kind" role="group" aria-label="what a marker takes"><button data-kind="domain" title="the whole domain, cut from the rest at its neck">Domain</button><button data-kind="sphere" title="only a ball of the radius">Sphere</button></span>
          <label id="me-radl">Radius <input type="range" id="me-rad" min="1" max="80" step="1" aria-label="radius in Å"><b id="me-radv" style="min-width:36px;text-align:right"></b></label>
          <span class="me-ers" id="me-ers" hidden><button class="q quiet" id="me-near" title="pull the sphere nearer, toward you (Shift+wheel up)">Nearer</button><button class="q quiet" id="me-deep" title="push the sphere deeper into the map, away from you (Shift+wheel down)">Deeper</button><span class="me-dep" id="me-depv"></span>
            <button class="go" id="me-ein" title="set the map to 0 inside the sphere (I; one step: Undo takes it back)">Erase inside</button><button class="go" id="me-eout" title="set the map to 0 everywhere outside the sphere (O; one step: Undo takes it back); hovered: the preview shows what goes">Erase outside</button></span>
          <button class="q quiet" id="me-undo" title="undo (Ctrl+Z)">Undo</button><button class="q quiet" id="me-redo" title="redo (Ctrl+Shift+Z)">Redo</button>
          <label title="hide the density the mask leaves out, so what lies behind it can be marked or painted"><input type="checkbox" id="me-hide"> Hide cut-off</label>
        </div>
        <div class="me-tools" id="me-tools">
          <div class="r"><span>Map level</span><input type="range" id="me-lv" min="0" max="1000" aria-label="the map's display threshold"><b id="me-lvv" style="min-width:44px;text-align:right"></b></div>
          <div class="r"><span></span><span id="me-lvp" style="display:flex;gap:4px;flex-wrap:wrap"></span></div>
          <div class="r"><span>Mask</span><label class="me-chk" style="margin:0"><input type="checkbox" id="me-show" checked> shell</label>
            <select id="me-col" aria-label="colour the map" title="colour the map's surface"><option value="none">plain map</option><option value="mask">coloured by the mask</option><option value="seg">coloured by segment</option></select></div>
          <div class="r"><span>Cut</span><select id="me-cut" title="cut the map open at a plane across the view, or show only that plane: grey density, blue the map's level, orange the mask's edge (0.5)">
            <option value="surface">whole map</option><option value="cut">cut open</option><option value="section">section</option></select></div>
          <div class="r" id="me-depr" hidden><span>Depth</span><input type="range" id="me-dep" min="-1000" max="1000" value="0" aria-label="depth of the cut"></div>
          <div class="r"><span>View along</span><button data-ax="z">z</button><button data-ax="y">y</button><button data-ax="x">x</button>
            <select id="me-light" aria-label="lighting" style="flex:0 0 74px"><option value="simple">simple</option><option value="soft">soft</option><option value="full">full</option></select></div>
        </div></div>
      <aside class="me-side" id="me-side"><div class="muted">opening the map…</div></aside></div>`;
  document.body.appendChild(ov);
  const prevFocus = document.activeElement;
  let viewer = null, E = null, S = null, H = null, mapAb = null, mapHead = null, mapOff = 0, level = null, gen = 0;
  let inflight = false, pending = false, timer = 0, lastKey = null, lastMask = null, lastSeg = null, picking = null, dirty = false;
  let tool = 'view', markKind = 'domain', stroke = null, dragM = null, hover = null, selMark = -1, undoS = [], redoS = [];
  const radii = {domain: 5, sphere: 20, brush: 12, eraser: 15};
  const G = window.CelerisEraseGeom || null;         // the eraser's arithmetic (web/erasegeom.js; missing: no eraser)
  const NO_GEOM = 'the eraser\'s script (erasegeom.js) did not load: erased density is not shown on this map and the eraser is off (reload the page); the saved mask still erases it';
  let eraser = null, eDrag = null;                 // the eraser's sphere {xyz (Å), push (Å moved along the view)}; its drag
  let mapOrig = null, erasedKey = '', erasedBytes = null;     // the shown map's bytes as read, and as erased
  const pv = {field: null, box: null, mode: 'inside', key: '', raf: 0, wheel: 0, later: 0};   // the eraser's preview (a colour field)
  let closed = false, base = null, asking = false, handle = null;
  const onResize = () => drawHist();
  const ac = new AbortController();                // the map / preview requests: cut off when the editor closes
  // the settings as the user left them (an automatic threshold is the server's, not a change)
  const mine = () => S ? JSON.stringify(Object.assign({}, S, S.thr_mode === 'value' ? {} : {threshold: null})) : null;
  const changed = () => !!S && base !== null && mine() !== base || !!$q('#me-lab', ov).value.trim();
  const close = () => {
    if (closed) return;
    closed = true; gen++; clearTimeout(timer); pending = false;
    try { ac.abort(); } catch (e) {}                 // (the server finishes a recompute it started; its answer is dropped)
    if (viewer) { viewer.onFrame = null; viewer.dispose(); } viewer = null; ov.remove();
    document.removeEventListener('keydown', onKey); window.removeEventListener('resize', onResize);
    if (window.CelerisMaskEdit.current === handle) window.CelerisMaskEdit.current = null;
    if (prevFocus && prevFocus.focus && prevFocus.isConnected) prevFocus.focus();
  };
  // Back / Esc: out without saving; asked first when the mask was changed
  const leave = async () => {
    if (closed || asking) return;
    if (changed()) {
      asking = true;
      const ok = typeof ask === 'function' ? await ask('Leave the mask editor? The changes to this mask are not saved.', {ok: 'Leave without saving', cancel: 'Stay', danger: true})
        : window.confirm('Leave the mask editor? The changes to this mask are not saved.');
      asking = false;
      if (!ok) return;
    }
    close();
  };
  const onKey = e => {
    if (asking || (e.target && e.target.closest && e.target.closest('dialog'))) return;     // (ask's own Esc)
    const ae = document.activeElement || {}, typing = /^(SELECT|TEXTAREA)$/.test(ae.tagName || '') || (ae.tagName === 'INPUT' && !/^(range|checkbox|radio|button)$/.test(ae.type));
    if (e.key === 'Escape') { e.preventDefault(); if (picking) { picking = null; legend(); } else if (tool !== 'view') setTool('view'); else leave(); }
    else if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z') && !typing) { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    else if ((e.ctrlKey || e.metaKey) && e.key === 'y' && !typing) { e.preventDefault(); redo(); }
    else if ((e.key === 'Delete' || e.key === 'Backspace') && !typing && selMark >= 0) { e.preventDefault(); delMark(selMark); }
    else if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey && E) {     // the eraser: E the tool, I / O erase
      if (e.repeat) { if (/^[eio]$/i.test(e.key)) e.preventDefault(); return; }         // (a held key: one press)
      const k = e.key.toLowerCase();
      if (k === 'e') { e.preventDefault(); setTool(tool === 'eraser' ? 'view' : 'eraser'); }
      else if ((k === 'i' || k === 'o') && tool === 'eraser') { e.preventDefault(); eraseNow(k === 'i' ? 'inside' : 'outside'); }
    }
  };
  document.addEventListener('keydown', onKey);
  $q('#me-x', ov).onclick = leave;
  const status = (t, busy) => { const el = $q('#me-st', ov); el.textContent = t; el.classList.toggle('busy', !!busy); };

  // the maps (Create mask's map input: every finished job with a map; classes inside their card)
  let cands = [];
  try { cands = (await getJSON('/api/project/candidates?type=MaskCreate&input=map')).filter(c => c.map); } catch (e) { cands = []; }
  const sel = $q('#me-map', ov), csel = $q('#me-cls', ov);
  const jobOf = ref => String(ref || '').split(':')[0];
  const label = c => `${String(c.id).padStart(3, '0')} · ${((typeof types !== 'undefined' && types[c.type]) || {}).name || c.type}${c.label ? ' · ' + c.label : ''}${c.resolution_a ? ' · ' + c.resolution_a + ' Å' : ''}`;
  sel.innerHTML = '<option value="">choose a map…</option>' + cands.map(c => `<option value="${c.id}">${escH(label(c))}</option>`).join('');
  const fillCls = (id, k) => {
    const c = cands.find(x => String(x.id) === String(id));
    const cl = c && c.classes && c.classes.length ? c.classes : null;
    csel.hidden = !cl;
    csel.innerHTML = cl ? cl.map(x => `<option value="${x.cls}">class ${x.cls}${x.particles ? ' · ' + (+x.particles).toLocaleString() : ''}${x.resolution_a ? ' · ' + (+x.resolution_a).toFixed(1) + ' Å' : ''}</option>`).join('') : '';
    if (cl) csel.value = String(k || (cl.slice().sort((a, b) => (b.particles || 0) - (a.particles || 0))[0] || {}).cls);
  };
  const refNow = () => sel.value ? sel.value + (!csel.hidden && csel.value ? ':' + csel.value : '') : '';
  if (o.ref) { const [jid, k] = String(o.ref).split(':'); if (!cands.some(c => String(c.id) === String(+jid))) sel.insertAdjacentHTML('beforeend', `<option value="${+jid}">${escH(String(+jid).padStart(3, '0'))}</option>`); sel.value = String(+jid); fillCls(+jid, k); }
  sel.onchange = () => { fillCls(sel.value); if (sel.value) start(refNow(), null); };
  csel.onchange = () => start(refNow(), S);

  // the viewer
  try {
    viewer = CelerisVolume.create($q('#me-c', ov), {bg: '#000000'});
    viewer.setStyle('default');
    let lt = 'soft'; try { lt = localStorage.getItem('celeris-v3-light') || 'soft'; } catch (e) {}
    $q('#me-light', ov).value = lt; viewer.setLighting(lt);
  } catch (e) { $q('#me-side', ov).innerHTML = `<div class="warn err">${escH(e.message)}</div>`; return; }
  $q('#me-light', ov).onchange = e => viewer.setLighting(e.target.value);
  ov.querySelectorAll('[data-ax]').forEach(b => b.onclick = () => viewer.view(b.dataset.ax));
  const cut = () => { const m = $q('#me-cut', ov).value; $q('#me-depr', ov).hidden = m === 'surface'; viewer.setCut(m, +$q('#me-dep', ov).value / 1000); };
  $q('#me-cut', ov).onchange = cut; $q('#me-dep', ov).oninput = cut;
  $q('#me-show', ov).onchange = () => { viewer.setMask($q('#me-show', ov).checked); legend(); };
  $q('#me-col', ov).onchange = () => { if ($q('#me-col', ov).value === 'seg' && S && !S.n_segments) { S.n_segments = 12; drawSide(); } schedule(0); };
  const lvOf = v => mapHead.min + (mapHead.max - mapHead.min) * v / 1000;
  const setLevel = v => {
    level = v; viewer.setLevel(v);
    $q('#me-lv', ov).value = Math.round(1000 * (v - mapHead.min) / (mapHead.max - mapHead.min));
    $q('#me-lvv', ov).textContent = +(+v).toPrecision(3);
  };
  $q('#me-lv', ov).oninput = e => { setLevel(lvOf(+e.target.value)); schedule(140, true); };
  // a click (not a drag) on the map while picking: the region's centre there
  let down = null;
  const cv = $q('#me-c', ov);
  cv.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  cv.addEventListener('pointerup', e => {
    if (!picking && (tool === 'remove' || tool === 'keep') && down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) <= 4 && !e.shiftKey && e.button === 0) { placeMark(e); return; }
    if (!picking && tool === 'eraser' && down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) <= 4 && !e.shiftKey && e.button === 0) { placeEraser(e); return; }
    if (!picking || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const p = viewer.pick(e.clientX, e.clientY);
    if (!p) { status('nothing under the pointer: click on the map'); return; }
    const off = E.offset_xyz || [0, 0, 0];
    const a = p.vox.map((v, k) => +((v + off[k]) * p.apix).toFixed(1));     // Å from the corner, voxel i at i x pixel size (masking._region)
    const r = S[picking.kind][picking.i], pr = parseRegion(r);
    if (pr) {
      const v = pr.vals.slice();
      if (pr.shape === 'sphere') { v[0] = a[0]; v[1] = a[1]; v[2] = a[2]; }
      else if (pr.shape === 'cylinder') { v[0] = a[0]; v[1] = a[1]; }
      else { const hx = (v[3] - v[0]) / 2, hy = (v[4] - v[1]) / 2, hz = (v[5] - v[2]) / 2; v.splice(0, 6, a[0] - hx, a[1] - hy, a[2] - hz, a[0] + hx, a[1] + hy, a[2] + hz); }
      S[picking.kind][picking.i] = pr.shape + ' ' + v.map(x => +(+x).toFixed(1)).join(' ');
    }
    picking = null; dirty = true; drawSide(); legend(); schedule(0);
  });

  // ------------------------------------------------------------------------------------------ markers and brush
  // A from the map's corner <-> the viewer's box (as modeloverlay's drawExtra): one voxel of the cube a job works in, at i x pixel size
  const view = $q('#me-view', ov), ovl = $q('#me-ovl', ov);
  const geom = () => {
    const h = viewer && viewer.head; if (!h || !E) return null;
    const sh = h.shape, m = Math.max(...sh);
    return {ext: [sh[2] / m, sh[1] / m, sh[0] / m], cs: h.crop_start || [0, 0, 0], cz: h.crop_size || [h.crop, h.crop, h.crop], off: E.offset_xyz || [0, 0, 0], apix: +E.apix};
  };
  function toScreen(A) {
    const g = geom(), cam = viewer && viewer.camera(); if (!g || !cam || !cam.w) return null;
    const P = [0, 1, 2].map(k => ((A[k] / g.apix - g.off[k] + 0.5 - g.cs[2 - k]) / g.cz[2 - k] - 0.5) * g.ext[k] - (cam.ctr || [0, 0, 0])[k]);
    const r = cam.rot, asp = cam.w / cam.h, W = ovl.clientWidth, Ht = ovl.clientHeight;
    const c0 = r[0] * P[0] + r[1] * P[1] + r[2] * P[2], c1 = r[3] * P[0] + r[4] * P[1] + r[5] * P[2], c2 = r[6] * P[0] + r[7] * P[1] + r[8] * P[2];
    const tp = (cam.dist - c2) / (cam.focal || 1.8);
    if (tp <= 1e-4) return null;
    return {x: ((c0 + cam.pan[0]) / (tp * asp) + 1) / 2 * W, y: (1 - (c1 + cam.pan[1]) / tp) / 2 * Ht, perA: Ht / (2 * tp) * g.ext[0] / (g.cz[2] * g.apix)};
  }
  const pickA = e => {
    const p = viewer.pick(e.clientX, e.clientY), g = geom();
    return p && g ? p.vox.map((v, k) => +((v + g.off[k]) * g.apix).toFixed(1)) : null;
  };
  const marks = () => (S && S.markers ? S.markers.map(parseMark) : []);
  const editState = () => JSON.stringify({markers: S.markers || [], strokes: S.strokes || [], erase: S.erase || []});
  const pushUndo = () => { undoS.push(editState()); if (undoS.length > 200) undoS.shift(); redoS = []; };
  function edited() {
    dirty = true;
    if ($q('#me-col', ov).value === 'none' && ((S.markers || []).length || (S.strokes || []).length)) { $q('#me-col', ov).value = 'mask'; }
    applyErase();                                  // erased density gone from the view now, before the server answers
    drawMarks(); drawOverlay(); schedule(0);
  }
  function undo() { if (!undoS.length) return; redoS.push(editState()); Object.assign(S, JSON.parse(undoS.pop())); selMark = -1; edited(); }
  function redo() { if (!redoS.length) return; undoS.push(editState()); Object.assign(S, JSON.parse(redoS.pop())); selMark = -1; edited(); }
  function placeMark(e) {
    const a = pickA(e);
    if (!a) { status('nothing under the pointer: click on the map'); return; }
    pushUndo();
    S.markers = (S.markers || []).concat([fmtMark({action: tool, mode: markKind, xyz: a, r: radii[markKind]})]);
    selMark = S.markers.length - 1;
    edited();
  }
  function delMark(i) { pushUndo(); S.markers = S.markers.filter((_, k) => k !== i); selMark = -1; edited(); }
  function hitMark(e) {
    const rc = ovl.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top;
    let best = -1, bd = Infinity;
    marks().forEach((m, i) => {
      const s = toScreen(m.xyz); if (!s) return;
      const d = Math.hypot(s.x - x, s.y - y), reach = Math.max(9, Math.min(16, m.r * s.perA));
      if (d <= reach && d < bd) { bd = d; best = i; }
    });
    return best;
  }
  const brushR = () => radii.brush;
  function addPoint(e) {
    const a = pickA(e); if (!a) return;
    const R = brushR(), cur = stroke.cur, last = cur[cur.length - 1];
    if (!last) { cur.push([...a, R]); }
    else {
      const d = Math.hypot(a[0] - last[0], a[1] - last[1], a[2] - last[2]);
      if (d >= 0.5 * R) {
        if (d > 3 * R) { stroke.parts.push(stroke.cur); stroke.cur = [[...a, R]]; }    // the surface jumped: a new stroke
        else cur.push([...a, R]);
      }
    }
    drawOverlay();
  }
  view.addEventListener('pointerdown', e => {
    if (e.target !== cv || !E || e.shiftKey || picking) return;
    if (e.button === 2) { const i = hitMark(e); if (i >= 0) { e.stopPropagation(); delMark(i); } return; }
    if (e.button !== 0) return;
    if (tool === 'eraser') {                       // on the sphere: drag it across the view at its depth; else turn
      const c = eraser && toCam(eraser.xyz), rc = ovl.getBoundingClientRect();
      if (c && onSphere(e, c, rc)) {
        e.stopPropagation(); e.preventDefault(); eDrag = {c2: c.c[2], dx: e.clientX - rc.left - c.sx, dy: e.clientY - rc.top - c.sy, x0: e.clientX, y0: e.clientY}; view.setPointerCapture(e.pointerId);
      }
      return;
    }
    const brushing = tool === 'erase' || tool === 'paint', i = brushing ? -1 : hitMark(e);
    if (i >= 0) {
      e.stopPropagation(); e.preventDefault(); selMark = i; dragM = {i, moved: false}; view.setPointerCapture(e.pointerId); drawMarks(); drawOverlay();
    } else if (brushing) {
      e.stopPropagation(); e.preventDefault(); stroke = {action: tool === 'erase' ? 'remove' : 'keep', parts: [], cur: []}; view.setPointerCapture(e.pointerId); addPoint(e);
    }
  }, true);
  view.addEventListener('pointermove', e => {
    if (eDrag) {
      e.stopPropagation();
      if (!eDrag.moved && Math.hypot(e.clientX - eDrag.x0, e.clientY - eDrag.y0) <= 4) return;     // (a click, so far)
      eDrag.moved = true;
      const rc = ovl.getBoundingClientRect(), a = fromScreen(e.clientX - rc.left - eDrag.dx, e.clientY - rc.top - eDrag.dy, eDrag.c2);
      if (a) { eraser.xyz = a; drawOverlay(); }
      return;
    }
    if (dragM) {
      e.stopPropagation();
      const a = pickA(e); if (!a) return;
      if (!dragM.moved) { pushUndo(); dragM.moved = true; }
      const m = marks()[dragM.i]; m.xyz = a; S.markers[dragM.i] = fmtMark(m); drawOverlay(); return;
    }
    if (stroke) { e.stopPropagation(); addPoint(e); return; }
    if (tool !== 'view' && !e.buttons && e.target === cv && E) { hover = pickA(e); drawOverlay(); }
  }, true);
  const endDrag = e => {
    if (eDrag) {                                   // a click without a drag, on the sphere: the sphere to that point
      const click = !eDrag.moved;
      eDrag = null; e.stopPropagation();
      if (click && e.type === 'pointerup') placeEraser(e); else drawOverlay();
      return;
    }
    if (dragM) { const moved = dragM.moved; dragM = null; e.stopPropagation(); if (moved) edited(); }
    else if (stroke) {
      e.stopPropagation();
      const parts = stroke.parts.concat([stroke.cur]).filter(x => x.length), act = stroke.action; stroke = null;
      if (parts.length) { pushUndo(); S.strokes = (S.strokes || []).concat(parts.map(pts => act + ' ' + pts.flat().join(' '))); edited(); }
    }
  };
  view.addEventListener('pointerup', endDrag, true);
  view.addEventListener('pointercancel', endDrag, true);
  view.addEventListener('pointerleave', () => { if (hover) { hover = null; drawOverlay(); } });
  const zone = () => { if (viewer && E) viewer.setZone($q('#me-hide', ov).checked && tool !== 'paint' && lastMask ? lastMask : null); };
  function setTool(t) {
    if (t === 'eraser' && !G) { status(NO_GEOM); return; }
    const was = tool;
    tool = t; picking = null; hover = null;
    if (was === 'eraser' && t !== 'eraser') {      // the preview off, the page's own colouring back
      previewOff();
      if ($q('#me-col', ov).value !== 'none' && lastMask) show(lastMask, lastSeg, $q('#me-col', ov).value);
    } else if (t === 'eraser' && was !== 'eraser' && lastMask && viewer && viewer.head && viewer.head.color && !viewer.head.color.field) {
      show(lastMask, lastSeg, 'none');             // (a payload coloured by the mask / segments: the preview needs the colour)
    }
    ov.querySelectorAll('[data-tool]').forEach(b => { b.classList.toggle('on', b.dataset.tool === t); b.setAttribute('aria-pressed', b.dataset.tool === t); });
    ov.querySelectorAll('[data-kind]').forEach(b => { b.classList.toggle('on', b.dataset.kind === markKind); b.setAttribute('aria-pressed', b.dataset.kind === markKind); });
    const marking = t === 'remove' || t === 'keep', brushing = t === 'erase' || t === 'paint', erasing = t === 'eraser';
    $q('#me-kind', ov).hidden = !marking; $q('#me-kind', ov).style.display = marking ? '' : 'none';
    $q('#me-radl', ov).style.display = marking || brushing || erasing ? '' : 'none';
    $q('#me-ers', ov).hidden = !erasing;
    if (erasing && !eraser && E) eraser = {xyz: boxCentre(), push: 0};      // first: at the box centre
    const R = erasing ? radii.eraser : brushing ? radii.brush : radii[markKind];
    $q('#me-rad', ov).max = erasing && E ? Math.max(80, Math.round(E.box * E.apix / 2)) : 80;
    $q('#me-rad', ov).value = R; $q('#me-radv', ov).textContent = R + ' Å';
    $q('#me-hint', ov).textContent = erasing ? 'click the map: the sphere into the density · drag its centre or rim to move it · wheel on it: radius · Shift+wheel: deeper / nearer · red: what would go · I: erase inside, O: erase outside · E or Esc: Turn'
      : marking ? `click the map to ${t} ${markKind === 'domain' ? 'a domain' : 'a sphere'} · drag to turn · drag a marker to move it, right-click to delete · Esc: Turn`
      : brushing ? `drag on the map to ${t === 'erase' ? 'paint density out of' : 'paint density back into'} the mask, at the surface under the pointer · shift-drag to move · wheel to zoom · Esc: Turn`
      : 'drag to rotate · shift-drag to move · wheel to zoom · double-click to reset · drag a marker to move it';
    cv.style.cursor = marking || erasing ? 'crosshair' : brushing ? 'none' : '';
    depthText(); zone(); drawOverlay(); legend(); previewSoon();
  }
  ov.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => setTool(b.dataset.tool));
  ov.querySelectorAll('[data-kind]').forEach(b => b.onclick = () => { markKind = b.dataset.kind; setTool(tool); });
  $q('#me-rad', ov).oninput = e => { const v = +e.target.value; if (tool === 'eraser') radii.eraser = v; else if (tool === 'erase' || tool === 'paint') radii.brush = v; else radii[markKind] = v; $q('#me-radv', ov).textContent = v + ' Å'; drawOverlay(); };
  $q('#me-near', ov).onclick = () => pushEraser(-Math.max(2, radii.eraser / 2));
  $q('#me-deep', ov).onclick = () => pushEraser(Math.max(2, radii.eraser / 2));
  // (the button let go of the focus after a click: Space / Enter then does not erase again)
  $q('#me-ein', ov).onclick = e => { eraseNow('inside'); if (e.detail > 0) e.currentTarget.blur(); };     // (a pointer's click:
  $q('#me-eout', ov).onclick = e => { eraseNow('outside'); if (e.detail > 0) e.currentTarget.blur(); };   // keyboard users keep the focus)
  const pvMode = m => { if (pv.mode !== m) { pv.mode = m; previewSoon(); legend(); } };
  $q('#me-eout', ov).onmouseenter = () => pvMode('outside'); $q('#me-eout', ov).onmouseleave = () => pvMode('inside');
  $q('#me-eout', ov).onfocus = () => pvMode('outside');
  $q('#me-eout', ov).onblur = e => { if (!e.currentTarget.matches(':hover')) pvMode('inside'); };
  // a press or the wheel on the sphere (erasegeom.grab: its centre handle or rim, inside it only while it is smaller
  // than 40 % of the view) moves / sizes it; anywhere else the view turns and zooms as always
  const onSphere = (e, c, rc) => G.grab(Math.hypot(e.clientX - rc.left - c.sx, e.clientY - rc.top - c.sy), radii.eraser * c.perA, rc.width, rc.height);
  const maxR = () => Math.max(80, Math.round(E.box * E.apix / 2));
  // the wheel with the eraser: on the sphere its radius, with Shift its depth; elsewhere the viewer's zoom
  view.addEventListener('wheel', e => {
    if (tool !== 'eraser' || !eraser || !E) return;
    const d = e.deltaY || e.deltaX; if (!d) return;
    pv.wheel = Date.now();
    const c = toCam(eraser.xyz), rc = ovl.getBoundingClientRect();
    if (e.shiftKey) { e.preventDefault(); e.stopPropagation(); pushEraser(Math.sign(d) * Math.max(1, radii.eraser / 5)); return; }
    if (c && onSphere(e, c, rc)) {
      e.preventDefault(); e.stopPropagation();
      setEraserR(G.wheelRadius(radii.eraser, d < 0, maxR()));
    }
  }, {capture: true, passive: false});
  $q('#me-undo', ov).onclick = undo; $q('#me-redo', ov).onclick = redo;
  $q('#me-hide', ov).onchange = zone;
  // ------------------------------------------------------------------------------------------ the eraser
  // Å from the map's corner <-> the camera's frame (toScreen's arithmetic, both ways): c = R P, P the point in the
  // viewer's box units about its centre; tp = (dist - c2) / focal the screen's half height at that depth
  function toCam(A) {
    const g = geom(), cam = viewer && viewer.camera(); if (!g || !cam || !cam.w) return null;
    const P = [0, 1, 2].map(k => ((A[k] / g.apix - g.off[k] + 0.5 - g.cs[2 - k]) / g.cz[2 - k] - 0.5) * g.ext[k] - (cam.ctr || [0, 0, 0])[k]);
    const r = cam.rot, c = [0, 1, 2].map(i => r[3 * i] * P[0] + r[3 * i + 1] * P[1] + r[3 * i + 2] * P[2]);
    const tp = (cam.dist - c[2]) / (cam.focal || 1.8), W = ovl.clientWidth, Ht = ovl.clientHeight, asp = cam.w / cam.h;
    if (tp <= 1e-4) return null;
    return {c, tp, sx: ((c[0] + cam.pan[0]) / (tp * asp) + 1) / 2 * W, sy: (1 - (c[1] + cam.pan[1]) / tp) / 2 * Ht,
            perA: Ht / (2 * tp) * g.ext[0] / (g.cz[2] * g.apix), unit: g.ext[0] / (g.cz[2] * g.apix)};
  }
  function fromCam(c) {
    const g = geom(), cam = viewer && viewer.camera(); if (!g || !cam) return null;
    const r = cam.rot, ctr = cam.ctr || [0, 0, 0];
    return [0, 1, 2].map(k => {
      const P = r[k] * c[0] + r[3 + k] * c[1] + r[6 + k] * c[2];         // R orthonormal: P = R^T c
      return +((((P + ctr[k]) / g.ext[k] + 0.5) * g.cz[2 - k] + g.cs[2 - k] - 0.5 + g.off[k]) * g.apix).toFixed(1);
    });
  }
  // the point under (sx, sy) on the overlay at the camera depth c2 (a drag keeps the sphere's depth)
  function fromScreen(sx, sy, c2) {
    const cam = viewer && viewer.camera(); if (!cam || !cam.w) return null;
    const tp = (cam.dist - c2) / (cam.focal || 1.8), asp = cam.w / cam.h;
    if (tp <= 1e-4) return null;
    return fromCam([(2 * sx / ovl.clientWidth - 1) * tp * asp - cam.pan[0], (1 - 2 * sy / ovl.clientHeight) * tp - cam.pan[1], c2]);
  }
  const boxCentre = () => { const c = +((E.box / 2) * E.apix).toFixed(1); return [c, c, c]; };
  function depthText() {
    const el = $q('#me-depv', ov); if (!el) return;
    el.textContent = eraser ? `r ${radii.eraser} Å${eraser.push ? ` · ${eraser.push > 0 ? '+' : '−'}${Math.abs(eraser.push).toFixed(0)} Å deep` : ''}` : '';
  }
  // a click: the sphere's centre at the surface point under the pointer pushed in along the ray by the radius, so
  // one click + Erase inside takes a blob of about the sphere's size (kept inside the box)
  function placeEraser(e) {
    const a = pickA(e);
    if (!a) { status('nothing under the pointer: click on the map'); return; }
    const R = radii.eraser, cam = viewer.camera(), c = toCam(a);
    let xyz = a, t = 0;
    if (c && cam) {
      const b = fromCam(G.alongRay(c.c, cam, R * c.unit));               // R Å further along the ray
      if (b) {
        const u = b.map((v, k) => (v - a[k]) / R), top = (E.box - 1) * E.apix;
        t = R;
        for (let k = 0; k < 3; k++) {
          if (u[k] > 1e-9) t = Math.min(t, (top - a[k]) / u[k]);
          else if (u[k] < -1e-9) t = Math.min(t, -a[k] / u[k]);
        }
        t = Math.max(0, t);
        xyz = a.map((v, k) => +(v + u[k] * t).toFixed(1));
      }
    }
    eraser = {xyz, push: +t.toFixed(1)}; depthText(); drawOverlay();
  }
  // along the ray from the eye through the sphere's centre (it stays where it is on the screen): d > 0 deeper, Å
  function pushEraser(d) {
    if (!eraser) return;
    const c = toCam(eraser.xyz), cam = viewer && viewer.camera(); if (!c || !cam) return;
    const a = fromCam(G.alongRay(c.c, cam, d * c.unit)); if (!a) return;
    eraser.xyz = a; eraser.push += d; depthText(); drawOverlay();
  }
  function setEraserR(v) {
    radii.eraser = Math.max(1, Math.min(maxR(), Math.round(v)));
    if (tool === 'eraser') { $q('#me-rad', ov).value = radii.eraser; $q('#me-radv', ov).textContent = radii.eraser + ' Å'; }
    depthText(); drawOverlay();
  }
  function eraseNow(side) {
    if (!eraser || !S) return;
    pushUndo();
    S.erase = (S.erase || []).concat([`${side} ${eraser.xyz.map(x => +(+x).toFixed(1)).join(' ')} ${+radii.eraser}`]);
    edited();
  }
  // the shown map with the erased spheres at the value 0 (the byte setZone pulls to), in the Å frame
  // masking.erased_voxels uses (Å, map voxel i at i x pixel size): payload voxel i - the mean of a pooling cell - at
  // (crop_start + the cell's mean voxel + offset) x pixel size (erasegeom.axes)
  // The viewer's pick / toScreen place payload voxel i at the uniform texture frame (crop_start + (i + 0.5) crop / shape
  // - 0.5), the eraser and this overlay at the pooling cell's mean voxel: at a crop / shape ratio that is not whole the two
  // differ by up to ~0.4 file voxel. What the preview shows is what the job erases (both at the cell means), which is
  // what counts here; a typed or picked centre is used as given.
  function axesA() {                               // Å of the shown voxels' centres along z, y, x (erasegeom.axes)
    if (axesA.head !== mapHead) { axesA.head = mapHead; axesA.v = G.axes(mapHead, E.offset_xyz, +E.apix); }
    return axesA.v;
  }
  // The eraser's preview in 3D: a colour field on the shown grid (redwhiteblue at 0.5 = white: kept; 0 = red: what Erase
  // inside - or, while Erase outside is hovered, outside - would set to 0), so the sphere's cut through the density
  // shows on the surface at its depth. Uploaded whole when made or for "outside", else only the box the sphere left and
  // the box it entered (updateColorField), at most once per animation frame.
  const sphereBox = (xyz, r) => G.sphereBox(axesA(), xyz, r);
  const paintPreview = (f, box, xyz, r, out) => G.paint(f, mapHead.shape, axesA(), box, xyz, r, out);
  function previewNow() {
    pv.raf = 0;
    if (!viewer || !E || !mapHead || tool !== 'eraser' || !eraser) return;
    const key = JSON.stringify([eraser.xyz, radii.eraser, pv.mode]);
    if (key === pv.key) return;
    const hd = viewer.head, sh = mapHead.shape, size = sh[0] * sh[1] * sh[2], out = pv.mode === 'outside';
    const nb = sphereBox(eraser.xyz, radii.eraser), all = [0, 0, 0, sh[0], sh[1], sh[2]];
    const fresh = !pv.field || !(hd && hd.color && hd.color.field === 'eraser');
    if (fresh || out || pv.box === null) {
      if (!pv.field || pv.field.length !== size) pv.field = new Uint8Array(size);
      paintPreview(pv.field, all, eraser.xyz, radii.eraser, out);
      if (fresh) {
        if (!viewer.setColorField(pv.field, sh, {lo: 0, hi: 1, kind: 'eraser'})) return;    // (a payload's colour: not here)
        viewer.setColor(true); viewer.setColormap('redwhiteblue'); viewer.setColorRange(0, 1);
      } else viewer.updateColorField(pv.field, all);
      pv.box = out ? null : nb;
    } else {
      const b = pv.box.map((v, k) => (k < 3 ? Math.min(v, nb[k]) : Math.max(v, nb[k])));      // where it was and is
      paintPreview(pv.field, b, eraser.xyz, radii.eraser, false);
      viewer.updateColorField(pv.field, b, {moving: !!eDrag || Date.now() - pv.wheel < 400});
      pv.box = nb;
    }
    pv.key = key;
  }
  // a software renderer (SwiftShader: ~0.35 s a frame at 1100 x 900) draws the preview when a drag ends or the wheel
  // rests for 250 ms (the sphere itself follows the pointer on the overlay); a GPU every animation frame
  const previewSoon = () => {
    if (pv.raf || tool !== 'eraser' || !G) return;
    if (viewer && viewer.software && (eDrag || Date.now() - pv.wheel < 250)) {
      clearTimeout(pv.later); pv.later = setTimeout(previewSoon, 250); return;
    }
    pv.raf = requestAnimationFrame(previewNow);
  };
  function previewOff() {
    if (pv.raf) cancelAnimationFrame(pv.raf);
    clearTimeout(pv.later); pv.raf = 0; pv.key = ''; pv.box = null;
    const hd = viewer && viewer.head;
    if (hd && hd.color && hd.color.field === 'eraser') viewer.setColorField(null);
  }
  function erasedMap() {
    if (!G) { if ((S && S.erase || []).length) status(NO_GEOM); return (erasedBytes = mapOrig); }
    const k = JSON.stringify(G.parse(S && S.erase));
    if (k === erasedKey && erasedBytes) return erasedBytes;
    erasedKey = k;
    if (k === '[]') return (erasedBytes = mapOrig);
    const h = mapHead, z0 = Math.round(255 * Math.min(1, Math.max(0, -h.min / (h.max - h.min))));
    return (erasedBytes = G.erase(mapOrig, h.shape, axesA(), S.erase, z0));
  }
  function applyErase() {
    if (!viewer || !mapOrig) return;
    const before = erasedBytes, now = erasedMap();
    if (now === before) return;
    viewer.setData(now.slice()); zone();             // (a copy: the viewer keeps what it is given)
  }

  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function drawOverlay() {
    if (!viewer || !S) return;
    const dpr = window.devicePixelRatio || 1, W = ovl.clientWidth, Ht = ovl.clientHeight;
    if (ovl.width !== Math.round(W * dpr) || ovl.height !== Math.round(Ht * dpr)) { ovl.width = Math.round(W * dpr); ovl.height = Math.round(Ht * dpr); }
    const x = ovl.getContext('2d');
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, Ht);
    const bad = css('--bad') || '#e5534b', good = css('--good') || '#3fb950';
    const col = a => a === 'remove' ? bad : good;
    const line = (pts, c) => {
      const ss = pts.map(p => [toScreen(p), p[3]]).filter(s => s[0]);
      if (!ss.length) return;
      x.strokeStyle = c; x.fillStyle = c; x.globalAlpha = 0.28; x.lineCap = 'round'; x.lineJoin = 'round';
      x.lineWidth = Math.max(2, 2 * ss[0][1] * ss[0][0].perA);
      x.beginPath(); x.moveTo(ss[0][0].x, ss[0][0].y); ss.forEach(s => x.lineTo(s[0].x, s[0].y));
      if (ss.length === 1) x.lineTo(ss[0][0].x + 0.01, ss[0][0].y);
      x.stroke(); x.globalAlpha = 1;
    };
    (S.strokes || []).forEach(t => { const k = parseStroke(t); line(k.pts, col(k.action)); });
    if (stroke) stroke.parts.concat([stroke.cur]).forEach(p => line(p, stroke.action === 'remove' ? bad : good));
    for (const kind of ['exclude', 'include', 'within']) (S[kind] || []).forEach(t => {     // sphere regions, drawn as such
      const r = parseRegion(t); if (!r || r.shape !== 'sphere' || r.vals.length !== 4) return;
      const s = toScreen(r.vals.slice(0, 3)); if (!s) return;
      x.setLineDash([3, 4]); x.lineWidth = 1.2; x.strokeStyle = kind === 'exclude' ? bad : kind === 'include' ? good : '#aab1bd';
      x.beginPath(); x.arc(s.x, s.y, Math.max(3, r.vals[3] * s.perA), 0, 7); x.stroke(); x.setLineDash([]);
    });
    ((H && H.auto_seeds) || []).forEach(a => {      // what a mark on one side was cut against
      const s = toScreen(a.xyz); if (!s) return;
      x.strokeStyle = col(a.action); x.lineWidth = 1.5; x.globalAlpha = 0.75;
      x.beginPath(); x.moveTo(s.x, s.y - 6); x.lineTo(s.x + 6, s.y); x.lineTo(s.x, s.y + 6); x.lineTo(s.x - 6, s.y); x.closePath(); x.stroke(); x.globalAlpha = 1;
    });
    marks().forEach((m, i) => {
      const s = toScreen(m.xyz); if (!s) return;
      const c = col(m.action);
      x.strokeStyle = c; x.lineWidth = i === selMark ? 2.5 : 1.6;
      x.setLineDash(m.mode === 'sphere' ? [5, 3] : []);
      x.beginPath(); x.arc(s.x, s.y, Math.max(5, m.r * s.perA), 0, 7); x.stroke(); x.setLineDash([]);
      x.fillStyle = c; x.beginPath(); x.arc(s.x, s.y, 3.5, 0, 7); x.fill();
      x.font = '700 12px sans-serif'; x.lineWidth = 3; x.strokeStyle = 'rgba(0,0,0,.85)'; x.strokeText(String(i + 1), s.x + 7, s.y - 7); x.fillText(String(i + 1), s.x + 7, s.y - 7);
    });
    if (tool === 'eraser') {
      previewSoon();
      (S.erase || []).forEach(t => {               // the spheres erased so far, faint
        const p = String(t).replace(/,/g, ' ').trim().split(/\s+/), s = p.length === 5 ? toScreen(p.slice(1, 4).map(Number)) : null; if (!s) return;
        x.setLineDash([2, 4]); x.lineWidth = 1; x.strokeStyle = p[0].toLowerCase() === 'outside' ? '#7fb2ff' : bad; x.globalAlpha = 0.6;
        x.beginPath(); x.arc(s.x, s.y, Math.max(3, +p[4] * s.perA), 0, 7); x.stroke(); x.setLineDash([]); x.globalAlpha = 1;
      });
      const c = eraser && toCam(eraser.xyz);
      if (c) {                                     // the eraser: a see-through sphere, shaded as lit from the upper left
        const R = Math.max(4, radii.eraser * c.perA), g = x.createRadialGradient(c.sx - 0.35 * R, c.sy - 0.4 * R, 0.1 * R, c.sx, c.sy, R);
        g.addColorStop(0, 'rgba(255,236,236,0.42)'); g.addColorStop(0.55, 'rgba(229,83,75,0.22)'); g.addColorStop(1, 'rgba(150,30,25,0.34)');
        x.fillStyle = g; x.beginPath(); x.arc(c.sx, c.sy, R, 0, 7); x.fill();
        x.strokeStyle = 'rgba(255,190,185,0.9)'; x.lineWidth = eDrag ? 2.2 : 1.4; x.beginPath(); x.arc(c.sx, c.sy, R, 0, 7); x.stroke();
        x.globalAlpha = 0.45; x.lineWidth = 1; x.beginPath(); x.ellipse(c.sx, c.sy, R, 0.3 * R, 0, 0, 7); x.stroke(); x.globalAlpha = 1;
        x.strokeStyle = '#fff'; x.lineWidth = 1.2; x.beginPath(); x.moveTo(c.sx - 5, c.sy); x.lineTo(c.sx + 5, c.sy); x.moveTo(c.sx, c.sy - 5); x.lineTo(c.sx, c.sy + 5); x.stroke();
      }
    }
    if (hover && tool !== 'view' && tool !== 'eraser') {
      const s = toScreen(hover);
      if (s) {
        const R = tool === 'erase' || tool === 'paint' ? radii.brush : radii[markKind], c = tool === 'remove' || tool === 'erase' ? bad : good;
        x.strokeStyle = c; x.lineWidth = 1.5; x.beginPath(); x.arc(s.x, s.y, Math.max(3, R * s.perA), 0, 7); x.stroke();
      }
    }
  }
  function drawMarks() {
    const el = $q('#me-marks', ov); if (!el) return;
    const ms = marks(), st = (S.strokes || []).map(parseStroke);
    $q('#me-undo', ov).disabled = !undoS.length; $q('#me-redo', ov).disabled = !redoS.length;
    const pts = st.reduce((a, k) => a + k.pts.length, 0);
    el.innerHTML = (ms.length ? ms.map((m, i) => `<div class="me-mark ${i === selMark ? 'sel' : ''}" data-i="${i}">
        <i class="${m.action === 'remove' ? 'rm' : 'kp'}">${i + 1}</i>
        <select data-f="action" aria-label="what the marker does"><option value="remove" ${m.action === 'remove' ? 'selected' : ''}>remove</option><option value="keep" ${m.action === 'keep' ? 'selected' : ''}>keep</option></select>
        <select data-f="mode" aria-label="what the marker takes"><option value="domain" ${m.mode === 'domain' ? 'selected' : ''}>domain</option><option value="sphere" ${m.mode === 'sphere' ? 'selected' : ''}>sphere</option></select>
        <input data-f="r" type="number" min="0" step="1" value="${+m.r}" title="${m.mode === 'domain' ? 'the marked density around the point (Å): small, not across a neck' : 'radius of the ball (Å)'}" aria-label="radius in Å">
        <span class="pos" title="Å from the map's corner">${m.xyz.map(v => v.toFixed(0)).join(', ')}</span>
        <button data-f="del" title="delete this marker" aria-label="delete">✕</button></div>`).join('')
      : '<div class="me-help">Choose <b>Remove</b> under the map and click a domain: it comes out whole, cut from the rest at its neck. If too much goes, click <b>Keep</b> on what must stay; if a part stays (a Fab\'s far lobe), <b>Remove</b> it too. <b>Erase density</b> erases the map itself inside or outside a sphere you place, before the threshold (for a map whose parts need different thresholds).</div>')
      + (st.length ? `<div class="me-mark" style="grid-template-columns:minmax(0,1fr) auto"><span class="muted">${st.length} brush stroke${st.length > 1 ? 's' : ''} (${pts} points)</span><button id="me-clrs" title="delete all brush strokes">Clear</button></div>` : '')
      + (H && H.removed_a3 ? `<div class="me-help">${fmtV(H.removed_a3)} of the density taken out by these.</div>` : '')
      + (S.erase || []).map((t, i) => { const p = String(t).replace(/,/g, ' ').trim().split(/\s+/);
          return `<div class="me-mark" data-e="${i}" style="grid-template-columns:20px minmax(0,1fr) auto"><i class="rm">⌫</i><span class="pos" title="Å from the map's corner">map erased ${escH((p[0] || '').toLowerCase())} the sphere at ${p.slice(1, 4).map(v => (+v).toFixed(0)).join(', ')} Å, r ${escH(p[4] || '')} Å</span><button data-f="edel" title="put this density back" aria-label="put back">✕</button></div>`; }).join('')
      + ((S.erase || []).length && !G ? `<div class="me-help warn">${escH(NO_GEOM)}</div>` : '')
      + ((S.erase || []).length ? `<div class="me-help">${H && H.erased_a3 ? fmtV(H.erased_a3) + ' of the density above the threshold erased from the map; ' : ''}the mask is made on the erased map.</div>` : '');
    el.querySelectorAll('.me-mark[data-i]').forEach(row => {
      const i = +row.dataset.i, put = fn => { pushUndo(); const m = parseMark(S.markers[i]); fn(m); S.markers[i] = fmtMark(m); edited(); };
      $q('[data-f=action]', row).onchange = e => put(m => { m.action = e.target.value; });
      $q('[data-f=mode]', row).onchange = e => put(m => { m.mode = e.target.value; });
      $q('[data-f=r]', row).onchange = e => put(m => { m.r = Math.max(0, +e.target.value || 0); });
      $q('[data-f=del]', row).onclick = () => delMark(i);
      row.onclick = ev => { if (ev.target.tagName !== 'BUTTON') { selMark = i; drawOverlay(); row.parentElement.querySelectorAll('.me-mark').forEach(r => r.classList.toggle('sel', r === row)); } };
    });
    const cl = $q('#me-clrs', el); if (cl) cl.onclick = () => { pushUndo(); S.strokes = []; edited(); };
    el.querySelectorAll('.me-mark[data-e]').forEach(row => { $q('[data-f=edel]', row).onclick = () => { pushUndo(); S.erase = S.erase.filter((_, k) => k !== +row.dataset.e); edited(); }; });
  }

  const legend = () => {
    const col = $q('#me-col', ov).value, on = $q('#me-show', ov).checked;
    let h = on ? '<span><i style="background:#ffc759"></i>the mask (its 0.5 level), see-through</span>' : '';
    if (col === 'mask' && tool !== 'eraser') h += '<span><i style="background:#3d5bb0"></i>map inside the mask · <i style="background:#f6e27a"></i>in the soft edge · <i style="background:#c8382f"></i>cut off</span>';
    if (col === 'seg' && tool !== 'eraser') h += '<span>map coloured by segment (the chips on the right)</span>';
    if (tool === 'eraser') h += `<span><i style="background:#ff2a2a"></i>density Erase ${pv.mode} would set to 0 (I: inside, O: outside)</span>`;
    if ($q('#me-cut', ov).value === 'section') h += '<span>section: grey density, blue the map level, orange the mask edge</span>';
    $q('#me-leg', ov).innerHTML = h || '<span>the map</span>';
    $q('#me-leg', ov).hidden = !h;
    const pk = $q('.me-pickn', ov); if (pk) pk.remove();
    if (picking) $q('#me-view', ov).insertAdjacentHTML('beforeend', '<div class="me-pickn">click on the map to put the region there · Esc: cancel</div>');
  };

  // ------------------------------------------------------------------------------------------ open a map
  async function start(ref, keep) {
    if (!ref) return;
    const g = ++gen;
    status('opening the map…', true); $q('#me-save', ov).disabled = true;
    $q('#me-side', ov).innerHTML = '<div class="muted">reading the map and its half maps…</div>';
    try {
      const [d, ab] = await Promise.all([getJSON(`/api/project/maskedit/open?ref=${encodeURIComponent(ref)}${o.job && !keep ? '&job=' + encodeURIComponent(o.job) : ''}`),
                                         getBin(withP(`/api/project/maskedit/map?ref=${encodeURIComponent(ref)}`), undefined, ac.signal)]);
      if (g !== gen || closed) return;
      E = d; mapAb = ab; [mapHead, mapOff] = head(ab); lastKey = null; lastMask = null;
      mapOrig = new Uint8Array(ab, mapOff, mapHead.shape[0] * mapHead.shape[1] * mapHead.shape[2]).slice(); erasedKey = ''; erasedBytes = null; eraser = null;
      S = Object.assign({}, d.suggestion.settings, keep || d.settings || o.settings || {});
      if (o.settings && !keep) for (const k of ['segments', 'include', 'exclude', 'within', 'markers', 'strokes', 'erase']) if (typeof S[k] === 'string') S[k] = k === 'segments' ? S[k].split(/[\s,;]+/).filter(Boolean).map(Number) : S[k].split(';').map(x => x.trim()).filter(Boolean);
      if (!S.thr_mode) S.thr_mode = +S.threshold ? 'value' : 'auto';
      base = mine();                                 // (another map: its own starting point)
      $q('#me-info', ov).textContent = `${d.job}${d.cls ? ' class ' + d.cls : ''} · box ${d.box} at ${(+d.apix).toFixed(3)} Å/px · ${(+d.resolution_a).toFixed(2)} Å${d.halves ? '' : ' · no half maps: noise from the solvent'}`;
      $q('#me-lv', ov).value = 500;
      level = mapHead.level;
      $q('#me-lvp', ov).innerHTML = Object.entries(mapHead.levels || {}).map(([k, v]) => `<button data-lvb="${v}" title="${k === 'clean' ? 'the level where the map is one piece' : k}">${escH(k)}</button>`).join('');
      ov.querySelectorAll('[data-lvb]').forEach(b => b.onclick = () => { setLevel(+b.dataset.lvb); schedule(0, true); });
      drawSide();
      await viewer.load(ab.slice(0));
      if (g !== gen || closed) return;
      setLevel(level);
      applyErase();                                 // a mask started from a job's settings: its erased density hidden
      viewer.setMask(true); legend();
      viewer.onFrame = drawOverlay; undoS = []; redoS = []; selMark = -1; setTool(tool); drawMarks();
      run();
    } catch (e) { if (g === gen && !closed) { status(''); $q('#me-side', ov).innerHTML = `<div class="warn err">${escH(e.message)}</div>`; } }
  }

  // ------------------------------------------------------------------------------------------ recompute
  const key = () => JSON.stringify([refNow(), S, $q('#me-col', ov).value]);
  function schedule(ms = 110, statsOnly = false) {
    clearTimeout(timer);
    if (!statsOnly) dirty = true;
    timer = setTimeout(() => run(statsOnly), ms);
  }
  async function run(statsOnly = false) {
    if (!E || closed) return;
    if (inflight) { pending = true; return; }
    const col = $q('#me-col', ov).value, k = key(), g = gen, t0 = performance.now();
    inflight = true;
    status(statsOnly ? 'measuring…' : 'recomputing…', true);
    try {
      // the same mask at another map level: only its numbers (the server keeps the last masks)
      const only = statsOnly && !!lastMask && lastKey === k;
      const ab = await getBin(withP('/api/project/maskedit/preview'), {ref: E.ref, settings: S, level, colour: col === 'seg', stats_only: only}, ac.signal);
      if (g !== gen || closed) return;
      const [h, off] = head(ab);
      const size = mapHead.shape[0] * mapHead.shape[1] * mapHead.shape[2];
      if (h.mask_bytes) {
        const mask = new Uint8Array(ab, off, size), seg = h.segments_bytes ? new Uint8Array(ab, off + size, size) : null;
        const same = lastMask && lastKey === k;
        lastMask = mask; lastSeg = seg; lastKey = k;
        if (!same) await show(mask, seg, col);
        if (g !== gen || closed) return;
      }
      H = h;
      if (S.thr_mode !== 'value') S.threshold = h.threshold;
      drawNumbers(); drawHist(); drawMarks(); drawOverlay();
      const ms = performance.now() - t0, sv = h.seconds;
      status(`${only ? 'measured' : sv.cached ? 'from memory' : 'recomputed'} in ${(ms / 1000).toFixed(2)} s (server ${sv.total.toFixed(2)} s, ${h.grid.grid}³ grid)`);
      $q('#me-save', ov).disabled = !h.core_volume_a3;
    } catch (e) { if (closed) return; status(''); const w = $q('#me-warn', ov); if (w) w.innerHTML = `<div>${escH(e.message)}</div>`; }
    finally { inflight = false; if (pending && !closed) { pending = false; run(); } }
  }
  // the map with the mask (and a colour volume): one payload as gallery.volume_payload builds it, loaded again
  async function show(mask, seg, col) {
    if (tool === 'eraser') col = 'none';           // (the eraser's preview takes the colour volume)
    const size = mask.length, hd = Object.assign({}, mapHead, {mask: {name: 'mask preview'}});
    let colour = null;
    if (col === 'mask') { colour = new Uint8Array(size); for (let i = 0; i < size; i++) colour[i] = 255 - mask[i]; hd.color = {name: 'mask', lo: 0, hi: 1, min: 0, max: 1}; }
    else if (col === 'seg' && seg) { colour = seg; hd.color = {name: 'segments', lo: 0, hi: 1, min: 0, max: 1}; }
    else delete hd.color;
    const hb = new TextEncoder().encode(JSON.stringify(hd));
    const out = new Uint8Array(4 + hb.length + size * (colour ? 3 : 2));
    new DataView(out.buffer).setUint32(0, hb.length, true);
    out.set(hb, 4);
    const used = erasedMap();
    out.set(used || new Uint8Array(mapAb, mapOff, size), 4 + hb.length);     // the map as erased
    if (colour) out.set(colour, 4 + hb.length + size);
    out.set(mask, 4 + hb.length + size * (colour ? 2 : 1));
    await viewer.load(out.buffer);
    if (closed || !viewer) return;
    if (mapOrig && erasedMap() !== used) viewer.setData(erasedMap().slice());   // (an erase pressed while it loaded)
    viewer.setLevel(level);
    viewer.setMask($q('#me-show', ov).checked);
    viewer.setColor(!!colour);
    if (colour) { viewer.setColormap(col === 'seg' ? 'turbo' : 'rdylbu'); viewer.setColorRange(0, 1); }
    zone();
    pv.key = ''; previewSoon();                    // (a new texture: the eraser's preview made again)
    legend();
  }

  // ------------------------------------------------------------------------------------------ the side panel
  function drawSide() {
    if (!E || !S) return;
    const sg = E.suggestion, lpMin = Math.max(E.lowpass_min_a, 2 * E.apix);
    const regs = ['within', 'include', 'exclude'].flatMap(kind => (S[kind] || []).map((r, i) => ({kind, i, r})));
    $q('#me-side', ov).innerHTML = `
      <div class="me-card"><h3>Suggested <button class="quiet" id="me-reset" style="padding:1px 8px" title="back to the suggested settings">Use the suggestion</button></h3>
        <div class="me-sug">${escH(sg.text)}.<br><span class="muted">The automatic mask, as the refinements make it: the half maps' difference is pure noise, so the threshold stands that many σ clear of it.</span></div></div>
      <div class="me-card"><h3>This mask <span class="muted" id="me-now"></span></h3><div class="me-kpi" id="me-kpi"></div><div class="me-warn" id="me-warn"></div></div>
      <div class="me-card"><h3>Take out or keep a domain</h3><div id="me-marks"></div></div>
      ${localCard()}
      <div class="me-card"><h3>Threshold <span class="muted">on the map low-passed to ${(+S.lowpass_a || sg.settings.lowpass_a).toFixed(1)} Å</span></h3>
        <canvas class="me-hist" id="me-hist" aria-label="histogram of the low-passed map; drag to set the threshold"></canvas>
        <div class="me-hn"><span id="me-hlo"></span><span>drag the line · log counts</span><span id="me-hhi"></span></div>
        <div class="me-row"><label for="me-sig">Noise σ</label><input type="range" id="me-sig" min="0.5" max="30" step="0.1"><input type="number" id="me-sign" step="0.1" min="0" aria-label="threshold in noise standard deviations"></div>
        <div class="me-row"><label for="me-thr">Map value</label><span class="me-mode" id="me-mode"></span><input type="number" id="me-thr" step="any" aria-label="threshold in map units"></div></div>
      <div class="me-card"><h3>Shape</h3>
        ${rowR('lowpass_a', 'Low-pass (Å)', lpMin, 30, 0.5, 'smoothing before the threshold: larger = a rounder, simpler outline')}
        ${rowR('extend_a', 'Extend (Å)', 0, 20, 0.5, 'the thresholded density grown by this much')}
        ${rowR('soft_a', 'Soft edge (Å)', 0, 25, 0.5, 'then a cosine fall-off this wide (wider: safer FSC)')}
        <div class="me-help">Lower than ${lpMin.toFixed(1)} Å needs a finer grid than the editor keeps; the job itself takes any.</div></div>
      <div class="me-card"><h3>Pieces</h3>
        <div class="me-row"><label for="me-maxp">Keep</label><select id="me-maxp">${[0, 1, 2, 3, 4, 5, 6, 8, 10].map(k => `<option value="${k}" ${+S.max_pieces === k ? 'selected' : ''}>${k ? 'the largest ' + k : 'every large piece'}</option>`).join('')}</select><span></span></div>
        ${rowR('keep_frac', 'Drop under', 0, 0.5, 0.01, 'pieces smaller than this share of the largest (dust)', true)}
        <label class="me-chk"><input type="checkbox" id="me-fill" ${S.fill_holes ? 'checked' : ''}> Fill holes <span class="muted">(cavities the solvent cannot reach)</span></label>
        <div class="me-help" id="me-pieces"></div></div>
      <div class="me-card"><h3>Regions <button class="quiet" id="me-addr" style="padding:1px 8px">+ Add</button></h3>
        ${regs.length ? regs.map(({kind, i, r}) => { const p = parseRegion(r) || {shape: 'sphere', vals: []}; return `<div class="me-reg" data-k="${kind}" data-i="${i}">
          <select data-f="kind" aria-label="what the region does">${[['within', 'keep within'], ['include', 'always in'], ['exclude', 'take out']].map(([v, l]) => `<option value="${v}" ${v === kind ? 'selected' : ''}>${l}</option>`).join('')}</select>
          <select data-f="shape" aria-label="shape">${Object.keys(REGION_SHAPES).map(v => `<option ${v === p.shape ? 'selected' : ''}>${v}</option>`).join('')}</select>
          <input data-f="vals" value="${escH(p.vals.join(' '))}" title="${REGION_SHAPES[p.shape].join(' ')} (Å from the box corner)" aria-label="${REGION_SHAPES[p.shape].join(' ')}">
          <button data-f="pick" title="click on the map to centre the region there">⌖</button><button data-f="del" title="remove this region" aria-label="remove">✕</button></div>`; }).join('')
          : '<div class="me-help">None. A sphere, box or cylinder (along z) to keep the mask within, always include or take out by its exact shape - e.g. a detergent belt. For a domain use the markers above: a region cuts only what lies inside it, and what it cuts off stays in the mask.</div>'}
        ${regs.length ? `<div class="me-help">Å from the box corner (${(E.box * E.apix).toFixed(0)} Å across): sphere x y z r · box x0 y0 z0 x1 y1 z1 · cylinder x y r z0 z1</div>` : ''}</div>
      <div class="me-card"><h3>Segments</h3>
        <div class="me-row"><label for="me-nseg">Split into</label><input type="range" id="me-nseg" min="0" max="30" step="1" value="${+S.n_segments}"><input type="number" id="me-nsegn" min="0" max="60" value="${+S.n_segments}" aria-label="number of segments"></div>
        <div class="me-help">The density is split around its strongest peaks. Choose <b>coloured by segment</b> on the map to see them; tick the ones to keep (none ticked: all). A weak domain may have no peak of its own, and the numbers change with the threshold: for a domain use the markers above.</div>
        <div class="me-segs" id="me-segs"></div></div>
      <div class="me-card"><label class="me-chk" style="margin:0"><input type="checkbox" id="me-inv" ${S.invert ? 'checked' : ''}> Invert <span class="muted">(everything else: for signal subtraction)</span></label></div>`;
    $q('#me-reset', ov).onclick = () => { pushUndo(); S = Object.assign({}, sg.settings); selMark = -1; drawSide(); edited(); };   // (erasures gone from the view too)
    // threshold: the noise sigma (follows the noise when the low-pass changes) or a map value (fixed)
    const sig = $q('#me-sig', ov), sign = $q('#me-sign', ov), thr = $q('#me-thr', ov);
    const setSig = k => { S.thr_mode = 'sigma'; S.sigma_level = +k; sig.value = k; sign.value = k; schedule(); modeText(); };
    sig.oninput = () => setSig(+sig.value); sign.onchange = () => setSig(+sign.value);
    thr.onchange = () => { if (thr.value === '') return; S.thr_mode = 'value'; S.threshold = +thr.value; schedule(0); modeText(); };
    for (const f of ['lowpass_a', 'extend_a', 'soft_a', 'keep_frac']) wireR(f);
    $q('#me-maxp', ov).onchange = e => { S.max_pieces = +e.target.value; schedule(0); };
    $q('#me-fill', ov).onchange = e => { S.fill_holes = e.target.checked; schedule(0); };
    $q('#me-inv', ov).onchange = e => { S.invert = e.target.checked; schedule(0); };
    const nseg = v => { S.n_segments = Math.max(0, Math.round(+v)); $q('#me-nseg', ov).value = S.n_segments; $q('#me-nsegn', ov).value = S.n_segments; S.segments = []; schedule(); };
    $q('#me-nseg', ov).oninput = e => nseg(e.target.value); $q('#me-nsegn', ov).onchange = e => nseg(e.target.value);
    $q('#me-addr', ov).onclick = () => {
      const c = (E.box * E.apix / 2).toFixed(1);
      S.exclude = (S.exclude || []).concat([`sphere ${c} ${c} ${c} ${(E.box * E.apix * 0.15).toFixed(1)}`]);    // click where it goes
      picking = {kind: 'exclude', i: S.exclude.length - 1}; drawSide(); legend(); schedule(0);
    };
    ov.querySelectorAll('.me-reg').forEach(row => {
      const kind = row.dataset.k, i = +row.dataset.i;
      const put = () => {
        const nk = $q('[data-f=kind]', row).value, sh = $q('[data-f=shape]', row).value;
        const vals = $q('[data-f=vals]', row).value.replace(/,/g, ' ').trim().split(/\s+/).filter(Boolean).map(Number);
        const want = REGION_SHAPES[sh].length, c = E.box * E.apix / 2;
        while (vals.length < want) vals.push(sh === 'box' ? (vals.length < 3 ? c - 30 : c + 30) : vals.length === 3 && sh === 'sphere' || vals.length === 2 && sh === 'cylinder' ? 30 : sh === 'cylinder' ? (vals.length === 3 ? 0 : E.box * E.apix) : c);
        const txt = sh + ' ' + vals.slice(0, want).join(' ');
        S[kind].splice(i, 1);
        S[nk] = (S[nk] || []).concat([txt]);
        drawSide(); schedule(0);
      };
      $q('[data-f=kind]', row).onchange = put; $q('[data-f=shape]', row).onchange = put; $q('[data-f=vals]', row).onchange = put;
      $q('[data-f=del]', row).onclick = () => { S[kind].splice(i, 1); drawSide(); schedule(0); };
      $q('[data-f=pick]', row).onclick = () => { picking = {kind, i}; legend(); };
    });
    wireLocal();
    modeText(); drawNumbers(); drawHist(); wireHist(); drawMarks();
  }
  // from the local resolution (masking.local_select / whole_score): the purpose, its share or cut, the Modes3D job
  const LOCAL_HELP = {off: 'the plain mask: every density above the threshold',
    core: 'the best-resolved share of the plain mask (local resolution at or below the cut): the most solid part, for a focused refinement',
    variable: 'the worst-resolved share, a little extended: flexible or partly occupied parts (local resolution cannot tell which; a Modes3D job gives the variance of its reproducible modes instead)',
    whole: 'the map low-passed region by region to its own local resolution, then thresholded: weak, poorly resolved parts kept - the region for Modes3D'};
  function localCard() {
    const p = S.local_res_mask || 'off', on = p !== 'off', cv = p === 'core' || p === 'variable';
    const opts = [['off', 'off'], ['core', 'most solid part'], ['variable', 'most variable part'], ['whole', 'whole particle, weak parts kept']];
    return `<div class="me-card"><h3>From the local resolution</h3>
        <div class="me-row"><label for="me-lr">Mask</label><select id="me-lr">${opts.map(([v, l]) => `<option value="${v}" ${v === p ? 'selected' : ''}>${l}</option>`).join('')}</select><span></span></div>
        <div class="me-help">${escH(LOCAL_HELP[p] || '')}.</div>
        ${cv ? `<div class="me-row" title="the share of the plain mask kept (0 = ${p === 'core' ? 50 : 30} %)"><label for="me-lrp">Share kept (%)</label><input type="range" id="me-lrp" min="0" max="95" step="1" value="${+S.local_res_percent || 0}"><input type="number" id="me-lrpn" min="0" max="95" step="1" value="${+S.local_res_percent || 0}" aria-label="share kept in percent"></div>
        <div class="me-row" title="a cut in the values' unit instead of the share (0: by the share)"><label for="me-lrc">Cut</label><span class="muted" id="me-lru"></span><input type="number" id="me-lrc" min="0" step="0.05" value="${+S.local_res_cut || 0}" aria-label="cut"></div>
        <div class="me-row" title="pieces of the selection smaller than this are dropped"><label for="me-lrm">Smallest piece (Å³)</label><span></span><input type="number" id="me-lrm" min="0" step="1000" value="${S.local_res_min_a3 == null ? 10000 : +S.local_res_min_a3}" aria-label="smallest piece in cubic Å"></div>
        <div class="me-row" title="a finished Modes3D job of this map: the per-voxel variance of its reproducible modes (half |cc| >= 0.5) instead of the local resolution"><label for="me-lrv">Modes3D job</label><span></span><input id="me-lrv" value="${escH(S.variability || '')}" placeholder="none" aria-label="Modes3D job number"></div>` : ''}
        ${on ? `<div class="me-row" title="a local-resolution map (a job number or an .mrc path); empty: this map's own, else a Sharpen job's, else computed from the half maps"><label for="me-lrf">Map</label><span></span><input id="me-lrf" value="${escH(S.local_res_map || '')}" placeholder="automatic" aria-label="local-resolution map"></div>
        <canvas class="me-hist" id="me-lrh" style="height:54px" aria-label="histogram of the values in the plain mask with the cut"></canvas>
        <div class="me-help" id="me-lrn"></div>` : ''}</div>`;
  }
  function wireLocal() {
    const sel = $q('#me-lr', ov); if (!sel) return;
    sel.onchange = () => { S.local_res_mask = sel.value; S.local_res_cut = 0; drawSide(); schedule(0); };
    const byShare = () => { S.local_res_cut = 0; const c = $q('#me-lrc', ov); if (c) c.value = 0; };
    const num2 = (id, f) => {
      const el = $q(id, ov); if (!el) return;
      el.onchange = () => {
        S[f] = Math.max(0, +el.value || 0);
        if (f === 'local_res_percent') { $q('#me-lrp', ov).value = S[f]; byShare(); }
        schedule(0);
      };
    };
    num2('#me-lrpn', 'local_res_percent'); num2('#me-lrc', 'local_res_cut'); num2('#me-lrm', 'local_res_min_a3');
    const r = $q('#me-lrp', ov);
    if (r) r.oninput = () => { S.local_res_percent = +r.value; $q('#me-lrpn', ov).value = r.value; byShare(); schedule(); };
    for (const [id, f] of [['#me-lrv', 'variability'], ['#me-lrf', 'local_res_map']]) {
      const el = $q(id, ov); if (el) el.onchange = () => { S[f] = el.value.trim(); schedule(0); };
    }
  }
  function drawLocal() {
    const lo = H && H.local, n = $q('#me-lrn', ov), c = $q('#me-lrh', ov);
    if (!n) return;
    if (!lo) { n.textContent = ''; return; }
    const u = lo.unit ? ' ' + lo.unit : '', f = v => v == null ? '–' : (+v).toPrecision(3) + u;
    const uu = $q('#me-lru', ov); if (uu) uu.textContent = lo.unit || '';
    const pc = lo.percent_of_plain == null ? '–' : lo.percent_of_plain;
    n.innerHTML = `${escH(lo.kind || '')}${lo.source ? ' from ' + escH(lo.source) : ''}: ` + (lo.purpose === 'whole'
      ? `${fmtV(lo.volume_a3)} (${pc} % of the plain mask), ${fmtV(lo.added_a3 || 0)} added at ${f(lo.mean_added)} (plain ${f(lo.mean_plain)}); low-passes to ${f(lo.whole_lowpass_max_a)}`
      : `cut ${f(lo.cut)} (${lo.percent} % kept) · ${fmtV(lo.volume_a3)} = ${pc} % of the plain mask · mean inside ${f(lo.mean_inside)}, outside ${f(lo.mean_outside)}`)
      + (lo.note ? `<br><span class="muted">${escH(lo.note)}</span>` : '');
    if (!c || !lo.hist) return;
    const dpr = window.devicePixelRatio || 1, W = c.clientWidth, Ht = c.clientHeight;
    c.width = W * dpr; c.height = Ht * dpr;
    const x = c.getContext('2d'); x.scale(dpr, dpr);
    const cs = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
    const a = lo.hist_lo, b = lo.hist_hi, m = Math.max(...lo.hist, 1), N = lo.hist.length, X = v => (v - a) / (b - a) * W;
    const kept = i => { const v = a + (i + 0.5) / N * (b - a); return lo.cut == null || lo.purpose === 'whole' ? true : lo.purpose === 'core' ? v <= lo.cut : v >= lo.cut; };
    lo.hist.forEach((v, i) => {
      const hh = v / m * (Ht - 12);
      x.fillStyle = kept(i) ? (cs('--data') || '#3CCFE0') : (cs('--ink3') || '#888'); x.globalAlpha = kept(i) ? 0.75 : 0.35;
      x.fillRect(i / N * W, Ht - hh, W / N + 0.5, hh);
    });
    x.globalAlpha = 1; x.font = '10px sans-serif'; x.fillStyle = cs('--ink3');
    x.fillText(f(a), 2, 10); const t = f(b); x.fillText(t, W - x.measureText(t).width - 2, 10);
    if (lo.cut != null && lo.purpose !== 'whole') { x.strokeStyle = cs('--serious') || '#e0a030'; x.lineWidth = 1.5; x.beginPath(); x.moveTo(X(lo.cut), Ht); x.lineTo(X(lo.cut), 12); x.stroke(); }
  }
  const rowR = (f, lab, lo, hi, step, help, frac) => `<div class="me-row" title="${escH(help)}"><label for="me-r-${f}">${lab}</label><input type="range" id="me-r-${f}" min="${lo}" max="${hi}" step="${step}" value="${+S[f] || (f === 'lowpass_a' ? E.suggestion.settings.lowpass_a : 0)}"><input type="number" id="me-n-${f}" min="${lo}" step="${step}" value="${+S[f] || (f === 'lowpass_a' ? E.suggestion.settings.lowpass_a : 0)}" aria-label="${escH(lab)}${frac ? ' (share of the largest)' : ''}"></div>`;
  function wireR(f) {
    const r = $q('#me-r-' + f, ov), n = $q('#me-n-' + f, ov);
    if (!r) return;
    const set = v => { S[f] = +v; r.value = v; n.value = v; schedule(); };
    r.oninput = () => set(r.value); n.onchange = () => set(n.value);
  }
  function modeText() {
    const m = $q('#me-mode', ov); if (!m) return;
    m.textContent = S.thr_mode === 'value' ? 'fixed value' : S.thr_mode === 'sigma' ? 'follows the noise' : 'automatic (≥ 3 % of the peak)';
  }
  function drawNumbers() {
    const h = H; if (!h || !$q('#me-kpi', ov)) return;
    const k = (v, c, cls = '') => `<div><div class="v ${cls}">${v}</div><div class="c">${c}</div></div>`;
    const cut = h.density_cut, inside = h.density_inside;
    $q('#me-kpi', ov).innerHTML = k(fmtV(h.volume_a3), `mask volume · ${pct(h.box_share)} of the box`) +
      k(inside == null ? '–' : pct(inside), `of the map above its level (${num(h.level)}) inside the mask${cut ? ` · ${pct(cut)} cut off` : ''}`, cut > 0.01 ? 'bad' : inside > 0.99 ? 'ok' : '') +
      k(h.edge_p1_a == null ? '–' : h.edge_p1_a.toFixed(1) + ' Å', `from that density to the mask's outer edge (closest 1 %; extend + soft = ${(h.extend_a + h.soft_a).toFixed(1)} Å)`, h.edge_p1_a != null && h.edge_p1_a < 2 ? 'bad' : '') +
      k(`${h.pieces_kept} of ${h.pieces}`, `pieces kept · threshold ${h.threshold_sigma} σ`);
    $q('#me-warn', ov).innerHTML = (h.warnings || []).map(w => `<div>⚠ ${escH(w)}</div>`).join('');
    drawLocal();
    $q('#me-now', ov).textContent = `${h.threshold_sigma} σ · ${num(h.threshold, 4)} · +${h.extend_a} / ${h.soft_a} Å`;
    const sig = $q('#me-sig', ov), thr = $q('#me-thr', ov);
    if (sig && document.activeElement !== sig && document.activeElement !== $q('#me-sign', ov)) { sig.value = h.threshold_sigma; $q('#me-sign', ov).value = h.threshold_sigma; }
    if (thr && document.activeElement !== thr) thr.value = +(+h.threshold).toPrecision(5);
    const pc = $q('#me-pieces', ov);
    if (pc) pc.textContent = h.piece_a3 && h.piece_a3.length > 1 ? 'Largest pieces: ' + h.piece_a3.slice(0, 6).map(fmtV).join(', ') + (h.pieces > 6 ? ', …' : '') : '';
    const sb = $q('#me-segs', ov);
    if (sb) {
      const segs = h.segments || [], K = h.n_segment_colours || 0, chosen = new Set((S.segments || []).map(Number));
      sb.innerHTML = segs.length ? segs.map(s => `<label class="${chosen.has(s.segment) ? 'on' : ''}" title="${fmtV(s.volume_a3)} at ${s.centre_a.join(', ')} Å"><input type="checkbox" value="${s.segment}" ${chosen.has(s.segment) ? 'checked' : ''}><i style="background:${K ? turbo(s.segment / K) : 'var(--ink3)'}"></i>${s.segment}</label>`).join('')
        : S.n_segments ? '<span class="muted">(colour the map by segment to list them)</span>' : '';
      sb.querySelectorAll('input').forEach(c => c.onchange = () => { S.segments = [...sb.querySelectorAll('input:checked')].map(x => +x.value); schedule(0); });
    }
  }
  // the histogram of the low-passed map (log counts) with the threshold (drag it) and the noise levels
  function drawHist() {
    const c = $q('#me-hist', ov), h = H; if (!c || !h) return;
    const g = h.grid, dpr = window.devicePixelRatio || 1, W = c.clientWidth, Ht = c.clientHeight;
    c.width = W * dpr; c.height = Ht * dpr;
    const x = c.getContext('2d'); x.scale(dpr, dpr);
    const cs = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
    const lo = g.hist_lo, hi = g.hist_hi, n = g.hist.length, mx = Math.log1p(Math.max(...g.hist));
    const X = v => (v - lo) / (hi - lo) * W;
    x.fillStyle = cs('--data') || '#3CCFE0'; x.globalAlpha = 0.55;
    g.hist.forEach((v, i) => { const hh = Math.log1p(v) / mx * (Ht - 14); x.fillRect(i / n * W, Ht - hh, W / n + 0.5, hh); });
    x.globalAlpha = 1; x.font = '10px sans-serif'; x.fillStyle = cs('--ink3'); x.strokeStyle = cs('--ink3');
    let lastX = -99;
    for (const k of [3, 5, 10, 20, 40]) { const v = g.mu + k * g.sd; if (v > lo && v < hi) { x.globalAlpha = 0.6; x.beginPath(); x.moveTo(X(v), Ht); x.lineTo(X(v), 12); x.stroke(); x.globalAlpha = 1; if (X(v) - lastX > 26) { x.fillText(k + 'σ', X(v) + 2, 10); lastX = X(v); } } }
    const t = X(h.threshold);
    x.strokeStyle = cs('--you') || '#F2B33D'; x.lineWidth = 2; x.beginPath(); x.moveTo(t, 0); x.lineTo(t, Ht); x.stroke();
    $q('#me-hlo', ov).textContent = num(lo); $q('#me-hhi', ov).textContent = num(hi);
  }
  function wireHist() {
    const c = $q('#me-hist', ov); if (!c) return;
    let drag = false;
    const at = e => { const g = H && H.grid; if (!g) return; const r = c.getBoundingClientRect();
      const v = g.hist_lo + (g.hist_hi - g.hist_lo) * Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
      S.thr_mode = 'value'; S.threshold = v; H.threshold = v; drawHist(); $q('#me-thr', ov).value = +v.toPrecision(5); modeText(); schedule(90); };
    c.onpointerdown = e => { drag = true; c.setPointerCapture(e.pointerId); at(e); };
    c.onpointermove = e => { if (drag) at(e); };
    c.onpointerup = () => { drag = false; };
  }

  // ------------------------------------------------------------------------------------------ save
  $q('#me-save', ov).onclick = async () => {
    const b = $q('#me-save', ov); b.disabled = true; status('saving…', true);
    try {
      const d = await getJSON('/api/project/maskedit/save', {ref: E.ref, settings: S, label: $q('#me-lab', ov).value.trim()});
      close();
      if (o.onSave) return o.onSave(d);
      const t = toast(`Create mask <b>${escH(String(d.id).padStart(3, '0'))}</b> queued with these settings. <a href="#" id="me-go">Show it</a>`);
      $q('#me-go', t).onclick = async e => { e.preventDefault(); t.remove(); if (typeof load === 'function') await load(); if (typeof showJob === 'function') showJob(d.job); };
      if (typeof load === 'function') load();
    } catch (e) { status(''); b.disabled = false; $q('#me-warn', ov).innerHTML = `<div>${escH(e.message)}</div>`; }
  };
  window.addEventListener('resize', onResize);
  if (o.ref) start(sel.value ? refNow() : String(o.ref), null);
  else { status(''); $q('#me-side', ov).innerHTML = '<div class="muted">Choose the map to mask (above).</div>'; sel.focus(); }
  handle = {close, leave, get changed() { return changed(); }, get settings() { return S; }, get numbers() { return H; }, get viewer() { return viewer; }, get eraser() { return eraser && {xyz: eraser.xyz.slice(), r: radii.eraser}; }, toScreen, setTool, undo, redo};
  window.CelerisMaskEdit.current = handle;
  return handle;
}

// ------------------------------------------------------------------------------------------------ hooks
// the job a form's mask is made on: its map / reference input, else the job its particles' poses come from
function formMapRef(t) {
  const val = n => { const el = document.getElementById('in_' + n); return el && el.value && el.value !== '0' ? String(el.value) : ''; };
  const ins = t.inputs || [];
  for (const i of ins) if (i.kind === 'map' && val(i.name)) return val(i.name).split(/[\s,;]+/)[0];
  for (const i of ins) if ((i.kind === 'poses' || i.kind === 'particles' || i.kind === 'job') && val(i.name)) {
    const v = val(i.name), jj = (typeof jobs !== 'undefined' ? jobs : []).find(x => String(x.id) === v.split(':')[0]);
    if (jj && typeof MAPJOBS !== 'undefined' && MAPJOBS.includes(jj.type) && jj.type !== 'MaskCreate') return v;
  }
  const rf = document.getElementById('f_reference_map');
  return rf && /^\d+$/.test(rf.value) && +rf.value ? rf.value : '';
}
function formSettings(t) {
  const out = {};
  (t.settings || []).forEach(f => { const el = document.getElementById('f_' + f.name); if (el) out[f.name] = f.kind === 'bool' && el.type !== 'hidden' ? el.checked : el.value; });
  return out;
}
// a mask setting / input is given the new job: a select gets an option for it, a text field its number
function fillMask(el, d) {
  if (!el) return;
  if (el.tagName === 'SELECT') {
    let op = [...el.options].find(x => x.value === String(d.id));
    if (!op) { op = document.createElement('option'); op.value = String(d.id); op.textContent = `Create mask ${String(d.id).padStart(3, '0')} (${d.status})`; el.appendChild(op); }
    el.value = String(d.id);
  } else el.value = String(d.id);
  el.dispatchEvent(new Event('change', {bubbles: true})); el.dispatchEvent(new Event('input', {bubbles: true}));
  el.focus();
}
function maskEditForm(type, t, params) {
  style();
  if (!t) return;
  if (type === 'MaskCreate') {
    const sec = document.querySelector('.form2 section h3');
    const host = (document.getElementById('in_map') || {}).closest ? document.getElementById('in_map').closest('section') : null;
    const b = document.createElement('p');
    b.className = 'muted';
    b.innerHTML = `<button type="button" class="go" id="me-open">Open the mask editor…</button> see the mask on the map while you set it: a suggested one first, recomputed on every change; Save mask queues this job.`;
    (host || (sec && sec.parentElement) || document.querySelector('.form2')).insertAdjacentElement(host ? 'afterend' : 'beforebegin', b);
    $q('#me-open').onclick = () => {
      const ref = formMapRef(t);
      const s = formSettings(t);
      const vin = document.getElementById('in_variability');
      if (vin && vin.value && vin.value !== '0') s.variability = String(vin.value);
      open({ref, from: 'the form', settings: Object.fromEntries(Object.entries(s).filter(([k]) => k !== 'cls')),
            onSave: async d => { if (typeof load === 'function') await load(); if (typeof showJob === 'function') showJob(d.job); }});
    };
    return;
  }
  const masks = [];
  (t.settings || []).forEach(f => { if ((f.job_types || []).includes('MaskCreate')) masks.push(document.getElementById('f_' + f.name)); });
  (t.inputs || []).forEach(i => { if (i.kind === 'mask') masks.push(document.getElementById('in_' + i.name)); });
  masks.filter(Boolean).forEach(el => {
    if (el.parentElement.querySelector('.me-make') || el.dataset.fixed) return;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'quiet me-make'; b.textContent = 'Make one…';
    b.title = 'make a mask in the mask editor, on this job\'s reference map; it is filled in here when saved';
    // beside the field and its Choose… (inputs.js); an input chosen from cards: under its card
    (el.type === 'hidden' ? document.getElementById('inote_' + el.id.slice(3)) || el : el.parentElement.querySelector('.me-choose') || el).insertAdjacentElement(el.type === 'hidden' ? 'beforebegin' : 'afterend', b);
    b.onclick = () => open({ref: formMapRef(t), from: 'the form', onSave: d => { if (typeof load === 'function') load(); fillMask(el, d); }});
  });
}
function maskEditAction(j) {
  if (!j || j.status !== 'finished' || typeof MAPJOBS === 'undefined' || !MAPJOBS.includes(j.type)) return;
  const acts = document.querySelector('.jhead .acts'); if (!acts || acts.querySelector('#me-act')) return;
  const b = document.createElement('button');
  b.id = 'me-act';
  const own = j.type === 'MaskCreate';
  b.textContent = own ? 'Adjust in the mask editor…' : 'Make a mask…';
  b.title = own ? 'this mask\'s settings in the mask editor: change them and save a new Create mask job' : 'the mask editor on this map: a suggested mask drawn on it, recomputed as you change it; Save mask queues a Create mask job';
  const slot = acts.querySelector('#nextslot');
  slot ? acts.insertBefore(b, slot) : acts.appendChild(b);
  b.onclick = () => {
    const from = `${((typeof types !== 'undefined' && types[j.type]) || {}).name || j.type} ${j.name.slice(0, 3)}`;
    if (!own) return open({ref: String(j.id ?? parseInt(j.name, 10)), from});
    const p = j.params || {}, ref = String(p.map) + (+p.cls ? ':' + p.cls : '');
    open({ref, job: j.name, from});
  };
}
window.CelerisMaskEdit = {open};
window.maskEditForm = maskEditForm;
window.maskEditAction = maskEditAction;
})();
