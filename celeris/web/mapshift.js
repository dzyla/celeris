// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map tools form, operation shift / crop_pad: a preview of the move before the job runs. The map input's whole box
// (gallery.volume_payload crop=False, <= 128 px: /api/project/volume?crop=0, cached as any payload) is shown in the 3D
// viewer (volume.js) as two maps - grey where it is now, orange where it goes - with the box outline, the box centre
// as a cross and an arrow from the point that moves to where it lands (overlay drawn with the viewer's camera every
// frame, as modeloverlay.js does). Under it the three central sections (or maximum projections) before and after,
// with the box centre lines. Everything is computed here on the 8-bit payload (shifted by separable linear
// interpolation, periodic like the job's Fourier shift and roll); the server is asked once per map, never per
// keystroke. x / y / z in Å and px are the form's shift_x / _y / _z (in its shift_units); typing in either row or
// dragging in an "after" section changes them. centre_on com / mask / point is previewed too (the centre of mass of
// the shown density above the level; the mask's centre; the point), and "Pick a point on the map…" is the fulcrum
// picker (fulcrum.js fulcrumDialog with this map). The form shows only the chosen operation's settings (OP_FIELDS).
//   mapShiftForm(t, params)   dash.js jobForm's hook for VolumeTools
(function () {
'use strict';
const STYLE = `
#msv { margin-top: 4px; }
#msv[hidden], .fr[hidden] { display: none !important; }
.msv-grid { display: grid; grid-template-columns: minmax(0, 1fr) 270px; gap: 12px; align-items: start; }
@media (max-width: 760px) { .msv-grid { grid-template-columns: minmax(0, 1fr); } }
.msv-3d { position: relative; background: #000; border-radius: 8px; overflow: hidden; height: min(52vh, 380px); min-height: 220px; }
.msv-3d canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; }
.msv-3d canvas.ov { pointer-events: none; }
.msv-leg { position: absolute; left: 8px; bottom: 6px; font-size: 11.5px; color: rgba(255,255,255,.7); pointer-events: none; }
.msv-leg i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 4px 0 8px; vertical-align: -1px; }
.msv-side { display: flex; flex-direction: column; gap: 8px; font-size: 13px; min-width: 0; }
.msv-xyz { border-collapse: collapse; width: 100%; }
.msv-xyz th { font-weight: 600; color: var(--ink3, #888); font-size: 12px; text-align: center; }
.msv-xyz td { padding: 2px; } .msv-xyz td:first-child { color: var(--ink3, #888); width: 26px; }
.msv-xyz input { width: 100%; min-width: 0; box-sizing: border-box; }
.msv-side .row { display: flex; gap: 6px; flex-wrap: wrap; }
.msv-side button { font-size: 12px; padding: 3px 9px; }
.msv-info { color: var(--ink2, #aaa); font-size: 12.5px; line-height: 1.4; overflow-wrap: anywhere; }
.msv-warn { color: var(--bad, #e15759); font-size: 12.5px; }
.msv-sec { display: grid; grid-template-columns: 44px repeat(3, minmax(0, 1fr)); gap: 6px; margin-top: 10px; align-items: center; max-width: 640px; }
.msv-sec .lab { font-size: 11.5px; color: var(--ink3, #888); text-align: center; }
.msv-sec canvas { width: 100%; aspect-ratio: 1; background: #000; border-radius: 4px; image-rendering: pixelated; display: block; touch-action: none; }
.msv-sec canvas.drag { cursor: move; }
`;
const NOW = '#9aa3ad', MOVED = '#f0a830';
let S = null;                                      // the open preview

function $i(id) { return document.getElementById(id); }
function style() {
  if ($i('msv-style')) return;
  const s = document.createElement('style'); s.id = 'msv-style'; s.textContent = STYLE; document.head.appendChild(s);
}
const num = v => { const x = parseFloat(v); return Number.isFinite(x) ? x : 0; };
const fmt = (x, d = 2) => (Math.abs(x) < 5e-4 ? 0 : x).toFixed(d);
const sgn = (x, d = 1) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);

function mapShiftForm(t, params) {
  const op = $i('f_operation');
  if (!op || !t) return;
  style();
  const sec = op.closest('section');
  if (!sec || $i('msv')) return;
  const host = document.createElement('section');
  host.id = 'msv';
  host.innerHTML = `<h3>Preview of the move <span class="muted" style="font-weight:400;font-size:12px">in this browser, from the map's 8-bit copy; the job moves the full map</span></h3>
    <div class="msv-grid">
      <div class="msv-3d"><canvas id="msv-cv"></canvas><canvas id="msv-ov" class="ov"></canvas>
        <div class="msv-leg"><i style="background:${NOW}"></i>now<i style="background:${MOVED}"></i>moved · box, + its centre, arrow: the move</div></div>
      <div class="msv-side">
        <table class="msv-xyz"><tr><th></th><th>x</th><th>y</th><th>z</th></tr>
          <tr><td>Å</td><td><input id="msv-ax" type="number" step="any" aria-label="x in Å"></td><td><input id="msv-ay" type="number" step="any" aria-label="y in Å"></td><td><input id="msv-az" type="number" step="any" aria-label="z in Å"></td></tr>
          <tr><td>px</td><td><input id="msv-px" type="number" step="any" aria-label="x in px"></td><td><input id="msv-py" type="number" step="any" aria-label="y in px"></td><td><input id="msv-pz" type="number" step="any" aria-label="z in px"></td></tr></table>
        <div class="row"><button type="button" class="quiet" data-c="none">Box centre</button><button type="button" class="quiet" data-c="com">Centre of mass</button><button type="button" class="quiet" data-c="mask">Mask centre</button>
          <button type="button" id="msv-pick">Pick a point on the map…</button><button type="button" class="quiet" id="msv-zero">Zero</button></div>
        <div><label for="msv-lv" style="font-size:12px">Level</label><input type="range" id="msv-lv" min="0" max="1000" value="500" style="width:100%"></div>
        <label style="font-size:12.5px"><input type="checkbox" id="msv-proj"> maximum projections (else central sections)</label>
        <div id="msv-info" class="msv-info">Choose the map input to see the preview.</div>
        <div id="msv-warn" class="msv-warn"></div>
      </div>
    </div>
    <div class="msv-sec" id="msv-sec">
      <span></span><span class="lab">x–y (z at the centre)</span><span class="lab">x–z</span><span class="lab">y–z</span>
      <span class="lab">now</span><canvas id="msv-b0"></canvas><canvas id="msv-b1"></canvas><canvas id="msv-b2"></canvas>
      <span class="lab">moved</span><canvas id="msv-a0" class="drag" title="drag to move the map in this plane"></canvas><canvas id="msv-a1" class="drag" title="drag to move the map in this plane"></canvas><canvas id="msv-a2" class="drag" title="drag to move the map in this plane"></canvas>
    </div>`;
  sec.insertAdjacentElement('afterend', host);
  if (S && S.viewer) try { S.viewer.dispose(); } catch (e) { /* gone */ }
  S = {host, t, ref: '', path: '', head: null, data: null, mask: null, moved: null, d: [0, 0, 0], c: [0, 0, 0], newBox: 0, from: [0, 0, 0]};
  const fields = ['shift_x', 'shift_y', 'shift_z'];
  const unitsPx = () => (($i('f_shift_units') || {}).value || 'A') === 'px';
  // the form's shift (in its units) -> the Å / px rows; a row typed in -> the form
  const toRows = () => {
    const ap = S.head ? S.head.apix_file : 0;
    fields.forEach((f, k) => {
      const v = num(($i('f_' + f) || {}).value), a = unitsPx() ? v * ap : v, p = unitsPx() ? v : (ap ? v / ap : 0);
      const ax = $i('msv-a' + 'xyz'[k]), px = $i('msv-p' + 'xyz'[k]);
      if (document.activeElement !== ax) ax.value = ap || !unitsPx() ? +fmt(a, 2) : '';
      if (document.activeElement !== px) px.value = ap || unitsPx() ? +fmt(p, 3) : '';
    });
  };
  const fromRow = (which, k) => {
    const ap = S.head ? S.head.apix_file : 0;
    const v = num($i(`msv-${which}${'xyz'[k]}`).value);
    const a = which === 'a' ? v : v * ap, p = which === 'a' ? (ap ? v / ap : 0) : v;
    const f = $i('f_' + fields[k]); if (!f) return;
    f.value = String(+fmt(unitsPx() ? p : a, 4));
    f.dispatchEvent(new Event('input', {bubbles: true}));
  };
  ['x', 'y', 'z'].forEach((a, k) => {
    $i('msv-a' + a).addEventListener('input', () => fromRow('a', k));
    $i('msv-p' + a).addEventListener('input', () => fromRow('p', k));
  });
  host.querySelectorAll('[data-c]').forEach(b => b.onclick = () => {
    const c = $i('f_centre_on'); if (!c) return;
    c.value = b.dataset.c; c.dispatchEvent(new Event('change', {bubbles: true}));
  });
  $i('msv-zero').onclick = () => fields.forEach(f => { const e = $i('f_' + f); if (e) { e.value = '0'; e.dispatchEvent(new Event('input', {bubbles: true})); } });
  $i('msv-pick').onclick = () => {
    if (!S.path || typeof fulcrumDialog !== 'function') return;
    fulcrumDialog($i('f_centre_point'), {path: S.path, maskPath: S.maskPath, title: 'Centre point: click the map',
      onPick: xyz => { const p = $i('f_centre_point'), c = $i('f_centre_on'); if (p) { p.value = xyz.join(', '); p.dispatchEvent(new Event('input', {bubbles: true})); }
                       if (c) { c.value = 'point'; c.dispatchEvent(new Event('change', {bubbles: true})); } }});
  };
  $i('msv-lv').oninput = () => { S.level = null; update(); };
  $i('msv-proj').onchange = () => sections();
  dragSections();
  const show = () => {
    relevant(op.value);
    const on = ['shift', 'crop_pad'].includes(op.value); host.hidden = !on; if (on) { load(); toRows(); }
  };
  op.addEventListener('change', show);
  let timer = null;
  const later = () => { toRows(); clearTimeout(timer); timer = setTimeout(update, 40); };
  ['f_shift_x', 'f_shift_y', 'f_shift_z', 'f_centre_point', 'f_box', 'f_edge_margin_a'].forEach(id => { const e = $i(id); if (e) e.addEventListener('input', later); });
  ['f_shift_units', 'f_shift_mode', 'f_centre_on'].forEach(id => { const e = $i(id); if (e) e.addEventListener('change', later); });
  const mk = $i('f_mask'); if (mk) mk.addEventListener('change', () => { S.ref = ''; load(); });
  const inMap = $i('in_map'); if (inMap) inMap.addEventListener('change', () => { S.ref = ''; load(); });
  S.alive = setInterval(() => { if (!document.body.contains(host)) { clearInterval(S && S.alive); try { S.viewer && S.viewer.dispose(); } catch (e) { /* gone */ } } }, 2000);
  show();
}

// the form's rows for the chosen operation only (every other operation's settings hidden, their values kept); a
// field not listed for any operation (map_path, cls, halves, the run settings) always shows
const MOVE = ['shift_x', 'shift_y', 'shift_z', 'shift_units', 'centre_on', 'centre_point', 'shift_mode', 'edge_margin_a', 'move_poses', 'mask'];
const OP_FIELDS = {
  shift: MOVE, crop_pad: ['box', ...MOVE], flip_hand: [], invert: [], resample: ['apix', 'box'],
  filter: ['filter_res_a', 'bfactor'], symmetrize: ['sym'], stats: ['contour', 'mass_kda', 'mask'],
  arithmetic: ['reference', 'reference_path', 'arith', 'arith_scale', 'mask'],
  align: ['reference', 'reference_path', 'maps', 'check_hand', 'local', 'max_angle_deg', 'mask', 'move_poses'],
  composite: ['locals', 'local_masks', 'match_scale', 'align_locals'], fetch_emdb: ['emdb_id'],
  local_scale: ['scale_lowpass_a', 'scale_kernel_a'],
  amplify: ['scale_gamma', 'scale_cap', 'scale_lowpass_a', 'scale_kernel_a', 'solvent_guard'],
  attenuate: ['scale_gamma', 'scale_lowpass_a', 'scale_kernel_a', 'solvent_guard'],
};
function relevant(op) {
  const all = new Set(Object.values(OP_FIELDS).flat()), keep = new Set(OP_FIELDS[op] || [...all]);
  all.forEach(name => {
    [$i('f_' + name), $i('in_' + name)].forEach(el => {
      const row = el && el.closest('.fr');
      if (row) row.hidden = !keep.has(name);
    });
  });
}

function mapRef() {
  const v = ($i('in_map') || {}).value;
  return v && v !== '0' ? String(v).split(/[\s,;]+/)[0] : '';
}

async function maskPathFor(info) {
  const v = String(($i('f_mask') || {}).value || '').trim();
  if (!v) return info.mask || null;
  if (/\.mrc$/.test(v)) return v;
  try {
    const mj = await api('/api/project/job?job=' + encodeURIComponent(v));
    const f = (mj.files || []).find(x => /(^|\/)(sharpen_)?mask\.mrc$/.test(x.path));
    return f ? f.path : info.mask || null;
  } catch (e) { return info.mask || null; }
}

async function load() {
  const ref = mapRef();
  const info = $i('msv-info');
  if (!ref) { info.textContent = 'Choose the map input to see the preview (a map file in Map file is not previewed).'; return; }
  if (ref === S.ref && S.head) return update();
  S.ref = ref; S.head = null;
  info.textContent = 'loading the map…';
  try {
    const mi = await api('/api/project/mapfile?ref=' + encodeURIComponent(ref));
    S.path = mi.path; S.maskPath = await maskPathFor(mi);
    if (!S.viewer) S.viewer = CelerisVolume.create($i('msv-cv'), {bg: '#000000'});
    const url = withProject(`/api/project/volume?path=${encodeURIComponent(mi.path)}&size=128&crop=0&dust=0${S.maskPath ? '&mask=' + encodeURIComponent(S.maskPath) : ''}`);
    const r = await fetch(url, {headers: {'X-Celeris-Project': (typeof PROJECT !== 'undefined' && PROJECT) || ''}});
    if (!r.ok) throw new Error((await r.text()) || r.statusText);
    const ab = await r.arrayBuffer();
    const n = new DataView(ab).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
    const size = head.shape[0] * head.shape[1] * head.shape[2];
    S.head = head; S.info = mi;
    S.data = new Uint8Array(ab, 4 + n, size);
    S.mask = head.mask ? new Uint8Array(ab, 4 + n + size, size) : null;
    const lv = $i('msv-lv');
    lv.value = Math.round(1000 * (head.level - head.min) / Math.max(head.max - head.min, 1e-12));
    S.viewer.onFrame = overlay;
    update();
  } catch (e) { info.textContent = 'preview: ' + e.message; S.head = null; }
}

// the level as a byte of the payload (the slider)
function levelByte() { return Math.max(1, Math.round(255 * $i('msv-lv').value / 1000)); }
function levelValue() { const h = S.head; return h.min + (h.max - h.min) * $i('msv-lv').value / 1000; }

// centre of a weight volume on the shown grid, in full-map voxels (x, y, z) from the centre voxel n // 2
function centreOf(w, cut) {
  const h = S.head, [Z, Y, X] = h.shape, k = h.crop_size[2] / X, n = h.box;
  let s = 0, sx = 0, sy = 0, sz = 0;
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) {
    const v = w[i] - cut; if (v <= 0) continue;
    s += v; sx += v * x; sy += v * y; sz += v * z;
  }
  if (!s) return null;
  const f = q => (q / s + 0.5) * k - 0.5 - Math.floor(n / 2);
  return [f(sx), f(sy), f(sz)];
}

// the move, as the job computes it (voltools._shift_or_crop): c = the centre_on point, e = the shift asked (voxels);
// shift: d = -c + e; crop_pad: the new box about c - e (shown as the map moved by -(c - e), the new box outlined)
function computeMove() {
  const h = S.head, ap = h.apix_file, n = h.box;
  const how = ($i('f_centre_on') || {}).value || 'none';
  const px = (($i('f_shift_units') || {}).value || 'A') === 'px';
  const e = ['shift_x', 'shift_y', 'shift_z'].map(f => num(($i('f_' + f) || {}).value) * (px ? 1 : 1 / ap));
  let c = [0, 0, 0], what = 'the box centre', bad = '';
  if (how === 'com') { c = centreOf(S.data, levelByte()) || c; what = 'the centre of mass (≈, of the shown density above the level)'; }
  else if (how === 'mask') { if (S.mask) { c = centreOf(S.mask, 0) || c; what = "the mask's centre"; } else bad = 'no mask: give one in Mask, or use a map whose job has one'; }
  else if (how === 'point') {
    const p = String(($i('f_centre_point') || {}).value || '').split(/[\s,;]+/).filter(Boolean).map(Number);
    if (p.length === 3 && p.every(Number.isFinite)) { c = p.map(x => x / ap - Math.floor(n / 2)); what = `the point ${p.join(', ')} Å from the map's corner`; }
    else bad = 'centre point: write x, y, z in Å from the map\'s corner, or pick it on the map';
  }
  const roll = ($i('f_shift_mode') || {}).value === 'roll';
  const crop = ($i('f_operation') || {}).value === 'crop_pad';
  let d = crop ? c.map((x, k) => -(x - e[k])) : c.map((x, k) => -x + e[k]);
  if (roll) d = d.map(Math.round);
  // the arrow starts at the point that moves: the centre_on point, else the density's centre of mass
  const from = how === 'none' ? (centreOf(S.data, levelByte()) || [0, 0, 0]) : c;
  return {d, c, e, what, bad, crop, from, newBox: crop ? Math.round(num(($i('f_box') || {}).value)) : 0, roll};
}

// src (z, y, x bytes) moved by d (shown voxels, x y z), periodic, linear interpolation one axis at a time
function shiftVol(src, shape, d) {
  const [Z, Y, X] = shape;
  let a = src, b = new Uint8Array(src.length);
  const axis = (from, to, len, stride, outer, dd) => {
    const fl = Math.floor(dd), fr = dd - fl;
    for (let o = 0; o < outer.length; o++) {
      const base = outer[o];
      for (let i = 0; i < len; i++) {
        const j0 = ((i - fl) % len + len) % len, j1 = ((i - fl - 1) % len + len) % len;
        to[base + i * stride] = (1 - fr) * from[base + j0 * stride] + fr * from[base + j1 * stride] + 0.5;
      }
    }
  };
  const bx = [], by = [], bz = [];
  for (let z = 0; z < Z; z++) for (let y = 0; y < Y; y++) bx.push((z * Y + y) * X);
  for (let z = 0; z < Z; z++) for (let x = 0; x < X; x++) by.push(z * Y * X + x);
  for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++) bz.push(y * X + x);
  if (d[0]) { axis(a, b, X, 1, bx, d[0]); [a, b] = [b, a === src ? new Uint8Array(src.length) : a]; }
  if (d[1]) { axis(a, b, Y, X, by, d[1]); [a, b] = [b, a === src ? new Uint8Array(src.length) : a]; }
  if (d[2]) { axis(a, b, Z, X * Y, bz, d[2]); [a, b] = [b, a === src ? new Uint8Array(src.length) : a]; }
  return a === src ? src.slice() : a;
}

function multiPayload(a, b) {
  const h = S.head, L = levelValue();
  const hd = {kind: 'maps', shape: h.shape, apix: h.apix, apix_file: h.apix_file, box: h.box, crop: h.crop,
              crop_start: [0, 0, 0], crop_size: h.crop_size, names: ['now', 'moved'], scale: [1, 1], offset: [0, 0],
              dust: false, smooth_a: 0, n: 2, lo: [h.min, h.min], hi: [h.max, h.max], levels: [L, L], extent: Math.min(0.9, h.extent || 0.9)};
  const js = new TextEncoder().encode(JSON.stringify(hd)), size = a.length;
  const ab = new ArrayBuffer(4 + js.length + size * 4);
  new DataView(ab).setUint32(0, js.length, true);
  new Uint8Array(ab, 4, js.length).set(js);
  const out = new Uint8Array(ab, 4 + js.length, size * 4);
  for (let i = 0; i < size; i++) { out[4 * i] = a[i]; out[4 * i + 1] = b[i]; }
  return ab;
}

async function update() {
  if (!S || !S.head) return;
  const h = S.head, ap = h.apix_file, n = h.box, k = h.crop_size[2] / h.shape[2];
  const m = computeMove();
  S.d = m.d; S.c = m.c; S.from = m.from; S.newBox = m.newBox; S.crop = m.crop;
  const ds = m.d.map(x => x / k);                                  // shown voxels
  S.moved = shiftVol(S.data, h.shape, ds);
  try {
    await S.viewer.loadMulti(multiPayload(S.data, S.moved));
    const L = levelValue();
    S.viewer.setMulti({colors: [NOW, MOVED], levels: [L, L]});
    if (!S.viewed) { S.viewed = true; S.viewer.view('side'); S.viewer.setDist(2.1); }   // from the side (z up), the whole box
  } catch (e) { $i('msv-info').textContent = 'preview: ' + e.message; return; }
  // the density above the level after the move: wrapped round, or within the margin of the box edge
  const margin = num(($i('f_edge_margin_a') || {}).value) / ap, [Z, Y, X] = h.shape, cut = levelByte();
  let tot = 0, wrap = 0, near = 0;
  const lim = [X, Y, Z].map(L => L * k);
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) {
    if (S.data[i] < cut) continue;
    tot++;
    const q = [x, y, z].map((v, a) => (v + 0.5) * k - 0.5 + m.d[a]);
    if (m.crop && m.newBox) {
      const r = q.map((v, a) => v - Math.floor(n / 2));
      const b2 = m.newBox / 2;
      if (r.some(v => v < -b2 || v > b2)) wrap++; else if (r.some(v => v < -b2 + margin || v > b2 - margin)) near++;
    } else if (q.some((v, a) => v < -0.5 || v > lim[a] - 0.5)) wrap++;
    else if (q.some((v, a) => v < margin - 0.5 || v > lim[a] - 0.5 - margin)) near++;
  }
  const dA = m.d.map(x => x * ap);
  $i('msv-info').innerHTML = `${m.crop ? `New box ${m.newBox || '?'} px about ${m.c.map(x => sgn(x * ap)).join(', ')} Å from the centre${m.e.some(Boolean) ? ' (+ the shift)' : ''}` : 'The density moves by'}
    <b>(${dA.map(x => sgn(x, 2)).join(', ')}) Å</b> = (${m.d.map(x => sgn(x, 2)).join(', ')}) px${m.crop ? ' (the map against the new box)' : ''}.
    Centred on ${m.what}. Box ${n} px at ${ap.toFixed(3)} Å ${m.crop ? 'becomes ' + (m.newBox || '?') + ' px' : 'kept'}; header origin unchanged.
    ${m.roll ? 'Whole voxels (roll).' : 'Exact sub-voxel shift (Fourier).'} Particle poses that go with it: t′ = t − (A d)<sub>xy</sub>, d = the move above.`;
  const w = [];
  if (m.bad) w.push(m.bad);
  if (tot && wrap) w.push(`${(100 * wrap / tot).toFixed(1)} % of the density above the level ${m.crop ? 'falls outside the new box' : 'wraps round to the other side of the box'}`);
  else if (tot && near) w.push(`${(100 * near / tot).toFixed(1)} % of the density above the level ends within ${fmt(margin * ap, 0)} Å of the ${m.crop ? 'new ' : ''}box edge`);
  $i('msv-warn').textContent = w.join(' · ');
  overlay();
  sections();
}

// ------------------------------------------------------------------------------------------------- overlay (3D)
function overlay() {
  if (!S || !S.head || !S.viewer) return;
  const cv = $i('msv-ov'); if (!cv) return;
  const W = cv.clientWidth, H = cv.clientHeight, dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const cam = S.viewer.camera(); if (!cam || !cam.w) return;
  const n = S.head.box, r = cam.rot, ctr = cam.ctr || [0, 0, 0], asp = cam.w / cam.h;
  // a point in full-map voxels (x, y, z from the centre voxel) -> box units -> screen
  const P = v => {
    const p = v.map((x, a) => (x + Math.floor(n / 2) + 0.5) / n - 0.5 - ctr[a]);
    const c0 = r[0] * p[0] + r[1] * p[1] + r[2] * p[2], c1 = r[3] * p[0] + r[4] * p[1] + r[5] * p[2], c2 = r[6] * p[0] + r[7] * p[1] + r[8] * p[2];
    const tp = (cam.dist - c2) / (cam.focal || 1.8); if (tp <= 1e-4) return null;
    return [((c0 + cam.pan[0]) / (tp * asp) + 1) / 2 * W, (1 - (c1 + cam.pan[1]) / tp) / 2 * H];
  };
  const line = (a, b) => { const p = P(a), q = P(b); if (!p || !q) return; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); };
  const cube = (half, off = [0, 0, 0]) => {
    const cs = [];
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) cs.push([x * half + off[0], y * half + off[1], z * half + off[2]]);
    [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([i, j]) => line(cs[i], cs[j]));
  };
  g.lineWidth = 1.2; g.strokeStyle = 'rgba(255,255,255,0.55)';
  cube(n / 2 - 0.5);
  if (S.crop && S.newBox) { g.setLineDash([5, 4]); g.strokeStyle = 'rgba(240,168,48,0.9)'; cube(S.newBox / 2); g.setLineDash([]); }
  // the box centre (a cross along x, y, z) and the arrow, each with a dark edge so they show over the density
  const s = n * 0.12;
  for (const [w, col] of [[4, 'rgba(0,0,0,0.75)'], [1.8, 'rgba(120,215,255,1)']]) {
    g.strokeStyle = col; g.lineWidth = w;
    line([-s, 0, 0], [s, 0, 0]); line([0, -s, 0], [0, s, 0]); line([0, 0, -s], [0, 0, s]);
  }
  const a = S.from, b = S.from.map((x, k) => x + S.d[k]);
  const pa = P(a), pb = P(b);
  if (pa && pb && Math.hypot(pb[0] - pa[0], pb[1] - pa[1]) > 2) {
    const ang = Math.atan2(pb[1] - pa[1], pb[0] - pa[0]), L = 11;
    const head = () => { g.beginPath(); g.moveTo(pb[0], pb[1]);
      g.lineTo(pb[0] - L * Math.cos(ang - 0.4), pb[1] - L * Math.sin(ang - 0.4)); g.lineTo(pb[0] - L * Math.cos(ang + 0.4), pb[1] - L * Math.sin(ang + 0.4)); g.closePath(); };
    for (const [w, col] of [[5, 'rgba(0,0,0,0.75)'], [2.4, MOVED]]) {
      g.strokeStyle = col; g.fillStyle = col; g.lineWidth = w;
      g.beginPath(); g.moveTo(pa[0], pa[1]); g.lineTo(pb[0], pb[1]); g.stroke();
      head(); g.fill(); g.stroke();
    }
  }
  if (pa) { g.fillStyle = '#000'; g.beginPath(); g.arc(pa[0], pa[1], 5, 0, 2 * Math.PI); g.fill();
            g.fillStyle = NOW; g.beginPath(); g.arc(pa[0], pa[1], 3.5, 0, 2 * Math.PI); g.fill(); }
}

// ------------------------------------------------------------------------------------------------- sections
// plane j of a volume: 0 x-y at z = centre (y up), 1 x-z at y = centre (z up), 2 y-z at x = centre (z up); or the
// maximum along that axis
function plane(vol, j, proj) {
  const [Z, Y, X] = S.head.shape, at = (z, y, x) => vol[(z * Y + y) * X + x];
  const W = j === 2 ? Y : X, H = j === 0 ? Y : Z, out = new Uint8ClampedArray(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    let m = 0;
    const row = H - 1 - v;
    if (j === 0) { if (proj) for (let z = 0; z < Z; z++) m = Math.max(m, at(z, v, u)); else m = at(Z >> 1, v, u); }
    else if (j === 1) { if (proj) for (let y = 0; y < Y; y++) m = Math.max(m, at(v, y, u)); else m = at(v, Y >> 1, u); }
    else { if (proj) for (let x = 0; x < X; x++) m = Math.max(m, at(v, u, x)); else m = at(v, u, X >> 1); }
    out[row * W + u] = m;
  }
  return {W, H, d: out};
}
function sections() {
  if (!S || !S.head || !S.moved) return;
  const proj = $i('msv-proj').checked, h = S.head, k = h.crop_size[2] / h.shape[2], n = h.box;
  const lv = levelByte(), hi = Math.max(lv * 2.2, 40);
  [[S.data, 'b'], [S.moved, 'a']].forEach(([vol, tag]) => {
    for (let j = 0; j < 3; j++) {
      const cv = $i(`msv-${tag}${j}`); if (!cv) continue;
      const p = plane(vol, j, proj);
      cv.width = p.W; cv.height = p.H;
      const g = cv.getContext('2d'), img = g.createImageData(p.W, p.H);
      for (let i = 0; i < p.d.length; i++) {
        const v = Math.min(255, 255 * p.d[i] / hi), o = 4 * i;
        img.data[o] = img.data[o + 1] = img.data[o + 2] = v; img.data[o + 3] = 255;
        if (p.d[i] >= lv) { if (tag === 'a') { img.data[o] = Math.min(255, 0.55 * v + 0.45 * 240); img.data[o + 1] = Math.min(255, 0.55 * v + 0.45 * 168); img.data[o + 2] = 0.55 * v + 0.45 * 48; } }
      }
      g.putImageData(img, 0, 0);
      // the box centre lines, the point that moves (now) / where it lands (moved), the new box (crop_pad)
      const ax = [[0, 1], [0, 2], [1, 2]][j], cx = p.W / 2, cy = p.H / 2;
      g.strokeStyle = 'rgba(80,200,255,0.8)'; g.lineWidth = Math.max(0.6, p.W / 160); g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(cx, 0); g.lineTo(cx, p.H); g.moveTo(0, cy); g.lineTo(p.W, cy); g.stroke(); g.setLineDash([]);
      const pt = tag === 'a' ? S.from.map((x, i) => x + S.d[i]) : S.from;
      const toPix = (q, a) => (q + Math.floor(n / 2) + 0.5) / k;
      const u = toPix(pt[ax[0]]), v = p.H - toPix(pt[ax[1]]);
      g.strokeStyle = tag === 'a' ? MOVED : NOW; g.lineWidth = Math.max(1, p.W / 100);
      g.beginPath(); g.arc(u, v, Math.max(2.5, p.W / 40), 0, 2 * Math.PI); g.stroke();
      if (tag === 'a' && S.crop && S.newBox) {
        const half = S.newBox / 2 / k;
        g.strokeStyle = 'rgba(240,168,48,0.9)'; g.setLineDash([4, 3]); g.strokeRect(cx - half, cy - half, 2 * half, 2 * half); g.setLineDash([]);
      }
    }
  });
}

// dragging in an "after" section moves the map in that plane (the form's shift, in its units)
function dragSections() {
  for (let j = 0; j < 3; j++) {
    const cv = $i('msv-a' + j); if (!cv) continue;
    let last = null;
    cv.addEventListener('pointerdown', e => { if (!S || !S.head) return; last = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointerup', () => { last = null; });
    cv.addEventListener('pointermove', e => {
      if (!last || !S || !S.head) return;
      const rc = cv.getBoundingClientRect(), h = S.head, k = h.crop_size[2] / h.shape[2];
      const per = (j === 2 ? h.shape[1] : h.shape[2]) / Math.max(rc.width, 1) * k;     // full voxels per CSS px
      const du = (e.clientX - last[0]) * per, dv = -(e.clientY - last[1]) * per;
      last = [e.clientX, e.clientY];
      const ax = [[0, 1], [0, 2], [1, 2]][j], px = (($i('f_shift_units') || {}).value || 'A') === 'px';
      const crop = ($i('f_operation') || {}).value === 'crop_pad';
      [[ax[0], du], [ax[1], dv]].forEach(([a, dd]) => {
        const f = $i('f_' + ['shift_x', 'shift_y', 'shift_z'][a]); if (!f) return;
        const step = (px ? dd : dd * h.apix_file) * (crop ? -1 : 1);
        f.value = String(+(num(f.value) + step).toFixed(px ? 2 : 1));
        f.dispatchEvent(new Event('input', {bubbles: true}));
      });
    });
  }
}

window.mapShiftForm = mapShiftForm;
window.CelerisMapShift = {state: () => S, shiftVol};
})();
