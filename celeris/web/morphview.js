// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Model along a motion job's page (modelmorph.py): the fitted model in each frame's map as one 3D scene (modelview.js
// on the viewer of dash.js openViewer), a frame slider that plays the motion, the model coloured by how far each residue
// moved; beside it what moved (rigid bodies: angle, axis, shift; hinges) and how well each frame fits; below the
// per-frame table and the figure. The volume explorer uses the same scene for the model at its pointer (follow()).
//   CelerisMorph.mount(el, {job, file, api, openViewer, getViewer, drawFigure, open})
//   CelerisMorph.nearest(trace, z) -> the frame whose coordinates are nearest z (explorer)
// The "What changes" card (changesCard) compares two frames (morphcontacts.py via /api/project/latent/morph/contacts):
// PISA's interfaces between the bodies and the chains (area, dG, bonds, and their curve over the frames), the residues
// that move most, and PISA's hydrogen bonds / salt bridges and ChimeraX's contacts gained or lost - each against the
// noise floor (two half fits of the anchor frame) where the frames have half maps, else a margin; side-chain changes at
// frames coarser than 4 A are model only (hidden unless asked for). A row centres the view on its residue or pair and draws
// the pair as a dashed line (modelview.js overlay dashes: they follow the frames as the motion plays). Frame by frame…
// (/morph/contacts/steps) and, on a series job, Remake with reconstructed frames (/morph/remake). What no file holds yet
// is computed in a process of its own (an older job without contacts.json: ~100 s for 16k atoms and 10 frames); the
// card says so (waitText) and asks again until it is there, while the view, the player and the other cards work.
(function () {
'use strict';
const STYLE = `
.mp-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
.mp-hero > .mp-side { display: grid; gap: var(--gap); align-items: start; min-width: 0; }
@container jp (min-width: 70rem) { .mp-hero { grid-template-columns: minmax(0, 1fr) clamp(22rem, 30cqi, 30rem); } }
.mp-view { min-height: var(--hero-h, 34rem); }
.mp-bar { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin-bottom: 6px; }
.mp-bar input[type=range] { flex: 1 1 10rem; min-width: 8rem; }
.mp-bar .l { color: var(--ink3); font-size: 12px; }
.mp-fr { font-variant-numeric: tabular-nums; width: 7.5rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mv-play { width: 2.6rem; flex: none; }
.mv-sel { flex: none; width: auto; }
.mp-ramp { height: 9px; border-radius: 4px; background: linear-gradient(90deg, #3b4cc0, #8db0fe, #dddddd, #f49a7b, #b40426); }
.mp-rl { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--ink3); }
.mp-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.mp-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); }
.mp-t td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line); }
.mp-t th:first-child, .mp-t td:first-child { text-align: left; }
.mp-t tr.on td { background: var(--data-dim); }
.mp-t tr { cursor: pointer; }
.mp-tw { overflow-x: auto; }
.mp-note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin: 6px 0 0; }
.mp-warn { color: var(--serious); font-size: 12.5px; margin: 4px 0 0; }
.mp-fail { border-left: 4px solid var(--serious); }
.mp-fail h3 { color: var(--serious); }
.mp-fail p { margin: 4px 0 0; line-height: 1.45; }
.mp-dl { display: flex; flex-wrap: wrap; gap: 6px; }
.mp-ch { margin-top: var(--gap); min-width: 0; }
.mp-ch .mp-chg { display: grid; gap: var(--gap); grid-template-columns: repeat(auto-fit, minmax(min(100%, 26rem), 1fr)); align-items: start; }
.mp-ch .mp-chg > div { min-width: 0; }
.mp-ch .mp-chbar { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin: 4px 0 6px; font-size: 12.5px; }
.mp-ch .mp-chbar label { display: inline-flex; gap: 4px; align-items: center; color: var(--ink2); white-space: nowrap; }
.mp-ch .mp-scroll { max-height: min(28rem, calc(var(--hero-h, 34rem) * 0.8)); overflow: auto; }
.mp-ch .mp-t td.l, .mp-ch .mp-t th.l { text-align: left; }
.mp-ch .mp-t td:not(.l) { white-space: nowrap; }
.mp-ch .mp-t tr.sc td { color: var(--ink3); }
.mp-ch .mp-t tr.sel td { background: var(--data-dim); }
.mp-ch .g { color: #7ee787; } .mp-ch .x { color: #ff7b72; }
.mp-ch .mp-cav { border-left: 3px solid var(--serious); padding: 2px 0 2px 8px; margin: 6px 0; }
.mp-ch .mp-cav p { margin: 3px 0; font-size: 12.5px; line-height: 1.45; color: var(--ink2); }
.mp-ch h4 { margin: 8px 0 4px; font-size: 13px; font-weight: 600; }
.mp-ch .mp-sp { vertical-align: middle; color: var(--data, #8db0fe); }
.mp-land svg { color: var(--data, #8db0fe); max-width: 40rem; display: block; }
.mp-land .mp-ax { fill: var(--muted, #999); font-size: 11px; }
.mp-ch .mp-tr { margin: 0.2rem 0 0.4rem; }
.mp-below { display: grid; gap: var(--gap); margin-top: var(--gap); grid-template-columns: repeat(auto-fit, minmax(min(100%, 30rem), 1fr)); align-items: start; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const f2 = v => typeof v === 'number' ? v.toFixed(2) : '–';
const f3 = v => typeof v === 'number' ? v.toFixed(3) : '–';
const seg = (attr, items) => `<span class="seg" role="radiogroup">${items.map(([k, l, t]) =>
  `<button type="button" role="radio" data-${attr}="${k}"${t ? ` title="${esc(t)}"` : ''}>${l}</button>`).join('')}</span>`;
const COLOURS = [['moved', 'Moves', 'how far each residue moves over the whole motion (its largest displacement from frame 1): the same colours in every frame, red where the motion is'],
  ['disp', 'From frame 1', 'how far each residue moved from frame 1 in this frame (blue: still, red: the most)'],
  ['step', 'Step', 'how far each residue moved from the previous frame'], ['domain', 'Bodies', 'the rigid bodies of the motion'],
  ['cc', 'CC', "each residue's fit to this frame's map"], ['chain', 'Chain', 'by chain']];
// the model's look: the cartoon (helices and strands), a plain tube through the C-alphas (no secondary structure), or the
// cartoon with every residue's side chain in sticks (atoms of the fitted frames: they move with the motion)
const STYLES = [['cartoon', 'Secondary', 'cartoon: helices as spirals, strands as arrows, coil as a tube'],
  ['tube', 'Ribbon', 'one tube through the backbone, no secondary structure'],
  ['sides', 'Side chains', 'the cartoon with every side chain in sticks']];

// a morph whose model is not in the frames means nothing: say so first (6YWE never docked: CC_mask 0.03)
const MIN_CC = 0.2;          // modelmorph.MIN_CC
const MARGIN = 1;            // morphcontacts.MARGIN_A
function fitBanner(S) {
  const cc = S.cc_mask_median;
  if (typeof cc !== 'number' || cc >= MIN_CC) return '';
  const old = S.placement_cc_mask == null;
  return `<div class="panel mp-fail" role="alert"><h3>The model did not fit the frames: CC_mask ${f3(cc)}</h3>
    <p>A model in the density scores about 0.5–0.9 at these resolutions; ${f3(cc)} means it is not in the map, and the
    displacements, bodies and hinges below are meaningless (the fit dragged the model through empty density).
    ${old ? 'This job ran before Model along a motion checked where the model is: its model was never placed in these frames. Run it again - the model is now docked into the frame nearest the mean automatically (both hands) - or dock it with <b>Fit model into map</b> and choose that job as the model.'
      : 'Check the model (chains), the frames\' resolution and pixel size.'}</p></div>`;
}
function placementNote(S) {
  if (S.placement_cc_mask == null) return '';
  const d = S.docking, a = S.anchor_frame || 1;
  let t = `Placement in frame ${a}: CC_mask ${f3(S.placement_cc_mask)} as given`;
  if (d && d.kept) t += `, docked by a global search (every orientation, both hands: cc ${f3(d.cc)}${d.cc_other_hand != null ? `, other hand ${f3(d.cc_other_hand)}` : ''}, ${esc(d.confidence || '')}, ${d.seconds} s) to CC_mask ${f3(S.placed_cc_mask)}`;
  else if (d) t += `; a global search found nothing better (cc ${f3(d.cc)})`;
  if (S.anchor_cc_mask != null) t += `; after the fit ${f3(S.anchor_cc_mask)}`;
  t += '.';
  if (S.frames_mirrored) t += ' <b>The frames are mirrored</b> (the model fits the other hand): the frame maps written by this job are the mirrored ones.';
  return `<p class="mp-note">${t}</p>`;
}

function nearest(trace, z) {
  const Z = trace && trace.z;
  if (!Z || !Z.length || !z) return 0;
  let best = 0, bd = Infinity;
  Z.forEach((p, f) => { let d = 0; for (let k = 0; k < p.length; k++) d += ((z[k] || 0) - p[k]) ** 2; if (d < bd) { bd = d; best = f; } });
  return best;
}

// the model of a ModelMorph job in a viewer that shows its frame maps: returns {show(x), frame, pos, frames, smooth,
// set(colour), model, viewer}. x is a position in frames (fractional between two): every frame's map is loaded once
// (dash.js openViewer frames: volume.js loadFrames, one grid and range, so one threshold holds in every frame) and
// crossfaded (setFrame), the model's coordinates and ribbon mixed between the two frames (modelview.js blendFrames,
// each frame's ribbon made once). smooth = both: then a page plays it at the display's rate (player()). Without them
// (frames that cannot be loaded together, an older modelview) the nearest frame: its map loaded and the ribbon made again
async function scene(o, host, j, trace, onFrame) {
  const maps = trace.frame_maps || [], nF = Math.max(1, trace.frames || maps.length || 1);
  await o.openViewer(host, j, maps.map(p => ({path: p})), {frames: maps.length > 1});
  const sel = host.querySelector('#v3m');
  if (sel) sel.innerHTML = maps.map((p, f) => `<option value="${esc(p)}">frame ${f + 1}${trace.labels && trace.labels[f] ? ` · ${esc(trace.labels[f])}` : ''}</option>`).join('');
  for (let k = 0; k < 200 && !(o.getViewer() && o.getViewer().head); k++) await new Promise(r => setTimeout(r, 100));
  const vw = o.getViewer(), canvas = host.querySelector('canvas');
  if (!vw || !vw.head || !canvas || !window.CelerisModelView) return null;
  const R = trace.residues;
  R.disp = trace.disp[0].slice(); R.step = trace.step[0].slice(); R.domain = trace.domain.slice();
  R.moved = (trace.moved && trace.moved.length ? trace.moved : trace.disp.reduce((m, d) => m.map((x, i) => Math.max(x ?? 0, d[i] ?? 0)), trace.disp[0].map(() => 0))).slice();
  if (trace.cc) R.cc = trace.cc[0].slice();
  const G = window.CelerisModelGeom;
  const dmax = Math.max(trace.disp_max || 0, 0.5);
  G.RANGE.disp = [dmax, 0]; G.RANGE.moved = [dmax, 0]; G.RANGE.step = [Math.max(dmax / Math.max((trace.frames || 2) - 1, 1) * 1.5, 0.2), 0];
  const nd = Math.max(1, ...trace.domain.filter(x => x != null)); G.RANGE.domain = [1, nd];
  let ov;
  try { ov = window.CelerisModelView.attach(vw, canvas, trace, {}); } catch (e) { console.warn('morph view', e); return null; }
  // the map a see-through shell around the model, the model as a ribbon coloured by how much it moves (a large model's
  // trace holds its backbone only: modelmorph.PAGE_ATOMS)
  ov.set({mode: 'ribbon', colorBy: 'moved', surface: 'transparent', transparency: 0.8});
  if (ov.home) ov.home();
  const idx = Int32Array.from({length: trace.n_atoms}, (_, i) => i);
  const slider = host.querySelector('#v3l');
  const framed = !!(vw.frames && vw.frames.n === maps.length && maps.length === nF);
  const blended = !!(ov.setFrames && (trace.frames_xyz || []).length === nF && ov.setFrames(trace.frames_xyz) === nF);
  let cur = -1, pos = 0, gen = 0, colour = 'moved', look = 'cartoon';
  const nres = (trace.residues && trace.residues.key || []).length;
  // a look (STYLES): the tube = every residue coil; side chains = the layered display (ChimeraX's: the cartoon whole, each
  // residue's atoms over it, the backbone left to the cartoon). setCartoon marks the frames' ribbons to be made again
  // (blendFrames); the sticks follow the blended atoms
  // (only what changes is redone: the page opens on the cartoon as the trace made it, with no ribbon or frames made again)
  let shaped = false, sticks = false;
  const style = s => {
    if (s === 'sides' && trace.backbone_only) s = 'cartoon';
    look = s;
    const tube = s === 'tube';
    if (ov.setCartoon && (tube || shaped)) { ov.setCartoon(null, tube ? new Uint8Array(nres) : null, {key: tube ? 'morph-tube' : 'morph-ss'}); shaped = tube; }
    if (s === 'sides' && ov.display) { ov.display({atoms: new Uint8Array(nres).fill(1), cartoon: new Uint8Array(nres).fill(1)}); sticks = true; }
    else if (sticks && ov.reps) { ov.reps(null); sticks = false; }
    if (blended) ov.blendFrames(Math.floor(pos), Math.min(nF - 1, Math.floor(pos) + 1), pos - Math.floor(pos));
  };
  const perFrame = () => colour === 'disp' || colour === 'step' || colour === 'cc';
  const show = async x => {
    x = Math.max(0, Math.min(nF - 1, +x || 0));
    const a = Math.floor(x), b = Math.min(nF - 1, a + 1), t = x - a, f = Math.round(x);
    pos = x;
    if (framed) vw.setFrame(a, b, t);
    if (blended) ov.blendFrames(a, b, t);
    if (f === cur) return;
    cur = f; const g = ++gen;
    const hd = vw.head, absLv = hd && slider ? hd.min + (hd.max - hd.min) * slider.value / 1000 : null;
    if (!blended) ov.moveAtoms(idx, trace.frames_xyz[f], {ribbon: true});
    R.disp = trace.disp[f]; R.step = trace.step[f]; if (trace.cc) R.cc = trace.cc[f];
    if (perFrame() || !blended) ov.recolor();
    if (onFrame) onFrame(f);
    if (sel && maps[f]) {
      sel.value = maps[f];                       // the Map menu names the nearest frame (no event: nothing to load)
      if (framed) return;
      sel.dispatchEvent(new Event('change'));    // one map at a time: load it, keep the density level
      for (let k = 0; k < 100 && vw.head === hd; k++) await new Promise(r => setTimeout(r, 50));
      const h2 = vw.head;
      if (g === gen && absLv != null && h2 && h2 !== hd && h2.max > h2.min) {      // the same density level in every frame
        slider.value = Math.round(1000 * (absLv - h2.min) / (h2.max - h2.min)); slider.dispatchEvent(new Event('input', {bubbles: true}));
      }
    }
  };
  cur = 0;
  const sc = {show, get frame() { return cur; }, get pos() { return pos; }, frames: nF, smooth: framed && blended, onPick: null,
              set: c => { colour = c; ov.set({colorBy: c}); ov.recolor(); }, style, get look() { return look; }, model: ov, viewer: vw};
  // a frame chosen in the viewer's Map menu: the model and the page's slider go there too (player().go)
  if (sel) sel.addEventListener('change', () => { if (sel.selectedIndex !== cur) (sc.onPick || show)(sel.selectedIndex); });
  return sc;
}

// play / pause, speed and bounce / loop of a scene, at the display's rate (requestAnimationFrame): the position moves
// speed frames a second, the slider (step 'any') scrubs it continuously. A scene that is not smooth steps whole frames.
// els: {button, slider, speed (select, frames / s), mode (select: bounce / loop), root (the page part: playing stops
// when it leaves the document)}. Returns {stop, go(x), playing}
const PREF = (k, d) => { try { return localStorage.getItem('celeris-morph-' + k) || d; } catch (e) { return d; } };
const KEEP = (k, v) => { try { localStorage.setItem('celeris-morph-' + k, v); } catch (e) { /* no storage */ } };
function controls(id) {
  addStyle();
  return `<select id="${id}sp" class="mv-sel" aria-label="speed" title="frames per second">${['0.5', '1', '2', '4'].map(v =>
      `<option value="${v}"${v === PREF('speed', '1') ? ' selected' : ''}>${v} frame${v === '1' ? '' : 's'}/s</option>`).join('')}</select>
    <select id="${id}md" class="mv-sel" aria-label="at the end" title="at the last frame: back again, or from the first">${[['bounce', 'back and forth'], ['loop', 'loop']].map(([v, l]) =>
      `<option value="${v}"${v === PREF('mode', 'bounce') ? ' selected' : ''}>${l}</option>`).join('')}</select>`;
}
function player(sc, els) {
  const n = sc.frames, {button, slider, speed, mode, root} = els;
  let raf = 0, last = 0, dir = 1, acc = 0, busy = false;
  slider.min = 0; slider.max = Math.max(n - 1, 0); slider.step = sc.smooth ? 'any' : '1';
  const icon = () => { button.textContent = raf ? '❚❚' : '▶'; button.setAttribute('aria-label', raf ? 'pause' : 'play'); };
  const go = x => { slider.value = x; return sc.show(x); };
  const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; icon(); };
  const tick = now => {
    if (!raf) return;
    if (!document.contains(root)) { stop(); return; }
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000)); last = now;
    const v = +(speed && speed.value) || 1, loop = mode && mode.value === 'loop';
    if (sc.smooth) {
      let x = sc.pos + dir * v * dt;
      if (x > n - 1) { if (loop) x = 0; else { dir = -1; x = Math.max(0, 2 * (n - 1) - x); } }
      if (x < 0) { dir = 1; x = Math.min(n - 1, -x); }
      go(x);
    } else if (!busy && (acc += v * dt) >= 1) {    // whole frames, each when the last one is shown
      acc = 0;
      let f = sc.frame + dir;
      if (f > n - 1) { if (loop) f = 0; else { dir = -1; f = Math.max(0, n - 2); } }
      if (f < 0) { dir = 1; f = Math.min(1, n - 1); }
      busy = true; Promise.resolve(go(f)).finally(() => { busy = false; });
    }
    raf = requestAnimationFrame(tick);
  };
  button.onclick = () => {
    if (raf) { stop(); return; }
    if (n < 2) return;
    if (!sc.smooth) acc = 0;
    last = performance.now(); raf = requestAnimationFrame(tick); icon();
  };
  slider.oninput = () => { stop(); sc.show(+slider.value); };
  if (speed) speed.onchange = () => KEEP('speed', speed.value);
  if (mode) mode.onchange = () => KEEP('mode', mode.value);
  icon();
  const out = {stop, go: x => { stop(); return go(x); }, get playing() { return !!raf; }};
  sc.onPick = out.go;
  return out;
}

// ---------------------------------------------------------------- what changes between two frames (morphcontacts.py)
const KIND = {hbond: 'H-bond', salt_bridge: 'salt bridge', contact: 'contact'};
const KINDS = ['hbond', 'salt_bridge', 'contact'];
const ROWS = 300;                                 // changes listed at once (the CSV holds every one)
const DASHES = 150;                               // pairs drawn at once with "draw the listed changes"
const resl = (c, r, n) => `${esc(c)}:${esc(r)} <span class="muted">${esc(n)}</span>`;
const sgn = v => typeof v === 'number' ? `${v > 0 ? '+' : ''}${v.toFixed(Math.abs(v) >= 100 ? 0 : 1)}` : '–';
const POLL_MS = 2000;                             // asking again while the contacts are computed
const secs = s => s < 90 ? `${Math.max(Math.round(s), 1)} s` : `${Math.round(s / 60)} min`;
// while morphcontacts' process works: "computing contacts… (~N s)" (the time left of its estimate), frames measured
function waitText(w) {
  const est = w.estimate_s, el = w.elapsed_s || 0;
  const left = est == null ? '' : el < est ? ` (~${secs(est - el)} left)` : ` (longer than the ~${secs(est)} estimated)`;
  const fr = w.total ? `, frame ${w.done || 0} of ${w.total} measured` : '';
  const other = w.running && w.what && w.running !== w.what ? ` – after the comparison already running (${w.running === 'steps' ? 'frame by frame' : `frames ${w.running.replace('-', ' → ')}`})` : '';
  return `computing contacts…${left}${fr}${other}. They are kept for the next visit.`;
}
// a series over the frames as a small line (the two compared frames marked)
function spark(vals, fa, fb) {
  const W = 96, H = 22, n = vals.length; if (n < 2) return '';
  const lo = Math.min(...vals), hi = Math.max(...vals), sp = hi - lo || 1;
  const x = i => (i * (W - 4) / (n - 1) + 2).toFixed(1), y = v => (H - 3 - (v - lo) / sp * (H - 6)).toFixed(1);
  const dot = i => i >= 0 && i < n ? `<circle cx="${x(i)}" cy="${y(vals[i])}" r="2.2" fill="currentColor"/>` : '';
  return `<svg class="mp-sp" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true"><polyline fill="none" stroke="currentColor" stroke-width="1.2" opacity="0.7" points="${vals.map((v, i) => `${x(i)},${y(v)}`).join(' ')}"/>${dot(fa)}${dot(fb)}</svg>`;
}
function changesCard(host, o, j, S, ctx) {
  const F = S.frames || 0;
  if (F < 2) { host.remove(); return; }
  const A0 = S.anchor_frame || 1;
  const opts = sel => Array.from({length: F}, (_, f) => `<option value="${f + 1}"${f + 1 === sel ? ' selected' : ''}>frame ${f + 1}${f + 1 === A0 ? ' (anchor)' : ''}</option>`).join('');
  const series = !/^(bins|states)/.test(S.frames_label || '') && !(S.cross_validation || {}).tested;
  const ends = [[1, F, 'first → last']].concat(A0 > 1 ? [[1, A0, 'first → anchor']] : [], A0 < F ? [[A0, F, 'anchor → last']] : []);
  host.innerHTML = `<h3>What changes <span class="muted">interfaces, top movers, hydrogen bonds, salt bridges and contacts${S.frames_label ? ` · ${esc(S.frames_label)}` : ''}</span></h3>
    <div class="mp-chbar">${ends.length > 1 ? seg('mpce', ends.map(([a, b, l]) => [`${a}-${b}`, l])) : ''}
      <label>from <select id="mpca" class="mv-sel" aria-label="first frame">${opts(1)}</select></label>
      <label>to <select id="mpcb" class="mv-sel" aria-label="second frame">${opts(F)}</select></label>
      <button type="button" class="btn quiet" id="mpcsteps" title="each frame against the next: changes, findings and those within noise (computed on request)">Frame by frame…</button>
      ${series ? `<button type="button" class="btn quiet" id="mpcremake" title="a Variability maps job reconstructs the particles in bins along the mode (half maps each), then this model is fitted to them again: cross-validated, and the changes get a noise floor">Remake with reconstructed frames</button>` : ''}
      <span class="muted" id="mpcst"></span></div>
    <div id="mpcmsg"></div><div id="mpcsteptab"></div>
    <div id="mpcbody"><p class="muted">comparing the frames…</p></div>`;
  const body = host.querySelector('#mpcbody'), selA = host.querySelector('#mpca'), selB = host.querySelector('#mpcb');
  const state = {tab: 'gained', kinds: new Set(KINDS), iface: false, bodies: false, side: false, small: false, all: false, sel: null, d: null};
  let gen = 0, list = [], resIdx = null, firstAtom = null;
  const traceMaps = () => {                        // residue key -> trace residue; trace residue -> its first atom
    const T = ctx.trace; if (!T || resIdx) return;
    resIdx = new Map(((T.residues || {}).key || []).map((k, i) => [k, i]));
    firstAtom = new Map(); (T.res || []).forEach((r, i) => { if (!firstAtom.has(r)) firstAtom.set(r, i); });
  };
  const resOf = (c, r, n) => { traceMaps(); return resIdx ? resIdx.get(`${c}:${r}:${n}`) ?? -1 : -1; };
  // an atom of the frames' model in the page's trace: the same index when the trace holds every heavy atom
  // (modelval.write_trace keeps the heavy atoms in file order, as morphcontacts' Frame), else the residue's first atom
  const atomOf = (i, ri) => {
    const T = ctx.trace, d = state.d; if (!T) return -1;
    if (!T.backbone_only && d && d.heavy_index === 'heavy' && T.n_atoms === d.atoms && i >= 0) return i;
    traceMaps(); return ri >= 0 ? firstAtom.get(ri) ?? -1 : -1;
  };
  const xyzAt = a => {                              // an atom's voxel coordinates in the frame shown
    const T = ctx.trace, f = ctx.sc ? ctx.sc.frame : 0, X = T && T.frames_xyz && T.frames_xyz[f];
    return X && a >= 0 ? [X[3 * a], X[3 * a + 1], X[3 * a + 2]] : null;
  };
  const shown = r => state.kinds.has(r.kind) && (!state.iface || r.interface) && (!state.bodies || r.inter_body)
    && (state.side || !r.model_only) && (state.small || r.status === 'change');
  const filtered = () => (state.d ? state.d.changes : []).filter(r => r.change === state.tab && shown(r));
  const dash = (r, on) => {
    const a = atomOf(r.i, resOf(r.chain1, r.res1, r.name1)), b = atomOf(r.j, resOf(r.chain2, r.res2, r.name2));
    return a < 0 || b < 0 ? null : {a, b, color: r.change === 'gained' ? '#7ee787' : '#ff7b72', width: on ? 2.4 : 1.4,
      dash: r.kind === 'contact' ? [2, 3] : [5, 3], label: on ? undefined : false};
  };
  const draw = () => {
    const v = ctx.sc && ctx.sc.model; if (!v || !v.overlay) return;
    const rows = state.all ? list.slice(0, DASHES) : state.sel && state.sel.kind ? [state.sel] : [];
    v.overlay({dashes: rows.map(r => dash(r, r === state.sel)).filter(Boolean)});
  };
  const pickChange = r => {
    state.sel = r; draw();
    body.querySelectorAll('#mpctab tr[data-k]').forEach(tr => tr.classList.toggle('sel', list[+tr.dataset.k] === r));
    const sc = ctx.sc; if (!sc) return;
    // the frame where the pair is in contact: the second for a gain, the first for a loss
    const f = (r.change === 'gained' ? state.d.frames[1] : state.d.frames[0]) - 1;
    Promise.resolve(ctx.go ? ctx.go(f) : sc.show(f)).then(() => {
      const r1 = resOf(r.chain1, r.res1, r.name1), p = xyzAt(atomOf(r.i, r1)), q = xyzAt(atomOf(r.j, resOf(r.chain2, r.res2, r.name2)));
      if (r1 >= 0 && sc.model.highlight) sc.model.highlight(r1);
      if (p && q && sc.model.centreAt) sc.model.centreAt([0, 1, 2].map(k => (p[k] + q[k]) / 2), {span_a: 22});
    });
  };
  const pickMover = m => {
    const sc = ctx.sc; if (!sc) return;
    state.sel = m; draw();
    const ri = resOf(m.chain, m.res, m.name), p = xyzAt(atomOf(m.i, ri));
    if (ri >= 0 && sc.model.highlight) sc.model.highlight(ri);
    if (p && sc.model.centreAt) sc.model.centreAt(p, {span_a: 24});
  };
  const floorOf = d => d.floor || (d.overview || {}).floor || null;
  const moversHtml = (M, fl) => {
    const half = fl && M.floor_a != null;
    const row = (m, k) => `<tr data-m="${k}" class="${m.within_noise ? 'sc' : ''}"><td class="l">${resl(m.chain, m.res, m.name)}</td><td>${f2(m.moved_a)} Å</td><td>${f2(m.atom_max_a)} Å</td>${half ? `<td>${f2(m.half_diff_a)} Å${m.within_noise ? ' <span class="muted">noise</span>' : ''}</td>` : ''}<td>${m.body ?? '–'}</td><td>${m.hinge ? 'hinge' : ''}</td></tr>`;
    const top = (M.top || []).slice(0, 20);
    return `<h4>Top movers <span class="muted">C-alpha displacement, median ${f2(M.median_a)} Å${half ? ` · noise floor ${f2(M.floor_a)} Å (${M.above_floor} residues above it)` : ''}</span></h4>
      <div class="mp-tw mp-scroll"><table class="mp-t" id="mpcmv"><thead><tr><th class="l">residue</th><th title="the C-alpha's displacement between the two frames (the frames' common map frame, as displacement.csv)">C-alpha</th><th title="the largest displacement of any of its heavy atoms">any atom</th>${half ? `<th title="this residue's C-alpha difference between the two half fits of the anchor frame; a move not above max(this, the floor) is within noise">half fits</th>` : ''}<th title="its rigid body (the job's bodies)">body</th><th></th></tr></thead><tbody>${top.map(row).join('')}</tbody></table></div>
      ${(M.per_body || []).length > 1 ? `<h4>Largest per body</h4><div class="mp-tw"><table class="mp-t" id="mpcmb"><thead><tr><th class="l">body</th><th>median</th><th class="l">largest</th><th>moved</th></tr></thead><tbody>${M.per_body.map((c, k) => `<tr data-b="${k}"><td class="l">${c.body}</td><td>${f2(c.median_a)} Å</td><td class="l">${resl(c.top.chain, c.top.res, c.top.name)}</td><td>${f2(c.top.moved_a)} Å</td></tr>`).join('')}</tbody></table></div>` : ''}
      ${(M.per_chain || []).length > 1 ? `<h4>Largest per chain</h4><div class="mp-tw mp-scroll"><table class="mp-t" id="mpcmc"><thead><tr><th class="l">chain</th><th>median</th><th class="l">largest</th><th>moved</th></tr></thead><tbody>${M.per_chain.map((c, k) => `<tr data-c="${k}"><td class="l">${esc(c.chain)}</td><td>${f2(c.median_a)} Å</td><td class="l">${resl(c.top.chain, c.top.res, c.top.name)}</td><td>${f2(c.top.moved_a)} Å</td></tr>`).join('')}</tbody></table></div>` : ''}`;
  };
  const countsHtml = (d, fl) => KINDS.map(k => {
    const c = d.counts[k] || {}, small = fl ? c.within_noise : c.borderline;
    return `<span>${KIND[k]}s <span class="g">+${c.gained || 0}</span> <span class="x">−${c.lost || 0}</span> <span class="muted">(${(c.gained_findings || 0) + (c.lost_findings || 0)} findings; ${(small || 0).toLocaleString()} ${fl ? 'within noise' : 'near the cutoff'}, ${(c.kept || 0).toLocaleString()} kept)</span></span>`;
  }).join(' · ');
  // interfaces: PISA's buried area / dG / bonds of every pair at both frames (bodies first, then chains) with its curve
  const ifaceHtml = (d, fl) => {
    const I = d.interfaces || {}, cur = (d.overview || {}).curves || {}, fa = d.frames[0] - 1, fb = d.frames[1] - 1;
    const part = (g, name) => {
      const x = I[g]; if (!x) return '';
      const C = new Map((cur[g] || []).map(c => [c.pair, c]));
      const P = (x.pairs || []).filter(p => (p.area_a || 0) >= 50 || (p.area_b || 0) >= 50 || p.changes).slice(0, 24);
      const W = (x.within || []).filter(p => p.changes);
      const pm = (p, k) => p[k + '_gained'] != null ? `<span class="g">+${p[k + '_gained']}</span> <span class="x">−${p[k + '_lost']}</span>` : '';
      const lab = p => g === 'bodies' ? `body ${esc(p.a)} – body ${esc(p.b)}` : `${esc(p.a)} – ${esc(p.b)}`;
      return `${P.length ? `<h4>Between ${name}</h4><div class="mp-tw mp-scroll"><table class="mp-t"><thead><tr><th class="l">${name.replace(/s$/, '')} pair</th><th title="PISA's interface area (half the buried surface of both sides), frame ${fa + 1} → ${fb + 1}">area Å²</th><th title="change of the area${fl ? '; the noise floor = its difference between the two half fits of the anchor frame' : ''}">Δ${fl ? ' (floor)' : ''}</th><th title="PISA's solvation energy of the interface (kcal/mol)">ΔG</th><th title="PISA's interface H-bonds / salt bridges">H-bonds · salt</th><th title="bonds gained / lost between the two frames above the ${fl ? 'noise floor' : 'margin'}">changed</th><th class="l">area over the frames</th></tr></thead><tbody>
        ${P.map(p => `<tr class="${p.area_within_noise ? 'sc' : ''}"><td class="l">${lab(p)}</td><td>${p.area_a != null ? `${Math.round(p.area_a)} → ${Math.round(p.area_b)}` : '–'}</td><td>${sgn(p.d_area)}${fl && p.floor_area != null ? ` <span class="muted">(${Math.round(p.floor_area)})</span>` : ''}</td><td>${p.dg_a != null ? `${f2(p.dg_a)} → ${f2(p.dg_b)}` : '–'}</td><td>${p.hbonds_a != null ? `${p.hbonds_a}→${p.hbonds_b} · ${p.salt_a}→${p.salt_b}` : '–'}</td><td>${pm(p, 'hbond')} ${pm(p, 'contact')}</td><td class="l">${C.has(p.pair) ? spark(C.get(p.pair).area, fa, fb) : ''}</td></tr>`).join('')}</tbody></table></div>` : ''}
        ${W.length ? `<p class="mp-note">Within one ${name.replace(/s$/, '')}: ${W.slice(0, 12).map(p => `${g === 'bodies' ? 'body ' : ''}${esc(p.a)} <span class="g">+${KINDS.reduce((s, k) => s + p[k + '_gained'], 0)}</span> <span class="x">−${KINDS.reduce((s, k) => s + p[k + '_lost'], 0)}</span> (${p.findings} findings)`).join(', ')}.</p>` : ''}`;
    };
    return part('bodies', 'bodies') + part('chains', 'chains');
  };
  const tableHtml = fl => {
    list = filtered();
    const d = state.d, fa = d.frames[0], fb = d.frames[1];
    const hidden = d.changes.filter(r => r.change === state.tab && !shown(r) && state.kinds.has(r.kind)).length;
    return `<div class="mp-tw mp-scroll"><table class="mp-t" id="mpctab"><thead><tr><th class="l">pair</th><th class="l">what</th><th title="distance in frame ${fa} → frame ${fb} (salt bridges: the closest such atom pair; contacts: the gap between the atoms' surfaces, ≤ 0.4 Å in contact)">${fa} → ${fb}</th><th title="${fl ? 'the change of that measure, and how many times the noise floor of its class it is' : 'the change of that measure'}">Δ${fl ? ' (× floor)' : ''}</th><th title="the two residues' C-alpha distance change">C-alpha Δ</th><th class="l" title="backbone: both atoms backbone, or the C-alpha atoms move closer / apart by at least ${fl ? "the floor's C-alpha pair spread" : `${MARGIN} Å`}; side chain: only the side chains rearrange">carried by</th></tr></thead><tbody>
      ${list.slice(0, ROWS).map((r, k) => `<tr data-k="${k}" class="${r.finding ? '' : 'sc'}${r === state.sel ? ' sel' : ''}"><td class="l">${resl(r.chain1, r.res1, r.name1)} ${esc(r.atom1)} – ${resl(r.chain2, r.res2, r.name2)} ${esc(r.atom2)}</td><td class="l">${KIND[r.kind]}${r.kind === 'hbond' ? ` <span class="muted">${esc(r.atoms)}</span>` : ''}${r.interface ? ' · interface' : ''}${r.inter_body ? ` · bodies ${r.body1}–${r.body2}` : ''}${r.hinge ? ' · hinge' : ''}</td><td>${f2(r.d_a)} → ${f2(r.d_b)}</td><td>${sgn(r.d_change)}${r.vs_floor != null ? ` <span class="muted">(×${r.vs_floor.toFixed(1)})</span>` : ''}</td><td>${sgn(r.ca_change)}</td><td class="l">${esc(r.support)}${r.model_only ? ' <span class="muted">(model only)</span>' : r.status !== 'change' ? ` <span class="muted">(${r.status === 'within_noise' ? 'within noise' : 'near the cutoff'})</span>` : ''}</td></tr>`).join('')}
      </tbody></table></div>
      <p class="mp-note">${list.length ? `${list.length.toLocaleString()} listed${list.length > ROWS ? `, the first ${ROWS} shown (the CSV lists all)` : ''}.` : 'Nothing listed with these filters.'}${hidden ? ` ${hidden} more hidden (${state.side ? '' : `model-only side-chain changes: side chains are not placed at ${f2(d.frames_res_a)} Å; `}${state.small ? '' : fl ? 'changes within noise' : 'changes near the cutoff'}).` : ''}</p>`;
  };
  const render = () => {
    const d = state.d, cn = d.counts, fl = floorOf(d), n = k => KINDS.reduce((a, x) => a + (state.kinds.has(x) ? (cn[x] || {})[k] || 0 : 0), 0);
    const cav = d.caveats || [];
    host.querySelector('#mpcst').innerHTML = `${(d.residues || 0).toLocaleString()} residues${d.source === 'request' ? ' · computed on request' : ''}${d.csv && o.file ? ` · <a href="${o.file(d.csv)}" download title="every change between these two frames, with distances, the floor and the support">CSV</a>` : ''}`;
    host.querySelectorAll('[data-mpce]').forEach(b => { const on = b.dataset.mpce === `${d.frames[0]}-${d.frames[1]}`; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
    body.innerHTML = `${d.transition ? `<p class="mp-tr"><b>${esc(d.transition)}</b></p>` : ''}${cav.length ? `<div class="mp-cav" role="note">${cav.map(c => `<p>${esc(c)}</p>`).join('')}</div>` : ''}
      <p class="mp-note">${countsHtml(d, fl)}. ${fl ? `A change is listed when its distance (or a contact's gap) changes by more than the noise floor of its class (backbone ${f2((fl.delta_a || {}).backbone)} Å, side chain ${f2((fl.delta_a || {}).side_chain)} Å).` : `A change crosses its cutoff by at least ${MARGIN} Å; only those carried by the backbone are findings.`} Bonds by PISA's rules (H-bond ≤ 3.89 Å with angle and capacity checks, salt bridge ≤ 4 Å), contacts by the definition of UCSF ChimeraX (Pettersen et al. 2021).</p>
      ${ifaceHtml(d, fl)}
      <div class="mp-chg"><div>${moversHtml(d.movers || {}, fl)}</div>
      <div><h4>Bond and contact changes <span class="muted">frame ${d.frames[0]} → ${d.frames[1]}</span></h4>
        <div class="mp-chbar">${seg('mpct', [['gained', `Gained ${n('gained')}`], ['lost', `Lost ${n('lost')}`]])}
          ${KINDS.map(k => `<label><input type="checkbox" data-kind="${k}"${state.kinds.has(k) ? ' checked' : ''}>${KIND[k]}s</label>`).join('')}
          <label title="pairs of two chains"><input type="checkbox" id="mpci"${state.iface ? ' checked' : ''}>interface only</label>
          <label title="pairs of two rigid bodies"><input type="checkbox" id="mpcbd"${state.bodies ? ' checked' : ''}>between bodies</label>
          <label title="side-chain changes at ${f2(d.frames_res_a)} Å: properties of the fitted model, not of the map${d.side_chains_resolved ? ' (the frames place side chains: none are model only)' : ''}"><input type="checkbox" id="mpcsc"${state.side ? ' checked' : ''}>model-only side chains</label>
          <label title="${fl ? 'changes not larger than the noise floor' : 'changes that cross their cutoff by less than the margin'}"><input type="checkbox" id="mpcsm"${state.small ? ' checked' : ''}>${fl ? 'within noise' : 'near the cutoff'} too</label>
          <label title="draw every listed pair in the 3D view (dashed: green gained, red lost)"><input type="checkbox" id="mpcall"${state.all ? ' checked' : ''}>draw the listed</label></div>
        <div id="mpclist">${tableHtml(fl)}</div></div></div>`;
    body.querySelectorAll('[data-mpct]').forEach(b => { const on = b.dataset.mpct === state.tab; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
    draw();
  };
  const relist = () => { body.querySelector('#mpclist').innerHTML = tableHtml(floorOf(state.d)); draw(); };
  body.addEventListener('click', e => {
    const t = e.target.closest('[data-mpct]');
    if (t) { state.tab = t.dataset.mpct; body.querySelectorAll('[data-mpct]').forEach(b => { const on = b === t; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); }); relist(); return; }
    const tr = e.target.closest('tr');
    if (!tr || !state.d) return;
    const M = state.d.movers || {};
    if (tr.dataset.k != null) pickChange(list[+tr.dataset.k]);
    else if (tr.dataset.m != null) pickMover(M.top[+tr.dataset.m]);
    else if (tr.dataset.c != null) pickMover(M.per_chain[+tr.dataset.c].top);
    else if (tr.dataset.b != null) pickMover(M.per_body[+tr.dataset.b].top);
  });
  body.addEventListener('change', e => {
    const t = e.target;
    if (t.dataset.kind) { if (t.checked) state.kinds.add(t.dataset.kind); else state.kinds.delete(t.dataset.kind); }
    else if (t.id === 'mpci') state.iface = t.checked;
    else if (t.id === 'mpcbd') state.bodies = t.checked;
    else if (t.id === 'mpcsc') state.side = t.checked;
    else if (t.id === 'mpcsm') state.small = t.checked;
    else if (t.id === 'mpcall') state.all = t.checked;
    else return;
    if (state.sel && state.sel.kind && !filtered().includes(state.sel)) state.sel = null;
    relist();
  });
  // a comparison not in a file yet is computed in a process of its own (morphcontacts.request): {state: computing}
  // comes back at once and the card asks again every POLL_MS until it is there; {state: failed} shows the error
  const ask = async (url, live, wait, retry) => {
    for (;;) {
      const d = await o.api(url + (retry ? '&retry=1' : ''));
      retry = false;
      if (!live()) return null;
      if (d.state !== 'computing') return d;
      wait(d);
      await new Promise(r => setTimeout(r, POLL_MS));
      if (!live()) return null;
    }
  };
  const failed = (box, d, again) => {
    // (refused: a viewer of a project with users starts no computation - nothing to try again)
    if (d.refused) { box.innerHTML = `<p class="muted">Not computed yet: ${esc(d.error || '')}.</p>`; return; }
    box.innerHTML = `<p class="mp-warn">Computing the contacts failed: ${esc(d.error || 'unknown error')}. <button type="button" class="btn quiet" data-mpcretry>Try again</button></p>`;
    box.querySelector('[data-mpcretry]').onclick = () => again(true);
  };
  const load = async (retry = false) => {
    const a = +selA.value, b = +selB.value, g = ++gen;
    if (a === b) { body.innerHTML = '<p class="muted">Choose two different frames.</p>'; return; }
    body.innerHTML = '<p class="muted">comparing the frames…</p>';
    try {
      const d = await ask(`/api/project/latent/morph/contacts?job=${encodeURIComponent(j.name)}&a=${a}&b=${b}`,
        () => g === gen && host.isConnected, w => { body.innerHTML = `<p class="muted" id="mpcwait">${waitText(w)}</p>`; }, retry);
      if (!d || g !== gen) return;
      if (d.state === 'failed') { failed(body, d, load); return; }
      state.d = d; state.sel = null;
      render();
    } catch (e) { if (g === gen) body.innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
  };
  host.querySelector('.mp-chbar').addEventListener('click', e => {
    const t = e.target.closest('[data-mpce]'); if (!t) return;
    const [a, b] = t.dataset.mpce.split('-'); selA.value = a; selB.value = b; load();
  });
  selA.onchange = selB.onchange = () => load();
  const msg = host.querySelector('#mpcmsg'), stepsBox = host.querySelector('#mpcsteptab');
  let sgen = 0;
  const loadSteps = async (retry = false) => {
    const g = ++sgen;
    stepsBox.innerHTML = '<p class="muted">comparing each frame with the next…</p>';
    try {
      const d = await ask(`/api/project/latent/morph/contacts/steps?job=${encodeURIComponent(j.name)}`,
        () => g === sgen && host.isConnected && !!stepsBox.innerHTML, w => { stepsBox.innerHTML = `<p class="muted">${waitText(w)}</p>`; }, retry);
      if (!d || g !== sgen) return;
      if (d.state === 'failed') { failed(stepsBox, d, loadSteps); return; }
      const pm = x => `<span class="g">+${x.gained}</span> <span class="x">−${x.lost}</span> <span class="muted">${x.findings}</span>`;
      stepsBox.innerHTML = `<h4>Frame by frame <span class="muted">gained / lost above the ${d.floor ? 'noise floor' : 'margin'}, findings in grey; click a step to compare it</span></h4>
        <div class="mp-tw mp-scroll"><table class="mp-t" id="mpcstep"><thead><tr><th class="l">step</th><th title="rms C-alpha move">C-alpha rms</th>${KINDS.map(k => `<th>${KIND[k]}s</th>`).join('')}<th title="${d.floor ? 'within noise' : 'near the cutoff'}">small</th></tr></thead><tbody>
        ${d.steps.map(r => `<tr data-st="${r.frames[0]}-${r.frames[1]}"${r.transition ? ` title="${esc(r.transition)}"` : ''}><td class="l">${r.transition ? esc(r.transition) : `${r.frames[0]} → ${r.frames[1]}`}</td><td>${f2(r.ca_rms_a)} Å</td>${KINDS.map(k => `<td>${pm(r[k])}</td>`).join('')}<td>${KINDS.reduce((s, k) => s + r[k].small, 0)}</td></tr>`).join('')}</tbody></table></div>`;
      stepsBox.querySelectorAll('tr[data-st]').forEach(tr => tr.onclick = () => { const [a, b] = tr.dataset.st.split('-'); selA.value = a; selB.value = b; load(); });
    } catch (e) { if (g === sgen) stepsBox.innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
  };
  host.querySelector('#mpcsteps').onclick = () => {
    if (stepsBox.innerHTML) { stepsBox.innerHTML = ''; sgen++; return; }
    loadSteps();
  };
  const rb = host.querySelector('#mpcremake');
  if (rb) rb.onclick = async () => {
    rb.disabled = true; msg.innerHTML = '<p class="muted">queueing…</p>';
    try {
      const d = await o.api('/api/project/latent/morph/remake', {job: j.name});
      msg.innerHTML = `<p class="mp-note">Queued ${esc(d.frames)} (${d.n_bins} bins along mode ${d.mode}) and <a href="#" id="mpcnew">${esc(d.job)}</a>, which fits the model to them when they are done.</p>`;
      const a = msg.querySelector('#mpcnew'); if (a && o.open) a.onclick = e => { e.preventDefault(); o.open(d.job); };
    } catch (e) { msg.innerHTML = `<p class="mp-warn">${esc(e.message)}</p>`; rb.disabled = false; }
  };
  load();
  return {redraw: draw};
}

function addStyle() {
  if (!document.getElementById('mp-style')) {
    const s = document.createElement('style'); s.id = 'mp-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
}
// the StatePathway's landscape with the frames (its states) on it: G along the axis (1D) or as a map (2D; a third axis
// minimised over), the states at their centres joined in the route's order; a click goes to that frame. Returns mark(f)
function landscape(box, L, S, go) {
  const g = L.grid || {}, n = g.n || [], d = n.length;
  if (!box || !d || !L.G) { if (box) box.innerHTML = '<p class="muted">no landscape</p>'; return () => {}; }
  const ax = k => Array.from({length: n[k]}, (_, i) => g.lo[k] + g.step[k] * i);
  const st = S.states || [], fr = L.frames || [];
  const W = 460, H = d === 1 ? 220 : 300, P = {l: 44, r: 12, t: 12, b: 34};
  const cap = 8;
  let G = L.G, X = ax(0), Y = d > 1 ? ax(1) : null;
  if (d === 3) G = G.map(row => row.map(col => Math.min(...col)));                 // (the third axis minimised over)
  const sx = v => P.l + (v - X[0]) / (X[X.length - 1] - X[0] || 1) * (W - P.l - P.r);
  let svg = '', sy;
  const tip = (f, i) => `${f.label}${st[i] && st[i].dG_kT != null ? `, ΔG ${st[i].dG_kT.toFixed(2)}${st[i].dG_err_kT ? ` ± ${st[i].dG_err_kT.toFixed(2)}` : ''} kT` : ''}${st[i] && st[i].to_next && st[i].to_next.barrier_kT != null ? `; barrier to state ${st[i].to_next.state} ${st[i].to_next.barrier_kT.toFixed(2)}${st[i].to_next.barrier_err_kT ? ` ± ${st[i].to_next.barrier_err_kT.toFixed(2)}` : ''} kT` : ''}`;
  if (d === 1) {
    const gv = G.map(v => Math.min(v, cap));
    sy = v => P.t + Math.min(v, cap) / cap * (H - P.t - P.b);
    const sd = L.G_sd || null;
    if (sd) svg += `<path d="${X.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(gv[i] - sd[i]).toFixed(1)}`).join('')}${X.map((x, i) => `L${sx(X[X.length - 1 - i]).toFixed(1)},${sy(gv[X.length - 1 - i] + sd[X.length - 1 - i]).toFixed(1)}`).join('')}Z" fill="currentColor" opacity="0.15"/>`;
    svg += `<path d="${X.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(gv[i]).toFixed(1)}`).join('')}" fill="none" stroke="currentColor" stroke-width="1.5"/>`;
    for (let v = 0; v <= cap; v += 2) svg += `<text x="${P.l - 6}" y="${sy(v) + 4}" text-anchor="end" class="mp-ax">${v}</text>`;
    svg += `<text x="12" y="${(H - P.b + P.t) / 2}" transform="rotate(-90 12 ${(H - P.b + P.t) / 2})" text-anchor="middle" class="mp-ax">G (kT)</text>`;
  } else {
    const Gf = G.flat(), lo = Math.min(...Gf.filter(Number.isFinite)), sy0 = v => H - P.b - (v - Y[0]) / (Y[Y.length - 1] - Y[0] || 1) * (H - P.t - P.b);
    sy = sy0;
    const c = document.createElement('canvas'); c.width = n[0]; c.height = n[1];
    const cx = c.getContext('2d'), im = cx.createImageData(n[0], n[1]);
    for (let i = 0; i < n[0]; i++) for (let k = 0; k < n[1]; k++) {
      const v = Math.min((G[i][k] - lo) / cap, 1), o = 4 * ((n[1] - 1 - k) * n[0] + i);
      im.data[o] = 255 * (0.15 + 0.85 * v); im.data[o + 1] = 255 * (0.25 + 0.55 * (1 - Math.abs(v - 0.5) * 2) * 0.8 + 0.1 * v); im.data[o + 2] = 255 * (0.55 * (1 - v) + 0.2); im.data[o + 3] = 255;
    }
    cx.putImageData(im, 0, 0);
    svg += `<image href="${c.toDataURL()}" x="${P.l}" y="${P.t}" width="${W - P.l - P.r}" height="${H - P.t - P.b}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`;
    svg += `<text x="12" y="${(H - P.b + P.t) / 2}" transform="rotate(-90 12 ${(H - P.b + P.t) / 2})" text-anchor="middle" class="mp-ax">${esc((L.axes[1] || {}).label || 'axis 2')}</text>`;
  }
  svg += `<text x="${(W + P.l) / 2}" y="${H - 6}" text-anchor="middle" class="mp-ax">${esc((L.axes[0] || {}).label || 'axis 1')}</text>`;
  const pt = f => { const p = f.point || []; return [sx(p[0]), d === 1 ? sy(nearestG(p[0])) : sy(p[1])]; };
  function nearestG(x) { let b = 0; X.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(X[b] - x)) b = i; }); return Math.min(G[b], cap); }
  const pts = fr.map(pt);
  svg += `<path d="${pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('')}" fill="none" stroke="var(--accent, #f0a030)" stroke-width="1.5" stroke-dasharray="4 3"/>`;
  svg += pts.map((p, i) => `<g class="mp-lf" data-lf="${i}" style="cursor:pointer"><title>${esc(tip(fr[i], i))}</title><circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="6" fill="var(--panel, #222)" stroke="var(--accent, #f0a030)" stroke-width="2"/><text x="${p[0].toFixed(1)}" y="${(p[1] - 10).toFixed(1)}" text-anchor="middle" class="mp-ax">${esc(String(fr[i].state))}</text></g>`).join('');
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="the free-energy landscape with the states">${svg}</svg>
    <div class="mp-tw"><table class="mp-t"><thead><tr><th class="l">frame</th><th>population</th><th>ΔG</th><th class="l">to the next state</th>${st.some(x => x.resolution_a) ? '<th>map</th>' : ''}</tr></thead><tbody>${st.map((x, i) => `<tr data-lf="${i}" style="cursor:pointer"><td class="l">${i + 1} · state ${x.state}</td><td>${(x.population * 100).toFixed(1)}${x.population_err ? ` ± ${(x.population_err * 100).toFixed(1)}` : ''} %</td><td>${x.dG_kT != null ? `${x.dG_kT.toFixed(2)}${x.dG_err_kT ? ` ± ${x.dG_err_kT.toFixed(2)}` : ''} kT` : '–'}</td><td class="l">${x.to_next ? `state ${x.to_next.state}: ΔG ${x.to_next.dG_kT != null ? `${x.to_next.dG_kT > 0 ? '+' : ''}${x.to_next.dG_kT.toFixed(2)}${x.to_next.dG_err_kT ? ` ± ${x.to_next.dG_err_kT.toFixed(2)}` : ''}` : '–'}${x.to_next.barrier_kT != null ? `, barrier ${x.to_next.barrier_kT.toFixed(2)}${x.to_next.barrier_err_kT ? ` ± ${x.to_next.barrier_err_kT.toFixed(2)}` : ''}` : ''} kT` : ''}</td>${st.some(y => y.resolution_a) ? `<td>${x.resolution_a ? `${x.resolution_a.toFixed(1)} Å` : '–'}</td>` : ''}</tr>`).join('')}</tbody></table></div>`;
  box.querySelectorAll('[data-lf]').forEach(e => e.addEventListener('click', () => go(+e.dataset.lf)));
  return f => box.querySelectorAll('.mp-lf').forEach(e => { const on = +e.dataset.lf === f; e.querySelector('circle').setAttribute('fill', on ? 'var(--accent, #f0a030)' : 'var(--panel, #222)'); });
}

async function mount(st, o) {
  addStyle();
  const j = o.job, S = j.summary || {};
  const fig = (j.files || []).find(f => /morph\.png$/.test(f.path));
  j._heroFigs = fig ? [fig.path] : [];
  const has = n => (j.files || []).find(f => f.path.split('/').pop().replace(/^j\d+_/, '') === n);   // (result files carry the jNNN_ prefix)
  st.className = 'stage';
  const bodies = S.bodies || [], ft = S.frames_table || [];
  st.innerHTML = `${fitBanner(S)}<div class="mp-hero">
      <div class="panel"><div class="mp-bar"><button type="button" id="mpplay" class="mv-play" title="play the motion">▶</button>
          <input type="range" id="mpf" min="0" max="${Math.max((S.frames || 1) - 1, 0)}" value="0" aria-label="frame">
          <span class="mp-fr" id="mpfl">frame 1 of ${S.frames || '–'}</span>${controls('mp')}
          <span class="l">Model</span>${seg('mps', STYLES)}<span class="l">Colour</span>${seg('mpc', COLOURS)}</div>
        <div class="mp-view" id="mphost"><p class="muted">loading the model and the frames…</p></div></div>
      <aside class="mp-side" aria-label="what moved">
        <div class="panel"><h3>What moved <span class="muted">${esc(S.compared || '')}</span></h3>
          <div class="mp-ramp" title="residue displacement from frame 1"></div><div class="mp-rl"><span>0 Å</span><span>moved</span><span id="mpdmax">${f2(S.max_displacement_a)} Å</span></div>
          <p class="mp-note">Largest move ${f2(S.max_displacement_a)} Å, ${f2(S.rms_displacement_a)} Å rms over ${(S.residues || 0).toLocaleString()} residues. ${bodies.length > 1 ? `${bodies.length} rigid bodies (${esc(S.domain_source || '')}):` : 'The model moves as one body.'}</p>
          ${bodies.length > 1 ? `<div class="mp-tw"><table class="mp-t"><thead><tr><th>body</th><th>residues</th><th title="relative to the largest body">turn</th><th title="shift along the screw axis">shift</th><th>ranges</th></tr></thead><tbody>
            ${bodies.map(b => `<tr><td>${b.domain}</td><td>${b.residues}</td><td>${b.domain === 1 ? 'reference' : `${f2(b.angle_deg)}°`}</td><td>${b.domain === 1 ? '' : `${f2(b.translation_a)} Å`}</td><td style="text-align:left">${esc((b.ranges || []).slice(0, 4).join(', '))}${(b.ranges || []).length > 4 ? ' …' : ''}</td></tr>`).join('')}</tbody></table></div>` : ''}
          ${(S.hinges || []).length ? `<p class="mp-note"><b>Hinges</b> (where the chain passes between bodies and its neighbourhood bends): ${esc(S.hinges.slice(0, 12).join(', '))}</p>` : ''}
          ${(S.flexible || []).length ? `<p class="mp-note" title="strained residues away from a change of body: local flexibility, or the fit's own noise at this resolution">Bent elsewhere: ${esc(S.flexible.slice(0, 8).join(', '))}${S.flexible.length > 8 ? ` … (${S.flexible.length} stretches)` : ''}</p>` : ''}
          ${(S.chains || []).length > 1 ? `<p class="mp-note">Chains relative to chain ${esc((S.chains[0] || {}).chain)}: ${S.chains.slice(1, 13).map(c => `${esc(c.chain)} ${f2(c.angle_deg)}°`).join(', ')}${S.chains.length > 13 ? ` … (${S.chains.length} chains: morph.json lists them all)` : ''}</p>` : ''}
          ${(S.warnings || []).map(w => `<p class="mp-warn">⚠ ${esc(w)}</p>`).join('')}</div>
        <div class="panel"><h3>Fit per frame <span class="muted">${S.frames_res_a || S.resolution_a ? `at ${f2(S.frames_res_a || S.resolution_a)} Å` : ''}</span></h3>
          ${placementNote(S)}
          ${S.frames_res_source ? `<p class="mp-note">Fitted at ${f2(S.frames_res_a)} Å: ${esc(S.frames_res_source)}.</p>` : ''}
          <p class="mp-note">CC_mask ${f3(S.cc_mask_min)} – ${f3(S.cc_mask_median)} (lowest – median), Q ${f3(S.q_mean_median)} (median). The fit started in frame ${S.anchor_frame || 1} (nearest the mean) and went on to its neighbours; elastic network weight ${esc(S.elastic_weight)} to the ${esc(S.elastic_to)} model, map weight ${esc(S.map_weight)}.</p></div>
        <div class="panel"><h3>Files</h3><div class="mp-dl">
          ${[['morph.cxc', 'ChimeraX script (plays the morph with the maps)'], ['morph.cif', 'Models (mmCIF, one model per frame)'], ['morph.pdb', 'Models (PDB)'], ['displacement.csv', 'Per-residue displacement'], [`contacts_f01_f${String(S.frames || 0).padStart(2, '0')}.csv`, 'Hydrogen bonds, salt bridges and contacts gained / lost, frame 1 → the last']].map(([n, t]) => has(n) ? `<a class="btn quiet" href="${o.file(has(n).path)}" download title="${esc(t)}">${n}</a>` : '').join('')}</div>
          <p class="mp-note">Open ${has('morph.cxc') ? esc(has('morph.cxc').path.split('/').slice(-2).join('/')) : 'morph.cxc'} (in the job's folder) in ChimeraX where it lies: it opens the models and frame maps beside it (a downloaded copy alone does not find them), coloured by how far each residue moved. B-factors of each model = the residue's displacement from frame 1.</p></div>
      </aside></div>
    <div class="panel mp-ch" id="mpch" data-below-ok></div>
    <div class="mp-below">
      ${has('states_landscape.json') ? `<div class="panel" id="mpland"><h3>The states on the landscape <span class="muted">${esc(S.frames_job || '')} · the frames in the route's order</span></h3><div id="mplandfig" class="mp-land"><p class="muted">loading…</p></div>${S.route_note ? `<p class="mp-note">${esc(S.route_note)}.</p>` : ''}</div>` : ''}
      <div class="panel"><h3>Frames</h3><div class="mp-tw"><table class="mp-t" id="mpft"><thead><tr><th>frame</th><th>from</th><th title="rms displacement from frame 1">moved</th><th title="rms displacement from the previous frame">step</th><th>CC_mask</th><th>Q</th><th title="residues with CC under 0.5">CC &lt; 0.5</th><th>bonds</th><th title="MolProbity's all-atom clashscore of the frame's model (hydrogens placed); in grey: the restraints' own contact count with riding hydrogens, not a clashscore (a job without the frames' validation, or made before the clashscore was computed per frame)">clashscore</th></tr></thead><tbody>
        ${ft.map((r, f) => `<tr data-f="${f}"><td>${r.frame}${r.label ? ` <span class="muted">${esc(r.label)}</span>` : ''}</td><td>${r.started_from ? r.started_from : 'model'}</td><td>${f2(r.rms_from_first_a)} Å</td><td>${f2(r.rms_from_previous_a)} Å</td><td>${f3(r.cc_mask)}</td><td>${f3(r.q_mean)}</td><td>${r.residues_cc_below_0_5 ?? '–'}</td><td>${f3(r.bond_rmsd)}</td><td>${r.clash_kind === 'all-atom' && typeof r.clash_score === 'number' ? r.clash_score.toFixed(1) : typeof (r.clash_score_riding ?? r.clash_score) === 'number' ? `<span class="muted" title="contacts, riding hydrogens (restraints): not a clashscore">${(r.clash_score_riding ?? r.clash_score).toFixed(1)}</span>` : '–'}</td></tr>`).join('')}</tbody></table></div></div>
      <div class="panel"><h3>The motion <span class="muted">displacement per residue and frame, the bodies' turn, the fit</span></h3><div id="mpfig"></div></div>
    </div>`;
  if (fig && o.drawFigure) o.drawFigure(st.querySelector('#mpfig'), fig, j);
  const ctx = {sc: null, trace: null, go: null};              // the "What changes" card's view, once it is there
  if (o.api) changesCard(st.querySelector('#mpch'), o, j, S, ctx); else st.querySelector('#mpch').remove();
  const tr = has('model_trace.json');
  if (!tr) { st.querySelector('#mphost').innerHTML = '<p class="muted">no model trace in this job</p>'; return; }
  let trace;
  try { trace = await (await fetch(o.file(tr.path))).json(); } catch (e) { st.querySelector('#mphost').innerHTML = `<p class="muted">${esc(e.message)}</p>`; return; }
  if (trace.backbone_only) {
    const n = document.createElement('p'); n.className = 'mp-note';
    n.textContent = `A large model (${(S.residues || 0).toLocaleString()} residues): the view shows its backbone ribbon; morph.cif, morph.pdb and frames/ hold every atom.`;
    st.querySelector('#mphost').before(n);
  }
  const fr = st.querySelector('#mpf'), lab = st.querySelector('#mpfl'), rows = [...st.querySelectorAll('#mpft tr[data-f]')];
  // the label and the table follow the nearest frame (the slider is the player's: it moves between frames)
  let landMark = () => {};
  const mark = f => { lab.textContent = `frame ${f + 1} of ${trace.frames}${(trace.labels || [])[f] ? ` · ${trace.labels[f]}` : ''}`; rows.forEach(r => r.classList.toggle('on', +r.dataset.f === f)); landMark(f); };
  const lj = has('states_landscape.json');
  if (lj) fetch(o.file(lj.path)).then(r => r.json()).then(L => { landMark = landscape(st.querySelector('#mplandfig'), L, S, f => ctx.go && ctx.go(f)); })
    .catch(e => { const b = st.querySelector('#mplandfig'); if (b) b.innerHTML = `<p class="muted">${esc(e.message)}</p>`; });
  ctx.trace = trace;
  const sc = await scene(o, st.querySelector('#mphost'), j, trace, mark);
  if (!sc) return;
  st._morph = sc;
  ctx.sc = sc;
  const colourBtns = [...st.querySelectorAll('[data-mpc]')];
  const colour = c => { sc.set(c); colourBtns.forEach(b => { b.classList.toggle('on', b.dataset.mpc === c); b.setAttribute('aria-checked', b.dataset.mpc === c); }); };
  colourBtns.forEach(b => b.onclick = () => colour(b.dataset.mpc));
  colour('moved'); mark(0);
  const styleBtns = [...st.querySelectorAll('[data-mps]')];
  const look = v => {
    sc.style(v); KEEP('look', sc.look);
    styleBtns.forEach(b => { b.classList.toggle('on', b.dataset.mps === sc.look); b.setAttribute('aria-checked', b.dataset.mps === sc.look); });
  };
  styleBtns.forEach(b => {
    if (b.dataset.mps === 'sides' && trace.backbone_only) { b.disabled = true; b.title = 'this large model\'s page trace holds its backbone only: morph.cif / frames/ have the side chains'; }
    b.onclick = () => look(b.dataset.mps);
  });
  look(STYLES.some(x => x[0] === PREF('look', 'cartoon')) ? PREF('look', 'cartoon') : 'cartoon');
  const pl = player(sc, {button: st.querySelector('#mpplay'), slider: fr, speed: st.querySelector('#mpsp'), mode: st.querySelector('#mpmd'), root: st});
  ctx.go = pl.go;
  rows.forEach(r => r.onclick = () => pl.go(+r.dataset.f));
}

window.CelerisMorph = {mount, scene, nearest, player, controls};
})();
