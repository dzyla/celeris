// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The FilamentPick job's page (filamentpick.py, filamentpick_api.py): pick filaments by hand - click a filament's start
// and end (Shift-click adds bend points between them) - and keep, delete or redraw traced filaments from another job.
//   CelerisFilaments.mount(el, {job, api, file, css, reload})   job: /api/project/job?job=NAME; api(url, body?) -> JSON
// Edits are saved as you go; Finish writes the job's picks (Extract reads them as a Pick job's filament segments).
(function () {
'use strict';
const STYLE = `
.fp-stage { background: #000; padding: 8px 10px 10px; border-radius: var(--r-hero); }
.fp-top { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 6px; }
.fp-next { flex: 1 1 320px; color: var(--ink); font-size: 13px; line-height: 1.35; min-width: 0; display: flex; align-items: center; }
.fp-next b { color: var(--you); font-weight: 600; }
/* the micrograph sized to the height left under its tool bar (fit: the bar and the whole micrograph in the window),
   the side gets the rest: one compact column, or two (the list on its own) when it is wide; everything stacked when the
   page is narrow (< 760 px) */
.fp-main { display: grid; grid-template-columns: minmax(0, auto) minmax(320px, 1fr); gap: 10px; align-items: start; }
.fp-main.narrow { grid-template-columns: 1fr; }
.fp-view { position: sticky; top: 4px; min-width: 0; }
.fp-tools { display: flex; align-items: center; gap: 6px 10px; flex-wrap: wrap; margin-bottom: 4px; }
.fp-tools .nav { display: flex; align-items: center; gap: 6px; flex: 1 1 340px; min-width: 0; }
.fp-tools .nav input[type=range] { flex: 1 1 80px; min-width: 60px; }
.fp-tools button { padding: 3px 9px; font-size: 12.5px; white-space: nowrap; }
.fp-tools .tg { display: flex; align-items: center; gap: 4px 10px; flex-wrap: wrap; font-size: 12px; color: var(--ink2); }
.fp-tools .tg label { margin: 0; white-space: nowrap; display: flex; align-items: center; gap: 4px; }
.fp-side { position: sticky; top: 4px; overflow-y: auto; max-height: max(360px, calc(var(--hero-h, 80vh) - 60px)); /* fit() sets it from the micrograph; this without one */ overscroll-behavior: contain; padding-right: 2px; min-width: 0;
  display: flex; flex-direction: column; gap: 8px; }
.fp-side > :empty { display: none; }
.fp-side .fp-mics { display: flex; flex-direction: column; min-height: 180px; flex: 1 1 auto; }
.fp-side .fp-mics .fp-list { flex: 1 1 auto; max-height: none; min-height: 100px; }
.fp-side.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); grid-auto-rows: min-content; align-items: start; }
.fp-side.two > * { grid-column: 1; }
.fp-side.two .fp-mics { grid-column: 2; grid-row: 1 / span 8; height: 100%; max-height: inherit; }
.fp-main.narrow .fp-view, .fp-main.narrow .fp-side { position: static; max-height: none !important; overflow: visible; }
.fp-main.narrow .fp-side .fp-list { max-height: 300px; }
.fp-wrap { position: relative; }
.fp-wrap .fp-sel { position: absolute; left: 8px; bottom: 8px; right: 8px; margin: 0; padding: 5px 8px; background: rgba(0,0,0,.78); border-radius: 6px; width: fit-content; max-width: calc(100% - 16px); }
.fp-wrap .fp-sel:empty { display: none; }
.fp-canvas { display: block; width: 100%; background: #111; border-radius: 6px; cursor: crosshair; touch-action: none; }
.fp-canvas:focus, .fp-canvas:focus-visible { outline: none; }
.fp-canvas.hit { cursor: pointer; } .fp-canvas.drag { cursor: grabbing; } .fp-canvas.vtx { cursor: move; }
.fp-rej { position: absolute; top: 10px; left: 10px; background: rgba(229,72,77,.9); color: #fff; font-weight: 700; font-size: 13px; padding: 4px 10px; border-radius: 6px; display: none; pointer-events: none; }
.fp-rej.on { display: block; }
.fp-draw { position: absolute; top: 10px; right: 10px; background: rgba(0,0,0,.72); color: #fff; font-size: 12.5px; padding: 4px 10px; border-radius: 6px; display: none; pointer-events: none; }
.fp-draw.on { display: block; }
.fp-bar { display: flex; align-items: center; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
.fp-bar input[type=range] { flex: 1 1 160px; }
.fp-cap { color: var(--ink2); font-size: 12px; margin-bottom: 4px; display: flex; gap: 10px; align-items: baseline; min-width: 0; white-space: nowrap; overflow: hidden; }
.fp-cap .s { color: var(--ink); font-weight: 600; overflow: hidden; text-overflow: ellipsis; min-width: 6em; flex: 0 1 auto; }
.fp-cap #fp-info { overflow: hidden; text-overflow: ellipsis; flex: 0 1 auto; min-width: 0; }
.fp-legend { display: flex; gap: 12px; color: var(--ink3); font-size: 12px; flex-wrap: wrap; }
.fp-legend i { display: inline-block; width: 16px; height: 0; border-top: 3px solid; vertical-align: 3px; margin-right: 4px; box-shadow: 0 0 0 1px #000; }
.fp-tools .psm summary { padding: 3px 9px; font-size: 12.5px; }
.fp-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }
.fp-card h4 { margin: 0 0 6px; font-size: 13px; color: var(--ink); font-weight: 600; display: flex; justify-content: space-between; gap: 8px; }
.fp-card summary { cursor: pointer; font-size: 13px; color: var(--ink); font-weight: 600; }
.fp-card[open] summary { margin-bottom: 6px; }
.fp-kpi { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.fp-kpi div { background: var(--well); border-radius: 6px; padding: 4px 8px; }
.fp-kpi .v { font-size: 16px; font-weight: 600; color: var(--ink); } .fp-kpi .c { font-size: 11px; color: var(--ink3); }
.fp-card .fp-legend { margin-top: 6px; }
.fp-run { background: var(--good) !important; border-color: var(--good) !important; color: #06150E !important; font-weight: 700;
  font-size: 13.5px; padding: 7px 12px !important; width: 100%; }
.fp-run:disabled { background: var(--well) !important; border-color: var(--line) !important; color: var(--ink3) !important; }
.fp-sec { background: transparent !important; border-color: var(--line) !important; color: var(--ink2) !important; }
.fp-sec:hover { border-color: var(--data) !important; color: var(--ink) !important; }
.fp-on { border-color: var(--bad) !important; color: var(--bad) !important; }
.fp-note { color: var(--ink2); font-size: 12px; margin-top: 6px; line-height: 1.4; }
.fp-err { color: var(--bad); font-size: 12px; margin-top: 6px; }
.fp-link { background: none; border: 0; padding: 0 2px; color: var(--data); font: inherit; font-size: 12px; cursor: pointer; text-decoration: underline; }
.fp-th { display: flex; align-items: center; gap: 8px; margin-top: 4px; } .fp-th input[type=range] { flex: 1 1 auto; width: 0; min-width: 0; }
.fp-th span { flex: 0 0 46px; text-align: right; color: var(--ink); font-weight: 600; font-size: 12.5px; }
.fp-th label { flex: 0 0 92px; font-size: 12px; color: var(--ink2); }
.fp-list { max-height: 300px; overflow-y: auto; margin: 0 -4px; position: relative; }
.fp-row { display: grid; grid-template-columns: 32px minmax(0, 1fr) 36px 46px 44px; gap: 6px; padding: 3px 4px; border-radius: 4px; cursor: pointer; font-size: 12px; color: var(--ink2); align-items: center; }
.fp-row:hover { background: var(--well); } .fp-row.on { background: var(--raise); color: var(--ink); }
.fp-row .n { color: var(--ink3); text-align: right; font-variant-numeric: tabular-nums; } .fp-row .st { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fp-row .k { text-align: right; color: var(--ink); font-variant-numeric: tabular-nums; }
.fp-row.hd { cursor: default; color: var(--ink3); font-size: 11px; } .fp-row.hd:hover { background: none; }
.fp-chip { font-size: 10.5px; padding: 1px 5px; border-radius: 999px; text-align: center; background: var(--well); color: var(--ink3); }
.fp-chip.seen { background: rgba(12,163,12,.18); color: var(--good); } .fp-chip.rej { background: rgba(229,72,77,.18); color: var(--bad); }
.fp-chip.ed { background: var(--you-dim); color: var(--you); }
.fp-filt { display: flex; gap: 4px; margin-bottom: 6px; flex-wrap: wrap; } .fp-filt button { padding: 2px 8px; font-size: 11.5px; }
.fp-filt button.on { border-color: var(--data); color: var(--ink); }
.fp-keys { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; font-size: 11.5px; color: var(--ink2); }
.fp-keys kbd { font: 11px/1.5 var(--font); background: var(--well); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px; padding: 0 5px; color: var(--ink); white-space: nowrap; }
.fp-saved { color: var(--ink3); font-size: 11.5px; margin-left: auto; }
.fp-sel { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-top: 8px; font-size: 12px; color: var(--ink2); }
`;

// ------------------------------------------------------------------ geometry shared with filament.py (curve, place_segments)
function curve(pts, spacing) {                    // filament.curve: a line for two points, centripetal Catmull-Rom for more
  const p = pts.filter((q, i) => i === 0 || Math.hypot(q[0] - pts[i - 1][0], q[1] - pts[i - 1][1]) > 1e-6);
  if (p.length < 2) return p.map(q => [q[0], q[1]]);
  if (p.length === 2) {
    const L = Math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]), n = Math.max(2, Math.ceil(L / spacing) + 1), out = [];
    for (let i = 0; i < n; i++) { const t = i / (n - 1); out.push([p[0][0] + t * (p[1][0] - p[0][0]), p[0][1] + t * (p[1][1] - p[0][1])]); }
    return out;
  }
  const q = [[2 * p[0][0] - p[1][0], 2 * p[0][1] - p[1][1]], ...p, [2 * p[p.length - 1][0] - p[p.length - 2][0], 2 * p[p.length - 1][1] - p[p.length - 2][1]]];
  const out = [];
  const d = (a, b) => Math.max(Math.hypot(b[0] - a[0], b[1] - a[1]), 1e-6) ** 0.5;
  for (let i = 1; i < q.length - 2; i++) {
    const [p0, p1, p2, p3] = [q[i - 1], q[i], q[i + 1], q[i + 2]];
    const t0 = 0, t1 = t0 + d(p0, p1), t2 = t1 + d(p1, p2), t3 = t2 + d(p2, p3);
    const n = Math.max(2, Math.ceil(Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / spacing) + 1);
    for (let k = i === 1 ? 0 : 1; k < n; k++) {
      const t = t1 + (t2 - t1) * k / (n - 1), mix = (a, b, ta, tb) => [0, 1].map(j => ((tb - t) * a[j] + (t - ta) * b[j]) / (tb - ta));
      const a1 = mix(p0, p1, t0, t1), a2 = mix(p1, p2, t1, t2), a3 = mix(p2, p3, t2, t3);
      const b1 = mix(a1, a2, t0, t2), b2 = mix(a2, a3, t1, t3);
      out.push(mix(b1, b2, t1, t2));
    }
  }
  return out;
}
function segments(pts, step) {                   // filament.segments_along: centres every step along the curve, centred
  const c = curve(pts, Math.max(0.5, step / 8));
  if (c.length < 2) return [];
  const s = [0]; for (let i = 1; i < c.length; i++) s.push(s[i - 1] + Math.hypot(c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1]));
  const L = s[s.length - 1], n = Math.floor(L / step) + 1, s0 = 0.5 * (L - (n - 1) * step), out = [];
  let j = 0;
  for (let k = 0; k < n; k++) {
    const t = s0 + k * step;
    while (j < c.length - 2 && s[j + 1] < t) j++;
    const f = (t - s[j]) / Math.max(s[j + 1] - s[j], 1e-9);
    out.push([c[j][0] + f * (c[j + 1][0] - c[j][0]), c[j][1] + f * (c[j + 1][1] - c[j][1])]);
  }
  return out;
}
function distToPolyline(u, v, pts) {             // shortest distance from (u, v) to a polyline
  let best = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[Math.min(i + 1, pts.length - 1)];
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((u - a[0]) * dx + (v - a[1]) * dy) / l2)) : 0;
    best = Math.min(best, Math.hypot(u - a[0] - t * dx, v - a[1] - t * dy));
  }
  return best;
}

function mount(el, ctx) {
  const {api, css} = ctx;
  const job = ctx.job.name;
  const Q = s => el.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const enc = encodeURIComponent;
  const wp = u => (typeof withProject === 'function' ? withProject(u) : u);      // eslint-disable-line no-undef
  const BASE = '/api/project/filamentpick';
  if (!document.getElementById('fp-style')) {
    const s = document.createElement('style'); s.id = 'fp-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  el.className = 'stage fp-stage';
  el.innerHTML = `
    <div class="fp-top"><div class="fp-next" id="fp-next">Loading…</div></div>
    <div class="fp-main">
      <div class="fp-view">
        <div class="fp-tools" role="toolbar" aria-label="micrograph">
          <div class="nav">
            <button id="fp-prev" title="previous micrograph (←)">‹ Prev</button>
            <input type="range" id="fp-nav" min="1" max="1" value="1" aria-label="micrograph">
            <button id="fp-nextm" title="next micrograph (→)">Next ›</button>
            <button id="fp-unseen" class="go" title="the next micrograph you have not looked at yet (Enter)">Next not seen ⏎</button>
            <button id="fp-reject" title="reject this whole micrograph: none of its filaments are kept (X)">Reject (X)</button>
          </div>
          <div class="tg">
            <span id="fp-mdc" class="mdcrow"></span>
            <label title="a box per segment (B)"><input type="checkbox" id="fp-boxes"> Boxes</label>
            <label title="show / hide the filaments (H)"><input type="checkbox" id="fp-show" checked> Filaments</label>
            ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('fp-ps', {label: 'Colour', title: 'colour, width and outline of the filaments (every page that draws picks)'}) : ''}
            <label title="Gaussian low-pass of the displayed micrograph">Low-pass <input type="range" id="fp-lp" min="0" max="60" step="1" style="width:80px"> <span id="fp-lpv"></span></label>
          </div>
        </div>
        <div class="fp-cap"><span class="s" id="fp-stem"></span><span id="fp-info"></span><span class="fp-saved" id="fp-saved"></span></div>
        <div class="fp-wrap"><canvas class="fp-canvas" id="fp-c" tabindex="0" aria-label="micrograph: click a filament's start and end to draw it"></canvas>
          <div class="fp-rej" id="fp-rej">Micrograph rejected: none of its filaments are kept (X to take it back)</div>
          <div class="fp-draw" id="fp-draw"></div>
          <div class="fp-sel" id="fp-sel"></div></div>
      </div>
      <div class="fp-side">
        <div class="fp-card"><h4>Finish</h4><div id="fp-fin"></div></div>
        <div class="fp-card"><h4>Filaments <span id="fp-dim" class="muted" style="font-weight:400"></span></h4><div class="fp-kpi" id="fp-kpi"></div>
          <div class="fp-legend"><span><i style="border-color:var(--pick2, #22E8FF)"></i>traced, kept</span><span><i style="border-color:var(--pick, #FFE600)"></i>drawn by you</span>
            <span><i style="border-color:var(--bad);border-top-style:dashed"></i>deleted</span><span><i style="border-color:#DCDCDC;border-top-style:dashed"></i>below the threshold (C)</span></div></div>
        <div class="fp-card" id="fp-thc" hidden><h4>Traced filaments: score threshold</h4>
          <div class="fp-th"><label for="fp-tm">This micrograph</label><input type="range" id="fp-tm"><span id="fp-tmv"></span></div>
          <div class="fp-note" id="fp-tmn"></div>
          <div class="fp-th" style="margin-top:10px"><label for="fp-tg">All micrographs</label><input type="range" id="fp-tg"><span id="fp-tgv"></span></div>
          <div class="fp-note" id="fp-tgn"></div>
        </div>
        <div class="fp-err" id="fp-err"></div>
        <div class="fp-card fp-mics"><h4>Micrographs <span id="fp-lcount" class="muted" style="font-weight:400"></span></h4>
          <div class="fp-filt" id="fp-filt">${[['all', 'All'], ['new', 'Not seen'], ['edited', 'Edited'], ['rej', 'Rejected'], ['few', 'Fewest filaments']].map(([k, t]) => `<button data-f="${k}">${t}</button>`).join('')}</div>
          <div class="fp-row hd"><span class="n">#</span><span>micrograph</span><span class="n">fil.</span><span class="n">µm</span><span class="n">CTF Å</span></div>
          <div class="fp-list" id="fp-list"></div></div>
        <details class="fp-card" id="fp-keyc"><summary>Keys</summary><div class="fp-keys">
          <span><kbd>click</kbd> <kbd>click</kbd></span><span>a filament's start, then its end: drawn, boxes placed along it</span>
          <span><kbd>Shift</kbd>-click</span><span>while drawing: a bend point (then click the end)</span>
          <span><kbd>Esc</kbd></span><span>stop drawing (or deselect)</span>
          <span><kbd>click</kbd> a filament</span><span>select it · drag a drawn one's point to move it</span>
          <span><kbd>Del</kbd> <kbd>D</kbd></span><span>delete the selected filament (a grey one: <kbd>R</kbd> keeps it)</span>
          <span><kbd>E</kbd></span><span>redraw the selected traced filament by hand (its points become yours)</span>
          <span><kbd>drag</kbd> <kbd>wheel</kbd></span><span>pan · zoom (<kbd>0</kbd> whole micrograph)</span>
          <span><kbd>←</kbd> <kbd>→</kbd></span><span>previous / next micrograph</span>
          <span><kbd>Enter</kbd></span><span>next micrograph not seen yet</span>
          <span><kbd>X</kbd></span><span>reject / take back this micrograph</span>
          <span><kbd>[</kbd> <kbd>]</kbd></span><span>this micrograph's threshold down / up</span>
          <span><kbd>C</kbd></span><span>show / hide traced filaments below the threshold</span>
          <span><kbd>U</kbd> <kbd>Ctrl Z</kbd></span><span>undo on this micrograph</span>
          <span><kbd>H</kbd> <kbd>B</kbd></span><span>hide / show filaments · boxes</span></div></details>
      </div>
    </div>`;

  // ------------------------------------------------------------------ state
  let S = null, M = null, E = null;   // /state; /mic of the shown micrograph; its edits {fil, off: Set, on: Set, th, reject, seen}
  let idx = 0, filter = 'all', show = true, showBelow = false, boxes = false, dirty = false, saveTimer = null, alive = true, undo = [];
  let cur = null, curEnd = null, sel = null;     // the filament being drawn (points, A) and the pointer; the selection ['hand'|'trace', i]
  const key = `celeris-fp-${job}`;
  const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } };
  let lp = +(ls('celeris-lowpass') ?? 20); if (!(lp >= 0)) lp = 20;
  let mdc = null;                                          // the grey-level controls (web/micdisplay.js)
  showBelow = ls('celeris-fp-below') === '1';
  boxes = ls('celeris-fp-boxes') === '1';
  const editable = () => S && S.status === 'waiting';

  // ------------------------------------------------------------------ geometry: A <-> binned image pixels (as review.js)
  const toImg = xa => (xa / M.apix + 0.5) / M.bin;
  const toA = u => Math.round((u * M.bin - 0.5) * M.apix * 10) / 10;
  const wImg = () => S.width_a / (M.apix * M.bin);

  // ------------------------------------------------------------------ what is kept (filamentpick._Traces.kept_rows)
  const thOf = () => (E && E.th != null ? E.th : S.threshold);
  const traceKept = t => {
    if (E.reject || E.off.has(t.id)) return false;
    if (E.on.has(t.id)) return true;
    const th = thOf();
    return th == null ? !!t.keep0 : (t.score != null && t.score >= th && t.ok);
  };
  const handSegs = () => E.fil.map(f => segments(f, S.step_a));
  const counts = () => {
    let segs = 0, fils = 0, del = 0;
    if (!E.reject) {
      M.traces.forEach(t => { if (traceKept(t)) { segs += t.xy.length; fils++; } else if (E.off.has(t.id)) del++; });
      handSegs().forEach(s => { segs += s.length; fils++; });
    }
    return {segs, fils, drawn: E.reject ? 0 : E.fil.length, del};
  };

  // ------------------------------------------------------------------ drawing
  const cv = Q('#fp-c'), g = cv.getContext('2d');
  const baseC = document.createElement('canvas');
  let img = null, view = null, hover = null, hoverV = null;
  const process = () => {                                   // the filtered, stretched micrograph (as review.js)
    if (!img || !M) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const px = M.apix * M.bin, sigma = lp ? 0.1874 * lp / px : 0;           // Gaussian: half amplitude at lp
    // grey levels, flattening, invert: the shared display (web/micdisplay.js; the Levels / Flatten / Invert row)
    const r = CelerisMicDisplay.draw(baseC, img, {width: W, height: H, sigma, flatPx: CelerisMicDisplay.flatSigma(px, (S && S.width_a) || 0)});
    if (mdc) mdc.update(r);
  };
  const scroller = () => {                                  // the element the page scrolls in (#main, or the document)
    for (let p = el.parentElement; p; p = p.parentElement) {
      const o = getComputedStyle(p).overflowY;
      if ((o === 'auto' || o === 'scroll') && p.clientHeight) return p;
    }
    return document.scrollingElement || document.documentElement;
  };
  const fit = () => {
    if (!img) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const main = Q('.fp-main');
    const wide = !!main && main.clientWidth >= 760;                      // the page's width, not the window's (the rail)
    if (main) main.classList.toggle('narrow', !wide);
    // height: what is left under the tool bar with the page scrolled to the top, so the bar and the whole micrograph
    // are in view as the page opens (at least 300 px: on a very small window the page scrolls, the view is sticky)
    const sc = scroller(), vh = sc === document.scrollingElement || sc === document.documentElement ? window.innerHeight : sc.clientHeight;
    const scTop = sc === document.scrollingElement || sc === document.documentElement ? 0 : sc.getBoundingClientRect().top;
    const wrapTop = Q('.fp-wrap').getBoundingClientRect().top - scTop + sc.scrollTop;
    const above = Q('.fp-wrap').getBoundingClientRect().top - Q('.fp-view').getBoundingClientRect().top;   // bar + caption
    const ch = Math.max(300, vh - wrapTop - 14);
    const cw = wide ? main.clientWidth - 330 : (Q('.fp-view').clientWidth || 800);
    const s = Math.min(cw / W, ch / H), dpr = window.devicePixelRatio || 1;
    cv.style.width = `${Math.round(W * s)}px`; cv.style.height = `${Math.round(H * s)}px`;
    if (main) main.style.gridTemplateColumns = wide ? `${Math.max(Math.round(W * s), 420)}px minmax(320px, 1fr)` : '';
    const side = Q('.fp-side');
    if (side) {                                              // as tall as the view; two columns when it is wide
      side.style.maxHeight = wide ? `${Math.round(above + H * s)}px` : '';
      side.classList.toggle('two', wide && main.clientWidth - Math.round(W * s) - 10 >= 720);
    }
    cv.width = Math.round(W * s * dpr); cv.height = Math.round(H * s * dpr);
    if (!view || view.W !== W || view.H !== H) view = {W, H, z: 1, ox: 0, oy: 0};
    view.k = cv.width / W;
  };
  const scale = () => view.k * view.z;
  const clampView = () => {
    const vw = view.W / view.z, vh = view.H / view.z;
    view.ox = Math.min(Math.max(view.ox, 0), view.W - vw); view.oy = Math.min(Math.max(view.oy, 0), view.H - vh);
  };
  // the micrograph tools (web/mictools.js): measure, scale bar, save image; this page's own zoom (wheel, drag, + − 0)
  const MT = window.CelerisMicTools ? CelerisMicTools.attach({el: cv, key: () => (M ? job + ':' + M.stem : ''), name: () => [job, M ? M.stem : ''],
    map: () => (M && view && img ? CelerisMicTools.viewMap(view, M.apix, M.bin) : null),
    zoom: CelerisMicTools.viewZoom(cv, () => view, () => clampView(), () => draw()),
    full: () => (M ? {job, stem: M.stem, lowpass: lp} : null)}) : null;
  const path = (pts, col, w, dash = null, alpha = 1) => {
    if (pts.length < 2) return;
    const s = scale();
    g.globalAlpha = alpha; g.strokeStyle = col; g.lineWidth = w; g.setLineDash(dash ? dash.map(x => x / s) : []);
    g.lineCap = 'round'; g.lineJoin = 'round'; g.beginPath();
    pts.forEach((q, i) => { const x = toImg(q[0]), y = toImg(q[1]); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
    g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
  };
  // the shared pick look (pickstyle.js): a filament's line in the chosen colour over a dark outline (u: image px per CSS px)
  const PS = window.CelerisPickStyle.picks, U = () => (window.devicePixelRatio || 1) / scale();
  const line = (pts, col, mult = 1, dash = null) => {
    if (pts.length < 2) return;
    g.lineCap = 'round'; g.lineJoin = 'round'; g.beginPath();
    pts.forEach((q, i) => { const x = toImg(q[0]), y = toImg(q[1]); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
    if (col === 'dim') PS.dim(g, U(), {mult: mult * 4 / 3, dash}); else PS.stroke(g, U(), {color: col, mult, dash});
  };
  const dots = (pts, col, r) => {
    g.beginPath();
    pts.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); g.moveTo(x + r, y); g.arc(x, y, r, 0, 2 * Math.PI); });
    PS.fill(g, U(), {color: col});
  };
  const boxesAt = (pts, col) => {                          // one box per segment, along the filament (a box = the width)
    if (pts.length < 1) return;
    const h = 0.5 * wImg() * 1.4;
    g.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
      let dx = b[0] - a[0], dy = b[1] - a[1]; const n = Math.hypot(dx, dy) || 1; dx /= n; dy /= n;
      const x = toImg(pts[i][0]), y = toImg(pts[i][1]);
      const c = [[-h, -h], [h, -h], [h, h], [-h, h]].map(([u, v]) => [x + u * dx - v * dy, y + u * dy + v * dx]);
      g.moveTo(...c[0]); c.slice(1).forEach(p => g.lineTo(...p)); g.closePath();
    }
    PS.stroke(g, U(), {color: col, mult: 0.6, alpha: 0.7});
  };
  const draw = () => {
    if (!img || !M || !view) return;
    const s = scale(), dpr = window.devicePixelRatio || 1;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = '#111'; g.fillRect(0, 0, cv.width, cv.height);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.setTransform(s, 0, 0, s, -view.ox * s, -view.oy * s);
    g.drawImage(baseC, 0, 0);
    Q('#fp-rej').classList.toggle('on', !!E.reject);
    if (E.reject) { g.fillStyle = 'rgba(229,72,77,.16)'; g.fillRect(0, 0, view.W, view.H); }
    const lw = Math.max(1.2, 1.6 * dpr) / s, band = wImg(), dr = Math.max(1.6 * dpr, PS.get().width * dpr) / s;
    const pc2 = PS.get().color, pc = PS.alt();             // drawn by you: the pick colour; traced: the second colour
    if (show) {
      M.traces.forEach((t, i) => {
        const k = traceKept(t), selected = sel && sel[0] === 'trace' && sel[1] === i;
        t.parts.forEach(xy => {
          if (k) {
            path(xy, pc, band, null, 0.12);
            line(xy, pc, 1.1);
            if (boxes) boxesAt(xy, pc); else dots(xy, pc, dr);
          } else if (E.off.has(t.id)) line(xy, css('--bad'), 1, [6, 4]);
          else if (showBelow || selected) line(xy, 'dim', 1, [4, 4]);
          if (selected) path(xy, '#fff', lw * 2.6, null, 0.55);
        });
      });
      const hs = handSegs();
      E.fil.forEach((f, i) => {
        const c = curve(f, 0.5 * band), selected = sel && sel[0] === 'hand' && sel[1] === i;
        if (!E.reject) path(c, pc2, band, null, 0.12);
        if (E.reject) line(c, 'dim', 1, [4, 4]); else line(c, pc2, 1.3);
        if (!E.reject) { if (boxes) boxesAt(hs[i], pc2); else dots(hs[i], pc2, dr); }
        if (selected) {
          path(c, '#fff', lw * 2.6, null, 0.55);
          g.fillStyle = '#fff'; g.strokeStyle = pc2; g.lineWidth = lw;
          f.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]), r = 4 * dpr / s; g.fillRect(x - r, y - r, 2 * r, 2 * r); g.strokeRect(x - r, y - r, 2 * r, 2 * r); });
        }
      });
    }
    if (cur) {                                             // the filament being drawn, to the pointer
      const pts = curEnd ? [...cur, curEnd] : cur;
      const c = curve(pts, 0.5 * band);
      path(c, pc2, band, null, 0.2);
      line(c, pc2, 1.3, [6, 4]);
      if (pts.length >= 2) dots(segments(pts, S.step_a), pc2, dr);
      g.fillStyle = pc2;
      cur.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]), r = 3.5 * dpr / s; g.fillRect(x - r, y - r, 2 * r, 2 * r); });
    }
    if (hover && !cur) path(hover, '#fff', lw * 2, null, 0.5);
  };

  // ------------------------------------------------------------------ pointer
  const imgAt = ev => {
    const b = cv.getBoundingClientRect(), dpr = cv.width / b.width;
    return [view.ox + (ev.clientX - b.left) * dpr / scale(), view.oy + (ev.clientY - b.top) * dpr / scale()];
  };
  const hitAt = (u, v) => {                               // the nearest filament within half a width: ['hand'|'trace', i, polyline]
    const r = Math.max(0.5 * wImg(), 6 / scale());
    let best = null, bd = r;
    const ua = toA(u), va = toA(v), rA = r * M.apix * M.bin;
    E.fil.forEach((f, i) => { const d = distToPolyline(ua, va, curve(f, 0.25 * S.width_a)) / (M.apix * M.bin); if (d < bd) { bd = d; best = ['hand', i, curve(f, 0.5 * S.width_a)]; } });
    M.traces.forEach((t, i) => {
      if (!(traceKept(t) || E.off.has(t.id) || showBelow)) return;
      t.parts.forEach(xy => { const d = distToPolyline(ua, va, xy) / (M.apix * M.bin); if (d < bd) { bd = d; best = ['trace', i, xy]; } });
    });
    return rA >= 0 ? best : null;
  };
  const vertexAt = (u, v) => {                            // a point of the selected drawn filament under the pointer
    if (!sel || sel[0] !== 'hand' || !E.fil[sel[1]]) return null;
    const r = 7 * (window.devicePixelRatio || 1) / scale();
    const f = E.fil[sel[1]];
    for (let k = 0; k < f.length; k++) if (Math.hypot(toImg(f[k][0]) - u, toImg(f[k][1]) - v) < r) return k;
    return null;
  };
  const snapshot = () => { undo.push(JSON.stringify(ser())); if (undo.length > 200) undo.shift(); };
  const ser = () => ({fil: E.fil, off: [...E.off], on: [...E.on], th: E.th, reject: E.reject, seen: E.seen});
  const des = e => ({fil: (e.fil || []).map(f => f.map(q => [q[0], q[1]])), off: new Set(e.off || []), on: new Set(e.on || []), th: e.th ?? null, reject: !!e.reject, seen: !!e.seen});
  const edited = () => {
    E.seen = true; dirty = true; Q('#fp-saved').textContent = 'saving…';
    clearTimeout(saveTimer); saveTimer = setTimeout(save, 350); refreshCounts(); draw(); renderSel();
  };
  const finishCur = () => {
    if (!cur) return;
    if (cur.length >= 2) { snapshot(); E.fil.push(cur.map(q => [q[0], q[1]])); sel = ['hand', E.fil.length - 1]; cur = null; curEnd = null; edited(); }
    else { cur = null; curEnd = null; draw(); }
    drawHint();
  };
  const drawHint = () => {
    const d = Q('#fp-draw');
    d.classList.toggle('on', !!cur);
    if (cur) d.textContent = cur.length === 1 ? 'Click the end of the filament (Shift-click: a bend point first) · Esc stops' : `${cur.length} points: click the end (Shift-click: another bend) · Esc stops`;
  };
  const onClick = (u, v, shift) => {
    if (!editable()) return err('The job is finished: Reopen it to change the filaments.');
    if (u < 0 || v < 0 || u > view.W || v > view.H) return;
    if (E.reject) return err('This micrograph is rejected: press X (or the button) to take it back first.');
    err('');
    const p = [toA(u), toA(v)];
    if (cur) {                                           // drawing: a bend point (Shift) or the end
      cur.push(p);
      if (!shift) finishCur(); else { drawHint(); draw(); }
      return;
    }
    const h = hitAt(u, v);
    if (h) { sel = [h[0], h[1]]; draw(); renderSel(); return; }
    if (sel) { sel = null; renderSel(); }
    cur = [p]; curEnd = null; drawHint(); draw();         // the start of a new filament
  };
  const deleteSel = () => {
    if (!sel || !editable()) return;
    snapshot();
    if (sel[0] === 'hand') E.fil.splice(sel[1], 1);
    else { const t = M.traces[sel[1]]; E.on.delete(t.id); E.off.add(t.id); }
    sel = null; edited();
  };
  const keepSel = () => {                                // a traced filament below the threshold (or deleted): kept
    if (!sel || sel[0] !== 'trace' || !editable()) return;
    const t = M.traces[sel[1]]; snapshot(); E.off.delete(t.id); if (!traceKept(t)) E.on.add(t.id); edited();
  };
  const redrawSel = () => {                              // a traced filament becomes drawn ones (its points every ~2 widths;
    if (!sel || sel[0] !== 'trace' || !editable()) return;  // a filament cut at contamination: one per piece, not across the gap)
    const t = M.traces[sel[1]], parts = t.parts.filter(xy => xy.length >= 2);
    if (!parts.length) return;
    const drawn = parts.map(xy => {
      const s = [0]; for (let i = 1; i < xy.length; i++) s.push(s[i - 1] + Math.hypot(xy[i][0] - xy[i - 1][0], xy[i][1] - xy[i - 1][1]));
      const L = s[s.length - 1], n = Math.max(2, Math.round(L / (2 * S.width_a)) + 1), pts = [];
      let j = 0;
      for (let k = 0; k < n; k++) {
        const tt = L * k / (n - 1); while (j < xy.length - 2 && s[j + 1] < tt) j++;
        const f = (tt - s[j]) / Math.max(s[j + 1] - s[j], 1e-9);
        pts.push([Math.round((xy[j][0] + f * (xy[j + 1][0] - xy[j][0])) * 10) / 10, Math.round((xy[j][1] + f * (xy[j + 1][1] - xy[j][1])) * 10) / 10]);
      }
      return pts;
    });
    snapshot(); E.on.delete(t.id); E.off.add(t.id); drawn.forEach(p => E.fil.push(p)); sel = ['hand', E.fil.length - 1]; edited();
  };
  const renderSel = () => {
    const b = Q('#fp-sel');
    if (!sel || !M) { b.innerHTML = ''; return; }
    const ed = editable();
    if (sel[0] === 'hand') {
      const f = E.fil[sel[1]]; if (!f) { b.innerHTML = ''; return; }
      const n = segments(f, S.step_a).length;
      b.innerHTML = `<span>Drawn filament: ${f.length} points, ${n} segment${n === 1 ? '' : 's'} · drag its points to move them</span><button id="fp-del" ${ed ? '' : 'disabled'}>Delete (D)</button>`;
    } else {
      const t = M.traces[sel[1]]; if (!t) { b.innerHTML = ''; return; }
      const k = traceKept(t);
      b.innerHTML = `<span>Traced filament ${t.id}: score ${t.score == null ? '–' : (+t.score).toFixed(3)}, ${t.xy.length} segments, ${k ? 'kept' : E.off.has(t.id) ? 'deleted' : 'below the threshold'}</span>`
        + (k ? `<button id="fp-del" ${ed ? '' : 'disabled'}>Delete (D)</button>` : `<button id="fp-keep" ${ed ? '' : 'disabled'}>Keep it (R)</button>`)
        + `<button id="fp-redraw" ${ed ? '' : 'disabled'} title="its points become a drawn filament you can move">Redraw by hand (E)</button>`;
    }
    const on = (id, f) => { const x = Q(id); if (x) x.onclick = f; };
    on('#fp-del', deleteSel); on('#fp-keep', keepSel); on('#fp-redraw', redrawSel);
  };
  let down = null, vdrag = null;
  cv.addEventListener('pointerdown', ev => {
    if (!view || !M) return; cv.setPointerCapture(ev.pointerId); cv.focus({preventScroll: true});
    if (ev.button === 2) { ev.preventDefault(); if (cur) finishCur(); return; }
    const [u, v] = imgAt(ev), k = editable() ? vertexAt(u, v) : null;
    if (k != null && ev.button === 0) { snapshot(); vdrag = {k, moved: false}; cv.classList.add('vtx'); return; }
    down = {x: ev.clientX, y: ev.clientY, ox: view.ox, oy: view.oy, moved: false, shift: ev.shiftKey};
  });
  cv.addEventListener('pointermove', ev => {
    if (!view || !M) return;
    const [u, v] = imgAt(ev);
    if (vdrag) { E.fil[sel[1]][vdrag.k] = [toA(u), toA(v)]; vdrag.moved = true; draw(); return; }
    if (down) {
      const dx = ev.clientX - down.x, dy = ev.clientY - down.y;
      if (Math.hypot(dx, dy) > 4) down.moved = true;
      if (down.moved && view.z > 1) {
        const b = cv.getBoundingClientRect(), k = cv.width / b.width / scale();
        view.ox = down.ox - dx * k; view.oy = down.oy - dy * k; clampView(); cv.classList.add('drag'); draw();
      }
      return;
    }
    if (cur) { curEnd = [toA(u), toA(v)]; draw(); return; }
    const vx = editable() ? vertexAt(u, v) : null;
    cv.classList.toggle('vtx', vx != null);
    const h = vx == null ? hitAt(u, v) : null, q = h ? h[2] : null;
    if (q !== hover) { hover = q; cv.classList.toggle('hit', !!q); draw(); }
  });
  cv.addEventListener('pointerup', ev => {
    if (vdrag) { const m = vdrag.moved; vdrag = null; cv.classList.remove('vtx'); if (m) edited(); else undo.pop(); return; }
    if (!down) return;
    const d = down; down = null; cv.classList.remove('drag');
    if (!d.moved && ev.button === 0) onClick(...imgAt(ev), d.shift || ev.shiftKey);
  });
  cv.addEventListener('dblclick', ev => { ev.preventDefault(); if (cur) finishCur(); });
  cv.addEventListener('pointerleave', () => { if (hover || curEnd) { hover = null; curEnd = null; draw(); } });
  cv.addEventListener('wheel', ev => {
    if (!view) return;
    ev.preventDefault();
    const [u, v] = imgAt(ev), z = Math.min(8, Math.max(1, view.z * (ev.deltaY < 0 ? 1.25 : 0.8)));
    view.ox = u - (u - view.ox) * view.z / z; view.oy = v - (v - view.oy) * view.z / z; view.z = z; clampView(); draw();
  }, {passive: false});
  cv.addEventListener('contextmenu', ev => ev.preventDefault());
  const onResize = () => { fit(); draw(); };
  window.addEventListener('resize', onResize);
  let lastW = 0;                                     // the page's width changes without a window resize (rail, scrollbar)
  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { const w = el.clientWidth; if (Math.abs(w - lastW) > 8) { lastW = w; onResize(); } }) : null;
  if (ro) ro.observe(el);

  // ------------------------------------------------------------------ server
  const err = t => { Q('#fp-err').textContent = t || ''; };
  const save = async () => {
    clearTimeout(saveTimer);
    if (!dirty || !M) return;
    dirty = false;
    const m = M, e = ser();
    try {
      const d = await api(BASE + '/edit', {job, stem: m.stem, edit: e});
      if (M === m) Q('#fp-saved').textContent = 'saved';
      const row = S.mics.find(r => r.stem === d.stem); if (row) { row.segments = d.segments; row.filaments = d.filaments; }
    } catch (er) { dirty = true; Q('#fp-saved').textContent = 'not saved: ' + er.message; }
  };
  const flushBeacon = () => {
    if (!dirty || !M) return;
    try { navigator.sendBeacon(wp(BASE + '/edit'), new Blob([JSON.stringify({job, stem: M.stem, edit: ser()})], {type: 'application/json'})); dirty = false; } catch (e) {}
  };
  const loadState = async () => { S = await api(`${BASE}/state?job=${enc(job)}`); return S; };
  let loadSeq = 0;
  // stars (web/stars.js): ★ / S on the micrograph
  const starH = window.CelerisStars ? CelerisStars.attach({host: Q('.fp-wrap'), stem: () => S && S.mics[idx] ? S.mics[idx].stem : '', job}) : null;
  const open = async i => {
    if (!S || !S.mics.length) return;
    await save();
    if (dirty) return;          // the save failed ("not saved: …" is shown): stay, the edit lives only in this page
    cur = null; curEnd = null; sel = null; drawHint();
    idx = Math.max(0, Math.min(S.mics.length - 1, i));
    if (starH) starH.update();
    const row = S.mics[idx], seq = ++loadSeq;
    ls(key, row.stem);
    Q('#fp-nav').value = idx + 1;
    Q('#fp-stem').textContent = `${idx + 1} of ${S.mics.length} · ${row.stem}`;
    let m;
    try { m = await api(`${BASE}/mic?job=${enc(job)}&stem=${enc(row.stem)}`); } catch (e) { return err(e.message); }
    if (seq !== loadSeq) return;
    M = m; E = des(m.edit || {}); undo = []; hover = null;
    M.traces.forEach(t => {                              // a filament cut at contamination: its pieces (never a line across the gap)
      t.parts = []; (t.xy || []).forEach((q, i) => { const k = t.piece ? t.piece[i] : 0; (t.parts[k] = t.parts[k] || []).push(q); });
      t.parts = t.parts.filter(Boolean);
    });
    if (!E.seen && editable()) { E.seen = true; row.seen = true; dirty = true; save(); }
    const im = new Image();
    im.onload = () => { if (seq !== loadSeq) return; img = im; view = null; process(); fit(); draw(); };
    micNote(cv, job, row.stem, im, () => seq === loadSeq);
    const picU = s => wp(`/api/project/micraw.png?job=${enc(job)}&stem=${enc(s)}`);
    CelerisMicImg.show(im, picU(row.stem), 'filament');      // (web/micimg.js: the one stepped past cancelled, retried)
    const ahead = CelerisMicImg.around(S.mics.map(r => r.stem), idx, 12);   // the next ones, here and the dashboard's
    CelerisMicImg.ahead(ahead.slice(0, 3).map(picU), 'filament');
    if (ahead.length) CelerisMicImg.hint(wp(CelerisMicImg.hintUrl(job, ahead)), 'filament');
    if (img) draw();
    renderThr(); renderInfo(); renderList(); renderKpi(); renderSel();
  };
  const refreshCounts = () => {
    if (!S || !M) return;
    const row = S.mics[idx];
    if (row && row.stem === M.stem) {
      const c = counts();
      row.segments = c.segs; row.filaments = c.fils; row.drawn = c.drawn; row.reject = E.reject; row.seen = E.seen; row.th = E.th;
      row.edited = !!(E.fil.length || E.off.size || E.on.size);
    }
    renderInfo(); renderKpi(); renderList(); renderNext();
  };

  // ------------------------------------------------------------------ thresholds (traced filaments)
  const range = () => { const lo = S.score_lo, hi = S.score_hi; return [lo, hi > lo ? hi : lo + 1]; };
  const fmtT = t => t == null ? '–' : Math.abs(t) >= 10 ? t.toFixed(1) : t.toFixed(3);
  const setMicTh = t => { if (!editable() || !M) return; snapshot(); E.th = t; edited(); renderThr(); };
  const setGlobal = async (t, clear = false) => {
    if (!editable()) return;
    await save(); err('');
    try { S = await api(BASE + '/threshold', {job, threshold: t, clear}); } catch (e) { return err(e.message); }
    if (M && clear) E.th = null;
    renderThr(); renderList(); renderKpi(); renderInfo(); renderNext(); draw();
  };
  const renderThr = () => {
    if (!S || !M) return;
    Q('#fp-thc').hidden = !S.traces;
    if (!S.traces) return;
    const [lo, hi] = range(), step = ((hi - lo) / 500).toPrecision(2), ed = editable();
    for (const id of ['#fp-tm', '#fp-tg']) { const s = Q(id); s.min = lo; s.max = hi; s.step = step; s.disabled = !ed; }
    const t = thOf();
    if (!thDrag) { Q('#fp-tm').value = t ?? S.input_threshold ?? lo; Q('#fp-tg').value = S.threshold ?? S.input_threshold ?? lo; }
    Q('#fp-tmv').textContent = fmtT(t);
    Q('#fp-tgv').textContent = S.threshold == null ? 'input' : fmtT(S.threshold);
    Q('#fp-tmn').innerHTML = E.th != null ? `Own threshold here · <button class="fp-link" id="fp-tmx" ${ed ? '' : 'disabled'}>use every micrograph's</button> · <button class="fp-link" id="fp-tma" ${ed ? '' : 'disabled'}>use this one for all</button>`
      : (S.threshold == null ? `${esc(S.traces)}'s own filaments${S.input_threshold != null ? ` (its threshold ${fmtT(S.input_threshold)})` : ''}: move the slider for this micrograph.` : 'Every micrograph\'s threshold: move the slider to give this micrograph its own.');
    const own = S.mics.filter(r => r.th != null).length;
    Q('#fp-tgn').innerHTML = (S.threshold == null ? `Every micrograph: the input's own filaments · ` : `Every micrograph without its own · <button class="fp-link" id="fp-tgx" ${ed ? '' : 'disabled'}>back to the input's</button> · `)
      + (own ? `${own} with their own · <button class="fp-link" id="fp-tgc" ${ed ? '' : 'disabled'}>clear them</button>` : 'none with their own');
    const b = (id, f) => { const x = Q(id); if (x) x.onclick = f; };
    b('#fp-tmx', () => setMicTh(null)); b('#fp-tma', () => setGlobal(E.th, true)); b('#fp-tgx', () => setGlobal(null));
    b('#fp-tgc', async () => { if (await ask(`Clear the own thresholds of ${own} micrographs?`)) setGlobal(S.threshold, true); });
  };
  let thDrag = false, thPre = null;
  Q('#fp-tm').oninput = e => { if (!thDrag) thPre = E.th; thDrag = true; E.th = +e.target.value; Q('#fp-tmv').textContent = fmtT(E.th); refreshCounts(); draw(); };
  Q('#fp-tm').onchange = e => { thDrag = false; E.th = thPre; setMicTh(+e.target.value); };
  Q('#fp-tg').oninput = e => { thDrag = true; Q('#fp-tgv').textContent = fmtT(+e.target.value); };
  Q('#fp-tg').onchange = e => { thDrag = false; setGlobal(+e.target.value); };

  // ------------------------------------------------------------------ panels
  const renderInfo = () => {
    if (!M || !S) return;
    const c = counts();
    Q('#fp-info').innerHTML = (E.reject ? '<span style="color:var(--bad)">rejected</span> · ' : '')
      + `<span style="color:var(--data)">${c.fils} filaments, ${c.segs} segments</span>`
      + (c.drawn ? ` · <span style="color:var(--you)">${c.drawn} drawn</span>` : '') + (c.del ? ` · <span style="color:var(--bad)">${c.del} deleted</span>` : '')
      + (M.defocus_a ? ` · defocus ${(M.defocus_a / 10000).toFixed(2)} µm` : '') + (M.ctf_fit_a ? ` · CTF fit ${M.ctf_fit_a.toFixed(1)} Å` : '');
    const rb = Q('#fp-reject');
    rb.textContent = E.reject ? 'Take back (X)' : 'Reject (X)';
    rb.classList.toggle('fp-on', E.reject); rb.disabled = !editable();
  };
  const renderKpi = () => {
    if (!S) return;
    const segs = S.mics.reduce((a, r) => a + (r.segments || 0), 0), fils = S.mics.reduce((a, r) => a + (r.filaments || 0), 0);
    const seen = S.mics.filter(r => r.seen).length;
    Q('#fp-kpi').innerHTML = [[fils.toLocaleString(), `filaments (${segs.toLocaleString()} segments)`],
      [`${seen}<small style="font-size:12px;color:var(--ink3)"> / ${S.mics.length}</small>`, 'micrographs seen'], [S.mics.reduce((a, r) => a + (r.drawn || 0), 0), 'drawn by you']]
      .map(([v, c]) => `<div><div class="v">${v}</div><div class="c">${c}</div></div>`).join('');
    Q('#fp-dim').textContent = `width ${Math.round(S.width_a)} Å · step ${(+S.step_a).toFixed(1)} Å` + (S.traces ? ` · from ${S.traces.slice(0, 3)}` : '');
    renderFin();
  };
  const renderNext = () => {
    if (!S) return;
    const left = S.mics.filter(r => !r.seen).length;
    let t;
    if (S.status === 'finished') t = `<b>Done.</b> ${S.filaments.toLocaleString()} filaments. Extract from this job (<b>Next: Extract</b> above), train learned filament picking on it, or <b>Reopen</b> it to change the filaments.`;
    else if (!S.mics.some(r => r.seen) || !S.drawn && !S.traces) t = `<b>Draw the filaments</b>: click a filament's start, then its end (<kbd>Shift</kbd>-click for bend points between) — boxes are placed every ${(+S.step_a).toFixed(1)} Å along it. Click a filament to select it, <kbd>D</kbd> deletes it.`;
    else if (left) t = `${left} micrograph${left > 1 ? 's' : ''} not seen yet: <b>Enter</b> goes to the next one. <b>Finish</b> when done — a few micrographs are enough to train learned filament picking.`;
    else t = 'Every micrograph seen: press <b>Finish</b> to write the filaments (then extract from this job).';
    Q('#fp-next').innerHTML = `<span>${t}</span>`;
  };
  const renderFin = () => {
    if (!S) return;
    const fils = S.mics.reduce((a, r) => a + (r.filaments || 0), 0), segs = S.mics.reduce((a, r) => a + (r.segments || 0), 0), rej = S.mics.filter(r => r.reject).length;
    const f = Q('#fp-fin');
    if (S.status === 'finished') {
      f.innerHTML = `<div class="fp-note" style="margin:0 0 8px">Finished: <b style="color:var(--ink)">${S.filaments.toLocaleString()}</b> filaments, ${S.segments.toLocaleString()} segments on ${S.mics.length} micrographs.</div>
        <button id="fp-reopen" class="fp-sec" style="width:100%">Reopen to change the filaments</button>`;
      Q('#fp-reopen').onclick = async () => {
        try { await api(BASE + '/reopen', {job}); } catch (e) { return err(e.message); }
        if (ctx.reload) ctx.reload();
      };
      return;
    }
    f.innerHTML = `<button id="fp-done" class="fp-run" ${segs ? '' : 'disabled'}>✓ Finish: ${fils.toLocaleString()} filaments, ${segs.toLocaleString()} segments</button>
      <div class="fp-note">${rej ? `${rej} micrograph${rej > 1 ? 's' : ''} rejected. ` : ''}Writes the segments of every filament (drawn and kept traces) as this job's picks; Extract reads them like a Pick job's. You can reopen it later.</div>`;
    Q('#fp-done').onclick = async () => {
      if (cur) finishCur();
      await save();
      if (!await ask(`Finish with ${fils.toLocaleString()} filaments (${segs.toLocaleString()} segments)?`)) return;
      Q('#fp-done').disabled = true;
      try { await api(BASE + '/confirm', {job}); } catch (e) { Q('#fp-done').disabled = false; return err(e.message); }
      if (ctx.reload) ctx.reload();
    };
  };
  const chip = r => r.reject ? '<span class="fp-chip rej">✕</span>' : r.edited ? '<span class="fp-chip ed">edited</span>' : r.seen ? '<span class="fp-chip seen">✓</span>' : '';
  const renderList = () => {
    if (!S) return;
    const ok = r => filter === 'all' || filter === 'few' || (filter === 'new' && !r.seen) || (filter === 'edited' && (r.edited || r.th != null)) || (filter === 'rej' && r.reject);
    let rows = S.mics.map((r, i) => [r, i]).filter(([r]) => ok(r));
    if (filter === 'few') rows = rows.sort((a, b) => a[0].filaments - b[0].filaments);
    Q('#fp-lcount').textContent = `${rows.length}`;
    Q('#fp-list').innerHTML = rows.map(([r, i]) => `<div class="fp-row ${i === idx ? 'on' : ''}" data-i="${i}" title="${esc(r.stem)}"><span class="n">${i + 1}</span><span class="st">${esc(r.stem)} ${chip(r)}</span><span class="k">${r.filaments}</span><span class="n">${r.defocus_a ? (r.defocus_a / 1e4).toFixed(2) : '–'}</span><span class="n">${r.ctf_fit_a ? r.ctf_fit_a.toFixed(1) : '–'}</span></div>`).join('')
      || '<div class="fp-note">None.</div>';
    Q('#fp-list').querySelectorAll('.fp-row').forEach(e => e.onclick = () => open(+e.dataset.i));
    const on = Q('#fp-list .fp-row.on'), L = Q('#fp-list');
    if (on && (on.offsetTop < L.scrollTop || on.offsetTop + on.offsetHeight > L.scrollTop + L.clientHeight)) L.scrollTop = on.offsetTop - L.clientHeight / 2;
    Q('#fp-filt').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.f === filter));
  };

  // ------------------------------------------------------------------ controls
  const nextUnseen = () => {
    const n = S.mics.length;
    for (let k = 1; k <= n; k++) { const j = (idx + k) % n; if (!S.mics[j].seen) return open(j); }
    if (idx + 1 < n) open(idx + 1);
  };
  const toggleReject = () => { if (!editable() || !M) return; snapshot(); E.reject = !E.reject; cur = null; drawHint(); err(''); edited(); };
  Q('#fp-prev').onclick = () => open(idx - 1);
  Q('#fp-nextm').onclick = () => open(idx + 1);
  Q('#fp-unseen').onclick = nextUnseen;
  Q('#fp-reject').onclick = toggleReject;
  Q('#fp-nav').oninput = e => { Q('#fp-stem').textContent = `${e.target.value} of ${S.mics.length} · ${S.mics[e.target.value - 1].stem}`; };
  Q('#fp-nav').onchange = e => open(+e.target.value - 1);
  Q('#fp-show').onchange = e => { show = e.target.checked; draw(); };
  PS.bind(el); PS.on(() => draw(), el);
  Q('#fp-boxes').checked = boxes;
  Q('#fp-boxes').onchange = e => { boxes = e.target.checked; ls('celeris-fp-boxes', boxes ? '1' : '0'); draw(); };
  mdc = CelerisMicDisplay.controls(Q('#fp-mdc'), () => { process(); draw(); });
  const lpText = () => { Q('#fp-lp').value = lp; Q('#fp-lpv').textContent = lp ? lp + ' Å' : 'off'; };
  lpText();
  Q('#fp-lp').oninput = e => { lp = +e.target.value; lpText(); ls('celeris-lowpass', lp); process(); draw(); };
  Q('#fp-filt').querySelectorAll('button').forEach(b => b.onclick = () => { filter = b.dataset.f; renderList(); });
  const undoOne = () => {
    if (!undo.length || !editable()) return;
    const seen = E.seen; E = des(JSON.parse(undo.pop())); E.seen = seen; sel = null; edited(); renderThr();
  };
  const onKey = ev => {
    if (!check()) return;
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' && t.type !== 'range' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (ev.altKey || ev.metaKey || (ev.ctrlKey && ev.key.toLowerCase() !== 'z')) return;
    if (!el.offsetParent || !S || !M) return;
    const k = ev.key, [lo, hi] = S.traces ? range() : [0, 1], d = (hi - lo) / 100;
    const map = {
      ArrowLeft: () => open(idx - 1), ArrowRight: () => open(idx + 1),
      Enter: () => { if (cur) finishCur(); else nextUnseen(); },
      Escape: () => { if (cur) { cur = null; curEnd = null; drawHint(); draw(); } else if (sel) { sel = null; renderSel(); draw(); } },
      Delete: deleteSel, Backspace: deleteSel, d: deleteSel, r: keepSel, e: redrawSel,
      x: toggleReject, h: () => { show = !show; Q('#fp-show').checked = show; draw(); },
      b: () => { boxes = !boxes; Q('#fp-boxes').checked = boxes; ls('celeris-fp-boxes', boxes ? '1' : '0'); draw(); },
      c: () => { showBelow = !showBelow; ls('celeris-fp-below', showBelow ? '1' : '0'); draw(); },
      '[': () => S.traces && setMicTh(Math.max(lo, (thOf() ?? S.input_threshold ?? lo) - d)), ']': () => S.traces && setMicTh(Math.min(hi, (thOf() ?? S.input_threshold ?? lo) + d)),
      u: undoOne, z: () => ev.ctrlKey && undoOne(), '0': () => { if (view) { view.z = 1; view.ox = view.oy = 0; draw(); } },
      '+': () => { if (view) { view.z = Math.min(8, view.z * 1.25); clampView(); draw(); } }, '-': () => { if (view) { view.z = Math.max(1, view.z / 1.25); clampView(); draw(); } },
    };
    const fn = map[k] || map[k.toLowerCase()];
    if (!fn || (t && t.tagName === 'INPUT' && t.type === 'range' && k.startsWith('Arrow'))) return;
    ev.preventDefault(); fn();
  };
  document.addEventListener('keydown', onKey);
  window.addEventListener('beforeunload', flushBeacon);
  const cleanup = () => {
    if (!alive) return;
    alive = false; flushBeacon();
    clearTimeout(saveTimer); clearInterval(watch);
    document.removeEventListener('keydown', onKey); window.removeEventListener('resize', onResize); window.removeEventListener('beforeunload', flushBeacon);
    if (ro) ro.disconnect();
  };
  const check = () => { if (alive && !el.isConnected) cleanup(); return alive; };
  const watch = setInterval(check, 1000);

  (async () => {
    try { await loadState(); } catch (e) { el.innerHTML = `<div class="fp-err" style="padding:16px">${esc(e.message)}</div>`; return; }
    if (!S.mics.length) { Q('#fp-next').textContent = 'There are no micrographs.'; return; }
    Q('#fp-nav').max = S.mics.length;
    // the micrograph last looked at; else, while picking, the first not seen yet (one with filaments when there are
    // traced ones); else the first with filaments (a micrograph without any shows nothing to look at)
    const last = ls(key), i = S.mics.findIndex(r => r.stem === last);
    const has = r => (r.filaments || 0) > 0, firstOf = f => S.mics.findIndex(f);
    let start = i;
    if (start >= 0 && !editable() && !has(S.mics[start])) start = -1;
    if (start < 0 && editable()) start = [firstOf(r => !r.seen && has(r)), firstOf(r => !r.seen)].find(k => k >= 0) ?? -1;
    if (start < 0) start = firstOf(has);
    renderNext(); renderKpi(); renderList();
    await open(start >= 0 ? start : 0);
  })();
  return {dispose: cleanup};
}
window.CelerisFilaments = {mount, curve, segments};
})();
