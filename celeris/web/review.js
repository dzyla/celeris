// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The ReviewPicks job's page (reviewpicks.py, reviewpicks_api.py): go through the micrographs of a picking job and
// remove the picks you do not want - the gestures, colours, zoom / pan and keys of the manual picker (picker.js).
//   CelerisReview.mount(el, {job, api, file, css, reload})   job: /api/project/job?job=NAME; api(url, body?) -> JSON
// Edits are saved as you go; Finish writes the job's picks (Extract reads them as a Pick job's).
// A full-window workspace, not a report page: the job page shrinks to one header line (.jpage.rvws, Details brings the
// rest back), the micrograph takes what the tool bar, caption and controls leave, nothing scrolls but the side panel and
// the list inside it. The list draws only its visible rows (listWindow): 3,000 micrographs cost the same as 30.
(function () {
'use strict';
// ------------------------------------------------------------------ pure pieces (tests/test_review_page.py runs them with node)
const LIST_ROW = 22;                                         // px per row of the micrograph list (.rv-row's height)
// which rows of n to draw for a list scrolled to scrollTop: [first, end), with a few spare on each side
function listWindow(scrollTop, rowH, viewH, n, spare = 6) {
  const a = Math.max(0, Math.floor(scrollTop / rowH) - spare);
  return [Math.min(a, n), Math.min(n, Math.ceil((scrollTop + viewH) / rowH) + spare)];
}
// the scrollTop that brings row k into view (the same one when it is in view already)
function listScrollTo(k, scrollTop, rowH, viewH) {
  if (k * rowH < scrollTop || (k + 1) * rowH > scrollTop + viewH) return Math.max(0, k * rowH - viewH / 2);
  return scrollTop;
}
// the list's rows for a filter: [row, index in the job's order]
function filterRows(mics, filter) {
  const ok = r => filter === 'all' || filter === 'few' || (filter === 'new' && !r.seen) || (filter === 'edited' && (r.edited || r.th != null)) || (filter === 'rej' && r.reject)
    || (filter === 'star' && typeof CelerisStars !== 'undefined' && CelerisStars.has(r.stem));
  const rows = [];
  mics.forEach((r, i) => { if (ok(r)) rows.push([r, i]); });
  if (filter === 'few') rows.sort((a, b) => a[0].picks - b[0].picks);
  return rows;
}
// the largest W x H at its own aspect inside a box of boxW x boxH: whole px, never over the box
function fitBox(boxW, boxH, W, H) {
  const s = Math.min(boxW / W, boxH / H);
  return [Math.min(boxW, Math.round(W * s)), Math.min(boxH, Math.round(H * s))];
}
// A <-> binned image pixels (micview.raw_png bins by an integer factor; as picker.js)
const imgOfA = (xa, apix, bin) => (xa / apix + 0.5) / bin;
const aOfImg = (u, apix, bin) => Math.round((u * bin - 0.5) * apix * 10) / 10;

const STYLE = `
/* the job page as a workspace: one header line, then the stage to the window's foot (--ws-h: measured by fit) */
.jpage.rvws { max-width: none; height: var(--ws-h, 100%); padding: 0 8px 6px; gap: 4px; }
.jpage.rvws:not(.rvmore) > :not(.jhead):not(.warn):not(#stage) { display: none !important; }
.jpage.rvws:not(.rvmore) > #stage { flex: 1 1 0; min-height: 0; }
.jpage.rvws.rvmore { height: auto; padding: 0 var(--gut) 8px; }
.jpage.rvws.rvmore > #stage { display: none; }
.jpage.rvws > .warn { margin: 0; padding: 3px 10px; font-size: 12px; }
.jpage.rvws > .jhead { padding: 5px 2px 0; flex-wrap: nowrap; gap: 10px; }
.jpage.rvws > .jhead .ico.big { width: 24px; height: 24px; flex: none; }
.jpage.rvws > .jhead .title { flex: 1 1 0; min-width: 0; display: flex; align-items: baseline; gap: 12px; }
.jpage.rvws > .jhead h1 { font-size: 15px; margin: 0; white-space: nowrap; flex: none; }
.jpage.rvws > .jhead .sub { flex: 1 1 0; min-width: 0; flex-wrap: nowrap; overflow: hidden; white-space: nowrap; margin: 0; }
.jpage.rvws > .jhead .sub > * { flex: none; }
.jpage.rvws > .jhead .acts { flex: none; flex-wrap: nowrap; }
.jpage.rvws > .jhead .acts button:disabled { display: none; }
.jpage.rvws > .jhead .acts > button, .jpage.rvws > .jhead .acts .nextslot > button, .jpage.rvws > .jhead .menu summary { padding: 3px 9px; }
@container jp (max-width: 46rem) { .jpage.rvws > .jhead { flex-wrap: wrap; row-gap: 4px; } .jpage.rvws > .jhead .title { flex: 1 0 auto; } .jpage.rvws > .jhead .sub { display: none; } .jpage.rvws > .jhead .acts { margin-left: 0; flex: 1 1 100%; min-width: 0; flex-wrap: wrap; } }
/* a phone's width: the job list is folded away for every page (layout.css; the top bar's Jobs opens it over the page) */
.rv-stage { background: #000; padding: 6px 8px; container: rv / inline-size; display: flex; flex-direction: column; min-height: 0; }
.rv-main { --rv-side: clamp(17.5rem, 22cqi, 23rem); flex: 1 1 0; min-height: 0; display: grid; gap: 8px;
  /* the micrograph as tall as it can be at its own aspect (--rv-ideal, fit) - at least room for the tool bar - the side
     takes what is left, up to two columns of cards; past that the micrograph sits centred in the extra */
  grid-template-columns: max(min(max(var(--rv-ideal, 60%), 34rem), calc(100% - var(--rv-side) - 8px)), calc(100% - 64rem - 8px)) minmax(0, 1fr); grid-template-rows: minmax(0, 1fr); }
.rv-main.nopanel { grid-template-columns: minmax(0, 1fr); }
.rv-main.nopanel > .rv-side { display: none; }
@container rv (max-width: 46rem) {
  .rv-main { grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(0, 1fr) clamp(10.5rem, 24vh, 18rem); }
  .rv-main.nopanel { grid-template-rows: minmax(0, 1fr); }
}
.rv-view { min-width: 0; min-height: 0; display: flex; flex-direction: column; gap: 4px; }
.rv-wrap { position: relative; flex: 1 1 0; min-height: 0; min-width: 0; display: flex; align-items: center; justify-content: center; overflow: hidden; border-radius: 6px; }
.rv-canvas { display: block; flex: none; background: #111; border-radius: 6px; cursor: crosshair; touch-action: none; }
.rv-canvas:focus, .rv-canvas:focus-visible { outline: none; }
.rv-canvas.hit { cursor: pointer; } .rv-canvas.drag { cursor: grabbing; }
.rv-rej { position: absolute; top: 10px; left: 10px; background: rgba(229,72,77,.9); color: #fff; font-weight: 700; font-size: 13px; padding: 4px 10px; border-radius: 6px; display: none; pointer-events: none; z-index: 2; }
.rv-rej.on { display: block; }
.rv-loupe { position: absolute; top: 8px; display: none; border: 2px solid var(--axis, #555); border-radius: 8px; background: #000; pointer-events: none; z-index: 2; box-shadow: 0 2px 10px rgb(0 0 0 / .6); }
.rv-bar { display: flex; align-items: center; gap: 6px 8px; flex-wrap: wrap; flex: none; }
.rv-bar button { padding: 4px 10px; font-size: 12.5px; white-space: nowrap; }
.rv-bar .tog { margin: 0; white-space: nowrap; }
.rv-dnz { min-width: 0; max-width: 34ch; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink3); font-size: 12px; }
.rv-dnz .dnz-t.bad { color: var(--bad); } .rv-dnz .dnz-t.warn { color: var(--warn, #e0a030); } .rv-dnz a, .rv-dnz button { font-size: 12px; margin-left: 4px; padding: 1px 6px; }
.rv-tools { font-size: 12px; } .rv-tools .sp { flex: 1 1 0; min-width: 0; }
.rv-tools .menu summary { padding: 4px 10px; font-size: 12.5px; }
.rv-tools .menu-list { min-width: 16rem; right: auto; left: 0; gap: 6px; padding: 10px 12px; font-size: 12px; color: var(--ink2); z-index: 30; }
.rv-tools .rv-th label { flex: 0 0 72px; }
.rv-ps { display: flex; flex-direction: column; gap: 6px; }
.rv-nav input[type=range] { flex: 1 1 90px; width: 0; min-width: 60px; }
.rv-seen { color: var(--ink); font-size: 12.5px; font-weight: 600; white-space: nowrap; }
.rv-cap { color: var(--ink2); font-size: 12.5px; display: flex; gap: 10px; align-items: baseline; flex: none; min-width: 0; white-space: nowrap; }
.rv-cap .s { color: var(--ink); font-weight: 600; flex: none; }
.rv-cap .stem { flex: 1 1 4em; min-width: 0; overflow: hidden; text-overflow: ellipsis; color: var(--ink3); font-size: 12px; }
.rv-cap .inf { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.rv-cap .rv-err { flex: 0 1 auto; margin: 0; white-space: normal; }
.rv-ro { flex: none; font-size: 11.5px; padding: 0 7px; border-radius: 999px; border: 1px solid var(--line); color: var(--ink2); }
.rv-legend { display: flex; flex-direction: column; gap: 3px; color: var(--ink2); font-size: 12px; }
.rv-legend svg { width: 20px; height: 20px; vertical-align: -5px; margin-right: 6px; }
.rv-side { min-width: 0; min-height: 0; overflow-y: auto; overscroll-behavior: contain; container: rvs / inline-size; }
.rv-cols { display: grid; gap: 8px; min-height: 100%; grid-template-columns: minmax(0, 1fr); grid-template-rows: auto auto minmax(9rem, 1fr) auto; }
.rv-hist { width: 100%; height: 46px; display: block; margin-top: 5px; }
.rv-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; min-width: 0; }
.rv-pin { position: sticky; top: 0; z-index: 3; }
@container rvs (min-width: 36rem) {
  .rv-cols { height: 100%; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); grid-template-rows: auto auto minmax(0, 1fr); grid-template-areas: "pin list" "th list" "keys list"; }
  .rv-pin { grid-area: pin; position: static; } .rv-thc { grid-area: th; } .rv-lcard { grid-area: list; } .rv-kcard { grid-area: keys; align-self: start; }
  .rv-hist { height: 72px; }
}
.rv-card h4 { margin: 0 0 6px; font-size: 13px; color: var(--ink); font-weight: 600; display: flex; justify-content: space-between; gap: 8px; }
.rv-prog { height: 5px; border-radius: 3px; background: var(--well); overflow: hidden; margin-bottom: 6px; } .rv-prog i { display: block; height: 100%; background: var(--good); }
.rv-kpi { display: grid; grid-template-columns: repeat(3, auto); justify-content: space-between; gap: 2px 10px; margin-bottom: 6px; }
.rv-kpi .v { font-size: 15px; font-weight: 600; color: var(--ink); } .rv-kpi .c { font-size: 11px; color: var(--ink3); }
.rv-run { background: var(--good) !important; border-color: var(--good) !important; color: #06150E !important; font-weight: 700;
  font-size: 13.5px; padding: 6px 10px !important; width: 100%; white-space: nowrap; }
.rv-barfin:empty { display: none; }
.rv-barfin .rv-run { width: auto; font-size: 12.5px; padding: 4px 10px !important; } .rv-barfin .rv-sec { width: auto !important; }
.rv-run:disabled { background: var(--well) !important; border-color: var(--line) !important; color: var(--ink3) !important; }
.rv-sec { background: transparent !important; border-color: var(--line) !important; color: var(--ink2) !important; }
.rv-sec:hover { border-color: var(--data) !important; color: var(--ink) !important; }
.rv-on { border-color: var(--bad) !important; color: var(--bad) !important; }
.rv-tgl { border-color: var(--data) !important; color: var(--ink) !important; }
.rv-note { color: var(--ink2); font-size: 12px; margin-top: 5px; line-height: 1.35; }
.rv-next b { color: var(--you); font-weight: 600; }
.rv-err { color: var(--bad); font-size: 12px; }
.rv-link { background: none; border: 0; padding: 0 2px; color: var(--data); font: inherit; font-size: 12px; cursor: pointer; text-decoration: underline; }
.rv-th { display: flex; align-items: center; gap: 8px; margin-top: 3px; } .rv-th input[type=range] { flex: 1 1 auto; width: 0; min-width: 0; }
.rv-th span { flex: 0 0 42px; text-align: right; color: var(--ink); font-weight: 600; font-size: 12.5px; }
.rv-th label { flex: 0 0 88px; font-size: 12px; color: var(--ink2); }
.rv-lcard { display: flex; flex-direction: column; min-height: 0; }
.rv-list { flex: 1 1 0; min-height: 0; overflow-y: auto; margin: 0 -4px; position: relative; overscroll-behavior: contain; }
.rv-lsp { position: relative; } .rv-lrows { position: absolute; left: 0; right: 0; top: 0; }
.rv-row { display: grid; grid-template-columns: 34px minmax(0, 1fr) 36px 34px 34px; gap: 5px; padding: 0 4px; height: 22px; line-height: 22px; border-radius: 4px; cursor: pointer; font-size: 12px; color: var(--ink2); align-items: center; }
.rv-row:hover { background: var(--well); } .rv-row.on { background: var(--raise); color: var(--ink); }
.rv-row .n { color: var(--ink3); text-align: right; font-variant-numeric: tabular-nums; } .rv-row .st { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rv-row .k { text-align: right; color: var(--ink); font-variant-numeric: tabular-nums; }
.rv-row.hd { cursor: default; color: var(--ink3); font-size: 11px; } .rv-row.hd:hover { background: none; }
.rv-row .chipc { display: flex; gap: 4px; align-items: center; min-width: 0; }
.rv-chip { font-size: 10.5px; line-height: 15px; padding: 0 5px; border-radius: 999px; text-align: center; background: var(--well); color: var(--ink3); flex: none; }
.rv-chip.seen { background: rgba(12,163,12,.18); color: var(--good); } .rv-chip.rej { background: rgba(229,72,77,.18); color: var(--bad); }
.rv-chip.ed { background: var(--you-dim); color: var(--you); }
.rv-filt { display: flex; gap: 3px; margin-bottom: 4px; flex-wrap: wrap; } .rv-filt button { padding: 1px 5px; font-size: 11.5px; }
.rv-filt button.on { border-color: var(--data); color: var(--ink); }
.rv-kcard summary { cursor: pointer; font-size: 13px; font-weight: 600; color: var(--ink); }
.rv-keys { display: grid; grid-template-columns: auto 1fr; gap: 3px 10px; font-size: 12px; color: var(--ink2); align-items: baseline; }
.rv-kcard .rv-keys { margin-top: 6px; }
.rv-keys kbd { font: 11px/1.5 var(--font); background: var(--well); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px; padding: 0 5px; color: var(--ink); white-space: nowrap; }
.rv-saved { color: var(--ink3); font-size: 11.5px; flex: none; }
.rv-help { position: absolute; inset: 0; z-index: 25; display: none; align-items: center; justify-content: center; background: rgb(0 0 0 / .65); padding: 12px; }
.rv-help.on { display: flex; }
.rv-help > div { background: var(--raise); border: 1px solid var(--line); border-radius: 10px; padding: 14px 18px; max-width: min(46rem, 100%); max-height: 100%; overflow-y: auto; }
.rv-help h4 { margin: 0 0 8px; font-size: 14px; color: var(--ink); } .rv-help .rv-legend { margin-top: 12px; }
`;

const KEYS = `
  <span><kbd>click</kbd></span><span>on a pick: remove it · on ✕ or a grey circle: restore it · elsewhere: add a pick</span>
  <span><kbd>Shift</kbd>-drag</span><span>remove every pick in a box</span>
  <span><kbd>E</kbd></span><span>eraser: drag to remove many picks (<kbd>Shift</kbd> + wheel: size)</span>
  <span><kbd>drag</kbd> <kbd>wheel</kbd></span><span>pan · zoom (<kbd>+</kbd> <kbd>-</kbd>; <kbd>0</kbd> whole micrograph)</span>
  <span><kbd>L</kbd></span><span>loupe: a magnified view beside the pointer</span>
  <span><kbd>←</kbd> <kbd>→</kbd></span><span>previous / next micrograph</span>
  <span><kbd>Enter</kbd></span><span>next micrograph not seen yet</span>
  <span><kbd>X</kbd></span><span>reject / take back this micrograph</span>
  <span><kbd>[</kbd> <kbd>]</kbd></span><span>this micrograph's threshold down / up</span>
  <span><kbd>{</kbd> <kbd>}</kbd></span><span>every micrograph's threshold down / up</span>
  <span><kbd>C</kbd></span><span>show / hide candidates below the threshold</span>
  <span><kbd>U</kbd> <kbd>Ctrl Z</kbd></span><span>undo on this micrograph</span>
  <span><kbd>Space</kbd></span><span>hold: picks hidden, to judge the particle underneath</span>
  <span><kbd>H</kbd></span><span>hide / show picks</span>
  <span><kbd>D</kbd></span><span>raw / denoised micrograph (when a Denoise job has made it)</span>
  <span><kbd>P</kbd></span><span>hide / show the side panel: the micrograph at full size</span>
  <span><kbd>?</kbd></span><span>this list</span>`;
// a mark as the micrograph shows it, dark halo included
const mark = (col, inner) => `<svg viewBox="0 0 20 20" aria-hidden="true">${inner.replace(/COL/g, col)}</svg>`;
const circ = (extra = '') => `<circle cx="10" cy="10" r="7" fill="none" stroke="#000" stroke-width="4" opacity=".75" ${extra}/><circle cx="10" cy="10" r="7" fill="none" stroke="COL" stroke-width="2" ${extra}/>`;
const LEGEND = `<div class="rv-legend">
  <span>${mark('var(--pick, #FFE600)', circ())}kept</span>
  <span>${mark('var(--pick2, #22E8FF)', circ() + '<path d="M10 7v6M7 10h6" stroke="COL" stroke-width="1.5"/>')}added by you</span>
  <span>${mark('var(--pick2, #22E8FF)', circ('stroke-dasharray="5 3"'))}restored by you (long dashes)</span>
  <span>${mark('var(--bad)', '<path d="M5 5l10 10M15 5L5 15" stroke="#000" stroke-width="4" opacity=".75"/><path d="M5 5l10 10M15 5L5 15" stroke="COL" stroke-width="2"/>')}removed by you</span>
  <span>${mark('#DCDCDC', circ('stroke-dasharray="3 3"'))}below the threshold, or on a rejected micrograph (short dashes; C)</span></div>`;

function mount(el, ctx) {
  const {api, css} = ctx;
  const job = ctx.job.name;
  const Q = s => el.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const enc = encodeURIComponent;
  const wp = u => (typeof withProject === 'function' ? withProject(u) : u);      // eslint-disable-line no-undef
  const BASE = '/api/project/reviewpicks';
  if (!document.getElementById('rv-style')) {
    const s = document.createElement('style'); s.id = 'rv-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  el.className = 'stage rv-stage';
  const jpage = el.closest('.jpage');
  el.innerHTML = `
    <div class="rv-main" id="rv-main">
      <div class="rv-view">
        <div class="rv-bar rv-tools">
          <button id="rv-brush" title="eraser: drag over picks to remove them all at once (E); Shift + wheel: its size. Shift-drag a box also removes the picks inside it">Eraser (E)</button>
          <label class="tog" title="hold Space to hide them only while it is held"><input type="checkbox" id="rv-show" checked> Show picks (H)</label>
          <label class="tog" title="Gaussian low-pass of the displayed micrograph">Low-pass <input type="range" id="rv-lp" min="0" max="60" step="1" style="width:80px"> <span id="rv-lpv"></span></label>
          <label class="tog" id="rv-dnl" hidden title="the micrograph as the Denoise job of these micrographs made it (Noise2Noise): for looking and picking by eye; low-pass off. D switches. Without a Denoise job, ticking it starts denoising: a quick pass with the general network first (about a minute on a GPU), then the full model - a network trained on 48 micrographs, up to 5 minutes, once 50 exist or the motion correction has ended - whose pictures replace the quick ones; this one first"><input type="checkbox" id="rv-dn"> Denoised (D)</label>
          <span class="rv-dnz" id="rv-dnz" hidden role="status"></span>
          <details class="menu" id="rv-look"><summary title="how the micrograph and the picks are drawn, and what the marks mean">Display</summary><div class="menu-list">
            <span id="rv-mdc" class="mdcrow"></span>
            <div class="rv-th" title="eraser size, in particle diameters (Shift + wheel while it is on)"><label for="rv-brs">Eraser size</label><input type="range" id="rv-brs" min="0.5" max="8" step="0.25"><span></span></div>
            <div class="rv-ps" data-pskey="celeris-pick-style" title="the pick colour, line width, opacity and outline: one setting for every page that draws picks">${window.CelerisPickStyle ? CelerisPickStyle.picks.colours() : ''}
            <div class="rv-th"><label for="rv-pw">Line width</label><input type="range" id="rv-pw" data-ps="width" min="0.75" max="5" step="0.25"><span id="rv-pwv" data-psv="width"></span></div>
            <div class="rv-th"><label for="rv-pa">Opacity</label><input type="range" id="rv-pa" data-ps="opacity" min="0.2" max="1" step="0.05"><span id="rv-pav" data-psv="opacity"></span></div>
            <label class="tog" title="a dark line under the bright one: readable on dark and light areas"><input type="checkbox" id="rv-ph" data-ps="outline"> Dark halo</label></div>
            <div class="rv-th" title="the circle's size against the particle diameter: smaller circles keep crowded picks apart. Clicks work the same"><label for="rv-pr">Circle size</label><input type="range" id="rv-pr" min="0.3" max="1" step="0.05"><span id="rv-prv"></span></div>
            <label class="tog" title="a dot at each pick's centre: where circles crowd together"><input type="checkbox" id="rv-pd"> Centre dots</label>
            ${LEGEND}</div></details>
          <button id="rv-loupeb" title="a magnified view beside the pointer (L)">Loupe (L)</button>
          <span class="sp"></span>
          <button id="rv-panel" title="hide or show the side panel: the micrograph at full size (P)">Panel (P)</button>
          <button id="rv-helpb" title="the keys (?)" aria-label="the keys">?</button>
        </div>
        <div class="rv-wrap" id="rv-wrap"><canvas class="rv-canvas" id="rv-c" tabindex="0" aria-label="micrograph: click a pick to remove it, click empty space to add one"></canvas>
          <canvas class="rv-loupe" id="rv-lpc" aria-hidden="true"></canvas>
          <div class="rv-rej" id="rv-rej">Micrograph rejected: none of its picks are kept (X to take it back)</div></div>
        <div class="rv-cap"><span class="s" id="rv-pos"></span><span class="rv-ro" id="rv-ro" hidden>read only</span><span class="inf" id="rv-info"></span><span class="stem" id="rv-stem"></span><span class="rv-err" id="rv-err"></span><span id="rv-zoom"></span><button class="rv-link" id="rv-fit" hidden title="the whole micrograph (0); the wheel zooms, drag pans when zoomed">whole (0)</button><span class="rv-saved" id="rv-saved"></span></div>
        <div class="rv-bar rv-nav">
          <button id="rv-prev" title="previous micrograph (←)">‹ Prev</button>
          <input type="range" id="rv-nav" min="1" max="1" value="1" aria-label="micrograph">
          <button id="rv-nextm" title="next micrograph (→)">Next ›</button>
          <button id="rv-unseen" class="go" title="the next micrograph you have not looked at yet (Enter)">Next not seen ⏎</button>
          <button id="rv-reject" title="reject this whole micrograph: none of its picks are kept (X)">Reject micrograph (X)</button>
          <span class="rv-seen" id="rv-seen" title="micrographs seen"></span>
          <span class="rv-barfin" id="rv-barfin"></span>
        </div>
      </div>
      <div class="rv-side"><div class="rv-cols">
        <div class="rv-card rv-pin"><h4>Progress <span id="rv-diam" class="muted" style="font-weight:400"></span></h4>
          <div class="rv-prog"><i id="rv-pbar" style="width:0"></i></div>
          <div class="rv-kpi" id="rv-kpi"></div><div id="rv-fin"></div><div class="rv-note rv-next" id="rv-next">Loading…</div></div>
        <div class="rv-card rv-thc"><h4>Score threshold</h4>
          <div class="rv-th" title="this micrograph's threshold: moving it gives this micrograph its own"><label for="rv-tm">This micrograph</label><input type="range" id="rv-tm"><span id="rv-tmv"></span></div>
          <div class="rv-note" id="rv-tmn"></div>
          <canvas class="rv-hist" id="rv-hist" aria-label="scores of this micrograph's candidates"></canvas>
          <div class="rv-th" style="margin-top:6px"><label for="rv-tg">All micrographs</label><input type="range" id="rv-tg"><span id="rv-tgv"></span></div>
          <div class="rv-note" id="rv-tgn"></div>
        </div>
        <div class="rv-card rv-lcard"><h4>Micrographs <span id="rv-lcount" class="muted" style="font-weight:400"></span></h4>
          <div class="rv-filt" id="rv-filt">${[['all', 'All'], ['new', 'Not seen'], ['edited', 'Edited'], ['rej', 'Rejected'], ['few', 'Fewest'], ...(window.CelerisStars ? [['star', '★ Starred']] : [])].map(([k, t]) => `<button data-f="${k}">${t}</button>`).join('')}</div>
          <div class="rv-row hd"><span class="n">#</span><span>micrograph</span><span class="n">picks</span><span class="n">µm</span><span class="n">Å</span></div>
          <div class="rv-list" id="rv-list"><div class="rv-lsp" id="rv-lsp"><div class="rv-lrows" id="rv-lrows"></div></div></div></div>
        <details class="rv-card rv-kcard"><summary>Keys</summary><div class="rv-keys">${KEYS}</div></details>
      </div></div>
    </div>
    <div class="rv-help" id="rv-help" role="dialog" aria-label="keys"><div><h4>Keys</h4><div class="rv-keys">${KEYS}</div>${LEGEND}</div></div>`;
  // the workspace: the page's other parts behind Details; under 900 px of window the top bar's Jobs opens the job list
  const headActs = jpage && jpage.querySelector('.jhead .acts');
  if (jpage) jpage.classList.add('rvws');
  const guide = jpage && jpage.querySelector('.jhead .sub .guidelink');
  if (headActs) {
    headActs.insertAdjacentHTML('afterbegin', `<button id="rv-more" title="this job's figures, log, settings and files, and what comes next">Details</button>`);
    if (guide) headActs.prepend(guide);
    headActs.querySelector('#rv-more').onclick = e => {
      const more = jpage.classList.toggle('rvmore');
      e.target.textContent = more ? 'Back to the micrographs' : 'Details';
      if (more) { jpage.style.removeProperty('--ws-h'); document.querySelector('#main').scrollTop = 0; } else fitSoon();
    };
  }

  // ------------------------------------------------------------------ state
  let S = null;                 // /state
  let M = null;                 // /mic of the shown micrograph
  let E = null;                 // its edits: {th, off: Set, on: Set, add: [[x, y]], reject, seen}
  let idx = 0, filter = 'all', show = true, showBelow = false, dirty = false, saveTimer = null, alive = true, undo = [];
  let brush = false, brushAt = null, brushing = false, brushN = 0, box = null;
  const key = `celeris-rv-${job}`;
  const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } };
  let lp = +(ls('celeris-lowpass') ?? 20); if (!(lp >= 0)) lp = 20;
  let mdc = null;                                          // the grey-level controls (web/micdisplay.js)
  let brushD = +(ls('celeris-mp-brush') ?? 2); if (!(brushD > 0)) brushD = 2;
  showBelow = ls('celeris-rv-below') === '1';
  const editable = () => S && S.status === 'waiting';
  // how picks are drawn: colour, line width, opacity and dark halo are the shared pick look (pickstyle.js,
  // celeris-pick-style); this page's own: circle size against the diameter, centre dots
  const PS = window.CelerisPickStyle.picks;
  const look = {r: 1, dots: false};
  try {
    const old = JSON.parse(ls('celeris-rv-look') || '{}') || {};
    if (old.r != null) look.r = old.r; if (old.dots != null) look.dots = !!old.dots;
    // width / opacity / halo set here before the shared look existed: carried over once
    if (ls(PS.key) == null && (old.w != null || old.a != null || old.halo != null)) PS.set({width: old.w ?? PS.get().width, opacity: old.a ?? PS.get().opacity, outline: old.halo ?? PS.get().outline});
  } catch (e) {}
  const saveLook = () => ls('celeris-rv-look', JSON.stringify(look));
  let panel = ls('celeris-rv-panel') !== '0', loupe = ls('celeris-rv-loupe') === '1', hold = false, ptr = null;

  // ------------------------------------------------------------------ geometry: A <-> binned image pixels (as picker.js)
  const toImg = xa => imgOfA(xa, M.apix, M.bin);
  const toA = u => aOfImg(u, M.apix, M.bin);
  const rImg = () => 0.5 * S.diameter_a / (M.apix * M.bin);

  // ------------------------------------------------------------------ what is kept (reviewpicks.kept)
  const thOf = () => (E && E.th != null ? E.th : S.threshold);
  const base = i => { const t = thOf(); if (t == null) return !!M.keep0[i]; return (!!M.elig[i] && M.score[i] != null && M.score[i] >= t) || !!(M.manual && M.manual[i]); };
  const isKept = i => !E.reject && ((base(i) && !E.off.has(i)) || E.on.has(i));
  const counts = () => {
    let k = 0, rem = 0, res = 0;
    for (let i = 0; i < M.xy.length; i++) { if (isKept(i)) { k++; if (!base(i)) res++; } else if (E.off.has(i) && base(i)) rem++; }
    return {kept: E.reject ? 0 : k + E.add.length, removed: rem, restored: res, added: E.add.length};
  };

  // ------------------------------------------------------------------ drawing
  const cv = Q('#rv-c'), g = cv.getContext('2d');
  const baseC = document.createElement('canvas');
  let img = null, view = null, hover = null;
  // the Denoise job of these micrographs: its picture on the same pixels, D or the Denoised box - offered only when
  // the server says it knows Denoise jobs; without one, ticking it starts one (web/denoiseui.js; picker.js the same)
  let dn = ls('celeris-denoised') === '1', dnHas = false;
  // the other picture of the micrograph shown, in place: zoom and pan kept (a micrograph not denoised keeps its picture)
  const MI = CelerisMicImg, AHEAD_PAGE = 3, AHEAD_SERVER = 24;            // pictures fetched ahead here / made ahead there
  const picU = stem => wp(`/api/project/micraw.png?job=${enc(job)}&stem=${enc(stem)}`);
  const dnSrc = () => (dz && dz.state() && dz.state().src) || '';      // the job whose picture it is (quick, then full)
  const dnU_ = stem => wp(`/api/project/micraw.png?job=${enc(job)}&stem=${enc(stem)}&denoised=1&src=${enc(dnSrc())}`);
  const swapPic = stem => {
    const want = dn && dnHas, im = new Image(); im.dataset.stem = stem;
    if (img && !!img._dn === want && img._stem === stem && (!want || img._src === dnSrc())) return;
    const src = dnSrc();
    im.onload = () => { if (!S || !S.mics[idx] || S.mics[idx].stem !== stem || want !== (dn && dnHas) || (want && src !== dnSrc())) return; img = im; img._dn = want; img._stem = stem; img._src = src; process(); draw(); };
    MI.show(im, want ? dnU_(stem) : picU(stem), 'review-swap');
  };
  const dz = window.CelerisDenoise ? CelerisDenoise.control({job, api, el: Q('#rv-dnz'),
    on: () => dn && !!(dz && dz.state() && dz.state().job),     // (the box's own rule: ticked here only with a Denoise job)
    onState: (st, d) => {
      Q('#rv-dnl').hidden = !d.show; Q('#rv-dn').checked = dn && !!(st && st.job);
      const z = Q('#rv-dnz'); if (z) z.title = d.text;
      const row = S && S.mics[idx];
      dnHas = d.has && !!row;
      if (row && img && img._stem === row.stem && (!!img._dn !== (dn && dnHas) || (img._dn && img._src !== dnSrc()))) swapPic(row.stem);
    }}) : null;
  const process = () => {                                   // the filtered, stretched micrograph (as picker.js)
    if (!img || !M) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const px = M.apix * M.bin, sigma = lp && !img._dn ? 0.1874 * lp / px : 0;           // Gaussian: half amplitude at lp
    // grey levels, flattening, invert: the shared display (web/micdisplay.js; the Levels / Flatten / Invert row)
    const r = CelerisMicDisplay.draw(baseC, img, {width: W, height: H, sigma, flatPx: CelerisMicDisplay.flatSigma(px, (S && S.diameter_a) || 0)});
    if (mdc) mdc.update(r);
  };
  const wrapBox = Q('#rv-wrap'), mainBox = Q('#rv-main');
  let keysSet = false;
  const fit = () => {
    if (!jpage || !jpage.classList.contains('rvmore')) {     // the workspace reaches the window's foot, whatever is above
      const top = (jpage || el).getBoundingClientRect().top;
      if (jpage) jpage.style.setProperty('--ws-h', `${Math.max(320, Math.floor(window.innerHeight - top))}px`);
    }
    if (!wrapBox.clientWidth || !wrapBox.clientHeight || !(img || M)) return;
    // the micrograph's width when it is as tall as the side-by-side layout lets it be (.rv-main's first column)
    const chrome = Q('.rv-view').clientHeight - wrapBox.clientHeight, ar = img ? img.naturalWidth / img.naturalHeight : M.shape[1] / M.shape[0];
    const ideal = `${Math.round((mainBox.clientHeight - chrome) * ar)}px`;
    if (mainBox.style.getPropertyValue('--rv-ideal') !== ideal) mainBox.style.setProperty('--rv-ideal', ideal);
    if (!img) return;
    if (!keysSet) {                                          // two columns of cards, with room to spare: the keys need not stay folded
      keysSet = true; const sd = Q('.rv-side');
      if (sd.clientWidth >= 36 * 16 && sd.clientHeight >= 640) Q('.rv-kcard').open = true;
    }
    const W = img.naturalWidth, H = img.naturalHeight;
    const [cw, ch] = fitBox(wrapBox.clientWidth, wrapBox.clientHeight, W, H), dpr = window.devicePixelRatio || 1;
    cv.style.width = `${cw}px`; cv.style.height = `${ch}px`;
    const pw = Math.round(cw * dpr), ph = Math.round(ch * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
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
  const ready = () => !!(img && M && view && img.dataset.stem === M.stem);    // the picture on the canvas is this micrograph's
  // the picks, on any canvas already transformed to image pixels at scale s: a bright line over a dark one, so they read
  // on dark and light areas alike; kind by shape as well as colour (circle, dashes, plus, cross)
  const paintPicks = (c, s) => {
    const dpr = window.devicePixelRatio || 1, u = dpr / s, r = rImg() * look.r, pc = PS.get().color, pc2 = PS.alt();
    const stroke = (col, mult = 1, dash = null) => col === 'dim' ? PS.dim(c, u, {mult: mult * 4 / 3}) : PS.stroke(c, u, {color: col, mult, dash});
    const ring = (pts, col, mult = 1, dash = null) => {
      if (!pts.length) return;
      c.beginPath();
      pts.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); c.moveTo(x + r, y); c.arc(x, y, r, 0, 2 * Math.PI); });
      stroke(col, mult, dash);
    };
    const kept = [], restored = [], below = [], removed = [], rejected = [];
    for (let i = 0; i < M.xy.length; i++) {
      const b = base(i);
      if (E.reject) { if (b && !E.off.has(i) || E.on.has(i)) rejected.push(M.xy[i]); continue; }
      if (E.on.has(i)) restored.push(M.xy[i]);
      else if (E.off.has(i)) removed.push(M.xy[i]);
      else if (b) kept.push(M.xy[i]);
      else if (showBelow && M.elig[i]) below.push(M.xy[i]);
    }
    ring(below, 'dim');
    ring(rejected, 'dim');
    ring(kept, pc);
    ring(restored, pc2, 1.3, [5, 3]);
    if (!E.reject) {
      ring(E.add, pc2, 1.3);
      if (E.add.length) {                                    // added by hand: a plus inside the circle
        const p = 4 * u; c.beginPath();
        E.add.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); c.moveTo(x - p, y); c.lineTo(x + p, y); c.moveTo(x, y - p); c.lineTo(x, y + p); });
        stroke(pc2);
      }
    }
    if (removed.length) {                                    // removed by hand: small crosses
      const a = rImg() * 0.3; c.beginPath();
      removed.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); c.moveTo(x - a, y - a); c.lineTo(x + a, y + a); c.moveTo(x + a, y - a); c.lineTo(x - a, y + a); });
      stroke(css('--bad'));
    }
    if (look.dots && kept.length) {
      const d = Math.max(PS.get().width, 1.5) * u; c.beginPath();
      kept.forEach(q => { const x = toImg(q[0]), y = toImg(q[1]); c.moveTo(x + d, y); c.arc(x, y, d, 0, 2 * Math.PI); });
      PS.fill(c, u);
    }
  };
  const drawLoupe = () => {
    const lc = Q('#rv-lpc');
    if (!loupe || !ptr || !ready()) { lc.style.display = 'none'; return; }
    const dpr = window.devicePixelRatio || 1, side = Math.round(Math.min(280, wrapBox.clientWidth * 0.42, wrapBox.clientHeight * 0.6));
    if (lc.width !== Math.round(side * dpr)) { lc.width = lc.height = Math.round(side * dpr); lc.style.width = lc.style.height = `${side}px`; }
    // on the side away from the pointer
    const wr = wrapBox.getBoundingClientRect(), left = ptr.x - wr.left > wr.width / 2;
    lc.style.left = left ? '8px' : ''; lc.style.right = left ? '' : '8px'; lc.style.display = 'block';
    const s = Math.max(scale(), Math.min(scale() * 3, lc.width / (6 * rImg()))), x = lc.getContext('2d');
    x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = '#000'; x.fillRect(0, 0, lc.width, lc.height);
    x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
    x.setTransform(s, 0, 0, s, lc.width / 2 - ptr.u * s, lc.height / 2 - ptr.v * s);
    x.drawImage(baseC, 0, 0);
    if (show && !hold) paintPicks(x, s);
  };
  const draw = () => {
    if (!ready()) return;                                     // a micrograph on its way: the last picture stays until its own arrives
    const s = scale(), dpr = window.devicePixelRatio || 1;
    Q('#rv-zoom').textContent = view.z > 1.01 ? `zoom ${view.z.toFixed(1)}×` : ''; Q('#rv-fit').hidden = !(view.z > 1.01);
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = '#111'; g.fillRect(0, 0, cv.width, cv.height);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.setTransform(s, 0, 0, s, -view.ox * s, -view.oy * s);
    g.drawImage(baseC, 0, 0);
    Q('#rv-rej').classList.toggle('on', !!E.reject);
    if (E.reject) { g.fillStyle = 'rgba(229,72,77,.16)'; g.fillRect(0, 0, view.W, view.H); }
    drawLoupe();
    if (!show || hold) return;
    paintPicks(g, s);
    const lw = PS.get().width * dpr / s, r = rImg() * look.r;
    if (hover && !brush && !box) { g.strokeStyle = '#fff'; g.lineWidth = lw * 2; g.beginPath(); g.arc(toImg(hover[0]), toImg(hover[1]), r * 1.12, 0, 2 * Math.PI); g.stroke(); }
    if (brush && brushAt) {
      g.strokeStyle = css('--bad'); g.lineWidth = lw * 1.5; g.setLineDash([6 / s, 4 / s]); g.beginPath();
      g.arc(brushAt[0], brushAt[1], brushR(), 0, 2 * Math.PI); g.stroke(); g.setLineDash([]);
      g.fillStyle = 'rgba(255,80,80,.10)'; g.fill();
    }
    if (box) {
      const [x0, y0] = box.a, [x1, y1] = box.b;
      g.strokeStyle = css('--bad'); g.lineWidth = lw * 1.5; g.setLineDash([6 / s, 4 / s]);
      g.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)); g.setLineDash([]);
      g.fillStyle = 'rgba(255,80,80,.10)'; g.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
    }
  };

  // ------------------------------------------------------------------ pointer: click to remove / restore / add, drag to pan, wheel to zoom
  const imgAt = ev => {
    const b = cv.getBoundingClientRect(), dpr = cv.width / b.width;
    return [view.ox + (ev.clientX - b.left) * dpr / scale(), view.oy + (ev.clientY - b.top) * dpr / scale()];
  };
  const hitAt = (u, v) => {                                 // the nearest pick / removed pick / grey candidate / added pick
    const r = rImg() * 0.8;
    let best = null, bd = r * r;
    const tryq = (kind, i, q) => { const d = (toImg(q[0]) - u) ** 2 + (toImg(q[1]) - v) ** 2; if (d < bd) { bd = d; best = [kind, i, q]; } };
    E.add.forEach((q, i) => tryq('add', i, q));
    for (let i = 0; i < M.xy.length; i++) {
      if (isKept(i) || E.off.has(i) || (showBelow && M.elig[i])) tryq('cand', i, M.xy[i]);
    }
    return best;
  };
  const snapshot = () => { undo.push(JSON.stringify(ser())); if (undo.length > 200) undo.shift(); };
  const ser = () => ({th: E.th, off: [...E.off], on: [...E.on], add: E.add, reject: E.reject, seen: E.seen});
  const des = e => ({th: e.th ?? null, off: new Set(e.off || []), on: new Set(e.on || []), add: (e.add || []).map(q => [q[0], q[1]]), reject: !!e.reject, seen: !!e.seen});
  const edited = () => {
    E.seen = true; dirty = true; Q('#rv-saved').textContent = 'saving…';
    clearTimeout(saveTimer); saveTimer = setTimeout(save, 350); refreshCounts(); draw();
  };
  const removeCand = i => { if (E.on.has(i)) E.on.delete(i); if (base(i)) E.off.add(i); };
  const restoreCand = i => { E.off.delete(i); if (!base(i)) E.on.add(i); };
  const onClick = (u, v) => {
    if (!editable()) return err('The review is finished: Reopen it to change the picks.');
    if (u < 0 || v < 0 || u > view.W || v > view.H) return;
    if (E.reject) return err('This micrograph is rejected: press X (or the button) to take it back first.');
    err('');
    const h = hitAt(u, v);
    snapshot();
    if (h && h[0] === 'add') E.add.splice(h[1], 1);
    else if (h && h[0] === 'cand') { if (isKept(h[1])) removeCand(h[1]); else restoreCand(h[1]); }
    else E.add.push([toA(u), toA(v)]);
    hover = null; edited();
  };
  const brushR = () => rImg() * brushD;
  const removeWhere = inside => {                           // every kept pick for which inside(image x, y): removed
    let n = 0;
    for (let i = 0; i < M.xy.length; i++) if (isKept(i) && inside(toImg(M.xy[i][0]), toImg(M.xy[i][1]))) { removeCand(i); n++; }
    const keep = E.add.filter(q => !inside(toImg(q[0]), toImg(q[1])));
    n += E.add.length - keep.length; E.add = keep;
    return n;
  };
  const eraseAt = (u, v) => { const R2 = brushR() ** 2; return removeWhere((x, y) => (x - u) ** 2 + (y - v) ** 2 < R2); };
  const setBrush = on => {
    brush = on; brushAt = null; Q('#rv-brush').classList.toggle('rv-on', brush);
    Q('#rv-brush').textContent = brush ? 'Eraser on (E)' : 'Eraser (E)'; draw();
  };
  let down = null;
  cv.addEventListener('pointerdown', ev => {
    if (!ready()) return; cv.setPointerCapture(ev.pointerId); cv.focus({preventScroll: true});
    if (ev.button === 0 && ev.shiftKey && !brush) {          // Shift-drag: a box whose picks are removed
      if (!editable()) return err('The review is finished: Reopen it to change the picks.');
      const p = imgAt(ev); box = {a: p, b: p}; draw(); return;
    }
    if (brush && ev.button === 0) {
      if (!editable()) return err('The review is finished: Reopen it to change the picks.');
      if (E.reject) return err('This micrograph is rejected: press X to take it back first.');
      snapshot(); brushing = true; brushAt = imgAt(ev); brushN = eraseAt(...brushAt); draw();
      return;
    }
    down = {x: ev.clientX, y: ev.clientY, ox: view.ox, oy: view.oy, moved: false};
  });
  cv.addEventListener('pointermove', ev => {
    if (!ready()) return;
    if (loupe) { const [u, v] = imgAt(ev); ptr = {x: ev.clientX, u, v}; if (!down && !box && !brush) { drawLoupe(); } }
    if (box) { box.b = imgAt(ev); draw(); return; }
    if (brush && !down) {
      brushAt = imgAt(ev);
      if (brushing) brushN += eraseAt(...brushAt);
      draw(); return;
    }
    if (down) {
      const dx = ev.clientX - down.x, dy = ev.clientY - down.y;
      if (Math.hypot(dx, dy) > 4) down.moved = true;
      if (down.moved && view.z > 1) {
        const b = cv.getBoundingClientRect(), k = cv.width / b.width / scale();
        view.ox = down.ox - dx * k; view.oy = down.oy - dy * k; clampView(); cv.classList.add('drag'); draw();
      }
      return;
    }
    const [u, v] = imgAt(ev), h = hitAt(u, v), q = h ? h[2] : null;
    if (q !== hover) { hover = q; cv.classList.toggle('hit', !!q); draw(); }
  });
  cv.addEventListener('pointerup', ev => {
    if (box) {
      const [x0, y0] = box.a, [x1, y1] = box.b; box = null;
      if (Math.abs(x1 - x0) > 2 && Math.abs(y1 - y0) > 2 && !E.reject) {
        snapshot();
        const n = removeWhere((x, y) => x >= Math.min(x0, x1) && x <= Math.max(x0, x1) && y >= Math.min(y0, y1) && y <= Math.max(y0, y1));
        if (n) edited(); else undo.pop();
      }
      draw(); return;
    }
    if (brushing) { brushing = false; if (brushN) edited(); else undo.pop(); brushN = 0; return; }
    if (!down) return;
    const moved = down.moved; down = null; cv.classList.remove('drag');
    if (!moved && ev.button === 0) onClick(...imgAt(ev));
  });
  cv.addEventListener('pointerleave', () => { ptr = null; drawLoupe(); if (hover || brushAt) { hover = null; if (!brushing) brushAt = null; draw(); } });
  cv.addEventListener('wheel', ev => {
    if (!ready()) return;
    ev.preventDefault();
    if (brush && ev.shiftKey) {
      brushD = Math.min(8, Math.max(0.5, brushD * (ev.deltaY < 0 ? 1.15 : 0.87)));
      Q('#rv-brs').value = brushD; ls('celeris-mp-brush', brushD.toFixed(2)); draw(); return;
    }
    const [u, v] = imgAt(ev), z = Math.min(8, Math.max(1, view.z * (ev.deltaY < 0 ? 1.25 : 0.8)));
    view.ox = u - (u - view.ox) * view.z / z; view.oy = v - (v - view.oy) * view.z / z; view.z = z; clampView(); draw();
  }, {passive: false});
  cv.addEventListener('contextmenu', ev => ev.preventDefault());
  // the window, the rail's fold, the panel, the tool bar wrapping: the micrograph refits to the box it has, once per frame
  let fitQueued = 0;
  const fitSoon = () => { if (!fitQueued) fitQueued = requestAnimationFrame(() => { fitQueued = 0; fit(); draw(); paintList(); renderHist(); }); };
  const onResize = fitSoon;
  window.addEventListener('resize', onResize);
  const ro = new ResizeObserver(fitSoon);
  ro.observe(wrapBox); ro.observe(mainBox); ro.observe(Q('#rv-list'));

  // ------------------------------------------------------------------ server
  const err = t => { Q('#rv-err').textContent = t || ''; };
  const setPos = n => { const r = S.mics[n - 1]; Q('#rv-pos').textContent = `${n} of ${S.mics.length}`; Q('#rv-stem').textContent = r.stem; Q('#rv-stem').title = r.stem; if (starH) starH.update(); };
  // stars (web/stars.js): ★ / S on the micrograph, the list's "★ Starred" filter, a ★ before starred names
  const starH = window.CelerisStars ? CelerisStars.attach({host: Q('#rv-wrap'), stem: () => S && S.mics[idx] ? S.mics[idx].stem : '', job, onChange: () => { shownList = ''; renderList(); }}) : null;
  let savesDone = Promise.resolve();
  const save = async () => {
    clearTimeout(saveTimer);
    if (!dirty || !M) return;
    dirty = false;
    const m = M, e = ser();
    // one request at a time, in order: a slow save landing after a later one would bring an undone edit back
    savesDone = savesDone.then(async () => {
      try {
        micNext.delete(m.stem);                             // (its answer fetched ahead is not this any more)
        const d = await api(BASE + '/edit', {job, stem: m.stem, edit: e});
        if (M === m && !dirty) Q('#rv-saved').textContent = 'saved';
        const row = S.mics.find(r => r.stem === d.stem); if (row) row.picks = d.picks;
      } catch (er) { dirty = true; Q('#rv-saved').textContent = 'not saved: ' + er.message; }
    });
    return savesDone;
  };
  const flushBeacon = () => {
    if (!dirty || !M) return;
    try { navigator.sendBeacon(wp(BASE + '/edit'), new Blob([JSON.stringify({job, stem: M.stem, edit: ser()})], {type: 'application/json'})); dirty = false; } catch (e) {}
  };
  // the next micrographs' picks (/mic) fetched ahead like their pictures: a step is one round trip less (0.2 s through
  // an 87 ms link); an answer is dropped when its micrograph's edits are saved or the threshold changes
  const micNext = new Map();
  const micGet = stem => api(`${BASE}/mic?job=${enc(job)}&stem=${enc(stem)}`);
  const micOf = async stem => {
    const p = micNext.get(stem); micNext.delete(stem);
    if (p) { try { return await p; } catch (e) { /* asked again below */ } }
    return micGet(stem);
  };
  const micAheadOf = i => {
    S.mics.slice(i + 1, i + 3).forEach(r => { if (!micNext.has(r.stem)) { const p = micGet(r.stem); p.catch(() => {}); micNext.set(r.stem, p); } });
    while (micNext.size > 4) micNext.delete(micNext.keys().next().value);
  };
  const loadState = async () => { S = await api(`${BASE}/state?job=${enc(job)}`); return S; };
  let loadSeq = 0;
  const open = async i => {
    if (!S || !S.mics.length) return;
    await save();
    if (dirty) return;          // the save failed ("not saved: …" is shown): stay, the edit lives only in this page
    idx = Math.max(0, Math.min(S.mics.length - 1, i));
    const row = S.mics[idx], seq = ++loadSeq;
    ls(key, row.stem);
    Q('#rv-nav').value = idx + 1;
    setPos(idx + 1);
    // the picture is asked for at once, beside its picks (it waited for /mic), through CelerisMicImg (web/micimg.js):
    // the one stepped past cancelled, the next ones fetched ahead, an error tried again; the two land in either order
    const im = new Image(); im.dataset.stem = row.stem;
    im.addEventListener('error', () => { if (seq === loadSeq) { img = null; view = null; g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height); } });
    const dst = dz && dz.state();                          // (a Denoise job with pictures: this one's, tried first)
    const rawU = picU(row.stem), dnU = dnU_(row.stem), useDn = dn && !!(dst && dst.shown), srcAsked = dnSrc();
    dnHas = false;
    let got = null;
    const land = () => {
      if (seq !== loadSeq || !got || !M || M.stem !== row.stem) return;
      img = got; img._dn = useDn && got.dataset.url === dnU; img._stem = row.stem; img._src = srcAsked; view = null; process(); fit(); draw();
      if (img._dn !== (dn && dnHas) || (img._dn && img._src !== dnSrc())) swapPic(row.stem);    // (the state came first: the other picture)
    };
    im.onload = () => { got = im; land(); };
    if (useDn) im.onerror = () => { im.onerror = null; MI.show(im, rawU, 'review'); };   // (this micrograph not denoised: itself)
    micNote(cv, job, row.stem, im, () => seq === loadSeq);
    MI.show(im, useDn ? dnU : rawU, 'review');
    const stems = S.mics.slice(idx + 1, idx + 1 + AHEAD_SERVER).map(r => r.stem);
    MI.ahead(stems.slice(0, AHEAD_PAGE).map(picU), 'review');            // the next ones here, the dashboard's cache
    if (idx > 0) stems.push(S.mics[idx - 1].stem);                      // further ahead (and the one before)
    MI.hint(wp(MI.hintUrl(job, stems)), 'review');
    const nxt = S.mics[idx + 1];
    if (dz) dz.update(row.stem, nxt ? nxt.stem : '');       // (its denoised picture? the running job: this one first)
    let m;
    try { m = await micOf(row.stem); } catch (e) { return err(e.message); }
    if (seq !== loadSeq) return;
    M = m; E = des(m.edit || {}); undo = []; hover = null; fitSoon();
    if (!E.seen && editable()) { E.seen = true; row.seen = true; dirty = true; save(); }   // looked at: seen
    land();
    micAheadOf(idx);
    if (img) draw();
    renderThr(); renderInfo(); renderList(true); renderKpi();
  };
  const refreshCounts = () => {
    if (!S || !M) return;
    const row = S.mics[idx];
    if (row && row.stem === M.stem) {
      const c = counts();
      row.picks = c.kept; row.reject = E.reject; row.seen = E.seen; row.th = E.th; row.edited = !!(E.off.size || E.on.size || E.add.length);
    }
    renderInfo(); renderKpi(); renderList(); renderNext(); renderHist();
  };

  // ------------------------------------------------------------------ thresholds: this micrograph's (saved with its edits), every micrograph's (server)
  const range = () => { const lo = S.score_lo, hi = S.score_hi; return [lo, hi > lo ? hi : lo + 1]; };
  const fmtT = t => t == null ? '–' : Math.abs(t) >= 10 ? t.toFixed(1) : t.toFixed(3);
  const setMicTh = t => {
    if (!editable() || !M) return;
    snapshot(); E.th = t; edited(); renderThr();
  };
  const setGlobal = async (t, clear = false) => {
    if (!editable()) return;
    await save(); err('');
    micNext.clear();
    try { S = await api(BASE + '/threshold', {job, threshold: t, clear}); } catch (e) { return err(e.message); }
    if (M && clear) E.th = null;
    renderThr(); renderList(); renderKpi(); renderInfo(); renderNext(); draw();
  };
  const renderThr = () => {
    if (!S || !M) return;
    const [lo, hi] = range(), step = ((hi - lo) / 500).toPrecision(2), ed = editable();
    for (const id of ['#rv-tm', '#rv-tg']) { const s = Q(id); s.min = lo; s.max = hi; s.step = step; s.disabled = !ed; }
    const t = thOf(), start = t ?? S.input_threshold ?? lo;
    if (!thDrag) { Q('#rv-tm').value = start; Q('#rv-tg').value = S.threshold ?? S.input_threshold ?? lo; }
    Q('#rv-tmv').textContent = fmtT(t);
    Q('#rv-tgv').textContent = S.threshold == null ? 'input' : fmtT(S.threshold);
    Q('#rv-tmn').innerHTML = E.th != null ? `Own threshold here (all: ${S.threshold == null ? "the input's picks" : fmtT(S.threshold)}) · <button class="rv-link" id="rv-tmx" ${ed ? '' : 'disabled'}>use every micrograph's</button> · <button class="rv-link" id="rv-tma" ${ed ? '' : 'disabled'}>use this one for all</button>`
      : (S.threshold == null ? `The input's own picks${S.input_threshold != null ? ` (its threshold ${fmtT(S.input_threshold)})` : ''}.` : '');
    const own = S.mics.filter(r => r.th != null).length;
    Q('#rv-tgn').innerHTML = (S.threshold == null ? `Every micrograph: the input's own picks (${S.source}) · ` : `Every micrograph without its own · <button class="rv-link" id="rv-tgx" ${ed ? '' : 'disabled'}>back to the input's picks</button> · `)
      + (own ? `${own} with their own · <button class="rv-link" id="rv-tgc" ${ed ? '' : 'disabled'}>clear them</button>` : 'none with their own');
    const b = (id, f) => { const x = Q(id); if (x) x.onclick = f; };
    b('#rv-tmx', () => setMicTh(null));
    b('#rv-tma', () => setGlobal(E.th, true));
    b('#rv-tgx', () => setGlobal(null));
    b('#rv-tgc', async () => { if (await ask(`Clear the own thresholds of ${own} micrographs (they take every micrograph's)?`)) setGlobal(S.threshold, true); });
    renderHist();
  };
  let thDrag = false, thPre = null;                         // while dragging: drawn live, saved on release
  Q('#rv-tm').oninput = e => { if (!thDrag) thPre = E.th; thDrag = true; E.th = +e.target.value; Q('#rv-tmv').textContent = fmtT(E.th); refreshCounts(); draw(); };
  Q('#rv-tm').onchange = e => { thDrag = false; E.th = thPre; setMicTh(+e.target.value); };
  Q('#rv-tg').oninput = e => { thDrag = true; Q('#rv-tgv').textContent = fmtT(+e.target.value); };
  Q('#rv-tg').onchange = e => { thDrag = false; setGlobal(+e.target.value); };
  const renderHist = () => {
    const c = Q('#rv-hist'); if (!c || !M || !S || !c.clientWidth) return;
    const dp = window.devicePixelRatio || 1, cw = Math.round(c.clientWidth * dp), chh = Math.round(c.clientHeight * dp);
    if (c.width !== cw || c.height !== chh) { c.width = cw; c.height = chh; }
    const x = c.getContext('2d'), W = c.width, H = c.height, [lo, hi] = range(), nb = 50, foot = 14 * dp;
    x.clearRect(0, 0, W, H); x.fillStyle = css('--well'); x.fillRect(0, 0, W, H);
    const hk = new Array(nb).fill(0), hn = new Array(nb).fill(0);
    for (let i = 0; i < M.xy.length; i++) {
      if (!M.elig[i] || M.score[i] == null) continue;
      const b = Math.min(nb - 1, Math.max(0, Math.floor((M.score[i] - lo) / (hi - lo) * nb)));
      (isKept(i) ? hk : hn)[b]++;
    }
    const mx = Math.max(1, ...hk.map((v, i) => v + hn[i]));
    for (let i = 0; i < nb; i++) {
      const a = (H - foot - 2) * hn[i] / mx, k = (H - foot - 2) * hk[i] / mx, X = i * W / nb + 1, w = W / nb - 2;
      x.fillStyle = css('--ink3'); x.globalAlpha = 0.55; x.fillRect(X, H - foot - a - k, w, a);
      x.fillStyle = css('--data'); x.globalAlpha = 0.9; x.fillRect(X, H - foot - k, w, k);
    }
    x.globalAlpha = 1;
    const t = thOf();
    if (t != null) { const X = (t - lo) / (hi - lo) * W; x.fillStyle = 'rgba(0,0,0,.45)'; x.fillRect(0, 0, Math.max(0, X), H - foot); x.fillStyle = '#fff'; x.fillRect(X - dp, 0, 2 * dp, H - foot); }
    x.fillStyle = css('--ink3'); x.font = `${11 * dp}px sans-serif`; x.textBaseline = 'bottom';
    x.fillText(fmtT(lo), 2, H); const tt = fmtT(hi); x.fillText(tt, W - x.measureText(tt).width - 2, H);
  };

  // ------------------------------------------------------------------ panels
  const renderInfo = () => {
    if (!M || !S) return;
    Q('#rv-ro').hidden = editable();
    const c = counts(), row = S.mics[idx] || {};
    Q('#rv-info').innerHTML = (E.reject ? '<span style="color:var(--bad)">rejected</span> · ' : '')
      + `<span style="color:var(--data)">${c.kept} kept</span> of ${row.input ?? '?'} picked`
      + (c.removed ? ` · <span style="color:var(--bad)">${c.removed} removed</span>` : '')
      + (c.restored + c.added ? ` · <span style="color:var(--you)">${c.restored + c.added} added / restored</span>` : '')
      + (M.defocus_a ? ` · defocus ${(M.defocus_a / 10000).toFixed(2)} µm` : '') + (M.ctf_fit_a ? ` · CTF fit ${M.ctf_fit_a.toFixed(1)} Å` : '');
    Q('#rv-info').title = Q('#rv-info').textContent;
    const rb = Q('#rv-reject');
    rb.textContent = E.reject ? 'Take back micrograph (X)' : 'Reject micrograph (X)';
    rb.classList.toggle('rv-on', E.reject); rb.disabled = !editable();
  };
  const renderKpi = () => {
    if (!S) return;
    const tot = S.mics.reduce((a, r) => a + (r.picks || 0), 0), seen = S.mics.filter(r => r.seen).length, rej = S.mics.filter(r => r.reject).length;
    Q('#rv-kpi').innerHTML = [[tot.toLocaleString(), `picks (input ${S.input_picks.toLocaleString()})`],
      [`${seen}<small style="font-size:12px;color:var(--ink3)"> / ${S.mics.length}</small>`, 'micrographs seen'], [rej, 'rejected']]
      .map(([v, c]) => `<div><div class="v">${v}</div><div class="c">${c}</div></div>`).join('');
    Q('#rv-diam').textContent = `⌀ ${Math.round(S.diameter_a)} Å · from ${S.source.slice(0, 3)}`;
    Q('#rv-pbar').style.width = `${S.mics.length ? 100 * seen / S.mics.length : 0}%`;
    Q('#rv-seen').textContent = `${seen.toLocaleString()} / ${S.mics.length.toLocaleString()} seen`;
    renderFin();
  };
  const renderNext = () => {
    if (!S) return;
    const left = S.mics.filter(r => !r.seen).length;
    let t;
    if (S.status === 'finished') t = `<b>Done.</b> Extract from this job (the header's next step), or <b>Reopen</b> it to change the picks (until a job has used it).`;
    else if (!S.mics.some(r => r.seen)) t = `<b>Go through the micrographs</b>: click a wrong pick to remove it, click a missed particle to add it, <kbd>?</kbd> for the keys.`;
    else if (left) t = `${left.toLocaleString()} not seen: <b>Enter</b> for the next. When the rest look like these, <b>Finish</b>.`;
    else t = 'Every micrograph seen: press <b>Finish review</b> to write the picks (then extract from this job).';
    Q('#rv-next').innerHTML = `<span>${t}</span>`;
  };
  const renderFin = () => {
    if (!S) return;
    const tot = S.mics.reduce((a, r) => a + (r.picks || 0), 0), rej = S.mics.filter(r => r.reject).length;
    // beside the progress, or in the controls' row while the panel is hidden: always on screen
    const f = Q(panel ? '#rv-fin' : '#rv-barfin');
    Q(panel ? '#rv-barfin' : '#rv-fin').innerHTML = '';
    if (S.status === 'finished') {
      f.innerHTML = `${panel ? `<div class="rv-note" style="margin:0 0 6px">Finished: <b style="color:var(--ink)">${S.picks.toLocaleString()}</b> picks on ${S.mics.length} micrographs (input ${S.input_picks.toLocaleString()}).</div>` : ''}
        <button id="rv-reopen" class="rv-sec" style="width:100%">Reopen to change the picks</button>`;
      Q('#rv-reopen').onclick = async () => {
        try { await api(BASE + '/reopen', {job}); } catch (e) { return err(e.message); }
        if (ctx.reload) ctx.reload();
      };
      return;
    }
    f.innerHTML = `<button id="rv-done" class="rv-run" title="${rej ? `${rej} micrograph${rej > 1 ? 's' : ''} rejected. ` : ''}Writes the picks of every micrograph (the thresholds and your edits) as this job's output; Extract reads it like a Pick job's. You can reopen it later.">✓ Finish review: ${tot.toLocaleString()} picks</button>`;
    Q('#rv-done').onclick = async () => {
      await save();
      const unseen = S.mics.filter(r => !r.seen).length;
      if (!await ask(`Finish the review with ${tot.toLocaleString()} picks on ${S.mics.length - rej} micrographs${rej ? ` (${rej} rejected)` : ''}?${unseen ? `\n${unseen} micrographs not seen get the threshold only.` : ''}`)) return;
      Q('#rv-done').disabled = true;
      try { await api(BASE + '/confirm', {job}); } catch (e) { Q('#rv-done').disabled = false; return err(e.message); }
      if (ctx.reload) ctx.reload();
    };
  };
  const chip = r => r.reject ? '<span class="rv-chip rej">✕</span>' : r.edited ? '<span class="rv-chip ed">edited</span>' : r.seen ? '<span class="rv-chip seen">✓</span>' : '';
  let rows = [], shownList = '';                            // the filter's rows; what the DOM holds (no redraw when unchanged)
  const paintList = () => {                                 // only the rows in view: a list of thousands costs as one of tens
    if (!S) return;
    const L = Q('#rv-list'), [a, b] = listWindow(L.scrollTop, LIST_ROW, L.clientHeight, rows.length);
    Q('#rv-lsp').style.height = `${rows.length * LIST_ROW}px`;
    const html = rows.slice(a, b).map(([r, i]) => `<div class="rv-row ${i === idx ? 'on' : ''}" data-i="${i}" title="${esc(r.stem)}${r.th != null ? ' · own threshold ' + fmtT(r.th) : ''}"><span class="n">${i + 1}</span><span class="chipc"><span class="st">${window.CelerisStars ? CelerisStars.mark(r.stem) : ''}${esc(r.stem)}</span>${chip(r)}</span><span class="k">${r.picks}</span><span class="n">${r.defocus_a ? (r.defocus_a / 1e4).toFixed(2) : '–'}</span><span class="n">${r.ctf_fit_a ? r.ctf_fit_a.toFixed(1) : '–'}</span></div>`).join('')
      || (rows.length ? '' : '<div class="rv-note">None.</div>');
    if (html !== shownList) { shownList = html; const box = Q('#rv-lrows'); box.style.top = `${a * LIST_ROW}px`; box.innerHTML = html; }
    else Q('#rv-lrows').style.top = `${a * LIST_ROW}px`;
  };
  const renderList = (follow = false) => {                  // follow: the shown micrograph brought into view
    if (!S) return;
    rows = filterRows(S.mics, filter);
    Q('#rv-lcount').textContent = `${rows.length.toLocaleString()}`;
    const L = Q('#rv-list');
    if (follow) { const k = rows.findIndex(x => x[1] === idx); if (k >= 0) L.scrollTop = listScrollTo(k, L.scrollTop, LIST_ROW, L.clientHeight); }
    paintList();
    Q('#rv-filt').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.f === filter));
  };
  let listQueued = 0;
  Q('#rv-list').addEventListener('scroll', () => { if (!listQueued) listQueued = requestAnimationFrame(() => { listQueued = 0; paintList(); }); }, {passive: true});
  Q('#rv-list').addEventListener('click', e => { const r = e.target.closest('.rv-row'); if (r && r.dataset.i != null) open(+r.dataset.i); });

  // ------------------------------------------------------------------ controls
  const nextUnseen = () => {
    const n = S.mics.length;
    for (let k = 1; k <= n; k++) { const j = (idx + k) % n; if (!S.mics[j].seen) return open(j); }
    if (idx + 1 < n) open(idx + 1);
  };
  const toggleReject = () => { if (!editable() || !M) return; snapshot(); E.reject = !E.reject; err(''); edited(); };
  Q('#rv-prev').onclick = () => open(idx - 1);
  Q('#rv-nextm').onclick = () => open(idx + 1);
  Q('#rv-unseen').onclick = nextUnseen;
  Q('#rv-reject').onclick = toggleReject;
  Q('#rv-nav').oninput = e => setPos(+e.target.value);
  Q('#rv-nav').onchange = e => open(+e.target.value - 1);
  Q('#rv-show').onchange = e => { show = e.target.checked; draw(); };
  const lookSliders = () => {
    Q('#rv-pr').value = look.r; Q('#rv-prv').textContent = `${Math.round(look.r * 100)}%`;
    Q('#rv-pd').checked = look.dots;
  };
  lookSliders();
  const lookOn = (id, k, get) => { Q(id).oninput = e => { look[k] = get(e.target); saveLook(); lookSliders(); draw(); }; };
  lookOn('#rv-pr', 'r', t => +t.value); lookOn('#rv-pd', 'dots', t => t.checked);
  PS.bind(el); PS.on(() => draw(), el);                     // colour, width, opacity, halo: the shared pick look
  const setLoupe = on => { loupe = on; ls('celeris-rv-loupe', on ? '1' : '0'); Q('#rv-loupeb').classList.toggle('rv-tgl', on); drawLoupe(); };
  Q('#rv-loupeb').onclick = () => setLoupe(!loupe);
  Q('#rv-loupeb').classList.toggle('rv-tgl', loupe);
  const wholeView = () => { if (view) { view.z = 1; view.ox = view.oy = 0; draw(); } };
  Q('#rv-fit').onclick = wholeView;
  const setPanel = on => {
    panel = on; ls('celeris-rv-panel', on ? '1' : '0'); mainBox.classList.toggle('nopanel', !on);
    Q('#rv-panel').classList.toggle('rv-tgl', on); renderFin(); fitSoon();
  };
  mainBox.classList.toggle('nopanel', !panel); Q('#rv-panel').classList.toggle('rv-tgl', panel);
  Q('#rv-panel').onclick = () => setPanel(!panel);
  const setHelp = on => Q('#rv-help').classList.toggle('on', on);
  Q('#rv-helpb').onclick = () => setHelp(!Q('#rv-help').classList.contains('on'));
  Q('#rv-help').onclick = () => setHelp(false);
  const onDocClick = e => { const d = Q('#rv-look'); if (d && d.open && !d.contains(e.target)) d.open = false; };
  document.addEventListener('click', onDocClick);
  // after a mouse click on a control the keys belong to the micrograph again (Enter on a focused Reject would take it back)
  el.addEventListener('click', e => { if (e.detail > 0 && e.target.closest('button, summary, input[type=checkbox]')) cv.focus({preventScroll: true}); });
  el.addEventListener('pointerup', e => { if (e.target.matches('input[type=range]')) setTimeout(() => cv.focus({preventScroll: true}), 0); });
  Q('#rv-brush').onclick = () => setBrush(!brush);
  mdc = CelerisMicDisplay.controls(Q('#rv-mdc'), () => { process(); draw(); });
  Q('#rv-brs').value = brushD;
  Q('#rv-brs').oninput = e => { brushD = +e.target.value; ls('celeris-mp-brush', brushD); draw(); };
  const lpText = () => { Q('#rv-lp').value = lp; Q('#rv-lpv').textContent = lp ? lp + ' Å' : 'off'; };
  lpText();
  Q('#rv-lp').oninput = e => { lp = +e.target.value; lpText(); ls('celeris-lowpass', lp); process(); draw(); };
  Q('#rv-dn').onchange = () => {
    dn = Q('#rv-dn').checked; ls('celeris-denoised', dn ? '1' : '0');
    const st = dz && dz.state();
    if (dn && st && !st.job) dz.start();                   // no Denoise job yet: this tick is the go-ahead for one
    else if (dn && dz) dz.poll();                           // (a job there: the CPU fallback asked for this one if it applies)
    if (S && S.mics[idx]) swapPic(S.mics[idx].stem);
  };
  Q('#rv-filt').querySelectorAll('button').forEach(b => b.onclick = () => { filter = b.dataset.f; Q('#rv-list').scrollTop = 0; renderList(true); });
  const undoOne = () => {
    if (!undo.length || !editable()) return;
    const seen = E.seen; E = des(JSON.parse(undo.pop())); E.seen = seen; edited(); renderThr();
  };
  const onKey = ev => {
    if (!check()) return;
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' && t.type !== 'range' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (ev.altKey || ev.metaKey || (ev.ctrlKey && ev.key.toLowerCase() !== 'z')) return;
    if (!el.offsetParent || !S || !M || document.querySelector('dialog[open]')) return;
    const k = ev.key, [lo, hi] = range(), d = (hi - lo) / 100;
    // a control reached with Tab keeps its own Enter / Space
    if ((k === 'Enter' || k === ' ') && t && t.matches && t.matches('button, summary')) return;
    if (k === ' ') { ev.preventDefault(); if (!hold) { hold = true; draw(); } return; }
    if (k === '?') { ev.preventDefault(); return setHelp(!Q('#rv-help').classList.contains('on')); }
    if (k === 'Escape' && Q('#rv-help').classList.contains('on')) return setHelp(false);
    const map = {
      ArrowLeft: () => open(idx - 1), ArrowRight: () => open(idx + 1), Enter: nextUnseen,
      x: toggleReject, h: () => { show = !show; Q('#rv-show').checked = show; draw(); },
      d: () => { if (!Q('#rv-dnl').hidden) { Q('#rv-dn').checked = !dn; Q('#rv-dn').onchange(); } },
      c: () => { showBelow = !showBelow; ls('celeris-rv-below', showBelow ? '1' : '0'); draw(); },
      e: () => setBrush(!brush), Escape: () => { if (brush) setBrush(false); }, p: () => setPanel(!panel), l: () => setLoupe(!loupe),
      '[': () => setMicTh(Math.max(lo, (thOf() ?? S.input_threshold ?? lo) - d)), ']': () => setMicTh(Math.min(hi, (thOf() ?? S.input_threshold ?? lo) + d)),
      '{': () => setGlobal(Math.max(lo, (S.threshold ?? S.input_threshold ?? lo) - d)), '}': () => setGlobal(Math.min(hi, (S.threshold ?? S.input_threshold ?? lo) + d)),
      u: undoOne, z: () => ev.ctrlKey && undoOne(), '0': wholeView,
      '+': () => { if (view) { view.z = Math.min(8, view.z * 1.25); clampView(); draw(); } }, '-': () => { if (view) { view.z = Math.max(1, view.z / 1.25); clampView(); draw(); } },
    };
    const fn = map[k] || map[k.toLowerCase()];
    if (!fn || (t && t.tagName === 'INPUT' && t.type === 'range' && k.startsWith('Arrow'))) return;
    ev.preventDefault(); fn();
  };
  const onKeyUp = ev => { if (ev.key === ' ' && hold) { hold = false; ev.preventDefault(); draw(); } };
  const onBlur = () => { if (hold) { hold = false; draw(); } };
  document.addEventListener('keydown', onKey);
  document.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);
  window.addEventListener('beforeunload', flushBeacon);
  const cleanup = () => {
    if (!alive) return;
    alive = false; flushBeacon();
    clearTimeout(saveTimer); clearInterval(watch);
    document.removeEventListener('keydown', onKey); window.removeEventListener('resize', onResize); window.removeEventListener('beforeunload', flushBeacon);
    document.removeEventListener('keyup', onKeyUp); window.removeEventListener('blur', onBlur); document.removeEventListener('click', onDocClick);
    ro.disconnect();
  };
  const check = () => { if (alive && !el.isConnected) cleanup(); return alive; };
  const watch = setInterval(check, 1000);

  (async () => {
    try { await loadState(); } catch (e) { el.innerHTML = `<div class="rv-err" style="padding:16px">${esc(e.message)}</div>`; return; }
    fit();
    if (!S.mics.length) { Q('#rv-next').textContent = 'The picking job has no micrographs.'; return; }
    Q('#rv-nav').max = S.mics.length;
    const last = ls(key), i = S.mics.findIndex(r => r.stem === last), first = S.mics.findIndex(r => !r.seen);
    renderNext(); renderKpi(); renderList();
    fit();
    await open(i >= 0 ? i : first >= 0 ? first : 0);
  })();
  return {dispose: cleanup};
}
window.CelerisReview = {mount, pure: {listWindow, listScrollTo, filterRows, fitBox, imgOfA, aOfImg, LIST_ROW}};
})();
