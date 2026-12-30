// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The page of a model report: Fit model into map (modelfit.py), Refine model in map (modelrefine.py) and Map vs model
// validation (modelval.py). A workspace for going through a model residue by residue
// (a workspace page): the job page starts with a compact wrapping header (.jpage.mrws) and the stage, which fills the window
// (nothing in it scrolls but the side panel); the classic job page follows below it (key numbers and inputs, Results,
// What it made, and what comes next, All figures / Log / Settings / Files with downloads / Made from): the page scrolls
// down to them, "Files, log, settings ↓" in the header and the line under the stage jump there:
//   left:  a bar with the most used display controls (model style, density style, threshold), the map and the model
//          as one 3D scene (modelview.js; modeloverlay.js where that cannot run), and under it a short per-residue strip
//          (Q / CC along the sequence, the chosen residue marked; click it: the view goes there) with Go to;
//   right: Numbers (the key numbers, graded, the warnings as one line each; a refinement: input → refined → change),
//          and below it tabs - Solutions (a fit's placements, Preview / Fit ticked), To check (the residues to look at,
//          by what is wrong with them; "got worse" against the input / earlier model; on a page that edits a click opens
//          the Edit tab on the residue with its fix to try first, and rows show what the edits fixed), Display (the viewer's other
//          controls, folded) and Plots (map vs model FSC, Ramachandran, B vs local resolution, the worst residues, the
//          chains, a comparison with an earlier model, files).
// Keys: ← → or [ ] residue, n p the next / previous residue to check, Esc whole view.
//   CelerisModelReport.mount(el, {job, file, api, theme, plotLayout, openViewer, getViewer, jobForm, drawFigure, interfaces, ligands})
(function () {
'use strict';
const STYLE = `
/* the job page as a workspace: a wrapping header, the stage to the window's foot (--ws-h, measured by fit), then the
   classic job page's parts below it (moved there by order: the page scrolls to them) */
.jpage.mrws { max-width: none; padding: 0 8px 6px; gap: 4px; }
.jpage.mrws > .jhead { order: -3; } .jpage.mrws > #stage { order: -2; } .jpage.mrws > .mr-below { order: -1; }
.jpage.mrws > :not(.jhead):not(#stage):not(.mr-below) { margin-top: 6px; }
.mr-below { display: flex; align-items: center; justify-content: center; gap: 10px; height: 22px; font-size: 12px; color: var(--ink3); }
.mr-below button { all: unset; cursor: pointer; color: var(--ink2); padding: 1px 8px; border-radius: 6px; }
.mr-below button:hover, .mr-below button:focus-visible { color: var(--ink); background: var(--well); }
.mr-dl { position: relative; } .mr-dl .menu-list { min-width: 300px; }
.mr-dl .menu-list a { display: block; padding: 7px 10px; border-radius: 6px; color: var(--ink); text-decoration: none; font-size: 13px; }
.mr-dl .menu-list a:hover, .mr-dl .menu-list a:focus-visible { background: var(--well); }
.mr-dl .menu-list a .why { display: block; color: var(--ink3); font-size: 11.5px; }
.jpage.mrws > .jhead { padding: 5px 2px 0; flex-wrap: wrap; gap: 6px 10px; }
.jpage.mrws > .jhead .ico.big { width: 24px; height: 24px; flex: none; }
.jpage.mrws > .jhead .title { flex: 1 1 26rem; min-width: 0; display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 12px; }
.jpage.mrws > .jhead h1 { font-size: 15px; margin: 0; white-space: nowrap; flex: none; }
.jpage.mrws > .jhead .sub { flex: 1 1 12rem; min-width: 0; flex-wrap: wrap; white-space: normal; margin: 0; }
.jpage.mrws > .jhead .sub > * { flex: none; }
.jpage.mrws > .jhead .acts { flex: 0 1 auto; flex-wrap: wrap; }
.jpage.mrws > .jhead .acts > button, .jpage.mrws > .jhead .acts .nextslot > button, .jpage.mrws > .jhead .menu summary { padding: 3px 9px; }
.jhead .sub .mr-imp { color: var(--ink); }
.jhead .sub .mr-imp .better { color: var(--good, #0ca30c); } .jhead .sub .mr-imp .worse { color: var(--serious, #ec835a); }
@container jp (max-width: 56rem) { .jpage.mrws > .jhead { flex-wrap: wrap; row-gap: 4px; } .jpage.mrws > .jhead .title { flex: 1 1 100%; min-width: 0; flex-wrap: wrap; row-gap: 2px; }
  .jpage.mrws > .jhead .sub { flex: 1 1 100%; flex-wrap: wrap; white-space: normal; overflow: visible; } .jpage.mrws > .jhead .sub > * { flex: 0 1 auto; min-width: 0; overflow-wrap: anywhere; } .jpage.mrws > .jhead .acts { margin-left: 0; flex: 1 1 100%; min-width: 0; flex-wrap: wrap; justify-content: flex-start; } }
#stage.mr-stage { height: var(--ws-h, auto); min-height: 0; }
/* focus mode (f, the view's Focus button): the view and the side panel alone in the window - no top bar, job list, job
   header, density bar or per-residue strip; the map level stays on the wheel / + - and shows over the view */
body.mr-focus > header.top { display: none; }
body.mr-focus .wrap { grid-template-columns: minmax(0, 1fr) !important; height: 100vh; }
body.mr-focus .wrap > :not(main) { display: none !important; }
body.mr-focus .wrap > main { padding-left: 0 !important; }
body.mr-focus .jpage.mrws > :not(#stage), body.mr-focus .mr-qbar, body.mr-focus .mr-strip { display: none !important; }
/* the editor's bar over the view's foot: only while a refinement runs or an edit waits for Accept / Reject (keys work) */
body.mr-focus .mr-edbar:not(.mz-open) { display: none; }
.mr-vtools { position: absolute; top: 8px; right: 8px; z-index: 5; display: flex; gap: 4px; }
:has(> .mr-vtools) .v3frl { top: 40px; }   /* the viewer's box / pixel note below Touchpad and Focus, not under them */
.mr-vtools button { font: 12px/1.3 var(--font); padding: 3px 9px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, .22); background: rgba(16, 20, 28, .74); color: #e8edf5; cursor: pointer; }
.mr-vtools button:hover, .mr-vtools button:focus-visible { border-color: rgba(255, 255, 255, .5); }
.mr-vtools button.on { background: var(--accent, #3ec6d9); border-color: transparent; color: #071014; }
.mr-ws { --mr-side: clamp(21rem, 30cqi, 36rem); height: 100%; min-height: 0; display: grid; gap: 8px;
  grid-template-columns: minmax(0, 1fr) var(--mr-side); grid-template-rows: minmax(0, 1fr); }
.mr-left { display: flex; flex-direction: column; gap: 6px; min-height: 0; min-width: 0; }
.mr-view { position: relative; flex: 1 1 0; min-height: 0; background: #000; border-radius: 10px; overflow: hidden; }
.mr-view > .v3 { height: 100%; --v3h: 100%; grid-template-columns: minmax(0, 1fr); border-radius: 0; }
.mr-view > .v3 > div:first-child { height: 100%; min-height: 0; }
.mr-view > .v3 > .ctl { display: none; }
.mr-view > .launch { height: 100%; display: flex; align-items: center; justify-content: center; }
/* the bar above the view: model style, density style, threshold */
.v3.mr-qbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; padding: 4px 8px; min-height: 34px; background: var(--surface);
  border: 1px solid var(--line); border-radius: 8px; font-size: 12px; color: var(--ink2); }
.v3.mr-qbar .seg { display: inline-flex; } .v3.mr-qbar .seg button { flex: none; padding: 3px 8px; font-size: 12px; }
.v3.mr-qbar .mrad { display: inline-flex; align-items: center; gap: 4px; margin-left: 6px; font-size: 12px; color: var(--ink2); white-space: nowrap; }
.v3.mr-qbar .mrad input { width: 52px; padding: 2px 4px; font-size: 12px; }
.v3.mr-qbar .mslab { margin-left: 6px; padding: 2px 9px; font-size: 12px; border-radius: 6px; border: 1px solid var(--line, #3a4150); background: transparent; color: var(--ink2); cursor: pointer; }
.v3.mr-qbar .mgo { display: inline-flex; align-items: center; gap: 4px; margin-left: 8px; }
.v3.mr-qbar .mgo input { width: 96px; padding: 2px 6px; font-size: 12px; }
.v3.mr-qbar .mgo button { padding: 2px 8px; font-size: 12px; border-radius: 6px; border: 1px solid var(--line, #3a4150); background: transparent; color: var(--ink2); cursor: pointer; white-space: nowrap; }
.v3.mr-qbar .mgo button:disabled { opacity: 0.45; cursor: default; }
.v3.mr-qbar .mgo button kbd { font-size: 10px; opacity: 0.7; margin-left: 4px; }
.v3.mr-qbar .mslab.on { background: var(--accent, #3ec6d9); border-color: var(--accent, #3ec6d9); color: #071014; }
.mr-qbar .mr-qg { display: inline-flex; align-items: center; gap: 6px; min-width: 0; max-width: 100%; flex-wrap: wrap; }
.mr-qbar .mr-qg .mgo { min-width: 0; max-width: 100%; flex-wrap: wrap; margin-left: 0; }
.mr-qbar .mr-qg .mgo input { min-width: 0; max-width: 100%; }
.mr-lvl { position: absolute; left: 10px; top: 34px; z-index: 5; padding: 3px 9px; border-radius: 6px; background: rgba(12,14,18,0.8); color: #e8e8e8;
  font-size: 12.5px; font-variant-numeric: tabular-nums; pointer-events: none; opacity: 0; transition: opacity .25s; }
.mr-lvl.on { opacity: 1; }
.mr-qbar .mr-qg > span.l { color: var(--ink3); }
.mr-qbar .v3one { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; flex: 1 1 100%; min-width: 0; max-width: none; }
.mr-qbar .v3one .mr-enc { font-size: 11.5px; color: var(--ink3); white-space: nowrap; flex: 1 1 0; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
/* the level's text keeps its width: a longer number wrapped the bar and moved the view down */
.mr-qbar .v3one .lvl { display: inline-block; min-width: 10ch; }
.mr-disp .mr-histbox { margin: 2px 0 8px; } .mr-disp .mr-histbox .v3hist { margin-top: 2px; }
.mr-disp .mr-histh { font-size: 12px; color: var(--ink2); }
.mr-qbar .v3one > label { margin: 0 !important; white-space: nowrap; color: var(--ink2); font-size: 12px; }
.mr-qbar .v3one .lvl { font-size: 13px !important; font-weight: 600; }
.mr-qbar .v3one input[type=range] { flex: 1 1 10rem; min-width: 6rem; max-width: 28rem; width: auto !important; }
.mr-qbar .v3one .row { margin: 0 !important; flex-wrap: nowrap !important; gap: 3px !important; }
.mr-qbar .v3one .row button { padding: 2px 6px; font-size: 11.5px; }
/* the per-residue strip under the view */
.mr-strip { container: mrstrip / inline-size; flex: none; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 4px 8px 2px; }
.mr-sh { display: flex; flex-wrap: nowrap; align-items: center; gap: 4px 10px; font-size: 12px; color: var(--ink2); min-height: 26px; }
.mr-sh > * { flex: none; }
.mr-sh > b { color: var(--ink); font-weight: 600; font-size: 12.5px; }
.mr-sh .seg { display: inline-flex; } .mr-sh .seg button { flex: none; padding: 2px 8px; font-size: 11.5px; }
.mr-sh select { font-size: 12px; max-width: 9rem; }
.mr-sh > .mr-cur { color: var(--ink); font-variant-numeric: tabular-nums; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1 1 0; }
.mr-go { display: inline-flex; align-items: center; gap: 4px; margin-left: auto; }
.mr-go input { width: 5rem; font-size: 12px; }
.mr-go button { padding: 2px 8px; font-size: 12px; }
@container mrstrip (max-width: 50rem) { .mr-sh { flex-wrap: wrap; } .mr-sh > .mr-cur { flex: 1 1 100%; order: 9; } .mr-go { margin-left: 0; } }
.mr-splot { height: clamp(104px, 12vh, 176px); }
/* the side panel: Numbers, then the tabs */
.mr-side { container: mrside / inline-size; display: flex; flex-direction: column; min-height: 0; min-width: 0; gap: 6px; }
.mr-num { flex: 0 1 auto; min-height: 0; max-height: var(--mr-numh, 38%); display: flex; flex-direction: column; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; }
.mr-num.fold { flex: none; }
.mr-num > header { display: flex; align-items: center; gap: 8px; padding: 6px 10px; border-bottom: 1px solid var(--line); flex: none; flex-wrap: wrap; row-gap: 4px; }
.mr-num.fold > header { border-bottom: 0; }
.mr-num > header button.mr-fh { all: unset; cursor: pointer; font-weight: 600; font-size: 13px; color: var(--ink); display: inline-flex; gap: 6px; align-items: center; }
.mr-num > header button.mr-fh::before { content: "▾"; color: var(--ink3); font-size: 11px; }
.mr-num.fold > header button.mr-fh::before { content: "▸"; }
.mr-num > header .muted { font-size: 11.5px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1 1 8rem; }
.mr-num > header .mr-xp { font-size: 11.5px; padding: 1px 7px; flex: none; }
.mr-numb { overflow-y: auto; padding: 6px 10px 8px; min-height: 0; }
.mr-num.fold > .mr-numb { display: none; }
/* the line between Numbers and the tabs: drag it to share the height (celeris-mr-numh, remembered); the share is the
   same for every tab, so the tab row does not move when another tab opens (it moved 267 px with Display) */
.mr-split { flex: none; height: 7px; margin: -4px 0 -3px; cursor: row-resize; touch-action: none; border-radius: 3px; position: relative; z-index: 2; }
.mr-split::after { content: ""; position: absolute; left: 45%; right: 45%; top: 2px; height: 3px; border-radius: 2px; background: var(--line); }
.mr-split:hover::after, .mr-split:focus-visible::after, .mr-split.dragging::after { background: var(--data); left: 35%; right: 35%; }
.mr-num.fold + .mr-split { display: none; }
.mr-sum { font-size: 12.5px; line-height: 1.45; margin: 0 0 6px; color: var(--ink); }
.mr-task { display: block; font-weight: 600; font-size: 13px; margin-bottom: 3px; }
.mr-task a { color: var(--data); }
.mr-wl { display: block; width: 100%; text-align: left; border: 0; background: transparent; padding: 1px 0; margin: 0; color: var(--serious, #ec835a); font-size: 12px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: pointer; }
.mr-wl.open { white-space: normal; }
.mr-kg { display: grid; grid-template-columns: minmax(0, 1fr); gap: 0 14px; }
@container mrside (min-width: 26rem) { .mr-kg { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.mr-kg h5 { grid-column: 1 / -1; margin: 6px 0 2px; font-size: 11.5px; font-weight: 600; color: var(--ink3); }
.mr-kc { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 8px; align-items: baseline; padding: 3px 0; border-bottom: 1px solid var(--line); font-size: 12.5px; }
.mr-kc.w { grid-column: 1 / -1; }
.mr-kc .l { color: var(--ink2); min-width: 0; }
.mr-kc .v { font-weight: 600; text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.mr-kc .s { grid-column: 1 / -1; color: var(--ink3); font-size: 11px; line-height: 1.35; }
.mr-kc .h { grid-column: 1 / -1; color: var(--ink3); font-size: 11px; line-height: 1.35; display: none; }
.mr-num.explain .mr-kc .h, .mr-num.explain .mr-ct .h { display: block; }
.mr-ct { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.mr-ct th { font-weight: 500; color: var(--ink3); text-align: right; padding: 2px 4px; border-bottom: 1px solid var(--line); white-space: nowrap; font-size: 11.5px; }
.mr-ct th:first-child, .mr-ct td:first-child { text-align: left; padding-left: 0; }
.mr-ct td { text-align: right; padding: 2px 4px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.mr-ct td:first-child { color: var(--ink2); white-space: normal; }
.mr-ct td.b { font-weight: 600; }
.mr-ct tr.sec td { color: var(--ink3); font-weight: 600; font-size: 11.5px; padding-top: 7px; border-bottom: 0; }
/* the edited model's column (live numbers of the Edit tab's worker, modelstats.py); a number it does not measure says "job" */
.mr-ct th.ed, .mr-ct td.ed { background: rgba(57,135,229,0.10); }
.mr-ct .mr-job { color: var(--ink3); font-weight: 400; font-size: 11px; font-style: italic; }
.mr-ct td.stale { opacity: 0.6; }
.mr-ed { color: var(--data, #3987e5); font-weight: 600; }
.mr-ct .h { display: none; color: var(--ink3); font-size: 11px; font-weight: 400; white-space: normal; }
#mrnum .g-warn, #mrnum .g-bad { cursor: pointer; text-decoration: underline dotted; text-underline-offset: 3px; }
.v3.mr-qbar .mr-mk .mslab { margin-left: 0; } .v3.mr-qbar .mr-mk .mslab kbd { font-size: 10px; opacity: 0.6; margin-left: 4px; }
.mr-tabs { display: flex; gap: 2px; flex: none; border-bottom: 1px solid var(--line); }
.mr-tabs button { flex: 1 1 0; min-width: 0; padding: 5px 6px; border: 0; border-bottom: 2px solid transparent; border-radius: 6px 6px 0 0; background: transparent;
  color: var(--ink2); font-size: 12.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mr-tabs button.on { color: var(--ink); border-bottom-color: var(--data); background: var(--surface); }
.mr-tabs button .n { color: var(--ink3); font-size: 11.5px; margin-left: 3px; }
.mr-pane { flex: 1 1 0; min-height: 9rem; overflow-y: auto; display: none; flex-direction: column; gap: 10px; padding: 2px 2px 8px; }
.mr-pane.on { display: flex; }
.mr-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }
.mr-card > h4 { margin: 0 0 6px; font-size: 12.5px; font-weight: 600; color: var(--ink); }
.mr-card > h4 .muted { font-weight: 400; font-size: 11.5px; }
/* To check */
.mr-filt { display: flex; flex-wrap: wrap; gap: 4px; }
.mr-filt button { padding: 3px 9px; font-size: 12px; border-radius: 14px; }
.mr-filt button.on { background: var(--data-dim, rgba(57,135,229,.18)); border-color: var(--data); color: var(--ink); }
/* the list scrolls on its own (the filters stay above it); with overflow hidden it was cut at the pane's foot */
.mr-bad { display: flex; flex-direction: column; border: 1px solid var(--line); border-radius: 8px; overflow-y: auto; overscroll-behavior: contain; min-height: 6rem; }
.mr-bad > button { flex: none; }
.mr-bad button { display: grid; grid-template-columns: minmax(5.5rem, auto) minmax(0, 1fr) auto; gap: 8px; align-items: baseline; width: 100%; padding: 5px 9px; border: 0;
  border-bottom: 1px solid var(--line); border-radius: 0; background: transparent; color: var(--ink); font-size: 13px; text-align: left; cursor: pointer; }
.mr-bad button:last-child { border-bottom: 0; }
.mr-bad button:hover { background: var(--well); }
.mr-bad button.on { background: var(--data-dim, rgba(57,135,229,.18)); box-shadow: inset 3px 0 0 var(--data); }
.mr-bad button b { font-weight: 600; white-space: nowrap; }
.mr-bad button span { color: var(--ink2); font-size: 12px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mr-bad button i { font-style: normal; color: var(--ink3); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.mr-bad button .mr-st { font-style: normal; font-size: 10.5px; font-weight: 600; border: 1px solid currentColor; border-radius: 8px; padding: 0 5px; margin-left: 6px; }
.mr-bad button.fixed b, .mr-bad button.fixed span { color: var(--ink3); } .mr-bad button.fixed .mr-st { color: var(--good, #0ca30c); }
.mr-bad button.new .mr-st { color: var(--serious, #ec835a); }
/* the whole model's numbers outside their range, above the residues */
.mr-mi { display: flex; flex-direction: column; gap: 2px; padding: 6px 9px; border-bottom: 1px solid var(--line); box-shadow: inset 3px 0 0 var(--serious, #ec835a); font-size: 12px; color: var(--ink2); flex: none; }
.mr-mi b { color: var(--ink); font-weight: 600; font-size: 13px; }
.mr-mi .fx { color: var(--ink); }
.mr-mi .rs { display: flex; flex-wrap: wrap; gap: 2px 8px; }
.mr-mi .rs a { cursor: pointer; color: var(--data); text-decoration: underline; white-space: nowrap; }
.mr-keys { font-size: 11.5px; color: var(--ink3); line-height: 1.5; }
.mr-keys kbd { font: inherit; font-size: 10.5px; border: 1px solid var(--line); border-radius: 3px; padding: 0 3px; }
/* Display: the viewer's controls, grouped and folded */
.v3.mr-disp { display: block; background: transparent; }
.mr-disp .ctl { max-height: none !important; overflow: visible !important; border: 0 !important; background: transparent !important; padding: 0 !important; gap: 8px !important; }
.mr-disp details.mr-fs { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; }
.mr-disp details.mr-fs > summary { cursor: pointer; font-size: 12.5px; font-weight: 600; color: var(--ink); }
.mr-disp details.mr-fs[open] > summary { margin-bottom: 8px; }
.mr-disp details.mr-fs > div { display: flex; flex-direction: column; gap: 8px; }
.mvp-r { display: grid; grid-template-columns: 84px minmax(0, 1fr) 46px; gap: 6px; align-items: center; font-size: 12px; color: var(--ink2); }
.mvp-r > :last-child { text-align: right; font-variant-numeric: tabular-nums; }
.mvp-r[hidden], .mvp-sw[hidden] { display: none; }
.mvp-r2 { display: grid; grid-template-columns: 84px minmax(0, 1fr); gap: 6px; align-items: center; font-size: 12px; color: var(--ink2); }
.v3 .ctl .mvp-r label, .v3 .ctl .mvp-r2 label { margin: 0; }
.mvp-tog { display: flex; flex-wrap: wrap; gap: 4px 12px; }
.mvp-tog label { display: inline-flex !important; align-items: center; gap: 4px; margin: 0 !important; }
.mvp-sw { font-size: 11.5px; color: var(--warning, #fab219); line-height: 1.4; }
.mr-ramp { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 11.5px; }
.mr-ramp i { display: inline-block; width: 90px; height: 9px; border-radius: 5px; }
/* tables, plots, the rest */
.mr-ws .g-good, .mrl .g-good { color: var(--good, #0ca30c); } .mr-ws .g-warn, .mrl .g-warn { color: var(--warning, #fab219); } .mr-ws .g-bad, .mrl .g-bad { color: var(--serious, #ec835a); }
.mr-ws .better { color: var(--good, #0ca30c); } .mr-ws .worse { color: var(--serious, #ec835a); } .mr-ws .same { color: var(--ink3); }
.mr-t { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.mr-t th { text-align: right; font-weight: 500; color: var(--ink3); padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.mr-t th:first-child, .mr-t td:first-child, .mr-t td.l { text-align: left; }
.mr-t td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.mr-t td.l { white-space: normal; }
.mr-t tr.c { cursor: pointer; } .mr-t tr.c:hover td { background: var(--well); } .mr-t tr.on td { background: var(--data-dim, rgba(57,135,229,.18)); }
.mr-tw { max-height: 300px; overflow: auto; }
/* the light first screen (lightScreen): the numbers, To check and the files; the map, the 3D view and the editor on a click */
#stage.mr-lstage { height: auto; min-height: 0; }
.mrl { display: flex; flex-direction: column; gap: 10px; padding: 4px 2px 8px; }
.mrl-open { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.mrl-open .muted { font-size: 12.5px; }
.mrl-open button.mrl-hi { box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent, #3ec6d9) 45%, transparent); }
.mrl-note { flex: 1 1 100%; margin: 0; color: var(--ink2); font-size: 12.5px; line-height: 1.45; }
.mrl-imp { margin: 0; font-size: 13px; color: var(--ink2); }
.mrl-warn { margin: 0; font-size: 12.5px; color: var(--serious, #ec835a); }
.mrl-ks { display: grid; grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr)); gap: 6px; }
.mrl-k { display: flex; flex-direction: column; gap: 1px; padding: 7px 10px; border: 1px solid var(--line, #2a3140); border-radius: 8px; background: var(--panel, transparent); min-width: 0; }
.mrl-k .l { font-size: 11.5px; color: var(--ink3); } .mrl-k .v { font-size: 17px; font-weight: 600; font-variant-numeric: tabular-nums; } .mrl-k .s { font-size: 11.5px; color: var(--ink3); }
.mrl-cols { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 10px; align-items: start; }
.mrl-card { border: 1px solid var(--line, #2a3140); border-radius: 8px; padding: 8px 10px; min-width: 0; }
.mrl-card h4 { margin: 0 0 6px; font-size: 13px; }
.mrl-card .mr-tw { max-height: 320px; overflow: auto; }
.mrl-dl { display: flex; flex-direction: column; gap: 2px; }
.mrl-dl a { display: block; padding: 4px 6px; border-radius: 6px; color: var(--ink); text-decoration: none; font-size: 13px; }
.mrl-dl a:hover, .mrl-dl a:focus-visible { background: var(--well); }
.mrl-dl a .why { display: block; color: var(--ink3); font-size: 11.5px; overflow-wrap: anywhere; }
.mrl-all summary { cursor: pointer; font-size: 13px; color: var(--ink2); }
@container jp (max-width: 46rem) { .mrl-cols { grid-template-columns: minmax(0, 1fr); } }
.mr-exopen { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; padding: 8px 10px 6px; border-bottom: 1px solid var(--line, #2a3140); }
.mr-exopen .muted { font-size: 12px; }
.mr-plot { height: 260px; } .mr-plot.sq { height: auto; aspect-ratio: 1 / 1; max-height: 420px; }
.mr-fig img { width: 100%; }
.mr-files { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.mr-files a { font-size: 12.5px; }
.mr-cmd { font: 11.5px var(--mono, monospace); background: var(--well); padding: 6px 8px; border-radius: 6px; word-break: break-all; margin-top: 8px; color: var(--ink2); }
.mr-note { color: var(--ink3); font-size: 12px; line-height: 1.45; margin: 6px 0 0; }
.mr-h4 { font-size: 12.5px; font-weight: 600; margin: 10px 0 4px; color: var(--ink); }
.mr-sols input { margin: 0; }
/* narrow pages: one column, the page scrolls (viewer, strip, side panel) */
@container jp (max-width: 56rem) {
  #stage.mr-stage { height: auto; }
  .mr-ws { grid-template-columns: minmax(0, 1fr); grid-template-rows: auto; height: auto; }
  .mr-view { flex: none; height: clamp(300px, 58vh, 620px); }
  .mr-num { max-height: none; }
  .mr-split { display: none; }
  .mr-pane { flex: none; max-height: 72vh; }
  .mr-go { margin-left: 0; }
  .mr-qbar .mr-qg { flex: 1 1 100%; }
  .v3.mr-qbar .mrad { margin-left: 0; max-width: 100%; min-width: 0; flex-wrap: wrap; }
  .v3.mr-qbar .seg { max-width: 100%; flex-wrap: wrap; }
}
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const isNum = v => typeof v === 'number' && isFinite(v);
// 'k of n' when both counts are in the report (reports written before a count existed showed 'undefined of undefined')
const ofN = (k, n) => isNum(k) && isNum(n) ? `${k.toLocaleString()} of ${n.toLocaleString()}` : '';
const num = (v, d = 2) => isNum(v) ? v.toFixed(d) : '–';
// a refinement's morph stage (modelrefine summary `morph`, morphfit.py): the test, what moved, per chain the CC at the
// morph resolution before → morphed → refined
function morphHtml(M) {
  if (!M) return '';
  const T = M.test || {}, r = num(M.resolution_a, 1);
  const test = `test at ${r} Å: ${T.displaced ?? '–'} of ${T.residues ?? '–'} residues (${num(100 * (T.share || 0), 1)} %) displaced by > 2 Å`;
  if (!M.ran) return `<p class="mr-note"><b>Morph</b>: not run (${esc(M.reason || 'off')}); ${test}.</p>`;
  if (M.undone) return `<p class="mr-note"><b>Morph</b>: undone - the model's local correlation with the map fell; ${test}.</p>`;
  const rig = (M.rigid || []).map(s => `${esc(s.set)}: ${s.kept} moved${s.pieces_undone ? ` (${s.pieces_undone} pieces undone)` : ''}`).join(' · ');
  const fl = M.field || [], last = fl[fl.length - 1];
  const ch = (M.chains || []).slice().sort((a, b) => (a.cc_before ?? 9) - (b.cc_before ?? 9));
  const row = c => `<tr><td>${esc(c.chain)}</td><td>${c.residues}</td><td>${num(c.cc_before)}</td><td>${num(c.cc_morph)}</td><td class="b">${num(c.cc_refined)}</td><td>${num(c.rms_shift_a, 1)}</td><td>${c.moved_over_3a ?? '–'}</td></tr>`;
  const head = `<thead><tr><th>chain</th><th>residues</th><th title="CC at the morph resolution, the model as it came (after geometry alone)">before</th><th title="after the morph">morphed</th><th title="after the refinement">refined</th><th title="rms shift of its residues in the morph (Å)">shift</th><th>> 3 Å</th></tr></thead>`;
  return `<h5 class="mr-h4">Morph</h5>
    <p class="mr-note">${M.moved_over_3a} of ${M.residues} residues moved > 3 Å (rms ${num(M.rms_a, 2)} Å, at most ${num(M.max_a, 1)} Å) at ${r} Å in ${num(M.seconds, 1)} s; ${test}.
      ${rig ? `Rigid bodies: ${rig}.` : ''} ${last ? `Shift field: ${fl.length} cycle${fl.length === 1 ? '' : 's'}, last rms ${num(last.rms_a, 2)} Å.` : ''}</p>
    ${ch.length ? `<table class="mr-ct">${head}<tbody>${ch.slice(0, 10).map(row).join('')}</tbody></table>
      ${ch.length > 10 ? `<details class="mr-note"><summary>All ${ch.length} chains</summary><table class="mr-ct">${head}<tbody>${ch.map(row).join('')}</tbody></table></details>` : ''}` : ''}`;
}
const pct = (v, d = 1) => isNum(v) ? (100 * v).toFixed(d) + ' %' : '–';
// side chains built where the density supports them (modelrefine summary `side_chains`, sidechains.py; the residues from
// side_chains.json) and the truncation (summary `truncation`)
function sideChainsHtml(C, T, rows, link) {
  if (!C && !T) return '';
  let out = '';
  if (C) {
    const rs = Object.entries(C.reasons || {}).map(([k, v]) => `${esc(k)} ${v}`).join(' · ');
    const kind = Object.entries(C.kinds || {}).map(([k, v]) => `${v} ${k === 'cb' ? 'to CB' : k === 'ca' ? 'to CA' : k === 'unk' ? 'UNK' : 'partial'}`).join(', ');
    out += `<h5 class="mr-h4">Side chains</h5>
      <p class="mr-note">${C.candidates} truncated residue${C.candidates === 1 ? '' : 's'}${kind ? ` (${kind})` : ''}: <b>${C.built} built</b>, ${C.kept_truncated} kept truncated (the density test failed), ${C.not_buildable} not buildable.
      Built against ${C.held_out ? `half map ${C.work_half}, tested on ${esc(C.test)}` : `the map and tested on ${esc(C.test)} (in-sample)`};
      residue Q of these residues ${num(C.q_before)} → ${num(C.q_after)}${isNum(C.q_side_built) ? `, side-chain Q of the built ${num(C.q_side_built)}` : ''}${C.named_by_sequence ? `; ${C.named_by_sequence} named by the sequence` : ''}.
      ${rs ? `Kept truncated or not built: ${rs}.` : ''} ${link || ''}</p>`;
    if (rows && rows.length) {
      const order = {built: 0, 'kept truncated': 1, 'not built': 2};
      const rr = rows.slice().sort((a, b) => (order[a.status] - order[b.status]) || String(a.chain).localeCompare(String(b.chain)) || (parseInt(a.num) - parseInt(b.num)));
      const row = x => `<tr title="${esc(x.reason || '')}"><td>${esc(x.chain)}:${esc(x.num)}</td><td>${esc(x.residue)}${x.residue !== x.name ? ` <span class="muted">(${esc(x.name)})</span>` : ''}</td><td class="${x.status === 'built' ? 'g-good' : ''}">${esc(x.status)}</td><td>${num(x.q_side)}</td><td>${num(x.q_expected)}</td><td>${num(x.density_ratio)}</td><td>${num(x.density_z, 1)}</td><td>${num(x.q_before)}</td><td class="b">${num(x.q_after)}</td></tr>`;
      const head = `<thead><tr><th>residue</th><th>name</th><th>side chain</th><th title="side-chain Q-score in the test map">Q side</th><th title="the Q expected at the local resolution">Q exp.</th><th title="density along the side chain / over the backbone">dens. / bb</th><th title="density along the side chain / the solvent's standard deviation">σ</th><th title="residue Q before (as truncated), full map">Q before</th><th title="residue Q after, full map">Q after</th></tr></thead>`;
      out += `<details class="mr-note"><summary>Every truncated residue (${rows.length}${rows.length > 600 ? ': the first 600 here, all in side_chains.csv' : ''})</summary><table class="mr-ct">${head}<tbody>${rr.slice(0, 600).map(row).join('')}</tbody></table></details>`;
    }
  }
  if (T && T.level) out += `<p class="mr-note"><b>Truncated</b> to ${esc(String(T.level).toUpperCase())}: ${T.residues ?? '–'} of ${T.protein_residues ?? '–'} amino acids${T.limit_a ? ` (local resolution coarser than ${num(T.limit_a, 1)} Å)` : ''}, ${(T.atoms_before || 0).toLocaleString()} → ${(T.atoms_after || 0).toLocaleString()} atoms; the whole model is in fitted_untruncated.cif.</p>`;
  return out;
}
// low-density stretches (lowdensity.py: backbone density under 0.2 of the model's median above solvent, runs of >= 5
// residues): one row per stretch, click = its first residue in the view; chains flagged as possibly misplaced above
function lowDensityCard(LD, R) {
  const runs = LD.stretches || [], mis = (LD.chains || []).filter(c => c.flagged);
  const first = r_ => { for (let i = 0; i < (R.key || []).length; i++) if (String(R.chain[i]) === String(r_.chain) && parseInt(R.num[i]) === r_.first) return i; return -1; };
  const hasP = runs.some(r_ => r_.plddt != null);
  const head = `<thead><tr><th>chain</th><th>residues</th><th>n</th><th class="l">where</th><th title="mean backbone density over the model's median, both above the solvent level">density</th><th>Q</th>${hasP ? '<th title="mean pLDDT of the predicted model">pLDDT</th>' : ''}<th title="residues in a helix or strand">H / S</th></tr></thead>`;
  const row = r_ => { const i = first(r_);
    return `<tr class="${i >= 0 ? 'c' : ''}"${i >= 0 ? ` data-r="${i}"` : ''}><td>${esc(r_.chain)}</td><td>${r_.first}-${r_.last}</td><td>${r_.residues}</td><td class="l">${esc(r_.kind)}</td><td>${num(r_.dens_rel, 2)}</td><td>${num(r_.q, 2)}</td>${hasP ? `<td>${num(r_.plddt, 0)}</td>` : ''}<td>${r_.helix_strand ?? '–'}</td></tr>`; };
  const S_ = LD.summary || {};
  return `<div class="mr-card"><h4>Low-density stretches <span class="muted">${S_.low_density_residues ?? 0} residues in ${runs.length} stretch${runs.length === 1 ? '' : 'es'} · listed, nothing removed</span></h4>
    ${mis.length ? `<p class="mr-note g-bad">Possibly misplaced: chain${mis.length === 1 ? '' : 's'} ${mis.map(c => `${esc(c.chain)} (${pct(c.share, 0)})`).join(', ')} - a quarter or more of the residues lie in low-density stretches. Parts of the model may sit outside their density, or not be in this map.</p>` : ''}
    ${runs.length ? `<div class="mr-tw"><table class="mr-t">${head}<tbody>${runs.slice(0, 400).map(row).join('')}</tbody></table></div>` : '<p class="mr-note">none</p>'}
    <p class="mr-note">Backbone density under a fifth of the model's median (above the solvent level) over at least five residues. Disordered loops and termini, regions missing from the sample or not resolved, and misplaced parts all read low: a stretch is a place to look, not a residue to delete. To check &gt; Low density lists the residues.</p></div>`;
}
// the map's colours on this page (the surface, transparent or solid, and the mesh: viewer setColors base and modelview.js
// meshStyle coot, rgb 0..1); Coot blue (its default map blue) by default; 'viewer': the colour chosen under Map file and look
const MESH_COLS = [['coot', 'Coot blue', [0.38, 0.62, 1.0]], ['light', 'Light blue', [0.62, 0.82, 1.0]], ['cyan', 'Cyan', [0.3, 0.9, 0.95]],
  ['grey', 'Grey', [0.78, 0.78, 0.8]], ['white', 'White', [0.96, 0.96, 0.96]], ['green', 'Green', [0.45, 0.92, 0.5]], ['yellow', 'Yellow', [0.98, 0.86, 0.35]],
  ['orange', 'Orange', [1.0, 0.62, 0.25]], ['magenta', 'Magenta', [0.95, 0.42, 0.85]], ['red', 'Red', [1.0, 0.35, 0.35]]];   // (mappanel.js PALETTE: the same names)
const rgbHex = c => '#' + c.map(x => Math.round(255 * Math.min(1, Math.max(0, x))).toString(16).padStart(2, '0')).join('');
// the model's materials (modelview.js MATERIALS)
const MATS = [['standard', 'Standard', 'the look\'s own light: a soft key light, a headlight and a modest highlight'],
  ['matte', 'Matte', 'no highlight, softer key light, more ambient: chalk rather than plastic'],
  ['soft', 'Soft (occlusion, no shine)', 'no highlight, a soft key light and ambient occlusion from the model itself: creases, buried side chains and the inside of a fold darker (occlusion not on software renderers)'],
  ['full', 'Full', 'a stronger key light and ambient occlusion from the model itself: creases, buried side chains and the inside of a fold darker (not on software renderers)']];
const SER = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#76b7f0', '#9085e9', '#e66767'];
const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } return null; };
const grade = (ok, mid) => ok ? 'g-good' : mid ? 'g-warn' : 'g-bad';

// the colour flag of a number where a rule of thumb exists and the number is measured the way the rule was set: no
// colour for heavy-atom contacts (MolProbity's cut-offs are for its all-atom clashscore: key 'clashscore'), for
// atom inclusion at any contour but the EMDB's recommended or a given one (the default level encloses the model's own
// volume), for Q without an expected value (no resolution, or outside 1.5 - 5 A: modelval.EXPECTED_Q_RANGE)
// a summary's clash number [value, kind]: modelgeom.js clashNumber ('all-atom' = MolProbity's clashscore, 'heavy' = heavy-atom contacts)
function clashOf(S) {
  S = S || {};
  if (S.clash_kind === 'all-atom' && isNum(S.clash_score)) return [S.clash_score, 'all-atom'];
  if (isNum(S.clashscore)) return [S.clashscore, 'all-atom'];
  return isNum(S.clash_score) ? [S.clash_score, 'heavy'] : [null, null];
}
// compare rows by key, the clash rows named by what they are: clash_score = MolProbity's clashscore of both models (an older
// compare file: its clashscore row), heavy_contacts = an older file's heavy-atom row
function clashRows(rows) {
  const r = Object.assign({}, rows);
  if (r.clash_score && r.clash_score.kind === undefined) { r.heavy_contacts = r.clash_score; delete r.clash_score; }
  if (r.clashscore) { if (!r.clash_score) r.clash_score = r.clashscore; delete r.clashscore; }
  return r;
}
// the work − free mean above which the report warns (modelval.work_free_limit: grows with the band's resolution)
// the report's limit (modelval.work_free_limit: 0.06 up to 3 A, x (d / 3 A)^3 beyond), computed as there when absent
const wfLimit = S => isNum(S.work_minus_free_limit) ? S.work_minus_free_limit
  : 0.06 * Math.max(1, (isNum(S.work_free_band_a) && S.work_free_band_a > 0 ? S.work_free_band_a : 3) / 3) ** 3;
function gradeOf(k, v, S) {
  if (!isNum(v)) return '';
  const res = S.resolution_a;
  switch (k) {
    case 'map_model_masked_0.5_a': return res ? grade(v <= 1.15 * res, v <= 1.4 * res) : '';
    case 'work_minus_free_mean': { const lim = wfLimit(S); return grade(v <= 0.4 * lim, v <= lim); }
    case 'cc_mask': return grade(v >= 0.7, v >= 0.5);
    case 'q_mean': return isNum(S.q_expected) ? grade(v >= S.q_expected - 0.05, v >= S.q_expected - 0.15) : '';
    case 'atom_inclusion': return S.contour_source === 'EMDB recommended' || S.contour_source === 'given' ? grade(v >= 0.75, v >= 0.6) : '';
    case 'rama_favoured_pct': return grade(v >= 98, v >= 95);
    case 'rama_outliers_pct': return grade(v <= 0.3, v <= 1);
    case 'cis_peptides': return grade(v <= 1, v <= 5);
    case 'bond_rmsd': return grade(v <= 0.012, v <= 0.02);
    case 'angle_rmsd': return grade(v <= 1.3, v <= 2);
    case 'rotamer_outliers_pct': return grade(v <= 1, v <= 3);
    case 'cablam_outliers_pct': return grade(v <= 1, v <= 2);
    case 'clashscore': return grade(v < 10, v < 20);
    default: return '';
  }
}

// the key numbers: {sec} or {label, v (html), sub (numbers that go with it), hint (what it means), g (grade)}
function keyRows(S, restrained) {
  const r = [];
  const res = S.resolution_a;
  r.push({sec: 'Fit to the map'});
  if (S['map_model_masked_0.5_a'] !== undefined) {
    const f5 = S['map_model_masked_0.5_a'], f1 = S['map_model_masked_0.143_a'];
    r.push({label: 'Map-model FSC 0.5', v: `${num(f5)} Å`, hint: 'in the model mask; close to the map\'s resolution for a good model', g: gradeOf('map_model_masked_0.5_a', f5, S)});
    r.push({label: 'Map-model FSC 0.143', v: `${num(f1)} Å`});
  }
  if (S.work_minus_free_mean !== undefined) r.push({label: 'FSC work − free', v: num(S.work_minus_free_mean, 3), sub: S.work_half ? `refined against half ${S.work_half}` : '', hint: `mean over the shells to ${num(S.work_free_band_a, 1)} Å; above ${num(wfLimit(S), 3)} (the limit at that resolution): overfitted to the work half`, g: gradeOf('work_minus_free_mean', S.work_minus_free_mean, S)});
  else if (S.work_free_test === 'not tested') r.push({label: 'FSC work − free', v: 'not tested', hint: 'the model was not refined against one half map alone: refined against the full map it fits both halves\' noise alike, so the difference says nothing (RefineModel use_half 1 or 2 makes the test)'});
  r.push({label: 'CC_mask', v: num(S.cc_mask, 3), hint: S.cc_mask_atom_radius != null ? `in the model's molecular mask (van der Waals radii + 1.1 Å, shrunk by 0.9 Å), model map cut at ${num(res, 1)} Å, as Afonine et al. 2018a; within ${num(S.atom_radius_a, 1)} Å of an atom: ${num(S.cc_mask_atom_radius, 3)}` : `voxels within ${num(S.atom_radius_a, 1)} Å of an atom, model map at ${num(res, 1)} Å (a job made with an earlier version: a wider region than Afonine et al. 2018a's)`, g: gradeOf('cc_mask', S.cc_mask, S)});
  r.push({label: 'CC_volume', v: num(S.cc_volume, 3), hint: 'the model map\'s strongest voxels (as many as in the mask)'});
  r.push({label: 'CC_peaks', v: num(S.cc_peaks, 3), hint: 'the strongest voxels of either map'});
  r.push({label: 'CC_box', v: num(S.cc_box, 3), hint: 'every voxel of the box'});
  if (S.q_mean !== undefined) r.push({label: 'Q-score (mean)', v: num(S.q_mean, 3), sub: isNum(S.q_expected) ? `expected ${num(S.q_expected, 2)} at ${num(res, 1)} Å` : 'not graded', hint: isNum(S.q_expected) ? 'Pintilie 2020' : (S.q_grading || S.grading || 'no resolution to grade it at'), g: gradeOf('q_mean', S.q_mean, S)});
  if (S.atom_inclusion !== undefined) r.push({w: 1, label: 'Atoms inside the contour', v: pct(S.atom_inclusion), sub: `backbone ${pct(S.backbone_inclusion)} · level ${num(S.contour, 3)} (${esc(S.contour_source || '')})`, hint: S.contour_source === 'model volume' ? 'at the level enclosing the model\'s own volume, not the EMDB\'s recommended contour: not graded' : 'share of the heavy atoms at or above the contour', g: gradeOf('atom_inclusion', S.atom_inclusion, S)});
  if (isNum(S.emringer_score)) r.push({label: 'EMRinger', v: num(S.emringer_score, 2), sub: `${num(S.emringer_rotameric_pct, 0)} % of ${S.emringer_above} side-chain peaks rotameric · ${S.emringer_residues} scanned`, hint: `Barad 2015: map peaks along each side chain's χ1 at the backbone, as published; ~1 a goal at 3.2-3.5 Å, > 2 very good, ~0 random (with the Methods text's ±30° windows: ${num(S.emringer_score_symmetric, 2)})`, g: grade(S.emringer_score >= 2, S.emringer_score >= 1)});
  if (S.b_localres_spearman !== undefined) r.push({label: 'B-factor vs local resolution', v: `ρ ${num(S.b_localres_spearman, 2)}`, sub: S.localres_median_a !== undefined ? `local resolution median ${num(S.localres_median_a, 2)} Å` : '', hint: 'Spearman, per residue: positive when B follows the map'});
  if (S.rama_residues) {
    r.push({sec: 'Model geometry'});
    r.push({label: 'Ramachandran favoured', v: `${num(S.rama_favoured_pct, 1)} %`, sub: S.rama_allowed_pct !== undefined ? `allowed ${num(S.rama_allowed_pct, 2)} %` : '', hint: '> 98 % for a well-refined model', g: gradeOf('rama_favoured_pct', S.rama_favoured_pct, S)});
    r.push({label: 'Ramachandran outliers', v: `${num(S.rama_outliers_pct, 2)} %`, sub: ofN(S.rama_outliers, S.rama_residues), hint: '< 0.3 % expected', g: gradeOf('rama_outliers_pct', S.rama_outliers_pct, S)});
    if (S.cablam_residues) r.push({label: 'CaBLAM outliers', v: `${num(S.cablam_outliers_pct, 2)} %`, sub: `disfavoured ${num(S.cablam_disfavored_pct, 1)} % · Cα geometry ${num(S.cablam_ca_outliers_pct, 2)} % of ${S.cablam_residues}`, hint: 'Williams 2018 / Prisant 2020: carbonyl directions against the Cα trace; < 1 % outliers, < 0.5 % Cα outliers a goal', g: gradeOf('cablam_outliers_pct', S.cablam_outliers_pct, S)});
    r.push({label: 'Bond / angle outliers', v: `${S.bond_outliers} / ${S.angle_outliers}`, sub: `rmsZ ${num(S.bond_rmsz, 2)} / ${num(S.angle_rmsz, 2)}`, hint: '> 4 σ from Engh & Huber (backbone, Cβ)', g: grade(!S.bond_outliers && !S.angle_outliers, S.bond_outliers + S.angle_outliers < 10)});
    { const [cv, ck] = clashOf(S);             // MolProbity's all-atom clashscore; a quick or older report: heavy-atom contacts, named so
      if (ck === 'all-atom') r.push({label: 'Clashscore', v: num(cv, 2), sub: `${S.clashscore_clashes ?? S.clashes} clashes${isNum(S.hydrogens_placed) ? ` · ${S.hydrogens_placed} H placed` : ''}${S.clash_conformers === 'all' ? ' · every conformer' : ''}${S.hydrogens_missing ? ` · none on ${S.hydrogens_missing.length} residue${S.hydrogens_missing.length === 1 ? '' : 's'} without a dictionary` : ''}`, hint: 'MolProbity\'s all-atom clashscore: hydrogens placed as Reduce places them, atom pairs overlapping ≥ 0.4 Å by Probe\'s rules (hydrogen bonds and bonded neighbours excepted), per 1000 atoms; refined models read below 10', g: gradeOf('clashscore', cv, S)});
      else if (ck === 'heavy') r.push({label: 'Heavy-atom contacts', v: num(cv, 1), sub: `${S.clashes} pairs · no clashscore`, hint: S.clash_note || 'heavy-atom pairs overlapping by 0.4 Å or more, per 1000 heavy atoms (a quick report: no hydrogens placed). Not a clashscore, which counts more pairs: validate the model with All-atom contacts on for MolProbity\'s clashscore'}); }
    r.push({label: 'cis peptides', v: `${S.cis_peptides} (+${S.cis_pro} Pro)`, sub: `twisted ${S.twisted_peptides}`, hint: 'cis before a proline are counted apart', g: gradeOf('cis_peptides', S.cis_peptides, S)});
    if (isNum(S.rotamer_outliers_pct)) r.push({label: 'Rotamer outliers', v: `${num(S.rotamer_outliers_pct, 2)} %`, sub: ofN(S.rotamer_outliers, S.rotamer_residues), hint: 'chi angles below the 0.3rd percentile of the Top8000 rotamers (the cut-off of Hintze et al. 2016; the same numbers as the wwPDB reports on 7 deposited models)' + (restrained ? ' · restrained against these tables' : ''), g: restrained ? '' : gradeOf('rotamer_outliers_pct', S.rotamer_outliers_pct, S)});
    if (isNum(S.rama_z_whole)) r.push({label: 'Rama-Z', v: `${num(S.rama_z_whole, 2)} ± ${num(S.rama_z_whole_sd, 2)}`, sub: ['helix', 'sheet', 'loop'].filter(p => isNum(S[`rama_z_${p}`])).map(p => `${p} ${num(S[`rama_z_${p}`], 1)}`).join(' · '), hint: 'Sobolev 2020: the whole Ramachandran distribution against reference structures (Celeris\'s own reference: 697 X-ray chains at <= 1.6 Å); |Z| < 2 usual, > 3 unlikely; < 0: too many residues in sparse regions, > 0: too many at the peaks' + (restrained ? ' · restrained against the same tables: not graded' : ''), g: restrained ? '' : grade(Math.abs(S.rama_z_whole) < 2, Math.abs(S.rama_z_whole) < 3)});
    if (isNum(S.cbeta_residues)) r.push({label: 'Cβ outliers', v: `${S.cbeta_outliers}`, sub: `of ${S.cbeta_residues} · median deviation ${num(S.cbeta_deviation_median_a, 3)} Å`, hint: 'Cβ ≥ 0.25 Å from its ideal position (from N, CA, C with geostd angles; the cut-off of Lovell et al. 2003, its construction differs slightly)'});
    if (restrained) r.push({w: 1, label: 'Restraints', v: 'same reference', sub: esc(String(restrained)), hint: 'refined under the Top8000 Ramachandran and rotamer terms these checks score: they show it obeys its restraints, not that it is right; judge it by the map numbers and an independent validator'});
    r.push({label: 'Missing', v: `${S.residues_missing_atoms} res.`, sub: `${S.chain_breaks} chain breaks, ${S.residues_missing} residues in them`, hint: 'residues that lack atoms'});
  }
  return r;
}

// a refinement's numbers, input → refined: [key, label, digits ('p': a share shown in %), unit, hint]
const CMPROWS = [
  ['sec', 'Fit to the map'],
  ['map_model_masked_0.5_a', 'Map-model FSC 0.5', 2, ' Å', 'in each model\'s own mask'], ['map_model_masked_0.143_a', 'Map-model FSC 0.143', 2, ' Å'],
  ['work_minus_free_mean', 'FSC work − free', 3, '', 'above the limit at the resolution (the report\'s warning): overfitted to the work half'],
  ['cc_mask', 'CC_mask', 3, '', 'in the molecular mask (Afonine et al. 2018a; older jobs: voxels within the atom radius)'], ['cc_volume', 'CC_volume', 3, ''], ['cc_peaks', 'CC_peaks', 3, ''], ['cc_box', 'CC_box', 3, ''],
  ['q_mean', 'Q-score (mean)', 3, ''], ['atom_inclusion', 'Atoms inside the contour', 'p', ' %', 'at the same contour for both'], ['backbone_inclusion', 'backbone inside', 'p', ' %'],
  ['b_localres_spearman', 'B vs local resolution (ρ)', 2, ''], ['emringer_score', 'EMRinger', 2, '', 'side-chain χ1 peaks in the map (Barad 2015)'],
  ['sec', 'Model geometry'],
  ['rama_favoured_pct', 'Ramachandran favoured', 1, ' %'], ['rama_outliers_pct', 'Ramachandran outliers', 2, ' %'], ['rama_outliers', 'outliers (residues)', 0, ''], ['cablam_outliers_pct', 'CaBLAM outliers', 2, ' %', 'carbonyls vs the Cα trace (Williams 2018)'],
  ['rotamer_outliers_pct', 'Rotamer outliers', 2, ' %', 'Top8000 rotamers (restraints)'],
  ['rama_z_whole', 'Rama-Z (whole)', 2, '', 'Sobolev 2020, Celeris\'s reference; near 0 is usual, either sign beyond 2 unlikely'], ['cbeta_outliers', 'Cβ outliers ≥ 0.25 Å', 0, ''],
  ['bond_outliers', 'Bond outliers > 4 σ', 0, ''], ['angle_outliers', 'Angle outliers > 4 σ', 0, ''], ['bond_rmsz', 'Bond rmsZ', 2, ''], ['angle_rmsz', 'Angle rmsZ', 2, ''],
  ['bond_rmsd', 'Bonds rmsd', 4, ' Å', 'against the library\'s fixed targets'], ['angle_rmsd', 'Angles rmsd', 2, '°', 'against the library\'s fixed targets'],
  ['clash_score', 'Clashscore', 2, '', 'MolProbity\'s all-atom clashscore: hydrogens placed as Reduce does, Probe\'s contacts, per 1000 atoms'], ['heavy_contacts', 'Heavy-atom contacts', 1, '', 'per 1000 heavy atoms, no hydrogens placed: not a clashscore'], ['clash_score_riding', 'Contacts, riding H', 1, '', 'the restraints\' own contact count with riding hydrogens and their radii: not a clashscore'],
  ['cis_peptides', 'cis peptides', 0, ''], ['residues_missing_atoms', 'Residues lacking atoms', 0, ''],
];
const fmtC = (x, d, u) => !isNum(x) ? '–' : d === 'p' ? (100 * x).toFixed(1) + u : x.toFixed(d) + u;
// the change from a to b, coloured by which way is better (dir +1: higher, -1: lower)
function change(a, b, d, u, dir) {
  if (!isNum(a) || !isNum(b)) return {t: '', c: ''};
  const f = d === 'p' ? 100 : 1, dd = d === 'p' ? 1 : d, x = (b - a) * f;
  if (Math.abs(x) < 0.5 * Math.pow(10, -dd)) return {t: '0', c: 'same'};
  return {t: (x > 0 ? '+' : '−') + Math.abs(x).toFixed(dd) + (u === ' %' ? ' %' : u), c: !dir ? '' : x * dir > 0 ? 'better' : 'worse'};
}
// the numbers the Edit tab's worker measures after every edit (modelstats.live: model / job), by CMPROWS key -> its key
const LIVE_KEYS = {cc_mask: 'cc_mask', q_mean: 'q', rama_favoured_pct: 'rama_favoured_pct', rama_outliers_pct: 'rama_outliers_pct',
  rama_outliers: 'rama_outliers', rotamer_outliers_pct: 'rotamer_outliers_pct', bond_rmsd: 'bond_rmsd', angle_rmsd: 'angle_rmsd', clash_score: 'clash_score'};
// the edited model's value of a number: the job's value plus the change the worker measured since the job's model (the
// worker's measure of the job's model equals the report's to 4 digits; the change keeps the two on one scale where they
// could differ, e.g. a model refined against one half map); undefined: not measured per edit
function editedValue(k, refined, L) {
  const lk = LIVE_KEYS[k]; if (!lk || !L) return undefined;
  const now = (L.model || {})[lk], job = (L.job || {})[lk];
  if (!isNum(now)) return undefined;
  if (!isNum(job) || !isNum(refined)) return now;
  const v = refined + (now - job);
  return k === 'cc_mask' || k === 'q_mean' ? v : Math.max(0, v);
}
// the one-line summary of a refinement, input → refined (modelrefine.improvement_line, coloured)
const IMPROVE = [['q_mean', 'Q', 2, ''], ['cc_mask', 'CC_mask', 2, ''], ['clash_score', 'clashscore', 1, ''], ['heavy_contacts', 'heavy-atom contacts', 1, ''], ['rama_outliers_pct', 'Rama outliers', 2, ' %']];
function improveHtml(rows) {
  rows = clashRows(rows);
  return IMPROVE.map(([k, lab, d, u]) => { const r = rows[k]; if (!r || !isNum(r.a) || !isNum(r.b)) return '';
    const c = change(r.a, r.b, d, '', r.dir);
    return `<span class="${c.c}">${lab} ${r.a.toFixed(d)} → ${r.b.toFixed(d)}${u}${k === 'q_mean' ? ` (${(r.b - r.a >= 0 ? '+' : '−') + Math.abs(r.b - r.a).toFixed(d)})` : ''}</span>`; }).filter(Boolean).join(', ');
}

// the same line from the summary's own numbers (S.input = the input's report, S = the refined one), the clash number of
// one kind on both sides: the stored S.improvement of jobs refined before the clash number became MolProbity's put
// heavy-atom contacts under the name clashscore ("clashscore 4.6 → 0.0" beside a Clashscore card of 1.95)
function summaryImprove(S) {
  const I = S && S.input;
  if (!I || typeof I !== 'object') return '';
  const rows = {};
  [['q_mean', 1], ['cc_mask', 1], ['rama_outliers_pct', -1]].forEach(([k, dir]) => { if (isNum(I[k]) && isNum(S[k])) rows[k] = {a: I[k], b: S[k], dir}; });
  const [ca, ka] = clashOf(I), [cb, kb] = clashOf(S);
  if (ka && ka === kb) rows[ka === 'all-atom' ? 'clash_score' : 'heavy_contacts'] = {a: ca, b: cb, dir: -1, kind: ka};
  return improveHtml(rows);
}

const GEO_OK = () => !!window.CelerisModelGeom;
async function mount(st, o) {
  if (!document.getElementById('mr-style')) {
    const s = document.createElement('style'); s.id = 'mr-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  const gen = st._mrGen = (st._mrGen || 0) + 1;      // (a mount after this one: this one ends, its fetches too)
  const seqm = j.type === 'ModelFromSequence' && S.residues_built == null;       // Model from sequence: placed fragments (seqmodel.py), a fit's files
  const stru = j.type === 'Structor' || S.residues_built != null;        // built by Structor (structor.py): its stage models
  const fitOnly = j.type === 'FitModel', fit = fitOnly || seqm || stru, refine = j.type === 'RefineModel' && !o.active;
  // o.active {id, name}: another structure of the Structures panel shown as this page's model (its own report, scored in
  // this job's map: modelstructs.report_of) - read only, no Exemplar, no input -> refined table
  const editable = (refine || fit) && !o.active;                    // model editing (modeledit.js, modelzone.EDIT_JOBS): a refined or a fitted model
  const f = name => (j.files || []).find(x => x.path.split('/').pop().replace(/^j\d+_/, '') === name);
  // The first screen is light (a model job opened straight into its map and the editor froze the
  // page): the key numbers, To check and the downloads from report.json, Open in Exemplar and Show model in map - no map,
  // no 3D view, no editing process until one is clicked. A view the user opened in this page load (o.route.wants: Open in
  // Exemplar, Show model in map, Exemplar from the New job list; o.exemplar / o.full: this page's own buttons) opens at
  // once; an address with /exemplar alone (a reload, Back, a link) shows the light screen with Open in Exemplar marked.
  const routeEx = !!o.route && /^exemplar/.test(o.route.sub(j.name) || '');
  const asked = view => !!(o.route && o.route.wants && o.route.wants(j.name, view));
  const wantEx = o.exemplar === true || (o.exemplar !== false && routeEx && (!o.route.wants || asked('exemplar')));
  const light = !wantEx && !o.full && !asked('view');
  // (the light screen: every figure under Results below; the 3D page: its Plots tab draws them)
  j._heroFigs = light ? [] : (j.files || []).filter(x => /(residue_scores|search|model_fsc|ramachandran|bfactor_localres)(\.light)?\.png$/.test(x.path)).map(x => x.path);
  st.className = 'stage';
  const fr = f('report.json');
  if (!fr) { st.innerHTML = `<div class="launch">${fit && S.cc !== undefined ? 'No report in this job (Full report off)' : `No report in this job: j${String(j.id ?? j.name.slice(0, 3)).padStart(3, '0')}_report.json is not among its files (deleted, or a copy of the project without it). Map vs model validation on its model makes one.`}</div>`; return; }
  st.innerHTML = '<div class="launch">loading the report…</div>';
  const getJ = async x => x ? (await fetch(o.file(x.path))).json() : null;
  let rep, trace, cmp, sol, tr, hist, frg, scj;
  try {
    if (light) rep = await getJ(fr);                 // (the light screen: the report alone)
    else [rep, trace, cmp, sol, tr, hist, frg, scj] = await Promise.all([getJ(fr), getJ(f('model_trace.json')).catch(() => null), getJ(f('compare.json')).catch(() => null),
      getJ(f('solutions.json')).catch(() => null), getJ(f('transform.json')).catch(() => null), refine ? getJ(f('refinement.json')).catch(() => null) : null,
      seqm ? getJ(f('fragments.json')).catch(() => null) : null,
      refine && f('side_chains.json') ? getJ(f('side_chains.json')).catch(() => null) : null]);
  } catch (e) { if (st._mrGen === gen) st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  if (!document.contains(st) || st._mrGen !== gen) return;
  const R = rep.residues || {}, baselineR = JSON.parse(JSON.stringify(R)), RS = Object.assign({}, rep.summary || {}, S);
  const LD = rep.low_density || null;              // low-density stretches (modelval.report, lowdensity.py): listed, never removed
  let nres = (R.key || []).length, chains = [...new Set(R.chain || [])];
  const warns = S.warnings || RS.warnings || [];
  // Exemplar (web/exemplar.js): a model job's page is its summary with Open in Exemplar (E5); #NNN/exemplar asked for in
  // this page load (wantEx) opens the editor in this stage (E1-E4, E7)
  const EX = window.CelerisExemplar && editable && trace && GEO_OK() ? window.CelerisExemplar : null;
  const exMode = !!EX && wantEx;
  // the job page (E5 with the model): this page's own layout - the model in its map, Numbers, plots, To check - and Open in
  // Exemplar beside them; the editing tools are Exemplar's (no Edit tab here)
  const jobPage = !!EX && !exMode;
  const editing = editable && !jobPage;
  const openEx = () => { if (o.route) o.route.set(j.name, 'exemplar'); st._mrGen++; mount(st, Object.assign({}, o, {exemplar: true, full: false})); };
  // the model in its map (this page's 3D layout), from the light screen; pick: a report residue chosen there
  // (an address with /exemplar loses it: the 3D page is what a reload or a copied link should show next)
  const openView = pick => { if (o.route && routeEx) o.route.set(j.name, ''); if (o.route && o.route.want) o.route.want(j.name, 'view'); st._mrGen++; mount(st, Object.assign({}, o, {full: true, exemplar: false, pick})); };
  const sols = (sol && sol.solutions) || [], copies = (sol && sol.copies) || [];
  const PV = ['#ffffff', '#ff4fd8', '#b4ff3a', '#3af2ff', '#ffe14d', '#ff8a3d', '#a98bff', '#5cffa8'];   // previews
  const GEO = window.CelerisModelGeom;
  const CH = k => (GEO ? GEO.CHAIN : SER)[k % 10];
  const keyIdx = new Map((R.key || []).map((k, i) => [k, i]));
  const traceIdx = new Map(), traceNum = new Map(), keyNum = new Map();
  const cn = k => String(k).split(':').slice(0, 2).join(':');          // chain:number (a mutated residue keeps it)
  (R.key || []).forEach((k, i) => keyNum.set(cn(k), i));
  const reindex = () => { traceIdx.clear(); traceNum.clear(); ((trace && trace.residues && trace.residues.key) || []).forEach((k, i) => { traceIdx.set(k, i); traceNum.set(cn(k), i); }); };
  reindex();
  const tIdx = k => traceIdx.get(k) ?? traceNum.get(cn(k));           // a report residue -> the trace's (edits may rename it)
  const rIdx = k => keyIdx.get(k) ?? keyNum.get(cn(k));               // a trace residue -> the report's
  let cmpIn = null;                                   // a refinement: input vs refined (compare_input.json)
  let live = null, liveEdits = 0, numState = '';      // the Edit tab's live numbers (modeledit.js onStats) while edits are kept
  let kept = 0;                                       // edits kept on disk, before the worker has measured them
  const solWhat = x => [x.copy ? `copy ${x.copy}` : '', x.status && !/^(copy|best)$/.test(x.status) ? x.status : '',
    x.symmetry_of_best && !x.copy ? `symmetry mate of #1 (operator ${x.symmetry_of_best})` : x.symmetry_of_best ? 'symmetry mate of #1' : '', x.flipped ? 'mirrored map' : '',
    x.overlap_best > 0.1 && !x.copy ? `overlaps the best ${Math.round(100 * x.overlap_best)} %` : ''].filter(Boolean).join(' · ');
  // a file's link shows its name on disk (jNNN_fitted.cif), not the name it is looked up by (fitted.cif)
  const base = p => String(p || '').split(/[\\/]/).pop();
  const fileLink = (name, lab, title) => { const x = f(name); return x ? `<a href="${o.file(x.path)}" download${title ? ` title="${esc(title)}"` : ''}>${esc(lab || base(x.path))}</a>` : ''; };
  // the downloads: the model; the map it sits in (FitModel: map_fitted_into.mrc - older jobs map_hand_flipped.mrc /
  // map_target.mrc, else the input map the summary names - or the map a refinement / validation used); the map
  // calculated FROM the model for the map-model FSC / CC (map_from_model.mrc, model_map.mrc in older jobs)
  const inProject = p => !!p && !/^(\/|[A-Za-z]:)/.test(p) && !/^\.\./.test(p);
  const intoMap = () => {
    const x = fit && (f('map_fitted_into.mrc') || f('map_hand_flipped.mrc') || f('map_target.mrc'));
    const p = x ? x.path : S.map || RS.map;
    return inProject(p) ? p : null;
  };
  const calcMap = () => f('map_from_model.mrc') || f('model_map.mrc');
  const CALC_TITLE = 'the map calculated from the model (its atoms, at the report\'s resolution), for the map-model FSC and CCs - not the map it was fitted into';
  const mapLabel = fit ? `Map the model sits in${S.hand_flipped ? ' (mirrored)' : ''}` : refine ? 'Map it was refined against' : 'Map it was compared with';
  const downloads = () => {
    const L = [];
    const add = (lab, p, why, title) => { if (p) L.push({lab, p, why: String(why || '').replace(/^[\w.-]+\.(cif|pdb|json|csv|mrc)\b/, base(p)), title}); };
    const fx = n => (f(n) || {}).path;
    if (fit || refine) { add(fit ? 'Fitted model · mmCIF' : 'Refined model · mmCIF', fx('fitted.cif'), 'fitted.cif'); add(fit ? 'Fitted model · PDB' : 'Refined model · PDB', fx('fitted.pdb'), 'fitted.pdb'); }
    const im = intoMap();
    add(mapLabel, im, im ? im.split('/').pop() : '', fit ? 'the map in the box and frame the fitted model sits in: open both together and they overlay' : '');
    const cm = calcMap();
    add('Map calculated from the model', cm && cm.path, `${cm ? cm.path.split('/').pop() : ''} · for the map-model FSC / CC`, CALC_TITLE);
    if (fitOnly) add('Transform', fx('transform.json'), 'transform.json · rotation, shift, ChimeraX command');
    if (seqm) { add('Fragment table', fx('fragments.csv'), 'fragments.csv · placed or not, z, chain'); add('Placed domains (before the morph)', fx('fitted_rigid.cif'), 'fitted_rigid.cif'); }
    if (stru) { add('C-alpha trace (Structor)', fx('structor_trace.cif'), 'structor_trace.cif · B = detector score x 100'); add('Built, before refinement (Structor)', fx('structor_built.cif'), 'structor_built.cif'); add('Pruned candidates (Structor)', fx('structor_pruned.cif'), 'structor_pruned.cif'); add('Per-residue evidence (Structor)', fx('structor_residues.csv'), 'structor_residues.csv · detector score, type probability, named by'); }
    add('Per-residue table', fx('residues.csv'), 'residues.csv');
    add('Report', fx('report.json'), 'report.json');
    return L;
  };
  const intoMapLink = () => { const p = intoMap(); return p ? `<a href="${o.file(p)}" download title="${esc(mapLabel.toLowerCase())}: ${esc(p)}">${esc(p.split('/').pop())} <span class="muted">(${esc(mapLabel.toLowerCase())})</span></a>` : ''; };
  const calcMapLink = () => { const x = calcMap(); return x ? `<a href="${o.file(x.path)}" download title="${esc(CALC_TITLE)}">${esc(x.path.split('/').pop())} <span class="muted">(calculated from the model)</span></a>` : ''; };
  const seg = (attr, items) => `<span class="seg" role="radiogroup">${items.map(([k, l, t]) => `<button type="button" role="radio" data-${attr}="${k}"${t ? ` title="${esc(t)}"` : ''}>${l}</button>`).join('')}</span>`;
  const short = p => esc(String(p || '').split('/').pop());

  // ------------------------------------------------------------------ the parts' HTML
  const fitRows = fitOnly ? `<h5>Fit <span class="${S.confidence === 'unique' ? 'g-good' : S.confidence === 'probable' ? 'g-warn' : 'g-bad'}" style="font-weight:600">${esc(S.confidence || '')}</span></h5>
      ${[{label: 'Correlation (about the mean)', v: num(S.cc, 4), sub: `at ${num(S.fit_resolution_a, 1)} Å, in the model map's envelope`},
         {label: 'Other hand', v: num(S.cc_other_hand, 4), sub: S.hand_flipped ? '<span class="g-bad">the mirrored map fits: flip the map</span>' : 'the mirrored map'},
         {label: 'Confidence', v: esc(S.confidence || '–'), g: S.confidence === 'unique' ? 'g-good' : S.confidence === 'probable' ? 'g-warn' : 'g-bad', sub: `next distinct solution ${S.separation_sigma ?? '–'} σ below · best z ${S.z_best ?? '–'}`},
         {w: 1, label: 'Rotation · shift', v: `${num(S.rotation_deg, 1)}° · ${(S.translation_a || []).map(x => num(x, 1)).join(', ')} Å`, sub: 'from the model file\'s frame'},
         ...(S.refine_scale || (S.scale && Math.abs(S.scale - 1) > 1e-4) ? [{label: 'Scale', v: num(S.scale, 4), sub: `map pixel ≈ ${num(S.apix / (S.scale || 1), 4)} Å`}] : []),
         {label: 'Time', v: `${num(S.fit_seconds, 1)} s`, sub: S.timings ? (() => { const t = S.timings, sum = ks => ks.reduce((a, k) => a + (t[k] || 0), 0); return `search ${sum(['search_s', 'search_mirror_s']).toFixed(1)} s · refinement ${sum(['refine_search_level_s', 'refine_search_level_mirror_s', 'refine_final_s', 'per_chain_s']).toFixed(1)} s · report ${num(S.report_seconds, 1)} s`; })() : ''}]
        .map(kcell).join('')}` : '';
  function kcell(x) { return `<div class="mr-kc${x.w ? ' w' : ''}"${x.hint ? ` title="${esc(x.hint)}"` : ''}><span class="l">${esc(x.label)}</span><span class="v ${x.g || ''}">${x.v}</span>${x.sub ? `<span class="s">${x.sub}</span>` : ''}${x.hint ? `<span class="h">${esc(x.hint)}</span>` : ''}</div>`; }
  const plainNumbers = () => `<div class="mr-kg">${fitRows}${keyRows(RS, refine ? j.name : RS.restrained_with_same_reference).map(x => x.sec ? `<h5>${esc(x.sec)}</h5>` : kcell(x)).join('')}</div>`;
  const frags = (frg && frg.fragments) || [];
  const tabsOf = [...(seqm && frags.length ? [['frag', 'Fragments', frags.length]] : []), ...(fit && (sols.length || copies.length) ? [['sol', 'Solutions', sols.length || copies.length]] : []), ['check', 'To check', null], ...(editing ? [['edit', 'Edit', null]] : []), ...(stru && o.buildView && !o.active && window.CelerisStructorView ? [['build', 'Build stages', null]] : []), ['display', 'Display', null], ['structs', 'Structures', null], ['plots', 'Plots', null]];
  const metrics = [['qcc', 'Q · CC', 'Q-score and the residue\'s correlation (fainter)'], ['q', 'Q', 'Q-score'], ['cc', 'CC', 'the residue\'s map-model correlation'],
    ...(refine || cmp ? [['qin', refine ? 'Q input' : 'Q earlier', refine ? 'Q-score of the input model' : 'Q-score of the earlier model'], ['dq', 'ΔQ', refine ? 'refined − input' : 'this − earlier']] : [])];
  st._light = light;                                  // (for tests: the light first screen is shown)
  if (light) return lightScreen();
  st.className = 'stage mr-stage';
  st.innerHTML = `<div class="mr-ws" id="mrws">
    <div class="mr-left">
      <div class="v3 mr-qbar" id="mrqbar"><span class="muted">loading the 3D view…</span></div>
      <div class="mr-view" id="mrv3"></div>
      <div class="mr-strip" aria-label="per residue">
        <div class="mr-sh"><b id="mrsequence-label">Per residue</b>${seg('mt', metrics)}
          <select id="mrch" aria-label="chain shown in the strip">${chains.length > 1 ? '<option value="">all chains</option>' : ''}${chains.map(c => `<option value="${esc(c)}">chain ${esc(c)}</option>`).join('')}</select>
          <span class="mr-cur" id="mrcur">click a residue: here, in the view or in a list</span>
          <span class="mr-go"><select id="mogc" aria-label="chain">${chains.map(c => `<option value="${esc(c)}">${chains.length > 1 ? 'chain ' : ''}${esc(c)}</option>`).join('')}</select><input id="mogr" type="text" inputmode="numeric" placeholder="residue" aria-label="residue number" title="a residue number, then Enter"><button type="button" id="moprev" aria-label="previous residue" title="previous residue (← or [)">◀</button><button type="button" id="monext" aria-label="next residue" title="next residue (→ or ])">▶</button><button type="button" id="mohome" title="the whole model and the whole map again (Esc, or double-click the view)">Whole view</button></span></div>
        <div class="mr-splot" id="mrres"></div>
      </div>
    </div>
    <aside class="mr-side" aria-label="numbers and tools">
      ${jobPage ? `<div class="mr-exopen"><button type="button" class="go" id="ex5open" title="Exemplar: the model editor, with a fix queue, preview before accepting, whole-model runs, building and deposition checks">Inspect and edit model ↗</button><span class="muted" id="ex5ed">${esc(`${j.type === 'RefineModel' ? 'refined' : j.type === 'FitModel' ? 'fitted' : stru ? 'built by Structor' : 'built from sequence'}${stru && S.hand === 'mirrored' ? ' in the map\'s mirror image' : stru && S.hand === 'not determined' ? ' (hand not determined)' : ''} · ${(RS.atoms || 0).toLocaleString()} atoms · ${num(RS.resolution_a, 2)} Å`)}</span></div>` : ''}
      <section class="mr-num" id="mrnum">
        <header><button type="button" class="mr-fh" id="mrnumh" aria-expanded="true">Numbers</button><span class="muted" title="${esc(RS.model || '')} in ${esc(RS.map || rep.map || '')}">${short(RS.model)} · ${RS.atoms ? RS.atoms.toLocaleString() + ' atoms' : ''} · ${short(RS.map || rep.map)} · ${num(RS.resolution_a, 2)} Å</span>
          <button type="button" class="mr-xp" id="mrxp" title="what each number means">Explain</button>${o.interfaces ? '<button type="button" class="mr-xp" id="mrif" title="the interfaces between the model\'s chains (and ligands): buried area, solvation energy, H-bonds, salt bridges, contacts in 3D - opens this model\'s Model interfaces job, or the form to make one">Interfaces</button>' : ''}${o.ligands ? '<button type="button" class="mr-xp" id="mrlig" title="the evidence for each bound ligand: local resolution and Q in its pocket, density in the half maps no other atom explains, a verdict - opens this model\'s Ligand report job, or the form to make one">Ligands</button>' : ''}${o.unexplained ? '<button type="button" class="mr-xp" id="mrux" title="density of the map that this model does not explain: difference-map blobs, tested on the half maps - opens this model\'s Find unexplained density job, or the form to make one">Unexplained</button>' : ''}</header>
        <div class="mr-numb">
          ${refine ? '<p class="mr-sum" id="mrsum"></p>' : ''}
          ${warns.map(w => `<button type="button" class="mr-wl" title="${esc(w)}">⚠ ${esc(w)}</button>`).join('')}
          <div id="mrnums">${refine ? '' : plainNumbers()}</div>
        </div>
      </section>
      <div class="mr-split" id="mrsplit" role="separator" aria-orientation="horizontal" aria-label="height of Numbers" tabindex="0" title="drag: the height of Numbers against the tabs"></div>
      <div class="mr-tabs" role="tablist">${tabsOf.map(([k, l, n]) => `<button type="button" role="tab" data-tab="${k}">${l}<span class="n" id="mrtn-${k}">${n ?? ''}</span></button>`).join('')}</div>
      ${fit && (sols.length || copies.length) ? `<div class="mr-pane" data-pane="sol">${solHtml()}</div>` : ''}
      ${seqm && frags.length ? `<div class="mr-pane" data-pane="frag">${fragHtml()}</div>` : ''}
      <div class="mr-pane" data-pane="check">
        <div class="mr-filt" id="mrfilt"></div>
        <div class="mr-bad" id="mobad"></div>
        <div class="mr-keys" title="Click a residue in the view, the strip or a list to go there; in the view drag to rotate, shift-drag to move, wheel to zoom, double-click for the whole view">${editing ? '<b>Click a residue to edit it</b>: the Edit tab opens on it, with the fix to try first (<kbd>s</kbd>) · ' : jobPage ? '<b>Editing</b>: Inspect and edit model opens Exemplar (the fix queue, the tools, building) · ' : ''}<kbd>n</kbd> <kbd>p</kbd> next / previous to check · <kbd>←</kbd> <kbd>→</kbd> <kbd>[</kbd> <kbd>]</kbd> residue · <kbd>Esc</kbd> or <kbd>⇧A</kbd> show all</div>
      </div>
      ${editing ? '<div class="mr-pane" data-pane="edit" id="mredit"><p class="muted" style="font-size:12px">loading the 3D view…</p></div>' : ''}
      ${tabsOf.some(t => t[0] === 'build') ? '<div class="mr-pane" data-pane="build" id="mrbuild"></div>' : ''}
      <div class="mr-pane" data-pane="display"><div class="v3 mr-disp" id="mrdisp"><p class="muted" style="font-size:12px">loading the 3D view…</p></div></div>
      <div class="mr-pane" data-pane="structs" id="mrstructs"><p class="muted" style="font-size:12px">loading the 3D view…</p></div>
      <div class="mr-pane" data-pane="plots">
        <div class="mr-card"><h4>Map vs model FSC</h4><div class="mr-plot" id="mrfsc"></div></div>
        ${R.phi ? `<div class="mr-card"><h4>Ramachandran <span class="muted">${num(RS.rama_favoured_pct, 1)} % favoured · ${RS.rama_outliers ?? '–'} outliers</span></h4>
          <div class="mr-filt" id="mrramac" title="the residue class whose points are shown, over its Top8000 favoured (inner) and allowed (outer) contour lines">${[['all', 'All'], ['general', 'General'], ['ileval', 'Ile/Val'], ['gly', 'Gly'], ['transpro', 'trans-Pro'], ['cispro', 'cis-Pro'], ['prepro', 'pre-Pro']].map(([k, l]) => `<button type="button" data-rc="${k}" class="${k === 'all' ? 'on' : ''}">${l}</button>`).join('')}</div>
          <div class="mr-plot sq" id="mrrama"></div></div>` : ''}
        ${f('bfactor_localres.png') ? `<div class="mr-card"><h4>B-factor vs local resolution <span class="muted">per residue</span></h4><div class="mr-fig" id="mrbfig"></div></div>` : ''}
        ${f('emringer.png') ? `<div class="mr-card"><h4>EMRinger <span class="muted">χ1 of the map peaks, score against the cutoff</span></h4><div class="mr-fig" id="mrefig"></div></div>` : ''}
        ${f('search.png') ? `<div class="mr-card"><h4>Search <span class="muted">the placements' scores</span></h4><div class="mr-fig" id="mrsfig"></div></div>` : ''}
        <div class="mr-card"><h4>Residues to look at <span class="muted">lowest Q-score first, with what else is wrong</span></h4>
          <div class="mr-tw"><table class="mr-t"><thead><tr><th>residue</th><th>Q</th><th>CC</th><th class="l">issues</th></tr></thead>
          <tbody>${(rep.worst || []).map(w => `<tr class="c" data-r="${w.i}"><td>${esc(w.key)}</td><td>${num(w.q, 2)}</td><td>${num(w.cc, 2)}</td><td class="l">${esc((w.flags || []).join(', '))}</td></tr>`).join('')}</tbody></table></div></div>
        <div class="mr-card"><h4>Chains <span class="muted">click one: the strip shows it</span></h4><div class="mr-tw"><table class="mr-t"><thead><tr><th>chain</th><th>residues</th><th>CC</th><th>Q</th><th title="share of atoms inside the contour">inside</th>${LD ? '<th title="share of the chain\'s residues in low-density stretches; at 25 % or more (chains of 50 residues or more) the chain may be misplaced">low dens.</th>' : ''}</tr></thead>
          <tbody>${(rep.chains || []).map(c => `<tr class="c" data-ch="${esc(c.chain)}"><td>${esc(c.chain)}</td><td>${c.residues}</td><td>${num(c.cc, 3)}</td><td>${num(c.q, 3)}</td><td>${pct(c.inclusion, 0)}</td>${LD ? `<td class="${c.misplaced ? 'g-bad' : ''}" title="${c.misplaced ? 'possibly misplaced: a quarter or more of this chain lies in low-density stretches (the flag found 2 of 4 misplaced models on held-out entries, with 1 false alarm in 14)' : ''}">${pct(c.low_density_share, 0)}</td>` : ''}</tr>`).join('')}</tbody></table></div></div>
        ${LD ? lowDensityCard(LD, R) : ''}
        ${rep.sequence && (rep.sequence.chains || []).length ? `<div class="mr-card"><h4>Sequence vs the sample <span class="muted">${rep.sequence.matched} of ${rep.sequence.total} chains matched · each chain against the sample's sequence it fits best (Project &gt; Sample)</span></h4>
          <div class="mr-tw"><table class="mr-t"><thead><tr><th>chain</th><th class="l">component</th><th title="identical residues over the aligned ones">identity</th><th title="share of the component's sequence the chain covers">covered</th><th title="residues that differ (the sample's residue, its number in the model, the model's residue: E334V)">changed</th><th title="sample residues not in the model">missing</th><th title="model residues not in the sample's sequence">extra</th></tr></thead>
          <tbody>${rep.sequence.chains.map(c => `<tr class="c" data-ch="${esc(c.chain)}"><td>${esc(c.chain)}</td><td class="l">${c.component ? esc(c.component) : '<span class="g-bad">none</span>'}</td><td class="${c.identity == null ? '' : c.identity >= 0.99 ? 'g-good' : c.identity >= 0.95 ? 'g-warn' : 'g-bad'}">${c.identity == null ? '–' : pct(c.identity, 1)}</td><td>${c.coverage == null ? '–' : pct(c.coverage, 0)}</td>
            <td title="${esc((c.mutations || []).join(' '))}">${c.substitutions ?? '–'}</td><td title="${esc(c.missing_ranges || '')}">${c.missing ?? '–'}</td><td>${c.extra ?? '–'}</td></tr>`).join('')}</tbody></table></div>
          ${rep.sequence.chains.some(c => (c.mutations || []).length) ? `<p class="mr-note">Changed: ${rep.sequence.chains.filter(c => (c.mutations || []).length).map(c => `${esc(c.chain)} ${esc(c.mutations.slice(0, 8).join(' '))}${c.mutations.length > 8 ? ' …' : ''}`).join(' · ')}</p>` : ''}</div>` : ''}
        ${cmp ? `<div class="mr-card"><h4>Compared with ${esc(cmp.other || 'the earlier model')} <span class="muted">${cmp.matched} residues matched · Q better in ${cmp.better ?? '–'}, worse in ${cmp.worse ?? '–'} (by > 0.05)</span></h4>
          <table class="mr-t"><thead><tr><th>number</th><th>${esc(cmp.other || 'earlier')}</th><th>this model</th><th>change</th></tr></thead><tbody>
          ${(cmp.summary || []).map(x => { const c = typeof x.a === 'number' && typeof x.b === 'number' ? x.b - x.a : null;
            return `<tr${x.note ? ` title="${esc(x.note)}"` : ''}><td>${esc(x.key.replace(/_/g, ' '))}${x.note ? ' *' : ''}</td><td>${typeof x.a === 'number' ? +x.a.toFixed(4) : '–'}</td><td>${typeof x.b === 'number' ? +x.b.toFixed(4) : '–'}</td><td class="${c === null || !x.dir || Math.abs(c) < 1e-9 ? '' : c * x.dir > 0 ? 'better' : 'worse'}">${c === null ? '' : (c >= 0 ? '+' : '') + (+c.toFixed(4))}</td></tr>`; }).join('')}</tbody></table>
          ${cmp.cc_note ? `<p class="mr-note">* ${esc(cmp.cc_note)}</p>` : ''}<div class="mr-plot" id="mrcmp"></div></div>` : ''}
        <div class="mr-card"><h4>Files</h4><div class="mr-files">${fit ? fileLink('fitted.cif') + fileLink('fitted.pdb') + fileLink('transform.json') : refine ? fileLink('fitted.cif') + fileLink('fitted.pdb') + fileLink('refinement.json') + fileLink('side_chains.csv') : ''}${fileLink('fitted_untruncated.cif')}${intoMapLink()}${calcMapLink()}${fileLink('residues.csv')}${fileLink('report.json')}${refine ? fileLink('report_input.json') + fileLink('residues_input.csv') : ''}</div>
          <p class="mr-note">Model: ${esc(RS.model || '')}<br>Map: ${esc(RS.map || rep.map || '')}</p></div>
      </div>
    </aside>
  </div>`;
  // Model from sequence: one row per fragment (fragments.json): placed / not placed, its copies' chains, z and gap; the
  // model's B factors are its fragments' confidence (from the pLDDT), so Colour: B-factor shows it
  function fragHtml() {
    const st_ = x => x.status === 'placed' ? 'g-good' : x.status === 'partly placed' ? 'g-warn' : 'g-bad';
    const comps = (frg.components || []);
    return `<div class="mr-card"><h4>Fragments <span class="muted">${S.placements ?? '–'} of ${S.placements_wanted ?? '–'} placed · ${pct(S.placed_share, 0)} of the sequence · order ${esc(frg.order || '')} · accepted at z ≥ ${frg.z_min}, gap ≥ ${frg.gap_min}</span></h4>
      <div class="mr-tw" style="max-height:none"><table class="mr-t"><thead><tr><th class="l">fragment</th><th class="l">residues</th><th title="residues in the fragment">n</th><th title="mean pLDDT of the prediction (its confidence; the model's B factors come from it)">pLDDT</th><th title="mean predicted aligned error within the fragment (Å)">PAE</th><th class="l">placed</th><th class="l" title="chain · z (sigmas above the search's noise) · gap (above the best other placement) · how">copies</th></tr></thead><tbody>
      ${frags.map(x => `<tr class="c" data-fch="${esc(((x.copies_placed || [])[0] || {}).chain || '')}"><td class="l">${esc(x.fragment)}</td><td class="l">${esc(x.residues)}</td><td>${x.n_res}</td><td>${num(x.plddt, 0)}</td><td>${num(x.pae, 1)}</td>
        <td class="l ${st_(x)}" title="${esc(x.why || '')}">${esc(x.status)}${x.copies > 1 ? ` ${x.placed}/${x.copies}` : ''}${x.why ? ` <span class="muted">(${esc(x.why)})</span>` : ''}</td>
        <td class="l">${(x.copies_placed || []).map(c => `${esc(c.chain)} · z ${num(c.z, 1)}${c.gap == null ? '' : ' · gap ' + num(c.gap, 1)}${c.source && c.source !== 'search' ? ' · ' + esc(c.source) : ''}`).join('<br>')}</td></tr>`).join('')}</tbody></table></div>
      <div class="mr-files"><button type="button" id="mrfragb" title="colour the model by its B factors: each fragment's confidence from its pLDDT (low B: confident)">Colour by confidence</button>${fileLink('fragments.csv')}${fileLink('fitted_rigid.cif', 'fitted_rigid.cif', 'the placed domains before the morph')}</div></div>
      <div class="mr-card"><h4>Components <span class="muted">the structure each sequence was built from</span></h4>
      <div class="mr-tw"><table class="mr-t"><thead><tr><th class="l">component</th><th class="l">structure</th><th title="identical residues over the aligned ones">identity</th><th title="share of the sequence the structure covers">covered</th><th title="residues mutated to the sequence">mutated</th><th title="residues under the pLDDT threshold left out">low pLDDT</th><th class="l">left out (too small)</th></tr></thead><tbody>
      ${comps.map(c => `<tr><td class="l">${esc(c.component)}${c.copies > 1 ? ' ×' + c.copies : ''}</td><td class="l" title="${esc(c.how || c.error || '')}">${c.structure ? esc(c.structure) : `<span class="g-bad">${esc(c.error || 'none')}</span>`}</td><td>${c.identity == null ? '–' : pct(c.identity, 1)}</td><td>${c.coverage == null ? '–' : pct(c.coverage, 0)}</td>
        <td title="${esc((c.mutated || []).join(' '))}">${c.n_mutated ?? '–'}</td><td title="${esc(c.removed_low_plddt || '')}">${c.n_removed_low ?? '–'}</td><td class="l">${esc((c.dropped || []).map(d => d.ranges).join('; '))}</td></tr>`).join('')}</tbody></table></div>
      ${frg.license ? `<p class="mr-note">${esc(frg.license)}</p>` : ''}</div>`;
  }
  function solHtml() {
    return `${copies.length > 1 ? `<div class="mr-card"><h4>${copies.length} copies placed <span class="muted">${esc(S.copies_setting === 'auto' ? 'auto: every distinct placement ' + (sol.z_copy || 6) + ' σ above the noise' : (S.from_fit ? 'the solutions chosen from job ' + String(S.from_fit).padStart(3, '0') : 'as asked'))}</span></h4>
        <div class="mr-tw" style="max-height:220px"><table class="mr-t"><thead><tr><th>copy</th><th>chains</th><th title="correlation at the map's resolution, after the copies were refined together">cc</th><th title="mean Q-score of its residues (the report)">Q</th><th title="z of its search score against refined random starts">z</th><th title="share of its C-alphas within 3.5 Å of another copy's">overlap</th></tr></thead><tbody>
        ${copies.map(x => `<tr class="c" data-cp="${x.copy}"><td><span style="color:${CH(x.copy - 1)}">■</span> ${x.copy}</td><td class="l">${esc((x.chains || []).join(' '))}</td><td>${num(x.cc, 3)}</td><td>${num(x.report_q, 2)}</td><td>${x.z == null ? '–' : num(x.z, 1)}</td><td>${pct(x.overlap, 0)}</td></tr>`).join('')}</tbody></table></div></div>` : ''}
      ${sols.length ? `<div class="mr-card"><h4>Solutions <span class="muted">distinct placements, best first: tick to preview, then place them</span></h4>
        <div class="mr-tw" style="max-height:none"><table class="mr-t mr-sols"><thead><tr><th></th><th>#</th><th title="correlation at the search resolution, refined">search cc</th><th title="sigmas above the noise: refined random starts of the same search">z</th><th title="correlation at the map's resolution (the placements refined that far)">cc</th><th class="l">what it is</th></tr></thead><tbody>
        ${sols.map((x, i) => `<tr><td><input type="checkbox" data-sol="${i}" ${x.copy ? 'checked' : ''} aria-label="solution ${i + 1}"></td><td>${i + 1}</td><td>${num(x.cc_search, 3)}</td><td>${x.z == null ? '–' : num(x.z, 1)}</td><td>${num(x.cc, 3)}</td><td class="l">${esc(solWhat(x))}</td></tr>`).join('')}</tbody></table></div>
        <div class="mr-files"><button type="button" id="mrsolpv" title="draw the ticked placements over the map, each in its colour">Preview ticked</button>
          <button type="button" class="go" id="mrsolfit" title="a new Fit model job that places the ticked solutions (no search), refines them together and reports on them">Fit ticked…</button>
          <span class="muted" id="mrsoln"></span></div></div>` : ''}
      ${(S.chain_moves || []).length ? `<p class="mr-note">Each chain refined on its own: ${S.chain_moves.map(c => `${esc(c.chain)} ${num(c.rotation_deg, 1)}° ${num(c.shift_a, 1)} Å (cc ${num(c.cc_before, 3)} → ${num(c.cc_after, 3)})`).join(' · ')}</p>` : ''}
      <div class="mr-card"><h4>The fit's files</h4><div class="mr-files">${fileLink('fitted.cif')}${fileLink('fitted.pdb')}${fileLink('transform.json')}${intoMapLink()}${calcMapLink()}${fileLink('residues.csv')}</div>
      ${tr && tr.chimerax ? `<div class="mr-cmd" title="the fit in ChimeraX: open the original model as #1 and run this">${esc(tr.chimerax)}</div>` : ''}</div>`;
  }
  // ------------------------------------------------------------------ the light first screen
  function lightScreen() {
    const jpage = st.closest('.jpage');
    if (jpage) { jpage.classList.remove('mrws'); jpage.querySelectorAll(':scope > .mr-below').forEach(x => x.remove()); }
    // Exemplar opens a model job that edits, when the browser draws models (WebGL2) and the job has its trace
    const exOK = !!window.CelerisExemplar && editable && GEO_OK() && !!f('model_trace.json');
    const what = j.type === 'RefineModel' ? (RS.score_only || (j.params || {}).score_only ? 'scored in the map' : 'refined') : j.type === 'FitModel' ? 'fitted' : stru ? 'built by Structor' : seqm ? 'built from sequence' : 'compared with the map';
    const tile = (k, label, v, sub) => `<div class="mrl-k"><span class="l">${esc(label)}</span><span class="v ${gradeOf(k, RS[k], RS)}">${v}</span>${sub ? `<span class="s">${sub}</span>` : ''}</div>`;
    const inp = refine && S.input ? S.input : null;
    const was = (k, d, u = '') => inp && isNum(inp[k]) ? `input ${num(inp[k], d)}${u}` : '';
    const tiles = [
      ...(fitOnly && isNum(S.cc) ? [`<div class="mrl-k"><span class="l">Fit</span><span class="v ${S.confidence === 'unique' ? 'g-good' : S.confidence === 'probable' ? 'g-warn' : 'g-bad'}">${esc(S.confidence || '–')}</span><span class="s">cc ${num(S.cc, 3)}</span></div>`] : []),
      isNum(RS['map_model_masked_0.5_a']) ? tile('map_model_masked_0.5_a', 'Map-model FSC 0.5', `${num(RS['map_model_masked_0.5_a'])} Å`, isNum(RS['map_model_masked_0.143_a']) ? `0.143: ${num(RS['map_model_masked_0.143_a'])} Å` : '') : '',
      isNum(RS.cc_mask) ? tile('cc_mask', 'CC_mask', num(RS.cc_mask, 3), was('cc_mask', 3)) : '',
      isNum(RS.q_mean) ? tile('q_mean', 'Q-score', num(RS.q_mean, 3), isNum(RS.q_expected) ? `expected ${num(RS.q_expected, 2)}` : was('q_mean', 3)) : '',
      isNum(RS.rama_outliers_pct) ? tile('rama_outliers_pct', 'Rama outliers', `${num(RS.rama_outliers_pct, 2)} %`, ofN(RS.rama_outliers, RS.rama_residues)) : '',
      isNum(RS.rotamer_outliers_pct) ? tile('rotamer_outliers_pct', 'Rotamer outliers', `${num(RS.rotamer_outliers_pct, 2)} %`, ofN(RS.rotamer_outliers, RS.rotamer_residues)) : '',
      clashOf(RS)[1] === 'all-atom' ? tile('clashscore', 'Clashscore', num(clashOf(RS)[0], 2), 'MolProbity, all atoms') : clashOf(RS)[1] === 'heavy' ? tile('', 'Heavy-atom contacts', num(clashOf(RS)[0], 1), 'no clashscore') : '',
    ].filter(Boolean);
    const worst = (rep.worst || []).slice(0, 12), L = downloads();
    st.className = 'stage mr-lstage';
    // "All numbers" under the key numbers it completes (after the To check and Files cards it sat below a 1920 x 1080 window)
    st.innerHTML = `<div class="mrl" id="mrlight">
      <div class="mrl-open${routeEx && exOK ? ' resume' : ''}">
        ${exOK ? `<button type="button" class="go${routeEx ? ' mrl-hi' : ''}" id="mrlex" title="Exemplar: the model editor, with a fix queue, preview before accepting, whole-model runs, building and deposition checks - loads the map, the model and the editing process">Open in Exemplar</button>` : ''}
        <button type="button" class="${exOK ? '' : 'go'}" id="mrlview" title="the model in its map in 3D, with the per-residue strip, To check, Display and Plots - loads the map into the page">Show model in map</button>
        ${o.buildView && !o.active && window.CelerisStructorView ? '<button type="button" id="mrlbuildb" title="what each stage of the build found: slices with the C-alpha probability, the peaks, the links, the chains, the numbers and times">Build stages</button>' : ''}
        <span class="muted" id="mrled">${esc([what, isNum(RS.atoms) ? `${RS.atoms.toLocaleString()} atoms` : '', nres ? `${nres.toLocaleString()} residues` : '', isNum(RS.resolution_a) ? `${num(RS.resolution_a, 2)} Å` : ''].filter(Boolean).join(' · '))}</span>
        ${routeEx && exOK ? '<p class="mrl-note" id="mrlresume">Exemplar was open on this model (the address keeps it). <b>Open in Exemplar</b> resumes it: edits kept there are still there. Nothing loads before the click.</p>' : ''}
      </div>
      ${refine && (S.input || S.improvement) ? `<p class="mrl-imp">${summaryImprove(S) || esc(S.improvement || '')}</p>` : ''}
      ${tiles.length ? `<div class="mrl-ks">${tiles.join('')}</div>` : ''}
      ${warns.map(w => `<p class="mrl-warn">⚠ ${esc(w)}</p>`).join('')}
      <details class="mrl-all"><summary>All numbers</summary>${plainNumbers()}</details>
      <div class="mrl-cols">
        <section class="mrl-card"><h4>To check <span class="muted">lowest Q-score first, with what else is wrong · click one: the model in its map there</span></h4>
          ${worst.length ? `<div class="mr-tw"><table class="mr-t"><thead><tr><th>residue</th><th>Q</th><th>CC</th><th class="l">issues</th></tr></thead>
          <tbody>${worst.map(w => `<tr class="c" data-r="${w.i}" tabindex="0"><td>${esc(w.key)}</td><td>${num(w.q, 2)}</td><td>${num(w.cc, 2)}</td><td class="l">${esc((w.flags || []).join(', '))}</td></tr>`).join('')}</tbody></table></div>` : '<p class="muted">no residues listed in the report</p>'}
          ${LD && (LD.stretches || []).length ? `<p class="mrl-note">${(LD.stretches || []).length} low-density stretch${(LD.stretches || []).length === 1 ? '' : 'es'}${(LD.chains || []).some(c => c.flagged) ? `, <span class="g-bad">possibly misplaced: chain ${(LD.chains || []).filter(c => c.flagged).map(c => esc(c.chain)).join(', ')}</span>` : ''} (listed under Plots with the model in its map)</p>` : ''}</section>
        <section class="mrl-card"><h4>Files</h4>${L.length ? `<div class="mrl-dl">${L.map(x => `<a href="${o.file(x.p)}" download${x.title ? ` title="${esc(x.title)}"` : ''}>${esc(x.lab)}<span class="why">${esc(x.why)}</span></a>`).join('')}</div>` : '<p class="muted">none</p>'}
          <p class="mr-note">Model: ${esc(RS.model || '')}<br>Map: ${esc(RS.map || rep.map || '')}</p></section>
      </div>
      <section class="mrl-card" id="mrlbuild" hidden></section>
    </div>`;
    const bb = st.querySelector('#mrlbuildb');
    if (bb) bb.onclick = () => {                      // web/structorview.js: the job's structor_view/ files, mounted at the first click
      const box = st.querySelector('#mrlbuild'), on = box.hidden;
      box.hidden = !on; bb.classList.toggle('on', on);
      if (on && !box.dataset.mounted) { box.dataset.mounted = '1'; window.CelerisStructorView.mount(box, {job: j, api: o.api, file: o.file, running: false}); }
      if (on) box.scrollIntoView({block: 'nearest', behavior: 'smooth'});
    };
    const b = st.querySelector('#mrlex'), v = st.querySelector('#mrlview');
    const warm = which => { try { if (o.warm && o.warm[which]) o.warm[which](); } catch (e) { /* the click asks itself */ } };
    if (b) {
      b.onclick = () => openEx();
      // Hover can read the map. The editor claims the job when it opens with a browser attachment.
      for (const ev of ['pointerenter', 'focus']) b.addEventListener(ev, () => warm('map'), {once: true});
    }
    v.onclick = () => openView();
    for (const ev of ['pointerenter', 'focus']) v.addEventListener(ev, () => warm('map'), {once: true});
    st.querySelectorAll('tr[data-r]').forEach(r => {
      r.onclick = () => openView(+r.dataset.r);
      r.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); openView(+r.dataset.r); } };
    });
    // edits kept in Exemplar (state.json; GET status starts no editing process): said, so Open in Exemplar reads as resume
    if (exOK && o.api) o.api('/api/project/modelzone/status?job=' + encodeURIComponent(j.name)).then(r => {
      const e = st.querySelector('#mrled');
      if (r && r.edits > 0 && e && st._mrGen === gen) e.textContent += ` · ${r.edits} edit${r.edits === 1 ? '' : 's'} kept in Exemplar, not saved as a job yet`;
    }).catch(() => {});
  }
  const Q = s => st.querySelector(s);
  if (jobPage && Q('#ex5open')) Q('#ex5open').onclick = openEx;
  // Exemplar: its layout around these parts (they keep their ids, handlers and keys)
  let ex = null;
  const exCtx = {j, o, RS, R, rep, trace: () => trace, rIdx: k => rIdx(k), keyTi: k => tIdx(k) ?? -1,
    goTi: (ti, how) => { if (ti < 0) return; const i = rIdx(trace.residues.key[ti]); if (i !== undefined) choose(i, how === 'space' ? 'space' : how === 'quiet' ? 'back' : 'edit'); else if (goTo) goTo(ti, -1, how === 'space' ? 'centre' : how !== 'quiet'); },
    ramaShown: () => { try { drawRama(); } catch (e) { /* (before the plot exists) */ } },
    plotsShown: () => { try { if (!drawn.has('plots')) { drawn.add('plots'); drawFsc(); drawCmp(); figs(); } drawRes(); drawRama(); resizePlots(); } catch (e) { /* (before the plots exist) */ } },
    leave: () => { if (ex) ex.teardown(); if (ed) ed.close(); st._mrGen++; if (o.route) o.route.set(j.name, ''); if (o.route && o.route.want) o.route.want(j.name, 'view');
      mount(st, Object.assign({}, o, {exemplar: false, full: true})); }};      // (Exemplar's Job page: the model in its map, already loaded)
  if (exMode) { ex = EX.mount(st, exCtx); exCtx.ex = ex; }

  // ------------------------------------------------------------------ the workspace: compact header, the stage, the rest below
  const jpage = st.closest('.jpage');
  const head = jpage && jpage.querySelector('.jhead .acts');
  const mainEl = () => document.querySelector('#main');
  let alive = true, keys = null, ro = null;
  // what this page added outside itself and takes back when it is left (leaving: listeners on window / document, the
  // Maps panel) - gone() runs it once, from any of the page's handlers or its watch below
  const leaving = [];
  const gone = () => {
    if (alive && (!document.contains(st) || st._mrGen !== gen)) { alive = false; if (ex) ex.teardown(); window.removeEventListener('resize', fitSoon); if (keys) document.removeEventListener('keydown', keys); if (ro) ro.disconnect();
      for (const fn of leaving.splice(0)) { try { fn(); } catch (e) { /* gone already */ } }
      clearInterval(watch);
      if (document.body.classList.contains('mr-focus')) { document.body.classList.remove('mr-focus'); window.dispatchEvent(new Event('resize')); } }   // (another page: never left in focus)
    return !alive;
  };
  const watch = setInterval(gone, 2000);          // (a page left without any of its handlers running again)
  // the classic parts: the first one after the stage (key numbers / inputs, Results, What it made, the tabs)
  const below = () => jpage && [...jpage.children].find(c => c !== st && !c.classList.contains('jhead') && !c.classList.contains('mr-below') && c.offsetParent);
  const toBelow = () => { const m = mainEl(), b = below(); if (m && b) m.scrollTo({top: m.scrollTop + b.getBoundingClientRect().top - m.getBoundingClientRect().top - 4, behavior: 'smooth'}); };
  if (jpage) {
    jpage.classList.add('mrws');
    jpage.classList.remove('mrmore');
    if (!jpage.querySelector(':scope > .mr-below')) {
      st.insertAdjacentHTML('afterend', `<div class="mr-below"><button type="button" title="the job's results, what it made and what comes next, figures, log, settings, files (downloads) and inputs: below, the page scrolls">↓ Results, files, log, settings below</button></div>`);
      jpage.querySelector(':scope > .mr-below button').onclick = toBelow;
    }
  }
  if (head && !head.querySelector('#mr-more')) {
    head.insertAdjacentHTML('afterbegin', `<button id="mr-more" title="the job's results, figures, log, settings, files (downloads) and inputs, below the model">Files, log, settings ↓</button>`);
    const guide = jpage.querySelector('.jhead .sub .guidelink'); if (guide) head.prepend(guide);
    head.querySelector('#mr-more').onclick = toBelow;
  }
  if (head && head.querySelector('#mr-more')) {       // the files to take away, in the header (redrawn with the page)
    head.querySelectorAll('.mr-dl').forEach(x => x.remove());
    const L = downloads();
    if (L.length) {
      head.querySelector('#mr-more').insertAdjacentHTML('afterend', `<details class="menu mr-dl"><summary title="the model, the map it sits in and the other files of this job">Download ▾</summary><div class="menu-list">${L.map(x =>
        `<a href="${o.file(x.p)}" download${x.title ? ` title="${esc(x.title)}"` : ''}>${esc(x.lab)}<span class="why">${esc(x.why)}</span></a>`).join('')}</div></details>`);
    }
  }
  const fit_ = () => {
    if (gone()) return;
    if (!jpage) return;
    const m = mainEl();
    // the stage's top as at the top of the page (the page may be scrolled down to the classic parts), the line under it in view
    const top = st.getBoundingClientRect().top + (m ? m.scrollTop : 0);
    const hint = jpage.querySelector(':scope > .mr-below');
    const focus = document.body.classList.contains('mr-focus');
    st.style.setProperty('--ws-h', `${Math.max(420, Math.floor(window.innerHeight - top - 6 - (hint && !focus ? hint.offsetHeight + 4 : 0)))}px`);
    // the view draws at its box's size when it draws: a layout change in two steps (the panels gone, then this height) left
    // its canvas at the first step's height, the picture stretched and clicks off (focus mode): draw again now
    // and once the layout has settled
    const v = st._viewer;
    if (v && v.redraw) { requestAnimationFrame(() => v.redraw()); setTimeout(() => v.redraw(), 120); }
  };
  let fq = 0;
  const fitSoon = () => { if (!fq) fq = requestAnimationFrame(() => { fq = 0; fit_(); }); };
  window.addEventListener('resize', fitSoon);
  ro = new ResizeObserver(fitSoon);
  if (jpage) ro.observe(jpage.querySelector('.jhead') || jpage);
  fit_();

  // ------------------------------------------------------------------ side panel: fold, explain, tabs (remembered)
  const numEl = Q('#mrnum');
  const setFold = (v, keep = true) => { numEl.classList.toggle('fold', v); Q('#mrnumh').setAttribute('aria-expanded', !v); if (keep) ls('celeris-mr-numfold', v ? '1' : '0'); };
  setFold(ls('celeris-mr-numfold') === '1');
  Q('#mrnumh').onclick = () => setFold(!numEl.classList.contains('fold'));
  {                                                  // Numbers' share of the side panel (the divider under it)
    const side = st.querySelector('.mr-side'), split = Q('#mrsplit');
    const setH = (v, keep = true) => { const h = Math.max(12, Math.min(75, Math.round(v))); side.style.setProperty('--mr-numh', h + '%'); split.setAttribute('aria-valuenow', h); if (keep) ls('celeris-mr-numh', String(h)); return h; };
    let numH = setH(+ls('celeris-mr-numh') || 38, false), drag = null;
    if (split && side) {
      split.onpointerdown = e => { if (e.button !== 0) return; drag = [e.clientY, numEl.getBoundingClientRect().height]; split.setPointerCapture(e.pointerId); split.classList.add('dragging'); e.preventDefault(); };
      split.onpointermove = e => { if (drag) numH = setH(100 * (drag[1] + e.clientY - drag[0]) / Math.max(1, side.clientHeight)); };
      split.onpointerup = split.onpointercancel = () => { drag = null; split.classList.remove('dragging'); };
      split.onkeydown = e => { if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); numH = setH(numH + (e.key === 'ArrowUp' ? -4 : 4)); } };
    }
  }
  const setExp = v => { numEl.classList.toggle('explain', v); Q('#mrxp').classList.toggle('on', v); ls('celeris-mr-explain', v ? '1' : '0'); };
  setExp(ls('celeris-mr-explain') === '1');
  Q('#mrxp').onclick = () => setExp(!numEl.classList.contains('explain'));
  if (Q('#mrif')) Q('#mrif').onclick = () => o.interfaces();
  if (Q('#mrux')) Q('#mrux').onclick = () => o.unexplained();      // (dash.js: this model's Find unexplained density job, or its form)
  if (Q('#mrlig')) Q('#mrlig').onclick = () => o.ligands();         // (dash.js: this model's Ligand report job, or its form)       // (dash.js: this model's Interfaces job, or its form)
  st.querySelectorAll('.mr-wl').forEach(b => b.onclick = () => b.classList.toggle('open'));
  const tabKey = `celeris-mr-tab-${j.type}`;
  let tabNow = '', ed = null, edRange = null;       // model editing (web/modeledit.js): the Edit tab, a range chosen in the strip
  const drawn = new Set();
  const showTab = k => {
    if (!tabsOf.some(t => t[0] === k)) k = tabsOf[0][0];
    st.querySelectorAll('[data-tab]').forEach(b => { const x = b.dataset.tab === k; b.classList.toggle('on', x); b.setAttribute('aria-selected', x); });
    st.querySelectorAll('[data-pane]').forEach(p => p.classList.toggle('on', p.dataset.pane === k));
    st.querySelector('.v3visual-toggle')?.setAttribute('aria-expanded',String(k==='display'));
    ls(tabKey, k);
    tabNow = k; if (ed) ed.show(k === 'edit');
    if (k === 'edit' && ed && !st._edSurf) {             // editing: atoms inside a solid surface are hidden - Mesh, once
      st._edSurf = 1; const on_ = st.querySelector('[data-ms].on'), m = st.querySelector('[data-ms="mesh"]');
      if (on_ && on_.dataset.ms === 'solid' && m) m.click();
    }
    if (k === 'build' && !drawn.has('build')) {          // web/structorview.js: what each stage found (the job's structor_view/ files)
      drawn.add('build'); window.CelerisStructorView.mount(Q('#mrbuild'), {job: j, api: o.api, file: o.file, compact: true, running: false});
    }
    if (k === 'plots') { if (!drawn.has('plots')) { drawn.add('plots'); drawFsc(); drawCmp(); figs(); } drawRama(); resizePlots(); }
  };
  st.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => showTab(b.dataset.tab));

  // ------------------------------------------------------------------ plots
  // Plotly (4.6 MB) is asked for here and not waited for: the page went on only once it had come and started, so
  // the map request and the model's programs - the 3D view - began after it. A plot drawn before it has come is
  // drawn when it comes (plotLater, each plot once)
  let P = null;
  const plotsWaiting = new Set();
  const plotsCame = (window.CelerisPlots ? window.CelerisPlots.plotly().catch(() => null) : Promise.resolve(null)).then(p => {
    P = p;
    if (P && !gone()) for (const fn of [...plotsWaiting]) { try { fn(); } catch (e) { console.warn(e); } }
    plotsWaiting.clear();
    return p;
  });
  const plotLater = fn => { if (!P) plotsWaiting.add(fn); return !P; };
  st._plotsCame = plotsCame;                              // (tests, measurements)
  const T = o.theme;
  const plots = [];
  let sel = -1, ov = null, goTo = null, goBack = null, levelWheel = () => {}, clipWheel = () => {}, toggleFocus = () => {};
  let tpad = ls('celeris-mr-touchpad') === '1';         // touchpad mode (modelview.js touchpadWheel), per browser
  const resizePlots = () => plots.forEach(h => { if (P && h.isConnected && h.offsetParent) try { P.Plots.resize(h); } catch (e) {} });
  // x positions of the strip: chain after chain with a gap of 10 (all chains); the residue numbers (one chain)
  let xs = [];
  const sequencePositions = () => { xs = new Array(nres); let pos = 0; for (const c of chains) { for (let i = 0; i < nres; i++) if (R.chain[i] === c) xs[i] = pos++; pos += 10; } };
  sequencePositions();
  const xOf = (i, ch) => ch && R.num && isNum(+R.num[i]) ? +R.num[i] : xs[i];
  const bad = i => (R.rama && R.rama[i] === 0) || (R.clashes && R.clashes[i] > 0);
  // the per-residue change against the input / earlier model: key -> {dq, dcc, geom}
  const delta = new Map();
  const setDelta = c => { delta.clear(); if (!c || !c.residues) return; const K = c.residues.key || [];
    K.forEach((k, n) => delta.set(k, {dq: c.residues.dq ? c.residues.dq[n] : null, dcc: c.residues.dcc ? c.residues.dcc[n] : null, geom: c.residues.geom ? c.residues.geom[n] : []})); };
  setDelta(cmp);
  let metric = ls('celeris-mr-metric') || 'qcc';
  if (!metrics.some(m => m[0] === metric)) metric = 'qcc';
  const valOf = (i, m) => {
    if (m === 'q') return R.q ? R.q[i] : null;
    if (m === 'cc') return R.cc ? R.cc[i] : null;
    const d = delta.get(R.key[i]);
    if (m === 'dq') return d && d.dq != null ? d.dq : null;
    if (m === 'qin') return d && d.dq != null && R.q && R.q[i] != null ? +(R.q[i] - d.dq).toFixed(4) : null;
    return null;
  };
  const hovOf = i => { const d = delta.get(R.key[i]);
    return `${esc(R.key[i])}<br>Q ${num(R.q[i], 2)} · CC ${num(R.cc[i], 2)}${R.b ? ` · B ${num(R.b[i], 0)}` : ''}${R.localres ? ` · local ${num(R.localres[i], 1)} Å` : ''}${d && d.dq != null ? `<br>ΔQ ${d.dq >= 0 ? '+' : ''}${num(d.dq, 3)}${d.geom && d.geom.length ? ' · ' + esc(d.geom.join(', ')) : ''}` : ''}`; };
  let resPending = false;
  const drawRes = () => {
    if (plotLater(drawRes)) return;
    const host = Q('#mrres'); if (!P || !host) return;
    // not shown (Exemplar keeps the strip in its Plots tab; plotsShown draws it): a plot nobody sees was 0.2-0.6 s of the
    // main thread at every start and every residue chosen
    if (!host.getClientRects().length) { resPending = true; return; }
    resPending = false;
    const ch = Q('#mrch').value;
    const byChain = ch ? [ch] : chains;
    const tr_ = [];
    const lines = metric === 'qcc' ? ['q', 'cc'] : [metric];
    byChain.forEach((c, k) => {
      const ii = [...Array(nres).keys()].filter(i => R.chain[i] === c);
      const col = SER[(chains.indexOf(c)) % SER.length];
      lines.forEach((m, li) => {
        const jj = ii.filter(i => valOf(i, m) != null);
        tr_.push({type: 'scattergl', mode: m === 'dq' ? 'markers' : 'lines+markers', x: jj.map(i => xOf(i, ch)), y: jj.map(i => valOf(i, m)), customdata: jj,
          name: byChain.length > 1 ? `${c}` : {q: 'Q-score', cc: 'CC', qin: 'Q input', dq: 'ΔQ'}[m], showlegend: false,
          line: {width: 1, color: col}, opacity: li ? 0.45 : 1,
          marker: {size: m === 'dq' ? 4 : 3, color: m === 'dq' ? jj.map(i => { const v = valOf(i, 'dq'); return v > 0.05 ? '#199e70' : v < -0.05 ? '#ec835a' : T.ink3; }) : col},
          text: jj.map(hovOf), hovertemplate: '%{text}<extra></extra>'});
      });
    });
    const bm = metric === 'qcc' ? 'q' : metric;
    const bi = [...Array(nres).keys()].filter(i => (!ch || R.chain[i] === ch) && bad(i) && valOf(i, bm) != null);
    if (bi.length && bm !== 'dq') tr_.push({type: 'scattergl', mode: 'markers', x: bi.map(i => xOf(i, ch)), y: bi.map(i => valOf(i, bm)), customdata: bi, name: 'outlier / clash', showlegend: false, marker: {symbol: 'x', size: 6, color: '#ec835a'}, hoverinfo: 'skip'});
    const shapes = [];
    if ((bm === 'q' || bm === 'qin') && RS.q_expected !== undefined) shapes.push({type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: RS.q_expected, y1: RS.q_expected, line: {dash: 'dot', width: 1, color: T.ink3}});
    if (bm === 'dq') shapes.push({type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: {width: 1, color: T.ink3}});
    if (edRange && (!ch || R.chain[edRange[0]] === ch)) shapes.push({type: 'rect', x0: xOf(edRange[0], ch) - 0.5, x1: xOf(edRange[1], ch) + 0.5, yref: 'paper', y0: 0, y1: 1, line: {width: 0}, fillcolor: 'rgba(255,90,209,0.18)'});
    if (sel >= 0 && (!ch || R.chain[sel] === ch)) {
      const x = xOf(sel, ch), y = valOf(sel, bm);
      shapes.push({type: 'line', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: {width: 1.5, color: '#F2B33D'}});
      if (y != null) tr_.push({type: 'scatter', mode: 'markers', x: [x], y: [y], showlegend: false, hoverinfo: 'skip', marker: {symbol: 'circle-open', size: 13, line: {width: 2}, color: '#F2B33D'}});
    }
    let ticks = !ch && chains.length > 1 && chains.length <= 40 ? chains.map(c => { const ii = [...Array(nres).keys()].filter(i => R.chain[i] === c); return [ii.length ? xs[ii[Math.floor(ii.length / 2)]] : 0, c]; }) : null;
    if (ticks) {                                      // short chains side by side: only labels at least ~16 px apart
      ticks.sort((a, b) => a[0] - b[0]);
      const span = Math.max(1, ticks[ticks.length - 1][0] - ticks[0][0]), gap = span * 16 / Math.max(100, (host.clientWidth || 400) - 48);
      let last = -Infinity;
      ticks = ticks.filter(t => { if (t[0] - last < gap) return false; last = t[0]; return true; });
    }
    const lay = o.plotLayout(T, '', {height: host.clientHeight || 118, margin: {l: 40, r: 8, t: 4, b: 18}, shapes, showlegend: false, hovermode: 'x', dragmode: false,
      xaxis: {tickvals: ticks ? ticks.map(t => t[0]) : undefined, ticktext: ticks ? ticks.map(t => t[1]) : undefined, tickfont: {size: 10}, zeroline: false},
      yaxis: bm === 'dq' ? {tickfont: {size: 10}, title: {text: 'ΔQ', font: {size: 10.5}}, zeroline: false} : {range: [-0.2, 1.02], tickfont: {size: 10}, title: {text: metric === 'qcc' ? 'Q · CC' : bm === 'cc' ? 'CC' : 'Q', font: {size: 10.5}}, zeroline: false}});
    P.react(host, tr_, lay, {displaylogo: false, responsive: true, displayModeBar: false});
    if (!host._mr) { host._mr = 1; host.on('plotly_click', ev => { const p = ev.points && ev.points[0]; if (p && p.customdata === undefined) return;
      if (ev.event && ev.event.shiftKey && ed && sel >= 0 && R.chain[+p.customdata] === R.chain[sel]) return pickRange(sel, +p.customdata);
      choose(+p.customdata, 'strip'); }); plots.push(host); }
  };
  const pickRange = (a, b) => {                       // Shift-click in the strip: the residues from the chosen one to here
    const lo = Math.min(a, b), hi = Math.max(a, b), ii = [];
    for (let i = lo; i <= hi; i++) if (R.chain[i] === R.chain[a]) ii.push(i);
    edRange = [lo, hi];
    ed.range(ii.map(i => tIdx(R.key[i])).filter(x => x !== undefined));
    if (tabNow !== 'edit') showTab('edit');
    drawRes();
  };
  const drawFsc = () => {
    if (plotLater(drawFsc)) return;
    const host = Q('#mrfsc'); if (!P || !host || !rep.fsc) return;
    const box = rep.box_a, lab = {map_model_masked: 'map vs model (model mask)', map_model: 'map vs model (unmasked)', work_masked: 'work half vs model', free_masked: 'free half vs model', half1_masked: 'half 1 vs model', half2_masked: 'half 2 vs model', expected_map_model: 'expected (from the half maps)', half_maps_masked: 'half maps'};
    const tr_ = Object.entries(rep.fsc).filter(([k]) => lab[k]).map(([k, c], i) => ({type: 'scatter', mode: 'lines', name: lab[k], x: c.map((_, s) => s / box), y: c,
      line: {width: k === 'map_model_masked' ? 2.2 : 1.4, dash: k === 'expected_map_model' ? 'dot' : k === 'map_model' ? 'dash' : 'solid', color: SER[i % SER.length]},
      hovertemplate: `${lab[k]}<br>%{customdata:.2f} Å · %{y:.3f}<extra></extra>`, customdata: c.map((_, s) => s ? box / s : null)}));
    const shapes = [0.5, 0.143].map(y => ({type: 'line', xref: 'paper', x0: 0, x1: 1, y0: y, y1: y, line: {dash: 'dot', width: 1, color: T.ink3}}));
    const nyq = 1 / (2 * (rep.apix || 1));
    const tv = [20, 10, 6, 4, 3, 2.5, 2].filter(d => 1 / d <= nyq * 1.001);
    // (no x title: the ticks say Å; the legend right under them - a title there was overlapped by the legend)
    P.react(host, tr_, o.plotLayout(T, '', {height: host.clientHeight || 260, margin: {l: 44, r: 8, t: 8, b: 30}, shapes, legend: {orientation: 'h', x: 0, y: -0.1, yanchor: 'top', font: {size: 10}},
      xaxis: {range: [0, nyq], tickvals: tv.map(d => 1 / d), ticktext: tv.map(d => d + ' Å')}, yaxis: {range: [-0.05, 1.02], title: {text: 'FSC'}}}),
      {displaylogo: false, responsive: true});
    plots.push(host);
  };
  // the points by class of the Ramachandran check (favoured / allowed / outlier) over the reference's favoured and allowed
  // contour lines (/api/project/ramaref: Top8000; no density fill), one residue class at a time (All: the general
  // class's lines); the chosen residue as Coot marks it: a large square in its region's colour, named
  let ramaCls = 'all';
  const ramaRefs = {};
  const ramaRef = c => ramaRefs[c] || (ramaRefs[c] = o.api('/api/project/ramaref?cls=' + c).catch(() => null));
  Q('#mrramac') && Q('#mrramac').querySelectorAll('[data-rc]').forEach(b => b.onclick = () => {
    ramaCls = b.dataset.rc; Q('#mrramac').querySelectorAll('[data-rc]').forEach(x => x.classList.toggle('on', x === b)); drawRama(); });
  const RAMA_CUR = {2: '#2fbf71', 1: '#f2b33d', 0: '#e5484d'};
  const drawRama = async () => {
    if (plotLater(drawRama)) return;
    const host = Q('#mrrama'); if (!P || !host || !R.phi || !host.offsetParent) return;
    const cls = ramaCls, inCls = i => cls === 'all' || R.rama_class[i] === cls;
    const ref = await ramaRef(cls === 'all' ? 'general' : cls);
    if (cls !== ramaCls || !host.offsetParent) return;
    const groups = [[2, 'favoured', T.ink3, 4], [1, 'allowed', '#fab219', 5], [0, 'outlier', '#ec835a', 8]];
    const lines = ref && ref.z ? [{type: 'contour', x: ref.phi, y: ref.psi, z: ref.z, showscale: false, hoverinfo: 'skip', showlegend: false,
      contours: {coloring: 'none', start: ref.allowed, end: ref.favoured, size: ref.favoured - ref.allowed}, line: {color: T.ink3, width: 1, smoothing: 1}}] : [];
    const tr_ = lines.concat(groups.map(([v, name, col, sz]) => { const ii = [...Array(nres).keys()].filter(i => R.rama[i] === v && R.phi[i] != null && inCls(i));
      return {type: 'scattergl', mode: 'markers', name: `${name} (${ii.length})`, x: ii.map(i => R.phi[i]), y: ii.map(i => R.psi[i]), customdata: ii,
        marker: {size: sz, color: col, symbol: v === 0 ? 'x' : 'circle'},
        text: ii.map(i => `${esc(R.key[i])} (${R.rama_class[i]})`), hovertemplate: '%{text}<br>φ %{x:.0f}° ψ %{y:.0f}°<extra></extra>'}; }));
    // the chosen residue: its angles now (an edit moves them: ex.ramaNow, the editor's trace), else the job's
    const now = ex && ex.ramaNow ? ex.ramaNow() : null;
    const cur = now && isNum(now.phi) && isNum(now.psi) ? now : sel >= 0 && R.phi[sel] != null ? {phi: R.phi[sel], psi: R.psi[sel], rama: R.rama[sel], key: R.key[sel]} : null;
    if (cur) {
      const col = RAMA_CUR[cur.rama] || '#9aa3ad', lab = String(cur.key || '').replace(/:/g, ' ');
      tr_.push({type: 'scatter', mode: 'markers+text', x: [cur.phi], y: [cur.psi], hoverinfo: 'skip', showlegend: false, cliponaxis: false,
        text: [lab], textposition: cur.phi > 90 ? 'middle left' : 'middle right', textfont: {size: 11, color: col},
        marker: {symbol: 'square', size: 13, color: col, line: {width: 2, color: T.ink || '#ffffff'}}});
    }
    // (the legend under the axis title, with its own room: they overlapped in a narrow panel)
    P.react(host, tr_, o.plotLayout(T, '', {height: host.clientHeight || 300, margin: {l: 46, r: 10, t: 8, b: 64}, legend: {orientation: 'h', x: 0, y: -0.26, yanchor: 'top', font: {size: 10}},
      xaxis: {range: [-180, 180], dtick: 90, title: {text: 'φ (°)', standoff: 4}}, yaxis: {range: [-180, 180], dtick: 90, title: {text: 'ψ (°)', standoff: 2}}}),
      {displaylogo: false, responsive: true});
    if (!host._mr) { host._mr = 1; host.on('plotly_click', ev => { const p = ev.points && ev.points[0]; if (p && p.customdata !== undefined) choose(+p.customdata, 'rama'); }); plots.push(host); }
  };
  const drawCmp = () => {
    if (plotLater(drawCmp)) return;
    const host = Q('#mrcmp'); if (!P || !host || !cmp) return;
    const K = cmp.residues.key, dq = cmp.residues.dq;
    const ii = K.map((k, i) => [keyIdx.get(k), dq[i], k]).filter(x => x[0] !== undefined && x[1] != null);
    P.react(host, [{type: 'scattergl', mode: 'markers', x: ii.map(x => xs[x[0]]), y: ii.map(x => x[1]), customdata: ii.map(x => x[0]), text: ii.map(x => x[2]),
      marker: {size: 4, color: ii.map(x => x[1] > 0.05 ? '#199e70' : x[1] < -0.05 ? '#ec835a' : T.ink3)}, hovertemplate: '%{text}<br>ΔQ %{y:+.3f}<extra></extra>'}],
      o.plotLayout(T, '', {height: host.clientHeight || 260, margin: {l: 48, r: 8, t: 8, b: 30}, showlegend: false, shapes: [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0, y1: 0, line: {width: 1, color: T.ink3}}],
        xaxis: {title: {text: 'residue (chain after chain)'}}, yaxis: {title: {text: 'ΔQ (this − earlier)'}}}), {displaylogo: false, responsive: true});
    host.on('plotly_click', ev => { const p = ev.points && ev.points[0]; if (p && p.customdata !== undefined) choose(+p.customdata, 'cmp'); });
    plots.push(host);
  };
  const figs = () => {
    // multi-panel figures as interactive plots only where they have room (a narrow card - Exemplar's panes - squeezed
    // their tick labels over the axis titles): else the picture
    const one = (id, name) => { const el = Q(id), x = f(name); if (!el || !x) return;
      const w = el.clientWidth || (el.parentElement && el.parentElement.clientWidth) || 0;
      if (o.drawFigure && w >= 560) o.drawFigure(el, x, j); else el.innerHTML = `<img src="${o.file(x.path)}" alt="${esc(name)}">`; };
    one('#mrbfig', 'bfactor_localres.png'); one('#mrsfig', 'search.png'); one('#mrefig', 'emringer.png');
  };
  new ResizeObserver(resizePlots).observe(Q('#mrws'));

  // ------------------------------------------------------------------ going to a residue: strip, lists, fields, the view
  const curText = i => { const d = delta.get(R.key[i]);
    return `<b>${esc(String(R.key[i]).replace(/:/g, ' '))}</b> · Q ${num(R.q[i], 2)} · CC ${num(R.cc[i], 2)}${R.b ? ` · B ${num(R.b[i], 0)}` : ''}${R.localres ? ` · ${num(R.localres[i], 1)} Å local` : ''}${d && d.dq != null ? ` · <span class="${d.dq > 0.05 ? 'better' : d.dq < -0.05 ? 'worse' : ''}">ΔQ ${d.dq >= 0 ? '+' : '−'}${Math.abs(d.dq).toFixed(2)}</span>` : ''}${(() => { const x = bads.find(y => y.i === i); return x ? ` · <span class="${isBad(x) ? 'g-bad' : 'g-warn'}">${esc(x.why.join(', '))}</span>` : ''; })()}`; };
  const choose = (i, from) => {
    wholeShown = false;
    if (i < 0 || i >= nres) return;
    sel = i;
    if (edRange) { edRange = null; if (ed) ed.range([]); }
    const chs = Q('#mrch');
    if (chs.value && R.chain[i] !== chs.value) chs.value = R.chain[i];          // the strip follows the residue's chain
    st.querySelectorAll('.mr-t tr.c[data-r]').forEach(tr => tr.classList.toggle('on', +tr.dataset.r === i));
    if (Q('#mogc')) Q('#mogc').value = R.chain[i];
    Q('#mogr').value = R.num ? R.num[i] : String(R.key[i]).split(':')[1] || '';
    Q('#mogr').setCustomValidity('');
    Q('#mrcur').innerHTML = curText(i);
    st.querySelectorAll('#mobad button').forEach(b => { const x = +b.dataset.i === i; b.classList.toggle('on', x);
      if (x && from !== 'list') { const l = b.closest('.mr-pane'); if (l && l.classList.contains('on')) b.scrollIntoView({block: 'nearest'}); } });   // the list scrolls on its own
    if (ov && trace && goTo) goTo(tIdx(R.key[i]) ?? -1, i, from === 'space' ? 'centre' : from === 'back' ? false : !(tabNow === 'edit' && from === '3d'));   // editing: a click chooses, the view stays
    if (from !== '3d') { const h = Q('#mrv3'), r = h && h.getBoundingClientRect(); if (r && (r.top < 0 || r.bottom > innerHeight)) h.scrollIntoView({block: 'nearest', behavior: 'smooth'}); }
    st._sel = i;                                         // (for tests: the chosen residue)
    drawRes();
    if (from !== 'rama') drawRama();
  };
  st._choose = k => choose(k, 'list');                 // (for tests: choosing a residue)
  Q('#mrch').onchange = drawRes;
  const onM = v => st.querySelectorAll('[data-mt]').forEach(b => { const x = b.dataset.mt === v; b.classList.toggle('on', x); b.setAttribute('aria-checked', x); });
  st.querySelectorAll('[data-mt]').forEach(b => b.onclick = () => { metric = b.dataset.mt; ls('celeris-mr-metric', metric); onM(metric); drawRes(); });
  onM(metric);
  st.querySelectorAll('.mr-t tr.c[data-r]').forEach(tr => tr.onclick = () => choose(+tr.dataset.r, 'table'));
  st.querySelectorAll('.mr-t tr.c[data-ch]').forEach(tr => tr.onclick = () => { Q('#mrch').value = tr.dataset.ch; drawRes(); });
  st.querySelectorAll('tr.c[data-cp]').forEach(tr => tr.onclick = () => { const x = copies[+tr.dataset.cp - 1]; if (x && x.chains && x.chains[0] && chains.includes(x.chains[0])) { Q('#mrch').value = x.chains[0]; drawRes(); } });
  // stepping: along the residues without the waters (report order: chain after chain), or through the list to check
  const isWater = i => /^(HOH|WAT|H2O|DOD|SOL)$/.test(String(R.name ? R.name[i] : String(R.key[i]).split(':').pop()).trim());
  const steps = [...Array(nres).keys()].filter(i => !isWater(i));
  const stepPos = new Map(steps.map((i, k) => [i, k]));
  const step = (d, from = 'step') => {
    if (!steps.length) return;
    const k = sel < 0 ? (d > 0 ? 0 : steps.length - 1) : Math.max(0, Math.min(steps.length - 1, (stepPos.get(sel) ?? 0) + d));
    choose(steps[k], from);
  };
  Q('#moprev').onclick = () => step(-1); Q('#monext').onclick = () => step(1);
  const jump = () => {
    if (!GEO) return;
    const c = Q('#mogc').value, t = Q('#mogr').value;
    const i = GEO.findResidue(R.key, c, t);
    Q('#mogr').setCustomValidity(i < 0 && t ? 'no such residue' : '');
    if (i >= 0) choose(i, 'go');
    else Q('#mogr').reportValidity();
  };
  Q('#mogr').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); jump(); } };
  Q('#mogc').onchange = () => { if (Q('#mogr').value) jump(); };

  // ------------------------------------------------------------------ To check: by what is wrong; got worse (against the input / an earlier model)
  // every per-residue outlier the Numbers count, by the report's own rules (modelgeom badResidues = modelgeom.py
  // residue_problems), one chip per kind; the minor kinds (Ramachandran allowed, cis-Pro: listed, not problems) have their
  // chip but are never in All. Above the list, the whole model's numbers outside their range (modelProblems: Rama-Z,
  // rmsZ, clash score), with the residues behind a negative Rama-Z
  const restrainedBy = refine ? j.name : RS.restrained_with_same_reference;
  let bads = GEO ? GEO.badResidues(R, RS.q_expected ?? null) : [];
  const modelItems = GEO && GEO.modelProblems ? GEO.modelProblems(RS, !!restrainedBy, R) : [];
  let worse = [];
  const setWorse = () => {
    worse = [];
    for (const [k, d] of delta) {
      const i = keyIdx.get(k); if (i === undefined || isWater(i)) continue;
      const why = [];
      if (d.dq != null && d.dq < -0.05) why.push(`Q −${Math.abs(d.dq).toFixed(2)}`);
      (d.geom || []).forEach(g => why.push(g));
      if (why.length) worse.push({i, key: k, q: R.q[i], dq: d.dq, why, kinds: ['worse']});
    }
    worse.sort((a, b) => (a.dq ?? 0) - (b.dq ?? 0));
  };
  setWorse();
  const lowList = (R.low_density || []).map((v, i) => v ? {i, key: R.key[i], q: R.q ? R.q[i] : null, why: [`low density (${num((R.dens_rel || [])[i], 2)} of the median)`], kinds: ['lowdens']} : null).filter(Boolean);
  let badKind = ls('celeris-mr-check') || 'all', wk = -1;
  const MINOR = GEO ? GEO.MINOR : new Set(['ramaa', 'cispro']);
  const isBad = b => b.kinds.some(k => !MINOR.has(k));      // (a minor kind alone is not a problem: its own filter)
  const filters = () => {
    const nk = GEO ? GEO.problemCounts(bads) : {};
    return [['all', 'All', bads.filter(isBad).length, 'every residue with a problem (the minor kinds - Ramachandran allowed, cis-Pro - under their own filters)'],
      ...(modelItems.length ? [['model', 'Whole model', modelItems.length, 'the whole model\'s numbers outside their accepted range: Rama-Z |z| > 2, bond / angle rmsZ > 1, clashscore > 10']] : []),
      ...(GEO ? GEO.PROBLEMS : []).filter(([k]) => nk[k] || k === badKind).map(([k, l, h]) => [k, l, nk[k] || 0, h]),
      ...(lowList.length ? [['lowdens', 'Low density', lowList.length, 'residues in low-density stretches (backbone density under a fifth of the model\'s median over five or more residues): disordered, absent from the map, or misplaced - nothing is removed']] : []),
      ...(delta.size ? [['worse', 'Got worse', worse.length, refine ? 'Q down by > 0.05 against the input model, or its geometry worse (Ramachandran class, clashes, a new bond / angle outlier, a new cis peptide)' : 'Q down by > 0.05 against the earlier model, or its geometry worse']] : [])];
  };
  const badNow = () => badKind === 'worse' ? worse : badKind === 'lowdens' ? lowList : badKind === 'model' ? [] : badKind === 'all' ? bads.filter(isBad) : bads.filter(b => b.kinds.includes(badKind));
  const drawFilt = () => {
    const el = Q('#mrfilt'); const F = filters();
    if (badKind === 'geometry') badKind = 'bond';              // (the older filter's name)
    if (!F.some(x => x[0] === badKind)) badKind = 'all';
    el.innerHTML = F.map(([k, l, n, t]) => `<button type="button" data-mb="${k}" title="${esc(t)}" class="${k === badKind ? 'on' : ''}">${l} ${n}</button>`).join('');
    el.querySelectorAll('[data-mb]').forEach(b => b.onclick = () => { badKind = b.dataset.mb; ls('celeris-mr-check', badKind); wk = -1; drawFilt(); drawBad(); });
  };
  // what the edits made of a residue of the list (the Edit tab's checks, open / fixed / new): '' before they ran or when it is not there
  const edStatus = i => {
    const P = ed && ed.problems; if (!P || !P.size) return '';
    const ti = tIdx(R.key[i]), it = ti === undefined ? null : P.get(ti); if (!it) return '';
    return it.items.some(x => x.status === 'new') ? 'new' : it.items.some(x => x.status === 'open') ? '' : 'fixed';
  };
  const drawBad = () => {
    const el = Q('#mobad'); if (!el) return;
    const L = badNow(), go = ed ? ' · click: edit it (the Edit tab opens on it with the fix to try)' : '';
    const fixOf = b => { const F = GEO && b.items ? GEO.fixesFor(b.items) : []; return F.length ? ` · fix to try first: ${F[0].label.toLowerCase()} - ${F[0].reason}` : ''; };
    const M = badKind === 'all' || badKind === 'model' ? modelItems : [];
    const mHtml = M.map(m => `<div class="mr-mi" title="${esc(m.text)}"><b>${esc(m.label)} ${esc(String(m.value))}</b><span>${esc(m.text)}</span><span class="fx">Fix: ${esc(m.fix)}</span>${m.residues.length ? `<span class="rs">${m.residues.map(k => { const i = keyIdx.get(k); return i === undefined ? '' : `<a role="button" tabindex="0" data-mi="${i}">${esc(String(k).replace(/:/g, ' '))}</a>`; }).join(' ')}</span>` : ''}</div>`).join('');
    el.innerHTML = mHtml + (L.slice(0, 600).map(b => { const s_ = edStatus(b.i);
      return `<button type="button" data-i="${b.i}" class="${s_}" title="${esc(b.why.join(', '))}${b.q != null ? ` · Q ${num(b.q, 2)}` : ''}${esc(fixOf(b))}${s_ === 'fixed' ? ' · fixed by the edits' : s_ === 'new' ? ' · the edits made a new problem here' : ''}${go}"><b>${esc(String(b.key).replace(/:/g, ' '))}</b><span>${esc(b.why.join(', '))}${s_ ? `<em class="mr-st">${s_}</em>` : ''}</span><i>${b.q != null ? 'Q ' + num(b.q, 2) : ''}</i></button>`; }).join('')
      + (L.length > 600 ? `<p class="muted" style="margin:6px 9px;font-size:12px">and ${L.length - 600} more (n / p go through all)</p>` : '')) || '<p class="muted" style="margin:8px 9px;font-size:12px">none</p>';
    el.querySelectorAll('button[data-i]').forEach(b => { if (+b.dataset.i === sel) b.classList.add('on');
      b.onclick = () => { const i = +b.dataset.i; wk = L.findIndex(x => x.i === i); if (ed) editAt(i, (L[wk] || {}).why); else choose(i, 'list'); }; });
    el.querySelectorAll('[data-mi]').forEach(a => { const go_ = () => choose(+a.dataset.mi, 'list'); a.onclick = go_; a.onkeydown = e => { if (e.key === 'Enter') go_(); }; });
    const c = Q('#mrtn-check'); if (c) c.textContent = L.length + M.length;
  };
  drawFilt(); drawBad();
  // a click in the list on a page that edits: the Edit tab (its editing process started if it is not running), the residue
  // chosen and centred there, its row in the Edit tab's Problems with the fix to try first (modeledit.js problem); an edit
  // waiting for Accept / Reject stays as it is
  const editAt = (i, why) => {
    if (tabNow !== 'edit') showTab('edit');
    choose(i, 'list');
    const ti = tIdx(R.key[i]);
    if (ed && ti !== undefined) ed.problem(ti, (why || []).join(', '));
  };
  // a number flagged orange / red in Numbers opens To check on the residues behind it (its kind by the row's label)
  const KIND_OF = [[/ramachandran favoured/i, 'ramaa'], [/rama-z/i, 'model'], [/cablam/i, 'cablam'], [/rotamer/i, 'rotamer'], [/rama/i, 'rama'],
    [/cβ|c-beta|cbeta/i, 'cbeta'], [/clash/i, 'clash'], [/cis/i, 'cis'], [/missing|lacking/i, 'missing'], [/angle outlier/i, 'angle'],
    [/bond|angle|rmsd|rmsz|geometry/i, 'bond'], [/q-score|\bq\b|cc_|fsc|inside|correlation/i, 'q']];
  const numBox = Q('#mrnum');
  if (numBox) numBox.addEventListener('click', e => {
    const v = e.target.closest('.g-warn, .g-bad'); if (!v || !numBox.contains(v)) return;
    const row = v.closest('.mr-kc, tr'), lab = row ? ((row.querySelector('.l, td') || row).textContent || '') : '';
    const hit = KIND_OF.find(([re]) => re.test(lab)), F = filters(), has = k_ => F.some(x => x[0] === k_ && x[2] > 0);
    let k = hit ? hit[1] : 'all';
    if (k === 'bond' && !has('bond') && has('angle')) k = 'angle';
    badKind = has(k) ? k : 'all'; ls('celeris-mr-check', badKind); wk = -1;
    showTab('check'); drawFilt(); drawBad();
    if (badNow().length) walk(1);                  // and the worst of them in the view
  });
  const walk = d => { const L = badNow(); if (!L.length) return; const c = L.findIndex(b => b.i === sel); if (c >= 0) wk = c; wk = wk < 0 ? (d > 0 ? 0 : L.length - 1) : (wk + d + L.length) % L.length; choose(L[wk].i, 'worst'); };

  // the task in one line: what the refinement did to the fit to the map (CC_mask and Q, input → refined) and the first
  // kind of residue problem to inspect, linked to its To check filter. An outlier is not necessarily an error: it is
  // where to look in the density.
  const TASK_KINDS = [['rama', 'Ramachandran outlier'], ['rotamer', 'rotamer outlier'], ['clash', 'clashing residue'], ['cbeta', 'Cβ deviation'],
    ['cis', 'non-proline cis peptide'], ['twisted', 'twisted peptide'], ['cablam', 'CaBLAM outlier'], ['bond', 'bond outlier'], ['angle', 'angle outlier'],
    ['disulfide', 'possible disulfide'], ['ssgeom', 'disulfide geometry outlier'], ['cageom', 'Cα geometry outlier']];
  const taskLine = rows => {
    const ch = ['cc_mask', 'q_mean'].map(k => rows[k] && isNum(rows[k].a) && isNum(rows[k].b) ? change(rows[k].a, rows[k].b, 2, '', rows[k].dir || 1).c : '').filter(Boolean);
    const fitTxt = !ch.length ? '' : ch.includes('better') && !ch.includes('worse') ? 'Map fit improved' : ch.includes('worse') && !ch.includes('better') ? 'Map fit worse'
      : ch.includes('worse') ? 'Map fit mixed (CC_mask and Q disagree)' : 'Map fit unchanged';
    const nk = GEO ? GEO.problemCounts(bads) : {};
    const [k, lab] = TASK_KINDS.find(([x]) => nk[x] > 0) || [];
    const look = k ? `<a href="#" data-chk="${k}" title="To check, ${esc(lab)}s: the list, each residue in the view">inspect ${nk[k]} ${esc(lab)}${nk[k] === 1 ? '' : 's'}</a>`
      : GEO && bads.length === 0 ? 'no residue outliers' : '';
    const got = worse.length ? `<a href="#" data-chk="worse" title="To check, Got worse: residues whose Q or geometry is worse than in the input model">${worse.length} residue${worse.length === 1 ? '' : 's'} got worse</a>` : '';
    return [fitTxt, look, got].filter(Boolean).join(' · ');
  };
  // ------------------------------------------------------------------ Numbers of a refinement: input → refined → change
  const sumRows = () => clashRows(Object.fromEntries(((cmpIn && cmpIn.summary) || []).map(r => [r.key, r])));
  const drawRefineNumbers = (state = numState) => {
    numState = state;
    if (fit) { drawFitEdited(); return; }
    if (!refine) return;
    const riding = g => ({...g, clash_score: g.contact_score_riding ?? g.clash_score});   // (restraints' contact count; older jobs: clash_score)
    const rows = sumRows(), SG = riding(S.start_geometry || {}), FG = riding(S.final_geometry || {});
    const L = liveEdits > 0 ? live : null;            // edits kept: a column for the edited model
    const restr = {bond_rmsd: 'bond_rmsd', angle_rmsd: 'angle_rmsd', rotamer_outliers_pct: 'rotamer_outliers_pct', clash_score_riding: 'clash_score'};
    const rsClash = clashOf(RS);                      // (no compare row: the report's own number, under the name of what it is)
    const ab = k => rows[k] ? [rows[k].a, rows[k].b, rows[k].dir] : restr[k] ? [SG[restr[k]], FG[restr[k]] ?? RS[k], -1]
      : k === 'clash_score' ? [undefined, rsClash[1] === 'all-atom' ? rsClash[0] : undefined, 0] : k === 'heavy_contacts' ? [undefined, rsClash[1] === 'heavy' ? rsClash[0] : undefined, 0] : [undefined, RS[k], 0];
    const body = CMPROWS.map(r => {
      if (r[0] === 'sec') return `<tr class="sec"><td colspan="4">${esc(r[1])}</td></tr>`;
      const [k, lab, d, u, hint] = r;
      let [a, b, dir] = ab(k);
      if (!isNum(a) && !isNum(b)) return '';
      if (!dir) dir = (rows[k] || {}).dir || 0;
      const g = gradeOf(k === 'clash_score' ? 'clashscore' : k, b, RS);
      const first = `<td>${esc(lab)}${hint ? `<span class="h">${esc(hint)}</span>` : ''}</td><td>${isNum(a) ? fmtC(a, d, u) : state === 'running' ? '…' : '–'}</td>`;
      if (!L) { const c = change(a, b, d, u, dir); return `<tr${hint ? ` title="${esc(hint)}"` : ''}>${first}<td class="b ${g}">${fmtC(b, d, u)}</td><td class="${c.c}">${c.t}</td></tr>`; }
      const e = editedValue(k, b, L);
      if (e === undefined) {                           // not measured per edit: the saved job's number, said so
        const c = change(a, b, d, u, dir);
        return `<tr title="${esc((hint ? hint + ' · ' : '') + 'not measured after each edit: the saved job\'s value (refined) and its change; Save… makes a job that measures it')}">${first}<td class="${g}">${fmtC(b, d, u)}</td><td class="ed"><span class="mr-job">job</span></td><td class="stale ${c.c}">${c.t}</td></tr>`;
      }
      const c = change(a, e, d, u, dir), cr = change(b, e, d, u, dir);
      return `<tr${hint ? ` title="${esc(hint)}"` : ''}>${first}<td>${fmtC(b, d, u)}</td><td class="ed b ${gradeOf(k, e, RS)}" title="the edited model now; against the refined: ${cr.t || '0'}">${fmtC(e, d, u)}</td><td class="${c.c}">${c.t}</td></tr>`;
    }).join('');
    const lv = (hist && hist.history) || [];
    const thead = L ? `<th title="the model it started from, scored as the refined one (same map, resolution and contour)">input</th><th title="the saved job's model">refined</th><th class="ed" title="the model with the ${liveEdits} edits kept in the Edit tab (not saved as a job yet), measured after each edit in the job's map; job: a number not measured per edit">edited</th><th title="edited − input: green better, orange worse; greyed: the saved job's change">change</th>`
      : `<th title="the model it started from, scored as the refined one (same map, resolution and contour)">input</th><th>refined</th><th title="refined − input: green better, orange worse">change</th>`;
    Q('#mrnums').innerHTML = `${fit ? fitRows : ''}${!L && kept && !live ? `<p class="mr-note">${kept} edit${kept === 1 ? '' : 's'} kept in the Edit tab: measuring the edited model…</p>` : ''}${L ? `<p class="mr-note"><b class="mr-ed">Edited</b>: ${liveEdits} edit${liveEdits === 1 ? '' : 's'} kept in the Edit tab (not saved), measured after each one; <i>job</i>: a number only the saved job has. Save… makes a job of them with the full report.</p>` : ''}<table class="mr-ct"><thead><tr><th>number</th>${thead}</tr></thead><tbody>${body}</tbody></table>
      ${state === 'running' ? '<p class="mr-note">Scoring the input model against the same map (once, in a process of its own)…</p>' : state === 'failed' ? `<p class="mr-note g-bad">The input model could not be scored: ${esc(inputErr || '')}</p>` : ''}
      <h5 class="mr-h4">Refinement</h5>
      <div class="mr-kg">${[{label: 'Map weight', v: num(S.map_weight, 3), sub: S.map_weight ? 'the largest weight that kept the geometry targets' : ''},
        {label: 'Atoms · riding H', v: `${(S.atoms || 0).toLocaleString()} · ${(S.riding_hydrogens || 0).toLocaleString()}`, sub: `${S.residues ?? '–'} residues${S.dropped_input_hydrogens ? ` · ${S.dropped_input_hydrogens} input H dropped` : ''}`},
        {label: 'Links', v: S.links ? Object.values(S.links).reduce((a, b) => a + b, 0) : '–', sub: S.links ? Object.entries(S.links).map(([k, v]) => `${esc(k)} ${v}`).join(' · ') : ''},
        ...(S.self_restrained && S.self_restrained.length ? [{label: 'Own geometry', v: S.self_restrained.length, sub: esc(S.self_restrained.join(', ')) + ': no library entry'}] : []),
        ...(S.use_half ? [{label: 'Refined against', v: `half ${S.use_half}`, sub: 'the other half is FSC_free'}] : []),
        ...(S.peptide_flips ? [{label: 'Peptide flips', v: `${S.peptide_flips.flipped ?? 0}`, sub: S.peptide_flips.skipped ? esc(S.peptide_flips.skipped) : `of ${S.peptide_flips.tried ?? 0} tried${S.peptide_flips.residues && S.peptide_flips.residues.length ? ' · ' + esc(S.peptide_flips.residues.slice(0, 8).join(', ')) : ''}`}] : []),
        ...(S.b_bound ? [{label: 'B near the bound', v: `${S.b_bound.residues_near_bound}`, sub: `${num(100 * S.b_bound.share_near_bound, 1)} % of residues at ≥ 90 % of ${num(S.b_bound.b_max, 0)} Å² · median B ${num(S.b_bound.b_median, 0)}`}] : []),
        {label: 'Time', v: `${num(S.refine_seconds, 1)} s`, sub: `job ${num(S.seconds, 1)} s`}].map(kcell).join('')}</div>
      ${S.restraints === 'cdl' ? `<p class="h" style="margin:4px 0 0">Backbone restrained with the conformation-dependent library; the blur levels' and trials' bonds and angles below are against its targets${S.final_cdl ? ` (final ${num(S.final_cdl.bond_rmsd, 4)} Å / ${num(S.final_cdl.angle_rmsd, 2)}°)` : ''}, the report's Bonds / Angles rmsd against the library's fixed targets.</p>` : ''}
      ${lv.length ? `<table class="mr-ct" style="margin-top:6px"><thead><tr><th>blur level</th><th>weight</th><th>bonds</th><th>angles</th><th>Rama out</th><th>clash</th><th>s</th></tr></thead><tbody>
        ${lv.map(l => `<tr><td>${num(l.res, 2)} Å${l.rotamers ? `<span class="h" style="display:block">rotamers ${l.rotamers.moved} of ${l.rotamers.tried} moved${l.rotamers_final ? `, outliers fixed ${l.rotamers_final.moved}` : ''}</span>` : ''}</td><td>${num(l.weight, 3)}</td><td>${num(l.bond_rmsd, 4)}</td><td>${num(l.angle_rmsd, 2)}</td><td>${num(l.rama_outliers_pct, 2)}</td><td>${num(l.clash_score, 1)}</td><td>${num(l.seconds, 1)}</td></tr>`).join('')}</tbody></table>
        ${lv.some(l => l.trials) ? `<details class="mr-note"><summary>Weight trials</summary><table class="mr-ct"><thead><tr><th>level</th><th>weight</th><th>bonds</th><th>angles</th><th>fav</th><th>out</th><th>rot</th><th>clash</th></tr></thead><tbody>
          ${lv.flatMap(l => (l.trials || []).map(q => `<tr${q.w === l.weight ? ' style="font-weight:600"' : ''}><td>${num(l.res, 2)}</td><td>${num(q.w, 3)}</td><td>${q.bond ?? '–'}</td><td>${q.angle ?? '–'}</td><td>${q.rama_fav ?? '–'}</td><td>${q.rama_out ?? '–'}</td><td>${q.rot_out ?? '–'}</td><td>${q.clash ?? '–'}</td></tr>`)).join('')}</tbody></table></details>` : ''}` : ''}
      ${morphHtml(S.morph)}
      ${sideChainsHtml(S.side_chains, S.truncation, scj && scj.residues, fileLink('side_chains.csv'))}
      ${SG.bond_rmsd !== undefined ? `<details class="mr-note"><summary>Restraint geometry, start → end</summary><table class="mr-ct"><tbody>${Object.keys(Object.assign({}, SG, FG)).map(k => `<tr><td>${esc(k.replace(/_/g, ' '))}</td><td>${num(SG[k], 3)}</td><td class="b">${num(FG[k], 3)}</td></tr>`).join('')}</tbody></table></details>` : ''}
      <details class="mr-note"><summary>The refined model's report, in full</summary>${plainNumbers()}</details>`;
    // the one line (here and in the page's header): input → refined, or input → edited while edits are kept
    const lrows = L ? Object.fromEntries(Object.entries(rows).map(([k, r]) => { const e = editedValue(k, r.b, L); return [k, e === undefined ? r : Object.assign({}, r, {b: e})]; })) : rows;
    const line = improveHtml(lrows) || (!L && S.improvement ? esc(S.improvement) : '');
    const what = L ? `Input → <span class="mr-ed">edited</span> (${liveEdits} edit${liveEdits === 1 ? '' : 's'}, not saved):` : 'Input → refined:';
    const task = taskLine(lrows);
    Q('#mrsum').innerHTML = (task ? `<span class="mr-task">${task}</span>` : '') + (line ? `<b>${what}</b> ${line}` : state === 'running' ? 'Scoring the input model…' : '');
    Q('#mrsum').querySelectorAll('[data-chk]').forEach(a => a.onclick = ev => { ev.preventDefault(); badKind = a.dataset.chk; ls('celeris-mr-check', badKind); wk = -1; showTab('check'); drawFilt(); drawBad(); });
    const sub = jpage && jpage.querySelector('.jhead .sub');
    if (sub && line) { let el = sub.querySelector('.mr-imp'); if (!el) { el = document.createElement('span'); el.className = 'mr-imp'; sub.insertBefore(el, sub.children[1] || null); }
      el.innerHTML = L ? `<span class="mr-ed">edited</span> ${line}` : line;
      el.title = (L ? `input → the edited model (${liveEdits} edits, not saved), measured after each edit: ` : '') + el.textContent; }
  };
  // a fitted model being edited: its numbers are the fit's report; one line with the edited model's live numbers above them
  const drawFitEdited = () => {
    const el = Q('#mrnums'); if (!el) return;
    let n = el.querySelector('.mr-fitedit');
    if (!(liveEdits > 0 && live)) { if (n) n.remove(); return; }
    if (!n) { n = document.createElement('p'); n.className = 'mr-note mr-fitedit'; el.prepend(n); }
    const m = live.model || {}, jb = live.job || {};
    n.innerHTML = `<b class="mr-ed">Edited</b> (${liveEdits} edit${liveEdits === 1 ? '' : 's'}, not saved), fitted → edited: CC_mask ${num(jb.cc_mask, 3)} → ${num(m.cc_mask, 3)}, Q ${num(jb.q, 3)} → ${num(m.q, 3)}, Rama outliers ${jb.rama_outliers ?? '–'} → ${m.rama_outliers ?? '–'}, rotamer outliers ${jb.rotamer_outliers ?? '–'} → ${m.rotamer_outliers ?? '–'}, clashscore ${num(jb.clash_score, 1)} → ${num(m.clash_score, 1)}. The numbers below are the saved job's.`;
  };
  let inputErr = '';
  const loadInput = async () => {
    if (!refine) return;
    let s_ = null;
    try { s_ = await o.api('/api/project/modelinput?job=' + encodeURIComponent(j.name)); } catch (e) { inputErr = e.message; drawRefineNumbers('failed'); return; }
    if (s_.state === 'none') { try { s_ = await o.api('/api/project/modelinput', {job: j.name}); } catch (e) { inputErr = e.message; drawRefineNumbers('failed'); return; } }
    if (s_.state === 'done') {
      try { cmpIn = await (await fetch(o.file(s_.files['compare_input.json']))).json(); } catch (e) { inputErr = e.message; drawRefineNumbers('failed'); return; }
      if (gone()) return;
      setDelta(cmpIn); setWorse(); drawFilt(); drawBad(); drawRefineNumbers('done'); drawRes(); if (sel >= 0) Q('#mrcur').innerHTML = curText(sel);
      return;
    }
    if (s_.state === 'failed') { inputErr = s_.error || 'failed'; drawRefineNumbers('failed'); return; }
    drawRefineNumbers('running');
    setTimeout(() => { if (!gone()) loadInput(); }, 4000);              // (only while it runs, then never again)
  };
  if (refine) { drawRefineNumbers(''); loadInput(); }
  showTab(ls(tabKey) || (seqm && frags.length ? 'frag' : fit && sols.length ? 'sol' : 'check'));
  drawRes();

  // ------------------------------------------------------------------ keys
  keys = e => {
    if (gone()) return;
    const tag = (e.target || {}).tagName || '';
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(tag) && e.target.type !== 'range' && e.target.type !== 'checkbox' && e.target.type !== 'radio') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const r = Q('#mrv3').getBoundingClientRect();
    if (r.bottom < 0 || r.top > innerHeight || !st.offsetParent) return;      // the view is not on the screen
    if (e.key === ' ' && ov) {                                               // Space / Shift+Space: the next / previous residue, centred (Coot)
      if (tag === 'BUTTON' || tag === 'SUMMARY' || tag === 'A') { if (!document.contains(e.target) || !st.contains(e.target)) return; e.target.blur(); }
      e.preventDefault(); step(e.shiftKey ? -1 : 1, 'space'); return;
    }
    if (e.key === 'Backspace' && goBack) { e.preventDefault(); goBack(); return; }
    if (e.key === 'g' && Q('#mgoto')) { e.preventDefault(); Q('#mgoto').focus(); Q('#mgoto').select(); return; }
    const fn = {ArrowRight: () => step(1), ArrowLeft: () => step(-1), ']': () => step(1), '[': () => step(-1), n: () => walk(1), p: () => walk(-1), N: () => walk(-1),
      Escape: () => { if (sel >= 0) whole(); }, A: () => whole(), Home: () => whole(), f: () => toggleFocus(), F: () => toggleFocus(),
      '+': () => levelWheel(1), '=': () => levelWheel(1), '-': () => levelWheel(-1), _: () => levelWheel(-1)}[e.key];     // + / -: the map level (Coot)
    if (fn && !(e.target && e.target.type === 'range' && e.key.startsWith('Arrow'))) { e.preventDefault(); fn(); }
  };
  document.addEventListener('keydown', keys);
  let wholeShown = false;                               // Show all is what the view shows (a second double-click returns)
  let whole = () => {                                   // (no 3D view: the strip and lists only)
    sel = -1; st._sel = -1; Q('#mrcur').textContent = 'click a residue: here, in the view or in a list';
    st.querySelectorAll('#mobad button.on, .mr-t tr.on').forEach(x => x.classList.remove('on'));
    drawRes(); drawRama();
  };
  Q('#mohome').onclick = () => whole();
  // a residue clicked on the light screen: chosen now, the view goes there once it is ready (sel, the foot of mount)
  if (isNum(o.pick) && o.pick >= 0 && o.pick < nres) choose(o.pick, 'list');

  // ------------------------------------------------------------------ the 3D view: map and model as one scene
  const mapPath = rep.map || RS.map;
  const host = Q('#mrv3');
  const qbar = Q('#mrqbar'), disp = Q('#mrdisp');
  if (!mapPath || !o.openViewer) { qbar.innerHTML = '<span class="muted">no map to show</span>'; disp.innerHTML = ''; return; }
  await o.openViewer(host, j, [{path: mapPath}], {smooth: false, inspectorModel:true});   // the map as it is: no automatic smoothing on a model page (Smooth tick to turn it on)
  if (gone()) return;
  // the viewer's own controls go to Display (folded under "Map file and tools"), its threshold to the bar above the view
  const ctl = host.querySelector('.ctl');
  const thr = host.querySelector('#v3l') && host.querySelector('#v3l').closest('.v3one');
  disp.innerHTML = '';
  if (ctl) disp.appendChild(ctl);
  qbar.innerHTML = '';
  const qModel = document.createElement('span'); qModel.className = 'mr-qg';
  const qDen = document.createElement('span'); qDen.className = 'mr-qg';
  qbar.append(qModel, qDen);
  if (thr) {
    qbar.appendChild(thr);
    const lab = thr.querySelector('label'); if (lab) lab.insertAdjacentHTML('beforeend', ' <span class="muted" id="mvsig"></span>');
  }
  const hint = host.querySelector('.hint'); if (hint) hint.remove();
  if (!trace) { qModel.innerHTML = '<span class="muted">no model trace in this job</span>'; return; }
  // the viewer loads its map in the background: attach when it has one, then show the map at the report's contour; the
  // model's programs compile meanwhile (modelview prewarm)
  try { if (o.getViewer() && window.CelerisModelView && CelerisModelView.prewarm && GEO) CelerisModelView.prewarm(o.getViewer()); } catch (e) { /* attach compiles them */ }
  for (let k = 0; k < 200 && !(o.getViewer() && o.getViewer().head); k++) await new Promise(r => setTimeout(r, 100));
  const vw = o.getViewer(), canvas = host.querySelector('canvas');
  if (!vw || !vw.head || !canvas || !document.contains(host)) return;
  if (R.b && trace.residues && GEO) trace.residues.b = trace.residues.key.map(k => { const i = keyIdx.get(k); return i === undefined ? null : R.b[i]; });
  let lastHead = null, lastIso = -1;
  // the map's sigma: the standard deviation of the map file (gallery.map_sd, sent in the payload's header: the whole
  // map's float values - not the shown cube's, not the 8-bit values, the same with dust hidden); null until it is known
  const sigmaOf = () => { const hd = vw.head; return hd && hd.sd > 0 ? hd.sd : null; };
  const showSigma = () => {
    const iso = vw.state.iso, hd = vw.head; if (iso === lastIso && hd === lastHead) return; lastIso = iso; lastHead = hd;
    const el = Q('#mvsig'), s = sigmaOf();
    if (el && hd && s) el.textContent = `${((hd.min + iso * (hd.max - hd.min)) / s).toFixed(1)} σ`;
  };
  const pickCb = (ti, e) => ov && ov._pick && ov._pick(ti, e);
  try { if (!window.CelerisModelView || !GEO) throw new Error('no renderer'); ov = window.CelerisModelView.attach(vw, canvas, trace, {onPick: pickCb, onFrame: showSigma, onReset: () => ov && ov._reset && ov._reset(), onCentre: ti => ov && ov._centre && ov._centre(ti),
    coot: true, touchpad: () => tpad, onLevelWheel: s => levelWheel(s), onClipWheel: (k, s) => clipWheel(k, s), onPan: () => ov && ov._pan && ov._pan(), onBack: n => { const b = Q('#mgback'); if (b) b.disabled = !n; }}); }
  catch (e) {                                    // no 3D geometry here: the older drawing over the map
    console.warn('model view: drawn over the map instead', e);
    if (!window.CelerisModelOverlay) return;
    ov = window.CelerisModelOverlay.attach(vw, canvas, trace, {mode: 'trace', colorBy: 'q', onPick: pickCb});
  }
  st._overlay = ov; st._viewer = vw;             // (for tests: the page's view, the trace residue of a report residue)
  st._traceNow = () => trace;                     // (tests: the trace as it is now)
  // ------------------------------------------------------------------ validation markers on the model (modelmarkers.py)
  // chips in the bar and keys: 1 cis peptides, 2 Ramachandran (Shift+2 also the allowed residues), 3 rotamer outliers,
  // 0 all on / off; per browser in celeris-mr-markers; loaded again after each autosave of the editor (the edited model)
  if (ov.setMarkers) {
    let mk = {cis: true, rama: true, allowed: false, rot: true};
    try { Object.assign(mk, JSON.parse(ls('celeris-mr-markers') || '{}')); } catch (e) { /* defaults */ }
    const qMk = document.createElement('span'); qMk.className = 'mr-qg mr-mk';
    qbar.insertBefore(qMk, qDen.nextSibling);
    const MKS = [['cis', 'cis', '1', 'cis and twisted peptides: their peptide plane filled (red; green before a proline; orange twisted)'],
      ['rama', 'Rama', '2', 'Ramachandran outliers: a red disc at the CA (Shift+2: also the allowed residues, a yellow ring)'],
      ['rot', 'rotamers', '3', 'rotamer outliers (Top8000 percentile < 0.3 %): a magenta ring at the side chain']];
    const drawMk = () => {
      const n_ = (ov.markerState || {}).n || {};
      qMk.innerHTML = `<span class="l">Mark</span>` + MKS.map(([k, l, key, t]) => `<button type="button" class="mslab${mk[k] ? ' on' : ''}" data-mk="${k}" aria-pressed="${!!mk[k]}" title="${esc(t)} (key ${key})">${l}${n_[k] != null ? ` ${n_[k]}` : ''}${k === 'rama' && mk.allowed ? ` +${n_.allowed ?? ''}` : ''}<kbd>${key}</kbd></button>`).join('');
      qMk.querySelectorAll('[data-mk]').forEach(b => b.onclick = e => toggleMk(b.dataset.mk, e.shiftKey));
    };
    const applyMk = () => { ov.showMarkers(mk); ls('celeris-mr-markers', JSON.stringify(mk)); drawMk(); };
    const toggleMk = (k, shift) => {
      if (k === 'all') { const any = mk.cis || mk.rama || mk.rot; mk.cis = mk.rama = mk.rot = !any; }
      else if (k === 'rama' && shift) { mk.allowed = !mk.allowed; if (mk.allowed) mk.rama = true; }
      else mk[k] = !mk[k];
      applyMk();
    };
    const jobRef = typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
    // (a page that was left asks for nothing and listens to nothing: its two listeners stayed, so after N model pages
    // every autosave sent N marker requests and every key press ran N handlers)
    const loadMk = () => { if (gone()) return; o.api('/api/project/modelmarkers?job=' + encodeURIComponent(jobRef)).then(d => { if (!gone()) { ov.setMarkers(d); drawMk(); } }).catch(() => {}); };
    applyMk(); loadMk();
    const onSaved = () => { if (!gone()) setTimeout(loadMk, 1500); };
    window.addEventListener('celeris-model-autosaved', onSaved);
    leaving.push(() => window.removeEventListener('celeris-model-autosaved', onSaved), () => document.removeEventListener('keydown', onMkKey));
    document.addEventListener('keydown', onMkKey);
    function onMkKey(e) {
      if (gone() || e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target || {}).tagName || '';
      if (/^(INPUT|SELECT|TEXTAREA)$/.test(tag) && !['range', 'checkbox', 'radio'].includes(e.target.type)) return;
      const k = {Digit1: 'cis', Digit2: 'rama', Digit3: 'rot', Digit0: 'all'}[e.code];
      if (!k || !st.offsetParent) return;
      e.preventDefault(); toggleMk(k, e.shiftKey);
    }
  }
  st._traceOf = i => tIdx(R.key[i]) ?? -1;
  const geom = !!(ov.caps && ov.caps.geometry), soft = !!(ov.caps && ov.caps.software);
  // a model much smaller than the map (one subunit of a filament or a complex): start framed on the model
  { const h0 = vw.head, cz = h0.crop_size || [h0.crop || 0], span = Math.max(...cz) * (h0.apix_file || 1);
    const ext = trace.n_atoms ? (() => { let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < trace.n_atoms; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], trace.xyz[3 * i + k]); hi[k] = Math.max(hi[k], trace.xyz[3 * i + k]); } return Math.max(...hi.map((h, k) => h - lo[k])) * (trace.apix || 1); })() : 0;
    if (ext && span && ext < 0.45 * span) setTimeout(() => { if (sel < 0) ov.frame(); }, 400);   // (a residue chosen meanwhile: the view stays on it)
    else if (ov.home) ov.home(); }
  // the map's level: the wheel moves it (Coot), Shift / Ctrl + wheel zoom; the last level of this job is kept (per browser)
  const levelKey = `celeris-mr-level-${j.name}`, sl = Q('#v3l'), hd = vw.head;
  const levelNow = () => { const H = vw.head; return H ? H.min + (+(sl ? sl.value : 0) / 1000) * (H.max - H.min) : null; };
  const setLevel = v => {
    const H = vw.head; if (gone() || !sl?.isConnected || !H || !(H.max > H.min)) return;
    sl.value = Math.max(0, Math.min(1000, Math.round(1000 * (v - H.min) / (H.max - H.min)))); sl.dispatchEvent(new Event('input', {bubbles: true}));
  };
  const lvNote = document.createElement('div'); lvNote.className = 'mr-lvl'; lvNote.setAttribute('aria-live', 'polite'); host.appendChild(lvNote);
  let lvT = 0, lvSave = 0;
  const note = t => { lvNote.textContent = t; lvNote.classList.add('on'); clearTimeout(lvT); lvT = setTimeout(() => lvNote.classList.remove('on'), 2600); };
  // over the view: Focus (f) and Touchpad mode
  const vtools = document.createElement('div'); vtools.className = 'mr-vtools';
  vtools.innerHTML = `<button type="button" id="mrtpad" aria-pressed="false" title="Touchpad mode: two-finger scroll moves, pinch zooms, Alt (Option) + two-finger scroll sets the map level (also + / -), one-finger drag turns, tap chooses, double tap centres; Ctrl-drag an atom or u (tug) pulls. Off: Coot's mouse">Touchpad</button>
    <button type="button" id="mrfocus" aria-pressed="false" title="Focus (f): only the view and the side panel - the job list, the header, the density bar and the per-residue strip hidden; f again brings them back">⤢ Focus</button>`;
  const labelsToggle=host.querySelector('.v3labels-toggle');if(labelsToggle)vtools.appendChild(labelsToggle);
  const renderingToggle=host.querySelector('.v3visual-toggle');if(renderingToggle){renderingToggle.setAttribute('aria-expanded',String(tabNow==='display'));vtools.appendChild(renderingToggle);}
  host.appendChild(vtools);
  const tbtn = vtools.querySelector('#mrtpad'), fbtn = vtools.querySelector('#mrfocus');
  const showTpad = () => { tbtn.classList.toggle('on', tpad); tbtn.setAttribute('aria-pressed', String(tpad)); };
  tbtn.onclick = () => {
    tpad = !tpad; ls('celeris-mr-touchpad', tpad ? '1' : '0'); showTpad();
    note(tpad ? 'Touchpad: two fingers move · pinch zooms · Alt + two fingers or + / − map level' : 'Mouse (Coot): wheel map level · right-drag zoom · middle-drag move');
  };
  showTpad();
  toggleFocus = () => {
    const on = !document.body.classList.contains('mr-focus');
    document.body.classList.toggle('mr-focus', on);
    fbtn.classList.toggle('on', on); fbtn.setAttribute('aria-pressed', String(on)); fbtn.textContent = on ? '⤡ Exit focus' : '⤢ Focus';
    fitSoon(); setTimeout(() => window.dispatchEvent(new Event('resize')), 30);       // the view and plots take the new size
    note(on ? 'Focus: f (or Exit focus) brings the panels back' : 'Panels back');
  };
  fbtn.onclick = () => toggleFocus();
  const showLevel = () => {
    const v = levelNow(), s = sigmaOf(); if (v === null) return;
    lvNote.textContent = `Level ${s ? `${(v / s).toFixed(2)} σ · ` : ''}${v.toPrecision(3)}`; lvNote.classList.add('on');
    clearTimeout(lvT); lvT = setTimeout(() => lvNote.classList.remove('on'), 1400);
  };
  levelWheel = s => {
    if (st._mapctl && st._mapctl.wheel && st._mapctl.wheel(s)) return;     // the Maps panel's chosen map is a mesh of its own
    const H = vw.head; if (!sl || !H || !(H.max > H.min)) return;
    const sg = sigmaOf() || (H.max - H.min) / 40, before = +sl.value;
    setLevel(levelNow() + s * 0.1 * sg);                     // 0.1 rmsd a step (mvviewpick: one step per 50 px of wheel)
    if (+sl.value === before && before + s >= 0 && before + s <= 1000) { sl.value = before + s; sl.dispatchEvent(new Event('input', {bubbles: true})); }
    showLevel();
  };
  if (sl) sl.addEventListener('input', () => { clearTimeout(lvSave); lvSave = setTimeout(() => { const v = levelNow(); if (v !== null) ls(levelKey, String(v)); }, 400); });
  const saved = parseFloat(ls(levelKey)), lv = isFinite(saved) ? saved : RS.contour;
  if (typeof lv === 'number' && isFinite(lv) && sl && hd && hd.max > hd.min) setTimeout(() => setLevel(lv), 300);
  // ------------------------------------------------------------------ the controls: the bar (model, density, threshold) and Display
  const hasB = !!(trace.residues && trace.residues.b);
  const cols = [['chain', 'Chain'], ['element', 'Element'], ['q', 'Q-score'], ['cc', 'CC']].concat(hasB ? [['b', 'B-factor']] : []);
  qModel.innerHTML = `<span class="l">Model</span>${seg('mo', geom ? [['ribbon', 'Ribbon', 'ribbon by chain; sticks for the zone of the chosen residue'], ['sticks', 'Sticks', 'every atom in sticks'], ['trace', 'Trace', 'the C-alpha / phosphate trace'], ['off', 'Off', 'the map alone']] : [['trace', 'Trace'], ['sticks', 'Sticks'], ['off', 'Off']])}`;
  qDen.innerHTML = `<span class="l">Density</span>${seg('ms', [['solid', 'Solid', 'a solid surface: atoms inside it are hidden'], ['transparent', 'Transparent', 'see-through: every surface along the line of sight, atoms behind them shine through'], ['mesh', 'Mesh', 'Coot\'s mesh: the isosurface\'s triangle edges, or its contours on the grid planes (Display > Density > Mesh style), within the map radius of the centre (0: everywhere)']])}<label class="mrad" title="Mesh: the map is drawn only within this distance of the view's centre (Coot's map radius); it follows the centre (middle-click, Space). 0: the whole map">Radius <input type="number" id="mmrad" min="0" max="300" step="1" value="15"> Å</label>${geom ? '<button type="button" class="mslab" id="mslab" aria-pressed="false" title="only a slab across the view (map and model): Shift + wheel moves it through, Ctrl + wheel makes it thicker / thinner (zoom: right-drag); more in Display > Cross view">Slab</button>' : ''}<span class="mgo"><input id="mgoto" type="text" placeholder="go to A 123" aria-label="go to a residue, an atom or a position" title="a residue (A 123, A:123, A:123:GLU, HOH 901, or a number in the chosen residue's chain), an atom (A123 OE1) or a position in Å (x y z), then Enter (g)"><button type="button" id="mgback" disabled title="back to where the view was before the last jump, centring or move (Backspace)">↶ Back</button><button type="button" id="mshowall" title="the whole structure again: no residue in focus, the whole map, the view framed on it (Shift+A or Home; also Esc with nothing open, or a double-click on empty space)">Show all<kbd>⇧A</kbd></button></span>`;
  if (thr) {
    const row = document.createElement('div'); row.className = 'row';
    row.innerHTML = [1, 2, 3, 5, 8].map(k => `<button type="button" data-sg="${k}" title="${k} times the standard deviation of the map file (the whole map)">${k} σ</button>`).join('');
    thr.appendChild(row);
    row.querySelectorAll('[data-sg]').forEach(b => b.onclick = () => {
      const v = sigmaOf() * +b.dataset.sg, H = vw.head, x = Q('#v3l');
      if (!H || !x) return;
      x.value = Math.round(1000 * (v - H.min) / (H.max - H.min)); x.dispatchEvent(new Event('input', {bubbles: true}));
    });
  }
  const foldKey = n => `celeris-mr-fold-${n}`;
  const fs = (name, title, inner, open) => { const o_ = ls(foldKey(name)); return `<details class="mr-fs" data-fs="${name}" ${(o_ === null ? open : o_ === '1') ? 'open' : ''}><summary>${title}</summary><div>${inner}</div></details>`; };
  const panel = document.createElement('div');
  panel.className = 'mvp';
  panel.style.cssText = 'display:flex;flex-direction:column;gap:8px';
  panel.innerHTML = `
    ${fs('model', 'Model', `
      <div class="mvp-r2"><label for="mocol">Colour</label><select id="mocol" title="sticks: carbons take this colour; N blue, O red, S yellow, P orange">${cols.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select></div>
      <span class="mr-ramp" id="moramp"></span>
      ${geom ? `<div class="mvp-r2"><label for="molook">Look</label><select id="molook" title="Bright: soft key light and a headlight, colours at full strength near the centre; Coot: Coot's colours (Emsley et al. 2010): flat, thin bonds, yellow carbons (colour by chain), a black background; Coot, by chain: the same with carbons in each chain's colour; Dim, strong rim light: darker shading with a strong rim"><option value="bright">Bright (default)</option><option value="coot">Coot</option><option value="cootchain">Coot, by chain</option><option value="dim_rim">Dim, strong rim light</option></select></div>
        <div class="mvp-r2"><label for="momat">Material</label><select id="momat" title="${MATS.map(([, l, t]) => `${l}: ${t}`).join('; ')}">${MATS.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select></div>` : ''}
      <div class="mvp-r"><label for="mowid">Stick width</label><input type="range" id="mowid" min="0.5" max="3" step="0.25" value="1"><span id="mowv">1×</span></div>
      ${geom ? `<div class="mvp-r"><label for="monbr" title="residues this close to the chosen one are shown in sticks">Sticks within</label><input type="range" id="monbr" min="0" max="10" step="0.5" value="6"><span id="monbrv">6 Å</span></div>` : `<div class="mvp-r"><label for="mozn">Residues ±</label><input type="number" id="mozn" min="0" max="50" value="4"><span></span></div>`}
      ${geom ? `<div class="mvp-r2"><label for="moctx" title="the rest of the model while a residue is chosen (the residues within Sticks within are its focus, at full colour): Faint = greyed, thinner and fading with depth, as Coot; Grey sticks = every other residue's atoms as thin grey sticks (no ribbon), to see what fills the space around it; Normal = as the focus; Off = the focus alone. A bond from the focus to the rest is drawn half in each style, the ribbon runs on into the focus's sticks">Context</label><select id="moctx"><option value="faint">Faint</option><option value="grey">Grey sticks</option><option value="normal">Normal</option><option value="off">Off</option></select></div>` : ''}
      ${geom ? `<div class="mvp-tog"><label title="ligands, sugars and ions everywhere; near the chosen residue they are always shown"><input type="checkbox" id="molig"> Ligands</label><label title="waters as small spheres"><input type="checkbox" id="mowat"> Waters</label></div>` : ''}`, true)}
    ${fs('density', 'Density', `
      ${geom ? `<div class="mvp-r"><label for="motr">Transparency</label><input type="range" id="motr" min="0" max="90" step="5" value="70"><span id="motrv">70 %</span></div>` : ''}
      <div class="mvp-r2"><label for="mozs">Show</label><select id="mozs" title="only the density near atoms, with a soft edge; the threshold stays yours"><option value="all">the whole map</option><option value="model">near the model</option>${chains.length > 1 ? chains.map(c => `<option value="chain:${esc(c)}">near chain ${esc(c)}</option>`).join('') : ''}<option value="near">around the residue</option><option value="centre">around the view's centre (Radius)</option></select></div>
      <div class="mvp-r"><label for="mozr">within</label><input type="range" id="mozr" min="1" max="8" step="0.5" value="3" aria-label="density within this distance of an atom"><span id="mozrv">3 Å</span></div>
      <div class="mvp-tog"><label title="each part of the map takes the colour of the model nearest to it (chain, Q-score, CC, B or element: the model's Colour under Model); beyond the distance the map keeps its own colour"><input type="checkbox" id="mscol"> Colour the map by the model</label></div>
      <div class="mvp-r" id="mscolr" hidden><label for="mscolv" title="map within this distance of an atom takes its colour">Colour within</label><input type="range" id="mscolv" min="1" max="10" step="0.5" value="4"><span id="mscolvv">4 Å</span></div>
      <div class="mvp-r2"><label for="mmc">Map colour</label><select id="mmc" title="the map's colour in every style (solid, transparent, mesh); Appearance: the colour chosen there">${MESH_COLS.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}<option value="viewer">Appearance</option></select></div>
      <div id="mvmesh" hidden>
        <div class="mvp-r2"><label for="mmst" title="how the map's isosurface is drawn as lines: Triangles - every edge of its triangles (a wire mesh of the surface); Grid contours - its contours on the map's grid planes, without the triangles' diagonals (about a third of the lines: faster on large regions); Automatic - triangles, or grid contours when the drawn region is large (a large map radius, Fine on a fine grid, the whole map). A map view with a cut, local-resolution colours or a mask shell draws contours on the grid planes whatever the setting">Mesh style</label><select id="mmst"><option value="auto">Automatic</option><option value="triangles">Triangles</option><option value="grid">Grid contours</option></select></div>
        <div class="mvp-r"><label for="mmw" title="the mesh's line width (screen pixels)">Mesh lines</label><input type="range" id="mmw" min="0.5" max="3" step="0.25" value="1.25"><span id="mmwv">1.25 px</span></div>
        <div class="mvp-r"><label for="mmq" title="lines fade toward the background from the front of the visible slab (the map radius within any slab cut) to its back, by this much at the back (0: every line at full colour)">Mesh depth cue</label><input type="range" id="mmq" min="0" max="100" step="5" value="85"><span id="mmqv">85 %</span></div>
        <div class="mvp-tog"><label title="the map resampled at half its voxel size (cubic) before the mesh is made: Triangles - a finer triangle mesh, about 4 x the segments; Grid contours - smoother contour lines on the same grid planes, about 2 x the segments. A map chosen with a finer sampling in the map menu (exact Fourier interpolation) is drawn on that finer grid instead"><input type="checkbox" id="mmf"> Fine mesh (half-voxel sampling)</label></div>
      </div>
      <div class="mvp-sw" id="mvsw" hidden></div>`, true)}
    ${geom ? fs('depth', 'Depth and focus', `
      <p class="muted" style="margin:0 0 4px;font-size:11.5px;line-height:1.35">With a residue in focus: everything up to <i>Sharp behind</i> keeps its full colour, then fades into the background over <i>Fade over</i> (model, map and mesh alike); what is nearer the eye than <i>Front cut</i> or beyond the fade is not drawn.</p>
      <div class="mvp-r"><label for="mdf" title="depth behind the centre (rotation point) that stays at full colour">Sharp behind</label><input type="range" id="mdf" min="0" max="30" step="0.5" value="3"><span id="mdfv">3 Å</span></div>
      <div class="mvp-r"><label for="mdl" title="the fade's length beyond that">Fade over</label><input type="range" id="mdl" min="1" max="60" step="1" value="16"><span id="mdlv">16 Å</span></div>
      <div class="mvp-r"><label for="mofog" title="how far into the background colour the far end goes (0: no fog; 100 %: the background itself, and nothing beyond the fade is drawn)">Fog</label><input type="range" id="mofog" min="0" max="100" step="5" value="100"><span id="mofogv">100 %</span></div>
      <div class="mvp-r"><label for="mdc" title="atoms and map nearer the eye than this (Å in front of the centre) are cut away, as Coot's front clipping plane; 40: no cut">Front cut</label><input type="range" id="mdc" min="2" max="40" step="0.5" value="11"><span id="mdcv">11 Å</span></div>
      <div class="mr-files"><button type="button" id="mdr" title="the depth settings back to their defaults">Defaults</button><span class="muted">kept in this browser</span></div>`, true) : ''}
    ${geom ? fs('cross', 'Cross view', `
      ${seg('cl', [['off', 'Off'], ['slab', 'Slab', 'only a slab across the view, map and model'], ['section', 'Section', 'the map on a plane across the view in greys (blue: the threshold), atoms cut flat on it'], ['beside', 'Beside', 'the view cut open at the plane, the section beside it']])}
      <div class="mvp-r" id="mvcld" hidden><label for="mocld">Depth</label><input type="range" id="mocld" min="-40" max="40" step="0.5" value="0"><span id="mocldv">0 Å</span></div>
      <div class="mvp-r" id="mvclt" hidden><label for="moclt">Thickness</label><input type="range" id="moclt" min="0" max="30" step="0.5" value="10"><span id="mocltv">10 Å</span></div>
      <div class="mr-files" id="mvclp" hidden><span class="muted">Thickness</span>${[3, 6, 10, 16].map(t => `<button type="button" data-clt="${t}">${t} Å</button>`).join('')}<button type="button" id="mvclc" title="the slab through the centre of rotation (the residue in focus)">Centre</button></div>
      <p class="muted" id="mvclh" hidden style="margin:2px 0 0;font-size:11.5px">On the view: Shift + wheel moves it through, Ctrl + wheel thicker / thinner. It stays on the centre: Space / middle-click carry it to the next residue.</p>`, false) : ''}`;
  if (ctl) {
    ctl.prepend(panel);
    // the threshold's histogram (84 px high) made the bar above the view ~160 px tall: it lives in Display > Density,
    // and the bar keeps its one-line summary (encloses ... of protein)
    const hist = thr && thr.querySelector('#v3hist'), dens = panel.querySelector('[data-fs="density"] > div');
    if (hist && dens) {
      const box = document.createElement('div'); box.className = 'mr-histbox';
      box.innerHTML = '<div class="mr-histh">Threshold <span class="muted">· drag on the histogram to set it</span></div>';
      box.appendChild(hist); dens.prepend(box);
      const enc = document.createElement('span'); enc.className = 'mr-enc'; thr.appendChild(enc);
      const sync = () => { const n = hist.querySelector('#v3hn'); enc.textContent = n ? n.textContent.replace(/ · -?[\d.]+σ/, '') : ''; };
      new MutationObserver(sync).observe(hist, {subtree: true, childList: true, characterData: true}); sync();
    }
    // Graphics belongs beside Model and Density, rather than inside Map file and tools.
    const graphics = ctl.querySelector('.v3graphics');
    if (graphics) {
      graphics.classList.add('mr-fs'); graphics.dataset.fs = 'graphics';
      graphics.open = ls(foldKey('graphics')) !== '0'; panel.prepend(graphics);
    }
    // what the viewer's panel has besides: its own cut is replaced by the cross view, the rest folded as Map file and tools
    const cutRow = ctl.querySelector('#v3cut') && ctl.querySelector('#v3cut').parentElement;
    if (cutRow && geom) cutRow.remove();
    // the 3D viewer's controls that do nothing over the model's scene (checked in a browser, picture before / after):
    // its lighting (the model scene replaces its surface pass), Measure (its
    // marks are not drawn over the model scene: v3tools draws them only without scenePass) and its own map list (the map
    // menu in Density is the one: it also says which map the editor refines against)
    if (geom) {
      const hide = el => { if (el) { el.hidden = true; el.style.display = 'none'; } };     // (hidden, not removed: their scripts still find them)
      const lt = ctl.querySelector('#v3ltl'); if (lt) { hide(lt); const sg = ctl.querySelector('[data-lt]'); hide(sg && sg.parentElement); }
      const ms = ctl.querySelector('#v3msl'); hide(ms && ms.closest('.v3tool'));
      const vm = ctl.querySelector('#v3m'); hide(vm && vm.closest('.v3one'));
    }
    const rest = [...ctl.children].filter(x => x !== panel);
    const more = document.createElement('div');
    more.innerHTML = fs('look', 'Map file and tools', '', false);
    const det = more.firstElementChild;
    rest.forEach(x => det.lastElementChild.appendChild(x));
    ctl.appendChild(det);
    ctl.querySelectorAll('details.mr-fs').forEach(d => d.addEventListener('toggle', () => ls(foldKey(d.dataset.fs), d.open ? '1' : '0')));
  }
  if (soft) { const e = Q('#mvsw'); e.hidden = false; e.textContent = 'Software rendering (no GPU in this browser): fewer ray steps, coarser while the view moves. Solid or a zone turn faster.'; }
  // ------------------------------------------------------------------ what they do
  const on = (attr, v) => st.querySelectorAll(`[data-${attr}]`).forEach(b => { const x = b.dataset[attr] === v; b.classList.toggle('on', x); b.setAttribute('aria-checked', x); });
  const ramp = () => {
    const el = Q('#moramp'), mode = ov.state.colorBy, M = GEO || window.CelerisModelOverlay;
    if (!el || !M) return;
    if (mode === 'chain') { el.innerHTML = chains.slice(0, 8).map((c, i) => `<span style="color:${M.CHAIN[i % M.CHAIN.length]}">■ ${esc(c)}</span>`).join(' ') + (chains.length > 8 ? ' …' : ''); return; }
    if (mode === 'element') { el.innerHTML = ['C', 'N', 'O', 'S', 'P'].map(e => `<span style="color:${M.ELEM[e]}">■ ${e}</span>`).join(' '); return; }
    const rg = GEO ? GEO.rangeOf(trace.residues, mode) : M.RANGE[mode]; if (!rg) return;
    const f_ = v => (+v).toFixed(mode === 'b' ? 0 : 1);
    el.innerHTML = `${f_(rg[0])}<i style="background:linear-gradient(90deg,${M.RAMP.join(',')})"></i>${f_(rg[1])}`;
  };
  // the score colouring's scale in a saved picture (colourscale.js: Save image / Export PNG of this view): its ramp and
  // range as residueColors colours them; none for chain / element, none when the model is drawn on a canvas of its own
  // (the older overlay: not in the saved picture); the model hidden but the map coloured by it: the scale still
  let mapColOn = false;
  if (window.CelerisColourScale && vw) window.CelerisColourScale.provide(vw, 'model', () => {
    const mode = ov && ov.state && ov.state.colorBy;
    if (!GEO || !ov || !ov.mapByModel || !['q', 'cc', 'b'].includes(mode) || ((ov.state.mode === 'off' || ov.state.visible === false) && !mapColOn)) return null;
    const rg = GEO.rangeOf(trace.residues, mode); if (!rg) return null;
    return {title: {q: 'Q-score', cc: 'CC', b: 'B-factor'}[mode], unit: mode === 'b' ? 'Å²' : '', name: 'model', range: rg,
      colourAt: GEO.scoreRamp, stops: GEO.RAMP, decimals: mode === 'b' ? 0 : 1};
  });
  const mode0 = geom ? 'ribbon' : 'trace', col0 = copies.length > 1 || geom ? 'chain' : 'q';
  ov.set({mode: mode0, colorBy: col0});
  on('mo', mode0); Q('#mocol').value = col0; ramp();
  st.querySelectorAll('[data-mo]').forEach(b => b.onclick = () => { ov.set({mode: b.dataset.mo}); on('mo', b.dataset.mo); });
  Q('#mocol').onchange = e => { ov.set({colorBy: e.target.value}); ramp(); };
  if (Q('#mrfragb')) Q('#mrfragb').onclick = () => { const c = Q('#mocol'); if (c && [...c.options].some(o_ => o_.value === 'b')) { c.value = 'b'; c.dispatchEvent(new Event('change')); } };
  st.querySelectorAll('[data-fch]').forEach(tr_ => tr_.onclick = () => { const c = Q('#mrch'); if (c && tr_.dataset.fch && [...c.options].some(o_ => o_.value === tr_.dataset.fch)) { c.value = tr_.dataset.fch; c.dispatchEvent(new Event('change')); } });
  Q('#mowid').oninput = e => { ov.set({width: +e.target.value}); Q('#mowv').textContent = `${e.target.value}×`; };
  if (geom) {
    const look0 = (l => (l === 'classic' ? 'dim_rim' : l))(ls('celeris-mr-look') || 'bright');   // (classic: dim_rim's old name)
    Q('#molook').value = ['bright', 'coot', 'cootchain', 'dim_rim'].includes(look0) ? look0 : 'bright';
    ov.set({look: Q('#molook').value});
    Q('#molook').onchange = e => { ov.set({look: e.target.value}); ls('celeris-mr-look', e.target.value); };
    const ctx0 = ls('celeris-mr-context') || 'faint';   // the model around the residue in focus (modelview.js context)
    Q('#moctx').value = ['faint', 'grey', 'normal', 'off'].includes(ctx0) ? ctx0 : 'faint';
    ov.set({context: Q('#moctx').value});
    Q('#moctx').onchange = e => { ov.set({context: e.target.value}); ls('celeris-mr-context', e.target.value); };
    const mat0 = ls('celeris-mr-material') || 'soft';
    Q('#momat').value = MATS.some(x => x[0] === mat0) ? mat0 : 'soft';
    ov.set({material: Q('#momat').value});
    Q('#momat').onchange = e => { ov.set({material: e.target.value}); ls('celeris-mr-material', e.target.value); };
    if (Q('#mscol') && ov.mapByModel) {               // the map coloured by the model (modelview.js mapByModel)
      let sc = {on: false, r: 4};
      try { Object.assign(sc, JSON.parse(ls('celeris-mr-mapcol') || '{}')); } catch (e) { /* defaults */ }
      const scApply = () => {
        Q('#mscol').checked = sc.on; Q('#mscolr').hidden = !sc.on; Q('#mscolv').value = sc.r; Q('#mscolvv').textContent = `${sc.r} Å`;
        ov.mapByModel({on: sc.on, radius: sc.r}); mapColOn = !!sc.on; ls('celeris-mr-mapcol', JSON.stringify(sc));
      };
      Q('#mscol').onchange = e => { sc.on = e.target.checked; scApply(); };
      Q('#mscolv').oninput = e => { sc.r = +e.target.value; scApply(); };
      scApply();
    } else if (Q('#mscol')) Q('#mscol').closest('.mvp-tog').hidden = true;
    // ligands everywhere: the choice made here (remembered per browser), else on for a model with a few ligands /
    // sugars (modelgeom ligandsShown: a bound inhibitor is not hidden away from the residue chosen)
    const lig0 = !!(trace && GEO && GEO.ligandsShown) && GEO.ligandsShown(trace, GEO.kinds(trace), ls('celeris-mr-ligands'));
    Q('#molig').checked = lig0; ov.set({ligands: lig0});
    Q('#molig').onchange = e => { ov.set({ligands: e.target.checked}); if (e.isTrusted) ls('celeris-mr-ligands', e.target.checked ? '1' : '0'); };
    Q('#mowat').onchange = e => ov.set({waters: e.target.checked});
    // depth and focus (modelview.js fogRange / the front cut), remembered per browser
    const DEPTH0 = {fog: 100, from: 3, len: 16, front: 11};
    let dep = Object.assign({}, DEPTH0);
    try { Object.assign(dep, JSON.parse(ls('celeris-mr-depth') || '{}')); } catch (e) { /* defaults */ }
    const depthApply = (save = true) => {
      ov.set({fog: dep.fog / 100, depth_from_a: dep.from, depth_len_a: dep.len, front_a: dep.front});
      Q('#mofog').value = dep.fog; Q('#mofogv').textContent = `${dep.fog} %`;
      Q('#mdf').value = dep.from; Q('#mdfv').textContent = `${dep.from} Å`;
      Q('#mdl').value = dep.len; Q('#mdlv').textContent = `${dep.len} Å`;
      Q('#mdc').value = dep.front; Q('#mdcv').textContent = dep.front >= 40 ? 'off' : `${dep.front} Å`;
      if (save) ls('celeris-mr-depth', JSON.stringify(dep));
    };
    [['#mofog', 'fog'], ['#mdf', 'from'], ['#mdl', 'len'], ['#mdc', 'front']].forEach(([id, k]) => { Q(id).oninput = e => { dep[k] = +e.target.value; depthApply(); }; });
    Q('#mdr').onclick = () => { dep = Object.assign({}, DEPTH0); depthApply(); };
    depthApply(false);
    Q('#motr').oninput = e => { ov.set({transparency: +e.target.value / 100}); Q('#motrv').textContent = `${e.target.value} %`; };
    Q('#monbr').oninput = e => { ov.set({nbr_a: +e.target.value}); Q('#monbrv').textContent = `${e.target.value} Å`; ls('celeris-mr-nbr', e.target.value); };
    { const v = parseFloat(ls('celeris-mr-nbr')); if (isFinite(v)) { Q('#monbr').value = String(Math.max(0, Math.min(10, v))); Q('#monbrv').textContent = `${Q('#monbr').value} Å`; }
      ov.set({nbr_a: +Q('#monbr').value}); }
    const clip = v => {
      ov.set({clip: v}); on('cl', v);
      Q('#mvcld').hidden = v === 'off'; Q('#mvclt').hidden = v === 'off' || v === 'beside';
      Q('#mvclp').hidden = Q('#mvclh').hidden = v === 'off' || v === 'beside';
      const sb = Q('#mslab'); if (sb) { sb.classList.toggle('on', v !== 'off'); sb.setAttribute('aria-pressed', String(v !== 'off')); }
      Q('#moclt').title = v === 'section' ? 'atoms this far in front of the plane are drawn; 0: only their cut faces' : 'the slab\'s thickness';
    };
    st.querySelectorAll('[data-cl]').forEach(b => b.onclick = () => clip(b.dataset.cl));
    Q('#mocld').oninput = e => { ov.set({clip_depth_a: +e.target.value}); Q('#mocldv').textContent = `${e.target.value} Å`; };
    Q('#moclt').oninput = e => { ov.set({clip_thick_a: +e.target.value}); Q('#mocltv').textContent = `${e.target.value} Å`; };
    const setRange = (id, v) => { const el = Q(id); el.value = String(Math.max(+el.min, Math.min(+el.max, v))); el.dispatchEvent(new Event('input')); return +el.value; };
    st.querySelectorAll('[data-clt]').forEach(b => b.onclick = () => setRange('#moclt', +b.dataset.clt));
    Q('#mvclc').onclick = () => setRange('#mocld', 0);
    if (Q('#mslab')) Q('#mslab').onclick = () => clip(ov.state && ov.state.clip !== 'off' ? 'off' : 'slab');
    clipWheel = (kind, s) => {                 // Shift + wheel: through the map, Ctrl + wheel: thickness (0.5 A a notch)
      if (kind === 'depth') setRange('#mocld', (ov.state && ov.slabDepth !== undefined ? ov.slabDepth : +Q('#mocld').value) + 0.5 * s);
      else setRange('#moclt', Math.max(1, +Q('#moclt').value + 0.5 * s));
      lvNote.textContent = `Slab ${(+Q('#mocld').value).toFixed(1)} Å from the centre · ${(+Q('#moclt').value).toFixed(1)} Å thick`;
      lvNote.classList.add('on'); clearTimeout(lvT); lvT = setTimeout(() => lvNote.classList.remove('on'), 1400);
    };
    clip('off');
  }
  const surf = v => { if (ov.setSurface) ov.setSurface(v); else vw.setSurface && vw.setSurface(v);
    v = ov.setSurface && ov.state ? ov.state.surface : vw.surface ? vw.surface.mode : v;   // (the style drawn: the mesh after a lost context)
    on('ms', v); if (!ov.setSurface) ov.set({fade: v === 'solid'});
    if (Q('#mvmesh')) Q('#mvmesh').hidden = !(v === 'mesh' && ov.meshStyle); };
  if (Q('#mmw') && ov.meshStyle) {                   // the mesh's look (modelview.js meshStyle; Fine: modelmap.js samples at half a voxel)
    let ms = {w: 1.25, c: 'coot', q: 85, f: false, s: 'auto'};
    try { Object.assign(ms, JSON.parse(ls('celeris-mr-mesh') || '{}')); } catch (e) { /* defaults */ }
    // the map colour: the page's own over the viewer's palette (dash.js keeps that one in celeris-v3-base for every page),
    // in every surface style and the mesh lines alike; 'viewer' gives the palette's colour back
    const viewerBase = () => { try { const saved = JSON.parse(localStorage.getItem('celeris-v3-appearance') || 'null'); return saved?.scene?.colors?.base ?? (localStorage.getItem('celeris-v3-base') || ''); } catch (e) { return ''; } };
    const meshApply = (save = true) => {
      const own = ms.c !== 'viewer', col = (MESH_COLS.find(x => x[0] === ms.c) || MESH_COLS[0])[2];
      if (vw.setColors) vw.setColors({base: own ? rgbHex(col) : viewerBase()});
      // (the mesh style: mapmesh.js setStyle - modelmap.js, the model view's and the map views' own lines read it)
      // (a change: the page's lines made again at once - modelmap.js _meshRestyle - so none in the old style is drawn)
      const was = window.CelerisMapMesh && CelerisMapMesh.style ? CelerisMapMesh.style() : ms.s;
      if (window.CelerisMapMesh && CelerisMapMesh.setStyle) ms.s = CelerisMapMesh.setStyle(ms.s);
      if (ms.s !== was && typeof st._meshRestyle === 'function') st._meshRestyle();
      ov.meshStyle({width: ms.w, cue: ms.q / 100, coot: own ? col : MESH_COLS[0][2]}); st._meshFine = !!ms.f;     // (modelmap.js reads _meshFine)
      Q('#mmst').value = ms.s;
      Q('#mmw').value = ms.w; Q('#mmwv').textContent = `${ms.w} px`; Q('#mmc').value = ms.c; Q('#mmq').value = ms.q; Q('#mmqv').textContent = `${ms.q} %`; Q('#mmf').checked = !!ms.f;
      if (save) ls('celeris-mr-mesh', JSON.stringify(ms));
    };
    Q('#mmw').oninput = e => { ms.w = +e.target.value; meshApply(); };
    Q('#mmc').onchange = e => { ms.c = e.target.value; meshApply(); };
    Q('#mmq').oninput = e => { ms.q = +e.target.value; meshApply(); };
    Q('#mmf').onchange = e => { ms.f = e.target.checked; meshApply(); };
    Q('#mmst').onchange = e => { ms.s = e.target.value; meshApply(); };
    // Automatic says when it draws the grid contours (modelmap.js: the view's lines, by the drawn region's cells)
    st._meshShown = ({setting, style}) => {
      const o = Q('#mmst option[value="auto"]');
      if (o) o.textContent = setting === 'auto' && style === 'grid' ? 'Automatic (grid contours: large region)' : 'Automatic';
    };
    meshApply(false);
    // A colour chosen in Appearance becomes the map's colour for later mesh adjustments too.
    if (ctl) ctl.addEventListener('click', e => { if (e.target.closest('[data-palette], .v3greset, [data-scene], [data-saved-scene], [data-render-mode]') && ms.c !== 'viewer') { ms.c = 'viewer'; Q('#mmc').value = 'viewer'; ls('celeris-mr-mesh', JSON.stringify(ms)); } });
    if (ctl && Q('#v3g-base')) Q('#v3g-base').addEventListener('input', () => { if (ms.c !== 'viewer') { ms.c = 'viewer'; Q('#mmc').value = 'viewer'; ls('celeris-mr-mesh', JSON.stringify(ms)); } });
  }
  // (a click is the user's own choice: the next map opens in it - CelerisVolume.surfacePref; the default is the mesh)
  st.querySelectorAll('[data-ms]').forEach(b => b.onclick = () => { if (window.CelerisVolume && CelerisVolume.rememberSurface) CelerisVolume.rememberSurface(b.dataset.ms, ov.state ? ov.state.transparency : 0, 'model'); surf(b.dataset.ms); });
  if (Q('#mshowall')) Q('#mshowall').onclick = () => whole();
  if (Q('#mmrad')) {                                 // the mesh's map radius (Coot's), remembered per browser
    if (!ov.setMapRadius) Q('#mmrad').closest('label').hidden = true;
    else {
      let r0 = 15; try { const v = localStorage.getItem('celeris-mr-mapradius'); if (v !== null && v !== '') r0 = +v; } catch (e) {}
      Q('#mmrad').value = String(r0); ov.setMapRadius(r0);
      Q('#mmrad').oninput = e => { const v = Math.max(0, +e.target.value || 0); ov.setMapRadius(v);
        try { localStorage.setItem('celeris-mr-mapradius', String(v)); } catch (x) {} };
    }
  }
  // the opening style: the mesh, or the user's own choice (CelerisVolume.surfacePref); a software renderer stays solid
  // (its Coot mesh pass is the slowest style there)
  surf(soft ? 'solid' : window.CelerisVolume && CelerisVolume.surfacePref ? CelerisVolume.surfacePref('model').mode : 'mesh');
  if (geom && window.CelerisV3Tools) {
    CelerisV3Tools.bindModel(vw, {
      get: () => { const s = ov.state; return {look:s.look, material:s.material, mode:s.mode, colorBy:s.colorBy, width:s.width, surface:s.surface, transparency:s.transparency}; },
      set: s => {
        // Restore only appearance fields; editing, focus, zones and clipping remain under their own controls.
        const looks = ['bright', 'coot', 'cootchain', 'dim_rim'], modes = ['ribbon', 'sticks', 'trace', 'off'];
        const colors = cols.map(x => x[0]);
        const x = {material:['standard','matte','soft','full'].includes(s.material)?s.material:(ov.state.material||'soft'),look: looks.includes(s.look === 'classic' ? 'dim_rim' : s.look) ? (s.look === 'classic' ? 'dim_rim' : s.look) : 'bright', mode: modes.includes(s.mode) ? s.mode : 'ribbon',
          colorBy: colors.includes(s.colorBy) ? s.colorBy : 'chain', width: Math.min(3, Math.max(0.5, Number(s.width) || 1)),
          transparency: Math.min(0.9, Math.max(0, Number(s.transparency) || 0))};
        ov.set(x); surf(['solid','transparent','mesh'].includes(s.surface) ? s.surface : 'transparent');
        on('mo', x.mode); Q('#mocol').value=x.colorBy; Q('#molook').value=x.look;Q('#momat').value=x.material;
        Q('#mowid').value=x.width; Q('#mowv').textContent=`${x.width}×`;
        Q('#motr').value=x.transparency*100; Q('#motrv').textContent=`${Math.round(x.transparency*100)} %`; ramp();
      }
    });
    const modelAppearanceChanged = e => {
      if (!e.target.id.startsWith('v3g-')) CelerisV3Tools.modelChanged(vw);
    };
    panel.addEventListener('input', modelAppearanceChanged);
    panel.addEventListener('change', modelAppearanceChanged);
    // The representation/surface buttons sit in the quick bar, outside Display.
    qbar.addEventListener('click', e => {
      if (e.target.closest('[data-mo], [data-ms]')) CelerisV3Tools.modelChanged(vw);
    });
  }

  // the map shown and refined against, its B, and Coot's mesh as lines (web/modelmap.js)
  if (window.CelerisModelMap && geom && ov.setMeshLines) {
    st._mapctl = window.CelerisModelMap.attach({bar: qDen, root: st, job: j.name, api: o.api, vw, ov, sigmaOf, levelNow, setLevel, editable, editor: () => st._edit || null,
      levelNote: t => { lvNote.textContent = t; lvNote.classList.add('on'); clearTimeout(lvT); lvT = setTimeout(() => lvNote.classList.remove('on'), 1400); }});
    { const mc = st._mapctl; leaving.push(() => mc.close(true)); }     // (its 120 ms timer and the map it holds end with the page)
  }
  // the Structures panel (web/modelstructs.js): other models beside this one, superposed or compared; this one's row drives
  // the Model controls above (Display > Model)
  // another structure made active (the panel's Make active): this page mounted again on its report, or back on the job's
  const switchTo = (id, files, name) => {
    const base = o.home || o, bj = base.job, nm = x => x.path.split('/').pop().replace(/^j\d+_/, '');
    st._mrGen++;
    if (!files) { mount(st, Object.assign({}, base, {full: true, exemplar: false, active: null, home: null})); return; }
    const mine = new Set(Object.keys(files));
    const drop = /^(compare(_input)?\.json|report_input\.json|residues_input\.csv|refinement\.json|side_chains\.json|solutions\.json|fragments\.json|transform\.json)$/;
    const keep = (bj.files || []).filter(x => !mine.has(nm(x)) && !drop.test(nm(x)));
    const job2 = Object.assign({}, bj, {files: keep.concat(Object.values(files).map(p => ({path: p}))), summary: {}});
    mount(st, Object.assign({}, base, {job: job2, full: true, exemplar: false, active: {id, name}, home: base}));
  };
  if (o.active && Q('.mr-side')) {
    const b = document.createElement('div'); b.className = 'mr-exopen mr-actbar';
    b.innerHTML = `<span class="muted">Showing <b>${esc(o.active.name || o.active.id)}</b>: its numbers, checks and residues, scored in this job's map</span><button type="button" id="mrback" title="the job's own model and its report again">Back to the job's model</button>`;
    Q('.mr-side').prepend(b);
    b.querySelector('#mrback').onclick = () => switchTo(null, null);
  }
  if (window.CelerisModelStructs && geom && ov.setOthers && Q('#mrstructs')) {
    st._structs = window.CelerisModelStructs.attach({root: st, host: Q('#mrstructs'), job: j.name, api: o.api, ov,
      activeId: o.active ? o.active.id : null, onActivate: exMode ? null : switchTo,
      active: {mode: () => ov.state.mode, setMode: m => { const b = st.querySelector(`[data-mo="${m}"]`); if (b) b.click(); else ov.set({mode: m}); },
        colour: () => (Q('#mocol') || {}).value, setColour: c => { const x = Q('#mocol'); if (x) { x.value = c; x.dispatchEvent(new Event('change')); } }, colours: cols}});
  } else if (Q('#mrstructs')) Q('#mrstructs').innerHTML = '<p class="muted" style="font-size:12px">Other structures need the 3D model view (WebGL2) in this browser.</p>';
  if (ex) ex.viewerReady({ov, vw, geom});
  // the solutions: preview the ticked ones (each in its colour), place them in a new job
  const ticked = () => [...st.querySelectorAll('[data-sol]')].filter(c => c.checked).map(c => +c.dataset.sol);
  const preview = () => {
    const t = ticked();
    ov.extra(t.map((i, k) => ({xyz: (sol.traces || [])[i] || [], color: PV[k % PV.length], label: `#${i + 1}`})));
    const nt = Q('#mrsoln'); if (nt) nt.textContent = t.length ? `${t.length} ticked` : '';
  };
  if (Q('#mrsolpv')) {
    Q('#mrsolpv').onclick = preview;
    st.querySelectorAll('[data-sol]').forEach(c => c.onchange = () => { if (ov.state && st._pv) preview(); });
    Q('#mrsolpv').addEventListener('click', () => { st._pv = true; });
    Q('#mrsolfit').onclick = () => {
      const t = ticked(); if (!t.length || !o.jobForm) return;
      const P_ = j.params || {};
      const keep = ['map', 'model', 'assembly', 'chains', 'cls', 'map_path', 'resolution_a', 'sym', 'check_hand', 'region', 'validate', 'q_scores'];
      const prm = Object.fromEntries(keep.filter(k => P_[k] !== undefined).map(k => [k, P_[k]]));
      const jid = typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
      o.jobForm('FitModel', {...prm, from_fit: jid, solutions: t.map(i => i + 1).join(', '), copies: String(t.length), __from: jid});
    };
  }
  // the density's zone: all, near the model, a chain or the chosen residue; a chosen residue turns it on until the user says otherwise
  let denAuto = true, selT = -1;
  const zoneSet = () => {
    const sc = Q('#mozs').value, r = +Q('#mozr').value;
    Q('#mozrv').textContent = `${r} Å`;
    const nz = Q('#mozn'); const n_ = nz ? (+nz.value || 0) : 1;
    const dust = Q('#v3d');
    if (sc !== 'all' && dust && dust.checked) { dust.checked = false; dust.dispatchEvent(new Event('change', {bubbles: true})); }   // dust near a residue at a low level is density too
    const z = {on: sc !== 'all', radius_a: r, n: n_};
    if (sc.startsWith('chain:')) Object.assign(z, {scope: 'chain', chain: sc.slice(6)});
    else if (sc === 'near' && selT >= 0) Object.assign(z, {scope: 'near', around: selT});
    else if (sc === 'near' || sc === 'centre') z.on = false;
    else Object.assign(z, {scope: 'model'});
    ov.zone(z);
    if (ov.centreSphere) ov.centreSphere(sc === 'centre');
  };
  Q('#mozr').oninput = zoneSet;
  Q('#mozs').onchange = () => { denAuto = false; zoneSet(); };
  if (Q('#mozn')) Q('#mozn').oninput = zoneSet;
  // going to a residue: the view, its zone, the density around it
  goTo = (ti, i, fly = true) => {
    selT = ti;
    if (ed) ed.chosen(ti);
    if (ex) ex.chosen(ti);
    if (ti < 0) return;
    if (denAuto) Q('#mozs').value = 'near';
    zoneSet();
    ov.focus(ti, geom ? {fly: fly === 'centre' ? false : fly} : undefined);
    if (ov.reveal) ov.reveal(ti);                 // a ligand, sugar or ion: drawn from now on, Ligands ticked or not (modelview reveal)
    if (fly === 'centre' && ov.centre) ov.centre(ti);             // Space: centred on it, the zoom kept (Coot)
    if (i < 0) {                                  // a residue the report does not list (a water, an ion): the fields only
      const key = String(trace.residues.key[ti]).split(':');
      if (key[0] && Q('#mogc')) Q('#mogc').value = key[0];
      Q('#mogr').value = key[1] || '';
      Q('#mrcur').innerHTML = `<b>${esc(String(trace.residues.key[ti]).replace(/:/g, ' '))}</b> · not in the report's residue table`;
    }
  };
  // a residue clicked on the 3D view: as in the plots (a residue the report does not list, a water or ion: the view only)
  ov._pick = (ti, e) => {
    if (ex && e && (e.shiftKey || e.altKey) && ex.extend && ex.extend(ti)) return;      // Exemplar: Shift- / Alt-click a range from the chosen residue
    const i = rIdx(trace.residues.key[ti]); if (i !== undefined) choose(i, '3d'); else goTo(ti, -1, tabNow !== 'edit'); };
  // double-click / middle-click on a residue: chosen and centred, the zoom kept
  ov._centre = ti => { ov._pick(ti); if (ov.centre) ov.centre(ti); };
  // a middle-drag: the density zone of a chosen residue becomes the sphere about the view's centre, so it follows the move
  ov._pan = () => { if (Q('#mozs').value === 'near') { Q('#mozs').value = 'centre'; zoneSet(); } };
  // the bar's Go to (chain and number; the chosen residue's chain when only a number) and Back (the view's last spot)
  const goField = Q('#mgoto'), backBtn = Q('#mgback');
  // also: a residue name (HOH 901, A:123:GLU), an atom after the residue (A123 OE1: the editor's atom names) and a
  // position in Å (x y z, the model's frame)
  const goTo3 = t => {
    const m = t.match(/^\s*(-?\d+(?:\.\d+)?)[\s,;]+(-?\d+(?:\.\d+)?)[\s,;]+(-?\d+(?:\.\d+)?)\s*$/);
    if (!m || !ov.centreAt) return false;
    const ap = trace.apix || 1, o_ = trace.origin || [0, 0, 0];
    ov.centreAt([+m[1], +m[2], +m[3]].map((v, k) => (v - o_[k]) / ap), {span_a: 14});
    return true;
  };
  const goNamed = (t, ch) => {                    // [chain] number [residue name] [atom], any order of name / number
    const tok = t.replace(/:/g, ' ').trim().split(/\s+/), keys = trace.residues.key;
    let num = null, chain = '', rn = '', atom = '';
    for (const x of tok) {
      const mm = x.match(/^([A-Za-z]{1,2})?(-?\d+)[A-Za-z]?$/);
      if (num === null && mm) { num = mm[2]; if (mm[1]) chain = mm[1]; }
      else if (num === null && /^[A-Za-z0-9]{1,2}$/.test(x) && !chain) chain = x;
      else if (num === null && /^[A-Za-z]{3}$/.test(x)) rn = x.toUpperCase();
      else if (num !== null && !rn && /^[A-Za-z]{3}$/.test(x) && keys.some(k => String(k).toUpperCase().endsWith(':' + x.toUpperCase()))) rn = x.toUpperCase();
      else if (num !== null) atom = x;
    }
    if (num === null) return false;
    const find = c => keys.findIndex(k => { const p = String(k).split(':'); return p[1] === num && (!c || p[0] === c) && (!rn || String(p[2]).toUpperCase() === rn); });
    let ti = find(chain || (rn ? '' : ch));
    if (ti < 0 && !chain) ti = find('');
    if (ti < 0) return false;
    const i = rIdx(keys[ti]);
    if (i !== undefined) choose(i, 'go'); else goTo(ti, -1, true);
    if (atom) {
      const a = ed && ed.atomOf ? ed.atomOf(ti, atom) : null;
      if (a !== null && ov.centreAt) setTimeout(() => ov.centreAt([0, 1, 2].map(k => trace.xyz[3 * a + k]), {span_a: 12}), 350);
    }
    return true;
  };
  const goText = () => {
    const t = goField.value.trim(); if (!t) return;
    const ch = sel >= 0 ? R.chain[sel] : (Q('#mogc') ? Q('#mogc').value : '');
    if (goTo3(t) || (/[A-Za-z]{3}|\s\S+\s|\d\s+[A-Za-z]/.test(t) && goNamed(t, ch))) { goField.setCustomValidity(''); goField.blur(); return; }
    let i = GEO.findResidue(R.key, ch, t);
    if (i < 0 && !/^[A-Za-z0-9]+[\s:]/.test(t)) i = GEO.findResidue(R.key, '', t);             // a number in no chosen chain: the first
    if (i >= 0) { goField.setCustomValidity(''); choose(i, 'go'); goField.blur(); return; }
    const ti = GEO.findResidue(trace.residues.key, ch, t);                                    // a water or an ion: the view only
    if (ti >= 0) { goField.setCustomValidity(''); goTo(ti, -1, true); goField.blur(); return; }
    if (goNamed(t, ch)) { goField.setCustomValidity(''); goField.blur(); return; }
    goField.setCustomValidity('no such residue, atom or position (A123, A:123:GLU, HOH 901, A123 OE1, x y z in Å)'); goField.reportValidity();
  };
  if (goField) {
    goField.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); goText(); } else if (e.key === 'Escape') goField.blur(); };
    goField.oninput = () => goField.setCustomValidity('');
  }
  goBack = () => {
    const s_ = ov.peekBack && ov.peekBack(); if (!s_) return;
    if (s_.r >= 0) {                                    // the residue chosen there, chosen again without a new flight
      const i = rIdx(trace.residues.key[s_.r]);
      selT = s_.r; if (ed) ed.chosen(s_.r);
      if (i !== undefined) choose(i, 'back');
      else ov.focus(s_.r, {fly: false});
    }
    ov.back();
  };
  if (backBtn) backBtn.onclick = () => goBack();
  // a residue from the Edit tab's list of problems: chosen, the view goes to it as the To check list's does
  const goEdit = ti => { const i = rIdx(trace.residues.key[ti]); if (i !== undefined) choose(i, 'edit'); else goTo(ti, -1); };
  whole = () => {
    if (!wholeShown && ov.markSpot) ov.markSpot();     // where the view was: Back, or a double-click on empty space, returns
    wholeShown = true;
    ov.unfocus(); if (!geom) ov.highlight(-1);
    sel = -1; selT = -1; wk = -1; st._sel = -1;
    Q('#mozs').value = 'all'; denAuto = true; zoneSet();
    if (ov.home) ov.home(); else vw.setDist(vw.state.home || 1.9);
    st.querySelectorAll('#mobad button.on, .mr-t tr.on').forEach(x => x.classList.remove('on'));
    Q('#mrcur').textContent = 'click a residue: here, in the view or in a list';
    drawRes(); drawRama();
  };
  // a double-click on empty space: the whole view; again (nothing chosen since): back to where the view was, its residue
  // chosen again (not the first chain's first residue)
  ov._reset = () => { if (wholeShown && ov.peekBack && ov.peekBack()) { wholeShown = false; goBack(); } else whole(); };
  zoneSet();
  if(ctl&&window.CelerisV3Tools) CelerisV3Tools.organize(vw,ctl);
  // the edits added or removed atoms: the view's model made again from the worker's trace (the report's residues stay the job's)
  function retrace(t) {
    const old = selT >= 0 ? trace.residues.key[selT] : null;
    for (const k of Object.keys(trace)) delete trace[k];
    Object.assign(trace, t);
    reindex();
    const keys = trace.residues.key || [], baseIdx = new Map((baselineR.key || []).map((k, i) => [k, i]));
    // Current topology is the navigation source. Saved scores are matched only
    // to identical residue identities; a mutation never inherits the old score.
    for (const [key, values] of Object.entries(baselineR)) if (Array.isArray(values))
      R[key] = keys.map(k => { const i = baseIdx.get(k); return i === undefined ? null : values[i]; });
    R.key = keys.slice(); R.chain = keys.map(k => String(k).split(':')[0]);
    R.num = keys.map(k => String(k).split(':')[1]); R.name = keys.map(k => String(k).split(':').slice(2).join(':'));
    for (const key of ['phi', 'psi', 'rama', 'rama_class', 'cis', 'clashes', 'bond_z', 'bond_what', 'missing', 'kind', 'b']) if (trace.residues[key]) R[key] = trace.residues[key].slice();
    nres = keys.length; chains = [...new Set(R.chain)]; sequencePositions();
    keyIdx.clear(); keyNum.clear(); keys.forEach((k, i) => { keyIdx.set(k, i); keyNum.set(cn(k), i); });
    for (const id of ['#mrch', '#mogc']) { const field = Q(id), was = field.value;
      field.innerHTML = (id === '#mrch' && chains.length > 1 ? '<option value="">all chains</option>' : '') + chains.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
      field.value = chains.includes(was) ? was : (id === '#mrch' && chains.length > 1 ? '' : chains[0] || ''); }
    Q('#mrsequence-label').textContent = 'Current sequence · job Q / CC';
    Q('#mrsequence-label').title = 'Sequence and geometry follow edits. Q and CC on this strip are saved job scores; current local results are in the active edit card.';
    if (R.b && trace.residues && GEO) trace.residues.b = trace.residues.key.map(k => { const i = rIdx(k); return i === undefined ? null : R.b[i]; });
    ov.setTrace(trace);
    selT = old !== null ? (tIdx(old) ?? -1) : -1;
    if (old !== null && selT < 0) {                // the chosen residue was deleted: the nearest one left in its chain stays
      const [oc, on_] = String(old).split(':'), n0 = parseInt(on_, 10);   // in focus, the view where it was (not empty space)
      let best = -1, bd = Infinity;
      (trace.residues.key || []).forEach((k, i) => { const [c_, n_] = String(k).split(':'); const d = Math.abs(parseInt(n_, 10) - n0);
        if (c_ === oc && isFinite(d) && (d < bd || (d === bd && parseInt(n_, 10) < n0))) { bd = d; best = i; } });
      selT = best;
    }
    sel = selT >= 0 ? (rIdx(trace.residues.key[selT]) ?? -1) : -1;
    st._sel = sel;
    if (sel >= 0) Q('#mrcur').innerHTML = curText(sel);
    else Q('#mrcur').textContent = 'Choose a residue in the current model';
    if (selT >= 0) ov.focus(selT, {fly: false});
    bads = GEO ? GEO.badResidues(R, RS.q_expected ?? null) : [];
    setWorse(); drawFilt(); drawBad();
    zoneSet(); drawRes(); drawRama();
    if (ex) ex.retraced();
  }
  // model editing: zone refine, tug, anneal, building (web/modeledit.js; a refined or fitted model, with the 3D renderer)
  const edPane = Q('#mredit');
  if (edPane) {
    if (geom && window.CelerisModelEdit) {
      ed = window.CelerisModelEdit.mount({st, j, o, ov, host, pane: edPane, trace, selected: () => selT, go: goEdit, retrace, root: ex ? st : null,
        // Shift+Delete / Ctrl+Delete in Exemplar: its selection (range, helix, domain, chain) and the chain of it
        deleteSelection: ex ? () => ex.deleteSelection() : null, deleteChain: ex ? () => ex.deleteChain() : null,
        superpose: ex ? () => (ex.superpose ? ex.superpose() : null) : null,     // (z: Exemplar's Superpose panel)
        // after every accepted edit, undo, redo or restored version: the Numbers card and the header follow the edited model
        onStats: (stats, edits) => { live = stats || null; liveEdits = +edits || 0; drawRefineNumbers(); if (ex) ex.stats(stats, liveEdits); },
        onProblems: () => { drawBad(); if (ex) ex.problems(); },
        onRun: () => { if (ex) ex.edit(); },             // (Exemplar's edit card: the open edit and its effect)        // the To check list: what the edits fixed, what they made
        show: k => { for (const [id, key] of [['#mowat', 'waters'], ['#molig', 'ligands']]) if (k[key] && Q(id) && !Q(id).checked) { Q(id).checked = true; Q(id).dispatchEvent(new Event('change', {bubbles: true})); } }});
      st._edit = ed;
      // edits kept from an earlier visit (state.json): the edited model measured at once, so the numbers are the edited ones
      if (ed.measure && o.api) o.api('/api/project/modelzone/status?job=' + encodeURIComponent(j.name)).then(r => {
        if (r && r.edits > 0 && !gone()) { kept = r.edits; drawRefineNumbers(); ed.measure(); } }).catch(() => {});
      if (st._mapctl && ed.setMap) ed.setMap(st._mapctl.target);
      if (ex) ex.editorReady(ed);
      else if (tabNow === 'edit') showTab('edit'); else ed.show(false);
    } else edPane.innerHTML = '<p class="muted" style="font-size:12px">Editing needs the 3D model renderer (WebGL2), which this browser does not give.</p>';
  }
  // the job page with edits kept in Exemplar: the Numbers' edited column measured (the editing process's stats; the old
  // page did this through its Edit tab) and the header says so
  if (jobPage && o.api) o.api('/api/project/modelzone/status?job=' + encodeURIComponent(j.name)).then(r => {
    if (!r || !(r.edits > 0) || gone()) return;
    kept = r.edits; drawRefineNumbers();
    const e = Q('#ex5ed'); if (e) e.textContent += ` · ${r.edits} edit${r.edits === 1 ? '' : 's'} kept in Exemplar, not saved as a job yet`;
    return o.api('/api/project/modelzone/op', {job: j.name, op: 'stats'}).then(out => { if (gone() || !out) return; live = out.stats || null; liveEdits = r.edits; drawRefineNumbers(); });
  }).catch(() => {});
  if (sel >= 0) goTo(tIdx(R.key[sel]) ?? -1, sel);       // chosen before the view was ready
}
window.CelerisModelReport = {mount};
})();
