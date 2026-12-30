// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Editing a refined model on the Refine model in map page (modelreport.js mounts it on RefineModel jobs): a
// real-space refinement of a zone that keeps running (Emsley et al. 2010), its tools and its validation lists, on the RefineModel restraints and map term
// (celeris/modelzone.py, celeris/modeltools.py; served by celeris/modelzone_api.py: one worker process per job).
//   Refine (R): the chosen residue's zone (or a Shift-clicked range in the strip; Chain: the whole chain; Regularize: no map)
//     refined continuously - the coordinates stream into the view - until Accept (Enter, a) or Reject (Esc); a refine
//     elsewhere - the residue chosen in a list or by n / p - keeps it (an undoable edit) and goes on there.
//   While a zone is open (refining, settled, a proposal) the view's clicks pick only its atoms (modelview pickLimit; the
//     zone atom nearest the pointer, the one in front within ON_PX): a click, double / middle click, Ctrl-drag, move or
//     tug drag, or R / x / t / h with the pointer on another residue (not the chosen one) does nothing but say "outside the
//     refining zone"; lists, the sequence, the queue and n / p / Space still choose anywhere (explicit choices).
//   While it runs, Ctrl-drag (Cmd-drag; macOS's Ctrl+click may come as the right button) an atom of the zone: a spring pulls
//     it toward the pointer; released, the zone settles; a pull during another request waits for it. Ctrl-dragging an atom
//     with nothing running starts a refinement around it. Tug mode (u): a plain drag that starts on an atom (within
//     ON_ATOM_PX, hand cursor) grabs it, any other drag turns the view.
//   Mouse (Coot's): left-drag turns, right-drag down / up zooms in / out (Coot), middle-drag moves (Shift-drag too), wheel = the map's level
//     (Shift / Ctrl + wheel zoom), click chooses a residue (the view stays), double-click or middle-click centres on it,
//     double-click on empty space shows everything; Space / Shift+Space the next / previous residue, centred. Ctrl+Shift-click pins.
//   Build: mutate, add a residue at a terminus, delete a residue / side chain, cis <-> trans, sugars on Asn / Ser / Thr /
//   sugars (any of glycans.SUGARS at a chosen O), the glycan trees followed sugar by sugar (Next sugar, Build tree) and walked
//   (parent / child / next branch), waters
//     (found at map peaks, or placed at the centre) and ions (modelbuild.py); atoms added or removed: the model is drawn again.
//   Numbers (always shown): CC_mask, Q, Ramachandran, rotamers, clashscore, bond / angle rmsd of the model and the zone, the change
//     since the job's model (modelstats.py). Versions: saved by hand or after every accepted edit, any one restored (an undoable edit); current.cif / .pdb autosaved.
//   Problems: Ramachandran / rotamer outliers, clashes, low Q, cis and twisted peptides, geometry outliers and missing atoms
//     of the whole model (n / p next / previous), each open, fixed or new, checked again near every accepted edit; the chosen
//     one's tools (modelgeom.js fixesFor), the one to try first on s. A click in the page's To check list lands here on that
//     residue (problem(): it waits while the editing process starts), an open edit kept.
//   Tools on the chosen residue: auto-fit rotamer, rotamers one by one (, .), pepflip, backrub, rigid body, anneal.
//   Flexible fit (d; Shift+D the chain; modelflex.py): the strip's range / the zone / the chain pulled into the map from
//     several A away (blurred map levels, coarse to fine, an elastic network and the helix / strand H-bonds keep its shape),
//     streamed like Refine; pulls work while it runs, Accept keeps it as one edit.
//   Swing (Shift+Z, ▶ the next placement; modelswing.py): a chain end (the chosen residue to the nearer end, or a range at an
//     end) turned about its anchor's C-alpha over all orientations, the best distinct placements in the blurred map less
//     clashes, each mended by a flexible fit; hinge +1..+3 tries anchors further in.
//   Undo (Ctrl+Z) / Redo (Ctrl+Y); Save as a new model = a new RefineModel job holding the edited model.
// The job's own files never change; accepted edits are kept in its data/NNN/model_edit/ until saved.
(function () {
'use strict';
const STYLE = `
.mr-edbar { position: absolute; left: 8px; right: 8px; bottom: 8px; z-index: 4; display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px;
  padding: 5px 8px; border-radius: 8px; background: rgba(12,14,18,0.82); color: #e8e8e8; font-size: 12px; pointer-events: auto; }
.mr-edbar[hidden] { display: none; }
.mr-edbar button { padding: 3px 9px; font-size: 12px; }
.mr-edbar button.go { font-weight: 600; }
.mr-edbar button.on { outline: 2px solid #ff5ad1; }
.mr-edbar .sep { width: 1px; align-self: stretch; background: rgba(255,255,255,0.18); margin: 0 2px; }
.mr-edbar label { display: inline-flex; align-items: center; gap: 4px; color: #bbb; }
.mr-edbar input[type=number] { width: 3.6em; padding: 1px 3px; }
.mr-edbar .msg { flex: 1 1 12rem; min-width: 8rem; color: #cfd6e0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mr-edbar .msg.err { color: #ff9d7a; }
.mr-edbar kbd { font-size: 10px; opacity: 0.75; margin-left: 3px; }
.mr-edbar .mz-live { display: inline-flex; align-items: center; gap: 5px; color: #cfd6e0; font-variant-numeric: tabular-nums; white-space: nowrap; }
.mr-edbar .mz-live[hidden] { display: none; }
.mz-dot { width: 9px; height: 9px; border-radius: 50%; background: #888; flex: none; }
.mz-dot.running { background: #f2b33d; animation: mzpulse 0.9s ease-in-out infinite; }
.mz-dot.pulling { background: #ff5ad1; }
.mz-dot.settled { background: #3ccf6e; }
.mz-dot.failed { background: #ff6b5a; }
/* an edit waiting for the user (a settled refinement, a proposal): Accept pulses and the run card says so - the old
   one-line message was easy to miss; still, no motion, under prefers-reduced-motion */
#mzacc.mz-ask { background: var(--good, #2fbf5f); color: #04150a; border-color: transparent; font-weight: 600;
  animation: mzask 1.3s ease-in-out infinite; }
@keyframes mzask { 0%, 100% { box-shadow: 0 0 0 0 rgba(47,191,95,.65); } 60% { box-shadow: 0 0 0 7px rgba(47,191,95,0); } }
.mz-askbar { display: flex; align-items: center; gap: 8px; margin: 2px 0 6px; padding: 7px 10px; border-radius: 8px;
  border: 1px solid rgba(47,191,95,.55); background: rgba(47,191,95,.12); color: var(--ink); font-size: 13px;
  animation: mzaskbar 1.3s ease-in-out infinite; }
.mz-askbar b { color: var(--good, #2fbf5f); }
.mz-askbar button { flex: none; }
.mz-askbar span { flex: 1 1 8rem; }
@keyframes mz-glow { 0%, 100% { box-shadow: 0 0 0 0 rgba(242, 179, 61, 0); }
  50% { box-shadow: 0 0 10px 4px rgba(242, 179, 61, 0.95), 0 0 22px 8px rgba(242, 179, 61, 0.45); } }
#mzacc.mz-nudge { animation: mz-glow 0.6s ease-in-out 5; border-color: #f2b33d !important; background: rgba(242, 179, 61, 0.25); color: #ffe2a6; }
#mzrej.mz-nudge { border-color: rgba(242, 179, 61, 0.6) !important; }
#mzrun-card { order: -2; position: sticky; top: 0; z-index: 5; background: var(--surface, #161e2b); border-color: var(--data, #3987e5); max-height: min(28rem, 65vh); overflow: auto; }
.mz-provenance { font-size: 11px; color: var(--ink3); margin: 4px 0; overflow-wrap: anywhere; }
.mz-pane #mzrun-card .mr-ct { font-size: 11.5px; }
.mz-pane #mzrun-card h5 { font-size: 12.5px; }
.mz-askbar, #mzacc.mz-ask { animation: none; }
@keyframes mzaskbar { 0%, 100% { border-color: rgba(47,191,95,.55); } 50% { border-color: rgba(47,191,95,1); } }
@media (prefers-reduced-motion: reduce) { #mzacc.mz-ask, .mz-askbar { animation: none; } }
@keyframes mzpulse { 50% { opacity: 0.35; } }
.mr-view.mz-tug, .mr-view.mz-tug canvas { cursor: crosshair; }
.mr-view.mz-over, .mr-view.mz-over canvas { cursor: grab; }
.mr-view.mz-grab, .mr-view.mz-grab canvas { cursor: grabbing; }
.mz-bar .mz-or { color: var(--muted, #8b95a5); font-size: .85em; white-space: nowrap; }
.mz-pane .mvp-r { display: grid; grid-template-columns: 7.5rem minmax(0, 1fr) 4.2rem; align-items: center; gap: 6px; font-size: 12.5px; }
.mz-tools button { white-space: nowrap; }
.mz-tools .mz-swing { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
.mz-tools .mz-swh { display: inline-flex; align-items: center; gap: 4px; color: var(--ink3); white-space: nowrap; }
.mz-tools .mz-swh select { font-size: 12px; padding: 1px 2px; }
.mz-pane button kbd { font: 10px var(--mono, monospace); opacity: 0.7; margin-left: 5px; padding: 0 3px; border: 1px solid var(--line, #444); border-radius: 3px; }
.mr-edbar .mz-wt input[type=range] { width: 7rem; }
.mr-edbar .mz-wt span { min-width: 2.6em; color: #e8e8e8; font-variant-numeric: tabular-nums; }
/* the keys card (Keys button or ?): over the view, two columns of key and what it does */
.mz-kc { position: absolute; right: 8px; top: 8px; bottom: 56px; z-index: 11; box-sizing: border-box; width: min(560px, calc(100% - 16px)); overflow: auto; overscroll-behavior: contain;
  padding: 10px 12px; border-radius: 10px; background: rgba(12,14,18,0.94); color: #e8e8e8; font-size: 12px; box-shadow: 0 6px 24px rgba(0,0,0,.45); }
.mz-kc h4 { margin: 8px 0 4px; font-size: 12px; color: #9fb4cc; text-transform: uppercase; letter-spacing: .04em; }
.mz-kc h4:first-of-type { margin-top: 0; }
.mz-kc .kg { display: grid; grid-template-columns: 12rem 1fr; gap: 3px 10px; }
.mz-kc kbd { font: 11px var(--mono, monospace); padding: 0 4px; border: 1px solid rgba(255,255,255,.3); border-radius: 3px; white-space: nowrap; }
.mz-kc .x { position: sticky; top: 0; float: right; }
.mz-pane .mz-help { font-size: 11.5px; color: var(--ink3); margin: 2px 0 6px; line-height: 1.35; }
.mz-pane table.mr-ct td.b { font-weight: 600; }
.mz-pane .better { color: var(--good, #0ca30c); } .mz-pane .worse { color: var(--serious, #ec835a); }
.mz-pane .mz-hist { max-height: 8rem; overflow: auto; font-size: 12px; }
.mz-pane .mr-card > h4 { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.mz-pane .mr-card > h4 .grow { flex: 1 1 auto; }
.mz-pane .mr-card > h4 button { font-size: 11.5px; padding: 1px 7px; font-weight: 400; }
.mz-pane > * { flex: none; }
.mz-probs { display: flex; flex-direction: column; gap: 5px; }
.mz-list { display: flex; flex-direction: column; border: 1px solid var(--line); border-radius: 8px; overflow-y: auto; overscroll-behavior: contain;
  max-height: clamp(9rem, 32vh, 26rem); min-height: 5rem; }
.mz-list > div { border-bottom: 1px solid var(--line); }
.mzchecking { opacity: .55; transition: opacity .15s; }   /* an edit's re-check still running: the list and numbers from before it */
.mz-list > div:last-child { border-bottom: 0; }
.mz-list button.row { display: grid; grid-template-columns: minmax(5.2rem, auto) minmax(0, 1fr) auto; gap: 8px; align-items: baseline; width: 100%;
  padding: 4px 8px; border: 0; border-radius: 0; background: transparent; color: var(--ink); font-size: 12.5px; text-align: left; cursor: pointer; }
.mz-list button.row:hover { background: var(--well); }
.mz-list .on > button.row { background: var(--data-dim, rgba(57,135,229,.18)); box-shadow: inset 3px 0 0 var(--data); }
.mz-list button.row b { font-weight: 600; white-space: nowrap; }
.mz-list button.row i { font-style: normal; color: var(--ink3); font-size: 11.5px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.mz-list .iss { display: flex; flex-wrap: wrap; gap: 2px 8px; min-width: 0; font-size: 11.5px; color: var(--ink2); }
.mz-list .iss span { overflow-wrap: anywhere; }
.mz-list .iss .fixed { color: var(--good, #0ca30c); text-decoration: line-through; text-decoration-color: rgba(12,163,12,.5); }
.mz-list .iss .new { color: var(--serious, #ec835a); font-weight: 600; }
.mz-list .acts { display: none; flex-wrap: wrap; gap: 4px; padding: 0 8px 6px 8px; }
.mz-list .on > .acts { display: flex; }
.mz-list .acts button { font-size: 11.5px; padding: 1px 7px; }
.mz-list .acts button.go { font-weight: 600; }
.mz-list .acts .mz-done { font-size: 11.5px; color: var(--good, #0ca30c); }
.mz-list .acts .mz-why { flex-basis: 100%; font-size: 11.5px; color: var(--ink3); line-height: 1.35; }
.mz-pill { font-size: 10.5px; border-radius: 8px; padding: 0 5px; margin-left: 3px; border: 1px solid currentColor; font-weight: 600; }
.mz-sec { border-top: 1px solid var(--line); padding: 4px 0 6px; }
.mz-sec:first-of-type { border-top: 0; }
.mz-sec > summary { cursor: pointer; list-style: none; display: flex; align-items: baseline; gap: 8px; padding: 4px 0 5px; font: 600 11px/1.3 inherit; letter-spacing: .06em; text-transform: uppercase; color: var(--ink2); white-space: nowrap; }
.mz-sec > summary::-webkit-details-marker { display: none; }
.mz-sec > summary::before { content: '▾'; color: var(--ink3); font-size: 10px; width: 9px; flex: none; }
.mz-sec:not([open]) > summary::before { content: '▸'; }
.mz-sec > summary .muted { text-transform: none; letter-spacing: 0; font-weight: 400; font-size: 11px; color: var(--ink3); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; flex: 1 1 0; }
.mz-sec > summary:hover { color: var(--ink); }
.mz-tools .grid { display: grid; grid-template-columns: 5.6rem minmax(0, 1fr); gap: 4px 8px; align-items: center; font-size: 12px; }
.mz-tools .grid > span { color: var(--ink3); }
.mz-tools .grid > div { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; min-width: 0; }
.mz-tools .grid > div.nw { flex-wrap: wrap; }     /* (nowrap clipped Labels, Thread, Copy and Symmetry in Exemplar's narrow Build panel) */
.mz-tools .grid > div > input[type=text], .mz-tools .grid > div > input[type=number] { min-width: 2.6em; flex: 0 1 auto; }
#mzb-ssp { flex: 1 1 100%; min-width: 0; max-width: 100%; text-overflow: ellipsis; }
.mz-tools button { font-size: 12px; padding: 2px 8px; }
.mz-tools .grid > div.mz-hand { grid-column: 1 / -1; display: flex; flex-direction: column; align-items: stretch; gap: 2px; }
.mz-tools .grid > div.mz-hand[hidden] { display: none; }
.mz-tor { display: grid; grid-template-columns: 4.5rem 1fr 3rem; align-items: center; gap: 6px; font-size: 12px; }
.mz-tor output { font-variant-numeric: tabular-nums; text-align: right; }
.mz-tools .rotn { min-width: 0; flex: 0 1 8.5rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; color: var(--ink); font-size: 12px; }
.mz-keys { font-size: 11.5px; color: var(--ink3); line-height: 1.55; }
.mz-keys kbd { font: inherit; font-size: 10.5px; border: 1px solid var(--line); border-radius: 3px; padding: 0 3px; }
.mz-keys b { color: var(--ink2); font-weight: 600; }
.mz-stats { position: sticky; top: 0; z-index: 2; background: var(--surface); box-shadow: 0 2px 6px rgba(0, 0, 0, .25); }
.mz-stats td { color: var(--ink); }
.mz-stats table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.mz-stats th, .mz-stats td { padding: 1px 4px; text-align: right; white-space: nowrap; }
.mz-stats th:first-child, .mz-stats td:first-child { text-align: left; color: var(--ink2); }
.mz-stats thead th { color: var(--ink3); font-weight: 500; font-size: 11px; }
.mz-stats .better { color: var(--good, #0ca30c); } .mz-stats .worse { color: var(--serious, #ec835a); }
.mz-build select { font-size: 12px; padding: 1px 3px; max-width: 6.5rem; }
.mz-build input[type=number] { width: 3.6em; font-size: 12px; padding: 1px 3px; }
.mz-build .mz-glyc { grid-column: 1 / -1; font-size: 11.5px; color: var(--ink3); line-height: 1.35; overflow-wrap: anywhere; }
.mz-build .mz-glyc b { color: var(--ink); font-weight: 600; }
.mz-vers { display: flex; flex-direction: column; max-height: 11rem; overflow-y: auto; font-size: 12px; border: 1px solid var(--line); border-radius: 8px; }
.mz-vers > div { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 8px; padding: 3px 8px; border-bottom: 1px solid var(--line); align-items: center; }
.mz-vers > div:last-child { border-bottom: 0; }
.mz-vers b { font-weight: 600; } .mz-vers i { font-style: normal; color: var(--ink3); font-size: 11px; grid-column: 1; font-variant-numeric: tabular-nums; }
.mz-vers button { font-size: 11.5px; padding: 1px 7px; grid-row: span 2; }
.mz-vers .vs { display: inline-flex; gap: 4px; align-items: center; grid-column: 1; font-size: 11px; color: var(--ink2); }
.mz-vers .vs input[type=color] { width: 18px; height: 14px; padding: 0; border: 1px solid var(--line); border-radius: 3px; background: none; cursor: pointer; }
.mz-vers .vs label { display: inline-flex; gap: 3px; align-items: center; cursor: pointer; }
.mz-vers .stru { color: var(--you); font-size: 10.5px; }
.mz-rlist { display: flex; flex-direction: column; max-height: 10rem; overflow-y: auto; font-size: 12px; border: 1px solid var(--line); border-radius: 8px; margin: 4px 0; }
.mz-rlist > div { display: grid; grid-template-columns: minmax(0, 1fr) auto auto auto auto; gap: 4px; padding: 2px 6px; align-items: center; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; }
.mz-rlist > div:last-child { border-bottom: 0; }
.mz-rlist input { width: 4.6em; font-size: 11.5px; padding: 0 3px; }
.mz-rlist button { font-size: 11px; padding: 0 6px; }
.mz-rlist .z { min-width: 3.2em; text-align: right; }
.mz-ncs { display: flex; flex-wrap: wrap; gap: 2px 10px; font-size: 12px; }
.mz-ncm { display: inline-flex; align-items: center; gap: 3px; } .mz-ncx { padding: 0 4px; font-size: 11px; line-height: 1.3; }
.mz-ncm button[data-ncjoin] { padding: 0 6px; font-size: 11px; }
.mz-env-key { font-size: 11.5px; color: var(--ink3); }
.mz-meas { margin-top: 6px; align-items: center; }
.mz-wl li.on a { font-weight: 700; }
.mz-regt { border-collapse: collapse; margin-top: 4px; font-size: 12px; font-variant-numeric: tabular-nums; }
.mz-regt td { padding: 0 6px; } .mz-regt tr.on td { color: var(--data); font-weight: 600; }
.mz-wsls { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 2px 10px; margin: 4px 0; align-items: center; }
.mz-wsl { display: flex; align-items: center; gap: 4px; font-size: 12px; white-space: nowrap; }
.mz-wsl input[type=range] { flex: 1; min-width: 50px; } .mz-wsl span { font-variant-numeric: tabular-nums; min-width: 3.4em; text-align: right; }
.mz-wsites .mz-wl li.on a[data-ws], .mz-wsites .mz-wl li.on a[data-wp] { color: var(--data); font-weight: 600; } .mz-wsites .mz-wl { max-height: 220px; overflow: auto; }
.mz-wl { margin: 4px 0 0; padding-left: 16px; max-height: 12rem; overflow: auto; font-size: 12px; }
.mz-ph { display: flex; align-items: center; gap: 4px; font-size: 12px; } .mz-ph .mz-ps { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mz-ph .mz-pc, .mz-ph .mz-px { padding: 0 5px; min-width: 0; }
.mz-meas-list { display: flex; flex-direction: column; gap: 2px; margin: 4px 0; font-size: 12px; }
.mz-meas-list:empty { display: none; }
.mz-mi { display: grid; grid-template-columns: 4.6rem minmax(0, 1fr) auto auto; gap: 6px; align-items: center; }
.mz-mi > span:first-child { color: var(--ink3); } .mz-mi .mz-ma { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mz-mi b { color: #ffd23f; font-variant-numeric: tabular-nums; } .mz-mi button { padding: 0 6px; }
.mz-envo { margin-top: 4px; align-items: center; }
.mz-envo select { font-size: 12px; padding: 1px 4px; }
.mz-envo input[type=number] { width: 3.6em; }
.mz-env-key i { display: inline-block; width: 16px; border-top: 2px dashed currentColor; vertical-align: middle; margin: 0 3px 0 6px; }
`;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = (v, d) => (typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '–');
// before -> after rows: [key, label, digits, direction (+1 higher is better), help]
const ROWS = [['q', 'Q-score', 3, 1, 'mean Q of the moving atoms (and those near them)'], ['cc', 'CC', 3, 1, 'correlation of the zone with the map'],
  ['rama_outliers', 'Rama outliers', 0, -1, 'Ramachandran outliers among the moving residues (Top8000)'], ['rotamer_outliers', 'Rotamer outliers', 0, -1, 'side chains outside the rotamer library'],
  ['clashes', 'Clash pairs', 0, -1, 'atom pairs overlapping by 0.4 Å or more with hydrogens placed (MolProbity\'s rule, the model\'s clashscore) of the zone\'s residues and their neighbours'], ['bond_rmsd', 'Bond rmsd (Å)', 4, -1, 'bond lengths against the restraints'],
  ['angle_rmsd', 'Angle rmsd (°)', 2, -1, 'bond angles against the restraints'], ['edge_bond_max_z', 'Edge bonds (worst z)', 1, -1, 'the worst bond across the zone\'s edge, in standard deviations: large = torn']];
const PHASE = {running: 'refining', pulling: 'pulling', settled: 'settled', rotamers: 'trying rotamers', failed: 'failed'};
// the filters: All, one per kind of problem (modelgeom.js PROBLEMS = the report's kinds, modelgeom.py PROBLEMS), New, Fixed
const FILTERS = () => [['all', 'All', 'every residue with a problem now (fixed ones under Fixed; the minor kinds - Ramachandran allowed, cis-Pro - under their own filters)'],
  ...((window.CelerisModelGeom || {}).PROBLEMS || []).map(([k, l, h]) => [k, l, h]), ['new', 'New', 'problems the edits made'], ['fixed', 'Fixed', 'problems the edits removed']];
const MINOR_OF = () => (window.CelerisModelGeom || {}).MINOR || new Set(['ramaa', 'cispro']);
const KIND_OF = k => (k === 'geometry' ? 'bond' : k);         // (an older list's kind)

function mount(c) {
  if (!document.getElementById('mz-style')) { const s = document.createElement('style'); s.id = 'mz-style'; s.textContent = STYLE; document.head.appendChild(s); }
  const {j, o, ov, host, pane, trace} = c;
  const resName = r => String(((trace.residues || {}).key || [])[r] ?? r).replace(/:/g, ' ');
  const bar = document.createElement('div');
  bar.className = 'mr-edbar'; bar.hidden = true; bar.setAttribute('aria-label', 'model editing');
  bar.innerHTML = `<label title="residues with an atom within this radius of the selection move">Radius <input type="number" id="mzd" min="0" max="20" step="0.5" value="5"> Å</label>
    <button type="button" class="go" id="mzrun" title="refine the zone within the radius around the chosen residue; it keeps running (Ctrl-drag an atom to pull it) until Accept or Reject. Keys: r the residue, t three in a row, h neighbours, R a 9 Å sphere">Refine</button>
    <button type="button" id="mztug" aria-pressed="false" title="Ctrl-drag (Cmd-drag) on an atom pulls it at any time; a plain drag turns the view. Tug mode (U): a plain drag that starts on an atom pulls it too (the cursor shows a hand there), anywhere else it still turns the view - for a touchpad or touch screen">Tug<kbd>U</kbd></button><span class="mz-or" title="hold Ctrl (Cmd) and drag an atom: a spring pulls it while the zone refines">or Ctrl-drag an atom</span>
    <label class="mz-wt" title="how strongly the map pulls against the geometry, as a multiple of the weight this job's refinement chose; higher: atoms go into the density even at the cost of geometry, lower: geometry first. It changes a running refinement at once. Double-click: back to 1×">Map weight <input type="range" id="mzw" min="-1" max="1" step="0.05" value="0" aria-label="map weight (log scale, 0.1× to 10×)"><span id="mzwv">1×</span></label>
    <span class="mz-live" id="mzlive" hidden><span class="mz-dot" id="mzdot"></span><span id="mzlivet"></span></span>
    <span class="sep"></span>
    <button type="button" id="mzacc" disabled title="keep it (Enter or A)">Accept<kbd>↵</kbd></button>
    <button type="button" id="mzrej" disabled title="back to before it (Esc)">Reject<kbd>Esc</kbd></button>
    <button type="button" id="mzstop" class="danger" hidden title="stop the running refinement and put the atoms back where they were before it (Esc)">Stop</button>
    <span class="sep"></span>
    <button type="button" id="mzundo" disabled title="undo the last accepted edit (Ctrl+Z)">Undo</button>
    <button type="button" id="mzredo" disabled title="redo (Ctrl+Y or Ctrl+Shift+Z)">Redo</button>
    <button type="button" id="mzimg" title="save the view as it is drawn (model, map, labels) as a PNG image (Shift+P)">Image<kbd>P</kbd></button>
    <button type="button" id="mzkeys" title="every mouse gesture and key of the editor (?)">Keys<kbd>?</kbd></button>
    <button type="button" id="mzsave" disabled title="a new Refine model job holding the edited model, with its report and the comparison with this one">Save…</button>
    <span class="msg" id="mzmsg">Choose a residue, then Refine</span>`;
  host.appendChild(bar);
  pane.classList.add('mz-pane');
  pane.innerHTML = `
    <div class="mr-card mz-stats" id="mzstats"><h4>Numbers <span class="muted" id="mzsth">the model and the zone, the change since the job's model</span></h4><div id="mzstt"><span class="muted" style="font-size:12px">measuring the model…</span></div></div>
    <div class="mr-card mz-probs"><h4>Problems <span class="muted" id="mzpc">checking the model…</span><span class="grow"></span>
        <button type="button" id="mzprev" title="the previous problem (p)">◀ p</button><button type="button" id="mznext" title="the next problem (n)">n ▶</button></h4>
      <div class="mr-filt" id="mzfilt"></div>
      <div class="mz-list" id="mzlist" role="list"><p class="muted" style="margin:8px 9px;font-size:12px">checking every residue (about a second)…</p></div></div>
    <div class="mr-card mz-tools"><h4>Tools <span class="muted" id="mztres">choose a residue</span> <span class="muted" id="mzdev"></span> <span class="muted" id="mzmap"></span></h4>
      <details class="mz-sec" data-sec="refine" open><summary>Refine in the map <span class="muted">the chosen part refined against the map and the restraints</span></summary>
      <div class="grid">
        <span>Refine</span><div><button type="button" data-key="r" title="the chosen residue alone, running until Accept (key r or x: the residue under the pointer)">Residue<kbd>r</kbd></button>
          <button type="button" data-key="t" title="three residues in a row: the chosen one and its two neighbours along the chain (key t)">3 in a row<kbd>t</kbd></button>
          <button type="button" data-key="h" title="the chosen residue and every residue with an atom within 2 Å of its centre (key h)">Neighbours<kbd>h</kbd></button>
          <button type="button" data-key="r" data-shift="1" title="every residue within a 9 Å sphere (4.5 Å radius) of the chosen one (key Shift+R)">Sphere<kbd>R</kbd></button>
          <button type="button" id="mzt-sph" title="the sphere of the bar's diameter around the chosen residue (or the range chosen in the strip), running until Accept">Zone</button>
          <button type="button" id="mzt-chain" title="every residue of the chosen residue's chain, running until Accept">Chain</button>
          <button type="button" id="mzt-all" title="every residue of the model, all chains, running until Accept (Stop throws it away)">All</button>
          <button type="button" id="mzt-reg" title="the zone's geometry only, no map (key Shift+B: a 9 Å sphere)">Regularize</button>
          <button type="button" id="mzt-ann" title="shake the zone (a short heated run on the same restraints and map, then cooled) and refine it; kept only when it ends lower than a plain refine: a proposal">Anneal</button></div>
      </div></details>
      <details class="mz-sec" data-sec="move" open><summary>Move into density <span class="muted">a part out of its density brought in as a body, or flexibly</span></summary>
      <div class="grid">
        <span>Rigid body</span><div><button type="button" id="mzt-rbz" title="the zone (sphere, or the range chosen in the strip) moved as one body into the map: rotation and shift; Refine afterwards mends its edges (key Shift+J)">Zone<kbd>J</kbd></button>
          <button type="button" id="mzt-rbc" title="the chosen residue's whole chain moved as one body into the map">Chain</button></div>
        <span>Flexible fit</span><div><button type="button" id="mzt-flx" title="a part several Å out of its density (a shifted helix, a loop, a domain out of place) pulled into the map: the range chosen in the strip (else the zone of the bar's radius) refined against the map blurred to 3×, 2×, 1.4× the resolution, then at the resolution, an elastic network and the helix / strand H-bonds keeping its shape (large zones are first moved as rigid bodies); it streams like Refine, pull atoms while it runs, Accept keeps it (key d)">Zone<kbd>d</kbd></button>
          <button type="button" id="mzt-flc" title="the chosen residue's whole chain fitted flexibly in the same way (Shift+D)">Chain<kbd>D</kbd></button></div>
        <span>Swing</span><div><span class="mz-swing"><button type="button" id="mzt-swg" title="a chain end out of its density (a terminal helix or strand on another hinge angle) turned as one body about the C-alpha of the residue joining it to the rest, over all orientations: the segment runs from the chosen residue to the nearer chain end (or is the range chosen in the strip, reaching an end); each placement scored by the map at its backbone, blurred, less clashes with the rest and with its NCS copies; the best distinct placements one after another (▶), each mended by a flexible fit of the segment and its hinge; Enter keeps it (key Shift+Z; again: the next candidate)">Chain end<kbd>Z</kbd></button><button type="button" id="mzt-swn" aria-label="next swing candidate" title="the next placement of the same swing (the open one is rejected first)">▶</button><span class="rotn" id="mzswn"></span></span>
          <label class="mz-swh" title="hinge search: anchors this many residues further in are tried too (the segment longer by as many), all ranked together">hinge <select id="mzt-swh" aria-label="hinge search"><option value="0">off</option><option value="1">+1</option><option value="2">+2</option><option value="3">+3</option></select></label></div>
      </div></details>
      <details class="mz-sec" data-sec="fixes" open><summary>Residue fixes <span class="muted">one residue: rotamers, conformers, peptide and backbone</span></summary>
      <div class="grid">
        <span>Side chain</span><div><button type="button" id="mzt-fit" title="the library rotamer that fits the map best, then refined with the residue alone (key j)">Auto-fit<kbd>j</kbd></button>
          <span style="display:inline-flex;align-items:center;gap:4px;white-space:nowrap"><button type="button" id="mzt-rp" aria-label="previous rotamer" title="the previous rotamer of the list (key ,)">◀<kbd>,</kbd></button><span class="rotn" id="mzrotn">rotamers</span><button type="button" id="mzt-rn" aria-label="next rotamer" title="the next rotamer, best first (key . or Shift+Q)">▶<kbd>.</kbd></button></span>
          <button type="button" data-key="k" title="a residue missing side-chain atoms completed from the library and fitted (key k)">Fill<kbd>k</kbd></button>
          <button type="button" id="mzt-alts" title="split the chosen residue's side chain into two conformers: A (the one edited, occupancy 0.5) and a copy B (0.5) kept beside it, drawn in violet and written with the model; Swap makes B the edited one">Split A/B</button>
          <button type="button" id="mzt-altw" title="swap the conformer edited with the one kept aside (A and B): the tools then move the other one">Swap</button>
          <button type="button" id="mzt-altm" title="back to one conformer: the edited one kept with the residue's whole occupancy, the other dropped (needed before renaming, renumbering or rebuilding the residue)">Merge</button><span class="rotn" id="mzaltn"></span></div>
        <span>Backbone</span><div><button type="button" id="mzt-flip" title="turn the peptide plane after the chosen residue by 180° (its C=O and the next N-H), then refine the four residues around it (key q)">Pepflip<kbd>q</kbd></button>
          <button type="button" id="mzt-rub" title="turn the residue's C-alpha, side chain and both peptides about the line through its neighbours' C-alphas (±30°), best angle and rotamer in the map, then refine">Backrub</button>
          <span style="display:inline-flex;align-items:center;gap:4px;white-space:nowrap"><button type="button" id="mzt-reb" title="rebuild the backbone of the chosen residue ± 2 (or the strip's range, 2 - 8 residues) with the residues before and after it held: Ramachandran samples closed onto them, scored in the map, side chains auto-fitted, then refined (key Shift+Y; again: the next candidate)">Rebuild<kbd>Y</kbd></button><button type="button" id="mzt-rbn" aria-label="next rebuilt candidate" title="the next candidate of the same rebuild (the open one is rejected first)">▶</button><span class="rotn" id="mzrbn"></span></span></div>
      </div></details>
      <details class="mz-sec" data-sec="hand" open><summary>By hand <span class="muted">torsions and moves without refinement</span></summary>
      <div class="grid">
        <span>By hand</span><div><button type="button" id="mzt-tor" title="the chosen residue's torsions as sliders - chi 1-4 of an amino acid, every rotatable bond of a ligand or other residue (the smaller side turns): drag one to turn it; a proposal, no refinement (key Shift+E)">Torsions<kbd>E</kbd></button>
          <button type="button" id="mzt-mov" aria-pressed="false" title="move mode: a drag that starts on an atom moves the zone (the range chosen in the strip, else the sphere of the bar's diameter around that atom's residue) as one body - plain drag shifts it, Shift-drag turns it about its centre; a proposal, no refinement: Enter keeps it, Refine then mends its edges (key Shift+U)">Move<kbd>U</kbd></button></div>
        <div id="mzhand" class="mz-hand" hidden></div>
      </div></details>
      </div>
    <div class="mr-card mz-tools mz-build"><h4>Build <span class="muted">atoms added, removed or renamed</span></h4>
      <details class="mz-sec" data-sec="residues" open><summary>Residues <span class="muted">change, add or remove residues</span></summary>
      <div class="grid">
        <span>Mutate</span><div class="nw"><select id="mzb-to" aria-label="the new residue type" title="the new residue type: its side chain from the library's geometry, the rotamer that fits the map best, then refined">${[['A', 'ALA'], ['C', 'CYS'], ['D', 'ASP'], ['E', 'GLU'], ['F', 'PHE'], ['G', 'GLY'], ['H', 'HIS'], ['I', 'ILE'], ['K', 'LYS'], ['L', 'LEU'], ['M', 'MET'], ['N', 'ASN'], ['P', 'PRO'], ['Q', 'GLN'], ['R', 'ARG'], ['S', 'SER'], ['T', 'THR'], ['V', 'VAL'], ['W', 'TRP'], ['Y', 'TYR']].map(([l, x]) => `<option value="${x}">${l} · ${x}</option>`).join('')}</select>
          <button type="button" id="mzb-mut" title="the chosen residue becomes this type, then refines until Accept (key m)">Mutate<kbd>m</kbd></button></div>
        <span>Modify</span><div class="nw"><input type="text" id="mzb-ccd" placeholder="SEP / CRO" style="width:6em" aria-label="residue code" title="any polymer-linking residue by its PDB Chemical Component Dictionary code (or a .cif file): a modified amino acid (SEP, MLY, TYI) for the chosen residue, or a chromophore that replaces several (CRO for GFP's three) for the chosen range">
          <button type="button" id="mzb-repl" title="the chosen residue (or the chosen range) replaced by that residue: lined up on the backbone's ends, fitted to the map with its links to the neighbours held, then refined until Accept">Replace</button></div>
        <span>Chain end</span><div><button type="button" id="mzb-add" title="a residue after the chosen C-terminal residue (or before an N-terminal one): its psi / phi / psi searched in the map with the Ramachandran prior, then refined (key y). Its type is the sequence's next one (the Sequence box, else the sample's) when the chain matches it in one register at that end, with its side chain from the best rotamer; otherwise an alanine, the status line says why">Add residue<kbd>y</kbd></button>
          <button type="button" id="mzb-cis" title="the peptide after the chosen residue turned cis ↔ trans, then refined">Cis ↔ trans</button></div>
        <span>Delete</span><div><button type="button" id="mzb-delr" title="the chosen residue (or water, ion, sugar) removed (Delete or Ctrl+D)">Residue<kbd>Del</kbd></button>
          <button type="button" id="mzb-delg" title="the chosen range removed: the residues from the chosen one to a Shift-clicked one (strip, sequence or view), or Exemplar's selection - one edit, Ctrl+Z takes it back; no bond is made across the gap (Shift+Delete)">Range<kbd>⇧Del</kbd></button>
          <button type="button" id="mzb-delc" title="the chosen residue's whole chain removed, with its waters, ions and ligands - one edit, Ctrl+Z takes it back (Ctrl+Delete)">Chain<kbd>^Del</kbd></button>
          <button type="button" id="mzb-dels" title="the side chain beyond CB removed (the residue keeps its name; key Shift+K)">Side chain<kbd>K</kbd></button></div>
        <span>Side chains</span><div><button type="button" id="mzb-scz" title="every truncated residue (cut at CB or CA) in the zone of the bar's diameter around the chosen residue: its side chain built from the library, the best rotamer in the map, refined, and kept only where the density supports it (side-chain Q-score against the expected, density along the side chain against the backbone and the noise; tested in the job's map). One edit">Build in zone</button>
          <button type="button" id="mzb-sca" title="the same for every truncated residue of the model (minutes on a large model)">Build in model</button></div>
        <span>Disulfide</span><div><select id="mzb-ssp" aria-label="the partner cysteine" title="cysteines whose Cβ is within 7 Å of the chosen one, nearest first: SG-SG now, whether both χ1 can close a disulfide (CA and CB held), the map at the SG atoms that close it (rmsd); choose a cysteine to fill it"><option value="">choose a cysteine</option></select>
          <button type="button" id="mzb-ssf" title="the chosen cysteine and the partner in the list bonded (SG-SG 2.05 Å, Cβ-SG-SG 103.5°, χ3 ±90°): the SG atoms put where both χ1 close it, then the two and their neighbours refined until Accept; Undo takes the bond back with the refinement (Shift+S)">Form<kbd>S</kbd></button>
          <button type="button" id="mzb-ssb" title="the chosen cysteine's disulfide taken out of the model, then the two refined until Accept (Shift+X)">Break<kbd>X</kbd></button></div>
        <div class="mz-glyc" id="mzssl" aria-live="polite"></div>
      </div></details>
      <details class="mz-sec" data-sec="chains" open><summary>Chains and numbering <span class="muted">chain IDs, residue numbers, occupancy and B</span></summary>
      <div class="grid">
        <span>Labels</span><div class="nw"><input id="mzl-ch" type="text" maxlength="4" size="3" placeholder="ID" aria-label="new chain ID" title="a chain ID (1 - 4 letters or digits)"><button type="button" id="mzl-chb" title="the chosen range (or Exemplar's selection; else the chosen residue's whole chain, with its waters and ligands) moved to this chain ID - refused when a residue number would be used twice; one edit">Chain ID</button>
          <input id="mzl-num" type="number" step="1" placeholder="±1" aria-label="numbers" title="Shift: added to every residue number; Start at: the first residue's new number (the others keep their spacing); insertion codes are kept"><button type="button" id="mzl-off" title="the residue numbers of the range (else the chain) shifted by this">Shift numbers</button><button type="button" id="mzl-start" title="the range (else the chain) numbered from this">Start at</button></div>
        <span>Occupancy · B</span><div class="nw"><input id="mzl-occ" type="number" min="0" max="1" step="0.05" placeholder="occ" aria-label="occupancy" title="occupancy 0 - 1 (empty: unchanged)"><input id="mzl-b" type="number" min="0" max="999" step="1" placeholder="B" aria-label="B-factor" title="B-factor in Å² (empty: unchanged)"><button type="button" id="mzl-ob" title="every atom of the range (else the chosen residue) gets this occupancy and / or B; one edit">Set</button></div>
      </div></details>
      <details class="mz-sec" data-sec="density" open><summary>Build into density <span class="muted">find unmodelled density, place and thread new chain</span></summary>
      <div class="grid">
        <span>Blobs</span><div class="nw"><button type="button" id="mzbl-find" title="density the present model does not explain: the map minus the model's map scaled per resolution band, in the half maps' noise, each blob tested on both half maps (as the Unexplained density job) - listed largest first; g goes to the next">Find<kbd>g</kbd></button>
          <button type="button" id="mzbl-prev" aria-label="previous blob" title="the previous blob">◀</button><button type="button" id="mzbl-next" aria-label="next blob" title="the next blob (g)">▶</button></div>
        <div class="mz-glyc" id="mzblob" aria-live="polite"></div>
        <span>Fragment</span><div class="nw"><select id="mzst-kind" aria-label="what to place"><option value="helix">helix</option><option value="strand">strand</option></select>
          <input type="number" id="mzst-n" min="5" max="40" step="1" placeholder="auto" style="width:4.2em" aria-label="residues (empty: from the density's length)" title="residues (empty: from the density's length)">
          <button type="button" id="mzst-place" title="an ideal poly-Ala helix / strand placed into the density at the view's centre that the model does not hold (go there with Blobs): the density's axis, both directions, the spin and shifts along it scored by the map at N, CA, C, O, CB and clashes; a new chain, then refined until Accept">At centre</button></div>
        <span>Sequence</span><div class="nw"><input type="text" id="mzst-seq" placeholder="the chain's sequence (one-letter or FASTA)" style="width:13em" aria-label="sequence" title="the sequence a fragment is threaded on (one-letter, or FASTA: header lines are left out); kept per job in this browser">
          <button type="button" id="mzst-thread" title="where the range (else the chosen residue's chain) sits in the sequence: at every residue each amino-acid type built in its library rotamers and scored in the map, the sums along every offset compared; z against shuffled sequences">Thread</button>
          <button type="button" id="mzst-apply" disabled title="the fragment given the sequence's types from the best offset and numbered as the sequence (side chains from the library on the kept backbone) - one edit; refine it with rotamers after">Apply</button></div>
        <span>Extend</span><div class="nw"><input type="number" id="mzst-k" min="1" max="60" step="1" value="10" style="width:3.6em" aria-label="residues to add" title="at most this many residues"> residues
          <button type="button" id="mzst-ext" title="the chain grown from the chosen chain end by the next residues of the sequence box (the chain aligned to it finds the end's place): one residue at a time - added (only near helical torsions when the end is a helix), given its type, refined and accepted - until the map at the new backbone falls under the end's own level (that residue taken back) or the count is reached; each residue is its own edits (Ctrl+Z steps back)">From the end</button>
          <button type="button" id="mzst-stop" hidden title="stop after the residue being built">Stop</button>
          <button type="button" id="mzst-gap" title="the chain break next to the chosen residue filled: the missing residues (by the numbering; their types from the sequence box) grown from both ends towards each other, each end stopping where the map at its new backbone fails; when they meet the junction is rebuilt (its ends held) and closed - a gap the ends do not close is reported, never forced. Long gaps take a minute or more">Fill gap</button></div>
        <div class="mz-glyc" id="mzstl" aria-live="polite"></div>
        <span>Build here</span><div class="nw"><input type="number" id="mzgr-r" min="8" max="40" step="1" value="18" style="width:3.4em" aria-label="sphere radius (Å)" title="the radius of the sphere scanned (Å): Structor's detector and builder run there, on density the model does not hold"> Å
          <input type="number" id="mzgr-k" min="1" max="12" step="1" value="5" style="width:3em" aria-label="residues per step" title="residues added per step (each step one edit: refined with rotamers, accepted - Ctrl+Z takes one step back)"> per step
          <select id="mzgr-t" aria-label="the new residues' types" title="the new residues' types: the Sequence box's (the chain end's place in it gives them), the network's guesses (marked as guesses), or poly-Ala"><option value="sequence">sequence</option><option value="predicted">network guess</option><option value="ala">poly-Ala</option></select>
          <button type="button" id="mzgr-here" title="Structor scans the sphere at the view's centre: the nearest free chain end there is continued, else the best unbuilt fragment becomes a new chain; then the chain goes on step by step while you watch, until the map under the end's level, a clash, another chain end, nothing unbuilt, or Stop. Density within 2.75 Å of the model's atoms is never built again">At centre</button>
          <button type="button" id="mzgr-go" title="the chosen chain end continued by Structor's scan of the unbuilt density ahead of it, step by step (the same stops); at an end facing a gap of its chain longer than 4 residues (a sequence given) Structor first runs on the gap's density corridor between the two ends and is kept when it closes the gap in its length; a step that stops at a gap continues there with the corridor's runs that fit the sequence, and 4 residues or fewer left are closed by Fill gap, in the same edit">Continue chain</button>
          <button type="button" id="mzgr-miss" title="the Sequence box's residues the chains lack: gaps between pieces of a chain and missing ends; each previewed, then built - gaps by Structor's path of the gap's length (else Structor on the gap's density corridor, the rest by Fill gap) and by Fill gap's growth, the better kept (a gap is one edit, an end one edit per step: Ctrl+Z steps back)">Missing parts</button>
          <button type="button" id="mzgr-stop" hidden title="stop after the step being built">Stop</button></div>
        <div class="mz-glyc" id="mzgrl" aria-live="polite"></div>
        <span>Register</span><div class="nw"><button type="button" id="mzrg-scan" title="is the sequence threaded where the map says? The range (else the chosen residue's chain) keeps its backbone; the chain's own sequence is slid along it by -4 .. +4 and each threading scored by the map at each residue's best library rotamer of the type it puts there (about a second per 16 residues); z against shuffled sequences">Scan</button>
          <button type="button" id="mzrg-apply" disabled title="the stretch retyped by the best shift: each residue takes the type the shift puts on it, side chains from the library on the kept backbone - one edit; refine the range after">Apply shift</button></div>
        <div class="mz-glyc" id="mzreg" aria-live="polite"></div>
      </div></details>
      <details class="mz-sec" data-sec="copies" open><summary>Copies and symmetry <span class="muted">from another chain, model or the map's symmetry</span></summary>
      <div class="grid">
        <span>Copy</span><div class="nw"><input type="text" id="mzcp-to" placeholder="B 120-140" style="width:6.5em" aria-label="chain and residue range to fill" title="the chain and the range of its numbering to fill (empty: the chosen range)">
          from <input type="text" id="mzcp-from" placeholder="A" style="width:2.6em" aria-label="reference chain" title="the reference's chain">
          <input type="text" id="mzcp-file" placeholder="this model" style="width:7.5em" aria-label="reference model file" title="a model file of the project (its path in the project, or absolute); empty: this model - a copy of another chain (NCS)">
          <select id="mzcp-mode" aria-label="which residues" title="missing: only the residues the chain lacks; replace: every residue of the range"><option value="missing">missing</option><option value="replace">replace</option></select>
          <button type="button" id="mzcp-go" title="the reference chain superposed on the chain's residues around the range by their sequences (iterative least squares on the paired C-alpha atoms, from pdb_align), its numbering put on the chain's, the residues copied in and refined until Accept">Copy</button></div>
        <span>Symmetry</span><div class="nw"><input type="text" id="mzsy-sym" placeholder="C3" style="width:3.5em" aria-label="symmetry" title="the map's point group, as you state it (never detected): Cn about z, Dn (2-fold about x), T, O, I (RELION's frames), about the map box's centre; C1 with rise / twist / copies for helical copies">
          <input type="number" id="mzsy-rise" placeholder="rise Å" step="0.01" style="width:5em" aria-label="helical rise" title="helical rise (Å per subunit along z); empty: no helical copies">
          <input type="number" id="mzsy-twist" placeholder="twist °" step="0.01" style="width:5em" aria-label="helical twist" title="helical twist (degrees per subunit)">
          <input type="number" id="mzsy-n" placeholder="± n" min="0" max="50" style="width:3.8em" aria-label="helical copies each way" title="helical copies on each side of the chain">
          <button type="button" id="mzsy-go" title="the chosen residue's chain (or the chains typed as A,B) copied by this symmetry as new chains - each operator's copy, left out where a copy is already there - in one edit; Apply to NCS copies then keeps them alike">Copy chain</button></div>
      </div></details>
      <details class="mz-sec" data-sec="glycans" open><summary>Glycans <span class="muted">sugars on Asn, Ser, Thr and on each other</span></summary>
      <div class="grid">
        <span>Sugar</span><div><select id="mzb-sug" aria-label="the sugar" title="auto: what the glycan trees expect on the chosen residue (else the standard linkages), the best fit in the map; or this sugar"><option value="">auto</option><option value="NAG">NAG β-GlcNAc</option><option value="NDG">NDG α-GlcNAc</option><option value="BMA">BMA β-Man</option><option value="MAN">MAN α-Man</option><option value="GAL">GAL β-Gal</option><option value="GLA">GLA α-Gal</option><option value="FUC">FUC α-L-Fuc</option><option value="FUL">FUL β-L-Fuc</option><option value="SIA">SIA α-Neu5Ac</option><option value="SLB">SLB β-Neu5Ac</option><option value="XYP">XYP β-Xyl</option><option value="XYS">XYS α-Xyl</option><option value="NGA">NGA β-GalNAc</option><option value="A2G">A2G α-GalNAc</option><option value="BGC">BGC β-Glc</option><option value="GLC">GLC α-Glc</option></select>
          <select id="mzb-sat" aria-label="the atom it links to" title="the chosen residue's atom the sugar links to (auto: every free one the sugar's standard linkages use)"><option value="">on auto</option><option>O2</option><option>O3</option><option>O4</option><option>O6</option><option>O8</option><option>O9</option></select>
          <button type="button" id="mzb-sugar" title="a sugar on the chosen Asn (ND2), Ser (OG), Thr (OG1) or sugar O: its anomeric carbon at the link bond and angle, the two link torsions (and the parent O6 / OG turn) searched in the map with the exo-anomeric prior, then refined">Add sugar</button></div>
        <span>Glycan tree</span><div><select id="mzb-tree" aria-label="the glycan tree" title="the tree Next sugar follows (auto: every tree the built glycan lies on: N-linked complex, high-mannose, hybrid, plant, paucimannose; O-linked mucin type on Ser / Thr)"><option value="auto">auto</option><option value="complex">complex</option><option value="high_mannose">high-mannose</option><option value="hybrid">hybrid</option><option value="plant">plant</option><option value="paucimannose">paucimannose</option><option value="mucin">O-linked mucin</option></select>
          <button type="button" id="mzb-next" title="the next sugar of the tree on the chosen Asn / sugar: each sugar the tree expects there fitted in the map, the first in the tree's order (core first) that the map supports built and refined; refused with the best reading when none is (the glycan building of Emsley &amp; Crispin 2018; key l)">Next sugar<kbd>l</kbd></button>
          <button type="button" id="mzb-gly" title="Next sugar again and again on the whole glycan until the map supports no expected sugar: one edit, refined together (Shift+L)">Build tree<kbd>L</kbd></button></div>
        <span>Walk tree</span><div><button type="button" id="mzb-gp" title="the sugar (or Asn) this sugar hangs on (key i)">Parent<kbd>i</kbd></button>
          <button type="button" id="mzb-gc" title="the first sugar on this one (Shift+I)">Child<kbd>I</kbd></button>
          <button type="button" id="mzb-gb" title="the next branch: the next sugar on the same parent, else on the parent's parent (key b)">Branch<kbd>b</kbd></button></div>
        <div class="mz-glyc" id="mzglyc" aria-live="polite"></div>
      </div></details>
      <details class="mz-sec" data-sec="nucleic" open><summary>Nucleic acids <span class="muted">nucleotides and RNA / DNA helices</span></summary>
      <div class="grid">
        <span>Nucleotide</span><div class="nw"><select id="mzna-to" aria-label="nucleotide"><option>A</option><option>C</option><option>G</option><option>U</option><option>DA</option><option>DC</option><option>DG</option><option>DT</option></select>
          <button type="button" id="mzna-3" title="this nucleotide added after the chosen nucleotide's 3' end: the A-RNA / B-DNA step on its sugar (the chain's kind), fitted with its O3' - P link held, refined until Accept (a letter is read for the chain's kind)">3' end</button><button type="button" id="mzna-5" title="this nucleotide added before the chosen nucleotide's 5' end">5' end</button></div>
        <span>Nucleic acid</span><div class="nw"><input type="text" id="mzna-seq" placeholder="GGAUCC" style="width:7em" aria-label="nucleotide sequence" title="the strand's sequence 5' to 3'">
          <select id="mzna-kind" aria-label="RNA or DNA"><option value="rna">RNA</option><option value="dna">DNA</option></select>
          <label title="with its complementary strand as a second chain"><input type="checkbox" id="mzna-dup"> duplex</label>
          <button type="button" id="mzna-place" title="an ideal A-RNA / B-DNA helix of the sequence (and its complement) placed into the density at the view's centre that the model does not hold: its axis on the density's, both directions, spin and shifts scored by the map, the best polished; new chain(s), refined until Accept">At centre</button></div>
      </div></details>
      <details class="mz-sec" data-sec="ligands" open><summary>Ligands, waters and ions <span class="muted">small molecules and solvent</span></summary>
      <div class="grid">
        <span>Ligand</span><div class="nw"><input type="text" id="mzlg-code" placeholder="ATP / HEM / file.sdf" style="width:9em" aria-label="chemical component code or file" title="any chemical: its PDB Chemical Component Dictionary code (fetched from RCSB once and kept in the project's models/ccd), a file of the project (.cif chem_comp, .sdf / .mol, .pdb of one residue; its path in the project or absolute), or smiles: then a SMILES string (3D coordinates by RDKit when it is installed)">
          <button type="button" id="mzlg-place" title="the molecule placed into the density at the view's centre that the model does not hold (go there with Blobs): conformers (torsions of its rotatable bonds) x rotations (random and along the density's axes) x shifts scored by the map at its atoms and clashes, the best polished; then refined until Accept, restrained to its own geometry when the restraint library does not have it">At centre</button>
          <input type="text" id="mzlg-bond" placeholder="bond: OG-S" style="width:6.5em" aria-label="covalent bond" title="optional: a covalent bond from the chosen residue's atom to the molecule's atom (residue atom - molecule atom, e.g. OG-S for a sulfonyl on a serine, SG-C21 on a cysteine): the molecule's leaving atoms there are dropped and the bond held while it is placed, then restrained">
          <button type="button" id="mzlg-prev" disabled aria-label="previous pose" title="the previous distinct pose of the same search">◀</button><button type="button" id="mzlg-next" disabled aria-label="next pose" title="the next distinct pose (this one taken back)">▶</button></div>
        <div class="mz-glyc" id="mzlgl" aria-live="polite"></div>
        <span>Restraints</span><div class="nw"><input type="text" id="mzlr-code" placeholder="LIG" style="width:3.6em" aria-label="the new ligand's code" title="the ligand's code (1-5 letters / digits): its residue name in the model; a dictionary file's own code when empty">
          <input type="file" id="mzlr-file" accept=".cif,.sdf,.mol,.mol2" hidden aria-label="restraint dictionary or molecule file">
          <button type="button" id="mzlr-load" title="a restraint dictionary (.cif from AceDRG, eLBOW / Phenix or Grade: _chem_comp_atom, _bond, _angle, _tor, _plane_atom, _chir) read, checked - every atom its terms name defined, lengths in Å, angles in degrees, the model's residue of that code covered - and kept with the session and every job saved from it (refinement restrains the ligand with it); or an .sdf / .mol / .mol2 (drawn or 3D): restraints made by RDKit">File…</button>
          <input type="text" id="mzlr-smiles" placeholder="SMILES" style="width:8em" aria-label="SMILES" title="a SMILES string: restraints made by RDKit (installed with Celeris)">
          <button type="button" id="mzlr-rdkit" title="restraints from the SMILES by RDKit: an ETKDG conformer optimised by MMFF94; bond lengths and angles from it, a torsion per rotatable bond, planes of aromatic rings and conjugated groups, chiral centres; written as a restraint dictionary (models/restraints/CODE.cif)">RDKit</button>
          <button type="button" id="mzlr-place" title="the ligand of this code placed into the density at the view's centre (as At centre), restrained by its dictionary">Place</button></div>
        <div class="mz-glyc" id="mzlrl" aria-live="polite"></div>
        <span>Waters</span><div class="nw"><label title="map peaks above this many rmsd of the map around the model (beta-gal at 1.9 Å: 1.0 found 57 % of the deposited waters next to protein N / O, 98 % of what it found deposited)">≥ <input type="number" id="mzb-lv" min="0.3" max="10" step="0.1" value="1"> σ</label>
          <button type="button" id="mzb-find" title="map peaks 2.4-3.4 Å from an N or O, no atom closer than 2.4 Å (no carbon 3 Å), 2.5 Å apart: shown as marks to add">Find</button>
          <button type="button" id="mzb-addw" disabled title="the waters found added (one edit; Undo takes them back)">Add</button>
          <button type="button" id="mzb-chkw" title="the model's waters tested by the Find waters sliders' rules (density, nearest N / O, H-bond partners, carbon, spacing): those that break any are listed with the rule and its numbers, following the sliders; each to go to or delete, or all removed in one edit">Check placed</button></div>
        <div class="mz-glyc mz-wsites" id="mzwsite" aria-live="polite"></div>
        <span>Place</span><div class="nw"><select id="mzb-ion" aria-label="what to place" title="a water or an ion (the PDB's code: FE Fe³⁺, FE2 Fe²⁺, CU1 Cu⁺, IOD iodide)"><option value="HOH">water</option>${['MG', 'NA', 'CA', 'ZN', 'CL', 'K', 'MN', 'FE', 'FE2', 'CU', 'CU1', 'NI', 'CO', 'CD', 'HG', 'BR', 'IOD'].map(x => `<option>${x}</option>`).join('')}</select>
          <button type="button" id="mzb-place" title="placed at the view's centre (the nearest map peak within 1.5 Å); waters and ions are tethered where they are put (no metal-ligand distances in the restraint library)">At centre</button>
          <button type="button" data-key="w" title="a water at the view's centre (key w; Shift+W: then refined)">Water<kbd>w</kbd></button></div>
      </div></details>
      </div>
    <div class="mr-card mz-tools" id="mzenvc"><h4>Around the centre <span class="muted" id="mzenvh"></span></h4>
      <div class="mvp-tog"><label title="a cross at the rotation centre and, top left, the atom nearest it: chain, residue, atom, B, occupancy, position (C)"><input type="checkbox" id="mzx" checked> Crosshair <kbd>c</kbd></label>
        <label title="hydrogen bonds (N / O 2.5-3.5 Å, donor and acceptor, angles over 90°) and clashes (the Clashes count's rule) of the residue at the centre, dashed with their lengths; they follow a running refinement (E)"><input type="checkbox" id="mzenv"> Environment <kbd>e</kbd></label>
        <label title="your distance restraints and the helix / strand H-bonds near the centre, coloured by how far each is from its target (green within 1 σ, yellow 2, red 3); reference restraints only where 2 σ or more off"><input type="checkbox" id="mzrs" checked> Restraints</label>
        <label title="the other NCS copies of the chain at the centre drawn thin over it (per copy: the ticks under NCS below); off hides them all, Apply to NCS copies still works (V)"><input type="checkbox" id="mzng" checked> NCS copies <kbd>v</kbd></label>
        <label title="the job's model as the edits started from, drawn thin in orange near the centre; the residues that moved more than 1 Å since are listed below (Shift+G)"><input type="checkbox" id="mzgh"> Starting model <kbd>G</kbd></label></div>
      <div class="mz-glyc" id="mzghl" aria-live="polite"></div>
      <div class="mvp-tog"><label title="a reference model (a file of the project: an earlier model, a predicted structure, a homologue) superposed on this one by sequence - each of its chains on the model chain it matches best, all pairs in one least-squares fit with outliers dropped (pdb_align's method) - drawn thin in blue near the centre"><input type="checkbox" id="mzrf"> Reference</label>
        <input type="text" id="mzrf-file" placeholder="models/ref.cif" style="width:9em" aria-label="reference model file">
        <button type="button" id="mzrf-go" title="read and superpose the reference model">Overlay</button></div>
      <div class="mz-glyc" id="mzrfl" aria-live="polite"></div>
      <div class="mvp-tog mz-envo" id="mzenvo"><span class="muted">Environment of</span>
        <select id="mzes" aria-label="environment of" title="the distances around the residue at the centre (H-bonds, too close, contacts), or every residue with an atom within the radius of the centre - the pairs among them too"><option value="res">the residue</option><option value="6">6 Å around</option><option value="10">10 Å around</option><option value="15">15 Å around</option></select>
        <label title="donor - acceptor N / O pairs 2.5-3.5 Å apart, angles over 90° (no hydrogens in the model: from the heavy atoms)"><input type="checkbox" id="mzeh" checked> H-bonds</label>
        <label title="atoms too close: van der Waals radii overlapping by 0.4 Å or more (N / O pairs below 2.2 Å), not within three bonds - the Clashes count's rule"><input type="checkbox" id="mzec" checked> too close</label>
        <label title="every other pair of heavy atoms closer than this, not within three bonds: salt bridges, hydrophobic contacts"><input type="checkbox" id="mzet"> contacts ≤ <input type="number" id="mzed" min="2.5" max="6" step="0.1" value="3.6"> Å</label>
        <label title="hydrogens placed as MolProbity's Reduce places them and drawn; the H-bonds and too-close pairs by Probe's all-atom rules (MolProbity's clashscore: pairs overlapping 0.4 Å or more, hydrogen bonds excepted) instead of the heavy-atom ones (H)"><input type="checkbox" id="mzea"> all atoms (H) <kbd>H</kbd></label>
        <button type="button" id="mzea-cs" title="the whole model's all-atom clashscore (MolProbity's definition) and its worst clashes: click one to go there">Clashscore</button>
        <button type="button" id="mzea-w" title="write the edited model with its hydrogens (mmCIF; MolProbity's placement, ligands from their CCD entries) for a program that wants them">Write with H</button></div>
      <div class="mz-glyc" id="mzeal" aria-live="polite"></div>
      <div class="mvp-tog mz-meas"><input type="checkbox" id="mzmon" checked hidden aria-hidden="true"><span class="muted">Measure</span><span class="seg" id="mzmk" role="radiogroup" aria-label="what to measure">${[[2, 'Distance'], [3, 'Angle'], [4, 'Torsion']].map(([k, l]) => `<button type="button" role="radio" data-mk="${k}" aria-checked="${k === 2}" class="${k === 2 ? 'on' : ''}" title="${l.toLowerCase()}: click ${k} atoms">${l}</button>`).join('')}</span>
        <button type="button" id="mzm-go" aria-pressed="false" title="click atoms on the view: each ${'2, 3 or 4'} make a measurement, kept until Clear (Shift+M; Esc stops)">Pick atoms<kbd>M</kbd></button><button type="button" class="quiet" id="mzm-clr" title="remove every measurement">Clear</button></div>
      <div class="mz-meas-list" id="mzml"></div>
      <p class="mz-env-key"><i style="color:#7fdcff"></i>H-bond <i style="color:#ff5f9e"></i>too close <i style="color:#c9b27a"></i>contact <i style="color:#50dc78"></i>restraint</p>
      <div id="mzncs"><p class="mz-help">NCS: looking for copies of each chain…</p></div></div>
    <div class="mr-card mz-tools" id="mzresc"><h4>Restraints <span class="muted" id="mzresh">used by every refinement here</span></h4>
      <div class="grid">
        <span>Distance</span><div class="nw"><button type="button" id="mzr-add" aria-pressed="false" title="click two atoms: a restraint holding them at their distance now (change the target and σ in the list)">Pick two atoms</button>
          <label title="σ of a new distance restraint (Å)">σ <input type="number" id="mzr-sig" min="0.01" max="5" step="0.01" value="0.1"></label></div>
        <span>Bond</span><div class="nw"><button type="button" id="mzr-bond" aria-pressed="false" title="click two atoms within 4 Å: a bond between them (an isopeptide, a group on a side chain; with an ion: a metal site held at the distance now) - part of the model's topology and written as a link record; Refine then pulls them to it">Pick two atoms</button>
          <span class="rotn" id="mzr-bonds"></span></div>
        <div class="mz-glyc" id="mzr-bondl"></div>
        <span>Reference</span><div class="nw"><label title="local reference restraints: every pair of atoms of one chain 2.7-5 Å apart in the job's model held at that distance (σ 0.2 Å, robust: a pair far off stops pulling), so a region keeps its local shape while it moves"><input type="checkbox" id="mzr-ref"> to the job's model</label>
          <input type="range" id="mzr-refw" min="0" max="5" step="0.25" value="1" aria-label="reference restraint weight" title="their weight"><span id="mzr-refv">1×</span></div>
        <span>Helix / strand</span><div class="nw"><label title="the backbone H-bonds of the helices and strands as they are now (O(i)-N(i+4), strand pairs) held at 2.9 Å (σ 0.1, robust)"><input type="checkbox" id="mzr-ss"> H-bonds</label>
          <input type="range" id="mzr-ssw" min="0" max="5" step="0.25" value="1" aria-label="secondary-structure restraint weight" title="their weight"><span id="mzr-ssv">1×</span></div>
      </div>
      <div class="mz-rlist" id="mzrlist" hidden></div></div>
    <div class="mr-card" id="mzrun-card" hidden><div id="mzout"></div></div>
    <details class="mr-fs"><summary>Settings</summary><div>
      <div class="mvp-r"><label for="mzk" title="how hard the spring pulls a grabbed atom (1: it follows a 3 Å pull about half way while the zone resists)">Pull strength</label><input type="range" id="mzk" min="0.2" max="4" step="0.2" value="1"><span id="mzkv">1×</span></div>
      <div class="mvp-tog"><label title="when the refinement first settles, each side chain of the zone is tried at its library rotamers in the map (the better kept)"><input type="checkbox" id="mzrot" checked> Rotamers</label>
        <label title="starting another tool keeps the open refinement or proposal as an edit (Ctrl+Z takes it back) and goes on; rotamers, flips and backrubs inside a running refinement change it instead. Off: Accept or Reject first"><input type="checkbox" id="mzcontinue" checked> Keep and go on</label>
        <label title="one B-factor per moving residue refined against the map when you accept (off: B-factors unchanged)"><input type="checkbox" id="mzb"> B-factors</label></div>
      <p class="mz-help">Anneal: a short Langevin run of the zone on the same restraints and map (no force field, no solvent), heated, held, cooled, then refined.</p>
      <div class="mvp-r"><label for="mzst" title="number of dynamics steps (about 3 ms each on the CPU for a 10 Å zone)">Anneal steps</label><input type="range" id="mzst" min="100" max="1000" step="50" value="300"><span id="mzstv">300</span></div>
      <div class="mvp-r"><label for="mzt" title="how hard the atoms are shaken, in the restraints' units: 1 lets each restraint wander by about its standard deviation">Anneal heat</label><input type="range" id="mzt" min="1" max="30" step="1" value="10"><span id="mztv">10</span></div>
      <div class="mr-files"><button type="button" id="mzunpin" disabled title="every pinned atom free again">Unpin all</button><span class="muted" id="mzpins"></span></div>
    </div></details>
    <details class="mr-fs" id="mzhd"><summary>Accepted edits <span class="muted" id="mzn"></span></summary><div><div class="mz-hist" id="mzhist"><span class="muted">none yet</span></div></div></details>
    <details class="mr-fs" id="mzvd" open><summary>Versions <span class="muted" id="mzvn"></span></summary><div>
      <div class="mr-files"><button type="button" id="mzvsave" title="the model as it is now, kept as a version you can go back to under a name of your own (every accepted edit is saved anyway: an automatic version each, and the model files below)">Save version…</button><span class="muted" id="mzvmsg"></span></div>
      <div class="mr-files muted" id="mzauto" title="the edited model as it is now, rewritten after every accepted edit, undo, redo and restore: open it in ChimeraX or Coot">Autosave: after the first accepted edit</div>
      <div class="mz-vers" id="mzvers"><span class="muted" style="padding:4px 8px">none yet</span></div></div></details>
    <details class="mr-fs" open id="mzkd"><summary>Mouse and keys</summary><div class="mz-keys">
      <b>Mouse</b> (as Coot): left-drag turns · right-drag down / up zooms in / out · middle-drag (or <kbd>Shift</kbd>-drag) moves ·
      wheel changes the map's level (shown; kept for this job) · <kbd>Shift</kbd> or <kbd>Ctrl</kbd> + wheel zooms ·
      click a residue chooses it (the view stays) · double-click or middle-click centres on it · double-click on empty space, <kbd>Shift</kbd>+<kbd>A</kbd> or Show all shows everything ·
      <kbd>Ctrl</kbd>-drag (<kbd>⌘</kbd>-drag) an atom pulls it while the refinement runs (none running: one starts around it) ·
      <kbd>Ctrl</kbd>+<kbd>Shift</kbd>-click an atom pins it.<br>
      <span class="muted">The view, mouse, keys and map colours follow Coot (Emsley et al. 2010, <a href="https://doi.org/10.1107/S0907444910007493" target="_blank" rel="noopener">doi:10.1107/S0907444910007493</a>); the live zone refinement follows its real-space refinement, the tug the interactive fitting of Croll 2018 (<a href="https://doi.org/10.1107/S2059798318002425" target="_blank" rel="noopener">doi:10.1107/S2059798318002425</a>).</span><br>
      <b>Keys</b> (Coot 0.9.8's; the residue under the pointer, else the one nearest the centre): <kbd>Space</kbd> / <kbd>Shift</kbd>+<kbd>Space</kbd> next / previous residue, centred ·
      <kbd>r</kbd> / <kbd>x</kbd> refine the residue · <kbd>t</kbd> triple refine · <kbd>h</kbd> with its neighbours · <kbd>R</kbd> a 4.5 Å sphere · <kbd>B</kbd> regularize a 4.5 Å sphere ·
      <kbd>j</kbd> auto-fit rotamer · <kbd>J</kbd> rigid-body fit of the zone · <kbd>d</kbd> / <kbd>D</kbd> flexible fit of the range / chain · <kbd>Z</kbd> swing a chain end · <kbd>q</kbd> pepflip · <kbd>Y</kbd> rebuild the stretch · <kbd>Q</kbd> / <kbd>,</kbd> <kbd>.</kbd> rotamers ·
      <kbd>k</kbd> fill partial residue · <kbd>K</kbd> delete side chain · <kbd>y</kbd> add terminal residue · <kbd>Ctrl</kbd>+<kbd>D</kbd> / <kbd>Delete</kbd> delete residue ·
      <kbd>w</kbd> water at the centre · <kbd>W</kbd> water + refine · <kbd>m</kbd> mutate · <kbd>Enter</kbd> / <kbd>a</kbd> accept · <kbd>Esc</kbd> reject ·
      <kbd>n</kbd> <kbd>p</kbd> next / previous problem · <kbd>s</kbd> its fix to try first · <kbd>u</kbd> tug mode · <kbd>e</kbd> environment distances · <kbd>o</kbd> the same residue in the next NCS copy · <kbd>Ctrl</kbd>+<kbd>G</kbd> go to residue · <kbd>Ctrl</kbd>+<kbd>Z</kbd> undo · <kbd>Ctrl</kbd>+<kbd>Y</kbd> redo · <kbd>←</kbd> <kbd>→</kbd> residue</div></details>
    <p class="mz-help" id="mzlog"></p>`;
  // (Exemplar moves the bar's and the pane's parts into its own layout: c.root finds them there)
  const Q = s => bar.querySelector(s) || pane.querySelector(s) || (c.root ? c.root.querySelector(s) : null);
  // the tool sections (Refine in the map, Residues, Glycans, ...): folded or open as this browser last left them
  const SEC_KEY = 'celeris-modeledit-sections';
  let secs = {}; try { secs = JSON.parse(localStorage.getItem(SEC_KEY) || '{}') || {}; } catch (e) { secs = {}; }
  pane.querySelectorAll('details.mz-sec[data-sec]').forEach(d => {
    if (secs[d.dataset.sec] === false) d.open = false;
    d.addEventListener('toggle', () => { secs[d.dataset.sec] = d.open; try { localStorage.setItem(SEC_KEY, JSON.stringify(secs)); } catch (e) { /* no storage */ } });
  });
  let info = null, opening = null, busy = false, pending = null, live = null, grab = null, tugOn = false, moveOn = false, mover = null, torR = -1, range = [], hist = [], pins = [], alive = true, shown = false, stale = false;
  let checks = null;                                   // the worker's re-checks followed (web/checkfollow.js; made below)
  let probs = new Map(), checked = false, probOrder = [], probKind = 'all', probSel = -1, rot = null, waters = null, wSites = null, wShown = [], wK = -1, wChk = null, wBad = [], wPK = -1, wResume = -1, ptr = null, statsT = 0, statsSeq = 0, vlist = [];
  const msg = (t, err) => { const m = Q('#mzmsg'); m.textContent = t; m.classList.toggle('err', !!err); m.title = t; };
  const job = j.name;
  const detachUrl = withProject('/api/project/modelzone/close');
  // taken: the attachment the server has taken (its open answered); a request sent with one still opening was refused
  // ("Open the editor again before editing this model": the exemplar's queue asked while the editor opened)
  let attachment = null, taken = null, suspended = false;
  const detach = () => {
    if (!attachment) return;
    const body = JSON.stringify({job, attachment});
    attachment = taken = opening = null;
    fetch(detachUrl, {method: 'POST', keepalive: true,
      headers: {'Content-Type': 'application/json'}, body}).catch(() => {});
  };
  const pageHide = () => { suspended = true; detach(); };
  const pageShow = e => {
    if (!e.persisted || !alive) return;
    suspended = false;
    if (info || shown) {
      live = pending = grab = null;
      open().then(() => call('trace')).then(traceOf).catch(() => {});
    }
  };
  function closeEditor() {
    alive = false;
    detach();
    window.removeEventListener('pagehide', pageHide);
    window.removeEventListener('pageshow', pageShow);
    document.removeEventListener('keydown', keys, true);
    // (the window's too: each mount left four of them holding the whole editor, and placeCard ran on every resize
    // for editors that were closed)
    window.removeEventListener('keydown', ctrlKey); window.removeEventListener('keyup', ctrlKey);
    window.removeEventListener('blur', ctrlBlur); window.removeEventListener('resize', placeCard);
    if (cardRo) { cardRo.disconnect(); cardRo = null; }
    bar.remove();
  }
  window.addEventListener('pagehide', pageHide);
  window.addEventListener('pageshow', pageShow);
  const autosaved = a => {                         // modelzone.autosave: current.cif / .pdb of the model as it is now
    const el = Q('#mzauto'); if (!el) return;
    if (!a) { el.textContent = 'Model files are out of date. Reopen the editor to write them again.'; return; }
    window.dispatchEvent(new CustomEvent('celeris-model-autosaved', {detail: a}));      // (the page's markers load again)
    const t = new Date(a.time * 1000).toLocaleTimeString();
    el.innerHTML = `Autosaved ${esc(t)} (${a.edits} edit${a.edits === 1 ? '' : 's'}): ${a.paths.map((p, k) => { const nm = (a.names || [])[k] || p.split('/').pop();
      return `<a href="${withProject('/api/project/file?path=' + encodeURIComponent(p))}&download=1&name=${encodeURIComponent(nm)}&revision=${encodeURIComponent(a.revision)}" download="${esc(nm)}" title="${esc(p)} - saved as ${esc(nm)} (the job's number and type, the newest version, the edits)">${esc(nm)}</a>`; }).join(' · ')}`;
  };
  // every op says which trace the page has (its serial): an edit's trace comes as a change against it (web/tracedelta.js)
  let traceBase = null;
  const call = (op, body = {}) => {
    if (!alive || suspended) return Promise.reject(new Error('Open the editor again.'));
    if (!attachment || taken !== attachment) return open().then(() => call(op, body));
    return o.api('/api/project/modelzone/op', Object.assign({job, op, attachment, have: traceBase ? traceBase.serial : undefined}, body))
      .then(r => { if (r && 'autosaved' in r) autosaved(r.autosaved); return r; });
  };
  // the model's trace from an answer: whole (trace) or the change from the page's (trace_delta: a building edit on a
  // ribosome was 8.3 MB whole); a change against another trace than the page's: the whole one asked for. False: neither
  const traceOf = out => {
    const D = window.CelerisTraceDelta;
    if (out.trace) { traceBase = D && out.trace.serial != null ? out.trace : null; c.retrace(D ? D.copy(out.trace) : out.trace); return true; }
    const d = out.trace_delta;
    if (!d) return false;
    if (D && traceBase && traceBase.serial === d.base) { traceBase = D.apply(traceBase, d); c.retrace(D.copy(traceBase)); return true; }
    traceBase = null;
    call('trace').then(r => { if (r && r.trace) traceOf(r); }).catch(() => {});
    return true;
  };
  // the map refined against (modelmap.js's Maps panel chooses it); the numbers stay in the job's map. A change is an edit of
  // its own on the server (undo / redo switch it back); every answer's state.map_target says the map now, and the page hears
  // of each change by the event celeris-map-target {job, target, from: 'editor'} (the Maps panel, Exemplar's header)
  let wantMap = null, mapSeq = 0;
  const targetEvent = t => { try { window.dispatchEvent(new CustomEvent('celeris-map-target', {detail: {job, target: t, from: 'editor'}})); } catch (e) { /* old browsers */ } };
  const showTarget = () => { const t = info && info.target, e = Q('#mzmap'); if (!e) return;
    e.textContent = t && (t.map !== 'job' || +t.b) ? `· refines in ${t.label}` : '';
    e.title = t ? `Live, Refine zone, rotamers and waters use ${t.label}; CC mask and Q are measured in the job's own map` : ''; };
  const applyMap = async () => {
    if (!info || !wantMap) return null;
    const t = info.target || {map: 'job', b: 0};
    if (t.map === wantMap.key && Math.round(+t.b) === Math.round(+wantMap.b)) { wantMap = null; showTarget(); return {target: t, entry: false}; }
    const seq = ++mapSeq;
    try { const out = await call('set_map', {key: wantMap.key, b: wantMap.b}); if (seq !== mapSeq) return null; wantMap = null;
      info.target = out.target; showTarget(); targetEvent(out.target);
      if (out.entry) { hist.push({what: out.what, res: []}); state(out.state); drawHist(); stats(); }
      msg(`Refining against ${out.target.label} (${num(out.target.seconds, 2)} s)${out.entry ? ' · Undo goes back' : ''}`); return out; }
    catch (e) { if (seq === mapSeq) { wantMap = null; msg(`Could not refine against that map: ${e.message}`, true); targetEvent(info.target || {map: 'job', b: 0, label: "the job's map"}); } throw e; }
  };
  const wmul = () => +Math.pow(10, +Q('#mzw').value).toPrecision(2);         // the slider is log10 of the multiple
  const weight = () => info ? +(info.weight * wmul()).toFixed(3) : null;
  const diameter = () => 2 * Math.max(0, +Q('#mzd').value || 0);
  const wKey = `celeris-mz-weight-${j.name}`;
  // an edit is waiting for Accept / Reject: a proposal, or a live refinement that has settled (not while it runs or is pulled)
  const waiting = () => !busy && !!(pending || (live && live.phase === 'settled' && !grab) || stale);
  const askBar = () => `<div class="mz-askbar" role="status"><span><b>Preview.</b> Inspect before keeping.</span>
    <button type="button" class="go" data-ask="acc">Accept <kbd>Enter</kbd></button><button type="button" data-ask="rej">Reject <kbd>Esc</kbd></button></div>`;
  const applyLim = () => { const z = live ? live.atoms : pending ? pending.atoms : null;
    if (ov.pickLimit) ov.pickLimit(z ? {atoms: z, refuse: (e, r_) => outside(r_)} : null); };
  const sync = () => {
    const open_ = !!(pending || live || stale);
    bar.classList.toggle('mz-open', open_ || busy);      // (focus mode shows the bar only then: Accept / Reject, the run)
    Q('#mzacc').disabled = Q('#mzrej').disabled = !open_ || busy;
    Q('#mzacc').classList.toggle('mz-ask', waiting());
    Q('#mzundo').disabled = busy || !(open_ || (info && info.edits));
    Q('#mzredo').disabled = busy || open_ || !(info && info.redo);
    Q('#mzsave').disabled = busy || open_ || !(info && info.edits);
    for (const id of ['#mzrun', '#mzt-sph', '#mzt-chain', '#mzt-all', '#mzt-reg', '#mzt-ann', '#mzt-rbz', '#mzt-rbc', '#mzt-flx', '#mzt-flc', '#mzt-swg', '#mzt-swn', '#mzt-fit', '#mzt-rp', '#mzt-rn', '#mzt-flip', '#mzt-rub', '#mzt-reb', '#mzt-rbn', '#mzt-tor', '#mzt-alts', '#mzt-altw', '#mzt-altm',
      '#mzb-mut', '#mzb-add', '#mzb-cis', '#mzb-delr', '#mzb-delg', '#mzb-delc', '#mzb-dels', '#mzl-chb', '#mzl-off', '#mzl-start', '#mzl-ob', '#mzb-scz', '#mzb-sca', '#mzb-sugar', '#mzb-next', '#mzb-gly', '#mzb-gp', '#mzb-gc', '#mzb-gb',
      '#mzb-find', '#mzb-chkw', '#mzbl-find', '#mzbl-next', '#mzbl-prev', '#mzrg-scan', '#mzst-place', '#mzst-thread', '#mzst-ext', '#mzst-gap', '#mzcp-go', '#mzsy-go', '#mzlg-place', '#mzb-repl', '#mzna-3', '#mzna-5', '#mzna-place', '#mzb-place', '#mzvsave', '#mzb-ssf', '#mzb-ssb']) Q(id).disabled = busy;
    Q('#mzb-addw').disabled = busy || !(waters && waters.points.length);
    { const a_ = Q('#mzwall'), r_ = Q('#mzwrm'); if (a_) a_.disabled = busy || !(waters && waters.points.length); if (r_) r_.disabled = busy || !wBad.length; }
    Q('#mzn').textContent = info ? `${info.edits || 0}${info.redo ? ` · ${info.redo} to redo` : ''}` : '';
    Q('#mzunpin').disabled = !pins.length; Q('#mzpins').textContent = pins.length ? `${pins.length} pinned` : '';
    ov.marks(pins.map(a => ({atom: a, color: '#ffd23f'})).concat(waters ? waters.points.map((_, k) => ({xyz: waters.xyz.slice(3 * k, 3 * k + 3), color: k === wK ? '#ffffff' : '#4fc3ff', on: k === wK})) : [])
      .concat(wBad.map((w, k) => ({xyz: w.xyz, color: k === wPK ? '#ffffff' : '#ff9f43', on: k === wPK}))));
    Q('#mzlive').hidden = !(live || stale);
    if (stale && !live) Q('#mzlivet').textContent = 'a refinement from before is still open';
    Q('#mzstop').hidden = !(live || stale); Q('#mzstop').disabled = false;
    const r = target();
    Q('#mztres').textContent = r ? (r.residues.length > 1 ? `${resName(r.residues[0])} – ${resName(r.residues[r.residues.length - 1])}` : resName(r.residues[0])) : 'choose a residue';
    // while a zone is open (a running / settled refinement, a proposal) the view's clicks pick only its atoms
    // (modelview pickLimit): a mis-click on another residue chose it, and R / a pull there kept this edit and went on
    applyLim();
    if (c.onRun) c.onRun();                          // (Exemplar's edit card: the open edit and its effect)
  };
  const state = s => { if (!s || !info) return; Object.assign(info, {edits: s.edits, redo: s.redo, model_revision: s.model_revision ?? info.model_revision}); pins = s.pins || pins;
    if (s.map_target) { const t = s.map_target, was = info.target || {map: 'job', b: 0};     // (undo / redo of a change of map)
      if (t.map !== was.map || Math.round(+t.b || 0) !== Math.round(+was.b || 0)) { info.target = t; showTarget(); targetEvent(t); } }
    if ('live' in s || 'pending' in s) stale = !!(s.live || s.pending) && !live && !pending; sync(); };
  const wShow = () => { const m = wmul(); Q('#mzwv').textContent = `${m}×`; Q('#mzwv').title = info ? `map weight ${weight()} (this job's ${num(info.weight, 1)} × ${m})` : ''; };
  Q('#mzw').oninput = () => { wShow(); try { localStorage.setItem(wKey, Q('#mzw').value); } catch (x) { /* private window */ }
    if (live) call('live_weight', {weight: weight()}).catch(() => {}); };
  Q('#mzw').ondblclick = () => { Q('#mzw').value = '0'; Q('#mzw').dispatchEvent(new Event('input')); };
  try { const v = localStorage.getItem(wKey); if (v !== null && isFinite(+v)) Q('#mzw').value = String(Math.max(-1, Math.min(1, +v))); } catch (x) { /* defaults */ }
  wShow();
  Q('#mzk').oninput = e => { Q('#mzkv').textContent = `${e.target.value}×`; };
  Q('#mzst').oninput = e => { Q('#mzstv').textContent = e.target.value; };
  Q('#mzt').oninput = e => { Q('#mztv').textContent = e.target.value; };

  // ------------------------------------------------------------------ the worker
  const open = () => opening || (opening = (async () => {
    if (!alive || suspended) throw new Error('Open the editor again.');
    const token = attachment ||= crypto.getRandomValues(new Uint32Array(4)).join('-');
    msg('Starting the editing process: the first time takes a few seconds (the map and restraints are loaded once)…');
    const t0 = performance.now();
    let opened;
    try { opened = await o.api('/api/project/modelzone/open', {job, attachment: token}); }
    catch (e) {
      if (attachment === token) { opening = null; msg(`Could not start: ${e.message}`, true); }
      throw e;
    }
    if (!alive || attachment !== token) return opened;
    taken = token;
    info = opened;
    if (info.autosaved) autosaved(info.autosaved);
    pins = info.pins || [];
    Q('#mzdev').textContent = `· ${info.device === 'cpu' ? 'CPU' : 'GPU'} · weight ${num(info.weight, 1)} · ${num(info.resolution, 2)} Å`;
    Q('#mzdev').title = `the editing process runs on ${info.device}${info.device_why ? ` (${info.device_why})` : ''}; opened in ${num((performance.now() - t0) / 1000, 1)} s`;
    wShow();
    showTarget(); if (info.target) targetEvent(info.target); const mapP = applyMap().catch(() => {});
    if (info.trace) { traceOf(info); msg(`${info.edits} earlier edits applied (${info.atoms} atoms now; not saved as a job yet)`); }
    else if (info.atoms_changed && info.atoms_changed.length) { ov.moveAtoms(info.atoms_changed, info.xyz_changed, {ribbon: true}); msg(`${info.edits} earlier edits applied (not saved as a job yet)`); }
    else msg('Ready: choose a residue (click it, or a problem in the list), then Refine (R)');
    stale = !!(info.live || info.pending);
    setTimeout(loadBonds, 0);                          // (the bonds made earlier)
    if (stale) msg('A refinement from before is still open: Stop (Esc) throws it away, Accept (Enter) keeps it', true);
    sync(); drawHist();
    const probP = loadProblems().then(() => { if (wantProb) focusProblem(c.selected(), wantWhy, wantProb); stats(); });
    versions();
    // the worker's trace kept (not drawn): the first edit that adds or removes atoms then comes as a change against it.
    // Asked after the opening's map and problems are here, then at the next idle moment: 0.9 MB of JSON, 130-240 ms on
    // the server, that those requests waited behind (an idle callback alone came within milliseconds, still ahead of them)
    if (!traceBase && window.CelerisTraceDelta) Promise.allSettled([mapP, probP]).then(() =>
      (window.requestIdleCallback || (f => setTimeout(f, 500)))(() => {
        if (!traceBase && alive && attachment === token) call('trace').then(r => { if (!traceBase && r && r.trace && r.trace.serial != null) traceBase = r.trace; }).catch(() => {});
      }, {timeout: 8000}));
    call('restraints').then(t => drawRestraints(t.restraints)).catch(() => {});
    lrLoad();                                          // (the session's ligand dictionaries)
    return info;
  })());
  // a request refused because a refinement waits for Accept / Reject (or a click while the last request still runs) said so
  // only in the small message line, and was missed: Accept glows (about 3 s) and the line says why
  let nudgeTimer = 0;
  const nudge = text => {
    for (const id of ['#mzacc', '#mzrej']) { const b = Q(id); if (b) { b.classList.remove('mz-nudge'); void b.offsetWidth; b.classList.add('mz-nudge'); } }
    clearTimeout(nudgeTimer); nudgeTimer = setTimeout(() => ['#mzacc', '#mzrej'].forEach(id => { const b = Q(id); if (b) b.classList.remove('mz-nudge'); }), 3200);
    msg(text, true);
  };
  const WAITING = 'Waiting for you: Accept (Enter) keeps the refinement, Reject (Esc) undoes it - then the next tool';
  // a click, pull or pointer key on the model outside the open zone: nothing done (the zone, the chosen residue and the
  // view stay); the line says why
  const outside = r => nudge(`${r >= 0 ? `${resName(r)}: ` : ''}outside the refining zone - Esc (reject) / Enter (accept) first`);
  // the end of the request that runs now (a pull that came meanwhile waits for it: it was dropped)
  let idleWait = [];
  const idle = async () => { while (busy) await new Promise(r => idleWait.push(r)); };
  const run = async (what, fn) => {
    if (busy) { nudge(live || pending ? WAITING : 'Still working on the last request - a moment'); return null; }
    busy = true; sync();
    try { await open(); return await fn(); }
    catch (e) {
      if (/refinement is running|proposal is open/.test(e.message) && !live && !pending) {
        stale = true;
        msg(`${what}: a refinement is still open in the editing process. Stop (Esc) throws it away, Accept (Enter) keeps it`, true);
        nudge(WAITING);
      } else {
        msg(`${what}: ${e.message}`, true);
        if (/accept or reject|refinement is running|open edit/i.test(e.message)) nudge(WAITING);
      }
      return null;
    }
    finally { busy = false; if (live || pending) drawRun(); else sync(); for (const f of idleWait.splice(0)) f(); }
  };
  const target = () => {
    if (range.length) return {residues: range};
    const r = c.selected();
    return r >= 0 ? {residues: [r]} : null;
  };
  // ------------------------------------------------------------------ the problems: the whole model, kept up to date near each edit
  const loadProblems = async () => {
    try { const t = await call('problems'); setProblems(t.items, t.counts); if (t.seconds) Q('#mzlog').textContent = `Every residue checked in ${num(t.seconds, 1)} s (Q in the map this job refined against, expected ${num(t.q_expected, 2)}).`; }
    catch (e) { Q('#mzlist').innerHTML = `<p class="muted" style="margin:8px 9px;font-size:12px">The model could not be checked: ${esc(e.message)}</p>`; }
  };
  const setProblems = (items, counts, replace = true) => {
    if (replace) { probs = new Map(); checked = true; }
    for (const it of items || []) { if (it.items && it.items.length) probs.set(it.r, it); else probs.delete(it.r); }
    probOrder = [...probs.keys()].sort((a, b) => a - b);
    const minor = MINOR_OF(), nres_ = [...probs.values()].filter(it => it.items.some(x => x.status !== 'fixed' && !minor.has(x.kind))).length;
    if (counts) { Q('#mzpc').textContent = `${nres_} residues · ${counts.open + counts.new} problems${counts.fixed ? ` · ${counts.fixed} fixed` : ''}${counts.new ? ` · ${counts.new} new` : ''}${checks && checks.pending ? ' · checking…' : ''}`;
      Q('#mzpc').title = 'problems of the job\'s model still there (open), removed by the edits (fixed) and made by them (new); checked again near every accepted edit'; }
    drawFilt(); drawProblems();
    if (c.onProblems) c.onProblems();                  // (the page's To check list marks what the edits fixed)
  };
  const visible = it => {
    if (it.r === probSel) return true;               // the problem being worked on stays, fixed or not, until n / p move on
    const st = it.items.map(x => x.status);
    if (probKind === 'fixed') return st.includes('fixed');
    if (probKind === 'new') return st.includes('new');
    const now = it.items.filter(x => x.status !== 'fixed');
    if (probKind === 'all') { const minor = MINOR_OF(); return now.some(x => !minor.has(x.kind)); }
    return now.some(x => KIND_OF(x.kind) === probKind);
  };
  const shownList = () => probOrder.map(r => probs.get(r)).filter(visible);
  const drawFilt = () => {
    const el = Q('#mzfilt'); if (!el) return;
    const n = k => [...probs.values()].filter(it => { const s = probKind; probKind = k; const v = visible(it); probKind = s; return v; }).length;
    el.innerHTML = FILTERS().map(([k, l, t]) => [k, l, t, n(k)]).filter(([k, , , c]) => c || ['all', 'new', 'fixed'].includes(k) || k === probKind)
      .map(([k, l, t, c]) => `<button type="button" data-zk="${k}" title="${esc(t)}" class="${k === probKind ? 'on' : ''}">${l} ${c}</button>`).join('');
    el.querySelectorAll('[data-zk]').forEach(b => b.onclick = () => { probKind = b.dataset.zk; drawFilt(); drawProblems(); });
  };
  // the chosen problem's tools (modelgeom.js fixesFor): the one to try first highlighted (s), the others after it; each one
  // runs as the Tools card's button does - a live refinement or a proposal, kept by Accept (Enter), dropped by Reject (Esc)
  const fixes = it => (window.CelerisModelGeom && it ? window.CelerisModelGeom.fixesFor(it.items) : []);
  const acts = it => {
    const F = fixes(it);
    if (!F.length) return '<span class="mz-done">fixed · <kbd>n</kbd> the next problem</span>';
    return F.map((f, k) => `<button type="button" data-za="${f.op}" class="${k ? '' : 'go'}" title="${esc(f.reason ? `${f.reason} · ${f.why}` : f.why)}${k ? '' : ' (s: the fix to try first)'}${f.key ? ` · key ${f.key}` : ''}">${k ? '' : 'Try: '}${esc(f.label)}${k ? '' : '<kbd>s</kbd>'}</button>`).join('')
      + (F[0].reason ? `<span class="mz-why">${esc(F[0].reason)}</span>` : '');
  };
  const fixNow = op => ({refine: () => startLive('sphere'), fit: () => rotamer('best'), flip: () => tool('pepflip'), flipb: () => tool('pepflip', -1), rub: () => tool('backrub'), rebuild: () => rebuild(0),
    cis: () => Q('#mzb-cis').click(), fill: () => actions(false, true).k(), delw: () => build('delete_residue', 'Delete water'), reg: () => startLive('sphere', {regularize: true}), ssform: () => ssForm(),
    tug: () => { if (!tugOn) setTug(true); msg('Tug mode: drag an atom of the residue into the density (the zone refines around it); Enter keeps it'); }})[op]();
  // s: the chosen problem's first fix
  const suggested = () => {
    const r = c.selected(), F = fixes(probs.get(r));
    if (!F.length) { msg(r >= 0 && probs.has(r) ? `${resName(r)}: nothing open here · n: the next problem` : 'Choose a problem first (the list, n / p)', !probs.has(r)); return; }
    fixNow(F[0].op);
  };
  const tellProblem = r => {
    const it = probs.get(r), F = fixes(it);
    if (!it) return;
    const open_ = it.items.filter(x => x.status !== 'fixed').map(x => x.text);
    msg(`${resName(r)}: ${open_.join(', ') || 'fixed'}${F.length ? ` · s: ${F[0].label}${F[0].reason ? ` (${F[0].reason})` : ''}${F.length > 1 ? `, or ${F.slice(1, 3).map(f => f.label).join(' / ')}` : ''}` : ' · n: the next problem'}${live || pending || stale ? ' · the open edit waits: Enter keeps it, Esc rejects it' : ''}`);
  };
  const drawProblems = () => {
    const el = Q('#mzlist'); if (!el) return;
    const L = shownList();
    el.innerHTML = L.slice(0, 500).map(it => `<div data-r="${it.r}" role="listitem" class="${it.r === probSel ? 'on' : ''}"><button type="button" class="row" title="go there (n / p: the next / previous)"><b>${esc(resName(it.r))}</b>
        <span class="iss">${it.items.map(x => `<span class="${x.status}" title="${esc(x.text)}">${esc(x.text)}${x.status === 'new' ? '<span class="mz-pill">new</span>' : x.status === 'fixed' ? '<span class="mz-pill">fixed</span>' : ''}</span>`).join('')}</span>
        <i>${it.q != null ? `Q ${num(it.q, 2)}${it.q0 != null && Math.abs(it.q - it.q0) > 0.005 ? ` (${num(it.q0, 2)})` : ''}` : ''}</i></button>${it.r === probSel ? `<div class="acts">${acts(it)}</div>` : ''}</div>`).join('')
      + (L.length > 500 ? `<p class="muted" style="margin:6px 9px;font-size:12px">and ${L.length - 500} more (n / p go through all)</p>` : '') || `<p class="muted" style="margin:8px 9px;font-size:12px">${probs.size ? 'none here' : 'none'}</p>`;
    el.querySelectorAll('[data-r] > button.row').forEach(b => b.onclick = () => goProblem(+b.parentElement.dataset.r));
    el.querySelectorAll('[data-za]').forEach(b => b.onclick = () => { if (!busy) fixNow(b.dataset.za); });
  };
  const goProblem = r => {
    probSel = r; range = [];
    c.go(r, true);                                   // the view centres on it
    drawProblems();
    const row = Q(`#mzlist [data-r="${r}"]`); if (row) row.scrollIntoView({block: 'nearest'});
    rot = null; Q('#mzrotn').textContent = 'rotamers';
    tellProblem(r);
    sync();
  };
  const walk = d => {
    const L = shownList(); if (!L.length) return;
    const r = window.CelerisModelGeom.nextProblem(L.map(it => it.r), probSel, c.selected(), d);
    if (r >= 0) goProblem(r);
  };
  // a residue from the page's To check list (already chosen and centred there): its row here, chosen, with its tools; while the
  // editing process starts and checks the model, it waits (wantProb: the residue's key - earlier edits that add or remove atoms
  // renumber the residues when the process opens) and the bar says so
  let wantProb = '', wantWhy = '';
  const keyOf = r => String(((trace.residues || {}).key || [])[r] ?? '');
  const focusProblem = (r, why, key) => {
    wantProb = '';
    if (r < 0 || r !== c.selected() || (key && keyOf(r) !== key)) return;
    if (!info || !checked) { wantProb = keyOf(r); wantWhy = why || '';
      msg(!info ? `Starting the editor for ${resName(r)} (the first time takes a few seconds: the map and restraints are loaded once)…` : `${resName(r)}: checking the model for its problems…`); return; }
    if (!probs.has(r)) { probSel = -1; drawProblems(); msg(`${resName(r)}: ${why ? `${why} in the job's report; ` : ''}not a problem in the model now · r refines it, or the Tools below`); sync(); return; }
    probSel = -1;
    if (!visible(probs.get(r))) { probKind = 'all'; drawFilt(); }      // (n / p then go on through every problem)
    probSel = r; range = [];
    drawProblems();
    const row = Q(`#mzlist [data-r="${r}"]`); if (row) row.scrollIntoView({block: 'nearest'});
    tellProblem(r); sync();
  };
  Q('#mznext').onclick = () => walk(1); Q('#mzprev').onclick = () => walk(-1);

  // ------------------------------------------------------------------ the running refinement: frames at the display's pace
  const liveText = f => {
    const ph = f.phase || 'running';
    Q('#mzdot').className = `mz-dot ${ph === 'rotamers' ? 'running' : ph}`;
    const rate = live && live.rate ? `${live.rate.toFixed(0)} updates/s` : '';
    const sg = f.stage && f.stage.what !== 'refine' ? ` · ${f.stage.what} at ${num(f.stage.res_a, 1)} Å (${f.stage.k}/${f.stage.n})` : '';   // a flexible fit's level
    Q('#mzlivet').textContent = `${PHASE[ph] || ph}${sg}${ph !== 'settled' && rate ? ` · ${rate}` : ''}${f.energy != null ? ` · E ${f.energy.toFixed(0)}` : ''}`;
    Q('#mzlive').title = `${f.rounds || 0} rounds of ${4} L-BFGS iterations (${f.evals || 0} energy evaluations, ${num(f.evals_per_s, 0)} a second of computing) in ${num(f.seconds, 1)} s; the page shows ${rate || '–'}`;
  };
  // a frame's coordinates (modelgeom.js frameXyz: the list or fmt 'f32', checked)
  const frameXyz = (f, n) => window.CelerisModelGeom.frameXyz(f, n);
  const pump = async () => {
    const L = live;
    if (!L || L.inFlight || L.closing) return;
    L.inFlight = true;
    let f = null;
    try {
      const body = {since: L.ver, nsince: L.nver, fmt: 'f32'};
      if (grab && grab.started) { const t = ov.unproject(grab.x, grab.y, grab.depth); if (t) body.target = t; }
      f = await call('live_frame', body);
      if (live !== L || L.closing) return;
      const xyz = frameXyz(f, L.atoms.length);
      if (xyz) {
        L.ver = f.ver; L.frames++;
        const now = performance.now(); L.times.push(now); while (L.times.length && now - L.times[0] > 1000) L.times.shift();
        L.rate = L.times.length > 1 ? (L.times.length - 1) * 1000 / Math.max(1, now - L.times[0]) : 0;
        const big = L.atoms.length > 3000;
        ov.moveAtoms(L.atoms, xyz, {ribbon: big && now - (L.ribbonT || 0) > 300}); if (big && now - (L.ribbonT || 0) > 300) L.ribbonT = now;
      }
      if (f.numbers) { L.nver = f.nver; L.numbers = f.numbers; }
      if (f.error) msg(`Refinement: ${f.error}`, true);
      if (f.phase === 'settled' && L.phase !== 'settled' && !grab) msg(`${L.label}: settled · Enter accepts, Esc rejects · or pull another atom (Ctrl-drag)${Q('#mzcontinue').checked ? ' · R on a residue chosen in a list or by n / p keeps this edit and continues' : ''}`);
      const turned = f.phase !== L.phase;
      L.phase = f.phase; L.f = f;
      if (turned || f.numbers) drawRun();
      liveText(f);
      if (grab && grab.started) { const rc = host.getBoundingClientRect(); ov.tugLine({atom: grab.atom, x: grab.x - rc.left, y: grab.y - rc.top}); }
    } catch (e) { if (live === L) msg(`Refinement: ${e.message}`, true); }
    finally { L.inFlight = false; }
    if (live !== L || L.closing || !f || f.phase === 'failed') return;
    if (f.phase === 'settled' && !grab) setTimeout(pump, 200); else requestAnimationFrame(pump);
  };
  const startLive = (scope, extra = {}) => run(scope === 'chain' ? 'Chain refine' : scope === 'all' ? 'Refine all' : extra.regularize ? 'Regularize' : 'Refine', async () => {
    const t = extra.atom !== undefined || extra.residues || scope === 'all' ? {residues: target() ? target().residues : []} : target();
    if (!t) { msg('Choose a residue first: click it in the view, the strip or the list of problems', true); return; }
    await closeOpen();
    const sc = scope === 'sphere' && range.length && !extra.residues ? 'residues' : scope;     // (a range: exactly it)
    const body = Object.assign({scope: sc, diameter_a: diameter(), weight: weight(), rotamers: Q('#mzrot').checked && !extra.regularize}, t, extra);
    const out = await call('live_start', body);
    beginLive(out, scope === 'chain' ? 'Chain refine' : scope === 'all' ? 'Refine all' : extra.regularize ? 'Regularize' : 'Refine');
  });
  const beginLive = (out, label) => {
    live = {atoms: out.atoms, atomSet: new Set(out.atoms), residues: out.residues, shell: out.shell, targetLabel: out.target ? out.target.label : info && info.target ? info.target.label : 'job map', ver: 0, nver: 0, frames: 0, times: [], rate: 0,
      label, out, numbers: null, t0: performance.now()};
    pending = null;
    if (out.xyz) ov.moveAtoms(out.atoms, out.xyz);
    ov.editResidues(out.atoms.length > 3000 ? [] : out.residues);
    Q('#mzrun-card').hidden = false; pane.scrollTop = 0; drawRun();
    msg(`${label}: ${out.residues.length} residues move (${out.moving_atoms} atoms) · Ctrl-drag an atom to pull it · Enter accepts, Esc rejects`);
    sync(); pump();
    if (out.residues.length < 400) stats();
  };
  // one edit at a time: a running refinement or a proposal is never dropped silently by the next tool
  // keep and go on (default: several tools in a row, not one at a time): a new tool keeps the
  // open refinement / proposal as an ordinary edit first; off, Accept or Reject first
  const closeOpen = async () => {
    if ((live || pending || stale) && Q('#mzcontinue').checked) { await acceptNow(true); return; }
    if (live || pending) throw new Error(`${live ? 'a refinement is running' : 'a proposal is open'}: Enter accepts it, Esc rejects it`);
  };
  // a rotamer / pepflip / backrub inside the running refinement (modelzone._inside_live): it changes the running zone's atoms and
  // the refinement goes on; one Accept keeps both. null when there is no refinement or the tool reaches outside its zone
  const inside = async (op, body, label) => {
    if (!live || live.closing) return null;
    try {
      const f = await call(op, Object.assign({inside: true}, body));
      if (f.xyz) ov.moveAtoms(live.atoms, f.xyz);
      live.label += ` + ${label}`; live.tools = (live.tools || 0) + 1;
      drawRun(); msg(`${label} inside the running refinement (${f.moved || 0} atoms) · it goes on from there · Enter accepts all of it, Esc rejects`);
      return f;
    } catch (e) {
      if (/outside the running zone/.test(e.message)) return null;
      throw e;
    }
  };
  // ------------------------------------------------------------------ numbers of the running / proposed / accepted zone
  const table = (b, a) => {
    const row = ([k, l, d, dir, h]) => { const x = b[k], y = a[k], dd = typeof x === 'number' && typeof y === 'number' ? y - x : null;
      return `<tr title="${esc(h)}"><td>${esc(l)}</td><td>${num(x, d)}</td><td class="b">${num(y, d)}</td><td class="${dd === null || Math.abs(dd) < 10 ** -d / 2 ? '' : dd * dir > 0 ? 'better' : 'worse'}">${dd === null ? '' : Math.abs(dd) < 10 ** -d / 2 ? '0' : (dd >= 0 ? '+' : '−') + Math.abs(dd).toFixed(d)}</td></tr>`; };
    return `<table class="mr-ct"><thead><tr><th>the zone</th><th>before</th><th>now</th><th>change</th></tr></thead><tbody>${ROWS.map(row).join('')}</tbody></table>`;
  };
  const drawRun = (done) => {
    const el = Q('#mzout');
    if (done) { el.innerHTML = done; return; }
    if (live) {
      const n = live.numbers, note = live.out.note || {};
      const what = [note.rotamer !== undefined && rot ? `rotamer ${esc((rot.options.find(x => x.index === note.rotamer) || {}).name || '')}` : '', note.backrub_deg !== undefined ? `backrub ${note.backrub_deg}°${note.rotamer ? `, rotamer ${esc(note.rotamer)}` : ''}` : '',
        note.peptide ? `peptide ${esc(resName(note.peptide[0]))} – ${esc(resName(note.peptide[1]))} flipped` : ''].filter(Boolean).join(' · ');
      el.innerHTML = `<h5 style="margin:2px 0 4px">${esc(live.label)} · ${esc(PHASE[live.phase] || 'running')} <span class="muted">${live.residues.length} residues move (${live.out.moving_atoms} atoms), ${live.shell.length} fixed around them${what ? ` · ${what}` : ''}</span></h5>
        <p class="mz-provenance">Refining: ${esc(live.targetLabel || 'job map')} (fixed for this edit)<br>Q / CC measured in the original job map</p>
        ${n ? table(n.before, n.after) : `<p class="mz-help">${live.phase === 'settled' ? 'Settled: working out the zone\'s numbers…' : 'Running: the numbers come when it settles.'} Ctrl-drag an atom of the zone to pull it.</p>`}
        <p class="mz-help">Settled describes optimization, not model correctness.</p>`;
      if (waiting()) el.insertAdjacentHTML('afterbegin', askBar());
      sync();
      return;
    }
    if (pending) {
      el.innerHTML = `<h5 style="margin:2px 0 4px">${esc(pending.label)} <span class="muted">${pending.residues.length} residues (${pending.moving_atoms} atoms)${pending.rigid ? ` · turned ${num(pending.rigid.rotation_deg, 1)}°, moved ${num(pending.rigid.shift_a, 2)} Å` : ''}${pending.anneal ? ` · kept the ${esc(pending.anneal.kept)}` : ''}</span></h5>
        ${table(pending.before || {}, pending.after || {})}<p class="mz-help">A proposal: <b>Enter</b> accepts, <b>Esc</b> rejects.</p>`;
      if (waiting()) el.insertAdjacentHTML('afterbegin', askBar());
      sync();
    }
  };
  const showProposal = (out, label) => {
    pending = Object.assign({label}, out);
    ov.moveAtoms(out.atoms, out.xyz);
    ov.editResidues(out.atoms.length > 3000 ? [] : out.residues);
    Q('#mzrun-card').hidden = false; drawRun();
    const b = out.before || {}, a = out.after || {};
    const dq = typeof a.q === 'number' && typeof b.q === 'number' ? a.q - b.q : null;
    msg(`${label}: Q ${num(b.q, 2)} → ${num(a.q, 2)}${dq !== null ? ` (${dq >= 0 ? '+' : '−'}${Math.abs(dq).toFixed(2)})` : ''}, clashes ${b.clashes ?? '–'} → ${a.clashes ?? '–'} · Enter accepts, Esc rejects`);
  };
  // ------------------------------------------------------------------ accept, reject, undo, redo, save
  // an edit's re-check runs on the worker's own thread (modelrecheck): the answer carries `checking` (the edit's number);
  // the list and the numbers show "checking…" (dimmed) until op "checked" brings the problems near it and the queue's moves
  const markChecking = on => {
    for (const id of ['#mzlist', '#mzstt']) { const el = Q(id); if (el) el.classList.toggle('mzchecking', on); }
    const pc = Q('#mzpc'); if (pc) { const t = pc.textContent.replace(/ · checking…$/, ''); pc.textContent = on ? `${t} · checking…` : t; }
  };
  const nearTail = P => {
    const near = (P && P.items) || [];
    const fixed = near.reduce((s, it) => s + it.items.filter(x => x.status === 'fixed').length, 0);
    const nw = near.reduce((s, it) => s + it.items.filter(x => x.status === 'new').length, 0);
    return ` · near it: ${fixed} fixed${nw ? `, ${nw} new` : ''}`;
  };
  checks = window.CelerisCheckFollow.make({
    call: (gen, since) => call('checked', {gen, timeout: 30, since}),
    show: r => {
      setProblems(r.problems.items, r.problems.counts, !!r.full);   // (full: made again whole - a version restored)
      const m = Q('#mzmsg');
      if (m && m.textContent.includes(' · near it: checking…')) { m.textContent = m.textContent.replace(' · near it: checking…', nearTail(r.problems)); m.title = m.textContent; }
    },
    done: () => { markChecking(false); stats(); },
  });
  const followCheck = gen => checks.follow(gen);
  const afterEdit = (out, label) => {
    if (shown) { const r_ = c.selected(); if (r_ >= 0) ssLine(r_); }        // (the Disulfide row: bonded / free now)
    if (out.checking) { markChecking(true); followCheck(out.checking); return ' · near it: checking…'; }
    if (out.problems) {
      setProblems(out.problems.items, out.problems.counts, false);
      const near = (out.problems.items || []);
      const fixed = near.reduce((s, it) => s + it.items.filter(x => x.status === 'fixed').length, 0);
      const nw = near.reduce((s, it) => s + it.items.filter(x => x.status === 'new').length, 0);
      return ` · near it: ${fixed} fixed${nw ? `, ${nw} new` : ''}`;
    }
    return '';
  };
  const accept = () => run('Accept', () => acceptNow());
  // keep the open edit; auto: kept because the next refine / tug started (several tugs in a row without Enter in
  // between) - an ordinary history entry, Ctrl+Z takes it back
  const acceptNow = async (auto = false) => {
    if (!live && !pending && !stale) return;
    await handFlush();
    const L = live, P = pending;
    if (L) L.closing = true;
    const out = await call('accept');
    live = null; pending = null; if (!auto) grab = null; ov.tugLine(null);   // auto: the new tug's grab goes on
    if (!traceOf(out)) ov.moveAtoms(out.atoms || [], out.xyz || [], {ribbon: true});
    ov.editResidues([]);
    const label = L ? L.label : P ? P.label : 'refinement from before';
    if (out.version) versions();
    stale = false;
    hist.push({what: label, res: out.residues || [], dq: (out.after || {}).q - (out.before || {}).q});
    state(out.state || out); drawHist();
    const tail = afterEdit(out, label);
    if (altG) altLoad(altG.r);                         // (the other conformer follows its residue's backbone)
    const b = out.before || {}, a = out.after || {};
    drawRun(`<h5 style="margin:2px 0 4px">Accepted: ${esc(label)} <span class="muted">${(out.residues || []).length} residues · moved rms ${num(out.moved_rms_a, 2)} Å${out.run ? ` · ${out.run.rounds} rounds in ${num(out.run.seconds, 1)} s` : ''}</span></h5>${table(b, a)}`);
    msg(`${auto ? `Kept ${label} and went on` : 'Accepted'} (${info.edits} edits): Q ${num(b.q, 2)} → ${num(a.q, 2)}${tail} · ${auto ? 'Ctrl+Z takes it back' : 'Save… makes a job of them'}${out.version ? ` · version ${out.version.id} saved` : ''}`);
    stats();
  };
  const rejectNow = async quiet => {
    await handFlush();
    const L = live; if (L) L.closing = true;
    const out = await call('reject');
    if (!traceOf(out) && out.atoms) ov.moveAtoms(out.atoms, out.xyz);
    stale = false;
    live = null; pending = null; grab = null; ov.tugLine(null); ov.editResidues([]);
    if (!quiet) { Q('#mzout').innerHTML = ''; Q('#mzrun-card').hidden = true; msg('Rejected: back to before it'); }
    state(out.state || out);
    if (out.trace || out.trace_delta) stats();
  };
  const reject = () => run('Reject', async () => { if (live || pending || stale) await rejectNow(false); });
  const stopRun = () => run('Stop', async () => { if (live || pending || stale) { await rejectNow(true); Q('#mzout').innerHTML = ''; Q('#mzrun-card').hidden = true; msg('Stopped: the atoms are back where they were before it'); } });
  const undoRedo = op => run(op === 'undo' ? 'Undo' : 'Redo', async () => {
    await handFlush();                                 // (a hand edit on its way lands first: Undo then rejects it)
    const was = !!(pending || live || stale);
    if (live) live.closing = true;
    const out = await call(op);
    if (!traceOf(out) && out.atoms) ov.moveAtoms(out.atoms, out.xyz, {ribbon: true});
    stale = false;
    live = null; pending = null; grab = null; ov.tugLine(null); ov.editResidues([]); Q('#mzout').innerHTML = ''; Q('#mzrun-card').hidden = true;
    if (op === 'undo' && !was) hist.pop();
    state(out.state || out); drawHist();
    const tail = afterEdit(out);
    msg((op === 'undo' ? (was ? 'Rejected' : 'Undone: the model is as before it') : 'Redone') + tail);
    if (altG || Q('#mzaltn').textContent) altLoad(c.selected());
    loadBonds();
    stats();
  });
  const drawHist = () => {
    Q('#mzhist').innerHTML = hist.length ? hist.map((h, k) => `<div>${k + 1}. ${esc(h.what)} · ${esc(h.res.slice(0, 3).map(resName).join(', '))}${h.res.length > 3 ? ` +${h.res.length - 3}` : ''}${isFinite(h.dq) ? ` · ΔQ ${h.dq >= 0 ? '+' : '−'}${Math.abs(h.dq).toFixed(2)}` : ''}</div>`).join('')
      : info && info.edits ? `<span class="muted">${info.edits} edits from an earlier session</span>` : '<span class="muted">none yet</span>';
  };
  const save = () => run('Save', async () => {
    const lab = window.prompt('Label of the new job (the edited model):', `${job.split('_').slice(1).join('_') || 'model'}_edited`);
    if (lab === null) return;
    const out = await call('save', {label: lab.trim()});
    msg(`Saved as job ${out.job}: it writes the edited model, its report and the comparison with this one`);
    if (o.refresh) o.refresh();
  });
  // ------------------------------------------------------------------ tools
  const one = () => { const t = target(); if (!t) { msg('Choose a residue first: click it in the view, the strip or the list of problems', true); return -1; } return t.residues[0]; };
  const tool = (op, shift = 0) => run({pepflip: 'Pepflip', backrub: 'Backrub'}[op] || op, async () => {
    let r = one(); if (r < 0) return; r += shift;
    const lab = op === 'pepflip' ? `pepflip ${resName(r)}` : `backrub ${resName(r)}`;
    if (await inside(op, {residue: r, weight: weight()}, lab)) return;
    await closeOpen();
    const out = await call(op, {residue: r, weight: weight()});
    beginLive(out, op === 'pepflip' ? `Pepflip ${resName(r)} – ${resName(r + 1)}` : `Backrub ${resName(r)}`);
  });
  const rotamer = idx => run('Rotamer', async () => {
    const r = one(); if (r < 0) return;
    if (live && live.rotamerOf === r && !live.pulled) await rejectNow(true);      // cycling: the last rotamer tried goes back first
    const within = !!live && !live.closing;                                     // (inside a running refinement: options on its atoms)
    if (!within) await closeOpen();
    if (!rot || rot.residue !== r || within) rot = await call('rotamers', {residue: r});
    if (!rot.options || !rot.options.length) { msg(rot.note || `${resName(r)}: no rotamers to choose`, true); rot = null; Q('#mzrotn').textContent = 'rotamers'; Q('#mzrotn').title = ''; return; }
    let k;
    if (idx === 'best') k = 0;
    else if (idx && typeof idx === 'object') k = Math.max(0, Math.min(rot.options.length - 1, +idx.at || 0));     // one of the list (Exemplar's Residue panel)
    else { const cur = rot.at ?? -1; k = (cur + idx + rot.options.length) % rot.options.length; }
    rot.at = k;
    const opt = rot.options[k];
    Q('#mzrotn').textContent = `${opt.name} (${k + 1}/${rot.options.length})`;
    Q('#mzrotn').title = `${opt.name}: ${(100 * opt.freq).toFixed(1)} % of Top8000 · map ${num(opt.map, 2)} · clash ${num(opt.clash, 2)} · score ${num(opt.score, 2)} (the present: ${num(rot.current.score, 2)})`;
    if (within && await inside('rotamer', {residue: r, index: opt.index, weight: weight()}, `rotamer ${opt.name} ${resName(r)}`)) return;
    if (within) await closeOpen();
    const out = await call('rotamer', {residue: r, index: opt.index, weight: weight()});
    beginLive(out, `Rotamer ${opt.name} of ${resName(r)}${idx === 'best' ? ' (best in the map)' : ''}`);
    live.rotamerOf = r;
  });
  // rebuild (modelrebuild.py): the stretch's backbone sampled from the Ramachandran densities, closed onto the residues
  // before and after it, the best candidates in the map with their side chains fitted; again (or ▶): the next candidate
  let rbs = null;
  const rebuild = (step = 0) => run('Rebuild', async () => {
    const t = target(); if (!t) { msg('Choose a residue (or Shift-click a range in the strip) first', true); return; }
    const R = t.residues, body = R.length > 1 ? {residues: [Math.min(...R), Math.max(...R)]} : {residue: R[0]};
    const key = JSON.stringify(body);
    let k = 0;
    if (step && rbs && rbs.key === key) { k = (rbs.at + step + rbs.n) % rbs.n; if (live && live.rebuild) await rejectNow(true); else await closeOpen(); }
    else await closeOpen();
    if (!step) msg('Rebuilding: backbones sampled, closed onto the residues either side and scored in the map…');
    const out = await call('rebuild', Object.assign({index: k, weight: weight()}, body));
    const n = out.note || {}, st = n.rebuild || [R[0], R[R.length - 1]];
    rbs = {key, at: n.candidate || 0, n: n.candidates || 1};
    Q('#mzrbn').textContent = `${rbs.at + 1}/${rbs.n}`;
    Q('#mzrbn').title = `candidate ${rbs.at + 1} of ${rbs.n} (${n.closed} of ${n.starts} samples closed) · map ${num(n.map, 2)} · Ramachandran ${num(n.rama, 1)} · Cα trace ${num(n.ca, 1)} · clash ${num(n.clash, 2)}`;
    beginLive(out, `Rebuild ${resName(st[0])} – ${resName(st[1])}, candidate ${rbs.at + 1} of ${rbs.n}`);
    live.rebuild = true;
  });
  // swing (modelswing.py): a chain end turned about its anchor's C-alpha over all orientations, scored in the blurred map
  // less clashes; the best distinct placements, each mended by a flexible fit; again (or ▶): the next candidate
  let sws = null;
  const swing = (step = 0) => run('Swing', async () => {
    const t = target(); if (!t) { msg('Choose the segment\'s inner residue (it runs from there to the chain end), or Shift-click a range that reaches a chain end', true); return; }
    const R = t.residues, hinge = +Q('#mzt-swh').value || 0;
    const body = R.length > 1 ? {residues: [Math.min(...R), Math.max(...R)]} : {residue: R[0]};
    const key = JSON.stringify([body, hinge]);
    const again = !!(step && sws && sws.key === key);
    const k = again ? (sws.at + step + sws.n) % sws.n : 0;
    if (again && live && live.swing) await rejectNow(true); else await closeOpen();
    if (!again) msg('Swing: the segment turned about its anchor over all orientations and scored in the map…');
    const out = await call('swing', Object.assign({index: k, hinge, weight: weight(), rotamers: Q('#mzrot').checked}, body));
    const n = out.note || {}, st = n.swing || [R[0], R[R.length - 1]];
    sws = {key, at: n.candidate || 0, n: n.candidates || 1};
    Q('#mzswn').textContent = `${sws.at + 1}/${sws.n}`;
    Q('#mzswn').title = `placement ${sws.at + 1} of ${sws.n} about ${resName(n.anchor)}: turned ${num(n.rotation_deg, 0)}°, shifted ${num(n.shift_a, 1)} Å, Cα ${num(n.moved_a, 1)} Å from where it was · map ${num(n.map, 2)} z (where it was ${num(n.present, 2)}) · clash ${num(n.clash, 2)}`;
    beginLive(out, `Swing ${resName(st[0])} – ${resName(st[1])}, placement ${sws.at + 1} of ${sws.n}`);
    live.swing = true;
    msg(`Swing ${resName(st[0])} – ${resName(st[1])} about ${resName(n.anchor)}: placement ${sws.at + 1} of ${sws.n}, turned ${num(n.rotation_deg, 0)}°, map ${num(n.map, 2)} z (was ${num(n.present, 2)}) · searched in ${num(n.search_s, 1)} s (${n.device || 'cpu'}) · the flexible fit mends the hinge · Enter keeps it, ▶ the next`);
  });
  const rigid = scope => run('Rigid body', async () => {
    const t = target(); if (!t) { msg('Choose a residue first', true); return; }
    await closeOpen();
    msg('Rigid-body fit…');
    const out = await call('rigid', Object.assign({scope: scope === 'chain' ? 'chain' : (range.length ? 'residues' : 'sphere'), diameter_a: diameter(), weight: weight()}, t));
    showProposal(out, scope === 'chain' ? 'Rigid body (chain)' : 'Rigid body (zone)');
  });
  // ------------------------------------------------------------------ by hand: torsions (sliders) and moving a zone (drag)
  // Each step replaces the open hand proposal (modelzone torsion_set / move_zone); one request in flight, the newest waiting
  // ({numbers: false} while dragging, the zone's numbers on release). Nothing is refined: Enter keeps it, Refine mends it.
  // gesture: one slider's drag or one move-drag; a new gesture keeps the open hand proposal first (an ordinary edit, as
  // the next tool does), so a second torsion or another residue builds on the first instead of dropping it
  let handBusy = false, handNext = null, handGen = 0, moveN = 0, handP = null;   // handP: the request on its way
  // Accept / Reject / Undo first let the hand request on its way land (shown), drop the queued ones, then act on what
  // the server has: so a late answer never reopens a proposal after them, and they never act on a stale one
  let handInner = false;                             // (the hand request itself keeping the open edit: nothing to wait for)
  const handFlush = async () => { if (handInner) return; handNext = null; if (handP) { try { await handP; } catch (e) { /* (reported) */ } } handGen++; };
  const handSend = (op, body, label, final, gesture) => {
    handNext = {op, body: Object.assign({numbers: !!final}, body), label, gesture};
    if (handBusy) return;
    const go = async () => {
      while (handNext) {
        const h = handNext; handNext = null; handBusy = true;
        try {
          if (live || (pending && !(pending.hand && pending.gesture === h.gesture)) || stale) {
            handInner = true; try { await closeOpen(); } finally { handInner = false; } }
          const g = handGen, out = await call(h.op, h.body);
          if (g !== handGen) { handNext = null; break; }        // (Accept / Reject / Undo came first: it acted on this one)
          showProposal(out, h.label); pending.hand = true; pending.gesture = h.gesture;
        } catch (e) { msg(`${h.label}: ${e.message}`, true); handNext = null; }
        finally { handBusy = false; }
      }
      sync();
    };
    handP = go().finally(() => { handP = null; });
  };
  const torsionPanel = async (r, toggle) => {
    const el = Q('#mzhand');
    if (toggle && !el.hidden && torR === r) { el.hidden = true; torR = -1; return; }
    if (r < 0) { el.hidden = true; torR = -1; return; }
    try { await open(); } catch (e) { return; }
    const t = await call('torsions', {residue: r});
    torR = r; el.hidden = false;
    if (!t.torsions.length) { el.innerHTML = `<p class="mz-help">${esc(resName(r))}: no torsion to turn (rings only, or a single atom)</p>`; return; }
    el.innerHTML = `<p class="mz-help" style="margin:2px 0">${esc(resName(r))}: drag a torsion · Enter keeps it, Esc rejects</p>` + t.torsions.map((x, k) =>
      `<label class="mz-tor" title="atoms ${x.atoms.map(a => esc(atomLabel(a))).join(' – ')}; ${x.moves} atoms turn"><span>${esc(x.name)}</span><input type="range" min="-180" max="180" step="1" value="${Math.round(x.value)}" data-k="${k}" aria-label="${esc(x.name)}"><output>${num(x.value, 0)}°</output></label>`).join('');
    el.querySelectorAll('input[type=range]').forEach(inp => {
      const x = t.torsions[+inp.dataset.k], outEl = inp.nextElementSibling;
      const send = final => { outEl.textContent = `${inp.value}°`; handSend('torsion_set', {residue: r, name: x.name, angle: +inp.value}, `${resName(r)} ${x.name} by hand`, final, `t:${r}:${x.name}`); };
      inp.oninput = () => send(false); inp.onchange = () => send(true);
    });
  };
  // the view saved as a PNG (modelview snapshot: the 3D frame and its labels as drawn)
  Q('#mzimg').onclick = () => {
    if (!ov.snapshotPng) { msg('This view cannot be saved as an image', true); return; }
    const t = new Date(), pad = n => String(n).padStart(2, '0');
    const name = `${String(job).slice(0, 3)}_view_${t.getFullYear()}${pad(t.getMonth() + 1)}${pad(t.getDate())}_${pad(t.getHours())}${pad(t.getMinutes())}${pad(t.getSeconds())}.png`;
    // (encoded at once - modelview snapshotPng: toBlob's encoding waited behind the frames the page kept drawing)
    let im;
    try { im = ov.snapshotPng(); } catch (e) { msg('The image could not be made: ' + e.message, true); return; }
    if (!im.width || !im.height) { msg('The image could not be made (the view has not drawn yet)', true); return; }
    const a = document.createElement('a'); a.href = URL.createObjectURL(im.blob); a.download = name; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
    msg(`Saved the view as ${name} (${im.width} × ${im.height} px)`);
  };
  Q('#mzt-tor').onclick = () => { const r = one(); if (r >= 0) torsionPanel(r, true).catch(e => msg(`Torsions: ${e.message}`, true)); };
  // ------------------------------------------------------------------ alternate conformers: split A / B, swap (ops alt_split / alt_swap)
  let altG = null, altVer = 0, altSeq = 0;           // the chosen residue's conformers kept aside, drawn violet ({r, xyz, pairs})
  const altLoad = async r => {
    const seq = ++altSeq;                              // (only the newest request's answer is shown)
    if (r == null || r < 0 || !info) { if (altG) { altG = null; altVer++; } Q('#mzaltn').textContent = ''; return; }
    let o_; try { o_ = await call('alternates', {residue: r}); } catch (e) { return; }
    if (seq !== altSeq) return;
    const A = o_.alternates || [], g = o_.ghost || {};
    Q('#mzaltn').textContent = A.length > 1 ? A.map(a => `${a.label}${a.edited ? '*' : ''} ${num(a.occupancy, 2)}`).join(' · ') : '';
    Q('#mzaltn').title = A.length > 1 ? 'the conformers (* the one edited) and their occupancies' : '';
    if (!(g.xyz && g.xyz.length)) { if (altG) { altG = null; altVer++; } return; }
    const xyz = g.xyz.slice(), pairs = (g.bonds || []).flat();
    const cb = (g.names || []).indexOf('CB');
    if (g.ca && cb >= 0) { pairs.push(xyz.length / 3, cb); xyz.push(...g.ca); }
    altG = {r, xyz: Float32Array.from(xyz), pairs: Int32Array.from(pairs)}; altVer++;
  };
  const altDo = (op, label, body) => run(label, async () => {
    const r = one(); if (r < 0) return;
    await closeOpen();
    const out = await call(op, Object.assign({residue: r}, body || {}));
    if (out.atoms && out.xyz) ov.moveAtoms(out.atoms, out.xyz, {ribbon: true});
    hist.push({what: out.what || label, res: [r]}); state(out.state || out); drawHist();
    const tail = afterEdit(out);
    await altLoad(r);
    msg(`${resName(r)}: ${out.what || label}${tail} · Undo (Ctrl+Z) takes it back`); stats();
  });
  Q('#mzt-alts').onclick = () => altDo('alt_split', 'Split A / B', {occupancy: 0.5});
  Q('#mzt-altw').onclick = () => altDo('alt_swap', 'Swap A / B');
  Q('#mzt-altm').onclick = () => altDo('alt_merge', 'Merge conformers');
  const setMove = v => { moveOn = v; Q('#mzt-mov').classList.toggle('on', v); Q('#mzt-mov').setAttribute('aria-pressed', v);
    if (v) { if (tugOn) setTug(false); msg('Move mode: drag an atom to shift its zone (the strip\'s range, else the sphere around it), Shift-drag turns it · Enter keeps it · Shift+U again to stop'); open().catch(() => {}); }
    else msg('Move mode off'); };
  Q('#mzt-mov').onclick = () => setMove(!moveOn);
  const moveBody = (m, x, y, final) => {
    const p = ov.unproject(x, y, m.depth); if (!p) return;
    handSend('move_zone', Object.assign({from: m.from, to: p, mode: m.turn ? 'turn' : 'shift'}, m.zone), m.turn ? 'Turned by hand' : 'Moved by hand', final, `m:${m.n}`);
  };
  // flexible fit (modelflex.py): a live refinement that starts on the blurred map levels; the strip's range, the zone or the chain
  const flexFit = scope => run('Flexible fit', async () => {
    const t = target(); if (!t) { msg('Choose a residue (or Shift-click a range in the strip) first', true); return; }
    await closeOpen();
    const out = await call('flex_start', Object.assign({scope: scope === 'chain' ? 'chain' : (range.length ? 'residues' : 'sphere'), diameter_a: diameter(), weight: weight(),
      rotamers: Q('#mzrot').checked}, t));
    beginLive(out, scope === 'chain' ? 'Flexible fit (chain)' : 'Flexible fit');
    msg(`Flexible fit: ${out.residues.length} residues, map levels ${(out.stages || []).map(r => num(r, 1)).join(' → ')} Å · Ctrl-drag an atom to pull it · Enter accepts, Esc rejects`);
  });
  const anneal = () => run('Anneal', async () => {
    const t = target(); if (!t) { msg('Choose a residue first', true); return; }
    await closeOpen();
    msg('Annealing…');
    const out = await call('anneal', Object.assign({diameter_a: diameter(), weight: weight(), rotamers: Q('#mzrot').checked, adp: Q('#mzb').checked,
      steps: +Q('#mzst').value, temperature: +Q('#mzt').value}, t));
    showProposal(out, 'Anneal zone');
  });
  // ------------------------------------------------------------------ the numbers: the whole model and the zone, the change since the job
  const SROWS = [['cc_mask', 'CC mask', 3, 1, 'correlation in the model mask, using Celeris model-map synthesis'], ['q', 'Q-score', 3, 1, 'mean Q of the atoms'],
    ['rama_favoured_pct', 'Rama favoured %', 1, 1, 'Top8000 favoured share'], ['rama_outliers', 'Rama outliers', 0, -1, 'Ramachandran outliers'],
    ['rotamer_outliers', 'Rotamer outliers', 0, -1, 'side chains outside the rotamer library'], ['clash_score', 'Clashscore', 1, -1, 'MolProbity\'s all-atom clashscore: hydrogens placed as Reduce places them, atom pairs overlapping by 0.4 Å or more (Probe\'s rules), per 1000 atoms; kept up to date residue by residue after each edit'],
    ['bond_rmsd', 'Bond rmsd (Å)', 4, -1, 'bond lengths against the restraints'], ['angle_rmsd', 'Angle rmsd (°)', 2, -1, 'bond angles against the restraints']];
  const zoneRes = () => live ? {residues: live.residues} : pending ? {residues: pending.residues} : range.length ? {residues: range}
    : c.selected() >= 0 ? {residues: [c.selected()], diameter_a: diameter()} : null;
  const drawStats = S => {
    const m = S.model || {}, ch = S.change || {}, z = S.zone;
    Q('#mzstt').classList.toggle('mzchecking', !!S.checking || (checks && checks.pending));
    const cell = (v, d) => num(v, d);
    const dcell = (dv, d, dir) => dv == null ? '' : Math.abs(dv) < 10 ** -d / 2 ? '0' : `<span class="${dv * dir > 0 ? 'better' : 'worse'}">${dv > 0 ? '+' : '−'}${Math.abs(dv).toFixed(d)}</span>`;
    Q('#mzstt').innerHTML = `<table><thead><tr><th></th><th title="the whole model now">model</th><th title="now minus the job's model">change</th><th title="${z ? `${z.residues} residues, ${z.atoms} atoms: the running zone, else the sphere around the chosen residue` : 'choose a residue'}">zone</th></tr></thead><tbody>${
      SROWS.map(([k, l, d, dir, h]) => `<tr title="${esc(h)}"><td>${l}</td><td>${cell(m[k], d)}</td><td>${dcell(ch[k], d, dir)}</td><td>${z ? cell(z[k], d) : ''}</td></tr>`).join('')}</tbody></table>`;
    Q('#mzsth').textContent = S.checking || (checks && checks.pending) ? 'checking…' : `${num(S.seconds, 2)} s${z ? ` · zone ${z.residues} residues` : ''} · in the job's map`;
    Q('#mzsth').title = 'CC mask and Q are measured in the job\'s own map, whichever map is shown or refined against';
  };
  const stats = () => {                              // after an edit, on a new zone: the worker's live numbers (~0.03 s after the first)
    clearTimeout(statsT);
    statsT = setTimeout(async () => {
      if (!info) return;
      const seq = ++statsSeq;
      try { const out = await call('stats', Object.assign({wait: false}, zoneRes() || {}));
        if (seq === statsSeq) { drawStats(out.stats);   // (while an edit's re-check runs the page's other numbers wait for it: one change per edit)
          if (c.onStats && !(out.stats && out.stats.checking) && !(checks && checks.pending)) c.onStats(out.stats, info ? info.edits || 0 : 0);
          if (out.stats && (out.stats.cc_pending || out.stats.checking)) statsT = setTimeout(() => { if (seq === statsSeq) stats(); }, out.stats.cc_pending ? 3000 : 1000); } }   // (CC_mask or a re-check still being made)
      catch (e) { if (seq === statsSeq) Q('#mzstt').innerHTML = `<span class="muted" style="font-size:12px">${esc(e.message)}</span>`; }
    }, 200);
  };
  // ------------------------------------------------------------------ versions
  const drawVersions = () => {
    Q('#mzvn').textContent = vlist.length ? String(vlist.length) : '';
    Q('#mzvers').innerHTML = vlist.length ? vlist.slice().reverse().map(v => { const S = v.stats || {};
      const g = ghostsOn.get('v' + v.id), col = (g && g.color) || vcolour(v);
      return `<div data-vrow="${v.id}"><b>${esc(v.name)}</b><button type="button" data-v="${v.id}" ${v.ca_only ? 'disabled title="C-alphas only: the editor\'s restraints need a backbone - show it beside the working model, or restore the built or refined model of the same build"' : 'title="the model of this version back as the working model (one edit: Undo returns)"'}>Restore</button>
        <i>${new Date(v.time * 1000).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'})} · ${v.stage ? '' : `${v.edits} edits · `}${v.atoms} atoms${S.cc_mask != null ? ` · CC ${num(S.cc_mask, 3)}` : ''}${S.q != null ? ` · Q ${num(S.q, 3)}` : ''}${S.clash_score != null ? ` · clash ${num(S.clash_score, 1)}` : ''}</i>
        <span class="vs"><label title="this version drawn beside the working model, in its colour"><input type="checkbox" data-vshow="${v.id}" ${g ? 'checked' : ''}>Show</label><input type="color" data-vcol="${v.id}" value="${col}" title="its colour">${v.stage ? `<span class="stru" title="${esc(v.mode === 'sequence-free' ? 'built by Structor without a sequence: residue names are the network\'s guesses' : 'built by Structor from the map')}">Structor${v.mode === 'sequence-free' ? ' · names guessed' : ''}</span>` : ''}</span></div>`; }).join('')
      : '<span class="muted" style="padding:4px 8px">none yet: every accepted edit is kept anyway</span>';
    Q('#mzvers').querySelectorAll('[data-v]').forEach(b => b.onclick = () => restoreVersion(+b.dataset.v));
    Q('#mzvers').querySelectorAll('[data-vshow]').forEach(b => b.onchange = () => showVersion(+b.dataset.vshow, b.checked).catch(e => msg(e.message, true)));
    Q('#mzvers').querySelectorAll('[data-vcol]').forEach(b => b.oninput = () => { const k = 'v' + b.dataset.vcol, g = ghostsOn.get(k);
      vcols[b.dataset.vcol] = b.value; if (g) { g.color = b.value; envKey = ''; env(); } });
  };
  const versions = async () => { try { vlist = (await call('versions')).versions || []; drawVersions(); } catch (e) { /* the list stays */ } };
  // versions (and other models: Structor's stages as they are written) drawn beside the working model, whole, each in its
  // colour: key -> {xyz, pairs, color, alpha}; a version's key is 'v' + its id
  const ghostsOn = new Map(), vcols = {};
  const VPAL = ['#f5c242', '#c792ea', '#7ee08a', '#ff8a65', '#4fc3f7', '#f06292'];
  const vcolour = v => vcols[v.id] || v.colour || VPAL[(v.id - 1) % VPAL.length];
  const setGhost = (key, g) => { if (g && g.xyz) ghostsOn.set(key, {xyz: Float32Array.from(g.xyz), pairs: Int32Array.from(g.pairs || []), color: g.color || '#f5c242', alpha: g.alpha || 0.8});
    else ghostsOn.delete(key); envKey = ''; env(); };
  const showVersion = async (id, on) => {
    if (!on) { setGhost('v' + id, null); drawVersions(); return; }
    const v = vlist.find(x => x.id === id) || {id};
    const out = await call('version_ghost', {id});
    setGhost('v' + id, Object.assign({}, out.ghost, {color: vcolour(v)})); drawVersions();
  };
  const saveVersion = () => run('Save version', async () => {
    const name = window.prompt('Name of the version:', `version ${vlist.length + 1}`); if (name === null) return;
    const out = await call('save_version', {name: name.trim()});
    vlist = out.versions || vlist; drawVersions();
    Q('#mzvmsg').textContent = `saved ${out.version.name}`; msg(`Version "${out.version.name}" saved (${out.version.edits} edits)`);
  });
  const restoreVersion = (id, ask = true) => run('Restore', async () => {
    const v = vlist.find(x => x.id === id);
    if (ask && !window.confirm(`Go back to "${v ? v.name : id}"? (Undo returns to the model as it is now.)`)) return;
    const out = await call('restore_version', {id});
    traceOf(out);
    vlist = out.versions || vlist; drawVersions();
    hist.push({what: `restore ${v ? v.name : id}`, res: []}); state(out.state || out); drawHist();
    if (out.checking) { markChecking(true); followCheck(out.checking); }    // (the list made again on the worker's thread)
    else if (out.problems) setProblems(out.problems.items, out.problems.counts);
    msg(`Restored "${out.restored.name}": Undo (Ctrl+Z) goes back`); stats();
  });
  // ------------------------------------------------------------------ building: atoms added, removed, renamed
  let lastFrag = null;                                // (Fragment's last placement: "the other way" places it again)
  let lastSearch = null;                              // (the last building tool's search numbers: Ligand's pose line)
  let refGhost = null;                                // (the Reference model, superposed: op reference_ghost)
  const build = (op, label, body = {}, needRes = true) => run(label, async () => {
    let r = -1;
    if (needRes) { r = one(); if (r < 0) return; }
    await closeOpen();
    msg(`${label}…`);
    const out = await call(op, Object.assign(needRes ? {residue: r} : {}, {weight: weight()}, body));
    lastSearch = out.search || null;
    traceOf(out);
    const kinds = out.what || '';
    c.show({waters: /water/.test(kinds), ligands: /add (NAG|NDG|BMA|MAN|GAL|GLA|FUC|FUL|SIA|SLB|XYP|XYS|NGA|A2G|BGC|GLC|MG|NA|CA|ZN|CL)\b|glycan/.test(kinds)});
    if (out.live) { beginLive(out, out.what || label); }
    else {
      if (op === 'delete_residues' || op === 'delete_residue') { range = []; ov.editResidues([]); }   // (indices moved: the range is gone)
      hist.push({what: out.what || label, res: []}); state(out.state || out); drawHist();
      afterEdit(out); msg(`${out.what || label} (${num(out.seconds, 2)} s) · Undo (Ctrl+Z) takes it back`); stats();
    }
    if (out.side_chains) { const S_ = out.side_chains.summary || {};
      Q('#mzlog').textContent = `${out.what}: ${S_.built} of ${S_.candidates} truncated residues built, ${S_.kept_truncated} kept truncated (${Object.entries(S_.reasons || {}).map(([k, v]) => `${k} ${v}`).join(', ') || '–'}); residue Q ${num(S_.q_before, 2)} → ${num(S_.q_after, 2)}.`; }
    else if (out.sugar || out.built) { sugarLog(out); if (out.residue != null) c.go(out.residue); glycanLine(out.residue); }
    else if (out.search && out.search.copies) { const sr = out.search;
      Q('#mzlog').textContent = `${out.what}: new chain${sr.copies.length > 1 ? 's' : ''} ${sr.copies.join(', ')}${sr.skipped ? ` (${sr.skipped} cop${sr.skipped > 1 ? 'ies' : 'y'} already there, left out)` : ''}; about (${sr.centre_a.map(v => num(v, 1)).join(', ')}) Å.`; }
    else if (out.search && out.search.direction_margin !== undefined) {
      const sr = out.search; lastFrag = {point: body.point, n: body.n, kind: body.kind};
      Q('#mzlog').innerHTML = `${esc(out.what)}: ${sr.poses} poses, map score ${num(sr.score, 2)}, the other chain direction ${num(sr.other_direction, 2)}${sr.direction_sure ? '' : ' - <b>direction uncertain</b> (the two score close): look at the carbonyls and side chains; <a href="#" id="mzst-other">place it the other way</a>'}.`;
      const oa = Q('#mzst-other'); if (oa) oa.onclick = async e => { e.preventDefault(); if (!lastFrag) return; const f = lastFrag;
        if (live || pending || stale) await rejectNow(true);            // (this placement taken back first)
        build('place_fragment', `Place ${f.kind} (other direction)`, {point: f.point, vox: true, n: f.n, kind: f.kind, other: true}, false); };
    }
    else if (out.search) Q('#mzlog').textContent = `${out.what}: ${out.search.poses} poses searched (density ${num(out.search.density, 2)}${out.search.rama !== undefined ? `, Ramachandran ${num(out.search.rama, 2)}` : ''}, clash ${num(out.search.clash, 2)}) in ${num(out.seconds_build, 2)} s; restraints rebuilt in ${num(out.seconds_topology, 2)} s.`;
    if (out.typed) { const t = out.typed, why = t.by_sequence ? `${t.type} from the sequence (${t.why})` : `ALA: ${t.why}`;   // (Add residue)
      Q('#mzlog').textContent += ` ${why}.`; msg(`Added ${why} · Enter accepts, Esc rejects`, !t.by_sequence); }
    return out;
  });
  // ------------------------------------------------------------------ glycans: the tree at the chosen residue, walked and followed
  const GLY_RES = /\b(ASN|SER|THR|NAG|NDG|BMA|MAN|GAL|GLA|FUC|FUL|SIA|SLB|XYP|XYS|NGA|A2G|BGC|GLC)$/;
  const sugarLog = out => {
    const cand = (out.candidates || []).slice(0, 6).map(x => `${x.link} on ${resName(x.parent)} ${x.atom} ${num(x.density, 2)}${x.supported === false ? ' ✗' : ''}`).join(', ');
    Q('#mzlog').textContent = out.built
      ? `${out.what}: mean density ${num(out.search.density, 2)}; ${out.built.map(b => `${b.link} ${num(b.density, 2)}`).join(', ')}.${out.stopped ? ` Stopped: ${out.stopped}.` : ''}`
      : `${out.what}: density ${num(out.search.density, 2)}${out.support != null ? ` (needs ${num(out.support, 2)})` : ''}, clash ${num(out.search.clash, 2)}, ${out.search.poses} poses in ${num(out.seconds_build, 2)} s${cand ? `; fitted: ${cand}` : ''}${out.trees ? `; tree ${out.trees.join(' / ')}` : ''}.`;
  };
  const glycanLine = async r => {
    const el = Q('#mzglyc'); if (!el) return;
    if (r == null || r < 0 || !GLY_RES.test(resName(r).trim())) { el.textContent = ''; return; }
    try {
      const g = await call('glycan', {residue: r, tree: Q('#mzb-tree').value});
      if (!g.glycan) { el.textContent = ''; return; }
      const parts = g.glycan.map(x => `${x.residue === r ? '<b>' : ''}${'· '.repeat(Math.min(x.depth, 6))}${esc(x.name)}${x.link ? ` ${esc(x.link.replace('alpha', 'α').replace('beta', 'β'))}` : ''}${x.node ? ` [${esc(x.node)}]` : ''}${x.residue === r ? '</b>' : ''}`);
      const nx = (g.expected || []).slice(0, 5).map(x => esc(x.link)).join(', ');
      el.innerHTML = `${g.glycan.length > 1 ? `Glycan: ${parts.join(' ')}` : `${esc(resName(r))}: no sugar yet`}`
        + `${g.trees && g.trees.length ? ` · tree ${esc(g.trees.join(' / '))}` : ''}${nx ? ` · next: ${nx}` : g.glycan.length > 1 ? ' · the tree is complete' : ''}`;
    } catch (e) { el.textContent = ''; }
  };
  // ------------------------------------------------------------------ disulfides: the chosen cysteine's partners, Form / Break
  let ssInfo = null;
  const ssLine = async r => {
    const el = Q('#mzssl'), sel = Q('#mzb-ssp'); if (!el || !sel) return;
    if (r == null || r < 0 || !/^CYS\b|\bCYS$/.test(resName(r).trim().split(/\s+/).pop())) {
      ssInfo = null; el.textContent = ''; sel.innerHTML = '<option value="">choose a cysteine</option>'; return; }
    try {
      const S = ssInfo = await call('ss_partners', {residue: r});
      const opt = e => `<option value="${e.r}"${e.ok && !e.bonded_to ? '' : e.bonded ? '' : ' disabled'}>${esc(e.name)} · SG-SG ${num(e.sg, 2)} Å${e.bonded ? ' · bonded' : e.bonded_to ? ` · bonded to ${esc(e.bonded_to)}` : e.ok ? ` · can close${e.density ? ` · map ${num(e.density[1], 1)}σ` : ''}` : ' · cannot close'}</option>`;
      sel.innerHTML = S.partners.length ? S.partners.map(opt).join('') : '<option value="">no cysteine within 7 Å</option>';
      const first = S.partners.find(e => e.ok && !e.bonded_to); if (first && !S.bonded) sel.value = String(first.r);
      el.textContent = S.bonded ? `${S.name}: bonded to ${S.bonded} (Break: Shift+X)` : first ? `${S.name}: free; ${first.name} can close a disulfide (SG-SG now ${num(first.sg, 2)} Å; Form: Shift+S)`
        : `${S.name}: free; no cysteine within reach` + (S.partners[0] && S.partners[0].why ? ` (${S.partners[0].name}: ${S.partners[0].why})` : '');
    } catch (e) { ssInfo = null; el.textContent = ''; }
  };
  const ssForm = () => { const v = (Q('#mzb-ssp') || {}).value || '', r = one(); if (r < 0) return;
    build('ss_form', 'Form disulfide', ssInfo && ssInfo.residue === r && v !== '' ? {partner: +v} : {}); };
  const ssBreak = () => build('ss_break', 'Break disulfide');
  Q('#mzb-ssf').onclick = ssForm;
  Q('#mzb-ssb').onclick = ssBreak;
  const glycanWalk = way => run({parent: 'Parent sugar', child: 'Child sugar', next: 'Next branch'}[way], async () => {
    const r = one(); if (r < 0) return;
    const out = await call('glycan_nav', {residue: r, way, tree: Q('#mzb-tree').value});
    c.go(out.residue);
    glycanLine(out.residue);
    msg(`${resName(out.residue)} (${way === 'next' ? 'next branch' : way}) · l: Next sugar from here`);
  });
  // a result panel's header (Find waters 'w', Blobs 'b'): ▾ / ▸ hides its body (sliders, lists) leaving the one-line
  // summary and ◀ ▶ (kept per panel in localStorage), ✕ closes it - the list and its rings gone until the next Find
  const PANEL = {};
  try { Object.assign(PANEL, JSON.parse(localStorage.getItem('celeris.mzpanels') || '{}')); } catch (e) { /* storage off */ }
  // (✕ next to ▾: the side panel can be wider than the window, a button at the line's end out of sight)
  const panelHead = (id, mid = '') => `<div class="mz-ph"><button type="button" class="mz-pc" data-pc="${id}" title="hide / show the list (the summary and ◀ ▶ stay)"></button><button type="button" class="mz-px" data-px="${id}" aria-label="close" title="close: the list and its marks gone until the next Find">✕</button><span class="mz-ps"></span>${mid}</div>`;
  const panelShow = (el, id) => { const b = el.querySelector('.mz-pb'), t = el.querySelector('[data-pc]'); if (b) b.hidden = !!PANEL[id];
    if (t) { t.textContent = PANEL[id] ? '▸' : '▾'; t.setAttribute('aria-expanded', String(!PANEL[id])); } };
  const panelWire = (el, id, close) => {
    el.querySelector('[data-pc]').onclick = () => { PANEL[id] = !PANEL[id]; try { localStorage.setItem('celeris.mzpanels', JSON.stringify(PANEL)); } catch (e) { /* storage off */ } panelShow(el, id); };
    el.querySelector('[data-px]').onclick = close;
    panelShow(el, id);
  };
  // Find waters: every candidate site (map peak near an N / O) with its numbers; the sliders choose which are shown (blue
  // rings, faded with depth like the atoms) and listed; a list item goes there, Add puts in the shown ones (one edit)
  const WF0 = {sigma: 1.0, dmin: 2.4, dmax: 3.4, hb: 1, carbon: 3.0, spacing: 2.5};
  let WF = Object.assign({}, WF0);
  try { Object.assign(WF, JSON.parse(localStorage.getItem('celeris.mzwf') || '{}')); } catch (e) { /* storage off */ }
  const WSL = [['sigma', 'Density ≥', 'σ', 0.5, 6, 0.1, 'the map at the site, in the map\'s rmsd around the model'],
               ['dmin', 'H-bond ≥', 'Å', 2.2, 3.0, 0.05, 'the nearest N / O at least this far (nearer: a clash)'],
               ['dmax', 'H-bond ≤', 'Å', 2.8, 4.0, 0.05, 'the nearest N / O at most this far (a hydrogen bond reaches about 3.2-3.5 Å)'],
               ['hb', 'Partners ≥', '', 0, 4, 1, 'N / O atoms (protein, ligands, waters) within the H-bond distances: a well-placed water has 2-4'],
               ['carbon', 'Carbon ≥', 'Å', 2.6, 3.8, 0.05, 'no carbon nearer than this'],
               ['spacing', 'Apart ≥', 'Å', 2.0, 3.2, 0.05, 'sites at least this far from each other (higher first)']];
  // (the sliders are made once while the panel is open: drawing the lists never replaces the one being dragged)
  const siteFilter = () => window.CelerisModelGeom.waterSites((wSites && wSites.sites) || [], WF, (wSites && wSites.placed) || []);
  const wfText = k => { const u = WSL.find(w => w[0] === k)[2]; return k === 'hb' ? String(WF[k]) : num(WF[k], 2) + (u ? ' ' + u : ''); };
  const drawSites = () => {
    const el = Q('#mzwsite'); if (!el) return;
    if (!wSites && !wChk) { el.innerHTML = ''; el._on = false; waters = null; wBad = []; return; }
    if (!el._on) {
      el._on = true;
      const sl = WSL.map(([k, lab, unit, lo, hi, st_, t]) => `<label class="mz-wsl" title="${esc(t)}">${lab} <input type="range" data-wf="${k}" min="${lo}" max="${hi}" step="${st_}" value="${WF[k]}" aria-label="${esc(lab)}"><span data-wv="${k}">${wfText(k)}</span></label>`).join('');
      el.innerHTML = `${panelHead('w', '<button type="button" id="mzwprev" aria-label="previous site">◀</button><button type="button" id="mzwnext" aria-label="next site">▶</button>')}<div class="mz-pb">
        <div class="mz-wsls">${sl}<button type="button" id="mzwreset" title="the sliders back to their defaults">Defaults</button></div>
        <div class="mz-wc"><span class="mz-wn"></span>
          <button type="button" id="mzwall" title="every site the sliders pass added as a water in one edit (one Undo takes them all back); the list stays, without them">Add all</button>
          <button type="button" id="mzwund" hidden title="the sites dismissed as not a water (kept with this editing session, also for the next Find) listed again">Bring back</button></div>
        <ul class="mz-wl mz-wsl-c"></ul>
        <div class="mz-wpc"><span class="mz-wpn"></span> <button type="button" id="mzwrm" title="every listed water (those that break a slider's rule) removed in one edit (one Undo takes them all back)">Remove all</button></div>
        <ul class="mz-wl mz-wpl"></ul></div>`;
      let t = 0;
      el.querySelectorAll('[data-wf]').forEach(inp => inp.oninput = () => {
        const k = inp.dataset.wf; WF[k] = +inp.value; try { localStorage.setItem('celeris.mzwf', JSON.stringify(WF)); } catch (e) { /* storage off */ }
        el.querySelector(`[data-wv="${k}"]`).textContent = wfText(k);
        if (!t) t = requestAnimationFrame(() => { t = 0; drawSiteList(); });       // (one list per frame while dragging)
      });
      Q('#mzwreset').onclick = () => { WF = Object.assign({}, WF0); try { localStorage.removeItem('celeris.mzwf'); } catch (e) { /* storage off */ }
        el.querySelectorAll('[data-wf]').forEach(inp => { inp.value = WF[inp.dataset.wf]; el.querySelector(`[data-wv="${inp.dataset.wf}"]`).textContent = wfText(inp.dataset.wf); });
        drawSiteList(); };
      Q('#mzwnext').onclick = () => wShown.length ? goSite(wK >= 0 ? wK + 1 : Math.max(wResume, 0)) : goPlaced(wPK + 1);
      Q('#mzwprev').onclick = () => wShown.length ? goSite(wK >= 0 ? wK - 1 : wResume - 1) : goPlaced(wPK - 1);
      panelWire(el, 'w', () => { wSites = null; wChk = null; wK = wPK = -1; drawSites(); sync(); msg('Find waters closed: Find or Check placed shows it again'); });
      Q('#mzwall').onclick = addWaters; Q('#mzwrm').onclick = () => removeWaters(wBad.slice()); Q('#mzwund').onclick = () => notWater([]);
    }
    drawSiteList();
  };
  // the count, the list and the rings of the sites the sliders pass (the chosen one kept chosen when it still passes)
  const drawSiteList = () => {
    const el = Q('#mzwsite'); if (!el || !el._on) return;
    drawPlaced(el);
    el.querySelector('.mz-wc').hidden = !wSites;
    const ul = el.querySelector('.mz-wsl-c');
    if (!wSites) { wShown = []; waters = null; wK = -1; ul.innerHTML = ''; wSummary(el); sync(); return; }
    const cur = wK >= 0 ? wShown[wK] : null;
    // (the density slider reaches the strongest site: next to a model built automatically, unbuilt protein density gives
    //  candidates far above 6 rmsd, and a slider ending at 6 could not tell them apart)
    const sg = el.querySelector('input[data-wf="sigma"]'), hmax = Math.max(6, ...wSites.sites.map(s_ => Math.ceil(s_.height || 0)));
    if (sg && +sg.max !== hmax) { sg.max = String(hmax); sg.value = String(WF.sigma); }
    wShown = siteFilter();
    waters = {points: wShown.map(s_ => s_.point), xyz: wShown.flatMap(s_ => s_.xyz)};
    wK = cur ? wShown.findIndex(s_ => s_.point === cur.point) : -1;
    const np = (wSites.placed || []).length;
    el.querySelector('.mz-wn').innerHTML = `<b>${wShown.length}</b> of ${wSites.sites.length} candidate sites ≥ ${wSites.level} σ shown${np ? ` · ${np} added` : ''}`;
    Q('#mzwall').textContent = `Add all ${wShown.length}`;
    ul.innerHTML = `${wShown.slice(0, 200).map((s_, k) => `<li class="${k === wK ? 'on' : ''}"><a href="#" data-ws="${k}">${k + 1}. ${num(s_.height, 1)} σ</a> <span class="muted">${s_.hbonds} H-bond${s_.hbonds === 1 ? '' : 's'} · ${num(s_.d_polar, 2)} Å to ${esc(s_.partner)}${s_.d_carbon < 3.2 ? ` · C ${num(s_.d_carbon, 1)} Å` : ''}</span> <a href="#" data-wa="${k}" title="add this one water (one edit); the list stays, without it">add</a> <a href="#" data-wx="${k}" title="not a water (a residue, a glycan, a ligand): the site leaves the list and Add all, also for the next Find in this editing session">not water</a></li>`).join('')}${wShown.length > 200 ? `<li class="muted">and ${wShown.length - 200} more (raise the sliders)</li>` : ''}`;
    ul.querySelectorAll('[data-ws]').forEach(a => a.onclick = e => { e.preventDefault(); goSite(+a.dataset.ws); });
    ul.querySelectorAll('[data-wx]').forEach(a => a.onclick = e => { e.preventDefault(); const s_ = wShown[+a.dataset.wx]; if (s_) notWater([s_]); });
    const nd = wSites.sites.filter(s_ => s_.not_water).length, und = Q('#mzwund');
    und.hidden = !nd; und.textContent = `Bring back ${nd} dismissed`;
    ul.querySelectorAll('[data-wa]').forEach(a => a.onclick = e => { e.preventDefault(); const k = +a.dataset.wa, s_ = wShown[k]; if (!s_) return;
      const was = wSites, next = k === wK ? k : -1;
      build('add_waters', 'Add a water', {points: [s_.point], vox: false}, false).then(ok => { if (ok !== null && wSites === was) placed([s_.point], next); }); });
    wSummary(el); sync();
  };
  const wSummary = el => { el.querySelector('.mz-ps').textContent = [wSites ? `${wShown.length} water site${wShown.length === 1 ? '' : 's'}` : '',
    wChk ? `${wBad.length} placed fail` : ''].filter(Boolean).join(' · '); };
  // not a water: the sites dismissed on the server (op not_water: kept with the session, the next Find marks them); [] = all back
  const notWater = S => run('Not a water', async () => {
    const was = wSites, k = S.length ? wShown.indexOf(S[0]) : -1;
    await call('not_water', S.length ? {points: S.map(s_ => s_.point)} : {clear: true});
    if (wSites !== was) return;
    for (const s_ of wSites.sites) if (!S.length || S.some(x => x.point === s_.point)) s_.not_water = S.length > 0;
    if (k === wK) wK = -1;
    drawSiteList();
    msg(S.length ? `Dismissed as not a water (${wShown.length} sites left) · Bring back lists it again` : `Dismissed sites listed again: ${wShown.length} sites`);
  });
  // waters added from the list: their sites leave it (and the candidates they now clash with or crowd: siteFilter), the
  // panel and the sliders stay; the chosen site added -> the one that takes its place in the list is chosen and shown
  const placed = (pts, next, stay = false) => {
    const dd = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    wSites.placed = (wSites.placed || []).concat(pts);
    wSites.sites = wSites.sites.filter(s_ => !pts.some(p => p === s_.point || dd(p, s_.point) < SITE_TAKEN_A));
    if (next >= 0) wK = -1;
    drawSiteList();
    if (stay) wResume = next;
    else if (next >= 0 && wShown.length) goSite(Math.min(next, wShown.length - 1), 'Water added · ');
    if (wChk) recheck();                                // (the placed-waters list: new waters, indices moved)
  };
  // Check placed: the model's waters with a site's numbers (op check_waters numbers), fetched once per model version
  // (geomVer); the sliders' rules applied here (modelgeom.js waterBreaks), so a slider moves the list without a request
  const loadChk = async () => {
    const out = await call('check_waters', {level: WF.sigma, numbers: true});
    wChk = {waters: out.placed || [], ver: geomVer}; wPK = -1; drawSites();
    return out;
  };
  const recheck = () => run('Check placed waters', loadChk);
  const checkWaters = () => run('Check placed waters', async () => {
    await loadChk();
    msg(wChk.waters.length ? `${wBad.length} of ${wChk.waters.length} waters break a rule of the sliders (orange rings) · the list follows the sliders; a name goes there` : 'The model has no waters');
  });
  const wName = w => esc(String(w.key).replace(/:/g, ' '));
  const drawPlaced = el => {
    const box = el.querySelector('.mz-wpc'), ul = el.querySelector('.mz-wpl');
    box.hidden = !wChk;
    if (!wChk) { wBad = []; wPK = -1; ul.innerHTML = ''; return; }
    const cur = wPK >= 0 ? wBad[wPK] : null, n = wChk.waters.length;
    wBad = window.CelerisModelGeom.waterBreaks(wChk.waters, WF);
    wPK = cur ? wBad.findIndex(w => w.residue === cur.residue) : -1;
    box.querySelector('.mz-wpn').innerHTML = n ? `<b>${wBad.length}</b> of ${n} placed waters break a rule${wChk.ver !== geomVer ? ' <span class="muted">(the model changed since: Check placed again)</span>' : ''}` : 'The model has no waters';
    const rm = Q('#mzwrm'); rm.textContent = `Remove all ${wBad.length} that break a rule`; rm.hidden = !n;
    ul.innerHTML = `${wBad.slice(0, 200).map((w, k) => `<li class="${k === wPK ? 'on' : ''}"><a href="#" data-wp="${k}">${wName(w)}</a> <span class="muted">${esc(w.breaks.map(b => b.text).join(' · '))}</span> <a href="#" data-wd="${k}" title="delete this water (one edit)">delete</a></li>`).join('')}${wBad.length > 200 ? `<li class="muted">and ${wBad.length - 200} more</li>` : ''}`;
    ul.querySelectorAll('[data-wp]').forEach(a => a.onclick = e => { e.preventDefault(); goPlaced(+a.dataset.wp); });
    ul.querySelectorAll('[data-wd]').forEach(a => a.onclick = e => { e.preventDefault(); const w = wBad[+a.dataset.wd]; if (w) removeWaters([w]); });
  };
  const goPlaced = k => {
    if (!wBad.length) return;
    wPK = ((k % wBad.length) + wBad.length) % wBad.length;
    const w = wBad[wPK];
    if (ov.centreAt) ov.centreAt(w.xyz, {span_a: 12});
    drawSiteList();
    msg(`Water ${String(w.key).replace(/:/g, ' ')} (${wPK + 1} of ${wBad.length}): ${w.breaks.map(b => b.text).join(' · ')}`);
  };
  // waters from the list removed (op delete_residues, one edit); residue indices from an older model are not used
  const removeWaters = list => {
    if (!list.length || !wChk) return;
    if (wChk.ver !== geomVer) { recheck().then(() => msg('The model changed since the check: checked again, choose again', true)); return; }
    if (list.length > 50 && !confirm(`Remove ${list.length} waters?`)) return;
    build('delete_residues', list.length > 1 ? `Remove ${list.length} waters that break a rule` : `Delete water ${String(list[0].key).replace(/:/g, ' ')}`,
          {residues: list.map(w => w.residue)}, false).then(ok => { if (ok !== null) recheck(); });
  };
  const goSite = (k, pre = '') => {
    if (!wShown.length) return;
    wResume = -1;
    wK = ((k % wShown.length) + wShown.length) % wShown.length;
    const s_ = wShown[wK];
    if (ov.centreAt) ov.centreAt(s_.xyz, {span_a: 12});
    drawSiteList();
    msg(`${pre}Water site ${wK + 1} of ${wShown.length}: ${num(s_.height, 1)} σ, ${s_.hbonds} H-bond partner${s_.hbonds === 1 ? '' : 's'} (${(s_.partners || []).map(esc).join(', ') || '–'}), ${num(s_.d_polar, 2)} Å to ${s_.partner}`);
  };
  const findWaters = () => run('Find waters', async () => {
    const out = await call('find_waters', {level: Math.min(+Q('#mzb-lv').value || 1, WF.sigma)});
    wSites = out; wK = -1; drawSites(); sync();
    msg(wShown.length ? `${wShown.length} water sites shown of ${out.sites.length} candidates (blue rings) in ${num(out.seconds, 2)} s · the sliders choose, a list item goes there, Add puts the shown ones in` : `No water sites with these limits (${out.sites.length} candidates ≥ ${out.level} σ): lower the sliders or the level`);
  });
  const addWaters = () => { if (!waters || !waters.points.length) return; const pts = waters.points.slice(), was = wSites;
    if (pts.length > 50 && !confirm(`Add ${pts.length} waters?`)) return;
    build('add_waters', `Add ${pts.length} water${pts.length > 1 ? 's' : ''}`, {points: pts, vox: false}, false).then(ok => { if (ok !== null && wSites === was) placed(pts, -1); }); };
  // Go to blob (g): the Unexplained density analysis of the present model (op difference, cached per model version)
  let blobs = null, blobK = -1, blobVer = -1;
  const blobText = b => `${b.class}${b.reproducible ? ', both half maps' : b.reproducible === false ? ', not in both half maps' : ''} · z ${num(b.peak_z, 1)} · ${num(b.volume_a3, 0)} Å³${b.residues && b.residues.length ? ' · near ' + b.residues.slice(0, 3).join(', ') : ''}`;
  const drawBlobs = () => {
    const el = Q('#mzblob'); if (!el) return;
    if (!blobs) { el.innerHTML = ''; return; }
    const L = blobs.blobs || [];
    el.innerHTML = panelHead('b') + `<div class="mz-pb">` + (!L.length ? `<span class="muted">No unexplained density (${blobs.halves ? 'tested on the half maps' : 'no half maps: the solvent noise'}).</span>`
      : `<b>${blobs.n_blobs} blob${blobs.n_blobs > 1 ? 's' : ''}</b> <span class="muted">${blobs.counted} counted · ${blobs.halves ? 'half maps tested' : 'no half maps'} · ${num(blobs.seconds, 1)} s</span>
        <ul class="mz-wl">${L.slice(0, 30).map((b, k) => `<li class="${k === blobK ? 'on' : ''}"><a href="#" data-bk="${k}">#${b.id}</a> <span class="muted">${esc(blobText(b))}</span></li>`).join('')}</ul>`) + '</div>';
    el.querySelector('.mz-ps').textContent = L.length ? `${blobs.n_blobs} blob${blobs.n_blobs > 1 ? 's' : ''}${blobK >= 0 ? ` · #${L[blobK].id} (${blobK + 1} of ${L.length})` : ''}` : 'no blobs';
    panelWire(el, 'b', () => { blobs = null; blobK = -1; drawBlobs(); msg('Blob list closed: Find (g) lists them again'); });
    el.querySelectorAll('[data-bk]').forEach(a => a.onclick = e => { e.preventDefault(); goBlob(+a.dataset.bk); });
  };
  const goBlob = k => {
    const L = (blobs && blobs.blobs) || []; if (!L.length) return;
    blobK = ((k % L.length) + L.length) % L.length;
    const b = L[blobK];
    // a point in the blob (a hollow or curved blob's centroid lies beside it), framed to the blob's length
    const at = b.site_vox || b.centroid_vox;
    if (ov.centreAt && at) ov.centreAt(at, {span_a: Math.max(16, Math.min(120, 1.6 * ((b.axes_a || [0])[0] || 0)))});
    msg(`Blob ${blobK + 1} of ${L.length} (#${b.id}): ${blobText(b)} · g the next`);
    drawBlobs();
  };
  const findBlobs = (step = 0) => run('Difference map', async () => {
    if (blobs && blobVer === geomVer) { goBlob(blobK + (step || 1)); return; }
    msg('Difference map of the present model: the scale fit, the half maps, the blobs…');
    blobs = await call('difference', {}); blobVer = geomVer; blobK = -1;
    if (c.st && c.st._mapctl && c.st._mapctl.differenceChanged) c.st._mapctl.differenceChanged(blobs);
    if ((blobs.blobs || []).length) goBlob(0); else { drawBlobs(); msg('No unexplained density found'); }
  });
  Q('#mzbl-find').onclick = () => findBlobs(1);
  Q('#mzbl-next').onclick = () => blobs && blobVer === geomVer ? goBlob(blobK + 1) : findBlobs(1);
  Q('#mzbl-prev').onclick = () => blobs && blobVer === geomVer ? goBlob(blobK - 1) : findBlobs(-1);
  // Register (align and mutate): the scan of the range / chain; Apply shift retypes it by the best threading (one edit)
  let regScan = null;
  const scanRegister = () => run('Register scan', async () => {
    const list = (range || []).filter(r => r >= 0);
    let body;
    if (list.length >= 5) body = {residues: list};
    else { const r = one(); if (r < 0) return; body = {chain: chainOfTi(r)}; }
    const out = await call('register_scan', body);
    regScan = out;
    const top = Math.max(...out.shifts.map(x => x.score ?? -9)), bot = Math.min(...out.shifts.map(x => x.score ?? 9));
    const bar = x => x.score == null ? '' : `<i style="display:inline-block;height:8px;width:${Math.round(60 * (x.score - bot) / Math.max(1e-6, top - bot)) + 2}px;background:${x.shift === out.best ? 'var(--data)' : 'var(--ink3)'}"></i>`;
    Q('#mzreg').innerHTML = `<b>${esc(out.verdict)}</b> <span class="muted">(${out.residues.length} residues of chain ${esc(out.chain)}; z ${num(out.z, 1)}, margin ${num(out.margin, 2)})</span>
      <table class="mz-regt">${out.shifts.map(x => `<tr class="${x.shift === out.best ? 'on' : ''}"><td>${x.shift > 0 ? '+' : ''}${x.shift}</td><td>${x.score == null ? '–' : num(x.score, 2)}</td><td>${bar(x)}</td></tr>`).join('')}</table>`;
    Q('#mzrg-apply').disabled = !(out.best && ['shifted', 'possible'].includes(out.level));
    Q('#mzrg-apply').textContent = out.best ? `Apply shift ${out.best > 0 ? '+' : ''}${out.best}` : 'Apply shift';
  });
  Q('#mzrg-scan').onclick = scanRegister;
  Q('#mzrg-apply').onclick = () => {
    if (!regScan || !regScan.best) return;
    const rs = regScan.residues, sh = regScan.best; regScan = null; Q('#mzrg-apply').disabled = true;
    build('shift_register', `Register ${sh > 0 ? '+' : ''}${sh}`, {residues: rs, shift: sh}, false).then(() => {
      Q('#mzreg').innerHTML += '<div class="muted">Applied: refine the range now (choose it, then Refine) and scan again.</div>'; });
  };
  // Fragment / Sequence / Copy (modelstretch.py): an ideal helix or strand at the centre, threaded on the sequence, or
  // residues copied from a reference chain
  const seqKey = `celeris.mzseq.${job}`;
  try { const v = localStorage.getItem(seqKey); if (v) Q('#mzst-seq').value = v; } catch (e) { /* storage off */ }
  const seqOf = () => Q('#mzst-seq').value.split(/\n/).filter(l => !l.startsWith('>')).join('').replace(/[^A-Za-z]/g, '').toUpperCase();
  Q('#mzst-seq').onchange = () => { try { localStorage.setItem(seqKey, Q('#mzst-seq').value); } catch (e) { /* storage off */ } };
  Q('#mzst-place').onclick = () => {
    const v = ov.centreVox ? ov.centreVox() : null; if (!v) { msg('No view centre yet', true); return; }
    const n = +Q('#mzst-n').value || null, kind = Q('#mzst-kind').value;
    build('place_fragment', `Place ${kind}`, {point: v, vox: true, n, kind}, false);
  };
  let threadOut = null;
  Q('#mzst-thread').onclick = () => run('Thread', async () => {
    const seq = seqOf(); if (seq.length < 5) { msg('Give the sequence first (one-letter or FASTA)', true); return; }
    let rs = (range || []).filter(r => r >= 0);
    if (rs.length < 5) { const r = one(); if (r < 0) return; const ch = chainOfTi(r); rs = ((trace.residues || {}).key || []).map((k, i) => String(k).split(':')[0] === ch ? i : -1).filter(i => i >= 0); }
    const out = await call('thread', {residues: rs, sequence: seq}); threadOut = Object.assign(out, {sequence: seq});
    Q('#mzstl').innerHTML = `<b>${esc(out.verdict)}</b> <span class="muted">(${out.n} residues; z ${num(out.z, 1)}, margin ${num(out.margin, 2)})</span>
      <table class="mz-regt">${out.offsets.map(x => `<tr class="${x.offset === out.best ? 'on' : ''}"><td>${x.start}</td><td>${esc(x.segment)}</td><td>${num(x.score, 2)}</td></tr>`).join('')}</table>`;
    Q('#mzst-apply').disabled = out.level === 'none';
    Q('#mzst-apply').textContent = `Apply ${out.start}-${out.start + out.n - 1}`;
  });
  Q('#mzst-apply').onclick = () => {
    if (!threadOut) return; const t = threadOut; threadOut = null; Q('#mzst-apply').disabled = true;
    build('apply_thread', `Thread as ${t.start}-${t.start + t.n - 1}`, {residues: t.residues, sequence: t.sequence, offset: t.best}, false).then(() => {
      Q('#mzstl').innerHTML += '<div class="muted">Applied: refine the fragment with rotamers now (choose it, then Refine).</div>'; });
  };
  // Extend: op extend_step per residue (modelstretch.extend_step); Stop ends it between residues
  let extStop = false;
  Q('#mzst-stop').onclick = () => { extStop = true; Q('#mzst-stop').disabled = true; };
  Q('#mzst-ext').onclick = () => run('Extend', async () => {
    const seq = seqOf(); if (seq.length < 5) { msg('Give the chain\'s sequence first (the Sequence box: one-letter or FASTA)', true); return; }
    let r = one(); if (r < 0) return;
    await closeOpen();
    const N = Math.max(1, Math.min(60, +Q('#mzst-k').value || 10));
    extStop = false; Q('#mzst-stop').hidden = false; Q('#mzst-stop').disabled = false;
    let floor = null, built = 0, last = null;
    try {
      for (let k = 0; k < N && !extStop; k++) {
        msg(`Extend: residue ${k + 1} of ${N}${built ? ` (${built} built)` : ''}… · Stop ends it after this one`);
        const out = await call('extend_step', {residue: r, sequence: seq, floor});
        last = out; floor = out.floor;
        traceOf(out);
        if (!out.kept) break;
        built++; r = out.residue;
        hist.push({what: `extend: ${out.type} ${resName(r)}`, res: [r]}); state(out.state || out); drawHist();
        if (c.go) c.go(r);
      }
    } finally { Q('#mzst-stop').hidden = true; }
    if (last) { afterEdit(last); stats(); }
    const why = last && !last.kept && last.stopped ? ` · stopped: ${last.stopped}` : extStop ? ' · stopped' : '';
    Q('#mzstl').innerHTML = `<b>Extend: ${built} residue${built === 1 ? '' : 's'} built</b>${esc(why)}`;
    msg(`Extend: ${built} residue${built === 1 ? '' : 's'} built${why} · Ctrl+Z steps back`);
  });
  Q('#mzst-gap').onclick = () => run('Fill gap', async () => {
    const seq = seqOf(); if (seq.length < 5) { msg('Give the chain\'s sequence first (the Sequence box: one-letter or FASTA)', true); return; }
    const r = one(); if (r < 0) return;
    await closeOpen();
    msg('Fill gap: growing both ends towards each other, then closing the junction (a minute for a long gap)…');
    const out = await call('fill_gap', {residue: r, sequence: seq});
    traceOf(out);
    hist.push({what: `fill gap ${out.gap.chain} ${out.gap.first}-${out.gap.last}`, res: []}); state(out.state || out); drawHist(); stats(); versions();
    if (out.checking) { markChecking(true); followCheck(out.checking); }    // (its accepts' re-checks: the list near the gap)
    const g = out.gap, built = out.built_n + out.built_c;
    const txt = out.closed ? `filled and closed: ${built} of ${g.m} residues (${out.built_n} from the N side, ${out.built_c} from the C side), junction C-N ${num(out.c_n_a, 2)} Å`
      : out.remaining ? `${built} of ${g.m} built, ${out.remaining} left open (the density ends: ${esc(out.stopped.n || '–')} / ${esc(out.stopped.c || '–')})`
      : `${built} of ${g.m} built but the junction is not closed (C-N ${num(out.c_n_a, 2)} Å): Rebuild or refine it`;
    Q('#mzstl').innerHTML = `<b>Fill gap ${esc(g.chain)} ${g.first}-${g.last}:</b> ${txt}`;
    msg(`Fill gap: ${txt.replace(/<[^>]+>/g, '')} · Ctrl+Z steps back`);
  });
  // Build here (modelgrow.py): op grow_step per step - Structor on the unbuilt density at a chain end or the view's centre,
  // the chain continued step by step (the view follows each step); Stop ends it between steps. Missing parts: op
  // missing_parts lists the gaps / ends against the Sequence box, grow_preview shows an end's continuation as a ghost,
  // build_missing builds one part or all
  let growStop = false;
  Q('#mzgr-stop').onclick = () => { growStop = true; Q('#mzgr-stop').disabled = true; };
  const growOpts = () => ({radius: Math.max(8, Math.min(40, +Q('#mzgr-r').value || 18)), step: Math.max(1, Math.min(12, +Q('#mzgr-k').value || 5)),
    types: Q('#mzgr-t').value, sequence: Q('#mzgr-t').value === 'sequence' ? seqOf() : ''});
  const growLoop = (label, start) => run(label, async () => {
    const token = attachment;
    const attached = () => alive && !suspended && attachment === token && document.contains(host);
    await closeOpen();
    if (!attached()) return;
    let first = start();
    if (first.residue_key) {
      const fresh = await call('trace', {model_revision: first.model_revision});
      if (!attached()) return;
      if (fresh.trace) traceOf(fresh);
      state(fresh.state);
      if (fresh.trace) {
        const residue = trace.residues.key.indexOf(first.residue_key);
        if (residue < 0) throw new Error('Choose a chain end in the current model.');
        first = {...first, residue, model_revision: fresh.state.model_revision};
      }
    }
    setGhost('grow', null);
    const stop = Q('#mzgr-stop');
    growStop = false; stop.hidden = false; stop.disabled = false;
    let body = Object.assign(growOpts(), first), built = 0, last = null, lastBuilt = null, lastCheck = null, steps = 0, floor = null;
    try {
      while (!growStop && steps < 40) {
        msg(`${label}: scanning and building step ${steps + 1}${built ? ` (${built} residues so far)` : ''}… · Stop ends it after this step`);
        const out = await call('grow_step', Object.assign({}, body, {floor}));
        if (!attached()) return;                 // the in-flight step may finish after navigation removes the editor
        last = out; steps++; floor = out.floor ?? floor;
        traceOf(out);
        if (!out.built) break;
        lastBuilt = out;
        if (out.checking) lastCheck = out;
        built += out.built;
        hist.push({what: `build here: ${out.built} residue${out.built === 1 ? '' : 's'}${out.new_chain ? ` (new chain ${out.new_chain})` : ''}`, res: out.residues}); state(out.state || out); drawHist();
        if (c.go && out.end != null) c.go(out.end);
        if (out.stopped) break;
        body = Object.assign(growOpts(), {residue: out.end, side: out.side,
          residue_key: out.end_identity, model_revision: out.model_revision});
      }
    } finally {
      stop.hidden = true;
      if (attached() && lastBuilt) {
        await loadProblems();
        if (attached()) { afterEdit(lastCheck || lastBuilt); stats(); versions(); }
      }
    }
    if (!attached()) return;
    const sc = last && last.scan ? ` · last scan: ${last.scan.candidates} candidates, ${last.scan.dropped_built} on the model, ${last.scan.unbuilt} unbuilt (${num(last.scan.seconds, 2)} s)` : '';
    const why = last && last.stopped ? ` · stopped: ${last.stopped}` : growStop ? ' · stopped' : '';
    const guess = last && (last.named_by || [])[0] === 'network guess' ? ' · types are the network\'s guesses' : '';
    Q('#mzgrl').innerHTML = `<b>${esc(label)}: ${built} residue${built === 1 ? '' : 's'} built in ${steps} step${steps === 1 ? '' : 's'}</b>${esc(why + guess)}<span class="muted">${esc(sc)}</span>`;
    msg(`${label}: ${built} residue${built === 1 ? '' : 's'} built${why} · Ctrl+Z takes back one step`);
  });
  Q('#mzgr-here').onclick = () => { const v = ov.centreVox ? ov.centreVox() : null; if (!v) { msg('No view centre yet', true); return; }
    growLoop('Build here', () => ({point: v, vox: true})); };
  Q('#mzgr-go').onclick = () => {
    const r = one(); if (r < 0) return;
    const key = trace.residues.key[r];
    if (!key || !info?.model_revision) { msg('Open the editor and choose the chain end again', true); return; }
    return growLoop('Continue chain', () => {
      const residue = trace.residues.key.indexOf(key), revision = info?.model_revision;
      if (residue < 0 || !revision) throw new Error('Choose a chain end in the current model.');
      return {residue, residue_key: key, model_revision: revision};
    });
  };
  let missing = null;
  const drawMissing = () => {
    const el = Q('#mzgrl'), L = (missing && missing.parts) || [];
    if (!missing) { el.innerHTML = ''; return; }
    const kind = p => p.kind === 'gap' ? `gap ${esc(p.key.split(':').pop())}` : p.kind === 'n_end' ? 'N end' : 'C end';
    el.innerHTML = L.length ? `<b>${L.length} missing part${L.length === 1 ? '' : 's'}</b> <button type="button" data-gma="1">Build all</button>
      <table class="mz-regt">${L.map((p, i) => `<tr><td>${esc(p.chain)}</td><td>${kind(p)}</td><td>${p.m} residue${p.m === 1 ? '' : 's'}</td><td class="muted">${esc(p.types.length > 14 ? p.types.slice(0, 12) + '…' : p.types)}${p.numbering === false ? ' · numbering differs' : ''}</td>
      <td><button type="button" data-gmp="${i}" title="Structor's continuation from the end, drawn as a ghost (not built)">Preview</button> <button type="button" data-gmb="${i}">Build</button></td></tr>`).join('')}</table>`
      : `<b>No missing parts</b> <span class="muted">(chains ${esc((missing.chains || []).map(x => x.chain).join(', ') || 'none')} against the sequence of ${missing.sequence_length})</span>`;
    el.querySelectorAll('[data-gmp]').forEach(b => b.onclick = () => run('Preview', async () => {
      const p = L[+b.dataset.gmp];
      const out = await call('grow_preview', Object.assign(growOpts(), {residue: p.residue}));
      setGhost('grow', {xyz: out.xyz, pairs: out.pairs, color: '#7ee08a'});
      if (c.go) c.go(p.residue);
      msg(`Preview ${p.key}: ${out.residues} C-alpha${out.residues === 1 ? '' : 's'} continue the chain${out.why ? ` (${out.why})` : ''} · ${out.unbuilt} unbuilt candidates in the sphere`);
    }));
    const buildIt = which => run('Build missing parts', async () => {
      await closeOpen(); setGhost('grow', null);
      msg(`Build missing parts: ${which === 'all' ? 'every part' : which} - Structor's path and Fill gap compared for gaps (a minute or more)…`);
      const out = await call('build_missing', Object.assign(growOpts(), {sequence: seqOf(), which}));
      traceOf(out);
      for (const d of out.done || []) hist.push({what: `build missing ${d.part.key}: ${d.built} of ${d.part.m}${d.how ? ` (${d.how})` : ''}`, res: []});
      state(out.state || out); drawHist(); stats(); versions();
      if ((out.done || []).some(d => d.built)) { await loadProblems(); afterEdit(out); }
      const txt = (out.done || []).map(d => `${d.part.key}: ${d.built} of ${d.part.m}${d.how ? ` by ${d.how === 'structor' ? 'Structor\'s path' : d.how === 'fill_gap' ? 'Fill gap' : 'the continue loop'}` : ''}${d.stopped ? ` (${d.stopped})` : ''}`).join(' · ');
      missing = {parts: out.left, chains: missing.chains, sequence_length: missing.sequence_length}; drawMissing();
      Q('#mzgrl').insertAdjacentHTML('afterbegin', `<div>${esc(txt || 'nothing built')}</div>`);
      const next = out.timed_out ? 'Time limit reached. Build the remaining parts to continue.' : "Ctrl+Z takes back a gap, or an end's last step";
      msg(`Build missing parts: ${txt || 'nothing built'} · ${next}`);
    });
    el.querySelectorAll('[data-gmb]').forEach(b => b.onclick = () => buildIt(L[+b.dataset.gmb].key));
    const all = el.querySelector('[data-gma]'); if (all) all.onclick = () => buildIt('all');
  };
  Q('#mzgr-miss').onclick = () => run('Missing parts', async () => {
    const seq = seqOf(); if (seq.length < 5) { msg('Give the chain\'s sequence first (the Sequence box: one-letter or FASTA)', true); return; }
    missing = await call('missing_parts', {sequence: seq}); drawMissing();
    msg(`Missing parts: ${missing.parts.length} against the sequence (${missing.chains.length} chain${missing.chains.length === 1 ? '' : 's'} matched it)`);
  });
  // Ligand: op place_ligand (modelligand.py); ◀ ▶ take this pose back and place the previous / next of the same search
  let lastLig = null;
  const ligBody = (code, point, index) => { const sm = /^smiles:/i.test(code), f = !sm && /[./\\]/.test(code);
    const b = Q('#mzlg-bond').value.trim().split(/[-:\s]+/).filter(Boolean), r = b.length === 2 ? one() : -1;
    return Object.assign(sm ? {smiles: code.replace(/^smiles:\s*/i, ''), name: 'LIG'} : {code: f ? '' : code, path: f ? code : ''}, {point, vox: true, index}, r >= 0 ? {link: [r, b[0], b[1]]} : {}); };
  const placeLig = async (code, point, index) => {
    lastLig = {code, point, index};
    await build('place_ligand', `Place ${code}`, ligBody(code, point, index), false);
    const sr = (lastSearch || {});
    Q('#mzlg-prev').disabled = Q('#mzlg-next').disabled = !(sr.poses > 1);
    Q('#mzlgl').innerHTML = sr.poses ? `<b>${esc(code)}</b>: pose ${sr.pose} of ${sr.poses} (map score ${sr.scores.map(x => num(x, 2)).join(' · ')}) · ${sr.conformers} conformers, ${sr.rotatable} rotatable bonds · Enter keeps it, ◀ ▶ the others` : '';
  };
  Q('#mzlg-place').onclick = () => {
    const code = Q('#mzlg-code').value.trim(); if (!code) { msg('Give a chemical component code (ATP, HEM) or a file', true); return; }
    const v = ov.centreVox ? ov.centreVox() : null; if (!v) { msg('No view centre yet', true); return; }
    placeLig(code, v, 0);
  };
  const ligStep = d => async () => { if (!lastLig) return; if (live || pending || stale) await rejectNow(true);
    placeLig(lastLig.code, lastLig.point, lastLig.index + d); };
  Q('#mzlg-next').onclick = ligStep(1); Q('#mzlg-prev').onclick = ligStep(-1);
  // Restraints for a new ligand (ligandcif.py): a dictionary file (AceDRG / eLBOW / Grade) or RDKit's from a SMILES / SDF /
  // MOL2, kept with the session; listed here with their counts and the model's residues of each code
  let ligDicts = [];
  const lrList = (out, extra) => {
    if (out && out.restraints) ligDicts = out.restraints;
    const v = out && out.validation, el = Q('#mzlrl');
    const rows = ligDicts.map(d => `<div><b>${esc(d.code)}</b> ${esc(d.file || '')}: ${d.atoms} atoms (+${d.hydrogens} H), ${d.bonds} bonds, ${d.angles} angles, ${d.torsions} torsions, ${d.planes} planes, ${d.chiral} chiral${d.in_model ? ` · ${d.in_model} in the model` : ''}${d.replaces_library ? ' · replaces the library\'s' : ''} <button type="button" class="quiet" data-lrx="${esc(d.code)}" aria-label="remove ${esc(d.code)}" title="stop using this dictionary (the residue then keeps its own geometry, or the library's entry)">✕</button></div>`).join('');
    const vt = v ? `${v.errors.length ? `<div class="bad">Not used: ${v.errors.map(esc).join('; ')}</div>` : ''}${v.warnings.length ? `<div class="muted">${v.warnings.map(esc).join('; ')}</div>` : ''}` : '';
    el.innerHTML = vt + (extra ? `<div class="muted">${esc(extra)}</div>` : '') + rows;
    el.querySelectorAll('[data-lrx]').forEach(b => b.onclick = () => run('Remove restraints', async () => { lrList(await call('restraints_remove', {code: b.dataset.lrx})); }));
  };
  const lrCode = () => Q('#mzlr-code').value.trim().toUpperCase();
  const lrDone = (out, what) => { lrList(out, (out.notes || []).join(' · '));
    if (out.used) { msg(`${what}: ${out.code} restraints kept with the session${out.retopo ? ' (the model\'s residue now restrained by them)' : ''}`); Q('#mzlr-code').value = out.code; Q('#mzlg-code').value = out.code; }
    else msg(`${what}: ${out.code} not used - ${(out.validation.errors || []).join('; ')}`, true); };
  Q('#mzlr-load').onclick = () => Q('#mzlr-file').click();
  Q('#mzlr-file').onchange = async e => { const f = e.target.files && e.target.files[0]; e.target.value = ''; if (!f) return;
    const text = await f.text(), ext = (f.name.split('.').pop() || '').toLowerCase();
    run('Restraints', async () => {
      const out = ext === 'cif' ? await call('restraints_add', {text, name: f.name, code: lrCode()}) : await call('restraints_rdkit', {block: text, fmt: ext, code: lrCode() || 'LIG'});
      lrDone(out, f.name); }); };
  Q('#mzlr-rdkit').onclick = () => { const sm = Q('#mzlr-smiles').value.trim(); if (!sm) { msg('Type a SMILES first (or File… for an .sdf / .mol2)', true); return; }
    run('RDKit restraints', async () => lrDone(await call('restraints_rdkit', {smiles: sm, code: lrCode() || 'LIG'}), 'RDKit')); };
  Q('#mzlr-place').onclick = () => { const code = lrCode() || Q('#mzlg-code').value.trim(); if (!code) { msg('Give the ligand\'s code (its dictionary first: File… or RDKit)', true); return; }
    Q('#mzlg-code').value = code; Q('#mzlg-place').click(); };
  const lrLoad = () => call('ligand_restraints', {}).then(out => { lrList(out); if (!out.rdkit) Q('#mzlr-rdkit').title += ' - RDKit is not installed here (pip install rdkit)'; }).catch(() => {});
  // Nucleotide / Nucleic acid (modelna.py)
  Q('#mzna-3').onclick = () => build('add_nucleotide', `Add ${Q('#mzna-to').value} (3')`, {to: Q('#mzna-to').value, side: 1});
  Q('#mzna-5').onclick = () => build('add_nucleotide', `Add ${Q('#mzna-to').value} (5')`, {to: Q('#mzna-to').value, side: -1});
  Q('#mzna-place').onclick = () => {
    const sq = Q('#mzna-seq').value.replace(/[^A-Za-z]/g, ''); if (sq.length < 2) { msg('Give the sequence (5\' to 3\')', true); return; }
    const v = ov.centreVox ? ov.centreVox() : null; if (!v) { msg('No view centre yet', true); return; }
    build('place_na', `Place ${Q('#mzna-kind').value.toUpperCase()}`, {point: v, vox: true, sequence: sq, kind: Q('#mzna-kind').value, duplex: Q('#mzna-dup').checked}, false);
  };
  Q('#mzrf-go').onclick = () => run('Reference', async () => {
    const f = Q('#mzrf-file').value.trim(); if (!f) { msg('Give the reference model file (its path in the project)', true); return; }
    const out = await call('reference_ghost', {ref: f});
    refGhost = {xyz: Float32Array.from(out.xyz), pairs: Int32Array.from(out.pairs)};
    Q('#mzrf').checked = true; envKey = '';
    Q('#mzrfl').textContent = `${out.atoms} atoms superposed on ${out.n} of ${out.n_pairs} paired C-alpha, rmsd ${num(out.rmsd, 2)} Å · ${out.chains.map(x => `${x.reference}→${x.model} ${num(100 * x.identity, 0)} %`).join(', ')}`;
  });
  Q('#mzrf').onchange = () => { envKey = ''; };
  Q('#mzcp-go').onclick = () => {
    let to = Q('#mzcp-to').value.trim(), ch, lo, hi;
    const mm = to.match(/^([A-Za-z0-9]{1,4})[\s:]+(-?\d+)\s*-\s*(-?\d+)$/);
    if (mm) { ch = mm[1]; lo = +mm[2]; hi = +mm[3]; }
    else {
      const rs = (range || []).filter(r => r >= 0); if (!rs.length) { msg('Give the chain and range to fill ("B 120-140") or choose a range', true); return; }
      const ks = rs.map(r => String(((trace.residues || {}).key || [])[r] || '').split(':'));
      ch = ks[0][0]; const ns = ks.map(k => parseInt(k[1], 10)).filter(Number.isFinite); lo = Math.min(...ns); hi = Math.max(...ns);
    }
    const from = Q('#mzcp-from').value.trim(); if (!from) { msg('Give the reference chain', true); return; }
    build('copy_from', `Copy ${ch} ${lo}-${hi} from ${from}`, {chain: ch, lo, hi, ref_chain: from, ref: Q('#mzcp-file').value.trim(),
                                                             mode: Q('#mzcp-mode').value}, false);
  };
  // Symmetry: the chosen chain copied by the point group / helical screw the user states (op symmetry_copies)
  Q('#mzsy-go').onclick = () => {
    const sym = (Q('#mzsy-sym').value.trim() || 'C1').toUpperCase(), rise = +Q('#mzsy-rise').value || 0, twist = +Q('#mzsy-twist').value || 0, n = +Q('#mzsy-n').value || 0;
    if (sym === 'C1' && !(rise && n)) { msg('State the symmetry (C3, D2, ...) or a helical rise, twist and number of copies', true); return; }
    const t = target(); if (!t) { msg('Choose a residue of the chain to copy', true); return; }
    const ch = String(((trace.residues || {}).key || [])[t.residues[0]] || '').split(':')[0];
    build('symmetry_copies', `${sym}${rise && n ? ` + helical` : ''} copies of chain ${ch}`, {chains: [ch], symmetry: sym, rise, twist, copies: n});
  };
  Q('#mzb-chkw').onclick = checkWaters;
  // a water or ion at the view's centre (snapped to the nearest peak); a water put where Find waters lists a site takes
  // that site out of the list, as its own add does
  const place = () => { const v = ov.centreVox ? ov.centreVox() : null; if (!v) { msg('No view centre yet', true); return Promise.resolve(null); }
    const k = Q('#mzb-ion').value, was = wSites, at = wK;
    return build('place_atom', k === 'HOH' ? 'Place water' : `Place ${k}`, {kind: k, point: v, vox: true}, false).then(out => {
      if (out && out.placed && wSites && wSites === was) waterPlaced(out.placed, at);
      return out; }); };
  // the Find waters site the view is on: the chosen one when the view's centre is still within SITE_AT_A of it, else
  // the nearest shown site that close; null when none (or the list is closed)
  const SITE_AT_A = 1.5, SITE_TAKEN_A = 1.0;
  const siteAtCentre = () => {
    if (!wSites || !wShown.length || !ov.centreVox) return -1;
    const v = ov.centreVox(); if (!v) return -1;
    const ap = (T_() || {}).apix || 1, d = s_ => Math.hypot(...[0, 1, 2].map(i => s_.xyz[i] - v[i])) * ap;
    if (wK >= 0 && wShown[wK] && d(wShown[wK]) <= SITE_AT_A) return wK;
    let best = -1, bd = SITE_AT_A;
    wShown.forEach((s_, k) => { const x = d(s_); if (x <= bd) { bd = x; best = k; } });
    return best;
  };
  // waters put in (by w at a site or anywhere): their sites and the sites now crowded leave the list; the chosen one
  // taken -> the next is chosen and shown (stay: the view stays, ▶ goes on from there)
  const waterPlaced = (pts, at, stay = false) => {
    const dd = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const cur = at >= 0 ? wShown[at] : null;
    const took = cur && pts.some(p => dd(p, cur.point) < SITE_TAKEN_A);
    placed(pts, took ? at : -1, stay);
  };
  // R: the residue under the pointer, else the one nearest the view's centre; with a zone open a zone atom's residue under
  // the pointer, or the chosen residue (chosen by a list or n / p: clicks cannot choose outside the zone), and the pointer
  // on another residue refuses (-2, said why) as a click there is; the pointer off the model: the chosen residue (not the
  // view's centre, which a middle-drag moves)
  const atPointer = () => {
    if (zoneMask()) { const a = ptr ? zoneAtom(ptr.x, ptr.y, 16) : null; if (a) return a.residue;
      const r = ptr && ov.pickAt ? ov.pickAt(ptr.x, ptr.y) : -1; if (r >= 0 && r === c.selected()) return r; if (r >= 0) { outside(r); return -2; }
      if (c.selected() >= 0) return c.selected(); }
    else if (ptr && ov.pickAt) { const r = ov.pickAt(ptr.x, ptr.y); if (r >= 0) return r; }
    return ov.centreResidue ? ov.centreResidue() : -1;
  };
  host.addEventListener('pointermove', e => { ptr = {x: e.clientX, y: e.clientY}; });
  host.addEventListener('pointerleave', () => { ptr = null; });
  // ------------------------------------------------------------------ the mouse: grab and pull atoms (Ctrl / Cmd, or tug mode)
  const setTug = v => { tugOn = v; Q('#mztug').classList.toggle('on', v); Q('#mztug').setAttribute('aria-pressed', v);
    if (v) { msg('Tug mode: a drag that starts on an atom (hand cursor) pulls it; anywhere else it turns the view · U again to stop · Ctrl-drag pulls without tug mode'); if (!info) open().catch(() => {}); }
    hoverCursor(); };
  const atomAt = (x, y) => ov.atomNear(x, y, 16) || (ov.atomAt ? ov.atomAt(x, y, 30) : null);
  const ON_ATOM_PX = 10;                    // tug mode's plain drag pulls only from an atom under the pointer, else it turns the view
  // an open zone (sync: modelview pickLimit): the pointer's atom is one of the zone's or none - an atom of another region
  // (in front of the zone, or of the chosen residue's surroundings in sticks) is never picked; null: no zone open
  const zoneMask = () => (ov.pickLimited && (live || pending) ? ov.pickLimited : null);
  const zoneAtom = (x, y, px) => ov.atomNear(x, y, px, zoneMask());
  const inZone = a => (live ? live.atomSet.has(a) : pending ? pending.atoms.includes(a) : true);
  // macOS: Ctrl+click is the context menu's click there - it can arrive as the right button with ctrlKey; a pull as well
  let macCtrl = /Mac|iPhone|iPad/.test(navigator.platform || ''), pullQ = Promise.resolve();
  // the cursor says what a drag will do: a hand over an atom it would pull (Ctrl held, or tug mode), else the view turns
  let ctrlHeld = false, hoverRaf = 0, cardRo = null;
  const hoverNow = () => {
    hoverRaf = 0;
    const on = shown && !grab && !pickR && ptr && (ctrlHeld || tugOn);
    const hit = on && (zoneMask() ? zoneAtom(ptr.x, ptr.y, ctrlHeld ? 16 : ON_ATOM_PX) : ctrlHeld ? atomAt(ptr.x, ptr.y) : ov.atomNear(ptr.x, ptr.y, ON_ATOM_PX));
    host.classList.toggle('mz-over', !!hit);
  };
  const hoverCursor = () => { if (!hoverRaf) hoverRaf = requestAnimationFrame(hoverNow); };
  host.addEventListener('pointermove', e => { ctrlHeld = e.ctrlKey || e.metaKey; if (ctrlHeld || tugOn) hoverCursor(); else host.classList.remove('mz-over'); });
  const ctrlKey = e => { if (e.key !== 'Control' && e.key !== 'Meta') return; ctrlHeld = e.type === 'keydown'; hoverCursor(); };
  window.addEventListener('keydown', ctrlKey); window.addEventListener('keyup', ctrlKey);
  const ctrlBlur = () => { ctrlHeld = false; host.classList.remove('mz-over'); };
  window.addEventListener('blur', ctrlBlur);
  const swallow = e => { e.stopPropagation(); e.preventDefault(); };
  const onDown = e => {
    const macRight = e.button === 2 && e.ctrlKey && macCtrl;
    if ((e.button !== 0 && !macRight) || !shown) return;
    if (pickM && !macRight) {                                     // measuring: a plain click on an atom (any atom: it changes nothing)
      const hit = atomAt(e.clientX, e.clientY);
      if (hit) { swallow(e); pickMeasure(hit.atom); }
      return;
    }
    if (pickR && !macRight) {                                     // a restraint's atoms: a plain click on an atom
      const hit = atomAt(e.clientX, e.clientY);
      if (hit) { swallow(e); pickAtom(hit.atom); }
      return;
    }
    const zm = zoneMask(), mod = e.ctrlKey || e.metaKey;
    if (moveOn && !mod) {                                         // move mode: a drag from an atom moves its zone
      const hit = zm ? zoneAtom(e.clientX, e.clientY, ON_ATOM_PX) : ov.atomNear(e.clientX, e.clientY, ON_ATOM_PX);
      if (!hit) { if (zm && ov.atomNear(e.clientX, e.clientY, ON_ATOM_PX)) { swallow(e); outside(ov.pickAt(e.clientX, e.clientY)); } return; }   // elsewhere: the camera
      swallow(e);
      if (busy) { msg('Move: the last request is still running - a moment', true); return; }
      const from = ov.unproject(e.clientX, e.clientY, hit.depth); if (!from) return;
      const r = ov.atomResidue(hit.atom);
      mover = {pid: e.pointerId, depth: hit.depth, from, turn: e.shiftKey, x: e.clientX, y: e.clientY, n: ++moveN,
        zone: range.length ? {scope: 'residues', residues: range} : {scope: 'sphere', residues: [r], diameter_a: diameter()}};
      try { host.setPointerCapture(e.pointerId); } catch (x) {}
      host.classList.add('mz-grab');
      return;
    }
    if (!mod && !tugOn) return;                                   // a plain drag: the camera
    // the atom pulled: with a zone open one of its atoms only (an atom of another region refused, said why), else the atom
    // under the pointer (Ctrl: any drawn atom, tug mode: one the pointer is on)
    const hit = zm ? zoneAtom(e.clientX, e.clientY, mod ? 16 : ON_ATOM_PX) : mod ? atomAt(e.clientX, e.clientY) : ov.atomNear(e.clientX, e.clientY, ON_ATOM_PX);
    if (!hit) {
      if (zm && (mod || ov.atomNear(e.clientX, e.clientY, ON_ATOM_PX))) { swallow(e); outside(ov.pickAt(e.clientX, e.clientY)); }
      else if (mod) { swallow(e); msg('Ctrl-drag on an atom pulls it: no atom here (click a residue first to see its atoms)'); }
      return;
    }
    swallow(e);
    if (mod && e.shiftKey) { pinToggle(hit.atom); return; }
    grab = {atom: hit.atom, depth: hit.depth, x: e.clientX, y: e.clientY, pid: e.pointerId, started: false, ended: false};
    try { host.setPointerCapture(e.pointerId); } catch (x) {}
    host.classList.add('mz-grab');
    const g = grab;
    const L0 = live || pending;                                   // (the zone open now: closed while the pull waits -> no new one)
    const drop = why => { if (why) msg(why, true); if (grab === g) grab = null; host.classList.remove('mz-grab'); ov.tugLine(null); };
    // pulls one after another (two made while a request runs: the first may start the refinement the second then pulls in)
    pullQ = pullQ.then(async () => {
      try {
        // another request running (a pin, a tool, the Refine a Ctrl-drag just started): the pull waits for it - it was
        // dropped without a word
        if (busy) { msg(`Pull ${resName(ov.atomResidue(g.atom))}: after the last request…`); await idle(); }
        await open();
        if (live && live.closing) { drop('Pull: the zone is being kept or rejected - pull again once it is'); return; }
        if (L0 && !live && !pending) { drop('Pull: the zone was closed meanwhile - pull again to start a refinement there'); return; }
        if (!inZone(g.atom)) { drop(null); outside(ov.atomResidue(g.atom)); return; }      // (the zone changed meanwhile)
        if (!live) {
          await run('Refine', async () => {
            await closeOpen();
            const out = await call('live_start', {scope: 'sphere', atom: g.atom, diameter_a: diameter(), weight: weight(), rotamers: false});
            beginLive(out, `Refine around ${resName(ov.atomResidue(g.atom))}`);
          });
          if (!live) { drop(null); return; }
          if (!live.atomSet.has(g.atom)) { drop('Pull: that atom is not one of the refinement\'s moving atoms'); return; }
        }
        await call('live_grab', {atom: g.atom, strength: +Q('#mzk').value});
        g.started = true; if (live) live.pulled = true;
        if (g.ended) return release(g);
        msg(`Pulling ${resName(ov.atomResidue(g.atom))}: the zone keeps refining · release to let it settle`);
        pump();
      } catch (err) { drop(`Pull: ${err.message}`); }
    });
  };
  const onMove = e => {
    if (mover && e.pointerId === mover.pid) { e.stopPropagation(); e.preventDefault(); mover.x = e.clientX; mover.y = e.clientY; moveBody(mover, e.clientX, e.clientY, false); return; }
    if (!grab || e.pointerId !== grab.pid) return; e.stopPropagation(); e.preventDefault(); grab.x = e.clientX; grab.y = e.clientY; };
  const release = async g => {
    if (grab === g) grab = null;
    if (!grab) { host.classList.remove('mz-grab'); ov.tugLine(null); }     // (a pull made since keeps its hand and line)
    if (!g.started || !live) return;
    try { await call('live_release'); msg('Released: settling · Enter accepts, Esc rejects'); pump(); } catch (err) { msg(`Release: ${err.message}`, true); }
  };
  const onUp = e => {
    if (mover && e.pointerId === mover.pid) { e.stopPropagation(); e.preventDefault(); const m = mover; mover = null; host.classList.remove('mz-grab');
      if (e.type === 'pointerup') moveBody(m, m.x, m.y, true); return; }
    if (!grab || e.pointerId !== grab.pid) return;
    e.stopPropagation(); e.preventDefault();
    const g = grab; g.ended = true;
    if (g.started) release(g); else { grab = null; host.classList.remove('mz-grab'); }
  };
  const pinToggle = atom => run('Pin', async () => {
    const out = await call('pin', {atom});
    pins = out.pins || []; state(out.state || out);
    msg(pins.includes(atom) ? 'Pinned: this atom will not move' : 'Unpinned');
  });
  host.addEventListener('pointerdown', onDown, true);
  host.addEventListener('pointermove', onMove, true);
  host.addEventListener('pointerup', onUp, true);
  host.addEventListener('pointercancel', onUp, true);
  // macOS: Ctrl+click's context menu never over a pull (the pointer captured by host: the view's own handlers may not see it)
  host.addEventListener('contextmenu', e => { if (grab || (macCtrl && e.ctrlKey)) e.preventDefault(); }, true);
  // ------------------------------------------------------------------ around the centre: crosshair, environment, restraints, NCS ghosts
  // Computed here, on the coordinates the view draws (a running refinement's too): the too-close rule is modelgeom.heavy_contacts' (heavy atoms,
  // Probe's radii: a quick rule for moving atoms; the Clashes count is MolProbity's all-atom one, drawn by All atoms (H)). Atom names, B and occupancy come from the worker (atom_info).
  const G = window.CelerisModelGeom;
  let ainfo = null, ainfoT = null, geomVer = 0, envKey = '', ncs = null, ncsOn = {}, rnear = null, rnearKey = '', rlist = null, pickR = null;
  // measuring (Shift+M): the atoms picked so far, how many make one (2 distance, 3 angle, 4 torsion), the kept ones
  // ({atoms, n_atoms}: dropped when an edit changes the atom count - their indices would point at other atoms)
  let pickM = null, measK = 2, meas = [], measRev = 0;
  // the Starting model ghost (op start_ghost): per trace atom its start, fetched once per model version (geomVer)
  let sghost = null, sghostVer = -1, sghostBusy = false;
  // a launched job's model as a ghost (Exemplar's Jobs tab, web/exjobs.js: op job_ghost - per trace atom its place in the
  // job's model, null where it has no such atom), green, near the centre; jghostRev: the env key's part
  let jghost = null, jghostRev = 0;
  const mv0 = ov.moveAtoms.bind(ov), st0 = ov.setTrace ? ov.setTrace.bind(ov) : null;
  ov.moveAtoms = (...a) => { geomVer++; return mv0(...a); };
  // a new trace: the NCS copies stay when its residues are the ones they were found on (the editor's first trace is the
  // same model: dropping them made the page wait for the editor's own answer, behind its first ops)
  const resSig = T => T && T.residues ? `${T.residues.key.length}|${T.residues.key.join(',')}` : '';
  let ncsSig = '', jobSig = resSig(trace);
  const ncsBySig = new Map();                       // the copies of each residue set met (an undone build comes back to them)          // jobSig: the job's own residues (the page's first trace)
  if (st0) ov.setTrace = (...a) => { geomVer++; ainfo = null; rnearKey = ''; const out = st0(...a); applyLim();      // (setTrace drops the view's zone limit)
    const now = resSig(T_());
    if (now !== jobSig) ncsFrom = 'worker';           // (the file's copies are of the job's own residues only)
    if (now !== ncsSig) { ncs = ncsBySig.get(now) || null; ncsSig = ncs ? now : ''; if (ncs) drawNcs(); }   // (back to residues seen: their copies at once)
    return out; };
  const T_ = () => ov.trace || trace;
  // NCS copies, not waiting for the editing process (its first start takes seconds; its ops run one after another): a model
  // of one polymer chain has none (known here at once), else the dashboard reads them from the model file (/ncs, cached);
  // after a change of atoms (setTrace) the editor's own answer
  let ncsFrom = 'file', ncsAsk = null, ncsAt = 0;      // ncsAt: when the copies were first known (performance.now(); tests)
  const polymerChains = () => { const T = T_(); if (!T || !T.residues) return 0; const ch = new Set(); for (const a of T.ca || []) ch.add(T.residues.chain[T.res[a]]); return ch.size; };
  const ncsFetch = () => {
    if (ncs || ncsAsk) return ncsAsk;
    if (polymerChains() < 2) { ncs = {groups: [], topo: null}; ncsSig = resSig(T_()); ncsAt = ncsAt || performance.now(); drawNcs(); return null; }
    const sig = resSig(T_());
    ncsAsk = (ncsFrom === 'file' && sig === jobSig ? o.api('/api/project/modelzone/ncs?job=' + encodeURIComponent(job)) : call('ncs'))
      .then(r => { if (resSig(T_()) !== sig) return; ncs = r.ncs; ncsSig = sig; ncsBySig.set(sig, ncs); ncsAt = ncsAt || performance.now(); drawNcs(); envKey = ''; }).catch(() => { ncsFrom = 'worker'; }).finally(() => { ncsAsk = null; });
    return ncsAsk;
  };
  const atomInfo = async () => {
    const T = T_();
    if (ainfo && ainfoT === T) return ainfo;
    const a = await call('atom_info');
    if (a.name.length !== T.n_atoms) return null;
    Object.defineProperty(T, 'name', {value: a.name, writable: true, configurable: true, enumerable: false});
    ainfo = a; ainfoT = T; return a;
  };
  const atomLabel = i => { const T = T_(); return `${resName(T.res[i])} ${ainfo ? ainfo.name[i] : T.element[i]}`; };
  const envOpts = () => ({scope: Q('#mzes').value, hbonds: Q('#mzeh').checked, clashes: Q('#mzec').checked, contacts: Q('#mzet').checked,
    contact_a: Math.min(6, Math.max(2.5, +Q('#mzed').value || 3.6)), all: Q('#mzea').checked});
  // all atoms (op contacts_near, modelh.editor_near): hydrogens and Probe's contacts within the radius of the centre
  let aaNear = null, aaKey = '', aaBusy = false, aaVer = 0;
  const aaRadius = () => Q('#mzes').value === 'res' ? 6 : +Q('#mzes').value;
  const aaFetch = async () => {
    const c = ov.centreVox ? ov.centreVox() : null; if (!c || !info) return;
    const T = T_(), ap = T.apix || 1;
    const key = [geomVer, aaRadius(), ...c.map(v => Math.round(v * ap))].join(',');
    if (key === aaKey || aaBusy) return;
    aaBusy = true;
    const T0 = T_();                                  // (an answer for atoms renumbered since - a new trace - is dropped)
    try { const o_ = await call('contacts_near', {centre: c, radius: aaRadius()});
      if (T0 === T_()) { aaKey = key; aaNear = Object.assign(o_, {T: T0}); aaVer++; } }
    catch (e) { aaNear = null; } finally { aaBusy = false; }
  };
  const aaGhosts = out => {                           // hydrogens white, clashes pink spikes, H-bonds blue dashes
    if (!aaNear || aaNear.T !== T_()) return [0, 0];
    const lines = (rows, color, width, dash, alpha) => { const xyz = [], pairs = [];
      for (const r of rows) { pairs.push(xyz.length / 3, xyz.length / 3 + 1); xyz.push(...r[0], ...r[1]); }
      if (pairs.length) out.ghosts.push({xyz: Float32Array.from(xyz), pairs: Int32Array.from(pairs), color, width, dash, alpha}); };
    const T = T_(), H = aaNear.h || [];
    lines(H.filter(h => h[0] < T.n_atoms).map(h => [[T.xyz[3 * h[0]], T.xyz[3 * h[0] + 1], T.xyz[3 * h[0] + 2]], h.slice(1)]), '#dfe5ec', 1.2, null, 0.65);
    const o = envOpts();
    if (o.hbonds) lines(aaNear.hbonds || [], '#7fdcff', 1.6, [3, 3], 0.95);
    if (o.clashes) lines(aaNear.clashes || [], '#ff5f9e', 3, null, 1);
    return [(aaNear.hbonds || []).length, (aaNear.clashes || []).length];
  };
  let extGhost = null;                               // a ghost the page shows over the model (Exemplar's Fix all preview)
  const env = () => {
    if (!shown) return;                              // (before the editing process runs: the NCS copies from the file, the cross)
    const T = T_(), x = Q('#mzx').checked, e = Q('#mzenv').checked, rs = Q('#mzrs').checked;
    const out = {cross: x, status: '', dashes: [], ghosts: []};
    const c = ov.centreVox ? ov.centreVox() : null;
    if (x && c && ainfo) {
      const na = G.nearestAtom(T, c, 6);
      if (na) {
        const i = na.atom, ap = T.apix || 1, o_ = ainfo.origin || [0, 0, 0];
        const P = [0, 1, 2].map(k => (T.xyz[3 * i + k] * ap + o_[k]).toFixed(2));
        out.status = `${atomLabel(i)} · B ${num(ainfo.b[i], 1)} · occ ${num(ainfo.occ[i], 2)} · ${P.join(' ')} Å${na.d > 1.5 ? ` · ${na.d.toFixed(1)} Å from the centre` : ''}`;
      } else out.status = 'no atom within 6 Å of the centre';
    }
    const cr = ov.centreResidue ? ov.centreResidue() : -1;
    if (e && cr >= 0 && ainfo) {
      const o = envOpts(), by = G.atomsByResidue(T), atoms = [];
      if (o.scope === 'res' || !c) for (let k = by.start[cr]; k < by.start[cr + 1]; k++) atoms.push(by.order[k]);
      else {                                         // every residue with an atom within the radius of the centre
        const r2 = (+o.scope / (T.apix || 1)) ** 2, X = T.xyz, near = new Set();
        for (let i = 0; i < T.n_atoms; i++) if ((X[3 * i] - c[0]) ** 2 + (X[3 * i + 1] - c[1]) ** 2 + (X[3 * i + 2] - c[2]) ** 2 <= r2) near.add(T.res[i]);
        for (const r of near) for (let k = by.start[r]; k < by.start[r + 1]; k++) atoms.push(by.order[k]);
      }
      const E = G.environment(T, atoms, null, {inside: o.scope !== 'res', contact_a: o.contacts ? o.contact_a : 0});
      if (o.all) {
        const [nh, nc] = aaGhosts(out);
        if (o.contacts) for (const h of E.contacts) out.dashes.push({a: h.a, b: h.b, color: '#c9b27a', width: 1.2, dash: [1, 3]});
        Q('#mzenvh').textContent = aaNear ? `within ${aaRadius()} Å, all atoms: ${nh} H-bonds, ${nc} clashes ≥ 0.4 Å${o.contacts ? `, ${E.contacts.length} contacts` : ''}` : 'all atoms: placing hydrogens…';
      } else {
        if (o.hbonds) for (const h of E.hbonds) out.dashes.push({a: h.a, b: h.b, color: '#7fdcff'});
        if (o.clashes) for (const h of E.clashes) out.dashes.push({a: h.a, b: h.b, color: '#ff5f9e', width: 2.2, dash: [2, 2]});
        if (o.contacts) for (const h of E.contacts) out.dashes.push({a: h.a, b: h.b, color: '#c9b27a', width: 1.2, dash: [1, 3]});
        const what = o.scope === 'res' ? resName(cr) : `within ${o.scope} Å`;
        Q('#mzenvh').textContent = `${what}: ${E.hbonds.length} H-bonds, ${E.clashes.length} too close${o.contacts ? `, ${E.contacts.length} contacts` : ''}`;
      }
    } else Q('#mzenvh').textContent = '';
    if (rs && rnear) for (const [i, j, d0, sg, kind] of rnear.rows) {
      if (i >= T.n_atoms || j >= T.n_atoms) continue;
      const len = Math.hypot(...[0, 1, 2].map(k => T.xyz[3 * i + k] - T.xyz[3 * j + k])) * (T.apix || 1);
      if (kind === 2 && Math.abs(len - d0) < 2 * sg) continue;              // reference pairs: only those off
      out.dashes.push({a: i, b: j, color: L => G.restraintColor((L - d0) / sg), dash: kind === 0 ? [7, 3] : [3, 3], width: kind === 0 ? 2 : 1.4,
                       label: kind === 2 ? false : undefined});
    }
    measDashes(T, out);
    if (Q('#mzgh').checked && sghost && sghost.xyz.length === T.n_atoms && c) {     // the job's model, thin, near the centre
      const r2 = (14 / (T.apix || 1)) ** 2, keep = new Map(), xyz = [], B = T.bonds || [], pairs = [];
      for (let i = 0; i < T.n_atoms; i++) { const p = sghost.xyz[i];
        if (p && (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2 <= r2) { keep.set(i, xyz.length / 3); xyz.push(p[0], p[1], p[2]); } }
      for (let k = 0; k + 1 < B.length; k += 2) { const a = keep.get(B[k]), b = keep.get(B[k + 1]); if (a !== undefined && b !== undefined) pairs.push(a, b); }
      if (pairs.length) out.ghosts.push({xyz: Float32Array.from(xyz), pairs: Int32Array.from(pairs), color: '#ffb36b', alpha: 0.55});
    }
    if (jghost && jghost.xyz.length === T.n_atoms && c) {    // a launched job's model (Jobs tab), thin green near the centre
      const r2 = (16 / (T.apix || 1)) ** 2, keep = new Map(), xyz = [], B = T.bonds || [], pairs = [];
      for (let i = 0; i < T.n_atoms; i++) { const p = jghost.xyz[i];
        if (p && (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2 <= r2) { keep.set(i, xyz.length / 3); xyz.push(p[0], p[1], p[2]); } }
      for (let k = 0; k + 1 < B.length; k += 2) { const a = keep.get(B[k]), b = keep.get(B[k + 1]); if (a !== undefined && b !== undefined) pairs.push(a, b); }
      if (pairs.length) out.ghosts.push({xyz: Float32Array.from(xyz), pairs: Int32Array.from(pairs), color: '#7ee08a', alpha: 0.7});
    }
    if (Q('#mzrf').checked && refGhost && c) {         // the reference model, superposed, thin in blue near the centre
      const r2 = refGhost.wide ? Infinity : (14 / (T.apix || 1)) ** 2, X = refGhost.xyz, P = refGhost.pairs, keep = new Map(), xyz = [], pairs = [];
      for (let i = 0; 3 * i + 2 < X.length; i++) if ((X[3 * i] - c[0]) ** 2 + (X[3 * i + 1] - c[1]) ** 2 + (X[3 * i + 2] - c[2]) ** 2 <= r2) {
        keep.set(i, xyz.length / 3); xyz.push(X[3 * i], X[3 * i + 1], X[3 * i + 2]); }
      for (let k = 0; k + 1 < P.length; k += 2) { const a = keep.get(P[k]), b = keep.get(P[k + 1]); if (a !== undefined && b !== undefined) pairs.push(a, b); }
      if (pairs.length) out.ghosts.push({xyz: Float32Array.from(xyz), pairs: Int32Array.from(pairs), color: '#6fc3ff', alpha: 0.6});
    }
    if (altG && c) out.ghosts.push({xyz: altG.xyz, pairs: altG.pairs, color: '#b48cff', alpha: 0.85});   // the other conformer(s)
    if (extGhost) out.ghosts.push(extGhost);
    for (const g of ghostsOn.values()) out.ghosts.push(g);   // versions / Structor's stages shown beside the model (whole)
    if (meas.length) measDraw();                       // (values follow the atoms as they move)
    if (ncs && c && cr >= 0 && Q('#mzng').checked) {   // the other copies over the chain at the centre
      const ch = T.residues.chain[cr];
      const g = ncs.groups.find(q => q.chains.includes(ch));
      if (g) {
        const rad = 14 / (T.apix || 1);
        for (const Y of g.chains) {
          const op = g.ops[`${Y}>${ch}`];
          if (Y === ch || !op || ncsOn[Y] === false) continue;
          const atoms = [];
          for (let i = 0; i < T.n_atoms; i++) if (T.residues.chain[T.res[i]] === Y) atoms.push(i);
          const gh = G.ghost(T, atoms, op, c, rad);
          out.ghosts.push({xyz: gh.xyz, pairs: gh.pairs, color: '#d6dde6', alpha: 0.4});
        }
      }
    }
    ov.overlay(out);
  };
  const restraintsNear = async () => {
    const c = ov.centreVox ? ov.centreVox() : null; if (!c || !info) return;
    const key = c.map(v => Math.round(v / 4)).join(',') + ':' + (rlist ? rlist.rev : 0);
    if (key === rnearKey) return;
    rnearKey = key;
    try { rnear = await call('restraint_near', {centre: c, radius: 14}); } catch (e) { rnear = null; }
  };
  let envBusy = false;
  const envTick = async () => {
    if (!alive) return;
    if (!document.contains(host)) { closeEditor(); return; }
    if (shown && !suspended && !envBusy) {
      envBusy = true;
      try {
        if (!ainfo && info) await atomInfo();
        if (!ncs) ncsFetch();
        if (Q('#mzgh').checked && sghostVer !== geomVer && !sghostBusy) await startGhost();
        if (Q('#mzrs').checked && rlist && (rlist.user.length || rlist.ss || rlist.reference)) await restraintsNear(); else rnear = null;
        if (Q('#mzenv').checked && Q('#mzea').checked) aaFetch(); else if (aaNear) { aaNear = null; aaKey = ''; aaVer++; }
        const c = ov.centreVox ? ov.centreVox() : null;
        const key = [geomVer, altVer, aaVer, measRev, pickM ? pickM.length : -1, Q('#mzgh').checked, sghostVer, jghostRev, c && c.map(v => v.toFixed(1)).join(','), Q('#mzx').checked, Q('#mzenv').checked, Q('#mzrs').checked, Q('#mzng').checked, JSON.stringify(envOpts()), JSON.stringify(ncsOn), rnearKey].join('|');
        if (key !== envKey) { envKey = key; env(); }
      } catch (e) { /* the worker is starting or busy: next tick */ }
      finally { envBusy = false; }
    }
    setTimeout(envTick, live ? 120 : 250);
  };
  const drawNcs = () => {
    const el = Q('#mzncs');
    const pct = v => isFinite(v) ? `${Math.round(100 * v)} %` : '–';
    const near = ncs ? (ncs.groups || []).flatMap(g => (g.near || []).map(x => ({x, g}))).concat((ncs.near || []).map(x => ({x, g: null}))) : [];
    const auto = ncs && ncs.user && ncs.user.length ? `<button type="button" id="mzncs-auto" title="forget the groups set by hand: copies found from the sequences and structures again">Automatic groups</button>` : '';
    if (!ncs || !ncs.groups.length) {
      el.innerHTML = `<p class="mz-help">NCS: no chains with the same sequence.</p>${near.length ? nearHtml(near, pct) : ''}${auto ? `<div class="mr-files">${auto}</div>` : ''}`;
      wireNcs(near); return;
    }
    el.innerHTML = ncs.groups.map((g, gi) => {
      const ops = Object.values(g.ops), worst = ops.length ? Math.max(...ops.map(x => x.rmsd)) : 0, M = g.members || {};
      const who = ch => { const m = M[ch]; return m ? ` title="chain ${esc(ch)} vs ${esc(g.chains[0])}: ${pct(m.identity)} identical over ${pct(m.coverage)} of the shorter chain, ${m.differences} difference${m.differences === 1 ? '' : 's'} (at most ${m.worst} in 10 residues), ${pct(m.local)} of residues agree locally, ${num(m.rmsd, 2)} Å C-alpha rmsd overall"` : ` title="chain ${esc(ch)}: the group's first chain (the others are compared with it)"`; };
      return `<div class="mz-help" style="margin:4px 0 2px">NCS copies <b>${g.chains.map(esc).join(', ')}</b>${g.user ? ' (set by hand)' : ''} (${g.cols[g.chains[0]].length} residues; superposed within ${num(worst, 2)} Å C-alpha rmsd)</div>
        <div class="mz-ncs" data-g="${gi}">${g.chains.map(ch => `<span class="mz-ncm"${who(ch)}><label><input type="checkbox" data-ncs="${esc(ch)}" ${ncsOn[ch] === false ? '' : 'checked'}> ${esc(ch)}</label>${M[ch] ? ` <span class="mz-help">${pct(M[ch].identity)}</span>` : ''}
          <button type="button" class="mz-ncx" data-ncsplit="${esc(ch)}" data-ncg="${gi}" title="chain ${esc(ch)} is not a copy of the others: take it out of this group">✕</button></span>`).join('')}</div>`;
    }).join('') + nearHtml(near, pct) + `<div class="mr-files" style="margin-top:4px"><button type="button" id="mzncs-go" title="the range chosen in the strip (else the residues of the last edit, else the chosen residue) put onto the same residues of every ticked copy through a local superposition, then refined there until Accept: one edit">Apply to NCS copies</button>
      <button type="button" id="mzncs-o" title="the same residue in the next copy, centred (o)">Next copy <kbd>o</kbd></button>${auto}</div>`;
    el.querySelectorAll('[data-ncs]').forEach(b => b.onchange = () => { ncsOn[b.dataset.ncs] = b.checked; envKey = ''; });
    Q('#mzncs-go').onclick = ncsApply; Q('#mzncs-o').onclick = nextCopy;
    el.querySelectorAll('[data-ncsplit]').forEach(b => b.onclick = () => ncsSplit(b.dataset.ncsplit, ncs.groups[+b.dataset.ncg]));
    wireNcs(near);
  };
  // chains close to a group but not copies (a different antibody's chain: its CDRs differ), with the reason; Join puts one in
  const nearHtml = (near, pct) => near.length ? `<div class="mz-help" style="margin:6px 0 2px">Similar chains, not copies:</div><div class="mz-ncs">${near.map(({x}, k) =>
    `<span class="mz-ncm" title="${esc(x.chain)} vs ${esc(x.of)}: ${pct(x.identity)} identical, ${x.differences} differences (at most ${x.worst} in 10 residues), ${pct(x.local)} of residues agree locally"><b>${esc(x.chain)}</b> vs ${esc(x.of)}: ${esc(x.why)}
      <button type="button" data-ncjoin="${k}" title="treat chain ${esc(x.chain)} as a copy of ${esc(x.of)} (its group)">Join</button></span>`).join('')}</div>` : '';
  const wireNcs = near => {
    Q('#mzncs').querySelectorAll('[data-ncjoin]').forEach(b => b.onclick = () => { const {x, g} = near[+b.dataset.ncjoin]; ncsJoin(x.chain, g ? g.chains : [x.of]); });
    const a = Q('#mzncs-auto'); if (a) a.onclick = () => ncsSet([], 'NCS groups found automatically again');
  };
  const ncsUser = () => ((ncs && ncs.user) || []).map(g => g.slice());
  const ncsSet = (groups, said) => call('ncs_set', {groups}).then(r => {
    ncs = r.ncs; ncsSig = resSig(T_()); ncsBySig.set(ncsSig, ncs); envKey = ''; drawNcs(); msg(said); })
    .catch(e => msg(`NCS groups: ${e.message}`, true));
  const ncsSplit = (ch, g) => {
    const rest = g.chains.filter(c => c !== ch);
    const U = ncsUser().map(x => x.filter(c => !g.chains.includes(c))).filter(x => x.length);
    U.push(rest, [ch]);
    return ncsSet(U, `Chain ${ch} taken out of the NCS group ${g.chains.join(', ')} (Automatic groups undoes it)`);
  };
  const ncsJoin = (ch, members) => {
    const U = ncsUser().map(x => x.filter(c => c !== ch && !members.includes(c))).filter(x => x.length);
    U.push(members.concat([ch]));
    return ncsSet(U, `Chain ${ch} joined to ${members.join(', ')} as an NCS copy (set by hand)`);
  };
  const ncsApply = () => run('NCS propagation', async () => {
    let rr = range.length ? range : (hist.length && hist[hist.length - 1].res.length ? hist[hist.length - 1].res : null);
    if (!rr) { const r = one(); if (r < 0) return; rr = [r]; }
    const T = T_(), ch = T.residues.chain[rr[0]];
    rr = rr.filter(r => T.residues.chain[r] === ch);
    const g = ncs && ncs.groups.find(q => q.chains.includes(ch));
    if (!g) { msg(`Chain ${ch} has no NCS copy`, true); return; }
    const targets = g.chains.filter(Y => Y !== ch && ncsOn[Y] !== false);
    if (!targets.length) { msg('No copy ticked to apply to', true); return; }
    await closeOpen();
    const out = await call('ncs_apply', {residues: rr, targets, weight: weight()});
    const note = out.note || {};
    beginLive(out, `NCS: ${resName(rr[0])}${rr.length > 1 ? ` – ${resName(rr[rr.length - 1])}` : ''} onto ${targets.join(', ')}`);
    if (note.targets) Q('#mzlog').textContent = `NCS propagation: ${note.targets.map(t => `chain ${t.chain}: ${t.skipped ? t.skipped : `local fit ${num(t.fit_rmsd_a, 2)} Å`}`).join(' · ')}.`;
  });
  const nextCopy = () => {
    if (!ncs) return;
    const T = T_(), r = c.selected() >= 0 ? c.selected() : (ov.centreResidue ? ov.centreResidue() : -1);
    if (r < 0) { msg('Choose a residue first', true); return; }
    const ch = T.residues.chain[r], g = ncs.groups.find(q => q.chains.includes(ch));
    if (!g) { msg(`Chain ${ch} has no NCS copy`, true); return; }
    const k = g.cols[ch].indexOf(r);
    if (k < 0) { msg(`${resName(r)} has no match in the other copies`, true); return; }
    for (let s_ = 1; s_ < g.chains.length; s_++) {
      const Y = g.chains[(g.chains.indexOf(ch) + s_) % g.chains.length], t = g.cols[Y][k];
      if (t >= 0) { c.go(t); msg(`${resName(t)}: the same residue in copy ${Y}`); return; }
    }
    msg(`${resName(r)} has no match in the other copies`, true);
  };
  // ------------------------------------------------------------------ restraints
  const drawRestraints = t => {
    rlist = Object.assign(t, {rev: ((rlist && rlist.rev) || 0) + 1});
    rnearKey = '';
    Q('#mzr-ref').checked = !!t.reference; Q('#mzr-refw').value = t.reference_weight; Q('#mzr-refv').textContent = `${t.reference_weight}×`;
    Q('#mzr-ss').checked = t.ss > 0; Q('#mzr-ssw').value = t.ss_weight; Q('#mzr-ssv').textContent = `${t.ss_weight}×`;
    Q('#mzresh').textContent = [t.user.length ? `${t.user.length} distance${t.user.length > 1 ? 's' : ''}` : '', t.reference ? 'reference' : '', t.ss ? `${t.ss} H-bonds` : ''].filter(Boolean).join(' · ') || 'none: used by every refinement here when set';
    const el = Q('#mzrlist');
    el.hidden = !t.user.length;
    el.innerHTML = t.user.map(u => `<div data-rid="${u.id}" title="${esc(u.a)} – ${esc(u.b)}"><span>${esc(u.i != null ? atomLabel(u.i) : u.a)} – ${esc(u.j != null ? atomLabel(u.j) : u.b)}</span>
      <input type="number" step="0.05" min="0.5" max="50" value="${u.d0}" data-f="d0" aria-label="target (Å)" title="target (Å)"><input type="number" step="0.01" min="0.01" max="5" value="${u.sigma}" data-f="sigma" aria-label="σ (Å)" title="σ (Å)">
      <span class="z" style="color:${u.z == null ? 'inherit' : G.restraintColor(u.z)}" title="the distance now and its deviation from the target in σ">${u.d == null ? 'atom gone' : `${num(u.d, 2)} (${u.z >= 0 ? '+' : ''}${num(u.z, 1)}σ)`}</span>
      <button type="button" data-del="${u.id}" aria-label="delete this restraint" title="delete">✕</button></div>`).join('');
  };
  // not through run(): a restraint change is not an edit and must not be dropped while another request is busy
  const rcall = async (op, body = {}, label = 'Restraints') => { try { await open(); const out = await call(op, body); drawRestraints(out.restraints); return out; } catch (e) { msg(`${label}: ${e.message}`, true); return null; } };
  Q('#mzrlist').addEventListener('change', e => {
    const f = e.target.dataset.f, row = e.target.closest('[data-rid]'); if (!f || !row) return;
    rcall('restraint_change', {id: +row.dataset.rid, [f]: +e.target.value});
  });
  Q('#mzrlist').addEventListener('click', e => { const b = e.target.closest('[data-del]'); if (b) rcall('restraint_delete', {id: +b.dataset.del}); });
  Q('#mzr-ref').onchange = e => rcall('restraint_reference', {on: e.target.checked, weight: +Q('#mzr-refw').value});
  Q('#mzr-refw').onchange = e => rcall('restraint_reference', {weight: +e.target.value});
  Q('#mzr-refw').oninput = e => { Q('#mzr-refv').textContent = `${e.target.value}×`; };
  Q('#mzr-ss').onchange = e => rcall('restraint_ss', {on: e.target.checked, weight: +Q('#mzr-ssw').value}).then(o_ => { if (o_ && e.target.checked) msg(`${o_.restraints.ss} helix / strand H-bonds held at 2.9 Å in every refinement`); });
  Q('#mzr-ssw').onchange = e => { if (Q('#mzr-ss').checked) rcall('restraint_ss', {on: true, weight: +e.target.value}); };
  Q('#mzr-ssw').oninput = e => { Q('#mzr-ssv').textContent = `${e.target.value}×`; };
  let pickBond = false, pickT = null;                 // the two atoms picked make a bond (Bond), not a distance restraint;
  const setPick = (v, bond = false) => { pickR = v ? [] : null; pickBond = !!v && bond; pickT = v ? T_() : null;   // pickT: the trace they index
    Q('#mzr-add').classList.toggle('on', !!v && !bond); Q('#mzr-add').setAttribute('aria-pressed', !!v && !bond);
    Q('#mzr-bond').classList.toggle('on', !!v && bond); Q('#mzr-bond').setAttribute('aria-pressed', !!v && bond);
    host.classList.toggle('mz-tug', !!v); if (v) { msg(`Click the first atom of the ${bond ? 'bond' : 'restraint'} (Esc stops)`); open().then(() => atomInfo()).catch(() => {}); } };
  Q('#mzr-add').onclick = () => setPick(!pickR);
  Q('#mzr-bond').onclick = () => setPick(!(pickR && pickBond), true);
  // the bonds made (op links): a line each with Remove
  let bondSeq = 0;                                    // (only the newest list is shown: an older answer has stale indices)
  const loadBonds = () => { const q = ++bondSeq; call('links').then(o_ => { if (q === bondSeq) drawBonds(o_.links || []); }).catch(() => {}); };
  const drawBonds = L => {
    Q('#mzr-bonds').textContent = L.length ? `${L.length} made` : '';
    Q('#mzr-bondl').innerHTML = L.map(b => `<div>${esc(b.a)} – ${esc(b.b)} · ${esc(b.kind)} ${b.target != null ? `${num(b.target, 2)} Å` : ''}${b.d != null ? ` (now ${num(b.d, 2)})` : ''} <a href="#" data-li="${b.i}">Remove</a></div>`).join('');
    Q('#mzr-bondl').querySelectorAll('[data-li]').forEach(x => x.onclick = e => { e.preventDefault(); bondEdit('link_remove', {index: +x.dataset.li}, 'Remove bond'); });
  };
  const bondEdit = (op, body, label) => run(label, async () => {
    await closeOpen();
    bondSeq++;                                         // (a list request on its way is older than this edit's answer)
    const out = await call(op, body);
    traceOf(out);
    hist.push({what: out.what || label, res: []}); state(out.state || out); drawHist();
    const tail = afterEdit(out);
    drawBonds(out.links || []);
    msg(`${out.what || label}${tail} · Refine (R) pulls the atoms to it · Undo (Ctrl+Z) takes it back`); stats();
  });
  const pickAtom = a => {
    if (pickT && T_() !== pickT) {                     // (the atoms were renumbered in between: start again)
      setPick(true, pickBond); msg('The model changed since the first atom: click the first atom again', true); return; }
    pickR.push(a);
    if (pickR.length === 1) { msg(`${atomLabel(a)}: now click the second atom`); ov.marks(pins.map(x => ({atom: x, color: '#ffd23f'})).concat([{atom: a, color: '#50dc78'}])); return; }
    const [x, y] = pickR, bond = pickBond; setPick(false); sync();
    if (x === y) { msg('Two different atoms', true); return; }
    if (bond) { bondEdit('link_add', {a: x, b: y}, 'Bond'); return; }
    rcall('restraint_add', {a: x, b: y, sigma: +Q('#mzr-sig').value || 0.1}, 'Add restraint').then(o_ => {
      if (o_) { const u = o_.restraints.user[o_.restraints.user.length - 1]; msg(`Restraint ${atomLabel(x)} – ${atomLabel(y)} at ${num(u.d0, 2)} Å (σ ${u.sigma}): change the target in the list; every refinement uses it`); if (!Q('#mzrs').checked) Q('#mzrs').checked = true; }
    });
  };
  // ------------------------------------------------------------------ measure: distance, angle, torsion
  const XA = (T, i) => [0, 1, 2].map(k => T.xyz[3 * i + k] * (T.apix || 1));
  const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const measValue = (T, A) => {
    const P = A.map(i => XA(T, i));
    if (A.length === 2) return Math.hypot(...sub3(P[0], P[1]));
    if (A.length === 3) { const u = sub3(P[0], P[1]), v = sub3(P[2], P[1]);
      return Math.acos(Math.max(-1, Math.min(1, dot3(u, v) / Math.max(1e-9, Math.hypot(...u) * Math.hypot(...v))))) * 180 / Math.PI; }
    // the dihedral angle about P1 - P2 (IUPAC sign: clockwise seen along P1 -> P2 is positive)
    const b0 = sub3(P[0], P[1]), b1r = sub3(P[2], P[1]), b2 = sub3(P[3], P[2]), L = Math.max(1e-9, Math.hypot(...b1r));
    const b1 = b1r.map(x => x / L), v = sub3(b0, b1.map(x => x * dot3(b0, b1))), w = sub3(b2, b1.map(x => x * dot3(b2, b1)));
    return Math.atan2(dot3(cross3(b1, v), w), dot3(v, w)) * 180 / Math.PI;
  };
  const measText = (T, A) => { const v = measValue(T, A); return A.length === 2 ? `${v.toFixed(2)} Å` : `${v.toFixed(1)}°`; };
  const measDraw = () => {
    const T = T_(), el = Q('#mzml'); if (!el) return;
    meas = meas.filter(m => m.n_atoms === T.n_atoms);
    el.innerHTML = meas.map((m, k) => `<div class="mz-mi"><span>${esc(['', '', 'distance', 'angle', 'torsion'][m.atoms.length])}</span>
      <span class="mz-ma">${m.atoms.map(i => esc(atomLabel(i))).join(' – ')}</span><b>${esc(measText(T, m.atoms))}</b>
      <button type="button" class="quiet" data-mx="${k}" aria-label="remove this measurement">✕</button></div>`).join('');
    el.querySelectorAll('[data-mx]').forEach(b => b.onclick = () => { meas.splice(+b.dataset.mx, 1); measRev++; envKey = ''; measDraw(); });
  };
  const measDashes = (T, out) => {
    const add = (A, col, partial) => {
      for (let k = 0; k + 1 < A.length; k++) {
        const mid = A.length === 2 ? undefined : k === 1 ? measText(T, A) : false;   // (an angle / torsion: on its 2nd segment)
        out.dashes.push({a: A[k], b: A[k + 1], color: col, width: 1.8, dash: partial ? [2, 3] : [6, 3],
                         label: partial ? false : mid});
      }
    };
    if (!Q('#mzmon').checked) return;                  // (Exemplar's Measure chip off: kept, not drawn)
    for (const m of meas) if (m.n_atoms === T.n_atoms) add(m.atoms, '#ffd23f', false);
    if (pickM && pickM.length > 1) add(pickM, '#ffe9a0', true);
  };
  const setMeasure = v => {
    pickM = v ? [] : null; Q('#mzm-go').classList.toggle('on', !!v); Q('#mzm-go').setAttribute('aria-pressed', !!v);
    host.classList.toggle('mz-tug', !!v); envKey = '';
    if (v) { if (pickR) setPick(false); msg(`Measure ${['', '', 'a distance', 'an angle', 'a torsion'][measK]}: click ${measK} atoms (Esc stops)`); open().then(() => atomInfo()).catch(() => {}); }
    ov.marks(pins.map(x => ({atom: x, color: '#ffd23f'})));
  };
  const pickMeasure = a => {
    if (pickM.length && pickM[pickM.length - 1] === a) return;
    pickM.push(a);
    ov.marks(pins.map(x => ({atom: x, color: '#ffd23f'})).concat(pickM.map(x => ({atom: x, color: '#ffe9a0'}))));
    envKey = '';
    if (pickM.length < measK) { msg(`${atomLabel(a)}: ${measK - pickM.length} more atom${measK - pickM.length > 1 ? 's' : ''}`); return; }
    const T = T_(), m = {atoms: pickM.slice(), n_atoms: T.n_atoms};
    meas.push(m); measRev++; pickM = [];
    msg(`${m.atoms.map(atomLabel).join(' – ')}: ${measText(T, m.atoms)} (click ${measK} more atoms for another; Esc stops)`);
    ov.marks(pins.map(x => ({atom: x, color: '#ffd23f'}))); measDraw();
  };
  Q('#mzm-go').onclick = () => setMeasure(!pickM);
  Q('#mzm-clr').onclick = () => { meas = []; measRev++; envKey = ''; measDraw(); if (pickM) pickM = []; };
  Q('#mzmk').querySelectorAll('[data-mk]').forEach(b => b.onclick = () => {
    measK = +b.dataset.mk; Q('#mzmk').querySelectorAll('[data-mk]').forEach(x => { const on = x === b; x.classList.toggle('on', on); x.setAttribute('aria-checked', on); });
    if (pickM) { pickM = []; setMeasure(true); }
  });
  const startGhost = async () => {
    sghostBusy = true; const ver = geomVer;
    try {
      const g = await call('start_ghost', {moved_a: 1.0});
      sghost = g; sghostVer = ver;
      const el = Q('#mzghl'), mv = g.moved || [];
      el.innerHTML = !mv.length ? '<span class="muted">No residue moved more than 1 Å since the job.</span>'
        : `<b>${mv.length} residue${mv.length > 1 ? 's' : ''}</b> moved more than 1 Å since the job:<ul class="mz-wl">${mv.slice(0, 40).map(x =>
          `<li><a href="#" data-gr="${x.residue}">${esc(String(x.key).replace(/:/g, ' '))}</a> <span class="muted">${num(x.d, 1)} Å</span></li>`).join('')}${mv.length > 40 ? `<li class="muted">and ${mv.length - 40} more</li>` : ''}</ul>`;
      el.querySelectorAll('[data-gr]').forEach(a => a.onclick = e => { e.preventDefault(); if (c.go) c.go(+a.dataset.gr); });
    } catch (e) { /* the worker is starting: the next tick asks again */ }
    finally { sghostBusy = false; }
  };
  Q('#mzgh').addEventListener('change', () => { if (!Q('#mzgh').checked) Q('#mzghl').innerHTML = ''; else sghostVer = -1; });
  const envSave = () => { envKey = ''; Q('#mzenvo').hidden = !Q('#mzenv').checked;
    try { localStorage.setItem('celeris-mr-overlays', JSON.stringify({x: Q('#mzx').checked, e: Q('#mzenv').checked, r: Q('#mzrs').checked, g: Q('#mzng').checked, o: envOpts()})); } catch (e) { /* private window */ } };
  ['#mzx', '#mzenv', '#mzrs', '#mzng', '#mzes', '#mzeh', '#mzec', '#mzet', '#mzed', '#mzea'].forEach(id => { Q(id).onchange = envSave; });
  const aaToggle = () => { Q('#mzea').checked = !Q('#mzea').checked; if (Q('#mzea').checked && !Q('#mzenv').checked) Q('#mzenv').checked = true; envSave();
    msg(Q('#mzea').checked ? 'All atoms: hydrogens drawn near the centre, H-bonds and clashes by MolProbity\'s rules (Shift+H)' : 'All atoms off: heavy-atom environment'); };
  Q('#mzea-cs').onclick = async () => {
    const el = Q('#mzeal'); el.textContent = 'Placing hydrogens and counting clashes…';
    try { await open(); const o_ = await call('clashscore');
      el.innerHTML = `<b>Clashscore ${num(o_.clashscore, 2)}</b> (MolProbity's definition): ${o_.clashscore_clashes} clashes ≥ 0.4 Å among ${o_.clashscore_atoms} atoms with ${o_.hydrogens_placed} hydrogens placed${o_.hydrogens_missing ? `; none on ${o_.hydrogens_missing.length} residue${o_.hydrogens_missing.length === 1 ? '' : 's'} without a dictionary (${esc(o_.hydrogens_missing.slice(0, 4).join(', '))})` : ''}`
        + (o_.worst && o_.worst.length ? `<div>${o_.worst.slice(0, 12).map((w, k) => `<a href="#" data-aa="${k}" title="go there">${esc(w.a)} – ${esc(w.b)} ${num(w.overlap, 2)} Å</a>`).join(' · ')}</div>` : '');
      el.querySelectorAll('[data-aa]').forEach(a => a.onclick = e => { e.preventDefault(); const w = o_.worst[+a.dataset.aa];
        if (ov.centreAt) ov.centreAt(w.at, {span_a: 10}); if (!Q('#mzea').checked) aaToggle(); });
    } catch (e) { el.textContent = ''; msg(`Clashscore: ${e.message}`, true); }
  };
  Q('#mzea-w').onclick = async () => {
    const el = Q('#mzeal'); el.textContent = 'Writing the model with hydrogens…';
    try { await open(); const o_ = await call('write_hydrogens'); const nm = (o_.path || '').split('/').pop();
      el.innerHTML = `With hydrogens (${o_.hydrogens} of ${o_.atoms} atoms): <a href="${withProject('/api/project/file?path=' + encodeURIComponent(o_.path))}&download=1&name=${encodeURIComponent(nm)}" download="${esc(nm)}" title="${esc(o_.path)}">${esc(nm)}</a>`;
    } catch (e) { el.textContent = ''; msg(`Write with H: ${e.message}`, true); }
  };
  Q('#mzgh').addEventListener('change', envSave);
  Q('#mzmon').addEventListener('change', () => { envKey = ''; if (!Q('#mzmon').checked && pickM) setMeasure(false); });
  try { const v = JSON.parse(localStorage.getItem('celeris-mr-overlays') || 'null'); if (v) { Q('#mzx').checked = !!v.x; Q('#mzenv').checked = !!v.e; Q('#mzrs').checked = !!v.r; if (v.g !== undefined) Q('#mzng').checked = !!v.g;
    const o = v.o || {}; if (o.scope && [...Q('#mzes').options].some(x => x.value === o.scope)) Q('#mzes').value = o.scope;
    if (o.hbonds !== undefined) Q('#mzeh').checked = !!o.hbonds; if (o.clashes !== undefined) Q('#mzec').checked = !!o.clashes;
    if (o.contacts !== undefined) Q('#mzet').checked = !!o.contacts; if (o.contact_a) Q('#mzed').value = String(o.contact_a);
    if (o.all !== undefined) Q('#mzea').checked = !!o.all; } } catch (e) { /* none */ }
  Q('#mzenvo').hidden = !Q('#mzenv').checked;
  // ------------------------------------------------------------------ buttons and keys
  try { const kv = localStorage.getItem('celeris-mz-continue'); if (kv !== null) Q('#mzcontinue').checked = kv === '1'; } catch (e) { /* default on */ }
  Q('#mzcontinue').onchange = e => { try { localStorage.setItem('celeris-mz-continue', e.target.checked ? '1' : '0'); } catch (x) { /* no storage */ } };
  Q('#mzrun').onclick = () => startLive('sphere');
  Q('#mzt-sph').onclick = () => startLive('sphere');
  Q('#mzt-chain').onclick = () => startLive('chain');
  Q('#mzt-all').onclick = () => startLive('all');
  Q('#mzb-mut').onclick = () => build('mutate', `Mutate to ${Q('#mzb-to').value}`, {to: Q('#mzb-to').value});
  Q('#mzb-repl').onclick = () => {
    const code = Q('#mzb-ccd').value.trim(); if (!code) { msg('Give the residue code (SEP, CRO) or a .cif file', true); return; }
    const rs = (range || []).filter(r => r >= 0); let r1, r2;
    if (rs.length) { r1 = Math.min(...rs); r2 = Math.max(...rs); } else { r1 = r2 = one(); if (r1 < 0) return; }
    const f = /[./\\]/.test(code);
    build('replace_residues', `Replace by ${code}`, {residues: [r1, r2], code: f ? '' : code, path: f ? code : ''}, false);
  };
  Q('#mzb-add').onclick = () => build('add_residue', 'Add residue', {by_sequence: true, fasta: seqOf()});
  Q('#mzb-cis').onclick = () => build('cis_trans', 'Cis ↔ trans');
  Q('#mzb-delr').onclick = () => build('delete_residue', 'Delete residue');
  Q('#mzb-dels').onclick = () => build('delete_side_chain', 'Delete side chain');
  // deleting many residues at once (op delete_residues: one edit, one undo): a list (the range / Exemplar's selection) or chains
  const chainOfTi = r => String(((trace.residues || {}).key || [])[r] ?? '').split(':')[0];
  const deleteResidues = list => {
    list = (list || []).filter(r => r >= 0);
    if (!list.length) { msg('Choose a range first: click a residue, then Shift-click another (strip, sequence or view)', true); return; }
    const a = resName(list[0]), b = resName(list[list.length - 1]);
    return build('delete_residues', list.length === 1 ? `Delete ${a}` : `Delete ${list.length} residues (${a} – ${b})`, {residues: list}, false);
  };
  const deleteChains = chains => {
    if (!chains || !chains.length) { const r = one(); if (r < 0) return; chains = [chainOfTi(r)]; }
    return build('delete_residues', `Delete chain${chains.length > 1 ? 's' : ''} ${chains.join(', ')}`, {chains}, false);
  };
  Q('#mzb-delg').onclick = () => deleteResidues(range);
  // labels (op relabel): the range (strip / sequence / Exemplar's selection), else the chosen residue's chain - or, for
  // occupancy and B, the chosen residue
  const relabel = (label, body, chainWide) => {
    const list = (range || []).filter(r => r >= 0);
    if (list.length) return build('relabel', label, Object.assign({residues: list}, body), false);
    const r = one(); if (r < 0) return;
    return build('relabel', label, Object.assign(chainWide ? {chains: [chainOfTi(r)]} : {residues: [r]}, body), false);
  };
  const numIn = id => { const v = Q(id).value.trim(); return v === '' ? null : Number(v); };
  Q('#mzl-chb').onclick = () => { const c = Q('#mzl-ch').value.trim(); if (!c) { msg('Type the new chain ID first', true); return; }
    relabel(`Chain ID ${c}`, {chain: c}, true); };
  Q('#mzl-off').onclick = () => { const v = numIn('#mzl-num'); if (v === null || !Number.isInteger(v)) { msg('Type how much to add to the numbers (e.g. 1 or -3)', true); return; }
    relabel(`Numbers ${v >= 0 ? '+' : ''}${v}`, {offset: v}, true); };
  Q('#mzl-start').onclick = () => { const v = numIn('#mzl-num'); if (v === null || !Number.isInteger(v)) { msg('Type the first number', true); return; }
    relabel(`Numbered from ${v}`, {start: v}, true); };
  Q('#mzl-ob').onclick = () => { const o_ = numIn('#mzl-occ'), b_ = numIn('#mzl-b');
    if (o_ === null && b_ === null) { msg('Type an occupancy and / or a B first', true); return; }
    relabel([o_ !== null ? `occupancy ${o_}` : '', b_ !== null ? `B ${b_}` : ''].filter(Boolean).join(', ').replace(/^./, x => x.toUpperCase()), {occ: o_, b: b_}, false); };
  Q('#mzb-delc').onclick = () => deleteChains(null);
  Q('#mzb-scz').onclick = () => build('build_side_chains', 'Build side chains in the zone', {scope: 'zone', diameter_a: diameter()});
  Q('#mzb-sca').onclick = () => build('build_side_chains', 'Build side chains in the model', {scope: 'all'}, false);
  Q('#mzb-sugar').onclick = () => build('add_sugar', 'Add sugar', {sugar: Q('#mzb-sug').value, atom: Q('#mzb-sat').value, tree: Q('#mzb-tree').value});
  Q('#mzb-next').onclick = () => build('next_sugar', 'Next sugar', {tree: Q('#mzb-tree').value});
  Q('#mzb-gly').onclick = () => build('build_glycan', 'Build tree', {tree: Q('#mzb-tree').value});
  Q('#mzb-gp').onclick = () => glycanWalk('parent');
  Q('#mzb-gc').onclick = () => glycanWalk('child');
  Q('#mzb-gb').onclick = () => glycanWalk('next');
  Q('#mzb-find').onclick = findWaters;
  Q('#mzb-addw').onclick = addWaters;
  Q('#mzb-place').onclick = place;
  Q('#mzvsave').onclick = saveVersion;
  Q('#mzt-reg').onclick = () => startLive('sphere', {regularize: true});
  Q('#mzt-ann').onclick = anneal;
  Q('#mzt-rbz').onclick = () => rigid('zone');
  Q('#mzt-rbc').onclick = () => rigid('chain');
  Q('#mzt-flx').onclick = () => flexFit('zone');
  Q('#mzt-flc').onclick = () => flexFit('chain');
  Q('#mzt-swg').onclick = () => swing(live && live.swing ? 1 : 0);
  Q('#mzt-swn').onclick = () => swing(1);
  Q('#mzt-fit').onclick = () => rotamer('best');
  Q('#mzt-rp').onclick = () => rotamer(-1);
  Q('#mzt-rn').onclick = () => rotamer(1);
  Q('#mzt-flip').onclick = () => tool('pepflip');
  Q('#mzt-rub').onclick = () => tool('backrub');
  Q('#mzt-reb').onclick = () => rebuild(live && live.rebuild ? 1 : 0);
  Q('#mzt-rbn').onclick = () => rebuild(1);
  Q('#mztug').onclick = () => setTug(!tugOn);
  Q('#mzacc').onclick = accept;
  Q('#mzout').addEventListener('click', e => { const b = e.target.closest('[data-ask]'); if (!b) return;
    if (b.dataset.ask === 'acc') Q('#mzacc').click(); else Q('#mzrej').click(); });
  Q('#mzrej').onclick = reject;
  Q('#mzstop').onclick = stopRun;
  Q('#mzundo').onclick = () => undoRedo('undo');
  Q('#mzredo').onclick = () => undoRedo('redo');
  Q('#mzsave').onclick = save;
  Q('#mzunpin').onclick = () => run('Unpin', async () => { const out = await call('unpin_all'); pins = []; state(out.state || out); msg('Every atom free again'); });
  // what each key does (keys below, and the Tools card's buttons named with their key: fromButton = the chosen residue,
  // a key = the residue under the pointer, else the one nearest the centre)
  const actions = (S, fromButton) => {
    const at = () => { if (range.length) return -1; if (fromButton) { const t = target(); if (t) return t.residues[0]; } return atPointer(); };
    const near = (r, d) => { const L = []; for (let i = r - d; i <= r + d; i++) if (i >= 0) L.push(i); return L; };
    const refineAt = (dia, span = 0) => { const r = at(); if (r === -2) return; startLive('sphere', r >= 0 ? {residues: span ? near(r, span) : [r], diameter_a: dia} : {diameter_a: dia}); };
    const fill = () => { const r = one(); if (r < 0) return; const t = resName(r).trim().split(/\s+/).pop();
      build('mutate', `Fill ${resName(r)}`, {to: t}); };
    const water = refine => {
      Q('#mzb-ion').value = 'HOH';
      const k = siteAtCentre(), s_ = k >= 0 ? wShown[k] : null, was = wSites;
      const done = s_ ? build('add_waters', 'Add a water', {points: [s_.point], vox: false}, false).then(out => {
        if (out && wSites === was) waterPlaced(out.placed || [s_.point], k, refine);
        return out; }) : place();
      if (refine) done.then(out => { if (out && !busy) refineAt(4); });
    };
    return S ? {r: () => refineAt(9), b: () => { const r = at(); if (r !== -2) startLive('sphere', Object.assign({regularize: true, diameter_a: 9}, r >= 0 ? {residues: [r]} : {})); },
                j: () => Q('#mzt-rbz').click(), d: () => Q('#mzt-flc').click(), e: () => Q('#mzt-tor').click(), u: () => setMove(!moveOn), p: () => Q('#mzimg').click(), k: () => Q('#mzb-dels').click(), w: () => water(true), q: () => Q('#mzt-rn').click(),
                n: () => walk(-1), h: () => aaToggle(), m: () => setMeasure(!pickM), g: () => { Q('#mzgh').click(); msg(Q('#mzgh').checked ? 'Starting model shown (Shift+G)' : 'Starting model hidden'); }, l: () => Q('#mzb-gly').click(), i: () => Q('#mzb-gc').click(), y: () => Q('#mzt-reb').click(), z: () => Q('#mzt-swg').click(), s: () => ssForm(), x: () => ssBreak(),
                Delete: () => c.deleteSelection ? c.deleteSelection() : Q('#mzb-delg').click()}   // (Shift+Delete: the range / Exemplar's selection)
      : {r: () => refineAt(0), x: () => refineAt(0), t: () => refineAt(0, 1), h: () => refineAt(4),
         j: () => Q('#mzt-fit').click(), d: () => Q('#mzt-flx').click(), q: () => Q('#mzt-flip').click(), k: fill, y: () => Q('#mzb-add').click(), w: () => water(false),
         m: () => Q('#mzb-mut').click(), a: accept, e: () => { Q('#mzenv').click(); msg(Q('#mzenv').checked ? 'Environment distances on (E)' : 'Environment distances off'); }, o: nextCopy, c: () => { Q('#mzx').click(); msg(Q('#mzx').checked ? 'Crosshair shown (C)' : 'Crosshair hidden (C shows it)'); }, v: () => { Q('#mzng').click(); msg(Q('#mzng').checked ? 'NCS copies shown (V)' : 'NCS copies hidden (V shows them)'); }, u: () => setTug(!tugOn), n: () => walk(1), p: () => walk(-1),
         g: () => (blobs && blobVer === geomVer ? goBlob(blobK + 1) : findBlobs(1)), Delete: () => Q('#mzb-delr').click(),
         ',': () => rotamer(-1), '.': () => rotamer(1), l: () => Q('#mzb-next').click(), i: () => Q('#mzb-gp').click(), b: () => Q('#mzb-gb').click(), s: suggested,
         z: () => { if (c.superpose) c.superpose(); else { const f = Q('#mzrf-file'); if (f) { f.focus(); msg('Reference model: its file, then Overlay (superposed by sequence)'); } } }};
  };
  // the keys card: every gesture and key, over the view (Keys button or ?; Esc or ? again closes it)
  const KEYCARD = [
    ['Refine (Accept keeps it)', [['r  x', 'the residue (under the pointer, else nearest the centre)'], ['t', 'three residues in a row: the residue and its two neighbours'],
      ['h', 'the residue and every residue with an atom within 2 Å of its centre'], ['Shift+R', 'a 9 Å sphere'], ['Shift+B', 'regularize a 9 Å sphere (geometry only)'],
      ['Shift+J', 'rigid-body fit of the zone: rotation and shift into the map'], ['d', 'flexible fit: the strip\'s range (or the zone) pulled into the map from several Å'], ['Shift+D', 'flexible fit of the chain'], ['Shift+Z', 'swing a chain end about its anchor into its density (from the residue to the chain end; again: the next placement)'], ['Enter  a', 'accept'], ['Esc', 'reject / stop'], ['u', 'tug mode: a plain drag that starts on an atom pulls it']]],
    ['Side chains and backbone', [['j', 'auto-fit rotamer'], [',  .', 'previous / next rotamer'], ['Shift+Q', 'next rotamer'], ['q', 'pepflip'],
      ['k', 'fill a partial side chain'], ['Shift+K', 'delete the side chain'], c.root ? ['Torsions', 'the residue\'s torsions as sliders (chi angles; a ligand\'s rotatable bonds): the Torsions button (Shift+E selects the helix / strand / loop here)'] : ['Shift+E', 'the residue\'s torsions as sliders (chi angles; a ligand\'s rotatable bonds)'], ['Shift+U', 'move mode: drag an atom to move its zone, Shift-drag turns it'], ['Shift+P', 'save the view as a PNG image'], ['Shift+H', 'all atoms: hydrogens drawn near the centre, H-bonds and clashes by MolProbity\'s rules'], ['Shift+Y', 'rebuild the residue ± 2 (or the range) with its ends held; again: the next candidate']]],
    ['Build', [['m', 'mutate to the chosen type'], ['y', 'add a terminal residue'], ['Delete  Ctrl+D', 'delete the residue'],
      ['Shift+Delete', c.root ? 'delete the selection (range, element, domain or chain; else the residue)' : 'delete the range (click a residue, Shift-click another)'],
      ['Ctrl+Delete', 'delete the residue\'s whole chain (with its waters and ligands)'], ['Ctrl+Z', 'undo: a deleted range or chain comes back as one edit'],
      ['w', 'water at the centre'], ['Shift+W', 'water + refine'], ['Shift+M', 'measure: click 2 / 3 / 4 atoms for a distance / angle / torsion (the kind under Around the centre)'], ['Shift+G', 'the starting model (the job\'s, before the edits) as a ghost, with the residues that moved > 1 Å'], ['g', 'go to the next blob of density the model does not explain (Build > Blobs; the first g finds them)'],
      ['Shift+S', 'form a disulfide: the chosen cysteine and the partner in the Disulfide list (default: the nearest free one that can reach it), then refined'],
      ['Shift+X', 'break the chosen cysteine\'s disulfide, then refined'],
      ['z', c.root ? 'superpose: the selection (or the chain) compared with another chain, model file, PDB entry or job - RMSD, TM-score, the other drawn over it, coloured by deviation; or moved onto it as one edit' : 'the Reference model: superposed by sequence and drawn over this one']]],
    ['Glycans (Emsley &amp; Crispin 2018)', [['l', 'next sugar of the tree on the chosen Asn / sugar'], ['Shift+L', 'build the tree: next sugar until the map supports none'],
      ['i', 'parent sugar (toward the protein)'], ['Shift+I', 'first child sugar'], ['b', 'next branch']]],
    ['Move around', [['Shift+V', 'labels shown / hidden (residues, measurements, the notes over the view; saved images too)'], ['Space  Shift+Space', 'next / previous residue, centred'], ['n  p', 'next / previous problem'], ['Shift+N', 'previous problem'], ['s', 'the chosen problem\'s fix to try first (highlighted in its row)'],
      ['o', 'the same residue in the next NCS copy'], ['Ctrl+G', 'go to a residue (chain and number)'], ['Backspace', 'back to the last spot'], ['e', 'environment distances (H-bonds, too close, contacts)'], ['c', 'crosshair shown / hidden (as Coot)'], ['v', 'NCS copies shown / hidden'], ['Ctrl+Z  Ctrl+Y', 'undo / redo'],
      ['+  -', 'map level up / down (as Coot)'], ['Shift+A  Home', 'show all: the whole structure again (the Show all button)'], ['f', 'focus: only the view and this panel (f again: everything back)']]],
    ...(c.root ? [['Select what the tools take (Exemplar)', [['Shift-click  Alt-click', 'a range: from the chosen residue to this one, one chain'], ['Shift+E', 'the helix / strand / loop of the residue'],
      ['Shift+O', 'its structural domain'], ['Shift+C', 'its chain'], ['r  d  Shift+J', 'refine / morph / rigid fit the selection'], ['Shift+T', 'loop refine: the residue ± 4 (again: wider)'], ['Esc', 'clear the selection']]]] : []),
    ['Mouse (as Coot: Emsley et al. 2010)', [['left-drag', 'turn'], ['right-drag', 'zoom'], ['middle-drag  Shift-drag', 'move'], ['wheel', 'map level'], ['Shift / Ctrl + wheel', 'zoom'],
      ['click', 'choose a residue'], ['double-click', 'centre on it'], ['Ctrl-drag an atom', 'pull it (a refinement runs)'], ['Ctrl+Shift-click', 'pin an atom']]],
    ['Touchpad mode (the Touchpad button on the view)', [['one-finger drag', 'turn'], ['two-finger scroll', 'move'], ['pinch', 'zoom'],
      ['Alt + two-finger scroll', 'map level (or + / -)'], ['tap  double tap', 'choose / centre'], ['Ctrl + drag an atom  u', 'pull it / tug mode'],
      ['Shift + scroll  Shift + pinch', 'slab: through the map / thickness']]]];
  let kc = null;
  const keyCard = () => {
    if (kc) { kc.remove(); kc = null; return; }
    kc = document.createElement('div'); kc.className = 'mz-kc'; kc.setAttribute('role', 'dialog'); kc.setAttribute('aria-label', 'editor keys');
    kc.innerHTML = `<button type="button" class="x" title="close (Esc or ?)">✕</button>` + KEYCARD.map(([h, rows]) => `<h4>${h}</h4><div class="kg">${rows.map(([k, w]) =>
      `<span>${k.split(/  /).map(x => `<kbd>${x}</kbd>`).join(' ')}</span><span>${w}</span>`).join('')}</div>`).join('');
    kc.querySelector('.x').onclick = keyCard;
    host.appendChild(kc);
    placeCard();
  };
  // the card between the bars over the view (the display bar, Exemplar's location chip at the top; the edit bar, the
  // edit card and chips at the foot) and inside the window, scrolling in itself: drawn at top 8 px it sat under the
  // display bar (its first lines hidden on Exemplar and on narrow windows)
  const KC_TOP = '.mr-vtools, .v3.mr-qbar, .ex-disp, .ex-loc', KC_FOOT = '.mz-bar, .mr-edbar, .ex-ecard, .ex-run, .ex-chips';
  const placeCard = () => {
    if (!kc) return;
    const H = host.getBoundingClientRect(), box = host.closest('.ex-view') || host;
    const vis = e => e && e !== kc && !e.hidden && !e.closest('[hidden]') && getComputedStyle(e).display !== 'none' && e.getBoundingClientRect().height > 0;
    const left = H.right - 8 - Math.min(560, H.width - 16), right = H.right - 8;
    const across = R => R.right > left && R.left < right;
    let top = Math.max(H.top, 0) + 8, foot = Math.min(H.bottom, window.innerHeight) - 8;
    for (const e of box.querySelectorAll(KC_TOP)) {
      const R = e.getBoundingClientRect();
      if (vis(e) && across(R) && R.top < H.top + H.height / 2) top = Math.max(top, R.bottom + 8);
    }
    for (const e of box.querySelectorAll(KC_FOOT)) {
      const R = e.getBoundingClientRect();
      if (vis(e) && across(R) && R.top > H.top + H.height / 2) foot = Math.min(foot, R.top - 8);
    }
    if (foot - top < 160) { top = Math.max(H.top, 0) + 8; foot = Math.min(H.bottom, window.innerHeight) - 8; }   // (no room between: over the bars)
    kc.style.top = `${Math.round(top - H.top)}px`;
    kc.style.bottom = 'auto';
    kc.style.maxHeight = kc.style.height = `${Math.max(120, Math.round(foot - top))}px`;
  };
  window.addEventListener('resize', placeCard);
  if (window.ResizeObserver) { cardRo = new ResizeObserver(placeCard); cardRo.observe(host); }
  Q('#mzkeys').onclick = keyCard;
  pane.querySelectorAll('[data-key]').forEach(b => b.onclick = () => { const f = actions(b.dataset.shift === '1', true)[b.dataset.key]; if (f && !busy) f(); });
  const keys = e => {
    if (!alive) return;
    if (!document.contains(host)) { closeEditor(); return; }
    if (!shown) return;
    const tag = (e.target || {}).tagName || '';
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(tag) && !['range', 'checkbox', 'radio'].includes(e.target.type)) return;
    if (tag === 'BUTTON' && (e.key === 'Enter' || e.key === ' ')) return;          // a focused button's own click
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const stop = () => { e.preventDefault(); e.stopImmediatePropagation(); };
    if ((e.ctrlKey || e.metaKey) && !e.altKey) {
      if (k === 'z' && !e.shiftKey) { stop(); undoRedo('undo'); }
      else if (k === 'y' || (k === 'z' && e.shiftKey)) { stop(); undoRedo('redo'); }
      else if (k === 'd' && !e.shiftKey) { stop(); Q('#mzb-delr').click(); }          // delete residue (Coot 1, the tutorials)
      else if (k === 'Delete' && !e.shiftKey) { stop(); if (c.deleteChain) c.deleteChain(); else Q('#mzb-delc').click(); }   // the whole chain
      else if (k === 'g' && !e.shiftKey) { const g = document.querySelector('#mgoto') || document.querySelector('#mogr'); if (g) { stop(); g.focus(); g.select(); } }   // go to residue
      return;
    }
    if (e.altKey || e.metaKey) return;
    const open_ = !!(live || pending || stale);
    if (k === 'Enter') { if (open_) { stop(); accept(); } return; }
    if (k === 'Escape' && kc) { stop(); keyCard(); return; }
    if (k === 'Escape' && pickR) { stop(); const b = pickBond; setPick(false); msg(b ? 'Bond not made' : 'Restraint not added'); return; }
    if (k === 'Escape' && pickM) { stop(); setMeasure(false); msg('Measuring stopped (the measurements stay until Clear)'); return; }
    if (k === 'Escape') { if (open_) { stop(); reject(); } return; }          // nothing open: the page's Esc (the whole view)
    // Coot 0.9.8's keys (its template_key_bindings.py, Release-0.9.8.95) where it has one, the editor's own where it has
    // none: r / x the residue, t triple, h neighbours, R a 4.5 A sphere, B regularize a 4.5 A sphere, j auto-fit rotamer,
    // J jiggle (here: rigid body), q pepflip, k fill partial, K kill side chain, y add terminal residue, w / W water (+ refine),
    // Q the rotamers; Ctrl+D / Delete delete residue (Coot 1); u tug (Coot has none; t is triple refine there)
    if (k === '?') { stop(); keyCard(); return; }
    if (k === 'Backspace') return;                  // the page's Back (the view's last spot)
    const fn = actions(e.shiftKey, false)[k];
    if (fn) { stop(); fn(); }
  };
  document.addEventListener('keydown', keys, true);
  sync();
  ncsFetch();                       // (asked at once: before the editor's first requests take the browser's connections)
  envTick();
  return {
    // the difference map of the present model (op difference, cached per model version) for the map bar's second mesh:
    // {z_map (project path), z_rev, blobs, ...}; the blob list follows it
    async difference() {
      if (!(blobs && blobVer === geomVer)) { blobs = await call('difference', {}); blobVer = geomVer; blobK = -1; drawBlobs(); }
      return blobs;
    },
    get modelVersion() { return geomVer; },
    // a launched job's result in the editor (web/exjobs.js): its blobs as Build > Blobs' list and the difference layer
    // (the shape of op difference's answer; kept for this model version, so the layer shows it without a new analysis)
    setBlobs(out) { blobs = out; blobVer = geomVer; blobK = -1; drawBlobs();
      if (c.st && c.st._mapctl && c.st._mapctl.differenceChanged) c.st._mapctl.differenceChanged(out); },
    goBlob: k => goBlob(k),
    // a launched job's model as a ghost (op job_ghost's answer), null to clear
    jobGhost(g) { jghost = g && g.xyz ? g : null; jghostRev++; envKey = ''; },
    // a superposed model as the Reference ghost (op superpose's ghost: {xyz voxels, pairs}; wide: all of it, not only
    // near the centre); null to clear. Drawn while the Reference switch (#mzrf) is on
    superGhost(g, wide) { refGhost = g && g.xyz ? {xyz: Float32Array.from(g.xyz), pairs: Int32Array.from(g.pairs), wide: !!wide} : null;
      Q('#mzrf').checked = !!refGhost; Q('#mzrf').dispatchEvent(new Event('change', {bubbles: true})); envKey = ''; env(); },
    get superGhostOn() { return !!refGhost && Q('#mzrf').checked; },
    ligandRestraints: () => lrLoad(),
    get jobGhostOn() { return !!jghost; },
    // measurements by script (tests, scripting): atoms (2 / 3 / 4 trace indices) kept as a measurement; its text
    addMeasurement(atoms) { const T = T_(), A = (atoms || []).map(Number); if (A.length < 2 || A.length > 4 || A.some(i => !(i >= 0 && i < T.n_atoms))) return null;
      meas.push({atoms: A, n_atoms: T.n_atoms}); measRev++; envKey = ''; measDraw(); return measText(T, A); },
    measurements() { const T = T_(); return meas.filter(m => m.n_atoms === T.n_atoms).map(m => ({atoms: m.atoms.slice(), value: measValue(T, m.atoms), text: measText(T, m.atoms)})); },
    // the atom of residue ti named name (the worker's names; null before they came or when there is none)
    atomOf(ti, name) {
      const T = T_(); if (!ainfo || ainfoT !== T) { atomInfo().catch(() => {}); return null; }
      const nm = String(name).toUpperCase();
      for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === ti && String(ainfo.name[i]).trim().toUpperCase() === nm) return i;
      return null;
    },
    show(v) { shown = v; bar.hidden = !v; if (v) { open().catch(() => {}); envKey = ''; } else { if (tugOn) setTug(false); if (pickR) setPick(false); if (pickM) setMeasure(false); ov.overlay({cross: false, status: '', dashes: [], ghosts: []}); } },
    // a range from the strip (trace residue indices), [] to clear
    range(list) { range = list || []; ov.editResidues(live ? live.residues : pending ? pending.residues : []); sync(); if (range.length) msg(`${range.length} residues chosen (${resName(range[0])} – ${resName(range[range.length - 1])}): Refine (R)`); },
    chosen(ti) { if (shown) { glycanLine(ti); ssLine(ti); } if (ti !== probSel) { probSel = probs.has(ti) ? ti : -1; drawProblems(); if (shown && probSel >= 0 && !live && !pending) tellProblem(ti); } rot = rot && rot.residue === ti ? rot : null; if (!rot) Q('#mzrotn').textContent = 'rotamers'; if (torR >= 0 && ti !== torR && ti >= 0) torsionPanel(ti).catch(() => {}); if (shown && info) altLoad(ti); sync(); if (shown && info && !live) stats(); },
    get range_() { return range; },
    // the edited model's numbers without the tab: the worker started (or the running one) and its live numbers to onStats
    measure() { return open().then(() => stats()).catch(() => {}); },
    get pending() { return pending; },
    get live() { return live; },
    get problems() { return probs; },
    // a residue of the page's To check list: its problem chosen here with its tools (waits for the editor to start)
    problem(ti, why) { focusProblem(ti, why); },
    get info() { return info; },
    // for Exemplar's layout (web/exemplar.js): the same actions as the buttons and keys
    get busy() { return busy; },
    get stale() { return stale; },
    get hist() { return hist; },
    get rotamers() { return rot; },
    get tug() { return tugOn; },
    get macCtrlClick() { return macCtrl; }, set macCtrlClick(v) { macCtrl = !!v; },     // (tests: macOS's right-button Ctrl+click off a Mac)
    accept: () => accept(), reject: () => reject(), stop: () => stopRun(), undo: () => undoRedo('undo'), redo: () => undoRedo('redo'),
    save: () => save(), keys: () => keyCard(), rotamerAt: k => rotamer({at: k}), rotamerList: r => call('rotamers', {residue: r}),
    suggested: () => suggested(), fix: op => { if (!busy) fixNow(op); }, setTug: v => setTug(v),
    act: (key, shift = false) => { const f = actions(shift, true)[key]; if (f && !busy) f(); },
    // deletions of many residues (one edit each): trace residue indices, chain ids
    deleteResidues: list => deleteResidues(list), deleteChains: chains => deleteChains(chains),
    // side chains built (op build_side_chains): scope chain (the chosen residue's) or residues (list), as Build in zone / model
    buildSideChains: (scope, residues) => build('build_side_chains', `Build side chains ${scope === 'chain' ? 'in the chain' : 'in the selection'}`,
      scope === 'residues' ? {scope, residues: (residues || []).slice()} : {scope}, scope !== 'residues'),
    // these residues refined together (Exemplar's loop key): a zone of exactly them, running until Accept
    refineResidues: list => { if (!busy && list && list.length) startLive('sphere', {residues: list.slice(), diameter_a: 0}); },
    call: (op, body) => call(op, body), message: (t, err) => msg(t, err),
    // a proposal drawn over the model ({xyz (voxels), pairs, color, alpha}; null: none) until the next call
    preview: g => { extGhost = g || null; env(); },
    // Versions from outside (Structor's stage models loaded: exjobs.js): the list redrawn; a version shown / hidden beside
    // the working model in its colour; a version restored as the working model (one edit; ask: confirm first)
    versionsChanged(list) { if (list) { vlist = list; drawVersions(); } else versions(); },
    showVersion: (id, on) => showVersion(+id, !!on),
    versionShown: id => ghostsOn.has('v' + id),
    restoreVersion: (id, ask = true) => restoreVersion(+id, ask),
    get versions() { return vlist.slice(); },
    // any other model drawn whole beside the working one ({xyz (voxels, flat), pairs (flat), color}; null: off), by key
    overlayModel: (key, g) => setGhost(String(key), g),
    overlayShown: key => ghostsOn.has(String(key)),
    // an answer of a direct call that changed the model (a version restored, residues restored): the view, the state,
    // the problems and the numbers follow as after Undo
    applied: out => { if (!out) return; if (!traceOf(out) && out.atoms && out.atoms.length) ov.moveAtoms(out.atoms, out.xyz, {ribbon: true});
      if (out.versions) { vlist = out.versions; drawVersions(); } else versions();
      if (out.restored && typeof out.restored === 'object') hist.push({what: `restore ${out.restored.name}`, res: []}); else if (out.what) hist.push({what: out.what, res: []});
      state(out.state || out); drawHist(); if (out.checking) { markChecking(true); followCheck(out.checking); }
      else if (out.problems) setProblems(out.problems.items, out.problems.counts, !!(out.restored && typeof out.restored === 'object')); stats(); },
    restraintsNow: () => rlist, ncsNow: () => ncs, get ncsAt() { return ncsAt; },
    // the map to refine against ({key, b}: modelmap.js; null: no wish, the editor keeps its own record); applied now when the
    // editing process runs, else when it opens (an undoable edit either way)
    setMap(t) { wantMap = t ? {key: t.key || 'job', b: Math.round(+t.b || 0)} : null; return applyMap().catch(() => null); },
    // the Maps panel's "Refine against": applied now when the editing process runs ({target, entry}; a refusal throws, e.g.
    // an open edit or a use_half job's other map), else kept and applied when it opens ({deferred: true})
    async chooseTarget(t) { wantMap = {key: t.key || 'job', b: Math.round(+t.b || 0)}; if (!info) return {deferred: true}; return applyMap(); },
    get target() { return info ? info.target || null : null; },
    close: closeEditor,
  };
}
window.CelerisModelEdit = {mount};
})();
