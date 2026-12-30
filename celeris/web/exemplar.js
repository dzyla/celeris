// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Exemplar: the model editor of Fit model into map, Refine model in map and Model from sequence jobs (also the page of
// the standalone `exemplar` command, celeris/exemplar.py). Design E of the model-editor canvas:
//   header  the job, the modes Fix · Whole model · Build · Deposition check, the health bar (the one place the model's
//           numbers live: job start -> now, from modelstats.live), Undo / Redo / Keys / Save as job, Job page / Full window;
//   Fix     left the fix queue (fixqueue.py: To fix (made worse ones marked, first) / Fixed, worst first, filters by kind, Space / Shift+Space
//           next / previous); centre the view with the location chip, the display bar and the contextual chips
//           (environment, restraints, NCS, crosshair: their overlays only while on), the floating edit card (coarse to
//           fine: Rigid fit > Morph > Refine > Rotamer on a scope; the forces; the open edit's effect before Accept,
//           modelstats.effect) and the sequence viewer (seqview.py: click to go, the FASTA alignment); right Residue /
//           Plots / Numbers / History / Maps / Jobs (web/exjobs.js: jobs of the queue on the edited model, their
//           results back as layers and proposals);
//   Whole model  the same tools coarse to fine on the whole model, chains, a selection or the worst regions, each step
//           kept only when it helps, then keep / keep but restore my fixes / discard;
//   Build   what is missing (gaps and ends against the sequence, mismatches, side chains, density without a model) and
//           the building tools, each edit with its effect before Accept;
//   Deposition check  the targets, each open item a link into Fix with its filter, the validation plots, export.
// It arranges the parts web/modelreport.js and web/modeledit.js make (their ids, handlers and keys stay theirs) and adds
// its own: CelerisExemplar.summary (the job page, E5) and CelerisExemplar.mount (the editor, E1-E4, E6, E7).
(function () {
'use strict';
const STYLE = `
.exm { --exq: clamp(236px, 19vw, 320px); --exr: clamp(272px, 22vw, 380px); height: 100%; min-height: 0; display: flex; flex-direction: column;
  background: var(--plane); color: var(--ink); font-size: 13px; container: ex / inline-size; }
.exm.light { --plane: #F4F6F9; --surface: #FFFFFF; --well: #EDF0F4; --raise: #E4E8EE; --line: #D6DBE3; --axis: #B8C0CC;
  --ink: #161B22; --ink2: #4A5462; --ink3: #6E7886; --data: #0B8FA3; --data-dim: #D7F1F4; --you: #B7790F; --good: #1F8A57; --bad: #C93A3F; --serious: #C25A2C; color-scheme: light; }
.exm [hidden] { display: none !important; }
/* the view's "Reduced detail while moving" note (volume.js): under the box / pixel size lines, clear of the tool panel */
.exm .v3-reduced { top: 84px !important; bottom: auto !important; }
/* the note after a lost graphics context (volume.js): under the location chip and status line, clear of the display bar */
.exm .v3-lostnote { top: 124px !important; }
.exm .mr-edbar { display: none !important; }
.exm button { font-size: 12.5px; padding: 5px 10px; border-radius: 7px; }
.exm kbd { font: 10.5px var(--mono, ui-monospace, monospace); opacity: .7; margin-left: 4px; padding: 0 3px; border: 1px solid var(--line); border-radius: 3px; }
.exm .ex-foot kbd { opacity: 1; color: var(--ink2); }   /* (on the foot's grey text the faded key read 3.4:1; WCAG AA 4.5) */
.ex-head { flex: none; display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-bottom: 1px solid var(--line); background: var(--surface); min-width: 0; }
.ex-title { display: flex; flex-direction: column; min-width: 0; flex: 0 1 15rem; }
.ex-title b { font-size: 13.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex-title span { color: var(--ink2); font-size: 11.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex-title .ex-tgt { cursor: pointer; }
.ex-title .ex-tgt b { font-size: 11.5px; font-weight: 600; color: var(--you, #d0a040); }
.ex-modes { flex: none; display: flex; gap: 2px; padding: 3px; border: 1px solid var(--line); border-radius: 10px; background: var(--plane); }
.ex-modes button { border: 0; background: transparent; color: var(--ink2); padding: 6px 11px; border-radius: 8px; white-space: nowrap; }
.ex-modes button.on { background: var(--data-dim); color: var(--data); font-weight: 600; }
.ex-health { flex: 1 1 auto; min-width: 0; display: flex; gap: 5px; justify-content: flex-end; overflow: hidden; }
.ex-hc { flex: none; min-width: 4.2rem; background: var(--well); border-radius: 8px; padding: 3px 8px; display: flex; flex-direction: column; cursor: default; }
.ex-hc > span:first-child { color: var(--ink2); font-size: 10.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex-hc > span:last-child { white-space: nowrap; font-variant-numeric: tabular-nums; }
.ex-hc b { font-weight: 650; } .ex-hc i { font-style: normal; } .ex-hc .sh { display: none; }
.ex-hc .up, .exm .better { color: var(--good); } .ex-hc .down, .exm .worse { color: var(--serious); } .ex-hc .same, .exm .same { color: var(--ink3); }
.ex-hc.flag { box-shadow: inset 0 -2px 0 var(--serious); }
.ex-acts { flex: none; display: flex; gap: 4px; align-items: center; }
.ex-acts button { padding: 5px 9px; white-space: nowrap; }
.ex-body { flex: 1 1 0; min-height: 0; display: flex; }
.ex-jobs { flex: none; width: 46px; display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 8px 0; border-right: 1px solid var(--line); background: var(--surface); overflow-y: auto; }
.ex-jobs button { width: 38px; padding: 5px 0; font-size: 11px; border-radius: 7px; }
.ex-jobs button.on { border-color: var(--data); color: var(--data); }
.ex-jobs .sep { width: 24px; height: 1px; background: var(--line); margin: 2px 0; }
.ex-left { flex: none; width: var(--exq); min-width: 0; display: flex; flex-direction: column; border-right: 1px solid var(--line); background: var(--surface); }
.ex-centre { flex: 1 1 0; min-width: 0; display: flex; flex-direction: column; }
.ex-right { flex: none; width: var(--exr); min-width: 0; display: flex; flex-direction: column; border-left: 1px solid var(--line); background: var(--surface); }
.ex-view { position: relative; flex: 1 1 0; min-height: 0; background: #000; }
.ex-view > #mrv3 { position: absolute; inset: 0; border-radius: 0; }
.ex-tabs { flex: none; display: flex; border-bottom: 1px solid var(--line); }
.ex-tabs button { flex: 1 1 0; min-width: 0; border: 0; border-bottom: 2px solid transparent; border-radius: 0; background: transparent; color: var(--ink2); padding: 9px 4px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex-tabs button.on { color: var(--ink); border-bottom-color: var(--data); font-weight: 600; }
/* six tabs on the right (Residue ... Jobs): sized to their words, so Numbers is not cut at a 1600 px window */
.ex-right .ex-tabs button { flex: 1 1 auto; padding: 9px 2px; font-size: 12px; }
.ex-tabs button.worse { color: var(--serious); }
.ex-pane { flex: 1 1 0; min-height: 0; overflow-y: auto; overscroll-behavior: contain; padding: 10px; display: none; flex-direction: column; gap: 10px; }
.ex-pane.on { display: flex; }
.ex-pane > * { flex: none; }
.ex-foot { flex: none; border-top: 1px solid var(--line); padding: 7px 10px; color: var(--ink3); font-size: 11.5px; line-height: 1.4; }
.ex-sub { color: var(--ink2); font-weight: 600; font-size: 12px; margin: 0 0 4px; }
.ex-muted { color: var(--ink3); font-size: 12px; }
.ex-card { background: var(--well); border-radius: 9px; padding: 8px 10px; }
/* the fix queue */
.ex-qbar { flex: none; display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 7px 10px 0; color: var(--ink3); font-size: 11.5px; }
.ex-qbar select { font-size: 11.5px; padding: 1px 4px; }
.ex-chipsk { flex: none; display: flex; flex-wrap: wrap; gap: 5px; padding: 7px 10px; }
.ex-chipsk button { border-radius: 999px; padding: 2px 9px; font-size: 11.5px; background: var(--well); border-color: transparent; color: var(--ink2); }
.ex-chipsk button.on { background: var(--data-dim); color: var(--data); }
.ex-q { flex: 1 1 0; min-height: 0; overflow-y: auto; overscroll-behavior: contain; padding: 0 6px 6px; display: flex; flex-direction: column; gap: 2px; }
.ex-qi { display: block; width: 100%; text-align: left; padding: 6px 8px; border-radius: 8px; border: 1px solid transparent; background: transparent; color: var(--ink); cursor: pointer; }
.ex-qi:hover { background: var(--well); }
.ex-qi.on { background: var(--well); border-color: var(--data); }
.ex-qi .t { display: flex; justify-content: space-between; gap: 6px; }
.ex-qi .t b { font-weight: 600; white-space: nowrap; }
.ex-qi .t i { font-style: normal; color: var(--ink3); font-size: 11.5px; white-space: nowrap; }
.ex-qi .w { color: var(--ink2); font-size: 11.5px; line-height: 1.35; overflow-wrap: anywhere; }
.ex-qi .w .new { color: var(--serious); font-weight: 600; }
.ex-qi.worse { border-left: 3px solid var(--serious); background: color-mix(in srgb, var(--serious) 8%, transparent); }
.ex-qi.worse.on { border-color: var(--data); border-left-color: var(--serious); }
.ex-qi .mwt, .ex-tabs .mwn { color: var(--serious); font-weight: 600; font-size: 11px; } .ex-qi .w .fixed { color: var(--good); text-decoration: line-through; }
.ex-qi .s { color: var(--data); font-size: 11.5px; margin-top: 2px; }
.ex-qi .s .why { display: block; color: var(--ink3); line-height: 1.35; }
.ex-qm { padding: 6px 8px; border-radius: 8px; box-shadow: inset 3px 0 0 var(--serious); margin-bottom: 2px; }
.ex-qm .t { display: flex; justify-content: space-between; gap: 6px; } .ex-qm .t b { font-weight: 600; } .ex-qm .t i { font-style: normal; color: var(--ink2); font-size: 11.5px; }
.ex-qm .w { color: var(--ink2); font-size: 11.5px; line-height: 1.35; overflow-wrap: anywhere; } .ex-qm .s { color: var(--ink); font-size: 11.5px; margin-top: 2px; line-height: 1.35; }
.ex-qm .rs { display: flex; flex-wrap: wrap; gap: 2px 8px; font-size: 11.5px; margin-top: 2px; } .ex-qm .rs a { color: var(--data); cursor: pointer; text-decoration: underline; white-space: nowrap; }
.ex-qempty { padding: 14px 10px; color: var(--ink3); font-size: 12px; line-height: 1.45; }
/* over the view */
.ex-loc { position: absolute; left: 12px; top: 10px; z-index: 6; display: flex; align-items: center; gap: 6px; max-width: calc(100% - 24px); overflow: hidden;
  background: color-mix(in srgb, var(--surface) 92%, transparent); border: 1px solid var(--line); border-radius: 10px; padding: 4px 6px 4px 10px; min-width: 0; }
.ex-loc > b { white-space: nowrap; } .ex-loc > span { color: var(--ink2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.ex-loc .mgo { display: inline-flex; gap: 4px; align-items: center; margin: 0; flex: none; }
.ex-loc .mgo input { width: 6.4rem; padding: 2px 6px; font-size: 12px; }
.ex-loc .mgo button { padding: 2px 7px; font-size: 11.5px; }
.ex-disp { position: absolute; right: 10px; top: 10px; z-index: 6; display: flex; align-items: center; gap: 4px; max-width: calc(100% - 20px); flex-wrap: wrap; justify-content: flex-end;
  background: color-mix(in srgb, var(--surface) 92%, transparent); border: 1px solid var(--line); border-radius: 10px; padding: 3px 4px; }
.ex-disp .mr-qg { display: inline-flex; align-items: center; gap: 0; }
.ex-disp .mr-qg > span.l { display: none; }
.ex-disp .seg button { padding: 4px 8px; font-size: 12px; }
.ex-disp .v3one { display: inline-flex !important; align-items: center; gap: 5px; flex: 0 1 12rem; min-width: 7rem; }
.ex-disp .v3one > label { white-space: nowrap; font-size: 11.5px; color: var(--ink2); margin: 0 !important; }
.ex-disp .v3one .lvl { font-size: 11.5px !important; font-weight: 600; }
.ex-disp .v3one input[type=range] { flex: 1 1 5rem; min-width: 4rem; width: auto !important; }
.ex-disp .v3one .row, .ex-disp .v3one .mr-enc { display: none !important; }
.ex-disp .mslab { margin: 0; padding: 4px 8px; font-size: 12px; border-radius: 7px; }
.ex-disp .sepv { width: 1px; height: 20px; background: var(--line); }
.ex-pop { position: absolute; right: 10px; top: 52px; z-index: 8; width: min(380px, calc(100% - 20px)); max-height: calc(100% - 120px); overflow-y: auto; overscroll-behavior: contain;
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px; box-shadow: 0 12px 30px rgba(0,0,0,.45); padding: 10px; display: flex; flex-direction: column; gap: 8px; }
.ex-pop[hidden] { display: none; }
.ex-pop h5 { margin: 4px 0 2px; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; color: var(--ink3); }
.ex-pop .mr-qg, .ex-pop .mrad, .ex-pop .mr-mk { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.ex-pop .v3.mr-disp { display: block; }
.ex-pop .mr-map { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; font-size: 12px; color: var(--ink2); }
.ex-pop .mr-map select { width: min(15rem, 100%); min-width: 0; max-width: 100%; padding: 2px 4px; font-size: 12px; }
.ex-pop .mr-map input[type=range] { width: 7rem; }
.ex-pop .mr-map .mmnote { font-size: 11.5px; color: var(--ink3); white-space: normal; overflow-wrap: anywhere; min-width: 0; max-width: 100%; }
.ex-chips { position: absolute; left: 12px; bottom: calc(var(--excard-h, 0px) + 18px); z-index: 6; display: flex; flex-wrap: wrap; gap: 6px; max-width: calc(100% - 24px); }
.ex-chips > button { border-radius: 999px; padding: 4px 11px; font-size: 12px; background: color-mix(in srgb, var(--surface) 92%, transparent); border: 1px dashed var(--axis); color: var(--ink2); }
.ex-chips > button.on { border: 1px solid var(--data); color: var(--data); background: color-mix(in srgb, var(--data-dim) 92%, transparent); }
.ex-cpop { position: absolute; left: 12px; bottom: calc(var(--excard-h, 0px) + 56px); z-index: 8; width: min(420px, calc(100% - 24px)); max-height: 55%; overflow-y: auto;
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px; box-shadow: 0 12px 30px rgba(0,0,0,.45); padding: 10px; }
.ex-cpop[hidden] { display: none; }
.ex-cpop .mr-card { background: transparent; border: 0; padding: 0; }
.ex-ovl { display: flex; flex-direction: column; gap: 2px; }
.ex-ovr { display: grid; grid-template-columns: minmax(0, 1fr) auto 1.6rem; gap: 6px; align-items: center; padding: 3px 4px; border-radius: 7px; }
.ex-ovr.sel, .ex-ovr:hover { background: var(--well); }
.ex-ovr label { display: flex; gap: 8px; align-items: center; cursor: pointer; font-size: 12.5px; }
.ex-ovr button { padding: 0 6px; }
.ex-ovd { margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--line); }
.ex-sup .r { display: flex; align-items: center; gap: 6px; } .ex-sup .r > span { min-width: 5.5em; color: var(--ink2); }
.ex-supkey { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; color: var(--ink3); font-size: 11px; }
.ex-supkey span { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
/* the edit card */
.ex-ecard { position: absolute; left: 50%; bottom: 10px; transform: translateX(-50%); z-index: 7; width: min(760px, calc(100% - 20px)); box-sizing: border-box;
  background: color-mix(in srgb, var(--surface) 95%, transparent); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 12px 30px rgba(0,0,0,.45);
  padding: 7px 10px; display: flex; flex-direction: column; gap: 5px; }
.ex-ecard[hidden] { display: none; }
.ex-ecard.build #extools { display: none; }
.ex-ab { display: inline-flex; gap: 5px; align-items: center; flex: none; margin-left: auto; }
.exm .mr-go { display: none !important; }
.ex-erow { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; min-width: 0; }
.ex-erow .lab { color: var(--ink3); font-size: 11px; white-space: nowrap; }
.ex-erow .arr { color: var(--ink3); }
.ex-erow button { padding: 5px 9px; font-size: 12.5px; white-space: nowrap; }
.ex-erow button.sug { background: var(--data); border-color: var(--data); color: #062227; font-weight: 650; }
.ex-erow select { font-size: 12px; padding: 3px 4px; }
.ex-forces { display: inline-flex; align-items: center; gap: 8px; color: var(--ink2); font-size: 11.5px; min-width: 0; flex-wrap: wrap; }
.ex-forces label { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; color: var(--ink2); }
.ex-forces input[type=number] { width: 3.3em; padding: 1px 3px; font-size: 12px; }
.ex-forces input[type=range] { width: 5.5rem; }
.ex-forces .mz-wt span { min-width: 2.4em; color: var(--ink); }
.ex-eff { flex: 1 1 0; min-width: 6rem; display: flex; flex-direction: column; gap: 1px; }
.ex-eff .lab { font-size: 10.5px; }
.ex-eff .v { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 12.5px; }
.ex-eff .msg { flex: 1 1 auto; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--ink2); font-size: 12px; }
.ex-eff .msg.err { color: var(--serious); }
.ex-ecard #mzacc { background: var(--good); border-color: var(--good); color: #04150a; font-weight: 650; }
.ex-ecard #mzacc:disabled { background: var(--well); border-color: var(--line); color: var(--ink3); font-weight: 400; }
.ex-ecard .mz-live { display: inline-flex; align-items: center; gap: 5px; color: var(--ink2); font-size: 11.5px; white-space: nowrap; }
.ex-ecard .mz-live[hidden] { display: none; }
.ex-edet { max-height: 34vh; overflow: auto; border-top: 1px solid var(--line); padding-top: 5px; }
.ex-edet[hidden] { display: none; }
.ex-edet #mzrun-card { position: static; max-height: none; border: 0; background: transparent; padding: 0; }
.ex-tpop { position: absolute; left: 50%; transform: translateX(-50%); bottom: calc(var(--excard-h, 80px) + 18px); z-index: 9; width: min(560px, calc(100% - 20px)); max-height: 60%; overflow-y: auto;
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px; box-shadow: 0 12px 30px rgba(0,0,0,.45); padding: 10px; }
.ex-tpop[hidden] { display: none; }
.ex-tpop .mr-card { border: 0; padding: 0; background: transparent; }
/* the sequence viewer */
.ex-seq { flex: none; border-top: 1px solid var(--line); background: var(--surface); display: flex; flex-direction: column; min-height: 0; }
.ex-seqh { display: flex; align-items: center; gap: 8px; padding: 4px 10px; min-width: 0; min-height: 38px; box-sizing: border-box; flex-wrap: wrap; }
.ex-seqh > b { font-size: 12px; }
.ex-seqh select, .ex-seqh input { font-size: 12px; padding: 2px 5px; }
.ex-seqh input { width: 7rem; }
.ex-seqh .seg button { padding: 2px 8px; font-size: 11.5px; }
.ex-seq:not(.open) .ex-seqh { flex-wrap: nowrap; }
.ex-seqline { flex: 1 1 0; min-width: 0; height: 22px; overflow-x: auto; overflow-y: hidden; white-space: nowrap; font: 11px var(--mono, ui-monospace, monospace); line-height: 22px; scrollbar-width: thin; }
.ex-seqline span { display: inline-block; width: 9px; text-align: center; cursor: pointer; color: rgba(0,0,0,.75); }
.ex-seqline span.gap { width: 12px; color: var(--ink3); background: transparent; }
.ex-seqline span.cur { outline: 2px solid var(--you); outline-offset: -1px; }
.ex-seqline span.lig, .ex-aln .m > span.lig { width: auto; padding: 0 4px; margin-right: 3px; border-radius: 3px; color: rgba(0,0,0,.8); }
.ex-seqline span.lig.pb::after, .ex-aln .m > span.lig.pb::after { content: '▲'; font-size: 8px; margin-left: 2px; color: var(--serious); vertical-align: 1px; }
.ex-seqline span.lig.fold, .ex-aln .m > span.lig.fold { background: transparent; color: var(--ink2); box-shadow: inset 0 0 0 1px var(--ink3); }
.ex-seqline span.tsep, .ex-aln .m > span.tsep { width: 13px; cursor: default; background: transparent; position: relative; }
.ex-seqline span.tsep::before, .ex-aln .m > span.tsep::before { content: ''; position: absolute; left: 5px; top: 15%; bottom: 15%; border-left: 2px solid var(--ink3); }
.ex-seqb { display: none; flex-direction: column; gap: 4px; padding: 0 10px 8px; min-height: 0; }
.ex-seq.open .ex-seqb { display: flex; }
.ex-seq.open .ex-seqline { display: none; }
.ex-seqchains { display: flex; flex-wrap: wrap; gap: 5px; }
.ex-seqchains button { font-size: 11.5px; padding: 2px 8px; border-radius: 999px; }
.ex-seqchains button.on { border-color: var(--data); color: var(--data); }
.ex-seqchains button .bad { color: var(--serious); }
.ex-aln { overflow-x: auto; overflow-y: hidden; font: 12px/1.35 var(--mono, ui-monospace, monospace); white-space: nowrap; padding-bottom: 4px; scrollbar-width: thin; }
.ex-aln .r { display: flex; }
.ex-aln .r > i { flex: none; width: 5.8rem; font-style: normal; color: var(--ink3); font-family: var(--font); font-size: 11px; position: sticky; left: 0; background: var(--surface); z-index: 1; }
.ex-aln .r > span { display: inline-block; flex: none; width: 1ch; text-align: center; }
.ex-aln .m > span { cursor: pointer; color: rgba(0,0,0,.8); border-radius: 2px; }
.ex-aln .m > span.none { color: var(--ink3); background: transparent; cursor: default; }
.ex-aln .m > span.x, .ex-seqline > span.x { box-shadow: inset 0 0 0 2px var(--bad); color: var(--bad); font-weight: 700; }
.ex-aln .d > span { color: var(--bad); font-weight: 700; } .ex-aln .d > span.ins { color: var(--ink2); font-weight: 400; }
.ex-aln .m > span.cur { outline: 2px solid var(--you); outline-offset: -1px; }
.ex-aln .m > span.hit { box-shadow: inset 0 0 0 2px var(--data); }
.ex-aln .f > span.miss { color: var(--ink3); }
.ex-aln .p > span { color: var(--serious); }
.ex-aln .ruler > span { color: var(--ink3); }
.ex-seqleg { display: flex; flex-wrap: wrap; gap: 4px 12px; color: var(--ink3); font-size: 11px; }
.ex-seqleg i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: -1px; margin-right: 4px; }
/* residue panel */
.ex-rgrid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
.ex-rgrid > div { background: var(--well); border-radius: 8px; padding: 6px 7px; min-width: 0; }
.ex-rgrid .k { color: var(--ink3); font-size: 11px; } .ex-rgrid b { display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex-rgrid .s { color: var(--ink3); font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ex-rot { display: flex; flex-direction: column; gap: 2px; }
.ex-rot button { display: flex; justify-content: space-between; gap: 8px; text-align: left; border: 0; background: transparent; padding: 5px 8px; border-radius: 6px; color: var(--ink); }
.ex-rot button:hover { background: var(--well); } .ex-rot button.best { background: var(--well); }
.ex-rot button i { font-style: normal; color: var(--ink3); white-space: nowrap; } .ex-rot button.best i { color: var(--good); }
#exresr .mr-card { margin: 0; } #exresr .mr-plot.sq { height: auto; aspect-ratio: 1 / 1.1; max-height: 440px; }
.ex-hist { display: flex; flex-direction: column; gap: 3px; }
.ex-hist > div { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 8px; align-items: center; padding: 5px 7px; border-radius: 7px; background: var(--well); font-size: 12px; }
.ex-hist > div.undone { opacity: .55; }
.ex-hist .d { grid-column: 1; color: var(--ink2); font-size: 11.5px; overflow-wrap: anywhere; }
.ex-hist button { grid-row: span 2; font-size: 11px; padding: 2px 7px; }
.ex-pane .mr-card { background: var(--well); border: 0; }
.ex-pane .mr-plot { height: 230px; } .ex-pane .mr-plot.sq { aspect-ratio: 1 / 1; max-height: 330px; height: auto; } .ex-pane .mr-splot { height: 150px; }
.ex-pane .mr-strip { border: 0; padding: 0; background: transparent; }
.ex-pane .mr-sh { flex-wrap: wrap; } .ex-pane .mr-sh > .mr-cur { flex: 1 1 100%; order: 9; } .ex-pane .mr-go { display: none; }
.ex-pane .mz-tools, .ex-pane .mz-build { background: var(--well); border: 0; }
.ex-pane .mz-tools .grid { grid-template-columns: 5.2rem minmax(0, 1fr); }
/* whole model */
.ex-wm { display: flex; flex-direction: column; gap: 10px; padding: 10px; overflow-y: auto; flex: 1 1 0; min-height: 0; }
.ex-wm .seg { display: flex; flex-wrap: wrap; gap: 4px; } .ex-wm .seg button { flex: 1 1 auto; padding: 5px 6px; font-size: 12px; }
.ex-wm .seg button.on { border-color: var(--data); color: var(--data); background: var(--data-dim); }
.ex-step { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 8px; align-items: center; padding: 7px 8px; border-radius: 8px; background: var(--well); }
.ex-step span.d { color: var(--ink3); font-size: 11.5px; }
.ex-step .st { font-size: 11.5px; color: var(--ink3); white-space: nowrap; } .ex-step .st.run { color: var(--you); } .ex-step .st.ok { color: var(--good); } .ex-step .st.no { color: var(--serious); }
.ex-kv { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 4px 10px; font-size: 12px; color: var(--ink2); }
.ex-kv > :nth-child(even) { color: var(--ink); text-align: right; }
.ex-run { position: absolute; left: 50%; bottom: 10px; transform: translateX(-50%); z-index: 7; width: min(720px, calc(100% - 20px)); background: color-mix(in srgb, var(--surface) 96%, transparent);
  border: 1px solid var(--line); border-radius: 14px; padding: 10px 12px; box-shadow: 0 12px 30px rgba(0,0,0,.45); display: flex; flex-direction: column; gap: 7px; }
.ex-run[hidden] { display: none; }
.ex-bar { height: 5px; border-radius: 3px; background: var(--well); overflow: hidden; } .ex-bar > div { height: 100%; background: var(--data); width: 0; transition: width .3s; }
.ex-rnums { display: grid; grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr)); gap: 6px; }
.ex-rnums > div { background: var(--well); border-radius: 8px; padding: 5px 8px; } .ex-rnums .k { color: var(--ink3); font-size: 11px; }
/* build */
.ex-bl { display: flex; flex-direction: column; gap: 4px; }
.ex-bl button { display: block; width: 100%; text-align: left; padding: 7px 9px; border-radius: 8px; background: var(--well); border: 1px solid transparent; color: var(--ink); }
.ex-bl button:hover { border-color: var(--axis); } .ex-bl button .w { color: var(--ink2); font-size: 11.5px; display: block; }
.ex-chs table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.ex-chs th { text-align: left; font-weight: 500; color: var(--ink2); padding: 2px 4px; }
.ex-chs td { padding: 2px 3px; border-top: 1px solid var(--well); } .ex-chs th { padding: 2px 3px; }
.ex-chs tr.absent td.v { color: var(--bad); } .ex-chs tr.poor td.v { color: var(--you); }
.ex-chs td button { padding: 0 6px; font-size: 11.5px; }
.ex-chs > .ex-muted { margin: 4px 0; } .ex-chs > button { margin-top: 2px; }
/* deposition check */
.ex-dep { flex: 1 1 0; min-height: 0; display: flex; gap: 12px; padding: 12px; overflow: auto; }
.ex-dep > section { min-width: 0; display: flex; flex-direction: column; gap: 8px; }
.ex-dep > section:first-child { flex: 0 1 30rem; } .ex-dep > section:last-child { flex: 1 1 0; }
.ex-ck { display: grid; grid-template-columns: 1.6rem minmax(0, 1fr) auto; gap: 8px; align-items: center; padding: 8px 10px; border-radius: 9px; background: var(--surface); border: 1px solid var(--line); }
.ex-ck .i { font-weight: 700; text-align: center; } .ex-ck.ok .i { color: var(--good); } .ex-ck.no .i { color: var(--serious); } .ex-ck.na .i { color: var(--ink3); }
.ex-ck .v { color: var(--ink2); text-align: right; white-space: nowrap; } .ex-ck .v a { cursor: pointer; margin-left: 6px; }
.ex-ck .h { grid-column: 2 / 4; color: var(--ink3); font-size: 11.5px; }
.ex-dplots { display: grid; grid-template-columns: repeat(auto-fit, minmax(19rem, 1fr)); gap: 10px; }
.ex-dep .mr-card { background: var(--surface); border: 1px solid var(--line); }
/* narrow windows: shorter labels, the bonds / angles chip in the Deposition check only */
@container ex (max-width: 1360px) { .ex-tabs .mwl { display: none; } }
/* the health bar steps down until its cells fit (fitHealth): short labels, arrows without the numbers, no bonds / angles */
.ex-health.c1 .ex-hc .lg, .ex-health.c2 .ex-hc .lg, .ex-health.c3 .ex-hc .lg { display: none; }
.ex-health.c1 .ex-hc .sh, .ex-health.c2 .ex-hc .sh, .ex-health.c3 .ex-hc .sh { display: inline; }
.ex-health.c2 .ex-hc .dn, .ex-health.c3 .ex-hc .dn { display: none; }
.ex-health.c3 .ex-hc.ba { display: none; }
@container ex (max-width: 1240px) { .ex-modes button { padding: 6px 8px; } .ex-title { flex-basis: 10rem; } }
@container ex (max-width: 1100px) { .ex-hc { min-width: 3.4rem; padding: 3px 6px; } .ex-acts .tx { display: none; } }
/* the dashboard around it (E7): the job list folded to icons; Full window: only Exemplar */
body.ex-on .wrap { grid-template-columns: minmax(0, 1fr) !important; }
body.ex-on .wrap > nav.rail, body.ex-on .wrap > .railgrip, body.ex-on .wrap > .learn { display: none !important; }
body.ex-on .wrap > main { padding: 0 !important; overflow: hidden; }
body.ex-on .jpage.exws { max-width: none; padding: 0; gap: 0; }
body.ex-on .jpage.exws > :not(#stage) { display: none !important; }
body.ex-on .jpage.exws > #stage { height: var(--ws-h, calc(100vh - 50px)); padding: 0; margin: 0; border: 0; }
body.ex-on.ex-rail .wrap { grid-template-columns: var(--rail-now, var(--rail-w, 280px)) minmax(0, 1fr) !important; }
body.ex-on.ex-rail .wrap > nav.rail { display: flex !important; }
body.ex-full > header.top { display: none; }
/* the side panels' widths: a grip between each and the view (drag, arrow keys; double-click: back to the default) */
.ex-grip { flex: none; width: 6px; margin: 0 -3px; z-index: 7; cursor: col-resize; position: relative; touch-action: none; }
.ex-grip::after { content: ''; position: absolute; left: 2px; top: 0; bottom: 0; width: 2px; background: transparent; transition: background .15s; }
.ex-grip:hover::after, .ex-grip:focus-visible::after, .ex-grip.drag::after { background: var(--accent); }
.ex-grip[hidden] { display: none; }
/* the model page's Rendering-panel resizer (v3tools.js .v3resizer, placed by the page's side column): Exemplar has no such
   column - its panels have their own grips - and the bar sat across the view and the Rendering menu, lit on hover */
.exm .v3resizer { display: none !important; }
/* the residues the tools will take: in the sequence, as in the view */
.exm .ex-seq [data-exsr].tg { box-shadow: inset 0 0 0 2px #ff5ccd; }
.ex-selinfo { font-size: 11.5px; color: #ff8fe0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; max-width: 22rem; }
.ex-loopn { font-size: 12px; padding: 2px 3px; }
/* the slab's options under the Slab button */
.ex-spop { position: absolute; z-index: 9; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; width: 260px;
  box-shadow: 0 8px 24px rgba(0,0,0,.35); display: flex; flex-direction: column; gap: 7px; font-size: 12px; }
.ex-spop .r { display: grid; grid-template-columns: 5.6rem 1fr 3.4rem; gap: 6px; align-items: center; }
.ex-spop .r output { text-align: right; font-variant-numeric: tabular-nums; }
.ex-spop .h { color: var(--ink3); font-size: 11px; line-height: 1.35; }
/* Whole model: what runs now, the targets done */
.ex-rnow { font-size: 12px; } .ex-rlog { display: flex; flex-direction: column; gap: 2px; font-size: 11.5px; max-height: 7.5em; overflow: auto; }
.ex-rlog .better { color: var(--good); } .ex-rlog .worse { color: var(--serious); }
/* Numbers alone in its tab (or in Deposit): the whole height, the tab scrolls - not the job page's share beside its tabs
   (--mr-numh, 38 %: the table was cut to a few rows with nothing else on the tab) */
#exnums .mr-num, #exdnums .mr-num { border: 0; max-height: none; flex: 1 0 auto; }
#exnums .mr-num > .mr-numb, #exdnums .mr-num > .mr-numb { overflow: visible; }
/* a phone or a narrow window: one column, the page scrolls */
@media (max-width: 900px) {
  body.ex-on .wrap > main { overflow-y: auto !important; }
  body.ex-on .jpage.exws > #stage { height: auto !important; }
  .exm { height: auto; }
  .ex-head { flex-wrap: wrap; }
  .ex-title { flex: 1 1 100%; }
  .ex-modes { flex: 1 1 100%; overflow-x: auto; }
  .ex-health { flex: 1 1 100%; flex-wrap: wrap; justify-content: flex-start; }
  .ex-acts { flex-wrap: wrap; }
  .ex-body { flex-direction: column; }
  .ex-jobs { display: none; }
  .ex-left, .ex-right { width: auto; flex: none; height: 62vh; border: 0; border-top: 1px solid var(--line); }
  .ex-grip { display: none; }
  .ex-centre { flex: none; } .ex-right > [data-exrp] { height: 100%; }
  .ex-left { order: 2; } .ex-centre { order: 1; } .ex-right { order: 3; }
  .ex-view { flex: none; height: 62vh; }
  .ex-disp { left: 10px; justify-content: flex-start; }
  .ex-ecard { width: calc(100% - 12px); bottom: 6px; }
  .ex-dep { flex-direction: column; }
  .ex-dep > section:first-child { flex: none; }
  .ex-dplots { grid-template-columns: minmax(0, 1fr); }
}
body.ex-full .wrap { height: 100vh; }
body.ex-full .ex-jobs { display: none; }
/* Fix all (fixall.py): the bar under the queue's filters, then the review list in the queue's place */
.ex-fab { flex: none; display: flex; align-items: center; gap: 6px; padding: 0 10px 6px; font-size: 11.5px; color: var(--ink3); min-width: 0; }
.ex-fab span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ex-fa { flex: 1 1 0; min-height: 0; display: flex; flex-direction: column; gap: 6px; padding: 0 6px 6px; }
.ex-fa[hidden] { display: none !important; }
.ex-fah { flex: none; display: flex; flex-direction: column; gap: 5px; padding: 0 4px; }
.ex-fah .r { display: flex; gap: 5px; flex-wrap: wrap; align-items: center; }
.ex-fah .r button { padding: 3px 8px; font-size: 11.5px; }
.ex-fal { flex: 1 1 0; min-height: 0; overflow-y: auto; overscroll-behavior: contain; display: flex; flex-direction: column; gap: 3px; }
.ex-fai { padding: 6px 8px; border-radius: 8px; border: 1px solid transparent; background: transparent; cursor: pointer; }
.ex-fai:hover { background: var(--well); } .ex-fai.on { background: var(--well); border-color: var(--data); }
.ex-fai .t { display: flex; justify-content: space-between; gap: 6px; } .ex-fai .t b { font-weight: 600; white-space: nowrap; }
.ex-fai .t i { font-style: normal; font-size: 11px; padding: 0 6px; border-radius: 999px; white-space: nowrap; background: var(--raise); color: var(--ink2); }
.ex-fai.improved .t i { color: var(--good); } .ex-fai.genuine .t i { color: var(--you); } .ex-fai.accepted .t i { background: var(--data-dim); color: var(--data); }
.ex-fai.stale .t i, .ex-fai.rejected .t i { color: var(--ink3); } .ex-fai.accepted, .ex-fai.rejected, .ex-fai.stale { opacity: .72; }
.ex-fai .w, .ex-fai .n { color: var(--ink2); font-size: 11.5px; line-height: 1.35; overflow-wrap: anywhere; }
.ex-fai .n { color: var(--ink3); }
.ex-fai .a { display: flex; gap: 4px; flex-wrap: wrap; margin-top: 4px; } .ex-fai .a button { padding: 2px 8px; font-size: 11.5px; }
.ex-qi .kept { color: var(--you); font-size: 11px; }
`;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const isNum = v => typeof v === 'number' && isFinite(v);
const num = (v, d = 2) => isNum(v) ? v.toFixed(d) : '–';
const ls = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } return null; };
const EDIT_TYPES = ['RefineModel', 'FitModel', 'ModelFromSequence', 'Structor'];
// the health bar: [key in modelstats.live / the report summary, label, digits, direction (+1 higher is better)]
const HEALTH = [['cc_mask', 'CC_mask', 'cc_mask', 3, 1, 'correlation of the map with the model map in the voxels near atoms (Celeris\'s model map)'],
  ['q', 'Q-score', 'q_mean', 3, 1, 'mean Q-score of the atoms in the job\'s map'],
  ['rama_outliers', 'Rama outliers', 'rama_outliers', 0, -1, 'Ramachandran outliers (residues, Top8000 classes)'],
  ['rotamer_outliers', 'Rotamer outl.', 'rotamer_outliers', 0, -1, 'side chains outside the Top8000 rotamer library'],
  ['clash_score', 'Clashscore', 'clash_score', 1, -1, 'MolProbity\'s all-atom clashscore of the edited model: hydrogens placed, atom pairs overlapping by 0.4 Å or more, per 1000 atoms']];
const SHORT = {cc_mask: 'CC', q: 'Q', rama_outliers: 'Rama', rotamer_outliers: 'Rotamer', clash_score: 'Clash'};
// the fix queue's chips: All, then one per kind of problem as the report counts them (web/modelgeom.js PROBLEMS =
// modelgeom.py PROBLEMS: kind, chip, one line of help, minor)
const KINDS = () => [['', 'All', 'every residue with a problem (the minor kinds - Ramachandran allowed, cis-Pro - under their own chips)'],
  ...((window.CelerisModelGeom || {}).PROBLEMS || []).map(([k, l, h]) => [k, l, h])];
// To fix holds the job's model's open problems AND the ones the edits made (marked made worse, listed first): one list,
// so a residue an edit broke is not forgotten on a tab of its own; Fixed stays apart
const TABS = [['to_fix', 'To fix'], ['fixed', 'Fixed']];
const TAB_HELP = {to_fix: 'problems still open: the job\'s model\'s, and (marked made worse, first) the ones the edits made', fixed: 'residues whose problems the edits removed'};
const FIX_TOOL = {fit: 'rot', refine: 'refine', flip: 'more', flipb: 'more', rub: 'more', rebuild: 'more', reg: 'more', fill: 'more', cis: 'more', tug: 'tug'};
const MODES = [['fix', 'Fix'], ['whole', 'Whole model'], ['build', 'Build'], ['deposit', 'Deposition check']];

function style() {
  if (document.getElementById('ex-style')) return;
  const s = document.createElement('style'); s.id = 'ex-style'; s.textContent = STYLE; document.head.appendChild(s);
}
const wants = j => !!j && EDIT_TYPES.includes(j.type) && j.status === 'finished';
const themeLight = () => { const v = ls('celeris-ex-theme') || 'dark'; return v === 'light' || (v === 'system' && window.matchMedia && matchMedia('(prefers-color-scheme: light)').matches); };

// the arithmetic (deposition targets, alignment columns, motifs, the queue's order, whole-model gains): web/exgeom.js
const G = () => window.CelerisExGeom;
const checklist = (...a) => G().checklist(...a);

// ------------------------------------------------------------------ the editor
function mount(st, c) {
  style();
  const {j, o, RS, R} = c;
  const job = j.name;
  const jpage = st.closest('.jpage');
  const ws = st.querySelector('#mrws');
  const Q = s => st.querySelector(s);
  const route = o.route;
  let mode = ls('celeris-ex-mode') || 'fix';
  if (!MODES.some(m => m[0] === mode)) mode = 'fix';
  let full = /full/.test(route ? route.sub(job) : '') || ls('celeris-ex-full') === '1';
  const observers = [];
  const observe = (el, f) => { if (!el) return; const o_ = new ResizeObserver(f); o_.observe(el); observers.push(o_); };
  let alive = true, ed = null, ov = null, health = null, healthJob = null, edits = 0, session = null;
  document.body.classList.add('ex-on');
  if (jpage) jpage.classList.add('exws');
  const root = document.createElement('div');
  root.className = 'exm' + (themeLight() ? ' light' : '');
  root.id = 'exroot';
  const atoms = RS.atoms ? `${(+RS.atoms).toLocaleString()} atoms` : '';
  root.innerHTML = `
    <header class="ex-head">
      <div class="ex-title"><b title="${esc(job)}">${esc(job)}</b><span title="${esc(RS.map || '')}">${esc(String(RS.map || '').split('/').pop())} · ${num(RS.resolution_a, 2)} Å${atoms ? ' · ' + atoms : ''}</span><span class="ex-tgt" id="extgt" role="button" tabindex="0" title="the map the editor refines against (Live, Refine zone, rotamers, waters); Q, CC mask and the checks stay measured in the job's map. Click: the Maps tab" aria-live="polite">refining against: the job's map</span></div>
      <nav class="ex-modes" role="tablist" aria-label="Modes">${MODES.map(([k, l]) => `<button type="button" role="tab" data-exm="${k}">${l}</button>`).join('')}</nav>
      <div class="ex-health" id="exhealth" aria-label="Model health: job start → now"></div>
      <div class="ex-acts" id="exacts">
        <button type="button" id="exjobpage" title="the job's page: its report, files, log and settings (the edits stay kept)">Job page</button>
        <button type="button" id="exfull" aria-label="full window" title="Full window: Exemplar alone in the browser window (f)">⤢</button>
      </div>
    </header>
    <div class="ex-body">
      <nav class="ex-jobs" id="exjobs" aria-label="Jobs (folded)"></nav>
      <aside class="ex-left" id="exleft"></aside>
      <div class="ex-grip" id="exgl" role="separator" aria-orientation="vertical" aria-label="width of the queue panel" tabindex="0" title="drag: the queue panel's width (double-click: back to the default)"></div>
      <section class="ex-centre" id="excentre">
        <div class="ex-view" id="exview">
          <div class="ex-loc" id="exloc"><b id="exlocr">no residue chosen</b><span id="exlocn"></span></div>
          <div class="ex-disp" id="exdisp" aria-label="Display"><span class="ex-muted">loading the view…</span></div>
          <div class="ex-pop" id="expop" hidden></div>
          <div class="ex-chips" id="exchips"></div>
          <div class="ex-cpop" id="excpop" hidden></div>
          <div class="ex-tpop" id="extpop" hidden></div>
          <div class="ex-spop" id="exspop" role="dialog" aria-label="Slab" hidden></div>
          <section class="ex-ecard" id="excard" aria-label="Current edit" hidden></section>
          <section class="ex-run" id="exrun" aria-label="Run in progress" hidden></section>
        </div>
        <section class="ex-seq" id="exseq" aria-label="Sequence"><div class="ex-seqh"><b>Sequence</b><span class="ex-muted">reading the chains…</span></div></section>
      </section>
      <div class="ex-grip" id="exgr" role="separator" aria-orientation="vertical" aria-label="width of the residue panel" tabindex="0" title="drag: the residue panel's width (double-click: back to the default)"></div>
      <aside class="ex-right" id="exright"></aside>
      <div class="ex-dep" id="exdep" hidden></div>
    </div>`;
  st.prepend(root);
  if (ws) ws.style.display = 'none';
  const R_ = s => root.querySelector(s);
  const view = R_('#exview');
  // the side panels' widths: dragged on the grips, kept in this browser (celeris-ex-wl / -wr), never past 45 % of the window
  // between them; the view takes the rest (its canvas follows its box: no stretched picture)
  const WMIN = 200, gripOf = {l: ['--exq', 'celeris-ex-wl', () => R_('#exleft')], r: ['--exr', 'celeris-ex-wr', () => R_('#exright')]};
  const clampW = (w, k) => { const other = k === 'l' ? R_('#exright') : R_('#exleft'), room = root.clientWidth - (other ? other.offsetWidth : 0) - 360;
    return Math.round(Math.max(WMIN, Math.min(w, Math.max(WMIN, Math.min(0.45 * root.clientWidth, room))))); };
  const setW = (k, w, keep = true) => { const [v, key, box] = gripOf[k]; if (w == null) { root.style.removeProperty(v); if (keep) ls(key, ''); } else { const x = clampW(w, k); root.style.setProperty(v, `${x}px`); if (keep) ls(key, String(x)); }
    const g = R_(k === 'l' ? '#exgl' : '#exgr'), b = box(); if (g && b) g.setAttribute('aria-valuenow', String(Math.round(b.offsetWidth))); };   // (a separator one can move: its value, WCAG 4.1.2)
  // (the view follows its box on the drag's end, the keys and the double-click; restoring the saved widths at mount needs
  // none: fitSoon is declared further down, and the first layout sizes the view)
  for (const k of ['l', 'r']) {
    const g = R_(k === 'l' ? '#exgl' : '#exgr'), [, key, box] = gripOf[k];
    g.setAttribute('aria-valuemin', String(WMIN));
    const saved = parseFloat(ls(key)); if (isFinite(saved) && saved > 0) setW(k, saved, false); else if (box()) g.setAttribute('aria-valuenow', String(Math.round(box().offsetWidth)));
    let d = null;
    g.addEventListener('pointerdown', e => { if (e.button !== 0) return; e.preventDefault(); d = {x: e.clientX, w: box().offsetWidth, id: e.pointerId}; g.classList.add('drag'); try { g.setPointerCapture(e.pointerId); } catch (x) { /* synthetic */ } });
    g.addEventListener('pointermove', e => { if (!d || e.pointerId !== d.id) return; const dx = e.clientX - d.x; setW(k, d.w + (k === 'l' ? dx : -dx)); });
    const up = e => { if (!d || (e && e.pointerId !== d.id)) return; d = null; g.classList.remove('drag'); fitSoon(); };
    g.addEventListener('pointerup', up); g.addEventListener('pointercancel', up);
    g.addEventListener('dblclick', () => { setW(k, null); fitSoon(); });
    g.addEventListener('keydown', e => { const s_ = {ArrowLeft: -16, ArrowRight: 16}[e.key]; if (!s_) return; e.preventDefault(); e.stopPropagation(); setW(k, box().offsetWidth + (k === 'l' ? s_ : -s_)); fitSoon(); });
  }
  const mv = Q('#mrv3'); if (mv) view.prepend(mv);
  // ------------------------------------------------------------------ full window, theme, the folded job list
  const fitSoon = () => { window.dispatchEvent(new Event('resize')); setTimeout(() => window.dispatchEvent(new Event('resize')), 120); };
  const setFull = v => {
    full = v; document.body.classList.toggle('ex-full', v); ls('celeris-ex-full', v ? '1' : '0');
    R_('#exfull').textContent = v ? '⤡' : '⤢'; R_('#exfull').setAttribute('aria-label', v ? 'exit full window' : 'full window'); R_('#exfull').title = v ? 'Exit full window: the dashboard around Exemplar again (f)' : 'Full window: Exemplar alone in the browser window (f)';
    if (route) route.set(job, v ? 'exemplar-full' : 'exemplar');
    fitSoon();
  };
  R_('#exfull').onclick = () => setFull(!full);
  setFull(full);
  R_('#exjobpage').onclick = () => { if (c.leave) c.leave(); };
  const drawJobs = () => {
    const el = R_('#exjobs'); const L = (o.jobs ? o.jobs() : []) || [];
    const fam = L.filter(x => x.status === 'finished' && /Model|Map|Refine3D|Sharpen|DensityModify|Unexplained|Ligand|Interfaces/.test(x.type)).slice(0, 14);
    el.innerHTML = `<button type="button" id="exrail" title="show the job list" aria-label="show the job list">☰</button><span class="sep"></span>`
      + fam.map(x => `<button type="button" data-exj="${esc(x.name)}" class="${x.name === job ? 'on' : ''}" title="${esc(x.name)} (${esc(x.type)})" aria-label="${esc(x.name)}">${esc(x.name.slice(0, 3))}</button>`).join('');
    el.querySelector('#exrail').onclick = () => { document.body.classList.toggle('ex-rail'); fitSoon(); };
    el.querySelectorAll('[data-exj]').forEach(b => b.onclick = () => { if (b.dataset.exj !== job && o.open) { if (route) route.set(job, ''); teardown(); o.open(b.dataset.exj); } });
  };
  drawJobs();
  // ------------------------------------------------------------------ the health bar: modelstats.live (model now, the job's, the change)
  const drawHealth = () => {
    const el = R_('#exhealth'); if (!el) return;
    const M = health ? health.model || {} : {}, J = health ? health.job || {} : {}, D = health ? health.change || {} : {};
    const val = (k, rk) => isNum(M[k]) ? M[k] : RS[rk];
    const chip = ([k, lab, rk, d, dir, hint]) => {
      const v = val(k, rk), dv = health ? D[k] : null;
      const tiny = 0.5 * Math.pow(10, -d);
      const cls = !isNum(dv) || Math.abs(dv) < tiny ? 'same' : dv * dir > 0 ? 'up' : 'down';
      const arrow = !isNum(dv) ? '' : Math.abs(dv) < tiny ? '=' : `${dv * dir > 0 ? '▲' : '▼'}<i class="dn"> ${dv > 0 ? '+' : '−'}${Math.abs(dv).toFixed(d)}</i>`;
      const bad = (k === 'rama_outliers' && isNum(M.rama_outliers_pct) && M.rama_outliers_pct > 0.2) || (k === 'rotamer_outliers' && isNum(M.rotamer_outliers_pct) && M.rotamer_outliers_pct > 1)
        || (k === 'clash_score' && isNum(v) && v > 10) || (k === 'cc_mask' && isNum(v) && v < 0.7);
      return `<div class="ex-hc${bad ? ' flag' : ''}" title="${esc(hint)} · job start ${num(J[k] ?? RS[rk], d)} → now ${num(v, d)}${health ? '' : ' (the job\'s numbers: the editor is starting)'}"><span><i class="lg">${esc(lab)}</i><i class="sh">${esc(SHORT[k] || lab)}</i></span><span><b>${num(v, d)}</b> <span class="${cls}">${arrow}</span></span></div>`;
    };
    const b = val('bond_rmsd', 'bond_rmsd'), a = val('angle_rmsd', 'angle_rmsd');
    el.innerHTML = HEALTH.map(chip).join('') + `<div class="ex-hc ba" title="restraint rmsd of bonds (Å) and angles (°): job start ${num(J.bond_rmsd ?? RS.bond_rmsd, 4)} / ${num(J.angle_rmsd ?? RS.angle_rmsd, 2)}"><span>Bonds / angles</span><span><b>${num(b, 3)} / ${num(a, 2)}</b></span></div>`;
    fitHealth();
  };
  // the fullest form of the bar that fits its width (a wide window: names and changes; narrower: less), never a cut cell
  const fitHealth = () => {
    const el = R_('#exhealth'); if (!el || !el.clientWidth) return;
    const wrapped = getComputedStyle(el).flexWrap === 'wrap';           // (a phone: the cells wrap, every form fits)
    // (the cells' own widths: the bar is right-aligned, and scrollWidth misses what overflows on the left)
    const need = () => { const C = [...el.children].filter(c => c.offsetWidth); return C.reduce((t, c) => t + c.offsetWidth, 0) + 5 * Math.max(0, C.length - 1); };
    let k = 0;
    for (; k < 3; k++) {
      el.classList.remove('c1', 'c2', 'c3'); if (k) el.classList.add(`c${k}`);
      if (wrapped || need() <= el.clientWidth + 1) break;
    }
    if (k === 3) { el.classList.remove('c1', 'c2'); el.classList.add('c3'); }
  };
  drawHealth();
  observe(R_('#exhealth').parentElement, fitHealth);
  observe(R_('#exhealth'), fitHealth);              // (its room shrinks when the editor's buttons join the header: the header keeps its width)
  // ------------------------------------------------------------------ modes
  const leftPanes = {}, rightPanes = {};
  const setMode = m => {
    if (!MODES.some(x => x[0] === m)) m = 'fix';
    const was = mode; mode = m; ls('celeris-ex-mode', m);
    root.querySelectorAll('[data-exm]').forEach(b => { const x = b.dataset.exm === m; b.classList.toggle('on', x); b.setAttribute('aria-selected', x); });
    for (const [k, el] of Object.entries(leftPanes)) el.hidden = k !== m;
    const dep = m === 'deposit';
    R_('#exleft').hidden = dep; R_('#excentre').hidden = dep; R_('#exright').hidden = dep; R_('#exdep').hidden = !dep;
    R_('#exright').querySelectorAll(':scope > [data-exrp]').forEach(p => p.hidden = (p.dataset.exrp === 'build') !== (m === 'build'));
    R_('#excard').hidden = !(m === 'fix' || m === 'build') || !ed;
    R_('#exrun').hidden = !(m === 'whole' && run && run.shown);
    R_('#excard').classList.toggle('build', m === 'build');
    if (dep) drawDeposit(); else placePlots();
    placeNums();
    R_('#exgl').hidden = dep; R_('#exgr').hidden = dep;
    if (m === 'build') drawBuild();
    if (m === 'whole') drawWhole();
    if (ed) ed.show(!dep);
    sizeCard();
    if (was !== m) fitSoon();
  };
  root.querySelectorAll('[data-exm]').forEach(b => b.onclick = () => setMode(b.dataset.exm));
  // ------------------------------------------------------------------ left: the fix queue
  const left = R_('#exleft');
  const mkLeft = (k, html) => { const d = document.createElement('div'); d.style.cssText = 'display:flex;flex-direction:column;flex:1 1 0;min-height:0'; d.dataset.exlp = k; d.innerHTML = html; left.appendChild(d); leftPanes[k] = d; return d; };
  mkLeft('fix', `<div class="ex-tabs" role="tablist" id="exqtabs"></div>
    <div class="ex-qbar"><span id="exqhow">worst problems first</span><select id="exqchain" aria-label="chain" title="show only the problems of one chain (Space goes through them)"><option value="">all chains</option></select><select id="exqsort" aria-label="order"><option value="worst">worst first</option><option value="seq">sequence order</option></select></div>
    <div class="ex-chipsk" id="exqk"></div>
    <div class="ex-fab" id="exfab"><button type="button" id="exfa" title="try the suggested fix of every residue listed here (the filters above choose them) on a copy of the model, in the background: a review list to accept or reject item by item - nothing changes without Accept">Fix all</button><span id="exfas">every listed problem's best fix, for review</span></div>
    <section class="ex-fa" id="exfaw" aria-label="Fix all: review" hidden></section>
    <div class="ex-q" id="exq" role="list"><div class="ex-qempty">Starting the editor: the first time takes a few seconds (the map and restraints are loaded once), then every residue is checked.</div></div>
    <div class="ex-foot"><kbd>Space</kbd> next · <kbd>⇧ Space</kbd> previous · <kbd>s</kbd> suggested fix · <kbd>Enter</kbd> accept · <kbd>Esc</kbd> reject · <kbd>?</kbd> keys</div>`);
  let QD = null, qtab = 'to_fix', qkind = ls('celeris-ex-qkind') || '', qsort = ls('celeris-ex-qsort') || 'worst', qcur = null, qLoading = false;
  R_('#exqsort').value = qsort;
  let qchain = '';                                  // one chain's problems only (the menu beside the order; this page only)
  R_('#exqchain').onchange = e => { qchain = e.target.value; qcur = null; drawQueue(); };
  R_('#exqsort').onchange = e => { qsort = e.target.value; ls('celeris-ex-qsort', qsort); drawQueue(); };
  const order = L => G().orderQueue(L, qsort);
  const shown = () => {
    if (!QD) return [];
    const L = qtab === 'to_fix' ? (QD.made_worse || []).concat(QD.to_fix || []) : QD[qtab] || [];
    if (qkind === 'model') {                   // (the Whole model chip: Space goes through the residues its items name)
      const by = new Map((QD.to_fix || []).map(e => [e.r, e])), seen = new Set(), out = [];
      for (const m of QD.model || []) for (const x of G().inChain(m.residues, qchain)) if (!seen.has(x.r)) { seen.add(x.r);
        out.push(by.get(x.r) || {r: x.r, key: x.key, items: [{kind: m.kind, text: `${m.label}: among the lowest`, status: 'open'}], kinds: [], q: null, fixes: []}); }
      return qtab === 'to_fix' ? out : [];
    }
    const Lc = G().inChain(L, qchain);
    const F = qkind ? Lc.filter(e => (qtab === 'fixed' ? e.items.map(x => x.kind) : e.kinds).includes(qkind)) : Lc;
    if (qtab !== 'to_fix') return order(F);
    return order(F.filter(e => e.tab === 'made_worse')).concat(order(F.filter(e => e.tab !== 'made_worse')));    // (made worse first)
  };
  const itemText = e => e.items.filter(x => qtab === 'fixed' ? x.status === 'fixed' : x.status !== 'fixed')
    .map(x => `<span class="${x.status === 'new' ? 'new' : x.status === 'fixed' ? 'fixed' : ''}">${esc(x.text)}${x.status === 'new' ? ' · new' : ''}</span>`).join(' · ');
  const drawQueue = () => {
    const tabs = R_('#exqtabs'), k = R_('#exqk'), el = R_('#exq');
    if (!QD) return;
    const CH = G().queueChains(QD), csel = R_('#exqchain');
    if (qchain && !CH.some(x => x.chain === qchain)) qchain = '';
    csel.innerHTML = `<option value="">all chains</option>` + CH.map(x => `<option value="${esc(x.chain)}">chain ${esc(x.chain)} · ${x.to_fix}</option>`).join('');
    csel.value = qchain; csel.hidden = CH.length < 2;
    const CC = qchain ? G().chainCounts(QD, qchain) : {counts: QD.counts, kinds: QD.kinds || {}, start: QD.kinds_start || null};
    const mw = CC.counts.made_worse || 0;
    tabs.innerHTML = TABS.map(([t, l]) => `<button type="button" role="tab" data-exqt="${t}" class="${t === qtab ? 'on' : ''}" aria-selected="${t === qtab}" title="${TAB_HELP[t]}">${l} ${t === 'to_fix' ? (CC.counts.to_fix || 0) + mw : CC.counts[t] ?? 0}${t === 'to_fix' && mw ? ` <span class="mwn" title="made worse by the edits: marked in the list, first">· ${mw}<span class="mwl"> made worse</span></span>` : ''}</button>`).join('');
    tabs.querySelectorAll('[data-exqt]').forEach(b => b.onclick = () => { qtab = b.dataset.exqt; qcur = null; drawQueue(); });
    const kc = CC.kinds, ks = CC.start;
    if (qkind === 'geometry') qkind = 'bond';                   // (the older chip's name)
    const help = QD.help || {}, MD = QD.model || [];
    k.innerHTML = [...(MD.length ? [['model', 'Whole model', 'the whole model\'s numbers outside their accepted range: Rama-Z |z| > 2, bond / angle rmsZ > 1, clashscore > 10']] : []), ...KINDS()]
      .filter(([kk]) => !kk || kk === 'model' || kc[kk] || (ks && ks[kk]) || kk === qkind)
      .map(([kk, l, h]) => `<button type="button" data-exqk="${kk}" class="${kk === qkind ? 'on' : ''}" title="${esc(help[kk] || h || l)}${kk && kk !== 'model' && ks ? ` · ${ks[kk] || 0} in the job's model, ${kc[kk] || 0} open now` : ''}">${l}${kk ? ` ${kk === 'model' ? MD.length : G().kindCount(kc[kk], ks ? (ks[kk] || 0) : null)}` : ''}</button>`).join('');
    k.querySelectorAll('[data-exqk]').forEach(b => b.onclick = () => { qkind = b.dataset.exqk; ls('celeris-ex-qkind', qkind); drawQueue(); });
    if (qkind === 'model' && !MD.length) qkind = '';
    const L = shown();
    const cur = L.findIndex(e => e.r === qcur);
    // the whole model's numbers outside their range first (fixqueue.model_items): what it means, the fix, the residues behind it
    const mHtml = qtab === 'to_fix' && (!qkind || qkind === 'model') ? MD.map(m => `<div class="ex-qm" role="listitem" title="${esc(m.text)}">
        <div class="t"><b>${esc(m.label)}</b><i>${esc(String(m.value))}</i></div><div class="w">${esc(m.text)}</div><div class="s">fix: ${esc(m.fix)}</div>
        ${G().inChain(m.residues, qchain).length ? `<div class="rs">${G().inChain(m.residues, qchain).map(x => `<a role="button" tabindex="0" data-exmr="${x.r}">${esc(String(x.key).replace(/:/g, ' '))}</a>`).join(' ')}</div>` : ''}</div>`).join('') : '';
    el.innerHTML = mHtml + L.slice(0, 400).map((e, i) => `<button type="button" class="ex-qi${e.r === qcur ? ' on' : ''}${e.tab === 'made_worse' && qtab === 'to_fix' ? ' worse' : ''}" role="listitem" data-exqi="${i}" data-r="${e.r}">
        <div class="t"><b>${esc(String(e.key).replace(/:/g, ' '))}${e.tab === 'made_worse' && qtab === 'to_fix' ? ' <span class="mwt">made worse</span>' : ''}</b><i>${e.kept ? '<span class="kept" title="kept as is: an intended outlier, left out of Fix all">kept as is · </span>' : ''}${e.q != null ? `Q ${num(e.q, 2)}` : ''}${e.since ? ` · edit ${e.since}` : ''}</i></div>
        <div class="w">${itemText(e) || '<span class="fixed">fixed</span>'}</div>
        ${e.r === qcur && qtab !== 'fixed' ? `<div class="s"><a role="button" tabindex="0" data-exkeep="${e.r}" data-on="${e.kept ? 0 : 1}" title="${e.kept ? 'take the mark off: Fix all tries it again' : 'keep this residue as it is (an intended outlier the density supports): left out of Fix all, listed in the Deposition check'}">${e.kept ? 'kept as is: take the mark off' : 'keep as is'}</a></div>` : ''}
        ${e.r === qcur && e.fixes && e.fixes.length && qtab !== 'fixed' ? `<div class="s">suggested: ${esc(e.fixes[0].label.toLowerCase())}${e.fixes[0].key ? ` (${esc(e.fixes[0].key)})` : ''} · <kbd>s</kbd>${e.fixes[0].reason ? `<span class="why">${esc(e.fixes[0].reason)}</span>` : ''}</div>` : ''}</button>`).join('')
      + (L.length > 400 ? `<div class="ex-qempty">and ${L.length - 400} more: Space goes through all of them</div>` : '')
      || `<div class="ex-qempty">${qtab === 'to_fix' ? 'Nothing left to fix here.' : qtab === 'fixed' ? 'Nothing fixed yet: the residues you fix land here.' : 'Nothing the edits made worse.'}${qkind || qchain ? ' (filter: ' + esc([qchain && 'chain ' + qchain, qkind].filter(Boolean).join(', ')) + ')' : ''}</div>`;
    el.querySelectorAll('[data-exqi]').forEach(b => b.onclick = ev => { if (ev.target.closest('[data-exkeep]')) return; goItem(+b.dataset.exqi); });
    el.querySelectorAll('[data-exkeep]').forEach(a => { const go = ev => { ev.stopPropagation(); keepAsIs(+a.dataset.exkeep, a.dataset.on === '1'); };
      a.onclick = go; a.onkeydown = ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); go(ev); } }; });
    el.querySelectorAll('[data-exmr]').forEach(a => { const go = () => { const r = +a.dataset.exmr, k_ = L.findIndex(e => e.r === r);
      if (k_ >= 0) goItem(k_); else { qcur = r; c.goTi(r, 'list'); drawQueue(); } }; a.onclick = go; a.onkeydown = ev => { if (ev.key === 'Enter') { ev.stopPropagation(); go(); } }; });
    if (cur >= 0) { const b = el.querySelector(`[data-exqi="${cur}"]`); if (b) b.scrollIntoView({block: 'nearest'}); }
    drawDepositIfOn();
  };
  const loadQueue = async () => {
    if (!ed || qLoading) { if (qLoading) loadQueue.again = true; return; }
    qLoading = true;
    try { const r = await ed.call('queue', {}); QD = r.queue; drawQueue(); markSuggested(); if (run) runTick(); }
    catch (e) { R_('#exq').innerHTML = `<div class="ex-qempty">The model could not be checked: ${esc(e.message)}</div>`; }
    finally { qLoading = false; if (loadQueue.again) { loadQueue.again = false; setTimeout(loadQueue, 50); } }
  };
  let qT = 0;
  const queueSoon = () => { clearTimeout(qT); qT = setTimeout(loadQueue, 150); };
  // Space / the list: the queue's next residue, centred, its suggested fix highlighted
  const goItem = k => {
    const L = shown(); if (!L.length) return;
    k = ((k % L.length) + L.length) % L.length;
    const e = L[k]; qcur = e.r;
    c.goTi(e.r, 'space');
    if (ed) ed.problem(e.r, e.items.map(x => x.text).join(', '));
    drawQueue(); markSuggested(e);
    R_('#exlocn').textContent = `· ${k + 1} of ${L.length}${qchain ? ' chain ' + qchain : ''}${qkind ? ' ' + qkind : ''} ${{to_fix: 'to fix', fixed: 'fixed'}[qtab] || ''}${e.tab === 'made_worse' ? ' (made worse)' : ''}`;
  };
  const step = d => { const L = shown(); const k = L.findIndex(e => e.r === qcur); goItem(k < 0 ? (d > 0 ? 0 : L.length - 1) : k + d); };
  // ------------------------------------------------------------------ Fix all (fixall.py): a background run on a copy of the model,
  // its items reviewed here (Accept / Reject each, Accept all improved); "keep as is" marks leave residues out of it
  let FA = null, faT = 0, faSel = -1, faShow = 'all', faOpen = false;
  const FA_STATE = {improved: 'improved', genuine: 'likely genuine - kept', not_improved: 'not improved', manual: 'by hand', accepted: 'accepted', rejected: 'rejected', stale: 'stale'};
  const FA_SHOW = [['all', 'All'], ['improved', 'Improved'], ['genuine', 'Likely genuine'], ['not_improved', 'Not improved'], ['done', 'Accepted / rejected']];
  const keepAsIs = async (r, on) => {
    if (!ed) return;
    try { await ed.call('keep_as_is', {residues: [r], on, note: ''}); const nm = String(((c.trace().residues || {}).key || [])[r] ?? r).replace(/:/g, ' '); msg(on ? `${nm} kept as is: left out of Fix all, listed in the Deposition check` : `${nm}: the keep-as-is mark taken off`); }
    catch (e) { msg(`Keep as is: ${e.message}`, true); }
    loadQueue();
  };
  const faTargets = () => {                         // the residues the queue lists now (its chain and kind filters)
    if (!QD) return null;
    const L = G().inChain((QD.to_fix || []).concat(QD.made_worse || []), qchain).filter(e => !e.kept);
    return {residues: L.filter(e => !qkind || qkind === 'model' || e.kinds.includes(qkind)).map(e => e.r), kinds: qkind && qkind !== 'model' ? [qkind] : null};
  };
  const faStart = async () => {
    if (!ed) return;
    if (ed.live || ed.pending || ed.stale) { msg('Accept or reject the open edit first', true); return; }
    const t = faTargets(); if (!t || !t.residues.length) { msg('Nothing listed to fix here (the filters above choose the residues)', true); return; }
    try { const r = await ed.call('fixall_start', {residues: t.residues, kinds: t.kinds}); FA = r.fixall; faOpen = true; faSel = -1; drawFA(); faPoll(); }
    catch (e) { msg(`Fix all: ${e.message}`, true); }
  };
  const faPoll = () => {
    clearTimeout(faT);
    if (!alive || !FA || !['starting', 'running'].includes(FA.state)) return;
    faT = setTimeout(async () => {
      try { const r = await ed.call('fixall_status', {since: 0}); if (r.fixall) FA = r.fixall; drawFA(); } catch (e) { /* the next poll */ }
      faPoll();
    }, 1200);
  };
  const faPreview = async it => {
    if (!ed || !ed.preview) return;
    if (!it || it.state !== 'improved') { ed.preview(null); return; }
    try {
      const p = await ed.call('fixall_preview', {id: it.id}), T = c.trace(), B = T.bonds || [], at = p.atoms || [];
      if (!at.length) { ed.preview(null); return; }
      const loc = new Map(at.map((a, k) => [a, k])), pairs = [];
      for (let k = 0; k + 1 < B.length; k += 2) { const a = loc.get(B[k]), b = loc.get(B[k + 1]); if (a !== undefined && b !== undefined) pairs.push(a, b); }
      ed.preview({xyz: Float32Array.from(p.xyz), pairs: Int32Array.from(pairs), color: '#7CFFB2', alpha: 0.9});
    } catch (e) { ed.preview(null); }
  };
  const faGo = it => { faSel = it.id; if (it.r >= 0) c.goTi(it.r, 'list'); faPreview(it); drawFA(); };
  const faApply = async ids => {
    if (!ids.length || !ed) return;
    if (ed.live || ed.pending || ed.stale) { msg('Accept or reject the open edit first', true); return; }
    try {
      const out = await ed.call('fixall_accept', {ids});
      if (out.applied && out.applied.length) ed.applied(out);
      if (out.fixall) FA = out.fixall;
      ed.preview(null);
      const st = out.stale || [];
      msg(`${(out.applied || []).length} fix${(out.applied || []).length === 1 ? '' : 'es'} accepted (one edit each: Undo takes the last back)${st.length ? ` · ${st.length} not applied: ${st.slice(0, 2).map(x => x.why).join('; ')}` : ''}`, !!st.length && !(out.applied || []).length);
    } catch (e) { msg(`Accept: ${e.message}`, true); }
    drawFA(); loadQueue();
  };
  const faReject = async ids => {
    try { const r = await ed.call('fixall_reject', {ids}); FA = r.fixall; ed.preview(null); } catch (e) { msg(`Reject: ${e.message}`, true); }
    drawFA();
  };
  const fmtD = (a, b, d, dir) => !isNum(a) || !isNum(b) ? '' : `${num(a, d)} → <span class="${Math.abs(b - a) < 0.5 * Math.pow(10, -d) ? 'same' : (b - a) * dir > 0 ? 'better' : 'worse'}">${num(b, d)}</span>`;
  const faNums = it => {
    const B = it.before || {}, A = it.after || {}, zb = (it.zone || {}).before || {}, za = (it.zone || {}).after || {};
    return [['Q', fmtD(B.q, A.q, 2, 1)], ['CC', fmtD(B.cc, A.cc, 2, 1)], ['clashes', fmtD(zb.clashes, za.clashes, 0, -1)],
      ['bonds', fmtD(zb.bond_rmsd, za.bond_rmsd, 3, -1)], ['angles', fmtD(zb.angle_rmsd, za.angle_rmsd, 2, -1)]].filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(' · ');
  };
  const drawFA = () => {
    const w = R_('#exfaw'), q = R_('#exq'), bar = R_('#exfas'), b = R_('#exfa');
    if (!w) return;
    const on = faOpen && FA;
    w.hidden = !on; q.hidden = !!on;
    const going = FA && ['starting', 'running'].includes(FA.state);
    const hold = going && !FA.copied;                // (accepting waits only for the run's copy of the model)
    b.textContent = going ? 'Fix all: running…' : FA ? 'Fix all again' : 'Fix all';
    bar.innerHTML = FA ? `<a role="button" tabindex="0" id="exfatoggle">${on ? 'back to the queue' : `the review: ${FA.counts.improved} improved`}</a>` : 'every listed problem\'s best fix, for review';
    const tg = R_('#exfatoggle'); if (tg) tg.onclick = () => { faOpen = !faOpen; if (!faOpen && ed && ed.preview) ed.preview(null); drawFA(); };
    if (!on) return;
    const C_ = FA.counts || {}, items = FA.items || [];
    const pick = it => faShow === 'all' || (faShow === 'done' ? ['accepted', 'rejected', 'stale'].includes(it.state) : it.state === faShow);
    const L = items.filter(pick), todo = items.filter(it => it.state === 'improved');
    const tm = x => x >= 90 ? `${Math.round(x / 60)} min` : `${Math.round(x)} s`;
    w.innerHTML = `<div class="ex-fah">
        <div class="r"><b>${going ? 'Fix all: trying fixes' : FA.state === 'cancelled' ? 'Fix all: cancelled' : FA.state === 'failed' ? 'Fix all: failed' : 'Fix all: review'}</b>
          <span class="ex-muted">${FA.done} of ${FA.n} residues · ${tm(FA.seconds || 0)} · ${esc(FA.device || '')}</span></div>
        <div class="ex-bar"><div style="width:${Math.round(100 * FA.done / Math.max(1, FA.n))}%"></div></div>
        ${FA.error ? `<div class="ex-muted" style="color:var(--bad)">${esc(FA.error)}</div>` : ''}
        <div class="ex-muted">${C_.improved || 0} improved · ${C_.genuine || 0} likely genuine (kept) · ${C_.not_improved || 0} not improved${C_.manual ? ` · ${C_.manual} by hand` : ''}${FA.covered ? ` · ${FA.covered} fixed by an earlier item` : ''}${FA.kept ? ` · ${FA.kept} kept as is (left out)` : ''}${C_.accepted ? ` · ${C_.accepted} accepted` : ''}</div>
        <div class="r">${going ? '<button type="button" id="exfacancel">Cancel</button>' : ''}
          <button type="button" class="go" id="exfaall" ${hold || !todo.length ? 'disabled' : ''} title="every improved item, in the order found (one edit each; Undo takes them back one by one); likely genuine and not improved items stay as they are">Accept all improved (${todo.length})</button>
          <button type="button" id="exfaclose" title="back to the fix queue (the review stays: Fix all's line under the filters opens it again)">Close</button></div>
        <div class="r" role="group" aria-label="items shown">${FA_SHOW.map(([k, l]) => `<button type="button" data-fas="${k}" class="${k === faShow ? 'on' : ''}" aria-pressed="${k === faShow}" style="border-radius:999px">${l}</button>`).join('')}</div></div>
      <div class="ex-fal" role="list">${L.slice(0, 400).map(it => `<div class="ex-fai ${it.state}${it.id === faSel ? ' on' : ''}" role="listitem" data-fai="${it.id}">
          <div class="t"><b>${esc(String(it.key).replace(/:/g, ' '))}</b><i>${esc(FA_STATE[it.state] || it.state)}</i></div>
          <div class="w">${esc((it.problems || []).join(' · '))}</div>
          ${it.fix ? `<div class="w">${esc(it.fix_label || it.fix)}: ${faNums(it)}${(it.fixed || []).length ? ` · removes ${esc([...new Set(it.fixed.map(x => x.kind))].join(', '))}` : ''}${(it.new || []).length ? ` · <span class="worse">makes ${esc(it.new.map(x => x.kind).join(', '))}</span>` : ''}</div>` : ''}
          ${it.note ? `<div class="n">${esc(it.note)}</div>` : ''}
          ${(it.tried || []).length > 1 ? `<div class="n">tried: ${esc(it.tried.map(t => `${t.label}${isNum(t.dq) ? ` (Q ${t.dq > 0 ? '+' : ''}${t.dq.toFixed(2)})` : t.error ? ' (not applied)' : ''}`).join(', '))}</div>` : ''}
          ${['improved', 'not_improved', 'genuine', 'manual'].includes(it.state) ? `<div class="a">${it.fix && it.state !== 'manual' ? `<button type="button" data-faa="${it.id}" ${hold ? 'disabled' : ''}${it.state !== 'improved' ? ' title="take this fix although it did not improve the numbers (you judge it right): one edit, Undo takes it back"' : ''}>Accept</button>` : ''}<button type="button" data-far="${it.id}">Reject</button>${it.r >= 0 ? `<button type="button" data-fak="${it.r}" title="keep this residue as it is: left out of later Fix all runs, listed in the Deposition check as an intended outlier">Keep as is</button>` : ''}</div>` : ''}</div>`).join('')
        || `<div class="ex-qempty">${going ? 'Trying the first residues…' : 'Nothing here.'}</div>`}</div>`;
    const cn = w.querySelector('#exfacancel'); if (cn) cn.onclick = async () => { cn.disabled = true; try { const r = await ed.call('fixall_cancel', {}); FA = r.fixall; } catch (e) { msg(`Cancel: ${e.message}`, true); } drawFA(); };
    w.querySelector('#exfaall').onclick = () => faApply(todo.map(it => it.id));
    w.querySelector('#exfaclose').onclick = () => { faOpen = false; if (ed && ed.preview) ed.preview(null); drawFA(); };
    w.querySelectorAll('[data-fas]').forEach(x => x.onclick = () => { faShow = x.dataset.fas; drawFA(); });
    w.querySelectorAll('[data-fai]').forEach(x => x.onclick = ev => { if (ev.target.closest('button')) return; const it = items.find(i => i.id === +x.dataset.fai); if (it) faGo(it); });
    w.querySelectorAll('[data-faa]').forEach(x => x.onclick = () => faApply([+x.dataset.faa]));
    w.querySelectorAll('[data-far]').forEach(x => x.onclick = () => faReject([+x.dataset.far]));
    w.querySelectorAll('[data-fak]').forEach(x => x.onclick = async () => { await keepAsIs(+x.dataset.fak, true); const it = items.find(i => i.r === +x.dataset.fak); if (it && it.state !== 'accepted') await faReject([it.id]); });
    if (faSel >= 0) { const el = w.querySelector(`[data-fai="${faSel}"]`); if (el) el.scrollIntoView({block: 'nearest'}); }
  };
  R_('#exfa').onclick = () => { if (FA && ['starting', 'running'].includes(FA.state)) { faOpen = true; drawFA(); return; } faStart(); };
  // ------------------------------------------------------------------ right: Residue · Plots · History (Build: its tools)
  const right = R_('#exright');
  right.innerHTML = `<div data-exrp="fix" style="display:flex;flex-direction:column;flex:1 1 0;min-height:0">
      <div class="ex-tabs" role="tablist" id="exrtabs"></div>
      <div class="ex-pane" data-exr="residue" id="exres"><div id="exresd"><p class="ex-muted">Choose a residue: the fix queue, the view, the sequence or Go to.</p></div><div id="exresr"></div></div>
      <div class="ex-pane" data-exr="plots" id="explots"></div>
      <div class="ex-pane" data-exr="numbers" id="exnums"></div>
      <div class="ex-pane" data-exr="history" id="exhist"></div>
      <div class="ex-pane" data-exr="maps" id="exmaps"></div>
      <div class="ex-pane" data-exr="jobs" id="exjobsp"><p class="ex-muted">The editor is starting: jobs start once it runs.</p></div>
    </div>
    <div data-exrp="build" style="display:flex;flex-direction:column;flex:1 1 0;min-height:0" hidden>
      <div class="ex-tabs"><button type="button" class="on" style="cursor:default">Build tools</button></div>
      <div class="ex-pane on" id="exbtools"></div></div>`;
  const RT = [['residue', 'Residue'], ['plots', 'Plots'], ['numbers', 'Numbers'], ['history', 'History'], ['maps', 'Maps'], ['jobs', 'Jobs']];
  let xjobs = null;                                  // the Jobs tab (web/exjobs.js), mounted when the editor runs
  const extraTabs = [];
  if (Q('[data-pane="sol"]')) extraTabs.push(['sol', 'Solutions']);
  if (Q('[data-pane="frag"]')) extraTabs.push(['frag', 'Fragments']);
  if (Q('[data-pane="structs"]')) extraTabs.push(['structs', 'Structures']);     // (modelstructs.js: other models, superpose, compare)
  for (const [k] of extraTabs) { const p = Q(`[data-pane="${k}"]`); p.classList.remove('mr-pane'); p.classList.add('ex-pane'); p.dataset.exr = k; right.firstElementChild.appendChild(p); }
  let rtab = ls('celeris-ex-rtab') || 'residue';
  const setRTab = t => {
    const all = RT.concat(extraTabs); if (!all.some(x => x[0] === t)) t = 'residue';
    rtab = t; ls('celeris-ex-rtab', t);
    R_('#exrtabs').innerHTML = all.map(([k, l]) => `<button type="button" role="tab" data-exrt="${k}" class="${k === t ? 'on' : ''}" aria-selected="${k === t}">${l}</button>`).join('');
    R_('#exrtabs').querySelectorAll('[data-exrt]').forEach(b => b.onclick = () => setRTab(b.dataset.exrt));
    right.querySelectorAll('[data-exr]').forEach(p => p.classList.toggle('on', p.dataset.exr === t));
    if (t === 'plots') { c.plotsShown && c.plotsShown(); }
    if (t === 'residue' && c.ramaShown) c.ramaShown();
    if (t === 'history') drawHist();
    if (xjobs) xjobs.shown(t === 'jobs');
  };
  // the plots (modelreport.js draws them: Ramachandran with the residue marked, per residue Q / CC, map vs model FSC)
  const plotCards = [];
  const plotsPane = Q('[data-pane="plots"]');
  const strip = Q('.mr-strip');
  if (strip) { const card = document.createElement('div'); card.className = 'mr-card'; card.appendChild(strip); plotCards.push(card); }
  if (plotsPane) {
    const keep = [...plotsPane.children];
    // Ramachandran first, then the FSC, the rest after
    keep.sort((a, b) => (+!a.querySelector('#mrrama') - +!b.querySelector('#mrrama')) || (+!a.querySelector('#mrfsc') - +!b.querySelector('#mrfsc')));
    plotCards.unshift(...keep.filter(x => x.querySelector('#mrrama, #mrfsc')));
    plotCards.push(...keep.filter(x => !x.querySelector('#mrrama, #mrfsc')));
  }
  const ramaCard = plotCards.find(x => x.querySelector('#mrrama'));
  const placePlots = () => {
    const p = R_('#explots'), rr = R_('#exresr');
    plotCards.forEach(x => { const to = x === ramaCard ? rr : p; if (x.parentElement !== to) to.appendChild(x); });
  };
  placePlots();
  const placeNums = () => {
    const n = Q('#mrnum'); if (!n) return;
    const to = mode === 'deposit' && R_('#exdnums') ? R_('#exdnums') : R_('#exnums');
    n.classList.remove('fold'); if (n.parentElement !== to) to.appendChild(n);
  };
  placeNums();
  setRTab(rtab);
  // ------------------------------------------------------------------ the residue panel
  let rsel = -1, rotFor = -1, rotT = 0;
  // the chosen residue's angles as the model is now (op rama after edits; the job's report before any)
  let ramaLive = null, ramaFor = '', ramaAsk = false, modelRev = 0;      // modelRev: every model state (stats, retrace)
  const ramaNow = () => {
    if (rsel < 0) return null;
    const st_ = String(modelRev);
    if (ed && (edits > 0 || modelRev > 1) && ramaFor !== st_ && !ramaAsk) { ramaAsk = true; const want = st_;
      ed.call('rama', {}).then(r => { ramaLive = r.rama; ramaFor = want; if (c.ramaShown) c.ramaShown(); }).catch(() => { ramaLive = null; ramaFor = want; }).finally(() => { ramaAsk = false; }); }
    if (!ramaLive || ramaFor !== st_ || rsel >= (ramaLive.phi || []).length) return null;
    return {phi: ramaLive.phi[rsel], psi: ramaLive.psi[rsel], rama: ramaLive.rama[rsel], key: keyOf(rsel)};
  };
  const ramaName = v => v === 2 ? 'favoured' : v === 1 ? 'allowed' : v === 0 ? 'outlier' : '–';
  const drawResidue = () => {
    const el = R_('#exresd'), T = c.trace();
    if (rsel < 0 || !T || !T.residues) { el.innerHTML = '<p class="ex-muted">Choose a residue: the fix queue, the view, the sequence or Go to.</p>'; if (c.ramaShown) c.ramaShown(); return; }
    const tr = T.residues, key = String(tr.key[rsel] || ''), i = c.rIdx(key);
    const sr = seqRow(rsel), q = sr && isNum(sr.q) ? sr.q : (i !== undefined && R.q ? R.q[i] : null), cc = sr && isNum(sr.cc) ? sr.cc : (i !== undefined && R.cc ? R.cc[i] : null);
    const pick = (a, b) => a ? a[rsel] : b && i !== undefined ? b[i] : null;
    const rn = ramaNow(), qe = RS.q_expected, rama = rn ? rn.rama : pick(tr.rama, R.rama), phi = rn ? rn.phi : pick(tr.phi, R.phi), psi = rn ? rn.psi : pick(tr.psi, R.psi);
    const e = QD ? ['to_fix', 'made_worse', 'fixed'].map(t => (QD[t] || []).find(x => x.r === rsel)).find(Boolean) : null;
    const rotPct = sr && isNum(sr.rotamer) ? sr.rotamer : null;
    el.innerHTML = `<div><b style="font-size:14px">${esc(key.replace(/:/g, ' '))}</b>${sr && sr.ss && sr.ss !== '-' ? ` <span class="ex-muted">${sr.ss === 'H' ? 'helix' : 'strand'}</span>` : ''}</div>
      <div class="ex-rgrid">
        <div><div class="k">Q</div><b class="${isNum(q) && isNum(qe) ? (q >= qe - 0.05 ? 'better' : q < qe - 0.3 ? 'worse' : '') : ''}">${num(q, 2)}</b><div class="s">${isNum(qe) ? `exp. ${num(qe, 2)}` : ''}</div></div>
        <div><div class="k">CC</div><b>${num(cc, 2)}</b><div class="s">${sr && isNum(sr.b) ? `B ${num(sr.b, 0)}` : ''}</div></div>
        <div><div class="k">Rama</div><b class="${rama === 0 ? 'worse' : rama === 2 ? 'better' : ''}">${ramaName(rama)}</b><div class="s">${isNum(phi) ? `${phi.toFixed(0)}°, ${(psi ?? 0).toFixed(0)}°` : ''}</div></div>
      </div>
      ${e ? `<div class="ex-card"><div class="ex-sub">${e.tab === 'fixed' ? 'Fixed' : e.tab === 'made_worse' ? 'Made worse' : 'To fix'}</div>${e.items.map(x => `<div style="font-size:12px" class="${x.status === 'fixed' ? 'better' : x.status === 'new' ? 'worse' : ''}">${esc(x.text)}${x.status !== 'open' ? ` · ${x.status}` : ''}</div>`).join('')}</div>` : ''}
      <div><div class="ex-sub">Rotamers by density fit ${isNum(rotPct) ? `<span class="ex-muted">· now ${num(100 * rotPct, 1)} % of Top8000</span>` : ''}</div><div class="ex-rot" id="exrot"><span class="ex-muted">${ed ? 'reading the rotamers…' : 'the editor is starting…'}</span></div></div>`;
    if (c.ramaShown) c.ramaShown();
    clearTimeout(rotT);
    if (ed) { const k = rsel >= 0 ? `${rsel}|${String(T.residues.key[rsel] || '')}|${rotState()}` : ''; if (rotCache.has(k)) showRot(rsel, rotCache.get(k)); else rotT = setTimeout(loadRot, 250); }
  };
  // the chosen residue's library rotamers scored (op rotamers): kept per residue and model state, written into the panel
  // as it is when the answer comes (the panel is drawn again on every sequence / problems update: the answer went to a
  // replaced element before, and the panel kept "reading the rotamers..."), an error said, a slow answer said
  const rotCache = new Map();
  let rotAsk = null;
  const rotState = () => `${edits}|${ed && ed.hist ? ed.hist.length : 0}`;
  const loadRot = async () => {
    if (!R_('#exrot') || !ed || rsel < 0) return;
    const r = rsel, key = String(c.trace().residues.key[r] || '');
    const put = h => { const el = R_('#exrot'); if (el && r === rsel) el.innerHTML = h; };
    if (!/:(ARG|ASN|ASP|CYS|GLN|GLU|HIS|ILE|LEU|LYS|MET|PHE|SER|THR|TRP|TYR|VAL|MSE)$/.test(key)) { put('<span class="ex-muted">no side chain to turn</span>'); return; }
    const ck = `${r}|${key}|${rotState()}`;
    const hit = rotCache.get(ck);
    if (hit) { showRot(r, hit); return; }
    if (rotAsk && rotAsk.ck === ck) return;                    // (asked already: its answer fills the panel)
    const ask = rotAsk = {ck};
    const slow = setTimeout(() => { if (rotAsk === ask) put('<span class="ex-muted">reading the rotamers… (the editor is busy with the last request)</span>'); }, 8000);
    try {
      const out = await ed.rotamerList(r);
      rotCache.set(ck, out); if (rotCache.size > 200) rotCache.delete(rotCache.keys().next().value);
      if (r === rsel) showRot(r, out);
    } catch (e) {
      put(`<span class="ex-muted" style="color:var(--bad)">Rotamers: ${esc(e.message || 'no answer')}</span> <button type="button" id="exrotre">Try again</button>`);
      const b = R_('#exrotre'); if (b) b.onclick = () => { rotCache.delete(ck); loadRot(); };
    } finally { clearTimeout(slow); if (rotAsk === ask) rotAsk = null; }
  };
  const showRot = (r, out) => {
    const el = R_('#exrot'); if (!el || r !== rsel) return;
    {
      const L = (out.options || []).slice().sort((a, b) => (b.score ?? -9) - (a.score ?? -9)).slice(0, 6);
      if (!L.length) { el.innerHTML = '<span class="ex-muted">no side chain to turn</span>'; return; }
      const idxOf = x => (out.options || []).indexOf(x);
      el.innerHTML = L.map((x, k) => `<button type="button" data-exrot="${idxOf(x)}" class="${k ? '' : 'best'}" title="map ${num(x.map, 2)} · clash ${num(x.clash, 2)} · score ${num(x.score, 2)}: try it (a refinement starts, Enter keeps it)"><span>${esc(x.name)} · ${num(100 * (x.freq || 0), 1)} %</span><i>map ${num(x.map, 2)}${k ? '' : ' ★'}</i></button>`).join('')
        + (out.current ? `<div class="ex-muted" style="padding:2px 8px" title="the side chain as it is now, scored as the options (map, clashes, library)">now: map ${num(out.current.map, 2)}${out.current.score >= L[0].score - 1e-6 ? ' · already the best' : ''}</div>` : '');
      el.querySelectorAll('[data-exrot]').forEach(b => b.onclick = () => ed.rotamerAt(+b.dataset.exrot));
      rotFor = r;
    }
  };
  // ------------------------------------------------------------------ history: every accepted edit with its effect; versions
  const log = [];          // {n, what, d: health change of this edit}
  let lastModel = null;
  const drawHist = () => {
    const el = R_('#exhist'); if (!el) return;
    const vd = Q('#mzvd'), lg = Q('#mzlog');           // (taken before the list is drawn again: it would drop them)
    el.innerHTML = `<div><div class="ex-sub">Accepted edits <span class="ex-muted">${edits} kept${ed && ed.info && ed.info.redo ? ` · ${ed.info.redo} to redo` : ''}</span></div>
      <div class="ex-hist" id="exhl">${log.length ? log.slice().reverse().map(h => `<div class="${h.n > edits ? 'undone' : ''}"><b>${h.n}. ${esc(h.what)}</b>${h.n <= edits && h.n < edits ? `<button type="button" data-exundo="${h.n}" title="undo every edit after this one (they stay to redo)">Undo to here</button>` : '<span></span>'}
        <span class="d">${h.d ? Object.entries(h.d).map(([k, v]) => `<span class="${v.c}">${esc(v.t)}</span>`).join(' · ') : ''}</span></div>`).join('')
        : `<span class="ex-muted">${edits ? `${edits} edits from an earlier session` : 'none yet: each accepted edit is listed here with what it did to the model'}</span>`}</div></div>
      <div class="ex-muted" id="exhlog"></div>`;
    el.querySelectorAll('[data-exundo]').forEach(b => b.onclick = async () => { const n = +b.dataset.exundo; for (let k = edits; k > n && alive; k--) { await ed.undo(); } });
    if (vd) { vd.open = true; el.appendChild(vd); }
    if (lg) R_('#exhlog').appendChild(lg);
  };
  const HD = [['cc_mask', 'CC', 3, 1], ['q', 'Q', 3, 1], ['rama_outliers', 'Rama', 0, -1], ['rotamer_outliers', 'rot', 0, -1], ['clash_score', 'clash', 1, -1]];
  const diffOf = (a, b) => { const out = {};
    for (const [k, l, d, dir] of HD) { if (!isNum(a[k]) || !isNum(b[k])) continue; const x = b[k] - a[k]; if (Math.abs(x) < 0.5 * Math.pow(10, -d)) continue;
      out[k] = {t: `${l} ${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`, c: x * dir > 0 ? 'better' : 'worse'}; }
    return Object.keys(out).length ? out : null; };
  // ------------------------------------------------------------------ Whole model, Build, Deposition check
  let run = null;
  const wm = mkLeft('whole', `<div class="ex-wm" id="exwm"></div>`);
  const bl = mkLeft('build', `<div class="ex-wm" id="exbl"></div>`);
  // ------------------------------------------------------------------ the sequence viewer (seqview.py)
  const seqEl = R_('#exseq');
  let SQ = null, sqChain = ls(`celeris-ex-seqch-${job}`) || '', sqColour = ls('celeris-ex-seqc') || 'q', sqOpen = ls('celeris-ex-seqopen') === '1', sqFind = '', sqLoading = false;
  let sqFasta = ls(`celeris-ex-fasta-${job}`) || '';
  const seqRow = ti => { if (!SQ) return null; const T = c.trace(); if (!T) return null; const k = String(T.residues.key[ti] || '');
    for (const ch of SQ.chains) { const x = ch._byKey && ch._byKey.get(k); if (x) return x; } return null; };
  const colourOf = (x, how) => {
    if (!x) return 'transparent';
    const qe = RS.q_expected ?? 0.5;
    if (how === 'problems') return x.problems && x.problems.length ? '#EC835A' : '#5f8f7a';
    if (how === 'b') { const b = x.b; if (!isNum(b)) return '#7c8390'; const t = Math.max(0, Math.min(1, (b - 20) / 120)); return `hsl(${200 - 200 * t}, 55%, 58%)`; }
    const v = how === 'cc' ? x.cc : x.q;
    if (!isNum(v)) return '#7c8390';
    const good = how === 'cc' ? 0.7 : qe - 0.05, poor = how === 'cc' ? 0.4 : qe - 0.3;
    return v >= good ? '#4fb7c4' : v >= poor ? '#d9b44a' : '#e2675c';
  };
  const loadSeq = async () => {
    if (sqLoading) { loadSeq.again = true; return; }
    sqLoading = true;
    try {
      const out = await o.api('/api/project/modelzone/sequence', {job, fasta: sqFasta});
      const T = c.trace();
      for (const ch of out.chains || []) {
        ch._byKey = new Map(); ch._ti = new Map();
        for (const x of ch.residues) { const k = `${ch.chain}:${x.num}:${x.name}`; x.ti = c.keyTi(k); ch._byKey.set(k, x); }
      }
      SQ = out;
      const all = seqChains();
      if (!all.some(ch => ch.chain === sqChain)) sqChain = all.length ? all[0].chain : '';
      drawSeq(); if (rsel >= 0 && rtab === 'residue') drawResidue();
      if (scope === 'element') applyScope();       // (the helix / strand / loop needs the sequence's structure)
      drawDepositIfOn(); if (mode === 'build') drawBuild();
      if (out.cc_pending && alive) { clearTimeout(sqT); sqT = setTimeout(loadSeq, 3000); }   // (the per-residue CC still being made: asked again)
      void T;
    } catch (e) { seqEl.innerHTML = `<div class="ex-seqh"><b>Sequence</b><span class="ex-muted">${esc(e.message)}</span></div>`; }
    finally { sqLoading = false; if (loadSeq.again) { loadSeq.again = false; setTimeout(loadSeq, 100); } }
  };
  let sqT = 0;
  const seqSoon = () => { clearTimeout(sqT); sqT = setTimeout(loadSeq, 700); };
  const chainOf = () => seqChains().find(ch => ch.chain === sqChain) || null;
  // each chain's tail (modelgeom chainTail: its ligands, sugars, ions and waters, and any residue the polymer line does
  // not show; made again when the trace or the sequence changes): cells after the chain's last polymer residue, behind
  // a divider, ligands first, then ions, then waters (more than WATERS_GROUPED: one cell "HOH ×523" until clicked); a
  // chain with a tail only gets its own line (seqChains). Q / CC / B / problems of a tail cell: the report's row.
  const MG = () => window.CelerisModelGeom;
  let tlT = null, tlN = -1, tlS = null, tlC = {}, tlX = [];
  const wOpen = new Set();                     // (the chains whose waters are shown one by one)
  const tails = () => {
    const T = c.trace(); if (!T || !MG() || !MG().chainTail) return {};
    const nk = ((T.residues || {}).key || []).length;
    if (T !== tlT || nk !== tlN || SQ !== tlS) {
      tlT = T; tlN = nk; tlS = SQ;
      const shown = SQ ? new Set(SQ.chains.flatMap(ch => ch.residues.map(x => x.ti)).filter(t => t >= 0)) : null;
      tlC = MG().chainTail(T, null, shown);
      tlX = SQ ? MG().tailChains(tlC, SQ.chains.map(ch => ch.chain)).map(chain => ({chain, kind: 'other', length: 0, residues: [], sequence: '', tail_only: true})) : [];
    }
    return tlC;
  };
  const chainTail = chain => tails()[chain] || [];
  const seqChains = () => SQ ? (tails(), SQ.chains.concat(tlX)) : [];
  const tailRow = ti => {
    const T = c.trace(), i = c.rIdx(String(T.residues.key[ti] || '')), at = a => i !== undefined && a ? a[i] : null;
    const pr = i !== undefined && MG().residueProblems ? MG().residueProblems(R, i, RS.q_expected).filter(p => !MG().MINOR.has(p.kind)).map(p => p.kind) : [];
    return {q: at(R.q), cc: at(R.cc), b: at(R.b) ?? (T.residues.b ? T.residues.b[ti] : null), problems: pr};
  };
  const TAIL_WORD = {0: 'not in the sequence line', 1: 'not in the sequence line', 2: 'water', 3: 'ion', 4: 'sugar', 5: 'ligand'};
  const tailHtml = (chain, sep = true) => {
    const L = chainTail(chain); if (!L.length) return '';
    const mean = (rows, k) => { const v = rows.map(r => r[k]).filter(isNum); return v.length ? v.reduce((s, a) => s + a, 0) / v.length : null; };
    const cells = MG().tailCells(L, wOpen.has(chain)).map(x => {
      if (x.group) {
        const rows = x.members.map(tailRow), np = rows.filter(r => r.problems.length).length;
        const row = {q: mean(rows, 'q'), cc: mean(rows, 'cc'), b: mean(rows, 'b'), problems: np ? ['water'] : []};
        return `<span data-exsw="${esc(chain)}" class="lig grp${x.members.includes(rsel) ? ' cur' : ''}${np ? ' pb' : ''}" style="background:${colourOf(row, sqColour)}" title="${esc(`${x.n} waters in chain ${chain}${isNum(row.q) ? ` · mean Q ${num(row.q, 2)}` : ''}${np ? ` · ${np} with problems` : ''} · click: show them one by one`)}">${esc(`${x.name} ×${x.n}`)}</span>`;
      }
      const row = tailRow(x.ti);
      return `<span data-exsr="${x.ti}" class="lig${x.ti === rsel ? ' cur' : ''}${row.problems.length ? ' pb' : ''}" style="background:${colourOf(row, sqColour)}" title="${esc(`${chain} ${x.num} ${x.name} · ${TAIL_WORD[x.kind] || 'ligand'}${isNum(row.q) ? ` · Q ${num(row.q, 2)}` : ''}${isNum(row.cc) ? ` · CC ${num(row.cc, 2)}` : ''}${isNum(row.b) ? ` · B ${num(row.b, 0)}` : ''}${row.problems.length ? ' · ' + row.problems.join(', ') : ''}`)}">${esc(`${x.name} ${x.num}`)}</span>`;
    });
    const fold = wOpen.has(chain) && L.filter(x => x.kind === MG().WATER).length > MG().WATERS_GROUPED ? `<span data-exsw="${esc(chain)}" class="lig fold" title="the waters as one cell again">‹ fold waters</span>` : '';
    return `${sep ? '<span class="tsep" title="after the polymer: the chain\'s ligands, ions and waters"></span>' : ''}${cells.join('')}${fold}`;
  };
  const columns = ch => G().columns(ch);
  const findHits = ch => ch ? G().motifHits(ch.sequence || '', sqFind) : new Set();
  const drawSeq = () => {
    const ch = chainOf();
    const refs = SQ ? SQ.references || [] : [];
    seqEl.classList.toggle('open', sqOpen);
    const head = `<div class="ex-seqh"><b>Sequence</b>
      <select id="exsqch" aria-label="chain">${seqChains().map(x => `<option value="${esc(x.chain)}" ${x.chain === sqChain ? 'selected' : ''}>chain ${esc(x.chain)}${x.tail_only ? ` · ${esc(MG().tailText(chainTail(x.chain), false))}` : ''}</option>`).join('')}</select>
      ${sqOpen ? `<span class="ex-muted">against</span><select id="exsqref" aria-label="sequences to compare with"><option value="">${refs.length ? `the sample's sequences (${refs.filter(r => r.source === 'sample').length})${sqFasta ? ' + pasted' : ''}` : 'no sequence: paste a FASTA'}</option><option value="paste">paste a FASTA…</option>${sqFasta ? '<option value="clear">forget the pasted FASTA</option>' : ''}</select>
        <span class="ex-muted">colour by</span><span class="seg" role="radiogroup" aria-label="colour by">${[['q', 'Q'], ['cc', 'CC'], ['problems', 'Problems'], ['b', 'B']].map(([k, l]) => `<button type="button" role="radio" data-exsc="${k}" aria-checked="${k === sqColour}" class="${k === sqColour ? 'on' : ''}">${l}</button>`).join('')}</span>
        <label class="ex-muted" for="exsqf">Find</label><input id="exsqf" value="${esc(sqFind)}" placeholder="NPxxY" title="a motif in the model's sequence (x: any residue); Enter goes to the next">` : ''}
      ${sqOpen ? '' : '<div class="ex-seqline" id="exsql" tabindex="0" role="region" aria-label="sequence"></div>'}
      <button type="button" id="exsqo" title="${sqOpen ? 'fold the sequence viewer' : 'the sequence viewer: the alignment with the sample\'s sequence, mismatches, unmodelled stretches, structure, problems'}">${sqOpen ? 'Collapse ▾' : 'Expand ▴'}</button></div>`;
    let body = '';
    if (sqOpen && SQ) {
      const all = seqChains();
      const chips = all.slice(0, 24).map(x => { if (x.tail_only) return `<button type="button" data-exsqc="${esc(x.chain)}" class="${x.chain === sqChain ? 'on' : ''}" title="no polymer residues">${esc(x.chain)} · ${esc(MG().tailText(chainTail(x.chain), false))}</button>`;
        const mm = (x.mismatches || []).length, un = (x.unmodelled || []).reduce((s, g) => s + g.length, 0);
        return `<button type="button" data-exsqc="${esc(x.chain)}" class="${x.chain === sqChain ? 'on' : ''}" title="${esc(x.note || '')}">${esc(x.chain)}${x.reference ? ` · ${esc(x.reference)}` : ''} · ${x.length} aa${x.residues.length ? ` · ${esc(x.residues[0].num)}–${esc(x.residues[x.residues.length - 1].num)}` : ''}${chainTail(x.chain).length ? ` + ${esc(MG().tailText(chainTail(x.chain)))}` : ''}${x.reference ? ` · <span class="${mm ? 'bad' : ''}">${mm} mismatch${mm === 1 ? '' : 'es'}</span>${un ? ` · ${un} unmodelled` : ''}` : ''}</button>`; }).join('')
        + (all.length > 24 ? `<span class="ex-muted">+${all.length - 24} chains in the menu</span>` : '');
      let aln = '';
      if (ch && ch.tail_only) aln = `<div class="ex-aln" id="exaln"><div class="r m"><i>Model</i>${tailHtml(ch.chain, false)}</div></div>
          <div class="ex-muted" style="font-size:11.5px">chain ${esc(ch.chain)} has no polymer residues: ${esc(MG().tailText(chainTail(ch.chain), false))}</div>`;
      else if (ch) {
        const cols = columns(ch), hits = findHits(ch), ref = ch.reference_sequence || '';
        const idx = new Map(ch.residues.map((x, k) => [x, k]));
        const ruler = cols.map((cc, k) => { const n = cc.p ?? (cc.x ? +String(cc.x.num).replace(/\D/g, '') : null); return `<span>${n && n % 10 === 0 ? '|' : n && n % 10 === 5 ? '·' : ' '}</span>`; }).join('');
        const rnum = (() => { let s = ''; let skip = 0; cols.forEach(cc => { if (skip) { skip--; return; } const n = cc.p ?? (cc.x ? +String(cc.x.num).replace(/\D/g, '') : null);
          if (n && n % 10 === 0) { const t = String(n); s += `<span style="width:${t.length}ch;text-align:left">${t}</span>`; skip = t.length - 1; } else s += '<span> </span>'; }); return s; })();
        const fasta = ref ? cols.map(cc => cc.p ? `<span class="${cc.x ? '' : 'miss'}">${esc(ref[cc.p - 1])}</span>` : '<span>-</span>').join('') : '';
        const model = cols.map(cc => { if (!cc.x) return '<span class="none">-</span>'; const k = idx.get(cc.x);
          return `<span data-exsr="${cc.x.ti ?? -1}" data-k="${k}" class="${cc.x.match === 'x' ? 'x' : ''}${cc.x.ti === rsel ? ' cur' : ''}${hits.has(k) ? ' hit' : ''}" style="background:${colourOf(cc.x, sqColour)}" title="${esc(`${ch.chain} ${cc.x.num} ${cc.x.name}`)}${cc.x.match === 'x' ? esc(` · the sequence has ${ref[cc.p - 1]}`) : cc.x.match === '+' ? ' · not in the sequence' : ''} · Q ${num(cc.x.q, 2)} · CC ${num(cc.x.cc, 2)}${cc.x.problems.length ? ' · ' + esc(cc.x.problems.join(', ')) : ''}">${esc(cc.x.one)}</span>`; }).join('');
        const ss = cols.map(cc => `<span>${cc.x ? (cc.x.ss === 'H' ? 'H' : cc.x.ss === 'E' ? 'E' : '~') : ' '}</span>`).join('');
        const pb = cols.map(cc => `<span>${cc.x && cc.x.problems.length ? '▲' : ' '}</span>`).join('');
        const nDiff = ch.residues.filter(x => x.match === 'x' || x.match === '+').length;   // (a row of X / + where they differ)
        const dif = ref && nDiff ? cols.map(cc => cc.x && cc.x.match === 'x' ? `<span title="${esc(`${ch.chain} ${cc.x.num}: the model has ${cc.x.name}, the sequence ${ref[cc.p - 1]}`)}">X</span>`
          : cc.x && cc.x.match === '+' ? '<span class="ins" title="not in the sequence">+</span>' : '<span> </span>').join('') : '';
        aln = `<div class="ex-aln" id="exaln"><div class="r ruler"><i></i>${rnum}</div><div class="r ruler"><i></i>${ruler}</div>
          ${ref ? `<div class="r f"><i title="${esc(ch.reference)}">${esc(String(ch.reference).slice(0, 12))}</i>${fasta}</div>` : ''}
          <div class="r m"><i>Model</i>${model}${tailHtml(ch.chain)}</div>${dif ? `<div class="r d"><i>Differs</i>${dif}</div>` : ''}<div class="r"><i>Structure</i>${ss}</div><div class="r p"><i>Problems</i>${pb}</div></div>
          <div class="ex-muted" style="font-size:11.5px">${ch.reference ? `${esc(ch.reference)}: identity ${num(100 * ch.identity, 1)} % · covers ${num(100 * ch.coverage, 0)} % of it${(ch.unmodelled || []).length ? ` · not modelled: ${ch.unmodelled.map(g => esc(`${g.start}–${g.end} (${g.where})`)).join(', ')}` : ''}${(ch.mismatches || []).length ? ` · differs: ${ch.mismatches.slice(0, 8).map(m => esc(`${m.ref}${m.num}${m.model}`)).join(' ')}${ch.mismatches.length > 8 ? ' …' : ''}` : ''}${(ch.insertions || []).length ? ` · not in the sequence: ${ch.insertions.map(g => esc(`${g.start}–${g.end}`)).join(', ')}` : ''}` : esc(ch.note || '')}</div>`;
      }
      body = `<div class="ex-seqb"><div class="ex-seqchains">${chips}</div>${aln}
        <div class="ex-seqleg"><span><i style="background:#4fb7c4"></i>${sqColour === 'cc' ? 'CC ≥ 0.7' : 'Q good'}</span><span><i style="background:#d9b44a"></i>fair</span><span><i style="background:#e2675c"></i>poor</span><span><i style="background:transparent;border:1px solid var(--ink3)"></i>not modelled</span><span><b style="color:var(--bad)">X</b> differs from the sequence</span><span>Click: go there · Shift-click: a range (Whole model, Build)</span></div></div>`;
    }
    seqEl.innerHTML = head + body;
    if (!sqOpen && ch) {
      const line = seqEl.querySelector('#exsql');
      const rs = ch.reference_sequence || '';
      line.innerHTML = ch.residues.map(x => `${x.gap_before || x.break_before ? '<span class="gap">·</span>' : ''}<span data-exsr="${x.ti ?? -1}" class="${x.ti === rsel ? 'cur' : ''}${x.match === 'x' ? ' x' : ''}" style="background:${colourOf(x, sqColour)}" title="${esc(`${ch.chain} ${x.num} ${x.name}${x.match === 'x' && x.ref_pos ? ` · differs: the sequence has ${rs[x.ref_pos - 1]}` : ''} · Q ${num(x.q, 2)}${x.problems.length ? ' · ' + x.problems.join(', ') : ''}`)}">${esc(x.one)}</span>`).join('') + tailHtml(ch.chain, ch.residues.length > 0);
    }
    const ch_ = seqEl.querySelector('#exsqch'); if (ch_) ch_.onchange = e => { sqChain = e.target.value; ls(`celeris-ex-seqch-${job}`, sqChain); drawSeq(); };
    seqEl.querySelector('#exsqo').onclick = () => { sqOpen = !sqOpen; ls('celeris-ex-seqopen', sqOpen ? '1' : '0'); drawSeq(); fitSoon(); };
    seqEl.querySelectorAll('[data-exsqc]').forEach(b => b.onclick = () => { sqChain = b.dataset.exsqc; ls(`celeris-ex-seqch-${job}`, sqChain); drawSeq(); });
    seqEl.querySelectorAll('[data-exsc]').forEach(b => b.onclick = () => { sqColour = b.dataset.exsc; ls('celeris-ex-seqc', sqColour); drawSeq(); });
    const rf = seqEl.querySelector('#exsqref');
    if (rf) rf.onchange = e => {
      if (e.target.value === 'paste') { const t = window.prompt('A FASTA (">name" lines, then the sequence) to compare the chains with:', sqFasta || '>'); if (t !== null) { sqFasta = t.trim(); ls(`celeris-ex-fasta-${job}`, sqFasta); loadSeq(); } }
      else if (e.target.value === 'clear') { sqFasta = ''; ls(`celeris-ex-fasta-${job}`, ''); loadSeq(); }
      e.target.value = '';
    };
    const fi = seqEl.querySelector('#exsqf');
    if (fi) { fi.oninput = () => { sqFind = fi.value; const k = fi.selectionStart; drawSeq(); const f2 = seqEl.querySelector('#exsqf'); f2.focus(); f2.setSelectionRange(k, k); };
      fi.onkeydown = e => { if (e.key !== 'Enter') return; e.preventDefault(); const chh = chainOf(), hits = [...findHits(chh)].sort((a, b) => a - b); if (!hits.length) return;
        const cur = chh.residues.findIndex(x => x.ti === rsel); const nx = hits.find(k => k > cur + 0) ?? hits[0]; const x = chh.residues[nx]; if (x && x.ti >= 0) c.goTi(x.ti, 'space'); }; }
    seqEl.querySelectorAll('[data-exsw]').forEach(s => s.onclick = () => { const k = s.dataset.exsw; if (wOpen.has(k)) wOpen.delete(k); else wOpen.add(k); drawSeq(); });
    seqEl.querySelectorAll('[data-exsr]').forEach(s => s.onclick = e => {
      const ti = +s.dataset.exsr; if (ti < 0) return;
      if ((e.shiftKey || e.altKey) && rsel >= 0) return rangeTo(ti);
      c.goTi(ti, 'space');
    });
    const cur = seqEl.querySelector('.cur'); if (cur) cur.scrollIntoView({block: 'nearest', inline: 'center'});
    markSeq();
  };
  const rangeTo = ti => {
    const T = c.trace(), ch = String(T.residues.key[rsel]).split(':')[0];
    if (String(T.residues.key[ti]).split(':')[0] !== ch) { msg(`A range is on one chain: Shift-click a residue of chain ${ch}`, true); return; }
    // The sequence puts ligands before ions and waters, even if the file interleaves them.
    const line = seqChains().find(x => x.chain === ch), tail = MG().tailCells(chainTail(ch), true).map(x => x.ti);
    const order = line ? line.residues.map(x => x.ti).filter(k => k >= 0 && chainOfR(k) === ch) : [];
    if (!line) {  // A 3D selection before the sequence has loaded.
      const others = new Set(tail);
      for (const k of chainList(rsel)) if (!others.has(k)) order.push(k);
    }
    const ids = order.concat(tail), a = ids.indexOf(rsel), b = ids.indexOf(ti);
    if (a < 0 || b < 0) { msg('Choose the range again when the sequence has loaded', true); return; }
    const L = ids.slice(Math.min(a, b), Math.max(a, b) + 1);
    rangeSel = L;
    setScope('range');
    msg(`${L.length} residues chosen: Rigid fit, Morph and Refine act on them (R, D, Shift+J); Esc clears`);
  };
  let rangeSel = [];
  // ------------------------------------------------------------------ the selection: the residues the tools take, tinted in
  // the view (modelview selection) and outlined in the sequence before anything runs. Scopes: range (Shift- or Alt-click a
  // second residue: the residues between them on one chain), element (the helix / strand / loop of the residue, the
  // sequence viewer's structure), domain (modelmorph.chain_domains via op domains), chain; the loop key (Shift+T) takes the
  // residue +- n along the chain (ends and breaks stop it). Range / element / domain go to the editor as its range (the
  // zone tools take it); chain uses the chain tools.
  let selTarget = [], selKind = '', domains = null, domainsAsk = null, loop = null, caCache = null;
  const SELS = ['range', 'element', 'domain', 'chain'];
  const keyOf = r => String(((c.trace() || {}).residues || {key: []}).key[r] || '');
  const chainOfR = r => keyOf(r).split(':')[0];
  const sameList = (a, b) => !!a && !!b && a.length === b.length && a.every((x, k) => x === b[k]);
  const caOfRes = () => { const T = c.trace(); if (caCache && caCache.T === T) return caCache.a;
    const n = T.residues.key.length, a = new Int32Array(n).fill(-1);
    for (const at of T.ca || []) { const r = T.res[at]; if (r >= 0 && r < n && a[r] < 0) a[r] = at; }
    caCache = {T, a}; return a; };
  const linked = (r, q) => {                        // r and q next to each other in one chain, no break (C-alpha 4.5 A, P 7.5 A)
    const T = c.trace(), n = T.residues.key.length; if (q < 0 || q >= n || chainOfR(r) !== chainOfR(q)) return false;
    const a = caOfRes(), i = a[r], j = a[q]; if (i < 0 || j < 0) return false;
    const X = T.xyz, d = Math.hypot(X[3 * i] - X[3 * j], X[3 * i + 1] - X[3 * j + 1], X[3 * i + 2] - X[3 * j + 2]) * (T.apix || 1);
    return d < (String(T.element[i]).toUpperCase() === 'P' ? 7.5 : 4.5); };
  const around = (r, n) => { const L = [r]; let lo = r, hi = r;
    for (let k = 0; k < n && linked(lo, lo - 1); k++) L.unshift(--lo);
    for (let k = 0; k < n && linked(hi, hi + 1); k++) L.push(++hi);
    return L; };
  const ssOf = r => { const x = seqRow(r); return x ? (x.ss === 'H' || x.ss === 'E' ? x.ss : '-') : null; };
  const elementOf = r => { const s_ = ssOf(r); if (s_ === null) return [r]; const L = [r]; let lo = r, hi = r;
    while (linked(lo, lo - 1) && ssOf(lo - 1) === s_) L.unshift(--lo);
    while (linked(hi, hi + 1) && ssOf(hi + 1) === s_) L.push(++hi);
    return L; };
  const chainList = r => { const ch = chainOfR(r), K = c.trace().residues.key, L = []; for (let k = 0; k < K.length; k++) if (String(K[k]).split(':')[0] === ch) L.push(k); return L; };
  const domainList = r => { if (!domains || !domains.label) return null; const d = domains.label[r]; if (d === undefined || d < 0) return [r];
    const L = []; domains.label.forEach((x, k) => { if (x === d) L.push(k); }); return L; };
  const loadDomains = () => {
    if (domains || !ed) return Promise.resolve(domains);
    if (!domainsAsk) domainsAsk = ed.call('domains', {}).then(r => { domains = r.domains; return domains; })
      .catch(e => { msg(`Domains: ${e.message}`, true); return null; }).finally(() => { domainsAsk = null; });
    return domainsAsk; };
  const SS_WORD = {H: 'helix', E: 'strand', '-': 'loop'};
  const selDescribe = (L, kind) => {
    if (!L.length) return '';
    const a = keyOf(L[0]).split(':'), b = keyOf(L[L.length - 1]).split(':');
    const what = kind === 'element' ? (SS_WORD[ssOf(L[0])] || 'element') : kind === 'domain' ? `domain ${domains && domains.label[L[0]] >= 0 ? domains.label[L[0]] + 1 : ''}`
      : kind === 'chain' ? 'chain' : kind === 'loop' ? 'loop refine' : kind === 'run' ? 'running on' : 'range';
    return `${what} ${a[0]} ${a[1]}–${b[1]} · ${L.length} residue${L.length === 1 ? '' : 's'}`; };
  const markSeq = () => { const S = new Set(selTarget); seqEl.querySelectorAll('[data-exsr]').forEach(x => x.classList.toggle('tg', S.has(+x.dataset.exsr))); };
  const showSel = (L, kind) => {
    const was = selTarget; selTarget = (L || []).slice(); selKind = selTarget.length ? kind : '';
    if (ov && ov.selection && !sameList(was, selTarget)) ov.selection(selTarget);
    markSeq();
    const el = R_('#exselinfo'); if (el) { el.textContent = selTarget.length ? `${selDescribe(selTarget, kind)}${kind === 'run' ? '' : ' · Esc clears'}` : ''; el.hidden = !selTarget.length; }
  };
  const applyScope = async () => {
    if (run && run.busy) return;
    if (!SELS.includes(scope) || rsel < 0) { if (ed && ed.range_ && ed.range_.length) ed.range([]); showSel([], scope); return; }
    let L = scope === 'range' ? rangeSel : scope === 'element' ? elementOf(rsel) : scope === 'chain' ? chainList(rsel) : null;
    if (scope === 'domain') {
      if (!domains) { showSel([], scope); msg('Finding the structural domains (once per model)…'); await loadDomains(); if (scope !== 'domain' || !alive) return; }
      L = domainList(rsel) || [rsel];
    }
    if (ed) { if (scope === 'chain') { if (ed.range_ && ed.range_.length) ed.range([]); } else if (!sameList(ed.range_, L)) ed.range(L); }
    showSel(L, scope);
  };
  // the loop key: the residue +- n along its chain, refined together (Shift+T; again within a second: 2 more)
  let loopN = Math.max(3, Math.min(15, +ls('celeris-ex-loopn') || 9));
  const loopRange = (n, r = rsel) => r >= 0 ? around(r, (n - 1) >> 1) : [];
  const loopRun = (n, r = rsel) => {
    if (!ed || r < 0) { msg('Choose a residue first', true); return; }
    if (ed.busy) { msg('The editor is busy with the last request: Loop again in a moment', true); applyScope(); return; }
    const L = loopRange(n, r); showSel(L, 'loop');
    ed.refineResidues(L);
  };
  const loopKey = () => {
    if (rsel < 0) { msg('Choose a residue first', true); return; }
    if (loop && loop.r === rsel) { loop.n = Math.min(21, loop.n + 2); clearTimeout(loop.t); } else { if (loop) clearTimeout(loop.t); loop = {n: loopN, r: rsel}; }
    const L = loopRange(loop.n, loop.r); showSel(L, 'loop');
    msg(`Loop refine: ${L.length} residues (Shift+T again: 2 more)…`);
    loop.t = setTimeout(() => { const {n, r} = loop; loop = null; loopRun(n, r); }, 900);     // (around the residue the key was pressed on)
  };
  // ------------------------------------------------------------------ messages (the edit card's line)
  const msg = (t, err) => { if (ed) ed.message(t, err); };
  // ------------------------------------------------------------------ the edit card
  let scope = ls('celeris-ex-scope') || 'residue';
  const SCOPES = [['residue', 'residue'], ['zone', 'zone (radius)'], ['range', 'range (Shift-click)'], ['element', 'helix / strand / loop (⇧E)'], ['domain', 'domain (⇧O)'],
    ['chain', 'chain (⇧C)'], ['model', 'whole model']];
  const setScope = s => {
    scope = SCOPES.some(x => x[0] === s) ? s : 'residue'; if (scope === 'range' && !rangeSel.length) scope = 'residue';
    ls('celeris-ex-scope', scope === 'range' ? 'residue' : scope); const el = R_('#exscope'); if (el) el.value = scope;
    if (scope !== 'range') rangeSel = [];
    applyScope(); };
  const tool = name => {
    if (!ed) return;
    const click = id => { const b = Q(id); if (b && !b.disabled) b.click(); };
    const sc = ['range', 'element', 'domain'].includes(scope) ? (selTarget.length ? 'range' : 'zone') : scope;
    if (sc === 'range' && !sameList(ed.range_, selTarget)) ed.range(selTarget);       // (exactly the tinted residues)
    if (name === 'rigid') return click(sc === 'chain' || sc === 'model' ? '#mzt-rbc' : '#mzt-rbz');
    if (name === 'morph') return click(sc === 'chain' || sc === 'model' ? '#mzt-flc' : '#mzt-flx');
    if (name === 'refine') { if (sc === 'residue') return ed.act('r'); if (sc === 'chain') return click('#mzt-chain'); if (sc === 'model') return click('#mzt-all'); return click('#mzt-sph'); }
    if (name === 'rot') return click('#mzt-fit');
    if (name === 'tug') return click('#mztug');
  };
  const card = R_('#excard');
  card.innerHTML = `<div class="ex-erow" id="extools">
      <span class="lab">coarse → fine</span>
      <button type="button" data-ext="rigid" title="the scope moved as one body into the map: rotation and shift (Shift+J); a proposal, Enter keeps it">Rigid fit</button><span class="arr">›</span>
      <button type="button" data-ext="morph" title="the scope pulled into the map from several Å: blurred map levels coarse to fine, an elastic network and the helix / strand H-bonds keep its shape (d; Shift+D the chain)">Morph</button><span class="arr">›</span>
      <button type="button" data-ext="refine" title="real-space refinement of the scope, running until Accept (r: the residue or the selection, Shift+R a 9 Å sphere)">Refine<kbd>R</kbd></button>
      <button type="button" data-ext="loop" title="the chosen residue and its neighbours along the chain (ends and breaks stop it), refined together: loop fitting (Shift+T; pressed again within a second: 2 residues more)">Loop<kbd>⇧T</kbd></button><select id="exloopn" class="ex-loopn" aria-label="residues in the loop refinement" title="residues in the loop refinement (the chosen one in the middle)">${[5, 7, 9, 11, 13, 15].map(n => `<option value="${n}">${n}</option>`).join('')}</select><span class="arr">›</span>
      <button type="button" data-ext="rot" title="the library rotamer that fits the map best, then refined (j)">Rotamer<kbd>J</kbd></button>
      <button type="button" data-ext="tug" id="extug" title="tug mode: a drag that starts on an atom pulls it (u); Ctrl-drag pulls at any time">Tug<kbd>U</kbd></button>
      <button type="button" id="exmore" aria-label="more tools" title="every other tool: 3 in a row, neighbours, regularize, anneal, rotamers one by one, pepflip, backrub, fill, rigid / flexible chain; the editor's settings">⋯</button>
      <span class="lab">on</span><select id="exscope" aria-label="what the tools act on">${SCOPES.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select>
      <button type="button" id="exsug" hidden title="the fix suggested for the chosen problem (s)"></button>
      <span class="ex-selinfo" id="exselinfo" hidden></span>
    </div>
    <div class="ex-erow" id="exforces"></div>
    <div class="ex-edet" id="exdet" hidden></div>`;
  card.querySelectorAll('[data-ext]').forEach(b => b.onclick = () => b.dataset.ext === 'loop' ? loopRun(loopN) : tool(b.dataset.ext));
  R_('#exloopn').value = String(loopN);
  R_('#exloopn').onchange = e => { loopN = +e.target.value; ls('celeris-ex-loopn', String(loopN)); if (selKind === 'loop' || rsel >= 0) showSel(loopRange(loopN), 'loop'); };
  R_('#exloopn').onblur = () => { if (selKind === 'loop' && !(ed && (ed.live || ed.pending))) applyScope(); };
  R_('#exscope').value = scope;
  R_('#exscope').onchange = e => setScope(e.target.value);
  R_('#exmore').onclick = () => { const p = R_('#extpop'); p.hidden = !p.hidden; R_('#expop').hidden = true; closeCpop(); sizeCard(); };
  const sizeCard = () => { const rn = R_('#exrun'), h = !card.hidden ? card.offsetHeight : rn && !rn.hidden ? rn.offsetHeight : 0; view.style.setProperty('--excard-h', `${h}px`); };
  observe(card, sizeCard); observe(R_('#exrun'), sizeCard);
  const markSuggested = e => {
    e = e || (QD && qcur !== null ? ['to_fix', 'made_worse'].map(t => (QD[t] || []).find(x => x.r === qcur)).find(Boolean) : null);
    card.querySelectorAll('[data-ext]').forEach(b => b.classList.remove('sug'));
    const sb = R_('#exsug');
    if (!e || !e.fixes || !e.fixes.length || e.r !== rsel) { sb.hidden = true; return; }
    const f = e.fixes[0], t = FIX_TOOL[f.op];
    const b = t && t !== 'more' ? card.querySelector(`[data-ext="${t}"]`) : null;
    if (b) b.classList.add('sug');
    sb.hidden = !!b; sb.className = 'sug'; sb.innerHTML = `${esc(f.label)}<kbd>s</kbd>`; sb.title = `${f.reason ? `${f.reason} · ` : ''}${f.why} (s)`;
    sb.onclick = () => ed && ed.fix(f.op);
  };
  // the effect of the open edit: modelstats.effect (a live refinement's own once it settles; a proposal's asked once)
  let effFor = null, eff = null, effBusy = false, effFail = null;
  const effectNow = () => {
    if (!ed) return null;
    const L = ed.live, P = ed.pending;
    if (L && L.numbers && L.numbers.effect) return L.numbers.effect;
    if (P) {
      if (effFor === P) return eff;
      if (!effBusy && effFail !== P) { effBusy = true; const p = P;
        ed.call('effect', {}).then(r => { if (ed && ed.pending === p) { effFor = p; eff = r.effect; } }).catch(() => { effFail = p; })
          .finally(() => { effBusy = false; if (alive) drawEffect(); }); }     // (a newer proposal meanwhile: asked for now)
      return null;
    }
    return null;
  };
  const dtext = (a, b, d, dir, lab) => {
    if (!isNum(a) || !isNum(b)) return '';
    const x = b - a, same = Math.abs(x) < 0.5 * Math.pow(10, -d);
    return `<span class="${same ? 'same' : x * dir > 0 ? 'better' : 'worse'}">${lab} ${a.toFixed(d)} → ${b.toFixed(d)}</span>`;
  };
  // where the open edit runs (modelzone routes big zones to a free GPU): "GPU", "CPU", "CPU: GPU busy"
  const devOf = () => { const d = ed && ed.live && ed.live.out ? ed.live.out.device_label : ed && ed.pending ? ed.pending.device_label : '';
    return d && (d !== 'CPU' || (ed.live && ed.live.out && ed.live.out.device_why)) ? ` · ${d}` : ''; };
  const drawEffect = () => {
    const el = R_('#exeff'); if (!el || !ed) return;
    const open = !!(ed.live || ed.pending || ed.stale);
    const E = effectNow();
    if (!open || !E || !E.open) {
      el.querySelector('.lab').textContent = (open ? (ed.live && ed.live.phase !== 'settled' ? 'This edit: refining…' : 'This edit: working out its effect…') : 'Ready') + (open ? devOf() : '');
      el.querySelector('.v').innerHTML = '';
      return;
    }
    const zb = E.zone.before, za = E.zone.after, mb = E.model.now, ma = E.model.after;
    const parts = [dtext(zb.q, za.q, 2, 1, 'Q'), dtext(zb.cc, za.cc, 2, 1, 'CC'),
      zb.rotamer_outliers || za.rotamer_outliers ? `<span class="${za.rotamer_outliers < zb.rotamer_outliers ? 'better' : za.rotamer_outliers > zb.rotamer_outliers ? 'worse' : 'same'}">${za.rotamer_outliers ? `${za.rotamer_outliers} rotamer outlier${za.rotamer_outliers > 1 ? 's' : ''}` : 'rotamers ok'}</span>` : '<span class="same">rotamers ok</span>',
      zb.rama_outliers || za.rama_outliers ? `<span class="${za.rama_outliers < zb.rama_outliers ? 'better' : za.rama_outliers > zb.rama_outliers ? 'worse' : 'same'}">Rama outliers ${zb.rama_outliers} → ${za.rama_outliers}</span>` : '',
      `<span class="${za.clashes < zb.clashes ? 'better' : za.clashes > zb.clashes ? 'worse' : 'same'}">clashes ${zb.clashes === za.clashes ? za.clashes : `${zb.clashes} → ${za.clashes}`}</span>`,
      dtext(mb.cc_mask, ma.cc_mask, 3, 1, 'model CC_mask'),
      E.problems.fixed.length ? `<span class="better">${E.problems.fixed.length} fixed</span>` : '', E.problems.new.length ? `<span class="worse">${E.problems.new.length} new</span>` : '',
      `<span class="same">zone of ${za.residues.length} residue${za.residues.length === 1 ? '' : 's'}</span>`].filter(Boolean);
    el.querySelector('.lab').textContent = 'This edit, before you accept' + devOf();
    el.querySelector('.v').innerHTML = parts.join(' · ');
    el.querySelector('.v').title = `${E.problems.fixed.map(p => `fixed ${p.key} ${p.text}`).concat(E.problems.new.map(p => `new ${p.key} ${p.text}`)).join('\n')}`;
  };
  // ------------------------------------------------------------------ the chips over the view (contextual overlays)
  const chips = R_('#exchips'), cpop = R_('#excpop');
  const CHIPS = [['env', 'Environment', '#mzenv'], ['restr', 'Restraints', '#mzrs'], ['ncs', 'NCS copies', '#mzng'], ['start', 'Starting model', '#mzgh'], ['sup', 'Superposed', '#mzrf'], ['meas', 'Measure', '#mzmon'], ['cross', 'Crosshair', '#mzx']];
  let cpopFor = '', cpopPart = null;
  // one Show menu over the view (six chips were too many): each overlay a checkbox with its key, its
  // options (the former chip popovers) under it on ›; the button names what is on
  const OVKEYS = {env: 'e', restr: '', ncs: 'v', cross: 'c', start: '⇧G', sup: 'z', meas: '⇧M'};
  const drawChips = () => {
    const on = CHIPS.filter(([, , id]) => { const b = Q(id); return !!(b && b.checked); }).map(([, l]) => l);
    const names = on.length > 2 ? `${on.slice(0, 2).join(', ')} +${on.length - 2}` : on.join(', ');
    chips.innerHTML = `<button type="button" data-exmenu class="${on.length ? 'on' : ''}" aria-haspopup="true" aria-expanded="${!cpop.hidden}" title="the overlays drawn over the view: environment, restraints, NCS copies, starting model, measurements, crosshair - each with its options">Show ▾${names ? ` <span class="ex-muted">· ${esc(names)}</span>` : ''}</button>`;
    chips.querySelector('[data-exmenu]').onclick = () => { if (cpop.hidden) openCpop(''); else closeCpop(); };
  };
  const releasePart = () => { if (cpopPart) { holder.appendChild(cpopPart); cpopPart = null; } };
  const cpopParts = {};
  const openCpop = k => {
    releasePart();
    cpopFor = k || 'menu'; cpop.dataset.for = cpopFor; cpop.hidden = false; cpop.innerHTML = '';
    const list = document.createElement('div'); list.className = 'ex-ovl'; list.setAttribute('role', 'menu');
    list.innerHTML = CHIPS.map(([key, l, id]) => { const b = Q(id), on = !!(b && b.checked);
      return `<div class="ex-ovr${key === k ? ' sel' : ''}"><label><input type="checkbox" role="menuitemcheckbox" data-ovl="${key}" ${on ? 'checked' : ''}> ${esc(l)}</label>
        <kbd>${OVKEYS[key] || ''}</kbd>${cpopParts[key] ? `<button type="button" class="quiet" data-ovo="${key}" aria-expanded="${key === k}" title="${esc(l)}: its options">${key === k ? '▾' : '›'}</button>` : '<span></span>'}</div>`; }).join('');
    cpop.appendChild(list);
    if (k && cpopParts[k]) { cpopPart = cpopParts[k]; const d = document.createElement('div'); d.className = 'ex-ovd'; d.appendChild(cpopPart); cpop.appendChild(d); }
    list.querySelectorAll('[data-ovl]').forEach(x => x.onchange = () => {
      const [, , id] = CHIPS.find(c => c[0] === x.dataset.ovl), box = Q(id); if (!box) return;
      box.checked = x.checked; box.dispatchEvent(new Event('change', {bubbles: true})); drawChips();
    });
    list.querySelectorAll('[data-ovo]').forEach(b => b.onclick = () => openCpop(b.dataset.ovo === k ? '' : b.dataset.ovo));
    R_('#expop').hidden = true; R_('#extpop').hidden = true;
    drawChips();
  };
  const closeCpop = () => { releasePart(); cpopFor = ''; cpop.dataset.for = ''; cpop.innerHTML = ''; cpop.hidden = true; if (chips.firstElementChild) chips.firstElementChild.setAttribute('aria-expanded', 'false'); };
  const holder = document.createElement('div'); holder.hidden = true; root.appendChild(holder);
  // ------------------------------------------------------------------ the slab (Display > Cross view's controls: one state)
  // its options under the Slab button: on / off, thickness, position in front of the centre, follow the centre (off: the
  // slab stays where it is in the model while the view moves on: modelview slabAnchor). Shift + wheel moves it, Ctrl + wheel
  // its thickness (as before).
  let slabFollow = ls('celeris-ex-slabf') !== '0', slabT = 0;
  const slabOn = () => !!(ov && ov.state && ov.state.clip !== 'off');
  const cl = v => { const b = Q(`[data-cl="${v}"]`); if (b) b.click(); };
  const setIn = (id, v) => { const el = Q(id); if (!el) return; el.value = String(v); el.dispatchEvent(new Event('input', {bubbles: true})); };
  const drawSpop = () => {
    const on = slabOn(), th = Q('#moclt') ? +Q('#moclt').value : 10, dp = ov && ov.slabDepth !== undefined && !slabFollow ? ov.slabDepth : (Q('#mocld') ? +Q('#mocld').value : 0);
    spop.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center"><b>Slab</b><span class="seg" role="radiogroup" aria-label="slab on / off"><button type="button" role="radio" data-exsl="off" aria-checked="${!on}" class="${on ? '' : 'on'}">Off</button><button type="button" role="radio" data-exsl="on" aria-checked="${on}" class="${on ? 'on' : ''}">On</button></span></div>
      <label class="r"><span>Thickness</span><input type="range" id="exslt" min="1" max="30" step="0.5" value="${th}" ${on ? '' : 'disabled'}><output id="exsltv">${th.toFixed(1)} Å</output></label>
      <label class="r"><span>Position</span><input type="range" id="exsld" min="-40" max="40" step="0.5" value="${Math.max(-40, Math.min(40, dp))}" ${on ? '' : 'disabled'}><output id="exsldv">${dp.toFixed(1)} Å</output></label>
      <label style="display:flex;gap:6px;align-items:center"><input type="checkbox" id="exslf" ${slabFollow ? 'checked' : ''} ${on ? '' : 'disabled'}> Follow the centre <span class="h">(off: it stays where it is in the model)</span></label>
      <div class="h">Position: Å in front of (+) or behind (−) the centre. On the view: Shift + wheel moves it, Ctrl + wheel makes it thicker / thinner.</div>`;
    spop.querySelectorAll('[data-exsl]').forEach(b => b.onclick = () => { if ((b.dataset.exsl === 'on') !== slabOn()) cl(b.dataset.exsl === 'on' ? 'slab' : 'off'); if (!slabFollow && slabOn()) ov.slabAnchor(true); drawSpop(); syncSlab(); });
    const t_ = spop.querySelector('#exslt'), d_ = spop.querySelector('#exsld');
    t_.oninput = () => { setIn('#moclt', +t_.value); spop.querySelector('#exsltv').textContent = `${(+t_.value).toFixed(1)} Å`; };
    d_.oninput = () => { if (!slabFollow) ov.slabAnchor(false); setIn('#mocld', +d_.value); if (!slabFollow) ov.slabAnchor(true); spop.querySelector('#exsldv').textContent = `${(+d_.value).toFixed(1)} Å`; };
    spop.querySelector('#exslf').onchange = e => { slabFollow = e.target.checked; ls('celeris-ex-slabf', slabFollow ? '1' : '0'); ov.slabAnchor(!slabFollow && slabOn()); drawSpop(); };
  };
  const placeSpop = () => {
    const b = R_('#mslab'); if (!b) return;
    const V = view.getBoundingClientRect(), B = b.getBoundingClientRect(), D = R_('#exdisp').getBoundingClientRect();
    spop.style.top = `${Math.round(D.bottom - V.top + 6)}px`;
    spop.style.left = `${Math.round(Math.max(8, Math.min(V.width - 268, B.right - V.left - 260)))}px`;
  };
  const syncSlab = () => { const b = R_('#mslab'); if (b) { b.classList.toggle('on', slabOn()); b.setAttribute('aria-pressed', String(slabOn())); } };
  const slabSetup = b => {
    const caret = document.createElement('button'); caret.type = 'button'; caret.id = 'exslabo'; caret.textContent = '▾'; caret.title = 'the slab\'s options: thickness, position, follow the centre';
    caret.setAttribute('aria-label', 'slab options'); b.after(caret);
    b.title = 'only a slab across the view, map and model (click: on / off and its options; Shift + wheel moves it, Ctrl + wheel its thickness)';
    b.onclick = () => { const on = !slabOn(); cl(on ? 'slab' : 'off'); if (on) { if (!slabFollow) ov.slabAnchor(true); placeSpop(); drawSpop(); spop.hidden = false; } else { ov.slabAnchor(false); spop.hidden = true; } syncSlab(); };
    caret.onclick = () => { if (spop.hidden) { placeSpop(); drawSpop(); spop.hidden = false; pop.hidden = true; } else spop.hidden = true; };
    // the position read-out follows a fixed slab while the view moves (and the wheel's changes)
    const tick = () => { if (!alive) return; if (!spop.hidden) { const o_ = spop.querySelector('#exsldv'), d_ = spop.querySelector('#exsld');
      const dp = ov && !slabFollow && ov.slabDepth !== undefined ? ov.slabDepth : (Q('#mocld') ? +Q('#mocld').value : 0); const th = Q('#moclt') ? +Q('#moclt').value : 10;
      if (o_ && document.activeElement !== d_) { o_.textContent = `${dp.toFixed(1)} Å`; d_.value = String(Math.max(-40, Math.min(40, dp))); }
      const tv = spop.querySelector('#exsltv'), ti = spop.querySelector('#exslt'); if (tv && document.activeElement !== ti) { tv.textContent = `${th.toFixed(1)} Å`; ti.value = String(th); } }
      syncSlab(); slabT = setTimeout(tick, 300); };
    tick();
  };
  // the view as text (web/viewmatrix.js): Copy view / Set view at the foot of Rendering; ?view= in the address sets it
  function viewMatrix(v) {
    const h = document.createElement('h5'); h.textContent = 'View'; const box = document.createElement('div');
    pop.appendChild(h); pop.appendChild(box);
    const setRange = (id, x) => { const el = Q(id); if (el) { el.value = String(x); el.dispatchEvent(new Event('input')); } };
    const vm = window.CelerisViewMatrix.bind({viewer: () => v.vw, model: () => v.ov,
      frame: () => { const T = c.trace(); return T ? {origin: T.origin, apix: T.apix} : null; },
      fingerprint: () => { const T = c.trace(), hd = v.vw.head || {}; return {atoms: T ? T.n_atoms : 0, map: hd.box ? {box: hd.box, apix: hd.apix_file} : null}; },
      setClip: cl => {                               // the Cross view's own controls, then the exact numbers
        const b = Q(`[data-cl="${cl ? cl.mode : 'off'}"]`); if (b) b.click();
        if (cl) { setRange('#mocld', cl.depth); setRange('#moclt', cl.thick); v.ov.set({clip_depth_a: cl.depth, clip_thick_a: cl.thick}); }
      }});
    vm.panel(box);
    vm.fromUrl(() => v.vw.head && performance.now() - root._viewAt > 1500, out => msg(out.error ? `View in the address: ${out.error}` : out.warning || 'View set from the address', !!out.error));
  }
  // ------------------------------------------------------------------ the display bar (modelreport's bar, compact) and More
  const pop = R_('#expop'), spop = R_('#exspop');
  const viewerReady = v => {
    ov = v.ov; root._viewAt = performance.now();
    const disp = R_('#exdisp'), qbar = Q('#mrqbar');
    disp.innerHTML = '';
    if (!qbar) return;
    const groups = [...qbar.children];
    const qModel = groups[0], qDen = groups[1];
    const thr = qbar.querySelector('.v3one');
    const qMk = qbar.querySelector('.mr-mk');
    if (qModel) { const s = qModel.querySelector('.seg'); if (s) { const g = document.createElement('span'); g.className = 'mr-qg'; g.appendChild(s); disp.appendChild(g); } }
    const add = el => { if (el) disp.appendChild(el); };
    const sep = () => { const s = document.createElement('span'); s.className = 'sepv'; disp.appendChild(s); };
    if (qDen) { const s = qDen.querySelector('.seg'); if (s) { sep(); const g = document.createElement('span'); g.className = 'mr-qg'; g.appendChild(s); disp.appendChild(g); } }
    if (thr) { sep(); add(thr); }
    const slab = qbar.querySelector('#mslab'); if (slab) { sep(); add(slab); slabSetup(slab); }
    const more = document.createElement('button'); more.type = 'button'; more.id = 'exdmore'; more.textContent = 'Rendering ▾'; more.title = 'everything else of the display: colours, look, material, sticks within, ligands, waters, density zone, mesh, depth and focus, cross view, markers, touchpad mode, the view as text to copy or set (the maps: the Maps tab)';
    add(more);
    more.onclick = () => { pop.hidden = !pop.hidden; closeCpop(); R_('#extpop').hidden = true; };
    // the location chip: Go to, Back, Show all
    const mgo = qbar.querySelector('.mgo'); if (mgo) R_('#exloc').appendChild(mgo);
    // More: the map menu and the rest of the bar, the markers, then the Display panel's sections
    pop.innerHTML = '<h5>Map and markers</h5>';
    const rest = document.createElement('div'); rest.style.cssText = 'display:flex;flex-direction:column;gap:6px';
    if (qDen) rest.appendChild(qDen);
    for (const ch of [...qbar.children]) rest.appendChild(ch);       // (the map menu and its B: modelmap.js puts them after the Density row)
    if (qMk && qMk.parentElement !== rest) rest.appendChild(qMk);
    const tp = Q('#mrtpad'), fc = Q('#mrfocus');
    const tools = document.createElement('div'); tools.style.cssText = 'display:flex;gap:6px;flex-wrap:wrap;align-items:center';
    if (tp) tools.appendChild(tp);
    const th = document.createElement('label'); th.style.cssText = 'display:inline-flex;gap:5px;align-items:center;font-size:12px;color:var(--ink2)';
    th.innerHTML = `Page <select id="exthm"><option value="dark">dark</option><option value="light">light</option><option value="system">as the system</option></select>`;
    tools.appendChild(th); rest.appendChild(tools);
    if (fc) fc.hidden = true;
    const vt = Q('.mr-vtools'); if (vt) vt.hidden = true;
    pop.appendChild(rest);
    const dsp = Q('#mrdisp'); if (dsp) { const h = document.createElement('h5'); h.textContent = 'Display'; pop.appendChild(h); pop.appendChild(dsp); }
    if (window.CelerisViewMatrix) viewMatrix(v);
    placeMaps();
    const thm = pop.querySelector('#exthm'); thm.value = ls('celeris-ex-theme') || 'dark';
    thm.onchange = () => { ls('celeris-ex-theme', thm.value); root.classList.toggle('light', themeLight()); };
    // the location chip beside the display bar, or under it when both do not fit; the crosshair's atom line and the
    // map level's note under them (modelview's status_y)
    const loc = R_('#exloc'), lvn = Q('.mr-lvl');
    let statusY = 8;
    // (the chip's natural width, not its width as squeezed now: measured with no limit, else a squeezed chip "fits")
    const natural = () => {
      const mw = loc.style.maxWidth; loc.style.maxWidth = 'none'; loc.style.width = 'max-content';
      const w = loc.offsetWidth; loc.style.width = ''; loc.style.maxWidth = mw; return w;
    };
    const STATUS_W = 520;                              // room the atom line takes at the view's top left
    const place = () => {
      const V = view.getBoundingClientRect(), D = disp.getBoundingClientRect();
      const dl = D.left - V.left, db = D.bottom - V.top;   // the display bar's left edge and foot in the view
      const nat = loc.hidden ? 0 : natural(), below = !loc.hidden && 12 + nat + 12 > dl;
      loc.style.flexWrap = below && nat > view.clientWidth - 24 ? 'wrap' : '';    // (a narrow window: the go-to box on a line of its own)
      loc.style.top = below ? `${Math.ceil(db) + 6}px` : '10px';
      loc.style.maxWidth = below ? 'calc(100% - 24px)' : `${Math.max(120, Math.floor(dl) - 24)}px`;
      const lb = loc.hidden ? 0 : loc.offsetTop + loc.offsetHeight;
      statusY = Math.ceil(Math.max(lb, dl < STATUS_W ? db : 0, 2)) + 6;
      root._statusY = statusY;
      if (lvn) lvn.style.top = `${statusY + 26}px`;
      if (ov && ov._exStatus !== statusY) { ov._exStatus = statusY; if (ov._exOverlay) ov._exOverlay({status_y: statusY}); }
    };
    if (ov && ov.overlay && !ov._exOverlay) {         // (the viewer keeps status_y; a caller passing its own is overridden)
      ov._exOverlay = ov.overlay.bind(ov);
      ov.overlay = x => ov._exOverlay(Object.assign({}, x, {status_y: statusY}));
    }
    observe(view, place); observe(disp, place); observe(loc, place);
    place();
  };
  // ------------------------------------------------------------------ the editor's parts into the layout
  const editorReady = e => {
    ed = e;
    if (!xjobs && window.CelerisExJobs) {            // jobs of the queue on the edited model, their results back here
      xjobs = window.CelerisExJobs.mount(R_('#exjobsp'), {job, ed: () => ed, goTi: r => c.goTi(r, 'list'), jobs: o.jobs, refresh: o.refresh, api: o.api,
        mapctl: () => st._mapctl || null, trace: () => c.trace(), msg: (t, err) => { if (ed && ed.message) ed.message(t, err); }});
      xjobs.shown(rtab === 'jobs');
    }
    const tp = R_('#extpop');
    // header: Undo, Redo, Keys, Save as job
    const acts = R_('#exacts');
    const u = Q('#mzundo'), rd = Q('#mzredo'), ky = Q('#mzkeys');
    for (const b of [u, rd, ky]) if (b) acts.insertBefore(b, R_('#exjobpage'));
    if (u) { u.textContent = '↶'; u.setAttribute('aria-label', 'undo'); } if (rd) { rd.textContent = '↷'; rd.setAttribute('aria-label', 'redo'); }
    if (ky) { ky.textContent = '?'; ky.setAttribute('aria-label', 'keys'); }
    const sv = Q('#mzsave'); if (sv) { sv.textContent = 'Save as job'; sv.classList.add('go'); acts.insertBefore(sv, R_('#exjobpage')); }
    // the edit card's second row: forces, the effect / message, the run's dot, Accept / Reject / Stop, details
    const fr = R_('#exforces');
    fr.innerHTML = '<span class="ex-forces" id="exfrc"></span><div class="ex-eff" id="exeff"><span class="lab">Ready</span><span class="v"></span></div>';
    const frc = fr.querySelector('#exfrc');
    const rad = Q('#mzd') && Q('#mzd').closest('label'); if (rad) { rad.firstChild.textContent = 'Zone '; frc.appendChild(rad); }
    const wt = Q('.mz-wt'); if (wt) { wt.firstChild.textContent = 'Map '; frc.appendChild(wt); }
    const kk = Q('#mzk'); if (kk) { const l = document.createElement('label'); l.title = Q('label[for="mzk"]') ? Q('label[for="mzk"]').title : 'how hard a pulled atom\'s spring pulls';
      l.append('Pull '); l.appendChild(kk); const kv = Q('#mzkv'); if (kv) l.appendChild(kv); kk.style.width = '4.2rem'; frc.appendChild(l); }
    const effEl = fr.querySelector('#exeff');
    const m = Q('#mzmsg'); if (m) { m.classList.add('msg'); effEl.appendChild(m); }
    const ab = document.createElement('span'); ab.className = 'ex-ab'; fr.appendChild(ab);
    const lv = Q('#mzlive'); if (lv) ab.appendChild(lv);
    for (const id of ['#mzacc', '#mzrej', '#mzstop']) { const b = Q(id); if (b) ab.appendChild(b); }
    const det = document.createElement('button'); det.type = 'button'; det.id = 'exdetb'; det.textContent = '▾'; det.setAttribute('aria-label', 'the edit\'s numbers in full'); det.title = 'the edit\'s numbers in full: the zone before / now / change';
    det.onclick = () => { const d = R_('#exdet'); d.hidden = !d.hidden; det.textContent = d.hidden ? '▾' : '▴'; sizeCard(); };
    ab.appendChild(det);
    const rc = Q('#mzrun-card'); if (rc) R_('#exdet').appendChild(rc);
    // More tools: the Tools card and the Settings
    const toolsCard = Q('.mz-pane .mz-tools:not(.mz-build):not(#mzenvc):not(#mzresc)') || [...Q('#mredit').querySelectorAll('.mz-tools')].find(x => !x.classList.contains('mz-build') && !x.id);
    if (toolsCard) tp.appendChild(toolsCard);
    const sets = [...Q('#mredit').querySelectorAll('details.mr-fs')].find(d => /Settings/.test(d.querySelector('summary').textContent));
    if (sets) tp.appendChild(sets);
    // Build tools
    const bc = Q('.mz-build'); if (bc) R_('#exbtools').appendChild(bc);
    // the contextual chips' parts: environment, restraints, NCS, crosshair
    const envc = Q('#mzenvc'), resc = Q('#mzresc');
    const box = (title, ...els) => { const d = document.createElement('div'); d.style.cssText = 'display:flex;flex-direction:column;gap:6px';
      d.insertAdjacentHTML('afterbegin', `<b style="font-size:12.5px">${title}</b>`); els.filter(Boolean).forEach(x => d.appendChild(x)); holder.appendChild(d); return d; };
    if (envc) {
      const tog = envc.querySelector('.mvp-tog');                     // the four switches stay (hidden): the chips drive them
      if (tog) { tog.hidden = true; holder.appendChild(tog); }
      cpopParts.env = box('Environment <span class="ex-muted" id="exenvh"></span>', Q('#mzenvo'), Q('.mz-env-key'));
      const eh = Q('#mzenvh'); if (eh) cpopParts.env.querySelector('b').appendChild(eh);
      cpopParts.ncs = box('NCS copies', Q('#mzncs'));
      cpopParts.start = box('Starting model <span class="ex-muted">the job\'s model under the edits</span>', Q('#mzghl'));
      cpopParts.meas = box('Measure', Q('.mz-meas'), Q('#mzml'));
      cpopParts.cross = box('Crosshair', (() => { const p = document.createElement('p'); p.className = 'ex-muted'; p.textContent = 'A cross at the rotation centre, a 5 Å ruler (ticks at 3, 4, 5 Å) and, top left, the atom nearest the centre (c).'; return p; })());
      envc.hidden = true;
    }
    if (resc) { resc.style.cssText = 'background:transparent;border:0;padding:0'; cpopParts.restr = box('Restraints', resc); }
    cpopParts.sup = supBox(); supShow();
    const rfTog = Q('#mzrf'); if (rfTog) { holder.appendChild(rfTog.closest('.mvp-tog') || rfTog); const rl = Q('#mzrfl'); if (rl) holder.appendChild(rl); }
    // what stays out of sight: the Numbers (the health bar has them), the Problems list (the queue), the keys text
    for (const s of ['#mzstats', '.mz-probs', '#mzkd', '#mzhd']) { const x = Q(s); if (x) x.hidden = true; }
    const p = Q('#mredit'); if (p) p.hidden = true;
    ['#mzx', '#mzenv', '#mzrs', '#mzng', '#mzgh', '#mzrf', '#mzmon'].forEach(id => { const b = Q(id); if (b) b.addEventListener('change', drawChips); });
    Q('#mzrf').addEventListener('change', () => { if (!Q('#mzrf').checked && supCol) supColour(false); else if (Q('#mzrf').checked && SUP && R_('#exsu-col') && R_('#exsu-col').checked) supColour(true); });
    drawChips();
    card.hidden = !(mode === 'fix' || mode === 'build');
    ed.show(mode !== 'deposit');
    ed.measure();                                  // the worker started: the health bar's numbers, then the queue
    applyScope();                                  // (a scope kept from the last visit: its range given to the editor)
    fitHealth();                                   // (Undo / Redo / Keys / Save as job just joined the header)
    loadQueue();
    loadSeq();
    drawHist();
    sizeCard();
    setMode(mode);
    o.api('/api/project/modelzone/session?job=' + encodeURIComponent(job)).then(s => { session = s; }).catch(() => {});
  };
  // ------------------------------------------------------------------ events from the page
  const chosen = ti => {
    const moved = ti !== rsel;
    rsel = ti;
    if (moved && !(run && run.busy)) { if (scope === 'range') { rangeSel = []; setScope('residue'); } else applyScope(); }
    const T = c.trace();
    const key = ti >= 0 && T ? String(T.residues.key[ti] || '') : '';
    R_('#exlocr').textContent = key ? key.replace(/:/g, ' ') : 'no residue chosen';
    if (qcur !== ti) { const L = shown(), k = L.findIndex(e => e.r === ti); R_('#exlocn').textContent = k >= 0 ? `· ${k + 1} of ${L.length}` : ''; if (k >= 0) { qcur = ti; drawQueue(); } }
    if (rtab === 'residue') drawResidue();
    markSuggested();
    if (SQ) { const ch = key.split(':')[0]; if (ch && ch !== sqChain && seqChains().some(x => x.chain === ch)) sqChain = ch; drawSeq(); }
  };
  const stats = (s, n) => {
    modelRev++;
    const prev = health; health = s; healthJob = s ? s.job : null;
    if (n > edits && prev && prev.model && s && s.model) {
      const hh = ed && ed.hist && ed.hist.length ? ed.hist[ed.hist.length - 1] : null;
      for (let k = edits + 1; k <= n; k++) log.push({n: k, what: k === n && hh ? hh.what : 'edit', d: k === n ? diffOf(prev.model, s.model) : null});
    } else if (n < edits) { /* undone: the entries above n stay listed as undone (redo brings them back) */ }
    else if (n > edits && !prev) { for (let k = edits + 1; k <= n; k++) log.push({n: k, what: 'earlier edit', d: null}); }
    edits = n; lastModel = s ? s.model : lastModel;
    while (log.length && log[log.length - 1].n > n + ((ed && ed.info && ed.info.redo) || 0)) log.pop();
    drawHealth(); if (rtab === 'history') drawHist(); drawDepositIfOn();
    if (run) runTick();
  };
  const problems = () => { queueSoon(); seqSoon(); };
  // ------------------------------------------------------------------ keys: Space through the queue (Fix), f full window
  const keys = e => {
    if (!alive) return;
    if (!document.contains(root)) { teardown(); return; }
    const tag = (e.target || {}).tagName || '';
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(tag) && !['range', 'checkbox', 'radio'].includes(e.target.type)) return;
    if (run && run.busy) {                           // a whole-model run drives the editor: the keys wait (Esc stops it)
      if (e.key === 'Escape') { run.stop = true; msg('Stopping after this step'); }
      if (!(e.ctrlKey && /^[cv]$/i.test(e.key))) { e.preventDefault(); e.stopImmediatePropagation(); }
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (mode === 'deposit' && [' ', 'ArrowLeft', 'ArrowRight', '[', ']', 'n', 'p', 'N', 'Enter', 'r', 'R', 'j', 'J', 'd', 'D', 'q', 'u'].includes(e.key)) {
      e.stopImmediatePropagation(); return;          // (no view in this mode: nothing to step or edit)
    }
    if (e.key === ' ' && mode === 'fix' && QD && shown().length) {
      if (tag === 'BUTTON' || tag === 'SUMMARY' || tag === 'A') e.target.blur();
      e.preventDefault(); e.stopImmediatePropagation();
      const t0 = performance.now(); step(e.shiftKey ? -1 : 1); root._lastStepMs = performance.now() - t0;
      return;
    }
    if ((e.key === 'n' || e.key === 'p' || e.key === 'N') && mode === 'fix' && QD && shown().length) { e.preventDefault(); e.stopImmediatePropagation(); step(e.key === 'n' ? 1 : -1); return; }
    if (mode === 'fix' || mode === 'build') {
      const open_ = ed && (ed.live || ed.pending || ed.stale), pops = !pop.hidden || !R_('#extpop').hidden || !cpop.hidden || !spop.hidden;
      if (e.key === 'Escape' && selTarget.length && !open_ && !pops && selKind !== 'run') {
        e.preventDefault(); e.stopImmediatePropagation(); if (loop) { clearTimeout(loop.t); loop = null; } rangeSel = []; setScope('residue'); msg('Selection cleared'); return; }
      if (e.shiftKey && ['E', 'O', 'C'].includes(e.key)) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (rsel < 0) { msg('Choose a residue first', true); return; }
        const s_ = {E: 'element', O: 'domain', C: 'chain'}[e.key]; setScope(scope === s_ ? 'residue' : s_); return; }
      if (e.shiftKey && e.key === 'T') { e.preventDefault(); e.stopImmediatePropagation(); loopKey(); return; }
      if (selTarget.length && SELS.includes(scope) && selKind !== 'loop' && ((!e.shiftKey && (e.key === 'r' || e.key === 'd')) || (e.shiftKey && e.key === 'J'))) {
        e.preventDefault(); e.stopImmediatePropagation(); tool(e.key === 'r' ? 'refine' : e.key === 'd' ? 'morph' : 'rigid'); return; }
    }
    if (e.key === 'f' || e.key === 'F') { e.preventDefault(); e.stopImmediatePropagation(); setFull(!full); return; }
    if (e.key === 'z' && !e.shiftKey && mode !== 'deposit') { e.preventDefault(); e.stopImmediatePropagation(); if (cpop.hidden || cpopFor !== 'sup') superpose(); else closeCpop(); return; }
    if (e.key === 'Escape' && !(ed && (ed.live || ed.pending || ed.stale))) {
      for (const p of [R_('#expop'), R_('#extpop'), spop]) if (!p.hidden) { p.hidden = true; e.preventDefault(); e.stopImmediatePropagation(); return; }
      if (!cpop.hidden) { closeCpop(); e.preventDefault(); e.stopImmediatePropagation(); return; }
    }
  };
  window.addEventListener('keydown', keys, true);
  // a click outside closes the popovers
  const outside = e => {
    if (!alive) return;
    for (const [p, opener] of [[pop, '#exdmore'], [R_('#extpop'), '#exmore'], [spop, '#mslab, #exslabo']]) if (!p.hidden && !p.contains(e.target) && !e.target.closest(opener)) p.hidden = true;
  };
  document.addEventListener('pointerdown', outside, true);
  // ------------------------------------------------------------------ Whole model (E2): coarse to fine on a scope, kept only if it helps
  const STEPS = [['rigid', 'Rigid fit', 'domains or chains as rigid bodies'], ['morph', 'Morph', 'smooth pull into the density (blurred map levels)'],
    ['refine', 'Refine', 'all atoms of the scope, rotamers tried when it settles'], ['side', 'Side chains', 'truncated side chains built where the density supports them']];
  let wscope = ls('celeris-ex-wscope') || 'model', wsteps = JSON.parse(ls('celeris-ex-wsteps') || 'null') || {rigid: true, morph: false, refine: true, side: false}, wchains = [];
  const chainsAll = () => [...new Set((c.trace().residues.key || []).map(k => String(k).split(':')[0]))];
  const drawWhole = () => {
    const el = R_('#exwm'); if (!el) return;
    const chs = chainsAll();
    const selTxt = wscope === 'selection' ? (rangeSel.length ? `${rangeSel.length} residues (Shift-click in the sequence or the per-residue plot)` : rsel >= 0 ? 'the zone around the chosen residue (the edit card\'s radius)' : 'choose residues first: Shift-click a range in the sequence')
      : wscope === 'chains' ? (wchains.length ? `chains ${wchains.join(', ')}` : 'tick the chains below') : wscope === 'worst' ? 'the 8 lowest-Q residues of the fix queue, one zone after the other' : `every chain (${chs.length}), chain after chain`;
    el.innerHTML = `<div><div class="ex-sub">Apply to</div><div class="seg" role="radiogroup" aria-label="Scope">${[['model', 'Whole model'], ['chains', 'Chains…'], ['selection', 'Selection'], ['worst', 'Worst regions']].map(([k, l]) => `<button type="button" role="radio" data-exws="${k}" aria-checked="${k === wscope}" class="${k === wscope ? 'on' : ''}">${l}</button>`).join('')}</div>
        <div class="ex-muted" style="margin-top:5px">${esc(selTxt)}</div>
        ${wscope === 'chains' ? `<div class="seg" style="margin-top:5px">${chs.map(x => `<button type="button" data-exwc="${esc(x)}" class="${wchains.includes(x) ? 'on' : ''}">${esc(x)}</button>`).join('')}</div>` : ''}</div>
      <div><div class="ex-sub">Coarse → fine, each step kept only if it helps</div><div style="display:flex;flex-direction:column;gap:4px">${STEPS.map(([k, l, d]) => {
        const s = run && run.steps ? run.steps[k] : '';
        return `<label class="ex-step"><input type="checkbox" data-exwst="${k}" ${wsteps[k] ? 'checked' : ''} ${run && run.busy ? 'disabled' : ''} aria-label="${l}"><span><b>${l}</b><br><span class="d">${d}</span></span><span class="st ${s === 'running' ? 'run' : /kept/.test(s) ? 'ok' : /undone|not/.test(s) ? 'no' : ''}">${esc(s || '')}</span></label>`; }).join('')}</div></div>
      <div class="ex-kv"><span>Map weight</span><span>${esc(Q('#mzwv') ? Q('#mzwv').textContent : '1×')} of the job's (edit card)</span><span>Kept when</span><span>CC_mask and Q up, outliers not up</span></div>
      <button type="button" class="go" id="exwrun" ${run && run.busy ? 'disabled' : ''}>${run && run.busy ? 'Running…' : `Run on ${{model: 'the whole model', chains: 'the chains', selection: 'the selection', worst: 'the worst regions'}[wscope]}`}</button>
      <button type="button" id="exwjob" title="a Refine model in map job of the model as edited now (the whole-model refinement with its weight trials, side chains and report), queued: the form opens">As a job (Refine model in map)…</button>
      <button type="button" id="exwstruct" title="a new model built from the map alone (Structor): the C-alpha trace, the built and the refined model come into Versions to show beside this one or restore - queued as a job, followed in the Jobs tab">Build model (Structor)…</button>`;
    el.querySelectorAll('[data-exws]').forEach(b => b.onclick = () => { wscope = b.dataset.exws; ls('celeris-ex-wscope', wscope); drawWhole(); });
    el.querySelectorAll('[data-exwc]').forEach(b => b.onclick = () => { const x = b.dataset.exwc; wchains = wchains.includes(x) ? wchains.filter(y => y !== x) : wchains.concat([x]); drawWhole(); });
    el.querySelectorAll('[data-exwst]').forEach(b => b.onchange = () => { wsteps[b.dataset.exwst] = b.checked; ls('celeris-ex-wsteps', JSON.stringify(wsteps)); });
    R_('#exwrun').onclick = () => wholeRun();
    R_('#exwjob').onclick = () => asJob();
    R_('#exwstruct').onclick = () => { if (!xjobs) { msg('The editor is starting: Build model starts once it runs', true); return; } setRTab('jobs'); xjobs.structorDialog(); };
  };
  const asJob = () => {
    if (!o.jobForm) return;
    const P_ = j.params || {};
    const cur = Q('#mzauto a') ? decodeURIComponent((Q('#mzauto a').getAttribute('href') || '').replace(/^.*path=/, '').replace(/&.*$/, '')) : '';
    o.jobForm('RefineModel', Object.assign({}, P_.map !== undefined ? {map: P_.map} : {}, P_.map_path ? {map_path: P_.map_path} : {}, P_.resolution_a ? {resolution_a: P_.resolution_a} : {},
      cur && edits ? {model: cur} : {model_job: typeof j.id === 'number' ? j.id : parseInt(j.name, 10)}));
  };
  const helps = E => G().helps(E);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const settled = async (maxS = 600) => {          // the open live refinement settled (its numbers in), or a proposal there
    const t0 = performance.now();
    while (alive && run && !run.stop && performance.now() - t0 < maxS * 1000) {
      if (ed.pending && !ed.busy) return 'proposal';
      const L = ed.live;
      if (L && L.phase === 'failed') return 'failed';
      if (L && L.phase === 'settled' && L.numbers && L.numbers.effect && (!L.f || !L.f.stage || L.f.stage.what === 'refine')) return 'live';
      if (!L && !ed.pending && !ed.busy && performance.now() - t0 > 3000) return 'none';
      await sleep(300);
    }
    return 'stopped';
  };
  const runOne = async (label, start) => {          // one tool: started, waited for, kept when it helps
    run.now = label; runTick();
    await start();
    for (let k = 0; k < 40 && ed.busy; k++) await sleep(150);
    const s = await settled();
    if (s === 'stopped' || s === 'none' || s === 'failed') { if (ed.live || ed.pending) await ed.reject(); return {r: s === 'failed' ? 'failed' : 'not run', E: null}; }
    let E = s === 'live' ? ed.live.numbers.effect : null;
    const dev = ed.live && ed.live.out ? ed.live.out.device_label : ed.pending ? ed.pending.device_label : '';
    if (s === 'proposal') { try { E = (await ed.call('effect', {})).effect; } catch (e) { E = null; } }
    const ok = helps(E);
    if (ok) await ed.accept(); else await ed.reject();
    return {r: ok ? 'kept' : 'undone (no gain)', E, dev};
  };
  // the view on a run's target: its residues tinted (the selection's colour), centred and framed, the sequence on it
  let runFollow = ls('celeris-ex-follow') !== '0';
  const targetResidues = t => t.kind === 'chain' ? chainList(t.ti) : t.kind === 'range' ? rangeSel.slice() : around(t.ti, 4);
  const frameOn = L => {
    const T = c.trace(), a = caOfRes(), X = T.xyz, P = L.map(r => a[r]).filter(i => i >= 0);
    if (!P.length || !ov || !ov.centreAt) return;
    const m = [0, 1, 2].map(k => P.reduce((s_, i) => s_ + X[3 * i + k], 0) / P.length);
    let rad = 0; for (const i of P) rad = Math.max(rad, Math.hypot(X[3 * i] - m[0], X[3 * i + 1] - m[1], X[3 * i + 2] - m[2]));
    ov.centreAt(m, {span_a: Math.max(16, 2 * rad * (T.apix || 1) + 6)});
  };
  const firstOfChain = ch => { const K = c.trace().residues.key; for (let k = 0; k < K.length; k++) if (String(K[k]).split(':')[0] === ch) return k; return -1; };
  const fixedSet = () => new Set(((QD && QD.fixed) || []).map(e => e.key));
  const wholeRun = async () => {
    if (!ed || (run && run.busy)) return;
    if (ed.live || ed.pending || ed.stale) { msg('Accept or reject the open edit first', true); return; }
    const order = STEPS.map(s => s[0]).filter(k => wsteps[k]);
    if (!order.length) { msg('Tick at least one step', true); return; }
    let targets = [];
    if (wscope === 'model') targets = chainsAll().map(ch => ({kind: 'chain', ti: firstOfChain(ch), label: `chain ${ch}`}));
    else if (wscope === 'chains') targets = wchains.map(ch => ({kind: 'chain', ti: firstOfChain(ch), label: `chain ${ch}`}));
    else if (wscope === 'selection') targets = rangeSel.length ? [{kind: 'range', ti: rangeSel[0], label: `${rangeSel.length} residues`}] : rsel >= 0 ? [{kind: 'zone', ti: rsel, label: 'the zone'}] : [];
    else targets = order === null ? [] : ((QD && QD.to_fix) || []).slice().sort((a, b) => (a.q ?? 9) - (b.q ?? 9)).slice(0, 8).map(e => ({kind: 'zone', ti: e.r, label: String(e.key).replace(/:/g, ' ')}));
    targets = targets.filter(t => t.ti >= 0);
    if (!targets.length) { msg('Nothing to run on: choose a scope first', true); return; }
    let v0 = null;
    try { v0 = (await ed.call('save_version', {name: `before whole-model run ${new Date().toLocaleTimeString()}`})).version; } catch (e) { msg(`Could not keep a version first: ${e.message}`, true); return; }
    run = {busy: true, shown: true, steps: {}, v0, fixed0: fixedSet(), h0: health ? Object.assign({}, health.model) : null, t0: performance.now(), done: 0, total: order.length * targets.length, stop: false, edits0: edits,
      log: [], times: [], target: null};
    R_('#exrun').hidden = false; drawWhole(); runTick();
    const sc0 = scope, range0 = rangeSel.slice();
    try {
      for (const k of order) {
        run.steps[k] = 'running'; drawWhole();
        let kept = 0, tried = 0;
        for (const [ti_, t] of targets.entries()) {
          if (!alive || run.stop) break;
          c.goTi(t.ti, 'quiet');
          const TR = targetResidues(t);
          run.target = {k: ti_ + 1, n: targets.length, label: t.label, t0: performance.now()};
          showSel(TR, 'run');
          if (runFollow) frameOn(TR);
          await sleep(60);
          setScope(t.kind === 'chain' ? 'chain' : t.kind === 'range' ? 'range' : 'zone');
          if (t.kind !== 'chain') ed.range(t.kind === 'range' ? rangeSel : []);
          const what = `${STEPS.find(s => s[0] === k)[1]} · ${t.label}`;
          const o_ = k === 'side' ? await runOne(what, async () => { if (t.kind === 'chain' && wscope === 'model') { const b = Q('#mzb-sca'); if (b) b.click(); }
              else if (t.kind === 'chain') ed.buildSideChains('chain'); else if (t.kind === 'range') ed.buildSideChains('residues', rangeSel); else { const b = Q('#mzb-scz'); if (b) b.click(); } })
            : await runOne(what, async () => tool(k === 'rigid' ? 'rigid' : k === 'morph' ? 'morph' : 'refine'));
          const r = o_.r, E = o_.E, sec = (performance.now() - run.target.t0) / 1000;
          const mn = E && E.model ? E.model.now || {} : {}, ma = E && E.model ? E.model.after || {} : {};
          run.log.push({what, r, s: sec, dev: o_.dev || '', dcc: isNum(mn.cc_mask) && isNum(ma.cc_mask) ? ma.cc_mask - mn.cc_mask : null, dq: isNum(mn.q) && isNum(ma.q) ? ma.q - mn.q : null});
          run.times.push(sec);
          tried++; if (r === 'kept') kept++;
          run.done++; runTick();
          if (k === 'side' && wscope === 'model') break;        // (the whole model in one go)
        }
        run.steps[k] = tried ? `${kept} of ${tried} kept` : 'not run'; drawWhole();
        if (run.stop) break;
      }
    } catch (e) { msg(`Whole model: ${e.message}`, true); }
    run.busy = false;
    if (range0.length) rangeSel = range0;
    setScope(sc0);
    run.ended = true;
    const f1 = fixedSet(); run.undone = [...run.fixed0].filter(k => !f1.has(k));
    drawWhole(); runTick();
  };
  const runTick = () => {
    const el = R_('#exrun'); if (!el || !run) return;
    const M = health ? health.model || {} : {}, H0 = run.h0 || {};
    const s = Math.round((performance.now() - run.t0) / 1000);
    const f1 = fixedSet(), keptFix = [...run.fixed0].filter(k => f1.has(k)).length;
    if (run.ended) run.undone = [...run.fixed0].filter(k => !f1.has(k));       // (the queue's latest: it is re-read after each edit)
    const n = (k, l, d, dir) => { const a = H0[k], b = M[k]; return `<div><div class="k">${l}</div><b>${num(a, d)} → ${num(b, d)}</b> ${isNum(a) && isNum(b) && Math.abs(b - a) >= 0.5 * Math.pow(10, -d) ? `<span class="${(b - a) * dir > 0 ? 'better' : 'worse'}">${(b - a) * dir > 0 ? '▲' : '▼'}</span>` : ''}</div>`; };
    const per = run.times.length ? run.times.reduce((a, b) => a + b, 0) / run.times.length : null, left = per !== null ? per * Math.max(0, run.total - run.done) : null;
    const tm = x => x >= 90 ? `${Math.round(x / 60)} min` : `${Math.round(x)} s`;
    const dd = (x, l) => isNum(x) && Math.abs(x) >= 0.0005 ? `<span class="${x > 0 ? 'better' : 'worse'}">${l} ${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(3)}</span>` : `${l} =`;
    el.innerHTML = `<div style="display:flex;justify-content:space-between;gap:10px;align-items:center"><b>${run.ended ? 'Whole model: done' : `Whole model · ${esc(run.now || '')}`}</b><span class="ex-muted">${s} s · step ${Math.min(run.done + (run.ended ? 0 : 1), run.total)} of ${run.total}${run.ended ? '' : ' · <a href="#" id="exrstop">Stop</a>'}</span></div>
      <div class="ex-bar"><div style="width:${Math.round(100 * run.done / Math.max(1, run.total))}%"></div></div>
      ${!run.ended && run.target ? `<div class="ex-rnow">Target ${run.target.k} of ${run.target.n}: <b>${esc(run.target.label)}</b>${per !== null ? ` · ${tm(per)} per target · about ${tm(left)} left` : ''}
        <label style="margin-left:8px;display:inline-flex;gap:4px;align-items:center" title="the view follows the target being worked on (off: look elsewhere while it runs)"><input type="checkbox" id="exrfollow" ${runFollow ? 'checked' : ''}> Follow</label></div>` : ''}
      ${run.log.length ? `<div class="ex-rlog">${run.log.slice(-8).reverse().map(x => `<div>${x.r === 'kept' ? '✓' : '·'} ${esc(x.what)}: ${dd(x.dcc, 'CC_mask')} · ${dd(x.dq, 'Q')} · ${esc(x.r)} (${tm(x.s)}${x.dev ? `, ${esc(x.dev)}` : ''})</div>`).join('')}</div>` : ''}
      <div class="ex-rnums">${n('cc_mask', 'CC_mask', 3, 1)}${n('q', 'Q-score', 3, 1)}${n('rama_outliers', 'Rama outliers', 0, -1)}${n('rotamer_outliers', 'Rotamer outliers', 0, -1)}${n('clash_score', 'Clashscore', 1, -1)}
        <div><div class="k">Your fixed residues</div><b>${run.fixed0.size} → ${keptFix} kept</b>${run.fixed0.size - keptFix ? ` <span class="worse">${run.fixed0.size - keptFix} undone</span>` : ''}</div></div>
      ${run.ended ? `<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center"><button type="button" class="go" data-exend="keep">Keep</button>
        <button type="button" data-exend="restore" ${run.undone && run.undone.length ? '' : 'disabled'} title="keep the run, but your fixed residues it changed back as they were before it">Keep, restore my fixes (${run.undone ? run.undone.length : 0})</button>
        <button type="button" data-exend="discard" title="the model as before the run (one edit: Undo returns to the run's result)">Discard</button>
        <span class="ex-muted">Anything it made worse is in Fix → To fix, marked made worse.</span></div>` : '<div class="ex-muted">At the end: keep · keep but restore your fixes · discard. Anything made worse goes to Fix → To fix, marked made worse.</div>'}`;
    const sp = el.querySelector('#exrstop'); if (sp) sp.onclick = ev => { ev.preventDefault(); run.stop = true; msg('Stopping after this step'); };
    const fl = el.querySelector('#exrfollow'); if (fl) fl.onchange = e => { runFollow = e.target.checked; ls('celeris-ex-follow', runFollow ? '1' : '0'); if (runFollow && selTarget.length) frameOn(selTarget); };
    el.querySelectorAll('[data-exend]').forEach(b => b.onclick = () => endRun(b.dataset.exend));
  };
  const endRun = async how => {
    if (!run) return;
    try {
      if (how === 'discard' && run.v0) { const out = await ed.call('restore_version', {id: run.v0.id}); ed.applied(out); }
      else if (how === 'restore' && run.v0 && run.undone && run.undone.length) {
        const T = c.trace(), cn = new Map((T.residues.key || []).map((k, i) => [String(k).split(':').slice(0, 2).join(':'), i]));
        const rr = run.undone.map(k => cn.get(String(k).split(':').slice(0, 2).join(':'))).filter(x => x !== undefined);
        const out = await ed.call('restore_residues', {version: run.v0.id, residues: rr}); ed.applied(out);
        if ((out.kept || []).length) msg(`${out.kept.length} residue${out.kept.length === 1 ? '' : 's'} kept as the run left them: their atoms differ from the version's`);
      }
    } catch (e) { msg(`${how}: ${e.message}`, true); }
    run = null; R_('#exrun').hidden = true; drawWhole(); queueSoon();
    if (how !== 'keep' && QD && QD.counts && QD.counts.made_worse) msg('Some residues are in Fix → To fix, marked made worse');
  };
  // ------------------------------------------------------------------ Build (E3): what is missing, then the tools
  const drawBuild = () => {
    const el = R_('#exbl'); if (!el) return;
    const items = [];
    for (const ch of (SQ ? SQ.chains : [])) {
      for (const g of ch.unmodelled || []) items.push({t: `${g.where === 'internal' ? 'Gap' : g.where} ${ch.chain} ${g.start}–${g.end}`, w: `${g.length} residue${g.length > 1 ? 's' : ''} of ${esc(ch.reference)} not modelled${g.where === 'internal' ? ` (between ${esc(g.after_num)} and ${esc(g.before_num)})` : ''}`,
        go: () => { const x = ch.residues.find(r => r.num === (g.where === 'N-terminus' ? (ch.residues[0] || {}).num : g.after_num)) || ch.residues[0]; if (x && x.ti >= 0) c.goTi(x.ti, 'space');
          if (g.where !== 'internal') msg(`Add residue (y) extends the chain end by one residue at a time; Ctrl+Z takes one back`); else msg('The residue before the gap is chosen: Add residue (y) extends it into the gap'); }});
      for (const mm of (ch.mismatches || []).slice(0, 30)) items.push({t: `Mismatch ${ch.chain} ${mm.num}: ${mm.model} → ${mm.ref}`, w: esc(`the model has ${mm.model}, ${ch.reference} has ${mm.ref}: Mutate to ${mm.ref}`),
        go: () => { const x = ch.residues.find(r => r.num === mm.num); if (x && x.ti >= 0) c.goTi(x.ti, 'space'); const to = THREE[mm.ref]; const s = Q('#mzb-to'); if (s && to) s.value = to; msg(`Mutate (m) to ${to || mm.ref}: the side chain built and fitted, Enter keeps it`); }});
    }
    const lack = QD ? (QD.to_fix || []).concat(QD.made_worse || []).filter(e => e.kinds.includes('missing')).map(e => e.r) : [];
    const TR = (c.trace() || {}).residues || {}, cut = [];       // stubs: side chain cut at Cβ / Cα (their missing count is 0)
    (TR.truncated || []).forEach((v, i) => { if (v) cut.push(i); });
    const miss = [...new Set(cut.concat(lack))].sort((a, b) => a - b);
    items.push({t: `Side chains: ${miss.length} incomplete`, w: miss.length ? `${cut.length} cut at Cβ or Cα, ${lack.length} lacking other atoms: built from the library where the density supports them` : 'every side chain complete',
      go: () => { if (miss.length) { c.goTi(miss[0], 'space'); msg('Build side chains: in the zone or the whole model (the tools on the right)'); } }});
    const res = RS.resolution_a;
    items.push({t: 'Waters', w: isNum(res) && res <= 3.2 ? `at ${num(res, 1)} Å: Find marks map peaks near N / O, Add puts them in` : `not at ${num(res, 1)} Å (waters are seen at about 3 Å or better)`, go: () => { const b = Q('#mzb-find'); if (b && isNum(res) && res <= 3.2) b.click(); }});
    if (o.unexplained) items.push({t: 'Density without a model', w: 'Find unexplained density: difference-map blobs tested on the half maps (its own job)', go: () => o.unexplained()});
    if (o.ligands) items.push({t: 'Ligands', w: 'the evidence for each bound ligand (its own job)', go: () => o.ligands()});
    items.push({t: 'Fit AlphaFold fragments', w: 'Model from sequence: predicted structures of the sample\'s sequences cut into confident domains and placed in the map (its own job)',
      go: () => { if (o.jobForm) o.jobForm('ModelFromSequence', (j.params || {}).map !== undefined ? {map: j.params.map} : {}); }});
    el.innerHTML = `<div class="ex-sub">Where the model is missing something</div><div class="ex-muted" style="margin-bottom:4px">from the sequence (${SQ && SQ.references && SQ.references.length ? SQ.references.map(r => esc(r.name)).slice(0, 4).join(', ') : 'no sequence: paste a FASTA in the sequence viewer'}) and the fix queue</div>
      <div class="ex-bl">${items.map((x, k) => `<button type="button" data-exb="${k}"><b>${esc(x.t)}</b><span class="w">${x.w}</span></button>`).join('')}</div>
      <div class="ex-sub" style="margin-top:10px">Chains in the map</div><div id="exchs" class="ex-chs"></div>`;
    el.querySelectorAll('[data-exb]').forEach(b => b.onclick = () => items[+b.dataset.exb].go());
    drawChains();
  };
  // ------------------------------------------------------------------ chains the map holds (op chains = chainsupport.measure on
  // the edited model): per chain CC, atom inclusion, density at its atoms, Q; a chain without density is SUGGESTED, never
  // deleted until a click (Delete per chain, Delete suggested); Ctrl+Z takes a delete back
  let CH = null, chAsk = null, chRev = -1;
  const drawChains = () => {
    const el = R_('#exchs'); if (!el) return;
    if (!ed) { el.innerHTML = '<div class="ex-muted">the editor is starting…</div>'; return; }
    if (!CH || chRev !== modelRev) {
      el.innerHTML = '<div class="ex-muted">measuring each chain against the map…</div>';
      if (!chAsk) { const rev = modelRev; chAsk = ed.call('chains', {}).then(r => { CH = r.chains; chRev = rev; })
        .catch(e => { CH = {error: e.message}; chRev = rev; }).finally(() => { chAsk = null; if (alive && mode === 'build') drawChains(); }); }
      return;
    }
    if (CH.error) { el.innerHTML = `<div class="ex-muted">not measured: ${esc(CH.error)}</div>`; return; }
    const rows = CH.chains || [], sug = CH.suggest || [];
    const V = {ok: 'ok', poor: 'poor', absent: 'none'};
    el.innerHTML = `<table class="ex-cht"><thead><tr><th>chain</th><th>res</th><th title="map vs model map in the chain's own region">CC</th>
        <th title="share of its atoms inside the contour">in</th><th title="median map value at its atoms over the best chain's">dens</th><th>Q</th><th title="ok / poor (in the map, fitting badly) / none (no density)">fit</th><th></th></tr></thead><tbody>
      ${rows.map(r => `<tr class="${r.verdict}" title="${esc(r.why || '')}"><td><b>${esc(r.chain)}</b></td><td>${r.residues}</td><td>${num(r.cc, 2)}</td><td>${num(r.inclusion, 2)}</td>
        <td>${num(r.density, 2)}</td><td>${num(r.q, 2)}</td><td class="v">${V[r.verdict] || esc(r.verdict)}</td>
        <td><button type="button" data-exchd="${esc(r.chain)}" aria-label="delete chain ${esc(r.chain)}" title="delete chain ${esc(r.chain)} (one edit: Ctrl+Z takes it back)">✕</button></td></tr>`).join('')}</tbody></table>
      <div class="ex-muted">${sug.length ? `No density for chain${sug.length > 1 ? 's' : ''} <b>${sug.map(esc).join(', ')}</b> (CC and atom inclusion far below chain ${esc(CH.reference || '')}'s): nothing is deleted until you click.` : 'Every chain has density.'}
        Contour ${num(CH.contour, 4)} (${esc(CH.contour_source || '')}).</div>
      ${sug.length ? `<button type="button" id="exchsug" class="go">Delete suggested (${sug.map(esc).join(', ')})</button>` : ''}`;
    el.querySelectorAll('[data-exchd]').forEach(b => b.onclick = () => deleteChain([b.dataset.exchd]));
    const sb = el.querySelector('#exchsug'); if (sb) sb.onclick = () => deleteChain(sug.slice());
  };
  const THREE = {A: 'ALA', R: 'ARG', N: 'ASN', D: 'ASP', C: 'CYS', Q: 'GLN', E: 'GLU', G: 'GLY', H: 'HIS', I: 'ILE', L: 'LEU', K: 'LYS', M: 'MET', F: 'PHE', P: 'PRO', S: 'SER', T: 'THR', W: 'TRP', Y: 'TYR', V: 'VAL'};
  // ------------------------------------------------------------------ Deposition check (E4)
  const depPlots = document.createElement('div'); depPlots.className = 'ex-dplots';
  const drawDepositIfOn = () => { if (mode === 'deposit') drawDeposit(); };
  const drawDeposit = () => {
    const el = R_('#exdep');
    const N = health ? health.model || {} : {};
    const outside = QD ? (QD.to_fix || []).concat(QD.made_worse || []).filter(e => e.kinds.includes('q')).length : null;
    const L = checklist(N, RS, {sequence: SQ && (SQ.references || []).length ? SQ : null, residues: c.trace().residues.key.length, outside,
      model: QD && QD.model && !QD.model_error ? QD.model : undefined, kept: QD ? QD.keep_as_is || [] : undefined});
    const left = L.filter(x => x.ok === false).length;
    if (!el.querySelector('#exdck')) {
      el.innerHTML = `<section aria-label="Checklist"><div style="display:flex;justify-content:space-between;align-items:baseline"><b style="font-size:15px">Ready to deposit?</b><span class="ex-muted" id="exdleft"></span></div>
          <div id="exdck" style="display:flex;flex-direction:column;gap:6px"></div>
          <div style="display:flex;gap:6px;flex-wrap:wrap"><button type="button" id="exdrep" title="the validation report of the model as edited now (HTML or PDF)">Validation report</button>
            <button type="button" class="go" id="exdexp" title="the model as edited now (mmCIF / PDB) and its validation">Export for deposition</button></div>
          <div class="ex-muted" id="exdmsg"></div>
          <section id="exdnums" aria-label="Numbers"></section></section>
        <section aria-label="Validation plots"><div class="ex-sub">Validation plots <span class="ex-muted">click a residue: Fix opens on it</span></div></section>`;
      el.lastElementChild.appendChild(depPlots);
      R_('#exdrep').onclick = () => report();
      R_('#exdexp').onclick = () => exportNow();
      placeNums();
    }
    R_('#exdleft').textContent = left ? `${left} item${left > 1 ? 's' : ''} left` : 'every target met';
    R_('#exdck').innerHTML = L.map((x, k) => `<div class="ex-ck ${x.ok === true ? 'ok' : x.ok === false ? 'no' : 'na'}"><span class="i">${x.ok === true ? '✓' : x.ok === false ? '!' : '–'}</span><span>${esc(x.label)}</span>
      <span class="v">${esc(x.v)}${x.ok === false && x.kind ? `<a data-exdk="${k}">→ Fix</a>` : x.ok === false && x.seq ? `<a data-exds="${k}">→ Build</a>` : ''}</span>${x.hint ? `<span class="h">${esc(x.hint)}</span>` : ''}</div>`).join('');
    R_('#exdck').querySelectorAll('[data-exdk]').forEach(a => a.onclick = () => { const x = L[+a.dataset.exdk]; qtab = 'to_fix';
      const kc = (QD && QD.kinds) || {};          // (bond / angle rmsd: the bond chip, else the angle one, else the whole model's items)
      qkind = x.kind === 'bond' && !kc.bond ? (kc.angle ? 'angle' : 'model') : x.kind; ls('celeris-ex-qkind', qkind); setMode('fix'); drawQueue(); if (qkind !== 'model') step(1); });
    R_('#exdck').querySelectorAll('[data-exds]').forEach(a => a.onclick = () => setMode('build'));
    plotCards.forEach(x => { if (x.parentElement !== depPlots) depPlots.appendChild(x); });
    if (c.plotsShown) c.plotsShown();
  };
  const report = () => {
    const m = R_('#exdmsg');
    const own = session && session.session && session.edit === job;
    if (edits && !own) { m.textContent = `The validation report is of a job: Save as job first (${edits} edit${edits === 1 ? '' : 's'} not saved yet), its report is the edited model's.`; return; }
    if (own) return exportNow('pdf');
    window.open(o.withProject ? o.withProject(`/api/project/jobreport?job=${encodeURIComponent(job)}&format=pdf`) : `/api/project/jobreport?job=${encodeURIComponent(job)}&format=pdf`, '_blank');
  };
  let exporting = false;
  const exportNow = async fmt => {
    const m = R_('#exdmsg');
    const link = p => `<a href="${o.file(p)}" download>${esc(p.split('/').pop())}</a>`;
    if (session && session.session && session.edit === job) {
      if (exporting) return;                         // (a second click while it is written)
      exporting = true;
      m.textContent = 'Writing the export: the model as edited, scored on the same map (seconds to a minute)…';
      try { const r = await o.api('/api/project/modelzone/export', {job, format: fmt || 'html'}); m.innerHTML = `Written to ${esc(r.session)}/export: ${(r.paths || []).map(link).join(' · ')}`; }
      catch (e) { m.textContent = `Export: ${e.message}`; }
      finally { exporting = false; }
      return;
    }
    const au = Q('#mzauto') ? [...Q('#mzauto').querySelectorAll('a')].map(a => a.outerHTML) : [];
    const fx = n => { const x = (j.files || []).find(f => f.path.split('/').pop().replace(/^j\d+_/, '') === n); return x ? link(x.path) : ''; };
    m.innerHTML = edits ? `The model as edited now: ${au.join(' · ') || '(autosaving…)'}. For the deposition files and the report of it: Save as job, then the job's report (Project › Publication report gives the deposition files).`
      : `The job's model and report: ${[fx('fitted.cif'), fx('fitted.pdb'), fx('report.json'), fx('residues.csv')].filter(Boolean).join(' · ')}.`;
  };
  // ------------------------------------------------------------------ the Maps panel (modelmap.js) in its own tab; the header says
  // which map the editor refines against (the event celeris-map-target from the panel and the editor)
  // (and at its top the mesh style - the same control as Rendering > Display > Density > Mesh style, kept in step with it)
  const meshRow = () => {
    const host = R_('#exmaps'), src = Q('#mmst');
    if (!host || !src) return;
    let sel = host.querySelector('#exmst');
    if (!sel) {
      const row = document.createElement('div'); row.className = 'mvp-r2'; row.style.cssText = 'margin:0 0 8px';
      row.innerHTML = `<label for="exmst" title="how the map is drawn when Density is Mesh: Triangles - every edge of the surface's triangles; Grid contours - its contours on the map's grid planes (the chicken wire, a third of the lines: faster on large regions); Automatic - triangles, grid contours when the drawn region is large">Mesh style</label><select id="exmst">${[...src.options].map(o => `<option value="${esc(o.value)}">${esc(o.text)}</option>`).join('')}</select>`;
      host.prepend(row); sel = row.querySelector('#exmst');
      sel.onchange = () => { src.value = sel.value; src.dispatchEvent(new Event('change')); };
      src.addEventListener('change', () => { sel.value = src.value; });
    }
    sel.value = src.value;
  };
  const placeMaps = () => { const mp = Q('#mmpanel'); if (mp && mp.parentElement !== R_('#exmaps')) R_('#exmaps').appendChild(mp); meshRow(); };
  // (the panel's and the editor's labels differ in how they write B: the name without it, B written here)
  const tgtName = t => {
    if (!t || (t.map === 'job' && !Math.round(+t.b || 0))) return "the job's map";
    const b = Math.round(+t.b || 0), base = String(t.label || String(t.map).split('/').pop()).replace(/(,| ·) B [-+−]?\d+$/, '');
    return base + (b ? ` · B ${b > 0 ? '+' : '−'}${Math.abs(b)}` : '');
  };
  const onTgt = e => {
    const d = e.detail || {}; if (d.job !== job) return;
    R_('#extgt').innerHTML = `refining against: <b>${esc(tgtName(d.target))}</b>${d.pending ? ' (when the editor starts)' : ''}`;
  };
  window.addEventListener('celeris-map-target', onTgt);
  R_('#extgt').onclick = () => { placeMaps(); setRTab('maps'); };
  R_('#extgt').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); placeMaps(); setRTab('maps'); } };
  placeMaps();
  // ------------------------------------------------------------------ teardown
  const teardown = () => {
    if (!alive) return;
    alive = false; clearInterval(watch);
    window.removeEventListener('celeris-map-target', onTgt);
    for (const t of [qT, sqT, rotT, slabT, faT]) clearTimeout(t);
    if (loop) clearTimeout(loop.t);
    observers.forEach(x => x.disconnect());
    if (run) run.stop = true;
    if (xjobs) xjobs.close();
    window.removeEventListener('keydown', keys, true);
    document.removeEventListener('pointerdown', outside, true);
    const other = [...document.querySelectorAll('.exm')].some(r => r !== root && document.contains(r));
    if (!other) { document.body.classList.remove('ex-on', 'ex-full', 'ex-rail'); if (jpage) jpage.classList.remove('exws'); }
    window.dispatchEvent(new Event('resize'));
  };
  const watch = setInterval(() => { if (!document.contains(root)) teardown(); }, 1000);     // (another page replaced it)
  setMode(mode);
  root._ex = {queue: () => QD, step, mode: () => mode, setMode, seq: () => SQ, health: () => health, tool, setScope, jobs: () => xjobs, setRTab: t => setRTab(t), fixall: () => FA};
  st._ex = root._ex;
  let edT = 0;
  const edit = () => { if (edT) return; edT = requestAnimationFrame(() => { edT = 0; drawEffect();
    if (selKind === 'loop' && !loop && ed && !ed.live && !ed.pending && !ed.busy) applyScope(); }); };
  const extend = ti => { if (rsel < 0 || mode === 'deposit' || (run && run.busy)) return false; rangeTo(ti); return true; };
  // deleting (the editor's op delete_residues: one edit, Ctrl+Z takes it back): Shift+Delete = the selection (range, element,
  // domain, chain), else the editor's own range; Ctrl+Delete = the chain of the selection or of the chosen residue
  const deleteSelection = () => {
    if (!ed || mode === 'deposit' || (run && run.busy)) return;
    if (selTarget.length && !['loop', 'run'].includes(selKind)) {
      const L = selTarget.slice(), kind = selKind;
      if (loop) { clearTimeout(loop.t); loop = null; }
      rangeSel = []; setScope('residue');
      return kind === 'chain' ? ed.deleteChains([chainOfR(L[0])]) : ed.deleteResidues(L);
    }
    return ed.deleteResidues(ed.range_ || []);
  };
  const deleteChain = chains => {
    if (!ed || mode === 'deposit' || (run && run.busy)) return;
    if (!chains) { const r = selTarget.length ? selTarget[0] : rsel; if (r < 0) { msg('Choose a residue of the chain first', true); return; } chains = [chainOfR(r)]; }
    rangeSel = []; setScope('residue');
    return ed.deleteChains(chains);
  };
  // ------------------------------------------------------------------ Superpose (modelsuperpose.py: ops superpose /
  // superpose_apply): this model's selection (or a chain, the chosen residue's chain) compared with another chain of it (NCS
  // copies), a model file, a PDB entry or a job's model - the Studio's engine (pdb_align: sequence / structure / flexible,
  // RMSD, TM-score, GDT_TS, lDDT; without it RMSD of a sequence-paired fit); the other drawn as the Reference ghost, this
  // model coloured by each residue's C-alpha deviation; or this selection moved onto the other as one edit (Ctrl+Z).
  // The Show menu's "Superposed" row (key z) holds it.
  let SUP = null, supCol = false, supPrev = null;
  const supSel = () => {
    const v = (R_('#exsu-sel') || {}).value; if (v && v.trim()) return v.trim();
    if (selTarget.length && !['loop', 'run'].includes(selKind)) return selKind === 'chain' ? chainOfR(selTarget[0]) : selTarget.slice();
    return rsel >= 0 ? chainOfR(rsel) : '';
  };
  const supDesc = s_ => Array.isArray(s_) ? selDescribe(s_, selKind) : (s_ || 'the whole model');
  const devRGB = d => { if (!isNum(d)) return [138, 143, 152];
    const t = Math.max(0, Math.min(1, d / 3)), A = [59, 111, 216], B = [236, 196, 64], C = [201, 58, 63];
    const [p, q, u] = t < 1 / 6 ? [A, A, 0] : t < 0.5 ? [A, B, (t - 1 / 6) / (1 / 3)] : [B, C, (t - 0.5) / 0.5];
    return p.map((x, k) => Math.round(x + (q[k] - x) * u)); };
  const supColour = on => {
    supCol = !!on; if (!ov || !ov.customColors) return;
    if (!supCol || !SUP || !SUP.per_residue) { if (supPrev) { ov.set({colorBy: supPrev === 'custom' ? 'chain' : supPrev}); supPrev = null; } return; }
    const n = (c.trace().residues.key || []).length, rgb = new Uint8Array(3 * n), P = SUP.per_residue;
    for (let r = 0; r < n; r++) { const x = P[r]; const col = devRGB(x ? x.d : NaN); rgb[3 * r] = col[0]; rgb[3 * r + 1] = col[1]; rgb[3 * r + 2] = col[2]; }
    if (!supPrev) supPrev = (ov.state || {}).colorBy || 'chain';
    ov.customColors(rgb);
  };
  const supShow = () => {
    const el = R_('#exsu-out'); if (!el) return;
    if (!SUP) { el.innerHTML = '<div class="ex-muted">Compare: the other drawn over this model (blue), each residue coloured by its C-alpha deviation. Move onto it: this selection moved, one edit.</div>'; return; }
    const M = SUP.metrics || [], P = Object.values(SUP.per_residue || {}).map(x => x.d).filter(isNum).sort((a, b) => a - b);
    const med = P.length ? P[P.length >> 1] : null, far = P.filter(x => x > 2).length;
    el.innerHTML = `<div><b>${esc(SUP.direction === 'apply' ? 'Moved' : 'Compared')}</b> ${esc(supDesc(SUP.selection.length ? SUP.selection.join(', ') : ''))} ${SUP.direction === 'apply' ? 'onto' : 'with'} <b>${esc(SUP.other)}</b>${SUP.other_selection.length ? ` ${esc(SUP.other_selection.join(', '))}` : ''} · ${esc(SUP.method || '')}${SUP.engine && SUP.engine.name ? ` (${esc(SUP.engine.name)})` : ''}</div>
      <table class="ex-cht"><tbody>${M.filter(m => m.value !== null).map(m => `<tr title="${esc(m.normalised_by || '')}"><td>${esc(m.name)}</td><td><b>${m.value}</b> ${esc(m.unit || '')}</td></tr>`).join('')}
      ${med !== null ? `<tr title="the edited residues matched to the other: C-alpha distance after the fit"><td>per residue</td><td>median ${num(med, 2)} Å · ${far} &gt; 2 Å of ${P.length}</td></tr>` : ''}
      ${SUP.moved_rms_a !== undefined ? `<tr><td>moved</td><td>${num(SUP.moved_rms_a, 2)} Å rms (Ctrl+Z takes it back)</td></tr>` : ''}</tbody></table>
      ${(SUP.chain_mapping || []).length > 1 ? `<div class="ex-muted">${SUP.chain_mapping.map(m => `${esc(m.ref)}→${esc(m.mob)} ${isNum(m.rmsd) ? num(m.rmsd, 2) + ' Å' : ''}${isNum(m.tm) ? ' TM ' + num(m.tm, 3) : ''}`).join(' · ')}</div>` : ''}
      ${(SUP.domains || []).length ? `<div class="ex-muted">domains: ${SUP.domains.map(d => `${esc(d.chain)} ${d.start}–${d.end} (${num(d.rmsd, 2)} Å)`).join(' · ')}</div>` : ''}
      ${(SUP.notes || []).length ? `<div class="ex-muted">${SUP.notes.map(esc).join(' · ')}</div>` : ''}
      <div class="ex-supkey"><span style="background:rgb(59,111,216)"></span>≤ 0.5 Å <span style="background:rgb(236,196,64)"></span>1.5 Å <span style="background:rgb(201,58,63)"></span>≥ 3 Å <span style="background:rgb(138,143,152)"></span>not matched</div>`;
  };
  const supRun = apply => run_('Superpose', async () => {
    if (!ed) throw new Error('the editor is starting');
    const kind = R_('#exsu-kind').value, other = R_('#exsu-other').value.trim();
    if (!other) throw new Error(kind === 'chain' ? 'name the chain of this model to compare with (e.g. B)' : 'give the other model');
    const body = {selection: supSel(), other: kind === 'chain' ? {kind, chain: other} : kind === 'file' ? {kind, path: other} : kind === 'pdb' ? {kind, id: other} : {kind, job: other},
      other_selection: R_('#exsu-osel').value.trim(), mode: R_('#exsu-mode').value};
    ls('celeris-ex-sup', JSON.stringify({kind, other, osel: body.other_selection, mode: body.mode}));
    const out = await ed.call(apply ? 'superpose_apply' : 'superpose', body);
    SUP = out;
    if (apply) { ed.applied(out); ed.superGhost(null); } else ed.superGhost(out.ghost, R_('#exsu-wide').checked);
    if (R_('#exsu-col').checked) supColour(true);
    supShow(); drawChips();
    const ck = cpop.querySelector('[data-ovl="sup"]'); if (ck) ck.checked = !!(Q('#mzrf') && Q('#mzrf').checked);
    const so = R_('#exsu-out'); if (so && so.scrollIntoView) so.scrollIntoView({block: 'nearest'});
    msg(apply ? `Moved onto ${out.other}: one edit (Ctrl+Z takes it back)` : `Superposed: ${(out.metrics || []).filter(m => m.value !== null).slice(0, 2).map(m => `${m.name} ${m.value}${m.unit ? ' ' + m.unit : ''}`).join(', ')}`);
  });
  const run_ = async (what, fn) => { try { await fn(); } catch (e) { msg(`${what}: ${e.message}`, true); } };
  const supBox = () => {
    const d = document.createElement('div'); d.className = 'ex-sup'; d.style.cssText = 'display:flex;flex-direction:column;gap:6px';
    const kept = (() => { try { return JSON.parse(ls('celeris-ex-sup') || 'null') || {}; } catch (e) { return {}; } })();
    d.innerHTML = `<b style="font-size:12.5px">Superpose <span class="ex-muted">z</span></b>
      <label class="r" title="this model's part to compare or move: a chain (A), a range (A:10-150), several (A, B); empty = Exemplar's selection (range, helix / strand, domain, chain), else the chosen residue's chain"><span>This model</span><input type="text" id="exsu-sel" placeholder="the selection" style="width:9em"></label>
      <label class="r"><span>with</span><select id="exsu-kind" aria-label="the other model"><option value="chain">a chain of this model</option><option value="file">a model file</option><option value="pdb">a PDB entry</option><option value="job">a job's model</option></select>
        <input type="text" id="exsu-other" placeholder="B" style="width:7em" aria-label="the other chain, file, PDB id or job" title="a chain of this model (an NCS copy: B), a model file of the project (models/ref.cif), a PDB id (6CVM: fetched once into models/pdb) or a job number (its model)"></label>
      <label class="r" title="the other model's chains or range (A, A:10-150); empty: chains paired automatically"><span>its part</span><input type="text" id="exsu-osel" placeholder="all" style="width:7em"></label>
      <label class="r" title="auto: pdb_align picks sequence-guided or sequence-free; sequence: residues paired by their sequences; structure: sequence-free (different sequences, a homologue); flexible: rigid domains found and fitted each (pdb_align; without it only auto / sequence)"><span>Pairing</span><select id="exsu-mode"><option value="auto">auto</option><option value="sequence">by sequence</option><option value="structure">by structure</option><option value="flexible">flexible (domains)</option></select></label>
      <div style="display:flex;gap:6px;flex-wrap:wrap"><button type="button" id="exsu-go" class="go" title="the other model superposed on this selection and drawn over it (blue, Reference ghost); nothing in this model changes">Compare</button>
        <button type="button" id="exsu-apply" title="this selection moved onto the other model (rigid: one transform; flexible: each domain its own), as one edit - Ctrl+Z takes it back">Move onto it</button>
        <button type="button" id="exsu-clear" class="quiet" title="the ghost and the colouring off">Clear</button></div>
      <div style="display:flex;gap:10px;flex-wrap:wrap"><label><input type="checkbox" id="exsu-col" checked> Colour by deviation</label><label title="the whole ghost, not only within 14 Å of the centre"><input type="checkbox" id="exsu-wide"> whole ghost</label></div>
      <div id="exsu-out"></div>`;
    holder.appendChild(d);
    const q_ = s_ => d.querySelector(s_);
    if (kept.kind) q_('#exsu-kind').value = kept.kind; if (kept.other) q_('#exsu-other').value = kept.other;
    if (kept.osel) q_('#exsu-osel').value = kept.osel; if (kept.mode) q_('#exsu-mode').value = kept.mode;
    const ph = {chain: 'B', file: 'models/ref.cif', pdb: '6CVM', job: '012'};
    q_('#exsu-kind').onchange = e => { q_('#exsu-other').placeholder = ph[e.target.value] || ''; };
    q_('#exsu-go').onclick = () => supRun(false);
    q_('#exsu-apply').onclick = () => supRun(true);
    q_('#exsu-clear').onclick = () => { SUP = null; if (ed) ed.superGhost(null); supColour(false); supShow(); drawChips(); };
    q_('#exsu-col').onchange = e => supColour(e.target.checked);
    q_('#exsu-wide').onchange = () => { if (SUP && SUP.ghost && ed) ed.superGhost(SUP.ghost, q_('#exsu-wide').checked); };
    for (const id of ['#exsu-sel', '#exsu-other', '#exsu-osel']) q_(id).onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); supRun(false); } };
    return d;
  };
  const superpose = () => { if (mode === 'deposit') return; openCpop('sup'); const i = R_('#exsu-other'); if (i) setTimeout(() => i.focus(), 0); };
  return {viewerReady, editorReady, chosen, stats, problems, edit, extend, ramaNow, deleteSelection, deleteChain, superpose, retraced: () => { modelRev++; caCache = null; domains = null; seqSoon(); queueSoon(); applyScope(); }, teardown, setFull: v => setFull(v), get full() { return full; }};
}
window.CelerisExemplar = {wants, mount, checklist};
})();
