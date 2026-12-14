// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The publication report (Project > Publication report, #publication - not #report: that is the menu button's id, and
// a fragment naming it opens the menu): the jobs marked final and everything they came from, drawn from /api/project/report/data (celeris/report.py report_data: catalog rows, summaries and small files - nothing
// is computed when the page opens). Parts: the final results (key numbers, FSC curve, an existing map picture, the
// half-set record, the note), the processing route (one row per job in the order they ran, the graph's lanes on the
// left in the job types' colours, counts in -> out, time, chosen settings; a row opens its job, Settings shows every
// setting), Table 1 (data collection, processing, model refinement and validation, each value with the job it comes
// from; missing values stay missing), the methods as prose with numbered references, and the downloads
// (/api/project/report/download: report.pdf - reportpdf.py -, methods.md, table1.csv, settings.csv, references.bib,
// flowchart.svg / .png in a light or dark theme, the EMDB / EMPIAR deposition files - deposition.py -, everything as a
// .zip; fetched with the button saying so: fetchFile). The Deposition section (what the EMDB metadata and the EMPIAR
// JSON hold from the project, what is left to type) comes from /api/project/report/deposition after the page is drawn. The route's edges are drawn after layout from the rows' positions, again when
// the page's width changes.
'use strict';
window.CelerisReport = (() => {
  let open = false, data = null, ro = null;
  const pref = (k, d) => { try { return localStorage.getItem('celeris-report-' + k) ?? d; } catch (e) { return d; } };
  const keep = (k, v) => { try { localStorage.setItem('celeris-report-' + k, v); } catch (e) {} };
  let theme = pref('theme', 'light'), allSets = pref('sets', '0') === '1';
  // the route's classes (reportclasses.py) on the page and in the PDF / .zip: off, preview or high resolution
  let clsMode = ['off', 'preview', 'high'].includes(pref('classes', 'off')) ? pref('classes', 'off') : 'off';
  const num = v => typeof v === 'number' ? v.toLocaleString('en-US') : esc(String(v ?? ''));
  const tname = t => (types[t] || {}).name || t;
  const fmtT = s => s == null ? '' : s >= 3600 ? (s / 3600).toFixed(1) + ' h' : s >= 90 ? Math.round(s / 60) + ' min' : Math.round(s) + ' s';
  const dl = (what, th = theme) => withProject(`/api/project/report/download?what=${what}&theme=${th}${clsMode !== 'off' && (what === 'pdf' || what === 'bundle') ? '&classes=' + clsMode : ''}`);
  const CLS_MODES = [['off', 'Off', 'not shown, not in the PDF or the .zip'], ['preview', 'Preview', 'small pictures: quick'],
    ['high', 'High resolution', '2D classes at their own box, larger 3D pictures; slower to make']];
  function classesHtml(d) {
    const C = d.classes || [];
    if (!C.length) return '';
    const seg = `<span class="seg" role="group" aria-label="classes in the report">${CLS_MODES.map(([k, l, t]) => `<button data-cls="${k}" class="${k === clsMode ? 'on' : ''}" aria-pressed="${k === clsMode}" title="${esc(t)}">${l}</button>`).join('')}</span>`;
    const body = clsMode === 'off'
      ? `<p class="r-note">${C.length} job${C.length === 1 ? '' : 's'} on the route with classes (${C.map(c => `${esc(c.n)} ${esc(tname(c.type))}`).join(', ')}). Preview or High resolution shows them here and puts them in the PDF and the .zip.</p>`
      : `<div class="rpcls">${C.map(c => `<figure><img loading="lazy" alt="classes of ${esc(c.name)}" src="${withProject(`/api/project/report/classes?job=${c.id}&quality=${clsMode}&theme=${theme}`)}" onerror="this.replaceWith(Object.assign(document.createElement('p'),{className:'r-note',textContent:'no picture: the classes file is not there'}))">
          <figcaption><a href="#${esc(c.n)}" data-open="${esc(c.name)}">${esc(c.n)} ${esc(tname(c.type))}</a>${c.kind === '2d' && c.by ? ` · kept classes from ${esc(c.by)}` : ''}</figcaption></figure>`).join('')}</div>`;
    return `<section class="jsec" id="rp-classes"><h2>Classes <span class="muted">2D class averages and 3D classes on the route</span><span class="acts">${seg}</span></h2>${body}</section>`;
  }
  const VAL = {verified: 'good', unknown: 'unk', compromised: 'bad', not_assessed: 'unk'};
  const DOC = 'M4 1.5h5.5L13 5v9.5H4zM9.5 1.5V5H13M6 8h5M6 10.5h5M6 13h3';

  const STYLE = `
  .rppage { padding-bottom: 40px; } .rppage .jsec, ol.rprefs li { scroll-margin-top: 48px; }
  .rppage .rpnav { display: flex; flex-wrap: wrap; gap: 4px; position: sticky; top: 0; z-index: 4; background: var(--plane);
    backdrop-filter: blur(6px); padding: 6px 0; margin: -4px 0 -6px; border-bottom: 1px solid var(--line); }
  .rppage .rpnav a { font-size: 12.5px; color: var(--ink2); padding: 3px 10px; border-radius: 999px; border: 1px solid transparent; }
  .rppage .rpnav a:hover { color: var(--ink); border-color: var(--line); text-decoration: none; }
  .rppage .rpnav .sp { flex: 1; }
  .rppage .jsec > h2 { flex-wrap: wrap; } .rppage .jsec > h2 .acts { margin-left: auto; display: flex; gap: 6px; flex-wrap: wrap; }
  .rppage .jsec > h2 .acts button, .rppage .jsec > h2 .acts a.btn { font-size: 12px; padding: 3px 10px; font-weight: 400; }
  .rppage a.btn { display: inline-flex; align-items: center; gap: 6px; background: var(--well); color: var(--ink); border: 1px solid var(--line); border-radius: 7px; padding: 5px 11px; font-size: 12.5px; }
  .rppage a.btn:hover { border-color: var(--ink3); text-decoration: none; }
  .rppage a.busy { cursor: progress; opacity: .75; pointer-events: none; } .rppage .rpdlmsg { font-size: 12px; color: var(--ink2); }
  .rppage .rpdlmsg:empty { display: none; } .rppage .rpdlmsg.bad { color: var(--bad); } .rppage a.btn.go { background: var(--data); border-color: var(--data); color: #062227; font-weight: 700; }
  .rppage .rpdl .menu-list a { display: block; padding: 7px 10px; border-radius: 6px; color: var(--ink); font-size: 13px; }
  .rppage .rpdl .menu-list a:hover { background: var(--well); text-decoration: none; } .rppage .rpdl .menu-list a small { color: var(--ink3); margin-left: 6px; }
  .rppage .rpdl .menu-list hr { border: 0; border-top: 1px solid var(--line); margin: 4px 2px; }
  .rppage .rpsmp { color: var(--ink2); } .rppage .rpsmp b { color: var(--ink); font-weight: 600; }
  /* final results */
  .rpcls { display: grid; gap: var(--gap); }
  .rpcls figure { margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 10px; }
  .rpcls img { display: block; width: 100%; max-width: 1100px; height: auto; border-radius: 6px; }
  .rpcls figcaption { font-size: 12.5px; color: var(--ink2); margin-top: 6px; }
  .rpfinals { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 34rem), 1fr)); gap: var(--gap); }
  .rpfin { display: grid; grid-template-columns: clamp(9rem, 28%, 15rem) minmax(0, 1fr); background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--r-card); overflow: hidden; min-width: 0; }
  .rpfin.r-fin { border-color: color-mix(in srgb, var(--you) 45%, var(--line)); }
  .rpfin .r-pic { background: var(--well); display: flex; align-items: center; justify-content: center; min-height: 9rem; cursor: pointer; border-right: 1px solid var(--line); }
  .rpfin .r-pic img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .rpfin .r-pic .ico.big { opacity: .7; }
  .rpfin .r-body { padding: 12px 14px 12px; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  .rpfin .r-hd { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .rpfin .r-hd b { font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; } .rpfin .r-hd .r-jn { color: var(--ink3); font-weight: 500; }
  .rpfin .r-hd a { color: inherit; } .rpfin .r-hd a:hover { color: var(--data); text-decoration: none; }
  .rpfin .r-hd .r-star { margin-left: auto; color: var(--you); font-size: 12px; white-space: nowrap; }
  .rpfin .r-note { font-size: 13px; color: var(--ink); } .rpfin .r-note:empty { display: none; }
  .rpfin .r-row { display: flex; gap: 12px; align-items: flex-start; flex-wrap: wrap; }
  .rpfin .r-nums { display: flex; flex-wrap: wrap; gap: 8px 18px; flex: 1 1 15rem; min-width: 0; }
  .rpfin .num .v { font-size: 19px; } .rpfin .num.r-lead .v { color: var(--data); font-size: 24px; }
  .rpfin .r-fsc { flex: 0 0 auto; width: 13.5rem; max-width: 100%; }
  .rpfin .r-fsc svg { width: 100%; height: auto; display: block; }
  .rpfin .r-fsc .r-cap { font-size: 11px; color: var(--ink3); margin-top: 2px; }
  .rpfin .r-tags { display: flex; flex-wrap: wrap; gap: 6px; }
  .rptag { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--line); color: var(--ink2); max-width: 100%; }
  .rptag i { width: 7px; height: 7px; border-radius: 50%; background: var(--ink3); flex: none; }
  .rptag.good { color: var(--good); border-color: color-mix(in srgb, var(--good) 40%, var(--line)); } .rptag.good i { background: var(--good); }
  .rptag.bad { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 45%, var(--line)); } .rptag.bad i { background: var(--bad); }
  .rptag.unk i { background: var(--you); }
  .rptag span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .rpfin .r-chk { font-size: 12px; color: var(--ink3); }
  .rpfin .r-warn { font-size: 12px; color: var(--serious); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  @container jp (max-width: 40rem) { .rpfin { grid-template-columns: 1fr; } .rpfin .r-pic { border-right: 0; border-bottom: 1px solid var(--line); min-height: 7rem; max-height: 14rem; } }
  .rpdep { display: grid; gap: 10px; }
  .rpdep .r-ent { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); padding: 10px 14px; min-width: 0; }
  .rpdep .r-ent h3 { font-size: 13.5px; margin: 0 0 6px; }
  .rpdep .r-cols { display: grid; grid-template-columns: minmax(0, 1fr); gap: 4px 18px; }
  @container jp (min-width: 60rem) { .rpdep .r-cols { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
  .rpdep details summary { cursor: pointer; font-size: 12.5px; color: var(--ink2); padding: 3px 0; }
  .rpdep ul { margin: 2px 0 6px; padding-left: 18px; font-size: 12.5px; line-height: 1.5; }
  .rpdep li { overflow-wrap: anywhere; } .rpdep li small { color: var(--ink3); }
  .rpdep .r-note { font-size: 12.5px; color: var(--ink2); margin: 0; max-width: 110ch; }
  .rpsum { font-size: 14.5px; line-height: 1.6; color: var(--ink); max-width: 110ch; margin: 0; }
  /* the route and Table 1: side by side on a wide page */
  .rpgrid { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--gap); align-items: start; }
  @container jp (min-width: 104rem) { .rpgrid { grid-template-columns: minmax(0, 1.55fr) minmax(26rem, 1fr); } .rpgrid #rp-table { position: sticky; top: 46px; } .rpgrid .rptwrap { width: auto; } }
  .rproute { position: relative; background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); padding: 6px 0; min-width: 0; }
  .rproute > svg { position: absolute; left: 0; top: 0; pointer-events: none; overflow: visible; }
  .rproute .edges path { fill: none; stroke: var(--axis); stroke-width: 1.6; transition: stroke .12s, opacity .12s; }
  .rproute .edges path.hi { stroke: var(--data); stroke-width: 2; }
  .rproute.hov .edges path:not(.hi) { opacity: .25; }
  .rproute circle { fill: var(--kc); stroke: var(--surface); stroke-width: 2.5; }
  .rproute circle.ring { fill: none; stroke: var(--you); stroke-width: 1.6; }
  .rprow { display: grid; grid-template-columns: minmax(12rem, 1.15fr) minmax(7.5rem, .62fr) minmax(8rem, .75fr) minmax(0, 1.6fr) auto;
    gap: 4px 14px; align-items: center; padding: 7px 12px 7px calc(var(--gut-w) + 6px); cursor: pointer; position: relative; min-height: 52px; border-top: 1px solid transparent; }
  .rprow + .rprow { border-top-color: color-mix(in srgb, var(--line) 70%, transparent); }
  .rprow:hover, .rprow:focus-visible { background: var(--well); outline: none; }
  .rprow:focus-visible { outline: 2px solid var(--data); outline-offset: -2px; }
  .rproute.hov .rprow.dim { opacity: .45; }
  .rprow.r-fin { background: color-mix(in srgb, var(--you) 7%, transparent); }
  .rprow.r-fin:hover { background: color-mix(in srgb, var(--you) 12%, var(--well)); }
  .rprow .r-who { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .rprow .r-who .ico { width: 24px; height: 24px; border-radius: 6px; } .rprow .r-who .ico svg { width: 14px; height: 14px; }
  .rprow .r-who .r-tx { min-width: 0; display: flex; flex-direction: column; }
  .rprow .r-who b { font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; } .rprow .r-who .r-jn { color: var(--ink3); font-weight: 500; margin-left: 4px; }
  .rprow .r-who .r-lab { font-size: 11.5px; color: var(--ink3); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rprow .r-who .r-lab .r-fnote { color: var(--you); }
  .rprow .r-q { display: flex; flex-direction: column; min-width: 0; }
  .rprow .r-q b { font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; } .rprow .r-q b.r-res { color: var(--data); }
  .rprow .r-q b small { font-size: 11.5px; font-weight: 500; color: var(--ink2); margin-left: 2px; }
  .rprow .r-q span, .rprow .r-ct span.r-t { font-size: 11.5px; color: var(--ink3); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rprow .r-ct { display: flex; flex-direction: column; min-width: 0; font-size: 12.5px; }
  .rprow .r-ct > span:first-child { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rprow .r-ct .r-kept { color: var(--ink2); } .rprow .r-ct .r-kept.r-low { color: var(--serious); }
  .rprow .r-chips { display: flex; flex-wrap: wrap; gap: 4px; min-width: 0; }
  .rpchip { font-size: 11.5px; padding: 1px 7px; border-radius: 6px; background: var(--well); border: 1px solid var(--line); color: var(--ink2); max-width: 100%;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; } .rpchip b { color: var(--ink); font-weight: 600; }
  .rprow .r-chips .r-none { font-size: 11.5px; color: var(--ink3); }
  .rprow .r-more { font-size: 11.5px; padding: 2px 8px; white-space: nowrap; }
  .rprow .r-more[aria-expanded=true] { border-color: var(--data); color: var(--data); }
  .rprow .r-wn { color: var(--serious); font-weight: 500; margin-left: 6px; font-size: 12px; }

  .rpset { display: none; padding: 4px 14px 12px calc(var(--gut-w) + 6px); cursor: default; }
  .rpset.on { display: block; }
  .rpset .r-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(15rem, 1fr)); gap: 2px 18px; font-size: 12px; background: var(--plane);
    border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; }
  .rpset .r-grid div { display: flex; justify-content: space-between; gap: 10px; min-width: 0; padding: 2px 0; border-bottom: 1px dotted var(--line); }
  .rpset .r-grid div span { color: var(--ink3); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .rpset .r-grid div b { font-weight: 500; color: var(--ink2); text-align: right; overflow-wrap: anywhere; min-width: 0; }
  .rpset .r-grid div.ch span { color: var(--ink2); } .rpset .r-grid div.ch b { color: var(--ink); font-weight: 600; }
  .rpset .r-foot { font-size: 12px; color: var(--ink3); margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px 16px; }
  .rpset .r-foot .r-w { color: var(--serious); }
  .rpset .r-foot .r-cn { color: var(--ink3); }
  @container jp (max-width: 70rem) {
    .rprow { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "who q" "ct ct" "chips more"; }
    .rprow .r-who { grid-area: who; } .rprow .r-q { grid-area: q; text-align: right; } .rprow .r-ct { grid-area: ct; flex-direction: row; gap: 12px; }
    .rprow .r-chips { grid-area: chips; } .rprow .r-more { grid-area: more; }
  }
  /* in the two-column layout the route column is narrower: chips go below */
  @container jp (min-width: 104rem) and (max-width: 150rem) {
    .rprow { grid-template-columns: minmax(11rem, 1.2fr) minmax(7rem, .7fr) minmax(7.5rem, .8fr) auto; }
    .rprow .r-chips { grid-column: 1 / -1; grid-row: 2; }
  }
  .rpkey { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink3); padding: 8px 14px 4px; border-top: 1px solid var(--line); margin-top: 6px; }
  .rpkey i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--kc); margin-right: 5px; vertical-align: -1px; }
  .rpkey i.ring { background: none; border: 1.6px solid var(--you); }
  /* Table 1 */
  .rptwrap { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); overflow-x: auto; width: fit-content; min-width: min(100%, 46rem); max-width: 100%; }
  table.rpt1 { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.rpt1 th, table.rpt1 td { padding: 5px 12px; text-align: left; vertical-align: baseline; }
  table.rpt1 thead th { font-size: 12px; font-weight: 600; color: var(--ink2); border-bottom: 1px solid var(--line); padding-top: 10px; vertical-align: bottom; }
  table.rpt1 thead th .r-t { display: block; font-weight: 400; color: var(--ink3); font-size: 11.5px; }
  table.rpt1 tbody th.r-sec { font-size: 11.5px; letter-spacing: .04em; text-transform: uppercase; color: var(--ink3); font-weight: 600; padding-top: 14px; border-bottom: 1px solid var(--line); }
  table.rpt1 td.r-l { color: var(--ink2); }
  table.rpt1 td.r-v { font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--ink); font-weight: 500; }
  table.rpt1 tbody tr:not(.r-s):hover td { background: var(--well); }
  table.rpt1 .r-miss { color: var(--ink3); font-weight: 400; }
  table.rpt1 .r-src { font-size: 10.5px; padding: 0 5px; margin-left: 6px; border-radius: 5px; border: 1px solid var(--line); background: none; color: var(--ink3); vertical-align: 1px; }
  table.rpt1 .r-src:hover { color: var(--data); border-color: var(--data); }
  table.rpt1 .r-nt { color: var(--ink3); font-size: 11px; font-weight: 400; margin-left: 6px; white-space: normal; }
  .rptnotes { width: 0; min-width: 100%; box-sizing: border-box; font-size: 12px; color: var(--ink3); padding: 8px 14px 12px; margin: 0; border-top: 1px solid var(--line); list-style: none; display: flex; flex-direction: column; gap: 3px; }
  /* methods and references */
  .rpmeth { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); padding: clamp(14px, 1.4vw, 24px) clamp(16px, 2vw, 32px); }
  .rpmeth .r-prose { max-width: 112ch; font-size: 14px; line-height: 1.62; color: var(--ink); }
  .rpmeth .r-prose p { margin: 0 0 .85em; }
  .rpmeth .r-prose .r-st { font-weight: 700; } .rpmeth .r-prose .r-st .r-jn { color: var(--ink3); font-weight: 500; }
  .rpmeth .r-prose .r-ty { color: var(--ink3); font-size: 12.5px; }
  .rpmeth .r-prose .r-set { color: var(--ink2); }
  .rpmeth .r-prose .r-res { color: var(--ink); }
  .rpmeth .r-prose .r-val { color: var(--ink2); font-style: italic; }
  .rpmeth .r-prose a.ref { color: var(--data); font-size: 12.5px; }
  .rpmeth .r-prose a.r-job { color: inherit; } .rpmeth .r-prose a.r-job:hover { color: var(--data); text-decoration: none; }
  ol.rprefs { margin: 0; padding: 14px 18px 14px 46px; background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); font-size: 13px; line-height: 1.5; columns: 2 34rem; column-gap: 40px; }
  ol.rprefs li { margin: 0 0 9px; break-inside: avoid; padding-left: 2px; } ol.rprefs li::marker { color: var(--ink3); }
  ol.rprefs li:target { background: var(--data-dim); border-radius: 4px; }
  ol.rprefs .r-ti { color: var(--ink); } ol.rprefs .r-jo { font-style: italic; color: var(--ink2); } ol.rprefs .r-au { color: var(--ink2); }
  ol.rprefs .r-uf { display: block; font-size: 12px; color: var(--ink3); }
  .rpempty { max-width: 46rem; margin: 6vh auto; background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); padding: 24px 28px; }
  .rpempty h1 { font-size: 20px; margin: 0 0 6px; } .rpempty p { color: var(--ink2); }
  .rpempty .r-cands { display: flex; flex-direction: column; gap: 6px; margin-top: 12px; }
  .rpempty .r-cand { display: flex; align-items: center; gap: 10px; padding: 6px 8px; border: 1px solid var(--line); border-radius: 8px; }
  .rpempty .r-cand .r-tx { flex: 1; min-width: 0; } .rpempty .r-cand .r-tx span { color: var(--ink3); font-size: 12px; margin-left: 6px; }
  .rpcopied { color: var(--good) !important; border-color: var(--good) !important; }`;

  // a small FSC curve: the main curve, the 0.143 line, the crossing marked, a few resolution ticks
  function fscSvg(f) {
    const W = 216, H = 92, l = 4, r = 4, t = 6, b = 16;
    const xs = f.x, ys = f.y, xmax = xs[xs.length - 1] || 1;
    const X = x => l + (W - l - r) * x / xmax, Y = y => t + (H - t - b) * (1 - Math.max(-0.05, Math.min(1.02, y)) / 1.02);
    let d = '', pen = false;
    xs.forEach((x, i) => { const y = ys[i]; if (y == null) { pen = false; return; } d += (pen ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(y).toFixed(1); pen = true; });
    const ticks = [20, 10, 6, 4, 3, 2.5, 2].filter(a => 1 / a < xmax * 0.97);
    const res = f.resolution_a ? 1 / f.resolution_a : null;
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="FSC curve${f.resolution_a ? `, ${f.resolution_a} Å at 0.143` : ''}">
      <line x1="${l}" x2="${W - r}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--line)"/>
      <line x1="${l}" x2="${W - r}" y1="${Y(0.143)}" y2="${Y(0.143)}" stroke="var(--axis)" stroke-dasharray="3 3"/>
      ${ticks.map(a => `<line x1="${X(1 / a)}" x2="${X(1 / a)}" y1="${Y(0) }" y2="${Y(0) + 3}" stroke="var(--axis)"/><text x="${X(1 / a)}" y="${H - 3}" font-size="9" fill="var(--ink3)" text-anchor="middle">${a}</text>`).join('')}
      <path d="${d}" fill="none" stroke="var(--data)" stroke-width="1.7" stroke-linejoin="round"/>
      ${res && res <= xmax ? `<circle cx="${X(res)}" cy="${Y(0.143)}" r="3.2" fill="var(--data)" stroke="var(--surface)" stroke-width="1.2"/>` : ''}
      <text x="${W - r}" y="${Y(0.143) - 4}" font-size="9" fill="var(--ink3)" text-anchor="end">0.143</text></svg>`;
  }
  const numCell = (v, u, c, lead = false) => v == null || v === '' ? '' :
    `<div class="num${lead ? ' r-lead' : ''}"><div class="v">${typeof v === 'number' ? num(v) : esc(v)}${u ? `<small>${esc(u)}</small>` : ''}</div><div class="c">${esc(c)}</div></div>`;
  function valTag(v) {
    if (!v) return '<span class="rptag" title="this job has no half-set record (jobs made before it, or a type that does not keep one)"><i></i><span>half sets: no record</span></span>';
    return `<span class="rptag ${VAL[v.status] || 'unk'}" title="${esc(v.summary || '')}"><i></i><span>${esc(v.headline)}</span></span>`;
  }
  function finalCard(c) {
    const m = c.model;
    let nums = '';
    if (m) {
      const f2 = x => typeof x === 'number' ? x.toFixed(2) : x;
      nums = numCell(m['map_model_masked_0.5_a'] ?? m['map_model_0.5_a'], 'Å', 'map-model FSC 0.5', true)
        + numCell(m.cc_mask != null ? f2(m.cc_mask) : (m.cc != null ? f2(m.cc) : null), '', m.cc_mask != null ? 'CC_mask' : 'correlation')
        + numCell(m.q_mean != null ? f2(m.q_mean) : null, '', m.q_expected != null ? `Q-score (expected ${f2(m.q_expected)})` : 'Q-score')
        + numCell(m.rama_favoured_pct != null ? f2(m.rama_favoured_pct) : null, '%', 'Ramachandran favoured')
        + (m.clashscore != null ? numCell(f2(m.clashscore), '', 'clashscore (all-atom)')
           : numCell(m.clash_score != null ? f2(m.clash_score) : null, '', 'heavy-atom contacts'))
        + numCell(m.atoms, '', `atoms${m.chains ? `, ${m.chains} chains` : ''}`);
    } else {
      nums = numCell(c.resolution_a, 'Å', 'resolution, FSC 0.143', true)
        + numCell(c.resolution_unmasked_a, 'Å', 'unmasked')
        // secondary (fscset.regularised_fsc): each half regularised alone - a secondary number, not the resolution
        + numCell(c.resolution_regularised_a, 'Å', 'regularised halves (secondary)')
        + numCell(c.particles, '', 'particles')
        + numCell(c.sym, '', 'symmetry')
        + numCell(c.b_factor, 'Å²', 'B-factor')
        + numCell(c.local_res ? c.local_res.median : null, 'Å', c.local_res && c.local_res.p05 ? `local res. median (${c.local_res.p05}–${c.local_res.p95})` : 'local resolution, median')
        + numCell(c.apix ? `${c.apix}` : null, 'Å/px', c.box ? `pixel, box ${c.box}` : 'pixel size');
    }
    const pic = c.picture ? `<img loading="lazy" alt="map of ${esc(c.name)}" src="${file(c.picture)}" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'ico big k-${c.kind}'}))">` : `<span class="ico big k-${esc(c.kind)}" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="${GLYPH[c.type] || DOC}"/></svg></span>`;
    const tags = (m ? '' : valTag(c.validation)) + (c.source ? `<span class="rptag" title="the refinement behind this map: particles, symmetry, poses"><span>from ${esc(c.source.slice(0, 3))} ${esc(tname(jobType(c.source)))}</span></span>` : '')
      + (c.map_job ? `<span class="rptag"><span>in map ${esc(c.map_job.slice(0, 3))}</span></span>` : '');
    return `<article class="rpfin r-fin" data-job="${esc(c.name)}">
      <div class="r-pic" data-open="${esc(c.name)}" title="open ${esc(c.name)}">${pic}</div>
      <div class="r-body">
        <div class="r-hd">${icon(c.type)}<b><a href="#${esc(c.n)}" data-open="${esc(c.name)}">${esc(tname(c.type))} <span class="r-jn">${esc(c.n)}</span></a></b>
          ${c.label ? `<span class="muted" style="font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(c.label)}</span>` : ''}<span class="r-star">★ final</span></div>
        <div class="r-note">${esc(c.note || '')}</div>
        <div class="r-row"><div class="r-nums">${nums}</div>${c.fsc ? `<div class="r-fsc">${fscSvg(c.fsc)}<div class="r-cap">FSC (${esc(c.fsc.curve)}) · resolution (Å)</div></div>` : ''}</div>
        ${tags ? `<div class="r-tags">${tags}</div>` : ''}
        ${(c.warnings || []).length ? `<div class="r-warn" title="${esc(c.warnings.join('\n'))}">⚠ ${esc(c.warnings[0])}</div>` : ''}
        ${(c.notes || []).length && !(c.warnings || []).length ? `<div class="r-chk" title="${esc(c.notes.join('\n'))}">Note: ${esc(c.notes[0])}</div>` : ''}
      </div></article>`;
  }
  function jobType(name) { const j = (data.steps || []).find(s => s.name === name); return j ? j.type : ''; }

  // the route: one row per job, the lanes drawn in an SVG under the rows' gutter once they are laid out
  const LANE = 15, X0 = 18;
  function routeHtml(d) {
    const gut = X0 + (d.lanes - 1) * LANE + 16;
    const rows = d.steps.map(s => {
      const q = s.quality;
      const qv = q ? `<b class="${q.u === 'Å' ? 'r-res' : ''}">${num(q.v)}${q.u ? `<small>${esc(q.u)}</small>` : ''}</b><span>${esc(q.c)}</span>`
        : s.key ? `<b style="font-weight:500;font-size:12.5px">${esc(String(s.key).replace(/ · ⚠$/, ''))}</b>` : '<span>–</span>';
      const same = s.came != null && s.came === s.out && s.came_unit === s.unit;
      const ct = s.out == null && s.came == null ? '<span class="muted">–</span>'
        : `<span>${s.came != null && !same ? `<span class="muted">${num(s.came)}${s.came_unit !== s.unit ? ' ' + esc(s.came_unit) : ''} → </span>` : ''}<b>${s.out != null ? num(s.out) : '…'}</b> <span class="muted">${esc(s.unit || '')}</span>${s.kept != null && s.kept < 100 && !same ? ` <span class="r-kept ${s.kept < 5 ? 'r-low' : ''}">${s.kept}%</span>` : ''}</span>`;
      const tm = s.together ? `ran with ${esc(s.together)}` : s.seconds ? (s.made_by ? `<span title="the whole ${esc(tname(s.made_by_type))} job ${esc(s.made_by)} that made this record and the ones beside it">${fmtT(s.seconds)} · ${esc(s.made_by)}</span>` : fmtT(s.seconds)) : '';
      const chips = s.chips.length ? s.chips.map(([k, v]) => `<span class="rpchip" title="${esc(k)}: ${esc(v)}">${esc(k.replace(/ \((Å|px|e⁻\/Å²|kV|mm|°)\)$/, ''))} <b>${esc(v)}</b></span>`).join('')
        : '<span class="r-none">default settings</span>';
      return `<div class="rprow k-${esc(s.kind)}${s.final ? ' r-fin' : ''}" tabindex="0" role="link" data-id="${s.id}" data-name="${esc(s.name)}" title="open ${esc(s.name)}">
        <span class="r-who">${icon(s.type)}<span class="r-tx"><b>${esc(tname(s.type))}<span class="r-jn">${esc(s.n)}</span>${s.warnings.length ? `<span class="r-wn" title="${esc(s.warnings.join('\n'))}">⚠</span>` : ''}</b>
          <span class="r-lab">${s.final ? `<span class="r-fnote">★ final${s.note ? ': ' + esc(s.note) : ''}</span>` : esc(s.label || '')}</span></span></span>
        <span class="r-q">${qv}</span>
        <span class="r-ct">${ct}<span class="r-t">${tm}</span></span>
        <span class="r-chips">${chips}</span>
        <button class="r-more quiet" data-set="${s.id}" aria-expanded="${allSets}" title="every setting of this job">${s.changed ? `${s.settings.length} settings` : 'Settings'}</button>
      </div>
      <div class="rpset${allSets ? ' on' : ''}" data-for="${s.id}">${setsHtml(s)}</div>`;
    }).join('');
    const kinds = [...new Set(d.steps.map(s => s.kind))];
    const key = Object.entries(d.kinds).filter(([k]) => kinds.includes(k)).map(([k, n]) => `<span class="k-${k}"><i></i>${esc(n)}</span>`).join('')
      + `<span><i class="ring"></i>final</span><span style="margin-left:auto">click a step to open its job · hover to follow its inputs and results</span>`;
    return `<div class="rproute" id="rproute" style="--gut-w:${gut}px"><svg id="rpsvg" width="${gut}" height="10" aria-hidden="true" data-tall-ok></svg>${rows}<div class="rpkey">${key}</div></div>`;
  }
  function setsHtml(s) {
    const g = s.settings.map(x => `<div class="${x.changed ? 'ch' : ''}" title="${esc(x.key)}"><span>${esc(x.label)}</span><b>${esc(x.value)}</b></div>`).join('');
    const refs = s.refs.length ? `<span>References ${s.refs.map(n => `<a class="ref" href="#rp-ref-${n}" data-ref="${n}">[${n}]</a>`).join(' ')}</span>` : '';
    return `${g ? `<div class="r-grid">${g}</div>` : '<div class="muted" style="font-size:12px">No settings.</div>'}
      <div class="r-foot"><span>${s.changed} of ${s.settings.length} set or shown (bold); the rest at their defaults</span>${refs}${s.warnings.map(w => `<span class="r-w">⚠ ${esc(w)}</span>`).join('')}${(s.notes || []).map(w => `<span class="r-cn">Note: ${esc(w)}</span>`).join('')}</div>`;
  }
  // edges and nodes from the rows' positions (a row's node sits on its first line)
  function drawEdges() {
    const box = $('#rproute'), svg = $('#rpsvg');
    if (!box || !svg || !data) return;
    const top = box.getBoundingClientRect().top;
    const pos = new Map();
    box.querySelectorAll('.rprow').forEach(r => { const b = r.getBoundingClientRect(); pos.set(+r.dataset.id, b.top - top + Math.min(26, b.height / 2)); });
    const by = new Map(data.steps.map(s => [s.id, s]));
    const X = s => X0 + s.lane * LANE;
    let paths = '', nodes = '';
    data.steps.forEach(s => s.inputs.forEach(i => {
      const p = by.get(i); if (!p || !pos.has(i)) return;
      const xp = X(p), yp = pos.get(i), xc = X(s), yc = pos.get(s.id);
      const dd = xp === xc ? `M${xp} ${yp}V${yc}` : `M${xp} ${yp}V${yc - 10}Q${xp} ${yc} ${xp + (xc > xp ? 8 : -8)} ${yc}H${xc}`;
      paths += `<path data-a="${i}" data-b="${s.id}" d="${dd}"/>`;
    }));
    data.steps.forEach(s => {
      if (!pos.has(s.id)) return;
      if (s.final) nodes += `<circle class="ring" cx="${X(s)}" cy="${pos.get(s.id)}" r="8.5"/>`;
      nodes += `<circle class="k-${s.kind}" cx="${X(s)}" cy="${pos.get(s.id)}" r="5"/>`;
    });
    svg.setAttribute('height', box.scrollHeight);
    svg.innerHTML = `<g class="edges">${paths}</g>${nodes}`;
  }
  // hover: the job's inputs (up the chain) and what was made from it (down), the rest dimmed
  function relatives(id) {
    const by = new Map(data.steps.map(s => [s.id, s])), kids = new Map(data.steps.map(s => [s.id, []]));
    data.steps.forEach(s => s.inputs.forEach(i => kids.has(i) && kids.get(i).push(s.id)));
    const set = new Set([id]);
    const up = [id]; while (up.length) { const x = by.get(up.pop()); (x ? x.inputs : []).forEach(i => { if (!set.has(i)) { set.add(i); up.push(i); } }); }
    const dn = [id]; while (dn.length) { (kids.get(dn.pop()) || []).forEach(k => { if (!set.has(k)) { set.add(k); dn.push(k); } }); }
    return set;
  }
  function hover(id) {
    const box = $('#rproute'); if (!box) return;
    box.classList.toggle('hov', id != null);
    const set = id != null ? relatives(id) : new Set();
    box.querySelectorAll('.rprow').forEach(r => r.classList.toggle('dim', id != null && !set.has(+r.dataset.id)));
    box.querySelectorAll('.edges path').forEach(p => p.classList.toggle('hi', id != null && set.has(+p.dataset.a) && set.has(+p.dataset.b)));
  }

  function table1Html(t) {
    if (!t.columns.length) return '<div class="rptwrap"><p class="muted" style="padding:14px">No map among the final jobs.</p></div>';
    const head = `<tr><th></th>${t.columns.map(c => `<th>${esc(c.head)}${c.title ? `<span class="r-t">${esc(c.title)}</span>` : ''}${c.model && !c.model_final ? `<span class="r-t">model ${esc(c.model.slice(0, 3))} is not marked final</span>` : ''}</th>`).join('')}</tr>`;
    const body = t.sections.map(sec => `<tr class="r-s"><th class="r-sec" colspan="${t.columns.length + 1}">${esc(sec.title)}</th></tr>`
      + sec.rows.map(r => `<tr><td class="r-l">${esc(r.label)}</td>${r.cells.map(c => c
        ? `<td class="r-v" title="${esc((c.src ? 'from job ' + c.src : 'from the sample record') + (c.note ? ' · ' + c.note : ''))}">${esc(c.v)}${c.src ? `<button class="r-src" data-job="${esc(c.src)}" aria-label="open job ${esc(c.src)}">${esc(c.src)}</button>` : ''}${c.note && !c.src ? `<span class="r-nt">${esc(c.note)}</span>` : ''}</td>`
        : '<td class="r-v"><span class="r-miss" title="not in the project: add it by hand">—</span></td>').join('')}</tr>`).join('')).join('');
    return `<div class="rptwrap"><table class="rpt1"><thead>${head}</thead><tbody>${body}</tbody></table>
      <ul class="rptnotes">${t.notes.map(n => `<li>${esc(n)}</li>`).join('')}<li>— = not held by the project (enter it by hand; microscope and detector: Project &gt; Sample).</li></ul></div>`;
  }
  function table1Tsv(t) {
    const out = [['', ...t.columns.map(c => c.head)].join('\t')];
    t.sections.forEach(sec => { out.push(sec.title); sec.rows.forEach(r => out.push([r.label, ...r.cells.map(c => c ? c.v : '')].join('\t'))); });
    return out.join('\n');
  }

  function methodsHtml(d) {
    const refl = ns => ns.length ? ` <a class="ref" href="#rp-ref-${ns[0]}" title="${esc(ns.map(n => (d.references[n - 1] || {}).short).join('; '))}">[${ns.join(', ')}]</a>` : '';
    const paras = d.methods.map(p => `<p><span class="r-st">${p.n}. ${esc(p.title)} <a class="r-job r-jn" href="#${String(p.id).padStart(3, '0')}" data-open="${esc(p.name)}">${String(p.id).padStart(3, '0')}</a></span>
      <span class="r-ty">(${esc(p.type)}${p.inputs.length ? ', from ' + p.inputs.map(esc).join(', ') : ''})</span>. ${esc(p.sentence)}${refl(p.refs)}.
      ${p.settings.length ? `<span class="r-set">Settings: ${p.settings.map(([a, b]) => `${esc(a)} ${esc(b)}`).join('; ')}.</span>` : ''}
      ${p.results.length ? `<span class="r-res">Result: ${p.results.map(esc).join(', ')}.</span>` : ''}
      ${p.validation ? `<span class="r-val">${esc(p.validation)}</span>` : ''}</p>`).join('');
    return `<div class="rpmeth"><div class="r-prose">${paras}</div></div>`;
  }
  function refsHtml(d) {
    return `<ol class="rprefs">${d.references.map(r => `<li id="rp-ref-${r.n}"><span class="r-au">${esc(r.authors)}</span> (${esc(r.year)}) <span class="r-ti">${esc(String(r.title).replace(/\.$/, ''))}.</span>
      <span class="r-jo">${esc(r.journal)}</span>${r.volume ? ' ' + esc(r.volume) : ''}${r.pages ? (r.volume ? ':' : ', ') + esc(r.pages) : ''}.
      ${r.link ? `<a href="${esc(r.link)}" target="_blank" rel="noopener">${r.doi ? 'doi:' + esc(r.doi) : esc(r.link)}</a>` : ''}
      <span class="r-uf">${esc(r.used_for)}</span></li>`).join('')}</ol>`;
  }
  const plain = md => md.replace(/\*\*/g, '').replace(/\*/g, '');
  const methodsText = (d, md) => {
    const body = (d.summary.length ? d.summary.join('\n\n') + '\n\n' : '') + d.methods_md + '\n\nReferences\n\n' + d.references_md;
    return md ? body : plain(body.replace(/\[doi:([^\]]+)\]\(([^)]+)\)/g, 'doi:$1'));
  };
  async function copy(btn, text) {
    try { await navigator.clipboard.writeText(text); }
    catch (e) {                                       // (an http page on another host: no clipboard API)
      const ta = Object.assign(document.createElement('textarea'), {value: text}); document.body.append(ta); ta.select();
      try { document.execCommand('copy'); } catch (e2) {} ta.remove();
    }
    const was = btn.textContent; btn.textContent = 'Copied'; btn.classList.add('rpcopied');
    setTimeout(() => { btn.textContent = was; btn.classList.remove('rpcopied'); }, 1400);
  }

  function draw() {
    const d = data;
    const fins = d.finals.length, total = d.seconds ? ` · ${fmtT(d.seconds)} of processing` : '';
    const dlm = [['pdf', 'report.pdf', 'the whole report on A4 pages'], null, ['methods', 'methods.md', 'the methods text with Table 1 and references'], ['table1', 'table1.csv', 'Table 1 for a spreadsheet'],
      ['table1_md', 'table1.md', 'Table 1 as Markdown'], ['settings', 'settings.csv', 'every setting of every job'], ['bib', 'references.bib', 'BibTeX'],
      null, ['flowchart', 'flowchart.svg', 'the route as a figure (editable text)'], ['flowchart_png', 'flowchart.png', '200 dpi'],
      null, ['deposition', 'Deposition (.zip)', 'EMDB metadata (mmCIF), FSC XML, EMPIAR JSON, files.csv with checksums']];
    $('#main').innerHTML = `<div class="jpage rppage" id="rppage" data-page="report">
      <div class="jhead"><span class="ico big k-map" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="${DOC}"/></svg></span>
        <div class="title"><h1>Publication report</h1>
          <div class="sub"><span><b style="color:var(--ink)">${esc(d.project)}</b></span><span>${d.steps.length} jobs lead to ${fins} final result${fins === 1 ? '' : 's'}${total}</span>
            <span>Celeris ${esc(d.version)} · ${esc(d.date)}</span>${d.sample ? `<span class="rpsmp" title="Project > Sample">Sample: <b>${esc(d.sample.line || d.sample.name)}</b></span>` : ''}</div></div>
        <div class="acts">
          <span class="seg" role="group" aria-label="the downloaded figure's theme" title="the downloaded figure's colours">${['light', 'dark'].map(t => `<button data-theme="${t}" class="${t === theme ? 'on' : ''}" aria-pressed="${t === theme}">Figure: ${t}</button>`).join('')}</span>
          <details class="menu rpdl"><summary>Download</summary><div class="menu-list">${dlm.map(x => x ? `<a href="${dl(x[0])}" download data-what="${x[0]}">${esc(x[1])}<small>${esc(x[2])}</small></a>` : '<hr>').join('')}</div></details>
          <a class="btn" id="rppdf" href="${dl('pdf')}" download title="the whole report - final results, route, Table 1, methods, references - on A4 pages">PDF</a>
          <a class="btn go" id="rpzip" href="${dl('bundle')}" download title="report.pdf, methods.md, table1.csv / .md, settings.csv, references.bib, the figure in both themes and the deposition files, in one .zip">Download all (.zip)</a>
          <span class="rpdlmsg" id="rpdlmsg" role="status" aria-live="polite"></span>
        </div></div>
      <nav class="rpnav" aria-label="report sections"><a href="#rp-results">Final results</a>${(d.classes || []).length ? '<a href="#rp-classes">Classes</a>' : ''}<a href="#rp-route">Processing route</a><a href="#rp-table">Table 1</a><a href="#rp-methods">Methods</a><a href="#rp-refs">References</a><a href="#rp-dep">Deposition</a></nav>
      <section class="jsec" id="rp-results"><h2>Final results <span class="muted">the jobs marked final (job page ⋯ → ☆ Mark final), with their notes</span></h2>
        <div class="rpfinals">${d.finals.map(finalCard).join('')}</div>
        ${d.summary.length ? d.summary.map(t => `<p class="rpsum">${esc(t)}</p>`).join('') : ''}</section>
      ${classesHtml(d)}
      <div class="rpgrid">
        <section class="jsec" id="rp-route"><h2>Processing route <span class="muted">${d.steps.length} jobs in the order they ran${d.seconds ? `, ${fmtT(d.seconds)} in total` : ''}</span>
          <span class="acts"><button id="rpall" aria-pressed="${allSets}">${allSets ? 'Hide' : 'Show'} all settings</button><a class="btn" href="${dl('flowchart')}" download title="this route as a figure, ${theme} theme">flowchart.svg</a></span></h2>
          ${routeHtml(d)}</section>
        <section class="jsec" id="rp-table"><h2>Table 1 <span class="muted">data collection, processing${d.table1.sections.some(s => s.title.startsWith('Model')) ? ', model' : ''}</span>
          <span class="acts"><button id="rpt1copy" title="tab-separated: pastes as a table into Word, Excel, Google Docs">Copy table</button><a class="btn" href="${dl('table1')}" download>table1.csv</a></span></h2>
          ${table1Html(d.table1)}</section>
      </div>
      <section class="jsec" id="rp-methods"><h2>Methods <span class="muted">one paragraph per step; numbers in brackets are the references below</span>
        <span class="acts"><button id="rpcopy">Copy text</button><button id="rpcopymd">Copy Markdown</button><a class="btn" href="${dl('methods')}" download>methods.md</a></span></h2>
        ${methodsHtml(d)}</section>
      <section class="jsec" id="rp-refs"><h2>References <span class="muted">Celeris and the published methods these jobs rest on, for the settings they ran with</span>
        <span class="acts"><a class="btn" href="${dl('bib')}" download>references.bib</a></span></h2>${refsHtml(d)}</section>
      <section class="jsec" id="rp-dep"><h2>Deposition (EMDB / EMPIAR) <span class="muted">metadata filled from the project; what is left to type</span>
        <span class="acts"><a class="btn" href="${dl('deposition')}" download title="report/deposition: emdb_metadata.cif, fsc_NNN.xml, entry image, empiar_deposition.json, files.csv (paths, sizes, md5), README.md">Deposition files (.zip)</a></span></h2>
        <div class="rpdep" id="rpdep"><p class="r-note">Reading what the project holds…</p></div></section>
    </div>`;
    wire();
    depLoad();
  }
  // the Deposition section: per final map the em_* values Celeris fills (item, value, the job it came from) and the
  // ones left ('?' in emdb_metadata.cif), then the EMPIAR image sets
  async function depLoad() {
    const box = $('#rpdep');
    let d;
    try { d = await api('/api/project/report/deposition'); }
    catch (e) { if (box) box.innerHTML = `<p class="r-note">${esc(e.message)}</p>`; return; }
    if (!box || !document.body.contains(box)) return;
    const li = (x, val) => `<li><b>${esc(x.label)}</b>${val ? ': ' + esc(x.value) + (x.src ? ` <small>(${esc(x.src)})</small>` : '') : (x.hint ? ` <small>${esc(x.hint)}</small>` : '')}</li>`;
    const files = f => ['primary', 'half1', 'half2', 'mask', 'additional'].filter(k => f[k]).length;
    box.innerHTML = d.entries.map(e => `<div class="r-ent"><h3>${esc(e.map)}${e.model ? ' + ' + esc(e.model) : ''}${e.resolution_a ? ` <span class="muted">${e.resolution_a} Å</span>` : ''}</h3>
        <p class="r-note">${files(e.files)} map file${files(e.files) === 1 ? '' : 's'} (primary, half maps, mask)${e.fsc ? ', the FSC curve' : ''} found; one OneDep deposition for this map.</p>
        <div class="r-cols"><details><summary>Filled from the project (${e.filled.length})</summary><ul>${e.filled.map(x => li(x, true)).join('')}</ul></details>
        <details open><summary>Left for you (${e.left.length})</summary><ul>${e.left.map(x => li(x, false)).join('')}</ul></details></div></div>`).join('')
      + `<div class="r-ent"><h3>EMPIAR <span class="muted">empiar_deposition.json</span></h3>
        <ul>${d.empiar.map(x => `<li><b>${esc(x.name)}</b>: ${num(x.n)} → ${esc(x.directory)}</li>`).join('') || '<li>No image set found (no movies, micrographs or particle stacks in the final jobs\' chain).</li>'}</ul>
        <p class="r-note">${d.empiar_left} values to type (title, people, citation; the EMDB entry's id once it is known). The README in the .zip lists every item and which file goes to which upload slot.</p></div>`;
  }
  // A download is written when asked for (report.py, reportpdf.py: a second or a few on a big project), so the link
  // fetches it with the button saying so - a plain link showed nothing until the file arrived - and saves the answer.
  async function fetchFile(a) {
    if (a.dataset.busy) return;
    const msg = $('#rpdlmsg'), label = a.innerHTML, name0 = a.textContent.trim();
    a.dataset.busy = '1'; a.classList.add('busy'); a.setAttribute('aria-busy', 'true');
    if (a.classList.contains('btn')) a.textContent = 'Preparing…';
    if (msg) { msg.className = 'rpdlmsg'; msg.textContent = `Preparing ${name0}…`; }
    try {
      const r = await fetch(a.href, {credentials: 'same-origin'});
      if (!r.ok) {
        let m = ''; try { const j = await r.json(); m = typeof j.detail === 'string' ? j.detail : ''; } catch (e) {}
        throw new Error(m || `HTTP ${r.status}`);
      }
      const blob = await r.blob(), cd = r.headers.get('content-disposition') || '';
      const m = cd.match(/filename\*=UTF-8''([^;]+)/i) || cd.match(/filename="?([^";]+)"?/i);
      const t = document.createElement('a'), u = URL.createObjectURL(blob);
      t.href = u; t.download = m ? decodeURIComponent(m[1]) : name0; document.body.appendChild(t); t.click(); t.remove();
      setTimeout(() => URL.revokeObjectURL(u), 60000);
      if (msg) msg.textContent = '';
    } catch (e) {
      if (msg) { msg.className = 'rpdlmsg bad'; msg.textContent = `${name0}: ${e.message}`; }
    } finally {
      a.innerHTML = label; delete a.dataset.busy; a.classList.remove('busy'); a.removeAttribute('aria-busy');
    }
  }
  function wire() {
    const pg = $('#rppage');
    pg.querySelectorAll('[data-cls]').forEach(b => b.onclick = () => {
      clsMode = b.dataset.cls; keep('classes', clsMode);
      const m = $('#main'), y = m ? m.scrollTop : 0, wy = window.scrollY; draw(); if ($('#main')) $('#main').scrollTop = y; window.scrollTo(0, wy);
    });
    pg.querySelectorAll('[data-theme]').forEach(b => b.onclick = () => {
      theme = b.dataset.theme; keep('theme', theme);
      pg.querySelectorAll('[data-theme]').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', x === b); });
      pg.querySelectorAll('a[href*="/api/project/report/download"]').forEach(a => { a.href = a.href.replace(/theme=(light|dark)/, 'theme=' + theme); });
      pg.querySelectorAll('.rpcls img').forEach(im => { im.src = im.src.replace(/theme=(light|dark)/, 'theme=' + theme); });
    });
    pg.querySelectorAll('.rpdl a').forEach(a => a.addEventListener('click', () => { a.closest('details').open = false; }));
    pg.querySelectorAll('a[href*="/api/project/report/download"]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); fetchFile(a); }));
    pg.querySelectorAll('.rpnav a, a.ref').forEach(a => a.addEventListener('click', e => {
      const t = document.getElementById(a.getAttribute('href').slice(1)); if (!t) return;
      e.preventDefault(); t.scrollIntoView({block: 'start', behavior: 'smooth'});
      if (t.tagName === 'LI') { t.classList.remove('flash'); history.replaceState(null, '', '#publication'); }
    }));
    pg.querySelectorAll('[data-open]').forEach(el => el.addEventListener('click', e => { e.preventDefault(); leave(el.dataset.open); }));
    pg.querySelectorAll('table.rpt1 .r-src').forEach(b => b.onclick = () => { const j = jobs.find(x => x.name.startsWith(b.dataset.job)); if (j) leave(j.name); });
    const route = $('#rproute');
    route.querySelectorAll('.rprow').forEach(r => {
      r.onclick = e => { if (e.target.closest('.r-more, a')) return; leave(r.dataset.name); };
      r.onkeydown = e => { if (e.key === 'Enter' && e.target === r) leave(r.dataset.name); };
      r.onmouseenter = () => hover(+r.dataset.id);
      r.onfocus = () => hover(+r.dataset.id);
    });
    route.onmouseleave = () => hover(null);
    route.querySelectorAll('.r-more').forEach(b => b.onclick = e => {
      e.stopPropagation();
      const p = route.querySelector(`.rpset[data-for="${b.dataset.set}"]`), on = !p.classList.contains('on');
      p.classList.toggle('on', on); b.setAttribute('aria-expanded', on); drawEdges();
    });
    route.querySelectorAll('.rpset a.ref').forEach(a => a.addEventListener('click', e => e.stopPropagation()));
    $('#rpall').onclick = () => {
      allSets = !allSets; keep('sets', allSets ? '1' : '0');
      route.querySelectorAll('.rpset').forEach(p => p.classList.toggle('on', allSets));
      route.querySelectorAll('.r-more').forEach(b => b.setAttribute('aria-expanded', allSets));
      $('#rpall').textContent = (allSets ? 'Hide' : 'Show') + ' all settings'; $('#rpall').setAttribute('aria-pressed', allSets);
      drawEdges();
    };
    $('#rpt1copy').onclick = e => copy(e.currentTarget, table1Tsv(data.table1));
    $('#rpcopy').onclick = e => copy(e.currentTarget, methodsText(data, false));
    $('#rpcopymd').onclick = e => copy(e.currentTarget, methodsText(data, true));
    if (ro) ro.disconnect();
    ro = new ResizeObserver(() => { clearTimeout(drawEdges.t); drawEdges.t = setTimeout(drawEdges, 40); });
    ro.observe(route);
    requestAnimationFrame(drawEdges);
    document.fonts && document.fonts.ready.then(drawEdges);
  }
  // no job marked final yet: say how, and offer the newest maps to mark here
  function empty(msg) {
    const MAPS = ['Sharpen', 'DensityModify', 'Refine3D', 'LocalRefine', 'HeteroRefine', 'Reconstruct', 'Class3D', 'RefineModel', 'ModelValidate'];
    const cands = (jobs || []).filter(j => j.status === 'finished' && MAPS.includes(j.type)).sort((a, b) => b.name.localeCompare(a.name)).slice(0, 6);
    $('#main').innerHTML = `<div class="jpage rppage" id="rppage" data-page="report"><div class="rpempty">
      <h1>No final jobs yet</h1>${msg ? `<p>${esc(msg.charAt(0).toUpperCase() + msg.slice(1))}.</p>` : ''}
      <p>The report is made from the jobs whose maps or models the paper reports, and every job they came from. Open such a job and choose ⋯ → <b>☆ Mark final</b> (with a note, e.g. "Figure 2"), or mark one of the newest here:</p>
      <div class="r-cands">${cands.map(j => `<div class="r-cand">${icon(j.type)}<div class="r-tx"><b>${esc(tname(j.type))} ${esc(j.name.slice(0, 3))}</b><span>${esc((j.summary && j.summary.resolution_solvent_mask_a) ? j.summary.resolution_solvent_mask_a + ' Å' : j.label || '')}</span></div><button data-mark="${esc(j.name)}">☆ Mark final</button></div>`).join('') || '<p class="muted">No finished map yet.</p>'}</div></div></div>`;
    document.querySelectorAll('[data-mark]').forEach(b => b.onclick = async () => {
      b.disabled = true;
      try { await api('/api/project/final', {job: b.dataset.mark, final: true, note: ''}); load(); } catch (e) { alert(e.message); b.disabled = false; }
    });
  }
  function leave(name) { open = false; if (ro) ro.disconnect(); showJob(name); }
  async function load() {
    $('#main').innerHTML = '<div class="jpage rppage" id="rppage" data-page="report"><div class="empty">Reading the final jobs and their chain…</div></div>';
    try { data = await api('/api/project/report/data'); }
    catch (e) { if (open) empty(e.message); return; }
    if (data && data.empty) { if (open) empty(''); return; }
    if (open && $('#rppage')) draw();
  }
  function show() {
    current = null; renderList();
    open = true; data = null;
    (window.celerisPageHash || (u => history.replaceState(null, '', u)))('#publication');
    if (!document.getElementById('rpstyle')) document.head.insertAdjacentHTML('beforeend', `<style id="rpstyle">${STYLE}</style>`);
    load();
    if (innerWidth <= 900) $('#main').scrollIntoView();
  }
  const mo = new MutationObserver(() => { if (open && !$('#rppage')) { open = false; if (ro) ro.disconnect(); } });
  mo.observe($('#main'), {childList: true});
  window.addEventListener('hashchange', () => { if (location.hash === '#publication' && !open) show(); });
  if (location.hash === '#publication') typesReady.then(() => {          // opened at #publication: over the first page once it is drawn
    const t0 = Date.now();
    const go = () => {
      if (open || noProject || (current && current !== 'publication')) return;
      if (document.querySelector('#main .home') || Date.now() - t0 > 15000) show(); else setTimeout(go, 150);
    };
    go();
  });
  return {show, isOpen: () => open, _data: () => data};
})();
