// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The 3D viewer's tools (dash.js openViewer's panel; arithmetic in web/v3geom.js):
//   Measure   click points on the surface (viewer.pick): Distance (2 points, Å) or Angle (3 points, the angle at the
//             middle one), drawn over the map as lines with their numbers; any number of them, each removable, Clear.
//             Points are kept in Å from the map file's corner, so they stay put across Load sizes, maps of the same
//             box, the comparison modes and side by side (drawn in every tile).
//   Turn      Spin about the view's vertical axis or Rock back and forth (± degrees) at a speed; dragging pauses it.
//             Save video: the turn (one full spin, or one rock) as WebM at a chosen long edge, frame by frame (WebCodecs
//             VideoEncoder + v3geom.webm; MediaRecorder when there is no encoder), so a slow (software) renderer makes the
//             same video, only later; the page stays usable and the saving can be stopped. Background as for Save image.
//   Histogram the map's values (log counts) under the threshold slider, the level as a line you drag, marks for the
//             default (clean) level, the level enclosing the sample's expected volume (Project > Sample: its mass)
//             and 1 / 3 / 5 sigma of the noise; it says how much volume (and protein mass) the level encloses.
//   Rendering the look (looks, surface, colours, lighting, outlines, depth, quality, saved looks) in a drawer docked
//             beside the view, opened by the Rendering button at its top right (Esc or × closes it): the panel
//             beside the map keeps the scientific controls (the way the maps are shown above the way
//             they are rendered). The model pages (deferInspector, .mr-ws) keep the look in their Display tab.
//   t = CelerisV3Tools.attach(viewer, {wrap, panel, hist, slider, setLevel, api, name, saveBg, drawer})
//   t.loaded(head) after each load; t.level(v) when the level changes elsewhere; await t.snapshot(bg) = Save image with
//   the measurements; t.saveImage(bg, filename, button) = the PNG downloaded, its progress and Cancel under the button;
//   t.dispose()
(function () {
  'use strict';
  const G = window.CelerisV3Geom;
  const pref = (k, d) => { try { return localStorage.getItem('celeris-v3-' + k) ?? d; } catch (e) { return d; } };
  const keep = (k, v) => { try { localStorage.setItem('celeris-v3-' + k, String(v)); } catch (e) {} };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const css = (el, n, d) => (getComputedStyle(el).getPropertyValue(n) || '').trim() || d;
  const A3_PER_DA = 1.21;                      // protein (sample.py A3_PER_DA)
  const kda = v => v >= 1e6 ? (v / 1e6).toFixed(2) + ' MDa' : Math.round(v / 1e3) + ' kDa';
  const vol = v => v >= 1e6 ? (v / 1e6).toFixed(2) + ' M Å³' : Math.round(v / 1e3) + ' k Å³';
  // the Rendering drawer's width in a viewer w px wide (CSS --v3-drawer-width: clamp(380px, 32%, 460px)), and the least
  // view left beside drawer and panel before the drawer takes the panel's place
  const drawerWidth = w => Math.max(380, Math.min(460, 0.32 * w));
  const VIEW_BESIDE_DRAWER = 560;
  // under this much view beside the drawer (open) or the panel (closed) alone - a 950 px window with Learn open and a
  // 320 px job list: a 335 px viewer -, the rows stack: view | drawer | panel (the drawer took 380 px of a 335 px viewer,
  // the panel 340: the view at 0 px, the Rendering button under the job list, the drawer's x cut off). Also the least
  // view the panel's separator leaves (280: Maximize over the Rendering button; Back, Maximize and Rendering need 320)
  const VIEW_ALONE = 340;

  function style() {
    if (document.getElementById('v3tools-css')) return;
    const s = document.createElement('style'); s.id = 'v3tools-css';
    s.textContent = `
  .v3 .v3figure-export select { flex:1; width:0; min-width:0; }
  .v3 .v3figure-export button { flex:none; white-space:nowrap; }
  .v3visual-toggle { position:absolute;top:8px;right:8px;z-index:7;padding:5px 9px;border:1px solid #ffffff55;border-radius:6px;background:#18202ddd;color:#fff;cursor:pointer; }
  .mr-vtools .v3visual-toggle { position:static; }
  .v3labels-toggle { position:absolute;top:8px;right:96px;z-index:7;padding:5px 9px;border:1px solid #ffffff55;border-radius:6px;background:#18202ddd;color:#fff;cursor:pointer; }
  .v3labels-toggle[aria-pressed="false"] { opacity:0.65;text-decoration:line-through; }
  .v3visual-toggle.v3drawer-toggle { font-weight:600;border-color:#ffffff88; }
  .v3visual-toggle.v3drawer-toggle[aria-expanded="true"] { background:var(--data,#3ac6d9);border-color:var(--data,#3ac6d9);color:#062227; }
  .v3visual-toggle:focus-visible,.v3labels-toggle:focus-visible { outline:2px solid var(--data,#3ac6d9);outline-offset:1px; }
  /* the look in a drawer docked beside the view (map pages): a column of the viewer's grid between the map and the panel
     with the scientific controls, so the map is drawn whole in the narrower view (an overlay of 400 px covered the right
     half of the map at 1440 px). Below 650 px of window it is a row under the map */
  .v3drawer { position:relative;min-width:0;min-height:0;display:flex;flex-direction:column;box-sizing:border-box;
    background:var(--surface,#181d25);color:var(--ink,#e8edf5);border-left:1px solid var(--line,#ffffff33);overflow:hidden;font-size:13px;cursor:auto; }
  .v3drawer[hidden] { display:none !important; }
  .v3.v3-inspector-workspace.v3-rendering-open:not(.mr-disp) { grid-template-columns:minmax(0,1fr) var(--v3-drawer-width) var(--v3-inspector-width,400px); }
  .v3.v3maximized.v3-inspector-workspace.v3-rendering-open { grid-template-columns:minmax(0,1fr) var(--v3-drawer-width) var(--v3-inspector-width,400px) !important; }
  .v3.v3-rendering-open { --v3-drawer-width:clamp(380px, 32%, 460px); }   /* (drawerWidth; 280 - 360 px cut the looks' names and selects) */
  /* a viewer too narrow for view, drawer and panel side by side (under 560 px of view left: JS, .v3-rendering-narrow):
     the drawer takes the panel's place while it is open (a job page at 1920 px: view, drawer, panel and the Checks
     column were four cramped columns) */
  .v3.v3-inspector-workspace.v3-rendering-open.v3-rendering-narrow:not(.mr-disp) { grid-template-columns:minmax(0,1fr) var(--v3-drawer-width); }
  .v3.v3maximized.v3-inspector-workspace.v3-rendering-open.v3-rendering-narrow { grid-template-columns:minmax(0,1fr) var(--v3-drawer-width) !important; }
  .v3.v3-rendering-narrow > .ctl,.v3.v3-rendering-narrow > .v3resizer { display:none !important; }
  /* a viewer too narrow for the view beside the drawer or the panel (JS, .v3-stacked): rows view | drawer | panel, as
     below 650 px of window */
  .v3.v3-inspector-workspace.v3-stacked:not(.mr-disp) { height:auto; grid-template-columns:minmax(0,1fr); grid-template-rows:50dvh auto; }
  .v3.v3-inspector-workspace.v3-rendering-open.v3-stacked:not(.mr-disp) { grid-template-rows:50dvh auto auto; }
  .v3.v3maximized.v3-inspector-workspace.v3-stacked { grid-template-columns:minmax(0,1fr) !important; grid-template-rows:40dvh minmax(0,1fr); }
  .v3.v3maximized.v3-inspector-workspace.v3-rendering-open.v3-stacked { grid-template-rows:40dvh auto minmax(0,1fr); }
  .v3.v3-stacked > .v3drawer { max-height:60dvh; border-left:0; border-top:1px solid var(--line); }
  .v3.v3maximized.v3-stacked > .v3drawer { max-height:30dvh; }
  .v3.v3-stacked > .ctl { max-height:72dvh !important; }
  .v3.v3-stacked > .v3resizer { display:none; }
  .v3.classes.v3-inspector-workspace.v3-stacked:not(.mr-disp):not(.v3maximized) { height:auto; }   /* (over project.html's classification height) */
  /* a height set with the view's grip (project.html .v3sized: the box's height) is the view's row when the rows stack:
     a box of that height cut the drawer and the panel off below the view */
  .v3.v3sized.v3-inspector-workspace.v3-stacked:not(.v3maximized):not(.mr-disp) { height:auto !important; grid-template-rows:var(--v3-user-h) auto; }
  .v3.v3sized.v3-inspector-workspace.v3-rendering-open.v3-stacked:not(.v3maximized):not(.mr-disp) { grid-template-rows:var(--v3-user-h) auto auto; }
  .v3drawer .v3inspector-export:empty { display:none; }
  .v3drawer-head { flex:none;display:flex;align-items:center;gap:8px;padding:6px 8px 6px 14px;border-bottom:1px solid var(--line,#ffffff33); }
  .v3drawer-head b { font-size:14px;font-weight:600; }
  .v3drawer-head .muted { flex:1;min-width:0;font-size:11.5px;line-height:1.3; }
  .v3drawer-head button { flex:none;width:30px;height:30px;padding:0;font-size:18px;line-height:1; }
  .v3drawer-body { flex:1;min-height:0;overflow-y:auto;overscroll-behavior:contain; }
  .v3drawer label { color:var(--ink2);font-size:12px;display:block;margin-bottom:3px; }
  .v3drawer select,.v3drawer input[type=range] { width:100%; }
  .v3drawer .tog { display:flex; }
  .mr-vtools .v3labels-toggle { position:static; }
  .v3g-focusrow { display:flex;gap:6px;align-items:center;flex-wrap:wrap; }
  /* (rows minmax(0,1fr): a plain 1fr row grows to the canvas's own pixel size, past the view's height) */
  .v3.v3-panel-closed { grid-template-columns:minmax(0,1fr) !important; grid-template-rows:minmax(0,1fr) !important; height:clamp(28rem, var(--hero-h, 82dvh), 82dvh) !important; }
  .v3.v3maximized.v3-panel-closed { height:100dvh !important; }
  .v3-panel-closed > .ctl,.v3-panel-closed > .v3resizer { display:none !important; }
  .v3-panel-closed > div:first-child { height:100%; min-height:0; min-width:0; }
  .v3-panel-closed > div:first-child > canvas { height:100% !important; }
  .v3maximize { position:absolute; top:10px; left:10px; z-index:6; padding:5px 9px; border:1px solid #ffffff55; border-radius:6px; background:#18202ddd; color:#fff; cursor:pointer; font:12px sans-serif; }
  body:has(.v3maximized) { overflow:hidden !important; }
  .v3.v3maximized, .mr-ws.v3maximized { position:fixed !important; inset:0 !important; z-index:1000; width:100vw !important; height:100dvh !important; max-height:none !important; margin:0 !important; border-radius:0 !important; background:var(--surface,#18202d); --v3h:100dvh; }
  .v3.v3maximized { display:grid !important; grid-template-columns:minmax(0,1fr) 310px !important; gap:0 !important; align-items:stretch !important; }
  .v3.v3maximized > div:first-child { width:100% !important; height:100% !important; min-height:0; }
  .v3.v3maximized > .ctl { width:auto !important; max-height:100dvh !important; overflow:auto; }
  .v3.v3maximized canvas { height:100% !important; }
  .mr-ws.v3maximized { overflow:auto; padding:8px; box-sizing:border-box; }
  @media(max-width:650px) {
    .v3.v3maximized { grid-template-columns:minmax(0,1fr) !important; grid-template-rows:55dvh minmax(0,1fr); }
    .v3.v3maximized > .ctl { max-height:45dvh !important; }
    .mr-ws.v3maximized { overflow:auto; height:100dvh !important; }
  }
  .v3 .v3ov { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .v3 canvas.v3meas { cursor: crosshair; }
  .v3 .v3hist { margin-top: 8px; }
  .v3 .v3hist canvas { width: 100%; height: 84px; display: block; background: var(--well); border-radius: 6px; cursor: ew-resize; touch-action: none; }
  .v3 .v3hist .v3hn { font-size: 11.5px; margin-top: 3px; color: var(--ink2); }
  .v3 .v3tool .seg button.on { background: var(--well); border-color: var(--data); color: var(--ink); }
  .v3 .v3mlist { display: flex; flex-direction: column; gap: 2px; margin-top: 6px; font-size: 12.5px; }
  .v3 .v3mrow { display: flex; align-items: center; gap: 6px; }
  .v3 .v3mrow b { font-weight: 600; } .v3 .v3mrow .muted { font-size: 11.5px; }
  .v3 .v3mrow button { margin-left: auto; padding: 0 6px; line-height: 18px; }
  .v3 .v3tnote { font-size: 11.5px; margin-top: 4px; }
  .v3 .v3trow { display: flex; gap: 6px; align-items: center; margin-top: 6px; }
  .v3 .v3trow input[type=range] { flex: 1; min-width: 0; }
  .v3 .v3trow select { width: auto; flex: none; }
  .v3 .v3vbar { height: 4px; background: var(--line); border-radius: 2px; margin-top: 6px; overflow: hidden; }
  .v3 .v3vbar div { height: 100%; width: 0; background: var(--data); }
  .v3 .v3graphics { min-width: 0; font-size: 12px; }
  .v3 .v3graphics summary { cursor: pointer; font-weight: 600; padding: 4px 0; }
  .v3 .v3graphics .v3grow { display: grid; grid-template-columns: 86px minmax(0,1fr) 36px; gap: 6px; align-items: center; margin-top: 8px; }
  .v3 .v3graphics .v3grow label { margin: 0; font-size: 12px; }
  .v3 .v3graphics input[type=range], .v3 .v3graphics select { min-width: 0; width: 100%; }
  .v3 .v3graphics .v3trow select { width: auto; flex: none; }   /* (Tools' rock angle: at 100 % beside its label it stuck 21 px out of the panel) */
  .v3 .v3graphics output { text-align: right; color: var(--ink3); font-size: 11px; }
  .v3 .v3graphics .v3gselect { grid-column: 2 / 4; }
  .v3 .v3graphics p { line-height: 1.4; margin: 7px 0; }
  .v3 .v3graphics details { margin-top: 8px; }
  .v3 .v3graphics input[type=color] { width: 32px; height: 24px; padding: 1px; }
  .v3 .v3graphics .v3greset { margin-top: 10px; }
  .v3 .v3graphics .v3scenes { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:7px; margin:8px 0; }
  .v3 .v3scenes button { min-width:0; padding:4px; font-size:11.5px; line-height:1.4; text-align:left; border:1px solid var(--line); border-radius:7px; background:var(--panel); color:var(--ink); }
  .v3 .v3scenes button[aria-pressed=true] { border-color:var(--data); box-shadow:0 0 0 1px var(--data); }
  .v3 .v3scenes button > span:last-child { display:block; padding:3px 2px 0; }
  .v3 .v3preview { position:relative; display:block; height:48px; overflow:hidden; border-radius:4px; background:var(--scene-bg); }
  .v3 .v3preview i { position:absolute; width:34px; height:30px; left:calc(50% - 24px); top:7px; border-radius:47% 55% 43% 52%; background:radial-gradient(ellipse at 32% 24%,#ffffff98,var(--scene-map) 45%,#00000065 100%); box-shadow:2px 4px 8px #0005; transform:rotate(-25deg); }
  .v3 .v3preview i:nth-child(2) { left:calc(50% - 1px); top:13px; width:27px; height:27px; transform:rotate(18deg); }
  .v3 .v3preview i:nth-child(3) { left:calc(50% - 6px); top:3px; width:22px; height:23px; }
  .v3 [data-scene=sculpture] .v3preview i { background:radial-gradient(ellipse at 32% 24%,#eee9df,var(--scene-map) 48%,#746f64); }
  .v3 [data-scene=paper] .v3preview i { outline:1px solid #40556d; }
  .v3 [data-scene=inspect] .v3preview i { background:repeating-linear-gradient(30deg,transparent 0 3px,#619cff 3px 4px); border:1px solid #619cff; box-shadow:none; }
  .v3 [data-scene=model] .v3preview i { opacity:.65; }
  .v3 .v3graphics .v3current { display:flex; flex-direction:row; gap:6px; align-items:center; justify-content:space-between; margin:8px 0; }
  .v3 .v3current > span { min-width:0; font-size:12px; }
  .v3 .v3saved > div { display:flex; gap:4px; margin:4px 0; }
  .v3 .v3saved > div > button:first-child { flex:1; overflow:hidden; text-overflow:ellipsis; text-align:left; }
  .v3 #v3g-name { width:0; min-width:0; flex:1; }
  .v3 .v3graphics button:focus-visible { outline:2px solid var(--data); outline-offset:2px; }
  .v3 .v3graphics summary { user-select:none; }
  .v3 .v3graphics > details { border-top:1px solid var(--line); padding-top:4px; }
  .v3 .v3graphics .v3trow label { font-size:12px; margin:0; }
  .v3.v3panel-only { display:block; background:transparent; }
  .v3panel-only .v3inspector-top { background:transparent; }
  .v3panel-only .v3inspector-export:not(:has(button)) { display:none; }
  .v3g-molecules .v3surface-controls, .v3g-molecules label[for=v3g-base], .v3g-molecules #v3g-base, .v3g-molecules .v3pals,
  .v3g-molecules [data-render-mode=build], .v3g-molecules [data-render-mode=coot], .v3g-molecules [data-render-mode=cootchain], .v3g-molecules .v3scenes, .v3g-molecules .v3scenes-title,
  .v3g-molecules #v3g-material { display:none !important; }
  .v3 .v3g-molecules .v3modes button { grid-column:span 3; }
  .v3g-molecules [data-render-tab=scene], .v3g-molecules [data-render-tab=tools] { display:none !important; }
  .v3panel-only .v3inspector-nav { background:var(--surface,#181d25); }   /* (sticky: transparent let the scrolled content show through) */`;
    s.textContent += `
  .v3.v3-inspector-workspace:not(.mr-disp) { position:relative; display:grid !important; grid-template-columns:minmax(0,1fr) var(--v3-inspector-width,400px); grid-template-rows:minmax(0,1fr); gap:0; height:clamp(28rem, var(--hero-h, 82dvh), 82dvh); --v3h:100%; align-items:stretch; }
  .v3.v3-inspector-workspace > div:first-child { width:100% !important; height:100% !important; min-width:0; }
  .v3.v3-inspector-workspace > div:first-child > canvas { height:100% !important; }
  .v3.v3-inspector-workspace > .ctl { width:auto !important; max-height:100% !important; overflow:auto; padding:0; }
  .v3.v3-inspector-workspace.v3-drawer-page > .ctl { padding:14px; overscroll-behavior:contain; }   /* (the scientific controls: no inspector with paddings of its own in it) */
  /* the panel scrolls inside the view's height (the page does not scroll on with it); its Save image row stays at its
     bottom edge, so the picture can be saved at any scroll, with its note and Cancel under it while it is made */
  .v3.v3-drawer-page > .ctl > .v3save { position:sticky; bottom:-14px; z-index:4; margin:auto -14px -14px; padding:10px 14px 12px; background:var(--surface,#181d25); border-top:1px solid var(--line); box-shadow:0 -10px 12px -10px var(--plane); display:flex; flex-direction:column; gap:6px; }   /* (the shade: rows above it scroll under it, not cut) */
  .v3.v3-drawer-page > .ctl > .v3save > .row { flex-wrap:nowrap; }
  .v3.v3-drawer-page > .ctl > .v3save > .row > button { flex:none; white-space:nowrap; }
  .v3.v3-drawer-page > .ctl > .v3save > .row > select { flex:1 1 0; width:0; min-width:0; }
  .v3.v3-drawer-page > .ctl > .v3save > button { align-self:flex-start; }
  .v3.v3-drawer-page > .ctl > .v3save p { margin:0; font-size:12px; }
  .v3.v3-drawer-page > .ctl > .v3save p:empty { display:none; }
  .v3.v3maximized.v3-inspector-workspace { grid-template-columns:minmax(0,1fr) var(--v3-inspector-width,400px) !important; }
  .mr-ws.v3-inspector-model { position:relative; }
  .ex-pop:has(.v3inspector) { width:min(440px,calc(100% - 20px)); min-width:min(320px,100%); max-width:calc(100% - 20px); resize:horizontal; padding:0; }
  .v3resizer { position:absolute; top:0; bottom:0; right:calc(var(--v3-inspector-width,400px) - 5px); width:10px; z-index:20; cursor:col-resize; touch-action:none; }
  .mr-ws > .v3resizer { right:calc(var(--mr-side,400px) - 5px); }
  .v3resizer:hover,.v3resizer:focus-visible,.v3resizer.dragging { background:var(--data-dim,#3ac6d933); outline:1px solid var(--data); }
  .v3 .v3inspector { font-size:14px; margin:0 !important; border:0 !important; padding:0 !important; min-width:0; }
  .v3inspector > summary { display:none; }
  .v3inspector-top { box-sizing:border-box; width:100%; min-width:0; background:var(--surface,#181d25); padding:12px 12px 0; }
  .v3inspector-basic { box-sizing:border-box; width:100%; min-width:0; padding:2px 12px 10px; display:flex; flex-direction:column; gap:10px; }
  .v3inspector-basic > .v3one, .v3inspector-basic > .v3surface-controls { margin:0; }
  .v3inspector-basic .v3surface-controls > h4 { display:none; }
  .v3inspector-basic .v3surface-controls .v3grow:first-of-type { margin-top:0; }
  .v3inspector-basic .v3surface-controls p:empty { display:none; }
  .v3inspector-basic .v3pals { margin-top:-4px; }
  .v3inspector-basic > .v3trow { margin:0; flex-wrap:wrap; }
  .v3inspector .v3dep[hidden] { display:none !important; }
  .v3 .v3modes { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:4px; }
  .v3 .v3modes button { grid-column:span 2; }
  .v3 .v3modes button { padding:5px 4px; min-height:44px; min-width:0; font-size:14px; line-height:1.2; white-space:normal; text-wrap:balance; overflow-wrap:break-word; background:var(--well); border:1px solid var(--line); }   /* (names on two lines: nowrap cut 'Manuscript: soft, outlines on white' to 'Manuscript: s') */
  .v3drawer .v3modes { grid-template-columns:repeat(auto-fill,minmax(124px,1fr)); }
  .v3drawer .v3modes button { grid-column:auto; }
  .v3 .v3modes button[aria-pressed=true] { border-color:var(--data); color:var(--ink); background:var(--data-dim,var(--well)); box-shadow:inset 0 -2px var(--data); }
  .v3 .v3inspector .v3current { margin:8px 0; gap:5px; }
  .v3 .v3inspector .v3current > span { flex:1; font-size:13px; }
  .v3 .v3inspector .v3current button { font-size:12px; margin:0; padding:3px 6px; }
  .v3 .v3inspector-top > .v3trow { margin:6px 0 8px; }
  .v3inspector-nav { container-type:inline-size; display:flex; flex-wrap:wrap; align-items:stretch; gap:3px; padding:9px 10px 8px; position:sticky; top:-1px; z-index:10; background:var(--surface,#181d25); border-bottom:1px solid var(--line); box-shadow:0 6px 8px -7px #000c; }
  /* (top -1px, 1 px more padding: at 125 % zoom a sliver of the scrolled rows showed above the tabs) */
  .v3inspector-nav button.v3less { flex:none; width:34px; padding:0; font-size:15px; color:var(--ink2); border:1px solid var(--line); border-radius:6px; background:transparent; }
  .v3inspector-nav button.v3less:hover { color:var(--ink); border-color:var(--ink3); }
  .v3inspector.v3closed .v3inspector-body { display:none; }
  .v3inspector-nav button { min-width:max-content; white-space:nowrap; }   /* whole words: the row wraps before a label is cut */
  .mr-disp details.v3inspector > .v3inspector-nav { flex-direction:row; gap:3px; }   /* modelreport's .mr-fs > div is a column */
  .v3inspector-nav button:not(.v3less) { flex:1 1 auto; padding:4px 5px; }
  .v3 > div:first-child:has(> .v3visual-toggle) > .v3frl, .v3 > div:first-child:has(> .v3maximize) > .v3frl { top:44px; }
  .v3inspector-nav button { min-height:34px; font-size:13.5px; font-weight:600; color:var(--ink2); background:var(--well); border:1px solid var(--line); border-radius:6px; }
  .v3inspector-nav button:not(.v3less):hover:not([aria-selected=true]) { color:var(--ink); border-color:var(--ink3); }
  .v3inspector-nav button[aria-selected=true] { color:#062227; background:var(--data); border-color:var(--data); font-weight:700; }
  .v3inspector-nav button:focus-visible { outline:2px solid var(--data); outline-offset:1px; }
  @container (max-width: 380px) { .v3inspector-nav button { font-size:12.5px; } .v3inspector-nav button:not(.v3less) { padding:4px 3px; } .v3inspector-nav button.v3less { width:28px; } }
  .v3inspector-body { box-sizing:border-box; width:100%; min-width:0; padding:4px 12px 14px; }
  .v3 .v3inspector [hidden],.v3render-pane[hidden] { display:none !important; }
  .v3render-pane { min-width:0; }
  .v3 .v3inspector .v3flat { margin:8px 0 14px; border-top:1px solid var(--line); padding-top:8px; }
  .v3 .v3inspector .v3flat > summary { pointer-events:none; cursor:default; display:block; font-size:14px; font-weight:600; list-style:none; padding:2px 0 5px; }
  .v3 .v3inspector .v3flat > summary::-webkit-details-marker { display:none; }
  .v3 .v3inspector .v3grow { grid-template-columns:110px minmax(0,1fr) 58px; gap:8px; margin-top:10px; }
  .v3drawer .v3inspector .v3grow { grid-template-columns:100px minmax(0,1fr) 58px; }   /* (the selects' longest options whole at 380 px) */
  /* stacked rows in a narrow viewer (the drawer as wide as the viewer, under 380 px): a select under its label, whole
     ('Progressive · refine when still' needs 226 px, beside its label it had 203 in a 335 px drawer) */
  .v3.v3-stacked > .v3drawer .v3inspector .v3grow:has(> select) { grid-template-columns:minmax(0,1fr); gap:4px; }
  .v3 .v3inspector .v3grow label,.v3 .v3inspector .v3trow label { font-size:14px; }
  .v3 .v3inspector .v3value { width:58px; min-width:0; padding:4px; font-size:13px; text-align:right; }
  .v3 .v3inspector .v3gselect { font-size:14px; min-height:32px; }
  .v3 .v3inspector .v3scenes { grid-template-columns:repeat(3,minmax(0,1fr)); }
  .v3 .v3inspector .v3scenes .v3preview { display:none; }
  .v3 .v3inspector .v3scenes button { padding:5px; min-height:32px; }
  .v3 .v3inspector .v3grow + p,.v3 .v3inspector p { font-size:12.5px; }
  .v3inspector-export { box-sizing:border-box; width:100%; min-width:0; position:sticky; bottom:0; z-index:9; padding:10px 12px; border-top:1px solid var(--line); background:var(--surface,#181d25); }
  .v3inspector-export .v3trow { margin-top:6px; }
  .v3 .v3inspector .v3inspector-export .v3trow select { flex:1 1 0; width:0; min-width:0; }
  .v3 .v3inspector .v3inspector-export .v3trow button { flex:none; white-space:nowrap; }
  .v3inspector-export p:empty { display:none; }
  .v3inspector-export p { margin-bottom:0; }
  .v3 .v3inspector .v3one label,.v3 .v3inspector .mvp-r label,.v3 .v3inspector .mvp-r2 label { font-size:14px; }
  @media(max-width:900px) { .mr-ws > .v3resizer { display:none; } }
  @media(max-width:650px) {
    .v3.v3-inspector-workspace:not(.mr-disp) { height:auto; grid-template-columns:minmax(0,1fr); grid-template-rows:50dvh auto; }
    .v3.v3-inspector-workspace > .ctl { max-height:72dvh !important; }
    .v3.v3-inspector-workspace.v3-rendering-open:not(.mr-disp) { grid-template-columns:minmax(0,1fr); grid-template-rows:50dvh auto auto; }
    .v3.v3maximized.v3-inspector-workspace.v3-rendering-open { grid-template-columns:minmax(0,1fr) !important; grid-template-rows:40dvh auto minmax(0,1fr); }
    .v3drawer { max-height:60dvh;border-left:0;border-top:1px solid var(--line,#ffffff33); }
    .v3.v3maximized > .v3drawer { max-height:30dvh; }   /* (maximized: the panel keeps at least 30 % of the window) */
    .v3.v3maximized.v3-inspector-workspace { grid-template-columns:minmax(0,1fr) !important; grid-template-rows:40dvh minmax(0,1fr); }
    .v3.v3maximized.v3-inspector-workspace > .ctl { max-height:60dvh !important; }
    .v3resizer { display:none; }
    .v3.v3sized.v3-inspector-workspace:not(.v3maximized):not(.mr-disp) { height:auto !important; grid-template-rows:var(--v3-user-h) auto; }
    .v3.classes.v3-inspector-workspace:not(.mr-disp):not(.v3maximized):not(.v3sized) { height:auto; }
    .v3 > .v3drawer .v3inspector .v3grow:has(> select) { grid-template-columns:minmax(0,1fr); gap:4px; }
    .v3.v3sized.v3-inspector-workspace.v3-rendering-open:not(.v3maximized):not(.mr-disp) { grid-template-rows:var(--v3-user-h) auto auto; }
    .v3 .v3inspector .v3grow { grid-template-columns:100px minmax(0,1fr) 54px; }
    .v3 .v3inspector .v3value { width:54px; }
  }`;
    document.head.appendChild(s);
  }

  // One inspector owns the shared controls. Reparent original nodes, never clone their handlers/state.
  // The panel in two layers (every control at once was too many): always shown - the looks (modes), the
  // threshold with its quick levels, the map choice, the surface and its transparency, the map / background colours and
  // the export footer; the rest behind one row of section tabs (Scene, Appearance, Depth, Quality, Tools), folded until
  // a tab is clicked (celeris-v3-inspector-more; celeris-v3-inspector-tab = the last section). A control whose effect
  // depends on another (ray-tracing sliders on ray tracing, outline width on outlines, shadows on Studio lighting, focus
  // on depth of field, fog start on fog) is shown only when it acts (sync: v3dep).
  // In the drawer of a map page (.v3g-drawer, attach's drawer) the inspector holds only the look: the looks, surface and
  // colours, then Appearance, Depth and Quality, then the PNG export; the threshold, the map choice, Scene's controls and
  // the tools stay in the panel beside the map, where dash.js openViewer put them.
  let inspectorSeq = 0;
  const TAB_TITLES = {scene: 'Scene: load size, frame, dust, smoothing, cut, the mask, local resolution, the histogram',
    appearance: 'Appearance: material, lighting, outlines, exposure, contrast, saturation, saved looks',
    depth: 'Depth: depth of field, focus, soft focus, fog', rendering: 'Quality: interactive sampling and ray tracing',
    tools: 'Tools: measure distances and angles, spin or rock, video'};
  function inspectorLayout(viewer, root) {
    root.classList.add('v3inspector');root.setAttribute('aria-label','Rendering inspector');
    const drawer=root.classList.contains('v3g-drawer');
    const $=q=>root.querySelector(q), tabs=[['scene','Scene'],['appearance','Appearance'],['depth','Depth'],['rendering','Quality'],['tools','Tools']].filter(([k])=>!drawer||!['scene','tools'].includes(k));
    const header=document.createElement('div');header.className='v3inspector-top';
    const basic=document.createElement('div');basic.className='v3inspector-basic';
    const nav=document.createElement('div');nav.className='v3inspector-nav';nav.setAttribute('role','tablist');nav.setAttribute('aria-label','More settings');
    const body=document.createElement('div');body.className='v3inspector-body';
    const footer=document.createElement('div');footer.className='v3inspector-export';
    // the section tabs first and sticky (halfway down, small and plain, they were hard to
    // find): always in view at the panel's top; a tab scrolls its section up under them
    root.prepend(nav,header);root.append(basic,body,footer);
    const panes={}, origins=[],cleanups=[];let fitWidth=()=>{},organized=false,open=pref('inspector-more','0')==='1';
    // the sections differ in length; the body is at least the panel's scroller less the tab row and the export row, so a
    // short section never pulls the tab row down from the top it was raised to (it jumped when another section opened)
    let fitSc=null,fitRo=null;
    const fitBody=()=>{const sc=scroller();if(!sc){body.style.minHeight='';return;}
      if(sc!==fitSc){fitRo?.disconnect();fitSc=sc;fitRo=new ResizeObserver(()=>fitBody());fitRo.observe(sc);cleanups.push(()=>fitRo?.disconnect());}
      const h=Math.max(0,sc.clientHeight-nav.offsetHeight-(getComputedStyle(footer).position==='sticky'?footer.offsetHeight:0));body.style.minHeight=open?h+'px':'';};
    const show=k=>{
      root.classList.toggle('v3closed',!open);
      for(const [key] of tabs){const on=open&&key===k;panes[key].hidden=!on;const b=nav.querySelector(`[data-render-tab="${key}"]`);b.setAttribute('aria-selected',String(on));b.tabIndex=key===k?0:-1;}
      less.textContent=open?'▾':'▸';less.setAttribute('aria-expanded',String(open));
      less.title=open?(drawer?'fold this section away (the tabs stay; the looks, surface, colours and export too)':'fold this section away (the tabs stay; the looks, threshold, surface, colours and export too)'):'show the '+(tabs.find(t=>t[0]===k)||tabs[1]||tabs[0])[1]+' section again';
      less.setAttribute('aria-label',open?'Fold the section':'Show the section');
      fitBody();
    };
    const molecules=root.classList.contains('v3g-molecules');   // (no Scene or Tools section: v3tools panel)
    let now=pref('inspector-tab','appearance');if((molecules||drawer)&&['scene','tools'].includes(now))now='appearance';
    const select=k=>{
      if(!panes[k]||(molecules&&['scene','tools'].includes(k)))k='appearance';
      now=k;open=true;show(k);keep('inspector-tab',k);keep('inspector-more','1');
    };
    const fold=()=>{open=false;show(now);keep('inspector-more','0');const sc=scroller();if(sc)sc.scrollTop=0;};   // (back to the looks, threshold and colours)
    // the panel's own scroller (.ctl, the model page's .mr-pane), never the page: the tab row to its top so the section
    // opened is in view
    const scroller=()=>{let sc=root.parentElement;while(sc&&sc!==document.body){const o=getComputedStyle(sc).overflowY;if(o==='auto'||o==='scroll')return sc;sc=sc.parentElement;}return null;};
    const raise=()=>{const sc=scroller();if(!sc)return;sc.scrollTop+=body.getBoundingClientRect().top-nav.getBoundingClientRect().bottom;};   // the section's top under the sticky tabs
    for(const [k,label] of tabs){
      const pane=document.createElement('section');pane.className='v3render-pane';pane.id='v3pane-'+k;pane.dataset.renderPane=k;pane.setAttribute('role','tabpanel');pane.setAttribute('aria-labelledby','v3tab-'+k);panes[k]=pane;body.append(pane);
      const button=document.createElement('button');button.type='button';button.textContent=label;button.title=TAB_TITLES[k]||label;button.id='v3tab-'+k;button.dataset.renderTab=k;button.setAttribute('role','tab');button.setAttribute('aria-controls',pane.id);button.onclick=()=>{select(k);raise();};
      button.onkeydown=e=>{const keys=['ArrowRight','ArrowLeft','Home','End'];if(!keys.includes(e.key))return;e.preventDefault();let i=tabs.findIndex(t=>t[0]===k);i=e.key==='Home'?0:e.key==='End'?tabs.length-1:(i+(e.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;select(tabs[i][0]);nav.children[i].focus();};nav.append(button);
    }
    const less=document.createElement('button');less.type='button';less.className='quiet v3less';less.setAttribute('aria-controls',body.id='v3inspector-body-'+(++inspectorSeq));less.onclick=()=>{if(open)fold();else{select(now);raise();}};nav.append(less);
    const move=(node,to,external=false)=>{if(!node||!to||node===to||node.contains(to))return;if(external)origins.push([node,node.parentNode,node.nextSibling]);to.append(node);};
    move($('.v3modes'),header);move($('.v3current'),header);move($('.v3greset'),$('.v3current'));
    move($('.v3surface-controls'),basic);move($('#v3g-base')?.parentNode,basic);move($('.v3pals'),basic);
    for(const q of ['.v3scenes','#v3g-material','#v3g-light','#v3g-advanced','#v3g-library']){let n=$(q);if(n?.matches('select'))n=n.closest('.v3grow');move(n,panes.appearance);}
    const outline=$('#v3g-outline')?.closest('details');move(outline,panes.appearance);
    move($('#v3g-quality-note'),panes.rendering);move($('#v3g-quality')?.closest('.v3grow'),panes.rendering);move($('#v3g-note'),panes.rendering);move($('#v3g-motion')?.closest('.v3grow'),panes.rendering);move($('#v3g-raytracing'),panes.rendering);
    for(const key of ['exposure','contrast','saturation'])move($('#v3g-'+key)?.closest('.v3grow'),panes.appearance);
    move($('#v3g-figure'),panes.depth);
    const legacyTitle=document.createElement('h4');legacyTitle.className='v3scenes-title';legacyTitle.textContent='Other looks';panes.appearance.append(legacyTitle);move($('.v3scenes'),panes.appearance);move($('#v3g-library'),panes.appearance);
    const flatten=()=>root.querySelectorAll('details').forEach(d=>{d.open=true;d.classList.add('v3flat');const summary=d.querySelector(':scope > summary');if(summary){summary.tabIndex=-1;summary.onclick=e=>e.preventDefault();}});
    flatten();show(now);if(open)select(now);
    return {select,fold,refit:fitBody,fitWidth(){fitWidth();},get open(){return open;},footer,organize(controls,toolsPanel){
      if(organized||!controls)return;organized=true;
      if(!drawer){
      // Model report has already bound and relocated its native groups before this call.
      for(const d of [...controls.querySelectorAll('.mvp > details[data-fs]')])if(d!==root)move(d,['depth','cross'].includes(d.dataset.fs)?panes.depth:panes.scene,true);
      const threshold=controls.querySelector('#v3l')?.closest('.v3one');
      if(threshold){move(controls.querySelector('#v3hist'),panes.scene,true);move(threshold,basic,true);basic.prepend(threshold);}
      const mapChoice=controls.querySelector('#v3m');
      if(mapChoice&&mapChoice.options.length>1){const row=mapChoice.closest('.v3one');move(row,basic,true);basic.prepend(row);}
      if(toolsPanel&&!toolsPanel.contains(root))move(toolsPanel,panes.tools,true);
      const video=toolsPanel?.querySelector('#v3vid');
      if(video){const turn=video.closest('.v3tool');move(video.closest('.v3trow'),footer,true);video.textContent='Export video';video.title='WebM recording. Uses shown or white background; PNG supports transparent backgrounds.';for(const id of ['#v3vn','#v3vb'])move(turn?.querySelector(id),footer,true);}
      const oldTransparency=controls.querySelector('#motr')?.closest('.mvp-r');
      if(oldTransparency){const wasHidden=oldTransparency.hidden;oldTransparency.hidden=true;cleanups.push(()=>{oldTransparency.hidden=wasHidden;});}
      const oldExport=controls.querySelector('#v3s')?.parentNode;
      if(oldExport){const hidden=oldExport.hidden;oldExport.hidden=true;cleanups.push(()=>{oldExport.hidden=hidden;});move(oldExport,footer,true);}
      const more=controls.querySelector('details[data-fs="look"]');if(more&&!root.contains(more))move(more,panes.scene,true);
      for(const node of [...controls.children])if(node!==root&&!node.contains(root)&&node!==toolsPanel&&!node.classList.contains('v3resizer'))move(node,panes.scene,true);
      }
      flatten();
      const workspace=controls.closest('.mr-ws')||controls.closest('.v3');
      if(workspace){
        const model=workspace.classList.contains('mr-ws'),variable=model?'--mr-side':'--v3-inspector-width';workspace.classList.add('v3-inspector-workspace');if(model)workspace.classList.add('v3-inspector-model');if(drawer)workspace.classList.add('v3-drawer-page');
        // want = the width the user chose (kept); width = want bounded by the workspace now. Keeping the bounded width
        // made one visit in a narrow window shrink the panel for good.
        // (the drawer's page: the panel holds the scientific controls only, a little narrower by default)
        const first=drawer?340:400;
        let want=Math.max(320,Math.min(600,Number(pref('inspector-width',first))||first)),width=want;
        const docked=()=>workspace.classList.contains('v3-rendering-open')&&!workspace.classList.contains('v3-rendering-narrow')&&!workspace.classList.contains('v3-stacked')?drawerWidth(workspace.clientWidth):0;
        const bounded=v=>Math.max(320,Math.min(600,Math.round(v),Math.max(320,workspace.clientWidth-VIEW_ALONE-docked())));
        const fit=()=>{width=bounded(want);workspace.style.setProperty(variable,width+'px');separator.setAttribute('aria-valuenow',String(width));};
        fitWidth=()=>{if(workspace.clientWidth>650)fit();};
        const setWidth=v=>{want=Math.max(320,Math.min(600,Math.round(v)));keep('inspector-width',want);fit();};
        const separator=document.createElement('div');separator.className='v3resizer';separator.tabIndex=0;separator.setAttribute('role','separator');separator.setAttribute('aria-label',drawer?'Side panel width':'Rendering panel width');separator.setAttribute('aria-orientation','vertical');separator.setAttribute('aria-valuemin','320');separator.setAttribute('aria-valuemax','600');workspace.append(separator);fit();
        let drag=null;
        const stop=()=>{drag=null;separator.classList.remove('dragging');};
        separator.onpointerdown=e=>{if(e.button!==0)return;drag=[e.clientX,width];separator.setPointerCapture(e.pointerId);separator.classList.add('dragging');e.preventDefault();};
        separator.onpointermove=e=>{if(drag)setWidth(drag[1]+drag[0]-e.clientX);};separator.onpointerup=stop;separator.onpointercancel=stop;
        separator.onkeydown=e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();setWidth(e.key==='Home'?320:e.key==='End'?600:width+(e.key==='ArrowLeft'?20:-20));};
        const resize=new ResizeObserver(()=>{if(workspace.clientWidth>650)fit();});resize.observe(workspace);
        cleanups.push(()=>{resize.disconnect();stop();separator.remove();workspace.classList.remove('v3-inspector-workspace','v3-inspector-model','v3-drawer-page');});
      }
    },dispose(){for(const fn of cleanups)fn();for(const [node,parent,next] of origins.reverse())if(parent)parent.insertBefore(node,next?.parentNode===parent?next:null);}};
  }

  const appearances = new WeakMap();

  // opts.ns: a prefix of this panel's remembered looks (a scene that is not a map keeps its own); opts.kind 'molecules':
  // the map's own rows hidden (CSS .v3g-molecules) and the first look Soft occlusion
  function graphicsControls(viewer, panel, opts = {}) {
    if (!viewer.setGraphics) return () => {};
    const ns = opts.ns || '', mine = k => ns + k;
    const V = window.CelerisVolume;
    // the look a browser that has none remembered starts in: Soft occlusion, Crisp on model pages (opts.firstMode)
    const firstMode = opts.firstMode && Object.hasOwn(V.RENDER_MODES, opts.firstMode) ? opts.firstMode : 'high';
    const details = document.createElement('details'); details.className = 'v3tool v3graphics' + (opts.kind ? ' v3g-' + opts.kind : '') + (opts.drawer ? ' v3g-drawer' : ''); details.open = true;
    const validStyle = k => typeof k === 'string' && Object.hasOwn(V.STYLES, k);
    const style = k => validStyle(k) ? V.STYLES[k] : V.STYLES.studio;
    const controls = panel.closest('.ctl');
    const resolution = controls?.querySelector('#v3c2');
    let resolutionOn = false, last = null, migrateModelLook = '';
    const resolutionUI = () => {
      viewer.setColor(resolutionOn);
      if (resolution) resolution.checked = resolutionOn;
      const ramp = controls?.querySelector('#v3r');
      if (ramp) ramp.style.display = resolutionOn ? '' : 'none';
    };
    const modelRecipe = k => ({look: k === 'inspect' ? 'coot' : 'bright', mode: k === 'inspect' ? 'sticks' : 'ribbon',
      colorBy: k === 'inspect' ? 'element' : 'chain', width: k === 'inspect' ? 0.75 : 1,
      surface: k === 'inspect' ? 'mesh' : 'transparent', transparency: k === 'model' ? 0.8 : 0.65});
    const recipe = k => ({style: k, colorByResolution: k === 'localres' && !!resolution, light: style(k).light, outline: style(k).outline, colors: {base: '', bg: ''},
      graphics: V.graphicsSettings({quality: viewer.graphics.quality, ao: k === 'sculpture' ? 1.2 : 0.85,
        shadow: k === 'cinematic' ? 0.8 : 0.55, softness: 1.7, ambient: 1.08, key: 0.85,
        outlineWidth: 0.75, specular: 0.8}), model: modelRecipe(k)});
    let binding = null, busy = false, current = 'studio', activeMode = null, reference = null, undo = null, pendingModel = null;
    const read = (k, fallback) => { try { return JSON.parse(pref(k, 'null')) ?? fallback; } catch (e) { return fallback; } };
    let saved = read(mine('scenes'), []);
    if (!Array.isArray(saved)) saved = [];
    saved = saved.filter(x => x && typeof x.name === 'string' && x.scene && validStyle(x.scene.style)).slice(0, 12);
    // looks saved before rt-quality keep the tracer they were made with (volume.js migrateGraphics: key_dome lights, tone,
    // numbers, no denoiser); appearance records are version 2 since
    const migrate = sc => sc && sc.graphics ? {...sc, graphics: V.migrateGraphics(sc.graphics)} : sc;
    saved = saved.map(x => ({...x, scene: migrate(x.scene)}));
    const ranges = [
      ['ao', 'AO strength', 0, 2, 0.05, 'Darken contacts and pockets; 0 turns ambient occlusion off.'],
      ['radius', 'AO radius', 0.25, 3, 0.05, 'Small values show nearby contacts; larger values emphasize broader cavities.'],
      ['shadow', 'Shadows', 0, 1, 0.05, 'Strength of directional shadows in Full lighting.'],
      ['softness', 'Softness', 0.25, 3, 0.05, 'Width of the map shadow penumbra.'],
      ['azimuth', 'Light angle', -180, 180, 5, 'Move the key light around the view.'],
      ['elevation', 'Light height', 5, 85, 1, 'Raise or lower the key light.'],
      ['ambient', 'Ambient light', 0.25, 2, 0.05, 'Light from all around; brighten dark regions.'],
      ['key', 'Key light', 0, 2, 0.05, 'Intensity of the directional light.'],
      ['specular', 'Highlights', 0, 2, 0.05, '0 gives a matte finish; higher values add shine.'],
      ['outlineWidth', 'Outline width', 0.5, 4, 0.25, 'Outline width in screen pixels.'],
      ['outlineSensitivity', 'Edge threshold', 0.002, 0.05, 0.002, 'Lower values outline smaller depth differences.'],
      ['outlineTint', 'Outline own colour', 0, 1, 0.05, 'Draw each outline in its surface\'s own darker colour instead of the outline colour.']
    ];
    const figureRanges = [
      ['dof', 'Depth of field', 0, 1, 0.05, 'Defocus surfaces away from the focus plane; 0 disables it.'],
      ['focusA', 'Focus offset Å', -100, 100, 0.5, 'Moves the focus plane from the focus point (the centred residue, or a point picked with Ctrl + click or Focus here): negative toward you, positive away, in Å.'],
      ['focusRangeA', 'Sharp depth Å', 0, 100, 0.5, 'Depth kept sharp about the focus plane, in Å (0: an older look\'s own, relative to the map box).'],
      ['blur', 'Soft focus', 0, 12, 0.5, 'Uniform image blur in screen pixels; does not alter map data.'],
      ['fog', 'Fog strength', 0, 1, 0.05, 'Fade distant surfaces toward the background colour.'],
      ['fogStart', 'Fog start', -1, 1, 0.05, 'Depth where fog begins, relative to the view centre.'],
      ['exposure', 'Exposure', -2, 2, 0.1, 'Brightness in photographic stops.'],
      ['contrast', 'Contrast', 0.5, 2, 0.05, 'Image contrast, with 1 unchanged.'],
      ['saturation', 'Saturation', 0, 2, 0.05, '0 for greyscale, 1 for original colours.'],
      ['fov', 'Field of view', 5, 100, 1, 'Vertical field of view in degrees (58 by default); narrower flattens the perspective, the centre keeps its size.']
    ];
    const rayRanges = [
      ['rtDenoise','Denoise',0,1,0.05,'Edge-aware filtering of the traced picture, guided by its normals, depths and colours; it fades as samples gather. 0 shows the raw samples.'],
      ['rtAoRadius','Occlusion reach (Å)',0,200,1,'How far a crevice looks for what hides the surroundings; 0 is unlimited.'],
      ['rtAoStrength','Occlusion strength',0,1,0.05,'How dark occluded crevices get; 1 is physical.'],
      ['rtRoughness','Roughness',0.04,1,0.01,'Matte at 1; smaller values give sharper reflections (with reflectivity above 0).'],
      ['rtReflectivity','Reflectivity',0,1,0.01,'Surface reflectance: 0 is matte (no highlight), 0.04 a typical dielectric.'],
      ['rtLightSize','Light size',0,0.5,0.01,'Angular radius of the key light, in radians: larger gives softer shadows.'],
      ['rtEnvironment','Environment',0,2,0.05,'Intensity of the surrounding studio illumination.'],
      ['rtFill','Fill light',0,4,0.05,'The fill light (opposite the key, low) relative to the key light.'],
      ['rtRim','Rim light',0,4,0.05,'The rim light (behind the scene) relative to the key light.']
    ];
    // the volumetric media (studio-volumetric): the map's density as a cloud, a haze with light shafts; each
    // block shown only while its medium is on (v3dep)
    const cloudRanges = [
      ['rtCloudDensity','Cloud density',0,10,0.05,'How opaque the cloud is: the optical depth of 10 Å of density at the top of its range.'],
      ['rtCloudLo','Cloud from',0,2,0.01,'The density where the cloud begins, as a fraction of the contour level.'],
      ['rtCloudHi','Cloud full at',0.05,4,0.01,'The density where the cloud is thickest, as a fraction of the contour level (1 is the surface).'],
      ['rtCloudG','Cloud anisotropy',-0.9,0.9,0.05,'How the cloud scatters light: 0 evenly, above 0 forward (it glows when lit from behind).']
    ];
    const hazeRanges = [
      ['rtHazeDensity','Haze density',0,4,0.05,'How thick the haze is: its optical depth across the particle.'],
      ['rtHazeG','Haze anisotropy',-0.9,0.9,0.05,'How the haze scatters light: above 0 forward, bright toward a light behind the scene.']
    ];
    // specks (studio-specks): tiny particles about the scene that glow or reflect the lights
    const speckRanges = [
      ['rtSpeckAmount','Speck amount',0,4,0.05,'How many specks: 1 is about 3000 in the region.'],
      ['rtSpeckSize','Speck size',0.1,40,0.1,'Their mean diameter in pixels of the view, a soft glow at half its peak (each 0.5 - 1.5 times it; the Studio and the graphics command can give it in Å).'],
      ['rtSpeckGlow','Glowing share',0,1,0.05,'The share of specks that glow; the others reflect the lights (they sparkle when lit from behind).'],
      ['rtSpeckBright','Speck brightness',0,20,0.1,'How bright the glowing specks are (and the light they cast).'],
      ['rtSpeckLight','Speck light',0,50,0.5,'The light the glowing specks cast on the scene, times their glow: 0 none, 1 as much as specks that bright would cast (little: they are small), 10 by default.']
    ];
    const row = ([k, label, min, max, step, title]) => `<div class="v3grow"><label for="v3g-${k}" title="${title}">${label}</label><input id="v3g-${k}" data-graphic="${k}" type="range" min="${min}" max="${max}" step="${step}" title="${title}"><input class="v3value" id="v3g-${k}-value" data-graphic-number="${k}" type="number" min="${min}" max="${max}" step="${step}" aria-label="${label} value"></div>`;
    // Schematic previews use the same material/background colours as the real scene.
    const presets = ['studio', 'sculpture', 'model', 'paper', 'cinematic', 'inspect'];
    details.innerHTML = `<summary>Rendering</summary>
      <div class="v3surface-controls"><h4>Density surface</h4><div class="v3grow"><label for="v3g-surface">Surface</label><select id="v3g-surface" class="v3gselect"><option value="solid">Solid</option><option value="transparent">Transparent</option><option value="mesh">Mesh</option></select></div>
      <div class="v3grow"><label for="v3g-meshLayers">Mesh layers</label><select id="v3g-meshLayers" class="v3gselect" title="a mesh's lines: every layer, front and back (Coot), or the front layer only - the lines on the surface you see (for figures)"><option value="all">All layers</option><option value="front">Front layer only</option></select></div>
      <div class="v3grow"><label for="v3g-transparency">Transparency</label><input id="v3g-transparency" type="range" min="0" max="90" step="5"><input id="v3g-transparency-value" class="v3value" type="number" min="0" max="90" step="5" aria-label="Map transparency percent"></div><p id="v3g-opacity-note" class="muted"></p></div>
      <div class="v3modes" role="group" aria-label="Rendering mode">${Object.entries(V.RENDER_MODES).map(([k,p])=>`<button type="button" data-render-mode="${k}" aria-pressed="false" title="${esc(p.description)}">${esc(p.label)}</button>`).join('')}</div>
      <div class="v3scenes" role="group" aria-label="Scene presets">${presets.map(k => `<button type="button" data-scene="${k}" aria-pressed="false" title="${esc(style(k).title)}"><span class="v3preview" aria-hidden="true" style="--scene-bg:${style(k).bg};--scene-map:${style(k).base}"><i></i><i></i><i></i></span><span>${k === 'paper' ? 'Publication' : esc(style(k).label)}</span></button>`).join('')}</div>
      <div class="v3current"><span id="v3g-current" aria-live="polite"></span><button type="button" class="quiet" id="v3g-undo" disabled>Undo</button></div>
      <p class="muted" id="v3g-quality-note">The look buttons above set these; changing one marks the look modified.</p>
      <div class="v3grow"><label for="v3g-quality" title="sampling while you turn the map and when it rests">Interactive</label><select class="v3gselect" id="v3g-quality"><option value="auto">Auto · smooth interaction</option><option value="fast">Fast</option><option value="high">High</option><option value="ultra">Ultra · best export</option></select></div>
      <p class="muted" id="v3g-note"></p>
      <div class="v3grow"><label for="v3g-motion" title="what gives way while you turn or zoom the map and the frames are slow">While moving</label><select class="v3gselect" id="v3g-motion"><option value="sharp">Keep every pixel</option><option value="auto">Fewer pixels when slow</option><option value="coarse">Always coarse</option></select></div>
      <details id="v3g-material"><summary>Map colours</summary>
        <div class="v3grow"><label for="v3g-style">Material</label><select id="v3g-style" class="v3gselect">${Object.entries(V.STYLES).filter(([, v]) => !v.needs || resolution).map(([k, v]) => `<option value="${k}">${esc(v.label)}</option>`).join('')}</select></div>
        <div class="v3trow"><label for="v3g-base">Map</label><input id="v3g-base" type="color"><label for="v3g-bg">Background</label><input id="v3g-bg" type="color"></div>
        <div class="v3pals" role="group" aria-label="Colour palettes">${V.PALETTES.map((p, i) => `<button type="button" data-palette="${i}" title="${esc(p.name)}" aria-label="${esc(p.name)}" style="--pb:${p.bg};--pm:${p.base}"></button>`).join('')}</div>
      </details>
      <div class="v3grow"><label for="v3g-light">Lighting</label><select class="v3gselect" id="v3g-light"><option value="simple">Simple</option><option value="soft">Soft · cavity shading</option><option value="full">Studio · soft shadows</option></select></div>
      <details id="v3g-advanced"><summary>Advanced lighting</summary><div class="v3lightp" role="group" aria-label="Lighting presets" style="display:flex;flex-wrap:wrap;gap:4px;margin:4px 0">${Object.entries(V.LIGHT_PRESETS || {}).map(([k, p]) => `<button type="button" data-light-preset="${k}">${esc(p.label)}</button>`).join('')}</div><div id="v3g-lpad" title="Drag the dot to place the key light: the centre is above the scene, the bottom edge toward you"></div>${ranges.slice(0, 9).map(row).join('')}</details>
      <details><summary>Outlines</summary><label class="tog"><input type="checkbox" id="v3g-outline"> Show outlines</label><div class="v3dep" id="v3g-outline-more">${ranges.slice(9).map(row).join('')}<div class="v3trow"><label for="v3g-outlineColor">Colour</label><input id="v3g-outlineColor" type="color" value="#000000"></div></div></details>
      <details id="v3g-figure"><summary>Figure settings</summary><p class="muted">Depth of field focuses on the centred residue, or on a point picked with Ctrl (⌘) + click or Focus here.</p><div class="v3grow v3g-focusrow"><span id="v3g-focusat" class="muted">focus: the centre</span><button type="button" id="v3g-focushere" class="quiet" aria-pressed="false" title="the next click on the view sets the focus there (an atom, else the map's surface); Ctrl (⌘) + click does it at once">Focus here</button><button type="button" id="v3g-focuscentre" class="quiet" title="the focus back on the centred residue (the centre of rotation)">Centre</button></div>${figureRanges.map(row).join('')}<div class="v3grow"><label for="v3g-projection">Projection</label><select id="v3g-projection" class="v3gselect"><option value="perspective">Perspective</option><option value="orthographic">Orthographic</option></select></div><details id="v3g-raytracing"><summary>Ray tracing</summary>
        <div class="v3grow"><label for="v3g-raytrace">Ray tracing</label><select id="v3g-raytrace" class="v3gselect"><option value="off">Off · interactive</option><option value="progressive">Progressive · refine when still</option></select></div>
        <div class="v3dep" id="v3g-rt-more"><div class="v3grow"><label for="v3g-rtQuality" title="samples, bounces and denoising for a use">Quality</label><select id="v3g-rtQuality" class="v3gselect"><option value="preview">Preview · 32 samples</option><option value="figure">Figure · 128, denoised</option><option value="poster">Poster · 1024</option><option value="custom">Custom</option></select></div>
        <div class="v3grow"><label for="v3g-rtSamples">Samples</label><input id="v3g-rtSamples" class="v3value" type="number" min="1" max="16384" step="1" aria-label="Samples per pixel"></div>
        <div class="v3grow"><label for="v3g-rtBounces">Bounces</label><select id="v3g-rtBounces" class="v3gselect"><option value="1">1 indirect bounce</option><option value="2">2 indirect bounces</option></select></div>
        <div class="v3grow"><label for="v3g-rtLights" title="lights fixed to the camera; the key light follows Advanced lighting's direction">Lights</label><select id="v3g-rtLights" class="v3gselect"><option value="studio">Key, fill and rim (default)</option><option value="soft">Overcast: few shadows</option><option value="sun">Sun: one hard light</option><option value="key_dome">One key light and a sky dome</option></select></div>
        <div class="v3grow"><label for="v3g-rtMaterial">Material</label><select id="v3g-rtMaterial" class="v3gselect"><option value="matte">Matte</option><option value="satin">Satin</option><option value="glossy">Glossy</option><option value="">Custom</option></select></div>
        <div class="v3grow"><label for="v3g-rtTone" title="how traced light becomes screen colour">Tone</label><select id="v3g-rtTone" class="v3gselect"><option value="filmic">Filmic · true colours</option><option value="exponential">Exponential: flattened highlights</option></select></div>
        ${rayRanges.map(row).join('')}
        <div class="v3grow"><label for="v3g-rtCloud" title="The map's density shown as a scattering cloud, about the contour surface or without it.">Density cloud</label><select id="v3g-rtCloud" class="v3gselect"><option value="off">Off</option><option value="surface">About the surface</option><option value="alone">Cloud alone</option></select></div>
        <div class="v3dep" id="v3g-cloud-more">${cloudRanges.map(row).join('')}<div class="v3trow"><label for="v3g-rtCloudOwn" title="The cloud in the map's own colour (or its colouring, such as local resolution).">Map's colour</label><input type="checkbox" id="v3g-rtCloudOwn"><label for="v3g-rtCloudColor">Cloud colour</label><input id="v3g-rtCloudColor" type="color" value="#cfd8e6"></div></div>
        <div class="v3grow"><label for="v3g-rtHaze" title="A thin haze around the scene, lit by the lights: the scene's shadows in it show as light shafts. Clearest with the Sun lights and a small light behind the scene.">Light shafts</label><select id="v3g-rtHaze" class="v3gselect"><option value="off">Off</option><option value="on">On · haze</option></select></div>
        <div class="v3dep" id="v3g-haze-more">${hazeRanges.map(row).join('')}<div class="v3trow"><label for="v3g-rtHazeColor">Haze colour</label><input id="v3g-rtHazeColor" type="color" value="#ffffff"></div></div>
        <div class="v3grow"><label for="v3g-rtSpecks" title="Tiny particles floating about the scene, like dust in a light beam: some glow, the others catch the lights. Out of focus (depth of field) they become soft discs.">Specks</label><select id="v3g-rtSpecks" class="v3gselect"><option value="off">Off</option><option value="on">On · floating specks</option></select></div>
        <div class="v3dep" id="v3g-specks-more">${speckRanges.map(row).join('')}<div class="v3grow"><label for="v3g-rtSpeckSpread">Spread</label><select id="v3g-rtSpeckSpread" class="v3gselect"><option value="haze">In the haze layer</option><option value="shell">Shell about the map</option></select></div><div class="v3trow"><label for="v3g-rtSpeckOwn" title="The light's colour: glowing specks the haze's colour, reflecting ones white.">Light's colour</label><input type="checkbox" id="v3g-rtSpeckOwn"><label for="v3g-rtSpeckColor">Speck colour</label><input id="v3g-rtSpeckColor" type="color" value="#ffc98a"></div></div>
        <p id="v3g-rt-status" class="muted" role="status"></p>
        <p class="muted" title="Uses the loaded map resolution. Depth of field sets the lens aperture and Focus plane its focus (placed molecules: the screen pass's depth of field). Video uses the interactive renderer.">Maps (solid, transparent or mesh), maps with their atomic model and placed molecules. Comparisons, cuts, slabs and sections use the interactive renderer. The picture stays sharp while you turn it and refines when it rests.</p></div>
      </details><button type="button" id="v3g-clear-figure" class="quiet">Clear figure effects</button></details>
      <details id="v3g-library"><summary>Saved looks</summary><div id="v3g-saved" class="v3saved"></div><div class="v3trow"><input id="v3g-name" type="text" maxlength="40" placeholder="Name this look" aria-label="Look name"><button type="button" id="v3g-save">Save look</button></div><p class="muted" id="v3g-save-note" aria-live="polite"></p></details>
      <button type="button" class="quiet v3greset">Reset mode</button>`;
    panel.prepend(details);
    const $ = s => details.querySelector(s);
    const layout=inspectorLayout(viewer,details);
    const capture = () => ({mapSurface:viewer.surface,renderMode:activeMode,style: viewer.state.style, colorByResolution: resolutionOn, light: viewer.state.light, outline: !!viewer.state.outline,
      colors: {...viewer.colors.own}, graphics: viewer.graphics, model: binding ? binding.get() : pendingModel});
    const canonical=value=>Array.isArray(value)?value.map(canonical):value&&typeof value==='object'?Object.fromEntries(Object.keys(value).sort().filter(k=>value[k]!==undefined).map(k=>[k,canonical(value[k])])):value;
    const signature = x => {
      const graphics=V.graphicsSettings(x.graphics);delete graphics.quality;
      return JSON.stringify(canonical({...x,mapSurface:x.mapSurface||{mode:'mesh',transparency:0},renderMode:Object.hasOwn(V.RENDER_MODES,x.renderMode)?x.renderMode:null,
        colorByResolution:!!x.colorByResolution,outline:!!x.outline,colors:{base:x.colors?.base||'',bg:x.colors?.bg||''},graphics,
        model:x.model?{...x.model,material:x.model.material||'soft'}:null}));
    };
    const store = () => {
      keep(mine('graphics'), JSON.stringify(viewer.graphics));
      keep(mine('appearance'), JSON.stringify({version: 2, current, scene: capture(), reference}));
    };
    const traceNote=()=>{
      const r=viewer.raytrace;if(!r)return;
      const message=r.active ? `Refining ${r.samples} / ${r.target} samples${r.samples===r.target?' · ready':''}.${r.note?' '+r.note:''}` : r.screenNote || r.reason;
      const el=$('#v3g-rt-status');if(el.textContent!==message)el.textContent=message;
    };
    const surfaceState=()=>binding?{mode:binding.get().surface,transparency:binding.get().transparency}:viewer.surface;
    const setSurface=(mode,transparency)=>{if(binding)binding.set({...binding.get(),surface:mode,transparency});else viewer.setSurface(mode,transparency);};
    let lightPad = null, lightPadBefore = null;
    const sync = () => {
      if (busy) return;
      const g = viewer.graphics;
      if (lightPad) lightPad.set(g.azimuth, g.elevation);
      const surface=surfaceState();$('#v3g-surface').value=surface.mode;$('#v3g-transparency').value=Math.round(surface.transparency*100);$('#v3g-transparency-value').value=Math.round(surface.transparency*100);
      $('#v3g-transparency').disabled=$('#v3g-transparency-value').disabled=surface.mode==='mesh';
      $('#v3g-meshLayers').value=g.meshLayers||'all';$('#v3g-meshLayers').closest('.v3grow').hidden=surface.mode!=='mesh';
      $('#v3g-opacity-note').textContent=surface.mode==='mesh'?'Mesh visibility is controlled by line width and depth cue.':g.raytrace==='progressive'&&surface.mode!=='solid'&&/opaque/.test(viewer.raytrace?.note||'')?'Drawn opaque while ray tracing with the model.': '';
      $('#v3g-transparency').title='0% is opaque; higher values reveal what lies behind the density';
      for(const k of ['raytrace','rtSamples','rtBounces','rtQuality','rtLights','rtTone','projection','rtCloud','rtHaze','rtSpecks','rtSpeckSpread']) $('#v3g-'+k).value=String(g[k]);
      $('#v3g-rtSpeckOwn').checked=!g.rtSpeckColor;$('#v3g-rtSpeckColor').disabled=!g.rtSpeckColor;if(g.rtSpeckColor)$('#v3g-rtSpeckColor').value=g.rtSpeckColor;
      $('#v3g-rtCloudOwn').checked=!g.rtCloudColor;$('#v3g-rtCloudColor').disabled=!g.rtCloudColor;if(g.rtCloudColor)$('#v3g-rtCloudColor').value=g.rtCloudColor;$('#v3g-rtHazeColor').value=g.rtHazeColor;
      $('#v3g-rtMaterial').value=Object.entries(V.RT_LOOKS).find(([k,m])=>k!=='classic'&&m.rtRoughness===g.rtRoughness&&m.rtReflectivity===g.rtReflectivity)?.[0]||'';
      const dep=(el,on)=>{if(el){el.classList.add('v3dep');el.hidden=!on;}}, rowOf=k=>$('#v3g-'+k)?.closest('.v3grow');
      dep($('#v3g-rt-more'),g.raytrace==='progressive');dep($('#v3g-outline-more'),!!viewer.state.outline);
      dep($('#v3g-cloud-more'),g.rtCloud!=='off');dep($('#v3g-haze-more'),g.rtHaze==='on');dep($('#v3g-specks-more'),g.rtSpecks==='on');
      for(const k of ['shadow','softness'])dep(rowOf(k),viewer.state.light==='full');
      for(const k of ['ao','radius'])dep(rowOf(k),viewer.state.light!=='simple');
      for(const k of ['focusA','focusRangeA'])dep(rowOf(k),g.dof>0||g.raytrace==='progressive');
      dep($('#v3g-focushere')?.closest('.v3grow'),g.dof>0||g.raytrace==='progressive');
      if($('#v3g-focusat'))$('#v3g-focusat').textContent=viewer.focusPicking?'click the view to focus there':viewer.focusPoint?'focus: a picked point':'focus: the centre';
      $('#v3g-focushere')?.setAttribute('aria-pressed',String(!!viewer.focusPicking));
      dep(rowOf('fogStart'),g.fog>0);
      traceNote();
      $('#v3g-quality').value = g.quality; $('#v3g-light').value = viewer.state.light;
      $('#v3g-style').value = viewer.state.style;
      $('#v3g-outline').checked = !!viewer.state.outline; $('#v3g-outlineColor').value = g.outlineColor;
      $('#v3g-base').value = viewer.colors.base; $('#v3g-bg').value = viewer.colors.bg;
      for (const [k] of [...ranges, ...figureRanges, ...rayRanges, ...cloudRanges, ...hazeRanges, ...speckRanges]) { const input = $(`[data-graphic="${k}"]`); input.value = g[k]; input.nextElementSibling.value = Number(g[k].toFixed(3)); }
      const modified = reference && signature(capture()) !== signature(reference);
      $('#v3g-current').textContent = (activeMode ? V.RENDER_MODES[activeMode].label : current === 'paper' ? 'Publication' : style(current).label) + (modified ? ' · modified' : '');
      details.querySelectorAll('[data-render-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.renderMode===activeMode)));
      details.querySelectorAll('[data-scene]').forEach(b => b.setAttribute('aria-pressed', b.dataset.scene === current && !modified ? 'true' : 'false'));
      $('#v3g-undo').disabled = !undo;
      $('#v3g-note').textContent = {auto: 'Detailed shading and smooth edges; lighter shading while turning only when the frames get slow.', fast: 'Lightweight rendering for large scenes.', high: 'Detailed contact shading and smooth edges.', ultra: 'Finest shading and supersampled edges.'}[g.quality];
      if (viewer.software && g.quality !== 'fast') $('#v3g-note').textContent += ' Software rendering: Fast may work better.';
      last = capture(); store();
    };
    const apply = (scene, remember = true) => {
      if (!scene || !validStyle(scene.style)) return;
      if (remember) undo = {scene: capture(), current, reference};
      busy = true;
      try {
        activeMode=Object.hasOwn(V.RENDER_MODES,scene.renderMode)?scene.renderMode:null;
        const name = scene.style === 'localres' && !resolution ? 'studio' : scene.style;
        viewer.setColors({base: '', bg: ''}); viewer.setStyle(name);
        resolutionOn = !!resolution && !!scene.colorByResolution; resolutionUI();
        viewer.setColors(scene.colors || {}); viewer.setLighting(scene.light); viewer.setOutlines(scene.outline);
        viewer.setGraphics(V.graphicsSettings(scene.graphics || {}));
        if(!binding)viewer.setSurface(scene.mapSurface?.mode||'solid',scene.mapSurface?.transparency||0);
        pendingModel = scene.model || modelRecipe(scene.style);
        if (binding) binding.set(pendingModel);
      } finally { busy = false; }
      sync();
    };
    const choose = k => {
      const old = {scene: capture(), current, reference};
      migrateModelLook = ''; activeMode=null; current = k; apply(recipe(k), false); reference = capture(); undo = old; sync();
    };
    const modeScene=k=>{
      const mode=V.renderMode(k),old=capture();
      return {...old,renderMode:k,style:mode.style,light:mode.light,outline:mode.outline,colors:{...old.colors,...mode.colors},graphics:mode.graphics,
        model:{...(old.model||modelRecipe(mode.style)),...mode.model}};
    };
    const chooseMode=k=>{
      const old={scene:capture(),current,reference};migrateModelLook='';current=V.renderMode(k).style;
      apply(modeScene(k),false);reference=capture();undo=old;sync();if(layout.open)layout.select(k==='fancy'?'rendering':['build','coot'].includes(k)?'scene':'appearance');
    };
    const edit = fn => { undo = {scene: capture(), current, reference}; fn(); sync(); };
    const library = () => {
      $('#v3g-saved').innerHTML = saved.map((x, i) => `<div><button type="button" data-saved-scene="${i}">${esc(x.name)}</button><button type="button" class="quiet" data-delete-scene="${i}" aria-label="Delete ${esc(x.name)}">×</button></div>`).join('') || '<p class="muted">Save an appearance to reuse it on another map.</p>';
      details.querySelectorAll('[data-saved-scene]').forEach(b => b.onclick = () => { const x = saved[+b.dataset.savedScene]; const old = {scene: capture(), current, reference}; current = x.scene.style; apply(x.scene, false); reference = capture(); undo = old; sync(); });
      details.querySelectorAll('[data-delete-scene]').forEach(b => b.onclick = () => { saved.splice(+b.dataset.deleteScene, 1); keep(mine('scenes'), JSON.stringify(saved)); library(); });
    };
    details.querySelectorAll('[data-scene]').forEach(b => b.onclick = () => choose(b.dataset.scene));
    // lighting presets and the key light's dome (lightpad.js): direction shared by the regular renderer and the tracer
    details.querySelectorAll('[data-light-preset]').forEach(b => b.onclick = () => { const p = V.LIGHT_PRESETS[b.dataset.lightPreset]; if (p) edit(() => { viewer.setLighting(p.light); viewer.setGraphics(p.graphics); }); });
    if (window.CelerisLightPad && $('#v3g-lpad')) {
      lightPad = window.CelerisLightPad.create($('#v3g-lpad'), {
        onInput: (a, e) => { if (!lightPadBefore) lightPadBefore = {scene: capture(), current, reference}; viewer.setGraphics({azimuth: a, elevation: e}); },
        onChange: () => { undo = lightPadBefore || undo; lightPadBefore = null; sync(); }});
    }
    details.querySelectorAll('[data-render-mode]').forEach(b=>b.onclick=()=>chooseMode(b.dataset.renderMode));
    details.querySelectorAll('[data-graphic-number]').forEach(n=>n.onchange=()=>edit(()=>viewer.setGraphics({[n.dataset.graphicNumber]:Number(n.value)})));
    // (the user's own choice: remembered for the next map opened - V.surfacePref; the default is the mesh)
    $('#v3g-surface').onchange=e=>edit(()=>{const t=e.target.value==='transparent'?Math.max(surfaceState().transparency,0.65):0;V.rememberSurface&&V.rememberSurface(e.target.value,t,viewer.surfaceContext);setSurface(e.target.value,t);});
    const opacity=element=>edit(()=>{const t=Math.max(0,Math.min(90,Number(element.value)||0))/100;V.rememberSurface&&V.rememberSurface(t>0?'transparent':'solid',t,viewer.surfaceContext);setSurface(t>0?'transparent':'solid',t);});
    $('#v3g-transparency').oninput=e=>opacity(e.target);$('#v3g-transparency-value').onchange=e=>opacity(e.target);
    if ($('#v3g-focushere')) $('#v3g-focushere').onclick = () => viewer.pickFocus && viewer.pickFocus(!viewer.focusPicking);
    if ($('#v3g-focuscentre')) $('#v3g-focuscentre').onclick = () => viewer.setFocusPoint && viewer.setFocusPoint(null);
    $('#v3g-clear-figure').onclick = () => edit(() => { const defaults = V.graphicsSettings(); viewer.setGraphics(Object.fromEntries(['focus','focusRange',...figureRanges.map(([k])=>k),...rayRanges.map(([k])=>k),...cloudRanges.map(([k])=>k),...hazeRanges.map(([k])=>k),...speckRanges.map(([k])=>k),'raytrace','rtSamples','rtBounces','rtQuality','rtLights','rtTone','rtQmc','projection','rtCloud','rtCloudColor','rtHaze','rtHazeColor','rtSpecks','rtSpeckColor','rtSpeckSpread','rtSpeckUnit','rtSpeckSeed'].map(k=>[k,defaults[k]]))); });
    for(const k of ['raytrace','rtSamples','rtBounces','rtQuality','rtLights','rtTone','projection','meshLayers','rtCloud','rtHaze','rtSpecks','rtSpeckSpread']) $('#v3g-'+k).onchange=e=>edit(()=>viewer.setGraphics({[k]:['rtSamples','rtBounces'].includes(k)?Math.round(+e.target.value):e.target.value}));
    $('#v3g-rtMaterial').onchange=e=>{const m=V.RT_LOOKS[e.target.value];if(m)edit(()=>viewer.setGraphics(m));};
    $('#v3g-quality').onchange = e => edit(() => viewer.setGraphics({quality: e.target.value}));
    if ($('#v3g-motion') && viewer.setMotion) { $('#v3g-motion').value = viewer.motion; $('#v3g-motion').onchange = e => viewer.setMotion(e.target.value); }
    $('#v3g-light').onchange = e => edit(() => viewer.setLighting(e.target.value));
    $('#v3g-style').onchange = e => edit(() => { viewer.setStyle(e.target.value); resolutionOn = e.target.value === 'localres' && !!resolution; resolutionUI(); });
    details.querySelectorAll('[data-graphic]').forEach(input => {
      let before;
      input.onpointerdown = () => { before = {scene: capture(), current, reference}; };
      input.oninput = () => { if (!before) before = {scene: capture(), current, reference}; undo = before; viewer.setGraphics({[input.dataset.graphic]: +input.value}); sync(); };
      input.onchange = () => { before = null; };
    });
    $('#v3g-outline').onchange = e => edit(() => viewer.setOutlines(e.target.checked));
    $('#v3g-outlineColor').oninput = e => edit(() => viewer.setGraphics({outlineColor: e.target.value}));
    $('#v3g-rtCloudOwn').onchange = e => edit(() => viewer.setGraphics({rtCloudColor: e.target.checked ? '' : $('#v3g-rtCloudColor').value}));
    $('#v3g-rtCloudColor').oninput = e => edit(() => viewer.setGraphics({rtCloudColor: e.target.value}));
    $('#v3g-rtHazeColor').oninput = e => edit(() => viewer.setGraphics({rtHazeColor: e.target.value}));
    $('#v3g-rtSpeckOwn').onchange = e => edit(() => viewer.setGraphics({rtSpeckColor: e.target.checked ? '' : $('#v3g-rtSpeckColor').value}));
    $('#v3g-rtSpeckColor').oninput = e => edit(() => viewer.setGraphics({rtSpeckColor: e.target.value}));
    $('#v3g-base').oninput = e => edit(() => viewer.setColors({base: e.target.value}));
    $('#v3g-bg').oninput = e => edit(() => viewer.setColors({bg: e.target.value}));
    details.querySelectorAll('[data-palette]').forEach(b => b.onclick = () => edit(() => viewer.setColors(V.PALETTES[+b.dataset.palette])));
    $('#v3g-undo').onclick = () => { if (!undo) return; const old = undo; const now = {scene: capture(), current, reference}; current = old.current; reference = old.reference; apply(old.scene, false); undo = now; sync(); };
    $('#v3g-save').onclick = () => {
      const name = $('#v3g-name').value.trim();
      if (!name) { $('#v3g-save-note').textContent = 'Enter a name for this look.'; $('#v3g-name').focus(); return; }
      saved = [{name, scene: capture()}, ...saved.filter(x => x.name !== name)].slice(0, 12);
      keep(mine('scenes'), JSON.stringify(saved)); library(); $('#v3g-save-note').textContent = `Saved “${name}” in this browser.`;
    };
    $('.v3greset').onclick = () => chooseMode(activeMode||'high');
    const resolutionChange = () => { resolutionOn = !!resolution.checked; sync(); };
    if (resolution) resolution.addEventListener('change', resolutionChange);
    const stored = read(mine('appearance'), null);
    // the map opens in the user's chosen style or the mesh (V.surfacePref), not in whatever the last page left behind
    // a first visit on a software renderer (SwiftShader, no GPU) starts at Fast: Auto's resting passes take seconds a frame there
    const firstQuality = viewer.software ? 'fast' : 'auto';
    const opening = () => { const p = V.surfacePref ? V.surfacePref(viewer.surfaceContext) : {mode: 'solid', transparency: 0}; return {mode: p.mode, transparency: p.transparency}; };
    if (stored?.scene) stored.scene.mapSurface = opening();
    if (stored?.version === 1 && stored.scene) { stored.scene = migrate(stored.scene); stored.reference = migrate(stored.reference); stored.version = 2; }
    // the reference opens in the same style: the opening style is not a change of the look (an older record without mapSurface
    // read as the mesh against a map opened solid and showed "modified")
    if (stored?.scene && stored.reference) stored.reference.mapSurface = {...stored.scene.mapSurface};
    if (stored?.version === 2 && stored.scene && validStyle(stored.scene.style)) {
      current = validStyle(stored.current) ? stored.current : stored.scene.style;
      apply(stored.scene, false); reference = stored.reference || capture();
    } else if (ns) {
      const first = modeScene(firstMode); first.graphics = V.graphicsSettings(V.migrateGraphics(read(mine('graphics'), null)) || {quality: firstQuality}, first.graphics);
      first.mapSurface = opening();
      apply(first, false); reference = capture();
    } else {
      // Migrate prior browser preferences, retaining legacy materials and custom colours.
      const legacy = pref('style', ''); current = validStyle(legacy) && (legacy !== 'localres' || resolution) ? legacy : 'studio';
      try { const k = localStorage.getItem('celeris-mr-look'); if (['coot', 'cootchain', 'classic', 'dim_rim', 'bright'].includes(k)) migrateModelLook = k === 'classic' ? 'dim_rim' : k; } catch (e) {}
      const first = legacy ? recipe(current) : modeScene(firstMode); first.graphics = V.graphicsSettings(V.migrateGraphics(read('graphics', null)) || {quality: firstQuality}, first.graphics);
      if (legacy) { first.light = pref('light', style(current).light); first.outline = pref('outline', '0') === '1'; first.colors = {base: pref('base', ''), bg: pref('bg', '')}; }
      first.mapSurface = opening();
      apply(first, false); reference = capture();
    }
    const off = viewer.onGraphics(sync), offTrace=viewer.addFrame(traceNote); library(); sync();
    const control = {
      bindModel(model) {
        binding = model; busy = true;
        try { const sp = V.surfacePref ? V.surfacePref('model') : null;   // (a model's map: the user's choice on model pages, else the mesh)
          // a software renderer opens solid, as the page itself does: the look's transparent / mesh map is the slowest there
          // (a look or preset chosen later still sets its own surface)
          model.set({...pendingModel || modelRecipe(current), ...(migrateModelLook ? {look: migrateModelLook} : {}), ...(viewer.software ? {surface: 'solid'} : sp ? {surface: sp.mode} : {})}); }
        finally { busy = false; }
        if(reference?.model&&!reference.model.material)reference={...reference,model:{...reference.model,material:model.get().material||'soft'}};
        if (migrateModelLook && reference) reference = {...reference, model: model.get()};
        migrateModelLook = ''; sync();
      },
      changed() { if (busy) return; if (last && signature(last) !== signature(capture())) undo = {scene: last, current, reference}; sync(); },
      loaded() { resolutionUI(); },
      organize(controls,panel){layout.organize(controls,panel);},
      section(k){layout.select(k);},
      refit(){layout.refit();},
      fitWidth(){layout.fitWidth();},
      get footer(){return layout.footer;},
      query(selector){return details.querySelector(selector);},
      dispose() { layout.dispose();off(); offTrace(); resolution?.removeEventListener('change', resolutionChange); details.remove(); appearances.delete(viewer); }
    };
    appearances.set(viewer, control);
    return () => control.dispose();
  }

  let drawerSeq = 0;
  function attach(viewer, o) {
    if (!G) return null;
    style();
    const cv = o.wrap.querySelector('canvas');
    const ov = document.createElement('canvas'); ov.className = 'v3ov'; ov.setAttribute('aria-hidden', 'true');
    o.wrap.appendChild(ov);
    const S = {mode: ['distance', 'angle'].includes(pref('measure', '')) ? pref('measure', '') : '', pend: [], list: [], head: null,
               anim: '', speed: Math.min(120, Math.max(5, +pref('spin-speed', 30) || 30)), amp: +pref('rock-deg', 20) || 20,
               raf: 0, last: 0, t: 0, dragging: false, hist: null, sample: null, level: null, rec: null, dead: false};
    // ------------------------------------------------------------------ the panel
    o.panel.innerHTML = `<div class="v3tool"><label id="v3msl">Measure</label>
        <span class="seg" role="radiogroup" aria-labelledby="v3msl"><button type="button" role="radio" data-ms="">Off</button><button type="button" role="radio" data-ms="distance" title="click two points on the surface: their distance">Distance</button><button type="button" role="radio" data-ms="angle" title="click three points on the surface: the angle at the middle one">Angle</button></span>
        <div class="muted v3tnote" id="v3mhint"></div>
        <div class="v3mlist" id="v3ml"></div></div>
      <div class="v3tool"><label id="v3anl">Turn</label>
        <span class="seg" role="radiogroup" aria-labelledby="v3anl"><button type="button" role="radio" data-an="">Still</button><button type="button" role="radio" data-an="spin" title="turn about the view's vertical axis; dragging pauses it">Spin</button><button type="button" role="radio" data-an="rock" title="turn back and forth about the view's vertical axis">Rock</button></span>
        <div class="v3trow"><input type="range" id="v3sp" min="5" max="120" step="5" value="${S.speed}" aria-label="speed (degrees per second)" title="speed"><span class="muted" id="v3spv"></span></div>
        <div class="v3trow" id="v3rkr"><span class="muted">rock ±</span><select id="v3rk" aria-label="rock angle">${[10, 20, 30, 45, 60].map(a => `<option value="${a}" ${a === S.amp ? 'selected' : ''}>${a}°</option>`).join('')}</select></div>
        <div class="v3trow"><button type="button" id="v3vid" title="a WebM video of one full spin (or one rock) in this style; background as for Save image">Save video</button>
          <select id="v3vs" aria-label="video size (long edge)" title="video size: the long edge in pixels">${[480, 720, 1080, 1440, 2160].map(n => `<option value="${n}">${n} px</option>`).join('')}</select></div>
        <div class="muted v3tnote" id="v3vn"></div><div class="v3vbar" id="v3vb" hidden><div></div></div></div>`;
    const $ = s => o.panel.querySelector(s)||appearances.get(viewer)?.query(s);
    $('#v3vs').value = ['480', '720', '1080', '1440', '2160'].includes(pref('video', '')) ? pref('video', '') : (viewer.software ? '720' : '1080');
    $('#v3vs').onchange = e => keep('video', e.target.value);
    // a map page: the look in a drawer beside the view (o.drawer false: in the panel as before; the model pages keep it in
    // their Display tab: deferInspector, .mr-ws)
    const drawerMode = o.drawer !== false && !o.deferInspector && !o.wrap.closest('.mr-ws');
    const offGraphics = graphicsControls(viewer, o.panel, {firstMode: o.firstMode, drawer: drawerMode});
    const appearance = o.panel.querySelector('.v3graphics');
    const controls = o.panel.closest('.ctl');
    let drawer = null;
    if (drawerMode && appearance) {
      drawer = document.createElement('aside'); drawer.className = 'v3drawer'; drawer.id = 'v3drawer-' + (++drawerSeq); drawer.hidden = true;
      drawer.setAttribute('aria-label', 'Rendering');
      drawer.innerHTML = '<div class="v3drawer-head"><b>Rendering</b><span class="muted">looks, colours, lighting, depth, quality</span>'
        + '<button type="button" class="quiet v3drawer-close" aria-label="Close the rendering panel" title="close (Esc)">×</button></div><div class="v3drawer-body"></div>';
      drawer.querySelector('.v3drawer-body').appendChild(appearance);
      // docked: a column of the viewer's grid after the view (CSS .v3-rendering-open), so opening it narrows the view
      // instead of covering the map; a view not in such a grid keeps it over its right edge
      const grid = o.wrap.parentNode;
      if (grid && grid.classList && grid.classList.contains('v3')) o.wrap.after(drawer);
      else { drawer.style.cssText = 'position:absolute;top:44px;right:8px;bottom:12px;z-index:9;width:min(360px,calc(100% - 16px));border:1px solid var(--line,#ffffff33);border-radius:12px'; o.wrap.appendChild(drawer); }
    } else if (controls && appearance) {
      const threshold = controls.querySelector('#v3l')?.closest('.v3one');
      if (threshold) threshold.after(appearance); else controls.prepend(appearance);
    }

    // Keep the original nodes and their state; model reports relocate controls after attach.
    const maxButton = document.createElement('button'); maxButton.type = 'button'; maxButton.className = 'v3maximize';
    maxButton.textContent = 'Maximize'; maxButton.setAttribute('aria-label', 'Maximize viewer'); maxButton.setAttribute('aria-pressed','false');
    o.wrap.appendChild(maxButton);
    // labels shown / hidden (volume.js setLabels; Shift + V): residue and measurement labels, the overlays' text
    const labelsButton=document.createElement('button');labelsButton.type='button';labelsButton.className='v3labels-toggle';labelsButton.textContent='Labels';
    labelsButton.title='Show or hide the labels (residues, measurements, the box and scale notes), in the view and in saved images (Shift + V)';
    const labelsSync=()=>labelsButton.setAttribute('aria-pressed',String(viewer.labelsShown!==false));labelsSync();
    labelsButton.onclick=()=>viewer.setLabels&&viewer.setLabels(viewer.labelsShown===false);
    const offLabels=viewer.onLabels?viewer.onLabels(labelsSync):()=>{};
    if(viewer.setLabels)o.wrap.appendChild(labelsButton);
    const visualButton=document.createElement('button');visualButton.type='button';visualButton.className='v3visual-toggle';visualButton.textContent='Rendering';visualButton.setAttribute('aria-expanded','true');visualButton.setAttribute('aria-label','Open or close rendering controls');o.wrap.appendChild(visualButton);
    // the drawer: closed whenever a view opens (the panel's scientific controls first); the look itself is remembered
    // a viewer narrower than view (560 px), drawer and panel (the width chosen for it, not the one it has now: that one
    // depends on the drawer): the drawer in the panel's place; narrower than view (340 px) and drawer, or with the drawer
    // closed view and the narrowest panel (320 px: the separator never stacks it): rows view | drawer | panel (CSS
    // .v3-stacked). Decided on the viewer's resizes and the view's (the separator moves the columns only) in the next
    // frame, the classes changed only when the decision does, 16 px of hysteresis (changed inside the observer's
    // callback, the columns resized again in the same frame: "ResizeObserver loop completed with undelivered
    // notifications"). A control of the panel with the keyboard focus when the panel goes: the focus to the drawer, and
    // back to that control when the panel is back, if the focus is nowhere or still in the drawer (never taken from a
    // field elsewhere, such as Find a job).
    let lostFocus=null,layoutFrame=0;
    const HYST=16;
    const narrowSet=()=>{
      const g=drawer?.parentNode;if(!g?.classList?.contains('v3'))return;
      const w=g.clientWidth,open=g.classList.contains('v3-rendering-open'),wide=window.innerWidth>650,panel=Math.max(320,Math.min(600,Number(pref('inspector-width',340))||340));
      const wasStack=g.classList.contains('v3-stacked'),was=g.classList.contains('v3-rendering-narrow');
      const stack=wide&&(open?w-drawerWidth(w):g.classList.contains('v3-panel-closed')?Infinity:w-320)<VIEW_ALONE+(wasStack?HYST:0);
      const narrow=open&&wide&&!stack&&w-drawerWidth(w)-panel<VIEW_BESIDE_DRAWER+(was?HYST:0);
      if(stack!==wasStack||narrow!==was){
      const a=document.activeElement,ctl=g.querySelector(':scope > .ctl');
      if(narrow&&!was&&a&&(ctl?.contains(a)||(a.classList?.contains('v3resizer')&&a.parentNode===g)))lostFocus=a;
      g.classList.toggle('v3-stacked',stack);g.classList.toggle('v3-rendering-narrow',narrow);
      if(narrow&&!was&&lostFocus)drawer.focus({preventScroll:true});
      if(!narrow&&was&&lostFocus){const f=lostFocus,now=document.activeElement;lostFocus=null;
        if(f.isConnected&&(!now||now===document.body||drawer.contains(now)))f.focus({preventScroll:true});}
      }
      appearances.get(viewer)?.fitWidth?.();
    };
    const narrowLater=()=>{if(!layoutFrame)layoutFrame=requestAnimationFrame(()=>{layoutFrame=0;narrowSet();});};
    const narrowRo=drawer&&drawer.parentNode?.classList?.contains('v3')?new ResizeObserver(narrowLater):null;
    narrowRo?.observe(drawer.parentNode);narrowRo?.observe(o.wrap);
    // (the focus left with the drawer: to the Rendering button, unless it went back to the panel's control)
    const focusLeft=()=>{const a=document.activeElement;if(!a||a===document.body||drawer.contains(a))visualButton.focus({preventScroll:true});};
    const drawerSet=on=>{
      if(!drawer)return;drawer.hidden=!on;visualButton.setAttribute('aria-expanded',String(on));
      drawer.parentNode?.classList?.toggle('v3-rendering-open',on);   // (the view's width changes: volume.js redraws on its resize)
      narrowSet();
      if(on)appearances.get(viewer)?.refit();
    };
    if(drawer){
      visualButton.classList.add('v3drawer-toggle');visualButton.setAttribute('aria-controls',drawer.id);visualButton.setAttribute('aria-expanded','false');
      visualButton.setAttribute('aria-label','Rendering: open or close the look of the view (looks, colours, lighting, depth, quality)');
      visualButton.title='How the map is drawn: looks, surface, colours, lighting, outlines, depth of field, fog, quality, ray tracing, saved looks (Save image is in the side panel)';
      drawer.tabIndex=-1;   // (it takes the focus of a panel control hidden while it is open: narrowSet)
      drawer.querySelector('.v3drawer-close').onclick=()=>{drawerSet(false);focusLeft();};
    }
    visualButton.onclick=()=>{
      if(drawer){drawerSet(drawer.hidden);return;}
      const model=o.wrap.closest('.mr-ws');
      if(model){const display=model.querySelector('.mr-pane[data-pane="display"]');const open=!display?.classList.contains('on');model.querySelector(`.mr-tabs [data-tab="${open?'display':'check'}"]`)?.click();visualButton.setAttribute('aria-expanded',String(open));}
      else {const root=o.wrap.closest('.v3');const closed=root.classList.toggle('v3-panel-closed');visualButton.setAttribute('aria-expanded',String(!closed));viewer.redraw();}
    };

    let maxRoot = null, previousFocus = null;
    const restore = () => {
      if (!maxRoot) return;
      maxRoot.classList.remove('v3maximized'); maxRoot = null;
      maxButton.textContent = 'Maximize'; maxButton.setAttribute('aria-label', 'Maximize viewer'); maxButton.setAttribute('aria-pressed','false');
      if (previousFocus?.isConnected) previousFocus.focus({preventScroll:true});
      viewer.redraw();
    };
    maxButton.onclick = () => {
      if (maxRoot) { restore(); return; }
      previousFocus = document.activeElement;
      maxRoot = o.wrap.closest('.mr-ws') || o.wrap.closest('.v3');
      if (!maxRoot) return;
      maxRoot.classList.add('v3maximized');
      maxButton.textContent = 'Restore'; maxButton.setAttribute('aria-label','Restore viewer'); maxButton.setAttribute('aria-pressed','true');
      viewer.redraw();
    };
    const maxKey = e => {
      // (a view whose page was replaced without dispose: its listener goes at the next key of any kind - it holds the
      // view and its volume - and it never takes an Escape of the next view)
      if (!o.wrap.isConnected) { document.removeEventListener('keydown', maxKey, true); return; }
      if (e.key !== 'Escape') return;
      // a measurement waiting for its points first (cancelled), then the drawer, then a maximized view
      if (S.pend.length) { e.preventDefault(); e.stopImmediatePropagation(); S.pend = []; hint(); viewer.redraw(); return; }
      if (drawer && drawer.isConnected && !drawer.hidden) { e.preventDefault(); e.stopImmediatePropagation(); const inside = drawer.contains(document.activeElement); drawerSet(false); if (inside) focusLeft(); return; }
      if (maxRoot) { e.preventDefault(); e.stopImmediatePropagation(); restore(); }
    };
    document.addEventListener('keydown', maxKey, true);
    // One way to save the picture. A map page (the drawer): the panel's Save image (#v3s, its background #v3sb) - the
    // drawer has no export of its own (Save image and the drawer's Export PNG were two buttons for one picture); the
    // row is kept at the panel's bottom edge (.v3save) with the export's progress and Cancel under it. Elsewhere (the
    // look in the panel: model pages) the footer's Export PNG, the panel's row hidden (organize)
    const exportNote=document.createElement('p');exportNote.className='muted';exportNote.setAttribute('role','status');
    const exportCancel=document.createElement('button');exportCancel.type='button';exportCancel.textContent='Cancel export';exportCancel.hidden=true;
    const panelSave = drawer ? controls?.querySelector('#v3s') : null;
    // Include colour scale (remembered, celeris-v3-scale): the bar, ticks and unit of a numeric colouring in the saved
    // picture, beside the map (never over it) - on a map page the panel's own box (dash.js) in the Save image box, else
    // a row under the footer's Export PNG
    let figureExport = null, scaleRow = null, unwrapSave = () => {};
    if (panelSave) {
      const box = document.createElement('div'), row = panelSave.parentNode; box.className = 'v3save';
      const scaleLabel = controls.querySelector('.v3scale-on')?.closest('label') || null, after = scaleLabel?.previousSibling || null;
      row.before(box); box.append(...[row, scaleLabel, exportCancel, exportNote].filter(Boolean));
      unwrapSave = () => {                         // (dispose: the panel's row, and its scale box, as they were)
        if (!box.parentNode) return;
        box.replaceWith(row);
        if (scaleLabel) { if (after && after.parentNode) after.after(scaleLabel); else row.after(scaleLabel); }
      };
      panelSave.title = 'a PNG of this view in this style, at twice the screen\'s pixels (path traced when the look is: its samples first)';
    } else {
      figureExport = document.createElement('div'); figureExport.className = 'v3trow v3figure-export';
      figureExport.innerHTML = '<button type="button" id="v3figure-save">Export PNG</button><select aria-label="Figure export background"><option value="transparent">Transparent</option><option value="shown">As shown</option><option value="white">White</option></select>';
      scaleRow = document.createElement('div'); scaleRow.className = 'v3trow';
      scaleRow.innerHTML = '<label class="tog" style="margin:0" title="the colour scale (bar, values, unit) of a numeric colouring - local resolution, a model\'s scores - in the saved picture, in a free corner or a band below it; none for one colour or a colouring by chain"><input type="checkbox" class="v3scale-on"> Include colour scale</label>';
      appearances.get(viewer)?.footer.append(figureExport, scaleRow);
      appearances.get(viewer)?.footer.append(exportCancel,exportNote);
    }
    const scaleBoxes = () => [scaleRow, controls].filter(Boolean).flatMap(el => [...el.querySelectorAll('.v3scale-on')]);
    const scaleSync = () => { const on = !window.CelerisColourScale || window.CelerisColourScale.enabled(); scaleBoxes().forEach(b => { b.checked = on; }); };
    const scaleChange = e => { if (!e.target.classList || !e.target.classList.contains('v3scale-on')) return; window.CelerisColourScale?.setEnabled(e.target.checked); scaleSync(); };
    scaleRow?.addEventListener('change', scaleChange); controls?.addEventListener('change', scaleChange);
    const scaleStored = e => { if (!e.key || e.key === window.CelerisColourScale?.PREF) scaleSync(); };   // (another tab's choice)
    window.addEventListener('storage', scaleStored);
    scaleSync();
    const exportBackground=figureExport?.querySelector('select');
    if(exportBackground){exportBackground.value=pref('savebg','transparent');
      exportBackground.onchange=()=>{keep('savebg',exportBackground.value);const old=document.getElementById('v3sb');if(old){old.value=exportBackground.value;old.dispatchEvent(new Event('change'));}};}
    // (and back: the panel's Save image background is the same choice)
    const panelBackground=controls?.querySelector('#v3sb'), fromPanel=()=>{if(exportBackground&&[...exportBackground.options].some(x=>x.value===panelBackground.value))exportBackground.value=panelBackground.value;};
    panelBackground?.addEventListener('change',fromPanel);
    let exportController=null;
    exportCancel.onclick=()=>exportController?.abort();
    // the picture saved as a PNG download (the measurements on it; a path-traced look waits for its samples, shown in
    // the note, and can be cancelled)
    const saveImage = async (background, filename, button) => {
      if (exportController) return;
      if (button) button.disabled = true;
      exportController=new AbortController();exportCancel.hidden=false;exportNote.textContent='Preparing image…';
      const signal=exportController.signal;
      try {
        const link=document.createElement('a');link.href=await api.snapshot(background,{
          signal,onProgress:p=>{exportNote.textContent=`Rendering ${p.samples} / ${p.target} samples…`;}});
        // (cancelled while the measurements were drawn on it: no download)
        if(signal.aborted)throw new DOMException('Export cancelled.','AbortError');
        link.download=filename||((o.name||'celeris-figure')+'.png');link.click();exportNote.textContent='Image saved.';
      } catch(error){exportNote.textContent=error.name==='AbortError'?'Export cancelled.':error.message;}
      finally {if(button)button.disabled=false;exportController=null;exportCancel.hidden=true;}
    };
    if (figureExport) figureExport.querySelector('button').onclick = e => saveImage(exportBackground.value, null, e.currentTarget);

    // ------------------------------------------------------------------ measuring
    const hint = () => {
      const n = S.mode === 'angle' ? 3 : 2;
      $('#v3mhint').textContent = !S.mode ? (S.list.length ? '' : 'distances and angles on the surface')
        : S.pend.length ? `point ${S.pend.length + 1} of ${n} · Esc: cancel` : `click ${n} points on the surface`;
      cv.classList.toggle('v3meas', !!S.mode);
    };
    const setMode = m => {
      S.mode = m; S.pend = []; keep('measure', m);
      o.panel.querySelectorAll('[data-ms]').forEach(b => { b.classList.toggle('on', b.dataset.ms === m); b.setAttribute('aria-checked', b.dataset.ms === m); });
      hint(); viewer.redraw();
    };
    o.panel.querySelectorAll('[data-ms]').forEach(b => b.onclick = () => setMode(b.dataset.ms));
    const value = m => m.kind === 'angle' ? G.angle(...m.pts) : G.distance(m.pts[0], m.pts[1]);
    const text = m => m.kind === 'angle' ? value(m).toFixed(1) + '°' : value(m).toFixed(value(m) < 10 ? 2 : 1) + ' Å';
    const listUI = () => {
      $('#v3ml').innerHTML = S.list.map((m, i) => `<div class="v3mrow"><span class="muted">${i + 1}</span><b>${m.kind === 'angle' ? '∠ ' : ''}${esc(text(m))}</b>
          <button type="button" class="quiet" data-mx="${i}" title="remove this measurement" aria-label="remove measurement ${i + 1}">×</button></div>`).join('')
        + (S.list.length > 1 ? '<div><button type="button" class="quiet" id="v3mclr">Clear all</button></div>' : '');
      o.panel.querySelectorAll('[data-mx]').forEach(b => b.onclick = () => { S.list.splice(+b.dataset.mx, 1); listUI(); viewer.redraw(); });
      if ($('#v3mclr')) $('#v3mclr').onclick = () => { S.list = []; S.pend = []; listUI(); hint(); viewer.redraw(); };
    };
    let down = null;
    const onDown = e => { down = [e.clientX, e.clientY, e.button, e.shiftKey]; S.dragging = true; };
    const onUp = e => {
      S.dragging = false;
      const d = down; down = null;
      if (!S.mode || !d || d[2] !== 0 || d[3] || Math.hypot(e.clientX - d[0], e.clientY - d[1]) > 4) return;
      const p = viewer.pick(e.clientX, e.clientY);
      if (!p) { $('#v3mhint').textContent = 'no surface there: click on the map'; return; }
      S.pend.push(p.vox.map(x => x * p.apix));               // Å from the map file's corner
      const n = S.mode === 'angle' ? 3 : 2;
      if (S.pend.length >= n) { S.list.push({kind: S.mode, pts: S.pend.slice(0, n)}); S.pend = []; listUI(); }
      hint(); viewer.redraw();
    };
    const onKey = e => { if (e.key === 'Escape' && S.pend.length) { S.pend = []; hint(); viewer.redraw(); e.stopPropagation(); } };
    cv.addEventListener('pointerdown', onDown); cv.addEventListener('pointerup', onUp); cv.addEventListener('keydown', onKey);
    cv.addEventListener('pointercancel', () => { S.dragging = false; down = null; });

    // the measurements over the map (also into saved images and video frames): project every point with the camera
    function drawMarks(ctx, W, H, px) {
      const hd = viewer.head; if (!hd || (!S.list.length && !S.pend.length)) return;
      const cam = viewer.camera(), tiles = viewer.tiles;
      const rects = tiles.length ? tiles.map(t => ({x: t.x * W, y: t.y * H, w: t.w * W, h: t.h * H})) : [{x: 0, y: 0, w: W, h: H}];
      const ap = hd.apix_file || hd.apix || 1;
      const scr = (pA, r) => G.project(cam, G.voxToBox(pA.map(x => x / ap), hd), r);
      const line = css(o.wrap, '--you', '#f2b33d');
      ctx.save();
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.font = `600 ${Math.round(12.5 * px)}px ui-sans-serif, system-ui, sans-serif`;
      const label = (x, y, t) => {
        if (viewer.labelsShown === false) return;      // (labels hidden: Shift + V - in saved images too)
        const w = ctx.measureText(t).width + 10 * px, h = 18 * px;
        ctx.fillStyle = 'rgba(10, 12, 16, 0.78)'; ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x - w / 2, y - h / 2, w, h, 5 * px); else ctx.rect(x - w / 2, y - h / 2, w, h);
        ctx.fill(); ctx.fillStyle = '#ffffff'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(t, x, y + 0.5 * px);
      };
      // a point hidden behind the surface (the surface under its pixel is nearer than it) is drawn faint; not while the
      // view moves (coarse frames: no time for the look-up)
      const rc = cv.getBoundingClientRect(), tol = Math.max(2, 2 * (hd.apix || ap)), still = !viewer.state.moving;
      const seen = (pA, q) => {
        if (!still) return true;
        const h = viewer.pick(rc.left + q.x / W * rc.width, rc.top + q.y / H * rc.height);
        return !h || G.distance(h.vox.map(x => x * h.apix), pA) < tol;
      };
      for (const r of rects) {
        ctx.save(); ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
        const all = S.list.concat(S.pend.length ? [{kind: 'pend', pts: S.pend}] : []);
        for (const m of all) {
          const P = m.pts.map(p => scr(p, r));
          if (P.some(p => !p.front)) continue;
          const V = m.pts.map((p, i) => seen(p, P[i]));
          ctx.setLineDash(m.kind === 'pend' ? [3 * px, 4 * px] : [6 * px, 4 * px]);
          for (let i = 1; i < P.length; i++) {
            ctx.globalAlpha = V[i - 1] && V[i] ? 1 : 0.45;
            for (const [wd, col] of [[4.5 * px, 'rgba(0, 0, 0, 0.55)'], [2 * px, line]]) {
              ctx.lineWidth = wd; ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(P[i - 1].x, P[i - 1].y); ctx.lineTo(P[i].x, P[i].y); ctx.stroke();
            }
          }
          ctx.setLineDash([]);
          P.forEach((p, i) => { ctx.globalAlpha = V[i] ? 1 : 0.45; ctx.fillStyle = 'rgba(0, 0, 0, 0.6)'; ctx.beginPath(); ctx.arc(p.x, p.y, 4.5 * px, 0, 7); ctx.fill();
            ctx.fillStyle = line; ctx.beginPath(); ctx.arc(p.x, p.y, 3 * px, 0, 7); ctx.fill(); });
          ctx.globalAlpha = 1;
          if (m.kind === 'distance') label((P[0].x + P[1].x) / 2, (P[0].y + P[1].y) / 2 - 14 * px, text(m));
          if (m.kind === 'angle') {
            const b = P[1], a0 = Math.atan2(P[0].y - b.y, P[0].x - b.x), a1 = Math.atan2(P[2].y - b.y, P[2].x - b.x);
            let da = a1 - a0; while (da > Math.PI) da -= 2 * Math.PI; while (da < -Math.PI) da += 2 * Math.PI;
            ctx.lineWidth = 1.5 * px; ctx.strokeStyle = line; ctx.beginPath(); ctx.arc(b.x, b.y, 16 * px, a0, a0 + da, da < 0); ctx.stroke();
            const mid = a0 + da / 2; label(b.x + Math.cos(mid) * 34 * px, b.y + Math.sin(mid) * 34 * px, text(m));
          }
        }
        ctx.restore();
      }
      ctx.restore();
    }
    const overlay = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
      if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
      const ctx = ov.getContext('2d'); ctx.clearRect(0, 0, w, h);
      if (!viewer.state.scenePass) drawMarks(ctx, w, h, dpr);    // (a model page's own scene: no map surface to measure)
    };
    const offFrame = viewer.addFrame(overlay);

    // ------------------------------------------------------------------ the histogram
    if (o.hist) o.hist.innerHTML = `<div class="v3hist"><canvas id="v3hc" aria-label="histogram of the map's values: drag to set the threshold" role="slider" tabindex="0"></canvas><div class="v3hn" id="v3hn"></div></div>`;
    const hc = o.hist && o.hist.querySelector('#v3hc');
    const marks = () => {
      const hd = S.head; if (!hd) return [];
      const out = [{label: 'default', v: hd.level, kind: 'def'}];
      for (const s of G.sigmaLevels(hd)) out.push({label: s.label, v: s.v, kind: 'sig'});
      if (!G.sigmaLevels(hd).length) for (const [k, v] of Object.entries(hd.levels || {})) if (k !== 'clean') out.push({label: k, v, kind: 'sig'});
      if (S.sample && S.hist) { const v = G.levelForVolume(S.hist, hd, S.sample.volume_a3); if (v != null) out.push({label: 'sample', v, kind: 'sam', title: `encloses the sample's ${kda(S.sample.mass_da)} (${vol(S.sample.volume_a3)})`}); }
      return out.filter(m => m.v > hd.min && m.v < hd.max);
    };
    const enclosed = L => {                        // Å³ at or above L (the shown voxels)
      const hd = S.head, h = S.hist; if (!hd || !h) return 0;
      const b = (L - hd.min) / (hd.max - hd.min) * 255;
      let n = 0;
      for (let k = Math.max(1, Math.ceil(b)); k < 256; k++) n += h[k];
      return n * Math.pow(hd.apix, 3);
    };
    function drawHist() {
      if (!hc || !S.head || !S.hist) return;
      const r = hc.getBoundingClientRect(); if (!r.width) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
      if (hc.width !== W || hc.height !== H) { hc.width = W; hc.height = H; }
      const g = hc.getContext('2d'), hd = S.head, h = S.hist;
      g.clearRect(0, 0, W, H);
      const row = 11 * dpr, top = 2 * row + 4 * dpr, base = H - 2 * dpr, mx = Math.log10(1 + Math.max(...h.slice(1)));
      const xOf = v => (v - hd.min) / (hd.max - hd.min) * W;
      g.fillStyle = css(hc, '--ink3', '#7c8390'); g.globalAlpha = 0.55;     // bars dimmed so the marks read over them
      for (let b = 1; b < 256; b++) {
        if (!h[b]) continue;
        const y = (base - top) * Math.log10(1 + h[b]) / (mx || 1);
        g.fillRect(b / 256 * W, base - y, Math.max(1, W / 256), y);
      }
      g.globalAlpha = 1;
      g.font = `${Math.round(10 * dpr)}px ui-sans-serif, system-ui, sans-serif`; g.textBaseline = 'top'; g.textAlign = 'center';
      const taken = [[], []];                      // two label rows; labels in order of importance (default, sample, the rest), none on another
      const rank = {def: 0, sam: 1, sig: 2};
      for (const m of marks().sort((a, b) => rank[a.kind] - rank[b.kind])) {
        const x = xOf(m.v), col = m.kind === 'sam' ? css(hc, '--good', '#3fb37f') : m.kind === 'def' ? css(hc, '--ink', '#eceef1') : css(hc, '--you', '#f2b33d');
        g.strokeStyle = col; g.lineWidth = dpr; g.setLineDash([3 * dpr, 2 * dpr]); g.beginPath(); g.moveTo(x, top); g.lineTo(x, base); g.stroke(); g.setLineDash([]);
        g.fillStyle = col; g.beginPath(); g.moveTo(x - 3.5 * dpr, top - 5 * dpr); g.lineTo(x + 3.5 * dpr, top - 5 * dpr); g.lineTo(x, top); g.fill();
        const tw = g.measureText(m.label).width, cx = Math.min(W - tw / 2, Math.max(tw / 2, x)), a = cx - tw / 2 - 2 * dpr, b = cx + tw / 2 + 2 * dpr;
        const k = taken.findIndex(t => !t.some(([p, q]) => a < q && b > p));
        if (k >= 0) { g.fillText(m.label, cx, 1 * dpr + k * row); taken[k].push([a, b]); }
      }
      if (S.level != null) {
        const x = xOf(S.level), c = css(hc, '--data', '#3ccfe0');
        g.strokeStyle = c; g.lineWidth = 2 * dpr; g.beginPath(); g.moveTo(x, top - 3 * dpr); g.lineTo(x, H); g.stroke();
        g.fillStyle = c; g.beginPath(); g.moveTo(x - 4 * dpr, H); g.lineTo(x + 4 * dpr, H); g.lineTo(x, H - 6 * dpr); g.fill();
      }
      const L = S.level, ve = L != null ? enclosed(L) : 0, sg = G.sigmaLevels(hd);
      const sd = sg.length ? (sg[1].v - sg[0].v) / 2 : 0, mu = sg.length ? sg[0].v - sd : 0;
      o.hist.querySelector('#v3hn').textContent = L == null ? '' : `encloses ${vol(ve)} ≈ ${kda(ve / A3_PER_DA)} of protein${sd ? ` · ${((L - mu) / sd).toFixed(1)}σ` : ''}${S.sample ? ` · sample ${kda(S.sample.mass_da)}` : ''}`;
      hc.setAttribute('aria-valuenow', String(L));
    }
    if (hc) {
      let hold = false;
      const at = e => {
        const r = hc.getBoundingClientRect(), hd = S.head; if (!hd) return null;
        let v = hd.min + (e.clientX - r.left) / Math.max(r.width, 1) * (hd.max - hd.min);
        const near = marks().find(m => Math.abs((m.v - v) / (hd.max - hd.min) * r.width) < 5);   // snaps to a mark
        if (near) v = near.v;
        return Math.min(hd.max, Math.max(hd.min, v));
      };
      hc.addEventListener('pointerdown', e => { hold = true; hc.setPointerCapture(e.pointerId); const v = at(e); if (v != null) o.setLevel(v); });
      hc.addEventListener('pointermove', e => {
        if (hold) { const v = at(e); if (v != null) { if (viewer.state) viewer.state.levelLive = performance.now(); o.setLevel(v); } return; }
        const r = hc.getBoundingClientRect(), hd = S.head; if (!hd) return;
        const v = hd.min + (e.clientX - r.left) / Math.max(r.width, 1) * (hd.max - hd.min), m = marks().find(x => Math.abs((x.v - v) / (hd.max - hd.min) * r.width) < 5);
        hc.title = m ? `${m.label}: ${+m.v.toPrecision(3)}${m.title ? ' - ' + m.title : ''} (click to use)` : 'drag to set the threshold';
      });
      hc.addEventListener('pointerup', () => { hold = false; });
      hc.addEventListener('keydown', e => {
        if (!S.head || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
        e.preventDefault();
        const st = (S.head.max - S.head.min) / (e.shiftKey ? 50 : 500);
        o.setLevel(Math.min(S.head.max, Math.max(S.head.min, (S.level ?? S.head.level) + (e.key === 'ArrowRight' ? st : -st))));
      });
      new ResizeObserver(drawHist).observe(hc);
    }
    if (o.api) o.api('/api/project/sample').then(d => {      // the sample's expected volume (Project > Sample)
      const dv = (d && d.derived) || {};
      if (dv.volume_a3 > 0) { S.sample = {volume_a3: dv.volume_a3, mass_da: dv.mass_da}; drawHist(); }
    }).catch(() => {});

    // ------------------------------------------------------------------ spin / rock
    const showAnim = () => {
      o.panel.querySelectorAll('[data-an]').forEach(b => { b.classList.toggle('on', b.dataset.an === S.anim); b.setAttribute('aria-checked', b.dataset.an === S.anim); });
      $('#v3spv').textContent = S.speed + '°/s';
      $('#v3rkr').style.opacity = S.anim === 'rock' ? 1 : 0.55;
    };
    const tick = now => {
      S.raf = 0;
      if (S.dead || !cv.isConnected) return stopAnim();
      if (!S.anim || S.rec) return;
      const dt = Math.min(0.25, (now - (S.last || now)) / 1000); S.last = now;
      if (!S.dragging && dt > 0) {
        const rad = Math.PI / 180;
        if (S.anim === 'spin') viewer.turn(-S.speed * dt * rad);
        else { const a0 = G.rockAngle(S.t, S.amp, S.speed), a1 = G.rockAngle(S.t + dt, S.amp, S.speed); viewer.turn(-(a1 - a0) * rad); }
        S.t += dt;
        if (viewer.software || viewer.graphics.raytrace==='progressive') viewer.scrub();         // software rendering: coarse frames while it turns
      }
      S.raf = requestAnimationFrame(tick);
    };
    const startAnim = k => { S.anim = k; S.last = 0; S.t = 0; cancelAnimationFrame(S.raf); if (k) S.raf = requestAnimationFrame(tick); showAnim(); };
    const stopAnim = () => { cancelAnimationFrame(S.raf); S.raf = 0; };
    o.panel.querySelectorAll('[data-an]').forEach(b => b.onclick = () => startAnim(b.dataset.an));
    $('#v3sp').oninput = e => { S.speed = +e.target.value; keep('spin-speed', S.speed); showAnim(); };
    $('#v3rk').onchange = e => { S.amp = +e.target.value; keep('rock-deg', S.amp); };
    showAnim();

    // ------------------------------------------------------------------ video
    async function saveVideo() {
      if (S.rec) { S.rec.cancel = true; return; }
      const kind = S.anim === 'rock' ? 'rock' : 'spin', fps = 30, rad = Math.PI / 180;
      const secs = kind === 'spin' ? 360 / S.speed : 2 * Math.PI * S.amp / S.speed;
      const N = Math.max(2, Math.round(Math.min(120, secs) * fps));
      const r = cv.getBoundingClientRect();
      const [W, H] = G.videoSize(r.width, r.height, +$('#v3vs').value);
      const bg = o.saveBg ? (o.saveBg() === 'white' ? 'white' : 'shown') : 'shown';
      const out = document.createElement('canvas'); out.width = W; out.height = H;
      const ctx = out.getContext('2d');
      const q0 = viewer.orientation, rec = S.rec = {cancel: false};
      stopAnim();
      $('#v3vid').textContent = 'Stop'; $('#v3vb').hidden = false;
      const bar = $('#v3vb').firstElementChild, note = $('#v3vn');
      let enc = null, chunks = [], mr = null, mrParts = [], err = null, codec = 'vp8';
      const hasEnc = typeof VideoEncoder === 'function' && typeof VideoFrame === 'function';
      if (hasEnc) {
        try {
          const cfg = {codec: 'vp8', width: W, height: H, bitrate: Math.round(Math.min(40e6, W * H * fps * 0.15)), framerate: fps};
          if (!(await VideoEncoder.isConfigSupported(cfg)).supported) throw new Error('VP8 not supported');
          enc = new VideoEncoder({output: c => { const b = new Uint8Array(c.byteLength); c.copyTo(b); chunks.push({data: b, key: c.type === 'key', ts: c.timestamp / 1000}); },
                                  error: e => { err = e; }});
          enc.configure(cfg);
        } catch (e) { enc = null; }
      }
      if (!enc) {
        const mt = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t));
        if (!mt) { note.textContent = 'this browser cannot make videos'; S.rec = null; $('#v3vid').textContent = 'Export video'; $('#v3vb').hidden = true; return; }
        const stream = out.captureStream(0);
        mr = new MediaRecorder(stream, {mimeType: mt, videoBitsPerSecond: Math.round(Math.min(40e6, W * H * fps * 0.15))});
        mr.ondataavailable = e => { if (e.data.size) mrParts.push(e.data); };
        mr.start(); mr.track = stream.getVideoTracks()[0];
      }
      const t0 = performance.now();
      try {
        for (let i = 0; i < N && !rec.cancel && !err; i++) {
          const a = kind === 'spin' ? -2 * Math.PI * i / N : -G.rockAngle(i / fps, S.amp, S.speed) * rad;
          viewer.orientation = G.qmul(q0, G.qaxis([0, 1, 0], a));
          viewer.frame({scale: W / Math.max(r.width, 1), background: bg});
          ctx.drawImage(cv, 0, 0, W, H);
          drawMarks(ctx, W, H, W / Math.max(r.width, 1));
          if (enc) {
            const f = new VideoFrame(out, {timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps)});
            enc.encode(f, {keyFrame: i % (2 * fps) === 0}); f.close();
            while (enc.encodeQueueSize > 4) await new Promise(res => setTimeout(res, 5));
          } else {
            mr.track.requestFrame();
            const due = t0 + (i + 1) * 1000 / fps;    // real time: MediaRecorder stamps the frames as they come
            await new Promise(res => setTimeout(res, Math.max(0, due - performance.now())));
          }
          const el = (performance.now() - t0) / 1000, left = el / (i + 1) * (N - i - 1);
          bar.style.width = (100 * (i + 1) / N).toFixed(1) + '%';
          note.textContent = `frame ${i + 1} of ${N} · ${left >= 60 ? '~' + Math.round(left / 60) + ' min' : '~' + Math.round(left) + ' s'} left`;
          await new Promise(res => setTimeout(res, 0));   // the page answers between frames
        }
        let blob = null;
        if (enc) { await enc.flush(); enc.close(); if (!rec.cancel && !err) blob = new Blob([G.webm(chunks, {width: W, height: H, codec, fps})], {type: 'video/webm'}); }
        else { await new Promise(res => { mr.onstop = res; mr.stop(); }); if (!rec.cancel) blob = new Blob(mrParts, {type: 'video/webm'}); }
        if (err) throw err;
        if (blob) {
          const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
          a.download = `${(o.name || 'map').replace(/\.[^.]+$/, '')}_${kind}_${W}x${H}.webm`; a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 60000);
          note.textContent = `saved: ${N} frames, ${(N / fps).toFixed(1)} s, ${W} × ${H}, ${(blob.size / 1e6).toFixed(1)} MB in ${((performance.now() - t0) / 1000).toFixed(0)} s`;
        } else note.textContent = 'stopped';
      } catch (e) { note.textContent = 'the video failed: ' + (e.message || e); }
      finally {
        try { if (enc && enc.state !== 'closed') enc.close(); } catch (e) {}
        viewer.orientation = q0; viewer.frame(null);
        S.rec = null; $('#v3vid').textContent = 'Export video'; $('#v3vb').hidden = true;
        if (S.anim) startAnim(S.anim);
      }
    }
    $('#v3vid').onclick = saveVideo;
    setMode(S.mode);
    listUI();
    const api = {
      loaded(head) {
        S.head = head;
        appearances.get(viewer)?.loaded(head);
        const st = viewer.state;
        S.hist = st.data && !st.multi ? G.histogram(st.data) : null;
        S.level = head ? head.level : null;
        drawHist(); viewer.redraw();
      },
      level(v) { S.level = v; drawHist(); },
      // Save image with the measurements drawn on it (the plain snapshot when there are none) and the colour scale of a
      // numeric colouring (local resolution, a model's scores: colourscale.js; options.colourScale false: none, default the
      // remembered "Include colour scale") - the same for the raster and the path-traced picture
      async snapshot(background, options = {}) {
        const {colourScale, ...rest} = options;
        // (the scales of the colouring the picture is rendered with: read before the render, not after it)
        const CS = window.CelerisColourScale, items = CS && (colourScale ?? CS.enabled()) ? CS.collect(viewer) : [];
        let url = viewer.snapshotAsync ? await viewer.snapshotAsync({background, scale:2, ...rest}) : viewer.snapshot({background,scale:2});
        if (S.list.length) {
          const im = new Image(); im.src = url; await im.decode();
          const c = document.createElement('canvas'); c.width = im.naturalWidth; c.height = im.naturalHeight;
          const g = c.getContext('2d'); g.drawImage(im, 0, 0);
          const pend = S.pend; S.pend = [];
          drawMarks(g, c.width, c.height, c.width / Math.max(cv.getBoundingClientRect().width, 1));
          S.pend = pend;
          url = c.toDataURL('image/png');
        }
        S.lastScale = null;
        if (items.length) {
          const r = await CS.compose(url, items, {background, bg: background === 'white' ? '#ffffff' : viewer.background, bgBottom: background === 'shown' && viewer.graphics ? viewer.graphics.bgGradient || null : null});
          url = r.url; S.lastScale = r.placement;
        }
        if (rest.signal && rest.signal.aborted) throw new DOMException('export cancelled', 'AbortError');   // (cancelled while composing)
        return url;
      },
      // Save image: the picture as a PNG download (background 'shown' | 'white' | 'transparent'), with progress and
      // Cancel beside the button that asked (the panel's Save image on a map page)
      saveImage(background, filename, button) { return saveImage(background, filename, button); },
      // the scales a saved picture gets now (colourscale.js items; [] for a plain or chain colouring)
      get colourScales() { const CS = window.CelerisColourScale; return CS ? CS.collect(viewer) : []; },
      get measurements() { return S.list.map(m => ({kind: m.kind, value: value(m), pts: m.pts})); },
      get state() { return S; },
      dispose() { exportController?.abort(); unwrapSave(); narrowRo?.disconnect();cancelAnimationFrame(layoutFrame); o.wrap.closest('.v3')?.classList.remove('v3-rendering-narrow','v3-stacked'); restore(); document.removeEventListener('keydown', maxKey, true); panelBackground?.removeEventListener('change',fromPanel); controls?.removeEventListener('change', scaleChange); window.removeEventListener('storage', scaleStored); maxButton.remove();visualButton.remove();labelsButton.remove();offLabels();o.wrap.closest('.v3')?.classList.remove('v3-panel-closed','v3-rendering-open'); S.dead = true; stopAnim(); offFrame(); offGraphics(); drawer?.remove(); ov.remove(); if (S.rec) S.rec.cancel = true;
        cv.removeEventListener('pointerdown', onDown); cv.removeEventListener('pointerup', onUp); cv.removeEventListener('keydown', onKey); },
    };
    if(!o.deferInspector)appearances.get(viewer)?.organize(controls,o.panel);
    return api;
  }
  // the rendering inspector alone, for a scene that is not a map (Place molecules: placemol.js): the looks, lighting,
  // figure effects, ray tracing and quality, remembered under its own prefix; returns its control ({changed, section,
  // dispose, ...}): call changed() after setting the viewer's look from elsewhere (a job's saved view)
  function panel(viewer, el, opts = {}) {
    style();
    const holder = document.createElement('div'); holder.className = 'v3 v3panel-only';
    el.appendChild(holder);
    graphicsControls(viewer, holder, opts);
    const control = appearances.get(viewer);
    if (control) { const dispose = control.dispose; control.dispose = () => { dispose(); holder.remove(); }; }
    return control;
  }
  window.CelerisV3Tools = {attach, panel,
    organize(viewer,controls){appearances.get(viewer)?.organize(controls,controls?.querySelector('#v3tools'));},
    section(viewer,k){appearances.get(viewer)?.section(k);},
    bindModel(viewer, model) { appearances.get(viewer)?.bindModel(model); },
    modelChanged(viewer) { appearances.get(viewer)?.changed(); }
  };
})();
