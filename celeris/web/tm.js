// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The TemplateMatch job's page (tm2d.py), while it runs and after: one page for both, on the job's page and as the
// Live page's TemplateMatch stage. Beside the micrograph: the z threshold and the ice layer (side view, depth
// histogram, the plane fitted to the depths: tilt and spread). A running job's micrographs come as they finish (the
// catalog's rows, in the order they finished; live.json gives the progress, the micrographs being searched and the
// time left), its threshold is changed on the same job (applied before its next micrograph, to every micrograph so
// far and the ones to come) and the page follows a change made elsewhere. The hero switches between the micrograph
// (2D) and a 3D view of it:
// the micrograph as a plane under its picks, each pick at its position and its height in the ice (-Δz), coloured as in
// 2D, with stems down to the plane and the plane fitted to the depths (Plotly's WebGL scene: drag turns, wheel zooms).
// Picks can also be coloured by orientation (the template's z axis in the micrograph: hue = its direction in the image
// plane, light = pointing up towards the electron source, dark = down) and drawn with that axis as a short line (2D:
// its projection; 3D: a vector, at true scale whatever the depth exaggeration).
// Filters (rules): ranges on each pick's other values - the search's statistics at the pick (SNR, -log10 p, the mean and
// sd of the correlation over the orientations there), its micrograph's CTF fit and ice - edited beside the threshold
// with a histogram of the chosen value, drawn at once and applied with the threshold on this job
// (pickthreshold.set_threshold rules); picks can be coloured by any of these values.
//   CelerisTM.mount(el, {job, api, file, css, theme, plotLayout, setKpis, alive, reload, open})
(function () {
'use strict';
const STYLE = `
/* the side scrolls in itself only beside the micrograph (the two-column hero, layout.css .mphero); below it, it is as tall as what it holds */
@container jp (min-width: 56rem) { .tm .mpside { max-height: max(calc(var(--hero-h) + 4px), 40rem); overflow-y: auto; scrollbar-width: thin; } }
.tm .mpmic { position: relative; }
.tm .mpmic figcaption { display: flex; gap: 10px; align-items: center; }
.tm .mpmic figcaption .cap { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.tm .mpmic figcaption .seg { flex: none; } .tm .mpmic figcaption .seg button { padding: 2px 9px; }
@container (max-width: 760px) { .tmleg > span:not(.t) { display: none; } }
.tmleg { display: inline-flex; align-items: center; gap: 6px; flex: none; color: var(--ink2); font-size: 11.5px; }
.tmleg i { display: inline-block; width: 120px; height: 9px; border-radius: 5px; }
.tmleg .t { color: var(--ink3); }
.tmrow { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; font-size: 12.5px; color: var(--ink2); }
.tm .mpt td { padding: 2px 12px 2px 0; }
.tm .mpt td:last-child { color: var(--ink); font-variant-numeric: tabular-nums; }
.tmplots { display: grid; grid-template-columns: minmax(0, 1fr); gap: 12px; }
.tmplots > div { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); overflow: hidden; min-height: 120px; min-width: 0; }
.tmplots .tmsv { display: flex; flex-direction: column; }
/* a definite height for each plot's element: Plotly's resize sizes a plot by its element, and one sized by its content gave a plot of no height */
.tm #tmside, .tm #tmdepth { height: 230px; } .tmplots { align-items: start; }
.tmplots .tmsvh { display: flex; gap: 8px; align-items: center; padding: 8px 10px 0; font-size: 12px; color: var(--ink3); }
.tmnote { font-size: 12px; color: var(--ink3); line-height: 1.4; }
.tmall { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 330px), 1fr)); gap: 12px; }
.tmall > div { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card); overflow: hidden; height: 212px; }
.tmall > div.tmgrid { grid-column: 1 / -1; height: auto; }
.tmrules { margin-top: 10px; border-top: 1px solid var(--line); padding-top: 8px; font-size: 12.5px; }
.tmrules .chips { display: flex; flex-wrap: wrap; gap: 5px; margin: 5px 0; }
.tmrules .chip { background: var(--surface2, var(--line)); border-radius: 10px; padding: 1px 4px 1px 9px; display: inline-flex; gap: 4px; align-items: center; }
.tmrules .chip button { border: 0; background: none; cursor: pointer; color: var(--ink3); padding: 0 3px; }
.tmrules .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.tmrules input[type=number] { width: 78px; } .tmrules select { max-width: 100%; }
.tmprog { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 14px; align-items: center; }
.tmprog .bar { height: 7px; background: var(--line); border-radius: 4px; overflow: hidden; }
.tmprog .bar > div { height: 100%; background: var(--you); }
.tmprog .eta { text-align: right; font-size: 12.5px; white-space: nowrap; } .tmprog .eta b { font-size: 15px; }
.tm .tm3d { display: none; position: relative; width: 100%; aspect-ratio: var(--ar, 1); max-height: calc(var(--hero-h) - 30px); min-height: 280px; background: #000; overflow: hidden; }
.tm.v3d .tm3d { display: block; } .tm.v3d #tmc { display: none; }
.tm #tm3dp { position: absolute; inset: 0; }
.tm .tm3dctl { position: absolute; left: 8px; top: 8px; right: 8px; z-index: 2; display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; pointer-events: none; font-size: 11.5px; color: #d6d6d6; }
.tm .tm3dctl > * { pointer-events: auto; background: rgba(0,0,0,.6); border-radius: 6px; padding: 3px 8px; display: inline-flex; align-items: center; gap: 6px; margin: 0; }
.tm .tm3dctl input[type=range] { width: 90px; }
.tm .tm3dctl button { border: 1px solid rgba(255,255,255,.25); color: #e6e6e6; font-size: 11.5px; cursor: pointer; }
.tmleg canvas { width: 30px; height: 30px; flex: none; }
.tm .tm3dhint { position: absolute; right: 10px; bottom: 8px; z-index: 2; font-size: 11px; color: rgba(220,220,220,.75); pointer-events: none; }
@container (min-width: 640px) {
  .tm .mpgrid { grid-template-columns: minmax(250px, 0.85fr) minmax(0, 1.15fr); grid-template-rows: none; grid-template-areas: "ctl th" "plots plots" "list list"; }
  .tm .mpctl { grid-area: ctl; } .tm .thg { grid-area: th; } .tm .tmplots { grid-area: plots; grid-template-columns: 1fr 1fr; } .tm .mpl { grid-area: list; }
}
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const med = a => { const b = a.filter(v => v != null && isFinite(v)).sort((x, y) => x - y); return b.length ? b[Math.floor(b.length / 2)] : null; };
const pct = v => v == null || !isFinite(v) ? '–' : String(+(100 * v).toPrecision(3));   // a rate in %
const fv = (v, d = 0) => v == null || !isFinite(v) ? '–' : Number(v).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d});
const nm = a => a == null ? null : a / 10;
// depth: a diverging scale centred on 0 - blue: higher in the ice (towards the electron source), red: lower (nearer
// the objective lens); score: a sequential scale from the threshold up
const DEPTH = [[0, [40, 110, 255]], [0.25, [110, 175, 255]], [0.5, [240, 240, 240]], [0.75, [255, 150, 110]], [1, [245, 60, 40]]];
const SCORE = [[0, [120, 130, 255]], [0.35, [54, 200, 220]], [0.7, [150, 225, 95]], [1, [255, 210, 63]]];
const SIGN_TEXT = 'Δz = the pick\'s defocus minus the micrograph\'s CTF defocus (underfocus positive). Underfocus images a plane above the sample, so Δz > 0 (red) is lower in the ice, nearer the objective lens (where the beam leaves the sample); Δz < 0 (blue) is higher, towards the electron source. Which face is the support\'s depends on how the grid was loaded.';
function ramp(stops, t) {
  t = Math.max(0, Math.min(1, t));
  let i = 1; while (i < stops.length - 1 && stops[i][0] < t) i++;
  const [t0, a] = stops[i - 1], [t1, b] = stops[i], f = (t - t0) / Math.max(t1 - t0, 1e-9);
  return a.map((v, k) => Math.round(v + f * (b[k] - v)));
}
const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
const grad = stops => `linear-gradient(90deg, ${stops.map(([t, c]) => rgb(c) + ' ' + (100 * t).toFixed(0) + '%').join(', ')})`;
// orientation: v = the template's z axis in the image frame (x right, y down, z into the picture = down the beam =
// lower in the ice); hue from its direction in the image plane (15 deg steps), lightness from how far it points up
// (towards the electron source: light) or down (dark) - quantised, so a micrograph draws a few hundred paths at most
function orientColour(v) {
  const up = -v[2], hb = ((Math.round(Math.atan2(v[1], v[0]) * 12 / Math.PI) % 24) + 24) % 24, lb = Math.round(up * 4);
  return `hsl(${hb * 15},90%,${52 + 9 * lb}%)`;
}
// the legend's two discs: the axis pointing up (towards the source) and down; a point of a disc at (u, w) is an axis
// with that image-plane component (x right, y down), the disc's rim lying in the image plane
let ORIENT_DISCS = null;
function orientDiscs() {
  if (ORIENT_DISCS) return ORIENT_DISCS;
  ORIENT_DISCS = [1, -1].map(sg => {
    const n = 60, c = document.createElement('canvas'); c.width = c.height = n;
    const g = c.getContext('2d');
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const u = (x + 0.5) / n * 2 - 1, w = (y + 0.5) / n * 2 - 1, r2 = u * u + w * w;
      if (r2 > 1) continue;
      g.fillStyle = orientColour([u, w, -sg * Math.sqrt(1 - r2)]); g.fillRect(x, y, 1, 1);
    }
    return c.toDataURL();
  });
  return ORIENT_DISCS;
}
// the plane dz = a x + b y + c through a micrograph's kept picks (least squares, then without picks beyond 3.5
// robust sd): tilt (deg), direction (deg from +x towards +y) in which dz grows, spread of the depths about it (5-95 %)
function plane(xy, dz) {
  const n = dz.length; if (n < 12) return null;
  let ok = new Array(n).fill(true), p = null;
  const fit = () => {
    let cx = 0, cy = 0, m = 0;
    for (let i = 0; i < n; i++) if (ok[i]) { cx += xy[i][0]; cy += xy[i][1]; m++; }
    cx /= m; cy /= m;
    let sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0, sz = 0;
    for (let i = 0; i < n; i++) if (ok[i]) { const x = xy[i][0] - cx, y = xy[i][1] - cy, z = dz[i]; sxx += x * x; sxy += x * y; syy += y * y; sxz += x * z; syz += y * z; sz += z; }
    const det = sxx * syy - sxy * sxy; if (Math.abs(det) < 1e-9) return null;
    const a = (sxz * syy - syz * sxy) / det, b = (syz * sxx - sxz * sxy) / det;
    return {a, b, c: sz / m - a * cx - b * cy};
  };
  for (let it = 0; it < 2; it++) {
    p = fit(); if (!p) return null;
    const res = dz.map((z, i) => z - (p.a * xy[i][0] + p.b * xy[i][1] + p.c));
    const r0 = med(res.filter((_, i) => ok[i])), mad = 1.4826 * med(res.filter((_, i) => ok[i]).map(r => Math.abs(r - r0))) + 1e-6;
    const nk = res.map(r => Math.abs(r - r0) <= 3.5 * mad);
    if (nk.filter(Boolean).length >= 12) ok = nk; else ok.fill(true);
  }
  const res = dz.map((z, i) => z - (p.a * xy[i][0] + p.b * xy[i][1] + p.c)).sort((x, y) => x - y);
  const q = f => res[Math.min(res.length - 1, Math.max(0, Math.round(f * (res.length - 1))))];
  return Object.assign(p, {tilt: Math.atan(Math.hypot(p.a, p.b)) * 180 / Math.PI, dir: Math.atan2(p.b, p.a) * 180 / Math.PI, spread: q(0.95) - q(0.05)});
}

// each kept pick's colour (a CSS colour, quantised: picks of one colour share a path): depth, z-score or orientation
function pickColour(P, t, kept, colour, L) {
  const zs = P.score || [], dz = P.dz || [], A = P.axis || [];
  if (colour === 'pick') { const c = CelerisPickStyle.picks.get().color; return () => c; }
  if (colour.startsWith('v:') && P.values && P.values[colour.slice(2)]) {        // one of the picks' values
    const V = P.values[colour.slice(2)], kv = V.filter((v, i) => v != null && kept(i)).sort((a, b) => a - b);
    const lo = kv.length ? kv[Math.floor(0.05 * (kv.length - 1))] : 0, hi = kv.length ? kv[Math.floor(0.95 * (kv.length - 1))] : 1;
    return i => V[i] == null ? '#888' : rgb(ramp(SCORE, Math.round(Math.max(0, Math.min(1, (V[i] - lo) / Math.max(hi - lo, 1e-9))) * 31) / 31));
  }
  if (colour === 'angle' && A.length) return i => orientColour(A[i]);
  if (colour === 'depth' && dz.length) return i => rgb(ramp(DEPTH, Math.round((0.5 + 0.5 * Math.max(-1, Math.min(1, dz[i] / L))) * 31) / 31));
  let zmax = t + 1; P.xy.forEach((_, i) => { if (kept(i) && zs[i] > zmax) zmax = zs[i]; });
  return i => rgb(ramp(SCORE, Math.round(Math.max(0, Math.min(1, (zs[i] - t) / Math.max(zmax - t, 1e-6))) * 31) / 31));
}

// The running Pick panel and the full TemplateMatch viewer draw the same rings and colour scales.
function drawPicks(g, P, px, u, kept, t, colour, L, below, axes = false) {
  const r = 0.5 * (P.diameter_a || 150) / px, PS = CelerisPickStyle.picks, lw = PS.get().width * u;   // the shared pick look
  if (below) {                                      // below the threshold: grey dashes
    g.beginPath();
    P.xy.forEach((q, i) => { if (!kept(i)) { g.moveTo(q[0] / px + r, q[1] / px); g.arc(q[0] / px, q[1] / px, r, 0, 2 * Math.PI); } });
    PS.dim(g, u);
  }
  const col = pickColour(P, t, kept, colour, L);
  const bins = new Map();                                       // one path per colour (quantised)
  P.xy.forEach((q, i) => {
    if (!kept(i)) return;
    const k = col(i);
    if (!bins.has(k)) bins.set(k, []);
    bins.get(k).push(i);
  });
  const ring = () => { g.beginPath(); bins.forEach(ii => ii.forEach(i => { const q = P.xy[i]; g.moveTo(q[0] / px + r, q[1] / px); g.arc(q[0] / px, q[1] / px, r, 0, 2 * Math.PI); })); };
  const A = axes && P.axis && P.axis.length === P.xy.length ? P.axis : null;
  const sticks = ii => ii.forEach(i => { const q = P.xy[i], v = A[i]; g.moveTo(q[0] / px, q[1] / px); g.lineTo(q[0] / px + 0.9 * r * v[0], q[1] / px + 0.9 * r * v[1]); });
  const a0 = g.globalAlpha; g.globalAlpha = PS.get().opacity;
  if (PS.get().outline) {                                       // a dark halo: every colour shows on grey
    g.lineWidth = lw + 2.4 * u; g.strokeStyle = PS.HALO; ring(); g.stroke();
    if (A) { g.beginPath(); bins.forEach(sticks); g.lineWidth = 2 * lw + 2.4 * u; g.stroke(); }
  }
  bins.forEach((ii, k) => {
    g.strokeStyle = k; g.lineWidth = lw; g.beginPath();
    ii.forEach(i => { const q = P.xy[i]; g.moveTo(q[0] / px + r, q[1] / px); g.arc(q[0] / px, q[1] / px, r, 0, 2 * Math.PI); });
    g.stroke();
    if (A) { g.lineWidth = 2 * lw; g.lineCap = 'round'; g.beginPath(); sticks(ii); g.stroke(); }
  });
  g.globalAlpha = a0;
}

// The micrographs searched so far, in the order they finished (searches may finish out of input order): the slider,
// the plots and the numbers share these indices. A catalog row without picks is one not searched yet; one with zero
// picks is kept. live: the job's snapshot - its newest record fills in a timing the row does not have yet, and never
// overrides a re-flagged count or threshold of the catalog.
function searched(rows, live) {
  const newest = live && live.newest_record;
  return rows.filter(r => r.picks != null).map(r => {
    if (!newest || newest.stem !== r.stem || r.seconds != null) return r;
    return {...r, seconds: newest.seconds, done_t: r.done_t ?? newest.t, threshold: r.threshold ?? newest.threshold};
  }).sort((a, b) => (a.done_t ?? a.t) - (b.done_t ?? b.t)).map((r, i) => ({...r, i: i + 1}));
}

// the micrograph held on a job's page (Follow off), for the page drawn again within moments: when the job ends the
// dashboard or the page itself draws it anew, into a new stage element
const PINS = new Map(), PIN_MS = 120000;
const conf = {MANY_MICS: 2000};  // more micrographs than this: the every-micrograph scatter charts are one WebGL figure (conf: tests)
const CHART_REST_MS = 150;       // a step's wait before the every-micrograph charts mark the shown one
async function mount(st, o) {
  if (!document.getElementById('tm-style')) {
    const s = document.createElement('style'); s.id = 'tm-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, name = j.name, api = o.api, enc = encodeURIComponent;
  // one mount per container: a page drawn again into the same element (the Live stage refocused, the job reloaded) takes
  // the token, and everything an older mount still has under way (its poll, pictures, plots, an Apply) ends there
  if (st._tmOff) { try { st._tmOff(); } catch (e) {} }       // (the mount before: its listeners and observers end here)
  const token = st._tmMount = {};
  const alive = () => st._tmMount === token && o.alive();
  const offs = [];
  st._tmOff = () => { st._tmOff = null; if (st._tmMount === token) st._tmMount = null; offs.splice(0).forEach(f => { try { f(); } catch (e) {} }); };
  const mics = o.mics || (() => micsOf(name)), forget = o.forget || (() => forgetMics(name));     // eslint-disable-line no-undef
  // the micrograph a reload of this job's page keeps (the page's own reload when the job ends)
  const pinKey = (o.project || '') + '|' + name;
  // (left in PINS until a mount has shown it: a page drawn again before its first results keeps it too)
  let pin = PINS.get(pinKey) || null;
  pin = pin && Date.now() - pin.t < PIN_MS ? pin.stem : null;
  const wp = u => (typeof withProject === 'function' ? withProject(u) : u);      // eslint-disable-line no-undef
  let running = j.status === 'running';
  st.className = 'stage';
  st.innerHTML = `<div class="mp pk tm">${document.getElementById('kpis') ? '' : '<div class="kstrip local"></div>'}
    <div class="hero mphero">
      <figure class="mpmic"><canvas id="tmc" aria-label="micrograph with its template-matching picks"></canvas>
        <div class="tm3d" id="tm3d" aria-label="the micrograph and its picks in 3D: each pick at its depth in the ice">
          <div id="tm3dp"></div>
          <div class="tm3dctl"><label title="vertical exaggeration of the depths (1: true scale, the start; the value chosen is kept)">depth × <input type="range" id="tm3dx" min="1" max="15" step="0.5" aria-label="depth exaggeration"><span id="tm3dxv"></span></label>
            <label class="tog"><input type="checkbox" id="tm3di" checked> ice plane</label><label class="tog"><input type="checkbox" id="tm3ds" checked> stems</label>
            <label class="tog" title="each pick's orientation: the template's z axis as a short vector, coloured as the picks"><input type="checkbox" id="tm3da"> axes</label>
            <button id="tm3dr" title="back to the starting view">reset view</button></div>
          <div class="tm3dhint">drag: turn · wheel: zoom · up = higher in the ice</div>
        </div>
        <figcaption><span class="seg" role="group" aria-label="view"><button data-v="2d" title="the micrograph with its picks">2D</button><button data-v="3d" title="the picks at their depths in the ice, above the micrograph">3D</button></span><span class="tmleg" id="tmleg"></span></figcaption></figure>
      <div class="hside mpside">
        <div class="mpgrid">
          <div class="panel mpctl">
            <div class="lhead"><span id="tmstate"></span> <span id="tmn" class="muted"></span></div>
            ${running ? '<div class="tmprog" id="tmprog"></div>' : ''}
            <table class="mpt" id="tmt"></table>
            <div id="tmdet"></div>
            <div id="tmlast" class="muted lastline"></div>
          </div>
          <div class="panel thg"><div id="tmhist" class="pkhist"></div><div id="tmcrops"></div></div>
          <div class="tmplots">
            <div class="tmsv"><div class="tmsvh"><b style="color:var(--ink)">Side view</b><span>along</span><span class="seg" role="group" aria-label="side view along">
              <button data-ax="tilt" title="the direction in which the ice goes deeper (the fitted plane's slope)">the tilt</button><button data-ax="x">x</button><button data-ax="y">y</button></span></div><div id="tmside"></div></div>
            <div id="tmdepth"></div>
          </div>
          <div class="panel mpl" id="tml"><div class="mplh"><b>Micrographs</b><select id="tmls" aria-label="order of the micrographs">
            <option value="i">as searched</option><option value="most">most picks first</option><option value="few">fewest first</option><option value="none">without picks</option><option value="star">starred</option></select></div>
            <div class="mplw" tabindex="0" role="region" aria-label="micrographs, one row each"><table><thead><tr><th>#</th><th>micrograph</th><th class="n">picks</th><th class="n" title="median depth of the picks (nm)">Δz</th><th class="n" title="defocus (µm)">µm</th></tr></thead><tbody id="tmlb"></tbody></table></div></div>
        </div>
      </div>
    </div>
    <section class="jsec tmangs"><h2>Orientations <span class="muted">the template orientations of the kept picks, per bin of equal solid angle · choose the colours, scale and bins; Save figure makes a file for a paper</span></h2>
      <div class="tmang" id="tmang" style="max-width:980px"></div></section>
    <section class="jsec mpall"><h2>Every micrograph <span class="muted">click a point to open that micrograph · depths in nm, Δz > 0 lower in the ice</span></h2>
      <div class="tmall" id="tmall"></div></section></div>`;
  const $ = s => st.querySelector(s);
  // the page ends as its elements leave the document (#main or the stage written over: another job opened, Live drawn,
  // an error shown there) - its observers, helpers and poll then, not at the next mount into this element
  const root0 = st.firstElementChild;
  if (window.MutationObserver && root0) {
    const mo = new MutationObserver(() => { if (!root0.isConnected && st._tmMount === token && st._tmOff) st._tmOff(); });
    mo.observe(document.body, {childList: true, subtree: true});
    offs.push(() => mo.disconnect());
  }
  // the bar above the micrograph and its Tools panel (web/mictools.js): ‹ › and the name in the bar; the display and
  // pick controls and the threshold in the panel (the side keeps the histogram, the hardest calls and the plots)
  const TP = window.CelerisMicTools ? CelerisMicTools.panel({host: $('.mpmic'), before: $('#tmc')}) : null;
  {
    const navH = `<button type="button" id="tmp" aria-label="previous micrograph" title="previous micrograph (←)">‹</button><input type="range" id="tmr" min="1" max="1" value="1" aria-label="micrograph"><button type="button" id="tmx" aria-label="next micrograph" title="next micrograph (→)">›</button>`;
    const capH = `<span class="cap" id="tmcap">${running ? 'Waiting for the first search result…' : 'loading…'}</span>`;
    const dispH = `<label class="tog"><input type="checkbox" id="tmf" ${running ? 'checked' : ''}> Follow the newest micrograph</label>
      <div class="lp"><label for="tmlp">Low-pass filter</label><input type="range" id="tmlp" min="0" max="60" step="1"><span id="tmlpv"></span></div>
      <div id="tmmdc"></div>`;
    const picksH = `<div class="tmrow"><span>Colour picks by</span><span class="seg" role="group" aria-label="colour picks by">
              <button data-c="pick" title="every pick in the pick colour (Colour: the same on every page that draws picks)">plain</button><button data-c="depth" title="each pick's depth in the ice: its defocus offset from the micrograph's CTF fit">depth (Δz)</button><button data-c="score" title="each pick's z-score">z-score</button><button data-c="angle" title="each pick's orientation: the direction of the template's z axis in the micrograph (hue: its direction in the image plane; light: pointing up, towards the electron source; dark: down)">orientation</button></span>
              <select id="tmcv" aria-label="colour picks by a value" title="colour the picks by one of their values (blue: low, yellow: high; 5th-95th percentile of the kept picks)"><option value="">value…</option></select>
              <label class="tog" style="margin:0"><input type="checkbox" id="tmk" checked> picks</label><label class="tog" style="margin:0" title="each pick's orientation drawn as a line: the template's z axis (2D: projected on the micrograph - short: along the beam)"><input type="checkbox" id="tmax"> axes</label><label class="tog" style="margin:0"><input type="checkbox" id="tmb"> below the threshold</label>
              ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('tmps', {label: 'Colour', title: 'the pick colour (one colour), line width, opacity and dark outline: one setting for every page that draws picks'}) : ''}</div>
            <div class="rgn"><label class="tog" title="the region map (trained on single-particle micrographs: not validated on lamellae)"><input type="checkbox" id="rgon"> Show regions <span class="rgkey"><i class="film"></i>film <i class="thick"></i>thick <i class="edge"></i>edge <i class="cont"></i>contamination</span></label>
              <div class="lp" id="rgrow" style="display:none"><label for="rgmin" title="picks with a lower probability of lying on pickable ice are left out; Apply carries this limit">Lowest P(ice)</label><input type="range" id="rgmin" min="0" max="0.9" step="0.05" value="0"><span id="rgminv">off</span></div>
              <div class="muted" id="rgnote"></div></div>
      <div id="tmth" class="thbar"></div>`;
    if (TP) { TP.slot('nav').innerHTML = navH; TP.slot('name').innerHTML = capH; TP.add('display', dispH); TP.add('picks', picksH); }
    // the threshold on the bar (as a picking job's panel): one click from its slider, which lives in Tools
    if (TP && TP.slot('end')) {
      TP.slot('end').insertAdjacentHTML('afterbegin', `<button type="button" id="tmchip" class="quiet" hidden title="the threshold: the slider and Apply to all micrographs (Tools › Picks)">Threshold <b id="tmchv"></b> ▾</button>`);
      $('#tmchip').onclick = e => { e.stopPropagation(); if (TP.isOpen && TP.isOpen() && $('#tmth') && $('#tmth').offsetParent) TP.close(); else { TP.show('picks'); const r = $('#tmthr') || $('#tmfdr'); if (r) r.focus(); } };
    }
    else $('.mpctl').insertAdjacentHTML('afterbegin', `<div class="mpnav">${navH}</div>${capH}${dispH}${picksH}`);
  }
  let rows = [], sel = 0, pk = null, live = null, thPrev = null, offset = 0, timer = null;
  const exact = P => typeof storedValues === 'function' ? storedValues(P) : P;     // (dash.js: the stored values exactly)
  let cropsAt = null, cropsSeq = 0;     // (cropsSeq: the request whose answer is drawn - an older one's tiles never come back)
  // stars (web/stars.js): ★ / S in the bar, "★ N starred · only these" and the tags in the Tools panel; the list marks them
  const SR = window.CelerisStars && TP ? CelerisStars.attach({host: $('.mpmic'), stem: () => sel && rows[sel - 1] ? rows[sel - 1].stem : '', stems: () => rows.map(r => r.stem),
    job: name, panel: TP.fallback ? null : TP, bar: TP.fallback ? TP.slot('star') : null, onChange: () => { listKey = ''; micList(); }}) : null;
  const stepMic = d => show(SR ? SR.next(rows.map(r => r.stem), (sel || 1) - 1, d) + 1 : (sel || 1) + d, true);
  let resKey = null, shownKey = null, pkStale = false, thFresh = false, tickGen = 0, retries = 0;       // the results drawn (catalog revision, threshold revision, newest record); the shown micrograph's picks
  let thBy = null, fdrPrev = null;          // the page's choice: keep by z or by the FDR against the decoys (tmfdr), the rate
  let colour = 'depth', axis = 'tilt', L = 300;                   // L: the depth colour scale's half range (A)
  let view = '2d', exag = 1, ice3d = true, stems3d = true, axes = false;   // the hero: micrograph (2d) or the 3D scene
  try { axes = localStorage.getItem('celeris-tm-axes') === '1'; } catch (e) {}
  try { view = localStorage.getItem('celeris-tm-view') === '3d' ? '3d' : '2d'; exag = +(localStorage.getItem('celeris-tm-exag') || 1); } catch (e) {}
  try { colour = localStorage.getItem('celeris-tm-colour') || 'pick'; } catch (e) {}     // one colour (pickstyle.js) unless chosen
  let lp = 20; try { lp = +(localStorage.getItem('celeris-lowpass') ?? 20); } catch (e) {}
  // the rules being edited (null: as the job has them) and the value the Filters histogram shows
  let rules = null, ruleCol = 'log_p', wantFocus = null;      // wantFocus: a control to focus once the filters are drawn again
  const jobRules = () => (pk && pk.threshold_state && pk.threshold_state.rules) || [];
  const curRules = () => rules ?? jobRules();
  const rulesText = rl => rl.map(r => r.min != null && r.max != null ? `${r.col} ${fv(r.min, 3)}..${fv(r.max, 3)}` : r.min != null ? `${r.col} ≥ ${fv(r.min, 3)}` : `${r.col} ≤ ${fv(r.max, 3)}`).join(', ');
  const sameRules = (a, b) => JSON.stringify(a.map(r => [r.col, r.min ?? null, r.max ?? null])) === JSON.stringify(b.map(r => [r.col, r.min ?? null, r.max ?? null]));
  // a pick inside the rules (pickrules.js, the server's rules_mask): the values with the z-score among them
  const _vs = new WeakMap();
  const withScore = P => { let v = _vs.get(P); if (!v) { v = Object.assign({score: P.score}, P.values); _vs.set(P, v); } return v; };
  const inRules = (V, i, skip) => window.CelerisPickRules ? CelerisPickRules.inside(curRules(), V, i, skip) : true;
  const ruleOK = (P, i, skip) => !(P && P.values) ? true : (P.elig_nr ? !!P.elig_nr[i] : true) && inRules(withScore(P), i, skip);
  const T = () => o.theme(), cfg = {displaylogo: false, responsive: true, displayModeBar: false};
  // kept / below colours of web/charts.json "score_split" (the saved figures' histograms use the same)
  const splitOf = async Th => {
    const c = o.charts ? await o.charts().then(x => x.score_split).catch(() => null) : null;
    return c ? {k: o.chartColour(Th, c.kept.colour), ko: c.kept.opacity, d: o.chartColour(Th, c.dropped.colour), do: c.dropped.opacity}
      : {k: o.css('--s1'), ko: 0.85, d: Th.ink3, do: 0.7};
  };
  // the z threshold drawn; none while the picks are kept by the FDR (the stored keep is drawn then: the catalog's
  // threshold column holds the snr cut)
  // (a running job keeps by z whatever its setting: the FDR's cut is applied when it ends)
  // (a stopped FDR job with no FDR measured - no decoys yet - is kept by z, as its Apply sends: previewed by z too)
  const byFdrNow = () => { const ts = pk && pk.threshold_state; return !running && thPrev == null && (thBy || (ts && ts.threshold_by) || (live && live.threshold_by) || 'z') === 'fdr' && !!(ts && ts.fdr_state && ts.fdr_state.fdr_available); };
  // the job's fixed z (its params' threshold, any but 0 - 0 / none: automatic, as threshold_for) - not when going
  // back to z from the FDR, which Apply makes automatic
  const fixedZ = () => { const ts = pk && pk.threshold_state; return ts && ts.threshold != null && +ts.threshold !== 0 && !backToZ() && !byFdrNow() ? +ts.threshold : null; };
  // Which candidates of a payload (a micrograph's picks, or the job's sample) are kept. Until the threshold, the filters
  // or the P(ice) limit are edited on the page: the stored flags, so the picks drawn and counted are the catalog's -
  // each micrograph by its own automatic threshold, by the FDR's cut, at the job's P(ice) limit. Being edited: at the
  // value tried (else the micrograph's own threshold), inside the filters and at or above the limit.
  // (a rate tried on the FDR slider, or keeping by the FDR tried on a z job: the snr cut of that rate, on the picks' snr)
  // (filters or the P(ice) limit edited on a job kept by the FDR: its cut as stored - Apply measures it again against
  // the decoys with the candidates the edited filters leave)
  const fdrEdited = () => byFdrNow() && (rules != null || (rg.on && rg.moved));
  const fdrTry = () => { const ts = pk && pk.threshold_state; return !running && thPrev == null && ts && (fdrPrev != null || (thBy === 'fdr' && ts.threshold_by !== 'fdr') || fdrEdited()) ? fdrInfo() : null; };
  const editing = () => thPrev != null || rules != null || (rg.on && rg.moved) || !!fdrTry() || backToZ();
  const jobLimit = () => { const ts = pk && pk.threshold_state; return ts ? ts.min_ice || 0 : 0; };
  const iceLimit = P => rg.on && rg.moved ? rg.min : P.limit ?? jobLimit();
  // left out by the P(ice) limit: a candidate without a P(ice) value (null: a job that ran without the region column,
  // or a micrograph picked before it) is not - Apply measures it on its micrograph (rule_values). A micrograph's
  // candidate: its stored value, else the one measured on the page (regionice)
  const iceOut = (v, lim) => lim > 0 && v != null && v < lim;
  const iceAt = (P, ice) => i => P.region && P.region[i] != null ? P.region[i] : ice && ice[i] != null ? ice[i] : null;
  // the job's sample lacks P(ice) values while a limit counts: its counts leave that limit out for those candidates
  const iceUnknown = () => { const lim = iceLimit(pk || {}); return editing() && lim > 0 && !!pk && !!pk.score && !(pk.region && pk.region.length === pk.score.length && pk.region.every(v => v != null)); };
  const iceNote = () => iceUnknown() ? ' · P(ice) is not known for every candidate here: the limit is measured on each micrograph when applied' : '';
  // the z threshold of a micrograph's picks (zAt; drawn and in the legend)
  const tOf = P => { const f = zAt(P || {}); return f ? f(0) : null; };
  const keptOf = (P, ice) => {
    const zs = P.score || [], kp = P.keep || [];
    if (!editing() || !zs.length) return i => !!kp[i];
    const lim = iceLimit(P), reg = iceAt(P, ice), rest = i => ruleOK(P, i) && !iceOut(reg(i), lim);
    const F = fdrTry(), snr = F && P.values && P.values.snr;
    if (F && snr && snr.length === zs.length) return i => F.cut != null && snr[i] >= F.cut && rest(i);
    const zt = zAt(P);
    if (!zt) return i => !!kp[i] && rest(i);
    return i => { const v = zt(i); return v != null && zs[i] >= v && rest(i); };     // (no threshold: not kept, as Apply)
  };
  // The z threshold each candidate of a payload is judged by (null: none - kept by the FDR's cut, the stored flags),
  // from the mode's own field as Apply keeps (pickthreshold.threshold_for): tried on the slider, that value; the
  // job's fixed z; else "automatic" - each micrograph's own (auto_threshold of a micrograph's picks, auto_th per
  // candidate of the job's sample; back to z from the FDR too). A micrograph's catalog threshold (its keep's: maybe a
  // fixed z or the snr cut) is never read as one. A candidate without an automatic threshold is not kept, as Apply.
  const backToZ = () => { const ts = pk && pk.threshold_state; return !running && thPrev == null && thBy === 'z' && !!ts && ts.threshold_by === 'fdr'; };
  const autoOf = P => P.auto_th && P.auto_th.length === (P.score || []).length ? i => P.auto_th[i] : P.auto_threshold != null ? () => P.auto_threshold : null;
  const zAt = P => {
    if (thPrev === 0) { const a = autoOf(P); return a ? i => a(i) : () => null; }     // (0 applied is automatic: threshold_for)
    if (thPrev != null) return () => thPrev;
    if (byFdrNow()) return null;
    const fixed = fixedZ();
    if (fixed != null) return () => fixed;
    const auto = autoOf(P);
    return auto ? i => auto(i) : () => null;
  };
  const autoMed = () => pk && pk.auto_th ? med(pk.auto_th.filter(v => v != null)) : null;     // (each candidate's stored automatic z)
  // the z threshold shown (slider, chip, line): tried, fixed, else the median automatic one; a running job's snapshot
  // before its candidates are read
  const th = () => byFdrNow() ? null : thPrev ?? fixedZ() ?? autoMed() ?? (pk && pk.score && pk.score.length ? null : live && live.threshold);

  // ---- the micrograph: unfiltered from the server, low-passed and stretched here, picks drawn here
  let micImg = null, micPicks = null, micStem = '', micApix = null, imgStem = '';      // imgStem: the micrograph micImg is of (the one before, until the next has loaded)
  // Å per pixel of the micrograph picture as served
  const micPx = () => { const W = micImg.naturalWidth, P0 = micPicks; return P0 && P0.apix && P0.shape ? P0.apix * P0.shape[1] / W : micApix || 1; };
  // the micrograph tools (web/mictools.js): measure, zoom, scale bar, save image (the 2D view)
  const MT = window.CelerisMicTools ? CelerisMicTools.attach({el: $('#tmc'), panel: TP, key: () => name + ':' + micStem, name: () => [name, micStem],
    apix: () => micImg && micImg.naturalWidth && ((micPicks && micPicks.apix && micPicks.shape) || micApix) ? micPx() : 0,
    full: () => micStem ? {job: name, stem: micStem, lowpass: lp} : null}) : null;
  // (the helpers end by themselves once their elements have left the page; a remount ends them at once)
  offs.push(() => { if (MT && MT.detach) MT.detach(); }, () => { if (SR && SR.destroy) SR.destroy(); }, () => { if (TP && TP.destroy) TP.destroy(); });
  // the picture low-passed (lp), its grey levels set (web/micdisplay.js: Levels, Flatten, Invert) into canvas c at
  // W x H; returns its context
  let tmMd = null;
  const paintGray = (c, W, H) => {
    const px = micPx() * micImg.naturalWidth / W, sigma = lp ? 0.1874 * lp / px : 0;
    const r = CelerisMicDisplay.draw(c, micImg, {width: W, height: H, sigma, flatPx: CelerisMicDisplay.flatSigma(px, 0)});
    if (tmMd && W === micImg.naturalWidth) tmMd.update(r);
    return c.getContext('2d', {willReadFrequently: true});
  };
  // the region map over the micrograph and the P(ice) limit (as the Pick panel's: dash.js)
  const rg = {on: false, min: 0, img: null, ice: null};
  const rgLoad = stem => {
    if (!rg.on || !stem) return;
    rg.img = null; rg.ice = null;
    const im = new Image();
    im.onload = () => { if (micStem === stem && alive()) { rg.img = im; drawMic(); } };
    im.src = wp(`/api/project/regions.png?job=${enc(name)}&stem=${enc(stem)}`);
    api(`/api/project/regionice?job=${enc(name)}&stem=${enc(stem)}`).then(d => {
      if (micStem !== stem || !alive()) return;
      rg.ice = d.region;
      const a = d.area || {};
      $('#rgnote').textContent = Object.keys(a).map(k => `${k} ${(100 * a[k]).toFixed(0)}%`).join(' · ');
      drawMic(); mineTable(); sidePlots();          // (the micrograph's numbers with the values measured)
    }).catch(() => {});
  };
  const drawMic = () => {
    const c = $('#tmc'); if (!alive() || !c || !micImg || !micImg.naturalWidth) return;
    const W = micImg.naturalWidth, H = micImg.naturalHeight;
    if (c.width !== W || c.height !== H) st.style.setProperty('--ar', (W / H).toFixed(4));
    const g = paintGray(c, W, H), px = micPx();
    if (view === '3d') want3d();
    if (rg.on && rg.img && rg.img.naturalWidth) { g.imageSmoothingEnabled = false; g.drawImage(rg.img, 0, 0, W, H); g.imageSmoothingEnabled = true; }
    const P = micPicks; if (!P || !P.xy || !P.xy.length || !$('#tmk').checked || !(P.apix || micApix) || imgStem !== micStem) return;   // (the next micrograph's picks came before its picture: not on the last one's)
    drawPicks(g, P, px, CelerisPickStyle.unit(c, W / 900), keptOf(P, rg.ice), tOf(P), colour, L, $('#tmb').checked, axes);
  };
  // ---- the 3D scene: the micrograph as a plane under its picks, each pick at (x, y, height = -Δz); Plotly gl3d
  let surf = null, raf = 0, ro = null;
  const CAM = {eye: {x: -1.25, y: 1.55, z: 0.95}, up: {x: 0, y: 0, z: 1}, center: {x: 0, y: 0, z: -0.1}};
  const want3d = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw3d(); }); };
  const draw3d = async () => {
    const el = $('#tm3dp'); if (!alive() || view !== '3d' || !el || !micImg || !micImg.naturalWidth || imgStem !== micStem) return;
    const Pl = await CelerisPlots.plotly();
    if (!alive() || view !== '3d' || !$('#tm3dp') || imgStem !== micStem) return;
    const W0 = micImg.naturalWidth, H0 = micImg.naturalHeight, apx = micPx(), WA = W0 * apx / 10, HA = H0 * apx / 10;   // nm
    const key = `${imgStem}|${lp}|${apx}|${W0}`;
    if (!surf || surf.key !== key) {                               // the plane's texture: the picture, ~240 px across
      const f = Math.min(1, 240 / Math.max(W0, H0)), w = Math.max(8, Math.round(W0 * f)), h = Math.max(8, Math.round(H0 * f));
      const d = paintGray(document.createElement('canvas'), w, h).getImageData(0, 0, w, h).data;
      const col = []; for (let y = 0; y < h; y++) { const r = new Array(w); for (let x = 0; x < w; x++) r[x] = d[(y * w + x) * 4]; col.push(r); }
      surf = {key, col, xs: Array.from({length: w}, (_, i) => (i + 0.5) * WA / w), ys: Array.from({length: h}, (_, i) => (i + 0.5) * HA / h)};
    }
    const P = micPicks || {}, m = mine(), t = tOf(P), zs = P.score || [];
    const hts = m && m.dz.length ? m.dz.map(v => -v / 10) : [];
    const lo = Math.min(0, ...hts), hi = Math.max(0, ...hts), span = Math.max(hi - lo, 8);
    const floor = lo - 0.18 * span, top = hi + 0.08 * span;
    const tr = [{type: 'surface', x: surf.xs, y: surf.ys, z: surf.col.map(r => r.map(() => floor)), surfacecolor: surf.col,
      cmin: 0, cmax: 255, colorscale: [[0, '#000'], [1, '#fff']], showscale: false, hoverinfo: 'skip', name: 'micrograph',
      lighting: {ambient: 1, diffuse: 0, specular: 0, roughness: 1, fresnel: 0}, contours: {x: {highlight: false}, y: {highlight: false}, z: {highlight: false}}}];
    if (m && m.xy.length && $('#tmk').checked) {
      const X = m.xy.map(q => q[0] / 10), Y = m.xy.map(q => q[1] / 10);
      const Z = hts.length ? hts : m.xy.map(() => 0);
      const set = new Set(m.idx), colOf = pickColour(P, t, i => set.has(i), colour, L);
      const cl = m.idx.map(i => colOf(i));
      if (stems3d) {
        const sx = [], sy = [], sz = [];
        X.forEach((x, k) => { sx.push(x, x, null); sy.push(Y[k], Y[k], null); sz.push(Z[k], floor, null); });
        tr.push({type: 'scatter3d', mode: 'lines', x: sx, y: sy, z: sz, line: {color: 'rgba(210,210,210,0.28)', width: 1.5}, hoverinfo: 'skip', name: 'stems'});
      }
      const A = axes && P.axis && P.axis.length === (P.xy || []).length ? P.axis : null;
      if (A) {                                                     // the template's z axis: one trace per colour
        const len = 0.6 * (P.diameter_a || 150) / 10, segs = new Map();     // nm; the height shrunk by the exaggeration
        m.idx.forEach((i, k) => {
          const v = A[i], c = cl[k];
          if (!segs.has(c)) segs.set(c, {x: [], y: [], z: []});
          const q = segs.get(c);
          q.x.push(X[k], X[k] + len * v[0], null); q.y.push(Y[k], Y[k] + len * v[1], null); q.z.push(Z[k], Z[k] - len * v[2] / exag, null);
        });
        segs.forEach((q, c) => tr.push({type: 'scatter3d', mode: 'lines', x: q.x, y: q.y, z: q.z, line: {color: c, width: 5},
          hoverinfo: 'skip', name: 'axes'}));
      }
      const bw = el.getBoundingClientRect().width || 600;
      const sz = Math.max(3, Math.min(9, 0.3 * (P.diameter_a || 150) / 10 / Math.max(WA, HA) * bw));   // ~1/3 of the particle: crowded micrographs stay readable
      tr.push({type: 'scatter3d', mode: 'markers', x: X, y: Y, z: Z, name: 'picks',
        customdata: m.idx.map((i, k) => [zs[i] ?? null, m.dz.length ? m.dz[k] / 10 : null]),
        marker: {size: A ? Math.max(2.5, 0.45 * sz) : sz, color: cl, opacity: 0.95, line: {color: 'rgba(0,0,0,0.6)', width: 0.5}},
        hovertemplate: 'x %{x:.0f} nm, y %{y:.0f} nm<br>Δz %{customdata[1]:.1f} nm · z %{customdata[0]:.2f}<extra></extra>'});
    }
    if ($('#tmb').checked && P.xy && P.xy.length) {                // below the threshold: small grey points
      const kp = keptOf(P, rg.ice), ib = P.xy.map((_, i) => i).filter(i => !kp(i));
      if (ib.length) tr.push({type: 'scatter3d', mode: 'markers', x: ib.map(i => P.xy[i][0] / 10), y: ib.map(i => P.xy[i][1] / 10),
        z: ib.map(i => P.dz ? -P.dz[i] / 10 : 0), marker: {size: 2.5, color: 'rgba(170,170,170,0.7)'}, name: 'below',
        customdata: ib.map(i => zs[i] ?? null), hovertemplate: 'below the threshold · z %{customdata:.2f}<extra></extra>'});
    }
    const pl = m && m.pl;
    if (ice3d && pl) {                                             // the plane fitted to the picks' depths
      const xs = [0, WA], ys = [0, HA], hz = (x, y) => -(pl.a * x * 10 + pl.b * y * 10 + pl.c) / 10, you = o.css('--you') || '#5aa0ff';
      tr.push({type: 'surface', x: xs, y: ys, z: ys.map(y => xs.map(x => hz(x, y))), opacity: 0.28, showscale: false, hoverinfo: 'skip',
        colorscale: [[0, you], [1, you]], name: 'ice plane',
        lighting: {ambient: 1, diffuse: 0, specular: 0}, contours: {x: {highlight: false}, y: {highlight: false}, z: {highlight: false}}});
    }
    const M = Math.max(WA, HA), ax = (title, extra) => Object.assign({title: {text: title, font: {size: 11, color: '#bbb'}}, color: '#9a9a9a',
      gridcolor: 'rgba(255,255,255,0.12)', zerolinecolor: 'rgba(255,255,255,0.25)', showbackground: false, tickfont: {size: 10, color: '#aaa'}}, extra);
    const lay = {paper_bgcolor: '#000', margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: false, uirevision: 'tm3d',
      hoverlabel: {bgcolor: '#111', bordercolor: '#444', font: {color: '#eee', size: 11.5}},
      scene: {uirevision: 'tm3d', dragmode: 'turntable', camera: CAM, aspectmode: 'manual',
        aspectratio: {x: WA / M, y: HA / M, z: Math.max(0.05, exag * (top - floor) / M)},
        xaxis: ax('x (nm)', {range: [0, WA]}), yaxis: ax('y (nm)', {range: [HA, 0]}),
        zaxis: ax('height (nm): −Δz', {range: [floor - 0.01 * span, top]})}};
    await Pl.react(el, tr, lay, {displaylogo: false, displayModeBar: false, responsive: true, scrollZoom: true});
    if (!alive()) return;                                // (the mount ended while it drew: no observer for the next one's element)
    if (!ro && window.ResizeObserver) { ro = new ResizeObserver(() => { const e = $('#tm3dp'); if (alive() && e && view === '3d' && e.data) Pl.Plots.resize(e); }); ro.observe($('#tm3d')); offs.push(() => ro.disconnect()); }
  };
  const setView = v => {
    view = v; try { localStorage.setItem('celeris-tm-view', v); } catch (e) {}
    $('.tm').classList.toggle('v3d', v === '3d');
    st.querySelectorAll('[data-v]').forEach(b => { b.classList.toggle('on', b.dataset.v === v); b.setAttribute('aria-pressed', b.dataset.v === v); });
    if (v === '3d') want3d(); else drawMic();
  };
  const legend = () => {
    const P = micPicks || {}, t = tOf(P), zs = (P.score || []).filter(z => t == null || z >= t);
    const el = $('#tmleg'); if (!el || !alive()) return;
    if (colour === 'pick') { el.innerHTML = ''; el.title = ''; return; }
    if (colour.startsWith('v:')) { const c = colour.slice(2); el.innerHTML = `<span>low</span><i style="background:${grad(SCORE)}"></i><span>high</span><span class="t">${esc(c)}</span>`; el.title = ((pk && pk.value_names) || {})[c] || c; return; }
    if (colour === 'angle' && (P.axis || []).length) {
      const [up, dn] = orientDiscs();
      el.innerHTML = P.axis_signless ? `<span class="t">axis</span><img src="${up}" alt="" width="30" height="30"><span>hue: direction in the image · no sign (symmetry ${esc(P.sym || '')})</span>`
        : `<span class="t">axis up</span><img src="${up}" alt="" width="30" height="30"><img src="${dn}" alt="" width="30" height="30"><span class="t">down</span><span>hue: direction in the image</span>`;
      el.title = 'Each pick\'s orientation: the template\'s z axis (its map\'s frame) in the micrograph. Left disc: the axis points up, towards the electron source (light at the centre: straight up); right disc: down, into the sample (dark at the centre); the rims: lying in the image plane, the hue giving its direction (x right, y down, as the picture). Up / down assume the template\'s hand is right.';
      return;
    }
    if (colour === 'depth') el.innerHTML = `<span class="t">higher</span><i style="background:${grad(DEPTH)}"></i><span class="t">lower</span><span>Δz ${fv(-L / 10)} … +${fv(L / 10)} nm</span><span class="t" title="${esc(SIGN_TEXT)}" style="cursor:help">ⓘ</span>`;
    else el.innerHTML = `<span>z ${t != null ? fv(t, 1) : ''}</span><i style="background:${grad(SCORE)}"></i><span>${zs.length ? fv(Math.max(...zs), 1) : ''}</span>`;
    el.title = colour === 'depth' ? SIGN_TEXT : 'z-score: (best correlation - mean) / sd over all orientations and defocus planes at that pixel';
  };
  let micIm = null;                                  // (the picture asked for last: let go when the page ends)
  offs.push(() => { if (micIm && window.CelerisMicImg && CelerisMicImg.release) CelerisMicImg.release('tm', micIm); });
  const loadMic = (stem, key) => {
    micStem = stem; micApix = null; rgLoad(stem);
    const im = micIm = new Image();
    im.onload = () => { if (micStem === stem && alive()) { micImg = im; imgStem = stem; drawMic(); } };
    micNote($('#tmc'), name, stem, im, () => micStem === stem && alive(), api);
    CelerisMicImg.show(im, wp(`/api/project/micraw.png?job=${enc(name)}&stem=${enc(stem)}`), 'tm');   // (web/micimg.js)
    api(`/api/project/micdetail?job=${enc(name)}&stem=${enc(stem)}`).then(d => { if (alive() && micStem === stem && d.apix && d.shape && micImg) { micApix = d.apix * d.shape[1] / micImg.naturalWidth; drawMic(); } }).catch(() => {});
    loadPicks(stem, key);
  };
  // The shown micrograph's picks, again when the job kept them anew (a threshold, a filter or a limit changed: the
  // picture and its zoom stay). key: what they were asked for (rowKey) - noted when they came, so a request that
  // failed is made again by the poll; of several under way only the newest one's answer is taken.
  // One under way for the same picks is not asked again (a slow answer was given up for the next poll's request, and
  // that one for the next). One that failed is asked again a few times - by the running job's poll, else from here (a
  // finished job's poll has ended) - and no more until another micrograph or a change of the picks.
  let pickSeq = 0, pickDone = 0, pickAt = '', pickFails = 0, pickTimer = null, failAt = '';
  const loadPicks = (stem, key) => {
    const at = stem + '\n' + key;
    if (at !== failAt) { failAt = at; pickFails = 0; }       // (another micrograph or a change of its picks: asked anew)
    if (pickFails > 5) return null;                          // (given up for these picks, whoever asks)
    if (pickAt === at && pickDone < pickSeq) return null;
    const q = ++pickSeq; pickAt = at; clearTimeout(pickTimer);
    return api(`/api/project/micpicks?job=${enc(name)}&stem=${enc(stem)}`).then(d => {
      if (q !== pickSeq || micStem !== stem || !alive()) return;
      pickFails = 0;
      micPicks = exact(d); shownKey = key; drawMic(); legend(); mineTable(); sidePlots();
    }, () => {
      if (q !== pickSeq || micStem !== stem || !alive()) return;
      pickFails++;
      if (!running && pickFails <= 5) pickTimer = setTimeout(() => { if (alive() && micStem === stem && shownKey !== key) loadPicks(stem, key); }, 1500 * pickFails);
    }).then(() => { if (q > pickDone) pickDone = q; });
  };
  offs.push(() => clearTimeout(pickTimer));
  // a row's picks as the catalog has them now: its count and threshold, when it was written, the job's threshold revision
  let thRev = '';
  const rowKey = r => [r.picks, r.threshold, r.done_t ?? r.t, thRev].join('|');
  // ---- this micrograph: its numbers (the depth ones computed here from its picks at the threshold shown)
  const mine = () => {
    const P = micPicks; if (!P || !P.xy) return null;
    const kp = keptOf(P, rg.ice), zs = P.score || [], idx = P.xy.map((_, i) => i).filter(kp);
    const xy = idx.map(i => P.xy[i]), dz = P.dz ? idx.map(i => P.dz[i]) : [];
    return {idx, xy, dz, z: idx.map(i => zs[i]), pl: dz.length ? plane(xy, dz) : null};
  };
  const mineTable = () => {
    const r = rows[sel - 1]; if (!r || !alive()) return;
    const m = mine(), pl = m && m.pl;
    const tr = [['Picks', m ? `${fv(m.idx.length)} of ${fv((micPicks.xy || []).length)} candidates` : fv(r.picks)],
      ['Median z', fv(m && m.z.length ? med(m.z) : r.z_median, 2)],
      ['Median Δz', m && m.dz.length ? fv(nm(med(m.dz)), 1) + ' nm' : '–'],
      ['Depth spread (5–95 %)', pl ? fv(nm(pl.spread), 1) + ' nm' : '–'],
      ['Ice tilt (fitted plane)', pl ? `${fv(pl.tilt, 1)}° · deeper towards ${fv(((pl.dir % 360) + 360) % 360, 0)}°` : '–'],
      ['Ice tilt (CTF patches)', r.tilt_deg != null ? fv(r.tilt_deg, 1) + '°' : '–'],
      ['Defocus (CTF fit)', r.defocus_a != null ? fv(r.defocus_a / 1e4, 3) + ' µm' : '–'],
      ['Search time', r.seconds != null ? fv(r.seconds, 1) + ' s' : '–']];
    $('#tmt').innerHTML = tr.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join('');
  };
  // ---- orientations: the kept picks' template orientations (their viewing directions, RELION rot / tilt) as the
  // angular distribution every 3D job draws (web/angdist.js: equal-area bins relative to uniform, not dots) - this
  // micrograph's picks as the page keeps them (threshold, rules) beside the whole job's (tm.plot.json's counts)
  let angH = null, angAll = null, angN = 0;
  const angPlot = m => {
    const host = $('#tmang'), AD = window.CelerisAngDist; if (!host || !AD) return;
    const V = micPicks && micPicks.view, ok = m && V && V.bin && V.bin.length === (micPicks.xy || []).length;
    if (!ok && !angAll) { if (!angH) host.innerHTML = '<div class="pnote">The orientations of this micrograph\'s picks are drawn here when they are read.</div>'; return; }
    const one = AD.fromBins(ok ? m.idx.map(i => V.bin[i]) : [], ok ? V.nlon : undefined, ok ? V.nlat : undefined, 'this micrograph');
    const ps = !ok ? [angAll] : angAll ? [one, angAll] : [one];      // (no micrograph open: the job's alone)
    if (angH && angN === ps.length) angH.setPanels(ps);
    else { angH = AD.mount(host, {sym: (micPicks && micPicks.view_sym) || '', panels: ps}, {title: name, name: (name + '_orientations').replace(/[^\w.-]+/g, '_'), post: o.angPost, font: o.css('--font'), columns: 2, captions: true}); angN = ps.length; }
  };
  // the whole job's: the picks kept NOW, from its table (an applied threshold changes them; a job run before its
  // figure kept the counts has them too) - asked again after every Apply (angJob)
  const angJob = () => { if (window.CelerisAngDist) api(`/api/project/angdist/job?job=${j.id}&figure=tm`).then(a => {
    const p = a && a.panels && a.panels[0];
    if (p && o.alive()) { angAll = Object.assign({}, p, {label: 'every micrograph'}); angPlot(mine()); }
  }).catch(() => {}); };
  angJob();
  const sidePlots = async () => {
    const m = mine(); angPlot(m); if (!m || !$('#tmside') || !alive()) return;
    const P = await CelerisPlots.plotly(), Th = T(), pl = m.pl;
    if (!alive()) return;
    if (!m.dz.length) {             // (also the depth histogram: it stayed the last micrograph's, or the last selection's)
      const note = micPicks && micPicks.dz ? 'No picks kept on this micrograph.' : 'No depths in this job\'s picks.';
      ['#tmside', '#tmdepth'].forEach(k => { const e = $(k); if (e.data) P.purge(e); e.innerHTML = `<div class="pnote">${note}</div>`; });
      return;
    }
    ['#tmside', '#tmdepth'].forEach(k => { const e = $(k); if (!e.data && e.firstChild) e.innerHTML = ''; });
    const cx = m.xy.reduce((s, q) => s + q[0], 0) / m.xy.length, cy = m.xy.reduce((s, q) => s + q[1], 0) / m.xy.length;
    const ax = axis === 'tilt' && !pl ? 'x' : axis, th_ = pl ? pl.dir * Math.PI / 180 : 0;
    const u = m.xy.map(q => ax === 'x' ? q[0] : ax === 'y' ? q[1] : (q[0] - cx) * Math.cos(th_) + (q[1] - cy) * Math.sin(th_));
    const tr = [{type: 'scattergl', mode: 'markers', x: u.map(nm), y: m.dz.map(nm), customdata: m.z,
      marker: {size: 6, color: m.dz.map(v => rgb(ramp(DEPTH, 0.5 + 0.5 * Math.max(-1, Math.min(1, v / L))))), line: {width: 0}},
      hovertemplate: '%{x:.0f} nm, Δz %{y:.1f} nm · z %{customdata:.1f}<extra></extra>'}];
    if (pl) {
      const lo = Math.min(...u), hi = Math.max(...u), at = v => ax === 'x' ? pl.a * v + pl.b * cy + pl.c : ax === 'y' ? pl.a * cx + pl.b * v + pl.c
        : pl.a * cx + pl.b * cy + pl.c + Math.hypot(pl.a, pl.b) * v;
      [0, -0.5, 0.5].forEach((o_, k) => tr.push({type: 'scatter', mode: 'lines', x: [nm(lo), nm(hi)], y: [nm(at(lo) + o_ * pl.spread), nm(at(hi) + o_ * pl.spread)],
        line: {color: k ? Th.ink3 : o.css('--you'), width: k ? 1 : 1.8, dash: k ? 'dot' : 'solid'}, hoverinfo: 'skip'}));
    }
    P.react($('#tmside'), tr, o.plotLayout(Th, pl ? `tilt <b>${fv(pl.tilt, 1)}°</b> · spread <b>${fv(nm(pl.spread), 1)} nm</b>` : 'too few picks for a plane', {showlegend: false, height: 230,
      margin: {l: 46, r: 10, t: 28, b: 38}, xaxis: {title: {text: ax === 'tilt' ? 'along the tilt (nm)' : ax + ' (nm)'}},
      yaxis: {title: {text: 'Δz (nm) · up: higher'}, autorange: 'reversed'}}), cfg);
    const kpAll = pk && pk.dz ? keptOf(pk) : null, all = kpAll ? pk.dz.filter((_, i) => kpAll(i)) : null;
    const lb = live && live.dz_bins, lk = live && live.dz_kept;
    const tr2 = [{type: 'histogram', x: m.dz.map(nm), name: 'this micrograph', marker: {color: o.css('--s1')}, opacity: 0.85, xbins: {size: 2.5}, histnorm: 'probability density', hovertemplate: 'this micrograph<br>Δz %{x} nm: density %{y:.3f}<extra></extra>'}];
    if (all && all.length) tr2.push({type: 'histogram', x: all.map(nm), name: 'all', marker: {color: Th.ink3}, opacity: 0.45, xbins: {size: 2.5}, histnorm: 'probability density', hovertemplate: 'all micrographs<br>Δz %{x} nm: density %{y:.3f}<extra></extra>'});
    else if (lb && lk && lk.some(v => v)) {
      const s = lk.reduce((a, b) => a + b, 0), w = (lb[1] - lb[0]) / 10;
      tr2.push({type: 'bar', x: lk.map((_, i) => (lb[i] + lb[i + 1]) / 20), y: lk.map(v => v / s / w), width: w, name: 'all so far', marker: {color: Th.ink3}, opacity: 0.45});
    }
    P.react($('#tmdepth'), tr2, o.plotLayout(Th, `<b>Depth</b> · median Δz ${fv(nm(med(m.dz)), 1)} nm`, {barmode: 'overlay', height: 230, showlegend: true,
      margin: {l: 40, r: 10, t: 28, b: 38}, legend: {orientation: 'h', x: 1, xanchor: 'right', y: 1.16, font: {size: 10.5}},
      xaxis: {title: {text: 'Δz (nm) · > 0: lower in the ice'}, zeroline: true, zerolinecolor: Th.axis}, yaxis: {showticklabels: false}}), cfg);
  };
  // ---- the threshold group: every candidate's z (sampled), kept / below, the slider; Apply makes a new job
  // the FDR against the job's decoys (tmfdr): its levels table (summary fdr_levels: the snr cut and picks at each rate)
  const fdrInfo = () => {
    const ts = pk && pk.threshold_state, fs = ts && ts.fdr_state;
    if (!fs || !fs.fdr_available) return null;
    let levels = (fs.fdr_levels || []).slice();
    // (the job's own rate, measured - fdr_snr_cut at fdr_target - is a level also when the summary's grid lacks it)
    // (no cut holding at it: a level too, "nothing kept" - else the slider stood at the grid's first rate)
    if (fs.fdr_target != null && !levels.some(l => Math.abs(l.fdr - fs.fdr_target) < 1e-9))
      levels.push({fdr: fs.fdr_target, cut: fs.fdr_snr_cut ?? null, picks: fs.fdr_snr_cut != null ? fs.fdr_picks : 0, decoys: fs.decoys_above_cut, estimate: fs.fdr_estimate});
    levels.sort((a, b) => a.fdr - b.fdr);
    const by = thBy || ts.threshold_by || 'z', f = fdrPrev ?? fs.fdr_target ?? ts.fdr ?? 0.05;
    const own = Math.abs(f - (fs.fdr_target ?? -1)) < 1e-9 && (ts.threshold_by === 'fdr');
    const lv = levels.find(l => Math.abs(l.fdr - f) < 1e-9);
    const cut = own ? fs.fdr_snr_cut : lv ? lv.cut : null, picks = own ? null : lv ? lv.picks : null;
    return {fs, levels, by, f, cut, picks, snr: pk.values && pk.values.snr, ts};
  };
  // poll: drawn again by the running job's poll - a control being used (the slider held, a filter being typed) stays
  // The threshold changes on this job (pickthreshold.py); a new TemplateMatch job only when chosen (an Extract used
  // it). The page stays as it is - the micrograph shown, its zoom, the view - and takes the job's numbers again; a
  // page left meanwhile (another job, another project, the stage drawn again) is not touched and nothing is opened.
  const applyTh = async body => {
    const PT = window.CelerisPickThreshold, btn = $('#tmapply');
    if (btn) btn.disabled = true;
    let d = null;
    try { d = PT ? await PT.apply(api, body, $('#tmchoice'), 'TemplateMatch') : await api('/api/project/pickthreshold', Object.assign({choice: 'here'}, body)); }
    catch (e) { if (alive()) alert(e.message); }
    if (!alive()) return;
    if (!d) { if (btn) btn.disabled = false; return; }
    angJob();                                   // (the whole job's orientations: the picks kept now)
    if (d.new) { o.open(d.job); return; }
    thPrev = null; rules = null; thBy = null; fdrPrev = null; rg.moved = false; cropsAt = null; ++cropsSeq;
    resKey = null; shownKey = null; pkStale = true; thFresh = true;
    forget(); pickFails = 0;
    if (o.changed) o.changed();
    tick();
  };
  const chip = txt => { const c = $('#tmchip'); if (c) { $('#tmchv').textContent = txt; c.hidden = !txt; } };
  const thGroup = async poll => {
    if (!alive()) return;
    const Pl = await CelerisPlots.plotly(), Th = T(), SP = await splitOf(Th), t = th();
    if (!alive() || !$('#tmhist')) return;
    let trs = [];
    const F = fdrInfo(), byFdr = !running && F && F.by === 'fdr' && F.snr && F.snr.length === (pk && pk.score || []).length;
    if (pk && pk.score && pk.score.length && byFdr) {    // kept by snr at the FDR's cut: the snr histogram
      const kp = keptOf(pk), k = F.snr.filter((v, i) => kp(i)), b = F.snr.filter((v, i) => !kp(i));
      trs = [{type: 'histogram', x: b, name: 'below', marker: {color: SP.d}, opacity: SP.do, xbins: {size: 0.1}, hovertemplate: 'SNR %{x}<br>below: %{y:,} candidates<extra></extra>'},
        {type: 'histogram', x: k, name: 'kept', marker: {color: SP.k}, opacity: SP.ko, xbins: {size: 0.1}, hovertemplate: 'SNR %{x}<br>kept: %{y:,} candidates<extra></extra>'}];
    } else if (pk && pk.score && pk.score.length) {
      const kp = keptOf(pk), k = pk.score.filter((_, i) => kp(i)), b = pk.score.filter((_, i) => !kp(i));
      trs = [{type: 'histogram', x: b, name: 'below', marker: {color: SP.d}, opacity: SP.do, xbins: {size: 0.1}, hovertemplate: 'z %{x}<br>below: %{y:,} candidates<extra></extra>'},
        {type: 'histogram', x: k, name: 'kept', marker: {color: SP.k}, opacity: SP.ko, xbins: {size: 0.1}, hovertemplate: 'z %{x}<br>kept: %{y:,} candidates<extra></extra>'}];
    } else if (live && live.z_bins) {
      const zb = live.z_bins, c = zb.slice(0, -1).map((v, i) => (v + zb[i + 1]) / 2), w = zb[1] - zb[0];
      trs = [{type: 'bar', x: c, y: live.z_below, width: w, name: 'below', marker: {color: SP.d}, opacity: SP.do},
        {type: 'bar', x: c, y: live.z_kept, width: w, name: 'kept', marker: {color: SP.k}, opacity: SP.ko}];
    }
    if (!trs.length) { $('#tmhist').innerHTML = '<div class="pnote">The scores appear with the first micrograph.</div>'; return; }
    const xl = byFdr ? F.cut : t;
    Pl.react($('#tmhist'), trs, o.plotLayout(Th, `<b>${byFdr ? 'SNR' : 'z-scores'}</b> · every candidate${pk && pk.candidates > (pk.score || []).length ? ' (sampled)' : ''}`, {barmode: 'overlay', height: 200,
      margin: {l: 44, r: 10, t: 30, b: 34}, xaxis: {title: {text: byFdr ? 'snr (best correlation / noise)' : 'z'}}, yaxis: {title: {text: 'candidates'}, type: 'log', dtick: 1},     // (powers of ten only: the 2 / 5 minor labels crowded it)
      shapes: xl != null ? [{type: 'line', x0: xl, x1: xl, yref: 'paper', y0: 0, y1: 1, line: {color: o.css('--you'), width: 2}}] : []}), cfg);
    // drawn before the side panel took its final width it overflowed the card (clipped at z 10, the axis title left as a
    // stray glyph): follow the card's width
    const hb = $('#tmhist');
    if (hb && !hb._ro && window.ResizeObserver) {
      let w = 0;
      hb._ro = new ResizeObserver(() => { const nw = hb.clientWidth; if (nw && Math.abs(nw - w) > 2) { w = nw; Pl.Plots.resize(hb); } });
      hb._ro.observe(hb); offs.push(() => hb._ro.disconnect());
    }
    const b = $('#tmth'); if (!b) return;
    const decoyLine = F ? `<div class="muted" id="tmdecoys">Decoys: ${(F.fs.decoy_candidates ?? 0).toLocaleString()} candidates on ${F.fs.decoy_micrographs} phase-randomised micrograph${F.fs.decoy_micrographs === 1 ? '' : 's'} (${F.fs.fdr_pi != null ? `each counts for ${fv(F.fs.fdr_pi, 2)} micrographs` : ''})${F.ts.threshold_by === 'fdr' && F.fs.fdr_estimate != null ? ` · estimated FDR against the decoys ${pct(F.fs.fdr_estimate)} % (${F.fs.decoys_above_cut ?? 0} decoys at or above snr ${fv(F.fs.fdr_snr_cut, 2)}; at most ${pct(F.fs.fdr_bound)} %)` : ''}${F.ts.threshold_by !== 'fdr' && F.fs.z_fdr_estimate != null ? ` · the z picks: ${F.fs.z_decoys_kept} decoys pass their threshold, estimated FDR against the decoys ${pct(F.fs.z_fdr_estimate)} %` : ''}${F.fs.fdr_scope ? `<br>The ${esc(F.fs.fdr_scope)}.` : ''}</div>` : '';
    if (!pk || !pk.score || !pk.score.length) {           // no candidate yet (a job that just started), or none sampled
      b.innerHTML = (F && F.ts.threshold_by === 'fdr' && !running
        ? `<div class="tmnote">Kept by <b style="color:var(--you)">FDR ${pct(F.f)} %</b> against the decoys: snr ≥ ${F.cut != null ? fv(F.cut, 2) : '…'}.</div>`
        : `<div class="tmnote">Threshold <b style="color:var(--you)">z ≥ ${t != null ? fv(t, 2) : '…'}</b>: about one false pick per micrograph expected among its pixels × orientations × defocus planes.${running ? ' The slider appears with the first candidates.' : ''}</div>`) + decoyLine;
      return;
    }
    const ae = document.activeElement;
    if (poll && b.firstChild && ae && b.contains(ae) && /^(INPUT|SELECT)$/.test(ae.tagName)) return;
    // (the control in use - a slider moved by the arrow keys - has the focus again in the group drawn anew)
    const fid = ae && b.contains(ae) && ae.id ? ae.id : null, refocus = () => { const id = wantFocus || fid; wantFocus = null; const e = id && b.querySelector('#' + id); if (e && document.activeElement !== e) e.focus(); };
    if (F && byFdr) { fdrGroup(b, F, decoyLine); refocus(); return; }
    // (a first search may have one candidate, or none above the job's threshold: the slider still spans both)
    const t0 = t ?? Math.min(...pk.score), lo = Math.min(t0, ...pk.score), hi = Math.max(t0, lo + 0.05, ...pk.score);
    const tTxt = t == null ? 'none' : fv(t0, 2);       // (no threshold - none stored, automatic: the slider at the lowest z, kept none)
    const PT = window.CelerisPickThreshold, ts = pk.threshold_state || null;
    const fdrLater = running && ts && ts.threshold_by === 'fdr';     // kept by z while it runs, by the FDR at its end
    const lim = iceLimit(pk), kpNow = keptOf(pk);
    const keptAt = t_ => pk.score.filter((z, i) => z >= t_ && ruleOK(pk, i) && !iceOut(pk.region && pk.region[i], lim)).length / pk.score.length;
    const kept = thPrev ? keptAt(t0) : pk.score.filter((_, i) => kpNow(i)).length / pk.score.length;     // (the threshold not moved: each micrograph's own, as Apply keeps them)
    const dirty = (rules != null && !sameRules(rules, jobRules())) || (rg.on && rg.moved);     // (the P(ice) limit moved: Apply carries it)
    b.innerHTML = `<div class="thh"><b>Threshold (z)</b><b id="pkv">${tTxt}</b></div>
      <input type="range" id="tmthr" min="${lo}" max="${hi}" step="0.05" value="${t0}" aria-label="z threshold" style="accent-color:var(--you)">
      <div class="muted" id="tmke">keeps ${Math.round(kept * pk.candidates).toLocaleString()} of ${pk.candidates.toLocaleString()} candidates (${(100 * kept).toFixed(0)}%) · automatic: ${autoMed() != null ? fv(autoMed(), 2) + ' (~1 false pick per micrograph)' : 'none stored'}${iceNote()}</div>
      ${fdrLater ? `<div class="tmnote" id="tmfdrlater">Kept by z while the job runs; the cut at FDR ${pct(ts.fdr ?? 0.05)} % against the decoys is applied when it ends. Applying a z threshold here replaces that cut.</div>` : ''}
      <div class="tmrules" id="tmrules"></div>
      <div class="ptbtns"><button class="you" id="tmapply" ${thPrev == null && !dirty ? 'disabled' : ''} title="this job keeps the candidates at or above this z and inside the filters: no search again, the same job, its poses and depths kept (a running job applies it before its next micrograph, to every micrograph so far and the ones to come)">Apply to all micrographs</button>
      ${ts && ts.previous ? `<button id="tmundo" title="the threshold before the last change, on this job again">Undo · back to ${esc(ts.previous.threshold_by === 'fdr' ? `FDR ${pct((ts.previous.fdr ?? 0.05))} %` : PT ? PT.text(ts.previous.threshold, ts.previous.min_ice, 2) : String(ts.previous.threshold))}</button>` : ''}</div>
      <div class="ptst muted" id="tmst">${PT ? PT.status(ts, 2) : ''}</div><div id="tmchoice"></div>${F && !running ? `<div class="ptbtns"><button id="tmbyfdr" title="keep the candidates by snr at a false-discovery rate measured against the decoys (the phase-randomised micrographs' candidates)">Keep by FDR instead…</button></div>` : ''}${decoyLine}`;
    chip(t == null ? 'z: none' : 'z ≥ ' + tTxt);
    if ($('#tmbyfdr')) $('#tmbyfdr').onclick = () => { thBy = 'fdr'; thPrev = null; cropsGone(); thGroup(); drawMic(); legend(); mineTable(); sidePlots(); crops(); };
    $('#tmthr').oninput = e => {
      thPrev = +e.target.value; $('#pkv').textContent = thPrev.toFixed(2); chip('z ≥ ' + fv(thPrev, 2));
      const f = keptAt(thPrev);
      $('#tmke').textContent = `keeps ~${Math.round(f * pk.candidates).toLocaleString()} of ${pk.candidates.toLocaleString()} candidates (${(100 * f).toFixed(0)}%)${iceNote()}`;
      $('#tmapply').disabled = false;
      drawMic(); legend(); mineTable();
    };
    $('#tmthr').onchange = () => { thGroup(); sidePlots(); crops(); };
    const fromFdr = !running && F && F.ts.threshold_by === 'fdr';     // (back to z: its slider's value, else automatic)
    if (fromFdr) $('#tmapply').disabled = false;
    // (a running FDR job's limit or filters changed, its z untouched: it stays kept by the FDR - the stored z sent
    // alone switched it to z)
    const keepFdr = running && thPrev == null && !!ts && ts.threshold_by === 'fdr';     // (stopped with no cut: by z, as kept)
    $('#tmapply').onclick = () => applyTh(Object.assign({job: name, threshold: thPrev ?? (!fromFdr && ts && ts.threshold != null ? ts.threshold : null), min_ice: rg.on && rg.moved ? rg.min : undefined},
      // (a stopped FDR job with no cut is kept by z, as shown: its mode left as FDR it kept nothing)
      fromFdr || (!running && ts && ts.threshold_by === 'fdr') ? {threshold_by: 'z'} : keepFdr ? {threshold_by: 'fdr', fdr: ts.fdr ?? 0.05} : {},
      rules != null ? {rules: rules} : {}));
    rulesPanel();
    refocus();
    if ($('#tmundo')) $('#tmundo').onclick = () => applyTh({job: name, undo: true});
  };
  // Keep by FDR: a slider over the summary's rates (the picks and snr cut at each), Apply on this job, back to z, Undo
  const fdrGroup = (b, F, decoyLine) => {
    const PT = window.CelerisPickThreshold, ts = pk.threshold_state || null;
    const L = F.levels, i0 = Math.max(0, L.findIndex(l => Math.abs(l.fdr - F.f) < 1e-9));
    const at = i => L[i] || {};
    const txt = l => l.cut == null ? 'no snr cut holds at this rate: nothing kept' : `snr ≥ ${fv(l.cut, 2)} keeps ${(l.picks ?? 0).toLocaleString()} picks (${l.decoys ?? 0} decoys above it, estimated FDR against the decoys ${pct((l.estimate ?? 0))} %)`;
    const cur = F.ts.threshold_by === 'fdr' && Math.abs(F.f - (F.fs.fdr_target ?? -1)) < 1e-9;
    // the filters or the P(ice) limit edited: the sampled candidates kept at the cut of the rate shown - the stored
    // one, or a level's (the counts of the summary are the job's as it is; Apply measures the cut again against the
    // decoys)
    const edited = (rules != null && !sameRules(rules, jobRules())) || (rg.on && rg.moved);
    const editedTxt = () => {
      const Fx = fdrInfo(), kp = keptOf(pk), n = Math.round(pk.score.filter((_, i) => kp(i)).length / pk.score.length * pk.candidates);
      return Fx && Fx.cut != null ? `with the filters as edited: ~${n.toLocaleString()} picks at snr ≥ ${fv(Fx.cut, 2)}; the cut is measured again against the decoys when applied${iceNote()}`
        : 'no snr cut holds at this rate: nothing kept';
    };
    b.innerHTML = `<div class="thh"><b>False-discovery rate</b><b id="pkv">${pct(F.f)} %</b></div>
      <input type="range" id="tmfdr" min="0" max="${L.length - 1}" step="1" value="${i0}" aria-label="false-discovery rate" style="accent-color:var(--you)">
      <div class="muted" id="tmke">${edited ? editedTxt() : cur ? txt({cut: F.fs.fdr_snr_cut, picks: F.fs.fdr_picks, decoys: F.fs.decoys_above_cut, estimate: F.fs.fdr_estimate}) : txt(at(i0))}</div>
      <div class="tmrules" id="tmrules"></div>
      <div class="ptbtns"><button class="you" id="tmapply" ${cur && fdrPrev == null && !((rules != null && !sameRules(rules, jobRules())) || (rg.on && rg.moved)) ? 'disabled' : ''} title="this job keeps the candidates with snr at or above the cut for this rate, inside the filters: no search again, the same job">Apply to all micrographs</button>
      <button id="tmbyz" title="keep by the z threshold again (the slider of z)">Keep by z instead…</button>
      ${ts && ts.previous ? `<button id="tmundo" title="the threshold before the last change, on this job again">Undo · back to ${esc(ts.previous.threshold_by === 'fdr' ? `FDR ${pct((ts.previous.fdr ?? 0.05))} %` : (PT ? PT.text(ts.previous.threshold, ts.previous.min_ice, 2) : String(ts.previous.threshold)))}</button>` : ''}</div>
      <div class="ptst muted" id="tmst">${PT ? PT.status(ts, 2) : ''}</div><div id="tmchoice"></div>${decoyLine}`;
    chip(`FDR ${pct(F.f)} %`);
    $('#tmfdr').oninput = e => {
      const l = at(+e.target.value); fdrPrev = l.fdr; chip(`FDR ${pct(l.fdr)} %`);
      $('#pkv').textContent = `${pct(l.fdr)} %`; $('#tmke').textContent = edited ? editedTxt() : txt(l); $('#tmapply').disabled = false;
    };
    $('#tmfdr').onchange = () => { thGroup(); drawMic(); legend(); mineTable(); sidePlots(); };
    $('#tmapply').onclick = () => applyTh(Object.assign({job: name, threshold_by: 'fdr', fdr: F.f, threshold: ts && ts.threshold != null ? ts.threshold : null, min_ice: rg.on && rg.moved ? rg.min : undefined},
      rules != null ? {rules: rules} : {}));
    $('#tmbyz').onclick = () => { thBy = 'z'; fdrPrev = null; cropsGone(); thGroup(); drawMic(); legend(); mineTable(); sidePlots(); crops(); };
    rulesPanel();
    if ($('#tmundo')) $('#tmundo').onclick = () => applyTh({job: name, undo: true});
  };
  // ---- Filters: the rules on the picks' other values (each a range), a histogram of the value chosen (kept / left out
  // by the threshold and the other rules), the range typed or taken from the histogram's box selection
  const rulesPanel = async () => {
    const box = $('#tmrules'); if (!box || !pk || !pk.values) { if (box) box.innerHTML = ''; return; }
    const ae = document.activeElement, fid = ae && box.contains(ae) && ae.id ? ae.id : null;     // (a control in use keeps the focus)
    const names = Object.assign({score: 'z-score'}, pk.value_names || {}), cols = ['score', ...Object.keys(pk.values)];
    if (!cols.includes(ruleCol)) ruleCol = cols[1] || 'score';
    const rl = curRules(), cur = rl.find(r => r.col === ruleCol) || {};
    box.innerHTML = `<div class="thh"><b>Filters</b><span class="muted">${rl.length ? '' : 'none: the z threshold alone'}</span></div>
      <div class="chips">${rl.map((r, k) => `<span class="chip" title="${esc(names[r.col] || r.col)}">${esc(rulesText([r]))}<button data-rx="${k}" aria-label="remove this filter">✕</button></span>`).join('')}</div>
      <div class="row"><select id="tmrc" aria-label="value">${cols.map(c => `<option value="${esc(c)}" ${c === ruleCol ? 'selected' : ''}>${esc(names[c] || c)}</option>`).join('')}</select></div>
      <div id="tmrh" style="height:150px"></div>
      <div class="row"><label>from <input type="number" id="tmrmin" step="any" value="${cur.min ?? ''}"></label><label>to <input type="number" id="tmrmax" step="any" value="${cur.max ?? ''}"></label>
        <button id="tmrset" title="keep only picks inside this range of the value (empty: open)">Set</button>${cur.col ? '<button id="tmrclr">Remove</button>' : ''}</div>
      <div class="muted" style="margin-top:4px">${rules != null && !sameRules(rules, jobRules()) ? 'Not applied yet: Apply keeps these on the job.' : ''}</div>`;
    { const e = fid && box.querySelector('#' + fid); if (e && document.activeElement !== e) e.focus(); }
    const setRules = rl2 => { rules = rl2; thGroup(); drawMic(); legend(); mineTable(); sidePlots(); };
    // (a filter removed - its chip or Remove gone with it: the value menu has the focus)
    box.querySelectorAll('[data-rx]').forEach(b => b.onclick = () => { wantFocus = 'tmrc'; setRules(curRules().filter((_, k) => k !== +b.dataset.rx)); });
    $('#tmrc').onchange = e => { ruleCol = e.target.value; rulesPanel(); };
    $('#tmrset').onclick = () => {
      const a = $('#tmrmin').value, b = $('#tmrmax').value, r = {col: ruleCol, min: a === '' ? null : +a, max: b === '' ? null : +b};
      const rest = curRules().filter(x => x.col !== ruleCol);
      setRules(r.min == null && r.max == null ? rest : [...rest, r]);
    };
    if ($('#tmrclr')) $('#tmrclr').onclick = () => { wantFocus = 'tmrc'; setRules(curRules().filter(x => x.col !== ruleCol)); };
    // kept by the rest: the other filters, the P(ice) limit and the threshold - the FDR's cut (on snr: also under the
    // z-score's histogram), else each candidate's own z threshold (zAt; not under the z-score's own histogram)
    const V = ruleCol === 'score' ? pk.score : pk.values[ruleCol], Fc = fdrTry() || (byFdrNow() ? fdrInfo() : null);
    const snrC = Fc && Fc.snr && Fc.snr.length === pk.score.length ? Fc.snr : null, zt = snrC ? null : zAt(pk);
    const limR = iceLimit(pk);
    const passT = i => snrC ? Fc.cut != null && snrC[i] >= Fc.cut : ruleCol === 'score' ? true
      : zt ? (zt(i) != null && pk.score[i] >= zt(i)) : !!(pk.keep || [])[i];
    const inn = V.map((_, i) => ruleOK(pk, i, ruleCol) && !iceOut(pk.region && pk.region[i], limR) && passT(i));
    const Pl = await CelerisPlots.plotly(), Th = T(), SP = await splitOf(Th);
    if (!alive() || !$('#tmrh')) return;
    const shp = ['min', 'max'].filter(k => cur[k] != null).map(k => ({type: 'line', x0: cur[k], x1: cur[k], yref: 'paper', y0: 0, y1: 1, line: {color: o.css('--you'), width: 2}}));
    Pl.react($('#tmrh'), [{type: 'histogram', x: V.filter((v, i) => v != null && !inn[i]), name: 'left out', marker: {color: SP.d}, opacity: SP.do, nbinsx: 60, hovertemplate: '%{x}<br>left out: %{y:,} picks<extra></extra>'},
      {type: 'histogram', x: V.filter((v, i) => v != null && inn[i]), name: 'kept by the rest', marker: {color: SP.k}, opacity: SP.ko, nbinsx: 60, hovertemplate: '%{x}<br>kept by the rest: %{y:,} picks<extra></extra>'}],
      o.plotLayout(Th, '', {barmode: 'overlay', height: 150, showlegend: false, dragmode: 'select', selectdirection: 'h', margin: {l: 40, r: 8, t: 6, b: 28},
        xaxis: {title: {text: ''}}, yaxis: {type: 'log', dtick: 1}, shapes: shp}), cfg);
    const el = $('#tmrh');
    if (!el._wiredSel) { el._wiredSel = true; el.on('plotly_selected', e => { const r = e && e.range && e.range.x; if (r) { $('#tmrmin').value = (+r[0]).toPrecision(4); $('#tmrmax').value = (+r[1]).toPrecision(4); } }); }
  };
  const cvSelect = () => {                          // the colour-by-value menu: the values this job's picks carry
    const sl = $('#tmcv'); if (!sl || !pk || !pk.values || sl.options.length > 1) return;
    const nm = pk.value_names || {};
    sl.insertAdjacentHTML('beforeend', Object.keys(pk.values).map(c => `<option value="v:${esc(c)}">${esc(nm[c] || c)}</option>`).join(''));
    if (colour.startsWith('v:')) sl.value = colour;
    sl.onchange = () => { colour = sl.value || 'pick'; try { localStorage.setItem('celeris-tm-colour', colour); } catch (e) {} segs(); drawMic(); legend(); };
  };
  // (another mode chosen: the tiles of the one before go, and a request of it under way draws nothing)
  const cropsGone = () => { cropsAt = null; ++cropsSeq; const b = $('#tmcrops'); if (b) b.innerHTML = ''; };
  const crops = async () => {
    const box = $('#tmcrops'); if (!box || running || !alive()) return;
    // (the tiles are framed by the job's applied mode - jobview.pick_crops -: a preview of the other mode shows none)
    const ts = pk && pk.threshold_state, saved = (ts && ts.threshold_by) || 'z', shown = byFdrNow() ? 'fdr' : 'z';
    if (thPrev == null && shown !== saved) { cropsGone(); return; }
    const key = String(thPrev) + '|' + shown; if (key === cropsAt) return; cropsAt = key; const q = ++cropsSeq;
    let d; try { d = await api(`/api/project/pickcrops?job=${enc(name)}${thPrev != null ? '&threshold=' + thPrev : ''}&n=12`); } catch (e) { return; }
    if (!alive() || !$('#tmcrops') || cropsAt !== key || q !== cropsSeq) return;
    if (!d.tiles || !d.tiles.length) { box.innerHTML = ''; return; }     // (none kept now: the tiles of before go)
    box.innerHTML = `<div class="pkch"><b>Around the threshold</b> <span class="muted">framed in colour kept, grey left out</span></div>
      <div class="pkc">${d.tiles.map(t => `<figure class="${t.kept ? 'on' : ''}" title="${esc(t.stem)}"><img src="${t.src}" alt=""><figcaption>${t.score.toFixed(2)}</figcaption></figure>`).join('')}</div>`;
  };
  // ---- every micrograph's numbers
  const STATS = [['picks', 'Picks', '', 0, 1], ['candidates', 'Candidates', '', 0, 1], ['threshold', 'z threshold', '', 2, 1], ['z_median', 'Median z of the picks', '', 2, 1], ['dz_median_a', 'Median depth Δz', 'nm', 1, 0.1],
    ['depth_spread_a', 'Depth spread (5–95 %)', 'nm', 1, 0.1], ['ice_tilt_deg', 'Ice tilt (picks\' plane)', '°', 1, 1], ['tilt_deg', 'Ice tilt (CTF patches)', '°', 1, 1],
    ['seconds', 'Search time', 's', 1, 1], ['defocus_a', 'Defocus (CTF fit)', 'µm', 2, 1e-4]];
  const allCharts = async () => {
    const box = $('#tmall'); if (!box || !rows.length || !alive()) return;
    const have = STATS.filter(([k]) => rows.filter(r => r[k] != null).length > 1);
    // Past conf.MANY_MICS micrographs the scatter charts are one WebGL figure (#tma_grid, a subplot each): as a figure
    // each, drawn by WebGL, they took two contexts apiece - 22 for eleven charts, of the 16 or so a browser holds, so
    // the first charts lost theirs and stood empty - and as SVG a pass took seconds (5,000 micrographs: 2.2 s).
    const many = rows.length > conf.MANY_MICS, keys = (many ? 'grid:' : '') + have.map(x => x[0]).join();
    if (box.dataset.keys !== keys) {
      box.innerHTML = '<div id="tma_hist"></div>' + (many ? '<div id="tma_grid" class="tmgrid"></div>' : '<div id="tma_def"></div>' + have.map(([k]) => `<div id="tma_${k}"></div>`).join(''));
      box.dataset.keys = keys;
    }
    const Pl = await CelerisPlots.plotly(), Th = T();
    if (!alive()) return;
    const open = el => { if (!el._wired) { el._wired = true; el.on('plotly_click', e => { const q = e.points.find(x => x.customdata); if (q) show(q.customdata, true); }); } };
    // (a job kept by the FDR: each micrograph's threshold is the snr cut, not a z)
    // (only a finished job whose cut holds: a stopped one, or a new job at a rate no cut holds, has z thresholds there)
    const tsF = pk && pk.threshold_state, fsF = tsF && tsF.fdr_state;
    const fdrKept = !running && j.status === 'finished' && !!tsF && tsF.threshold_by === 'fdr' && !!fsF && fsF.fdr_snr_cut != null;
    const labOf = (k, lab0) => k === 'threshold' && fdrKept ? 'snr cut (false-discovery rate)' : lab0;
    if ($('#tma_hist')) {                                          // how the picks spread over the micrographs
      const v = rows.map(r => r.picks).filter(x => x != null), none = v.filter(x => x === 0).length;
      await Pl.react($('#tma_hist'), [{type: 'histogram', x: v, marker: {color: o.css('--s1')}, opacity: 0.85, nbinsx: 30, hovertemplate: '%{x} picks: %{y} micrographs<extra></extra>'}],
        o.plotLayout(Th, `<b>Picks per micrograph</b> · median ${fv(med(v), 0)}${none ? ` · ${fv(none)} without picks` : ''}`, {showlegend: false, height: 210,
          margin: {l: 48, r: 10, t: 30, b: 34}, xaxis: {title: {text: 'picks'}}, yaxis: {title: {text: 'micrographs'}}}), cfg);
      if (!alive()) return;
    }
    if (many && $('#tma_grid')) {                                  // every scatter chart in one figure
      const el = $('#tma_grid'), s = rows[sel - 1], wide = el.clientWidth || 990;
      const panels = [['', '<b>Picks against defocus</b>', r => r.picks != null && r.defocus_a != null, r => r.defocus_a / 1e4, r => r.picks, '%{x:.2f} µm: %{y} picks', 'defocus (µm)', {}]]
        .concat(have.map(([k, lab0, u, d, sc]) => [k, `<b>${esc(labOf(k, lab0))}</b>${u ? ' (' + u + ')' : ''}`, r => r[k] != null, r => r.i, r => r[k] * sc, `%{y:.${d}f} ${u}`, '',
          k === 'dz_median_a' ? {autorange: 'reversed', zeroline: true, zerolinecolor: Th.axis} : {}, d]));
      const cols = Math.max(1, Math.min(panels.length, Math.floor(wide / 330))), nr = Math.ceil(panels.length / cols), ROW = 212;
      const lay = o.plotLayout(Th, '', {showlegend: false, height: ROW * nr, margin: {l: 0, r: 0, t: 0, b: 0}, hovermode: 'closest', annotations: [], uirevision: 'tmgrid'});
      const base = lay.xaxis, tr = [];
      delete lay.title;
      panels.forEach(([k, title, has, fx, fy, hover, xt, yextra, d], n) => {
        const c = n % cols, r = Math.floor(n / cols), a = n ? String(n + 1) : '', xs = 'x' + a, ys = 'y' + a;
        const x0 = (c + 48 / (wide / cols)) / cols, x1 = (c + 1 - 12 / (wide / cols)) / cols, y1 = 1 - (r + 30 / ROW) / nr, y0 = 1 - (r + 1 - (xt ? 36 : 24) / ROW) / nr;
        const pts = rows.filter(has), ya = pts.map(fy), m = k ? med(ya) : null;
        lay['xaxis' + a] = Object.assign({}, base, {domain: [x0, x1], anchor: ys, title: {text: xt, font: {size: 11}, standoff: 4}}, k ? {tickformat: 'd'} : {});
        lay['yaxis' + a] = Object.assign({}, base, {domain: [y0, y1], anchor: xs}, yextra);
        lay.annotations.push({text: title + (k ? ` · median ${fv(m, d)}` : ''), xref: 'paper', yref: 'paper', x: c / cols + 0.01 / cols, y: 1 - (r + 6 / ROW) / nr, xanchor: 'left', yanchor: 'top', showarrow: false, font: {size: 12.5, color: Th.ink}});
        tr.push({type: 'scattergl', mode: 'markers', x: pts.map(fx), y: ya, text: pts.map(q => q.stem), customdata: pts.map(q => q.i), xaxis: xs, yaxis: ys, meta: k || 'def',
          marker: {color: o.css('--s1'), size: 5, opacity: 0.85}, hovertemplate: `%{text}<br>${hover}<extra></extra>`});
        if (m != null) tr.push({type: 'scatter', mode: 'lines', x: [1, rows.length], y: [m, m], xaxis: xs, yaxis: ys, hoverinfo: 'skip', line: {color: Th.ink3, width: 1, dash: 'dot'}});
        if (s && has(s)) tr.push({type: 'scatter', mode: 'markers', x: [fx(s)], y: [fy(s)], xaxis: xs, yaxis: ys, hoverinfo: 'skip', meta: 'shown', marker: {color: o.css('--you'), size: 11, line: {color: Th.surface, width: 2}}});
      });
      await Pl.react(el, tr, lay, cfg);
      if (!alive()) return;
      open(el);
      return;
    }
    if ($('#tma_def')) {                                           // picks against the defocus of the CTF fit
      const pts = rows.filter(r => r.picks != null && r.defocus_a != null), s = rows[sel - 1];
      const tr = [{type: 'scatter', mode: 'markers', x: pts.map(r => r.defocus_a / 1e4), y: pts.map(r => r.picks), text: pts.map(r => r.stem), customdata: pts.map(r => r.i),
        marker: {color: o.css('--s1'), size: 5, opacity: 0.85}, hovertemplate: '%{text}<br>%{x:.2f} µm: %{y} picks<extra></extra>'}];
      if (s && s.picks != null && s.defocus_a != null) tr.push({type: 'scatter', mode: 'markers', x: [s.defocus_a / 1e4], y: [s.picks], hoverinfo: 'skip', marker: {color: o.css('--you'), size: 11, line: {color: Th.surface, width: 2}}});
      await Pl.react($('#tma_def'), tr, o.plotLayout(Th, '<b>Picks against defocus</b>', {showlegend: false, height: 210,
        margin: {l: 48, r: 10, t: 30, b: 34}, xaxis: {title: {text: 'defocus (µm)'}}, yaxis: {title: {text: 'picks'}}}), cfg);
      if (!alive()) return;
      open($('#tma_def'));
    }
    for (const [k, lab0, u, d, sc] of have) {
      const el = $('#tma_' + k); if (!el) continue;
      const lab = labOf(k, lab0);
      const pts = rows.filter(r => r[k] != null), m = med(pts.map(r => r[k] * sc)), s = rows[sel - 1];
      const tr = [{type: 'scatter', mode: 'markers', x: pts.map(r => r.i), y: pts.map(r => r[k] * sc), text: pts.map(r => r.stem), customdata: pts.map(r => r.i),
        marker: {color: o.css('--s1'), size: 5, opacity: 0.85}, hovertemplate: `%{text}<br>%{y:.${d}f} ${u}<extra></extra>`}];
      if (m != null) tr.push({type: 'scatter', mode: 'lines', x: [1, rows.length], y: [m, m], hoverinfo: 'skip', line: {color: Th.ink3, width: 1, dash: 'dot'}});
      if (s && s[k] != null) tr.push({type: 'scatter', mode: 'markers', x: [s.i], y: [s[k] * sc], hoverinfo: 'skip', marker: {color: o.css('--you'), size: 11, line: {color: Th.surface, width: 2}}});
      await Pl.react(el, tr, o.plotLayout(Th, `<b>${esc(lab)}</b>${u ? ' (' + u + ')' : ''} · median ${fv(m, d)}`, {showlegend: false, height: 210,
        margin: {l: 48, r: 10, t: 30, b: 30}, xaxis: {title: {text: ''}, tickformat: 'd'}, yaxis: k === 'dz_median_a' ? {autorange: 'reversed', zeroline: true, zerolinecolor: Th.axis} : {}}), cfg);
      if (!alive()) return;
      open(el);
    }
  };
  // The charts drawn at once when the rows changed, and one at a time; a step to another micrograph alone (only the
  // marked point moves) waits for the steps to rest: every step drew all of them again with every row, the draws of
  // a held arrow key or a dragged slider one over the other.
  let chartsRev = -1, chartsT = null, chartsBusy = false, chartsAgain = false;
  const chartsNow = async () => {
    clearTimeout(chartsT); chartsT = null;
    if (chartsBusy) { chartsAgain = true; return; }
    chartsBusy = true;
    try { await allCharts(); } catch (e) { /* drawn again at the next step */ }
    chartsBusy = false;
    if (chartsAgain) { chartsAgain = false; if (alive()) chartsNow(); }
  };
  const charts = () => {
    if (chartsRev !== rowsRev) { chartsRev = rowsRev; chartsNow(); return; }
    clearTimeout(chartsT); chartsT = setTimeout(chartsNow, CHART_REST_MS);
  };
  offs.push(() => clearTimeout(chartsT));
  // ---- the micrographs as a list: as searched, by their picks, the ones without picks, the starred ones
  let listBy = 'i', listKey = '', rowsRev = 0;      // rowsRev: the rows read again (their picks and depths may have changed with the same total)
  // the list's rows written as they changed: a running job's new micrograph appends one row (the whole list of 5,000
  // written again took ~0.2 s of script and a full layout at every micrograph); many changes (a reflag, another
  // order) write it whole. The rows are the same HTML either way.
  let listHtml = null;
  const listRows = (b, html) => {
    const old = listHtml, trs = b.children;
    listHtml = html;
    if (!html.length) { b.innerHTML = '<tr><td></td><td class="muted">none</td></tr>'; listHtml = null; return; }
    if (!old || trs.length !== old.length) { b.innerHTML = html.join(''); return; }
    const n = Math.min(old.length, html.length), diff = [];
    for (let k = 0; k < n; k++) if (old[k] !== html[k]) diff.push(k);
    if (diff.length > 64 && diff.length > n / 8) { b.innerHTML = html.join(''); return; }
    const tpl = document.createElement('tbody');
    for (const k of diff) { tpl.innerHTML = html[k]; trs[k].replaceWith(tpl.firstChild); }
    for (let k = old.length - 1; k >= html.length; k--) trs[k].remove();
    if (html.length > old.length) b.insertAdjacentHTML('beforeend', html.slice(old.length).join(''));
  };
  const micList = () => {
    const b = $('#tmlb'); if (!b || !alive()) return;
    const key = [rows.length, listBy, rowsRev, window.CelerisStars ? CelerisStars.rev() : '', SR && SR.only() ? 1 : 0].join('|');
    if (key !== listKey) {
      listKey = key;
      let rs = rows.slice();
      if (listBy === 'most') rs.sort((x, y) => (y.picks ?? -1) - (x.picks ?? -1));
      else if (listBy === 'few') rs.sort((x, y) => (x.picks ?? 1e9) - (y.picks ?? 1e9));
      else if (listBy === 'none') rs = rs.filter(r => r.picks === 0);
      if (listBy === 'star' || (SR && SR.only())) rs = rs.filter(r => CelerisStars.has(r.stem));
      const mk = x => window.CelerisStars ? CelerisStars.mark(x) : '';
      const html = rs.map(r => `<tr data-i="${r.i}" tabindex="0"><td>${r.i}</td><td title="${esc(r.stem)}">${mk(r.stem)}${esc(r.stem)}</td><td class="n ${r.picks === 0 ? 'zero' : ''}">${r.picks ?? '–'}</td>`
        + `<td class="n">${r.dz_median_a == null ? '–' : (r.dz_median_a / 10).toFixed(1)}</td><td class="n">${r.defocus_a == null ? '–' : (r.defocus_a / 1e4).toFixed(2)}</td></tr>`);
      listRows(b, html);
    }
    const old = b.querySelector('tr.on'); if (old) old.classList.remove('on');
    const tr = b.querySelector(`tr[data-i="${sel}"]`);
    if (tr) { tr.classList.add('on'); const w = tr.closest('.mplw'), y = tr.offsetTop - w.offsetTop; if (y < w.scrollTop || y > w.scrollTop + w.clientHeight - tr.offsetHeight) w.scrollTop = y - w.clientHeight / 3; }
  };
  $('#tmlb').onclick = e => { const tr = e.target.closest('tr[data-i]'); if (tr) show(+tr.dataset.i, true); };
  $('#tmlb').onkeydown = e => { const tr = e.target.closest('tr[data-i]'); if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); show(+tr.dataset.i, true); } };
  $('#tmls').onchange = e => { listBy = e.target.value; micList(); };
  // ---- key numbers
  const kpis = () => {
    const n = rows.length, P = rows.reduce((a, r) => a + (r.picks || 0), 0), tot = live ? live.total : n;
    const C = rows.reduce((a, r) => a + (r.candidates || 0), 0), eta = running && live && !(j.params || {}).live ? live.eta_s : null;   // (a Live job has no end)
    const k = [{v: `${fv(n)}${tot && tot !== n ? ' / ' + fv(tot) : ''}`, c: 'micrographs'}, {v: fv(P), c: 'picks', lead: true},
      {v: fv(n ? P / n : null, 0), c: 'per micrograph'}, {v: fv(med(rows.map(r => r.z_median)) ?? (j.summary || {}).z_median_kept, 1), c: 'median z of the picks'}];
    const sp = live && live.seconds_per_micrograph != null ? live.seconds_per_micrograph : med(rows.map(r => r.seconds)) ?? (j.summary || {}).seconds_per_micrograph;
    if (sp != null) k.push({v: fv(sp, 1), u: 's', c: 'per micrograph'});
    if (running && C) k.push({v: String(Math.round(100 * P / C)), u: '%', c: `of ${fv(C)} candidates kept`});
    const ds = med(rows.map(r => r.depth_spread_a)), tl = med(rows.map(r => r.ice_tilt_deg));
    if (ds != null) k.push({v: fv(ds / 10, 1), u: 'nm', c: 'depth spread, median', title: 'spread (5-95 %) of the picks\' depths about each micrograph\'s fitted plane: the ice thickness the particle centres fill (plus each pick\'s defocus error)'});
    if (tl != null) k.push({v: fv(tl, 1), u: '°', c: 'ice tilt, median'});
    if (eta != null) k.push(eta >= 5400 ? {v: '~' + fv(eta / 3600, 1), u: 'h', c: 'left'}
      : {v: eta >= 90 ? '~' + Math.round(eta / 60) : '~' + Math.round(eta), u: eta >= 90 ? 'min' : 's', c: 'left'});
    if (alive()) o.setKpis(k);
  };
  const progress = () => {
    const b = $('#tmprog'); if (!b || !live || !alive()) return;
    const pct = 100 * (live.done_frac ?? live.done) / Math.max(live.total, 1), fl = live.in_flight || [];
    const each = live.seconds_per_micrograph == null ? '' : live.seconds_per_micrograph >= 600 ? ` · ~${fv(live.seconds_per_micrograph / 3600, 1)} h each` : ` · ${fv(live.seconds_per_micrograph, 1)} s each`;
    const eta = (j.params || {}).live ? '' : live.eta_s == null ? '…' : live.eta_s >= 5400 ? '~' + fv(live.eta_s / 3600, 1) + ' h' : live.eta_s >= 90 ? '~' + Math.round(live.eta_s / 60) + ' min' : '~' + Math.round(live.eta_s) + ' s';
    // micrographs being searched now (an exhaustive search takes minutes to hours each): each one's share done
    const now = fl.length ? `<div class="tmnote" style="margin-top:5px">searching ${fl.map(v => `${esc(v.stem)} <b style="color:var(--ink)">${(100 * v.fraction).toFixed(1)} %</b>`).join(' · ')}</div>` : '';
    b.innerHTML = `<div><div class="tmnote" style="margin-bottom:5px"><b style="color:var(--ink)">${fv(live.done)} of ${fv(live.total)}</b> micrographs${each} · ${fv(rows.reduce((a, r) => a + (r.picks || 0), 0))} picks so far</div><div class="bar"><div style="width:${pct.toFixed(1)}%"></div></div>${now}</div>
      ${eta ? `<div class="eta"><b>${eta}</b><br><span class="muted">left</span></div>` : ''}`;
  };
  // (noted while the job runs, at each poll: whoever draws the page again at its end finds it)
  // (a page that has shown no micrograph yet - its first answer said the job ended - leaves the pin as it is)
  const hold = () => { if (!running || !micStem) return; if (!$('#tmf').checked) PINS.set(pinKey, {stem: micStem, t: Date.now()}); else PINS.delete(pinKey); };
  const show = (i, fromUser) => {
    if (!alive()) return;
    if (!rows.length) { const c = $('#tmcap'); if (c) c.textContent = running ? 'Waiting for the first search result…' : 'no micrographs were searched'; return; }
    i = Math.max(1, Math.min(rows.length, i));
    if (fromUser) $('#tmf').checked = i === rows.length && running;
    // (a late result of another micrograph moves the indices: the one shown stays, with its picture and zoom)
    const r = rows[i - 1], same = micStem === r.stem, key = rowKey(r);
    sel = i;
    $('#tmr').max = rows.length; $('#tmr').value = i;
    $('#tmcap').textContent = `${i} of ${rows.length} · ${r.stem}${r.picks != null ? ' · ' + fv(r.picks) + ' picks' : ''}`;
    const det = (j.movie_files || []).find(f => f.includes(r.stem));
    $('#tmdet').innerHTML = det ? `<a href="${o.file(det)}" target="_blank" rel="noopener">this micrograph's figure</a>` : '';
    if (!same) { micPicks = null; shownKey = null; pickFails = 0; loadMic(r.stem, key); }
    else if (key !== shownKey) loadPicks(r.stem, key);         // kept again (a changed threshold, filter or limit)
    if (SR) SR.update();
    hold();
    mineTable(); charts(); micList();
  };
  const tick = async () => {
    clearTimeout(timer);
    const gen = ++tickGen, mine_ = () => gen === tickGen && alive();     // (a poll asked for again - after Apply - ends the one under way)
    if (!alive()) return;
    let again = false;
    try {
      if (running) {
        const d = await api('/api/project/live?job=' + enc(name)).catch(() => null);
        if (!mine_()) return;
        if (d && d.kind) live = d;
      }
      const m = await mics();
      if (!mine_()) return;
      if (running && m.status && m.status !== 'running') {       // ended: its final page, on the micrograph held
        hold(); running = false;
        return o.reload();
      }
      // drawn again when the results changed: a micrograph searched, a timing record that came after its row, the
      // threshold changed (here, in another tab) or applied by the running job
      const fam = m.family || {}, own = fam.pick || {};
      const key = [m.rev, own.threshold_rev, own.threshold_applied, live && live.newest_record && live.newest_record.t].join('|');
      const fresh = key !== resKey;
      if (fresh) { rows = searched(m.rows || [], live); rowsRev++; thRev = [own.threshold_rev, own.threshold_applied].join('.'); }
      const mem = ['mc', 'pick'].map(k => fam[k]).filter(Boolean);
      $('#tmstate').innerHTML = (running ? '<span class="dot running pulse"></span><b>Running</b> ' : '') + mem.map(x => `<a href="#${x.name.slice(0, 3)}" class="muted" style="margin-left:6px"><span class="dot ${esc(x.status)}"></span>${esc(x.name.split('_')[1])} ${esc(x.name.slice(0, 3))}</a>`).join('');
      $('#tmn').textContent = `· ${rows.length}${live && live.total >= rows.length ? ' of ' + live.total : ''} micrographs`;
      if (fresh) {
        // (the key is kept only with the job's numbers in hand: a request that failed is made again by the next poll)
        let got = !(running || !pk || pkStale);
        // (a poll given up meanwhile - an Apply asked for a new one - leaves the job's numbers alone: its answer is the older one)
        if (!got) { let v = null; try { v = await api('/api/project/jobview?job=' + enc(name)); } catch (e) {} if (!mine_()) return; if (v) { pk = exact(v); got = true; pkStale = false; limitText(); } }
        if (got) { resKey = key; retries = 0; } else again = true;
        const sc = pk && pk.dz ? pk.dz.map(Math.abs).sort((a, b) => a - b) : null;
        if (sc && sc.length) L = Math.max(100, Math.ceil(sc[Math.floor(0.95 * (sc.length - 1))] / 50) * 50);
        else if (live && live.dz_kept) { const c = live.dz_kept, b = live.dz_bins, tot = c.reduce((a, x) => a + x, 0); let acc = 0, q = 0; const ab = c.map((_, i) => Math.abs((b[i] + b[i + 1]) / 2)); const o_ = ab.map((v, i) => [v, c[i]]).sort((x, y) => x[0] - y[0]); for (const [v, n_] of o_) { acc += n_; if (acc >= 0.95 * tot) { q = v; break; } } L = Math.max(100, Math.ceil(q / 50) * 50); }
        // (after Apply: the control with the job's state, whatever holds the focus)
        kpis(); progress(); thGroup(!thFresh); if (got) thFresh = false; cvSelect(); legend(); if (!running) crops();
        const held = pin || micStem, at = rows.findIndex(r => r.stem === held) + 1;
        if (at && pin && running) $('#tmf').checked = false;      // (before show: its hold() keeps the pin for a remount)
        if (at && (pin || (sel && !$('#tmf').checked))) show(at); else show(rows.length);
        if (at && pin) { pin = null; if (!running) PINS.delete(pinKey); }
      } else if (running) { kpis(); progress(); hold(); }
      // the shown micrograph's picks are not the catalog's (their request failed, or none is under way for them): again
      const r = rows[sel - 1];
      if (running && r && r.stem === micStem && rowKey(r) !== shownKey && pickFails <= 5) { again = true; loadPicks(r.stem, rowKey(r)); }
      if (running) {
        const lg = await api(`/api/project/log?job=${enc(name)}&${offset ? 'offset=' + offset : 'tail=4000'}`);
        if (!mine_()) return;
        if (lg.text) { offset = lg.offset; const ls = lg.text.trimEnd().split('\n'); $('#tmlast').textContent = ls[ls.length - 1].replace(/^\S+ \S+ /, ''); }
      }
    } catch (e) { again = true; /* the next tick */ }
    if (!mine_()) return;
    // (a finished job is asked once; again only for what did not come, a few times)
    if (running || (again && retries++ < 5)) timer = setTimeout(tick, 4000);
  };
  const lpText = () => { $('#tmlp').value = lp; $('#tmlpv').textContent = lp ? lp + ' Å' : 'off'; };
  const segs = () => {
    st.querySelectorAll('[data-c]').forEach(b => { b.classList.toggle('on', b.dataset.c === colour); b.setAttribute('aria-pressed', b.dataset.c === colour); });
    if ($('#tmcv') && !colour.startsWith('v:')) $('#tmcv').value = '';
    st.querySelectorAll('[data-ax]').forEach(b => { b.classList.toggle('on', b.dataset.ax === axis); b.setAttribute('aria-pressed', b.dataset.ax === axis); });
  };
  st.querySelectorAll('[data-c]').forEach(b => b.onclick = () => { colour = b.dataset.c; try { localStorage.setItem('celeris-tm-colour', colour); } catch (e) {} segs(); drawMic(); legend(); });
  st.querySelectorAll('[data-ax]').forEach(b => b.onclick = () => { axis = b.dataset.ax; segs(); sidePlots(); });
  segs(); lpText();
  offs.push(CelerisPickStyle.picks.bind(st), CelerisPickStyle.picks.on(() => { drawMic(); if (view === '3d') want3d(); }, $('#tmc')));
  offs.push(() => { clearTimeout(timer); tickGen++; });
  st.querySelectorAll('[data-v]').forEach(b => b.onclick = () => setView(b.dataset.v));
  const exText = () => { $('#tm3dx').value = exag; $('#tm3dxv').textContent = exag + '×'; };
  exText();
  $('#tm3dx').oninput = e => { exag = +e.target.value; exText(); try { localStorage.setItem('celeris-tm-exag', exag); } catch (err) {} want3d(); };
  $('#tm3di').onchange = e => { ice3d = e.target.checked; want3d(); };
  $('#tm3ds').onchange = e => { stems3d = e.target.checked; want3d(); };
  const setAxes = v => { axes = v; $('#tmax').checked = $('#tm3da').checked = v; try { localStorage.setItem('celeris-tm-axes', v ? '1' : '0'); } catch (e) {} drawMic(); };
  $('#tmax').onchange = e => setAxes(e.target.checked); $('#tm3da').onchange = e => setAxes(e.target.checked);
  $('#tmax').checked = $('#tm3da').checked = axes;
  $('#tm3dr').onclick = async () => { const el = $('#tm3dp'); if (el && el.data) (await CelerisPlots.plotly()).relayout(el, {'scene.camera': CAM}); };
  setView(view);
  $('#tmlp').oninput = e => { lp = +e.target.value; lpText(); try { localStorage.setItem('celeris-lowpass', lp); } catch (err) {} drawMic(); };
  tmMd = CelerisMicDisplay.controls($('#tmmdc'), () => { surf = null; drawMic(); });
  $('#tmr').oninput = e => show(+e.target.value, true);
  $('#tmp').onclick = () => stepMic(-1);
  $('#tmx').onclick = () => stepMic(1);
  $('#tmk').onchange = drawMic; $('#tmb').onchange = drawMic;
  $('#rgon').onchange = e => { rg.on = e.target.checked; $('#rgrow').style.display = rg.on ? '' : 'none'; if (rg.on) rgLoad(micStem); else $('#rgnote').textContent = '';
    drawMic(); thGroup(); mineTable(); sidePlots(); };       // (the limit tried counts only while regions are shown)
  $('#rgmin').oninput = e => { rg.moved = true; rg.min = +e.target.value; $('#rgminv').textContent = rg.min ? rg.min.toFixed(2) : 'off'; if ($('#tmapply')) $('#tmapply').disabled = false; drawMic(); };
  $('#rgmin').onchange = () => { thGroup(); mineTable(); sidePlots(); };
  // the limit's slider at the job's limit until it is moved (first shown, after Apply, after Undo)
  function limitText() { if (rg.moved || !$('#rgmin')) return; rg.min = jobLimit(); $('#rgmin').value = rg.min; $('#rgminv').textContent = rg.min ? rg.min.toFixed(2) : 'off'; }
  st.tabIndex = 0;
  // (← → step the micrographs; in a control - a slider, a number, a menu - they are the control's own)
  st.onkeydown = e => { if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return; if (e.key === 'ArrowLeft') stepMic(-1); if (e.key === 'ArrowRight') stepMic(1); };
  if (o.figs) o.figs([]);
  tick();
}
window.CelerisTM = {mount, plane, orientColour, drawPicks, searched, conf};
})();
