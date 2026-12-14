// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Place molecules job's page (placemol.py): the molecules at their poses in their tomogram, one 3D scene (the
// viewer's WebGL2 context, web/placescene.js), with the tomogram as an orthoslice or a slab, each type's surface level,
// colour and visibility, colour by type / class / score / depth / orientation / half set / local resolution, ambient
// occlusion, shadows and outlines, an opacity per type, per segmentation and for the tomogram (0 % hides it), a click on
// a copy names it; a type whose placement check did not beat random rotations is marked in its row and in the key line;
// Save view keeps levels, colours, opacities, camera and look with the job (levels, colours and opacities also re-make
// the exports); Image (PNG) and Movie (a turn, WebM). The same page drives the
// Python API's renders through window.celerisScene (headless Chromium: render.py, placemol.render).
//   CelerisPlaceMol.mount(el, {job, api, withProject, file, drawFigure, open, standalone})
(function () {
'use strict';
const G = window.CelerisPlaceGeom;
const STYLE = `
.pm-wrap { display: grid; gap: var(--gap, 10px); grid-template-columns: minmax(0, 1fr); }
@container jp (min-width: 62rem) { .pm-wrap { grid-template-columns: minmax(0, 1fr) 23rem; } }
.pm-view { position: relative; min-height: 22rem; height: clamp(22rem, 68vh, 56rem); border-radius: 8px; overflow: hidden; background: #0e0f13; }
/* the scene and its settings fit the window below the page head (--hero-h) on a job page: the settings column scrolls
   on its own with Save and export pinned at its foot (as the 3D inspector's export row) - Save view / Image / Movie were
   below the window at 1920 and 2560 px */
.jpage .pm-view { height: max(22rem, calc(var(--hero-h, 80vh) - 3rem)); }
@container jp (min-width: 62rem) { .jpage .pm-side { max-height: max(22rem, calc(var(--hero-h, 80vh) - 3rem)); overflow-y: auto; } }
.pm-side > .pm-card.pm-out { position: sticky; bottom: 0; z-index: 2; background: var(--surface, #161920); }
.pm-view canvas { width: 100%; height: 100%; display: block; touch-action: none; }
.pm-hud { position: absolute; left: 8px; bottom: 6px; font: 11px/1.3 ui-monospace, monospace; color: #c9ccd4; background: rgba(14,15,19,.55); padding: 2px 6px; border-radius: 4px; pointer-events: none; }
.pm-info { position: absolute; right: 8px; top: 8px; max-width: 18rem; font-size: 12px; background: rgba(14,15,19,.78); color: #e8e8ea; padding: 6px 9px; border-radius: 6px; display: none; }
.pm-busy { position: absolute; inset: 0; display: grid; place-items: center; color: #c9ccd4; font-size: 13px; pointer-events: none; }
.pm-visual-toggle { position:absolute;top:8px;right:8px;z-index:7;background:#18202ddd;color:#fff; }
.pm-wrap.pm-panel-closed { grid-template-columns:minmax(0,1fr); }
.pm-wrap.pm-panel-closed .pm-side { display:none; }
.pm-bare .pm-visual-toggle { display:none; }
.pm-effect { display:grid;grid-template-columns:100px minmax(0,1fr) 42px;gap:6px;align-items:center;margin:8px 0;font-size:13px; }
.pm-effect input { min-width:0;width:100%; }
.pm-op { grid-column: 1 / -1; display:grid;grid-template-columns:56px minmax(0,1fr) 42px;gap:6px;align-items:center;font-size:11.5px;color:var(--ink3); }
.pm-op input { min-width:0;width:100%; }
.pm-op output { font-variant-numeric: tabular-nums; text-align: right; }
.pm-type.pm-faded .nm { opacity: .55; }
.pm-chk { grid-column: 1 / -1; font-size: 11.5px; line-height: 1.35; color: #fff; background: #a3332b; border-radius: 5px; padding: 3px 7px; }
.pm-chk b { font-weight: 600; }
.pm-keybad { color: #fff; background: #a3332b; border-radius: 4px; padding: 0 6px; }
.pm-info { top:44px; }
.pm-side { display: flex; flex-direction: column; gap: 10px; min-width: 0; font-size: 12.5px; }
.pm-card { border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; min-width: 0; }
.pm-card h4 { margin: 0 0 6px; font-size: 12px; font-weight: 600; color: var(--ink2); text-transform: none; }
.pm-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; margin: 4px 0; min-width: 0; }
.pm-row label { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
.pm-row input[type=range] { flex: 1 1 8rem; min-width: 6rem; }
.pm-row select { max-width: 100%; }
.pm-type { display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto; gap: 4px 6px; align-items: center; padding: 4px 0; border-bottom: 1px solid var(--line); }
.pm-type:last-child { border-bottom: 0; }
.pm-type .nm { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pm-type .lv { grid-column: 1 / -1; display: flex; gap: 6px; align-items: center; color: var(--ink3); font-size: 11.5px; flex-wrap: wrap; }
.pm-type .lv input[type=number] { width: 6.5rem; }
.pm-type input[type=color] { width: 22px; height: 18px; padding: 0; border: 0; background: none; }
.pm-note { color: var(--ink3); font-size: 11.5px; }
.pm-bad { color: #d03b3b; }
.pm-key { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-bottom: 8px; font-size: 12.5px; }
.pm-key b { font-variant-numeric: tabular-nums; }
.pm-exp a { margin-right: 10px; display: inline-block; max-width: 100%; overflow-wrap: anywhere; }
.pm-bar { height: 8px; border-radius: 4px; margin-top: 3px; }
.pm-btns { display: flex; flex-wrap: wrap; gap: 6px; }
.pm-bare .pm-key, .pm-bare .pm-side, .pm-bare .pm-hud { display: none; }
.pm-bare .pm-view { position: fixed; inset: 0; height: auto; min-height: 0; border-radius: 0; }
`;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = (v, d = 2) => typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '–';
const COLOR_BY = [['type', 'type'], ['class', 'class'], ['score', 'score'], ['depth', 'depth (z)'], ['orientation', 'orientation'], ['half', 'half set'],
                  ['localres', 'local resolution'], ['membrane', 'distance to membrane']];

const EFFECTS=[['azimuth','Light angle',-180,180,1],['elevation','Light height',5,85,1],['ambient','Ambient',0.25,2,0.05],['key','Key light',0,2,0.05],['specular','Highlights',0,2,0.05],['dof','Depth of field',0,1,0.05],['focus','Focus',-1,1,0.05],['fog','Fog',0,1,0.05],['exposure','Exposure',-2,2,0.1]];
async function mount(el, ctx) {
  if (ctx.bare) el.classList.add('pm-bare');           // the scene alone (the standalone page's ?bare=1: Python renders)
  if (!document.getElementById('pm-style')) { const s = document.createElement('style'); s.id = 'pm-style'; s.textContent = STYLE; document.head.appendChild(s); }
  const job = ctx.job.name, wp = ctx.withProject || (u => u);
  const getJSON = async u => { const r = await fetch(wp(u)); if (!r.ok) throw new Error((await r.text()) || r.statusText); return r.json(); };
  const getBin = async u => { const r = await fetch(wp(u)); if (!r.ok) throw new Error((await r.text()) || r.statusText); return r.arrayBuffer(); };
  let sc;
  try { sc = await getJSON(`/api/project/placemol/scene?job=${encodeURIComponent(job)}`); }
  catch (e) { el.innerHTML = `<div class="pm-note">The scene could not be read: ${esc(e.message)}</div>`; return; }
  const ed = sc.edits || {};
  const spa = sc.kind === 'spa', W = spa ? 'micrograph' : 'tomogram';      // single particles: micrographs as planes
  const hasRes = spa && sc.units.some(u => u.residual);
  const most = spa ? sc.units.slice().sort((a, b) => (b.residual ? 1 : 0) - (a.residual ? 1 : 0) || Object.values(b.counts || {}).reduce((x, y) => x + y, 0) - Object.values(a.counts || {}).reduce((x, y) => x + y, 0))[0] : sc.units[0];
  const S = {unit: ed.tomogram && sc.units.some(u => u.name === ed.tomogram) ? ed.tomogram : (most || {}).name, colorBy: ed.color_by || 'type',
             levels: Object.assign({}, ed.levels || {}), colors: Object.assign({}, ed.colors || {}), hidden: new Set(ed.hidden || []),
             opacity: Object.assign({}, ed.opacity || {}),
             look: Object.assign({tomo: 'slice', axis: 'z', pos: 0.5, thick_a: 40, slab_a: 600, contrast: [0.2, 0.85], invert: false, alpha: 1,
                                  ao: true, shadows: true, outlines: true, box: true, clip: false, light: 1}, ed.look || {}),
             insts: null, pending: new Set(), loaded: {}};
  sc.types.forEach(t => { if (S.colors[t.key]) t.color = S.colors[t.key]; });
  const segs = sc.segments || [];
  segs.forEach(g => { if (S.colors[g.key]) g.color = S.colors[g.key]; });
  // opacity 0 (hidden) .. 1 (opaque): the page's edits, else scene.json's (exports), else opaque (jobs made before it)
  const opaOf = o => { const v = S.opacity[o.key] ?? o.opacity ?? 1; return isFinite(+v) ? Math.min(1, Math.max(0, +v)) : 1; };
  const opaRow = (o, what) => { const v = Math.round(100 * opaOf(o)); return `<div class="pm-op"><label for="pm-op-${o.key}">opacity</label><input id="pm-op-${o.key}" type="range" class="opa" min="0" max="100" step="1" value="${v}" aria-label="opacity of ${esc(what)}"><output>${v ? v + ' %' : 'hidden'}</output></div>`; };
  // the placement check's verdict (placemol.placement_check): copies that did not beat random rotations are drawn at
  // their poses anyway; a scene without a verdict (older jobs): z < 2
  const badCheck = c => c && (c.verdict ? c.verdict !== 'placed' : typeof c.z === 'number' && c.z < 2);
  const verdictOf = c => c.verdict || 'not better than random rotations';
  S.byLabel = Object.assign({}, ed.by_label || {});
  const segRows = segs.map(g => `<div class="pm-type" data-s="${g.key}"><input type="checkbox" class="vis" ${S.hidden.has(g.key) ? '' : 'checked'} aria-label="show ${esc(g.label)}">
      <input type="color" class="col" value="${esc(g.color)}" aria-label="colour"><span class="nm" title="${esc(g.label)}">${esc(g.label)}</span><span class="pm-note cnt"></span>
      <div class="lv"><label><input type="checkbox" class="byl" ${S.byLabel[g.key] === false ? '' : 'checked'}> each piece its own colour</label></div>${opaRow(g, g.label)}</div>`).join('');
  const chk = sc.check || {}, nCopies = sc.types.reduce((a, t) => a + (t.n || 0), 0);
  const typeRows = sc.types.map(t => {
    const c = chk[t.key], lv = S.levels[t.key] ?? t.level;
    const bad = badCheck(c);
    return `<div class="pm-type" data-k="${t.key}"><input type="checkbox" class="vis" ${S.hidden.has(t.key) ? '' : 'checked'} aria-label="show ${esc(t.label)}">
      <input type="color" class="col" value="${esc(t.color)}" aria-label="colour"><span class="nm" title="${esc(t.label)}">${esc(t.label)}</span><span class="pm-note">${(t.n || 0).toLocaleString()}</span>
      ${bad ? `<div class="pm-chk" role="note">⚠ <b>Placement check: ${esc(verdictOf(c))}</b> (z ${num(c.z, 1)}; r ${num(c.r_pose, 3)} at the poses, ${num(c.r_random_rotation, 3)} at random rotations). These copies are drawn at their poses, which may be no better than random orientations.</div>` : ''}
      <div class="lv">level <input type="number" class="lev" step="any" value="${+lv.toPrecision(4)}"><button type="button" class="def" title="the 3D viewer's default level of this map">default</button>
      <span>${t.radius_a ? '⌀ ' + Math.round(2 * t.radius_a) + ' Å' : ''}</span>${c ? `<span class="${bad ? 'pm-bad' : ''}" title="map at the poses vs random rotations (placement check)">check z ${num(c.z, 1)}</span>` : ''}</div>${opaRow(t, t.label)}</div>`;
  }).join('');
  // the 3D viewer's rendering inspector (v3tools.js panel: looks, lighting, figure effects, ray tracing, quality); this
  // page's own lighting card only where that script is missing
  const shared = !!(window.CelerisV3Tools && window.CelerisV3Tools.panel);
  const unitOpts = sc.units.map(u => `<option value="${esc(u.name)}" ${u.name === S.unit ? 'selected' : ''}>${esc(u.name)} · ${Object.values(u.counts || {}).reduce((a, b) => a + b, 0).toLocaleString()}</option>`).join('');
  const checkLine = Object.entries(chk).map(([k, c]) => { const t = sc.types.find(x => x.key === k) || {label: k};
    const ctl = c.controls ? Object.entries(c.controls).filter(([n]) => n !== 'random_rotation').map(([n, v]) => `${n.replace(/_/g, ' ')} ${num(v, 3)}`).join(', ') : '';
    return `<span${badCheck(c) ? ' class="pm-bad"' : ''}>${badCheck(c) ? `<span class="pm-keybad">⚠ ${esc(verdictOf(c))}</span> ` : ''}${esc(t.label)}: r <b>${num(c.r_pose, 3)}</b> at the poses vs <b>${num(c.r_random_rotation, 3)}</b> at random rotations${ctl ? ` (${ctl})` : ''}, ${Math.round(100 * c.above_random95)} % above their 95th percentile (z ${num(c.z, 1)})</span>`; }).join('');
  const rs = sc.residual || {};
  const resLine = rs.placed && rs.random ? `<span title="band-passed power in a disk of the particle's radius, relative to random positions away from every pick">residual power: placed ${num(rs.placed.power_micrograph)} → <b>${num(rs.placed.power_residual)}</b>${rs.missed ? `, picks not placed ${num(rs.missed.power_micrograph)} → <b>${num(rs.missed.power_residual)}</b>` : ''} (random 1)</span>` : '';
  el.innerHTML = `<div class="pm-key"><span><b>${sc.types.length}</b> type${sc.types.length === 1 ? '' : 's'}</span><span><b>${nCopies.toLocaleString()}</b> copies</span>
      <span><b>${sc.units.length}</b> ${W}${sc.units.length === 1 ? '' : 's'}</span>${checkLine}${resLine}</div>
    <div class="pm-wrap"><div class="pm-view"><canvas tabindex="0" aria-label="the molecules in the ${W}"></canvas><button type="button" class="pm-visual-toggle" aria-expanded="true">Rendering</button><div class="pm-hud"></div><div class="pm-info" role="status"></div><div class="pm-busy">Loading the ${W}…</div></div>
    <div class="pm-side">
      <div class="pm-card"><h4>${spa ? 'Micrograph' : 'Tomogram'}</h4>
        <div class="pm-row"><select class="unit" aria-label="${W}">${unitOpts}</select>
          <select class="tomo" aria-label="${W} display"><option value="slice">${spa ? 'shown' : 'slice'}</option>${spa ? '' : '<option value="slab">slab</option>'}<option value="off">off</option></select>
          ${spa ? `<select class="view" aria-label="image" ${hasRes ? '' : 'hidden'}><option value="">micrograph</option><option value="residual">residual</option></select><select class="axis" hidden><option value="z">z</option></select>`
               : '<select class="axis" aria-label="axis"><option value="z">z</option><option value="y">y</option><option value="x">x</option></select>'}</div>
        <div class="pm-row" ${spa ? 'style="display:none"' : ''}><label>position</label><input type="range" class="pos" min="0" max="1" step="0.002"></div>
        <div class="pm-row" ${spa ? 'style="display:none"' : ''}><label class="thl">thickness</label><input type="range" class="thick" min="0" max="400" step="5"><span class="pm-note thv"></span></div>
        <div class="pm-row"><label for="pm-talpha">opacity</label><input id="pm-talpha" type="range" class="talpha" min="0" max="100" step="1" aria-label="opacity of the ${W}"><span class="pm-note tav"></span></div>
        <div class="pm-row"><label>contrast</label><input type="range" class="clo" min="0" max="1" step="0.01" aria-label="black"><input type="range" class="chi" min="0" max="1" step="0.01" aria-label="white"></div>
        <div class="pm-row"><label><input type="checkbox" class="inv"> invert</label><label ${spa ? 'style="display:none"' : ''}><input type="checkbox" class="clip"> molecules only near the slice</label><label><input type="checkbox" class="box"> box</label></div>
        ${spa ? `<div class="pm-note">z: each particle's depth from its own defocus (higher = less underfocus, towards the source); 0 without per-particle defocus.${hasRes ? ' Residual: the micrograph with every placed particle\'s projection subtracted.' : ''}</div>` : ''}
      </div>
      <div class="pm-card"><h4>Molecules</h4>${typeRows}
        <div class="pm-row"><label>colour by <select class="cby">${COLOR_BY.map(([k, n]) => `<option value="${k}" ${k === S.colorBy ? 'selected' : ''}>${n}</option>`).join('')}</select></label></div>
        <div class="pm-bar" hidden></div><div class="pm-note rng"></div>

      </div>
      ${shared ? '<div class="pm-card pm-lighting pm-gfx"><h4>Rendering</h4></div>' : `<div class="pm-card pm-lighting"><h4>Lighting &amp; effects</h4><div class="pm-row"><label>Look <select class="effect-mode"><option value="custom">Custom / saved</option><option value="simple">Simple</option><option value="soft">Soft</option><option value="manuscript">Manuscript</option></select></label><label>Background <input class="effect-bg" type="color" aria-label="Scene background"></label></div>
        <div class="pm-row"><label><input type="checkbox" class="ao"> AO</label><label><input type="checkbox" class="sh"> Shadows</label><label><input type="checkbox" class="ol"> Outlines</label></div>
        ${EFFECTS.map(([k,label,min,max,step])=>`<div class="pm-effect"><label for="pm-effect-${k}">${label}</label><input id="pm-effect-${k}" data-effect="${k}" type="range" min="${min}" max="${max}" step="${step}"><output></output></div>`).join('')}
      </div>`}
      ${segs.length ? `<div class="pm-card"><h4>Segmentation</h4>${segRows}</div>` : ''}
      <div class="pm-card"><h4>Files for ChimeraX</h4>
        <div class="pm-exp">${['scene.cxc', 'scene_positions.py', 'scene_positions.json'].map(n => `<a href="${wp('/api/project/placemol/export?job=' + encodeURIComponent(job) + '&name=' + n)}" download>${n}</a>`).join('')}
          <span class="uexp"></span>${sc.types.map(t => `<a href="${wp('/api/project/placemol/export?job=' + encodeURIComponent(job) + '&name=' + t.key + '.obj')}" download>${t.key}.obj</a>`).join('')}</div>
        <div class="pm-note">scene.cxc opens the ${W}s and maps in ChimeraX with every copy placed (download the three scene files to one folder).</div>
      </div>
      <div class="pm-card pm-out"><h4>Save and export</h4>
        <div class="pm-btns"><button type="button" class="save">Save view</button><button type="button" class="png">Image</button><button type="button" class="mov">Movie</button></div>
        <div class="pm-note msg" role="status"></div>
      </div>
    </div></div>`;
  const $ = s => el.querySelector(s);
  const canvas = $('canvas'), hud = $('.pm-hud'), info = $('.pm-info'), busy = $('.pm-busy');
  let viewer, scene;
  try {
    viewer = window.CelerisVolume.create(canvas);
    scene = window.CelerisPlaceScene.attach(viewer, canvas, {onFrame: st => onFrame(st)});
  } catch (e) { busy.textContent = 'The 3D scene needs WebGL2: ' + e.message; return; }
  const sizeVol = spa ? (viewer.software ? 1024 : 1536) : (viewer.software ? 192 : 320);
  S.view = '';
  // ------------------------------------------------------------------ controls
  const L = S.look;
  let gfx = null;
  // the shared inspector's look -> the scene (and into L, which Save view keeps with the job): AO from Soft / Studio
  // lighting with AO strength > 0, shadows from Studio with Shadows > 0, outlines, the background
  const fromViewer = () => {
    const g = viewer.graphics, light = viewer.state.light;
    Object.assign(L, {graphics: g, lighting: light, outlines: !!viewer.state.outline, ao: light !== 'simple' && g.ao > 0,
                      shadows: light === 'full' && g.shadow > 0, light: light === 'simple' ? 0 : 1});
    const bg = viewer.colors.own.bg; if (bg) L.background = bg; else delete L.background;
    scene.set(Object.assign({}, L, {graphicsLight: true, colorLR: S.colorBy === 'localres'}));
  };
  // a look given as fields (a job's saved view, the Python API's setLook: graphics, lighting or ao / shadows / light,
  // outlines, background) into the viewer, which the inspector and the scene then follow
  const applyLook = o => {
    if (!o) return;
    const g = Object.assign({}, viewer.graphics, o.graphics || {});
    let light = o.lighting;
    if (!light && ('ao' in o || 'shadows' in o || 'light' in o))
      light = o.light === 0 ? 'simple' : o.shadows ? 'full' : o.ao === false ? 'simple' : 'soft';
    if (light && light !== 'simple' && o.ao !== false && !(g.ao > 0)) g.ao = 0.85;
    if (light === 'full' && !(g.shadow > 0)) g.shadow = 0.55;
    viewer.setGraphics(g);
    if (light) viewer.setLighting(light);
    if ('outlines' in o) viewer.setOutlines(o.outlines !== false);
    if (o.background) viewer.setColors({bg: o.background});
    if (gfx) gfx.changed();
  };
  if (shared) {
    gfx = window.CelerisV3Tools.panel(viewer, $('.pm-gfx'), {ns: 'place-', kind: 'molecules'});
    if (ed.look && (ed.look.graphics || ed.look.lighting)) applyLook(ed.look);   // the job's saved view over the browser's last look
    viewer.onGraphics(fromViewer); fromViewer();
  } else viewer.setGraphics(L.graphics||{azimuth:-34,elevation:37});
  const setLook = shared ? fromViewer : () => {if(L.graphics){viewer.setGraphics(L.graphics);L.graphics=viewer.graphics;}if(L.background)viewer.setColors({bg:L.background});scene.set(Object.assign({}, L, {graphicsLight:!!L.graphics,colorLR: S.colorBy === 'localres'}));};
  const sync = () => {
    $('.tomo').value = L.tomo; $('.axis').value = L.axis; $('.pos').value = L.pos;
    $('.thick').value = L.tomo === 'slab' ? Math.min(400, L.slab_a / 10) : L.thick_a; $('.thl').textContent = L.tomo === 'slab' ? 'slab' : 'thickness';
    $('.thv').textContent = (L.tomo === 'slab' ? L.slab_a : L.thick_a) + ' Å';
    const ta = Math.round(100 * (L.alpha ?? 1)); $('.talpha').value = ta; $('.tav').textContent = ta ? ta + ' %' : 'hidden';
    $('.clo').value = L.contrast[0]; $('.chi').value = L.contrast[1]; $('.inv').checked = L.invert; $('.clip').checked = L.clip; $('.box').checked = L.box;
    if (shared) return;
    $('.effect-mode').value=L.effectMode||'custom';$('.effect-bg').value=L.background||viewer.background;
    for(const [key] of EFFECTS){const input=$(`[data-effect="${key}"]`);input.value=viewer.graphics[key];input.nextElementSibling.textContent=Number(viewer.graphics[key].toFixed(2));}
    $('.ao').checked = L.ao; $('.sh').checked = L.shadows; $('.ol').checked = L.outlines;
  };
  sync();
  const on = (s, ev, f) => $(s).addEventListener(ev, f);
  on('.pm-visual-toggle','click',e=>{const closed=$('.pm-wrap').classList.toggle('pm-panel-closed');e.currentTarget.setAttribute('aria-expanded',String(!closed));});
  if (!shared) {
  on('.effect-bg','input',e=>{L.background=e.target.value;setLook();});
  el.querySelectorAll('[data-effect]').forEach(input=>input.oninput=()=>{L.graphics=Object.assign({},viewer.graphics,{[input.dataset.effect]:+input.value,raytrace:'off'});L.effectMode='custom';setLook();sync();});
  on('.effect-mode','change',e=>{const key=e.target.value;if(key==='custom')return;const preset=CelerisVolume.renderMode(key==='soft'?'high':key);L.effectMode=key;L.graphics=preset.graphics;L.graphics.raytrace='off';L.background=preset.colors.bg||'#303947';L.ao=preset.graphics.ao>0;L.shadows=false;L.outlines=preset.outline;L.light=key==='simple'?0:1;setLook();sync();});
  }
  on('.tomo', 'change', e => { L.tomo = e.target.value; sync(); setLook(); });
  on('.axis', 'change', e => { L.axis = e.target.value; setLook(); });
  on('.pos', 'input', e => { L.pos = +e.target.value; setLook(); });
  on('.talpha', 'input', e => { L.alpha = +e.target.value / 100; sync(); setLook(); });
  on('.thick', 'input', e => { if (L.tomo === 'slab') L.slab_a = +e.target.value * 10; else L.thick_a = +e.target.value; sync(); setLook(); });
  on('.clo', 'input', e => { S.userContrast = true; L.contrast = [Math.min(+e.target.value, L.contrast[1] - 0.01), L.contrast[1]]; setLook(); });
  on('.chi', 'input', e => { S.userContrast = true; L.contrast = [L.contrast[0], Math.max(+e.target.value, L.contrast[0] + 0.01)]; setLook(); });
  [['.inv', 'invert'], ['.clip', 'clip'], ['.box', 'box'], ...(shared ? [] : [['.ao', 'ao'], ['.sh', 'shadows'], ['.ol', 'outlines']])].forEach(([s, k]) => on(s, 'change', e => { L[k] = e.target.checked; if(k==='ao'&&L.ao&&L.graphics&&!L.graphics.ao)L.graphics.ao=0.85; if(['ao','shadows','outlines'].includes(k)){L.effectMode='custom';$('.effect-mode').value='custom';} setLook(); }));
  on('.unit', 'change', e => loadUnit(e.target.value));
  if (spa) on('.view', 'change', e => { S.view = e.target.value; reloadImage(); });
  on('.cby', 'change', e => { S.colorBy = e.target.value; recolour(); setLook(); });
  el.querySelectorAll('.pm-type[data-k]').forEach(row => {
    const k = row.dataset.k, t = sc.types.find(x => x.key === k);
    row.querySelector('.vis').addEventListener('change', e => { if (e.target.checked) S.hidden.delete(k); else S.hidden.add(k); scene.setVisible(k, e.target.checked); });
    row.querySelector('.col').addEventListener('input', e => { t.color = S.colors[k] = e.target.value; recolour(); });
    const lev = row.querySelector('.lev');
    lev.addEventListener('change', () => { const v = parseFloat(lev.value); if (isFinite(v) && v !== 0) setLevel(t, v); });
    row.querySelector('.def').addEventListener('click', () => { lev.value = +t.default_level.toPrecision(4); setLevel(t, t.default_level); });
    wireOpacity(row, t);
  });
  el.querySelectorAll('.pm-type[data-s]').forEach(row => {
    const k = row.dataset.s, g = segs.find(x => x.key === k);
    row.querySelector('.vis').addEventListener('change', e => { if (e.target.checked) S.hidden.delete(k); else S.hidden.add(k); scene.setVisible(k, e.target.checked); });
    row.querySelector('.col').addEventListener('input', e => { g.color = S.colors[k] = e.target.value; segColour(g); });
    row.querySelector('.byl').addEventListener('change', e => { S.byLabel[k] = e.target.checked; scene.setType(k, {byLabel: e.target.checked}); });
    wireOpacity(row, g);
  });
  function setOpacity(o, a) {                      // 0 .. 1: the slider, the scene, the row's look
    S.opacity[o.key] = Math.min(1, Math.max(0, +a)); scene.setOpacity(o.key, S.opacity[o.key]);
    const row = el.querySelector(`.pm-type[data-k="${o.key}"], .pm-type[data-s="${o.key}"]`);
    if (row) { const v = Math.round(100 * S.opacity[o.key]), r = row.querySelector('.opa'); if (r) r.value = v;
      const out = row.querySelector('.pm-op output'); if (out) out.textContent = v ? v + ' %' : 'hidden'; row.classList.toggle('pm-faded', v < 100); }
  }
  function wireOpacity(row, o) {
    row.querySelector('.opa').addEventListener('input', e => setOpacity(o, +e.target.value / 100));
    row.classList.toggle('pm-faded', opaOf(o) < 1);
  }
  // ------------------------------------------------------------------ data
  const levelOf = t => S.levels[t.key] ?? t.level;
  async function fetchMesh(t, lod) {
    const id = t.key + ':' + lod + ':' + levelOf(t);
    if (S.pending.has(id) || S.loaded[id]) return;
    S.pending.add(id);
    try {
      const ab = await getBin(`/api/project/placemol/mesh?job=${encodeURIComponent(job)}&type=${t.key}&lod=${lod}&level=${levelOf(t)}`);
      if (id.split(':')[2] !== String(levelOf(t))) return;          // a level changed meanwhile
      const h = scene.setMesh(t.key, lod, ab); S.loaded[id] = h;
    } catch (e) { msg(`${t.label}: ${e.message}`); }
    finally { S.pending.delete(id); }
  }
  function setLevel(t, v) {
    S.levels[t.key] = v; S.loaded = Object.fromEntries(Object.entries(S.loaded).filter(([id]) => !id.startsWith(t.key + ':')));
    scene.clearMeshes(t.key);
    const n = (t.lods || []).length; fetchMesh(t, n - 1).then(() => fetchMesh(t, Math.max(0, n - 2)));
  }
  function segColour(g) {
    const c = G.hex(g.color); scene.setColours(g.key, new Uint8Array([Math.round(255 * c[0]), Math.round(255 * c[1]), Math.round(255 * c[2]), 255]));
  }
  async function loadSegments(name, unit, hd) {           // each segmentation's surface in this tomogram: one copy at its frame
    for (const g of segs) {
      const e = (g.units || {})[name], row = el.querySelector(`.pm-type[data-s="${g.key}"]`);
      scene.clearMeshes(g.key);
      if (!e) { scene.setInstances(g.key, new Float32Array(0), new Uint8Array(0), null); if (row) row.querySelector('.cnt').textContent = 'not in ' + name; continue; }
      if (row) row.querySelector('.cnt').textContent = `${e.labels} piece${e.labels === 1 ? '' : 's'}`;
      scene.setType(g.key, {lods: e.lods, radius_a: e.radius_a, color: g.color, segment: true, byLabel: S.byLabel[g.key] !== false, opacity: opaOf(g)});
      scene.setInstances(g.key, G.instanceBuffer({n: 1, xyz: [0, 0, 0], q: [1, 0, 0, 0]}, hd, unit), new Uint8Array(4), null);
      segColour(g); scene.setVisible(g.key, !S.hidden.has(g.key));
      for (let lod = e.lods.length - 1; lod >= 0; lod--) {
        try { const ab = await getBin(`/api/project/placemol/segmesh?job=${encodeURIComponent(job)}&key=${g.key}&unit=${encodeURIComponent(name)}&lod=${lod}`);
              if (S.unit === name) scene.setMesh(g.key, lod, ab); }
        catch (err) { msg(`${g.label}: ${err.message}`); }
      }
    }
  }
  function recolour() {
    if (!S.insts) return;
    let rng = null;
    for (const t of sc.types) {
      const inst = S.insts.types[t.key]; if (!inst) continue;
      const mode = S.colorBy === 'localres' ? 'type' : S.colorBy;
      if (['score', 'depth', 'membrane'].includes(mode) && !rng) {
        const all = sc.types.flatMap(x => { const d = S.insts.types[x.key]; if (!d) return [];
          return mode === 'score' ? d.score : mode === 'depth' ? Array.from({length: d.n}, (_, i) => d.xyz[3 * i + 2]) : (d.membrane_a || []); });
        rng = G.rangeOf(all);
      }
      const c = G.colours(mode, inst, t, {range: rng || undefined});
      scene.setColours(t.key, c.rgba);
    }
    const bar = $('.pm-bar'), r = $('.rng');
    // the scale a saved picture gets (colourscale.js): the ramp and range placegeom.colours used
    S.scale = rng ? {title: {score: 'Score', depth: 'Depth (z)', membrane: 'Distance to a membrane'}[S.colorBy], unit: S.colorBy === 'score' ? '' : 'Å',
      range: [rng[0], rng[1]], decimals: S.colorBy === 'score' ? 3 : 0,
      colourAt: S.colorBy === 'membrane' ? (t => G.ramp('coolwarm', 1 - t).map(v => Math.round(255 * v))) : (t => G.ramp('viridis', t).map(v => Math.round(255 * v)))} : null;
    if (rng) {
      const ramp = S.colorBy === 'membrane' ? 'coolwarm' : 'viridis', stops = [0, 0.25, 0.5, 0.75, 1].map(x => { let c = G.ramp(ramp, S.colorBy === 'membrane' ? 1 - x : x); return `rgb(${c.map(v => Math.round(255 * v)).join(',')}) ${x * 100}%`; });
      bar.hidden = false; bar.style.background = `linear-gradient(90deg, ${stops.join(',')})`;
      r.textContent = `${num(rng[0], S.colorBy === 'score' ? 3 : 0)} … ${num(rng[1], S.colorBy === 'score' ? 3 : 0)}${S.colorBy === 'score' ? '' : ' Å'}`;
    } else if (S.colorBy === 'orientation') { bar.hidden = true; r.textContent = 'hue: the map z axis\'s direction in the tomogram\'s xy plane; light / dark: pointing up (+z) / down'; }
    else if (S.colorBy === 'localres') { bar.hidden = false; bar.style.background = 'linear-gradient(90deg, #de2e26, #fac740, #8cd973, #408cf2)'; r.textContent = 'fine … coarse (each map\'s own local resolution, where it has one)'; }
    else { bar.hidden = true; r.textContent = ''; }
  }
  async function loadUnit(name) {
    S.unit = name; busy.style.display = ''; busy.textContent = `Loading ${name}…`; info.style.display = 'none';
    const unit = sc.units.find(u => u.name === name);
    try {
      const view = spa && unit.residual ? S.view : '';
      if (spa) { const v = $('.view'); v.hidden = !unit.residual; v.value = view; }
      await viewer.load(wp(`/api/project/placemol/volume?job=${encodeURIComponent(job)}&unit=${encodeURIComponent(name)}&size=${sizeVol}${view ? '&view=' + view : ''}`));
      scene.setUnit(unit);
      if (!(ed.look && ed.look.contrast) && !S.userContrast) { L.contrast = autoContrast(viewer.state.data); sync(); }
      S.insts = await getJSON(`/api/project/placemol/instances?job=${encodeURIComponent(job)}&unit=${encodeURIComponent(name)}`);
      const hd = viewer.head;
      for (const t of sc.types) {
        const inst = S.insts.types[t.key] || {n: 0, xyz: [], q: []};
        scene.setType(t.key, {lods: t.lods, radius_a: t.radius_a, color: t.color, opacity: opaOf(t)});
        scene.setInstances(t.key, G.instanceBuffer(inst, hd, unit), new Uint8Array(4 * inst.n).fill(200), null);
        scene.setVisible(t.key, !S.hidden.has(t.key));
      }
      recolour(); setLook();
      const segsDone = loadSegments(name, unit, hd);
      await Promise.all(sc.types.map(t => fetchMesh(t, (t.lods || []).length - 1)));
      await Promise.all(sc.types.map(t => fetchMesh(t, Math.max(0, (t.lods || []).length - 2))));
      await segsDone;
      if (ed.camera && !S.camSet) { applyCamera(ed.camera); S.camSet = true; }
      $('.uexp').innerHTML = [`${name}_particles.star`, `${name}.glb`].map(n => `<a href="${wp('/api/project/placemol/export?job=' + encodeURIComponent(job) + '&name=' + encodeURIComponent(n))}" download>${esc(n)}</a>`).join('');
      busy.style.display = 'none';
    } catch (e) { busy.textContent = `${name}: ${e.message}`; throw e; }
  }
  async function reloadImage() {                    // the micrograph or its residual, the molecules as they are
    const unit = sc.units.find(u => u.name === S.unit); if (!unit) return;
    busy.style.display = ''; busy.textContent = `Loading ${S.view || 'the micrograph'}…`;
    try {
      const st = viewer.state, keep = {q: st.q.slice(), dist: st.dist, pan: st.pan.slice(), ctr: st.ctr.slice()};
      await viewer.load(wp(`/api/project/placemol/volume?job=${encodeURIComponent(job)}&unit=${encodeURIComponent(S.unit)}&size=${sizeVol}${S.view ? '&view=' + S.view : ''}`));
      Object.assign(viewer.state, keep); scene.setUnit(unit);
      for (const t of sc.types) {                  // (the copies again on this image's grid: its own binning)
        const inst = (S.insts && S.insts.types[t.key]) || {n: 0, xyz: [], q: []};
        scene.setInstances(t.key, G.instanceBuffer(inst, viewer.head, unit), new Uint8Array(4 * inst.n).fill(200), null);
      }
      recolour();
      if (!S.userContrast) { L.contrast = autoContrast(viewer.state.data); sync(); }
      setLook(); busy.style.display = 'none';
    } catch (e) { busy.textContent = e.message; }
  }
  // the tomogram's grey levels: 0.5 % and 99.8 % of a sample of its voxels (the payload: dense matter bright)
  function autoContrast(d) {
    if (!d || !d.length) return [0.2, 0.85];
    const step = Math.max(1, Math.floor(d.length / 200000)), h = new Uint32Array(256); let n = 0;
    for (let i = 0; i < d.length; i += step) { h[d[i]]++; n++; }
    const at = f => { let c = 0; for (let k = 0; k < 256; k++) { c += h[k]; if (c >= f * n) return k / 255; } return 1; };
    let m = 0, v = 0; for (let k = 0; k < 256; k++) m += h[k] * k / 255; m /= n;
    for (let k = 0; k < 256; k++) v += h[k] * Math.pow(k / 255 - m, 2); const sd = Math.sqrt(v / n);
    const lo = Math.max(at(0.001), m - 3 * sd), hi = Math.min(at(0.999), m + 3 * sd);
    return hi > lo + 0.02 ? [lo, hi] : [0.2, 0.85];
  }
  // the finer level of detail a type now wants (placescene's choice), fetched once the view rests
  let lodTimer = null, frames = [], last = 0;
  function onFrame(st) {
    const now = performance.now(); frames.push(now); while (frames.length && now - frames[0] > 1000) frames.shift();
    if (now - last > 250) {
      last = now;
      const lods = Object.entries(st.lods).filter(([k]) => sc.types.some(t => t.key === k)).map(([k, v]) => `${k} ${(sc.types.find(t => t.key === k).lods[v] || {}).grid || ''}`).join(' · ');
      hud.textContent = `${(st.triangles / 1e6).toFixed(1)} M triangles · ${st.ms.toFixed(1)} ms · grid ${lods}${viewer.software ? ' · software renderer' : ''}`;
    }
    clearTimeout(lodTimer);
    lodTimer = setTimeout(() => { const w = scene.wanted(); for (const t of sc.types) if (w[t.key] >= 0) fetchMesh(t, w[t.key]); }, 300);
  }
  function camera() { const v = viewer.state; return G.viewToJson({q: v.q, dist: v.dist, pan: v.pan, ctr: v.ctr}); }
  function camOf(o) {                             // at_a: [x, y, z] Å in the tomogram's frame as the centre of the view
    const c = G.jsonToView(o), u = sc.units.find(x => x.name === S.unit);
    if (o && o.at_a && u && viewer.head) c.ctr = G.aToBox(o.at_a, viewer.head, u);
    return c;
  }
  function applyCamera(o) { const c = camOf(o), v = viewer.state; v.q = c.q; v.dist = c.dist; v.pan = c.pan; v.ctr = c.ctr; viewer.redraw(); }
  // ------------------------------------------------------------------ picking
  let down = null;
  canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const p = scene.pick(e.clientX, e.clientY);
    if (!p) { info.style.display = 'none'; scene.highlight(null); return; }
    const g = segs.find(x => x.key === p.type);
    if (g) { scene.highlight(null); info.innerHTML = `<b>${esc(g.label)}</b><br>segmentation in ${esc(S.unit)}`; info.style.display = 'block'; return; }
    const t = sc.types.find(x => x.key === p.type), d = S.insts.types[p.type], i = p.index;
    scene.highlight(p.id);
    const R = G.quatToMat(d.q.slice(4 * i, 4 * i + 4));
    info.innerHTML = `<b>${esc(t.label)}</b><br>particle ${esc(d.uid[i])}<br>at ${[0, 1, 2].map(k => Math.round(d.xyz[3 * i + k])).join(', ')} Å` +
      `${d.score && d.score[i] != null ? `<br>score ${num(d.score[i], 4)}` : ''}${d.cls && d.cls[i] ? `<br>class ${d.cls[i]}` : ''}${d.half && d.half[i] ? `<br>half ${d.half[i]}` : ''}` +
      `<br>map z axis (${[R[2], R[5], R[8]].map(v => v.toFixed(2)).join(', ')})`;
    info.style.display = 'block';
  });
  // ------------------------------------------------------------------ save, image, movie
  const msgEl = $('.msg'), msg = s => { msgEl.textContent = s; };
  const edits = () => (shared && fromViewer(), {job, levels: S.levels, colors: S.colors, opacity: S.opacity, camera: camera(), look: L, hidden: [...S.hidden], color_by: S.colorBy, tomogram: S.unit, by_label: S.byLabel});
  on('.save', 'click', async () => {
    msg('Saving…');
    try { const r = await (ctx.api ? ctx.api('/api/project/placemol/save', edits()) : fetch(wp('/api/project/placemol/save'), {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(edits())}).then(x => x.json()));
      msg(r.reexported ? 'Saved; the exports were made again with these levels, colours and opacities.' : 'Saved.'); }
    catch (e) { msg('Not saved: ' + e.message); }
  });
  const download = (url, name) => { const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); };
  // ray tracing on (and possible here): the image is the traced frame (viewer.snapshotAsync: the samples set, then the PNG)
  const tracing = () => viewer.graphics.raytrace === 'progressive' && !!viewer.raytrace && !viewer.raytrace.reason;
  async function still(o = {}) {
    let url;
    if (!tracing()) url = viewer.snapshot(o);
    else {
      await settle(60000);                          // (every surface the tracer wants in: one arriving later restarts it)
      url = await viewer.snapshotAsync(Object.assign({}, o, {onProgress: o.onProgress}));
    }
    // the colour scale of a score / depth / membrane colouring (o.colourScale false, or Include colour scale off: none)
    const CS = window.CelerisColourScale, items = scaleItems();
    if (CS && items.length && o.colourScale !== false && (o.colourScale || CS.enabled()))
      url = (await CS.compose(url, items.map(CS.item), {background: o.background || 'shown', bg: o.background === 'white' ? '#ffffff' : viewer.background,
        bgBottom: (o.background || 'shown') === 'shown' && viewer.graphics ? viewer.graphics.bgGradient || null : null})).url;
    return url;
  }
  // placescene.js's local-resolution ramp (red fine .. blue coarse; its RAMP), on 0..1 of a mesh's own lr_range
  const LR = [[0.87, 0.18, 0.15], [0.98, 0.78, 0.25], [0.55, 0.85, 0.45], [0.25, 0.55, 0.95]];
  const lrColour = t => { t = Math.max(0, Math.min(1, t));
    const [i, f] = t < 0.33 ? [0, t / 0.33] : t < 0.66 ? [1, (t - 0.33) / 0.33] : [2, (t - 0.66) / 0.34];
    return LR[i].map((x, c) => Math.round(255 * (x + (LR[i + 1][c] - x) * f))); };
  // the scales of the colouring shown: score / depth / membrane (S.scale), or local resolution - one per type shown with
  // one, its range (each map its own; one for all its levels of detail, placemol.py)
  function scaleItems() {
    if (S.colorBy !== 'localres') return S.scale ? [S.scale] : [];
    const out = [], ST = scene && scene.state;
    for (const t of sc.types) {
      const T = ST && ST.types.get(t.key);
      if (!T || S.hidden.has(t.key) || T.visible === false || !(T.opacity > 0) || !T.n) continue;   // (as the renderer skips them)
      const M = T.meshes || [], m = (T.want >= 0 && M[T.want] && M[T.want].lr) ? M[T.want] : M.find(x => x && x.lr);
      if (m) out.push({title: 'Local resolution', unit: 'Å', name: t.label, range: [m.lr[0], m.lr[1]], decimals: 1, colourAt: lrColour});
    }
    return out;
  }
  on('.png', 'click', async e => {
    const b = e.currentTarget; b.disabled = true;
    try { const url = await still({scale: 2, background: 'shown', onProgress: p => msg(`Ray tracing ${p.samples} / ${p.target} samples…`)});
          download(url, `${job}_${S.unit}.png`); msg(tracing() ? 'Image saved (ray traced).' : ''); }
    catch (err) { msg('Image not saved: ' + (err.message || err)); }
    finally { b.disabled = false; }
  });
  on('.mov', 'click', async e => {
    const b = e.currentTarget; b.disabled = true;
    try {
      if (tracing() && !viewer.software && typeof VideoEncoder === 'function' && window.CelerisV3Geom) {
        const blob = await tracedMovie(6, 30, p => msg(`Ray tracing frame ${p.frame} of ${p.frames}…`));
        download(URL.createObjectURL(blob), `${job}_${S.unit}.webm`); msg('Movie saved (ray traced, ' + MOVIE_SAMPLES + ' samples a frame).'); return;
      }
      if (!canvas.captureStream || !window.MediaRecorder) { msg('This browser cannot record the canvas.'); return; }
      msg(tracing() ? 'Recording a turn with the interactive renderer (ray-traced movies need WebCodecs and a GPU)…' : 'Recording a turn…');
      const blob = await turnMovie(6);
      download(URL.createObjectURL(blob), `${job}_${S.unit}.webm`); msg('Movie saved.');
    } catch (err) { msg('Movie not saved: ' + (err.message || err)); }
    finally { b.disabled = false; }
  });
  // a turn ray traced frame by frame (MOVIE_SAMPLES each, at most the setting), encoded by WebCodecs (VP8) into a WebM
  // (v3geom.webm, as the 3D inspector's videos): the movie's own time, however long a frame takes
  const MOVIE_SAMPLES = 32;
  async function tracedMovie(seconds, fps, progress) {
    await settle(60000);
    const r = canvas.getBoundingClientRect(), W = 2 * Math.round(r.width / 2), H = 2 * Math.round(r.height / 2), n = Math.round(seconds * fps);
    const out = document.createElement('canvas'); out.width = W; out.height = H; const ctx2 = out.getContext('2d');
    const chunks = []; let err = null;
    const cfg = {codec: 'vp8', width: W, height: H, bitrate: Math.round(Math.min(40e6, W * H * fps * 0.15)), framerate: fps};
    if (!(await VideoEncoder.isConfigSupported(cfg)).supported) throw new Error('VP8 encoding is not supported here');
    const enc = new VideoEncoder({output: c => { const d = new Uint8Array(c.byteLength); c.copyTo(d); chunks.push({data: d, key: c.type === 'key', ts: c.timestamp / 1000}); },
                                 error: x => { err = x; }});
    enc.configure(cfg);
    const v = viewer.state, q0 = v.q.slice(), spp = Math.min(MOVIE_SAMPLES, viewer.graphics.rtSamples);
    try {
      for (let i = 0; i < n && !err; i++) {
        v.q = G.qmul(q0, G.qaxis([0, 0, 1], 2 * Math.PI * i / n));
        await viewer.snapshotAsync({samples: spp, capture: cv => ctx2.drawImage(cv, 0, 0, W, H)});
        const f = new VideoFrame(out, {timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps)});
        enc.encode(f, {keyFrame: i % (2 * fps) === 0}); f.close();
        while (enc.encodeQueueSize > 4) await new Promise(res => setTimeout(res, 5));
        progress({frame: i + 1, frames: n});
      }
      await enc.flush();
      if (err) throw err;
      return new Blob([window.CelerisV3Geom.webm(chunks, {width: W, height: H, codec: 'vp8', fps})], {type: 'video/webm'});
    } finally { try { if (enc.state !== 'closed') enc.close(); } catch (x) { /* closed */ } v.q = q0; viewer.redraw(); }
  }
  async function turnMovie(seconds, fps = 30) {
    const rec = new MediaRecorder(canvas.captureStream(fps), {mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm', videoBitsPerSecond: 8e6});
    const parts = []; rec.ondataavailable = e => e.data.size && parts.push(e.data);
    const done = new Promise(r => { rec.onstop = r; });
    const q0 = viewer.state.q.slice(), t0 = performance.now(); rec.start();
    await new Promise(res => { const step = () => { const u = (performance.now() - t0) / (seconds * 1000);
      viewer.state.q = G.qmul(q0, G.qaxis([0, 0, 1], 2 * Math.PI * Math.min(u, 1))); viewer.redraw();
      if (u < 1) requestAnimationFrame(step); else res(); }; requestAnimationFrame(step); });
    rec.stop(); await done; viewer.state.q = q0; viewer.redraw();
    return new Blob(parts, {type: 'video/webm'});
  }
  // ------------------------------------------------------------------ the scripting surface (render.py, placemol.render)
  if (ctx.unit && sc.units.some(u => u.name === ctx.unit)) S.unit = ctx.unit;
  const ready = (async () => { await loadUnit(S.unit); if (!ed.camera) applyCamera({axis: 'tilted', zoom: spa ? 1.5 : 1}); })();
  const settle = async (ms = 2500) => {           // the meshes the view wants are in
    const t0 = performance.now();
    for (;;) { viewer.redraw(); await new Promise(r => setTimeout(r, 120));
      const w = scene.wanted(); sc.types.forEach(t => { if (w[t.key] >= 0) fetchMesh(t, w[t.key]); });
      if ((!S.pending.size && performance.now() - t0 > 300) || performance.now() - t0 > ms) break; }
  };
  const api = {ready, scene: sc, viewer, placeScene: scene, camera, settle,
    async setCamera(o) { applyCamera(o); await settle(); },
    async setLook(o) {
      o = Object.assign({}, o || {}); const img = o.image; delete o.image;
      Object.assign(L, o); if (shared) applyLook(o); if (o.color_by) { S.colorBy = o.color_by; recolour(); } setLook(); sync();
      if (spa && img !== undefined && (img === 'residual' ? 'residual' : '') !== S.view) { S.view = img === 'residual' ? 'residual' : ''; $('.view').value = S.view; await reloadImage(); }
      await settle(); },
    async setUnit(n) { if (n !== S.unit) { await loadUnit(n); if (!ed.camera) applyCamera({axis: 'tilted', zoom: spa ? 1.5 : 1}); } await settle(); },
    state() { return {unit: S.unit, camera: camera(), look: Object.assign({}, L), levels: Object.assign({}, S.levels), opacity: Object.assign({}, S.opacity), hidden: [...S.hidden], color_by: S.colorBy}; },
    setOpacity(k, v) { const o = sc.types.find(x => x.key === k) || segs.find(x => x.key === k); if (o) setOpacity(o, v); },
    async setLevel(k, v) { const t = sc.types.find(x => x.key === k); if (t) setLevel(t, v); await settle(); },
    setVisible(k, on) { if (on) S.hidden.delete(k); else S.hidden.add(k); scene.setVisible(k, on); },
    async snapshot(o = {}) { await settle(); return still({scale: o.scale || 1, background: o.background || 'shown', colourScale: o.colourScale ?? true}); },
    // PNG data URLs of frames start .. start + count - 1 of n along keyframes (placegeom.cameraAt; linear: constant speed)
    async frames(keys, n, o = {}) {
      const ks = keys.map((k, i) => Object.assign(camOf(k), {t: k.t ?? i / Math.max(keys.length - 1, 1)})), out = [];
      const a = o.start || 0, b = Math.min(n, a + (o.count || n));
      for (let i = a; i < b; i++) { const c = G.cameraAt(ks, n === 1 ? 0 : i / (o.loop ? n : n - 1), !o.linear), v = viewer.state;
        v.q = c.q; v.dist = c.dist; v.pan = c.pan; v.ctr = c.ctr;
        if ((i - a) % 10 === 0) await settle(800); else viewer.redraw();
        out.push(tracing() ? await viewer.snapshotAsync({scale: o.scale || 1, background: o.background || 'shown'}) : viewer.snapshot({scale: o.scale || 1, background: o.background || 'shown'})); }
      return out;
    },
    timing(n = 20) { return viewer.timing(n); }, stats: () => scene.stats, software: viewer.software, turnMovie, tracedMovie,
    traceStats: () => scene.tracer.stats, raytrace: () => viewer.raytrace};
  window.celerisScene = api;
  try { await ready; } catch (e) { /* shown in the view */ }
  return api;
}
window.CelerisPlaceMol = {mount};
})();
