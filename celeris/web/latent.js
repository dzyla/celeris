// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The volume explorer (latent.py, latent_api.py; arithmetic in latentgeom.js): a heterogeneity job's particles as a
// scatter of their latent coordinates beside the 3D map at the point under the pointer, recomputed as it moves.
// Modes3D / ModeMaps (linear): mean + modes are uploaded once (/api/project/latent/basis) and combined in the
// raymarcher's shader (volume.js setMulti lin), so moving costs one frame; a model the browser cannot evaluate
// (info.browser false) gets its map from /api/project/latent/volume, debounced.
//   Explore: the pointer sets the two plotted coordinates (click pins / unpins); sliders set every coordinate.
//   Path: click points (or drag) to draw a path, then play / scrub it, save it as a volume series (ModeMaps path).
//   Lasso / Box: choose particles -> a Select job (and a Reconstruct of them at their poses).
// Each mode's half-set reproducibility (|cc|) is shown beside its slider; a mode that does not reproduce is marked as noise.
//   CelerisLatent.wants(job), CelerisLatent.mount(st, {job, api, withProject, open, mapPage, classMaps, alive})
(function () {
'use strict';
const G = () => window.CelerisLatentGeom;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f2 = v => typeof v === 'number' && Number.isFinite(v) ? (Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(1)) : '–';
const STYLE = `
.lx { display: grid; gap: 8px; min-width: 0; }
.lx-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; font-size: 12.5px; }
.lx-bar label { display: inline-flex; align-items: center; gap: 5px; color: var(--ink2); }
.lx-bar select { max-width: 11rem; }
.lx-bar .grow { flex: 1; }
.lx-main { display: grid; gap: 10px; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) clamp(16.5rem, 21cqi, 23rem);
  height: max(400px, calc(var(--hero-h, 700px) - 56px)); min-height: 0; }
.lx-pane { position: relative; min-width: 0; min-height: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.lx-pane canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.lx-pane.plot canvas { cursor: crosshair; touch-action: none; }
.lx-pane.v3 canvas { cursor: grab; }
.lx-pane.lx-busy::before { content: "Loading the mean and the modes…"; position: absolute; inset: 0; display: grid; place-items: center; z-index: 1; color: var(--ink2); font-size: 13px; }
.lx-hud { position: absolute; left: 8px; bottom: 6px; right: 8px; font-size: 11.5px; color: #cfd5de; pointer-events: none; text-shadow: 0 1px 2px #000; font-variant-numeric: tabular-nums; }
.lx-cap { position: absolute; left: 8px; top: 6px; right: 8px; font-size: 11.5px; color: var(--ink2); pointer-events: none; display: flex; gap: 8px; }
.lx-cap .lxk { margin-left: auto; text-align: right; }
.lx-side { display: flex; flex-direction: column; gap: 6px; min-height: 0; overflow-y: auto; }
.lx-card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; font-size: 12.5px; }
.lx-card h3 { font-size: 12.5px; margin: 0 0 6px; display: flex; align-items: baseline; gap: 6px; }
.lx-card h3 .muted { font-weight: 400; font-size: 11.5px; }
.lx-mode { display: grid; grid-template-columns: 4.2rem minmax(0, 1fr) 2.8rem; align-items: center; gap: 0 6px; margin: 2px 0; }
.lx-mode .nm { font-weight: 600; font-size: 12px; }
.lx-mode input[type=range] { width: 100%; margin: 0; }
.lx-mode .vv { text-align: right; font-variant-numeric: tabular-nums; font-size: 12px; }
.lx-mode .rep { grid-column: 1 / -1; font-size: 11px; color: var(--ink3); margin-top: -2px; }
.lx-mode .rep b { font-weight: 600; }
.lx-mode.noise .nm { color: var(--serious); }
.lx-mode.noise .rep b { color: var(--serious); }
.lx-mode.good .rep b { color: var(--good); }
.lx-mode.noise input[type=range] { opacity: .7; }
.lx-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 5px; }
.lx-row .grow { flex: 1; }
.lx-lv { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 6px; align-items: center; }
.lx-lv input[type=range] { width: 100%; }
.lx-note { font-size: 11.5px; color: var(--ink3); line-height: 1.4; margin-top: 4px; }
.lx-warn { font-size: 12px; border-left: 3px solid var(--serious); background: var(--well); padding: 4px 8px; border-radius: 0 6px 6px 0; margin: 0 0 6px; }
.lx-cls { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.lx-cls td, .lx-cls th { padding: 2px 4px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
.lx-cls th { color: var(--ink3); font-weight: 500; }
.lx-cls td:first-child, .lx-cls th:first-child { text-align: left; }
.lx-cls tr[data-k] { cursor: pointer; } .lx-cls tr[data-k]:hover td { background: var(--well); }
.lx-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
.lx-legend { display: flex; flex-wrap: wrap; gap: 3px 10px; font-size: 11.5px; color: var(--ink2); }
.lx-ramp { height: 7px; border-radius: 3px; flex: 1; min-width: 4rem; }
.lx-back { margin-bottom: 8px; }
.lx-below { display: grid; gap: 10px; margin-top: 10px; grid-template-columns: repeat(auto-fill, minmax(min(100%, 22rem), 1fr)); align-items: start; }
.lx-below:empty { display: none; }
@container jp (max-width: 62rem) {
  .lx-main { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); height: auto; }
  .lx-main > .lx-pane { height: max(320px, calc(var(--hero-h, 700px) * .55)); }
  .lx-side { grid-column: 1 / -1; overflow: visible; }
}
@container jp (max-width: 36rem) { .lx-main { grid-template-columns: 1fr; } }
`;

// the job types whose finished page is the explorer (latent.PROVIDERS on the server); a job of another type opts in
// with its summary key latent_space: true
const TYPES = ['Modes3D', 'ModeMaps'];
function wants(j) {
  if (!j || j.status !== 'finished') return false;
  const s = j.summary || {};
  if (s.latent_space === true) return true;
  if (!TYPES.includes(j.type)) return false;
  if (j.type === 'Modes3D') return Array.isArray(s.modes) && s.modes.length > 0;
  return true;
}

async function mount(st, o) {
  if (!document.getElementById('lx-style')) {
    const s = document.createElement('style'); s.id = 'lx-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, GG = G();
  st.className = 'stage';
  st.innerHTML = window.skeleton ? skeleton('Loading the particles\' coordinates') : '<div class="launch">loading the particles\' coordinates…</div>';
  let d;
  try { d = await o.api('/api/project/latent?job=' + encodeURIComponent(j.name)); }
  catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  let root = null;                              // the explorer's own element: gone when the stage shows something else
  const alive = () => (!o.alive || o.alive()) && (root ? root.isConnected : document.contains(st));
  if (!alive()) return;
  const K = d.axes.length, N = d.n;
  const cols = {};
  for (const c of d.columns) cols[c.key] = GG.decode(d.points[c.key]);
  const colInfo = Object.fromEntries(d.columns.map(c => [c.key, c]));
  const axes = d.axes;
  const isNoise = a => a.reproducible === false;
  const noneRep = axes.length && axes.every(a => a.reproducible === false);
  const kindMM = (d.mode_maps || {}).kind;
  const classes = d.classes || null;
  // state
  const S = {ax: axes[0].key, ay: (axes[1] || axes[0]).key, color: kindMM === 'clusters' || kindMM === 'bins' ? 'cls' : 'density',
             tool: 'explore', pinned: false, z: Array(K).fill(0), level: null, follow: false, colorChange: true,
             path: Array.isArray(d.path) ? d.path.map(p => p.slice(0, K)) : [], t: 0, playing: false, sel: null, selRows: 0,
             view: null, drawing: null, extra: {}, size: 160};
  try { S.follow = localStorage.getItem('celeris-lx-follow') === '1'; S.colorChange = localStorage.getItem('celeris-lx-change') !== '0';
        const z = localStorage.getItem('celeris-lx-size'); if (['96', '128', '160', '200'].includes(z)) S.size = +z; } catch (e) {}
  const axisOpts = sel => axes.map(a => `<option value="${a.key}" ${a.key === sel ? 'selected' : ''}>${esc(a.label)}${isNoise(a) ? ' (noise)' : ''}</option>`).join('');
  const colourOpts = () => [['density', 'particle density'], ...d.columns.map(c => [c.key, c.label]),
    ...(d.values || []).map(v => ['v:' + v.key, v.label])].map(([k, l]) => `<option value="${esc(k)}" ${k === S.color ? 'selected' : ''}>${esc(l)}</option>`).join('');
  const modeRow = (a, k) => {
    const cc = a.half_cc, r = a.range || [-3, 3], lo = Math.min(r[0], -0.5), hi = Math.max(r[1], 0.5);
    const tag = cc == null ? 'halves not checked' : `half sets agree <b>${(+cc).toFixed(2)}</b> · ${a.reproducible ? '<b>reproducible</b>' : '<b>noise</b>'}`;
    return `<div class="lx-mode ${a.reproducible === false ? 'noise' : a.reproducible ? 'good' : ''}" title="${esc(a.label)}${a.reproducible === false ? ' does not reproduce between the half sets (|cc| < 0.5): noise rather than structure' : ''}; sd ${a.sd_rel != null ? (100 * a.sd_rel).toFixed(1) + ' % of |mean|' : '–'}${a.display_res_a ? `, shown at ${(+a.display_res_a).toFixed(1)} Å` : ''}">
      <span class="nm">${esc(a.label)}</span><input type="range" data-k="${k}" min="${lo.toFixed(3)}" max="${hi.toFixed(3)}" step="${((hi - lo) / 400).toPrecision(2)}" value="0" aria-label="${esc(a.label)} coordinate"><span class="vv" data-v="${k}">0.00</span>
      <span class="rep">${tag}${a.sd_rel != null ? ` · sd ${(100 * a.sd_rel).toFixed(1)} %` : ''}${window.CelerisModeCheck ? CelerisModeCheck.flag(a) : ''}</span></div>`;
  };
  const clsTable = classes && classes.length ? `<div class="lx-card"><h3>${kindMM === 'bins' ? 'Bins' : 'Clusters'} <span class="muted" title="click a row: the map at its centre">click: its centre</span></h3>
      <table class="lx-cls"><thead><tr><th>${kindMM === 'bins' ? 'Bin' : 'Cluster'}</th><th>Particles</th><th>Share</th><th title="corrected masked FSC 0.143 of its reconstruction">Res.</th></tr></thead><tbody>
      ${classes.map(c => `<tr data-k="${c.cls}" tabindex="0"><td><span class="lx-dot" style="background:rgb(${GG.catColor(c.cls - 1).join(',')})"></span>${c.cls}</td><td>${(c.particles ?? 0).toLocaleString()}</td><td>${c.share != null ? (100 * c.share).toFixed(1) + '%' : '–'}</td><td>${c.resolution_a ? (+c.resolution_a).toFixed(2) + ' Å' : '–'}</td></tr>`).join('')}</tbody></table></div>` : '';
  // the explorer fits the window (data-fit: the plot, the map and the controls); results to read - the clusters, models
  // along a motion, the artefact check - are cards below it (in the side column they pushed the controls out of view)
  st.innerHTML = `<div class="lxwrap"><div class="lx" data-fit>
    <div class="lx-bar">
      <label>x <select id="lxax" aria-label="x axis">${axisOpts(S.ax)}</select></label>
      <label>y <select id="lxay" aria-label="y axis">${axisOpts(S.ay)}</select></label>
      <label>Colour <select id="lxcol" aria-label="colour the particles by">${colourOpts()}</select></label>
      <span class="seg" role="radiogroup" aria-label="what the pointer does on the plot">${[['explore', 'Explore', 'the map follows the pointer; click pins the point (click again to follow)'],
        ['path', 'Path', 'click points to draw a path through the coordinates (or drag); then play it and save it as a volume series'],
        ['lasso', 'Lasso', 'draw round particles to choose them (shift: add to the choice)'], ['box', 'Box', 'drag a box round particles to choose them (shift: add)']].map(([k, l, t]) =>
        `<button type="button" role="radio" data-tool="${k}" title="${t}">${l}</button>`).join('')}</span>
      <span class="grow"></span>
      ${classes && classes.some(c => c.map) ? `<button type="button" class="quiet" id="lxcm" title="the ${kindMM === 'bins' ? 'bins' : 'clusters'}' own reconstructions together in the 3D viewer">${kindMM === 'bins' ? 'Bin' : 'Cluster'} maps in 3D</button>` : ''}
      ${o.mapPage ? `<button type="button" class="quiet" id="lxmaps" title="the job's map files (mean, modes, series) in the ordinary map viewer, with its figures">Map files</button>` : ''}
    </div>
    <div class="lx-main">
      <div class="lx-pane plot"><canvas id="lxs" aria-label="particles by their coordinates"></canvas><div class="lx-cap"><span id="lxcap"></span><span class="lxk" id="lxleg"></span></div><div class="lx-hud" id="lxtip"></div></div>
      <div class="lx-pane v3"><canvas id="lxv" aria-label="the map at the chosen point"></canvas><div class="lx-hud" id="lxhud"></div></div>
      <aside class="lx-side" aria-label="explorer controls">
        ${noneRep ? `<div class="lx-warn">No mode reproduces between the half sets: what moves here is noise.</div>` : ''}
        <div class="lx-card"><h3>Where you are <span class="muted">z in standard deviations</span></h3>
          ${axes.map(modeRow).join('')}
          ${d.browser_modes < K ? `<div class="lx-note">The browser combines the first ${d.browser_modes} modes; later ones are set to 0 in the live map.</div>` : ''}
          <div class="lx-row"><button type="button" id="lxzero" title="every coordinate 0: the mean map">Reset to mean</button><span class="grow"></span><span class="muted" id="lxpin"></span></div></div>
        <div class="lx-card"><h3>Map</h3>
          <div class="lx-lv"><span class="muted">Level</span><input type="range" id="lxlv" min="0" max="1000" aria-label="contour level"><b id="lxlvv"></b></div>
          <div class="lx-row"><span class="seg" role="radiogroup" aria-label="contour level as the map changes"><button type="button" role="radio" data-lvm="fixed" title="one density level for every point: a domain that loses density shrinks">Fixed</button><button type="button" role="radio" data-lvm="follow" title="the level that encloses the same volume as the mean at this level">Same volume</button></span>
            <label class="tog" style="margin:0" title="colour the surface by how the density changed from the mean: warm = more, blue = less"><input type="checkbox" id="lxchg"> By change</label></div>
          <div class="lx-row"><label class="muted">Detail <select id="lxsz" aria-label="voxels across the shown cube">${[96, 128, 160, 200].map(v => `<option ${v === S.size ? 'selected' : ''}>${v}</option>`).join('')}</select></label>
            <button type="button" class="quiet" id="lxfull" title="this point's map at full size as an MRC file">MRC of this map</button></div></div>
        <div class="lx-card" id="lxact"></div>
      </aside>
    </div></div>
    <div class="lx-below" data-below-ok>${clsTable}<div class="lx-card" id="lxmm"></div>
      ${window.CelerisModeCheck && d.artefact_check ? '<div class="lx-card" id="lxchk"></div>' : ''}</div></div>`;
  root = st.querySelector(".lxwrap");
  const $ = s => root.querySelector(s);
  // the artefact check (web/modecheck.js): a card in the side panel, a flag on each mode's row once it is known
  if (window.CelerisModeCheck && d.artefact_check) CelerisModeCheck.side($('#lxchk'), {job: {name: d.artefact_check.job}, api: o.api, alive: o.alive,
    onRows: rows => rows.forEach(r => { const k = axes.findIndex(a => a.key === r.name.replace(' ', '_'));
      if (k < 0 || axes[k].artefact) return; axes[k].artefact = r;
      const rep = root.querySelector(`.lx-mode input[data-k="${k}"]`)?.closest('.lx-mode')?.querySelector('.rep');
      if (rep) rep.insertAdjacentHTML('beforeend', CelerisModeCheck.flag(axes[k])); })});
  // model along a motion (modelmorph.py, web/morphview.js): the ModelMorph jobs on these frames, and a fit along the path
  const ownFrames = kindMM === 'path' || kindMM === 'series' || kindMM === 'bins';
  const mmCard = async () => {
    const el = $('#lxmm'); if (!el) return;
    let m;
    try { m = await o.api('/api/project/latent/morph?job=' + encodeURIComponent(j.name)); } catch (e) { el.remove(); return; }
    if (!root.isConnected) return;
    if (m.supported === false) { el.remove(); return; }    // (Manifold3D: no ModelMorph on its path's frames)
    const rows = m.morphs.map(r => `<tr data-j="${esc(r.job)}" tabindex="0" title="${esc(r.job)}: open its page (the model played along the frames)"><td>${esc(r.job.slice(0, 3))}</td><td>${esc(r.status)}</td>
      <td>${r.max_displacement_a != null ? (+r.max_displacement_a).toFixed(1) + ' Å' : '–'}</td><td>${r.cc_mask_median != null ? (+r.cc_mask_median).toFixed(2) : '–'}</td></tr>`).join('');
    let open = false; try { open = localStorage.getItem('celeris-lx-morph') === '1'; } catch (e) {}
    el.innerHTML = `<details id="lxmmd" ${open ? 'open' : ''}><summary><h3 style="display:inline">Model along a motion</h3> <span class="muted">${m.morphs.length ? `${m.morphs.length} job${m.morphs.length > 1 ? 's' : ''}` : 'your atomic model, frame by frame'}</span></summary>
      ${rows ? `<table class="lx-cls"><thead><tr><th>Job</th><th>Status</th><th title="largest residue displacement from the first frame">Moved</th><th title="median CC_mask over the frames">CC</th></tr></thead><tbody>${rows}</tbody></table>` : ''}
      <div class="lx-row"><label class="muted" style="flex:1;min-width:0;display:flex;align-items:center;gap:6px">Model <select id="lxmmm" style="flex:1;min-width:0;max-width:100%" aria-label="the fitted model">${m.models.map(x => `<option value="${esc(x.job)}">${esc(x.job)}</option>`).join('')}<option value="">PDB id / file…</option></select></label></div>
      <div class="lx-row" id="lxmmfr" ${m.models.length ? 'hidden' : ''}><input type="text" id="lxmmp" placeholder="PDB id or a model file in the project, placed in the consensus map" style="flex:1" aria-label="PDB id or model file"></div>
      <div class="lx-row"><button type="button" class="go" id="lxmmgo" title="${ownFrames ? 'a ModelMorph job on these frames' : 'a ModeMaps path through the drawn points and a ModelMorph job on its frames'}">Fit the model along this path</button></div>
      <div class="lx-note" id="lxmmn">${ownFrames ? 'Uses this job\'s frames.' : 'Draw a path (Path, then click points); 12 frames are made along it.'}</div></details>`;
    $('#lxmmd').ontoggle = e => { try { localStorage.setItem('celeris-lx-morph', e.target.open ? '1' : '0'); } catch (x) {} };
    el.querySelectorAll('tr[data-j]').forEach(tr => tr.onclick = () => { if (o.open) o.open(tr.dataset.j); });
    $('#lxmmm').onchange = e => { $('#lxmmfr').hidden = !!e.target.value; };
    $('#lxmmgo').onclick = async () => {
      const b = $('#lxmmgo'); b.disabled = true;
      try {
        const r = await o.api('/api/project/latent/morph', {job: j.name, points: !ownFrames && S.path.length >= 2 ? S.path : null, n_frames: 12,
                                                            model_job: $('#lxmmm').value || null, model: $('#lxmmm').value ? '' : $('#lxmmp').value});
        $('#lxmmn').innerHTML = `Queued <a href="#${esc(r.job.slice(0, 3))}" data-j="${esc(r.job)}">${esc(r.job)}</a> on ${esc(r.frames)}.`;
        $('#lxmmn').querySelectorAll('a[data-j]').forEach(a => a.onclick = ev => { if (o.open) { ev.preventDefault(); o.open(a.dataset.j); } });
      } catch (e) { $('#lxmmn').textContent = e.message; b.disabled = false; }
    };
  };
  mmCard();
  // ---------------------------------------------------------------------------------------------- the 3D view
  let viewer = null, head = null, chans = null, sampleIdx = null, meanCount = 0, R = 1, lvlo = 0, lvhi = 1;
  const hud = $('#lxhud');
  try {
    viewer = CelerisVolume.create($('#lxv'), {bg: '#000000'});
    if (o.own) o.own(viewer);                    // the page disposes it when it draws another job
    const pref = (k, dflt) => { try { return localStorage.getItem('celeris-v3-' + k) ?? dflt; } catch (e) { return dflt; } };
    // the map pages' look: v3tools.js keeps it as celeris-v3-appearance (its scene); the single keys are what older pages wrote
    let scene = null; try { scene = JSON.parse(pref('appearance', 'null'))?.scene || null; } catch (e) { scene = null; }
    const sty = scene?.style || pref('style', 'default'); if (CelerisVolume.STYLES[sty] && !CelerisVolume.STYLES[sty].needs) viewer.setStyle(sty);
    viewer.setLighting(scene?.light || pref('light', 'simple'));
    viewer.setOutlines(scene ? !!scene.outline : pref('outline', '0') === '1');
    viewer.setColors(scene?.colors ? {base: scene.colors.base || '', bg: scene.colors.bg || ''} : {base: pref('base', ''), bg: pref('bg', '')});
    window.__lx = {frames: 0, moves: 0, viewer};
    viewer.onFrame = () => { window.__lx.frames++; };
  } catch (e) { hud.textContent = e.message; }
  const lvToSlider = L => Math.round(1000 * (L - lvlo) / Math.max(lvhi - lvlo, 1e-30));
  const sliderToLv = v => lvlo + (lvhi - lvlo) * v / 1000;
  let curLevel = null;
  const levelNow = () => {
    if (!S.follow || !chans) return S.level;
    return GG.levelFor(GG.mapValues(chans, sampleIdx, head, S.z), meanCount);
  };
  const applyMap = () => {
    if (!viewer) return;
    if (d.browser === false) return serverMap();   // nonlinear: no basis (head stays null), the map from the server
    if (!head) return;
    if (NL) {                                   // nonlinear: the decoder runs here, one GPU pass bakes map(z)
      const t0 = performance.now();
      const dec = GG.nlDecode(head, NL.T, S.z);
      viewer.setNonlinear(Object.assign(GG.nlWeights(head, dec.coef), {u: dec.u}));
      window.__lx.bakeMs = performance.now() - t0;
      curLevel = S.level;
      $('#lxlvv').textContent = +curLevel.toPrecision(3);
      hud.textContent = `z = (${S.z.map(v => v.toFixed(2)).join(', ')})`;
      return;
    }
    const zz = S.z.slice(0, head.modes);
    curLevel = levelNow();
    const w = GG.weights(head, zz, curLevel);
    viewer.setMulti({lin: Object.assign(w, {color: S.colorChange ? 1 : 0})});
    $('#lxlvv').textContent = (+curLevel.toPrecision(3)) + (S.follow ? '' : '');
    hud.textContent = `z = (${S.z.map(v => v.toFixed(2)).join(', ')})` + (S.follow ? ` · level ${(+curLevel.toPrecision(3))} (same volume)` : '');
  };
  let srvT = 0, srvGen = 0, srvRange = null, srvBusy = false, NL = null;
  const serverMap = () => {                    // a model the browser cannot evaluate: its map from the server, debounced
    clearTimeout(srvT); srvBusy = true;          // path playback waits until this map is drawn
    srvT = setTimeout(async () => {
      const gen = ++srvGen;
      let h;
      try { h = await viewer.load(o.withProject(`/api/project/latent/volume?job=${encodeURIComponent(j.name)}&z=${S.z.map(v => v.toFixed(3)).join(',')}&size=${S.size}`)); }
      catch (e) { if (gen === srvGen) { hud.textContent = e.message; srvBusy = false; } return; }
      if (gen === srvGen) srvBusy = false;
      if (gen !== srvGen || !alive()) return;
      if (srvRange == null) {                  // the slider's range from the first map (the mean's z = 0), kept after
        const R0 = h.max - h.min; lvlo = Math.max(h.min, 0) + 0.02 * R0; lvhi = h.max; srvRange = 1;
        if (S.level == null) S.level = h.level;
      }
      curLevel = S.follow ? h.level : S.level;   // same volume: each map at its own clean level (gallery's)
      viewer.setLevel(curLevel);
      $('#lxlv').value = lvToSlider(curLevel);
      $('#lxlvv').textContent = +curLevel.toPrecision(3);
      hud.textContent = `z = (${S.z.map(v => v.toFixed(2)).join(', ')})` + (S.follow ? ` · level ${+curLevel.toPrecision(3)} (this map's own)` : '');
    }, 250);
  };
  const loadBasis = async () => {
    if (!viewer) return;
    if (d.browser === false) { hud.textContent = 'the map comes from the server'; serverMap(); return; }
    hud.textContent = '';
    const pane = $('#lxv') && $('#lxv').closest('.lx-pane'), busy = on => { if (pane) { pane.classList.toggle('skel', on); pane.classList.toggle('lx-busy', on); } };
    busy(true);                                  // the skeleton's shimmer and a centred note while the maps come (project.html "skeleton")
    let ab;
    try {
      const r = await fetch(o.withProject(`/api/project/latent/basis?job=${encodeURIComponent(j.name)}&size=${S.size}`));
      if (!r.ok) throw new Error((await r.text()) || r.statusText);
      ab = await r.arrayBuffer();
    } catch (e) { busy(false); hud.textContent = e.message; return; }
    busy(false);
    if (!alive()) return;
    const n = new DataView(ab).getUint32(0, true);
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
    if (head.kind === 'nonlinear') {           // Manifold3D: channels + the decoder's weights
      try { head = viewer.loadNonlinear(ab); } catch (e) { hud.textContent = e.message; return; }
      NL = {T: GG.nlTensors(head, new Float32Array(ab, head.tensorsAt))};
      window.__lx.nl = {head, T: NL.T};
      lvlo = Math.max(head.min, 0) + 0.02 * (head.max - head.min); lvhi = head.max;
      if (S.level == null) S.level = head.level;
      S.follow = false; showLvMode();
      $('#lxchg').checked = false;
      for (const el of document.querySelectorAll('[data-lvm="follow"], #lxchg')) { el.disabled = true; el.title = 'not for a nonlinear model: one level for every map'; }
      viewer.setLevel(S.level);
      $('#lxlv').value = lvToSlider(S.level);
      applyMap();
      return;
    }
    const size = head.shape[0] * head.shape[1] * head.shape[2];
    chans = Array.from({length: Math.ceil(head.n / 4)}, (_, g) => new Uint8Array(ab, 4 + n + g * size * 4, size * 4));
    sampleIdx = GG.sampleIndex(size, 150000);
    R = head.hi[0] - head.lo[0]; lvlo = Math.max(head.lo[0], 0) + 0.02 * R; lvhi = head.hi[0];
    if (S.level == null) S.level = head.level;
    meanCount = GG.countAbove(GG.mapValues(chans, sampleIdx, head, []), S.level);
    await viewer.loadMulti(ab);
    viewer.setMulti({mode: 'linear'});
    $('#lxlv').value = lvToSlider(S.level);
    applyMap();
  };
  // ---------------------------------------------------------------------------------------------- the scatter
  const cv = $('#lxs'), ctx = cv.getContext('2d');
  let base = null, geo = null, colorVals = null, colorInfo = null;
  const fitView = () => {
    const rx = (colInfo[S.ax] || {}).range || GG.robustRange(cols[S.ax]), ry = (colInfo[S.ay] || {}).range || GG.robustRange(cols[S.ay]);
    const px = 0.06 * (rx[1] - rx[0]), py = 0.06 * (ry[1] - ry[0]);
    S.view = {x0: Math.min(rx[0] - px, -0.2), x1: Math.max(rx[1] + px, 0.2), y0: Math.min(ry[0] - py, -0.2), y1: Math.max(ry[1] + py, 0.2)};
  };
  const setColour = async key => {
    S.color = key; colorVals = null; colorInfo = null;
    if (key === 'density') { /* nothing */ }
    else if (key.startsWith('v:')) {
      const c = key.slice(2);
      if (!S.extra[c]) {
        $('#lxleg').textContent = 'loading…';
        try { const r = await o.api(`/api/project/latent/values?job=${encodeURIComponent(j.name)}&col=${encodeURIComponent(c)}`); S.extra[c] = {v: GG.decode(r.values), range: r.range}; }
        catch (e) { $('#lxleg').textContent = e.message; return; }
      }
      colorVals = S.extra[c].v; colorInfo = {kind: 'value', range: S.extra[c].range || GG.robustRange(colorVals), label: ((d.values || []).find(v => v.key === c) || {}).label || c};
    } else {
      colorVals = cols[key]; const ci = colInfo[key] || {};
      colorInfo = {kind: ci.kind, range: ci.range || GG.robustRange(colorVals), label: ci.label, cats: ci.categories, latent: ci.kind === 'latent'};
    }
    drawBase(); drawOver();
  };
  const sizeCanvas = () => {
    const r = cv.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(50, Math.round(r.width * dpr)), h = Math.max(50, Math.round(r.height * dpr));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    const pad = {l: 40 * dpr, r: 10 * dpr, t: 22 * dpr, b: 30 * dpr};
    // equal units on both axes (the latent space is isotropic in prior units): the plot box keeps the view's aspect
    const v = S.view, aw = w - pad.l - pad.r, ah = h - pad.t - pad.b;
    const sx = aw / (v.x1 - v.x0), sy = ah / (v.y1 - v.y0), s = Math.min(sx, sy);
    const pw = (v.x1 - v.x0) * s, ph = (v.y1 - v.y0) * s;
    const ox = pad.l + (aw - pw) / 2, oy = pad.t + (ah - ph) / 2;
    geo = {w, h, dpr, ox, oy, pw, ph, s,
           X: x => ox + (x - v.x0) * s, Y: y => oy + ph - (y - v.y0) * s,
           IX: px => v.x0 + (px - ox) / s, IY: py => v.y0 + (oy + ph - py) / s};
  };
  const drawBase = () => {
    sizeCanvas();
    const {w, h, dpr, ox, oy, pw, ph} = geo, v = S.view;
    const cell = Math.max(1, Math.round((N > 30000 ? 2.5 : 2) * dpr));
    const nx = Math.max(8, Math.floor(pw / cell)), ny = Math.max(8, Math.floor(ph / cell));
    const xs = cols[S.ax], ys = cols[S.ay];
    base = document.createElement('canvas'); base.width = w; base.height = h;
    const b = base.getContext('2d');
    b.fillStyle = cssv('--surface') || '#161920'; b.fillRect(0, 0, w, h);
    b.fillStyle = cssv('--plane') || '#0e1014'; b.fillRect(ox, oy, pw, ph);
    // axes and grid
    const ink3 = cssv('--ink3') || '#7c8390', line = cssv('--line') || '#272c36';
    b.strokeStyle = line; b.lineWidth = 1; b.font = `${11 * dpr}px system-ui, sans-serif`; b.fillStyle = ink3;
    for (const t of GG.ticks(v.x0, v.x1, Math.max(3, Math.round(pw / (70 * dpr))))) { const X = geo.X(t); b.beginPath(); b.moveTo(X, oy); b.lineTo(X, oy + ph); b.stroke(); b.textAlign = 'center'; b.fillText(String(t), X, oy + ph + 14 * dpr); }
    for (const t of GG.ticks(v.y0, v.y1, Math.max(3, Math.round(ph / (60 * dpr))))) { const Y = geo.Y(t); b.beginPath(); b.moveTo(ox, Y); b.lineTo(ox + pw, Y); b.stroke(); b.textAlign = 'right'; b.fillText(String(t), ox - 5 * dpr, Y + 4 * dpr); }
    b.textAlign = 'center'; b.fillText(labelOf(S.ax), ox + pw / 2, h - 4 * dpr);
    b.save(); b.translate(11 * dpr, oy + ph / 2); b.rotate(-Math.PI / 2); b.fillText(labelOf(S.ay), 0, 0); b.restore();
    // the particles: per cell, density (log) or the colour-by value / category, opacity by density
    const view = {x0: v.x0, x1: v.x0 + nx * cell / geo.s, y0: v.y0, y1: v.y0 + ny * cell / geo.s};
    const cat = colorInfo && colorInfo.kind === 'category';
    const {cnt, sum} = GG.bin(xs, ys, view, nx, ny, colorVals && !cat ? colorVals : null);
    let catMax = null;
    if (cat) {                                 // the commonest category per cell
      const cats = colorInfo.cats || [], idx = new Map(cats.map((c, i) => [c, i])), m = cats.length;
      const per = new Float32Array(nx * ny * m), kx = nx / (view.x1 - view.x0), ky = ny / (view.y1 - view.y0);
      for (let p = 0; p < xs.length; p++) {
        const i = Math.floor((xs[p] - view.x0) * kx), jj = Math.floor((ys[p] - view.y0) * ky);
        if (i < 0 || jj < 0 || i >= nx || jj >= ny) continue;
        const ci = idx.get(Math.round(colorVals[p])); if (ci == null) continue;
        per[(jj * nx + i) * m + ci]++;
      }
      catMax = new Int16Array(nx * ny).fill(-1);
      for (let c = 0; c < nx * ny; c++) { let bm = 0, bi = -1; for (let k = 0; k < m; k++) if (per[c * m + k] > bm) { bm = per[c * m + k]; bi = k; } catMax[c] = bi >= 0 ? cats[bi] : -1; }
    }
    const dens = GG.blur(cnt, nx, ny);
    let mx = 0; for (let i = 0; i < dens.length; i++) mx = Math.max(mx, dens[i]);
    const L = Math.log1p(mx);
    const img = b.createImageData(nx, ny), p = img.data;
    const lo = colorInfo && colorInfo.range ? colorInfo.range[0] : 0, hi = colorInfo && colorInfo.range ? colorInfo.range[1] : 1;
    const sym = colorInfo && colorInfo.latent, M = sym ? Math.max(Math.abs(lo), Math.abs(hi)) : 0;
    for (let jj = 0; jj < ny; jj++) for (let i = 0; i < nx; i++) {
      const c = jj * nx + i, o4 = ((ny - 1 - jj) * nx + i) * 4, dn = dens[c];
      if (dn <= 0 && cnt[c] <= 0) continue;
      const a = Math.log1p(Math.max(dn, cnt[c])) / Math.max(L, 1e-9);
      let rgb;
      if (!colorInfo) rgb = GG.ramp(0.15 + 0.85 * a);
      else if (cat) rgb = catMax[c] >= 0 ? GG.catColor(catMax[c] - 1) : [128, 128, 128];
      else if (cnt[c] > 0) { const m = sum[c] / cnt[c]; rgb = sym ? GG.diverging(0.5 + 0.5 * m / Math.max(M, 1e-9)) : GG.ramp((m - lo) / Math.max(hi - lo, 1e-9)); }
      else continue;
      p[o4] = rgb[0]; p[o4 + 1] = rgb[1]; p[o4 + 2] = rgb[2];
      p[o4 + 3] = Math.round(255 * (colorInfo ? Math.min(1, 0.35 + 0.9 * a) : Math.min(1, 0.25 + a)));
    }
    const tmp = document.createElement('canvas'); tmp.width = nx; tmp.height = ny; tmp.getContext('2d').putImageData(img, 0, 0);
    b.imageSmoothingEnabled = false;
    b.drawImage(tmp, ox, oy, nx * cell, ny * cell);
    // the selection: its particles' cells outlined in the "you" colour
    if (S.sel && S.selRows) {
      const s2 = GG.bin(xs, ys, view, nx, ny, null, S.sel).cnt;
      b.fillStyle = cssv('--you') || '#f2b33d';
      for (let jj = 0; jj < ny; jj++) for (let i = 0; i < nx; i++) if (s2[jj * nx + i] > 0) b.fillRect(ox + i * cell, oy + (ny - 1 - jj) * cell, cell, cell);
    }
    // the origin (the mean map)
    b.strokeStyle = ink3; b.setLineDash([3 * dpr, 3 * dpr]);
    b.beginPath(); b.moveTo(geo.X(0), oy); b.lineTo(geo.X(0), oy + ph); b.moveTo(ox, geo.Y(0)); b.lineTo(ox + pw, geo.Y(0)); b.stroke(); b.setLineDash([]);
    legend();
  };
  const labelOf = k => { const a = axes.find(x => x.key === k); return a ? `${a.label}${isNoise(a) ? ' (noise)' : ''}` : k; };
  const legend = () => {
    const el = $('#lxleg');
    if (!colorInfo) { el.innerHTML = `${N.toLocaleString()} particles · density`; return; }
    if (colorInfo.kind === 'category') { el.innerHTML = `<span class="lx-legend">${(colorInfo.cats || []).map(c => `<span><span class="lx-dot" style="background:rgb(${GG.catColor(c - 1).join(',')})"></span>${esc(colorInfo.label)} ${c}</span>`).join('')}</span>`; return; }
    const [lo, hi] = colorInfo.range, sym = colorInfo.latent, M = Math.max(Math.abs(lo), Math.abs(hi));
    const stops = (sym ? [0, .25, .5, .75, 1].map(GG.diverging) : [0, .25, .5, .75, 1].map(GG.ramp)).map(c => `rgb(${c.join(',')})`).join(',');
    el.innerHTML = `<span class="lx-legend" style="align-items:center">${esc(colorInfo.label)} ${f2(sym ? -M : lo)}<span class="lx-ramp" style="background:linear-gradient(90deg,${stops})"></span>${f2(sym ? M : hi)}</span>`;
  };
  const drawOver = () => {
    if (!base || !geo || !alive()) return;
    ctx.drawImage(base, 0, 0);
    const {dpr} = geo, ix = axes.findIndex(a => a.key === S.ax), iy = axes.findIndex(a => a.key === S.ay);
    // the path
    if (S.path.length) {
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2 * dpr; ctx.beginPath();
      S.path.forEach((p, i) => { const X = geo.X(p[ix]), Y = geo.Y(p[iy]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      S.path.forEach(p => { ctx.beginPath(); ctx.arc(geo.X(p[ix]), geo.Y(p[iy]), 3 * dpr, 0, 7); ctx.fill(); });
    }
    // a lasso / box being drawn
    const dr = S.drawing;
    if (dr && dr.kind === 'lasso' && dr.pts.length > 1) {
      ctx.strokeStyle = cssv('--you') || '#f2b33d'; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([5 * dpr, 4 * dpr]); ctx.beginPath();
      dr.pts.forEach(([x, y], i) => i ? ctx.lineTo(geo.X(x), geo.Y(y)) : ctx.moveTo(geo.X(x), geo.Y(y))); ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
    }
    if (dr && dr.kind === 'box') {
      ctx.strokeStyle = cssv('--you') || '#f2b33d'; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([5 * dpr, 4 * dpr]);
      ctx.strokeRect(geo.X(Math.min(dr.x0, dr.x1)), geo.Y(Math.max(dr.y0, dr.y1)), Math.abs(dr.x1 - dr.x0) * geo.s, Math.abs(dr.y1 - dr.y0) * geo.s); ctx.setLineDash([]);
    }
    // where the map is: a crosshair at z (filled when pinned)
    const X = geo.X(S.z[ix] || 0), Y = geo.Y(S.z[iy] || 0);
    ctx.strokeStyle = '#000'; ctx.lineWidth = 4 * dpr; ctx.beginPath(); ctx.arc(X, Y, 7 * dpr, 0, 7); ctx.stroke();
    ctx.strokeStyle = cssv('--data') || '#3ccfe0'; ctx.lineWidth = 2 * dpr; ctx.beginPath(); ctx.arc(X, Y, 7 * dpr, 0, 7); ctx.stroke();
    if (S.pinned) { ctx.fillStyle = cssv('--data') || '#3ccfe0'; ctx.beginPath(); ctx.arc(X, Y, 3 * dpr, 0, 7); ctx.fill(); }
    $('#lxcap').textContent = `${labelOf(S.ax)} × ${labelOf(S.ay)}`;
  };
  // ---------------------------------------------------------------------------------------------- state changes
  const setZ = (z, from) => {
    S.z = z.map(v => +v);
    st.querySelectorAll('.lx-mode input[type=range]').forEach(r => { if (r !== from) r.value = S.z[+r.dataset.k]; });
    st.querySelectorAll('.lx-mode [data-v]').forEach(e => e.textContent = S.z[+e.dataset.v].toFixed(2));
    applyMap(); drawOver();
    if (viewer) viewer.scrub();
    if (window.__lx) window.__lx.moves++;
  };
  const showTool = () => st.querySelectorAll('[data-tool]').forEach(b => { b.classList.toggle('on', b.dataset.tool === S.tool); b.setAttribute('aria-checked', b.dataset.tool === S.tool); });
  const showPin = () => { $('#lxpin').textContent = S.tool === 'explore' ? (S.pinned ? 'pinned: click the plot to follow again' : 'following the pointer') : ''; };
  const showLvMode = () => st.querySelectorAll('[data-lvm]').forEach(b => { const on = (b.dataset.lvm === 'follow') === S.follow; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
  // the action card: the path or the choice of particles
  let playRaf = 0;
  const actCard = () => {
    const el = $('#lxact');
    const n = S.sel ? S.selRows : 0;
    if (S.tool === 'path' || (S.path.length && !(S.tool === 'lasso' || S.tool === 'box'))) {
      el.innerHTML = `<h3>Path <span class="muted">${S.path.length} points${S.path.length < 2 ? ' · click on the plot to add points' : ''}</span></h3>
        <div class="lx-row"><button type="button" id="lxplay" ${S.path.length < 2 ? 'disabled' : ''} title="play the path back and forth">${S.playing ? '❚❚' : '▶'}</button>
          <input type="range" id="lxt" min="0" max="1000" value="${Math.round(S.t * 1000)}" style="flex:1" ${S.path.length < 2 ? 'disabled' : ''} aria-label="position along the path"></div>
        <div class="lx-row"><label class="muted">Frames <input type="number" id="lxnf" min="2" max="200" value="20" style="width:4.2em"></label>
          <button type="button" class="go" id="lxsave" ${S.path.length < 2 ? 'disabled' : ''} title="a ModeMaps job writing the maps along this path (MRC frames and a ChimeraX .cxc that plays them)">Save as a series</button>
          <button type="button" class="quiet" id="lxpclr" ${S.path.length ? '' : 'disabled'}>Clear</button></div>
        <div class="lx-note" id="lxpnote">${pathNote()}</div>`;
      $('#lxplay').onclick = () => { S.playing = !S.playing; actCard(); if (S.playing) play(); };
      $('#lxt').oninput = e => { S.playing = false; S.t = e.target.value / 1000; setZ(GG.along(S.path, S.t)); if ($('#lxplay')) $('#lxplay').textContent = '▶'; };
      $('#lxpclr').onclick = () => { S.path = []; S.playing = false; actCard(); drawOver(); };
      $('#lxsave').onclick = async () => {
        const b = $('#lxsave'); b.disabled = true;
        try { const r = await o.api('/api/project/latent/path', {job: j.name, points: S.path, n_frames: +$('#lxnf').value || 20});
              $('#lxpnote').innerHTML = `Queued <a href="#${esc(r.job.slice(0, 3))}" id="lxpj">${esc(r.job)}</a>: its frames and a ChimeraX .cxc.`;
              const a = $('#lxpj'); if (a && o.open) a.onclick = e => { e.preventDefault(); o.open(r.job); }; }
        catch (e) { $('#lxpnote').textContent = e.message; b.disabled = false; }
      };
      return;
    }
    el.innerHTML = `<h3>Particles <span class="muted">${n ? `${n.toLocaleString()} of ${N.toLocaleString()} chosen` : 'choose them with Lasso or Box'}</span></h3>
      <div class="lx-row"><button type="button" class="go" id="lxmk" ${n ? '' : 'disabled'} title="a Select job of these particles (the others its rejected ones): any particle job takes it">Make a Select</button>
        <label class="tog" style="margin:0" title="and queue a Reconstruct of them at the poses ${esc(d.poses || '')} (their map, gold-standard halves)"><input type="checkbox" id="lxrec" ${d.poses ? '' : 'disabled'}> + Reconstruct</label>
        ${n ? `<button type="button" class="quiet" id="lxsclr">Clear</button>` : ''}</div>
      <div class="lx-note" id="lxsnote">${n ? `The map shows their mean (${meanOfSel().map(v => v.toFixed(2)).join(', ')}).` : 'Their own map: tick + Reconstruct (at their poses).'}</div>`;
    if ($('#lxsclr')) $('#lxsclr').onclick = () => { S.sel = null; S.selRows = 0; drawBase(); drawOver(); actCard(); };
    $('#lxmk').onclick = async () => {
      const b = $('#lxmk'); b.disabled = true;
      try {
        const r = await o.api('/api/project/latent/select', {job: j.name, rows: GG.rowsOf(S.sel), reconstruct: $('#lxrec').checked});
        $('#lxsnote').innerHTML = `Made <a href="#${esc(r.job.slice(0, 3))}" data-j="${esc(r.job)}">${esc(r.job)}</a> (${r.particles.toLocaleString()} particles)` +
          (r.reconstruct ? ` and queued <a href="#${esc(r.reconstruct.slice(0, 3))}" data-j="${esc(r.reconstruct)}">${esc(r.reconstruct)}</a>.` : '.');
        $('#lxsnote').querySelectorAll('a[data-j]').forEach(a => a.onclick = e => { if (o.open) { e.preventDefault(); o.open(a.dataset.j); } });
      } catch (e) { $('#lxsnote').textContent = e.message; b.disabled = false; }
    };
  };
  const pathNote = () => {
    if (S.path.length < 2) return 'A path keeps the coordinates not plotted at their values when each point was added.';
    const k = axes.map((a, i) => [a, Math.max(...S.path.map(p => p[i])) - Math.min(...S.path.map(p => p[i]))]).filter(([a, r]) => a.reproducible === false && r > 0.25);
    return k.length ? `<span style="color:var(--serious)">Along ${k.map(([a]) => esc(a.label)).join(', ')} the path follows noise (no half-set agreement).</span>` : `Length ${GG.pathLength(S.path).toFixed(2)} sd.`;
  };
  const meanOfSel = () => {
    const m = Array(K).fill(0); let n = 0;
    for (let p = 0; p < N; p++) if (S.sel[p]) { n++; axes.forEach((a, k) => { m[k] += cols[a.key][p]; }); }
    return m.map(v => v / Math.max(n, 1));
  };
  const play = () => {
    cancelAnimationFrame(playRaf);
    let last = performance.now(), dir = 1;
    const step = now => {
      if (!S.playing || !alive()) return;
      if (d.browser === false && srvBusy) { last = now; playRaf = requestAnimationFrame(step); return; }   // the last map first
      S.t += dir * (d.browser === false ? 0.04 : (now - last) / 4000); last = now;   // a server map: 25 steps a sweep, each drawn
      if (S.t >= 1) { S.t = 1; dir = -1; } else if (S.t <= 0) { S.t = 0; dir = 1; }
      setZ(GG.along(S.path, S.t));
      const tt = $('#lxt'); if (tt) tt.value = Math.round(S.t * 1000);
      playRaf = requestAnimationFrame(step);
    };
    playRaf = requestAnimationFrame(step);
  };
  // ---------------------------------------------------------------------------------------------- pointer on the plot
  const at = e => { const r = cv.getBoundingClientRect(); const px = (e.clientX - r.left) * geo.dpr, py = (e.clientY - r.top) * geo.dpr; return [geo.IX(px), geo.IY(py)]; };
  const withXY = (x, y) => { const z = S.z.slice(), ix = axes.findIndex(a => a.key === S.ax), iy = axes.findIndex(a => a.key === S.ay); z[ix] = x; z[iy] = y; return z; };
  let down = null;
  cv.addEventListener('pointerdown', e => {
    if (!geo) return;
    const [x, y] = at(e); down = {x, y, cx: e.clientX, cy: e.clientY, moved: false};
    cv.setPointerCapture(e.pointerId);
    if (S.tool === 'lasso') S.drawing = {kind: 'lasso', pts: [[x, y]], add: e.shiftKey};
    if (S.tool === 'box') S.drawing = {kind: 'box', x0: x, y0: y, x1: x, y1: y, add: e.shiftKey};
    if (S.tool === 'path') { S.path.push(withXY(x, y)); S.playing = false; actCard(); drawOver(); }
  });
  cv.addEventListener('pointermove', e => {
    if (!geo) return;
    const [x, y] = at(e);
    $('#lxtip').textContent = `${labelOf(S.ax)} ${x.toFixed(2)} · ${labelOf(S.ay)} ${y.toFixed(2)}`;
    if (down && Math.hypot(e.clientX - down.cx, e.clientY - down.cy) > 3) down.moved = true;
    if (S.tool === 'explore' && !S.pinned) { setZ(withXY(x, y)); return; }
    if (!down) return;
    if (S.tool === 'lasso' && S.drawing) { S.drawing.pts.push([x, y]); drawOver(); }
    else if (S.tool === 'box' && S.drawing) { S.drawing.x1 = x; S.drawing.y1 = y; drawOver(); }
    else if (S.tool === 'path' && down.moved) {          // freehand: a point every ~10 px
      const p = S.path[S.path.length - 1], ix = axes.findIndex(a => a.key === S.ax), iy = axes.findIndex(a => a.key === S.ay);
      if (Math.hypot(geo.X(x) - geo.X(p[ix]), geo.Y(y) - geo.Y(p[iy])) > 10 * geo.dpr) { S.path.push(withXY(x, y)); drawOver(); }
    }
  });
  const finish = e => {
    if (!down) return;
    const [x, y] = at(e), dr = S.drawing;
    if (S.tool === 'explore' && !down.moved) { S.pinned = !S.pinned; if (!S.pinned) setZ(withXY(x, y)); else setZ(withXY(x, y)); showPin(); }
    if (dr) {
      const xs = cols[S.ax], ys = cols[S.ay];
      const got = dr.kind === 'lasso' ? GG.selectPolygon(xs, ys, dr.pts) : GG.selectBox(xs, ys, dr);
      if (dr.add && S.sel) for (let i = 0; i < N; i++) S.sel[i] = S.sel[i] | got[i]; else S.sel = got;
      S.selRows = GG.count(S.sel); S.drawing = null;
      drawBase(); actCard();
      if (S.selRows) setZ(meanOfSel());
      drawOver();
    }
    if (S.tool === 'path') actCard();
    down = null;
  };
  cv.addEventListener('pointerup', finish);
  cv.addEventListener('pointercancel', () => { down = null; S.drawing = null; drawOver(); });
  cv.addEventListener('pointerleave', () => { $('#lxtip').textContent = ''; });
  cv.addEventListener('wheel', e => {             // zoom about the pointer
    if (!geo) return; e.preventDefault();
    const [x, y] = at(e), k = Math.exp(e.deltaY * 0.0015), v = S.view;
    S.view = {x0: x + (v.x0 - x) * k, x1: x + (v.x1 - x) * k, y0: y + (v.y0 - y) * k, y1: y + (v.y1 - y) * k};
    drawBase(); drawOver();
  }, {passive: false});
  cv.addEventListener('dblclick', () => { if (S.tool !== 'path') { fitView(); drawBase(); drawOver(); } });
  // ---------------------------------------------------------------------------------------------- controls
  st.querySelectorAll('.lx-mode input[type=range]').forEach(r => r.oninput = () => { const z = S.z.slice(); z[+r.dataset.k] = +r.value; S.pinned = true; showPin(); setZ(z, r); });
  $('#lxzero').onclick = () => { S.pinned = true; showPin(); setZ(Array(K).fill(0)); };
  $('#lxax').onchange = e => { S.ax = e.target.value; fitView(); drawBase(); drawOver(); };
  $('#lxay').onchange = e => { S.ay = e.target.value; fitView(); drawBase(); drawOver(); };
  $('#lxcol').onchange = e => setColour(e.target.value);
  st.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => { S.tool = b.dataset.tool; S.drawing = null; showTool(); showPin(); actCard(); drawOver(); });
  $('#lxlv').oninput = e => {
    const L = sliderToLv(+e.target.value);
    if (d.browser === false || NL) {           // a server / baked map: its level at once, no new map; a level set by hand is Fixed
      S.level = curLevel = L; if (S.follow) { S.follow = false; showLvMode(); }
      if (viewer) { viewer.setLevel(L); viewer.scrub(); }
      $('#lxlvv').textContent = +L.toPrecision(3);
      return;
    }
    if (S.follow && chans) { S.level = L; meanCount = GG.countAbove(GG.mapValues(chans, sampleIdx, head, []), L); }
    else S.level = L;
    applyMap(); if (viewer) viewer.scrub();
  };
  st.querySelectorAll('[data-lvm]').forEach(b => b.onclick = () => { S.follow = b.dataset.lvm === 'follow'; try { localStorage.setItem('celeris-lx-follow', S.follow ? '1' : '0'); } catch (e) {} showLvMode(); applyMap(); });
  $('#lxchg').checked = S.colorChange;
  $('#lxchg').onchange = e => { S.colorChange = e.target.checked; try { localStorage.setItem('celeris-lx-change', S.colorChange ? '1' : '0'); } catch (er) {} applyMap(); };
  $('#lxsz').onchange = e => { S.size = +e.target.value; try { localStorage.setItem('celeris-lx-size', String(S.size)); } catch (er) {} loadBasis(); };
  $('#lxfull').onclick = async () => {
    try { const r = await o.api(`/api/project/latent/volume?job=${encodeURIComponent(j.name)}&z=${S.z.map(v => v.toFixed(3)).join(',')}&file=1`);
          window.open(o.withProject(`/api/project/file?path=${encodeURIComponent(r.path)}`), '_blank'); }
    catch (e) { hud.textContent = e.message; }
  };
  if ($('#lxmaps') && o.mapPage) $('#lxmaps').onclick = () => o.mapPage();
  if ($('#lxcm') && o.classMaps) $('#lxcm').onclick = () => o.classMaps(classes.filter(c => c.map).map(c => ({path: c.map})));
  st.querySelectorAll('.lx-cls tr[data-k]').forEach(tr => {
    const go = () => { const c = classes.find(x => x.cls === +tr.dataset.k); if (c && c.centre) { S.pinned = true; showPin(); setZ(axes.map((a, k) => +(c.centre[k] || 0))); } };
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter') go(); };
  });
  const ro = new ResizeObserver(() => { if (alive()) { drawBase(); drawOver(); } else ro.disconnect(); });
  ro.observe(cv);
  fitView(); showTool(); showPin(); showLvMode(); actCard();
  await setColour(S.color in cols || S.color === 'density' ? S.color : 'density');
  if (S.path.length >= 2) setZ(GG.along(S.path, 0)); else drawOver();
  await loadBasis();
}

window.CelerisLatent = {wants, mount, TYPES};
})();
