// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// What a Structor job has found, stage by stage (structor_view.py writes it as the job runs; the page of a running job and
// the Build tab of a finished one mount this): the stages with their times and the facts of each, three orthogonal slices of
// the map with the detector's C-alpha probability in colour over them, the called C-alpha peaks as a point cloud, the
// linker's candidate links (colour: their probability) and the chains traced as lines in one rotatable 3D view, a
// histogram of the peaks' scores and the log's last lines. Facts only: no verdict. The slices and the 3D view are drawn on
// 2D canvases (no WebGL: 60,000 points and 120,000 links stay interactive and the view works wherever the page does).
// The data is the job's structor_view/ folder: view.json is asked for every 2 s while the job runs (one small file; 304
// when nothing changed), the binary files only when their revision in it changed.
//   CelerisStructorView.mount(el, {job, api, file, alive, reload, running, compact})
//     api(url) -> parsed JSON (the dashboard's), file(path) -> a URL of a project file, alive() -> false when the page
//     left, reload() -> the page again when the job ended, running: the job runs now, compact: a narrow column,
//     every: ms between polls (2000)
(function () {
'use strict';
const STYLE = `
.sv { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.sv-stages { display: flex; flex-wrap: wrap; gap: 6px; align-items: stretch; }
.sv-st { display: flex; flex-direction: column; gap: 1px; border: 1px solid var(--line); border-radius: 8px; padding: 5px 10px; min-width: 7.5rem; cursor: pointer; background: var(--surface); text-align: left; font: inherit; color: var(--ink); }
.sv-st:hover { border-color: var(--ink3); }
.sv-st.sel { border-color: var(--data); box-shadow: inset 0 0 0 1px var(--data); }
.sv-st .m { font-size: 12.5px; font-weight: 600; display: flex; gap: 6px; align-items: center; }
.sv-st .t { font-size: 11.5px; color: var(--ink3); font-variant-numeric: tabular-nums; }
.sv-st .mk { width: 14px; text-align: center; font-weight: 700; }
.sv-st.done .mk { color: var(--good); } .sv-st.running .mk { color: var(--you); animation: svpulse 1.2s ease-in-out infinite; }
.sv-st.failed .mk { color: var(--serious); } .sv-st.waiting, .sv-st.notrun { opacity: .6; }
@keyframes svpulse { 50% { opacity: .25; } }
@media (prefers-reduced-motion: reduce) { .sv-st.running .mk { animation: none; } }
.sv-act { font-size: 12.5px; color: var(--ink2); min-height: 18px; font-variant-numeric: tabular-nums; }
.sv-grid { display: grid; gap: 10px; grid-template-columns: minmax(0, 1fr); align-items: start; }
@container jp (min-width: 62rem) { .sv:not(.compact):not(.full) .sv-grid { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.sv-col { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.sv-card { border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; background: var(--surface); min-width: 0; }
.sv-card h3 { margin: 0 0 6px; font-size: 13px; font-weight: 600; display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: baseline; }
.sv-card h3 .muted { font-weight: 400; font-size: 12px; color: var(--ink3); }
.sv-empty { color: var(--ink3); font-size: 12.5px; padding: 18px 4px; }
.sv-sl { display: grid; gap: 6px; grid-template-columns: repeat(3, minmax(0, 1fr)); }
.sv.compact .sv-sl { grid-template-columns: minmax(0, 1fr); }
.sv-pl { min-width: 0; }
.sv-pl canvas { width: 100%; display: block; background: #000; border-radius: 4px; cursor: crosshair; image-rendering: auto; }
.sv-pl label { display: flex; gap: 6px; align-items: center; font-size: 11.5px; color: var(--ink3); margin-top: 2px; }
.sv-pl input[type=range] { flex: 1; min-width: 0; }
.sv-ctl { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink2); align-items: center; margin-top: 6px; }
.sv-ctl label { display: inline-flex; gap: 4px; align-items: center; }
.sv-ctl input[type=range] { width: 7rem; }
.sv-leg { display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: center; font-size: 11.5px; color: var(--ink3); margin-top: 6px; }
.sv-ramp { display: inline-block; width: 110px; height: 10px; border-radius: 3px; vertical-align: -1px; margin: 0 4px; }
.sv-3d canvas { width: 100%; height: min(60vh, 34rem); display: block; background: #0c0e13; border-radius: 6px; cursor: grab; touch-action: none; }
.sv-3d canvas:active { cursor: grabbing; }
.sv-t { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.sv-t td { padding: 3px 6px 3px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
.sv-t td:first-child { color: var(--ink3); white-space: nowrap; width: 38%; }
.sv-t td:last-child { font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.sv-hist canvas { width: 100%; height: 130px; display: block; }
.sv-log { margin: 0; max-height: 12rem; overflow: auto; font-size: 11.5px; line-height: 1.4; white-space: pre-wrap; color: var(--ink2); }
.sv.full { background: var(--bg, var(--surface)); padding: 12px; overflow: auto; }
.sv.full .sv-grid { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }
.sv.full .sv-sl { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.sv-note { font-size: 12px; color: var(--ink3); margin: 4px 0 0; }
`;
// viridis, 9 stops (a sequential ramp that stays readable on grey and on dark)
const VIRIDIS = [[68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]];
const ramp = t => { t = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1); const a = Math.floor(t), b = Math.min(a + 1, VIRIDIS.length - 1), f = t - a;
  return VIRIDIS[a].map((v, c) => Math.round(v + f * (VIRIDIS[b][c] - v))); };
const RAMP256 = Array.from({length: 256}, (_, i) => ramp(i / 255));
const RAMP_CSS = `linear-gradient(90deg, ${VIRIDIS.map((c, i) => `rgb(${c}) ${(100 * i / (VIRIDIS.length - 1)).toFixed(0)}%`).join(', ')})`;
// chain colours: Okabe-Ito without black, then lighter repeats
const CHAIN_COL = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#9fd6b5', '#f3b6c6', '#b0a4f0'];
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const fmtT = s => s == null ? '' : s < 90 ? s.toFixed(1) + ' s' : (s / 60).toFixed(1) + ' min';
let styled = false;

async function inflate(buf) {                          // a deflate (zlib) stream -> its bytes
  if (typeof DecompressionStream === 'undefined') throw new Error('this browser cannot read the compressed preview files (DecompressionStream)');
  const s = new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('deflate')));
  return new Uint8Array(await s.arrayBuffer());
}

function mount(el, o) {
  if (!styled) { const s = document.createElement('style'); s.textContent = STYLE; document.head.appendChild(s); styled = true; }
  const st = el;
  const name = o.job.name;
  const S = {V: null, map: null, prob: null, cloud: null, graph: null, chains: null, rev: {}, sel: null, pos: [0, 0, 0], vis: {points: true, links: true, chains: true, pruned: true, peaks: true},
    minScore: 0, minLink: 0.5, over: 0.8, alpha: 1, cam: {yaw: -0.6, pitch: 0.5, zoom: 1, px: 0, py: 0}, log: '', logOff: 0, stop: false, errs: {}};
  st.innerHTML = `<div class="sv${o.compact ? ' compact' : ''}" id="sv-root">
    <div class="sv-stages" id="sv-stages" role="tablist" aria-label="stages"></div>
    <div class="sv-act"><span id="sv-act" aria-live="polite"></span>${o.compact ? ' <button type="button" class="quiet" id="sv-fs" title="show the views at the size of the screen">Full screen</button>' : ''}</div>
    <div class="sv-grid"><div class="sv-col">
      <section class="sv-card" id="sv-c-sl"><h3>Slices <span class="muted">map in grey, C-alpha probability in colour</span></h3><div id="sv-sl"><div class="sv-empty">The map appears here when the detector starts.</div></div></section>
      <section class="sv-card" id="sv-c-f"><h3 id="sv-fh">Facts</h3><div id="sv-f"></div><div class="sv-hist" id="sv-h"></div></section></div><div class="sv-col">
      <section class="sv-card sv-3d" id="sv-c-3d"><h3>Peaks, links and chains <span class="muted" id="sv-3dn"></span></h3><div id="sv-3d"><div class="sv-empty">The called C-alphas appear here when the detector is done.</div></div></section>
      <section class="sv-card" id="sv-c-log"><h3>Log</h3><pre class="sv-log" id="sv-log">waiting for the first lines…</pre></section>
    </div></div></div>`;
  const $ = q => st.querySelector(q);
  if (!o.running) $('#sv-c-log').hidden = true;                // (the log of a finished job is the page's Log tab)
  if (o.compact && $('#sv-fs')) {
    const root = $('#sv-root');
    $('#sv-fs').onclick = () => { if (document.fullscreenElement) document.exitFullscreen(); else if (root.requestFullscreen) root.requestFullscreen(); };
    const fsl = () => { if (!document.contains(st)) { document.removeEventListener('fullscreenchange', fsl); return; } const on = document.fullscreenElement === root; root.classList.toggle('compact', !on); root.classList.toggle('full', on); if (S.V) { slReady = false; buildSlices(); draw3d(); } };
    document.addEventListener('fullscreenchange', fsl);
    S.fsl = fsl;
  }
  const themeCol = n => getComputedStyle(st).getPropertyValue(n).trim() || '#888';

  // ---------------------------------------------------------------------------------------------------- data
  const fetchBin = async (name_, rev) => {
    const r = await fetch(o.file(`${S.V.dir}/${name_}`) + `&v=${rev}`);
    if (!r.ok) throw new Error(`${name_}: ${r.status}`);
    return inflate(await r.arrayBuffer());
  };
  const load = async () => {                           // the binary files whose revision changed
    const V = S.V, sl = V.slices || {};
    const want = [['map', sl.map_rev, async () => { S.map = await fetchBin('map.u8z', sl.map_rev); }],
      ['prob', sl.prob_rev, async () => { S.prob = await fetchBin('prob.u8z', sl.prob_rev); }],
      ['cloud', (V.cloud || {}).rev, async () => {
        const b = await fetchBin('cloud.f32z', V.cloud.rev), n = V.cloud.n;
        S.cloud = {n, xyz: new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + 12 * n)), sc: b.subarray(12 * n, 13 * n)}; }],
      ['graph', (V.graph || {}).rev, async () => {
        const b = await fetchBin('graph.f32z', V.graph.rev), n = V.graph.n;
        S.graph = {n, xyz: new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + 24 * n)), p: b.subarray(24 * n, 25 * n)}; }],
      ['chains', (V.chains || {}).rev, async () => {
        const b = await fetchBin('chains.f32z', V.chains.rev), dv = new DataView(b.buffer, b.byteOffset, b.byteLength), P = dv.getUint32(0, true);
        const starts = new Uint32Array(b.buffer.slice(b.byteOffset + 4, b.byteOffset + 4 + 4 * (P + 1)));
        const m = starts[P], off = b.byteOffset + 4 + 4 * (P + 1);
        S.chains = {P, starts, xyz: new Float32Array(b.buffer.slice(off, off + 12 * m))}; }]];
    let changed = false;
    for (const [k, rev, fn] of want) {
      if (!rev || S.rev[k] === rev) continue;
      try { await fn(); S.rev[k] = rev; changed = true; delete S.errs[k]; } catch (e) { S.errs[k] = String(e.message || e); }
    }
    return changed;
  };

  // ---------------------------------------------------------------------------------------------------- stages and facts
  const MARK = {done: '✓', running: '●', waiting: '○', failed: '✕', 'not run': '–'};
  const drawStages = () => {
    const V = S.V; if (!V) return;
    if (!S.userSel) {                                    // the newest stage with something to say, until one is chosen
      const has = V.stages.filter(s => (V.facts || {})[s.key] && (V.facts[s.key] || []).length && s.state !== 'waiting');
      S.sel = has.length ? has[has.length - 1].key : (V.current || 'load');
    }
    $('#sv-stages').innerHTML = V.stages.map(s => `<button type="button" role="tab" class="sv-st ${s.state.replace(' ', '')}${S.sel === s.key ? ' sel' : ''}" data-k="${s.key}" aria-selected="${S.sel === s.key}"
      title="${esc(s.label)}: ${esc(s.state)}"><span class="m"><span class="mk">${MARK[s.state] || ''}</span>${esc(s.label)}</span><span class="t">${s.state === 'running' ? 'running' : s.state === 'not run' ? 'not run' : s.state === 'waiting' ? 'waiting' : fmtT(s.seconds)}</span></button>`).join('');
    $('#sv-stages').querySelectorAll('[data-k]').forEach(b => b.onclick = () => { S.sel = b.dataset.k; S.userSel = true; drawStages(); drawFacts(); });
    const run = V.running;
    $('#sv-act').textContent = run ? (V.activity || S.lastLine || (V.current ? V.stages.find(s => s.key === V.current).label + '…' : '')) : (V.failed ? 'The job stopped before its end: the stages above show how far it got.' : `Done in ${fmtT(V.seconds)}.`);
  };
  const drawFacts = () => {
    const V = S.V; if (!V) return;
    const k = S.sel, stg = V.stages.find(s => s.key === k), rows = (V.facts || {})[k] || [];
    $('#sv-fh').innerHTML = `${esc(stg ? stg.label : 'Facts')} <span class="muted">${stg ? esc(stg.state) + (stg.seconds != null ? ' · ' + fmtT(stg.seconds) : '') : ''}</span>`;
    const dev = k === 'load' ? [] : (stg && stg.seconds != null && V.device ? [['Device', V.device]] : []);
    $('#sv-f').innerHTML = rows.length || dev.length ? `<table class="sv-t">${[...rows, ...dev].map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join('')}</table>` : `<div class="sv-empty">${stg && stg.state === 'waiting' ? 'This stage has not started.' : stg && stg.state === 'running' ? 'This stage is running; its numbers appear when it ends.' : 'No numbers were written for this stage.'}</div>`;
    drawHist();
  };
  const drawHist = () => {
    const V = S.V, h = V.hist, box = $('#sv-h');
    if (!h || S.sel !== 'detect') { box.innerHTML = ''; return; }
    box.innerHTML = '<canvas id="sv-hc" aria-label="histogram of the peaks\' scores"></canvas><p class="sv-note">Detector scores of the called C-alpha peaks, log counts.</p>';
    const cv = $('#sv-hc'), W = cv.clientWidth || 300, H = 130, dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d'); g.scale(dpr, dpr);
    const n = h.counts.length, mx = Math.log10(1 + Math.max(...h.counts, 1)), L = 4, B = 16, bw = (W - L) / n;
    g.font = '10.5px sans-serif'; g.fillStyle = themeCol('--ink3'); g.textBaseline = 'top';
    h.counts.forEach((c, i) => { const t = Math.log10(1 + c) / mx, y = (H - B) * (1 - t); const col = RAMP256[Math.round(255 * (h.edges[i] + h.edges[i + 1]) / 2)];
      g.fillStyle = `rgb(${col})`; g.fillRect(L + i * bw + 1, y, bw - 2, (H - B) - y); });
    g.fillStyle = themeCol('--ink3');
    [0, 0.25, 0.5, 0.75, 1].forEach(f => { const v = h.edges[0] + f * (1 - h.edges[0]); g.textAlign = f === 0 ? 'left' : f === 1 ? 'right' : 'center'; g.fillText(v.toFixed(2), L + f * (W - L - 1), H - B + 3); });
    const c = V.cloud || {};
    [[c.thr, 'peak'], [c.det_cut, 'linked']].forEach(([v, lab]) => { if (v == null || v < h.edges[0]) return; const x = L + (v - h.edges[0]) / (1 - h.edges[0]) * (W - L - 1);
      g.strokeStyle = themeCol('--ink'); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H - B); g.stroke(); g.setLineDash([]); g.textAlign = 'left'; g.fillStyle = themeCol('--ink'); g.fillText(lab, x + 3, 1); });
  };

  // ---------------------------------------------------------------------------------------------------- slices
  const AX = [{n: 'z', t: 'Section at z', w: 2, h: 1, d: 0}, {n: 'y', t: 'Section at y', w: 2, h: 0, d: 1}, {n: 'x', t: 'Section at x', w: 1, h: 0, d: 2}];   // plane normal d; image axes in (z, y, x) numbering
  let slReady = false;
  const buildSlices = () => {
    const V = S.V, M = V.map; if (!M) return;
    const [nz, ny, nx] = M.view;
    if (!slReady) {
      S.pos = [Math.floor(nz / 2), Math.floor(ny / 2), Math.floor(nx / 2)];
      $('#sv-sl').innerHTML = `<div class="sv-sl">${AX.map((a, i) => `<div class="sv-pl"><canvas data-p="${i}" aria-label="${a.t}"></canvas>
        <label>${a.n} <input type="range" data-s="${i}" min="0" max="${M.view[a.d] - 1}" value="${S.pos[a.d]}" aria-label="slice position along ${a.n}"><span data-v="${i}"></span></label></div>`).join('')}</div>
        <div class="sv-ctl"><label>Probability overlay <input type="range" id="sv-ov" min="0" max="100" value="${S.over * 100}"></label>
          <label><input type="checkbox" id="sv-pk" ${S.vis.peaks ? 'checked' : ''}> peaks near the slice</label><span id="sv-tl"></span></div>
        <div class="sv-leg"><span>map</span><span class="sv-ramp" style="background:linear-gradient(90deg,#000,#fff)"></span><span>low – high</span>
          <span style="margin-left:10px">C-alpha probability</span> <span id="sv-p0">0</span> <span class="sv-ramp" style="background:${RAMP_CSS}"></span> 1 <span id="sv-p1"></span></div>
        <p class="sv-note" id="sv-sn"></p>`;
      st.querySelectorAll('[data-s]').forEach(r => r.oninput = () => { const a = AX[+r.dataset.s]; S.pos[a.d] = +r.value; drawSlices(); });
      st.querySelectorAll('canvas[data-p]').forEach(c => c.onpointerdown = ev => clickSlice(c, ev));
      $('#sv-ov').oninput = e => { S.over = +e.target.value / 100; drawSlices(); };
      $('#sv-pk').onchange = e => { S.vis.peaks = e.target.checked; drawSlices(); };
      slReady = true;
    }
    drawSlices();
  };
  const clickSlice = (cv, ev) => {
    const a = AX[+cv.dataset.p], M = S.V.map, r = cv.getBoundingClientRect();
    const u = Math.floor((ev.clientX - r.left) / r.width * M.view[a.w]), v = Math.floor((ev.clientY - r.top) / r.height * M.view[a.h]);
    S.pos[a.w] = Math.min(M.view[a.w] - 1, Math.max(0, u)); S.pos[a.h] = Math.min(M.view[a.h] - 1, Math.max(0, v));
    st.querySelectorAll('[data-s]').forEach(r_ => { r_.value = S.pos[AX[+r_.dataset.s].d]; });
    drawSlices();
  };
  const drawSlices = () => {
    const V = S.V, M = V.map; if (!M || !S.map) return;
    const [nz, ny, nx] = M.view, N = [nz, ny, nx], va = M.vox_a, step = [ny * nx, nx, 1];
    st.querySelectorAll('canvas[data-p]').forEach(cv => {
      const a = AX[+cv.dataset.p], W = N[a.w], H = N[a.h];
      if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
      cv.style.aspectRatio = `${W * va[a.w]} / ${H * va[a.h]}`;
      const g = cv.getContext('2d'), im = g.createImageData(W, H), px = im.data, base = S.pos[a.d] * step[a.d];
      const pr = S.prob, alpha = S.over, pc = Math.round(255 * ((V.cloud || {}).thr || 0));
      for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
        const k = base + v * step[a.h] + u * step[a.w], m = S.map[k], q = (v * W + u) * 4;
        let r = m, gg = m, b = m;
        if (pr && pr[k] > pc) { const p = pr[k], c = RAMP256[Math.round(255 * (p - pc) / (255 - pc))], f = alpha * Math.min(1, 0.3 + (p - pc) / 120); r = m + (c[0] - m) * f; gg = m + (c[1] - m) * f; b = m + (c[2] - m) * f; }
        px[q] = r; px[q + 1] = gg; px[q + 2] = b; px[q + 3] = 255;
      }
      g.putImageData(im, 0, 0);
      g.strokeStyle = 'rgba(255,255,255,.35)'; g.lineWidth = Math.max(1, W / 300);
      g.beginPath(); g.moveTo(S.pos[a.w] + 0.5, 0); g.lineTo(S.pos[a.w] + 0.5, H); g.moveTo(0, S.pos[a.h] + 0.5); g.lineTo(W, S.pos[a.h] + 0.5); g.stroke();
      if (S.vis.peaks && S.cloud) {                       // peaks within +-2 preview voxels of the slice
        const c = S.cloud, dd = [2, 1, 0][a.d];   // a.d: the normal in (z, y, x) numbering; the cloud holds x y z
        // positions (A) have the centre of the map's voxel 0 at 0, so a preview voxel's first edge lies half a map voxel below 0
        const half = M.apix / 2, tol = 2 * va[a.d], at = (S.pos[a.d] + 0.5) * va[a.d] - half;
        g.lineWidth = Math.max(1, W / 140);
        for (let i = 0; i < c.n; i++) {
          if (c.sc[i] < S.minScore * 255) continue;
          const d = c.xyz[3 * i + dd]; if (Math.abs(d - at) > tol) continue;
          const u = (c.xyz[3 * i + [2, 1, 0][a.w]] + half) / va[a.w], v = (c.xyz[3 * i + [2, 1, 0][a.h]] + half) / va[a.h];
          g.strokeStyle = `rgb(${RAMP256[c.sc[i]]})`; g.beginPath(); g.arc(u, v, Math.max(1.5, W / 90), 0, 6.3); g.stroke();
        }
      }
      const i = +cv.dataset.p;
      const lab = st.querySelector(`[data-v="${i}"]`); if (lab) lab.textContent = `${((S.pos[a.d] + 0.5) * va[a.d] - M.apix / 2).toFixed(0)} Å`;
    });
    const sl = V.slices || {};
    if ($('#sv-p0')) { const t = (V.cloud || {}).thr; $('#sv-p0').textContent = t != null ? t.toFixed(2) : '0'; $('#sv-p1').textContent = t != null ? `(below ${t.toFixed(2)}, the detector's peak threshold: not coloured)` : ''; }
    $('#sv-sn').textContent = `Preview ${nx} × ${ny} × ${nz} voxels of ${va[2].toFixed(1)} Å (the map pooled by its mean, the probability by its maximum).` +
      (sl.partial && sl.tiles && sl.tiles[1] ? ` Detector tiles run: ${sl.tiles[0].toLocaleString()} of ${sl.tiles[1].toLocaleString()}; the probability fills in as they finish.` : '') +
      (sl.searched && V.map.hand ? ` Map shown: ${sl.searched === 'mirrored' ? 'its mirror image' : 'as given'}.` : '');
  };

  // ---------------------------------------------------------------------------------------------------- 3D
  let cvs = null, pending = 0, dragging = false, ctx = null, size = [0, 0];
  const build3d = () => {
    const V = S.V, M = V.map; if (!M || !S.cloud) return;
    if (!cvs) {
      $('#sv-3d').innerHTML = `<canvas id="sv-cv" aria-label="the called C-alphas, the candidate links and the traced chains" tabindex="0"></canvas>
        <div class="sv-ctl"><label><input type="checkbox" data-l="points" checked> peaks</label><label><input type="checkbox" data-l="links" checked> candidate links</label>
          <label><input type="checkbox" data-l="chains" checked> chains</label><label><input type="checkbox" data-l="pruned" checked> pruned fragments</label>
          <button type="button" class="quiet" id="sv-home">Reset view</button></div>
        <div class="sv-ctl"><label>Peaks from score <input type="range" id="sv-ms" min="0" max="99" value="0"><b id="sv-msv"></b></label>
          <label>Links from probability <input type="range" id="sv-ml" min="0" max="99" value="${S.minLink * 100}"><b id="sv-mlv"></b></label></div>
        <div class="sv-leg"><span>peak score</span> <span id="sv-lo"></span><span class="sv-ramp" style="background:${RAMP_CSS}"></span><span>1</span>
          <span style="margin-left:10px">link probability: the same colours</span><span style="margin-left:10px">chains: one colour each</span></div>
        <p class="sv-note" id="sv-3s"></p><p class="sv-note">Drag to turn, scroll to zoom, shift + drag to move, double click to reset.</p>`;
      cvs = $('#sv-cv'); ctx = cvs.getContext('2d');
      st.querySelectorAll('[data-l]').forEach(c => c.onchange = () => { S.vis[c.dataset.l] = c.checked; draw3d(); });
      $('#sv-ms').oninput = e => { S.minScore = Math.max(S.V.cloud.thr || 0, +e.target.value / 100); draw3d(); label3d(); };
      $('#sv-ml').oninput = e => { S.minLink = +e.target.value / 100; draw3d(); label3d(); };
      $('#sv-home').onclick = cvs.ondblclick = () => { S.cam = {yaw: -0.6, pitch: 0.5, zoom: 1, px: 0, py: 0}; draw3d(); };
      let last = null;
      cvs.onpointerdown = e => { cvs.setPointerCapture(e.pointerId); last = [e.clientX, e.clientY, e.shiftKey || e.button === 2]; dragging = true; };
      cvs.onpointermove = e => { if (!last) return; const dx = e.clientX - last[0], dy = e.clientY - last[1]; last[0] = e.clientX; last[1] = e.clientY;
        if (last[2]) { S.cam.px += dx; S.cam.py += dy; } else { S.cam.yaw += dx * 0.01; S.cam.pitch = Math.max(-1.55, Math.min(1.55, S.cam.pitch + dy * 0.01)); } draw3d(); };
      cvs.onpointerup = cvs.onpointercancel = () => { last = null; dragging = false; draw3d(); };
      cvs.onwheel = e => { e.preventDefault(); S.cam.zoom = Math.max(0.2, Math.min(40, S.cam.zoom * Math.exp(-e.deltaY * 0.0015))); dragging = true; draw3d(); clearTimeout(S._w); S._w = setTimeout(() => { dragging = false; draw3d(); }, 150); };
      S.minScore = V.cloud.thr || 0;
      $('#sv-ms').min = String(Math.floor(100 * (V.cloud.thr || 0)));
    }
    label3d(); draw3d();
  };
  const label3d = () => { const V = S.V; if (!$('#sv-msv')) return; $('#sv-msv').textContent = S.minScore.toFixed(2); $('#sv-mlv').textContent = S.minLink.toFixed(2); $('#sv-lo').textContent = (V.cloud && V.cloud.thr != null ? V.cloud.thr : 0).toFixed(2); };
  const draw3d = () => { if (pending) return; pending = requestAnimationFrame(() => { pending = 0; paint3d(); }); };
  const paint3d = () => {
    const V = S.V, M = V.map; if (!cvs || !M || !S.cloud) return;
    const dpr = window.devicePixelRatio || 1, W = cvs.clientWidth, H = cvs.clientHeight;
    if (cvs.width !== Math.round(W * dpr) || cvs.height !== Math.round(H * dpr)) { cvs.width = Math.round(W * dpr); cvs.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    const box = M.shape.map((n, i) => n * M.apix);                       // z y x in A
    const cx = box[2] / 2, cy = box[1] / 2, cz = box[0] / 2, R = Math.hypot(box[0], box[1], box[2]) / 2;
    const sc = Math.min(W, H) / (2 * R) * 1.7 * S.cam.zoom;
    const cyw = Math.cos(S.cam.yaw), syw = Math.sin(S.cam.yaw), cp = Math.cos(S.cam.pitch), sp = Math.sin(S.cam.pitch);
    const proj = (x, y, z, out, k) => {                                  // yaw about y, then pitch about x; depth: toward the viewer positive
      const X = x - cx, Y = y - cy, Z = z - cz;
      const x1 = cyw * X + syw * Z, z1 = -syw * X + cyw * Z, y2 = cp * Y - sp * z1, z2 = sp * Y + cp * z1;
      out[k] = W / 2 + S.cam.px + x1 * sc; out[k + 1] = H / 2 + S.cam.py + y2 * sc; out[k + 2] = z2;
    };
    // the bounding box
    ctx.strokeStyle = 'rgba(255,255,255,.18)'; ctx.lineWidth = 1;
    const corners = [], t = [0, 0, 0];
    for (let i = 0; i < 8; i++) { proj((i & 1) * box[2], ((i >> 1) & 1) * box[1], ((i >> 2) & 1) * box[0], t, 0); corners.push([t[0], t[1]]); }
    ctx.beginPath(); [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([a, b]) => { ctx.moveTo(corners[a][0], corners[a][1]); ctx.lineTo(corners[b][0], corners[b][1]); }); ctx.stroke();
    const tmp = new Float32Array(3), fast = dragging;
    let nl = 0, np = 0, nc = 0;
    if (S.vis.links && S.graph) {                                        // candidate links, binned by probability
      const g = S.graph, bins = Array.from({length: 12}, () => []);
      const stride = fast ? Math.max(1, Math.floor(g.n / 25000)) : 1;
      for (let i = 0; i < g.n; i += stride) { if (g.p[i] < S.minLink * 255) continue; bins[Math.min(11, Math.floor(g.p[i] / 256 * 12))].push(i); }
      ctx.lineWidth = 1;
      bins.forEach((ix, b) => { if (!ix.length) return; ctx.strokeStyle = `rgba(${RAMP256[Math.round((b + 0.5) / 12 * 255)]},${0.25 + 0.5 * b / 11})`; ctx.beginPath();
        for (const i of ix) { proj(g.xyz[6 * i], g.xyz[6 * i + 1], g.xyz[6 * i + 2], tmp, 0); ctx.moveTo(tmp[0], tmp[1]); proj(g.xyz[6 * i + 3], g.xyz[6 * i + 4], g.xyz[6 * i + 5], tmp, 0); ctx.lineTo(tmp[0], tmp[1]); }
        ctx.stroke(); nl += ix.length; });
    }
    if (S.vis.points) {
      const c = S.cloud, bins = Array.from({length: 16}, () => []);
      const stride = fast ? Math.max(1, Math.floor(c.n / 20000)) : 1;
      for (let i = 0; i < c.n; i += stride) if (c.sc[i] >= S.minScore * 255) bins[Math.min(15, c.sc[i] >> 4)].push(i);
      const sz = Math.max(1.6, Math.min(4, sc * 0.9));
      bins.forEach((ix, b) => { if (!ix.length) return; ctx.fillStyle = `rgb(${RAMP256[Math.min(255, b * 16 + 8)]})`;
        for (const i of ix) { proj(c.xyz[3 * i], c.xyz[3 * i + 1], c.xyz[3 * i + 2], tmp, 0); ctx.fillRect(tmp[0] - sz / 2, tmp[1] - sz / 2, sz, sz); } np += ix.length; });
    }
    if (S.chains && (S.vis.chains || S.vis.pruned)) {
      const C = S.chains, ids = (V.chains || {}).ids || [], kept = (V.chains || {}).pieces || 0, cmap = {};
      for (let p = 0; p < C.P; p++) {
        const pruned = p >= kept; if (pruned ? !S.vis.pruned : !S.vis.chains) continue;
        const id = ids[p] || ''; if (!pruned && !(id in cmap)) cmap[id] = CHAIN_COL[Object.keys(cmap).length % CHAIN_COL.length];
        ctx.strokeStyle = pruned ? 'rgba(200,200,200,.7)' : cmap[id]; ctx.lineWidth = pruned ? 1 : 2.2; ctx.setLineDash(pruned ? [3, 3] : []);
        ctx.beginPath();
        for (let k = C.starts[p]; k < C.starts[p + 1]; k++) { proj(C.xyz[3 * k], C.xyz[3 * k + 1], C.xyz[3 * k + 2], tmp, 0); k === C.starts[p] ? ctx.moveTo(tmp[0], tmp[1]) : ctx.lineTo(tmp[0], tmp[1]); }
        ctx.stroke(); nc += C.starts[p + 1] - C.starts[p];
      }
      ctx.setLineDash([]);
    }
    const cl = V.cloud || {}, gr = V.graph || {};
    $('#sv-3s').textContent = `Drawn: ${np.toLocaleString()} peaks${cl.n_total > cl.n ? ` (the ${cl.n.toLocaleString()} highest of ${cl.n_total.toLocaleString()})` : ''}` +
      (S.graph ? `, ${nl.toLocaleString()} links${gr.n_total > gr.n ? ` (the ${gr.n.toLocaleString()} most probable of ${gr.n_total.toLocaleString()})` : ''}` : '') +
      (S.chains ? `, ${nc.toLocaleString()} residues in ${(V.chains || {}).pieces} traced pieces${(V.chains || {}).pruned ? ` and ${(V.chains || {}).pruned} pruned fragments` : ''}` : '') + '. Frame: ' + (V.map.hand === 'mirrored' ? 'the map\'s mirror image.' : 'the map as given.');
    $('#sv-3dn').textContent = `${(cl.n_total || 0).toLocaleString()} peaks${gr.n_total ? ` · ${gr.n_total.toLocaleString()} links` : ''}${(V.chains || {}).residues ? ` · ${V.chains.residues.toLocaleString()} residues traced` : ''}`;
  };

  // ---------------------------------------------------------------------------------------------------- the loop
  const render = async () => {
    drawStages(); drawFacts();
    if (S.V.map && S.map) buildSlices();
    if (S.cloud) build3d();
    const e = Object.values(S.errs)[0];
    if (e) $('#sv-act').textContent += ` (a preview file could not be read: ${e})`;
  };
  const tickLog = async () => {
    if (!o.running || !S.V || !S.V.running) return;
    try {
      const d = await o.api(`/api/project/log?job=${encodeURIComponent(name)}&offset=${S.logOff}`);
      if (d && d.text) { S.log = (S.log + d.text).split('\n').slice(-200).join('\n'); S.logOff = d.offset;
        S.lastLine = S.log.trimEnd().split('\n').pop().replace(/^\S+ \S+ /, '').slice(0, 160);
        if (S.V && S.V.running && !S.V.activity && $('#sv-act')) $('#sv-act').textContent = S.lastLine;
        const pre = $('#sv-log'); if (pre) { pre.textContent = S.log.trimEnd().split('\n').slice(-14).map(l => l.replace(/^\S+ \S+ /, '')).join('\n'); pre.scrollTop = pre.scrollHeight; } }
    } catch (e) { /* the next tick */ }
  };
  const tick = async () => {
    if (S.stop || (o.alive && !o.alive()) || !document.contains(st)) return;
    let again = true;
    try {
      const V = await o.api(`/api/project/structor/view?job=${encodeURIComponent(name)}`);
      if (V && V.stages) {
        const was = S.V && S.V.updated;
        S.V = V;
        if (V.updated !== was || Object.keys(S.errs).length) { await load(); await render(); }
        if (!V.running && V.status !== 'running') again = false;      // (the view closes a moment before the job's status does)
      } else if (!o.running) { $('#sv-act').textContent = 'No stage results were written for this job.'; again = false; }
      await tickLog();
    } catch (e) { /* the next tick tries again */ }
    if (again) S._t = setTimeout(tick, o.every || 2000);
    else if (o.reload && o.running) o.reload();
  };
  st._structorview = {get state() { return S; }, stop: () => { S.stop = true; clearTimeout(S._t); if (S.fsl) document.removeEventListener('fullscreenchange', S.fsl); }, tick};
  tick();
  return st._structorview;
}

window.CelerisStructorView = {mount};
})();
