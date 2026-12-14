// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Membranes on the tomogram page (a MembraneSegment job; data from membranes.py through tomoview_api.py): a side panel
// (show / hide, the threshold - automatic or the user's - applied to this series or every series of the job, the
// membranes with their areas), each slice's membranes as a coloured overlay (membranes.png in the view volume's grid)
// and points on them in the 3D view. tomoview.js calls it in four places: panel html, bind, slice overlay, 3D points.
//   const m = await CelerisTomoMem.create({job, ts, api, q, url, redraw, alive})  -> null for other jobs
//   m.html  m.bind(host)  m.image(axis, index, thick) -> Promise<img> | null  m.draw3d(g, proj, behind)
(function () {
  'use strict';
  const PAL = ['#3CCFE0', '#F2B33D', '#E5484D', '#3FB37F', '#9D7AE5', '#EC835A', '#5B8DEF', '#D16BA5', '#8BC34A', '#C0A16B'];
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem('celeris-tomo-mem-' + k); localStorage.setItem('celeris-tomo-mem-' + k, v); } catch (e) { return null; } };
  const loadImg = src => new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = bad; im.src = src; });

  async function create(o) {
    let info = await o.api(o.q('membranes', {ts: o.ts})).catch(() => null);
    if (!info || !info.job) return null;
    const st = {on: store('on') !== '0', alpha: +(store('alpha') ?? 0.55), pts: null, cache: new Map()};
    const m = {
      get on() { return st.on; },
      alpha: () => st.alpha,
      html: '',
      image(axis, index, thick) {
        if (!st.on || !info.series) return null;
        const key = `${axis}|${index}|${thick}|${info.rev}`;
        if (!st.cache.has(key)) {
          st.cache.set(key, loadImg(o.url('membranes.png', {ts: o.ts, axis, index, thick, rev: info.rev})).catch(() => null));
          if (st.cache.size > 300) st.cache.delete(st.cache.keys().next().value);
        }
        return st.cache.get(key);
      },
      async points() {
        if (st.pts && st.pts.rev === info.rev) return st.pts;
        const p = await o.api(o.q('membranes3d', {ts: o.ts})).catch(() => ({n: 0}));
        p.rev = info.rev; st.pts = p; return p;
      },
      draw3d(g, proj, behind) {                       // points on the membranes, faint behind the surface
        if (!st.on || !st.pts || !st.pts.n) { if (st.on && !st.pts) m.points().then(() => o.redraw()); return; }
        const P = st.pts;
        for (let i = 0; i < P.n; i++) {
          const p = proj(P.xyz[i]); if (!p) continue;
          g.globalAlpha = behind(p) ? 0.12 : 0.8;
          g.fillStyle = PAL[(P.lab[i] - 1) % PAL.length];
          g.fillRect(p[0] - 1, p[1] - 1, 2, 2);
        }
        g.globalAlpha = 1;
      },
    };
    const listHtml = () => !info.series ? '<div class="muted">no membranes of this series in this job</div>'
      : `<div class="muted" style="font-size:12px;margin:4px 0">${info.membranes.length} membranes, ${Math.round(info.area_nm2).toLocaleString()} nm² (one side)` +
        `${info.wedge_area_share != null ? ` · ${Math.round(100 * info.wedge_area_share)} % of their area faces the missing wedge (±${Math.round(info.max_tilt)}° tilts: tops and bottoms are weak or missing)` : ''}</div>` +
        `<table class="tn">${info.membranes.slice(0, 40).map(r => `<tr><td><span style="color:${PAL[(r.membrane - 1) % PAL.length]}">●</span> ${r.membrane}</td><td>${Math.round(r.area_nm2).toLocaleString()} nm²</td><td title="mean response (noise units)">${(+r.response_mean).toFixed(2)}</td></tr>`).join('')}</table>` +
        (info.membranes.length > 40 ? `<div class="muted">… ${info.membranes.length - 40} more in the job's membranes.csv</div>` : '');
    m.html = `<div class="panel" id="tmem"><h3>Membranes <span class="muted">${esc(info.series || '')}</span></h3>
      <div class="row" style="margin-bottom:6px"><label class="tog" style="margin:0"><input type="checkbox" id="tmemon"> show</label>
        <span style="flex:1"></span><span class="muted" style="font-size:12px">opacity</span><input type="range" id="tmemal" min="0.1" max="1" step="0.05" style="width:90px" aria-label="membrane opacity"></div>
      ${info.series ? `<div class="ctl"><span title="the sheet response (in noise units) a membrane must reach; regions above half of it that reach it are kept">Threshold</span><input type="number" id="tmemth" step="0.01" min="0" style="width:90px"><b id="tmemauto"></b></div>
      <div class="row" style="margin-top:6px;gap:6px;flex-wrap:wrap"><button id="tmemgo" title="label this series again at this threshold (seconds; the response is kept)">Apply to this tomogram</button><button id="tmemall" title="every tomogram of this job at this threshold">Apply to all</button><button id="tmemauto2" title="back to the automatic threshold (from a phase-randomised copy of the tomogram)">Automatic</button></div>
      <div class="muted" id="tmemst" style="font-size:12px;margin-top:4px"></div>` : ''}
      <div id="tmemlist">${listHtml()}</div></div>`;
    m.bind = host => {
      const $ = s => host.querySelector(s);
      if (!$('#tmem')) return;
      $('#tmemon').checked = st.on; $('#tmemon').onchange = e => { st.on = e.target.checked; store('on', st.on ? '1' : '0'); o.redraw(); };
      $('#tmemal').value = st.alpha; $('#tmemal').oninput = e => { st.alpha = +e.target.value; store('alpha', st.alpha); o.redraw(); };
      if (!info.series) return;
      const show = () => { $('#tmemth').value = (+info.threshold).toFixed(3); $('#tmemauto').textContent = info.user ? `auto ${(+info.auto_threshold).toFixed(3)}` : 'automatic'; $('#tmemlist').innerHTML = listHtml(); };
      show();
      const apply = async (all, thr) => {
        host.querySelectorAll('#tmem button').forEach(b => b.disabled = true);
        $('#tmemst').textContent = 'labelling again…';
        try {
          const r = await o.api('/api/project/tomo/membranes/threshold', {job: o.job, ts: all ? null : o.ts, threshold: thr});
          info = await o.api(o.q('membranes', {ts: o.ts}));
          st.cache.clear(); st.pts = null; show();
          $('#tmemst').textContent = `${r.membranes} membranes in the job, ${Math.round(r.area_nm2).toLocaleString()} nm²`;
          o.redraw(true);
        } catch (e) { $('#tmemst').textContent = e.message; }
        host.querySelectorAll('#tmem button').forEach(b => b.disabled = false);
      };
      $('#tmemgo').onclick = () => apply(false, +$('#tmemth').value);
      $('#tmemall').onclick = () => apply(true, +$('#tmemth').value);
      $('#tmemauto2').onclick = () => apply(false, 0);
    };
    return m;
  }
  window.CelerisTomoMem = {create, PAL};
})();
