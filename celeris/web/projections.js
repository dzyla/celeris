// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Generate projections job's page (volproj.py, volproj_api.py): the projections as a gallery of thumbnails (one
// JPEG atlas per 1,024, /api/project/projections/atlas), hover for the angles, click to see one large
// (/api/project/projections/image) with its numbers; the gallery filtered by tilt; beside it the viewing directions
// on a rot / tilt plot (filtered ones dimmed, the chosen one marked; click a point to open it) and the files.
//   CelerisProjections.mount(el, {job, file, withProject, theme, plotLayout, jobForm})
(function () {
'use strict';
const STYLE = `
.pj-hero { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); align-items: start; }
.pj-hero > .hside { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 20rem), 1fr)); gap: var(--gap); align-items: start; }
@container jp (min-width: 60rem) { .pj-hero { grid-template-columns: minmax(0, 1fr) clamp(20rem, 30cqi, 32rem); } .pj-hero > .hside { grid-template-columns: minmax(0, 1fr); } }
.pj-bar { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; font-size: 12.5px; color: var(--ink2); margin: 0 0 10px; }
.pj-bar label { display: inline-flex; align-items: center; gap: 6px; }
.pj-bar input[type=range] { width: clamp(90px, 12cqi, 160px); }
.pj-bar .num { font-variant-numeric: tabular-nums; color: var(--ink); min-width: 2.6em; display: inline-block; text-align: right; }
.pj-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(var(--pj-s, 88px), 1fr)); gap: 4px; max-height: max(320px, calc(var(--hero-h, 700px) - 110px)); overflow: auto; padding-right: 2px; }
.pj-t { position: relative; aspect-ratio: 1; background-color: #000; background-repeat: no-repeat; border-radius: 4px; cursor: pointer; outline: 1px solid transparent; }
.pj-t:hover { outline-color: var(--data); }
.pj-t.on { outline: 2px solid var(--you); outline-offset: -2px; }
.pj-t span { position: absolute; left: 3px; bottom: 2px; font-size: 10px; color: rgba(255,255,255,.75); text-shadow: 0 0 3px #000; pointer-events: none; font-variant-numeric: tabular-nums; }
.pj-more { grid-column: 1 / -1; justify-self: start; margin: 4px 0; }
.pj-tip { position: fixed; z-index: 70; pointer-events: none; background: var(--well); color: var(--ink); border: 1px solid var(--line); border-radius: 6px; padding: 4px 8px; font-size: 12px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.pj-big .pj-img { width: 100%; aspect-ratio: 1; background: #000; border-radius: 6px; display: block; object-fit: contain; }
.pj-big table { width: 100%; font-size: 13px; border-collapse: collapse; margin-top: 8px; font-variant-numeric: tabular-nums; }
.pj-big td { padding: 2px 0; } .pj-big td:first-child { color: var(--ink2); } .pj-big td:last-child { text-align: right; }
.pj-big .btns, .pj-dl .btns { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.pj-ang .plot { height: clamp(220px, 26cqi, 320px); }
.pj-dl p { font-size: 12.5px; color: var(--ink2); margin: 6px 0 0; line-height: 1.45; }
.pj-warn { color: var(--serious, #ec835a); font-size: 12.5px; margin: 6px 0 0; }
`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const f1 = v => typeof v === 'number' ? v.toFixed(1) : '–';
const plotRot = r => ((+r % 360) + 360) % 360;     // rot on a 0-360° axis (sampling.png: rot % 360)
const SIZES = [['S', 64], ['M', 88], ['L', 128]];
const SHOW = 600;              // thumbnails drawn at a time ("Show more" adds as many again)

async function mount(st, o) {
  if (!document.getElementById('pj-style')) {
    const s = document.createElement('style'); s.id = 'pj-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, S = j.summary || {};
  j._heroFigs = (j.files || []).filter(f => /(projections|sampling)(\.light)?\.png$/.test(f.path)).map(f => f.path);
  st.className = 'stage';
  const fdata = (j.files || []).find(f => /projections\.json$/.test(f.path));
  if (!fdata) { st.innerHTML = '<div class="launch">no projections in this job</div>'; return; }
  st.innerHTML = '<div class="launch">loading the projections…</div>';
  let d;
  try { d = await (await fetch(o.file(fdata.path))).json(); } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  const A = d.angles || [], n = A.length, labels = d.labels || null;
  const wp = o.withProject || (u => u);
  const atlas = pg => wp(`/api/project/projections/atlas?job=${encodeURIComponent(j.name)}&page=${pg}`);
  const big = i => wp(`/api/project/projections/image?job=${encodeURIComponent(j.name)}&i=${i}`);
  const fileOf = re => (j.files || []).find(f => re.test(f.path));
  const mrcs = fileOf(/projections\.mrcs$/), star = fileOf(/projections\.star$/);
  const dl = (f, label) => f ? `<a class="chip" href="${o.file(f.path)}&download=1" download="${esc(f.path.split('/').pop())}">${label}</a>` : '';
  let size = 88; try { size = +(localStorage.getItem('celeris-proj-size') || 88) || 88; } catch (e) {}
  let lo = 0, hi = 180, shown = SHOW, sel = 0;
  const warns = S.warnings || [];
  st.innerHTML = `<div class="pj-hero">
      <div class="panel pj-gal"><h3>Projections <span class="muted" id="pjcount"></span></h3>
        <div class="pj-bar">
          <label>tilt from <input type="range" id="pjlo" min="0" max="180" step="1" value="0"><span class="num" id="pjlov">0°</span></label>
          <label>to <input type="range" id="pjhi" min="0" max="180" step="1" value="180"><span class="num" id="pjhiv">180°</span></label>
          <span class="vsw" role="group" aria-label="thumbnail size">${SIZES.map(([k, v]) => `<button type="button" class="chip${v === size ? ' on' : ''}" data-s="${v}">${k}</button>`).join('')}</span>
          <span class="muted">${esc(d.sym)} · box ${d.box} at ${(+d.apix).toFixed(3)} Å/px${S.mask_mode && S.mask_mode !== 'none' ? ` · ${esc(S.mask_mode)} the mask` : ''}${d.inverted ? ' · dark protein' : ''}${d.ctf ? ' · with a CTF' : ''}</span>
        </div>
        <div class="pj-grid" id="pjgrid" tabindex="0" aria-label="projections"></div>
        ${warns.map(w => `<p class="pj-warn">⚠ ${esc(w)}</p>`).join('')}
      </div>
      <aside class="hside" aria-label="the chosen projection, directions and files">
        <div class="panel pj-big" id="pjbig"></div>
        <div class="panel pj-ang"><h3>Viewing directions <span class="muted">rot / tilt · click one to open it</span></h3><div class="plot" id="pjplot"></div></div>
        <div class="panel pj-dl"><h3>Files</h3><div class="btns">${dl(mrcs, 'projections.mrcs')}${dl(star, 'projections.star')}</div>
          <p>The stack (float32) and a RELION .star with each image's rot / tilt / psi. Use the job as <b>Templates from job</b> of a Pick job${d.ctf ? ' (made without a CTF)' : ''}.</p>
</div>
      </aside>
    </div>`;
  const grid = st.querySelector('#pjgrid'), cnt = st.querySelector('#pjcount');
  let tip = document.getElementById('pj-tip');           // one tooltip for every visit of the page
  if (!tip) {
    tip = document.createElement('div'); tip.id = 'pj-tip'; tip.className = 'pj-tip'; document.body.appendChild(tip);
    // gone as soon as the pointer is not on a thumbnail (the gallery redrawn or left under a still pointer)
    const off = ev => { if (!(ev.target && ev.target.closest && ev.target.closest('.pj-t'))) tip.hidden = true; };
    ['mousemove', 'click', 'keydown', 'wheel'].forEach(e => document.addEventListener(e, off, true));
  }
  tip.hidden = true;
  const gone = () => !document.contains(st);
  const cols = d.cols || 32, per = d.per_page || 1024;
  const capOf = i => labels ? labels[i] : `${f1(A[i][0])}° / ${f1(A[i][1])}° / ${f1(A[i][2])}°`;
  let vis = [];
  const filter = () => { vis = []; for (let i = 0; i < n; i++) if (A[i][1] >= lo - 1e-6 && A[i][1] <= hi + 1e-6) vis.push(i); };
  // a thumbnail: its cell of the page's atlas (cols across, ceil(count / cols) rows), as percentages of the tile
  const tile = i => {
    const pg = Math.floor(i / per), k = i % per, r = Math.floor(k / cols), c = k % cols;
    const rows = Math.ceil(Math.min(per, n - pg * per) / cols);
    const px = cols > 1 ? (c / (cols - 1)) * 100 : 0, py = rows > 1 ? (r / (rows - 1)) * 100 : 0;
    return `<div class="pj-t${i === sel ? ' on' : ''}" data-i="${i}" style="background-image:url('${atlas(pg)}');background-size:${cols * 100}% ${rows * 100}%;background-position:${px}% ${py}%"><span>${i + 1}</span></div>`;
  };
  const drawGrid = () => {
    st.querySelector('.pj-hero').style.setProperty('--pj-s', size + 'px');
    const show = vis.slice(0, shown);
    tip.hidden = true;
    // "Show more" is the grid's last cell: inside the panel that scrolls, so it never sits below the window
    grid.innerHTML = show.map(tile).join('') + (vis.length > show.length ? '<button type="button" class="quiet pj-more" id="pjmore">Show more</button>' : '');
    cnt.textContent = `${vis.length.toLocaleString()} of ${n.toLocaleString()}${vis.length > show.length ? ` · ${show.length.toLocaleString()} drawn` : ''} · hover for the angles, click to open`;
    const more = grid.querySelector('#pjmore');
    if (more) more.onclick = () => { shown += SHOW; drawGrid(); };
  };
  grid.addEventListener('mousemove', ev => {
    const el = ev.target.closest('.pj-t'); if (!el) { tip.hidden = true; return; }
    const i = +el.dataset.i;
    tip.textContent = `#${i + 1} · ${labels ? labels[i] + ' · ' : ''}rot ${f1(A[i][0])}° · tilt ${f1(A[i][1])}° · psi ${f1(A[i][2])}°`;
    tip.hidden = false;
    const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + 'px'; tip.style.top = (ev.clientY + 16) + 'px';
  });
  grid.addEventListener('mouseleave', () => { tip.hidden = true; });
  grid.addEventListener('click', ev => { const el = ev.target.closest('.pj-t'); if (el) { tip.hidden = true; choose(+el.dataset.i); } });
  grid.addEventListener('keydown', ev => {
    const k = vis.indexOf(sel);
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
      ev.preventDefault();
      const nk = Math.max(0, Math.min(vis.length - 1, k + (ev.key === 'ArrowRight' ? 1 : -1)));
      if (vis[nk] !== undefined) choose(vis[nk], true);
    }
  });
  const step = dir => { const k = vis.indexOf(sel); const nk = k < 0 ? 0 : Math.max(0, Math.min(vis.length - 1, k + dir)); if (vis[nk] !== undefined) choose(vis[nk], true); };
  const choose = (i, scroll) => {
    sel = i;
    grid.querySelectorAll('.pj-t.on').forEach(el => el.classList.remove('on'));
    const el = grid.querySelector(`.pj-t[data-i="${i}"]`);
    if (el) { el.classList.add('on'); if (scroll) el.scrollIntoView({block: 'nearest'}); }
    const a = A[i] || [0, 0, 0];
    st.querySelector('#pjbig').innerHTML = `<h3>Projection ${i + 1} <span class="muted">of ${n.toLocaleString()}${labels ? ' · ' + esc(labels[i]) : ''}</span></h3>
      <img class="pj-img" src="${big(i)}" alt="projection ${i + 1}">
      <table><tr><td>rot · tilt · psi</td><td>${f1(a[0])}° · ${f1(a[1])}° · ${f1(a[2])}°</td></tr>
      <tr><td>image in the stack</td><td>${String(i + 1).padStart(6, '0')}@projections.mrcs</td></tr></table>
      <div class="btns"><button type="button" id="pjprev" title="previous (←)">‹ Previous</button><button type="button" id="pjnext" title="next (→)">Next ›</button>${o.jobForm && !d.ctf ? '<button type="button" id="pjpick" title="a Pick job with these projections as its templates">Pick with these templates…</button>' : ''}</div>`;
    st.querySelector('#pjprev').onclick = () => step(-1);
    st.querySelector('#pjnext').onclick = () => step(1);
    const pk = st.querySelector('#pjpick');
    if (pk) pk.onclick = () => o.jobForm('Pick', {templates: j.id, __from: j.id});
    drawPlot();
  };
  // the directions: Plotly when it loads, else the job's own figure
  const P = window.CelerisPlots ? await window.CelerisPlots.plotly().catch(() => null) : null;
  const css = nm => getComputedStyle(document.documentElement).getPropertyValue(nm).trim();
  let plotted = false;
  const drawPlot = () => {
    const host = st.querySelector('#pjplot'); if (!host || gone()) return;
    if (!P) {
      const f = fileOf(/sampling\.png$/);
      if (f && !host.querySelector('img')) host.innerHTML = `<img src="${o.file(f.path)}" alt="viewing directions" style="width:100%">`;
      return;
    }
    const T = o.theme, inV = new Set(vis);
    // rot on the plot's 0-360° axis as sampling.png draws it (a listed -90° is 270°); the table keeps the angles given
    const pts = (keep) => { const x = [], y = [], c = []; for (let i = 0; i < n; i++) if (inV.has(i) === keep) { x.push(plotRot(A[i][0])); y.push(A[i][1]); c.push(i); } return {x, y, c}; };
    const a = pts(true), b = pts(false);
    const tr = [
      {type: 'scattergl', mode: 'markers', x: b.x, y: b.y, customdata: b.c, marker: {size: 5, color: T.ink3, opacity: 0.35}, name: 'filtered out',
        hovertemplate: '#%{customdata}<br>rot %{x:.1f}°, tilt %{y:.1f}°<extra></extra>'},
      {type: 'scattergl', mode: 'markers', x: a.x, y: a.y, customdata: a.c, marker: {size: 6, color: css('--s1') || T.series[0]}, name: 'shown',
        hovertemplate: '#%{customdata}<br>rot %{x:.1f}°, tilt %{y:.1f}°<extra></extra>'},
      {type: 'scatter', mode: 'markers', x: [plotRot(A[sel][0])], y: [A[sel][1]], hoverinfo: 'skip', showlegend: false,
        marker: {symbol: 'circle-open', size: 16, line: {width: 2.5}, color: css('--you') || '#F2B33D'}}];
    tr[0].customdata = b.c.map(i => i + 1); tr[1].customdata = a.c.map(i => i + 1);
    const lay = o.plotLayout(T, '', {height: host.clientHeight || 260, margin: {l: 46, r: 8, t: 6, b: 38}, showlegend: false,
      xaxis: {title: {text: 'rot (°)'}, range: [-5, 365], dtick: 90}, yaxis: {title: {text: 'tilt (°)'}, range: [182, -2], dtick: 45}});
    P.react(host, tr, lay, {displaylogo: false, responsive: true, displayModeBar: false});
    if (!plotted) { host.on('plotly_click', ev => { const p = ev.points && ev.points[0]; if (p && p.customdata !== undefined) choose(+p.customdata - 1, true); }); plotted = true; }
  };
  const loI = st.querySelector('#pjlo'), hiI = st.querySelector('#pjhi');
  const onRange = () => {
    lo = Math.min(+loI.value, +hiI.value); hi = Math.max(+loI.value, +hiI.value);
    st.querySelector('#pjlov').textContent = lo + '°'; st.querySelector('#pjhiv').textContent = hi + '°';
    filter(); shown = SHOW; drawGrid(); drawPlot();
  };
  loI.oninput = onRange; hiI.oninput = onRange;
  st.querySelectorAll('.pj-bar [data-s]').forEach(b => b.onclick = () => {
    size = +b.dataset.s; try { localStorage.setItem('celeris-proj-size', String(size)); } catch (e) {}
    st.querySelectorAll('.pj-bar [data-s]').forEach(x => x.classList.toggle('on', x === b)); drawGrid();
  });
  filter(); drawGrid(); choose(0);
}
window.CelerisProjections = {mount, plotRot};
})();
