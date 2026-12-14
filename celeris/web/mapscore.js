// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The MapScore job's page (mapscore.py, mapscore_api.py): particles scored against a map vs phase-randomised controls.
// Move the threshold on the histogram, drop 2D classes, look at particles either side of it, and keep the particles
// (or the removed ones) as a Select job.
//   CelerisMapScore.mount(el, {job, api, css, theme, plotLayout, open})   job: the job record; api(url, body?) -> JSON;
//   open(name): reload the job list and show that job
(function () {
'use strict';
const STYLE = `
.ms { display: flex; flex-direction: column; gap: 12px; }
.ms-bar { position: sticky; top: 0; z-index: 4; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; background: var(--surface);
  border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; }
.ms-bar .sum { font-size: 14.5px; flex: 1 1 340px; min-width: 0; } .ms-bar .sum b { font-size: 16px; }
.ms-bar .sum .k { color: var(--data); } .ms-bar .sum .r { color: var(--bad); }
.ms-wait { background: var(--you-dim); color: var(--you); border-radius: 10px; padding: 8px 12px; font-size: 13px; }
.ms-grid { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 12px; align-items: start; }
@media (max-width: 1100px) { .ms-grid { grid-template-columns: 1fr; } }
.ms-card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; min-width: 0; }
.ms-card h3 { margin: 0 0 6px; font-size: 13px; font-weight: 600; color: var(--ink); display: flex;
  justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.ms-card h3 .muted { text-transform: none; letter-spacing: 0; font-size: 12px; }
.ms-th { display: flex; align-items: center; gap: 10px; margin-top: 6px; flex-wrap: wrap; }
.ms-th input[type=range] { flex: 1 1 220px; }
.ms-th .v { font-weight: 600; color: var(--you); min-width: 68px; }
.ms-kpi { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.ms-kpi div { background: var(--well); border-radius: 8px; padding: 7px 9px; }
.ms-kpi .v { font-size: 18px; font-weight: 600; color: var(--ink); } .ms-kpi .c { font-size: 11.5px; color: var(--ink3); line-height: 1.3; }
.ms-kpi .v.k { color: var(--data); } .ms-kpi .v.r { color: var(--bad); }
.ms-note { color: var(--ink2); font-size: 12.5px; line-height: 1.45; margin-top: 8px; }
.ms-btns { display: flex; flex-direction: column; gap: 6px; margin-top: 10px; }
.ms-tools { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; font-size: 12.5px; color: var(--ink2); }
.ms-tools input[type=range] { width: 140px; }
.ms-gal { display: grid; grid-template-columns: repeat(auto-fill, minmax(var(--cell, 112px), 1fr)); gap: 8px; max-height: 62vh; overflow-y: auto;
  background: #000; border-radius: 10px; padding: 8px; }
.ms-gal .cls .kb { position: absolute; left: 0; right: 0; top: 0; height: 4px; background: rgba(255,255,255,.12); }
.ms-gal .cls .kb i { display: block; height: 100%; background: var(--data); }
.ms-gal .cls.drop { opacity: .4; border-color: var(--bad); }
.ms-gal .cls.drop::after { content: "✕"; position: absolute; top: 7px; right: 6px; width: 20px; height: 20px; border-radius: 50%; background: var(--bad);
  color: #fff; font-size: 12px; text-align: center; line-height: 20px; font-weight: 700; }
.ms-gal .cls .pr { position: absolute; top: 8px; left: 6px; font-size: 10.5px; padding: 0 5px; border-radius: 999px; background: rgba(12,163,12,.75); color: #fff; }
.ms-ex { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
@media (max-width: 1100px) { .ms-ex { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.ms-ex h4 { margin: 0 0 6px; font-size: 12.5px; font-weight: 600; color: var(--ink2); }
.ms-ex h4.r { color: var(--bad); } .ms-ex h4.k { color: var(--data); }
.ms-ex .t { display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 4px; }
.ms-ex figure { margin: 0; } .ms-ex img { width: 100%; display: block; aspect-ratio: 1; border-radius: 4px; background: #000; }
.ms-ex figcaption { font-size: 10.5px; color: var(--ink3); text-align: center; line-height: 1.25; margin-top: 1px; }
.ms-plot { width: 100%; }
.ms-links a { margin-right: 10px; display: inline-block; overflow-wrap: anywhere; }
`;
const fmtN = v => (+v).toLocaleString();
const pct = (a, b) => (100 * a / Math.max(b, 1)).toFixed(1) + ' %';

async function mount(st, o) {
  if (!document.getElementById('ms-style')) {
    const s = document.createElement('style'); s.id = 'ms-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  const j = o.job, api = o.api, css = o.css;
  st.className = 'stage';
  st.innerHTML = '<div class="launch">loading the scores…</div>';
  let d;
  try { d = await api('/api/project/mapscore/state?job=' + encodeURIComponent(j.name)); }
  catch (e) { st.innerHTML = `<div class="warn err">${esc(e.message)}</div>`; return; }
  if (!st.isConnected) return;
  const E = d.edges, nb = d.particles.length, nC = d.controls.reduce((a, b) => a + b, 0);
  const centre = i => 0.5 * (E[i] + E[i + 1]);
  const nearest = z => { let b = 0; for (let i = 0; i < E.length; i++) if (Math.abs(E[i] - z) < Math.abs(E[b] - z)) b = i; return Math.min(b, nb - 1); };
  const def = nearest(d.threshold);
  let ti = def, sortBy = 'kept', lp = 20, seed = 0;
  const drop = new Set();
  const hasCls = d.classes.length > 0;
  const sumFrom = (a, i) => { let s = 0; for (let k = i; k < a.length; k++) s += a[k]; return s; };
  const above = i => sumFrom(d.particles, i);
  const keptOf = c => sumFrom(c.counts, ti);
  st.innerHTML = `<div class="ms">
    ${d.waiting_select.length ? `<div class="ms-wait"><b>${d.waiting_select.map(esc).join(', ')}</b> waits for this choice: Keep fills it, and the jobs queued on it start.</div>` : ''}
    <div class="ms-bar"><div class="sum" id="ms-sum"></div>
      <button class="quiet" id="ms-def" title="the threshold that ${(100 * d.fpr).toFixed(0)} % of the controls reach">Default</button>
      <button class="quiet" id="ms-rej" title="a Select job of the particles this choice removes: classify or refine them to see what they are">Keep the removed ones</button>
      <button class="${d.waiting_select.length ? 'you' : 'go'}" id="ms-keep">Keep these particles</button></div>
    <div class="ms-grid">
      <div class="ms-card"><h3>Scores <span class="muted">particles vs structureless controls · click the plot or move the slider</span></h3>
        <div id="ms-hist" class="ms-plot"></div>
        <div class="ms-th"><span>Keep particles scoring at least</span><input type="range" id="ms-thr" min="0" max="${nb - 1}" step="1" value="${ti}"
          aria-label="threshold"><span class="v" id="ms-thv"></span>
          <label class="muted"><input type="checkbox" id="ms-log"> log scale</label></div></div>
      <div class="ms-card"><h3>At this threshold</h3><div class="ms-kpi" id="ms-kpi"></div>
        <div class="ms-note" id="ms-why"></div>
        <div class="ms-note">Score z: how far the particle's match to the map${d.decoy ? ' (minus its match to a structureless decoy of the same size)' : ''} lies
          above the controls - its own image with the phases scrambled - in their standard deviations. ${d.res_a ? `Compared to ${d.res_a} Å: ` : ''}
          particle-like density tells from ice, carbon and noise; it does not tell one conformation from another.</div>
        ${d.selects.length ? `<div class="ms-note ms-links">Made from it: ${d.selects.map(n => `<a href="#" data-j="${esc(n)}">${esc(n)}</a>`).join('')}</div>` : ''}</div>
    </div>
    ${hasCls ? `<div class="ms-card"><h3>2D classes of ${esc(d.class_job)} <span class="muted">bar and % : the share of each class above the threshold · click a class to drop all of it · ★ proposed: the map supports it well above chance</span></h3>
      <div class="ms-tools"><span class="seg" role="group" aria-label="sort the classes"><button data-s="kept" class="on">share kept</button><button data-s="size">size</button><button data-s="num">number</button></span>
        <button class="quiet" data-a="none">Drop none</button>${d.classes.some(c => c.proposed) ? '<button class="quiet" data-a="prop">Drop the classes not proposed</button>' : ''}
        <label>Drop classes under <input type="range" id="ms-cq" min="0" max="100" step="1" value="0"> <b id="ms-cqv">0 %</b> kept</label>
        <span id="ms-csum" style="margin-left:auto"></span></div>
      <div class="ms-gal" id="ms-gal"></div></div>` : ''}
    <div class="ms-card"><h3>What the threshold removes <span class="muted">particles low-passed to <select id="ms-lp" aria-label="low-pass">${[0, 10, 15, 20, 30].map(v => `<option value="${v}" ${v === lp ? 'selected' : ''}>${v ? v + ' Å' : 'none'}</option>`).join('')}</select>
      <button class="quiet" id="ms-more">other particles</button></span></h3><div class="ms-ex" id="ms-ex">${window.skeleton ? skeleton('Loading examples', 'lines') : '<div class="muted">loading…</div>'}</div></div>
    <div class="ms-card"><h3>Micrographs <span class="muted" id="ms-msum"></span></h3><div id="ms-mics" class="ms-plot"></div></div>
  </div>`;
  const q = s => st.querySelector(s);
  let P = null;
  const plotly = async () => P || (P = await CelerisPlots.plotly());

  // ---------------------------------------------------------------- the histogram and the numbers
  const drawHist = async () => {
    const Pl = await plotly(), T = o.theme, x = d.particles.map((_, i) => centre(i)), log = q('#ms-log').checked;
    const thr = E[ti], w = E[1] - E[0];
    const tr = [{type: 'bar', x, y: d.particles, width: w, name: 'particles (kept / removed)', marker: {color: x.map(v => v >= thr ? css('--s1') : css('--bad'))}, opacity: 0.8,
                 customdata: d.p_real.map(v => v == null ? '–' : (+v).toFixed(2)), hovertemplate: 'z %{x:.2f}: %{y} particles, P(real) %{customdata}<extra></extra>'},
                {type: 'scatter', mode: 'lines', x, y: d.controls, name: 'controls (phases scrambled)', line: {color: T.ink, width: 1.4, shape: 'hvh'},
                 hovertemplate: 'z %{x:.2f}: %{y} controls<extra></extra>'}];
    const L = o.plotLayout(T, '', {height: 300, barmode: 'overlay', bargap: 0, margin: {l: 52, r: 12, t: 26, b: 40},
      xaxis: {title: {text: 'score z (control standard deviations)', standoff: 4}},
      yaxis: {title: {text: 'images', standoff: 4}, type: log ? 'log' : 'linear'},
      shapes: [{type: 'line', x0: thr, x1: thr, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2}},
               {type: 'line', x0: E[def], x1: E[def], yref: 'paper', y0: 0, y1: 1, line: {color: T.ink3, width: 1, dash: 'dot'}}]});
    await Pl.react(q('#ms-hist'), tr, L, {displaylogo: false, responsive: true, displayModeBar: false});
    if (!q('#ms-hist')._ms) {
      q('#ms-hist')._ms = true;
      q('#ms-hist').on('plotly_click', ev => { if (ev.points && ev.points.length) { set(nearest(ev.points[0].x)); } });
    }
  };
  const numbers = () => {
    const a = above(ti);
    let k = a;
    if (hasCls) d.classes.forEach(c => { if (drop.has(c.cls)) k -= keptOf(c); });
    const fp = sumFrom(d.controls, ti) / Math.max(nC, 1), fdr = Math.min(1, d.pi0 * fp * d.n / Math.max(a, 1));
    const pr = d.p_real[ti];
    q('#ms-thv').textContent = 'z ' + E[ti].toFixed(2);
    q('#ms-sum').innerHTML = `Keep <b class="k">${fmtN(k)}</b> of ${fmtN(d.n)} particles <span class="muted">(${pct(k, d.n)})</span> · remove <b class="r">${fmtN(d.n - k)}</b>`
      + (drop.size ? ` <span class="muted">(${drop.size} classes dropped)</span>` : '');
    q('#ms-kpi').innerHTML = `<div><div class="v k">${fmtN(k)}</div><div class="c">particles kept</div></div>
      <div><div class="v r">${fmtN(d.n - k)}</div><div class="c">removed${drop.size ? ` (${fmtN(a - k)} by class)` : ''}</div></div>
      <div><div class="v">${(100 * fp).toFixed(1)} %</div><div class="c">of the controls pass (false positives)</div></div>
      <div><div class="v">${k ? (100 * fdr).toFixed(1) + ' %' : '–'}</div><div class="c">${drop.size ? 'of those above the threshold expected structureless (before classes are dropped)' : 'of the kept expected structureless'}</div></div>
      <div><div class="v">${pr == null ? '–' : (+pr).toFixed(2)}</div><div class="c">P(real) of a particle at the threshold</div></div>
      <div><div class="v">${(100 * d.real_share).toFixed(0)} %</div><div class="c">of all particles at least differ from the controls (a lower bound: weak particles read as controls)</div></div>`;
    q('#ms-why').textContent = ti === def ? `The default: ${(100 * d.fpr).toFixed(0)} % of the controls pass.` : '';
    q('#ms-keep').textContent = `Keep these ${fmtN(k)} particles`;
    q('#ms-rej').textContent = `Keep the ${fmtN(d.n - k)} removed`;
    q('#ms-keep').disabled = !k; q('#ms-rej').disabled = !(d.n - k);
  };

  // ---------------------------------------------------------------- 2D classes
  const drawGal = () => {
    if (!hasCls) return;
    const share = c => keptOf(c) / Math.max(c.n, 1);
    const cs = [...d.classes].sort(sortBy === 'kept' ? (a, b) => share(b) - share(a) : sortBy === 'size' ? (a, b) => b.n - a.n : (a, b) => a.cls - b.cls);
    q('#ms-gal').innerHTML = cs.map(c => {
      const s = share(c);
      return `<button class="cls ${drop.has(c.cls) ? 'drop' : ''}" data-c="${c.cls}" aria-pressed="${drop.has(c.cls)}"
        title="class ${c.cls}: ${fmtN(c.n)} particles, ${fmtN(keptOf(c))} above the threshold${c.fit != null ? `; ${(100 * c.fit).toFixed(0)} % fit at the class-proposal level` : ''}${drop.has(c.cls) ? ' - dropped' : ''}">
        ${c.images.length ? `<img src="${c.images[0]}" alt="class ${c.cls}">` : '<span style="display:block;aspect-ratio:1"></span>'}
        <span class="kb"><i style="width:${(100 * s).toFixed(1)}%"></i></span>${c.proposed ? '<span class="pr">★</span>' : ''}
        <span class="lab"><span>${c.cls}</span><span>${(100 * s).toFixed(0)} % · ${fmtN(c.n)}</span></span></button>`;
    }).join('');
    q('#ms-gal').querySelectorAll('.cls').forEach(e => e.onclick = () => { const k = +e.dataset.c; drop.has(k) ? drop.delete(k) : drop.add(k); changed(false); });
    const dn = d.classes.filter(c => drop.has(c.cls)).reduce((a, c) => a + c.n, 0);
    q('#ms-csum').innerHTML = drop.size ? `<b>${drop.size}</b> of ${d.classes.length} classes dropped (${fmtN(dn)} particles)` : `${d.classes.length} classes`;
  };

  // ---------------------------------------------------------------- micrographs and examples (asked for when the choice settles)
  let tm = null, te = null, tokM = 0, tokE = 0;
  const drawMics = async () => {
    const my = ++tokM;
    let c;
    try { c = await api(`/api/project/mapscore/counts?job=${encodeURIComponent(j.name)}&threshold=${E[ti]}&drop=${[...drop].join(',')}`); } catch (e) { return; }
    if (my !== tokM || !st.isConnected) return;
    const Pl = await plotly(), T = o.theme;
    const y = c.mics.map(m => m.kept / Math.max(m.n, 1));
    q('#ms-msum').textContent = `${c.mics.length.toLocaleString()} micrographs · the median keeps ${(100 * c.mic_kept_median).toFixed(0)} % · ${c.mics_mostly_removed} lose more than half (of ≥ 5)`;
    await Pl.react(q('#ms-mics'), [{type: 'scattergl', mode: 'markers', x: c.mics.map((_, i) => i + 1), y,
        marker: {size: c.mics.map(m => 4 + Math.min(6, Math.sqrt(m.n) / 3)), color: y.map(v => v >= 0.5 ? css('--s1') : css('--bad')), opacity: 0.8},
        customdata: c.mics.map(m => `${esc(m.stem)}: ${m.kept} of ${m.n} kept`), hovertemplate: '%{customdata}<extra></extra>'}],
      o.plotLayout(T, '', {height: 220, showlegend: false, margin: {l: 52, r: 12, t: 10, b: 36},
        xaxis: {title: {text: 'micrograph', standoff: 2}}, yaxis: {title: {text: 'share kept', standoff: 4}, range: [-0.03, 1.03], tickformat: '.0%'}}),
      {displaylogo: false, responsive: true, displayModeBar: false});
  };
  const drawEx = async () => {
    const my = ++tokE;
    q('#ms-ex').style.opacity = 0.5;
    let e;
    try { e = await api(`/api/project/mapscore/examples?job=${encodeURIComponent(j.name)}&threshold=${E[ti]}&lowpass=${lp}&n=8&seed=${seed}`); }
    catch (er) { q('#ms-ex').innerHTML = `<div class="muted">${esc(er.message)}</div>`; q('#ms-ex').style.opacity = 1; return; }
    if (my !== tokE || !st.isConnected) return;
    q('#ms-ex').style.opacity = 1;
    q('#ms-ex').innerHTML = e.groups.map(g => `<div><h4 class="${/removed/.test(g.label) ? 'r' : 'k'}">${esc(g.label)}</h4><div class="t">${g.tiles.map(t =>
      `<figure title="${esc(t.stem)} · uid ${t.uid} · P(real) ${t.p_real}"><img src="${t.src}" alt="particle, z ${t.z}"><figcaption>z ${t.z}${t.cls ? ' · c' + t.cls : ''}</figcaption></figure>`).join('') || '<span class="muted">none</span>'}</div></div>`).join('');
  };
  const later = () => {
    clearTimeout(tm); tm = setTimeout(drawMics, 250);
    clearTimeout(te); te = setTimeout(drawEx, 700);
  };
  const changed = (thr) => { numbers(); drawGal(); if (thr) drawHist(); later(); };
  const set = i => { ti = Math.max(0, Math.min(nb - 1, i)); q('#ms-thr').value = ti; changed(true); };

  q('#ms-thr').oninput = e => { ti = +e.target.value; changed(true); };
  q('#ms-log').onchange = drawHist;
  q('#ms-def').onclick = () => set(def);
  q('#ms-lp').onchange = e => { lp = +e.target.value; drawEx(); };
  q('#ms-more').onclick = () => { seed += 1; drawEx(); };
  st.querySelectorAll('.ms-links a').forEach(a => a.onclick = ev => { ev.preventDefault(); o.open(a.dataset.j); });
  if (hasCls) {
    st.querySelectorAll('.ms-tools [data-s]').forEach(b => b.onclick = () => { sortBy = b.dataset.s; st.querySelectorAll('.ms-tools [data-s]').forEach(x => x.classList.toggle('on', x === b)); drawGal(); });
    st.querySelectorAll('.ms-tools [data-a]').forEach(b => b.onclick = () => {
      drop.clear();
      if (b.dataset.a === 'prop') d.classes.forEach(c => { if (!c.proposed) drop.add(c.cls); });
      q('#ms-cq').value = 0; q('#ms-cqv').textContent = '0 %';
      changed(false);
    });
    q('#ms-cq').oninput = e => {
      const v = +e.target.value / 100; q('#ms-cqv').textContent = e.target.value + ' %';
      drop.clear(); d.classes.forEach(c => { if (keptOf(c) / Math.max(c.n, 1) < v) drop.add(c.cls); });
      changed(false);
    };
  }
  const keep = async which => {
    const b = which === 'kept' ? q('#ms-keep') : q('#ms-rej');
    b.disabled = true;
    try {
      const r = await api('/api/project/mapscore/keep', {job: j.name, threshold: E[ti], drop: [...drop].sort((a, b) => a - b), which});
      o.open(r.job);
    } catch (e) { alert(e.message); b.disabled = false; }
  };
  q('#ms-keep').onclick = () => keep('kept');
  q('#ms-rej').onclick = () => keep('removed');
  numbers(); drawGal(); await drawHist(); drawMics(); drawEx();
}
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
window.CelerisMapScore = {mount};
})();
