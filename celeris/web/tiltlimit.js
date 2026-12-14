// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D refinement forms (Refine3D, HeteroRefine, LocalRefine): the views searched, drawn. Next to limit_tilt_deg (RELION's
// --limit_tilt) a side view of the sphere of view directions (axis vertical, top and bottom poles) with the part not
// searched shaded, a slider and a switch "keep side views / keep top and bottom views" bound to the field, and the band
// in words ("searches tilt 30-150°, 87 % of the sphere"); the optional edges limit_tilt_min_deg / _max_deg (advanced)
// are drawn too. Folded below it, "Show the views on a map": an equal-area map of view directions - x = rot (-180..180),
// y = cos(tilt), top views at the top - with the poses job's angular distribution (its views.json:
// diagnostics.angular_histogram, the counts views.png draws), the part not searched shaded and the two edges as lines
// to drag; a drag writes limit_tilt_deg (a symmetric pair) or the two edges (tiltgeom.dragTo), typing moves them. The
// share of the poses job's stored poses inside is given (each as stored: a symmetry copy inside counts in the job).
// Next to helical_tilt_range_deg the helical band 90 +- the range, bound to that field. The arithmetic is tiltgeom.js
// (node-tested); this file only draws. Hook: dash.js jobForm.
'use strict';
const CelerisTiltLimit = (() => {
  const G = () => window.CelerisTiltGeom;
  const NS = 'http://www.w3.org/2000/svg';
  const W = 116, H = 116;
  const num = id => { const el = $('#f_' + id); return el ? parseFloat(el.value) || 0 : 0; };
  const col = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888';

  function svgHtml(id) {
    return `<svg class="tlsvg" id="${id}" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="views searched on the sphere of view directions">
      <circle class="tlsph" cx="${W / 2}" cy="${H / 2}" r="${Math.min(W, H) / 2 - 10}"></circle>
      <g class="tlex"></g><g class="tledge"></g>
      <line class="tlaxis" x1="${W / 2}" y1="2" x2="${W / 2}" y2="${H - 2}"></line>
      <text class="tllab" x="${W / 2 + 4}" y="9">top</text><text class="tllab" x="${W / 2 + 4}" y="${H - 3}">bottom</text>
      <text class="tllab" x="${W - 2}" y="${H / 2 - 3}" text-anchor="end">side</text></svg>`;
  }

  function draw(svg, e) {
    const s = G().sphereEdges(e, W, H);
    const ex = svg.querySelector('.tlex'), ed = svg.querySelector('.tledge');
    ex.innerHTML = ''; ed.innerHTML = '';
    s.excluded.forEach(d => { const p = document.createElementNS(NS, 'path'); p.setAttribute('d', d); ex.appendChild(p); });
    s.edges.forEach(q => { const el = document.createElementNS(NS, 'ellipse');
      ['cx', 'cy', 'rx', 'ry'].forEach(k => el.setAttribute(k, q[k])); ed.appendChild(el); });
  }

  // the edges the form holds now (null: off)
  const cur = () => G().edges(num('limit_tilt_deg'), num('limit_tilt_min_deg'), num('limit_tilt_max_deg'));
  const setField = (id, v) => { const el = $('#f_' + id); if (!el) return; el.value = String(v);
    el.dispatchEvent(new Event('input', {bubbles: true})); };

  // ---- the poses job's views on an equal-area map, the edges to drag
  const M = {hist: null, job: null, drag: null};
  const yOf = (tilt, h) => (1 - Math.cos(tilt * Math.PI / 180)) / 2 * h;               // cos(tilt) 1 -> 0, -1 -> h
  const tiltOf = (y, h) => Math.acos(Math.max(-1, Math.min(1, 1 - 2 * y / h))) * 180 / Math.PI;

  function drawMap() {
    const cv = $('#tlmap'); if (!cv) return;
    const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    cv.width = Math.round(w * r); cv.height = Math.round(h * r);
    const g = cv.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0);
    g.fillStyle = col('--well'); g.fillRect(0, 0, w, h);
    const e = cur(), Hs = M.hist && Array.isArray(M.hist.counts) && M.hist.counts.length && Array.isArray(M.hist.cos_tilt_edges)
      ? M.hist : null, show = e || {mode: 'side', lo: 30, hi: 150};
    let tot = 0, inn = 0;
    if (Hs) {                                   // counts per equal-area bin, relative to uniform: brighter = more
      const C = Hs.counts, nl = C.length, nz = C[0].length, ze = Hs.cos_tilt_edges;
      let sum = 0; C.forEach(row => row.forEach(v => { sum += v; }));
      const mean = sum / (nl * nz) || 1;
      for (let i = 0; i < nl; i++) for (let j = 0; j < nz; j++) {
        const v = C[i][j]; if (!v) continue;
        const tc = Math.acos(0.5 * (ze[j] + ze[j + 1])) * 180 / Math.PI;
        tot += v; if (G().insideOf(tc, e)) inn += v;
        g.globalAlpha = Math.max(0.08, Math.min(1, 0.25 + 0.25 * Math.log2(v / mean)));
        g.fillStyle = col('--data');
        const y0 = (1 - ze[j + 1]) / 2 * h, y1 = (1 - ze[j]) / 2 * h;
        g.fillRect(i / nl * w, y0, w / nl + 0.5, y1 - y0 + 0.5);
      }
      g.globalAlpha = 1;
    }
    const yl = yOf(show.lo, h), yh = yOf(show.hi, h);
    g.fillStyle = 'rgba(0,0,0,0.55)';           // what the job leaves out
    if (e && e.mode === 'side') { g.fillRect(0, 0, w, yl); g.fillRect(0, yh, w, h - yh); }
    else if (e) g.fillRect(0, yl, w, yh - yl);
    g.strokeStyle = col('--you'); g.lineWidth = 2; g.setLineDash(e ? [] : [5, 4]);
    [yl, yh].forEach(y => { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); });
    g.setLineDash([]);
    g.fillStyle = col('--ink3'); g.font = '11px ' + (col('--font') || 'sans-serif');
    [[0, 'top 0°'], [45, '45°'], [90, 'side 90°'], [135, '135°'], [180, 'bottom 180°']].forEach(([t, s]) => {
      g.fillText(s, 4, Math.min(h - 3, Math.max(11, yOf(t, h) + 4))); });
    g.fillStyle = col('--you');
    g.fillText(`${Math.round(show.lo)}°`, w - 34, Math.max(12, yl - 4));
    g.fillText(`${Math.round(show.hi)}°`, w - 34, Math.min(h - 4, yh + 13));
    const info = $('#tlmapinfo');
    if (info) {
      const share = Hs && tot && e ? ` · ${(100 * inn / tot).toFixed(1)}% of ${M.job}'s ${tot.toLocaleString()} poses lie inside as stored (a symmetry copy inside counts in the job, not here)` : '';
      info.textContent = (e ? G().describeEdges(e) : 'off: every view is searched (drag a line to limit them)') + share
        + (Hs ? '' : M.job ? ` · ${M.job} has no angular distribution (views.json)` : ' · choose a poses job to see its views');
    }
  }

  async function loadMap() {
    // the poses job, else the particles job (a refinement chosen as particles brings its poses)
    const pick = id => { const el = $(id); return el ? String(el.value || '').split(/[\s,:;]+/)[0] : ''; };
    const v = pick('#in_poses') || pick('#in_particles');
    M.hist = null; M.job = v ? v.padStart(3, '0') : null;
    if (v && +v > 0) {
      try {
        const j = await api('/api/project/job?job=' + encodeURIComponent(v));
        const f = (j.files || []).find(x => /(^|\/)(j\d+_)?views\.json$/.test(x.path));
        if (j.name) M.job = j.name.slice(0, 3);
        if (f) M.hist = await (await fetch(file(f.path))).json();
      } catch (err) { M.hist = null; }
    }
    drawMap();
  }

  function mapHtml() {
    return `<details class="tlmapd"><summary>Show the views on a map and drag the cap edges</summary>
      <canvas id="tlmap" role="img" aria-label="viewing directions: rot across, tilt down; drag the two lines to set the edges"></canvas>
      <div class="help" id="tlmapinfo"></div></details>`;
  }

  function wireMap(box, refresh) {
    const cv = box.querySelector('#tlmap'), d = box.querySelector('details.tlmapd');
    const tiltAt = ev => { const b = cv.getBoundingClientRect(); return tiltOf(ev.clientY - b.top, b.height); };
    const move = ev => {
      if (!M.drag) return;
      const s = G().dragTo(tiltAt(ev), M.drag, cur());
      setField('limit_tilt_deg', s.x); setField('limit_tilt_min_deg', s.mn); setField('limit_tilt_max_deg', s.mx);
      refresh();
    };
    cv.addEventListener('pointerdown', ev => {
      const e = cur() || {lo: 30, hi: 150}, h = cv.getBoundingClientRect().height, y = yOf(tiltAt(ev), h);
      M.drag = Math.abs(yOf(e.lo, h) - y) <= Math.abs(yOf(e.hi, h) - y) ? 'lo' : 'hi';
      cv.setPointerCapture(ev.pointerId);
      move(ev);
    });
    cv.addEventListener('pointermove', ev => {
      if (M.drag) return move(ev);
      const e = cur() || {lo: 30, hi: 150}, b = cv.getBoundingClientRect(), y = ev.clientY - b.top;
      cv.style.cursor = Math.min(Math.abs(y - yOf(e.lo, b.height)), Math.abs(y - yOf(e.hi, b.height))) < 8 ? 'ns-resize' : 'pointer';
    });
    const end = () => { M.drag = null; };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    ['#in_poses', '#in_particles'].forEach(id => { const el = $(id); if (el) el.addEventListener('change', () => { if (d.open) loadMap(); }); });
    d.addEventListener('toggle', () => { if (d.open) loadMap(); });
    if (window.ResizeObserver) new ResizeObserver(() => { if (d.open) drawMap(); }).observe(cv);
  }

  // limit_tilt_deg: slider |X| 0-89, switch for the sign; the optional edges drawn with it
  function attachLimit(el) {
    const box = document.createElement('div');
    box.className = 'tlimw';
    box.innerHTML = `<div class="tlim">${svgHtml('tlsvg')}<div class="tlc">
        <input type="range" id="tlr" min="0" max="89" step="1" aria-label="tilt limit in degrees">
        <select id="tls" aria-label="which views are kept"><option value="1">side views</option><option value="-1">top + bottom</option></select>
        <div class="tlt" id="tlt" aria-live="polite"></div></div></div>${mapHtml()}`;
    const host = el.closest('div');
    host.insertBefore(box, host.querySelector(':scope > .help'));
    const rg = box.querySelector('#tlr'), sg = box.querySelector('#tls'), txt = box.querySelector('#tlt');
    const svg = box.querySelector('svg');
    const helRange = () => { const r = $('#f_helical_rise_a'); return r && +(r.value || 0) > 0 ? num('helical_tilt_range_deg') : null; };
    const show = () => {
      const x = G().clampX(el.value), e = cur();
      rg.value = Math.abs(x);
      if (x) sg.value = x > 0 ? '1' : '-1';
      sg.disabled = !x;
      draw(svg, e);
      const r = helRange();
      // helical: the limit must leave some tilt of 90 +- the helical tilt range (refine_particles refuses it otherwise)
      const clash = e && r !== null && r < 90 && (e.mode === 'side' ? Math.max(e.lo, 90 - r) > Math.min(e.hi, 90 + r)
                                                                     : 90 - r > e.lo && 90 + r < e.hi);
      txt.textContent = clash ? `Leaves no tilt within the helical range 90 ± ${r}°: widen one of them.` : G().describeEdges(e);
      txt.classList.toggle('err', !!clash);
      drawMap();
    };
    const set = () => {          // the slider / switch set the band symmetric: the separate edges are cleared
      const a = +rg.value || 0;
      setField('limit_tilt_min_deg', 0); setField('limit_tilt_max_deg', 0);
      el.value = a ? String(a * (+sg.value || 1)) : '0';
      el.dispatchEvent(new Event('input', {bubbles: true}));
      show();
    };
    rg.addEventListener('input', set);
    sg.addEventListener('change', set);
    ['limit_tilt_deg', 'limit_tilt_min_deg', 'limit_tilt_max_deg', 'helical_rise_a', 'helical_tilt_range_deg'].forEach(id => {
      const f = $('#f_' + id); if (f) { f.addEventListener('input', show); f.addEventListener('change', show); } });
    wireMap(box, show);
    show();
  }

  // helical_tilt_range_deg: the band 90 +- range, slider 0-90 bound to the field
  function attachHelical(el) {
    const box = document.createElement('div');
    box.className = 'tlim';
    box.innerHTML = `${svgHtml('tlhsvg')}<div class="tlc">
        <input type="range" id="tlhr" min="0" max="90" step="1" aria-label="helical tilt range in degrees">
        <div class="tlt" id="tlht" aria-live="polite"></div></div>`;
    const host = el.closest('div');
    host.insertBefore(box, host.querySelector('.help'));
    const rg = box.querySelector('#tlhr'), txt = box.querySelector('#tlht'), svg = box.querySelector('svg');
    const show = () => {
      const r = Math.max(0, Math.min(90, +el.value || 0));
      rg.value = r;
      const x = G().helicalLimit(r);
      draw(svg, G().edges(x || 0));
      txt.textContent = r >= 90 ? 'helical: the whole sphere of views' :
        `helical: tilt ${90 - r}–${90 + r}° (90 ± ${r}°), ${Math.round(G().share(x) * 100)} % of the sphere`;
    };
    rg.addEventListener('input', () => { el.value = rg.value; el.dispatchEvent(new Event('input', {bubbles: true})); show(); });
    el.addEventListener('input', show);
    el.addEventListener('change', show);
    show();
  }

  function attach() {
    if (!G()) return;
    const el = $('#f_limit_tilt_deg');
    if (el && !el.dataset.tlim) { el.dataset.tlim = '1'; attachLimit(el); }
    const hel = $('#f_helical_tilt_range_deg');
    if (hel && !hel.dataset.tlim) { hel.dataset.tlim = '1'; attachHelical(hel); }
  }
  return {attach};
})();
window.CelerisTiltLimit = CelerisTiltLimit;
