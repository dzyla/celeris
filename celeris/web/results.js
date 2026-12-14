// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Results gallery: every finished result of the project as one grid of cards (celeris/results_api.py through
// /api/project/results) - micrographs, picks, 2D class sets, particle sets, maps and masks, atomic models and
// tomography - filtered by kind (kinds with nothing are not offered) and a search, sorted by job number,
// resolution, newest or particle count. A card opens its job's page; a map's 3D button opens it in the viewer above
// the grid, and ticked maps open together in the comparison viewer. Pictures load lazily from the snapshot /
// class-preview / particles.png endpoints, which cache them in each job's data folder.
'use strict';
window.CelerisResults = (() => {
  let open = false, timer = null, data = null, ticked = new Set();
  const pref = (k, d) => { try { return localStorage.getItem('celeris-results-' + k) ?? d; } catch (e) { return d; } };
  const keep = (k, v) => { try { localStorage.setItem('celeris-results-' + k, v); } catch (e) {} };
  let kind = pref('kind', 'all'), sort = pref('sort', 'id-desc'), query = '';
  const KINDS = [['all', 'All'], ['micrographs', 'Micrographs'], ['picks', 'Picks'], ['2d', '2D classes'], ['particles', 'Particles'],
    ['map', 'Maps & masks'], ['model', 'Models'], ['tomo', 'Tomography']];
  const TAG = {micrographs: 'Micrographs', picks: 'Picks', particles: 'Particles', model: 'Atomic model', tomo: 'Tomography'};
  const SORTS = [['id-desc', 'Job number, newest first'], ['id-asc', 'Job number, oldest first'], ['res', 'Resolution, best first'],
    ['newest', 'Last changed first'], ['particles', 'Particles, most first']];
  const tname = t => (types[t] || {}).name || t;
  const num = v => typeof v === 'number' ? v.toLocaleString('en-US') : '';
  const key = c => c.ref + '|' + c.kind;
  const picture = c => c.picture === 'snapshot' ? snapUrl(c.ref)
    : c.picture === 'classpreview' ? withProject('/api/project/classpreview?job=' + c.id)
    : c.picture === 'thumb' ? withProject('/api/project/results/thumb?job=' + c.id + '&kind=' + encodeURIComponent(c.kind || ''))
    : withProject('/api/project/results/particles.png?job=' + c.id);

  const STYLE = `
  .rgpage .rgbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 4px 0 14px; }
  .rgpage .rgbar input[type=search] { flex: 1 1 220px; min-width: 160px; max-width: 360px; }
  .rgpage .rgbar .seg button .n { color: var(--ink3); margin-left: 4px; font-weight: 400; }
  .rgpage .rggrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(232px, 1fr)); gap: 12px; }
  .rgpage .rgc { position: relative; display: flex; flex-direction: column; text-align: left; background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--r-card, 10px); padding: 0; overflow: hidden; cursor: pointer; color: var(--ink); font: inherit; min-width: 0; }
  .rgpage .rgc:hover, .rgpage .rgc:focus-visible, .rgpage .rgc:has(.rgopen:focus-visible) { border-color: var(--ink3); }
  .rgpage .rgc .rgopen { background: none; border: 0; border-radius: 3px; padding: 0; font: inherit; color: inherit; text-align: left; cursor: pointer; max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
  .rgpage .rgc.on { border-color: var(--data); box-shadow: 0 0 0 1px var(--data) inset; }
  .rgpage .rgc .pic { aspect-ratio: 2 / 1; background: var(--well); display: flex; align-items: center; justify-content: center; overflow: hidden; }
  .rgpage .rgc .pic img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .rgpage .rgc .pic.fill img { object-fit: cover; }    /* a micrograph / particle picture fills its frame (no grey bands beside it) */
  .rgpage .rgc .pic > .ico, .rgpage .rgc .pic.none > img { display: none; }    /* no picture (thumb 204): the job type's icon */
  .rgpage .rgc .pic.none > .ico { display: inline-grid; width: 56px; height: 56px; border-radius: 14px; }
  .rgpage .rgc .pic.none > .ico svg { width: 30px; height: 30px; }
  .rgpage .rgc .body { padding: 8px 10px 10px; display: flex; flex-direction: column; gap: 2px; min-width: 0; }
  .rgpage .rgc .body b { font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rgpage .rgc .body span { font-size: 12px; color: var(--ink2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rgpage .rgc .res { color: var(--data); font-weight: 700; font-size: 15px; }
  .rgpage .rgc .tag { position: absolute; top: 6px; left: 6px; font-size: 10.5px; padding: 1px 6px; border-radius: 9px; background: var(--surface); color: var(--ink2); border: 1px solid var(--line); }
  .rgpage .rgc .tag.rej { color: var(--warn, #d9822b); border-color: currentColor; }
  .rgpage .rgc .acts { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; }
  .rgpage .rgc .acts label, .rgpage .rgc .acts button { min-height: 24px; }   /* targets of at least 24 px (WCAG 2.5.8) */
  .rgpage .rgc .acts input[type=checkbox] { width: 16px; height: 16px; margin: 0; }
  .rgpage .rgc .acts label, .rgpage .rgc .acts button { font-size: 11.5px; padding: 2px 7px; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; color: var(--ink); cursor: pointer; display: flex; gap: 4px; align-items: center; }
  .rgpage .rgview { margin-bottom: 14px; }
  .rgpage .rgview:empty { display: none; }
  .rgpage .rgnone { padding: 30px; }
  @media (max-width: 600px) { .rgpage .rggrid { grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); } }`;

  function sorted(cards) {
    const by = {
      'id-desc': (a, b) => b.id - a.id || (a.cls || 0) - (b.cls || 0),
      'id-asc': (a, b) => a.id - b.id || (a.cls || 0) - (b.cls || 0),
      res: (a, b) => (a.resolution_a ?? Infinity) - (b.resolution_a ?? Infinity) || b.id - a.id,
      newest: (a, b) => (b.updated || 0) - (a.updated || 0) || b.id - a.id,
      particles: (a, b) => (b.particles ?? -1) - (a.particles ?? -1) || b.id - a.id,
    }[sort] || ((a, b) => b.id - a.id);
    return cards.slice().sort(by);
  }
  function shown() {
    if (!data) return [];
    const q = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return sorted(data.cards.filter(c => (kind === 'all' || c.kinds.includes(kind)) && (!q.length || q.every(w =>
      [c.name, c.type, tname(c.type), c.label, c.text, c.sym, c.rejected ? 'rejected' : '', c.kind === 'map' ? (c.mask ? 'mask 3d' : 'map 3d') : (TAG[c.kind] || c.kind),
        String(c.id).padStart(3, '0'), c.file].join(' ').toLowerCase().includes(w)))));
  }
  function cardHtml(c) {
    const evidence = c.kind === 'map' && !c.mask ? checkItems({type: c.type, summary: {validation: c.validation, validation_scope: c.validation_scope}}, [])[0] : null;
    const head = `${String(c.id).padStart(3, '0')} · ${esc(tname(c.type))}${c.cls ? ` · class ${c.cls}` : ''}`;
    // a 2D card shows its class images' grid (the Class2D's working box), except where the particles are listed
    const cg = c.kind === '2d' && kind !== 'particles' && c.class_box, box = cg ? c.class_box : c.box, apix = cg ? c.class_apix : c.apix;
    const geo = [box ? `${box} px` : '', apix ? `${(+apix).toFixed(2)} Å/px` : '', c.sym || ''].filter(Boolean).join(' · ');
    const md = c.model || {};
    const line2 = c.kind === 'map' ? [c.particles ? `${num(c.particles)} particles` : '', c.share != null ? `${(100 * c.share).toFixed(0)} %` : '', c.file || ''].filter(Boolean).join(' · ')
      : c.kind === 'model' ? [md.cc != null ? `CC ${md.cc.toFixed(2)}` : '', md.q != null ? `Q ${md.q.toFixed(2)}` : '', md.molprobity != null ? `MolProbity ${md.molprobity.toFixed(2)}` : '',
          c.count != null ? `${num(c.count)} ${c.count_of}` : ''].filter(Boolean).join(' · ')
      : TAG[c.kind] && c.kind !== 'particles' ? (c.count != null ? `${num(c.count)} ${c.count_of}` : '')
      : [c.particles != null ? `${num(c.particles)} particles` : '', c.classes ? `${c.classes} classes` : ''].filter(Boolean).join(' · ');
    const note = c.kind === 'map' ? '' : c.rejected ? `left out by ${esc(c.rejected_of || '')}`
      : esc(String(c.text || '').replace(/^[\d,]+ (particles|micrographs|picks)( · )?/, ''));    // (the count is on the line above)
    const tag = c.rejected ? '<span class="tag rej">Rejected</span>'
      : `<span class="tag">${c.kind === 'map' ? (c.mask ? 'Mask' : '3D map') : c.kind === '2d' ? (c.type === 'Select' ? '2D selection' : '2D classes') : TAG[c.kind] || c.kind}</span>`;
    // the card opens its job on a click; for the keyboard its title is the button (the card holds Compare and 3D: a
    // control inside a role=button card was a control inside a control)
    return `<div class="rgc${ticked.has(c.ref) && c.kind === 'map' ? ' on' : ''}" data-k="${esc(key(c))}" title="open ${esc(c.name)}">
      <div class="pic${['micrographs', 'picks', 'particles', 'tomo'].includes(c.kind) ? ' fill' : ''}"><img loading="lazy" alt="" src="${picture(c)}" onerror="this.parentNode.classList.add('none')">${icon(c.type)}</div>
      ${tag}${c.kind === 'map' ? `<span class="acts"><label title="tick maps to open them together"><input type="checkbox" data-tick="${esc(c.ref)}" ${ticked.has(c.ref) ? 'checked' : ''}> compare</label><button data-v3="${esc(c.ref)}" title="open this map in the 3D viewer here">3D</button></span>` : ''}
      <div class="body"><b><button type="button" class="rgopen" aria-label="open ${esc(c.name)}: ${head}">${head}</button>${c.label ? ` <span class="muted" style="font-weight:400">${esc(c.label)}</span>` : ''}</b>
        <span>${c.resolution_a ? `<span class="res">${(+c.resolution_a).toFixed(2)} Å</span> ` : ''}${esc(geo)}</span>
        ${line2 ? `<span>${esc(line2)}</span>` : ''}${note ? `<span>${note}</span>` : ''}${evidence ? `<span class="rgevidence ${evidence.k}" title="${esc(evidence.t)}">${esc(evidence.t)}</span>` : ''}</div></div>`;
  }
  function drawGrid() {
    const g = $('#rggrid'); if (!g) return;
    const list = shown();
    g.innerHTML = list.length ? list.map(cardHtml).join('') : `<div class="empty rgnone">${data && data.cards.length ? 'Nothing matches.' : 'No finished results yet.'}</div>`;
    $('#rgshown').textContent = data ? `${list.length} of ${data.cards.length}` : '';
    const byKey = new Map(data ? data.cards.map(c => [key(c), c]) : []);
    g.querySelectorAll('.rgc').forEach(el => {
      const c = byKey.get(el.dataset.k);
      el.onclick = e => {
        if (e.target.closest('.acts')) return;
        leave(c.name);
      };
    });
    g.querySelectorAll('[data-tick]').forEach(b => b.onchange = () => {
      if (b.checked) ticked.add(b.dataset.tick); else ticked.delete(b.dataset.tick);
      b.closest('.rgc').classList.toggle('on', b.checked); cmpButton();
    });
    g.querySelectorAll('[data-v3]').forEach(b => b.onclick = e => { e.stopPropagation(); view([b.dataset.v3]); });
    cmpButton();
  }
  function cmpButton() {
    const b = $('#rgcmp'); if (!b) return;
    const n = [...ticked].filter(r => data && data.cards.some(c => c.kind === 'map' && c.ref === r)).length;
    b.disabled = n < 2; b.textContent = n >= 2 ? `Compare ${Math.min(n, 8)} maps` : 'Compare maps';
    b.title = n > 8 ? 'the comparison viewer shows the first 8' : 'tick two or more maps';
  }
  function view(refs) {
    const ms = refs.map(r => data.cards.find(c => c.kind === 'map' && c.ref === r)).filter(Boolean).slice(0, 8);
    const st = $('#rgview'); if (!st || !ms.length) return;
    st.className = 'rgview stage';
    const j = {name: ms[0].name, summary: {}, files: []};
    // the view's Back (button, Esc, the browser's Back) closes it: the cards as they were
    openViewer(st, j, ms.map(c => ({path: c.path})), {...(ms.length > 1 ? {compare: 'all'} : {}), back: () => { st.innerHTML = ''; st.className = 'rgview'; }, backLabel: 'Close the 3D view'});
    st.scrollIntoView({block: 'start'});
  }
  function draw() {
    const counts = data ? data.counts : {};
    const total = data ? data.cards.length : 0;
    $('#main').innerHTML = `<div class="jpage rgpage" id="rgpage">
      <div class="jhead"><div class="title"><h1>Results</h1>
        <div class="sub"><span>${total ? [['micrographs', 'micrograph sets'], ['picks', 'pick sets'], ['2d', '2D class sets'], ['particles', 'particle sets'],
          ['map', 'maps and masks'], ['model', 'models'], ['tomo', 'tomography results']].filter(([k]) => counts[k]).map(([k, l]) => `${num(counts[k])} ${l}`).join(' · ')
          : 'every finished result: micrographs, picks, 2D classes, particles, maps and masks, models, tomograms'}</span><div id="rgsample"></div></div></div>
        <div class="acts"><button id="rgcmp" disabled>Compare maps</button></div></div>
      <div class="rgbar">
        <span class="seg" id="rgkind" role="tablist" aria-label="kind of result">${KINDS.filter(([k]) => k === 'all' || k === kind || !data || counts[k]).map(([k, l]) => `<button data-kind="${k}" role="tab" aria-selected="${k === kind}" class="${k === kind ? 'on' : ''}">${l}<span class="n">${k === 'all' ? num(total) : num(counts[k] || 0)}</span></button>`).join('')}</span>
        <input type="search" id="rgq" placeholder="Search: job number, type, label, symmetry, mask" aria-label="search the results" value="${esc(query)}">
        <label class="muted" for="rgsort">Sort</label><select id="rgsort">${SORTS.map(([k, l]) => `<option value="${k}" ${k === sort ? 'selected' : ''}>${l}</option>`).join('')}</select>
        <span class="muted" id="rgshown"></span></div>
      <div id="rgview" class="rgview"></div>
      <div class="rggrid" id="rggrid">${data ? '' : '<div class="empty rgnone">Reading the catalog…</div>'}</div></div>`;
    $('#rgkind').querySelectorAll('[data-kind]').forEach(b => b.onclick = () => {
      kind = b.dataset.kind; keep('kind', kind);
      $('#rgkind').querySelectorAll('[data-kind]').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', x === b); });
      drawGrid();
    });
    $('#rgq').oninput = e => { query = e.target.value; drawGrid(); };
    $('#rgsort').onchange = e => { sort = e.target.value; keep('sort', sort); drawGrid(); };
    $('#rgcmp').onclick = () => view([...ticked]);
    if (window.CelerisSample) CelerisSample.line($('#rgsample'));      // samplepick.js: what the particles are
    if (data) drawGrid();
  }
  function leave(name) { open = false; clearTimeout(timer); showJob(name); }
  async function refresh() {
    clearTimeout(timer);
    if (!open) return;
    let d = null;
    try { d = await api('/api/project/results' + (data ? '?since=' + encodeURIComponent(data.key) : '')); }
    catch (e) { if (open && $('#rggrid') && !data) $('#rggrid').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; }
    if (!open || !$('#rgpage')) return;
    if (d && !d.unchanged) {
      const first = !data; data = d;
      if (first) draw(); else { const kp = $('#rgq').value; draw(); $('#rgq').value = kp; }
    }
    timer = setTimeout(refresh, 30000);
  }
  function show() {
    current = null; renderList();
    open = true; data = null;
    (window.celerisPageHash || (u => history.replaceState(null, '', u)))('#results');
    if (!document.getElementById('rgstyle')) document.head.insertAdjacentHTML('beforeend', `<style id="rgstyle">${STYLE}</style>`);
    draw();
    refresh();
    if (innerWidth <= 900) $('#main').scrollIntoView();
  }
  // another page drawn over this one: stop polling
  const mo = new MutationObserver(() => { if (open && !$('#rgpage')) { open = false; clearTimeout(timer); } });
  mo.observe($('#main'), {childList: true});
  const b = $('#resultsbtn');
  if (b) b.onclick = show;
  window.addEventListener('hashchange', () => { if (location.hash === '#results' && !open) show(); });
  // opened at #results: once the first page (the home page) is drawn, this one over it
  if (location.hash === '#results') typesReady.then(() => {
    const t0 = Date.now();
    const go = () => {
      if (open || noProject || (current && current !== 'results')) return;    // (the home page takes the hash off; a job opened since wins)
      if (document.querySelector('#main .home') || Date.now() - t0 > 15000) show(); else setTimeout(go, 150);
    };
    go();
  });
  return {show, isOpen: () => open, _sorted: c => sorted(c)};
})();
