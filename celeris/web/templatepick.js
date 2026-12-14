// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Pick's templates (picktemplates.py): the "Templates from job" field shows the job chosen as a card (Choose… lists
// every job Pick can take templates from: 2D classifications, 2D selections, class averages, Generate projections
// jobs, any job with a map) and under it the templates themselves - a 2D job's class averages or a Generate
// projections job's projections (click one to use it or not: the Template classes setting) or the projections of a
// map as the job makes them (the class of a job with classes chosen by a chip).
// Loaded after inputs.js (chooserDialog, snapUrl, classSnapUrl, tname) and dash.js ($, esc, api, icon).
'use strict';

function templateChoosers(t) {
  if (t.type !== 'Pick') return;
  const el = $('#f_templates'), clsEl = $('#f_template_classes');
  if (!el || el.tagName !== 'SELECT') return;
  const nEl = $('#f_n_projections'), dEl = $('#f_diameter_a');
  let all = null;
  const list = async () => all || (all = await api('/api/project/templatejobs').catch(() => []));
  const pad = id => String(id).padStart(3, '0');
  const title = j => `${pad(j.id)} · ${tname(j.type)}`;
  const sel2 = k => k === '2d' || k === 'proj';        // templates the user ticks one by one (template_classes)
  const kindWord = {'2d': '2D classes', proj: 'projections', map: 'map'};
  const meta = j => (j.kind === 'proj' ? [j.projections != null ? `${j.projections.toLocaleString()} projections` : '', j.sym, j.map ? `of ${j.map}` : '']
    : j.kind === '2d' ? [j.classes != null ? `${j.classes} class${j.classes === 1 ? '' : 'es'}` : '', j.source && j.type === 'Select' ? `of ${j.source}` : '', 'class averages']
    : [j.resolution_a ? `${(+j.resolution_a).toFixed(2)} Å` : '', j.sym, j.map_classes && j.map_classes.length > 1 ? `${j.map_classes.length} classes` : '', 'projections of its map'])
    .concat(j.status !== 'finished' ? [j.status] : []).filter(Boolean).join(' · ');
  const pic = j => j.status !== 'finished' ? `<span class="snap none">${icon(j.type)}</span>`
    : `<img class="snap${sel2(j.kind) ? ' classes' : ''}" loading="lazy" src="${sel2(j.kind) ? classSnapUrl(j.id) : snapUrl(String(j.id))}" alt="" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'snap none',textContent:'no picture'}))">`;
  const badge = j => j.selection ? ` <span class="isel ${esc(j.selection)}">${j.selection === 'rejected' ? '✕ Rejected' : '✓ Selected'}</span>` : '';

  const card = document.createElement('div');
  card.className = 'insel tpcard';
  const gal = document.createElement('div');
  gal.className = 'tpgal';
  el.insertAdjacentElement('afterend', gal);
  el.insertAdjacentElement('afterend', card);
  el.classList.add('tpsel');

  const chosenNums = () => String(clsEl ? clsEl.value : '').split(/[\s,;]+/).filter(x => /^\d+$/.test(x)).map(Number);
  const setClasses = L => { if (!clsEl) return; clsEl.value = L.join(', '); clsEl.dispatchEvent(new Event('input', {bubbles: true})); };
  const setJob = v => {
    if (![...el.options].some(o => o.value === String(v))) el.add(new Option(String(v), String(v)));
    el.value = String(v);
    el.dispatchEvent(new Event('change', {bubbles: true}));
  };

  // the select lists every job the server says can give templates (2D Selects of other jobs and maps of any job type)
  const refill = async () => {
    const js = await list(), cur = el.value;
    if (!el.isConnected) return;
    el.innerHTML = '<option value="0">none: blob picking</option>' + js.map(j => `<option value="${j.id}">${pad(j.id)} · ${esc(tname(j.type))}${j.label ? ' · ' + esc(j.label) : ''}${' (' + kindWord[j.kind] + ')'}${j.status !== 'finished' ? ' (' + esc(j.status) + ')' : ''}</option>`).join('');
    if (![...el.options].some(o => o.value === cur)) el.add(new Option(`${pad(cur)} · job`, cur));
    el.value = cur;
  };

  const drawCard = async () => {
    const v = +el.value || 0;
    if (!v) {
      card.innerHTML = `<div class="insel-empty"><span class="muted">Blob picking. Templates make picking follow the particle's shape: choose 2D classes or a map.</span> <button type="button" data-tpchoose="1">Choose templates…</button></div>`;
    } else {
      const js = await list(), j = js.find(x => x.id === v);
      if (+el.value !== v || !card.isConnected) return;
      card.innerHTML = j ? `<div class="inpick">${pic(j)}<div class="inpt"><b>${esc(title(j))}</b>${j.label ? ` <span class="muted">${esc(j.label)}</span>` : ''}${badge(j)}<div class="muted">${esc(meta(j))}</div></div>
          <div class="inpb"><button type="button" data-tpchoose="1">Change…</button> <button type="button" class="quiet" data-tpblob="1">Blob instead</button></div></div>`
        : `<div class="insel-empty"><span class="muted">Job ${pad(v)} gives no templates.</span> <button type="button" data-tpchoose="1">Choose templates…</button></div>`;
    }
    card.querySelectorAll('[data-tpchoose]').forEach(b => b.onclick = choose);
    card.querySelectorAll('[data-tpblob]').forEach(b => b.onclick = () => setJob(0));
  };

  const choose = async () => {
    all = null;
    const d = chooserDialog();
    $('#indlgt').textContent = 'Choose templates · Pick particles';
    $('#indq').value = ''; $('#indc').innerHTML = '';
    $('#indb').innerHTML = '<div class="muted">reading the jobs…</div>';
    $('#indf').innerHTML = '<button id="indcancel">Cancel</button>';
    $('#indcancel').onclick = () => d.close();
    if (!d.open) d.showModal();
    const js = await list();
    const pick = v => { d.close(); setJob(v); };
    const cardOf = j => `<div class="icard ${j.id === +el.value ? 'on' : ''}" role="button" tabindex="0" data-v="${j.id}">${pic(j).replace('<span class="snap none">', '<div class="snap none">').replace(/<\/span>$/, '</div>')}
        <div class="ich"><b>${esc(title(j))}</b>${badge(j)}</div>${j.label ? `<div class="ilab">${esc(j.label)}</div>` : ''}<div class="imeta"><span>${esc(meta(j))}</span></div></div>`;
    const draw = () => {
      const q = $('#indq').value.trim().toLowerCase();
      const show = js.filter(j => !q || `${j.id} ${pad(j.id)} ${j.type} ${tname(j.type)} ${j.label} ${kindWord[j.kind]}`.toLowerCase().includes(q));
      const two = show.filter(j => j.kind === '2d'), maps = show.filter(j => j.kind === 'map'), projs = show.filter(j => j.kind === 'proj');
      $('#indb').innerHTML = `<div class="igrid"><div class="icard ${+el.value ? '' : 'on'}" role="button" tabindex="0" data-v="0"><div class="snap none">blob</div><div class="ich"><b>None: blob picking</b></div><div class="imeta"><span>a disk of the particle's size</span></div></div></div>`
        + (two.length ? `<h4 class="tph">2D class averages</h4><div class="igrid">${two.map(cardOf).join('')}</div>` : '')
        + (projs.length ? `<h4 class="tph">Generate projections jobs</h4><div class="igrid">${projs.map(cardOf).join('')}</div>` : '')
        + (maps.length ? `<h4 class="tph">Maps: projections over the sphere</h4><div class="igrid">${maps.map(cardOf).join('')}</div>` : '')
        + (!two.length && !maps.length && !projs.length ? `<div class="muted">${js.length ? 'No job matches the search.' : 'No 2D classes or maps in this project yet.'}</div>` : '');
      $('#indb').querySelectorAll('.icard').forEach(c => {
        c.onclick = () => pick(+c.dataset.v);
        c.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(+c.dataset.v); } };
      });
    };
    $('#indq').oninput = draw;
    draw();
    $('#indq').focus();
  };

  // the templates themselves
  let shown = null, seq = 0;
  const drawGallery = async () => {
    const v = +el.value || 0, my = ++seq;
    if (!v) { gal.innerHTML = ''; shown = null; return; }
    const js = await list(), j = js.find(x => x.id === v);
    if (my !== seq) return;
    if (j && j.status !== 'finished') { gal.innerHTML = `<div class="muted tphint">The templates show here once ${esc(title(j))} has finished; the job waits for it.</div>`; shown = null; return; }
    const isMap = j && j.kind === 'map';
    const q = new URLSearchParams({job: v});
    if (isMap) {
      const L = chosenNums();
      if (L.length) q.set('classes', L[0]);
      q.set('n', nEl && +nEl.value > 0 ? +nEl.value : 40);
      if (dEl && +dEl.value > 0) q.set('diameter', +dEl.value);
    }
    if (!shown || shown.job !== v) gal.innerHTML = '<div class="muted tphint">reading the templates…</div>';
    let r;
    try { r = await api('/api/project/templates?' + q); } catch (e) { if (my === seq) gal.innerHTML = `<div class="muted tphint">${esc(String(e.message || e))}</div>`; return; }
    if (my !== seq || !gal.isConnected) return;
    shown = {job: v, r};
    sel2(r.kind) ? draw2d(r) : drawMap(r);
  };
  const draw2d = r => {
    const L = chosenNums(), on = k => !L.length || L.includes(k), used = r.items.filter(x => on(x.cls));
    const parts = used.reduce((a, x) => a + x.n, 0), pj = r.kind === 'proj';
    const tot = pj ? (r.total || r.items.length) : r.items.length, nUsed = pj && !L.length ? tot : used.length;
    const ang = x => x.angles ? ` · rot ${(+x.angles[0]).toFixed(0)}° tilt ${(+x.angles[1]).toFixed(0)}° psi ${(+x.angles[2]).toFixed(0)}°` : '';
    gal.innerHTML = `<div class="tphead"><span><b>${nUsed.toLocaleString()}</b> of ${tot.toLocaleString()} ${pj ? 'projections' : 'class averages'} used${parts ? ` · ${parts.toLocaleString()} particles behind them` : ''}${L.length ? '' : ' (all)'}${pj && tot > r.items.length ? ` · the first ${r.items.length.toLocaleString()} shown` : ''}</span>
        <span class="tpacts"><button type="button" class="quiet" data-tp="all" ${L.length ? '' : 'disabled'}>Use all</button>${pj ? '' : '<button type="button" class="quiet" data-tp="top">Largest 10</button>'}</span></div>
      <div class="muted tphint">${pj ? 'Click a projection to use it or leave it out (the Template classes setting: projection numbers).' : 'Click a class to use it or leave it out (the Template classes setting). A few clean, distinct views pick best; junk classes pick junk.'}</div>
      <div class="tpgrid">${r.items.map(x => pj ? `<button type="button" class="tpt ${on(x.cls) ? '' : 'off'}" data-cls="${x.cls}" title="projection ${x.cls}${ang(x)}${on(x.cls) ? ' · used' : ' · left out'}"><img src="${x.img}" alt="projection ${x.cls}"><span><b>${x.cls}</b></span></button>`
        : `<button type="button" class="tpt ${on(x.cls) ? '' : 'off'}" data-cls="${x.cls}" title="class ${x.cls}: ${x.n.toLocaleString()} particles (${(100 * x.share).toFixed(1)} %)${on(x.cls) ? ' · used' : ' · left out'}"><img src="${x.img}" alt="class ${x.cls}"><span><b>${x.cls}</b> ${x.n ? x.n.toLocaleString() : ''}</span></button>`).join('')}</div>`;
    gal.querySelectorAll('.tpt').forEach(b => b.onclick = () => {
      const all = pj ? Array.from({length: tot}, (_, i) => i + 1) : r.items.map(x => x.cls);
      const k = +b.dataset.cls, cur = chosenNums().length ? chosenNums() : all;
      let nx = cur.includes(k) ? cur.filter(x => x !== k) : cur.concat([k]);
      if (nx.length === all.length) nx = [];  // every class: the empty setting
      if (!nx.length && cur.length === 1 && cur[0] === k) nx = [];
      setClasses(nx.sort((a, b) => a - b)); draw2d(r);
    });
    gal.querySelector('[data-tp="all"]').onclick = () => { setClasses([]); draw2d(r); };
    const top = gal.querySelector('[data-tp="top"]');
    if (top) top.onclick = () => { setClasses(r.items.slice(0, 10).map(x => x.cls).sort((a, b) => a - b)); draw2d(r); };
  };
  const drawMap = r => {
    const chips = r.map_classes && r.map_classes.length > 1 ? `<span class="tpacts">${r.map_classes.map(k => `<button type="button" class="tpchip ${k === r.cls ? 'on' : ''}" data-mcls="${k}">class ${k}</button>`).join('')}</span>` : '';
    gal.innerHTML = `<div class="tphead"><span>${r.shown < r.n_projections ? `${r.shown} of ` : ''}<b>${r.n_projections}</b> projections${r.cls ? ` of class ${r.cls}'s map` : ' of the map'} · ${(+r.apix).toFixed(1)} Å/px${dEl && +dEl.value > 0 ? '' : ' (set the particle diameter: the job bins them to a twentieth of it)'}</span>${chips}</div>
      <div class="tpgrid map">${r.items.map((x, n) => `<span class="tpt"><img src="${x.img}" alt="projection ${n + 1}"></span>`).join('')}</div>`;
    gal.querySelectorAll('[data-mcls]').forEach(b => b.onclick = () => { setClasses([+b.dataset.mcls]); drawGallery(); });
  };

  let tm = null;
  const later = () => { clearTimeout(tm); tm = setTimeout(drawGallery, 450); };
  let was = el.value;
  el.addEventListener('change', () => { if (el.value !== was && clsEl) clsEl.value = ''; was = el.value; drawCard(); drawGallery(); });   // another job's class numbers mean nothing here
  if (clsEl) clsEl.addEventListener('input', e => { if (!e.isTrusted) return; shown && sel2(shown.r.kind) ? draw2d(shown.r) : later(); });
  if (nEl) nEl.addEventListener('input', () => { if (shown && shown.r.kind === 'map') later(); });
  if (dEl) dEl.addEventListener('input', () => { if (shown && shown.r.kind === 'map') later(); });
  refill().then(() => { drawCard(); drawGallery(); });
}
