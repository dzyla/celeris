// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The End to end page: the chain from movies to the final map as ordered stages (celeris/e2e.py through /api/project/e2e):
// job, status, what went in and was kept, wall time and its share, the key number, warnings, a picture where one exists,
// a click through to the job page. Other jobs are branches under their stage; the end of the route can be chosen.
'use strict';
window.CelerisE2E = (() => {
  let target = null, timer = null, open = false, seen = {}, last = '';
  const fmtT = s => s == null ? '' : s >= 3600 ? (s / 3600).toFixed(1) + ' h' : s >= 90 ? Math.round(s / 60) + ' min' : Math.round(s) + ' s';
  const num = v => typeof v === 'number' ? v.toLocaleString('en-US') : esc(String(v));
  const tname = t => (types[t] || {}).name || t;
  const stateWord = j => {
    if (j.cluster && j.status === 'running') return j.cluster.state === 'pending' ? `queued on ${j.lane || 'cluster'}` : `running on ${j.lane || 'cluster'}`;
    return {finished: 'finished', running: 'running', queued: 'queued', waiting: 'waiting for you', failed: 'failed', cancelled: 'stopped'}[j.status] || j.status;
  };
  const counts = j => {
    if (j.out == null && j.came == null) return '<span class="muted">–</span>';
    const k = j.kept != null && j.came !== j.out ? `<span class="e2ekept ${j.kept < 5 ? 'low' : ''}">${j.kept}% kept</span>` : '';
    return `${j.came != null && j.came !== j.out ? `<span class="muted">${num(j.came)} ${j.came_unit !== j.unit ? esc(j.came_unit) + ' ' : ''}→</span> ` : ''}<b>${j.out != null ? num(j.out) : '…'}</b> <span class="muted">${esc(j.unit || '')}${j.copies ? ` (${num(j.copies)} copies)` : ''}</span>${k}`;
  };
  function row(j, d) {
    const q = j.quality;
    const th = d.thumbs && d.thumbs[j.id];
    return `<a class="e2erow ${j.lost ? 'lost' : ''} ${esc(j.status)}" href="#${esc(j.n)}" data-n="${esc(j.n)}">
      <span class="e2ethumb">${th ? `<img loading="lazy" alt="" src="${file(th)}">` : icon(j.type)}</span>
      <span class="e2ejob"><b>${esc(tname(j.type))} <span class="jn">${esc(j.n)}</span></b>
        <span class="state ${esc(j.status)}"><span class="dot ${esc(j.status)} ${j.status === 'running' ? 'pulse' : ''}"></span>${esc(stateWord(j))}</span>${j.label ? `<span class="muted e2elab">${esc(j.label)}</span>` : ''}</span>
      <span class="e2ecount">${counts(j)}</span>
      <span class="e2etime">${j.with ? `<span class="muted">ran with ${esc(j.with)}</span>` : j.seconds ? `<b>${fmtT(j.seconds)}</b>${j.share != null ? `<span class="muted"> ${j.share}%</span><span class="e2ebar"><i style="width:${Math.min(100, j.share)}%"></i></span>` : ''}` : '<span class="muted">–</span>'}</span>
      <span class="e2eq">${q ? `<b>${num(q.v)}${q.u ? ` <small>${esc(q.u)}</small>` : ''}</b><span class="muted">${esc(q.c)}</span>` : '<span class="muted">–</span>'}</span>
      ${j.warnings.length ? `<span class="e2ewarn">${j.warnings.slice(0, 2).map(w => `<span>${esc(w)}</span>`).join('')}${j.warnings.length > 2 ? `<span class="muted">and ${j.warnings.length - 2} more</span>` : ''}</span>` : ''}
      ${(j.notes || []).length ? `<span class="e2enote muted" title="${esc(j.notes.join('\n'))}">Note: ${esc(j.notes[0])}${j.notes.length > 1 ? ` (and ${j.notes.length - 1} more)` : ''}</span>` : ''}
    </a>`;
  }
  function branchRows(list) {
    return list.map(b => `<a class="e2ebr" href="#${esc(b.n)}" data-n="${esc(b.n)}"><span class="dot ${esc(b.status)}"></span><b>${esc(tname(b.type))} ${esc(b.n)}</b>
      ${b.from ? `<span class="muted">from ${esc(b.from)}</span>` : ''}${b.out != null ? `<span>${num(b.out)} ${esc(b.unit || '')}</span>` : ''}${b.quality ? `<span>${num(b.quality.v)} ${esc(b.quality.u || '')}</span>` : ''}${b.seconds != null ? `<span class="muted">${fmtT(b.seconds)}</span>` : ''}${b.lost ? '<span class="e2elostw">nothing came out</span>' : ''}</a>`).join('');
  }
  function draw(d) {
    const main = $('#main'), keep = main.scrollTop;
    const per = {};
    d.route.forEach(j => (per[j.stage] = per[j.stage] || {r: [], b: []}).r.push(j));
    d.branches.forEach(b => (per[b.stage] = per[b.stage] || {r: [], b: []}).b.push(b));
    const order = Object.keys(per).map(Number).sort((a, b) => a - b);
    const fun = d.funnel.map(f => `<a class="e2ef" href="#${esc(f.n)}" data-n="${esc(f.n)}"><b>${num(f.out)}</b><span class="muted">${esc(f.unit)}${f.copies ? ` (${num(f.copies)} copies)` : ''}${f.skipped ? `, ${f.skipped} steps on` : ''}</span></a>`).join('<span class="e2earrow" aria-hidden="true">→</span>');
    const bar = d.route.filter(j => j.share).map(j => `<i title="${esc(tname(j.type))} ${esc(j.n)}: ${fmtT(j.seconds)}, ${j.share}%" style="flex-grow:${j.share}" class="s${j.stage % 6}"></i>`).join('');
    const ends = d.ends.length > 1 ? `<label class="e2eend">Follow the chain to <select id="e2etarget">${d.ends.map(e => `<option value="${e.id}" ${e.id === d.target ? 'selected' : ''}>${esc(e.n)} ${esc(tname(e.type))}${e.res ? `, ${e.res} Å` : ''}${e.status !== 'finished' ? ` (${esc(e.status)})` : ''}</option>`).join('')}</select></label>` : '';
    main.innerHTML = `<div class="jpage e2epage" id="e2epage">
      <div class="jhead"><div class="title"><h1>End to end</h1>
        <div class="sub"><span>${d.totals.route_jobs} jobs on this chain, ${d.totals.jobs} in the project</span>${d.totals.running ? `<span>${d.totals.running} running</span>` : ''}</div></div>
        <div class="acts">${ends}</div></div>
      ${d.route.length ? `<div class="e2esum">
        <div class="e2efun" aria-label="what is left at each stage">${fun || '<span class="muted">no counts yet</span>'}${d.map ? `<span class="e2earrow" aria-hidden="true">→</span><a class="e2ef map" href="#${esc(d.map.n)}" data-n="${esc(d.map.n)}"><b>${num(d.map.v)} <small>Å</small></b><span class="muted">${esc(tname(d.map.type))}</span></a>` : ''}</div>
        <div class="e2etotal"><b>${fmtT(d.totals.route_s) || '–'}</b> <span class="muted">wall time on this chain${d.totals.branch_s ? `, ${fmtT(d.totals.branch_s)} on other jobs` : ''}</span>${bar ? `<div class="e2estack" role="img" aria-label="share of the wall time per job">${bar}</div>` : ''}</div>
      </div>` : '<div class="empty">No jobs yet.</div>'}
      ${d.totals.lost ? `<div class="warn err">${d.totals.lost === 1 ? 'A stage' : d.totals.lost + ' stages'} on this chain lost everything: see below.</div>` : ''}
      <div class="e2elist">${order.map(k => {
        const g = per[k], key = 'b' + k, showAll = seen[key];
        return `<section class="e2estage"><h2>${esc(d.stages[k])}</h2>
          ${g.r.map(j => row(j, d)).join('')}
          ${g.b.length ? `<details class="e2ebranches" data-k="${key}" ${showAll ? 'open' : ''}><summary>${g.b.length} other ${g.b.length === 1 ? 'job' : 'jobs'} at this stage</summary><div class="e2ebrl">${branchRows(g.b.slice(-60))}${g.b.length > 60 ? `<span class="muted">the newest 60 of ${g.b.length}</span>` : ''}</div></details>` : ''}
        </section>`;
      }).join('')}</div></div>`;
    main.scrollTop = keep;
    main.querySelectorAll('[data-n]').forEach(a => a.onclick = e => {
      if (e.metaKey || e.ctrlKey || e.button) return;
      e.preventDefault();
      const m = jobs.find(x => x.name.startsWith(a.dataset.n));
      if (m) leave(m.name);
    });
    main.querySelectorAll('details.e2ebranches').forEach(x => x.ontoggle = () => { seen[x.dataset.k] = x.open; });
    const sel = $('#e2etarget');
    if (sel) sel.onchange = () => { target = +sel.value; refresh(true); };
  }
  function leave(name) { open = false; clearTimeout(timer); showJob(name); }
  async function refresh(force) {
    clearTimeout(timer);
    if (!open) return;
    let d;
    try { d = await api('/api/project/e2e' + (target ? `?target=${target}` : '')); }
    catch (e) { if (open && $('#e2epage') == null) $('#main').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; d = null; }
    if (!open) return;
    if (d) {
      const k = JSON.stringify(d);
      if (force || k !== last || !$('#e2epage')) { last = k; draw(d); }
      if (d.target && !target) target = null;
    }
    timer = setTimeout(refresh, d && (d.totals.running || d.state === 'queued') ? 5000 : 20000);
  }
  function show(chosen) {
    if (typeof chosen === 'number') target = chosen || null;
    current = null; renderList();
    open = true; last = '';
    (window.celerisPageHash || (u => history.replaceState(null, '', u)))('#e2e');
    $('#main').innerHTML = '<div class="jpage e2epage"><div class="jhead"><div class="title"><h1>End to end</h1></div></div><div class="empty">Reading the catalog…</div></div>';
    refresh(true);
    if (innerWidth <= 900) $('#main').scrollIntoView();
  }
  // another page drawn over this one: stop polling
  const mo = new MutationObserver(() => { if (open && !$('#e2epage') && !$('.e2epage')) { open = false; clearTimeout(timer); } });
  mo.observe($('#main'), {childList: true});
  const b = $('#e2ebtn');
  if (b) b.onclick = show;
  window.addEventListener('hashchange', () => { if (location.hash === '#e2e' && !open) show(); });
  typesReady.then(() => setTimeout(() => { if (location.hash === '#e2e' && !noProject && !open) show(); }, 300));
  return {show, isOpen: () => open};
})();
