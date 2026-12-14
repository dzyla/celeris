// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Disk space (Project > Disk space…, #space): where the project's disk goes - by kind and by job, biggest first, as
// bars split by kind - what clearing would free, Clear per job and Clear project… (by size, type, unused, age), the
// Trash and Empty Trash; and on a job page the clear state: cleared (Restore, Run again, Run the chain again), being
// made again, made again (checked against what it was), or "inputs cleared". Sizes come from storage.py's measurement
// (a thread; this page polls /api/project/storage, which never walks the project); clears / runs again go through
// clearing.py (/api/project/storage/clear/plan, clear, restore, rerun, job, trash/empty: storage_api.py).
// CelerisSpace.page(), CelerisSpace.jobBanner(j)
(function () {
  'use strict';
  const css = `
  .spx { display: flex; flex-direction: column; gap: 14px; max-width: 1200px; }
  .spx .sptiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  .spx .sptile { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; min-width: 0; }
  .spx .sptile b { display: block; font-size: 20px; color: var(--ink); font-variant-numeric: tabular-nums; }
  .spx .sptile span { font-size: 12px; color: var(--ink3); }
  .spx .spbar { display: flex; height: 16px; border-radius: 8px; background: var(--well); border: 1px solid var(--line); overflow: hidden; }
  .spx .spbar span { display: block; height: 100%; min-width: 0; }
  .spx .spleg { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 12.5px; color: var(--ink2); margin-top: 6px; }
  .spx .spleg i, .spx .spkey i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
  .spx .vcard h3 { margin: 0 0 8px; font-size: 14px; display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: baseline; }
  .spx .vcard h3 .muted { font-weight: 400; font-size: 12.5px; }
  .spx .sprows { display: flex; flex-direction: column; }
  .spx .sprow { display: grid; grid-template-columns: minmax(0, 15rem) minmax(0, 1fr) 6.2rem 7.6rem; gap: 4px 10px; align-items: center;
    padding: 5px 2px; border-bottom: 1px solid var(--line); font-size: 12.5px; }
  .spx .sprow:last-child { border-bottom: 0; }
  .spx .sprow .nm { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .spx .sprow .nm a { color: var(--ink); text-decoration: none; } .spx .sprow .nm a:hover { text-decoration: underline; }
  .spx .sprow .nm small { display: block; color: var(--ink3); overflow: hidden; text-overflow: ellipsis; }
  .spx .sprow .jb { height: 12px; border-radius: 6px; background: var(--well); overflow: hidden; display: flex; }
  .spx .sprow .jb span { height: 100%; display: block; }
  .spx .sprow .sz { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .spx .sprow .sz small { display: block; color: var(--ink3); }
  .spx .sprow .ac { text-align: right; } .spx .sprow .ac button { padding: 3px 10px; font-size: 12px; }
  .spx .tag { display: inline-block; font-size: 11px; border-radius: 6px; padding: 0 6px; margin-left: 6px; border: 1px solid var(--line); color: var(--ink2); }
  .spx .tag.cl { border-color: var(--you); color: var(--you); } .spx .tag.rr { border-color: var(--data); color: var(--data); }
  .spx .spfil { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; font-size: 12.5px; margin-bottom: 8px; }
  .spx .spfil label { display: inline-flex; gap: 6px; align-items: center; } .spx .spfil input[type=number] { width: 5.5rem; }
  .spx .spchips { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 8px; }
  .spx .spchips button { padding: 2px 9px; font-size: 12px; border-radius: 12px; } .spx .spchips button.on { border-color: var(--data); color: var(--data); }
  .spx .spacts { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-top: 10px; }
  .spx .spmsg { font-size: 12.5px; color: var(--ink2); overflow-wrap: anywhere; }
  .spx .spprog { height: 4px; background: var(--well); border-radius: 2px; overflow: hidden; } .spx .spprog span { display: block; height: 100%; background: var(--data); }
  .spx .sprow input[type=checkbox] { margin-right: 6px; }
  .spx details.spmore summary { cursor: pointer; font-size: 12.5px; color: var(--ink2); }
  .spban { margin: 0 0 10px; } .spban .spbb { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; } .spban .spbb button { padding: 4px 12px; }
  @media (max-width: 760px) {
    .spx .sprow { grid-template-columns: minmax(0, 1fr) auto; }
    .spx .sprow .jb { grid-column: 1 / -1; order: 3; }
    .spx .sprow .ac { grid-column: 1 / -1; text-align: left; order: 4; }
  }`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);

  const KINDS = [['micrographs', 'Micrographs', 'var(--data)'], ['particles', 'Particle stacks', 'var(--you)'],
    ['maps', 'Maps, masks, tomograms', '#8e7cc3'], ['caches', 'Dashboard caches', 'var(--ink3)'],
    ['logs', 'Logs', 'var(--serious)'], ['trash', 'Trash', '#6b4f4f'], ['backups', 'Catalog backups', '#5b7a8c'], ['other', 'Tables, figures, other', 'var(--line)']];
  const CLEARS = ['micrographs', 'particles', 'maps'];
  const B = b => { for (const [u, s] of [['TB', 1e12], ['GB', 1e9], ['MB', 1e6], ['kB', 1e3]]) if (Math.abs(b) >= s) return (b / s).toFixed(1) + ' ' + u; return (b || 0) + ' B'; };
  const E = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const age = t => { if (!t) return ''; const d = Math.max(0, Date.now() / 1000 - t) / 86400; return d < 1 ? 'today' : d < 2 ? '1 day ago' : d < 60 ? Math.round(d) + ' days ago' : Math.round(d / 30) + ' months ago'; };
  const when = t => t ? new Date(t * 1000).toLocaleString([], {year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}) : '';
  const call = (url, body) => (typeof api === 'function' ? api(url, body) : fetch(url, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {})
    .then(async r => { const d = await r.json().catch(() => ({})); if (!r.ok) throw new Error(d.detail || r.statusText); return d; }));
  const confirmIt = (msg, opts) => (typeof window.ask === 'function' ? window.ask(msg, opts) : Promise.resolve(window.confirm(msg)));
  const kindText = k => ({micrographs: 'micrographs', particles: 'particle stacks', maps: 'maps'})[k] || k;
  const kindsLine = ks => CLEARS.filter(k => (ks || {})[k]).map(k => `${kindText(k)} ${B(ks[k])}`).join(', ');
  const RERUN = {exact: 'Run again makes the same files in place (checked after the run)', new: 'Run again: a new run in place (not bit for bit)',
    as_new: 'Run again: as a new job (jobs after it chose from its classes)', none: 'cannot run again'};
  const jobLink = n => `<a href="#${E(n.slice(0, 3))}" data-job="${E(n)}">${E(n)}</a>`;
  const wireLinks = el => el.querySelectorAll('a[data-job]').forEach(a => a.onclick = e => { if (typeof showJob === 'function') { e.preventDefault(); showJob(a.dataset.job, true); } });
  const refreshList = () => { if (typeof load === 'function') try { load(); } catch (e) {} };

  // run a cleared job again: the server says when it needs a confirmation (finished jobs used it), the chain
  // (cleared inputs first) or a new job (classes): asked here, then sent again
  async function runAgain(name, opts = {}) {
    for (let i = 0; i < 4; i++) {
      try {
        const r = await call('/api/project/storage/rerun', {job: name, ...opts});
        const notes = Object.entries(r.notes || {}).map(([n, t]) => `${n}: ${t}`).join('\n\n');
        await (typeof window.tell === 'function' ? window.tell(`Queued to run again: ${r.queued.join(', ')}.\n\n${notes}`) : Promise.resolve());
        refreshList();
        return r;
      } catch (e) {
        const m = e.message || '';
        if (/Confirm to run it again/.test(m) && !opts.confirm) {
          if (!(await confirmIt(m.replace(/ Confirm to run it again$/, '') + '\n\nRun it again in place?', {ok: 'Run again'}))) return null;
          opts = {...opts, confirm: true};
        } else if (/run the chain again/i.test(m) && !opts.chain) {
          if (!(await confirmIt(m.replace(/ - or run the chain again.*$/, '') + '\n\nRun the chain again: the cleared inputs first, in order, then this job?', {ok: 'Run the chain again'}))) return null;
          opts = {...opts, chain: true};
        } else if (/as a new job instead/.test(m) && !opts.as_new) {
          if (!(await confirmIt(m + '\n\nRun it again as a new job?', {ok: 'New job'}))) return null;
          opts = {...opts, as_new: true};
        } else { await (window.tell ? window.tell(m) : Promise.resolve(window.alert(m))); return null; }
      }
    }
    return null;
  }

  // confirm and clear: the server's dry run lists what goes; the number of files it counted is the confirmation
  async function clearJobs(ids, del) {
    const p = await call('/api/project/storage/clear/plan', {jobs: ids});
    if (!p.jobs.length) { await window.tell((p.refused || []).map(x => `${x.job}: ${x.why}`).join('\n') || 'Nothing to clear.'); return null; }
    const lines = p.jobs.slice(0, 14).map(j => `${j.job}: ${B(j.bytes)} (${kindsLine(j.kinds)})${j.used_by.length ? ` · used by ${j.used_by.slice(0, 4).join(', ')}${j.used_by.length > 4 ? '…' : ''}` : ''}${j.warning ? `\n   ! ${j.warning}` : ''}`);
    const more = p.jobs.length > 14 ? `\n… and ${p.jobs.length - 14} more jobs` : '';
    const ref = (p.refused || []).length ? `\n\nNot cleared:\n${p.refused.slice(0, 8).map(x => `${x.job}: ${x.why}`).join('\n')}${p.refused.length > 8 ? '\n…' : ''}` : '';
    const where = del ? 'They are DELETED now - this cannot be undone (Run again makes them again).'
      : `They are moved to Trash/ (nothing is deleted yet: Restore puts them back; Empty Trash frees the space).`;
    const ok = await confirmIt(`Clear ${p.jobs.length} job${p.jobs.length > 1 ? 's' : ''}: ${p.files.toLocaleString()} files, ${B(p.bytes)}${p.caches ? ` (+ ${B(p.caches)} of dashboard caches, deleted)` : ''}?\n\n${lines.join('\n')}${more}\n\n${where}\n\n`
      + 'Kept: every job\'s settings, key numbers, figures, logs and tables (particles, poses, classes), so the jobs stay in the list and the jobs after them keep their inputs. '
      + 'A job that needs a cleared job\'s files (a refinement on cleared particle stacks, a picking job on cleared micrographs) says so and waits for Run again.' + ref,
    {ok: del ? `Delete ${B(p.bytes)}` : `Clear ${B(p.bytes)}`, danger: true});
    if (!ok) return null;
    const r = await call('/api/project/storage/clear', {jobs: p.jobs.map(j => j.id), confirm: p.files, delete: !!del});
    refreshList();
    return r;
  }

  async function restore(name) {
    const r = await call('/api/project/storage/restore', {job: name});
    refreshList();
    return r;
  }

  // ---------------------------------------------------------------------------------------------- the page
  async function page() {
    if (typeof current !== 'undefined') { try { current = null; renderList(); } catch (e) {} }
    if (typeof closeMenus === 'function') closeMenus(null);
    try { history.replaceState(null, '', '#space'); } catch (e) {}
    const main = document.getElementById('main');
    main.innerHTML = `<div class="head"><div class="title"><h1>Disk space</h1>
        <div class="sub">Where the project's disk goes, by kind and by job, and what clearing would free. A cleared job keeps its settings, numbers, figures and tables; <b>Run again</b> makes its files again in place.
          <a href="/docs/guide-shared#disk-space" target="_blank" rel="noopener">Guide</a></div></div><div></div>
        <div class="acts"><button id="spre">Measure again</button><button class="go" id="spclr">Clear project…</button></div></div>
      <div class="pane spx" id="spx"><p class="muted">measuring…</p></div>`;
    let S = null, timer = null, msg = '', showAll = false, panel = false, del = false;
    const F = {min: 1, types: new Set(), unused: false, older: 0};
    const picked = new Set();
    const box = document.getElementById('spx');
    const alive = () => box.isConnected;
    async function poll(first) {
      clearTimeout(timer);
      if (!alive()) return;
      try { S = first ? await call('/api/project/storage/measure', {}) : await call('/api/project/storage'); }
      catch (e) { box.innerHTML = `<p class="err">${E(e.message)}</p>`; return; }
      draw();
      if (S.status === 'measuring') timer = setTimeout(() => poll(false), 800);
    }
    const matches = R => R.jobs.filter(j => j.clear_ok && j.clearable >= F.min * 1e9 && (!F.types.size || F.types.has(j.type))
      && (!F.unused || !j.used_by.length) && (!F.older || (Date.now() / 1000 - (j.created || j.updated)) >= F.older * 86400));
    function draw() {
      if (!alive()) return;
      const R = S && S.result, meas = S && S.status === 'measuring';
      const prog = meas ? `<div class="spprog" role="progressbar" aria-label="measuring"><span style="width:${S.total ? (100 * S.done / S.total).toFixed(1) : 0}%"></span></div>
        <p class="muted">measuring… ${S.done || 0} of ${S.total || '?'} jobs, ${B(S.bytes || 0)} so far${R ? ' (below: the last measurement)' : ''}</p>` : '';
      if (!R) { box.innerHTML = S && S.status === 'failed' ? `<p class="err">The measurement failed: ${E(S.error)}</p>` : prog || '<p class="muted">measuring…</p>'; return; }
      const d = R.disk, top = Math.max(1, ...R.jobs.map(j => j.bytes));
      const kb = KINDS.map(([k, , c]) => R.kinds[k] ? `<span style="width:${(100 * R.kinds[k] / Math.max(1, R.total)).toFixed(2)}%;background:${c}" title="${E(k)} ${B(R.kinds[k])}"></span>` : '').join('');
      const leg = KINDS.filter(([k]) => R.kinds[k]).map(([k, n, c]) => `<span><i style="background:${c}"></i>${E(n)} ${B(R.kinds[k])} · ${(100 * R.kinds[k] / Math.max(1, R.total)).toFixed(0)}%</span>`).join('');
      const cleared = R.jobs.filter(j => j.clear_state);
      const freed = cleared.reduce((a, j) => a + ((j.cleared || {}).bytes || 0), 0);
      const tiles = [[B(R.total), `in the project's folder · ${R.files.toLocaleString()} files`], [d ? B(d.free) : '–', d ? `free on the disk of ${B(d.total)}` : 'disk not read'],
        [B(R.clearable || 0), 'clearing every job that can be cleared would free'], [B(R.trash), `in the Trash${R.trash ? ' (Empty Trash frees it)' : ''}`],
        [String(cleared.length), cleared.length ? `jobs cleared (${B(freed)} of files)` : 'jobs cleared']];
      const jobs = R.jobs.slice().sort((a, b) => b.bytes - a.bytes);
      const shown = showAll ? jobs : jobs.slice(0, 30);
      const segs = j => KINDS.map(([k, , c]) => j.kinds[k] ? `<span style="width:${(100 * j.kinds[k] / top).toFixed(2)}%;background:${c}" title="${E(k)} ${B(j.kinds[k])}"></span>` : '').join('');
      const stateTag = j => j.clear_state === 'cleared' ? `<span class="tag cl" title="cleared ${E(when((j.cleared || {}).time))}: ${E(kindsLine((j.cleared || {}).kinds))}${(j.cleared || {}).held ? ' (in the Trash)' : ' (deleted)'}">cleared ${B((j.cleared || {}).bytes)}</span>`
        : j.clear_state === 'rerunning' ? '<span class="tag rr">being made again</span>' : '';
      const act = j => j.clear_state === 'cleared'
        ? `${(j.cleared || {}).held ? `<button class="quiet" data-rs="${E(j.name)}" title="put its files back from the Trash (exact, instant)">Restore</button> ` : ''}<button data-ra="${E(j.name)}" title="${E(RERUN[j.rerun] || '')}">Run again</button>`
        : j.clear_ok ? `<button class="quiet" data-cl="${j.id}" title="${E('clear: ' + kindsLine(j.kinds) + ' · ' + (RERUN[j.rerun] || ''))}">Clear ${B(j.clearable)}</button>`
        : j.free && j.free.n && window.CelerisStorage && CelerisStorage.freeMics ? `<button class="quiet" data-fr="${j.id}" title="${E('its micrographs every job reading them has picked and extracted (it runs, so it is not cleared as a whole); kept: statistics, previews, picks, particles; rebuildable from the movies')}">Free ${B(j.free.bytes)} picked and extracted</button>`
        : `<span class="muted" title="${E(j.clear_why)}">${E(j.clear_state ? '' : shortWhy(j.clear_why))}</span>`;
      const row = j => `<div class="sprow" data-id="${j.id}"><div class="nm">${jobLink(j.name)}${stateTag(j)}<small>${E(j.type)} · ${E(j.status === 'cancelled' ? 'stopped' : j.status)} · ${E(age(j.created || j.updated))}${j.used_by.length ? ` · used by ${j.used_by.length}` : ''}${j.links.length ? ' · linked folder' : ''}</small></div>
        <div class="jb" role="img" aria-label="${E(j.name)}: ${B(j.bytes)}">${segs(j)}</div>
        <div class="sz">${B(j.bytes)}${j.clearable ? `<small>${B(j.clearable)} clearable</small>` : ''}</div><div class="ac">${act(j)}</div></div>`;
      const trash = R.trash_entries || [];
      const trashHtml = trash.length ? `<div class="sprows">${trash.slice().sort((a, b) => b.bytes - a.bytes).slice(0, 40).map(t => `<div class="sprow"><div class="nm">${E(t.name)}<small>${E(t.what)}</small></div><div class="jb"><span style="width:${(100 * t.bytes / Math.max(1, ...trash.map(x => x.bytes))).toFixed(1)}%;background:#6b4f4f"></span></div><div class="sz">${B(t.bytes)}</div><div class="ac"></div></div>`).join('')}</div>
        ${trash.length > 40 ? `<p class="muted">… and ${trash.length - 40} more</p>` : ''}
        <div class="spacts"><button class="danger" id="spempty">Empty Trash (${B(trash.reduce((a, t) => a + t.bytes, 0))})…</button><span class="muted">Deleted jobs, earlier runs and cleared files, for good. Cleared jobs can still run again; Restore is then no longer possible.</span></div>`
        : '<p class="muted">The Trash is empty.</p>';
      // Clear project…: filters over the measurement, ticks, then the server's plan and confirmation
      const m = panel ? matches(R) : [];
      if (panel) { for (const id of [...picked]) if (!m.some(j => j.id === id)) picked.delete(id); }
      const types = [...new Set(R.jobs.filter(j => j.clear_ok).map(j => j.type))].sort();
      const sel = m.filter(j => picked.has(j.id));
      const panelHtml = panel ? `<div class="vcard" id="sppanel"><h3>Clear project <span class="muted">choose the jobs: each keeps its record and can run again</span></h3>
        <div class="spfil"><label>at least <input type="number" id="spmin" min="0" step="0.1" value="${F.min}"> GB</label>
          <label><input type="checkbox" id="spunused" ${F.unused ? 'checked' : ''}> used by no other job</label>
          <label>older than <input type="number" id="spolder" min="0" step="1" value="${F.older}"> days</label>
          <label><input type="checkbox" id="spdel" ${del ? 'checked' : ''}> delete now (no Trash)</label></div>
        <div class="spchips" aria-label="job types">${types.map(t => `<button data-t="${E(t)}" class="${F.types.has(t) ? 'on' : ''}">${E(t)}</button>`).join('')}${F.types.size ? '<button data-t="" class="quiet">all types</button>' : ''}</div>
        ${m.length ? `<div class="sprows">${m.map(j => `<div class="sprow"><div class="nm"><label><input type="checkbox" class="sppick" data-id="${j.id}" ${picked.has(j.id) ? 'checked' : ''}>${E(j.name)}</label><small>${E(j.type)} · ${E(age(j.created || j.updated))}${j.used_by.length ? ` · used by ${E(j.used_by.slice(0, 3).join(', '))}${j.used_by.length > 3 ? '…' : ''}` : ''}</small></div>
          <div class="jb">${segs(j)}</div><div class="sz">${B(j.clearable)}</div><div class="ac"><span class="muted">${E({exact: 'exact rerun', new: 'new run', as_new: 'as a new job', none: ''}[j.rerun] || '')}</span></div></div>`).join('')}</div>`
        : '<p class="muted">No job matches: lower the size, or untick a filter.</p>'}
        <div class="spacts"><button class="quiet" id="spall" ${m.length ? '' : 'disabled'}>Tick all ${m.length}</button><button class="danger" id="spgo" ${sel.length ? '' : 'disabled'}>${sel.length ? `${del ? 'Delete' : 'Clear'} ${sel.length} job${sel.length > 1 ? 's' : ''} (${B(sel.reduce((a, j) => a + j.clearable, 0))})…` : 'Tick jobs to clear'}</button>
          <button class="quiet" id="spclose">Close</button></div></div>` : '';
      box.innerHTML = `${prog}<div class="sptiles">${tiles.map(([v, t]) => `<div class="sptile"><b>${E(v)}</b><span>${E(t)}</span></div>`).join('')}</div>
        ${msg ? `<div class="spmsg" id="spmsg">${E(msg)}</div>` : ''}
        ${panelHtml}
        <div class="vcard"><h3>By kind <span class="muted">measured ${E(when(R.measured))}</span></h3><div class="spbar" role="img" aria-label="space by kind">${kb}</div><div class="spleg">${leg}</div>
          <p class="help">Clearing moves micrographs, particle stacks and maps (and deletes the dashboard's caches). The movies an Import registered are outside the project and are not counted or touched; imported files are never cleared.</p></div>
        <div class="vcard"><h3>Jobs by size <span class="muted">${jobs.length} jobs; the bar is split by kind, scaled to the largest</span></h3>
          <div class="sprows" id="spjobs">${shown.map(row).join('')}</div>
          ${jobs.length > shown.length ? `<p><button class="quiet" id="spmore">Show all ${jobs.length} jobs</button></p>` : ''}</div>
        <div class="vcard"><h3>Trash <span class="muted">${B(R.trash)}</span></h3>${trashHtml}</div>`;
      wireLinks(box);
      const say = t => { msg = t; draw(); };
      const done = r => { if (r && r.state) { S = r.state; if (S.status === 'measuring') timer = setTimeout(() => poll(false), 800); } draw(); };
      box.querySelectorAll('[data-cl]').forEach(b => b.onclick = async () => {
        try { const r = await clearJobs([+b.dataset.cl], false); if (r) { msg = `Cleared ${B(r.bytes)} (${r.files} files) to the Trash` + errs(r.results); done(r); } } catch (e) { say(e.message); } });
      box.querySelectorAll('[data-fr]').forEach(b => b.onclick = () => CelerisStorage.freeMics(R.jobs.find(j => j.id === +b.dataset.fr), t => { msg = t; poll(false); }));
      box.querySelectorAll('[data-ra]').forEach(b => b.onclick = async () => { const r = await runAgain(b.dataset.ra); if (r) say(`Queued to run again: ${r.queued.join(', ')}`); });
      box.querySelectorAll('[data-rs]').forEach(b => b.onclick = async () => {
        try { const r = await restore(b.dataset.rs); msg = `${r.job}: ${r.restored} files back from the Trash${r.n_failed ? `, ${r.n_failed} could not` : ''}`; done(r); } catch (e) { say(e.message); } });
      if (box.querySelector('#spmore')) box.querySelector('#spmore').onclick = () => { showAll = true; draw(); };
      const em = box.querySelector('#spempty');
      if (em) em.onclick = async () => {
        const ok = await confirmIt(`Delete everything in the Trash for good: ${trash.length} entries, ${B(trash.reduce((a, t) => a + t.bytes, 0))}?\n\n`
          + trash.slice(0, 12).map(t => `${t.name} (${t.what}): ${B(t.bytes)}`).join('\n') + (trash.length > 12 ? `\n… and ${trash.length - 12} more` : '')
          + '\n\nThis cannot be undone. Cleared jobs can still run again (their settings and inputs are kept).', {ok: 'Empty Trash', danger: true});
        if (!ok) return;
        try { const r = await call('/api/project/storage/trash/empty', {confirm: trash.length}); msg = `Trash emptied: ${r.deleted} entries, ${B(r.bytes)} freed${r.failed.length ? `; ${r.failed.length} failed: ${r.failed[0].error}` : ''}`; done(r); }
        catch (e) { say(e.message); }
      };
      if (panel) {
        const num = (id, k) => { const el = box.querySelector(id); el.onchange = () => { F[k] = Math.max(0, +el.value || 0); draw(); }; };
        num('#spmin', 'min'); num('#spolder', 'older');
        box.querySelector('#spunused').onchange = e => { F.unused = e.target.checked; draw(); };
        box.querySelector('#spdel').onchange = e => { del = e.target.checked; draw(); };
        box.querySelectorAll('.spchips button').forEach(b => b.onclick = () => { const t = b.dataset.t; if (!t) F.types.clear(); else if (F.types.has(t)) F.types.delete(t); else F.types.add(t); draw(); });
        box.querySelectorAll('.sppick').forEach(c => c.onchange = () => { (c.checked ? picked.add(+c.dataset.id) : picked.delete(+c.dataset.id)); draw(); });
        box.querySelector('#spall').onclick = () => { m.forEach(j => picked.add(j.id)); draw(); };
        box.querySelector('#spclose').onclick = () => { panel = false; draw(); };
        box.querySelector('#spgo').onclick = async () => {
          try { const r = await clearJobs(sel.map(j => j.id), del); if (r) { picked.clear(); msg = `${r.deleted ? 'Deleted' : 'Cleared'} ${B(r.bytes)} (${r.files.toLocaleString()} files) of ${r.results.filter(x => !x.error).length} jobs${r.deleted ? '' : ' to the Trash'}` + errs(r.results); done(r); } }
          catch (e) { say(e.message); }
        };
      }
    }
    const errs = rs => { const e = (rs || []).filter(x => x.error); return e.length ? '; not cleared: ' + e.map(x => `${x.job}: ${x.error}`).join('; ') : ''; };
    document.getElementById('spre').onclick = () => poll(true);
    document.getElementById('spclr').onclick = () => { panel = true; draw(); const p = document.getElementById('sppanel'); if (p) p.scrollIntoView({block: 'nearest'}); };
    poll(true);
  }
  const shortWhy = w => !w ? '' : /nothing heavy/.test(w) ? 'nothing heavy' : /imported/.test(w) ? 'imported' : /reads it/.test(w) ? 'in use' : /Live/.test(w) ? 'Live job'
    : /failed or stopped/.test(w) ? 'not finished' : /another project/.test(w) ? 'other project' : /running|queued|waiting/.test(w) ? 'active' : '';

  // ---------------------------------------------------------------------------------------------- a job page
  async function jobBanner(j) {
    const anyCleared = typeof jobs !== 'undefined' && Array.isArray(jobs) && jobs.some(x => x.cleared);
    const p = j.params || {};
    if (!anyCleared && !p.cleared && !p.rerun_after_clear) return;
    let s;
    try { s = await call('/api/project/storage/job?job=' + encodeURIComponent(j.name)); } catch (e) { return; }
    if (typeof current !== 'undefined' && current !== j.name) return;
    const stage = document.getElementById('stage');
    if (!stage || document.getElementById('spban')) return;
    let html = '', btns = '';
    const c = s.cleared || {}, r = s.rerun_after_clear || {};
    if (s.state === 'cleared') {
      html = `<b>Cleared to free disk space</b> ${E(when(c.time))}: ${E(kindsLine(c.kinds) || B(c.bytes))} (${c.deleted ? 'deleted' : 'in the Trash'}). Its settings, key numbers, figures and tables are kept, and the jobs made from it keep their inputs; what needs its files waits for Run again. `
        + (s.rerun === 'exact' ? 'Run again makes the same files in place: ' : s.rerun === 'as_new' ? 'Run again makes a new job (jobs after it chose from its classes): ' : 'Run again runs it once more in place: ') + E(s.note || '');
      if (s.refusal && !/new job/.test(s.refusal)) html += `<div class="muted">${E(s.refusal)}</div>`;
      btns = `${s.restorable ? '<button class="go" data-b="restore" title="put its files back from the Trash: exact, instant">Restore from Trash</button>' : ''}
        <button class="${s.restorable ? '' : 'go'}" data-b="rerun" ${s.refusal && !/new job/.test(s.refusal) ? 'disabled' : ''}>Run again</button>
        ${(s.chain || []).length > 1 ? `<button data-b="chain" title="${E(s.chain.join(' → '))}">Run the chain again (${s.chain.length} jobs)</button>` : ''}`;
    } else if (s.state === 'rerunning') {
      html = `<b>Being made again after a clear</b> (${E(j.status)}): ${E(r.note || s.note || '')}`;
    } else if (r.done && r.check) {
      const k = r.check;
      const t = k.exact_uids != null ? (k.exact_uids ? `the same ${(k.particles_after || 0).toLocaleString()} particle uids as before` : `the particles differ: ${k.particles_before} before, ${k.particles_after} now${k.lost != null ? ` (${k.lost} not made again, ${k.added} new)` : ''}${k.code ? '; ' + k.code : ''}`)
        : k.max_defocus_change_a != null ? `${k.micrographs_after} micrographs, defocus change up to ${k.max_defocus_change_a} Å (median ${k.median_defocus_change_a} Å)`
        : Object.keys(r.before || {}).length ? Object.keys(r.before).map(x => `${x} ${r.before[x]} → ${(r.after || {})[x] ?? '–'}`).join(', ') : '';
      html = `<b>Made again after a clear</b> ${E(when(r.finished))}${t ? ': ' + E(t) : ''}.`;
    } else if ((s.needs || []).length) {
      const n = s.needs;
      html = `<b>Inputs cleared</b> - ${n.map(x => `${jobLink(x.name)} (${E(x.what_text)}, ${B(x.bytes)}${x.state === 'rerunning' ? ', being made again' : ''})`).join('; ')}. This job's results are kept; running it again, or a job on what it reads, needs ${n.length > 1 ? 'those files' : 'that job\'s files'} back first.`;
      const todo = n.filter(x => x.state === 'cleared');
      btns = todo.map(x => `<button data-b="input" data-n="${E(x.name)}">Run ${E(x.name.slice(0, 3))} again</button>`).join('')
        + ((s.chain || []).length > 1 ? `<button data-b="chain" title="${E(s.chain.join(' → '))}">Run the chain again (${s.chain.length} jobs)</button>` : '');
    }
    if (!html) return;
    const div = document.createElement('div');
    div.id = 'spban'; div.className = 'warn spban';
    div.innerHTML = `${html}${btns ? `<div class="spbb">${btns}</div>` : ''}`;
    stage.parentNode.insertBefore(div, stage);
    wireLinks(div);
    const again = () => { if (typeof showJob === 'function') showJob(j.name, false); };
    div.querySelectorAll('button[data-b]').forEach(b => b.onclick = async () => {
      b.disabled = true;
      try {
        if (b.dataset.b === 'restore') { const x = await restore(j.name); await window.tell(`${x.restored} files back from the Trash${x.n_failed ? `; ${x.n_failed} could not come back` : ''}.`); }
        else if (b.dataset.b === 'rerun') await runAgain(j.name);
        else if (b.dataset.b === 'chain') await runAgain(j.name, {chain: true});
        else if (b.dataset.b === 'input') await runAgain(b.dataset.n);
      } catch (e) { await window.tell(e.message); }
      again();
    });
  }

  window.CelerisSpace = {page, jobBanner, runAgain};
  const btn = document.getElementById('spacebtn');
  if (btn) btn.onclick = () => page();
  if (location.hash === '#space') setTimeout(page, 0);
})();
