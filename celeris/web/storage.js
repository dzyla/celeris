// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Project storage: the card of Project -> Compute & storage (compute.js computePage) that shows what the project's
// folder holds - by kind and per job - and cleans up: purge a MotionCtf / Extract job's micrographs / stacks (rebuild
// makes them again), clear the dashboard's caches (previews, map snapshots, 3D views: made again when shown), move
// failed / stopped jobs to Trash/. Sizes come from storage.py, measured on a thread when this card asks
// (/api/project/storage/measure), read back while it measures (/api/project/storage): the job list's poll never walks.
// Purge, Clear caches and Move to Trash run on a thread too (storage.start_op, background: true): the card shows their
// progress from the same GET (its "op": job, files and bytes of the totals, the file at hand, refusals), its buttons
// off while one runs, then what it did; a page opened meanwhile shows it going on.
// Links to other disks are deleted through only when marked as this project's (storage.py): "Claim linked folders…"
// (/api/project/storage/claim) lists them and marks them on confirmation.
// CelerisStorage.card(box)
(function () {
  'use strict';
  const css = `
  .stg .stghead { display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: baseline; margin: 0 0 6px; }
  .stg .stghead b { font-size: 18px; color: var(--ink); } .stg .stghead .muted { font-size: 12.5px; }
  .stg .stgbar { display: flex; height: 14px; border-radius: 7px; background: var(--well); border: 1px solid var(--line); overflow: hidden; margin: 8px 0 6px; }
  .stg .stgbar span { display: block; height: 100%; min-width: 0; }
  .stg .stgleg { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 12.5px; color: var(--ink2); margin-bottom: 10px; }
  .stg .stgleg i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
  .stg .stgacts { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0; }
  .stg .stgtab { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .stg .stgtab th { text-align: left; font-weight: 500; color: var(--ink3); white-space: nowrap; padding: 4px 8px; border-bottom: 1px solid var(--line); cursor: pointer; user-select: none; }
  .stg .stgtab th[data-k=""] { cursor: default; } .stg .stgtab th.on { color: var(--ink); }
  .stg .stgtab td { padding: 3px 8px; border-bottom: 1px solid var(--line); vertical-align: top; } .stg .stgtab td.n { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .stg .stgtab tr.purged td:nth-child(2) { color: var(--ink3); }
  .stg .stgwrap { max-height: 28rem; overflow: auto; border: 1px solid var(--line); border-radius: 8px; }
  .stg .stgwrap thead th { position: sticky; top: 0; background: var(--surface); }
  .stg .stglink { font-size: 12.5px; margin: 4px 0; overflow-wrap: anywhere; }
  .stg .stgprog { height: 4px; background: var(--well); border-radius: 2px; overflow: hidden; margin: 6px 0; } .stg .stgprog span { display: block; height: 100%; background: var(--data); }
  .stg h4 { margin: 16px 0 6px; font-size: 13px; color: var(--ink); }
  .stg .stgfree { border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; margin: 6px 0; font-size: 12.5px; }
  .stg .stgfree .stgfacts { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; margin-top: 6px; }
  .stg .stgfree ul { margin: 4px 0 0 18px; padding: 0; color: var(--ink2); }
  .stg .stgop { border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; margin: 8px 0; font-size: 12.5px; background: var(--well); }
  .stg .stgop .stgopbar { height: 8px; background: var(--surface); border: 1px solid var(--line); border-radius: 4px; overflow: hidden; margin: 6px 0 4px; }
  .stg .stgop .stgopbar span { display: block; height: 100%; background: var(--data); transition: width .3s; }
  .stg .stgop .stgopcur { color: var(--ink3); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; direction: rtl; text-align: left; }
  .stg .stgop ul { margin: 4px 0 0 18px; padding: 0; color: var(--ink2); } .stg .stgop .stgophd { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
  .stg .stgop .stgopx { margin-left: auto; padding: 0 6px; }
  @media (max-width: 700px) { .stg .stgtab .wide { display: none; } }   /* (and by the card's width: layout.css, container stg) */`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);

  const KINDS = [['micrographs', 'Micrographs', 'var(--data)'], ['particles', 'Particle stacks', 'var(--you)'],
    ['maps', 'Maps, masks, tomograms', '#8e7cc3'], ['caches', 'Dashboard caches', 'var(--ink3)'],
    ['logs', 'Logs', 'var(--serious)'], ['trash', 'Trash (deleted jobs)', '#6b4f4f'], ['backups', 'Catalog backups', '#5b7a8c'], ['other', 'Other', 'var(--line)']];
  const B = b => { for (const [u, s] of [['TB', 1e12], ['GB', 1e9], ['MB', 1e6], ['kB', 1e3]]) if (Math.abs(b) >= s) return (b / s).toFixed(1) + ' ' + u; return (b || 0) + ' B'; };
  const E = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const ago = t => { const s = Math.max(0, Date.now() / 1000 - t); return s < 90 ? Math.round(s) + ' s ago' : s < 5400 ? Math.round(s / 60) + ' min ago' : (s / 3600).toFixed(1) + ' h ago'; };
  const call = (url, body) => (typeof api === 'function' ? api(url, body) : fetch(url, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {}).then(r => r.json()));
  const confirmIt = (msg, opts) => (typeof ask === 'function' ? ask(msg, opts) : Promise.resolve(window.confirm(msg)));

  function card(box) {
    let S = null, sort = {k: 'bytes', d: -1}, all = false, timer = null, msg = '';
    const ticked = new Set(), tickedDel = new Set();      // kept while a measurement redraws the card
    const alive = () => box.isConnected;
    async function poll(first) {
      clearTimeout(timer);
      if (!alive()) return;
      try {
        S = await call('/api/project/storage');           // (a clean-up running: shown as it goes, not measured under it)
        if (first && !running()) S = await call('/api/project/storage/measure', {});
      } catch (e) { box.innerHTML = `<p class="err">${E(e.message)}</p>`; return; }
      draw();
      if (S.status === 'measuring' || running() || (S.op && S.op.measuring)) timer = setTimeout(() => poll(false), running() ? 600 : 800);
    }
    const running = () => !!(S && S.op && S.op.status === 'running');
    const res = () => S && S.result;
    function draw() {
      if (!alive()) return;
      const R = res();
      const meas = S.status === 'measuring', busy = running();
      const prog = meas ? `<div class="stgprog" role="progressbar" aria-label="measuring"><span style="width:${S.total ? (100 * S.done / S.total).toFixed(1) : 0}%"></span></div>
        <p class="muted" id="stgmeas">measuring… ${S.done || 0} of ${S.total || '?'} jobs, ${B(S.bytes || 0)} so far${R ? ' (below: the last measurement)' : ''}</p>` : '';
      if (!R) {
        box.innerHTML = `<div class="stg">${S.status === 'failed' ? `<p class="err">The measurement failed: ${E(S.error)}</p>` : prog || '<p class="muted">measuring…</p>'}</div>`;
        return;
      }
      const d = R.disk;
      const bar = KINDS.map(([k, , c]) => R.kinds[k] ? `<span style="width:${(100 * R.kinds[k] / Math.max(1, R.total)).toFixed(2)}%;background:${c}" title="${E(k)}"></span>` : '').join('');
      const leg = KINDS.filter(([k]) => R.kinds[k]).map(([k, n, c]) => `<span><i style="background:${c}"></i>${E(n)} ${B(R.kinds[k])}</span>`).join('');
      const links = (R.linked || []).map(l => `<div class="stglink">${E(l.job)}: its ${E(l.what)} is a link to <code>${E(l.target)}</code>${l.other_project
        ? ` <span class="err">in another project (${E(l.other_project)}): nothing there is purged or cleared from here</span>` : ' (another disk: counted here)'}</div>`).join('');
      const jobs = R.jobs.slice().sort((a, b) => { const x = val(a, sort.k), y = val(b, sort.k); return (x < y ? -1 : x > y ? 1 : 0) * sort.d; });
      const shown = all ? jobs : jobs.slice(0, 40);
      const th = (k, t, cls = '') => `<th data-k="${k}" class="${cls} ${sort.k === k ? 'on' : ''}">${t}${sort.k === k ? (sort.d < 0 ? ' ▾' : ' ▴') : ''}</th>`;
      const row = j => `<tr class="${j.purged ? 'purged' : ''}"><td><input type="checkbox" class="stgsel" data-id="${j.id}" aria-label="purge ${E(j.name)}" ${j.purge_ok ? (ticked.has(j.id) ? 'checked' : '') : 'disabled'} title="${E(j.purge_ok ? 'purge: delete its ' + (j.type === 'Extract' ? 'particle stacks' : 'micrographs') + ', rebuild makes them again' : j.purge_why || 'nothing to purge: only MotionCtf and Extract jobs')}"></td>
        <td><a href="#${E(j.name.slice(0, 3))}" data-job="${E(j.name)}">${E(j.name)}</a>${j.links.length ? ' <span class="muted" title="a link to another folder">↗</span>' : ''}</td><td class="wide">${E(j.type)}</td><td class="wide">${E(j.status)}</td>
        <td class="n">${B(j.bytes)}</td><td class="n">${j.purgeable ? B(j.purgeable) : j.purged ? '<span class="muted">purged</span>' : j.free && j.free.n ? `<span title="micrographs already picked and extracted: freed below">${B(j.free.bytes)} free</span>` : '<span class="muted">–</span>'}</td>
        <td class="n wide">${j.caches ? B(j.caches) : '<span class="muted">–</span>'}</td><td class="n" title="${E(j.used_by.join(', '))}">${j.used_by.length || '<span class="muted">0</span>'}</td></tr>`;
      const ended = R.jobs.filter(j => j.status === 'failed' || j.status === 'cancelled').sort((a, b) => b.bytes - a.bytes);
      const endRows = ended.map(j => `<tr><td><input type="checkbox" class="stgdel" data-id="${j.id}" aria-label="move ${E(j.name)} to Trash" ${j.deletable ? (tickedDel.has(j.id) ? 'checked' : '') : 'disabled'}></td>
        <td>${E(j.name)}</td><td>${j.status === 'cancelled' ? 'stopped' : 'failed'}</td><td class="n">${B(j.bytes)}</td>
        <td>${j.deletable ? '' : `<span class="muted">kept: an input of ${E(j.used_by.join(', '))}</span>`}</td></tr>`).join('');
      box.innerHTML = `<div class="stg">
        <div class="stghead"><b>${B(R.total)}</b><span class="muted">in ${R.files.toLocaleString()} files · ${d ? `disk free ${B(d.free)} of ${B(d.total)}` : 'disk: not read'} · measured ${ago(R.measured)}</span>
          <button id="stgre" ${meas || busy ? 'disabled' : ''}>Measure again</button></div>
        ${opHtml(S.op)}${prog}<div class="stgbar" role="img" aria-label="space by kind">${bar}</div><div class="stgleg">${leg}</div>
        <p class="help cshelp">The movies an Import job registered are not in the project's folder and are not counted; nothing here touches them or imported files.${R.trash ? ` Trash/ holds ${B(R.trash)}.` : ''}
          <a href="#space" id="stgspace">Disk space…</a>: every job by size, Clear any finished job (it stays in the list and can run again), Empty Trash.</p>
        ${links}${(R.linked || []).length && R.at_home === false ? '<p class="help cshelp">This project is not where it was made, or was made by an earlier version (a copy, a moved project): its jobs do not mark the linked folders as its own, so nothing is deleted through those links until <i>Claim linked folders…</i>.</p>' : ''}
        <div class="stgacts"><button id="stgpurge" disabled>Purge ticked jobs</button><button id="stgcache" ${R.kinds.caches && !busy ? '' : 'disabled'}>Clear dashboard caches (${B(R.kinds.caches)})</button>
          ${(R.linked || []).length ? '<button id="stgclaim" class="quiet" title="mark the folders this project\'s links reach on other disks as its own, so that Purge, Clear and Empty Trash may delete through them">Claim linked folders…</button>' : ''}
          ${(R.earlier_roots || []).length ? '<button id="stgforget" class="quiet" title="a place this project was moved from, which no project uses any more and which cannot be reached (an old disk removed): forget it, so its linked folders can be claimed">Forget an earlier place…</button>' : ''}
          <span class="muted" id="stgmsg">${E(msg)}</span></div>
        <div class="stgwrap" id="stgjobswrap"><table class="stgtab" id="stgjobs"><thead><tr><th data-k=""></th>${th('name', 'Job')}${th('type', 'Type', 'wide')}${th('status', 'Status', 'wide')}${th('bytes', 'Size')}${th('purgeable', 'Purgeable')}${th('caches', 'Caches', 'wide')}${th('used', 'Used by')}</tr></thead>
          <tbody>${shown.map(row).join('')}</tbody></table></div>
        ${jobs.length > shown.length ? `<p><button id="stgall" class="quiet">Show all ${jobs.length} jobs</button></p>` : ''}
        ${freeHtml(R)}
        <h4>Failed and stopped jobs</h4>
        ${ended.length ? `<div class="stgwrap"><table class="stgtab" id="stgended"><thead><tr><th data-k=""></th><th data-k="">Job</th><th data-k="">Status</th><th data-k="">Size</th><th data-k=""></th></tr></thead><tbody>${endRows}</tbody></table></div>
          <div class="stgacts"><button id="stgdel" disabled>Move ticked jobs to Trash</button></div>` : '<p class="muted">None.</p>'}</div>`;
      box.querySelectorAll('#stgjobs th[data-k]').forEach(h => h.onclick = () => { const k = h.dataset.k; if (!k) return; sort = {k, d: sort.k === k ? -sort.d : (k === 'name' || k === 'type' || k === 'status' ? 1 : -1)}; draw(); });
      box.querySelectorAll('a[data-job]').forEach(a => a.onclick = e => { if (typeof showJob === 'function') { e.preventDefault(); showJob(a.dataset.job, true); } });
      const sel = () => R.jobs.filter(j => ticked.has(j.id) && j.purge_ok);
      const dels = () => R.jobs.filter(j => tickedDel.has(j.id) && j.deletable);
      const syncP = () => { const s = sel(); const b = box.querySelector('#stgpurge'); b.disabled = !s.length || busy; b.textContent = s.length ? `Purge ${s.length} job${s.length > 1 ? 's' : ''} (${B(s.reduce((a, j) => a + j.purgeable, 0))})` : 'Purge ticked jobs'; };
      box.querySelectorAll('.stgsel').forEach(c => c.onchange = () => { (c.checked ? ticked.add(+c.dataset.id) : ticked.delete(+c.dataset.id)); syncP(); }); syncP();
      const syncD = () => { const s = dels(); const b = box.querySelector('#stgdel'); if (!b) return; b.disabled = !s.length || busy; b.textContent = s.length ? `Move ${s.length} job${s.length > 1 ? 's' : ''} to Trash (${B(s.reduce((a, j) => a + j.bytes, 0))})` : 'Move ticked jobs to Trash'; };
      box.querySelectorAll('.stgdel').forEach(c => c.onchange = () => { (c.checked ? tickedDel.add(+c.dataset.id) : tickedDel.delete(+c.dataset.id)); syncD(); }); syncD();
      if (box.querySelector('#stgall')) box.querySelector('#stgall').onclick = () => { all = true; draw(); };
      box.querySelector('#stgre').onclick = () => poll(true);
      const ox = box.querySelector('#stgopx');
      if (ox) ox.onclick = () => { try { sessionStorage.setItem('celeris-stg-op-seen', S.op.id); } catch (e) {} draw(); };
      box.querySelector('#stgspace').onclick = e => { if (window.CelerisSpace) { e.preventDefault(); CelerisSpace.page(); } };
      box.querySelector('#stgpurge').onclick = async () => {
        const s = sel(); if (!s.length) return;
        const lines = s.map(j => `${j.name}: ${B(j.purgeable)} of ${j.type === 'Extract' ? 'particle stacks (.mrcs)' : 'micrographs (.mrc)'}${j.used_by.length ? ` - used by ${j.used_by.join(', ')}` : ''}`);
        const ok = await confirmIt(`Purge ${s.length} job${s.length > 1 ? 's' : ''}, freeing ${B(s.reduce((a, j) => a + j.purgeable, 0))}?\n\n${lines.join('\n')}\n\n`
          + 'Only these files go; tables, statistics, figures and settings stay. Jobs that read them (later extractions, refinements, Polish) cannot run on them until they are made again: '
          + 'rebuild remakes them from the recorded settings (MCP rebuild_job, or pipeline.rebuild(project, job) in Python; inputs first).', {ok: 'Purge', danger: true});
        if (!ok) return;
        ticked.clear(); await act('/api/project/storage/purge', {jobs: s.map(j => j.id), background: true});
      };
      box.querySelectorAll('[data-free]').forEach(b => b.onclick = () => freeMics(R.jobs.find(j => j.id === +b.dataset.free), r => { msg = r; poll(false); }));
      box.querySelectorAll('[data-rebuild]').forEach(b => b.onclick = () => rebuildMics(R.jobs.find(j => j.id === +b.dataset.rebuild), r => { msg = r; poll(false); }));
      box.querySelector('#stgcache').onclick = async () => {
        const per = R.jobs.filter(j => j.caches).sort((a, b) => b.caches - a.caches);
        const ok = await confirmIt(`Clear the dashboard's caches, freeing about ${B(R.kinds.caches)}?\n\n`
          + per.slice(0, 8).map(j => `${j.name}: ${B(j.caches)}`).join('\n') + (per.length > 8 ? `\n… and ${per.length - 8} more jobs` : '')
          + '\n\nMicrograph and tilt previews (data/NNN/Preview, TiltPreview), map snapshots, 3D view payloads, tomogram views and Starred zips. '
          + 'They are made again when a page shows them (the dashboard remakes the newest 400 micrograph previews of each MotionCtf job in the background), so pages are slower the first time. Running or queued jobs keep theirs.', {ok: 'Clear caches'});
        if (!ok) return;
        await act('/api/project/storage/caches', {jobs: null, background: true});
      };
      if (box.querySelector('#stgclaim')) box.querySelector('#stgclaim').onclick = claimLinks;
      if (box.querySelector('#stgforget')) box.querySelector('#stgforget').onclick = () => forgetEarlier(R.earlier_roots);
      if (box.querySelector('#stgdel')) box.querySelector('#stgdel').onclick = async () => {
        const s = dels(); if (!s.length) return;
        const ok = await confirmIt(`Move ${s.length} job${s.length > 1 ? 's' : ''} (${B(s.reduce((a, j) => a + j.bytes, 0))}) to Trash/?\n\n${s.map(j => `${j.name} (${j.status === 'cancelled' ? 'stopped' : 'failed'}): ${B(j.bytes)}`).join('\n')}\n\n`
          + 'Their folders and data move to Trash/ in the project and leave the job list; the space is freed when you delete Trash/ by hand.', {ok: 'Move to Trash', danger: true});
        if (!ok) return;
        tickedDel.clear(); await act('/api/project/storage/delete', {jobs: s.map(j => j.id), background: true});
      };
    }
    async function act(url, body, say) {
      clearTimeout(timer);
      try {
        const r = await call(url, body); S = r.state;
        if (say) msg = say(r);
        else { msg = ''; try { sessionStorage.removeItem('celeris-stg-op-seen'); } catch (e) {} }
        draw();
        if (S.status === 'measuring' || running() || (S.op && S.op.measuring)) timer = setTimeout(() => poll(false), 600);
      }
      catch (e) { msg = e.message; draw(); }
    }
    // the clean-up running or last run (storage.op_state): a bar while it runs, then what it did. A Move to Trash
    // that ended wakes the job list (its jobs left it)
    let ended = null;
    function opHtml(o) {
      if (!o) return '';
      let seen = null; try { seen = sessionStorage.getItem('celeris-stg-op-seen'); } catch (e) {}
      if (o.status !== 'running' && (seen === o.id || (o.finished && Date.now() / 1000 - o.finished > 3600))) return '';
      if (o.status !== 'running' && ended !== o.id) { ended = o.id; if (o.kind === 'delete' && typeof load === 'function') load(); }
      const word = {purge: 'freed', caches: 'freed', delete: 'moved to Trash'}[o.kind] || 'done';
      const pct = o.bytes_total ? 100 * o.bytes_done / o.bytes_total : o.files_total ? 100 * o.files_done / o.files_total : o.jobs_total ? 100 * o.jobs_done / o.jobs_total : 0;
      const errList = (o.errors || []).map(x => `<li>${E(x.job)}: ${E(x.error)}</li>`).join('') + (o.n_errors > (o.errors || []).length ? `<li>… and ${o.n_errors - o.errors.length} more</li>` : '');
      if (o.status === 'running') {
        const jobs = o.jobs_total ? `${Math.min(o.jobs_done + 1, o.jobs_total)} of ${o.jobs_total} job${o.jobs_total > 1 ? 's' : ''}` : '';
        const files = o.files_total ? `${o.files_done.toLocaleString()} of ${o.files_total.toLocaleString()} files` : '';
        return `<div class="stgop" id="stgop" role="status" aria-live="polite"><div class="stgophd"><b>${E(o.what.charAt(0).toUpperCase() + o.what.slice(1))}…</b>
          <span>${[jobs, files, `${B(o.bytes_done)}${o.bytes_total ? ' of ' + B(o.bytes_total) : ''} ${word}`].filter(Boolean).join(' · ')}</span></div>
          <div class="stgopbar" role="progressbar" aria-label="${E(o.what)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct.toFixed(0)}"><span style="width:${pct.toFixed(1)}%"></span></div>
          <div class="stgopcur" title="${E(o.current)}">${o.job ? E(o.job) : ''}${o.current ? ': <bdi>' + E(o.current) + '</bdi>' : ''}</div>
          ${errList ? `<div class="err">Not done:</div><ul>${errList}</ul>` : ''}
          <div class="muted">The buttons are back when it has ended; this page may be closed meanwhile.</div></div>`;
      }
      return `<div class="stgop" id="stgopdone" role="status"><div class="stgophd"><b>${E(opDone(o))}</b><button class="quiet stgopx" id="stgopx" title="hide" aria-label="hide">×</button></div>
        ${opSkipped(o)}${errList && o.kind === 'caches' ? `<div class="err">Not removed:</div><ul>${errList}</ul>` : ''}
        ${o.measuring ? '<div class="muted">measuring the sizes again…</div>' : ''}</div>`;
    }
    function opDone(o) {
      const r = o.result || {}, t = o.finished && o.started ? ` in ${Math.max(1, Math.round(o.finished - o.started))} s` : '';
      if (o.status === 'failed') return `${o.what.charAt(0).toUpperCase() + o.what.slice(1)} stopped: ${o.error}`;
      if (o.kind === 'purge') { const ok = (r.results || []).filter(x => !x.error); return `Purged ${ok.length} of ${(r.results || []).length} job${(r.results || []).length === 1 ? '' : 's'}: freed ${B(r.freed || 0)}${t}`; }
      if (o.kind === 'caches') return `Cleared ${(r.files || 0).toLocaleString()} cache files: freed ${B(r.bytes || 0)}${t}`;
      const ok = (r.results || []).filter(x => x.trash); return `Moved ${ok.length} of ${(r.results || []).length} job${(r.results || []).length === 1 ? '' : 's'} to Trash${t}`;
    }
    function opSkipped(o) {
      const r = o.result || {};
      const rows = (r.results || []).filter(x => x.error).map(x => `<li>${E(x.job)}: ${E(x.error)}</li>`)
        .concat((r.skipped || []).map(x => `<li>${E(x.job)}: ${E(x.why)}</li>`));
      return rows.length ? `<div>${o.kind === 'caches' ? 'Kept' : 'Refused'}:</div><ul>${rows.join('')}</ul>` : '';
    }
    async function claimLinks() {                 // the explicit claim (storage.claim_plan / claim_storage)
      let P;
      try { P = await call('/api/project/storage/claim'); } catch (e) { msg = e.message; draw(); return; }
      const say = {mark: 'mark as this project\'s', 're-mark': 'needs its own confirmation (a moved project, or a copy whose original moved)', ours: 'this project\'s already', refused: 'refused'};
      const lines = P.folders.map(f => `${f.link} -> ${f.target}: ${say[f.action]}${f.why ? ' (' + f.why + ')' : ''}${f.warn ? ' - ' + f.warn : ''}`);
      const head = P.note ? P.note + '\n\n' : '';
      if (!P.to_mark && !P.to_remark) { msg = P.folders.length ? (P.note ? P.note + '. ' : '') + 'Nothing to claim: ' + lines.join('; ') : 'No links out of the project'; draw(); return; }
      let reMark = false;                         // re-marks: a confirmation of their own (a copy whose original moved reads the same)
      if (P.to_remark) reMark = await confirmIt(`${head}${P.to_remark} linked folder${P.to_remark > 1 ? 's' : ''} may belong to a project at a place this project was recorded at before:\n\n`
        + P.folders.filter(f => f.action === 're-mark').map(f => `${f.link} -> ${f.target}: ${f.prior ? 'marked by ' + f.prior : 'no mark; this project was recorded at ' + (f.earlier || []).join(', ')}`).join('\n')
        + '\n\nClaim them only if this project was moved from there. If it is a copy of that project (moved away or offline since), claiming lets this project delete that project\'s files.',
        {ok: 'This project was moved: mark them again', danger: true});
      const n = P.to_mark + (reMark ? P.to_remark : 0);
      if (!n) return;
      const ok = await confirmIt(`${head}Mark ${n} linked folder${n > 1 ? 's' : ''} as this project's?\n\n${lines.join('\n')}\n\n`
        + 'Purge, Clear and Empty Trash delete files through a link only when its folder carries this project\'s mark. Claim only folders that belong to this project: '
        + 'a link copied from another project (cp -a, rsync -a) points at that project\'s folder, and once claimed here its files could be deleted from here. '
        + 'Folders another existing project has marked are refused. Afterwards this project\'s jobs mark their own linked folders again.', {ok: 'Claim', danger: true});
      if (!ok) return;
      await act('/api/project/storage/claim', {confirm: n, re_mark: reMark}, r => `Claimed ${r.done.length} linked folder${r.done.length === 1 ? '' : 's'}` + (r.failed.length ? `; ${r.failed.length} could not be marked` : ''));
    }
    async function forgetEarlier(roots) {         // the escape for a moved project (storage.forget_earlier): the old place typed
      const typed = window.prompt(`This project was recorded at:\n\n${roots.join('\n')}\n\n`
        + 'Forget a place only if this project was moved from it and no project uses it any more. Nothing is marked by the forget, and this project\'s jobs will not mark any linked folder by themselves afterwards: '
        + 'its linked folders become claimable by Claim linked folders… (an explicit claim, folder by folder), and only after that claim can Purge, Clear and Empty Trash delete through them. '
        + 'A place that can still be reached is refused, and a place where a project appears again counts as before. '
        + 'If this project is a copy of a project there (on a disk not mounted now), do not forget it.\n\nType the place to forget, exactly as listed:', '');
      if (!typed || !typed.trim()) return;
      try { await call('/api/project/storage/claim/forget', {forget: [typed.trim()]}); msg = `Forgot ${typed.trim()}: Claim linked folders… now offers its folders (nothing is marked until that claim)`; }
      catch (e) { msg = e.message; }
      draw(); poll(true);                           // (measured again: the card's earlier places)
    }
    function val(j, k) { return k === 'used' ? j.used_by.length : k === 'name' ? j.id : j[k]; }
    box.innerHTML = '<p class="muted">measuring…</p>';
    poll(true);
  }
  // a running (Live) MotionCtf, or one running jobs read: its micrographs freed one by one once every job reading them
  // has done them (micfree.py) - the whole-job purge refuses such a job
  function freeHtml(R) {
    const fs = R.jobs.filter(j => j.free && (j.free.n || (j.free.freed || {}).n || Object.keys(j.free.why || {}).length));
    if (!fs.length) return '';
    return `<h4>Micrographs of running chains</h4><p class="help cshelp">A MotionCtf job that runs (a Live session's) or that running jobs read cannot be purged as a whole. Its micrographs that every job reading them has picked and extracted can be freed one by one.</p>`
      + fs.map(j => {
        const f = j.free, fr = f.freed || {};
        const why = Object.entries(f.why || {}).sort((a, b) => b[1] - a[1]).slice(0, 4);
        return `<div class="stgfree" id="stgfree${j.id}"><b>${E(j.name)}</b> <span class="muted">(${E(j.status)})</span>
          ${f.n ? ` · ${f.n.toLocaleString()} micrograph${f.n > 1 ? 's' : ''} picked and extracted (${B(f.bytes)})` : ' · nothing to free now'}
          ${fr.n ? ` · ${fr.n.toLocaleString()} freed earlier (${B(fr.bytes)})${fr.rebuild ? `, ${fr.rebuild.toLocaleString()} being rebuilt` : ''}` : ''}
          ${f.refused ? `<div class="muted">${E(f.refused)}</div>` : ''}
          ${why.length ? `<ul>${why.map(([w, n]) => `<li>kept: ${n.toLocaleString()} ${E(w)}</li>`).join('')}</ul>` : ''}
          <div class="stgfacts">${f.n ? `<button class="danger" data-free="${j.id}">Free micrographs already picked and extracted (${B(f.bytes)})</button>` : ''}
          ${fr.n && fr.n > (fr.rebuild || 0) ? `<button class="quiet" data-rebuild="${j.id}">Rebuild freed micrographs (${(fr.n - (fr.rebuild || 0)).toLocaleString()})</button>` : ''}</div></div>`;
      }).join('');
  }
  async function freeMics(j, done) {
    if (!j || !j.free || !j.free.n) return;
    const f = j.free;
    const ok = await confirmIt(`Free ${f.n.toLocaleString()} micrograph${f.n > 1 ? 's' : ''} of ${j.name}, ${B(f.bytes)}?\n\n`
      + `Deleted: their motion-corrected micrographs (.mrc), each already picked${(f.readers || []).length ? ' and extracted by ' + f.readers.join(', ') : ''}.\n\n`
      + 'Kept: their statistics and CTF fits, the micrograph panel\'s pictures (made now where missing), region maps, picks and particles, and the movies. '
      + 'The Live session, the running jobs and a Resume count them as done; 2D, 3D, CtfRefine and Polish (which reads the movies) are not affected.\n\n'
      + 'Needs a rebuild from the movies first: picking them again (a new Pick, DeepPick or Template match), extracting them again (another box, re-centring, '
      + 'Live refine with re-extraction), hand picking or reviewing them, and the 2048 / 4096 px zoom. Rebuild: the button here, or Rebuild on the micrograph panel.\n\n'
      + 'Micrographs not picked or extracted yet, and all of them while a job that may read any (a hand-picking or review job) is open, stay.', {ok: 'Free micrographs', danger: true});
    if (!ok) return;
    try { const r = await call('/api/project/storage/free', {job: j.id, n: f.n});
      done(`Freed ${r.freed.toLocaleString()} micrographs (${B(r.bytes)})` + (r.previews ? `, ${r.previews} previews made` : '') + (r.n_failed ? `; ${r.n_failed} kept: ${r.failed.map(x => x.stem + ': ' + x.error).slice(0, 2).join('; ')}` : '')); }
    catch (e) { done(e.message); }
  }
  async function rebuildMics(j, done) {
    const fr = (j && j.free && j.free.freed) || {};
    if (!fr.n) return;
    const ok = await confirmIt(`Make the ${fr.n.toLocaleString()} freed micrographs of ${j.name} again from their movies?\n\n`
      + (j.status === 'running' ? 'A running live job makes them on its next pass.' : `${j.name} is queued again as itself; it makes only these.`)
      + ' Their picks and particles stay as they are.', {ok: 'Rebuild'});
    if (!ok) return;
    try { const r = await call('/api/project/storage/rebuild_mics', {job: j.id}); done(`Rebuild of ${r.marked.toLocaleString()} micrographs: ${r.how}`); }
    catch (e) { done(e.message); }
  }
  window.CelerisStorage = {card, freeMics, rebuildMics};
})();
