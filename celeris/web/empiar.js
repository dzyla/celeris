// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Download from EMPIAR (celeris/empiar.py, empiar_api.py): the form's helper (Look up: the entry's metadata and a
// folder tree whose ticks fill `files`; what the selection comes to against the free space at the destination; the
// Aspera fields only for method aspera) and the job page (progress from the summary the job writes every 2 s - bytes,
// files, rate, time left, the files in flight - the metadata with each value's source, the ascp command, Add to
// sample). Nothing here goes to EBI by itself: each look-up is a click, a folder opened, or a changed selection.
(function () {
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const gb = n => n == null ? '?' : n >= 1e12 ? (n / 1e12).toFixed(2) + ' TB' : n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB'
    : n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : n >= 1e3 ? (n / 1e3).toFixed(0) + ' kB' : n + ' B';
  const dur = s => s == null ? '' : s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`;
  const enc = encodeURIComponent;
  const LABEL = {apix: 'Pixel size (Å)', kv: 'Voltage (kV)', cs_mm: 'Cs (mm)', dose_total: 'Total dose (e/Å²)'};
  const CSS = `.emp .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  .emp .tree{max-height:280px;overflow:auto;border:1px solid var(--line);border-radius:6px;padding:4px 6px;margin-top:6px;font-size:12.5px}
  .emp .tree ul{list-style:none;margin:0;padding-left:16px}.emp .tree>ul{padding-left:0}
  .emp .tree li{line-height:1.7;white-space:nowrap}.emp .tree .sz{color:var(--axis);margin-left:6px}
  .emp .tree .tw{cursor:pointer;display:inline-block;width:14px;color:var(--axis)}
  .emp table.ev{border-collapse:collapse;font-size:12.5px;margin-top:6px}.emp table.ev td{padding:2px 10px 2px 0;vertical-align:top}
  .emp .src{color:var(--axis);font-size:11.5px}.emp .plan{margin-top:6px;font-size:12.5px}
  .emp .bar{height:8px;margin:6px 0}.emp .bar>div{height:8px;background:var(--you)}
  .emp .act{font-size:12px;margin-top:6px}.emp .act .bar{height:4px;margin:2px 0 6px}.emp .act .bar>div{height:4px}
  .emp code.cmd{display:block;white-space:pre-wrap;word-break:break-all;font-size:11.5px;background:var(--well);padding:6px 8px;border-radius:6px}`;
  function style() { if (!document.getElementById('empcss')) { const s = document.createElement('style'); s.id = 'empcss'; s.textContent = CSS; document.head.appendChild(s); } }

  function valuesTable(info) {
    const v = (info && info.values) || {};
    const rows = Object.keys(LABEL).map(k => v[k] ? `<tr><td>${LABEL[k]}</td><td><b>${esc(v[k].value)}</b></td><td class="src">${esc(v[k].source)}</td></tr>`
      : `<tr><td>${LABEL[k]}</td><td class="muted">not stated</td><td></td></tr>`);
    if (info.detector) rows.push(`<tr><td>Detector</td><td>${esc(info.detector)}</td><td class="src">${esc((info.emdb || [])[0] || '')}</td></tr>`);
    if (info.microscope) rows.push(`<tr><td>Microscope</td><td>${esc(info.microscope)}</td><td></td></tr>`);
    if (info.frames) rows.push(`<tr><td>Frames per movie</td><td>${esc(info.frames)}</td><td class="src">EMPIAR image set</td></tr>`);
    return `<table class="ev">${rows.join('')}</table>`;
  }
  function infoHtml(info) {
    const links = [`<a href="${esc(info.url)}" target="_blank" rel="noopener">${esc(info.entry)}</a>`]
      .concat((info.emdb || []).map(e => `<a href="https://www.ebi.ac.uk/emdb/${esc(e)}" target="_blank" rel="noopener">${esc(e)}</a>`))
      .concat((info.pdb || []).map(p => `<a href="https://www.rcsb.org/structure/${esc(p)}" target="_blank" rel="noopener">PDB ${esc(p)}</a>`));
    const sets = (info.imagesets || []).map(s => `${esc(s.name)} <span class="muted">(${esc(s.directory || '?')}/, ${esc(s.n ?? '?')} × ${esc(s.data_format || '')}${s.apix ? `, ${esc(s.apix)} Å/px` : ''})</span>`);
    return `<div><b>${esc(info.title)}</b></div><div class="muted">${links.join(' · ')}${info.dataset_size ? ' · ' + esc(info.dataset_size) : ''}</div>
      ${sets.length ? `<div style="margin-top:4px;font-size:12.5px">Image sets: ${sets.join('; ')}</div>` : ''}
      ${valuesTable(info)}
      <div class="muted" style="font-size:12px;margin-top:4px">As the depositors state them: the Motion correction &amp; CTF form takes them, marked "from EMPIAR" - check them. A particle size or symmetry is never taken from here.</div>
      ${(info.notes || []).map(n => `<p class="warn" style="margin-top:4px">${esc(n)}</p>`).join('')}`;
  }

  // ------------------------------------------------------------------------------------------------ the form
  function form(o) {
    style();
    const api = o.api, ent = $('#f_entry');
    if (!ent) return;
    const row = ent.closest('.fr');
    const box = document.createElement('div');
    box.className = 'emp vcard';
    box.style.margin = '6px 0 10px';
    box.innerHTML = `<div class="row"><button type="button" id="empgo">Look up</button><span id="empst" class="muted">the entry's metadata and folders, from EBI</span></div>
      <div id="empinfo"></div><div id="emptree"></div><div id="empplan" class="plan"></div>`;
    row.after(box);
    const F = n => $('#f_' + n), val = n => (F(n) ? (F(n).type === 'checkbox' ? F(n).checked : F(n).value) : '');
    const ticked = new Set((val('files') || '').split(',').map(x => x.trim()).filter(Boolean));
    let eid = '', planT = null, planN = 0, lookN = 0;   // (lookN: a lookup or folder answered after the entry changed is dropped)

    const aspRows = ['ascp', 'aspera_key', 'aspera_user', 'aspera_rate'];
    const showAspera = () => { const a = val('method') === 'aspera';
      aspRows.forEach(n => { const r = F(n) && F(n).closest('.fr'); if (r) r.style.display = a ? '' : 'none'; });
      const c = F('connections') && F('connections').closest('.fr'); if (c) c.style.display = a ? 'none' : ''; };
    if (F('method')) F('method').addEventListener('change', () => { showAspera(); plan(); });
    showAspera();

    async function lookup() {
      const e = val('entry').trim();
      if (!e) { $('#empst').innerHTML = '<span class="err">Type an entry number first (e.g. 10204).</span>'; return; }
      $('#empst').textContent = 'asking EBI…';
      const n = ++lookN;
      try {
        const info = await api('/api/project/empiar/info?entry=' + enc(e));
        if (n !== lookN) return;
        eid = info.id;
        $('#empinfo').innerHTML = infoHtml(info);
        $('#empst').textContent = '';
        $('#emptree').innerHTML = `<div class="tree"><ul id="empt0"></ul></div><div class="muted" style="font-size:12px">Tick folders or files to fetch them (that fills Folders or patterns); nothing ticked = the whole entry.</div>`;
        await openDir($('#empt0'), '');
        if (n !== lookN) return;
        plan();
      } catch (x) { if (n === lookN) $('#empst').innerHTML = `<span class="err">${esc(x.message)}</span>`; }
    }
    async function openDir(ul, path) {
      ul.innerHTML = '<li class="muted">listing…</li>';
      const n = lookN;
      try {
        const d = await api(`/api/project/empiar/list?entry=${enc(eid)}&path=${enc(path)}`);
        if (n !== lookN) return;
        const mv = i => !i.dir && /\.(tiff?|mrcs?|eer)(\.(bz2|gz))?$/i.test(i.name) && !/gain|dark|defect/i.test(i.name);   // (folders, then the other files: the gain is not lost after 400 movies)
        const items = (d.items || []).filter(i => !mv(i)).concat((d.items || []).filter(mv));
        const shown = items.slice(0, 400);
        ul.innerHTML = shown.map(i => `<li data-p="${esc(i.path)}" data-d="${i.dir ? 1 : 0}">${i.dir ? '<span class="tw">▸</span>' : '<span class="tw"></span>'}<label><input type="checkbox" ${ticked.has(i.path) ? 'checked' : ''}> ${esc(i.name)}${i.dir ? '/' : ''}</label>${i.dir ? '' : `<span class="sz">${i.approx ? '~' : ''}${gb(i.size)}</span>`}${i.dir ? '<ul hidden></ul>' : ''}</li>`).join('')
          + (items.length > shown.length ? `<li class="muted">… and ${items.length - shown.length} more (${gb(d.bytes)} in this folder): use a pattern, e.g. ${esc(path || 'data')}/*.tif</li>` : '')
          + (!items.length ? '<li class="muted">empty</li>' : '');
      } catch (x) { if (n === lookN) ul.innerHTML = `<li class="err">${esc(x.message)}</li>`; }
    }
    box.addEventListener('click', async e => {
      if (e.target.id === 'empgo') return lookup();
      const tw = e.target.closest('.tw');
      if (tw && tw.textContent) {
        const li = tw.closest('li'), sub = li.querySelector(':scope > ul');
        sub.hidden = !sub.hidden; tw.textContent = sub.hidden ? '▸' : '▾';
        if (!sub.hidden && !sub.children.length) await openDir(sub, li.dataset.p);
      }
    });
    box.addEventListener('change', e => {
      const cb = e.target.closest('.tree input[type=checkbox]');
      if (!cb) return;
      const p = cb.closest('li').dataset.p;
      if (cb.checked) ticked.add(p); else ticked.delete(p);
      if (F('files')) { F('files').value = [...ticked].join(', '); F('files').dispatchEvent(new Event('input', {bubbles: true})); }
      plan();
    });
    ['files', 'exclude', 'first_n', 'dest', 'ascp', 'aspera_key'].forEach(n => F(n) && F(n).addEventListener('input', () => plan()));
    ent.addEventListener('change', () => { lookN++; planN++; clearTimeout(planT); eid = ''; $('#empinfo').innerHTML = ''; $('#emptree').innerHTML = ''; $('#empplan').innerHTML = ''; });

    function plan() {
      clearTimeout(planT);
      if (!eid) return;
      planT = setTimeout(async () => {
        const n = ++planN;
        $('#empplan').innerHTML = '<span class="muted">counting the selection…</span>';
        try {
          const r = await api('/api/project/empiar/plan', {entry: eid, files: val('files'), exclude: val('exclude'), first_n: +val('first_n') || 0,
            dest: val('dest'), method: val('method'), ascp: val('ascp'), aspera_key: val('aspera_key')});
          if (n !== planN) return;
          const sp = r.space || {};
          $('#empplan').innerHTML = `<b>${r.files.toLocaleString()} files</b> (${r.movies.toLocaleString()} movies), ${r.approx ? 'about ' : ''}<b>${gb(r.bytes)}</b>
            → <span class="muted">${esc(r.dest)}</span><br>${sp.ok ? `<span class="ok" style="color:var(--good)">${gb(sp.free_bytes)} free there</span>` : `<span class="err">${esc(sp.message)}</span>`}
            ${sp.already_bytes ? ` · ${gb(sp.already_bytes)} already there (checked, not fetched again)` : ''}
            ${(r.aspera_missing || []).length ? `<br><span class="err">Aspera: ${esc(r.aspera_missing.join('; '))}</span>` : ''}
            ${r.left_out ? `<br><span class="muted">${r.left_out.toLocaleString()} movies left out by First N movies only</span>` : ''}`;
        } catch (x) { if (n === planN) $('#empplan').innerHTML = `<span class="err">${esc(x.message)}</span>`; }
      }, 500);
    }
    if (val('entry').trim()) lookup();
  }

  // ------------------------------------------------------------------------------------------------ the job page
  function mount(st, o) {
    style();
    let j = o.job, timer = null;
    st.className = 'stage';
    st.innerHTML = '<div class="emp" style="display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))"><div class="vcard" id="empprog"></div><div class="vcard" id="empmeta"></div></div>';
    const draw = () => {
      const s = j.summary || {}, d = s.download || {}, p = s.plan || {}, sp = s.space || {}, info = s.info || {};
      const total = d.bytes_total || p.bytes || 0, done = d.bytes_done || 0;
      const pct = total ? Math.min(100, 100 * done / total) : 0;
      const running = j.status === 'running';
      const head = j.status === 'finished' ? `Done: ${(s.files || 0).toLocaleString()} files, ${gb(s.bytes)} in ${dur(s.seconds)} (${(s.speed_mb_s || 0).toFixed(1)} MB/s)`
        : running ? (d.phase === 'listing' ? 'Listing the entry…' : `Downloading over ${esc(d.method || s.method || '')}`)
        : j.status === 'cancelled' ? 'Stopped: what has arrived is kept; Resume continues from it'
        : j.status === 'failed' ? 'Failed' : esc(j.status);
      const checked = s.checked ? Object.entries(s.checked).map(([k, n]) => `${n} by ${k === 'size' ? 'size' : k}`).join(', ') : '';
      $('#empprog').innerHTML = `<h3>${head}</h3>
        <div class="bar"><div style="width:${pct.toFixed(1)}%"></div></div>
        <div>${gb(done)} of ${p.approx && !d.bytes_total ? 'about ' : ''}${gb(total)} · ${(d.files_done || 0).toLocaleString()} of ${(d.files_total || p.files || 0).toLocaleString()} files
          ${running && d.speed_mb_s != null ? ` · <b>${d.speed_mb_s.toFixed(1)} MB/s</b>` : ''}${running && d.eta_s ? ` · ${dur(d.eta_s)} left` : ''}
          ${d.files_failed ? ` · <span class="err">${d.files_failed} failed</span>` : ''}${d.via_ftp ? ` · ${d.via_ftp} over FTP` : ''}</div>
        <div class="muted" style="font-size:12px;margin-top:4px">${esc(s.dest || (j.params || {}).dest_path || '')}${sp.free_bytes != null ? ` · ${gb(sp.free_bytes)} free when it started` : ''}</div>
        ${checked ? `<div style="font-size:12.5px;margin-top:4px">Checked: ${esc(checked)}${s.manifest ? ` · manifest <span class="muted">${esc(s.manifest)}</span>` : ''}</div>` : ''}
        ${s.movies_path ? `<div style="font-size:12.5px;margin-top:4px">Movies: <code>${esc(s.movies_path)}</code> (${(s.n_movies || 0).toLocaleString()})${(s.gain_files || []).length ? `<br>Gain: <code>${esc(s.gain_files.join(', '))}</code>` : ''}</div>` : ''}
        ${running && (d.active || []).length ? `<div class="act">${d.active.map(a => `<div>${esc(a.name)} <span class="muted">${gb(a.done)}${a.size ? ' of ' + gb(a.size) : ''}</span></div>
          <div class="bar"><div style="width:${a.size ? Math.min(100, 100 * a.done / a.size).toFixed(1) : 0}%"></div></div>`).join('')}${d.n_active > d.active.length ? `<div class="muted">and ${d.n_active - d.active.length} more</div>` : ''}</div>` : ''}
        ${d.error ? `<p class="warn">${esc(d.error)}</p>` : ''}
        ${s.aspera_command ? `<div style="margin-top:6px;font-size:12.5px">The ascp command:</div><code class="cmd">${esc(s.aspera_command)}</code>` : ''}`;
      const ids = (info.emdb || []).length + (info.pdb || []).length;
      $('#empmeta').innerHTML = info.title ? `<h3>The entry</h3>${infoHtml(info)}
        ${ids ? `<div class="row" style="margin-top:8px"><button type="button" id="empsmp">Add to sample</button><span id="empsmpn" class="muted">the EMDB / PDB entries into Project › Sample (fills only empty fields; never the symmetry)</span></div>` : ''}`
        : '<h3>The entry</h3><span class="muted">read when the job starts</span>';
      const b = $('#empsmp');
      if (b) b.onclick = async () => {
        const n = $('#empsmpn'); n.textContent = 'asking the EMDB / RCSB…';
        try {
          const r = await o.api('/api/project/sample/fetch', {emdb: (info.emdb || []).join(','), pdb: (info.pdb || []).join(','), apply: true});
          n.innerHTML = (r.filled || []).length ? `<span style="color:var(--good)">Saved: ${esc(r.filled.slice(0, 10).join(', '))}</span>` : 'Nothing new to fill.';
          if ((r.errors || []).length) n.innerHTML += ` <span class="err">${esc(r.errors.join('; '))}</span>`;
        } catch (x) { n.innerHTML = `<span class="err">${esc(x.message)}</span>`; }
      };
    };
    const tick = async () => {
      clearTimeout(timer);
      if (o.alive && !o.alive()) return;
      try {
        const jj = await o.api('/api/project/job?job=' + enc(j.name));
        const was = j.status;
        j = jj; draw();
        if (was === 'running' && jj.status !== 'running' && o.reload) return o.reload();
      } catch (x) { /* the next tick */ }
      if (j.status === 'running' && (!o.alive || o.alive())) timer = setTimeout(tick, 3000);
    };
    draw();
    if (j.status === 'running') timer = setTimeout(tick, 2000);
  }

  window.CelerisEmpiar = {form, mount, infoHtml};
})();
