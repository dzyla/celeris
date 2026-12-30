// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Workflows, copy / paste of settings, and deleting a job with every job made from it (jobworkflows.py,
// workflows_api.py, docs/workflows.md). Hooks in dash.js are one line each: the rail (CelerisWorkflows.railBar, after the
// list is drawn), the job page's ⋯ menu (menuHtml / wireMenu), its Delete (deleteDialog when other jobs used the job),
// the New job picker (pickerSection); presets.js calls wirePaste in every job form. A right-click on a rail row opens
// the same actions. Uses dash.js's globals: $, esc, api, jobs, types, current, load, showJob, renderList, jobForm,
// flowFamily, jobTitle, usableJobs, PresetMerge; inputs.js's inputOwnedFields; presets.js's presetApply.
'use strict';
(function () {
  const css = `
  .wfmenu { position: fixed; z-index: 60; background: var(--raise); border: 1px solid var(--line); border-radius: 9px; padding: 4px;
    box-shadow: 0 10px 30px rgba(0,0,0,.45); display: flex; flex-direction: column; min-width: 240px; }
  .wfmenu button { text-align: left; background: transparent; border-color: transparent; }
  .wfmenu button:hover { background: var(--well); }
  .wfmenu .wfmh { font-size: 12px; color: var(--ink3); padding: 4px 10px 2px; }
  .wftoast { position: fixed; z-index: 70; left: 50%; bottom: 22px; transform: translateX(-50%); background: var(--raise);
    border: 1px solid var(--line); border-radius: 9px; padding: 9px 14px; max-width: min(36rem, calc(100vw - 32px));
    box-shadow: 0 10px 30px rgba(0,0,0,.45); font-size: 13px; }
  .wfdlg { border: 1px solid var(--line); border-radius: 12px; padding: 0; background: var(--surface); color: var(--ink);
    width: min(44rem, calc(100vw - 32px)); max-height: calc(100vh - 48px); box-shadow: 0 18px 50px rgba(0,0,0,.55); }
  .wfdlg::backdrop { background: rgba(0,0,0,.55); }
  .wfdlg form { margin: 0; padding: 18px 20px 16px; display: flex; flex-direction: column; gap: 12px; }
  .wfdlg h2 { margin: 0; font-size: 16px; }
  .wfdlg .wfb { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; }
  .wfdlg .wfrow { display: grid; grid-template-columns: 9rem 1fr; gap: 8px; align-items: center; }
  .wfdlg .wfrow input, .wfdlg .wfrow select { width: 100%; }
  .wfnotes { font-size: 12.5px; color: var(--ink2); margin: 0; padding-left: 18px; max-height: 9rem; overflow: auto; }
  .wftree { list-style: none; margin: 0; padding: 0; max-height: 50vh; overflow: auto; border: 1px solid var(--line); border-radius: 8px; }
  .wftree li { display: grid; grid-template-columns: 1fr auto; gap: 8px; padding: 6px 10px; border-top: 1px solid var(--line); font-size: 13px; }
  .wftree li:first-child { border-top: 0; }
  .wftree li .st { color: var(--ink2); font-size: 12px; } .wftree li.run .st { color: var(--bad); font-weight: 600; }
  .wfgraph { overflow: auto; max-height: 52vh; }
  .wfgraph svg { display: block; margin: 0 auto; }
  .wfgraph .n rect { fill: var(--well); stroke: var(--axis); } .wfgraph .n.slot rect { fill: var(--plane); stroke: var(--data); stroke-dasharray: 4 3; }
  .wfgraph .n.bad rect { stroke: var(--bad); }
  .wfgraph .n text { fill: var(--ink); font: 600 12.5px var(--font); } .wfgraph .n text.s { fill: var(--ink2); font-weight: 400; font-size: 11.5px; }
  .wfgraph path { fill: none; stroke: var(--ink3); stroke-width: 1.4; }
  .wfg h3 .muted { font-weight: 400; margin-left: 6px; }
  .wfcards { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; align-items: start; }
  .wfcard { display: flex; flex-direction: column; gap: 3px; text-align: left; padding: 9px 13px; border-radius: 10px; background: var(--surface);
    border: 1px solid var(--line); color: var(--ink); min-width: 0; }
  .wfcard:hover { border-color: var(--data); background: var(--well); }
  .wfcard b { font-size: 14px; }
  .wfcard .muted { font-size: 12.5px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  .wfcard .wfc3 { font-size: 12px; color: var(--ink3); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .wfpage { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 14px; padding: 4px 0 24px; align-items: start; }
  @media (max-width: 1100px) { .wfpage { grid-template-columns: minmax(0, 1fr); } }
  .wfpage .vcard { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
  .wfpage select, .wfpage input { max-width: 100%; min-width: 0; }
  .wfslot, .wfjob { border: 1px solid var(--line); border-radius: 9px; padding: 9px 11px; display: flex; flex-direction: column; gap: 6px; }
  .wfslot label { font-weight: 600; } .wfslot select { width: 100%; }
  .wfjob .h { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; } .wfjob .h b { font-size: 13.5px; }
  .wfjob .k { font-size: 12px; color: var(--ink3); font-family: ui-monospace, monospace; }
  .wfjob .ins { font-size: 12px; color: var(--ink2); }
  .wfvals { display: flex; flex-wrap: wrap; gap: 4px 6px; }
  .wfv { font-size: 12px; background: var(--well); border: 1px solid var(--line); border-radius: 6px; padding: 1px 7px; }
  .wfv.given { border-color: var(--you); } .wfv.preset { opacity: .85; } .wfv.project { border-style: dashed; }
  .wfset { display: grid; grid-template-columns: minmax(8rem, 13rem) 1fr auto; gap: 6px; align-items: center; font-size: 13px; }
  .wfset.ask label::after { content: ' (set it)'; color: var(--you); font-size: 11.5px; }
  .wfset input:not([type=checkbox]), .wfset select { width: 100%; }
  .wfadd { display: flex; gap: 6px; } .wfadd select { flex: 1; min-width: 0; }
  .wferr { color: var(--bad); font-size: 13px; overflow-wrap: anywhere; } .wferr div { margin: 2px 0; }
  .wfbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .wfbar input { width: 14rem; max-width: 100%; }
  .wfedit textarea { width: 100%; background: var(--well); color: var(--ink); border: 1px solid var(--line); border-radius: 7px; font: inherit; padding: 6px 8px; }
  @media (max-width: 640px) { .wfset { grid-template-columns: 1fr; } .wfdlg .wfrow { grid-template-columns: 1fr; } }`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);

  const enc = encodeURIComponent;
  const typeName = t => (types[t] || {}).name || t;
  const byName = n => jobs.find(j => j.name === n);
  const after = n => (typeof flowFamily === 'function' ? [...flowFamily(n, true).down] : []);

  function toast(msg, ms = 4200) {
    const t = document.createElement('div');
    t.className = 'wftoast'; t.setAttribute('role', 'status'); t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), ms);
  }
  function dialog(html, label) {
    const d = document.createElement('dialog');
    d.className = 'wfdlg'; d.setAttribute('aria-label', label);
    d.innerHTML = `<form method="dialog">${html}</form>`;
    document.body.appendChild(d);
    d.addEventListener('close', () => d.remove());
    d.showModal();
    return d;
  }

  // ------------------------------------------------------------------ the graph (preview / save)
  // nodes [{id, label, sub, slot, bad}], edges [{src, dst}]: layers from the inputs down (longest path), boxes centred
  function graphSvg(nodes, edges) {
    const depth = {}, ids = nodes.map(n => n.id);
    const parents = id => edges.filter(e => e.dst === id).map(e => e.src).filter(s => ids.includes(s));
    const d = id => depth[id] ?? (depth[id] = 0, depth[id] = Math.max(0, ...parents(id).map(p => d(p) + 1)));
    ids.forEach(d);
    const layers = [];
    nodes.forEach(n => { (layers[depth[n.id]] = layers[depth[n.id]] || []).push(n); });
    const W = 196, H = 40, GX = 18, GY = 30;
    const width = Math.max(...layers.map(l => l.length)) * (W + GX) - GX + 8, height = layers.length * (H + GY) - GY + 8;
    const pos = {};
    layers.forEach((l, y) => { const off = (width - (l.length * (W + GX) - GX)) / 2; l.forEach((n, x) => { pos[n.id] = {x: off + x * (W + GX), y: 4 + y * (H + GY)}; }); });
    const cut = (s, k) => s.length > k ? s.slice(0, k - 1) + '…' : s;
    const path = edges.filter(e => pos[e.src] && pos[e.dst]).map(e => {
      const a = pos[e.src], b = pos[e.dst], x1 = a.x + W / 2, y1 = a.y + H, x2 = b.x + W / 2, y2 = b.y, m = (y1 + y2) / 2;
      return `<path d="M${x1},${y1} C${x1},${m} ${x2},${m} ${x2},${y2 - 5}" marker-end="url(#wfarr)"/>`;
    }).join('');
    const box = nodes.map(n => { const p = pos[n.id]; return `<g class="n ${n.slot ? 'slot' : ''} ${n.bad ? 'bad' : ''}" transform="translate(${p.x},${p.y})">
      <rect width="${W}" height="${H}" rx="8"/><text x="10" y="16">${esc(cut(n.label, 26))}</text><text class="s" x="10" y="31">${esc(cut(n.sub || '', 30))}</text>
      <title>${esc(n.label + (n.sub ? ' · ' + n.sub : ''))}</title></g>`; }).join('');
    return `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="the workflow's jobs and inputs">
      <defs><marker id="wfarr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" style="fill:var(--ink3);stroke:none"/></marker></defs>${path}${box}</svg>`;
  }
  // a checked workflow (jobworkflows.check) as nodes and edges
  function graphOf(w, slotText = {}) {
    const nodes = w.slots.map(s => ({id: 'slot:' + s.name, label: 'input: ' + s.name, sub: slotText[s.name] || s.from || (s.types || []).slice(0, 3).join(' / '), slot: true}))
      .concat(w.jobs.map(j => ({id: j.key, label: j.name || typeName(j.type), sub: j.key + (Object.keys(j.values || {}).length ? ` · ${Object.keys(j.values).length} settings` : ''), bad: (j.problems || []).length})));
    const edges = [];
    w.jobs.forEach(j => Object.values(j.inputs || {}).forEach(e => (Array.isArray(e) ? e : [e]).forEach(x => {
      if (x.job) edges.push({src: x.job, dst: j.key}); else if (x.slot) edges.push({src: 'slot:' + x.slot, dst: j.key});
    })));
    return graphSvg(nodes, edges);
  }

  // ------------------------------------------------------------------ save a set of jobs as a workflow
  async function saveDialog(names, what) {
    let c;
    try { c = await api('/api/project/workflows/capture', {jobs: names}); } catch (e) { alert(e.message); return; }
    const w = c.checked;
    const d = dialog(`<h2>Save as workflow</h2>
      <p class="muted" style="margin:0">${esc(what)}: ${w.jobs.length} job${w.jobs.length === 1 ? '' : 's'}${w.slots.length ? `, ${w.slots.length} input${w.slots.length === 1 ? '' : 's'} from outside (${w.slots.map(s => esc(s.name)).join(', ')}) you choose when you apply it` : ''}. Each job keeps its type and the settings that differ from the defaults; inputs, classes and files of this project, the GPUs and the values the project gave (stain, sample sizes) are left out.</p>
      <div class="wfgraph">${graphOf(w)}</div>
      ${(c.notes || []).length ? `<details><summary class="muted">${c.notes.length} thing${c.notes.length === 1 ? '' : 's'} left out or left to you</summary><ul class="wfnotes">${c.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul></details>` : ''}
      <div class="wfrow"><label for="wf_name">Workflow name</label><input id="wf_name" placeholder="e.g. Our 2D to map" required></div>
      <div class="wfrow"><label for="wf_desc">When to use it</label><input id="wf_desc" placeholder="one line"></div>
      <div class="wfrow"><label for="wf_scope">Keep it for</label><select id="wf_scope"><option value="user">all my projects</option><option value="project">only this project</option></select></div>
      <div class="wferr" id="wf_err"></div>
      <div class="wfb"><button type="button" class="quiet" value="no">Cancel</button><button type="button" class="go" id="wf_ok">Save workflow</button></div>`, 'Save as workflow');
    d.querySelector('[value=no]').onclick = () => d.close();
    d.querySelector('#wf_name').focus();
    d.querySelector('#wf_ok').onclick = async () => {
      const name = d.querySelector('#wf_name').value.trim();
      if (!name) { d.querySelector('#wf_err').textContent = 'Give the workflow a name.'; return; }
      try {
        const r = await api('/api/project/workflows/save', {workflow: c.workflow, name, description: d.querySelector('#wf_desc').value.trim(), scope: d.querySelector('#wf_scope').value});
        d.close();
        toast(`Saved the workflow "${r.workflow.name}": New job lists it under Workflows.`);
      } catch (e) { d.querySelector('#wf_err').textContent = e.message; }
    };
  }

  // ------------------------------------------------------------------ delete a job with every job made from it
  async function deleteDialog(j, why = '') {
    let t;
    try { t = await api('/api/project/tree?job=' + enc(j.name)); } catch (e) { alert(e.message); return; }
    const n = t.jobs.length, blocked = (t.refusal || []).length > 0;
    const d = dialog(`<h2>Delete ${esc(j.name)}${n > 1 ? ` and the ${n - 1} job${n > 2 ? 's' : ''} made from it` : ''}?</h2>
      ${why ? `<p class="muted" style="margin:0">${esc(why)}</p>` : ''}
      <p style="margin:0">These move to the project's Trash folder (the last made first); queued and waiting ones are cancelled first.</p>
      <ul class="wftree">${t.jobs.map(x => `<li class="${x.running ? 'run' : ''}"><span>${esc(x.name)} <span class="muted">${esc(x.name_plain)}</span></span><span class="st">${x.running ? 'running: stop it first' : esc(x.status)}</span></li>`).join('')}</ul>
      ${blocked ? `<div class="wferr">${t.refusal.map(esc).join('<br>')}</div>` : ''}
      <div class="wferr" id="wf_err"></div>
      <div class="wfb"><button type="button" class="quiet" value="no">Cancel</button>
        ${n > 1 ? `<button type="button" id="wf_one" title="only ${esc(j.name)}: the jobs made from it keep their results">Only ${esc(j.name.slice(0, 3))}</button>` : ''}
        <button type="button" class="danger" id="wf_all" ${blocked ? 'disabled' : ''}>${n > 1 ? `Delete all ${n}` : 'Delete'}</button></div>`, 'Delete jobs');
    d.querySelector('[value=no]').onclick = () => d.close();
    const done = msg => { d.close(); if (t.jobs.some(x => x.name === current)) { current = null; $('#main').innerHTML = `<div class="empty"><h1>Deleted</h1><p>${esc(msg)}</p></div>`; } load(); };
    const one = d.querySelector('#wf_one');
    if (one) one.onclick = async () => {
      try { await api('/api/project/delete', {job: j.name, force: true, rev: j.edit_rev ?? j.rev}); done("It is in the project's Trash folder."); } catch (e) { d.querySelector('#wf_err').textContent = e.message; }
    };
    d.querySelector('#wf_all').onclick = async () => {
      try { const r = await api('/api/project/delete_tree', {job: j.name, confirm: n, rev: j.edit_rev ?? j.rev}); done(`${r.trash.length} job${r.trash.length === 1 ? ' is' : 's are'} in the project's Trash folder.`); }
      catch (e) { d.querySelector('#wf_err').textContent = e.message; }
    };
    (blocked ? d.querySelector('[value=no]') : d.querySelector('[value=no]')).focus();
  }

  // ------------------------------------------------------------------ copy / paste settings
  const CLIP = 'celeris-copied-settings';
  function readClip() { try { return JSON.parse(localStorage.getItem(CLIP) || 'null'); } catch (e) { return null; } }
  // the settings as the job's version reads them (/api/project/job `settings` over the stored parameters, as dash.js
  // formParams): a copy of an older job keeps what it did; a rail row has no `settings`, so the job is read first
  async function copySettings(j) {
    const t = types[j.type];
    if (!t) { alert(`${j.type} jobs have no settings to copy`); return; }
    if (j.settings === undefined) {
      try { j = await api('/api/project/job?job=' + encodeURIComponent(j.name)); } catch (e) { alert(e.message); return; }
    }
    const p = {...(j.params || {}), ...(j.settings || {})}, settings = {};
    t.settings.forEach(f => { if (Object.prototype.hasOwnProperty.call(p, f.name)) settings[f.name] = p[f.name]; });
    try { localStorage.setItem(CLIP, JSON.stringify({type: j.type, job: j.name, settings, at: Date.now()})); } catch (e) { alert('The browser keeps no copy here: ' + e.message); return; }
    toast(`Copied the settings of ${j.name}. In a job form: Paste settings (a ${typeName(j.type)} takes all of them, another job type the ones it shares).`);
  }
  // presets.js, every job form: the Paste settings button (shown when something was copied)
  function wirePaste(t, type) {
    const b = $('#ppaste'); if (!b) return;
    const c = readClip();
    b.hidden = !c || !c.settings;
    if (b.hidden) return;
    b.title = `the settings of ${c.job} (${typeName(c.type)}): ${c.type === type ? 'every setting but inputs and GPUs' : 'the ones this job type shares with it'}; Undo puts back what it changed`;
    b.onclick = async () => {
      const c2 = readClip(); if (!c2) return;
      const owned = [...(typeof inputOwnedFields === 'function' ? inputOwnedFields(t) : []), ...t.inputs.map(i => i.name)];
      const r = PresetMerge.pasteValues(c2, type, t.settings, owned);
      const notes = r.skipped.map(x => `Not pasted: ${(t.settings.find(f => f.name === x.name) || {}).label || x.name} (${x.why}).`);
      if (!Object.keys(r.values).length) notes.unshift(`${c2.job} has no settings this form takes.`);
      await presetApply('', '', {values: r.values, label: `Pasted from ${c2.job.slice(0, 3)}`, notes});
    };
  }

  // ------------------------------------------------------------------ the job page and the rail
  function menuHtml(j) {
    const n = after(j.name).length;
    return `${types[j.type] ? '<button id="wfcopy" title="keep this job\'s settings to paste them into a job form (Paste settings)">Copy settings</button>' : ''}
      <button id="wfsave" title="this job${n ? ` and the ${n} job${n > 1 ? 's' : ''} made from it` : ''} as a workflow, applied later to other inputs">Save as workflow…</button>
      ${n ? `<button id="wfdel" title="this job and every job made from it, to the project's Trash folder">Delete with the ${n} job${n > 1 ? 's' : ''} after it…</button>` : ''}`;
  }
  function wireMenu(j) {
    const on = (id, fn) => { const b = $('#' + id); if (b) b.onclick = fn; };
    on('wfcopy', () => copySettings(j));
    on('wfsave', () => saveDialog([j.name, ...after(j.name)], `${j.name} and the jobs made from it`));
    on('wfdel', () => deleteDialog(j));
  }
  // after renderList: "Save as workflow…" for the flow shown (the rail's flow focus) and for the selected jobs
  function railBar(shown, selected) {
    const fb = document.querySelector('#list .focbar');
    if (fb && shown && shown.length && !fb.querySelector('.wfsv')) {
      const b = document.createElement('button');
      b.className = 'quiet wfsv'; b.textContent = 'Save as workflow…'; b.title = 'the jobs shown, as a workflow';
      b.onclick = () => saveDialog(shown, 'The jobs of this flow');
      fb.querySelector('#focclr') ? fb.insertBefore(b, fb.querySelector('#focclr')) : fb.appendChild(b);
    }
    const cb = document.querySelector('#list .cmpbar');
    if (cb && selected && selected.length && !cb.querySelector('.wfsv')) {
      const b = document.createElement('button');
      b.className = 'wfsv'; b.textContent = 'Save as workflow…'; b.title = 'the selected jobs, as a workflow';
      b.onclick = () => saveDialog(selected, 'The selected jobs');
      cb.appendChild(b);
    }
  }
  // right-click on a rail row
  function closeMenu() { document.querySelectorAll('.wfmenu').forEach(m => m.remove()); }
  document.addEventListener('contextmenu', ev => {
    const row = ev.target.closest && ev.target.closest('#list .job');
    if (!row) return;
    const j = byName(row.dataset.n); if (!j) return;
    ev.preventDefault(); closeMenu();
    const n = after(j.name).length;
    const m = document.createElement('div');
    m.className = 'wfmenu'; m.setAttribute('role', 'menu');
    m.innerHTML = `<div class="wfmh">${esc(j.name)}</div>
      ${types[j.type] ? '<button data-a="copy" role="menuitem">Copy settings</button>' : ''}
      <button data-a="save" role="menuitem">Save ${n ? `it and the ${n} after it ` : ''}as workflow…</button>
      ${window.CelerisJobReport ? '<button data-a="report" role="menuitem">Export report…</button>' : ''}
      <button data-a="del" role="menuitem">${n ? `Delete it and the ${n} after it…` : 'Delete…'}</button>`;
    document.body.appendChild(m);
    const r = m.getBoundingClientRect();
    m.style.left = Math.min(ev.clientX, innerWidth - r.width - 8) + 'px';
    m.style.top = Math.min(ev.clientY, innerHeight - r.height - 8) + 'px';
    m.querySelectorAll('button').forEach(b => b.onclick = () => {
      closeMenu();
      if (b.dataset.a === 'copy') copySettings(j);
      else if (b.dataset.a === 'save') saveDialog([j.name, ...after(j.name)], `${j.name} and the jobs made from it`);
      else if (b.dataset.a === 'report') CelerisJobReport.open([j.name]);
      else deleteDialog(j);
    });
    m.querySelector('button').focus();
  });
  document.addEventListener('click', ev => { if (!ev.target.closest || !ev.target.closest('.wfmenu')) closeMenu(); });
  document.addEventListener('keydown', ev => { if (ev.key === 'Escape') closeMenu(); });

  // ------------------------------------------------------------------ New job: the workflows
  async function pickerSection(pane) {
    if (!pane) return;
    let d;
    try { d = await api('/api/project/workflows'); } catch (e) { return; }
    if (!document.body.contains(pane)) return;
    const L = d.workflows || [];
    const sec = document.createElement('section');
    sec.className = 'jtg wfg';
    // compact like the job-type cards: two lines of description and the number of jobs; the whole description and the
    // chain of jobs are in the tooltip (the search below still reads them: they stay in the card's text)
    const chain = w => w.jobs.map(j => j.name || j.type).join(' → ');
    const card = w => `<button type="button" class="wfcard" data-w="${esc(w.name)}"
      title="${esc((w.description || '') + '\n\n' + chain(w))}"><b>${esc(w.name)}</b>
      <span class="muted">${esc(w.description || '')}</span>
      <span class="wfc3">${w.jobs.length} job${w.jobs.length === 1 ? '' : 's'}${w.scope === 'builtin' ? ' · built in' : w.scope === 'project' ? ' · this project' : ' · yours'}<span hidden>${esc(chain(w))}</span></span>
      ${w.broken || w.problems.length || w.jobs.some(j => j.problems.length) ? '<span class="err">some settings no longer apply</span>' : ''}</button>`;
    sec.innerHTML = `<h3>Workflows<span class="muted">saved sets of jobs, queued in one go on the inputs you choose (save one from a job's ⋯ menu or the job list's flow)</span></h3><div class="wfcards">${L.map(card).join('')}</div>`;
    const first = pane.querySelector('.jtg');           // after the "Next" cards, before the job types' groups
    if (first && /^Next/.test(first.querySelector('h3').textContent)) first.after(sec); else pane.prepend(sec);
    sec.querySelectorAll('.wfcard').forEach(b => b.onclick = () => applyPage(b.dataset.w));
    const q = $('#jtq');
    if (q) q.addEventListener('input', () => {
      const s = q.value.trim().toLowerCase();
      sec.querySelectorAll('.wfcard').forEach(b => b.style.display = !s || b.textContent.toLowerCase().includes(s) ? '' : 'none');
      sec.style.display = [...sec.querySelectorAll('.wfcard')].some(b => b.style.display !== 'none') ? '' : 'none';
    });
  }

  // ------------------------------------------------------------------ apply page
  function fieldInput(f, v, id) {
    const val = v === undefined || v === null ? '' : v;
    if (f.kind === 'bool') return `<input type="checkbox" id="${id}" ${val === true || val === 'true' ? 'checked' : ''}>`;
    const ch = f.choices || [];
    if (ch.length && !f.free) return `<select id="${id}">${ch.map(c => `<option value="${esc(c[0])}" ${String(c[0]) === String(val) ? 'selected' : ''}>${esc(c[1])}</option>`).join('')}</select>`;
    const list = ch.length ? ` list="${id}_l"><datalist id="${id}_l">${ch.map(c => `<option value="${esc(c[0])}">${esc(c[1])}</option>`).join('')}</datalist` : '';
    return `<input id="${id}" value="${esc(Array.isArray(val) ? val.join(', ') : val)}"${list}>`;
  }
  function readField(f, el) {
    if (!el) return undefined;
    if (f.kind === 'bool') return el.checked;
    const s = el.value.trim();
    if (s === '') return undefined;
    if (f.kind === 'int' || f.kind === 'float') return isNaN(+s) ? s : +s;
    // (a list of names, items 'str' - exclude_series 00258 - stays text: as a number it named no series)
    if (f.kind === 'list') return s.split(/[\s,;]+/).filter(Boolean).map(x => f.items !== 'str' && /^-?\d+$/.test(x) ? +x : x);
    return s;
  }
  const showVal = v => Array.isArray(v) ? v.join(', ') : typeof v === 'boolean' ? (v ? 'on' : 'off') : String(v);

  // given (a Next step, jobinputs.suggest_next): {inputs: {slot: job number}, settings: {job key: {setting: value}}}
  async function applyPage(name, given = null) {
    current = null; renderList();
    $('#main').innerHTML = '<div class="empty"><p>reading the workflow…</p></div>';
    let L;
    try { L = (await api('/api/project/workflows')).workflows; } catch (e) { $('#main').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
    const w = L.find(x => x.name === name);
    if (!w) { $('#main').innerHTML = `<div class="empty err">No workflow "${esc(name)}".</div>`; return; }
    const own = w.scope !== 'builtin';
    const extra = {};                 // key -> [setting names added by the user beyond the asked ones]
    const fieldsOf = t => (types[t] || {}).settings || [];
    const fOf = (t, n) => fieldsOf(t).find(f => f.name === n) || {name: n, kind: 'str'};
    const cands = s => usableJobs().filter(x => !s.types.length || s.types.includes(x.type)).sort((a, b) => b.id - a.id);
    const slotHtml = s => {
      const cs = cands(s);
      return `<div class="wfslot"><label for="wfs_${esc(s.name)}">${esc(s.name)}${s.optional ? ' <span class="muted">(optional)</span>' : ''}</label>
        <select id="wfs_${esc(s.name)}" data-slot="${esc(s.name)}"><option value="">${s.optional ? '(none)' : 'choose a job…'}</option>${cs.map(x => `<option value="${esc(x.name)}">${esc(jobTitle(x))}${x.label ? ' · ' + esc(x.label) : ''}${x.status !== 'finished' ? ' (' + esc(x.status) + ')' : ''}</option>`).join('')}</select>
        <span class="muted" style="font-size:12px">${esc(s.doc || '')}${s.from ? `${s.doc ? ' · ' : ''}saved from ${esc(s.from)}` : ''} · ${esc((s.types || []).slice(0, 5).join(' / '))}${(s.types || []).length > 5 ? ' …' : ''}${cs.length ? '' : ' · <span class="err">no such job in this project</span>'}</span></div>`;
    };
    $('#main').innerHTML = `<div class="jhead"><div class="title"><h1>Workflow: ${esc(w.name)}</h1>
        <div class="sub muted">${esc(w.description || '')} · ${w.jobs.length} jobs · ${w.scope === 'builtin' ? 'built in' : w.scope === 'project' ? 'this project' : 'yours (every project)'}</div></div>
        <div class="acts"><button id="wfback" class="quiet">← New job</button><button id="wfedit">${own ? 'Edit…' : 'Copy and edit…'}</button>${own ? '<button id="wfdelw" class="quiet danger">Delete</button>' : ''}</div></div>
      ${(w.problems || []).concat(...w.jobs.map(j => (j.problems || []).map(p => `${j.key}: ${p}`))).map(p => `<div class="warn">Not used: ${esc(p)}</div>`).join('')}
      <div class="wfpage">
        <div class="vcard"><h3>Inputs <span class="muted">from this project</span></h3>${w.slots.length ? w.slots.map(slotHtml).join('') : '<p class="muted" style="margin:0">None: it starts from its own first job.</p>'}
          <h3>Jobs <span class="muted">each made as by hand, queued on the one before it</span></h3><div id="wfjobs"></div>
          ${w.repeat ? `<div class="wfbar"><label for="wf_rounds">Rounds</label><input id="wf_rounds" type="number" min="1" max="${w.repeat.max}" step="1" value="${w.repeat.rounds}" style="width:5em"><span class="muted" style="font-size:12px">${esc(w.repeat.doc || 'repeated')}: ${esc(w.repeat.keys.join(', '))}; settings given here apply to every round</span></div>` : ''}
          <div class="wfbar"><label for="wf_label">Label prefix</label><input id="wf_label" placeholder="optional, e.g. try2"></div></div>
        <div class="vcard"><h3>Preview</h3><div class="wfgraph" id="wfgraph"></div><div class="wferr" id="wferrs"></div>
          <div class="wfbar"><button class="go" id="wfgo" disabled>Queue ${w.jobs.length} jobs</button><span class="muted" id="wfnote"></span></div></div>
      </div>`;
    $('#wfback').onclick = () => jobPicker();
    $('#wfedit').onclick = () => editPage(w.name, !own);
    if (own) $('#wfdelw').onclick = async () => {
      if (!await ask(`Delete the workflow "${w.name}"? The jobs it made stay.`, {ok: 'Delete', danger: true})) return;
      try { await api('/api/project/workflows/delete', {name: w.name, scope: w.scope}); jobPicker(); } catch (e) { alert(e.message); }
    };
    w.slots.forEach(s => { const c = cands(s).filter(x => x.status === 'finished'); const el = $('#wfs_' + CSS.escape(s.name)); if (c.length && el && !s.optional) el.value = c[0].name; });
    Object.entries((given || {}).inputs || {}).forEach(([sn, v]) => {      // the job the Next step came from
      const el = $('#wfs_' + CSS.escape(sn)), x = usableJobs().find(o => o.id === +v || o.name === String(v));
      if (el && x && [...el.options].some(o => o.value === x.name)) el.value = x.name;
    });
    const body = () => {
      const inputs = {}, settings = {};
      w.slots.forEach(s => { const v = $('#wfs_' + CSS.escape(s.name)).value; if (v) inputs[s.name] = v; });
      w.jobs.forEach(j => {
        const names = [...new Set([...(j.ask || []), ...(extra[j.key] || [])])];
        names.forEach(n => { const v = readField(fOf(j.type, n), document.getElementById(`wfv_${j.key}_${n}`)); if (v !== undefined) (settings[j.key] = settings[j.key] || {})[n] = v; });
      });
      if (w.repeat) settings.rounds = Math.round(+$('#wf_rounds').value) || w.repeat.rounds;   // the block's rounds
      return {name: w.name, inputs, settings, label: $('#wf_label').value.trim()};
    };
    const chips = (j, sets) => sets.length ? sets.map(s => `<span class="wfv ${s.src === 'given' ? 'given' : s.src.startsWith('preset') ? 'preset' : s.src.startsWith('project') || s.src === 'stain' ? 'project' : ''}" title="from ${esc(s.src)}">${esc(fOf(j.type, s.name).label || s.name)} ${esc(showVal(s.value))}</span>`).join('')
      : `<span class="muted" style="font-size:12px">${lastPlan ? 'its type\'s defaults' : '…'}</span>`;
    const drawJobs = plan => {
      const P = Object.fromEntries(((plan || {}).jobs || []).map(x => [x.key, x]));
      const keep = {};
      document.querySelectorAll('#wfjobs [id^=wfv_]').forEach(el => { keep[el.id] = el.type === 'checkbox' ? el.checked : el.value; });
      $('#wfjobs').innerHTML = w.jobs.map(j => {
        const p = P[j.key] || {}, sets = (p.settings || []).filter(s => !(j.ask || []).includes(s.name) && !(extra[j.key] || []).includes(s.name));
        const names = [...new Set([...(j.ask || []), ...(extra[j.key] || [])])];
        const pv = Object.fromEntries((p.settings || []).map(s => [s.name, s.value]));
        return `<div class="wfjob"><div class="h"><b>${esc(j.name || typeName(j.type))}</b><span class="k">${esc(j.key)}</span>${w.repeat && w.repeat.keys.includes(j.key) ? '<span class="muted" style="font-size:12px">every round</span>' : ''}${j.preset ? `<span class="muted" style="font-size:12px">preset ${esc(j.preset)}</span>` : ''}</div>
          ${p.inputs ? `<div class="ins">${Object.entries(p.inputs).map(([k, v]) => `${esc(k)} ← ${esc(Array.isArray(v) ? v.join(', ') : v)}`).join(' · ')}</div>` : ''}
          <div class="wfvals">${chips(j, sets)}</div>
          ${names.map(n => { const f = fOf(j.type, n), id = `wfv_${j.key}_${n}`; return `<div class="wfset ${(j.ask || []).includes(n) ? 'ask' : ''}"><label for="${id}">${esc(f.label || n)}</label>${fieldInput(f, id in keep ? (f.kind === 'bool' ? keep[id] : keep[id]) : pv[n] ?? (f.kind === 'bool' ? f.default : ''), id)}${(j.ask || []).includes(n) ? '<span></span>' : `<button type="button" class="quiet" data-rm="${esc(j.key)}:${esc(n)}" aria-label="remove">✕</button>`}</div>`; }).join('')}
          <div class="wfadd"><select data-add="${esc(j.key)}" aria-label="change another setting of ${esc(j.key)}"><option value="">Change another setting…</option>${fieldsOf(j.type).filter(f => !names.includes(f.name) && f.name !== 'gpus').map(f => `<option value="${esc(f.name)}">${esc(f.label || f.name)}</option>`).join('')}</select></div></div>`;
      }).join('');
      document.querySelectorAll('#wfjobs [data-add]').forEach(s => s.onchange = () => { if (!s.value) return; (extra[s.dataset.add] = extra[s.dataset.add] || []).push(s.value); drawJobs(lastPlan); schedule(); });
      document.querySelectorAll('#wfjobs [data-rm]').forEach(b => b.onclick = () => { const [k, n] = b.dataset.rm.split(':'); extra[k] = (extra[k] || []).filter(x => x !== n); drawJobs(lastPlan); schedule(); });
      document.querySelectorAll('#wfjobs [id^=wfv_]').forEach(el => { el.oninput = schedule; el.onchange = schedule; });
      // the symmetry asked of several jobs is one statement: typed on one, the others still empty (or still as this one
      // was) take it; each can still differ, and one left empty is C1 as in each job's form
      const syms = [...document.querySelectorAll('#wfjobs [id^=wfv_][id$=_sym]')].filter(el => w.jobs.some(j => el.id === `wfv_${j.key}_sym` && (j.ask || []).includes('sym')));
      syms.forEach(el => {
        el.dataset.was = el.value;
        el.oninput = el.onchange = () => {
          syms.forEach(o => { if (o !== el && (o.value === '' || o.value === el.dataset.was)) { o.value = el.value; o.dataset.was = el.value; } });
          el.dataset.was = el.value;
          schedule();
        };
      });
    };
    let lastPlan = null, timer = null, seq = 0;
    const here = () => !!$('#wfgraph') && !!$('#wfjobs');          // the page is still shown (not another job's)
    const refresh = async () => {
      if (!here()) return;
      const my = ++seq;
      let p;
      try { p = await api('/api/project/workflows/plan', body()); }
      catch (e) { if (here()) { $('#wferrs').innerHTML = `<div>${esc(e.message)}</div>`; $('#wfgo').disabled = true; } return; }
      if (my !== seq || !here()) return;
      lastPlan = p;
      const slotText = {};
      w.slots.forEach(s => { const v = $('#wfs_' + CSS.escape(s.name)).value; slotText[s.name] = v ? jobTitle(byName(v) || {name: v, type: ''}) : 'not chosen'; });
      $('#wfgraph').innerHTML = graphOf(w, slotText);
      $('#wferrs').innerHTML = p.errors.map(e => `<div>${esc(e)}</div>`).join('');
      const unset = p.jobs.flatMap(j => (j.unset || []).map(n => `${j.key}: ${fOf(j.type, n).label || n}`));
      $('#wfnote').textContent = p.stain ? 'negative stain (its defaults apply). ' : '';
      if (unset.length) $('#wfnote').textContent += `Asked, at its default now: ${unset.join(', ')}.`;
      $('#wfgo').disabled = !p.ok;
      $('#wfgo').textContent = `Queue ${p.jobs.length} jobs`;      // the rounds written out
      if (!document.querySelector('#wfjobs .wfjob')) drawJobs(p);
      else document.querySelectorAll('#wfjobs .wfjob').forEach((el, i) => {     // settings chips only (inputs kept as typed)
        const j = w.jobs[i], pj = p.jobs.find(x => x.key === j.key) || {};
        const sets = (pj.settings || []).filter(s => !(j.ask || []).includes(s.name) && !(extra[j.key] || []).includes(s.name));
        const box = el.querySelector('.wfvals'); const ins = el.querySelector('.ins');
        if (ins && pj.inputs) ins.innerHTML = Object.entries(pj.inputs).map(([k, v]) => `${esc(k)} ← ${esc(Array.isArray(v) ? v.join(', ') : v)}`).join(' · ');
        if (box) box.innerHTML = chips(j, sets);
      });
    };
    const schedule = () => { clearTimeout(timer); if (here()) timer = setTimeout(refresh, 250); };
    w.slots.forEach(s => { $('#wfs_' + CSS.escape(s.name)).onchange = schedule; });
    $('#wf_label').oninput = schedule;
    if (w.repeat) $('#wf_rounds').oninput = schedule;
    drawJobs(null);
    Object.entries((given || {}).settings || {}).forEach(([k, sets]) => Object.entries(sets || {}).forEach(([n, v]) => {
      const el = document.getElementById(`wfv_${k}_${n}`);       // (asked settings only: a field is drawn for those)
      if (el && v !== '' && v != null) { if (el.type === 'checkbox') el.checked = !!v; else el.value = v; el.dataset.was = el.value; }
    }));
    await refresh();
    $('#wfgo').onclick = async () => {
      $('#wfgo').disabled = true;
      try {
        clearTimeout(timer); seq++;
        const r = await api('/api/project/workflows/apply', body());
        await load();
        toast(`Queued ${r.jobs.length} jobs: ${r.jobs.map(j => j.name.slice(0, 3)).join(', ')}.`);
        if (r.jobs.length) showJob(r.jobs[0].name);
      } catch (e) { if (here()) { $('#wferrs').innerHTML = `<div>${esc(e.message)}</div>`; $('#wfgo').disabled = false; } }
    };
  }

  // ------------------------------------------------------------------ edit page (name, description, labels, values, asked)
  async function editPage(name, copy = false) {
    current = null; renderList();
    let r;
    try { r = await api('/api/project/workflows/raw?name=' + enc(name)); } catch (e) { alert(e.message); return; }
    const fieldsOf = t => (types[t] || {}).settings || [];
    const fOf = (t, n) => fieldsOf(t).find(f => f.name === n) || {name: n, kind: 'str'};
    const W = JSON.parse(JSON.stringify(r)); delete W.scope;
    W.jobs.forEach(j => { j.values = j.values || {}; j.ask = j.ask || []; });
    const draw = () => {
      $('#main').innerHTML = `<div class="jhead"><div class="title"><h1>${copy ? 'Copy of' : 'Edit'} workflow: ${esc(name)}</h1>
          <div class="sub muted">${copy ? 'a built-in workflow is kept as it is: this saves a copy of your own' : 'the inputs and the jobs\' order come from the jobs it was saved from; here: names, labels and the settings each job sets'}</div></div>
          <div class="acts"><button id="wfcancel" class="quiet">Cancel</button><button id="wfsavee" class="go">Save</button></div></div>
        <div class="wfpage wfedit"><div class="vcard">
          <div class="wfset"><label for="wfe_name">Name</label><input id="wfe_name" value="${esc(copy ? W.name + ' (mine)' : W.name)}"><span></span></div>
          <div class="wfset"><label for="wfe_desc">When to use it</label><input id="wfe_desc" value="${esc(W.description || '')}"><span></span></div>
          ${copy ? '' : `<div class="wfset"><label>Kept for</label><span class="muted">${r.scope === 'project' ? 'only this project' : 'all your projects'}</span><span></span></div>`}
          ${copy ? `<div class="wfset"><label for="wfe_scope">Keep it for</label><select id="wfe_scope"><option value="user">all my projects</option><option value="project">only this project</option></select><span></span></div>` : ''}
          ${(W.slots || []).map((s, i) => `<div class="wfset"><label for="wfe_s${i}">Input ${esc(s.name)}</label><input id="wfe_s${i}" data-slot="${i}" value="${esc(s.doc || '')}" placeholder="what it is (help shown when applying)"><span></span></div>`).join('')}
          <div class="wferr" id="wfe_err"></div></div>
          <div class="vcard">${W.jobs.map((j, k) => `<div class="wfjob"><div class="h"><b>${esc(typeName(j.type))}</b><span class="k">${esc(j.key)}</span>${j.preset ? `<span class="muted" style="font-size:12px">preset ${esc(j.preset)}</span>` : ''}</div>
            <div class="wfset"><label for="wfe_l${k}">Label</label><input id="wfe_l${k}" data-label="${k}" value="${esc(j.label || '')}" placeholder="its label (after the prefix)"><span></span></div>
            ${Object.entries(j.values).map(([n, v]) => { const f = fOf(j.type, n); return `<div class="wfset"><label for="wfe_${k}_${esc(n)}">${esc(f.label || n)}</label>${fieldInput(f, v, `wfe_${k}_${n}`)}<button type="button" class="quiet" data-rmv="${k}:${esc(n)}" aria-label="remove" title="back to its default">✕</button></div>`; }).join('')}
            <div class="wfvals">${j.ask.map(n => `<span class="wfv given">set when applied: ${esc(fOf(j.type, n).label || n)} <button type="button" class="quiet" style="padding:0 4px" data-rma="${k}:${esc(n)}" aria-label="do not ask">✕</button></span>`).join('')}</div>
            <div class="wfadd"><select data-addv="${k}" aria-label="add a setting"><option value="">Set another setting…</option>${fieldsOf(j.type).filter(f => !(f.name in j.values) && f.name !== 'gpus' && !(f.job_types || []).length).map(f => `<option value="${esc(f.name)}">${esc(f.label || f.name)}</option>`).join('')}</select>
              <select data-adda="${k}" aria-label="ask for a setting"><option value="">Ask for a setting when applied…</option>${fieldsOf(j.type).filter(f => !j.ask.includes(f.name) && f.name !== 'gpus').map(f => `<option value="${esc(f.name)}">${esc(f.label || f.name)}</option>`).join('')}</select></div></div>`).join('')}</div></div>`;
      const pull = () => {           // the form's values into W before redrawing or saving
        W.jobs.forEach((j, k) => {
          const l = document.querySelector(`[data-label="${k}"]`); if (l) j.label = l.value.trim();
          Object.keys(j.values).forEach(n => { const v = readField(fOf(j.type, n), document.getElementById(`wfe_${k}_${n}`)); if (v !== undefined) j.values[n] = v; });
        });
        (W.slots || []).forEach((s, i) => { const el = document.querySelector(`[data-slot="${i}"]`); if (el) s.doc = el.value.trim(); });
      };
      document.querySelectorAll('[data-addv]').forEach(s => s.onchange = () => { pull(); const j = W.jobs[+s.dataset.addv], f = fOf(j.type, s.value); j.values[s.value] = f.default ?? ''; draw(); });
      document.querySelectorAll('[data-adda]').forEach(s => s.onchange = () => { pull(); W.jobs[+s.dataset.adda].ask.push(s.value); draw(); });
      document.querySelectorAll('[data-rmv]').forEach(b => b.onclick = () => { pull(); const [k, n] = b.dataset.rmv.split(':'); delete W.jobs[+k].values[n]; draw(); });
      document.querySelectorAll('[data-rma]').forEach(b => b.onclick = () => { pull(); const [k, n] = b.dataset.rma.split(':'); W.jobs[+k].ask = W.jobs[+k].ask.filter(x => x !== n); draw(); });
      $('#wfcancel').onclick = () => applyPage(name);
      $('#wfsavee').onclick = async () => {
        pull();
        const nn = $('#wfe_name').value.trim(), scope = copy ? $('#wfe_scope').value : r.scope;
        try {
          const out = await api('/api/project/workflows/save', {workflow: W, name: nn, description: $('#wfe_desc').value.trim(), scope, old_name: copy ? null : name});
          toast(`Saved "${out.workflow.name}".`); applyPage(out.workflow.name);
        } catch (e) { $('#wfe_err').textContent = e.message; }
      };
    };
    draw();
  }

  window.CelerisWorkflows = {railBar, menuHtml, wireMenu, deleteDialog, saveDialog, pickerSection, applyPage, editPage,
    copySettings, wirePaste, graphSvg};
})();
