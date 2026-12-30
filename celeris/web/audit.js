// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The audit trail, checksums and finalised records (audit.py, integrity.py, records.py; /api/project/audit*,
// /integrity*, /records*; docs/audit-trail.md). Self-contained: Project > Audit trail… opens the page (timeline with
// filters, chain verification, export, records with sign-off, checksums); dash.js's showJob calls CelerisAudit.jobCard(j)
// for the job's own card (its entries, checksum state, records, Finalise report…). Styles: AUD_STYLE below.
'use strict';
window.CelerisAudit = (() => {
  const e = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const $q = (s, el = document) => el.querySelector(s);
  const AUD_STYLE = `
  .audpage .audbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: end; margin: 8px 0 12px; }
  .audpage .audbar label { display: flex; flex-direction: column; font-size: 12px; color: var(--ink2); gap: 3px; min-width: 0; }
  .audpage .audbar input, .audpage .audbar select { max-width: 180px; }
  .audchain { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; padding: 10px 12px; border: 1px solid var(--line);
    border-radius: 8px; background: var(--surface); }
  .audchain.ok b.st { color: var(--good); } .audchain.bad b.st { color: var(--bad); }
  .audtbl { width: 100%; border-collapse: collapse; font-size: 12.5px; table-layout: fixed; }
  .audtbl th, .audtbl td { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--line); vertical-align: top; overflow-wrap: anywhere; }
  .audtbl th { color: var(--ink2); font-weight: 600; position: sticky; top: 0; background: var(--surface); }
  .audtbl td.d { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; color: var(--ink2); }
  .audtbl col.c1 { width: 56px; } .audtbl col.c2 { width: 150px; } .audtbl col.c3 { width: 170px; } .audtbl col.c4 { width: 120px; } .audtbl col.c5 { width: 150px; } .audtbl col.c6 { width: 150px; }
  .audwrap { overflow-x: auto; max-width: 100%; }
  @media (max-width: 760px) {                      /* a phone: each entry a block, not six narrow columns */
    .audtbl, .audtbl tbody { display: block; } .audtbl colgroup, .audtbl thead { display: none; }
    .audtbl tr { display: block; padding: 6px 0; border-bottom: 1px solid var(--line); }
    .audtbl td { display: inline; border: 0; padding: 0 6px 0 0; } .audtbl td.d { display: block; padding-top: 2px; }
  }
  .audpill { display: inline-block; border-radius: 99px; padding: 1px 8px; font-size: 11.5px; border: 1px solid var(--line); }
  .audpill.ok, .audpill.approved, .audpill.reviewed, .audpill.final { color: var(--good); border-color: var(--good); }
  .audpill.problems, .audpill.superseded, .audpill.rejected, .audpill.unauth { color: var(--bad); border-color: var(--bad); }
  .audpill.pending { color: var(--ink2); }
  .audpill.agent { color: var(--data); border-color: var(--data); }
  .audrec { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; margin: 8px 0; background: var(--surface); }
  .audrec .acts { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .audrec ul { margin: 6px 0 0; padding-left: 18px; font-size: 12.5px; }
  .auddlg { position: fixed; inset: 0; background: rgba(0,0,0,.45); display: flex; align-items: center; justify-content: center; z-index: 60; padding: 16px; }
  .auddlg form { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; width: min(520px, 100%);
    display: flex; flex-direction: column; gap: 9px; max-height: 92vh; overflow: auto; }
  .auddlg label { display: flex; flex-direction: column; gap: 3px; font-size: 12.5px; color: var(--ink2); }
  .auddlg .row { display: flex; gap: 8px; justify-content: flex-end; }
  .auddlg .note { font-size: 12px; color: var(--ink2); }
  .audcard .audhead { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  .audcard .audhead .panelead { margin: 0; }
  .audcard .audhead .acts { display: flex; gap: 6px; flex-wrap: wrap; }
  .audpage a.btn, .audcard a.btn { display: inline-block; padding: 4px 10px; border: 1px solid var(--line); border-radius: 6px;
    color: var(--ink); text-decoration: none; font-size: 12.5px; background: var(--well); }
  .audpage a.btn:hover, .audcard a.btn:hover { border-color: var(--data); }
  `;
  function style() { if (!document.getElementById('aud-style')) document.head.insertAdjacentHTML('beforeend', `<style id="aud-style">${AUD_STYLE}</style>`); }
  // the AI agent of an entry (audit.agent_info): name, model, client, session; the model is self-declared, never verified
  const agentText = g => !g ? '' : `<span class="audpill agent" title="made by an AI agent (${e(g.source || '')}); the model is ${g.declared ? 'self-declared' : 'from the client\'s configuration'}, not verified">${e(g.name || 'agent')}</span>`
    + [g.model ? 'model ' + g.model : '', g.client ? g.client : '', g.session ? 'session ' + String(g.session).slice(0, 12) : ''].filter(Boolean).map(x => ` <span class="muted">${e(x)}</span>`).join(' ·');
  const actorText = (a, withAgent = true) => `${e(a.login || a.user || '?')}${a.login && a.user ? ` <span class="muted">(${e(a.user)})</span>` : ''}${withAgent && a.agent ? '<br>' + agentText(a.agent) : ''}`;
  const agentCell = g => !g ? '<span class="muted">person</span>' : `${agentText({...g, model: '', client: '', session: ''})}${g.model ? `<br><span class="muted">model</span> ${e(g.model)}` : ''}${g.client ? `<br><span class="muted">client</span> ${e(g.client)}` : ''}${g.session ? `<br><span class="muted">session</span> ${e(String(g.session).slice(0, 12))}` : ''}`;
  const brief = d => { const s = JSON.stringify(d); return s.length > 260 ? s.slice(0, 260) + '…' : s; };
  let info = null;                                 // /records: {password, os_user}

  // ------------------------------------------------------------------ the menu entry
  function menu() {
    style();
    const ml = $q('header.top .menu-list');
    if (!ml || document.getElementById('auditbtn')) return;
    const m = document.createElement('button');
    m.id = 'auditbtn';
    m.title = 'every change of record in this project (jobs made, run, changed, deleted; thresholds, selections, imports, exports), its hash chain, file checksums and signed records';
    m.textContent = 'Audit trail…';
    m.onclick = () => { const d = m.closest('details'); if (d) d.open = false; page(); };
    const after = document.getElementById('samplebtn') || document.getElementById('compute');
    if (after) after.after(m); else ml.appendChild(m);
  }

  // ------------------------------------------------------------------ the page
  const F = {job: '', action: '', user: '', frontend: '', agent: '', since: '', until: '', text: ''};
  let rows = [];
  async function page() {
    style();
    if (typeof current !== 'undefined') { current = null; if (typeof renderList === 'function') renderList(); }
    const main = $q('#main');
    main.innerHTML = `<div class="head"><div class="title"><h1>Audit trail</h1>
        <div class="sub">Every change of record in this project, chained by SHA-256 so that an edited, deleted or reordered entry is detected;
        checksums of the input and result files; finalised records and their signatures.
        <a href="/docs/audit-trail" target="_blank" rel="noopener">How it works and its limits</a></div></div><div></div>
        <div class="acts"><button id="audverify">Verify the chain</button></div></div>
      <div class="pane form2 audpage">
        <div class="audchain" id="audchain">checking the chain…</div>
        <h2 class="csh">Records and sign-off</h2><div id="audrecs"><p class="muted">reading…</p></div>
        <h2 class="csh">Checksums</h2><div class="vcard" id="audint"><p class="muted">reading…</p></div>
        <h2 class="csh">Timeline</h2>
        <div class="audbar" id="audbar"></div>
        <div class="audwrap"><table class="audtbl"><colgroup><col class="c1"><col class="c2"><col class="c3"><col class="c4"><col class="c5"><col class="c6"><col></colgroup>
          <thead><tr><th>#</th><th>Time (UTC)</th><th>Action</th><th>Job</th><th>Who</th><th title="the AI agent that made the entry: name, model (self-declared or from the client's configuration, not verified), MCP client, session">Agent</th><th>Details</th></tr></thead><tbody id="audrows"></tbody></table></div>
        <p><button id="audmore" class="quiet" hidden>Older entries</button> <span class="muted" id="audn"></span></p>
      </div>`;
    $q('#audverify').onclick = () => verify(true);
    verify(false);
    recs();
    integ();
    await load(true);
  }

  async function verify(rec) {
    const el = $q('#audchain'); if (!el) return;
    el.className = 'audchain'; el.textContent = 'checking the chain…';
    let v; try { v = await api('/api/project/audit/verify', rec ? {} : undefined); } catch (x) { el.textContent = x.message; return; }  // (recorded: a POST)
    const bad = (v.problems || []).length + ((v.anchors || {}).bad || []).length;
    el.className = 'audchain ' + (v.ok ? 'ok' : 'bad');
    el.innerHTML = `<b class="st">${v.ok ? 'Chain intact' : 'Chain broken'}</b>
      <span>${v.entries} entries · head #${v.head.seq} <code>${e(String(v.head.hash).slice(0, 16))}…</code></span>
      <span class="muted">${(v.anchors || {}).checked || 0} heads kept elsewhere checked${rec ? ' · this verification recorded' : ''}</span>
      ${bad ? `<ul>${(v.problems || []).slice(0, 20).map(p => `<li>entry ${p.seq}: ${e(p.problem)}</li>`).join('')}
        ${((v.anchors || {}).bad || []).slice(0, 20).map(b => `<li>${e(b.source)} (entry ${b.seq}): ${e(b.problem)}</li>`).join('')}</ul>` : ''}`;
  }

  function query(extra = {}) {
    const p = new URLSearchParams();
    Object.entries({...F, ...extra}).forEach(([k, v]) => { if (v !== '' && v != null) p.set(k, v); });
    return p.toString();
  }

  async function load(first) {
    let d;
    try { d = await api('/api/project/audit?' + query(first ? {} : {before: rows.length ? rows[rows.length - 1].seq : 0})); }
    catch (x) { $q('#audrows').innerHTML = `<tr><td colspan="7" class="err">${e(x.message)}</td></tr>`; return; }
    rows = first ? d.entries : rows.concat(d.entries);
    if (first) bar(d);
    $q('#audrows').innerHTML = rows.map(x => `<tr title="${e(d.descriptions[x.action] || '')}"><td>${x.seq}</td><td>${e(x.utc.replace('T', ' ').slice(0, 19))}</td>
      <td>${e(x.action)}</td><td>${x.job ? `<a href="#${encodeURIComponent(x.job)}">${e(x.job)}</a>` : '<span class="muted">project</span>'}</td>
      <td>${actorText(x.actor, false)}<br><span class="muted">${e(x.actor.frontend || '')}${x.actor.client ? ' · ' + e(x.actor.client) : ''}</span></td>
      <td>${agentCell(x.actor.agent)}</td>
      <td class="d">${e(brief(x.details))}</td></tr>`).join('') || '<tr><td colspan="7" class="muted">no entry matches</td></tr>';
    $q('#audn').textContent = `${rows.length} shown of ${d.total} entries`;
    $q('#audmore').hidden = d.entries.length < 200;
    $q('#audmore').onclick = () => load(false);
  }

  function bar(d) {
    const opt = (list, v) => `<option value="">all</option>` + list.map(x => `<option ${x === v ? 'selected' : ''}>${e(x)}</option>`).join('');
    const prefixes = [...new Set(d.actions.map(a => a.split('.')[0] + '.'))];
    $q('#audbar').innerHTML = `<label>Job<input id="af_job" value="${e(F.job)}" placeholder="number or name" size="10"></label>
      <label>Action<select id="af_action">${opt([...prefixes, ...d.actions], F.action)}</select></label>
      <label>Who<select id="af_user">${opt(d.users, F.user)}</select></label>
      <label>Front end<select id="af_frontend">${opt(d.frontends, F.frontend)}</select></label>
      <label title="entries an AI agent made (its name, the MCP client, a declared model) or the others">Agents<select id="af_agent"><option value="">people and agents</option>
        <option value="agents" ${F.agent === 'agents' ? 'selected' : ''}>by agents only</option><option value="people" ${F.agent === 'people' ? 'selected' : ''}>people only</option>
        ${(d.agents || []).map(x => `<option value="${e(x)}" ${x === F.agent ? 'selected' : ''}>${e(x)}</option>`).join('')}</select></label>
      <label>From (UTC)<input id="af_since" type="date" value="${e(F.since)}"></label>
      <label>To (UTC)<input id="af_until" type="date" value="${e(F.until)}"></label>
      <label>Text<input id="af_text" value="${e(F.text)}" placeholder="in the details" size="12"></label>
      <button id="afgo">Show</button><button id="afclear" class="quiet">Clear</button>
      <span style="flex:1"></span>
      <a class="btn" id="afcsv" href="#">Export CSV</a><a class="btn" id="afjson" href="#">Export JSON</a>`;
    $q('#afgo').onclick = () => { Object.keys(F).forEach(k => { F[k] = $q('#af_' + k).value.trim(); }); load(true); };
    $q('#afclear').onclick = () => { Object.keys(F).forEach(k => { F[k] = ''; }); load(true); };
    const exp = fmt => async ev => {                // a POST (an export is recorded and anchored), saved as a file
      ev.preventDefault();
      const body = {format: fmt};
      Object.entries(F).forEach(([k, v]) => { if (v !== '' && v != null) body[k] = v; });
      const headers = {'Content-Type': 'application/json', ...(PROJECT ? {'X-Celeris-Project': encodeURIComponent(PROJECT)} : {})};
      let r;
      try { r = await fetch(withProject('/api/project/audit/export'), {method: 'POST', headers, body: JSON.stringify(body)}); }
      catch (x) { alert('Export failed: ' + x.message); return; }
      if (!r.ok) { const d = await r.json().catch(() => ({})); alert('Export failed: ' + (d.detail || r.statusText)); return; }
      const name = ((r.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/) || [])[1] || `audit.${fmt}`;
      const url = URL.createObjectURL(await r.blob());
      const a = document.createElement('a');
      a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
    };
    $q('#afcsv').onclick = exp('csv');
    $q('#afjson').onclick = exp('json');
  }

  async function integ(el = $q('#audint'), job = '') {
    if (!el) return;
    let d; try { d = await api('/api/project/integrity' + (job ? '?job=' + encodeURIComponent(job) : '')); } catch (x) { el.textContent = x.message; return; }
    const c = d.counts || {};
    const n = Object.values(c).reduce((a, b) => a + b, 0);
    el.innerHTML = `<p><span class="audpill ${e(d.state)}">${e({ok: 'all verified', problems: 'problems', pending: 'checksums pending', none: 'no files registered'}[d.state] || d.state)}</span>
      ${n} files · ${Object.entries(c).map(([k, v]) => `${v} ${e(k)}`).join(' · ')} · ${(d.bytes / 1e9).toFixed(2)} GB</p>
      ${(d.problems || []).length ? `<ul>${d.problems.slice(0, 20).map(p => `<li><code>${e(p.path)}</code>: ${e(p.status)}${p.note ? ' (' + e(p.note) + ')' : ''}</li>`).join('')}</ul>` : ''}
      ${job ? '' : `<p class="acts"><button id="audcheck">Check the files again</button> <button id="audhash" class="quiet">Hash pending files now</button>
        <span class="muted" id="audchk">${d.check && d.check.running ? 'checking…' : d.check && d.check.result ? `last check: ${d.check.result.ok} ok, ${d.check.result.mismatch} changed, ${d.check.result.missing} missing` : 'A check reads every file again (movies: hours on large projects).'}</span></p>`}`;
    const ck = $q('#audcheck', el);
    if (ck) ck.onclick = async () => { await api('/api/project/integrity/check', {}); $q('#audchk', el).textContent = 'checking… (this page shows the result when it ends)'; poll(el); };
    const hh = $q('#audhash', el);
    if (hh) hh.onclick = async () => { const r = await api('/api/project/integrity/hash', {}); $q('#audchk', el).textContent = r.started ? 'hashing in the background' : 'nothing to hash, or a hasher is running'; };
  }
  async function poll(el) {
    for (let i = 0; i < 3600; i++) {
      await new Promise(r => setTimeout(r, 3000));
      if (!document.body.contains(el)) return;
      let d; try { d = await api('/api/project/integrity'); } catch (x) { return; }
      if (!d.check || !d.check.running) { integ(el); return; }
    }
  }

  // ------------------------------------------------------------------ records
  async function recs(el = $q('#audrecs'), job = '') {
    if (!el) return;
    let d; try { d = await api('/api/project/records' + (job ? '?job=' + encodeURIComponent(job) : '')); } catch (x) { el.textContent = x.message; return; }
    info = d;
    if (!d.records.length) { el.innerHTML = `<p class="muted">No record yet. A job's page has <b>Finalise report…</b>: the report and a manifest of its files, frozen and signed.</p>`; return; }
    const waiting = d.records.filter(r => r.review && !['reviewed', 'approved', 'rejected', 'superseded'].includes(r.status));
    el.innerHTML = (waiting.length && !job ? `<p>${waiting.length} record${waiting.length > 1 ? 's' : ''} waiting for review: ${waiting.map(r => `R${r.id} (${e(r.review.reviewer)})`).join(', ')}</p>` : '')
      + d.records.slice().reverse().map(r => `<div class="audrec" data-id="${r.id}"><b>R${String(r.id).padStart(4, '0')}</b> ${e(r.title)}
        <span class="audpill ${e(r.status)}">${e(r.status)}</span> <span class="muted">${new Date(r.created * 1000).toISOString().slice(0, 16).replace('T', ' ')} UTC · manifest <code>${e(String(r.manifest_sha256 || '').slice(0, 12))}…</code></span>
        ${r.superseded ? `<div class="muted">superseded by entry ${r.superseded.seq} (${e(r.superseded.action)}, ${e(r.superseded.utc)}): its files are kept as they were</div>` : ''}
        ${r.review ? `<div class="muted">review asked of ${e(r.review.reviewer)}${r.review.note ? ': ' + e(r.review.note) : ''}</div>` : ''}
        <ul>${r.signatures.map(s => `<li>${e(s.meaning)} by <b>${e(s.signer)}</b>, ${e(s.utc.replace('T', ' ').slice(0, 19))} UTC ·
          ${s.auth.authenticated ? e(s.auth.method.replace('_', ' ')) : '<span class="audpill unauth">unauthenticated</span>'}${s.comment ? ' · ' + e(s.comment) : ''}</li>`).join('') || '<li class="muted">not signed</li>'}</ul>
        <div class="acts"><a class="btn" target="_blank" rel="noopener" href="${withProject('/api/project/records/file?id=' + r.id + '&name=report.html')}">Report</a>
          ${r.files.includes('report.pdf') ? `<a class="btn" target="_blank" rel="noopener" href="${withProject('/api/project/records/file?id=' + r.id + '&name=report.pdf')}">PDF</a>` : ''}
          <a class="btn" target="_blank" rel="noopener" href="${withProject('/api/project/records/file?id=' + r.id + '&name=signoff.html')}">Sign-off sheet</a>
          <a class="btn" target="_blank" rel="noopener" href="${withProject('/api/project/records/file?id=' + r.id + '&name=manifest.json')}">Manifest</a>
          <button data-act="verify">Verify</button>${r.status === 'superseded' ? '' : `${d.user && !d.user.can_sign ? '' : '<button data-act="sign" class="go">Sign…</button>'}<button data-act="review" class="quiet">Ask for review…</button>`}
          <span class="muted" data-out></span></div></div>`).join('');
    el.querySelectorAll('.audrec').forEach(box => {
      const id = +box.dataset.id, out = $q('[data-out]', box);
      box.querySelectorAll('button').forEach(b => b.onclick = async () => {
        if (b.dataset.act === 'verify') {
          out.textContent = 'verifying…';
          try { const v = await api('/api/project/records/verify?id=' + id); out.textContent = v.ok ? 'matches its manifest; its audit head is in the chain' : 'PROBLEMS: ' + v.problems.join('; '); }
          catch (x) { out.textContent = x.message; }
        } else if (b.dataset.act === 'sign') signDialog(id, () => recs(el, job));
        else reviewDialog(id, () => recs(el, job));
      });
    });
  }

  function dialog(html, onSubmit) {
    style();
    const d = document.createElement('div');
    d.className = 'auddlg';
    d.innerHTML = `<form>${html}<div class="err" data-err></div><div class="row"><button type="button" data-x class="quiet">Cancel</button><button class="go" type="submit">OK</button></div></form>`;
    document.body.appendChild(d);
    const close = () => { d.remove(); window.removeEventListener('hashchange', close); };
    window.addEventListener('hashchange', close);           // (another page: the dialog goes with this one)
    $q('[data-x]', d).onclick = close;
    d.addEventListener('keydown', ev => { if (ev.key === 'Escape') close(); });
    $q('form', d).onsubmit = async ev => {
      ev.preventDefault();
      const btn = $q('button[type=submit]', d); btn.disabled = true;
      try { await onSubmit(d); close(); } catch (x) { $q('[data-err]', d).textContent = x.message; btn.disabled = false; }
    };
    const first = $q('input,select', d); if (first) first.focus();
    return d;
  }
  const pwField = () => info && info.user
    ? `<label>Your project password (typed again to sign)<input type="password" name="password" autocomplete="current-password" required></label>`
    : info && info.password
    ? `<label>Dashboard password (typed again to sign)<input type="password" name="password" autocomplete="current-password" required></label>`
    : `<p class="note">This dashboard has no password: every signature is recorded as <b>unauthenticated</b>: set a dashboard password to authenticate signatures.</p>`;
  async function ensureInfo() { if (!info) { try { info = await api('/api/project/records'); } catch (x) { info = {password: false, os_user: ''}; } } }

  async function signDialog(id, done) {
    await ensureInfo();
    dialog(`<h3>Sign record R${String(id).padStart(4, '0')}</h3>
      ${info && info.user ? `<p class="note">Signing as <b>${e(info.user.name)}</b> (logged in to this project).</p><input type="hidden" name="signer" value="${e(info.user.name)}">`
        : `<label>Your name<input name="signer" required autocomplete="name" value="${e(localStorage.getItem('celeris-audit-signer') || '')}"></label>`}
      <label>Meaning<select name="meaning"><option>authored</option><option>reviewed</option><option>approved</option><option>rejected</option></select></label>
      ${pwField()}<label>Comment<input name="comment"></label>
      <p class="note">The signature binds your name, its meaning and the time (UTC) to the record's manifest (SHA-256) and is written to the audit trail.
        A reviewer or approver must be another person than the author.</p>`, async d => {
      const f = Object.fromEntries(new FormData($q('form', d)));
      if (!(info && info.user)) { try { localStorage.setItem('celeris-audit-signer', f.signer); } catch (x) { /* private window */ } }
      await api('/api/project/records/sign', {id, ...f});
      done && done();
    });
  }
  function reviewDialog(id, done) {
    dialog(`<h3>Ask for a review of R${String(id).padStart(4, '0')}</h3>
      <label>Reviewer's name<input name="reviewer" required></label><label>Note<input name="note"></label>
      <p class="note">The request is recorded; the record shows as waiting for that person until they sign it reviewed (or rejected).</p>`,
      async d => { await api('/api/project/records/review', {id, ...Object.fromEntries(new FormData($q('form', d)))}); done && done(); });
  }
  async function finaliseDialog(j, done) {
    await ensureInfo();
    dialog(`<h3>Finalise the report of ${e(j.name)}</h3>
      <p class="note">Writes the job report (HTML, and PDF when a headless browser is available) with a manifest of every result file and its SHA-256
        and the audit trail's head, into records/, read-only. A later change to the job marks the record superseded (it is never altered).</p>
      <label>Title<input name="title" value="${e('Report of ' + j.name)}"></label>
      ${info && info.user ? (info.user.can_sign ? `<label><span><input type="checkbox" name="signer" value="${e(info.user.name)}"> sign as its author now (${e(info.user.name)})</span></label>
        <label>Your project password (to sign)<input type="password" name="password" autocomplete="current-password"></label>` : '')
        : `<label>Sign as author now (your name; empty: sign later)<input name="signer" autocomplete="name" value="${e(localStorage.getItem('celeris-audit-signer') || '')}"></label>
      ${info && info.password ? `<label>Dashboard password (to sign)<input type="password" name="password" autocomplete="current-password"></label>` : ''}`}
      <label><span><input type="checkbox" name="pdf" checked> also a PDF</span></label>`, async d => {
      const f = Object.fromEntries(new FormData($q('form', d)));
      const r = await api('/api/project/records/finalise', {jobs: [j.name], title: f.title, signer: f.signer || null, password: f.password || null, pdf: !!f.pdf});
      done && done(r);
    });
  }

  // ------------------------------------------------------------------ the job page's Audit trail tab
  // (dash.js renderPane: the tab beside All figures, Log, Settings, Files, Made from and References; tabCount fills its
  // number and checksum state)
  const CARDS = new Map();                         // project|job|status -> {t, d}: the last answer of /audit/job
  async function jobData(j) {
    // (the project in the key: after a project switch a job of the same name showed the other project's count for 15 s)
    const ck = (typeof PROJECT !== 'undefined' && PROJECT || '') + '|' + j.name + '|' + j.status, hit = CARDS.get(ck);     // (a running job's page is drawn again as it changes:
    if (hit && Date.now() - hit.t < 15000) return hit.d;         //  it asks at most every 15 s)
    const d = await api('/api/project/audit/job?job=' + encodeURIComponent(j.name));
    CARDS.set(ck, {t: Date.now(), d});
    while (CARDS.size > 20) CARDS.delete(CARDS.keys().next().value);
    return d;
  }
  const ST = {ok: 'verified', problems: 'problems', pending: 'pending', none: 'none'};
  async function tabCount(j) {
    const el = $q('#main .tabs button[data-t="audit"] .cnt');
    if (!el || !j || !j.name) return;
    let d;
    try { d = await jobData(j); } catch (x) { return; }
    if (!el.isConnected) return;
    const st = d.integrity.state;
    el.textContent = String(d.entries.length);
    if (st === 'problems') { el.textContent += ' · checksum problems'; el.classList.add('bad'); }
  }
  async function jobPane(j, pane) {
    style();
    if (!pane || !j || !j.name) return;
    pane.innerHTML = '<p class="muted">reading the audit trail…</p>';
    let d;
    try { d = await jobData(j); } catch (x) { pane.innerHTML = `<p class="muted">The audit trail could not be read: ${e(x.message || x)}</p>`; return; }
    if (!pane.isConnected || pane.dataset.tab !== 'audit') return;
    const st = d.integrity.state, live = d.records.filter(r => r.status !== 'superseded');
    const ended = ['finished', 'failed', 'cancelled'].includes(j.status);
    pane.innerHTML = `<div class="audcard">
      <div class="audhead"><p class="panelead">${d.entries.length} entr${d.entries.length === 1 ? 'y' : 'ies'} for this job · checksums <span class="audpill ${e(st)}">${e(ST[st] || st)}</span>
        · ${live.length ? live.map(r => `record R${r.id} <span class="audpill ${e(r.status)}">${e(r.status)}</span>`).join(', ') : d.records.length ? 'records superseded' : 'not finalised'}</p>
        <div class="acts">${ended ? '<button class="go" data-a="fin">Finalise report…</button>' : ''}<button data-a="all" class="quiet">Project audit trail</button></div></div>
      <div data-int></div><div data-recs></div>
      <div class="audwrap"><table class="audtbl"><colgroup><col class="c1"><col class="c2"><col class="c3"><col class="c5"><col></colgroup>
        <thead><tr><th>#</th><th>Time (UTC)</th><th>Action</th><th>Who</th><th>Details</th></tr></thead><tbody>
        ${d.entries.map(x => `<tr><td>${x.seq}</td><td>${e(x.utc.replace('T', ' ').slice(0, 19))}</td><td>${e(x.action)}</td><td>${actorText(x.actor)}</td><td class="d">${e(brief(x.details))}</td></tr>`).join('')}
        </tbody></table></div></div>`;
    integ($q('[data-int]', pane), j.name);
    if (d.records.length) recs($q('[data-recs]', pane), j.name);
    const fin = $q('[data-a=fin]', pane);
    if (fin) fin.onclick = () => finaliseDialog(j, () => { CARDS.clear(); jobPane(j, pane); tabCount(j); });
    $q('[data-a=all]', pane).onclick = () => { F.job = j.name; page(); };
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', menu); else menu();
  return {page, jobPane, tabCount, signDialog, finaliseDialog};
})();
