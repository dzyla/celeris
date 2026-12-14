// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The people of a project (users.py, access.py, users_api.py; docs/multi-user.md). Self-contained: Project > People…
// opens the page (users, roles, rights, add a user, reset a password, disable, the login settings, a list changed
// outside Celeris); the header shows who is logged in (Change my password…, Log out); dash.js calls
// CelerisPeople.jobPage(j) after drawing a job page (hides what the role cannot do; the edit lease of the job's
// editor: "being edited by X since hh:mm", Take over for owners) and CelerisPeople.refresh(root) from its load().
// A project without users: nothing changes on the pages, the People page offers to make the owner's account.
'use strict';
window.CelerisPeople = (() => {
  const e = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const $q = (s, el = document) => el.querySelector(s);
  const ALL = {read: true, edit: true, remove: true, manage: true, sign: true, dashboard: true};
  const STYLE = `
  .ppl .pplt { width: 100%; border-collapse: collapse; font-size: 13px; }
  .ppl .pplt th, .ppl .pplt td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: middle; }
  .ppl .pplt th { color: var(--ink2); font-weight: 600; }
  .ppl .pplt tr.off td { color: var(--ink2); }
  .ppl .pplt tr.off td.nm { text-decoration: line-through; }
  .ppl .pplwrap { overflow-x: auto; max-width: 100%; }
  .ppl form.ppladd { display: flex; flex-wrap: wrap; gap: 8px; align-items: end; margin: 8px 0; }
  .ppl form.ppladd label, .ppldlg label { display: flex; flex-direction: column; gap: 3px; font-size: 12.5px; color: var(--ink2); }
  .ppl form.ppladd label.chk, .ppldlg label.chk { flex-direction: row; align-items: center; gap: 6px; }
  .ppl .pplwarn { border: 1px solid var(--bad); border-radius: 8px; padding: 10px 12px; margin: 8px 0; }
  .ppl .pplnote { color: var(--ink2); font-size: 12.5px; max-width: 72ch; }
  .whochip { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; }
  .whochip summary { cursor: pointer; list-style: none; padding: 3px 9px; border: 1px solid var(--line); border-radius: 99px; white-space: nowrap; }
  .whochip summary::-webkit-details-marker { display: none; }
  .whochip .rl { color: var(--ink2); }
  .bytag { margin-left: 6px; font-size: 11px; color: var(--ink2); border: 1px solid var(--line); border-radius: 99px; padding: 0 6px; }
  .leaseban { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 8px 0; padding: 8px 12px;
    border: 1px solid var(--you, var(--data)); border-radius: 8px; background: var(--surface); font-size: 13px; }
  .ppldlg { position: fixed; inset: 0; background: rgba(0,0,0,.45); display: flex; align-items: center; justify-content: center; z-index: 60; padding: 16px; }
  .ppldlg form { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; width: min(440px, 100%);
    display: flex; flex-direction: column; gap: 9px; max-height: 92vh; overflow: auto; }
  .ppldlg .row { display: flex; gap: 8px; justify-content: flex-end; }
  .ppl .ro-note, .roview { color: var(--ink2); font-size: 12.5px; }
  @media (max-width: 760px) { .ppl .pplt th:nth-child(4), .ppl .pplt td:nth-child(4) { display: none; } }
  `;
  function style() { if (!document.getElementById('ppl-style')) document.head.insertAdjacentHTML('beforeend', `<style id="ppl-style">${STYLE}</style>`); }
  let info = {on: false, rights: ALL, me: null}, root = null, at = 0;

  const on = () => !!info.on;
  const can = p => !info.on || !!(info.rights || {})[p];
  const when = t => t ? new Date(t * 1000).toLocaleString([], {dateStyle: 'short', timeStyle: 'short'}) : 'never';
  const hhmm = t => new Date(t * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});

  async function refresh(r) {
    if (r === root && Date.now() - at < 60000) return;
    root = r; at = Date.now();
    try { info = await api('/api/project/whoami'); } catch (x) { info = {on: false, rights: ALL, me: null}; }
    apply();
  }

  // ------------------------------------------------------------------ the header, the menu, what the role cannot do
  function apply() {
    style();
    const b = document.body;
    b.classList.toggle('cel-users', on());
    b.classList.toggle('cel-ro', !can('edit'));
    b.dataset.role = on() && info.me ? info.me.role : '';
    const nj = $q('#newjob'); if (nj) nj.hidden = !can('edit');
    ['open', 'create', 'tutorials'].forEach(id => { const x = document.getElementById(id); if (x) x.hidden = !can('dashboard'); });
    menu();
    chip();
  }
  function menu() {
    const ml = $q('header.top .menu-list');
    if (!ml || document.getElementById('peoplebtn')) return;
    const m = document.createElement('button');
    m.id = 'peoplebtn';
    m.title = 'who works in this project: users, roles (owner, co-owner, editor, viewer), passwords; logins are off until the first user is added';
    m.textContent = 'People…';
    m.onclick = () => { const d = m.closest('details'); if (d) d.open = false; page(); };
    const after = document.getElementById('auditbtn') || document.getElementById('compute');
    if (after) after.after(m); else ml.appendChild(m);
  }
  function chip() {
    let c = document.getElementById('whochip');
    if (!on() || !info.me) { if (c) c.remove(); return; }
    if (!c) {
      c = document.createElement('details');
      c.id = 'whochip'; c.className = 'menu whochip';
      const nj = $q('#newjob'), hdr = $q('header.top');
      if (nj) nj.before(c); else if (hdr) hdr.appendChild(c);
    }
    c.innerHTML = `<summary title="logged in to this project">${e(info.me.name)} <span class="rl">${e(info.me.role_name)}</span></summary>
      <div class="menu-list"><button data-a="pw">Change my password…</button><button data-a="people">People…</button><button data-a="out">Log out</button></div>`;
    c.querySelectorAll('button').forEach(x => x.onclick = () => {
      c.open = false;
      if (x.dataset.a === 'out') { Promise.resolve(window.CelerisTomoVol && CelerisTomoVol.clear()).then(() => fetch('/logout' + (typeof PROJECT !== 'undefined' && PROJECT ? '?project=' + encodeURIComponent(PROJECT) : ''), {method: 'POST'})).finally(() => { location.href = '/login' + (typeof PROJECT !== 'undefined' && PROJECT ? '?project=' + encodeURIComponent(PROJECT) : ''); }); }
      else if (x.dataset.a === 'pw') passwordDialog(info.me, true);
      else page();
    });
  }

  // the job page: hide what this role cannot do (the server refuses it anyway), say who asked for it, the edit lease
  const LEASE_KIND = {ReviewPicks: 'review', FilamentPick: 'filaments', ManualPick: 'manualpick', Curate: 'curate',
    RefineModel: 'model', FitModel: 'model', ModelFromSequence: 'model', Structor: 'model', MotionCtf: 'miclimits', Pick: 'threshold',
    DeepPick: 'threshold', FilamentNet: 'threshold', TemplateMatch: 'threshold', MembraneSegment: 'threshold'};
  function jobPage(j, opts = {}) {
    if (!on()) return;
    const hide = id => { const x = document.getElementById(id); if (x) x.hidden = true; };
    if (!can('edit')) {
      ['stop', 'cancel', 'resume', 'follow', 'rerun', 'edit', 'editfil', 'revpk', 'nextslot', 'after', 'final', 'del',
        'savepreset', 'wfcopy', 'wfsave', 'wfdel'].forEach(hide);
      const acts = $q('#main .jhead .acts');
      if (acts && !$q('.roview', acts)) acts.insertAdjacentHTML('afterbegin', `<span class="roview" title="your role in this project">read only (${e(info.me.role_name)})</span>`);
    } else if (!can('remove')) {
      ['del', 'wfdel'].forEach(hide);
      if (opts.inPlace) ['rerun', 'edit'].forEach(id => { const x = document.getElementById(id); if (x) { x.disabled = true; x.title = 'runs it again in place (its last run goes to the Trash): an owner gives you the right to remove'; } });
    }
    const kind = LEASE_KIND[j.type];
    if (kind && can('edit')) watchLease(kind, j.name, $q('#main .jpage'));
  }

  // ------------------------------------------------------------------ edit leases (access.LEASES)
  let lease = null;                          // {kind, job, timer, mine}
  async function stopLease() {
    if (!lease) return;
    clearInterval(lease.timer);
    const l = lease; lease = null;
    if (l.mine) { try { await api('/api/project/lease', {kind: l.kind, job: l.job, op: 'release'}); } catch (x) { /* gone */ } }
  }
  async function watchLease(kind, job, host) {
    if (lease && lease.kind === kind && lease.job === job) return;
    await stopLease();
    const me = lease = {kind, job, mine: false, timer: null};
    const look = async () => {
      if (lease !== me) return;
      const pg = $q('#main .jpage');
      if (!pg || (typeof current !== 'undefined' && current !== job)) { stopLease(); return; }
      let d; try { d = await api(`/api/project/lease?kind=${encodeURIComponent(kind)}&job=${encodeURIComponent(job)}`); } catch (x) { return; }
      me.mine = !!(d.held && d.mine);
      if (me.mine) { try { await api('/api/project/lease', {kind, job, op: 'ping'}); } catch (x) { /* next look */ } }
      banner(pg, d, kind, job);
    };
    me.timer = setInterval(look, 20000);
    look();
  }
  function banner(pg, d, kind, job) {
    let b = $q('#leaseban', pg);
    if (!d.held || d.mine) { if (b) b.remove(); return; }
    if (!b) { b = document.createElement('div'); b.id = 'leaseban'; b.className = 'leaseban'; b.setAttribute('role', 'status'); const h = $q('.jhead', pg); if (h) h.after(b); else pg.prepend(b); }
    b.innerHTML = `<span><b>Being edited by ${e(d.name)}</b> since ${e(hhmm(d.since))}: read only for you until they close it (or two minutes after their page stops answering).</span>
      ${d.can_take_over ? '<button id="leasetake" class="quiet" title="you are an owner: their next change is refused; recorded in the audit trail">Take over</button>' : ''}`;
    const t = $q('#leasetake', b);
    if (t) t.onclick = async () => {
      if (!confirm(`Take over the editing of ${job} from ${d.name}? Their next change is refused; this is recorded in the audit trail.`)) return;
      try { await api('/api/project/lease', {kind, job, op: 'takeover'}); b.remove(); if (lease) lease.mine = true; } catch (x) { alert(x.message); }
    };
  }
  window.addEventListener('pagehide', () => {
    if (lease && lease.mine) {
      const headers = {'Content-Type': 'application/json', ...(typeof PROJECT !== 'undefined' && PROJECT ? {'X-Celeris-Project': encodeURIComponent(PROJECT)} : {})};
      try { fetch('/api/project/lease', {method: 'POST', keepalive: true, headers, body: JSON.stringify({kind: lease.kind, job: lease.job, op: 'release'})}); } catch (x) { /* closing */ }
    }
  });

  // ------------------------------------------------------------------ dialogs
  function dialog(html, onSubmit) {
    style();
    const d = document.createElement('div');
    d.className = 'ppldlg';
    d.innerHTML = `<form>${html}<div class="err" data-err></div><div class="row"><button type="button" data-x class="quiet">Cancel</button><button class="go" type="submit">OK</button></div></form>`;
    document.body.appendChild(d);
    const close = () => { d.remove(); window.removeEventListener('hashchange', close); };
    window.addEventListener('hashchange', close);
    $q('[data-x]', d).onclick = close;
    d.addEventListener('keydown', ev => { if (ev.key === 'Escape') close(); });
    $q('form', d).onsubmit = async ev => {
      ev.preventDefault();
      const btn = $q('button[type=submit]', d); btn.disabled = true;
      try { await onSubmit(Object.fromEntries(new FormData($q('form', d)))); close(); } catch (x) { $q('[data-err]', d).textContent = x.message; btn.disabled = false; }
    };
    const first = $q('input,select', d); if (first) first.focus();
  }
  function passwordDialog(u, own) {
    dialog(`<h3>${own ? 'Change your password' : 'Reset the password of ' + e(u.name)}</h3>
      ${own ? '<label>Current password<input type="password" name="old" autocomplete="current-password" required></label>' : ''}
      <label>New password (8 characters or more)<input type="password" name="password" autocomplete="new-password" minlength="8" required></label>
      <label>The same again<input type="password" name="password2" autocomplete="new-password" minlength="8" required></label>
      <p class="ro-note">${own ? 'Your other sessions end; this one goes on.' : 'Their sessions end; tell them the new password in person. The reset is recorded in the audit trail.'}</p>`,
    async f => { await api('/api/project/people/password', {id: u.id, ...f}); if (!own && $q('#pplbody')) draw(); });
  }

  // ------------------------------------------------------------------ the page
  async function page() {
    style();
    if (typeof current !== 'undefined') { current = null; if (typeof renderList === 'function') renderList(); }
    $q('#main').innerHTML = `<div class="head"><div class="title"><h1>People</h1>
        <div class="sub">Who works in this project and what each person may do. Jobs run as the OS account that serves the project;
        the audit trail names the person who asked for each change. <a href="/docs/multi-user" target="_blank" rel="noopener">How it works and what it protects</a></div></div><div></div><div class="acts"></div></div>
      <div class="pane form2 ppl" id="pplbody"><p class="muted">reading…</p></div>`;
    draw();
  }
  async function draw() {
    const el = $q('#pplbody'); if (!el) return;
    let d; try { d = await api('/api/project/people'); } catch (x) { el.innerHTML = `<p class="err">${e(x.message)}</p>`; return; }
    const mg = !!(d.me && d.me.rights.manage);
    if (!d.on) {
      el.innerHTML = `<p class="pplnote">This project has no users: anyone who can open this dashboard works in it, as today, and the audit trail names the OS account
        (and the name typed at a password login). Adding the first user - your own account, as the project's <b>owner</b> - switches logins on for this project:
        from then on everyone logs in with their own name and password, and you add the others here.</p>
        <form class="ppladd" id="ppladd"><label>Your name<input name="name" required autocomplete="name"></label>
          <label>Password (8 or more)<input type="password" name="password" minlength="8" required autocomplete="new-password"></label>
          <label>The same again<input type="password" name="password2" minlength="8" required autocomplete="new-password"></label>
          <button class="go">Make me the owner and switch logins on</button></form><div class="err" id="pplerr"></div>
        <p class="pplnote">This works from the machine that runs the dashboard (or through its ssh tunnel), or with the dashboard's password.
          The dashboard and the jobs of this project then run as the OS account <b>${e(d.os_account)}</b> only (another account takes over with <code>celeris handover</code>).</p>`;
      $q('#ppladd').onsubmit = async ev => {
        ev.preventDefault();
        const f = Object.fromEntries(new FormData(ev.target));
        try { await api('/api/project/people/add', {...f, role: 'owner'}); location.reload(); } catch (x) { $q('#pplerr').textContent = x.message; }
      };
      return;
    }
    const roleSel = u => mg ? `<select data-k="role" data-id="${e(u.id)}" aria-label="role of ${e(u.name)}">${d.roles.map(r => `<option value="${e(r.id)}" ${r.id === u.role ? 'selected' : ''}>${e(r.name)}</option>`).join('')}</select>` : e(u.role_name);
    const flag = (u, k, label) => {
      const owner = ['owner', 'co_owner'].includes(u.role);
      return mg && !owner && !(k === 'can_remove' && u.role === 'viewer') ? `<input type="checkbox" data-k="${k}" data-id="${e(u.id)}" ${u[k] ? 'checked' : ''} aria-label="${label} ${e(u.name)}">` : (u.rights[k === 'can_sign' ? 'sign' : 'remove'] ? '✓' : '');
    };
    el.innerHTML = `${d.mismatch ? `<div class="pplwarn" role="alert"><b>The user list was changed outside Celeris</b> (its SHA-256 is not the one the audit trail recorded last).
        Until an owner confirms it, only owners and co-owners log in. ${mg ? '<button id="pplconfirm" class="go">Confirm this list</button>' : ''}</div>` : ''}
      ${d.missing ? '<div class="pplwarn" role="alert"><b>The user list is missing.</b> Restore .celeris/users.json, or confirm on the command line (<code>celeris users PROJECT confirm</code>).</div>' : ''}
      <div class="pplwrap"><table class="pplt"><thead><tr><th>Name</th><th>Role</th><th>Can sign</th><th>Can remove</th><th>Last login</th><th></th></tr></thead><tbody>
      ${d.users.map(u => `<tr class="${u.disabled ? 'off' : ''}"><td class="nm">${e(u.name)}${d.me && u.id === d.me.id ? ' <span class="muted">(you)</span>' : ''}${u.needs_reset ? ' <span class="muted">(password to reset)</span>' : ''}</td>
        <td>${roleSel(u)}</td><td>${flag(u, 'can_sign', 'can sign')}</td><td>${flag(u, 'can_remove', 'can remove')}</td><td>${e(when(u.last_login))}${u.disabled ? ' · disabled' : ''}</td>
        <td>${mg ? `<button data-a="pw" data-id="${e(u.id)}" class="quiet">Reset password…</button> <button data-a="${u.disabled ? 'enable' : 'disable'}" data-id="${e(u.id)}" class="quiet">${u.disabled ? 'Enable' : 'Disable'}</button>` : ''}</td></tr>`).join('')}
      </tbody></table></div>
      ${mg ? `<h2 class="csh">Add a user</h2>
      <form class="ppladd" id="ppladd"><label>Name<input name="name" required></label>
        <label>Password (8 or more)<input type="password" name="password" minlength="8" required autocomplete="new-password"></label>
        <label>The same again<input type="password" name="password2" minlength="8" required autocomplete="new-password"></label>
        <label>Role<select name="role">${d.roles.map(r => `<option value="${e(r.id)}" ${r.id === 'editor' ? 'selected' : ''}>${e(r.name)}</option>`).join('')}</select></label>
        <label class="chk"><input type="checkbox" name="can_sign"> can sign</label><label class="chk"><input type="checkbox" name="can_remove"> can remove</label>
        <button class="go">Add user</button></form><div class="err" id="pplerr"></div>
      <h2 class="csh">Login settings</h2>
      <form class="ppladd" id="pplset"><label>End a session after (minutes without use; 0: never)<input name="session_timeout_min" type="number" min="0" step="5" value="${e(d.settings.session_timeout_min || 0)}"></label><button>Save</button></form>` : ''}
      <p class="pplnote"><b>Owner</b> and <b>co-owner</b>: everything, including people and removing jobs. <b>Editor</b>: make, run, stop and change jobs and edit
        masks, models, picks; removing (delete, Trash, clearing files, restart in place) only when an owner allows it. <b>Viewer</b>: reads everything, changes nothing.
        Signing a record needs the right to sign and the signer's own password. Disabled users keep their entry: the audit trail still names them.</p>
      <p class="pplnote">The project's dashboard and jobs run as the OS account <b>${e((d.service || {}).account || d.os_account)}</b>. These passwords guard the dashboard,
        not the files: whoever controls that account can change anything on disk; Celeris records such a change (the user list's SHA-256 is in the audit trail), it cannot prevent it.</p>`;
    el.querySelectorAll('select[data-k], input[type=checkbox][data-k]').forEach(x => x.onchange = async () => {
      const v = x.type === 'checkbox' ? x.checked : x.value;
      try { await api('/api/project/people/update', {id: x.dataset.id, [x.dataset.k]: v}); } catch (er) { alert(er.message); }
      draw(); refreshNow();
    });
    el.querySelectorAll('button[data-a]').forEach(b => b.onclick = async () => {
      const u = d.users.find(x => x.id === b.dataset.id);
      if (b.dataset.a === 'pw') return passwordDialog(u, d.me && u.id === d.me.id);
      if (b.dataset.a === 'disable' && !confirm(`Disable ${u.name}? Their sessions end and they cannot log in; their entry stays (the audit trail names them).`)) return;
      try { await api('/api/project/people/update', {id: u.id, disabled: b.dataset.a === 'disable'}); } catch (er) { alert(er.message); }
      draw();
    });
    const add = $q('#ppladd');
    if (add) add.onsubmit = async ev => {
      ev.preventDefault();
      const f = Object.fromEntries(new FormData(add));
      try { await api('/api/project/people/add', {...f, can_sign: !!f.can_sign, can_remove: !!f.can_remove}); draw(); } catch (x) { $q('#pplerr').textContent = x.message; }
    };
    const set = $q('#pplset');
    if (set) set.onsubmit = async ev => {
      ev.preventDefault();
      try { await api('/api/project/people/settings', {session_timeout_min: +new FormData(set).get('session_timeout_min') || 0}); draw(); } catch (x) { alert(x.message); }
    };
    const cf = $q('#pplconfirm');
    if (cf) cf.onclick = async () => {
      if (!confirm('Accept the user list as it is now? Recorded in the audit trail with its SHA-256.')) return;
      try { await api('/api/project/people/confirm', {}); draw(); } catch (x) { alert(x.message); }
    };
  }
  function refreshNow() { at = 0; refresh(root); }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => { style(); menu(); }); else { style(); menu(); }
  return {refresh, on, can, jobPage, page, watchLease, stopLease, info: () => info};
})();
