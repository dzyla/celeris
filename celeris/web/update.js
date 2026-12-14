// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A newer version (selfupdate.py, /api/project/update): the header shows the version this dashboard runs, and when origin has
// something newer a notice; a click opens the dialog: what is new, what an update does, what blocks it, Update and restart. The
// page follows the update through the restart and reloads itself. Dismissing is per viewer and per version (localStorage). Asks
// the server at load and every 10 minutes (the server's answer is its cached check), never with the page's polls.
// Project > Compute & storage has the card (web/compute.js calls CelerisUpdate.card). Stands alone: loaded before every other
// script and using none of them (its own fetch; a chip at the foot of the window when the page has no header), so a page whose
// other scripts fail still offers the update. Every POST sends X-Celeris-Update (selfupdate_api). A failed update (taken back
// before the restart, or put back by the guard after it: selfupdate notice "failed") is shown with the history and the rescue
// script's command (celeris/_rescue.py).
// Automatic updates (selfupdate.auto_tick, opt-in): the card's second switch; the header says once per viewer "Updated automatically
// to <commit> at <time>" after such a restart (localStorage AUTOSEEN), and when one waits too long or is refused.
// Updates asked for by scripts and agents (`celeris web update`, selfupdate.request_update; opt-in: the card's third switch,
// lanes.yaml local update_requests: this account's, so every dashboard of it): after one, the header says once per viewer "Updated to <commit> at <time> on request: <who>"
// (restart state requested_by: the login or OS account, the agent its environment names, the --reason).
// Restart dashboard (POST /api/project/update/restart, also `celeris web restart`): always offered (the dialog's footer, the
// card), the update's path without the pull. "Code changed on disk" (notice restart: the commit moved and / or the package's .py
// files changed - selfupdate.CodeWatch) offers it at once. A new process (its boot, GET /api/project/update/boot every
// BOOT_S while the tab is shown) reloads the page, so the page's scripts and the server's code are of one version (the
// scripts are served from disk: a page loaded before a restart would talk to a server whose code it does not know); with a
// dialog open or a field focused it waits for them (drafts.js keeps a form's draft across the reload).
(function () {
  'use strict';
  const q = s => document.querySelector(s);
  const E = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  // GET, or POST a JSON body (with X-Celeris-Update). A 401 is an error here, never a login redirect: the update routes
  // belong to the dashboard (its password or OS account), not to a project - a project user's page just has no card
  async function get(u, body) {
    const headers = {'Accept': 'application/json'};
    const opt = body === undefined ? {headers, cache: 'no-store'}
      : {method: 'POST', headers: {...headers, 'Content-Type': 'application/json', 'X-Celeris-Update': '1'}, body: JSON.stringify(body)};
    const r = await fetch(u, opt);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) { const e = new Error(d.detail || r.statusText); e.status = r.status; throw e; }
    return d;
  }
  const day = iso => { const d = new Date(iso); return isNaN(d) ? '' : d.toLocaleDateString(undefined, {year: 'numeric', month: 'short', day: 'numeric'}); };
  const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
  const DISMISS = 'celeris-update-dismiss', JUST = 'celeris-updated', AUTOSEEN = 'celeris-update-auto-seen';
  // a release's Download link: the server's link only when it is a GitHub page, else the releases page
  const RELEASES = 'https://github.com/dzyla/celeris/releases';
  const releaseLink = n => (n && typeof n.link === 'string' && n.link.startsWith('https://github.com/')) ? n.link : RELEASES;
  let U = null, firstCommit = null, firstBoot = null, newBoot = null, dlg = null, following = false, cardEl = null, autoNote = null;
  const BOOT_S = 15000;
  const hm = t => new Date(t * 1000).toLocaleString(undefined, {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'});
  // who asked for an update (restart state requested_by), in words: "ana (Claude Code, model ...): scheduled maintenance"
  function whoAsked(by) {
    if (!by) return '';
    const ag = by.agent || {}, bits = [ag.model ? `model ${ag.model}` : ''].filter(Boolean);
    const who = (by.name || by.os_user || 'someone') + (ag.name || ag.model ? ` (${[ag.name || 'an agent', ...bits].join(', ')})` : '');
    return who + (by.reason ? `: ${by.reason}` : '');
  }
  // after an automatic update's restart, or one asked for by a script or an agent: the header says so once per viewer (shown
  // until clicked on the page that first saw it)
  function autoUpdated() {
    const r = U && U.restarted;
    if (autoNote || !r || !r.to_commit || r.kind === 'restart' || !(r.auto || r.requested_by)) return autoNote;
    const key = `${r.to_commit}@${r.at}`;
    try { if (localStorage.getItem(AUTOSEEN) === key) return null; localStorage.setItem(AUTOSEEN, key); } catch (e) { return null; }
    autoNote = r.auto ? `Updated automatically to ${String(r.to_commit).slice(0, 7)} at ${hm(r.at)}`
      : `Updated to ${String(r.to_commit).slice(0, 7)} at ${hm(r.at)} on request: ${whoAsked(r.requested_by)}`;
    return autoNote;
  }

  const isDismissed = n => { try { return !!n && n.kind !== 'paused' && localStorage.getItem(DISMISS) === n.key; } catch (e) { return false; } };
  function dismiss(n) { try { localStorage.setItem(DISMISS, n.key); } catch (e) {} draw(); }

  // ---------------------------------------------------------------- the header
  function chip() {
    let b = q('#updhd');
    if (b) return b;
    if (!document.body) return null;
    const proj = q('.top .proj');
    b = document.createElement('button');
    b.id = 'updhd'; b.type = 'button'; b.className = 'updhd';
    b.onclick = () => { if (newBoot || (U && U.version.commit !== firstCommit)) return location.reload(); autoNote = null; openDialog(); };
    if (proj) proj.append(b); else { b.dataset.float = '1'; document.body.append(b); }    // (no header: at the foot of the window)
    return b;
  }
  function notes(n) {
    if (!n) return '';
    if (n.kind === 'paused') return 'New jobs paused: the update failed';
    if (n.kind === 'failed' && n.what === 'restart') return n.result === 'put_back' || n.result === 'did_not_start'
      ? 'The last restart did not come up' : 'The last restart was not made';
    if (n.kind === 'failed') return n.result === 'put_back' || n.result === 'did_not_start'
      ? `The update to ${String(n.to).slice(0, 7)} did not start: put back` : `The update to ${String(n.to).slice(0, 7)} was taken back`;
    if (n.kind === 'restart') return n.commit_moved ? 'Restart to use the new version' : 'Code changed on disk: restart';
    if (n.kind === 'auto_wait') return `Automatic update waiting since ${hm(n.since)}`;
    if (n.kind === 'auto_refused') return 'Automatic update refused';
    if (n.kind === 'auto_broken') return `Automatic update failed for ${String(n.target).slice(0, 7)}`;
    if (n.kind === 'differs') return 'origin has another version';
    if (n.kind === 'release') return `Celeris ${n.version} is available`;
    return `Update available: ${plural(n.behind, 'new commit')}`;
  }
  // what changed on disk against what this dashboard runs (notice restart), in words
  function codeWords(n) {
    if (!n || n.kind !== 'restart') return '';
    const bits = [];
    if (n.commit_moved) bits.push(`commit ${String(U.version.commit || '').slice(0, 7)} → ${String(n.head || '').slice(0, 7)}`);
    if (n.n_files) bits.push(plural(n.n_files, 'file') + (n.n_loaded ? `, ${n.n_loaded} of them loaded by this dashboard` : '') + ': '
      + (n.files || []).join(', ') + (n.n_files > (n.files || []).length ? ', ...' : ''));
    return `Celeris's code changed on disk (${bits.join('; ')}) - Restart to run it.`;
  }
  function draw() {
    const b = chip();
    if (!b || !U) return;
    const n = U.notice, moved = !!newBoot || U.version.commit !== firstCommit, auto = autoUpdated(), fl = b.dataset.float ? ' float' : '';
    if (auto && !moved) {
      b.className = 'updhd on'; b.textContent = auto;
      b.title = U.restarted && U.restarted.auto
        ? `This dashboard updated itself (automatic updates are on: Project > Compute & storage). It runs ${U.version.label}.`
        : `A script or an agent updated this dashboard with celeris web update (allowed for your account's dashboards under Project > Compute & storage). It runs ${U.version.label}.`;
    } else if (moved) {               // restarted (another tab, celeris web restart, an update): this page's scripts are old
      const lab = newBoot ? newBoot.label : U.version.label;
      b.className = 'updhd on'; b.textContent = 'Dashboard restarted: reload';
      b.title = `The dashboard restarted and now runs ${lab}. Reload this page (it reloads by itself once no dialog is open and no field is being typed in).`;
    } else if (n && !isDismissed(n)) {
      b.className = n.kind === 'failed' || n.kind === 'paused' ? 'updhd bad' : 'updhd on'; b.textContent = notes(n);
      b.title = n.kind === 'paused' || n.kind === 'failed' || n.kind.startsWith('auto_') ? `${n.text} Click for details.`
        : n.kind === 'restart' ? `${codeWords(n)} You run ${U.version.label}. Click for details.`
        : (n.newest ? `Newest: ${n.newest.subject} (${day(n.newest.date)}). ` : '') + `You run ${U.version.label}. Click for details.`;
    } else {
      b.className = 'updhd'; b.textContent = U.version.label;
      b.title = 'The version this dashboard runs: click for updates';
    }
    b.className += fl;
    if (dlg && dlg.open && !following) drawDialog();
    if (cardEl && cardEl.isConnected) drawCard();
    drawCredit();
  }
  // the rail's credit line: the commit this dashboard runs (linked to it on GitHub) and Report an issue with it filled in
  function drawCredit() {
    const v = U && U.version, a = document.getElementById('railver'), r = document.getElementById('railissue');
    if (!v) return;
    if (a) {
      a.textContent = v.label || 'version unknown';
      if (v.commit) a.href = 'https://github.com/dzyla/celeris/commit/' + encodeURIComponent(v.commit);
    }
    if (r) {
      const body = ['**What happened**', '', '', '**What I expected**', '', '', '**Steps / job type**', '', '',
        '---', `Celeris ${v.commit || v.package || 'unknown'}${v.date ? ' (' + v.date.slice(0, 10) + ')' : ''}`,
        `Browser: ${navigator.userAgent}`].join('\n');
      r.href = 'https://github.com/dzyla/celeris/issues/new?body=' + encodeURIComponent(body);
    }
  }
  async function refresh() {
    try {
      U = await get('/api/project/update');
      if (firstCommit === null) firstCommit = U.version.commit;
      if (firstBoot === null) firstBoot = U.boot;
      else if (U.boot !== firstBoot) newProcess(U.boot, U.version.label);
      draw();
    } catch (e) { /* the header stays as it was */ }
  }

  // ---------------------------------------------------------------- a new dashboard process: reload this page
  // (not while a dialog is open or a field has the focus: then the chip says so, and it is tried again every 5 s)
  function safeToReload() {
    if (document.querySelector('dialog[open]')) return false;
    const a = document.activeElement;
    return !(a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)));
  }
  function newProcess(boot, label) {
    if (following || newBoot) return;
    newBoot = {boot, label};
    try { sessionStorage.setItem(JUST, JSON.stringify({kind: 'restart', to: label, at: boot})); } catch (e) {}
    try { draw(); } catch (e) { /* the reload matters, not the chip */ }
    const tryReload = () => { if (safeToReload()) location.reload(); else setTimeout(tryReload, 5000); };
    tryReload();
  }
  async function bootCheck() {
    if (firstBoot === null || following || newBoot || document.hidden) return;
    try {
      const r = await fetch('/api/project/update/boot', {headers: {'Accept': 'application/json'}, cache: 'no-store'});
      if (!r.ok) return;
      const b = await r.json();
      if (b.boot !== firstBoot) newProcess(b.boot, b.label);
    } catch (e) { /* down for a moment (restarting): the next look */ }
  }
  // the page knows its process: a reload by itself after a restart (BOOT_S, and when the tab is shown again)

  // ---------------------------------------------------------------- the dialog
  function makeDialog() {
    dlg = document.createElement('dialog');
    dlg.className = 'pdlg upddlg'; dlg.id = 'upddlg'; dlg.setAttribute('aria-labelledby', 'upddlgt');
    dlg.innerHTML = `<div class="pdh"><h2 id="upddlgt">Celeris version</h2><button class="quiet" id="upddlgx" aria-label="close">✕</button></div>
      <div class="pdb" id="upddlgb"></div><div class="pdf" id="upddlgf"></div>`;
    document.body.append(dlg);
    q('#upddlgx').onclick = () => dlg.close();
  }
  async function openDialog() {
    if (!dlg) makeDialog();
    if (!dlg.open) dlg.showModal();
    if (following) return;
    q('#upddlgb').innerHTML = '<p class="muted">Looking at the checkout…</p>';
    q('#upddlgf').innerHTML = '';
    try { U = await get('/api/project/update?detail=1'); } catch (e) { q('#upddlgb').innerHTML = `<p class="err">${E(e.message)}</p>`; return; }
    drawDialog();
  }
  function resultWords(u) {
    const r = u.result, br = u.install.branch || '';
    if (u.policy && u.policy.level === 'off') return 'Not checked: updates are managed by your administrator.';
    if (!r) return u.check.on ? 'Not checked yet.' : 'The automatic check is off.';
    // a release install, a wheel or the container image: the newest release on GitHub is asked, not a git origin
    const byRelease = !!u.install.releases;
    if (byRelease && r.state === 'up_to_date') return 'Up to date: no newer release on GitHub.';
    if (byRelease && r.state === 'offline') return `Could not reach GitHub to ask for the newest release. <span class="muted">${E(r.error)}</span>`;
    if (byRelease && r.state === 'no_access') return `GitHub did not answer the question for the newest release. <span class="muted">${E(r.error)}</span>`;
    return {
      up_to_date: `Up to date with origin/${E(br)}.`,
      behind: `origin/${E(br)} has ${plural(r.behind, 'new commit')}.`,
      ahead: `This branch has ${plural(r.ahead, 'local commit')} not on origin, and nothing new to take.`,
      diverged: `This branch and origin/${E(br)} have diverged: ${plural(r.ahead, 'local commit')}, ${plural(r.behind, 'commit')} on origin.`,
      differs: `origin has another commit than this one. ${r.error ? E(r.error) : 'This account cannot look closer.'}`,
      no_branch: `origin has no branch ${E(br)}.`,
      no_origin: 'This checkout has no remote called origin.',
      detached: 'The checkout is not on a branch (detached head), so there is nothing to compare.',
      offline: `Could not reach origin. <span class="muted">${E(r.error)}</span>`,
      no_access: `Cannot check: origin needs credentials this account does not have. <span class="muted">${E(r.error)}</span>`,
      release_available: `Celeris ${E(r.version)} is available (the newest release on GitHub).`,
      no_git: 'There is no git origin to ask for this install.',
      policy: 'Not checked: updates are managed by your administrator.',
    }[r.state] || E(r.state);
  }
  // the automatic update's state, in words ('' when off)
  function autoWords(u) {
    const a = u.auto;
    if (u.install.container || !a || !a.on) return '';
    const t = a.target ? `<code>${E(String(a.target).slice(0, 7))}</code>` : '';
    const every = a.every_s >= 3600 ? plural(Math.round(a.every_s / 360) / 10, 'hour') : plural(Math.round(a.every_s / 60), 'minute');
    const busy = (a.busy_now || a.reasons || []).map(E).join('; ');
    const w = {
      idle: 'Nothing to update.',
      waiting: `Waiting to update to ${t} until the dashboard is idle (since ${hm(a.since)})${busy ? `: ${busy}` : ''}.`,
      refused: `Not updating to ${t}: ${E(a.text)}`,
      broken: `Not updating to ${t} again: ${E(a.text)}`,
      failed: `The last try to update to ${t} failed; it is tried again at the next look. ${E(a.text)}`,
      applying: `Updating to ${t}.`,
    }[a.state] || '';
    return `<b>Automatic updates are on</b> <span class="muted">(origin asked every ${every}; jobs never interrupted)</span>. ${w}`;
  }
  const INSTALL = {editable: 'a git checkout, installed with pip install -e', pythonpath: 'a git checkout, on PYTHONPATH or the working folder'};
  function drawDialog() {
    const u = U, r = u.result || {}, n = u.notice, inst = u.install;
    const where = inst.kind === 'checkout' ? `${E(INSTALL[inst.how] || 'a git checkout')}${inst.branch ? `, branch <b>${E(inst.branch)}</b>` : ''}`
      : inst.container ? 'the Celeris container image' : inst.kind === 'wheel' ? 'a pip package' : inst.how === 'release' ? 'a release install' : 'a copy of the code without git history';
    const list = (r.commits || []).map(c => `<li><code>${E(c.commit.slice(0, 7))}</code> <span class="muted">${E(day(c.date))}</span> ${E(c.subject)}</li>`).join('');
    const checked = r.checked_at ? `Checked ${E(new Date(r.checked_at * 1000).toLocaleString())}.` : '';
    const stop = [...(u.refusals || []), ...(u.blocks || [])];
    const canRestart = !u.no_restart && !(u.blocks || []).length;
    const restartNow = !!(n && n.kind === 'restart') && canRestart;          // (no pull: the Restart, whatever the install)
    const can = !restartNow && !u.no_button && !stop.length && n && n.kind !== 'differs' && n.kind !== 'release' && n.kind !== 'restart'
      && (n.kind !== 'failed' || r.state === 'behind');
    const hist = (u.history || []).slice().reverse().map(e => `<li>${E(e.at ? new Date(e.at * 1000).toLocaleString() : '')} <code>${E(String(e.from || '?').slice(0, 7))}</code> → <code>${E(String(e.to || '?').slice(0, 7))}</code> ${E(e.result || '')} <span class="muted">(${E(e.by || '')})</span></li>`).join('');
    const steps = [];
    if (r.state === 'behind') steps.push(`<code>git pull --ff-only origin ${E(inst.branch)}</code> in <code>${E(inst.root)}</code>. If that fails, nothing has changed and you see git's message.`);
    steps.push('<code>pip install</code> in this environment, only if the dependencies in pyproject.toml changed.');
    steps.push('A separate process builds and serves the new dashboard on a free local port and opens its pages; if that fails, the checkout is put back and the dashboard stays as it is.');
    steps.push('The dashboard restarts with the same command, settings and port; this page follows and reloads by itself. A guard watches the restart: if the dashboard does not answer within two minutes, it puts the checkout back and starts the old version again.');
    const pol = u.policy || {}, managed = !!pol.managed;
    q('#upddlgb').innerHTML = `
      ${managed ? `<p class="updstop"><b>Updates are managed by your administrator.</b> ${E(pol.text || '')}</p>` : ''}
      <p>This dashboard runs <b>${E(u.version.label)}</b>${u.version.package ? ` <span class="muted">(package ${E(u.version.package)})</span>` : ''}: ${where}, in <code>${E(inst.root)}</code>.
        <span class="muted">${u.restarted && u.restarted.kind === 'restart' ? 'Restarted' : u.restarted && u.restarted.to_commit ? 'Updated and restarted' : 'Started'} at ${E(hm(u.boot))}${u.pid ? ` (process ${E(u.pid)})` : ''}${u.restarted && u.restarted.kind !== 'restart' && u.restarted.requested_by ? ` on request: ${E(whoAsked(u.restarted.requested_by))}` : ''}.</span></p>
      ${u.paused ? `<div class="updbad"><b>New jobs are not started.</b> ${E(u.paused)}</div>` : ''}
      ${n && n.kind === 'failed' ? `<div class="updbad"><b>${E(notes(n))}${n.back ? ` to <code>${E(String(n.back).slice(0, 7))}</code>` : ''}.</b><pre class="updlog">${E(n.text)}</pre></div>` : ''}
      ${autoWords(u) ? `<p>${autoWords(u)}</p>` : ''}
      ${u.progress && u.progress.phase === 'failed' ? `<div class="updbad"><b>The last update did not finish.</b><pre class="updlog">${E(u.progress.error)}</pre></div>` : ''}
      ${n && n.kind === 'restart' ? `<p><b>${E(codeWords(n))}</b> ${n.commit_moved ? 'Someone pulled or checked out a commit' : 'Files of the package were edited or replaced'} since this dashboard started; until it restarts, it runs its old code while pages and new jobs read the new files.${(u.code && u.code.files || []).length > (n.files || []).length ? ` <span class="muted">All: ${E(u.code.files.join(', '))}</span>` : ''}</p>` : ''}
      <p>${resultWords(u)} <span class="muted">${checked}</span></p>
      ${r.newest ? `<p>Newest: <b>${E(r.newest.subject)}</b> <span class="muted">${E(day(r.newest.date))}</span></p>` : ''}
      ${r.torch_note ? `<p>${E(r.torch_note)}</p>` : ''}
      ${list ? `<details class="updnew" open><summary>What is new${r.behind > (r.commits || []).length ? ` (latest ${(r.commits || []).length})` : ''}</summary><ul>${list}</ul></details>` : ''}
      ${n && n.kind === 'release' ? `<p><a href="${E(releaseLink(n))}" target="_blank" rel="noopener">${inst.container ? 'Release notes' : 'Download'}</a> <span class="muted">· ${inst.kind === 'wheel' ? 'see below' : 'unpack it and run install'}</span></p>` : ''}
      ${r.link && r.state !== 'release_available' ? `<p><a href="${E(r.link)}" target="_blank" rel="noopener">All the changes on GitHub</a></p>` : ''}
      ${u.by_hand ? `<p>${E(u.by_hand)}</p>` : u.no_button && !managed ? `<p class="updstop">${E(u.no_button)}</p>` : ''}
      ${stop.length ? `<div class="updbad"><b>${u.refusals && u.refusals.length ? 'Not updating:' : 'Not now:'}</b><ul>${stop.map(x => `<li>${E(x)}</li>`).join('')}</ul></div>` : ''}
      ${restartNow ? `<h3 class="updh">What Restart does</h3><ol class="updsteps">${RESTART_STEPS.map(s => `<li>${s}</li>`).join('')}</ol>
        ${(u.notes || []).length ? `<ul class="updnotes">${u.notes.map(x => `<li>${E(x)}</li>`).join('')}</ul>` : ''}` : ''}
      ${u.no_restart ? `<p class="muted">${E(u.no_restart)}</p>` : ''}
      ${can ? `<h3 class="updh">What Update and restart does</h3><ol class="updsteps">${steps.map(s => `<li>${s}</li>`).join('')}</ol>
        ${(u.notes || []).length ? `<ul class="updnotes">${u.notes.map(x => `<li>${E(x)}</li>`).join('')}</ul>` : ''}
        <p class="muted">This runs the code on <code>${E(u.origin)}</code>, as any update does: only what that repository holds.</p>` : ''}
      ${hist ? `<details class="updnew"><summary>Update history of this checkout</summary><ul class="updhist">${hist}</ul></details>` : ''}
      ${u.rescue ? `<p class="muted">If the dashboard does not start at all after an update: <code>python ${E(u.rescue)}</code> shows the history and puts the checkout back (standard library only).</p>` : ''}`;
    const foot = q('#upddlgf');
    foot.innerHTML = `<span class="muted" id="updmsg"></span>
      <button id="updcheck" ${pol.level === 'off' ? 'disabled title="updates are managed by your administrator"' : ''}>Check now</button>
      ${n && n.kind !== 'paused' && !isDismissed(n) ? '<button id="upddis" title="until a newer version, in this browser">Not this version</button>' : ''}
      ${canRestart && !restartNow ? '<button id="updrestart" title="the same command, port and project, on the code on disk; jobs go on">Restart dashboard</button>' : ''}
      ${restartNow ? '<button class="go" id="updgo">Restart</button>'
        : can ? `<button class="go" id="updgo">${r.state === 'behind' ? 'Update and restart' : n.kind === 'paused' && !u.restart_needed ? 'Check the code again' : 'Restart'}</button>` : ''}`;
    q('#updcheck').onclick = checkNow;
    const dis = q('#upddis');
    if (dis) dis.onclick = () => { dismiss(n); dlg.close(); };
    const go = q('#updgo');
    if (go) go.onclick = restartNow ? () => start('restart') : () => start('update');
    const rs = q('#updrestart');
    if (rs) rs.onclick = confirmRestart;
  }
  const RESTART_STEPS = [
    'New jobs wait while the queue finishes its pass; running jobs carry on in their own processes.',
    'A separate process loads the code on disk, builds and serves the dashboard on a free local port and opens its pages; if that fails, nothing restarts and you see why.',
    'Requests that change something finish; then the dashboard restarts with the same command, settings, port and project (same process: a terminal or service that started it keeps it), on the code on disk.',
    'A guard watches the restart (a checkout of this account): if the dashboard does not answer within two minutes, it starts it again.',
    'Open pages reload by themselves and say when it restarted and what it runs.'];
  // Restart dashboard when nothing asks for it: what it does, then Restart now
  async function confirmRestart() {
    if (following) return;                       // (an update or restart is being followed already)
    if (!dlg) makeDialog();
    if (!dlg.open) dlg.showModal();
    q('#upddlgb').innerHTML = '<p class="muted">Looking at what runs…</p>';
    q('#upddlgf').innerHTML = '';
    try { U = await get('/api/project/update?detail=1'); } catch (e) { q('#upddlgb').innerHTML = `<p class="err">${E(e.message)}</p>`; return; }
    const u = U, n = u.notice;
    q('#upddlgb').innerHTML = `<p>Restart the dashboard (it runs <b>${E(u.version.label)}</b>, started at ${E(hm(u.boot))}) on the code on disk${u.restart_needed ? '' : ', which is the code it runs'}.</p>
      ${n && n.kind === 'restart' ? `<p>${E(codeWords(n))}</p>` : ''}
      <ol class="updsteps">${RESTART_STEPS.map(s => `<li>${s}</li>`).join('')}</ol>
      ${(u.notes || []).length ? `<ul class="updnotes">${u.notes.map(x => `<li>${E(x)}</li>`).join('')}</ul>` : ''}
      ${(u.blocks || []).length ? `<div class="updbad"><b>Not now:</b><ul>${u.blocks.map(x => `<li>${E(x)}</li>`).join('')}</ul></div>` : ''}
      ${u.no_restart ? `<p class="updstop">${E(u.no_restart)}</p>` : ''}`;
    const ok = !u.no_restart && !(u.blocks || []).length;
    q('#upddlgf').innerHTML = `<button id="updback">Back</button>${ok ? '<button class="go" id="updgo">Restart now</button>' : ''}`;
    q('#updback').onclick = openDialog;
    if (ok) q('#updgo').onclick = () => start('restart');
  }
  async function checkNow() {
    const m = q('#updmsg'), b = q('#updcheck');
    if (b) b.disabled = true;
    if (m) m.textContent = 'Asking origin…';
    try {
      await get('/api/project/update/check', {});
      U = await get('/api/project/update?detail=1');
      draw();
      if (cardEl && cardEl.isConnected) drawCard();
    } catch (e) { if (m) m.textContent = e.message; }
    if (b) b.disabled = false;
  }

  // ---------------------------------------------------------------- following an update through the restart
  const PHASES = [['waiting', 'Letting the queue finish its pass'], ['checking', 'Asking origin'], ['pulling', 'Pulling'], ['installing', 'Installing dependencies'],
                  ['verifying', 'Checking that the new code loads'], ['rollback', 'Putting the checkout back'], ['restarting', 'Restarting the dashboard'],
                  ['back', 'Waiting for the dashboard to come back']];
  const RESTART_PHASES = [['waiting', 'Letting the queue finish its pass'], ['installing', 'Installing dependencies'],
                          ['verifying', 'Checking that the code on disk loads'], ['rollback', 'Putting the checkout back'],
                          ['restarting', 'Restarting the dashboard'], ['back', 'Waiting for the dashboard to come back']];
  let phases = PHASES;
  function drawProgress(phase, log) {
    const list = phases.filter(p => phases === PHASES || (p[0] !== 'installing' && p[0] !== 'rollback') || p[0] === phase);
    const at = list.findIndex(p => p[0] === phase);
    q('#upddlgb').innerHTML = `<ol class="updphases">${list.map((p, i) => `<li class="${i < at ? 'done' : i === at ? 'now' : ''}">${E(p[1])}</li>`).join('')}</ol>
      ${log && log.length ? `<pre class="updlog">${E(log.join('\n'))}</pre>` : ''}`;
    q('#upddlgf').innerHTML = '<span class="muted">This takes up to a minute. Running jobs carry on.</span>';
  }
  async function poll(url) {
    const r = await fetch(url, {cache: 'no-store'});
    if (r.status === 401) return {login: true};
    if (!r.ok) throw new Error(r.statusText);
    return r.json();
  }
  async function start(kind) {
    const boot = U.boot, from = U.version;
    following = kind || 'update';
    phases = following === 'restart' ? RESTART_PHASES : PHASES;
    q('#upddlgx').hidden = true;
    dlg.addEventListener('cancel', blockEsc);
    drawProgress('waiting');
    try {
      const headers = {'Content-Type': 'application/json', 'X-Celeris-Update': '1'};
      const r = await fetch(following === 'restart' ? '/api/project/update/restart' : '/api/project/update/run',
                            {method: 'POST', headers, body: JSON.stringify({confirm: true})});
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    } catch (e) { return failed(e.message); }
    let log = [], t0 = Date.now(), slow = false;
    const tick = async () => {
      let d = null;
      try { d = await poll('/api/project/update'); } catch (e) { /* down: it is restarting */ }
      if (d && d.login) { location.href = '/login?next=/project'; return; }
      if (d && d.boot !== boot) {
        // Both the unverified build and a rollback can answer with a new boot.
        const verdict = d.restart_entry;
        const restored = d.restarted?.recovered || ['put_back', 'rolled_back'].includes(verdict?.result);
        if (restored || ['did_not_start', 'not_restarted', 'rollback_failed'].includes(verdict?.result)) {
          const hint = 'See the restart details in Compute & storage before trying again.';
          return failed(verdict?.words || (restored ? 'The previous build was restored. ' + hint : hint));
        }
        if (!verdict || verdict.result === 'started') { done(from, d); return; }
        drawProgress('back', log);
        if (Date.now() - t0 > 180000) return failed('Check the restart result in Compute & storage before trying again.');
        setTimeout(tick, 1000);
        return;
      }
      if (d) {
        const p = d.progress;
        log = p.log || log;
        if (p.phase === 'failed') { failed(p.error); return; }
        if (p.phase === 'resumed') { resumed(p.log); return; }
        if (p.phase === 'idle' || p.phase === 'starting') drawProgress('waiting', log);
        else drawProgress(p.phase, log);
      } else {
        drawProgress('back', log);
        if (Date.now() - t0 > 180000 && !slow) {
          slow = true;
        }
        if (slow) q('#upddlgf').innerHTML = '<span class="err">The dashboard has not come back after 3 minutes. Look at the terminal it was started from; jobs are not affected.</span>';
      }
      setTimeout(tick, 1000);
    };
    tick();
  }
  const blockEsc = e => e.preventDefault();
  function unfollow() {
    following = false;
    dlg.removeEventListener('cancel', blockEsc);
    q('#upddlgx').hidden = false;
  }
  async function failed(text) {
    unfollow();
    try { U = await get('/api/project/update?detail=1'); draw(); } catch (e) {}
    q('#upddlgb').innerHTML = `<div class="updbad"><b>The ${phases === RESTART_PHASES ? 'restart' : 'update'} did not finish. The dashboard is still running.</b><pre class="updlog">${E(text)}</pre></div>`;
    q('#upddlgf').innerHTML = '<button id="upddone">Close</button>';
    q('#upddone').onclick = () => dlg.close();
  }
  async function resumed(log) {                  // paused after a failed update; the code on disk loads again
    unfollow();
    try { U = await get('/api/project/update?detail=1'); draw(); } catch (e) {}
    q('#upddlgb').innerHTML = `<p><b>New jobs start again.</b></p>${log && log.length ? `<pre class="updlog">${E(log.join('\n'))}</pre>` : ''}`;
    q('#upddlgf').innerHTML = '<button id="upddone">Close</button>';
    q('#upddone').onclick = () => dlg.close();
  }
  function done(from, d) {
    const re = phases === RESTART_PHASES;
    q('#upddlgb').innerHTML = re ? `<p><b>Restarted.</b> It runs <b>${E(d.version.label)}</b>. Reloading the page…</p>`
      : `<p><b>Updated.</b> ${E(from.label)} → <b>${E(d.version.label)}</b>. Reloading the page…</p>`;
    q('#upddlgf').innerHTML = '';
    try { sessionStorage.setItem(JUST, JSON.stringify({kind: re ? 'restart' : 'update', from: from.label, to: d.version.label, at: d.boot})); } catch (e) {}
    setTimeout(() => location.reload(), 900);
  }
  function justUpdated() {                       // after the page's own update / restart and reload, or one seen from here (newProcess)
    let j = null;
    try { j = JSON.parse(sessionStorage.getItem(JUST) || 'null'); sessionStorage.removeItem(JUST); } catch (e) {}
    if (!j) return;
    const t = document.createElement('div');
    t.className = 'updtoast'; t.setAttribute('role', 'status');
    t.innerHTML = `<span>${j.kind === 'restart' ? `Dashboard restarted${j.at ? ` at ${E(hm(j.at))}` : ''}, running <b>${E(j.to)}</b>`
      : `Updated: ${E(j.from)} → <b>${E(j.to)}</b>`}</span><button class="quiet" aria-label="close">✕</button>`;
    t.querySelector('button').onclick = () => t.remove();
    document.body.append(t);
    setTimeout(() => t.remove(), 20000);
  }

  // ---------------------------------------------------------------- Project > Compute & storage
  function drawCard() {
    const pol = (U && U.policy) || {}, managed = !!pol.managed;
    const u = U, container = u.install.container, off = ['env', 'policy', 'admin'].includes(u.check.off_by);
    const aoff = managed || !u.auto || u.auto.by === 'env' || u.auto.by === 'admin' || !u.auto.settable;
    const rq = u.requests || {}, roff = managed || rq.by === 'env' || rq.by === 'admin' || (!rq.settable && !rq.on);
    const ADMIN = '<p class="help cshelp">Set by the administrator for every account (Compute &amp; storage, Administrator\'s configuration).</p>';
    cardEl.innerHTML = `${managed ? `<p class="updstop"><b>Updates are managed by your administrator.</b> ${E(pol.text || '')}</p>` : ''}<table class="kv"><tr><td>This dashboard runs</td><td>${E(u.version.label)}</td></tr>
        <tr><td>Installed as</td><td>${container ? 'the Celeris container image' : E(INSTALL[u.install.how] || (u.install.kind === 'wheel' ? 'a pip package' : 'a copy without git history'))}</td></tr>
        <tr><td>Newest</td><td>${resultWords(u)}</td></tr></table>
      <p class="frun" style="margin-top:8px"><label><input type="checkbox" id="updauto" ${u.check.on ? 'checked' : ''} ${off ? 'disabled' : ''}> Look for a new version every 6 hours</label></p>
      ${u.check.off_by === 'admin' ? ADMIN : u.check.off_by === 'policy' ? '<p class="help cshelp">The administrator\'s policy turns the check off: Celeris does not contact the update source.</p>'
        : off ? '<p class="help cshelp"><code>CELERIS_UPDATE_CHECK</code> in the dashboard\'s environment decides this.</p>'
        : container ? '<p class="help cshelp">Checks GitHub for a newer release.</p>' : '<p class="help cshelp">Only asks this checkout\'s git origin, for your account on this machine.</p>'}
      ${container ? `<p class="help cshelp">${E(u.by_hand)}</p>` : `<p class="frun"><label><input type="checkbox" id="updself" ${u.auto && u.auto.on ? 'checked' : ''} ${aoff ? 'disabled' : ''}> Update by itself when no job is running</label></p>
      <p class="help cshelp">${managed ? 'Off: the administrator\'s policy does not let Celeris update itself.' : u.auto && u.auto.by === 'admin' ? 'Set by the administrator for every account.' : u.auto && u.auto.by === 'env' ? '<code>CELERIS_UPDATE_AUTO</code> in this dashboard\'s environment decides this.'
        : u.auto && !u.auto.settable ? 'This dashboard listens on the network without a password: set <code>update_auto</code> in lanes.yaml or <code>CELERIS_UPDATE_AUTO</code> instead.'
        : 'Off by default. When on, a new commit is pulled, checked and the dashboard restarted only while no job of this project runs here or on a cluster node using this folder, no Live session runs and nothing is being saved; otherwise it waits. Refused or failed updates are shown, never forced.'}</p>
      ${autoWords(u) ? `<p class="help cshelp">${autoWords(u)}</p>` : ''}`}
      <p class="frun"><label><input type="checkbox" id="updreq" ${rq.on ? 'checked' : ''} ${roff ? 'disabled' : ''}> Let scripts and agents update the dashboards of your account (<code>celeris web update</code>)</label></p>
      <p class="help cshelp">${managed ? 'Off: the administrator\'s policy does not let scripts or agents update the dashboard.' : rq.by === 'admin' ? 'Set by the administrator for every account.' : rq.by === 'env' ? '<code>CELERIS_UPDATE_REQUESTS</code> in this dashboard\'s environment decides this.'
        : !rq.settable && !rq.on ? 'This dashboard listens on the network without a password: set <code>update_requests</code> in lanes.yaml or <code>CELERIS_UPDATE_REQUESTS</code> instead.'
        : 'Off by default. When on, <code>celeris web update</code> (or <code>cel.update_dashboard()</code>) run by your account on this machine updates a dashboard to the newest commit on origin by the same steps and refusals as <i>Update and restart</i>, and records who asked. It is your account\'s setting (<code>update_requests</code> in lanes.yaml): it applies to every dashboard you run on this machine, and each change is recorded in the audit trail. The update button here is not affected.'}</p>
      <p class="frun"><button id="updcard">Versions and updates…</button> ${u.no_restart ? '' : '<button id="updcardrs" title="the same command, port and project, on the code on disk; jobs go on">Restart dashboard…</button>'}</p>`;
    q('#updcard').onclick = openDialog;
    const rs = q('#updcardrs');
    if (rs) rs.onclick = confirmRestart;
    const box = q('#updauto');
    box.onchange = async () => { try { U = await get('/api/project/update/setting', {check: box.checked}); draw(); } catch (e) { box.checked = !box.checked; } };
    const sw = q('#updself');
    if (sw) sw.onchange = async () => { try { U = await get('/api/project/update/setting', {auto: sw.checked}); draw(); } catch (e) { sw.checked = !sw.checked; } };
    const rs2 = q('#updreq');
    rs2.onchange = async () => { try { U = await get('/api/project/update/setting', {requests: rs2.checked}); draw(); } catch (e) { rs2.checked = !rs2.checked; } };
  }
  async function card(el) {
    cardEl = el;
    try { U = await get('/api/project/update'); if (firstCommit === null) firstCommit = U.version.commit; if (firstBoot === null) firstBoot = U.boot; drawCard(); draw(); }
    catch (e) { el.innerHTML = `<p class="err">${E(e.message)}</p>`; }
  }

  window.CelerisUpdate = {card, open: openDialog, refresh, restart: confirmRestart};
  chip();
  refresh();
  justUpdated();
  setInterval(() => { if (!document.hidden && !following) refresh(); }, 600000);
  setInterval(bootCheck, BOOT_S);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) bootCheck(); });
})();
