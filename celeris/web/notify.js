// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// What the browser tab says about the project: the tab's title
// is the project's name with the jobs running, and - while the tab is in the background - how many jobs ended since it
// was looked at ("(2) 1 running · bgal · Celeris"). With "Notify me when jobs end" (the top bar's ⋯ menu; the browser
// asks once) a job that finishes, fails or stops while the tab is hidden gives a desktop notification; clicking it
// opens the job. dash.js's load() calls update(jobs, root) after every poll. Uses dash.js's globals (types, showJob).
'use strict';
window.CelerisNotify = (() => {
  const KEY = 'celeris-notify';
  const ENDS = {finished: 'finished', failed: 'failed', cancelled: 'stopped'};
  let last = null, root = '', unseen = 0, running = 0;
  const want = () => { try { return localStorage.getItem(KEY) === '1'; } catch (e) { return false; } };
  const can = () => 'Notification' in window && Notification.permission === 'granted';
  const name = () => (root || '').split(/[\\/]/).filter(Boolean).pop() || '';
  function title() {
    document.title = `${unseen ? `(${unseen}) ` : ''}${running ? `${running} running · ` : ''}${name() ? name() + ' · ' : ''}Celeris`;
  }
  function tell(j, end) {
    if (!(want() && can())) return;
    const t = (types[j.type] || {}).name || j.type;
    try {
      const n = new Notification(`${j.name.slice(0, 3)} ${t} ${end}`, {
        body: [j.label, end === 'finished' ? j.key : ''].filter(Boolean).join(' · ') || name(),
        tag: `celeris-${root}-${j.name}`, silent: end === 'finished'});
      n.onclick = () => { window.focus(); if (typeof showJob === 'function') showJob(j.name); n.close(); };
    } catch (e) {}                                    // (a browser that allows notifications only from a service worker)
  }
  function update(jobs, r) {
    if (r !== root) { root = r; last = null; unseen = 0; }
    running = jobs.filter(j => j.status === 'running').length;
    const now = new Map(jobs.map(j => [j.name, j.status]));
    if (last) {
      for (const j of jobs) {
        const was = last.get(j.name), end = j.status === 'finished' && j.review && j.review.needs ? 'finished - may be wrong' : ENDS[j.status];
        if (end && was && ['running', 'queued', 'waiting'].includes(was)) {
          if (document.hidden) { unseen++; tell(j, end); }
        }
      }
    }
    last = now;
    title();
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) { unseen = 0; title(); } });
  // the menu entry: on / off; turning it on asks the browser once
  function menuItem() {
    const list = document.querySelector('#hdmore .menu-list'); if (!list || document.getElementById('notifybtn')) return;
    const b = document.createElement('button'); b.id = 'notifybtn'; b.setAttribute('role', 'menuitemcheckbox');
    const draw = () => {
      const on = want() && can();
      b.setAttribute('aria-checked', on);
      b.textContent = `${on ? '✓ ' : ''}Notify me when jobs end`;
      b.title = !('Notification' in window) ? 'this browser has no desktop notifications'
        : Notification.permission === 'denied' ? 'notifications are blocked for this page: allow them in the browser\'s site settings'
        : 'a desktop notification when a job finishes, fails or stops while this tab is in the background';
    };
    b.onclick = async () => {
      if (want() && can()) { try { localStorage.setItem(KEY, '0'); } catch (e) {} draw(); return; }
      if (!('Notification' in window)) { alert('This browser has no desktop notifications.'); return; }
      let p = Notification.permission;
      if (p === 'default') p = await Notification.requestPermission();
      if (p !== 'granted') { alert('Notifications are blocked for this page: allow them in the browser\'s site settings, then turn this on again.'); draw(); return; }
      try { localStorage.setItem(KEY, '1'); } catch (e) {}
      draw();
    };
    list.appendChild(document.createElement('hr'));
    list.appendChild(b);
    draw();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', menuItem); else menuItem();
  return {update};
})();
