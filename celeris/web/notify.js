// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// What the browser tab says about the project: the tab's title
// is the project's name with the jobs running, and - while the tab is in the background - how many jobs ended since it
// was looked at ("(2) 1 running · bgal · Celeris"). With "Notify me when jobs end" (the top bar's ⋯ menu; the browser
// asks once) a job that finishes, fails or stops while the tab is hidden gives a desktop notification; clicking it
// opens the job. dash.js's load() calls update(jobs, root, live) after every poll. Uses dash.js's globals (types,
// showJob, livePage).
// A Live session's open items (live: the poll's live_attention, livesession/notify.py: it waits for your choice, it has
// ended, something failed) are a banner at the top of every page (each item can be dismissed; a new one shows again)
// and, with notifications on, one desktop notification per item - in the foreground too. Nothing is sent outside this
// machine; a webhook is the Live page's own setting.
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
  const LIVE_KIND = {choice: 'Live needs you', failed: 'Live: something failed', ended: 'Live session ended'};
  let liveSeen = null;                               // keys of the items already told (null: the first poll of a project)
  const hideKey = () => `${KEY}-hide-${root || ''}`;   // (per project: the same cause in two projects is two items)
  const hidden = () => { try { return new Set(JSON.parse(sessionStorage.getItem(hideKey()) || '[]')); } catch (e) { return new Set(); } };
  function live(items, r) {
    items = Array.isArray(items) ? items : [];
    const keys = new Set(items.map(i => i.key));
    if (liveSeen && want() && can()) {
      for (const i of items) {
        if (liveSeen.has(i.key)) continue;
        try {
          const n = new Notification(LIVE_KIND[i.kind] || 'Live', {body: i.text, tag: `celeris-live-${r}-${i.key}`, silent: i.kind === 'ended'});
          n.onclick = () => { window.focus(); if (typeof livePage === 'function') livePage(); n.close(); };
        } catch (e) {}
      }
    }
    liveSeen = keys;
    const hide = hidden(), shown = items.filter(i => !hide.has(i.key));
    let b = document.getElementById('liveban');
    if (!shown.length) { if (b) b.remove(); return; }
    if (!b) { b = document.createElement('div'); b.id = 'liveban'; b.className = 'liveban'; b.setAttribute('role', 'status'); document.body.appendChild(b); }
    const e = x => String(x).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
    b.dataset.kind = shown.some(i => i.kind === 'failed') ? 'failed' : shown.some(i => i.kind === 'choice') ? 'choice' : 'ended';
    b.innerHTML = `<span><b>${e(LIVE_KIND[b.dataset.kind])}:</b> ${shown.slice(0, 3).map(i => e(i.text)).join(' · ')}${shown.length > 3 ? ` (+${shown.length - 3} more)` : ''}</span>`
      + `<button class="go" data-open="1">Open Live</button><button data-hide="1" title="hide these until something new happens">Dismiss</button>`;
    b.querySelector('[data-open]').onclick = () => { if (typeof livePage === 'function') livePage(); };
    b.querySelector('[data-hide]').onclick = () => {
      try { sessionStorage.setItem(hideKey(), JSON.stringify([...new Set([...hide, ...shown.map(i => i.key)])].slice(-200))); } catch (e) {}
      b.remove();
    };
  }
  function update(jobs, r, liveItems) {
    if (r !== root) { root = r; last = null; unseen = 0; liveSeen = null; }
    live(liveItems, r);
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
      b.textContent = `${on ? '✓ ' : ''}Notify me when jobs end or Live needs me`;
      b.title = !('Notification' in window) ? 'this browser has no desktop notifications'
        : Notification.permission === 'denied' ? 'notifications are blocked for this page: allow them in the browser\'s site settings'
        : 'a desktop notification when a job finishes, fails or stops while this tab is in the background, and when a Live session waits for your choice, ends or fails';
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
