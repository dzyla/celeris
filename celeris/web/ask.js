// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// In-page dialogs instead of the browser's confirm() / alert(): those can be switched off for a page ("prevent this
// page from creating additional dialogs", app and embedded browser windows), and then confirm() answers "no" at once
// with nothing shown - a Delete or Stop button that does nothing. ask(message, {ok, danger}) -> Promise<bool>;
// tell(message) -> Promise (a dialog to acknowledge); window.alert is notice(message): a message in the page's corner.
(function () {
  'use strict';
  const css = `
  .askdlg { border: 1px solid var(--line, #333); border-radius: 12px; padding: 0; background: var(--surface, #16181d); color: var(--ink, #e8e8e8);
    max-width: min(34rem, calc(100vw - 32px)); box-shadow: 0 18px 50px rgba(0, 0, 0, .55); }
  .askdlg::backdrop { background: rgba(0, 0, 0, .55); }
  .askdlg form { margin: 0; padding: 18px 20px 16px; display: flex; flex-direction: column; gap: 16px; }
  .askdlg p { margin: 0; white-space: pre-wrap; line-height: 1.45; font-size: 14px; overflow-wrap: anywhere; }
  .askdlg .askb { display: flex; justify-content: flex-end; gap: 8px; }
  .askdlg button { min-width: 6rem; min-height: 36px; }
  .askdlg button.danger { background: var(--bad, #e5484d); border-color: var(--bad, #e5484d); color: #fff; }`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  let chain = Promise.resolve();               // one dialog at a time, in the order asked
  function show(message, {ok = 'OK', cancel = 'Cancel', danger = false, one = false} = {}) {
    const run = () => new Promise(resolve => {
      const d = document.createElement('dialog');
      d.className = 'askdlg';
      d.setAttribute('aria-label', one ? 'Message' : 'Confirm');
      d.innerHTML = `<form method="dialog"><p>${esc(message)}</p><div class="askb">
        ${one ? '' : `<button type="button" value="no" class="quiet">${esc(cancel)}</button>`}
        <button value="yes" class="${danger ? 'danger' : 'go'}">${esc(ok)}</button></div></form>`;
      document.body.appendChild(d);
      let answer = false;
      d.querySelectorAll('button').forEach(b => b.onclick = e => { e.preventDefault(); answer = b.value === 'yes'; d.close(); });
      d.addEventListener('cancel', () => { answer = false; });        // Esc
      d.addEventListener('close', () => { d.remove(); resolve(one ? true : answer); });
      d.showModal();
      (one || !danger ? d.querySelector('button[value=yes]') : d.querySelector('button[value=no]')).focus();
    });
    const p = chain.then(run);
    chain = p.catch(() => {});
    return p;
  }
  window.ask = (message, opts = {}) => show(message, opts);
  window.tell = message => show(message, {one: true});
  // alert: a notice in the page's corner, not a dialog - nothing waits on an alert's answer, and a dialog stopped the
  // page for a message such as "12 new movies added" or a refusal the user only needs to read. It stays until closed or,
  // when not hovered or focused, for 15 s (40 s for a long one); the four newest are shown; Esc on it closes it.
  const ncss = `
  .notices { position: fixed; right: 16px; bottom: 16px; z-index: 2147483000; display: flex; flex-direction: column; gap: 8px;
    max-width: min(30rem, calc(100vw - 32px)); pointer-events: none; }
  .notice { pointer-events: auto; display: flex; gap: 10px; align-items: flex-start; padding: 10px 10px 10px 14px; border-radius: 10px;
    background: var(--surface, #16181d); color: var(--ink, #e8e8e8); border: 1px solid var(--line, #333); border-left: 3px solid var(--data, #3fb8c9);
    box-shadow: 0 10px 30px rgba(0, 0, 0, .45); font-size: 13.5px; line-height: 1.45; }
  .notice p { margin: 0; flex: 1; white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; }
  .notice button { flex: none; min-width: 0; padding: 2px 8px; background: transparent; border: 0; color: var(--ink2, #aaa); font-size: 16px; line-height: 1; cursor: pointer; }
  .notice button:hover, .notice button:focus-visible { color: var(--ink, #fff); }
  @media (prefers-reduced-motion: no-preference) { .notice { animation: notice-in .16s ease-out; } }
  @keyframes notice-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }`;
  const nst = document.createElement('style'); nst.textContent = ncss; document.head.appendChild(nst);
  // a modal dialog open (showModal: the browser's top layer, its backdrop over the page) would cover a notice in the page
  // and make it unclickable - an Open project... refusal nobody saw: the notices go into the top-most modal dialog then
  const modal = () => [...document.querySelectorAll('dialog[open]')].reverse().find(d => { try { return d.matches(':modal'); } catch (e) { return false; } });
  // ... and back to the page when that dialog closes (a message arriving while it was open outlives it)
  function pageBox() {
    let b = document.body.querySelector(':scope > .notices');
    if (!b) { b = document.createElement('div'); b.className = 'notices'; document.body.appendChild(b); }
    return b;
  }
  function notice(message) {
    const dlg = modal(), host = dlg || document.body;
    let box = host.querySelector(':scope > .notices');
    if (!box) {
      box = document.createElement('div'); box.className = 'notices'; host.appendChild(box);
      if (dlg) dlg.addEventListener('close', () => {
        if (box.children.length) { const page = pageBox(); [...box.children].forEach(n => page.appendChild(n)); while (page.children.length > 4) page.firstElementChild.remove(); }
        box.remove();
      }, {once: true});
    }
    const text = String(message ?? '');
    const old = [...box.children].find(n => n.dataset.text === text);
    if (old) old.remove();                            // (the same message again: one notice, the newest)
    const n = document.createElement('div');
    n.className = 'notice'; n.setAttribute('role', 'alert'); n.dataset.text = text; n.tabIndex = -1;
    n.innerHTML = `<p>${esc(text)}</p><button type="button" aria-label="close this message" title="close">×</button>`;
    box.appendChild(n);
    while (box.children.length > 4) box.firstElementChild.remove();
    const close = () => n.remove();
    n.querySelector('button').onclick = close;
    n.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
    const ms = text.length > 160 ? 40000 : 15000;
    let t = setTimeout(close, ms);
    const hold = () => clearTimeout(t), go = () => { clearTimeout(t); t = setTimeout(close, ms / 2); };
    n.addEventListener('mouseenter', hold); n.addEventListener('focusin', hold);
    n.addEventListener('mouseleave', go); n.addEventListener('focusout', go);
    return n;
  }
  window.notice = notice;
  window.alert = message => { notice(message); };
})();
