// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The licence terms, acknowledged once per browser and version of the terms (webapp /api/terms, terms.py): a
// dialog over the page that closes only with its button. The terminal's acknowledgement starts the server; this one is
// for whoever opens the page.
(() => {
  const KEY = 'celeris-terms-acknowledged';
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const show = t => {
    const d = document.createElement('dialog');
    d.id = 'terms-dialog';
    d.setAttribute('aria-labelledby', 'terms-title');
    d.style.cssText = 'max-width:640px;padding:22px 24px;border:1px solid var(--line,#272C36);border-radius:10px;'
      + 'background:var(--surface,#161920);color:var(--ink,#ECEEF1);font:14px/1.5 var(--font,system-ui,sans-serif)';
    d.innerHTML = `<h2 id="terms-title" style="margin:0 0 10px;font-size:18px">Licence terms</h2>`
      + t.summary.map(s => `<p style="margin:0 0 10px">${esc(s)}</p>`).join('')
      + `<p style="margin:0 0 16px"><a href="${esc(t.licence_url)}" target="_blank" rel="noopener">The licence text</a> · `
      + `<a href="${esc(t.commercial_url)}" target="_blank" rel="noopener">${esc(t.commercial)}</a></p>`
      + `<div style="display:flex;justify-content:flex-end"><button type="button" class="go" id="terms-ok">I acknowledge these terms</button></div>`;
    d.addEventListener('cancel', e => e.preventDefault());        // (Esc does not close it)
    document.body.appendChild(d);
    d.querySelector('#terms-ok').onclick = () => {
      try { localStorage.setItem(KEY, String(t.version)); } catch (e) { /* no storage: asked again on reload */ }
      d.close(); d.remove();
    };
    if (d.showModal) d.showModal(); else d.setAttribute('open', '');
    d.querySelector('#terms-ok').focus();
  };
  const run = async () => {
    try {
      const r = await fetch('/api/terms');
      if (!r.ok) return;
      const t = await r.json();
      let seen = '';
      try { seen = localStorage.getItem(KEY) || ''; } catch (e) { /* no storage */ }
      if (t.ask !== false && seen.split(' ')[0] !== String(t.version)) show(t);
    } catch (e) { console.warn('licence terms not shown:', e); }
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run); else run();
})();
