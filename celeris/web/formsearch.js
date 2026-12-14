// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Find a setting in a job form: a search box at the top of every form (dash.js jobForm) that keeps the rows whose
// label, help, setting name or section matches every word typed, opens the folded sections holding them (closed again
// when the search is cleared) and marks the words in the labels. A switched-off
// section apart (Helical) is not turned on: its switch row stays and the status says how many of its settings match.
// "/" focuses the box (outside a field), Esc clears it. Pure matching (words, matches) runs in node:
// tests/test_formsearch.py.
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisFormSearch = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const norm = s => String(s || '').toLowerCase().replace(/[_\-/]+/g, ' ').replace(/\s+/g, ' ').trim();
  // the query's words; a quoted phrase stays one
  function words(q) {
    const out = [], re = /"([^"]+)"|(\S+)/g; let m;
    const s = String(q || '').toLowerCase().replace(/[_\-/]+/g, ' ');
    while ((m = re.exec(s))) { const w = (m[1] || m[2]).trim(); if (w) out.push(w); }
    return out;
  }
  // does every word start a word of the text (label, help, name, section joined)? ("mask" finds masks / masked,
  // not "unmasked"; "rise" not "otherwise")
  const rx = w => new RegExp('(^|[^a-z0-9])' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const matches = (text, ws) => { const t = norm(text); return ws.every(w => rx(w).test(t)); };

  const STYLE = `.fsrch{display:flex;align-items:center;gap:8px;margin:2px 0 10px}
.fsrch input{flex:1;max-width:420px}
.fsrch .fsrn{font-size:12px}
.fsrhit{background:color-mix(in srgb,var(--accent,#2fb7c9) 30%,transparent);color:inherit;border-radius:2px;padding:0 1px}`;

  function esc(s) { return String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c])); }
  function mark(label, ws) {
    let html = esc(label);
    ws.filter(w => w.length > 1).sort((a, b) => b.length - a.length).forEach(w => {
      const re = new RegExp('(^|[^a-z0-9])(' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')(?![^<]*>)', 'ig');
      html = html.replace(re, '$1<mark class="fsrhit">$2</mark>');
    });
    return html;
  }

  // form: the .form2 element of jobForm; t: the job type's description (settings with name / label / help / section)
  function attach(form, t) {
    if (!form || typeof document === 'undefined') return null;
    if (!document.getElementById('fsr-style')) { const s = document.createElement('style'); s.id = 'fsr-style'; s.textContent = STYLE; document.head.appendChild(s); }
    const rows = [...form.querySelectorAll('.fr')].filter(r => !r.closest('#psbox'));     // (not the preset bar's)
    if (rows.length < 6) return null;                       // a short form needs no search
    const byName = {};
    ((t && t.settings) || []).forEach(f => { byName[f.name] = f; });
    const box = document.createElement('div');
    box.className = 'fsrch';
    box.innerHTML = `<input type="search" id="fsrq" placeholder="Find a setting: name, description or section (/)" aria-label="find a setting" autocomplete="off"><span class="muted fsrn" id="fsrn"></span>`;
    const ps = form.querySelector('#psbox');
    if (ps) ps.after(box); else form.prepend(box);
    const q = box.querySelector('input'), note = box.querySelector('#fsrn');
    const info = rows.map(r => {
      const lab = r.querySelector(':scope > label');
      const fld = r.querySelector('[id^="f_"], [id^="in_"], [id^="fsw_"]');
      const name = fld ? fld.id.replace(/^(f|in|fsw)_/, '') : '';
      const f = byName[name] || {};
      const sec = r.closest('details[data-sec]') ? r.closest('details[data-sec]').dataset.sec : (r.closest('[data-apart]') || {}).dataset ? r.closest('[data-apart]').dataset.apart : '';
      const head = r.closest('section') && r.closest('section').querySelector('h3, h4');
      const help = [...r.querySelectorAll('.help')].map(h => h.textContent).join(' ');
      return {r, lab, label: lab ? lab.textContent : '', text: [lab ? lab.textContent : '', help, name, f.help || '', f.section || sec || '', head ? head.textContent : ''].join(' '),
        apartOff: () => { const b = r.closest('.fapbody'); return !!(b && b.hidden); }};
    });
    let opened = [];                                          // details the search opened (closed again on clear)
    const blocks = () => [...form.querySelectorAll('section, details.fsec, details.adv, .fapart')].filter(b => !b.closest('#psbox'));
    function run() {
      const ws = words(q.value);
      opened.forEach(d => { if (d.dataset.fsrOpen === '1' && !d.dataset.fsrUser) d.open = false; delete d.dataset.fsrOpen; });
      opened = [];
      info.forEach(x => { if (x.lab) x.lab.innerHTML = esc(x.label); });
      if (!ws.length) {
        info.forEach(x => { x.r.style.display = ''; });
        blocks().forEach(b => { b.style.display = ''; });
        note.textContent = '';
        return;
      }
      let n = 0, off = 0;
      info.forEach(x => {
        const hit = matches(x.text, ws);
        if (hit && x.apartOff()) { off++; x.r.style.display = 'none'; return; }
        x.r.style.display = hit ? '' : 'none';
        if (!hit) return;
        n++;
        if (x.lab) x.lab.innerHTML = mark(x.label, ws);
        for (let d = x.r.closest('details'); d; d = d.parentElement && d.parentElement.closest('details')) {
          if (!d.open) { d.open = true; d.dataset.fsrOpen = '1'; opened.push(d); }
        }
      });
      // a block with no row left is out of the way; an apart section with hidden matches keeps its switch row
      blocks().forEach(b => {
        const fr = [...b.querySelectorAll('.fr')].filter(r => rows.includes(r));
        if (!fr.length) return;                                // (the preset bar and other blocks without settings)
        const vis = fr.some(r => r.style.display !== 'none');
        const keep = b.classList.contains('fapart') && info.some(x => x.apartOff() && b.contains(x.r) && matches(x.text, ws));
        if (keep) { const sw = b.querySelector(':scope > .fr'); if (sw) sw.style.display = ''; }
        b.style.display = vis || keep ? '' : 'none';
      });
      note.textContent = (n ? `${n} setting${n === 1 ? '' : 's'}` : 'no setting') + ' match' + (n === 1 ? 'es' : '') +
        (off ? ` · ${off} more in a section switched off` : '');
    }
    q.addEventListener('input', run);
    q.addEventListener('keydown', e => { if (e.key === 'Escape') { q.value = ''; run(); q.blur(); } });
    // the user opening / closing a section during a search keeps it as they left it
    form.querySelectorAll('details').forEach(d => d.addEventListener('toggle', () => { if (d.dataset.fsrOpen === '1' && !d.open) d.dataset.fsrUser = '1'; }));
    const key = e => {
      if (!document.body.contains(q)) { document.removeEventListener('keydown', key); return; }
      if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
      const a = document.activeElement;
      if (a && (/^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName) || a.isContentEditable)) return;
      e.preventDefault(); q.focus();
    };
    document.addEventListener('keydown', key);
    return {run, input: q};
  }
  return {attach, words, matches, mark};
});
