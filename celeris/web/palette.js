// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The command palette: Ctrl/Cmd+K, or "/" outside a text field, or the top
// bar's search button. One box to jump to any job (number, type, label, key number), a page (Overview, Results, Live,
// the publication report ...), an action on the open job (duplicate with changes, mark final, compare, follow its
// branch) or the form of a new job of any type. Arrows / Enter / Esc; typing filters. Every entry does what an existing
// button does (it clicks it, or calls the same function), so permissions and confirmations stay those of the button.
// Uses dash.js's globals ($, esc, jobs, types, icon, showJob, jobForm, jobPicker, current, keyText, tname). Loaded after
// dash.js.
'use strict';
window.CelerisPalette = (() => {
  const STYLE = `
  .pal { width: min(680px, calc(100vw - 32px)); max-height: min(70vh, 640px); padding: 0; border: 1px solid var(--line); border-radius: 14px;
    background: var(--surface); color: var(--ink); box-shadow: 0 24px 60px rgba(0,0,0,.45); margin-top: 12vh; overflow: hidden; }
  .pal::backdrop { background: rgba(0,0,0,.45); }
  .pal form { display: flex; flex-direction: column; max-height: inherit; }
  .pal .palq { display: flex; align-items: center; gap: 10px; padding: 12px 16px; border-bottom: 1px solid var(--line); }
  .pal .palq span { color: var(--ink3); font-size: 16px; }
  .pal input { flex: 1; border: 0; outline: 0; background: transparent; color: var(--ink); font-size: 16px; padding: 4px 0; }
  .pal .pall { overflow-y: auto; padding: 6px; }
  .pal .palg { font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--ink3); padding: 8px 10px 4px; }
  .pal .pali { display: grid; grid-template-columns: 24px minmax(0, 1fr) auto; gap: 10px; align-items: center; padding: 7px 10px; border-radius: 8px; cursor: pointer; }
  .pal .pali.on { background: var(--data-dim, var(--well)); }
  .pal .pali .pt { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 13.5px; }
  .pal .pali .pt b { font-family: var(--mono, ui-monospace, monospace); font-weight: 600; color: var(--ink2); margin-right: 6px; }
  .pal .pali .pt small { color: var(--ink3); margin-left: 6px; }
  .pal .pali .pk { font-size: 12px; color: var(--ink2); white-space: nowrap; }
  .pal .pali .pg { width: 22px; height: 22px; display: grid; place-items: center; color: var(--ink3); font-size: 14px; }
  .pal .palf { display: flex; gap: 14px; padding: 8px 16px; border-top: 1px solid var(--line); font-size: 11.5px; color: var(--ink3); }
  .pal kbd { font: 11px var(--mono, ui-monospace, monospace); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; color: var(--ink2); }
  .pal .pale { padding: 18px; color: var(--ink3); font-size: 13px; }
  #palbtn { display: inline-flex; align-items: center; gap: 8px; color: var(--ink3); }
  #palbtn kbd { font: 11px var(--mono, ui-monospace, monospace); border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; }
  @media (max-width: 1100px) { #palbtn .pbt, #palbtn kbd { display: none; } }`;
  const mac = /Mac|iPhone|iPad/.test(navigator.platform || '');
  let dlg = null, items = [], shown = [], sel = 0;
  const glyph = g => `<span class="pg" aria-hidden="true">${g}</span>`;
  const click = sel_ => () => { const b = document.querySelector(sel_); if (b) b.click(); };
  // what the palette offers now: pages, the open job's actions, every job, every job type's New form
  function collect() {
    const L = [];
    const page = (label, run, g, words = '') => L.push({group: 'Go to', label, run, g, words});
    page('Overview', click('#overviewbtn'), '◎', 'home branch stages');
    page('Results', click('#resultsbtn'), '▦', 'maps gallery all results');
    page('Live', click('#livebtn'), '●', 'live session microscope');
    page('Studio', click('#studiobtn'), '◈', 'figures models maps render interfaces pdb');
    page('Publication report', () => { location.hash = 'publication'; }, '¶', 'report methods table 1 deposition pdf');
    page('New job…', () => (typeof jobPicker === 'function' ? jobPicker() : click('#newjob')()), '+', 'new job picker create');
    page('Compare jobs', click('#cmpmode'), '⇄', 'compare mode side by side');
    page('Find in the job list', () => { const q = $('#q'); if (q) { q.focus(); q.select(); } }, '⌕', 'search filter list');
    const cur = typeof current === 'string' && current ? jobs.find(x => x.name === current) : null;
    if (cur) {
      const act = (label, sel_, g, words = '') => { if (document.querySelector(sel_)) L.push({group: `This job · ${cur.name.slice(0, 3)}`, label, run: click(sel_), g, words}); };
      act('Next step', '#nextj', '→', 'next continue');
      act('Duplicate with changes…', '#edit', '✎', 'edit settings change rerun');
      act('Duplicate and run', '#rerun', '↻', 'run again rerun restart');
      act(cur.final ? 'Unmark final' : 'Mark final (for the report)', '#final', '★', 'star final report');
      act('Compare with other jobs…', '#cmpw', '⇄', 'compare');
      act('Follow this branch in Overview', '#overviewbranch', '◎', 'overview branch');
      act('Its flow in the job list', '.jhead .flowlink', '⌖', 'flow lineage inputs');
      act('Stop', '#stop', '■', 'stop kill');
      act('Fix all outliers (Exemplar)', '#exfa', '✓', 'fix all outliers problems review exemplar');
    }
    jobs.slice().sort((a, b) => b.id - a.id).forEach(x => L.push({group: 'Jobs', job: x, label: tname(x.type), run: () => showJob(x.name),
      words: `${x.name} ${x.id} ${String(x.id).padStart(3, '0')} ${x.type} ${x.label || ''} ${x.status} ${x.final ? 'final starred ★' : ''} ${x.key || ''}`}));
    Object.entries(types).filter(([, t]) => !t.hidden).forEach(([k, t]) => L.push({group: 'New job', label: `New: ${t.name || k}`, type: k,
      run: () => jobForm(k), words: `${k} ${t.name || ''} ${t.blurb || ''}`}));
    return L;
  }
  // a simple ranking: every word of the query must be in the entry; a job number, a word start and a newer job rank higher
  function score(it, q) {
    if (!q) return it.group === 'Go to' ? 3 : it.group.startsWith('This job') ? 2.5 : it.group === 'Jobs' ? 2 - Math.min(1, (jobs.length - jobs.indexOf(it.job)) / 400) : 0;
    const lab = it.label.toLowerCase(), more = (it.words || '').toLowerCase(), words = q.toLowerCase().split(/\s+/).filter(Boolean);
    const at = (h, w) => { const i = h.indexOf(w); return i < 0 ? 0 : i === 0 ? 3 : /\W/.test(h[i - 1]) ? 2 : 1; };
    let s = 0;
    for (const w of words) {                        // the name counts more than the words behind it (a type's blurb ...)
      const a = at(lab, w), b = at(more, w);
      if (!a && !b) return -1;
      s += a ? a + 1 : b * 0.5;
    }
    if (it.job && /^\d+$/.test(q.trim()) && +q.trim() === it.job.id) s += 10;
    if (it.job) s += 0.5 + it.job.id / 1e5;
    if (it.group === 'Go to' || it.group.startsWith('This job')) s += 0.75;
    return s;
  }
  const rowHtml = (it, k) => {
    const lead = it.job ? icon(it.job.type) : it.type ? icon(it.type) : glyph(it.g || '›');
    const text = it.job ? `<b>${esc(it.job.name.slice(0, 3))}</b>${esc(it.label)}${it.job.label ? `<small>${esc(it.job.label)}</small>` : ''}${it.job.final ? ' <small>★</small>' : ''}`
      : esc(it.label);
    const key = it.job ? `<span class="dot ${esc(it.job.status)}"></span> ${esc(it.job.status === 'finished' ? (it.job.key || 'finished') : keyText(it.job))}` : '';
    return `<div class="pali${k === sel ? ' on' : ''}" role="option" id="pal${k}" aria-selected="${k === sel}" data-k="${k}">${lead}<span class="pt">${text}</span><span class="pk">${key}</span></div>`;
  };
  function draw() {
    const q = $('#palin').value.trim();
    shown = items.map(it => [score(it, q), it]).filter(([s]) => s >= 0).sort((a, b) => b[0] - a[0]).map(([, it]) => it);
    const cap = q ? 60 : 30;
    // the groups in a fixed order, each with its best entries
    const order = ['Go to', ...new Set(shown.map(x => x.group).filter(g => g.startsWith('This job'))), 'Jobs', 'New job'];
    const per = q ? {Jobs: 25, 'New job': 8} : {Jobs: 12, 'New job': 0};
    const out = [];
    order.forEach(g => out.push(...shown.filter(x => x.group === g).slice(0, per[g] ?? 12)));
    shown = q ? out.sort((a, b) => score(b, q) - score(a, q)).slice(0, cap) : out.slice(0, cap);
    sel = Math.min(sel, Math.max(0, shown.length - 1));
    let html = '', last = '';
    shown.forEach((it, k) => { if (!q && it.group !== last) { html += `<div class="palg">${esc(it.group)}</div>`; last = it.group; } html += rowHtml(it, k); });
    $('#pall').innerHTML = html || `<div class="pale">Nothing matches "${esc(q)}". Try a job number, a job type (refine, select, mask) or a page.</div>`;
    $('#palin').setAttribute('aria-activedescendant', shown.length ? 'pal' + sel : '');
    $('#pall').querySelectorAll('.pali').forEach(r => {
      r.onmousemove = () => { if (sel !== +r.dataset.k) { sel = +r.dataset.k; mark(); } };
      r.onclick = () => { sel = +r.dataset.k; go(); };
    });
  }
  function mark() {
    $('#pall').querySelectorAll('.pali').forEach(r => { const on = +r.dataset.k === sel; r.classList.toggle('on', on); r.setAttribute('aria-selected', on); });
    const r = $('#pal' + sel); if (r) r.scrollIntoView({block: 'nearest'});
    $('#palin').setAttribute('aria-activedescendant', 'pal' + sel);
  }
  function go() {
    const it = shown[sel]; if (!it) return;
    dlg.close();
    setTimeout(() => it.run(), 0);
  }
  function open() {
    if (!document.getElementById('pal-style')) { const s = document.createElement('style'); s.id = 'pal-style'; s.textContent = STYLE; document.head.appendChild(s); }
    if (!dlg) {
      dlg = document.createElement('dialog'); dlg.className = 'pal'; dlg.setAttribute('aria-label', 'jump to a job, a page or an action');
      dlg.innerHTML = `<form method="dialog"><div class="palq"><span aria-hidden="true">⌕</span><input id="palin" role="combobox" aria-expanded="true" aria-controls="pall" aria-autocomplete="list" autocomplete="off" spellcheck="false" placeholder="Jump to a job, a page, an action, or New: a job type"></div>
        <div class="pall" id="pall" role="listbox"></div>
        <div class="palf"><span><kbd>↑</kbd> <kbd>↓</kbd> choose</span><span><kbd>Enter</kbd> go</span><span><kbd>Esc</kbd> close</span><span style="margin-left:auto"><kbd>${mac ? '⌘' : 'Ctrl'}</kbd> <kbd>K</kbd> or <kbd>/</kbd> anywhere</span></div></form>`;
      document.body.appendChild(dlg);
      dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });
      $('#palin').addEventListener('input', () => { sel = 0; draw(); });
      $('#palin').addEventListener('keydown', e => {
        if (e.key === 'ArrowDown') { e.preventDefault(); sel = Math.min(shown.length - 1, sel + 1); mark(); }
        else if (e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(0, sel - 1); mark(); }
        else if (e.key === 'PageDown') { e.preventDefault(); sel = Math.min(shown.length - 1, sel + 8); mark(); }
        else if (e.key === 'PageUp') { e.preventDefault(); sel = Math.max(0, sel - 8); mark(); }
        else if (e.key === 'Enter') { e.preventDefault(); go(); }
      });
    }
    if (dlg.open) return;
    items = collect(); sel = 0; $('#palin').value = '';
    dlg.showModal(); draw(); $('#palin').focus();
  }
  const typing = e => { const t = e.target; return t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)); };
  document.addEventListener('keydown', e => {
    if ((e.key === 'k' || e.key === 'K') && (mac ? e.metaKey : e.ctrlKey) && !e.altKey && !e.shiftKey) {
      if (document.querySelector('dialog[open]:not(.pal)')) return;            // another dialog has the keys
      e.preventDefault(); open();
    } else if (e.key === '/' && !typing(e) && !e.ctrlKey && !e.metaKey && !e.altKey && !document.querySelector('dialog[open]')) {
      e.preventDefault(); open();
    }
  });
  // the top bar's button: the palette's name and its keys, for those who do not know the keys yet
  function addButton() {
    const nb = document.getElementById('overviewbtn'); if (!nb || document.getElementById('palbtn')) return;
    const b = document.createElement('button'); b.id = 'palbtn'; b.className = 'quiet'; b.type = 'button';
    b.title = 'jump to a job, a page or an action, or a New job form';
    b.innerHTML = `<span aria-hidden="true">⌕</span><span class="pbt">Jump to…</span><kbd>${mac ? '⌘K' : 'Ctrl K'}</kbd>`;
    b.onclick = open;
    nb.parentNode.insertBefore(b, nb);
    if (!document.getElementById('pal-style')) { const s = document.createElement('style'); s.id = 'pal-style'; s.textContent = STYLE; document.head.appendChild(s); }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', addButton); else addButton();
  return {open};
})();
