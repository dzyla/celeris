// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// References of a job page (citations.py, /api/project/citations): the published methods the job's type rests on, each
// with what Celeris takes from it and its DOI link. Settings-dependent ones (Refine3D local_reg -> the shrinkage papers)
// are listed as used or as "with <setting>". Shown in the job page's References tab beside All figures, Log, Settings,
// Files, Made from and Audit trail: dash.js renderPane calls citationsPane(j, pane), and citationsCount(j) puts the
// number in the tab. Styles: the "References card" block in project.html (.citecard).
'use strict';
const CITES = new Map();          // job name + its settings -> the answer (a page is redrawn as its job runs)

async function citationsOf(j) {
  const ck = j.name + '|' + JSON.stringify(j.params || {});
  let d = CITES.get(ck);
  if (!d) {
    d = await api('/api/project/citations?job=' + encodeURIComponent(j.name));
    CITES.set(ck, d);
    while (CITES.size > 40) CITES.delete(CITES.keys().next().value);
  }
  return d;
}
const citeRefs = d => (d.refs || []).filter(r => r.key !== 'celeris').sort((a, b) => (b.used ? 1 : 0) - (a.used ? 1 : 0));

// the References tab's count: the methods this job used (with its settings)
async function citationsCount(j) {
  const el = document.querySelector('#main .tabs button[data-t="refs"] .cnt');
  if (!el) return;
  let d;
  try { d = await citationsOf(j); } catch (e) { return; }
  const n = citeRefs(d).filter(r => r.used).length;
  if (el.isConnected) el.textContent = n ? String(n) : '';
}

async function citationsPane(j, pane) {
  if (!pane || !j || !j.name) return;
  pane.innerHTML = '<p class="muted">reading the references…</p>';
  let d;
  try { d = await citationsOf(j); } catch (e) { pane.innerHTML = '<p class="muted"></p>'; pane.firstChild.textContent = `References could not be read: ${String(e.message || e)}`; return; }
  if (!pane.isConnected || pane.dataset.tab !== 'refs') return;                            // another tab or page by now
  const refs = citeRefs(d), nUsed = refs.filter(r => r.used).length;
  const e = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const item = r => `<li class="${r.used ? '' : 'citeoff'}"><span class="citeshort">${e(r.short)}</span>
      <span class="citeuse">${e(r.used_for)}${r.when ? ` <span class="citewhen">${r.used ? 'used: ' : 'with '}${e(r.when)}</span>` : ''}</span>
      <span class="citefull">${e(r.text.replace(/\s*(doi:\S+|https?:\/\/\S+)$/, ''))}
        ${r.link ? `<a href="${e(r.link)}" target="_blank" rel="noopener">${e(r.doi ? 'doi:' + r.doi : r.link)}</a>` : ''}</span></li>`;
  pane.innerHTML = `<div class="citecard">
    <p class="panelead">${nUsed ? `${nUsed} published method${nUsed > 1 ? 's' : ''} this job rests on${refs.length > nUsed ? `, ${refs.length - nUsed} more with other settings (greyed)` : ''}. Cite them with Celeris.` : refs.length ? 'Published methods this job type uses with other settings.' : 'No published method beyond Celeris itself.'}</p>
    ${refs.length ? `<ol class="citelist">${refs.map(item).join('')}</ol>` : ''}
    <p class="muted citenote">The project's report (final jobs) lists these in methods.md; <code>celeris cite ${e(d.type || j.type)}</code> prints them, <code>--bibtex</code> as BibTeX.</p></div>`;
}
