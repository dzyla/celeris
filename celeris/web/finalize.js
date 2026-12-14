// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Finalize with what is done (celeris/finalize.py): a stopped or failed movie / picking job (MotionCtf, Pick, DeepPick,
// FilamentNet, TemplateMatch, Extract) ended as finished on the micrographs it has made, picked or extracted. The job
// page's ⋯ menu item (dash.js menu: CelerisFinalize.menuHtml / wire); its count ("37 of 60 movies") and whether it can
// be done come from GET /api/project/finalize when the menu opens; the dialog says what is kept, what is dropped (cut-
// short last outputs) and which stopped inputs are finalized first, then POST /api/project/finalize.
(function () {
  'use strict';
  const TYPES = ['MotionCtf', 'Pick', 'DeepPick', 'FilamentNet', 'TemplateMatch', 'Extract'];
  const css = `
  .fzdlg { border: 1px solid var(--line); border-radius: 12px; padding: 0; background: var(--surface); color: var(--ink);
    max-width: min(36rem, calc(100vw - 32px)); box-shadow: 0 18px 50px rgba(0,0,0,.55); }
  .fzdlg::backdrop { background: rgba(0,0,0,.55); }
  .fzdlg form { margin: 0; padding: 18px 20px 16px; display: flex; flex-direction: column; gap: 12px; }
  .fzdlg h2 { margin: 0; font-size: 16px; }
  .fzdlg p { margin: 0; line-height: 1.45; }
  .fzdlg ul { margin: 0; padding-left: 1.2em; max-height: 30vh; overflow: auto; }
  .fzdlg li { margin: 2px 0; overflow-wrap: anywhere; }
  .fzdlg .fzerr { color: var(--bad); min-height: 0; }
  .fzdlg .fzb { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; }`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  const E = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const offered = j => TYPES.includes(j.type) && ['failed', 'cancelled'].includes(j.status);
  const label = p => `Finalize with what is done${p && p.text ? ` (${p.text})` : ''}…`;

  function menuHtml(j) {
    if (!offered(j)) return '';
    return `<button id="fzbtn" title="end this job as finished with the micrographs it has done, so the jobs after it can take it; its cut-short last outputs are dropped">${E(label(null))}</button>`;
  }

  async function plan(j) { return api('/api/project/finalize?job=' + encodeURIComponent(j.name)); }

  function wire(j) {
    const b = document.getElementById('fzbtn');
    if (!b) return;
    const menu = b.closest('details');
    let got = null;
    const look = async () => {                     // when the menu opens: the count, or why it cannot be done now
      try { got = await plan(j); } catch (e) { return; }
      b.textContent = label(got);
      b.disabled = !got.can;
      b.title = got.can ? 'end this job as finished with what it has done; the jobs after it take only that' : got.why || '';
    };
    if (menu) menu.addEventListener('toggle', () => { if (menu.open) look(); });
    b.addEventListener('click', async () => {
      let p;
      try { p = await plan(j); } catch (e) { alert(e.message); return; }
      if (!p.can) { alert(p.why || 'It cannot be finalized now.'); return; }
      dialog(j, p);
    });
  }

  function dropList(x) {
    const d = Object.entries(x.drop || {});
    return d.length ? `<li>${E(x.job)}: drops ${d.map(([s, why]) => `<b>${E(s)}</b> (${E(why)})`).join(', ')}</li>` : '';
  }

  function dialog(j, p) {
    const d = document.createElement('dialog');
    d.className = 'fzdlg'; d.setAttribute('aria-label', 'Finalize with what is done');
    const all = [...(p.chain || []), p];
    const drops = all.map(dropList).join('');
    const was = j.status === 'cancelled' ? 'stopped' : 'failed';
    d.innerHTML = `<form method="dialog"><h2>Finalize ${E(j.name)} with what is done?</h2>
      <p>It keeps <b>${E(p.text)}</b> and is marked finished (finalized partial), so the jobs after it take these; it is not run on the rest.</p>
      ${(p.chain || []).length ? `<p>Its input${p.chain.length > 1 ? 's' : ''} ${p.chain.map(c => `${E(c.job)} (${E(c.status === 'cancelled' ? 'stopped' : c.status)}, ${E(c.text)})`).join(' and ')} ${p.chain.length > 1 ? 'are' : 'is'} finalized first: a finished job stands on finished inputs.</p>` : ''}
      ${drops ? `<p>The last outputs that are cut short or missing are dropped, not made again:</p><ul>${drops}</ul>` : '<p>Its last outputs were checked: none is cut short.</p>'}
      <p class="muted">It was ${was}. Afterwards Resume opens it again only while no job has used it; otherwise make a new job for the rest.</p>
      <div class="fzerr" id="fz_err"></div>
      <div class="fzb"><button type="button" class="quiet" value="no">Cancel</button><button type="button" class="go" id="fz_ok">Finalize${(p.chain || []).length ? ` ${all.length} jobs` : ''}</button></div></form>`;
    document.body.appendChild(d);
    d.addEventListener('close', () => d.remove());
    d.showModal();
    d.querySelector('[value=no]').onclick = () => d.close();
    const ok = d.querySelector('#fz_ok');
    ok.focus();
    ok.onclick = async () => {
      ok.disabled = true;
      const was = ok.textContent;
      ok.textContent = 'Finalizing…';
      try {
        const r = await api('/api/project/finalize', {job: j.name, chain: true});
        d.close();
        if (typeof load === 'function') await load();
        if (typeof showJob === 'function') showJob(r.job);
      } catch (e) { d.querySelector('#fz_err').textContent = e.message; ok.disabled = false; ok.textContent = was; }
    };
  }

  // the job list and pages: "partial" for a finalized job, its text for titles
  const tag = j => { const f = (j.summary || {}).finalized_partial; return f ? `<span class="lanetag" title="finalized with what it had done: ${E(f)}">partial</span>` : ''; };
  const text = f => { const t = f.total; const u = f.unit || 'micrographs';
    return t != null ? `${(+f.done).toLocaleString()} of ${(+t).toLocaleString()} ${u}` : `${(+f.done).toLocaleString()} ${u}`; };

  window.CelerisFinalize = {menuHtml, wire, tag, text, offered};
})();
