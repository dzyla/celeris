// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Export a job report (jobreport.py; /api/project/jobreport, /api/project/jobreport/info): a dialog with the format
// (HTML page, PDF, share bundle .zip), what to include, large files with their sizes (bundle only), author /
// organisation / footer (remembered in localStorage celeris-report-*), then a download. Opened from the job page's ⋯
// menu (menuHtml / wire), a rail row's right-click menu (workflows.js) and the rail's selection bar (railBar: several
// jobs = one combined report). Uses dash.js's globals: $, esc, api, withProject, PROJECT.
'use strict';
(function () {
  const css = `
  .jrdlg { border: 1px solid var(--line); border-radius: 12px; padding: 0; background: var(--surface); color: var(--ink);
    width: min(40rem, calc(100vw - 32px)); max-height: calc(100vh - 48px); box-shadow: 0 18px 50px rgba(0,0,0,.55); }
  .jrdlg::backdrop { background: rgba(0,0,0,.55); }
  .jrdlg form { margin: 0; padding: 18px 20px 16px; display: flex; flex-direction: column; gap: 12px; }
  .jrdlg h2 { margin: 0; font-size: 16px; }
  .jrdlg fieldset { border: 1px solid var(--line); border-radius: 8px; margin: 0; padding: 8px 12px 10px; }
  .jrdlg legend { font-size: 12px; color: var(--ink3); padding: 0 4px; }
  .jrdlg .jrfmt { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .jrdlg .jrfmt label { position: relative; display: flex; flex-direction: column; gap: 2px; border: 1px solid var(--line); border-radius: 8px;
    padding: 8px 10px; cursor: pointer; }
  .jrdlg .jrfmt label:has(input:checked) { border-color: var(--accent, #3987e5); background: var(--well); }
  .jrdlg .jrfmt label:has(input:focus-visible) { outline: 2px solid var(--data); outline-offset: 2px; }
  .jrdlg .jrfmt label.off { opacity: .5; cursor: not-allowed; }
  .jrdlg .jrfmt b { font-size: 13px; } .jrdlg .jrfmt span { font-size: 11.5px; color: var(--ink3); }
  .jrdlg .jrfmt input { position: absolute; opacity: 0; pointer-events: none; }
  .jrdlg .jrchk { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 14px; font-size: 13px; }
  .jrdlg .jrchk label { display: flex; gap: 6px; align-items: baseline; }
  .jrdlg .jrrow { display: grid; grid-template-columns: 8rem 1fr; gap: 8px; align-items: center; font-size: 13px; }
  .jrdlg .jrrow input { width: 100%; }
  .jrdlg .jrlarge { max-height: 11rem; overflow: auto; font-size: 12.5px; display: flex; flex-direction: column; gap: 2px; }
  .jrdlg .jrlarge label { display: grid; grid-template-columns: auto 1fr auto; gap: 6px; align-items: baseline; }
  .jrdlg .jrlarge .p { overflow-wrap: anywhere; color: var(--ink2); } .jrdlg .jrlarge .s { color: var(--ink3); white-space: nowrap; }
  .jrdlg .jrnote { font-size: 12px; color: var(--ink3); margin: 0; }
  .jrdlg .jrerr { color: var(--bad); font-size: 13px; min-height: 1em; }
  .jrdlg .jrb { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; align-items: center; }
  .jrdlg .jrb .muted { margin-right: auto; font-size: 12.5px; }
  @media (max-width: 640px) { .jrdlg .jrfmt, .jrdlg .jrchk, .jrdlg .jrrow { grid-template-columns: 1fr; } }`;
  const st = document.createElement('style');
  st.textContent = css;
  document.head.appendChild(st);

  const KEY = 'celeris-report-';
  const get = k => { try { return localStorage.getItem(KEY + k) || ''; } catch (e) { return ''; } };
  const put = (k, v) => { try { localStorage.setItem(KEY + k, v); } catch (e) { /* private window */ } };
  const size = n => n >= 1e9 ? (n / 1e9).toFixed(1) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : n >= 1e3 ? (n / 1e3).toFixed(0) + ' kB' : n + ' B';
  const wp = u => (typeof withProject === 'function' ? withProject(u) : u);      // eslint-disable-line no-undef

  async function open(names) {
    names = (Array.isArray(names) ? names : [names]).filter(Boolean);
    if (!names.length) return;
    let info;
    try { info = await api('/api/project/jobreport/info?job=' + encodeURIComponent(names.join(','))); }
    catch (e) { alert(e.message); return; }
    const rep = info.report || {};
    const fmt0 = get('format') === 'pdf' && !info.pdf ? 'html' : (get('format') || 'html');
    const opt = (k, d) => { const v = get('opt-' + k); return v === '' ? d : v === '1'; };
    const large = info.large || [];
    const d = document.createElement('dialog');
    d.className = 'jrdlg';
    d.setAttribute('aria-label', 'Export report');
    d.innerHTML = `<form method="dialog">
      <h2>Export report · ${names.length > 1 ? `${names.length} jobs` : esc(names[0])}</h2>
      <p class="jrnote">${names.length > 1 ? 'One report with a chapter per job: ' + names.map(esc).join(', ') + '. ' : ''}Settings, results, figures (light theme), lineage, methods and references; every number names the file it came from. Written to the project's report/jobs/ folder and downloaded.</p>
      <fieldset><legend>Format</legend><div class="jrfmt">
        <label><input type="radio" name="jrf" value="html" ${fmt0 === 'html' ? 'checked' : ''}><b>HTML page</b><span>one file, opens anywhere; the browser's Print gives the PDF</span></label>
        <label class="${info.pdf ? '' : 'off'}" title="${info.pdf ? '' : 'no headless Chromium on the dashboard machine: choose HTML and use Print → Save as PDF'}"><input type="radio" name="jrf" value="pdf" ${fmt0 === 'pdf' ? 'checked' : ''} ${info.pdf ? '' : 'disabled'}><b>PDF</b><span>${info.pdf ? 'A4 pages with page numbers' : 'not available here: HTML, then Print → Save as PDF'}</span></label>
        <label><input type="radio" name="jrf" value="zip" ${fmt0 === 'zip' ? 'checked' : ''}><b>Share bundle</b><span>.zip: report, settings, preset, summary, figures, small result files</span></label>
      </div></fieldset>
      <fieldset><legend>Include</legend><div class="jrchk">
        <label><input type="checkbox" id="jr_fig" ${opt('fig', true) ? 'checked' : ''}> the job's figures</label>
        <label><input type="checkbox" id="jr_pic" ${opt('pic', true) ? 'checked' : ''}> map views and class pictures</label>
        <label><input type="checkbox" id="jr_set" ${opt('set', true) ? 'checked' : ''}> every setting (appendix)</label>
        <label><input type="checkbox" id="jr_log" ${opt('log', false) ? 'checked' : ''}> run-log excerpt</label>
      </div></fieldset>
      <fieldset id="jr_lf" ${fmt0 === 'zip' ? '' : 'hidden'}><legend>Large files (bundle only)</legend>
        ${large.length ? `<div class="jrlarge">${large.map((f, i) => `<label><input type="checkbox" data-i="${i}"><span class="p">${esc(f.path)}</span><span class="s">${size(f.size)}</span></label>`).join('')}</div>
        <p class="jrnote" id="jr_lsum">None chosen: maps, stacks and particle tables stay out.</p>` : '<p class="jrnote">This job has no large files.</p>'}
      </fieldset>
      <div class="jrrow"><label for="jr_author">Author</label><input id="jr_author" value="${esc(get('author') || rep.author || '')}" placeholder="the dashboard machine's user name"></div>
      <div class="jrrow"><label for="jr_org">Organisation</label><input id="jr_org" value="${esc(get('org') || rep.org || '')}" placeholder="lab or company (on the cover)"></div>
      <div class="jrrow"><label for="jr_foot">Footer note</label><input id="jr_foot" value="${esc(get('footer') || rep.footer || '')}" placeholder="e.g. Confidential (on every page)"></div>
      <div class="jrerr" id="jr_err" role="alert"></div>
      <div class="jrb"><span class="muted" id="jr_state"></span><button type="button" class="quiet" value="no">Close</button>
        <button type="button" id="jr_view" title="the HTML report in a new tab">Preview</button>
        <button type="button" class="go" id="jr_go">Download</button></div></form>`;
    document.body.appendChild(d);
    d.addEventListener('close', () => d.remove());
    d.showModal();
    const q = s => d.querySelector(s);
    const fmt = () => (d.querySelector('input[name=jrf]:checked') || {}).value || 'html';
    const chosen = () => [...d.querySelectorAll('.jrlarge input:checked')].map(x => large[+x.dataset.i]);
    d.querySelectorAll('input[name=jrf]').forEach(r => r.onchange = () => { q('#jr_lf').hidden = fmt() !== 'zip'; });
    d.querySelectorAll('.jrlarge input').forEach(x => x.onchange = () => {
      const c = chosen(), t = c.reduce((a, f) => a + f.size, 0);
      q('#jr_lsum').textContent = c.length ? `${c.length} chosen, ${size(t)} added to the bundle.` : 'None chosen: maps, stacks and particle tables stay out.';
    });
    q('[value=no]').onclick = () => d.close();
    const url = (f, inline) => {
      const p = new URLSearchParams({job: names.join(','), format: f, figures: q('#jr_fig').checked ? 1 : 0,
        pictures: q('#jr_pic').checked ? 1 : 0, settings: q('#jr_set').checked ? 1 : 0, log: q('#jr_log').checked ? 1 : 0,
        author: q('#jr_author').value.trim(), org: q('#jr_org').value.trim(), footer: q('#jr_foot').value.trim()});
      if (f === 'zip') p.set('large', chosen().map(x => x.path).join(','));
      if (inline) p.set('inline', 1);
      return wp('/api/project/jobreport?' + p.toString());
    };
    const remember = () => {
      put('author', q('#jr_author').value.trim()); put('org', q('#jr_org').value.trim()); put('footer', q('#jr_foot').value.trim());
      put('format', fmt());
      [['fig', '#jr_fig'], ['pic', '#jr_pic'], ['set', '#jr_set'], ['log', '#jr_log']].forEach(([k, s]) => put('opt-' + k, q(s).checked ? '1' : '0'));
    };
    q('#jr_view').onclick = () => { remember(); window.open(url('html', true), '_blank', 'noopener'); };
    q('#jr_go').onclick = async () => {
      remember();
      const b = q('#jr_go');
      b.disabled = true; q('#jr_err').textContent = '';
      q('#jr_state').textContent = 'Making the report…';
      try {
        const headers = typeof PROJECT !== 'undefined' && PROJECT ? {'X-Celeris-Project': encodeURIComponent(PROJECT)} : {};   // eslint-disable-line no-undef
        const r = await fetch(url(fmt()), {headers});
        if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || r.statusText); }
        const blob = await r.blob();
        const cd = r.headers.get('Content-Disposition') || '';
        const m = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(cd);
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = m ? decodeURIComponent(m[1]) : `report.${fmt()}`;
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 30000);
        q('#jr_state').textContent = `Downloaded ${a.download} (${size(blob.size)}); also in the project's report/jobs/.`;
      } catch (e) {
        q('#jr_err').textContent = e.message;
        q('#jr_state').textContent = '';
      } finally { b.disabled = false; }
    };
  }

  // the job page's ⋯ menu
  function menuHtml(j) {
    return `<button id="jrexport" title="settings, results, figures and lineage of this job as an HTML page, a PDF or a share bundle">Export report…</button>`;
  }
  function wire(j) {
    const b = document.getElementById('jrexport');
    if (b) b.onclick = () => open([j.name]);
  }
  // the rail's selection bar (shift-clicked jobs): one combined report
  function railBar(selected) {
    const cb = document.querySelector('#list .cmpbar');
    if (cb && selected && selected.length && !cb.querySelector('.jrsel')) {
      const b = document.createElement('button');
      b.className = 'jrsel'; b.textContent = 'Report…'; b.title = 'one report of the selected jobs';
      b.onclick = () => open(selected);
      cb.appendChild(b);
    }
  }
  window.CelerisJobReport = {open, menuHtml, wire, railBar};
})();
