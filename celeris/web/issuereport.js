// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Report issue (celeris/issuereport.py): a job's report for a new GitHub issue - its error and traceback, the run log
// before it, its changed settings, the Celeris version and the environment, scrubbed of paths, names and ids on the
// server (GET /api/project/issuereport). dash.js hooks: CelerisIssue.errHtml(j) beside a failed job's error,
// CelerisIssue.menuHtml(j) in the job's ⋯ menu, CelerisIssue.wire(j) after the page is drawn. The dialog shows the text
// in an editable box; Copy report uses the Clipboard API where the page is a secure context and a selected text area
// with execCommand('copy') otherwise (a dashboard opened over http on a LAN address has no Clipboard API); Open issue on
// GitHub opens issues/new with the title and the body, cut to LIMIT URL-encoded characters (the full text copied first).
(function () {
  'use strict';
  const LIMIT = 6000;                    // = issuereport.URL_BODY_CHARS (the server's answer carries its own)
  const NOTE = 'Full report copied to the clipboard: paste it here';

  // the body as it fits in limit URL-encoded characters: whole lines from the top, an open code block closed, the
  // note (= issuereport.cut_body)
  function cutBody(body, limit = LIMIT, note = NOTE) {
    const enc = s => encodeURIComponent(s).length;
    if (enc(body) <= limit) return {text: body, cut: false};
    const tail = `\n\n…\n\n**${note}.**\n`;
    const budget = limit - enc(tail) - enc('```\n');
    const out = []; let used = 0, fence = false;
    for (const ln of body.split('\n')) {
      const n = enc(ln + '\n');
      if (used + n > budget) break;
      out.push(ln); used += n;
      if (ln.startsWith('```')) fence = !fence;
    }
    let text = out.join('\n');
    if (fence) text += '\n```';
    return {text: text + tail, cut: true};
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {cutBody, LIMIT, NOTE};   // (node tests)
  if (typeof document === 'undefined') return;

  const css = `
  .irdlg { border: 1px solid var(--line); border-radius: 12px; padding: 0; background: var(--surface); color: var(--ink);
    width: min(58rem, calc(100vw - 32px)); max-height: calc(100vh - 32px); box-shadow: 0 18px 50px rgba(0,0,0,.55); }
  .irdlg::backdrop { background: rgba(0,0,0,.55); }
  .irdlg form { margin: 0; padding: 16px 20px; display: flex; flex-direction: column; gap: 10px; max-height: calc(100vh - 34px); box-sizing: border-box; }
  .irdlg h2 { margin: 0; font-size: 16px; }
  .irdlg p { margin: 0; line-height: 1.45; }
  .irdlg .irwarn { border-left: 3px solid var(--warn, #c90); padding: 4px 10px; }
  .irdlg label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
  .irdlg input, .irdlg textarea { font: 12px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: var(--ink);
    background: var(--bg, transparent); border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; box-sizing: border-box; width: 100%; }
  .irdlg textarea { min-height: 14rem; height: 46vh; resize: vertical; white-space: pre; overflow: auto; }
  .irdlg .irmsg { min-height: 1.2em; }
  .irdlg .irb { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; }
  .warn.err .irerr { margin-left: 8px; }`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  const E = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const TIP = 'a report of this job for a new issue on GitHub: its error, log, settings, version and environment, with paths and names replaced; you read it before sending';

  function errHtml(j) {
    return j && j.status === 'failed' ? `<button type="button" class="irerr irbtn" title="${E(TIP)}">Report issue…</button>` : '';
  }
  function menuHtml(j) {
    return j ? `<button type="button" class="irbtn" id="irmenu" title="${E(TIP)}">Report issue…</button>` : '';
  }
  function wire(j) {
    document.querySelectorAll('.irbtn').forEach(b => b.onclick = ev => { ev.preventDefault(); open(j); });
  }

  // copying: the Clipboard API in a secure context, else the dialog's own text area selected (a modal dialog makes
  // everything outside it inert, so a helper outside it could not be selected)
  function copyFrom(ta, text) {
    const keep = ta.value, s0 = ta.selectionStart, s1 = ta.selectionEnd;
    if (text !== undefined && text !== keep) ta.value = text;
    ta.focus(); ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    if (ta.value !== keep) ta.value = keep;
    try { ta.setSelectionRange(s0, s1); } catch (e) { /* not focusable any more */ }
    return ok;
  }
  async function copyText(ta, text) {
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return true; } catch (e) { /* fall back */ }
    }
    return copyFrom(ta, text);
  }

  async function open(j) {
    const d = document.createElement('dialog');
    d.className = 'irdlg'; d.setAttribute('aria-label', 'Report issue');
    d.innerHTML = `<form method="dialog"><h2>Report issue: ${E(j.name.slice(0, 3))} ${E(j.type)}</h2>
      <p class="muted" id="ir_load">Collecting the report…</p></form>`;
    document.body.appendChild(d);
    d.addEventListener('close', () => d.remove());
    d.showModal();
    let r;
    try {
      r = await api('/api/project/issuereport?job=' + encodeURIComponent(j.name) + '&browser=' + encodeURIComponent(navigator.userAgent));
    } catch (e) {
      d.querySelector('form').innerHTML = `<h2>Report issue</h2><p class="err">${E(e.message)}</p>
        <div class="irb"><button type="button" class="quiet" value="close">Close</button></div>`;
      d.querySelector('[value=close]').onclick = () => d.close();
      return;
    }
    const limit = r.limit || LIMIT, note = r.cut_note || NOTE;
    d.querySelector('form').innerHTML = `<h2>Report issue: ${E(j.name.slice(0, 3))} ${E(j.type)}</h2>
      <p class="irwarn"><b>Read the text before sending it.</b> ${E((r.read_note || '').replace(/^Read the report before sending it\.\s*/, ''))}</p>
      ${r.private ? `<p class="muted">${E(r.private_note || 'Opening the issue needs access to the Celeris repository.')}</p>` : ''}
      <label>Title<input id="ir_title" type="text" spellcheck="false" value="${E(r.title)}"></label>
      <label>Report (Markdown; describe what you did under "What happened")<textarea id="ir_body" spellcheck="false">${E(r.body)}</textarea></label>
      <p class="irmsg muted" id="ir_msg"></p>
      <div class="irb"><button type="button" class="quiet" value="close">Close</button>
        <button type="button" id="ir_copy">Copy report</button>
        <button type="button" class="go" id="ir_open" title="opens GitHub's new-issue page with the title and the report filled in${r.private ? '; needs access to the Celeris repository' : ''}">Open issue on GitHub</button></div></form>`;
    const ta = d.querySelector('#ir_body'), ti = d.querySelector('#ir_title'), msg = d.querySelector('#ir_msg');
    const full = () => `# ${ti.value}\n\n${ta.value}`;
    const say = (t, bad) => { msg.textContent = t; msg.classList.toggle('err', !!bad); msg.classList.toggle('muted', !bad); };
    d.querySelector('[value=close]').onclick = () => d.close();
    d.querySelector('#ir_copy').onclick = async () => {
      const ok = await copyText(ta, full());
      say(ok ? 'Report copied to the clipboard.' : 'The browser did not allow copying: select the text in the box and press Ctrl+C (⌘C on a Mac).', !ok);
    };
    d.querySelector('#ir_open').onclick = async () => {
      const c = cutBody(ta.value, limit, note);
      if (c.cut) {                                     // the full text on the clipboard first: the issue says to paste it
        // execCommand first (synchronous: the click still counts as the user's for opening the page), then the API
        const ok = copyFrom(ta, full()) || await copyText(ta, full());
        if (!ok) { say('The report is too long for the link and the browser did not allow copying it: Copy report, or select the text and press Ctrl+C, then open the issue.', true); return; }
      }
      const url = `${r.new_issue}?title=${encodeURIComponent(ti.value)}&body=${encodeURIComponent(c.text)}`;
      window.open(url, '_blank', 'noopener');
      say(c.cut ? 'The report was too long for the link: GitHub shows the start of it, and the whole report is on the clipboard to paste over it.'
        : 'GitHub\'s new-issue page opened in a new tab.', false);
    };
    ti.focus();
  }

  window.CelerisIssue = {errHtml, menuHtml, wire, open, cutBody};
})();
