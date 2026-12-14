// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A result a "may be wrong" check flagged (review.py), on the job page and the job list: "May be wrong" with one
// sentence per reason - a warning, jobs made from it run as usual - and Mark as checked (the badge goes; audited). With
// the project's review gate on (a checkbox here, off by default) jobs made from a flagged result wait until it is
// marked as checked; such a held job says so, with Run anyway (its own gate off; audited). Uses dash.js's globals (esc,
// api, load, showJob).
'use strict';
window.CelerisReviewGate = (() => {
  // the job list: a tag on the row (webapp's rows: j.review {needs, accepted, held})
  function tag(j) {
    const r = j.review;
    if (!r) return '';
    if (r.needs) return '<span class="revtag" title="a check says this result may be wrong: open it for the reasons">may be wrong</span>';
    if (r.held && j.status === 'queued') return '<span class="revtag held" title="waits until its input is marked as checked (the project\'s review gate is on)">held</span>';
    return '';
  }
  // keyText of a queued job held for review
  function keyText(j) {
    const s = j.summary || {};
    return j.status === 'queued' && s.review_hold ? 'held for review' : '';
  }
  function html(j) {
    const r = j.review, s = j.summary || {};
    if (!r) return '';
    const reasons = ((s.review || {}).reasons || []);
    const gateOn = r.project_gate === true;
    if (r.flagged && j.status === 'finished') {
      const head = r.accepted ? 'Checked' : 'May be wrong';
      return `<div class="revbox ${r.accepted ? 'done' : ''}" role="${r.accepted ? 'note' : 'alert'}">
        <div class="revhd"><b>${head}</b> <span class="muted">${r.accepted
          ? 'marked as checked: a check had flagged it'
          : gateOn ? 'a check flagged it: jobs made from it wait until you mark it as checked (the project\'s review gate is on)'
          : 'a check flagged it: a warning, jobs made from it run as usual'}</span></div>
        <ul class="revlist">${reasons.map(x => `<li>${esc(x.text)}</li>`).join('')}</ul>
        <div class="revacts">${r.accepted ? '' : `<button id="revuse" class="go" title="you have checked this result: the flag's badge goes${gateOn ? ' and every job held on it starts' : ''} (recorded in the audit trail)">Mark as checked</button>`}
          <label class="muted" title="for this project: jobs made from a flagged result wait until it is marked as checked (off by default: flags are warnings)"><input type="checkbox" id="revgate" ${gateOn ? 'checked' : ''}> Hold jobs made from flagged results</label></div></div>`;
    }
    if (j.status === 'queued' && r.held) {
      return `<div class="revbox" role="status"><div class="revhd"><b>Held for review</b></div>
        <p>${esc(r.held)}</p>
        <div class="revacts"><button id="revrun" title="run this job although its input is flagged (recorded in the audit trail)">Run anyway</button></div></div>`;
    }
    if (['queued', 'waiting'].includes(j.status) && r.gate === false && gateOn) {
      return `<div class="revbox done" role="note"><div class="revhd"><b>Review gate off for this job</b> <span class="muted">it runs although an input is flagged</span></div>
        <div class="revacts"><button id="revgateon">Hold it again</button></div></div>`;
    }
    return '';
  }
  async function post(path, body, root) {
    try { await api(path, body); } catch (e) { alert(e.message); return; }
    if (typeof load === 'function') await load();
    if (typeof showJob === 'function') showJob(root);
  }
  function wire(el, j) {
    const q = id => el.querySelector('#' + id);
    if (q('revuse')) q('revuse').onclick = () => post('/api/project/review', {job: j.name, action: 'use_anyway'}, j.name);
    if (q('revrun')) q('revrun').onclick = () => post('/api/project/review', {job: j.name, action: 'gate_off'}, j.name);
    if (q('revgateon')) q('revgateon').onclick = () => post('/api/project/review', {job: j.name, action: 'gate_on'}, j.name);
    if (q('revgate')) q('revgate').onchange = e => post('/api/project/review/gate', {on: e.target.checked}, j.name);
  }
  return {tag, keyText, html, wire};
})();
