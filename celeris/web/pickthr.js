// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A picking job's threshold changed on the job itself (pickthreshold.py, POST /api/project/pickthreshold): the Pick /
// DeepPick / FilamentNet panel (dash.js thBar) and the TemplateMatch page (tm.js) share these pieces - what the job's
// threshold is now, whether a running job is still applying a change, the jobs that used the picks, and the choice
// when a finished job (an Extract) already cut particles from them.
(function () {
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const num = n => (n ?? 0).toLocaleString();
  const short = name => esc(String(name).slice(0, 3));
  const typeName = u => esc(u.type === 'Extract' ? 'Extract' : u.type);
  const text = (th, ice, digits = 3) => (th == null ? 'automatic' : (+th).toFixed(digits)) + (ice ? ` · P(ice) ≥ ${(+ice).toFixed(2)}` : '');
  const ago = t => { if (!t) return ''; const s = Date.now() / 1000 - t; return s < 90 ? 'just now' : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 86400 * 2 ? `${Math.round(s / 3600)} h ago` : new Date(t * 1000).toLocaleDateString(); };

  // a TemplateMatch job keeping by the false-discovery rate against its decoys (tmfdr) says so instead of a threshold
  const label = (ts, digits) => ts.threshold_by === 'fdr' ? `decoy FDR ${+(100 * (ts.fdr ?? 0.05)).toPrecision(3)} % (snr)` + (ts.min_ice ? ` · P(ice) ≥ ${(+ts.min_ice).toFixed(2)}` : '') : text(ts.threshold, ts.min_ice, digits);
  // the line under the Apply button: applied / being applied / what the jobs made from the picks keep
  function status(ts, digits) {
    if (!ts) return '';
    const out = [];
    const ap = ts.applied || {};
    const m = num(ts.micrographs), ms = ts.micrographs === 1 ? '' : 's';
    if (ts.pending && ts.running) out.push(`<span class="pts pend"><b>Saved: ${label(ts, digits)}.</b> The running job applies it before its next micrograph, to the ${m} micrograph${ms} picked so far and to every new one; the numbers here change then.</span>`);
    else if (ts.rev > 0 && !ts.pending) out.push(ts.running
      ? `<span class="pts ok">Threshold ${label(ts, digits)} (set ${ago(ts.changed_t)}): every micrograph picked so far (${m}) and every new one.</span>`
      : `<span class="pts ok">Threshold ${label(ts, digits)} applied to ${num(ap.n ?? ts.micrographs)} micrograph${(ap.n ?? ts.micrographs) === 1 ? '' : 's'} ${ago(ts.changed_t)}.</span>`);
    (ts.users || []).filter(u => u.started && u.type === 'Extract').forEach(u => {
      const live = u.running || u.live;
      out.push(`<span class="pts">${typeName(u)} <a href="#${short(u.name)}">${short(u.name)}</a> (${esc(u.status)}${u.live && !u.running ? ', Live stage' : ''})${u.micrographs != null ? ` has extracted ${num(u.micrographs)} micrograph${u.micrographs === 1 ? '' : 's'}` : ''}: ${live ? 'those keep their particles; the micrographs it extracts next use the threshold set here.' : 'it keeps its particles (cut with the picks it read).'}</span>`);
    });
    return out.join('');
  }

  // the choice when a finished job used the picks: the same job (its particles stay) or a new picking job
  function choiceHtml(d, what) {
    const us = (d.users || []).filter(u => u.started && !u.running && !u.live);
    const names = us.map(u => `${typeName(u)} ${short(u.name)}`).join(', ');
    const n = us.filter(u => u.micrographs != null).reduce((a, u) => a + u.micrographs, 0);
    return `<div class="ptchoice" role="alert"><p><b>${esc(names)}</b> ${us.length > 1 ? 'have' : 'has'} already used these picks${n ? ` (${num(n)} micrographs extracted)` : ''}.</p>
      <div class="ptbtns"><button class="you" data-c="here" title="the same job: its picks change; what ${esc(names)} made stays as it is, and micrographs extracted later (a resumed or Live Extract) use the new picks">Apply here · ${esc(names)} keeps its particles</button>
      <button data-c="new" title="a new ${esc(what)} job with these picks (no picking again), for a new Extract; this job stays as it is">Make a new ${esc(what)} job with this threshold</button>
      <button data-c="cancel">Cancel</button></div></div>`;
  }

  // POST a change; a refusal for a choice shows it in box and waits for the click. Resolves with the answer, or null
  async function apply(api, body, box, what) {
    let d = await api('/api/project/pickthreshold', body);
    if (!d.needs_choice) return d;
    if (!box) return null;
    box.innerHTML = choiceHtml(d, what);
    const c = await new Promise(res => box.querySelectorAll('button[data-c]').forEach(b => { b.onclick = () => res(b.dataset.c); }));
    box.innerHTML = '';
    if (c === 'cancel') return null;
    return api('/api/project/pickthreshold', Object.assign({}, body, {choice: c}));
  }

  window.CelerisPickThreshold = {status, choiceHtml, apply, text, label};
})();
