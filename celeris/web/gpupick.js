// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

/* A job form's GPU setting (dash.js jobForm: every field named gpus): one free GPU by default, several on request, each GPU
   with what it holds now, free ones first. The value stays in a hidden input f_gpus: "auto", "any:2", "all" or "0,2",
   read like any other field. Numbers are nvidia-smi's (/api/project/machine: the queue's GPUs). With a cluster lane in the
   form's Run on (compute.js CelerisRunOn) it shows what the cluster gives the job instead: the lane's GPUs per job under
   Where it runs is then the one number (the node uses every GPU it was given: cluster.node_gpus), with the lane's GPU
   survey; back on This machine the list returns. */
(function () {
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const REFRESH_MS = 8000;

  function html(id, v, choices) {
    const multi = (choices || []).some(c => c[0] === 'all');
    const cpu = (choices || []).find(c => c[0] === 'cpu');     // a job that may run on the CPU (PlaceMolecules: its default)
    return `<input type="hidden" id="${id}" value="${esc(v == null || v === '' ? 'auto' : v)}"><div class="gpick" data-multi="${multi ? 1 : 0}" data-cpu="${cpu ? esc(cpu[1]) : ''}" data-for="${id}"><p class="muted">reading the GPUs…</p></div>`;
  }

  function rows(m) {                       // the queue's GPUs, free first, then the most free memory
    const lk = m.locks && m.locks.on ? m.locks.gpus || [] : [];
    return (m.gpus || []).map(g => {
      const L = lk.find(x => x.index === g.index), holders = L ? L.holders || [] : [], foreign = L ? L.foreign || [] : [];
      const who = holders.map(h => h.what).concat(foreign.map(f => `${f.name}${f.user ? ' of ' + f.user : ''}`));
      const used = g.total_gb != null && g.free_gb != null ? g.total_gb - g.free_gb : 0;
      const taken = used >= 4 && used >= 0.15 * g.total_gb;      // a program not in the ledger (gpulock's rule)
      const busy = g.jobs > 0 || who.length > 0 || taken, out = !!(L && L.excluded);
      return {...g, who, busy, out, free: !busy && !out};
    }).sort((a, b) => a.out - b.out || a.busy - b.busy || (b.free_gb || 0) - (a.free_gb || 0) || a.index - b.index);
  }

  const parse = v => {
    const s = String(v || 'auto').replace(/\s/g, '').toLowerCase();
    if (s === 'auto' || s === '') return {mode: 'one', named: []};
    if (s === 'cpu') return {mode: 'one', named: [], cpu: true};
    if (s === 'all') return {mode: 'all', named: []};
    const any = s.match(/^any:(\d+)$/);
    if (any) return {mode: 'several', count: +any[1], named: []};
    const named = s.split(/[,;]/).filter(Boolean).map(Number);
    return {mode: named.length > 1 ? 'several' : 'one', named};
  };

  const memText = g => g.free_gb == null ? '' : `${g.free_gb.toFixed(1)} of ${(g.total_gb || 0).toFixed(1)} GB free`;
  const stateText = g => g.out ? 'left out' : g.who.length ? `busy: ${g.who.join(', ')}` : g.jobs > 0 ? `busy: ${g.jobs} job${g.jobs > 1 ? 's' : ''}` : g.busy ? 'busy: memory in use' : 'free';

  function row(g, type, checked, nm) {
    return `<label class="gprow${g.free ? '' : ' gpbusy'}"><input type="${type}" name="${nm}" value="${g.index}" ${checked ? 'checked' : ''} ${g.out ? 'disabled' : ''}>
      <span class="gpnum">GPU ${g.index}</span><span class="gpname">${esc(g.name || '')}</span><span class="gpmem">${esc(memText(g))}</span><span class="gpstate">${esc(stateText(g))}</span></label>`;
  }

  function render(box, input, m) {
    if (m) box._m = m;
    const cl = window.CelerisRunOn && CelerisRunOn.lane();   // a cluster lane in Run on: the cluster gives the GPUs (compute.js)
    if (cl) { box.innerHTML = CelerisRunOn.gpuHtml(); box._cluster = true; return; }
    box._cluster = false;
    m = box._m;
    if (!m) { box.innerHTML = '<p class="muted">reading the GPUs…</p>'; return; }
    const list = rows(m), multi = box.dataset.multi === '1', st = parse(input.value), nm = 'gp_' + input.id;
    if (box._several && st.named.length) st.mode = 'several';   // one ticked GPU is still the Several view
    if (m.kind === 'cpu' || !list.length) {        // (m.no_gpu: no GPU here and cluster lanes - GPU jobs wait here)
      box.innerHTML = m.no_gpu && !(box.dataset.cpu && input.value === 'cpu')
        ? '<p class="muted">No GPU here. Jobs that require a GPU will wait. Choose a cluster lane under Run on.</p>'
        : '<p class="muted">No GPU here: the job runs on the CPU.</p>';
      return;
    }
    const free = list.filter(g => g.free), usable = list.filter(g => !g.out);
    const missing = st.named.filter(i => !list.some(g => g.index === i));
    const warn = [];
    if (missing.length) warn.push(`GPU ${missing.join(', ')} is not one of this queue's GPUs (${list.map(g => g.index).sort((a, b) => a - b).join(', ')}): the job would fail. Choose again.`);
    const cnt = st.named.length ? st.named.length : st.count || 2;
    if (st.mode === 'several' && !st.named.length && st.count > usable.length) warn.push(`The queue has only ${usable.length} GPU${usable.length > 1 ? 's' : ''}.`);
    const taken = st.named.filter(i => { const g = list.find(x => x.index === i); return g && !g.free; });
    if (taken.length) warn.push(`GPU ${taken.join(', ')} is busy now: the job waits until it is free.`);
    if (st.mode === 'several' && !st.named.length && st.count > free.length && st.count <= usable.length) warn.push(`${free.length} free now: the job waits until ${st.count} are.`);
    const seg = multi && list.length > 1 ? `<div class="gpseg" role="radiogroup" aria-label="How many GPUs">${[['one', 'One GPU'], ['several', 'Several'], ['all', 'All free']].map(([k, l]) =>
      `<button type="button" role="radio" aria-checked="${st.mode === k}" class="${st.mode === k ? 'on' : ''}" data-m="${k}">${l}</button>`).join('')}</div>` : '';
    let body = '';
    if (st.mode === 'one') {
      const next = free[0];
      body = (box.dataset.cpu ? `<label class="gprow gpany"><input type="radio" name="${nm}" value="cpu" ${st.cpu ? 'checked' : ''}><span class="gpnum">CPU</span><span class="gpname">${esc(box.dataset.cpu)}</span></label>` : '') +
        `<label class="gprow gpany"><input type="radio" name="${nm}" value="auto" ${st.named.length || st.cpu ? '' : 'checked'}><span class="gpnum">Any free GPU</span><span class="gpname">${next ? `now GPU ${next.index}${next.free_gb != null ? `, ${next.free_gb.toFixed(1)} GB free` : ''}` : 'none free now: the job waits for one'}</span></label>` +
        list.map(g => row(g, 'radio', st.named[0] === g.index, nm)).join('');
    } else if (st.mode === 'several') {
      body = `<div class="gpcount"><label>How many <input type="number" class="gpn" min="2" max="${usable.length}" step="1" value="${cnt}" ${st.named.length ? 'disabled' : ''}></label>
        <span class="muted">${st.named.length ? 'these GPUs' : 'any free ones, or tick the ones you want'}</span></div>` +
        list.map(g => row(g, 'checkbox', st.named.includes(g.index), nm)).join('');
    } else {
      body = `<p class="gpnote">Every GPU free when the job starts: now ${free.length ? free.map(g => g.index).sort((a, b) => a - b).join(', ') : 'none'}. Other jobs ready to run keep one each.</p>` +
        list.map(g => `<div class="gprow${g.free ? '' : ' gpbusy'}"><span class="gpnum">GPU ${g.index}</span><span class="gpname">${esc(g.name || '')}</span><span class="gpmem">${esc(memText(g))}</span><span class="gpstate">${esc(stateText(g))}</span></div>`).join('');
    }
    box.innerHTML = seg + body + warn.map(w => `<p class="gpwarn">${esc(w)}</p>`).join('');
  }

  function set(box, input, v) {
    input.value = v;
    input.dispatchEvent(new Event('input', {bubbles: true}));
    render(box, input, box._m);
  }

  function wireBox(box) {
    const input = document.getElementById(box.dataset.for);
    if (!input) return;
    box.addEventListener('click', e => {
      const go = e.target.closest('.gpgo');
      if (go) {                            // on a cluster lane: GPUs per job under Where it runs is the one number
        e.preventDefault();
        const g = document.getElementById('ro_gpus');
        if (g) { g.scrollIntoView({behavior: 'smooth', block: 'center'}); g.focus(); }
        return;
      }
      const b = e.target.closest('.gpseg button');
      if (!b) return;
      const n = Math.min(2, (box._m.gpus || []).length);
      box._several = b.dataset.m === 'several';
      set(box, input, b.dataset.m === 'one' ? 'auto' : b.dataset.m === 'all' ? 'all' : `any:${n}`);
    });
    box.addEventListener('change', e => {
      const t = e.target;
      if (t.classList.contains('gpn')) { set(box, input, `any:${Math.max(1, +t.value || 2)}`); return; }
      if (t.type === 'radio') { set(box, input, t.value); return; }
      if (t.type === 'checkbox') {
        box._several = true;
        const on = [...box.querySelectorAll('input[type=checkbox]:checked')].map(x => +x.value).sort((a, b) => a - b);
        const count = box.querySelector('.gpn');
        set(box, input, on.length ? on.join(',') : `any:${Math.max(2, count ? +count.value || 2 : 2)}`);
      }
    });
    box._several = parse(input.value).mode === 'several';
    input.addEventListener('input', () => render(box, input));
    const onLane = () => { if (box.isConnected) render(box, input); else document.removeEventListener('celeris-runon', onLane); };
    document.addEventListener('celeris-runon', onLane);      // Run on / GPUs per job changed (compute.js wireRunOn)
    const read = async () => {
      if (!box.isConnected) return;
      if (!box.contains(document.activeElement) || !box._m) {
        try {
          const m = await api('/api/project/machine');
          if (box.isConnected) render(box, input, m);
        } catch (e) {                      // no list: the plain field, as before
          if (!box._m && !box._cluster) { input.type = 'text'; box.innerHTML = `<p class="gpwarn">Could not read the GPUs (${esc(e.message)}): give "auto", "all" or numbers such as 0,2.</p>`; return; }
        }
      }
      setTimeout(read, REFRESH_MS);
    };
    read();
  }

  window.CelerisGpuPick = {html, wire: root => (root || document).querySelectorAll('.gpick:not([data-wired])').forEach(b => { b.dataset.wired = 1; wireBox(b); }), parse};
})();
