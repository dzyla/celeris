// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The resource monitor (/api/project/monitor, monitor.py): a small indicator in the header (this machine's GPUs and
// CPU, the last two minutes as sparklines; a click opens Project > Compute & storage) and, on that page, the live
// Resources card (per GPU: use, memory, temperature, power, the jobs on it; CPU, memory, load, free disk) and the jobs
// on cluster lanes (the scheduler's state, wait, node, and the node's GPUs / CPU / memory as its node runner sampled
// them). Polls only while the page is visible: the header every 6 s (brief), the Compute page every 3 s.
// Uses dash.js's globals ($, api, esc) when present.
(function () {
  'use strict';
  const q = s => document.querySelector(s);
  const E = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const get = async u => { if (typeof api === 'function') return api(u); const r = await fetch(u); if (!r.ok) throw new Error(r.statusText); return r.json(); };
  const pct = v => typeof v === 'number' ? Math.round(v) + '%' : '–';
  const gb = v => typeof v === 'number' ? (v >= 100 ? v.toFixed(0) : v.toFixed(1)) : '–';
  const size = v => typeof v === 'number' && v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)} TB` : `${gb(v)} GB`;   // (a disk: 279777 GB = 280 TB)
  const dur = s => typeof s !== 'number' ? '–' : s < 90 ? Math.round(s) + ' s' : s < 5400 ? Math.round(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h';
  const level = v => typeof v !== 'number' ? '' : v >= 90 ? 'hot' : v >= 50 ? 'warm' : '';
  // a sparkline of values (0..max) as an inline SVG
  function spark(vals, max, cls = '', w = 90, h = 22) {
    const v = vals.map(x => typeof x === 'number' ? x : null);
    if (v.filter(x => x != null).length < 2) return `<svg class="msp ${cls}" viewBox="0 0 ${w} ${h}" aria-hidden="true"></svg>`;
    const n = v.length, X = i => (i / Math.max(n - 1, 1) * w).toFixed(1), Y = x => (h - 1 - (h - 2) * Math.min(1, Math.max(0, x / (max || 1)))).toFixed(1);
    let d = '', on = false;
    v.forEach((x, i) => { if (x == null) { on = false; return; } d += `${on ? 'L' : 'M'}${X(i)} ${Y(x)}`; on = true; });
    const first = v.findIndex(x => x != null), last = n - 1 - [...v].reverse().findIndex(x => x != null);
    return `<svg class="msp ${cls}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true"><path class="a" d="${d}L${X(last)} ${h}L${X(first)} ${h}Z"/><path class="l" d="${d}"/></svg>`;
  }
  const bar = (v, max, cls = '') => `<span class="mbar ${cls}"><span style="width:${Math.min(100, 100 * (v || 0) / (max || 1)).toFixed(1)}%"></span></span>`;

  // ---------------------------------------------------------------- the header's indicator
  let hdTimer = 0;
  function header() {
    const pulse = q('#pulse');
    if (!pulse || q('#monhd')) return;
    const b = document.createElement('button');
    b.id = 'monhd'; b.className = 'monhd'; b.type = 'button'; b.title = 'this machine\'s GPUs and CPU (click: Compute & storage)';
    b.innerHTML = '<span class="muted">GPU …</span>';
    pulse.before(b);
    b.onclick = () => { if (typeof computePage === 'function') computePage().then(() => { const r = q('#csmonh'); if (r) r.scrollIntoView({block: 'start'}); }); };
    const tick = async () => {
      clearTimeout(hdTimer);
      const noProject = typeof PROJECT !== 'undefined' && !PROJECT;      // (the route answers for an open project only)
      if (noProject) b.innerHTML = '<span class="muted">GPU –</span>';
      else if (!document.hidden) {
        try { drawHeader(b, await get('/api/project/monitor?brief=1')); } catch (e) { b.innerHTML = '<span class="muted">GPU –</span>'; }
      }
      hdTimer = setTimeout(tick, 6000);
    };
    document.addEventListener('visibilitychange', () => { if (!document.hidden) tick(); });
    tick();
  }
  function drawHeader(b, d) {
    const L = d.last || {}, G = L.gpus || [], H = d.history || [];
    const gpus = G.map((g, i) => `<span class="mg ${level(g.util)}" title="${E(gname(g))}: ${pct(g.util)} busy, ${gb(g.mem_used_gb)} of ${gb(g.mem_total_gb)} GB${typeof g.temp_c === 'number' ? ', ' + g.temp_c + ' °C' : ''}${(g.jobs || []).length ? ' · ' + g.jobs.map(x => E(x.job)).join(', ') : ''}${g.slots ? ` · ${g.slots.used} of ${g.slots.limit} job slots on this GPU in use${g.slots.holders.length ? ': ' + g.slots.holders.map(h => E(h.what)).join(', ') : ''}${g.slots.foreign.length ? ' · another program: ' + g.slots.foreign.map(f => E(f.name)).join(', ') : ''}` : ''}">
        ${spark(H.map(h => (h.gpu[i] || [])[0]), 100, 'u', 46, 18)}${G.some(x => x.vendor !== g.vendor) ? `<small class="mvend ${E(g.vendor || '')}">${E(vend(g).slice(0, 5))}</small>` : ''}<b>${pct(g.util)}</b><small>${gb(g.mem_used_gb)}/${gb(g.mem_total_gb)} GB${g.slots && g.slots.used ? ` · ${g.slots.used} of ${g.slots.limit} job${g.slots.limit === 1 ? '' : 's'}` : ''}</small></span>`).join('');
    const busy = G.reduce((m, g) => Math.max(m, typeof g.util === 'number' ? g.util : 0), 0);
    const sum = G.length > 1 ? `<span class="mg sum ${level(busy)}" title="${G.length} GPUs, the busiest ${pct(busy)} (click: each GPU)"><small>${G.length} GPUs</small><b>${pct(busy)}</b></span>` : '';
    b.innerHTML = (G.length ? `<small class="mgl">${G.length > 1 ? 'GPUs' : 'GPU'}</small>` + gpus + sum : '<span class="muted">no GPU</span>') +
      `<span class="mg c ${level(L.cpu)}" title="CPU ${pct(L.cpu)} busy of ${d.cpus} cores; memory ${gb(L.mem_used_gb)} of ${gb(L.mem_total_gb)} GB"><small>CPU</small><b>${pct(L.cpu)}</b></span>`;
    fitHeader(b);
  }
  // the header keeps every button in the window and nothing in it cut to a fragment (the project block clips what
  // does not fit, the queue status never shrinks): steps in order until it fits - the indicator's memory text, the
  // version unless it has news (hd2), the indicator's lines, one cell for all GPUs, "2 projects open" -> "2" (hd1),
  // Jump to's keys and a long sample name (hd3), the CPU cell. The path gives way before any of them (it shrinks first)
  // and goes when too little of it is left to read (hd0). Not h0-h3: the heading class .h2 (a 10 px
  // bottom margin) took the header too, pushed the page down 10 px and made the window scroll.
  const TIERS = ['t1', 't2', 't3', 't4'], HTIERS = ['hd0', 'hd1', 'hd2', 'hd3'], PATH_MIN = 90;
  const STEPS = [['b', 't1'], ['top', 'hd2'], ['b', 't2'], ['b', 't3'], ['top', 'hd1'], ['top', 'hd3'], ['b', 't4']];
  const clipped = el => !!el && el.getClientRects().length > 0 && el.scrollWidth > el.clientWidth + 1;
  function fitHeader(b) {
    const top = b.closest('header') || b.parentElement;
    if (!top || !b.isConnected) return;
    watchHeader();
    b.classList.remove(...TIERS); top.classList.remove(...HTIERS);
    const proj = top.querySelector('.proj'), pulse = top.querySelector('#pulse');
    const over = () => top.scrollWidth > top.clientWidth + 1 || clipped(proj) || clipped(pulse);
    for (const [w, t] of STEPS) { if (!over()) break; (w === 'b' ? b : top).classList.add(t); }
    const path = proj && proj.querySelector('.path');
    if (path && path.textContent && path.clientWidth < PATH_MIN) top.classList.add('hd0');
  }
  let fitT = 0, fitObs = null;
  const refit = () => { clearTimeout(fitT); fitT = setTimeout(() => { const b = q('#monhd'); if (b) fitHeader(b); }, 150); };
  window.addEventListener('resize', refit);
  // the header's other parts change too (queue status, project path, sample chip, page links): fit again when they do,
  // not only when the monitor redraws (the page scrolled sideways for a few seconds after opening Results)
  const watchHeader = () => {
    const top = q('#monhd') && q('#monhd').closest('header');
    if (!top || fitObs || !window.MutationObserver) return;
    fitObs = new MutationObserver(muts => { const b = q('#monhd'); if (b && muts.some(m => !b.contains(m.target))) refit(); });   // (its own redraws fit already)
    fitObs.observe(top, {childList: true, subtree: true, characterData: true});
  };

  // ---------------------------------------------------------------- Compute & storage: this machine, cluster jobs
  let pgTimer = 0;
  function page(local, lanes) {
    clearTimeout(pgTimer);
    const tick = async () => {
      if (!document.contains(local)) return;                      // the page was left
      if (!document.hidden) {
        try { const d = await get('/api/project/monitor'); drawLocal(local, d); if (lanes) drawLanes(lanes, d); }
        catch (e) { local.innerHTML = `<p class="err">${E(e.message)}</p>`; }
      }
      pgTimer = setTimeout(tick, 3000);
    };
    tick();
  }
  // a device's vendor tag and its own number: two vendors both have a device 0
  const VEND = { nvidia: 'NVIDIA', intel: 'Intel', amd: 'AMD', apple: 'Apple' };
  const vend = g => g.vendor ? (VEND[g.vendor] || g.vendor) : '';
  const gname = g => `${vend(g) ? vend(g) + ' ' : ''}GPU ${g.index} ${g.name}`;
  function drawLocal(el, d) {
    const L = d.last || {}, G = L.gpus || [], H = d.history || [];
    const span = H.length > 1 ? H[H.length - 1].t - H[0].t : 0;
    const gpuRows = G.map((g, i) => `<tr><td>${vend(g) ? `<span class="mvend ${E(g.vendor)}">${E(vend(g))}</span> ` : ''}<b>${g.index}</b> ${E(g.name)}</td>
        <td>${bar(g.util, 100, level(g.util))}<span class="mv">${pct(g.util)}</span>${spark(H.map(h => (h.gpu[i] || [])[0]), 100, 'u')}</td>
        <td>${bar(g.mem_used_gb, g.mem_total_gb, level(100 * (g.mem_used_gb || 0) / (g.mem_total_gb || 1)))}<span class="mv">${gb(g.mem_used_gb)} / ${gb(g.mem_total_gb)} GB</span>${spark(H.map(h => (h.gpu[i] || [])[1]), g.mem_total_gb, 'm')}</td>
        <td>${typeof g.temp_c === 'number' ? g.temp_c + ' °C' : '–'}</td><td>${typeof g.power_w === 'number' ? Math.round(g.power_w) + (g.power_limit_w ? ' / ' + Math.round(g.power_limit_w) : '') + ' W' : '–'}</td>
        <td>${(g.jobs || []).length ? g.jobs.map(x => `<a href="#${E(x.job.slice(0, 3))}" title="${E(x.type)}${x.pid ? ', process ' + x.pid : ''}">${E(x.job)}</a>${x.mem_gb ? ` <span class="muted">${gb(x.mem_gb)} GB</span>` : ''}`).join('<br>')
          : g.procs ? `<span class="muted">${g.procs} other process${g.procs > 1 ? 'es' : ''}</span>` : g.procs_known === false ? '<span class="muted">per-process use not available</span>' : '<span class="muted">none</span>'}${g.slots ? `<br><span class="muted">slots ${g.slots.used} of ${g.slots.limit}${g.slots.excluded ? ', left out' : ''}</span>${g.slots.holders.map(h => `<br><span class="muted">${E(h.what)}</span>`).join('')}${g.slots.foreign.map(f => `<br><span class="err">${E(f.name)}${f.user ? ' of ' + E(f.user) : ''}, ${gb(f.mem_gb)} GB</span>`).join('')}` : ''}</td></tr>`).join('');
    const disks = (d.disks || []).map(k => `<span title="${E(k.path)}"><b>${E(k.label)}</b> ${size(k.free_gb)} free of ${size(k.total_gb)}</span>`).join(' · ');
    el.innerHTML = `${G.length ? `<table class="mtab"><tr><td>GPU</td><td>Busy</td><td>Memory</td><td>Temp.</td><td>Power</td><td>Jobs</td></tr>${gpuRows}</table>`
        : '<p class="muted">No GPU detected on this machine.</p>'}
      <div class="mcpu"><div><span class="ml">CPU</span>${bar(L.cpu, 100, level(L.cpu))}<span class="mv">${pct(L.cpu)} of ${d.cpus} cores</span>${spark(H.map(h => h.cpu), 100, 'u')}</div>
        <div><span class="ml">Memory</span>${bar(L.mem_used_gb, L.mem_total_gb)}<span class="mv">${gb(L.mem_used_gb)} / ${gb(L.mem_total_gb)} GB</span>${spark(H.map(h => h.mem), L.mem_total_gb, 'm')}</div>
        <div><span class="ml">Load</span><span class="mv">${(L.load || []).join(' · ') || '–'}</span><span class="muted">(1, 5, 15 min)</span></div>
        ${disks ? `<div><span class="ml">Disk</span><span class="mv">${disks}</span></div>` : ''}</div>
      <p class="help cshelp">Sampled every ${d.interval_s} s while this page or the header shows it${span ? `; the lines: the last ${dur(span)}` : ''}. Jobs on a GPU: the queue's jobs whose processes nvidia-smi lists there (or, where it lists none, as under WSL, the GPUs the queue gave them).</p>`;
  }
  function drawLanes(el, d) {
    const ls = d.lanes || [];
    if (!ls.length) { el.innerHTML = '<p class="muted">No job of this project is on a cluster now.</p>'; return; }
    el.innerHTML = ls.map(l => `<div class="vcard mlane"><h3>${E(l.lane)} <span class="muted">${E(l.kind || '')}${l.poll_s ? ` · asked every ${l.poll_s} s` : ''}</span></h3>
      <table class="mtab"><tr><td>Job</td><td>State</td><td>Waited</td><td>Running</td><td>Node</td><td>Its GPUs</td><td>CPU / memory</td></tr>${l.jobs.map(x => {
        const S = x.samples || [], s = S[S.length - 1] || null, G = (s && s.gpus) || [];
        const gpus = G.length ? G.map((g, i) => `<div class="mng" title="${E(g.name)}${typeof g.temp_c === 'number' ? ', ' + g.temp_c + ' °C' : ''}${typeof g.power_w === 'number' ? ', ' + Math.round(g.power_w) + ' W' : ''}"><span class="mv">${vend(g) ? E(vend(g)) + ' ' : ''}${g.index}: ${pct(g.util)} · ${gb(g.mem_used_gb)}/${gb(g.mem_total_gb)} GB</span>${spark(S.map(t => ((t.gpus || [])[i] || {}).util), 100, 'u', 60, 16)}</div>`).join('')
          : s ? '<span class="muted">none seen</span>' : '<span class="muted">–</span>';
        const cpu = s ? `<div><span class="mv">job ${typeof s.job_cores === 'number' ? s.job_cores.toFixed(1) : '–'} of ${x.host_cpus || '?'} cores · node load ${(s.load || [])[0] ?? '–'}</span>${spark(S.map(t => t.job_cores), x.host_cpus || 1, 'u', 60, 16)}</div>
            <div><span class="mv">job ${gb(s.job_mem_gb)} GB · node ${gb(s.mem_used_gb)}/${gb(s.mem_total_gb)} GB</span></div>
            <div class="muted">sampled ${dur(d.now - s.t)} ago</div>` : '<span class="muted">no sample yet</span>';
        return `<tr><td><a href="#${E(x.job.slice(0, 3))}">${E(x.job)}</a>${x.chain.length ? `<div class="muted">with ${x.chain.map(E).join(', ')}</div>` : ''}${x.cluster_id ? `<div class="muted">cluster job ${E(x.cluster_id)}</div>` : ''}</td>
          <td><span class="mst ${E(x.state)}">${E(x.state)}</span>${x.where ? `<div class="muted">${E(x.where)}</div>` : ''}${x.note ? `<div class="err">${E(x.note)}</div>` : ''}</td>
          <td>${dur(x.wait_s)}</td><td>${dur(x.run_s)}</td><td>${E(x.node || '–')}</td><td>${gpus}</td><td>${cpu}</td></tr>`;
      }).join('')}</table></div>`).join('') +
      '<p class="help cshelp">The scheduler is asked at most every lane\'s poll interval; a running job\'s node writes its GPUs, CPU and memory (and the job\'s own share) into the job folder every 30 s, so nobody logs in to the node.</p>';
  }
  window.CelerisMonitor = {header, page, spark};
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', header); else header();
})();
