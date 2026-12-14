// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Learn: a step panel beside the real job pages, and the Tutorials page that starts a tutorial dataset
// The panel lives outside #main (job pages redraw #main all the time): it reads the page on screen
// from dash.js's globals (current, jobs, types) and never changes how a job page works. Lessons: celeris/learn.py.
'use strict';
window.CelerisLearn = (() => {
  let data = null, viewing = null, timer = null, lastKey = '', lastScr = null;
  let pin = null;     // a step chosen while another job's page stays on screen (a lesson without a job): until the page changes
  const box = $('#learn'), wrap = document.querySelector('.wrap');
  // under 900 px of window the panel is a sheet at the window's foot that starts folded to its handle on every page load
  // (it covered half the page); opening it there is this page's choice, not the folded state kept for wide windows
  const sheetMQ = window.matchMedia ? window.matchMedia('(max-width: 900px)') : null;
  const sheet = () => !!(sheetMQ && sheetMQ.matches);
  let sheetOpen = false;
  if (sheetMQ) { const re = () => { lastKey = ''; render(); }; if (sheetMQ.addEventListener) sheetMQ.addEventListener('change', re); else sheetMQ.addListener(re); }
  const gb = b => b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : Math.round(b / 1e6) + ' MB';
  const mins = s => s >= 5400 ? (s / 3600).toFixed(1) + ' h' : s >= 90 ? Math.round(s / 60) + ' min' : Math.round(s) + ' s';
  const tname = t => (types[t] || {}).name || t;
  const steps = () => (data && data.steps) || [];
  const chain = () => (data && data.tutorial && data.tutorial.chain) || {};
  const stagesOf = st => (st.stages && st.stages.length ? st.stages : [st.stage]).filter(Boolean);
  const MODES = {spa: 'Single particle (SPA)', helical: 'Helical filaments', sta: 'Tomography / subtomogram averaging (STA)'};
  const SHORT = {spa: 'SPA', helical: 'Helical', sta: 'STA'};
  const ROUTE = {spa: 'single particles', helical: 'helical filaments', sta: 'tomography'};
  // a project's route: a tutorial's is its dataset's; another project's is chosen once in the panel (learn.json mode)
  const choosing = () => !!(data && !data.tutorial && !data.mode);
  const live = j => j.status !== 'deleted';
  const guessMode = () => jobs.some(j => /^Tomo/.test(j.type) && live(j)) ? 'sta'
    : jobs.some(j => /^(Helical|Filament)/.test(j.type) && live(j)) ? 'helical' : 'spa';
  // the job a step is about: the route's own, unless it is gone or failed and a newer one of its type exists
  function jobOf(st) {
    if (!st || !st.type) return null;
    // a step over several stages (four extractions): the one on screen, else the latest of them that has started
    const mine = stagesOf(st).map(s => chain()[s] && jobs.find(j => j.name === chain()[s])).filter(Boolean);
    const scr = current && mine.find(j => j.name === current);
    const started = [...mine].reverse().find(j => !['queued', 'failed', 'cancelled', 'deleted'].includes(j.status));
    const own = (scr || started || mine[0] || {}).name || chain()[st.stage], m = own && jobs.find(j => j.name === own);
    // another job of the type, but not the route's job of another stage (the final refinement is not the first map's)
    const others = new Set(Object.entries(chain()).filter(([k]) => !stagesOf(st).includes(k)).map(([, v]) => v));
    const newer = [...jobs].reverse().find(j => j.type === st.type && !others.has(j.name) && !['deleted', 'failed', 'cancelled'].includes(j.status));
    if (m && !['failed', 'cancelled'].includes(m.status)) return m;
    return newer || m || null;
  }
  const lessonOf = t => steps().find(x => x.type === t || (x.also || []).includes(t));
  // the lesson of a job: the step whose stage it is on the route (a type can serve several stages: four Extract tilt
  // stacks, four refinements in the tomography route), else the first lesson of its type
  // (outside a tutorial there is no chain: the step being read keeps its lesson when the job on screen is of its type)
  const lessonFor = j => j && (steps().find(x => stagesOf(x).some(s => chain()[s] === j.name))
    || (!Object.keys(chain()).length && steps().find(x => x.id === viewing && x.type === j.type))
    || lessonOf(j.type));
  const onScreen = () => current && jobs.find(j => j.name === current);
  function shownStep() {
    if (pin && pin.on === current) { const p = steps().find(x => x.id === pin.id); if (p) return p; }
    pin = null;
    const j = onScreen();
    if (j) { const s = lessonFor(j); if (s) return s; }
    return steps().find(x => x.id === viewing) || steps().find(x => x.id === data.state.step) || steps()[0];
  }
  const save = v => { Object.assign(data.state, v); return api('/api/project/learn', v).catch(() => {}); };
  function statusLine(st, j) {
    if (st.id === 'data') return '';
    if (!j) return st.type ? `<div class="learnst muted">No ${esc(tname(st.type))} job in this project yet.${st.make ? '' : ' Start one with New job.'}</div>` : '';
    const n = j.name.slice(0, 3);
    const w = {finished: 'finished', running: 'running now', queued: 'queued: it runs when its inputs are done', waiting: 'waiting for you', failed: 'failed: open its Log, then Restart', cancelled: 'stopped: Restart it from its page'}[j.status] || j.status;
    return `<div class="learnst ${esc(j.status)}"><span class="dot ${esc(j.status)} ${j.status === 'running' ? 'pulse' : ''}"></span><a href="#${esc(n)}" data-learnjob="${esc(j.name)}">${esc(tname(j.type))} ${esc(n)}</a> ${esc(w)}</div>`;
  }
  function downloadCard() {
    const d = data.download, t = data.tutorial;
    if (!t) return '';
    if (!d) return `<div class="learnst">Not started. <button id="learnresume">Download</button></div>`;
    const pct = d.bytes_total ? Math.min(100, 100 * d.bytes_done / d.bytes_total) : 0;
    const phase = d.phase === 'extract' ? `Unpacking ${gb(d.check_done || 0)} of ${gb(d.check_total || 0)}` :
      d.state === 'running' ? `${gb(d.bytes_done || 0)} of ${gb(d.bytes_total)}${d.speed_mb_s ? `, ${d.speed_mb_s.toFixed(1)} MB/s` : ''}${d.eta_s ? `, about ${mins(d.eta_s)} left` : ''}` :
      d.state === 'stopped' ? `Stopped at ${gb(d.bytes_done || 0)} of ${gb(d.bytes_total)}. Nothing is lost.` :
      d.state === 'failed' ? esc(d.error) : ['done', 'downloaded'].includes(d.state) ? `All ${gb(d.bytes_total)} here and checked.` : esc(d.state);
    return `<div class="learndl"><div class="learnbar" role="progressbar" aria-valuenow="${Math.round(pct)}" aria-valuemin="0" aria-valuemax="100"><i style="width:${pct}%"></i></div>
      <div class="learnst ${d.state === 'failed' ? 'failed' : ''}">${phase}</div>
      ${d.state === 'running' ? '<button id="learnstop">Stop</button>' : ''}${['stopped', 'failed'].includes(d.state) ? '<button class="go" id="learnresume">Continue</button>' : ''}</div>`;
  }
  function factsCard() {
    const t = data.tutorial;
    if (!t) return '';
    const p = t.params, dose = p.dose_per_tilt ? `${p.dose_per_tilt} e/Å² per tilt` : p.dose_total ? `${p.dose_total} e/Å²` : '';
    const kv = [`${p.apix} Å/px${p.bin ? ` (binned ${p.bin})` : ''}`, `${p.kv} kV`, p.cs_mm ? `Cs ${p.cs_mm} mm` : '', dose].filter(Boolean).join(', ');
    return `<dl class="learnfacts"><dt>Data</dt><dd><a href="${esc(t.empiar_url)}" target="_blank" rel="noopener">${esc(t.empiar)}</a>: ${esc(t.source)}</dd>
      <dt>Microscope</dt><dd>${esc(kv)}. ${esc(t.params_source)}.</dd><dt>Symmetry</dt><dd>${esc(t.sym)}: ${esc(t.sym_note)}. A setting from the literature, not detected by the app.</dd>
      ${t.note ? `<dt>Other ways to get the files</dt><dd>${esc(t.note)}</dd>` : ''}</dl>`;
  }
  function body(st) {
    const j = jobOf(st), dset = data.tutorial && data.tutorial.name, tried = data.state.tried || [];
    const scr = onScreen();
    const off = scr && j && scr.type === st.type && scr.name !== j.name
      ? `<div class="learnnote">You are on ${esc(scr.name.slice(0, 3))}, another job of this type. The lesson is the same; the route goes on from <a href="#${esc(j.name.slice(0, 3))}" data-learnjob="${esc(j.name)}">${esc(j.name.slice(0, 3))}</a>.</div>` : '';
    const lookup = (st.look || []).map((l, i) => `<li>${esc(l.text)}${l.sel ? ` <button class="quiet learnshow" data-sel="${esc(l.sel)}" data-i="${i}">Show me</button>` : ''}</li>`).join('');
    const meas = st.measured || '';   // (only on a tutorial's own data: learn.py)
    const tr = st.try;
    const trk = st.id + ':try';
    return `<h2 tabindex="-1" id="learntitle">${esc(st.title)}</h2>
      ${st.id === 'data' ? downloadCard() + factsCard() : statusLine(st, j)}${off}
      ${st.you && j && j.status === 'waiting' ? `<div class="learnyou"><b>Your turn.</b> ${esc(st.you)}</div>` : ''}
      <p>${esc(st.does)}</p>
      ${lookup ? `<h3>Look at</h3><ul>${lookup}</ul>` : ''}
      ${st.good ? `<h3>Good</h3><p>${esc(st.good)}</p>` : ''}${st.bad ? `<h3>Bad</h3><p>${esc(st.bad)}</p>` : ''}
      ${st.pitfalls ? `<h3>Pitfalls</h3><p>${esc(st.pitfalls)}</p>` : ''}${st.practice ? `<h3>Good practice</h3><p>${esc(st.practice)}</p>` : ''}
      ${st.back ? `<h3>When to go back</h3><p>${esc(st.back)}</p>` : ''}
      ${st.stated ? `<h3>On this data</h3><p class="learnmeas">${esc(st.stated)}</p>` : ''}
      ${meas ? `<h3>Measured${dset ? ' on this data' : ''}</h3><p class="learnmeas">${esc(meas)}</p>` : ''}
      ${tr ? `<h3>One thing to try</h3><p>${esc(tr.text)}</p>
        <div class="learntry">${tr.label ? `<button id="learndo">${esc(tr.label)}</button>` : ''}<label class="tog"><input type="checkbox" id="learntried" ${tried.includes(trk) ? 'checked' : ''}> Tried it</label></div>` : ''}
      ${st.guide || st.ref ? `<p class="learnguide">${st.guide ? `<a class="guidelink" href="${esc(st.guide)}" target="_blank" rel="noopener">Read more in the guide</a>` : ''}${st.guide && st.ref ? ' · ' : ''}${st.ref ? `<a class="guidelink" href="${esc(st.ref)}" target="_blank" rel="noopener">Every setting, in the STA guide</a>` : ''}</p>` : ''}`;
  }
  function fallbackBody(j) {
    const t = types[j.type] || {}, s = steps().find(x => x.id === data.state.step);
    return `<h2 id="learntitle">${esc(tname(j.type))}</h2>
      <div class="learnnote">Not on the route: nothing here is lost, and the tutorial's jobs go on as before.</div>
      <p>${esc(t.blurb || data.fallback)}</p>
      ${t.guide ? `<p class="learnguide"><a class="guidelink" href="${esc(t.guide)}" target="_blank" rel="noopener">Read about this job in the guide</a></p>` : ''}
      ${s ? `<p><button id="learnback">Back to the route: ${esc(s.title)}</button></p>` : ''}`;
  }
  function chooserBody() {
    const g = guessMode();
    return `<h2 tabindex="-1" id="learntitle">What do you process in this project?</h2>
      <p>The lessons follow one route of jobs. Choose the one this project is for; you can change it later in this panel's head.</p>
      <div class="learnmodes">${Object.entries(MODES).map(([k, l]) => `<button class="${k === g ? 'go' : ''}" data-mode="${k}">${esc(l)}</button>`).join('')}</div>
      <p class="muted">${g === 'sta' ? 'This project has tomography jobs.' : g === 'helical' ? 'This project has filament jobs.' : 'This project has no tomography or filament jobs.'} The tutorials (Project → Tutorials…) have a dataset for each route.</p>`;
  }
  function modeSwitch() {
    if (data.tutorial || !data.mode) return '';
    return `<span class="seg learnmode" role="group" aria-label="route of the lessons">${Object.keys(MODES).map(k => `<button data-mode="${k}" class="${k === data.mode ? 'on' : ''}" aria-pressed="${k === data.mode}" title="${esc(MODES[k])}">${SHORT[k]}</button>`).join('')}</span>`;
  }
  function dots(st) {
    return steps().map(x => {
      const j = jobOf(x), c = x.id === st.id ? 'on' : '';
      return `<button class="learndot ${c} ${j ? esc(j.status) : ''}" data-step="${esc(x.id)}" title="${esc(x.title)}${j ? `: ${esc(j.status)}` : ''}" aria-label="${esc(x.title)}"></button>`;
    }).join('');
  }
  function render() {
    if (!box) return;
    const on = data && data.state.on;
    box.hidden = !on;
    wrap.classList.toggle('learnon', !!on);
    if (!on) return;
    const folded = sheet() ? !sheetOpen : !!data.state.folded;
    wrap.classList.toggle('learnfold', folded);
    const scr = onScreen(), match = scr && lessonFor(scr);
    const st = shownStep();
    // the learner's place on the route moves when a job of the route is opened; other jobs leave it alone
    const scrName = scr ? scr.name : null;
    if (scrName !== lastScr) {
      lastScr = scrName;
      if (match && match.id !== data.state.step && (!match.type || (jobOf(match) || {}).name === scrName)) { viewing = match.id; save({step: match.id}); }
    }
    const showFallback = scr && !match && !pin && !choosing();
    const i = st ? steps().findIndex(x => x.id === st.id) : 0;
    const key = JSON.stringify([folded, data.mode, choosing() && guessMode(), showFallback ? scr.name : st && st.id, scr && scr.name, data.download, steps().map(x => (jobOf(x) || {}).status), data.state.tried]);
    if (key === lastKey) return;
    lastKey = key;
    const keep = box.querySelector('.learnbody') ? box.querySelector('.learnbody').scrollTop : 0;
    if (folded) {
      box.innerHTML = `<button class="quiet learnunfold" id="learnfold" aria-expanded="false" aria-controls="learn" aria-label="show the lesson${st ? `: ${esc(st.title)}` : ''}" title="show the lesson">Learn${st ? `: ${esc(st.title)}` : ''}</button>`;
    } else {
      box.innerHTML = `<div class="learnhead"><b>Learn</b><span class="muted">${data.tutorial ? esc(data.tutorial.title) : data.mode ? ROUTE[data.mode] || 'single particles' : 'this project'}</span>${modeSwitch()}
          <button class="quiet" id="learnfold" aria-expanded="true" aria-controls="learn" aria-label="fold the panel" title="fold the panel">▾</button><button class="quiet" id="learnx" aria-label="close Learn" title="close Learn (Project > Learn this app brings it back)">✕</button></div>
        <div class="learndots">${st && !choosing() ? dots(st) : ''}</div>
        <div class="learnbody">${choosing() ? chooserBody() : showFallback ? fallbackBody(scr) : st ? body(st) : '<p class="muted">No lessons here.</p>'}</div>
        <div class="learnfoot">${st && !showFallback && !choosing() ? `<button id="learnprev" ${i <= 0 ? 'disabled' : ''}>Back</button><span class="muted">${i + 1} of ${steps().length}</span><button class="go" id="learnnext" ${i >= steps().length - 1 ? 'disabled' : ''}>Next</button>` : ''}</div>`;
      const b = box.querySelector('.learnbody');
      if (b) b.scrollTop = keep;
    }
    wire(st);
  }
  function goto(st) {
    viewing = st.id;
    save({step: st.id});
    const j = jobOf(st);
    if (j && j.status !== 'deleted') { pin = null; showJob(j.name); }
    else { pin = {id: st.id, on: current}; lastKey = ''; render(); }
    if (innerWidth <= 900) $('#main').scrollIntoView();          // (the page's top, under the top bar)
  }
  function wire(st) {
    const q = s => box.querySelector(s);
    if (q('#learnfold')) q('#learnfold').onclick = () => {
      if (sheet()) sheetOpen = !sheetOpen; else save({folded: !data.state.folded});
      lastKey = ''; render();
      const f = box.querySelector('#learnfold'); if (f) f.focus();
    };
    if (q('#learnx')) q('#learnx').onclick = () => { save({on: false}); render(); };
    // by id: a poll may have replaced the lessons with equal new objects since this panel was drawn (indexOf of the old
    // one was -1, and Next went to the first step)
    const at = () => steps().findIndex(x => x.id === st.id);
    if (q('#learnnext')) q('#learnnext').onclick = () => { const n = steps()[at() + 1]; if (n) goto(n); };
    if (q('#learnprev')) q('#learnprev').onclick = () => { const n = steps()[at() - 1]; if (n) goto(n); };
    if (q('#learnback')) q('#learnback').onclick = () => { const s = steps().find(x => x.id === data.state.step); goto(s); };
    box.querySelectorAll('[data-step]').forEach(b => b.onclick = () => goto(steps().find(x => x.id === b.dataset.step)));
    box.querySelectorAll('[data-mode]').forEach(b => b.onclick = async () => {
      if (data.mode === b.dataset.mode) return;
      b.disabled = true;
      try { await api('/api/project/learn', {mode: b.dataset.mode, step: ''}); }
      catch (e) { b.disabled = false; alert(`The route could not be saved: ${e.message}`); return; }   // (a viewer may not change it)
      viewing = null; pin = null; lastKey = ''; refresh();
    });
    box.querySelectorAll('[data-learnjob]').forEach(a => a.onclick = e => { e.preventDefault(); showJob(a.dataset.learnjob); });
    box.querySelectorAll('.learnshow').forEach(b => b.onclick = () => showMe(b.dataset.sel, b));
    if (q('#learntried')) q('#learntried').onchange = e => {
      const k = st.id + ':try', t = new Set(data.state.tried || []);
      if (e.target.checked) t.add(k); else t.delete(k);
      save({tried: [...t]});
    };
    if (q('#learndo')) q('#learndo').onclick = () => tryIt(st);
    if (q('#learnstop')) q('#learnstop').onclick = async () => { try { await api('/api/project/learn/stop', {}); } catch (e) { alert(e.message); } lastKey = ''; setTimeout(refresh, 800); };
    if (q('#learnresume')) q('#learnresume').onclick = async e0 => {
      const b = e0.currentTarget; b.disabled = true;                     // one start per click: one stream
      try { await api('/api/project/learn/resume', {}); } catch (e) { alert(e.message); }
      lastKey = ''; refresh();                                             // (drawn again: the button comes back)
    };
  }
  // point at a part of the page: the first selector that matches; opens a folded section on the way
  function showMe(sel, btn) {
    // "card:Words": the card or section headed so; "btn:Words": the button that says so; else a CSS selector
    const find = s => {
      s = s.trim();
      if (s.startsWith('card:')) { const w = s.slice(5).toLowerCase(); return [...document.querySelectorAll('#main .vcard, #main .jsec, #main .mgcard, #main .hcard, #main .plotcard, #main .panel')].find(c => { const h = c.querySelector('h1,h2,h3,h4,b,summary'); return h && h.textContent.toLowerCase().includes(w); }) || null; }
      if (s.startsWith('btn:')) { const w = s.slice(4).toLowerCase(); return [...document.querySelectorAll('#main button, #main summary, #main label')].find(b => b.textContent.toLowerCase().includes(w)) || null; }
      return document.querySelector(s);
    };
    const el = sel.split('|').map(find).find(Boolean);
    if (!el) { btn.textContent = 'Not on this page'; btn.disabled = true; return; }
    const d = el.closest('details'); if (d) d.open = true;
    el.scrollIntoView({block: 'center', behavior: 'smooth'});
    el.classList.add('learnhl');
    setTimeout(() => el.classList.remove('learnhl'), 2600);
  }
  function tryIt(st) {
    const t = st.try;
    if (t.form) {
      const params = {...t.form.params};
      Object.entries(t.form.from || {}).forEach(([k, stage]) => { const s = steps().find(x => stagesOf(x).includes(stage)), j = s && jobOf(s); if (j) params[k] = parseInt(j.name, 10); });
      jobForm(t.form.type, params);
    } else if (t.e2e) { CelerisE2E.show(); } else if (t.flow) {
      const b = document.querySelector('#rv [data-v="flow"]'); if (b) b.click();
    } else if (t.click) { const el = document.querySelector(t.click); if (el) { const d = el.closest('details'); if (d) d.open = true; el.click(); } }
  }
  async function refresh() {
    clearTimeout(timer);
    if (typeof noProject !== 'undefined' && noProject) { if (box) box.hidden = true; if (wrap) wrap.classList.remove('learnon'); timer = setTimeout(refresh, 5000); return; }
    try { data = await api('/api/project/learn'); }
    catch (e) { timer = setTimeout(refresh, 8000); return; }
    render();
    const busy = data.download && data.download.state === 'running';
    timer = setTimeout(refresh, busy ? 2500 : data.state.on ? 8000 : 30000);
  }
  // the panel follows the job on screen and the jobs' states, drawn only when something it shows has changed
  setInterval(() => { if (data && data.state.on) render(); }, 1200);

  // ------------------------------------------------------------------ the Tutorials page
  // first the route (single particles or tomography), then that route's datasets; the choice is a convenience of this
  // browser only (localStorage, guarded: private windows), the page works without it
  const KIND = 'celeris.tutorial.kind';
  const isMode = k => Object.prototype.hasOwnProperty.call(MODES, k);
  const kindNow = () => { try { const k = localStorage.getItem(KIND); return isMode(k) ? k : 'spa'; } catch (e) { return 'spa'; } };
  async function page(kind) {
    current = null; if (typeof renderList === 'function') renderList();
    const main = $('#main');
    let d;
    try { d = await api('/api/tutorials'); } catch (e) { main.innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
    kind = isMode(kind) ? kind : kindNow();
    const shown = d.datasets.filter(t => (t.kind || 'spa') === kind);
    main.innerHTML = `<div class="jpage tutpage" id="tutpage"><div class="jhead"><div class="title"><h1>Tutorials</h1>
        <div class="sub"><span>Learn the app on public data. Nothing is downloaded until you press the button; then the jobs are queued in a new project, the same jobs you would make yourself, and a Learn panel walks you through their pages.</span></div></div></div>
      <div class="tutmode"><span class="muted" id="tutmodel">What do you want to learn?</span><span class="seg" role="group" aria-labelledby="tutmodel">${Object.entries(MODES).map(([k, l]) => `<button data-kind="${k}" class="${k === kind ? 'on' : ''}" aria-pressed="${k === kind}">${esc(l)}</button>`).join('')}</span></div>
      <p class="muted tutroute">${kind === 'helical' ? 'Micrographs to a helical map: binning and CTF, filament tracing, segment extraction, 2D classes and your choice of them, a map without symmetry and a check of its symmetry, helical refinement with the stated screw, extraction at full size and CTF refinement. See also the <a class="guidelink" href="/docs/guide-helical" target="_blank" rel="noopener">helical guide</a>.' : kind === 'sta' ? 'Tilt movies to a refined subtomogram average: import, motion and CTF per tilt, tilt-series alignment, tomograms, sphere picking, extraction of tilt stacks, a first map from the picks, refinement at bin 2 and bin 1 with tilt CTF and alignment fits. See also the <a class="guidelink" href="/docs/guide-sta" target="_blank" rel="noopener">STA guide</a>.' : 'Movies to a sharpened map: motion and CTF, picking, extraction, 2D classes and your choice of them, a first 3D map, refinement and sharpening. See also the <a class="guidelink" href="/docs/guide-spa" target="_blank" rel="noopener">single-particle guide</a>.'}</p>
      <div class="tutgrid">${shown.map(t => `<section class="tutcard" data-name="${esc(t.name)}">
        <h2>${esc(t.title)}</h2><p>${esc(t.source)}</p>
        <dl class="learnfacts"><dt>Size</dt><dd><b>${gb(t.download_bytes)}</b> to download, ${gb(t.need_bytes)} on disk with the results</dd>
          <dt>Time</dt><dd>${esc(t.time_note)}</dd>
          <dt>Archive</dt><dd><a href="${esc(t.empiar_url)}" target="_blank" rel="noopener">${esc(t.empiar)}</a>. ${esc(t.licence)}</dd>
          <dt>Symmetry</dt><dd>${esc(t.sym)}: ${esc(t.sym_note)}</dd>
          <dt>From</dt><dd>${esc((t.hosts || []).join(', '))}</dd></dl>
        ${t.note ? `<details class="tutadv"><summary>Other ways to get the files</summary><p class="muted">${esc(t.note)}</p></details>` : ''}
        <label class="tutfield">Project folder (new or empty)<input class="tutroot" value="${esc(d.default_parent + '/' + t.name)}" spellcheck="false"></label>
        <details class="tutadv"><summary>Keep the files elsewhere</summary><label class="tutfield">Data folder (default: tutorial_data in the project)<input class="tutdata" spellcheck="false"></label></details>
        <div class="tutcheck muted" aria-live="polite"></div>
        <button class="go tutgo" disabled>Download and start</button>
      </section>`).join('')}</div>
      <p class="muted">${kind === 'sta' ? 'The symmetry is stated from the literature, never detected. ' : 'The Select job waits for your class choice. '}You can stop a download and continue it later. See the <a class="guidelink" href="/docs/guide-tutorial" target="_blank" rel="noopener">tutorial guide</a>.</p></div>`;
    main.querySelectorAll('[data-kind]').forEach(b => b.onclick = () => { try { localStorage.setItem(KIND, b.dataset.kind); } catch (e) { /* (private window) */ } page(b.dataset.kind); });
    main.querySelectorAll('.tutcard').forEach(c => {
      const name = c.dataset.name, msg = c.querySelector('.tutcheck'), go = c.querySelector('.tutgo'), root = c.querySelector('.tutroot'), dd = c.querySelector('.tutdata');
      let t0 = null;
      const check = async () => {
        go.disabled = true;
        try {
          const r = await api('/api/tutorials/check', {name, root: root.value, data_dir: dd.value});
          const bad = r.busy || (r.ok ? '' : r.message);
          msg.className = 'tutcheck ' + (bad ? 'err' : 'muted');
          const disk = (r.volumes || [r]).map(v => `Needs ${gb(v.need_bytes)}, ${gb(v.free_bytes)} free at ${v.checked}`).join('. ');
          msg.textContent = bad || `${disk}.${r.already_bytes ? ` ${gb(r.already_bytes)} already here.` : ''}${r.resume ? ' Continues the tutorial project in this folder.' : ''}`;
          go.disabled = !!bad;
          go.textContent = r.resume ? 'Open and continue' : `Download ${gb(r.download_bytes - r.already_bytes)} and start`;
        } catch (e) { msg.className = 'tutcheck err'; msg.textContent = e.message; }
      };
      root.oninput = dd.oninput = () => { clearTimeout(t0); t0 = setTimeout(check, 350); };
      check();
      go.onclick = async () => {
        go.disabled = true; msg.textContent = 'Starting…';
        try {
          const r = await api('/api/tutorials/start', {name, root: root.value, data_dir: dd.value});
          setProject(r.root); location.hash = ''; location.reload();
        } catch (e) { msg.className = 'tutcheck err'; msg.textContent = e.message; go.disabled = false; }
      };
    });
  }
  const tb = $('#tutorials'); if (tb) tb.onclick = () => { tb.closest('details').open = false; page(); };
  const lb = $('#learnon');
  if (lb) lb.onclick = async () => {
    lb.closest('details').open = false;
    if (typeof noProject !== 'undefined' && noProject) return page();
    sheetOpen = true;                                    // asked for: open, also as a sheet
    await api('/api/project/learn', {on: true, folded: false});
    lastKey = ''; refresh();
  };
  typesReady.then(refresh);
  return {refresh, page, render};
})();
