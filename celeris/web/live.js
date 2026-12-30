// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The live session (livesession.py): the whole pipeline running while the microscope collects. Every stage is an
// ordinary job of its type - its settings are that job's form (⚙), its view that job's page (click a stage) - and the
// session decides when each runs again on what has arrived. Uses dash.js's globals (api, esc, jobs, types, ...).
let liveTimer2 = null, liveFocus = null, liveData = null, liveFocusJob = null;   // (liveFocusJob: a job shown from a node; dash.js pageGen: the newest page or click wins)   // (liveData: the last session read, for the nodes' panels)
const liveRefused = {};                    // stage -> why the session refused the job chosen for it (shown on its card)
const LIVE_ICON = {running: '▶', paused: '❚❚', stopped: '■'};
// a stage option's name on its card (the settings' own names stay in live.json and the tooltips say what they do)
const LIVE_LABEL = {min_fit: 'Minimum score (z)', pose_defocus: 'Use pick defocus', sym: 'Symmetry', missing_s: 'Movies missing: take after (s)', free_micrographs: 'Free micrographs once picked and extracted', stable_s: 'Settled after (s)', pause_after_s: 'Paused after (s)', end_after_s: 'Over without Finished after (s)', min_particles: 'Start at (particles)', min_final: 'At the end, from', first_after_s: 'Or after a pause of (s)', min_first: '... with at least',
  grow: 'Again when ×', continuous: 'Continuous', step: 'Next round after', every_s: 'Or every (s)', subset_cap: 'At most a round', max_res_a: 'Classes to (Å)',
  min_share: 'Smallest share', reextract_box_a: 'Re-extract box (Å)', rule: 'Rule', carry: 'Carry my choice on', relax: 'Relax to 15, 20 Å if too few pass'};
// a size in GB as people read it: 279777 GB -> 280 TB
// which view of the session: the stage cards (default) or the project's jobs as nodes (jobgraph.js); remembered in
// this browser ("jobs", the nodes view's older name, is read as nodes)
const liveView = v => { if (v) try { localStorage.setItem('celeris.liveview', v); } catch (e) {} try { const x = localStorage.getItem('celeris.liveview'); return ['nodes', 'jobs'].includes(x) ? 'nodes' : 'cards'; } catch (e) { return 'cards'; } };
const liveSize = g => g >= 1000 ? `${(g / 1000).toFixed(g >= 10000 ? 0 : 1)} TB` : `${g.toFixed(0)} GB`;
// an option whose meaning differs on one stage: STA tomo_refine's grow is a share (0.5: x 1.5), the SPA stages' a factor
const LIVE_STAGE_LABEL = {tomo_refine: {grow: 'Again when grown by (share)'}};
const liveLabel = (k, stage) => (LIVE_STAGE_LABEL[stage] || {})[k] || LIVE_LABEL[k] || (k.charAt(0).toUpperCase() + k.slice(1)).replace(/_/g, ' ').replace(/ a$/, ' (Å)').replace(/ s$/, ' (s)');

// Start / Pause / Stop all: every stage is asked, and the Live nodes, whatever the ones before answered - a stage
// that refuses (a lane whose nodes run other code, a server error) is named afterwards. One refusal used to end the
// loop without a word: with Stop all the stages after it, and the nodes, went on running.
const LIVE_ALL_WORD = {running: 'started', paused: 'paused', stopped: 'stopped'};
// A stage whose state already reads as asked still takes the press when its card says to press: ▶ on a running stage
// that gave up its job ("fix it, then ▶": retry), ■ on a stopped one whose stop was refused ("■ again": stop_failed).
const liveCanStart = s => s.state !== 'running' || !!s.retry;
const liveCanStop = s => s.state !== 'stopped' || !!s.stop_failed;
const liveAsks = (s, state) => state === 'running' ? liveCanStart(s) : state === 'stopped' ? liveCanStop(s) : s.state !== state;
// Start / Pause / Stop all is greyed out only when no stage and no Live node would take it.
const liveAllIn = (d, state) => d.stages.every(s => !liveAsks(s, state)) && (d.nodes || []).every(n => n.state === state);
async function liveSetAll(state, call) {
  const d = await call('/api/project/session'), bad = [];
  for (const s of d.stages) {
    if (!liveAsks(s, state)) continue;     // (in that state already - but a failed stop, a given-up job: asked again)
    try { await call('/api/project/session', {stage: s.stage, state, brief: true}); }
    catch (e) { bad.push(`${s.name || s.stage}: ${e.message}`); }
  }
  try { await call('/api/project/session/branch', {action: 'all', state}); }
  catch (e) { bad.push(`Live nodes: ${e.message}`); }
  return bad;
}

async function livePage(focus) {
  ++pageGen; const mg = ++mountGen;        // (a stage or node loading for the Live page before: not drawn into this one)
  current = null; liveReturn = null; liveTemplate = false; liveStream = null; renderList();
  if (focus) liveFocus = focus;
  $('#main').innerHTML = `<div id="livepage">
    <div class="jhead"><div class="title"><h1>Live session <span id="lkind"></span></h1>
      <div class="sub muted">Each stage is an ordinary job: ⚙ opens its settings and a click shows its page below. A stage runs
      again when its input has grown.</div></div>
      <div class="acts"><span id="lgpu" class="muted" style="font-size:12.5px"></span><span id="lquotabox" class="muted" style="font-size:12.5px"></span>
        <span class="lg-switch" role="group" aria-label="Live view"><button id="lview-cards" class="lv-small" title="the session's stages as cards">Cards</button><button id="lview-nodes" class="lv-small" title="the session's jobs as nodes: inputs, outputs and wires; ⚙ on a node: its settings, run or start it">Nodes</button></span><button id="ltemplates" class="lv-small" title="add a saved set of Live nodes and pickers to this session, or save this session's as one">Templates…</button>
        <button class="lv-go" id="lstart">▶ Start all</button><button id="lpause">❚❚ Pause all</button><button class="lv-stop" id="lstop">■ Stop all</button><button id="lfinished" title="the microscope has stopped: once the last movies are taken in, 2D runs its last round, the selection becomes final and ab initio and the refinement run on it. A pause without new movies never ends the collection by itself">Collection finished</button></div></div>
    <div class="lv-stats" id="lstats"></div>
    <div class="lv-coll" id="lcoll" role="status"></div>
    <div class="lv-now" id="lnow"></div>
    <div id="lreview"></div>
    <div id="lgraph" class="lg-wrap" hidden></div>
    <div class="lv-grid" id="lgrid">${window.skeleton ? skeleton('Loading the stages', 'grid') : '<p class="muted">loading…</p>'}</div>
    <div class="lv-low"><div class="lv-focus"><div class="lv-fhead" id="lfhead"></div><div id="stage"><p class="muted">Click a stage or a node: its job's progress is shown here.</p></div></div>
      <aside class="vcard lv-events"><h3>Events</h3><div id="levents"></div></aside></div></div>`;
  // every stage, also those without a job yet (2D, select, ab initio, refine make their first job themselves; a
  // gate without rules passes everything)
  // (bound to the project the button was pressed for: one request per stage, in turn - api() reads the tab's project
  // at each, so another project opened in the tab meanwhile got the rest of a Stop all)
  const here = () => api.bound ? api.bound() : api;
  const all = async (state, call) => {
    let bad = [];
    try { bad = await liveSetAll(state, call); } catch (e) { bad = [e.message]; }
    refresh();
    if (bad.length) alert(`Not ${LIVE_ALL_WORD[state] || state}:\n` + bad.join('\n'));
  };
  $('#lstart').onclick = () => all('running', here()); $('#lpause').onclick = () => all('paused', here());
  $('#lfinished').onclick = async () => {
    const call = here(), c = (liveData || {}).collection || {}, on = !c.finished_at;
    if (!await ask(on ? 'Is the collection finished? Once the last movies are taken in, 2D runs its last round, the selection becomes final and ab initio and the refinement run on it.'
                      : 'Take Collection finished back? The session then waits for more movies.')) return;
    try { await call('/api/project/session', {collection_finished: on, brief: true}); } catch (e) { alert(e.message); }
    refresh();
  };
  $('#lstop').onclick = async () => { const call = here(); if (await ask('Stop every stage? Their running jobs are stopped too.')) await all('stopped', call); };
  await loadLanes();                                     // (compute.js: the compute lanes a stage's first job may run on)
  if (mg !== mountGen) return;                           // (another page since: its loads are not touched)
  await refresh();
  if (mg === mountGen && liveFocus) focusStage(liveFocus);
}

async function liveAbAgain() {
  if (!await ask('A new ab initio map on the newest selection? The refinement then starts again from it; its earlier rounds and maps stay.')) return;
  try { await api('/api/project/session', {abinitio_again: true}); } catch (e) { alert(e.message); }
  refresh();
}

// where the collection stands (counts._collection_row): paused (no new movie for a while: nothing made final), finishing
// (Collection finished pressed, the last movies being taken in) or over; nothing while movies come
function liveCollectionHtml(c) {
  if (!c || !c.text || c.state === 'collecting') return '';
  const cls = c.state === 'paused' ? 'warn' : 'muted';
  return `<span class="${cls}"><b>${c.state === 'paused' ? 'Paused' : c.state === 'finishing' ? 'Finishing' : 'Collection over'}:</b> ${esc(c.text)}</span>`;
}

// one line under the numbers: what runs now, what comes next (and roughly when), what waits for you - the stages and
// the Live nodes alike; a click shows that job below
function liveNowHtml(d) {
  const run = [], next = [], you = [];
  const go = (k, text, cls) => `<a data-go="${esc(k)}"${cls ? ` class="${cls}"` : ''}>${esc(text)}</a>`;
  for (const s of d.stages || []) {
    if (s.state !== 'running' && !s.stall) continue;
    if (s.reextract_ask) you.push(go(s.stage, `${s.name}: confirm the re-extraction box`));
    if (s.stall) you.push(go(s.stage, `${s.name}: ${s.stall === true ? s.why || '' : s.stall}`, 'err'));
    else if (s.job_status === 'running' && s.job) run.push(go(s.stage, `${s.name} ${s.job}`));
    else if (s.job_status === 'queued' && s.job) next.push(go(s.stage, `${s.name} ${s.job} queued`));
    else if (s.job_status === 'waiting' && s.job) you.push(go(s.stage, `${s.name}: ${s.why || s.job + ' waits for your choice'}`));
    else if (s.eta_s != null) next.push(go(s.stage, `${s.name} in ~${liveAgo(s.eta_s)}`));
  }
  for (const n of d.nodes || []) {
    if (n.state !== 'running') continue;
    const k = n.round ? 'job:' + n.round : null;
    if (n.stall) you.push(k ? go(k, `${n.title}: ${n.stall}`, 'err') : `<span class="err">${esc(n.title)}: ${esc(n.stall)}</span>`);
    else if (n.round_status === 'running') run.push(go(k, `${n.title} ${n.round}`));
    else if (n.round_status === 'queued') next.push(go(k, `${n.title} ${n.round} queued`));
    else if (n.round_status === 'waiting') you.push(go(k, `${n.title}: ${n.round} waits for your choice`));
    else if (/^due: waits its turn/.test(n.why || '')) next.push(`<span>${esc(n.title)}: due, after the running round</span>`);
    else if (n.eta_s != null) next.push(`<span>${esc(n.title)} in ~${esc(liveAgo(n.eta_s))}</span>`);
  }
  if (!run.length && !next.length && !you.length) return '';
  const part = (h, xs, cls) => xs.length ? `<span class="lv-np${cls ? ' ' + cls : ''}"><b>${h}</b> ${xs.join(' · ')}</span>` : '';
  return part('Running now', run) + part('Next', next) + part('Needs you', you, 'lv-you');
}

async function refresh() {
  clearTimeout(liveTimer2);
  if (!$('#livepage')) return;
  // (a hidden tab: drawn once, then waits - in either view: the Nodes view draws no card, and asked every 5 s)
  if (document.hidden && $('#livepage')._drawn) { liveTimer2 = setTimeout(refresh, 5000); return; }
  let d, q = {};
  const mg = mountGen;                      // (the Live page asked for: an answer for one left meanwhile is dropped)
  try { d = await api('/api/project/session'); q = await api('/api/project/queue'); }
  catch (e) {                               // the dashboard restarting, the network: shown, and tried again (the page
    if (mg !== mountGen || !$('#livepage')) return;
    $('#lstats').innerHTML = `<span class="lv-sb">the dashboard does not answer (${esc(e.message)}) - trying again every 5 s (running jobs go on: they are processes of their own)</span>`;
    liveTimer2 = setTimeout(refresh, 5000);  // stopped for good after one failed fetch)
    return;
  }
  if (mg !== mountGen || !$('#livepage')) return;
  const nodes = liveView() === 'nodes' && typeof jobGraphDraw === 'function';                  // (jobgraph.js: the jobs as nodes)
  $('#lgrid').hidden = nodes; $('#lgraph').hidden = !nodes;
  $('#lview-cards').classList.toggle('on', !nodes); $('#lview-nodes').classList.toggle('on', nodes);
  const view = v => () => { if (typeof jgCloseMenu === 'function') jgCloseMenu(); liveView(v); refresh(); };   // (an open node panel closes)
  $('#lview-cards').onclick = view('cards'); $('#lview-nodes').onclick = view('nodes');
  $('#ltemplates').onclick = () => liveTemplates(d);
  liveData = d;
  $('#livepage')._drawn = true;
  if (nodes) jobGraphDraw($('#lgraph'));
  if (!nodes) liveCards($('#lgrid'), d.stages);     // card by card: the one being typed in is left as it is
  if (!nodes) livePreviews($('#lgrid'), d.stages);
  // the session's kind: single particles (movies -> 2D -> 3D), single particles on template poses (TemplateMatch ->
  // Extract -> Reconstruct -> Refine: the route "template") or subtomogram averaging (tilt series -> tomograms ->
  // subtomograms -> a refined average: livesta.py); the kind changes only while no stage runs, the route any time
  const sta = d.kind === 'sta', template = d.route === 'template';
  const kindNow = sta ? 'sta' : template ? 'template' : 'spa';
  liveHtml($('#lkind'), `<select id="lkindsel" aria-label="kind of session" title="single particles: movies to 2D classes and maps · template poses: a known structure gives the poses (TemplateMatch → Extract → Reconstruct → Refine) · subtomogram averaging: tilt series to tomograms, picks, subtomograms and a refined average${d.running ? ' (stop the session to change its kind)' : ''}" ${d.running && sta ? 'disabled' : ''}>
    <option value="spa" ${kindNow === 'spa' ? 'selected' : ''}>single particles</option>
    <option value="template" ${kindNow === 'template' ? 'selected' : ''}>single particles, template poses</option>
    <option value="sta" ${kindNow === 'sta' ? 'selected' : ''} ${d.running ? 'disabled' : ''}>subtomogram averaging</option></select>`);
  if ($('#lkindsel')) $('#lkindsel').onchange = async e => {
    // one request carries the whole choice - kind and route - and the revision of it this page read (kind_rev): the
    // server changes both or neither, and refuses a choice made from an older revision (another choice landed first,
    // or two quick ones arrived out of order); the page then reads the session again. It goes to the project the
    // choice was made in; the page's own follow-ups only while this Live page is still the one shown.
    const v = e.target.value, post = api.bound ? api.bound() : api, mg = mountGen, root = PROJECT, sel = e.target;
    const mine = () => mg === mountGen && PROJECT === root && !!$('#livepage');
    const was = sel.disabled;
    sel.disabled = true;                    // (one choice under way at a time from this page)
    try {
      await post('/api/project/session/kind', {kind: v, rev: d.kind_rev || 0});
      if (!mine()) return;
      if (liveFocus) await focusStage(liveFocus);
    } catch (err) { if (!mine()) return; sel.value = kindNow; alert(err.message); }
    finally { sel.disabled = was; }
    if (mine()) refresh();
  };
  if (liveHtml($('#lstats'), d.kind === 'sta' ? liveStatsSta(d) : liveStats(d)) && d.kind !== 'sta' && window.CelerisStars) CelerisStars.liveBadge($('#lstats'));     // web/stars.js: "★ N starred" opens them
  if ($('#lreview')) $('#lreview')._at = ((d.review || {}).hold || {}).at;   // (the question the page shows now)
  const rvTyping = liveTyping(document.activeElement) && document.activeElement.closest('#lreview');   // (its limits
  if (!rvTyping && liveHtml($('#lreview'), sta ? '' : liveReviewHtml(d, template))) wireReview(d);   // being typed:
  //                                                                                    left as they are; livereview.py)
  const share = sta ? q.jobs_per_gpu : d.jobs_per_gpu;
  liveHtml($('#lgpu'), `${q.no_gpu ? 'No GPU here' : `${q.n_gpus || 1} GPU${(q.n_gpus || 1) > 1 ? 's' : ''}`} · Jobs per GPU
    <select id="ljpg" aria-label="jobs per GPU" title="Applies when jobs start. A job’s own setting takes priority.">
    ${sta ? '' : '<option value="0">Auto</option>'}
    ${[1, 2, 3, 4, 5, 6, 7, 8].map(n => `<option ${n === share ? 'selected' : ''}>${n}</option>`).join('')}</select>
    ${sta ? '' : `<label title="Experimental, off by default. Idle Live stages can release their GPU between passes and resume when needed.">
      <input type="checkbox" id="lyield" ${d.gpu_yield ? 'checked' : ''}> GPU yielding (experimental)</label>
      · Round jobs <select id="lrounds" aria-label="round jobs" title="The Live nodes' rounds (DensMod, Structor, Class3D, ...) and the ab initio job: one GPU round at a time (in a chain), or each when it is due (in parallel). The streams, movies to 2D classes and the continuous refinement, keep their GPUs either way.">
      <option value="chain" ${d.rounds !== 'parallel' ? 'selected' : ''}>in a chain</option><option value="parallel" ${d.rounds === 'parallel' ? 'selected' : ''}>in parallel</option></select>
      · <button class="lv-small" id="lhook" title="When the session waits for your choice, ends or fails, every page of the dashboard shows a banner, and the browser notifies you when notifications are on (⋯ menu). A webhook also sends each of these as JSON to an address you choose; nothing is sent without one.">Webhook: ${esc(d.webhook || 'none')}</button>`}
    ${d.gpu_warning ? `<span class="warn">${esc(d.gpu_warning)}</span>` : ''}`);
  const qbox = $('#lquotabox'), qform = document.getElementById('lquota');
  // (not redrawn while its editor is open: a poll would wipe what is being typed)
  if (!(qform && qform.open) && liveHtml(qbox, liveQuotaHtml(d.quota))) wireQuota(d.quota);
  if ($('#lrounds')) $('#lrounds').onchange = async e => {
    try { await api('/api/project/session', {rounds: e.target.value, brief: true}); }
    catch (err) { e.target.value = d.rounds || 'chain'; alert(err.message); }
    refresh();
  };
  liveHtml($('#lcoll'), sta ? '' : liveCollectionHtml(d.collection));
  if ($('#lfinished')) {
    const c = d.collection || {};
    $('#lfinished').hidden = sta;
    $('#lfinished').textContent = c.finished_at ? 'Collection finished ✓' : 'Collection finished';
    $('#lfinished').classList.toggle('on', !!c.finished_at);
    $('#lfinished').title = c.finished_at ? 'pressed: click to take it back (the session then waits for more movies)'
      : 'the microscope has stopped: once the last movies are taken in, 2D runs its last round, the selection becomes final and ab initio and the refinement run on it. A pause without new movies never ends the collection by itself';
  }
  liveHtml($('#lnow'), sta ? '' : liveNowHtml(d));
  $('#lnow').querySelectorAll('[data-go]').forEach(a => a.onclick = () => {
    const k = a.dataset.go;
    if (k.startsWith('job:')) { liveFocusJob = k.slice(4); focusJob(k.slice(4)); } else focusStage(k);
  });
  if ($('#lhook')) $('#lhook').onclick = async () => {
    const u = prompt('Webhook address (http:// or https://). Each new "needs you", "ended" or "failed" item of this session is sent there as JSON. Leave it empty for none: then only the dashboard banner and browser notifications tell you.', '');
    if (u === null) return;
    try {
      await api('/api/project/session', {webhook: u.trim(), brief: true});
      if (u.trim() && confirm('Webhook set. Send a test notification now?')) {
        const r = await api('/api/project/session', {webhook_test: true});
        alert(r.ok ? 'The test notification was sent.' : `The webhook could not be reached: ${r.error}`);
      }
    } catch (err) { alert(err.message); }
    refresh();
  };
  if ($('#lyield')) $('#lyield').onchange = async e => {
    try { await api('/api/project/session', {gpu_yield: e.target.checked, brief: true}); }
    catch (err) { e.target.checked = d.gpu_yield; alert(err.message); }
    refresh();
  };
  $('#ljpg').onchange = async e => {
    try { await api(sta ? '/api/project/queue' : '/api/project/session', sta ? {jobs_per_gpu: +e.target.value} : {jobs_per_gpu: +e.target.value, brief: true}); }
    catch (err) { e.target.value = share; alert(err.message); }
    refresh();
  };
  liveHtml($('#levents'), d.events.length ? d.events.map(e => `<div class="lv-ev"><span class="muted">${new Date(e.t * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}</span> ${esc(e.text)}</div>`).join('')
    : '<p class="muted">Nothing yet: choose a job for each stage and start it.</p>');
  if (!nodes) wire(d);
  // A focused picker may have been replaced or started since its page was drawn (a queued job has no panel poll).
  // A job shown from a node: drawn again when its state changed (a queued job's view has no poll of its own)
  const fj = liveFocusJob && typeof jobs !== 'undefined' && jobs.find(j => j.name === liveFocusJob);
  if (fj && $('#stage')._jobStatus !== undefined && fj.status !== $('#stage')._jobStatus) focusJob(liveFocusJob);
  const pick = liveFocus === 'pick' && d.stages.find(s => s.stage === 'pick');
  if (pick && $('#stage')._jobStatus !== undefined &&
      (pick.job !== current || pick.job_status !== $('#stage')._jobStatus)) focusStage('pick');
  // the header's Start / Pause / Stop all: greyed out when every stage is in that state already
  const every = st => liveAllIn(d, st);
  $('#lstart').disabled = every('running'); $('#lpause').disabled = every('paused'); $('#lstop').disabled = every('stopped');
  if (typeof liveButton === 'function') liveButton(q.live);        // dash.js: the header's Live button glows while it runs
  liveTimer2 = setTimeout(refresh, 5000);
}

// a flagged result (livereview.py): review gate off (the default) - a warning, the session goes on; gate on - the 3D
// branch paused with the reasons and the three answers; the unattended switch
function liveReviewHtml(d, template) {
  const r = d.review || {}, h = r.hold, sel = (d.stages || []).find(s => s.stage === 'select') || {}, o = sel.options || {};
  const sw = template ? '' : `<label class="muted" title="for a session nobody watches: a last 2D round no class of which passes the resolution rule${r.gate ? ' - or the first flagged result -' : ''} is retried with the automatic class rule by itself, once; anything after that ${r.gate ? 'pauses or ' : ''}asks"><input type="checkbox" id="lrvun" ${r.unattended ? 'checked' : ''}> Unattended: retry the class selection with the automatic rule once</label>`;
  // the flags beside a hold: the Live nodes' (warnings, or with the gate on the node's pause: livereview._node_gate)
  const tag = f => f.paused ? ' (its node is paused: mark it as checked, or press ▶ on the node to go on with it)' : ' (a warning)';
  const also = h ? (r.flags || []).filter(f => f.key !== h.key) : [];
  const alsoHtml = also.length ? `<ul class="revlist">${also.map(f => `<li><b>${esc(f.name || '')}</b>${esc(tag(f))}: ${(f.reasons || []).map(x => esc(x.text)).join(' ')}</li>`).join('')}</ul>` : '';
  if (!h) {
    const fl = r.flags || [];               // (the server leaves out the stages' flags while the gate pauses on them)
    if (!fl.length) return template ? '' : `<div class="lv-rv quiet">${sw}</div>`;
    const held = fl.some(f => f.paused);
    return `<div class="revbox" role="${held ? 'alert' : 'status'}"><div class="revhd"><b>May be wrong</b> <span class="muted">a check flagged ${fl.length > 1 ? 'these results' : 'this result'}; ${held ? 'the Live nodes that made them are paused (the project\'s review gate is on), the rest of the session goes on' : 'the session goes on (a warning: open the job to check it)'}</span></div>
    <ul class="revlist">${fl.map(f => `<li><b>${esc(f.name || '')}</b>${held ? esc(tag(f)) : ''}: ${(f.reasons || []).map(x => esc(x.text)).join(' ')}</li>`).join('')}</ul>
    <div class="revacts">${sw}</div></div>`;
  }
  if (h.kind === 'retry') return `<div class="revbox" role="status"><div class="revhd"><b>Review:</b> ${esc(h.text || '')}</div>${alsoHtml}
    <div class="revacts"><button id="lrvgo">Continue with ${esc(h.name || 'it')} anyway</button>${sw}</div></div>`;
  const what = h.kind === 'selection' ? 'class selection' : 'map';
  return `<div class="revbox" role="alert"><div class="revhd"><b>Ab initio and refine are paused:</b> ${esc(h.name || '')} needs review <span class="muted">(the project's review gate is on; the movie stages and 2D go on)</span></div>
    <ul class="revlist">${(h.reasons || []).map(x => `<li>${esc(x.text)}</li>`).join('')}</ul>${alsoHtml}
    <div class="revacts">${o.rule !== 'auto' ? `<button id="lrvauto" class="go" title="select the classes again with the automatic rule (resolution + contrast)${h.kind === 'map' ? '; ab initio and refine are made again from the new selection' : ''}">Retry the selection with auto</button>` : ''}
      <span>or limits <input id="lrvres" type="number" step="0.5" min="1" value="${esc(String(o.max_res_a ?? 10))}" style="width:5em" aria-label="max resolution (Å)"> Å,
      <input id="lrvshare" type="number" step="0.001" min="0" max="1" value="${esc(String(o.min_share ?? 0.005))}" style="width:5.5em" aria-label="minimum share"> share
      <button id="lrvthr" title="select the classes again by resolution with these limits">Select again</button></span>
      <button id="lrvgo" title="use this ${what} as it is (recorded in the audit trail)">Continue anyway</button>${sw}</div>
    ${h.kind === 'map' ? `<p class="muted">A new selection ${(((d.stages || []).find(s => s.stage === 'refine') || {}).job_status === 'running') ? 'stops the running refinement and starts a new one from the new selection, with a new ab initio map' : 'makes the ab initio map and the refinement again from the new selection'}; ${esc(h.name || 'the flagged job')} and its results stay as they are.</p>` : ''}</div>`;
}
function wireReview(d) {
  const go = body => api('/api/project/session/review', body.action === 'unattended' ? body : {...body, asked: $('#lreview')._at})
    .catch(e => alert(e.message)).then(refresh);
  if ($('#lrvun')) $('#lrvun').onchange = e => go({action: 'unattended', on: e.target.checked});
  if ($('#lrvauto')) $('#lrvauto').onclick = () => go({action: 'retry_auto'});
  if ($('#lrvthr')) $('#lrvthr').onclick = () => go({action: 'threshold', max_res_a: +$('#lrvres').value, min_share: +$('#lrvshare').value});
  if ($('#lrvgo')) $('#lrvgo').onclick = () => go({action: 'continue'});
}

// the element a person is typing in (a text or number field, a menu, a text area): its part of the page is not drawn
// again until it is left. A button, checkbox or fold's summary keeps the focus after a click: that holds nothing back
// (with any focus in a card held as typing, a click on Resume / Not now froze every card's numbers)
const liveTyping = el => !!(el && el.matches && el.matches('input:not([type=checkbox]):not([type=radio]):not([type=button]):not([type=submit]), select, textarea'));

// the stage cards drawn again one by one, each only when its own HTML changed: a card whose numbers did not move keeps
// its selected text and its log tail's scroll (the whole grid was one string, changed by any card's "last update N s
// ago"), and the card being typed in is skipped while the others go on
function liveCards(grid, stages) {
  if (!grid) return;
  const act = document.activeElement, typing = liveTyping(act) ? act.closest('.lv-card') : null;
  const have = Array.from(grid.children || []).filter(c => c.classList && c.classList.contains('lv-card'));
  const html = stages.map(card);
  if (have.length !== stages.length || have.some((c, i) => c.dataset.s !== stages[i].stage)) {
    if (typing && grid.contains(typing)) return;   // (other stages: drawn whole once the field is left)
    grid.innerHTML = html.join(''); grid._html = null;
    Array.from(grid.children || []).forEach((c, i) => { c._html = html[i]; });
    return;
  }
  have.forEach((c, i) => {
    if (c === typing || c._html === html[i]) return;
    const t = document.createElement('template');
    t.innerHTML = html[i];
    const n = t.content.firstElementChild;
    n._html = html[i];
    c.replaceWith(n);
  });
}

// a part of the page drawn again only when its HTML changed: an open select, a hover, a scroll in it stay (true: drawn)
function liveHtml(el, html) {
  if (!el || el._html === html) return false;
  el.innerHTML = html; el._html = html;
  return true;
}

const liveAgo = s => s == null ? '–' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;

// whether the session is ticking; every tick failing: its error (status tick_error), not a guess at the cause
function liveTicked(d) {
  if (!d.running) return '';
  const e = d.tick_error;
  if (e) return `<span class="lv-sb">every check of the session fails (for ${liveAgo(e.since_s)}): ${esc(e.text)} - nothing is started or recorded until that is fixed; it then goes on by itself</span>`;
  return d.ticked_s == null ? '<span class="lv-sw">not ticking yet</span>'
    : `<span class="${d.ticked_s > 60 ? 'lv-sb' : ''}">checked ${liveAgo(d.ticked_s)} ago${d.ticked_s > 60 ? ' - the session is not ticking (dashboard restarted? another project open?)' : ''}</span>`;
}

// the session at a glance: the movies' arrival, the extraction's rate, disk, whether the session is ticking
function liveStats(d) {
  const m = d.movies || {}, out = [];
  out.push(`<span><b>${(m.total || 0).toLocaleString()}</b> movies · last ${m.last_s == null ? '–' : liveAgo(m.last_s) + ' ago'}</span>`);
  if (m.per_min) out.push(`<span><b>${m.per_min}</b> movies/min</span>`);
  if (d.particles_per_min) out.push(`<span><b>${Math.round(d.particles_per_min).toLocaleString()}</b> particles/min</span>`);
  if ((m.growing || []).length) out.push(`<span title="${esc(m.growing.join(', '))}">${m.growing.length} being written</span>`);
  if ((m.skipped || []).length) out.push(`<span class="lv-sw" title="${esc(m.skipped.join(', '))}">${m.skipped.length} truncated, left out</span>`);
  if ((m.unreadable || []).length) out.push(`<span class="lv-sw" title="${esc(m.unreadable.join(', '))}">${m.unreadable.length} cannot be read, left out</span>`);
  if ((m.duplicates || []).length) out.push(`<span class="lv-sw" title="the same file as a movie taken in already, under another name: ${esc(m.duplicates.join(', '))}">${m.duplicates.length} duplicate${m.duplicates.length > 1 ? 's' : ''}, left out</span>`);
  if (d.disk_free_gb != null) out.push(`<span class="${d.low_disk ? 'lv-sb' : ''}" title="${esc(d.disk_path ? 'the fullest disk the session writes to: ' + d.disk_path : 'the project folder\'s disk')}">${liveSize(d.disk_free_gb)} free${d.disk_path ? ' (data disk)' : ''}${d.low_disk ? ' - the disk is nearly full' : ''}</span>`);
  out.push(liveTicked(d));
  return out.join('');
}

// a session of subtomogram averaging (livesta.py): tilt series taken in, tilts per series, being written, the last
// tomogram, the best map so far
function liveStatsSta(d) {
  const m = d.series || {}, out = [];
  out.push(`<span><b>${(m.total || 0).toLocaleString()}</b> tilt series · last ${m.last_s == null ? '–' : liveAgo(m.last_s) + ' ago'}</span>`);
  if (m.tilts_per_series) out.push(`<span><b>${m.tilts_per_series}</b> tilts per series</span>`);
  if (m.being_written) out.push(`<span>${m.being_written} being written</span>`);
  if (m.over) out.push('<span class="lv-sw">the collection is over: every stage ends once it has done what came</span>');
  if (m.last_tomogram) out.push(`<span title="${esc(m.last_tomogram.job)}">last tomogram <b>${esc(m.last_tomogram.name)}</b> (${m.last_tomogram.tomograms} in all)</span>`);
  if (m.map) out.push(`<span title="${esc(m.map.job)}">map <b>${(+m.map.resolution_a).toFixed(2)} Å</b>${m.map.particles ? ' · ' + (+m.map.particles).toLocaleString() + ' particles' : ''}${m.map.compare_a ? ` <span class="muted" title="the best round in the rounds' one fixed mask (unmasked unless the refinement names a mask): the number rounds are ranked by">(${(+m.map.compare_a).toFixed(2)} Å in one mask)</span>` : ''}${m.map.round ? ' · round ' + m.map.round + ' of ' + m.map.rounds : ''}</span>`);
  if (d.disk_free_gb != null) out.push(`<span class="${d.low_disk ? 'lv-sb' : ''}" title="${esc(d.disk_path ? 'the fullest disk the session writes to: ' + d.disk_path : 'the project folder\'s disk')}">${liveSize(d.disk_free_gb)} free${d.disk_path ? ' (data disk)' : ''}${d.low_disk ? ' - the disk is nearly full' : ''}</span>`);
  out.push(liveTicked(d));
  return out.join('');
}
const LIVE_STA = ['tomo_import', 'tomo_motion', 'tomo_align', 'tomo_reconstruct', 'tomo_pick', 'tomo_extract', 'tomo_refine'];

// the pick stage's jobs by kind: a learned picker (DeepPick; FilamentNet for filaments) is chosen like a Pick job; one
// made on other micrographs (where it was trained) gives a new job of its type with its network on the motion stage's
// micrographs (livesession._learned_picker)
const LIVE_GROUP = {TemplateMatch: 'Template matching (TemplateMatch)', Pick: 'Picker (Pick)', ManualPick: 'Picked by hand (ManualPick)', DeepPick: 'Learned picker (DeepPick)',
  FilamentNet: 'Learned filament picker (FilamentNet)'};
const LIVE_LEARNED = ['DeepPick', 'FilamentNet'];
function liveJobOptions(s, cands) {
  const opt = j => `<option value="${esc(j.name)}" ${j.name === s.job ? 'selected' : ''}${LIVE_LEARNED.includes(j.type) ? ` title="its trained network picks the motion stage's micrographs as they come (made on other micrographs: a new ${j.type} job with this network)"` : ''}>${esc(j.name)}${j.status === 'running' ? ' (running: taken as it runs)' : j.status !== 'finished' ? ' (' + j.status + ')' : ''}</option>`;
  const kinds = s.types.filter(t => cands.some(j => j.type === t));
  if (s.stage !== 'pick' || kinds.length < 2 && !kinds.some(t => LIVE_LEARNED.includes(t))) return cands.map(opt).join('');
  return kinds.map(t => `<optgroup label="${esc(LIVE_GROUP[t] || t)}">${cands.filter(j => j.type === t).map(opt).join('')}</optgroup>`).join('');
}

// the pick stage's new picker: blob, templates, traced filaments (their width and segment distance given here) or a
// learned picker with a trained network - each opens the job form of its type, filled in; the job made is the stage's
const LIVE_PICKERS = [['blob', 'blob (Pick)'], ['templates', 'templates (Pick)'], ['tm', '3D map (TemplateMatch)'], ['filament', 'traced filaments (Pick)'],
  ['deep', 'learned: particles (DeepPick)'], ['fnet', 'learned: filaments (FilamentNet)']];
const livePick = {kind: 'blob', width: '', step: ''};
function pickerRow(template = false) {
  const fil = !template && livePick.kind === 'filament';
  return `<div class="lv-opts lv-newpk"><label title="the kind of the stage's next picking job">New picker <select data-pk="kind" aria-label="kind of picker">${LIVE_PICKERS.filter(([k]) => !template || k === 'tm').map(([k, l]) => `<option value="${k}" ${k === livePick.kind ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select></label>
    ${fil ? `<label title="the filament's outer diameter (Å): filaments are traced and segments placed along them">width (Å) <input type="number" step="any" min="0" data-pk="width" value="${esc(livePick.width)}"></label><label title="distance between segment centres along a filament (Å), usually a whole number of helical rises; empty: half the width">step (Å) <input type="number" step="any" min="0" data-pk="step" value="${esc(livePick.step)}"></label>` : ''}
    <button class="lv-small" data-pk="go" title="the job form of this picker, filled in: its job becomes the pick stage's">Set up…</button></div>`;
}
// more pickers beside the stage's job, merged by best peak (mergepicks.py): their job numbers, the rule, a consensus
// the refine stage near the particles' Nyquist: the re-extraction box proposed, confirmed (or put away) by the user
function reextractAsk(s) {
  const a = s.reextract_ask;
  if (!a) return '';
  return `<div class="lv-ask" role="group" aria-label="re-extraction"><div>The map (${a.res_a} Å) is near the particles' Nyquist (${a.nyquist_a} Å at ${a.apix} Å/px). Refine a re-extraction at ${a.new_apix} Å/px (in the proposed box)?</div>
    <label>Box <input type="number" class="lv-rebox" min="10" step="1" value="${a.box_a}" data-mic="${a.mic_apix}" title="cut at the micrographs' ${a.mic_apix} Å/px; Fourier-cropped where a refinement of the particles would not fit the GPU with padding"> Å <span class="muted lv-repx">${a.box_px} px</span></label>
    <button class="lv-small go" data-reext="yes" title="the next rounds refine a full-size re-extraction of the selection in this box">Re-extract</button><button class="lv-small" data-reext="no" title="the refinement goes on with the particles it has; not asked again (the stage's settings still set it)">Not now</button></div>`;
}
// the Live nodes whose rounds hang off this stage (made in the Nodes view): one line each, a click shows the newest round
function nodesRow(s) {
  const ns = ((liveData && liveData.nodes) || []).filter(n => n.stage === s.stage);
  if (!ns.length) return '';
  return `<div class="lv-nodes">${ns.map(n => `<div class="lv-why lv-node"${n.round ? ` data-round="${esc(n.round)}"` : ''} title="a Live node: ${esc(n.trigger || '')}${n.round ? ' · click: its newest round below' : ''}">↳ <b>${esc(n.id)}</b> ${esc(n.title)} · ${esc(n.state || '')}${n.round ? ` · ${esc(n.round)} ${esc(n.round_status || '')}` : ''}${n.why ? ` · ${esc(n.why)}` : ''}</div>${n.during == null ? '' : `<div class="lv-why lv-during"><label title="${esc(LV_DURING)}"><input type="checkbox" data-during="${esc(n.id)}"${n.during ? ' checked' : ''}> Run during collection</label> <span class="muted">${esc(LV_DURING)}</span></div>`}`).join('')}</div>`;
}
// a node that needs particles with poses from the refinement (3D classes, a local refinement): its switch on the card
const LV_DURING = 'Runs on the best refinement round so far while movies come in, and again on the final refinement, unless the round it took ended as the best. Uses GPU time beside the streams.';
// a stream given new settings (livestream.py): every item again by a new job catching up, or new items from now on
function streamRow(s) {
  const c = s.catchup, rv = (s.revisions || [])[s.revisions ? s.revisions.length - 1 : 0];
  const noun = {motion: 'movie', pick: 'micrograph', extract: 'micrograph'}[s.stage] || 'item';
  const a = c ? `<div class="lv-why" title="the stage keeps its job until the new one has caught up, then switches to it once">New settings: <b>${esc(c.name)}</b> (${esc(c.status)}) does every ${noun} again: ${(+c.done || 0).toLocaleString()} done${c.left != null ? `, ${(+c.left).toLocaleString()} left` : ''}</div>` : '';
  const b = rv ? `<div class="lv-why">New settings from ${noun} ${(+rv.at + 1).toLocaleString()} on: ${esc(Object.entries(rv.changed || {}).map(([k, v]) => `${k} ${v[0]} → ${v[1]}`).join(', '))}</div>` : '';
  return a + b;
}
// Save on a running stream: every item again, new items from now on, or keep the old settings -> 'again' / 'new' / null
// Live templates (livetemplates.py): add one's nodes and pickers to the session, or save the session's nodes as one
async function liveTemplates(d) {
  let ts;
  try { ts = (await api('/api/project/session/templates')).templates; } catch (e) { alert(e.message); return; }
  const nodes = (d && d.nodes) || [];
  const dlg = document.createElement('dialog');
  dlg.className = 'askdlg lv-tpldlg'; dlg.setAttribute('aria-label', 'Live templates');
  const row = t => `<li><b>${esc(t.name)}</b>${t.built_in ? '' : ' <span class="muted">(yours)</span>'}<br><span class="muted">${esc(t.about || '')}${t.pickers.length || t.nodes.length ? ' · adds ' + esc([...t.pickers.map(p => p + ' (picker)'), ...t.nodes].join(', ')) : ''}${t.locked.length ? ' · locked: ' + esc(t.locked.join(', ')) : ''}</span>
    ${t.pickers.length || t.nodes.length ? `<button type="button" class="lv-small" data-tpl="${esc(t.name)}">Add to this session</button>` : ''}</li>`;
  dlg.innerHTML = `<form method="dialog"><p><b>Live templates</b></p><ul class="lv-tpls">${ts.map(row).join('')}</ul>
    <p><b>Save this session's nodes as a template</b> <span class="muted">(its ${nodes.length} node${nodes.length === 1 ? '' : 's'} and the pick stage's extra pickers; saved for your user on this machine)</span></p>
    <label>Name <input id="ltpl-name" maxlength="80"></label> <label>About <input id="ltpl-about" maxlength="300"></label>
    <div class="askb"><button type="button" class="quiet" value="">Close</button><button type="button" id="ltpl-save">Save as a template</button></div>
    <p class="muted" id="ltpl-msg" role="status"></p></form>`;
  document.body.appendChild(dlg);
  const say = t => { dlg.querySelector('#ltpl-msg').textContent = t; };
  dlg.querySelector('.quiet').onclick = () => dlg.close();
  dlg.querySelectorAll('[data-tpl]').forEach(b => b.onclick = async () => {
    try { const r = await api('/api/project/session/template', {action: 'apply', name: b.dataset.tpl}); say(`${b.dataset.tpl}: ${r.nodes.length} node(s)${r.pickers ? `, ${r.pickers} picker(s)` : ''} added`); refresh(); }
    catch (e) { say(e.message); }
  });
  dlg.querySelector('#ltpl-save').onclick = async () => {
    try { const r = await api('/api/project/session/template', {action: 'save', name: dlg.querySelector('#ltpl-name').value, about: dlg.querySelector('#ltpl-about').value}); say(`saved as ${r.name}${r.left_out.length ? ' - left out: ' + r.left_out.join('; ') : ''}`); }
    catch (e) { say(e.message); }
  };
  dlg.addEventListener('close', () => dlg.remove());
  dlg.showModal();
}

function liveStreamAsk(pv) {
  return new Promise(resolve => {
    const n = pv.noun, ch = Object.entries(pv.changed || {}).map(([k, v]) => `${k} ${v[0]} → ${v[1]}`).join(', ');
    const c = pv.cost || {}, rec = k => pv.default === k ? ' · recommended for this change' : '';
    const d = document.createElement('dialog');
    d.className = 'askdlg lv-streamdlg'; d.setAttribute('aria-label', 'Apply changed settings to a running job');
    if (pv.busy) d.innerHTML = `<form method="dialog"><p><b>The settings of ${esc(pv.name)} stay as they are for now</b></p>
      <p>${esc(ch)}: ${esc(pv.busy)}.</p><div class="askb"><button type="button" value="" class="go">OK</button></div></form>`;
    else d.innerHTML = `<form method="dialog"><p><b>Apply the new settings to ${esc(pv.name)}?</b></p>
      <p>${esc(ch)}. The job has done ${(+pv.done).toLocaleString()} ${n}s${pv.status === 'running' ? ' and is still running' : ''}.</p>
      <p><b>Every ${n} again</b>${rec('again')}<br>A new job does the ${(+pv.done).toLocaleString()} ${n}s done so far, then follows new ones. ${esc(pv.name)} keeps feeding the line until the new one has caught up; then the stage and the jobs after it switch to it, once. About ${c.gpu_min} GPU-minutes${c.measured ? ' at today’s pace' : ' (estimated: no measure yet)'}, about ${c.wall_min} min on ${c.gpus} GPU${c.gpus > 1 ? 's' : ''}.</p>
      <p><b>New ${n}s from now on</b>${pv.no_new ? '' : rec('new')}<br>${pv.no_new ? `Not possible here: ${esc(pv.no_new)}.` : `${esc(pv.name)} uses the new settings from its next ${n} on${pv.status === 'running' ? ' (it stops and starts again to take them)' : ''}. The ${n}s done so far keep the old ones. No extra compute.`}</p>
      ${pv.why ? `<p class="muted">Why: ${esc(pv.why)}.</p>` : ''}
      <div class="askb"><button type="button" value="" class="quiet">Keep the old settings</button>
        <button value="new" class="${pv.default === 'new' && !pv.no_new ? 'go' : ''}"${pv.no_new ? ' disabled' : ''}>New ${n}s from now on</button>
        <button value="again" class="${pv.default === 'again' || pv.no_new ? 'go' : ''}">Do every ${n} again</button></div></form>`;
    document.body.appendChild(d);
    let answer = null;
    d.querySelectorAll('button').forEach(b => b.onclick = e => { e.preventDefault(); answer = b.value || null; d.close(); });
    d.addEventListener('cancel', () => { answer = null; });
    d.addEventListener('close', () => { d.remove(); resolve(answer); });
    d.showModal();
    const first = [...d.querySelectorAll('button')].find(b => b.value === pv.default && !b.disabled) || d.querySelector('button.go');
    if (first) first.focus();                          // (the busy answer has no default: its OK)
  });
}
function mergeRow(s) {
  if (s.template_route) return '';
  const o = s.options || {}, m = s.merge, also = (o.also || []).join(', ');
  const st = m ? `<div class="lv-why" title="Extract cuts the merged picks: picks closer than half the particle diameter are one particle, the one with the best peak kept">${m.name ? `<b>${esc(m.name)}</b> (${esc(m.status || '')}): ${(+m.picks || 0).toLocaleString()} picks merged from ` : 'merging '}${[s.job ? esc(s.job) : '', ...m.pickers.map(p => `${esc(p.name)} (${esc(p.status)}, ${(+p.done || 0).toLocaleString()} micrographs)`)].filter(Boolean).join(' + ')}</div>` : '';
  return `<div class="lv-opts lv-merge"><label title="other Pick / DeepPick jobs on the motion stage's micrographs (job numbers): they run live beside the stage's picker, and Extract cuts the picks of all of them merged by best peak. Empty: one picker">Merge with <input type="text" data-s="pick" data-o="also" value="${esc(also)}" placeholder="job numbers"></label>`
    + (also ? `<label title="rank: each pick's percentile within its own picker (pickers score on different scales); score: the raw scores; first: the stage's picker wins">Best peak by <select data-s="pick" data-o="merge_rule">${[['rank', 'rank'], ['score', 'raw score'], ['first', 'stage picker first']].map(([k, l]) => `<option value="${k}" ${o.merge_rule === k ? 'selected' : ''}>${l}</option>`).join('')}</select></label>`
      + `<label title="keep a particle only when this many pickers found it (1: every pick)">Found by at least <input type="number" min="1" step="1" data-s="pick" data-o="merge_min_sources" value="${+o.merge_min_sources || 1}"></label>` : '')
    + `</div>${st}`;
}
function wirePicker(d) {
  document.querySelectorAll('[data-pk]').forEach(el => {
    if (el.dataset.pk === 'go') { el.onclick = () => newPicker(d); return; }
    el.onchange = () => {
      livePick[el.dataset.pk] = el.value;
      if (el.dataset.pk !== 'kind') return;
      const row = el.closest('.lv-newpk'), html = document.createElement('div');
      html.innerHTML = pickerRow(); row.replaceWith(html.firstElementChild); wirePicker(d);
    };
  });
}
// a job form for a Live stage: liveReturn / liveStream / liveTemplate set by the caller stay for it (dash.js jobForm
// clears them for any other form)
function liveForm(type, params, edit) { liveFormOpening = true; return jobForm(type, params, edit); }
function newPicker(d) {
  const mot = d.stages.find(x => x.stage === 'motion'), mj = mot && jobs.find(j => j.name === mot.job);
  const p = mj ? {micrographs: mj.id} : {};
  Object.assign(p, newJobDefaults(d.stages.find(x => x.stage === 'pick')));
  const newest = ts => jobs.filter(j => ts.includes(j.type) && j.status === 'finished').sort((a, b) => b.id - a.id)[0];
  const k = d.route === 'template' ? 'tm' : livePick.kind;
  if (k === 'tm') {
    liveReturn = 'pick';
    return liveForm('TemplateMatch', p);
  }
  if (k === 'filament') {
    const w = +livePick.width, st = +livePick.step;
    Object.assign(p, {templates: 0}, w > 0 ? {filament_width_a: w} : {}, st > 0 ? {filament_step_a: st} : {});   // (no width: given in the form, at its top)
  } else if (k === 'templates') {
    const t = newest(['Class2D', 'ClassAverages', 'Projections']);   // (2D classes for sure; a Select: chosen in the form)
    Object.assign(p, {filament_width_a: 0}, t ? {templates: t.id} : {});
  } else if (k === 'deep' || k === 'fnet') {             // nothing trained again: the newest trained network's
    const type = k === 'deep' ? 'DeepPick' : 'FilamentNet', t = newest([type]);
    liveReturn = 'pick';
    return liveForm(type, Object.assign(p, t ? {network: t.id, positives: ''} : {}));
  } else Object.assign(p, {filament_width_a: 0, templates: 0});
  liveReturn = 'pick';
  liveForm('Pick', p);
}

// the select stage's rules: value, name on the card, what it does
const LIVE_RULES = [['resolution', 'resolution', 'classes at least as good as "Classes to (Å)" and holding at least the smallest share'],
  ['auto', 'auto', 'resolution and contrast of each class, as a Select job\'s Auto'],
  ['hand', 'by hand', 'you choose the classes (a Select job waits for your first choice); with "Carry my choice on" each new round keeps the classes holding most of the particles you kept, until you change it - else a Select waits for you every round. Ab initio and refine take the newest choice']];

// the micrograph gate's card: what it passes, the limits it judges by (the Motion & CTF page's micrograph panel),
// what was picked before the limits left it out
const LIMIT_NAMES = {ctf_fit_a: 'CTF fit', defocus_a: 'defocus', astigmatism_a: 'astigmatism', ctf_score: 'CTF score', phase_shift_deg: 'phase shift',
  ctf_tilt_deg: 'CTF tilt', drift_a: 'drift', local_rms_a: 'local motion', ice_a: 'ice', ice_ring: 'water ring', ctf_failed: 'CTF fit failed'};   // = livesession.LIMIT_TEXT
function liveGateHtml(s) {
  const by = s.rejected_by || {}, hand = s.by_hand || {};
  const why = Object.entries(by).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${n.toLocaleString()} ${LIMIT_NAMES[k] || k}`).join(' · ');
  const lims = (s.limits || []).map(l => `<span class="lv-rule">${esc(l)}</span>`).join('');
  return `<div class="lv-rules" title="${esc(s.about || '')}">${s.job ? (lims || '<span class="muted">no limits: every micrograph passes</span>')
      + (hand.left_out || hand.kept ? `<span class="lv-rule">by hand: ${hand.left_out || 0} left out, ${hand.kept || 0} kept</span>` : '') : ''}
    ${s.panel || !s.job ? `<button class="lv-small" data-limits="1" title="the Motion & CTF page's micrograph panel: limits on every plot, micrographs kept or left out by hand - saved there, applied at once to the micrographs not picked yet">Set limits…</button>` : ''}</div>`
    + (s.rejected ? `<div class="lv-why" title="why the micrographs are left out (a micrograph may fail several limits)">left out: ${esc(why || s.rejected.toLocaleString())}</div>` : '')
    // why their CTF fits failed (curate.failed_counts: no Thon rings agree, defocus at a search bound ...)
    + (Object.keys(s.ctf_failed_by || {}).length ? `<div class="lv-why" title="${esc(s.ctf_failed_note || '')}">CTF fit failed: ${esc(Object.entries(s.ctf_failed_by).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${n.toLocaleString()} ${k}`).join(' · '))}</div>` : '')
    // kept although flagged (curate.FLAGS: astigmatism over 2,000 Å by default): counted, a limit leaves them out
    + (Object.keys(s.flagged || {}).length ? `<div class="lv-why" title="${esc(s.flag_note || 'kept: a limit on the micrograph panel leaves them out')}">flagged, kept: ${esc(Object.entries(s.flagged).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${n.toLocaleString()} ${LIMIT_NAMES[k] || k}`).join(' · '))}</div>` : '')
    + (s.late ? `<div class="lv-stall" title="micrographs picked before the limits were tightened">${esc(s.late)}</div>` : '')
    + (s.job && s.state !== 'stopped' && s.applied === false ? `<div class="lv-why">the pick stage's job does not take it yet</div>` : '');
}

function card(s) {
  const automatic = s.template_route && ['reconstruct', 'refine'].includes(s.stage);
  const opts = Object.entries(s.options).filter(([k]) => !(automatic && ['reextract_box_a', 'continuous'].includes(k))
    && !['rules', 'settings', 'rule', 'regions', 'invert', 'also', 'merge_rule', 'merge_min_sources'].includes(k));
  const tmpl = s.options.settings && Object.keys(s.options.settings).length
    ? `<div class="lv-key muted" title="the settings its first job gets (⚙)">settings: ${esc(Object.entries(s.options.settings).filter(([k, v]) => v !== '' && v != null).slice(0, 4).map(([k, v]) => k + ' ' + v).join(', '))}</div>` : '';
  const cands = jobs.filter(j => s.types.includes(j.type)).sort((a, b) => b.id - a.id);
  const last = s.last ? `<div class="lv-why" title="the stage's last finished job">last: <b>${typeof s.last.done === 'number' ? s.last.done.toLocaleString() : esc(String(s.last.done))}</b> ${esc(s.last.unit || '')}${s.last.particles != null && s.last.unit !== 'particles' ? ' · ' + (+s.last.particles).toLocaleString() + ' particles' : ''} <span class="muted">(${esc(s.last.job)})</span></div>` : '';
  const nums = s.done == null ? `<span class="muted">${s.job ? 'no result yet' : s.stage === 'gate' ? 'no job of its own: its rules are applied to each 2D round\'s particles' : 'no job yet'}</span>${last}`
    : `<b>${typeof s.done === 'number' ? s.done.toLocaleString() : esc(String(s.done))}</b> <span class="muted">${esc(s.unit || '')}</span>`
      + (s.picks != null ? ` <span class="muted">· ${(+s.picks).toLocaleString()} picks</span>` : '')
      + (s.picks_per_mic != null ? ` <span class="muted">· ${s.picks_per_mic.toLocaleString()} per micrograph</span>` : '')
      + (s.particles != null && s.unit !== 'particles' ? ` <span class="muted">· ${(+s.particles).toLocaleString()} particles</span>` : '')
      + (s.tilts != null ? ` <span class="muted">· ${(+s.tilts).toLocaleString()} tilts</span>` : '')
      + (s.rounds ? ` <span class="muted">· round ${s.best_round || '–'} best of ${s.rounds}</span>` : '')
      + (s.compare_a ? ` <span class="muted" title="the best round in the rounds' one fixed mask (unmasked unless the refinement names a mask): rounds are ranked by it, not by each round's own mask">· ${(+s.compare_a).toFixed(2)} Å in one mask</span>` : '')
      + (s.waiting ? ` <span class="lv-wait">· ${s.waiting.toLocaleString()} waiting</span>` : '')
      + (s.waiting_series && Object.keys(s.waiting_series).length ? `<div class="lv-why" title="${esc(Object.entries(s.waiting_series).map(([n, w]) => n + ': ' + w).join('\n'))}">${Object.keys(s.waiting_series).length} tilt series not complete yet</div>` : '') + last;
  const movie = ['motion', 'micgate', 'pick', 'extract'].includes(s.stage) || (LIVE_STA.includes(s.stage) && s.stage !== 'tomo_refine');     // (their summaries lag the catalog: no key)
  const eta = s.eta_s != null ? ` · in ~${liveAgo(s.eta_s)}` : '';
  // a job beside its running input (scheduler.FOLLOWS: e.g. picking the micrographs a MotionCtf has made so far)
  const beside = s.beside ? `<div class="lv-beside" title="it takes the micrographs as they come and ends after ${esc(s.beside.job)}">running beside <b>${esc(s.beside.job.slice(0, 3))}</b>: ${(+s.beside.done || 0).toLocaleString()}${s.beside.total ? ' of ' + (+s.beside.total).toLocaleString() : ''} micrographs ${s.beside.type && s.beside.type !== 'MotionCtf' ? 'picked ' : ''}so far</div>` : '';
  // a job that keeps running for the session (live): what it does now, its round, when it last did something
  const lv = s.live;
  const lvTxt = lv ? (lv.state === 'running' || ['working', 'waiting', 'gain', 'classifying', 'refining', 'waiting_particles', 'ending'].includes(lv.state)
    ? 'running' : lv.state || '') + (lv.paused ? ' · paused' : '') + (lv.round ? ` · round ${lv.round}` : '')
    + (lv.last_s != null ? ` · last update ${liveAgo(lv.last_s)} ago` : '') + (lv.ending && !['finished', 'ended', 'cancelled', 'failed'].includes(lv.state) && !['finished', 'cancelled', 'failed'].includes(s.job_status) ? ' · ends once it has what came' : '') : '';
  const live = lv ? `<div class="lv-beside" title="one job for the whole session: it takes new data as it comes and ends when the session ends it">● live ${esc(lvTxt)}</div>` : '';
  // a failed / stopped movie job: the same job again, what it did kept (scheduler.resume_job; a live one: ▶ does it)
  const resume = s.resumable && !lv ? `<div class="lv-res"><span>${esc(s.job_status === 'failed' ? 'it failed' : 'it was stopped')}: Resume keeps what it did and goes on</span><button class="lv-small go" data-resume="${esc(s.job)}">Resume</button></div>` : '';
  const refused = liveRefused[s.stage] ? `<div class="lv-err" title="the stage keeps its job">not taken: ${esc(liveRefused[s.stage])}</div>` : '';
  // a stage's job on a cluster lane: one long cluster job there - queued / pending / running on which node, since when,
  // when the node last took new work from the dashboard's inbox (livesession._cluster_row)
  const cl = s.cluster ? `<div class="lv-why" title="this stage's job runs on the cluster lane ${esc(s.cluster.lane || '')}: one cluster job for the session, fed new work by the dashboard while it runs">${esc(s.cluster.text || '')}</div>` : '';
  const info = refused + live + cl + (lv ? '' : beside) + resume + (s.error ? `<div class="lv-err">${esc(s.error)}</div>` + (s.log_tail && s.log_tail.length ? `<pre class="lv-tail">${esc(s.log_tail.join('\n'))}</pre>` : '') : '')
    + (s.stall ? `<div class="lv-stall">⚠ ${esc(s.stall)}</div>` : '')
    + (s.flag ? `<div class="lv-stall" title="${esc((s.flag.reasons || []).join(' '))} - a warning: the session goes on">⚠ ${esc(s.flag.text)}</div>` : '')
    + (s.left_out ? `<div class="lv-why" title="micrographs its input made that this job does not take, by its own rules (its micrograph gate, the micrograph panel's limits, purged or unreadable ones): not waiting - the session does not start it again for them">${esc(s.left_out)}</div>` : '')
    + (s.steep ? `<div class="lv-stall" title="local defocus (MotionCtf steep_planes tilted): planes steeper than 30 deg are used only while the collection reads as tilted">⚠ ${esc(s.steep)}</div>` : '')
    + (s.warn ? `<div class="lv-stall" title="${esc(s.warn)}">${esc(s.warn.length > 160 ? s.warn.slice(0, 157) + '…' : s.warn)}</div>` : '')
    + (s.gain ? `<div class="${s.gain.warn ? 'lv-stall' : 'lv-why'}" title="the movies' fixed detector pattern (gainest.py): checked in every run; the MotionCtf page's gain card has the numbers">${esc(s.gain.text)}</div>` : '')
    + (s.pending ? `<div class="lv-pend"><span>auto off: would ${esc(s.pending)}</span><button class="lv-small" data-once="${s.stage}">Run once</button></div>` : '')
    + (s.why && s.why !== s.stall ? `<div class="lv-why">${esc(s.why)}${eta}</div>` : '')   // (a refused stop: said once, as the stall)
    + (s.stage === 'abinitio' && s.state === 'running' && s.job_status === 'finished' ? `<div class="lv-pend"><span>a poor or failed start map?</span><button class="lv-small" data-abagain title="a new ab initio map on the newest selection; the refinement then starts again from it (its earlier rounds stay)">▶ Ab initio again</button></div>` : '')
    + (s.helical ? `<div class="lv-why" title="the helical symmetry search scores rise / twist candidates on the C1 map (and those of the 2D classes' power spectra), then queues the helical refinement itself (coarse first when the map does not resolve the rise)">${esc(s.helical.text)}${s.helical.map ? ` <button class="lv-small go" data-helsym="${esc(s.helical.map)}" data-helidx="${esc(s.helical.index || '')}">Find the helical symmetry…</button>` : ''}</div>` : '');
  const rule = s.stage === 'select' ? `<label class="lv-why" title="${esc(s.help.rule || '')}">Rule <select data-rule="1" aria-label="selection rule">
      ${LIVE_RULES.map(([r, l, t]) => `<option value="${r}" title="${esc(t)}" ${r === s.options.rule ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select></label>`
      + (s.choose ? `<div class="lv-pend"><span>${esc(s.choose)} waits for your choice</span><button class="lv-small go" data-choose="${esc(s.choose)}" title="the classes of the newest 2D round: click the ones to keep, then Save">Choose the classes…</button></div>` : '') : '';
  const gate = s.stage === 'micgate' ? liveGateHtml(s) : '';
  // what can be changed while the session runs (web/livedyn.js): pick threshold, re-extraction, gate limits, the choice
  const dyn = typeof LiveDyn === "undefined" ? '' : (['motion', 'pick', 'extract'].includes(s.stage) ? LiveDyn.counts(s) : '')
    + (s.stage === 'pick' ? LiveDyn.pick(s) : s.stage === 'extract' ? LiveDyn.extract(s)
    : s.stage === 'micgate' ? LiveDyn.gate(s) : s.stage === 'select' ? LiveDyn.select(s) : '');
  return `<div class="lv-card ${s.stage === liveFocus ? 'on' : ''} ${s.error ? 'lv-bad' : s.stall ? 'lv-stalled' : ''}" data-s="${s.stage}">
    <div class="lv-top"><b>${esc(s.name)}</b><span class="lv-pill ${s.state}">${LIVE_ICON[s.state]} ${s.state}</span></div>
    ${automatic ? `<div class="lv-key">${s.job ? esc(s.job) : 'Created when the input is ready'}</div>` : `<select class="lv-job" data-s="${s.stage}" aria-label="${esc(s.name)} job">
      <option value="">— choose a job —</option>
      ${liveJobOptions(s, cands)}
      ${s.stage === 'micgate' ? `<option value="+panel" title="a gate that follows the micrograph panel of the Motion & CTF job: its limits and the micrographs kept or left out there by hand, applied at once">+ the micrograph panel's limits${s.motion_job ? ' (' + esc(s.motion_job.slice(0, 3)) + ')' : ''}</option>` : ''}
      <option value="+new">+ new ${esc((types[s.types[0]] || {}).name || s.types[0])} job…</option>
      ${s.stage === 'pick' && !s.template_route && s.types.includes('TemplateMatch') ? '<option value="+tm">+ new template matching (TemplateMatch) job…</option>' : ''}
      ${s.stage === 'pick' && !s.template_route ? '<option value="+fil" title="a Pick job that traces filaments (give their width) and places segments along them, each with its direction and filament number">+ new filament tracing (Pick) job…</option>' : ''}
      ${s.stage === 'pick' && s.types.includes('DeepPick') ? '<option value="+deep" title="a DeepPick job with the network of a DeepPick job trained before (nothing trained again): it picks the motion stage\'s micrographs as they come">+ new learned picker (DeepPick) from a trained network…</option>' : ''}
      ${s.stage === 'pick' && s.types.includes('FilamentNet') ? '<option value="+fnet" title="a FilamentNet job with the network of a FilamentNet job trained before (nothing trained again): it traces the motion stage\'s micrographs as they come">+ new learned filament picker (FilamentNet) from a trained network…</option>' : ''}</select>`}
    <div class="lv-num">${nums}</div>
    ${livePreviewHtml(s)}
    ${tmpl}<div class="lv-key muted" title="${esc(s.key || '')}">${s.job ? esc(s.job_status || '') + (s.key && !movie && tidyKey(s.key) ? ' · ' + esc(tidyKey(s.key)) : '') : ''}</div>
    ${info}${rule}${gate}${dyn}${streamRow(s)}${reextractAsk(s)}${nodesRow(s)}${s.stage === 'pick' ? pickerRow(s.template_route) + mergeRow(s) : ''}
    ${s.stage === 'reconstruct' ? '<div class="lv-why"><b>Template bias</b> · Density in the template is expected in maps at these poses. Test a feature with a baited template that omits a sphere around it (omit_sphere).</div>' : ''}
    ${automatic && s.stage === 'refine' ? '<div class="lv-why">Continuous refinement starts from the best reconstruction. Later rounds use the best refinement so far.</div>' : ''}
    ${opts.length ? `<div class="lv-opts">${opts.map(([k, v]) => k === 'lane'
      ? `<label title="${esc(s.help[k] || '')}">Runs on <select data-s="${s.stage}" data-o="lane">${s.form ? `<option value="" ${v ? '' : 'selected'}>Automatic</option>${laneOptions(v || ' ')}` : laneOptions(v)}</select></label>`
      : k === 'sym' ? `<label title="${esc(s.help[k])}">Symmetry <input type="text" data-o="sym" data-s="reconstruct" value="${esc(v)}" placeholder="From picker"></label>`
      : typeof v === 'boolean' ? `<label class="lv-bool" title="${esc(s.help[k] || '')}"><input type="checkbox" ${v ? 'checked' : ''} data-s="${s.stage}" data-o="${k}" data-bool="1"> ${esc(liveLabel(k, s.stage))}</label>`
      : `<label title="${esc(s.help[k] || '')}">${esc(liveLabel(k, s.stage))}
      <input type="number" step="any" value="${v}" data-s="${s.stage}" data-o="${k}"></label>`).join('')}</div>` : ''}
    ${s.stage === 'gate' ? (typeof LiveDyn !== "undefined" ? LiveDyn.filter(s) : '') : ''}
    <div class="lv-ctl">
      <button class="lv-b go" data-st="running" data-s="${s.stage}" aria-label="start" title="${!liveCanStart(s) ? 'running' : s.state === 'running' ? 'try its job again' : 'start: its job runs and takes new data as it comes (a stopped one is resumed)'}" ${liveCanStart(s) && (s.job || ['micgate', 'class2d', 'select', 'abinitio', 'refine', 'reconstruct', 'gate'].includes(s.stage) || LIVE_STA.includes(s.stage)) ? '' : 'disabled'}>▶</button>
      <button class="lv-b" data-st="paused" data-s="${s.stage}" aria-label="pause" title="${s.state === 'paused' ? 'paused' : 'pause: its job takes nothing new until ▶ (it keeps what it has)'}" ${s.state === 'paused' ? 'disabled' : ''}>❚❚</button>
      <button class="lv-b stop" data-st="stopped" data-s="${s.stage}" aria-label="stop" title="${liveCanStop(s) ? 'stop: pause, and stop its running job' : 'stopped'}" ${liveCanStop(s) ? '' : 'disabled'}>■</button>
      ${s.stage === 'reconstruct' || (automatic && s.job) ? '' : `<button class="lv-b" data-cfg="${s.stage}" aria-label="settings" title="this job's settings (a new job with them, used from now on)">⚙</button>`}
      <label class="lv-auto" title="off: the stage waits for you instead of starting runs itself"><input type="checkbox" data-auto="${s.stage}" ${s.auto ? 'checked' : ''}> auto</label></div></div>`;
}

// A new movie job follows the input chosen on this page, even if another job finished more recently.
function liveInputs(d, stage) {
  const link = {motion: ['import', 'movies'], micgate: ['motion', 'micrographs'], pick: ['motion', 'micrographs'],
    extract: ['pick', 'picks'], class2d: ['extract', 'particles']}[stage];
  if (!link) return {};
  const up = d.stages.find(x => x.stage === link[0]), j = up && jobs.find(j => j.name === up.job);
  return j ? {[link[1]]: j.id} : {};
}

// The session's prefill for a stage's forms (livesession._status "form": stage input, continuous 2D, lane). The server
// sends it only when the user has cluster lanes (lanes.user_clusters); without it every form opens as before.
let liveTemplateForm = null;                 // the form of the stage whose template (first job's settings) is being edited
function newJobDefaults(s) {
  if (!s?.form) return undefined;
  // A new GPU picker has its own Run on choice even when the previous picker was manual.
  return s.job_type === 'ManualPick' ? {...s.form, lane: {name: LANES?.default_lane || 'local'}} : s.form;
}

function openLiveForm(d, s, j) {
  liveReturn = s.stage;
  const form = newJobDefaults(s);
  if (['queued', 'waiting'].includes(j.status)) {
    // A settings edit keeps the physical inputs (including gated snapshots), lane and resources.
    const params = {...j.params};
    if (s.stage === 'class2d' && params.particles === form.particles) params.stream = form.stream;
    return liveForm(j.type, params, j.name);
  }
  liveForm(j.type, {...j.params, ...form}, null);
}

function liveTemplateRequest(stage, settings, lane) {
  if (!liveTemplateForm || stage.startsWith('tomo_')) return {stage, options: {settings}};
  const options = {settings, ...(lane === undefined ? {} : {lane: lane || 'local'})};
  if (stage === 'class2d') {
    const {stream, ...rest} = settings;
    Object.assign(options, {continuous: stream, settings: rest});
  }
  return {stage, options};
}

function wire(d) {
  document.querySelectorAll('[data-helsym]').forEach(b => b.onclick = ev => { ev.stopPropagation();
    const idx = b.dataset.helidx ? jobs.find(x => x.name === b.dataset.helidx || String(x.id) === b.dataset.helidx) : null;
    liveReturn = 'refine';
    // (the map search and the 2D classes' layer lines: what the earlier HelicalSearch with the 2D stage as its index ran)
    liveForm('HelicalSymmetry', Object.assign({map: +b.dataset.helsym, then_refine: 'auto', map_layer_lines: false, scan: 'off'},
                                             idx ? {segments: idx.id} : {})); });
  // a refusal (a job that cannot run there: livesession._stage_problem) is said on the stage's card, not in an alert
  // (from: the field whose change it sends - left once it is answered, so its card is drawn with the new value; a
  // field the person moved on to meanwhile, by Tab, keeps the focus and what is typed in it)
  const set = (body, from) => api('/api/project/session', {...body, brief: true})   // (brief: no status sent back)
    .then(() => { delete liveRefused[body.stage]; })
    .catch(e => { if (body.stage && body.job !== undefined) liveRefused[body.stage] = e.message; else alert(e.message); })
    .then(() => { if (from && document.activeElement === from) from.blur(); refresh(); });
  document.querySelectorAll('.lv-card').forEach(c => c.onclick = ev => { if (ev.target.closest('button, select, input, label')) return; focusStage(c.dataset.s); });
  document.querySelectorAll('.lv-job').forEach(sel => sel.onchange = () => {
    const s = d.stages.find(x => x.stage === sel.dataset.s);
    if (sel.value === '+new') { liveReturn = s.stage; return liveForm(s.types[0], {...liveInputs(d, s.stage), ...newJobDefaults(s)}); }
    if (sel.value === '+panel') return set({stage: s.stage, job: 'panel'});
    if (sel.value === '+tm') { livePick.kind = 'tm'; return newPicker(d); }
    if (sel.value === '+fil') { livePick.kind = 'filament'; return newPicker(d); }
    if (sel.value === '+deep' || sel.value === '+fnet') {   // a learned picker: the motion stage's micrographs, the newest
      livePick.kind = sel.value === '+deep' ? 'deep' : 'fnet';   // finished DeepPick's / FilamentNet's network
      return newPicker(d);
    }
    set({stage: s.stage, job: sel.value}, sel);
  });
  document.querySelectorAll('#lgrid [data-st]').forEach(b => b.onclick = () => set({stage: b.dataset.s, state: b.dataset.st}));
  document.querySelectorAll('[data-auto]').forEach(c => c.onchange = () => set({stage: c.dataset.auto, auto: c.checked}));
  document.querySelectorAll('.lv-opts input[data-o]').forEach(i => i.onchange = () => set({stage: i.dataset.s, options: {[i.dataset.o]: i.dataset.bool ? i.checked : i.type === 'text' ? i.value : +i.value}}, i));
  document.querySelectorAll('.lv-opts select[data-o]').forEach(i => i.onchange = () => set({stage: i.dataset.s, options: {[i.dataset.o]: i.value === 'local' && !d.stages.find(x => x.stage === i.dataset.s)?.form ? '' : i.value}}, i));
  document.querySelectorAll('[data-rule]').forEach(r => r.onchange = () => set({stage: 'select', options: {rule: r.value}}, r));
  document.querySelectorAll('[data-once]').forEach(b => b.onclick = () => set({stage: b.dataset.once, once: true}));
  document.querySelectorAll('#lgrid [data-abagain]').forEach(b => b.onclick = () => liveAbAgain());
  document.querySelectorAll('#lgrid .lv-node[data-round]').forEach(b => b.onclick = () => { liveFocusJob = b.dataset.round; focusJob(b.dataset.round); });
  document.querySelectorAll('#lgrid [data-during]').forEach(c => c.onchange = async () => {
    try { await api('/api/project/session/branch', {action: 'trigger', id: c.dataset.during, trigger: {during_collection: c.checked}}); }
    catch (e) { alert(e.message); }
    refresh();
  });
  document.querySelectorAll('#lgrid .lv-rebox').forEach(i => i.oninput = () => { const px = i.closest('.lv-ask').querySelector('.lv-repx'); px.textContent = `${Math.round(+i.value / +i.dataset.mic)} px`; });
  document.querySelectorAll('#lgrid [data-reext]').forEach(b => b.onclick = async () => {
    const box = +b.closest('.lv-ask').querySelector('.lv-rebox').value;
    try { await api('/api/project/session', {refine_reextract: b.dataset.reext === 'no' ? {no: true} : {box_a: box}}); refresh(); }
    catch (e) { alert(e.message); }
  });
  document.querySelectorAll('[data-cfg]').forEach(b => b.onclick = () => liveStageSettings(d, b.dataset.cfg));
  document.querySelectorAll('[data-gate]').forEach(b => b.onclick = () => openGate(d));
  document.querySelectorAll('[data-limits]').forEach(b => b.onclick = () => focusStage('motion'));
  document.querySelectorAll('[data-choose]').forEach(b => b.onclick = () => focusStage('select'));
  wirePicker(d);
  if (typeof LiveDyn !== "undefined") LiveDyn.wire(d, set);
  document.querySelectorAll('[data-resume]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try { await api('/api/project/resume', {job: b.dataset.resume}); await load(); refresh(); }
    catch (e) { b.disabled = false; alert(e.message); }
  });
}

// a stage's settings (its card's ⚙, a stage node's "All settings"): its job's form - a new job with them, used from
// now on - or, before its first job, the settings its first job gets
async function liveStageSettings(d, stage) {
  const s = d.stages.find(x => x.stage === stage);
  if (!s) return;
  if (s.stage === 'gate') return openGate(d);
  if (!s.job) {                            // no job yet: the form's settings become the stage's (its first job's)
    liveReturn = s.stage; liveTemplateForm = s.form || null;
    // with an Extract running, the 2D form makes the stage's first job (continuous: beside the extraction)
    liveTemplate = s.options.settings !== undefined && !(s.stage === 'class2d' && s.form?.particles);
    const params = liveInputs(d, s.stage);
    if (s.template_route && s.stage === 'refine') {
      const sym = d.stages.find(x => x.stage === 'reconstruct').options.sym;
      const pick = d.stages.find(x => x.stage === 'pick').job;
      params.sym = sym || (pick && (await api('/api/project/job?job=' + encodeURIComponent(pick))).params.sym) || 'C1';
    }
    return liveForm(s.types[0], {...params, ...s.options.settings, ...newJobDefaults(s)});
  }
  const j = await api('/api/project/job?job=' + encodeURIComponent(s.job));      // its settings (params)
  if (j.type === 'Select') return showJob(j.name);
  if (s.form) return openLiveForm(d, s, j);
  liveReturn = s.stage;
  liveStream = ['motion', 'pick', 'extract'].includes(s.stage) && j.status === 'running' ? s.stage : null;   // (Save asks)
  // a change still waiting for the job to stop is what it runs with next: shown, so Save does not set it back
  const pend = liveStream ? ((j.params || {}).live_new_settings || {}).values || {} : {};
  liveForm(j.type, {...(j.params || {}), ...pend}, ['queued', 'waiting'].includes(j.status) ? j.name : null);
}

function openGate(d) {
  const ex = d.stages.find(x => x.stage === 'extract'), g = d.stages.find(x => x.stage === 'gate');
  const src = ex.job || (jobs.filter(j => ['Extract', 'Select', 'CtfRefine', 'Polish'].includes(j.type) && j.status === 'finished').sort((a, b) => b.id - a.id)[0] || {}).name;
  if (!src) return alert('Choose the Extract stage\'s job first: the gate shows its particles.');
  valuesPage(src, {rules: g.options.rules || [], regions: g.options.regions || [], invert: !!g.options.invert});
}

async function focusStage(stage) {
  if (!$('#livepage')) return;            // (a caller of a Live page left - a route change answering late: the page shown since keeps its loads)
  liveFocus = stage; liveFocusJob = null;
  const gen = ++pageGen;
  document.querySelectorAll('.lv-card').forEach(c => c.classList.toggle('on', c.dataset.s === stage));
  let d;      // (a failure of a choice since superseded says nothing: its caller would alert over the stage shown now)
  try { d = await api('/api/project/session'); } catch (e) { if (liveFocus === stage && gen === pageGen && $('#livepage')) throw e; return; }
  const s = d.stages.find(x => x.stage === stage);
  if (liveFocus !== stage || gen !== pageGen || !$('#livepage')) return;
  if (!s || !s.job) {
    current = null;
    $('#stage')._jobStatus = null;
    if ($('#stage')._tmOff) { try { $('#stage')._tmOff(); } catch (e) {} }      // (a TemplateMatch page there: it ends)
    $('#lfhead').innerHTML = `<h3>${esc(s ? s.name : stage)}</h3>`;
    $('#stage').innerHTML = `<p class="muted">No job for this stage yet: choose one in its card, or make a new one there.</p>`;
    return;
  }
  $('#lfhead').innerHTML = `<h3>${esc(s.name)} · ${esc(s.job)}</h3><button class="lv-small" id="lopen">Open the job page</button>`;
  $('#lopen').onclick = () => showJob(s.job);
  let j;
  // (an answer of an earlier choice of stage - failed too - leaves the stage shown now alone)
  try { j = await api('/api/project/job?job=' + encodeURIComponent(s.job)); } catch (e) { if (liveFocus === stage && gen === pageGen && $('#livepage')) $('#stage').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  if (liveFocus !== stage || gen !== pageGen || !$('#livepage')) return;
  current = j.name;                       // the job views watch `current` to keep updating
  $('#stage')._jobStatus = j.status;
  renderStage(j);
  if (!$('#stage').innerHTML.trim()) $('#stage').innerHTML = '<p class="muted">This job has no live view; its figures are on its page.</p>';
}

// any job of the project below the graph (jobgraph.js: a click on a job's node), as a stage's job is shown
async function focusJob(name) {
  // a model job: its own page (a model and its map in a 3D view are too much under the graph and the cards)
  const meta = (typeof jobs !== 'undefined' && Array.isArray(jobs) ? jobs : []).find(x => x.name === name);
  if (meta && ((types[meta.type] || {}).holds || []).includes('model')) { liveFocusJob = null; return showJob(name); }
  if (!$('#livepage')) return;            // (as focusStage: a Live page left)
  liveFocus = null; liveFocusJob = name;
  const gen = ++pageGen;
  document.querySelectorAll('.lv-card').forEach(c => c.classList.remove('on'));
  $('#lfhead').innerHTML = `<h3>${esc(name)}</h3><button class="lv-small" id="lopen">Open the job page</button>`;
  $('#lopen').onclick = () => showJob(name);
  let j;
  try { j = await api('/api/project/job?job=' + encodeURIComponent(name)); } catch (e) { if (liveFocus === null && gen === pageGen && $('#livepage')) $('#stage').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  if (liveFocus !== null || gen !== pageGen || !$('#livepage')) return;
  current = j.name;
  $('#stage')._jobStatus = j.status;
  renderStage(j);
  if (!$('#stage').innerHTML.trim()) $('#stage').innerHTML = '<p class="muted">This job has no live view; its figures are on its page.</p>';
}

// A card follows its own last completion. Picking may trail motion or skip a micrograph the gate left out.
function livePreviewHtml(s) {
  const p = s.preview;
  if (!p) return '';
  const label = s.stage === 'motion' ? 'CTF fit' + (p.ctf_fit_a > 0 ? ` ${p.ctf_fit_a.toFixed(2)} Å` : '')
    : `${p.picks.toLocaleString()} picks` + (p.threshold != null ? ` · threshold ${+p.threshold.toPrecision(4)}` : '');
  return `<div class="lv-preview"><div class="lv-key" title="${esc(p.stem)}">Latest · ${esc(p.stem)}</div>
    <div data-preview="${s.stage}"></div><div>${label}</div></div>`;
}

// Keep the two rendered thumbnails across grid redraws (e.g. elapsed time changing on another card).
// The raw picture's URL is shared across the stages. CelerisMicImg caches it and revalidates by ETag.
function livePreviews(grid, stages) {
  if (!grid || document.hidden) return;
  const cache = grid._previews || (grid._previews = {});
  for (const s of stages) {
    const p = s.preview;
    if (!p) continue;
    const slot = grid.querySelector(`[data-preview="${s.stage}"]`);
    if (!slot) continue;
    const q = new URLSearchParams({job: p.mc, stem: p.stem, v: p.image_t});
    const url = withProject('/api/project/micraw.png?' + q);
    const key = JSON.stringify([url, s.job, p]);
    let view = cache[s.stage];
    if (!view || view.key !== key || view.retry <= Date.now()) {
      const box = document.createElement('div');
      box.className = 'lv-thumbs';
      view = cache[s.stage] = {key, box};
      const cv = document.createElement('canvas');
      cv.setAttribute('role', 'img');
      cv.setAttribute('aria-label', s.stage === 'motion' ? 'Latest micrograph' : 'Latest micrograph with kept picks');
      box.append(cv);
      const fail = (el, message) => {
        el.replaceWith(message);
        view.retry = Date.now() + 30000;
      };
      const im = new Image();
      const raw = new Promise((resolve, reject) => {
        im.onload = () => resolve(im);
        im.onerror = reject;
        CelerisMicImg.show(im, url, 'live-' + s.stage);
      });
      if (s.stage === 'motion') {
        const ps = new Image();
        ps.alt = 'Power spectrum and fitted CTF';
        ps.onerror = () => fail(ps, 'CTF preview unavailable');
        ps.src = withProject('/api/project/ps.png?' + q);
        box.append(ps);
      }
      const picks = p.picks ? api('/api/project/micpicks?' + new URLSearchParams({job: s.job, stem: p.stem})) : null;
      Promise.all([raw, picks]).then(([img, pk]) => {
        if (cache[s.stage] === view) liveDrawPreview(cv, img, pk);
      }).catch(() => fail(cv, 'Preview unavailable'));
    }
    if (slot.firstChild !== view.box) slot.replaceChildren(view.box);
  }
}

function liveDrawPreview(cv, im, pk) {
  const scale = Math.min(1, 420 / Math.max(im.naturalWidth, im.naturalHeight));
  const width = Math.round(im.naturalWidth * scale), height = Math.round(im.naturalHeight * scale);
  CelerisMicDisplay.draw(cv, im, {width, height});
  if (!pk || !pk.shape || !pk.apix) return;
  const sx = width / (pk.shape[1] * pk.apix), sy = height / (pk.shape[0] * pk.apix);
  const radius = Math.max(2, (pk.diameter_a || 0) * sx / 2);
  const g = cv.getContext('2d');
  g.beginPath();
  pk.xy.forEach(([x, y], i) => {
    if (!pk.keep[i]) return;
    g.moveTo(x * sx + radius, y * sy);
    g.arc(x * sx, y * sy, radius, 0, 2 * Math.PI);
  });
  CelerisPickStyle.picks.stroke(g, 1);
}

// The session's GPU quota (livequota.py): a summary in the header, and a folded editor. Empty GPU list: any GPU of the
// queue; 0: no cap.
function liveQuotaHtml(u) {
  if (!u) return '';
  const q = u.quota;
  const now = u.limited ? ` · in use: ${u.held.length ? 'GPU ' + u.held.join(', ') : 'none'}${q.cluster_jobs ? ` · elsewhere ${u.elsewhere} of ${q.cluster_jobs}` : ''}` : '';
  return `<details id="lquota" class="lv-quota"><summary title="The session's jobs never use more than this">GPU quota: ${esc(u.text)}${esc(now)}</summary>
    <label>GPUs <input id="lqg" size="8" value="${esc(q.gpus.join(','))}" placeholder="any" aria-label="GPUs the session may use, e.g. 0,1"></label>
    <label>At most <input id="lqm" type="number" min="0" max="256" value="${q.max_gpus}" style="width:4.5em" aria-label="at most this many GPUs at once (0: no cap)"> at once</label>
    <label>Jobs elsewhere <input id="lqc" type="number" min="0" max="256" value="${q.cluster_jobs}" style="width:4.5em" aria-label="at most this many jobs on other machines at once (0: no cap)"></label>
    <button id="lqsave">Save</button></details>`;
}

function wireQuota(u) {
  const b = document.getElementById('lqsave');
  if (!b || !u) return;
  b.onclick = async () => {
    const gpus = document.getElementById('lqg').value.split(',').map(x => x.trim()).filter(Boolean);
    try {
      await api('/api/project/session', {quota: {gpus, max_gpus: +document.getElementById('lqm').value || 0,
                                                 cluster_jobs: +document.getElementById('lqc').value || 0}, brief: true});
      document.getElementById('lquota').open = false;
    } catch (err) { alert(err.message); }
    refresh();
  };
}
