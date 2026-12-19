// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The live session (livesession.py): the whole pipeline running while the microscope collects. Every stage is an
// ordinary job of its type - its settings are that job's form (⚙), its view that job's page (click a stage) - and the
// session decides when each runs again on what has arrived. Uses dash.js's globals (api, esc, jobs, types, ...).
let liveTimer2 = null, liveFocus = null;
const liveRefused = {};                    // stage -> why the session refused the job chosen for it (shown on its card)
const LIVE_ICON = {running: '▶', paused: '❚❚', stopped: '■'};
// a stage option's name on its card (the settings' own names stay in live.json and the tooltips say what they do)
const LIVE_LABEL = {min_fit: 'Minimum score (z)', pose_defocus: 'Use pick defocus', sym: 'Symmetry', missing_s: 'Movies missing: take after (s)', free_micrographs: 'Free micrographs once picked and extracted', stable_s: 'Settled after (s)', end_after_s: 'End after (s)', min_particles: 'Start at (particles)', min_final: 'At the end, from', first_after_s: 'Or after a pause of (s)', min_first: '... with at least',
  grow: 'Again when ×', continuous: 'Continuous', step: 'Next round after', every_s: 'Or every (s)', subset_cap: 'At most a round', max_res_a: 'Classes to (Å)',
  min_share: 'Smallest share', reextract_box_a: 'Re-extract box (Å)', rule: 'Rule', carry: 'Carry my choice on'};
// a size in GB as people read it: 279777 GB -> 280 TB
const liveSize = g => g >= 1000 ? `${(g / 1000).toFixed(g >= 10000 ? 0 : 1)} TB` : `${g.toFixed(0)} GB`;
const liveLabel = k => LIVE_LABEL[k] || (k.charAt(0).toUpperCase() + k.slice(1)).replace(/_/g, ' ').replace(/ a$/, ' (Å)').replace(/ s$/, ' (s)');

async function livePage(focus) {
  current = null; liveReturn = null; liveTemplate = false; renderList();
  if (focus) liveFocus = focus;
  $('#main').innerHTML = `<div id="livepage">
    <div class="jhead"><div class="title"><h1>Live session <span id="lkind"></span></h1>
      <div class="sub muted">Each stage is an ordinary job: ⚙ opens its settings and a click shows its page below. A stage runs
      again when its input has grown.</div></div>
      <div class="acts"><span id="lgpu" class="muted" style="font-size:12.5px"></span>
        <button class="lv-go" id="lstart">▶ Start all</button><button id="lpause">❚❚ Pause all</button><button class="lv-stop" id="lstop">■ Stop all</button></div></div>
    <div class="lv-stats" id="lroute"></div>
    <div class="lv-stats" id="lstats"></div>
    <div id="lreview"></div>
    <div class="lv-grid" id="lgrid">${window.skeleton ? skeleton('Loading the stages', 'grid') : '<p class="muted">loading…</p>'}</div>
    <div class="lv-low"><div class="lv-focus"><div class="lv-fhead" id="lfhead"></div><div id="stage"></div></div>
      <aside class="vcard lv-events"><h3>Events</h3><div id="levents"></div></aside></div></div>`;
  // every stage, also those without a job yet (2D, select, ab initio, refine make their first job themselves; a
  // gate without rules passes everything)
  const all = state => async () => {
    const d = await api('/api/project/session');
    for (const s of d.stages) if (s.state !== state) await api('/api/project/session', {stage: s.stage, state});
    refresh();
  };
  $('#lstart').onclick = all('running'); $('#lpause').onclick = all('paused');
  $('#lstop').onclick = async () => { if (await ask('Stop every stage? Their running jobs are stopped too.')) await all('stopped')(); };
  await loadLanes();                                     // (compute.js: the compute lanes a stage's first job may run on)
  await refresh();
  if (liveFocus) focusStage(liveFocus);
}

async function refresh() {
  clearTimeout(liveTimer2);
  if (!$('#livepage')) return;
  if (document.hidden && $('#lgrid') && $('#lgrid').querySelector('.lv-card')) { liveTimer2 = setTimeout(refresh, 5000); return; }   // (a hidden tab: drawn, then waits)
  let d, q = {};
  try { d = await api('/api/project/session'); q = await api('/api/project/queue'); }
  catch (e) {                               // the dashboard restarting, the network: shown, and tried again (the page
    $('#lstats').innerHTML = `<span class="lv-sb">the dashboard does not answer (${esc(e.message)}) - trying again every 5 s (running jobs go on: they are processes of their own)</span>`;
    liveTimer2 = setTimeout(refresh, 5000);  // stopped for good after one failed fetch)
    return;
  }
  if (!$('#livepage')) return;
  const open = document.activeElement && document.activeElement.closest && document.activeElement.closest('.lv-card');
  if (!open) liveHtml($('#lgrid'), d.stages.map(card).join(''));      // not while the user is typing in a card
  if (!open) livePreviews($('#lgrid'), d.stages);
  // the session's kind: single particles (movies -> 2D -> 3D) or subtomogram averaging (tilt series -> tomograms ->
  // subtomograms -> a refined average: livesta.py); changed only while no stage runs
  liveHtml($('#lkind'), `<select id="lkindsel" aria-label="kind of session" title="${d.running ? 'stop the session to change its kind' : 'single particles: movies to 2D classes and maps; subtomogram averaging: tilt series to tomograms, picks, subtomograms and a refined average'}" ${d.running ? 'disabled' : ''}>
    <option value="spa" ${d.kind !== 'sta' ? 'selected' : ''}>single particles</option><option value="sta" ${d.kind === 'sta' ? 'selected' : ''}>subtomogram averaging</option></select>`);
  if ($('#lkindsel')) $('#lkindsel').onchange = async e => {
    try { await api('/api/project/session', {kind: e.target.value}); } catch (err) { alert(err.message); }
    refresh();
  };
  const sta = d.kind === 'sta', template = d.route === 'template';
  liveHtml($('#lroute'), sta ? '' : `<label>Route <select id="lroutesel" aria-label="Live route">
    <option value="classical" ${template ? '' : 'selected'}>Classical</option>
    <option value="template" ${template ? 'selected' : ''}>Template poses</option></select></label>
    <span>${template ? 'TemplateMatch → Extract → Reconstruct → Refine' : 'Pick → Extract → Particle filter → 2D classes → Select → Ab initio → Refine'}</span>`);
  if ($('#lroutesel')) $('#lroutesel').onchange = async e => {
    try {
      await api('/api/project/session', {route: e.target.value});
      if (liveFocus) await focusStage(liveFocus);
    } catch (err) { e.target.value = d.route; alert(err.message); }
    refresh();
  };
  if (liveHtml($('#lstats'), d.kind === 'sta' ? liveStatsSta(d) : liveStats(d)) && d.kind !== 'sta' && window.CelerisStars) CelerisStars.liveBadge($('#lstats'));     // web/stars.js: "★ N starred" opens them
  if (liveHtml($('#lreview'), sta || template ? '' : liveReviewHtml(d))) wireReview(d);    // livereview.py
  const share = sta ? q.jobs_per_gpu : d.jobs_per_gpu;
  liveHtml($('#lgpu'), `${q.no_gpu ? 'No GPU here' : `${q.n_gpus || 1} GPU${(q.n_gpus || 1) > 1 ? 's' : ''}`} · Jobs per GPU
    <select id="ljpg" aria-label="jobs per GPU" title="Applies when jobs start. A job’s own setting takes priority.">
    ${sta ? '' : '<option value="0">Auto</option>'}
    ${[1, 2, 3, 4, 5, 6, 7, 8].map(n => `<option ${n === share ? 'selected' : ''}>${n}</option>`).join('')}</select>
    ${sta ? '' : `<label title="Experimental, off by default. Idle Live stages can release their GPU between passes and resume when needed.">
      <input type="checkbox" id="lyield" ${d.gpu_yield ? 'checked' : ''}> GPU yielding (experimental)</label>`}
    ${d.gpu_warning ? `<span class="warn">${esc(d.gpu_warning)}</span>` : ''}`);
  if ($('#lyield')) $('#lyield').onchange = async e => {
    try { await api('/api/project/session', {gpu_yield: e.target.checked}); }
    catch (err) { e.target.checked = d.gpu_yield; alert(err.message); }
    refresh();
  };
  $('#ljpg').onchange = async e => {
    try { await api(sta ? '/api/project/queue' : '/api/project/session', {jobs_per_gpu: +e.target.value}); }
    catch (err) { e.target.value = share; alert(err.message); }
    refresh();
  };
  liveHtml($('#levents'), d.events.length ? d.events.map(e => `<div class="lv-ev"><span class="muted">${new Date(e.t * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}</span> ${esc(e.text)}</div>`).join('')
    : '<p class="muted">Nothing yet: choose a job for each stage and start it.</p>');
  if (!open) wire(d);
  // A focused picker may have been replaced or started since its page was drawn (a queued job has no panel poll).
  const pick = liveFocus === 'pick' && d.stages.find(s => s.stage === 'pick');
  if (pick && $('#stage')._jobStatus !== undefined &&
      (pick.job !== current || pick.job_status !== $('#stage')._jobStatus)) focusStage('pick');
  // the header's Start / Pause / Stop all: greyed out when every stage is in that state already
  const every = st => d.stages.every(s => s.state === st);
  $('#lstart').disabled = every('running'); $('#lpause').disabled = every('paused'); $('#lstop').disabled = every('stopped');
  if (typeof liveButton === 'function') liveButton(q.live);        // dash.js: the header's Live button glows while it runs
  liveTimer2 = setTimeout(refresh, 5000);
}

// a flagged result (livereview.py): review gate off (the default) - a warning, the session goes on; gate on - the 3D
// branch paused with the reasons and the three answers; the unattended switch
function liveReviewHtml(d) {
  const r = d.review || {}, h = r.hold, sel = (d.stages || []).find(s => s.stage === 'select') || {}, o = sel.options || {};
  const sw = `<label class="muted" title="for a session nobody watches: a last 2D round no class of which passes the resolution rule${r.gate ? ' - or the first flagged result -' : ''} is retried with the automatic class rule by itself, once; anything after that ${r.gate ? 'pauses or ' : ''}asks"><input type="checkbox" id="lrvun" ${r.unattended ? 'checked' : ''}> Unattended: retry the class selection with the automatic rule once</label>`;
  if (!h) {
    const fl = r.gate ? [] : (r.flags || []);
    if (!fl.length) return `<div class="lv-rv quiet">${sw}</div>`;
    return `<div class="revbox" role="status"><div class="revhd"><b>May be wrong</b> <span class="muted">a check flagged ${fl.length > 1 ? 'these results' : 'this result'}; the session goes on (a warning: open the job to check it)</span></div>
    <ul class="revlist">${fl.map(f => `<li><b>${esc(f.name || '')}</b>: ${(f.reasons || []).map(x => esc(x.text)).join(' ')}</li>`).join('')}</ul>
    <div class="revacts">${sw}</div></div>`;
  }
  if (h.kind === 'retry') return `<div class="revbox" role="status"><div class="revhd"><b>Review:</b> ${esc(h.text || '')}</div>
    <div class="revacts"><button id="lrvgo">Continue with ${esc(h.name || 'it')} anyway</button>${sw}</div></div>`;
  const what = h.kind === 'selection' ? 'class selection' : 'map';
  return `<div class="revbox" role="alert"><div class="revhd"><b>Ab initio and refine are paused:</b> ${esc(h.name || '')} needs review <span class="muted">(the project's review gate is on; the movie stages and 2D go on)</span></div>
    <ul class="revlist">${(h.reasons || []).map(x => `<li>${esc(x.text)}</li>`).join('')}</ul>
    <div class="revacts">${o.rule !== 'auto' ? `<button id="lrvauto" class="go" title="select the classes again with the automatic rule (resolution + contrast)${h.kind === 'map' ? '; ab initio and refine are made again from the new selection' : ''}">Retry the selection with auto</button>` : ''}
      <span>or limits <input id="lrvres" type="number" step="0.5" min="1" value="${esc(String(o.max_res_a ?? 10))}" style="width:5em" aria-label="max resolution (Å)"> Å,
      <input id="lrvshare" type="number" step="0.001" min="0" max="1" value="${esc(String(o.min_share ?? 0.005))}" style="width:5.5em" aria-label="minimum share"> share
      <button id="lrvthr" title="select the classes again by resolution with these limits">Select again</button></span>
      <button id="lrvgo" title="use this ${what} as it is (recorded in the audit trail)">Continue anyway</button>${sw}</div>
    ${h.kind === 'map' ? `<p class="muted">A new selection ${(((d.stages || []).find(s => s.stage === 'refine') || {}).job_status === 'running') ? 'stops the running refinement and starts a new one from the new selection, with a new ab initio map' : 'makes the ab initio map and the refinement again from the new selection'}; ${esc(h.name || 'the flagged job')} and its results stay as they are.</p>` : ''}</div>`;
}
function wireReview(d) {
  const go = body => api('/api/project/session/review', body).catch(e => alert(e.message)).then(refresh);
  if ($('#lrvun')) $('#lrvun').onchange = e => go({action: 'unattended', on: e.target.checked});
  if ($('#lrvauto')) $('#lrvauto').onclick = () => go({action: 'retry_auto'});
  if ($('#lrvthr')) $('#lrvthr').onclick = () => go({action: 'threshold', max_res_a: +$('#lrvres').value, min_share: +$('#lrvshare').value});
  if ($('#lrvgo')) $('#lrvgo').onclick = () => go({action: 'continue'});
}

// a part of the page drawn again only when its HTML changed: an open select, a hover, a scroll in it stay (true: drawn)
function liveHtml(el, html) {
  if (!el || el._html === html) return false;
  el.innerHTML = html; el._html = html;
  return true;
}

const liveAgo = s => s == null ? '–' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;

// the session at a glance: the movies' arrival, the extraction's rate, disk, whether the session is ticking
function liveStats(d) {
  const m = d.movies || {}, out = [];
  out.push(`<span><b>${(m.total || 0).toLocaleString()}</b> movies · last ${m.last_s == null ? '–' : liveAgo(m.last_s) + ' ago'}</span>`);
  if (m.per_min) out.push(`<span><b>${m.per_min}</b> movies/min</span>`);
  if (d.particles_per_min) out.push(`<span><b>${Math.round(d.particles_per_min).toLocaleString()}</b> particles/min</span>`);
  if ((m.growing || []).length) out.push(`<span title="${esc(m.growing.join(', '))}">${m.growing.length} being written</span>`);
  if ((m.skipped || []).length) out.push(`<span class="lv-sw" title="${esc(m.skipped.join(', '))}">${m.skipped.length} truncated, left out</span>`);
  if ((m.duplicates || []).length) out.push(`<span class="lv-sw" title="the same file as a movie taken in already, under another name: ${esc(m.duplicates.join(', '))}">${m.duplicates.length} duplicate${m.duplicates.length > 1 ? 's' : ''}, left out</span>`);
  if (d.disk_free_gb != null) out.push(`<span class="${d.low_disk ? 'lv-sb' : ''}">${liveSize(d.disk_free_gb)} free${d.low_disk ? ' - the disk is nearly full' : ''}</span>`);
  if (d.running) out.push(d.ticked_s == null ? '<span class="lv-sw">not ticking yet</span>'
    : `<span class="${d.ticked_s > 60 ? 'lv-sb' : ''}">checked ${liveAgo(d.ticked_s)} ago${d.ticked_s > 60 ? ' - the session is not ticking (dashboard restarted? another project open?)' : ''}</span>`);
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
  if (d.disk_free_gb != null) out.push(`<span class="${d.low_disk ? 'lv-sb' : ''}">${liveSize(d.disk_free_gb)} free${d.low_disk ? ' - the disk is nearly full' : ''}</span>`);
  if (d.running) out.push(d.ticked_s == null ? '<span class="lv-sw">not ticking yet</span>'
    : `<span class="${d.ticked_s > 60 ? 'lv-sb' : ''}">checked ${liveAgo(d.ticked_s)} ago${d.ticked_s > 60 ? ' - the session is not ticking (dashboard restarted? another project open?)' : ''}</span>`);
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
function newPicker(d) {
  const mot = d.stages.find(x => x.stage === 'motion'), mj = mot && jobs.find(j => j.name === mot.job);
  const p = mj ? {micrographs: mj.id} : {};
  Object.assign(p, newJobDefaults(d.stages.find(x => x.stage === 'pick')));
  const newest = ts => jobs.filter(j => ts.includes(j.type) && j.status === 'finished').sort((a, b) => b.id - a.id)[0];
  const k = d.route === 'template' ? 'tm' : livePick.kind;
  if (k === 'tm') {
    liveReturn = 'pick';
    return jobForm('TemplateMatch', p);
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
    return jobForm(type, Object.assign(p, t ? {network: t.id, positives: ''} : {}));
  } else Object.assign(p, {filament_width_a: 0, templates: 0});
  liveReturn = 'pick';
  jobForm('Pick', p);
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
    && !['rules', 'settings', 'rule', 'regions', 'invert'].includes(k));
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
    + (s.why ? `<div class="lv-why">${esc(s.why)}${eta}</div>` : '')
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
    ${info}${rule}${gate}${dyn}${s.stage === 'pick' ? pickerRow(s.template_route) : ''}
    ${s.stage === 'reconstruct' ? '<div class="lv-why"><b>Template bias</b> · Density in the template is expected in maps at these poses. Test a feature with a baited template that omits a sphere around it (omit_sphere).</div>' : ''}
    ${automatic && s.stage === 'refine' ? '<div class="lv-why">Continuous refinement starts from the best reconstruction. Later rounds use the best refinement so far.</div>' : ''}
    ${opts.length ? `<div class="lv-opts">${opts.map(([k, v]) => k === 'lane'
      ? `<label title="${esc(s.help[k] || '')}">Runs on <select data-s="${s.stage}" data-o="lane">${s.form ? `<option value="" ${v ? '' : 'selected'}>Automatic</option>${laneOptions(v || ' ')}` : laneOptions(v)}</select></label>`
      : k === 'sym' ? `<label title="${esc(s.help[k])}">Symmetry <input type="text" data-o="sym" data-s="reconstruct" value="${esc(v)}" placeholder="From picker"></label>`
      : typeof v === 'boolean' ? `<label class="lv-bool" title="${esc(s.help[k] || '')}"><input type="checkbox" ${v ? 'checked' : ''} data-s="${s.stage}" data-o="${k}" data-bool="1"> ${esc(liveLabel(k))}</label>`
      : `<label title="${esc(s.help[k] || '')}">${esc(liveLabel(k))}
      <input type="number" step="any" value="${v}" data-s="${s.stage}" data-o="${k}"></label>`).join('')}</div>` : ''}
    ${s.stage === 'gate' ? (typeof LiveDyn !== "undefined" ? LiveDyn.filter(s) : '') : ''}
    <div class="lv-ctl">
      <button class="lv-b go" data-st="running" data-s="${s.stage}" aria-label="start" title="${s.state === 'running' ? 'running' : 'start: its job runs and takes new data as it comes (a stopped one is resumed)'}" ${s.state !== 'running' && (s.job || ['micgate', 'class2d', 'select', 'abinitio', 'refine', 'reconstruct', 'gate'].includes(s.stage) || LIVE_STA.includes(s.stage)) ? '' : 'disabled'}>▶</button>
      <button class="lv-b" data-st="paused" data-s="${s.stage}" aria-label="pause" title="${s.state === 'paused' ? 'paused' : 'pause: its job takes nothing new until ▶ (it keeps what it has)'}" ${s.state === 'paused' ? 'disabled' : ''}>❚❚</button>
      <button class="lv-b stop" data-st="stopped" data-s="${s.stage}" aria-label="stop" title="${s.state === 'stopped' ? 'stopped' : 'stop: pause, and stop its running job'}" ${s.state === 'stopped' ? 'disabled' : ''}>■</button>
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
    return jobForm(j.type, params, j.name);
  }
  jobForm(j.type, {...j.params, ...form}, null);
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
    jobForm('HelicalSymmetry', Object.assign({map: +b.dataset.helsym, then_refine: 'auto', map_layer_lines: false, scan: 'off'},
                                             idx ? {segments: idx.id} : {})); });
  // a refusal (a job that cannot run there: livesession._stage_problem) is said on the stage's card, not in an alert
  const set = body => api('/api/project/session', body)
    .then(() => { delete liveRefused[body.stage]; })
    .catch(e => { if (body.stage && body.job !== undefined) liveRefused[body.stage] = e.message; else alert(e.message); })
    .then(() => { if (document.activeElement && document.activeElement.closest('.lv-card')) document.activeElement.blur(); refresh(); });
  document.querySelectorAll('.lv-card').forEach(c => c.onclick = ev => { if (ev.target.closest('button, select, input, label')) return; focusStage(c.dataset.s); });
  document.querySelectorAll('.lv-job').forEach(sel => sel.onchange = () => {
    const s = d.stages.find(x => x.stage === sel.dataset.s);
    if (sel.value === '+new') { liveReturn = s.stage; return jobForm(s.types[0], {...liveInputs(d, s.stage), ...newJobDefaults(s)}); }
    if (sel.value === '+panel') return set({stage: s.stage, job: 'panel'});
    if (sel.value === '+tm') { livePick.kind = 'tm'; return newPicker(d); }
    if (sel.value === '+fil') { livePick.kind = 'filament'; return newPicker(d); }
    if (sel.value === '+deep' || sel.value === '+fnet') {   // a learned picker: the motion stage's micrographs, the newest
      livePick.kind = sel.value === '+deep' ? 'deep' : 'fnet';   // finished DeepPick's / FilamentNet's network
      return newPicker(d);
    }
    set({stage: s.stage, job: sel.value});
  });
  document.querySelectorAll('[data-st]').forEach(b => b.onclick = () => set({stage: b.dataset.s, state: b.dataset.st}));
  document.querySelectorAll('[data-auto]').forEach(c => c.onchange = () => set({stage: c.dataset.auto, auto: c.checked}));
  document.querySelectorAll('.lv-opts input[data-o]').forEach(i => i.onchange = () => set({stage: i.dataset.s, options: {[i.dataset.o]: i.dataset.bool ? i.checked : i.type === 'text' ? i.value : +i.value}}));
  document.querySelectorAll('.lv-opts select[data-o]').forEach(i => i.onchange = () => set({stage: i.dataset.s, options: {[i.dataset.o]: i.value === 'local' && !d.stages.find(x => x.stage === i.dataset.s)?.form ? '' : i.value}}));
  document.querySelectorAll('[data-rule]').forEach(r => r.onchange = () => set({stage: 'select', options: {rule: r.value}}));
  document.querySelectorAll('[data-once]').forEach(b => b.onclick = () => set({stage: b.dataset.once, once: true}));
  document.querySelectorAll('[data-cfg]').forEach(b => b.onclick = async () => {
    const s = d.stages.find(x => x.stage === b.dataset.cfg);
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
      return jobForm(s.types[0], {...params, ...s.options.settings, ...newJobDefaults(s)});
    }
    const j = await api('/api/project/job?job=' + encodeURIComponent(s.job));      // its settings (params)
    if (j.type === 'Select') return showJob(j.name);
    if (s.form) return openLiveForm(d, s, j);
    liveReturn = s.stage;
    jobForm(j.type, j.params || {}, ['queued', 'waiting'].includes(j.status) ? j.name : null);
  });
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

function openGate(d) {
  const ex = d.stages.find(x => x.stage === 'extract'), g = d.stages.find(x => x.stage === 'gate');
  const src = ex.job || (jobs.filter(j => ['Extract', 'Select', 'CtfRefine', 'Polish'].includes(j.type) && j.status === 'finished').sort((a, b) => b.id - a.id)[0] || {}).name;
  if (!src) return alert('Choose the Extract stage\'s job first: the gate shows its particles.');
  valuesPage(src, {rules: g.options.rules || [], regions: g.options.regions || [], invert: !!g.options.invert});
}

async function focusStage(stage) {
  liveFocus = stage;
  document.querySelectorAll('.lv-card').forEach(c => c.classList.toggle('on', c.dataset.s === stage));
  const d = await api('/api/project/session'), s = d.stages.find(x => x.stage === stage);
  if (liveFocus !== stage || !$('#livepage')) return;
  if (!s || !s.job) {
    current = null;
    $('#stage')._jobStatus = null;
    $('#lfhead').innerHTML = `<h3>${esc(s ? s.name : stage)}</h3>`;
    $('#stage').innerHTML = `<p class="muted">No job for this stage yet: choose one in its card, or make a new one there.</p>`;
    return;
  }
  $('#lfhead').innerHTML = `<h3>${esc(s.name)} · ${esc(s.job)}</h3><button class="lv-small" id="lopen">Open the job page</button>`;
  $('#lopen').onclick = () => showJob(s.job);
  let j;
  try { j = await api('/api/project/job?job=' + encodeURIComponent(s.job)); } catch (e) { $('#stage').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  if (liveFocus !== stage || !$('#livepage')) return;
  current = j.name;                       // the job views watch `current` to keep updating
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
