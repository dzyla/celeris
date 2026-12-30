// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// the project dashboard (project.html): project, rail, job pages, forms
'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
// the one loading placeholder of every page part (project.html "skeleton"): the outlines of what is coming, shimmering, and a
// short note of what is read. kind: page (head, key numbers, hero + side), stage (hero + side panel), block (one area),
// lines (a few text lines, inside a card), grid (cards). Announced to screen readers once (role status).
function skeleton(note = 'Loading', kind = 'stage') {
  const n = `<span class="sknote">${esc(note)}…</span>`;
  if (kind === 'lines') return `<div class="skwrap sklines" role="status" aria-busy="true"><div class="skel skln"></div><div class="skel skln"></div><div class="skel skln sh"></div><span class="sr">${esc(note)}…</span></div>`;
  if (kind === 'block') return `<div class="skwrap" role="status" aria-busy="true"><div class="skel skblock">${n}</div></div>`;
  if (kind === 'grid') return `<div class="skwrap skgrid" role="status" aria-busy="true">${'<div class="skel skcard"></div>'.repeat(6)}<span class="sr">${esc(note)}…</span></div>`;
  const stage = `<div class="skstage"><div class="skel skhero">${n}</div><div class="skside"><div class="skel skcard"></div><div class="skel skcard sh"></div></div></div>`;
  if (kind === 'page') return `<div class="skwrap skpage" role="status" aria-busy="true"><div class="skel skln skt"></div><div class="skel skln sh"></div><div class="skel skkpi"></div>${stage}</div>`;
  return `<div class="skwrap" role="status" aria-busy="true">${stage}</div>`;
}
const fmt = v => typeof v === 'number' ? (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : String(+v.toFixed(3))) : esc(v);
const basename = p => String(p ?? '').split(/[\\/]/).filter(Boolean).pop() || '';
// a map file named for people (its role, not jNNN_class02_half1_unfil.mrc): the file name stays in a tooltip
const MAP_ROLE = {map: 'map', sharpened: 'sharpened map', map_nomask: 'unmasked map', map_unmasked: 'unmasked map', half1_unfil: 'half map 1',
  half2_unfil: 'half map 2', half1: 'half map 1', half2: 'half map 2', mask: 'mask', localres: 'local-resolution map', map_fitted_into: 'map the model sits in',
  map_from_model: 'map from the model', denmod: 'density-modified map', composite: 'composite map', aligned: 'aligned map'};
const mapRole = p => {
  let b = basename(p).replace(/\.(mrcs?|map)(\.gz)?$/i, '').replace(/^j\d+_/, '');
  const c = b.match(/^class(\d+)_?/); if (c) b = b.slice(c[0].length);
  const e = b.match(/^emd_(\d+)/i), r = MAP_ROLE[b] || (e ? `EMDB map EMD-${e[1]}` : b.replace(/_/g, ' ')) || 'map';
  return c ? `class ${+c[1]} ${r}` : r;
};
// the project this tab shows (kept per tab): sent with every call - the dashboard serves several projects at once and
// acts on the one each tab names (a tab naming none: the one opened last)
let PROJECT = (() => { try { return sessionStorage.getItem('celeris-project'); } catch (e) { return null; } })();
const setProject = r => {
  if (PROJECT !== r) {
    PROJECT = r;
    window.CelerisSample?.projectChanged?.();
    if (typeof lanesProjectChanged === 'function') lanesProjectChanged();
  }
  try { if (r) sessionStorage.setItem('celeris-project', r); else sessionStorage.removeItem('celeris-project'); } catch (e) {}
};
const withProject = u => PROJECT ? u + (u.includes('?') ? '&' : '?') + 'project=' + encodeURIComponent(PROJECT) : u;
const file = p => withProject(`/api/project/file?path=${encodeURIComponent(p)}`);
// a download link: saved under the file's own name (the server sends it too, as an attachment)
const dlink = (p, label, cls = '') => `<a href="${file(p)}&download=1" download="${esc(basename(p))}"${cls ? ` class="${cls}"` : ''}>${label}</a>`;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const SERIES = () => [1, 2, 3, 4, 5, 6, 7, 8].map(k => css('--s' + k));   // data in plots, class k = colour k (plotstyle.py series)
// class m's colour (0-based): the eight series, then classes 9 and 10 as plotstyle.cat / classstats.js, then again
// text on a mark of colour c (a bar's direct label): of the two label colours (web/charts.json class_sizes), the one
// that contrasts more (plotstyle.label_on)
function labelOn(c, two) {
  const lum = h => { const m = String(h).match(/^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})/i); if (!m) return 0.5;
    const f = v => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    return 0.2126 * f(parseInt(m[1], 16)) + 0.7152 * f(parseInt(m[2], 16)) + 0.0722 * f(parseInt(m[3], 16)); };
  const L = lum(c), r = x => (Math.max(L, lum(x)) + 0.05) / (Math.min(L, lum(x)) + 0.05);
  return r(two[0]) >= r(two[1]) ? two[0] : two[1];
}
const CLASSCOL = m => { const c = [...SERIES(), '#9c755f', '#bab0ac']; return c[m % c.length]; };
const THEME = () => ({surface: css('--surface'), well: css('--well'), line: css('--line'), axis: css('--axis'), grid: css('--line'),
                      ink: css('--ink'), ink2: css('--ink2'), ink3: css('--ink3'), font: css('--font')});
// the page's Plotly look: a titled card plot in the figures' dark theme
function plotLayout(T, title, extra = {}) {
  const ax = {gridcolor: T.line, zeroline: false, linecolor: T.axis, tickfont: {size: 10.5}, title: {font: {size: 11}}};
  const L = {paper_bgcolor: T.surface, plot_bgcolor: T.surface, font: {family: T.font, size: 11, color: T.ink2}, height: 270,
    margin: {l: 52, r: 14, t: 34, b: 42}, legend: {orientation: 'h', x: 1, xanchor: 'right', y: 1.13, font: {size: 11}},
    hoverlabel: {bgcolor: T.well, bordercolor: T.line, font: {color: T.ink, family: T.font}},
    title: {text: title, x: 0.01, xanchor: 'left', y: 0.97, font: {size: 12.5, color: T.ink}}};
  Object.assign(L, extra);
  ['xaxis', 'yaxis'].forEach(a => { L[a] = Object.assign({}, ax, extra[a] || {}, {title: Object.assign({}, ax.title, (extra[a] || {}).title || {})}); });
  return L;
}
// map pages: every type whose result holds a map or a mask (the registry's holds, /api/project/jobtypes: a new
// map-holding type gets the page by itself), and these, which write maps beside what they hold
const MAPJOBS = ['Refine3D', 'LocalRefine', 'Reconstruct', 'Sieve', 'InitialModel', 'Sharpen', 'DensityModify', 'ImportMap', 'VolumeTools', 'ModelMap', 'MultiBody', 'Subtract', 'SubParticles', 'ModeMaps', 'MaskCreate', 'Polish', 'CtfRefine', 'Modes3D'];
const isMapJob = t => MAPJOBS.includes(t) || ((types[t] || {}).holds || []).some(h => h === 'map' || h === 'mask');
const CLASSJOBS = ['Class2D', 'HeteroRefine', 'Class3D', 'Select'];
const MOVIEJOBS = ['MotionCtf', 'Pick', 'Extract'];
const LIVE3D = ['InitialModel', 'Refine3D', 'HeteroRefine', 'Class3D', 'LocalRefine', 'TomoRefine3D'];   // (jobs that write live/live3d*: abinitio._live)
// per-micrograph statistics of a MotionCtf -> Pick -> Extract chain, shown together: [key, label, unit, digits]
const MICSTATS = [['defocus_a', 'Defocus', 'Å', 0], ['astigmatism_a', 'Astigmatism', 'Å', 0], ['ctf_fit_a', 'CTF fit resolution', 'Å', 2],
  ['ctf_rings', 'Thon rings in the fit band', '', 1], ['ctf_score', 'CTF fit score', '', 3], ['phase_shift_deg', 'Phase shift', '°', 2],
  ['drift_a', 'Total drift', 'Å', 1], ['local_rms_a', 'Local motion (rms)', 'Å', 2], ['tilt_deg', 'Ice tilt', '°', 1],
  ['ice_a', 'Ice thickness (above the thinnest)', 'Å', 0], ['ice_ring', 'Water ring (3.7 Å)', '%', 2], ['ice_share', 'Ice area (region map)', '', 2],
  ['filaments', 'Filaments', '', 0], ['picks', 'Picks', '', 0], ['pick_above', 'Picks above noise copies', '', 0], ['candidates', 'Pick candidates', '', 0], ['particles', 'Particles', '', 0]];
const cmpSel = new Set();                    // jobs chosen to compare (Compare in the list's bar, or shift-click)
let cmpMode = false;                         // the list's compare mode: a click chooses a job instead of opening it
let liveReturn = null;                       // the live stage a job form was opened for (its new job goes there)
let liveStream = null;                       // a running stream's stage whose form Save applies to it (livestream.py)
let liveTemplate = false;                    // ... and the form only sets that stage's settings (no job made)
let liveFormOpening = false;                 // set by live.js liveForm for the one jobForm it opens: every other form
                                             // (palette New:, a job page, Next, the Jobs graph) clears the three above
let jobs = [], queue = {running: [], queued: [], waiting: []}, autoSelect = true, current = null, tab = '', types = {};     // tab '': the panel below the job is folded
let pollTimer = null, logTimer = null, liveTimer = null, viewer = null, logView = null;   // logView: the Log panel (web/logview.js)

// How an Extract page draws its particles. choice: the user's (auto / circles / boxes / centres / none); jobAuto: the
// job's one automatic way (extractview.draw_auto: "circles" or "boxes", the same for every micrograph); particleA: the
// particle size (circles need one: centres without it).
const EX_DRAW_NAMES = {circles: 'particle circles', boxes: 'boxes as cut', centres: 'centres', none: 'nothing'};
function exDrawMode(choice, jobAuto, particleA) {
  const sized = particleA > 0;
  if (choice && choice !== 'auto') return choice === 'circles' && !sized ? 'centres' : choice;
  return jobAuto === 'circles' && sized ? 'circles' : 'boxes';
}
function micNote(cv, job, stem, im, current, call = api) {     // (call: the page's api, bound to the project it was opened for)       // a micrograph that does not load: its canvas says why, in plain words
  const box = cv && cv.parentElement; if (!box) return;
  const clear = () => { const o = box.querySelector(':scope > .micgone'); if (o) o.remove(); };
  // on its way: a note in the corner over the last micrograph after WAIT_MS, or while CelerisMicImg tries again
  // (one note per box: a new micrograph asked for takes it over - a picture stepped past is cancelled, with no event)
  const wait = t => {
    let w = box.querySelector(':scope > .micwait');
    if (!t) { if (w && (w._im === im || current())) w.remove(); return; }
    if (!current()) return;
    if (!w) { if (getComputedStyle(box).position === 'static') box.style.position = 'relative'; w = document.createElement('div'); w.className = 'micwait'; w.setAttribute('role', 'status'); box.appendChild(w); }
    w._im = im; w.textContent = t;
  };
  { const w = box.querySelector(':scope > .micwait'); if (w) w.remove(); }
  let done = false;
  setTimeout(() => { if (!done) wait('Loading the micrograph…'); }, 700);
  im.addEventListener('micretry', e => { if (!done) wait(`The project's disk is slow to answer: trying again (${e.detail.n})…`); });
  im.addEventListener('load', () => { done = true; wait(''); if (current()) clear(); });
  im.addEventListener('error', () => { done = true; wait(''); });
  im.addEventListener('error', async () => {
    if (!current()) return;                          // (the page was left: nothing asked)
    let d; try { d = await call(`/api/project/micstate?job=${encodeURIComponent(job)}&stem=${encodeURIComponent(stem)}`); } catch (e) { d = {ok: false, message: e.message}; }
    if (!current() || d.ok) return;
    clear(); if (getComputedStyle(box).position === 'static') box.style.position = 'relative';
    box.insertAdjacentHTML('beforeend', `<div class="micgone" role="status"><b>${d.freed ? 'Micrograph freed' : 'Micrograph not available'}</b><span>${esc(d.message)}</span>${d.rebuild ? '<button class="go" data-micrebuild="1" title="make this micrograph again from its movie with its job\'s settings (micfree.rebuild)">Rebuild</button>' : ''}</div>`);
    const rb = box.querySelector(':scope > .micgone [data-micrebuild]');     // freed while its chain ran (micfree.py)
    if (rb) rb.onclick = async () => {
      rb.disabled = true;
      try { const r = await api('/api/project/storage/rebuild_mics', {job: d.job, movies: [d.movie_id]}); rb.replaceWith(Object.assign(document.createElement('span'), {textContent: r.how})); }
      catch (e) { rb.disabled = false; rb.insertAdjacentText('afterend', ' ' + e.message); }
    };
  });
}

// the micrographs after `stem` in a page's order (and the one before): the next few fetched by the page, more made
// ready by the dashboard (CelerisMicImg, web/micimg.js; micpreview.prefetch)
function micAhead(job, stems, stem, chan, panel = false, page = 3, server = 16) {     // panel: spectra + CTF data too
  const MI = window.CelerisMicImg; if (!MI) return;
  const i = stems.indexOf(stem), next = i < 0 ? [] : MI.around(stems, i, server);
  MI.ahead(next.slice(0, page).map(s => withProject(`/api/project/micraw.png?job=${encodeURIComponent(job)}&stem=${encodeURIComponent(s)}`)), chan);
  if (next.length) MI.hint(withProject(MI.hintUrl(job, next) + (panel ? '&panel=1' : '')), chan);
}

// a warning the server wants confirmed before it goes on (409 + X-Celeris-Needs-Ack: a job whose stop on a cluster
// could not be confirmed is run again): shown with a button that names what is confirmed; true = confirmed
function ackDialog(what, text) {
  return new Promise(done => {
    const d = document.createElement('dialog');
    d.className = 'ackdlg';
    const h = document.createElement('h3'), p = document.createElement('p'), row = document.createElement('p');
    const yes = document.createElement('button'), no = document.createElement('button');
    h.textContent = what === 'stop_unconfirmed' ? 'The stop of this job could not be confirmed' : 'Please confirm';
    p.textContent = text;
    yes.textContent = what === 'stop_unconfirmed' ? 'I checked the cluster for that job: continue' : 'Confirm';
    yes.className = 'go'; yes.dataset.ack = what;
    no.textContent = 'Cancel';
    row.append(no, ' ', yes);
    d.append(h, p, row);
    const end = v => { d.close(); d.remove(); done(v); };
    yes.onclick = () => end(true); no.onclick = () => end(false);
    d.addEventListener('cancel', ev => { ev.preventDefault(); end(false); });
    document.body.append(d);
    if (d.showModal) d.showModal(); else end(window.confirm(text));
    no.focus();
  });
}
// X-Celeris-Tasks: a long request may answer 202 {task} at once (webtasks.py); its answer is then asked for by
// /api/task until it comes (each poll held at most ~1 s: a browser has six connections per host, and long requests
// holding them made every other request of the page - a click, the job list, opening a project - wait). X-Celeris-
// Hidden: a hidden tab's call does not keep the dashboard awake (webapp SLEEP_AFTER_S).
const FIRST_MAX_MS = 15000;
async function api(url, body, {signal, project: at, ack} = {}) {
  const project = at !== undefined ? at : PROJECT;       // (at: the project a page was opened for - api.bound)
  const headers = project ? {'X-Celeris-Project': encodeURIComponent(project)} : {};      // (fetch refuses a header outside Latin-1)
  if (ack) headers['X-Celeris-Acknowledge'] = ack;       // (a warning the user confirmed: ackDialog)
  headers['X-Celeris-Tasks'] = '1';
  if (document.hidden) headers['X-Celeris-Hidden'] = '1';
  if (body !== undefined && !url.startsWith('/api/project/open') && typeof homeForget === 'function') homeForget();   // (an action: the overview asked ahead may be older than it)
  // (the page's first /api/project was sent from its <head>, before the scripts loaded: project.html celerisFirst.
  // Taken once, by a shown tab, for the project it names - never the dashboard's default project, which another tab
  // can change meanwhile - and only a 200 no older than FIRST_MAX_MS: an error, a 202 task or a login answer of
  // that moment (the user may have logged in since) is asked again here, as a failed request is)
  let r = null;
  const first = typeof window !== 'undefined' ? window.celerisFirst : null;
  if (first && url === '/api/project' && body === undefined) {
    window.celerisFirst = null;
    if (project && first.project === project && !document.hidden && Date.now() - (first.at || 0) < FIRST_MAX_MS) {
      try { r = await first.promise; } catch (e) { r = null; }
      if (r && r.status !== 200) r = null;
    }
  }
  if (!r) r = await fetch(url, body === undefined ? {headers, signal} : {method: 'POST', headers: {...headers, 'Content-Type': 'application/json'}, body: JSON.stringify(body), signal});
  let d = await r.json().catch(() => ({}));
  if (r.status === 202 && d.task) ({r, d} = await taskAnswer(d, headers['X-Celeris-Project']));
  const closed = r.status === 409 && !!r.headers.get('X-Celeris-Project-Closed');
  if (closed && project === PROJECT) projectClosed(d);
  // a project with users (users.py): no session, or it ended (timeout, password changed, disabled) -> its login page
  // (not from the project lists, open or close: their subject is another project - the page's own login stays)
  if (r.status === 401 && project === PROJECT && d.login && !/^\/api\/(projects|project\/(open|close))(\b|[/?])/.test(url)) { location.href = '/login?next=' + encodeURIComponent(location.pathname + location.hash) + (d.project ? '&project=' + encodeURIComponent(d.project) : ''); }
  const needs = r.status === 409 && body !== undefined && !ack ? r.headers.get('X-Celeris-Needs-Ack') : null;
  if (needs && /^[a-z_]{1,40}$/.test(needs)) {           // the warning, then the same request with the confirmation
    if (await ackDialog(needs, d.detail || '')) return api(url, body, {signal, project: at, ack: needs});
    const e = new Error('Not run again: the warning was not confirmed.'); e.status = 409; e.data = d; e.unconfirmed = true; throw e;
  }
  if (!r.ok) { const e = new Error(d.detail || r.statusText); e.status = r.status; e.data = d; e.closed = closed; throw e; }
  if (d && typeof d === 'object') Object.defineProperty(d, '_etag', {value: r.headers.get('ETag') || '', enumerable: false});
  return d;
}
// api() for the project shown now, whichever the tab shows when the call is made: a page's late request (a save
// sent as the page closes) goes to the project it was opened for, not to the one switched to
api.bound = () => { const at = PROJECT; return (url, body, o = {}) => api(url, body, {...o, project: at}); };
// the answer of a long request (webtasks.py): a shared poll (/api/tasks?ids=, up to 1 s) for tasks from the same
// project, even if the tab switches projects. With a poll per task, several model edits took all six browser
// connections and blocked other requests. Fetch /api/task?id= for each task that ends.
// After 2 s a note at the foot of the page says what runs and for how long (several at once: one line each).
const tasksShown = new Map();
const taskWait = new Map();                        // task id -> {d, project, t0, waiters}
let taskLoop = null;
function taskAnswer(d, project) {
  return new Promise((resolve, reject) => {         // (two calls joined into one task - a second click - both wait)
    const w = taskWait.get(d.task);
    if (w) w.waiters.push({resolve, reject});
    else taskWait.set(d.task, {d, project, t0: Date.now(), waiters: [{resolve, reject}]});
    taskKick();
  });
}
function taskKick() {
  if (!taskLoop) taskLoop = taskPolls().finally(() => { taskLoop = null; if (taskWait.size) taskKick(); });
}
async function taskPolls() {
  while (taskWait.size) {
    const headers = {'X-Celeris-Tasks': '1', ...(document.hidden ? {'X-Celeris-Hidden': '1'} : {})};
    const project = taskWait.values().next().value.project;
    if (project) headers['X-Celeris-Project'] = project;
    for (const [id, w] of taskWait) if (Date.now() - w.t0 > 2000) taskNote(id, w.d);
    const ids = [...taskWait].filter(([, w]) => w.project === project).map(([id]) => id);
    let x;
    try {
      const r = await fetch('/api/tasks?ids=' + ids.map(encodeURIComponent).join(','), {headers});
      if (!r.ok) throw new Error(r.statusText);
      x = await r.json();
    } catch (e) {                                  // (the dashboard restarting, the network gone): each waiting call fails
      for (const id of ids) { const w = taskWait.get(id); taskWait.delete(id); taskNote(id, null); if (w) w.waiters.forEach(x => x.reject(e)); }
      continue;
    }
    // Give another project's requests a turn even while this project's task keeps running.
    for (const id of ids) { const w = taskWait.get(id); taskWait.delete(id); taskWait.set(id, w); }
    for (const [id, p] of Object.entries(x.pending || {})) { const w = taskWait.get(id); if (w) w.d = p; }
    for (const id of [...(x.done || []), ...(x.unknown || [])]) {
      const w = taskWait.get(id);
      if (!w) continue;
      taskWait.delete(id); taskNote(id, null);
      fetch('/api/task?id=' + encodeURIComponent(id), {headers})       // (each waiter its own copy of the answer)
        .then(r => r.json().catch(() => ({})).then(d => w.waiters.forEach(x => x.resolve({r, d: structuredClone(d)}))),
              e => w.waiters.forEach(x => x.reject(e)));
    }
  }
}
function taskNote(id, d) {
  let box = $('#tasknote');
  if (!d) { tasksShown.delete(id); } else tasksShown.set(id, d);
  if (!tasksShown.size) { if (box) box.remove(); return; }
  if (!box) { box = document.createElement('div'); box.id = 'tasknote'; box.className = 'tasknote'; box.setAttribute('role', 'status'); box.setAttribute('aria-live', 'polite'); }
  // (inside a modal dialog when one is open: the page under it is covered - ask.js notices do the same)
  const host = [...document.querySelectorAll('dialog[open]')].reverse().find(x => { try { return x.matches(':modal'); } catch (e) { return false; } }) || document.body;
  if (box.parentElement !== host) {
    host.appendChild(box);
    if (host !== document.body) host.addEventListener('close', () => { if (box.parentElement === host) document.body.appendChild(box); }, {once: true});
  }
  box.innerHTML = [...tasksShown.values()].map(x => `<div><span class="tkspin" aria-hidden="true"></span>${esc(x.what || 'working')}${x.step ? ` <span class="muted">· ${esc(x.step)}</span>` : ''} <span class="muted">${Math.round(x.seconds || 0)} s</span></div>`).join('');
}
// a movie job's micrographs (/api/project/mics): every row the first time, then only what changed since the last call,
// merged here, so a poll at 10,000 micrographs is not 3.5 MB. Rows are the caller's to change.
// (of two calls under way, the answer of the one asked later is kept - an older one arriving after it, after the
// rows were forgotten, or after its job's rows left the cache, does not set the cache back: micsSeq / micsFloor)
const micsKept = new Map(), micsFloor = new Map();
let micsSeq = 0;
async function micsOf(name, {call = api, project} = {}) {      // (call, project: a page bound to the project it was opened for)
  const api = call, key = project === undefined ? ofProject(name) : ofProject(name, project), url = '/api/project/mics?job=' + encodeURIComponent(name), c = micsKept.get(key);
  let q = ++micsSeq;
  let d = await api(url + (c ? '&since=' + encodeURIComponent(c.rev) : '')), by = null, rows = null;
  if (d.partial) {
    by = new Map();                                // (copies of the rows: an older answer arriving late changes nothing kept)
    c.by.forEach((r, k) => by.set(k, {...r}));
    d.rows.forEach(r => by.set(r.stem, r));
    rows = [...by.values()].sort((a, b) => a.i - b.i);
    const ic = d.ice || {};                        // (relative to the brightest so far: moves with every new micrograph)
    rows.forEach(r => { r.ice_a = ic.ref && ic.mfp && r.exposure_e_a2 > 0 ? Math.round(10 * ic.mfp * Math.log(ic.ref / r.exposure_e_a2)) / 10 : null; });
    if (rows.length !== d.n) { q = ++micsSeq; d = await api(url); }     // (every row again, asked now: what is kept stays until it comes)
  }
  if (!d.partial) { rows = d.rows; by = new Map(rows.map(r => [r.stem, r])); }
  const now = micsKept.get(key);
  if (!((now && now.q > q) || (micsFloor.get(key) || 0) >= q)) {
    micsKept.delete(key);
    micsKept.set(key, {rev: d.rev, by, q});
  }
  while (micsKept.size > 2) micsFloorAt(micsKept.keys().next().value);   // (a job's rows leaving the cache: no answer asked before is kept later)
  return {...d, rows: rows.map(r => ({...r}))};
}
// a job's kept rows dropped (after a change of its picks: the next micsOf reads every row); keyed by project + name
function forgetMics(name) { forgetMicsKey(ofProject(name)); }
function forgetMicsKey(key) { micsFloorAt(key); }
// a job's rows dropped: no answer to a call made before now is kept for it (the newest floors kept: the oldest go)
function micsFloorAt(key) { micsKept.delete(key); micsFloor.delete(key); micsFloor.set(key, micsSeq); while (micsFloor.size > 50) micsFloor.delete(micsFloor.keys().next().value); }
// this tab's project is not open in this dashboard (closed here, served by another dashboard of this computer, or
// gone): say so, and offer to open it again (an open says why when it cannot) or to show the start page
function projectClosed(d) {
  clearTimeout(pollTimer);
  if ($('#pmoved') || !d || !d.project) return;
  closeMenus(null);
  const name = esc(String(d.project).split(/[\\/]/).filter(Boolean).pop());
  const why = /another dashboard/.test(d.detail || '') ? 'is open in another dashboard on this computer' : /closed/.test(d.detail || '') ? 'was closed in this dashboard' : 'is not open in this dashboard';
  const b = document.createElement('div');
  b.id = 'pmoved'; b.className = 'pmoved'; b.setAttribute('role', 'alert');
  b.innerHTML = `<span title="${esc(d.project)}"><b>${name}</b> ${why}.</span>
    <button class="go" id="pmback">Open ${name} here</button><button id="pmfollow">Show the start page</button>`;
  document.body.appendChild(b);
  $('#pmback').onclick = async () => { b.remove(); if (!await openProject(d.project)) projectClosed(d); };
  $('#pmfollow').onclick = () => { b.remove(); setProject(null); location.hash = ''; location.reload(); };
}

// the catalog's file (catalogdb.py): damaged (writes refused; Repair: /api/project/catalog/repair), or written from
// another machine's dashboard (this one only reads). null: all is well, no banner
function catalogBanner(c) {
  let b = $('#catban');
  if (!c) { if (b) b.remove(); return; }
  const key = JSON.stringify(c);
  if (b && b.dataset.key === key) return;
  if (!b) { b = document.createElement('div'); b.id = 'catban'; b.className = 'catban'; b.setAttribute('role', 'alert'); document.body.appendChild(b); }
  b.dataset.key = key;
  const dm = c.damaged;
  b.innerHTML = dm
    ? `<span><b>The project catalog is damaged</b> (${esc(dm.reason || 'failed its check')}). Nothing is written to it until it is repaired; no job is started.
       Repair copies the damaged files aside (backups/), recovers the rows, fills rows lost from the newest intact backup and checks the result.</span>
       <button class="go" id="catrep">Repair…</button>`
    : `<span><b>Read only.</b> ${esc(c.refusal || '')}</span>`;
  const r = $('#catrep');
  if (r) r.onclick = async () => {
    if (!confirm('Repair the project catalog now? The queue and the live session pause meanwhile; jobs still running on this machine are waited for (30 s), and the repair is refused while they hold the catalog.')) return;
    r.disabled = true; r.textContent = 'Repairing…';
    try {
      const rep = await api('/api/project/catalog/repair', {});
      alert(rep.status === 'intact' ? 'The catalog passes its check: nothing was repaired.'
        : `Repaired (${rep.how}). ${rep.rows ? rep.rows.jobs + ' jobs. ' : ''}${rep.filled ? 'Rows filled from ' + rep.filled.backup + '. ' : 'No intact backup to fill lost rows from. '}The damaged files are in ${rep.aside}.`);
    } catch (e) {
      if (/still have/.test(e.message) && confirm(e.message + '\n\nRepair anyway?')) {
        try { await api('/api/project/catalog/repair', {force: true}); } catch (e2) { alert(e2.message); }
      } else alert(e.message);
    }
    location.reload();
  };
}

// the dashboard runs on a cluster's login node (startinfo.login_node): said until closed, once per browser and host
let loginSeen = '';
function loginBanner(n) {
  let seen = loginSeen;
  try { seen = localStorage.getItem('celeris-login-node') || seen; } catch (e) {}
  const old = $('#loginban');
  if (!n || seen === n.host) { if (old) old.remove(); return; }
  if (old) return;
  const b = document.createElement('div');
  b.id = 'loginban'; b.className = 'catban loginban'; b.setAttribute('role', 'status');
  b.innerHTML = `<span>${n.text.map(t => esc(t)).join('<br>')}</span><button id="loginok">Understood</button>`;
  document.body.appendChild(b);
  $('#loginok').onclick = () => {
    loginSeen = n.host;
    try { localStorage.setItem('celeris-login-node', n.host); } catch (e) {}
    b.remove();
  };
}

// ------------------------------------------------------------------ project, queue, list
// a hidden tab (another tab in front, a minimised window) polls the job list every HIDDEN_POLL_MS instead of every 4 s,
// and its job page's live polls wait (tabHidden); shown again, it asks at once. Several tabs left open while jobs ran
// were each a full set of polls (scripts/dashboard_load_bench.py)
const HIDDEN_POLL_MS = 30000;
const tabHidden = () => typeof document !== 'undefined' && document.hidden;
let loadedAt = 0;
let projectLoaded = false, connectionFailures = 0, lastConnected = 0;
function connectionStatus(failed) {
  const box = $('#connection');
  if (!box) return;
  box.hidden = !failed;
  document.documentElement.style.setProperty('--connection-h', failed ? '40px' : '0px');
  if (failed) {
    $('#connection-message').textContent = 'Connection interrupted. Retrying…';
    $('#connection-time').textContent = lastConnected ? 'Last connected ' + new Date(lastConnected).toLocaleTimeString() : '';
  }
}
function pollAfter(delay) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => { const n = current, before = n && ownState(n); await load();
    const now = n && ownState(n);
    if (n && n === current && !$('#livepage') && before && now && now !== before) showJob(n, false); }, delay);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden && (!noProject || connectionFailures) && Date.now() - loadedAt > 4000) load(); });
let listSig = '', listDrawn = 0;
// the job list and queue each project last had in this tab: a switch back to one draws them at once (drawSeen), and
// its fresh list replaces them one round trip later
const projectSeen = new Map();                   // root -> {jobs, queue, live}
let queueRead = null;
function readQueue(root) {
  if (queueRead?.root === root) return queueRead.promise;
  const controller = new AbortController();
  const deadline = setTimeout(() => controller.abort(), 5000);
  const promise = api('/api/project/queue', undefined, {signal: controller.signal}).catch(() => null).finally(() => {
    clearTimeout(deadline);
    if (queueRead?.promise === promise) queueRead = null;
  });
  queueRead = {root, promise};
  return promise;
}
function drawProjectList(d) {
  projectSeen.delete(d.root); projectSeen.set(d.root, {jobs, queue});
  while (projectSeen.size > 8) projectSeen.delete(projectSeen.keys().next().value);
  // Redraw the rail when its jobs or queue change, and once a minute for its times.
  const sig = d._etag ? d._etag + '|' + JSON.stringify(queue) : '';
  const changed = !!listSig && sig !== listSig;
  if (changed && typeof homeForget === 'function') homeForget();
  if (!sig || sig !== listSig || Date.now() - listDrawn > 60000) {
    renderPulse(); renderAsks(); renderQueue(); renderList(); listSig = sig; listDrawn = Date.now();
  }
  // the home overview's "Running now" row and its cards read these jobs and this queue: drawn again when they change
  // (drawn once, before the first queue answer, it said "Nothing running · The queue is empty" beside a running job;
  // showHome(true) draws only when the overview, jobs or queue differ from what it shows)
  if (changed && $('#homeoverview') && typeof showHome === 'function') showHome(true);
}
const projectPollDelay = () => tabHidden() ? HIDDEN_POLL_MS : queue.running.length + queue.queued.length ? 4000 : 20000;
function drawSeen(root) {
  const c = projectSeen.get(root);
  $('#pname').textContent = String(root).split(/[\\/]/).filter(Boolean).pop(); $('#pname').title = root; $('#ppath').textContent = root;
  listSig = '';                                  // (the fresh list is drawn whatever its ETag)
  // nothing kept for it: the last project's queue, pulse, asks and Live button go too (its running jobs were clickable
  // under the new project's name until the list came)
  jobs = c ? c.jobs : []; queue = c ? c.queue : {running: [], queued: [], waiting: []};
  liveButton(queue.live); renderPulse(); renderAsks(); renderQueue();
  // the last project's page (a form, a job) goes now: it stayed clickable until the new list came, while api() already
  // named the new project - a form's Add could queue its settings there
  if (!c) { $('#list').innerHTML = skeleton('Reading the jobs', 'lines'); $('#main').innerHTML = skeleton('Opening the project'); return false; }
  renderList();
  return true;
}
async function load() {
  let d;
  loadedAt = Date.now();
  const asked = PROJECT;
  // the queue asked beside the list (one round trip, not two in a row; its answer is used only for the same project)
  // (no project known yet: not asked - the status below says whether one is open, and the queue is asked then)
  const queueAsked = asked ? readQueue(asked) : null;
  try {
    d = await api('/api/project');
    if (!d || (d.root !== null && typeof d.root !== 'string') || (d.root && !Array.isArray(d.jobs))) throw new Error('Invalid project status response');
  } catch (e) {
    if (e.closed) {                                // (this tab's project is not open here: the banner says so)
      projectLoaded = true; connectionFailures = 0; lastConnected = Date.now(); connectionStatus(false);
      $('#pname').textContent = String(PROJECT || '').split(/[\\/]/).filter(Boolean).pop() || 'No project open';
      $('#ppath').textContent = PROJECT || ''; noProject = true; jobs = []; missingRoot = '';
      if ($('#connection-start')) showStart();
      return true;
    }
    connectionFailures++;
    connectionStatus(true);
    pollAfter(tabHidden() ? HIDDEN_POLL_MS : Math.min(30000, 1500 * 2 ** Math.min(connectionFailures - 1, 5)));
    return false;
  }
  if (asked && PROJECT !== asked) return true;      // (another project shown since it was asked: its own load draws it)
  const recovered = connectionFailures > 0;
  projectLoaded = true; connectionFailures = 0; lastConnected = Date.now(); connectionStatus(false);
  if (d && $('#logoutbtn')) $('#logoutbtn').hidden = !d.login;      // (the dashboard's password: webauth.py)
  loginBanner(d && d.login_node);
  if (!d || !d.root) {
    $('#pname').textContent = 'No project open'; $('#ppath').textContent = ''; noProject = true; jobs = [];
    missingRoot = d && d.missing || '';             // (started with a folder that holds no project: the start page says so)
    pollAfter(20000);
    if ($('#connection-start')) showStart();
    return true;
  }
  noProject = false;
  setProject(d.root);
  if (recovered && !types.Import) await loadTypes();
  if (PROJECT !== d.root) return true;
  catalogBanner(d.catalog);
  jobs = d.jobs; jobs.forEach(j => { j.key = tidyKey(j.key); });
  if (window.CelerisNotify) CelerisNotify.update(jobs, d.root, d.live_attention);   // notify.js: the tab's title, a job that ended, Live's banner
  $('#pname').textContent = d.root.split(/[\\/]/).filter(Boolean).pop(); $('#pname').title = d.root;
  $('#ppath').textContent = d.root;
  // A slow queue (for example, reaping jobs on a stalled mount) must leave the job list usable.
  const queueAnswer = asked === d.root ? queueAsked : readQueue(d.root);
  drawProjectList(d);
  pollAfter(projectPollDelay());
  queueAnswer.then(q => {
    if (PROJECT !== d.root || jobs !== d.jobs) return;
    // (no answer, or one without the three lists - a pending or cut answer: the pulse, asks and queue read them, and a
    // throw there stopped every later poll of the job list): kept as it was, asked again in 4 s
    if (!q || !['running', 'queued', 'waiting'].every(k => Array.isArray(q[k]))) { pollAfter(tabHidden() ? HIDDEN_POLL_MS : 4000); return; }
    queue = q; autoSelect = q.auto_select;
    liveButton(queue.live);
    drawProjectList(d);
    pollAfter(projectPollDelay());
  });
  liveButton(queue.live);
  servedMenu();
  if (typeof loadLanes === 'function' && typeof LANES !== 'undefined' && LANES === null) loadLanes();
  if (window.CelerisSample) CelerisSample.load();      // samplepick.js: the header chip (one small request, cached by revision)
  if (window.CelerisPeople) CelerisPeople.refresh(d.root);   // people.js: who is logged in, the role's rights (once a minute)
  if ($('#connection-start')) {
    await typesReady;
    const m = current && jobs.find(j => j.name.startsWith(current));
    if (m) showJob(m.name); else showHome();
  }
  return true;
}
// what a job page is drawn from in the job list: its status (a queued one's also what it waits for). null: not in the
// list (a row being written, a job deleted elsewhere): the page stays
function ownState(n) {
  const j = jobs.find(x => x.name === n);
  if (!j) return null;
  const p = j.status === 'queued' ? pendingInputs(j) : [];
  return j.status + (j.status === 'queued' ? '|' + p.map(x => x.name + ':' + x.status).join(',') + (liveAbove(p) ? '|live' : '')
    + (j.live_stage ? '|stage' : '') + (j.follow ? '|follow' : '') : '');
}
function renderPulse() {
  const r = queue.running.length, q = queue.queued.length, w = queue.waiting.length;
  $('#pulse').innerHTML = `<span class="d ${r ? 'on' : ''}"></span>` +
    (r ? `running ${esc(queue.running[0].slice(0, 3))}` : 'idle') + (q ? `, ${q} queued` : '') + (w ? `, <b style="color:var(--you)">${w} waiting for you</b>` : '');
  const t = $('#railtog');                            // a narrow window: the list is folded away, its Jobs button says so
  if (t) { t.classList.toggle('asks', w > 0); t.setAttribute('aria-label', w ? `job list (${w} waiting for you)` : 'job list'); }
}
// what a waiting job wants from the user
const askText = j => j.type === 'ManualPick' ? 'Pick particles by hand' : j.type === 'TomoHandPick' ? 'Pick in the tomograms by hand' : j.type === 'FilamentPick' ? 'Pick filaments by hand' : j.type === 'Pick' ? 'Set the particle size' : j.type === 'Curate' ? 'Review the micrographs' : j.type === 'ReviewPicks' ? 'Review the picks' : j.type === 'ImportPicks' ? 'Check the imported picks, then write them' : 'Choose the classes to keep';
// a job named for people: its type's name and number ("Review picks 049"), not its folder name
const jobRef = n => { const x = jobs.find(q => q.name === n); return x ? `${(types[x.type] || {}).name || x.type} ${n.slice(0, 3)}` : String(n || '').slice(0, 3); };
function renderAsks() {
  const w = queue.waiting.map(n => jobs.find(j => j.name === n)).filter(Boolean);
  $('#asks').innerHTML = w.length ? `<h2>Waiting for you</h2>` + w.map(j => `
    <button class="ask" data-n="${esc(j.name)}"><strong>${askText(j)}</strong>
      <span>${esc(jobRef(j.name))}${(j.inputs || [])[0] ? ' · from ' + esc(jobRef(j.inputs[0])) : ''}</span></button>`).join('') : '';
  $('#asks').style.display = w.length ? '' : 'none';
  document.querySelectorAll('.ask').forEach(b => b.onclick = () => showJob(b.dataset.n));
}
function renderQueue() {
  const rows = [...queue.running.map(n => [n, 'running']), ...queue.queued.map(n => [n, 'queued'])];
  // movie jobs that failed or were stopped in the last 6 h (the newest 3): Resume goes on from where each ended
  // (the job that broke first: one that ended because its input did - "stopped with", "resumes with it" - comes after it,
  // and its Resume would resume that input anyway)
  const later = x => /stopped with|resumes with it|did not finish/.test(String((x.summary || {}).error || ''));
  const ended = jobs.filter(x => resumableType(x.type) && ['failed', 'cancelled'].includes(x.status) && !x.replaced && Date.now() / 1000 - (x.updated || 0) < 6 * 3600)
    .sort((a, b) => later(a) - later(b) || a.name.localeCompare(b.name)).slice(0, 3).map(x => [x.name, x.status]);
  const all = [...rows, ...ended], drafts = window.CelerisDrafts ? CelerisDrafts.list() : [];     // web/drafts.js: forms not queued yet
  $('#queue').innerHTML = `<h2>Queue <span class="muted" style="font-weight:400">${rows.length ? rows.length + ' job' + (rows.length > 1 ? 's' : '') : 'empty'}${drafts.length ? ` · ${drafts.length} draft${drafts.length > 1 ? 's' : ''}` : ''}</span></h2>` +
    all.map(([n, s]) => { const x = jobs.find(y => y.name === n) || {}, bs = s === 'running' && (x.summary || {}).follows_status === 'running' ? x.summary.follows : '';
      return `<div class="q"><span class="who" role="link" tabindex="0" data-n="${esc(n)}" title="${bs ? `beside ${esc(bs)}: ${esc(besideText(x.type, x.summary))}` : s === 'queued' ? esc(keyText(x)) : ''}">${icon(x.type)}<span class="dot ${s === 'running' ? dotOf(x) : s} ${s === 'running' && dotOf(x) === 'running' ? 'pulse' : ''}"></span><span class="qn">${esc(n)}</span>${s === 'running' || s === 'queued' ? `<span class="sr-only">, ${s}</span>` : ''}${s === 'queued' && (x.summary || {}).review_hold ? ' <span class="revtag held" title="held until you review its input">held for review</span>' : ''}${bs ? ` <span class="muted">beside ${esc(bs.slice(0, 3))}</span>` : s === 'failed' || s === 'cancelled' ? ` <span class="muted">${s === 'failed' ? 'failed' : 'stopped'}</span>` : ''}</span>` +
      (s === 'queued' ? `<button class="quiet" data-c="${esc(n)}" title="take it out of the queue">Cancel</button>`
        : s === 'running' ? `<button class="quiet" data-s="${esc(n)}" title="end the running job">Stop</button>`
        : `<button class="quiet" data-r="${esc(n)}" title="the same job again: what it made is kept, the last outputs checked">Resume</button>`) + '</div>'; }).join('')
    + (drafts.length ? CelerisDrafts.rows(drafts) : '');
  $('#queue').style.display = all.length || drafts.length ? '' : 'none';
  if (drafts.length) CelerisDrafts.wire($('#queue'));
  document.querySelectorAll('#queue [data-r]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try { await api('/api/project/resume', {job: b.dataset.r}); } catch (e) { alert(e.message); }
    load();
  });
  document.querySelectorAll('#queue .who[data-n]').forEach(e => { e.onclick = () => showJob(e.dataset.n); e.onkeydown = ev => { if (ev.key === 'Enter') { ev.preventDefault(); showJob(e.dataset.n); } }; });   // (a draft's row: drafts.js opens its form)
  document.querySelectorAll('#queue [data-c]').forEach(b => b.onclick = async () => {
    try { await api('/api/project/cancel', {job: b.dataset.c}); } catch (e) { alert(e.message); }
    load();
  });
  document.querySelectorAll('#queue [data-s]').forEach(b => b.onclick = async () => {
    if (!await ask(`Stop ${b.dataset.s}? Its process ends now; Resume goes on from where it stopped (movie jobs), Restart runs it again.`)) return;
    try { await api('/api/project/stop', {job: b.dataset.s}); } catch (e) { alert(e.message); }
    load(); setTimeout(load, 3000);
  });
}
// job types: a category (colour) and a glyph (shape) each, so a job reads at a glance in every view of the rail
const KIND = {DownloadEMPIAR: 'mic', Import: 'mic', MotionCtf: 'mic', ImportMicrographs: 'mic', ExportPicks: 'ptc', ImportPicks: 'ptc', Curate: 'mic', Starred: 'mic', MicrographSubset: 'mic', Pick: 'ptc', ManualPick: 'ptc', DeepPick: 'ptc', ReviewPicks: 'ptc', FilamentPick: 'ptc', FilamentNet: 'ptc', Extract: 'ptc', ImportParticles: 'ptc',
  Class2D: 'd2', Select: 'd2', InitialModel: 'd3', Refine3D: 'd3', HeteroRefine: 'd3', Class3D: 'd3', LocalRefine: 'd3', Reconstruct: 'd3', ParticleCurve: 'd3', BestMicrographs: 'd3', Sieve: 'd3', SymExpand: 'd3',
  Subtract: 'd3', SubParticles: 'd3', CtfRefine: 'd3', Polish: 'd3', AttributeGains: 'd3', Modes3D: 'd3', ModeMaps: 'd3', MultiBody: 'd3', Sharpen: 'map', DensityModify: 'map', MaskCreate: 'map', MapScore: 'map',
  VolumeTools: 'map', ModelValidate: 'map', FitModel: 'map', ModelFromSequence: 'map', Structor: 'map', RefineModel: 'map', ModelMap: 'map', Interfaces: 'map', LigandReport: 'map', LigandRestraints: 'map', UnexplainedDensity: 'map', Projections: 'map', ImportMap: 'map', HelicalSymmetry: 'map', HelicalSearch: 'map', HelicalIndex: 'map', HelicalScan: 'map', TomoImport: 'mic', TomoMotionCtf: 'mic', TomoAlign: 'mic', TomoReconstruct: 'd3',
  TomoPick: 'ptc', TomoHandPick: 'ptc', TomoExtract: 'ptc', TomoReconstructParticle: 'd3', TomoRefine3D: 'd3', TomoCtfRefine: 'd3', TomoPolish: 'd3', PlaceMolecules: 'd3'};
// a type not listed: its colour from its registry group
const KIND_OF_GROUP = {'Movies & micrographs': 'mic', Particles: 'ptc', '2D': 'd2', '3D': 'd3', 'Particle corrections': 'd3', Variability: 'd3', Maps: 'map', 'Atomic models': 'map', Tomography: 'd3'};
const kindOf = t => KIND[t] || KIND_OF_GROUP[(types[t] || {}).group] || 'x';
const GLYPH = {        // 16 x 16, stroked
  Import: 'M8 2v8M4.5 6.5 8 10l3.5-3.5M2.5 11v2.5h11V11',
  DownloadEMPIAR: 'M4.5 6.5a3.5 3.5 0 0 1 6.8-1.2A2.6 2.6 0 1 1 12 10.5H10M6 10.5H4.2a2.2 2.2 0 0 1 .3-4M8 7v7M6 12l2 2 2-2',
  MotionCtf: 'M8 8m-1.6 0a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0M8 8m-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0M8 8m-6.3 0a6.3 6.3 0 1 0 12.6 0a6.3 6.3 0 1 0-12.6 0',
  Curate: 'M2 3h12l-4.5 5.5V13l-3 1.2V8.5z',
  Starred: 'M8 1.5l1.9 4.1 4.4.5-3.3 3 .9 4.4L8 11.3l-3.9 2.2.9-4.4-3.3-3 4.4-.5z',
  MicrographSubset: 'M6 8m-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0M10 8m-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0',
  Pick: 'M8 8m-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0M8 1v3M8 12v3M1 8h3M12 8h3',
  ManualPick: 'M3 2l9 5-4 1.2L6.4 12z M8.2 8.4l3.6 4.4',
  ReviewPicks: 'M6.5 6.5m-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0M9.8 9.8 14.5 14.5M4.6 6.6l1.4 1.4 2.6-2.8',
  SelectValues: 'M2 13h12M4 13V8M7 13V4M10 13V6M13 13V10',
  FilamentPick: 'M2 13C5 11 6 5 13 3M2 13l1.6-.2M13 3l-.4 1.6M5.5 10.2l1.2 1.2M8.3 6.6l1.2 1.2',
  FilamentNet: 'M2 13C5 11 6 5 13 3M4 4.5a1 1 0 1 0 .01 0M12 11.5a1 1 0 1 0 .01 0M4 4.5l8 7',
  Extract: 'M2 5V2h3M11 2h3v3M14 11v3h-3M5 14H2v-3M6 6h4v4H6z',
  ImportParticles: 'M8 1.5v6M5.5 5 8 7.5 10.5 5M4 11.5a1 1 0 1 0 .01 0M8 12.5a1 1 0 1 0 .01 0M12 11.5a1 1 0 1 0 .01 0',
  ImportMicrographs: 'M8 1.5v5M5.5 4 8 6.5 10.5 4M2.5 8.5h11v6h-11zM5 11.5h1M9 12.5h1',
  Class2D: 'M2 2h5v5H2zM9 2h5v5H9zM2 9h5v5H2zM9 9h5v5H9z',
  Select: 'M2 2h12v12H2zM5 8.2l2.2 2.2L11.3 6',
  InitialModel: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM2 5l6 3.5L14 5M8 8.5v6',
  Refine3D: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM2 5l6 3.5L14 5M8 8.5v6M5 6.8v4.5M11 6.8v4.5',
  HeteroRefine: 'M5.5 2 10 4.5v5L5.5 12 1 9.5v-5zM10.5 5.5 15 8v5l-4.5 2.5L6 13',
  Class3D: 'M4 1.5 7 3v3.5L4 8 1 6.5V3zM12 1.5 15 3v3.5L12 8 9 6.5V3zM8 8.5l3 1.5v3.5L8 15l-3-1.5V10z',
  LocalRefine: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM8 8m-2 0a2 2 0 1 0 4 0a2 2 0 1 0-4 0',
  SymExpand: 'M8 2v12M2.8 5l10.4 6M13.2 5 2.8 11',
  Reconstruct: 'M8 4.5 12 7v4.5L8 14l-4-2.5V7zM4 7l4 2.5L12 7M8 9.5V14M8 1v2M3 2.5l1.2 1.6M13 2.5l-1.2 1.6',
  Subtract: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM5.5 8.5h5',
  SubParticles: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM8 4.2m-1.6 0a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0',
  CtfRefine: 'M1 8c1.5-5 3-5 4.5 0s3 5 4.5 0 3-5 4.5 0',
  Polish: 'M8 1.5 9.6 6.4 14.5 8 9.6 9.6 8 14.5 6.4 9.6 1.5 8 6.4 6.4z',
  Modes3D: 'M1.5 8h13M4 5 1.5 8 4 11M12 5l2.5 3-2.5 3M8 3v10',
  ModeMaps: 'M2 3h3.5v10H2zM6.3 3h3.5v10H6.3zM10.5 3H14v10h-3.5z',
  Sharpen: 'M8 1.5 14.5 14h-13zM8 6.5v3.5',
  DensityModify: 'M2 13h12M3.5 13V9.5M6.5 13V4M9.5 13V6.5M12.5 13V11M2 3.5h4M10 3.5h4',
  MaskCreate: 'M8 2c4 0 6 2.6 6 5.6S11.5 14 8 14 2 11.6 2 8.2 4 2 8 2z',
  MapScore: 'M2.5 14V9M6.2 14V5M9.8 14V7M13.5 14V2',
  MultiBody: 'M5 1.5 8 3.2v3.6L5 8.5 2 6.8V3.2zM11 7.5l3 1.7v3.6L11 14.5l-3-1.7V9.2zM7.2 7.4 8.8 8.6',
  VolumeTools: 'M2.5 4h11M2.5 8h11M2.5 12h11M6 2.5v3M10.5 6.5v3M5 10.5v3',
  ImportMap: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM8 4.5v6M5.5 8 8 10.5 10.5 8',
  ExportParticles: 'M3 9.5v4h10v-4M8 10V2M5 4.8 8 2l3 2.8',
  ExportPicks: 'M3 9.5v4h10v-4M8 10V2M5 4.8 8 2l3 2.8M5.5 12a.5.5 0 1 0 .01 0M10.5 12a.5.5 0 1 0 .01 0',
  ImportPicks: 'M3 9.5v4h10v-4M8 2v8M5 7.2 8 10l3-2.8M5.5 12a.5.5 0 1 0 .01 0M10.5 12a.5.5 0 1 0 .01 0',
  ModelValidate: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM5.2 8.3l2 2 3.8-4',
  FitModel: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM5 7.5c1-1.5 2-1.5 3 0s2 1.5 3 0M5 10c1-1.5 2-1.5 3 0s2 1.5 3 0',
  ModelFromSequence: 'M2 3h5M2 6h4M2 9h5M2 12h3M9 4l5 2.5v5L9 14l-3-2v-3.5',
  Structor: 'M3 13l3-4 3 2 3-5 2 1M3 13h1M6 9h1M9 11h1M12 6h1',
  RefineModel: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM5 9l2 2 4-5',
  ModelMap: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM5.5 6.5a1 1 0 1 0 .01 0M10.5 6.5a1 1 0 1 0 .01 0M8 10.5a1 1 0 1 0 .01 0M5.5 6.5 8 10.5l2.5-4',
  Projections: 'M8 1.5 12 3.8v4.4L8 10.5 4 8.2V3.8zM1.5 12.5h4v2.5h-4zM6 12.5h4v2.5H6zM10.5 12.5h4v2.5h-4zM8 10.5v2',
  HelicalSymmetry: 'M4.5 1.5c7 2 7 4.5 0 6.5s-7 4.5 0 6.5M11.5 1.5c-7 2-7 4.5 0 6.5s7 4.5 0 6.5',
  HelicalSearch: 'M4.5 1.5c7 2 7 4.5 0 6.5s-7 4.5 0 6.5M11.5 1.5c-7 2-7 4.5 0 6.5s7 4.5 0 6.5',
  HelicalIndex: 'M2 3h12M2 6h12M2 10h12M2 13h12M8 1.5v13',
  HelicalScan: 'M4.5 1.5c7 2 7 4.5 0 6.5s-7 4.5 0 6.5M10 10.5l4 4M11.5 13a2.5 2.5 0 1 0 0-.01',
  Interfaces: 'M6 8m-4.2 0a4.2 4.2 0 1 0 8.4 0a4.2 4.2 0 1 0-8.4 0M10 8m-4.2 0a4.2 4.2 0 1 0 8.4 0a4.2 4.2 0 1 0-8.4 0M8 5.2v5.6',
  LigandReport: 'M8 1.5 13.6 4.75v6.5L8 14.5 2.4 11.25v-6.5zM8 5.2 10.4 6.6v2.8L8 10.8 5.6 9.4V6.6z',
  LigandRestraints: 'M8 1.5 13.6 4.75v6.5L8 14.5 2.4 11.25v-6.5zM5.4 8h5.2',
  UnexplainedDensity: 'M2 8a6 6 0 1 0 12 0A6 6 0 0 0 2 8zm3.5-1.5a1.5 1.5 0 1 0 3 0 1.5 1.5 0 0 0-3 0zm4 3a1 1 0 1 0 2 0 1 1 0 0 0-2 0z',
  TomoImport: 'M2 5.5 14 3M2 9h12M2 12.5 14 15M8 1v3',
  TomoMotionCtf: 'M2 4.5 14 2.5M2 8h12M2 11.5l12 2M11 8m-2 0a2 2 0 1 0 4 0a2 2 0 1 0-4 0',
  TomoAlign: 'M2 4l12 3M2 12l12-3M8 2v12',
  ParticleCurve: 'M2 2v12h12M4 11c2.500-4 5-6.500 9-8M5 10h.1M8 6.500h.1M11 4h.1',
  BestMicrographs: 'M2 14h12M3 14V5M6 14V7M9 14V9.500M12 14V12M2.500 3l1 1 2-2',
  Sieve: 'M2 3h12l-4.500 5v5l-3 1.500V8zM5 5.500h.1M8 5.500h.1M11 5.500h.1',
  TomoReconstruct: 'M2.5 3h11v10h-11zM2.5 6.3h11M2.5 9.7h11M6 3v10M10 3v10',
  TomoHandPick: 'M2 2.5h12v11H2zM8 6.5l1.2 2.4 2.6.4-1.9 1.800.4 2.600L8 12.400 5.700 13.700l.4-2.600L4.200 9.300l2.600-.4z',
  TomoPick: 'M2 2.5h12v11H2zM8 8m-2.6 0a2.6 2.6 0 1 0 5.2 0a2.6 2.6 0 1 0-5.2 0M8 3.5v1.9M8 10.6v1.9M3.2 8h1.9M10.9 8h1.9',
  TomoExtract: 'M2 6.5h7.5V14H2zM4.2 4.3h7.5v7.5M6.5 2h7.5v7.5',
  TomoReconstructParticle: 'M8 5.5 12 8v4L8 14.5 4 12V8zM4 8l4 2.5L12 8M8 10.5v4M2 1.5l3.2 2.8M14 1.5l-3.2 2.8M8 1v3',
  TomoRefine3D: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM2 5l6 3.5L14 5M8 8.5v6M4.6 5.4l1.7-.9M9.7 4.5l1.7.9',
  TomoCtfRefine: 'M1 6c1.5-4 3-4 4.5 0s3 4 4.5 0 3-4 4.5 0M2 14l12-3M2 10.5l12 1',
  TomoPolish: 'M8 1 9.2 4.8 13 6 9.2 7.2 8 11 6.8 7.2 3 6 6.8 4.8zM2 14.5l12-2.5M2 12l12 0',
  DeepPick: 'M8 8m-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0M8 8m-1.2 0a1.2 1.2 0 1 0 2.4 0a1.2 1.2 0 1 0-2.4 0M8 1v3M8 12v3M1 8h3M12 8h3',
  TemplateMatch: 'M2 2h12v12H2zM8 5.2 10.6 6.7v3L8 11.2 5.4 9.7v-3zM5.4 6.7 8 8.2l2.6-1.5M8 8.2v3',
  ParticleSets: 'M6 8m-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0M10 8m-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0',
  RebalanceViews: 'M8 2v12M3 5h10M3 5l-1.5 4h3zM13 5l-1.5 4h3zM5 14h6',
  ClassAverages: 'M2 2h5v5H2zM9 2h5v5H9zM2 9h5v5H2zM11.5 9v5M9 11.5h5',
  RefineChain: 'M8 1.5 14 5v6l-6 3.5L2 11V5zM5 8h6M9 6l2 2-2 2',
  AttributeGains: 'M2 14h12M3.5 14V9h2v5M7 14V5h2v9M10.5 14V7h2v7M3 4l3-2 3 2 4-3',
  PlaceMolecules: 'M1.5 12.5h13M4.5 9a2 2 0 1 0 0 .01zM11 6a2 2 0 1 0 0 .01zM8 10.5a1.6 1.6 0 1 0 0 .01zM2.5 14.5l2-2M13.5 14.5l-2-2',
};
const icon = t => `<span class="ico k-${kindOf(t)}" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="${GLYPH[t] || 'M3 3h10v10H3z'}"/></svg></span>`;
// the project as its processing line: stages in order, newest job first within a stage
const STAGES = [
  ['Micrographs', ['Import', 'MotionCtf', 'ImportMicrographs', 'Curate', 'Starred', 'MicrographSubset', 'Pick', 'ManualPick', 'DeepPick', 'ReviewPicks', 'ImportPicks', 'FilamentPick', 'FilamentNet', 'Extract', 'ImportParticles']],
  ['2D classes', ['Class2D', 'Select']],
  ['3D', ['InitialModel', 'Refine3D', 'HeteroRefine', 'Class3D', 'LocalRefine', 'Reconstruct', 'ParticleCurve', 'BestMicrographs', 'Sieve', 'SymExpand', 'Subtract', 'SubParticles', 'CtfRefine', 'Polish', 'AttributeGains', 'Modes3D', 'ModeMaps', 'PlaceMolecules']],
  ['Maps', ['ImportMap', 'Sharpen', 'DensityModify', 'HelicalSymmetry', 'HelicalIndex', 'HelicalScan', 'HelicalSearch', 'MaskCreate', 'MapScore', 'FitModel', 'ModelFromSequence', 'Structor', 'RefineModel', 'ModelValidate', 'ModelMap', 'Interfaces', 'LigandReport', 'LigandRestraints', 'UnexplainedDensity', 'Projections']],
];
// a scheduled job's inputs that have not finished yet (it runs after them)
function pendingInputs(j) { return (j.inputs || []).map(n => jobs.find(y => y.name === n)).filter(x => x && x.status !== 'finished'); }
// the input types a job may start beside while they still run: scheduler.FOLLOWS, read from the served job types
// (/api/project/jobtypes, uimeta.annotate `follows`; none for a type that does not) - no table of its own here
const followsOf = t => (types[t] || {}).follows || null;
// a job not started yet (j, its unfinished inputs `pend`) that may start beside them (scheduler.beside): the first such
// input, or null - every unfinished input is of a type it follows and runs or is queued
function followUp(j, pend) {
  const ups = followsOf(j.type);
  if (!(ups && pend.length && pend.every(x => ups.includes(x.type) && ['running', 'queued'].includes(x.status)))) return null;
  // an ordinary follower holding a GPU never starts beside a Live job or a chain one feeds (scheduler.beside: it could
  // strand it); a Live follower and one that holds no GPU (a Live pick stage's merge) may
  return j.live_stage || followCpu(j.type) || !liveAbove(pend) ? pend[0] : null;
}
const followCpu = t => !!(types[t] || {}).cpu_job;
// a Live job among the unfinished inputs' unfinished ancestors (scheduler.beside's walk)
function liveAbove(pend) {
  const todo = [...pend], seen = new Set();
  while (todo.length) {
    const u = todo.pop();
    if (!u || seen.has(u.name)) continue;
    seen.add(u.name);
    if (u.live_stage) return true;
    (u.inputs || []).forEach(n => { const y = jobs.find(z => z.name === n); if (y && ['running', 'queued', 'suspended'].includes(y.status)) todo.push(y); });
  }
  return false;
}
// the form's inputs that may name such a job (Pick: micrographs, Extract: picks, MergePicks: its list of picks)
const followInputs = t => { const ups = followsOf(t.type) || []; return (t.inputs || []).filter(i => (i.types || []).some(x => ups.includes(x))); };
// a failed / stopped job of this type goes on where it ended: scheduler.RESUMABLE, read from the served job types
// (/api/project/jobtypes, uimeta.annotate `resumable`) - no list of its own here
const resumableType = t => !!(types[t] || {}).resumable;
// "246 of 5,601 micrographs so far" of a job beside its running input (pipeline._follow's summary keys)
// (an Extract in one process with its Pick follows the Pick's MotionCtf: "made", not "picked")
const besideText = (type, s) => { const up = jobs.find(y => y.name === s.follows);
  return `${(+s.follows_done || 0).toLocaleString()}${s.follows_total ? ' of ' + (+s.follows_total).toLocaleString() : ''} micrographs${up && up.type !== 'MotionCtf' ? ' picked' : ''} so far`; };
const resumedText = r => r.was === 'finalized' ? `Opened again ${new Date(r.t * 1000).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'})} after it was finalized: the ${(+r.kept || 0).toLocaleString()} it had done are kept and the rest of its input is done now.` : `Resumed ${new Date(r.t * 1000).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'})}: `
  + `${(+r.kept || 0).toLocaleString()} micrographs it had made were kept (the last ${r.checked} checked)`
  + ((r.redone || []).length ? `; made again: ${r.redone.map(n => `${n} (${(r.why || {})[n] || ''})`).join(', ')}` : '; none needed making again')
  + (r.after_input ? `; ${r.after_input} more made again because their micrograph was` : '')
  + (r.tmp_removed ? `; ${r.tmp_removed} leftover temporary file(s) removed` : '') + '.'
  + (r.error ? ` It had ended: ${r.error}` : '');
// the two halves of a 2D selection: the classes chosen (Selected) and the ones left out (Rejected), named apart
const leftOutSel = j => j.type === 'Select' && (j.selection === 'rejected' || /_rejected_of\d+$/.test(j.name));
const selTitle = j => j.type !== 'Select' ? null : leftOutSel(j) ? 'Rejected' : j.selection === 'selected' ? 'Selected' : null;
// a job's key numbers with a value missing in its summary: no empty brackets, no label or unit left without its number
// ("50 ptcls x 2 ()" -> "50 ptcls x 2", "3.20 Å · B" -> "3.20 Å", " ptcls · K" -> ""); a part with a number stays as it is
function tidyKey(k) {
  k = String(k || '');
  if (/^failed:/.test(k)) return k;
  return k.replace(/\s*\(\s*\)/g, '').split(' · ')
    .filter(x => /[\d⚠]/.test(x) || (x.trim() && !/^\s|\s\s|\s$/.test(x) && !/^[A-Za-z]{1,2}$/.test(x)))
    .map(x => x.replace(/\s+x\s*$/, '').replace(/\s\s+/g, ' ').trim()).join(' · ');
}
// a running movie job's progress (webapp _rail_progress: its progress.json loop, else its summary's progress):
// "123 of 544 micrographs · ~4 min left", "training · ~1 min left" (a Denoise job's network), else its stage's name
const spanText = s => s < 90 ? `${Math.round(s)} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${String(Math.floor(s % 3600 / 60)).padStart(2, '0')} min`;
function progText(p) {
  if (!p) return '';
  const left = p.left != null ? ` · ~${spanText(p.left)} left` : '';
  if (p.n && /^training/.test(p.label || '')) return 'training' + left;
  if (p.text) return p.text + left;          // a live movie job: done of what its gate passes, made, left out and why
  if (p.n) return `${(+p.i || 0).toLocaleString()} of ${(+p.n).toLocaleString()} ${p.label || 'done'}` + left;
  return p.stage || '';
}
function keyText(j) {
  const held = window.CelerisReviewGate ? CelerisReviewGate.keyText(j) : '';     // web/reviewgate.js: review.py's hold
  if (held) return held;
  if (j.status === 'queued') { const p = pendingInputs(j), w = (j.summary || {}).gpu_wait;
    if (j.follow && followUp(j, p) && p.every(x => x.status === 'running')) return 'starts beside ' + p.map(x => x.name.slice(0, 3)).join(', ') + (w ? ' · ' + gpuWaitText(w) : '');
    return (p.length ? 'after ' + p.map(x => x.name.slice(0, 3)).join(', ') : w ? gpuWaitText(w) : 'next in the queue') + (j.lane ? ' · ' + j.lane : ''); }
  if (j.status === 'running' && (j.summary || {}).follows && j.summary.follows_status === 'running') return `beside ${j.summary.follows.slice(0, 3)} · ${besideText(j.type, j.summary)}`;
  if (j.status === 'running' && j.cluster && j.cluster.where) return `${j.cluster.where} · ${j.lane}`;
  if (j.status === 'running' && j.prog) return progText(j.prog) || 'running';
  if (j.status === 'waiting') return 'waiting for you';
  if (j.status === 'suspended') return 'waiting to resume in Live';
  if (j.status === 'cancelled') return 'stopped';
  if (j.status === 'finished' && leftOutSel(j)) return (j.key || '').replace(/ (kept|left out).*$/, ' ptcls') || 'finished';     // the title says Rejected
  return j.status;
}
// a job of a cluster submission that the node has not reached yet (cluster._waiting) is marked running (claimed) but
// waits: its dot is a queued one
const dotOf = j => j.status === 'running' && j.cluster && j.cluster.waiting ? 'queued' : j.status;
function stageOf(t) { const i = STAGES.findIndex(([, ts]) => ts.includes(t)); return i < 0 ? STAGES.length : i; }
// a type in no stage above: the stage named by its registry group (Tomography ...), else Other
const stageName = t => { const i = stageOf(t); return i < STAGES.length ? STAGES[i][0] : (types[t] || {}).group || 'Other'; };
function headline(i, js) {
  const fin = js.filter(j => j.status === 'finished');
  const num = (k, re) => { const m = String(k || '').match(re); return m ? m[1] : null; };
  if (i === 0) {
    const mc = fin.find(j => j.type === 'MotionCtf'), ex = fin.find(j => j.type === 'Extract');
    return [mc && num(mc.key, /([\d,]+) mics/) + ' micrographs', ex && num(ex.key, /([\d,]+) ptcls/) + ' particles'].filter(Boolean).join(', ');
  }
  if (i === 1) {                     // the kept classes' Select, not its left-out output (whichever the list has first)
    const s = fin.find(j => j.type === 'Select' && !leftOutSel(j) && / kept/.test(j.key || ''));
    return s ? num(s.key, /([\d,]+) kept/) + ' particles kept' : '';
  }
  const r = fin.map(j => parseFloat(num(j.key, /([\d.]+) Å/))).filter(x => x > 0);
  return r.length ? `best ${Math.min(...r).toFixed(2)} Å` : '';
}
let railView = 'list';
try { railView = localStorage.getItem('celeris-rail') || 'list'; } catch (e) {}
// one job's flow: what it was made from (every input, back to the movies) and every job made from it, the rest of the
// project hidden; flowAfter keeps only the jobs made from it (what came after a picking job, say)
let flowFocus = null, flowAfter = false;
function flowFamily(name, afterOnly) {
  const by = new Map(jobs.map(j => [j.name, j])), kids = new Map();
  jobs.forEach(j => (j.inputs || []).forEach(p => { if (!kids.has(p)) kids.set(p, []); kids.get(p).push(j.name); }));
  const walk = (next, seen) => { const st = [name]; while (st.length) next(st.pop()).forEach(n => { if (n !== name && !seen.has(n)) { seen.add(n); st.push(n); } }); return seen; };
  return {down: walk(n => kids.get(n) || [], new Set()), up: afterOnly ? new Set() : walk(n => (by.get(n) || {}).inputs || [], new Set())};
}
function focusFlow(name, view) {
  flowFocus = name && name !== flowFocus ? name : null; flowAfter = false;
  if (flowFocus && view && railView !== view) { railView = view; try { localStorage.setItem('celeris-rail', view); } catch (e) {} }
  renderList();
  const el = flowFocus && document.querySelector(`#list .job[data-n="${CSS.escape(flowFocus)}"]`);
  if (el) el.scrollIntoView({block: 'nearest'});
}
// the rail's name of a type: its plain name without the bracketed note ("Pick particles (automatic)" -> "Pick particles")
// a job type's plain name (dash.js's own: it must not depend on a script loaded after it, inputs.js has its own)
const jobTypeName = t => (types[t] || {}).name || t;
const railName = t => jobTypeName(t).replace(/\s*\([^)]*\)$/, '') || t;
const jobTitle = x => `${x.name.slice(0, 3)} · ${selTitle(x) || (types[x.type] || {}).name || x.type}`;
// a job page's "requested by" line (params requested_by, audit.requester): the person (projects with users) and the AI
// agent that made it - "via Claude Code (model ..., session ...)"; the model is self-declared or from the client's
// configuration, never verified
function reqByHtml(rb) {
  if (!rb) return '';
  const ag = rb.agent, people = window.CelerisPeople && CelerisPeople.on();
  if (!ag && !people) return '';
  const bits = ag ? [ag.model ? 'model ' + ag.model : '', ag.client ? 'client ' + ag.client : '', ag.session ? 'session ' + String(ag.session).slice(0, 12) : ''].filter(Boolean) : [];
  const via = ag ? ` via ${esc(ag.name || 'an agent')}${bits.length ? ' (' + esc(bits.join(', ')) + ')' : ''}` : '';
  return `<span class="muted reqby" title="who asked for this job; it runs as the OS account that serves the project${ag ? '. Made by an AI agent: its model and session are what the agent or its client declared, not verified' : ''}">requested by ${esc(rb.name || '')}${via}</span>`;
}
function renderList() {
  const q = $('#q').value.trim().toLowerCase();
  if (flowFocus && !jobs.some(j => j.name === flowFocus)) flowFocus = null;
  const fam = flowFocus ? flowFamily(flowFocus, flowAfter) : null;
  const inFam = j => !fam || j.name === flowFocus || fam.down.has(j.name) || fam.up.has(j.name);
  const rows = jobs.filter(j => inFam(j)).filter(j => !q || `${j.name} ${j.type} ${(types[j.type] || {}).name || ''} ${j.status} ${j.label || ''} ${j.final ? 'final' : ''} ${j.by || ''} ${j.agent ? 'agent ' + j.agent : 'person'}`.toLowerCase().includes(q))
    .slice().sort((a, b) => b.id - a.id);                     // newest first in every view
  document.querySelectorAll('#rv button').forEach(b => { b.classList.toggle('on', b.dataset.v === railView); b.setAttribute('aria-pressed', String(b.dataset.v === railView)); });
  $('.wrap').classList.toggle('flowing', railView === 'flow');
  const fcls = j => !fam ? '' : j.name === flowFocus ? 'focus' : fam.up.has(j.name) ? 'anc' : '';
  // one tab stop for the whole list (the open job's row, else the first): the arrows move between rows, F shows a row's flow
  const ae0 = document.activeElement, focusedRow = ae0 && ae0.closest && ae0.closest('#list .job') ? ae0.closest('#list .job').dataset.n : null;
  const tabRow = [focusedRow, current].find(n => n && rows.some(j => j.name === n)) || (rows[0] || {}).name;
  const row = j => { const kt = keyText(j); return `<div class="job ${esc(j.status)} ${j.name === current ? 'sel' : ''} ${fcls(j)}" data-n="${esc(j.name)}" tabindex="${j.name === tabRow ? 0 : -1}" role="${cmpMode ? 'checkbox' : 'link'}" ${cmpMode ? `aria-checked="${cmpSel.has(j.name)}"` : j.name === current ? 'aria-current="page"' : ''} aria-label="${esc(j.name.slice(0, 3))} ${esc(jobTypeName(j.type))}, ${esc(j.status === 'finished' || kt.includes(j.status) ? kt : j.status + ', ' + kt)}" aria-keyshortcuts="F" title="${esc(jobTypeName(j.type))} (${esc(j.type)}) · ${esc(kt)}">
      ${cmpMode ? `<span class="cmpck" aria-hidden="true">${cmpSel.has(j.name) ? '✓' : ''}</span>` : ''}
      <button class="ffoc" tabindex="-1" data-f="${esc(j.name)}" aria-label="${j.name === flowFocus ? 'show every job' : 'show only this job\'s flow'}" title="${j.name === flowFocus ? 'show every job again' : 'only this job\'s flow: what it was made from and every job made from it'}">${j.name === flowFocus ? '✕' : '⌖'}</button>
      ${icon(j.type)}<div class="t"><span class="n">${String(j.id).padStart(3, '0')}</span>${selTitle(j) ? `<span class="seltag ${leftOutSel(j) ? 'rej' : 'sel'}">${selTitle(j)}</span>` : `<span class="tn">${esc(railName(j.type))}</span>`}${j.final ? '<span class="fin" title="' + esc(j.final_note || 'final') + '">★</span>' : ''}${window.CelerisReviewGate ? CelerisReviewGate.tag(j) : ''}</div>
      <div class="k" title="${esc(leftOutSel(j) ? kt : j.key || kt)}"><span class="dot ${esc(dotOf(j))} ${dotOf(j) === 'running' ? 'pulse' : ''}"></span>${esc(j.status === 'finished' && !leftOutSel(j) ? (j.key || 'finished') : kt)}</div>
      <div class="l">${j.label ? `<span class="ll">${esc(j.label)}</span>` : ''}${j.by && window.CelerisPeople && CelerisPeople.on() ? `<span class="bytag" title="requested by ${esc(j.by)}">${esc(j.by)}</span>` : ''}${j.agent ? `<span class="bytag agenttag" title="made by an AI agent: ${esc(j.agent_text || j.agent)} (model self-declared or from the client's configuration, not verified); type 'agent' in the search to list these jobs">${esc(j.agent)}</span>` : ''}${j.lane ? `<span class="lanetag" title="${esc(laneText(j))}">${esc(j.lane)}</span>` : ''}${window.CelerisFinalize ? CelerisFinalize.tag(j) : ''}${j.cleared ? `<span class="lanetag" title="its heavy files were cleared to free disk space${j.cleared.held ? ' (in the Trash)' : ''}: Run again on its page">cleared</span>` : ''}</div></div>`; };
  let html;
  if (railView === 'stages') {
    const groups = STAGES.map(([n]) => [n, []]);
    rows.forEach(j => { const n = stageName(j.type); let g = groups.find(([x]) => x === n); if (!g) groups.push(g = [n, []]); g[1].push(j); });
    groups.sort((a, b) => (a[0] === 'Other') - (b[0] === 'Other'));
    html = groups.filter(([, js]) => js.length).map(([n, js]) => `
      <section class="stg"><h3>${esc(n)}<span class="hl">${esc(headline(STAGES.findIndex(([x]) => x === n), js))}</span></h3>
        ${js.map(row).join('')}</section>`).join('');
  } else if (railView === 'flow' && !q) html = flowRail(rows, row);
  else html = `<div class="plain">${rows.map(row).join('')}</div>`;
  applyRail(railView === 'flow' && !q ? flowNeed : 0);
  const focusBar = fam ? `<div class="focbar"><div class="fbt">${flowAfter ? 'After' : 'Flow of'} <b>${esc(jobTitle(jobs.find(j => j.name === flowFocus)))}</b> · ${fam.down.size} after${flowAfter ? '' : `, ${fam.up.size} before`}</div>
      <span class="seg" id="fdir"><button data-a="0" class="${flowAfter ? '' : 'on'}" title="what it was made from and every job made from it">Before and after</button><button data-a="1" class="${flowAfter ? 'on' : ''}" title="only the jobs made from it, directly or further down">After it</button></span>
      <button class="quiet" id="focclr" title="show every job again">✕ All jobs</button></div>` : '';
  // keyboard focus on a row survives the poll's redraw (the list is drawn again every few seconds)
  const ae = document.activeElement, hadFocus = ae && ae.closest && ae.closest('#list .job') ? ae.closest('#list .job').dataset.n : null;
  $('.wrap').classList.toggle('comparing', cmpMode);
  if ($('#cmpmode')) { $('#cmpmode').classList.toggle('on', cmpMode); $('#cmpmode').setAttribute('aria-pressed', cmpMode); }
  $('#list').innerHTML = focusBar + (cmpMode || cmpSel.size ? `<div class="cmpbar" role="toolbar" aria-label="compare jobs"><span title="choose 2 to 4 jobs">${cmpSel.size ? `${cmpSel.size} chosen${cmpSel.size === 1 ? ', choose more' : ''}` : 'Choose 2–4 jobs'}</span>
      <button class="go" id="cmpgo" ${cmpSel.size < 2 ? 'disabled' : ''}>Compare</button><button id="cmpclr" title="${cmpMode ? 'leave compare mode: a click opens a job again' : 'clear the selection'}">${cmpMode ? 'Done' : 'Clear'}</button></div>` : '')
    + (html || `<div class="empty">${q ? 'No job matches' + (fam ? ' in this flow.' : '.') : 'No jobs yet: start with New job, Import movies.'}</div>`);
  document.querySelectorAll('#list .ffoc').forEach(b => { b.onclick = ev => { ev.stopPropagation(); focusFlow(b.dataset.f); }; b.onkeydown = ev => ev.stopPropagation(); });
  if (fam) {
    document.querySelectorAll('#fdir button').forEach(b => b.onclick = () => { flowAfter = b.dataset.a === '1'; renderList(); });
    $('#focclr').onclick = () => focusFlow(null);
  }
  document.querySelectorAll('.job').forEach(e => {
    e.classList.toggle('cmp', cmpSel.has(e.dataset.n));
    // compare mode or shift-click: choose jobs to compare (2 to 4); ctrl / cmd / middle click: the job in a new tab
    e.onclick = ev => {
      if (ev.ctrlKey || ev.metaKey) { window.open('#' + e.dataset.n.slice(0, 3), '_blank', 'noopener'); return; }
      if (cmpMode || ev.shiftKey) { toggleCmp(e.dataset.n); return; }
      showJob(e.dataset.n);
    };
    e.onauxclick = ev => { if (ev.button === 1) { ev.preventDefault(); window.open('#' + e.dataset.n.slice(0, 3), '_blank', 'noopener'); } };
    e.onkeydown = ev => {
      if (ev.key === 'Enter' && !cmpMode) { ev.preventDefault(); showJob(e.dataset.n); }
      else if ((ev.key === ' ' || ev.key === 'Enter') && cmpMode) { ev.preventDefault(); toggleCmp(e.dataset.n); }
      else if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp' || ev.key === 'Home' || ev.key === 'End') {
        const all = [...document.querySelectorAll('#list .job')], i = all.indexOf(e);
        const to = all[ev.key === 'Home' ? 0 : ev.key === 'End' ? all.length - 1 : i + (ev.key === 'ArrowDown' ? 1 : -1)];
        if (to) { ev.preventDefault(); to.focus(); }
      } else if ((ev.key === 'f' || ev.key === 'F') && !ev.ctrlKey && !ev.metaKey && !ev.altKey) { ev.preventDefault(); focusFlow(e.dataset.n); }
    };
    e.onfocus = () => document.querySelectorAll('#list .job').forEach(x => { x.tabIndex = x === e ? 0 : -1; });
  });
  if (hadFocus) { const r = [...document.querySelectorAll('#list .job')].find(x => x.dataset.n === hadFocus); if (r) r.focus({preventScroll: true}); }
  if ($('#cmpgo')) { $('#cmpgo').onclick = () => showCompare([...cmpSel]); $('#cmpclr').onclick = () => { cmpSel.clear(); cmpMode = false; renderList(); }; }
  if (window.CelerisWorkflows) CelerisWorkflows.railBar(fam ? [flowFocus, ...fam.up, ...fam.down] : null, [...cmpSel]);   // web/workflows.js
  if (window.CelerisJobReport) CelerisJobReport.railBar([...cmpSel]);   // web/jobreport.js: one report of the selected jobs
}
// the open job changed: only its row and the last one's change (the class, aria-current, the list's one tab stop) - the
// whole list was drawn again at every click (~40 ms at 500 jobs); drawn whole when the list is not on the page yet
function markCurrent(name) {
  const list = $('#list');
  current = name;
  const rows = list ? [...list.querySelectorAll('.job')] : [];
  if (!rows.length || cmpMode) { renderList(); return; }
  // every row against the open job (current may have been set elsewhere - Live's pages - without the rows following)
  const ae = document.activeElement, focused = ae && ae.closest && ae.closest('#list .job');
  for (const r of rows) {
    const on = r.dataset.n === name;
    if (on) { r.classList.add('sel'); r.setAttribute('aria-current', 'page'); }
    else { r.classList.remove('sel'); r.removeAttribute('aria-current'); }
  }
  if (!focused) { const to = rows.find(r => r.dataset.n === name) || rows[0]; rows.forEach(r => { r.tabIndex = r === to ? 0 : -1; }); }
}
function toggleCmp(n) {
  if (cmpSel.has(n)) cmpSel.delete(n); else if (cmpSel.size < 4) cmpSel.add(n);
  else alert('Up to 4 jobs can be compared: remove one first.');
  renderList();
}
// jobs side by side: key numbers, the settings that differ, FSC curves and resolution per iteration
// the compared jobs' curves differ in dash and marker too, not in colour alone (WCAG 1.4.1; colours as plotstyle's series)
const CMP_DASH = ['solid', 'dash', 'dot', 'dashdot'], CMP_SYM = ['circle', 'square', 'diamond', 'triangle-up'];
async function showCompare(names) {
  current = null; renderList();
  $('#main').innerHTML = `<div class="jpage">${skeleton('Loading the jobs', 'page')}</div>`;
  let js;
  try { js = await Promise.all(names.map(n => api('/api/project/job?job=' + encodeURIComponent(n)))); }
  catch (e) { $('#main').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
  const C = SERIES();
  const head = js.map((j, i) => `<th><span class="cmpdot" style="background:${C[i]}"></span><a href="#${esc(j.name.slice(0, 3))}" data-n="${esc(j.name)}">${esc(j.name)}</a></th>`).join('');
  const val = (j, f) => { try { const v = f(j.summary || {}, j); return v === undefined || v === null || v === '' ? '–' : v; } catch (e) { return '–'; } };
  const A = v => typeof v === 'number' ? fixA(v) + ' Å' : undefined;
  const ROWS = [['Type', (s, j) => (types[j.type] || {}).name || j.type], ['Status', (s, j) => j.status],
    ['Resolution', (s, j) => { const r = resolution(s); return NO_OWN_RESOLUTION.includes(j.type) ? undefined : typeof r === 'number' && atNyquist(s, r) ? `≤ ${A(r)} (Nyquist-limited)` : A(r); }], ['Unmasked', s => A(s.resolution_unmasked_a)],
    ['Sharpened', s => A((s.sharpened || {}).resolution_a)], ['B-factor', s => { const b = s.b_factor ?? (s.sharpened || {}).b_factor; return typeof b === 'number' ? b.toFixed(0) + ' Å²' : undefined; }],
    ['Particles', s => typeof (s.particles_used ?? s.particles) === 'number' ? (s.particles_used ?? s.particles).toLocaleString() : undefined],
    ['Classes', s => typeof s.classes === 'number' ? s.classes : undefined],
    ['Iterations', s => Array.isArray(s.history) ? s.history.length : undefined],
    ['Run time', s => { const t = s.seconds ?? s.seconds_total; return typeof t === 'number' ? (t >= 120 ? Math.round(t / 60) + ' min' : Math.round(t) + ' s') : undefined; }]];
  const rows = ROWS.map(([k, f]) => [k, js.map(j => val(j, f))]).filter(([, v]) => v.some(x => x !== '–'));
  // where each number came from: two resolutions compare only on the same particles, mask, sampling and symmetry
  const inputsOf = j => ((jobs.find(x => x.name === j.name) || {}).inputs || []).map(n => n.slice(0, 3)).join(', ');
  const PROV = [['Made from', (s, j) => inputsOf(j)], ['Pixel size', s => typeof s.apix === 'number' ? s.apix.toFixed(3) + ' Å' : undefined],
    ['Box', s => typeof s.box === 'number' ? s.box + ' px' : undefined], ['FSC mask', s => s.fsc_mask],
    ['Symmetry', (s, j) => s.sym || (j.params || {}).sym]];
  const prov = PROV.map(([k, f]) => [k, js.map(j => val(j, f))]).filter(([, v]) => v.some(x => x !== '–'));
  const differ = prov.filter(([, v]) => new Set(v).size > 1).map(([k]) => k.toLowerCase());
  // run bookkeeping is no setting: where and when it ran (cluster_*, lane, run_*, GPUs, submission times), threshold
  // revisions, which workflow made it
  const skip = /^(run_|cluster_|settings_version$|gpus$|live_gpus$|lane$|jobs_per_gpu$|threshold_(rev|history|applied)$|workflow(_key)?$|made_by$|follows(_done|_total|_status)?$|(queued|created|started|finished|submitted|updated)(_at)?$)/;
  const keys = [...new Set(js.flatMap(j => Object.keys(j.params || {})))].filter(k => !skip.test(k)).sort();
  const show = v => v === undefined ? '–' : typeof v === 'object' ? JSON.stringify(v) : String(v);
  // the inputs first (particles, poses, map, mask ...: each type's own inputs), then what sets the sampling and the
  // map (pixel size, box, symmetry, mask, start), then the rest by name; each row by its form label where it has one
  const inNames = new Set(js.flatMap(j => ((types[j.type] || {}).inputs || []).map(i => i.name)));
  const FIRST = ['apix', 'particle_apix', 'raw_box', 'box_px', 'box', 'box_a', 'pad', 'sym', 'mask', 'start', 'reference_class', 'max_res_a'];
  const rank = k => inNames.has(k) ? 0 : FIRST.includes(k) ? 1 + FIRST.indexOf(k) / 100 : 2;
  const diff = keys.filter(k => new Set(js.map(j => show((j.params || {})[k]))).size > 1).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  const labelOf = k => { for (const j of js) { const t = types[j.type] || {}; const f = (t.settings || []).find(x => x.name === k) || (t.inputs || []).find(x => x.name === k); if (f && f.label) return f.label; } return k; };
  $('#main').innerHTML = `<div class="jhead"><div class="title"><h1>Compare ${js.length} jobs</h1>
      <div class="sub muted">change the selection with Compare in the job list (or shift-click a job)</div></div>
      <div class="acts"><button id="cmpdone">Done</button></div></div>
    <div class="cmpgrid">
      <div class="vcard"><h3>Numbers</h3><table class="cmpt"><tr><th></th>${head}</tr>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td>${v.map(x => `<td>${esc(String(x))}</td>`).join('')}</tr>`).join('')}</table></div>
      ${prov.length ? `<div class="vcard"><h3>Where the numbers come from</h3><table class="cmpt"><tr><th></th>${head}</tr>${prov.map(([k, v]) => `<tr class="${new Set(v).size > 1 ? 'cmpdiff' : ''}"><td>${esc(k)}</td>${v.map(x => `<td>${esc(String(x))}</td>`).join('')}</tr>`).join('')}</table>
        <p class="muted cmpnote">${differ.length ? `These jobs differ in ${esc(differ.join(', '))}: their resolutions measure different things, so the lower number alone does not make a better map. ` : ''}A resolution value does not say which map is more correct; check the maps, and a model's fit where there is one.</p></div>` : ''}
      <div class="vcard"><h3>Settings that differ</h3>${diff.length ? `<table class="cmpt"><tr><th></th>${head}</tr>${diff.map(k => `<tr${rank(k) === 0 ? ' class="cmpdiff"' : ''}><td title="${esc(k)}">${esc(labelOf(k))}</td>${js.map(j => `<td>${esc(show((j.params || {})[k]))}</td>`).join('')}</tr>`).join('')}</table>` : '<p class="muted">The same settings (inputs aside).</p>'}</div>
      <div class="vcard"><h3>Fourier shell correlation</h3><div id="cmpfsc" class="vplot"><p class="muted">no FSC curves in these jobs</p></div></div>
      <div class="vcard"><h3>Resolution per iteration</h3><div id="cmpit" class="vplot"><p class="muted">no iteration history in these jobs</p></div></div>
    </div>`;
  $('#cmpdone').onclick = () => { cmpSel.clear(); renderList(); if (js[0]) showJob(js[0].name); };
  document.querySelectorAll('.cmpt a[data-n]').forEach(a => a.onclick = ev => { ev.preventDefault(); showJob(a.dataset.n); });
  const P = await CelerisPlots.plotly(), T = THEME();
  // FSC: each job's data/jNNN_fsc.json, its main curve
  const fsc = await Promise.all(js.map(async j => {
    const f = (j.files || []).find(x => /^j\d+_fsc\.json$/.test(x.path.split('/').pop()) && /\/data\//.test(x.path));
    if (!f) return null;
    try { const d = await (await fetch(file(f.path))).json(); const cv = d.curves || {}; const r = headlineA(d.resolution_a, j.summary); return {x: d.spatial_frequency_inv_a, y: cv[d.main_curve] || cv.corrected, r, bound: atNyquist(j.summary, r)}; } catch (e) { return null; }
  }));
  if (fsc.some(Boolean)) {
    const xmax = Math.max(...fsc.filter(Boolean).flatMap(d => d.x.filter(v => v != null)));
    const ticks = [30, 15, 10, 7, 5, 4, 3.5, 3, 2.5, 2].filter(v => 1 / v <= xmax * 1.001);
    const tr = fsc.map((d, i) => d && {type: 'scatter', mode: 'lines', name: `${js[i].name.slice(0, 3)}${d.r ? ' · ' + (d.bound ? '≤ ' : '') + fixA(d.r) + ' Å' : ''}`, x: d.x, y: d.y,
      line: {color: C[i], width: 1.8, dash: CMP_DASH[i % CMP_DASH.length]}, hovertemplate: `${js[i].name.slice(0, 3)}: %{y:.3f}<extra></extra>`}).filter(Boolean);
    $('#cmpfsc').innerHTML = '';
    P.react($('#cmpfsc'), tr, plotLayout(T, '', {height: 300, margin: {l: 40, r: 10, t: 10, b: 38},
      legend: {x: 0.98, xanchor: 'right', y: 0.98, bgcolor: 'rgba(0,0,0,0)', font: {size: 11}},
      xaxis: {range: [0, xmax], tickvals: ticks.map(v => 1 / v), ticktext: ticks.map(String), title: {text: 'resolution (Å)', standoff: 4}},
      yaxis: {range: [-0.05, 1.03], tickvals: [0, 0.143, 0.5, 1], ticktext: ['0', '.143', '.5', '1']},
      shapes: [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.143, y1: 0.143, line: {color: T.axis, width: 1, dash: 'dash'}}]}),
      {displaylogo: false, responsive: true, displayModeBar: false});
  }
  // resolution per iteration from each job's history (the first model's resolution)
  const its = js.map(j => (Array.isArray((j.summary || {}).history) ? j.summary.history : []).map(h => [h.it, Array.isArray(h.res) ? h.res[0] : h.res, h.seconds]).filter(([, r]) => typeof r === 'number'));
  if (its.some(a => a.length)) {
    const tr = its.map((a, i) => a.length && {type: 'scatter', mode: 'lines+markers', name: js[i].name.slice(0, 3), x: a.map(v => v[0]), y: a.map(v => v[1]),
      customdata: a.map(v => v[2] == null ? '' : Math.round(v[2]) + ' s'), line: {color: C[i], width: 1.8, dash: CMP_DASH[i % CMP_DASH.length]}, marker: {size: 5, symbol: CMP_SYM[i % CMP_SYM.length]},
      hovertemplate: `${js[i].name.slice(0, 3)} it %{x}: %{y:.2f} Å · %{customdata}<extra></extra>`}).filter(Boolean);
    $('#cmpit').innerHTML = '';
    P.react($('#cmpit'), tr, plotLayout(T, '', {height: 300, margin: {l: 44, r: 10, t: 10, b: 38},
      legend: {x: 0.98, xanchor: 'right', y: 0.98, bgcolor: 'rgba(0,0,0,0)', font: {size: 11}},
      xaxis: {title: {text: 'iteration', standoff: 4}, dtick: 1}, yaxis: {title: {text: 'resolution (Å)', standoff: 4}}}),
      {displaylogo: false, responsive: true, displayModeBar: false});
  }
}
// the jobs as a flowchart: one row per job (newest on top), each job a node on its own lane, a line from every input
// up to the jobs made from it (a straight lane where a job feeds the next one)
function flowRail(rows, row) {
  const at = new Map(rows.map((j, r) => [j.name, r]));
  const kids = new Map(rows.map(j => [j.name, []]));
  rows.forEach(j => (j.inputs || []).forEach(p => { if (kids.has(p)) kids.get(p).push(j.name); }));
  const span = j => [Math.min(at.get(j.name), ...kids.get(j.name).map(k => at.get(k))), at.get(j.name)];
  const lane = new Map(), ends = [];                          // ends[l] = [last row used, its job]
  [...rows].sort((a, b) => span(a)[0] - span(b)[0] || at.get(a.name) - at.get(b.name)).forEach(j => {
    const [s, e] = span(j);
    let l = ends.findIndex(([end, who]) => end < s || (end === s && kids.get(j.name).includes(who)));   // touching: my newest child, straight on
    if (l < 0) { l = ends.length; ends.push(null); }
    ends[l] = [e, j.name]; lane.set(j.name, l);
  });
  // lanes 13 px apart; a deep flow widens the rail (applyRail, up to 45 % of the window) and, past that, packs the
  // lanes closer (down to 6 px) so each row keeps FLOW_NAME px for its job
  const x0 = 14, nl = Math.max(1, ends.length), room = (railUser ? Math.min(railMax(), Math.max(200, railUser)) : railMax()) - FLOW_NAME - x0 - 4;
  const H = 46, W = Math.max(6, Math.min(13, Math.floor(room / nl))), gut = x0 + nl * W + 4;
  flowNeed = gut + FLOW_NAME;
  const X = l => x0 + l * W, Y = r => r * H + H / 2;
  let paths = '';
  rows.forEach(j => (j.inputs || []).forEach(p => {
    if (!at.has(p)) return;
    const xp = X(lane.get(p)), yp = Y(at.get(p)), xc = X(lane.get(j.name)), yc = Y(at.get(j.name));
    const cl = ['queued', 'waiting'].includes(j.status) ? ' class="plan"' : '';
    paths += xp === xc ? `<path${cl} d="M${xp} ${yp}V${yc}"/>` : `<path${cl} d="M${xp} ${yp}V${yc + 12}Q${xp} ${yc} ${xc + (xp > xc ? 6 : -6)} ${yc}H${xc}"/>`;
  }));
  const nodes = rows.map(j => `<circle class="k-${kindOf(j.type)} ${esc(j.status)}" cx="${X(lane.get(j.name))}" cy="${Y(at.get(j.name))}" r="4.5"/>`).join('');
  return `<div class="flowr" style="--gut:${gut}px"><svg class="flowsvg" width="${gut}" height="${rows.length * H}" aria-hidden="true"><g class="edges">${paths}</g>${nodes}</svg>
    ${rows.map(row).join('')}</div>`;
}
// the rail's width: the default (layout.css --rail-w), the width dragged to (kept), in Flow view at least what the lanes
// and the names need; folded away entirely (kept too). The grip on its edge: drag, arrow keys, Enter folds / unfolds.
const FLOW_NAME = 330;                       // px a flow row needs: glyph, type and number, key text
let flowNeed = 0, railUser = 0, railOff = false;
try { railUser = +localStorage.getItem('celeris-rail-w') || 0; railOff = localStorage.getItem('celeris-rail-off') === '1'; } catch (e) {}
function railMax() { return Math.max(320, Math.round(window.innerWidth * 0.45)); }
function railDefault() { const vw = window.innerWidth; return railView === 'flow' ? Math.min(380, Math.max(300, 0.24 * vw)) : Math.min(318, Math.max(248, 0.19 * vw)); }
function applyRail(need = 0) {
  const w = $('.wrap'); if (!w) return;
  const was = w.style.getPropertyValue('--rail-now') + (w.classList.contains('railoff') ? 'off' : '');
  w.classList.toggle('railoff', railOff);
  let px = railUser ? Math.min(railMax(), Math.max(200, railUser)) : 0;     // the width dragged to wins
  if (need && !px) px = Math.min(railMax(), Math.max(railDefault(), need));
  if (px) w.style.setProperty('--rail-now', Math.round(px) + 'px'); else w.style.removeProperty('--rail-now');
  const g = $('#railgrip');
  if (g) { g.setAttribute('aria-valuenow', Math.round(px || railDefault())); g.setAttribute('aria-valuemax', railMax()); g.title = railOff ? 'show the job list (Enter)' : 'drag to resize the job list · arrow keys · Enter or double-click folds it away'; }
  if (was !== w.style.getPropertyValue('--rail-now') + (railOff ? 'off' : '')) {      // the page's width changed: figures refit
    clearTimeout(applyRail.t); applyRail.t = setTimeout(() => window.dispatchEvent(new Event('resize')), 60);
  }
}
function railFold(off) { railOff = off; try { localStorage.setItem('celeris-rail-off', off ? '1' : '0'); } catch (e) {} applyRail(railView === 'flow' ? flowNeed : 0); }
(function railGrip() {
  const g = $('#railgrip'); if (!g) return;
  const save = () => { try { if (railUser) localStorage.setItem('celeris-rail-w', railUser); else localStorage.removeItem('celeris-rail-w'); } catch (e) {} };
  const set = px => { railUser = Math.max(200, Math.min(railMax(), px)); if (railView === 'flow') renderList(); else applyRail(); };
  g.addEventListener('pointerdown', e => {
    if (railOff || e.button !== 0 || e.target.closest('button')) return;
    e.preventDefault(); g.setPointerCapture(e.pointerId); g.classList.add('drag');
    const left = $('.wrap').getBoundingClientRect().left;
    const move = ev => set(ev.clientX - left);
    const up = () => { g.classList.remove('drag'); renderList(); g.removeEventListener('pointermove', move); g.removeEventListener('pointerup', up); g.removeEventListener('pointercancel', up); save(); };
    g.addEventListener('pointermove', move); g.addEventListener('pointerup', up); g.addEventListener('pointercancel', up);
  });
  g.addEventListener('dblclick', e => { if (!e.target.closest('button')) railFold(!railOff); });
  g.addEventListener('keydown', e => {
    const now = parseFloat($('.wrap').style.getPropertyValue('--rail-now')) || railDefault();
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); railFold(!railOff); }
    else if (!railOff && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) { e.preventDefault(); set(now + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 64 : 16)); save(); }
    else if (!railOff && e.key === 'Home') { e.preventDefault(); railUser = 0; save(); renderList(); }
  });
  const cm = $('#cmpmode');
  if (cm) cm.onclick = () => { cmpMode = !cmpMode; if (!cmpMode) cmpSel.clear(); else if (current) cmpSel.add(current); renderList(); };
  const fold = $('#railfold'), open = $('#railopen');
  if (fold) fold.onclick = () => railFold(true);
  if (open) open.onclick = () => railFold(false);
  window.addEventListener('resize', () => { clearTimeout(railGrip.t); railGrip.t = setTimeout(() => { if (railView === 'flow') renderList(); else applyRail(); }, 150); });
})();
// under 900 px of window the job list is folded away (layout.css): the top bar's Jobs - or a swipe from the window's left
// edge - opens it over the page; a job chosen in it, Esc, a tap beside it or a swipe back to the left closes it. Kept
// (localStorage celeris-rail-narrow); wider windows ignore it (the rail is a column there, folded by railFold)
const narrowMQ = window.matchMedia ? window.matchMedia('(max-width: 900px)') : null;
const isNarrow = () => !!(narrowMQ && narrowMQ.matches);
let railShown = false;
try { railShown = localStorage.getItem('celeris-rail-narrow') === '1'; } catch (e) {}
function railNarrow(open = !railShown, keep = true) {
  railShown = !!open;
  if (keep) { try { localStorage.setItem('celeris-rail-narrow', railShown ? '1' : '0'); } catch (e) {} }
  const w = $('.wrap'); if (w) w.classList.toggle('railshow', railShown);
  const t = $('#railtog'); if (t) t.setAttribute('aria-expanded', String(railShown && isNarrow()));
}
(function narrowRail() {
  railNarrow(railShown, false);
  const t = $('#railtog'), rail = $('#rail'), scrim = $('#railscrim');
  if (t) t.onclick = () => railNarrow();
  if (scrim) scrim.onclick = () => railNarrow(false);
  if (narrowMQ) (narrowMQ.addEventListener ? narrowMQ.addEventListener('change', () => railNarrow(railShown, false)) : narrowMQ.addListener(() => railNarrow(railShown, false)));
  if (rail) rail.addEventListener('click', e => {        // a job chosen: the page it opens takes the window
    if (!isNarrow() || !railShown) return;
    if (e.target.closest('.ask') || (e.target.closest('.job, .q .who') && !e.target.closest('button, input, select, summary, a'))) railNarrow(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !isNarrow() || !railShown || document.querySelector('details.menu[open], dialog[open]')) return;
    railNarrow(false); if (t) t.focus();
  });
  let x0 = null, y0 = 0;                                // a swipe: from the left edge to open, leftwards on the list to close
  document.addEventListener('touchstart', e => {
    const p = e.touches[0]; x0 = null;
    if (!isNarrow() || e.touches.length !== 1) return;
    if ((!railShown && p.clientX < 24) || (railShown && rail && rail.contains(e.target))) { x0 = p.clientX; y0 = p.clientY; }
  }, {passive: true});
  document.addEventListener('touchend', e => {
    if (x0 == null) return;
    const p = e.changedTouches[0], dx = p.clientX - x0, dy = Math.abs(p.clientY - y0); x0 = null;
    if (dy > 50 || Math.abs(dx) < 60) return;
    if (!railShown && dx > 0) railNarrow(true); else if (railShown && dx < 0) railNarrow(false);
  }, {passive: true});
})();
$('#q').oninput = renderList;
if ($('#skipmain')) $('#skipmain').onclick = e => { e.preventDefault(); const m = $('#main'); m.focus({preventScroll: true}); };
document.querySelectorAll('#rv button').forEach(b => b.onclick = () => { railView = b.dataset.v; try { localStorage.setItem('celeris-rail', railView); } catch (e) {} renderList(); });

// ------------------------------------------------------------------ a job
// 2D class tiles: the width the user chose last (84 px: ~11 a row)
function gcell() { try { return +localStorage.getItem('celeris-gcell') || 84; } catch (e) { return 84; } }
// a map job's resolution: the corrected masked FSC 0.143 where the job has it (resolution_a of InitialModel / Refine3D is
// the last iteration's band-limited FSC), the same number in the job list, the job page and Compare
function resolution(s) { return s.resolution_solvent_mask_a ?? s.resolution_a; }
// a resolution at d decimals, rounded on its decimal digits: fsc.json keeps 1.845 (3 decimals) of the 1.8451 the summary
// rounds to 1.85, and toFixed read the float 1.84499... as 1.84 - one map showed 1.85 as its key number and 1.84 on its
// FSC card and in Compare (both the RELION shell rule; resolution_interp_a, the interpolated crossing, is 1.844)
function fixA(v, d = 2) { const x = Number(Math.round(Number(`${+v}e${d}`)) + `e-${d}`); return (isFinite(x) ? x : +v).toFixed(d); }
// within 1.1 x Nyquist (abinitio.nyquist_note's rule, 2.2 x the pixel; resolution_at_nyquist where the job wrote it): the
// FSC is cut off by the pixel size and the number is a bound, shown as "≤ X Å (Nyquist-limited)"
// an fsc.json's resolution_a (3 decimals) as the number the job's key number shows: the summary's own where it is the
// same crossing (within 0.006 Å), else rounded to 2 decimals by fixA - one figure on the card, in Compare and in the strip
function headlineA(r, s) {
  if (typeof r !== 'number') return r;
  const k = s ? resolution(s) : undefined;
  return typeof k === 'number' && Math.abs(k - r) < 0.006 ? k : +fixA(r);
}
function atNyquist(s, r = resolution(s || {})) {
  if (!s) return false;
  const a = +s.apix;
  return !!s.resolution_at_nyquist || (+r > 0 && a > 0 && +r <= 2.2 * a + 1e-6);
}
// job types that reconstruct no map of their own: a resolution in their summary is their source's (Subtract keeps the
// consensus map's, for its mask and box), never their key number
const NO_OWN_RESOLUTION = ['Subtract', 'SymExpand'];   // (e2e.NO_OWN_RESOLUTION)

// the key numbers as [value, unit, caption, tooltip]
// a model report's clash number [value, kind] (modelgeom.clash_number): 'all-atom' = MolProbity's clashscore (clash_kind,
// or the clashscore key of older reports), 'heavy' = heavy-atom contacts per 1000 heavy atoms
function clashOf(S) {
  S = S || {}; const n = v => typeof v === 'number' && isFinite(v);
  if (S.clash_kind === 'all-atom' && n(S.clash_score)) return [S.clash_score, 'all-atom'];
  if (n(S.clashscore)) return [S.clashscore, 'all-atom'];
  return n(S.clash_score) ? [S.clash_score, 'heavy'] : [null, null];
}
// the summary keys a function reads (a Proxy), for keyOf: which key a strip cell shows
function tracked(s) {
  const rd = [];
  return [new Proxy(s, {get: (t, k) => { if (typeof k === 'string') rd.push(k); return t[k]; }}), rd];
}
function keyOf(s, read, raw) {
  // the summary key whose value a strip cell shows as it is: the one key read for the cell whose value is that very
  // value (a number or a text, not a formatted string). A value worked out or formatted has no key - such a cell
  // claims nothing (no guessing from the digits shown)
  // Two keys read with that very value (a resolution and its interpolated crossing both 3.2): which one is shown is
  // not known, so neither is claimed (a row shown twice is a nuisance, a row hidden loses information)
  if (typeof raw !== 'number' && (typeof raw !== 'string' || raw === '')) return null;
  const ks = [...new Set(read.filter(k => s[k] === raw))];
  return ks.length === 1 ? ks[0] : null;
}
function numbers(j) {
  const [s, rd] = tracked(j.summary || {}), sh = typeof s.sharpened === 'object' && s.sharpened ? s.sharpened : {};
  const out = [];
  const add = (v, unit, cap, title, raw) => {        // raw: the summary values a formatted cell shows (else v itself)
    const read = rd.splice(0), ks = (raw || [v]).map(r => keyOf(j.summary || {}, read, r)), keys = ks.every(Boolean) ? ks : [];
    if (v !== undefined && v !== null && v !== '' && typeof v !== 'object') out.push([v, unit, cap, title || '', keys]); };
  if (j.type === 'DownloadEMPIAR') {               // empiar.py's summary (the page draws the progress itself)
    const d = s.download || {};
    add(s.entry, '', 'entry');
    if (s.files != null) { add(s.files, '', 'files'); add(s.n_movies, '', 'movies'); add(s.bytes != null ? +(s.bytes / 1e9).toFixed(2) : null, 'GB', 'downloaded'); add(s.speed_mb_s, 'MB/s', 'on average'); }
    else if (d.state === 'running') { add(d.files_done, '', `of ${d.files_total || '?'} files`); add(d.speed_mb_s, 'MB/s', 'now'); }
    return out;
  }
  if (j.type === 'BestMicrographs' && typeof s.good_particles === 'number') {
    add(s.set_micrographs, '', `in the set (of ${(s.micrographs || 0).toLocaleString()})`);
    add(typeof s.set_measured_a === 'number' ? s.set_measured_a.toFixed(2) : typeof s.set_predicted_a === 'number' ? s.set_predicted_a.toFixed(2) : undefined, 'Å',
        typeof s.set_measured_a === 'number' ? 'the set, measured' : 'the set, predicted');
    add(s.good_particles, '', 'good particles');
    add(s.mics_80, '', `mics with 80 % (${s.mics_80_pct} %)`);
    add(s.micrographs_without_good, '', 'mics with none good');
    if (s.purge) add(((s.purge.bytes || 0) / 1e9).toFixed(1), 'GB', `purge: ${(s.purge.micrographs || 0).toLocaleString()} mics`);
    if (s.features) add(s.features.verdict === 'none' ? 'none' : s.features.verdict, '', 'features predict');
    return out;
  }
  if (j.type === 'ExportParticles') {
    add(s.particles, '', 'particles');
    add(s.box, 'px', `box, ${s.apix} Å/px`);
    add(s.poses === 'none' ? 'none' : s.poses, '', 'poses');
    add(s.optics_groups, '', 'optics groups');
    if (s.validation && VALWORD[s.validation.status]) add(VALSHORT[s.validation.status], '', `half sets, poses of ${(s.validation.job || '').slice(0, 3)}`);
    return out;
  }
  if (j.type === 'RefineModel' && s.input && typeof s.input === 'object') {    // input → refined (modelrefine.improvement_line)
    const io = (k, d, cap, u = '') => { const a = s.input[k], b = s[k]; if (typeof a === 'number' && typeof b === 'number') add(`${a.toFixed(d)} → ${b.toFixed(d)}`, u, cap); };
    // (the arrow says input → refined; said once in the first caption, the others' fit their cells)
    io('q_mean', 2, 'Q-score, input → refined'); io('cc_mask', 2, 'CC_mask');
    // one clash number, the same kind on both sides (modelgeom.clash_number): MolProbity's all-atom clashscore where both
    // reports have it - the number the page's Clashscore card shows - else heavy-atom contacts, named as such
    const [ca, ka] = clashOf(s.input), [cb, kb] = clashOf(s);
    if (ka && ka === kb) add(`${ca.toFixed(1)} → ${cb.toFixed(1)}`, '', ka === 'all-atom' ? 'clashscore' : 'heavy-atom contacts',
      ka === 'all-atom' ? 'MolProbity\'s all-atom clashscore: hydrogens placed, atom pairs overlapping by 0.4 Å or more, per 1000 atoms'
        : 'heavy-atom pairs overlapping by 0.4 Å or more, per 1000 heavy atoms: no hydrogens placed, so not a clashscore');
    io('rama_outliers_pct', 1, 'Ramachandran outliers', '%'); io('bond_rmsd', 3, 'bonds rmsd', 'Å');
  }
  if (j.type === 'MaskCreate') {                   // the mask itself; its FSC numbers are the source's halves in it
    add(typeof s.volume_a3 === 'number' ? (s.volume_a3 / 1e6).toFixed(2) : undefined, 'M Å³', 'mask volume', '', [s.volume_a3]);
    add(typeof s.box_share === 'number' ? (100 * s.box_share).toFixed(1) : undefined, '%', 'of the box', '', [s.box_share]);
    add(typeof s.pieces === 'number' && typeof s.pieces_kept === 'number' ? `${s.pieces_kept} of ${s.pieces}` : undefined, '', 'pieces kept', '', [s.pieces_kept, s.pieces]);
    add(s.lowpass_a, 'Å', 'low-pass before the threshold');
    add(s.resolution_corrected_a, 'Å', 'FSC 0.143 of its map in this mask');
    add(s.resolution_unmasked_a, 'Å', 'that map unmasked');
    return out;
  }
  if (j.type === 'DensityModify' && typeof s.resolution_input_a === 'number' && typeof s.resolution_a === 'number') {
    // both numbers in THIS job's mask (its own auto mask or the one given): the input's halves measure 1.88 Å here
    // where their refinement, in its own mask, reported 1.85 Å - said in the caption and the tooltip, with the source's
    const dm = s.density_modification || {}, src = dm.source_job != null ? jobs.find(x => x.id === +dm.source_job) : null;
    const srcR = src && typeof resolution(src.summary || {}) === 'number' ? resolution(src.summary) : null;
    const bound = atNyquist(s, s.resolution_a);
    add(`${fixA(s.resolution_input_a)} → ${bound ? '≤ ' : ''}${fixA(s.resolution_a)}`, 'Å',
      `input → density-modified, cross-validated, both in this job's mask${bound ? ' (Nyquist-limited)' : ''}`,
      `FSC 0.143 of the input half maps and the cross-validated FSC of the modified ones, both in this job's mask${srcR != null && Math.abs(srcR - s.resolution_input_a) >= 0.005 ? `; ${src.name.slice(0, 3)} reports ${fixA(srcR)} Å for the same half maps in its own mask` : ''}${bound ? `; ${fixA(s.resolution_a)} Å is within 1.1 × Nyquist (${(2 * s.apix).toFixed(2)} Å): a bound, not a measurement` : ''}`, [s.resolution_input_a, s.resolution_a]);
    if (srcR != null && Math.abs(srcR - s.resolution_input_a) >= 0.005) add(fixA(srcR), 'Å', `${src.name.slice(0, 3)}'s own number for its half maps (its mask)`);
    add(s.resolution_modified_halves_a, 'Å', 'modified halves (optimistic)',
      'the two modified halves against each other: the same prior acts on both, so this overstates the quality');   // (the Numbers row's tooltip: that row is left out beside this cell)
    if (typeof s.map_lowpass_a === 'number' && s.map_lowpass_a > s.resolution_a + 0.005)
      add(fixA(s.map_lowpass_a), 'Å', 'map.mrc low-passed at',
        'the delivered map holds no Fourier terms past this (the input\'s resolution, final_filter match_input); the cross-validated number is that of the modified half maps, whose band map_unsharpened.mrc keeps');
    add(typeof s.b_factor === 'number' ? s.b_factor : undefined, 'Å²', 'B-factor');
    return out;
  }
  if (j.type === 'MapScore' && typeof s.kept === 'number') {     // the selection it proposes, not just the count scored
    add(`${s.kept.toLocaleString()} / ${(s.particles || 0).toLocaleString()}`, '', `particles above the threshold (${Math.round(100 * (s.kept_share || 0))} %)`);
    add(typeof s.real_share === 'number' ? Math.round(100 * s.real_share) : undefined, '%', 'estimated real particles');
    add(typeof s.keep_fpr === 'number' ? Math.round(100 * s.keep_fpr) : undefined, '%', 'of the controls pass');
    add(typeof s.z_median === 'number' ? s.z_median.toFixed(2) : undefined, '', 'median z');
    return out;
  }
  if (j.type === 'RebalanceViews' && typeof s.kept === 'number') {
    if (s.particles > 0) add(`${s.kept.toLocaleString()} / ${s.particles.toLocaleString()}`, '', `particles kept (${Math.round(100 * (s.kept_share ?? s.kept / s.particles))} %)`);
    else add(s.kept.toLocaleString(), '', 'particles kept');      // (a summary without the input's count: no "of 0")
    if (typeof s.scf_before === 'number' && typeof s.scf_after === 'number') add(`${s.scf_before.toFixed(2)} → ${s.scf_after.toFixed(2)}`, '', 'SCF, before → after');
    if (typeof s.bin_max_before === 'number') add(`${s.bin_max_before} → ${s.bin_max_after}`, '', 'fullest view bin');
    add(s.sym, '', 'symmetry');
    return out;
  }
  if (j.type === 'Interfaces' && typeof s.interfaces === 'number') {
    add(s.polymer_interfaces, '', `chain interfaces (${s.interfaces} in all)`);
    add(typeof s.largest_area_a2 === 'number' ? Math.round(s.largest_area_a2).toLocaleString() : undefined, 'Å²', `largest, ${s.largest || ''}`);
    add(s.largest_dg, 'kcal/mol', 'its ΔG estimate');
    add(s.hbonds, '', 'hydrogen bonds'); add(s.salt_bridges, '', 'salt bridges');
    return out;
  }
  if (j.type === 'UnexplainedDensity' && typeof s.blobs === 'number') {
    add(s.blobs, '', 'unexplained blobs');
    // (half maps tested: the summary's untested count, else - jobs written before it - the stats' half-map scales)
    const tested = s.untested != null ? !(s.untested && !s.reproducible) : !!(s.stats && (s.stats.half_test ?? s.stats.half_scale_bands));
    if (!tested) add(s.untested ?? s.reproducible, '', 'not tested: no half maps');
    else add(s.reproducible, '', 'in both half maps');
    add(s.flagged, '', 'flagged');
    add(s.resolution_a, 'Å', 'map resolution');
    return out;
  }
  if (j.type === 'Denoise' && s.heldout && typeof s.heldout === 'object') {   // its held-out check, not its input's CTF numbers
    const h = s.heldout;
    add(s.denoised, '', 'denoised');
    add(typeof h.gain_db === 'number' ? h.gain_db.toFixed(1) : undefined, 'dB', 'held-out gain');
    if (h.frc_mid && typeof h.frc_mid.raw === 'number') add(`${h.frc_mid.raw.toFixed(2)} → ${h.frc_mid.denoised.toFixed(2)}`, '', `FRC ${(h.bands && h.bands.mid || []).join('–')} Å, raw → denoised`);
    add(s.seconds_per_item, 's', 'each');
    return out;
  }
  if (j.type === 'Curate' && s.mode === 'panel') {   // (judged when asked: its numbers when made are not now's)
    add(s.follows, '', 'follows this job\'s micrograph panel');
    return out;
  }
  if (j.type === 'Curate' && typeof s.accepted === 'number') {
    add(`${s.accepted.toLocaleString()} / ${(s.micrographs ?? s.accepted + (s.rejected || 0)).toLocaleString()}`, '', 'micrographs kept');
    add(s.rejected, '', 'rejected');
    return out;
  }
  if (j.type === 'Sieve' && typeof s.particles_in === 'number') {   // the kept particles' map against all of them
    // the kept set beside all particles by ONE rule (sieve.key): the headline is the shell rule's number and
    // all_resolution_a the interpolated crossing, so the full set's shell-rule number where the job wrote it, else both
    // interpolated and said so
    // both from the rounds' table at one precision (the headline is rounded once more: 2.9254 read 2.93 beside 2.92)
    const num = v => typeof v === 'number' ? v.toFixed(2) : undefined;
    const rk = (s.rounds || []).find(r => r.round === s.chosen_round) || {};
    if (typeof s.all_resolution_shell_a === 'number' && typeof rk.resolution_shell_a === 'number') {
      add(num(rk.resolution_shell_a), 'Å', 'resolution, kept particles');
      add(num(s.all_resolution_shell_a), 'Å', 'all particles (same mask)');
    } else if (typeof s.all_resolution_a === 'number' && typeof s.kept_resolution_interp_a === 'number') {
      add(num(s.kept_resolution_interp_a), 'Å', 'resolution, kept particles (interpolated)');
      add(num(s.all_resolution_a), 'Å', 'all particles (same mask, interpolated)');
    } else {
      add(resolution(s), 'Å', 'resolution, kept particles');
    }
    add(`${(s.particles ?? 0).toLocaleString()} / ${s.particles_in.toLocaleString()}`, '', `particles kept (${Math.round(100 * (s.kept_share ?? (s.particles || 0) / s.particles_in))} %)`);
    add(s.chosen_round, '', `round chosen (${s.choose || 'best'})`);
    add(sh.resolution_a, 'Å', 'sharpened');
    add(s.sym, '', 'symmetry');
    return out;
  }
  if (['FitModel', 'RefineModel', 'ModelValidate', 'ModelFromSequence', 'Structor'].includes(j.type) && (typeof s.cc_mask === 'number' || typeof s.q_mean === 'number')) {
    // a model in a map: the fit leads (its resolution_a is the map's, given or read, not an FSC of this job)
    const f2 = (v, d) => typeof v === 'number' ? v.toFixed(d) : undefined;
    if (j.type === 'FitModel') add(f2(s.cc, 3), '', 'fit correlation');
    if (!out.length || j.type === 'FitModel') { add(f2(s.cc_mask, 3), '', 'CC_mask'); add(f2(s.q_mean, 2), '', 'Q-score, mean'); }
    // the masked map-model FSC (the page's card): the unmasked one runs over the whole box, and a map with density the
    // model does not explain falls below 0.5 at its first shell - its "resolution" is then the box (e.g. 496 Å)
    const mmM = s['map_model_masked_0.5_a'], mmU = s['map_model_0.5_a'], boxA = +s.box * +s.apix;
    if (typeof mmM === 'number') add(mmM, 'Å', 'map-model FSC 0.5, masked', 'FSC between the map and the map calculated from the model, in a mask around the model');
    else if (typeof mmU === 'number' && !(boxA > 0 && mmU >= 0.99 * boxA)) add(mmU, 'Å', 'map-model FSC 0.5');
    if (j.type === 'FitModel') {
      add(s.copies > 1 ? s.copies : undefined, '', 'copies placed');
      add(s.confidence, '', 'placement');
      if (s.hand_flipped) add('mirrored', '', 'map hand: flip the map');
    }
    if (!(j.type === 'RefineModel' && s.input && typeof s.input === 'object')) add(f2(s.rama_outliers_pct, 2), '%', 'Ramachandran outliers');
    if (!(j.type === 'RefineModel' && out.length >= 6)) add(s.resolution_a, 'Å', s.resolution_source === 'given' ? 'map resolution (given)' : 'map resolution');
    return out;
  }
  if (j.type === 'ModelMap') {                     // a map computed from a model: its resolution is the one asked for, no FSC
    add(s.resolution_a, 'Å', 'resolution (low-pass)');
    add(typeof s.atoms === 'number' ? s.atoms : undefined, '', `atoms${s.chains ? `, ${s.chains} chains` : ''}`);
  } else if (!NO_OWN_RESOLUTION.includes(j.type)) {
    const r0 = resolution(s), cap = s.resolution_not_a_test ? `FSC 0.143, ${s.resolution_not_a_test}` : 'resolution, FSC 0.143';
    // a bound within 1.1 x Nyquist says so in the key number itself (the FSC card says why)
    if (typeof r0 === 'number' && atNyquist(s, r0)) add(`≤ ${fixA(r0)}`, 'Å', `${cap} (Nyquist-limited)`,
      `${fixA(r0)} Å is within 1.1 × Nyquist (${(2 * s.apix).toFixed(2)} Å at ${(+s.apix).toFixed(3)} Å/px): a bound set by the pixel size, not a measurement`);
    else add(r0, 'Å', cap, typeof s.resolution_interp_a === 'number' ? `RELION's shell rule; interpolated crossing ${s.resolution_interp_a.toFixed(3)} Å` : '');
  }
  const hel =s.helical && typeof s.helical === 'object' && typeof s.helical.rise_a === 'number' ? s.helical : null;
  if (hel) {                                       // a helical refinement: its refined screw beside the resolution
    add(hel.rise_a.toFixed(4), 'Å', 'rise per subunit');
    if (typeof hel.twist_deg === 'number') add(hel.twist_deg.toFixed(3), '°', `twist (${hel.twist_deg > 0 ? 'right' : 'left'}-handed)`);
  }
  add(s.resolution_unmasked_a, 'Å', 'unmasked');
  add(sh.resolution_a, 'Å', 'sharpened');
  const bf = s.b_factor ?? sh.b_factor;
  add(typeof bf === 'number' ? bf : undefined, 'Å²', 'B-factor');
  if (j.type === 'VolumeTools' && s.operation) {   // what the map operation did (first in the strip)
    out.unshift([String(s.operation).replace(/_/g, ' '), '', 'operation']);
    if (s.display_only) add('for display', '', 'modified for display: not for refinement, FSC, local resolution or validation');
    if (s.operation === 'align') {
      add(typeof s.score === 'number' ? s.score.toFixed(3) : undefined, '', `correlation after${typeof s.score_other_hand === 'number' ? (typeof s.score_hand === 'number' ? ` (hands at the search level: this ${s.score_hand.toFixed(2)}, other ${s.score_other_hand.toFixed(2)})` : ` (other hand ${s.score_other_hand.toFixed(2)})`) : ''}`, '', [s.score]);
      add(typeof s.rotation_deg === 'number' ? s.rotation_deg.toFixed(1) : undefined, '°', s.hand_flipped ? 'rotation, hand flipped' : 'rotation', '', [s.rotation_deg]);
      add(s.fsc_0143_a, 'Å', 'FSC 0.143 vs the reference');
    }
  }
  if (j.type === 'ImportMap') {
    add(s.source && !/[\\/]/.test(String(s.source)) ? s.source : undefined, '', 'source');
    add(s.box ? `${s.box} px` : undefined, '', s.apix ? `box at ${(+s.apix).toFixed(3)} Å/px` : 'box');
    add(s.half_maps ? 'yes' : 'no', '', 'half maps');
  }
  if (j.type === 'FilamentPick' && typeof s.filaments === 'number') {      // filaments by hand: filaments, segments, how far through
    add(s.filaments, '', `filaments${s.drawn_filaments != null && s.drawn_filaments !== s.filaments ? ` (${s.drawn_filaments} drawn)` : ''}`);
    add(s.segments ?? s.picks, '', `segments${s.filament_step_a ? `, ${Math.round(s.filament_step_a)} Å apart` : ''}`);
    if (typeof s.seen === 'number') add(`${s.seen} / ${s.micrographs}`, '', 'micrographs gone through');
    if (s.rejected_micrographs) add(s.rejected_micrographs, '', 'micrographs rejected');
    add(s.filament_width_a, 'Å', 'filament width');
  } else if (leftOutSel(j)) {      // this job's particles are the rejected ones
    add(s.particles, '', 'particles in this job (left out)'); add(s.rejected, '', 'particles selected (not in this job)');
  } else
  add(s.particles_used ?? s.particles ?? s.picks, '', s.particles_used ? 'particles used' : s.particles ? 'particles' : 'picks');
  if (j.type === 'MicrographSubset') add(s.set_micrographs, '', `micrographs in the set${typeof s.micrographs === 'number' ? ` (of ${s.micrographs.toLocaleString()})` : ''}`);
  else if (j.type !== 'FilamentPick') add(s.micrographs ?? s.movies, '', s.micrographs ? 'micrographs' : 'movies');
  add(s.classes && typeof s.classes !== 'object' ? s.classes : undefined, '', (j.type === 'StatePathway' ? 'state' : 'class') + (s.classes === 1 ? '' : (j.type === 'StatePathway' ? 's' : 'es')));
  if (typeof s.best_resolution_a === 'number' && s.classes > 1 && !out.some(o => o[1] === 'Å')) add(s.best_resolution_a.toFixed(2), 'Å', 'best class, FSC 0.143');
  if (s.reproducibility && s.reproducibility.not_a_test)      // classes assigned before the split: agreement by construction
    add('not a test', '', 'class reproducibility (classes assigned before the half-set split)');
  else if (s.reproducibility && s.reproducibility.role === 'diagnostic') {  // focused HeteroRefine: a diagnostic only
    const [v_, c_] = diagnosticSplit(s);
    add(v_, '', c_);
  }
  else if (s.reproducibility && s.reproducibility.not_assessed)   // relax_sym: classes can sit in different symmetry frames
    add('not assessed', '', 'class reproducibility (relax_sym: classes can sit in different symmetry frames)');
  else if (s.reproducibility && s.reproducibility.one_difference && Array.isArray(s.reproducibility.pairs) && s.reproducibility.pairs[0] && typeof s.reproducibility.pairs[0].r === 'number') {
    // two classes: their differences from the mean are one map - one measurement, not "2 of 2" (Class3D stores its
    // graded reading; HeteroRefine's reads r >= 0.3, class3d.REPRO_MIN)
    const p0 = s.reproducibility.pairs[0], v0 = p0.verdict || (p0.r >= 0.3 ? 'reproduced' : 'not reproduced');
    add(({reproduced: 'reproduced', weak: 'weak', 'null-like': 'like the null'})[v0] || v0, '', 'class difference, by the half sets');
  }
  else if (s.reproducibility && typeof s.reproducibility.reproduced === 'number' && Array.isArray(s.reproducibility.pairs))
    add(`${s.reproducibility.reproduced} of ${s.reproducibility.pairs.length}${s.reproducibility.weak ? ` (${s.reproducibility.weak} weak)` : ''}`, '', 'classes reproduced by the half sets');
  if (j.type === 'Select' && !leftOutSel(j) && typeof s.rejected === 'number') add(s.rejected, '', 'particles left out (not in this job)');
  if (j.type === 'Class2D') add(s.max_res_a, 'Å', 'finest resolution used');
  add(s.sym && j.type !== 'Modes3D' ? s.sym : undefined, '', 'symmetry');
  if (j.type === 'Modes3D' && Array.isArray(s.modes)) {
    // (half_check off: the summary's half_check is null and no mode was tested - not "0 of K reproduce")
    if (s.half_check) add(`${s.reproducible ?? 0} of ${s.n_modes ?? s.modes.length}`, '', 'modes reproduce in both half sets');
    else add('not checked', '', 'half sets (half_check was off: no mode was tested for reproducibility)');
    const m1 = s.modes[0];
    if (m1 && typeof m1.sd_rel_mean === 'number') add((100 * m1.sd_rel_mean).toFixed(1), '%', 'mode 1 size, % of the mean map');
    if (m1 && typeof m1.half_cc === 'number') add(m1.half_cc.toFixed(2), '', 'mode 1, half-set agreement (0.5+ reproduces)');
    add(s.filter_res_a, 'Å', 'modes low-passed to');
  }
  if (j.type === 'ImportParticles' && s.box) {
    add(`${s.box} px`, '', `box, ${Math.round(s.box_a || s.box * s.apix)} Å`);
    add(s.apix, 'Å', 'pixel size');
    if (s.images) add(s.images === 'read in place' ? 'in place' : 'copied', '', 'images');
    if (s.poses) add('yes', '', `3D poses${s.half_sets ? ', half sets' : ''}`);
  }
  if (j.type === 'Polish') {
    add(s.track_rms_a_median, 'Å', 'particle track rms, median');
    add(s.max_res_a, 'Å', 'finest resolution used');
    add(s.box && s.apix ? `${s.box} px` : undefined, '', `box, ${(+s.box_a || 0).toFixed(0)} Å`);
  }
  if (j.type === 'CtfRefine') {
    add(s.delta_median_a, 'Å', 'defocus change, median');
    add(s.per_particle_scatter_about_plane_a, 'Å', 'scatter about the plane');
    if (s.shrink && typeof s.shrink.tau_a === 'number') {
      add(s.shrink.tau_a, 'Å', 'real spread (the rest is noise)');
      if (typeof s.shrink.weight_median === 'number') add((100 * s.shrink.weight_median).toFixed(0), '%', 'own offset kept, median');
    } else if (typeof s.cc_improved_share === 'number') add((100 * s.cc_improved_share).toFixed(1), '%', 'fit better at their own searched defocus');
    add(s.beam_tilt_mrad, 'mrad', s.beam_tilt_groups === 1 ? 'beam tilt' : s.beam_tilt_groups ? `beam tilt, the most tilted of ${s.beam_tilt_groups} groups` : 'beam tilt, the most tilted group');
    add(s.mag_anisotropy_pct, '%', 'magnification anisotropy');
    add(s.optics ? (s.optics.corrected ? 'applied' : 'reported only') : undefined, '', 'optics, downstream');
  }
  if (j.type === 'AttributeGains' && (s.total || {}).top) {
    const g = s.total.top;
    add(`${g.gain >= 0 ? '+' : '−'}${Math.abs(g.gain).toFixed(3)}`, '', `mean FSC ${(s.band_a || []).join('–')} Å, all steps`);
    (s.steps || []).forEach(x => { if (x.top) add(`${x.top.gain >= 0 ? '+' : '−'}${Math.abs(x.top.gain).toFixed(3)}`, '', `${x.label}${x.top.verdict === 'within noise' ? ' (within noise)' : ''}`); });
  }
  if (j.type === 'ParticleCurve') {
    add(typeof s.b_a2 === 'number' ? `${Math.round(s.b_a2)} ± ${Math.round(s.b_se_a2 || 0)}` : undefined, 'Å²', 'B from the curve (fixed poses)');
    add(s.straightness, '', 'how straight the curve is');
    add(typeof s.full_set_resolution_a === 'number' ? s.full_set_resolution_a.toFixed(2) : undefined, 'Å', 'all particles (this mask)');
    add(s.guinier ? Math.round(s.guinier.b_a2) : undefined, 'Å²', "the map's Guinier B (another measure)");
  }
  if (j.type === 'Projections' && typeof s.projections === 'number') {
    add(s.projections, '', s.mode === 'even' ? `projections, ${s.step_deg}° apart` : 'projections');
    add(s.box && s.apix ? `${s.box} px` : undefined, '', `box, ${(+s.apix).toFixed(3)} Å/px`);
    if (s.mask_mode && s.mask_mode !== 'none') add(s.mask_mode, '', 'of the mask: what was projected');
    add(s.per_second ? Math.round(s.per_second) : undefined, '/s', 'projections per second');
  }
  if (j.type === 'HelicalIndex' && j.status === 'finished') {
    const c = s.chosen, b = (s.candidates || [])[0];
    if (c) { add((+c.rise_a).toFixed(4), 'Å', 'rise per subunit (chosen)'); add((+c.twist_deg).toFixed(3), '°', 'twist per subunit (chosen)'); add(c.sym, '', 'symmetry about the axis (chosen)'); }
    else if (b) { add((+b.rise_a).toFixed(4), 'Å', `best candidate's rise (${b.source}; not chosen)`); add('±' + Math.abs(+b.twist_deg).toFixed(3), '°', 'its twist (the hand is not in a power spectrum)'); add(b.sym, '', 'its symmetry about the axis'); }
    if (s.segments) add((s.segments.segments || 0).toLocaleString(), '', `segments · ${s.segments.lines} layer lines`);
    if (s.map) add(s.map.lines, '', `layer lines of the map's ${s.map.azimuths} side views`);
    if (typeof s.agree === 'boolean') add(s.agree ? 'yes' : 'no', '', 'segments and map agree on the best');
  }
  if (j.type === 'HelicalScan' && j.status === 'finished') {
    const c = s.chosen, b = (s.candidates || [])[0];
    if (c) { add((+c.rise_a).toFixed(4), 'Å', 'rise per subunit (chosen)'); add((+c.twist_deg).toFixed(3), '°', 'twist per subunit (chosen)'); add(c.sym, '', 'symmetry about the axis (chosen)'); }
    else if (b) { add((+b.rise_a).toFixed(3), 'Å', 'best candidate\'s rise (not chosen)'); add('±' + Math.abs(+(b.twist_in_range ?? b.twist_deg)).toFixed(2), '°', 'its twist (the hand is not seen in projections)'); add(b.sym, '', 'its symmetry about the axis'); }
    if (typeof s.ties === 'number') add(s.ties, '', 'candidates tied with the best');
    if (s.classes) add(s.classes, '', `class averages scored · ${s.lines ?? 0} layer lines`);
  }
  if (j.type === 'HelicalSymmetry' && j.status === 'finished') {
    const c = s.chosen, ms = s.map_search || {};
    const b = ((s.scan || {}).candidates || [])[0] || ((s.layer_lines || {}).candidates || [])[0];
    if (c) { add((+c.rise_a).toFixed(4), 'Å', 'rise per subunit (chosen)'); add((+c.twist_deg).toFixed(3), '°', 'twist per subunit (chosen)'); add(c.sym, '', 'symmetry about the axis (chosen)'); }
    else if (typeof s.rise_a === 'number') { add(s.rise_a.toFixed(3), 'Å', "rise per subunit (the map search's best)"); add(s.twist_deg.toFixed(3), '°', `twist per subunit (${ms.handedness || ''}-handed)`); add(s.helical_sym, '', 'symmetry about the axis'); }
    else if (b) { add((+b.rise_a).toFixed(3), 'Å', "best candidate's rise (not chosen)"); add('±' + Math.abs(+(b.twist_in_range ?? b.twist_deg)).toFixed(2), '°', 'its twist (the hand is not seen in projections)'); add(b.sym, '', 'its symmetry about the axis'); }
    add((s.routes || []).length || undefined, '', 'methods run: ' + (s.routes || []).map(r => r.replace('_', ' ')).join(', '));
    add(typeof ms.symmetry_cc === 'number' ? ms.symmetry_cc.toFixed(3) : undefined, '', 'symmetrised map vs input (cc)');
  }
  if (j.type === 'HelicalSearch' && typeof s.rise_a === 'number') {
    add(s.rise_a.toFixed(3), 'Å', 'rise per subunit');
    add(s.twist_deg.toFixed(3), '°', `twist per subunit (${s.handedness || ''}-handed)`);
    add(s.helical_sym, '', 'symmetry about the axis');
    add(typeof s.subunits_per_turn === 'number' ? s.subunits_per_turn.toFixed(2) : undefined, '', 'subunits per turn');
    add(typeof s.pitch_a === 'number' ? s.pitch_a.toFixed(1) : undefined, 'Å', 'pitch');
    add(typeof s.symmetry_cc === 'number' ? s.symmetry_cc.toFixed(3) : undefined, '', 'symmetrised map vs input (cc)');
  }
  // (the run time is the header's: started → ended, took ...; not repeated here)
  return out.slice(0, 8);
}
// a job page opens from what the page has: the last payload of the job (shown at once, drawn again only when the fresh
// one differs) or, the first time, its row in the job list (head and key numbers) while the payload comes; the input
// cards and next steps are asked for meanwhile, beside the payload
// (kept per project and job: projects have jobs of the same names - 001_import_movies -, and a tab shows several)
const jobPayload = new Map();                // project + job name (ofProject) -> its last /api/project/job payload
const payloadKey = new WeakMap();            // payload -> its text as it came (the page adds keys to it: _heroFigs)
const ofProject = (name, root = PROJECT) => (root || '') + '\n' + name;
const payloadSeq = new Map();               // project + job name -> the number of the last request whose answer is kept
let jobSeq = 0;
// The generation of the page shown: one more for each page drawn (showJob, the Live page, a Live stage or node chosen).
// What a page asked for is taken only while its generation is the current one - a failure too (a late error replaced
// a newer page): showJob's payload, refreshJobHead's, the TemplateMatch page's answers (its alive), Live's stage loads.
// loadGen: the generation of a page load under way (its payload not come yet) - a head refresh waits for it (headLater)
// and runs after it (drawn first it superseded the load once, a finished job's page stayed a running one's; dropped,
// a change made while the load was under way never reached the head). mountGen: one per page mounted (showJob, the
// Live page) - the Live page's own loads and polls (livePage, refresh) are of its mount, not of the stage shown in it.
let pageGen = 0, loadGen = 0, mountGen = 0, headLater = null;
function fetchJob(name) {
  const root = PROJECT, q = ++jobSeq;
  return api('/api/project/job?job=' + encodeURIComponent(name)).then(d => {
    payloadKey.set(d, JSON.stringify(Object.assign({}, d, {now: 0})));
    const k = ofProject(d.name, root);
    if ((payloadSeq.get(k) || 0) < q) { payloadSeq.set(k, q); jobPayload.set(k, d); }     // (an older answer arriving late: not cached)
    while (payloadSeq.size > 400) payloadSeq.delete(payloadSeq.keys().next().value);
    while (jobPayload.size > 200) jobPayload.delete(jobPayload.keys().next().value);
    return d;
  });
}
// A picks payload's stored values (score, P(ice), the values the filters read: pickthreshold.page_values sends each
// float32 as its shortest decimal) back at their exact float32 values, so a count kept at t here is the server's:
// 10.2 read as the double 10.2 kept a stored 10.199999809 that keep_for left out at 10.2.
function storedValues(P) {
  if (!P || P._f32) return P;
  const f = a => Array.isArray(a) ? a.map(v => v == null ? v : Math.fround(v)) : a;
  P.score = f(P.score); P.region = f(P.region);
  if (P.values) for (const k of Object.keys(P.values)) P.values[k] = f(P.values[k]);
  P._f32 = true;
  return P;
}
function jobSkeleton(name) {
  const m = jobs.find(x => x.name === name);
  if (!m) { $('#main').innerHTML = `<div class="jpage">${skeleton('Loading the job', 'page')}</div>`; return; }
  let kp = [];
  try { kp = OWNKPIS.includes(m.type) ? [] : kpisOf(m); } catch (e) {}
  $('#main').innerHTML = `<div class="jpage" data-type="${esc(m.type)}"><div class="jhead">${icon(m.type).replace('class="ico', 'class="ico big')}
    <div class="title"><h1><span class="jn">${esc(m.name.slice(0, 3))}</span> ${esc(jobTypeName(m.type))}</h1>
      <div class="sub"><span class="state ${esc(m.status)}"><span class="dot ${esc(m.status)}"></span>${esc(m.status)}</span>${m.label ? `<span>${esc(m.label)}</span>` : ''}</div></div></div>
    <div class="jtop"><div class="kstrip" id="kpis" aria-label="key numbers" style="--n:${kp.length}">${kpiCells(kp)}</div></div>
    <div id="stage" class="stage">${skeleton('Loading the results')}</div></div>`;
  cardsOf([...(m.inputs || []), ...(m.status === 'finished' ? [m.name] : [])]);     // asked for now, drawn with the page
  if (!['failed', 'cancelled'].includes(m.status)) suggestionsFor({name: m.name, status: m.status}, NEXT_LIMIT);   // (the job page's request)
}
// what to try after a failure: an out-of-memory error on the GPU names the settings that make this job smaller by their
// labels in its form (errorhelp.hint's words are generic: setting names meant nothing on the page, and jobs that failed on
// a cluster node had no hint at all); any other error its summary's hint (errorhelp.hint), if it has one
function failHint(j, s, err) {
  const e = String(err || '');
  if (!/out of memory|OutOfMemoryError/i.test(e) || /^MemoryError\b/.test(e)) return s.hint || '';
  const t = types[j.type] || {}, lab = n => ((t.settings || []).find(f => f.name === n) || {}).label;
  const smaller = [['max_res_a', 'coarser'], ['res_hi_a', 'coarser'], ['box_px', 'smaller'], ['box_a', 'smaller'], ['pad', '1'],
    ['batch', 'smaller'], ['batch_size', 'smaller'], ['max_particles', 'fewer']]
    .filter(([n]) => lab(n)).slice(0, 3).map(([n, how]) => `${lab(n)}: ${how}`);
  return `The GPU ran out of memory. Run it alone on a GPU with more free memory (${lab('jobs_per_gpu') || 'Jobs per GPU'}: 1)`
    + (smaller.length ? `, or make it smaller in its form (${smaller.join('; ')}).` : ', or make it smaller (a coarser resolution limit or a smaller box).');
}
// the key-number strip of a job: numbers() as cells (Å at 2 decimals below 10 Å, rounded as fixA). A failed or stopped
// job has none - its summary's zeros and its last iteration's numbers read as results ("0.00 Å", "0 %"): the failure
// card stands in their place (a stopped movie job that kept its micrographs fills its own strip: OWNKPIS)
function kpisOf(j) {
  if (['failed', 'cancelled'].includes(j.status)) return [];
  return numbers(j).map(([v, u, c, t, keys]) => ({v: u === 'Å' && typeof v === 'number' ? (Math.abs(v) >= 100 ? v.toFixed(0) : fixA(v, Math.abs(v) >= 10 ? 1 : 2)) : fmt(v), u, c, title: t || '', keys: keys || []}));
}
// a run's length: '42 s', '7 min', '1 h 25 min', '2 d 3 h' (exact: seconds kept, for the tooltip)
function runSpan(sec, exact = false) {
  sec = Math.max(0, Math.round(+sec || 0));
  const d = Math.floor(sec / 86400), h = Math.floor(sec % 86400 / 3600), m = Math.floor(sec % 3600 / 60), s = sec % 60;
  if (exact) return [d && d + ' d', (d || h) && h + ' h', (d || h || m) && m + ' min', s + ' s'].filter(Boolean).join(' ');
  if (sec < 90) return sec + ' s';
  if (sec < 600) return m + ' min' + (s ? ' ' + s + ' s' : '');
  if (sec < 3600) return Math.round(sec / 60) + ' min';
  if (sec < 86400) return h + ' h' + (m ? ' ' + m + ' min' : '');
  return d + ' d' + (h ? ' ' + h + ' h' : '');
}
// the header's "started ... finished ..." (local time; the date only when it is not today / not the start's day)
function runTimes(j, sec) {
  const p = j.params || {}, t0 = +p.run_started;
  if (!t0) {      // a job run in the dashboard's own process (Import, Select ...): its last update (the catalog's), as the others' times
    const u = ['finished', 'failed', 'cancelled'].includes(j.status) && +((jobs.find(x => x.name === j.name) || {}).updated);
    if (!u) return '';
    const d = new Date(u * 1000), same = d.toDateString() === new Date().toDateString();
    const txt = (same ? '' : d.toLocaleDateString(undefined, {month: 'short', day: 'numeric'}) + ' ') + d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})
      + (sec ? ` · took ${sec < 1 ? '< 1 s' : runSpan(sec)}` : '');
    return `<span class="when muted" title="${esc('last updated ' + d.toLocaleString())}">${esc(txt)}</span>`;
  }
  const t1 = ['finished', 'failed', 'cancelled'].includes(j.status) ? (+p.run_finished || (sec ? t0 + sec : 0)) : 0;
  const day = d => d.toLocaleDateString(undefined, {month: 'short', day: 'numeric'}), hm = d => d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
  const a = new Date(t0 * 1000), today = day(new Date());
  const at = d => (day(d) === today ? '' : day(d) + ' ') + hm(d);
  const full = d => d.toLocaleString();
  let txt = 'started ' + at(a), title = 'started ' + full(a);
  // run time = the job's process, start to end (time waiting in the queue is not in it); the job's own count of
  // its work (summary seconds) beside it when the two differ (loading the particles, writing the results)
  if (t1) {
    const b = new Date(t1 * 1000);
    txt = at(a) + ' → ' + (day(b) === day(a) ? hm(b) : at(b)) + ` · took ${runSpan(t1 - t0)}`;
    title += '\nended ' + full(b) + '\nrun time ' + runSpan(t1 - t0, true) + ': the job\'s process from start to end (not the wait in the queue)'
      + (sec && Math.abs(t1 - t0 - sec) > Math.max(30, 0.2 * sec) ? `\nof which the method itself ${runSpan(sec, true)} (the rest: starting, reading the inputs, writing the results)` : '');
  }
  else if (j.status === 'running') { const s = Date.now() / 1000 - t0; txt += s >= 60 ? ` (running ${runSpan(s)})` : ''; }
  return `<span class="when muted" title="${esc(title)}">${esc(txt)}</span>`;
}
// a job page's view in the address (#055/exemplar: the model editor of web/exemplar.js), kept while that job is shown
let hashSub = '', hashSubJob = '';
// A page the user opens (a job, home, Results, End to end, the report) gets a history entry of its own, so Back and
// Forward move between pages (hashchange below draws them); the same page drawn again (a poll, a redraw) changes
// nothing. A view inside a page (a job's #055/exemplar) replaces its entry (CelerisRoute.set).
function pageHash(url) {
  const to = url.startsWith('#') ? location.pathname + location.search + url : url;
  if (location.pathname + location.search + location.hash === to) return;
  if (location.hash || url.startsWith('#')) history.pushState(null, '', to); else history.replaceState(null, '', to);
}
window.celerisPageHash = pageHash;
function parseHash() { const h = decodeURIComponent(location.hash.slice(1)), k = h.indexOf('/'); return k < 0 ? [h, ''] : [h.slice(0, k), h.slice(k + 1)]; }
// The views of a job page the user opened by an action in this page load (Open in Exemplar, Show model in map on a model
// job's first screen, web/modelreport.js; Exemplar from the New job list, web/exemplaropen.js): kept while that job's page
// stays shown (polls, redraws); another page opened, Back / Forward, an edited address or a reload forget them, so an
// address with /exemplar (a link, a reload) shows the job's light first screen, not the editor (a
// model job opening straight into the map and the editor froze the page).
let pageIntent = {job: '', views: new Set()};
window.CelerisRoute = {
  sub: name => hashSubJob === name ? hashSub : '',
  // (a view in the address is the user's: Open in Exemplar, Exemplar's full window; '' leaves Exemplar)
  set: (name, sub) => { hashSub = sub || ''; hashSubJob = hashSub ? name : ''; CelerisRoute.want(name, 'exemplar', /^exemplar/.test(hashSub)); history.replaceState(null, '', '#' + name.slice(0, 3) + (hashSub ? '/' + hashSub : '')); },
  want: (name, view, on = true) => { if (pageIntent.job !== name) pageIntent = {job: name, views: new Set()}; if (on) pageIntent.views.add(view); else pageIntent.views.delete(view); },
  wants: (name, view) => pageIntent.job === name && pageIntent.views.has(view),
  // a job page opened on a view by the user's action on another page (exemplaropen.js: the jobs it made have finished)
  open: (name, sub) => { CelerisRoute.want(name, 'exemplar', /^exemplar/.test(sub || '')); hashSub = sub || ''; hashSubJob = hashSub ? name : ''; pageHash('#' + name.slice(0, 3) + (hashSub ? '/' + hashSub : '')); showJob(name); },
};
// a model job's map for its 3D view (modelreport.js: the model is drawn once the view has a map) asked for before the
// view asks: the server makes the payload meanwhile (a payload not made before takes 3-5 s for a 338^3 map). Asked when
// the user points at Show model in map / Open in Exemplar (o.warm) or the page opens on a view the user asked for; the
// blob is fetched, not parsed (the page stays responsive). The same request as the view's first one (openViewer's
// loadMap: load size, dust hidden, no smoothing on a model page, frame), so the view takes this one.
function prefetchMapView(j) {
  const path = (j.summary || {}).map;
  if (!['RefineModel', 'ModelFromSequence', 'Structor'].includes(j.type) || j.status !== 'finished' || !path || !/\.(mrc|map)$/i.test(path)) return;
  try { volumeBlob(volumeSrc(path, v3detail(), true, 0, null, null, v3frame(), 0)).catch(() => {}); } catch (e) { /* the view asks itself */ }
}

// what a job's page warns of above its stage (its Checks card takes them too)
function jobWarns(j) {
  const s = j.summary || {};
  return [...(j.unavailable ? [j.unavailable] : []), ...(s.warnings || []), ...sharpenWarns(s), ...((j.params || {}).purged ? [`This job's ${j.type === 'Extract' ? 'particle stacks' : 'micrographs'} were deleted to free disk space (purged), so they cannot be shown or used until rebuilt. Its statistics and tables are kept.`] : [])];
}
// a page changed its job in place (a TemplateMatch threshold applied): the job's settings, summary and checks from
// the fresh payload, drawn above and below the stage - the stage itself stays as it is
let headSeq = 0;
async function refreshJobHead(j, root, here = () => true) {
  const q = ++headSeq, gen = pageGen;      // (of two under way - Apply, then Undo - the later one's payload is drawn)
  if (loadGen) { headLater = [j, root, here]; return; }     // (a load of the page under way: asked again after it)
  let d; try { d = await fetchJob(j.name); } catch (e) { return; }
  // (here: the page that asked is still the one shown - the same job opened again meanwhile is another page)
  if (q !== headSeq || gen !== pageGen || loadGen || current !== j.name || PROJECT !== root || $('#livepage') || !$('#jchecks') || !here()) return;
  Object.assign(j, {params: d.params, summary: d.summary, unavailable: d.unavailable}, d.files ? {files: d.files} : {}); j._warns = jobWarns(j);
  $('#jchecks').innerHTML = checksHtml(j, j._warns); wireChecks($('#jchecks'), j);
  renderPane(j);
}
async function showJob(name, scroll = true, fresh = null) {
  // a live stage's job changed state (its view's own poll, a workspace's reload): the stage again, not the job page
  if (!scroll && !fresh && $('#livepage') && typeof focusStage === 'function' && liveFocus) return focusStage(liveFocus);
  if (!scroll && !fresh && $('#livepage') && typeof focusJob === 'function' && liveFocusJob === name) return focusJob(name);   // (one shown from a node)
  if (scroll) closeMenus(null);             // a job opened: the Project menu folds
  if (scroll && pageIntent.job !== name) pageIntent = {job: '', views: new Set()};   // (another page: its views forgotten)
  markCurrent(name); liveReturn = null; liveTemplate = false; liveStream = null;
  clearTimeout(logTimer);
  let j = fresh;
  const root = PROJECT;      // (a payload that comes after the tab went to another project is that project's: not drawn)
  const gen = ++pageGen; ++mountGen; headLater = null;      // (pageGen, loadGen, headLater: fetchJob)
  // the load's end: a head refresh asked meanwhile runs now, on the payload the page then shows (drawn first - a newer
  // payload redraws the page, a new generation - so its answer is not dropped as one of the page before)
  const ended = () => { if (loadGen !== gen) return null; loadGen = 0; const h = headLater; headLater = null; return h; };
  const headOn = (h, pj) => { if (h && gen === pageGen && current === name && PROJECT === root) refreshJobHead(pj || h[0], root, pj ? () => true : h[2]); };
  if (!j) {                  // (scroll false: the same page drawn again after a change - it stays until the fresh payload)
    const old = scroll ? jobPayload.get(ofProject(name)) : null, got = fetchJob(name);
    loadGen = gen;
    if (old) {
      j = old;
      got.then(d => {
        const h = ended();
        if (gen !== pageGen || current !== name || PROJECT !== root) return;
        if (payloadKey.get(d) === payloadKey.get(old)) { headOn(h); return; }
        showJob(name, false, d);             // (the newer payload drawn: a generation of its own, which the head refresh then takes)
        if (h) setTimeout(() => { if (current === name && PROJECT === root) refreshJobHead(d, root); }, 0);
      }, () => headOn(ended()));               // (failed: the cached page stays, a head refresh asked meanwhile runs)
    } else {
      if (scroll) jobSkeleton(name);
      try { j = await got; } catch (e) { ended(); if (gen === pageGen && current === name && PROJECT === root) $('#main').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
      const h = ended();
      if (gen !== pageGen) return;           // (a later page asked for meanwhile - this job again included: its answer draws)
      if (h) { const pj = j; setTimeout(() => headOn(h, pj), 0); }     // (after this payload is drawn below)
    }
  }
  if (current !== j.name || PROJECT !== root) return;
  const jobHash = '#' + j.name.slice(0, 3) + (hashSubJob === j.name && hashSub ? '/' + hashSub : '');
  if (scroll && !location.hash.startsWith('#' + j.name.slice(0, 3))) pageHash(jobHash);   // opened: an entry of its own
  else history.replaceState(null, '', jobHash);
  const meta = jobs.find(x => x.name === j.name) || {};
  const s = j.summary || {};
  if (scroll && (CelerisRoute.wants(j.name, 'exemplar') || CelerisRoute.wants(j.name, 'view'))) prefetchMapView(j);
  const warns = jobWarns(j);
  j._warns = warns;                                     // the map page's Checks card takes them (stageVolume)
  // (an import's stand-in Import / MotionCtf / Extract: nothing to scan or continue - its maker made it whole)
  const canRerun = !j.unavailable && !['Select'].includes(j.type) && !(j.imported && j.imported.made_by && ['Import', 'MotionCtf', 'Extract'].includes(j.type));
  // a stopped / failed job nothing has used: Restart and Change settings run it again as itself (same number, the last
  // run's files to the Trash: scheduler.restart_in_place); movie jobs resume instead
  const inPlace = ['failed', 'cancelled'].includes(j.status) && !(types[j.type] || {}).restart_copy      // (scheduler.RESTART_COPY)
    && !(j.params || {}).live && !jobs.some(x => (x.inputs || []).includes(j.name) && ['running', 'finished'].includes(x.status));
  const editable = (['queued', 'waiting'].includes(j.status) && !(j.type === 'Select' && j.status !== 'queued')) || inPlace;     // its own settings change, in place
  const runLabel = meta.cleared ? 'Rebuild outputs' : j.type === 'Import' ? 'Scan for new movies' : inPlace ? 'Restart this job' : ['MotionCtf', 'Pick', 'Extract'].includes(j.type) ? 'Continue with new movies' : 'Duplicate and run';
  const editLabel = inPlace ? 'Edit and restart…' : editable ? 'Edit settings…' : 'Duplicate with changes…';
  // scheduler.resume_job; a finalized job (finalize.py) opens again only while no job has used it
  const canResume = resumableType(j.type) && (['failed', 'cancelled'].includes(j.status)
    || (j.status === 'finished' && !!(j.params || {}).finalized && !jobs.some(x => (x.inputs || []).includes(j.name) && ['running', 'finished'].includes(x.status))));
  // beside a running input (scheduler.FOLLOWS): a queued Pick / Curate / Extract may start on what it has made so far
  const pend = j.status === 'queued' ? pendingInputs(meta) : [];
  const up = j.status === 'queued' ? followUp({type: j.type, live_stage: j.live_stage || meta.live_stage}, pend) : null;
  const canFollow = !!up && !meta.lane && !(j.live_stage || meta.live_stage);   // (Live sets a stage's follow itself)
  const st_ = selTitle({...j, selection: meta.selection});      // (selection: on the list's row only, not the payload)
  const tname = st_ ? `${st_} classes` : (types[j.type] || {}).name || j.type, sec_ = s.seconds ?? s.seconds_total, dur = sec_ ? (sec_ >= 120 ? Math.round(sec_ / 60) + ' min' : Math.round(sec_) + ' s') : '';
  // a job of a cluster submission the node has not reached yet (cluster._waiting) has not started: no run time
  const whenHtml = j.status === 'running' && meta.cluster && meta.cluster.waiting ? '' : runTimes(j, sec_);
  // the summary's error says what went wrong; the catalog's ("exit code 1") only how the process ended
  const errText = s.error && j.error && s.error !== j.error ? `${s.error} (${j.error})` : s.error || j.error || '';
  const onCluster = j.status === 'running' && meta.cluster;        // submitted to a cluster lane: its queue's word
  const stateText = onCluster && meta.cluster.waiting ? meta.cluster.where : onCluster && meta.cluster.state === 'pending' ? `queued on ${meta.lane}` : onCluster && meta.cluster.state === 'submitting' ? `submitting to ${meta.lane}`
    : j.status === 'running' && s.follows && s.follows_status === 'running' ? `running beside ${s.follows.slice(0, 3)}: ${besideText(j.type, s)}`
    : j.status === 'running' && j.run_note ? `running? ${j.run_note}`          // another host's run, its heartbeat stale (runstate.note)
    : j.status === 'running' && meta && meta.prog && progText(meta.prog) ? `running: ${progText(meta.prog)}`
    : j.status === 'suspended' ? 'waiting to resume in Live'
    : j.status === 'queued' && !meta.live_stage && !up && liveAbove(pend) ? 'queued until the Live input finishes'
    : j.status === 'queued' && s.review_hold ? 'queued, held until you review its input'
    : j.status === 'queued' && s.gpu_wait ? `queued, waiting for ${gpuWaitText(s.gpu_wait)}`
    : j.status === 'queued' && canFollow && meta.follow ? `queued: starts beside ${up.name.slice(0, 3)} ${pend.every(x => x.status === 'running') ? 'now' : 'once it runs'}`
    : {running: 'running', finished: dur && !whenHtml ? 'finished in ' + dur : 'finished', waiting: 'waiting for you', queued: 'queued', failed: 'failed', cancelled: 'stopped'}[j.status] || j.status;
  const from = (j.lineage || []).length > 1 ? (jobs.find(x => x.name === j.name) || {}).inputs || [] : [];
  const fromHtml = from.map(n => { const x = jobs.find(y => y.name === n); return `<a href="#${esc(n.slice(0, 3))}">${esc(x ? `${n.slice(0, 3)} · ${(types[x.type] || {}).name || x.type}` : n)}</a>`; }).join(' and ');
  // the jobs made from this one (its direct next steps), a dot for their state; more than 2: the rail's flow lists them all
  const next = jobs.filter(x => (x.inputs || []).includes(j.name)).sort((a, b) => a.id - b.id);
  const nextHtml = next.slice(0, 2).map(x => `<a href="#${esc(x.name.slice(0, 3))}" title="${esc(keyText(x) === 'finished' ? x.key || 'finished' : keyText(x))}"><span class="dot ${esc(x.status)}"></span>${esc(jobTitle(x))}</a>`).join(', ')
    + (next.length > 2 ? ` <a href="#" class="flowlink">and ${next.length - 2} more</a>` : '');
  // the key numbers: the movie pages fill the strip themselves as their micrographs come (setKpis)
  const kp = stripCells(j);
  // the usual next step: the first job type (in processing order) that takes this job as its main input
  // (also for a job not finished yet: the next one is queued now and runs after it - the pipeline scheduled ahead)
  // (a stopped movie job that kept its micrographs / picks / particles is an input like a finished one: the list's `kept`)
  const later = !['failed', 'cancelled'].includes(j.status) || !!meta.kept;
  $('#main').innerHTML = `<div class="jpage" data-type="${esc(j.type)}">
    <div class="jhead">
      ${icon(j.type).replace('class="ico', 'class="ico big')}
      <div class="title"><h1><span class="jn">${esc(j.name.slice(0, 3))}</span> ${esc(tname)}${j.final ? ' <span class="fin" title="' + esc(meta.final_note || '') + '">★ final</span>' : ''}</h1>
        <div class="sub"><span class="state ${esc(j.status)}"><span class="dot ${esc(onCluster && meta.cluster.waiting ? 'queued' : j.status)} ${j.status === 'running' && !(onCluster && meta.cluster.waiting) ? 'pulse' : ''}"></span>${esc(stateText)}</span>${whenHtml}
          ${meta.label ? `<span>${esc(meta.label)}</span>` : ''}${reqByHtml((j.params || {}).requested_by)}${!window.CelerisConn && fromHtml ? `<span class="from muted">from ${fromHtml}</span>` : ''}${!window.CelerisConn && next.length ? `<span class="from nextjobs muted">next ${nextHtml}</span>` : ''}${from.length || next.length ? `<a href="#" class="flowlink" title="the job list shows only this job's flow: what it was made from and every job made from it">⌖ its flow</a>` : ''}${guideLinks(j.type, j.params)}
          ${meta.lane ? `<span class="lanehd muted" id="lanehd">${esc(laneText(meta))}${j.cluster_log ? ` · <a href="${file(j.cluster_log)}" target="_blank" rel="noopener">cluster log</a>` : ''}</span>` : ''}</div></div>
      <div class="acts">
        ${['running', 'suspended'].includes(j.status) ? `<button id="stop" class="stopb" title="end the job's process now; it is kept, marked stopped, and can be restarted">Stop</button>` : ''}
        ${['queued', 'waiting'].includes(j.status) ? `<button id="cancel">Cancel</button>` : ''}
        ${canResume ? `<button id="resume" class="${j.status === 'finished' ? '' : 'go'}" title="${j.status === 'finished' ? 'it was finalized with what it had done: the same job again for the rest of its input (only while no job has used it)' : 'the same job again: the micrographs it made are kept, the last ones it wrote are checked (made again if cut short), and the jobs that ended with it are queued again'}">Resume</button>` : ''}
        ${canFollow ? `<button id="follow" title="${meta.follow ? `wait until ${esc(up.name)} has finished, then run on all of it` : `start now on the micrographs ${esc(up.name)} has made so far, take the new ones as they come, and end after it`}">${meta.follow ? `Wait for ${esc(up.name.slice(0, 3))} to finish` : `Start beside ${esc(up.name.slice(0, 3))} now`}</button>` : ''}
        ${canRerun && !canResume ? `<button id="rerun" class="${['failed', 'cancelled'].includes(j.status) ? 'go' : ''}" ${['running', 'queued', 'waiting', 'suspended'].includes(j.status) ? 'disabled' : ''} title="${j.type === 'Import' ? 'this job takes in the movies that are new in its folder (no new job)' : inPlace ? 'this job again from the start, through the queue: same number and settings; what its last run wrote goes to the project\'s Trash folder' : 'a new job with the same inputs and settings, through the queue'}">${runLabel}</button>` : ''}
        ${types[j.type] ? `<button id="edit" title="${inPlace ? 'change this job\'s settings or inputs and run it again as itself (same number; its last run\'s files go to the Trash; new inputs of a job others used or took values from: a new job)' : editable ? 'change this job\'s settings before it starts' : 'the New job form with this job\'s inputs and settings: a new job'}">${editLabel}</button>` : ''}
        ${['Pick', 'FilamentNet', 'FilamentPick'].includes(j.type) && j.status === 'finished' && +(j.params || {}).filament_width_a > 0 ? `<button id="editfil" title="go through the traced filaments by hand: keep, delete or redraw them, draw the ones missed (a Pick filaments by hand job; extract from it afterwards)">Edit filaments by hand…</button>` : ''}
        ${['Pick', 'DeepPick', 'ManualPick'].includes(j.type) && j.status === 'finished' && !(+(j.params || {}).filament_width_a > 0) ? `<button id="revpk" title="go through the micrographs and remove the picks you do not want (a Review picks job; extract from it afterwards)">Review picks…</button>` : ''}
        <span id="nextslot" class="nextslot"></span>
        <details class="menu"><summary aria-label="more actions">⋯</summary><div class="menu-list">
          ${window.CelerisFinalize ? CelerisFinalize.menuHtml(j) : ''}
          ${window.CelerisJobReport ? CelerisJobReport.menuHtml(j) : ''}
          ${types[j.type] ? `<button id="savepreset" title="keep this job's settings under a name, for later jobs of this type">Save settings as preset…</button>` : ''}
          ${window.CelerisWorkflows ? CelerisWorkflows.menuHtml(j) : ''}
          ${window.CelerisIssue ? CelerisIssue.menuHtml(j) : ''}
          ${later ? `<button id="after" title="any job that takes this one as its input, queued now">Schedule a job after this…</button>` : ''}
          ${studioable(j) ? `<button id="studioj" title="this job's ${j.type === 'PlaceMolecules' ? 'placed molecules' : (types[j.type] || {}).holds && types[j.type].holds.includes('map') ? 'map' : 'model'} in the Studio (figures: ${j.type === 'PlaceMolecules' ? 'colours per type, membranes, a slab, path-traced images' : 'styles, interfaces, labels, path-traced images'}), in a new tab">Open in Studio</button>` : ''}
          <button id="overviewbranch">Follow this branch in Overview</button>
          <button id="cmpw" title="this job is chosen; choose 1 to 3 more in the job list, then Compare">Compare with other jobs…</button>
          <button id="final" title="final jobs and everything they came from make the publication report">${j.final ? '★ Unmark final' : '☆ Mark final (for the report)'}</button>
          <button id="del" title="${j.status === 'running' ? 'stop its process, then ' : ''}move the job to the project's Trash folder">${j.status === 'running' ? 'Stop and delete…' : 'Delete…'}</button></div></details>
      </div>
    </div>
    <div class="jtop ${from.length && !window.CelerisConn ? 'withins' : ''}">
      ${from.length && !window.CelerisConn ? `<div class="jflow" id="jinputs" aria-label="inputs">${from.map(n => `<button class="jcard" data-n="${esc(n)}"><span class="snap none"></span><span class="jct"><b>${esc(n.slice(0, 3))}</b><span>…</span></span></button>`).join('')}</div>` : ''}
      <div class="kstrip" id="kpis" aria-label="key numbers" style="--n:${kp.length}">${kpiCells(kp)}</div></div>
    ${errText ? `<div class="warn err">${esc(errText)}${canResume ? ' - <b>Resume</b> goes on from where it ended.' : ''}${window.CelerisIssue ? CelerisIssue.errHtml(j) : ''}</div>` : ''}
    ${j.status === 'failed' && failHint(j, s, errText) ? `<div class="errhint"><b>What to try:</b> ${esc(failHint(j, s, errText))}</div>` : ''}
    ${j.params && Array.isArray(j.params.requeued_with) && j.params.requeued_with.length ? `<div class="errhint" id="jrequeued">Run again: the jobs that had failed only because this one had were queued again with it: ${esc(j.params.requeued_with.join(', '))}.</div>` : ''}
    ${j.last_iteration ? `<div class="warn" id="jlastit">${esc(j.last_iteration.note)}${j.last_iteration.use ? ` ${esc(j.last_iteration.use)}` : ''}</div>` : ''}
    ${!errText && j.status === 'cancelled' && !meta.kept && !j.last_iteration && !OWNKPIS.includes(j.type) ? `<div class="errhint">Stopped before it finished: it has no results to report.${canRerun ? ' Restart it, or change its settings, from the buttons above.' : ''}</div>` : ''}
    ${s.resumed ? `<div class="warn">${esc(resumedText(s.resumed))}</div>` : ''}
    ${window.CelerisReviewGate ? CelerisReviewGate.html(j) : ''}
    <div id="jchecks">${checksHtml(j, warns)}</div>
    <div id="jimport" hidden></div>
    <div id="stage"></div>
    <div class="jcards" id="jcards" aria-label="more about this job"></div>
    <section class="jsec" id="jres" hidden><h2>Results</h2><div class="rgrid" id="jresults"></div></section>
    ${window.CelerisConn ? CelerisConn.html(j) : ''}
    <section class="jsec" id="jout" hidden><h2>${j.status === 'finished' ? 'What it made, and what comes next' : 'What comes next'}</h2>
      <div class="outs"><div class="ocol" id="jmade"></div><div class="ocol"><div class="nexts" id="jnext"></div></div></div></section>
    <div class="tabs" role="tablist">${paneTabs().map(t => `<button data-t="${t}" class="${t === tab ? 'on' : ''}" role="tab" aria-expanded="${t === tab}">${TAB_NAMES[t]}${tabCount(j, t)}</button>`).join('')}
      <span class="tabhint muted">${tab ? 'click the open tab to fold it' : 'click a tab to open it'}</span></div>
    <div class="pane" id="pane" ${tab ? '' : 'hidden'}></div></div>`;
  document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
    tab = tab === b.dataset.t ? '' : b.dataset.t;          // the open tab folds again
    document.querySelectorAll('.tabs button').forEach(x => { x.classList.toggle('on', x.dataset.t === tab); x.setAttribute('aria-expanded', x.dataset.t === tab); });
    $('.tabhint').textContent = tab ? 'click the open tab to fold it' : 'click a tab to open it';
    renderPane(j);
    if (tab) $('.tabs').scrollIntoView({behavior: 'smooth', block: 'start'});
  });
  wireChecks($('#jchecks'), j);
  if (window.CelerisReviewGate) CelerisReviewGate.wire($('#main'), j);
  if (window.CelerisConn) CelerisConn.wire($('#main'), n => showJob(n, true));
  fitHero();
  classStats(j);
  renderStage(j);
  importNote(j);                                       // web/pages.js: what an import did, above its page
  if (window.CelerisSpace) CelerisSpace.jobBanner(j);         // web/space.js: cleared (Restore, Run again) / inputs cleared
  helSpectra(j);
  modeCheck(j);
  gainCard(j);
  gainAttr(j);
  renderPane(j);
  drawInputs(j, from);
  renderResults(j);
  drawMade(j);
  if (typeof citationsCount === 'function') citationsCount(j);   // web/cite.js: the References tab's number
  if (window.CelerisAudit) CelerisAudit.tabCount(j);             // web/audit.js: the Audit trail tab's number
  if (typeof maskEditAction === 'function') maskEditAction(j);   // web/maskedit.js: Make a mask…
  const on = (id, fn) => { const b = $('#' + id); if (b) b.onclick = fn; };
  if (window.CelerisWorkflows) CelerisWorkflows.wireMenu(j);     // web/workflows.js: copy settings, save as workflow, delete with the jobs after it
  if (window.CelerisJobReport) CelerisJobReport.wire(j);         // web/jobreport.js: Export report…
  if (window.CelerisFinalize) CelerisFinalize.wire(j);           // web/finalize.js: Finalize with what is done…
  if (window.CelerisIssue) CelerisIssue.wire(j);                 // web/issuereport.js: Report issue… (failed job's error, ⋯ menu)
  document.querySelectorAll('.jhead .flowlink').forEach(a => a.onclick = ev => { ev.preventDefault(); if (railOff) railFold(false); flowFocus = null; focusFlow(j.name, 'flow'); });
  document.querySelectorAll('.jhead .menu-list button').forEach(b => b.addEventListener('click', () => b.closest('details').open = false));
  on('rerun', async () => { try { const d = await api('/api/project/rerun', {job: j.name}); current = d.job; await load(); showJob(d.job);
    if (d.notice) alert(d.notice);                   // its lane could not be kept: it runs on this machine (scheduler.queue_rerun)
    if (j.type === 'Import') {                        // the same Import job took in the movies that are new in its folder
      const down = jobs.filter(x => x.type === 'MotionCtf' && (x.inputs || []).includes(j.name)).map(x => x.name.slice(0, 3));
      alert(d.added ? `${d.added} new movie${d.added > 1 ? 's' : ''} added (${d.total} in all)${d.skipped ? `; ${d.skipped} still being written or truncated, left for later` : ''}.`
          + (down.length ? ` Continue Motion & CTF ${down.join(', ')} (Continue with new movies on its page) to process them.` : '')
        : `No new movies${d.skipped ? ` (${d.skipped} still being written or truncated)` : ''}: ${d.total} in all.`);
    } } catch (e) { alert(e.message); } });
  on('resume', async () => { try { const d = await api('/api/project/resume', {job: j.name}); current = d.job; await load(); showJob(d.job); } catch (e) { alert(e.message); } });
  on('follow', async () => { try { await api('/api/project/follow', {job: j.name, follow: !meta.follow}); await load(); showJob(j.name); } catch (e) { alert(e.message); } });
  // an InitialModel made from a Select: the Select is its input (params.class2d is the Select's Class2D)
  // a CTF refit (a MotionCtf job with params refit_from, ctfrefit.py) is edited / copied through its own form, on its
  // source (scheduler._as_made): as a MotionCtf of its movies the copy would correct their motion again
  const refitOf = j.type === 'MotionCtf' && (j.params || {}).refit_from ? {...j.params, micrographs: j.params.refit_from} : null;
  on('edit', () => refitOf ? jobForm('RefitCtf', refitOf, editable ? j.name : null)
    : jobForm(j.type, j.type === 'InitialModel' && j.params.select && !editable ? {...copyParams(j), class2d: j.params.select} : editable ? formParams(j) : copyParams(j), editable ? j.name : null));
  on('studioj', () => window.open(withProject('/studio?job=' + encodeURIComponent(String(j.id))), '_blank'));
  on('overviewbranch', () => { try { sessionStorage.setItem(homeTargetKey(), String(j.id)); } catch (e) {} showHome(); });
  on('savepreset', () => { if (refitOf) jobForm('RefitCtf', refitOf); else jobForm(j.type, formParams(j)); const b = $('#psave'); if (b) { b.click(); b.scrollIntoView({block: 'center'}); const n = $('#ps_name'); if (n) n.focus(); } });
  if (later) nextSteps(j);
  on('editfil', async () => {
    try { const d = await api('/api/project/new', {type: 'FilamentPick', inputs: {traces: j.name}, settings: {}, label: ''}); await load(); showJob(d.job); } catch (e) { alert(e.message); }
  });
  on('revpk', async () => {
    try { const d = await api('/api/project/new', {type: 'ReviewPicks', inputs: {picks: j.name}, settings: {}, label: ''}); await load(); showJob(d.job); } catch (e) { alert(e.message); }
  });
  on('after', () => jobPicker(j));
  on('cmpw', () => { cmpMode = true; cmpSel.add(j.name); renderList(); const r = document.querySelector('#list .job:not([aria-checked="true"])'); if (r) r.focus(); });
  on('stop', async () => {
    if (!await ask(`Stop ${j.name}? Its process ends now; what it wrote so far stays, and Restart runs it again.`)) return;
    try { await api('/api/project/stop', {job: j.name}); await load(); showJob(j.name, false); setTimeout(load, 3000); } catch (e) { alert(e.message); }
  });
  on('cancel', async () => { try { await api('/api/project/cancel', {job: j.name, rev: j.edit_rev}); await load(); showJob(j.name, false); } catch (e) { alert(e.message); } });
  on('final', async () => {
    let note = '';
    if (!j.final) { note = prompt('A note for the report (for example "final map, Figure 2"):', ''); if (note === null) return; }
    await api('/api/project/final', {job: j.name, final: !j.final, note}); await load(); showJob(j.name, false);
  });
  on('del', async () => {
    const running = j.status === 'running';
    if (!running && window.CelerisWorkflows && flowFamily(j.name, true).down.size) return CelerisWorkflows.deleteDialog(j);   // lists the jobs after it
    if (!await ask(running ? `Stop ${j.name} and delete it? Its process ends now and the job moves to the project's Trash folder.`
                         : `Delete ${j.name}? It moves to the project's Trash folder.`, {ok: running ? 'Stop and delete' : 'Delete', danger: true})) return;
    // stop it (a job an import makes: stop stops the import's process), then wait for its process to end (delete
    // refuses a live one)
    const stopThenDelete = async () => {
      try { await api('/api/project/stop', {job: j.name}); } catch (e) { alert(e.message); return; }
      for (let k = 0; k < 20; k++) {
        try { await api('/api/project/delete', {job: j.name}); current = null; $('#main').innerHTML = '<div class="empty"><h1>Deleted</h1><p>It is in the project\'s Trash folder.</p></div>'; load(); return; }
        catch (e) { if (!/is running/.test(e.message)) { alert(e.message); load(); return; } await new Promise(r => setTimeout(r, 500)); }
      }
      alert(`${j.name} was stopped but its process has not ended yet: delete it again in a moment.`); load();
    };
    if (running) return stopThenDelete();
    try { await api('/api/project/delete', {job: j.name, rev: j.edit_rev}); }
    catch (e) {
      if (/is running/.test(e.message)) {             // made by a job still running (an import): stop that first
        if (await ask(`${e.message}\n\nStop it and delete ${j.name}?`, {ok: 'Stop and delete', danger: true})) await stopThenDelete();
        return;
      }
      if (!/input of/.test(e.message)) { alert(e.message); return; }
      if (window.CelerisWorkflows) return CelerisWorkflows.deleteDialog(j, e.message);
      if (!await ask(e.message + '\n\nDelete it anyway? Those jobs keep their own results.', {ok: 'Delete anyway', danger: true})) return;
      try { await api('/api/project/delete', {job: j.name, force: true, rev: j.edit_rev}); } catch (e2) { alert(e2.message); return; }
    }
    current = null; $('#main').innerHTML = '<div class="empty"><h1>Deleted</h1><p>It is in the project\'s Trash folder.</p></div>'; load();
  });
  if (window.CelerisPeople) CelerisPeople.jobPage(j, {inPlace});   // web/people.js: the role's rights, edit leases
  if (scroll) $('#main').scrollTop = 0;
}

// the job's next steps (jobinputs.suggest_next: from its result - resolution, warnings, what exists already): the first
// is the Next / Then button (suggest_next's first answer and nothing else: no table of usual next steps here); beside
// it a short "more" menu of names only (no reasons: those are on the New job page), in the order the server gives each
// row (`menu`: jobrules.COMMON_NEXT, the next job types in the order they are run), without a step that has a button
// of its own on the page, and last "Other job types..." (the New job page with this job as the input, only the types
// that take it). The job goes in as particles with their poses where that makes sense; the last answer for the job is
// drawn at once while the new one is asked for
const NEXT_LIMIT = 20;                      // rows asked for: the short menu is picked from them
// a step with a button of its own on the job page: not repeated in the menu (Make a mask..., Review picks..., Edit
// filaments by hand...)
const NEXT_OWN = {MaskCreate: '#me-act', ReviewPicks: '#revpk', FilamentPick: '#editfil'};
// a suggestion's name: its title (a preset or a variant) with the job type's own name, else the type's name; the
// name without its bracketed gloss ("CTF refinement", not "CTF refinement (per-particle defocus)")
const nextName = t => jobTypeName(t).replace(/\s*\([^)]*\)\s*$/, '');
const nextLabel = x => x.title ? x.title.replace(new RegExp('^' + x.type + '(?=,|$)'), nextName(x.type)) : nextName(x.type);
// the Next button's row and the short menu's, in menu order (on the job page: without a step that has its own button)
function nextShort(sug) {
  if (!sug.length) return [];
  const own = t => NEXT_OWN[t] && document.querySelector('.jhead ' + NEXT_OWN[t]);
  const rest = sug.slice(1).filter(x => x.menu != null && !own(x.type)).sort((a, b) => a.menu - b.menu);
  return [sug[0], ...rest];
}
const nextKnown = new Map();                // project | job name -> its last suggestions
const nextWord = (j, kept) => j.status === 'finished' || kept ? 'Next' : 'Then';     // (a stopped movie job's micrographs: usable now)
// a job of the suggested type made from this one that failed (a CtfRefine made from it: "Next: CTF refinement" said
// nothing of it): a small mark beside the suggestion, the jobs in its tooltip
const nextFailed = (j, x) => jobs.filter(c => c.type === x.type && c.status === 'failed' && (c.inputs || []).includes(j.name)).sort((a, b) => b.id - a.id);
// Other job types... only when some job type takes this job as an input (a DownloadEMPIAR's next steps take files)
const nextOther = j => Object.values(types).some(t => !t.hidden && (t.inputs || []).some(i => (i.types || []).includes(j.type)));
const nextMark = x => x.failed ? ` <span class="dot failed" title="${esc(x.failed)}" aria-label="${esc(x.failed)}"></span>` : '';
function nextSlotHtml(j, sug, kept) {
  if (!sug.length) return '';
  const failNote = x => { const f = nextFailed(j, x); return f.length ? `${f.map(c => c.name.slice(0, 3)).join(', ')} (${jobTypeName(x.type)} from this job) failed` : ''; };
  sug.forEach(x => { x.failed = failNote(x); });
  const [first, ...rest] = sug, ff = nextFailed(j, first)[0], other = nextOther(j);
  return `<button id="nextj" class="go${first.warn ? ' warnb' : ''}" title="${esc(first.why + (first.failed ? ` · ${first.failed}` : ''))}">${nextWord(j, kept)}: ${esc(nextLabel(first))}</button>`
    + (ff ? `<a class="nextfail" href="#${esc(ff.name.slice(0, 3))}" title="${esc(first.failed)}: open it to see why"><span class="dot failed"></span>${esc(ff.name.slice(0, 3))} failed</a>` : '')
    + (rest.length || other ? `<details class="menu nextmenu"><summary aria-label="more next steps">more</summary><div class="menu-list">${rest.map((x, n) =>
      `<button data-n="${n + 1}" class="${x.warn ? 'warnj' : ''}">${esc(nextLabel(x))}${nextMark(x)}</button>`).join('')}`
      + (other ? `${rest.length ? '<hr>' : ''}<button data-other="1" title="the New job page: every job type that takes this job as its input">Other job types…</button>` : '')
      + '</div></details>' : '');
}
function drawNextSlot(j, sug, kept) {
  const slot = $('#nextslot');
  if (!slot || current !== j.name) return false;
  slot.innerHTML = nextSlotHtml(j, sug, kept);
  if (!sug.length) return true;
  $('#nextj').onclick = () => openSuggestion(sug[0], j);
  slot.querySelectorAll('.menu-list button').forEach(b => b.onclick = () => { b.closest('details').open = false; b.dataset.other ? jobPicker(j) : openSuggestion(sug[+b.dataset.n], j); });
  return true;
}
let nextSeq = 0;
async function nextSteps(j) {
  const gen = pageGen, q = ++nextSeq;       // (the page asked for: an older payload's answer is not drawn over a newer one)
  const kept = !!(jobs.find(x => x.name === j.name) || {}).kept;     // (the list's flag: the job payload has none)
  const key = PROJECT + '|' + j.name, was = nextKnown.get(key);
  if (was) drawNextSlot(j, was, kept);
  const sug = nextShort((await suggestionsFor(j, NEXT_LIMIT)).filter(shownSuggestion));
  nextKnown.set(key, sug);
  if (gen !== pageGen || q !== nextSeq) return;
  if (!drawNextSlot(j, sug, kept) || !sug.length) return;
  const box = $('#jnext');                    // and at the foot of the page: the same steps, names only
  if (!box || ['failed', 'cancelled'].includes(j.status) && !kept) return;
  box.innerHTML = sug.map((x, n) => `<button class="jt ${x.warn ? 'warnj' : ''}" data-n="${n}">${icon(x.type)}<span class="jtn">${esc(nextLabel(x))}${nextMark(x)}</span></button>`).join('')
    + (nextOther(j) ? `<button class="jt jtother" data-other="1">${icon('')}<span class="jtn">Other job types…</span></button>` : '');
  box.querySelectorAll('.jt').forEach(b => b.onclick = () => b.dataset.other ? jobPicker(j) : openSuggestion(sug[+b.dataset.n], j));
  $('#jout').hidden = false;
}

// a multi-class 3D job's classes (web/classstats.js): a card of its own below the key numbers; a row opens that class's map
function classStats(j) {
  const top = document.querySelector('.jpage .jtop');
  if (!top || !window.CelerisClassStats || !CelerisClassStats.wants(j)) return;
  if (window.CelerisLatent && CelerisLatent.wants(j)) return;     // the volume explorer lists the clusters beside the map
  const card = document.createElement('section');
  card.className = 'ccs'; card.id = 'jcls'; card.setAttribute('aria-label', 'classes');
  // after the classes themselves (the gallery, #stage: what the job made, then how far to trust each class - the page
  // order of the design audit), else after the Checks line
  (document.querySelector('.jpage #stage') || document.querySelector('.jpage #jchecks') || top).after(card);
  const tab = (j.summary || {}).class_table || [];
  CelerisClassStats.mount(card, {job: j, plotLayout, theme: THEME(),
    onClass: tab.some(r => r.map) ? k => { const r = tab.find(x => +x.cls === k); if (r && r.map && $('#stage')) openViewer($('#stage'), j, [{path: r.map}], galBack($('#stage'), j, galSel())); } : null})
    .then(fitHero).catch(() => card.remove());
}
// filament segments (a Class2D or Extract of them, web/helspectra.js): one line in #jcards below the hero - the
// Helical symmetry from layer lines jobs on them (their page is the layer-line viewer), or Index… for a new one
function helSpectra(j) {
  const host = $('#jcards');
  if (!host || !window.CelerisHelSpectra || !CelerisHelSpectra.wants(j)) return;
  CelerisHelSpectra.mount(host, {job: j, api, jobForm, open: async n => { await load(); showJob(n); }}).catch(() => {});
}
// a MotionCtf job's gain and fixed pattern (web/gaincheck.js): the check's verdict, the estimated gain, the gain's
// defects, in #jcards; "Estimate a correction…" opens the MotionCtf form with gain estimate on top of this gain
function gainCard(j) {
  const host = $('#jcards');
  if (!host || !window.CelerisGainCheck || !CelerisGainCheck.wants(j)) return;
  CelerisGainCheck.mount(host, {job: j, api, file, form: (type, params) => jobForm(type, params)}).catch(() => {});
}
// which step improved the map (web/gainattr.js): an AttributeGains job's steps, or a RefineChain's attribution, in #jcards
function gainAttr(j) {
  const host = $('#jcards');
  if (!host || !window.CelerisGainAttr || !CelerisGainAttr.wants(j)) return;
  CelerisGainAttr.mount(host, {job: j, open: async n => { await load(); showJob(n); }}).catch(() => {});
}
// is a mode an artefact (web/modecheck.js): a Modes3D / ModeMaps job's modes against the particles' values, in #jcards
function modeCheck(j) {
  const host = $('#jcards');
  if (!host || !window.CelerisModeCheck || !CelerisModeCheck.wants(j)) return;
  CelerisModeCheck.mount(host, {job: j, api}).catch(() => {});
}
// ------------------------------------------------------------------ the parts every job page shares
// (header, inputs, key numbers, hero, results, outputs and next steps, folded tabs)
const OWNKPIS = ['Import', 'MotionCtf', 'ImportMicrographs', 'Pick', 'Extract', 'ManualPick', 'DeepPick', 'ReviewPicks', 'FilamentNet', 'TemplateMatch'];   // filled by their pages
// key numbers: {v, u (unit), c (caption), warn, spark (svg), lead (the headline number), title}
function kpiCells(items) {
  return (items || []).map(k => `<div class="kc ${k.warn ? 'warnk' : ''} ${k.lead ? 'lead' : ''}" title="${esc(k.title || k.c)}"><div class="v">${k.v}${k.u ? `<small>${esc(k.u)}</small>` : ''}</div>
    <div class="c">${esc(k.c)}</div>${k.spark || ''}</div>`).join('');
}
// a page's key numbers as they come: the job page's strip, or (a stage shown on the Live page) the stage's own
function setKpis(items, st) {
  const el = (st && st.querySelector('.kstrip.local')) || $('#kpis');
  if (el) { el.innerHTML = kpiCells(items); el.style.setProperty('--n', (items || []).length); fitHero(); }
}
// the hero's height: what is left of the window below the page's head (at least 360 px), as --hero-h
function fitHero() {
  const m = $('#main'), st = $('#stage'); if (!m || !st) return;
  const top = st.getBoundingClientRect().top - m.getBoundingClientRect().top + m.scrollTop;
  // (under 900 px the page scrolls as a whole, so #main is as tall as its content: the window bounds it then)
  const vis = Math.min(m.clientHeight, window.innerHeight - Math.max(0, m.getBoundingClientRect().top));
  const h = Math.max(360, Math.min(1500, vis - top - 14));
  m.style.setProperty('--hero-h', h + 'px');
  m.style.setProperty('--main-h', m.clientHeight + 'px');
}
window.addEventListener('resize', () => { clearTimeout(fitHero.t); fitHero.t = setTimeout(fitHero, 120); });
// a job as a card (the job form's input cards: jobinputs.card): snapshot of its map, or its type's glyph; what it holds
function jobCard(c, cls = '') {
  const x = jobs.find(y => y.id === c.id) || {};
  const snap = (c.holds || []).includes('map') && c.status === 'finished'
    ? `<img class="snap" loading="lazy" src="${snapUrl(c.ref || String(c.id))}" alt="" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'snap none'}))">`
    : `<span class="snap none">${icon(c.type)}</span>`;
  const meta = [c.resolution_a ? `<span class="res">${(+c.resolution_a).toFixed(2)} Å</span>` : '', esc(c.sym || ''), c.box ? `${c.box} px` : '', c.apix ? `${(+c.apix).toFixed(2)} Å/px` : ''].filter(Boolean).join(' · ');
  const line = c.text || x.key || '';
  return `<button class="jcard ${cls}" data-n="${esc(c.name)}" title="open ${esc(c.name)}">${snap}<span class="jct"><b>${esc(String(c.id).padStart(3, '0'))} · ${esc(jobTypeName(c.type))}${c.label ? ` <span class="muted" style="font-weight:400">${esc(c.label)}</span>` : ''}</b>
    ${line ? `<span>${esc(line)}</span>` : ''}${meta ? `<span>${meta}</span>` : ''}</span></button>`;
}
const cardCache = new Map(), cardWait = new Map();     // card by project + name|updated; the request a card is coming in
async function cardsOf(names) {
  const key = n => ofProject(n) + '|' + ((jobs.find(x => x.name === n) || {}).updated || '');
  await Promise.all(names.filter(n => !cardCache.has(key(n)) && cardWait.has(key(n))).map(n => cardWait.get(key(n))));
  const want = names.filter(n => !cardCache.has(key(n)));
  if (want.length) {
    const p = api('/api/project/jobcards?jobs=' + encodeURIComponent(want.join(','))).catch(() => [])
      .then(got => got.forEach(c => cardCache.set(key(c.name), c)));
    want.forEach(n => cardWait.set(key(n), p));
    await p;
    want.forEach(n => cardWait.delete(key(n)));
  }
  return names.map(n => cardCache.get(key(n))).filter(Boolean);
}
// what went in: the input jobs as the form showed them
async function drawInputs(j, from) {
  const box = $('#jinputs'); if (!box || !from.length) return;
  const cs = await cardsOf(from);
  if (current !== j.name || !$('#jinputs')) return;
  if (cs.length) box.innerHTML = cs.map(c => jobCard(c)).join('');
  box.querySelectorAll('.jcard').forEach(b => b.onclick = () => showJob(b.dataset.n));
}
// what it made: this job as the next job's input card, and the jobs that use it already
async function drawMade(j) {
  const box = $('#jmade'); if (!box || j.status !== 'finished') return;
  const [c] = await cardsOf([j.name]);
  if (current !== j.name || !$('#jmade')) return;
  const used = (j.dependents || []).map(n => jobs.find(x => x.name === n)).filter(Boolean);
  box.innerHTML = (c ? jobCard(c, 'out big') : '') + (used.length ? `<div class="used"><span>Used by</span>${used.slice(0, 6).map(x => `<a href="#${esc(x.name.slice(0, 3))}">${esc(jobTypeName(x.type))} ${esc(x.name.slice(0, 3))}</a>`).join('')}${used.length > 6 ? `<span>and ${used.length - 6} more (Made from, below)</span>` : ''}</div>` : '');
  box.querySelectorAll('.jcard').forEach(b => b.onclick = () => { b.blur(); });
  $('#jout').hidden = false;
}
// the results grid: the job's figures that its hero does not show already (heroFigs), in cards of one size
function heroFigs(j) {
  const t = j.type;
  if ([...MOVIEJOBS, 'Import', 'ManualPick', 'DeepPick', 'ReviewPicks', 'FilamentNet', 'FilamentPick', 'Curate'].includes(t)) return () => true;
  if (j.status === 'running' || j.status === 'queued') return () => true;
  const b = f => f.path.split('/').pop().replace(/^j\d+_/, '').replace(/\.(png|gif)$/, '');
  const shown = new Set(j._heroFigs || []);
  // (class_history.png stays in Results beside the classes card: it also plots the final maps' resolutions against
  // the last iteration's and names the iteration box's Nyquist limit, which the card does not)
  return f => shown.has(f.path) || (CLASSJOBS.includes(t) || (j.summary || {}).class_table) && /^(gallery|selection|kept|rejected|helical_spectra)$/.test(b(f))
    || /^(fsc|views|angdist|map_views|map_views_masked)$/.test(b(f)) && j.files.some(x => /\.mrc$/.test(x.path)) || /^mode1(_\w+)?$/.test(b(f)) && /\.gif$/.test(f.path);
}
function renderResults(j) {
  const sec = $('#jres'), box = $('#jresults'); if (!sec || !box) return;
  const skip = heroFigs(j);
  const figs = j.files.filter(f => /\.(png|gif)$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path) && !/\/movies\//.test(f.path) && !skip(f));
  sec.hidden = !figs.length;
  if (figs.length) figCards(box, figs, j, 'r');
}
// a finished job the Studio opens (web/studio.js ?load=<job>): it holds a map or an atomic model
const STUDIO_MODEL_TYPES = ['FitModel', 'ModelFromSequence', 'Structor', 'RefineModel', 'ModelValidate', 'Interfaces'];
function studioable(j) {
  if (!j || j.status !== 'finished') return false;
  const h = (types[j.type] || {}).holds || [];
  return h.includes('map') || h.includes('model') || STUDIO_MODEL_TYPES.includes(j.type) || (j.type === 'PlaceMolecules' && !(j.summary && j.summary.kind === 'spa'));   // (placed molecules: tomograms - micrographs stay on the job's page)
}
// a model job's interfaces (the Interfaces button of the model page): its newest Model interfaces job, else the form for one
function interfacesOf(j) {
  const id = typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
  const mine = jobs.filter(x => x.type === 'Interfaces' && (x.inputs || []).includes(j.name) && !['failed', 'cancelled'].includes(x.status));
  if (mine.length) return showJob(mine.sort((a, b) => (a.id || 0) - (b.id || 0))[mine.length - 1].name);
  return jobForm('Interfaces', {model_job: id});
}
// a model job's ligands (the Ligands button of the model page): its newest Ligand report job, else the form for one
function ligandsOf(j) {
  const id = typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
  const mine = jobs.filter(x => x.type === 'LigandReport' && (x.inputs || []).includes(j.name) && !['failed', 'cancelled'].includes(x.status));
  if (mine.length) return showJob(mine.sort((a, b) => (a.id || 0) - (b.id || 0))[mine.length - 1].name);
  return jobForm('LigandReport', {models: [id]});
}
// a model job's unexplained density (the Unexplained button of the model page): its newest Find unexplained density job, else its form
function unexplainedOf(j) {
  const id = typeof j.id === 'number' ? j.id : parseInt(j.name, 10);
  const mine = jobs.filter(x => x.type === 'UnexplainedDensity' && (x.inputs || []).includes(j.name) && !['failed', 'cancelled'].includes(x.status));
  if (mine.length) return showJob(mine.sort((a, b) => (a.id || 0) - (b.id || 0))[mine.length - 1].name);
  return jobForm('UnexplainedDensity', {model_job: id});
}
// the data stage: what the job made, first
// the job type's page shows each stage's results as it runs (the rule book's ui.build_view, served with the job types)
const hasBuildView = j => !!((((types[j.type] || {}).rules || {}).ui) || {}).build_view;
function renderStage(j) {
  const st = $('#stage');
  if (viewer) { viewer.dispose(); viewer = null; }
  if (st && st._tmOff) { try { st._tmOff(); } catch (e) {} }      // (a TemplateMatch page here before: its listeners end)
  // an import's stand-ins without micrographs here (importinfo.py: the payload's `imported`): what they hold, in words
  const standIn = j.status === 'finished' && j.imported && j.imported.kind !== 'error' && !j.imported.show_panel;
  // a job of a type this version does not have (the payload's `unavailable`): its numbers and figures, its files below;
  // no type page (explorer, gallery) of its own
  if (j.unavailable) return stageNumbers(st, j);
  if (j.type === 'Import' && standIn) return stageStandIn(st, j);           // web/pages.js
  if (j.type === 'Import') return stageImport(st, j);
  if (j.type === 'DownloadEMPIAR' && window.CelerisEmpiar && j.status !== 'queued')    // web/empiar.js: progress, the entry's metadata
    return CelerisEmpiar.mount(st, {job: j, api, alive: () => current === j.name && document.contains(st), reload: async () => { await load(); showJob(j.name, false); }});
  if (j.type === 'ManualPick' && window.CelerisPicker) return CelerisPicker.mount(st, {job: j, api, file, css, theme: THEME()});
  if (j.type === 'Pick' && ['waiting', 'queued'].includes(j.status)) return stageSize(st, j);
  if (j.type === 'Curate' && ['waiting', 'finished'].includes(j.status)) return stageCurate(st, j);
  if (j.type === 'Starred' && window.CelerisStarred && j.status === 'finished') return CelerisStarred.mount(st, {job: j, api, open: async n => { await load(); showJob(n); }});   // web/stars.js
  if (j.type === 'ReviewPicks' && window.CelerisReview && ['waiting', 'finished'].includes(j.status)) return CelerisReview.mount(st, {job: j, api, file, css, theme: THEME(), reload: async () => { await load(); showJob(j.name, false); }});
  if (['DeepPick', 'FilamentNet'].includes(j.type) && j.status !== 'queued') return stageMicPanel(st, j);   // its picks / filaments, as a Pick job's - also while it runs (Live)
  if (j.type === 'FilamentPick' && window.CelerisFilaments && ['waiting', 'finished'].includes(j.status)) return CelerisFilaments.mount(st, {job: j, api, file, css, theme: THEME(), reload: async () => { await load(); showJob(j.name, false); }});
  // web/tm.js: one page while the job runs (a Live session's stays running) and after - the micrographs as they are
  // searched, the threshold, the 3D view, the ice layer and the picks' orientations
  if (j.type === 'TemplateMatch' && window.CelerisTM && j.status !== 'queued') {
    // The page belongs to the project it was opened for: its requests go there (api.bound), and it ends when the tab
    // shows another job or another project. What it asks for later (the page again when the job ends, a new job
    // opened after Apply) happens only while it is still the page shown.
    // (here: this mount, of this job in this project, still on the page - the stage drawn again is another mount)
    const root = PROJECT, pg = pageGen, mt = st._tmGen = (st._tmGen || 0) + 1, here = () => pg === pageGen && current === j.name && PROJECT === root && document.contains(st) && st._tmGen === mt;
    const bound = typeof api.bound === 'function' ? api.bound() : api;
    return CelerisTM.mount(st, {job: j, api: bound, project: root, angPost: typeof angPost === 'function' ? angPost : undefined, mics: () => micsOf(j.name, {call: bound, project: root}), forget: () => forgetMicsKey(ofProject(j.name, root)),
      file, css, theme: THEME, plotLayout, charts: chartSpec, chartColour, setKpis: k => { if (here()) setKpis(k, st); }, alive: here,
      reload: async () => { await load(); if (here()) showJob(j.name, false); }, open: async n => { await load(); if (here()) showJob(n); },
      // (the head first: asked while the page's load is under way it waits for it and runs on the payload then drawn -
      // asked after the job list, a newer payload drawn meanwhile ended this mount and the head was never asked)
      changed: async () => { if (here()) refreshJobHead(j, root, here); await load(); }});
  }
  if (j.type === 'MapScore' && j.status === 'finished' && window.CelerisMapScore) return CelerisMapScore.mount(st, {job: j, api, css, theme: THEME(), plotLayout, open: async n => { await load(); showJob(n); }});
  if (j.type === 'Projections' && j.status === 'finished' && window.CelerisProjections)      // web/projections.js: the gallery
    return CelerisProjections.mount(st, {job: j, file, withProject, theme: THEME(), plotLayout, jobForm});
  if (j.type === 'HelicalSymmetry' && j.status === 'finished' && window.CelerisHelSym)        // web/helsym.js: the choice, every method's candidates, a tab per method
    return CelerisHelSym.mount(st, {job: j, file, theme: THEME(), plotLayout, openViewer, jobForm, suggest: suggestionsFor, api,
      reload: async () => { await load(); showJob(j.name, false); }, open: async n => { await load(); showJob(n); }});
  if (j.type === 'HelicalSearch' && j.status === 'finished' && window.CelerisHelSearch) return CelerisHelSearch.mount(st, {job: j, file, theme: THEME(), plotLayout, openViewer, jobForm, suggest: suggestionsFor, api,
    reload: async () => { await load(); showJob(j.name, false); }, open: async n => { await load(); showJob(n); }});
  if (j.type === 'HelicalScan' && j.status === 'finished' && window.CelerisHelScan)          // web/helscan.js: candidates, Choose…, lattice starts
    return CelerisHelScan.mount(st, {job: j, file, api, jobForm, drawFigure, reload: async () => { await load(); showJob(j.name, false); }});
  if (j.type === 'HelicalIndex' && j.status === 'finished' && window.CelerisHelSpectra)     // web/helspectra.js: layer lines, index, Choose…
    return CelerisHelSpectra.mountIndex(st, {job: j, api, jobForm, openViewer, suggest: suggestionsFor,
      reload: async () => { await load(); showJob(j.name, false); }, open: async n => { await load(); showJob(n); }});
  if (j.type === 'ParticleCurve' && j.status === 'finished' && window.CelerisParticleCurve) return CelerisParticleCurve.mount(st, {job: j, drawFigure});
  if (j.type === 'AttributeGains' && j.status === 'finished' && window.CelerisGainAttr)          // web/gainattr.js: steps beside the figure
    return CelerisGainAttr.mountStage(st, {job: j, drawFigure, open: async n => { await load(); showJob(n); }});
  if (j.type === 'BestMicrographs' && j.status === 'finished' && window.CelerisBestMics)       // web/bestmics.js
    return CelerisBestMics.mount(st, {job: j, api, css, theme: THEME, plotLayout, withProject, open: async n => { await load(); showJob(n); }, reload: async () => { await load(); showJob(j.name, false); }});
  if (j.type === 'StatePathway' && j.status === 'finished' && window.CelerisPathway)   // web/statepath.js: landscape, states, route
    return CelerisPathway.mount(st, {job: j, file, api, withProject, theme: THEME(), plotLayout, openViewer, getViewer: () => viewer, drawFigure, gallery: () => stageGallery(st, j),
      reload: async () => { await load(); showJob(j.name, false); }, open: async n => { await load(); showJob(n); },
      form: (type, params) => jobForm(type, params)});
  if (window.CelerisLatent && CelerisLatent.wants(j)) return stageLatent(st, j);        // web/latent.js: the volume explorer
  if (j.type === 'ModelMorph' && j.status === 'finished' && window.CelerisMorph)     // web/morphview.js: the model along the motion
    return CelerisMorph.mount(st, {job: j, file, api, openViewer, getViewer: () => viewer, drawFigure, open: async n => { await load(); showJob(n); }});
  if (['FitModel', 'ModelFromSequence', 'Structor', 'RefineModel', 'ModelValidate'].includes(j.type) && j.status === 'finished' && window.CelerisModelReport)     // web/modelreport.js
    return CelerisModelReport.mount(st, {job: j, file, api, theme: THEME(), plotLayout, openViewer, getViewer: () => viewer, jobForm, drawFigure,
      buildView: hasBuildView(j), refresh: () => load(), open: async n => { await load(); showJob(n); }, jobs: () => jobs, route: window.CelerisRoute, withProject,
      warm: {map: () => prefetchMapView(j)}, interfaces: j.type !== 'ModelValidate' && types.Interfaces ? () => interfacesOf(j) : null,
      ligands: types.LigandReport ? () => ligandsOf(j) : null, unexplained: types.UnexplainedDensity ? () => unexplainedOf(j) : null});
  if (hasBuildView(j) && j.status === 'running' && window.CelerisStructorView)    // web/structorview.js: each stage's results as the job runs
    return CelerisStructorView.mount(st, {job: j, api, file, running: true, alive: () => current === j.name && document.contains(st), reload: async () => { await load(); showJob(j.name, false); }});
  if (j.type === 'Interfaces' && j.status === 'finished' && window.CelerisInterfaces)     // web/interfaces.js: the model, its surface, the interfaces
    return CelerisInterfaces.mount(st, {job: j, file, api, openViewer, getViewer: () => viewer, drawFigure, open: async n => { await load(); showJob(n); }});
  if (j.type === 'LigandReport' && j.status === 'finished' && window.CelerisLigands)     // web/ligands.js: the ligands, their evidence, the batch table
    return CelerisLigands.mount(st, {job: j, file, api, withProject, openViewer, getViewer: () => viewer, jobs: () => jobs, open: async n => { await load(); showJob(n); }});
  if (j.type === 'PlaceMolecules' && j.status === 'finished' && window.CelerisPlaceMol)     // web/placemol.js: molecules at their poses in their tomograms
    return CelerisPlaceMol.mount(st, {job: j, api, withProject, file, drawFigure, open: async n => { await load(); showJob(n); }});
  if (j.type === 'UnexplainedDensity' && j.status === 'finished' && window.CelerisUnexplained)     // web/unexplained.js: the blobs, the z map with the model
    return CelerisUnexplained.mount(st, {job: j, file, openViewer, getViewer: () => viewer, open: async n => { await load(); showJob(n); }});
  const maps = mapFiles(j);
  if (window.CelerisTomo && CelerisTomo.wants(j))                // web/tomoview.js: tilt series, tomograms, 3D picks
    return CelerisTomo.mount(st, {job: j, api, file, css, theme: THEME, plotLayout, withProject, setKpis: k => setKpis(k, st), alive: () => current === j.name && document.contains(st),
      open: async n => { await load(); showJob(n); }, jobForm, mapPage: isMapJob(j.type) && maps.length ? el => stageVolume(el, j, maps) : null,
      runStrip: () => runStrip(j), tabHidden, reload: async () => { await load(); showJob(j.name, false); }});     // (a running job: its run strip, the page again when it ends)
  if (j.status === 'queued') return stageQueued(st, j);
  if (j.type === 'ImportParticles') return stageImportParticles(st, j);       // web/pages.js: phases, the jobs it made
  if (j.type === 'ExportParticles' && j.status === 'finished') return stageExportParticles(st, j);     // web/pages.js
  if (j.type === 'Extract' && standIn && j.imported.kind === 'imported_extract') return stageImportedParticles(st, j);   // web/pages.js
  if (j.type === 'MotionCtf' && standIn && j.imported.kind === 'standin_motionctf') return stageStandIn(st, j);
  if (j.type === 'Extract' && j.status !== 'queued') return stageExtract(st, j);
  if (MOVIEJOBS.includes(j.type) && j.status !== 'queued') return stageMicPanel(st, j);
  if (j.type === 'Denoise' && j.status !== 'queued' && (j.params || {}).micrographs) return stageMicPanel(st, j);   // denoise.py: raw / denoised
  if (j.type === 'ImportMicrographs' && j.status === 'finished') {      // importmics.py: the panel of the MotionCtf job it made
    const mc = jobs.find(x => x.name === (j.summary || {}).micrographs_job);     // (this page's name: the server
    if (mc) return stageMicPanel(st, Object.assign({}, mc, {name: j.name}));     // answers for its MotionCtf, micview._mc_job)
  }
  if (j.type === 'ExportPicks' && j.status === 'finished') return stageExportPicks(st, j);     // web/pages.js: files + steps
  if (j.type === 'ImportPicks' && ['waiting', 'finished'].includes(j.status)) return stageImportPicks(st, j);   // web/pages.js
  if (j.status === 'running') return stageLive(st, j);
  // a stopped / failed job's last kept iteration (lastiter.py): its classes to look at and select from, or its maps
  const li = j.last_iteration;
  if (li && li.kind === '2d' && j.type === 'Class2D') return stageGallery(st, j);
  if (li && li.kind === '3d' && (li.maps || []).length) return stageVolume(st, j, li.maps.map(path => ({path})));
  if (j.type === 'Select' && j.status === 'finished' && !selectOfClasses(j)) return stageSelection(st, j);     // by values, a map score, views
  if ((CLASSJOBS.includes(j.type) || (j.summary || {}).class_table) && !['running', 'queued', 'cancelled', 'failed'].includes(j.status)) return stageGallery(st, j);
  if (j.type === 'ClassAverages' && j.status === 'finished') return stageGallery(st, j);   // the classes zoomable as a 2D classification's
  if (isMapJob(j.type) && maps.length) return stageVolume(st, j, maps);
  if (j.movie_files && j.movie_files.length) return stageMics(st, j);
  if (j.type === 'CtfRefine' && j.status === 'finished' && ((j.summary || {}).optics || {}).aberrations) return stageCtfRefine(st, j);
  stageNumbers(st, j);
}
// the volume explorer (web/latent.js) of a Modes3D / ModeMaps job, with the way to its map files and its cluster maps
function stageLatent(st, j) {
  const maps = mapFiles(j), alive = () => current === j.name && document.contains(st);
  const drop = () => { if (viewer) { viewer.dispose(); viewer = null; } };
  const back = () => { drop(); stageLatent(st, j); };
  const opts = {job: j, api, withProject, alive, open: async n => { await load(); showJob(n); }, own: v => { viewer = v; },
    mapPage: maps.length ? () => {
      drop(); stageVolume(st, j, maps);
      const b = document.createElement('div'); b.className = 'lx-back';
      b.innerHTML = '<button type="button" class="quiet">← Volume explorer</button>'; st.prepend(b); b.firstChild.onclick = back;
    } : null,
    classMaps: list => { drop(); openViewer(st, j, list, {compare: 'all', back, backLabel: 'Volume explorer'}); }};
  return CelerisLatent.mount(st, opts);
}
// a job's map files for the map page (no half maps, local-resolution values, masks of a refinement ...); the locally
// filtered map (localres_filtered.mrc) is one of them
const mapFiles = j => j.files.filter(f => /\.mrc$/.test(f.path) && !/half[12]|localres\.mrc$|nu_cutoff|local_reg_res|fsc_directional|_frames|_f\d+\.mrc$/.test(basename(f.path))
  && (j.type === 'MaskCreate' || !/(^|_)mask\.mrc$/.test(basename(f.path))));
// Curate and the Live gate (livedyn.js): a phase shift can be zero, so an empty bound is null.
const emptyCurateLimit = key => key.endsWith('_phase_shift_deg') ? null : 0;
// Curate micrographs (curate.py): go through the micrographs with the limits' verdict shown, keep or reject any by
// hand (K / R; U: back to the limits), then confirm - the button says how many are kept and rejected
async function stageCurate(st, j) {
  st.className = 'stage';
  st.innerHTML = skeleton('Loading the micrographs');
  let d;
  try { d = await api('/api/project/curate?job=' + encodeURIComponent(j.name)); } catch (e) { st.innerHTML = `<div class="warn err">${esc(e.message)}</div>`; return; }
  if (current !== j.name) return;
  // a Live session's micrograph gate (curate.is_live): editable at any time, each change applied at once - no Confirm
  const live = !!d.live && d.mode !== 'panel', open_ = d.status === 'waiting' || live, rows = d.rows, mc = d.micrographs;
  let filt = 'all', idx = 0, stat = d.columns.includes('ctf_fit_a') ? 'ctf_fit_a' : d.columns[0];
  let lp = 20; try { lp = +(localStorage.getItem('celeris-lowpass') ?? 20); } catch (e) {}
  const verdict = r => r.yours === null || r.yours === undefined ? r.by_limits : r.yours;
  const view = () => rows.filter(r => filt === 'all' || (filt === 'kept' && verdict(r)) || (filt === 'rejected' && !verdict(r)) || (filt === 'yours' && r.yours != null)
    || (filt === 'limits' && !r.by_limits) || (filt === 'starred' && window.CelerisStars && CelerisStars.has(r.stem)));
  const LIMS = [['ctf_fit_a', 1, 'CTF fit worse than', 'Å', 1, 'max_ctf_fit_a'], ['defocus_a', 0, 'defocus from', 'µm', 1e4, 'min_defocus_a'],
    ['defocus_a', 1, 'to', 'µm', 1e4, 'max_defocus_a'], ['astigmatism_a', 1, 'astigmatism over', 'Å', 1, 'max_astigmatism_a'],
    ['ctf_score', 0, 'CTF score under', '', 1, 'min_ctf_score'], ['ctf_rings', 0, 'Thon rings under', '', 1, 'min_ctf_rings'], ['ctf_tilt_deg', 1, 'ice tilt over', '°', 1, 'max_ctf_tilt_deg'],
    ['phase_shift_deg', 0, 'phase shift from', '°', 1, 'min_phase_shift_deg'], ['phase_shift_deg', 1, 'to', '°', 1, 'max_phase_shift_deg'],
    ['drift_a', 1, 'drift over', 'Å', 1, 'max_drift_a'], ['local_rms_a', 1, 'local motion over', 'Å', 1, 'max_local_rms_a'],
    ['ice_a', 0, 'ice thinner than', 'Å', 1, 'min_ice_a'], ['ice_a', 1, 'ice thicker than', 'Å', 1, 'max_ice_a'],
    ['ice_ring', 1, 'water ring over', '%', 1, 'max_ice_ring']];
  st.innerHTML = `<div class="cur">
    <div class="curbar">
      <div class="curk" id="curk"></div>
      <span class="seg" role="group" aria-label="show">${[['all', 'all'], ['kept', 'kept'], ['rejected', 'rejected'], ['limits', 'outside the limits'], ['yours', 'changed by you'], ...(window.CelerisStars ? [['starred', '★ starred']] : [])].map(([k, l]) => `<button data-f="${k}" class="${k === filt ? 'on' : ''}">${l}</button>`).join('')}</span>
      <span class="grow"></span>
      ${open_ ? `<button class="quiet" id="curclr" title="every micrograph you kept or rejected by hand back to the limits' verdict">Clear my choices</button><button class="quiet" id="curnolim" title="turn every limit off: with your choices cleared too, every micrograph is kept">Clear all limits</button>` : ''}
      ${live ? `<span class="curlive" title="the Live session's micrograph gate: the picking job reads its verdicts on every pass - limits and your choices apply at once to every micrograph (those not picked yet are picked or left out; particles of micrographs left out later are not classified)">● live: changes apply at once</span>` : open_ ? `<button class="you" id="curok"></button>` : d.mode === 'panel' ? `<button id="curpanel" title="its limits and the micrographs kept or left out by hand are those of this job's micrograph panel: change them there">Open ${esc(mc.slice(0, 3))}'s micrograph panel</button>` : `<button id="curre" title="change the micrographs again (while no job that uses it has started)">Open again</button>`}
    </div>
    <div class="curlim">${open_ ? `<b>Limits</b> <span class="muted">${live ? 'applied at once to every micrograph; your choice wins' : 'propose; your choice wins'}</span>` + LIMS.map(([c, i, lab, u, sc, key]) => d.columns.includes(c) ? `<label>${lab} <input type="number" step="any" data-k="${key}" data-s="${sc}" value="${d.limits[c][i] == null ? '' : +(d.limits[c][i] / sc).toPrecision(4)}" placeholder="none"> ${u}</label>` : '').join('')
      : d.mode === 'panel' ? `<span class="muted">${esc(j.name)} follows the micrograph panel of ${esc(mc)} (the Live micrograph gate): ${d.kept.toLocaleString()} micrographs pass now, ${d.rejected.toLocaleString()} are left out (${d.by_you} by hand there). Limits changed there apply at once to the micrographs not picked yet.</span>`
      : `<span class="muted">${esc(j.name)} is confirmed: ${d.kept.toLocaleString()} micrographs kept, ${d.rejected.toLocaleString()} rejected (${d.by_you} by you).</span>`}</div>
    <div class="curgrid">
      <div class="curleft">
        <div class="curview"><canvas id="curc" aria-label="micrograph"></canvas><img id="curps" alt="power spectrum and fitted CTF"></div>
        <div class="curnav">
          <button id="curp" title="previous (←)">‹</button><span id="curcap" class="muted"></span><button id="curn" title="next (→ or Space)">›</button>
          <span class="grow"></span>
          ${open_ ? `<button class="go" id="curkeep" title="keep this micrograph (K)">Keep (K)</button><button class="badb" id="currej" title="reject this micrograph (R)">Reject (R)</button><button class="quiet" id="curund" title="back to the limits' verdict (U)">Limits (U)</button>` : ''}
          <label class="lp"><span>Low-pass</span><input type="range" id="curlp" min="0" max="40" step="1"><b id="curlpv"></b></label>
        </div>
        <div id="curmdc" class="curmdc"></div>
        <div id="curwhy" class="curwhy"></div>
      </div>
      <div class="curright">
        <div class="vcard"><div class="curst"><b>Each micrograph</b><select id="curstat">${d.columns.map(c => `<option value="${c}" ${c === stat ? 'selected' : ''}>${esc(d.labels[c])}</option>`).join('')}</select><span class="muted">click a point to open it</span></div><div id="curplot" class="vplot"></div></div>
        <div class="curlist" id="curlist" role="listbox" aria-label="micrographs"></div>
      </div>
    </div></div>`;
  const counts = () => {
    const k = rows.filter(verdict).length, y = rows.filter(r => r.yours != null).length;
    const fl = rows.filter(r => r.flag && verdict(r)).length;      // kept although flagged (curate.FLAGS)
    $('#curk').innerHTML = `<b>${k.toLocaleString()}</b> kept · <b>${(rows.length - k).toLocaleString()}</b> rejected <span class="muted">of ${rows.length.toLocaleString()}${y ? ` · ${y} decided by you` : ''}</span>`
      + (fl ? ` <span class="muted" title="${esc(d.flag_note || 'kept: a limit leaves them out')}">· ${fl.toLocaleString()} flagged, kept</span>` : '');
    if ($('#curok')) $('#curok').textContent = `Confirm: keep ${k.toLocaleString()}, reject ${(rows.length - k).toLocaleString()}`;
  };
  const fv = (c, v) => v == null ? '–' : c === 'defocus_a' ? (v / 1e4).toFixed(2) + ' µm' : (+v).toFixed(Math.abs(v) >= 100 ? 0 : 2) + (c.endsWith('_a') ? ' Å' : c.endsWith('_deg') ? '°' : '');
  const chipOf = r => r.yours != null ? `<span class="cchip ${r.yours ? 'k' : 'r'}">${r.yours ? 'kept' : 'rejected'} by you</span>` : `<span class="cchip ${r.by_limits ? 'k' : 'r'} lim">${r.by_limits ? 'kept' : 'rejected'}</span>`;
  const list = () => {
    const v = view();
    $('#curlist').innerHTML = v.map(r => `<div class="crow ${r === rows[idx] ? 'on' : ''} ${verdict(r) ? '' : 'out'}" data-i="${rows.indexOf(r)}" role="option" aria-selected="${r === rows[idx]}">
      <span class="cn">${rows.indexOf(r) + 1}</span><span class="cs" title="${esc(r.stem)}">${window.CelerisStars ? CelerisStars.mark(r.stem) : ''}${esc(r.stem)}</span><span class="cv">${fv(stat, r[stat])}</span>${chipOf(r)}</div>`).join('') || '<div class="muted" style="padding:10px">None.</div>';
    $('#curlist').querySelectorAll('.crow').forEach(e => e.onclick = () => show(+e.dataset.i));
    const on = $('#curlist .crow.on'); if (on) on.scrollIntoView({block: 'nearest'});
  };
  let P = null;
  const plot = async () => {
    P = P || await CelerisPlots.plotly();
    const T = THEME(), x = rows.map((_, i) => i + 1), y = rows.map(r => r[stat]);
    const col = rows.map(r => verdict(r) ? css('--s1') : css('--bad'));
    const li = d.limits[stat] || [null, null], shapes = li.filter(v => v != null).map(v => ({type: 'line', xref: 'paper', x0: 0, x1: 1, y0: v, y1: v, line: {color: css('--you'), width: 1, dash: 'dash'}}));
    shapes.push({type: 'line', x0: idx + 1, x1: idx + 1, yref: 'paper', y0: 0, y1: 1, line: {color: T.ink3, width: 1}});
    P.react($('#curplot'), [{type: 'scattergl', mode: 'markers', x, y, marker: {color: col, size: 6, line: {width: rows.map(r => r.yours != null ? 1.5 : 0), color: T.ink}},
        customdata: rows.map(r => r.stem), hovertemplate: '%{x}: %{y}<br>%{customdata}<extra></extra>'}],
      plotLayout(T, '', {height: 230, margin: {l: 52, r: 10, t: 8, b: 30}, showlegend: false, shapes,
        xaxis: {title: {text: 'micrograph', standoff: 2}}, yaxis: {title: {text: d.labels[stat], standoff: 4}}}),
      {displaylogo: false, responsive: true, displayModeBar: false});
    $('#curplot').removeAllListeners && $('#curplot').removeAllListeners('plotly_click');
    $('#curplot').on('plotly_click', ev => show(ev.points[0].pointIndex));
  };
  let det = null, img = null, cur = '';
  let curMd = null;                                  // the grey-level controls (web/micdisplay.js), made with the page
  // the micrograph tools (web/mictools.js): measure, zoom (finer previews when zoomed in), scale bar, save image
  const MT = window.CelerisMicTools ? CelerisMicTools.attach({el: $('#curc'), key: () => mc + ':' + cur, name: () => [mc, cur],
    apix: () => det && det.apix && det.shape && img ? det.apix * det.shape[1] / img.naturalWidth : 0,
    full: () => cur ? {job: mc, stem: cur, lowpass: lp} : null, fullWidth: () => det && det.shape ? det.shape[1] : 0,
    hires: s => { const stem = cur, im = new Image(); im.onload = () => { if (cur === stem) { img = im; draw(); } }; im.src = withProject(`/api/project/micraw.png?job=${encodeURIComponent(mc)}&stem=${encodeURIComponent(stem)}&size=${s}`); }}) : null;
  const draw = () => {
    const c = $('#curc'); if (!c || !img) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const px = det && det.apix && det.shape ? det.apix * det.shape[1] / W : 0, sigma = lp && px ? 0.1874 * lp / px : 0;
    const r = CelerisMicDisplay.draw(c, img, {width: W, height: H, sigma, flatPx: CelerisMicDisplay.flatSigma(px, 0)});   // (web/micdisplay.js)
    if (curMd) curMd.update(r);
  };
  let starC = null;
  const show = i => {
    if (!rows.length) return;
    idx = Math.max(0, Math.min(rows.length - 1, i));
    if (starC) starC.update();
    const r = rows[idx], q = `job=${encodeURIComponent(mc)}&stem=${encodeURIComponent(r.stem)}`;
    $('#curcap').textContent = `${idx + 1} of ${rows.length} · ${r.stem}`;
    $('#curwhy').innerHTML = `${chipOf(r)} ${r.reason ? `<span class="muted">outside the limits: ${esc(r.reason.split(', ').map(c => c === 'ctf_failed' && r.ctf_failed_why ? r.ctf_failed_why : (d.labels[c] || c).replace(/ \(.*\)$/, '')).join(', '))}</span>` : '<span class="muted">within the limits</span>'}${r.flag ? ` <span class="muted" title="flagged, not left out: a limit on it leaves it out">· flagged: ${esc(r.flag.split(', ').map(c => (d.labels[c] || c).replace(/ \(.*\)$/, '')).join(', '))}</span>` : ''}
      <span class="cstats">${d.columns.map(c => `<span><span class="muted">${esc((d.labels[c] || c).replace(/ \(.*\)$/, ''))}</span> ${fv(c, r[c])}</span>`).join('')}</span>`;
    if (cur !== r.stem) {
      cur = r.stem; det = null;
      const ps = MT ? MT.previewSize() : 1024;           // (zoomed in: a finer preview)
      const im = new Image(); im.onload = () => { if (cur === r.stem) { img = im; draw(); } }; micNote($('#curc'), mc, r.stem, im, () => cur === r.stem);
      CelerisMicImg.show(im, withProject('/api/project/micraw.png?' + q + (ps > 1024 ? '&size=' + ps : '')), 'curate');
      $('#curps').src = withProject('/api/project/ps.png?' + q);
      api('/api/project/micdetail?' + q).then(x => { if (cur === r.stem) { det = x; draw(); } }).catch(() => {});
      micAhead(mc, view().map(x => x.stem), r.stem, 'curate', true);     // the next ones (web/micimg.js)
    }
    list(); plot();
  };
  const step = k => { const v = view(), at = v.indexOf(rows[idx]); const n = at < 0 ? v.find(r => rows.indexOf(r) > idx) : v[at + k]; if (n) show(rows.indexOf(n)); };
  const decide = async keep => {
    if (!open_) return;
    const r = rows[idx]; r.yours = keep;
    counts(); list(); plot();
    try { await api('/api/project/curate/decide', {job: j.name, movie_ids: [r.movie_id], keep}); } catch (e) { alert(e.message); }
    if (keep !== null) step(1);
  };
  const reload = x => { d = x; d.rows.forEach((r, i) => Object.assign(rows[i], r)); counts(); list(); plot(); show(idx); };
  st.querySelectorAll('.curbar [data-f]').forEach(b => b.onclick = () => { filt = b.dataset.f; st.querySelectorAll('.curbar [data-f]').forEach(x => x.classList.toggle('on', x === b)); list(); });
  $('#curstat').onchange = e => { stat = e.target.value; list(); plot(); };
  $('#curp').onclick = () => step(-1); $('#curn').onclick = () => step(1);
  const lpText = () => { $('#curlp').value = lp; $('#curlpv').textContent = lp ? lp + ' Å' : 'off'; };
  lpText(); $('#curlp').oninput = e => { lp = +e.target.value; lpText(); try { localStorage.setItem('celeris-lowpass', lp); } catch (er) {} draw(); };
  curMd = CelerisMicDisplay.controls($('#curmdc'), draw);
  if (open_) {
    $('#curkeep').onclick = () => decide(true); $('#currej').onclick = () => decide(false); $('#curund').onclick = () => decide(null);
    // the whole review back to the limits (your choices) / no limits at all: one request each, not one click per micrograph
    $('#curclr').onclick = async () => {
      const mine = rows.filter(r => r.yours != null);
      if (!mine.length) return alert('You have not kept or rejected any micrograph by hand.');
      if (!await ask(`Clear your choice on ${mine.length.toLocaleString()} micrograph${mine.length > 1 ? 's' : ''}? They go back to the limits' verdict.`, {ok: 'Clear'})) return;
      try { await api('/api/project/curate/decide', {job: j.name, movie_ids: mine.map(r => r.movie_id), keep: null}); mine.forEach(r => { r.yours = null; }); counts(); list(); plot(); show(idx); }
      catch (e) { alert(e.message); }
    };
    $('#curnolim').onclick = async () => {
      const keys = [...st.querySelectorAll('.curlim input[data-k]')].filter(i => i.value !== '').map(i => i.dataset.k);
      const mine = rows.filter(r => r.yours != null);
      if (!keys.length && !mine.length && rows.every(r => r.by_limits)) return alert('No limit is set and no choice is yours: every micrograph is kept.');
      if (!await ask(`Turn off every limit${mine.length ? ` and clear your choice on ${mine.length.toLocaleString()} micrographs` : ''}? Every micrograph is then kept until you reject it.`, {ok: 'Clear all'})) return;
      try {
        if (mine.length) { await api('/api/project/curate/decide', {job: j.name, movie_ids: mine.map(r => r.movie_id), keep: null}); mine.forEach(r => { r.yours = null; }); }
        const x = await api('/api/project/curate/limits', {job: j.name, settings: {...Object.fromEntries(keys.map(k => [k, emptyCurateLimit(k)])), motion_outliers: false}});
        if (x) { reload(x); st.querySelectorAll('.curlim input[data-k]').forEach(i => { i.value = ''; }); } else { counts(); list(); plot(); show(idx); }
      } catch (e) { alert(e.message); }
    };
    st.querySelectorAll('.curlim input').forEach(inp => inp.onchange = async () => {
      const v = inp.value === '' ? emptyCurateLimit(inp.dataset.k) : +inp.value * +inp.dataset.s;
      try { reload(await api('/api/project/curate/limits', {job: j.name, settings: {[inp.dataset.k]: v}})); } catch (e) { alert(e.message); }
    });
    if ($('#curok')) $('#curok').onclick = async () => {
      const k = rows.filter(verdict).length;
      if (!await ask(`Keep ${k.toLocaleString()} micrographs and reject ${(rows.length - k).toLocaleString()}? Jobs queued on ${j.name.slice(0, 3)} (picking) start then.`)) return;
      try { await api('/api/project/curate/confirm', {job: j.name}); await load(); showJob(j.name, false); } catch (e) { alert(e.message); }
    };
  } else if ($('#curpanel')) $('#curpanel').onclick = () => showJob(mc);
  else $('#curre').onclick = async () => { try { await api('/api/project/curate/reopen', {job: j.name}); await load(); showJob(j.name, false); } catch (e) { alert(e.message); } };
  const keys = ev => {
    if (current !== j.name || !document.body.contains(st)) { document.removeEventListener('keydown', keys); return; }
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(ev.target.tagName)) return;
    const f = {ArrowRight: () => step(1), ' ': () => step(1), ArrowLeft: () => step(-1), k: () => decide(true), a: () => decide(true), r: () => decide(false), x: () => decide(false), u: () => decide(null)}[ev.key.length === 1 ? ev.key.toLowerCase() : ev.key];
    if (f) { ev.preventDefault(); f(); }
  };
  document.addEventListener('keydown', keys);
  // stars (web/stars.js): ★ / S on the micrograph; the "★ starred" filter above
  starC = window.CelerisStars ? CelerisStars.attach({host: st.querySelector('.curview'), stem: () => rows[idx] ? rows[idx].stem : '', job: j.name, onChange: () => list()}) : null;
  counts();
  show(0);
}
// a scheduled job: what it waits for, what is queued after it, and the way to change or extend the plan
function stageQueued(st, j) {
  st.className = 'stage';
  const me = jobs.find(x => x.name === j.name) || j;
  const ins = (me.inputs || []).map(n => jobs.find(y => y.name === n)).filter(Boolean);
  const kids = jobs.filter(x => (x.inputs || []).includes(j.name)).sort((a, b) => a.id - b.id);
  const chip = x => `<button class="qchip" data-n="${esc(x.name)}">${icon(x.type)}<span><b>${esc((types[x.type] || {}).name || x.type)} ${esc(x.name.slice(0, 3))}</b>
      <span class="muted"><span class="dot ${esc(x.status)} ${x.status === 'running' ? 'pulse' : ''}"></span>${esc(x.status === 'finished' ? 'finished' : keyText(x))}</span></span></button>`;
  const pend = pendingInputs(me);
  const busyNow = queue.running.length > 0;
  st.innerHTML = `<div class="vcard qplan"><h3>Scheduled</h3>
      <p class="qnow">${pend.length ? `Runs when ${pend.map(x => `<b>${esc(x.name.slice(0, 3))}</b>`).join(' and ')} ${pend.length > 1 ? 'have' : 'has'} finished. Nothing to do until then: settings and inputs can still change.`
        : (me.summary || {}).review_hold ? 'Its inputs are ready, but it is held until you review its input: it does not start when a GPU is free.'
        : (me.summary || {}).gpu_wait ? `Its inputs are ready: it waits for ${esc(gpuWaitText(me.summary.gpu_wait))}.`
        : busyNow ? 'Its inputs are ready: it runs when the GPU is free.' : 'Its inputs are ready: it starts in a moment.'}</p>
      <div class="qflow"><div><div class="qh">Runs after</div>${ins.map(chip).join('') || '<span class="muted">nothing (no inputs)</span>'}</div>
        <div class="qarrow" aria-hidden="true">→</div><div><div class="qh">This job</div>${chip(me)}</div>
        <div class="qarrow" aria-hidden="true">→</div><div><div class="qh">Then</div>${kids.map(chip).join('') || '<span class="muted">nothing queued after it yet</span>'}
          <button class="quiet" id="qafter" style="margin-top:6px">+ Schedule a job after this…</button></div></div>
      <div class="qacts"><button id="qedit">Change settings or inputs…</button><button class="quiet" id="qcancel">Cancel this job</button></div></div>`;
  st.querySelectorAll('.qchip').forEach(b => b.onclick = () => showJob(b.dataset.n));
  $('#qafter').onclick = () => jobPicker(me);
  $('#qedit').onclick = () => jobForm(j.type, formParams(j), j.name);
  $('#qcancel').onclick = async () => { try { await api('/api/project/cancel', {job: j.name, rev: j.edit_rev}); await load(); showJob(j.name, false); } catch (e) { alert(e.message); } };
}
// a job without a page of its own (no map, classes or micrographs): its numbers, so they are not only under Settings
// CtfRefine: the aberrations measured (the phases as a figure, the numbers beside it, what the jobs downstream get);
// the defocus figure goes to the results
function stageCtfRefine(st, j) {
  const s = j.summary, o = s.optics, r = o.aberrations, ap = r.applied || {};
  const hero = j.files.find(f => /aberrations\.png$/.test(f.path));
  j._heroFigs = hero ? [hero.path] : [];
  const n = (v, d = 3) => (typeof v === 'number' ? (v >= 0 ? '+' : '') + v.toFixed(d) : '–');
  const pct = v => (typeof v === 'number' ? v.toFixed(3) + ' %' : '–');
  const state = on => `<span style="color:var(${on ? '--data' : '--ink3'})">${on ? 'applied' : 'measured'}</span>`;
  const row = (name, val, gain, on, title = '') => `<tr title="${esc(title)}"><td>${name}</td><td>${val}</td><td>${pct(gain)}</td><td>${state(on)}</td></tr>`;
  const many = r.groups.length > 1, G = r.groups.slice().sort((a, b) => b.particles - a.particles), big = G[0];
  const rows = [
    row(`Beam tilt${many ? ` (group of most particles, ${big.particles.toLocaleString()})` : ''}`, `${n(big.tilt_x_mrad)}, ${n(big.tilt_y_mrad)} mrad`, big.tilt_gain_pct, ap.tilt, 'x, y; axial coma'),
    row(`Trefoil${many ? ' (same group)' : ''}`, `${big.trefoil_rad.toFixed(2)} rad, ${big.trefoil_angle_deg.toFixed(0)}°`, big.trefoil_gain_pct, ap.trefoil, `phase at ${r.res_a} Å, angle of the pattern`),
    row('Spherical aberration', `${n(r.spherical.cs_error_mm)} mm`, r.spherical.gain_pct, ap.even, `the error of the microscope's Cs; ${r.spherical.rad} rad at ${r.res_a} Å`),
    row('4th-order astigmatism', `${r.astig4.rad.toFixed(2)} rad, ${r.astig4.angle_deg.toFixed(0)}°`, r.astig4.gain_pct, ap.even, `phase at ${r.res_a} Å, angle of the pattern`),
    row('Tetrafoil', `${r.tetrafoil.rad.toFixed(2)} rad, ${r.tetrafoil.angle_deg.toFixed(0)}°`, r.tetrafoil.gain_pct, ap.even, `phase at ${r.res_a} Å, angle of the pattern`),
    row('Magnification anisotropy', `${r.magnification.anisotropy_pct.toFixed(3)} %, axis ${r.magnification.axis_deg.toFixed(0)}°`, r.magnification.gain_pct, ap.mag, 'difference of the two principal magnifications'),
    row('Magnification scale', `${n(r.magnification.scale_pct)} %`, null, ap.mag, 'isotropic: shown, a change of the pixel size'),
  ];
  const M = r.magnification.matrix;
  const nums = numRows(s, new Set(['beam_tilt_mrad', 'beam_tilt_groups', 'mag_anisotropy_pct', 'cs_error_mm', 'optics_corrected', 'optics_fit_gain_pct']));
  st.className = 'stage';
  st.innerHTML = `<div class="hero numhero">
    <div class="panel nfig"><h3>Measured phases and the fit</h3><div class="vplot" id="nfig0"></div></div>
    <div class="hside">
      <div class="panel"><h3>Aberrations</h3>
        <table class="bxt abt"><thead><tr><th></th><th>Value</th><th title="How much this term alone raises the particles' fit to the maps. About 0: the number is noise, whatever its size.">Fit gain</th><th title="Whether the jobs downstream get this term">Downstream</th></tr></thead><tbody>${rows.join('')}</tbody></table>
        <div class="muted" style="margin-top:8px;font-size:12.5px">${r.n_particles.toLocaleString()} particles, band to ${esc(String(r.res_a))} Å. Magnification matrix ${M[0].join(', ')}; ${M[1].join(', ')}. ${o.corrected ? 'Particle images are corrected for what is applied' + (o.images === 'stacks' ? ' in this job\'s stacks.' : ' as they are read.') : (o.band_guard ? `Fit band ends at ${esc(String(o.band_guard.res_hi_a))} Å, too coarse for the optics fitted (${esc(o.band_guard.refused.join(', '))}): reported only.` : `Fit gain of what could be applied ${(+o.applied_gain_pct).toFixed(3)} %: below the limit, reported only.`)}</div></div>
      ${many ? `<div class="panel"><h3>Exposure groups (${G.length})</h3><div style="max-height:18rem;overflow-y:auto"><table class="bxt abt"><thead><tr><th>Group</th><th>Particles</th><th>Beam tilt (mrad)</th><th>Trefoil (rad)</th></tr></thead><tbody>${G.map(g => `<tr><td>${g.group + 1}${g.name && g.name !== String(g.group + 1) ? ' · ' + esc(g.name) : ''}</td><td>${g.particles.toLocaleString()}</td><td>${n(g.tilt_x_mrad)}, ${n(g.tilt_y_mrad)}${g.given_tilt_mrad ? ` <span class="muted" title="the beam tilt given with the group (a RELION file), in this table's sign">(given ${g.given_tilt_mrad.map(n).join(', ')})</span>` : ''}</td><td>${g.trefoil_rad.toFixed(2)}</td></tr>`).join('')}</tbody></table></div>${o.groups_from ? `<div class="muted" style="margin-top:6px;font-size:12.5px">Groups from ${esc(o.groups_from)}.</div>` : ''}</div>` : ''}
      <div class="panel numcard"><h3>Numbers</h3>${numsHtml(besideStrip(nums, j))}</div>
    </div></div>`;
  if (hero) drawFigure($('#nfig0'), hero, j);
}
// an angular distribution (a figure whose plot.json keeps its counts per equal-area bin, "angdist": plots3d views /
// views_classes, rebalance, symexpand, template matching's summary) drawn by the page (web/angdist.js): the colour map,
// log / linear scale and bin size are the user's (kept for every job), Save figure makes a file for a paper. A figure
// that is nothing else (whole) is drawn so in place of its picture (true); in another figure the map follows the box.
const angPost = body => fetch(withProject('/api/project/angdist/image'), {method: 'POST', headers: Object.assign({'Content-Type': 'application/json'}, PROJECT ? {'X-Celeris-Project': encodeURIComponent(PROJECT)} : {}), body: JSON.stringify(body)});
// a figure of an angular distribution whose plot.json keeps no counts (drawn before they were kept) or that has no
// plot.json: the counts from the job's stored poses (GET /api/project/angdist/job), so the colours and Save figure are
// there for every job; the answer is the spec with "angdist" (the spec as it was when the job keeps no poses)
const ANG_OLD = {views: 'views', angdist: 'views', views_classes: 'views_classes', tm: 'tm'};
async function angSpec(spec, j, f) {
  if (spec && spec.angdist || !window.CelerisAngDist) return spec;
  const fig = ANG_OLD[f.path.split('/').pop().replace(/\.png$/, '').replace(/^j\d+_/, '')];
  if (!fig || (fig === 'tm') !== (j.type === 'TemplateMatch')) return spec;
  try { const a = await api(`/api/project/angdist/job?job=${j.id}&figure=${fig}`); if (a && (a.panels || []).length) return Object.assign({}, spec || {}, {angdist: a}); } catch (e) {}
  return spec;
}
function angDist(box, spec, j, f, opts = {}) {
  const a = spec && spec.angdist;
  if (box && box._angd) { box._angd.remove(); box._angd = null; }
  if (!a || !window.CelerisAngDist || !(a.panels || []).length || !box) return false;
  const base = f.path.split('/').pop().replace(/\.png$/, '').replace(/^j\d+_/, '');
  const o = {title: j.name, name: `${j.name}_${base}`.replace(/[^\w.-]+/g, '_'), post: angPost, font: css('--font'), columns: opts.columns, figure: file(f.path)};
  if (a.whole) { box.classList.remove('pboard'); box.innerHTML = ''; CelerisAngDist.mount(box, a, o); return true; }
  const host = document.createElement('div'); host.className = 'angdx';
  host.innerHTML = '<h4 style="margin:10px 2px 2px;font-size:12.5px;color:var(--ink2)">Angular distribution of the kept picks</h4><div></div>';
  box.insertAdjacentElement('afterend', host); box._angd = host;
  CelerisAngDist.mount(host.lastChild, a, o);
  return false;
}
// a figure into a box: the interactive one when the job wrote it, else its picture
// opts.board: a figure of three or more parts drawn as a board of cards (plots.js board: each plot its own card); the
// answer says which way it was drawn ('board' / 'plot' / 'image')
async function drawFigure(box, f, j, opts = {}) {
  const js = f.path.replace(/\.png$/, '.plot.json');
  if (interactive && j.files.some(x => x.path === js)) {
    if (box && box.isConnected && !box.getClientRects().length) await shownLater(box);     // (a hidden part: drawn when shown)
    if (!box || !box.isConnected) return 'gone';
    try {
      const spec = await (await fetch(file(js))).json(); box.innerHTML = '';
      if (CelerisPlots.lacksMarks(spec, js)) throw new Error('picture');
      if (angDist(box, await angSpec(spec, j, f), j, f)) return 'plot';
      if (opts.board && await CelerisPlots.board(box, spec, THEME(), opts)) return 'board';
      await CelerisPlots.render(box, spec, THEME(), opts); return 'plot';
    } catch (e) {}
  }
  box.innerHTML = `<img src="${file(f.path)}" alt="${esc(f.path.split('/').pop())}" style="width:100%">`;
  if (box.isConnected) { const old = await angSpec(null, j, f); if (old && angDist(box, old, j, f)) return 'plot'; }      // (no figure data: still the page's map)
  return 'image';
}
// resolves when a hidden element (display: none here or above it) gets a size: a figure in a part of the page that is not
// shown (Exemplar's full window hides the classic job page; a folded panel) is drawn when it is shown, not while the
// page starts (an interactive plot is 0.2-0.6 s of the main thread each)
function shownLater(el) {
  return new Promise(res => {
    if (typeof ResizeObserver === 'undefined') return res();
    const ro = new ResizeObserver(() => { if (!el.isConnected || el.getClientRects().length) { ro.disconnect(); res(); } });
    ro.observe(el);
  });
}
// the Numbers card of a job without a page of its own (stageNumbers, CtfRefine): summary keys in plain words with
// their units, [label, unit]; null = not shown (paths, devices, bookkeeping). Keys not listed: human(k). Every key of
// tests/data/summary_keys.txt (the summary keys of real projects) has an entry, never a raw name (tests/test_numlabels.py).
const NUMLABEL = {
  particles: 'Particles', images: 'Images', micrographs: 'Micrographs', movies: 'Movies', picks: 'Picks', classes: 'Classes',
  box: ['Box', 'px'], apix: ['Pixel size', 'Å/px'], box_a: ['Box', 'Å'], sym: 'Symmetry', resolution_a: ['Resolution', 'Å'],
  max_res_a: ['Finest resolution used', 'Å'], map_res_a: ['Resolution of the map', 'Å'], map: 'Map', mask: 'Mask', poses: 'Poses from',
  particles_job: 'Images from', classes_job: 'Classes from', select: 'Selection', extraction: 'Extraction', subset_of: 'Subset taken from',
  duplicates_removed: 'Duplicates left out', duplicate_distance_a: ['Duplicates within', 'Å'], duplicate_a: ['Duplicates within', 'Å'],
  // Polish
  motion: 'Motion model', track_rms_a_median: ['Particle track rms, median', 'Å'], centre_moved_a_median: ['Centre moved by the track, median', 'Å'],
  movies_decoded_twice: 'Movies read twice',
  // CtfRefine
  mode: 'Mode', refined: 'Particles refined', delta_median_a: ['Defocus change, median', 'Å'], delta_abs_median_a: ['Size of the defocus change, median', 'Å'],
  at_search_edge: 'At the edge of the search', per_particle_scatter_about_plane_a: ['Scatter about the micrograph plane', 'Å'],
  cc_gain_mean: 'Fit gain at the searched defocus (cc), mean', cc_improved_share: 'Fit better at their own searched defocus (raw search, same images)', optics_corrected: 'Optics applied downstream',
  optics_fit_gain_pct: ['Optics: fit gain', '%'], beam_tilt_mrad: ['Beam tilt of the most tilted group', 'mrad'], beam_tilt_groups: ['Beam-tilt groups fitted', ''], mag_anisotropy_pct: ['Magnification anisotropy', '%'], cs_error_mm: ['Cs error', 'mm'],
  // SymExpand / Subtract
  copies: 'Copies per particle', rows: 'Rows (particle × copy)', scf_before: 'Sampling (SCF) before', scf_after: 'Sampling (SCF) after',
  sym_expand: 'Symmetry expanded', subtracted: 'Signal subtracted', recentred: 'Re-centred on the region', region_diameter_a: ['Region diameter', 'Å'],
  scale_mode: 'Scale of the subtracted map', scale_median: 'Scale, median', scale_spread_sd: 'Scale spread (sd)', scale_estimate_noise_sd: 'Scale noise (sd)',
  fit_cc_median: 'Fit to the map (cc), median', region_outside_box_share: 'Region outside the box',
  mask_marks: 'The mask marks', mask_edge_a: ['Mask soft edge', 'Å'], model_box: ['Box of the image models', 'px'],
  images_per_s: 'Images per second', reverted: 'Original particles (revert)', subtractions: 'Subtractions undone',
  copies_mode: 'Symmetry copies kept', frame_centre_a: ['Region frame moved out of', 'Å'],
  recentring_undone_a_median: ['Re-centring undone, median', 'Å'],
  // SubParticles
  sub_particles: 'Sub-particles', parents: 'Particles cut', operators: 'Symmetry operators', group: 'Point group of the particles',
  source_used: 'Cut from', height_defocus: 'Defocus corrected by height', height_sign: 'Sign of the height', local_sym: 'Symmetry of the sub-particle map',
  recon_box: ['Reconstruction box', 'px'], recon_apix: ['Reconstruction pixel size', 'Å/px'],
  // Projections
  projections: 'Projections', step_deg: ['Angular step', '°'], psi_step_deg: ['In-plane step', '°'], directions: 'Directions', mask_mode: 'Masked',
  mask_share: 'Mask, share of the box', lowpass_a: ['Low-pass', 'Å'], ctf: 'CTF applied', inverted: 'Contrast inverted', normalized: 'Normalised',
  per_second: 'Projections per second',
  // ClassAverages
  missing: 'Particles not found', shifts: 'Shifts', corr_with_classes_median: 'Agreement with the classes (cc), median',
  // RebalanceViews
  kept: 'Particles kept', kept_share: 'Kept', cap: 'Particles per view bin, at most', bins: 'View bins', bins_occupied: 'View bins occupied',
  bin_max_before: 'Fullest bin before', bin_max_after: 'Fullest bin after', bin_median_before: 'Median bin before', keep: 'Kept by',
  occupied_before: 'Views covered before', occupied_after: 'Views covered after', top10_before: 'In the 10 % fullest bins before', top10_after: 'In the 10 % fullest bins after',
  // ParticleSets
  particles_in: 'Particles in the inputs', overlap: 'In more than one input', filtered_out: 'Particles filtered out', subsets: 'Subsets', subset: 'Subset', share: 'Share',
  stacks_written: 'Particle stacks written',
  // refinements and reconstructions (Refine3D, LocalRefine, Reconstruct, Sieve, InitialModel, SubtomoRefine, TomoRefine3D)
  resolution_solvent_mask_a: ['Resolution in the FSC mask (or unmasked without one)', 'Å'], resolution_unmasked_a: ['Resolution, unmasked', 'Å'],
  resolution_corrected_a: ['Resolution, corrected', 'Å'], resolution_tight_a: ['Resolution, tight mask', 'Å'],
  resolution_loose_a: ['Resolution, loose mask', 'Å'], resolution_spherical_a: ['Resolution, spherical mask', 'Å'],
  resolution_sphere_a: ['Resolution, spherical mask', 'Å'], resolution_interp_a: ['Resolution, interpolated crossing', 'Å'],
  resolution_shell_a: ['Resolution, by shell', 'Å'], resolution_relion_a: ['Resolution, phase randomisation only', 'Å'],
  resolution_relion_interp_a: ['Resolution, phase randomisation only, interpolated', 'Å'],
  resolution_regularised_a: ['Resolution, regularised halves (secondary)', 'Å'],
  resolution_regularised_interp_a: ['Resolution, regularised halves, interpolated', 'Å'],
  resolution_mask_core_a: ['Resolution in the mask core', 'Å'], resolution_mask_core_interp_a: ['Resolution in the mask core, interpolated', 'Å'],
  resolution_mask_edge_a: ['Resolution in the mask edge', 'Å'], resolution_mask_edge_interp_a: ['Resolution in the mask edge, interpolated', 'Å'],
  resolution_iteration_a: ['Resolution, last iteration', 'Å'], resolution_fsc05_a: ['Resolution, FSC 0.5', 'Å'],
  resolution_fsc_a: ['Resolution, half-map FSC 0.143', 'Å'], resolution_masked_uncorrected_a: ['Resolution, masked, uncorrected', 'Å'],
  resolution_input_a: ['Resolution of the input', 'Å'], resolution_modified_halves_a: ['Resolution, modified half maps', 'Å'], map_lowpass_a: ['map.mrc low-pass', 'Å'],
  fsc_resolution_a: ['Resolution, half-map FSC', 'Å'], resolution_source: 'Resolution from', resolution_at_nyquist: 'Resolution reached Nyquist',
  resolution_rule_text: 'Resolution read as', fsc_bridge_rule_text: 'FSC dip rule',
  resolution_curve: 'Resolution read from the curve', resolution_info_curve: 'Shell and interpolated readings from',
  best_resolution_a: ['Best class resolution', 'Å'], res_a: ['Resolution used', 'Å'], res_compared_a: ['Classes compared to', 'Å'],
  full_set_resolution_a: ['Resolution, full set', 'Å'], poses_resolution_a: ['Resolution of the poses job', 'Å'],
  fsc_threshold: 'FSC threshold of the low-pass', fsc_box_a: ['Box of the FSC', 'Å'], nyquist_a: ['Nyquist resolution', 'Å'],
  scf: 'Sampling (SCF)', particles_used: 'Particles in the reconstruction', particles_input: 'Particles given',
  particles_with_poses: 'Particles that have poses', res_start_a: ['Starting resolution', 'Å'], start: 'Started from',
  orientation_change_deg_median: ['Orientation change, median', '°'], orientation_change_over_10deg: 'Moved more than 10°',
  pad: 'Padding factor', halves: 'Half sets from', poses_type: 'Poses: job type', min_fit: 'Minimum pose score',
  reweight: 'View reweighting', reweight_gamma: 'View reweighting strength', wiener: 'FSC regularisation (T)',
  template_band_a: ['Band of the matched template', 'Å'], local_reg: 'Local regularisation',
  duplicates_after_refinement: 'Duplicates found after refinement', low_fit_removed: 'Particles left out for a low fit',
  low_fit_of: 'Particles checked for fit', used: 'Particles used', iterations: 'Iterations',
  // LocalRefine
  consensus: 'Consensus refinement', consensus_region_resolution_a: ['Region in the consensus map', 'Å'],
  region_radius_a: ['Region radius', 'Å'], region_reach_a: ['Region reach from the fulcrum', 'Å'], fulcrum: 'Fulcrum (rotation centre)',
  local_box: ['Box of the region', 'px'], angle_change_deg_median: ['Angle change, median', '°'],
  angle_change_deg_p90: ['Angle change, 90th percentile', '°'], shift_change_a_median: ['Shift change, median', 'Å'],
  at_angle_limit: 'Near the angle limit (over 90 % of it)', at_shift_limit: 'Near the shift limit (over 90 % of it)',
  // SubtomoRefine
  alignment_mask: 'Mask for the alignment', at_bound: 'At the search bound', excluded: 'Left out by separation',
  gold_standard: 'Gold-standard half sets', main_class: 'Main class (number)', nref: 'References', oversample: 'Average oversampling',
  particle_diameter_a: ['Particle diameter', 'Å'], recropped: 'Cut again (re-centred)', seed: 'Random seed',
  solvent_mask: 'Solvent mask used', start_classes: 'Starting classes', swap: 'Class swaps allowed',
  // Class3D
  box_iter: ['Box during the iterations', 'px'], class_priors: 'Class weights (priors)', converged: 'Converged',
  init: 'Starting classes', median_max_posterior: 'Assignment certainty, median', priors_equal: 'Equal class weights',
  reg_t: 'Regularisation (T)', soft: 'Soft assignment', subtract: 'Subtract outside the mask',
  // InitialModel
  band: 'Resolution band', refine_res_start_a: ['Refinement starting resolution', 'Å'], sgd_res_a: ['Resolution of the ab initio search', 'Å'],
  start_chosen: 'Chosen start (number)', start_final_fsc05_a: ['Chosen start, final FSC 0.5', 'Å'],
  // Sharpen / DensityModify
  applied_lowpass_a: ['Low-pass applied', 'Å'], b_factor: ['B-factor', 'Å²'], b_factor_auto: ['B-factor, automatic', 'Å²'],
  b_factor_mode: 'B-factor chosen', content_to_a: ['Half maps hold data to', 'Å'], density_outside_mask: 'Density outside the mask',
  filter_mode: 'Filter', fit_to_a: ['B-factor fit to', 'Å'], mask_source: 'Mask from', randomised_phases_from_a: ['Phases randomised from', 'Å'],
  fsc_gap_modified_vs_cv: 'FSC gap, modified vs cross-validated',
  // MaskCreate
  box_share: 'Mask, share of the box', density_outside: 'Density outside the mask', extend_a: ['Extended by', 'Å'],
  fill_holes: 'Holes filled', invert: 'Inverted', max_pieces: 'Pieces kept, at most', pieces: 'Pieces found', pieces_kept: 'Pieces in the mask',
  randomised_fsc_at_res: 'Phase-randomised FSC at the resolution', soft_a: ['Soft edge', 'Å'],
  threshold_sigma: 'Threshold (σ above the mean)', volume_a3: ['Mask volume', 'Å³'], threshold: 'Threshold',
  // atomic models: fit to the map (FitModel, RefineModel, ModelFromSequence, ModelValidate)
  'map_model_0.5_a': ['Map-model FSC 0.5', 'Å'], 'map_model_0.143_a': ['Map-model FSC 0.143', 'Å'],
  'map_model_masked_0.5_a': ['Map-model FSC 0.5, masked', 'Å'], 'map_model_masked_0.143_a': ['Map-model FSC 0.143, masked', 'Å'],
  'half_maps_masked_0.5_a': ['Half-map FSC 0.5, masked', 'Å'], 'half_maps_masked_0.143_a': ['Half-map FSC 0.143, masked', 'Å'],
  'half_maps_corrected_0.143_a': ['Half-map FSC 0.143, corrected', 'Å'],
  'half1_masked_0.5_a': ['Half map 1 vs model, FSC 0.5', 'Å'], 'half1_masked_0.143_a': ['Half map 1 vs model, FSC 0.143', 'Å'],
  'half2_masked_0.5_a': ['Half map 2 vs model, FSC 0.5', 'Å'], 'half2_masked_0.143_a': ['Half map 2 vs model, FSC 0.143', 'Å'],
  'work_masked_0.5_a': ['Work half vs model, FSC 0.5', 'Å'], 'work_masked_0.143_a': ['Work half vs model, FSC 0.143', 'Å'],
  'free_masked_0.5_a': ['Free half vs model, FSC 0.5', 'Å'], 'free_masked_0.143_a': ['Free half vs model, FSC 0.143', 'Å'],
  work_minus_free_mean: 'FSC work − free, mean', work_half: 'Work half map', work_free_test: 'Work / free test',
  work_free_note: 'Why work / free was not tested',
  cc: 'Map-model CC', cc_box: 'Map-model CC, whole box', cc_mask: 'Map-model CC, molecular mask',
  cc_mask_atom_radius: 'Map-model CC, within the atom radius', cc_mask_voxels: 'Voxels in the CC mask',
  cc_model_mask: 'Map-model CC, soft model mask', cc_peaks: 'Map-model CC, density peaks', cc_volume: 'Map-model CC, model volume',
  cc_other_hand: 'Map-model CC, other hand', cc_resolution_a: ['CCs computed at', 'Å'], atom_radius_a: ['Atom radius of the CC', 'Å'],
  mask_radius_a: ['Model mask radius', 'Å'], mask_fraction: 'Mask, share of the box', atoms_in_box: 'Atoms inside the map box',
  atom_inclusion: 'Atoms inside the contour', backbone_inclusion: 'Backbone inside the contour',
  contour: 'Contour level', contour_source: 'Contour from', solvent_level: 'Solvent density level',
  q_mean: 'Q-score, mean', q_expected: 'Q-score expected at this resolution', q_residue_median: 'Q-score per residue, median',
  residues_q_below_0_3: 'Residues with Q below 0.3',
  emringer_score: 'EMRinger score', emringer_score_symmetric: 'EMRinger score, ±30° windows', emringer_threshold: 'EMRinger density cutoff',
  emringer_residues: 'EMRinger: residues scanned', emringer_above: 'EMRinger: peaks above the cutoff',
  emringer_rotameric_pct: ['EMRinger: peaks rotameric', '%'], b_localres_spearman: 'B-factor vs local resolution (ρ)',
  localres_median_a: ['Local resolution, median', 'Å'], fit_resolution_a: ['Resolution of the fit', 'Å'], search_res_a: ['Resolution of the search', 'Å'],
  low_density_residues: 'Residues in low density', low_density_share: 'Residues in low density',
  low_density_stretches: 'Stretches in low density',
  // atomic models: geometry
  atoms: 'Atoms', heavy_atoms: 'Non-hydrogen atoms', hydrogens_placed: 'Hydrogens added (clashscore)',
  riding_hydrogens: 'Hydrogens riding on their atoms', chains: 'Chains', residues: 'Residues', protein_residues: 'Amino-acid residues',
  waters: 'Waters', bonds: 'Bonds checked', angles: 'Angles checked', bond_outliers: 'Bond outliers (> 4 σ)',
  angle_outliers: 'Angle outliers (> 4 σ)', bond_rmsz: 'Bond lengths, rmsZ', angle_rmsz: 'Bond angles, rmsZ',
  bond_rmsd_bb: ['Bond lengths rmsd, backbone and Cβ', 'Å'], angle_rmsd_bb: ['Bond angles rmsd, backbone and Cβ', '°'],
  bond_rmsd: ['Bond lengths rmsd (restraints)', 'Å'], angle_rmsd: ['Bond angles rmsd (restraints)', '°'],
  rama_residues: 'Ramachandran: residues rated', rama_favoured_pct: ['Ramachandran favoured', '%'],
  rama_allowed_pct: ['Ramachandran allowed', '%'], rama_outliers_pct: ['Ramachandran outliers', '%'],
  rama_allowed: 'Ramachandran allowed (residues)', rama_outliers: 'Ramachandran outliers (residues)',
  rama_z_whole: 'Rama-Z, whole', rama_z_whole_sd: 'Rama-Z, whole: sd', rama_z_whole_n: 'Rama-Z, whole: residues',
  rama_z_helix: 'Rama-Z, helix', rama_z_helix_sd: 'Rama-Z, helix: sd', rama_z_helix_n: 'Rama-Z, helix: residues',
  rama_z_sheet: 'Rama-Z, sheet', rama_z_sheet_sd: 'Rama-Z, sheet: sd', rama_z_sheet_n: 'Rama-Z, sheet: residues',
  rama_z_loop: 'Rama-Z, loop', rama_z_loop_sd: 'Rama-Z, loop: sd', rama_z_loop_n: 'Rama-Z, loop: residues',
  rotamer_residues: 'Rotamers: residues rated', rotamer_outliers: 'Rotamer outliers (residues)', rotamer_outliers_pct: ['Rotamer outliers', '%'],
  cbeta_residues: 'Cβ: residues checked', cbeta_outliers: 'Cβ outliers (≥ 0.25 Å)', cbeta_deviation_median_a: ['Cβ deviation, median', 'Å'],
  cablam_residues: 'CaBLAM: residues rated', cablam_outliers: 'CaBLAM outliers (residues)', cablam_outliers_pct: ['CaBLAM outliers', '%'],
  cablam_disfavored_pct: ['CaBLAM disfavoured', '%'], cablam_ca_outliers: 'CaBLAM Cα outliers (residues)',
  cablam_ca_outliers_pct: ['CaBLAM Cα outliers', '%'],
  clashscore: 'Clashscore (all-atom)', clashscore_clashes: 'Clashes (all-atom)', clashscore_atoms: 'Atoms in the clashscore',
  clash_score: 'Clashes per 1000 atoms', clashes: 'Clashing pairs', clash_score_riding: 'Contacts per 1000 atoms (restraints)',
  cis_peptides: 'Cis peptides (non-proline)', cis_pro: 'Cis prolines', twisted_peptides: 'Peptides twisted (30-150°)',
  chain_breaks: 'Breaks in the chains', residues_missing: 'Residues missing in gaps', residues_missing_atoms: 'Residues lacking atoms',
  atoms_missing: 'Missing atoms', residues_truncated: 'Truncated residues', ca_only: 'Residues with Cα only',
  pucker_checked: 'Sugar puckers checked', pucker_outliers: 'Sugar pucker outliers',
  disulfides: 'Disulfide bonds', disulfides_broken: 'Broken disulfides', disulfides_open: 'Open disulfides (no bond)',
  disulfides_recorded: 'Disulfides in the file', disulfide_outliers: 'Disulfide geometry outliers',
  // RefineModel
  b_max: ['Largest B allowed', 'Å²'], final_blur: "Last level's blur", geometry_against: 'Geometry checked against',
  improvement: 'Change', restraints: 'Restraints', use_half: 'Refined against half map', map_weight: 'Weight of the map',
  // FitModel
  confidence: 'Fit confidence', copies_overlap_max: 'Largest overlap between copies', copies_setting: 'Copies asked for',
  hand_z: 'Hand: CC gap (σ)', report_map: 'Report on', separation_sigma: 'Best vs next placement (σ)', solutions: 'Placements found',
  symmetry_copies: 'Symmetry mates of the best', z_best: 'Best placement (σ above the noise)', rotation_deg: ['Rotation', '°'],
  scale: 'Scale factor', hand_flipped: 'Mirrored (hand flipped)',
  // ModelFromSequence
  components: 'Components', fragments: 'Fragments', placed_residues: 'Residues placed', placed_share: 'Share of the sequence placed',
  placements: 'Copies placed', placements_wanted: 'Copies wanted', rescued: 'Copies rescued', searches: 'Searches',
  sequence_residues: 'Residues in the sequence', sym_stated: 'Symmetry stated', order: 'Order of the steps',
  // ModelMorph
  anchor_cc_mask: 'Anchor frame: CC in the mask', anchor_frame: 'Anchor frame (number)', cc_mask_median: 'CC in the mask, median of frames',
  cc_mask_min: 'CC in the mask, lowest frame', compared: 'Displacement between', domain_source: 'Domains from', domains: 'Domains',
  elastic_pairs: 'Elastic network pairs', elastic_to: 'Elastic network to', elastic_weight: 'Elastic network weight',
  fitted_against: 'Fit against', frames_job: 'Frames from', frames_mirrored: 'Frames mirrored (hand)',
  frames_res_a: ['Resolution of the frames', 'Å'], max_displacement_a: ['Largest displacement', 'Å'],
  rms_displacement_a: ['Displacement (rms)', 'Å'], model_frame: 'Model placed in', placed_cc_mask: 'CC in the mask after placing',
  placement_cc_mask: 'CC in the mask before placing', q_mean_median: 'Q-score, median of frames',
  strain_threshold_a: ['Strain threshold for domains', 'Å'], modes3d: 'Modes from', kind: 'Kind', frames: 'Frames',
  // StatePathway
  core_probability: 'Probability for a state core', deconvolved: 'Noise deconvolved', dims: 'Latent dimensions used',
  directed: 'Direction known', direction_reason: 'Direction from', kt_kcal: ['kT', 'kcal/mol'], latent: 'Latent space from',
  latent_kind: 'Latent space kind', linear_order: 'States in a linear order', models_job: 'Models of the states',
  noise_source: 'Noise from', reference_state: 'Reference state (number)', route_source: 'States connected by',
  smoothing: 'Smoothing', states: 'States',
  temperature_k: ['Temperature', 'K'],
  // ParticleCurve / BestMicrographs
  asu_per_particle: 'Asymmetric units per particle', asymmetric_units: 'Asymmetric units in all', b_a2: ['B-factor from the curve', 'Å²'],
  b_high_n_a2: ['B-factor, high counts', 'Å²'], b_low_n_a2: ['B-factor, low counts', 'Å²'], b_se_a2: ['B-factor, standard error', 'Å²'],
  last_gain_share: 'Last doubling: gain over the line\'s (ratio)', pose_rows: 'Rows with poses', r2: 'Fit R²', slope: 'Slope of the fit',
  slope_difference_se: 'Slope difference (SE)', slope_ratio: 'Slope ratio, high / low counts', straightness: 'Straightness',
  target_a: ['Target resolution', 'Å'], draws: 'Repeated draws (subsets or noise seeds)',
  from_job: 'Made from', good_particles: 'Particles rated good', micrographs_with_good: 'Micrographs with good particles',
  micrographs_without_good: 'Micrographs without good particles',
  mics_50: 'Micrographs for 50 % of good particles', mics_50_pct: ['Share of micrographs for 50 %', '%'],
  mics_80: 'Micrographs for 80 % of good particles', mics_80_pct: ['Share of micrographs for 80 %', '%'],
  mics_90: 'Micrographs for 90 % of good particles', mics_90_pct: ['Share of micrographs for 90 %', '%'],
  min_good: 'Fewest good particles', n_best: 'Micrographs asked for', picks_job: 'Picks from', rank: 'Ranked by',
  set_measured_a: ['Set resolution, measured', 'Å'], set_predicted_a: ['Set resolution, predicted', 'Å'],
  set_micrographs: 'Micrographs in the set', set_particles: 'Particles in the set', set_picks: 'Picks in the set',
  set_rule: 'Set ranked by', weight: 'Particle weight',
  // AttributeGains
  final: 'Final refinement', finest_a: ['Finest shell compared', 'Å'], groups: 'Groups', groups_by: 'Grouped by',
  key_gain: 'Total gain (mean FSC, top band)', z_noise: 'Within noise below (SE)',
  // MapScore
  chance: 'Chance level', control_median: 'Control score, median', decoy_res_a: ['Decoy resolution', 'Å'], fdr: 'False discovery rate',
  fit: 'Particles above the class-proposal cutoff', keep_fpr: 'False-positive rate allowed', pi0: 'Share of noise particles (π0)',
  proposal_bar: 'Bar for proposing classes', proposed_particles: 'Particles in proposed classes', real_share: 'Real particles (estimate)',
  score_median: 'Score, median', threshold_z: 'Threshold (z)', z_median: 'Score z, median',
  // Sieve
  all_band_fsc: 'All particles: band FSC', all_resolution_a: ['All particles: resolution', 'Å'],
  all_resolution_shell_a: ['All particles: resolution by shell', 'Å'], choose: 'Keep', chosen_round: 'Round chosen',
  highpass_start_a: ['First high-pass', 'Å'], keep_views: "Views' balance kept", kept_band_fsc: 'Kept particles: band FSC',
  kept_resolution_interp_a: ['Kept particles: resolution', 'Å'], remove_share: 'Removed per round', sieve_halves: 'Half sets',
  removed: 'Removed',
  // TemplateMatch
  apix_search: ['Search pixel size', 'Å/px'], defocus_offset_median_a: ['Defocus offset, median', 'Å'],
  defocus_planes: 'Defocus planes searched', depth_sign: 'Sign of the depth', depth_spread_median_a: ['Depth spread, median', 'Å'],
  dz_median_of_micrographs_a: ['Defocus offset, median of micrographs', 'Å'], ghost_any_xy_a: ['Same position, any pose', 'Å'],
  ghost_deg: ['Same pose', '°'], ghost_xy_a: ['Same-position picks', 'Å'], ghost_picks_dropped: 'Repeat picks dropped',
  ghost_same_pose_dropped: 'Dropped: same position and pose', ghost_same_position_dropped: 'Dropped: same position',
  gpus: 'GPUs', ice_tilt_median_deg: ['Ice tilt, median', '°'], orientations: 'Orientations searched',
  res_a_search: ['Search resolution', 'Å'], trials: 'Trials', z_median_kept: 'Score z of kept picks, median',
  template_b_median: ['Template B-factor, median', 'Å²'],
  // picking and picks (Pick, DeepPick, ManualPick, ImportPicks, ReviewPicks, TomoHandPick, ...)
  candidates: 'Candidates', diameter_a: ['Diameter', 'Å'], picks_per_micrograph: 'Picks per micrograph, mean',
  outside: 'Outside the image', coordinates: 'Files with coordinates', source_micrographs: 'Micrographs in the source',
  matched_micrographs: 'Micrographs matched', unmatched_source: 'Source micrographs not matched',
  micrographs_without_picks: 'Micrographs with no picks', picks_matched: 'Picks on matched micrographs', scale_from: 'Scale read from',
  diameter_from: 'Diameter read from', apix_ratio: 'Pixel size ratio', score: 'Score',
  manual_picks: 'Picks by hand', template_picks: 'Picks from templates', added_to_yours: 'Template picks added on micrographs picked by hand', picked_by_hand: 'Micrographs picked by hand', picks_from: 'Output', templates: 'Templates', templates_off: 'Templates turned off',
  reviewed: 'Micrographs reviewed', waiting: 'Waiting for',
  input_picks: 'Picks given', added: 'Added', restored: 'Restored', seen: 'Micrographs seen',
  rejected_micrographs: 'Micrographs rejected', candidates_kept: 'Candidates kept in review', candidates_rejected: 'Candidates rejected in review',
  series: 'Tilt series', spacing_a: ['Particle spacing', 'Å'], too_close: 'Too close to another pick',
  // filaments (FilamentPick, FilamentNet, HelicalSearch, HelicalSymmetry, HelicalScan, AmyloidInitialModel)
  filament_step_a: ['Step along the filament', 'Å'], filament_width_a: ['Filament width', 'Å'], filaments: 'Filaments',
  segments: 'Segments', drawn_filaments: 'Filaments drawn', drawn_segments: 'Segments drawn', traced_segments: 'Segments traced',
  background_micrographs: 'Micrographs as background', given_micrographs: 'Micrographs given', prior: 'Filament prior',
  prior_factor: 'Factor on the prior', train_axis_p: 'Training: filament axis probability, median',
  train_background: 'Training: background called filament', training_filaments: 'Filaments for training',
  training_micrographs: 'Micrographs for training', untrusted_filaments: 'Filaments not trusted',
  helical_sym: 'Point group about the axis', handedness: 'Handedness', rise_a: ['Rise', 'Å'], twist_deg: ['Twist', '°'],
  pitch_a: ['Pitch', 'Å'], subunits_per_turn: 'Subunits in one turn', coverage: 'Coverage', symmetry_cc: 'Symmetry agreement (cc)',
  families: 'Symmetry families', cn_threshold: 'Rotational symmetry threshold', outer_radius_a: ['Outer radius', 'Å'],
  z_extent_a: ['Length along the axis', 'Å'], halves_fsc_unmasked_a: ['Half maps, unmasked FSC', 'Å'],
  lines: 'Layer lines', ties: 'Tied candidates', crossover_a: ['Crossover distance', 'Å'], seed_spread: 'Spread between seeds',
  classes_used: 'Classes in the model', class_job: 'Classes from', class_apix: ['Pixel size of the classes', 'Å/px'], class_box: ['Box of the classes', 'px'],
  span_crossovers: 'Crossovers spanned by the classes', helical: 'Helical',
  // micrographs, optics, extraction (ImportMicrographs, MotionCtf, Extract, Import, ImportParticles, ExportParticles)
  amp_contrast: 'Amplitude contrast', cs_mm: ['Spherical aberration (Cs)', 'mm'], kv: ['Voltage', 'kV'], ctf_file_rows: 'Rows in the CTF file',
  matched: 'Micrographs matched', read: 'Micrographs were', import_job: 'Import (job)', micrographs_job: 'Micrographs (job)',
  ctf_failed_micrographs: 'Micrographs whose CTF fit failed', ctf_warning_micrographs: 'Micrographs with a weak CTF fit',
  flagged_micrographs: 'Micrographs flagged', beam_tilt_method: 'Beam tilt from', single_images: 'Single images (no frames)',
  joined_by: 'Joined by (job)', left_out_by_limits: 'Left out by the limits', local_defocus_micrographs: 'Micrographs with local defocus',
  outside_micrograph: 'Outside the micrograph', raw_box: ['Box cut', 'px'], recenter_shift_max_a: ['Re-centring shift, largest', 'Å'],
  recenter_shift_median_a: ['Re-centring shift, median', 'Å'], recenter_shift_p95_a: ['Re-centring shift, 95th percentile', 'Å'],
  recentred_on: 'Re-centred on', relion_optics: 'RELION optics', selection: 'Selection used', optics_groups: 'Number of optics groups',
  stacks: 'Stacks', near_duplicates: 'Near-duplicate particles', cutoff: 'Score cut-off', half_sets: 'Half-set split', images_of: 'Images of (job)', optics: 'Optics', source: 'Source', mask_a: ['Mask diameter', 'Å'],
  names: 'Names from', bfactor: ['B-factor', 'Å²'], ice_share: 'Ice, share of the noise', noise_sigma: 'Noise (sd)',
  particle_a: ['Particle size', 'Å'], shift_a: ['Shift spread (sd per axis)', 'Å'], signal_variance: 'Variance of the signal', snr: 'Signal-to-noise ratio',
  // Polish / CtfRefine
  cut_box: ['Box cut from the movies', 'px'], polish_pad: 'Padding factor', working_box: ['Box worked at', 'px'],
  half_maps_pad: 'Half maps: padding factor', optics_heldout_gain_pct: ['Optics: held-out fit gain', '%'],
  optics_heldout_z: 'Optics: held-out gain (z)', defocus_verdict: 'Per-particle defocus',
  // maps and volumes (ImportMap, VolumeTools, ModelMap, Modes3D, ModeMaps, MultiBody)
  emdb_contour: 'Recommended contour (EMDB)', emdb_id: 'EMDB entry', half_maps: 'Half maps given', operation: 'Operation',
  reference: 'Reference', score_hand: 'Score, this hand', score_other_hand: 'Score, other hand',
  fsc_05_a: ['FSC with the reference, 0.5', 'Å'], fsc_0143_a: ['FSC with the reference, 0.143', 'Å'], filter: 'Filter', grid: 'Grid of',
  final_subspace_change: 'Last change of the modes', filter_res_a: ['Low-pass filter', 'Å'], map_apix: ['Pixel size of the maps', 'Å/px'],
  map_box: ['Box of the maps', 'px'], method: 'Method', n_modes: 'Modes', halves_from: 'Half sets from', reproducible: 'Reproducible',
  scale_sd: 'Contrast spread (sd)', poses_job: 'Poses from', poses_upstream: '3D poses found upstream of the particles', latent_dim: 'Latent dimensions', bodies: 'Bodies',
  motion_split_threshold: 'Threshold for splitting motion',
  // ClassAverages / Select
  in_classes_share: 'In the classes', poses_from: 'Views of', view_deg: ['View bins', '°'], views: 'Views',
  particle_size_a: ['Particle size', 'Å'], particle_size_from: 'Particle size measured on', particle_size_reached_limit: 'Size at the limit',
  rejected: 'Rejected', rejected_of: 'Rejected classes of', note: 'Note',
  // Interfaces / LigandReport / UnexplainedDensity / PlaceMolecules
  asa_complex_a2: ['Surface of the complex', 'Å²'], bsa_total_a2: ['Buried surface, all interfaces', 'Å²'], hbonds: 'Hydrogen bonds',
  interfaces: 'Interfaces', largest: 'Largest interface', largest_area_a2: ['Largest interface area', 'Å²'],
  largest_dg: ['Largest interface: solvation energy', 'kcal/mol'], molecules: 'Molecules', polymer_chains: 'Chains of polymers',
  polymer_interfaces: 'Interfaces between polymers', salt_bridges: 'Salt bridges formed', ligands: 'Ligands',
  ambiguous: 'Ambiguous', models: 'Models', not_supported: 'Not supported by the map', supported: 'Supported by the map',
  blobs: 'Blobs', flagged: 'Blobs flagged', not_reproducible: 'Blobs not reproducible', untested: 'Blobs not tested', units: 'Units placed',
  // tomography (TomoImport, TomoAlign, TomoMotionCtf, TomoCtfRefine, TomoPolish, TomoExtract, TomoReconstruct, ...)
  aligned: 'Aligned', tilt_series: 'Number of tilt series', tilts: 'Tilts', tomograms: 'Tomograms', enabled: 'Tilts in use',
  without_image: 'Tilts without an image', landmarks: 'Landmarks', rejected_tilts: 'Tilts rejected',
  resid_mean_a: ['Alignment residual, mean', 'Å'], ctf_fit_median_a: ['CTF fit, median', 'Å'], ctf_from_series: 'CTF from the series',
  defocus_median_a: ['Defocus, median', 'Å'], drift_median_a: ['Drift, median', 'Å'], hand_from_ctf: 'Hand from the CTF',
  slope_vs_tan: 'Defocus slope vs tan(tilt)', slope_vs_tan_se: 'Defocus slope vs tan(tilt), SE', tilts_used: 'Tilts in the fit',
  at_range_edge: 'At the edge of the range', first_zero_median_a: ['First CTF zero, median', 'Å'],
  not_confirmed: 'Changes not confirmed', not_determined_band: 'Not determined in the band', series_scale_kept: 'Scale of the series kept',
  fit_res_a: ['Fit to', 'Å'], tilts_fitted: 'Tilts with a fit', shift_median_a: ['Shift, median', 'Å'], shift_p90_a: ['Shift, 90th percentile', 'Å'],
  crop: ['Output size', 'px'], frames_mean: 'Frames per particle (mean over tilt series)', hand: 'Hand', image_shifts: 'Image shifts used',
  layout: 'Files', particle_motion: 'Particle motion used', warped: 'Warped tilts', relion_export: 'For RELION',
  half_cc_20_60: 'Half tomograms, CC 20-60 Å', weighting: 'Weighting', bin: 'Binning', gb: ['Size', 'GB'], wedges: 'Wedges',
  missing_tomogram: 'Without a tomogram', skipped_edge: 'Skipped at the edge', carried: 'Carried over',
  pose_unchanged: 'Poses unchanged', position_unchanged: 'Positions unchanged', renumbered: 'Renumbered',
  linked: 'Linked', missing_file: 'File missing', not_aligned: 'Tilt series not aligned', dewedged: 'Tomograms with the wedge filled',
  area_nm2: ['Membrane area', 'nm²'], membranes: 'Membranes', membranes_per_tomogram: 'Membranes in a tomogram, mean',
  thickness_a: ['Thickness', 'Å'], wedge_filled: 'Input wedge-filled', wedge_note: 'Wedge',
  // Denoise / DownloadCZPortal / Starred / Curate / SymmetryHint / RefineChain
  denoised: 'Denoised', dim: 'Dimensions', halves_not_made: 'Half sets not made', inference: 'Inference on', pictures: 'Pictures',
  bytes: 'Bytes', dataset: 'Data set', labels: 'Labels', licence: 'Licence', title: 'Title',
  in_set: 'In the set', only_tags: 'Only these tags', stars_rev: 'Stars revision',
  accepted: 'Accepted', kept_by_you: 'Kept by your choice', rejected_by_you: 'Rejected by your choice',
  screw_median: 'Screw agreement, median (cc)', unshifted_median: 'Turn-only agreement, median (cc)', suggestion: 'Suggestion',
  best_by: 'Best chosen by', best_refine: 'Best refinement', best_round: 'Best round (number)', mean_fsc: 'Mean FSC, best round',
  start_mean_fsc: 'Mean FSC, start',
  // not shown: rule ids, versions, memory peaks, internal flags, notes the page shows elsewhere ('error': its banner)
  error: null, resolution_rule: null, fsc_bridge_rule: null, fsc_leakage: null, fsc_relion: null, resolution_relion_apart: null,
  resolution_regularised_note: null, resolution_not_a_test: null, low_density_rule: null, summary_version: null, version: null,
  gpu_peak_gb: null, gpu_peak_estimate_gb: null, host_peak_rss_gb: null, gpu_wait: null, polish_batch: null, movie_readers: null,
  mask_id: null, k_r: null, t_run: null, cls_base: null, halves_per_uid: null, phase: null, finalized_partial: null,
  note_count: null, note_fixed_poses: null, straightness_text: null, why_no_fit: null, note_interact: null, order_text: null,
  sentence: null, equilibrium_note: null, no_arrow_note: null,
  // not shown: where files are, the device, bookkeeping
  map_source: null, device: null, dtype: null, select_id: null, next: null, model: null, files: null, apix_header: null, run_pid: null,
};
const numLabel = k => k in NUMLABEL ? NUMLABEL[k] : (/^subset_\d+$/.test(k) ? 'Subset ' + k.slice(7) : human(k).replace(/^\w/, c => c.toUpperCase()));
// a job's own seconds keys as time rows: what each one timed
const TIMELABEL = {seconds: 'Run time (the method)', seconds_total: 'Run time (the method)', seconds_load: 'Reading the particles',
  seconds_solve: 'Solving', seconds_per_movie: 'Per movie', seconds_per_1000_particles: 'Per 1,000 particles', seconds_per_micrograph: 'Per micrograph',
  projection_seconds: 'Projecting', fit_seconds: 'Fitting', report_seconds: 'Report'};
const isTimeKey = k => k in TIMELABEL || /(^seconds_|_seconds$)/.test(k);
function numRows(s, skip = new Set()) {
  const out = [], times = [];
  for (const [k, v] of Object.entries(s)) {
    if (skip.has(k) || ['warnings', 'error', 'figures', 'history', 'validation', 'validation_scope'].includes(k)) continue;
    if (v === null || v === '' || typeof v === 'object' || v === 'None') continue;
    if (typeof v === 'string' && /[\\/]/.test(v) && !/^\d{3}_/.test(v)) continue;       // a path: in Files
    if (isTimeKey(k)) { if (typeof v === 'number') times.push([TIMELABEL[k] || human(k).replace(/ seconds|seconds /, '').replace(/^\w/, c => c.toUpperCase()), runSpanFine(v)]); continue; }
    // the box once: "450 px · 398 Å" (Polish listed Box twice, in px and in Å)
    if (k === 'box_a' && typeof s.box === 'number' && typeof v === 'number') continue;
    if (k === 'box' && typeof v === 'number' && typeof s.box_a === 'number') { out.push(['Box', `${v.toLocaleString()} px · ${esc(fmtNum('box_a', s.box_a))} Å`, k, ['box', 'box_a']]); continue; }
    const lab = numLabel(k);
    if (lab === null) continue;
    const [name, unit] = Array.isArray(lab) ? lab : [lab, ''];
    if (unit && typeof v === 'number' && v === 0 && /lowpass|step/.test(k)) { out.push([name, 'none', k, [k]]); continue; }
    const job = typeof v === 'string' && v.match(/^(\d{3})_/);
    const x = job ? jobs.find(y => y.name === v) : null;
    out.push([name, job ? `<a href="#${job[1]}">${esc(x ? `${jobTypeName(x.type)} ${job[1]}` : v)}</a>` : esc(fmtNum(k, v)) + (unit && typeof v === 'number' ? ` ${esc(unit)}` : ''), k, [k]]);
  }
  return {rows: out, times};
}
// a time to read: 0.05 s, 2.5 s, 1 min 53 s
function runSpanFine(sec) { return sec < 10 ? `${+sec.toPrecision(2)} s` : runSpan(sec); }
// the Numbers card without what the key-number strip above already shows (the design audit: Numbers repeated the
// strip on most pages). By the summary keys each side shows (tracked): a row goes only when every key it shows is in
// a strip cell, so "8,300 of 10,000" stays beside a strip of "8,300 used", and two quantities of one value (signed and
// absolute defocus change) are never taken for each other. A row or a cell without keys stays.
// the key-number strip a job page shows: the tomography pages' own, none for the movie pages (they fill it themselves
// as their micrographs come, setKpis), else the job's key numbers. besideStrip reads the same cells
function stripCells(j) {
  return (window.CelerisTomo && j.status === 'finished' && CelerisTomo.kpis(j)) || (OWNKPIS.includes(j.type) ? [] : kpisOf(j));
}
function besideStrip(nr, j) {
  const kp = (j && j.status === 'finished' ? stripCells(j) : []).filter(k => !k.warn);
  const inStrip = new Set(kp.flatMap(k => k.keys || []));
  if (!inStrip.size) return nr;
  // a row goes when the strip shows each of its values (by key) and each of its numbers in the same digits
  const dup = r => { const keys = r[3] || [], nums = shownNums(r[1]);
    if (!keys.length || !keys.every(k => inStrip.has(k)) || !nums.length) return false;
    // (the digits each key is shown with: a cell of one key all its numbers, a cell of several keys its numbers in
    // their order when there is one per key - "3.16 → 3.15" gives the input 3.16 and the output 3.15, never pooled)
    const seen = new Set();
    for (const c of kp) {
      const ck = c.keys || [], cn = shownNums(c.v);
      ck.forEach((k, i) => { if (!keys.includes(k)) return;
        if (ck.length === 1) cn.forEach(x => seen.add(x)); else if (cn.length === ck.length) seen.add(cn[i]); });
    }
    return nums.every(x => seen.has(x)); };
  return {rows: nr.rows.filter(r => !dup(r)), times: nr.times};
}
// a summary whose reads are listed (rd): the keys a page reads for each number it shows
// the numbers a strip cell or a Numbers row shows, as written (tags left out): a row goes only when the strip shows each
// of its numbers in the same digits (a strip's 14.2 Å does not stand for a row's 14.22 Å)
const shownNums = t => String(t ?? '').replace(/<[^>]*>/g, ' ').replace(/[−–]/g, '-').match(/-?\d+(?:[.,]\d+)*/g) || [];   // (signed: -0 is not 0)
function numsHtml({rows, times}) {
  return `<dl class="nums">${rows.map(([n, v, k]) => `<div><dt title="${esc(n)} (${esc(k)})">${esc(n)}</dt><dd>${v}</dd></div>`).join('')}</dl>`
    + (times.length ? `<h3 class="numt">Time</h3><dl class="nums">${times.map(([n, v]) => `<div><dt>${esc(n)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
       <p class="muted numnote">The method's own time; the header's "took" is the job's process from start to end.</p>` : '');
}
function stageNumbers(st, j) {
  const s = j.summary || {};
  const nr = besideStrip(numRows(s), j);
  if (!(nr.rows.length + nr.times.length) || j.status !== 'finished') { st.innerHTML = ''; return; }
  st.className = 'stage';
  // the hero: the job's main figure, large (no taller than the window), beside its numbers; its other figures are the
  // results grid
  const figs = j.files.filter(f => /\.png$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path) && !/\/movies\//.test(f.path)).slice(0, 1);
  j._heroFigs = figs.map(f => f.path);
  // the figure's title: its file name in words, or "The result" when that only repeats the job type (ctfrefine.png)
  const nm = f => { const b = f.path.split('/').pop().replace(/^j\d+_/, '').replace(/\.png$/, '').replace(/_/g, ' '); return b.replace(/ /g, '').toLowerCase() === j.type.toLowerCase() ? 'the result' : b; };
  st.innerHTML = `<div class="hero numhero ${figs.length ? '' : 'nofig'}">
    ${figs.map((f, i) => `<div class="panel nfig"><h3>${esc(figLabel(nm(f).replace(/ /g, '_')))}</h3><div class="vplot" id="nfig${i}"></div></div>`).join('')}
    <div class="panel numcard"><h3>Numbers</h3>${numsHtml(nr)}</div></div>`;
  const tall = () => Math.max(320, (parseFloat(getComputedStyle($('#main') || document.body).getPropertyValue('--hero-h')) || 700) - 60);
  // a figure of many plots (Polish: eight) becomes a board of cards, each plot at a readable size, two rows in the window
  const card = () => Math.max(220, Math.min(420, tall() / 2 - 40));
  figs.forEach(async (f, i) => {
    const box = $('#nfig' + i);
    if (window.CelerisLigRestr && await CelerisLigRestr.mount(box, {job: j, file})) return;    // web/ligrestr.js: a job with conformers.json (LigandRestraints): the 2D drawing and the 3D conformer
    if (await drawFigure(box, f, j, {maxHeight: tall, board: true, cardHeight: card}) === 'board' && box.isConnected) box.closest('.nfig').classList.add('boarded');
  });
}
// a Select job made of classes (a class gallery to show), not by values / a map score / view bins
function selectOfClasses(j) {
  const p = j.params || {};
  if (p.rules || p.regions || p.mapscore || p.rebalance) return false;
  if (Array.isArray(p.classes) || p.rejected_of) return true;
  const src = jobs.find(x => x.id === +p.source);
  return !!src && ['Class2D', 'HeteroRefine', 'Class3D', 'ModeMaps', 'InitialModel'].includes(src.type);
}
// a Select made by values (Select particles by their values), a MapScore threshold or RebalanceViews: what was kept and
// by which rule, the kept / left-out bar, its figure; "Select by values again…" for a values selection
function stageSelection(st, j) {
  const s = j.summary || {}, p = j.params || {};
  const kept = +(s.particles ?? p.particles ?? 0), rej = +(s.rejected ?? 0), tot = kept + rej;
  const src = jobs.find(x => x.id === +p.source || x.name === s.source);
  const how = p.rules || p.regions ? 'by their values' : p.mapscore ? `by their map score (MapScore ${String(p.mapscore).padStart(3, '0').slice(-3)})` : p.rebalance ? 'to even out the views' : '';
  // the note: "6,148 of 7,199 particles of 047_...: rule; rule; rule" -> one line per rule
  const note = String(s.note || p.note || ''), ci = note.indexOf(': ');
  const rules = ci > 0 ? note.slice(ci + 2).split(/;\s*/).filter(Boolean) : [];
  // the hero: the values plot of a selection by values (the chosen particles among all), else its figure; beside it
  // what was kept and by which rule. A values selection's figure then goes to Results.
  const vals = !!((p.rules || p.regions) && src && window.CelerisValuePlot && window.CelerisPlots);
  const figs = vals ? [] : j.files.filter(f => /\.png$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path)).slice(0, 1);
  j._heroFigs = figs.map(f => f.path);
  const nr = besideStrip(numRows(s, new Set(['particles', 'rejected', 'note', 'source'])), j);
  const lead = vals ? '<div class="panel nfig selplot"><h3>Chosen by their values</h3><div id="vsplot">' + skeleton('Loading the values', 'block') + '</div></div>'
    : figs.map((f, i) => `<div class="panel nfig"><h3>What was kept</h3><div class="vplot" id="nfig${i}"></div></div>`).join('');
  st.className = 'stage';
  st.innerHTML = `<div class="hero numhero ${lead ? '' : 'nofig'}">${lead}
    <div class="panel numcard selcard"><h3>Kept ${how}</h3>
      <div class="selnum"><b>${kept.toLocaleString()}</b> kept${tot ? ` of ${tot.toLocaleString()} <span class="muted">(${(100 * kept / tot).toFixed(1)} %)</span>` : ''}${src ? ` · particles of <a href="#${esc(src.name.slice(0, 3))}">${esc(jobTypeName(src.type))} ${esc(src.name.slice(0, 3))}</a>` : ''}</div>
      ${tot ? `<div class="bar selb"><div style="width:${(100 * kept / tot).toFixed(1)}%;background:var(--data)"></div></div>` : ''}
      ${rules.length ? `<h3 class="numt">${rules.length > 1 ? 'Every rule applies' : 'The rule'}</h3><ul class="selrules">${rules.map(r => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}
      ${nr.rows.length ? `<h3 class="numt">Numbers</h3>${numsHtml({rows: nr.rows, times: []})}` : ''}
      ${(p.rules || p.regions) && src ? `<div class="selact"><button id="selagain" title="the values page on the same particles, with this job's ranges and regions: change them into a new selection">Select by values again…</button></div>` : ''}
    </div></div>`;
  const tall = () => Math.max(320, (parseFloat(getComputedStyle($('#main') || document.body).getPropertyValue('--hero-h')) || 700) - 60);
  figs.forEach((f, i) => drawFigure($('#nfig' + i), f, j, {maxHeight: tall}));
  const b = $('#selagain'); if (b) b.onclick = () => valuesPage(src.name, null, {rules: p.rules || [], regions: p.regions || [], invert: !!p.invert});
  if ($('#vsplot')) valueSelectPlot(j, src);
}
// a Select made by values: its source's particles on the axes of its first region (or two of the values), the chosen
// ones highlighted (web/valueplot.js in preview: look, zoom, change axes; no drawing)
async function valueSelectPlot(j, src) {
  const p = j.params || {};
  let d;
  try { d = await api('/api/project/values?job=' + encodeURIComponent(src.name)); }
  catch (e) { if ($('#vsplot')) $('#vsplot').innerHTML = `<div class="warn err">${esc(e.message)}</div>`; return; }
  if (current !== j.name || !$('#vsplot')) return;
  const has = n => d.columns.some(c => c.name === n);
  const mh = () => (parseFloat(getComputedStyle($('#main') || document.body).getPropertyValue('--hero-h')) || 700) - 150;
  CelerisValuePlot.mount($('#vsplot'), {job: src.name, columns: d.columns, n: d.n, api, theme: THEME(), preview: true, maxHeight: mh,
    rules: () => (p.rules || []).filter(r => has(r.col)), regions: (p.regions || []).filter(r => has(r.x) && has(r.y)), invert: !!p.invert});
}
// summary keys in words: delta_median_a -> "delta median (Å)"
function human(k) {
  return k.replace(/_a$/, ' (Å)').replace(/_a2$/, ' (Å²)').replace(/_deg$/, ' (°)').replace(/_s$/, ' (s)').replace(/_pct$/, ' (%)')
    .replace(/_gb$/, ' (GB)').replace(/_/g, ' ');
}
// shares of 0 - 1 whose key does not say so (shown as a percentage, as the share / frac keys)
const SHARES = new Set(['orientation_change_over_10deg', 'at_angle_limit', 'at_shift_limit', 'density_outside_mask', 'density_outside',
  'atoms_in_box', 'atom_inclusion', 'backbone_inclusion', 'train_background', 'fit', 'pi0', 'copies_overlap_max']);
function fmtNum(k, v) {
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (v === 'True' || v === 'False') return v === 'True' ? 'yes' : 'no';
  if (typeof v !== 'number') return String(v);
  if (SHARES.has(k) && v >= 0 && v <= 1) return (100 * v).toFixed(1) + ' %';          // (0 and 1 too: these are always shares)
  if (/share|frac|_before$|_after$/.test(k) && !/^(scf|bin)_/.test(k) && k !== 'last_gain_share' && Math.abs(v) <= 1 && !Number.isInteger(v)) return (100 * v).toFixed(1) + ' %';
  return Number.isInteger(v) ? v.toLocaleString() : (+v.toPrecision(4)).toLocaleString();
}
// the job page's tabs: one row for everything below the results (figures, log, settings, files, inputs, the published
// methods it rests on, its audit entries); References and Audit trail fill their numbers once read (cite.js, audit.js)
const TAB_NAMES = {plots: 'All figures', log: 'Log', settings: 'Settings', files: 'Files', lineage: 'Made from', refs: 'References', audit: 'Audit trail'};
const paneTabs = () => ['plots', 'log', 'settings', 'files', 'lineage'].concat(typeof citationsPane === 'function' ? ['refs'] : [],
  window.CelerisAudit ? ['audit'] : []);
function tabCount(j, t) {
  if (t === 'refs' || t === 'audit') return ' <span class="cnt"></span>';
  const n = t === 'plots' ? j.files.filter(f => /\.(png|gif)$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path) && !/\/movies\//.test(f.path) && !mvPaired(j, f)).length
    : t === 'files' ? j.files.filter(f => !/\.(png|gif)$/.test(f.path) && !/\.plot\.json$/.test(f.path)).length : 0;
  return n ? ` <span class="cnt">${n}</span>` : '';
}
// the run strip of a running job (stageLive; the tomography pages, web/tomoview.js): its stages, done / current (with
// its step of n) / to come, the time left at the current pace and how long it has run. runStrip(j) -> {html, wire(),
// strip(stages, cur, it, nIt, hist, sub, starts), progress(p) (progress.py's progress.json), now(server epoch s),
// elapsed()}; its parts are found by id (#rsteps, #reta, #lel): one strip on the page
// A 2D classification's time left (its live.json history: time, box, n_rot, n_trans per iteration). Its iterations
// get longer as the working box grows (on a CPU 9 s at box 32, 200-450 s at box 92), so the mean pace so far read 2-3x
// short; here the cost per unit of work (box^2 x rotations x shifts) of the last 3 iterations, times the present
// iteration's work, for each iteration left (the box may still grow: a lower bound, much closer than the mean).
function twoDLeft(h, nIt) {
  const work = x => x.box * x.box * (x.n_rot > 0 ? x.n_rot : 1) * (x.n_trans > 0 ? x.n_trans : 1);
  const r = (h || []).filter(x => x.time > 0 && x.box > 0).slice(-3);
  if (!r.length) return null;
  const left = nIt - h[h.length - 1].it;
  if (!(left > 0)) return null;
  const c = r.map(x => x.time / work(x)).sort((a, b) => a - b)[Math.floor(r.length / 2)];
  return left * c * work(r[r.length - 1]);
}
function runStrip(j) {
  // skew: this browser's clock against the server's, from each fresh answer (j may be the page's last payload, drawn at
  // once: its `now` minutes old made the elapsed time and the time left read short - 2 of 9 min)
  const t0 = (j.params || {}).run_started;
  let skew = Date.now() / 1000 - (j.now || Date.now() / 1000);
  const html = `<div class="runstrip" id="rstrip"><div class="rsteps" id="rsteps"><div class="rstep"><div class="rsh"><b>Starting</b></div><div class="bar"><div style="width:2%;background:var(--you)"></div></div></div></div>
        <div class="reta"><b id="reta">–</b><span id="lel" class="muted"></span></div></div>`;
  // starts: {stage key: epoch s} - a started stage's name opens the Log panel at its first line (web/logview.js)
  const strip = (stages, cur, it, nIt, hist, sub, starts) => {
    if (!$('#rsteps')) return;
    const ci = Math.max(0, stages.findIndex(([k]) => k === cur));
    if (!starts && hist) {                        // a 3D job's live history: a stage starts where the one before it ended
      starts = {};
      hist.forEach((x, i) => { if (x.t && !(x.stage in starts)) starts[x.stage] = i ? hist[i - 1].t : (t0 || x.t); });
    }
    // the cells as wide as the longest name needs to fit on two lines (layout.css "the run strip": --rs-name, its
    // length in characters); rs2: some name may take two lines, so every stage's head is two lines tall and the bars of
    // a row stay level
    const rs = $('#rsteps'), longest = Math.max(0, ...stages.map(([, lab]) => String(lab).length));
    if (rs.style) rs.style.setProperty('--rs-name', String(longest));
    if (rs.classList) rs.classList.toggle('rs2', longest > 16);
    rs.innerHTML = stages.map(([k, lab], i) => {
      const done = i < ci, now = i === ci, pct = done ? 100 : now ? Math.max(2, 100 * it / Math.max(nIt, 1)) : 0;
      const at = starts && starts[k] && (done || now) && window.CelerisLog ? starts[k] : 0;
      // the running stage's detail under its bar, at the stage's width (layout.css "the run strip"); a done stage
      // says so in its title (its tick and full bar show it)
      const detail = now ? (sub != null ? sub : `${it} of ${nIt}`) : '';
      return `<div class="rstep ${done ? 'done' : now ? 'now' : ''}" title="${esc(lab)}${done ? ': done' : now ? ': running' : ''}"><div class="rsh"><span class="rmark">${done ? '✓' : i + 1}</span>${at
        ? `<button type="button" class="rslog" data-logt="${at}" title="${esc(lab)}: show the run log from where this stage began"><span class="rsn">${esc(lab)}</span></button>` : `<b class="rsn">${esc(lab)}</b>`}</div>
        <div class="bar"><div style="width:${pct.toFixed(1)}%;background:${done ? 'var(--good)' : 'var(--you)'}"></div></div>${detail ? `<div class="rsub">${esc(detail)}</div>` : ''}</div>`;
    }).join('');
    const h = (hist || []).filter(x => x.stage === cur && x.t);
    const el = t0 ? Math.max(0, Date.now() / 1000 - skew - t0) : 0;
    if ((h.length > 2 || (!hist && el && it > 1)) && nIt > it) {
      const dt = h.length > 2 ? (h[h.length - 1].t - h[0].t) / Math.max(h[h.length - 1].it - h[0].it, 1) : el / it, left = (nIt - it) * dt;
      $('#reta').textContent = (left >= 90 ? '~' + Math.round(left / 60) + ' min' : '~' + Math.round(left) + ' s') + ' left' + (ci < stages.length - 1 ? ' in this stage' : '');
    }
  };
  // any other job that reports progress (progress.py, /api/project/job's progress): its stages, the loop it is in and
  // the time left - in this stage, and in all when the job can tell
  const progress = p => {
    if (!p || !$('#rsteps')) return;
    if (p.live && p.text) {                     // cumulative Live count, no last batch's bar or session ETA
      $('#rsteps').textContent = p.text;
      $('#reta').textContent = '';
      return;
    }
    const lp = p.loop || {}, per = lp.per || 1, has = lp.n > 0;
    if (!(p.stages || []).length && !has) return;
    const sub = !has ? '' : lp.what ? `${lp.label.replace(/ \(?half.*$/, '')}: ${Math.floor(lp.it / per)} of ${Math.round(lp.n / per)} ${/s$/.test(lp.what) ? lp.what : lp.what + 's'}${lp.workers > 1 ? ` (${lp.workers} at a time)` : ''}` : `${lp.label}: ${fmt(lp.it)} of ${fmt(lp.n)}`;
    // a job that reports only a loop (no stages): the loop is its one step
    const st = (p.stages || []).length ? p.stages.map(s => [s[0], s[1]]) : [['loop', lp.label]];
    strip(st, (p.stages || []).length ? p.stage : 'loop', has ? lp.it : 0, has ? lp.n : 1, null, (p.stages || []).length ? sub : `${fmt(lp.it)} of ${fmt(lp.n)}`, p.starts);
    const span = s => s >= 3600 ? Math.floor(s / 3600) + ' h ' + String(Math.round(s % 3600 / 60)).padStart(2, '0') + ' min' : s >= 90 ? Math.round(s / 60) + ' min' : Math.round(s) + ' s';
    const age = Math.max(0, (Date.now() / 1000 - skew) - (p.t || 0));     // the file is written every few seconds
    $('#reta').textContent = (j.params || {}).live ? '' : p.left_s != null ? '~' + span(Math.max(0, p.left_s - age)) + ' left'
      : lp.left != null ? '~' + span(Math.max(0, lp.left - age)) + ' left in this step' : 'estimating…';
    if (p.note && p.note.text) $('#reta').textContent += ' · ' + p.note.text;   // e.g. picks so far (progress.note)
  };
  const wire = () => {
    if (!$('#rsteps')) return;
    $('#rsteps').addEventListener('click', e => {    // a stage's name: the Log panel from its first line
      const b = e.target.closest("[data-logt]"); if (!b) return;
      if (tab !== 'log') { const tb = document.querySelector('.tabs button[data-t="log"]'); if (tb) tb.click(); }
      if (logView) logView.jumpTime(+b.dataset.logt);
    });
  };
  const elapsed = () => {
    if (!t0 || !$('#lel')) return;
    const s = Math.max(0, Date.now() / 1000 - skew - t0);
    $('#lel').textContent = `running for ${s >= 3600 ? Math.floor(s / 3600) + ' h ' : ''}${Math.floor(s % 3600 / 60)} min ${Math.floor(s % 60)} s`;
  };
  return {html, wire, strip, progress, elapsed, now: t => { if (t) skew = Date.now() / 1000 - t; }};
}
// a running 3D job's half-map FSC (live.py "fsc", per model, each shell k at k / box_a 1/Å) and every iteration's before
// it (live.py "fsc_history", kept in live3d.json: a reload shows them all) on the same axes: the newest brightest and
// widest, older ones darker and greyer by age (web/fscage.js, towards the card's background), its iteration marked at
// its 0.143 crossing; hover names each curve's iteration; 0.143 dashed
function liveFsc(P, T, d, spec = null) {    // spec: web/charts.json "fsc" (its ticks, reference lines, axis name)
  const el = $('#l3f'); if (!el || !d.fsc) return;
  const cols = Array.from({length: 10}, (_, m) => CLASSCOL(m));     // (the classes' ten colours, as the charts beside it)
  const ba = d.fsc.box_a, cv = d.fsc.curves || [], K = cv.length, FA = window.CelerisFscAge;
  // older dashboards' jobs (no fsc_history) and a step not yet in it: the current curve alone
  let hist = (d.fsc_history || []).slice();
  const top = hist[hist.length - 1];
  if (!top || top.it !== d.fsc.it || top.stage !== d.fsc.stage) hist.push({it: d.fsc.it, stage: d.fsc.stage, box_a: ba, step: 1, curves: cv});
  const tr = FA ? FA.historyTraces(hist, {colors: cols, bg: T.surface}) : cv.map((c, m) => c && {type: 'scatter', mode: 'lines', x: c.map((_, k) => k / ba), y: c,
    line: {color: cols[m % cols.length], width: 1.8}, showlegend: false}).filter(Boolean);
  if (K > 1) tr.forEach(t => { if (t.meta && t.meta.newest) { t.showlegend = true; t.name = `class ${t.meta.model + 1}`; } });   // the classes' colours named
  const nIt = tr.filter(t => t.meta && t.meta.model === 0).length;
  const xmax = Math.max(...cv.filter(Boolean).map(c => (c.length - 1) / ba), 0.05);
  const ticks = [30, 15, 10, 7, 5, 4, 3.5, 3, 2.5, 2].filter(v => 1 / v <= xmax * 1.001);
  // the newest curve's iteration, at its 0.143 crossing (the first model's: a classification's classes are in the hover)
  const c0 = cv.find(Boolean), xc = c0 && FA ? FA.crossing(c0, 1, ba) : null;
  const right = xc == null || xc > 0.55 * xmax;      // (the label on the side with room)
  const ann = c0 ? [{x: xc != null ? xc : (c0.length - 1) / ba, y: xc != null ? 0.143 : c0[c0.length - 1], xanchor: right ? 'right' : 'left', yanchor: 'bottom',
    ax: xc == null ? -6 : right ? -14 : 14, ay: -22, showarrow: xc != null, arrowcolor: T.ink3, arrowwidth: 1, arrowhead: 0,
    text: `it ${d.fsc.it}` + (xc ? ` · ${(1 / xc).toFixed(2)} Å` : ''), font: {size: 10.5, color: T.ink}, bgcolor: T.surface}] : [];
  P.react(el, tr, plotLayout(T, `<b>FSC</b> at step ${d.fsc.it}` + (nIt > 1 ? ` <span style="font-size:10.5px;color:${T.ink3}">· ${nIt} steps, older darker</span>` : ''),
    {showlegend: K > 1, height: 230, margin: {l: 38, r: 8, t: 30, b: 34}, annotations: ann,
    xaxis: {title: {text: spec ? spec.xlabel : 'resolution (Å)', standoff: 4}, tickvals: ticks.map(v => 1 / v), ticktext: ticks.map(String), range: [0, xmax]},
    yaxis: spec ? {range: [-0.05, 1.02], tickvals: spec.yticks, ticktext: spec.yticklabels} : {range: [-0.05, 1.02], dtick: 0.5},
    shapes: (spec ? spec.lines : [{y: 0.143, colour: 'ink3', dash: 'dash'}]).map(l => ({type: 'line', xref: 'paper', x0: 0, x1: 1, y0: l.y, y1: l.y,
      line: {color: chartColour(T, l.colour), width: 1, dash: chartDash(l.dash)}, layer: 'below'}))}),
    {displaylogo: false, responsive: true, displayModeBar: false});
}
// a running 3D job's orientations at this step (live.py "angles": a tilt x rot histogram), each bin relative to what
// a uniform distribution puts in it (bins are equal in angle, not area: sin(tilt) weights them), on the angular
// distribution figure's scale (plotstyle views / project.html --views-0..6: cyan fewer, grey uniform, amber more,
// 1/8x - 8x in log2 steps; a bin with no view left empty), and how evenly they cover the sphere
const VIEW_STOPS = 3;
function viewsScale() {
  const c = [0, 1, 2, 3, 4, 5, 6].map(k => css('--views-' + k));
  return c.every(Boolean) ? c.map((x, k) => [k / 6, x]) : [[0, css('--data-dim')], [1, css('--s1')]];
}
function liveAngles(P, T, d) {
  const el = $('#l3a'), a = d.angles; if (!el || !a) return;
  const nt = a.tilt_bins, nr = a.rot_bins;
  const x = Array.from({length: nr}, (_, i) => -180 + (i + 0.5) * 360 / nr), y = Array.from({length: nt}, (_, i) => (i + 0.5) * 180 / nt);
  const tot = a.counts.reduce((s, r) => s + r.reduce((u, v) => u + v, 0), 0) || 1;
  const share = y.map((_, i) => (Math.cos(Math.PI * i / nt) - Math.cos(Math.PI * (i + 1) / nt)) / (2 * nr));   // of the sphere, per bin
  const rel = a.counts.map((r, i) => r.map(v => v > 0 ? v / (tot * share[i]) : null));
  const z = rel.map(r => r.map(v => v == null ? null : Math.max(-VIEW_STOPS, Math.min(VIEW_STOPS, Math.log2(v)))));
  const what = {refine: 'every particle', sgd: 'this round\'s particles', classes: 'the class averages, by their particles'}[a.stage] || 'the particles';
  const lab = k => (k < 0 ? '1/' + 2 ** -k : String(2 ** k)) + '×';
  P.react(el, [{type: 'heatmap', x, y, z, customdata: rel, colorscale: viewsScale(), zmin: -VIEW_STOPS, zmax: VIEW_STOPS, hoverongaps: false,
    colorbar: {thickness: 8, len: 0.86, x: 1.01, xpad: 2, outlinewidth: 0, tickvals: [-3, -2, -1, 0, 1, 2, 3], ticktext: [-3, -2, -1, 0, 1, 2, 3].map(lab), tickfont: {size: 9.5, color: T.ink3}},
    hovertemplate: 'rot %{x:.0f}°, tilt %{y:.0f}°: %{customdata:.2f}× uniform<extra></extra>'}],
    plotLayout(T, `<b>Orientations</b> at step ${a.it} <span style="font-size:10.5px;color:${T.ink3}">× uniform</span>`, {height: 230, margin: {l: 38, r: 44, t: 30, b: 34},
      xaxis: {title: {text: 'rot (°)', standoff: 4}, range: [-180, 180], dtick: 90}, yaxis: {title: {text: 'tilt (°)'}, range: [180, 0], dtick: 45}}),
    {displaylogo: false, responsive: true, displayModeBar: false});
  const note = $('#l3an');
  if (note) note.textContent = `${what}: ${Math.round(100 * a.coverage)}% of the sphere has views (empty bins: none)` + (a.half_in != null
    ? `; half of them lie in ${Math.round(100 * a.half_in)}% of it (about 45% for even coverage${a.half_in < 0.2 ? ': preferred orientation' : ''})` : '') + '. Cyan: fewer than uniform, amber: more.';
}
// a running job: time, the last lines of its log and its newest figure, as they come
function stageLive(st, j) {
  st.className = 'stage';
  const rs = runStrip(j), strip = rs.strip, runProgress = rs.progress;
  const lbody = `<div class="lbody nofig" id="lbody"><pre class="log ltail" id="ltail">waiting for the first lines of the log…</pre>
      <figure class="lfig" id="lfig"></figure></div>`;
  st.innerHTML = `<div class="live">${rs.html}
      <div class="lhead"><span class="muted">Last line:</span> <span id="llast" class="lastline"></span></div>
      ${LIVE3D.includes(j.type) ? `<div class="l3grid"><div class="l3left"><div id="l3d"><div class="muted" style="padding:14px 4px">The map appears here once the job has made one.</div></div>${lbody}</div>
        <aside class="vside" id="l3side"></aside></div>` : ''}
      ${j.type === 'Class2D' ? `<div id="lgal"><div class="muted" style="padding:18px 4px">The classes appear here after the first iteration.</div></div>` : ''}
      ${LIVE3D.includes(j.type) ? '' : lbody}</div>`;
  let offset = 0, text = '', lastFig = '', n = 0, liveAt = 0, at3d = 0, plotsFor = -1;    // plotsFor: the figure count the Plots tab's list was last read for
  const STAGES3D = {InitialModel: [['classes', 'Class averages'], ['sgd', 'Projection matching'], ['refine', 'Refinement'], ['class3d', '3D classes']],
    Refine3D: [['refine', 'Refinement']], LocalRefine: [['refine', 'Local refinement']], HeteroRefine: [['refine', 'Multi-model refinement'], ['class3d', 'Classes']],
    Class3D: [['class3d', '3D classification']], TomoRefine3D: [['refine', 'Subtomogram refinement']]};
  const live3d = async () => {                       // a 3D job's current maps (live.py), as they change: every model
    const d = await api('/api/project/live3d?job=' + encodeURIComponent(name));
    const frame = v3frame(), step = d.updated + '/' + frame;
    if (!d.maps || step === at3d || current !== name || !$('#l3d')) return;
    at3d = step;
    // (an InitialModel started from the particles has no class stage)
    strip((j.type === 'InitialModel' && (j.params || {}).start === 'particles' ? STAGES3D.InitialModel.slice(1) : STAGES3D[j.type]) || [[d.stage, d.stage]], d.stage, d.it, d.n_iter, d.history);
    const stage = {sgd: 'Projection matching', refine: 'Refinement', classes: 'From the class averages', class3d: '3D classification'}[d.stage] || d.stage;
    const K = d.maps.length, cnt = d.counts || [], tot = cnt.reduce((a, b) => a + (b || 0), 0);
    const views = await Promise.all(d.maps.map(m => api(mapViewsUrl(m, frame)).catch(() => null)));
    if (current !== name || !$('#l3d') || step !== at3d || frame !== v3frame()) return;
    const tile = (x, cls = '') => `<figure class="${cls}"><img data-cm src="${x.src}" alt="${esc(x.label)}"><figcaption>${esc(x.label.replace('Fourier section', 'Fourier'))}</figcaption></figure>`;
    const ll = ($('#llast') || {}).textContent || '', mm = ll.match(/align ([\d.]+) A, step ([\d.]+) deg, pose change median ([\d.]+) deg \(90%: ([\d.]+)\)/);
    const best = Math.min(...(d.history || []).map(x => (x.res || [])[0]).filter(x => x > 0));
    const hxs = (d.history || []).filter(x => x.helical), hxl = hxs.length ? hxs[hxs.length - 1].helical : null;   // helical: rise / twist per half
    const rows = [['Step', `${d.it} of ${d.n_iter}`], ...(K === 1 && (d.res || [])[0] != null ? [['Resolution now', d.res[0].toFixed(2) + ' Å']] : []),
      ...(hxl ? [['Rise now', hxl.rise_a.map(x => x.toFixed(4)).join(' / ') + ' Å'], ['Twist now', hxl.twist_deg.map(x => x.toFixed(3)).join(' / ') + '°']] : []),
      ...(K === 1 && isFinite(best) ? [['Best so far', best.toFixed(2) + ' Å']] : []),
      ...(mm ? [['Aligning at', mm[1] + ' Å'], ['Angular step', mm[2] + '°'], ['Pose change', `${mm[3]}° median · 90%: ${mm[4]}°`]] : []),
      ...(K > 1 ? d.maps.map((_, k) => [`Class ${k + 1}`, `${cnt[k] != null ? fmt(cnt[k]) : '–'}${(d.res || [])[k] != null ? ' · ' + d.res[k].toFixed(1) + ' Å' : ''}`]) : []),
      ['Shown at', d.apix.toFixed(2) + ' Å/px']];
    $('#l3d').innerHTML = `<div class="gal-tools"><div class="sum">${esc(stage)}, step <b>${d.it}</b> of ${d.n_iter}${K > 1 ? ' · ' + K + ' classes' : ''}</div>
        ${frameMenu('l3frame')}${cmapPicker()}<button class="quiet" id="l3dv">Show the current map${K > 1 ? 's' : ''} in 3D</button></div>
      <div class="l3m ${K > 1 ? 'multi' : ''}">${views.map((v, k) => v ? `<div class="l3card"><div class="l3t"><b>${K > 1 ? 'Class ' + (k + 1) : 'Map'}</b>
          ${cnt[k] != null ? `<span>${fmt(cnt[k])} particles${tot ? ' · ' + (100 * cnt[k] / tot).toFixed(1) + '%' : ''}</span>` : ''}
          ${(d.res || [])[k] != null ? `<span>${d.res[k].toFixed(1)} Å</span>` : ''}
          <span class="muted">${CelerisViewFrame.extent(v)}</span></div>
          <div class="l3row">${(K > 1 ? v.views.slice(0, 3) : v.views).map(x => tile(x)).join('')}${(v.fourier || []).slice(0, K > 1 ? 1 : 3).map(x => tile(x, 'four')).join('')}</div></div>` : '').join('')}</div>`;
    if ($('#l3side')) $('#l3side').innerHTML = `<div class="vcard"><h3>Progress</h3><table class="vst">${rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join('')}</table></div>
        ${d.fsc ? '<div class="vcard"><div id="l3f"></div></div>' : ''}${d.angles ? '<div class="vcard"><div id="l3a"></div><p class="muted l3an" id="l3an"></p></div>' : ''}
        <div class="vcard"><div id="l3h"></div></div>${hxl ? '<div class="vcard"><div id="l3x"></div></div>' : ''}${K > 1 ? '<div class="vcard"><div id="l3c"></div></div>' : ''}`;
    recolor($('#l3d'));
    $('#l3frame').onchange = e => {
      CelerisViewFrame.save(e.target.value);
      live3d().catch(() => { at3d = 0; });   // retry on the next poll
    };
    $('#l3dv').onclick = () => openViewer($('#stage'), j, d.maps.map(path => ({path})), {liveAt: d.updated, back: () => showJob(name), backLabel: 'Back to the progress'});
    const P = await CelerisPlots.plotly(), T = THEME(), h = d.history || [];
    if (current !== name) return;
    const C = await chartSpec().catch(() => null);        // web/charts.json (without it: the rest of the update goes on)
    if (current !== name) return;
    liveFsc(P, T, d, C && C.fsc); liveAngles(P, T, d);
    if (!$('#l3h') || !h.length) return;
    // web/charts.json "resolution_history" / "class_sizes" (the finished job's progress figure, plots3d.py, draws the same)
    // (without web/charts.json: these two charts say so; the rise / twist chart needs no description)
    const rh = C && C.resolution_history, cz = C && C.class_sizes, nod = '<span class="muted">This chart could not be drawn: the chart descriptions did not load.</span>';
    if (!C) { $('#l3h').innerHTML = nod; if ($('#l3c')) $('#l3c').innerHTML = nod; }
    else {
      if (current !== name || !$('#l3h')) return;
      const nall = Math.max(...h.map(x => (x.res || []).length), 1), nm = Math.min(nall, rh.max_classes);
      const step = h.map((_, i) => i + 1), lab = h.map(x => (x.stage === 'sgd' ? 'projection matching' : x.stage) + ' ' + x.it);
      const tr = Array.from({length: nm}, (_, m) => ({type: 'scatter', mode: 'lines+markers', name: nm > 1 ? 'class ' + (m + 1) : 'resolution',
        x: step, y: h.map(x => (x.res || [])[m]), text: lab, line: {color: CLASSCOL(m), width: 1.8}, marker: {size: rh.marker_size}, hovertemplate: '%{text}: %{y:.2f} Å<extra></extra>'}));
      const SN = {classes: 'class averages', sgd: 'projection matching', refine: 'refinement', class3d: '3D classes'};
      const cuts = h.map((x, i) => i && x.stage !== h[i - 1].stage ? i + 0.5 : null).filter(x => x != null);
      const starts = [0.5, ...cuts];
      P.react($('#l3h'), tr, plotLayout(T, `<b>${esc(rh.title)}</b> per step${nall > nm ? ` · first ${nm} classes shown` : ''}`, {showlegend: nm > 1, height: 230, margin: {l: 38, r: 8, t: 30, b: 34},
        shapes: cuts.map(x => ({type: 'line', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: {color: T.axis, width: 1, dash: 'dot'}})),
        annotations: starts.map((x, i) => ({x, xanchor: 'left', y: 1, yref: 'paper', yanchor: 'top', showarrow: false, text: SN[h[Math.ceil(x) - 1].stage] || h[Math.ceil(x) - 1].stage, font: {size: 10.5, color: T.ink3}})),
        xaxis: {title: {text: 'step', standoff: 4}, tickformat: 'd', dtick: Math.max(1, Math.ceil(h.length / 8))}, yaxis: {title: {text: rh.ylabel}}}), {displaylogo: false, responsive: true, displayModeBar: false});
    }
    if (hxl && $('#l3x')) {                         // the rise / twist search per step (each half; the same while joined)
      const tx = [];
      [0, 1].forEach(k => {
        const hk = h.filter(x => x.helical), xs = hk.map(x => h.indexOf(x) + 1), hl = `half ${k + 1}`;
        tx.push({type: 'scatter', mode: 'lines+markers', name: 'rise ' + hl, x: xs, y: hk.map(x => x.helical.rise_a[k]), line: {color: css('--s1'), width: 1.6, dash: k ? 'dot' : 'solid'}, marker: {size: 4},
          hovertemplate: `rise ${hl}: %{y:.4f} Å<extra></extra>`});
        tx.push({type: 'scatter', mode: 'lines+markers', name: 'twist ' + hl, x: xs, y: hk.map(x => x.helical.twist_deg[k]), yaxis: 'y2', line: {color: css('--s2'), width: 1.6, dash: k ? 'dot' : 'solid'}, marker: {size: 4},
          hovertemplate: `twist ${hl}: %{y:.3f}°<extra></extra>`});
      });
      P.react($('#l3x'), tx, plotLayout(T, '<b>Rise / twist</b> per step', {showlegend: false, height: 230, margin: {l: 52, r: 52, t: 30, b: 34},
        xaxis: {title: {text: 'step', standoff: 4}, tickformat: 'd', dtick: Math.max(1, Math.ceil(h.length / 8))}, yaxis: {title: {text: 'rise (Å)'}, tickformat: '.3f'},
        yaxis2: {title: {text: 'twist (°)'}, overlaying: 'y', side: 'right', tickformat: '.2f', showgrid: false}}), {displaylogo: false, responsive: true, displayModeBar: false});
    }
    if (C && K > 1 && $('#l3c')) {
      const hc = h.filter(x => x.counts && x.counts.length === K);
      const pct = hc.map(x => { const t = x.counts.reduce((a, b) => a + (b || 0), 0) || 1; return x.counts.map(v => 100 * (v || 0) / t); });
      // (the class number on the last bar, dark on the light colours, as the figure has it)
      const tc = Array.from({length: K}, (_, m) => ({type: 'bar', name: 'class ' + (m + 1), width: cz.bar_width,
        x: hc.map(x => h.indexOf(x) + 1), y: pct.map(p => p[m]), customdata: hc.map(x => (x.stage === 'sgd' ? 'projection matching' : x.stage) + ' ' + x.it),
        marker: {color: CLASSCOL(m), line: {color: T.surface, width: 1}},
        text: pct.map((p, i) => i === pct.length - 1 && p[m] >= cz.label_min_pct ? String(m + 1) : ''), textposition: 'inside', insidetextanchor: 'middle',
        textfont: {size: 10, color: labelOn(CLASSCOL(m), cz.label_colours)}, hovertemplate: `class ${m + 1}: %{y:.1f}%<extra>%{customdata}</extra>`}));
      P.react($('#l3c'), tc, plotLayout(T, `<b>${esc(cz.title)}</b> <span style="font-size:10.5px;color:${T.ink3}">${esc(cz.subtitle)}</span>`, {showlegend: false, height: 230, margin: {l: 38, r: 8, t: 30, b: 34},
        barmode: 'stack', bargap: 1 - cz.bar_width,
        xaxis: {title: {text: 'step', standoff: 4}, tickformat: 'd'}, yaxis: {title: {text: cz.ylabel}, range: [0, 100]}}), {displaylogo: false, responsive: true, displayModeBar: false});
    }
  };
  const name = j.name;
  rs.wire();
  const liveClasses = async () => {                 // a Class2D job's live.json: the classes as they form
    const d = await api('/api/project/live?job=' + encodeURIComponent(name));
    if (!d.classes || d.updated === liveAt || current !== name || !$('#lgal')) return;
    liveAt = d.updated;
    strip(d.round ? [['r', `Round ${d.round}${d.streaming ? ' (extraction running)' : ', final'}`]] : [['c', '2D classification']], d.round ? 'r' : 'c', d.it, d.n_iter, null);
    const tl = twoDLeft(d.history, d.n_iter);        // (the strip's mean pace replaced by the recent work-scaled one)
    if (tl != null && $('#reta')) $('#reta').textContent = '~' + (tl >= 3600 ? Math.floor(tl / 3600) + ' h ' + String(Math.round(tl % 3600 / 60)).padStart(2, '0') + ' min'
      : tl >= 90 ? Math.round(tl / 60) + ' min' : Math.round(tl) + ' s') + ' left' + (d.round && d.streaming ? ' in this round' : '');
    const rnd = d.round ? `Round <b>${d.round}</b> on ${fmt(d.particles)} particles${d.streaming ? ' (extraction still running)' : ' (all particles: final round)'} · ` : '';
    $('#lgal').innerHTML = `<div class="gal-tools"><div class="sum">${rnd}Iteration <b>${d.it}</b> of ${d.n_iter} · ${d.res} Å · ${d.changed}% changed class · ${d.classes.length} classes</div></div>
      <div class="gal">${d.classes.map(c => `<div class="cls" style="cursor:default"><img src="${c.images[0]}" alt="class ${c.cls}">
        <div class="lab"><span>${c.cls}</span><span>${fmt(c.n)} · ${(100 * c.share).toFixed(1)}%</span></div></div>`).join('')}</div>`;
  };
  const tick = async () => {
    clearTimeout(liveTimer);
    if (current !== name || !$('#ltail')) return;
    if (tabHidden()) { liveTimer = setTimeout(tick, 3000); return; }     // (asks again once the tab shows)
    rs.elapsed();
    try {
      // (the log asked beside the live picture, not after its answer: over a slow link each waited for the other)
      const logAsked = api(`/api/project/log?job=${encodeURIComponent(name)}&${offset ? 'offset=' + offset : 'tail=200000'}`);     // (the strip keeps 400 lines)
      logAsked.catch(() => {});
      if (j.type === 'Class2D') await liveClasses();
      if (LIVE3D.includes(j.type)) await live3d();
      const d = await logAsked;
      if (d.text) {
        text = (text + d.text).split('\n').slice(-400).join('\n'); offset = d.offset;
        const lines = text.trimEnd().split('\n');
        $('#ltail').textContent = lines.slice(-18).join('\n');
        $('#llast').textContent = lines[lines.length - 1].replace(/^\S+ \S+ /, '');
      }
      if (n++ % 2 === 0) {                     // every ~6 s: new figures
        const jj = await api('/api/project/jobstate?job=' + encodeURIComponent(name));   // (status, progress, figures: not the whole job)
        if (current !== name) return;
        rs.now(jj.now);
        if (jj.status !== 'running') { await load(); return showJob(name, false); }
        if (jj.progress && !LIVE3D.includes(j.type) && j.type !== 'Class2D') runProgress(jj.progress);
        const figs = jj.figures;                     // (newest first; no .light / .dark copies)
        const mv = jj.movie;
        const newest = figs[0] ? figs[0].path + '?' + figs[0].mtime : mv || '';
        if (newest && newest !== lastFig) {
          lastFig = newest;
          const path = newest.split('?')[0];
          $('#lbody').classList.remove('nofig');
          $('#lfig').innerHTML = `<img src="${file(path)}&t=${Date.now()}" alt="newest figure"><figcaption>${esc(path.split('/').pop().replace(/^j\d+_/, '').replace('.png', '').replace(/_/g, ' '))}</figcaption>`;
        }
        // the open Plots tab, on its own: its file list is asked when the figures' count differs from what it shows,
        // again at each poll until it arrives (a failed request does not hold the strip's figure above back)
        if (tab === 'plots' && figs.length !== plotsFor && figs.length !== $('#pane').querySelectorAll('.fig').length) {
          let files = null;
          try { files = (await api('/api/project/job?job=' + encodeURIComponent(name))).files; } catch (e) { /* the next poll */ }
          if (current !== name) return;
          if (files) { plotsFor = figs.length; j.files = files; if (tab === 'plots') renderPane(j); }
        }
      }
    } catch (e) { /* the next tick tries again */ }
    liveTimer = setTimeout(tick, 3000);
  };
  tick();
}
// FilamentNet's micrograph views; magma colour map (256 entries) for the probability map
// a Denoise job's pictures beside the micrograph (dash.js stageMicPanel, the Tools panel's Display group; key D)
const DNMODES = [['raw', 'Raw', 'the micrograph itself (low-passed by the slider)'], ['den', 'Denoised', 'as the Denoise job made it'],
  ['split', 'Split', 'raw on the left, denoised on the right of a divider you drag'], ['side', 'Side by side', 'raw and denoised next to each other, zoomed together']];
const MPVIEWS = [['mic', 'Micrograph', 'the micrograph with the traced filaments'], ['prob', 'Probability', 'the network\'s probability of a filament axis at each point'],
  ['over', 'Overlay', 'the probability in colour over the micrograph'], ['dir', 'Direction', 'the direction of the filament the network sees at each point, by colour']];
const MAGMA = (() => {
  const k = [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]];
  return Array.from({length: 256}, (_, i) => { const t = i / 255 * (k.length - 1), a = Math.floor(t), b = Math.min(a + 1, k.length - 1), f = t - a;
    return k[a].map((v, c) => Math.round(v + f * (k[b][c] - v))); });
})();
// movie jobs, while they run and after: counters, one micrograph (render, power spectrum vs CTF, its numbers) and every
// micrograph's numbers as charts; click a point to open that micrograph (live processing during collection)
// "Every micrograph": one Plotly figure of compact charts, CHART_ROW px a row, as many columns as ~300 px each allows
const CHART_ROW = 160;
function chartCols(w) { return Math.max(1, Math.min(5, Math.floor(w / 300))); }
function stageMicPanel(st, j) {
  st.className = 'stage';
  const name = j.name, pickMode = ['Pick', 'DeepPick', 'FilamentNet'].includes(j.type);     // a Pick / DeepPick job: its picks; MotionCtf: motion and CTF
  const filMode = pickMode && +(j.params || {}).filament_width_a > 0;     // filaments: traced (Pick) or learned (FilamentNet), as segments
  const learned = ['DeepPick', 'FilamentNet'].includes(j.type);          // a trained picker: its training numbers beside the controls
  const netMaps = j.type === 'FilamentNet' && j.status === 'finished';     // the network's probability maps: a view switch
  // an Extract job (pages.js stageExtract): the plots of every micrograph first, then the micrograph with the boxes
  // cut from it (extractview.py: centres, the picks of re-centred boxes, picks not extracted and why); click a box
  const exMode = j.type === 'Extract', listMode = pickMode || exMode;
  // a Denoise job (denoise.py): only the micrograph viewer - raw / denoised / split / side by side, its held-out gain
  const dnPage = j.type === 'Denoise';
  let running = j.status === 'running', fam = null;
  const local = !$('#kpis');                        // shown on the Live page: the stage carries its own key numbers
  const listHtml = `<div class="panel mpl" id="mpl"><div class="mplh"><b>Micrographs</b><select id="mpls" aria-label="order of the micrographs">
              <option value="i">in order</option><option value="most">most ${exMode ? 'particles' : filMode ? 'filaments' : 'picks'} first</option><option value="few">fewest first</option><option value="none">without ${exMode ? 'particles' : filMode ? 'filaments' : 'picks'}</option><option value="star">starred</option></select></div>
              <div class="mplw" tabindex="0" role="region" aria-label="micrographs, one row each"><table><thead><tr><th>#</th><th>micrograph</th>${filMode ? '<th class="n" title="filaments kept">fil.</th><th class="n" title="segments kept">seg.</th>' : exMode ? '<th class="n" title="particles extracted">ptcls</th>' : '<th class="n">picks</th>'}<th class="n" title="defocus (µm)">µm</th></tr></thead><tbody id="mplb"></tbody></table></div></div>`;
  // the charts: compact rows in as many columns as the card's width holds, the card no taller than --mpch-h (it scrolls
  // inside), and the section folds (kept: celeris-mpall-fold) - so the micrograph and its tools stay on the screen.
  // Below the micrograph (MotionCtf, Pick, Live) it is the page's second part: data-below-ok for dashboard_layout.py
  const allFold = (() => { try { return localStorage.getItem('celeris-mpall-fold') === '1'; } catch (e) { return false; } })();
  const allHtml = `<section class="jsec mpall${allFold ? ' fold' : ''}" id="mpall"${exMode ? '' : ' data-below-ok'}><h2><button class="quiet mpfold" id="mpfold" aria-expanded="${!allFold}" aria-controls="mpallb" title="fold or show the charts of every micrograph">Every micrograph</button> <span class="muted mpallh">click a point to open that micrograph${pickMode ? '' : ' · drag a box or lasso (or across a histogram) to select micrographs'}</span><span class="muted mpchn" id="mpchn"></span></h2>
      <div class="mpallb" id="mpallb">
      ${pickMode ? '<div class="mpsum" id="pkplots"><div id="pkper"></div><div id="pkdef"></div></div>' : '<div class="mplim panel" id="mplim"></div><div class="mlsel panel" id="mlsel" hidden></div>'}
      <div class="rcard mpcharts" id="mpchartsw" tabindex="0" role="region" aria-label="every micrograph: plots"><div id="mpcharts"></div></div></div></section>`;
  // the micrograph and one bar above it (‹ › and its number, the name, ★, the zoom, Tools ▾); every control of the
  // micrograph is in the Tools panel (web/mictools.js CelerisMicTools.panel), the side keeps what it says about it
  const heroHtml = `${exMode ? '<section class="jsec exmic"><h2>Micrograph and its particles <span class="muted">click a box to see that particle · ← → the next micrograph</span></h2>' : ''}
    <div class="hero mphero${dnPage ? ' dn' : ''}">
      <figure class="mpmic"><div class="mpcv"><canvas id="mpc" aria-label="micrograph"></canvas><canvas id="mpc2" class="mpc2" aria-label="the denoised micrograph" hidden></canvas></div>
        ${dnPage ? '<figcaption class="mpheld" id="mpheld"><span id="mpstate"></span> <span id="mpn" class="muted"></span><span id="mpheldv"></span></figcaption>' : ''}</figure>
      ${dnPage ? '' : `<div class="hside mpside">
        <div class="mpgrid">
          ${listMode ? '' : `<figure class="mpps"><img id="mpps" alt="power spectrum and CTF fit"><figcaption><span id="mppscap">spectrum · fitted CTF · ring: fit resolution</span></figcaption></figure>`}
          <div class="panel mpctl">
            <div class="lhead"><span id="mpstate"></span> <span id="mpn" class="muted"></span></div>
            ${netMaps ? '<div id="mpvl" class="muted mpvl"></div>' : ''}
            ${exMode ? '<div class="muted exleg" id="exleg"></div>' : ''}
            <table class="mpt" id="mpt"></table>
            <div id="mpdet"></div>
            <div id="llast" class="muted lastline"></div>
          </div>
          ${pickMode ? `<div class="panel thg"><div id="pkscore" class="pkhist" data-fit-height></div><div id="pkcrops"></div></div>
            ${listHtml}
            ${learned ? '<div class="panel mptrain" id="mptrain"></div>' : ''}`
          : exMode ? `<div class="panel exsel" id="exsel"><div class="muted">Click a box on the micrograph to see that particle as the stack holds it.</div></div>${listHtml}`
          : '<div class="mpplots mcplots"><div id="mpmot" data-fit-height></div><div id="mploc" data-fit-height></div><div id="mppz" data-fit-height></div><div id="mpctf" data-fit-height></div></div>'}
        </div>
      </div>`}
    </div>${exMode ? '</section>' : ''}`;
  st.innerHTML = `<div class="mp ${pickMode ? 'pk' : exMode ? 'ex' : dnPage ? 'dn' : 'mc'}">${local ? '<div class="kstrip local"></div>' : ''}
    ${exMode ? allHtml + heroHtml + '<div id="xextra" class="xextra" data-below-ok></div>' : dnPage ? heroHtml : heroHtml + allHtml}</div>`;
  // the Tools panel: the bar's ‹ › and name, then the groups (mictools adds Measure, Save and the scale bar, stars.js
  // the star and its tags)
  // (mictools.js not loaded: the same controls in a plain block under the micrograph, so the panel still works)
  const TP = window.CelerisMicTools ? CelerisMicTools.panel({host: st.querySelector('.mpmic'), before: st.querySelector('.mpcv')}) : (() => {
    const box = document.createElement('div'); box.className = 'mpctl mpfall';
    box.innerHTML = '<div class="mpnav"><span class="mtp-nav"></span><span class="mtp-name"></span><span class="mtp-star"></span><span class="mtp-end"></span></div>';
    st.querySelector('.mpmic').appendChild(box);
    return {slot: n => box.querySelector('.mtp-' + n), add: (g, c) => { const d = document.createElement('div'); d.className = 'mpctl'; if (typeof c === 'string') d.innerHTML = c; else d.appendChild(c); box.appendChild(d); return d; },
      label() {}, refresh() {}, show() {}, open() {}, close() {}, group: () => null, bar: box, root: box, fallback: true};
  })();
  {
    TP.slot('nav').innerHTML = `<button type="button" id="mpp" aria-label="previous micrograph" title="previous micrograph (←)">‹</button><input type="range" id="mpr" min="1" max="1" value="1" aria-label="micrograph"><button type="button" id="mpx" aria-label="next micrograph" title="next micrograph (→)">›</button>`;
    TP.slot('name').innerHTML = '<span id="mpcap"></span>';
    if (exMode) TP.label('picks', 'Particles'); else if (filMode) TP.label('picks', 'Filaments');
    TP.add('display', `<label class="tog"><input type="checkbox" id="mpf" ${running ? 'checked' : ''}> Follow the newest micrograph</label>
      <div class="lp"><label for="mplp">Low-pass filter</label><input type="range" id="mplp" min="0" max="60" step="1"><span id="mplpv"></span></div>
      <div class="lp"><label for="mpct" title="the grey levels' spread about the middle of the window (Levels: Auto or Range)">Contrast</label><input type="range" id="mpct" min="0.5" max="4" step="0.1"><span id="mpctv"></span></div>
      <div id="mpmdc"></div>
      <div class="mpdnrow" id="mpdnl" ${dnPage ? '' : 'hidden'} title="the micrograph as a Denoise job made it (Noise2Noise): for looking at and picking by eye only - particles are always cut from the micrograph itself">
        <div class="mpdnh">Denoised <span id="mpdnj" class="muted"></span></div>
        <span class="seg" id="mpdns" role="radiogroup" aria-label="raw or denoised">${DNMODES.map(([k, l, t]) => `<button type="button" role="radio" data-m="${k}" title="${t}">${l}</button>`).join('')}</span>
        <div class="mpdnz" id="mpdnz" hidden role="status"></div>
        <div class="mtp-hint">D: raw ↔ denoised. Split: drag the divider on the micrograph. Low-pass acts on the raw micrograph only.${dnPage ? '' : ' Without a Denoise job, choosing Denoised starts denoising: a quick pass with the general network first (about a minute on a GPU), then the full model - a network trained on 48 micrographs, up to 5 minutes, once 50 exist or the motion correction has ended - whose pictures replace the quick ones; the one shown is denoised first.'}</div></div>
      ${netMaps ? `<div class="mpview"><span class="seg" id="mpv" role="radiogroup" aria-label="what the micrograph panel shows">${MPVIEWS.map(([k, l, t]) => `<button role="radio" data-v="${k}" title="${t}">${l}</button>`).join('')}</span></div>` : ''}
      ${listMode || dnPage ? '' : '<label class="tog" title="the whole spectrum to Nyquist with nothing masked: support (graphene, graphene oxide) and crystalline-ice reflections, layer lines"><input type="checkbox" id="mppsf"> Spectrum: whole, to Nyquist</label>'}`);
    if (exMode) TP.add('picks', `<div class="mpkrow" id="exkl"><label class="exdrw" title="how each particle is drawn, on every micrograph of the job alike; auto: particle circles when the boxes would hide a typical micrograph of the job, else the boxes as cut. The full box of the particle under the pointer is always shown">Particles as <select id="exdraw" aria-label="how the particles are drawn">
        <option value="auto">auto</option><option value="circles">particle circles</option><option value="boxes">boxes as cut</option><option value="centres">centres</option><option value="none">nothing</option></select></label>
        <label class="tog" id="expkl" hidden title="where each particle was picked, joined to the centre it was cut at"><input type="checkbox" id="expk" checked> Show the picks</label>
        <label class="tog" id="exdrl" hidden><input type="checkbox" id="exdr" checked> Show the picks not extracted</label>
        ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('mpps2', {label: 'Colour', title: 'colour, width and outline of the boxes (every page)'}) : ''}</div>`);
    else if (!dnPage) TP.add('picks', `<div class="mpkrow" id="mpkl" style="display:none"><label class="tog"><input type="checkbox" id="mpk" ${pickMode || j.type === 'ImportPicks' ? 'checked' : ''}> ${filMode ? 'Show filaments' : pickMode ? 'Show picks' : j.type === 'ImportPicks' ? 'Show the imported picks' : 'Show the picks of the Pick job'}</label>
        ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('mpps2', {label: 'Colour', title: 'colour, width and outline of the picks (every page); grey dashes: below the threshold'}) : ''}<span class="muted mpkleg">grey dashes: below the threshold</span></div>`);
    if (pickMode) TP.add('picks', '<div id="pkth" class="thbar"></div>');
    // the threshold on the bar: the picking job's main control, one click from the panel's slider (it lives in Tools)
    if (pickMode && TP.slot('end')) TP.slot('end').insertAdjacentHTML('afterbegin', `<button type="button" id="pkchip" class="quiet" hidden title="the score threshold: the slider and Apply to all micrographs (Tools › ${filMode ? 'Filaments' : 'Picks'})">Threshold <b id="pkchv"></b> ▾</button>`);
    if ($('#pkchip')) $('#pkchip').onclick = e => { e.stopPropagation(); if (TP.isOpen && TP.isOpen() && $('#pkth') && $('#pkth').offsetParent) TP.close(); else { TP.show('picks'); const r = $('#pkr'); if (r) r.focus(); } };
    if (pickMode && !filMode) TP.add('picks', `<div class="rgn"><label class="tog"><input type="checkbox" id="rgon"> Show regions <span class="rgkey"><i class="film"></i>film <i class="thick"></i>thick <i class="edge"></i>edge <i class="cont"></i>contamination</span></label>
        <div class="lp" id="rgrow" style="display:none"><label for="rgmin" title="picks with a lower probability of lying on pickable ice are left out; Apply to all micrographs keeps this limit">Lowest P(ice)</label><input type="range" id="rgmin" min="0" max="0.9" step="0.05" value="0"><span id="rgminv"></span></div>
        <div class="muted" id="rgnote"></div></div>`);
  }
  const FIL = {picks: 'Segments', candidates: 'Segment candidates'};     // a filament job's picks are its segments
  const PICKK = ['filaments', 'picks', 'candidates', 'pick_above', 'particles'];
  const defs = (exMode ? [MICSTATS.find(x => x[0] === 'particles'), ...MICSTATS.filter(([k]) => !PICKK.includes(k))]
    : MICSTATS.filter(([k]) => pickMode ? ['picks', 'candidates', 'pick_above', ...(filMode ? ['filaments'] : [])].includes(k) : !PICKK.includes(k)))
    .map(([k, l, u, d]) => [k, filMode ? FIL[k] || l : l, u, d]);
  let rows = [], sel = null, lastN = -1, lastPk = -1, offset = 0;
  // stars (web/stars.js): ★ / S in the bar, "★ N starred · only these" and the tags in the Tools panel; the list marks them
  const SR = window.CelerisStars ? CelerisStars.attach({host: st.querySelector('.mpmic'), stem: () => sel && rows[sel - 1] ? rows[sel - 1].stem : '', stems: () => rows.map(r => r.stem),
    job: name, panel: TP.fallback ? null : TP, bar: TP.fallback ? TP.slot('star') : null, onChange: () => { listKey = ''; micList(); }}) : null;
  const stepMic = d => show(SR ? SR.next(rows.map(r => r.stem), (sel || 1) - 1, d) + 1 : (sel || 1) + d, true);
  const med = a => { const b = a.filter(v => v != null).sort((x, y) => x - y); return b.length ? b[Math.floor(b.length / 2)] : null; };
  const fv = (v, d) => v == null ? '–' : Number(v).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d});
  // the newest micrograph THIS job has done: a picking job beside its running MotionCtf has picked fewer micrographs than
  // the chain has made, and the newest made one has no picks yet
  const newest = () => { if (!pickMode) return rows.length;
    for (let k = rows.length - 1; k >= 0; k--) if ((filMode ? rows[k].filaments : rows[k].picks) != null) return k + 1;
    return rows.length; };
  const micTable = () => {                           // the shown micrograph's numbers (picks change with the threshold)
    const r = sel && rows[sel - 1]; if (!r || !$('#mpt')) return;
    $('#mpt').innerHTML = defs.filter(([key]) => r[key] != null).map(([key, lab, u, d]) => `<tr><td>${lab}</td><td>${fv(r[key], d)} ${u}</td></tr>`).join('');
  };
  // the spectrum beside the micrograph: the fit view (zoomed to the rings, sharp peaks painted over) or the whole
  // spectrum to Nyquist with nothing masked (micview.ps_full_png); the choice is remembered
  let psFull = false; try { psFull = localStorage.getItem('celeris-ps-full') === '1'; } catch (e) {}
  const psShow = r => {
    const im = $('#mpps'), cap = $('#mppscap'), box = $('#mppsf');
    im.src = withProject(`/api/project/ps.png?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(r.stem)}${psFull ? '&full=1' : ''}`);
    im.style.visibility = '';
    im.onerror = () => { im.style.visibility = 'hidden'; if (cap) cap.textContent = 'spectrum not available: the micrograph file is gone'; };
    if (cap) cap.textContent = psFull ? 'whole spectrum to Nyquist · nothing masked · dashed: ice, graphene · amber: fit resolution'
      : r.defocus_a == null ? 'spectrum · no CTF fitted (CTF mode none)' : 'spectrum · fitted CTF · ring: fit resolution';
    if (box) { box.checked = psFull;          // (the Tools panel's Display group)
      box.onchange = () => { psFull = box.checked; try { localStorage.setItem('celeris-ps-full', psFull ? '1' : '0'); } catch (e) {} psShow(r); }; }
  };
  const show = (i, fromUser) => {
    if (!rows.length) return;
    i = Math.max(1, Math.min(rows.length, i));
    if (fromUser && $('#mpf')) $('#mpf').checked = i === newest() && running;
    sel = i; const r = rows[i - 1];
    $('#mpr').max = rows.length; $('#mpr').value = i;
    if (SR) SR.update();
    loadMic(r.stem);
    if ($('#mpps')) psShow(r);
    $('#mpcap').textContent = `${i} of ${rows.length} · ${r.stem}${exMode && r.particles != null ? ` · ${r.particles.toLocaleString()} particles` : ''}`;
    $('#mpcap').title = r.stem;
    markList();
    micTable();
    detail(r.stem);
    const det = (j.movie_files || []).find(f => f.includes(r.stem));
    if ($('#mpdet')) $('#mpdet').innerHTML = det ? `<a href="${file(det)}" target="_blank" rel="noopener">detailed figure of this micrograph</a>` : '';
    charts();
  };
  // the micrograph: unfiltered from the server, low-passed and contrast-stretched here (the slider), picks drawn here
  let micImg = null, micPicks = null, micDet = null, micStem = '';
  let micPx = 0, MT = null; const micBase = {c: document.createElement('canvas'), key: ''}, denBase = {c: document.createElement('canvas'), key: ''};
  // the micrograph tools (web/mictools.js): measure, zoom (finer previews when zoomed in), scale bar, save image - in
  // the Tools panel (TP); the side-by-side canvas zooms with the micrograph (layers)
  MT = window.CelerisMicTools ? CelerisMicTools.attach({el: $('#mpc'), apix: () => micPx, key: () => name + ':' + micStem, name: () => [name, micStem],
    panel: TP.fallback ? null : TP, layers: [$('#mpc2')], onZoom: () => requestAnimationFrame(() => { if (dnMode === 'split') drawMic(); }),   // (the divider's width)
    full: () => micStem ? {job: name, stem: micStem, lowpass: lp, contrast: ct} : null,
    fullWidth: () => { const sh = (micDet && micDet.shape) || (micPicks && micPicks.shape); return sh ? sh[1] : 0; },
    hires: s => {
      if (!micStem) return;
      const stem = micStem, im = new Image();
      im.onload = () => { if (micStem === stem) { micImg = im; drawMic(); } };
      im.src = withProject(`/api/project/micraw.png?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}&size=${s}`);
    }}) : null;
  // the region map over the micrograph, and the P(ice) limit: picks under it are drawn as left out; Apply carries it
  const rg = {on: false, min: 0, img: null, ice: null};
  const rgLoad = stem => {
    if (!rg.on || !stem) return;
    rg.img = null; rg.ice = null;
    const im = new Image();
    im.onload = () => { if (micStem === stem) { rg.img = im; drawMic(); } };
    im.src = withProject(`/api/project/regions.png?job=${encodeURIComponent(fam && fam.pick ? fam.pick.name : name)}&stem=${encodeURIComponent(stem)}`);
    api(`/api/project/regionice?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}`).then(d => {
      if (micStem !== stem) return;
      rg.ice = d.region;
      if (!rg.moved && d.limit != null) {            // the limit this job's picks were kept with
        rg.min = d.limit;
        const m = $('#rgmin'), t = $('#rgminv');
        if (m) m.value = d.limit;
        if (t) t.textContent = rg.min ? rg.min.toFixed(2) : 'off';
      }
      const a = d.area || {}, n = $('#rgnote');
      if (n) n.textContent = Object.keys(a).map(k => `${k} ${(100 * a[k]).toFixed(0)}%`).join(' · ');
      drawMic();
    }).catch(() => {});
  };
  // FilamentNet: the network's probability map (grey PNG, P x 255) and direction picture (hue = direction,
  // brightness = P) at the network's binning, drawn instead of / over the micrograph; the traces on any view
  let view = 'mic', maps = {}, overlay = null;
  try { view = localStorage.getItem('celeris-filview') || 'mic'; } catch (e) {}
  if (!MPVIEWS.some(v => v[0] === view)) view = 'mic';
  const mapKind = () => view === 'dir' ? 'dir' : 'prob';
  const loadMap = (stem, kind) => {
    if (!netMaps || maps[kind] !== undefined) return;
    maps[kind] = null;
    const im = new Image();
    im.onload = () => { if (micStem === stem) { maps[kind] = im; overlay = null; drawMic(); } };
    im.onerror = () => { if (micStem === stem) { maps[kind] = false; drawMic(); } };
    im.src = withProject(`/api/project/filmap.png?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}&kind=${kind}`);
  };
  const viewLegend = () => {
    const l = $('#mpvl'); if (!l) return;
    const m = maps[mapKind()];
    l.innerHTML = view === 'mic' ? '' : m === null || m === undefined ? 'computing the network\'s map of this micrograph…' : m === false ? 'no map for this micrograph' : {
      prob: '<span class="mpbar"></span> network probability of a filament axis, 0 – 1',
      over: '<span class="mpbar over"></span> probability over the micrograph, 0 – 1',
      dir: '<span class="mpbar dir"></span> filament direction (0 – 180°) by colour, probability by brightness'}[view];
    document.querySelectorAll('#mpv button').forEach(b => { b.classList.toggle('on', b.dataset.v === view); b.setAttribute('aria-checked', b.dataset.v === view); });
  };
  const drawMap = (g, W, H) => {                    // the map of the current view over (or instead of) the micrograph
    const m = maps[mapKind()];
    if (!m || !m.naturalWidth) return;
    g.imageSmoothingEnabled = true;
    if (view === 'dir') { g.fillStyle = '#000'; g.fillRect(0, 0, W, H); g.drawImage(m, 0, 0, W, H); return; }
    if (!overlay || overlay.view !== view) {        // coloured once per micrograph and view, at the map's size
      const o = document.createElement('canvas'); o.width = m.naturalWidth; o.height = m.naturalHeight;
      const og = o.getContext('2d', {willReadFrequently: true}); og.drawImage(m, 0, 0);
      const d = og.getImageData(0, 0, o.width, o.height), a = d.data;
      for (let i = 0; i < a.length; i += 4) {
        const v = a[i], c = MAGMA[v];
        if (view === 'prob') { a[i] = c[0]; a[i + 1] = c[1]; a[i + 2] = c[2]; a[i + 3] = 255; }
        else { a[i] = 255; a[i + 1] = 176; a[i + 2] = 40; a[i + 3] = Math.round(Math.min(1, v / 200) * 200); }
      }
      og.putImageData(d, 0, 0); o.view = view; overlay = o;
    }
    g.drawImage(overlay, 0, 0, W, H);
  };
  let lp = 20; try { lp = +(localStorage.getItem('celeris-lowpass') ?? 20); } catch (e) {}
  const lpText = () => { $('#mplp').value = lp; $('#mplpv').textContent = lp ? lp + ' Å' : 'off'; };
  // contrast: the grey levels' spread about the middle of the 0.5-99.5 % stretch (1 = that stretch), both pictures
  let ct = 1; try { ct = +(localStorage.getItem('celeris-contrast') ?? 1) || 1; } catch (e) {}
  const ctText = () => { if ($('#mpct')) { $('#mpct').value = ct; $('#mpctv').textContent = '× ' + ct.toFixed(1); } };
  // a Denoise job of these micrographs (micview.family 'denoise'; or this page's own job): raw / denoised / split / side by
  // side (DNMODES; key D: raw <-> denoised). The denoised preview lies on the raw preview's pixels (denoise.preview_array:
  // the micrograph block-binned by ceil(max side / 1024)); a finer raw preview (zoomed in) is the micrograph binned by
  // fewer, so the denoised picture is drawn at f1 / fc of its size. It is not low-passed.
  const dnKey = dnPage ? 'celeris-dn-mode-page' : 'celeris-dn-mode';
  let dnMode = dnPage ? 'split' : 'raw';
  try { dnMode = localStorage.getItem(dnKey) || (!dnPage && localStorage.getItem('celeris-denoised') === '1' ? 'den' : dnMode); } catch (e) {}
  if (!DNMODES.some(m => m[0] === dnMode)) dnMode = 'raw';
  let denImg = null, denStem = '', denSrc = '', split = 0.5, lastDn = 'den';
  // the server's word on Denoise jobs (denoise_api.py, web/denoiseui.js): the row is offered only when it answers (an
  // older dashboard sent the raw picture for denoised=1); without a Denoise job, choosing Denoised (or D) starts one,
  // and the micrograph shown turns denoised by itself once its picture exists (the running job does it first)
  let lastEff = null;
  const dzc = !dnPage && window.CelerisDenoise ? CelerisDenoise.control({job: name, api, el: $('#mpdnz'), on: () => dnShown(),
    onState: () => { const em = effMode(); dnBar(); if (em !== lastEff) { lastEff = em; if (micStem) loadDen(micStem); drawMic(); } },
    onHas: (stem, src) => { if (micStem === stem && (denStem !== stem || denImg === false || denSrc !== (src || ''))) { denStem = ''; loadDen(stem); drawMic(); } }}) : null;
  const dnSrc = () => (dzc && dzc.state() && dzc.state().src) || '';    // the job whose picture it is (quick, then full)
  const dnAvail = () => !!(fam && fam.denoise) || !!(dzc && dzc.info().show);
  const dnJob = () => !!(fam && fam.denoise) || !!(dzc && dzc.state() && dzc.state().job);
  const effMode = () => dnJob() ? dnMode : 'raw';     // (Denoised chosen on another page: no job is started here)
  const dnShown = () => dnAvail() && effMode() !== 'raw';
  const dnBar = () => {
    const d = fam && fam.denoise, row = $('#mpdnl'); if (!row) return;
    const was = row.hidden; row.hidden = !dnAvail(); if (TP && was !== row.hidden) TP.refresh();
    if (row.hidden) return;
    $('#mpdnj').textContent = !d || d.name.slice(0, 3) === name.slice(0, 3) ? '' : 'job ' + d.name.slice(0, 3);
    const em = effMode();
    document.querySelectorAll('#mpdns button').forEach(b => { b.classList.toggle('on', b.dataset.m === em); b.setAttribute('aria-checked', b.dataset.m === em); });
  };
  const setDn = m => {
    if (m !== 'raw') lastDn = m;
    const zs = dzc && dzc.state();
    if (m !== 'raw' && zs && !zs.job) dzc.start();      // no Denoise job yet: this choice is the go-ahead for one
    dnMode = m; try { localStorage.setItem(dnKey, m); } catch (e) {}
    if (m !== 'raw' && zs && zs.job) dzc.poll();      // (a job there: the CPU fallback asked for this one if it applies)
    dnBar(); if (micStem) loadDen(micStem); drawMic();
  };
  const loadDen = stem => {
    if (!dnShown() || (denStem === stem && denImg !== null && denSrc === dnSrc())) return;
    denStem = stem; denImg = null; denSrc = dnSrc();
    const im = new Image(), src = denSrc;          // (a late answer for another micrograph or job's picture: dropped)
    const mine = () => micStem === stem && denStem === stem && denSrc === src;
    im.onload = () => { if (mine()) { denImg = im; drawMic(); } };
    im.onerror = () => { if (mine()) { denImg = false; drawMic(); } };
    im.src = withProject(`/api/project/micraw.png?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}&denoised=1&src=${encodeURIComponent(denSrc)}`);
  };
  // a picture low-passed (sigma px) and its grey levels set once per picture and choice (web/micdisplay.js: robust
  // levels, flattened at flatPx px, contrast); a hover redraw only draws it. The histogram strip follows the picture shown.
  const MD = window.CelerisMicDisplay;
  const mdDiam = () => +((j.params || {}).diameter_a || (j.params || {}).particle_a || 0);
  const stretched = (cache, img, W, H, sigma, px) => {
    const ms = MD.settings(), flatPx = MD.flatSigma(px, mdDiam());
    const bk = [img.src, W, H, sigma.toFixed(3), ct, flatPx.toFixed(1), JSON.stringify(ms)].join('|');
    if (cache.key === bk) return cache.c;
    cache.stats = MD.draw(cache.c, img, Object.assign({}, ms, {width: W, height: H, sigma, flatPx, contrast: ct}));
    cache.key = bk;
    return cache.c;
  };
  const mdc = MD && $('#mpmdc') ? MD.controls($('#mpmdc'), () => drawMic()) : null;
  // where the denoised preview goes on a canvas of W px: its pixels are blocks of f1 micrograph pixels, the canvas's fc
  const denRect = (W, H, sh) => {
    if (!sh || !denImg) return [0, 0, W, H];
    const f1 = Math.ceil(Math.max(sh[0], sh[1]) / 1024), fc = Math.max(1, Math.floor(sh[1] / W));
    return [0, 0, denImg.naturalWidth * f1 / fc, denImg.naturalHeight * f1 / fc];
  };
  // a Pick job with membranes (membranepick.py, web/membraneview.js): the traced membranes, normals, offset line /
  // band, each pick joined to its membrane, the hovered pick's signed distance; the Membranes tools change them live
  let MV = null, lastPx = 1;
  if (j.type === 'Pick' && window.CelerisMembranes && window.CelerisMemGeom && (j.params || {}).membrane && (j.params || {}).membrane !== 'off'
      && !(+(j.params || {}).filament_width_a > 0)) {
    MV = CelerisMembranes.attach({api, job: () => name, stem: () => micStem, panel: TP.fallback ? null : TP, host: TP.fallback ? TP.root : null,
      redraw: () => drawMic(), canvas: $('#mpc'),
      toA: e => { const c = $('#mpc'), r = c.getBoundingClientRect(); if (!r.width) return null;
        return [(e.clientX - r.left) * c.width / r.width * lastPx, (e.clientY - r.top) * c.height / r.height * lastPx]; },
      picks: () => micPicks && micPicks.xy ? micPicks.xy.map((q, i) => [q[0], q[1], micKeep(i)]) : [],
      onChange: () => { thInfo(); }, onApplied: () => thRefresh()});
  }
  // the picks, regions, maps and boxes over a picture (the micrograph's canvas, or the side-by-side one)
  const overlays = (g, c, W, H, px) => {
    if (netMaps && view !== 'mic') drawMap(g, W, H);
    if (rg.on && rg.img && rg.img.naturalWidth) { g.imageSmoothingEnabled = false; g.drawImage(rg.img, 0, 0, W, H); g.imageSmoothingEnabled = true; }
    lastPx = px;
    if (micPicks && micPicks.xy && micPicks.xy.length && $('#mpk') && $('#mpk').checked && !(MV && MV.hidesPicks())) {
      // the shared pick look (pickstyle.js): kept in the chosen colour over a dark outline, below the threshold grey dashes
      const r = 0.5 * (micPicks.diameter_a || 150) / px, PS = CelerisPickStyle.picks, u = CelerisPickStyle.unit(c, W / 900);
      const kp = i => micKeep(i);
      [0, 1].forEach(k => {
        const line = k ? o => PS.stroke(g, u, o) : o => PS.dim(g, u, o);
        g.beginPath();
        if (micPicks.fid) {                             // filament segments: each filament a line through its segments, dots
          const by = {};
          const fk = i => micPicks.fpiece ? micPicks.fid[i] + ':' + micPicks.fpiece[i] : micPicks.fid[i];   // (a cut filament: piece by piece)
          micPicks.xy.forEach((q, i) => { if (kp(i) === k && micPicks.fid[i] > 0) (by[fk(i)] = by[fk(i)] || []).push(q); });
          g.lineCap = g.lineJoin = 'round';
          Object.values(by).forEach(pts => { g.moveTo(pts[0][0] / px, pts[0][1] / px); pts.forEach(q => g.lineTo(q[0] / px, q[1] / px)); });
          line({mult: 1.25}); g.lineCap = 'butt'; g.lineJoin = 'miter'; g.beginPath();
          const d = 2.2 * u * Math.max(1, PS.get().width / 2);
          Object.values(by).forEach(pts => pts.forEach(q => { g.moveTo(q[0] / px + d, q[1] / px); g.arc(q[0] / px, q[1] / px, d, 0, 2 * Math.PI); }));
          PS.fill(g, u, k ? {} : {color: PS.DIM, alpha: 0.85}); return;
        }
        micPicks.xy.forEach((q, i) => { if (kp(i) === k) { g.moveTo(q[0] / px + r, q[1] / px); g.arc(q[0] / px, q[1] / px, r, 0, 2 * Math.PI); } });
        line();
      });
    }
    if (MV) MV.draw(g, {toPx: q => [q[0] / px, q[1] / px], k: 1 / px, u: window.CelerisPickStyle ? CelerisPickStyle.unit(c, W / 900) : W / 900});
    if (exMode) exDraw(g, c, W);
  };
  const tag = (g, c, W, t, x, right) => {          // "raw" / "denoised" in a corner of a split or side-by-side picture
    const u = window.CelerisPickStyle ? CelerisPickStyle.unit(c, W / 900) : W / 900;
    g.font = `600 ${Math.round(13 * u)}px sans-serif`;
    const w = g.measureText(t).width + 10 * u, y = 8 * u, X = right ? x - w - 8 * u : x + 8 * u;
    g.fillStyle = 'rgba(10,12,16,.72)'; g.fillRect(X, y, w, 19 * u); g.fillStyle = '#fff'; g.fillText(t, X + 5 * u, y + 14 * u);
  };
  const drawMic = () => {
    const c = $('#mpc'); if (!c || !micImg || !micImg.naturalWidth) return;
    const W = micImg.naturalWidth, H = micImg.naturalHeight, g = c.getContext('2d', {willReadFrequently: true});
    const side = dnShown() && dnMode === 'side', c2 = $('#mpc2');
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    st.style.setProperty('--ar', ((side ? 2 : 1) * W / H).toFixed(4));
    if (c2) { c2.hidden = !side; st.querySelector('.mpcv').classList.toggle('side', side); }
    // the preview's pixel size: the micrograph's size from its stats, else from the catalog (the picks' payload): without one
    // the preview read as full size and picks were drawn ~3x too large and too far apart
    const sh = (micDet && micDet.shape) || (micPicks && micPicks.shape);
    const ap = (micDet && micDet.apix) || (micPicks && micPicks.apix) || 1, bin = sh ? sh[1] / W : 1, px = ap * bin;
    micPx = (micDet && micDet.apix) || (micPicks && micPicks.apix) ? px : 0;    // (the micrograph tools' Å per pixel)
    const sigma = lp ? 0.1874 * lp / px : 0;                     // Gaussian: half amplitude at the low-pass resolution
    const raw = stretched(micBase, micImg, W, H, sigma, px);
    const den = dnShown() && denImg && denImg.naturalWidth ? stretched(denBase, denImg, denImg.naturalWidth, denImg.naturalHeight, 0, sh ? ap * Math.ceil(Math.max(sh[0], sh[1]) / 1024) : px) : null;
    if (mdc) mdc.update(den && dnMode === 'den' ? denBase.stats : micBase.stats);
    const dr = denRect(W, H, sh);
    const paintDen = gg => { gg.fillStyle = '#808080'; gg.fillRect(0, 0, W, H); gg.imageSmoothingEnabled = true; gg.drawImage(den, ...dr); };
    if (!den || dnMode === 'side') g.drawImage(raw, 0, 0);
    else if (dnMode === 'den') paintDen(g);
    else {                                                        // split: raw left of the divider, denoised right
      const x = Math.round(split * W);
      g.drawImage(raw, 0, 0);
      g.save(); g.beginPath(); g.rect(x, 0, W - x, H); g.clip(); paintDen(g); g.restore();
    }
    overlays(g, c, W, H, px);
    if (den && dnMode === 'split') {                              // the divider and its grip, over the picks
      const x = Math.round(split * W), u = (window.CelerisPickStyle ? CelerisPickStyle.unit(c, W / 900) : 1) / (MT ? MT.level() : 1);   // (as thin zoomed in)
      g.fillStyle = 'rgba(0,0,0,.55)'; g.fillRect(x - 2 * u, 0, 4 * u, H);
      g.fillStyle = '#fff'; g.fillRect(x - 0.75 * u, 0, 1.5 * u, H);
      g.beginPath(); g.arc(x, H / 2, 11 * u, 0, 2 * Math.PI); g.fillStyle = 'rgba(10,12,16,.8)'; g.fill(); g.lineWidth = 1.5 * u; g.strokeStyle = '#fff'; g.stroke();
      g.beginPath(); g.moveTo(x - 4 * u, H / 2 - 4 * u); g.lineTo(x - 7 * u, H / 2); g.lineTo(x - 4 * u, H / 2 + 4 * u); g.moveTo(x + 4 * u, H / 2 - 4 * u); g.lineTo(x + 7 * u, H / 2); g.lineTo(x + 4 * u, H / 2 + 4 * u); g.stroke();
      tag(g, c, W, 'raw', 0, false); tag(g, c, W, 'denoised', W, true);
    }
    if (side && c2) {                                             // side by side: the denoised micrograph on its own canvas
      if (c2.width !== W || c2.height !== H) { c2.width = W; c2.height = H; }
      const g2 = c2.getContext('2d');
      if (den) paintDen(g2); else { g2.fillStyle = '#202020'; g2.fillRect(0, 0, W, H); }
      overlays(g2, c2, W, H, px);
      tag(g, c, W, 'raw', 0, false); tag(g2, c2, W, den ? 'denoised' : denImg === false ? 'not denoised' : 'denoised: loading…', 0, false);
    }
    if (dnShown() && denImg === false && dnMode !== 'side') tag(g, c, W, 'not denoised (yet): the raw micrograph', W, true);
    viewLegend();
    if (MT) MT.redraw();
  };
  // the split's divider: dragged on the micrograph (near the line: the resize cursor); Extract's box clicks elsewhere
  {
    const cv = $('#mpc');
    const near = e => {
      if (!(dnShown() && dnMode === 'split' && denImg)) return false;
      const r = cv.getBoundingClientRect(); if (!r.width) return false;
      return Math.abs(e.clientX - (r.left + split * r.width)) < 12;
    };
    let drag = false, eat = false;
    cv.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !near(e)) { eat = false; return; }
      drag = true; eat = true; e.preventDefault(); e.stopImmediatePropagation();
      try { cv.setPointerCapture(e.pointerId); } catch (er) {}
    }, true);
    cv.addEventListener('pointermove', e => {
      if (drag) {
        const r = cv.getBoundingClientRect();
        split = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)); e.stopImmediatePropagation();
        if (!cv._splitRaf) cv._splitRaf = requestAnimationFrame(() => { cv._splitRaf = 0; drawMic(); });
        return;
      }
      cv.style.cursor = near(e) ? 'ew-resize' : '';
    }, true);
    const up = e => { if (drag) { drag = false; e.stopImmediatePropagation(); } };
    cv.addEventListener('pointerup', up, true); cv.addEventListener('pointercancel', up, true);
    cv.addEventListener('click', e => { if (eat) { eat = false; e.stopImmediatePropagation(); } }, true);
  }
  // Extract: the boxes as cut (raw box, micrograph px) at the particles' centres; re-centred ones joined to their pick
  // (faint); the picks not extracted - duplicates grey dashes, centres off the micrograph orange, not selected grey
  // dots; the clicked particle in the second colour. c._boxes keeps the drawn boxes (canvas px) for the page checks.
  const ex = {d: null, drop: null, sel: -1, hov: -1};
  let exRows = null;                                // the job's own rows when the micrographs have no statistics
  const toMic = () => {                             // a point clicked on a plot: the micrograph brought into view
    const m = st.querySelector('.exmic'); if (!m) return;
    const r = m.getBoundingClientRect(), H = window.innerHeight;
    if (r.top > H * 0.6 || r.bottom < 80) m.scrollIntoView({block: 'start', behavior: 'smooth'});
  };
  const exScale = (d, W) => {                       // canvas px per A: the preview is the micrograph binned by preview_bin
    const f = d.preview_bin && d.shape && Math.floor(d.shape[1] / d.preview_bin) === W ? d.preview_bin : d.shape ? d.shape[1] / W : 1;
    return {s: 1 / (d.apix * f), f};
  };
  function exDraw(g, c, W) {
    const d = ex.d; c._boxes = [];
    if (!d || d.stem !== micStem || !d.apix) return;
    const {s, f} = exScale(d, W), h = d.raw_box / (2 * f), PS = CelerisPickStyle.picks, u = CelerisPickStyle.unit(c, W / 900);
    const on = id => !$(id) || $(id).checked;
    if (ex.drop && ex.drop.stem === micStem && on('#exdr') && ex.drop.list.length) {
      const kinds = {duplicate: o => PS.dim(g, u, o), edge: o => PS.stroke(g, u, Object.assign({color: css('--serious'), dash: [4, 3], mult: 0.8}, o))};
      Object.entries(kinds).forEach(([k, line]) => {
        g.beginPath(); ex.drop.list.filter(q => q.reason === k).forEach(q => g.rect(q.xy[0] * s - h, q.xy[1] * s - h, 2 * h, 2 * h)); line({});
      });
      g.beginPath(); ex.drop.list.filter(q => !kinds[q.reason]).forEach(q => { const x = q.xy[0] * s, y = q.xy[1] * s; g.moveTo(x + 3 * u, y); g.arc(x, y, 3 * u, 0, 2 * Math.PI); });
      PS.fill(g, u, {color: PS.DIM, alpha: 0.7});
    }
    if (d.pick && on('#expk')) {                     // where each was picked: a dot, joined to the centre it was cut at
      g.beginPath();
      d.pick.forEach((p, i) => { const q = d.xy[i]; g.moveTo(p[0] * s, p[1] * s); g.lineTo(q[0] * s, q[1] * s); });
      PS.stroke(g, u, {color: PS.alt(), alpha: 0.6, mult: 0.6, outline: false});
      g.beginPath(); d.pick.forEach(p => { const x = p[0] * s, y = p[1] * s; g.moveTo(x + 2.2 * u, y); g.arc(x, y, 2.2 * u, 0, 2 * Math.PI); });
      PS.fill(g, u, {color: PS.alt(), alpha: 0.7});
    }
    const boxes = d.xy.map(q => [q[0] * s - h, q[1] * s - h, 2 * h]);
    c._boxes = boxes;
    const mode = exMode_(d), many = boxes.length > 150, r = (d.particle_a || 0) * s / 2;
    if (mode === 'boxes') { g.beginPath(); boxes.forEach(b => g.rect(b[0], b[1], b[2], b[2])); PS.stroke(g, u, {mult: many ? 0.6 : 1}); }
    else if (mode === 'circles' && r > 0) {          // the particle itself: crowded micrographs stay readable
      g.beginPath(); d.xy.forEach(q => { const x = q[0] * s, y = q[1] * s; g.moveTo(x + r, y); g.arc(x, y, r, 0, 2 * Math.PI); });
      PS.stroke(g, u, {mult: many ? 0.7 : 0.9});
    } else if (mode !== 'none') {                    // centres (or circles without a known size)
      const dr = 2.4 * u * Math.max(1, PS.get().width / 2);
      g.beginPath(); d.xy.forEach(q => { const x = q[0] * s, y = q[1] * s; g.moveTo(x + dr, y); g.arc(x, y, dr, 0, 2 * Math.PI); });
      PS.fill(g, u, {});
    }
    const hb = boxes[ex.hov];                        // the box as cut of the particle under the pointer
    if (hb && ex.hov !== ex.sel) { g.beginPath(); g.rect(hb[0], hb[1], hb[2], hb[2]); PS.stroke(g, u, {color: PS.alt(), mult: 1.3}); }
    const b = boxes[ex.sel];
    if (b) { g.beginPath(); g.rect(b[0], b[1], b[2], b[2]); PS.stroke(g, u, {color: css('--you'), mult: 1.8}); }
  }
  // how the particles are drawn: the user's choice (remembered: localStorage celeris-ex-draw), or auto - ONE way for
  // the whole job, the first the server names (d.draw_auto, extractview.draw_auto: circles of the particle size when
  // the boxes cover more than 40 % of the job's median micrograph, else the boxes as cut). Every micrograph of the
  // job is then drawn alike (it was decided per micrograph: circles on a crowded one, squares on the next).
  const exStore = (() => { try { return localStorage.getItem('celeris-ex-draw') || 'auto'; } catch (e) { return 'auto'; } })();
  function exMode_(d) {
    if (!ex.auto && d.draw_auto) ex.auto = d.draw_auto;
    const md = exDrawMode(($('#exdraw') || {}).value || exStore, ex.auto, d.particle_a);
    const o = $('#exdraw') && $('#exdraw').options[0];
    if (o && ex.auto) o.textContent = `auto: ${EX_DRAW_NAMES[exDrawMode('auto', ex.auto, d.particle_a)]}`;
    return md;
  }
  const exLegend = () => {
    const l = $('#exleg'); if (!l) return;
    const d = ex.d, dr = ex.drop && ex.drop.stem === micStem ? ex.drop.list : null;
    if (!d || d.stem !== micStem) { l.textContent = ''; return; }
    if (d.left_out != null) { l.innerHTML = `Left out: outside the micrograph limits (${esc(d.left_out)}). Its picks are not carried forward.`; return; }
    if (!d.extracted) { l.innerHTML = running ? 'Not extracted yet.' : 'No particles were cut from this micrograph.'; return; }
    const by = {}; (dr || []).forEach(q => { by[q.reason] = (by[q.reason] || 0) + 1; });
    const sw = (c, dash, round) => `<i class="exsw${dash ? ' dash' : ''}" style="border-color:${c}${round ? ';border-radius:50%' : ''}"></i>`;
    const md = exMode_(d), boxA = (d.raw_box * d.apix).toFixed(0);
    l.innerHTML = [md === 'circles' ? `${sw('var(--pick)', 0, 1)}${d.n.toLocaleString()} particles · ${EX_DRAW_NAMES.circles} of ${(+d.particle_a).toFixed(0)} Å · boxes of ${d.raw_box} px (${boxA} Å) on hover`
      : md === 'boxes' ? `${sw('var(--pick)')}${d.n.toLocaleString()} particles · ${EX_DRAW_NAMES.boxes}, ${d.raw_box} px (${boxA} Å)`
      : `${d.n.toLocaleString()} particles${md === 'centres' ? ' · ' + EX_DRAW_NAMES.centres : ''} · boxes of ${d.raw_box} px (${boxA} Å) on hover`,
      d.pick ? `${sw('var(--pick2)')}pick → re-centred centre` : '',
      by.duplicate ? `${sw('#DCDCDC', 1)}${by.duplicate} duplicate${by.duplicate > 1 ? 's' : ''} dropped` : '',
      by.edge ? `${sw(css('--serious'), 1)}${by.edge} centre${by.edge > 1 ? 's' : ''} off the micrograph` : '',
      by['not selected'] ? `<i class="exdot"></i>${by['not selected']} picks not selected` : '',
      by['not extracted'] ? `<i class="exdot"></i>${by['not extracted']} picks not extracted` : ''].filter(Boolean).map(x => `<span>${x}</span>`).join('');
  };
  const exLoad = stem => {
    ex.sel = -1; ex.hov = -1;
    const q = `job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}`;
    api('/api/project/extracted?' + q).then(d => {
      if (micStem !== stem) return;
      ex.d = d;
      if ($('#expkl')) $('#expkl').hidden = !d.pick;
      exLegend(); drawMic();
      if (!d.extracted) return;
      api('/api/project/extracted?dropped=1&' + q).then(dd => {        // (re-centred: the alignment read once, cached)
        if (micStem !== stem) return;
        ex.drop = {stem, list: dd.dropped || []};
        if ($('#exdrl')) $('#exdrl').hidden = !ex.drop.list.length;
        exLegend(); drawMic();
      }).catch(() => {});
    }).catch(e => { if (micStem === stem) { ex.d = null; $('#exleg').textContent = e.message; drawMic(); } });
  };
  const exPick = i => {                             // a clicked box: that particle as the stack holds it
    ex.sel = i; drawMic();
    const box = $('#exsel'), d = ex.d; if (!box || !d || i < 0) return;
    const f = (v, k) => v == null ? '–' : (+v).toFixed(k);
    const uid = d.uid ? d.uid[i] : '';
    box.innerHTML = `<div class="exselh"><b>Particle ${i + 1} of ${d.n.toLocaleString()}</b><span class="muted">on ${esc(d.stem)}</span></div>
      <figure><img alt="the particle as saved" src="${withProject(`/api/project/extracted/crop.png?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(d.stem)}&uid=${encodeURIComponent(uid)}&lowpass=${lp}`)}">
        <figcaption>${d.box} px at ${f(d.out_apix, 3)} Å/px, as saved${lp ? ` · low-passed to ${lp} Å` : ''}</figcaption></figure>
      <table class="mpt">${[['centre', `${f(d.xy[i][0] / d.apix, 1)}, ${f(d.xy[i][1] / d.apix, 1)} px`],
        d.dxy_a ? ['moved from its pick', f(d.dxy_a[i], 1) + ' Å'] : null, d.score ? ['pick score', f(d.score[i], 3)] : null,
        d.defocus_a ? ['defocus', f(d.defocus_a[i] / 1e4, 3) + ' µm'] : null, uid ? ['uid', `<span class="muted">${uid}</span>`] : null]
        .filter(Boolean).map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</table>`;
  };
  if (exMode) {
    $('#mpc').addEventListener('click', e => {      // the box under the click (the nearest centre inside its box)
      const c = $('#mpc'), bs = c._boxes || [], r = c.getBoundingClientRect();
      if (!bs.length || !r.width) return;
      const x = (e.clientX - r.left) * c.width / r.width, y = (e.clientY - r.top) * c.height / r.height;
      let best = -1, bd = Infinity;
      bs.forEach((b, i) => { if (x >= b[0] && x < b[0] + b[2] && y >= b[1] && y < b[1] + b[2]) { const dd = Math.hypot(x - b[0] - b[2] / 2, y - b[1] - b[2] / 2); if (dd < bd) { bd = dd; best = i; } } });
      if (best >= 0) exPick(best);
    });
    ['#expk', '#exdr'].forEach(id => { if ($(id)) $(id).onchange = drawMic; });
    if ($('#exdraw')) {
      $('#exdraw').value = exStore;
      $('#exdraw').onchange = e => { try { localStorage.setItem('celeris-ex-draw', e.target.value); } catch (er) {} exLegend(); drawMic(); };
    }
    const exAt = e => {                              // the particle under the pointer: the nearest centre inside its box
      const c = $('#mpc'), bs = c._boxes || [], r = c.getBoundingClientRect();
      if (!bs.length || !r.width) return -1;
      const x = (e.clientX - r.left) * c.width / r.width, y = (e.clientY - r.top) * c.height / r.height;
      let best = -1, bd = Infinity;
      bs.forEach((b, i) => { if (x >= b[0] && x < b[0] + b[2] && y >= b[1] && y < b[1] + b[2]) { const dd = Math.hypot(x - b[0] - b[2] / 2, y - b[1] - b[2] / 2); if (dd < bd) { bd = dd; best = i; } } });
      return best;
    };
    let hovRaf = 0;
    $('#mpc').addEventListener('mousemove', e => {
      const i = exAt(e); if (i === ex.hov) return;
      ex.hov = i; if (!hovRaf) hovRaf = requestAnimationFrame(() => { hovRaf = 0; drawMic(); });
    });
    $('#mpc').addEventListener('mouseleave', () => { if (ex.hov !== -1) { ex.hov = -1; drawMic(); } });
    if (window.CelerisPickStyle && $('#exkl')) { CelerisPickStyle.picks.bind($('#exkl')); CelerisPickStyle.picks.on(drawMic, $('#exkl')); }
  }
  if ($('#rgon')) {
    $('#rgon').onchange = e => { rg.on = e.target.checked; $('#rgrow').style.display = rg.on ? '' : 'none'; if (rg.on) rgLoad(micStem); else { $('#rgnote').textContent = ''; } drawMic(); thInfo(); pickPlots(); };
    const rgText = () => { $('#rgminv').textContent = rg.min ? rg.min.toFixed(2) : 'off'; };
    $('#rgmin').oninput = e => { rg.moved = true; rg.min = +e.target.value; rgText(); drawMic(); thInfo(); pickPlots(); };
    rgText();
  }
  const loadMic = async stem => {
    micStem = stem; maps = {}; overlay = null;
    if (netMaps && view !== 'mic') loadMap(stem, mapKind());
    const im = new Image();
    const ps = MT ? MT.previewSize() : 1024;             // zoomed in (web/mictools.js): a finer preview
    im.onload = () => { if (micStem === stem) { micImg = im; drawMic(); } };
    micNote($('#mpc'), name, stem, im, () => micStem === stem);
    CelerisMicImg.show(im, withProject(`/api/project/micraw.png?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}${ps > 1024 ? '&size=' + ps : ''}`), 'panel');
    micAhead(name, rows.map(r => r.stem), stem, 'panel', true);      // the next ones (web/micimg.js)
    loadDen(stem);                                     // (the denoised picture, when one is shown)
    if (dzc) { const k = rows.findIndex(r => r.stem === stem); dzc.update(stem, k >= 0 && rows[k + 1] ? rows[k + 1].stem : ''); }
    micPicks = null;
    if (exMode) { exLoad(stem); return; }
    if (fam && fam.pick) api(`/api/project/micpicks?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}`)
      .then(d => { if (micStem === stem) { micPicks = storedValues(d); drawMic(); thInfo(); } }).catch(() => {});
    if (MV) MV.load(stem);
    rgLoad(stem);
  };
  let detailFor = '', detailData = null;
  const detail = async stem => {                    // this micrograph's 1D CTF fit and motion (drawn here, data from the server)
    detailFor = stem; detailData = null;          // (a failed fetch leaves nothing of the last micrograph to redraw)
    let d;
    try { d = await api(`/api/project/micdetail?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}`); } catch (e) { return; }
    if (detailFor !== stem) return;
    micDet = d; drawMic();
    detailData = d;
    drawDetail(d);
  };
  // Each plot is sized to its card's width and to its content (the micrograph
  // panel): the plot area at the content's aspect between a floor and a ceiling, the motion paths and patch grids at
  // equal x / y scale with ranges about the data - one fixed 200 px height made the equal-scale plots a strip in a
  // wide card (a 40 px patch grid, a 30 A path on a -100..80 A axis) - and text sized from the card.
  const PLOT_M = {l: 46, r: 14, t: 32, b: 40}, PLOT_MAX = 440;
  const plotW = el => Math.max(120, (el.clientWidth || 300) - PLOT_M.l - PLOT_M.r);
  const plotH = (w, aspect, lo, hi) => Math.round(Math.min(hi, Math.max(lo, w * aspect)));
  let drawnW = 0, drawnT = 0, drawnCols = 0;       // the side's width and grid columns of the last finished draw, and when
  const gridCols = () => { const g = $('.mc .mpgrid'); return g ? getComputedStyle(g).gridTemplateColumns.split(' ').filter(Boolean).length : 0; };
  const drawDetail = async d => {
    if (!d || !$('#mpctf')) return;
    const sideEl = $('#mpctf').closest('.mpside'), drawW = sideEl ? sideEl.clientWidth : 0;
    const T = THEME(), P = await CelerisPlots.plotly();
    try { await document.fonts.ready; } catch (e) { /* titles measured in the fallback font */ }
    if (detailData !== d || !$('#mpctf')) return;
    const fs = el => el.clientWidth >= 420 ? 13 : 12;          // tick and axis text, from the card's width
    const base = el => ({paper_bgcolor: T.surface, plot_bgcolor: T.surface, font: {family: T.font, size: fs(el), color: T.ink2},
      margin: Object.assign({}, PLOT_M), showlegend: true, legend: {orientation: 'h', x: 1, xanchor: 'right', y: 1, yanchor: 'top', bgcolor: T.surface, font: {size: fs(el) - 1}},
      hoverlabel: {bgcolor: T.well, bordercolor: T.line, font: {color: T.ink, family: T.font}}});
    const ax = {gridcolor: T.line, zeroline: false, linecolor: T.axis, automargin: true};
    // a title as wide as its card allows: its ' · ' parts on further lines when one line would be cut (the top margin
    // grows with it: titleLines)
    const meas = document.createElement('canvas').getContext('2d');
    const textW = (t, px, bold) => { meas.font = `${bold ? 600 : 400} ${px}px ${T.font}`; return meas.measureText(t.replace(/<[^>]+>/g, '')).width; };
    const wrapTitle = (t, el) => {
      const px = fs(el) + 1, room = ((el.clientWidth || 300) - 24) * 0.9, parts = t.split(' · '), lines = [];
      for (const p of parts) {
        const cur = lines.length ? lines[lines.length - 1] + ' · ' + p : '';
        if (lines.length && textW(cur, px, true) <= room) lines[lines.length - 1] = cur; else lines.push(p);
      }
      return lines;
    };
    const lineH = el => Math.round((fs(el) + 1) * 1.35);
    // (Plotly lifts a title of n lines by n - 1 lines whatever its anchor: the pad puts its first line back in the card)
    const titled = (t, el) => { const n = wrapTitle(t, el).length;
      return {text: wrapTitle(t, el).join('<br>'), x: 0, xref: 'container', xanchor: 'left', y: 1, yref: 'container', yanchor: 'top',
        pad: {t: 9 + (n - 1) * lineH(el), l: 12}, font: {size: fs(el) + 1, color: T.ink}}; };
    const topM = (t, el) => PLOT_M.t + (wrapTitle(t, el).length - 1) * lineH(el);
    // a plot's title, margins and height: the plot area areaH tall under a title of as many lines as it takes
    const framed = (el, t, m, areaH) => ({title: titled(t, el), margin: Object.assign({}, m, {t: topM(t, el)}), height: areaH + topM(t, el) + m.b});
    const cfg = {displaylogo: false, responsive: true};
    // a note in place of a plot: the plot released first (CelerisPlots.release: purged, its min-height and resizing gone)
    const note = (id, t) => { const el = CelerisPlots.release($(id)); el.innerHTML = `<div class="pnote"><b>${t[0]}</b><span>${t[1]}</span></div>`; };
    const clear = id => { const el = $(id); if (el && el.querySelector('.pnote')) el.innerHTML = ''; return el; };
    const sh = d.shifts || [];
    $('#mploc').style.display = sh.length > 1 ? '' : 'none';     // single frames: one note for both
    // the 1D CTF fit takes what its row has left of the grid's columns (all of a row of its own): no empty cell when a
    // card is hidden (a single-frame micrograph has no local motion card)
    {
      const ctf = $('#mpctf'), grid = ctf.closest('.mpgrid');
      if (grid && ctf.closest('.mc')) {
        const cols = getComputedStyle(grid).gridTemplateColumns.split(' ').filter(Boolean).length || 1;
        const cells = [...grid.children].flatMap(c => getComputedStyle(c).display === 'contents' ? [...c.children] : [c]);
        const before = cells.slice(0, cells.indexOf(ctf)).filter(c => getComputedStyle(c).display !== 'none').length;
        const rem = before % cols;
        ctf.style.gridColumn = `span ${rem ? cols - rem : cols}`;
      }
    }
    // the 1D CTF fit: a spectrum is wide by nature; its height follows the card between 170 and 240 px
    {
      const el = clear('#mpctf'), w = plotW(el);
      const k = d.res_a.map(x => 1 / x), keep = k.map(x => x >= 1 / 40);
      const sel = a => a.filter((_, i) => keep[i]);
      const ticks = [20, 10, 7, 5, 4, 3, 2.5].filter(x => x >= d.res_a[d.res_a.length - 1]);
      const tr = [{type: 'scatter', mode: 'lines', name: 'spectrum', x: sel(k), y: sel(d.measured), line: {color: T.ink2, width: 1.2},
                   customdata: sel(d.res_a), hovertemplate: '%{customdata:.2f} Å<extra></extra>'}];
      // the y range from the spectrum, past the fit's first maximum: the fitted CTF dives at the lowest frequencies
      // (before its first peak) and that dive set the scale, squeezing the oscillations into a thin band. Percentiles
      // keep a spike of the spectrum from setting it either. The fit is drawn from its first maximum on and cut where it
      // leaves the range (a gap, not a line running off the plot).
      let yrange, fitDrawn = d.fit ? sel(d.fit) : null;
      {
        const ym = sel(d.measured), yf = fitDrawn;
        let i0 = 0;
        if (yf) for (let i = 1; i < yf.length - 1; i++) if (yf[i] >= yf[i - 1] && yf[i] >= yf[i + 1]) { i0 = i; break; }
        const v = ym.slice(i0).filter(Number.isFinite).sort((a, b) => a - b);
        if (v.length > 4) {
          const q = p => v[Math.round(p * (v.length - 1))], lo = q(0.005), hi = q(0.995), pad = 0.08 * ((hi - lo) || 1);
          yrange = [lo - pad, hi + pad];
          if (yf) fitDrawn = yf.map((y, i) => i < i0 || y < yrange[0] || y > yrange[1] ? null : y);
        }
      }
      if (fitDrawn) tr.push({type: 'scatter', mode: 'lines', name: 'fitted CTF', x: sel(k), y: fitDrawn, connectgaps: false, line: {color: css('--s1'), width: 1.6}, hoverinfo: 'skip'});
      const shapes = d.fit_res_a ? [{type: 'line', x0: 1 / d.fit_res_a, x1: 1 / d.fit_res_a, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 1, dash: 'dot'}}] : [];
      const tt = d.defocus_u == null ? '<b>Spectrum</b> · no CTF fitted (CTF mode none)'
        : `<b>CTF fit</b> · defocus ${fmt(Math.round((d.defocus_u + d.defocus_v) / 2))} Å${d.phase_shift_deg != null ? ` · phase shift ${(+d.phase_shift_deg).toFixed(1)}°` : ''} · fit ${d.fit_res_a ? d.fit_res_a.toFixed(2) + ' Å' : '–'}${d.ctf_band_hi_a ? ` · band to ${(+d.ctf_band_hi_a).toFixed(1)} Å` : ''}`;
      P.react(el, tr, Object.assign(base(el), framed(el, tt, PLOT_M, plotH(w, 0.4, 160, 210)), {shapes,
        xaxis: Object.assign({title: {text: 'resolution (Å)'}, tickvals: ticks.map(x => 1 / x), ticktext: ticks.map(String)}, ax),
        yaxis: Object.assign({showticklabels: false}, ax, yrange ? {range: yrange, autorange: false} : {})}), cfg);
    }
    if (sh.length > 1) {                                   // global: the whole frame's path, frame 1 marked
      const el = clear('#mpmot'), w = plotW(el);
      const x0 = sh[0][0], y0 = sh[0][1], xs = sh.map(q => q[0] - x0), ys = sh.map(q => q[1] - y0);
      // ranges about the path, padded; the plot area takes the path's aspect within 0.55 - 1, the other axis widens
      const lo = a => Math.min(...a), hi = a => Math.max(...a);
      const span = Math.max(4, hi(xs) - lo(xs), hi(ys) - lo(ys)), pad = 0.1 * span;
      const sx = Math.max(hi(xs) - lo(xs), 2) + 2 * pad, sy = Math.max(hi(ys) - lo(ys), 2) + 2 * pad;
      const cx = (hi(xs) + lo(xs)) / 2, cy = (hi(ys) + lo(ys)) / 2;
      P.react(el, [{type: 'scatter', mode: 'lines+markers', x: xs, y: ys,
          marker: {color: sh.map((_, i) => i), colorscale: [[0, css('--data-dim')], [1, css('--s1')]], size: 6}, line: {color: T.ink3, width: 1},
          customdata: sh.map((_, i) => i + 1), hovertemplate: 'frame %{customdata}: %{x:.2f}, %{y:.2f} Å<extra></extra>'}],
        Object.assign(base(el), framed(el, `<b>Global motion</b> · ${sh.length} frames · ${fv(d.drift_a, 1)} Å path`, PLOT_M,
          plotH(w, Math.min(1, Math.max(0.55, sy / sx)), 140, PLOT_MAX)), {showlegend: false,
          xaxis: Object.assign({title: {text: 'x (Å)'}, range: [cx - sx / 2, cx + sx / 2]}, ax),
          yaxis: Object.assign({title: {text: 'y (Å)'}, range: [cy - sy / 2, cy + sy / 2], scaleanchor: 'x', constrain: 'range'}, ax)}), cfg);
    } else note('#mpmot', ['Motion', 'A single-frame micrograph: no frames to align.']);
    const L = d.local;
    if (L && L.model && L.centres) {                       // local: each patch's path beyond the global one, exaggerated
      const el = clear('#mploc'), w = plotW(el);
      const mx = Math.max(1e-6, ...L.model.flat().map(q => Math.hypot(q[0], q[1])));
      const k = 0.16 / mx, tr = [];
      L.model.forEach((path, p) => {
        const [cx, cy] = L.centres[p];
        tr.push({type: 'scatter', mode: 'lines', x: path.map(q => cx + k * q[0]), y: path.map(q => cy + k * q[1]), line: {color: css('--s1'), width: 1.6}, hoverinfo: 'skip'});
        if (L.measured) tr.push({type: 'scatter', mode: 'markers', x: L.measured[p].map(q => cx + k * q[0]), y: L.measured[p].map(q => cy + k * q[1]),
          marker: {size: 3, color: T.ink3}, hoverinfo: 'skip'});
        tr.push({type: 'scatter', mode: 'markers', x: [cx], y: [cy], marker: {size: 5, color: T.ink2}, hovertemplate: `patch ${p + 1}: up to ${Math.max(...path.map(q => Math.hypot(q[0], q[1]))).toFixed(2)} Å<extra></extra>`});
      });
      const cxs = L.centres.map(c => c[0]), cys = L.centres.map(c => c[1]);
      const ex = Math.max(...cxs.map(Math.abs), 0.5) + 0.35, ey = Math.max(...cys.map(Math.abs), 0.5) + 0.35;
      const lm = Object.assign({}, PLOT_M, {l: 14, b: 14});        // no axes: the paths take the card
      const lw = Math.max(120, (el.clientWidth || 300) - lm.l - lm.r);
      P.react(el, tr, Object.assign(base(el), framed(el, `<b>Local motion</b> · rms ${fv(d.local_rms_a, 2)} Å · paths ×${(k * 1000 / 1000 * (d.shape ? d.shape[1] * d.apix / 2 : 1)).toFixed(0)}`,
        lm, plotH(lw, ey / ex, 140, PLOT_MAX)), {showlegend: false,
        xaxis: Object.assign({visible: false, range: [-ex, ex]}, ax), yaxis: Object.assign({visible: false, range: [ey, -ey], scaleanchor: 'x', constrain: 'range'}, ax)}), cfg);
    } else note('#mploc', ['Local motion', sh.length <= 1 ? 'Needs a movie with several frames.'
      : L && L.rms_a != null ? `rms ${fv(L.rms_a, 2)} Å. The patch paths are kept by MotionCtf jobs run from now on; this one has only the rms.`
      : 'No patch motion measured (patches = 0).']);
    const pz = d.ctf_patch;
    if (pz && pz.regions_a && pz.offsets_a) {             // patch defocus: each region's offset from the micrograph's fit
      const el = clear('#mppz');
      const lim = Math.max(30, ...pz.offsets_a.map(Math.abs));
      // the regions' grid: one square per region, edge to edge, the number inside it at a size its square holds
      const gx = [...new Set(pz.regions_a.map(q => Math.round(q[0])))].sort((a, b) => a - b);
      const gy = [...new Set(pz.regions_a.map(q => Math.round(q[1])))].sort((a, b) => a - b);
      const step = a => a.length > 1 ? (a[a.length - 1] - a[0]) / (a.length - 1) : 1000;
      const gstep = Math.max(1, Math.min(step(gx), step(gy)));
      const rx = [gx[0] - gstep / 2, gx[gx.length - 1] + gstep / 2], ry = [gy[0] - gstep / 2, gy[gy.length - 1] + gstep / 2];
      const pm = Object.assign({}, PLOT_M, {l: 14, b: 14});
      const pw = Math.max(120, (el.clientWidth || 300) - pm.l - pm.r);
      const ph = plotH(pw, (ry[1] - ry[0]) / (rx[1] - rx[0]), 120, PLOT_MAX);
      const cell = Math.min(pw / ((rx[1] - rx[0]) / gstep), ph / ((ry[1] - ry[0]) / gstep));     // px per region
      const tsz = Math.max(9, Math.min(15, Math.floor(cell / 4.2)));
      const text = pz.offsets_a.map(v => (v > 0 ? '+' : '') + Math.round(v));
      const fits = cell >= 26 && Math.max(...text.map(t => t.length)) * tsz * 0.62 <= cell - 4;
      P.react(el, [{type: 'scatter', mode: fits ? 'markers+text' : 'markers', x: pz.regions_a.map(q => q[0]), y: pz.regions_a.map(q => q[1]),
          text, textfont: {size: tsz, color: T.ink}, textposition: 'middle center', cliponaxis: false,
          marker: {symbol: 'square', size: Math.max(6, cell - 3), color: pz.offsets_a, cmin: -lim, cmax: lim, colorscale: [[0, '#2c7bb6'], [0.5, '#3a3d48'], [1, '#d7191c']], line: {width: 0}},
          hovertemplate: 'region at %{x:.0f}, %{y:.0f} Å: %{text} Å<extra></extra>'}],
        Object.assign(base(el), framed(el, pz.measured === false ? `<b>Patch defocus</b> · not measured (${pz.tilt_deg > 0 ? `a ${fv(pz.tilt_deg, 0)}° plane is not plausible` : 'too few regions'})` : `<b>Patch defocus</b> · tilt ${fv(pz.tilt_deg, 1)}° · ${pz.applied ? 'applied' : pz.steep ? 'steep: used if the collection is tilted (Extract summary)' : pz.significant ? 'significant, not applied' : 'not significant'}`,
          pm, ph), {showlegend: false,
          xaxis: Object.assign({visible: false, range: rx}, ax), yaxis: Object.assign({visible: false, range: [ry[1], ry[0]], scaleanchor: 'x', constrain: 'range'}, ax)}), cfg);
    } else note('#mppz', ['Patch defocus', 'Not measured for this micrograph.']);
    drawnW = drawW; drawnCols = gridCols(); drawnT = Date.now();     // (only a draw that finished counts)
  };
  // the cards change width with the window, the rail, the Learn panel: the plots are drawn again for the new width
  if (window.ResizeObserver && !listMode && !dnPage) {
    let w0 = 0, t = 0, t2 = 0, rechecked = false;
    const side = st.querySelector('.mpside');
    const redraw = () => { if (detailData && side.isConnected) drawDetail(detailData); };
    // (a redraw changes the plots' heights, which may show or hide the page's scrollbar and so move the side's width by
    // its ~15 px: such a change right after a draw is left to the plots' own resizing - drawn again for it, the
    // heights would change back and the two would alternate). Not when the grid's columns changed (the CTF fit's
    // span would be stale); a change left alone is looked at again 800 ms after the draw and drawn if it stayed - once:
    // a scrollbar that comes and goes with each draw would otherwise make that look-again alternate too.
    if (side) new ResizeObserver(() => {
      const w = side.clientWidth; if (!w || Math.abs(w - w0) < 4) return; w0 = w;
      if (Date.now() - drawnT < 800 && Math.abs(w - drawnW) < 24 && gridCols() === drawnCols) {
        clearTimeout(t2);
        t2 = setTimeout(() => {
          if (rechecked || !side.isConnected || Math.abs(side.clientWidth - drawnW) < 4) return;
          rechecked = true; redraw();
        }, Math.max(0, drawnT + 800 - Date.now()));
        return;
      }
      rechecked = false; clearTimeout(t2); clearTimeout(t); t = setTimeout(redraw, 150);
    }).observe(side);
  }
  // limits for curation on every plotted statistic, micrographs kept / left out by hand, and selections on the plots
  // (miclimits.js): points outside are orange, saved per MotionCtf job, "Review with these limits…" makes the Curate job
  const ML = !pickMode && !dnPage && window.CelerisMicLimits ? CelerisMicLimits.attach({bar: $('#mplim'), sel: $('#mlsel'), job: name, rows: () => rows,
    redraw: () => { charts(); kpis({total: lastTotal}); }, open: i => show(i, true), canReview: () => !!(fam && fam.mc),
    review: async () => { const d = await api('/api/project/miclimits/review', {job: name}); await load(); showJob(d.job); }}) : null;
  const outside = r => !!ML && ML.isOut(r);
  const limitsBar = () => { if (ML && ML.st.loaded) ML.bar(); };
  if (ML) ML.load().then(() => { if (current === name && $('#mplim')) { limitsBar(); if (rows.length) { charts(); kpis({total: lastTotal}); } } });
  let lastTotal = null;
  const spark = sr => {                               // the trend over the micrographs: medians of 40 blocks
    if (!sr || sr.length < 8) return '';
    const nb = Math.min(40, sr.length), pts = [];
    for (let b = 0; b < nb; b++) { const blk = sr.slice(Math.floor(b * sr.length / nb), Math.floor((b + 1) * sr.length / nb)); pts.push(med(blk)); }
    const lo = Math.min(...pts), hi = Math.max(...pts), sp = hi - lo || 1;
    return `<svg viewBox="0 0 200 30" class="spark" aria-hidden="true"><path d="${pts.map((p, i) => (i ? 'L' : 'M') + (i * 200 / (nb - 1)).toFixed(1) + ' ' + (27 - 24 * (p - lo) / sp).toFixed(1)).join('')}"/></svg>`;
  };
  const axisKey = {};                                 // a plot's axis id (y3, x4 ...) -> [statistic, 'pts' | 'hist']
  const charts = async () => {
    const box = $('#mpcharts'); if (!box || !rows.length) return;
    if (!box.offsetParent) { box._stale = true; return; }           // folded (or not on the screen): drawn when shown
    box._stale = false;
    const same = pickMode && rows.every(r => r.candidates == null || r.candidates === r.picks);   // nothing below the threshold: one chart
    const T = THEME(), have = defs.filter(([key]) => new Set(rows.map(r => r[key]).filter(v => v != null)).size > 1 && !(same && key === 'candidates'));   // not constant
    const wide = box.clientWidth || 1200, fit = chartCols(wide);     // columns that fit the panel
    box._cols = fit;
    const cols = Math.max(1, Math.min(fit, have.length)), nr = Math.ceil(have.length / cols), traces = [], lay = {
      height: CHART_ROW * nr + 20, margin: {l: 52, r: 12, t: 28, b: 24}, paper_bgcolor: T.surface, plot_bgcolor: T.surface, showlegend: false,
      font: {family: T.font, size: 11, color: T.ink2}, hovermode: 'closest', annotations: [], uirevision: name,
      dragmode: ML ? 'select' : 'zoom', selectdirection: 'any', barmode: 'overlay',
      hoverlabel: {bgcolor: T.well, bordercolor: T.line, font: {color: T.ink, family: T.font}}};
    const J = ML ? ML.judge() : null, anySel = ML && ML.sel.stems.size > 0;
    have.forEach(([key, lab, u, d], n) => {
      const c = n % cols, r = Math.floor(n / cols), ax = n * 2 + 1, xs = 'x' + (ax > 1 ? ax : ''), ys = 'y' + (ax > 1 ? ax : ''), xh = 'x' + (ax + 1), yh = 'y' + (ax + 1);
      const x0 = c / cols + Math.min(0.045, 46 / wide), x1 = (c + 1) / cols - (cols === 1 ? 0.15 : Math.min(0.1, 0.22 / cols)), y1 = 1 - r / nr - 0.15 / nr, y0 = 1 - (r + 1) / nr + 0.1 / nr;
      let pts = rows.filter(q => q[key] != null);
      if (ML) pts = pts.filter(q => !ML.isOut(q)).concat(pts.filter(q => ML.isOut(q)));     // the orange ones drawn on top
      const axis = {gridcolor: T.line, zeroline: false, linecolor: T.axis, tickfont: {size: 10}};
      lay['xaxis' + (ax > 1 ? ax : '')] = Object.assign({domain: [x0, x1], anchor: ys}, axis);
      lay['yaxis' + (ax > 1 ? ax : '')] = Object.assign({domain: [y0, y1], anchor: xs}, axis);
      lay['xaxis' + (ax + 1)] = Object.assign({domain: [x1 + 0.005, (c + 1) / cols - 0.01], anchor: yh, showticklabels: false, showgrid: false}, axis);
      lay['yaxis' + (ax + 1)] = Object.assign({domain: [y0, y1], anchor: xh, matches: ys, showticklabels: false}, axis);
      const m = med(pts.map(q => q[key]));
      const lim = ML ? ML.limit(key) : null, nOut = J && J.by[key];
      lay.annotations.push({text: `<b>${lab}</b>${u ? ' (' + u + ')' : ''} · median ${fv(m, d)}${nOut ? ` · <span style="color:${css('--serious')}">${nOut.toLocaleString()} outside</span>` : ''}`,
        xref: 'paper', yref: 'paper', x: x0, y: y1, xanchor: 'left', yanchor: 'bottom', showarrow: false, font: {size: 12, color: T.ink}});
      axisKey[ys] = axisKey[xs] = [key, 'pts']; axisKey[yh] = axisKey[xh] = [key, 'hist'];
      if (lim) lim.slice(0, 2).forEach(v => { if (v != null) traces.push({type: 'scatter', mode: 'lines', x: [1, rows.length], y: [v, v], xaxis: xs, yaxis: ys, hoverinfo: 'skip', line: {color: css('--serious'), width: 1.2, dash: 'dash'}}); });
      // left out: orange (by a limit or by hand); by hand: x (left out) / diamond (kept); a selection dims the rest
      const out = ML ? pts.map(q => ML.isOut(q)) : null, hand = ML ? pts.map(q => ML.hand(q)) : null;
      const sp = anySel ? pts.map((q, i) => ML.selected(q) ? i : -1).filter(i => i >= 0) : null;
      traces.push({type: pts.length > 1500 ? 'scattergl' : 'scatter', mode: 'markers', x: pts.map(q => q.i), y: pts.map(q => q[key]), xaxis: xs, yaxis: ys, meta: key,
        marker: {color: pts.map((q, i) => out && out[i] ? css('--serious') : css('--s1')), size: 5, opacity: 0.85,
          symbol: hand && hand.some(h => h != null) ? hand.map(h => h === false ? 'x' : h === true ? 'diamond' : 'circle') : 'circle'},
        selectedpoints: sp, selected: {marker: {opacity: 1, size: 7}}, unselected: {marker: {opacity: 0.12}},
        customdata: pts.map(q => q.i), text: pts.map(q => q.stem),
        hovertemplate: `%{text}<br>${lab} %{y:.${d}f} ${u}<extra></extra>`});
      const s = rows[(sel || 1) - 1];
      if (s && s[key] != null) traces.push({type: 'scatter', mode: 'markers', x: [s.i], y: [s[key]], xaxis: xs, yaxis: ys, hoverinfo: 'skip',
        marker: {color: css('--you'), size: 11, line: {color: T.surface, width: 2}}});
      const vals = pts.map(q => q[key]), lo = vals.reduce((a, b) => a < b ? a : b), hi = vals.reduce((a, b) => a > b ? a : b), bins = {start: lo, end: hi + (hi - lo) * 1e-6, size: (hi - lo) / 30 || 1};
      // with a selection: shares (its distribution reads against all), the selected filled, every micrograph as an outline
      const sv = anySel ? pts.filter(q => ML.selected(q)).map(q => q[key]) : [], hn = sv.length ? 'probability' : '';
      if (sv.length) traces.push({type: 'histogram', y: sv, xaxis: xh, yaxis: yh, marker: {color: css('--you')}, opacity: 0.75, hoverinfo: 'skip', ybins: bins, histnorm: hn, meta: key});
      traces.push({type: 'histogram', y: vals, xaxis: xh, yaxis: yh, hoverinfo: 'skip', ybins: bins, histnorm: hn, meta: key,
        marker: sv.length ? {color: 'rgba(0,0,0,0)', line: {color: T.ink2, width: 1}} : {color: css('--data-dim')}});
      if (m != null) traces.push({type: 'scatter', mode: 'lines', x: [1, rows.length], y: [m, m], xaxis: xs, yaxis: ys, hoverinfo: 'skip', line: {color: T.ink3, width: 1, dash: 'dot'}});
    });
    const P = await CelerisPlots.plotly();
    if (!$('#mpcharts')) return;
    const clearBtn = {name: 'Clear the selection', icon: P.Icons && P.Icons.eraseshape || P.Icons.home, click: () => ML && ML.select(null)};
    lay.selections = [];                               // (the drawn box goes: the selection shows as highlighted points)
    await P.react(box, traces, lay, {displaylogo: false, responsive: true,
      modeBarButtonsToRemove: ML ? ['autoScale2d', 'toggleSpikelines'] : ['select2d', 'lasso2d', 'autoScale2d', 'toggleSpikelines'],
      modeBarButtonsToAdd: ML ? [clearBtn] : []});
    if (!box._wired) {
      box._wired = true;
      box.on('plotly_click', e => { const p = e.points.find(q => q.customdata); box._clickT = performance.now(); if (p) { show(p.customdata, true); if (exMode) toMic(); } });
      if (ML) {
        box.on('plotly_selected', e => {               // a box / lasso on a scatter, or a drag across a histogram
          if (!e) {                                    // a double-click (or a click: a point clicked keeps the selection)
            setTimeout(() => { if (performance.now() - (box._clickT || 0) > 400 && ML.sel.stems.size) ML.select(null); }, 250);
            return;
          }
          const ax = Object.keys(e.range || {}).concat(e.lassoPoints ? Object.keys(e.lassoPoints) : []).find(a => axisKey[a]);
          const pt = (e.points || []).find(q => q.data && q.data.meta && q.customdata != null);
          const [key, kind] = pt ? [pt.data.meta, 'pts'] : ax ? axisKey[ax] : [null, null];
          if (!key) return;
          const lab = (defs.find(x => x[0] === key) || [])[1] || key;
          if (kind === 'hist') {                       // the value range dragged across the histogram
            const ya = Object.keys(e.range || {}).find(a => a[0] === 'y' && axisKey[a]); if (!ya) return;
            const [a, b] = e.range[ya];
            ML.select(CelerisMicLimits.inRange(rows, key, a, b), key, [Math.min(a, b), Math.max(a, b)], lab + ' histogram');
          } else {
            const ps = (e.points || []).filter(q => q.data && q.data.meta === key && q.customdata != null);
            if (!ps.length) return ML.select(null);
            const ys = ps.map(q => q.y), byI = new Map(rows.map(r => [r.i, r.stem]));
            ML.select(ps.map(q => byI.get(q.customdata)).filter(Boolean), key, [ys.reduce((a, b) => a < b ? a : b), ys.reduce((a, b) => a > b ? a : b)], lab);
          }
        });
      }
      if (window.ResizeObserver) {                     // another width: more or fewer plots per row, else the same refitted
        let w0 = box.clientWidth;
        new ResizeObserver(() => { const w = box.clientWidth; if (!w || Math.abs(w - w0) < 2) return; w0 = w;
          if (chartCols(w) !== box._cols || box._stale) charts(); else if (box.data) P.Plots.resize(box); }).observe(box);
      }
    }
    const n = $('#mpchn');
    const wr = box.parentElement;
    if (n) n.textContent = wr.scrollHeight > wr.clientHeight + 4 ? `· ${have.length} charts in ${nr} rows: scroll inside the card` : '';
  };
  const fold = $('#mpfold');
  if (fold) fold.onclick = () => {
    const sec = $('#mpall'), off = !sec.classList.contains('fold');
    sec.classList.toggle('fold', off); fold.setAttribute('aria-expanded', String(!off));
    try { localStorage.setItem('celeris-mpall-fold', off ? '1' : '0'); } catch (e) {}
    if (!off) { const b = $('#mpcharts'); if (b && (b._stale || !b.data)) charts(); else if (b) CelerisPlots.plotly().then(P => P.Plots.resize(b)); }
  };
  // the micrographs as a list (pick jobs): number, name, filaments / picks, defocus; sorted as chosen, click to open
  let listBy = 'i', listKey = '';
  const tail = () => {                               // the name's ending all micrographs share (_EER_patch_aligned...): left out
    if (rows.length < 2) return '';
    let t = rows[0].stem;
    for (const r of rows) { while (t && !r.stem.endsWith(t)) t = t.slice(1); if (!t) break; }
    return t.length > 3 ? t : '';
  };
  const head = () => {                               // the start all names share, up to a _ - or . (a date: 20170629_): left out
    if (rows.length < 2) return '';
    let h = rows[0].stem;
    for (const r of rows) { while (h && !r.stem.startsWith(h)) h = h.slice(0, -1); if (!h) break; }
    const k = Math.max(h.lastIndexOf('_'), h.lastIndexOf('-'), h.lastIndexOf('.'));
    return k >= 3 && k + 1 < rows[0].stem.length - tail().length ? h.slice(0, k + 1) : '';
  };
  const micList = () => {
    const b = $('#mplb'); if (!b) return;
    const key = rows.length + '|' + listBy + '|' + rows.reduce((a, r) => a + (r.picks || 0) + (r.particles || 0), 0) + '|' + (window.CelerisStars ? CelerisStars.rev() : '');
    if (key === listKey) return markList(); listKey = key;
    const cnt = r => exMode ? r.particles : filMode ? r.filaments : r.picks, cut = tail();
    let rs = rows.slice();
    if (listBy === 'most') rs.sort((a, b) => (cnt(b) ?? -1) - (cnt(a) ?? -1));
    else if (listBy === 'few') rs.sort((a, b) => (cnt(a) ?? 1e9) - (cnt(b) ?? 1e9));
    else if (listBy === 'none') rs = rs.filter(r => cnt(r) === 0);
    if (listBy === 'star' || (SR && SR.only())) rs = rs.filter(r => CelerisStars.has(r.stem));
    const mk = s => window.CelerisStars ? CelerisStars.mark(s) : '', hd = head();
    b.innerHTML = rs.length ? rs.map(r => `<tr data-i="${r.i}"><td>${r.i}</td><td title="${esc(r.stem)}">${mk(r.stem)}${hd ? '<span class="muted">…</span>' : ''}${esc(r.stem.slice(hd.length, cut ? -cut.length : undefined))}</td>`
      + (filMode ? `<td class="n ${r.filaments === 0 ? 'zero' : ''}">${r.filaments ?? '–'}</td><td class="n">${r.picks ?? '–'}</td>`
        : exMode ? `<td class="n ${r.particles === 0 ? 'zero' : ''}">${r.particles ?? '–'}</td>` : `<td class="n ${r.picks === 0 ? 'zero' : ''}">${r.picks ?? '–'}</td>`)
      + `<td class="n">${r.defocus_a == null ? '–' : (r.defocus_a / 1e4).toFixed(2)}</td></tr>`).join('')
      : `<tr><td></td><td class="muted">none</td></tr>`;
    markList();
  };
  function markList() {
    const b = $('#mplb'); if (!b) return;
    const old = b.querySelector('tr.on'); if (old) old.classList.remove('on');
    const tr = b.querySelector(`tr[data-i="${sel}"]`);
    if (tr) { tr.classList.add('on'); const w = tr.closest('.mplw'), y = tr.offsetTop - w.offsetTop; if (y < w.scrollTop || y > w.scrollTop + w.clientHeight - tr.offsetHeight) w.scrollTop = y - w.clientHeight / 3; }
  }
  if ($('#mplb')) {
    $('#mplb').onclick = e => { const tr = e.target.closest('tr[data-i]'); if (tr) show(+tr.dataset.i, true); };
    $('#mpls').onchange = e => { listBy = e.target.value; micList(); };
  }
  const training = () => {                           // a learned picker: what it was trained on, how long it took
    const box = $('#mptrain'); if (!box) return;
    const s = j.summary || {}, p = j.params || {}, n = v => typeof v === 'number' ? v.toLocaleString() : null;
    const tm = v => typeof v === 'number' ? (v >= 120 ? (v / 60).toFixed(1) + ' min' : v.toFixed(v < 10 ? 1 : 0) + ' s') : null;
    const src = (jobs.find(x => x.id === +(p.positives ?? -1)) || {});
    const link = x => x && x.name ? `<a href="#${esc(x.name.slice(0, 3))}">${esc(jobTypeName(x.type))} ${esc(x.name.slice(0, 3))}</a>` : null;
    // DeepPick without training here (model general: the model in Celeris as it is; reused: another job's network)
    const untrained = !filMode && (s.model === 'general' || s.model === 'reused');
    if (untrained) {
      const net = jobs.find(x => x.id === +(p.network ?? -1));
      const t = [['Network', s.model === 'general' ? 'the general model in Celeris, as it is' : (link(net) ? `the network of ${link(net)}` : 'another job\'s network')],
        ['Picking', tm(s.pick_seconds) && `${tm(s.pick_seconds)}${typeof s.seconds_per_micrograph === 'number' ? ` <span class="muted">· ${s.seconds_per_micrograph.toFixed(2)} s each</span>` : ''}`]].filter(([, v]) => v);
      box.innerHTML = `<h3>Network</h3><table>${t.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join('')}</table>
      <p class="note">No training in this job: the network scored every micrograph as it is; the threshold keeps the picks above it.</p>`;
      return;
    }
    const given = filMode ? s.training_filaments : (s.given_positives ?? null);
    const t = [
      ['Trained on', link(src)],
      [filMode ? 'Filaments given' : (given != null ? 'Particles given' : 'Particles trained on'), n(given ?? s.positives)],
      [!filMode && given != null ? 'Particles trained on' : '', !filMode && given != null ? `${n(s.positives)}${typeof s.held_back_scored === 'number' ? ` <span class="muted">· ${n(s.held_back_scored)} held back to set the threshold</span>` : ''}` : null],
      ['Micrographs with them', s.given_micrographs != null ? `${n(s.given_micrographs)}${s.training_micrographs != null ? ` <span class="muted">· ${n(s.training_micrographs)} trained on</span>` : ''}` : n(s.training_micrographs)],
      [filMode ? 'Filament share of a micrograph' : 'Particle share of a micrograph', typeof s.prior === 'number' ? (100 * s.prior).toFixed(1) + ' %' : null],
      ['Training', tm(s.train_seconds)], ['Picking', tm(s.pick_seconds) && `${tm(s.pick_seconds)}${typeof s.seconds_per_micrograph === 'number' ? ` <span class="muted">· ${s.seconds_per_micrograph.toFixed(2)} s each</span>` : ''}`],
    ].filter(([, v]) => v);
    box.innerHTML = `<h3>Training</h3><table>${t.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join('')}</table>
      <p class="note">The network learned ${filMode ? 'filament' : 'particle'} from background on the ${filMode ? 'filaments' : 'particles'} given, then scored every micrograph; the threshold keeps the ${filMode ? 'segments' : 'picks'} above it.</p>`;
  };
  training();
  // the threshold (pickthreshold.py): the job's own (pk.threshold_state), or one being tried on the slider (thPrev) /
  // the P(ice) slider (rg). Tried values are drawn here from each candidate's stored score and filters - kept at t =
  // elig & score >= t & P(ice) >= the limit - with no request per move; Apply changes the SAME job (a running one
  // applies it before its next micrograph), never a new one unless chosen
  let pk = null, thPrev = null, thKey = null;
  const PT = window.CelerisPickThreshold;
  const tstate = () => (pk && pk.threshold_state) || null;
  const jobTh = () => { const s = tstate(); return s ? s.threshold : null; };
  const jobLim = () => { const s = tstate(); return s ? s.min_ice || 0 : 0; };
  const limNow = () => rg.on && rg.moved ? rg.min : jobLim();
  // (a change the running job has not applied yet is drawn as one being tried: the picks it will keep)
  const trying = () => thPrev != null || Math.abs(limNow() - jobLim()) > 1e-9 || !!(tstate() && tstate().pending);
  const regOk = (r, lim) => !(lim > 0 && r != null && r < lim);
  const sampleKeep = i => {                          // a candidate of the score sample, at the values tried
    if (!trying()) return !!pk.keep[i];
    const th = thPrev ?? jobTh(), lim = limNow(), r = pk.region ? pk.region[i] : null;
    if (th == null) return !!pk.keep[i] && regOk(r, lim);          // (automatic: per micrograph, as the job kept them)
    return !!(pk.elig ? pk.elig[i] : 1) && pk.score[i] >= th && regOk(r, lim);
  };
  function micKeep(i) {                              // a candidate of the micrograph shown, at the values tried
    const mp = micPicks;
    // membrane values being tried (web/membraneview.js): eligible without the membrane rule, then the rule at those values
    const mt = !!(MV && MV.trying() && !MV.along() && mp.elig_nm && mp.xy);
    if (!trying() && !mt) return mp.keep[i];
    const th = thPrev ?? jobTh() ?? (tstate() && tstate().pending ? null : mp.threshold), lim = limNow(), reg = mp.region || rg.ice, r = reg ? reg[i] : null;
    const el = mt ? mp.elig_nm[i] && MV.okAt(mp.xy[i]) : (mp.elig ? mp.elig[i] : 1);
    if (th == null || !mp.score) return (mt ? el : mp.keep[i]) && regOk(r, lim) ? 1 : 0;
    // (automatic threshold: the candidates the learned picker confirmed are kept below it too - Pick learned_confirm)
    const conf = thPrev == null && jobTh() == null && mp.learned && mp.learned[i];
    return el && (mp.score[i] >= th || conf) && regOk(r, lim) ? 1 : 0;
  }
  let cropsAt = '';
  const crops = async () => {                        // the hardest calls: candidates nearest the threshold
    const box = $('#pkcrops'); if (!box) return;
    const key = String(thPrev) + '|' + (tstate() ? tstate().rev : ''); if (key === cropsAt) return; cropsAt = key;
    box.innerHTML = `<div class="pkch"><b>${filMode ? 'Segments' : 'Picks'} around the threshold</b> <span class="muted">reading micrographs…</span></div>`;
    let d; try { d = await api(`/api/project/pickcrops?job=${encodeURIComponent(name)}${thPrev != null ? '&threshold=' + thPrev : ''}`); } catch (e) { box.innerHTML = ''; return; }
    if (!$('#pkcrops') || cropsAt !== key) return;
    box.innerHTML = `<div class="pkch"><b>${filMode ? 'Segments' : 'Picks'} around the threshold</b> <span class="muted">the hardest calls: framed in colour kept, grey left out. If the grey ones look like ${filMode ? 'filament' : 'particles'}, lower the threshold.</span></div>
      <div class="pkc">${d.tiles.map(t => `<figure class="${t.kept ? 'on' : ''}" title="${esc(t.stem)}"><img src="${t.src}" alt=""><figcaption>${t.score.toFixed(3)}</figcaption></figure>`).join('')}</div>`;
  };
  // "keeps N of M" and this micrograph's count at the values tried, the Apply / Undo buttons' state
  const thInfo = () => {
    const e = $('#pke'); if (!e || !pk || !pk.score || !pk.score.length) return;
    const s = tstate(), C = pk.candidates || pk.score.length, ths = (pk.rows || []).map(r => r.threshold).filter(x => x != null);
    const v = $('#pkv');
    if (v) v.textContent = thPrev != null ? thPrev.toFixed(3) : jobTh() == null ? 'automatic' : jobTh().toFixed(3);
    const cv = $('#pkchv'); if (cv) { cv.textContent = (v && v.textContent) || ''; $('#pkchip').hidden = false; }
    let line;
    if (!trying()) {
      const f = pk.kept / C;
      line = `keeps ${pk.kept.toLocaleString()} of ${C.toLocaleString()} (${(100 * f).toFixed(0)}%)` + (jobTh() == null && ths.length ? ` · automatic per micrograph, median ${med(ths).toFixed(3)}` : '');
    } else {
      let k = 0; for (let i = 0; i < pk.score.length; i++) if (sampleKeep(i)) k++;
      const f = k / pk.score.length;
      line = `would keep ~${Math.round(f * C).toLocaleString()} of ${C.toLocaleString()} (${(100 * f).toFixed(0)}%) · now ${pk.kept.toLocaleString()}`;
      if (micPicks && micPicks.keep && micPicks.keep.length) {
        let a = 0, b = 0; for (let i = 0; i < micPicks.keep.length; i++) { a += micPicks.keep[i] ? 1 : 0; b += micKeep(i) ? 1 : 0; }
        line += ` · this micrograph ${a} → ${b}`;
      }
    }
    e.textContent = line;
    const ap = $('#pkapply');
    const pr = fam && fam.pick && fam.pick.status === 'running';
    if (ap) { ap.disabled = !(thPrev != null || Math.abs(limNow() - jobLim()) > 1e-9); ap.textContent = pr ? 'Apply to this job (it is running)' : 'Apply to all micrographs'; }
    const st = $('#pkst'); if (st && PT) st.innerHTML = PT.status(s);
  };
  const doApply = async body => {
    ['#pkapply', '#pkundo'].forEach(id => { if ($(id)) $(id).disabled = true; });
    let d = null;
    try { d = PT ? await PT.apply(api, body, $('#pkchoice'), jobTypeName(j.type)) : await api('/api/project/pickthreshold', Object.assign({choice: 'here'}, body)); }
    catch (e) { alert(e.message); }
    if (!d) { thInfo(); if ($('#pkundo')) $('#pkundo').disabled = false; return; }
    if (d.new) { await load(); showJob(d.job); return; }
    thPrev = null; rg.moved = false;
    await thRefresh();
  };
  const reloadPicks = () => {                        // the micrograph shown: its picks as the job keeps them now
    const stem = micStem; if (!stem || !fam || !fam.pick) return;
    api(`/api/project/micpicks?job=${encodeURIComponent(name)}&stem=${encodeURIComponent(stem)}`)
      .then(d => { if (micStem === stem) { micPicks = storedValues(d); drawMic(); thInfo(); } }).catch(() => {});
  };
  // after a change (here, or applied by the running job): every number again - rows, key numbers, plots, the list, the
  // crops, the picks drawn, the job list's entry
  async function thRefresh() {
    forgetMics(name); lastN = -1; lastPk = -1; cropsAt = '';
    await tick();
    micTable(); reloadPicks(); load();
  }
  const thBar = () => {
    const b = $('#pkth'); if (!b || !pk) return;
    const s = tstate();
    if (!pk.score || !pk.score.length) { b.innerHTML = s && PT ? `<div class="ptst" id="pkst">${PT.status(s)}</div>` : ''; return; }
    const ths = (pk.rows || []).map(r => r.threshold).filter(x => x != null);
    const lo = Math.min(...pk.score), hi = Math.max(...pk.score);
    const t0 = thPrev ?? jobTh() ?? (ths.length ? med(ths) : lo);
    const prev = s && s.previous, digits = 3;
    b.innerHTML = `<div class="thh"><b>Threshold</b><b id="pkv"></b></div>
      <input type="range" id="pkr" min="${lo}" max="${hi}" step="${((hi - lo) / 400).toPrecision(2)}" value="${t0}" aria-label="score threshold" style="accent-color:var(--you)">
      <div class="muted" id="pke"></div>
      <div class="ptbtns"><button class="you" id="pkapply" title="this job keeps the candidates at this threshold: no picking again, the same job (a running one applies it before its next micrograph, to every micrograph so far and the ones to come)">Apply to all micrographs</button>
      ${prev ? `<button id="pkundo" title="the threshold before the last change, on this job again">Undo · back to ${esc(PT ? PT.text(prev.threshold, prev.min_ice, digits) : String(prev.threshold))}</button>` : ''}</div>
      <div class="ptst muted" id="pkst"></div><div id="pkchoice"></div>`;
    $('#pkr').onchange = () => crops();
    $('#pkr').oninput = e => { thPrev = +e.target.value; thInfo(); drawMic(); pickPlots(); };
    $('#pkapply').onclick = () => doApply({job: name, threshold: thPrev ?? jobTh(), min_ice: rg.on && rg.moved ? rg.min : undefined});
    if ($('#pkundo')) $('#pkundo').onclick = () => doApply({job: name, undo: true});
    thInfo();
  };
  const pickPlots = async () => {
    if (!pk || !$('#pkscore')) return;
    const P = await CelerisPlots.plotly(), T = THEME(), cfg = {displaylogo: false, responsive: true};
    if (pk.score && pk.score.length) {
      const isK = (x, i) => sampleKeep(i);
      const kept = pk.score.filter(isK), rej = pk.score.filter((x, i) => !isK(x, i));
      const ths = rows.map(r => r.threshold).filter(x => x != null), sp = await chartSpec().then(c => c.score_split).catch(() => null);
      if (!$('#pkscore')) return;
      // (without web/charts.json this one plot says so; the two below need no description)
      if (!sp) $('#pkscore').innerHTML = '<span class="muted">The score histogram could not be drawn: the chart descriptions did not load.</span>';
      else P.react($('#pkscore'), [
        {type: 'histogram', x: rej, name: 'below the threshold', marker: {color: chartColour(T, sp.dropped.colour)}, opacity: sp.dropped.opacity, xbins: {size: 0.01}, hovertemplate: 'score %{x}<br>below the threshold: %{y:,} candidates<extra></extra>'},
        {type: 'histogram', x: kept, name: 'kept', marker: {color: chartColour(T, sp.kept.colour)}, opacity: sp.kept.opacity, xbins: {size: 0.01}, hovertemplate: 'score %{x}<br>kept: %{y:,} candidates<extra></extra>'}],
        plotLayout(T, `<b>${filMode ? 'Segment' : 'Pick'} scores</b> · every candidate (sampled)`, {barmode: 'overlay', height: 210, margin: {l: 44, r: 10, t: 30, b: 34}, xaxis: {title: {text: 'score'}}, yaxis: {title: {text: 'candidates'}},
          shapes: (thPrev ?? jobTh()) != null ? [{type: 'line', x0: thPrev ?? jobTh(), x1: thPrev ?? jobTh(), yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2}}] : []}), cfg);
    }
    const ck = filMode && rows.some(r => r.filaments != null) ? 'filaments' : 'picks', cw = ck === 'filaments' ? 'filaments' : filMode ? 'segments' : 'picks';
    const n = rows.map(r => r[ck]).filter(x => x != null), Cw = cw[0].toUpperCase() + cw.slice(1);
    P.react($('#pkper'), [{type: 'histogram', x: n, marker: {color: css('--s1')}, nbinsx: 40, hovertemplate: `%{x} ${cw}: %{y:,} micrographs<extra></extra>`}],
      plotLayout(T, `<b>${Cw} per micrograph</b> · median ${fv(med(n), 0)}`, {showlegend: false, height: 210, margin: {l: 44, r: 10, t: 30, b: 36}, xaxis: {title: {text: cw}}, yaxis: {title: {text: 'micrographs'}}}), cfg);
    const dd = rows.filter(r => r[ck] != null && r.defocus_a != null);
    P.react($('#pkdef'), [{type: 'scatter', mode: 'markers', x: dd.map(r => r.defocus_a / 1e4), y: dd.map(r => r[ck]), text: dd.map(r => r.stem),
        customdata: dd.map(r => r.i), marker: {color: css('--s1'), size: 5, opacity: 0.75}, hovertemplate: `%{text}<br>%{x:.2f} µm: %{y} ${cw}<extra></extra>`}],
      plotLayout(T, `<b>${Cw} against defocus</b>`, {showlegend: false, height: 210, margin: {l: 44, r: 10, t: 30, b: 36}, xaxis: {title: {text: 'defocus (µm)'}}, yaxis: {title: {text: cw}}}), cfg);
    if (!$('#pkdef')._wired) { $('#pkdef')._wired = true; $('#pkdef').on('plotly_click', e => { const q = e.points[0]; if (q && q.customdata) show(q.customdata, true); }); }
  };
  const kpis = d => {
    if (exMode) return;                             // (an Extract job's key numbers: pages.js stageExtract)
    // no per-micrograph rows for a finished job whose summary counts micrographs (the MADE chips): the files the rows come
    // from are not on disk - the summary's counts, and which folder is missing, instead of zeros
    const S0 = j.summary || {};
    if (!rows.length && !running && (S0.micrographs > 0 || (pickMode && S0.picks > 0))) {
      const it = [];
      if (S0.micrographs > 0) it.push({v: (+S0.micrographs).toLocaleString(), c: 'micrographs, by the job summary', lead: true});
      if (pickMode && S0.picks > 0) it.push({v: (+S0.picks).toLocaleString(), c: `${filMode ? 'segments' : 'particles picked'}, by the job summary`, lead: !it.length});
      it.push({v: 'missing', c: `per-micrograph statistics${d && d.stats_dir ? ': ' + d.stats_dir + '/' : ''}`, warn: true,
        title: 'The per-micrograph statistics files this page reads (one JSON per micrograph in the MotionCtf job\'s data folder) are not on disk: deleted, moved, or a copy of the project without them. The counts are the job summary\'s; the plots and the micrograph list stay empty. Running the MotionCtf job again makes them again.'});
      setKpis(it, st);
      return;
    }
    const n = rows.length, k = [[`${n.toLocaleString()}${d.total ? ' / ' + d.total.toLocaleString() : ''}`, 'micrographs']];
    if (n > 1 && running) { const dt = (rows[n - 1].t - rows[0].t) / (n - 1); if (dt > 0) k.push([`${(60 / dt).toFixed(1)}`, 'per minute' + (d.total && !(j.params || {}).live ? ` · ~${Math.ceil((d.total - n) * dt / 60)} min left` : '')]); }
    const m = key => med(rows.map(r => r[key]));
    const sum = key => rows.reduce((a, r) => a + (r[key] || 0), 0);
    if (filMode) {                                 // filaments: how many, their segments, how many micrographs have none
      const F = sum('filaments'), P = sum('picks'), C = sum('candidates'), s = j.summary || {}, hasF = rows.some(r => r.filaments != null);
      const nF = hasF ? F : s.filaments, none = rows.filter(r => (hasF ? r.filaments : r.picks) === 0).length;
      if (nF != null) k.push([nF.toLocaleString(), 'filaments']);
      k.push([P.toLocaleString(), 'segments' + (s.filament_step_a ? `, ${fv(s.filament_step_a, 0)} Å apart` : '')]);
      if (hasF) k.push([fv(m('filaments'), 0), 'median per micrograph']);
      if (C && C !== P) k.push([`${Math.round(100 * P / C)}%`, `of ${C.toLocaleString()} segments kept`]);
      const w = +(j.params || {}).filament_width_a || (pk && pk.diameter_a);
      if (w) k.push([fv(w, 0) + ' Å', 'filament width']);
      if (none) k.push([none.toLocaleString(), 'micrographs without', none > 0.25 * n]);
      if (learned && s.training_filaments != null) k.push([s.training_filaments.toLocaleString(), `filaments trained on (${s.given_micrographs ?? '?'} micrographs)`]);
      setKpis(k.slice(0, 8).map(([v, c, w2], i) => ({v, c, warn: w2, lead: i === 1})), st);
      return;
    }
    if (pickMode) {
      const P = sum('picks'), C = sum('candidates'), picked = rows.filter(r => r.picks != null).length;
      if (j.type === 'DeepPick' && running && (j.params || {}).live)
        k[0] = [Math.max(picked, fam?.pick?.prog?.i || 0).toLocaleString(), 'micrographs picked'];
      if (!running && picked < n) k[0] = [`${picked.toLocaleString()} / ${n.toLocaleString()}`, 'micrographs picked (curated)'];
      k.push([P.toLocaleString(), 'particles picked'], [fv(m('picks'), 0), 'median per micrograph'],
        [`${C ? Math.round(100 * P / C) : 0}%`, `of ${C.toLocaleString()} candidates kept`]);
      if (pk) k.push([fv(pk.diameter_a, 0) + ' Å', `particle diameter · ${pk.method}`]);
      const none = rows.filter(r => r.picks === 0).length;
      if (none) k.push([none.toLocaleString(), 'micrographs without picks']);
      const noisy = rows.filter(r => r.pick_above === 0 && r.picks).length;     // pipeline.noise_picks: a warning only
      if (noisy) k.push([noisy.toLocaleString(), 'micrographs: picks not above noise', true, null,
        'No candidate scores above the highest peak of 4 phase-randomised copies of the micrograph: its picks cannot be told from noise (an empty hole, carbon, a contaminated edge?). Picks are kept; plot "Picks above noise copies" and leave such micrographs out with Curate or ReviewPicks']);
      setKpis(k.map(([v, c, w, sr, title], i) => ({v, c, warn: w, spark: spark(sr), title, lead: i === 1})), st);
      return;
    }
    if (j.type === 'Denoise' && (j.summary || {}).heldout) {    // its own held-out check, not the input's CTF numbers again
      const nb = numbers(j);
      if (nb.length) { setKpis(nb.map(([v, u, c], i) => ({v: fmt(v), u, c, lead: i === 1})), st); return; }
    }
    const ser = key => rows.map(r => r[key]).filter(v => v != null);
    const fitted = rows.some(r => r.defocus_a != null);    // CTF mode none: no CTF numbers to show
    if (fitted) k.push([fv(m('defocus_a') / 1e4, 2) + ' µm', 'median defocus', false, ser('defocus_a')], [fv(m('ctf_fit_a'), 2) + ' Å', 'median CTF fit', false, ser('ctf_fit_a')],
      [fv(m('astigmatism_a'), 0) + ' Å', 'median astigmatism', false, ser('astigmatism_a')]);
    else if (n) k.push(['none', 'CTF (not fitted: CTF mode none)']);
    const phase = fitted && window.CelerisMicLimits ? CelerisMicLimits.phaseMedian(rows) : null;
    if (phase != null)
      k.push([fv(phase, 2) + '°', 'median phase shift', false, rows.map(r => r.ctf_failed ? null : r.phase_shift_deg).filter(Number.isFinite),
        'Median of fitted or imported phase shifts, excluding failed CTF fits']);
    const good = rows.filter(r => r.ctf_fit_a != null && r.ctf_fit_a <= 5).length, out = rows.filter(outside).length;
    if (fitted) k.push([`${n ? Math.round(100 * good / n) : 0}%`, 'CTF fit ≤ 5 Å']);
    const failed = rows.filter(r => r.ctf_failed).length;     // untrusted fits (pipeline.ctf_fit_failed)
    if (failed) k.push([failed.toLocaleString(), 'CTF fits failed' + (rows.some(r => r.ctf_failed && !r.defocus_a) ? ' · not flipped' : ''), true, null,
      'CTF fit failed: no Thon rings agree with the fit, or its defocus is at a bound of the search range' + (rows.some(r => r.ctf_failed && !r.defocus_a) ? ' (not phase-flipped)' : '')]);
    const ambiguous = rows.filter(r => r.phase_ambiguous).length;
    if (ambiguous) k.push([ambiguous.toLocaleString(), 'Ambiguous phase shifts', true, null,
      'These fits were close to 0° or 180°. The CTF sign was uncertain, so the fit was repeated with zero shift. Check the plate history.']);
    const unresolved = rows.filter(r => r.phase_unresolved && !r.ctf_failed).length;
    const minWin = (rows.find(r => r.phase_min_windows) || {}).phase_min_windows;     // (pipeline_movie.PHASE_MIN_WINDOWS)
    if (unresolved) k.push([unresolved.toLocaleString(), 'Phase shifts not resolved', true, null,
      (minWin ? `Fewer than ${minWin}` : 'Too few') + ' Thon-ring windows hold against decoys: near focus the defocus and the phase shift trade against each other, so the fitted pair is not established by the data. Kept; check these micrographs']);
    const weak = rows.filter(r => r.ctf_warning && !r.ctf_failed && !r.phase_ambiguous && !r.phase_unresolved).length;
    if (weak) k.push([weak.toLocaleString(), 'CTF fits with < 2 Thon rings', true, null,
      'Fewer than 2 Thon rings in the CTF fit band (close to focus): the defocus is not constrained. Kept; Curate\'s Fewest Thon rings (min_ctf_rings) leaves them out']);
    k.push([out.toLocaleString(), out ? 'outside the limits below' : 'all within the limits', out > 0]);
    if (rows.some(r => r.frames > 1)) k.push([fv(m('drift_a'), 1) + ' Å', 'median drift', false, ser('drift_a')]);
    setKpis(k.map(([v, c, w, sr, title]) => ({v, c, warn: w, spark: spark(sr), title})), st);
  };
  const tick = async () => {
    clearTimeout(liveTimer);
    if (current !== name || !dnCv.isConnected) return;
    if (tabHidden() && lastN >= 0) { liveTimer = setTimeout(tick, 5000); return; }   // (drawn once; then while shown)
    try {
      // the picks' numbers beside the micrographs' rows the first time (they were asked for one after the other)
      const pkP = pickMode && lastN < 0 ? api('/api/project/jobview?job=' + encodeURIComponent(name)).catch(() => null) : null;
      const d = await micsOf(name);
      if (current !== name || !dnCv.isConnected) return;
      rows = d.rows; fam = d.family || {};
      if (fam.denoise && $('#mpdnl') && ($('#mpdnl').hidden || !denStem || denImg === false)) {    // (a running Denoise job:
        if (denImg === false) denStem = '';                                                     // the one shown, again)
        dnBar(); if (micStem) loadDen(micStem); drawMic();
      }
      if (pickMode && fam.pick) {                   // the threshold changed (here, another tab) or the running job has
        const k = `${fam.pick.threshold_rev}.${fam.pick.threshold_applied}`;      // applied it: every number again
        if (thKey != null && k !== thKey) { lastN = -1; cropsAt = ''; setTimeout(() => { micTable(); reloadPicks(); }, 0); }
        thKey = k;
      }
      if (exMode) {                                 // only the micrographs this job has extracted, numbered in that order
        rows = rows.filter(r => r.particles != null).map((r, k) => Object.assign({}, r, {i: k + 1}));
        // no micrograph statistics (particles imported without a MotionCtf's stats): the job's own rows, particles only
        if (!rows.length && j.status !== 'running') {
          if (!exRows) { try { exRows = (await api('/api/project/jobview?job=' + encodeURIComponent(name))).rows || []; } catch (e) { exRows = []; } }
          rows = exRows;
        }
      }
      const members = (dnPage ? ['mc'] : ['mc', 'pick', 'extract']).map(k => fam[k]).filter(Boolean);   // (a Denoise page: its micrographs only)
      running = members.some(x => x.status === 'running') || (dnPage && j.status === 'running');   // (a Denoise page: its own job too)
      $('#mpstate').innerHTML = (running ? '<span class="dot running pulse"></span><b>Running</b> ' : '') +
        members.map((x, k) => `<a href="#${x.name.slice(0, 3)}" class="muted" style="margin-left:6px"><span class="dot ${esc(x.status)}"></span>${{mc: 'Motion & CTF', pick: 'Pick', extract: 'Extract'}[(dnPage ? ['mc'] : ['mc', 'pick', 'extract']).filter(m => fam[m])[k]] || ''} ${esc(x.name.slice(0, 3))}</a>`).join('');
      if ($('#mpkl')) { $('#mpkl').style.display = fam.pick ? '' : 'none'; if (TP) TP.refresh(); }
      $('#mpn').textContent = exMode ? `· ${rows.length.toLocaleString()}${d.total ? ' of ' + d.total.toLocaleString() : ''} micrographs extracted`
        : j.type === 'DeepPick' && fam.pick?.prog ? '· ' + fam.pick.prog.text
        : d.total ? `· ${rows.length} of ${d.total} micrographs` : `· ${rows.length} micrographs`;
      // A previous micrograph can finish after the newest one, leaving both the row count and newest index unchanged.
      const pkN = pickMode ? [newest(), fam.pick?.prog?.i].join('|') : 0;
      const resultsChanged = rows.length !== lastN || pkN !== lastPk;
      if (resultsChanged) {
        lastPk = pkN;
        if (pickMode) { try { pk = storedValues((pkP ? await pkP : null) || await api('/api/project/jobview?job=' + encodeURIComponent(name))); } catch (e) {} }
        if (current !== name || !dnCv.isConnected) return;
        lastN = rows.length; lastTotal = d.total; kpis(d); pickPlots(); limitsBar(); thBar(); micList(); if (pickMode && !running) crops();
        if (!sel && listMode && !running) {           // a finished picking job: the first micrograph with picks (one
          const k = rows.findIndex(r => (exMode ? r.particles : filMode ? r.filaments : r.picks) > 0);    // without any shows nothing)
          show(k >= 0 ? k + 1 : rows.length);
        } else if (!sel || ($('#mpf') && $('#mpf').checked)) show(newest()); else charts();
      }
      if (running) {
        const lg = await api(`/api/project/log?job=${encodeURIComponent((fam.mc || {}).name || name)}&${offset ? 'offset=' + offset : 'tail=4000'}`);     // (its last line)
        if (lg.text && $('#llast')) { offset = lg.offset; const ls = lg.text.trimEnd().split('\n'); $('#llast').textContent = ls[ls.length - 1].replace(/^\S+ \S+ /, ''); }
        if (d.status !== 'running' && j.status === 'running') { await load(); return showJob(name, false); }
      }
    } catch (e) { /* next tick */ }
    if (running || j.status === 'running') liveTimer = setTimeout(tick, 5000);
  };
  lpText();
  $('#mplp').oninput = e => { lp = +e.target.value; lpText(); try { localStorage.setItem('celeris-lowpass', lp); } catch (err) {} drawMic(); };
  ctText();
  if ($('#mpct')) $('#mpct').oninput = e => { ct = +e.target.value; ctText(); try { localStorage.setItem('celeris-contrast', ct); } catch (err) {} drawMic(); };
  if ($('#mpdns')) $('#mpdns').onclick = e => { const b = e.target.closest('button[data-m]'); if (b) setDn(b.dataset.m); };
  dnBar();
  // D: raw <-> denoised (the last of denoised / split / side by side), while this panel is shown and has a Denoise job
  const dnCv = $('#mpc');                             // (this render's canvas: the stage element outlives the page)
  const dnKeyH = e => {
    if (!dnCv.isConnected) { document.removeEventListener('keydown', dnKeyH); return; }
    const t = e.target;
    if (e.key !== 'd' && e.key !== 'D' || e.ctrlKey || e.metaKey || e.altKey || !dnAvail() || !dnCv.offsetParent) return;
    if (t && (t.tagName === 'INPUT' && !['range', 'checkbox', 'radio'].includes(t.type) || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (document.querySelector('dialog[open]')) return;
    e.preventDefault(); setDn(effMode() === 'raw' ? lastDn : 'raw');
  };
  document.addEventListener('keydown', dnKeyH);
  // a Denoise job's page: its held-out check as one line under the micrograph (denoise.heldout_scores)
  function heldLine() {
    const el = $('#mpheldv'); if (!el) return;
    const s = j.summary || {}, h = s.heldout || {}, f = (v, k) => typeof v === 'number' ? v.toFixed(k) : null;
    const parts = [];
    if (f(h.gain_db, 1)) parts.push(`held-out gain <b>${h.gain_db > 0 ? '+' : ''}${f(h.gain_db, 1)} dB</b>`);
    if (f(h.error_ratio, 2)) parts.push(`error ${f(h.error_ratio, 2)} × the raw half's noise`);
    if (h.frc_mid && typeof h.frc_mid.raw === 'number') parts.push(`FRC ${(h.bands && h.bands.mid || []).join('–')} Å ${f(h.frc_mid.raw, 2)} → ${f(h.frc_mid.denoised, 2)}`);
    el.innerHTML = parts.length ? ' · ' + parts.join(' · ') : ' · <span class="muted">no held-out check recorded</span>';
  }
  heldLine();
  $('#mpr').oninput = e => show(+e.target.value, true);
  $('#mpp').onclick = () => stepMic(-1);
  $('#mpx').onclick = () => stepMic(1);
  if ($('#mpk')) $('#mpk').onchange = drawMic;
  if (window.CelerisPickStyle && $('#mpkl')) { CelerisPickStyle.picks.bind($('#mpkl')); CelerisPickStyle.picks.on(drawMic, $('#mpkl')); }
  if ($('#mpv')) $('#mpv').onclick = e => {
    const b = e.target.closest('button[data-v]'); if (!b) return;
    view = b.dataset.v; overlay = null;
    try { localStorage.setItem('celeris-filview', view); } catch (err) {}
    if (view !== 'mic') loadMap(micStem, mapKind());
    drawMic(); viewLegend();
  };
  viewLegend();
  st.tabIndex = 0;
  st.onkeydown = e => { if (e.key === 'ArrowLeft') stepMic(-1); if (e.key === 'ArrowRight') stepMic(1); };
  tick();
}
// classes of a 2D / 3D classification: choose the ones to keep (a sticky bar says how much is kept), sort them,
// select by resolution, see the class sizes; Save selection makes the Select job
// a class gallery left for the 3D view: the way back to it, with the classes ticked so far (by job, this page only)
const galKept = {};
const galSel = () => $('#gal') ? [...document.querySelectorAll('#gal .cls.on')].map(e => +e.dataset.c) : null;
const galBack = (st, j, sel) => {
  if (sel) galKept[j.name] = [...sel];
  return {back: () => { if (current === j.name) stageGallery(st, j); }, backLabel: 'Back to the classes'};
};
async function stageGallery(st, j) {
  st.className = 'stage';
  st.innerHTML = skeleton('Loading the classes');
  let g;
  const classes = () => api('/api/project/classes?job=' + encodeURIComponent(j.name) + '&frame=' + v3frame());
  try { g = await classes(); }
  catch (e) {
    if (current !== j.name || !st.isConnected) return;
    st.className = ''; st.innerHTML = `<div class="card pad muted" role="status">The classes cannot be shown: ${esc(e.message || String(e))}</div>`; return;
  }
  // another page, or this page drawn again meanwhile (a saved selection: load() and showJob both draw it) - the ids below
  // are looked up in the document, so a detached stage would wire the newer page's controls or none ("oninput" of null)
  if (current !== j.name || !st.isConnected) return;
  // a selection's left-out output: the page still shows what was selected on top, what this job holds below
  const ro = !!g.readonly;                  // ClassAverages: classes to look at (zoom, sort, one way), nothing to select
  const editable = !ro && (j.type !== 'Select' || g.waiting);
  // the classes ticked before the 3D view was opened come back with it (galKept, set when leaving for the view)
  const kept = editable && galKept[j.name];
  const sel = new Set(kept ? kept : g.rejected_of ? g.classes.map(c => c.cls).filter(k => !(g.chosen || []).includes(k)) : g.chosen || []);
  delete galKept[j.name];
  const is3 = g.kind === '3d', hasRes = g.classes.some(c => c.res);
  const resOf = c => c.res ?? 99;
  // a Class2D's predicted quality (classquality.py): an order to look at, off by default (the order stays size)
  const hasQ = !is3 && g.classes.some(c => c.quality != null), qOf = c => c.quality ?? -1;
  const qTip = c => c.quality != null ? `, predicted quality ${(+c.quality).toFixed(2)}${c.quality_why ? ' (' + c.quality_why + ')' : ''}` : '';
  const qBtn = hasQ ? `<button data-s="quality" title="Sort by predicted quality: a score from the class image and its particles' assignments, learned from labelled classes. An order to look at, not a selection.">predicted quality</button>` : '';
  // a Class2D's measured facts (classevidence.py), kept with the job: sortable and shown as plain numbers, no score and no
  // rule; a job without them shows none of this
  const FACTS = [
    ['signal', 'signal_nats', 'signal', 'highest first', c => (+c.signal_nats).toFixed(0), 'Sort by signal: how far the class average gains over phase-randomised copies of the same particles, in nats (highest first). A measured number to look at, not a selection.'],
    ['neighbours', 'near_pick_share', 'neighbouring picks', 'lowest first', c => (100 * c.near_pick_share).toFixed(0) + '%', 'Sort by the share of the class\'s particles that have another particle of this job within 0.6 mask diameters on the same micrograph (lowest first). A measured number to look at, not a selection.'],
    ['edge', 'edge_r2', 'straight edge', 'lowest first', c => (+c.edge_r2).toFixed(2), 'Sort by how much of the class average\'s outer ring is one straight line, as R² of the fit (lowest first). A measured number to look at, not a selection.']]
    .filter(f => !is3 && g.classes.some(c => c[f[1]] != null));
  const factBtns = FACTS.map(f => `<button data-s="${f[0]}" title="${esc(f[5])}">${f[2]}</button>`).join('') +
    (FACTS.length ? `<label class="muted factsw" title="Write the measured facts on every class picture: signal in nats, share of particles with a neighbouring pick, straight-edge fit."><input type="checkbox" id="gfacts"> facts</label>` : '');
  const factTip = c => FACTS.map(f => c[f[1]] != null ? `, ${f[2]} ${f[4](c)}` : '').join('');
  let showFacts = false; try { showFacts = FACTS.length > 0 && localStorage.getItem('celeris-classfacts') === '1'; } catch (e) {}
  const factOf = (c, k) => c[k] == null ? (k === 'near_pick_share' ? 1e9 : k === 'edge_r2' ? 1e9 : -1e9) : +c[k];
  let sortBy = 'size';
  // 2D classes as classified, or turned one way (each to match the largest class, its long axis horizontal)
  const canTurn = !is3 && g.classes.some(c => c.images_one_way);
  let oneWay = false; try { oneWay = canTurn && localStorage.getItem('celeris-oneway') === '1'; } catch (e) {}
  const img0 = c => (oneWay && c.images_one_way ? c.images_one_way : c.images)[0];
  const rs = g.classes.map(resOf).filter(r => r < 99);
  const rlo = rs.length ? Math.floor(Math.min(...rs)) : 5, rhi = rs.length ? Math.ceil(Math.max(...rs)) : 40;
  st.innerHTML = `<div class="selbar">
      <div class="sum" id="gsum"></div><div class="bar selb" ${ro ? 'hidden' : ''}><div id="gbar" style="width:0;background:var(--data)"></div></div>
      ${ro ? `<span class="seg" role="group" aria-label="sort the classes"><button data-s="size" class="on">size</button><button data-s="num">number</button>${qBtn}${factBtns}</span>` : ''}
      ${editable ? `<span class="seg" role="group" aria-label="sort the classes"><button data-s="size" class="on">size</button>${hasRes ? '<button data-s="res">resolution</button>' : ''}<button data-s="num">number</button>${qBtn}${factBtns}</span>
      <button class="quiet" data-a="all">All</button><button class="quiet" data-a="none">None</button><button class="quiet" data-a="inv">Invert</button>
      ${!is3 && !g.partial ? `<button class="quiet" id="gauto" title="the classes standing out by resolution and contrast (cryo-EM; not for negative stain): a starting selection to check">Automatic</button>` : ''}
      <button class="${g.waiting ? 'you' : 'go'}" id="gsave" disabled>${g.waiting ? 'Keep these classes' : 'Save selection'}</button>` : ''}
      ${is3 && g.classes.some(c => c.map) ? `${frameMenu('galleryframe')}<button id="g3d">Show the class maps in 3D</button>` : ''}
      ${is3 && editable && j.type !== 'Select' && g.refine_each && types.Refine3D ? `<button id="geach" disabled title="a Refine3D job for each class ticked, each on its class's particles, poses and map (the form opens first)">Refine each class…</button>` : ''}
      ${canTurn ? `<span class="seg" role="group" aria-label="class orientation" title="One way: each class turned in plane to match the largest class, with its long axis horizontal (filaments along x, one direction)"><button data-o="0" class="${oneWay ? '' : 'on'}">as classified</button><button data-o="1" class="${oneWay ? 'on' : ''}">one way</button></span>` : ''}
    </div>
    <div class="galwrap"><div>${editable || ro ? '' : '<h3 class="galh" id="gkeph"></h3>'}<div class="gal ${is3 ? 'three' : ''}" id="gal"></div>
      ${editable || ro ? '' : `<h3 class="galh" id="grejh"></h3><div class="gal rej ${is3 ? 'three' : ''}" id="grej"></div>`}</div>
      <aside class="galside">
        ${editable && hasRes ? `<div class="card pad"><b>Quick select</b><label class="lp" style="margin-top:8px"><span>Resolution better than</span><b id="grv"></b>
          <input type="range" id="grs" min="${rlo}" max="${rhi}" step="0.5" value="${rhi}"></label><div class="muted" style="font-size:12.5px;margin-top:6px">Selects the classes that pass; click any class to change it.</div></div>` : ''}
        <div class="card pad"><b>Class sizes</b> <span class="muted">largest first${ro ? '' : ', the chosen ones in colour'}</span>
          <label class="muted" style="display:flex;gap:8px;align-items:center;margin-top:8px" title="the size of the class pictures">Picture size <input type="range" id="gsize" min="64" max="220" value="${is3 ? 90 : gcell()}" style="flex:1"></label><svg id="gsz" viewBox="0 0 240 110" preserveAspectRatio="none" style="width:100%;height:clamp(64px, 11vh, 120px);margin-top:6px" role="img" aria-label="class sizes"></svg></div>
        ${ro ? `<div class="card pad numcard"><b>Numbers</b>${numsHtml(numRows(j.summary || {}))}</div>` : `<div class="card pad muted" style="font-size:12.5px">${editable ? 'Saving makes a Select job: Ab initio 3D, refinements and Extract take it as their particles.' : g.rejected_of ? `This job holds the rejected classes of ${esc(g.source)}, to use on purpose. The selection you made is ${esc(g.rejected_of)}.` : `The classes selected from ${esc(g.source)}.`}</div>`}
      </aside></div>`;
  const total = g.classes.reduce((a, c) => a + c.n, 0), maxN = Math.max(...g.classes.map(c => c.n), 1);
  const factSort = () => { const f = FACTS.find(x => x[0] === sortBy), key = f[1], sign = key === 'signal_nats' ? -1 : 1; return (a, b) => sign * (factOf(a, key) - factOf(b, key)) || b.n - a.n; };
  const draw = () => {
    const cs = [...g.classes].sort(sortBy === 'res' ? (a, b) => resOf(a) - resOf(b) : sortBy === 'num' ? (a, b) => a.cls - b.cls : sortBy === 'quality' ? (a, b) => qOf(b) - qOf(a) || b.n - a.n : FACTS.some(f => f[0] === sortBy) ? factSort() : (a, b) => b.n - a.n);
    const cell = c => `<button class="cls" data-c="${c.cls}" aria-pressed="${sel.has(c.cls)}" title="class ${c.cls}: ${c.n.toLocaleString()} particles${c.res ? ', ' + (+c.res).toFixed(1) + ' Å' : ''}${c.tilt != null ? `, view rot ${c.rot}° tilt ${c.tilt}°` : ''}${esc(qTip(c))}${esc(factTip(c))}">
        ${showFacts && FACTS.some(f => c[f[1]] != null) ? `<span class="cfacts${sortBy === 'quality' && c.quality != null ? ' belowq' : ''}" aria-label="measured facts">${FACTS.filter(f => c[f[1]] != null).map(f => `<span>${f[2]} ${f[4](c)}</span>`).join('')}</span>` : ''}
        ${sortBy === 'quality' && c.quality != null ? `<span class="qchip" aria-label="predicted quality">${(+c.quality).toFixed(2)}</span>` : ''}
        ${c.images.length > 1 ? `<span class="three">${c.images.map(s => `<img src="${s}" alt="">`).join('')}</span>` : c.images.length ? `<img src="${img0(c)}" alt="class ${c.cls}">` : `<span class="noimg">${esc(c.no_image || 'no picture')}</span>`}
        ${c.frame ? `<span class="cls-extent">${CelerisViewFrame.extent(c.frame)}</span>` : ''}
        <span class="lab"><span>${c.cls}</span><span>${c.share != null ? (100 * c.share).toFixed(1) + '%' : c.n.toLocaleString()}${c.res ? ' · ' + (+c.res).toFixed(c.res < 10 ? 1 : 0) + ' Å' : ''}</span></span></button>`;
    if (editable || ro) $('#gal').innerHTML = cs.map(cell).join('');
    else {                                   // a finished selection: this job's own classes first, the other part below, dimmed
      const kept = cs.filter(c => sel.has(c.cls)), rej = cs.filter(c => !sel.has(c.cls)), sum = a => a.reduce((x, c) => x + c.n, 0);
      const own = g.rejected_of ? rej : kept, other = g.rejected_of ? kept : rej;
      const oh = g.rejected_of ? `This job's particles <span class="isel rejected">✕ left out by ${esc(g.rejected_of)}</span>` : `This job's particles <span class="isel selected">✓ selected</span>`;
      const xh = g.rejected_of ? `Not in this job: selected by ${esc(g.rejected_of)}` : 'Not in this job: left out';
      $('#gkeph').innerHTML = `${oh} <span class="muted">${own.length} classes · ${sum(own).toLocaleString()} particles</span>`;
      $('#gal').innerHTML = own.map(cell).join('');
      $('#grejh').innerHTML = other.length ? `${xh} <span class="muted">${other.length} classes · ${sum(other).toLocaleString()} particles</span>` : '';
      $('#grej').innerHTML = other.map(cell).join('');
    }
    if (editable) document.querySelectorAll('#gal .cls').forEach(e => e.onclick = () => { const k = +e.dataset.c; sel.has(k) ? sel.delete(k) : sel.add(k); upd(); });
    upd();
  };
  const upd = () => {
    const n = g.classes.filter(c => sel.has(c.cls)).reduce((a, c) => a + c.n, 0), pct = 100 * n / Math.max(total, 1);
    $('#gsum').innerHTML = ro ? `${g.classes.length} classes · ${total.toLocaleString()} particles <span class="muted">· Picture size zooms (side panel)</span>` : editable ? (sel.size ? `<b>${sel.size}</b> of ${g.classes.length} classes · <b>${n.toLocaleString()}</b> particles <span class="muted">(${pct.toFixed(1)}%)</span>`
      : `Click the classes to keep · ${g.classes.length} classes, ${total.toLocaleString()} particles`) : g.rejected_of
      ? `<b>${g.classes.length - sel.size}</b> classes · <b>${(total - n).toLocaleString()}</b> particles of ${esc(g.source)}: the ones ${esc(g.rejected_of)} left out`
      : `<b>${sel.size}</b> classes · <b>${n.toLocaleString()}</b> particles selected from ${esc(g.source)}`;
    $('#gbar').style.width = (g.rejected_of && !editable ? 100 - pct : pct).toFixed(1) + '%';
    if (editable) document.querySelectorAll('#gal .cls').forEach(e => { const k = +e.dataset.c; e.classList.toggle('on', sel.has(k)); e.classList.toggle('off', sel.size > 0 && !sel.has(k)); e.setAttribute('aria-pressed', sel.has(k)); });
    const b = $('#gsave'); if (b) b.disabled = !sel.size;
    const be = $('#geach'); if (be) { be.disabled = !sel.size; be.textContent = sel.size > 1 ? `Refine each class (${sel.size})…` : 'Refine each class…'; }
    const bars = [...g.classes].sort((a, b) => b.n - a.n), w = 240 / bars.length;
    $('#gsz').innerHTML = bars.map((c, i) => `<rect x="${(i * w).toFixed(2)}" y="${(108 - 104 * c.n / maxN).toFixed(1)}" width="${Math.max(w - 0.8, 0.8).toFixed(2)}" height="${(104 * c.n / maxN).toFixed(1)}" fill="${ro || (g.rejected_of && !editable ? !sel.has(c.cls) : sel.has(c.cls)) ? css('--data') : css('--axis')}"><title>class ${c.cls}: ${c.n.toLocaleString()}</title></rect>`).join('');
  };
  document.querySelectorAll('.selbar [data-o]').forEach(b => b.onclick = () => {
    oneWay = b.dataset.o === '1'; try { localStorage.setItem('celeris-oneway', oneWay ? '1' : '0'); } catch (e) {}
    document.querySelectorAll('.selbar [data-o]').forEach(x => x.classList.toggle('on', x === b)); draw();
  });
  if ($('#galleryframe')) $('#galleryframe').onchange = async e => {
    const menu = e.target;
    CelerisViewFrame.save(menu.value);
    menu.disabled = true;
    try {
      const next = await classes();
      if (menu.isConnected) { g = next; draw(); }
    } catch (err) { alert(err.message); }
    finally { menu.disabled = false; }
  };
  if ($('#g3d')) $('#g3d').onclick = () => openViewer(st, j, g.classes.filter(c => c.map).map(c => ({path: c.map})), {compare: 'all', ...galBack(st, j, sel)});
  // one Refine3D per ticked class (jobeach.py): the form opens with "job:k" for each and One job per class on
  if ($('#geach')) $('#geach').onclick = () => jobForm('Refine3D', {particles: [...sel].sort((x, y) => x - y).map(k => `${parseInt(j.name, 10)}:${k}`).join(', '), each: sel.size > 1});
  const setCell = v => st.querySelectorAll('.gal').forEach(x => x.style.setProperty('--cell', v * (is3 ? 3 : 1) + 'px'));
  $('#gsize').oninput = e => { setCell(e.target.value); if (!is3) try { localStorage.setItem('celeris-gcell', e.target.value); } catch (er) {} };
  let chosen = null; try { chosen = localStorage.getItem('celeris-gcell'); } catch (e) {}
  if (!is3 && !chosen) {                     // no size chosen: the largest tiles that show every class in the window
    const W = ($('#gal') || st).clientWidth || 800, H = parseInt(getComputedStyle($('#main')).getPropertyValue('--hero-h')) - 70 || 700, n = g.classes.length;
    let c = 220; while (c > 84 && Math.ceil(n / Math.max(1, Math.floor((W + 8) / (c + 8)))) * (c + 8) > H) c -= 4;
    $('#gsize').value = c;
  } else if (is3) {                          // 3D classes (three views a tile): as large as fit the window, not 90 px
    const W = ($('#gal') || st).clientWidth || 800, H = parseInt(getComputedStyle($('#main')).getPropertyValue('--hero-h')) - 70 || 700, n = g.classes.length;
    let c = 220; while (c > 64 && Math.ceil(n / Math.max(1, Math.floor((W + 8) / (3 * c + 8)))) * (c + 30) > H) c -= 4;
    $('#gsize').value = c;
  }
  setCell($('#gsize').value);
  if ($('#gfacts')) { $('#gfacts').checked = showFacts; $('#gfacts').onchange = e => { showFacts = e.target.checked; try { localStorage.setItem('celeris-classfacts', showFacts ? '1' : '0'); } catch (er) {} draw(); }; }
  document.querySelectorAll('.selbar [data-s]').forEach(b => b.onclick = () => { sortBy = b.dataset.s; document.querySelectorAll('.selbar [data-s]').forEach(x => x.classList.toggle('on', x === b)); draw(); });
  if (editable) {
    document.querySelectorAll('.selbar [data-a]').forEach(b => b.onclick = () => {
      const a = b.dataset.a;
      g.classes.forEach(c => { if (a === 'all') sel.add(c.cls); else if (a === 'none') sel.delete(c.cls); else sel.has(c.cls) ? sel.delete(c.cls) : sel.add(c.cls); });
      upd();
    });
    if ($('#grs')) {
      const rv = () => $('#grv').textContent = (+$('#grs').value).toFixed(1) + ' Å';
      $('#grs').oninput = () => { rv(); sel.clear(); g.classes.forEach(c => { if (resOf(c) <= +$('#grs').value) sel.add(c.cls); }); upd(); };
      rv();
    }
    if ($('#gauto')) $('#gauto').onclick = async () => {
      try {
        // g.round: a continuous (Live) Class2D's round the gallery shows, judged from its kept file
        const a = await api('/api/project/autoselect?job=' + encodeURIComponent(j.name) + (g.round ? '&round=' + g.round : '')); sel.clear(); a.classes.forEach(k => sel.add(k)); upd();
        // the Quick select slider follows: at the worst resolution among the chosen classes (not applied as a rule:
        // the automatic choice also weighs contrast, so moving the slider afterwards selects by resolution alone)
        const r = g.classes.filter(c => sel.has(c.cls)).map(resOf).filter(x => x < 99);
        if ($('#grs') && r.length) { $('#grs').value = Math.min(rhi, Math.max(rlo, Math.ceil(Math.max(...r) * 2) / 2)); $('#grv').textContent = (+$('#grs').value).toFixed(1) + ' Å'; }
      }
      catch (e) { alert(e.message); }
    };
    $('#gsave').onclick = async () => {
      $('#gsave').disabled = true;
      // g.round: a continuous (Live) Class2D's round the gallery shows - refused when another has ended meanwhile
      try {
        const d = await api('/api/project/select', Object.assign({job: j.name, classes: [...sel].sort((a, b) => a - b)}, g.round ? {round: g.round} : {}));
        // a round finished while you chose: the choice was moved to the newest round's classes by its particles
        if (d.moved) alert(`Round ${d.moved.moved_to_round} finished while you chose. Your classes ${d.moved.chosen_classes.join(', ')} of round ${d.moved.chosen_round} became classes ${d.moved.moved_classes.join(', ')} of round ${d.moved.moved_to_round} by their particles (${d.moved.moved_how}). Check them on the gallery.`);
        await load();
        // opened from the Live page's select card (livedyn.js): back there - the session takes the choice at its next tick
        if (typeof liveGal !== 'undefined' && liveGal === j.name && typeof livePage === 'function') { liveGal = null; return livePage('select'); }
        showJob(d.job);
      }
      catch (e) { alert(e.message); $('#gsave').disabled = false; if (/while you chose/.test(e.message)) showJob(j.name); }
    };
  }
  draw();
}
// pseudocolour for the grey map pictures (projections, sections, Fourier): a look-up table applied in the browser
const CMAPS = {
  gray: null, 'gray (inverted)': ['#ffffff', '#000000'],
  viridis: ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'],
  inferno: ['#000004', '#1b0c41', '#4a0c6b', '#781c6d', '#a52c60', '#cf4446', '#ed6925', '#fb9b06', '#f7d13d', '#fcffa4'],
  magma: ['#000004', '#180f3d', '#440f76', '#721f81', '#9e2f7f', '#cd4071', '#f1605d', '#fd9668', '#feca8d', '#fcfdbf'],
  cividis: ['#00224e', '#123570', '#3b496c', '#575d6d', '#707173', '#8a8779', '#a69d75', '#c4b56c', '#e4cf5b', '#fee838'],
  turbo: ['#30123b', '#4662d7', '#36aaf9', '#1ae4b6', '#72fe5e', '#c8ef34', '#faba39', '#f66b19', '#ca2a04', '#7a0403'],
  hot: ['#000000', '#7f0000', '#ff0000', '#ff7f00', '#ffff00', '#ffffff'],
  ice: ['#000000', '#0b1f4d', '#1f4f9a', '#3c8fd1', '#9fd4f2', '#ffffff'],
};
let cmapName = 'gray';
try { cmapName = localStorage.getItem('celeris-cmap') || 'gray'; } catch (e) {}
if (!(cmapName in CMAPS)) cmapName = 'gray';
const LUTS = {};
function lut(name) {
  if (LUTS[name]) return LUTS[name];
  const st = CMAPS[name].map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))), out = new Uint8ClampedArray(768);
  for (let v = 0; v < 256; v++) {
    const x = v / 255 * (st.length - 1), i = Math.min(Math.floor(x), st.length - 2), f = x - i;
    for (let c = 0; c < 3; c++) out[3 * v + c] = st[i][c] + (st[i + 1][c] - st[i][c]) * f;
  }
  return (LUTS[name] = out);
}
function colorize(img) {
  if (!img.dataset.src) img.dataset.src = img.getAttribute('src');
  if (!CMAPS[cmapName]) { if (img.getAttribute('src') !== img.dataset.src) img.src = img.dataset.src; return; }
  const name = cmapName, src = new Image();
  src.onload = () => {
    if (name !== cmapName) return;
    const c = document.createElement('canvas'); c.width = src.naturalWidth; c.height = src.naturalHeight;
    const g = c.getContext('2d'); g.drawImage(src, 0, 0);
    const im = g.getImageData(0, 0, c.width, c.height), p = im.data, L = lut(name);
    for (let k = 0; k < p.length; k += 4) { const v = p[k]; p[k] = L[3 * v]; p[k + 1] = L[3 * v + 1]; p[k + 2] = L[3 * v + 2]; }
    g.putImageData(im, 0, 0); img.src = c.toDataURL();
  };
  src.src = img.dataset.src;
}
function recolor(root) { (root || document).querySelectorAll('img[data-cm]').forEach(colorize); }
function cmapPicker() {
  return `<select class="cmap" aria-label="colours of the map pictures" title="colours of the projections, sections and Fourier sections">${Object.keys(CMAPS).map(k => `<option ${k === cmapName ? 'selected' : ''}>${k}</option>`).join('')}</select>`;
}
document.addEventListener('change', e => {
  if (!e.target.matches('select.cmap')) return;
  cmapName = e.target.value;
  try { localStorage.setItem('celeris-cmap', cmapName); } catch (err) {}
  document.querySelectorAll('select.cmap').forEach(x => x.value = cmapName);
  recolor(document);
});
// the half-map FSC (data/jNNN_fsc.json) drawn for the narrow column beside the map: readable at that width
// j: the job - a refinement that kept its iterations' curves (live.py: data/jNNN_fsc_history.json) adds them under the
// final curves as one legend entry, "earlier iterations", hidden until clicked (web/fscage.js: darker / greyer by age)
// rows a horizontal Plotly legend of these traces takes in w px (~5.6 px a character at 10.5 px, 40 px of line and
// gaps an item; traces without a legend entry left out): the FSC card grows by a row each past three
function legendWidth(s) {
  return 40 + 5.6 * Math.max(...String(s).split('<br>').map(p => p.replace(/<[^>]*>/g, '').length));
}
function legendRows(traces, w) {
  let rows = 1, used = 0;
  for (const t of traces) {
    if (t.showlegend === false || !t.name) continue;
    const iw = legendWidth(t.name);
    if (used && used + iw > w) { rows += 1; used = 0; }
    used += iw;
    rows += String(t.name).split('<br>').length - 1;     // an entry on two lines: a row more (counted generously)
  }
  return rows;
}
// an entry wider than the legend's w px (Plotly does not wrap legend text: a narrow card cut it off) on two lines,
// broken at the space nearest its middle
function legendWrap(name, w) {
  if (legendWidth(name) <= w) return name;
  const plain = name.replace(/<[^>]*>/g, ''), mid = plain.length / 2;
  let best = -1;
  for (let i = name.indexOf(' '); i >= 0; i = name.indexOf(' ', i + 1)) {
    if (name.slice(0, i).split('<').length !== name.slice(0, i).split('>').length) continue;   // not inside a tag
    const at = name.slice(0, i).replace(/<[^>]*>/g, '').length;
    if (best < 0 || Math.abs(at - mid) < Math.abs(name.slice(0, best).replace(/<[^>]*>/g, '').length - mid)) best = i;
  }
  const two = best < 0 ? name : name.slice(0, best) + '<br>' + name.slice(best + 1);
  if (legendWidth(two) <= w) return two;
  // halves still too wide (the card narrower still, or the legend measured wider than estimated: sideFSC asks again
  // at a narrower w): words filled into as many lines as it takes (a tag never holds a space here: <b>, </b>)
  const max = Math.max(1, Math.floor((w - 40) / 5.6)), plainLen = s => s.replace(/<[^>]*>/g, '').length, lines = [];
  for (const word of name.split(' ')) {
    const cur = lines[lines.length - 1];
    if (cur !== undefined && plainLen(cur + ' ' + word) <= max) lines[lines.length - 1] = cur + ' ' + word; else lines.push(word);
  }
  return lines.join('<br>');
}

// web/charts.json: one description per chart, shared with the saved figures (plotstyle.chart): fetched once
let chartSpecP = null;
const chartSpec = () => chartSpecP || (chartSpecP = fetch("/web/charts.json").then(r => { if (!r.ok) throw new Error("charts.json " + r.status); return r.json(); }).catch(e => { chartSpecP = null; throw e; }));
// a description's colour token (s1..s8, ink2, ink3, grid) and line style in this theme
const chartColour = (T, c) => /^s\d$/.test(c) ? css('--' + c) : T[c];
const chartDash = d => ({solid: 'solid', dash: 'dash', dot: 'dot', dashdot: 'dashdot'})[d] || 'solid';
async function sideFSC(box, f, j = null) {
  const d = await (await fetch(file(f.path))).json(), spec = (await chartSpec()).fsc;
  d.resolution_a = headlineA(d.resolution_a, j && !classOf(f.path) ? j.summary : null);   // the key number's figure
  const hf = j && !classOf(f.path) && (j.files || []).find(x => /^j\d+_fsc_history\.json$/.test(basename(x.path)) && jobDir(x.path) === jobDir(f.path));
  const hist = hf && window.CelerisFscAge ? await fetch(file(hf.path)).then(r => r.ok ? r.json() : null).catch(() => null) : null;
  const P = await CelerisPlots.plotly(), T = THEME(), x = d.spatial_frequency_inv_a, cv = d.curves || {};
  const main = cv[d.main_curve] ? d.main_curve : 'corrected';
  // VolumeTools, Combine ...: a map against its reference, not two half maps (older files: no corrected curve at all)
  const ref = d.compares === 'reference' || (j && j.type === 'VolumeTools' && !cv.corrected && !d.resolution_a && (main === 'masked' || main === 'unmasked' || !cv[main]));
  const dm = main === 'cross_validated';           // DensityModify: cross-validated against the untouched halves
  // fscset.mask_edge_check: the job's own, or this classNN_ / bodyNN_ file's class / body row (fscage.js)
  const meWarn = !!(j && window.CelerisFscAge && CelerisFscAge.maskEdgeWarns && CelerisFscAge.maskEdgeWarns(j.summary, f.path));
  if (!ref && !cv.tight && cv.masked) cv.tight = cv.masked;   // older jobs: 'masked' = the solvent (tight) mask's curve
  // the FSC set (fscset.py): corrected / tight / loose / unmasked shown, spherical and the randomised helper a click
  // away in the legend; each curve's FSC 0.143 resolution in its legend entry; curves an older job lacks are left out
  const L = (ref ? [['masked', 'map against reference, in the mask', css('--s1'), 'solid', 2.2],
                    ['unmasked', 'map against reference, no mask', cv.masked ? T.ink3 : css('--s1'), cv.masked ? 'dot' : 'solid', cv.masked ? 1.5 : 2.2]]
                : dm ? (await chartSpec()).fsc_density_modified.curves.map(c => [c.key === 'cross_validated' ? main : c.key, c.label,
                   chartColour(T, c.colour), chartDash(c.dash), c.width])      // (web/charts.json; denmod.figure draws the same)
                // the half-map set as web/charts.json describes it (the saved fsc.png draws the same): the curve the
                // job reports first (FSC bridge rule 2: the unmasked fallback, the masked corrected one beside it),
                // phase-randomisation-only / spherical / randomised a click away in the legend, the mask core and edge shell shown
                // when fscset.mask_edge_check warns
                : spec.curves.map(c => [c.key === 'corrected' ? main : c.key,
                    c.key !== 'corrected' ? c.label : cv.corrected_masked ? c.label_fallback
                      : main === 'corrected' ? c.label : 'masked, corrected',
                    chartColour(T, c.colour), chartDash(c.dash), c.width,
                    c.show === 'legend' ? 'legendonly' : c.show === 'warn' ? (meWarn ? true : 'legendonly') : undefined])
                  .filter(([k], i) => i === 0 || k !== main)).filter(([k]) => cv[k]);
  // as the job reported it (maputil.FSC_RULE, fsc_rule in the file): RELION's last shell at or above 0.143; files
  // written before the rule was recorded used the first shell below it
  const oneBelow = (d.fsc_rule || 'first_below') === 'first_below';
  const res143 = y => { for (let i = 1; i < y.length; i++) if ((y[i] ?? 0) < 0.143) return d.box_a / (oneBelow ? i : Math.max(i - 1, 1)); return null; };
  const lw = Math.max(120, (box.clientWidth || 300) - 46);
  const entry = ([k, name]) => {
    const r_ = k === 'randomised' ? null : (k === main && d.resolution_a) || res143(cv[k]);
    return r_ ? `${name} <b>${r_.toFixed(2)}</b> Å` : name;
  };
  const tr = L.map(([k, name, color, dash, width, vis], i) => {
    const nm = legendWrap(entry(L[i]), lw);
    return {type: 'scatter', mode: 'lines', name: nm, x, y: cv[k], line: {color, width, dash}, visible: vis || true,
      customdata: x.map(v => v > 0 ? (1 / v).toFixed(2) : '∞'), hovertemplate: `${name}: %{y:.3f} at %{customdata} Å<extra></extra>`};
  });
  const r = d.resolution_a, xmax = Math.max(...x.filter(v => v != null));
  if (r) tr.push({type: 'scatter', mode: 'markers', x: [1 / r], y: [0.143], marker: {color: css('--s1'), size: 7}, showlegend: false, hovertemplate: `FSC 0.143 at ${r.toFixed(2)} Å<extra></extra>`});
  // the iterations' half-map FSC (unmasked by a solvent mask while it ran: not the corrected curve), oldest first, under the final curves
  const earlier = hist && hist.fsc_history && hist.fsc_history.length > 1
    ? CelerisFscAge.historyTraces(hist.fsc_history, {colors: [css('--s1')], bg: T.surface, legend: true, visible: 'legendonly', last: false}) : [];
  tr.unshift(...earlier);
  // tick labels horizontal: from the finest resolution down, a tick only where it stands ~36 px from the last one (the
  // low-resolution ticks crowd at the left of a 1/d axis; in a 300 px card Plotly turned all of them 90 degrees)
  const gap = xmax * 36 / Math.max(120, (box.clientWidth || 300) - 46), ticks = [];
  [2, 2.2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 15, 20, 30, 50].filter(v => 1 / v <= xmax * 1.001)
    .forEach(v => { if (!ticks.length || 1 / ticks[ticks.length - 1] - 1 / v >= gap) ticks.push(v); });
  const many = tr.length - earlier.length + (earlier.length ? 1 : 0) > 3;   // the full set: its legend below the plot (click a curve to hide / show it)
  // the legend's rows below the plot in this card's width (~5.6 px a character at 10.5 px, 40 px of line and gaps an
  // item): taller by a row each past three, so a narrow card does not cut off its last entries
  const extra = many ? Math.max(0, legendRows(tr, lw) - 3) * 19 : 0;
  await P.react(box, tr, plotLayout(T, r ? `<b>${r.toFixed(2)} Å</b> at FSC 0.143` : ref ? 'Map against reference' : 'Half-map FSC', {height: (many ? 330 : 250) + extra + (earlier.length ? 22 : 0), margin: {l: 38, r: 8, t: 30, b: (many ? 40 : 36) + extra},
    legend: many ? {orientation: 'h', x: 0, xanchor: 'left', y: -0.2, yanchor: 'top', bgcolor: 'rgba(0,0,0,0)', font: {size: 10.5}, itemclick: 'toggle', itemdoubleclick: 'toggleothers'}
      : {orientation: 'v', x: 0.98, xanchor: 'right', y: 0.98, bgcolor: 'rgba(0,0,0,0)', font: {size: 10.5}},
    xaxis: {range: [0, xmax], tickvals: ticks.map(v => 1 / v), ticktext: ticks.map(String), tickangle: 0, title: {text: spec.xlabel, standoff: 4}},
    yaxis: {range: [-0.05, 1.03], tickvals: spec.yticks, ticktext: spec.yticklabels},
    shapes: spec.lines.map(l => ({type: 'line', xref: 'paper', x0: 0, x1: 1, y0: l.y, y1: l.y, layer: 'below',
      line: {color: chartColour(T, l.colour), width: l.dash === 'solid' ? 0.8 : 1, dash: chartDash(l.dash)}}))}),
    {displaylogo: false, responsive: true, displayModeBar: false});
  // the legend as Plotly drew it (the rows above are estimates, ~5.6 px a character): entries still past the plot's
  // right edge broken at a narrower width, rows below its foot given room (a TomoRefine3D side card at 1280 px cut
  // "regularised halves (secondary)" and "phases randomised")
  if (many) for (let k = 0, w = lw; k < 3; k++) {
    const sv = box.querySelector('svg.main-svg'), ts = [...box.querySelectorAll('.legend .legendtext')];
    if (!sv || !ts.length || !box._fullLayout) break;
    const S = sv.getBoundingClientRect(), R = ts.map(t => t.getBoundingClientRect()).filter(q => q.width > 0);
    if (!R.length) break;
    const over = Math.max(...R.map(q => q.right)) - (S.right - 4), below = Math.max(...R.map(q => q.bottom)) - (S.bottom - 4);
    if (over <= 0.5 && below <= 0.5) break;
    if (over > 0.5) {
      w = Math.max(80, w - over - 12);
      await P.restyle(box, {name: L.map(row => legendWrap(entry(row), w))}, L.map((_, i) => earlier.length + i));
    } else {
      const fl = box._fullLayout;
      await P.relayout(box, {height: Math.ceil(fl.height + below + 4), 'margin.b': Math.ceil(fl.margin.b + below + 4)});
    }
  }
  // an older one-model FSC set whose curves stop before the crossing it reports, or one refreshdiag.refresh_fsc
  // redrew (fscage.js refreshNote): one note under the plot, replaced when the card is drawn again
  let old = box.nextElementSibling;
  while (old && old.classList.contains('fsccut')) { const nx = old.nextElementSibling; old.remove(); old = nx; }
  const FA = window.CelerisFscAge;
  let note = FA && FA.refreshNote ? FA.refreshNote(d, j, f.path, main) : null;
  if (note && note.kind === 'cut') {       // left alone by refreshdiag? (its reason beside fsc.json; 404 = not tried)
    const sk = await fetch(file(f.path.replace(/[^/]*$/, '.fsc_refresh_skipped.json'))).then(r => r.ok ? r.json() : null).catch(() => null);
    if (sk) note = FA.refreshNote(d, j, f.path, main, sk);
    old = box.nextElementSibling;
    while (old && old.classList.contains('fsccut')) { const nx = old.nextElementSibling; old.remove(); old = nx; }
  }
  const A = v => typeof v === 'number' ? v.toFixed(2) + ' Å' : '';
  if (note && note.kind === 'cut')
    box.insertAdjacentHTML('afterend', `<p class="fnote muted fsccut">These curves stop at ${note.end_a.toFixed(1)} Å, before the ${note.resolution_a.toFixed(2)} Å they report: an older version misread where the half maps' data end. To draw them again from this job's half maps and mask (the reported resolution is kept): <code>python -m celeris.refreshdiag --fsc ${esc(PROJECT || 'PROJECT')} ${esc(String(j.id))}</code></p>`);
  else if (note && note.kind === 'skipped')
    box.insertAdjacentHTML('afterend', `<p class="fnote muted fsccut">These curves stop at ${note.end_a.toFixed(1)} Å, before the ${note.resolution_a.toFixed(2)} Å they report (an older version misread where the half maps' data end). They were not drawn again from this job's files: ${esc(note.reason)}.</p>`);
  else if (note && note.kind === 'redrawn') {
    const rf = note.rec;
    const head = rf.headline_from_cut_curve
      ? `The reported ${esc(A(rf.resolution_a))} was itself read from the cut curve and is kept; the full curve reads ${esc(A(rf.resolution_recomputed_a))} (run the job again for a resolution measured on the whole curve).`
      : `The resolution is the one the job reported${typeof rf.resolution_recomputed_a === 'number' ? ` (the redrawn curve reads ${esc(A(rf.resolution_recomputed_a))})` : ''}.`;
    box.insertAdjacentHTML('afterend', `<p class="fnote muted fsccut">Curves redrawn ${esc(rf.date || '')}${rf.commit ? ` (code ${esc(rf.commit)})` : ''} from the job's half maps and ${esc(rf.mask || 'mask')}: they had stopped at ${typeof rf.data_to_a_before === 'number' ? rf.data_to_a_before.toFixed(1) + ' Å' : 'a coarser shell'}. ${head}</p>`);
  }
  // the phase-randomisation-only curve more than fscset.RELION_APART_A finer than the headline (summary resolution_relion_apart)
  if (cv.corrected_relion && main === 'corrected' && j && j.summary && j.summary.resolution_relion_apart)
    box.insertAdjacentHTML('afterend', `<p class="fnote muted fsccut">tight mask: the phase-randomisation-only curve reads optimistic here; see the <a href="/docs/wiki/fsc" target="_blank">wiki</a></p>`);
}
// a sharpened map's Guinier plot (sharpen.py guinier.json): ln |F| against 1/d², before and after, the fitted range
// shaded; the B the line gives
async function sideGuinier(box, f, s) {
  // web/charts.json's Guinier plot (the sharpening figure's panel, sharpen.guinier_axes, draws the same): each curve
  // relative to its first shell up to x_to_resolution x the resolution, the fitted range shaded, the fit line
  const d = await (await fetch(file(f.path))).json(), spec = (await chartSpec()).guinier;
  const P = await CelerisPlots.plotly(), T = THEME(), s2 = d.s2_inv_a2 || [], fit = d.fit || {};
  const resA = d.resolution_a || s.resolution_a || s.resolution_corrected_a;
  // up to x_to_resolution x the resolution, and at least to the fit's end (a fit past the resolution is not cut off)
  const end = resA ? Math.max((spec.x_to_resolution / resA) ** 2, fit.to_a ? 1 / fit.to_a ** 2 : 0) * 1.0001 : Infinity;
  const keep = s2.map((v, i) => v > 0 && v <= end ? i : -1).filter(i => i >= 0);
  const x = keep.map(i => s2[i]), res = v => v > 0 ? (1 / Math.sqrt(v)).toFixed(2) : '∞';
  const used = [['MTF-corrected', fit.mtf], ['FSC-weighted', fit.weighted]].filter(([, on]) => on).map(([n]) => n);
  const label = c => c.key === 'ln_amplitude' ? `${c.label} (${fit.masked === false ? 'unmasked' : 'masked'})`
    : c.key === 'ln_amplitude_fit' && used.length ? used.join(' + ') + ' (fitted)' : c.label;
  // the fit line sits on the curve it was fitted to: the MTF-corrected / FSC-weighted one when the fit used it (an older
  // file without that curve: no fit line, rather than one drawn against the raw map's first shell)
  let ref0 = null; const refKey = used.length ? 'ln_amplitude_fit' : 'ln_amplitude';
  const tr = spec.curves.filter(c => Array.isArray(d[c.key])).map(c => {
    const y = keep.map(i => d[c.key][i]);
    if (c.key === refKey) ref0 = y[0];
    const name = label(c);
    return {type: 'scatter', mode: 'lines', name, x, y: y.map(v => v - y[0]), line: {color: chartColour(T, c.colour), width: c.width, dash: chartDash(c.dash)},
      customdata: x.map(res), hovertemplate: `${name}: %{y:.2f} at %{customdata} Å<extra></extra>`};
  });
  const lo = fit.from_a ? 1 / fit.from_a ** 2 : null, hi = fit.to_a ? 1 / fit.to_a ** 2 : null;
  const B = typeof d.b_factor === 'number' ? d.b_factor : s.b_factor, Ba = typeof d.b_auto === 'number' ? d.b_auto : B;
  if (lo && hi && typeof fit.slope === 'number' && ref0 != null) {
    const ft = spec.fit;
    tr.push({type: 'scatter', mode: 'lines', x: [lo, hi], y: [fit.slope * lo + fit.intercept - ref0, fit.slope * hi + fit.intercept - ref0],
      name: `${ft.label} ${(+fit.from_a).toFixed(0)}–${(+fit.to_a).toFixed(1)} Å: B ${Math.round(Ba)} Å²${typeof fit.r2 === 'number' ? `, r² ${fit.r2.toFixed(2)}` : ''}`,
      line: {color: chartColour(T, ft.colour), width: ft.width, dash: chartDash(ft.dash)}, hoverinfo: 'skip'});
  }
  const xmax = Math.max(...x, hi || 0, 1e-6), ticks = spec.xticks_a.filter(v => 1 / v ** 2 <= xmax * 1.001);   // (to the fit's end)
  const g = spec.range;
  P.react(box, tr, plotLayout(T, typeof B === 'number' ? `<b>B ${Math.round(B)} Å²</b>${fit.from_a ? ` fitted ${fit.from_a}–${(+fit.to_a).toFixed(2)} Å` : ''}` : 'Guinier plot', {height: 250,
    margin: {l: 42, r: 8, t: 30, b: 36}, legend: {orientation: 'v', x: 0.02, xanchor: 'left', y: 0.02, yanchor: 'bottom', bgcolor: 'rgba(0,0,0,0)', font: {size: 10.5}},
    xaxis: {range: [0, xmax], tickvals: ticks.map(v => 1 / v ** 2), ticktext: ticks.map(String), title: {text: spec.xlabel, standoff: 4}},
    yaxis: {title: {text: spec.ylabel, standoff: 2}},
    shapes: lo && hi ? [{type: 'rect', xref: 'x', yref: 'paper', x0: lo, x1: hi, y0: 0, y1: 1, fillcolor: chartColour(T, g.colour), opacity: g.opacity, line: {width: 0}, layer: 'below'}] : []}),
    {displaylogo: false, responsive: true, displayModeBar: false});
}
// a helical refinement's screw (summary.helical, abinitio.HelicalRefine): refined rise and twist with each half's,
// the start, the hand and polarity checks, and rise / twist over the iterations (per half set)
function sideHelical(box, h) {
  box.classList.add('helc');
  const f = (v, d) => typeof v === 'number' ? v.toFixed(d) : '–', hv = h.halves || [];
  const given = h.given || {}, turn = typeof h.twist_deg === 'number' && h.twist_deg ? 360 / Math.abs(h.twist_deg) : null;
  const rows = [
    ['Rise', `<b>${f(h.rise_a, 4)} Å</b>`], ['Twist', `<b>${f(h.twist_deg, 3)}°</b>`],
    ['Half sets', hv.length === 2 ? `${f(hv[0].rise_a, 4)} / ${f(hv[1].rise_a, 4)} Å` : null, 'each half set\'s own refined rise and twist'],
    ['', hv.length === 2 ? `${f(hv[0].twist_deg, 3)} / ${f(hv[1].twist_deg, 3)}°` : null],
    ['Hand', typeof h.twist_deg === 'number' ? (h.twist_deg > 0 ? 'right' : 'left') + (h.flipped ? ', start mirrored' : '') : null],
    ['Per turn', turn ? `${turn.toFixed(2)} subunits` : null, 'subunits per turn (360° / twist)'],
    ['Pitch', turn ? `${f(h.pitch_a ?? turn * h.rise_a, 1)} Å` : null],
    ['Axial symmetry', h.sym ? esc(h.sym) : null],
    ['Start', given.rise_a != null ? `${f(given.rise_a, 4)} Å · ${f(given.twist_deg, 3)}°` : null, `the values it started from (start: ${h.start || 'map'})`],
    ['Filaments', typeof h.filaments === 'number' ? h.filaments.toLocaleString() : null],
    ['Hand check', typeof h.cc === 'number' ? `cc ${h.cc.toFixed(2)} vs ${f(h.cc_other_hand, 2)}` : null, 'the start map symmetrised with this twist vs with the other hand\'s'],
  ].filter(([, v]) => v);
  // several random starts (helical_start_seeds): each one's mean fit after the joined iterations, its map's FSC to the
  // chosen start's map (aligned, to the joined resolution)
  const st = h.starts && Array.isArray(h.starts.starts) ? h.starts : null;
  const stHtml = st ? `<p class="muted" style="font-size:12px;margin:8px 0 2px">${st.n} random starts, each through the joined iterations; the best fit went on</p>
    <table>${st.starts.map(r => `<tr title="mean fit of the segments to their projections${r.fsc != null ? `; FSC to the chosen start's map to ${f(st.lock_res_a, 0)} Å after alignment` : ''}"><td>seed ${esc(String(r.seed))}${r.chosen ? ' · <b>chosen</b>' : ''}</td><td>fit ${f(r.fit, 4)}${r.fsc != null ? ` · FSC ${f(r.fsc, 2)}` : ''}</td></tr>`).join('')}</table>` : '';
  // candidate symmetries (helical_candidates): each one's trial - mean fit, cFAR, what it refined to - and the one kept
  const cd = h.candidates && Array.isArray(h.candidates.table) ? h.candidates : null;
  const cdHtml = cd ? `<p class="muted" style="font-size:12px;margin:8px 0 2px">${cd.table.length} candidate symmetries, each refined in a trial${cd.trial_segments ? ` of at most ${Number(cd.trial_segments).toLocaleString()} segments` : ''}; the one whose segments fit best went on</p>
    <table>${cd.table.map(r => `<tr title="${r.failed ? esc(String(r.failed)) : `refined to ${f(r.refined_rise_a, 4)} Å / ${f(r.refined_twist_deg, 3)}° at ${f(r.resolution_a, 2)} Å; mean fit of the segments to their projections; cFAR of the trial's half maps`}"><td>${f(r.rise_a, 4)} Å · ${f(r.twist_deg, 3)}°${r.sym && r.sym !== 'C1' ? ' ' + esc(r.sym) : ''}${r.chosen ? ' · <b>chosen</b>' : ''}</td><td>${r.failed ? 'failed' : `fit ${f(r.fit, 4)}${r.cfar != null ? ` · cFAR ${f(r.cfar, 2)}` : ''}`}</td></tr>`).join('')}</table>` : '';
  box.innerHTML = `<table>${rows.map(([k, v, t]) => `<tr${t ? ` title="${esc(t)}"` : ''}><td>${esc(k)}</td><td>${v}</td></tr>`).join('')}</table>${cdHtml}${stHtml}
    ${h.search === false ? '<p class="muted" style="font-size:12px;margin:6px 0 0">Rise and twist were held at the given values.</p>' : ''}<div class="help" id="helplot"></div>`;
  const it = (h.history || []).filter(x => Array.isArray(x.rise_a));
  if (it.length < 2 || !window.CelerisPlots) { const b = box.querySelector('#helplot'); if (b) b.remove(); return; }
  CelerisPlots.plotly().then(P => {
    const T = THEME(), x = it.map(q => q.it), c = SERIES();
    const tr = [0, 1].flatMap(k => [
      {type: 'scatter', mode: 'lines+markers', name: `rise, half ${k + 1}`, x, y: it.map(q => q.rise_a[k]), line: {color: c[k], width: 1.6}, marker: {size: 4}, hovertemplate: `half ${k + 1}: %{y:.4f} Å<extra></extra>`},
      {type: 'scatter', mode: 'lines+markers', name: `twist, half ${k + 1}`, x, y: it.map(q => q.twist_deg[k]), xaxis: 'x2', yaxis: 'y2', line: {color: c[k], width: 1.6, dash: 'dot'}, marker: {size: 4}, showlegend: false, hovertemplate: `half ${k + 1}: %{y:.4f}°<extra></extra>`}]);
    P.react(box.querySelector('#helplot'), tr, plotLayout(T, `<b>Over the iterations</b> · <span style="color:${c[0]}">half 1</span> <span style="color:${c[1]}">half 2</span>`, {height: 240, grid: {rows: 2, columns: 1, pattern: 'independent', roworder: 'top to bottom'},
      margin: {l: 62, r: 8, t: 30, b: 34}, showlegend: false,
      xaxis: {showticklabels: false, dtick: 1}, yaxis: {title: {text: 'rise (Å)'}, tickformat: '.4f', nticks: 4},
      xaxis2: {gridcolor: T.line, zeroline: false, linecolor: T.axis, tickfont: {size: 10.5}, dtick: 1, title: {text: 'iteration', font: {size: 11}}},
      yaxis2: {gridcolor: T.line, zeroline: false, linecolor: T.axis, tickfont: {size: 10.5}, tickformat: '.4f', nticks: 4, title: {text: 'twist (°)', font: {size: 11}}}}),
      {displaylogo: false, responsive: true, displayModeBar: false});
  }).catch(() => {});
}
// the directional FSC (data/jNNN_fsc_directional.json, diagnostics.write_directional_fsc): cFAR and sphericity with a
// plain verdict, and the per-cone resolutions as a histogram (300 cones of 20°)
function cfarVerdict(cfar, sph) {
  if (cfar >= 0.8 && (sph ?? 1) >= 0.95) return ['ok', 'Isotropic: about the same resolution in every direction.'];
  if (cfar >= 0.5) return ['', 'Mildly anisotropic: some directions are weaker (fewer views along them); usually harmless.'];
  return ['err', 'Anisotropic: preferred orientation. The map is smeared along its worst direction; more views (tilted collection, other classes) would help.'];
}
async function sideCFAR(box, f) {
  const d = await (await fetch(file(f.path))).json();
  const t0 = Object.keys(d.sphericity || {}).sort((a, b) => a - b)[0] || '0.143';
  const sph = (d.sphericity || {})[t0], res = (d.res_a_per_cone || {})[t0] || [];
  let [cls, say] = cfarVerdict(d.cfar, sph);
  // most cones at Nyquist (box_a / last shell): the pixel size sets every direction, so nothing is measured (old files
  // have no nyquist_cones: from the cones themselves)
  const nyq = d.box_a && (d.fsc_global || []).length > 1 ? d.box_a / (d.fsc_global.length - 1) : 0;
  const atNyq = typeof d.nyquist_cones === 'number' ? d.nyquist_cones : (nyq && res.length ? res.filter(r => r <= nyq * 1.02).length / res.length : 0);
  const unmeasured = d.status === 'not measured';
  // DensityModify's cross-validated cones (fscset.directional_cross_validated): each holds a value only while the input
  // halves' FSC stands clear of noise; not measured, the input halves' own numbers are shown, labelled as theirs
  const cv = d.cross_validated && typeof d.cones_measured_to_a === 'number', inp = (cv && unmeasured && d.input && d.input.corrected === true && d.input) || null;
  const isph = inp ? (inp.sphericity || {})[t0] : null;
  const n2 = v => typeof v === 'number' ? v.toFixed(2) : '–';
  if (inp) [cls, say] = ['', `The cross-validated cones are measured only to ${d.cones_measured_to_a.toFixed(2)} Å (where the input halves' FSC sinks into its noise), and fewer than half cross 0.143 before that, so the density-modified map has no cFAR or sphericity of its own. ` +
    (inp.status === 'measured' && typeof inp.cfar === 'number'
      ? `Input halves: sphericity ${typeof isph === 'number' ? isph.toFixed(3) : '–'}, cFAR ${n2(inp.cfar)}, ${n2(inp.min_res_a)}–${n2(inp.max_res_a)} Å by direction (shown above).`
      : 'The input halves\' directional FSC is not measured either.')];
  else if (unmeasured) [cls, say] = ['', `Not measured: the mask is too small. Only ${d.cones_measured ?? 0} of ${d.cones || res.length} cones hold enough independent Fourier samples near the resolution (each cone's FSC there is noise of ±${typeof d.band_sd === 'number' ? d.band_sd.toFixed(2) : '?'}), so no cFAR, sphericity or anisotropy is given.`];
  else if (atNyq >= 0.5) [cls, say] = ['err', `Not measured: ${Math.round(atNyq * 100)}% of the cones reach Nyquist (${nyq.toFixed(2)} Å), so every direction reads the same whatever the views. ` +
    (d.corrected ? 'Refine at a finer pixel size to see the anisotropy.' : 'These cones were not corrected for the mask (an older job): python -m celeris.refreshdiag recomputes them.')];
  else if (cv) say += ` Cross-validated cones measured to ${d.cones_measured_to_a.toFixed(2)} Å (median); only the cones that cross 0.143 before their limit set these numbers.`;
  const n = n2, src = inp && inp.status === 'measured' ? inp : null, lab = src ? ' (input halves)' : '';
  const ssph = src ? isph : sph;
  if (src) cls = cfarVerdict(src.cfar, isph)[0];
  box.innerHTML = `<div class="cfar"><div class="cfn"><div><span class="muted">cFAR${lab}</span><b class="${cls}">${n(src ? src.cfar : d.cfar)}</b></div>
      <div><span class="muted">sphericity${lab}</span><b>${typeof ssph === 'number' ? ssph.toFixed(3) : '–'}</b></div>
      <div><span class="muted">by direction${lab}</span><b class="rng">${src ? `${n(src.min_res_a)}–<wbr>${n(src.max_res_a)} Å` : unmeasured ? '–' : `${n(d.min_res_a)}–<wbr>${n(d.max_res_a)} Å`}</b></div></div>
    <div class="cfv ${cls}">${esc(say)}</div><div class="cfp"></div>
    <details class="muted cfh" data-below-ok><summary>What cFAR and sphericity mean</summary>cFAR: the smallest over the largest area under the ${d.cones || res.length} cone FSCs (${d.half_angle_deg ?? 20}° each; 1 = the same in every direction, below 0.5 = preferred orientation). Sphericity of the resolution surface at FSC ${t0}: 1 = a sphere.</details></div>`;
  if (!res.length || unmeasured) return;
  // (cross-validated: only the cones with a crossing of their own; the others' values are their limits)
  const hres = Array.isArray(d.cone_measured) ? res.filter((_, i) => d.cone_measured[i]) : res;
  // web/charts.json "cones" (the saved fsc_directional figure's histogram, diagnostics.py, draws the same)
  // (without web/charts.json: the numbers above stay, the histogram says why it is missing)
  const cs = await chartSpec().then(c => c.cones).catch(() => null);
  if (!cs) { const pl = box.querySelector('.cfp'); if (pl) pl.innerHTML = '<span class="muted">The per-cone histogram could not be drawn: the chart descriptions did not load.</span>'; return; }
  const P = await CelerisPlots.plotly(), T = THEME(), md = cs.median;
  // the median as numpy's (diagnostics.py): an even count averages the two middle values
  const hs = [...hres].sort((a, b) => a - b), mid = hs.length >> 1;
  const medv = !hs.length ? null : hs.length % 2 ? hs[mid] : (hs[mid - 1] + hs[mid]) / 2;
  P.react(box.querySelector('.cfp'), [{type: 'histogram', x: hres, nbinsx: cs.bins, marker: {color: chartColour(T, cs.colour), line: {color: T.surface, width: 0.5}},
      hovertemplate: `%{x} Å: %{y} ${cs.ylabel}<extra></extra>`}],
    plotLayout(T, '', {height: 130, margin: {l: 34, r: 8, t: 6, b: 34}, bargap: 0.04, showlegend: false,
      xaxis: {title: {text: cs.xlabel.replace('{t}', t0), standoff: 2}}, yaxis: {title: {text: cs.ylabel, standoff: 2}},
      shapes: medv != null ? [{type: 'line', x0: medv, x1: medv, yref: 'paper', y0: 0, y1: 1, line: {color: chartColour(T, md.colour), width: md.width, dash: chartDash(md.dash)}}] : []}),
    {displaylogo: false, responsive: true, displayModeBar: false});
}
// a map job's numbers for the column beside the viewer: [label, value (html), tooltip]
function volStats(s0, j = {}) {
  const A = v => typeof v === 'number' ? v.toFixed(2) + ' Å' : null, n = v => typeof v === 'number' ? v.toLocaleString() : null;
  // (keys: the top-level summary keys whose values the row shows, named at the row - never inferred from a value, which
  // a nested or worked-out number can share. Such a row is left out when the key-number strip shows them all in the
  // same digits, besideStrip; a row naming none always stays)
  const out = [], s = s0;
  const add = (k, v, t, ...keys) => { if (v === null || v === undefined || v === '') return;
    const ok = keys.length && keys.every(x => typeof s0[x] === 'number' || (typeof s0[x] === 'string' && s0[x] !== ''));
    out.push([k, v, t, ok ? keys : []]); };
  const jref = v => { const m = typeof v === 'string' && v.match(/^(\d{3})_/); const x = m && jobs.find(y => y.name === v);
    return m ? `<a href="#${m[1]}">${esc(x ? `${jobTypeName(x.type)} ${m[1]}` : v)}</a>` : (v ? esc(String(v).split('/').pop()) : null); };
  // maps that are not a reconstruction: what was done to which map
  if (j.type === 'VolumeTools' && s.operation) {
    add('Operation', esc(String(s.operation).replace(/_/g, ' ')));
    if (s.display_only) add('Use', '<b>Modified for display</b>' + (s.note ? ` <span class="muted">· ${esc(String(s.note))}</span>` : ''));
    add('Map', jref(s.source));
    if (s.reference) add('Onto', jref(s.reference));
    if (typeof s.score === 'number') add('Correlation', s.score.toFixed(3) + (typeof s.score_other_hand === 'number' ? (typeof s.score_hand === 'number'
      ? ` <span class="muted">· hands at the search level: this ${s.score_hand.toFixed(3)}, other ${s.score_other_hand.toFixed(3)}</span>`
      : ` <span class="muted">· other hand ${s.score_other_hand.toFixed(3)}</span>`) : ''), 'after the alignment, in the maps\' overlap',
      ...['score', 'score_hand', 'score_other_hand'].filter(x => typeof s[x] === 'number'));
    if (typeof s.rotation_deg === 'number') add('Moved by', `${s.rotation_deg.toFixed(1)}°` + (Array.isArray(s.shift_a) ? ` · ${Math.hypot(...s.shift_a).toFixed(1)} Å` : '') + (s.hand_flipped ? ' · <b>hand flipped</b>' : ''));
    if (typeof s.fsc_0143_a === 'number') add('FSC vs the reference', `${s.fsc_0143_a.toFixed(2)} Å at 0.143` + (typeof s.fsc_05_a === 'number' ? ` · ${s.fsc_05_a.toFixed(2)} Å at 0.5` : ''));
    // more maps aligned inside the job (on a cluster node: voltools._align_here)
    const jlabel = v => { const m = typeof v === 'string' && v.match(/^(\d{3})_/), x = m && jobs.find(y => y.name === v);   // (labels are text)
      return m ? (x ? `${jobTypeName(x.type)} ${m[1]}` : m[1]) : String(v || ''); };
    (Array.isArray(s.aligned_here) ? s.aligned_here : []).forEach(a => add(jlabel(a.source) || String(a.map),
      `FSC ${typeof a.fsc_0143_a === 'number' ? a.fsc_0143_a.toFixed(2) : '–'} Å at 0.143 · ${typeof a.fsc_05_a === 'number' ? a.fsc_05_a.toFixed(2) : '–'} Å at 0.5`
      + (a.hand_flipped ? ' · <b>hand flipped</b>' : '') + (typeof a.score === 'number' ? ` <span class="muted">· correlation ${a.score.toFixed(3)}</span>` : ''),
      'aligned onto the same reference inside this job; its map is ' + (a.file || '')));
  }
  if (j.type === 'ImportMap') {
    add('Source', s.source ? esc(String(s.source).split('/').pop()) : null);
    add('Half maps', s.half_maps ? 'yes' : 'no', 'without half maps there is no FSC: Sharpen and Density modification need them');
    if (s.hand_flipped || s.inverted) add('Changed', [s.hand_flipped && 'hand flipped', s.inverted && 'contrast inverted'].filter(Boolean).join(' · '));
  }
  if (j.type === 'MaskCreate') {
    add('Made from', jref(s.source));
    if (typeof s.volume_a3 === 'number') add('Volume', `${(s.volume_a3 / 1e6).toFixed(2)} M Å³ <span class="muted">· ${(100 * (s.box_share || 0)).toFixed(1)}% of the box</span>`, '', 'volume_a3', 'box_share');
    if (typeof s.threshold_sigma === 'number') add('Threshold', `${s.threshold_sigma} σ` + (s.lowpass_a ? ` after a ${s.lowpass_a} Å low-pass` : ''));
    if (typeof s.extend_a === 'number') add('Edge', `extended ${s.extend_a} Å, soft ${s.soft_a ?? 0} Å`);
    if (typeof s.pieces === 'number') add('Pieces kept', `${s.pieces_kept ?? '?'} of ${s.pieces}`, '', 'pieces_kept', 'pieces');
    if (typeof s.density_outside === 'number') add('Density outside', (100 * s.density_outside).toFixed(1) + '%', 'the map\'s density (above its threshold) outside the mask');
  }
  if (j.type === 'ModelMap') {
    add('Model', s.model ? esc(String(s.model).split('/').pop()) : null);
    if (typeof s.atoms === 'number') add('Atoms', `${n(s.atoms)}${s.chains ? ` · ${s.chains} chains` : ''}`);
    add('Resolution', A(s.resolution_a) + ' <span class="muted">(the low-pass asked for)</span>', 'a map computed from the model: no FSC');
    if (s.b_factor) add('B-factors', esc(String(s.b_factor)));
  }
  if (s.sample_volume && typeof s.sample_volume.share === 'number')       // sample.volume_note: a hint, MaskCreate / Sharpen
    add('Mask vs sample', `${Math.round(100 * s.sample_volume.share)}% <span class="muted">of the expected ${(s.sample_volume.expected_a3 / 1e6).toPrecision(3)} M Å³</span>`,
      'the mask\'s volume against the volume the sample\'s mass predicts (Project > Sample; protein 1.21 Å³/Da): far above 100 % is a loose mask, below it cuts density');
  if (j.type === 'ModelMap') {
    // (no reconstruction numbers below)
  } else
  if (typeof s.resolution_input_a === 'number' && typeof s.resolution_modified_halves_a === 'number') {   // DensityModify
    add('After', A(s.resolution_a), 'cross-validated FSC 0.143: each modified half scored against the other half\'s untouched map', 'resolution_a');
    add('Before', A(s.resolution_input_a), 'the input half maps\' corrected masked FSC 0.143', 'resolution_input_a');
    if (typeof s.resolution_a === 'number') add('Gain', `${(s.resolution_input_a - s.resolution_a).toFixed(2)} Å`);
    add('Modified halves', A(s.resolution_modified_halves_a) + ' <span class="muted">(optimistic)</span>',
      'the two modified halves against each other: the same prior acts on both, so this overstates the quality', 'resolution_modified_halves_a');
    if (typeof s.map_lowpass_a === 'number' && typeof s.resolution_a === 'number' && s.map_lowpass_a > s.resolution_a + 0.005)
      add('map.mrc low-pass', A(s.map_lowpass_a), 'the delivered map holds no Fourier terms past this (the input\'s resolution); the cross-validated number is that of the modified half maps (map_unsharpened.mrc)', 'map_lowpass_a');
    if (typeof s.mask_fraction === 'number') add('Mask', (100 * s.mask_fraction).toFixed(1) + '% of the box');
  } else
  {  // one resolution: the corrected masked FSC 0.143 (the job list's number); InitialModel's / Refine3D's
     // resolution_a (the last iteration's band-limited FSC) is not shown; the FSC set's spherical number is
    const main = resolution(s);
    if (s.resolution_not_a_test)                   // InitialModel: the crossing lies in the band both halves started from
      add('Resolution', A(main) + ` <span class="muted">(${s.resolution_not_a_test})</span>`,
        'FSC 0.143 in the solvent mask, kept for reference: the halves share the start below it, so it does not test the map; a refinement from this map measures it');
    else if (s.fsc_dip && s.fsc_dip.source === 'unmasked')   // FSC bridge rule 2: the unmasked fallback
      add('Resolution', A(main) + ' <span class="muted">(unmasked FSC: mask too tight for the mask correction'
          + (typeof s.fsc_dip.resolution_masked_corrected_a === 'number'
             ? `; masked, corrected ${A(s.fsc_dip.resolution_masked_corrected_a)} secondary` : '') + ')</span>',
        'gold-standard FSC 0.143 without the mask: the corrected masked FSC dips right past its phase-randomisation shell, where the mask alone correlates the randomised halves and the correction does not measure. A looser mask gives a measurable masked curve.');
    else
    add('Resolution', A(main), 'gold-standard FSC 0.143 in the solvent mask, phase-randomisation corrected', s.resolution_solvent_mask_a != null ? 'resolution_solvent_mask_a' : 'resolution_a');
    // the secondary leakage-corrected FSC (fscset.relion_curve), never the resolution
    if (typeof s.resolution_relion_a === 'number' && !s.resolution_not_a_test)
      add('Phase randomisation only', A(s.resolution_relion_a) + ' <span class="muted">(for comparison)</span>',
        'for comparison, not the resolution: FSC 0.143 in the same mask with the phase-randomisation correction alone (Chen et al. 2013); relion_postprocess gives this number on these half maps. The resolution above also removes the correlation a tight mask carries past the shells the halves share; it is the same or coarser.');
    // the secondary regularised-halves FSC (fscset.regularised_fsc), never the resolution
    if (typeof s.resolution_regularised_a === 'number' && !s.resolution_not_a_test)
      add('Regularised halves', A(s.resolution_regularised_a) + ' <span class="muted">(secondary)</span>',
        'secondary, not the resolution: FSC 0.143 of the two half maps after each was locally regularised from its own statistics, in the same mask and with the same correction as the resolution above. Programs that report the FSC of regularised half maps (cryoSPARC non-uniform refinement) report this kind of number.');
    if (typeof s.resolution_spherical_a === 'number' && s.resolution_spherical_a !== main)
      add('Spherical mask', A(s.resolution_spherical_a), 'FSC 0.143 in a soft sphere of the particle diameter (no solvent mask)', 'resolution_spherical_a');
    // fscset.mask_edge_check: the corrected FSC in the tight mask's core and in its edge shell (none for older jobs)
    const me = window.CelerisFscAge && CelerisFscAge.maskEdge ? CelerisFscAge.maskEdge(s) : null;
    if (me) add('Mask core / edge', me.warn ? `<span class="err">${esc(me.value)}</span>` : esc(me.value), me.title);
  }
  add('Unmasked', A(s.resolution_unmasked_a), 'FSC 0.143 of the unmasked half maps', 'resolution_unmasked_a');
  const dfs = s.directional_fsc, dfi = s.directional_fsc_input;
  // (DensityModify: when its cross-validated cones are not measured, the input halves' numbers, labelled as theirs)
  const dsrc = dfs && typeof dfs.cfar === 'number' ? dfs : (dfs && dfs.cross_validated && dfi && dfi.corrected === true && typeof dfi.cfar === 'number' ? dfi : null);
  if (dsrc) {
    const sp = Object.entries(dsrc.sphericity || {}).filter(e => typeof e[1] === 'number').sort((a, b) => a[0] - b[0])[0], [c] = cfarVerdict(dsrc.cfar, sp && sp[1]);
    add(dsrc === dfs ? 'cFAR' : 'cFAR (input halves)', `<span class="${c}">${dsrc.cfar.toFixed(2)}</span>` + (sp ? ` <span class="muted">· sphericity ${(+sp[1]).toFixed(3)}</span>` : ''),
      'directional FSC: the worst cone\'s FSC area over the best one\'s (1 = isotropic, < 0.5 = preferred orientation)' +
      (dsrc === dfs ? '' : `. The density-modified map's cross-validated cones are measured only to ${typeof dfs.cones_measured_to_a === 'number' ? dfs.cones_measured_to_a.toFixed(2) : '?'} Å: these are the input halves'.`));
  }
  const sh = s.sharpened || {};
  add('FSC 0.5', A(sh.resolution_fsc05_a ?? s.resolution_fsc05_a));      // a Sharpen job keeps it at the top level
  const lr = sh.local_resolution || s.local_resolution;
  if (lr && typeof lr.median_a === 'number') add('Local resolution', `${lr.median_a.toFixed(2)} Å median` + (typeof lr.p05_a === 'number'
    ? ` <span class="muted">(${lr.p05_a.toFixed(1)}–${lr.p95_a.toFixed(1)})</span>` : '')
    + (typeof lr.at_bound === 'number' && lr.at_bound >= 0.01 && typeof lr.nyquist_bound_a === 'number'
      ? ` <span class="muted">· ${Math.round(100 * lr.at_bound)}% ≤ ${lr.nyquist_bound_a.toFixed(2)} Å (Nyquist bound)</span>` : ''),
    'in the mask: median, 5 and 95 %; values within 1.1 × Nyquist are bounds (re-extract at a smaller pixel size to measure them)');
  const B = sh.b_factor ?? s.b_factor;
  if (typeof B === 'number') add('Sharpening B', B.toFixed(0) + ' Å²', 'Guinier fit of the masked map; the sharpened map is in the Map list', ...(typeof s.b_factor === 'number' && s.b_factor === B ? ['b_factor'] : []));
  const lreg = s.local_reg;
  if (lreg && typeof lreg.median_a === 'number') add('Local regularisation', `${lreg.median_a.toFixed(1)} Å median <span class="muted">(${lreg.p05_a.toFixed(1)}–${lreg.p95_a.toFixed(1)})</span>`,
    'local regularisation of the references: the finest band each region keeps (gain ≥ 0.5) in the mask, 5 / 50 / 95 %');
  const mem = s.membrane;      // Refine3D membrane auto / on (jobs.membrane_args): what was measured and decided
  if (mem && mem.mode && mem.mode !== 'off' && !mem.probe)
    add('Membrane / flexible', (mem.detected ? '<b>on</b>' : mem.mode === 'on' ? '<b>on</b>' : 'off')
      + (mem.why ? ` <span class="muted">· ${esc(mem.why)}</span>` : ''),
      'membrane "auto": the share of the solvent mask with density but no signal at the current resolution (micelle, nanodisc, flexible domain), measured once in each half map at the first iteration finer than 6 Å; a half at 20 % or more weights that part down in its own alignment reference (graded mask) and aligns in a 2x wider band for the rest of the run (without local_reg: the wider band alone). "on": the graded mask and a 2x alignment band from the start');
  if (s.particles_used != null && s.particles != null && s.particles_used !== s.particles) add('Particles', `${n(s.particles_used)} <span class="muted">of ${n(s.particles)}</span>`, '', 'particles_used', 'particles');
  else add('Particles', n(s.particles_used ?? s.particles), '', s.particles_used != null ? 'particles_used' : 'particles');
  add('Symmetry', s.sym ? esc(s.sym) : null, '', 'sym');
  if (s.box && s.apix) add('Box', `${s.box} px · ${(+s.apix).toFixed(3)} Å/px`);
  if (typeof s.scf === 'number') add('SCF', s.scf.toFixed(2), 'sampling compensation factor: 1 = uniform Fourier sampling from the views (preferred orientation lowers it)');
  if (typeof s.orientation_change_deg_median === 'number') add('Pose change', `${s.orientation_change_deg_median.toFixed(1)}° median` +
    (typeof s.orientation_change_over_10deg === 'number' ? ` · ${(100 * s.orientation_change_over_10deg).toFixed(1)}% > 10°` : ''), 'how far the orientations moved from the ones the job started from');
  if (s.view_coverage && typeof s.view_coverage.occupied === 'number') add('Views covered', (100 * s.view_coverage.occupied).toFixed(0) + '%');
  const sl = s.search_limits;    // limit_tilt (viewlimit.py): the views searched, and how many starting poses it moved
  if (sl && (sl.tilt_ranges_deg || sl.limit_tilt_deg)) {
    const rg = (sl.tilt_ranges_deg || []).map(([a, b]) => `${a}–${b}°`).join(' and ') || `limit ${sl.limit_tilt_deg}°`;
    add('Views searched', `tilt ${rg} <span class="muted">· ${n(sl.snapped || 0)} starting poses moved in` +
      (sl.searched_again ? `, ${n(sl.searched_again_took || 0)} of them took a pose a search inside found` : '') + '</span>',
      'limit_tilt_deg: only these viewing directions were searched (tilt from the map\'s z axis; a symmetry copy inside counts); starting poses outside were moved to the nearest edge');
  }
  (Array.isArray(s.modes) ? s.modes : []).forEach(m => add('Mode ' + m.mode,
    `${(100 * m.sd_rel_mean).toFixed(1)}% · halves agree ${m.half_cc == null ? '–' : m.half_cc.toFixed(2)} <span class="${m.status === 'reproducible' ? 'ok' : 'muted'}">${esc(m.status === 'reproducible' ? 'reproducible' : m.status === 'not checked' || m.half_cc == null ? 'halves not checked' : 'noise')}</span>`,
    'size along the mode (sd / |mean map|), agreement between the half sets, and whether the mode reproduces'));
  if (typeof s.filter_res_a === 'number' && Array.isArray(s.modes)) add('Modes to', A(s.filter_res_a));
  if (typeof s.duplicates_removed === 'number' && s.duplicates_removed > 0) add('Duplicates left out', n(s.duplicates_removed),
    `particles whose aligned centres were within ${s.duplicate_distance_a ?? '?'} Å of a better-fitting one`);
  const sec = s.seconds ?? s.seconds_total;
  // the method's time, and per iteration where the job kept them (history[].seconds): what the time went to
  const its = (Array.isArray(s.history) ? s.history : []).map(h => h && h.seconds).filter(v => typeof v === 'number');
  if (typeof sec === 'number') add('Run time', runSpanFine(sec) + (its.length > 1 ? ` <span class="muted">· ${its.length} iterations, ${runSpanFine(Math.min(...its))}–${runSpanFine(Math.max(...its))} each</span>` : ''),
    'the method\'s own time' + (its.length > 1 ? ', and the shortest and longest iteration' : '') + '; the header\'s "took" is the job\'s process from start to end (reading the particles and writing the maps too)');
  if (typeof s.seconds_load === 'number' && s.seconds_load >= 1) add('Reading the particles', runSpanFine(s.seconds_load));
  return out;
}
// the half-set record of a 3D job (validation.py), inside its FSC card: what the FSC can claim. A map job of a type the
// record does not cover (tomography, imported maps, POCS sharpening, map tools that combine halves) says so
// (validation_scope); a post-processing map job (DensityModify, Sharpen, VolumeTools) carries its source's (carried_label);
// jobs from before either: nothing
// (validation.HEADLINE / SHORT, the same words: a verified record's headline says it is not a test of the map)
const VALWORD = {verified: 'Half sets kept apart, not a test of the map', unknown: 'Half-set separation unknown', compromised: 'Half sets compromised'};
const VALSHORT = {verified: 'kept apart, not a test of the map', unknown: 'unknown', compromised: 'compromised'};
// the FSC card's note when the resolution is within 1.1 x Nyquist (abinitio.nyquist_note's rule: 2.2 x the pixel):
// the curve is cut off by the pixel size, so the number is a bound; re-extracting at a finer pixel size (Extract from
// this job's alignments) measures further. Older summaries carry resolution_at_nyquist only.
function nyquistNote(j) {
  const s = (j && j.summary) || {}, r = +s.resolution_a, a = +s.apix;
  const at = s.resolution_at_nyquist || (r > 0 && a > 0 && r <= 2.2 * a + 1e-6);
  if (!at) return '';
  const can = EXTRACT_ALIGNED.includes(j.type) && types.Extract;
  return `<div class="valnote nyq"><b>Signal reaches Nyquist.</b> ${r > 0 && a > 0 ? `${r.toFixed(2)} Å is within 1.1 × Nyquist (${(2 * a).toFixed(2)} Å at ${a.toFixed(3)} Å/px), so` : 'The FSC is cut off by the pixel size:'}
    the resolution is a bound, not a measurement. Re-extract the particles at a smaller pixel size (a larger saved box) from this job's alignments and refine again to measure further.
    ${can ? `<button class="quiet nyqgo">Re-extract finer…</button>` : ''}</div>`;
}
// a result with half maps and no half-set record says so ("record unavailable"): the job types that hold half maps, from
// the served job types (/api/project/jobtypes `holds`; jobdata.half_record_type is the same rule) - no list here
const halfRecordType = t => ((types[t] || {}).holds || []).includes('halves');
function validationNote(s, type) {
  const v = s && s.validation;
  if (!v || !VALWORD[v.status]) {
    const sc = s && s.validation_scope;
    if (!sc || sc.assessed !== false) return halfRecordType(type)
      ? '<div class="valnote unknown"><b>Half-set record unavailable for this job.</b> No half-set record was saved with this result. Its independence has not been assessed here.</div>' : '';
    const src = sc.source && sc.source.job ? `<details><summary>Its source</summary><ul><li>${esc(sc.source.job)}: ${esc(VALWORD[sc.source.status] || 'no half-set record')}${sc.source.summary ? '. ' + esc(sc.source.summary) : ''}</li></ul></details>` : '';
    return `<div class="valnote unknown" title="this job type has no half-set record"><b>Half-set separation not assessed.</b> ${esc(sc.summary || '')}${src}</div>`;
  }
  const more = (v.reasons || []).filter(r => r.text !== v.summary).map(r => `<li>${esc(r.text)}</li>`);
  // what the record tested and passed (validation.py `checks`): first, so a verified record says what it rests on
  if (Array.isArray(v.checks)) more.unshift(...v.checks.map(c => `<li>Checked: ${esc(c.text)}</li>`));
  if (Array.isArray(v.classes)) more.unshift(...v.classes.map(c => `<li>Class ${esc(c.cls)}: ${esc(VALWORD[c.status] || c.status)}. ${esc(c.summary || '')}</li>`));
  // a map job that post-processed another job's half maps (validation.inherited): the record is that job's; the map
  // jobs between say what each did to the halves (steps, this one last): every step shown with its caveat, outside the
  // folded history (validation.steps_text)
  if (v.carried_from) more.unshift(`<li>The record of ${esc(v.carried_from)}${v.carried_class ? ', class ' + esc(v.carried_class) : ''}${v.chosen_by ? ': ' + esc(v.chosen_by) : ''}${v.via ? ' (through ' + esc(v.via) + ')' : ''}</li>`);
  if (v.shared_reference_a) more.push(`<li>References shared to ${esc(v.shared_reference_a)} Å: ${esc((v.shared || []).map(x => `${x.what} (${x.limit_a} Å)`).join('; '))}</li>`);
  if (v.start && v.start.kind) more.push(`<li>Start: ${esc(String(v.start.kind).replace(/_/g, ' '))}${v.start.job ? ` (${esc(v.start.job)})` : ''}</li>`);
  if (v.lineage) more.push(`<li>Half-set lineage from job ${esc(String(v.lineage).slice(0, 3))}</li>`);
  const steps = (Array.isArray(v.steps) ? v.steps : []).filter(x => x && x.text);
  const step = steps.length ? steps.map((x, i) => `<div class="valstep">${i === steps.length - 1 ? 'This job' : (x.job ? esc(x.job) : 'Before')}: ${esc(x.text)}</div>`).join('')
    : v.step ? `<div class="valstep">This job: ${esc(v.step)}</div>` : '';
  return `<div class="valnote ${esc(v.status)}" title="the half-set history behind this FSC"><b>${valHeadline(v)}.</b> ${esc(v.summary || '')}${step}${more.length ? `<details><summary>History</summary><ul>${more.join('')}</ul></details>` : ''}</div>`;
}
// the record's headline; a carried record names the job whose record it is (validation.headline)
function valHeadline(v) {
  return VALWORD[v.status] + (v.carried_label ? ` (record of ${esc(v.carried_label)}${v.carried_class ? ', class ' + esc(v.carried_class) : ''})` : '');
}
// Checks (a job page's reading order): everything that says how far to trust the result, in one
// place and the most serious first - the half-set record (validation.py), the job's warnings, the Nyquist note, a purged
// job's note. A warning that repeats the Nyquist note is shown once. Map pages show them as the first card of the
// evidence column (card = true); every other page as one folded line under the key numbers, its summary the most
// serious check. The kinds: bad, caution, info, good.
// focused HeteroRefine's half-set check (summary reproducibility.role 'diagnostic'): the stored verdict
// (split_reproduced) decides - without one (a collapsed split, no band, symmetry registered between the halves) it reads
// 'not measured' and why, never 'N of N' from the pairs that survived. [value, caption]
// An unfocused HeteroRefine with final_classes (reproducibility.shared_to_a, no split_reproduced stored) measured its
// pairs too: those are shown with the band and what the halves shared, not as 'not measured'.
function diagnosticSplit(s) {
  const r = s.reproducibility || {}, n = Array.isArray(r.pairs) ? r.pairs.length : 0;
  const cap = 'classes reproduced by the half sets (diagnostic, not validation)';
  if (typeof s.split_reproduced !== 'boolean' && n && r.shared_to_a != null && r.mask !== 'focus') {
    const band = Array.isArray(r.band_a) && r.band_a.length === 2 ? ` over ${r.band_a[0]} - ${r.band_a[1]} Å` : '';
    return [`${r.reproduced} of ${n}`, `classes reproduced by the half sets${band} (diagnostic: both half sets were ` +
      `assigned to classes against shared references to ${r.shared_to_a} Å)`];
  }
  if (typeof s.split_reproduced !== 'boolean' || !n) return ['not measured', `${cap}: ${r.note || 'no verdict'}`];
  return [`${r.reproduced} of ${n}`, cap + (s.split_reproduced ? '' : ': the split is not reproduced')];
}
// a job's own sharpening (summary sharpened: one dict, or one per class) is not fatal and keeps its failure and
// warnings inside that key: said on the Checks card (jobdata.sharpening_warnings, the same words)
function sharpenWarns(s) {
  const sh = s && typeof s.sharpened === 'object' && s.sharpened ? s.sharpened : null;
  if (!sh) return [];
  const one = 'error' in sh || 'warnings' in sh || 'resolution_a' in sh;
  const parts = one ? [['', sh]] : Object.entries(sh).filter(([, v]) => v && typeof v === 'object').map(([k, v]) => [` of class ${k}`, v]);
  const out = [];
  for (const [who, d] of parts) {
    if (d.error) out.push(`sharpening${who} did not finish (see the run log for what was written): ${d.error}`);
    for (const w of d.warnings || []) if (typeof w === 'string') out.push(`sharpened map${who}: ${w}`);
  }
  return out;
}
const CHECK_RANK = {bad: 0, caution: 1, info: 2, good: 3};
function checkItems(j, warns) {
  const s = j.summary || {}, out = [], v = s.validation, nyq = nyquistNote(j);
  if (v && VALWORD[v.status]) out.push({k: v.status === 'compromised' ? 'bad' : v.status === 'verified' ? 'good' : 'info', t: valHeadline(v), html: validationNote(s, j.type)});   // unknown: missing evidence, never a fault
  else if (validationNote(s, j.type)) out.push({k: 'info', t: s.validation_scope?.assessed === false ? 'Half-set separation not assessed' : 'Half-set record unavailable for this job', html: validationNote(s, j.type)});
  for (const w of warns || []) {
    if (nyq && /1\.1 x Nyquist|limited by the pixel size/.test(w)) continue;      // said by the Nyquist note
    // diagnostics.NOTE: a note, not a warning (a check that could not decide: mapcheck, the tilted anisotropy clause)
    if (typeof w === 'string' && w.startsWith('note: ')) { const t = w.slice(6); out.push({k: 'info', t: t.charAt(0).toUpperCase() + t.slice(1)}); continue; }
    out.push({k: 'caution', t: w});
  }
  if (nyq) out.push({k: 'caution', t: 'Signal reaches Nyquist', html: nyq});
  return out.sort((a, b) => CHECK_RANK[a.k] - CHECK_RANK[b.k]);
}
function checksHtml(j, warns, card = false) {
  const items = checkItems(j, warns);
  if (!items.length) return '';
  const li = x => `<li class="ck ${x.k}">${x.html || `<div class="ckt">${esc(x.t)}</div>`}</li>`;
  if (card) return `<div class="vcard jchk"><h3>Checks${items.length > 1 ? ` <span class="muted">${items.length}, the most serious first</span>` : ''}</h3><ul class="cklist">${items.map(li).join('')}</ul></div>`;
  const n = {}; items.forEach(x => { n[x.k] = (n[x.k] || 0) + 1; });
  const chips = ['bad', 'caution', 'info', 'good'].filter(k => n[k]).map(k => `<span class="ckchip ${k}">${n[k]} ${{bad: 'serious', caution: n[k] > 1 ? 'warnings' : 'warning', info: 'note', good: 'passed'}[k]}</span>`).join('');
  return `<details class="jchk ${items[0].k}"><summary><span class="ckchips">${chips}</span><span class="cksum">${esc(items[0].t)}</span></summary><ul class="cklist">${items.map(li).join('')}</ul></details>`;
}
function wireChecks(root, j) {
  if (root) root.querySelectorAll('.nyqgo').forEach(b => b.onclick = e => { e.preventDefault(); const id = parseInt(j.name, 10); jobForm('Extract', {picks: id, __from: id}); });
}
function stageVolume(st, j, maps) {
  st.className = 'stage';
  const rank = p => ['_map.mrc', '_mean.mrc', 'sharpened_masked.mrc', 'sharpened.mrc', 'localres_filtered.mrc', 'map_nomask.mrc', 'mask.mrc'].findIndex(x => p.endsWith(x));
  maps.sort((a, b) => (rank(a.path) < 0 ? 9 : rank(a.path)) - (rank(b.path) < 0 ? 9 : rank(b.path)));
  const preview = j.files.find(f => /map_views\.png$/.test(f.path)) || j.files.find(f => /postprocess\.png$/.test(f.path));
  // beside the map (3 : 1): the numbers, FSC and angular distribution, so the viewer is not the whole width
  const fig = re => j.files.find(f => /\.png$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path) && re.test(f.path.split('/').pop().replace(/^j\d+_/, '')));
  const gif = re => j.files.find(f => /\.gif$/.test(f.path) && re.test(f.path.split('/').pop().replace(/^j\d+_/, '')));
  // (Modes3D: the same movie as MP4 beside the GIF, for slides - modes.write_mp4; a link in the card's title)
  const withMp4 = g => { if (!g) return g; const m = g.path.replace(/\.gif$/, '.mp4'); const f = j.files.find(x => x.path === m); return f ? Object.assign({}, g, {mp4: f}) : g; };
  const figs = [['Fourier shell correlation', fig(/^fsc\.png$/)], ['Angular distribution', fig(/^(views|angdist)\.png$/) || fig(/^views_classes\.png$/)],
    ['Mode 1, from −2 to +2 sd', withMp4(gif(/^mode1(_\w+)?\.gif$/))]].filter(([, f]) => f);
  // MaskCreate's mask.png (sections and segments, six pictures with titles) goes to Results at the page's width: in
  // the side column its titles ran into each other
  if (j.type === 'DensityModify') {                // its FSC has no fsc.png: drawn from fsc.json, then its own figure
    const fj = j.files.find(x => /^j\d+_fsc\.json$/.test(x.path.split('/').pop()));
    if (fj) figs.unshift(['FSC before and after', Object.assign({json: true}, fj)]);
    const dfig = fig(/^denmod\.png$/);
    if (dfig) figs.push(['Gain per shell and sections', Object.assign({img: true}, dfig)]);   // too many panels to redraw at this width
  }
  if (!figs.some(([n]) => /FSC|Fourier shell/.test(n))) {     // a job with fsc.json but no fsc.png (Sharpen): drawn from it
    const fj = j.files.find(x => /^j\d+_fsc\.json$/.test(x.path.split('/').pop()) && /\/data\//.test(x.path));
    if (fj) figs.unshift(['Fourier shell correlation', Object.assign({json: true}, fj)]);
  }
  const gj = j.files.find(x => /^j\d+_guinier\.json$/.test(x.path.split('/').pop()));
  if (gj) figs.splice(figs.findIndex(([n]) => /FSC|Fourier shell/.test(n)) + 1, 0, ['Guinier plot: how the map was sharpened', Object.assign({guinier: true}, gj)]);
  const hs = (j.summary || {}).helical;            // a helical refinement: the screw it refined, first beside the map
  if (hs && typeof hs === 'object' && typeof hs.rise_a === 'number') figs.unshift(['Helical symmetry', {path: '', helical: hs}]);
  // directly below the FSC card: the directional FSC (cFAR, sphericity) when the job wrote one
  const dj = j.files.find(x => /^j\d+_fsc_directional\.json$/.test(x.path.split('/').pop()));
  if (dj) figs.splice(figs.findIndex(([n]) => /FSC|Fourier shell/.test(n)) + 1, 0, ['Directional FSC (cFAR)', Object.assign({cfar: true}, dj)]);
  const rows = besideStrip({rows: volStats(j.summary || {}, j), times: []}, j).rows;
  const side = rows.length || figs.length;
  // beside the map (the FSC under a 12-row Numbers card started below a 1440 x 900 window): the helical screw, the FSC with the cFAR card below it, then the numbers; the other figures
  // (Guinier, angular distribution, a mode's movie) in cards under the map, which left the space below the views empty
  const fscAt = figs.findIndex(([n]) => /^(Fourier shell|FSC before)/.test(n));
  // the angular distribution beside them too: with the FSC, the first thing to judge a 3D job by (preferred orientation)
  const lead = i => (fscAt >= 0 && (i === fscAt || (figs[i][1].cfar && i === fscAt + 1))) || !!figs[i][1].helical || figs[i][0] === 'Angular distribution';
  const figCard = i => `<div class="vcard"><h3>${esc(figs[i][0])}${figs[i][1].mp4 ? ` · ${dlink(figs[i][1].mp4.path, 'MP4')}` : ''}</h3><div class="vplot" id="vside${i}"></div></div>`;
  // the page's Checks (showJob's line) as the evidence column's first card
  const checks = checksHtml(j, j._warns || (j.summary || {}).warnings || [], true);
  if (checks && $('#jchecks')) $('#jchecks').innerHTML = '';
  // the map itself first (the viewer opens at once), then its projections, central sections and Fourier sections
  j._heroFigs = figs.map(([, f]) => f.path).filter(Boolean);
  const evidence = checks || figs.some((f, i) => lead(i));
  const details = (rows.length ? `<div class="vcard vnums"><h3>Numbers</h3><table class="vst">${rows.map(([k, v, t]) => `<tr${t ? ` title="${esc(t)}"` : ''}><td>${esc(k)}</td><td>${v}</td></tr>`).join('')}</table></div>` : '')
    + figs.map((f, i) => lead(i) ? '' : figCard(i)).join('');
  st.innerHTML = `<div class="${side || checks ? 'vgrid' : ''}${evidence ? '' : ' noside'}"><div class="vmain"><div id="v3host" class="v3host"></div>
    <div class="vstrip"><div class="vrow" id="mviews" aria-busy="true">${Array.from({length: 9}, () => '<figure><div class="tile skel"></div></figure>').join('')}</div>
      <div class="fnote muted" id="mvname"></div></div></div>
    ${evidence ? `<aside class="vside" aria-label="how far to trust the map">${checks}${figs.map((f, i) => lead(i) ? figCard(i) : '').join('')}</aside>` : ''}
    ${details ? `<div class="vmore" aria-label="details">${details}</div>` : ''}</div>`;
  wireChecks(st, j);
  stillVolume($('#v3host'), j, maps, () => loadStrip());
  figs.forEach(async ([, f], i) => {
    const box = $('#vside' + i), js = f.path.replace(/\.png$/, '.plot.json');
    // (a card that cannot be drawn says why: the job's file, or the page's chart descriptions, web/charts.json)
    const cannot = (what, e) => { box.innerHTML = `<span class="muted">${esc(what)} could not be drawn${e && e.message ? ': ' + esc(e.message) : ''}</span>`; };
    if (f.cfar) { try { await sideCFAR(box, f); } catch (e) { cannot('The directional FSC', e); } return; }
    if (f.guinier) { try { await sideGuinier(box, f, j.summary || {}); } catch (e) { cannot('The Guinier plot', e); } return; }
    if (f.helical) { sideHelical(box, f.helical); return; }
    const data = f.json ? f : /fsc\.png$/.test(f.path) && j.files.find(x => /^j\d+_fsc\.json$/.test(x.path.split('/').pop()) && /\/data\//.test(x.path));
    if (data) { try { await sideFSC(box, data, j); return; } catch (e) { if (f.json) { cannot('The FSC', e); return; } } }   // (a file of curves only: no picture to show instead)
    if (interactive && !f.img && /\.png$/.test(f.path) && j.files.some(x => x.path === js)) {
      try { const spec = await (await fetch(file(js))).json(); box.innerHTML = ''; if (CelerisPlots.lacksMarks(spec, js)) throw new Error('picture');
      if (angDist(box, await angSpec(spec, j, f), j, f, {columns: 2})) return;     // the angular distribution: the page's own map (colour map, scale, bins, Save figure)
      // a card under the map is as wide as the map's column: its height capped (a full-width angular distribution
      // was 680 px tall at 1920 x 1080, the side column ending 350 px above it)
      const under = !!box.closest('.vmore'), maxHeight = under ? Math.round(Math.max(320, Math.min(520, 0.48 * innerHeight))) : undefined;
      await CelerisPlots.render(box, spec, THEME(), {minFont: 10, noTitles: true, minWidth: 200, maxHeight}); return; } catch (e) {}
    }
    box.innerHTML = `<img src="${file(f.path)}" alt="${esc(f.path.split('/').pop())}">`;
    if (!f.img && /\.png$/.test(f.path)) { const old = await angSpec(null, j, f); if (old && box.isConnected) angDist(box, old, j, f, {columns: 2}); }
  });
  // the strip shows map.mrc (in the mask) or map_nomask.mrc (not masked) as the map views' switch says, when the job
  // wrote both (mvStripPair); else maps[0] alone
  const pair = mvStripPair(j, maps[0]);
  const stripPath = () => pair ? (mvMasked() ? pair.masked : pair.plain) : maps[0].path;
  const stripSwitch = () => pair ? mvSwitch('strip') : '';
  let stripSeq = 0;                     // (only the last request draws: quick clicks never leave the earlier choice)
  const loadStrip = () => { const my = ++stripSeq; return api(mapViewsUrl(stripPath(), v3frame())).then(d => {
    if (my !== stripSeq || !st.isConnected || !$('#mviews')) return;
    $('#mviews').removeAttribute('aria-busy');
    $('#mviews').innerHTML = [...d.views, ...(d.fourier || [])].map(v => `<figure><div class="tile ${/Fourier/.test(v.label) ? 'four' : ''}"><img data-cm src="${v.src}" alt="${esc(v.label)}"></div><figcaption>${esc(v.label.replace('Fourier section', 'Fourier'))}</figcaption></figure>`).join('');
    recolor($('#mviews'));
    $('#mvname').innerHTML = `${pair ? `<span class="mapviews-tools">${cmapPicker()}${stripSwitch()}</span>` : cmapPicker()} <span title="${esc(d.name)}">${esc(mapRole(d.name).replace(/^./, c => c.toUpperCase()))}</span> · box ${d.box[0]} at ${d.apix.toFixed(2)} Å/px · ${CelerisViewFrame.extent(d)}.` + (d.fourier ? ` <b>Fourier sections</b> (log amplitudes, edge = Nyquist ${d.nyquist_a} Å): even, round discs mean detail in every direction; streaks, a missing wedge or a squashed disc mean preferred views.` : '');
    $('#mvname').querySelectorAll('.mapviews-switch button').forEach(b => b.onclick = () => mvSet(b.dataset.mv === '1'));
  }).catch(() => {
    if (my !== stripSeq || !st.isConnected) return;
    // the job's map views figure instead (the one the switch chooses: mvShown; #mvfallback follows the switch)
    if ($('#mviews') && preview) $('#mviews').outerHTML = `<img class="fallback" id="mvfallback" src="${file(mvShown(j, preview).path)}" alt="map preview">`;
    else if ($('#mviews')) $('#mviews').closest('.vstrip').hidden = true;     // no views: no tiles left shimmering
  }); };
  loadStrip();
  mvWatch(st, (pair || (preview && mvPartner(j, preview))) && (() => {
    if (current !== j.name) return;
    if ($('#mvfallback')) $('#mvfallback').src = file(mvShown(j, preview).path);
    else if (pair && $('#mviews')) { $('#mviews').setAttribute('aria-busy', 'true'); loadStrip(); }
  }));
}
// the 3D viewer's payload (gallery.volume_payload, seconds for a big map the first time): asked for when the map is
// opened (or the pointer comes over its picture), kept for the session as blob: URLs the viewer loads
const volumeSrc = (path, size, dust, sm, lr, mk, fr = v3frame(), side = 0) => withProject(`/api/project/volume?path=${encodeURIComponent(path)}&size=${size}&dust=${dust ? 1 : 0}&smooth=${sm}${lr ? '&color=' + encodeURIComponent(lr.path) : ''}${mk ? '&mask=' + encodeURIComponent(mk.path) : ''}&frame=${fr}${side > 0 ? '&side=' + side : ''}`);
const volCache = new Map(), volDone = new Set();   // volKey(volume URL) -> Promise of a blob: URL; the keys of the ones that came
// One remembered choice for every map view. Tight and unknown-size maps can have different extents per image.
const v3frame = CelerisViewFrame.read;
const frameOptions = () => CelerisViewFrame.choices.map(([v, l, t]) =>
  `<option value="${v}" title="${esc(t)}" ${v === v3frame() ? 'selected' : ''}>${l}</option>`).join('');
const frameMenu = id => `<label class="map-frame">Frame <select id="${id}">${frameOptions()}</select></label>`;
const mapViewsUrl = (path, frame) => '/api/project/mapviews?path=' + encodeURIComponent(path) + '&frame=' + frame;
// the viewer's corner: the box and the cube shown (Å), the rule, the pixel size shown vs the file's - so a crop never reads as a cut box
function frameText(h) {
  const f = (h && h.frame) || {}, A = x => `${Math.round(x)} Å`;
  if (!h || !f.box_a) return '';
  const whole = f.shown_a >= f.box_a - 0.5;
  const rule = {particle: 'particle size', tight: 'tight', box: 'whole box'}[f.rule] || f.rule || '';
  const why = f.asked === 'particle' && f.rule !== 'particle' ? (f.note || '') : f.source ? `from ${f.source}${f.diameter_a ? ` (${Math.round(f.diameter_a)} Å)` : ''}` : '';
  const px = !h.apix_file ? '' : Math.abs(h.apix - h.apix_file) < 5e-3 ? `shown at the file's ${h.apix_file.toFixed(3)} Å/px`
    : `${h.apix.toFixed(2)} Å/px shown · file ${h.apix_file.toFixed(3)} Å/px`;
  const beyond = f.beyond_a ? `<br><span class="warn">density reaches ${A(f.beyond_a)}: Frame › whole box</span>` : '';
  return `<span title="${esc(why || rule)}">box ${A(f.box_a)} · ${whole ? 'showing all of it' : 'showing ' + A(f.shown_a)}${rule && !(whole && f.rule === 'box') ? ', ' + rule : ''}</span>${px ? `<br><span class="muted">${px}</span>` : ''}${beyond}`;
}
const v3detail = () => { try { const v = localStorage.getItem('celeris-v3-detail'); return ['96', '160', '256', '384'].includes(v) ? v : '256'; } catch (e) { return '256'; } };
// A kept payload is the map as its job stood when it was asked for: its key carries the `updated` of every job a path
// of the address lies in (jobs/NNN_..., data/NNN/). A job run on (resumed after a stop or a failure, started again
// in its folder) writes other maps at the same paths, and its view showed the map of before - beside the new
// numbers - until the page was loaded again.
function volKey(url) {
  let s = url; try { s = decodeURIComponent(url); } catch (e) { /* as it is */ }
  const ids = new Set();
  for (const m of s.matchAll(/(?:jobs\/(\d+)_|data\/(\d+)\/)/g)) ids.add(+(m[1] || m[2]));
  return url + '|' + [...ids].sort((a, b) => a - b).map(i => i + ':' + ((jobs.find(x => +x.id === i) || {}).updated || '')).join(',');
}
function volumeBlob(url) {
  const key = volKey(url);
  if (!volCache.has(key)) {
    const p = fetch(url).then(async r => { if (!r.ok) throw new Error((await r.text()) || r.statusText); const u = URL.createObjectURL(await r.blob()); volDone.add(key); return u; });
    p.catch(() => { volCache.delete(key); volDone.delete(key); });
    volCache.set(key, p);
    while (volCache.size > 6) {             // the oldest out (a few maps of 16 - 50 MB each)
      const [k, old] = volCache.entries().next().value;
      volCache.delete(k); volDone.delete(k); old.then(u => URL.revokeObjectURL(u)).catch(() => {});
    }
  }
  return volCache.get(key);
}
// the map as a still picture (its snapshot, the input cards' picture) with Open 3D view: the page does not wait for
// the 3D payload, and the cards beside it come at once
function stillVolume(host, j, maps, onFrame) {
  const id = (jobs.find(x => x.name === j.name) || {}).id, path = maps[0].path;
  const src = volumeSrc(path, v3detail(), true, -1, null, null);     // what openViewer asks for first (no colours: asked once wanted)
  host.innerHTML = `<div class="still-frame">${frameMenu('stillframe')}<span class="muted" aria-live="polite"></span></div>
    <div class="v3still" title="open the map in the 3D viewer">
    ${id != null ? `<img class="skel skimg" alt="the ${j.type === 'MaskCreate' ? 'mask' : 'map'}'s surface from the front and tilted">` : ''}
    <button class="go" id="v3open">Open 3D view</button>
    <span class="muted" title="${esc(maps.map(m => basename(m.path)).join(', '))}">The ${esc(mapRole(path))}${maps.length > 1 ? ` and ${maps.length - 1} more` : ''} · rotate it, set the threshold, cut it open</span></div>`;
  const el = host.querySelector('.v3still'), img = el.querySelector('img');
  host.querySelector('#stillframe').onchange = e => {
    CelerisViewFrame.save(e.target.value);
    stillVolume(host, j, maps, onFrame);
    onFrame();
  };
  if (img) {
    const url = j.type === 'MaskCreate' ? maskSnapUrl(String(id)) : snapUrl(String(id));
    fetch(url + '&px=320').then(async r => {
      if (!r.ok) throw Error(r.statusText);
      const blob = await r.blob();
      if (!el.isConnected) return;
      const extent = CelerisViewFrame.extent({shown_a: +r.headers.get('X-Celeris-Shown-A'), box_a: +r.headers.get('X-Celeris-Box-A')});
      img.onload = () => {
        URL.revokeObjectURL(img.src);
        img.classList.remove('skel', 'skimg');
        if (el.isConnected) host.querySelector('.still-frame .muted').textContent = extent;
      };
      img.onerror = () => { URL.revokeObjectURL(img.src); img.remove(); };
      img.src = URL.createObjectURL(blob);
    }).catch(() => img.remove());
  }
  el.addEventListener('pointerenter', () => volumeBlob(src).catch(() => {}), {once: true});
  // the 3D view takes the picture's place; its Back (button, Esc, the browser's Back) puts the picture back
  const open = () => openViewer(host, j, maps, {onFrame, back: () => { if (host.isConnected) stillVolume(host, j, maps, onFrame); }, backLabel: 'Back to the picture'});
  el.onclick = open;          // (the picture opens it on a click; for the keyboard Open 3D view inside it is the control)
}
// a map's local-resolution map / mask: the same job's, of the same class (classNN_ files of a multi-class job)
const classOf = p => (basename(p).match(/class\d+/) || [''])[0];
const jobDir = p => String(p || '').replace(/\\/g, '/').split('/').slice(0, 2).join('/');
const companion = (j, path, re) => (j.files || []).find(f => re.test(basename(f.path)) && jobDir(f.path) === jobDir(path) && classOf(f.path) === classOf(path));
const localresOf = (j, path) => companion(j, path, /localres\.mrc$/);
const maskOf = (j, path) => companion(j, path, /(^|_)mask\.mrc$/);
// opts.compare: open in that comparison mode ('all', 'tiles', 'morph', 'diff'; several maps). opts.frames: the maps are
// a motion's frames (morphview.js): loaded once together (volume.js loadFrames), the Map menu picks the frame shown, the
// page crossfades them (viewer.setFrame); returns when they are loaded (viewer.frames null: they could not be, frame 1 shown)
// a label of the 3D view filled in when it is on the page (a missing one is said in the console, not thrown)
const v3put = (sel, html) => { const e = $(sel); if (e) e.innerHTML = html; else console.warn('3D view: ' + sel + ' is not on the page'); return e; };
// The way out of a 3D view opened from a page (opts.back: the map's picture on a job page, a class gallery, a running
// job's progress, Results): the button over the map, Escape (not while typing in a field), and the browser's Back - the
// view pushes a history entry of its own (same address, state {v3}), so Back pops it and the page comes back as it was
// instead of leaving the job. A view taken off the page some other way (another job opened) forgets its listeners at
// the next key or Back; its entry then holds the address of the page it was on, one Back step.
// The solvent mask's look in the 3D view (viewer.setMaskStyle): style, colour, level in the mask's own units and
// strength, shown under "Show the mask" while it is ticked; remembered in this browser (localStorage celeris-v3-mask-*)
// and applied whenever a view opens. The mask editor's view (maskedit.js) keeps the plain shell at 0.5: its mask is what
// is being made. Parsing and the enclosed volume: v3geom.js maskStyle / maskVolume (node-tested)
const V3MASK_CHIPS = [['#ffc759', 'Orange (default)'], ['#5fd4ff', 'Cyan'], ['#ff6fd8', 'Magenta'], ['#7ee081', 'Green'], ['#ffffff', 'White'], ['#ff5a4f', 'Red']];
const v3MaskPref = () => {
  const o = {};
  for (const k of ['level', 'color', 'style', 'opacity']) { try { const v = localStorage.getItem('celeris-v3-mask-' + k); if (v != null) o[k] = v; } catch (e) {} }
  const G = window.CelerisV3Geom;
  return G && G.maskStyle ? G.maskStyle(o) : o;
};
function v3MaskRow() {
  return `<div class="v3mkx" id="v3mkx" hidden>
    <div class="v3mkr"><label for="v3mks">Style</label><select id="v3mks" title="Shell: see-through, stronger where the mask turns away from you. Outline: only the mask's silhouette, the map fully visible. Surface: a surface of one opacity">
      <option value="shell">Shell</option><option value="outline">Outline</option><option value="surface">Surface</option></select></div>
    <div class="v3mkr"><label for="v3mkc">Colour</label><span class="v3mkcs"><input type="color" id="v3mkc" title="the mask's colour (also its line in a section)">
      ${V3MASK_CHIPS.map(([c, t]) => `<button type="button" data-mkc="${c}" title="${t}" aria-label="${t}" style="--mc:${c}"></button>`).join('')}</span></div>
    <div class="v3mkr"><label for="v3mkl" title="the mask's value at its drawn surface (0 - 1; 0.5 by default: half way through a soft edge)">Level</label><input type="range" id="v3mkl" min="1" max="99" step="1" title="the mask's value at its drawn surface: lower draws it further out in its soft edge, higher further in">
      <input type="number" id="v3mkn" min="0.01" max="0.99" step="0.01" aria-label="mask level" title="the mask's value at its drawn surface (0.01 - 0.99)"></div>
    <div class="muted v3mkv" id="v3mkv"></div>
    <div class="v3mkr"><label for="v3mko" title="how strongly the shell, surface or outline is drawn (50 %: the shell as it always was)">Opacity</label><input type="range" id="v3mko" min="0" max="100" step="5" title="how strongly the shell, surface or outline is drawn"><output id="v3mkov"></output></div>
  </div>`;
}
function v3MaskControls(viewer, headOf) {
  const G = window.CelerisV3Geom, el = s => document.querySelector(s);
  const keep = (k, v) => { try { localStorage.setItem('celeris-v3-mask-' + k, String(v)); } catch (e) {} };
  let hist = null, histOf = null, range = {lo: 0.01, hi: 0.99, min: 0, max: 1, hard: false};
  // a newly loaded mask: its histogram and the levels it can show (v3geom.maskRange); a level outside them (a remembered
  // 0.95 on a mask whose top is 0.80 drew nothing) is fitted for this mask - applied, not remembered
  const fit = () => {
    const m = viewer.maskData, hd = headOf();
    if (!m || !hd || !hd.mask || !G || !G.maskRange || histOf === m) return;
    hist = G.histogram(m); histOf = m; range = G.maskRange(hist);
    el('#v3mkl').min = Math.round(range.lo * 100); el('#v3mkl').max = Math.round(range.hi * 100);
    const lv = viewer.maskStyle.level, to = G.maskFitLevel(lv, range);
    if (to !== lv) viewer.setMaskStyle({level: to});
  };
  const vol = () => {
    const m = viewer.maskData, hd = headOf(), out = el('#v3mkv');
    if (!out) return;
    if (!m || !hd || !hd.mask || !hist || histOf !== m || !G.maskVolume) { out.textContent = ''; return; }
    const ms = viewer.maskStyle, a3 = G.maskVolume(hist, ms.level, hd.apix), cube = hd.crop < hd.box;
    const v = a3 >= 1e6 ? (a3 / 1e6).toPrecision(3) + ' M Å³' : Math.round(a3).toLocaleString() + ' Å³';
    const vals = `${range.min.toFixed(2)} - ${range.max.toFixed(2)}`;
    out.textContent = `encloses ${v}${cube ? ' of the shown cube' : ''} · ` + (range.hard ? `a hard-edged mask (values ${vals}): the same volume at any level` : `values ${vals}`);
    out.title = 'the volume inside the mask at this level, counted on the shown (' + hd.shape[0] + ' px) grid at ' + hd.apix.toFixed(2) + ' Å/px' +
      (range.hard ? '; a mask of two values encloses the same voxels at every level (the level only moves its drawn surface within a voxel)' : '');
  };
  const show = () => {
    fit();
    const ms = viewer.maskStyle;
    el('#v3mks').value = ms.style; el('#v3mkc').value = ms.color;
    el('#v3mkl').value = Math.round(ms.level * 100); el('#v3mkn').value = ms.level.toFixed(2);
    el('#v3mkn').min = range.lo; el('#v3mkn').max = range.hi;
    el('#v3mko').value = Math.round(ms.opacity * 100); el('#v3mkov').textContent = Math.round(ms.opacity * 100) + ' %';
    document.querySelectorAll('[data-mkc]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mkc === ms.color ? 'true' : 'false'));
    vol();
  };
  const set = o => { const ms = viewer.setMaskStyle(o); for (const k of Object.keys(o)) keep(k, ms[k]); show(); };
  viewer.setMaskStyle(v3MaskPref());
  el('#v3mks').onchange = e => set({style: e.target.value});
  el('#v3mkc').oninput = e => set({color: e.target.value});
  document.querySelectorAll('[data-mkc]').forEach(b => b.onclick = () => set({color: b.dataset.mkc}));
  el('#v3mkl').oninput = e => set({level: +e.target.value / 100});
  el('#v3mkn').onchange = e => {                      // (0 is a number: clamped to the lowest level, not the default)
    const x = parseFloat(e.target.value);
    if (!Number.isFinite(x)) { show(); return; }
    set({level: Math.min(range.hi, Math.max(range.lo, x))});
  };
  el('#v3mko').oninput = e => set({opacity: +e.target.value / 100});
  show();
  return {loaded: show};
}
let v3Seq = 0;
function v3Back(back, btn) {
  const id = ++v3Seq;
  let done = false;
  const gone = () => !btn.isConnected;
  const off = () => { document.removeEventListener('keydown', onKey); window.removeEventListener('popstate', onPop); };
  const leave = fromPop => {
    if (done) return; done = true; off();
    if (!fromPop && history.state && history.state.v3 === id) history.back();   // (its popstate finds the listener gone)
    const mx = btn.closest('.v3maximized') && btn.parentNode.querySelector('.v3maximize');
    if (mx) mx.click();                            // a maximized view restored first (v3tools.js forgets its root)
    if (viewer && !gone()) { viewer.dispose(); viewer = null; }
    back();
  };
  const onKey = e => {
    if (gone()) { off(); return; }
    if (e.key === 'Escape' && !e.defaultPrevented && !/INPUT|SELECT|TEXTAREA/.test((e.target || {}).tagName || '')) leave(false);
  };
  const onPop = e => { if (gone()) { off(); return; } if (!(e.state && e.state.v3 === id)) leave(true); };
  try { history.pushState(Object.assign({}, history.state || {}, {v3: id}), '', location.href); } catch (e) {}
  btn.onclick = () => leave(false);
  document.addEventListener('keydown', onKey); window.addEventListener('popstate', onPop);
}
// the viewer's height by hand: a grip on the 3D view's bottom edge (drag, or the arrow keys when it has focus); the
// panel follows; remembered per kind of view (a classification's, any other map's) in localStorage
// celeris-v3-height-<kind>; double-click: the page's own height again. The height is --v3-user-h with class v3sized
// (project.html), which outranks the look panel's workspace height (v3tools.js) but not Maximize
function v3Grip(root, kind) {
  const cv = root && root.querySelector('canvas');
  if (!cv) return;
  // the hint under the map names its keys too (volume.js: arrows turn, Shift + arrows move, + / - zoom, 0 resets)
  const hint = cv.parentNode.querySelector(':scope > .hint');
  if (hint && !hint.id) { hint.id = 'v3hint'; cv.setAttribute('aria-describedby', 'v3hint');
    hint.insertAdjacentHTML('beforeend', ' · keys: arrows, + / −, 0<span class="sr-only"> (when the map has focus: arrows turn it, Shift + arrows move it, plus and minus zoom, 0 resets)</span>'); }
  const key = 'celeris-v3-height-' + kind;
  const clamp = h => Math.round(Math.max(240, Math.min(4000, h)));
  const set = h => {                      // (project.html .v3.v3sized: above the look panel's workspace height)
    if (h) { root.style.setProperty('--v3-user-h', clamp(h) + 'px'); root.classList.add('v3sized'); }
    else { root.style.removeProperty('--v3-user-h'); root.classList.remove('v3sized'); }
  };
  const viewH = () => Math.round(cv.parentNode.getBoundingClientRect().height || cv.clientHeight);
  const save = h => { try { h ? localStorage.setItem(key, String(clamp(h))) : localStorage.removeItem(key); } catch (e) {} };
  let saved = 0;
  try { saved = +(localStorage.getItem(key) || 0); } catch (e) {}
  if (saved >= 240) set(saved);
  const g = document.createElement('div');
  g.className = 'v3grip'; g.tabIndex = 0;
  g.setAttribute('role', 'separator'); g.setAttribute('aria-orientation', 'horizontal');
  g.setAttribute('aria-label', 'height of the 3D view');
  g.title = 'drag to make the 3D view taller or shorter (arrow keys too); double-click: the default height';
  g.setAttribute('aria-valuemin', '240'); g.setAttribute('aria-valuemax', '4000');
  const valueNow = () => g.setAttribute('aria-valuenow', String(viewH()));    // (a separator one can move: its value)
  cv.parentNode.appendChild(g);
  requestAnimationFrame(valueNow);
  g.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    g.setPointerCapture(e.pointerId);
    const y0 = e.clientY, h0 = viewH();
    g.classList.add('on');
    const move = ev => set(h0 + ev.clientY - y0);
    const up = () => {
      g.removeEventListener('pointermove', move); g.removeEventListener('pointerup', up); g.removeEventListener('pointercancel', up);
      g.classList.remove('on'); save(viewH()); valueNow();
    };
    g.addEventListener('pointermove', move); g.addEventListener('pointerup', up); g.addEventListener('pointercancel', up);
  });
  g.addEventListener('dblclick', () => { set(0); save(0); requestAnimationFrame(valueNow); });
  g.addEventListener('keydown', e => {
    const d = e.key === 'ArrowDown' ? 40 : e.key === 'ArrowUp' ? -40 : 0;
    if (!d) return;
    e.preventDefault();
    set(viewH() + d * (e.shiftKey ? 4 : 1)); save(viewH()); valueNow();
  });
}
async function openViewer(st, j, maps, opts = null) {
  const localres = maps.some(m => localresOf(j, m.path)), masks = maps.some(m => maskOf(j, m.path));
  const frames = !!(opts && opts.frames) && maps.length > 1;
  const multi = maps.length > 1 && !frames;
  const classes = ((j.summary || {}).class_table || []).length > 1;     // a classification: the window's height, scrolled to it (project.html .v3.classes)
  // the panel beside the map holds what the map shows, science first: how several maps are shown, the
  // map, its threshold, dust / smoothing, cut, mask, local resolution, view along, load size and frame, tools, Save image.
  // How the view is rendered (looks, colours, lighting, depth, quality) is v3tools.js's drawer beside the
  // view, behind its Rendering button.
  st.innerHTML = `<div class="v3${classes ? ' classes' : ''}"><div style="position:relative"><canvas id="v3c" aria-label="3D map"></canvas><div class="hint">drag to rotate · shift-drag to move · wheel to zoom · double-click to reset</div><div class="v3tl" id="v3tl"></div><div class="v3frl" id="v3fl" aria-live="polite"></div><button type="button" class="v3smooth" id="v3smc" hidden></button>${opts && opts.back
      ? `<div class="v3lead"><button type="button" class="v3back" id="v3back" title="leave the 3D view (Esc, or the browser's Back)">← ${esc(opts.backLabel || 'Back')}</button></div>` : ''}</div>
    <div class="ctl">
      ${multi ? `<div class="v3cmp" data-fit><label id="v3cmpl">Show the ${maps.length} maps</label><span class="seg v3cmpseg" role="radiogroup" aria-labelledby="v3cmpl">${[['one', 'One', 'one map at a time, with every option of the viewer'],
          ['all', 'Together', 'all maps at once, each in its colour (where they overlap, the one most above its level shows); ← / → one at a time'],
          ['tiles', 'Side by side', 'each map in a tile of its own, all turned together'], ['morph', 'Morph', 'one map turning into another (or through all of them in order)'],
          ['diff', 'Difference', 'where map A has more density than map B and where less, after scaling B to A']].map(([k, l, t]) =>
          `<button type="button" role="radio" data-cmp="${k}" title="${t}">${l}</button>`).join('')}</span>
        <div id="v3cmpx" class="v3cmpx"></div></div>` : ''}
      <div class="v3one"><label for="v3m">Map</label><select id="v3m">${maps.map(m => `<option value="${esc(m.path)}">${esc(basename(m.path))}</option>`).join('')}</select></div>
      <div class="v3one"><label for="v3l">Threshold <span id="v3lv" class="lvl"></span></label><input type="range" id="v3l" min="0" max="1000" value="500">
        <div class="row" id="v3p" style="margin-top:6px"></div><div id="v3hist"></div></div>
      <div class="v3one"><label class="tog" style="margin:0" title="small isolated pieces at the clean level (noise) are left out"><input type="checkbox" id="v3d" checked> Hide dust</label>
        <label class="tog" style="margin:6px 0 0" title="a Gaussian of one displayed voxel, for the view only: on by default for rough (sharpened) maps"><input type="checkbox" id="v3g"> Smooth <span class="muted" id="v3gs"></span></label>
        <div class="muted" id="v3dn" style="font-size:11.5px;margin-top:4px" hidden>below the clean level dust stays hidden: untick Hide dust to see everything at this level</div></div>
      <div><label for="v3cut">Cut</label><select id="v3cut" title="cut the map open at a plane across the view, or show only that plane (grey density; blue: the surface at the threshold${masks ? ', the mask in its colour' : ''})">
        <option value="surface">whole map</option><option value="cut">cut open</option><option value="section">section</option></select>
        <input type="range" id="v3k" min="-1000" max="1000" value="0" aria-label="depth of the cut" title="depth of the plane: left = back, right = front" style="margin-top:6px" hidden></div>
      ${masks ? `<div class="v3one"><label class="tog" style="margin:0" title="the refinement's solvent mask over the map: a see-through shell, its outline or a surface"><input type="checkbox" id="v3mk"> Show the mask</label>${v3MaskRow()}</div>` : ''}
      ${localres ? `<div class="v3one"><label class="tog" style="margin:0"><input type="checkbox" id="v3c2"> Colour by local resolution</label>
        <div id="v3r" style="display:none;margin-top:6px">
          <div class="ramp" id="v3ramp"></div>
          <div class="row muted" style="justify-content:space-between;font-size:11.5px;margin-top:3px"><span id="v3r0"></span><span id="v3rm"></span><span id="v3r1"></span></div>
          <div class="crange"><span class="muted">finest</span><input type="range" id="v3ca" min="0" max="1000"><span id="v3cav"></span>
            <span class="muted">coarsest</span><input type="range" id="v3cb" min="0" max="1000"><span id="v3cbv"></span></div>
          <div class="row" style="margin-top:6px"><select id="v3cm" aria-label="colour map"><option value="rdylbu">RdYlBu (blue = better)</option><option value="turbo">Turbo</option></select></div>
          <div class="muted" style="font-size:11.5px;margin-top:4px">from the values on the surface; outside the range the colour is clipped</div>
        </div></div>` : ''}
      <div><label>View along</label><div class="row"><button data-ax="z">z</button><button data-ax="y">y</button><button data-ax="x">x</button></div></div>
      <div class="v3qf">
      <div><label for="v3q">Load size</label><select id="v3q" title="voxels across the particle's cube (the map is cropped to the particle first, so most maps are shown at their full pixel size); smaller loads and turns faster; full is slower on large maps. Remembered; a big map not loaded before shows a coarse preview first">
        ${[['96', 'quick (96)'], ['160', 'fast (160)'], ['256', 'standard (256)'], ['384', 'full (384)']].map(([v, l]) => `<option value="${v}" ${v === v3detail() ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
      <div><label for="v3fr">Frame</label><select id="v3fr" title="How much of the box to show for maps">${frameOptions()}</select></div>
      </div>
      <div class="muted" id="v3i" style="font-size:12px"></div>
      <div id="v3tools" class="v3tools"></div>
      <div class="row" style="flex-wrap:nowrap"><button id="v3s" title="a PNG of this view in this style, at twice the screen's pixels">Save image</button>
        <select id="v3sb" aria-label="background of the saved image" title="background of the saved image"><option value="shown">as shown</option><option value="white">white</option><option value="transparent">transparent</option></select></div>
      <label class="tog" style="margin:0" title="the colour scale (bar, values, unit) of a numeric colouring - local resolution, a model's scores - in the saved picture, in a free corner or a band below it; none for one colour or a colouring by chain"><input type="checkbox" class="v3scale-on" checked> Include colour scale</label>
    </div></div>`;
  v3Grip(st.querySelector('.v3'), classes ? 'classes' : 'map');
  // the viewer in the window: a classification's fills it (scrolled to its top); any other is scrolled only as far as its
  // bottom edge needs - the side panel's last rows and its Save image (it opened partly below the window at 1440 x 900)
  requestAnimationFrame(() => {
    const m = $('#main'), v = st.querySelector('.v3');
    if (!m || !v || !st.isConnected) return;
    const mr = m.getBoundingClientRect(), r = v.getBoundingClientRect();
    if (classes) m.scrollTop += st.getBoundingClientRect().top - mr.top - 8;
    else if (r.bottom > mr.bottom) m.scrollTop += Math.max(0, Math.min(r.bottom - mr.bottom + 8, r.top - mr.top - 8));
  });
  try { viewer = CelerisVolume.create($('#v3c'), {bg: '#000000', surfaceContext: opts?.inspectorModel ? 'model' : 'map'}); }
  catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  // the local resolution colours are asked for once they are wanted (Colour by local resolution, a look that colours by
  // it): not with every map - two more files of the map's size read and sent for a colouring off by default
  // lrOn: the colouring last asked for (a reload with the colours applies that, not the state when it was asked)
  let lrWanted = false, lrOn = false, setColorRaw = null;
  { const setColor0 = setColorRaw = viewer.setColor.bind(viewer);
    viewer.setColor = on => {
      lrOn = !!on;
      const lrPath = on && !lrWanted && $('#v3m') && localresOf(j, $('#v3m').value);
      if (lrPath) {
        lrWanted = true;
        // (a map shown without them: asked again with them; called while the view is being set up - head and loadMap not
        // declared yet, v3tools giving a remembered look -: the first request carries them)
        let again = false; try { again = !!head && !head.color; } catch (e) { /* not set up yet */ }
        if (again) { loadMap().then(() => { if (viewer) setColor0(lrOn); }); return; }
      }
      setColor0(on);
    }; }
  // web/v3tools.js: Measure, Spin / Rock and Save video, the threshold's histogram
  const tools = window.CelerisV3Tools ? CelerisV3Tools.attach(viewer, {wrap: $('#v3c').parentNode, panel: $('#v3tools'), hist: $('#v3hist'), deferInspector: !!opts?.inspectorModel,
    firstMode: opts?.inspectorModel ? 'crisp' : undefined,     // (a model page's first look: Crisp, model-render-quality)
    setLevel: v => { ownLevel = true; setLv(v); }, api, name: j.name + '_' + (maps[0].path.split('/').pop() || 'map'), saveBg: () => $('#v3sb').value}) : null;
  // the look: style chips (colour, background, and their lighting / outlines), lighting, outlines - remembered per browser
  if (opts && opts.back && $('#v3back')) {        // the way back: button, Esc, the browser's Back; Maximize beside it
    const mx = $('#v3c').parentNode.querySelector(':scope > .v3maximize');
    if (mx) $('#v3back').after(mx);
    v3Back(opts.back, $('#v3back'));
  }
  const pref = (k, d) => { try { return localStorage.getItem('celeris-v3-' + k) ?? d; } catch (e) { return d; } };
  const keep = (k, v) => { try { localStorage.setItem('celeris-v3-' + k, v); } catch (e) {} };
  $('#v3sb').value = ['shown', 'white', 'transparent'].includes(pref('savebg', 'transparent')) ? pref('savebg', 'transparent') : 'shown';
  $('#v3sb').onchange = e => keep('savebg', e.target.value);
  let head = null, smoothChanged = false, loadGen = 0, ownLevel = false, tightSide = 0;
  const lv = () => head ? head.min + (head.max - head.min) * $('#v3l').value / 1000 : 0;
  const setLv = v => { $('#v3l').value = Math.round(1000 * (v - head.min) / (head.max - head.min)); viewer.setLevel(v); $('#v3lv').textContent = (+v.toPrecision(3)); dustNote(); if (tools) tools.level(v); };
  const loadMap = async () => {
    $('#v3i').textContent = 'loading…';
    const path = $('#v3m').value, gen = ++loadGen;
    // (ticked on a map without them, then this map has them: wanted now - the box would stay ticked, the map plain)
    if (lrOn && !lrWanted && localresOf(j, path)) lrWanted = true;
    const lr = lrWanted ? localresOf(j, path) : null, mk = $('#v3mk') && $('#v3mk').checked && maskOf(j, path);
    const same = head && head.name === basename(path);
    const keep = same && !smoothChanged ? lv() : null;     // dust toggled: same map, same level
    const sm = same ? ($('#v3g').checked ? 1 : 0) : (opts && opts.smooth === false ? 0 : -1);   // a new map: smoothing chosen by the server (model pages: off, opts.smooth)
    smoothChanged = false;
    if (!same) ownLevel = false;
    const fr = $('#v3fr').value, src = volumeSrc(path, $('#v3q').value, $('#v3d').checked, sm, lr, mk, fr, fr === 'tight' ? tightSide : 0)
      + (opts?.liveAt ? '&step=' + opts.liveAt : ''), fullP = volumeBlob(src);
    let gotFull = false;
    if (!same && !volDone.has(volKey(src))) {                 // not here yet: a coarse preview first (204: no need, it is made)
      // (the body is read on a 204 too: an unread empty body is reported by the browser as an aborted request)
      fetch(src + '&preview=1').then(r => r.arrayBuffer().then(ab => r.status === 200 ? ab : null)).then(async ab => {
        if (!ab || gotFull || gen !== loadGen) return;
        const h = await viewer.load(ab);
        if (!h || gotFull || gen !== loadGen) return;      // (null: the view was disposed or lost its context meanwhile)
        head = h; if (tools) tools.loaded(h); setLv(h.level); ownLevel = false;
        $('#v3i').innerHTML = `<span title="${esc(h.name)}">${esc(mapRole(h.name).replace(/^./, c => c.toUpperCase()))}</span><br><span class="muted">a coarse preview (${h.shape[0]} px): the full map is on its way…</span>`;
      }).catch(() => {});
    }
    let fresh;
    try { const u = await fullP; gotFull = true; if (gen !== loadGen) return; fresh = await viewer.load(u); }
    catch (e) {                                        // said over the view too: the panel may be folded
      if (gen !== loadGen || !$('#v3i')) return;
      $('#v3i').textContent = e.message;
      const w = $('#v3c') && $('#v3c').parentNode;
      if (w) { w.querySelector('.v3err')?.remove(); const m = document.createElement('div'); m.className = 'v3err'; m.setAttribute('role', 'alert'); m.textContent = `The map cannot be shown: ${e.message}`; w.appendChild(m); }
      return;
    }
    if (!fresh) return;                               // (the view was disposed or lost its context while the map came)
    $('#v3c')?.parentNode.querySelector('.v3err')?.remove();
    // The view may have been taken off the page while the map came (another page, the job page drawn again): nothing
    // to fill in then. One missing label must not stop the map from being shown either (a page error at this line,
    // "$(...) is null", left the view empty): what is missing is named in the console.
    if (!$('#v3c') || !$('#v3l')) { console.warn('3D view: the view left the page while ' + path + ' loaded'); return; }
    const wasPreview = head && head.preview && !same;
    head = fresh;
    // the colouring was asked for while this map (asked without its colours) was on its way: asked again with them
    if (!lr && lrWanted && lrOn && !head.color && localresOf(j, path)) {
      Promise.resolve().then(loadMap).then(() => { if (viewer && setColorRaw) setColorRaw(lrOn); });
    }
    if (fr === 'tight' && !tightSide && head.frame && head.frame.shown_a) tightSide = Math.round(head.frame.shown_a);   // the view keeps its first map's tight cube
    v3put('#v3fl', frameText(head));
    if (tools) tools.loaded(head);
    const kept = keep ?? (wasPreview && ownLevel ? lv() : null);   // a level the user set on the preview stays
    $('#v3p').innerHTML = Object.entries(head.levels).map(([k, v]) => `<button data-lv="${v}" title="${k === 'clean' ? 'the level where the map is one connected body (the default)' : k.endsWith('σ') ? k + ' above the noise at the box edge' : k + ' of the strongest density'}">${k}</button>`).join('');
    document.querySelectorAll('[data-lv]').forEach(b => b.onclick = () => { ownLevel = true; setLv(+b.dataset.lv); });
    setLv(kept ?? head.level);
    $('#v3g').checked = !!head.smooth_a; $('#v3gs').textContent = head.smooth_a ? `(${head.smooth_a} Å)` : ''; smoothChip();
    const full = Math.abs(head.apix - head.apix_file) < 1e-3;
    $('#v3i').innerHTML = `<span title="${esc(head.name)}">${esc(mapRole(head.name).replace(/^./, c => c.toUpperCase()))}</span><br>box ${head.box} px at ${head.apix_file.toFixed(3)} Å; ${head.crop >= head.box ? 'all of it' : `${head.crop} px of it`} shown ` +
      (full ? 'at full resolution' : `at ${head.shape[0]} px, ${head.apix.toFixed(2)} Å/px`);
    if (maskCtl) maskCtl.loaded();
    if (head.color && $('#v3ca')) {
      const c = head.color, toS = x => Math.round(1000 * (x - c.lo) / Math.max(c.hi - c.lo, 1e-9)), toA = v => c.lo + (c.hi - c.lo) * v / 1000;
      $('#v3ca').value = toS(c.min); $('#v3cb').value = toS(c.max);
      const upd = () => {
        let a = toA(+$('#v3ca').value), b = toA(+$('#v3cb').value);
        if (b <= a + 0.05) { b = a + 0.05; }
        viewer.setColorRange(a, b);
        $('#v3cav').textContent = a.toFixed(1) + ' Å'; $('#v3cbv').textContent = b.toFixed(1) + ' Å';
        $('#v3r0').textContent = (c.nyquist && a <= 1.1 * c.nyquist ? '≤ ' : '') + a.toFixed(1) + ' Å'; $('#v3rm').textContent = ((a + b) / 2).toFixed(1); $('#v3r1').textContent = b.toFixed(1) + ' Å';
      };
      $('#v3ca').oninput = upd; $('#v3cb').oninput = upd; upd();
    }
  };
  // a motion's frames (opts.frames): one payload (gallery.compare_payload frames=1: one grid, each frame scaled to the
  // first, one range), so the threshold is the same density in every frame and nothing is fetched while it plays
  let framesOn = false, framesSmooth = -1;
  const loadFrames = async () => {
    $('#v3i').textContent = 'loading the frames…';
    const gen = ++loadGen, keep = framesOn && head ? lv() : null;
    if (smoothChanged) { framesSmooth = $('#v3g').checked ? 1 : 0; smoothChanged = false; }
    const src = withProject(`/api/project/compare?frames=1&paths=${encodeURIComponent(maps.map(m => m.path).join('\n'))}&size=${$('#v3q').value}&dust=${$('#v3d').checked ? 1 : 0}&smooth=${framesSmooth}&frame=${$('#v3fr').value}`);
    let h = null;
    try { const u = await volumeBlob(src); if (gen !== loadGen) return; h = await viewer.loadFrames(u); }
    catch (e) { console.warn('frames', e); h = null; }
    if (gen !== loadGen) return;
    if (!h) { framesOn = false; head = null; await loadMap(); return; }      // one map at a time, as before
    framesOn = true; head = h;
    const k = $('#v3m').selectedIndex;
    if (k > 0) viewer.setFrame(k);
    if (tools) tools.loaded(head);
    $('#v3p').innerHTML = Object.entries(head.levels).map(([n, v]) => `<button data-lv="${v}" title="the level where the first frame is one connected body (the default)">${n}</button>`).join('');
    document.querySelectorAll('[data-lv]').forEach(b => b.onclick = () => { ownLevel = true; setLv(+b.dataset.lv); });
    setLv(keep ?? head.level);
    $('#v3g').checked = !!head.smooth_a; $('#v3gs').textContent = head.smooth_a ? `(${head.smooth_a} Å)` : ''; smoothChip();
    $('#v3i').innerHTML = `${head.frames} frames, each scaled to the first: box ${head.box} px at ${head.apix_file.toFixed(3)} Å; ${head.crop} px of it shown at ${head.shape[0]} px, ${head.apix.toFixed(2)} Å/px`;
    v3put('#v3fl', frameText(head));
  };
  const reload = () => framesOn ? loadFrames() : loadMap();
  const dustNote = () => { $('#v3dn').hidden = !(head && $('#v3d').checked && lv() < head.level - 0.1 * Math.abs(head.level)); };
  $('#v3l').oninput = () => { if (!viewer) return; ownLevel = true; viewer.state.levelLive = performance.now(); viewer.setLevel(lv()); $('#v3lv').textContent = +lv().toPrecision(3); dustNote(); if (tools) tools.level(lv()); };
  const cut = () => { const m = $('#v3cut').value; $('#v3k').hidden = m === 'surface'; viewer.setCut(m, +$('#v3k').value / 1000); };
  $('#v3cut').onchange = cut; $('#v3k').oninput = cut;
  const maskCtl = $('#v3mk') ? v3MaskControls(viewer, () => head) : null;
  if ($('#v3mk')) $('#v3mk').onchange = async e => {
    $('#v3mkx').hidden = !e.target.checked;
    if (e.target.checked && !(head && head.mask)) await loadMap();
    viewer.setMask(e.target.checked && !!(head && head.mask));
    if (maskCtl) maskCtl.loaded();
  };
  $('#v3m').onchange = () => { if (framesOn) { viewer.setFrame($('#v3m').selectedIndex); return; } head = null; loadMap(); };
  $('#v3d').onchange = reload;
  $('#v3q').onchange = e => { keep('detail', e.target.value); reload(); };
  $('#v3fr').onchange = e => { CelerisViewFrame.save(e.target.value); opts?.onFrame?.(); tightSide = 0; if (!multi || !$('.v3 .v3one[hidden]')) reload(); };
  $('#v3g').onchange = () => { smoothChanged = true; reload(); };
  // The smoothing said on the map itself (a smoothed map looks lower in resolution than it is, and the Smooth checkbox
  // is easy to miss): a small chip in the
  // corner of the view - smoothed by how much, one click for the map as it is, one more to smooth again. The same
  // switch as the Smooth checkbox; smoothing stays the default for rough maps.
  function smoothChip() {
    const c = $('#v3smc'); if (!c || !head) return;
    const on = !!head.smooth_a;
    c.hidden = false; c.classList.toggle('off', !on); c.setAttribute('aria-pressed', on ? 'true' : 'false');
    c.title = on ? `This view is smoothed with a ${head.smooth_a} Å Gaussian (the file is not): fine detail looks softer than the map is. Click to see the map as it is.`
                 : 'The map as it is, without smoothing. Click to smooth the view (rough, sharpened maps read better smoothed).';
    c.innerHTML = on ? `<b>Smoothed</b> ${esc(String(head.smooth_a))} Å · <u>show as is</u>` : `Not smoothed · <u>smooth</u>`;
  }
  $('#v3smc').onclick = () => { $('#v3g').checked = !$('#v3g').checked; $('#v3g').onchange(); };
  if ($('#v3c2')) $('#v3c2').onchange = e => { viewer.setColor(e.target.checked); $('#v3r').style.display = e.target.checked ? '' : 'none'; };
  if ($('#v3cm')) $('#v3cm').onchange = e => { viewer.setColormap(e.target.value); $('#v3ramp').className = 'ramp ' + (e.target.value === 'turbo' ? 'turbo' : ''); };
  document.querySelectorAll('[data-ax]').forEach(b => b.onclick = () => viewer.view(b.dataset.ax));
  // (v3tools' saveImage: its progress and Cancel under the button while a path-traced picture gathers its samples)
  $('#v3s').onclick = async () => { if (tools) return tools.saveImage($('#v3sb').value, j.name + '_3d.png', $('#v3s')); const a = document.createElement('a'); a.href = viewer.snapshot({background: $('#v3sb').value, scale: 2}); a.download = j.name + '_3d.png'; a.click(); };
  if (multi) compareMaps(j, maps, opts && opts.compare, {liveAt: opts?.liveAt, loadOne: () => { head = null; loadMap(); }});
  else if (frames) await loadFrames();
  else loadMap();
}
// the viewer's comparison of several maps (gallery.compare_payload): together in their colours, side by side, morph,
// difference; the legend tells each map's class, particles and resolution (the job's class table)
function compareMaps(j, maps, mode0, {loadOne, liveAt}) {
  const clsOf = p => { const m = p.split('/').pop().match(/class(\d+)/); return m ? +m[1] : null; };
  const MAX = 8, all = maps.map(m => m.path);
  if (all.every(p => clsOf(p) != null)) all.sort((a, b) => clsOf(a) - clsOf(b));     // classes in their order
  const paths = all.slice(0, MAX);
  const table = (j.summary || {}).class_table || [];
  const rowOf = p => table.find(r => r.map === p) || table.find(r => +r.cls === clsOf(p));
  const name = p => { const c = clsOf(p); return c != null ? `Class ${c}` : p.split('/').pop().replace(/^j\d+_/, '').replace(/\.mrc$/, ''); };
  const info = p => { const r = rowOf(p); if (!r) return '';
    const res = r.resolution_solvent_mask_a ?? r.resolution_a;
    return [typeof r.particles === 'number' ? r.particles.toLocaleString() : '', typeof r.share === 'number' ? (100 * r.share).toFixed(1) + '%' : '',
      typeof res === 'number' ? res.toFixed(2) + ' Å' : ''].filter(Boolean).join(' · '); };
  let mode = mode0 || 'one', cmp = null, diffAB = [0, 1], morph = {a: 0, b: Math.min(1, paths.length - 1), series: false}, solo = -1, play = 0, loading = 0;
  const box = $('#v3cmpx');
  const showOne = on => document.querySelectorAll('.v3 .v3one').forEach(e => { e.hidden = !on; });
  const size = () => Math.min(256, +($('#v3q').value || 160));
  const src = diff => withProject(`/api/project/compare?paths=${encodeURIComponent((diff ? diffAB.map(i => paths[i]) : paths).join('\n'))}&size=${size()}&dust=${$('#v3d').checked ? 1 : 0}${diff ? '&diff=1' : ''}&frame=${$('#v3fr').value}${liveAt ? '&step=' + liveAt : ''}`);
  const tlabels = () => {                       // the tiles' names (side by side), where the viewer drew them
    const el = $('#v3tl'); if (!el) return;
    const t = mode === 'tiles' && viewer ? viewer.tiles : [];
    el.innerHTML = t.map(r => `<span style="left:${(100 * r.x).toFixed(2)}%;top:${(100 * r.y).toFixed(2)}%;color:${cmp.colors[r.map]}">${esc(name(paths[r.map]))}</span>`).join('');
  };
  const legend = () => {
    const m = viewer.multi; if (!m) return;
    const lo = m.head.lo[0], hi = m.head.hi[0], step = (hi - lo) / 1000;
    box.innerHTML = `<div class="v3leg">${paths.map((p, i) => `<div class="v3lr ${m.on[i] ? '' : 'off'}">
        <label class="v3ln"><input type="checkbox" data-on="${i}" ${m.on[i] ? 'checked' : ''} aria-label="show ${esc(name(p))}">
          <input type="color" data-col="${i}" value="${m.colors[i]}" aria-label="colour of ${esc(name(p))}">
          <b>${esc(name(p))}</b><span class="muted">${esc(info(p))}</span></label>
        <input type="range" data-lvl="${i}" min="${lo}" max="${hi}" step="${step}" value="${m.levels[i]}" aria-label="threshold of ${esc(name(p))}" title="this map's threshold"></div>`).join('')}</div>
      <div class="row v3cmpb"><button type="button" class="quiet" id="v3all">Show all</button>
        <button type="button" class="quiet" id="v3same" title="each map's threshold set to enclose the same volume as ${esc(name(paths[0]))} at its threshold">Same volume</button>
        <button type="button" class="quiet" id="v3own" title="each map's own default threshold (the level where it is one connected body)">Own levels</button></div>
      <div class="muted v3note">${mode === 'tiles' ? 'All tiles turn together.' : '← / → one map at a time (click the view first).'} Maps scaled to ${esc(name(paths[0]))} (×${m.head.scale.map(x => x.toFixed(2)).join(', ×')}).${maps.length > MAX ? ` The first ${MAX} of ${maps.length} maps.` : ''}</div>`;
    box.querySelectorAll('[data-on]').forEach(e => e.onchange = () => { const on = viewer.multi.on; on[+e.dataset.on] = e.checked; solo = -1; viewer.setMulti({on}); legendState(); });
    box.querySelectorAll('[data-col]').forEach(e => e.oninput = () => { const c = viewer.multi.colors; c[+e.dataset.col] = e.value; viewer.setMulti({colors: c}); cmp.colors = c; tlabels(); });
    box.querySelectorAll('[data-lvl]').forEach(e => e.oninput = () => { const l = viewer.multi.levels; l[+e.dataset.lvl] = +e.value; viewer.setMulti({levels: l}); });
    $('#v3all').onclick = () => { solo = -1; viewer.setMulti({on: paths.map(() => true)}); legend(); };
    $('#v3same').onclick = () => { const L = viewer.multi.levels, nv = viewer.voxelsAbove(0, L[0]); viewer.setMulti({levels: paths.map((_, i) => i ? viewer.levelFor(i, nv) : L[0])}); legend(); };
    $('#v3own').onclick = () => { viewer.setMulti({levels: viewer.multi.head.levels}); legend(); };
    setTimeout(tlabels, 80);
  };
  const legendState = () => box.querySelectorAll('.v3lr').forEach((r, i) => r.classList.toggle('off', !viewer.multi.on[i]));
  const opt = (sel, i) => paths.map((p, k) => `<option value="${k}" ${k === i ? 'selected' : ''}>${esc(name(p))}</option>`).join('');
  const morphUI = () => {
    const m = viewer.multi;
    box.innerHTML = `<div class="v3ab"><label>From <select id="v3ma">${opt('a', morph.a)}</select></label><label>to <select id="v3mb">${opt('b', morph.b)}</select></label></div>
      <label class="tog" style="margin:6px 0 0"><input type="checkbox" id="v3ms" ${morph.series ? 'checked' : ''}> Through all ${paths.length} maps in order</label>
      <div class="row" style="margin-top:6px;flex-wrap:nowrap;align-items:center"><button type="button" id="v3mp" title="play (back and forth)">▶</button>
        <input type="range" id="v3mt" min="0" max="1000" value="0" aria-label="morph position" style="flex:1"></div>
      <div class="muted v3note" id="v3mn"></div>
      <label for="v3mlv" style="margin-top:8px">Threshold <span class="muted" id="v3mlvv"></span></label>
      <input type="range" id="v3mlv" min="${m.head.lo[0]}" max="${m.head.hi[0]}" step="${(m.head.hi[0] - m.head.lo[0]) / 1000}" value="${m.levels[morph.a]}" title="one threshold for every map (they are scaled to ${esc(name(paths[0]))}); also while it plays">
      <div class="row v3cmpb"><button type="button" class="quiet" id="v3mown" title="each map's own default threshold (the level where it is one connected body), crossfaded with the maps">Own levels</button></div>`;
    const setT = v => {                          // v 0..1 along A -> B, or along the whole series
      $('#v3mt').value = Math.round(1000 * v);
      let a = morph.a, b = morph.b, t = v;
      if (morph.series) { const x = v * (paths.length - 1); a = Math.min(paths.length - 2, Math.floor(x)); b = a + 1; t = x - a; }
      viewer.setMulti({mode: 'morph', a, b, t});
      $('#v3mn').textContent = `${name(paths[a])} ${Math.round(100 * (1 - t))}% · ${name(paths[b])} ${Math.round(100 * t)}%: the densities crossfaded, both scaled to ${name(paths[0])}`;
    };
    $('#v3ma').onchange = e => { morph.a = +e.target.value; setT(+$('#v3mt').value / 1000); };
    $('#v3mb').onchange = e => { morph.b = +e.target.value; setT(+$('#v3mt').value / 1000); };
    $('#v3ms').onchange = e => { morph.series = e.target.checked; setT(+$('#v3mt').value / 1000); };
    $('#v3mt').oninput = e => { stopPlay(); setT(+e.target.value / 1000); };
    const mlv = () => { const v = +$('#v3mlv').value; viewer.setMulti({levels: paths.map(() => v)}); $('#v3mlvv').textContent = +v.toPrecision(3); };
    $('#v3mlv').oninput = mlv;                   // the play loop only moves t: the threshold can change while it runs
    $('#v3mown').onclick = () => { viewer.setMulti({levels: viewer.multi.head.levels}); $('#v3mlv').value = viewer.multi.levels[morph.a]; $('#v3mlvv').textContent = 'own levels'; };
    $('#v3mp').onclick = () => {
      if (play) { stopPlay(); return; }
      const T = 1600 * (morph.series ? paths.length - 1 : 1), t0 = performance.now() - (+$('#v3mt').value / 1000) * T;
      $('#v3mp').textContent = '❚❚';
      const tick = now => { if (!play || !$('#v3mt')) return; const ph = ((now - t0) / T) % 2; setT(ph <= 1 ? ph : 2 - ph); play = requestAnimationFrame(tick); };
      play = requestAnimationFrame(tick);
    };
    setT(m.t || 0);
  };
  const stopPlay = () => { if (play) cancelAnimationFrame(play); play = 0; if ($('#v3mp')) $('#v3mp').textContent = '▶'; };
  const diffUI = () => {
    const m = viewer.multi, h = m.head, C = CelerisVolume.DIFFCOLORS;
    box.innerHTML = `<div class="v3ab"><label>A <select id="v3da">${opt('a', diffAB[0])}</select></label><label>B <select id="v3db">${opt('b', diffAB[1])}</select></label></div>
      <div class="v3leg"><div class="v3lr"><label class="v3ln"><span class="v3dot" style="background:${C[1]}"></span><b>more in A</b><span class="muted">${esc(name(paths[diffAB[0]]))} − ${esc(name(paths[diffAB[1]]))}</span></label></div>
        <div class="v3lr"><label class="v3ln"><span class="v3dot" style="background:${C[2]}"></span><b>more in B</b><span class="muted">${esc(name(paths[diffAB[1]]))} − ${esc(name(paths[diffAB[0]]))}</span></label></div>
        <div class="v3lr"><label class="v3ln"><span class="v3dot" style="background:${C[0]}"></span><b>A</b><span class="muted">see-through</span></label></div></div>
      <label for="v3dl" style="margin-top:6px">Difference threshold <span class="muted" id="v3dlv"></span></label><input type="range" id="v3dl" min="0" max="${h.hi[1]}" step="${h.hi[1] / 1000}" value="${m.levels[1]}">
      <label for="v3dal">A's threshold</label><input type="range" id="v3dal" min="${h.lo[0]}" max="${h.hi[0]}" step="${(h.hi[0] - h.lo[0]) / 1000}" value="${m.levels[0]}">
      <div class="muted v3note">B scaled to A by least squares (×${h.scale[1].toFixed(2)}); both smoothed to ~${h.diff_lowpass_a || 8} Å first. Noise of the difference: ${(h.noise_sd || 0).toPrecision(2)} (${((m.levels[1]) / Math.max(h.noise_sd || 1e-9, 1e-12)).toFixed(1)} σ at the default threshold).</div>`;
    const lv = () => { const v = +$('#v3dl').value; viewer.setMulti({levels: [+$('#v3dal').value, v, v]}); $('#v3dlv').textContent = `${(v / Math.max(h.noise_sd || 1e-9, 1e-12)).toFixed(1)} σ`; };
    $('#v3dl').oninput = lv; $('#v3dal').oninput = lv; lv();
    const ch = () => { const a = +$('#v3da').value, b = +$('#v3db').value; if (a === b) return; diffAB = [a, b]; load(); };
    $('#v3da').onchange = ch; $('#v3db').onchange = ch;
  };
  const info_ = () => { const m = viewer.multi; if (!m || !$('#v3i')) return; const h = m.head;
    $('#v3i').innerHTML = `${h.kind === 'diff' ? 'difference of 2 maps' : h.n + ' maps'}: box ${h.box} px at ${h.apix_file.toFixed(3)} Å; ${h.crop >= h.box ? 'all of it' : `${h.crop} px of it`} shown at ${h.shape[0]} px, ${h.apix.toFixed(2)} Å/px`;
    v3put('#v3fl', frameText(h)); };
  const load = async () => {
    stopPlay();
    const diff = mode === 'diff', me = ++loading;
    $('#v3i').textContent = 'loading the maps…';
    box.innerHTML = '<p class="muted">loading the maps…</p>';
    let u;
    try { u = await volumeBlob(src(diff)); if (me !== loading) return; await viewer.loadMulti(u); }
    // (the page may have been drawn again while the maps loaded: its line then is gone)
    catch (e) { if (me === loading) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; const vi = $('#v3i'); if (vi) vi.textContent = ''; } return; }
    if (me !== loading) return;
    if (!diff && paths.every(p => clsOf(p) != null)) {     // class k in the Classes card's colour (classstats.js: eight
      const C10 = [...CelerisVolume.MAPCOLORS.slice(0, 8), '#9c755f', '#bab0ac'];   // map colours, then classes 9 and 10
      const cs = paths.map(p => C10[(clsOf(p) - 1) % C10.length]);                   // brown and grey - 9 took 1's blue);
      // (two classes on one colour, 1 and 11: the later one takes a colour no map here has - the others keep the card's)
      const seen = new Set();            // (in class order: class 1 keeps its blue, class 11 moves)
      paths.map((p, i) => [clsOf(p), i]).sort((x, y) => x[0] - y[0]).forEach(([, i]) => {
        if (seen.has(cs[i])) cs[i] = C10.find(x => !cs.includes(x)) || cs[i];
        seen.add(cs[i]); });
      viewer.setMulti({colors: cs});
    }
    cmp = viewer.multi;
    if (!diff) viewer.setMulti({mode: mode === 'morph' ? 'morph' : 'all', tiles: mode === 'tiles'});
    info_();
    (diff ? diffUI : mode === 'morph' ? morphUI : legend)();
  };
  const setMode = k => {
    stopPlay();
    const was = mode; mode = k;
    document.querySelectorAll('[data-cmp]').forEach(b => { b.classList.toggle('on', b.dataset.cmp === k); b.setAttribute('aria-checked', b.dataset.cmp === k); });
    showOne(k === 'one');
    if (k === 'one') { box.innerHTML = ''; $('#v3tl').innerHTML = ''; loadOne(); return; }
    const m = viewer.multi;
    if (m && m.head.kind === 'maps' && k !== 'diff' && was !== 'one') {    // the same payload: no new load
      viewer.setMulti({mode: k === 'morph' ? 'morph' : 'all', tiles: k === 'tiles'});
      info_();                                   // (not the one map ← / → had shown, nor its keys, in another mode)
      (k === 'morph' ? morphUI : legend)(); setTimeout(tlabels, 80); return;
    }
    load();
  };
  document.querySelectorAll('[data-cmp]').forEach(b => b.onclick = () => setMode(b.dataset.cmp));
  $('#v3q').addEventListener('change', () => { if (mode !== 'one') load(); });
  $('#v3fr').addEventListener('change', () => { if (mode !== 'one') load(); });
  $('#v3d').addEventListener('change', () => { if (mode !== 'one') load(); });
  const cv = $('#v3c');
  cv.tabIndex = 0;
  cv.addEventListener('keydown', e => {          // together: one map at a time (before the view's own arrow keys: capture)
    if (mode !== 'all' || !viewer.multi || !['ArrowLeft', 'ArrowRight'].includes(e.key) || e.shiftKey) return;
    e.preventDefault(); e.stopImmediatePropagation();
    solo = solo < 0 ? (e.key === 'ArrowRight' ? 0 : paths.length - 1) : (solo + (e.key === 'ArrowRight' ? 1 : -1) + paths.length) % paths.length;
    viewer.setMulti({on: paths.map((_, i) => i === solo)}); legend();
    $('#v3i').innerHTML = `${esc(name(paths[solo]))}${info(paths[solo]) ? ' · ' + esc(info(paths[solo])) : ''} <span class="muted">(← / →; Show all: every map)</span>`;
  }, true);
  new ResizeObserver(() => setTimeout(tlabels, 60)).observe(cv);
  setMode(mode0 || 'one');
}
function stageMics(st, j) {
  st.className = 'stage';
  const fs = j.movie_files;
  st.innerHTML = `<div class="mic"><div class="nav"><button id="mp" aria-label="previous micrograph">‹</button>
      <input type="range" id="mr" min="0" max="${fs.length - 1}" value="0" aria-label="micrograph"><button id="mn" aria-label="next micrograph">›</button>
      <span class="muted" id="ml" style="min-width:220px;text-align:right"></span></div><img id="mi" alt="micrograph figure"></div>`;
  const show = i => { i = Math.max(0, Math.min(fs.length - 1, i)); $('#mr').value = i; $('#mi').src = file(fs[i]);
    $('#ml').textContent = `${i + 1} of ${fs.length}: ${fs[i].split('/').pop().replace(/^j\d+_/, '').replace('.png', '')}`; };
  $('#mr').oninput = e => show(+e.target.value);
  $('#mp').onclick = () => show(+$('#mr').value - 1);
  $('#mn').onclick = () => show(+$('#mr').value + 1);
  show(0);
}

// tabs
// the Files tab's word on files whose names are easily mistaken (by the plain name: jNNN_ off)
const FILE_NOTES = {
  'map_fitted_into.mrc': 'the map the fitted model sits in (its box and frame; mirrored when the model fits the mirrored hand)',
  'map_hand_flipped.mrc': 'the mirrored map the fitted model sits in', 'map_target.mrc': 'the padded map the fitted model sits in',
  'map_from_model.mrc': 'calculated from the model, for the map-model FSC / CC (not a map of the particles)',
  'model_map.mrc': 'calculated from the model, for the map-model FSC / CC (not a map of the particles)',
  'fitted.cif': 'the model (mmCIF)', 'fitted.pdb': 'the model (PDB)'};
function jobPathsHtml(j) {
  return `<div class="jobpaths">${Object.entries(j.paths || {}).map(([kind, path]) => `<div class="jobpath">
    <label for="jpath_${esc(kind)}">${kind === 'data' ? 'Data folder' : 'Job folder'}</label>
    <input id="jpath_${esc(kind)}" value="${esc(path)}" readonly aria-label="${kind === 'data' ? 'Data' : 'Job'} folder path">
    <button type="button" class="quiet" data-copy-path="${esc(kind)}">Copy path</button></div>`).join('')}</div>`;
}
function wireJobPaths(p) {
  p.querySelectorAll('.jobpath input').forEach(el => el.onclick = () => el.select());
  p.querySelectorAll('[data-copy-path]').forEach(b => b.onclick = async () => {
    const el = $('#jpath_' + b.dataset.copyPath);
    try { await navigator.clipboard.writeText(el.value); b.textContent = 'Copied'; }
    catch (e) { el.focus(); el.select(); b.textContent = document.execCommand('copy') ? 'Copied' : 'Select and copy'; }
  });
}
function renderPane(j) {
  const p = $('#pane');
  clearTimeout(logTimer);
  if (logView) { logView.stop(); logView = null; }
  p.hidden = !tab;
  p.dataset.tab = tab || '';
  if (!tab) { p.innerHTML = ''; return; }
  if (tab === 'plots') return panePlots(p, j);
  if (tab === 'refs') return citationsPane(j, p);                // web/cite.js
  if (tab === 'audit') return CelerisAudit.jobPane(j, p);        // web/audit.js
  if (tab === 'files') {
    const fs = j.files.filter(f => !/\.(png|gif)$/.test(f.path) && !/\.plot\.json$/.test(f.path));
    const note = f => FILE_NOTES[f.path.split('/').pop().replace(/^j\d+_/, '')];
    p.innerHTML = jobPathsHtml(j) + (fs.length ? `<div class="files">${fs.map(f => dlink(f.path, `${esc(f.path)} <span class="muted">${(f.size / 1e6).toFixed(1)} MB${note(f) ? ' · ' + esc(note(f)) : ''}</span>`)).join('')}</div>` : '<p class="muted">No files besides the figures.</p>');
    wireJobPaths(p);
    return;
  }
  if (tab === 'log') {                        // web/logview.js: the whole log by line, search, errors / warnings, Follow
    if (window.CelerisLog) { p.innerHTML = '<div id="logv"></div>'; logView = CelerisLog.mount($('#logv'), {job: j.name, api, status: j.status, href: j.log ? file(j.log) + '&download=1' : null}); return; }
    p.innerHTML = `<pre class="log" id="log"></pre>`; return followLog(j.name, 0);
  }
  if (tab === 'settings') {
    const hide = new Set(['history', 'figures', 'warnings', 'fsc_solvent', 'fsc_corrected', 'validation', 'validation_scope']);
    const summ = Object.fromEntries(Object.entries(j.summary || {}).filter(([k, v]) => !hide.has(k) && !(Array.isArray(v) && v.length > 12)));
    p.innerHTML = `<h3 class="muted" style="margin:0 0 6px;font-size:13px">Results</h3>${kv(summ)}<h3 class="muted" style="margin:18px 0 6px;font-size:13px">Settings</h3>${kv(j.params)}`;
    return;
  }
  if (tab === 'lineage') {
    p.innerHTML = `<h3 class="muted" style="margin:0 0 6px;font-size:13px">Made from</h3>${chips(j.lineage.slice(1))}
      <h3 class="muted" style="margin:0 0 6px;font-size:13px">Used by</h3>${chips(j.dependents)}
      <button id="flowb">Draw the flowchart</button><div id="flowbox" class="flow" style="margin-top:12px"></div>`;
    document.querySelectorAll('#pane .chip').forEach(e => e.onclick = () => showJob(e.dataset.n));
    $('#flowb').onclick = async () => {
      $('#flowbox').innerHTML = '<p class="muted">drawing…</p>';
      try { const d = await api('/api/project/flow?job=' + encodeURIComponent(j.name));
        $('#flowbox').innerHTML = `<img src="${file(d.png)}&t=${Date.now()}" alt="flowchart"><p>${dlink(d.svg, 'flowchart.svg')} (text stays editable)</p>`; }
      catch (e) { $('#flowbox').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    };
  }
}
const chips = arr => arr.length ? `<div class="chips">${arr.map(n => `<span class="chip" data-n="${esc(n)}">${esc(n)}</span>`).join('')}</div>` : '<p class="muted">none</p>';
function kv(obj, depth = 0) {
  const cell = v => (v && typeof v === 'object' && !Array.isArray(v) && depth < 2) ? kv(v, depth + 1)
    : esc(Array.isArray(v) ? v.map(x => typeof x === 'object' ? JSON.stringify(x) : x).join(', ') : (typeof v === 'object' ? JSON.stringify(v) : v));
  return '<table class="kv">' + Object.entries(obj).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${cell(v)}</td></tr>`).join('') + '</table>';
}
let interactive = true;
try { interactive = localStorage.getItem('celeris-interactive') !== '0'; } catch (e) {}
// a job's figures, by topic, in cards of one size
const FIGSECTIONS = [
  ['Resolution', /(^|_)(fsc|postprocess|sharpen|localres|local_reg|nu|ctfrefine|resolution)/],
  ['Classes', /(^|_)(class|classes|gallery|distribution|selection|kept|rejected|occupancy)/],
  ['Orientations', /(^|_)(views|angdist|reprojections|projections)$/],
  ['Map', /(^|_)(map_views|mask|mode\d|variance|what_moves|latent|recenter)/],
  ['Particles', /(^|_)particles/],
  ['Progress', /(^|_)(progress|history|iterations|convergence)/],      // last, and folded once the job has finished
];
// a job's figures in cards of one size, by topic; a figure much wider than tall (a strip of panels) takes two
// columns. pre: the cards' id prefix (the results grid and the All figures tab may both be open)
function panePlots(p, j) {
  const figs = j.files.filter(f => /\.(png|gif)$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path) && !/\/movies\//.test(f.path));
  if (!figs.length) { p.innerHTML = `<p class="muted">${j.status === 'running' ? 'No figures yet: they appear here as the job writes them.' : 'This job has no figures.'}</p>`; return; }
  figCards(p, figs, j, 'p', true);
}
// a figure's title from its file name: the usual ones by name, acronyms in capitals, a class prefix as "Class N ·"
const FIG_LABELS = {fsc: 'FSC', fsc_directional: 'Directional FSC', angdist: 'Angular distribution', map_views: 'Map views',
  localres: 'Local resolution', postprocess: 'Sharpening (Guinier plot)', views: 'Views', reprojections: 'Reprojections',
  gallery: 'Class averages', kept: 'Kept classes', rejected: 'Rejected classes', residue_scores: 'Per-residue scores',
  model_fsc: 'Map vs model FSC', bfactor_localres: 'B-factor vs local resolution', ramachandran: 'Ramachandran plot'};
const ACRO = /\b(fsc|frc|ctf|cc|snr|ssnr|cfar|nu|pca|ewald|mtf|dqe|rmsd|psi|em|eer|tif|mrc)\b/gi;
function figLabel(base) {
  const m = base.match(/^class(\d+)_(.+)$/);
  if (m) return `Class ${+m[1]} · ${figLabel(m[2])}`;
  if (FIG_LABELS[base]) return FIG_LABELS[base];
  const t = base.replace(/_/g, ' ').replace(ACRO, a => a.toUpperCase()).replace(/\b(\d)d\b/gi, '$1D');
  return t.charAt(0).toUpperCase() + t.slice(1);
}
// the map views come as two files (plots3d.map_views_pair): map_views.png = the map not masked with the mask's outline,
// map_views_masked.png = the map x the mask. One card / picture shows them with a "Not masked | In mask" switch (only
// when both exist), the choice remembered for every page (localStorage celeris-mapviews-masked)
const MV_KEY = 'celeris-mapviews-masked';
const mvMasked = () => { try { return localStorage.getItem(MV_KEY) === '1'; } catch (e) { return false; } };
const mvIsMasked = f => /(^|_)map_views_masked\.png$/.test(f.path);
// a masked map views figure whose not-masked partner is there: shown in that one's card (its switch), never alone
const mvPaired = (j, f) => mvIsMasked(f) && j.files.some(x => x.path === f.path.replace(/map_views_masked\.png$/, 'map_views.png'));
// the masked partner of a map_views.png among the job's files, or null
const mvPartner = (j, f) => /(^|_)map_views\.png$/.test(f.path) ? (j.files.find(x => x.path === f.path.replace(/map_views\.png$/, 'map_views_masked.png')) || null) : null;
// the file shown for a map views figure: its masked partner when the user chose In mask and there is one
const mvShown = (j, f) => { const m = mvPartner(j, f); return m && mvMasked() ? m : f; };
const mvSwitch = idx => `<span class="seg mapviews-switch" role="group" aria-label="map views"><button data-mv="0" data-mvi="${idx}" class="${mvMasked() ? '' : 'on'}" title="the map as it is (not masked), with the mask's outline">Not masked</button><button data-mv="1" data-mvi="${idx}" class="${mvMasked() ? 'on' : ''}" title="the map multiplied by the job's mask, with its outline">In mask</button></span>`;
// a model's map.mrc and map_nomask.mrc (classNN_ too) among the job's files, given either: {plain, masked} paths, or
// null. Only for a job whose map views come as a pair (map_views_masked.png): the figures decide that map_nomask.mrc
// is a map before masking (plots3d.masked_already - in older jobs Refine3D / HeteroRefine / InitialModel wrote it
// x the solvent mask, and their strip must not offer it as "Not masked")
function mvStripPair(j, f) {
  const m = (f && f.path || '').match(/^(.*?)map(_nomask)?\.mrc$/);
  if (!m || !/(^|[_/])(class\d+_)?$/.test(m[1]) || !j.files.some(x => /(^|_)map_views_masked\.png$/.test(x.path))) return null;
  const plain = m[1] + 'map_nomask.mrc', masked = m[1] + 'map.mrc';
  return j.files.some(x => x.path === plain) && j.files.some(x => x.path === masked) ? {plain, masked} : null;
}
// every view that shows the map views (the strip under the map, the figure cards) registers a redraw: one switch
// changes them all (entries whose element has left the page are dropped)
// (one per element: a page drawn again into the same element replaces its entry, null removes it)
const mvViews = new Map();
function mvWatch(el, redraw) { if (redraw) mvViews.set(el, redraw); else mvViews.delete(el); }
function mvSet(masked) {
  if (masked === mvMasked()) return;
  try { localStorage.setItem(MV_KEY, masked ? '1' : '0'); } catch (e) {}
  document.querySelectorAll('.mapviews-switch button').forEach(x => x.classList.toggle('on', (x.dataset.mv === '1') === masked));
  for (const [el, redraw] of [...mvViews]) { if (!el.isConnected) { mvViews.delete(el); continue; } try { redraw(); } catch (e) {} }
}
function figCards(p, figs, j, pre, sections = false) {
  // a masked map views figure goes into its pair's card (the switch), not into one of its own
  figs = figs.filter(f => !mvPaired(j, f));
  const hasJson = f => /\.png$/.test(f.path) && j.files.some(x => x.path === f.path.replace(/\.png$/, '.plot.json'));
  const base = f => f.path.split('/').pop().replace(/^j\d+_/, '').replace(/\.(png|gif)$/, '');
  const secs = [...FIGSECTIONS.map(([n]) => [n, []]), ['More', []]], fold = n => n === 'Progress' && j.status === 'finished';
  const bySection = sections && !['Modes3D'].includes(j.type);       // Modes3D's figures are all about its modes: one group
  figs.forEach((f, i) => { const k = bySection ? FIGSECTIONS.findIndex(([, re]) => re.test(base(f))) : -1; secs[k < 0 ? secs.length - 1 : k][1].push(i); });
  const used = secs.filter(([, is]) => is.length).sort((a, b) => fold(a[0]) - fold(b[0]));
  const card = i => `<div class="fig" id="${pre}card${i}"><div class="bar"><span>${esc(figLabel(base(figs[i])))}</span><span class="row">
      ${mvPartner(j, figs[i]) ? mvSwitch(i) : ''}<button class="grow" data-g="${i}" title="show this figure across the whole width (click again: back)" aria-label="enlarge">⤢</button>
      ${hasJson(figs[i]) ? `<span class="seg"><button data-i="${i}" data-m="live" class="${interactive ? 'on' : ''}">Interactive</button><button data-i="${i}" data-m="img" class="${interactive ? '' : 'on'}">Image</button></span>` : ''}</span></div>
      <div class="plot" id="${pre}fig${i}"></div></div>`;
  p.innerHTML = sections ? used.map(([n, is]) => used.length > 1 && fold(n)
    ? `<details class="figsec"><summary><h3>${esc(n)}</h3> <span class="muted">${is.length === 1 ? '1 figure' : is.length + ' figures'} of how the job ran</span></summary><div class="figs">${is.map(card).join('')}</div></details>`
    : `<section class="figsec">${used.length > 1 ? `<h3>${esc(n)}</h3>` : ''}<div class="figs">${is.map(card).join('')}</div></section>`).join('')
    : (() => {                                         // the results grid: the same fold, at its end
      const how = figs.map((f, i) => i).filter(i => fold((FIGSECTIONS.find(([, re]) => re.test(base(figs[i]))) || [])[0]));
      const rest = figs.map((f, i) => i).filter(i => !how.includes(i));
      return !rest.length || !how.length ? figs.map((f, i) => card(i)).join('')
        : rest.map(card).join('') + `<details class="figsec figrun"><summary><h3>Progress</h3> <span class="muted">how the job ran</span></summary><div class="figs">${how.map(card).join('')}</div></details>`;
    })();
  const el = id => p.querySelector('#' + pre + id);
  // a figure much wider than tall, or a large multi-panel one (Sharpen's postprocess: 13 x 8.4 in, five panels whose
  // titles overlapped at half width), takes the row
  // (a figure kept whole for its row labels, a grid of pictures, takes the row from 9 inches: half a row read at 6 px)
  const size = (i, ratio, inches = 0, grid = false) => { const c = el('card' + i); if (c) c.classList.toggle('wide', ratio > 1.9 || inches >= 11 || grid && inches >= 9); };
  p.querySelectorAll('button.grow').forEach(b => b.onclick = () => {
    const c = el('card' + b.dataset.g), big = c.classList.toggle('big');
    b.textContent = big ? '⤡' : '⤢';
    if (hasJson(figs[+b.dataset.g]) && interactive) draw(+b.dataset.g, true);   // a live plot is drawn for its width
  });
  const draw = async (i, live) => {
    const f = mvShown(j, figs[i]), box = el('fig' + i); if (!box) return;
    if (live && hasJson(f)) {
      box.innerHTML = '<p class="muted" style="padding:14px">drawing…</p>';
      try {
        const spec = await (await fetch(file(f.path.replace(/\.png$/, '.plot.json')))).json();
        size(i, spec.width / spec.height, spec.width, CelerisPlots.words(spec).side.length > 0); box.innerHTML = '';
        if (CelerisPlots.lacksMarks(spec, f.path)) {       // (an older job: its figure data lack some marks, the picture has them all)
          box.classList.remove('pboard');
          box.innerHTML = `<img loading="lazy" src="${file(f.path)}" alt="${esc(f.path)}"><p class="muted fnote">The saved picture: the interactive data of this older figure leave out some of its marks.</p>`; return;
        }
        if (angDist(box, await angSpec(spec, j, f), j, f)) return;      // an angular distribution: drawn by the page (web/angdist.js)
        // a figure of several plots: a board of cards across the row (each plot at a card's width), else drawn whole
        if (await CelerisPlots.board(box, spec, THEME(), {cardHeight: 380})) { const c = el('card' + i); if (c) c.classList.add('wide', 'boarded'); return; }
        box.classList.remove('pboard');
        // drawn whole: at most 0.7 of the window tall (MaskCreate's six sections at the page's width were 750 px), unless enlarged
        const c = el('card' + i), big = c && c.classList.contains('big');
        await CelerisPlots.render(box, spec, THEME(), big ? {} : {maxHeight: Math.max(360, Math.min(640, 0.7 * (window.innerHeight || 900)))});
      } catch (e) { box.innerHTML = `<img src="${file(f.path)}" alt=""><p class="muted">${esc(e.message)}</p>`; }
    } else {
      box.classList.remove('pboard'); const c = el('card' + i); if (c) c.classList.remove('boarded');
      box.innerHTML = `<img loading="lazy" src="${file(f.path)}" alt="${esc(f.path)}">`;
      const im = box.querySelector('img'); im.onload = () => size(i, im.naturalWidth / im.naturalHeight, im.naturalWidth / 110);
    }
  };
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.unobserve(e.target); draw(+e.target.id.slice(pre.length + 3), interactive); } }), {rootMargin: '300px'});
  figs.forEach((f, i) => io.observe(el('fig' + i)));
  p.querySelectorAll('.mapviews-switch button').forEach(b => b.onclick = () => mvSet(b.dataset.mv === '1'));
  mvWatch(p, p.querySelector('.mapviews-switch') && (() => p.querySelectorAll('.mapviews-switch').forEach(s => draw(+s.querySelector('button').dataset.mvi, interactive))));
  p.querySelectorAll('.seg button[data-i]').forEach(b => b.onclick = () => {
    const live = b.dataset.m === 'live';
    interactive = live; try { localStorage.setItem('celeris-interactive', live ? '1' : '0'); } catch (e) {}
    b.parentNode.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    draw(+b.dataset.i, live);
  });
}
async function followLog(name, offset) {
  clearTimeout(logTimer);
  if (current !== name || !$('#log')) return;
  let d;
  try { d = await api(`/api/project/log?job=${encodeURIComponent(name)}&offset=${offset}`); } catch (e) { return; }
  if (current !== name || !$('#log')) return;
  const pre = $('#log'), atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
  pre.textContent += d.text || (offset ? '' : 'No run log for this job.');
  if (atEnd) pre.scrollTop = pre.scrollHeight;
  if (d.status === 'running') logTimer = setTimeout(() => followLog(name, d.offset), 3000);
}

// ------------------------------------------------------------------ new job, report, open
// New job: the list of every job type is open by default (it should not be hidden behind a click); a user who
// folds it keeps it folded (remembered in this browser only)
const JTALL_KEY = 'celeris.newjob.alltools';
function jtallOpen() {
  try { return localStorage.getItem(JTALL_KEY) !== 'closed'; } catch (e) { return true; }
}
async function loadTypes() {
  try { types = Object.fromEntries((await api('/api/project/jobtypes')).map(t => [t.type, t])); } catch (e) {}
  try { VALUE_SOURCES = await api('/api/project/value_sources'); } catch (e) {}
  // a page of its own (valuesPage), listed with the jobs
  const c2 = types.Class2D || {};
  types.SelectValues = {type: 'SelectValues', name: 'Select particles by their values', group: c2.group || '2D', order: (c2.order ?? 7) + 0.5,
    blurb: 'Keep the particles whose pick score, defocus, CTF fit, class probability, … are in the ranges you set, or inside regions drawn on 2D plots of any two values',
    needs: 'Particles', inputs: [{name: 'source', types: VALUE_SOURCES}]};
}
// New job: every job type by processing stage (uimeta.py: plain names, what each needs), then its form - the
// inputs, the few settings most runs change, and the rest folded away by topic
// ---- user-guide links: docs/guide-*.md served at /docs/<name>; a job type's section comes with the job types
// (mdpage.GUIDE_FOR / HELICAL via uimeta.annotate). No type: the pipeline guides (New job page).
const GUIDE_PAGES = [['guide-tutorial', 'Tutorials'], ['guide-spa', 'Single particle'], ['guide-negative-stain', 'Negative stain'], ['guide-helical', 'Helical'], ['guide-sta', 'Tomography / STA'], ['guide-shared', 'Shared jobs']];
function guideLinks(type, params) {
  const a = (h, txt, tip) => `<a class="guidelink" href="${esc(h)}" target="_blank" rel="noopener" title="${esc(tip)}">${esc(txt)}</a>`;
  if (!type) return `<span class="guidelinks">Guides: ${GUIDE_PAGES.map(([g, n]) => a('/docs/' + g, n, 'user guide: ' + n)).join(' · ')}`
    + ` · ${a('/docs/wiki', 'How it works (wiki)', 'how cryo-EM processing works: the math and code behind every job')}`
    + ` · ${a('/docs/job-connections', 'Job connections', 'which jobs each input takes, and why others are refused: a matrix and a flow graph')}</span>`;
  const t = types[type] || {}, p = params || {};
  const helical = [].concat(p.helical_rise_a).some(x => +x > 0) || +p.filament_width_a > 0 || p.one_way === true;   // (HeteroRefine: a rise per class)
  const h = (helical && t.guide_helical) || t.guide;
  return (h ? ' ' + a(h, 'Guide', 'how to run this job: its section of the user guide') : '')
    + (t.wiki ? ' ' + a(t.wiki, 'How it works', 'the math and the code behind this job (wiki)') : '');
}
// when to run a job type and when not to (jobguide.py via uimeta.annotate `when`): one folded block under the form's
// header; whether it is open is remembered for every form (localStorage celeris-form-when)
const WHEN_ROWS = [['use_when', 'Use when'], ['skip_when', 'Skip when'], ['before', 'Before'], ['after', 'After'], ['pitfalls', 'Pitfalls']];
function whenHtml(w) {
  if (!w || !w.use_when) return '';
  let open = false;
  try { open = localStorage.getItem('celeris-form-when') === '1'; } catch (e) { /* the state is only a convenience */ }
  const md = s => esc(s).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*([^*]+)\*/g, '<i>$1</i>');
  return `<details class="jwhen"${open ? ' open' : ''}><summary>When to use / when not to</summary><dl>${WHEN_ROWS.filter(([k]) => w[k]).map(([k, l]) => `<dt>${l}</dt><dd>${md(w[k])}</dd>`).join('')}</dl></details>`;
}
// usable as an input: finished, on its way, or a stopped / failed movie job that kept what it made (micrographs, picks,
// particles so far: the server's `kept`, scheduler.stopped_kept - a live MotionCtf stopped when the collection is over)
const usableJobs = () => jobs.filter(x => ['finished', 'queued', 'waiting', 'running', 'suspended'].includes(x.status) || x.kept);
// a job-number setting's chooser (Pick templates: uimeta.MAP_JOBS) leaves out a finished Helical symmetry job that holds
// no map: it searched none (segments only), so its summary has no best family (rise_a) - jobinputs._optional_held
const noMapHeld = x => x.type === 'HelicalSymmetry' && x.status === 'finished' && typeof (x.summary || {}).rise_a !== 'number';
// what a setting's 0 (a number) or empty value (a text) means, from its help ("0: no limit", "Empty: every protein
// component with a sequence"): shown beside the box while it holds that value, so 0 is not read as a number of zero
function zeroMeaning(f) {
  const h = String(f.help || ''), num = f.kind === 'int' || f.kind === 'float';
  const m = num ? h.match(/(?:^|[\s(;,])0\s*[:=]\s*/) : h.match(/\b[Ee]mpty\s*[:=]\s*/);
  if (!m) return '';
  // to the end of its clause: a ";", a full stop (not a decimal point), or the ")" that closes "(0: ...)"
  let t = h.slice(m.index + m[0].length), depth = 0, k = 0;
  for (; k < t.length; k++) {
    const c = t[k];
    if (c === ';' || (c === '.' && !/\d/.test(t[k + 1] || ''))) break;
    if (c === '(') depth++;
    if (c === ')') { if (!depth) break; depth--; }
  }
  t = t.slice(0, k);
  if (depth) t = t.slice(0, t.lastIndexOf('('));     // (an aside cut short: left out)
  t = t.trim().replace(/[\s,"':(-]+$/, '');
  if (t.length < 2) return '';
  if (t.length > 64) t = t.slice(0, 62).replace(/\s+\S*$/, '') + '…';
  return (num ? '0 → ' : 'empty → ') + t;
}
const blankish = (num, v) => num ? v !== '' && v != null && +v === 0 : v == null || (Array.isArray(v) ? !v.length : String(v).trim() === '');
for (const ev of ['input', 'change']) document.addEventListener(ev, e => {
  const el = e.target;
  if (!el || !el.id || !el.id.startsWith('f_')) return;
  const tag = document.querySelector(`.zeromeans[data-for="${CSS.escape(el.id)}"]`);
  if (tag) tag.hidden = !blankish(el.type === 'number', el.value);
}, true);
// after: a job (any status) - only the job types that take it as an input, with it as that input (scheduling ahead)
function jobPicker(after = null) {
  const from = current && jobs.find(j => j.name === current);
  current = null; renderList();
  const all = Object.values(types).sort((a, b) => (a.order ?? 99) - (b.order ?? 99))
    .filter(t => !t.hidden && (!after || (t.inputs || []).some(i => i.types.includes(after.type))));   // (hidden: uimeta.HIDDEN)
  if (!all.length) { $('#main').innerHTML = '<div class="empty err">The server did not send job types.</div>'; return; }
  const have = t => (t.inputs || []).filter(i => !i.optional).every(i => usableJobs().some(x => i.types.includes(x.type)));
  const groups = [];
  all.forEach(t => { const g = t.group || 'Other'; let e = groups.find(x => x[0] === g); if (!e) groups.push(e = [g, []]); e[1].push(t); });
  const context = typeof overviewContext !== 'undefined' && overviewContext?.root === PROJECT ? overviewContext.target : 0;
  const last = after || from || jobs.find(j => j.id === context);
  // a card is a click target of its own (opens the form); for the keyboard its name is the button (a More button inside
  // a role=button card was a control inside a control); its More button unfolds just its description
  const card = t => `<div class="jt ${have(t) ? '' : 'later'}" data-t="${esc(t.type)}">${icon(t.type)}
      <button type="button" class="jtn jtgo" aria-describedby="jtneed-${esc(t.type)}">${esc(t.name || t.type)}${t.maturity === 'experimental' ? ` <span class="jtlevel" title="${esc(t.maturity_why || '')}">experimental</span>` : ''}</button><span class="jtb">${esc(t.blurb || t.title || '')}</span>
      <span class="jtneed" id="jtneed-${esc(t.type)}">${have(t) ? esc(t.needs || '') : 'Needs ' + esc((t.needs || '').replace(/^\w/, c => c.toLowerCase()))}</span>
      ${t.blurb || t.title ? '<button class="jtmore quiet" aria-expanded="false">More</button>' : ''}</div>`;
  const aname = after ? `${(types[after.type] || {}).name || after.type} ${after.name.slice(0, 3)}` : '';
  $('#main').innerHTML = `<div class="head"><div class="title"><h1>${after ? 'Schedule after ' + esc(aname) : 'New job'}</h1><div class="sub">${after
      ? (after.status === 'finished' ? 'The jobs that take it as their input.' : `It is ${esc(keyText(after))}: the job you add is queued now and runs when it has finished.`)
      : 'Pick what to do next. Greyed jobs need an earlier step first.'}${after ? '' : ' ' + guideLinks()}</div></div>
      <div></div><div class="acts"><button id="jtdesc" class="quiet" aria-pressed="false">Show descriptions</button><input id="jtq" placeholder="Search, e.g. refine, mask, picking" style="width:280px" aria-label="search job types"></div></div>
    <div class="pane jtpane" style="padding-top:2px">
      <section class="jtg" id="picker-next" hidden><h3>Next</h3><div class="jts" id="picker-suggestions"></div></section>
      <div class="jtgoals" aria-label="browse tools by goal">${[['', 'All tools'], ['Movies & micrographs', 'Process movies'], ['3D', 'Reconstruct particles'], ['Maps', 'Improve a map'], ['Variability', 'Explore heterogeneity'], ['Atomic models', 'Build or refine a model'], ['Tomography', 'Tomography']].map(([g, title]) => `<button data-goal="${g}">${title}</button>`).join('')}</div>
      <details class="jtall" id="jtall" ${jtallOpen() ? 'open' : ''}><summary>All tools · ${all.length}</summary>
      ${groups.map(([g, ts]) => `<section class="jtg" data-group="${esc(g)}"><h3>${esc(g)}</h3><div class="jts">${ts.map(card).join('')}</div></section>`).join('')}</details></div>`;
  const jtallEl = $('#jtall');        // remember a fold of the job list (open by default)
  if (jtallEl) jtallEl.addEventListener('toggle', () => {
    try { localStorage.setItem(JTALL_KEY, jtallEl.open ? 'open' : 'closed'); } catch (e) {}
  });
  const open = b => {
    if (!after) return jobForm(b.dataset.t);
    const inp = (types[b.dataset.t].inputs || []).find(i => i.types.includes(after.type));
    jobForm(b.dataset.t, {[inp.name]: after.id, __from: after.id});
  };
  document.querySelectorAll('.jtpane .jt').forEach(b => {
    b.onclick = e => { if (!e.target.closest('.jtmore')) open(b); };
  });
  document.querySelectorAll('.jtmore').forEach(m => m.onclick = e => {
    e.stopPropagation();
    const c = m.closest('.jt'), on = !c.classList.contains('open');
    c.classList.toggle('open', on); m.textContent = on ? 'Less' : 'More'; m.setAttribute('aria-expanded', String(on));
  });
  // descriptions folded by default (a card's More shows its own); the choice is remembered
  const pane = document.querySelector('.jtpane'), db = $('#jtdesc');
  const setDesc = on => { pane.classList.toggle('jtdesc-on', on); db.textContent = on ? 'Hide descriptions' : 'Show descriptions';
    db.setAttribute('aria-pressed', String(on)); try { localStorage.setItem('celeris-jtdesc', on ? '1' : '0'); } catch (e) {} };
  let descOn = false; try { descOn = localStorage.getItem('celeris-jtdesc') === '1'; } catch (e) {}
  setDesc(descOn);
  db.onclick = () => setDesc(!pane.classList.contains('jtdesc-on'));
  let goal = '';
  const filter = () => {
    const q = $('#jtq').value.trim().toLowerCase();
    if (q || goal) $('#jtall').open = true;
    pane.querySelectorAll('.jt[data-t]').forEach(b => { const t = types[b.dataset.t]; b.style.display = (!goal || t.group === goal) && (!q || `${t.type} ${t.name} ${t.blurb} ${t.group}`.toLowerCase().includes(q)) ? '' : 'none'; });
    pane.querySelectorAll('.jtg[data-group]').forEach(g => g.style.display = [...g.querySelectorAll('.jt')].some(b => b.style.display !== 'none') ? '' : 'none');
    pane.querySelectorAll('[data-goal]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.goal === goal)));
  };
  $('#jtq').oninput = () => { goal = ''; filter(); };
  pane.querySelectorAll('[data-goal]').forEach(b => b.onclick = () => { goal = b.dataset.goal; $('#jtq').value = ''; $('#jtall').open = true; filter(); });
  const recommend = async () => {
    let source = last;
    if (!source) {
      try {
        const d = await api('/api/project/overview' + (typeof homeTarget === 'function' && homeTarget() ? '?target=' + homeTarget() : ''));
        source = jobs.find(j => j.id === d.target);
      } catch (e) { return; }
    }
    if (!source) return;
    // the job page's Next and short menu, here with their reasons (the menu shows names only)
    const sug = nextShort((await suggestionsFor(source, NEXT_LIMIT)).filter(shownSuggestion));
    if (!pane.isConnected || !sug.length) return;
    const section = pane.querySelector('#picker-next');
    section.hidden = false;
    section.querySelector('h3').textContent = 'Next after ' + source.name.slice(0, 3) + ' · ' + jobTypeName(source.type);
    const box = pane.querySelector('#picker-suggestions'); box.innerHTML = suggestionCards(sug);
    box.querySelectorAll('[data-suggestion]').forEach(b => b.onclick = () => openSuggestion(sug[+b.dataset.suggestion], source));
  };
  recommend();
  $('#jtq').focus();
  if (!after && window.CelerisWorkflows) CelerisWorkflows.pickerSection(document.querySelector('.jtpane'));   // web/workflows.js
  if (!after && window.CelerisExemplarOpen) CelerisExemplarOpen.pickerCard(document.querySelector('.jtpane'));   // web/exemplaropen.js
}
// Select particles by their values (filtersel.py): any particle job's numbers as histograms, ranges dragged on them
// (every job type with particles and numbers: filtersel.source_types, from the server; this list until it answers)
const EXTRACT_ALIGNED = ['Class2D', 'InitialModel', 'Refine3D', 'LocalRefine', 'HeteroRefine', 'Class3D', 'ModeMaps', 'VolumeTools'];   // pipeline.ALIGN_TYPES
let VALUE_SOURCES = ['Extract', 'Polish', 'CtfRefine', 'Subtract', 'SubParticles', 'Select', 'Class2D', 'ImportParticles'];
// gate: {rules, regions, invert}: choose the live particle filter's (onSave: a form's ranges, no regions);
// start: {rules, regions, invert} of a Select job made by values, to change into a new one
async function valuesPage(source, gate = null, start = null) {
  current = null; renderList();
  // finished jobs, and the one asked for even while it runs (the Live particle filter: the live Extract's particles)
  const srcs = jobs.filter(x => (x.status === 'finished' || x.name === source) && VALUE_SOURCES.includes(x.type)).sort((a, b) => b.id - a.id);
  if (!srcs.length) { $('#main').innerHTML = '<div class="empty"><h1>No particles yet</h1><p>Extract particles first.</p></div>'; return; }
  source = source || srcs[0].name;
  $('#main').innerHTML = `<div class="jhead"><div class="title"><h1>Select particles by their values</h1>
      <div class="sub muted">${gate && gate.onSave ? 'drag across a histogram (or type the limits) to keep that range; every range applies' : 'draw boxes or lassos on the 2D plots, drag across a histogram (or type the limits) to keep that range; every range and region applies'}</div></div></div>
    <div class="vbar"><label>Particles of <select id="vsrc">${srcs.map(x => `<option value="${esc(x.name)}" ${x.name === source ? 'selected' : ''}>${esc(x.name)}</option>`).join('')}</select></label>
      <span id="vcount" class="vcount">loading…</span><span class="vtrack"><span id="vfill"></span></span>
      <input id="vlabel" placeholder="label (optional)" style="width:180px"><button id="vclear">Clear ranges</button><button class="go" id="vsave" disabled>Save selection</button></div>
    <div id="vplot"></div><div id="vgrid" class="vgrid2"></div>`;
  $('#vsrc').onchange = e => valuesPage(e.target.value, gate);
  if (gate) { $('#vsave').textContent = gate.onSave ? 'Use these ranges in the form' : 'Use as the live particle filter'; $('#vlabel').style.display = 'none';
    $('.jhead h1').textContent = gate.title || 'Live particle filter: particles kept by their values'; }
  if (gate && gate.onCancel) {                                     // (a form waits: its Back keeps what it had)
    const b = document.createElement('button'); b.className = 'quiet'; b.textContent = '← Back to the form'; b.onclick = gate.onCancel;
    $('.vbar').prepend(b);
  }
  let d;
  try { d = await api('/api/project/values?job=' + encodeURIComponent(source)); }
  catch (e) { $('#vgrid').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  if (d.sampled) $('.jhead .sub').textContent += ` (histograms drawn from ${d.sampled.toLocaleString()} random particles of ${d.n.toLocaleString()}; the counts kept are of all of them)`;
  const rules = {};                                          // col -> {min, max}
  const init = gate || start || {};
  (init.rules || []).forEach(r => { rules[r.col] = {min: r.min, max: r.max}; });
  const rs = () => Object.entries(rules).filter(([, r]) => r.min != null || r.max != null).map(([col, r]) => ({col, min: r.min ?? null, max: r.max ?? null}));
  // the 2D plots (web/valueplot.js): regions drawn on them, linked; the ranges below apply to them too (not for a
  // form's ranges: those are text rules, without regions)
  const has = n => d.columns.some(c => c.name === n);
  const vp = window.CelerisValuePlot && window.CelerisPlots && !(gate && gate.onSave) ? CelerisValuePlot.mount($('#vplot'), {job: source,
    columns: d.columns, n: d.n, api, theme: THEME(), rules: rs, regions: (init.regions || []).filter(r => has(r.x) && has(r.y)),
    invert: !!init.invert, onChange: () => recount()}) : null;
  const regs = () => vp ? vp.regions() : [], inv = () => !!(vp && vp.invert());
  const fmtv = (c, v) => v == null ? '' : c.integer ? String(Math.round(v)) : String(+(+v).toPrecision(4));
  $('#vgrid').innerHTML = d.columns.map((c, i) => `<div class="vcard vcol" data-i="${i}"><div class="vch"><b>${esc(c.label)}</b>
      <span class="muted">${fmtv(c, c.min)} – ${fmtv(c, c.max)}</span></div>
      <svg class="vh" viewBox="0 0 400 90" preserveAspectRatio="none" data-i="${i}" aria-label="histogram of ${esc(c.label)}"></svg>
      <div class="vlim"><input type="number" step="any" data-i="${i}" data-b="min" placeholder="min"><span class="muted">to</span>
        <input type="number" step="any" data-i="${i}" data-b="max" placeholder="max"><button class="vx" data-i="${i}" title="no limit on this value">×</button></div></div>`).join('');
  let selHist = {};                                          // value -> the selected particles per bin (with regions)
  const draw = i => {
    const c = d.columns[i], r = rules[c.name] || {}, m = Math.max(...c.counts, 1), w = 400 / c.counts.length;
    const inR = k => { const x0 = c.lo + (c.hi - c.lo) * k / c.counts.length, x1 = x0 + (c.hi - c.lo) / c.counts.length;
      return (r.min == null || x1 > r.min) && (r.max == null || x0 < r.max); };
    const bar = (n, k, fill) => `<rect x="${(k * w + 0.5).toFixed(1)}" y="${(88 - 86 * Math.sqrt(n / m)).toFixed(1)}" width="${(w - 1).toFixed(1)}" height="${(86 * Math.sqrt(n / m)).toFixed(1)}" fill="${fill}"/>`;
    const sh = regs().length ? selHist[c.name] : null;          // regions drawn: the selected share of each bin over all
    $(`svg.vh[data-i="${i}"]`).innerHTML = sh ? c.counts.map((n, k) => bar(n, k, css('--axis'))).join('') + sh.map((n, k) => n ? bar(n, k, css('--s1')) : '').join('')
      : c.counts.map((n, k) => bar(n, k, (r.min == null && r.max == null) || inR(k) ? css('--s1') : css('--axis'))).join('');
    document.querySelectorAll(`.vlim input[data-i="${i}"]`).forEach(inp => { if (document.activeElement !== inp) inp.value = fmtv(c, r[inp.dataset.b]); });
    $(`.vcol[data-i="${i}"]`).classList.toggle('on', r.min != null || r.max != null);
  };
  let timer = null;
  const recount = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      if (!$('#vsave')) return;                              // (the page was left meanwhile: a form's ranges taken back)
      $('#vsave').disabled = !rs().length && !regs().length && !gate;
      if (vp) vp.refresh();
      try {
        const q = await api('/api/project/filter', {job: source, rules: rs(), regions: regs(), invert: inv()});
        if (!$('#vcount')) return;
        $('#vcount').innerHTML = `<b>${q.kept.toLocaleString()}</b> of ${q.total.toLocaleString()} particles kept (${(100 * q.kept / Math.max(q.total, 1)).toFixed(1)}%)` + (q.missing ? ` <span class="warn">· not in this source: ${esc(q.missing.join(', '))} (not applied in this count)</span>` : '');
        $('#vfill').style.width = (100 * q.kept / Math.max(q.total, 1)).toFixed(1) + '%';
      } catch (e) { $('#vcount').textContent = e.message; }
      if (vp && (regs().length || Object.keys(selHist).length)) {   // the histograms: the selected particles in each
        try { selHist = regs().length ? (await api('/api/project/valueplot/hist1d', {job: source, rules: rs(), regions: regs(), invert: inv()})).counts : {}; }
        catch (e) { selHist = {}; }
        if ($('#vgrid')) d.columns.forEach((c, i) => draw(i));
      }
    }, 200);
  };
  d.columns.forEach((c, i) => {
    draw(i);
    const svg = $(`svg.vh[data-i="${i}"]`);
    // position along the histogram (0-1); within 2 % of an edge: open on that side (the bins span 0.1-99.9 %)
    const frac = ev => { const b = svg.getBoundingClientRect(); return Math.min(1, Math.max(0, (ev.clientX - b.left) / b.width)); };
    const val = f => c.lo + (c.hi - c.lo) * f;
    let x0 = null;
    svg.onpointerdown = ev => { x0 = frac(ev); svg.setPointerCapture(ev.pointerId); };
    svg.onpointermove = ev => {
      if (x0 == null) return;
      const a = Math.min(x0, frac(ev)), z = Math.max(x0, frac(ev));
      rules[c.name] = {min: a <= 0.02 ? null : val(a), max: z >= 0.98 ? null : val(z)};
      draw(i);
    };
    svg.onpointerup = ev => {                                // a click without a drag: no limit on this value
      if (x0 == null) return;
      if (Math.abs(frac(ev) - x0) < 0.005) delete rules[c.name];
      x0 = null; draw(i); recount();
    };
  });
  document.querySelectorAll('.vlim input').forEach(inp => inp.onchange = () => {
    const c = d.columns[+inp.dataset.i], r = rules[c.name] = rules[c.name] || {};
    r[inp.dataset.b] = inp.value === '' ? null : +inp.value;
    draw(+inp.dataset.i); recount();
  });
  document.querySelectorAll('.vx').forEach(b => b.onclick = () => { delete rules[d.columns[+b.dataset.i].name]; draw(+b.dataset.i); recount(); });
  $('#vclear').onclick = () => { Object.keys(rules).forEach(k => delete rules[k]); d.columns.forEach((c, i) => draw(i)); recount(); };
  $('#vsave').onclick = async () => {
    $('#vsave').disabled = true;
    if (gate && gate.onSave) return gate.onSave(rs());            // a form's ranges (ParticleSets): back to it
    if (gate) {
      // the filter runs with its new rules (a filter with rules that is not running holds 2D back): every 2D round
      // from the next one on takes only the particles that pass
      try { await api('/api/project/session', {stage: 'gate', state: 'running', options: {rules: rs(), regions: regs(), invert: inv()}}); return livePage('gate'); }
      catch (e) { alert(e.message); $('#vsave').disabled = false; return; }
    }
    try { const q = await api('/api/project/filter', {job: source, rules: rs(), regions: regs(), invert: inv(), save: true, label: $('#vlabel').value.trim()}); await load(); showJob(q.job); }
    catch (e) { alert(e.message); $('#vsave').disabled = false; }
  };
  recount();
}
// the ParticleSets form's ranges ("Keep values in ranges", rules as text: "score >= 0.2", "defocus 5000..25000") chosen
// on the histograms of its first input's particles; the form comes back with everything else as it was
const RULE_RE = /^\s*([A-Za-z_]\w*)\s*(?:(>=|<=)\s*(\S+)|\s(\S+?)\s*\.\.\s*(\S+))\s*$/;
function rulesFromText(s) {
  return String(s || '').split(/[,;]+/).map(x => x.match(RULE_RE)).filter(Boolean).map(m => m[2]
    ? {col: m[1], min: m[2] === '>=' ? +m[3] : null, max: m[2] === '<=' ? +m[3] : null} : {col: m[1], min: +m[4], max: +m[5]});
}
const ruleText = r => { const f = x => String(+(+x).toPrecision(6));
  return r.min != null && r.max != null ? `${r.col} ${f(r.min)}..${f(r.max)}` : r.min != null ? `${r.col} >= ${f(r.min)}` : `${r.col} <= ${f(r.max)}`; };
function particleSetsForm(t, params, edit) {
  const f = $('#f_rules');
  if (!f) return;
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'quiet'; b.textContent = 'Choose on histograms…'; b.style.marginTop = '4px';
  f.insertAdjacentElement('afterend', b);
  b.onclick = () => {
    const now = {};                                  // the form as it is: settings, then the inputs
    t.settings.forEach(s => { const el = $('#f_' + s.name); if (el) now[s.name] = s.kind === 'bool' ? el.checked : el.value; });
    Object.assign(now, inputValues(t, now));
    if ($('#flabel')) now.__label = $('#flabel').value;
    const first = (now.particles || [])[0], src = first && jobs.find(x => x.id === +String(first).split(':')[0]);
    if (!src) { $('#ferr').textContent = 'Add the particles first: the histograms are of their values.'; return; }
    const back = rules => jobForm('ParticleSets', rules ? Object.assign(now, {rules: rules.map(ruleText)}) : now, edit);
    valuesPage(src.name, {rules: rulesFromText(f.value), title: 'Join, split or filter particles: keep values in ranges',
                          onSave: rs => back(rs), onCancel: () => back(null)});
  };
}
// edit: the name of a queued / waiting job whose own settings the form changes (its inputs stay)
// the retired adaptive local filter: a job made with nu = true opens with local_reg (jobs.nu_renamed's rule; the
// form sends what it shows, so without this a copy of such a job ran with local_reg off)
const NU_RETIRED = ['nu', 'nu_strict', 'nu_objective', 'nu_bypass', 'nu_bypass_z', 'nu_bypass_judge', 'nu_mode',
  'nu_weighted', 'nu_fsc_weight', 'nu_awf', 'nu_ratio', 'nu_order', 'nu_shift', 'ref_denmod_order', 'ref_denmod_nu_shift'];
function nuRenamed(type, params) {
  if (!['Refine3D', 'Reconstruct', 'LocalRefine', 'Subtract'].includes(type) || !params || !('nu' in params)) return params;
  const p = {...params}, nu = p.nu;
  if (nu && !['false', 'False', 'no', 'off', '0'].includes(String(nu)) && !('local_reg' in p)) p.local_reg = true;
  for (const k of NU_RETIRED) delete p[k];
  return p;
}

// a job's parameters as its form shows them: a TomoPick / TomoHandPick made on a Denoise / TomoDewedge job has that job
// as its tomograms input (params.tomograms is the TomoReconstruct behind it; jobspec.input_refs does the same)
// a copy (the form of a job that cannot be edited) keeps poses the user named; poses the job found upstream of its
// particles are found again for the copy's inputs (named by the copy, they would no longer be checked at its run:
// jobinputs_apply.POSES_NAMED)
function copyParams(j) {
  const p = formParams(j);
  if (!p.poses_named && /^\d+(:\d+)?$/.test(String(p.poses ?? ''))) delete p.poses;   // (a job, not a setting)
  return p;
}

function formParams(j) {
  // the settings as the job's version reads them (/api/project/job `settings`: migrated, settings added since at the
  // job's values) over the stored parameters, which keep the inputs - so an edit or a copy keeps what the job did
  // (input_refs: /api/project/job's inputs as chosen where the params keep another job - a CtfRefine made from a
  // Select of a refinement's particles, a TomoExtract from a Select of tilt-stack particles: jobspec.input_refs, as a
  // rerun; from params.refine / params.picks the copy took every particle of the job behind)
  const p = {...(j.params || {}), ...(j.settings || {}), ...(j.input_refs || {})};
  return (j.type === 'TomoPick' || j.type === 'TomoHandPick') && p.tomograms_input ? {...p, tomograms: p.tomograms_input} : p;
}

// TomoPick's "Pick in" follows its tomograms input (tomo_pick.tomogram_source): a Denoise / TomoDewedge job sets its
// own kind (shown, not editable, with a note); an input that leaves such a job puts raw back - so the settings sent
// with a change of input (one /api/project/edit: scheduler.edit_job) agree with what make() decides
function tomoCopyForm(jobsNow) {
  const inp = $('#in_tomograms'), sel = $('#f_tomogram');
  if (!inp || !sel) return;
  const KIND = {Denoise: 'denoised', TomoDewedge: 'wedge_filled'};
  const note = document.createElement('div');
  note.className = 'help'; note.id = 'tomocopynote';
  sel.parentNode.insertBefore(note, sel.nextSibling);
  let wasCopy = null;
  const sync = () => {
    const id = parseInt(String(inp.value || '').split(':')[0], 10), j = jobsNow.find(x => x.id === id), k = j && KIND[j.type];
    if (k) {
      sel.value = k; sel.disabled = true;
      note.textContent = `Set by the input: ${j.name || String(j.id).padStart(3, '0')} holds the ${k === 'denoised' ? 'denoised' : 'wedge-filled'} copies of its Reconstruct tomograms job. To pick in other tomograms, choose another tomograms input.`;
    } else {
      if (wasCopy) sel.value = 'raw';
      sel.disabled = false; note.textContent = '';
    }
    wasCopy = !!k;
  };
  inp.addEventListener('change', sync);
  sync();
}

// Export particles of tomography particles (TomoExtract, TomoRefine3D, TomoReconstructParticle): RELION 5 files only,
// of the job as it is (exportjob.py) - the cryoSPARC formats, image-file and particle-choice settings and other poses
// are hidden while such a job is the input - reset to their defaults (the poses input cleared), so what is sent is what
// the export runs with - and the format is RELION (the other options disabled)
const TOMO_EXPORT = new Set(['TomoExtract', 'TomoRefine3D', 'TomoReconstructParticle']);
const TOMO_EXPORT_HIDDEN = ['stacks', 'relion_optics', 'rejected', 'classes', 'out_dir', 'precision', 'keep_mrc'];
function tomoExportForm(jobsNow, t) {
  const inp = $('#in_particles'), fmt = $('#f_format');
  if (!inp || !fmt) return;
  const rows = TOMO_EXPORT_HIDDEN.map(n => $('#f_' + n) && $('#f_' + n).closest('.fr')).filter(Boolean);
  const pin = $('#in_poses'), poses = pin && pin.closest('.fr');
  const reset = () => {                              // the hidden settings at their defaults, no other poses
    TOMO_EXPORT_HIDDEN.forEach(n => {
      const el = $('#f_' + n), f = ((t && t.settings) || []).find(x => x.name === n);
      if (!el || !f) return;
      if (f.kind === 'bool') { el.checked = !!f.default; if (el.nextElementSibling) el.nextElementSibling.textContent = el.checked ? 'on' : 'off'; }
      else el.value = Array.isArray(f.default) ? f.default.join(', ') : (f.default ?? '');
    });
    if (pin && pin.value) { pin.value = ''; pin.dispatchEvent(new Event('change', {bubbles: true})); }
  };
  const note = document.createElement('div');
  note.className = 'help'; note.id = 'tomoexportnote';
  fmt.parentNode.insertBefore(note, fmt.nextSibling);
  let was = null;
  const sync = () => {
    const id = parseInt(String(inp.value || '').split(/[,:]/)[0], 10), j = jobsNow.find(x => x.id === id);
    const tomo = !!(j && TOMO_EXPORT.has(j.type));
    [...rows, poses].filter(Boolean).forEach(r => { r.hidden = tomo; });
    [...fmt.options].forEach(o => { o.hidden = o.disabled = tomo && o.value !== 'relion'; });
    if (tomo) { fmt.value = 'relion'; reset(); note.textContent = 'Tomography particles are written as RELION 5 files of the job as it is (with the per-particle stacks a series extraction needs).'; }
    else { if (was) fmt.value = 'both'; note.textContent = ''; }
    was = tomo;
  };
  inp.addEventListener('change', sync);
  inp.addEventListener('input', sync);
  sync();
  const go = $('#frun');                             // (a preset or paste after the input was chosen: reset again)
  if (go) go.addEventListener('click', () => { if (was) { fmt.value = 'relion'; reset(); } }, true);
}

// What Save does to a job being edited (scheduler.edit_job's rule, said before it is made). A setting set to another
// job (a mask, templates, a network) counts as an input: the job is checked with it as at make and the queue runs it
// after that job. Live jobs: their session names them, so such a setting changes on the Live page (scheduler._input_plan)
function editNote(edit, ej, {inputsFixed, ended, endedInPlace}) {
  const n = esc(edit.slice(0, 3));
  const ref = 'a setting set to another job (a mask, templates, a network)';
  const used = jobs.filter(x => (x.inputs || []).includes(edit) && ['running', 'finished'].includes(x.status)).map(x => esc(x.name.slice(0, 3)));
  if (ej && (ej.params || {}).live) return `Job ${n} keeps its number and inputs: it is a Live session's job. New settings apply to it here; ${ref} changes its inputs - change that on the Live page (the stage's or node's ⚙), where a new job takes it.`;
  if (inputsFixed) return `Job ${n} keeps its number and inputs.${ended ? ' It runs again from the start; what its last run wrote goes to the project\'s Trash folder.' : ''}`;
  if (endedInPlace) return used.length
    ? `Job ${used.join(', ')} used what job ${n} made, so these inputs and settings make a new job; job ${n} stays as it is. New inputs and ${ref} are checked as when a job is made.`
    : `Job ${n} runs again from the start with these inputs and settings, under its number (jobs queued on it stay on it); what its last run wrote goes to the project's Trash folder. New inputs and ${ref} count the same: checked as when a job is made, and it runs after the job named. If a job after it took values from its inputs, it runs as a new job instead and job ${n} stays as it is.`;
  if (ended) return `New inputs, or ${ref}, make a new job with these inputs and settings; job ${n} stays as it is.`;
  if (used.length) return `New settings keep its number. Job ${used.join(', ')} used what its last run made, so new inputs or ${ref} are refused here: make a new job with them (Duplicate with changes…).`;
  return `New settings keep its number; new inputs, or ${ref}, make it again under a new number, checked as when a job is made (jobs queued on it follow, and it runs after the job named).`;
}

function jobForm(type, params = {}, edit = null) {
  if (!liveFormOpening) { liveReturn = null; liveStream = null; liveTemplate = false; }   // (not a Live stage's form: its
  liveFormOpening = false;                                                                // Save makes a job of its own)
  const stage = ['motion', 'pick', 'extract'].includes(liveReturn) ? liveReturn : undefined;
  // the version of the job this form shows (access.check_rev): another user's change since is refused, not overwritten
  const seenRev = edit ? ((typeof jobPayload !== 'undefined' && jobPayload.get(ofProject(edit))) || {}).edit_rev ?? (jobs.find(x => x.name === edit) || {}).rev : undefined;
  if (type === 'SelectValues') return valuesPage();
  params = nuRenamed(type, params);
  current = null; renderList();
  const t = types[type];
  if (!t) return jobPicker();
  const usable = usableJobs();
  const ej = edit ? jobs.find(x => x.name === edit) : null;
  // (a stopped / failed job's Edit and restart: its inputs change too - scheduler.edit_job runs it again with them, as
  // itself, or as a new job when another job used it)
  const ended = !!(ej && ['failed', 'cancelled'].includes(ej.status));
  // (types that resume or a job others used / took values from: new inputs make a new job - scheduler._restart_with_inputs)
  const endedInPlace = ended && !(types[ej.type] || {}).restart_copy;     // (scheduler.RESTART_COPY)
  const inputsFixed = !!edit && (!(ej && (ej.status === 'queued' || (ej.status === 'waiting' && type !== 'Select') || ended))
    || !!(ej && (ej.params || {}).live));         // (a Live stage's job: its session names it - inputs stay)
  const after = new Set(edit ? [edit] : []);          // a job being edited, and the jobs after it, are not its inputs
  for (let more = true; more;) { more = false; jobs.forEach(x => { if (!after.has(x.name) && (x.inputs || []).some(n => after.has(n))) { after.add(x.name); more = true; } }); }
  const opt = inp => {
    const ok = usable.filter(x => inp.types.includes(x.type) && !after.has(x.name)).sort((a, b) => b.id - a.id);
    // Extract: picks first and by default; the alignments it also takes (their particles, re-centred) apart
    const aligned = x => type === 'Extract' && inp.name === 'picks' && EXTRACT_ALIGNED.includes(x.type);
    // a tilt series (TomoReconstruct): the newest finished one, never a queued / running correction (jobinputs.prefill)
    const dflt = inp.kind === 'tilts' ? ok.find(x => x.status === 'finished')
      : ok.find(x => !leftOutSel(x) && !aligned(x)) || ok.find(x => !aligned(x)) || ok[0];        // a selection's rejected output: chosen by hand
    const pre = params[inp.name] != null ? Number(params[inp.name]) : edit || (inp.optional && inp.no_default) ? null : (dflt ? dflt.id : null);
    // a job the form was opened with (a copy's or an edit's input) that the list does not hold - ended without a
    // result, deleted, after the job edited: nothing is chosen in its place (the browser took the list's first job,
    // unseen), and the select says so (inputs.js pruneSelects: one the server refuses)
    const given = params[inp.name] != null && !['', '0', 'none'].includes(String(params[inp.name]));
    // (a running Live stream's Save keeps its inputs: only its settings change, livestream.py)
    const gone = given && !inputsFixed && !liveStream && !ok.some(x => x.id === pre);
    return (gone ? `<option value="" selected data-refused="1" data-ref="${esc(String(params[inp.name]))}">${esc(typeof refTitle === 'function' ? refTitle(String(params[inp.name])) : String(params[inp.name]))} cannot be used here: choose another job</option>` : '')
      + (inp.optional ? '<option value="">none</option>' : !ok.length ? '<option value="">no such job yet</option>'
      : pre == null && inp.kind === 'tilts' ? '<option value="" selected>choose a tilt series (none has finished yet)</option>' : '') +
      (() => { const o = x => `<option value="${x.id}" ${x.id === pre ? 'selected' : ''}>${x.final ? '★ ' : ''}${String(x.id).padStart(3, '0')} · ${esc((types[x.type] || {}).name || x.type)}${x.label ? ' · ' + esc(x.label) : ''}${x.status !== 'finished' ? ' (' + x.status + ')' : x.key ? ' · ' + esc(x.key) : ''}</option>`; const a = ok.filter(aligned);
        // starred jobs (marked final) first, in a group of their own
        const st = ok.filter(x => x.final && !aligned(x));
        return a.length ? `<optgroup label="Picks">${ok.filter(x => !aligned(x)).map(o).join('')}</optgroup><optgroup label="Aligned particles: only these, re-centred" data-aligned="1">${a.map(o).join('')}</optgroup>`
          : st.length && st.length < ok.length ? `<optgroup label="★ Starred (marked final)">${st.map(o).join('')}</optgroup><optgroup label="All jobs, newest first">${ok.filter(x => !x.final).map(o).join('')}</optgroup>` : ok.map(o).join(''); })();
  };
  const field = f => {
    const v = params[f.name] === undefined ? f.default : params[f.name], id = 'f_' + f.name;
    // (a structured value - SubtomoRefine's rounds, a list of round settings - is edited as JSON)
    if (f.multiline) return `<textarea id="${id}" rows="${f.rows || 4}" spellcheck="false">${esc(v !== null && typeof v === 'object' ? JSON.stringify(v, null, 1) : v ?? '')}</textarea>`;
    if (f.kind === 'bool') return `<label class="sw"><input type="checkbox" id="${id}" ${v ? 'checked' : ''}><span>${v ? 'on' : 'off'}</span></label>`;
    if (f.job_types && f.job_types.length) {
      const ok = usable.filter(x => f.job_types.includes(x.type) && !noMapHeld(x)).sort((a, b) => b.id - a.id);
      const cur = typeof v === 'number' ? v : null;
      if (cur !== null || !f.free) return `<select id="${id}"><option value="0">none</option>${ok.map(x => `<option value="${x.id}" ${x.id === cur ? 'selected' : ''}>${x.final ? '★ ' : ''}${String(x.id).padStart(3, '0')} · ${esc((types[x.type] || {}).name || x.type)}${x.label ? ' · ' + esc(x.label) : ''}</option>`).join('')}</select>`;
    }
    if (f.choices && Array.isArray(v)) return `<span class="checks" id="${id}">${f.choices.map(([cv, cl]) => `<label><input type="checkbox" value="${esc(cv)}" ${v.includes(cv) ? 'checked' : ''}> ${esc(cl)}</label>`).join('')}</span>`;
    if (f.name === 'gpus' && window.CelerisGpuPick) return CelerisGpuPick.html(id, v, f.choices);
    if (f.stack_options && window.CelerisStackFmt) return CelerisStackFmt.html(t, f, v, params);   // stackfmt.js: + dtype
    // (hidden_choices: rejected choices, uimeta.HIDDEN_CHOICES - offered only to a job that holds one, marked; a value
    // the list does not offer but the job reads, uimeta.ACCEPTS - an API spelling, ewald "positive": its own option)
    if (f.choices && !f.free) {
      const mw = String(v ?? '').trim().toLowerCase();  // (a word the setting stores as a choice, uimeta.MEANS)
      const sv = f.means && Object.prototype.hasOwnProperty.call(f.means, mw) ? f.means[mw] : v;
      const hid = (f.hidden_choices || []).filter(([cv]) => String(cv) === String(sv)).map(([cv, cl, why]) => [cv, `${cl} (hidden: ${why})`]);
      const all = f.choices.concat(hid);
      const offered = sv == null || sv === '' || all.some(([cv]) => String(cv) === String(sv));
      const alias = !offered && (f.accepts || []).map(x => String(x).toLowerCase()).includes(String(sv).toLowerCase());
      // a stored value this version does not offer (a retired method, seeds joint; "earlier": a job made before the
      // setting, jobspec.settings_as_stored): shown and kept, so a save without choosing another is refused - never
      // replaced unseen by the first choice
      const extra = alias ? [[sv, `${sv} (as given)`]]
        : !offered ? [[sv, `${sv === 'earlier' ? 'the earlier one' : sv} (not available in this version: choose another)`]] : [];
      return `<select id="${id}">${all.concat(extra).map(([cv, cl]) => `<option value="${esc(cv)}" ${String(cv) === String(sv) ? 'selected' : ''}>${esc(cl)}</option>`).join('')}</select>`;
    }
    const shown = Array.isArray(v) ? v.join(', ') : (v == null ? '' : v), num = f.kind === 'int' || f.kind === 'float';
    const list = f.choices ? `<datalist id="dl_${f.name}">${f.choices.map(([cv, cl]) => `<option value="${esc(cv)}">${esc(cl)}</option>`).join('')}</datalist>` : '';
    const inp = `<input ${num ? `type="number" step="${f.step || (f.kind === 'float' ? 'any' : '1')}"` : 'type="text"'} id="${id}" value="${esc(shown)}" ${list ? `list="dl_${f.name}"` : ''}>${list}`;
    const up = PATHFIELDS[f.name] && !num ? uploadKind(f.name, browseExt(type, f.name)) : '';
    return PATHFIELDS[f.name] && !num ? `<div class="pathin"${up ? ` data-upkind="${up}"` : ''}>${inp}<button type="button" data-browse="${f.name}" data-ext="${esc(browseExt(type, f.name))}">Browse…</button>${up ? uploadButton(up) : ''}</div>` : inp;
  };
  // a number whose 0 (a text whose empty value) means something - "0: no limit", "Empty: every component" in its help -
  // says so beside the box while it holds that value (zeroMeaning; the document's input / change listener keeps it)
  const means = f => { const m = zeroMeaning(f); if (!m || f.choices || f.job_types?.length || f.kind === 'bool' || f.multiline) return '';
    const v = params[f.name] === undefined ? f.default : params[f.name];
    return `<span class="zeromeans" data-for="f_${esc(f.name)}" ${blankish(f.kind === 'int' || f.kind === 'float', v) ? '' : 'hidden'}>${esc(m)}</span>`; };
  const row = f => `<div class="fr"><label for="f_${f.name}">${esc(f.label || f.name)}</label><div>${field(f)}${means(f)}<div class="help">${esc(f.help || '')}</div></div></div>`;
  // settings an input stands for (a list of maps, a class number of a "job:class" choice): kept, not shown
  const owned = inputOwnedFields(t);
  const maskFields = t.settings.filter(f => !owned.has(f.name) && f.kind === 'str' && (f.job_types || []).includes('MaskCreate'));
  const maskNames = new Set(maskFields.map(f => f.name));
  // (level 'hidden': a research option left off the form, uimeta.HIDDEN_SETTINGS - a copied job keeps its value)
  const hiddenSet = t.settings.filter(f => owned.has(f.name) || f.level === 'hidden').map(f => { const v = params[f.name] === undefined ? f.default : params[f.name];
    return `<input type="hidden" id="f_${esc(f.name)}" value="${esc(Array.isArray(v) ? v.join(', ') : v ?? '')}">`; }).join('');
  const inRow = i => inputRow(t, i, params, inputsFixed) || `<div class="fr ingroup"><label for="in_${esc(i.name)}">${esc(i.label || i.name)}${i.optional ? '' : ' *'}</label>
        <div>${inputRequirements(i)}<select id="in_${esc(i.name)}" ${inputsFixed ? 'disabled' : ''}>${i.kind === 'poses'
          ? posesOptions(i, usable.filter(x => i.types.includes(x.type) && !after.has(x.name)).sort((a, b) => b.id - a.id), params[i.name] == null ? '' : String(params[i.name]))
          : opt(i)}</select><div class="help">${esc(i.help || i.doc)}${typeof feedsLink === 'function' ? feedsLink(t, i) : ''}</div><div class="cpick" id="cp_${esc(i.name)}"></div></div></div>`;
  // (a setting drawn inside another's control - dtype in Particle stacks on disk, stackfmt.js - has no row)
  const inOther = f => !!(window.CelerisStackFmt && CelerisStackFmt.partOf(t, f));
  const basic = t.settings.filter(f => !owned.has(f.name) && !maskNames.has(f.name) && !inOther(f) && (f.level || 'basic') === 'basic'), adv = t.settings.filter(f => !owned.has(f.name) && !maskNames.has(f.name) && !inOther(f) && f.level === 'advanced');
  const secs = [];
  adv.forEach(f => { const g = f.section || 'Other'; let e = secs.find(x => x[0] === g); if (!e) secs.push(e = [g, []]); e[1].push(f); });
  const changed = adv.filter(f => params[f.name] !== undefined && JSON.stringify(params[f.name]) !== JSON.stringify(f.default)).length;
  const sectioned = (t.sections || []).length > 0 && typeof fsecHtml === 'function';   // formsections.js: foldable sections
  $('#main').innerHTML = `<div class="head"><div class="title"><h1 style="display:flex;gap:12px;align-items:center">${icon(type)}${esc(params.__title || t.name || type)}</h1>
        <div class="sub">${esc(params.__title && params.__why ? params.__why.replace(/^\w/, c => c.toUpperCase()) : t.blurb || t.title)}${guideLinks(type, params)}</div>${t.hidden ? `<div class="sub muted">${esc(t.hidden_why || 'Hidden from the New job list.')}</div>` : ''}${t.maturity === 'experimental' ? `<div class="sub muted"><span class="jtlevel">experimental</span> ${esc(t.maturity_why || '')}</div>` : ''}</div><div></div>
      <div class="acts">${edit ? `<button class="quiet" id="fback">← Back to ${esc(edit.slice(0, 3))}</button>` : `<button class="quiet" id="fback">← All job types</button>`}</div></div>
    <div class="pane form2" style="padding-top:4px">
      ${typeof presetBarHtml === 'function' ? presetBarHtml(type, edit) : ''}
      ${t.typical ? `<p class="muted typ">${esc(t.typical)}</p>` : ''}${whenHtml(t.when)}
      ${t.inputs.length || maskFields.length ? `<section class="jobinputs"><h3>Inputs</h3><p class="help">The jobs this one reads.${t.inputs.some(i => i.join) ? ' Add particles combines particle sets of the same box and pixel size; a particle in several of them is used once.' : ''}</p>${t.inputs.map(inRow).join('')}${maskFields.map(row).join('')}</section>` : ''}${hiddenSet}
      ${basic.length ? `<section><h3>Settings</h3>${basic.map(row).join('')}</section>` : ''}
      ${adv.length && sectioned ? fsecHtml(t, adv, row) : ''}
      ${adv.length && !sectioned ? `<details class="adv" ${changed ? 'open' : ''}><summary>More settings <span class="muted">${adv.length}${changed ? `, ${changed} changed from the default` : ''}</span></summary>
        ${secs.map(([g, fs]) => `<section><h4>${esc(g)}</h4>${fs.map(row).join('')}</section>`).join('')}</details>` : ''}
      ${followsOf(type) && !edit && !stage || type === 'Class2D' && !edit && userLanes() ? '<div id="fwslot"></div>' : ''}
      ${runOnHtml(type, params, edit)}
      ${gpuShareHtml(type, params, stage)}
      ${edit ? '' : `<section><div class="fr"><label for="flabel">Label</label><div><input id="flabel" placeholder="optional, e.g. C8_nu" value="${esc(params.__label || '')}"><div class="help">A short name shown next to the job number.</div></div></div></section>`}
      <p class="frun"><button class="go" id="frun">${edit ? (ej && ['failed', 'cancelled'].includes(ej.status) ? 'Save and run again' : 'Save settings') : 'Add to the queue'}</button> <span class="muted" id="fnote">${edit ? editNote(edit, ej, {inputsFixed, ended, endedInPlace}) : 'It runs when its inputs are ready (queued ones too: it waits for them).'}</span> <span class="err" id="ferr"></span></p></div>`;
  $('#main').scrollTop = 0;
  $('#main .jwhen')?.addEventListener('toggle', e => { try { localStorage.setItem('celeris-form-when', e.target.open ? '1' : '0'); } catch (x) { /* convenience */ } });
  // a Pick job may be made before the micrographs exist: without a particle size it waits for you to measure one
  const sizeField = {Pick: 'diameter_a', ManualPick: 'diameter_a'}[type], sz = sizeField && $('#f_' + sizeField);
  if (sz) {
    sz.placeholder = type === 'Pick' ? 'empty: measure it on a micrograph later' : 'empty: measure it in the picker';
    if (!(+sz.value > 0)) sz.value = '';
    const note = () => { if (!edit && type === 'Pick') $('#fnote').textContent = +sz.value > 0 ? 'It runs when its inputs are ready.' : 'It waits for you to set the particle size on its page, once there are micrographs.'; };
    sz.addEventListener('input', note); note();
  }
  if (type === 'Extract' && $('#in_picks') && typeof extractBoxForm === 'function') extractBoxForm(params);   // extractbox.js
  if (type === 'LocalRefine' && typeof fulcrumForm === 'function') fulcrumForm();                        // fulcrum.js
  if (window.CelerisTiltLimit) CelerisTiltLimit.attach();       // tiltlimit.js: the views searched, drawn on the sphere
  if (window.CelerisStackFmt) CelerisStackFmt.wire(t, () => api('/api/project/particleformat').then(d => d.particle_format));   // stackfmt.js
  if (type === 'SubParticles' && typeof subVectorsForm === 'function') subVectorsForm();               // subvectors.js
  if (type === 'ParticleSets' && !liveTemplate) particleSetsForm(t, params, edit);
  if (type === 'DownloadEMPIAR' && window.CelerisEmpiar) CelerisEmpiar.form({api});           // empiar.js: Look up, the tree, the space
  if (type === 'MotionCtf' && $('#in_movies')) motionFormHints();
  document.querySelectorAll('.sw input').forEach(c => c.onchange = () => c.nextElementSibling.textContent = c.checked ? 'on' : 'off');
  $('#fback').onclick = liveReturn ? () => { liveReturn = null; livePage(); } : edit ? () => showJob(edit) : () => jobPicker();   // (not the click event: it is not a job to schedule after)
  if (liveReturn) $('#fback').textContent = '← Live session';
  if (stage) {
    $('#frun').textContent = 'Use for the live stage';
    $('#fnote').textContent = 'On this machine the stage takes new data automatically. Pause or resume it on the Live page.';
  }
  if (liveStream) { $('#frun').textContent = 'Apply to the running job'; $('#fnote').textContent = 'Live asks whether every item is done again with the new settings or only new ones.'; }
  if (liveReturn && liveTemplate) { $('#frun').textContent = 'Use for the live stage'; $('#fnote').textContent = 'These settings go to the job the live session makes when its input is ready.'; }
  wireInputs(t, params, edit, inputsFixed);
  if (type === 'TomoPick') tomoCopyForm(usable);                      // "Pick in" from a Denoise / TomoDewedge input
  if (type === 'ExportParticles') tomoExportForm(usable, t);          // tomography particles: RELION 5 only
  if (window.CelerisSample) CelerisSample.attach(t, type);           // samplepick.js: "from sample" pickers, the symmetry chip
  if (typeof maskEditForm === 'function' && !liveTemplate) maskEditForm(type, t, params);              // maskedit.js: the mask editor
  if (type === 'VolumeTools' && typeof mapShiftForm === 'function' && !liveTemplate) mapShiftForm(t, params);   // mapshift.js: the move's preview
  wireRunOn();
  let placementChanged = false;                     // (a Live stage's settings keep their lane unless Run on is changed)
  if (liveTemplate) $('#main .form2')?.addEventListener('change', e => { if (e.target.closest('#runon')) placementChanged = true; });
  wireGpuShare();
  followForm(type, params);
  if (sectioned) fsecWire(t, params, edit);
  formWhen(t, edit);
  formDefaultBy(t);
  if (window.CelerisFormSearch) CelerisFormSearch.attach($('#main .form2'), t);   // formsearch.js: find a setting
  if (window.CelerisGpuPick) CelerisGpuPick.wire();
  if (typeof wirePresets === 'function') wirePresets(t, type, params, edit);     // presets.js
  if (window.CelerisDrafts && !edit && !liveReturn && !params.__graph_draft) CelerisDrafts.attach(t, type, params);   // drafts.js: kept until queued (a Jobs graph draft is kept in the project)
  if (window.CelerisFormSum) CelerisFormSum.attach(t);          // connections.js: reads / makes / changed / runs on
  // one id per job this form makes (webapp project_new): a retry after a lost answer or a second click joins the making
  // or gets the job made, never a second job
  const requestId = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(36).slice(2));
  const formProject = PROJECT;                       // (a form belongs to the project it was opened in: api() names the
  $('#frun').onclick = async () => {                 // tab's project, which a switch changes before the page is redrawn)
    if (PROJECT !== formProject) { $('#ferr').textContent = 'This form belongs to another project than the one this tab shows now: open the form again.'; return; }
    const refused = (sectioned ? fsecRefuse(t) : '') || (typeof runOnProblem === 'function' ? runOnProblem() : '')
      || (typeof resolutionProblem === 'function' ? resolutionProblem(t) : '');   // inputs.js: a model job's map resolution
    if (refused) { $('#ferr').textContent = refused; return; }
    const problem = liveReturn && liveTemplate ? '' : inputProblem(t);
    if (problem) {
      $('#ferr').textContent = problem;
      const row = document.querySelector('.ingroup.inmissing') || document.querySelector('.innote.bad');
      if (row) row.scrollIntoView({behavior: 'smooth', block: 'center'});
      return;
    }
    $('#ferr').textContent = '';
    const settings = {};
    t.settings.forEach(f => {
      const el = $('#f_' + f.name);
      if (!el) return;
      let val = f.kind === 'bool' && el.type !== 'hidden' ? el.checked     // (a hidden input: its value, "true" / "false")
        : el.classList.contains('checks') ? [...el.querySelectorAll('input:checked')].map(c => c.value).join(',') : el.value;
      // a job choice's "none" (its list's 0); a word typed or picked in a text setting stays the word (a refinement's
      // mask "none" was sent as 0 and stored "0", which no mask setting reads as none)
      if (f.job_types && f.job_types.length && (val === '0' || (val === 'none' && (el.tagName === 'SELECT' || f.kind !== 'str')))) val = 0;
      if (!whenOn(f) && !(f.ref && edit)) val = Array.isArray(f.default) ? f.default.join(',') : f.default;   // (it
      settings[f.name] = val;           // does nothing here; an edit sends a job a setting names as it is: refused there
    });                                 // with what to clear, never cleared unseen)
    const inputs = inputValues(t, settings);
    const lane = runOnValue(type);                  // undefined: no lanes (the job runs here)
    const gpuShare = gpuShareValue();               // this job's own jobs per GPU; undefined: a cluster lane
    $('#frun').disabled = true;
    if (liveStream) {                                // a running stream: what Save asks, then how it is applied
      const st = liveStream;
      try {
        const pv = await api('/api/project/session', {stream: {stage: st, settings}});
        if (!Object.keys(pv.changed || {}).length) { $('#ferr').textContent = 'Nothing changed.'; $('#frun').disabled = false; return; }
        const how = pv.ask ? await liveStreamAsk(pv) : 'new';
        if (!how) { $('#frun').disabled = false; return; }
        await api('/api/project/session', {stream: {stage: st, settings, how}});
        liveStream = null; return livePage(st);
      } catch (e) { $('#ferr').textContent = e.message; $('#frun').disabled = false; return; }
    }
    if (liveReturn && liveTemplate) {
      const lr = liveReturn;
      try { await api('/api/project/session', liveTemplateRequest(lr, settings, placementChanged ? lane : undefined)); return livePage(lr); }
      catch (e) { $('#ferr').textContent = e.message; $('#frun').disabled = false; return; }
    }
    try {
      let d;
      if (edit) {
        const was = i => { const r = initialRef(t, i, params); return Array.isArray(r) ? r.join(', ') : String(r ?? ''); };
        const now = i => Array.isArray(inputs[i.name]) ? inputs[i.name].join(', ') : String(inputs[i.name] ?? '');
        const moved = !inputsFixed && t.inputs.some(i => now(i) !== was(i));
        // one change, all or nothing (scheduler.edit_job): new inputs make the job again under a new number with these
        // settings, checked first - a refused value leaves the job as it was (two calls left a remade job queued with
        // its old settings when the second was refused)
        // every input the form shows: one emptied ("none", Starting poses "from the particles job") is sent empty, so
        // the job runs without it (left out, the server keeps the input it had)
        const sent = {...Object.fromEntries(t.inputs.filter(i => !(i.name in inputs) && $('#in_' + i.name)).map(i => [i.name, ''])), ...inputs};
        d = await api('/api/project/edit', {job: edit, live_stage: stage, settings, ...(moved ? {inputs: sent} : {}), rev: seenRev, ...(lane === undefined ? {} : {lane}), ...(gpuShare ? {gpu_share: gpuShare} : {})});
        editProblemsNote(d);
      } else d = await api('/api/project/new', {type, inputs, live_stage: stage,
                                               settings: typeof formSettingsToSend === 'function' ? formSettingsToSend(t, settings) : settings, label: $('#flabel').value, lane: lane || null, request_id: requestId, ...(gpuShare ? {gpu_share: gpuShare} : {}),
                                               ...(followValue() !== undefined ? {follow: followValue()} : {}),
                                               ...(typeof presetChosen === 'function' ? {preset: presetChosen()} : {}),
                                               ...(typeof eachValue === 'function' && eachValue(t) ? {each: true} : {}),
                                               ...(params.__graph_draft ? {graph_draft: params.__graph_draft} : {})});   // (a Jobs graph draft: it goes once made; __draft is drafts.js's)
      if (!edit && window.CelerisDrafts) CelerisDrafts.done();               // queued: no longer a draft
      if (liveReturn) {                        // the new job for the live stage (refused there: said on its card)
        const lr = liveReturn; liveReturn = null;
        const said = typeof liveRefused !== 'undefined' ? liveRefused : {};          // (live.js)
        try {
          // (d.live_extract: a Class2D on the running Live extraction - a stream the server gave the stage, or a
          // regular job that waits for the extraction to end and is not the stage's)
          if (!stage && !d.live_extract) await api('/api/project/session', {stage: lr, job: d.job});
          delete said[lr];
        }
        catch (e2) { said[lr] = `${d.job} (made): ${e2.message}`; }
        await load(); return livePage(lr);
      }
      await load(); showJob(d.job);
    }
    catch (e) { $('#ferr').textContent = e.message; $('#frun').disabled = false; }
  };
}
// an edit made with problems (scheduler._remake: steps after the old job left the queue that failed - the change is
// made): said on the page the form opens next, until closed or 30 s; the old job kept (cancelled) is named
function editProblemsNote(d) {
  const bad = !!(d && (d.problems || []).length);
  if (!d || !(bad || d.note)) return;          // (note: why the edit made a new job - said, not a problem)
  const t = document.createElement('div');
  t.className = bad ? 'editprob' : 'editnote'; t.setAttribute('role', bad ? 'alert' : 'status');
  t.style.cssText = 'position:fixed;z-index:80;left:50%;bottom:22px;transform:translateX(-50%);max-width:min(760px,92vw);'
    + `background:var(--raise,#222);color:var(--ink,#eee);border:1px solid ${bad ? 'var(--bad,#c55)' : 'var(--line,#555)'};border-radius:8px;`
    + 'padding:10px 14px;box-shadow:0 4px 18px rgba(0,0,0,.35);font-size:13px;line-height:1.4';
  const msg = document.createElement('span');
  msg.textContent = (bad ? `${d.job} made, with problems: ${d.problems.join('; ')}`
    + (d.old_kept ? ` — the old job ${d.old_kept} was kept (cancelled): the jobs queued on it are still on it` : '') : `${d.job} made`)
    + (d.note ? (bad ? ' — ' : ': ') + d.note : '');
  const x = document.createElement('button');
  x.type = 'button'; x.textContent = '\u2715'; x.title = 'Close'; x.setAttribute('aria-label', 'Close');
  x.style.cssText = 'margin-left:12px;background:none;border:0;color:inherit;cursor:pointer;font-size:14px';
  x.onclick = () => t.remove();
  t.append(msg, x);
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 30000);
}
// a Pick / Curate / Extract form whose input still runs (or is queued): start now beside it (scheduler.FOLLOWS: on the
// micrographs it has made so far, then the new ones, ending after it) or wait for it to finish
function followForm(type, params) {
  if (type === 'Class2D' && userLanes()) {         // on the running Live extraction: beside it (stream) or after it
    const slot = $('#fwslot'), particles = $('#in_particles'), stream = $('#f_stream');
    if (!slot || !particles || !stream) return;
    const draw = () => {
      slot.innerHTML = !runningLiveExtract(particles.value) ? '' : stream.checked
        ? '<p class="help">This Live 2D job runs beside extraction and takes over the 2D stage.</p>'
        : '<p class="warn">This job will wait for the Live extraction to end. Select “Run while extraction is going” to run beside it.</p>';
    };
    particles.addEventListener('change', draw);
    stream.addEventListener('change', draw);
    return draw();
  }
  const slot = $('#fwslot'), ins = followInputs(types[type] || {}), sels = ins.map(i => $('#in_' + i.name)).filter(Boolean);
  if (!slot || !sels.length) return;
  const picks = ins.some(i => i.name === 'picks');
  const draw = () => {
    const x = followChoice(type, sels.map(el => el.value));
    const show = x && !($('#f_runon') && $('#f_runon').value !== 'local');
    const was = slot.querySelector('input[name=fw]:checked');
    const on = was ? was.value === '1' : params.follow !== false;
    const f = typeof laneField === 'function' && typeof LANES !== 'undefined' && LANES ? laneField('follow')    // uimeta.LANE_FIELDS
      : {label: 'Start', help: 'Beside it, it takes a GPU of its own (or shares one when jobs per GPU allows).'};
    slot.innerHTML = show ? `<section id="fwsec"><h3>${esc(x.name)} is still ${esc(x.status)}</h3>
      <div class="fr"><label>${esc(f.label)}</label><div class="fwch">
        <label><input type="radio" name="fw" value="1" ${on ? 'checked' : ''}> now beside it: on the micrographs it has ${picks ? 'picked' : 'made'} so far, then the new ones as they come; it ends after ${esc(x.name.slice(0, 3))}</label>
        <label><input type="radio" name="fw" value="0" ${on ? '' : 'checked'}> when ${esc(x.name.slice(0, 3))} has finished, on all of it</label>
        <div class="help">${esc(f.help)} ${x.status === 'queued' && ['Pick', 'Extract'].includes(type) && ['Pick', 'MotionCtf'].includes(x.type) ? 'Queued together, the two run in one process anyway.' : ''}</div></div></div></section>` : '';
  };
  sels.forEach(el => el.addEventListener('change', draw));
  const ro = $('#f_runon');
  if (ro) ro.addEventListener('change', draw);
  draw();
}
// the job a form of `type` would start beside, of the jobs its inputs name (`values`: one job, or a list of several
// as "3, 5"): the first that has not finished, when every such one is of a type it follows (followUp); else null
function followChoice(type, values) {
  const ids = values.flatMap(v => String(v || '').split(/[\s,;]+/)).map(v => v.split(':')[0]).filter(Boolean);
  const chosen = ids.map(id => jobs.find(y => String(y.id) === id)).filter(Boolean)
    .map(x => x.type === 'Curate' && type !== 'Curate' ? jobs.find(y => y.name === (x.inputs || [])[0]) || x : x);   // its MotionCtf
  return followUp({type}, chosen.filter(x => x.status !== 'finished'));
}
function runningLiveExtract(id) {
  return jobs.some(j => j.id === +id && j.type === 'Extract' && j.live_stage && j.status === 'running');
}
// cluster lanes in the user's lanes.yaml (lanes.user_clusters): the Live 2D additions; without them the forms are as before
const userLanes = () => typeof LANES !== 'undefined' && !!LANES && (LANES.lanes || []).some(l => l.scope === 'user');
const followValue = () => { const c = document.querySelector('#fwsec input[name=fw]:checked'); return c ? c.value === '1' : undefined; };
// MotionCtf form: the dose per frame beside the total (the Import's frames per movie: papers and RELION give it per
// frame), and a gain reference Import found beside the movies offered when the field is empty
async function motionFormHints() {
  const dose = $('#f_dose_total'), gain = $('#f_gain'), sel = $('#in_movies');
  if (!dose || !sel) return;
  const dh = document.createElement('div'), gh = document.createElement('div');
  dh.className = gh.className = 'help';
  dose.parentElement.appendChild(dh);
  if (gain) gain.closest('.fr > div').appendChild(gh);
  let frames = 0, gains = [];
  const draw = () => {
    const v = +dose.value;
    dh.innerHTML = frames > 1 ? (v > 0 ? `= <b>${(v / frames).toPrecision(3)}</b> e⁻/Å² per frame over ${frames} frames`
      : `${frames} frames per movie: the total is the dose per frame × ${frames}`)
      : frames === 1 ? 'Single images (micrographs): no motion correction and no dose weighting - 0 will do.' : '';
    dh.innerHTML += frames > 1 ? ` <button type="button" class="quiet" id="fperframe" style="padding:1px 8px">per frame…</button>` : '';
    const pf = $('#fperframe');
    if (pf) pf.onclick = () => { const x = prompt(`Dose per frame (e⁻/Å²); ${frames} frames per movie`); if (x && +x > 0) { dose.value = +(x * frames).toFixed(3); draw(); } };
    gh.innerHTML = gain && !gain.value.trim()
      ? (gains.length ? `Found beside the movies: ${gains.map((g, n) => `<a href="#" data-g="${n}">${esc(g.split('/').pop())}</a>`).join(', ')} (click to use). ` : '')
        + `No gain file? <a href="#" data-g="estimate" title="the gain estimated from the movies themselves (gainest.py): a sample spread over the session">estimate it from the movies</a>`
        + ` · <a href="#" data-g="none" title="gain none: no gain applied, no orientation search, no fixed-pattern check (a quick run on a slow GPU)">no gain (quick run)</a>`
      : gain && gain.value === 'none'     // (gainest.gain_off: exactly "none")
        ? 'No gain: a quick run - no gain applied, no orientation search, no fixed-pattern check (the summary says so).' : '';
    gh.querySelectorAll('[data-g]').forEach(a => a.onclick = e => { e.preventDefault(); gain.value = ['estimate', 'none'].includes(a.dataset.g) ? a.dataset.g : gains[+a.dataset.g]; draw(); });
  };
  let readSeq = 0;                                   // (an answer for an Import chosen before is dropped: its frames
  const read = async () => {                         // would make per frame… multiply by another movie's count)
    const my = ++readSeq, jj = jobs.find(x => x.id === +sel.value);
    frames = 0; gains = (jj && (jj.summary || {}).gain_files) || [];
    draw();                                          // (frames 0 while it is asked: no per frame… button)
    if (!jj) return;
    let n = 0;
    try { const d = await api('/api/project/jobview?job=' + encodeURIComponent(jj.name)); n = +((d.header || {}).frames || 0); } catch (e) {}
    if (my !== readSeq || !dose.isConnected) return;
    frames = n;
    draw();
  };
  dose.addEventListener('input', draw);
  if (gain) gain.addEventListener('input', draw);
  sel.addEventListener('change', read);
  read();
}
// the class maps of a job (projections, particles, resolution) to click: single = one class at most; a job without
// classes shows its one map (k = 0)
// (several = a function giving the classes already chosen, with repeats: each click adds one more)
async function classStrip(box, jobId, chosen, onPick, single) {
  if (!box) return;
  box.innerHTML = '<span class="muted">reading the classes…</span>';
  const jj = jobs.find(x => x.id === +jobId);
  let g = null;
  if (!(jj && jj.status === 'finished' && (jj.summary || {}).classes == null))     // a finished one-map job: no classes to ask for
    try { g = await api('/api/project/classes?job=' + encodeURIComponent(jj ? jj.name : jobId)); } catch (e) { g = null; }
  const many = typeof chosen === 'function', count = k => chosen().filter(x => x === k).length;
  if (!g || g.kind !== '3d' || !g.classes.length) {
    if (single) { box.innerHTML = ''; return; }
    const one = () => { const c = count(0);
      box.innerHTML = `<span class="muted">${esc(jj ? jj.name : jobId)} has one map${c ? `, in the list ${c}×` : ''}.</span> <button type="button" class="quiet" id="cp1">${c ? 'Add another copy' : 'Add it'}</button>`;
      $('#cp1').onclick = () => onPick(0, true); };
    box._redraw = one; one(); return; }
  const on = new Set(many ? [] : chosen.filter(Boolean));
  const draw = () => {
    box.innerHTML = `<div class="muted cphint">${single ? 'Start from which class? Click one (none chosen: the class most of the particles are in).' : 'Click a class to add it as a reference; click again to add another copy.'}</div>
      <div class="cpgrid">${g.classes.map(c => { const n = many ? count(c.cls) : 0;
        return `<button type="button" class="cpc ${(many ? n : on.has(c.cls)) ? 'on' : ''}" data-k="${c.cls}">
        <span class="three">${c.images.slice(0, 3).map(s => `<img src="${s}" alt="">`).join('')}</span>
        <span class="cpl"><b>Class ${c.cls}</b> ${c.n.toLocaleString()}${c.share != null ? ' · ' + (100 * c.share).toFixed(0) + '%' : ''}${c.res ? ' · ' + (+c.res).toFixed(1) + ' Å' : ''}${n ? ` · <b>in the list ${n}×</b>` : ''}</span></button>`; }).join('')}</div>`;
    box.querySelectorAll('.cpc').forEach(b => b.onclick = () => {
      const k = +b.dataset.k;
      if (many) { onPick(k, true); return; }
      const was = on.has(k);
      if (single) on.clear();
      was ? on.delete(k) : on.add(k);
      onPick(k, !was); draw();
    });
  };
  if (many) box._redraw = draw;
  draw();
}
$('#newjob').onclick = () => { liveReturn = null; liveStream = null; jobPicker(); };
$('#livebtn').onclick = () => livePage();
if ($('#studiobtn')) $('#studiobtn').onclick = () => window.open(withProject('/studio'), '_blank');   // the Studio (web/studio.js), its own tab
// the header's Live button while a live session runs (any stage running): a glowing dot and the number of stages
function liveButton(stages) {
  const b = $('#livebtn'); if (!b) return;
  const on = Array.isArray(stages) && stages.length > 0;
  b.classList.toggle('liveon', on);
  b.innerHTML = on ? '<span class="livedot" aria-hidden="true"></span>Live' : 'Live';
  b.title = on ? `live session running: ${stages.join(', ')} (open it)` : 'the whole pipeline running while the microscope collects';
  b.setAttribute('aria-label', on ? `Live session running (${stages.length} stages)` : 'Live');
  const m = $('#hdmore > summary');                 // Live sits in the header's ⋯ menu: the menu shows the session too
  if (m) {
    m.classList.toggle('liveon', on);
    m.setAttribute('aria-label', `more pages: Results, End to end, Live${on ? ' (a live session is running)' : ''}`);
    m.title = on ? `Results, End to end, Live (running: ${stages.join(', ')})` : 'Results, End to end, Live';
  }
}
$('#home').onclick = e => { e.preventDefault(); noProject ? showStart() : showHome(); };
$('#overviewbtn').onclick = () => $('#home').click();
$('#connection-retry').onclick = () => load();
document.querySelectorAll('[data-page]').forEach(b => b.onclick = () => document.getElementById(b.dataset.page).click());
new MutationObserver(() => {
  const page = $('#homeoverview') || $('#connection-start') ? 'overviewbtn' : $('#rgpage') ? 'resultsbtn' : $('#livepage') ? 'livebtn' : '';
  document.querySelectorAll('.primarynav button, .narrowpage[data-page]').forEach(b => {
    if ((b.dataset.page || b.id) === page) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
  });
  leftPage();
}).observe($('#main'), {childList: true});
// The page changed (#main got other content): what the page before left behind is let go. A 3D view whose canvas is
// no longer on the page is disposed - only the job pages did that, so the home page, a form, Compute, Live, Compare
// and Values kept the view's WebGL context, its volume textures and its listeners until the next job page - and the
// figures of divs that left the page are purged (plots.js sweep). Shortly after, so a canvas moved within the page
// (maximize) is found on it again.
let leftTimer = 0;
function leftPage() {
  if (window.CelerisPlots && CelerisPlots.sweepSoon) CelerisPlots.sweepSoon();
  if (leftTimer) return;
  leftTimer = setTimeout(() => {
    leftTimer = 0;
    const cv = viewer && viewer.gl && viewer.gl.canvas;
    if (cv && !cv.isConnected) { try { viewer.dispose(); } catch (e) { /* disposed already */ } viewer = null; }
  }, 300);
}
$('#report').onclick = async () => {
  if (window.CelerisReport) return CelerisReport.show();          // web/report.js; below: the plain page if it did not load
  current = null; renderList();
  $('#main').innerHTML = '<div class="empty">Making the report…</div>';
  let d;
  try { d = await api('/api/project/report', {}); }
  catch (e) { $('#main').innerHTML = `<div class="empty"><h1>No final jobs yet</h1><p>${esc(e.message)}</p><p>Open the jobs whose maps or particles the publication reports and press ☆ Mark final.</p></div>`; return; }
  $('#main').innerHTML = `<div class="head"><div><h1>Report</h1><div class="sub">${d.jobs.length} jobs lead to ${d.finals.map(esc).join(', ')}; written to the project's report folder</div></div>
      <div class="acts">${dlink(d.flowchart_svg, '<button>flowchart.svg</button>')}${dlink(d.methods, '<button>methods.md</button>')}${dlink(d.settings, '<button>settings.csv</button>')}</div></div>
    <div class="pane" style="padding-top:4px"><div class="flow"><img src="${file(d.flowchart)}&t=${Date.now()}" alt="flowchart"></div>
    <h3 class="muted" style="margin:22px 0 6px;font-size:13px">Methods</h3><div class="methods">${esc(d.methods_text)}</div></div>`;
};
document.querySelectorAll('.menu-list button').forEach(b => b.addEventListener('click', () => b.closest('details').open = false));
// an open menu (<details class="menu">: Project, a job's ⋯) closes on a click outside it, on one of its items, and on Escape
function closeMenus(keep) { document.querySelectorAll('details.menu[open]').forEach(d => { if (d !== keep) d.open = false; }); }
document.addEventListener('click', e => { const d = e.target.closest('details.menu'); closeMenus(d && !e.target.closest('.menu-list button, .menu-list a') ? d : null); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeMenus(null); });
// the header's menus (Project, ⋯) by keyboard: Enter / Space / ↓ on the summary opens it on its first item, ↑ ↓ Home End
// move, Esc closes it back onto its summary, Tab leaves it closed
(function headerMenus() {
  const items = d => [...d.querySelectorAll(':scope > .menu-list > button:not(:disabled), :scope > .menu-list > a')].filter(b => b.offsetParent);
  document.querySelectorAll('header.top details.menu').forEach(d => {
    const sum = d.querySelector(':scope > summary');
    sum.setAttribute('aria-expanded', String(d.open));
    d.addEventListener('toggle', () => sum.setAttribute('aria-expanded', String(d.open)));
    d.addEventListener('keydown', e => {
      const it = items(d), i = it.indexOf(document.activeElement);
      if (e.target === sum && (e.key === 'ArrowDown' || ((e.key === 'Enter' || e.key === ' ') && !d.open))) {
        e.preventDefault(); closeMenus(d); d.open = true; requestAnimationFrame(() => { const f = items(d)[0]; if (f) f.focus(); });
      } else if (d.open && i >= 0 && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
        e.preventDefault(); it[(i + (e.key === 'ArrowDown' ? 1 : it.length - 1)) % it.length].focus();
      } else if (d.open && i >= 0 && (e.key === 'Home' || e.key === 'End')) {
        e.preventDefault(); it[e.key === 'Home' ? 0 : it.length - 1].focus();
      } else if (d.open && e.key === 'Escape') {
        e.preventDefault(); e.stopPropagation(); d.open = false; sum.focus();
      } else if (d.open && e.key === 'Tab' && i >= 0) d.open = false;
    });
  });
})();
// a dialog closed (Esc, ✕, a choice): the keyboard goes back to where it was before the dialog opened - an item of a
// menu folded meanwhile hands it to the menu's button - not to the top of the page (WCAG 2.4.3)
(function dialogFocus() {
  let last = null;
  document.addEventListener('focusin', e => { if (!e.target.closest('dialog')) last = e.target; });
  document.addEventListener('close', e => {
    if (!(e.target instanceof HTMLDialogElement)) return;
    setTimeout(() => {
      if (document.activeElement && document.activeElement !== document.body) return;
      let t = last; if (!t || !t.isConnected) return;
      const d = t.closest('details:not([open])'); if (d) t = d.querySelector(':scope > summary');
      if (t && t.offsetParent !== null) t.focus();
    }, 0);
  }, true);
})();
// ------------------------------------------------------------------ Browse… beside the settings that are paths
// on the server (/api/browse): 'dir' a folder, 'file' a file, 'any' either (Import: a folder of movies or one file)
const PATHFIELDS = {movies: 'any', root: 'dir', gain: 'file', gain_base: 'file', template_file: 'file', path: 'file', project_dir: 'dir',
  reference_map: 'file', mtf: 'file', mask: 'file', half1: 'file', half2: 'file', model: 'model', start_file: 'model', map_path: 'file',
  dest: 'dir', ascp: 'file', aspera_key: 'file', specificity_decoy: 'file'};
// the files a Browse… dialog lists first (the others one click away): per field, and per job type for ambiguous names
const MAPX = '.mrc,.map,.ccp4';
const BROWSE_EXT = {reference_map: MAPX, map_path: MAPX, specificity_decoy: MAPX, mask: MAPX, half1: MAPX, half2: MAPX, template_file: '.mrcs,.mrc',
  gain: '.mrc,.tif,.tiff,.gain', gain_base: '.mrc,.tif,.tiff,.gain,.dm4', mtf: '.star', model: '.pdb,.cif,.mmcif,.ent,.pdb.gz,.cif.gz,.mmcif.gz,.ent.gz',
  start_file: '.pdb,.cif,.mmcif,.ent,.pdb.gz,.cif.gz,.mmcif.gz,.ent.gz'};
const BROWSE_EXT_TYPE = {ImportMap: {path: MAPX + ',.mrc.gz,.map.gz,.ccp4.gz', half1: MAPX + ',.mrc.gz,.map.gz,.ccp4.gz',
  half2: MAPX + ',.mrc.gz,.map.gz,.ccp4.gz', mask: MAPX + ',.mrc.gz,.map.gz,.ccp4.gz'}, ImportParticles: {path: '.star,.cs,.csg'}};
const browseExt = (type, name) => ((BROWSE_EXT_TYPE[type] || {})[name]) ?? BROWSE_EXT[name] ?? '';
document.addEventListener('click', e => {
  const b = e.target.closest('[data-browse]');
  if (b) pathDialog(b.closest('.pathin').querySelector('input'), PATHFIELDS[b.dataset.browse] === 'model' ? 'file' : PATHFIELDS[b.dataset.browse], b.dataset.ext || '', b.dataset.browse === 'start_file');
  const u = e.target.closest('[data-upload]');
  if (u) uploadFile(u.closest('.pathin').querySelector('input'), u, u.dataset.upload);
});
// Upload… / a file dropped on a path field: the file goes from this computer into the project (/api/project/upload):
// atomic models into models/, maps (map, half maps, mask) into uploads/maps/ - for files that are not on the dashboard's
// machine. The field then holds the file's project path.
const UPLOADS = {model: {accept: '.pdb,.cif,.mmcif,.ent,.gz', ok: /\.(pdb|cif|mmcif|ent)(\.gz)?$/i, what: 'a .pdb / .cif file', where: 'models/'},
  map: {accept: '.mrc,.map,.ccp4,.gz', ok: /\.(mrc|map|ccp4)(\.gz)?$/i, what: 'a .mrc / .map / .ccp4 file', where: 'uploads/maps/'}};
function uploadKind(name, ext) {
  if (PATHFIELDS[name] === 'model') return 'model';
  return /(^|,)\.map(,|$)/.test(ext || '') ? 'map' : '';
}
const uploadButton = kind => `<button type="button" data-upload="${kind}" title="copy ${UPLOADS[kind].what} from this computer into the project (${UPLOADS[kind].where}); or drop the file on the field">Upload…</button>`;
const uploadModel = (input, btn) => uploadFile(input, btn, 'model');     // (inputs.js's model chooser)
function uploadFile(input, btn, kind = 'model', file = null) {
  const k = UPLOADS[kind] || UPLOADS.model;
  const send = f => {
    if (!k.ok.test(f.name)) { alert(`Upload: ${f.name} is not ${k.what}.`); return; }
    const old = btn ? btn.textContent : '';
    if (btn) { btn.textContent = 'Uploading…'; btn.disabled = true; }
    const box = input.closest('.pathin'); if (box) box.classList.add('uploading');
    const xhr = new XMLHttpRequest();                // XMLHttpRequest: its upload reports progress (fetch does not)
    xhr.open('POST', withProject(`/api/project/upload?kind=${kind}&name=${encodeURIComponent(f.name)}`));
    xhr.setRequestHeader('X-Celeris-Project', encodeURIComponent(PROJECT || ''));
    xhr.upload.onprogress = e => { if (btn && e.lengthComputable) btn.textContent = `Uploading ${Math.floor(100 * e.loaded / e.total)} %`; };
    const end = msg => {
      if (btn) { btn.textContent = old; btn.disabled = false; }
      if (box) box.classList.remove('uploading');
      if (msg) alert('Upload failed: ' + msg);
    };
    xhr.onload = () => {
      let d = {}; try { d = JSON.parse(xhr.responseText); } catch (e) {}
      if (xhr.status !== 200) { end(d.detail || xhr.statusText || 'error ' + xhr.status); return; }
      end('');
      if (d.warning) alert('Upload: ' + d.warning);
      input.value = d.path; input.dispatchEvent(new Event('input', {bubbles: true})); input.dispatchEvent(new Event('change', {bubbles: true}));
    };
    xhr.onerror = () => end('the connection was lost');
    xhr.send(f);
  };
  if (file) { send(file); return; }
  const fi = document.createElement('input');
  fi.type = 'file'; fi.accept = k.accept;
  fi.onchange = () => { const f = fi.files && fi.files[0]; if (f) send(f); };
  fi.click();
}
// drag and drop onto a path field that takes uploads (data-upkind)
document.addEventListener('dragover', e => {
  const z = e.target.closest && e.target.closest('.pathin[data-upkind]');
  if (!z || !e.dataTransfer || ![...e.dataTransfer.types].includes('Files')) return;
  e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; z.classList.add('dropon');
});
document.addEventListener('dragleave', e => {
  const z = e.target.closest && e.target.closest('.pathin[data-upkind]');
  if (z && !z.contains(e.relatedTarget)) z.classList.remove('dropon');
});
document.addEventListener('drop', e => {
  const z = e.target.closest && e.target.closest('.pathin[data-upkind]');
  if (!z) return;
  e.preventDefault(); z.classList.remove('dropon');
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) uploadFile(z.querySelector('input'), z.querySelector('[data-upload]'), z.dataset.upkind, f);
});
async function pathDialog(input, mode, ext = '', requireExt = false) {
  const dlg = $('#pdlg'), body = $('#pdlgb'), foot = $('#pdlgf');
  $('#pdlgt').textContent = mode === 'dir' ? 'Choose a folder' : mode === 'file' ? 'Choose a file' : 'Choose a folder or a file';
  const v = input.value.trim(), start = v && !/^(auto|static|none|refine)$/.test(v) && !/^\d+$/.test(v) ? v : (PROJECT || '');
  const pick = p => { input.value = p; input.dispatchEvent(new Event('input', {bubbles: true})); input.dispatchEvent(new Event('change', {bubbles: true})); dlg.close(); };
  let only = !!ext;                                 // list only the field's kind of file (ext); off: every file
  const draw = async (path, typed = false) => {
    let d;
    let sortBy = 'name';
    try { sortBy = localStorage.getItem('celeris-browse-sort') === 'time' ? 'time' : 'name'; } catch (e) {}
    try { d = await api('/api/browse?path=' + encodeURIComponent(path || '') + '&sort=' + sortBy + (only ? '&ext=' + encodeURIComponent(ext) : '')); } catch (e) { body.innerHTML = `<p class="pnote">${esc(e.message)}</p>`; return; }
    if (typed && d.selected && mode !== 'dir') {
      if (!requireExt || ext.split(',').some(x => d.selected.toLowerCase().endsWith(x))) pick(d.selected);
      else body.insertAdjacentHTML('afterbegin', '<p class="pnote">Choose a PDB or CIF model file.</p>');
      return;
    }
    const files = mode === 'dir' ? [] : d.files;
    const kinds = ext.split(',').filter(x => !/\.gz$/.test(x)).join(' ') + (/\.gz(,|$)/.test(ext) ? ' (.gz too)' : '');
    const filt = mode === 'dir' || !ext ? '' : only
      ? `<div class="bfilt muted">Showing ${esc(kinds)} files${d.hidden_files ? ` · ${d.hidden_files} other file${d.hidden_files > 1 ? 's' : ''} here` : ''}${requireExt ? '' : ' · <a href="#" id="ball">show all files</a>'}</div>`
      : `<div class="bfilt muted">Showing all files · <a href="#" id="bonly">only ${esc(kinds)}</a></div>`;
    const when = t => t ? new Date(t * 1000).toLocaleString([], {year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}) : '';
    body.innerHTML = `<div class="pathbar"><input id="bpath" value="${esc(d.path)}" aria-label="folder path" spellcheck="false"><button id="bgo">Go</button>
        <button class="quiet" id="bhome" title="home folder">~</button>${d.parent ? '<button class="quiet" id="bup" title="parent folder">↑</button>' : ''}
        <span class="bsort" role="group" aria-label="sort by"><button class="quiet ${sortBy === 'name' ? 'on' : ''}" data-sort="name" aria-pressed="${sortBy === 'name'}" title="sort by name">Name</button><button class="quiet ${sortBy === 'time' ? 'on' : ''}" data-sort="time" aria-pressed="${sortBy === 'time'}" title="sort by time changed, newest first">Newest</button></span></div>
      ${d.note ? `<div class="pnote">${esc(d.note)}</div>` : ''}${filt}
      <div class="crumbs">${d.crumbs.map((c, i) => (i > 1 ? '<span>/</span>' : '') + `<a href="#" data-go="${esc(c.path)}">${esc(c.name)}</a>`).join('')}</div>
      <div class="dirs">${d.dirs.map(x => `<div class="dr" data-go="${esc(x.path)}" tabindex="0"><span aria-hidden="true">▸</span><span class="nm">${esc(x.name)}</span><span class="muted bwhen">${when(x.mtime)}</span></div>`).join('')}
        ${files.map(x => `<div class="dr" data-pick="${esc(x.path)}" tabindex="0"><span aria-hidden="true">·</span><span class="nm">${esc(x.name)}</span><span class="muted"><span class="bwhen">${when(x.mtime)}</span> · ${(x.size / 1e6).toFixed(1)} MB</span></div>`).join('')}
        ${d.dirs.length + files.length ? '' : `<div class="muted" style="padding:10px">No ${mode === 'dir' ? 'sub-folders' : 'files or folders'} here.</div>`}
        ${d.truncated ? '<div class="muted" style="padding:8px 10px">… more not shown: type the path</div>' : ''}</div>`;
    foot.innerHTML = `<span class="muted" style="margin-right:auto">${mode === 'file' ? 'Click a file to use it.' : mode === 'dir' ? 'Open the folder, then use it.' : 'Click a file, or use the folder shown.'}</span>
      ${mode !== 'file' ? '<button class="go" id="buse">Use this folder</button>' : ''}<button id="bcancel">Cancel</button>`;
    $('#bgo').onclick = () => draw($('#bpath').value.trim(), true);
    if ($('#ball')) $('#ball').onclick = e => { e.preventDefault(); only = false; draw(d.path); };
    if ($('#bonly')) $('#bonly').onclick = e => { e.preventDefault(); only = true; draw(d.path); };
    body.querySelectorAll('[data-sort]').forEach(b => b.onclick = () => {
      try { localStorage.setItem('celeris-browse-sort', b.dataset.sort); } catch (e) {}
      draw(d.path);
    });
    $('#bpath').onkeydown = e => { if (e.key === 'Enter') draw($('#bpath').value.trim(), true); };
    $('#bpath').onpaste = () => setTimeout(() => { const p = $('#bpath').value.trim(); if (/\.[A-Za-z0-9]{1,6}(\.gz)?$/.test(p) && mode !== 'dir') draw(p, true); }, 0);
    $('#bhome').onclick = () => draw(d.home);
    if ($('#bup')) $('#bup').onclick = () => draw(d.parent);
    if ($('#buse')) $('#buse').onclick = () => pick(d.path);
    $('#bcancel').onclick = () => dlg.close();
    body.querySelectorAll('.crumbs [data-go]').forEach(a => a.onclick = e => { e.preventDefault(); draw(a.dataset.go); });
    body.querySelectorAll('.dr').forEach(r => {
      const act = () => r.dataset.go ? draw(r.dataset.go) : pick(r.dataset.pick);
      r.onclick = act; r.onkeydown = e => { if (e.key === 'Enter') act(); };
    });
  };
  await draw(start);
  if (!dlg.open) dlg.showModal();
}
// ------------------------------------------------------------------ project browser: recent projects, folders
const ago = t => { const s = Date.now() / 1000 - t; return s < 90 ? 'just now' : s < 5400 ? Math.round(s / 60) + ' min ago' : s < 129600 ? Math.round(s / 3600) + ' h ago' : Math.round(s / 86400) + ' days ago'; };
// Opening a project says at once that it runs (its Open buttons, a status line where the click was: the Open dialog,
// the start page, else a banner), keeps saying what it waits for, and shows a refusal there with what to do. Before,
// a refusal went to alert() - a notice in the page's corner, which the Open dialog (modal: the browser's top layer)
// covered - so a click on a project another dashboard served did nothing visible (seen on Windows).
function openStatus(html, kind = '') {
  let s = $('#popenstate');
  if (!html) { if (s) s.remove(); return; }
  const dlg = $('#pdlg'), host = dlg && dlg.open ? $('#pdlgb') : $('#main .start');
  if (!s) { s = document.createElement('div'); s.id = 'popenstate'; s.setAttribute('role', 'status'); s.setAttribute('aria-live', 'polite'); }
  if (host) { if (s.parentElement !== host || host.firstElementChild !== s) host.prepend(s); }
  else if (s.parentElement !== document.body) document.body.appendChild(s);
  s.className = 'popenstate' + (kind ? ' ' + kind : '') + (host ? '' : ' banner');
  s.innerHTML = html;
  if (kind === 'err') {
    s.setAttribute('role', 'alert');
    s.insertAdjacentHTML('beforeend', '<button class="quiet" type="button" aria-label="close this message" title="close">×</button>');
    s.lastElementChild.onclick = () => s.remove();
    s.scrollIntoView({block: 'nearest'});
  } else s.setAttribute('role', 'status');
}
function openRefusal(e, name) {
  const d = e.data || {}, o = d.other;
  if (o && o.own) {
    // another of this account's own dashboards, proven by the server (dashboards.verify): its link (from its private
    // record) and the offer to stop it - never for one the server could not prove (o.own false)
    return `<span><b>${name} is open in another of your Celeris dashboards</b> (${esc(o.url)}, process ${esc(o.pid)})${o.answers ? '' : ', which is not responding'}. One dashboard works on a project at a time.
      <span class="pacts">${o.answers ? `<a class="btn" href="${esc(o.url)}" target="_blank" rel="noopener">Open that dashboard</a>` : ''}${o.can_stop ? '<button type="button" class="danger" data-stopdash="1">Stop it and open the project here</button>' : ''}</span></span>`;
  }
  if (o) {
    // the address as text only: the project's owner record it comes from lies in a folder others may write
    const where = o.url ? `<code>${esc(o.url)}</code>` : '';
    return o.answers
      ? `<span><b>${name} is open in another Celeris dashboard on this computer</b>${where ? ': ' + where : ''} (process ${esc(o.pid)}). One dashboard works on a project at a time. Use that one, or stop it (Ctrl+C in its window, or close that window) and click Open again. That dashboard may belong to another user account.</span>`
      : `<span><b>${name} is held by another Celeris dashboard on this computer that does not answer</b> (process ${esc(o.pid)}${where ? ', ' + where : ''}). End that process: <code>${esc(o.end || '')}</code> in a terminal, or close the window it runs in. Then click Open again.</span>`;
  }
  if (!e.status) return `<span><b>The dashboard did not answer</b> (${esc(e.message)}). It may have stopped: look at the window where it runs, start it again if needed, then reload this page.</span>`;
  if (e.status === 404) return `<span><b>${name} was not opened.</b> ${esc(e.message)} If the folder is on a disk that is not connected, connect it and try again.</span>`;
  return `<span><b>${name} was not opened.</b> ${esc(e.message)}</span>`;
}
// Stop another of this account's dashboards (POST /api/dashboards/stop: the server stops only one it proves its own),
// after the user confirms; then open `root` here when given. False when not stopped.
async function stopOtherDashboard(o, root = '') {
  const ok = await (window.ask ? window.ask('Stop the other dashboard? Its running jobs continue; its open pages will lose their connection.', {ok: 'Stop it', danger: true}) : Promise.resolve(confirm('Stop the other dashboard?')));
  if (!ok) return false;
  openStatus('<span class="tkspin" aria-hidden="true"></span><span>Stopping the other dashboard (process ' + esc(o.pid) + ')…</span>');
  try { await api('/api/dashboards/stop', {pid: o.pid, port: o.port, ...(root ? {open: root} : {})}); }
  catch (e) { openStatus(`<span><b>The other dashboard was not stopped.</b> ${esc(e.message)}</span>`, 'err'); return false; }
  otherDashboards.at = 0;
  if (root) return openProject(root);
  openStatus('');
  return true;
}
// this account's other running dashboards (GET /api/dashboards, proven by the server): a note on the start page and in
// the Open dialog with Open / Stop for each - a dashboard keeps its project, which no other may open meanwhile
const otherDashboards = {at: 0, list: []};
async function otherDashboardsNote(host, after) {
  if (!host) return;
  if (Date.now() - otherDashboards.at > 15000) {
    try { otherDashboards.list = (await api('/api/dashboards')).others || []; } catch (e) { otherDashboards.list = []; }   // (403: not the OS account - nothing shown)
    otherDashboards.at = Date.now();
  }
  const old = host.querySelector(':scope > .othernote'); if (old) old.remove();
  if (!otherDashboards.list.length || !host.isConnected) return;
  const n = document.createElement('div');
  n.className = 'popenstate othernote'; n.setAttribute('role', 'status');
  n.innerHTML = '<span>' + otherDashboards.list.map((o, i) => { const ps = o.projects && o.projects.length ? o.projects : o.project ? [o.project] : [];
    return `<div><b>Another Celeris dashboard of yours is running</b>: ${esc(o.url)} (process ${esc(o.pid)}${ps.length ? (ps.length > 1 ? ', projects ' : ', project ') + ps.map(esc).join(', ') : ''}${o.answers ? '' : ', not responding'}).${ps.length ? ` It keeps ${ps.length > 1 ? 'these projects' : 'its project'} open, so this dashboard can't open ${ps.length > 1 ? 'them' : 'that project'}.` : ''}
    <span class="pacts">${o.answers ? `<a class="btn" href="${esc(o.url)}" target="_blank" rel="noopener">Open that dashboard</a>` : ''}<button type="button" class="danger" data-stopother="${i}">Stop it</button></span></div>`; }).join('') + '</span>';
  host.prepend(n);
  n.querySelectorAll('[data-stopother]').forEach(b => b.onclick = async () => {
    if (await stopOtherDashboard(otherDashboards.list[+b.dataset.stopother])) { otherDashboards.at = 0; otherDashboardsNote(host, after); if (after) after(); }
  });
}
// the projects this dashboard serves (/api/projects/served): the header's list, shown when it serves more than this
// tab's, each with its running / queued / waiting jobs and Live session. A name shows that project in this tab (an
// open: it becomes the one opened last), ↗ in a new tab, ✕ closes it in this dashboard (refused while it has jobs to
// run or a Live session, unless confirmed). Asked at most every 10 s (60 s in a hidden tab).
let servedAt = 0, servedList = [];
function servedCounts(p) {
  const w = [p.running ? `${p.running} running` : '', p.queued ? `${p.queued} queued` : '', p.waiting ? `${p.waiting} waiting` : '', p.live ? 'Live session' : ''].filter(Boolean);
  return p.missing ? 'no project.db' : w.length ? w.join(' · ') : 'nothing running';
}
async function servedMenu(force = false) {
  const box = $('#servedmenu'); if (!box) return;
  if (!force && Date.now() - servedAt < (tabHidden() ? 60000 : 10000)) return;
  servedAt = Date.now();
  try { servedList = (await api('/api/projects/served')).served || []; } catch (e) { box.hidden = true; return; }   // (403: a project user's login - not shown)
  const others = servedList.filter(p => p.root !== PROJECT);
  box.hidden = !others.length;
  if (!others.length) { box.open = false; return; }
  const busy = others.filter(p => p.running || p.queued || p.waiting || p.live).length;
  $('#servedsum').innerHTML = `${servedList.length}<span class="srvl"> projects open</span>`;
  $('#servedsum').setAttribute('aria-label', `${servedList.length} projects open in this dashboard`);
  $('#servedsum').title = `this dashboard serves ${servedList.length} projects; ${busy} of the others ${busy === 1 ? 'has' : 'have'} jobs running, queued or a Live session`;
  $('#servedlist').innerHTML = servedList.map(p => { const me = p.root === PROJECT;
    const body = `<b>${esc(p.name)}${me ? ' <span class="badge">this tab</span>' : ''}</b><span class="muted">${esc(servedCounts(p))}</span>`;
    return `<div class="srvrow${me ? ' cur' : ''}">${me ? `<div class="srvshow" title="${esc(p.root)}">${body}</div>` : `<button type="button" class="srvshow" data-srvshow="${esc(p.root)}" title="${esc(p.root)}">${body}</button>`}${me ? '' : `<a class="quiet srvnew" href="/project?project=${encodeURIComponent(p.root)}" target="_blank" rel="noopener" title="show it in a new tab" aria-label="show ${esc(p.name)} in a new tab">↗</a><button type="button" class="quiet srvclose" data-srvclose="${esc(p.root)}" title="close it in this dashboard: its jobs no longer start here and another dashboard may open it (running jobs go on)" aria-label="close ${esc(p.name)} in this dashboard">✕</button>`}</div>`; }).join('');
  box.querySelectorAll('[data-srvshow]').forEach(b => b.onclick = async () => { box.open = false; if (await openProject(b.dataset.srvshow)) { location.hash = ''; } });
  box.querySelectorAll('[data-srvclose]').forEach(b => b.onclick = () => closeServed(b.dataset.srvclose));
}
async function closeServed(root) {
  const url = '/api/project/close?root=' + encodeURIComponent(root);
  try { await api(url, {root}); }
  catch (e) {
    if (e.status === 409 && confirm(e.message + '\n\nClose it anyway?')) {
      try { await api(url, {root, force: true}); } catch (e2) { alert(e2.message); }
    } else if (e.status !== 409) alert(e.message);
  }
  servedMenu(true);
}
let openSeq = 0;
// a project this dashboard serves already (the header's list): shown at once - its last list in this tab drawn
// (drawSeen), the open (which makes it the most recent: requests naming no project act on it), the job list, the
// queue and the home overview asked for together, not one after another
async function showServed(root, seq) {
  const name = esc(String(root).split(/[\\/]/).filter(Boolean).pop() || root);
  setProject(root);
  { const pm = $('#pmoved'); if (pm) pm.remove(); }
  servedAt = 0; openStatus('');
  $('#pdlg').open && $('#pdlg').close();
  current = null; noProject = false; clearTimeout(pollTimer);
  const opened = api('/api/project/open?root=' + encodeURIComponent(root), {root}).then(() => null, e => e);
  const seen = drawSeen(root);
  homeAsk(root);
  if (seen) showHome();                          // (its last overview in this tab, while the fresh one comes)
  await load();
  if (seq !== openSeq || PROJECT !== root) return false;
  if (!seen) showHome(); else if ($('#homeoverview')) showHome(true);
  const err = await opened;
  if (err && seq === openSeq && !err.closed) openStatus(openRefusal(err, name), 'err');
  return !err;
}
async function openProject(root, create = false, group = '') {
  // (a slow open answers as a task: api() waits for it; clicked twice or in two tabs: one open. The dashboard serves
  // several projects: this tab shows the one it opened, the others' tabs keep theirs. Two opens from this tab: the
  // newest one asked for wins)
  const seq = ++openSeq;
  if (!create && root !== PROJECT && servedList.some(p => p.root === root && !p.missing)) return showServed(root, seq);
  const name = esc(String(root).split(/[\\/]/).filter(Boolean).pop() || root);
  const btns = [...document.querySelectorAll('[data-open], #pmake')], was = btns.map(b => b.textContent);
  btns.forEach(b => { b.disabled = true; if (b.dataset.open === root) b.textContent = 'Opening…'; });
  const t0 = Date.now();
  const tick = () => {                             // what it waits for, from the open's task (webtasks.say) when it has one
    const s = Math.round((Date.now() - t0) / 1000);
    const w = [...taskWait.values()].find(x => x.d && x.d.what === 'opening the project');
    const step = w && w.d.step ? ` <span class="muted">· ${esc(w.d.step)}</span>` : '';
    const spin = '<span class="tkspin" aria-hidden="true"></span>';
    if (s < 10) openStatus(`${spin}<span>${create ? 'Making' : 'Opening'} <b>${name}</b>…${step}</span>`);
    else if (w) openStatus(`${spin}<span>Still ${create ? 'making' : 'opening'} <b>${name}</b> (${s} s)${step}. A large project, or one on a slow or network disk, can take a minute the first time it is opened.</span>`);
    else openStatus(`${spin}<span>Waiting for the dashboard to answer (${s} s). It may be busy; if this goes on, look at the window where the dashboard runs.</span>`);
  };
  tick();
  const timer = setInterval(tick, 500);
  let d, err = null;
  // (?root=: the request's subject is the project opened - its login and rights, not those of the tab's project)
  try { d = await api('/api/project/open?root=' + encodeURIComponent(root), create ? {root, create: true, ...(group ? {group} : {})} : {root}); } catch (e) { err = e; }
  clearInterval(timer);
  btns.forEach((b, i) => { b.disabled = false; b.textContent = was[i]; });
  if (err && err.status === 401 && err.data && err.data.login && seq === openSeq) {   // a project with users: its own login
    // (which serves it and lands on /project?project=<root>: adopted then; this tab's project stays as it is until then -
    // a login given up must not leave the tab naming a project it cannot reach)
    location.href = '/login?next=' + encodeURIComponent('/project') + '&project=' + encodeURIComponent(root);
    return false;
  }
  if (err) {
    openStatus(openRefusal(err, name), 'err');
    const o = err.data && err.data.other, sb = $('#popenstate [data-stopdash]');
    if (sb && o && o.own && o.can_stop) sb.onclick = () => stopOtherDashboard(o, root);
    return false;
  }
  openStatus('');
  if (d.superseded || seq !== openSeq) return false;
  setProject(d.root);
  { const pm = $('#pmoved'); if (pm) pm.remove(); }
  servedAt = 0;
  $('#pdlg').open && $('#pdlg').close();
  current = null; noProject = false;
  const seen = drawSeen(d.root);
  homeAsk(d.root);                               // (beside the job list)
  if (seen) showHome();
  await load();
  if (seq !== openSeq || PROJECT !== d.root) return false;
  showHome(seen);
  return true;
}
function recentRows(list, cur, open = []) {
  return list.map(p => `<div class="prow ${p.root === cur ? 'cur' : ''} ${p.exists ? '' : 'gone'}">
      <div style="min-width:0"><div class="pn">${esc(p.name || p.root.split(/[\\/]/).pop())}${p.root === cur ? ' <span class="badge">this tab</span>' : open.includes(p.root) ? ' <span class="badge">open in this dashboard</span>' : ''}</div>
        <div class="pp" title="${esc(p.root)}">${esc(p.root)}${p.exists ? '' : ' · not found (disk not mounted?)'}</div></div>
      <span class="muted when">${p.pending ? 'its disk is slow to answer' : p.exists ? `${p.jobs ?? '?'} jobs · changed ${ago(p.updated)}` : ''}</span>
      <span style="display:flex;gap:6px">${p.exists ? `<button class="go" data-open="${esc(p.root)}">Open</button>` : ''}<button class="quiet" data-forget="${esc(p.root)}" title="remove from this list (the folder is not touched)">✕</button></span></div>`).join('');
}
function wireRecent(box, after) {
  box.querySelectorAll('[data-open]').forEach(b => b.onclick = () => openProject(b.dataset.open));
  box.querySelectorAll('[data-forget]').forEach(b => b.onclick = async () => { await api('/api/projects/forget', {root: b.dataset.forget}); after(); });
}
async function projectDialog(mode = 'open', start = '') {
  const dlg = $('#pdlg'), body = $('#pdlgb'), foot = $('#pdlgf');
  $('#pdlgt').textContent = mode === 'create' ? 'New project' : 'Open a project';
  let rec = {projects: [], current: null};
  try { rec = await api('/api/projects'); } catch (e) {}
  const draw = async path => {
    let d;
    try { d = await api('/api/projects/browse?path=' + encodeURIComponent(path || '')); } catch (e) { body.innerHTML = `<p class="pnote">${esc(e.message)}</p>`; return; }
    const recent = mode === 'open' && rec.projects.length ? `<h3>Recent projects</h3><div class="plist" id="prec">${recentRows(rec.projects, PROJECT || rec.current, rec.open || [])}</div>` : '';
    body.innerHTML = `${recent}<h3>${mode === 'create' ? 'Where to make it' : 'Browse'}</h3>
      <div class="pathbar"><input id="ppathin" value="${esc(d.path)}" aria-label="folder path" spellcheck="false"><button id="ppathgo">Go</button>
        <button class="quiet" id="pphome" title="home folder">~</button>${d.parent ? '<button class="quiet" id="ppup" title="parent folder">↑</button>' : ''}</div>
      ${d.note ? `<div class="pnote">${esc(d.note)}</div>` : ''}${d.error ? `<div class="pnote">${esc(d.error)}</div>` : ''}
      <div class="crumbs">${d.crumbs.map((c, i) => (i > 1 ? '<span>/</span>' : '') + `<a href="#" data-go="${esc(c.path)}">${esc(c.name)}</a>`).join('')}</div>
      ${d.project ? `<div class="here"><span class="badge">project</span><b>${esc(d.project.name)}</b><span class="muted">${d.project.jobs ?? '?'} jobs · changed ${ago(d.project.updated)}</span>
        <span style="margin-left:auto">${mode === 'open' ? `<button class="go" data-open="${esc(d.path)}">Open this project</button>` : '<span class="muted">this folder is a project already</span>'}</span></div>` : ''}
      <div class="dirs">${d.dirs.length ? d.dirs.map(x => `<div class="dr" data-go="${esc(x.path)}" ${x.project ? `data-proj="${esc(x.path)}"` : ''} tabindex="0">
          <span aria-hidden="true">${x.project ? '◆' : '▸'}</span><span class="nm">${esc(x.name)}</span>
          ${x.project ? `<span style="display:flex;gap:8px;align-items:center"><span class="badge">project · ${x.project.jobs ?? '?'} jobs</span>${mode === 'open' ? `<button class="go" data-open="${esc(x.path)}">Open</button>` : ''}</span>` : '<span></span>'}</div>`).join('')
        : '<div class="muted" style="padding:10px">No sub-folders.</div>'}${d.truncated ? '<div class="muted" style="padding:8px 10px">… more folders not shown: type the path</div>' : ''}</div>`;
    if (mode === 'create') {
      foot.innerHTML = `<span class="muted" style="margin-right:auto">${d.empty ? 'This folder is empty: the project can go here, or in a new sub-folder.' : 'A new sub-folder for the project:'}</span>
        <input id="pnew" placeholder="new folder name" style="width:220px" aria-label="new folder name">
        <input id="pgroup" placeholder="lab group (optional)" style="width:150px" aria-label="the lab group the project folder belongs to" title="the folder given to this group (group read / write, new files keep the group: docs/multi-user.md); empty: as the folder above"><button class="go" id="pmake">Create project</button>`;
      $('#pmake').onclick = () => {
        const nm = $('#pnew').value.trim();
        if (!nm && !d.empty) { $('#pnew').focus(); return; }
        if (nm && /[\\/]/.test(nm)) { alert('A folder name, not a path'); return; }
        openProject(nm ? d.path.replace(/\/$/, '') + '/' + nm : d.path, true, $('#pgroup').value.trim());
      };
    } else foot.innerHTML = '<span class="muted" style="margin-right:auto">◆ marks project folders (they hold project.db). Double-click a project to open it.</span><button id="pcancel">Cancel</button>';
    if ($('#pcancel')) $('#pcancel').onclick = () => dlg.close();
    const go = p => draw(p);
    $('#ppathgo').onclick = () => go($('#ppathin').value.trim());
    $('#ppathin').onkeydown = e => { if (e.key === 'Enter') go($('#ppathin').value.trim()); };
    $('#pphome').onclick = () => go(d.home);
    if ($('#ppup')) $('#ppup').onclick = () => go(d.parent);
    body.querySelectorAll('.crumbs [data-go]').forEach(a => a.onclick = e => { e.preventDefault(); go(a.dataset.go); });
    body.querySelectorAll('.dr').forEach(r => {
      r.onclick = e => { if (!e.target.closest('button')) go(r.dataset.go); };
      r.onkeydown = e => { if (e.key === 'Enter') go(r.dataset.go); };
      if (r.dataset.proj && mode === 'open') r.ondblclick = () => openProject(r.dataset.proj);
    });
    body.querySelectorAll('.here [data-open], .dr [data-open]').forEach(b => b.onclick = e => { e.stopPropagation(); openProject(b.dataset.open); });
    const pr = $('#prec');
    if (pr) wireRecent(pr, async () => { rec = await api('/api/projects'); draw(d.path); });
    if (mode === 'open') otherDashboardsNote(body);  // (this account's other dashboards: named, with Open / Stop)
  };
  await draw(start);
  if (!dlg.open) dlg.showModal();
}
$('#pdlgx').onclick = () => $('#pdlg').close();
$('#open').onclick = () => projectDialog('open');
$('#create').onclick = () => projectDialog('create');
// no project open: the start page lists the remembered projects
let noProject = false, missingRoot = '';
async function showStart() {
  let rec = {projects: []};
  try { rec = await api('/api/projects'); } catch (e) {}
  const gone = missingRoot ? `<p class="popenstate err"><span><b>There is no Celeris project in ${esc(missingRoot)}</b> (that folder has no project.db: a typing error in --project, a moved folder, or a disk that is not connected). Open a project below.</span></p>` : '';
  $('#main').innerHTML = `<div class="start"><h1>Celeris</h1>${gone}<p class="muted">No project is open. Open one you used before, browse for a project folder, or start a new one.</p>
    <div style="display:flex;gap:10px;margin:14px 0 22px"><button class="go" id="sbrowse">Browse for a project…</button><button id="snew">New project…</button><button id="stut" title="public single-particle and tomography datasets, downloaded only when you ask; a panel walks you through the job pages">Learn on a tutorial dataset…</button></div>
    ${rec.projects.length ? `<h3 class="muted" style="font-size:12px;text-transform:uppercase;letter-spacing:.06em">Recent projects</h3><div class="plist" id="srec">${recentRows(rec.projects, null, rec.open || [])}</div>` : ''}</div>`;
  $('#sbrowse').onclick = () => projectDialog('open');
  $('#snew').onclick = () => projectDialog('create');
  $('#stut').onclick = () => window.CelerisLearn && CelerisLearn.page();
  if ($('#srec')) wireRecent($('#srec'), showStart);
  servedMenu(true);
  otherDashboardsNote($('#main .start'));          // (this account's other dashboards: named, with Open / Stop)
}

window.addEventListener('hashchange', () => { closeMenus(null); const [h, sub] = parseHash();
  if (!h) { if (!noProject && projectLoaded && !$('#homeoverview')) showHome(); return; }      // Back to the project's home
  const m = /^\d/.test(h) && jobs.find(j => j.name.startsWith(h)); if (!m) return;
  const was = hashSubJob === m.name ? hashSub : ''; hashSub = sub; hashSubJob = m.name;
  pageIntent = {job: '', views: new Set()};      // (Back, Forward, an edited address: not an action on the page)
  if (m.name !== current || sub !== was) showJob(m.name); });
const typesReady = loadTypes();          // the job pages name job types: shown once the names are in
if (location.hash.length > 1) { const [h, sub] = parseHash(); current = h; hashSub = sub; hashSubJob = sub ? h : ''; }
// ?open=exemplar (the `exemplar` command's address, celeris/exemplar.py): the user asked for the editor - the page opens
// on it once; the parameter leaves the address, so a reload or a copied link shows the job's first screen
const openAsked = (() => { try { const u = new URL(location.href); const v = u.searchParams.get('open'); if (!v) return '';
  u.searchParams.delete('open'); history.replaceState(history.state, '', u.pathname + u.search + u.hash); return v; } catch (e) { return ''; } })();
const MAIN0 = $('#main').innerHTML;      // the first page shows once the jobs and types are in, unless the user went elsewhere
// /project?project=<root> (the project list's "new tab" link, a project user's login - which serves its project): this
// tab shows that project only when this dashboard serves it and the requester may see it (`adopt`): a link from another
// site naming a project not served never gets it opened by this page's next call
const adoptAsked = (async () => { try { const u = new URL(location.href); const v = u.searchParams.get('project'); if (!v) return;
  u.searchParams.delete('project'); history.replaceState(history.state, '', u.pathname + u.search + u.hash);
  // (named in the header: in a dashboard with project users, the subject whose login lets this tab see the list)
  const r = await fetch('/api/projects/served', {headers: {'X-Celeris-Project': encodeURIComponent(v)}}); const d = r.ok ? await r.json() : {};
  if (d.adopt) setProject(v); } catch (e) {} })();
// the first load waits for every script of the page (DOMContentLoaded): its answer can come back while the scripts
// after dash.js are still loading, and drawing then called their functions before they existed
const dashDomReady = new Promise(r => document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', r, {once: true}) : r());
Promise.all([Promise.all([adoptAsked, dashDomReady]).then(() => load()), typesReady]).then(() => { if (!projectLoaded) { $('#main').innerHTML = '<div class="empty" id="connection-start">Waiting for the dashboard connection…</div>'; return; } if (noProject) return showStart(); const m = current && jobs.find(j => j.name.startsWith(current)); if (m && hashSubJob === current) hashSubJob = m.name; if (m && openAsked === 'exemplar' && /^exemplar/.test(hashSub)) CelerisRoute.want(m.name, 'exemplar'); if (m) showJob(m.name); else if ($('#main').innerHTML === MAIN0) showHome(); })
  // Plotly (the job pages' plots, ~1.5 s to load and start) loaded once the first page is drawn, so a job's first plot
  // does not wait for it
  .then(() => setTimeout(() => { if (interactive && window.CelerisPlots) CelerisPlots.plotly().catch(() => {}); }, 300));


// a setting that acts only when another has some values (uimeta.WHEN, f.when = {setting, values}): its row shown only
// then; outside them the form sends its default (the value did nothing there; the job would refuse another)
function whenOn(f) {
  if (!f.when) return true;
  const c = document.getElementById('f_' + f.when.setting);
  if (!c) return true;
  let v = String(c.type === 'checkbox' ? c.checked : c.value).trim().toLowerCase();
  if (v === '' && f.when.default != null) v = String(f.when.default).trim().toLowerCase();   // ("" = the default: mask
                                                                                              // "" is auto, as the job reads it)
  return f.when.values.map(x => String(x).toLowerCase()).includes(v);
}
// a setting whose default follows another setting (uimeta.DEFAULT_BY, f.default_by = {setting, values: {value: default}}):
// when that setting changes, a value still at the old choice's default takes the new choice's; a value the user typed
// stays
function formDefaultBy(t) {
  (t.settings || []).filter(f => f.default_by).forEach(f => {
    const c = document.getElementById('f_' + f.default_by.setting), el = document.getElementById('f_' + f.name);
    if (!c || !el) return;
    const dflt = v => { const d = f.default_by.values[String(v).trim().toLowerCase()]; return String(d != null ? d : f.default); };
    let was = c.value;
    c.addEventListener('change', () => {
      if (String(el.value).trim() === dflt(was)) { el.value = dflt(c.value); el.dispatchEvent(new Event('input', {bubbles: true})); }
      was = c.value;
    });
  });
}
function formWhen(t, edit = null) {
  const fs = (t.settings || []).filter(f => f.when);
  const named = el => !['', '0', 'none'].includes(String(el.value || '').trim().toLowerCase());
  const show = () => fs.forEach(f => {   // (an edit: a setting naming a job stays shown while it names one - the job
    const el = document.getElementById('f_' + f.name), row = el && el.closest('.fr');   // refuses it in another mode
    if (row) row.hidden = !whenOn(f) && !(f.ref && edit && named(el));                  // and says to clear it)
  });
  [...new Set(fs.map(f => f.when.setting))].forEach(n => {
    const c = document.getElementById('f_' + n);
    if (c) c.addEventListener('change', show);
  });
  show();
}

// The 3D view's programs and, for a browser that has used it, the ray tracer's compiled while the page is idle
// (volume.js prewarm: the browser keeps them for its session - the first view then opens without a 3 s wait and the
// first switch to ray tracing takes ~0.5 s instead of ~10 s, measured with Chrome, Direct3D 11). Nothing on a software
// renderer or without parallel compiling; the page never waits for it.
if (typeof window !== 'undefined' && window.CelerisVolume && window.CelerisVolume.prewarm) {
  setTimeout(() => (window.requestIdleCallback || (f => setTimeout(f, 0)))(() => {
    window.CelerisVolume.prewarm().then(r => { if (/[?&]rtdebug=1\b/.test(location.search)) console.log('[rt] warm-up', r); });
  }, {timeout: 15000}), 5000);
}
