// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Denoised switch of the micrograph viewers (the manual picker web/picker.js, the micrograph panel dash.js
// stageMicPanel): whether these micrographs have a Denoise job, what it is doing, and starting one.
//   const c = CelerisDenoise.control({job, api, el, onState, onHas});
//   c.update(stem, nextStem)   the micrograph shown (and the next): the state again, asked to be denoised first
//   c.start()                  the Denoise job of these micrographs made and queued now (one per MotionCtf job)
//   c.cpu()                    the micrograph shown (and the next) denoised on the CPU even while a Denoise job is
//                              denoising (the line's "on the CPU"; sticky for this viewer)
// o.on(): the viewer shows denoised pictures now (its switch). Only then are the micrograph shown and the next one
// asked of the dashboard's CPU fallback (cpudenoise.py, /api/project/denoise/cpu): while it has no Denoise job's
// picture and no Denoise job of these micrographs is denoising (the state's cpu.advised), the general network on the
// CPU, ~6 s each; a Denoise job's picture replaces the CPU one as soon as it exists.
// The server's /api/project/denoise/state (denoise_api.py) is the only evidence that denoised pictures exist: a
// dashboard older than it answers 404, and the switch stays hidden (such a server sent the raw picture for
// micraw.png?denoised=1, so a switch shown on a loaded picture did nothing). Polls only while a Denoise job is queued
// or running (every POLL_MS, slower in a hidden tab), one small request on the micrograph shown.
(function (root, factory) {
  const core = factory();
  if (typeof module === 'object' && module.exports) module.exports = core;
  else root.CelerisDenoise = core;
}(typeof self !== 'undefined' ? self : this, function () {
'use strict';
const POLL_MS = 4000, HIDDEN_MS = 15000, CPU_POLL_MS = 1500;   // (CPU: the picture within ~2 s of being made)
const CPU_AGAIN_MS = 60e3;     // a CPU request is sent again this often while it is wanted (cpudenoise.STALE_S 120 s)
const CPU_LOST_MS = 3000;      // a queued request the state no longer shows (dashboard restarted, viewer evicted) is
const CPU_LOST_TRIES = 3;      // sent again after this long, this many times per micrograph
const CPU_BACKOFF_MS = 5000, CPU_BACKOFF_MAX_MS = 300e3;   // a failing request: again after 5 s, doubling to 5 min
const ACTIVE = ['queued', 'waiting', 'running'];
const span = s => s < 90 ? `${Math.max(1, Math.round(s))} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${String(Math.round(s % 3600 / 60)).padStart(2, '0')} min`;
const num = n => (+n || 0).toLocaleString('en-US');
const EXPLAIN = 'Denoising runs as Denoise jobs from the queue: a quick pass with the general network first (about a minute on a GPU), then the full model - a network trained on 48 micrographs, up to 5 minutes, once 50 exist or the motion correction has ended - whose pictures replace the quick ones. Both learn from the ' +
  'even / odd frame sums of these micrographs\' movies (Noise2Noise) and denoise every micrograph - the one on screen first. The denoised pictures are for looking and picking by eye only: particles are ' +
  'always cut from the micrographs themselves.';

// what the switch says about a state (pure: node tests it). st = /denoise/state's answer (null: a server without it).
// -> {show: the switch is offered, text, kind ('' | 'busy' | 'warn' | 'bad'), job (name to link), action ('again' |
// 'resume' | null), active (polling), has (this micrograph's picture exists)}
function describe(st) {
  return withCpu(st, describeJobs(st));
}

function describeJobs(st) {
  const out = {show: !!st, text: '', kind: '', job: null, action: null, active: false, has: !!(st && st.has)};
  if (!st) return out;
  const j = st.job;
  if (!j) { out.text = 'not denoised yet: choosing Denoised starts a Denoise job'; out.title = EXPLAIN; return out; }
  const n = j.name.slice(0, 3), nm = `Denoise job ${n}`;
  out.job = j.name; out.active = ACTIVE.includes(j.status); out.title = EXPLAIN;
  const trainLeft = j.left_s != null ? j.left_s : j.train_s != null ? j.train_s + 30 : null;
  const training = `Training a denoiser on these micrographs (${nm})…` + (trainLeft != null ? ` ~${span(trainLeft)}${j.left_s != null ? ' left' : ''}` : '');
  if (j.status === 'queued' || j.status === 'waiting') {
    out.kind = 'busy';
    out.text = `${nm} queued` + (j.gpu_wait ? ', waiting for a free GPU' : j.follow ? ': starts beside the motion correction' : '') + ' - it trains a denoiser, then denoises every micrograph';
  } else if (j.status === 'running') {
    out.kind = 'busy';
    if (j.phase === 'waiting') out.text = `${nm} waits for ${num(j.train_items || 50)} micrographs to train on (${num(j.waiting_for)} so far)`;
    else if (j.phase === 'denoising') {
      const of = j.todo || j.total;
      out.text = `Denoising: ${num(j.done)}${of ? ' of ' + num(of) : ''} micrographs (${nm})` + (out.has ? '' : ' - this one next');
    } else out.text = training;
  } else if (j.status === 'finished') {
    if (typeof j.gain_db === 'number' && j.gain_db <= 0) {
      out.kind = 'warn';
      out.text = `${nm}: the held-out check found no gain (${j.gain_db > 0 ? '+' : ''}${j.gain_db.toFixed(1)} dB) - the denoised pictures are no better than the raw ones`;
    } else if (!out.has) { out.kind = 'warn'; out.text = `${nm} did not denoise this micrograph`; }
    else out.text = `${nm}` + (typeof j.gain_db === 'number' ? ` · held-out ${j.gain_db > 0 ? '+' : ''}${j.gain_db.toFixed(1)} dB` : '');
  } else if (j.status === 'failed') {
    out.kind = 'bad'; out.action = 'again';
    out.text = `${nm} failed` + (j.error ? `: ${j.error}` : '');
  } else if (j.status === 'cancelled') {
    out.kind = 'bad'; out.action = 'again';
    out.text = `${nm} was stopped` + (j.done ? ` after ${num(j.done)} micrographs` : '');
  } else if (j.status === 'cleared') {
    out.kind = 'warn'; out.action = 'again';
    out.text = `${nm} was cleared (its pictures moved to the Trash): Run again makes them again`;
  } else out.text = `${nm}: ${j.status}`;
  return withFull(st, out);
}

// the switch's two jobs: the quick pass (a general-network first view, denoise.QUICK_SETTINGS) and the full model (48
// micrographs from scratch, made with it; the queue starts it at 50 micrographs or the input's end): which network the
// picture comes from, and where the full model is
function withFull(st, out) {
  const j = st.job;
  const many = st.full_models > 1 ? ` (${st.full_models} full models for these micrographs: the newest is shown)` : '';
  if (!(st.shown_quick || (j && j.quick))) { if (many) out.text += many; return out; }
  const f = st.full;
  let full = '';
  if (f) {
    const fn = `job ${f.name.slice(0, 3)}`;
    if ((f.status === 'queued' || f.status === 'waiting') && f.need && f.waiting_for != null && f.waiting_for < f.need)
      full = `full model (${fn}) starts when ${num(f.need)} micrographs exist (${num(f.waiting_for)} so far)`;
    else if (f.status === 'queued' || f.status === 'waiting') full = `full model (${fn}) queued` + (f.gpu_wait ? ', waiting for a free GPU' : '');
    else if (f.status === 'running') {
      if (f.phase === 'waiting') full = `full model (${fn}) waits for ${num(f.train_items || 50)} micrographs (${num(f.waiting_for)} so far)`;
      else if (f.phase === 'denoising') full = `full model (${fn}) denoising: ${num(f.done)}${f.todo ? ' of ' + num(f.todo) : ''}`;
      else {
        const left = f.left_s != null ? f.left_s : f.train_s != null ? f.train_s + 30 : null;
        full = `full model (${fn}) training` + (left != null ? ` ~${span(left)}${f.left_s != null ? ' left' : ''}` : '');
      }
    } else if (f.status === 'failed' || f.status === 'cancelled') {
      full = `full model (${fn}) ${f.status === 'failed' ? 'failed' : 'was stopped'}`; out.kind = 'bad'; out.action = 'again';
      out.job = f.name;
    } else if (f.status === 'cleared') {
      full = `full model (${fn}) cleared (its pictures moved to the Trash)`; out.action = 'again'; out.job = f.name;
    } else if (f.status === 'finished') full = `full model (${fn}) done`;
    out.active = out.active || ACTIVE.includes(f.status);
  }
  const quick = j && j.quick && ACTIVE.includes(j.status) && !st.has ? out.text : 'Quick view (general network)';
  out.text = quick + (full ? ' · ' + full : '') + many;
  out.active = out.active || !!(j && ACTIVE.includes(j.status));       // (polls while either job works: an open page
  if (out.kind !== 'bad') out.kind = f && !ACTIVE.includes(f.status) ? '' : 'busy';    // takes the full picture)
  return out;
}

// the CPU fallback (cpudenoise.py; st.cpu from /denoise/state): only where no Denoise job's picture exists. -> out.has
// also for a CPU picture, out.cpu (queued / running: fast polls), out.cpuAction (the "on the CPU" link: a Denoise job
// is denoising these micrographs, so the CPU is not used by itself)
function withCpu(st, out) {
  const c = st && st.cpu;
  if (!c || st.has || !st.job) return out;           // (no Denoise job: the switch is off on every page - no CPU picture)
  const est = `~${span(c.est_s || 6)}`;
  let t = '';
  if (c.has) t = 'this micrograph: general network on the CPU, until a Denoise job\'s picture of it exists';
  else if (c.state === 'running') { t = `denoising this micrograph on the CPU (${est})`; if (out.kind !== 'bad') out.kind = 'busy'; }
  else if (c.state === 'queued') { t = `queued for the CPU (${est} each${c.ahead ? `, ${c.ahead} before it` : ''})`; if (out.kind !== 'bad') out.kind = 'busy'; }
  else if (c.state === 'failed') t = `CPU denoising failed: ${c.error || 'unknown error'}`;
  else if (c.refused && c.advised) t = `no CPU denoising: ${c.refused}`;
  if (c.ask_error && !c.has) { t = (t ? t + ' · ' : '') + `CPU denoising could not be asked for: ${c.ask_error}`; if (out.kind !== 'bad') out.kind = 'warn'; }
  if (t) out.text = out.text ? `${out.text} · ${t}` : t;
  out.cpu = c.state === 'running' || c.state === 'queued';
  out.active = out.active || out.cpu;
  out.has = out.has || !!c.has;
  if (!c.has && !c.state && !c.refused && !c.advised && st.job) out.cpuAction = true;
  return out;
}

const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

// the status line's HTML (a link to the job, a button to run a failed / stopped one again)
function html(d) {
  if (!d.text) return '';
  const link = d.job ? ` <a href="#${esc(d.job.slice(0, 3))}" class="dnz-link" title="open the Denoise job">open</a>` : '';
  const btn = d.action === 'again' ? ' <button type="button" class="dnz-again" title="the same Denoise job again: what it made is kept">Run again</button>' : '';
  const cpu = d.cpuAction ? ' <button type="button" class="dnz-cpu" title="the micrograph shown and the next one denoised on this computer\'s CPU with the general network (~6 s each), without waiting for the Denoise job">on the CPU</button>' : '';
  return `<span class="dnz-t ${esc(d.kind)}" title="${esc(d.title || '')}">${esc(d.text)}</span>${link}${btn}${cpu}`;
}

const IDLE_TRIES = 8, IDLE_MAX_MS = 60e3;   // switched on and no job seen: polls back off to a minute, 8 of them
const WANT_AGAIN_MS = 240e3;   // a request is sent again this often (denoise.WANT_TTL_S 600 s forgets one; the server
                               // writes the same stems again after 300 s)
function control(o) {
  let stem = '', next = '', st, timer = null, seq = 0, gone = false, asked = '', askedAt = 0, hadHas = '';
  let started = false, idle = 0;      // (switched on, no job seen yet: polled with a bounded back-off)
  let cpuForce = false, cpuAsked = '', cpuAskedAt = 0;
  let cpuQueued = [], cpuUntil = 0, cpuLost = 0, cpuErr = '', cpuFails = 0, cpuRetryAt = 0;
  const viewer = o.viewer || 'v' + Math.random().toString(36).slice(2, 10);    // (the server keeps 2 per viewer)
  const on = () => !!(o.on && o.on());
  const now = o.now || (() => Date.now());
  const el = o.el;
  const alive = () => !gone && (!el || el.isConnected);
  const hidden = () => typeof document !== 'undefined' && document.hidden;
  // the state with this page's own news merged in: a CPU request the server refused or did not answer (while the
  // switch is on: unticked, nothing is being asked for)
  const seen = () => st === undefined ? null : st && st.cpu && cpuErr && on() ? Object.assign({}, st, {cpu: Object.assign({}, st.cpu, {ask_error: cpuErr})}) : st;
  const render = () => {
    const d = describe(seen());
    if (!on()) d.cpuAction = false;                   // (the switch off: the link would ask for nothing)
    if (el) {
      el.innerHTML = html(d); el.hidden = !d.text;
      const b = el.querySelector('.dnz-again'); if (b) b.onclick = () => start(true);
      const bc = el.querySelector('.dnz-cpu'); if (bc) bc.onclick = () => cpu();
    }
    return d;
  };
  const want = () => {
    const j = st && st.job, f = st && st.full;
    const forFull = !!(st && st.has && st.shown_quick && f && ACTIVE.includes(f.status));   // (a quick picture: the
    if (!j || !(ACTIVE.includes(j.status) || forFull) || (st.has && !forFull) || !stem) return;  // full model's first)
    const k = [j.name, j.status, f && f.name, f && f.status, stem, next].join('|');   // (again when a job's state
    if (k === asked && now() - askedAt < WANT_AGAIN_MS) return;                       // changes, and before it expires)
    asked = k; askedAt = now();
    o.api('/api/project/denoise/want', {job: o.job, stems: [stem, next].filter(Boolean)}).catch(() => { asked = ''; });
  };
  // the micrograph shown and the next one asked of the CPU fallback: the switch on (o.on: the page's own rule, as its
  // box shows it), a Denoise job of these micrographs there, no Denoise job's picture of it, none denoising
  // (cpu.advised) or the user's choice. Sent again when either micrograph changes, every CPU_AGAIN_MS while wanted,
  // and when a queued one has gone from the server (restart, viewer evicted: at most CPU_LOST_TRIES times); a failing
  // request is shown on the line and tried again with a growing pause. The answer is awaited: its queued stems keep
  // the page polling (cpuUntil) until their pictures can exist, so a picture made after a slow request is still shown.
  const cpuAsk = async () => {
    const c = st && st.cpu;
    if (!c || !stem || !on() || !st.job || c.refused || st.has) return false;
    if (!(c.advised || cpuForce || c.has)) return false;
    if (c.has && !next) return false;
    const k = [stem, next, cpuForce].join('|');
    const t = now();
    let due;
    if (k !== cpuAsked) { due = true; cpuLost = 0; }
    else if (cpuErr) due = t >= cpuRetryAt;
    else if (c.state === 'failed') due = false;       // (said on the line; again only when the micrographs change)
    else if (!c.has && !c.state && cpuQueued.includes(stem) && t - cpuAskedAt > CPU_LOST_MS && cpuLost < CPU_LOST_TRIES) { due = true; cpuLost++; }
    else due = t - cpuAskedAt >= CPU_AGAIN_MS;
    if (!due) return false;
    cpuAsked = k; cpuAskedAt = t;
    try {
      const r = await o.api('/api/project/denoise/cpu', {job: o.job, stems: [stem, next].filter(Boolean), viewer, force: cpuForce});
      cpuErr = ''; cpuFails = 0;
      cpuQueued = (r && r.queued) || [];
      if (cpuQueued.length) cpuUntil = now() + ((+(r && r.est_s) || 6) * (cpuQueued.length + 1) + 20) * 1000;
      return true;
    } catch (e) {
      cpuErr = String((e && e.message) || e || 'no answer').slice(0, 200);
      cpuRetryAt = now() + Math.min(CPU_BACKOFF_MAX_MS, CPU_BACKOFF_MS * 2 ** cpuFails++);
      return false;
    }
  };
  const poll = async () => {
    clearTimeout(timer); timer = null;
    if (!alive()) return;
    const my = ++seq, at = stem;
    let s;
    try { s = await o.api(`/api/project/denoise/state?job=${encodeURIComponent(o.job)}&stem=${encodeURIComponent(at)}`); }
    catch (e) { s = /not found/i.test(String(e && e.message)) ? null : st; }      // (404: a server without it)
    if (my !== seq || !alive()) return;
    st = s;
    want();
    await cpuAsk();
    if (my !== seq || !alive()) return;
    const d = render();
    if (o.onState) o.onState(st, d);
    // (keyed by the job whose picture it is: the quick pass's picture, then the full model's, is news twice)
    const hk = at + '|' + ((st && st.src) || '');
    if (d.has && at && at === stem && hadHas !== hk) { hadHas = hk; if (o.onHas) o.onHas(at, (st && st.src) || ''); }
    if (st && st.job) idle = 0;
    const c = st && st.cpu, t = now();
    const pending = on() && !!c && !c.has && !st.has && (d.cpu || t < cpuUntil);     // (a CPU picture to come)
    if (pending) timer = setTimeout(poll, hidden() ? HIDDEN_MS : CPU_POLL_MS);
    else if (d.active) timer = setTimeout(poll, hidden() ? HIDDEN_MS : POLL_MS);
    else if (cpuErr && on()) timer = setTimeout(poll, Math.max(CPU_POLL_MS, cpuRetryAt - t));   // (the back-off's retry)
    else if (started && !(st && st.job) && idle < IDLE_TRIES)        // (the job not in the catalog yet)
      timer = setTimeout(poll, Math.min(IDLE_MAX_MS, POLL_MS * 2 ** idle++));
  };
  const update = (s, n) => {
    if (s !== stem) hadHas = '';
    stem = s || ''; next = n || '';
    return poll();
  };
  const start = async again => {
    if (st === null) return null;                    // (a server without Denoise jobs)
    ++seq;                                           // (a poll answered meanwhile does not put the old line back)
    if (el) { el.hidden = false; el.innerHTML = `<span class="dnz-t busy" title="${esc(EXPLAIN)}">Starting a Denoise job for these micrographs…</span>`; }
    try {
      const r = await o.api('/api/project/denoise/start', {job: o.job, again: !!again});
      started = true; idle = 0;
      if (o.onStarted) o.onStarted(r);
      await poll();
      return r;
    } catch (e) {
      if (el) { el.hidden = false; el.innerHTML = `<span class="dnz-t bad">Could not start denoising: ${esc(e.message)}</span>`; }
      return null;
    }
  };
  const cpu = () => { cpuForce = true; cpuAsked = ''; return poll(); };
  return {update, start, poll, cpu, state: () => st, info: () => describe(seen()),
          destroy: () => {
            gone = true; clearTimeout(timer);
            if (cpuAsked) o.api('/api/project/denoise/cpu', {job: o.job, stems: [], viewer}).catch(() => {});   // (its 2 dropped)
          }};
}

return {describe, html, control, EXPLAIN};
}));
