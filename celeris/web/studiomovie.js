// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Movies in the Studio (docs/studio.md "Movies"; path tracing works while recording): a movie is a script of commands on a timeline of frames (its timed commands in the form of the UCSF ChimeraX command language) - `movie record` keeps every
// command run from then on (typed, from a panel, the mouse's view lines) at the frame the timeline has reached; a timed
// command runs over its frames from there, side by side with the others, and `wait N` moves the timeline on:
//   turn y 2 180         2 degrees a frame about the screen's y, 180 frames (ChimeraX's turn axis angle frames)
//   rock y 30 60         to and fro over 30 degrees, one cycle in 60 frames (cycles n)
//   roll y 120           one whole turn in 120 frames (turns n), the first frame after the start
//   move x 0.5 40        0.5 Å a frame along the screen's x for 40 frames; zoom 2 frames 60: twice as large over 60
//   view name top        the view saved under a name (with the scene); view top frames 60: to it in 60 frames
//                        (the turn by spherical interpolation of the quaternions, the centre and shift in proportion,
//                        the distance geometrically; rate sinusoidal by default, rate linear)
//   morph #1 #2 frames 120 [method corkscrew | linear] [same true] [rate linear | sinusoidal] (web/studiomorph.js)
//   fade #2 out frames 30 | fade #2 in frames 30
//   wait 30 | wait       (until every timed command has ended)
//   any other command    at its frame (color /A red, show :ATP atoms, lighting soft ...)
//   movie record | stop | play | frame N | script | clear | encode NAME.mp4 [framerate 30] [quality high | medium | low
//   | lossless] [width w] [height h] [samples n] [trace true | false] [supersample k] [denoise temporal | off] [format
//   mp4 | webm]
// Frames are drawn by the interactive renderer or the path tracer (trace true, or the scene's own path tracing): each
// frame its samples with the denoiser, the tracer's random numbers the same for every frame (its scrambled Sobol points
// depend on the pixel and the sample's number alone), so the remaining noise stays put instead of flickering; denoise
// temporal adds ffmpeg's adaptive temporal averaging (atadenoise) of neighbouring frames, which leaves moving edges.
// Encoded on the server (ffmpeg on the PATH, else the imageio-ffmpeg package: H.264 MP4), else in the browser (WebCodecs
// VP9 / VP8 WebM, else MediaRecorder WebM) - the result says which.
//   M.parse(line, views) -> a timed action or null; M.compile(lines, views) -> {events, frames}; M.interpCamera(a, b, t),
//   M.slerp(qa, qb, t), M.ease(rate, t) (pure: tests/test_studio_movie.py)
//   M.mount(page), M.register(CMD), M.recorded(lines), M.panel(el)
(function (root) {
  'use strict';
  const MAX_FRAMES = 20000;

  // ------------------------------------------------------------------ cameras
  const qnorm = q => { const l = Math.hypot(...q) || 1; return q.map(x => x / l); };
  // spherical interpolation of unit quaternions [x, y, z, w], the shorter way round
  function slerp(a, b, t) {
    a = qnorm(a); b = qnorm(b);
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) { b = b.map(x => -x); d = -d; }
    if (d > 0.9995) return qnorm(a.map((x, i) => x + t * (b[i] - x)));
    const th = Math.acos(Math.min(1, d)), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
    return a.map((x, i) => wa * x + wb * b[i]);
  }
  const RATES = ['linear', 'sinusoidal'];
  const ease = (rate, t) => { t = Math.max(0, Math.min(1, t)); return rate === 'sinusoidal' ? 0.5 - 0.5 * Math.cos(Math.PI * t) : t; };
  // a camera {rotation [qx, qy, qz, qw], center [x, y, z] Å, shift [x, y] Å, distance Å} between two: the turn by slerp, the
  // centre and the shift in proportion, the distance geometrically (a zoom at an even pace)
  function interpCamera(a, b, t) {
    const lerp = (x, y) => x.map((v, i) => v + t * (y[i] - v));
    return {rotation: slerp(a.rotation, b.rotation, t), center: lerp(a.center, b.center), shift: lerp(a.shift || [0, 0], b.shift || [0, 0]),
      distance: Math.exp(Math.log(a.distance) + t * (Math.log(b.distance) - Math.log(a.distance)))};
  }

  // ------------------------------------------------------------------ the timed commands
  const tokens = line => { const out = [], re = /"([^"]*)"|'([^']*)'|(\S+)/g; let m; while ((m = re.exec(String(line || '')))) out.push(m[1] ?? m[2] ?? m[3]); return out; };
  const isNum = v => v != null && String(v).trim() !== '' && Number.isFinite(+v);
  const AXES = ['x', 'y', 'z'];
  const frameCount = (v, what) => {
    const n = +v;
    if (!Number.isInteger(n) || n < 1 || n > MAX_FRAMES) throw new Error(`${what}: frames, a whole number 1 - ${MAX_FRAMES} (not '${v}')`);
    return n;
  };
  // key value options after the positional words
  function opts(args, keys, what) {
    const o = {}, rest = [];
    for (let i = 0; i < args.length; i++) {
      const k = String(args[i]).toLowerCase(), key = keys.find(x => x.toLowerCase() === k);
      if (key && i + 1 < args.length) { o[key] = args[++i]; continue; }
      if (key) throw new Error(`${what}: ${key} needs a value`);
      rest.push(args[i]);
    }
    return [o, rest];
  }
  // other modules' timed commands (web/studiostates.js: state #1 1-10 frames 40): name -> {parse(args) -> an action
  // {frames, ...} or null (instant), begin(P, act) -> its start's context, step(P, act, k, ctx)}
  const TIMED = {};
  function timed(name, def) { TIMED[name] = def; }
  // a line -> a timed action {kind, frames, ...} | {kind: 'wait', frames | null} | null (an instant command)
  function parse(line, views = {}) {
    const t = tokens(line); if (!t.length) return null;
    const cmd = t[0].toLowerCase(), a = t.slice(1);
    if (cmd === 'wait') {
      if (a.length > 1) throw new Error('wait: a number of frames, or nothing (until the timed commands end)');
      return {kind: 'wait', frames: a.length ? frameCount(a[0], 'wait') : null};
    }
    if (Object.hasOwn(TIMED, cmd)) { const r = TIMED[cmd].parse(a); return r ? Object.assign({}, r, {kind: cmd}) : null; }
    if (cmd === 'turn' || cmd === 'move') {
      // ChimeraX's form: turn AXIS ANGLE FRAMES (angle a frame), move AXIS DISTANCE FRAMES; also ... frames N
      const [o, rest] = opts(a, ['frames'], cmd);
      const n = o.frames != null ? frameCount(o.frames, cmd) : rest.length === 3 && AXES.includes(String(rest[0]).toLowerCase()) && isNum(rest[1]) && isNum(rest[2]) ? frameCount(rest[2], cmd) : 0;
      if (!n) return null;
      const ax = String(rest[0] || 'y').toLowerCase();
      if (!AXES.includes(ax) || (cmd === 'move' && ax === 'z')) throw new Error(`${cmd}: an axis ${cmd === 'move' ? 'x or y' : 'x, y or z'}, the ${cmd === 'turn' ? 'degrees' : 'Å'} a frame, the frames (${cmd} y 2 180)`);
      if (!isNum(rest[1])) throw new Error(`${cmd}: the ${cmd === 'turn' ? 'degrees' : 'Å'} a frame after the axis`);
      return {kind: cmd, axis: ax, step: +rest[1], frames: n};
    }
    if (cmd === 'rock') {
      const [o, rest] = opts(a, ['frames', 'cycles', 'degrees'], 'rock');
      const ax = rest.length && AXES.includes(String(rest[0]).toLowerCase()) ? String(rest.shift()).toLowerCase() : 'y';
      const deg = o.degrees != null ? +o.degrees : rest.length ? +rest.shift() : 30, n = frameCount(o.frames ?? (rest.length ? rest.shift() : 60), 'rock');
      const cycles = o.cycles != null ? +o.cycles : 1;
      if (!Number.isFinite(deg) || Math.abs(deg) > 360) throw new Error('rock: degrees 0 - 360 (rock y 30 60)');
      if (!(cycles > 0 && cycles <= 1000)) throw new Error('rock: cycles, a number above 0');
      if (rest.length) throw new Error(`rock: '${rest[0]}' is not understood (rock [x | y | z] [degrees] [frames] [cycles n])`);
      return {kind: 'rock', axis: ax, degrees: deg, cycles, frames: Math.max(1, Math.round(n * cycles))};
    }
    if (cmd === 'roll') {
      const [o, rest] = opts(a, ['frames', 'turns'], 'roll');
      const ax = rest.length && AXES.includes(String(rest[0]).toLowerCase()) ? String(rest.shift()).toLowerCase() : 'y';
      const n = frameCount(o.frames ?? (rest.length ? rest.shift() : 120), 'roll'), turns = o.turns != null ? +o.turns : 1;
      if (!(Math.abs(turns) > 0 && Math.abs(turns) <= 100)) throw new Error('roll: turns, a number (1: a whole turn)');
      if (rest.length) throw new Error(`roll: '${rest[0]}' is not understood (roll [x | y | z] [frames] [turns n])`);
      return {kind: 'turn', axis: ax, step: 360 * turns / n, frames: n, roll: true};
    }
    if (cmd === 'zoom') {
      const [o, rest] = opts(a, ['frames'], 'zoom');
      const n = o.frames != null ? frameCount(o.frames, 'zoom') : rest.length === 2 && isNum(rest[1]) ? frameCount(rest[1], 'zoom') : 0;
      if (!n) return null;
      const f = +rest[0];
      if (!(f > 0)) throw new Error('zoom: a factor above 0, then frames (zoom 2 frames 60)');
      return {kind: 'zoom', factor: f, frames: n};
    }
    if (cmd === 'view') {
      const name = a[0];
      if (!name || ['name', 'delete', 'list', 'reset', 'center', 'centre', 'camera', 'top', 'bottom', 'front', 'back', 'left', 'right'].includes(String(name).toLowerCase())) return null;
      if (!Object.hasOwn(views || {}, name)) return null;
      const [o, rest] = opts(a.slice(1), ['frames', 'rate'], 'view');
      if (rest.length) throw new Error(`view ${name}: '${rest[0]}' is not understood (view ${name} frames 60)`);
      const rate = String(o.rate || 'sinusoidal').toLowerCase();
      if (!RATES.includes(rate)) throw new Error(`view: rate ${rate}: ${RATES.join(' or ')}`);
      return {kind: 'view', name, frames: o.frames != null ? frameCount(o.frames, 'view') : 1, rate, instant: o.frames == null};
    }
    if (cmd === 'morph') {
      const r = morphArgs(a);
      if (r.off || r.position != null) return null;           // (instant)
      return Object.assign({kind: 'morph'}, r);
    }
    if (cmd === 'fade') {
      const [o, rest] = opts(a, ['frames'], 'fade');
      const k = /^#(\d+)$/.exec(rest[0] || ''), dir = String(rest[1] || '').toLowerCase();
      if (!k || !['in', 'out'].includes(dir) || rest.length > 2) throw new Error('fade: an object and in or out (fade #2 out frames 30)');
      return {kind: 'fade', object: +k[1] - 1, dir, frames: frameCount(o.frames ?? 30, 'fade')};
    }
    return null;
  }
  // morph #1 #2 [#3 ...] [frames n] [method corkscrew | linear] [same t] [core f] [rate r] [align t] [maps #3,#4]
  // [from s] [to s] | morph off | morph position s
  function morphArgs(a) {
    const low = a.map(x => String(x).toLowerCase());
    if (low[0] === 'off' && a.length === 1) return {off: true};
    if (low[0] === 'position') {
      if (a.length !== 2 || !isNum(a[1]) || +a[1] < 0 || +a[1] > 1) throw new Error('morph position: a number 0 - 1 (0: the first model, 1: the last)');
      return {position: +a[1]};
    }
    const [o, rest] = opts(a, ['frames', 'method', 'same', 'core', 'rate', 'align', 'maps', 'from', 'to'], 'morph');
    const models = [], chains = [], states = [];
    for (const w of rest) {
      // (#1.5: model 1 at its state 5 - a multi-model file's, web/studiostates.js)
      const m = /^#(\d+)(?:\.(\d+))?(?:\/([A-Za-z0-9,]+))?$/.exec(w);
      if (!m) throw new Error(`morph: '${w}' is not a model (#1, #2/A, #1.5: model 1 at state 5); morph #1 #2 frames 120`);
      models.push(+m[1] - 1); states.push(m[2] ? +m[2] : null); chains.push(m[3] ? m[3].split(',') : null);
    }
    if (states.some(x => x === 0)) throw new Error('morph: states count from 1 (#1.1)');
    if (models.length < 2) throw new Error('morph: two models or more (morph #1 #2 frames 120), morph off, or morph position 0.5');
    const tf = v => { const s = String(v).toLowerCase(); if (['true', 'on', '1', 'yes'].includes(s)) return true; if (['false', 'off', '0', 'no'].includes(s)) return false; throw new Error(`morph: true or false, not '${v}'`); };
    const method = String(o.method || 'corkscrew').toLowerCase(), rate = String(o.rate || 'linear').toLowerCase();
    if (!['corkscrew', 'linear'].includes(method)) throw new Error(`morph: method ${method}: corkscrew or linear`);
    if (!RATES.includes(rate)) throw new Error(`morph: rate ${rate}: ${RATES.join(' or ')}`);
    const core = o.core != null ? +o.core : null;
    if (core != null && !(core > 0 && core <= 1)) throw new Error('morph: core, the share of residues the superposition is fitted on (0 - 1, default 0.5)');
    const maps = o.maps ? String(o.maps).split(',').map(x => { const m = /^#?(\d+)$/.exec(x.trim()); if (!m) throw new Error(`morph maps: '${x}' is not a map (#3,#4)`); return +m[1] - 1; }) : null;
    const from = o.from != null ? +o.from : 0, to = o.to != null ? +o.to : 1;
    if (![from, to].every(v => v >= 0 && v <= 1)) throw new Error('morph: from and to, positions 0 - 1');
    const recipe = {models, method};
    if (chains.some(c => c)) recipe.chains = chains;
    if (states.some(x => x != null)) recipe.states = states;
    if (o.same != null) recipe.same = tf(o.same);
    if (core != null) recipe.core = core;
    if (o.align != null) recipe.align = tf(o.align);
    if (maps) recipe.maps = maps;
    return {recipe, frames: o.frames != null ? (+o.frames === 0 ? 0 : frameCount(o.frames, 'morph')) : 50, rate, from, to};
  }
  // a morph recipe (spec.morph) as its set-up command (frames 0), with another method when given
  function morphLine(m, method) {
    const ids = m.models.map((k, i) => '#' + (k + 1) + (m.states && m.states[i] ? '.' + m.states[i] : '') + (m.chains && m.chains[i] ? '/' + m.chains[i].join(',') : ''));
    const w = ['morph', ...ids, 'method', method || m.method || 'corkscrew'];
    if (m.same != null) w.push('same', String(!!m.same));
    if (m.core != null) w.push('core', String(m.core));
    if (m.align != null) w.push('align', String(!!m.align));
    if (m.maps && m.maps.length) w.push('maps', m.maps.map(k => '#' + (k + 1)).join(','));
    return w.concat(['frames', '0']).join(' ');
  }
  // the script -> its events by frame and its length: a timed command starts where the timeline is; wait N moves it
  // on N frames; wait (no number) to the end of the timed commands running; the movie is as long as the later of the
  // timeline and the last timed command's end
  function compile(lines, views = {}) {
    const events = [], v = Object.assign({}, views);
    let cursor = 0, end = 0;
    for (const raw of lines) {
      const line = String(raw || '').trim();
      if (!line || line.startsWith('#!') || /^movie\b/i.test(line)) continue;
      const tk = tokens(line);
      if (tk[0] && tk[0].toLowerCase() === 'view' && tk[1] && tk[1].toLowerCase() === 'name' && tk[2]) v[tk[2]] = true;   // (named before it is used)
      const act = parse(line, v);
      if (act && act.kind === 'wait') { cursor = act.frames == null ? Math.max(cursor, end) : cursor + act.frames; continue; }
      if (act && !(act.kind === 'view' && act.instant) && !(act.kind === 'morph' && !act.frames)) {
        events.push({frame: cursor, line, action: act});
        end = Math.max(end, cursor + act.frames);
      } else events.push({frame: cursor, line, action: act && act.kind === 'view' ? act : act && act.kind === 'morph' ? act : null});
      if (cursor > MAX_FRAMES) throw new Error(`a movie of more than ${MAX_FRAMES} frames`);
    }
    return {events, frames: Math.max(cursor, end)};
  }

  // ------------------------------------------------------------------ the page's part
  let P = null;                    // the page (studio.js): see mount
  const state = {recording: false, script: [], start: null, cursor: 0, running: new Set(), mode: 'idle', frame: 0,
    frames: 0, abort: null, last: null, settings: {fps: 30, width: 1280, height: 720, quality: 'high', samples: 64, trace: null,
      supersample: 1, denoise: 'off', format: 'mp4', name: 'movie', preview: 'auto', previewSamples: 4}};
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const rafs = n => new Promise(r => { const f = k => (k <= 0 ? r() : requestAnimationFrame(() => f(k - 1))); f(n); });

  // one step (k = 1 .. frames) of a timed action, on the page. ctx0: what it took at its start (its camera, ...)
  function stepOf(act, k, ctx0) {
    const f = act.frames;
    if (act.kind === 'turn') P.turn(act.axis, act.step);
    else if (act.kind === 'move') P.move(act.axis === 'x' ? act.step : 0, act.axis === 'y' ? act.step : 0);
    else if (act.kind === 'zoom') P.zoom(Math.pow(act.factor, 1 / f));
    else if (act.kind === 'rock') {
      const ang = j => (act.degrees / 2) * Math.sin(2 * Math.PI * act.cycles * j / f);
      P.turn(act.axis, ang(k) - ang(k - 1));
    } else if (act.kind === 'view') P.setCamera(k >= f ? ctx0.target : interpCamera(ctx0.camera, ctx0.target, ease(act.rate, k / f)));   // (the last frame: the view exactly)
    else if (act.kind === 'morph') return P.morphAt(act.from + (act.to - act.from) * ease(act.rate, k / f), {live: true});
    else if (act.kind === 'fade') return P.fade(act.object, act.dir === 'out' ? 1 - k / f : k / f, k === f);
    else if (Object.hasOwn(TIMED, act.kind)) return TIMED[act.kind].step(P, act, k, ctx0);
    return null;
  }
  // an action's start on the page: what its steps need (the camera, a morph set up, an object to fade in shown)
  async function begin(act) {
    if (act.kind === 'view') {
      const target = (P.views() || {})[act.name];
      if (!target) throw new Error(`view ${act.name}: no view saved under that name (view name ${act.name})`);
      return {camera: P.camera(), target};
    }
    if (act.kind === 'morph') { await P.morphSetup(act.recipe, act.from); return {}; }
    if (act.kind === 'fade') { await P.fadeBegin(act.object, act.dir); return {}; }
    if (Object.hasOwn(TIMED, act.kind) && TIMED[act.kind].begin) return (await TIMED[act.kind].begin(P, act)) || {};
    return {};
  }

  // ---- live: a timed command typed (or recorded) runs over its frames at the movie's frame rate
  const live = {active: [], timer: 0, waiters: [], tick: 0, gen: 0};
  function liveLoop() {
    if (live.timer) return;
    const dt = 1000 / Math.max(1, state.settings.fps);
    const gen = live.gen;
    const go = async () => {
      live.timer = -1;
      for (const a of live.active.slice()) {
        a.k++;
        try { await stepOf(a.act, a.k, a.ctx); } catch (e) { P.log(`${a.act.kind}: ${e.message}`, 'bad'); a.k = a.act.frames; }
        if (gen !== live.gen) return;                // (stopped meanwhile: liveStop owns the state now)
        if (a.k >= a.act.frames) { const i = live.active.indexOf(a); if (i >= 0) live.active.splice(i, 1); state.running.delete(a); if (a.done) a.done(); }
      }
      live.tick++;
      for (const w of live.waiters.slice()) if (live.tick >= w.at || (w.all && !live.active.length)) { live.waiters.splice(live.waiters.indexOf(w), 1); w.resolve(); }
      if (live.active.length || live.waiters.length) live.timer = setTimeout(go, dt); else live.timer = 0;
    };
    live.timer = setTimeout(go, 0);
  }
  async function liveRun(act) {
    if (state.mode === 'render' || state.mode === 'play') throw new Error('a movie is playing or rendering: wait for it, or stop it (movie stop)');
    const ctx = await begin(act);
    if (act.kind === 'view' && act.instant) { P.setCamera(ctx.target); return; }
    if (act.kind === 'morph' && !act.frames) return;
    const a = {act, ctx, k: 0}; a.finished = new Promise(r => { a.done = r; });
    live.active.push(a); state.running.add(a); liveLoop();
  }
  function liveWait(frames) {
    return new Promise(resolve => { live.waiters.push(frames == null ? {all: true, resolve} : {at: live.tick + frames, resolve}); liveLoop(); });
  }
  function liveStop() {
    live.gen++; if (live.timer > 0) clearTimeout(live.timer); live.timer = 0;
    const faded = live.active.some(a => a.act.kind === 'fade');
    for (const a of live.active) if (a.done) a.done();
    live.active = []; state.running.clear(); for (const w of live.waiters) w.resolve(); live.waiters = [];
    if (faded && P && P.clearFades) P.clearFades();   // (a fade stopped half way: the object as it is in the scene again)
  }

  // ---- recording: every command from movie record on, at the timeline's frame
  function recorded(lines) {
    if (!state.recording) return;
    for (const l of lines || []) {
      const line = String(l || '').trim();
      if (!line || /^(movie|undo|redo|help)\b/i.test(line)) continue;
      state.script.push(line);
    }
    state.frames = safeCompile().frames; render();
  }
  function safeCompile() { try { return compile(state.script, P ? P.views() : {}); } catch (e) { return {events: [], frames: 0, error: e.message}; } }

  // ---- the movie from its start: frames 0 .. n - 1 (each one's events, its timed actions' steps), onFrame(f) after each
  async function playFrames({to = null, onFrame = null, signal = null, fast = false} = {}) {
    const c = compile(state.script, P.views());
    if (!c.frames) throw new Error('the movie has no frames: a timed command (turn y 2 180, morph #1 #2 frames 120) or wait 30');
    if (!state.start) state.start = await P.snapshotState();      // (a script without a start: it starts from the scene as it is)
    const mark = P.undoMark ? P.undoMark() : null;
    try { return await playRun(c, {to, onFrame, signal, fast}); }
    finally { if (mark && P.undoRestore) P.undoRestore(mark); }
  }
  async function playRun(c, {to, onFrame, signal, fast}) {
    await P.restore(state.start);
    const last = to == null ? c.frames - 1 : Math.max(0, Math.min(c.frames - 1, to));
    const byFrame = new Map(); for (const e of c.events) { if (!byFrame.has(e.frame)) byFrame.set(e.frame, []); byFrame.get(e.frame).push(e); }
    const act = [];
    let pendMorph = null;
    for (let f = 0; f <= last; f++) {
      if (signal && signal.aborted) throw new DOMException('The movie was stopped.', 'AbortError');
      for (const e of byFrame.get(f) || []) {
        if (!e.action) { await P.run(e.line); continue; }
        const ctx = await begin(e.action);
        if (e.action.kind === 'view' && e.action.instant) { P.setCamera(ctx.target); continue; }
        if (e.action.kind === 'morph' && !e.action.frames) continue;
        act.push({a: e.action, ctx, k: 0});
      }
      for (const x of act.slice()) {
        x.k++;
        if (fast && x.a.kind === 'morph' && x.k < x.a.frames && f < last) { pendMorph = x; }   // (fast-forward: the morph's last position only)
        else { if (pendMorph === x) pendMorph = null; await stepOf(x.a, x.k, x.ctx); }
        if (x.k >= x.a.frames) act.splice(act.indexOf(x), 1);
      }
      if (pendMorph && f === last) await stepOf(pendMorph.a, pendMorph.k, pendMorph.ctx);
      state.frame = f;
      if (onFrame) await onFrame(f, c.frames);
    }
    return c.frames;
  }

  // the path tracer's preview while playing: a few samples a frame (refined further once paused)
  // (not on a software renderer, which traces exports only: raytrace.screen false)
  const tracing = () => { const v = P.viewer(); return !!v && v.graphics && v.graphics.raytrace === 'progressive' && !!v.raytrace && v.raytrace.screen !== false; };
  async function previewWait(t0) {
    const v = P.viewer(), dt = 1000 / Math.max(1, state.settings.fps);
    if (state.settings.preview !== 'interactive' && tracing()) {
      const want = Math.max(1, state.settings.previewSamples | 0);
      for (let i = 0; i < 200 && v.raytrace.samples < want && !v.raytrace.reason; i++) await rafs(1);
    } else await rafs(1);
    const left = dt - (performance.now() - t0); if (left > 1) await sleep(left);
  }
  async function play() {
    if (state.mode !== 'idle') throw new Error(`the movie is ${state.mode === 'play' ? 'playing' : 'rendering'}`);
    liveStop();
    state.mode = 'play'; state.abort = new AbortController(); render();
    let t = performance.now();
    try {
      const n = await playFrames({signal: state.abort.signal, onFrame: async f => { render(); await previewWait(t); t = performance.now(); }});
      return `played ${n} frames`;
    } catch (e) { if (e.name === 'AbortError') return `stopped at frame ${state.frame + 1}`; throw e; }
    finally { state.mode = 'idle'; state.abort = null; render(); }
  }
  async function goFrame(n) {
    if (state.mode !== 'idle') throw new Error('the movie is playing or rendering');
    liveStop();
    state.mode = 'seek'; render();
    try { await playFrames({to: n, fast: true}); return `frame ${state.frame + 1} of ${state.frames}`; }
    finally { state.mode = 'idle'; render(); }
  }

  // ---- rendering: every frame at the movie's size, by the interactive renderer or the path tracer, then encoded
  async function encode(o = {}) {
    if (state.mode !== 'idle') throw new Error(`the movie is ${state.mode === 'play' ? 'playing' : 'rendering'}: movie stop first`);
    liveStop();
    const s = Object.assign({}, state.settings, o);
    const name = String(s.name || 'movie').replace(/\.(mp4|webm)$/i, '');
    if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/.test(name)) throw new Error(`movie encode: '${name}': a name of letters, digits, _ . - (movie encode turn.mp4)`);
    const W = s.width | 0, H = s.height | 0;
    if (!(W >= 16 && H >= 16 && W <= 7680 && H <= 4320)) throw new Error('movie encode: width and height 16 - 7680 x 4320 px');
    if (!state.recording && !state.script.length) throw new Error('movie encode: nothing recorded (movie record, then the commands)');
    state.recording = false;
    state.mode = 'render'; state.abort = new AbortController(); render();
    const signal = state.abort.signal, t0 = performance.now(), times = [];
    let sink = null, cleanup = null, reused = 0;
    try {
      if (!state.start) state.start = await P.snapshotState();
      cleanup = await P.frameBegin({width: W, height: H, trace: s.trace});
      sink = await openSink(Object.assign({}, s, {name, width: W, height: H, key: renderKey(s, W, H)}));
      const traced = tracing();
      let nTraced = 0, why = '';
      const n = await playFrames({signal, onFrame: async (f, total) => {
        if (sink.have && sink.have.has(f)) { reused++; return; }   // (on the server from an earlier render of this movie)
        const t1 = performance.now();
        const url = await P.frameShot({width: W, height: H, samples: traced ? s.samples : 0, supersample: s.supersample, signal});
        const le = traced && P.lastExport ? P.lastExport() : null;      // (the tracer's own record: a frame it could not trace)
        if (le) { if (le.traced) nTraced++; else if (!why) why = le.reason || 'the tracer did not finish the frame'; }
        const ms = performance.now() - t1; times.push(ms);
        await sink.add(f, url);
        state.progress = {frame: f + 1, frames: total, ms, eta: (total - f - 1) * times.reduce((a, b) => a + b, 0) / times.length};
        render();
      }});
      const out = await sink.finish();
      const per = times.reduce((a, b) => a + b, 0) / Math.max(1, times.length);
      // (traced: what the tracer says it did - asked for, a frame it could not trace was drawn interactively)
      const known = traced && P.lastExport, all = traced && (!known || nTraced === n - reused);   // (reused: as rendered before)
      state.last = Object.assign(out, {frames: n, width: W, height: H, fps: s.fps, traced: all, traced_frames: known ? nTraced : (traced ? n : 0),
        samples: all ? s.samples : 0, reason: all ? '' : why, ms_per_frame: Math.round(per), seconds: +((performance.now() - t0) / 1000).toFixed(1),
        renderer: P.viewer().software ? 'software' : 'gpu'});
      state.last.reused = reused;
      const how = all ? `path traced ${s.samples} samples a frame` : traced ? `path traced ${nTraced} of ${n - reused} frames, the others by the interactive renderer (${why})` : 'interactive renderer';
      const re = reused ? `, ${reused} frames reused from an earlier render of this movie` : '';
      return `${out.file} (${n} frames${re}, ${W} × ${H}, ${how}${times.length ? `, ${Math.round(per)} ms a frame` : ''}; ${out.how})`;
    } catch (e) {
      // (stopped: the frames go; a failure: a server's frames stay for the next movie encode, which uses them)
      if (sink && sink.cancel && (e.name === 'AbortError' || !sink.keeps)) await sink.cancel();
      if (e.name === 'AbortError') return 'movie rendering stopped';
      if (sink && sink.keeps && !/kept on the server/.test(String(e.message))) {   // (a failed encode: marked by the server)
        await sink.keep(e.message);
        throw new Error(`${e.message}; the frames rendered so far are kept on the server, and movie encode with the same settings goes on from them`);
      }
      throw e;
    } finally {
      if (cleanup) await cleanup();
      state.mode = 'idle'; state.abort = null; state.progress = null; render();
    }
  }
  // a render's key: what decides its frames' pixels (the start, the script, the size, the tracing, the page's frameKey) - the server reopens
  // the kept frames of a render with the same key (studio_movie.open_movie). FNV-1a, two seeds: 16 hex digits.
  function renderKey(s, W, H) {
    const t = JSON.stringify({start: state.start, script: state.script, W, H, trace: s.trace ?? null, samples: s.samples, supersample: s.supersample,
      frame: P.frameKey ? P.frameKey() : null});      // (what else the page's frames take: the export background)
    const h = seed => { let x = seed >>> 0; for (let i = 0; i < t.length; i++) { x ^= t.charCodeAt(i); x = Math.imul(x, 16777619) >>> 0; } return x.toString(16).padStart(8, '0'); };
    return h(2166136261) + h(0x9747b28c);
  }
  // where the frames go: the server's encoder (ffmpeg), else the browser's (WebCodecs, MediaRecorder), else a binding
  // (cel.render's headless page: window.celerisMovieFrame)
  async function openSink(s) {
    if (typeof window !== 'undefined' && typeof window.celerisMovieFrame === 'function') {
      return {add: (f, url) => window.celerisMovieFrame(f, url), finish: async () => ({file: s.name, how: 'frames to the caller (cel.render)'})};
    }
    let enc = null;
    try { enc = await P.api('/api/project/studio/movie/encoder'); } catch (e) { enc = null; }
    const want = String(s.format || 'mp4').toLowerCase();
    if (enc && enc.encoder && enc.writable && (want === 'mp4' || want === 'webm')) {
      const b = await P.api('/api/project/studio/movie/begin', s.key ? {key: s.key} : {}), id = b.id;
      const ups = [];
      return {
        keeps: true, have: new Set(b.have || []),
        async add(f, url) {
          const blob = await (await fetch(url)).blob();
          const p = fetch(P.url(`/api/project/studio/movie/frame?id=${encodeURIComponent(id)}&i=${f}`), {method: 'POST', body: blob, headers: {'Content-Type': 'image/png'}})
            .then(r => { if (!r.ok) return r.text().then(t => { throw new Error(t || r.statusText); }); });
          ups.push(p); if (ups.length > 4) await ups.shift();
        },
        async finish() {
          await Promise.all(ups);
          const r = await P.api('/api/project/studio/movie/encode', {id, name: s.name, fps: s.fps, quality: s.quality, format: want, denoise: s.denoise});
          return {file: r.path, url: r.url, bytes: r.bytes, how: `encoded on the server: ${r.encoder} (${r.codec})`, encoder: r.encoder, codec: r.codec};
        },
        cancel: () => P.api('/api/project/studio/movie/cancel', {id}).catch(() => {}),
        keep: why => P.api('/api/project/studio/movie/cancel', {id, keep: String(why || 'the render stopped').slice(0, 600)}).catch(() => {}),
      };
    }
    return browserSink(s, enc);
  }
  // in the browser: WebCodecs (VP9, else VP8) into a WebM (web/v3geom.js webm), else MediaRecorder on a canvas stream
  async function browserSink(s, enc) {
    const why = !enc ? 'the server could not be asked' : !enc.encoder ? 'no ffmpeg on the server' : !enc.writable ? 'a view-only server' : `format ${s.format}`;
    const W = s.width + (s.width % 2), H = s.height + (s.height % 2), fps = s.fps, VG = window.CelerisV3Geom;
    const cv = document.createElement('canvas'); cv.width = W; cv.height = H; const g = cv.getContext('2d');
    const draw = async url => { const img = new Image(); img.src = url; await img.decode(); g.fillStyle = '#000'; g.fillRect(0, 0, W, H); g.drawImage(img, 0, 0); };
    const done = (blob, how) => { const u = URL.createObjectURL(blob), a = document.createElement('a'); a.href = u; a.download = s.name + '.webm'; a.click(); return {file: s.name + '.webm', url: u, bytes: blob.size, how}; };
    if (window.VideoEncoder && VG && VG.webm) {
      for (const [codec, short] of [['vp09.00.10.08', 'vp9'], ['vp8', 'vp8']]) {
        let ok = false; try { ok = (await VideoEncoder.isConfigSupported({codec, width: W, height: H, bitrate: bitrateOf(s), framerate: fps})).supported; } catch (e) { ok = false; }
        if (!ok) continue;
        const chunks = []; let err = null;
        const ve = new VideoEncoder({output: c => { const d = new Uint8Array(c.byteLength); c.copyTo(d); chunks.push({data: d, key: c.type === 'key', ts: c.timestamp / 1000}); }, error: e => { err = e; }});
        ve.configure({codec, width: W, height: H, bitrate: bitrateOf(s), framerate: fps});
        return {
          async add(f, url) { await draw(url); const fr = new VideoFrame(cv, {timestamp: Math.round(f * 1e6 / fps)}); ve.encode(fr, {keyFrame: f % (fps * 2) === 0}); fr.close(); if (err) throw err; while (ve.encodeQueueSize > 4) await sleep(5); },
          async finish() { await ve.flush(); ve.close(); if (err) throw err; return done(new Blob([VG.webm(chunks, {width: W, height: H, codec: short, fps})], {type: 'video/webm'}), `WebM (${short.toUpperCase()}) made in the browser by WebCodecs: ${why}`); },
          cancel: () => { try { ve.close(); } catch (e) { /* closed */ } },
        };
      }
    }
    if (cv.captureStream && window.MediaRecorder) {
      const frames = [];
      return {
        add: async (f, url) => { frames.push(url); },
        async finish() {
          const st = cv.captureStream(0), tr = st.getVideoTracks()[0], rec = new MediaRecorder(st, {mimeType: 'video/webm', videoBitsPerSecond: bitrateOf(s)}), parts = [];
          rec.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
          const stopped = new Promise(r => { rec.onstop = r; });
          rec.start();
          for (const u of frames) { const t = performance.now(); await draw(u); if (tr.requestFrame) tr.requestFrame(); await sleep(Math.max(0, 1000 / fps - (performance.now() - t))); }
          rec.stop(); await stopped;
          return done(new Blob(parts, {type: 'video/webm'}), `WebM made in the browser by MediaRecorder (in real time): ${why}`);
        },
      };
    }
    throw new Error(`no video encoder here (${why}; this browser has neither WebCodecs nor MediaRecorder)`);
  }
  const bitrateOf = s => Math.round(s.width * s.height * s.fps * ({lossless: 0.5, high: 0.2, medium: 0.1, low: 0.05}[s.quality] || 0.2));

  // ------------------------------------------------------------------ the commands
  const ENCODE_KEYS = ['framerate', 'fps', 'quality', 'width', 'height', 'samples', 'trace', 'supersample', 'denoise', 'format', 'preview', 'previewSamples'];
  const QUALITIES = ['high', 'medium', 'low', 'lossless'];
  function settingsOf(args, what) {
    const [o, rest] = opts(args, ENCODE_KEYS, what), s = {};
    if (o.framerate != null || o.fps != null) { const v = +(o.framerate ?? o.fps); if (!(v >= 1 && v <= 120)) throw new Error(`${what}: framerate 1 - 120`); s.fps = v; }
    if (o.quality != null) { const q = String(o.quality).toLowerCase(); if (!QUALITIES.includes(q)) throw new Error(`${what}: quality ${QUALITIES.join(', ')}`); s.quality = q; }
    for (const k of ['width', 'height']) if (o[k] != null) { const v = +o[k]; if (!(Number.isInteger(v) && v >= 16 && v <= 7680)) throw new Error(`${what}: ${k} 16 - 7680 px`); s[k] = v; }
    if (o.samples != null) { const v = +o.samples; if (!(Number.isInteger(v) && v >= 1 && v <= 16384)) throw new Error(`${what}: samples 1 - 16384`); s.samples = v; }
    if (o.supersample != null) { const v = +o.supersample; if (![1, 2, 3, 4].includes(v)) throw new Error(`${what}: supersample 1 - 4`); s.supersample = v; }
    if (o.trace != null) { const v = String(o.trace).toLowerCase(); s.trace = ['true', 'on', '1', 'yes'].includes(v) ? true : ['false', 'off', '0', 'no'].includes(v) ? false : (() => { throw new Error(`${what}: trace true or false`); })(); }
    if (o.denoise != null) { const v = String(o.denoise).toLowerCase(); if (!['temporal', 'off'].includes(v)) throw new Error(`${what}: denoise temporal or off`); s.denoise = v; }
    if (o.format != null) { const v = String(o.format).toLowerCase(); if (!['mp4', 'webm'].includes(v)) throw new Error(`${what}: format mp4 or webm`); s.format = v; }
    if (o.preview != null) { const v = String(o.preview).toLowerCase(); if (!['auto', 'interactive'].includes(v)) throw new Error(`${what}: preview auto (the path tracer's few samples when tracing) or interactive`); s.preview = v; }
    if (o.previewSamples != null) { const v = +o.previewSamples; if (!(v >= 1 && v <= 64)) throw new Error(`${what}: previewSamples 1 - 64`); s.previewSamples = v | 0; }
    return [s, rest];
  }
  async function movieCommand(args) {
    const sub = String(args[0] || '').toLowerCase(), rest = args.slice(1);
    if (sub === 'record') {
      const [s, r] = settingsOf(rest, 'movie record'); if (r.length) throw new Error(`movie record: '${r[0]}' is not understood`);
      if (state.mode !== 'idle') throw new Error('the movie is playing or rendering');
      Object.assign(state.settings, s);
      liveStop();
      state.start = await P.snapshotState(); state.script = []; state.recording = true; state.frames = 0; render();
      return 'recording: the commands from now on make the movie (timed ones run over their frames: turn y 2 180, wait 180, then movie encode NAME.mp4)';
    }
    if (sub === 'stop') {
      if (state.abort) { state.abort.abort(); return 'stopping'; }
      const was = state.recording; state.recording = false; liveStop(); render();
      return was ? `recording stopped: ${state.script.length} commands, ${safeCompile().frames} frames (movie play, movie encode NAME.mp4)` : 'nothing was recording';
    }
    if (sub === 'play') { const [s] = settingsOf(rest, 'movie play'); Object.assign(state.settings, s); state.recording = false; return play(); }
    if (sub === 'frame') { if (rest.length !== 1 || !Number.isInteger(+rest[0]) || +rest[0] < 1) throw new Error('movie frame: a frame number from 1'); state.recording = false; return goFrame(+rest[0] - 1); }
    if (sub === 'script') return state.script.length ? state.script.map((l, i) => `${i + 1}  ${l}`).join('\n') : 'no script (movie record)';
    if (sub === 'clear') { state.script = []; state.recording = false; state.start = null; state.frames = 0; render(); return 'movie cleared'; }
    if (sub === 'settings' || sub === 'set') { const [s, r] = settingsOf(rest, 'movie set'); if (r.length) throw new Error(`movie set: '${r[0]}' is not understood`); Object.assign(state.settings, s); render(); return 'movie: ' + Object.entries(s).map(([k, v]) => `${k} ${v}`).join(', '); }
    if (sub === 'encode') {
      const [s, r] = settingsOf(rest, 'movie encode');
      let name = r[0] || state.settings.name;
      if (r.length > 1) throw new Error(`movie encode: '${r[1]}' is not understood`);
      const fmt = /\.webm$/i.test(name) ? 'webm' : /\.mp4$/i.test(name) ? 'mp4' : null;
      if (fmt) s.format = s.format || fmt;
      name = String(name).replace(/\.(mp4|webm)$/i, '');
      Object.assign(state.settings, s, {name});
      return encode();
    }
    if (sub === 'load') return 'movie load: give the script in the Movie panel';
    throw new Error('movie record | stop | play | frame N | script | clear | set ... | encode NAME.mp4 [framerate f] [quality q] [width w] [height h] [samples n] [trace true | false] [supersample k] [denoise temporal | off]');
  }

  function register(CMD) {
    if (!CMD || !CMD.extend) return;
    const H = CMD.lib;
    CMD.extend('movie', {usage: 'movie record | stop | play | frame N | script | clear | set ... | encode NAME.mp4 [framerate f] [quality high | medium | low | lossless] [width w] [height h] [samples n] [trace true | false] [supersample k] [denoise temporal | off] [format mp4 | webm]',
      help: 'Movies (timed commands in the form of the UCSF ChimeraX command language): record keeps the commands from then on at the frame the timeline has reached - timed ones run over their frames (turn y 2 180, rock y 30 60, roll y 120, view NAME frames 60, morph #1 #2 frames 120, fade #2 out frames 30), wait N moves the timeline on; play shows it from its start (path traced at a few samples a frame when the scene traces), frame N goes to a frame, encode renders every frame at the size given (path traced with samples n a frame when trace true or the scene traces) and makes an MP4 (H.264, ffmpeg on the server) or a WebM in the browser.',
      words: ['record', 'stop', 'play', 'frame', 'script', 'clear', 'set', 'encode', ...ENCODE_KEYS, ...QUALITIES, 'temporal', 'off', 'mp4', 'webm'],
      run: args => movieCommand(args)});
    CMD.extend('wait', {usage: 'wait [frames]', help: 'In a movie: the timeline moves on that many frames (the timed commands running meanwhile); without a number, until they have ended. Typed live: waits as long.',
      run: async args => { const a = parse(['wait', ...args].join(' ')); if (a.frames == null && !live.active.length) return 'nothing running'; await liveWait(a.frames); return a.frames ? `waited ${a.frames} frames` : 'the timed commands have ended'; }});
    const timed = (name, usage, help) => CMD.extend(name, {usage, help, words: ['x', 'y', 'z', 'frames', 'cycles', 'turns', 'degrees'],
      run: async args => { const a = parse([name, ...args].join(' ')); if (!a) throw new Error(`${name}: ${usage}`); await liveRun(a); return `${name}: ${a.frames} frames`; }});
    timed('rock', 'rock [x | y | z] [degrees 30] [frames 60] [cycles n]', 'Rock the view to and fro about a screen axis over the degrees given, one cycle in the frames given (a movie\'s timed command; typed, it plays at the movie\'s frame rate).');
    timed('roll', 'roll [x | y | z] [frames 120] [turns n]', 'Turn the view a whole turn (or n) about a screen axis over the frames given, at an even pace (a seamless loop).');
    // the timed forms of turn, move and zoom, and named views (claims: the command's own forms stay studiocmd's)
    CMD.extend('turn frames', {of: 'turn', hidden: true, claims: args => !!safeParse(['turn', ...args]), run: async args => { const a = parse(['turn', ...args].join(' ')); await liveRun(a); return `turn: ${a.step}° a frame about ${a.axis}, ${a.frames} frames`; }});
    CMD.extend('move frames', {of: 'move', hidden: true, claims: args => !!safeParse(['move', ...args]), run: async args => { const a = parse(['move', ...args].join(' ')); await liveRun(a); return `move: ${a.step} Å a frame along ${a.axis}, ${a.frames} frames`; }});
    CMD.extend('zoom frames', {of: 'zoom', hidden: true, claims: args => !!safeParse(['zoom', ...args]), run: async args => { const a = parse(['zoom', ...args].join(' ')); await liveRun(a); return `zoom ${a.factor}× over ${a.frames} frames`; }});
    CMD.extend('view named', {of: 'view', hidden: true,
      claims: args => { const w = String(args[0] || '').toLowerCase(); return (['name', 'delete', 'list'].includes(w) && (w === 'list' || args.length >= 2)) || (!!args[0] && Object.hasOwn(P ? P.views() : {}, args[0])); },
      run: async args => {
        const w = String(args[0]).toLowerCase();
        if (w === 'list') { const v = Object.keys(P.views()); return v.length ? 'views: ' + v.join(', ') : 'no views saved (view name NAME)'; }
        if (w === 'name') {
          const nm = String(args[1]); if (args.length !== 2 || !/^[A-Za-z][A-Za-z0-9_.-]{0,39}$/.test(nm)) throw new Error('view name: a name of letters, digits, _ . - starting with a letter (view name top)');
          if (['name', 'delete', 'list', 'reset', 'center', 'centre', 'camera', 'top', 'bottom', 'front', 'back', 'left', 'right'].includes(nm.toLowerCase())) throw new Error(`view name: '${nm}' is a word of the view command`);
          return P.saveView(nm);
        }
        if (w === 'delete') return P.deleteView(String(args[1]));
        const a = parse(['view', ...args].join(' '), P.views()); await liveRun(a); return a.instant ? `view ${a.name}` : `view ${a.name} over ${a.frames} frames`;
      }});
    // a form of `fade` (of + claims): the colour fade (studiocolour.js) keeps the command; this one claims only
    // 'fade #N in | out ...' - registering it as `fade` replaced the colour fade (fade interface failed)
    CMD.extend('fade timed', {of: 'fade', claims: args => args.length >= 2 && /^#\d+$/.test(args[0]) && /^(in|out)$/i.test(args[1]),
      usage: 'fade #N in | out [frames 30]', help: 'Fade a model (its colours toward the background, then hidden) or a map (more and more see-through, then hidden) out, or in from hidden, over the frames given.',
      words: ['in', 'out', 'frames'], run: async args => { const a = parse(['fade', ...args].join(' ')); await liveRun(a); return `fade #${a.object + 1} ${a.dir} over ${a.frames} frames`; }});
    CMD.extend('morph', {usage: 'morph #1 #2 [#3 ...] [frames 50] [method corkscrew | linear] [same true | false] [core 0.5] [align true | false] [rate linear | sinusoidal] [maps #3,#4] | morph #1/A #2/A ... | morph position s | morph off',
      help: 'Morph between conformations of a molecule: the first model\'s atoms move through the others\' (chains paired by sequence, residues by a global alignment, or same true: by chain and number; each superposed on the one before by its best-fitting half of C-alphas unless align false), by the corkscrew method (each residue\'s rigid motion as a screw, peptide planes and side-chain torsions kept, side chains kept out of each other) or linear (straight lines); residues in one model only fade in or out; the maps given crossfade alongside. frames 0: set up only (the Morph slider and morph position s scrub it).',
      words: ['frames', 'method', 'corkscrew', 'linear', 'same', 'core', 'align', 'rate', 'sinusoidal', 'maps', 'position', 'off', 'from', 'to'],
      run: async args => {
        const r = morphArgs(args);
        if (r.off) return P.morphOff();
        if (r.position != null) { await P.morphAt(r.position); return `morph at ${r.position}`; }
        await liveRun(Object.assign({kind: 'morph'}, r));
        const info = P.morphInfo();
        return `morph ${r.recipe.models.map((k, i) => '#' + (k + 1) + (r.recipe.states && r.recipe.states[i] ? '.' + r.recipe.states[i] : '')).join(' → ')} (${r.recipe.method}${info && info.matched ? ', ' + info.matched.map(m => `${m.residues} residues matched${m.core_rms != null ? `, core ${(+m.core_rms).toFixed(2)} Å` : ''}`).join('; ') : ''})` + (r.frames ? ` over ${r.frames} frames` : ': set up (morph position s)');
      }});
  }
  const safeParse = t => { try { return parse(t.join(' '), P ? P.views() : {}); } catch (e) { return null; } };

  // ------------------------------------------------------------------ the Movie panel
  let el = null;
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  function panel(host) { el = host; render(); }
  function render() {
    if (!el || !P) return;
    const s = state.settings, c = safeCompile(), m = P.morphState ? P.morphState() : null, busy = state.mode !== 'idle';
    const sts = P.statesInfo ? P.statesInfo() : [];             // (objects of several states: web/studiostates.js)
    state.frames = c.frames;
    const views = Object.keys(P.views() || {});
    const pr = state.progress;
    el.innerHTML = `
      <div class="row mvrow">
        <button id="mvrec" class="${state.recording ? 'go' : ''}" title="movie record: the commands from now on make the movie">${state.recording ? '● Recording' : 'Record'}</button>
        <button id="mvstop" ${state.recording || busy ? '' : 'disabled'} title="movie stop">Stop</button>
        <button id="mvplay" ${busy || !c.frames ? 'disabled' : ''} title="movie play: from its start, at the frame rate (path traced at a few samples a frame when the scene traces)">Play</button>
        <span class="note">${c.frames} frame${c.frames === 1 ? '' : 's'}, ${(c.frames / Math.max(1, s.fps)).toFixed(1)} s at ${s.fps} fps${state.mode !== 'idle' ? ' · ' + state.mode : ''}</span>
      </div>
      <div class="row"><input type="range" id="mvslide" min="1" max="${Math.max(1, c.frames)}" step="1" value="${Math.min(c.frames, state.frame + 1) || 1}" ${busy || !c.frames ? 'disabled' : ''} aria-label="frame" title="movie frame N: the movie at that frame"><span class="note" id="mvfr">${c.frames ? state.frame + 1 : 0} / ${c.frames}</span></div>
      <div class="row mvadd">
        <button data-add="turn y 2 180" title="a whole turn about y in 180 frames">Turn</button><button data-add="rock y 30 60">Rock</button><button data-add="roll y 120">Roll</button>
        <button data-add="wait 30">Wait 30</button><button id="mvview" title="view name: the view as it is now, under a name">Save view</button>
        ${views.length ? `<select id="mvto" aria-label="to a view"><option value="">To a view…</option>${views.map(v => `<option>${esc(v)}</option>`).join('')}</select>` : ''}
      </div>
      <label class="note" for="mvscript">Script (one command a line; the timeline runs down it)</label>
      <textarea id="mvscript" rows="7" spellcheck="false" ${busy ? 'disabled' : ''}>${esc(state.script.join('\n'))}</textarea>
      ${c.error ? `<div class="note err">${esc(c.error)}</div>` : ''}
      ${m ? `<h3>Morph</h3><div class="row"><span class="note">${esc(m.label)}</span></div>
        <div class="row"><input type="range" id="mvmorph" min="0" max="1" step="0.001" value="${m.position}" aria-label="morph position" title="morph position s: scrub the morph"><span class="note" id="mvmp">${(+m.position).toFixed(3)}</span>
        <select id="mvmeth" aria-label="method" title="morph method"><option${m.method === 'corkscrew' ? ' selected' : ''}>corkscrew</option><option${m.method === 'linear' ? ' selected' : ''}>linear</option></select><button id="mvmoff" title="morph off">Off</button></div>
        ${m.error ? `<div class="note err">${esc(m.error)}</div>` : ''}` : ''}
      ${sts.length ? `<h3>Morph between states</h3><div class="row" title="a multi-model file's states: morph #1.1 #1.10 frames 0 sets it up, the slider above scrubs it">
        <select id="mvsobj" aria-label="model with states">${sts.map(x => `<option value="${x.k}">#${x.k + 1} ${esc(x.name)} (${x.n} states)</option>`).join('')}</select>
        <label>from <input id="mvsa" type="number" min="1" max="${sts[0].n}" value="1" style="width:4em"></label><label>to <input id="mvsb" type="number" min="1" max="${sts[0].n}" value="${sts[0].n}" style="width:4em"></label>
        <button id="mvsgo" title="morph between the two states (set up: the slider scrubs it; add frames to play it)">Morph</button></div>` : ''}
      <h3>Render</h3>
      <div class="row"><label>Name <input id="mvname" value="${esc(s.name)}" spellcheck="false" style="width:9em"></label>
        <label>fps <input id="mvfps" type="number" min="1" max="120" value="${s.fps}" style="width:4em"></label></div>
      <div class="row"><label>Size <input id="mvw" type="number" min="16" max="7680" value="${s.width}" style="width:5em"> × <input id="mvh" type="number" min="16" max="4320" value="${s.height}" style="width:5em"></label>
        <select id="mvq" aria-label="quality">${QUALITIES.map(q => `<option${q === s.quality ? ' selected' : ''}>${q}</option>`).join('')}</select></div>
      <div class="row"><label><input type="checkbox" id="mvtrace" ${s.trace === true || (s.trace == null && tracing()) ? 'checked' : ''}> Path traced</label>
        <label>samples a frame <input id="mvspp" type="number" min="1" max="16384" value="${s.samples}" style="width:5em"></label>
        <label title="ffmpeg's adaptive temporal averaging of neighbouring frames (leaves moving edges)"><input type="checkbox" id="mvden" ${s.denoise === 'temporal' ? 'checked' : ''}> temporal denoise</label></div>
      <div class="row"><button id="mvenc" class="go" ${busy || !c.frames ? 'disabled' : ''}>Render movie</button>
        ${pr ? `<span class="note">frame ${pr.frame} / ${pr.frames} · ${Math.round(pr.ms)} ms a frame · ${Math.round(pr.eta / 1000)} s left</span>` : ''}</div>
      ${state.last ? `<div class="note">Last: ${state.last.url ? `<a href="${esc(state.last.url)}" download>${esc(state.last.file)}</a>` : esc(state.last.file)} · ${state.last.frames} frames ${state.last.width} × ${state.last.height} · ${state.last.ms_per_frame} ms a frame (${state.last.traced ? state.last.samples + ' samples' : 'interactive'}, ${state.last.renderer}) · ${esc(state.last.how)}</div>` : ''}
      <p class="note">Typed commands work too: <code>movie record</code>, <code>turn y 2 180</code>, <code>wait 180</code>, <code>movie encode turn.mp4 trace true samples 64</code>.</p>`;
    const run = line => P.run(line, {log: true}).catch(() => {});
    const $ = q => el.querySelector(q);
    $('#mvrec').onclick = () => run(state.recording ? 'movie stop' : 'movie record');
    $('#mvstop').onclick = () => run('movie stop');
    $('#mvplay').onclick = () => run('movie play');
    const sl = $('#mvslide');
    sl.oninput = () => { $('#mvfr').textContent = `${sl.value} / ${c.frames}`; };
    sl.onchange = () => run(`movie frame ${sl.value}`);
    // (an action added outside a recording: the scene as it is now is the movie's start, unless it has one - else Play
    // had no start to begin from)
    const addLine = line => { if (state.recording) { run(line); return; } state.script.push(line); if (!state.start) P.snapshotState().then(st => { if (!state.start) state.start = st; }); render(); };
    el.querySelectorAll('[data-add]').forEach(b => { b.onclick = () => addLine(b.dataset.add); });
    $('#mvview').onclick = () => { const nm = prompt('A name for this view (letters, digits, _ . -):', `view${views.length + 1}`); if (nm) run(`view name ${nm}`); };
    if ($('#mvto')) $('#mvto').onchange = e => { const v = e.target.value; if (!v) return; addLine(`view ${v} frames 60`); };
    $('#mvscript').onchange = e => { state.script = e.target.value.split('\n').map(x => x.trim()).filter(Boolean); if (!state.start) P.snapshotState().then(st => { if (!state.start) state.start = st; }); render(); };
    if (m) {
      const ms = $('#mvmorph');
      ms.oninput = () => { $('#mvmp').textContent = (+ms.value).toFixed(3); P.morphAt(+ms.value, {live: true}); };
      ms.onchange = () => run(`morph position ${(+ms.value).toFixed(3)}`);
      // (another method: the same recipe - chains, states, same, core, align, maps - and the slider where it was)
      $('#mvmeth').onchange = e => { const at = m.position; run(morphLine(m, e.target.value)).then(() => { if (at) run(`morph position ${(+at).toFixed(3)}`); }); };
      $('#mvmoff').onclick = () => run('morph off');
    }
    if (sts.length) {
      const pick = () => sts.find(x => String(x.k) === $('#mvsobj').value) || sts[0];
      $('#mvsobj').onchange = () => { const x = pick(); for (const q of ['#mvsa', '#mvsb']) $(q).max = x.n; $('#mvsb').value = x.n; };
      $('#mvsgo').onclick = () => { const x = pick(), a = Math.max(1, Math.min(x.n, +$('#mvsa').value | 0)), b = Math.max(1, Math.min(x.n, +$('#mvsb').value | 0));
        if (a !== b) run(`morph #${x.k + 1}.${a} #${x.k + 1}.${b} frames 0`); };
    }
    const num = (q, k) => { const v = +$(q).value; if (Number.isFinite(v)) state.settings[k] = v; };
    $('#mvname').onchange = e => { state.settings.name = e.target.value.trim() || 'movie'; };
    $('#mvfps').onchange = () => num('#mvfps', 'fps'); $('#mvw').onchange = () => num('#mvw', 'width'); $('#mvh').onchange = () => num('#mvh', 'height');
    $('#mvspp').onchange = () => num('#mvspp', 'samples'); $('#mvq').onchange = e => { state.settings.quality = e.target.value; };
    $('#mvtrace').onchange = e => { state.settings.trace = e.target.checked; };
    $('#mvden').onchange = e => { state.settings.denoise = e.target.checked ? 'temporal' : 'off'; };
    $('#mvenc').onclick = () => run(`movie encode ${state.settings.name}.${state.settings.format || 'mp4'} width ${state.settings.width} height ${state.settings.height} framerate ${state.settings.fps} quality ${state.settings.quality}`
      + ($('#mvtrace').checked ? ` trace true samples ${state.settings.samples}` : ' trace false') + (state.settings.denoise === 'temporal' ? ' denoise temporal' : ''));
  }

  // page: {run(line, o), api, url, log, viewer(), camera(), setCamera(c), turn(ax, deg), move(dx, dy), zoom(f), views(),
  // saveView(name), deleteView(name), snapshotState(), restore(st), morphSetup(recipe, s), morphAt(s, o), morphOff(),
  // morphInfo(), morphState(), fadeBegin(k, dir), fade(k, alpha, last), frameBegin(o) -> cleanup, frameShot(o) -> PNG URL}
  function mount(page) { P = page; render(); }
  const api = {parse, compile, morphArgs, morphLine, interpCamera, slerp, ease, mount, register, recorded, panel, render, MAX_FRAMES, playFrames, timed, liveRun, liveStop,
    get page() { return P; },
    get state() { return state; }, play, encode, goFrame, load(lines, start) { state.script = (lines || []).slice(); if (start) state.start = start; state.recording = false; render(); return compile(state.script, P ? P.views() : {}).frames; },
    // (cel.render.movie: the script from the scene as it is now)
    async loadNow(lines) { const st = await P.snapshotState(); return api.load(lines, st); },
    get mode() { return state.mode; }, get recording() { return state.recording; }};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisStudioMovie = api;
})(typeof window !== 'undefined' ? window : globalThis);
