// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// States of multi-model files in the Studio (docs/studio.md "States"; as PyMOL's states): an NMR
// ensemble or a file of several conformations (MODEL / ENDMDL, mmCIF pdbx_PDB_model_num) opens as one object with N
// states on one topology (celeris/modelval.py read_model_states; studio.py resolve sends each state's atom places,
// rs.states). The object shows one state (spec objects[i].state, 1-based; absent = 1) or all of them overlaid
// ('all': the server's trace of every state, chains A, A-s2 ... with chain0 A, so selections, colours and styles take
// every state). The page moves the atoms to another state itself (studioscene.js statePlace, before the morph, labels
// and analyses); hbonds, contacts, roving detail, interfaces and surfaces work on the state shown.
//   state [#N]                          what each model's states are (the shown one, how many)
//   state [#N] <k> | next | prev | first | last | all
//   state [#N] <a>-<b> [frames F]       a timed command (a movie's): from state a to b, one state a frame unless frames
//   state [#N] play [fps F] [bounce]    the states in turn until state stop (live; a movie records the timed form)
//   state stop
//   split states [#N] [a-b]             each state (or those a - b) an object of its own (spec state k), the model hidden
//   S.register(CMD, SUG, MOV?); S.rows(o, k, info, esc) / S.wire(k, $, run, preview) (the object's row); S.RECIPES
//   S.parseTimed(args) (pure: tests/test_studio_states.py)
(function (root) {
  'use strict';
  const MAX_FPS = 60;
  const RECIPES = [
    {line: 'state #1 next', when: ['model'], words: 'state next model nmr ensemble conformation frame step forward'},
    {line: 'state #1 all', when: ['model'], words: 'all states overlay ensemble nmr models superimposed bundle'},
    {line: 'state #1 play fps 10', when: ['model'], words: 'play states animate ensemble cycle conformations'},
    {line: 'split states #1', when: ['model'], words: 'split states models separate objects ensemble'},
  ];
  const range = w => { const m = /^(\d+)-(\d+)$/.exec(String(w || '')); return m ? [+m[1], +m[2]] : null; };
  const isInt = w => /^\d+$/.test(String(w || ''));
  const isSpec = w => /^#\d+(?:,\d+)*$/.test(String(w || ''));
  const specObjects = w => String(w).slice(1).split(',').map(x => +x - 1);

  // the timed form for movies (studiomovie TIMED): [#N] a-b [frames F] [rate linear | sinusoidal] -> {spec, from, to,
  // frames, rate}; anything else -> null (an instant command)
  function parseTimed(args) {
    const a = args.map(String);
    let i = 0, spec = null;
    if (isSpec(a[0])) { spec = a[0]; i = 1; }
    const r = range(a[i]); if (!r) return null;
    let frames = null, rate = 'linear';
    for (let j = i + 1; j < a.length; j++) {
      const k = a[j].toLowerCase();
      if (k === 'frames' && j + 1 < a.length) { frames = +a[++j]; continue; }
      if (k === 'rate' && j + 1 < a.length) { rate = a[++j].toLowerCase(); continue; }
      throw new Error(`state: '${a[j]}' is not understood (state #1 1-10 frames 40)`);
    }
    if (r[0] < 1 || r[1] < 1) throw new Error('state: states count from 1');
    if (r[0] === r[1]) throw new Error(`state: ${r[0]}-${r[1]} is one state (state #1 ${r[0]})`);
    const n = frames == null ? Math.abs(r[1] - r[0]) : frames;
    if (!Number.isInteger(n) || n < 1 || n > 20000) throw new Error('state: frames, a whole number 1 - 20000');
    if (!['linear', 'sinusoidal'].includes(rate)) throw new Error(`state: rate ${rate}: linear or sinusoidal`);
    return {spec, from: r[0], to: r[1], frames: n, rate};
  }
  const ease = (rate, t) => (rate === 'sinusoidal' ? 0.5 - 0.5 * Math.cos(Math.PI * t) : t);
  const stateAt = (act, k) => Math.round(act.from + (act.to - act.from) * ease(act.rate, Math.min(1, k / act.frames)));

  // the models a command names (#N, else every model of several states)
  function targets(spec, ctx) {
    const info = ctx.statesOf ? ctx.statesOf() : {};
    const multi = Object.keys(info).map(Number).filter(k => info[k] && info[k].n > 1);
    if (spec == null) {
      if (!multi.length) throw new Error('state: no model of the scene has states (a multi-model file: an NMR ensemble, several conformations)');
      return multi;
    }
    const ks = specObjects(spec), objs = ctx.objects();
    for (const k of ks) {
      if (!objs[k]) throw new Error(`state: no object #${k + 1}`);
      if (objs[k].type !== 'model') throw new Error(`state: #${k + 1} is not a model`);
      if (!info[k] || info[k].n < 2) throw new Error(`state: #${k + 1} has one state (its file holds one model)`);
    }
    return ks;
  }
  const shownOf = (sp, k) => { const v = sp.objects[k] && sp.objects[k].state; return v === 'all' ? 'all' : Number.isInteger(v) && v > 1 ? v : 1; };
  const word = (info, k, s) => (s === 'all' ? `all ${info[k].n} states` : `state ${s} of ${info[k].n}${info[k].ids && info[k].ids[s - 1] && String(info[k].ids[s - 1]) !== String(s) ? ` (model ${info[k].ids[s - 1]})` : ''}`);

  // ---- live play (page state: the states shown in turn without undo steps; the spec holds the last one shown)
  const play = {timer: 0, objs: [], fps: 10, bounce: false, dir: 1, gen: 0};
  function stopPlay() { play.gen++; if (play.timer) clearTimeout(play.timer); play.timer = 0; const was = play.objs.length; play.objs = []; return was; }
  function startPlay(ctx, ks, fps, bounce) {
    stopPlay();
    Object.assign(play, {objs: ks.slice(), fps, bounce, dir: 1});
    const gen = play.gen, info = ctx.statesOf();
    const tick = async () => {
      if (gen !== play.gen) return;
      const sp = ctx.spec();
      for (const k of play.objs) {
        const n = info[k] ? info[k].n : 1, cur = shownOf(sp, k);
        let s = (cur === 'all' ? 1 : cur) + play.dir;
        if (s > n) { if (play.bounce) { play.dir = -1; s = n - 1; } else s = 1; }
        if (s < 1) { play.dir = 1; s = 2; }
        try { await ctx.stateSet([k], Math.max(1, Math.min(n, s)), true); } catch (e) { stopPlay(); return; }
      }
      if (gen === play.gen) play.timer = setTimeout(tick, 1000 / play.fps);
    };
    play.timer = setTimeout(tick, 1000 / fps);
  }

  // ---- the object's row (studio.js renderObjects): ◀ slider ▶, n / N, all states
  function rows(o, k, info, esc) {
    if (!info || !info.states || info.states.n < 2) return '';
    const n = info.states.n, s = o.state === 'all' ? 'all' : Number.isInteger(o.state) && o.state > 1 ? Math.min(o.state, n) : 1;
    return `<div class="stbar" data-st="${k}" title="states: the file's models (state #${k + 1} 3, state #${k + 1} next, state #${k + 1} all)">
      <button class="quiet" data-stp="${k}" aria-label="previous state" title="state #${k + 1} prev">◀</button>
      <input type="range" data-sts="${k}" min="1" max="${n}" step="1" value="${s === 'all' ? 1 : s}" aria-label="state of #${k + 1}" ${s === 'all' ? 'disabled' : ''}>
      <button class="quiet" data-stn="${k}" aria-label="next state" title="state #${k + 1} next">▶</button>
      <span class="stn">${s === 'all' ? 'all' : s} / ${n}</span>
      <button class="quiet" data-sta="${k}" aria-pressed="${s === 'all'}" title="${s === 'all' ? `state #${k + 1} 1: one state` : `state #${k + 1} all: every state overlaid as a thin trace`}">${s === 'all' ? '1' : 'all'}</button>
      <button class="quiet" data-stl="${k}" aria-pressed="${play.objs.includes(k)}" title="${play.objs.includes(k) ? 'state stop' : `state #${k + 1} play: the states in turn`}">${play.objs.includes(k) ? '■' : '⏵'}</button>
    </div>`;
  }
  // run(line): the command (logged); preview(k, s): a state shown while the slider is dragged (no undo step)
  function wire(host, run, preview) {
    host.querySelectorAll('[data-stp]').forEach(b => { b.onclick = e => { e.stopPropagation(); run(`state #${+b.dataset.stp + 1} prev`); }; });
    host.querySelectorAll('[data-stn]').forEach(b => { b.onclick = e => { e.stopPropagation(); run(`state #${+b.dataset.stn + 1} next`); }; });
    host.querySelectorAll('[data-sta]').forEach(b => { b.onclick = e => { e.stopPropagation(); run(`state #${+b.dataset.sta + 1} ${b.getAttribute('aria-pressed') === 'true' ? 1 : 'all'}`); }; });
    host.querySelectorAll('[data-stl]').forEach(b => { b.onclick = e => { e.stopPropagation(); run(b.getAttribute('aria-pressed') === 'true' ? 'state stop' : `state #${+b.dataset.stl + 1} play`); }; });
    host.querySelectorAll('[data-sts]').forEach(sl => {
      const k = +sl.dataset.sts;
      sl.onclick = e => e.stopPropagation();
      sl.oninput = () => { const t = sl.parentElement.querySelector('.stn'); if (t) t.textContent = `${sl.value} / ${sl.max}`; if (preview) preview(k, +sl.value); };
      sl.onchange = () => run(`state #${k + 1} ${sl.value}`);
    });
  }

  let MOV = null;                                   // (studiomovie.js: the timed form, live runs, recording)
  function register(C, SUG, M) {
    if (M && M.timed && MOV !== M) {
      MOV = M;
      M.timed('state', {
        parse: args => parseTimed(args),
        begin: async (P, act) => { const ks = P.stateTargets(act.spec); await P.stateBegin(ks, act.from); return {objs: ks}; },
        step: (P, act, k, c) => P.stateSet(c.objs, stateAt(act, k), true)});
    }
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'state')) return;
    C.extend('state', {
      usage: 'state [#N] [<k> | next | prev | first | last | all | <a>-<b> [frames F] | play [fps F] [bounce] | stop]',
      help: 'The states of a model from a file of several models (an NMR ensemble, conformations; MODEL records or mmCIF pdbx_PDB_model_num), all on one topology: state k shows model k (colours, styles, labels and selections stay, analyses and interfaces take the state shown), next / prev / first / last step through them, all overlays every state (each drawn as a thin trace: style #N trace; state #N 1 returns to one), a-b steps from state a to b over the frames (one state a frame unless frames F; in a movie a timed command), play shows them in turn until state stop (fps, bounce: to and fro). Without #N: every model with states.',
      words: ['next', 'prev', 'first', 'last', 'all', 'play', 'stop', 'fps', 'bounce', 'frames', 'rate'],
      run: async (args, ctx, H) => {
        const a = args.map(String), low = a.map(x => x.toLowerCase());
        if (low[0] === 'stop' && a.length === 1) { const was = stopPlay(); if (ctx.stateBars) ctx.stateBars(); return was ? 'state play stopped' : 'nothing playing'; }
        let spec = null, i = 0;
        if (isSpec(a[0])) { spec = a[0]; i = 1; }
        const ks = targets(spec, ctx), info = ctx.statesOf(), w = low[i];
        if (w == null) { const sp = ctx.spec(); return ks.map(k => `#${k + 1}: ${word(info, k, shownOf(sp, k))}${info[k].missing ? ` (${info[k].missing} atoms missing from later models)` : ''}`).join(' · '); }
        const timed = range(a[i]);
        if (timed) {
          const act = parseTimed(a);
          if (MOV && MOV.liveRun && !ctx.noLive) { stopPlay(); await MOV.liveRun(Object.assign({}, act, {kind: 'state'})); return `state ${ks.map(k => '#' + (k + 1)).join(', ')} ${act.from} → ${act.to} over ${act.frames} frames`; }
          await setStates(ctx, ks, () => act.to, 'state');
          return ks.map(k => `#${k + 1}: ${word(info, k, Math.min(act.to, info[k].n))}`).join(' · ');
        }
        if (w === 'play') {
          if (MOV && MOV.recording) throw new Error(`state play: in a movie, the timed form (state #${ks[0] + 1} 1-${info[ks[0]].n} frames ${2 * info[ks[0]].n})`);
          let fps = 10, bounce = false;
          for (let j = i + 1; j < a.length; j++) {
            if (low[j] === 'fps' && j + 1 < a.length) { fps = +a[++j]; continue; }
            if (low[j] === 'bounce') { bounce = true; continue; }
            throw new Error(`state play: '${a[j]}' is not understood (state #1 play fps 10 bounce)`);
          }
          if (!(fps > 0 && fps <= MAX_FPS)) throw new Error(`state play: fps 0 - ${MAX_FPS}`);
          await setStates(ctx, ks, k => { const s = shownOf(ctx.spec(), k); return s === 'all' ? 1 : s; }, 'state play');
          if (typeof setTimeout !== 'undefined' && !ctx.noLive) startPlay(ctx, ks, fps, bounce);
          if (ctx.stateBars) ctx.stateBars();
          return `playing the states of ${ks.map(k => '#' + (k + 1)).join(', ')} at ${fps} a second${bounce ? ', to and fro' : ''} (state stop)`;
        }
        // (state all thin false: every state overlaid in the model's own style)
        const keepStyle = w === 'all' && low[i + 1] === 'thin' && ['false', 'off', 'no'].includes(low[i + 2]);
        if (a.length > i + 1 && !(keepStyle && a.length === i + 3)) throw new Error(`state: '${a[i + 1]}' is not understood (state #1 3, state #1 next, state #1 all)`);
        stopPlay();
        const sp0 = ctx.spec();
        const want = k => {
          const n = info[k].n, cur = shownOf(sp0, k), c = cur === 'all' ? 1 : cur;
          if (w === 'next') return c >= n ? 1 : c + 1;
          if (w === 'prev' || w === 'previous') return c <= 1 ? n : c - 1;
          if (w === 'first') return 1;
          if (w === 'last') return n;
          if (w === 'all') return 'all';
          if (isInt(w)) { const s = +w; if (s < 1 || s > n) throw new Error(`state: #${k + 1} has states 1 - ${n}, not ${s}`); return s; }
          throw new Error(`state: '${a[i]}' is not a state (a number, next, prev, first, last, all, a-b, play, stop)`);
        };
        const goes = ks.map(k => [k, want(k)]);
        // (all states: each a thin trace - the tube look at 0.3 A - by the style command, so the log shows it: one
        // undo step for both)
        if (w === 'all' && !keepStyle) {
          const thin = ks.filter(k => { const o = sp0.objects[k]; return !(o.cartoon && o.cartoon.style === 'tube'); });
          if (thin.length) return C.runLines([`state ${spec || '#' + ks.map(k => k + 1).join(',')} all thin false`, ...thin.map(k => `style #${k + 1} trace`)], ctx);
        }
        return setStates(ctx, ks, k => goes.find(g => g[0] === k)[1], 'state');
      }});
    C.extend('split', {
      usage: 'split states [#N] [a-b]',
      help: 'Each state of a multi-model file (or those from a to b) as an object of its own - its name and that state, the model\'s style and colouring - added to the scene; the model itself is hidden. A scene holds at most 32 objects.',
      words: ['states'],
      run: async (args, ctx) => {
        const a = args.map(String), low = a.map(x => x.toLowerCase());
        const si = low.indexOf('states');
        if (si < 0) throw new Error('split: split states [#N] (each state of a multi-model file an object of its own)');
        const rest = a.filter((_, j) => j !== si), spec = rest.find(isSpec) || null, r = range(rest.find(x => range(x)));
        const bad = rest.find(x => !isSpec(x) && !range(x));
        if (bad) throw new Error(`split states: '${bad}' is not understood (split states #1 1-10)`);
        const ks = targets(spec, ctx), info = ctx.statesOf();
        if (ks.length !== 1) throw new Error('split states: one model at a time (split states #1)');
        const k = ks[0], n = info[k].n, lo = r ? Math.min(r[0], r[1]) : 1, hi = r ? Math.max(r[0], r[1]) : n;
        if (lo < 1 || hi > n) throw new Error(`split states: #${k + 1} has states 1 - ${n}`);
        const objs = ctx.objects(), max = ctx.maxObjects || 32;
        if (objs.length + hi - lo + 1 > max) throw new Error(`split states: ${hi - lo + 1} new objects would make ${objs.length + hi - lo + 1}, more than the ${max} a scene holds (split states #${k + 1} 1-${max - objs.length})`);
        const name = objs[k].name || `#${k + 1}`;
        await ctx.change(sp => {
          const o = sp.objects[k];
          for (let s = lo; s <= hi; s++) {
            const c = JSON.parse(JSON.stringify(o));
            delete c.state; c.visible = true; c.name = `${name} state ${info[k].ids && info[k].ids[s - 1] != null ? info[k].ids[s - 1] : s}`.slice(0, 120);
            if (s > 1) c.state = s;
            if (c.state === undefined && o.state === 'all') delete c.state;
            sp.objects.push(c);
          }
          o.visible = false;
          return '';
        }, 'split states');
        return `#${k + 1} split: states ${lo} - ${hi} as #${objs.length + 1} - #${objs.length + hi - lo + 1}; #${k + 1} hidden`;
      }});
    if (SUG && SUG.extend) SUG.extend({verbs: ['state', 'split'], recipes: RECIPES,
      examples: {state: ['state #1 3', 'state #1 next', 'state #1 all', 'state #1 1-10 frames 40', 'state #1 play fps 10', 'state stop'],
        split: ['split states #1', 'split states #1 1-5'], morph: ['morph #1.1 #1.10 frames 60']}});
  }
  // the states of models: k -> s (or 'all'), one undo step
  async function setStates(ctx, ks, fn, what) {
    const info = ctx.statesOf();
    const said = [];
    await ctx.change(sp => {
      for (const k of ks) {
        const s = fn(k), o = sp.objects[k];
        if (s === 1) delete o.state; else o.state = s;
        said.push(`#${k + 1}: ${word(info, k, s)}`);
      }
      return '';
    }, what);
    return said.join(' · ');
  }

  const api = {register, rows, wire, parseTimed, stateAt, stopPlay, RECIPES, get playing() { return play.objs.slice(); }};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioStates = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest, root.CelerisStudioMovie); }
})(typeof window !== 'undefined' ? window : globalThis);
