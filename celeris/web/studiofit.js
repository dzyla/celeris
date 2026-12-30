// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Fitting a model into a map in the Studio (studio_fit.py on the server; docs/studio.md
// "Fitting a model into a map"):
//   move     a mode of the view (mousemode move #1): a drag turns the model about its centre, Shift (or the right
//            button) shifts it in the screen's plane, the wheel moves it toward / away from the viewer - the model
//            object's transform, logged when let go as `turn #1 axis ... angle ... center ...` / `move #1 by ...`
//            (scene axes, A; undo puts it back);
//   fit      `fitmap #1 in #2 [local] [resolution r]`: the Fit model job's local rigid-body refinement on a GPU in a
//            worker process (progress, Cancel), its correlation, the atoms' mean map value and share inside the
//            contour, the shift and the rotation; the model moved by it (one undo step);
//   global   `fitmap #1 in #2 global [resolution r] [symmetric | sym D2]`: a Fit model job queued (the project's queue,
//            its own page); its placements come back as candidates - each shown on the model when clicked, placed
//            with `fitmap #1 in #2 global job N pick K`.
// Pure parts (transforms, the commands' parsing) run in node (tests/test_studio_fit.py).
//   CelerisStudioFit.register(CelerisStudioCmd, CelerisStudioSuggest); .mount(page); .rows(o, k) / .wire(k) (the
//   model panel's Fit group); .compose(T, R, c, d) -> 12 numbers
(function (root) {
  'use strict';
  const NODE = typeof module !== 'undefined' && !!module.exports;
  const I12 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  const r6 = x => Math.round(x * 1e6) / 1e6;
  // ------------------------------------------------------------------ transforms (12 numbers: 3 x 4 row-major R | t)
  function mat(T) { const a = T || I12; return {R: [[a[0], a[1], a[2]], [a[4], a[5], a[6]], [a[8], a[9], a[10]]], t: [a[3], a[7], a[11]]}; }
  const mul = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
  const mv3 = (A, v) => A.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
  function rotAxis(ax, deg) {
    const n = Math.hypot(...ax) || 1, [x, y, z] = ax.map(v => v / n), a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), C = 1 - c;
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
  }
  // x -> Q (R0 x + t0 - c) + c + d: a turn Q about the point c, then a shift d, after the transform T0
  function compose(T0, Q, c, d) {
    const {R, t} = mat(T0), Rn = mul(Q, R), tc = [0, 1, 2].map(i => t[i] - c[i]), q = mv3(Q, tc), tn = [0, 1, 2].map(i => q[i] + c[i] + d[i]);
    return [Rn[0][0], Rn[0][1], Rn[0][2], tn[0], Rn[1][0], Rn[1][1], Rn[1][2], tn[1], Rn[2][0], Rn[2][1], Rn[2][2], tn[2]].map(r6);
  }
  const isI = T => !T || T.every((v, i) => Math.abs(v - I12[i]) < 1e-9);
  // a rotation matrix -> [axis, degrees]
  function axisAngle(Q) {
    const tr = Q[0][0] + Q[1][1] + Q[2][2], a = Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
    if (a < 1e-9) return [[0, 0, 1], 0];
    let ax = [Q[2][1] - Q[1][2], Q[0][2] - Q[2][0], Q[1][0] - Q[0][1]];
    if (Math.hypot(...ax) < 1e-6) {                // (180 degrees: the axis from the matrix's diagonal)
      const k = [0, 1, 2].reduce((b, i) => (Q[i][i] > Q[b][b] ? i : b), 0), v = [0, 0, 0];
      v[k] = Math.sqrt(Math.max(0, (Q[k][k] + 1) / 2)); for (let j = 0; j < 3; j++) if (j !== k) v[j] = Q[k][j] / (2 * v[k]);
      ax = v;
    }
    const n = Math.hypot(...ax); return [ax.map(v => v / n), a * 180 / Math.PI];
  }
  const f3 = v => v.map(x => +(+x).toFixed(3)).join(',');

  // ------------------------------------------------------------------ the page
  let P = null;                                  // mount: {api, command, change, spec(), resolved(), S, status, toast, $, esc, nameOf, vp}
  let mode = null;                               // {k: the model moved by the mouse}
  let run = null;                                // the local fit running: {id, k, line, timer}
  const POLL_LOST_MS = 120000;                   // how long a fit is asked about again while the dashboard does not answer
  let cands = null;                              // {k, m, job, list, shown: number previewed}
  let last = {};                                 // object -> the last fit's numbers
  let preview = null;                            // {k, idx, x0 (drawn voxels), T0}: atoms moved before a commit
  const need = w => { if (!P) throw new Error(`${w}: not available here (the Studio page does it)`); };
  const objsOfModel = k => {
    const T = P.S.trace; if (!T) return null;
    const R = T.residues.obj, out = [];
    for (let i = 0; i < T.n_atoms; i++) if (R[T.res[i]] === k) out.push(i);
    return Int32Array.from(out);
  };
  function frameA() { const hd = P.S.viewer.head, T = P.S.trace; return {ap: hd.apix_file || T.apix || 1, o: hd.origin || [0, 0, 0]}; }
  // the drawn atoms of object k moved by x -> Q (x - c) + c + d (A); from x0 (drawn voxels) when given
  function moveDrawn(pv, Q, c, d) {
    const mv = P.S.model, {ap, o} = frameA(), x0 = pv.x0, n = pv.idx.length, out = new Float32Array(3 * n);
    if (mv.rigidMove) {                          // (the atoms and the cartoon moved as they are: no ribbon made again)
      const q = mv3(Q, [0, 1, 2].map(i => o[i] - c[i]));
      mv.rigidMove(pv.sel, Q, [0, 1, 2].map(i => (q[i] + c[i] + d[i] - o[i]) / ap));
      return;
    }
    for (let j = 0; j < n; j++) {
      const p = [0, 1, 2].map(i => o[i] + ap * x0[3 * j + i] - c[i]), q = mv3(Q, p);
      for (let i = 0; i < 3; i++) out[3 * j + i] = (q[i] + c[i] + d[i] - o[i]) / ap;
    }
    mv.moveAtoms(pv.idx, out, {ribbon: true});
  }
  function grab(k) {
    const T = P.S.trace, idx = objsOfModel(k); if (!idx || !idx.length) throw new Error(`#${k + 1}: no atoms drawn`);
    const sel = Uint8Array.from(T.residues.obj, o => (o === k ? 1 : 0));
    if (P.S.model.rigidMove) P.S.model.rigidMove(null);
    const x0 = new Float32Array(3 * idx.length); for (let j = 0; j < idx.length; j++) for (let i = 0; i < 3; i++) x0[3 * j + i] = T.xyz[3 * idx[j] + i];
    const {ap, o} = frameA(); let s = [0, 0, 0]; for (let j = 0; j < idx.length; j++) for (let i = 0; i < 3; i++) s[i] += x0[3 * j + i];
    return {k, idx, x0, sel, centre: s.map((v, i) => o[i] + ap * v / idx.length), T0: (P.spec().objects[k] || {}).transform || null};
  }
  function restore(pv) {
    if (!pv || !P.S.model || !P.S.trace) return;
    if (P.S.model.rigidMove) { P.S.model.rigidMove(pv.sel, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]); P.S.model.rigidMove(null); }
    else P.S.model.moveAtoms(pv.idx, pv.x0, {ribbon: true});
  }

  // ------------------------------------------------------------------ move mode (mouse)
  function setMode(k) {
    need('mousemode');
    if (k == null) { mode = null; if (P.vp) P.vp.classList.remove('movemodel'); if (P.onMode) P.onMode(null); return 'mouse: the view again'; }
    const o = P.spec().objects[k]; if (!o || o.type !== 'model') throw new Error(`mousemode move: #${k + 1} is not a model`);
    mode = {k}; if (P.vp) P.vp.classList.add('movemodel'); if (P.onMode) P.onMode(k);
    return `mouse: moves #${k + 1} (drag: turn about its centre; Shift-drag or right drag: shift; wheel: nearer / farther; Esc: the view again)`;
  }
  let drag = null, raf = 0;
  function pointer() {
    const vp = P.vp; if (!vp || vp._fitWired) return; vp._fitWired = true;
    const canvasOf = () => vp.querySelector('canvas');
    vp.addEventListener('pointerdown', e => {
      if (!mode || !(e.target && e.target.tagName === 'CANVAS') || !P.S.trace) return;
      e.stopPropagation(); e.preventDefault();
      let pv; try { pv = grab(mode.k); } catch (er) { P.status(er.message, true); return; }
      const shift = e.shiftKey || e.button === 2 || e.button === 1;
      drag = {id: e.pointerId, x: e.clientX, y: e.clientY, shift, pv, Q: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], d: [0, 0, 0], moved: false};
      try { vp.setPointerCapture(e.pointerId); } catch (er) { /* synthetic */ }
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation(); e.preventDefault();
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (!drag.moved && Math.hypot(dx, dy) < 2) return;
      drag.x = e.clientX; drag.y = e.clientY; drag.moved = true;
      const cam = P.S.viewer.camera(), R = cam.rot, xs = [R[0], R[1], R[2]], ys = [R[3], R[4], R[5]];
      if (drag.shift) {
        const c = canvasOf(), H = (c && c.clientHeight) || 600, k = P.aPerPx ? P.aPerPx(H) : 0.2;
        for (let i = 0; i < 3; i++) drag.d[i] += k * (dx * xs[i] - dy * ys[i]);
      } else {                                   // (a trackball: the axis across the drag in the screen's plane)
        const ax = [0, 1, 2].map(i => dy * xs[i] + dx * ys[i]), deg = Math.hypot(dx, dy) * 0.5;
        drag.Q = mul(rotAxis(ax, deg), drag.Q);
      }
      if (!raf) raf = requestAnimationFrame(() => { raf = 0; if (drag) moveDrawn(drag.pv, drag.Q, drag.pv.centre, drag.d); });
    }, true);
    const end = e => {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation();
      const g = drag; drag = null; if (raf) { cancelAnimationFrame(raf); raf = 0; }
      if (!g.moved) return;
      const k = g.pv.k, [ax, deg] = axisAngle(g.Q), c = g.pv.centre;
      const line = g.shift ? `move #${k + 1} by ${f3(g.d)}` : `turn #${k + 1} axis ${f3(ax)} angle ${+deg.toFixed(3)} center ${f3(c)}`;
      settle();
      P.command(line).catch(() => restore(g.pv));
    };
    vp.addEventListener('pointerup', end, true); vp.addEventListener('pointercancel', end, true);
    vp.addEventListener('wheel', e => {
      if (!mode || !(e.target && e.target.tagName === 'CANVAS') || !P.S.trace) return;
      e.stopPropagation(); e.preventDefault();
      const cam = P.S.viewer.camera(), R = cam.rot, zs = [R[6], R[7], R[8]], a = Math.max(-5, Math.min(5, -e.deltaY * 0.02));
      wheelAcc = wheelAcc || {pv: grab(mode.k), d: [0, 0, 0]};
      for (let i = 0; i < 3; i++) wheelAcc.d[i] += a * zs[i];
      moveDrawn(wheelAcc.pv, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], wheelAcc.pv.centre, wheelAcc.d);
      clearTimeout(wheelT); wheelT = setTimeout(() => { const w = wheelAcc; wheelAcc = null; settle(); P.command(`move #${w.pv.k + 1} by ${f3(w.d)}`).catch(() => restore(w.pv)); }, 350);
    }, {capture: true, passive: false});
    vp.addEventListener('contextmenu', e => { if (mode) e.preventDefault(); }, true);
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && mode && !e.target.closest('input, textarea')) P.command('mousemode off').catch(() => {}); });
  }
  let wheelAcc = null, wheelT = 0;
  // a live move ended: the atoms are where its command puts them (the server's trace will match: no ribbon made again),
  // so what keys on the atoms' places (annotations, glycan symbols) is made again with the command's restyle
  function settle() {
    const mv = P.S.model, T = P.S.trace;
    if (mv && mv.rigidMove) mv.rigidMove(null);
    if (T) T.xyzRev = (T.xyzRev || 0) + 1;
  }

  // ------------------------------------------------------------------ the object's moves (commands)
  // move #1 by dx,dy,dz | move #1 x 5 [y 2] [z -1] | move #1 reset; turn #1 axis ax,ay,az angle deg [center x,y,z] |
  // turn #1 x 30 [center ...] (scene axes, A; the centre: the model's atoms' centre unless given)
  const claims = args => args.length > 0 && /^#\d+$/.test(String(args[0]));
  function objectMove(args, ctx, H) {
    const cmd = args[0], k = +String(args[1]).slice(1) - 1, all = ctx.objects();
    if (!all[k] || all[k].type !== 'model') throw new Error(`${cmd}: #${k + 1} is not a model of the scene (maps and the view: ${cmd} without #N)`);
    const rest = args.slice(2);
    if (rest.length === 1 && String(rest[0]).toLowerCase() === 'reset') return ctx.change(sp => { delete sp.objects[k].transform; return `#${k + 1} back where its file puts it`; }, 'move');
    const [opt, words] = H.options(rest, ['by', 'x', 'y', 'z', 'axis', 'angle', 'center', 'centre'], cmd);
    if (words.length) throw new Error(`${cmd} #${k + 1}: '${words.join(' ')}' is not understood`);
    const vec = (v, w) => { const a = String(v).split(',').map(Number); if (a.length !== 3 || !a.every(isFinite)) throw new Error(`${cmd}: ${w} x,y,z`); return a; };
    let Q = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], d = [0, 0, 0];
    if (cmd === 'move') {
      if (opt.by != null) d = vec(opt.by, 'by');
      for (const [i, a] of [[0, 'x'], [1, 'y'], [2, 'z']]) if (opt[a] != null) d[i] += H.num(opt[a], a, -1e5, 1e5);
      if (opt.axis != null || opt.angle != null) throw new Error('move: by x,y,z or x / y / z (turn #N turns)');
      if (!d.some(x => x)) throw new Error(`move #${k + 1}: by dx,dy,dz (Å) or x / y / z`);
    } else {
      if (opt.axis != null) { if (opt.angle == null) throw new Error('turn: axis ... angle degrees'); Q = rotAxis(vec(opt.axis, 'axis'), H.num(opt.angle, 'angle', -3600, 3600)); }
      for (const [a, v] of [['x', [1, 0, 0]], ['y', [0, 1, 0]], ['z', [0, 0, 1]]]) if (opt[a] != null) Q = mul(rotAxis(v, H.num(opt[a], a, -3600, 3600)), Q);
      if (opt.by != null) d = vec(opt.by, 'by');
      if (opt.axis == null && opt.x == null && opt.y == null && opt.z == null) throw new Error(`turn #${k + 1}: axis ax,ay,az angle deg, or x / y / z degrees`);
    }
    const cv = opt.center ?? opt.centre;
    let c = cv != null ? vec(cv, 'center') : null;
    if (!c) { if (!ctx.objectCentre) throw new Error(`${cmd} #${k + 1}: center x,y,z (Å)`); c = ctx.objectCentre(k); }
    return ctx.change(sp => {
      const o = sp.objects[k];
      const T = compose(o.transform || null, Q, c, d);
      if (isI(T)) delete o.transform; else o.transform = T;
      const [ax, deg] = axisAngle(Q);
      return cmd === 'move' ? `#${k + 1} moved ${f3(d)} Å` : `#${k + 1} turned ${+deg.toFixed(2)}° about ${f3(ax)}`;
    }, 'move');
  }

  // ------------------------------------------------------------------ fitmap
  function fitmapArgs(args, ctx, H) {
    const [opt, words] = H.options(args, ['in', 'resolution', 'sym', 'job', 'pick', 'copies'], 'fitmap');
    const flags = words.map(w => String(w).toLowerCase());
    if (flags[0] === 'cancel') return {cancel: true};
    const m = /^#(\d+)$/.exec(String(words[0] || '')), all = ctx.objects();
    if (!m || !all[+m[1] - 1] || all[+m[1] - 1].type !== 'model') throw new Error('fitmap #1 in #2 [local | global] [resolution r]: a model, then in a map');
    const k = +m[1] - 1, w = /^#(\d+)$/.exec(String(opt.in || ''));
    if (!w || !all[+w[1] - 1] || all[+w[1] - 1].type !== 'map') throw new Error('fitmap: in #M (a map of the scene)');
    const extra = flags.slice(1).filter(f => !['local', 'global', 'symmetric'].includes(f));
    if (extra.length) throw new Error(`fitmap: '${extra.join(' ')}' is not understood (local, global, resolution r, symmetric, sym D2, job N pick K)`);
    const glob = flags.includes('global') || opt.job != null || opt.pick != null;
    if (flags.includes('local') && glob) throw new Error('fitmap: local or global');
    const res = opt.resolution != null ? H.num(opt.resolution, 'resolution', 1, 50) : 0;
    if (opt.sym != null && !/^(C\d+|D\d+|T|O|I\d?)$/i.test(String(opt.sym))) throw new Error(`fitmap sym ${opt.sym}: a point group (C2, D2, O, I ...)`);
    if ((opt.job != null) !== (opt.pick != null)) throw new Error('fitmap ... global job N pick K: a placement of a Fit model job');
    return {k, m: +w[1] - 1, global: glob, res, symmetric: flags.includes('symmetric') || opt.sym != null, sym: opt.sym ? String(opt.sym).toUpperCase() : '',
      job: opt.job != null ? H.num(opt.job, 'job', 1, 1e6) : null, pick: opt.pick != null ? H.num(opt.pick, 'pick', 1, 1000) : null,
      copies: opt.copies != null ? H.num(opt.copies, 'copies', 1, 100) : null};
  }
  async function fitmap(args, ctx, H) {
    const a = fitmapArgs(args, ctx, H);
    if (a.cancel) { need('fitmap cancel'); return cancel(); }
    need('fitmap');
    if (a.pick != null) return pickCandidate(a.k, a.m, a.job, a.pick);
    return a.global ? fitGlobal(a) : fitLocal(a);
  }
  const files = (k, m) => {
    const rs = P.resolved(); if (!rs) throw new Error('fitmap: the scene is not drawn yet');
    const mo = rs.objects[k], ma = rs.objects[m];
    if (!mo || !mo.path || !ma || !ma.path) throw new Error('fitmap: the model\'s and the map\'s files are not known yet');
    return {model: mo.path, map: ma.path, mapJob: ma.job || null};
  };
  async function fitLocal(a) {
    if (run) throw new Error('fitmap: a fit is running (fitmap cancel)');
    const f = files(a.k, a.m), o = P.spec().objects[a.k];
    const st = await P.api('/api/project/studio/fit', {model: f.model, map: f.map, transform: o.transform || null, resolution: a.res || 0, level: P.levelOf ? P.levelOf(a.m) : null});
    const idOf = x => x ? JSON.stringify([x.type, x.source]) : '', want = idOf(o);
    return new Promise((ok, no) => {
      const me = run = {id: st.id, k: a.k, m: a.m, t0: performance.now(), settle: ok};
      render();
      const poll = async () => {
        if (run !== me) return;                                // (cancelled: cancel() settled the command)
        let s;
        try { s = await P.api('/api/project/studio/fit/status?id=' + encodeURIComponent(me.id)); me.lost = 0; }
        catch (e) {
          // (the dashboard restarting: the fit goes on in its own process and the new dashboard takes it over - asked
          // again for POLL_LOST_MS; a fit the server does not know ends the command at once)
          if (run !== me) return;
          me.lost = me.lost || performance.now();
          if (!/no fit/.test(String(e.message)) && performance.now() - me.lost < POLL_LOST_MS) {
            run.stage = 'waiting for the dashboard'; render(); run.timer = setTimeout(poll, 2000); return;
          }
          run = null; render(); no(e); return;
        }
        if (run !== me) return;
        run.stage = s.stage; run.seconds = s.seconds; render();
        if (s.state === 'starting' || s.state === 'running') { run.timer = setTimeout(poll, 400); return; }
        run = null;
        // (the model may have moved in the list, or been closed, while the server worked)
        const objs = P.spec().objects, k = idOf(objs[me.k]) === want ? me.k : objs.findIndex(x => idOf(x) === want);
        if (s.state === 'cancelled') { render(); ok('fit cancelled'); return; }
        if (s.state === 'failed' || !s.result || s.result.error) { render(); no(new Error('fit: ' + ((s.result && s.result.error) || 'failed'))); return; }
        if (k < 0) { render(); no(new Error('fit: the model was closed while it was fitted: nothing moved')); return; }
        const r = s.result; last[k] = r;
        const msg = `#${k + 1} fitted in #${a.m + 1}: correlation ${r.cc}, mean map value ${r.mean_value}${r.inside != null ? `, ${(100 * r.inside).toFixed(1)} % of atoms inside the contour` : ''}; moved ${r.shift_a} Å, turned ${r.rotation_deg}° (${r.seconds} s on ${r.device})`;
        try { await P.change(sp => { sp.objects[k].transform = r.transform; return msg; }, 'fit'); } catch (e) { no(e); return; }
        render(); ok(msg);
      };
      me.timer = setTimeout(poll, 300);
    });
  }
  async function cancel() {
    if (!run) return 'no fit is running';
    const me = run; clearTimeout(me.timer); run = null;        // (a poll in flight sees run !== its own and stops)
    try { await P.api('/api/project/studio/fit/cancel', {id: me.id}); }
    finally { render(); if (me.settle) me.settle('fit cancelled'); }   // (the fitmap command that started it ends too)
    return 'fit cancelled';
  }
  async function fitGlobal(a) {
    const f = files(a.k, a.m);
    const r = await P.api('/api/project/studio/fit/global', {model: f.model, map: f.map, map_job: f.mapJob, resolution: a.res || 0,
      symmetric: a.symmetric, sym: a.sym, copies: a.copies || 1});
    cands = {k: a.k, m: a.m, job: r.id, name: r.job, list: [], status: r.status, model: f.model};
    render(); follow();
    return `Fit model job ${r.job} queued (global search of #${a.k + 1} in #${a.m + 1}); its placements come back here when it finishes`;
  }
  let followT = 0;
  async function follow() {
    clearTimeout(followT); if (!cands || !P) return;
    const c = cands, hd = P.S.viewer && P.S.viewer.head;
    try {
      const r = await P.api('/api/project/studio/fit/candidates', {job: c.job, model: c.model, frame: hd ? {apix: hd.apix_file, origin: hd.origin} : null});
      if (cands !== c) return;
      c.status = r.status; c.list = r.solutions || []; c.confidence = r.confidence; c.hand = r.hand_flipped;
      render();
      if (!['finished', 'failed', 'stopped', 'cancelled'].includes(r.status)) followT = setTimeout(follow, 3000);
      else if (r.status === 'finished') P.status(`${c.name}: ${c.list.length} placements${c.confidence ? ' (' + (c.confidence.level || '') + ')' : ''} - click one to see it, Place to keep it`);
    } catch (e) { if (cands === c) { c.error = e.message; render(); followT = setTimeout(follow, 6000); } }
  }
  // a candidate shown on the model (atoms moved, nothing in the scene yet)
  function showCandidate(n) {
    if (!cands) return;
    const c = cands.list.find(x => x.number === n); if (!c) return;
    if (!preview || preview.k !== cands.k) { restore(preview); preview = grab(cands.k); }
    const {R: R0, t: t0} = mat(preview.T0), {R: R1, t: t1} = mat(c.transform);
    // drawn x = R0 f + t0 -> R1 f + t1 = M (x - t0) + t1, M = R1 R0^T
    const R0t = [0, 1, 2].map(i => [0, 1, 2].map(j => R0[j][i])), M = mul(R1, R0t), d = [0, 1, 2].map(i => t1[i] - t0[i]);
    moveDrawn(preview, M, t0, d);
    cands.shown = n; render();
  }
  function clearPreview() { if (preview) { restore(preview); preview = null; } if (cands) cands.shown = null; }
  async function pickCandidate(k, m, job, n) {
    let c = cands && cands.job === job && cands.k === k ? cands.list.find(x => x.number === n) : null;
    if (!c) {
      const f = files(k, m), r = await P.api('/api/project/studio/fit/candidates', {job, model: f.model});
      c = (r.solutions || []).find(x => x.number === n);
      if (!c) throw new Error(`fitmap: job ${job} has no placement ${n}${r.status !== 'finished' ? ` (it is ${r.status})` : ''}`);
    }
    if (c.flipped) throw new Error(`placement ${n} fits the mirrored map: flip the map's hand first (Map tools)`);
    preview = null;
    if (cands) cands.shown = null;
    return P.change(sp => { sp.objects[k].transform = c.transform; return `#${k + 1} placed as placement ${n} of job ${job} (correlation ${c.cc})`; }, 'fit');
  }

  // ------------------------------------------------------------------ the model panel's group
  const fmt = (v, d = 3) => (v == null ? '–' : (+v).toFixed(d));
  // the group in its own box (#fitgrp): progress and results redraw it alone, the typed settings kept
  function rows(o, k) { return P ? `<div id="fitgrp" data-k="${k}">${inner(o, k)}</div>` : ''; }
  function inner(o, k) {
    if (!P) return '';
    const sp = P.spec(), maps = sp.objects.map((x, i) => (x.type === 'map' ? i : -1)).filter(i => i >= 0);
    if (!maps.length) return `<h3 class="sub">Fit into a map</h3><div class="note">Open a map to fit this model into it.</div>`;
    const esc = P.esc, rr = run && run.k === k ? run : null, L = last[k], C = cands && cands.k === k ? cands : null;
    const m0 = (C && C.m) ?? (rr && rr.m) ?? (P.drawnMap ? P.drawnMap() : maps[0]);
    return `<h3 class="sub">Fit into a map</h3>
      <div class="row"><label for="sfmap">Map</label><select id="sfmap">${maps.map(i => `<option value="${i}" ${i === m0 ? 'selected' : ''}>#${i + 1} ${esc(P.nameOf(i))}</option>`).join('')}</select></div>
      <div class="row"><label for="sfres" title="the map's resolution for the fit (0: from its pixel size)">Resolution</label><input id="sfres" type="number" min="0" max="50" step="0.5" placeholder="auto" style="max-width:62px"><span class="muted">Å</span>
        <label class="muted" style="min-width:0" title="a map with a point group: its symmetry copies count as one placement (global)"><input type="checkbox" id="sfsym"> symmetric</label></div>
      <div class="row"><button id="sfmove" aria-pressed="${mode && mode.k === k ? 'true' : 'false'}" title="drag in the view to turn the model, Shift-drag to shift it, the wheel to bring it nearer; Esc: the view again">${mode && mode.k === k ? 'Moving the model…' : 'Move model'}</button>
        <button id="sfreset" ${o.transform ? '' : 'disabled'} title="where its file puts it">Reset</button></div>
      <div class="row"><button id="sflocal" ${rr ? 'disabled' : ''} title="a rigid-body refinement from where the model is now (GPU)">Fit</button><button id="sfglobal" title="a Fit model job: every orientation and position (the project's queue)">Fit globally</button>
        <button id="sfcancel" ${rr ? '' : 'hidden'}>Cancel</button></div>
      ${rr ? `<div class="note">${esc(rr.stage || 'starting…')} (${fmt(rr.seconds, 0)} s)</div>` : ''}
      ${L ? `<div class="kv fitkv"><span>Correlation</span><b>${fmt(L.cc)}</b><span>Mean map value</span><b>${fmt(L.mean_value, 4)}</b>${L.inside != null ? `<span>Inside the contour</span><b>${fmt(100 * L.inside, 1)} %</b>` : ''}<span>Shift</span><b>${fmt(L.shift_a, 2)} Å</b><span>Rotation</span><b>${fmt(L.rotation_deg, 2)}°</b><span>Took</span><b>${fmt(L.seconds, 1)} s (${esc(L.device)})</b></div>` : ''}
      ${C ? `<div class="note">${esc(C.name)}: ${esc(C.status)}${C.error ? ' · ' + esc(C.error) : ''}${C.confidence && C.confidence.level ? ` · ${esc(C.confidence.level)}` : ''}${C.hand ? ' · it fits the mirrored map' : ''}</div>
        ${C.list.length ? `<div class="tbl"><table class="fcands"><thead><tr><th>#</th><th title="correlation (* at the search's resolution)">cc</th><th title="sigmas above the search's noise">z</th><th></th></tr></thead><tbody>${C.list.map(x => `<tr data-n="${x.number}" class="${C.shown === x.number ? 'sel' : ''}"><td><a href="#" data-show="${x.number}">${x.number}</a></td><td title="${x.cc != null ? 'at the map\'s resolution' : 'at the search\'s resolution'}">${fmt(x.cc ?? x.cc_search)}${x.cc == null ? '*' : ''}</td><td>${fmt(x.z, 1)}</td><td>${x.flipped ? '<span class="muted">mirrored</span>' : `<button data-place="${x.number}">Place</button>`}</td></tr>`).join('')}</tbody></table></div>
          <div class="row"><button id="sfcback" ${C.shown != null ? '' : 'disabled'}>Back</button><button id="sfcdone">Close the list</button></div>` : ''}` : ''}`;
  }
  function wire(k) {
    if (!P) return;
    const $ = P.$, run_ = line => P.command(line).catch(e => P.toast(e.message));
    if (!$('#sfmap')) return;
    const tail = () => { const r = parseFloat($('#sfres').value); return (r >= 1 ? ` resolution ${r}` : '') + ($('#sfsym').checked ? ' symmetric' : ''); };
    $('#sfmove').onclick = () => run_(mode && mode.k === k ? 'mousemode off' : `mousemode move #${k + 1}`);
    $('#sfreset').onclick = () => run_(`move #${k + 1} reset`);
    $('#sflocal').onclick = () => run_(`fitmap #${k + 1} in #${+$('#sfmap').value + 1}${tail().replace(' symmetric', '')}`);
    $('#sfglobal').onclick = () => run_(`fitmap #${k + 1} in #${+$('#sfmap').value + 1} global${tail()}`);
    $('#sfcancel').onclick = () => run_('fitmap cancel');
    const tb = document.querySelector('.fcands');
    if (tb) {
      tb.querySelectorAll('a[data-show]').forEach(a => { a.onclick = e => { e.preventDefault(); showCandidate(+a.dataset.show); }; });
      tb.querySelectorAll('button[data-place]').forEach(b => { b.onclick = () => run_(`fitmap #${cands.k + 1} in #${cands.m + 1} global job ${cands.job} pick ${b.dataset.place}`); });
    }
    if ($('#sfcback')) $('#sfcback').onclick = () => { clearPreview(); render(); };
    if ($('#sfcdone')) $('#sfcdone').onclick = () => { clearPreview(); cands = null; clearTimeout(followT); render(); };
  }
  function render() {
    if (!P || typeof document === 'undefined') return;
    const box = document.getElementById('fitgrp'); if (!box) return;
    const k = +box.dataset.k, o = P.spec().objects[k]; if (!o || o.type !== 'model') return;
    const keep = ['sfmap', 'sfres', 'sfsym'].map(id => { const e = document.getElementById(id); return e ? [id, e.type === 'checkbox' ? e.checked : e.value] : null; }).filter(Boolean);
    box.innerHTML = inner(o, k);
    for (const [id, v] of keep) { const e = document.getElementById(id); if (!e) continue; if (e.type === 'checkbox') e.checked = v; else if ([...(e.options || [])].some(x => x.value === v) || e.tagName !== 'SELECT') e.value = v; }
    wire(k);
  }
  function mount(page) { P = page; pointer(); }

  const RECIPES = [
    {line: 'fitmap #1 in #2', when: ['map', 'models'], words: 'fit model map rigid body local refine dock fitmap'},
    {line: 'fitmap #1 in #2 global', when: ['map', 'models'], words: 'fit model map global search dock place find everywhere'},
    {line: 'mousemode move #1', when: ['models'], words: 'move model drag rotate shift by hand mouse place'}];
  function register(C, SUG) {
    if (!C || !C.extend || C.COMMANDS.fitmap) return;
    C.extend('object moves', {hidden: true, claims, run: (args, ctx, H) => objectMove(args, ctx, H)});
    C.COMMANDS.move[0] += ' | move #N by dx,dy,dz | move #N x d [y d] [z d] | move #N reset';
    C.COMMANDS.move[1] += ' With a model (#N): that model moves (its transform; Å along the scene\'s axes) - reset: where its file puts it.';
    C.COMMANDS.turn[0] += ' | turn #N axis ax,ay,az angle deg [center x,y,z] | turn #N x deg [center x,y,z]';
    C.COMMANDS.turn[1] += ' With a model (#N): that model turns about the scene\'s axis given, about its atoms\' centre or the centre given (Å) - the mouse\'s moves of a model (mousemode move) are logged so.';
    C.extend('fitmap', {usage: 'fitmap #M in #V [local | global] [resolution r] [symmetric | sym D2] | fitmap #M in #V global job N pick K | fitmap cancel',
      help: 'Fit model #M into map #V as a rigid body with the Fit model job\'s engine: local - from where the model is now (bring it close first: mousemode move #M), on a GPU, the correlation, mean map value, atoms inside the contour, shift and rotation reported, the model moved (undo puts it back); global - a Fit model job over every orientation and position (the project\'s queue), its placements listed in the model\'s panel to show and place (job N pick K).',
      words: ['in', 'local', 'global', 'resolution', 'symmetric', 'sym', 'job', 'pick', 'cancel'], run: (args, ctx, H) => fitmap(args, ctx, H)});
    C.extend('mousemode', {usage: 'mousemode move #N | mousemode off', help: 'The mouse moves model #N relative to the maps (drag: turn about its centre; Shift-drag or the right button: shift; wheel: nearer or farther), each move logged as turn #N ... / move #N ...; off: the mouse moves the view again (Esc too).',
      words: ['move', 'off'], run: args => {
        const a = args.map(x => String(x).toLowerCase());
        if (a[0] === 'off' || a[0] === 'view' || !a.length) return setMode(null);
        if (a[0] !== 'move' || !/^#\d+$/.test(a[1] || '')) throw new Error('mousemode move #N | mousemode off');
        return setMode(+a[1].slice(1) - 1);
      }});
    if (SUG && SUG.extend) SUG.extend({verbs: ['fitmap', 'mousemode'], recipes: RECIPES,
      examples: {fitmap: ['fitmap #1 in #2', 'fitmap #1 in #2 resolution 4', 'fitmap #1 in #2 global', 'fitmap cancel'], mousemode: ['mousemode move #1', 'mousemode off']}});
  }
  const api = {compose, axisAngle, rotAxis, mat, claims, fitmapArgs, register, mount, rows, wire, get mode() { return mode; }, get running() { return run; }, get candidates() { return cands; },
    showCandidate, clearPreview, setMode, RECIPES};
  if (NODE) module.exports = api;
  else { root.CelerisStudioFit = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
