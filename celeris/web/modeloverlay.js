// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// An atomic model drawn over the 3D map viewer (volume.js): a C-alpha (or phosphate) trace or sticks on a 2D canvas laid
// over the map's canvas, projected with the viewer's own camera every frame (viewer.onFrame / camera()), coloured by
// per-residue Q-score, CC, chain or element. Atoms deeper than a few Å behind the map's surface (the viewer's depth
// code, readDepth(), read once the view settles) are drawn faded, so the near side reads first. One residue can be
// highlighted (its atoms bigger, its name beside it) and centred, or focused (the view turns about it, zoomed in).
// A zone (as ChimeraX `volume zone`) shows the map only near the model's atoms (the whole model, one chain, or a
// residue +- n along its chain) with a cosine edge: the weights are made here on the viewer's grid and the viewer
// pulls the density outside to 0 (setZone), so the threshold stays the user's. Only the zone's atoms are drawn then.
//   o = CelerisModelOverlay.attach(viewer, canvas, trace, {colorBy, mode, onPick})   trace: modelval.write_trace's JSON
//   o.set({mode: 'trace' | 'sticks' | 'off', colorBy: 'q' | 'cc' | 'chain' | 'element', fade: bool, width: 1});
//   o.highlight(residueIndex, centre); o.focus(residueIndex, {span_a}); o.unfocus();
//   o.zone({on, radius_a, scope: 'model' | 'chain' | 'near', chain, around: residueIndex, n}); o.dispose()
//   o.extra([{xyz, color, label}]): more traces drawn over the map (xyz: map-file voxels, flat, null x y z = a break):
//   the placements of a fit's solutions, previewed
//   onPick(residueIndex): a click (no drag) on the 3D view near a drawn atom
(function () {
  'use strict';
  const CHAIN = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767', '#9c755f', '#bab0ac'];
  const ELEM = {C: '#c8c8c8', N: '#5a8cff', O: '#ff5a4f', S: '#ffd23f', P: '#ff9f40', SE: '#ffa040'};
  // low (red) - middle (amber) - high (blue): the score's colour, in 16 steps (paths drawn per step)
  const LOW = [208, 59, 59], MID = [250, 178, 25], HIGH = [57, 135, 229];
  const NB = 16;
  const lerp = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
  const RAMP = Array.from({length: NB}, (_, k) => { const t = k / (NB - 1); const c = t < 0.5 ? lerp(LOW, MID, t * 2) : lerp(MID, HIGH, (t - 0.5) * 2); return `rgb(${c[0]},${c[1]},${c[2]})`; });
  const GREY = '#8a8f99';
  // the score ranges mapped onto the ramp: Q 0.1 .. 0.8, residue CC 0.2 .. 0.9
  const RANGE = {q: [0.1, 0.8], cc: [0.2, 0.9]};

  function attach(viewer, mapCanvas, trace, opts = {}) {
    const host = mapCanvas.parentElement;
    const cv = document.createElement('canvas');
    cv.className = 'mo-ov';
    cv.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
    host.appendChild(cv);
    const ctx = cv.getContext('2d');
    const st = {mode: opts.mode || 'trace', colorBy: opts.colorBy || 'q', fade: opts.fade !== false, hi: -1,
                depth: null, depthKey: '', timer: 0, dead: false, width: 1,
                zone: {on: false, radius_a: 3, scope: 'model', chain: '', around: -1, n: 4},
                zoneSel: null, zoneHead: null, zoneKey: '', zoneTimer: 0, zoneMs: 0, focused: -1, extra: []};
    const n = trace.n_atoms, X = trace.xyz, res = trace.res, el = trace.element;
    const R = trace.residues || {}, nres = (R.key || []).length;
    const chainIdx = (() => { const m = new Map(); return (R.chain || []).map(c => { if (!m.has(c)) m.set(c, m.size); return m.get(c); }); })();
    // the trace: consecutive backbone atoms (CA, or P of nucleic acids) of one chain closer than 4.6 / 8 Å
    const segs = [];
    const bb = trace.ca || [];
    const vox = trace.apix || 1;
    for (let k = 1; k < bb.length; k++) {
      const a = bb[k - 1], b = bb[k];
      if ((R.chain || [])[res[a]] !== (R.chain || [])[res[b]]) continue;
      const d = Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]) * vox;
      if (d < (el[a] === 'P' ? 8.0 : 4.6)) segs.push(a, b);
    }
    const bonds = trace.bonds || [];
    const scr = new Float32Array(3 * n);           // per atom: x, y (CSS px), depth code
    const colorOf = r => {                          // a residue's colour bucket (string)
      if (st.colorBy === 'chain') return CHAIN[chainIdx[r] % CHAIN.length];
      if (st.colorBy === 'element') return ELEM.C;
      const v = (R[st.colorBy] || [])[r];
      if (v == null) return GREY;
      const [a, b] = RANGE[st.colorBy] || [0, 1];
      return RAMP[Math.max(0, Math.min(NB - 1, Math.round((v - a) / (b - a) * (NB - 1))))];
    };
    // the viewer's grid: its shape (z, y, x), the shown cube in the map file (crop start / size), the box's extent
    function grid() {
      const hd = viewer.head; if (!hd) return null;
      const sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      const cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || (hd.crop ? [hd.crop, hd.crop, hd.crop] : sh);
      return {hd, sh, ext, cs, cz};
    }
    // atom i in the box's units (about the box's centre)
    const boxOf = (g, i) => [((X[3 * i] + 0.5 - g.cs[2]) / g.cz[2] - 0.5) * g.ext[0], ((X[3 * i + 1] + 0.5 - g.cs[1]) / g.cz[1] - 0.5) * g.ext[1],
                             ((X[3 * i + 2] + 0.5 - g.cs[0]) / g.cz[0] - 0.5) * g.ext[2]];
    function projectAll() {
      const g = grid(), cam = viewer.camera();
      if (!g || !cam || !cam.w) return false;
      const ctr = cam.ctr || [0, 0, 0];
      const r = cam.rot, W = cv.clientWidth, H = cv.clientHeight, asp = cam.w / cam.h;
      for (let i = 0; i < n; i++) {
        const p = boxOf(g, i), px = p[0] - ctr[0], py = p[1] - ctr[1], pz = p[2] - ctr[2];
        const c0 = r[0] * px + r[1] * py + r[2] * pz, c1 = r[3] * px + r[4] * py + r[5] * pz, c2 = r[6] * px + r[7] * py + r[8] * pz;
        const tp = (cam.dist - c2) / (cam.focal || 1.8);
        if (tp <= 1e-4) { scr[3 * i] = NaN; continue; }
        const ux = (c0 + cam.pan[0]) / (tp * asp), uy = (c1 + cam.pan[1]) / tp;
        scr[3 * i] = (ux + 1) / 2 * W; scr[3 * i + 1] = (1 - uy) / 2 * H;
        scr[3 * i + 2] = (tp * Math.hypot(ux * asp, uy, cam.focal || 1.8) - cam.dist + 1) / 2;
      }
      st.boxA = Math.max(...g.cz) * (g.hd.apix_file || trace.apix || 1);     // A per box unit
      st.key = JSON.stringify([cam.rot, cam.dist, cam.pan, cam.ctr, cam.w, cam.h]);
      st.moving = cam.moving;
      return true;
    }
    // behind the surface by more than tol: faded (the depth buffer of the settled view)
    function behind(i) {
      const d = st.depth;
      if (!st.fade || !d || st.depthKey !== st.key) return false;
      const sx = d.w / cv.clientWidth, sy = d.h / cv.clientHeight;
      const x = Math.floor(scr[3 * i] * sx), y = d.h - 1 - Math.floor(scr[3 * i + 1] * sy);
      if (x < 0 || y < 0 || x >= d.w || y >= d.h) return false;
      const a = d.data[4 * (y * d.w + x) + 3];
      if (a >= 252) return false;                   // no surface there (or a see-through one)
      const tol = 4.0 / st.boxA / 2;
      return scr[3 * i + 2] > a / 255 + tol;
    }
    function draw() {
      if (st.dead) return;
      if (!document.contains(cv)) { api.dispose(); return; }     // the page moved on
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = cv.clientWidth, H = cv.clientHeight;
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      if (st.zone.on && viewer.head !== st.zoneHead) applyZoneSoon();      // a new payload (dust, load size): again
      if (st.mode === 'off' || !projectAll()) return;
      const pairs = st.mode === 'sticks' && !(st.moving && bonds.length > 60000) ? bonds : segs;
      const lw = (st.mode === 'sticks' ? 1.6 : 2.6) * st.width * (st.focused >= 0 ? 1.5 : 1);   // close up: thicker
      const zs = st.zone.on ? st.zoneSel : null;     // only the zone's atoms
      // paths per (colour, faded): a handful of strokes for any number of segments
      const groups = new Map();
      for (let k = 0; k < pairs.length; k += 2) {
        const a = pairs[k], b = pairs[k + 1];
        if (Number.isNaN(scr[3 * a]) || Number.isNaN(scr[3 * b])) continue;
        if (zs && !(zs[a] && zs[b])) continue;
        const col = st.mode === 'sticks' && st.colorBy === 'element' ? (ELEM[el[a]] || ELEM.C) : colorOf(res[a]);
        const f = behind(a) && behind(b);
        const key = col + (f ? '|f' : '');
        let g = groups.get(key);
        if (!g) { g = []; groups.set(key, g); }
        g.push(a, b);
      }
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      for (const [key, g] of [...groups.entries()].sort((x, y) => (y[0].endsWith('|f') ? 1 : 0) - (x[0].endsWith('|f') ? 1 : 0))) {
        const faded = key.endsWith('|f');
        ctx.strokeStyle = key.split('|')[0];
        ctx.globalAlpha = faded ? 0.22 : 0.95;
        ctx.lineWidth = faded ? lw * 0.7 : lw;
        ctx.beginPath();
        for (let k = 0; k < g.length; k += 2) { ctx.moveTo(scr[3 * g[k]], scr[3 * g[k] + 1]); ctx.lineTo(scr[3 * g[k + 1]], scr[3 * g[k + 1] + 1]); }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      if (st.extra.length) drawExtra(lw);
      if (st.hi >= 0) {                              // the highlighted residue: its atoms, a ring, its name
        const at = [];
        for (let i = 0; i < n; i++) if (res[i] === st.hi && !Number.isNaN(scr[3 * i])) at.push(i);
        if (at.length) {
          const big = st.focused === st.hi;          // focused: the view is close, the ring stays out of the way
          ctx.fillStyle = '#ffffff';
          for (const i of at) { ctx.beginPath(); ctx.arc(scr[3 * i], scr[3 * i + 1], big ? 2.2 * st.width : 3.2, 0, 2 * Math.PI); ctx.fill(); }
          let cx = 0, cy = 0; at.forEach(i => { cx += scr[3 * i]; cy += scr[3 * i + 1]; }); cx /= at.length; cy /= at.length;
          let rr = 16;
          if (big) { rr = 0; for (const i of at) rr = Math.max(rr, Math.hypot(scr[3 * i] - cx, scr[3 * i + 1] - cy)); rr += 14; }
          ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.globalAlpha = big ? 0.5 : 1;
          ctx.beginPath(); ctx.arc(cx, cy, rr, 0, 2 * Math.PI); ctx.stroke(); ctx.globalAlpha = 1;
          const lab = String((R.key || [])[st.hi] || '').replace(/:/g, ' ');
          ctx.font = '600 12px system-ui, sans-serif'; ctx.textBaseline = 'middle';
          const w = ctx.measureText(lab).width + 10, lx = cx + rr * 0.72 + 6, ly = cy - rr * 0.72;
          ctx.fillStyle = 'rgba(0,0,0,0.65)'; ctx.fillRect(lx, ly - 10, w, 20);
          ctx.fillStyle = '#ffffff'; ctx.fillText(lab, lx + 5, ly);
        }
      }
      // once the view settles: read the map's depth and draw again with the far side faded
      if (st.fade && !st.moving && st.depthKey !== st.key) {
        clearTimeout(st.timer);
        // (later while the ray tracer compiles in the background: the read would wait for it - volume.js bgReady)
        const read = () => { if (st.dead) return; const q = viewer.state && viewer.state.rtBgUntil - performance.now(); if (q > 0) { st.timer = setTimeout(read, q + 10); return; }
          st.depth = viewer.readDepth(); st.depthKey = st.key; draw(); };
        st.timer = setTimeout(read, 180);
      }
    }
    // more traces (solutions previewed): projected with the same camera, a label at the first point on the screen
    function drawExtra(lw) {
      const g = grid(), cam = viewer.camera();
      if (!g || !cam || !cam.w) return;
      const ctr = cam.ctr || [0, 0, 0], r = cam.rot, W = cv.clientWidth, H = cv.clientHeight, asp = cam.w / cam.h;
      const proj = (x, y, z) => {
        const px = ((x + 0.5 - g.cs[2]) / g.cz[2] - 0.5) * g.ext[0] - ctr[0], py = ((y + 0.5 - g.cs[1]) / g.cz[1] - 0.5) * g.ext[1] - ctr[1],
          pz = ((z + 0.5 - g.cs[0]) / g.cz[0] - 0.5) * g.ext[2] - ctr[2];
        const c0 = r[0] * px + r[1] * py + r[2] * pz, c1 = r[3] * px + r[4] * py + r[5] * pz, c2 = r[6] * px + r[7] * py + r[8] * pz;
        const tp = (cam.dist - c2) / (cam.focal || 1.8);
        if (tp <= 1e-4) return null;
        return [((c0 + cam.pan[0]) / (tp * asp) + 1) / 2 * W, (1 - (c1 + cam.pan[1]) / tp) / 2 * H];
      };
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      for (const e of st.extra) {
        const P = e.xyz || [];
        ctx.strokeStyle = e.color || '#ffffff'; ctx.lineWidth = Math.max(1.5, lw); ctx.globalAlpha = 0.95;
        ctx.beginPath();
        let pen = false, lab = null;
        for (let k = 0; k + 2 < P.length; k += 3) {
          if (P[k] == null) { pen = false; continue; }
          const q = proj(P[k], P[k + 1], P[k + 2]);
          if (!q) { pen = false; continue; }
          if (!lab) lab = q;
          if (pen) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]);
          pen = true;
        }
        ctx.stroke();
        if (lab && e.label) {
          ctx.font = '600 12px system-ui, sans-serif'; ctx.textBaseline = 'middle';
          const w = ctx.measureText(e.label).width + 10;
          ctx.globalAlpha = 1; ctx.fillStyle = 'rgba(0,0,0,0.65)'; ctx.fillRect(lab[0] + 6, lab[1] - 10, w, 20);
          ctx.fillStyle = e.color || '#ffffff'; ctx.fillText(e.label, lab[0] + 11, lab[1]);
        }
      }
      ctx.globalAlpha = 1;
    }
    // ------------------------------------------------------------------ the zone
    function zoneAtoms() {                          // per atom: 1 in the zone
      const z = st.zone, sel = new Uint8Array(n), rc = R.chain || [];
      if (z.scope === 'near' && z.around >= 0) {
        const c = rc[z.around], k = Math.max(0, z.n | 0);
        for (let i = 0; i < n; i++) { const r = res[i]; if (Math.abs(r - z.around) <= k && rc[r] === c) sel[i] = 1; }
      } else if (z.scope === 'chain' && z.chain) {
        for (let i = 0; i < n; i++) if (rc[res[i]] === z.chain) sel[i] = 1;
      } else sel.fill(1);
      return sel;
    }
    // weights on the viewer's grid: 255 within radius of a zone atom, a cosine edge to 0 at radius + soft
    function zoneWeights(sel, radius) {
      const g = grid(); if (!g) return null;
      const {sh, cs, cz, hd} = g, size = sh[0] * sh[1] * sh[2];
      const ap = hd.apix_file || trace.apix || 1;
      const f = [cz[2] / sh[2], cz[1] / sh[1], cz[0] / sh[0]], va = f.map(x => x * ap);   // file voxels / A per shown voxel
      const soft = Math.max(1.0, 1.2 * Math.max(...va)), Rm = Math.min(25, radius + soft), R2 = Rm * Rm;
      const D = new Uint8Array(size).fill(255);   // the nearest atom (0.1 A, up to 25.4 A)
      const [NZ, NY, NX] = sh;
      for (let i = 0; i < n; i++) {
        if (!sel[i]) continue;
        const px = (X[3 * i] + 0.5 - cs[2]) / f[0] - 0.5, py = (X[3 * i + 1] + 0.5 - cs[1]) / f[1] - 0.5, pz = (X[3 * i + 2] + 0.5 - cs[0]) / f[2] - 0.5;
        const z0 = Math.max(0, Math.ceil(pz - Rm / va[2])), z1 = Math.min(NZ - 1, Math.floor(pz + Rm / va[2]));
        const y0 = Math.max(0, Math.ceil(py - Rm / va[1])), y1 = Math.min(NY - 1, Math.floor(py + Rm / va[1]));
        const x0 = Math.max(0, Math.ceil(px - Rm / va[0])), x1 = Math.min(NX - 1, Math.floor(px + Rm / va[0]));
        for (let z = z0; z <= z1; z++) {
          const dz = (z - pz) * va[2], dz2 = dz * dz;
          for (let y = y0; y <= y1; y++) {
            const dy = (y - py) * va[1], dyz = dy * dy + dz2;
            if (dyz > R2) continue;
            const row = (z * NY + y) * NX;
            for (let x = x0; x <= x1; x++) {
              const dx = (x - px) * va[0], d2 = dx * dx + dyz;
              if (d2 > R2) continue;
              const q = Math.sqrt(d2) * 10 | 0;
              if (q < D[row + x]) D[row + x] = q;
            }
          }
        }
      }
      const lut = new Uint8Array(256);            // tenths of A -> weight
      for (let q = 0; q < 255; q++) { const d = q / 10; lut[q] = d <= radius ? 255 : d >= Rm ? 0 : Math.round(127.5 * (1 + Math.cos(Math.PI * (d - radius) / (Rm - radius)))); }
      const w = new Uint8Array(size);
      for (let i = 0; i < size; i++) w[i] = lut[D[i]];
      return w;
    }
    function applyZone() {
      st.zoneTimer = 0;
      if (st.dead || !viewer.head || !viewer.setZone) return;
      if (!st.zone.on) { if (st.zoneKey) viewer.setZone(null); st.zoneSel = null; st.zoneHead = viewer.head; st.zoneKey = ''; draw(); return; }
      const key = JSON.stringify([st.zone.radius_a, st.zone.scope, st.zone.chain, st.zone.around, st.zone.n]);
      if (key !== st.zoneKey || viewer.head !== st.zoneHead) {
        const t0 = performance.now(), sel = zoneAtoms();
        viewer.setZone(zoneWeights(sel, Math.max(0.5, +st.zone.radius_a || 3)));
        st.zoneMs = Math.round(performance.now() - t0);
        st.zoneSel = sel;
      }
      st.zoneHead = viewer.head; st.zoneKey = key;
      draw();
    }
    function applyZoneSoon(ms = 0) { clearTimeout(st.zoneTimer); st.zoneTimer = setTimeout(applyZone, ms); }
    // ------------------------------------------------------------------ a residue picked on the 3D view
    let down = null;
    const onDown = e => { down = [e.clientX, e.clientY, performance.now()]; };
    const onUp = e => {
      if (!down || !opts.onPick || st.mode === 'off') return;
      const [x0, y0, t0] = down; down = null;
      if (Math.hypot(e.clientX - x0, e.clientY - y0) > 4 || performance.now() - t0 > 600) return;
      const rc = cv.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top;
      const zs = st.zone.on ? st.zoneSel : null;
      let best = -1, bd = 12 * 12;                  // the nearest drawn atom within 12 px; the front one of a close pair
      for (let i = 0; i < n; i++) {
        if (Number.isNaN(scr[3 * i]) || (zs && !zs[i])) continue;
        const d = (scr[3 * i] - x) ** 2 + (scr[3 * i + 1] - y) ** 2;
        if (d < bd - 9 || (d < bd + 9 && best >= 0 && scr[3 * i + 2] < scr[3 * best + 2])) { bd = Math.min(bd, d); best = i; }
      }
      if (best >= 0) opts.onPick(res[best]);
    };
    mapCanvas.addEventListener('pointerdown', onDown);
    mapCanvas.addEventListener('pointerup', onUp);
    const residueCentre = r => {                    // a residue's atoms' mean (box units)
      const g = grid(); if (!g) return null;
      const c = [0, 0, 0]; let k = 0;
      for (let i = 0; i < n; i++) if (res[i] === r) { const p = boxOf(g, i); c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; k++; }
      return k ? {c: c.map(v => v / k), g} : null;
    };
    const ro = new ResizeObserver(() => draw());
    const api = {
      set(o = {}) { Object.assign(st, o); draw(); },
      get state() { return {mode: st.mode, colorBy: st.colorBy, fade: st.fade, hi: st.hi, width: st.width, zone: Object.assign({}, st.zone), focused: st.focused, zoneMs: st.zoneMs}; },
      // the zone: {on, radius_a, scope: 'model' | 'chain' | 'near', chain, around, n}; any subset
      zone(o = {}) { Object.assign(st.zone, o); applyZoneSoon(o.radius_a !== undefined ? 90 : 0); },
      extra(list) { st.extra = list || []; draw(); },
      // focus on residue r: the view turns about it, zoomed so that span_a (A) fills about the height; a zone of
      // scope 'near' follows it
      focus(r, {span_a = 18} = {}) {
        const b = residueCentre(r); if (!b) return;
        st.hi = r; st.focused = r;
        const boxA = Math.max(...b.g.cz) * (b.g.hd.apix_file || trace.apix || 1);
        viewer.setCenter(b.c, 0.04); viewer.setPan(0, 0); viewer.setDist(Math.max(0.04, 1.3 * span_a / boxA));
        if (st.zone.on && st.zone.scope === 'near') api.zone({around: r});
        draw();
      },
      unfocus() { st.focused = -1; viewer.setCenter([0, 0, 0], 0.6); viewer.setPan(0, 0); draw(); },
      // highlight a residue (index into trace.residues; -1: none); centre: move the view so it is in the middle
      highlight(r, centre = false) {
        st.hi = r;
        if (centre && r >= 0) {
          const b = residueCentre(r), cam = viewer.camera();
          if (b && cam) {
            const P = b.c.map((v, k) => v - (cam.ctr || [0, 0, 0])[k]), q = cam.rot;
            viewer.setPan(-(q[0] * P[0] + q[1] * P[1] + q[2] * P[2]), -(q[3] * P[0] + q[4] * P[1] + q[5] * P[2]));
            return;
          }
        }
        draw();
      },
      residues: nres,
      redraw: draw,
      // where atom i is on the screen ({x, y} CSS px in the canvas, depth code), as last drawn
      screenOf(i) { return {x: scr[3 * i], y: scr[3 * i + 1], depth: scr[3 * i + 2]}; },
      // frame the model: centre the view on it and zoom so that it fills about 70 % of the height (a subunit in a big
      // map); returns its radius in box units
      frame() {
        const g = grid();
        if (!g || !viewer.camera() || !n) return 0;
        const c = [0, 0, 0];
        for (let i = 0; i < n; i++) { const p = boxOf(g, i); c[0] += p[0] / n; c[1] += p[1] / n; c[2] += p[2] / n; }
        let rad = 0;
        for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 4000))) { const p = boxOf(g, i); rad = Math.max(rad, Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])); }
        // turn the map so that the model faces the viewer (its centre on the camera's axis, on the near side)
        const L = Math.hypot(...c);
        if (L > 1e-3 && viewer.state) {
          const u = c.map(x => x / L), ax = [-u[1], u[0], 0], s_ = Math.hypot(ax[0], ax[1]);
          const ang = Math.acos(Math.max(-1, Math.min(1, u[2])));
          const k = s_ > 1e-9 ? ax.map(x => x / s_) : [1, 0, 0], h = Math.sin(ang / 2);
          viewer.state.q = [k[0] * h, k[1] * h, k[2] * h, Math.cos(ang / 2)];
        }
        if (viewer.setCenter) viewer.setCenter([0, 0, 0], 0.6);
        viewer.setPan(0, 0);
        viewer.setDist(Math.max(0.3, L + 2.6 * rad));
        return rad;
      },
      // the mean screen point of a residue's atoms
      residueScreen(r) { let x = 0, y = 0, k = 0; for (let i = 0; i < n; i++) if (res[i] === r && !Number.isNaN(scr[3 * i])) { x += scr[3 * i]; y += scr[3 * i + 1]; k++; } return k ? {x: x / k, y: y / k, atoms: k} : null; },
      dispose() {
        st.dead = true; clearTimeout(st.timer); clearTimeout(st.zoneTimer); ro.disconnect(); viewer.onFrame = null; cv.remove();
        mapCanvas.removeEventListener('pointerdown', onDown); mapCanvas.removeEventListener('pointerup', onUp);
      },
    };
    viewer.onFrame = draw;
    ro.observe(cv);
    draw();
    return api;
  }
  window.CelerisModelOverlay = {attach, RAMP, RANGE, CHAIN, ELEM};
})();
