// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map + model view, part 6 of modelview.js: a view's labels and pointer (viewPick(view), called by attach()) -
// labels, validation markers and overlays on the 2D canvas, picking, the pointer and wheel, the camera.
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts;          // this script's parts so far (modelview.js: the list)
  const {G} = MP;
  function viewPick(view) {
    const {viewer, mapCanvas, opts, gl, vst, software, st, applyZoneSoon, boxA, sphereCentre, fogRange, look} = view;
    // ------------------------------------------------------------------ labels (a 2D canvas over the view)
    const host = mapCanvas.parentElement;
    const cv = document.createElement('canvas');
    cv.className = 'mv-labels'; cv.setAttribute('aria-hidden', 'true'); cv.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
    host.appendChild(cv);
    const ctx = cv.getContext('2d');
    function project(x, y, z) {                     // map-file voxel -> CSS px in the first tile, view depth
      const hd = viewer.head, cam = viewer.camera(); if (!hd || !cam) return null;
      const {s, o} = G.voxToBox(hd), r = cam.rot, c = cam.ctr;
      const px = x * s[0] + o[0] - c[0], py = y * s[1] + o[1] - c[1], pz = z * s[2] + o[2] - c[2];
      const c0 = r[0] * px + r[1] * py + r[2] * pz, c1 = r[3] * px + r[4] * py + r[5] * pz, c2 = r[6] * px + r[7] * py + r[8] * pz;
      const dz = cam.dist - c2; if (dz <= 1e-4) return null;
      const W = cv.clientWidth, H = cv.clientHeight, tw = st.clip === 'beside' ? W / 2 : W, asp = tw / Math.max(H, 1);
      const F = cam.focal || 1.8, ux = (c0 + cam.pan[0]) * F / (dz * asp), uy = (c1 + cam.pan[1]) * F / dz;
      return {x: (ux + 1) / 2 * tw, y: (1 - uy) / 2 * H, z: dz};
    }
    const residueAt = r => { const c = [0, 0, 0]; let k = 0; for (let a = view.by.start[r]; a < view.by.start[r + 1]; a++) { const i = view.by.order[a]; c[0] += view.X[3 * i]; c[1] += view.X[3 * i + 1]; c[2] += view.X[3 * i + 2]; k++; } return k ? c.map(v => v / k) : null; };
    const pill = (txt, x, y, col = '#ffffff') => {
      if (vst.hideLabels) return;                    // (labels hidden: Shift + V, volume.js setLabels - in exports too)
      ctx.font = '600 12px system-ui, sans-serif'; ctx.textBaseline = 'middle';
      const w = ctx.measureText(txt).width + 10, W = cv.clientWidth, H = cv.clientHeight;
      // (a label of a point outside the view is left out: kept inside, labels of atoms off to one side piled up along
      // the view's edge; one just past the edge - its offset - is still moved in)
      if (!(x >= -16 && y >= -16 && x <= W + 16 && y <= H + 16)) return;
      const lx = Math.max(2, Math.min(W - w - 2, x)), ly = Math.max(12, Math.min(H - 12, y));
      ctx.fillStyle = 'rgba(0,0,0,0.65)'; ctx.fillRect(lx, ly - 10, w, 20);
      ctx.fillStyle = col; ctx.fillText(txt, lx + 5, ly);
    };
    function labels() {
      if (st.dead) return;
      if (!document.contains(cv)) { view.api.dispose(); return; }
      const dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
      if (st.zone.on && viewer.head !== st.zoneHead) applyZoneSoon();    // a new payload (dust, load size)
      if (st.sel >= 0) {
        const c = residueAt(st.sel), p = c && project(c[0], c[1], c[2]);
        if (p) pill(String((view.R.key || [])[st.sel] || '').replace(/:/g, ' '), p.x + 14, p.y - 14);
      }
      if ((st.marks || []).length) {               // pinned atoms, water sites (modeledit.js): a ring - faded by the view's fog
        const fr = fogRange(), cam = viewer.camera(), hd = viewer.head;   // like the atoms, smaller further away, dimmed
        const cxm = G.contextOf(st.context), dimF = st.sel >= 0 && cxm.dim ? look().dim : 1;   // outside the map sphere
        const vb = hd ? G.voxToBox(hd) : null, ka = hd ? Math.max(...G.gridOf(hd).ext) / boxA(hd) : 1;
        const sc = st.mapRadius > 0 && dimF < 1 && hd ? sphereCentre() : null;
        for (const mk of st.marks) {
          const P = mk.xyz || (mk.atom < view.n ? [view.X[3 * mk.atom], view.X[3 * mk.atom + 1], view.X[3 * mk.atom + 2]] : null), p = P && project(P[0], P[1], P[2]); if (!p) continue;
          let a = 1 - G.fogAt(fr, p.z);
          if (sc && vb) { const d = Math.hypot(...[0, 1, 2].map(k => P[k] * vb.s[k] + vb.o[k] - sc[k])) / ka; if (d > st.mapRadius) a *= dimF; }
          if (mk.on) a = Math.max(a, 0.9);                              // (the one being looked at)
          if (a < 0.06) continue;
          const rr = (mk.on ? 9 : 6) * Math.max(0.45, Math.min(1.8, cam ? cam.dist / p.z : 1));
          ctx.globalAlpha = a; ctx.strokeStyle = mk.color || '#ffd23f'; ctx.lineWidth = mk.on ? 3 : 2;
          ctx.beginPath(); ctx.arc(p.x, p.y, rr, 0, 2 * Math.PI); ctx.stroke();
          if (mk.label) pill(mk.label, p.x + 8, p.y - 8, mk.color || '#ffd23f');
        }
        ctx.globalAlpha = 1;
      }
      validationMarkers();
      if (st.tug) {                                 // the tug: the atom to the pointer
        const a = st.tug.atom, p = project(view.X[3 * a], view.X[3 * a + 1], view.X[3 * a + 2]);
        if (p) { ctx.strokeStyle = '#ff5ad1'; ctx.lineWidth = 2; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(st.tug.x, st.tug.y); ctx.stroke(); ctx.setLineDash([]);
          ctx.fillStyle = '#ff5ad1'; ctx.beginPath(); ctx.arc(st.tug.x, st.tug.y, 4, 0, 2 * Math.PI); ctx.fill(); }
      }
      if (st.hover >= 0 && st.hover !== st.sel) pill(String((view.R.key || [])[st.hover] || '').replace(/:/g, ' '), st.hoverXY[0] + 12, st.hoverXY[1] - 12, '#ffe9a8');
      for (const e of st.extra || []) {
        const P = e.xyz || [];
        if (e.label && P.length >= 3 && P[0] != null) { const p = project(P[0], P[1], P[2]); if (p) pill(e.label, p.x + 6, p.y, e.color || '#ffffff'); }
      }
      overlays();
      if (opts.onFrame) opts.onFrame();
    }
    // validation markers (modelmarkers.py via the page, the kinds of Croll 2018 and Emsley et al. 2010; each kind switched by the page: keys 1 2 3):
    // cis peptides as their filled peptide plane (red, green before a proline, orange twisted), Ramachandran outliers as a
    // red disc at the CA and allowed residues as a small yellow ring, rotamer outliers as a magenta ring at the side chain's
    // centre; faded by the view's fog like the atoms, at the atoms as drawn (they follow a live refinement)
    const MK = {cis: '#ff4040', cisPro: '#3fd16b', twisted: '#ff9b3d', ramaOut: '#ff3b3b', ramaAllowed: '#ffd23f', rot: '#ff4fd8'};
    function validationMarkers() {
      const M = st.vmarks, on = st.vshow; if (!M || M.n_atoms !== view.n) return;
      const fr = fogRange(), at = a => project(view.X[3 * a], view.X[3 * a + 1], view.X[3 * a + 2]);
      const alpha = z => 1 - G.fogAt(fr, z);
      if (on.cis) for (const c of M.cis || []) {
        const P = c.atoms.map(at); if (P.some(p => !p)) continue;
        const a = alpha(P.reduce((s_, p) => s_ + p.z, 0) / 4); if (a < 0.08) continue;
        ctx.globalAlpha = 0.55 * a; ctx.fillStyle = c.twisted ? MK.twisted : c.pro ? MK.cisPro : MK.cis;
        ctx.beginPath(); P.forEach((p, k) => k ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.closePath(); ctx.fill();
        ctx.globalAlpha = a; ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = 1.5; ctx.stroke();
      }
      if (on.rama) for (const r of M.rama || []) {
        if (r.cls === 1 && !on.allowed) continue;
        const p = at(r.atom); if (!p) continue;
        const a = alpha(p.z); if (a < 0.08) continue;
        ctx.globalAlpha = a;
        if (r.cls === 0) { ctx.fillStyle = MK.ramaOut; ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, 2 * Math.PI); ctx.fill(); }
        else { ctx.strokeStyle = MK.ramaAllowed; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI); ctx.stroke(); }
      }
      if (on.rot) for (const r of M.rotamer || []) {
        let x = 0, y = 0, z = 0, k = 0;
        for (const a_ of r.atoms) { const p = at(a_); if (p) { x += p.x; y += p.y; z += p.z; k++; } }
        if (!k) continue;
        const a = alpha(z / k); if (a < 0.08) continue;
        ctx.globalAlpha = a; ctx.strokeStyle = MK.rot; ctx.fillStyle = MK.rot; ctx.lineWidth = 2.5; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.arc(x / k, y / k, 11, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(x / k, y / k, 2.5, 0, 2 * Math.PI); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    // the editor's overlays (modeledit.js, v.overlay): NCS ghosts (other copies' bonds put over this one, thin), dashed
    // distances between atoms (H-bonds, clashes, restraints: their length read from the atoms as drawn, so they follow a live
    // refinement), the crosshair at the rotation centre and a status line
    const CROSS_TICKS = [[3.0, 4, '3 H-bond'], [4.0, 4, '4 salt'], [5.0, 6, '5 Å']];   // A, half length px, label
    function overlays() {
      const O = st.ov; if (!O) return;
      const ap = view.T.apix || 1;
      for (const g of O.ghosts || []) {
        const P = g.xyz, pp = g.pairs, m = P.length / 3, sc = new Float32Array(2 * m), ok = new Uint8Array(m);
        for (let i = 0; i < m; i++) { const q = project(P[3 * i], P[3 * i + 1], P[3 * i + 2]); if (q) { sc[2 * i] = q.x; sc[2 * i + 1] = q.y; ok[i] = 1; } }
        ctx.strokeStyle = g.color || '#c9d1d9'; ctx.globalAlpha = g.alpha || 0.5; ctx.lineWidth = g.width || 1.4; ctx.setLineDash(g.dash || []); ctx.beginPath();
        for (let k = 0; k + 1 < pp.length; k += 2) { const a = pp[k], b = pp[k + 1]; if (!ok[a] || !ok[b]) continue; ctx.moveTo(sc[2 * a], sc[2 * a + 1]); ctx.lineTo(sc[2 * b], sc[2 * b + 1]); }
        ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      }
      ctx.font = '600 11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
      // the dashes, then their labels without overlaps (G.placeLabels: off the line along its normal; one that would cover
      // another is left out and shown while the pointer is on its line); O.labels false: no labels at all
      const lab = [];
      for (const d of O.dashes || []) {
        if (d.a >= view.n || d.b >= view.n) continue;
        const A = [view.X[3 * d.a], view.X[3 * d.a + 1], view.X[3 * d.a + 2]], B = [view.X[3 * d.b], view.X[3 * d.b + 1], view.X[3 * d.b + 2]];
        const p = project(...A), q = project(...B); if (!p || !q) continue;
        const len = Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]) * ap;
        const col = typeof d.color === 'function' ? d.color(len) : d.color || '#9be7ff';
        ctx.strokeStyle = col; ctx.lineWidth = d.width || 1.6; ctx.setLineDash(d.dash || [4, 3]);
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke(); ctx.setLineDash([]);
        if (d.label !== false && O.labels !== false) {
          const t = d.label || len.toFixed(2);
          lab.push({x0: p.x, y0: p.y, x1: q.x, y1: q.y, w: ctx.measureText(t).width + 6, h: 14, t, col, z: Math.min(p.z, q.z)});
        }
      }
      lab.sort((a, b) => a.z - b.z);                 // (the nearest lines keep their labels)
      const boxes = G.placeLabels(lab), hv = st.hoverXY;
      st.labelBoxes = [];
      boxes.forEach((b, k) => {
        const L = lab[k], near = !b.shown && hv && st.pointerIn && G.segDist(hv[0], hv[1], L.x0, L.y0, L.x1, L.y1) < 8;
        if ((!b.shown && !near) || vst.hideLabels) return;               // (labels hidden: Shift + V, volume.js setLabels)
        if (b.shown) st.labelBoxes.push({x: b.x, y: b.y, w: b.w, h: b.h});
        ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(b.x, b.y, b.w, b.h); ctx.fillStyle = L.col; ctx.fillText(L.t, b.x + 3, b.y + b.h / 2);
      });
      if (O.cross) {
        const c = view.api.centreVox(), p = c && project(c[0], c[1], c[2]);
        if (p) {
          // a ruler (Coot's crosshair): arms of 5 A on screen with ticks at an H-bond (3 A), a salt bridge (4 A) and a contact
          // (5 A, the arm's end); px per A from three axes' projections (sum of their squares = 2 s^2 for any rotation)
          const k = 1 / ap, l2 = [[k, 0, 0], [0, k, 0], [0, 0, k]].reduce((acc, u) => {
            const q = project(c[0] + u[0], c[1] + u[1], c[2] + u[2]); return q ? acc + (q.x - p.x) ** 2 + (q.y - p.y) ** 2 : acc; }, 0);
          const s = Math.sqrt(l2 / 2), arm = 5 * s;
          ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = 1.5; ctx.beginPath();
          if (!(arm > 16)) {                         // zoomed far out: the plain cross
            ctx.moveTo(p.x - 11, p.y); ctx.lineTo(p.x - 3, p.y); ctx.moveTo(p.x + 3, p.y); ctx.lineTo(p.x + 11, p.y);
            ctx.moveTo(p.x, p.y - 11); ctx.lineTo(p.x, p.y - 3); ctx.moveTo(p.x, p.y + 3); ctx.lineTo(p.x, p.y + 11); ctx.stroke();
          } else {
            const g = 3;
            for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(p.x + dx * g, p.y + dy * g); ctx.lineTo(p.x + dx * arm, p.y + dy * arm); }
            for (const [d, h] of CROSS_TICKS) {
              const r = d * s, t = h;
              for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
                ctx.moveTo(p.x + dx * r - dy * t, p.y + dy * r - dx * t); ctx.lineTo(p.x + dx * r + dy * t, p.y + dy * r + dx * t);
              }
            }
            ctx.stroke();
            if (s >= 12) {                           // the ticks named beside the lower arm (the residue's label sits up and right)
              ctx.font = '10px system-ui, sans-serif'; ctx.fillStyle = 'rgba(255,255,255,0.75)'; ctx.textBaseline = 'middle';
              for (const [d, h, name] of CROSS_TICKS) ctx.fillText(name, p.x + h + 4, p.y + d * s);
            }
          }
        }
      }
      if (O.status) {
        ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'; ctx.textBaseline = 'middle';
        const w = ctx.measureText(O.status).width + 12, y0 = isFinite(O.status_y) ? O.status_y : 8;     // (status_y: a page's own top bar over the view)
        ctx.fillStyle = 'rgba(0,0,0,0.62)'; ctx.fillRect(8, y0, w, 20); ctx.fillStyle = '#e8eef5'; ctx.fillText(O.status, 14, y0 + 10);
      }
    }
    // ------------------------------------------------------------------ picking: the residue id target, as drawn
    function pickAt(cx, cy) {
      const tg = st.lastTarget; if (!tg) return -1;
      const rc = mapCanvas.getBoundingClientRect();
      const x = Math.floor((cx - rc.left) / Math.max(rc.width, 1) * tg.w), y = tg.h - 1 - Math.floor((cy - rc.top) / Math.max(rc.height, 1) * tg.h);
      if (x < 0 || y < 0 || x >= tg.w || y >= tg.h) return -1;
      const px = new Uint8Array(4), keep = gl.getParameter(gl.FRAMEBUFFER_BINDING);
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo);
      gl.readBuffer(gl.COLOR_ATTACHMENT1);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, keep);
      if (!px[3]) return -1;
      const r = px[0] + 256 * px[1] + 65536 * px[2] - 1;
      return r >= 0 && r < view.nres ? r : -1;
    }
    // a click's residue: under a zone limit (pickLimit) the zone atom nearest the pointer, else -2 - refused (said only for a
    // click on the model: one on empty space does nothing anyway, unless always: a double / middle click's reset)
    const LIM_PX = 16;
    const clickPick = (cx, cy, e, always) => {
      if (!(st.lim && st.lim.n === view.n)) return pickAt(cx, cy);
      const a = view.api.atomNear(cx, cy, LIM_PX, st.lim.mask);
      if (a) return a.residue;
      const r = pickAt(cx, cy);
      if ((r >= 0 || always) && st.lim.refuse) st.lim.refuse(e, r);
      return -2;
    };
    let down = null, hoverT = 0, dragging = false;
    const onDown = e => { down = [e.clientX, e.clientY, performance.now()]; dragging = true; st.hover = -1; };
    const onUp = e => {
      dragging = false;
      if (!down) return;
      const [x0, y0, t0] = down; down = null;
      if (Math.hypot(e.clientX - x0, e.clientY - y0) > 4 || performance.now() - t0 > 600) return;
      // Ctrl / Cmd + click, or the Focus here tool: the focus of depth of field on the atom there (else the map's surface:
      // volume.js focusAt), no pick
      if (e.ctrlKey || e.metaKey || vst.focusPick) { viewer.focusAt(e.clientX, e.clientY); return; }
      const r = clickPick(e.clientX, e.clientY, e);
      if (r >= 0 && opts.onPick) opts.onPick(r, e);
    };
    const onMove = e => {
      if (dragging || st.dead) return;
      const now = performance.now();
      if (now - hoverT < 70) return;
      // (no hover pick while the tracer compiles in the background: its read would wait for the compile - volume.js
      // bgReady; a click still picks, and may wait)
      if (vst.rtBgUntil > now) return;
      hoverT = now;
      const r = pickAt(e.clientX, e.clientY), rc = mapCanvas.getBoundingClientRect();
      st.hoverXY = [e.clientX - rc.left, e.clientY - rc.top];
      st.pointerIn = true;
      if (r !== st.hover || r >= 0 || (st.ov && (st.ov.dashes || []).length)) { st.hover = r; if (opts.onHover) opts.onHover(r); labels(); }   // (dashes: a hidden label shows on its line)
    };
    const onLeave = () => { const was = st.pointerIn; st.pointerIn = false; if (st.hover >= 0 || was) { st.hover = -1; labels(); } };
    // double-click: on a residue, centre on it (opts.onCentre), on empty space the whole view (opts.onReset); caught on the
    // canvas's parent in the capture phase so volume.js's own double-click (its camera reset) does not run as well
    const onDbl = e => {
      const r = opts.onCentre ? clickPick(e.clientX, e.clientY, e, true) : st.lim ? -2 : -1;
      if (opts.onCentre || opts.onReset) { e.stopPropagation(); e.preventDefault(); }
      if (r >= 0) opts.onCentre(r, e); else if (r === -1 && opts.onReset) opts.onReset(e);   // (the event: a page tells a double-click from a middle click)
    };
    // middle click (no drag): centre on the residue under the pointer
    let mid = null;
    const onMidDown = e => { if (e.button === 1) { mid = [e.clientX, e.clientY]; e.preventDefault(); } };
    const onMidUp = e => {
      if (e.button !== 1 || !mid) return;
      const far = Math.hypot(e.clientX - mid[0], e.clientY - mid[1]) > 4; mid = null;
      if (far || !opts.onCentre) return;
      const r = clickPick(e.clientX, e.clientY, e); if (r >= 0) { e.preventDefault(); opts.onCentre(r, e); }
    };
    const dblHost = mapCanvas.parentElement || mapCanvas;
    // Coot's mouse (opts.coot, the model pages): wheel = the map's contour level (opts.onLevelWheel), Shift / Ctrl + wheel
    // zooms, right-drag down / up zooms in / out (Coot's direction), middle-drag moves (a middle click without a drag centres), left-drag turns (volume.js).
    // Caught on the canvas's parent in the capture phase, so volume.js's own wheel zoom and right / middle drags do not run.
    let cdrag = null, wacc = 0, cacc = 0, still = 0;
    const moving = () => { vst.moving = true; clearTimeout(still); still = setTimeout(() => { vst.moving = false; viewer.redraw(); }, 160); };
    // moving the view (middle-drag, a touchpad's two-finger scroll) moves the centre of rotation with it, as Coot does: the
    // view keeps turning about the middle of the screen and the crosshair stays there. (A screen offset - setPan - left the
    // rotation centre behind: after a move the view orbited a point off to the side.) dx, dy: CSS px, content follows.
    const moveCentre = (dx, dy) => {
      const cam = viewer.camera(); if (!cam) return;
      const k = 2 * cam.dist / (cam.focal || 1.8) / Math.max(mapCanvas.clientHeight, 1), r = cam.rot, a = dx * k, b = -dy * k;
      viewer.setCenter([0, 1, 2].map(i => cam.ctr[i] - a * r[i] - b * r[3 + i]));
      view.areaSoon();
    };
    const onCDown = e => {
      if (!opts.coot || e.target !== mapCanvas || (e.button !== 1 && e.button !== 2)) return;
      e.stopPropagation(); e.preventDefault();
      cdrag = {b: e.button, x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, id: e.pointerId, moved: false, t0: performance.now(), ctr0: vst.ctr.slice()};
      try { mapCanvas.setPointerCapture(e.pointerId); } catch (x) { /* a synthetic event */ }
    };
    const onCMove = e => {
      if (!cdrag || e.pointerId !== cdrag.id) return;
      e.stopPropagation(); e.preventDefault();
      const dx = e.clientX - cdrag.x, dy = e.clientY - cdrag.y;
      cdrag.x = e.clientX; cdrag.y = e.clientY;
      if (Math.hypot(e.clientX - cdrag.x0, e.clientY - cdrag.y0) > 4) cdrag.moved = true;
      if (!cdrag.moved) return;
      if (cdrag.b === 1 && !cdrag.panned) { cdrag.panned = true; pushSpot(); if (opts.onPan) opts.onPan(); }
      if (cdrag.b === 2) viewer.setDist(vst.dist * Math.exp(-dy * 0.006));             // down: nearer (zoom in), as Coot
      else moveCentre(dx, dy);
      moving();
    };
    const onCUp = e => {
      if (!cdrag || e.pointerId !== cdrag.id) return;
      e.stopPropagation(); e.preventDefault();
      const c = cdrag; cdrag = null;
      // a middle click centres on the residue under it (Coot); a wheel button rarely clicks without moving a few pixels, so a
      // short press that moved < 12 px is a click too, its small pan undone (it used to pan instead)
      const click = c.b === 1 && (!c.moved || (Math.hypot(e.clientX - c.x0, e.clientY - c.y0) < 12 && performance.now() - c.t0 < 400));
      if (click && opts.onCentre) {
        const r = clickPick(c.x0, c.y0, e);
        if (r >= 0) { if (c.moved) viewer.setCenter(c.ctr0); opts.onCentre(r); }
      }
    };
    // Touchpad mode (opts.touchpad() true; a laptop's touchpad has no middle or right drag): two-finger scroll moves,
    // pinch (the browsers' wheel + ctrlKey; Safari's gesture events) zooms, Alt + two-finger scroll is the map level, with a
    // slab on Shift + scroll moves it and Shift + pinch its thickness; one-finger drag turns, a tap chooses, a double tap
    // centres (as with the mouse).
    let tpPan = 0;
    const touchpadWheel = (e, d) => {
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1, pinch = e.ctrlKey && !e.metaKey;
      if (e.shiftKey && st.clip !== 'off' && opts.onClipWheel) {
        cacc += d;
        while (Math.abs(cacc) >= 50) { const s_ = cacc > 0 ? -1 : 1; cacc -= -s_ * 50; opts.onClipWheel(pinch ? 'thick' : 'depth', s_, e); }
        return;
      }
      if (pinch) { viewer.setDist(Math.min(6, vst.dist * Math.exp(d * 0.01))); moving(); return; }
      if (e.altKey && opts.onLevelWheel) {
        wacc += d;
        while (Math.abs(wacc) >= 50) { const s_ = wacc > 0 ? -1 : 1; wacc -= -s_ * 50; opts.onLevelWheel(s_, e); }
        return;
      }
      if (!tpPan) { pushSpot(); if (opts.onPan) opts.onPan(); }        // one gesture = one spot to go back to
      clearTimeout(tpPan); tpPan = setTimeout(() => { tpPan = 0; }, 300);
      moveCentre(-e.deltaX * unit, -e.deltaY * unit);              // the content follows the fingers
      moving();
    };
    let gest = null;                                  // Safari: a pinch is gesturestart / change / end (scale), not a wheel
    const onGesture = e => {
      if (!opts.coot || !(opts.touchpad && opts.touchpad())) return;
      e.preventDefault(); e.stopPropagation();
      if (e.type === 'gesturestart') gest = vst.dist;
      else if (e.type === 'gesturechange' && gest && e.scale > 0) { viewer.setDist(Math.min(6, gest / e.scale)); moving(); }
      else gest = null;
    };
    const onCWheel = e => {
      if (!opts.coot || e.target !== mapCanvas) return;
      e.stopPropagation(); e.preventDefault();
      const d = (e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
      if (opts.touchpad && opts.touchpad()) { touchpadWheel(e, d); return; }
      if ((e.ctrlKey || e.shiftKey || e.metaKey) && st.clip !== 'off' && opts.onClipWheel) {
        // a slab or section on: Shift + wheel moves it through the map, Ctrl + wheel its thickness (zoom: right-drag)
        cacc += d;
        while (Math.abs(cacc) >= 50) { const s_ = cacc > 0 ? -1 : 1; cacc -= -s_ * 50; opts.onClipWheel(e.shiftKey ? 'depth' : 'thick', s_, e); }
        return;
      }
      if (e.ctrlKey || e.shiftKey || e.metaKey || !opts.onLevelWheel) {
        viewer.setDist(Math.min(6, vst.dist * Math.exp(d * 0.001))); moving(); return;
      }
      wacc += d;                                     // a mouse notch is ~100 px; a touchpad sends many small ones
      while (Math.abs(wacc) >= 50) { const s_ = wacc > 0 ? -1 : 1; wacc -= -s_ * 50; opts.onLevelWheel(s_, e); }
    };
    const onCtx = e => { if (opts.coot && e.target === mapCanvas) e.preventDefault(); };
    dblHost.addEventListener('pointerdown', onCDown, true);
    dblHost.addEventListener('pointermove', onCMove, true);
    dblHost.addEventListener('pointerup', onCUp, true);
    dblHost.addEventListener('pointercancel', onCUp, true);
    dblHost.addEventListener('wheel', onCWheel, {capture: true, passive: false});
    for (const g of ['gesturestart', 'gesturechange', 'gestureend']) dblHost.addEventListener(g, onGesture, {capture: true, passive: false});
    dblHost.addEventListener('contextmenu', onCtx, true);
    dblHost.addEventListener('dblclick', onDbl, true);
    mapCanvas.addEventListener('pointerdown', onMidDown);
    mapCanvas.addEventListener('pointerup', onMidUp);
    mapCanvas.addEventListener('pointerdown', onDown);
    mapCanvas.addEventListener('pointerup', onUp);
    mapCanvas.addEventListener('pointermove', onMove);
    mapCanvas.addEventListener('pointerleave', onLeave);
    // ------------------------------------------------------------------ the camera
    const residueBox = r => {                       // a residue's centre (box units about the box's centre)
      const hd = viewer.head; if (!hd) return null;
      const c = residueAt(r); if (!c) return null;
      const {s, o} = G.voxToBox(hd);
      return [c[0] * s[0] + o[0], c[1] * s[1] + o[1], c[2] * s[2] + o[2]];
    };
    let fly = 0;
    // the spots the view left (a jump to a residue, a centring, a middle-drag): back() returns to the last one
    function pushSpot() {
      const s_ = {ctr: vst.ctr.slice(), dist: vst.dist, pan: vst.pan.slice(), r: st.camR ?? -1}, b = st.back[st.back.length - 1];
      if (b && Math.hypot(...b.ctr.map((v, k) => v - s_.ctr[k])) < 1e-4 && Math.hypot(b.pan[0] - s_.pan[0], b.pan[1] - s_.pan[1]) < 1e-4) return;
      st.back.push(s_); if (st.back.length > 50) st.back.shift();
      if (opts.onBack) opts.onBack(st.back.length);
    }
    function flyTo(ctr, dist, pan, animate, push = true) {
      cancelAnimationFrame(fly);
      const c0 = vst.ctr.slice(), d0 = vst.dist, p0 = vst.pan.slice();
      if (push && Math.hypot(...ctr.map((v, k) => v - c0[k])) + Math.hypot(pan[0] - p0[0], pan[1] - p0[1]) > 1e-3) pushSpot();
      st.camR = st.focused;                          // the residue this spot shows (back() chooses it again)
      viewer.setCenter(c0, 0.03);
      if (!animate || software) { viewer.setCenter(ctr, 0.03); viewer.setDist(dist); viewer.setPan(pan[0], pan[1]); return; }
      const t0 = performance.now(), T_ = 280;
      const tick = now => {
        if (st.dead) return;
        const u = Math.min(1, (now - t0) / T_), e = u * u * (3 - 2 * u);
        vst.moving = u < 1;
        viewer.setCenter(c0.map((v, k) => v + (ctr[k] - v) * e));
        viewer.setDist(d0 * Math.pow(dist / d0, e));
        viewer.setPan(p0[0] + (pan[0] - p0[0]) * e, p0[1] + (pan[1] - p0[1]) * e);
        if (u < 1) fly = requestAnimationFrame(tick);
      };
      fly = requestAnimationFrame(tick);
    }
    // a camera set by a command (view NAME, view camera): the flight in progress stopped, or its frames move it on
    function stopFly() { cancelAnimationFrame(fly); fly = 0; vst.moving = false; }
    function modelCentre() {
      const hd = viewer.head; if (!hd || !view.n) return null;
      const {s, o} = G.voxToBox(hd);
      const c = [0, 0, 0]; let k = 0, step = Math.max(1, Math.floor(view.n / 8000));
      for (let i = 0; i < view.n; i += step) { c[0] += view.X[3 * i] * s[0] + o[0]; c[1] += view.X[3 * i + 1] * s[1] + o[1]; c[2] += view.X[3 * i + 2] * s[2] + o[2]; k++; }
      const m = c.map(v => v / k); let rad = 0;
      for (let i = 0; i < view.n; i += step) rad = Math.max(rad, Math.hypot(view.X[3 * i] * s[0] + o[0] - m[0], view.X[3 * i + 1] * s[1] + o[1] - m[1], view.X[3 * i + 2] * s[2] + o[2] - m[2]));
      return {c: m, rad};
    }
    const setFog = () => { const m = modelCentre(); if (m) st.fogR = m.rad; };
    Object.assign(view, {host, cv, project, residueAt, labels, pickAt, onDown, onUp, onMove, onLeave, onDbl,
      onMidDown, onMidUp, dblHost, onCDown, onCMove, onCUp, onCWheel, onGesture, onCtx, residueBox, pushSpot, flyTo, stopFly,
      modelCentre,
      setFog});
    Object.defineProperties(view, {
      fly: {get: () => fly, set: v_ => { fly = v_; }},
    });
  }
  Object.assign(MP, {viewPick});
})();
