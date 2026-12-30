// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 7 of volume.js: a view's look, occupancy and pace (viewOcc(view), called by create()) - the
// look (setLook), the field's uniforms, the occupancy volume (made on the GPU or the CPU, its mips, the empty-space
// check), a motion's frames, the GPU timer, drawing in strips, the motion ladder's frames and the "reduced detail" note.
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {MOTION_SLOW_MS, MOTION_N, MOTION_UP, motionAdjust, motionStart, motionFirst, median, FS_MIX, STYLES, hexrgb} = VP;
  function viewOcc(view) {
    const {canvas, opts, gl, program, prog, progOcc, progOmip, bindAll, OCC_KEY, st, ray, rl, rtLoadNote, BG, bgQuiet} = view;
    // the look: a style, with the user's own map / background colours over it (st.over; '' = the style's). A map
    // colour given to the depth style is its near colour, the far one a darker shade of it
    st.over = {base: '', bg: ''};
    function setLook(s) {
      st.styleDef = s;
      const ob = st.over.base && /^#[0-9a-f]{6}$/i.test(st.over.base) ? st.over.base : '';
      const og = st.over.bg && /^#[0-9a-f]{6}$/i.test(st.over.bg) ? st.over.bg : '';
      const base = ob || s.base, bg = og || s.bg;
      const front = ob || s.front || s.base, back = ob ? hexrgb(ob).map(x => x * 0.3) : hexrgb(s.back || s.base);
      st.look = {base: hexrgb(base), bg: hexrgb(bg), spec: s.spec ?? 1, rim: s.rim || 0, colorBy: s.colorBy === 'depth' ? 1 : 0,
                 front: hexrgb(front), back, ocol: hexrgb(s.outlineColor || '#000000'), baseHex: base.toLowerCase(), bgHex: bg.toLowerCase()};
    }
    setLook(Object.assign({}, STYLES.default, opts.base ? {base: opts.base} : {}, opts.bg ? {bg: opts.bg} : {}));

    // the comparison's uniforms (FIELD), in either program; tile: draw only this map (side by side)
    function fieldUniforms(pr, tile = -1) {
      const m = st.multi, U = pr.U;
      gl.uniform1i(U('nmap'), m ? m.n : 0);
      gl.uniform1i(U('mv0'), 5); gl.uniform1i(U('mv1'), 6);
      if (!m) { gl.uniform1i(U('mmode'), 0); return; }
      const lv = Array.from({length: 8}, (_, i) => i < m.n ? m.lv[i] : 2), on = Array.from({length: 8}, (_, i) => i < m.n && (tile >= 0 ? i === tile : m.on[i]) ? 1 : 0);
      const hot = k => Array.from({length: 8}, (_, i) => i === k ? 1 : 0);
      const wa = hot(m.a), wb = hot(m.b);
      gl.uniform1i(U('mmode'), tile >= 0 ? 0 : {morph: 1, diff: 2, linear: 3}[m.mode] || 0);
      const L = m.lin || {w: [0, 0, 0, 0, 0, 0, 0, 0], c: 0, dw: [0, 0, 0, 0, 0, 0, 0, 0], dc: 0, color: 0};
      gl.uniform4fv(U('lw0'), L.w.slice(0, 4)); gl.uniform4fv(U('lw1'), L.w.slice(4, 8)); gl.uniform1f(U('lc'), L.c);
      if (pr === prog) {
        gl.uniform4fv(U('dw0'), L.dw.slice(0, 4)); gl.uniform4fv(U('dw1'), L.dw.slice(4, 8)); gl.uniform1f(U('dc'), L.dc);
        gl.uniform1i(U('lcol'), m.mode === 'linear' ? L.color : 0);
        gl.uniform3f(U('warmC'), 0.98, 0.45, 0.25); gl.uniform3f(U('coolC'), 0.25, 0.62, 1.0);
      }
      gl.uniform4fv(U('lv0'), lv.slice(0, 4)); gl.uniform4fv(U('lv1'), lv.slice(4));
      gl.uniform4fv(U('on0'), on.slice(0, 4)); gl.uniform4fv(U('on1'), on.slice(4));
      gl.uniform4fv(U('wa0'), wa.slice(0, 4)); gl.uniform4fv(U('wa1'), wa.slice(4));
      gl.uniform4fv(U('wb0'), wb.slice(0, 4)); gl.uniform4fv(U('wb1'), wb.slice(4));
      gl.uniform1f(U('mt'), m.t);
    }
    // what the occupancy was made for: the level (one map) or the comparison's state
    const occKey = () => st.multi ? JSON.stringify([st.multi.lv, st.multi.on, st.multi.mode, st.multi.a, st.multi.b, st.multi.t,
      st.multi.mode === 'linear' && st.multi.lin ? [st.multi.lin.w, st.multi.lin.c] : 0, tiled()]) : 'i' + st.iso;
    // side by side: each tile draws one map, so each tile's ambient occlusion and shadows come from an occupancy of that
    // map alone (st.texOt[k], remade only when map k's level changes: st.oKeyT[k]). One occupancy of every shown map
    // (the union) darkened a small map's tile by the bigger maps' density around it - almost black under Soft occlusion
    // (flat lighting was fine)
    const tiled = () => !!(st.multi && st.multi.tiles && st.multi.mode === 'all');
    function dropTileOcc() { for (const t of st.texOt) if (t) gl.deleteTexture(t); st.texOt = []; st.oKeyT = []; }
    // the comparison's field on the CPU (software renderers' occupancy): fieldv of FIELD
    function cpuInside(tile = -1) {
      const m = st.multi, g0 = st.mdata[0], g1 = st.mdata[1], n = g0.length / 4, out = new Uint8Array(n);
      const lv = m.lv.map(x => Math.round(x * 255)), on = m.on;
      if (tile >= 0) {                            // one map alone (a tile): at or above its own level
        const g = tile < 4 ? g0 : g1, c = tile % 4, l = Math.max(1, lv[tile]);
        for (let i = 0; i < n; i++) out[i] = g[4 * i + c] >= l ? 1 : 0;
        return out;
      }
      if (m.mode === 'linear') {                  // 0.5 + sum_c w_c q_c + c >= 0.5, q = byte / 255
        const L = m.lin || {w: [], c: -1}, w = Array.from({length: m.n}, (_, k) => (L.w[k] || 0) / 255);
        for (let i = 0; i < n; i++) {
          let v = L.c;
          for (let k = 0; k < m.n; k++) v += w[k] * (k < 4 ? g0 : g1)[4 * i + (k & 3)];
          out[i] = v >= 0 ? 1 : 0;
        }
        return out;
      }
      if (m.mode === 'morph') {
        const ga = m.a < 4 ? g0 : g1, ca = m.a % 4, gb = m.b < 4 ? g0 : g1, cb = m.b % 4, t = m.t, l = (1 - t) * lv[m.a] + t * lv[m.b];
        for (let i = 0; i < n; i++) out[i] = (1 - t) * ga[4 * i + ca] + t * gb[4 * i + cb] >= l ? 1 : 0;
        return out;
      }
      const shown = [];
      for (let k = 0; k < m.n; k++) if (on[k] && !(m.mode === 'diff' && k === 0)) shown.push([k < 4 ? g0 : g1, k % 4, Math.max(1, lv[k])]);
      for (let i = 0; i < n; i++) for (const [g, c, l] of shown) if (g[4 * i + c] >= l) { out[i] = 1; break; }
      return out;
    }
    // occupancy at the present level: the GPU pass (one draw per layer), or the same sums on the CPU (fallback)
    function makeOcc() {
      clearTimeout(st.oTimer);st.oTimer = 0;
      if (!st.head || st.dead) return;
      if (bgQuiet()) { st.oTimer = setTimeout(makeOcc, Math.max(0, st.rtBgUntil - performance.now()) + 10); return; }   // (its reads would wait for the compile: bgReady)
      const sh = st.head.shape, f = Math.max(...sh) >= 128 ? 2 : 1;
      const os = sh.map(n => Math.ceil(n / f));
      const t0 = performance.now();
      const storage = (filter) => {               // an RG8 3D texture with the occupancy's mip chain
        const t = gl.createTexture();
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, t);
        gl.texStorage3D(gl.TEXTURE_3D, st.oLevels, gl.RG8, os[2], os[1], os[0]);
        if (filter) {
          gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
          gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
        } else for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
        return t;
      };
      if (!st.texO || st.of !== f || String(st.oshape) !== String(os)) {
        if (st.texO) gl.deleteTexture(st.texO);
        dropTileOcc();
        st.oLevels = Math.floor(Math.log2(Math.max(...os))) + 1;
        st.texO = storage(true);
        st.of = f; st.oshape = os;
        if (st.texOs) gl.deleteTexture(st.texOs);       // occMips' scratch copy of the mip chain (same storage)
        st.texOs = storage(false);
      }
      if (tiled()) {                                  // side by side: one occupancy per shown map (see tiled)
        const m = st.multi;
        for (let k = 0; k < m.n; k++) {
          const key = JSON.stringify([m.lv[k]]);
          if (!m.on[k] || (st.texOt[k] && st.oKeyT[k] === key)) continue;
          if (!st.texOt[k]) st.texOt[k] = storage(true);
          fillOcc(st.texOt[k], k, sh, os, f); st.oKeyT[k] = key;
        }
      } else {
        if (st.texOt.length) dropTileOcc();
        fillOcc(st.texO, -1, sh, os, f);
      }
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, st.texO);
      const glErr = gl.getError();
      if (glErr && !st.noSkip) { st.noSkip = true; console.warn('3D view: the occupancy pass gave WebGL error ' + glErr + ': empty-space skipping is off for this view'); }
      st.oIso = st.iso; st.oKey = occKey();
      if (st.timeOcc) { gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); }
      st.oMs = performance.now() - t0;
      view.refresh();
    }
    // one occupancy texture at the present level: the GPU pass (one draw per layer), or the same sums on the CPU
    // (fallback); tile >= 0: of that map alone (side by side)
    function fillOcc(tex, tile, sh, os, f) {
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, tex);
      let ok = st.oPath === 'gpu';
      if (ok) {
        bindAll();
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, tex);
        gl.useProgram(progOcc);
        gl.uniform1i(progOcc.U('vol'), 0); gl.uniform1i(progOcc.U('f'), f); gl.uniform1f(progOcc.U('iso'), st.iso);
        fieldUniforms(progOcc, tile);
        gl.bindFramebuffer(gl.FRAMEBUFFER, st.fboOcc);
        gl.viewport(0, 0, os[2], os[1]);
        for (let z = 0; z < os[0]; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, 0, z);
          if (z === 0 && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { ok = false; break; }
          gl.uniform1i(progOcc.U('layer'), z);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (!ok) st.oPath = 'cpu';
      }
      if (!ok) {
        const [Z, Y, X] = sh, [oz, oy, ox] = os, src = st.multi ? cpuInside(tile) : st.data, cnt = new Uint8Array(oz * oy * ox);
        const thr = st.multi ? 1 : Math.ceil(st.iso * 255 - 1e-4);
        for (let z = 0; z < Z; z++) {
          const bz = (z / f | 0) * oy * ox;
          for (let y = 0; y < Y; y++) {
            const by = bz + (y / f | 0) * ox, row = (z * Y + y) * X;
            for (let x = 0; x < X; x++) if (src[row + x] >= thr) cnt[by + (x / f | 0)]++;
          }
        }
        const k = 255 / (f * f * f), rg = new Uint8Array(2 * cnt.length);   // edge blocks are counted as if full: a little emptier
        for (let i = 0; i < cnt.length; i++) { rg[2 * i] = Math.round(cnt[i] * k); rg[2 * i + 1] = cnt[i] ? 255 : 0; }
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, tex);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, ox, oy, oz, gl.RG, gl.UNSIGNED_BYTE, rg);
        if (st.oCpuMips) cpuMips(rg, os);
      }
      if (ok || !st.oCpuMips) occMips(os, tex);
    }
    // the occupancy's mip levels on the CPU (FS_OMIP's sums: mean in R, largest in G), for a driver whose passes into
    // the texture's layers leave them empty (checkSkip)
    function cpuMips(rg, os) {
      let src = rg, ns = os.slice();
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_BASE_LEVEL, 0); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAX_LEVEL, st.oLevels - 1);
      for (let L = 1; L < st.oLevels; L++) {
        const nd = ns.map(n => Math.max(1, n >> 1)), dst = new Uint8Array(2 * nd[0] * nd[1] * nd[2]);
        const span = a => { const lo = [], hi = []; for (let c = 0; c < nd[a]; c++) { const l = Math.min(2 * c, ns[a] - 1); lo.push(l); hi.push(c === nd[a] - 1 ? ns[a] : Math.min(l + 2, ns[a])); } return [lo, hi]; };
        const [zl, zh] = span(0), [yl, yh] = span(1), [xl, xh] = span(2);
        for (let z = 0; z < nd[0]; z++) for (let y = 0; y < nd[1]; y++) for (let x = 0; x < nd[2]; x++) {
          let sum = 0, mx = 0, k = 0;
          for (let a = zl[z]; a < zh[z]; a++) for (let b = yl[y]; b < yh[y]; b++) {
            let i = 2 * ((a * ns[1] + b) * ns[2] + xl[x]);
            for (let c = xl[x]; c < xh[x]; c++, i += 2) { sum += src[i]; if (src[i + 1] > mx) mx = src[i + 1]; k++; }
          }
          const o = 2 * ((z * nd[1] + y) * nd[2] + x);
          dst[o] = Math.round(sum / Math.max(k, 1)); dst[o + 1] = mx;
        }
        gl.texSubImage3D(gl.TEXTURE_3D, L, 0, 0, 0, nd[2], nd[1], nd[0], gl.RG, gl.UNSIGNED_BYTE, dst);
        src = dst; ns = nd;
      }
    }
    // Once per view, at the first frame that can be compared (one map, no frames; until then nothing is skipped - a
    // view opened in the ray-traced mode was not checked, and lost its map in the plain mode): the frame with empty-space skipping against the same frame
    // without it. A skip that hides half of what the plain pass draws is wrong (an occupancy texture the driver did
    // not fill): it is switched off for this view, which then draws every ray in full - slower, but the map is there.
    function checkSkip() {
      if (st.skipChecked || st.noSkip || st.multi || st.fr || !st.head || !st.texO || st.oIso < 0 || st.skipTry === st.oIso
          || st.scale || st.videoFrame || ray.exporting) return;
      st.skipChecked = true; st.skipTry = st.oIso;
      const g = st.graphics, moving = st.moving, pass = st.scenePass, onFrame = st.onFrame;
      st.graphics = {...g, raytrace: 'off'}; st.moving = false;        // (the plain renderer, whatever the view is set to)
      st.scenePass = null; st.onFrame = null;                          // (the map alone: a model's pixels are drawn either way)
      const count = () => {
        view.draw();
        const w = canvas.width, h = canvas.height, px = new Uint8Array(w * h * 4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
        let n = 0;
        for (let i = 0; i < px.length; i += 16) if (Math.abs(px[i] - px[0]) + Math.abs(px[i + 1] - px[1]) + Math.abs(px[i + 2] - px[2]) > 24) n++;
        return n;
      };
      const settle = st.settle;
      st.skipTest = true;
      let skipped = count(), gpu = null;
      st.noSkip = true;
      const plain = count();
      st.noSkip = false;
      const bad = () => plain > 16 && skipped < 0.5 * plain;
      if (bad() && !st.oCpuMips) {
        // the occupancy made by the GPU is wrong: made on the CPU instead (level 0 and its mip levels), which also
        // gives ambient occlusion and shadows their texture back; tried once
        gpu = skipped; st.oPath = 'cpu'; st.oCpuMips = true;
        makeOcc(); cancelAnimationFrame(st.raf); st.raf = 0;
        skipped = count();
        console.warn(`3D view: the occupancy made on this graphics driver hid the map (${gpu} of ${plain} sampled pixels drawn): it is made on the CPU for this view`);
      }
      st.noSkip = bad();
      st.skipTest = false; st.graphics = g; st.moving = moving; st.scenePass = pass; st.onFrame = onFrame;
      // the test frames drew the map alone into the scene target and marked it drawn at this revision: a settle frame
      // (draw(true)) after them kept that picture - a page's scene (modelview.js: the Studio, model pages) showed its
      // frame map as a solid surface in place of the model's chosen style (a cartoon) until the next change. The scene is
      // drawn again in full
      st.drawnRev = -1;
      if (plain <= 16) st.skipChecked = false;                        // nothing in view: asked again at another level
      st.settle = settle; st.skipCheck = {skipped, plain, off: st.noSkip, gpu, path: st.oPath};
      if (plain > 16 && !st.noSkip && !opts.occupancy) { try { localStorage.setItem(OCC_KEY, st.oPath === 'gpu' && !st.oCpuMips ? 'gpu' : 'cpu'); } catch (e) { /* no storage */ } }
      if (st.noSkip) console.warn(`3D view: empty-space skipping drew ${skipped} of ${plain} sampled pixels on this graphics driver: it is off for this view`);
    }
    // the mip levels of the occupancy (FS_OMIP), level by level, each read as the only level while the next is drawn
    function occMips(os, tex = st.texO) {
      const T = gl.TEXTURE_3D, n = st.oLevels;
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(T, tex);
      gl.useProgram(progOmip); gl.uniform1i(progOmip.U('src'), 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, st.fboOcc);
      for (let L = 0; L + 1 < n; L++) {
        gl.texParameteri(T, gl.TEXTURE_BASE_LEVEL, L); gl.texParameteri(T, gl.TEXTURE_MAX_LEVEL, L);
        const d = os.map(x => Math.max(1, x >> (L + 1)));
        gl.viewport(0, 0, d[2], d[1]);
        for (let z = 0; z < d[0]; z++) {
          // Level L + 1 is drawn into the scratch texture and copied from there: drawing into one level of a texture
          // while another level of it is sampled is allowed by WebGL 2, but a hardware driver (Firefox on Windows,
          // the map loaded and nothing was drawn, while software renderers drew it) left the levels
          // empty - and an empty coarse level makes the ray skip the whole map.
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, st.texOs, L + 1, z);
          gl.uniform1i(progOmip.U('layer'), z);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          gl.copyTexSubImage3D(T, L + 1, 0, 0, z, 0, 0, d[2], d[1]);       // (from the framebuffer: the scratch layer)
        }
      }
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, null, 0, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.texParameteri(T, gl.TEXTURE_BASE_LEVEL, 0); gl.texParameteri(T, gl.TEXTURE_MAX_LEVEL, n - 1);
    }
    const occLater = (ms = 140) => { clearTimeout(st.oTimer); st.oTimer = setTimeout(makeOcc, ms); };

    // a motion's frames (loadFrames): st.fr = {head, n, data (the payload's RGBA blocks), tex, a, b, t}
    function dropFrames() {
      if (!st.fr) return;
      clearTimeout(st.fr.sync); st.fr.tex.forEach(t => gl.deleteTexture(t)); st.fr = null;
    }
    // (1 - t) frame a + t frame b into st.data (the map's bytes on the CPU: pick, zone, histogram, CPU occupancy)
    function mixFrames() {
      const F = st.fr, out = st.data, da = F.data[F.a >> 2], ca = F.a & 3, db = F.data[F.b >> 2], cb = F.b & 3, t = F.t, s = 1 - t, n = out.length;
      if (F.a === F.b || t <= 0) for (let i = 0; i < n; i++) out[i] = da[4 * i + ca];
      else for (let i = 0; i < n; i++) out[i] = (s * da[4 * i + ca] + t * db[4 * i + cb] + 0.5) | 0;
      F.stale = false;
    }
    // the same into the map texture on the GPU: one draw per layer
    function bakeFrames() {
      const F = st.fr, sh = st.head.shape, P = view.progMix || (view.progMix = program(FS_MIX));
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, F.tex[F.a >> 2]);
      gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_3D, F.tex[F.b >> 2]);
      gl.useProgram(P);
      gl.uniform1i(P.U('fa'), 12); gl.uniform1i(P.U('fb'), 13);
      gl.uniform4fv(P.U('ca'), [0, 1, 2, 3].map(c => c === (F.a & 3) ? 1 : 0)); gl.uniform4fv(P.U('cb'), [0, 1, 2, 3].map(c => c === (F.b & 3) ? 1 : 0));
      gl.uniform1f(P.U('t'), F.a === F.b ? 0 : F.t);
      gl.bindFramebuffer(gl.FRAMEBUFFER, st.fboOcc);
      gl.viewport(0, 0, sh[2], sh[1]);
      for (let z = 0; z < sh[0]; z++) {
        gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, st.texV, 0, z);
        gl.uniform1i(P.U('layer'), z);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      F.stale = true;
    }

    // the motion ladder (MOTION_LEVELS, motionNext / motionStart): a frame of a drag measures the interval from the last
    // one; over 400 ms is a pause in the drag, not a slow frame (Chrome hands pointer moves over with the frame, so the
    // time a frame was asked for says nothing; the median of five takes a short pause); the drag's end (the first still
    // frame) sets the next drag's first level
    // EXT_disjoint_timer_query_webgl2 (not every browser): start() begins a TIME_ELAPSED query when none is open or
    // waiting, end() ends it; the result lands in st.stillMs when the GPU has it (polled on the next frames)
    const gpuTimer = (() => {
      const X = gl.getExtension('EXT_disjoint_timer_query_webgl2');
      let q = null, open = false, poll = 0;
      const read = () => {
        poll = 0;
        if (!q || open) return;
        if (st.dead) { gl.deleteQuery(q); q = null; return; }     // (disposed between the frame and its result)
        if (bgQuiet() || !gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) { poll = setTimeout(read, 50); return; }
        if (!gl.getParameter(X.GPU_DISJOINT_EXT)) st.stillMs = gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6;
        gl.deleteQuery(q); q = null;
      };
      return {
        start() {
          if (open) this.end();                  // (a frame that threw before its end)
          if (!X || q || gl.getQuery(X.TIME_ELAPSED_EXT, gl.CURRENT_QUERY)) return false;
          q = gl.createQuery(); gl.beginQuery(X.TIME_ELAPSED_EXT, q); open = true; return true;
        },
        end() { if (!open) return; gl.endQuery(X.TIME_ELAPSED_EXT); open = false; clearTimeout(poll); poll = setTimeout(read, 50); },
        dispose() { clearTimeout(poll); if (open) this.end(); clearTimeout(poll); if (q) gl.deleteQuery(q); q = null; },
      };
    })();
    // paced: a frame of a drag (its interval from the last one counts); a frame of a stream (busy()) is paced by the
    // stream, so only its finish time (frameDone) counts
    // a full-screen pass on a low-end GPU: in strips, each flushed and fenced, sized by the measured time of the strips
    // before (key: the kind of pass - the scene, the path tracer's samples - each its own ms per pixel): about 50 ms a
    // strip, at most 128 k pixels before the first measurement, at least 16 rows; a strip over 100 ms halves the next
    // ones at once. One draw elsewhere. (Fixed 128-row strips had no feedback - an Ultra still on an Intel name
    // was 5657 x 128 px strips at 900 steps and 24 cones.)
    const stripCost = {};                           // key -> ms per pixel (measured)
    st.stripCost = stripCost;                       // (tests read it)
    const stripFences = [];
    function stripRows(w, key) {
      const c = stripCost[key];
      const px = Math.min(1048576, c ? 50 / c : 32 * Math.max(1, w));   // (unmeasured: 32 rows; never over ~1 M pixels)
      return Math.max(16, Math.min(4096, Math.floor(px / Math.max(1, w))));
    }
    function learnStrip(key, ms, px) {
      const per = ms / Math.max(1, px), c = stripCost[key];
      stripCost[key] = ms > 100 ? Math.max(per, 2 * (c || per)) : c ? 0.7 * c + 0.3 * per : per;
      st.stripLog = (st.stripLog || []).concat([[key, Math.round(ms), px]]).slice(-64);
    }
    // A capture (a snapshot, still(), saved image, video frame, export) and a pass not measured yet: each strip waits for
    // the GPU and is timed before the next is sized - all strips of a capture were submitted at once and timed too late to
    // shrink the rest (eight 150-ms strips in a first 1024^2 frame). The wait is a 1-pixel read of the strip
    // (gpuWait): gl.finish() returned at once in Edge (ANGLE D3D11, Intel Arc 140V: every strip "0 ms"). Elsewhere: fenced
    // and timed later
    function gpuWait(px, py) {
      try {
        const f = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_FORMAT), t = gl.getParameter(gl.IMPLEMENTATION_COLOR_READ_TYPE);
        const buf = t === gl.FLOAT ? new Float32Array(4) : t === gl.HALF_FLOAT ? new Uint16Array(4) : t === gl.UNSIGNED_INT ? new Uint32Array(4)
          : t === gl.INT ? new Int32Array(4) : new Uint8Array(4);
        gl.readPixels(px, py, 1, 1, f, t, buf);
      } catch (e) { gl.finish(); }
    }
    function drawStrips(x, y, w, h, key = 'scene') {
      if (!st.strips) { gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); return; }
      const capture = !st.lowEnd;
      if (capture) key += ':full';                  // (a full-quality frame - a snapshot, an export - costs its own per pixel)
      // (an interactive ray sample is never waited for, measured or not: fenced 32-row strips until its cost is known -
      // a wait for the queue before its first strip held the page 0.5 - 4 s on SwiftShader as the path tracer started)
      const timed = capture || (!stripCost[key] && key !== 'ray' && !bgQuiet());   // (bgQuiet: a wait would be the tracer's compile)
      const sc = gl.isEnabled(gl.SCISSOR_TEST);
      gl.enable(gl.SCISSOR_TEST);
      if (timed) gpuWait(x, y);                     // (what was queued before is not this pass's time)
      for (let r = 0; r < h;) {
        const n = Math.min(stripRows(w, key), h - r);
        gl.scissor(x, y + r, w, n);
        const t = performance.now();
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        if (timed) { gpuWait(x, y + r); learnStrip(key, performance.now() - t, w * n); }
        else {
          gl.flush();
          const f = typeof gl.fenceSync === 'function' ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
          if (f) stripFences.push({f, px: w * n, key, t});
        }
        r += n;
      }
      if (!sc) gl.disable(gl.SCISSOR_TEST);
      if (stripFences.length && !view.fencePoll) view.fencePoll = setTimeout(pollFences, 4);
    }
    // a fenced strip's time: from when the one before it finished (or it was submitted, if later) until its own fence -
    // several found finished in one poll share that interval only when they are of one pass (by pixels); strips of
    // different passes found together are not learned from (their costs differ: a composite at 150 ms and a scene at
    // 8 ms had read as equal), except that a share over 100 ms doubles each one's cost
    let stripDone = 0;
    function pollStrips() {
      const batch = [];
      while (stripFences.length) {
        const x = stripFences[0], r = gl.clientWaitSync(x.f, x.polled ? 0 : gl.SYNC_FLUSH_COMMANDS_BIT, 0); x.polled = true;
        if (r !== gl.ALREADY_SIGNALED && r !== gl.CONDITION_SATISFIED) break;
        stripFences.shift(); gl.deleteSync(x.f); batch.push(x);
      }
      if (!batch.length) return;
      const now = performance.now(), total = now - Math.max(stripDone, batch[0].t), px = batch.reduce((a, x) => a + x.px, 0);
      stripDone = now;
      if (batch.every(x => x.key === batch[0].key)) { for (const x of batch) learnStrip(x.key, total * x.px / Math.max(1, px), x.px); return; }
      if (total / batch.length > 100) for (const k of new Set(batch.map(x => x.key))) if (stripCost[k]) stripCost[k] *= 2;
    }
    function motionFrame(t0, paced) {
      // (a drag that goes on within 400 ms of its last frame is the same drag: a frame slower than the 160 ms still
      // timer ended the drag at every frame, so the slowest views never stepped down)
      if (!st.mDrag) {
        st.mDrag = true;
        if (t0 - st.mLast > 400) { st.mLevel = motionFirst(st.mStart, Math.max(st.stillMs, st.stillLate), view.MOTION); st.mIv = []; st.mLat = []; st.mLast = 0; }
      }
      const iv = t0 - st.mLast;
      // (an interval counts only when the frames came back to back - this one was asked for while the one before still
      // waited to be drawn, or the GPU had not finished the one before (its fence) - so their pace is the renderer's.
      // Sparse input - a pointer move every 60 ms on a fast GPU - is not a slow frame: it walked the ladder down to half
      // the pixels)
      const counted = paced && (st.backlog || fences.length > 0) && st.mLast && iv < 400;
      if (counted) { st.mIv.push(iv); if (st.mIv.length > 7) st.mIv.shift(); wholeSample(iv); }
      st.mLast = t0;
      if (counted && st.mIv.length >= MOTION_N) motionStep(st.mIv.map(ms => ({ms, p: false})));
    }
    // samples {ms, p}: the last MOTION_N decide a step down (their median); a step up needs the last MOTION_UP frames
    // that were whole frames (st.mFull; p: a page kept most pixels of the frame before - modelview's kept pixels - so
    // its time says nothing about a whole frame's: a stream that rose on them fell again at once, every level change a
    // whole frame), all fast. A reduced stream draws a whole frame about every 0.5 s (st.wantFull) for this
    function wholeSample(ms) { st.mFull.push(ms); if (st.mFull.length > MOTION_UP) st.mFull.shift(); }
    function motionStep(samples) {
      const last = samples.slice(-MOTION_N).map(x => x.ms);
      st.mMs = median(last);
      const fast = st.mFull.length >= MOTION_UP ? Math.max(...st.mFull) : Infinity;
      const next = motionAdjust(st.mLevel, st.mMs, fast, view.MOTION);
      if (next !== st.mLevel) { st.mLevel = next; st.mIv = []; st.mLat = []; st.mFull = []; }
    }
    function motionEnd() {
      st.mDrag = false;                            // (st.mLevel is kept: motionFrame goes on with it if the drag resumes)
      const ms = Math.max(st.mIv.length >= MOTION_N ? median(st.mIv) : 0, st.mLat.length >= 2 ? median(st.mLat.map(x => x.ms)) : 0);
      st.mStart = motionStart(st.mLevel, ms, view.MOTION);
    }
    // when each frame finished on the GPU (a fence, polled every few ms; any WebGL2): ms from the frame's start. A
    // moving / streaming frame's time feeds the ladder (motionStep, MOTION_N of them at the level they were drawn at),
    // a still frame's is st.stillLate (motionFirst), every frame's st.lastMs (the path tracer waits after a slow one)
    const fences = [];
    view.fencePoll = 0;
    function frameDone(t0, kind, level) {
      const probe = !!st.wantFull; st.wantFull = false;
      const f = fences.length > 16 || typeof gl.fenceSync !== 'function' || bgQuiet() ? null : gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!f) { if (probe) { st.probeOut = false; st.probeDone = performance.now(); } return; }
      gl.flush();
      fences.push({f, t0, kind, level, p: !!st.partialFrame, b: !!st.lowEnd, probe});   // (p: kept pixels; b: a bounded low-end frame)
      if (!view.fencePoll) view.fencePoll = setTimeout(pollFences, 4);
    }
    function pollFences() {
      view.fencePoll = 0;
      if (st.dead || st.lost) { for (const x of fences.splice(0).concat(stripFences.splice(0))) gl.deleteSync(x.f); return; }
      if (bgQuiet()) { view.fencePoll = setTimeout(pollFences, 50); return; }   // (a poll would wait for the tracer's compile)
      pollStrips();
      // (clientWaitSync with no wait, flushing on its first poll: Firefox does not promise that a fence polled with
      // getSyncParameter ever signals - "called 100 times without SYNC_FLUSH_COMMANDS_BIT")
      const done = x => { const r = gl.clientWaitSync(x.f, x.polled ? 0 : gl.SYNC_FLUSH_COMMANDS_BIT, 0); x.polled = true; return r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED; };
      while (fences.length && done(fences[0])) {
        const x = fences.shift(), ms = performance.now() - x.t0;
        gl.deleteSync(x.f);
        st.lastMs = ms;
        if (x.probe) { st.probeOut = false; st.probeDone = performance.now(); st.probeCost = ms; }
        if (x.kind === 'still') {
          st.stillLate = ms;
          // a fast full-quality still frame: the next drag starts at full quality (a slow time earlier does not keep
          // every later drag coarse; motionFirst still reads this frame's time)
          if (!x.p && Math.max(st.stillMs, ms) < MOTION_SLOW_MS[0] / 2) st.mStart = 0;
          // two still frames of solid / transparent over 200 ms (the GPU timer's time when there is one): a slow GPU now;
          // three bounded still frames under 25 ms (a whole frame then ~4 x that): not any more (contention ended)
          const t = st.stillMs || ms;
          if (!x.p) {
            const slow = t > 200 && st.surfaceNow() !== 'mesh';
            st.slowStills = slow ? (st.slowStills || 0) + 1 : 0;
            if (st.slowStills >= 2 && !st.lowEndSlow) { st.lowEndSlow = true; st.fastStills = 0; view.refresh(); }
            if (st.lowEndSlow && !st.lowEndHw && x.b) {
              st.fastStills = t < 25 ? (st.fastStills || 0) + 1 : 0;
              if (st.fastStills >= 3) { st.lowEndSlow = false; st.slowStills = 0; view.refresh(); }
            }
          }
        }
        else if (x.kind === 'act' && st.mDrag && x.level === st.mLevel) {
          st.mLat.push({ms, p: x.p}); if (st.mLat.length > 7) st.mLat.shift();
          if (!x.p) wholeSample(ms);
          if (st.mLat.length >= MOTION_N) motionStep(st.mLat);
        }
      }
      if (fences.length || stripFences.length) view.fencePoll = setTimeout(pollFences, 4);
    }
    // a small note over the view while it draws with less detail than when still (levels >= 1)
    view.reducedEl = null;
    // the canvas's note: 'Reduced detail while moving'. 'Preparing the ray tracer…' (the tracer's programs compile and
    // warm; the regular picture meanwhile) is the loading note over the view instead (rtLoadNote)
    function reducedNote(on, text = 'Reduced detail while moving') {
      const prep = on && /^Preparing/.test(text);
      if (prep) { if (rl.phase !== 'loading') rtLoadNote('loading'); on = false; }
      else if (rl.phase === 'loading' && !BG.queued) rtLoadNote('');
      if (!on && !view.reducedEl) return;
      if (!view.reducedEl) {
        if (opts.quiet || !canvas.parentElement || typeof document === 'undefined') return;
        view.reducedEl = document.createElement('div');
        view.reducedEl.className = 'v3-reduced'; view.reducedEl.setAttribute('aria-hidden', 'true');
        view.reducedEl.textContent = 'Reduced detail while moving';
        view.reducedEl.style.cssText = 'position:absolute;z-index:6;pointer-events:none;padding:2px 8px;border-radius:9px;font:11px/1.5 system-ui,sans-serif;'
          + 'background:rgba(0,0,0,0.55);color:#e8eef5;opacity:0.85;display:none';
        canvas.parentElement.appendChild(view.reducedEl);
      }
      if (on) {                                      // the canvas's bottom right (a page may move it: .v3-reduced)
        const par = view.reducedEl.offsetParent || canvas.parentElement;
        view.reducedEl.style.right = Math.max(0, (par.clientWidth || 0) - canvas.offsetLeft - canvas.offsetWidth + 10) + 'px';
        view.reducedEl.style.bottom = Math.max(0, (par.clientHeight || 0) - canvas.offsetTop - canvas.offsetHeight + 10) + 'px';
      }
      if (on && view.reducedEl.textContent !== text) view.reducedEl.textContent = text;
      view.reducedEl.style.display = on ? '' : 'none';
    }
    Object.assign(view, {setLook, fieldUniforms, occKey, dropTileOcc, makeOcc, checkSkip, occLater, dropFrames,
      mixFrames, bakeFrames, gpuTimer, stripFences, drawStrips, motionFrame, motionEnd, fences, frameDone, pollFences,
      reducedNote});
  }
  Object.assign(VP, {viewOcc});
})();
