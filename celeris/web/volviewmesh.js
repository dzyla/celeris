// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 8 of volume.js: a view's mesh lines and lens (viewMesh(view), called by create()) - the
// loading ring's style, the map's own mesh lines and their layer, the surface's depth, the focus, the labels and
// the supersampled picture's size and downsampling.
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {GRAPHICS_RANGES, graphicsSettings, lensOf, FS_SURFZ, meshBudget, glError, uploadSegments, meshLinesOf,
    meshStyleFor, meshSettle, meshFor, meshKeep, mat3FromQuat, ROT9} = VP;
  function viewMesh(view) {
    const {canvas, gl, program, texMax, progLine, MLN, buf, dummyR, dummy2, software, st, ray, drawStrips} = view;
    // the loading note's spinning ring (the page's theme colours)
    function spinStyle() {
      if (typeof document === 'undefined' || document.getElementById('v3-spin-style')) return;
      const s = document.createElement('style'); s.id = 'v3-spin-style';
      s.textContent = '@keyframes v3spin{to{transform:rotate(360deg)}}.v3-spin{display:inline-block;width:10px;height:10px;margin-right:7px;'
        + 'vertical-align:-1px;border:2px solid var(--axis,#3A404C);border-top-color:var(--data,#3CCFE0);border-radius:50%;animation:v3spin .8s linear infinite}';
      document.head.appendChild(s);
    }
    // the shown map drawn as a mesh by its lines (VS_MLINE): one map, no cut, no local-resolution colours, no mask
    // shell, no frames (those keep the ray-marched mesh), mapmesh.js loaded. A page's own scene (modelview.js) lays its
    // lines through st.lineTex instead
    function meshOwn() {
      if (!(st.mesh && !st.scenePass && !st.multi && !st.cut && !(st.useCol && st.texC) && !(st.useMask && st.texM) && !st.fr
        && st.data && st.head && typeof window !== 'undefined' && window.CelerisMapMesh)) return false;
      // the threshold being dragged (st.levelLive, the page's slider): the ray-marched mesh meanwhile, the lines made
      // once it rests (meshSettle; 100-160 ms a 256^3 map on the main thread held a drag near 7-9 frames a second)
      const wait = MLN.data === st.data && MLN.iso !== st.iso ? meshSettle(st.levelLive || 0, performance.now()) : 0;
      if (wait > 0) {
        clearTimeout(MLN.settle); MLN.settle = setTimeout(() => { if (!st.dead) view.redraw(); }, wait + 10);
        return false;
      }
      meshExtract();
      return MLN.ok;                                 // (over the budget: the ray-marched mesh)
    }
    // the lines for the shown data and level, made once (MLN.ok false: none - over the budget)
    // (made, uploaded and checked once per data, level and grid - a failure too: MLN.ok false, the ray-marched mesh, not
    // tried again until those change; a failed upload leaves no partial buffer)
    // (in the page's mesh style - meshStyleFor; lines made under another setting or style: made again)
    function meshExtract() {
      const cap = meshBudget(!!st.strips);                 // (a low-end GPU: the lower budget)
      const shape = st.head.shape, a = meshStyleFor(shape), sty = a.style;
      const k = meshFor(MLN, st.data, st.iso, shape, sty, a.setting) ? meshKeep(MLN, cap) : 'again';
      if (k === 'same') return;
      if (k === 'over') {                                  // (made lines over the lower budget: released)
        uploadSegments(gl, MLN.seg, null, 0); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        Object.assign(MLN, {ok: false, over: true, n: 0, cap, drawn: ''}); return;
      }
      const why = {}, r = meshLinesOf(st.data, shape, st.iso, cap, why, sty);
      MLN.data = st.data; MLN.iso = st.iso; MLN.shape = String(shape); MLN.cap = cap; MLN.over = !!why.over; MLN.drawn = ''; MLN.sty = sty; MLN.set = a.setting;
      MLN.made = (MLN.made || 0) + 1;
      MLN.ok = !!r && uploadSegments(gl, MLN.seg, r.seg, r.n); MLN.n = MLN.ok ? r.n : 0; MLN.ms = r ? r.ms : 0; MLN.box = r ? {vs: r.vs, vo: r.vo} : null;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    }
    // the line layer's target (colour, depth code, depth) at the picture's size, checked complete; a failure is kept for
    // that size (the ray-marched mesh draws: meshNow false), what was made is released
    function meshTarget(w, h) {
      if (MLN.tex && MLN.w === w && MLN.h === h) return true;
      const key = w + 'x' + h;
      if (MLN.fbFail === key) return false;
      for (const t of [MLN.tex, MLN.ztex]) if (t) gl.deleteTexture(t);
      if (MLN.depth) gl.deleteRenderbuffer(MLN.depth);
      MLN.tex = MLN.ztex = MLN.depth = null; MLN.w = MLN.h = 0;
      glError(gl);
      const tx = fmt => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST); return t; };
      const tex = tx(gl.RGBA8), ztex = tx(gl.RGBA8), depth = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, MLN.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, ztex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE && glError(gl) === gl.NO_ERROR;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!ok) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, MLN.fbo);
        for (const a of [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]) gl.framebufferTexture2D(gl.FRAMEBUFFER, a, gl.TEXTURE_2D, null, 0);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.deleteTexture(tex); gl.deleteTexture(ztex); gl.deleteRenderbuffer(depth); glError(gl);
        MLN.fbFail = key; return false;
      }
      Object.assign(MLN, {tex, ztex, depth, w, h, drawn: '', fbFail: ''});
      return true;
    }
    // the map's nearest surface per pixel as a view depth (FS_SURFZ) for the mesh's front layer: a float target of the
    // picture's size (null without float targets: then every layer is drawn). setup(program, U): a page's own field
    // settings (modelview.js: its zone, its map radius' sphere); the target and viewport are the caller's to restore
    const SZ = {prog: null, fbo: null, tex: null, w: 0, h: 0, bad: false};
    function dropSZ() {                             // (failure, dispose: every part made)
      if (SZ.tex) gl.deleteTexture(SZ.tex); if (SZ.fbo) gl.deleteFramebuffer(SZ.fbo); if (SZ.prog) gl.deleteProgram(SZ.prog);
      SZ.tex = SZ.fbo = SZ.prog = null; SZ.w = SZ.h = 0;
    }
    function surfaceDepth(w, h, setup = null) {
      if (SZ.bad || !ray.floatTargets || !st.head || !st.texV) return null;
      if (!SZ.prog) { try { SZ.prog = program(FS_SURFZ); SZ.fbo = gl.createFramebuffer(); } catch (e) { console.warn(e); dropSZ(); SZ.bad = true; return null; } }
      if (!SZ.tex || SZ.w !== w || SZ.h !== h) {
        if (SZ.tex) gl.deleteTexture(SZ.tex);
        glError(gl);
        SZ.tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, SZ.tex);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, w, h);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST);
        gl.bindFramebuffer(gl.FRAMEBUFFER, SZ.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, SZ.tex, 0);
        const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE && glError(gl) === gl.NO_ERROR;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (!ok) { dropSZ(); SZ.bad = true; return null; }
        SZ.w = w; SZ.h = h;
      }
      const pr = SZ.prog, U = pr.U, sh = st.head.shape, m = Math.max(...sh), lens = lensOf(st.graphics);
      gl.bindFramebuffer(gl.FRAMEBUFFER, SZ.fbo); gl.viewport(0, 0, w, h);
      gl.useProgram(pr); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV); gl.uniform1i(U('vol'), 0);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, dummyR); gl.uniform1i(U('zw'), 11);
      gl.uniform1i(U('useZone'), false); gl.uniform1f(U('zero'), 0); gl.uniform4f(U('msph'), 0, 0, 0, 0);
      gl.uniformMatrix3fv(U('rot'), false, mat3FromQuat(st.q, ROT9)); gl.uniform3f(U('ctr'), ...st.ctr); gl.uniform2f(U('pan'), st.pan[0], st.pan[1]);
      gl.uniform1f(U('dist'), st.dist * lens.k); gl.uniform1f(U('focal'), lens.focal); gl.uniform1f(U('aspect'), w / h);
      // (its march as the ray march's: 1.5 / 2 x the step on the motion ladder's levels and on a low-end GPU)
      const coarse = Math.max(st.lowEnd ? 2 : 1, [1, 1.5, 2, 2][st.motionLevel || 0]);
      gl.uniform3f(U('ext'), sh[2] / m, sh[1] / m, sh[0] / m); gl.uniform1f(U('iso'), st.iso); gl.uniform1f(U('steps'), Math.min(1800, 6 * m) / coarse);
      gl.uniform2f(U('dbounds'), Math.max(0.002, st.dist * lens.k - 6), 1e9);    // (the line pass's near plane: meshLayer NEAR)
      if (setup) setup(pr, U);
      // (a low-end GPU: in the measured strips, captures timed one by one - one whole-picture draw of a 257^3 march
      // was 2790 x 1988 at the ladder's lowest level and 5657 x 3975 for an export)
      gl.bindBuffer(gl.ARRAY_BUFFER, buf); drawStrips(0, 0, w, h, 'surfz');
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return SZ.tex;
    }
    function meshLayer(w, h) {
      meshExtract();
      const lens = lensOf(st.graphics);
      // the same view, level and colours: the layer as drawn (a path-traced view redraws every sample; the lines do not change)
      const key = JSON.stringify([w, h, st.q, st.dist, st.pan, st.ctr, MLN.made, lens, st.look.base, st.look.bg, st.bgOut, canvas.clientWidth, st.graphics.meshLayers]);
      if (MLN.drawn === key) return MLN.tex;
      // the front layer only: the map's nearest surface first (its own target), then the lines tested against it
      const zs = st.graphics.meshLayers === 'front' && MLN.n ? surfaceDepth(w, h) : null;
      gl.bindFramebuffer(gl.FRAMEBUFFER, MLN.fbo); gl.viewport(0, 0, w, h);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [1, 1, 1, 1]); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
      MLN.drawn = key;
      if (MLN.n) {
        const E = st.dist * lens.k, NEAR = Math.max(0.002, E - 6), FAR = 40 + E, U = progLine.U;
        const px = w / Math.max(canvas.clientWidth, 1), R = 0.5 * (st.head.extent || 0.8), lk = st.look;
        gl.useProgram(progLine);
        gl.uniformMatrix3fv(U('rot'), false, mat3FromQuat(st.q, ROT9)); gl.uniform3f(U('ctr'), ...st.ctr); gl.uniform2f(U('pan'), st.pan[0], st.pan[1]);
        gl.uniform1f(U('dist'), E); gl.uniform1f(U('focal'), lens.focal); gl.uniform1f(U('aspect'), w / h); gl.uniform2f(U('vpx'), w, h);
        gl.uniform1f(U('hw'), 0.7 * px + 0.5); gl.uniform1f(U('zA'), -(FAR + NEAR) / (FAR - NEAR)); gl.uniform1f(U('zB'), -2 * FAR * NEAR / (FAR - NEAR));
        gl.uniform1f(U('zn'), NEAR); gl.uniform3f(U('vs'), ...MLN.box.vs); gl.uniform3f(U('vo'), ...MLN.box.vo); gl.uniform1f(U('eyeE'), E);
        gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, zs || dummy2); gl.uniform1i(U('surfZ'), 14);
        gl.uniform1i(U('meshFront'), !!zs); gl.uniform1f(U('zbias'), 1.5 / Math.max(...st.head.shape));   // (a voxel and a half)
        // the ray-marched mesh's colour (the map colour turned bluer), its display gamma
        gl.uniform3f(U('col'), ...lk.base.map((c, i) => Math.pow(c + ([0.30, 0.56, 1.0][i] - c) * 0.6, 1 / 1.1)));
        gl.uniform2f(U('dspan'), E - R, 2 * R); gl.uniform3f(U('bg'), ...(st.bgOut === 'white' ? [1, 1, 1] : lk.bg));
        // LEQUAL: a soft edge (depth 1) still lands where no line is (LESS against the cleared 1 lost every feather - a
        // line ~1 px wide sampled between pixels, at a reduced resolution, vanished)
        gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
        gl.bindVertexArray(MLN.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, MLN.n); gl.bindVertexArray(null);
        gl.disable(gl.DEPTH_TEST); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return MLN.tex;
    }
    // ------------------------------------------------------------------ the focus of depth of field
    // The focus point: one picked (focusAt: Ctrl / Cmd + click, or the Focus here tool), else the centre of rotation - the
    // residue a model page centred (go to, a click, Focus), so the focus follows a re-centring (setCenter drops a picked
    // point). focusA (A) and focus (box units, older looks) move the focus plane from it along the view; the sharp depth
    // around it focusRangeA (A; 0: focusRange in box units, older looks). Returns the plane as the screen pass's depth code
    // offset y (view depth - the eye's distance, box units) and the sharp depth z; the path tracer's focus distance is
    // the eye's distance + y. Before: a plane at the slider's box units from the centre, almost impossible
    // to centre with the sliders.
    const boxAOf = hd => (hd.apix_file || hd.apix || 1) * Math.max(...(hd.crop_size || (hd.crop ? [hd.crop, hd.crop, hd.crop] : hd.shape)));
    // a look from before the focus in A with its own focus offset in box units: moved into focusA (A, what the panel
    // shows and can take back) once the box is known - before, it stayed added unseen (a 400 A box's focus 0.4: 110 A
    // beyond the slider's reach)
    function migrateFocus() {
      const g = st.graphics; if (!st.head || !g.focus) return;
      const A = boxAOf(st.head), r = GRAPHICS_RANGES.focusA;
      st.graphics = graphicsSettings({focus: 0, focusA: Math.max(r[0], Math.min(r[1], (g.focusA || 0) + g.focus * A))}, g);
      for (const fn of st.graphicsFns) fn({...st.graphics});
    }
    function focusLens(g) {
      const hd = st.head, ka = hd ? 1 / boxAOf(hd) : 0, P = st.focusPt || st.ctr, R = mat3FromQuat(st.q);
      const cz = R[6] * (P[0] - st.ctr[0]) + R[7] * (P[1] - st.ctr[1]) + R[8] * (P[2] - st.ctr[2]);
      // the blur grows to its full size over twice the sharp depth (at least 4 A) beyond it; an older look (sharp depth in
      // box units) over 0.35 box units, as before - on a 400 A box that was 140 A, so the blur hardly varied over a residue
      const A = g.focusRangeA > 0;
      return {y: -cz + g.focus + (g.focusA || 0) * ka, z: A ? g.focusRangeA * ka : g.focusRange, ramp: A ? Math.max(2 * g.focusRangeA, 4) * ka : 0.35, ka};
    }
    // ------------------------------------------------------------------ labels shown / hidden (Shift + V, every viewer;
    // Shift + L is the model editor's Build tree - it takes the key in the capture phase - and v alone its NCS copies)
    // st.hideLabels: modelview's residue / atom labels, v3tools' measurement labels and the overlays over the view (the
    // frame's box / showing A, the smoothing note, the hint) are not drawn - in the page and in exports; remembered per
    // browser (celeris-v3-labels)
    const LABELS_KEY = 'celeris-v3-labels';
    try { st.hideLabels = localStorage.getItem(LABELS_KEY) === 'off'; } catch (e) { st.hideLabels = false; }
    st.labelFns = [];
    function labelClass() {
      const host = canvas.parentElement; if (host) host.classList.toggle('v3-nolabels', !!st.hideLabels);
      if (typeof document !== 'undefined' && !document.getElementById('v3-nolabels-css')) {
        const css = document.createElement('style'); css.id = 'v3-nolabels-css';
        css.textContent = '.v3-nolabels > .v3frl, .v3-nolabels > .v3tl, .v3-nolabels > .v3smooth, .v3-nolabels > .hint { visibility: hidden !important; }';
        document.head.appendChild(css);
      }
    }
    function setLabels(on) {
      st.hideLabels = !on; labelClass();
      try { localStorage.setItem(LABELS_KEY, on ? 'on' : 'off'); } catch (e) { /* (storage blocked: this page only) */ }
      for (const fn of st.labelFns) { try { fn(!!on); } catch (e) { console.warn(e); } }
      view.redraw();
    }
    const onLabelKey = e => {
      if (st.dead || !canvas.isConnected || !e.shiftKey || e.ctrlKey || e.metaKey || e.altKey || (e.key !== 'V' && e.key !== 'v')) return;
      const t = e.target, tag = t && t.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (t && t.isContentEditable)) return;
      if (!canvas.offsetParent && canvas.getClientRects().length === 0) return;      // (a viewer not shown)
      e.preventDefault(); setLabels(!!st.hideLabels);
    };
    if (typeof window !== 'undefined') window.addEventListener('keydown', onLabelKey);
    labelClass();
    // the supersampling of an export W x H: the factor asked (default 2) lowered until the drawn picture fits the GPU's
    // texture / renderbuffer size and the memory it would take stays under SS_BYTES. Bytes per drawn pixel: the canvas and
    // the scene target 8, a page scene's model targets ~44 (modelview: colour, id, depth, normal, shares, lit, composite,
    // line layer), the path tracer's sums, resolve and denoiser ~56 (8 M pixels are 448 MB of tracing buffers and
    // 320 MB of model targets); 1 on a software renderer or a low-end GPU
    const SS_BYTES = 384 * 1024 * 1024;
    // (a low-end GPU: the viewer's finding when it makes one - exemplar-map-speed's lowEndHw / lowEnd -, else an integrated
    // GPU by its name)
    const ssRenderer = (() => { try { const e = gl.getExtension('WEBGL_debug_renderer_info'); return String(e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)); } catch (e) { return ''; } })();
    const ssLowEnd = () => !!(st.lowEndHw || st.lowEnd || (st.lowEndHw === undefined && /intel|iris|uhd graphics|hd graphics|integrated|mali|adreno|powervr/i.test(ssRenderer)));
    function ssFactor(W, H, asked, traced) {
      let k = asked || (software || ssLowEnd() ? 1 : 2);
      const lim = Math.min(texMax, 8192);
      const perPx = 8 + (st.scenePass ? 44 + (st.sceneAuxWanted ? 4 : 0) : 4) + (traced ? 56 : 0);
      while (k > 1 && (W * k > lim || H * k > lim || W * H * k * k * perPx > SS_BYTES)) k--;
      return Math.max(1, Math.round(k));
    }
    // the GL errors waiting, cleared (true: one was out of memory)
    function glErrors() { let oom = false; for (let i = 0; i < 16; i++) { const e = gl.getError(); if (e === gl.NO_ERROR) break; if (e === gl.OUT_OF_MEMORY) oom = true; } return oom; }
    // the last draw made a picture of w x h: the canvas and its drawing buffer that size, no allocation failed
    function drawnAt(w, h) {
      return !gl.isContextLost() && Math.abs(canvas.width - w) <= 1 && Math.abs(canvas.height - h) <= 1 &&
        gl.drawingBufferWidth >= canvas.width && gl.drawingBufferHeight >= canvas.height && !glErrors();
    }
    // the drawn canvas averaged down to W x H (each output pixel the area-weighted mean of the input pixels it covers;
    // premultiplied, as the drawing buffer holds them) as a PNG data URL; null when the canvas cannot be read
    function downsampled(W, H) {
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      if (w < W || h < H) return null;
      const src = new Uint8Array(w * h * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, src);
      // separable box weights: for each output column the input columns and their shares
      const taps = (n, N) => {
        const r = n / N, out = [];
        for (let o = 0; o < N; o++) {
          const a = o * r, b = a + r, list = [];
          for (let i = Math.floor(a); i < Math.min(n, Math.ceil(b)); i++) { const wgt = Math.min(b, i + 1) - Math.max(a, i); if (wgt > 1e-6) list.push(i, wgt / r); }
          out.push(list);
        }
        return out;
      };
      const tx = taps(w, W), ty = taps(h, H), mid = new Float32Array(W * h * 4);
      for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) {
        const L = tx[x], o = 4 * (y * W + x);
        for (let j = 0; j < L.length; j += 2) { const s = 4 * (y * w + L[j]), g = L[j + 1]; mid[o] += g * src[s]; mid[o + 1] += g * src[s + 1]; mid[o + 2] += g * src[s + 2]; mid[o + 3] += g * src[s + 3]; }
      }
      const img = new ImageData(W, H);
      for (let y = 0; y < H; y++) {
        const L = ty[y], row = H - 1 - y;                // (GL rows run bottom up)
        for (let x = 0; x < W; x++) {
          let r = 0, g_ = 0, b = 0, a = 0;
          for (let j = 0; j < L.length; j += 2) { const s = 4 * (L[j] * W + x), g = L[j + 1]; r += g * mid[s]; g_ += g * mid[s + 1]; b += g * mid[s + 2]; a += g * mid[s + 3]; }
          const o = 4 * (row * W + x), u = a > 0.5 ? 255 / a : 0;     // (straight alpha for the 2D canvas)
          img.data[o] = Math.round(Math.min(255, r * u)); img.data[o + 1] = Math.round(Math.min(255, g_ * u)); img.data[o + 2] = Math.round(Math.min(255, b * u)); img.data[o + 3] = Math.round(a);
        }
      }
      const c2 = document.createElement('canvas'); c2.width = W; c2.height = H;
      c2.getContext('2d').putImageData(img, 0, 0);
      return c2.toDataURL('image/png');
    }
    Object.assign(view, {spinStyle, meshOwn, meshTarget, dropSZ, surfaceDepth, meshLayer, boxAOf, migrateFocus,
      focusLens, setLabels, onLabelKey, ssFactor, glErrors, drawnAt, downsampled});
  }
  Object.assign(VP, {viewMesh});
})();
