// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map + model view, part 3 of modelview.js: a view's targets and map (viewMap(view), called by attach()) - the
// model's colour / residue id / depth targets and kept pixels, the map coloured by the model, the zone's weights.
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts;          // this script's parts so far (modelview.js: the list)
  const {G, FS_COMP} = MP;
  function viewMap(view) {
    const {viewer, gl, vst, warm, program, st, colours} = view;
    // ------------------------------------------------------------------ targets: the model's colour, residue id, depth
    const targets = new Map();
    function target(w, h) {
      const enhanced = vst.graphics.quality !== 'fast';
      const key = w + 'x' + h + (enhanced ? 'hq' : '');
      let t = targets.get(key);
      if (t) return t;
      while (targets.size >= 2) { const [k, o] = targets.entries().next().value; freeTarget(o); targets.delete(k); }
      const tex = (fmt, f, ty) => {
        const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
        gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, f, ty, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return x;
      };
      gl.activeTexture(gl.TEXTURE8);
      const col = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), id = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), dep = tex(gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT);
      const norm = enhanced ? tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null;
      // the model lighting (FS_MSL): the shares of each pixel's light, and the lit colour the composite reads instead
      const lightOk = enhanced && !!view.pMsl;
      const share = lightOk ? tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null, lit = lightOk ? tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null;
      const comp = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const fbo = gl.createFramebuffer(), fboC = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, col, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, id, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, dep, 0);
      if (norm) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, norm, 0);
      if (share) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT3, gl.TEXTURE_2D, share, 0);
      gl.drawBuffers(share ? [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2, gl.COLOR_ATTACHMENT3]
        : norm ? [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2] : [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {    // (out of memory at an export's size: freed)
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        for (const x of [col, id, dep, norm, comp, share, lit]) if (x) gl.deleteTexture(x);
        gl.deleteFramebuffer(fbo); gl.deleteFramebuffer(fboC);
        throw new Error('the model target is incomplete');
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboC);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, comp, 0);
      // the mesh drawn on its own with a depth buffer: where lines cross the nearest one shows (blended one over the
      // other, a far line faded toward the background by the depth cue / fog drew dark strokes across nearer ones)
      const lcol = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), lz = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), ldep = gl.createRenderbuffer(), fboL = gl.createFramebuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, ldep); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboL);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, lcol, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, lz, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, ldep);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      // the line layer checked complete: else freed and none for this size (linesOn: the ray-marched mesh draws the map)
      // (vst.failTargetTest: a test's own failure of this target, named - the order of the framebuffer checks changes)
      const lineOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE && !(vst.failTargetTest && vst.failTargetTest('modelLines', w, h));
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!lineOk) { gl.deleteTexture(lcol); gl.deleteTexture(lz); gl.deleteRenderbuffer(ldep); gl.deleteFramebuffer(fboL); }
      // the lit colour's target (FS_MSL), checked after the line layer (the model's, the lines', then this one)
      let fboLit = null;
      if (lit) {
        fboLit = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboLit);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, lit, 0);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { gl.deleteFramebuffer(fboLit); fboLit = null; }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      t = lineOk ? {col, id, dep, norm, comp, fbo, fboC, lcol, lz, ldep, fboL, w, h} : {col, id, dep, norm, comp, fbo, fboC, lcol: null, lz: null, ldep: null, fboL: null, w, h};
      Object.assign(t, {share, lit, fboLit});
      targets.set(key, t);
      return t;
    }
    function freeTarget(t) {
      if (t.fboLit) gl.deleteFramebuffer(t.fboLit);
      for (const x of [t.col, t.id, t.dep, t.norm, t.comp, t.lcol, t.lz, t.share, t.lit]) if (x) gl.deleteTexture(x);
      gl.deleteFramebuffer(t.fbo); gl.deleteFramebuffer(t.fboC); if (t.fboL) gl.deleteFramebuffer(t.fboL); if (t.ldep) gl.deleteRenderbuffer(t.ldep);
      for (const k of t.kp || []) { for (const x of [k.col, k.key]) gl.deleteTexture(x); gl.deleteFramebuffer(k.fbo); }
    }
    // kept pixels (FS_COMP keep): two sets of the composite and what it was made from (this frame's, the frame before's),
    // made for a target the first time two frames in a row had the same uniforms and 3D textures - while atoms move (a
    // refinement's stream, a pull, an edit) and the view stands still; a view that only turns never makes them
    // The kept-pixel program compiles without holding the page: with KHR_parallel_shader_compile it is issued here and
    // taken once the driver's threads have it (null until then: those frames draw whole). A path-traced look starts a
    // run of identical frames while its tracer compiles; on Windows (Edge / Chrome, RTX 5080, ANGLE Direct3D 11) this
    // compile then held the page for 1.2 - 1.5 s. Without the extension, or prewarmed (WARM), as program()
    let pCompKSoon = null, fsKept = '';
    function keptProgram() {
      const vs = window.CelerisVolume.VS, fs = fsKept || (fsKept = FS_COMP(true)), par = gl.getExtension('KHR_parallel_shader_compile');
      const w = warm && warm.get(vs + '\u0000' + fs);
      if (!par) return program(vs, fs);
      if (w && !gl.getProgramParameter(w, par.COMPLETION_STATUS_KHR)) return null;   // (pre-warmed, still compiling)
      if (w) return program(vs, fs);
      if (!pCompKSoon) {
        const p = gl.createProgram(), shs = [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].map(([ty, src]) => {
          const sh = gl.createShader(ty); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(p, sh); return sh; });
        gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p); shs.forEach(sh => gl.deleteShader(sh)); pCompKSoon = p;   // (flagged: freed with the program)
      }
      if (!gl.getProgramParameter(pCompKSoon, par.COMPLETION_STATUS_KHR)) return null;
      const p = pCompKSoon; pCompKSoon = null;
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { const log = gl.getProgramInfoLog(p) || 'link'; gl.deleteProgram(p); throw new Error(log); }
      const locs = new Map(); p.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(p, n)); return locs.get(n); };
      return p;
    }
    function keptTargets(t) {
      if (t.kp) return t.kp;
      if (!view.pCompK) {
        if (view.pCompK === false) return null;
        try { view.pCompK = keptProgram(); if (!view.pCompK) return null; }
        catch (e) { console.warn('kept pixels: the program did not compile', e); view.pCompK = false; return null; }
      }
      gl.activeTexture(gl.TEXTURE8);
      const tex = lin => {
        const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
        gl.texStorage2D(gl.TEXTURE_2D, 1, lin ? gl.RGBA8 : gl.RGBA32UI, t.w, t.h);
        for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, lin ? gl.LINEAR : gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return x;
      };
      t.kp = [0, 1].map(() => {
        const k = {col: tex(true), key: tex(false), fbo: gl.createFramebuffer()};
        gl.bindFramebuffer(gl.FRAMEBUFFER, k.fbo);
        [k.col, k.key].forEach((x, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, x, 0));
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        return k;
      });
      t.kpi = 0; t.kpOk = false;
      return t.kp;
    }
    // every write to a 3D texture (the map, its occupancy, the zone's weights, the colours by the model: all the composite
    // samples besides the model's own targets) is counted, so a kept pixel is never one of a map that changed (whatever
    // wrote it: volume.js's loads, frames, occupancy; this file's zone and colours)
    if (!gl.celerisTex3d) {
      gl.celerisTex3d = 1;
      for (const f of ['texImage3D', 'texSubImage3D', 'texStorage3D', 'copyTexSubImage3D', 'framebufferTextureLayer', 'generateMipmap']) {
        const f0 = gl[f];
        gl[f] = function () { gl.celerisTex3d++; return f0.apply(gl, arguments); };
      }
    }
    // the uniform calls of a pass, their values recorded in K as they are set
    const recorder = K => ({
      uniform1f(l, a) { K.push(a); gl.uniform1f(l, a); }, uniform1i(l, a) { K.push(+a); gl.uniform1i(l, a); },
      uniform2f(l, a, b) { K.push(a, b); gl.uniform2f(l, a, b); }, uniform3f(l, a, b, c) { K.push(a, b, c); gl.uniform3f(l, a, b, c); },
      uniform4f(l, a, b, c, d) { K.push(a, b, c, d); gl.uniform4f(l, a, b, c, d); },
      uniformMatrix3fv(l, tr, v) { K.push(...v); gl.uniformMatrix3fv(l, tr, v); },
      uniform3fv(l, v) { K.push(...v); gl.uniform3fv(l, v); }, uniform4fv(l, v) { K.push(...v); gl.uniform4fv(l, v); },
    });
    // ------------------------------------------------------------------ the map coloured by the model (modelgeom colourZone)
    let texS = null;
    const dummyS = gl.createTexture();
    gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, dummyS);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA8, 1, 1, 1);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, 1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));   // (filled: no lazy init)
    let scolTimer = 0, rigid = null;                // (rigid: rigidMove's start - the residues' atoms and ribbon vertices)
    // (a zone of its own residues - zone own, the Studio's surface layers: the surface coloured by those residues alone)
    // (keep: the Studio's colour zone - only these residues' atoms colour the map, mapByModel({keep}))
    const scolOwn = () => (st.scol.keep ? st.scol.keep : st.zone.on && st.zone.own && st.zone.scope === 'list' && st.zone.list ? st.zone.list : null);
    function scolKey() { const o = scolOwn(); return JSON.stringify([st.scol.radius, st.colorBy, st.customRev || 0, st.xyzRev, view.n, String(vst.head && vst.head.shape), vst.head && vst.head.apix_file, st.fieldRev || 0, o ? (st.scol.keep ? 'k' + (st.scol.keepRev || 0) : st.zone.rev || 0) : -1, st.surfColRev || 0]); }
    // a field over the surface (the Studio's Coulombic potential): {values (x fastest, then y, z), size [x, y, z] over
    // the volume's whole box, colour(v) -> [r, g, b], atoms: Uint8Array (1: the cells nearest to this atom take the
    // field's colour)}; the other cells keep the nearest atom's colour
    function fieldColours(r) {
      const f = st.field; if (!f || !r.owner) return;
      const [fx, fy, fz] = f.size, N = r.size, k = r.k, sh = r.sh, C = r.rgba, O = r.owner;
      for (let z = 0; z < N[2]; z++) {
        const iz = Math.min(fz - 1, Math.floor(Math.min(1, (z + 0.5) * k / sh[0]) * fz));
        for (let y = 0; y < N[1]; y++) {
          const iy = Math.min(fy - 1, Math.floor(Math.min(1, (y + 0.5) * k / sh[1]) * fy));
          for (let x = 0; x < N[0]; x++) {
            const c = (z * N[1] + y) * N[0] + x, a = O[c];
            if (a < 0 || !f.atoms[a]) continue;
            const ix = Math.min(fx - 1, Math.floor(Math.min(1, (x + 0.5) * k / sh[2]) * fx));
            const rgb = f.colour(f.values[(iz * fy + iy) * fx + ix], a);   // (the nearest atom: its model's range)
            C[4 * c] = rgb[0]; C[4 * c + 1] = rgb[1]; C[4 * c + 2] = rgb[2];
          }
        }
      }
    }
    function applyScol() {
      const hd = vst.head;
      if (!st.scol.on || !hd) { st.scolOn = false; viewer.redraw(); return; }
      const key = scolKey();
      if (key === st.scol.key) { st.scolOn = true; viewer.redraw(); return; }
      colours();
      const t0 = performance.now();
      const own = scolOwn();
      const sc = st.surfCols;                         // (a surface colour of a residue's own: surfaceColors, 1 + rgb)
      const r = G.colourZone(view.T, a => { if (sc && sc[view.res[a]]) { const v = sc[view.res[a]] - 1; return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; } const q = 3 * view.res[a]; return [view.resCol[q], view.resCol[q + 1], view.resCol[q + 2]]; },
                             Math.max(0.5, +st.scol.radius || 4), hd, hd.apix_file || view.T.apix, own ? (a => own[view.res[a]]) : null, !!st.field);
      fieldColours(r);
      if (texS) gl.deleteTexture(texS);
      texS = gl.createTexture();
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, texS);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, r.size[0], r.size[1], r.size[2], 0, gl.RGBA, gl.UNSIGNED_BYTE, r.rgba);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      st.scol.sq = r.sq; st.scol.key = key; st.scolOn = true; st.scolMs = performance.now() - t0;
      viewer.redraw();
    }
    function smatKey() { return JSON.stringify([st.scol.radius, st.xyzRev, view.n, String(vst.head && vst.head.shape), vst.head && vst.head.apix_file]); }
    function buildSmat() {
      const hd = vst.head, S = st.smat; if (!hd || !S) return;
      const dec = c => { const k = Math.round(c) - 1; return k < 0 ? [0, 0, 0] : [k % 256, Math.floor(k / 256), 255]; };
      // (only the surface's own atoms: one of a hidden or another-style model nearer a point does not take it - codes 0)
      const r = G.colourZone(view.T, a => dec(S.codes[view.res[a]] || 0), Math.max(0.5, +st.scol.radius || 4), hd, hd.apix_file || view.T.apix, MP.surfaceAtomKeep(view.T, S.codes));
      if (S.tex) gl.deleteTexture(S.tex);
      S.tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, S.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, r.size[0], r.size[1], r.size[2], 0, gl.RGBA, gl.UNSIGNED_BYTE, r.rgba);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      S.sq = r.sq; S.key = smatKey();
      let w = 0, z = 0; for (let i = 0; i < r.rgba.length; i += 4) if (r.rgba[i + 3] > 0) { w++; if (r.rgba[i + 2] < 128) z++; }
      S.stats = {cells: w, inherited: z};         // (cells taken, of them by an atom of no surface: 0)
    }
    // the surface's opacity per residue (surfaceOpacity, studio-surf): the nearest surface atom's residue's opacity in
    // R (A: its weight, colourZone's), unit 16, read by FS_COMP (smode 1) and FS_TRACE's mapHit; -1 = not the surface's
    function sopKey() { return JSON.stringify([st.scol.radius, st.xyzRev, view.n, String(vst.head && vst.head.shape), vst.head && vst.head.apix_file]); }
    function buildSop() {
      const hd = vst.head, S = st.sop; if (!hd || !S) return;
      const kinds = G.kinds(view.T);
      const r = G.colourZone(view.T, a => [Math.round(255 * S.ops[view.res[a]]), 0, 0], Math.max(0.5, +st.scol.radius || 4), hd, hd.apix_file || view.T.apix,
                             a => S.ops[view.res[a]] >= 0 && kinds[view.res[a]] !== G.WATER);
      if (S.tex) gl.deleteTexture(S.tex);
      S.tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE16); gl.bindTexture(gl.TEXTURE_3D, S.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, r.size[0], r.size[1], r.size[2], 0, gl.RGBA, gl.UNSIGNED_BYTE, r.rgba);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      S.sq = r.sq; S.key = sopKey();
    }
    // other maps' surfaces for the tracer (setMapSurfaces): one RGBA8 texture on the drawn map's shown grid, a map a channel
    const ovs = {tex: null, n: 0, iso: [2, 2, 2, 2], a: [0, 0, 0, 0], col: new Float32Array(12), data: [], shape: ''};
    function ovsUniforms(u, g = gl) {
      const on = ovs.n > 0 && !!ovs.tex && !!vst.head && ovs.shape === vst.head.shape.join(',');
      gl.activeTexture(gl.TEXTURE17); gl.bindTexture(gl.TEXTURE_3D, on ? ovs.tex : dummyS);
      g.uniform1i(u('ovs'), 17); g.uniform1i(u('ovN'), on ? ovs.n : 0);
      g.uniform4f(u('ovIso'), ...ovs.iso); g.uniform4f(u('ovA'), ...ovs.a); g.uniform3fv(u('ovCol'), ovs.col);
    }
    function sopUniforms(u, g = gl) {
      const on = !!(st.sop && vst.head);
      if (on && st.sop.key !== sopKey()) buildSop();
      gl.activeTexture(gl.TEXTURE16); gl.bindTexture(gl.TEXTURE_3D, (on && st.sop.tex) || dummyS);
      g.uniform1i(u('sop'), 16); g.uniform1i(u('useSop'), on && !!st.sop.tex); g.uniform3f(u('soq'), ...((on && st.sop.sq) || [1, 1, 1]));
    }
    const applyScolSoon = (ms = 120) => { clearTimeout(scolTimer); scolTimer = setTimeout(applyScol, ms); };
    function scolUniforms(u, g = gl) {
      g.uniform1i(u('scol'), 12); g.uniform1i(u('useScol'), !!st.scolOn && !!texS); g.uniform3f(u('sq'), ...(st.scol.sq || [1, 1, 1]));
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, (st.scolOn && texS) || dummyS);
      if (st.scolOn && st.scol.key !== scolKey()) applyScolSoon();      // colours or atoms changed: made again shortly
    }
    // ------------------------------------------------------------------ the zone's weights: one texture, the map's shape
    let texZ = null, zShape = '';
    const dummyT2 = gl.createTexture();             // (a 2D one: the front layer's surface depth when there is none)
    gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, dummyT2);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 1, 1); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    const dummyZ = gl.createTexture();              // a sampler always has a texture
    gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, dummyZ);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R8, 1, 1, 1);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, 1, 1, 1, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(1));
    function zoneTexture(hd) {
      const key = String(hd.shape);
      if (texZ && zShape === key) return;
      if (texZ) gl.deleteTexture(texZ);
      texZ = gl.createTexture(); zShape = key;
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, texZ);
      gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R8, hd.shape[2], hd.shape[1], hd.shape[0]);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, hd.shape[2], hd.shape[1], hd.shape[0], gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(hd.shape[0] * hd.shape[1] * hd.shape[2]));
      st.prevBox = null;
    }
    function zoneSelection() {                      // per atom: 1 in the zone
      const z = st.zone, sel = new Uint8Array(view.n), rc = view.R.chain || [];
      if (z.scope === 'near' && z.around >= 0) {
        const near = G.nearResidues(view.T, z.around, st.nbr_a, Math.max(0, z.n | 0), view.by);
        for (let i = 0; i < view.n; i++) if (near[view.res[i]] && view.kinds[view.res[i]] !== G.WATER) sel[i] = 1;
      } else if (z.scope === 'chain' && z.chain) {
        for (let i = 0; i < view.n; i++) if (rc[view.res[i]] === z.chain) sel[i] = 1;
      } else if (z.scope === 'list' && z.list) {      // (residues given: a Uint8Array per residue; z.rev when it changes)
        for (let i = 0; i < view.n; i++) if (z.list[view.res[i]] && view.kinds[view.res[i]] !== G.WATER) sel[i] = 1;
      } else sel.fill(1);
      return sel;
    }
    function applyZone() {
      st.zoneTimer = 0;
      if (st.dead || !viewer.head) return;
      const hd = viewer.head;
      if (!st.zone.on) { st.zoneOn = false; st.zoneKey = ''; viewer.redraw(); return; }
      const key = JSON.stringify([st.zone.radius_a, st.zone.scope, st.zone.chain, st.zone.around, st.zone.n, st.nbr_a, st.zone.rev || 0, !!st.zone.own]);
      if (key === st.zoneKey && hd === st.zoneHead) { st.zoneOn = true; viewer.redraw(); return; }
      const t0 = performance.now();
      zoneTexture(hd);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, texZ);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      if (st.prevBox) { const b = st.prevBox; gl.texSubImage3D(gl.TEXTURE_3D, 0, b.start[2], b.start[1], b.start[0], b.size[2], b.size[1], b.size[0], gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(b.size[0] * b.size[1] * b.size[2])); }
      // (zone own: none where another atom is nearer - a chain's surface layer without its neighbour's beside it)
      let others = null;
      if (st.zone.own) { others = new Uint8Array(view.n); for (let i = 0; i < view.n; i++) others[i] = view.kinds[view.res[i]] !== G.WATER ? 1 : 0; }
      const r = G.zoneWeights(view.T, zoneSelection(), Math.max(0.5, +st.zone.radius_a || 3), hd, hd.apix_file || view.T.apix, others);
      if (r) {
        gl.texSubImage3D(gl.TEXTURE_3D, 0, r.start[2], r.start[1], r.start[0], r.size[2], r.size[1], r.size[0], gl.RED, gl.UNSIGNED_BYTE, r.w);
        const {sh, ext} = G.gridOf(hd);
        st.zlo = [0, 1, 2].map(k => ((r.start[2 - k]) / sh[2 - k] - 0.5) * ext[k]);
        st.zhi = [0, 1, 2].map(k => ((r.start[2 - k] + r.size[2 - k]) / sh[2 - k] - 0.5) * ext[k]);
        st.prevBox = {start: r.start, size: r.size};
      } else { st.zlo = [0, 0, 0]; st.zhi = [0, 0, 0]; st.prevBox = null; }
      st.zoneOn = true; st.zoneKey = key; st.zoneHead = hd;
      st.zoneMs = performance.now() - t0;
      viewer.redraw();
    }
    const applyZoneSoon = (ms = 0) => { clearTimeout(st.zoneTimer); st.zoneTimer = setTimeout(applyZone, ms); };
    Object.assign(view, {targets, target, freeTarget, keptTargets, recorder, dummyS, smatKey, buildSmat, ovs,
      ovsUniforms, sopUniforms, applyScolSoon, scolUniforms, dummyT2, dummyZ, applyZoneSoon});
    Object.defineProperties(view, {
      pCompKSoon: {get: () => pCompKSoon, set: v_ => { pCompKSoon = v_; }},
      texS: {get: () => texS, set: v_ => { texS = v_; }}, rigid: {get: () => rigid, set: v_ => { rigid = v_; }},
      texZ: {get: () => texZ, set: v_ => { texZ = v_; }},
    });
  }
  Object.assign(MP, {viewMap});
})();
