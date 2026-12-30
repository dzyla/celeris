// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map + model view, part 5 of modelview.js: a view's path tracer (viewTrace(view), called by attach()) - the map
// and the model as one traced scene: its input, textures, BVH and the tracer volume.js runs.
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts;          // this script's parts so far (modelview.js: the list)
  const {G, FS_TRACE} = MP;
  function viewTrace(view) {
    const {viewer, gl, vst, instOn, st, dummyS, smatKey, buildSmat, ovsUniforms, sopUniforms, scolUniforms, dummyZ,
      boxA, ribCapR, linesOn, sphereCentre, fogRange, look, clipBand} = view;
    // ------------------------------------------------------------------ ray tracing: the map and the model as one scene
    // (volume.js's progressive ray tracer through viewer.sceneTracer; FS_TRACE). The model as drawn now - capsules (sticks,
    // trace, lone atoms as spheres, the extra traces), the ribbon's triangles and its caps, the colours with the context's
    // grey - goes into a BVH (modelgeom traceScene) when a traced frame first needs it after a change; two float textures.
    let texBN = null, texBP = null, bvhKey = '', bvhHead = null, bvh = null;
    const traceStats = {build_ms: 0, upload_ms: 0, primitives: 0, nodes: 0, depth: 0, capsules: 0, triangles: 0};
    function traceInput() {
      const hd = vst.head, {s, o} = G.voxToBox(hd), rk = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      const cx = G.contextOf(st.context), on = st.sel >= 0, bg = (look().bg ? look().bg.map(x => x / 255) : vst.look.bg);
      const pack = (r, g, b) => (r << 16) | (g << 8) | b;
      const tint = (r, g, b, ctx) => {                 // the context's grey and its share of the background (FS_COMP's ctxs)
        if (!ctx || !on) return pack(r, g, b);
        const y = 0.299 * r + 0.587 * g + 0.114 * b, k = cx.desat, kb = cx.bg;
        const f = (c, B) => Math.max(0, Math.min(255, Math.round(((1 - k) * c + k * y) * (1 - kb) + kb * 255 * B)));
        return pack(f(r, bg[0]), f(g, bg[1]), f(b, bg[2]));
      };
      const nucOn = st.mode === 'ribbon' && view.nuc && !(on && !cx.show);
      const lists = [[view.caps, rk * st.width * look().width], [nucOn ? view.nucCaps : null, rk * st.width * look().width], [view.extraCaps, rk], [view.otherCaps, rk]].filter(([c]) => c && c.n && c.geo && c.col);
      const nc = lists.reduce((a, [c]) => a + c.n, 0), capsBox = new Float32Array(7 * nc), capCol = new Uint32Array(2 * nc);
      const M = st.resMat, capMat = M ? new Float32Array(nc) : null, mOf = r => (r >= 0 && r < M.length ? M[r] : 0);
      let k = 0;
      for (const [c, K] of lists) for (let j = 0; j < c.n; j++, k++) {
        const g = c.geo, q = 9 * j;
        if (M && (c === view.caps || c === view.nucCaps)) capMat[k] = mOf(Math.round(g[q + 7]));
        for (let a = 0; a < 3; a++) { capsBox[7 * k + a] = g[q + a] * s[a] + o[a]; capsBox[7 * k + 3 + a] = g[q + 3 + a] * s[a] + o[a]; }
        capsBox[7 * k + 6] = g[q + 6] * K;
        const C = c.col, e = 8 * j;
        capCol[2 * k] = tint(C[e], C[e + 1], C[e + 2], C[e + 3] < 96); capCol[2 * k + 1] = tint(C[e + 4], C[e + 5], C[e + 6], C[e + 7] < 96);
      }
      // the ribbon: its triangles whose last vertex is shown (FS_MESH's flat vh), and the caps at the cuts
      const tri = [];
      if (st.mode === 'ribbon' && view.rib.ni && st.ribCol && !(on && !cx.show)) {
        const A = st.ribCol, I = view.rib.idx;
        for (let i = 0; i + 2 < view.rib.ni; i += 3) if (A[4 * I[i + 2] + 3] >= 128) tri.push(I[i], I[i + 1], I[i + 2]);
        const Ic = st.ribCapIdx || [];
        for (let i = 0; i + 2 < st.ribCapN; i += 3) if (A[4 * Ic[i + 2] + 3] >= 128) tri.push(Ic[i], Ic[i + 1], Ic[i + 2]);
      }
      // the nucleotides' mesh: its shown triangles (alpha of their last vertex, as drawn)
      const ntri = [], NM = nucOn && view.nuc.mesh.ni && st.nucCol ? view.nuc.mesh : null, NA = st.nucCol;
      if (NM) for (let i = 0; i + 2 < NM.ni; i += 3) if (NA[4 * NM.idx[i + 2] + 3] >= 128) ntri.push(NM.idx[i], NM.idx[i + 1], NM.idx[i + 2]);
      const nn = ntri.length / 3, no = view.others.n / 3;
      const nr = tri.length / 3, ns = view.shapes.n / 3, nt = nr + ns + nn + no, P = st.ribPos || view.rib.pos, Nn = st.ribNrm || view.rib.nrm, A = st.ribCol;
      const tris = new Float32Array(9 * nt), triNrm = new Float32Array(9 * nt), triCol = new Uint32Array(3 * nt);
      const triMat = M ? new Float32Array(nt) : null;
      if (M) for (let t = 0; t < nr; t++) triMat[t] = mOf(Math.round(view.rib.res[tri[3 * t + 2]]));
      if (M) for (let t = 0; t < ns; t++) triMat[nr + t] = mOf(Math.round(view.shapes.res[3 * t]));
      const dim = on && cx.dim ? look().dim : 1;
      for (let i = 0; i < 3 * nr; i++) {
        const v = tri[i];
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = P[3 * v + a] * s[a] + o[a]; triNrm[3 * i + a] = Nn[3 * v + a] / s[a]; }
        triCol[i] = tint(Math.round(A[4 * v] * dim), Math.round(A[4 * v + 1] * dim), Math.round(A[4 * v + 2] * dim), on);
      }
      for (let k = 0; k < 3 * ns; k++) {               // (the page's shapes, as the ribbon's triangles)
        const i = 3 * nr + k, SP = view.shapes.pos, SN = view.shapes.nrm, SC = view.shapes.col;
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = SP[3 * k + a] * s[a] + o[a]; triNrm[3 * i + a] = SN[3 * k + a] / s[a]; }
        triCol[i] = tint(SC[4 * k], SC[4 * k + 1], SC[4 * k + 2], false);
      }
      for (let k = 0; k < 3 * nn; k++) {               // (the nucleotides' slabs, as the ribbon's triangles: the context's grey too)
        const i = 3 * (nr + ns) + k, v = ntri[k], NP = NM.pos, NN = NM.nrm;
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = NP[3 * v + a] * s[a] + o[a]; triNrm[3 * i + a] = NN[3 * v + a] / s[a]; }
        triCol[i] = tint(Math.round(NA[4 * v] * dim), Math.round(NA[4 * v + 1] * dim), Math.round(NA[4 * v + 2] * dim), on);
      }
      if (M) for (let t = 0; t < nn; t++) triMat[nr + ns + t] = mOf(Math.round(NM.res[ntri[3 * t + 2]]));
      for (let k = 0; k < 3 * no; k++) {               // (other structures' ribbons: setOthers)
        const i = 3 * (nr + ns + nn) + k, OP = view.others.pos, ON = view.others.nrm, OC = view.others.col;
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = OP[3 * k + a] * s[a] + o[a]; triNrm[3 * i + a] = ON[3 * k + a] / s[a]; }
        triCol[i] = tint(OC[4 * k], OC[4 * k + 1], OC[4 * k + 2], false);
      }
      traceStats.capsules = nc; traceStats.triangles = nt;
      // the instances: traced expanded (every copy's triangles moved; the tracer's BVH has no instance level)
      if (instOn() && st.mode === 'ribbon' && !(on && !cx.show)) {
        const t0 = performance.now(), RC = view.rcData;
        let ni = 0;
        for (const t of view.tmpl) if (t && t.count) for (const c of t.copies) for (let i = 0; i + 2 < t.ni; i += 3) if (RC[4 * (Math.round(t.rib.res[t.rib.idx[i + 2]]) + c.dres) + 3] >= 128) ni++;
        const T2 = new Float32Array(9 * (nt + ni)), N2 = new Float32Array(9 * (nt + ni)), C2 = new Uint32Array(3 * (nt + ni)), M2 = M ? new Float32Array(nt + ni) : null;
        T2.set(tris); N2.set(triNrm); C2.set(triCol); if (M2) M2.set(triMat);
        let q = nt;
        const colAt = (r, v, t) => { let c0 = RC[4 * r], c1 = RC[4 * r + 1], c2 = RC[4 * r + 2]; const w = t.md[2 * v + 1];
          if (w > 0) { const r2 = r + Math.round(t.md[2 * v]); c0 = Math.round(c0 + (RC[4 * r2] - c0) * w); c1 = Math.round(c1 + (RC[4 * r2 + 1] - c1) * w); c2 = Math.round(c2 + (RC[4 * r2 + 2] - c2) * w); }
          return tint(Math.round(c0 * dim), Math.round(c1 * dim), Math.round(c2 * dim), on); };
        for (const t of view.tmpl) if (t && t.count) {
          const P_ = t.rib.pos, N_ = t.rib.nrm, I_ = t.rib.idx, Rr = t.rib.res;
          for (const c of t.copies) {
            const m = c.m;
            for (let i = 0; i + 2 < t.ni; i += 3) {
              const rl = Math.round(Rr[I_[i + 2]]) + c.dres; if (RC[4 * rl + 3] < 128) continue;
              for (let j = 0; j < 3; j++) {
                const v = I_[i + j], x = P_[3 * v], y = P_[3 * v + 1], z = P_[3 * v + 2], nx = N_[3 * v], ny = N_[3 * v + 1], nz = N_[3 * v + 2], e = 3 * q + j;
                const px = m[0] * x + m[1] * y + m[2] * z + m[3], py = m[4] * x + m[5] * y + m[6] * z + m[7], pz = m[8] * x + m[9] * y + m[10] * z + m[11];
                T2[3 * e] = px * s[0] + o[0]; T2[3 * e + 1] = py * s[1] + o[1]; T2[3 * e + 2] = pz * s[2] + o[2];
                N2[3 * e] = (m[0] * nx + m[1] * ny + m[2] * nz) / s[0]; N2[3 * e + 1] = (m[4] * nx + m[5] * ny + m[6] * nz) / s[1]; N2[3 * e + 2] = (m[8] * nx + m[9] * ny + m[10] * nz) / s[2];
                C2[e] = colAt(Math.round(Rr[v]) + c.dres, v, t);
              }
              if (M2) M2[q] = mOf(rl);
              q++;
            }
          }
        }
        traceStats.triangles = nt + ni; traceStats.instances_expanded = ni; traceStats.instances_ms = +(performance.now() - t0).toFixed(1);
        return {caps: capsBox, capCol, tris: T2, triNrm: N2, triCol: C2, capMat, triMat: M2};
      }
      return {caps: capsBox, capCol, tris, triNrm, triCol, capMat, triMat};
    }
    function traceTexture(t, data, rows) {
      gl.activeTexture(gl.TEXTURE14);
      if (!t) {
        t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
        for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
        for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      } else gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, G.TRACE_W, rows, 0, gl.RGBA, gl.FLOAT, data);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      return t;
    }
    let pendKey = '', pendAt = 0, pendTimer = 0;
    function ensureBvh() {
      // (the tracer's colours also hold the selection's context - its grey and share of the background: traceInput's tint)
      const lk = look(), bg = lk.bg || vst.look.bg;
      const key = [st.geoRev, st.width, st.look, st.matRev || 0, st.sel >= 0 ? 1 : 0, st.context || '', bg ? String(bg) : '', instOn() ? view.instBuilt : '-'].join('|');
      if (texBN && key === bvhKey && bvhHead === vst.head) return true;
      // a model that keeps changing (a morph playing, a live refinement) is built once it rests for 250 ms: meanwhile the
      // regular renderer draws it
      const now = performance.now();
      if (key !== pendKey) { pendKey = key; pendAt = now; }
      if (texBN && now - pendAt < 250 && !st.eagerBvh) {      // (eagerTrace: a movie's frames - each built at once)
        clearTimeout(pendTimer); pendTimer = setTimeout(() => { if (!st.dead) viewer.redraw(); }, 260);
        return false;
      }
      const t0 = performance.now(), inp = traceInput(), shape = G.traceShapeKey(inp);
      // the same shapes in other colours (a colour scheme, a selection's grey, a material): the BVH of before, its
      // primitives packed again in its leaf order (a ribosome's 1.03 M primitives: the build ~0.9 s, a repack ~0.1 s)
      if (texBN && bvh && bvh.shape === shape && bvhHead === vst.head) {
        const prims = G.tracePack(inp, bvh.order), t1 = performance.now();
        texBP = traceTexture(texBP, prims, bvh.rowsP);
        Object.assign(traceStats, {build_ms: t1 - t0, bvh_ms: 0, upload_ms: performance.now() - t1, recoloured: (traceStats.recoloured || 0) + 1});
        bvhKey = key;
        return true;
      }
      const S = G.traceScene(inp), t1 = performance.now();
      const maxRows = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      if (S.rowsP > maxRows || S.rowsN > maxRows) throw new Error(`the model is too large for ray tracing (${S.n} primitives)`);
      texBN = traceTexture(texBN, S.nodes, S.rowsN); texBP = traceTexture(texBP, S.prims, S.rowsP);
      Object.assign(traceStats, {build_ms: t1 - t0, bvh_ms: S.ms, upload_ms: performance.now() - t1, primitives: S.n, nodes: S.m, depth: S.depth, builds: (traceStats.builds || 0) + 1});
      bvh = {shape, order: S.order, rowsP: S.rowsP};
      bvhKey = key; bvhHead = vst.head;
      return true;
    }
    const tracer = {
      prog: null, failed: '',
      source: o => FS_TRACE(!!(o && o.volumetric), !!(o && o.specks)),
      volumetric: true,                                // (a VOLUMETRIC variant: volume.js compiles it when a medium is on)
      // what keeps the interactive renderer: the section and side-by-side views (a plane of greys, two tiles). The slab
      // and a residue in focus are traced (otherwise the view would stay with the regular renderer without saying so)
      reason() {
        if (st.dead) return 'The model view is closed.';
        if (st.clip === 'section' || st.clip === 'beside') return 'Section and side-by-side views use the regular renderer.';
        return '';
      },
      // the clip of the traced scene (volume.js rayClip, RAY_GLSL rtClip*), the regular picture's (scene(): tiles): the
      // slab - only what lies between its planes, for every ray; the cut faces of a solid map (FS_COMP clipm 1), the
      // sticks (FS_CAP) and the ribbon (FS_MESH capR) closed - or a residue in focus: its near plane (clipm 3: the map left
      // open, as FS_COMP; sticks and ribbon closed). R: the view's rotation; depths along its third column (to the viewer)
      clip(R) {
        const hd = vst.head; if (!hd) return null;
        const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), n = [R[6], R[7], R[8]];
        const B = clipBand(), focus = st.focused >= 0 && st.front_a < 40;
        if (B && B.hi < Infinity) return {m: 15, n, d: [B.lo > -Infinity ? B.lo * k : -1e30, B.hi * k]};
        // (a back plane alone: no cap is entered through it; a focus's near plane with it, as the regular tiles)
        if (B) return {m: focus ? 13 : 1, n, d: [B.lo * k, focus ? st.front_a * k : 1e30]};
        if ((st.clip === 'off' || st.clip === 'planes') && focus) return {m: 13, n, d: [-1e30, st.front_a * k]};
        return null;
      },
      stochastic: () => st.surface !== 'solid' && !['key_dome', 'classic'].includes(vst.graphics.rtLights),        // (see-through surfaces: outlines from the regular picture's depth)
      stats: () => ({...traceStats}),                // (volume.js's start-up timeline: the BVH build and upload)
      note() {
        const notes = [];
        if (st.mode === 'off') notes.push('the model is hidden');
        return notes.length ? notes.join('; ').replace(/^./, c => c.toUpperCase()) + '.' : '';
      },
      bind(pr, {software: sw}) {
        if (!vst.head || !vst.texV || !ensureBvh()) return false;
        const u = pr.U, hd = vst.head, m = Math.max(...hd.shape);
        gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, texBN);
        gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, texBP);
        gl.uniform1i(u('bvhN'), 13); gl.uniform1i(u('bvhP'), 14); gl.uniform1i(u('modelOn'), traceStats.primitives > 0);
        gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, (st.zoneOn && view.texZ) || dummyZ);
        gl.uniform1i(u('zw'), 11); gl.uniform1i(u('useZone'), st.zoneOn && !!view.texZ);
        scolUniforms(u);                               // (unit 12)
        sopUniforms(u);                                // (unit 16)
        ovsUniforms(u);                                // (unit 17)
        gl.uniform1f(u('zero'), Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min))));
        const R = (st.surface === 'mesh' || st.centreSphere) && st.mapRadius > 0 ? st.mapRadius / (hd.apix || hd.apix_file || 1) / m : 0;
        gl.uniform4f(u('msph'), ...sphereCentre(), st.mapHidden || linesOn(0) ? 1e-9 : R);     // (hidden or a mesh of lines - laid over the traced picture: not traced)
        gl.uniform4f(u('vSph'), ...sphereCentre(), R);                // (the volumetric variant's cloud: the map radius too; no uniform otherwise)
        if (st.mapHidden) gl.uniform1i(u('vCloud'), 0);              // (a hidden map - a model-only scene's - makes no cloud)
        gl.uniform3f(u('fogz'), ...fogRange());
        gl.uniform2f(u('mapMat'), ...(st.mapMat || [-1, -1]));
        if (st.smat && st.smat.key !== smatKey()) buildSmat();       // (the atoms or the volume changed)
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, (st.smat && st.smat.tex) || dummyS);
        gl.uniform1i(u('smat'), 15); gl.uniform1i(u('useSmat'), !!(st.smat && st.smat.tex)); gl.uniform3f(u('smq'), ...((st.smat && st.smat.sq) || [1, 1, 1]));
        // (the classic look is the tracer as it was: the map opaque at its level)
        const classic = ['key_dome', 'classic'].includes(vst.graphics.rtLights);
        gl.uniform1i(u('mesh'), st.surface === 'mesh' && !classic ? 1 : 0);
        gl.uniform1i(u('mFront'), vst.graphics.meshLayers === 'front' && st.clip !== 'beside'); gl.uniform1f(u('mFrontB'), 1.5 / m); gl.uniform1f(u('mapAlphaM'), st.surface === 'transparent' && !classic ? Math.max(0.1, 1 - st.transparency) : 1);
        { const vox = hd.apix || hd.apix_file || 1; gl.uniform1f(u('meshStepT'), Math.max(1, Math.round(1.0 / vox))); }   // (a line about every A, as FS_COMP)
        const rk = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        gl.uniform1f(u('epsM'), Math.max(1e-6, 0.03 * rk * st.width * look().width));
        gl.uniform1f(u('ribCapT'), ribCapR(hd));                       // (the ribbon's cut faces: FS_MESH's capR)
        const occOn = !!vst.texO && vst.oIso >= 0;
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, vst.texO || dummyZ);
        gl.uniform1i(u('occ'), 3);
        gl.uniform1i(u('skip'), occOn && vst.iso >= vst.oIso && !vst.noSkip && !!vst.skipChecked && !sw);   // (checked: volume.js checkSkip)
        gl.uniform1f(u('skipLod'), Math.log2(16 / vst.of)); gl.uniform1f(u('skipD'), 7 / m);
        return true;
      },
    };
    Object.assign(view, {traceStats, traceInput, tracer});
    Object.defineProperties(view, {
      texBN: {get: () => texBN, set: v_ => { texBN = v_; }}, texBP: {get: () => texBP, set: v_ => { texBP = v_; }},
      pendTimer: {get: () => pendTimer, set: v_ => { pendTimer = v_; }},
    });
  }
  Object.assign(MP, {viewTrace});
})();
