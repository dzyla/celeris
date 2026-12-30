// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// An atomic model and its map as one 3D scene in the viewer's own WebGL2 context (volume.js), for the Fit model and Map vs
// model pages. The model is real geometry: instanced capsule impostors (bonds; lone atoms as spheres), solved per pixel with
// a real depth, and a triangle mesh (ribbon, modelgeom.js). It is drawn first into a colour + depth target; then a ray from
// the eye through each pixel marches the map front to back and stops at the model's depth: surfaces, atoms and ribbon occlude
// each other correctly, and transparency is order-correct by construction (each surface met is composited over what is behind
// it, the model last), with no sorting and no surface mesh, so the threshold stays instant. Why not a triangle mesh of the map:
// marching cubes of a 256^3 map at a low level is millions of triangles per threshold change; the ray costs the same at any
// level. The mesh look is the isosurface's triangle edges or the map's contours on the grid planes as lines (mapmesh.js
// styles; autoLines / the page's modelmap.js lines;
// the crossings with the voxel planes remain for the cut / section views and when no lines are made).
// Depth cue: fog toward the background. Slab, section (the map in greys with atoms cut flat on the plane) and both side by
// side. Zone: weights on the map's grid (only the part that changes is uploaded) multiply the density in the shader, and rays are
// limited to its bounding box: stepping along residues costs a few ms. Labels stay on a 2D canvas over the view. No WebGL2
// or a shader that does not compile: attach throws and the page falls back to modeloverlay.js.
//   v = CelerisModelView.attach(viewer, canvas, trace, {onPick, onHover, onFrame})
//   v.set({mode: 'ribbon' | 'sticks' | 'trace' | 'off', colorBy: 'chain' | 'element' | 'q' | 'cc' | 'b', look: 'bright' | 'coot' | 'cootchain' | 'dim_rim', width, ligands, waters,
//          surface: 'solid' | 'transparent' | 'mesh', transparency (0..0.9), fog (0..1), clip: 'off' | 'slab' | 'section' | 'beside' | 'planes',
//          clip_depth_a, clip_thick_a, clip_front_a, clip_back_a (planes: A from the centre along the view, negative toward
//          the viewer, null off - the Studio's front / back clip), nbr_a})
//   v.focus(residue, {span_a, animate, fly}), v.centreAt([x, y, z] voxels, {span_a}), v.centre(residue), v.atomAt(x, y), v.unfocus(), v.highlight(residue, centre), v.frame(); v.extra([{xyz, color, label}])
//   v.zone({on, radius_a, scope: 'model' | 'chain' | 'near', chain, around, n})
//   v.pickAt(clientX, clientY) -> residue or -1; v.screenOf(i), v.residueScreen(r); v.state, v.stats; v.dispose()
//   v.atomNear(x, y, maxPx, only) -> {atom, depth, residue}; v.pickLimit({atoms, refuse(e, r)} | null): clicks pick only those atoms
//   v.customColors(rgb): a colour per residue (Uint8Array, 3 per residue; colorBy 'custom'), v.atomColors(rgba): per atom over
//   it (alpha 0: the rule's), v.overlay({dashes}), v.editResidues(list), v.reveal(r): a ligand / sugar / ion gone to, drawn
//   v.selection(list): the residues a tool will take, tinted; v.slabAnchor(on): the slab fixed in the model / on the centre
//   v.reps(codes): a representation per residue over the mode (Uint8Array, 1 sticks, 2 ball-and-stick, 3 spheres, 4 hidden;
//   0 the mode's own: the Studio's styles per object / selection); v.hideMap(on): the map not drawn (nor traced)
//   v.display({atoms, cartoon}): the layered display (atoms, cartoon and surface per residue; the Studio): per residue its atoms (codes as reps,
//   4 = atoms hidden) and, apart from them, its cartoon (1 drawn); atoms shown on a drawn cartoon leave their backbone to it
//   (modelgeom backboneLeft: the side chain from CA, tethered to the ribbon), the cartoon never cut by them; reps() again:
//   the editor's rule (a residue in sticks cuts its piece of ribbon - its zone editing needs the backbone)
//   set({selectionMark: 'outline'}): the selection and the chosen residue marked by an outline around them (the line
//   layer, regular and traced alike; none in exports), their colours kept - 'tint' (the default): recoloured / a rim
//
// The view is one script in seven files that share window.CelerisModelViewParts while they load (removed at the end
// of this file, the last one). A page lists them in this order (webfiles.MODELVIEW_JS; tests/test_script_parts.py):
//   mvshaders.js     the model's shaders: capsules, ribbon mesh, the map + model composite, lines, antialiasing
//   mvtraceglsl.js   the model lighting's shaders and the map + model path tracer's GLSL
//   mvviewmap.js     a view's targets, the map coloured by the model, the zone  viewMap(view)
//   mvviewframe.js   a view's frame: model pass, lines, composite, lighting     viewFrame(view)
//   mvviewtrace.js   a view's path tracer (map and model through a BVH)         viewTrace(view)
//   mvviewpick.js    a view's labels, overlays, picking, pointer and camera     viewPick(view)
//   modelview.js     prewarm, attach() (programs, the trace, instances, state, buffers, colours and capsules, then
//                    the parts above, then the view's methods), the export
// A file takes what it needs from the earlier ones in its first lines (const {...} = MP) and gives what later ones
// use in its last (Object.assign(MP, {...})). attach() does the same with `view`, the one object a view's parts
// share: a part's first lines take the earlier parts' names, its last give its own. A name of a LATER part is
// written view.name where it is used; a variable that is set after it is made (the trace T, its atoms X, the
// ribbon ...) stays a variable of attach(), which gives the parts view.name as a getter / setter of it
// (Object.defineProperties), so they read and set the one variable. The geometry (capsules, colours) and the
// methods stay in attach() for that reason: their loops over atoms read those variables directly (through
// view.name a focus on 200,000 atoms took twice as long).
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts;          // this script's parts (the header: the list)
  const {G, ON_PX, VS_CAP, FS_CAP, VS_MESH, VS_MESH_I, FS_MESH, FS_COMP, VS_LINE, FS_LINE, FS_AA, FS_SELOUT, FS_COPY,
    VS_CAP_SH, FS_CAP_SH, VS_MESH_SH, VS_MESH_SH_I, FS_MESH_SH, FS_MSL, FS_TRACE} = MP;
  const BOX_V = new Float32Array([-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1]);
  const BOX_I = new Uint16Array([0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]);

  // the programs a view's first frames need, compiled and linked ahead (prewarm) without asking for their status: the
  // GPU process compiles them while the page waits for its map, where attach compiled them one by one on the main thread
  // (1.0 s of a model page's start on a 5080, the composite with kept pixels 0.6 s more at the first still frame).
  // attach takes them by their source (WARM: gl -> source -> program) and checks them then; a failed one is made again
  // the usual way (its error message)
  const WARM = new WeakMap();
  // (the model lighting's three where attach makes them: not on a software renderer - unless the tests ask - and with
  // texture units 16 - 21; FS_SELOUT: the first selection outline's)
  const lightingOn = (gl, software) => (!software || window.celerisModelLighting === 'on') && gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) >= 22;
  const warmSources = (gl, software) => {
    const V = window.CelerisVolume.VS;
    const out = [[VS_CAP, FS_CAP], [VS_MESH, FS_MESH], [V, FS_COMP()], [V, FS_AA], [VS_LINE, FS_LINE], [V, FS_COPY], [V, FS_COMP(true)], [V, FS_SELOUT]];
    if (gl && lightingOn(gl, software)) out.push([VS_CAP_SH, FS_CAP_SH], [VS_MESH_SH, FS_MESH_SH], [V, FS_MSL]);
    return out;
  };
  // the instanced programs of a trace with copies (attach: instInit)
  const instSources = () => [[VS_MESH_I, FS_MESH], [VS_MESH_SH_I, FS_MESH_SH]];
  // every source of the list that this context has not been issued yet (extra: a trace's own, instSources). attach
  // calls it first, so a view that was not prewarmed still has all its programs issued before the first status read
  // (read one by one right after each link, the six of a first view held the page 1.0 s on a 5080: the read waits
  // for the compiler)
  function prewarm(viewer, extra = []) {
    if (!G || !window.CelerisVolume || !viewer || !viewer.gl) return;
    const gl = viewer.gl, m = WARM.get(gl) || new Map();
    try { gl.getExtension('KHR_parallel_shader_compile'); } catch (e) { /* compiled in order then */ }
    for (const [vs, fs] of warmSources(gl, !!viewer.software).concat(extra)) {
      const key = vs + '\u0000' + fs;
      if (m.has(key)) continue;
      const p = gl.createProgram();
      for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const sh = gl.createShader(t); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(p, sh); gl.deleteShader(sh); }   // (flagged: freed with the program)
      gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      m.set(key, p);
    }
    WARM.set(gl, m);
  }

  function attach(viewer, mapCanvas, trace, opts = {}) {
    const view = {};                                // what this view's parts share (the header: how)
    if (!G || !window.CelerisVolume || !viewer.gl) throw new Error('no model renderer');
    const gl = viewer.gl, vst = viewer.state, software = !!viewer.software;
    const compile = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader'); return s; };
    // (every program this view compiles at its start, issued before the first is asked about: prewarm)
    try { prewarm(viewer, trace && trace.instances && trace.instances.length && !opts.noInstances && !window.celerisNoInstances ? instSources() : []); }
    catch (e) { /* program() compiles them */ }
    const warm = WARM.get(gl);
    const program = (vs, fs) => {
      const key = vs + '\u0000' + fs, w = warm && warm.get(key);
      if (w) {
        warm.delete(key);
        if (gl.getProgramParameter(w, gl.LINK_STATUS)) {
          const locs = new Map(); w.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(w, n)); return locs.get(n); };
          return w;
        }
        gl.deleteProgram(w);
      }
      const p = gl.createProgram(); gl.attachShader(p, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link');
      const locs = new Map(); p.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(p, n)); return locs.get(n); };
      return p;
    };
    const pCap = program(VS_CAP, FS_CAP), pMesh = program(VS_MESH, FS_MESH);
    let pCompK = null;                                // (FS_COMP(true): made when a target first gets kept pixels)
    const pComp = program(window.CelerisVolume.VS, FS_COMP()), pAA = program(window.CelerisVolume.VS, FS_AA), pLine = program(VS_LINE, FS_LINE);
    const pCopy = program(window.CelerisVolume.VS, FS_COPY);
    let pSelOut = null;                               // (FS_SELOUT: made when an outline is first drawn)
    const texSel = gl.createTexture(), SEL_W = 2048;
    // the residues the outline marks: the selection and the chosen residue (selectionMark 'outline'), none in exports
    const selOutlineOn = exportFrame => st.selectionMark === 'outline' && !exportFrame && (st.sel >= 0 || st.pick.some(v => v));
    function selOutlinePass(tg) {
      if (!pSelOut) { try { pSelOut = program(window.CelerisVolume.VS, FS_SELOUT); } catch (e) { console.warn('selection outline: the program did not compile', e); pSelOut = false; } }
      if (!pSelOut) return;
      const key = st.pickRev + ':' + st.sel + ':' + nres;
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, texSel);
      if (st.selRev !== key) {
        const rows = Math.max(1, Math.ceil((nres + 1) / SEL_W)), f = new Uint8Array(SEL_W * rows);
        for (let r = 0; r < nres; r++) if (st.pick[r] || r === st.sel) f[r] = 255;
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SEL_W, rows, 0, gl.RED, gl.UNSIGNED_BYTE, f);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST);
        for (const q of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, q, gl.CLAMP_TO_EDGE);
        st.selRev = key;
      }
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.id);
      gl.useProgram(pSelOut); const u = pSelOut.U;
      const px = tg.w / Math.max(mapCanvas.clientWidth || tg.w, 1);
      gl.uniform1i(u('ids'), 10); gl.uniform1i(u('selT'), 9); gl.uniform1i(u('selW'), SEL_W);
      gl.uniform1f(u('rad'), Math.min(4, Math.max(1.5, 2.4 * px))); gl.uniform3f(u('col'), ...st.selOutline);
      gl.viewport(0, 0, tg.w, tg.h); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.NONE]);            // (the line layer's colour; its depth code kept)
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disable(gl.BLEND); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      st.stats.selection_outline = (st.stats.selection_outline || 0) + 1;
    }
    // the model lighting's programs (a driver that refuses them: the occlusion before, nothing else changes)
    let pCapSh = null, pMeshSh = null, pMsl = null, pMeshShI = null;
    // (a software renderer: off - 64 depth maps a model change and 128 reads a pixel cost seconds there - unless
    // window.celerisModelLighting is 'on': the tests, on SwiftShader)
    const lightSw = !software || window.celerisModelLighting === 'on';
    if (lightingOn(gl, software)) {                   // (its textures on units 16 - 21)
      try { pCapSh = program(VS_CAP_SH, FS_CAP_SH); pMeshSh = program(VS_MESH_SH, FS_MESH_SH); pMsl = program(window.CelerisVolume.VS, FS_MSL); }
      catch (e) { console.warn('model lighting: not on this GPU', e); pCapSh = pMeshSh = pMsl = null; }

    }
    // a style a page sets: the mesh while this tab fell back to it after a lost context (volume.js surfaceAllowed)
    const allowed = v => window.CelerisVolume.surfaceAllowed ? window.CelerisVolume.surfaceAllowed(v) : v;
    let T = trace, n = T.n_atoms, res = T.res, X = T.xyz, R = T.residues || {}, nres = (R.key || []).length;
    // the cartoon's form (setCartoon: modelgeom.ribbon's shape) and secondary structure set by hand (per residue: 0 coil,
    // 1 helix, 2 strand; 255 the computed one)
    // (opts.cartoon {shape, set, key}: the page's cartoon at the start - the first ribbon is made in it, once)
    let cartoonShape = (opts.cartoon && opts.cartoon.shape) || null, ssSet = (opts.cartoon && opts.cartoon.set) || null, kfList = null, kfStale = false;
    // the shown ribbon's sides (modelgeom.ribbon's sides): the next ribbon of the same residues keeps their signs (an edit,
    // atoms moved: the band does not turn over); null after a new trace
    let ribSides = null;
    // (a model's copies - T.instances - take their set's first copy's computed secondary structure: the copies' rounded
    // C-alphas would otherwise flip a borderline residue here and there; set by hand: each residue its own)
    const ssOf = () => {
      const s = G.secondary(T);
      for (const g of T.instances || []) for (const c of g.copies) if (c.dres) for (let k = 0; k < g.nres; k++) s[g.res0 + c.dres + k] = s[g.res0 + k];
      if (ssSet) for (let r = 0; r < s.length && r < ssSet.length; r++) if (ssSet[r] <= 2) s[r] = ssSet[r];
      return s;
    };
    let kinds = G.kinds(T), by = G.atomsByResidue(T), ss = ssOf();
    const lod = G.ribbonLod((T.ca || []).length, software);
    // ------------------------------------------------------------------ instances
    // T.instances (celeris/studio.py copies_trace: a model's copies as their set's first copy moved, R | t in voxels):
    // each set's cartoon is made once from its first copy (the template) and drawn per copy with its move
    // (drawElementsInstanced; the vertex's residue + the copy's offset gives its colour, shown flag and pick id - rcol, a
    // per-residue texture). A copy drawn otherwise than the template - a residue in sticks or with atoms on its cartoon
    // (tethers, bridges), a cut inside a chain, another secondary structure or cartoon shape - stays in the ordinary
    // ribbon (explicit), which holds every residue that no instance draws. The occlusion / shadow maps draw the instances
    // too; the path tracer takes them expanded (traceInput). Off for a motion's frames (setFrames) and edited atoms.
    // (window.celerisNoInstances: the tests' expanded drawing)
    let INST = null, SEG = null, segRes = null, instSet = null, instCopy = null, instUse = null, tmpl = null, pMeshI = null;
    let instBuilt = '', instReady = false, instXyz = 0, texRC = null, rcData = null, instRebuilding = false;
    const RC_W = 2048;
    function instFree() {
      if (tmpl) for (const t of tmpl) if (t) { gl.deleteVertexArray(t.vao); for (const b of [t.bP, t.bN, t.bR, t.bM, t.bI, t.bX]) gl.deleteBuffer(b); }
      tmpl = null;
    }
    // the trace's sets of copies (attach, setTrace): per residue its set and copy, every copy an instance at first
    function instInit() {
      instFree(); instBuilt = '';
      INST = T.instances && T.instances.length && !opts.noInstances && !window.celerisNoInstances ? T.instances : null;
      if (INST && !pMeshI) { try { pMeshI = program(VS_MESH_I, FS_MESH); } catch (e) { console.warn('instances: not on this GPU', e); pMeshI = false; } }
      if (INST && pMeshSh && !pMeshShI) { try { pMeshShI = program(VS_MESH_SH_I, FS_MESH_SH); } catch (e) { console.warn('instanced shadows: not on this GPU', e); pMeshShI = null; } }
      SEG = INST && pMeshI ? G.segments(T) : null;
      segRes = SEG ? SEG.map(sg => res[sg[0]]) : null;              // (a segment's first residue: segments never span copies)
      instSet = SEG ? new Int32Array(nres).fill(-1) : null; instCopy = SEG ? new Int32Array(nres).fill(-1) : null;
      if (SEG) INST.forEach((g, gi) => g.copies.forEach((c, ci) => { for (let k = 0; k < g.nres; k++) { instSet[g.res0 + c.dres + k] = gi; instCopy[g.res0 + c.dres + k] = ci; } }));
      instUse = SEG ? INST.map(g => g.copies.map(() => 1)) : null;   // per set and copy: 1 drawn as an instance
      tmpl = SEG ? INST.map(() => null) : null;
      instXyz = instReady ? st.moved || 0 : 0;
    }
    instInit();
    // (off: a motion's frames - setFrames with frames -, atoms moved by an edit since the trace came: st.moved)
    const instOff = () => !SEG || !!(kfList && kfList.length) || (instReady && (st.moved || 0) !== instXyz);
    const instKey = u => (u ? u.map(x => x.join('')).join('|') : '');
    // a set's template: its first copy's cartoon (vertices, normals, residues, the blended colours' neighbour and weight),
    // its own buffers and a vertex array with the copies' moves as instanced attributes
    function buildTemplate(gi, L) {
      const g = INST[gi], lo = g.res0, hi = g.res0 + g.nres;
      const Tt = Object.assign({}, T, {segments: SEG.filter((sg, i) => segRes[i] >= lo && segRes[i] < hi)});
      const r = G.ribbon(Tt, ss, L, cartoonShape);
      const md = new Float32Array(2 * r.nv), X_ = r.mix;
      if (X_ && X_.length) for (let k = 0; k + 2 < X_.length; k += 3) { const v = X_[k]; md[2 * v] = X_[k + 1] - r.res[v]; md[2 * v + 1] = X_[k + 2]; }
      let t = tmpl[gi];
      if (!t) {
        t = {vao: gl.createVertexArray(), bP: gl.createBuffer(), bN: gl.createBuffer(), bR: gl.createBuffer(), bM: gl.createBuffer(), bI: gl.createBuffer(), bX: gl.createBuffer()};
        gl.bindVertexArray(t.vao);
        for (const [loc, b, k] of [[0, t.bP, 3], [1, t.bN, 3], [3, t.bR, 1], [4, t.bM, 2]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, gl.FLOAT, false, 0, 0); }
        gl.bindBuffer(gl.ARRAY_BUFFER, t.bX);
        for (const [loc, k, off] of [[5, 4, 0], [6, 4, 16], [7, 4, 32], [8, 1, 48]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, gl.FLOAT, false, 52, off); gl.vertexAttribDivisor(loc, 1); }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.bI);
        gl.bindVertexArray(null);
        tmpl[gi] = t;
      }
      for (const [b, a] of [[t.bP, r.pos], [t.bN, r.nrm], [t.bR, r.res], [t.bM, md]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); }
      gl.bindVertexArray(t.vao); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.bI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, r.idx, gl.STATIC_DRAW); gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      t.rib = r; t.md = md; t.ni = r.ni;
      return t;
    }
    // the copies drawn as instances: each set's moves and residue offsets (13 floats a copy)
    function instanceBuffers() {
      for (let gi = 0; gi < INST.length; gi++) {
        const t = tmpl[gi]; if (!t) continue;
        const cs = INST[gi].copies.filter((c, ci) => instUse[gi][ci]), a = new Float32Array(13 * Math.max(1, cs.length));
        cs.forEach((c, k) => { a.set(c.m, 13 * k); a[13 * k + 12] = c.dres; });
        gl.bindBuffer(gl.ARRAY_BUFFER, t.bX); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        t.count = cs.length; t.copies = cs;
      }
    }
    // the ribbon: without instances the whole model's; with them every residue no instance draws (and the templates)
    function buildRib(L) {
      if (instOff()) { instBuilt = ''; if (tmpl) tmpl.forEach(t => { if (t) t.count = 0; }); return G.ribbon(T, ss, L, cartoonShape, ribSides); }
      const tk = JSON.stringify([L, instReady ? st.cartoonKey || '' : '']);
      for (let gi = 0; gi < INST.length; gi++) if (!tmpl[gi] || tmpl[gi].key !== tk) buildTemplate(gi, L).key = tk;
      instanceBuffers();
      instBuilt = instKey(instUse);
      const on = r => instSet[r] >= 0 && instUse[instSet[r]][instCopy[r]];
      return G.ribbon(Object.assign({}, T, {segments: SEG.filter((sg, i) => !on(segRes[i]))}), ss, L, cartoonShape, ribSides);
    }
    // which copies are drawn as instances now (shown: each residue on the ribbon or not, ribbonColours; F: ctxFlags)
    function instPlan(shown, F) {
      if (instOff()) return null;
      const of = cartoonShape && cartoonShape.of, bad = INST.map(g => g.copies.map(() => 0));
      INST.forEach((g, gi) => g.copies.forEach((c, ci) => {
        for (let k = 0; k < g.nres; k++) {
          const r0 = g.res0 + k, r = r0 + c.dres;
          if (ss[r] !== ss[r0] || (of && of[r] !== of[r0]) || F.stick[r] || (st.rep[r] && st.rep[r] < 4 && (st.cart ? st.cart[r] : 1))) { bad[gi][ci] = 1; return; }
        }
      }));
      for (let i = 0; i < SEG.length; i++) {          // (a cut inside a chain: caps and bridges the template has not)
        const r0 = segRes[i]; if (instSet[r0] < 0) continue;
        const v = shown[r0], sg = SEG[i];
        for (let k = 1; k < sg.length; k++) if (shown[res[sg[k]]] !== v) { bad[instSet[r0]][instCopy[r0]] = 1; break; }
      }
      return bad.map(b => b.map(x => (x ? 0 : 1)));
    }
    // each residue's colour and shown flag for the instances (rcol)
    function instColours(shown) {
      const rows = Math.max(1, Math.ceil(nres / RC_W));
      if (!rcData || rcData.length !== 4 * RC_W * rows) rcData = new Uint8Array(4 * RC_W * rows);
      for (let r = 0; r < nres; r++) { rcData[4 * r] = resCol[3 * r]; rcData[4 * r + 1] = resCol[3 * r + 1]; rcData[4 * r + 2] = resCol[3 * r + 2]; rcData[4 * r + 3] = shown[r] ? 255 : 0; }
      if (!texRC) {
        texRC = gl.createTexture(); gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, texRC);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST);
        for (const q of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, q, gl.CLAMP_TO_EDGE);
      } else { gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, texRC); }
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, RC_W, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, rcData);
      gl.activeTexture(gl.TEXTURE0);
    }
    const instOn = () => !instOff() && instBuilt && !!rcData && !!texRC && tmpl && tmpl.some(t => t && t.count);
    // the instances' draw with program p (its camera / light uniforms set): every set's template once per copy
    function drawInstances(p) {
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, texRC);
      gl.uniform1i(p.U('rcol'), 6); gl.uniform1i(p.U('rcolW'), RC_W);
      for (const t of tmpl) if (t && t.count && t.ni) { gl.bindVertexArray(t.vao); gl.drawElementsInstanced(gl.TRIANGLES, t.ni, gl.UNSIGNED_INT, 0, t.count); }
      gl.bindVertexArray(null); gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
    }
    const t00 = performance.now();
    let rib = buildRib(lod); ribSides = rib.sides || null;
    let kf = null, kfMix = null, kfShown = null, kfMesh = -1;    // a motion's frames (setFrames / blendFrames)
    const buildMs = performance.now() - t00;
    const st = {vmarks: null, vshow: {cis: false, rama: false, allowed: false, rot: false}, scol: {on: false, radius: 4, key: '', sq: null}, scolOn: false, xyzRev: 0, mode: 'ribbon', colorBy: 'chain', look: 'bright', material: 'standard', width: 1, ligands: false, waters: false, surface: window.CelerisVolume.surfacePref ? window.CelerisVolume.surfacePref('model').mode : 'mesh', transparency: 0.7, fog: 1,
                depth_from_a: 3, depth_len_a: 16, front_a: 11,     // depth (a residue in focus): fade from this far behind the centre over this length, cut this far in front
                context: 'faint',      // the model around a residue in focus: off / faint / normal (modelgeom CONTEXT)
                naBases: 'slab',       // the nucleotides' style (modelgeom NA_STYLE's names; nucleotides(): per residue)
                ribShown: null, ribCapN: 0, ribPos: null,    // the residues on the ribbon, its caps at the cuts, the ribbon's positions as drawn
                clip: 'off', clip_depth_a: 0, clip_thick_a: 10, clip_front_a: null, clip_back_a: null, nbr_a: 6, sel: -1, focused: -1, hover: -1, hoverXY: [0, 0], dead: false, extra: [],
                zone: {on: false, radius_a: 3, scope: 'model', chain: '', around: -1, n: 1}, mapRadius: opts.coot ? 15 : 0, centreSphere: false, back: [], zoneKey: '', zoneHead: null, zoneOn: false, zlo: [0, 0, 0], zhi: [0, 0, 0], prevBox: null, zoneMs: 0,
                resMask: new Uint8Array(nres), lig: new Uint8Array(nres), stats: {}, built: '', colKey: '', fogR: 0,
                edit: new Uint8Array(nres), rep: new Uint8Array(nres), mapHidden: false, marks: [], tug: null, pick: new Uint8Array(nres), pickRev: 0, pickCol: [255, 92, 205],   // pick: the selection's tint
                cart: null, selectionMark: 'tint', selOutline: [0.1, 1.0, 0.18], selRev: -1,   // layered display (display()), the selection's mark
                clip_anchor: null,       // a slab that stays where it is in the model (box units), not on the centre    // model editing (modeledit.js): residues in sticks, pins, the tug's line
                lines: {n: 0, ok: false, coming: false, width: 1.25, cue: 0.85, coot: [0.38, 0.62, 1.0], ms: 0},   // coming: the page's are on their way (linesComing)
                auto: {ok: false, n: 0, src: null, iso: null, shp: '', cap: 0, made: 0, box: null}};   // Coot's mesh (modelmap.js gives the segments)
    if (opts.cartoon && opts.cartoon.key != null) st.cartoonKey = opts.cartoon.key;    // (setCartoon of the same: nothing to make)
    instReady = true;
    // ------------------------------------------------------------------ buffers
    const vaoCap = gl.createVertexArray(), vaoCapAll = gl.createVertexArray(), vaoMesh = gl.createVertexArray();
    const bBoxV = gl.createBuffer(), bBoxI = gl.createBuffer();
    const bGeo = gl.createBuffer(), bCol = gl.createBuffer(), bGeoAll = gl.createBuffer(), bColAll = gl.createBuffer();
    const bPos = gl.createBuffer(), bNrm = gl.createBuffer(), bRes = gl.createBuffer(), bIdx = gl.createBuffer(), bRibCol = gl.createBuffer();
    const setCapVao = (vao, geo, col) => {
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, bBoxV); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bBoxI);
      gl.bindBuffer(gl.ARRAY_BUFFER, geo);
      for (const [loc, size, off] of [[1, 3, 0], [2, 3, 12], [3, 3, 24]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 36, off); gl.vertexAttribDivisor(loc, 1); }
      gl.bindBuffer(gl.ARRAY_BUFFER, col);
      for (const [loc, off] of [[4, 0], [5, 4]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 4, gl.UNSIGNED_BYTE, true, 8, off); gl.vertexAttribDivisor(loc, 1); }
      gl.bindVertexArray(null);
    };
    gl.bindBuffer(gl.ARRAY_BUFFER, bBoxV); gl.bufferData(gl.ARRAY_BUFFER, BOX_V, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bBoxI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, BOX_I, gl.STATIC_DRAW);
    setCapVao(vaoCap, bGeo, bCol); setCapVao(vaoCapAll, bGeoAll, bColAll);
    gl.bindVertexArray(vaoMesh);
    gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferData(gl.ARRAY_BUFFER, rib.pos, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferData(gl.ARRAY_BUFFER, rib.nrm, gl.STATIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bRibCol); gl.bufferData(gl.ARRAY_BUFFER, rib.nv * 4, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bRes); gl.bufferData(gl.ARRAY_BUFFER, rib.res, gl.STATIC_DRAW); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, rib.idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    // shapes of the page's own (setShapes: the Studio's SNFG symbols): a triangle soup in the trace's voxels with its
    // normals, colours (RGBA bytes) and residues, drawn by the ribbon's program and traced with the ribbon's triangles
    const vaoShape = gl.createVertexArray(), bShP = gl.createBuffer(), bShN = gl.createBuffer(), bShC = gl.createBuffer(), bShR = gl.createBuffer();
    let shapes = {n: 0, pos: null, nrm: null, col: null, res: null};
    gl.bindVertexArray(vaoShape);
    for (const [loc, b, k, type, norm] of [[0, bShP, 3, gl.FLOAT, false], [1, bShN, 3, gl.FLOAT, false], [2, bShC, 4, gl.UNSIGNED_BYTE, true], [3, bShR, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 16, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, type, norm, 0, 0);
    }
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
    // the nucleotides' shapes (modelgeom nucleicGeometry: slabs, filled rings - a mesh drawn as the ribbon; tubes, rungs and
    // stubs - capsules of their own colours, drawn as the extra traces): made again when the atoms, the styles or the
    // cartoon change; shown residues and colours by their alpha / per draw (buildNuc)
    const vaoNuc = gl.createVertexArray(), bNuP = gl.createBuffer(), bNuN = gl.createBuffer(), bNuC = gl.createBuffer(), bNuR = gl.createBuffer(), bNuI = gl.createBuffer();
    gl.bindVertexArray(vaoNuc);
    for (const [loc, b, k, type, nm] of [[0, bNuP, 3, gl.FLOAT, false], [1, bNuN, 3, gl.FLOAT, false], [2, bNuC, 4, gl.UNSIGNED_BYTE, true], [3, bNuR, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 16, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, type, nm, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bNuI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, 12, gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    // the ribbon's caps where a residue in sticks cuts it (modelgeom ribbonCaps: made per focus, a few triangles)
    const vaoRibCap = gl.createVertexArray(), bRibCap = gl.createBuffer();
    gl.bindVertexArray(vaoRibCap);
    for (const [loc, b, size, ty, nm] of [[0, bPos, 3, gl.FLOAT, false], [1, bNrm, 3, gl.FLOAT, false], [2, bRibCol, 4, gl.UNSIGNED_BYTE, true], [3, bRes, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, ty, nm, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bRibCap); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, 12, gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    st.ribPos = rib.pos; st.ribNrm = rib.nrm; st.geoRev = 0; st.shapeRev = 0;
    // two revisions of what is drawn: geoRev - anything (shapes, colours, what is shown: the ray tracer's input), shapeRev -
    // the shapes alone (what casts the occlusion and the key light's shadow: positions, radii, what is shown). A rebuild
    // that gives the same arrays back (a change of the lights or the look restyles the scene: rebuildCaps, ribbonColours,
    // buildNuc again) moves neither, so the occlusion maps and the tracer's BVH are not made again for nothing; new
    // colours alone move geoRev (the tracer recolours its primitives: ensureBvh), not shapeRev (the occlusion stays)
    const shapeChanged = () => { st.shapeRev++; st.geoRev++; };
    const sameArr = G.sameArray;
    // a residue's point on the ribbon's centre line (voxels; null off the ribbon) - a tether's end: the cartoon's
    // anchor (rib.anchor, 9 per residue: point, tangent, side - studio-cartoon's ribbonAnchor) where the ribbon has
    // one, else its centre (rib.centre, 3 per residue)
    const pointOn = (R, r) => {
      if (G.ribbonAnchor && R.anchor) { const a = G.ribbonAnchor(R, r); return a && a.p && Number.isFinite(a.p[0]) ? a.p : null; }
      const A = R.anchor, C = R.centre;
      if (A && A.length >= 9 * (r + 1)) return Number.isFinite(A[9 * r]) ? [A[9 * r], A[9 * r + 1], A[9 * r + 2]] : null;
      return C && C.length >= 3 * (r + 1) && Number.isFinite(C[3 * r]) ? [C[3 * r], C[3 * r + 1], C[3 * r + 2]] : null;
    };
    // (between two frames of a motion - blendFrames mixing their ribbons - the point mixed as the ribbon is: on the last
    // made ribbon alone a tether's end stayed at that frame while its side chain moved on, by the whole motion)
    let ribMix = null;
    const ribPoint = r => {
      if (!ribMix) return pointOn(rib, r);
      const a = pointOn(ribMix.a, r), b = pointOn(ribMix.b, r), t = ribMix.t;
      return a && b ? [0, 1, 2].map(j => (1 - t) * a[j] + t * b[j]) : a || b;
    };
    let caps = {n: 0}, capsAll = null, extraCaps = {n: 0};
    const vaoEx = gl.createVertexArray(), bGeoEx = gl.createBuffer(), bColEx = gl.createBuffer(); setCapVao(vaoEx, bGeoEx, bColEx);
    const vaoNuCap = gl.createVertexArray(), bGeoNu = gl.createBuffer(), bColNu = gl.createBuffer(); setCapVao(vaoNuCap, bGeoNu, bColNu);
    // other structures (setOthers: the Structures panel, web/modelstructs.js + structpanel.js): a triangle soup (their ribbons;
    // as setShapes') and capsules (their sticks / C-alpha traces; radius in A) of their own, residue ids -1 (never picked),
    // drawn in every style of the page's own model, in its light and shadow, traced with it; not in the section view
    const vaoOt = gl.createVertexArray(), bOtP = gl.createBuffer(), bOtN = gl.createBuffer(), bOtC = gl.createBuffer(), bOtR = gl.createBuffer();
    gl.bindVertexArray(vaoOt);
    for (const [loc, b, k, type, nm] of [[0, bOtP, 3, gl.FLOAT, false], [1, bOtN, 3, gl.FLOAT, false], [2, bOtC, 4, gl.UNSIGNED_BYTE, true], [3, bOtR, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 16, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, type, nm, 0, 0);
    }
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
    const vaoOtCap = gl.createVertexArray(), bGeoOt = gl.createBuffer(), bColOt = gl.createBuffer(); setCapVao(vaoOtCap, bGeoOt, bColOt);
    let others = {n: 0, pos: null, nrm: null, col: null}, otherCaps = {n: 0, geo: null, col: null};
    let nuc = null, nucKey = '', nucCaps = {n: 0, geo: null, col: null}, nucT = null;
    // Coot's mesh: one quad per segment (instanced): corner (t along, side)
    const vaoLine = gl.createVertexArray(), bLineQ = gl.createBuffer(), bLineS = gl.createBuffer();
    const vaoAuto = gl.createVertexArray(), bAutoS = gl.createBuffer();     // (the shown map's own lines: autoLines)
    gl.bindVertexArray(vaoLine);
    gl.bindBuffer(gl.ARRAY_BUFFER, bLineQ); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 0, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bLineS); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.DYNAMIC_DRAW);
    for (const [loc, off] of [[1, 0], [2, 12]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, off); gl.vertexAttribDivisor(loc, 1); }
    gl.bindVertexArray(vaoAuto);
    gl.bindBuffer(gl.ARRAY_BUFFER, bLineQ); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bAutoS); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW);
    for (const [loc, off] of [[1, 0], [2, 12]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, off); gl.vertexAttribDivisor(loc, 1); }
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
    // more meshes over the view (modelmap.js: a second map, the difference map's + / - levels): each its own segments and
    // colour, drawn in the main mesh's pass (the map radius' sphere, occluded by the model)
    const meshLayers = new Map();                      // id -> {vao, buf, n, col}
    const layerOf = id => {
      let L = meshLayers.get(id); if (L) return L;
      L = {vao: gl.createVertexArray(), buf: gl.createBuffer(), n: 0, col: [1, 1, 1], traced: true};
      gl.bindVertexArray(L.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, bLineQ); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, L.buf); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.DYNAMIC_DRAW);
      for (const [loc, off] of [[1, 0], [2, 12]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, off); gl.vertexAttribDivisor(loc, 1); }
      gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      meshLayers.set(id, L); return L;
    };
    const layersN = () => { let k = 0; for (const L of meshLayers.values()) k += L.n; return k; };
    // the picture shown is the path tracer's (a layer whose map it traces as a surface is not drawn over it)
    const tracedNow = () => { const R = viewer.raytrace; return !!(R && R.active); };

    // ------------------------------------------------------------------ colours
    let resCol = null;
    const elemCol = {};
    const elemRGB = e => { const k = String(e).toUpperCase(); return elemCol[k] || (elemCol[k] = G.hex(G.ELEM[k] || '#d080d0')); };
    function colours() {
      const own = st.colorBy === 'custom' && st.custom && st.custom.length === 3 * nres;      // customColors (interfaces.js)
      const key = (own ? `custom:${st.customRev}` : st.colorBy) + `|${st.pickRev}`;
      if (st.colKey !== key) {
        resCol = own ? st.custom : G.residueColors(T, st.colorBy, null, G.rangeOf(R, st.colorBy)); st.colKey = key;
        // the selection: its residues mostly the selection's colour - not by chain / element (otherwise the chosen
        // range turned pink, no longer its chain's colour): there it keeps its colours and is drawn with the rim instead
        if (st.selectionMark !== 'outline' && st.pick.some(v => v) && !['chain', 'element'].includes(st.colorBy)) {
          resCol = Uint8Array.from(resCol); const c = st.pickCol;
          for (let r = 0; r < nres; r++) if (st.pick[r]) for (let k = 0; k < 3; k++) resCol[3 * r + k] = Math.round(0.25 * resCol[3 * r + k] + 0.75 * c[k]);
        }
      }
    }
    // the model around a residue in focus: the residues in sticks (the zone around the chosen residue, the ones being edited),
    // per atom 1 = context (drawn greyed, thinner, by the strength chosen: modelgeom CONTEXT)
    function ctxFlags() {
      const c = G.contextOf(st.context), on = st.sel >= 0, stick = new Uint8Array(nres), cx = new Uint8Array(n);
      for (let r = 0; r < nres; r++) stick[r] = (on && st.resMask[r]) || st.edit[r] || (!st.cart && st.rep[r] && st.rep[r] < 4) ? 1 : 0;   // (layered: atoms never cut the cartoon)
      if (on) for (let i = 0; i < n; i++) cx[i] = stick[res[i]] ? 0 : 1;
      return {c, on, stick, cx, hide: on && !c.show};
    }
    // each end: its atom's element, carbons the residue's colour; alpha 255, 128 the chosen residue (its rim), 64 the context.
    // part 4 (a bridge's ribbon half, modelgeom bridges): the ribbon's residue colour at both ends
    function fillCapColours(list, F) {
      const out = new Uint8Array(8 * list.n), elementMode = st.colorBy === 'element', P = list.part, g = list.geo;
      // (atoms 'residue', set: every atom of a residue of more than one atom in its residue's colour - an illustration's
      // sticks in their chain's colour; ions keep their element's)
      const own = st.atoms === 'residue' && !elementMode;
      const AC = st.atomCol && st.atomCol.length === 4 * n ? st.atomCol : null;   // (atomColors: the page's own per atom)
      const colOf = a => {
        if (AC && AC[4 * a + 3]) return [AC[4 * a], AC[4 * a + 1], AC[4 * a + 2]];
        const e = String(T.element[a]).toUpperCase(), r = res[a];
        if (own && by.start[r + 1] - by.start[r] > 1) return [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]];
        if (e === 'C') return view.look().carbon && st.colorBy === 'chain' ? view.look().carbon : elementMode ? elemRGB('C') : [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]];
        return elemRGB(e);
      };
      const rimPick = ['chain', 'element'].includes(st.colorBy);      // (a selection by chain / element: the rim, not a tint)
      const mark = st.selectionMark !== 'outline';     // (outline: the selection keeps its colours, marked around it)
      const flag = a => mark && (res[a] === st.sel || (rimPick && st.pick[res[a]])) ? 128 : F && F.cx[a] ? 64 : 255;
      const put = (o, c, f) => { out[o] = c[0]; out[o + 1] = c[1]; out[o + 2] = c[2]; out[o + 3] = f; };
      for (let k = 0; k < list.n; k++) {
        const pk = P ? P[k] : 0, a = list.a0[k], b = list.a1[k];
        if (pk === 4) {
          const r = g[9 * k + 7], c = [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]], f = F && F.on ? 64 : 255;
          put(8 * k, c, f); put(8 * k + 4, c, f); continue;
        }
        const e0 = pk === 2 ? b : a, e1 = pk === 1 || pk === 3 ? a : b;
        put(8 * k, colOf(e0), flag(e0)); put(8 * k + 4, colOf(e1), flag(e1));
      }
      return out;
    }
    // capsules' ends from the atoms as they are (and the ribbon as drawn: a bridge's end, parts 3 / 4)
    function capGeo(c) {
      const g = c.geo, a0 = c.a0, a1 = c.a1, P = c.part, RP = st.ribPos;
      for (let k = 0; k < c.n; k++) {
        const o = 9 * k, pk = P ? P[k] : 0, p = 3 * a0[k];
        if (pk === 5) {                              // (a tether: the C-alpha to its residue's point on the ribbon)
          const e = ribPoint(res[a0[k]]);
          for (let j = 0; j < 3; j++) { g[o + j] = X[p + j]; g[o + 3 + j] = e ? e[j] : X[p + j]; }
          continue;
        }
        const q = 3 * a1[k], B = pk >= 3 ? RP : X;
        for (let j = 0; j < 3; j++) {
          const xa = X[p + j], xb = B[q + j], m = 0.5 * (xa + xb);
          g[o + j] = pk === 2 || pk === 4 ? m : xa; g[o + 3 + j] = pk === 1 || pk === 3 ? m : xb;
        }
      }
    }
    function joinCaps(list) {
      const N = list.reduce((s_, c) => s_ + c.n, 0), out = {n: N, geo: new Float32Array(9 * N), a0: new Int32Array(N), a1: new Int32Array(N), part: new Int8Array(N)};
      let k = 0;
      for (const c of list) { out.geo.set(c.geo.subarray(0, 9 * c.n), 9 * k); out.a0.set(c.a0, k); out.a1.set(c.a1, k); if (c.part) out.part.set(c.part, k); k += c.n; }
      return out;
    }
    let ribColsFor = null, ribAll = -1, ribResCol = null;   // (the last ribbonColours' ribbon, its all-shown flag and colours)
    function ribbonColours() {
      const out = new Uint8Array(rib.nv * 4), F = ctxFlags(), shown = new Uint8Array(nres);
      const greyCtx = F.on && F.c.sticks;           // (context grey sticks: no ribbon at all while a residue is in focus)
      for (let r = 0; r < nres; r++) shown[r] = st.mode === 'ribbon' && !F.stick[r] && !F.hide && !greyCtx && (st.cart ? st.cart[r] : st.rep[r] !== 4) ? 1 : 0;   // the residues in sticks are off the ribbon (layered: its own cartoon flag)
      if (SEG && !kfList) {                         // (instances: the copies drawn so now, else the ribbon made again for them)
        const plan = instPlan(shown, F);
        if (instKey(plan) !== instBuilt && !instRebuilding) {
          if (plan) instUse = plan;
          instRebuilding = true; try { rebuildRibbon(); } finally { instRebuilding = false; }
          return;
        }
        if (instBuilt) instColours(shown);
      }
      const rr = rib.res;
      for (let v = 0; v < rib.nv; v++) {
        const r = rr[v];
        out[4 * v] = resCol[3 * r]; out[4 * v + 1] = resCol[3 * r + 1]; out[4 * v + 2] = resCol[3 * r + 2];
        out[4 * v + 3] = (st.mode !== 'ribbon' && !greyCtx) || shown[r] ? 255 : 0;
      }
      // (the modern cartoon's blended colours, modelgeom ribbon mix: a vertex's colour that far toward a neighbour's)
      const X = rib.mix;
      if (X && X.length) for (let k = 0; k + 2 < X.length; k += 3) {
        const v = X[k], r2 = X[k + 1], w = X[k + 2];
        for (let c = 0; c < 3; c++) out[4 * v + c] = Math.round(out[4 * v + c] + (resCol[3 * r2 + c] - out[4 * v + c]) * w);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, bRibCol); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      const capIdx = st.mode === 'ribbon' ? G.ribbonCaps(rib, shown) : new Uint32Array(0);
      gl.bindVertexArray(vaoRibCap); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bRibCap);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, capIdx.length ? capIdx : new Uint32Array(3), gl.DYNAMIC_DRAW);
      gl.bindVertexArray(null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      // (the ribbon's alpha - what the occlusion's ribbon pass draws - follows from the ribbon, shown and the all-shown
      // flag; its colours and the instances' from resCol)
      const all = (st.mode !== 'ribbon' && !greyCtx) ? 1 : 0;
      const shapeSame = ribColsFor === rib && ribAll === all && sameArr(st.ribShown, shown);
      const colSame = shapeSame && sameArr(st.ribCol, out) && sameArr(ribResCol, resCol);
      ribColsFor = rib; ribAll = all; ribResCol = colSame ? ribResCol : Uint8Array.from(resCol);
      st.ribCapN = capIdx.length; st.ribShown = shown; st.ribCol = out; st.ribCapIdx = capIdx;
      if (!shapeSame) shapeChanged(); else if (!colSame) st.geoRev++;
    }
    // what is drawn as capsules for the present state
    function atomMask(F) {
      const m = new Uint8Array(n), NR = st.mode === 'ribbon' ? naRung() : null;
      let NT0;                                      // (naInfo once per mask: asked per nucleic atom, a ribosome's open froze 21 s)
      // layered (display()): the residues whose atoms are shown on a drawn cartoon leave their backbone to it
      let BL = null;
      if (st.cart && st.ribShown) {
        const show = new Uint8Array(nres); for (let r = 0; r < nres; r++) show[r] = st.rep[r] && st.rep[r] < 4 && !st.edit[r] ? 1 : 0;
        BL = G.backboneLeft(T, kinds, show, st.ribShown, by, st.keepBB);
      }
      st.bbLeft = BL;
      for (let i = 0; i < n; i++) {
        const r = res[i], k = kinds[r];
        if (F.hide && F.cx[i]) continue;              // context off: the focus alone
        if (st.rep[r] === 4 && !st.edit[r]) continue;   // (reps: hidden; layered: the atoms alone)
        if (st.rep[r]) { m[i] = BL && BL.hide[i] ? 0 : 1; continue; }
        if (k === G.WATER) { m[i] = st.waters ? 1 : 0; continue; }
        if (F.stick[r]) { m[i] = 1; continue; }
        if (k === G.ION || k === G.LIGAND || k === G.SUGAR) { m[i] = st.ligands || st.lig[r] ? 1 : 0; continue; }   // (st.lig: gone to - reveal())
        if (st.mode === 'sticks' || (F.on && F.c.sticks)) m[i] = 1;    // (context grey sticks: every residue's atoms)
        else if (st.mode === 'ribbon' && k === G.NUCLEIC) {
          // the bases on the tube: none of a nucleotide's atoms in a shape's style (slab, ladder ...: buildNuc draws it);
          // else its sugar and base (sticks, fill), or the rung where one was made (the old Illustrative rungs)
          const c = naCode(r), NT = NR ? (NT0 === undefined ? (NT0 = naInfo()) : NT0) : null, q = NT ? NT.of[r] : -1;
          if (q >= 0 && NT.ok[q] && NA_ATOMLESS.has(c)) continue;
          m[i] = NR && (NR.bb[i] || (c === G.NA_STYLE.rungs && NR.rung[r])) ? 0 : 1;
        }
      }
      return m;
    }
    // a nucleotide's style (modelgeom NA_STYLE): the page's per residue (nucleotides(): Studio's spec), else the view's
    // (naBases: slab by default - sticks in earlier versions; Studio scenes saved then keep theirs)
    const NA_ATOMLESS = new Set([G.NA_STYLE.slab, G.NA_STYLE.rings, G.NA_STYLE.ladder, G.NA_STYLE.stubs, G.NA_STYLE.off]);
    const naCode = r => (st.naStyle && st.naStyle[r]) || G.NA_STYLE[st.naBases] || G.NA_STYLE.sticks;
    const naHas = new WeakMap();                    // (kinds -> any nucleic residue: one scan per trace)
    const naInfo = () => {
      let h = naHas.get(kinds); if (h === undefined) naHas.set(kinds, h = kinds.some(k => k === G.NUCLEIC));
      return h ? G.nucleotides(T, kinds) : null;
    };
    // a nucleotide on the tube (atom names known: Studio, the editor): its sugar and base as sticks, the phosphate and
    // the backbone the tube already draws left out, and one rung from the tube's point (the P) to the sugar's C4' - the
    // tube and its bases read as a ladder; before (and without names) every atom of the backbone was drawn beside the
    // tube, a thicket of thin sticks with an outline each
    const NA_BB = new Set(['P', 'OP1', 'OP2', 'OP3', 'O1P', 'O2P', 'O3P', "O5'", "C5'", "O3'"]);
    // a page's stick thickness (stickScale: 0 .. 4, 1 the default; 0 no sticks)
    const stickK = () => (Number.isFinite(st.stickScale) ? Math.max(0, Math.min(4, st.stickScale)) : 1);
    let naKey = null, naVal = null;
    const naRung = () => {                         // (made again for a new trace, or once its names arrive)
      const key = G.atomNames(T) || T;
      if (key !== naKey) { naKey = key; naVal = naRungOf(); }
      return naVal;
    };
    function naRungOf() {
      const names = G.atomNames(T);
      if (!names || !kinds.some(k => k === G.NUCLEIC)) return null;
      // (a purine by its atoms, not its name - modified ones too: N9 with N7 or C8; its rung to N1, the pairing face;
      // a pyrimidine's to N3. Each residue's atoms read once)
      const bb = new Uint8Array(n), pairs = [], P = new Map(), C4 = new Map(), N1 = new Map(), N3 = new Map(), ladder = [];
      const nres0 = ((T.residues || {}).key || []).length, flags = new Uint8Array(nres0), rung = new Uint8Array(nres0);   // flags: 1 N9, 2 N7 / C8
      for (let i = 0; i < n; i++) {
        const r = res[i];
        if (kinds[r] !== G.NUCLEIC) continue;
        const nm = String(names[i]).trim().replace(/\*/g, "'").toUpperCase();
        if (NA_BB.has(nm)) bb[i] = 1;
        if (nm === 'P') P.set(r, i); else if (nm === "C4'") C4.set(r, i);
        else if (nm === 'N1') N1.set(r, i); else if (nm === 'N3') N3.set(r, i);
        else if (nm === 'N9') flags[r] |= 1; else if (nm === 'N7' || nm === 'C8') flags[r] |= 2;
      }
      for (const [r, p] of P) if (C4.has(r)) pairs.push(p, C4.get(r));
      const tips = new Set([...N1.keys(), ...N3.keys()]);
      for (const r of tips) {
        const b = flags[r] === 3 ? N1.get(r) : N3.get(r), a = P.has(r) ? P.get(r) : C4.get(r);
        if (a != null && b != null) { ladder.push(a, b); rung[r] = 1; }
      }
      return pairs.length || ladder.length ? {bb, pairs, ladder, rung} : null;
    }
    // the capsules for the present state. With a residue in focus the residues around it are sticks at full colour and the
    // rest is context in the mode's own representation (sticks, ribbon, C-alpha trace), greyed / thinner by the strength
    // (CONTEXT); a bond from the focus to the context is two halves, each in its own atom's style; the ribbon runs into the
    // zone's sticks by a bridge (modelgeom bridges) to its cap; nothing is drawn twice (the trace leaves out the pairs
    // inside the zone, whose own backbone joins them)
    function rebuildCaps() {
      const prev = caps;                            // (the capsules before: the same ones again move no revision)
      colours();
      ribbonColours();                              // (first: the layered display's atoms follow the cartoon as drawn)
      const F = ctxFlags(), m = atomMask(F), sR = 0.17 * stickK(), k = F.on ? F.c.scale : 1;
      const side = {side: F.cx, sideR: [sR, sR * k], soloK: [1, k]};
      if (st.mode === 'trace') {                    // the C-alpha / P trace as thin sticks
        const pairs = [], stk = F.stick;
        for (const seg of G.segments(T)) for (let j = 1; j < seg.length; j++) {
          const a = seg[j - 1], b = seg[j], sa = stk[res[a]], sb = stk[res[b]];
          if (sa && sb) continue;                   // both in sticks: their own backbone joins them
          if (F.hide) continue;                     // context off
          pairs.push(a, b);
        }
        const a = G.sticks(T, m, kinds, side);
        const tr = new Uint8Array(n), lone = new Uint8Array(n), tside = new Uint8Array(n);
        for (const i of T.ca || []) { tr[i] = 1; lone[i] = stk[res[i]] || F.hide ? 0 : 1; tside[i] = stk[res[i]] ? 0 : 1; }
        const parts = [a];
        if (pairs.length || lone.some(v => v)) parts.push(G.sticks(T, tr, kinds, {bonds: pairs.length ? pairs : [-1, -1], stickR: 0.35, soloR: 0.35, side: tside, sideR: [sR, 0.35 * k], soloK: [1, k], lone}));
        caps = parts.length > 1 ? joinCaps(parts) : a; caps.tracePairs = pairs.length / 2;
      } else if (st.mode === 'off') caps = {n: 0, geo: new Float32Array(0), a0: new Int32Array(0), a1: new Int32Array(0), part: new Int8Array(0)};
      else {
        caps = G.sticks(T, m, kinds, side);
        const NR = st.mode === 'ribbon' ? naRung() : null;
        if (NR) {                                    // the rungs: the tube's P to the drawn sugar's C4' (naRung)
          const pr = [], mk = new Uint8Array(n);
          for (let j = 0; j + 1 < NR.pairs.length; j += 2) {
            const p = NR.pairs[j], c = NR.pairs[j + 1];
            if (m[c] && !m[p] && st.ribShown && st.ribShown[res[p]]) { pr.push(p, c); mk[p] = mk[c] = 1; }
          }
          if (pr.length) caps = joinCaps([caps, G.sticks(T, mk, kinds, Object.assign({bonds: pr, lone: new Uint8Array(n)}, side))]);
          // style rungs (the earlier Illustrative preset's): one rung per nucleotide, the tube's P to the base's inner N (N1 of a purine, N3
          // of a pyrimidine), thicker than a stick - the bases read as a ladder, not a thicket of rings
          if (NR.ladder.length && (st.naStyle || st.naBases === 'rungs')) {
            const lr = [], lk = new Uint8Array(n);
            for (let j = 0; j + 1 < NR.ladder.length; j += 2) {
              const p = NR.ladder[j], b = NR.ladder[j + 1];
              if (naCode(res[p]) !== G.NA_STYLE.rungs || st.rep[res[p]] || (st.ribShown && !st.ribShown[res[p]])) continue;
              lr.push(p, b); lk[p] = lk[b] = 1;
            }
            const rr = 0.42 * stickK();
            if (lr.length) caps = joinCaps([caps, G.sticks(T, lk, kinds, Object.assign({}, side, {bonds: lr, lone: new Uint8Array(n), stickR: rr, sideR: [rr, rr * k]}))]);
            st.stats.ladder_rungs = lr.length / 2;
            let kept = 0; for (let r = 0; r < nres; r++) if (kinds[r] === G.NUCLEIC && naCode(r) === G.NA_STYLE.rungs && !NR.rung[r] && !st.rep[r]) kept++;
            st.stats.ladder_kept = kept;                 // (nucleotides without a rung: in their sticks)
          }
        }
        // layered: each side chain left on the cartoon tethered to its residue's point on the ribbon (a stick from the
        // centre line to the C-alpha, where smoothing moved the ribbon off it: strands, tube helices)
        const BL = st.bbLeft;
        if (BL && BL.tethers.length) {
          const tt = [], ap = T.apix || 1;
          for (let j = 0; j + 1 < BL.tethers.length; j += 2) {
            const a = BL.tethers[j], r = BL.tethers[j + 1];
            const e = m[a] ? ribPoint(r) : null;
            if (!e) continue;
            const d = Math.hypot(X[3 * a] - e[0], X[3 * a + 1] - e[1], X[3 * a + 2] - e[2]) * ap;
            if (d > 0.05) tt.push(a);
          }
          if (tt.length) {
            const tq = {n: tt.length, geo: new Float32Array(9 * tt.length), a0: Int32Array.from(tt), a1: Int32Array.from(tt), part: new Int8Array(tt.length).fill(5)};
            tt.forEach((a, j) => { tq.geo[9 * j + 6] = F.cx[a] ? sR * k : sR; tq.geo[9 * j + 7] = tq.geo[9 * j + 8] = res[a]; });
            capGeo(tq); caps = joinCaps([caps, tq]);
          }
          st.stats.tethers = tt.length;
        } else st.stats.tethers = 0;
        if (st.mode === 'ribbon' && st.ribShown) {   // the ribbon into the zone's sticks: half a stick each side of the cap's centre
          // (layered: the residues whose cartoon is hidden and atoms shown - their full backbone - join it too)
          let SB = F.stick;
          if (st.cart) { SB = Uint8Array.from(F.stick); for (let r = 0; r < nres; r++) if (!st.ribShown[r] && st.rep[r] && st.rep[r] < 4) SB[r] = 1; }
          const B = G.bridges(T, rib, st.ribShown, SB);
          if (B.length) {
            const nb = B.length / 3, br = {n: 2 * nb, geo: new Float32Array(18 * nb), a0: new Int32Array(2 * nb), a1: new Int32Array(2 * nb), part: new Int8Array(2 * nb)};
            for (let j = 0; j < nb; j++) {
              const at = B[3 * j], v = B[3 * j + 1], rr = B[3 * j + 2];
              for (let h = 0; h < 2; h++) {
                const q = 2 * j + h; br.a0[q] = at; br.a1[q] = v; br.part[q] = 3 + h;
                br.geo[9 * q + 6] = h ? sR * k : sR; br.geo[9 * q + 7] = br.geo[9 * q + 8] = h ? rr : res[at];
              }
            }
            capGeo(br); caps = joinCaps([caps, br]); caps.bridges = nb;
          }
        }
      }
      if (st.mode !== 'off' && st.mode !== 'trace') caps = repCaps(caps, m);
      if (st.sel >= 0 && st.selectionMark !== 'outline') for (let j = 0; j < caps.n; j++) if (res[caps.a0[j]] === st.sel && caps.part[j] !== 4) caps.geo[9 * j + 6] *= 1.35;
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeo); gl.bufferData(gl.ARRAY_BUFFER, caps.geo, gl.DYNAMIC_DRAW);
      caps.col = fillCapColours(caps, F);
      const capShape = prev && prev.n === caps.n && sameArr(prev.geo, caps.geo);
      if (!capShape) shapeChanged(); else if (!sameArr(prev.col, caps.col)) st.geoRev++;
      gl.bindBuffer(gl.ARRAY_BUFFER, bCol); gl.bufferData(gl.ARRAY_BUFFER, caps.col, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      buildNuc(F);
      if (capsAll) buildAll();
      st.stats.capsules = caps.n; st.stats.bridges = caps.bridges || 0; st.stats.ribbon_caps = st.ribCapN / 3; st.stats.trace_pairs = caps.tracePairs || 0;
    }
    // reps 2 / 3 (ball-and-stick, spheres): a ball on every atom drawn (0.25 x / 1 x its van der Waals radius); spheres
    // keep no bonds of their own
    const VDW_R = {H: 1.1, C: 1.7, N: 1.55, O: 1.52, S: 1.8, P: 1.8, SE: 1.9, F: 1.47, CL: 1.75, BR: 1.85, I: 1.98, MG: 1.73, ZN: 1.39, FE: 1.94, CA: 2.31, NA: 2.27, K: 2.75, MN: 1.97};
    function repCaps(c, m) {
      let any = false;
      for (let r = 0; r < nres && !any; r++) any = st.rep[r] === 2 || st.rep[r] === 3;
      if (!any) return c;
      const keep = [];
      for (let j = 0; j < c.n; j++) {
        const pk = c.part[j];
        if (pk < 3 && (st.rep[res[c.a0[j]]] === 3 || st.rep[res[c.a1[j]]] === 3)) continue;
        if (pk < 3 && c.a0[j] === c.a1[j] && st.rep[res[c.a0[j]]] === 2) continue;      // (its ball below)
        keep.push(j);
      }
      const balls = [];
      for (let i = 0; i < n; i++) { const q = st.rep[res[i]]; if ((q === 2 || q === 3) && m[i]) balls.push(i); }
      const N = keep.length + balls.length, out = {n: N, geo: new Float32Array(9 * N), a0: new Int32Array(N), a1: new Int32Array(N), part: new Int8Array(N), bridges: c.bridges, tracePairs: c.tracePairs};
      keep.forEach((j, k) => { out.geo.set(c.geo.subarray(9 * j, 9 * j + 9), 9 * k); out.a0[k] = c.a0[j]; out.a1[k] = c.a1[j]; out.part[k] = c.part[j]; });
      balls.forEach((i, b) => {
        const k = keep.length + b, o = 9 * k, v = VDW_R[String(T.element[i]).toUpperCase()] || 1.7;
        for (let a = 0; a < 3; a++) out.geo[o + a] = out.geo[o + 3 + a] = X[3 * i + a];
        out.geo[o + 6] = (st.rep[res[i]] === 3 ? v : 0.25 * v) * (st.radScale ? st.radScale[res[i]] : 1); out.geo[o + 7] = out.geo[o + 8] = res[i];
        out.a0[k] = out.a1[k] = i;
      });
      return out;
    }
    // the section's atoms: every one but waters (unless asked), whatever the mode; culled to the slab in the vertex shader
    function buildAll() {
      colours();
      const m = new Uint8Array(n), F = ctxFlags(), k_ = F.on ? F.c.scale : 1;
      for (let i = 0; i < n; i++) { const k = kinds[res[i]]; m[i] = F.hide && F.cx[i] ? 0 : k === G.WATER ? (st.waters ? 1 : 0) : (k === G.PROTEIN || k === G.NUCLEIC || st.ligands || st.lig[res[i]] || st.resMask[res[i]] || st.edit[res[i]]) ? 1 : 0; }
      const side = {side: F.cx, sideR: [0.17, 0.17 * k_], soloK: [1, k_]};
      capsAll = T.bonds && T.bonds.length ? G.sticks(T, m, kinds, side) : G.sticks(T, m, kinds, Object.assign(side, {bonds: [-1, -1], soloR: 0.45}));   // no bonds over 120k atoms: atoms as spheres
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeoAll); gl.bufferData(gl.ARRAY_BUFFER, capsAll.geo, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bColAll); gl.bufferData(gl.ARRAY_BUFFER, fillCapColours(capsAll, F), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
    function rebuildExtra() {
      const list = st.extra || [], geo = [], col = [];
      for (const e of list) {
        const P = e.xyz || [], c = G.hex(e.color || '#ffffff');
        let last = null;
        for (let k = 0; k + 2 < P.length; k += 3) {
          if (P[k] == null) { last = null; continue; }
          if (last) { geo.push(last[0], last[1], last[2], P[k], P[k + 1], P[k + 2], 0.6, -1, -1); col.push(c[0], c[1], c[2], 255, c[0], c[1], c[2], 255); }
          last = [P[k], P[k + 1], P[k + 2]];
        }
      }
      const prev = extraCaps;
      extraCaps = {n: geo.length / 9, geo: new Float32Array(geo), col: new Uint8Array(col)};
      if (!sameArr(prev && prev.geo, extraCaps.geo)) shapeChanged(); else if (!sameArr(prev.col, extraCaps.col)) st.geoRev++;
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeoEx); gl.bufferData(gl.ARRAY_BUFFER, extraCaps.geo, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bColEx); gl.bufferData(gl.ARRAY_BUFFER, extraCaps.col, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
    // the nucleotides' shapes (modelgeom nucleicGeometry) for the present state: the mesh and capsules made again when the
    // atoms, the styles, the cartoon's tube or the trace change (a 70S ribosome's 4,600 nucleotides: stats.nucleic.ms);
    // then each residue shown or not (on the ribbon, not in sticks or another representation), its colour (the page's
    // nucleotide colour - by base - or the residue's) and the context's alpha
    const tubeOf = r => {
      const sh = cartoonShape;
      if (!sh) return G.CARTOON.nucleic;
      const q = sh.styles ? sh.styles[sh.of ? sh.of[r] || 0 : 0] || sh.styles[0] : sh;
      return (q && q.nucleic) || G.CARTOON.nucleic;
    };
    function buildNuc(F) {
      const NT = st.mode === 'ribbon' ? naInfo() : null;
      const any = NT && NT.n && NT.ok.some(v => v);
      if (!any) {
        if (nuc) { nuc = null; nucKey = ''; nucCaps = {n: 0, geo: null, col: null}; st.stats.nucleic = null; shapeChanged(); }
        return;
      }
      if (nucT !== T) { nucT = T; nucKey = ''; }
      const thickK = st.naThick && typeof st.naThick !== 'number' ? k => st.naThick[NT.res[k]] : st.naThick || 1.0;   // (per residue: naRev keys it)
      const key = [st.xyzRev, st.naRev || 0, st.naBases, typeof thickK === 'number' ? thickK : 'r', st.cartoonKey || '', software].join('|');
      const prevNuc = nuc, prevCol = st.nucCol, prevCaps = nucCaps;
      if (key !== nucKey) {
        const t0 = performance.now();
        nuc = G.nucleicGeometry(T, NT, k => naCode(NT.res[k]), {tube: tubeOf, thick: thickK, software});
        const M = nuc.mesh;
        if (M.ni) {
          for (const [b, a] of [[bNuP, M.pos], [bNuN, M.nrm], [bNuR, M.res]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); }
          gl.bindBuffer(gl.ARRAY_BUFFER, bNuC); gl.bufferData(gl.ARRAY_BUFFER, 4 * M.nv, gl.DYNAMIC_DRAW);
          gl.bindVertexArray(vaoNuc); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bNuI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, M.idx, gl.DYNAMIC_DRAW); gl.bindVertexArray(null);
          gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
        }
        nucKey = key; nuc.buildMs = performance.now() - t0; st.stats.nucleic_builds = (st.stats.nucleic_builds || 0) + 1;
      }
      // shown: on the ribbon (not in sticks, not hidden, not in focus's zone) and no representation of the page's own
      const shown = r => !!(st.ribShown && st.ribShown[r]) && !st.rep[r];
      const NC = st.naCol && st.naCol.length === 4 * nres ? st.naCol : null;
      const colOf = r => (NC && NC[4 * r + 3] ? [NC[4 * r], NC[4 * r + 1], NC[4 * r + 2]] : [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]]);
      const M = nuc.mesh;
      if (M.ni) {
        const out = new Uint8Array(4 * M.nv); let lastR = -1, c = null, a = 0;
        for (let v = 0; v < M.nv; v++) {
          const r = M.res[v];
          if (r !== lastR) { lastR = r; c = colOf(r); a = shown(r) ? 255 : 0; }
          out[4 * v] = c[0]; out[4 * v + 1] = c[1]; out[4 * v + 2] = c[2]; out[4 * v + 3] = a;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, bNuC); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        st.nucCol = out;
      }
      const rimPick = ['chain', 'element'].includes(st.colorBy), C = nuc.caps, keep = [];
      for (let j = 0; j < C.n; j++) if (shown(C.geo[9 * j + 7])) keep.push(j);
      const geo = new Float32Array(9 * keep.length), col = new Uint8Array(8 * keep.length);
      keep.forEach((j, q) => {
        geo.set(C.geo.subarray(9 * j, 9 * j + 9), 9 * q);
        const r = C.geo[9 * j + 7], c = colOf(r), f = rimPick && st.pick[r] ? 128 : F && F.on ? 64 : 255;
        col[8 * q] = col[8 * q + 4] = c[0]; col[8 * q + 1] = col[8 * q + 5] = c[1]; col[8 * q + 2] = col[8 * q + 6] = c[2]; col[8 * q + 3] = col[8 * q + 7] = f;
      });
      nucCaps = {n: keep.length, geo, col};
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeoNu); gl.bufferData(gl.ARRAY_BUFFER, geo.length ? geo : new Float32Array(9), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bColNu); gl.bufferData(gl.ARRAY_BUFFER, col.length ? col : new Uint8Array(8), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      // (the slabs' alpha is what the occlusion's pass draws of them; a mesh made again is new shapes)
      const nucShape = nuc === prevNuc && sameArr(prevCaps && prevCaps.geo, geo) && (!M.ni || G.sameAlpha(prevCol, st.nucCol));
      if (!nucShape) shapeChanged(); else if (!(sameArr(prevCaps.col, col) && (!M.ni || sameArr(prevCol, st.nucCol)))) st.geoRev++;
      st.stats.nucleic = Object.assign({}, nuc.stats, {ms: +(nuc.buildMs || 0).toFixed(1), geometry_ms: +nuc.stats.ms.toFixed(1), capsules_shown: keep.length});
    }
    // a cartoon's preview while a slider is dragged: as fine as a ribbon can be made in about a frame (1BRS-sized: the
    // full ribbon; 110,000 residues, node: the full ribbon 542 ms, sub 2 x ring 8 247 ms, sub 1 x ring 4 115 ms)
    let cartoonLod = null;
    const previewLod = () => (nres > 30000 ? {sub: 1, ring: 4, preview: true} : nres > 3000 ? {sub: 2, ring: 8, preview: true} : null);
    function rebuildRibbon() {                      // atoms moved (an accepted edit): the ribbon made again
      ribMix = null; kfShown = null; kfMesh = -1; st.stats.ribbon_builds = (st.stats.ribbon_builds || 0) + 1;
      const t0 = performance.now(), r = buildRib(cartoonLod || lod);
      st.stats.ribbon_rebuild_ms = +(performance.now() - t0).toFixed(1); st.stats.ribbon_rebuild_triangles = r.ni / 3;
      showRibbon(r);
    }
    function showRibbon(r) {                        // a ribbon into the buffers (blendFrames: one made before)
      rib = r; ribSides = r.sides || null; st.ribPos = rib.pos; st.ribNrm = rib.nrm; shapeChanged();
      gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferData(gl.ARRAY_BUFFER, rib.pos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferData(gl.ARRAY_BUFFER, rib.nrm, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bRes); gl.bufferData(gl.ARRAY_BUFFER, rib.res, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bRibCol); gl.bufferData(gl.ARRAY_BUFFER, rib.nv * 4, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindVertexArray(vaoMesh); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, rib.idx, gl.STATIC_DRAW); gl.bindVertexArray(null);
      ribbonColours();
      if (caps.bridges || st.cart) rebuildCaps();   // (a bridge ends on a vertex of the ribbon it was made for; a tether on its centre)
    }
    Object.assign(view, {viewer, mapCanvas, opts, gl, vst, software, warm, program, pCap, pMesh, pComp, pAA, pLine,
      pCopy, selOutlineOn, selOutlinePass, lightSw, instOn, drawInstances, st, vaoCap, vaoCapAll, vaoMesh, vaoShape,
      vaoNuc, vaoRibCap, vaoEx, vaoNuCap, vaoOt, vaoOtCap, vaoLine, vaoAuto, bAutoS, meshLayers, layersN, tracedNow,
      colours, buildAll});
    Object.defineProperties(view, {
      pCompK: {get: () => pCompK, set: v_ => { pCompK = v_; }},
      pCapSh: {get: () => pCapSh, set: v_ => { pCapSh = v_; }},
      pMeshSh: {get: () => pMeshSh, set: v_ => { pMeshSh = v_; }}, pMsl: {get: () => pMsl, set: v_ => { pMsl = v_; }},
      pMeshShI: {get: () => pMeshShI, set: v_ => { pMeshShI = v_; }}, T: {get: () => T, set: v_ => { T = v_; }},
      n: {get: () => n, set: v_ => { n = v_; }}, res: {get: () => res, set: v_ => { res = v_; }},
      X: {get: () => X, set: v_ => { X = v_; }}, R: {get: () => R, set: v_ => { R = v_; }},
      nres: {get: () => nres, set: v_ => { nres = v_; }}, kinds: {get: () => kinds, set: v_ => { kinds = v_; }},
      by: {get: () => by, set: v_ => { by = v_; }}, tmpl: {get: () => tmpl, set: v_ => { tmpl = v_; }},
      pMeshI: {get: () => pMeshI, set: v_ => { pMeshI = v_; }},
      instBuilt: {get: () => instBuilt, set: v_ => { instBuilt = v_; }},
      rcData: {get: () => rcData, set: v_ => { rcData = v_; }}, rib: {get: () => rib, set: v_ => { rib = v_; }},
      shapes: {get: () => shapes, set: v_ => { shapes = v_; }}, caps: {get: () => caps, set: v_ => { caps = v_; }},
      capsAll: {get: () => capsAll, set: v_ => { capsAll = v_; }},
      extraCaps: {get: () => extraCaps, set: v_ => { extraCaps = v_; }},
      others: {get: () => others, set: v_ => { others = v_; }},
      otherCaps: {get: () => otherCaps, set: v_ => { otherCaps = v_; }},
      nuc: {get: () => nuc, set: v_ => { nuc = v_; }}, nucCaps: {get: () => nucCaps, set: v_ => { nucCaps = v_; }},
      resCol: {get: () => resCol, set: v_ => { resCol = v_; }},
    });
    MP.viewMap(view); MP.viewFrame(view); MP.viewTrace(view); MP.viewPick(view);
    const {targets, freeTarget, dummyS, buildSmat, ovs, applyScolSoon, dummyT2, dummyZ, applyZoneSoon, boxA, linesOn,
      bytesOf, autoRelease, sphereCentre, slabDepthA, clipBand, clippedAtom, MS_N, ms, RENDERER, lowEnd, msFree,
      scene, traceStats, traceInput, tracer, host, cv, project, residueAt, labels, pickAt, onDown, onUp, onMove,
      onLeave, onDbl, onMidDown, onMidUp, dblHost, onCDown, onCMove, onCUp, onCWheel, onGesture, onCtx, residueBox, pushSpot,
      flyTo, modelCentre, setFog} = view;
    // ------------------------------------------------------------------ the API
    const api = {
      caps: {geometry: true, ribbon: true, clip: true, software},
      set(o = {}) {
        if (o.clip === 'off') st.clip_anchor = null;              // (a fixed slab ends with the slab)
        if (o.clip_depth_a !== undefined && st.clip_anchor) {     // a fixed slab moved (wheel, Cross view depth, Centre): fixed there
          const cam = viewer.camera(), hd = viewer.head;
          if (cam && hd) { const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), r = cam.rot, d = +o.clip_depth_a * k;
            st.clip_anchor = [0, 1, 2].map(i => cam.ctr[i] + d * r[6 + i]); }
        }
        const rebuild = ['mode', 'colorBy', 'ligands', 'waters', 'look', 'context', 'atoms', 'naBases', 'naThick', 'stickScale', 'selectionMark'].some(k => o[k] !== undefined && o[k] !== st[k]);
        if (o.selectionMark !== undefined && o.selectionMark !== st.selectionMark) st.colKey = '';
        if (o.ligands === false && st.ligands) st.lig.fill(0);     // (the box unticked: the ligands gone to are hidden too)
        const near = o.nbr_a !== undefined && o.nbr_a !== st.nbr_a;
        if (o.surface !== undefined) o = {...o, surface: allowed(o.surface)};
        Object.assign(st, o);
        if (near && st.sel >= 0) { if (st.area) setArea(st.area); else selectResidue(st.sel); applyZoneSoon(60); }
        if (rebuild || near) rebuildCaps();
        viewer.redraw();
      },
      get state() { return {mode: st.mode, colorBy: st.colorBy, look: st.look, material: st.material, width: st.width, ligands: st.ligands, waters: st.waters, surface: st.surface, transparency: st.transparency, fog: st.fog,
        depth_from_a: st.depth_from_a, depth_len_a: st.depth_len_a, front_a: st.front_a, context: st.context, clip: st.clip, clip_depth_a: st.clip_depth_a, clip_thick_a: st.clip_thick_a, clip_front_a: st.clip_front_a, clip_back_a: st.clip_back_a, nbr_a: st.nbr_a, hi: st.sel, focused: st.focused, area: st.area ? st.area.slice() : null, zone: Object.assign({}, st.zone), zoneMs: st.zoneMs, fade: false}; },
      get traceStats() { return Object.assign({}, traceStats); },
      // the nucleotides' rungs (style rungs): [atom index of the tube's end, atom index of the base's N] pairs
      get naLadder() { const N = naRung(); return N ? Array.from(N.ladder) : []; },
      get stats() { return Object.assign({residues: nres, atoms: n, ribbon_triangles: rib.ni / 3 + (instOn() ? tmpl.reduce((a, t) => a + (t && t.count ? t.ni / 3 * t.count : 0), 0) : 0),
        instances: SEG ? {on: !!instOn(), sets: INST.length, copies: tmpl.reduce((a, t) => a + (t && t.count ? t.count : 0), 0), of: INST.reduce((a, g) => a + g.copies.length, 0),
          template_triangles: tmpl.reduce((a, t) => a + (t ? t.ni / 3 : 0), 0), explicit_triangles: rib.ni / 3} : null, ribbon_ms: buildMs, helix: ss.filter(x => x === 1).length, strand: ss.filter(x => x === 2).length, lod, software, kept_tiles: st.keptTiles || 0,
        targets: [...targets.values()].map(t => [t.w, t.h, !!t.usedLive]),
        lighting: {on: !!st.msOn, key: !!st.keyOn, available: !!pMsl, tile: ms.S, key_size: ms.kS, pending: !!ms.timer, low_end: lowEnd(), renderer: RENDERER, directions: MS_N, build_ms: +ms.ms.toFixed(1), builds: ms.builds, key_ms: +ms.kMs.toFixed(1), key_builds: ms.keyBuilds}}, st.stats); },
      // the path tracer's input made now (its triangles and the instances expanded into them, the time that took): tests
      traceInputStats() { traceInput(); return Object.assign({}, traceStats); },
      // kept pixels (FS_COMP keep) off / on again: a check draws the same view both ways
      set keepPixels(on) { st.noKeep = !on; viewer.redraw(); },
      setSurface(v) { st.surface = allowed(v); viewer.redraw(); },
      lightingDebug(k) { st.msDebug = k | 0; viewer.redraw(); },      // (checks: 1 the occlusion, 2 the key's shadow, 3 the shares)
      setMapRadius(a) { st.mapRadius = Math.max(0, +a || 0); viewer.redraw(); },
      // Coot's mesh (modelmap.js): segments x0 y0 z0 x1 y1 z1 in voxels of the map file (n of them; 0: the level has no
      // surface there); null: none yet, the raymarched mesh is drawn. o.setting: the mesh style setting they were made
      // under (mapmesh.js style()) - lines made under another than the page's now are not drawn
      setMeshLines(seg, n, o = {}) {
        st.lines.ok = !!seg; st.lines.n = seg ? n : 0; st.lines.set = seg ? o.setting : undefined;   // (null: the page's lines released; the shown map's own stay made)
        if (seg) autoRelease();                                 // (the page's replace the shown map's own: their buffer freed)
        if (seg && n) { gl.bindBuffer(gl.ARRAY_BUFFER, bLineS); gl.bufferData(gl.ARRAY_BUFFER, seg.subarray(0, 6 * n), gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null); }
        viewer.redraw();
      },
      // the page's lines are on their way (modelmap.js fetching its box): the shown map's own are not made meanwhile (the
      // ray-marched mesh draws the map until they come); false: the page gives none
      autoBytes() { return bytesOf(bAutoS); },
      linesComing(on) { const v = !!on; if (st.lines.coming !== v) { st.lines.coming = v; viewer.redraw(); } },
      // another mesh (id): segments as setMeshLines', its colour (rgb 0..1); 0 segments: none drawn; null: the layer
      // removed, its GPU buffer freed (a removed Studio overlay kept its buffer until the view closed). o.traced false:
      // not drawn over a traced picture (its map is traced as a surface there: setMapSurfaces); o.setting as setMeshLines'
      setMeshLayer(id, seg, n, col, o = {}) {
        if (seg === null || seg === undefined) {
          const D = meshLayers.get(id);
          if (D) { gl.deleteVertexArray(D.vao); gl.deleteBuffer(D.buf); meshLayers.delete(id); viewer.redraw(); }
          return;
        }
        const L = layerOf(id);
        L.n = n ? n : 0; if (col) L.col = col; L.traced = o.traced !== false; L.set = o.setting;
        if (L.n) { gl.bindBuffer(gl.ARRAY_BUFFER, L.buf); gl.bufferData(gl.ARRAY_BUFFER, seg.subarray(0, 6 * n), gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null); }
        viewer.redraw();
      },
      // other maps traced as surfaces (the Studio's fading maps): [{data (Uint8Array on the drawn map's shown grid), level
      // (0..255 of its values), alpha (0..1), colour (rgb 0..1)}], at most 4; null / []: none. Traced pictures only
      setMapSurfaces(list) {
        const L = (list || []).filter(x => x && x.data && vst.head && x.data.length === vst.head.shape.reduce((a, b) => a * b, 1)).slice(0, 4);
        const sh = vst.head ? vst.head.shape : [0, 0, 0], same = L.length === ovs.data.length && L.every((x, i) => x.data === ovs.data[i]) && ovs.shape === sh.join(',');
        if (!same) {
          if (ovs.tex) { gl.deleteTexture(ovs.tex); ovs.tex = null; }
          if (L.length) {
            const nv = L[0].data.length, rgba = new Uint8Array(4 * nv);
            L.forEach((x, c) => { const d = x.data; for (let i = 0; i < nv; i++) rgba[4 * i + c] = d[i]; });
            ovs.tex = gl.createTexture();
            gl.activeTexture(gl.TEXTURE17); gl.bindTexture(gl.TEXTURE_3D, ovs.tex);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
            gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, sh[2], sh[1], sh[0], 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
            for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
            for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
          }
          ovs.data = L.map(x => x.data); ovs.shape = sh.join(',');
        }
        ovs.n = L.length;
        for (let c = 0; c < 4; c++) {
          const x = L[c];
          ovs.iso[c] = x ? (+x.level > 255 ? 2 : Math.max(0, +x.level) / 255) : 2;   // (above every value: no surface)
          ovs.a[c] = x ? Math.max(0, Math.min(1, +x.alpha)) : 0;                      // (an unused channel: never opaque)
          for (let k = 0; k < 3; k++) ovs.col[3 * c + k] = x ? +x.colour[k] : 0;
        }
        viewer.redraw();
      },
      get mapSurfaces() { return {n: ovs.n, alpha: ovs.a.slice(0, ovs.n), level: ovs.iso.slice(0, ovs.n).map(v => v * 255)}; },
      lineLayerDepths() { const t = st.lastTarget; return t && t.fboL ? window.CelerisVolume.lineLayerDepths(gl, t.fboL, t.w, t.h) : null; },
      get meshLayers() { return Object.fromEntries([...meshLayers].map(([k, L]) => [k, {n: L.n, col: L.col.slice(), setting: L.set}])); },
      // the line buffers the last line pass drew: [{id ('__main' or a layer's), n, setting (made under), auto, style}]
      get linesDrawn() { return (st.linesDrawn || []).map(x => Object.assign({}, x)); },
      // the meshes' draw order (ids of setMeshLayer, '__main' for the view's own mesh; others after, as added); null: as added
      meshOrder(ids) { st.meshOrder = Array.isArray(ids) ? ids.slice() : null; viewer.redraw(); },
      meshStyle(o = {}) { for (const k of ['width', 'cue']) if (o[k] !== undefined) st.lines[k] = +o[k]; if (o.coot) st.lines.coot = o.coot; viewer.redraw(); },
      // ok / n: the page's lines; auto: the shown map's own drawn (autoN segments, autoMade extractions so far)
      get meshLines() { return {n: st.lines.n, ok: st.lines.ok, coming: st.lines.coming, on: linesOn(0), auto: !st.lines.ok && linesOn(0), autoN: st.auto.n, autoMade: st.auto.made, autoCap: st.auto.cap, style: st.lines.ok ? undefined : st.auto.sty || null, setting: st.lines.ok ? st.lines.set : st.auto.set, autoRejected: st.autoRejected || 0, targetFail: st.lineTargetFail || '',
        width: st.lines.width, cue: st.lines.cue, coot: st.lines.coot.slice()}; },
      get surface() { return st.surface; },
      // the map radius' centre (the point in the middle of the view) in voxels of the map file
      sphereCentreVox() { const hd = viewer.head; if (!hd) return null; const {s, o} = G.voxToBox(hd), c = sphereCentre(); return [0, 1, 2].map(k => (c[k] - o[k]) / s[k]); },
      get mapRadius() { return st.mapRadius; },
      zone(o = {}) { Object.assign(st.zone, o); applyZoneSoon(o.radius_a !== undefined ? 60 : 0); },
      // the map radius' sphere about the view's centre for every surface (Mesh always has it): the density near where you are
      centreSphere(on) { st.centreSphere = !!on; viewer.redraw(); },
      // back to the spot the view was at before the last jump / centring / middle-drag; returns it ({r: the residue chosen then}) or null
      back() { const s_ = st.back.pop(); if (opts.onBack) opts.onBack(st.back.length); if (!s_) return null; flyTo(s_.ctr, s_.dist, s_.pan, true, false); if (st.area) areaNow(s_.ctr); return s_; },
      peekBack() { return st.back[st.back.length - 1] || null; },
      stopFly() { view.stopFly(); },
      // the view as it is now, with the residue in focus, put on the back stack (Show all: a double-click returns there)
      markSpot() { st.camR = st.focused; pushSpot(); },
      extra(list) { st.extra = list || []; rebuildExtra(); viewer.redraw(); },
      // the page's own shapes: {pos, nrm (Float32Array, 3 per vertex, the trace's voxels), col (Uint8Array RGBA), res
      // (Float32Array: the residue each vertex belongs to)}, three vertices a triangle; null: none
      setShapes(m) {
        const n = m && m.pos ? Math.floor(m.pos.length / 9) * 3 : 0;
        // (the Studio sends its shapes at every restyle, mostly the same ones - or none again: nothing to upload or
        // trace again; the shapes cast no occlusion - msDraw - so they move geoRev alone)
        const prev = shapes;
        if (prev.n === n && (!n || (sameArr(prev.pos, m.pos) && sameArr(prev.nrm, m.nrm) && sameArr(prev.col, m.col) && sameArr(prev.res, m.res)))) return;
        shapes = n ? {n, pos: m.pos, nrm: m.nrm, col: m.col, res: m.res} : {n: 0, pos: null, nrm: null, col: null, res: null};
        if (n) for (const [b, a] of [[bShP, m.pos], [bShN, m.nrm], [bShC, m.col], [bShR, m.res]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); }
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        st.geoRev++; viewer.redraw();
      },
      get shapes() { return shapes.n / 3; },
      // other structures (the Structures panel): {tris: {pos, nrm (3 per vertex, the trace's voxels), col (RGBA bytes)}, three
      // vertices a triangle; caps: {n, geo (9 per capsule: p0, p1 in voxels, radius A, two residue ids -1), col (8 bytes:
      // RGBA at either end)}}; null: none. Drawn beside the page's model whatever its mode, never picked
      setOthers(m) {
        const t = m && m.tris, c = m && m.caps;
        const n = t && t.pos ? Math.floor(t.pos.length / 9) * 3 : 0;
        // m.lo: coarser triangles drawn instead while the view moves (kept after the fine ones in the same buffers)
        const lo = m && m.lo && m.lo.pos && n ? m.lo : null, nl = lo ? Math.floor(lo.pos.length / 9) * 3 : 0;
        others = n ? {n, loN: nl, pos: t.pos, nrm: t.nrm, col: t.col} : {n: 0, loN: 0, pos: null, nrm: null, col: null};
        if (n) {
          const res = t.res && t.res.length >= n ? t.res : new Float32Array(n).fill(-1);
          const cat = (A, B, C) => { if (!B) return A; const o = new C(A.length + B.length); o.set(A); o.set(B, A.length); return o; };
          const both = nl ? [cat(t.pos, lo.pos, Float32Array), cat(t.nrm, lo.nrm, Float32Array), cat(t.col, lo.col, Uint8Array), cat(res.subarray(0, n), new Float32Array(nl).fill(-1), Float32Array)]
            : [t.pos, t.nrm, t.col, res];
          [bOtP, bOtN, bOtC, bOtR].forEach((b, k) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, both[k], gl.DYNAMIC_DRAW); });
        }
        otherCaps = c && c.n ? {n: c.n, geo: c.geo, col: c.col} : {n: 0, geo: null, col: null};
        if (otherCaps.n) for (const [b, a] of [[bGeoOt, c.geo], [bColOt, c.col]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); }
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        shapeChanged(); viewer.redraw();
      },
      get others() { return {triangles: others.n / 3, capsules: otherCaps.n, coarse_triangles: (others.loN || 0) / 3}; },
      // the nucleotides: style per residue (Uint8Array of modelgeom NA_STYLE codes, 0 the view's naBases; null: all the
      // view's), colour per residue (Uint8Array RGBA, alpha 0: the residue's own colour; null: all their own), thick (a
      // slab's thickness, A: one number, or one per residue - the Studio's). rebuild false: the page draws next (Studio:
      // reps follow)
      nucleotides({styles = null, colors = null, thick = null} = {}, {rebuild = true} = {}) {
        const was = [st.naStyle, st.naThick];
        st.naStyle = styles && styles.length === nres ? Uint8Array.from(styles) : null;
        st.naCol = colors && colors.length === 4 * nres ? Uint8Array.from(colors) : null;
        const th = x => Math.max(0.2, Math.min(4, +x || 1));
        if (thick != null) st.naThick = typeof thick === 'number' ? th(thick) : thick.length === nres ? Float32Array.from(thick, th) : null;
        // (naRev keys the nucleotides' geometry: styles and thickness make it, colours only paint it - buildNuc paints every
        // time. The Studio sends all three on every restyle: a ribosome's 23 ms of geometry made again for nothing)
        const same = (x, y) => (typeof x === 'number' || x == null || typeof y === 'number' || y == null) ? x === y : sameArr(x, y);
        if (!same(was[0], st.naStyle) || !same(was[1], st.naThick)) st.naRev = (st.naRev || 0) + 1;
        if (rebuild) { rebuildCaps(); viewer.redraw(); }
      },
      // the nucleotides as drawn: per nucleotide its residue, base (modelgeom BASE), style code, partner (-1) and the
      // shapes' numbers; null without nucleotides
      get nucleic() {
        const NT = naInfo(); if (!NT || !NT.n) return null;
        const P = nuc && nuc.pairs ? nuc.pairs : G.basePairs(T, NT);
        return {n: NT.n, ok: NT.ok.reduce((a, b) => a + b, 0), res: Array.from(NT.res), base: Array.from(NT.base, b => G.BASE[b] || ''),
          codes: Array.from(NT.res, r => naCode(r)), partner: Array.from(P.partner), pairs: P.pairs.length / 4,
          stats: st.stats.nucleic ? Object.assign({}, st.stats.nucleic) : null};
      },
      focus(r, {span_a = 18, animate = true, fly = true} = {}) {   // fly false: the residue chosen, the camera stays (the Edit tab)
        if (fly || r !== st.sel || !st.area) selectResidue(r);   // (the chosen one again, the camera staying: the area stays)
        st.focused = r;
        rebuildCaps();
        if (!fly) { if (st.zone.on && st.zone.scope === 'near') api.zone({around: r}); viewer.redraw(); return; }
        const c = residueBox(r); if (!c) return;
        const hd = viewer.head, ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        flyTo(c, Math.max(0.03, 1.1 * span_a * ka), [0, 0], animate);
        if (st.zone.on && st.zone.scope === 'near') api.zone({around: r});
      },
      // the view's centre to a point given in voxels of the map file (x, y, z), framed span_a wide
      centreAt(vox, {span_a = 24, animate = true} = {}) {
        const hd = viewer.head; if (!hd || !vox) return;
        const {s, o} = G.voxToBox(hd), ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        const c = [0, 1, 2].map(k => vox[k] * s[k] + o[k]);
        flyTo(c, Math.max(0.03, 1.1 * span_a * ka), [0, 0], animate);
        areaNow(c); if (opts.onPan) opts.onPan();
      },
      unfocus() { cancelAnimationFrame(view.fly); pushSpot(); st.camR = -1; st.focused = -1; selectResidue(-1); viewer.setCenter([0, 0, 0], 0.3); viewer.setPan(0, 0); rebuildCaps(); viewer.redraw(); },
      highlight(r, centre = false) {
        selectResidue(r); rebuildCaps();
        if (centre && r >= 0) { const c = residueBox(r); if (c) flyTo(c, vst.dist, [0, 0], true); }
        viewer.redraw();
      },
      residues: nres,
      redraw() { viewer.redraw(); },
      pickAt,
      screenOf(i) { const p = project(X[3 * i], X[3 * i + 1], X[3 * i + 2]); return p ? {x: p.x, y: p.y, depth: p.z} : {x: NaN, y: NaN, depth: NaN}; },
      // the view as one image (a canvas): the 3D frame (the WebGL canvas keeps its drawing buffer) under the labels layer,
      // on the view's background colour, at the device's pixels
      snapshot() {
        // a full-quality frame drawn now (viewer.still: not a stream's reduced one, and not merely asked for - the
        // canvas is read right below)
        if (viewer.still) viewer.still(); else viewer.redraw();
        const W = mapCanvas.width, H = mapCanvas.height, out = document.createElement('canvas');
        out.width = W; out.height = H;
        const g = out.getContext('2d');
        let bg = '';
        for (let el = host; el && (!bg || bg === 'rgba(0, 0, 0, 0)' || bg === 'transparent'); el = el.parentElement) bg = getComputedStyle(el).backgroundColor;
        g.fillStyle = bg && bg !== 'rgba(0, 0, 0, 0)' ? bg : '#000'; g.fillRect(0, 0, W, H);
        g.drawImage(mapCanvas, 0, 0, W, H);
        if (cv.width && cv.height) g.drawImage(cv, 0, 0, W, H);
        return out;
      },
      // the view as a PNG Blob, encoded now (toDataURL, in this task): canvas.toBlob's encoding waited behind every frame
      // the page kept drawing - the WebGL copy in the 2D canvas is read lazily - so a view that keeps redrawing (an
      // Exemplar page: refinement streams, settle frames) gave no picture for seconds: 21 s at 1174 x 915 on SwiftShader,
      // past the page check's 15 s; 4.5 s against 0.75 s here with a view redrawn every frame (a probe, 1200 x 900)
      snapshotPng() {
        const c = this.snapshot(), u = c.toDataURL('image/png'), bin = atob(u.slice(u.indexOf(',') + 1)), b = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i);
        return {blob: new Blob([b], {type: 'image/png'}), width: c.width, height: c.height};
      },
      residueScreen(r) { const c = residueAt(r), p = c && project(c[0], c[1], c[2]); return p ? {x: p.x, y: p.y} : null; },
      // the tracer's scene built for every change at once (a movie's frames: web/studiomovie.js), not once the model rests
      eagerTrace(on) { st.eagerBvh = !!on; },
      // model editing (modeledit.js): atoms moved in place (voxel coordinates of the map file), the ribbon made again on request
      moveAtoms(idx, xyz, {ribbon = false} = {}) {
        for (let k = 0; k < idx.length; k++) { const a = idx[k]; X[3 * a] = xyz[3 * k]; X[3 * a + 1] = xyz[3 * k + 1]; X[3 * a + 2] = xyz[3 * k + 2]; }
        st.xyzRev++; st.moved = (st.moved || 0) + 1; rebuildCaps(); if (ribbon) rebuildRibbon(); if (viewer.busy) viewer.busy(); viewer.redraw();
      },
      // a rigid move of some residues - their atoms and their cartoon - live (the Studio's move mode, studiofit.js):
      // x = R x0 + t (the map file's voxels) from where they were when it began; no ribbon made again (a 37k-atom model:
      // moveAtoms with the ribbon 270 - 390 ms a frame). sel: Uint8Array per residue; null: ends it (the caller's next
      // trace or moveAtoms draws it as it is)
      rigidMove(sel, R, t) {
        if (!sel) { view.rigid = null; return; }
        if (!view.rigid || view.rigid.sel !== sel || view.rigid.T !== T || view.rigid.rib !== rib) {
          const pick = (m, on) => { let c = 0; for (let i = 0; i < m; i++) if (on(i)) c++; const out = new Int32Array(c); c = 0; for (let i = 0; i < m; i++) if (on(i)) out[c++] = i; return out; };
          const idx = pick(n, a => !!sel[res[a]]), vi = rib && rib.res ? pick(rib.nv, v => !!sel[rib.res[v] | 0]) : new Int32Array(0);
          const ri = pick(sel.length, r => !!sel[r]);      // (the residues: their ribbon anchors and centres, which tethers end on)
          const X0 = new Float32Array(3 * idx.length), P0 = new Float32Array(3 * vi.length), N0 = new Float32Array(3 * vi.length);
          for (let k = 0; k < idx.length; k++) for (let j = 0; j < 3; j++) X0[3 * k + j] = X[3 * idx[k] + j];
          for (let k = 0; k < vi.length; k++) for (let j = 0; j < 3; j++) { P0[3 * k + j] = rib.pos[3 * vi[k] + j]; N0[3 * k + j] = rib.nrm[3 * vi[k] + j]; }
          const A0 = rib && rib.anchor ? Float32Array.from(rib.anchor) : null, C0 = rib && rib.centre ? Float32Array.from(rib.centre) : null;
          view.rigid = {sel, T, rib, idx, vi, ri, X0, P0, N0, A0, C0};
        }
        const g = view.rigid, m = (src, k, dst, d, shift) => {
          const x = src[3 * k], y = src[3 * k + 1], z = src[3 * k + 2];
          for (let i = 0; i < 3; i++) dst[3 * d + i] = R[i][0] * x + R[i][1] * y + R[i][2] * z + (shift ? t[i] : 0);
        };
        for (let k = 0; k < g.idx.length; k++) m(g.X0, k, X, g.idx[k], true);
        for (const r of g.ri) {                      // (anchor: point, tangent, side - 9 a residue; centre: 3)
          if (g.A0 && 9 * r + 8 < g.A0.length && g.A0[9 * r] === g.A0[9 * r]) { m(g.A0, 3 * r, rib.anchor, 3 * r, true); m(g.A0, 3 * r + 1, rib.anchor, 3 * r + 1, false); m(g.A0, 3 * r + 2, rib.anchor, 3 * r + 2, false); }
          if (g.C0 && 3 * r + 2 < g.C0.length && g.C0[3 * r] === g.C0[3 * r]) m(g.C0, r, rib.centre, r, true);
        }
        if (g.vi.length) {
          for (let k = 0; k < g.vi.length; k++) { m(g.P0, k, rib.pos, g.vi[k], true); m(g.N0, k, rib.nrm, g.vi[k], false); }
          gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, rib.pos);
          gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferSubData(gl.ARRAY_BUFFER, 0, rib.nrm); gl.bindBuffer(gl.ARRAY_BUFFER, null);
          st.ribPos = rib.pos; st.ribNrm = rib.nrm;
        }
        for (const [c, buf] of [[caps, bGeo], [capsAll, bGeoAll]]) {
          if (!c || !c.n) continue;
          capGeo(c);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, c.geo); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        }
        st.xyzRev++; shapeChanged();
        if (nuc) buildNuc(ctxFlags());                // (the nucleotides' shapes on the moved atoms, as blendFrames)
        viewer.redraw();
      },
      // a motion's frames (morphview.js): every atom's coordinates per frame (same order as moveAtoms' whole model). Each
      // frame's ribbon is made once here; blendFrames(a, b, t) then puts the atoms and the ribbon at (1 - t) a + t b
      // without making the ribbon again (a ribosome's backbone: ~100 ms a ribbon), or shows the nearer frame's ribbon
      // where the two frames' ribbons differ in shape (a chain break in one)
      setFrames(list) {
        const xs = (list || []).map(xyz => Float32Array.from(xyz)), F = Object.assign({}, T, {segments: null});
        kfList = xs; kfStale = false;
        if (instBuilt) { instBuilt = ''; tmpl.forEach(t => { if (t) t.count = 0; }); }   // (a motion: every frame's whole ribbon)
        const starts = new Set();                         // the chain breaks of every frame: one mesh for all
        for (const x of xs) { F.xyz = x; for (const s of G.segments(F)) starts.add(s[0]); }
        const segs = []; let cur = [];
        for (const a of T.ca || []) { if (cur.length && starts.has(a)) { segs.push(cur); cur = []; } cur.push(a); }
        if (cur.length) segs.push(cur);
        F.segments = segs;
        // (each frame's band on the previous frame's sides, the first on the shown ribbon's: a side's sign is free, and
        // frames that took opposite ones from some residue on were blended through a band of no width)
        let ref = ribSides;
        if (!ref && xs.length) { F.xyz = xs[0]; ref = G.ribbon(F, ss, lod, cartoonShape).sides; }
        kf = xs.map(x => { F.xyz = x; const r = G.ribbon(F, ss, lod, cartoonShape, ref); ref = r.sides; return {xyz: x, rib: r}; });
        const sameMesh = (p, q) => { if (p.nv !== q.nv || p.ni !== q.ni) return false; for (let i = 0; i < p.ni; i++) if (p.idx[i] !== q.idx[i]) return false; return true; };
        kf.forEach((f, i) => { f.mesh = i; for (let k = 0; k < i; k++) if (kf[k].mesh === k && sameMesh(kf[k].rib, f.rib)) { f.mesh = k; break; } });
        kfShown = null; kfMesh = -1;
        return kf.length;
      },
      blendFrames(a, b, t) {
        if (kfStale && kfList) api.setFrames(kfList);   // (the cartoon changed since the frames' ribbons were made)
        if (!kf || !kf[a]) return;
        const A = kf[a], B = kf[b] || A, s = 1 - t, xa = A.xyz, xb = B.xyz;
        for (let i = 0; i < xa.length; i++) X[i] = s * xa[i] + t * xb[i];
        if (A !== B && t > 0 && A.mesh === B.mesh) {      // the ribbon's vertices and normals mixed (the shader normalises)
          const ra = A.rib, rb = B.rib;
          if (!kfMix || kfMix.pos.length !== ra.pos.length) kfMix = {pos: new Float32Array(ra.pos.length), nrm: new Float32Array(ra.nrm.length)};
          const P = kfMix.pos, N = kfMix.nrm, pa = ra.pos, pb = rb.pos, na = ra.nrm, nb = rb.nrm;
          for (let i = 0; i < P.length; i++) { P[i] = s * pa[i] + t * pb[i]; N[i] = s * na[i] + t * nb[i]; }
          if (kfMesh !== A.mesh) { showRibbon(ra); kfMesh = A.mesh; }
          ribMix = {a: ra, b: rb, t};
          gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, P);
          gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferSubData(gl.ARRAY_BUFFER, 0, N); gl.bindBuffer(gl.ARRAY_BUFFER, null);
          kfShown = null; st.ribPos = P; st.ribNrm = N; shapeChanged();
        } else {
          const f = t < 0.5 ? A : B;
          ribMix = null;
          if (kfShown !== f) { showRibbon(f.rib); kfShown = f; kfMesh = f.mesh; }
        }
        // the capsules' ends follow their atoms (the same bonds: a model without bonds finds them by distance, 145 ms
        // for a ribosome's 219k atoms - every frame of the motion it was the cost)
        for (const [c, buf] of [[caps, bGeo], [capsAll, bGeoAll]]) {
          if (!c || !c.n) continue;
          capGeo(c);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, c.geo); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        }
        st.xyzRev++; shapeChanged();
        if (nuc) buildNuc(ctxFlags());                // (the nucleotides' shapes made again on the frame's atoms)
        viewer.redraw();
      },
      // the map coloured by the model: {on, radius (A)}; follows the model's colouring (colorBy) and its atoms as they move
      surfaceField(f) { st.field = f || null; st.fieldRev = (st.fieldRev || 0) + 1; if (st.scol.on) applyScolSoon(0); },
      mapByModel(o = {}) {
        if (o.on !== undefined) st.scol.on = !!o.on; if (o.radius !== undefined) st.scol.radius = +o.radius;
        if (o.keep !== undefined) { const k = o.keep ? Array.from(o.keep).join('') : ''; if (k !== (st.scol.keepSig || '')) { st.scol.keep = o.keep || null; st.scol.keepSig = k; st.scol.keepRev = (st.scol.keepRev || 0) + 1; } }
        applyScolSoon(0);
      },
      // validation markers: data = modelmarkers.py's JSON (atom indices of this trace), show = {cis, rama, allowed, rot}
      setMarkers(data) { st.vmarks = data || null; viewer.redraw(); },
      showMarkers(o = {}) { Object.assign(st.vshow, o); viewer.redraw(); },
      get markerState() { return Object.assign({}, st.vshow, {loaded: !!st.vmarks, n: st.vmarks ? {cis: (st.vmarks.cis || []).length, rama: (st.vmarks.rama || []).filter(r => r.cls === 0).length, allowed: (st.vmarks.rama || []).filter(r => r.cls === 1).length, rot: (st.vmarks.rotamer || []).length} : null}); },
      get mapByModelState() { return {on: st.scol.on, radius: st.scol.radius, ms: st.scolMs || 0}; },
      recolor() { st.colKey = ''; st.xyzRev++; rebuildCaps(); ribbonColours(); viewer.redraw(); },
      // the page's own colour per residue (RGB, 3 x residues, Uint8Array): colorBy 'custom' until another colorBy is set
      // (the map coloured by the model follows it too)
      // a colour per atom over the rule above (Uint8Array, 4 per atom: alpha 0 keeps the rule's; null: none) - the
      // Studio's element tables, carbons, waters' and ions' colours and its fade (studiocolour.js atomColours)
      atomColors(rgba, rebuild = true) {
        const A = rgba && rgba.length === 4 * n ? rgba : null, same = (a, b) => a === b || (a && b && a.length === b.length && a.every((v, i) => v === b[i]));
        if (same(A, st.atomCol || null)) return;
        st.atomCol = A;
        if (rebuild) { rebuildCaps(); viewer.redraw(); }
      },
      customColors(rgb) { st.custom = rgb; st.customRev = (st.customRev || 0) + 1; st.colorBy = 'custom'; st.colKey = ''; rebuildCaps(); ribbonColours(); if (st.scol.on) applyScolSoon(0); viewer.redraw(); },   // per-residue values changed in place (morphview.js: a new frame)
      // the residues a tool will take, tinted (list of residues; [] none); returns how many
      selection(list) {
        if (!(list && list.length) && !st.pick.some(v => v)) return 0;   // (nothing before, nothing now)
        st.pick.fill(0); let k = 0;
        for (const r of list || []) if (r >= 0 && r < nres && !st.pick[r]) { st.pick[r] = 1; k++; }
        st.pickRev++; st.colKey = ''; colours(); rebuildCaps(); ribbonColours(); if (st.scol.on) applyScolSoon(0); viewer.redraw(); return k;
      },
      get selected() { const L = []; for (let r = 0; r < nres; r++) if (st.pick[r]) L.push(r); return L; },
      get chosen() { return st.sel; },             // the residue in focus (its neighbours in sticks, the rest context), -1: none
      // a slab fixed in the model (on) or on the view's centre (off: its depth from the centre as it is now)
      slabAnchor(on) {
        const cam = viewer.camera(), hd = viewer.head; if (!cam || !hd) return;
        const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), r = cam.rot;
        if (on) { const d = st.clip_depth_a * k; st.clip_anchor = [0, 1, 2].map(i => cam.ctr[i] + d * r[6 + i]); }
        else if (st.clip_anchor) { st.clip_depth_a = slabDepthA(); st.clip_anchor = null; }
        viewer.redraw();
      },
      get slabDepth() { return slabDepthA(); },
      // the clip's kept band along the view (A from the centre, positive toward the viewer; +-Infinity open) or null; an
      // atom the clip removes (tests, the Studio's labels and picks)
      get clipBand() { const B = clipBand(); return B ? Object.assign({}, B) : null; },
      clipped(i) { return i >= 0 && i < n && clippedAtom(i); },
      // a ligand, sugar or ion gone to (Go to, the sequence, a list): drawn from now on whatever the Ligands box says,
      // until that box is unticked; returns whether r is one (other residues: nothing changes)
      reveal(r) {
        if (!(r >= 0 && r < nres) || !G.isLigandKind(kinds[r])) return false;
        if (!st.lig[r]) { st.lig[r] = 1; if (!st.ligands) rebuildCaps(); viewer.redraw(); }
        return true;
      },
      editResidues(list) { st.edit.fill(0); for (const r of list || []) if (r >= 0 && r < nres) st.edit[r] = 1; rebuildCaps(); viewer.redraw(); },
      reps(codes) { st.rep = codes && codes.length === nres ? Uint8Array.from(codes) : new Uint8Array(nres); st.cart = null; rebuildCaps(); viewer.redraw(); },
      display({atoms = null, cartoon = null, keep = null} = {}) {
        st.rep = atoms && atoms.length === nres ? Uint8Array.from(atoms) : new Uint8Array(nres);
        st.cart = cartoon && cartoon.length === nres ? Uint8Array.from(cartoon) : new Uint8Array(nres).fill(1);
        st.keepBB = keep && keep.length === nres ? Uint8Array.from(keep) : null;   // (residues whose backbone is drawn over the cartoon)
        rebuildCaps(); viewer.redraw();
      },
      get displayState() { return {layered: !!st.cart, ribShown: st.ribShown ? Array.from(st.ribShown) : null, tethers: st.bbLeft ? Array.from(st.bbLeft.tethers) : [], caps: {n: caps.n, a0: Array.from(caps.a0), a1: Array.from(caps.a1), part: Array.from(caps.part)}, ribCapN: st.ribCapN}; },
      // a factor per residue on its balls' / spheres' radii (Studio size byattribute: studioattr.js), null: none
      radiusScale(f) {
        const F = f && f.length === nres ? Float32Array.from(f) : null, same = (a, b) => a === b || (a && b && a.every((v, i) => v === b[i]));
        if (!same(F, st.radScale || null)) { st.radScale = F; rebuildCaps(); viewer.redraw(); }
      },
      // the path tracer's finish per residue (Float32Array of modelgeom traceScene codes, 0: the view's; null: none) and
      // the map's ([roughness, reflectivity] or null): the Studio's per-object roughness / reflectivity
      materials(codes) {
        const M = codes && codes.length === nres && codes.some(v => v > 0) ? Float32Array.from(codes) : null;
        const same = (a, b) => a === b || (a && b && a.length === b.length && a.every((v, i) => v === b[i]));
        if (!same(M, st.resMat)) { st.resMat = M; st.matRev = (st.matRev || 0) + 1; viewer.redraw(); }
      },
      // a molecular surface's finish per model (the frame drawn from several models in surface style, each its own):
      // per-residue codes as materials() takes them, made into a volume of the nearest atom's finish (colourZone, the
      // radius of the colours by the model); null: none
      surfaceMaterials(codes) {
        const M = codes && codes.length === nres && codes.some(v => v > 0) ? Float32Array.from(codes) : null;
        const was = st.smat ? st.smat.codes : null;
        if (M === was || (M && was && M.length === was.length && M.every((v, i) => v === was[i]))) return;
        if (st.smat && st.smat.tex) gl.deleteTexture(st.smat.tex);
        st.smat = M ? {codes: M, key: '', tex: null, sq: null} : null;
        if (M) buildSmat();
        viewer.redraw();
      },
      // the molecular surface's opacity per residue (0.1 .. 1; -1: not the surface's) - one transparency no longer (Studio's
      // per-chain surfaces: a layer's transparency); null: the one opacity of the transparent look (salpha), as before
      surfaceOpacity(ops) {
        const M = ops && ops.length === nres && ops.some(v => v >= 0) ? Float32Array.from(ops) : null;
        const was = st.sop ? st.sop.ops : null;
        if (M === was || (M && was && M.length === was.length && M.every((v, i) => v === was[i]))) return;
        if (st.sop && st.sop.tex) gl.deleteTexture(st.sop.tex);
        st.sop = M ? {ops: M, key: '', tex: null, sq: null} : null;
        viewer.redraw();
      },
      get surfaceOpacityState() { return st.sop ? {ops: Array.from(st.sop.ops), built: !!st.sop.tex} : null; },
      // a colour of the surface alone per residue (Int32: 1 + 0xRRGGBB, 0 = the residue's colour); null: none
      surfaceColors(cols) {
        const M = cols && cols.length === nres && cols.some(v => v > 0) ? Int32Array.from(cols) : null, was = st.surfCols || null;
        if (M === was || (M && was && M.length === was.length && M.every((v, i) => v === was[i]))) return;
        st.surfCols = M; st.surfColRev = (st.surfColRev || 0) + 1;
        if (st.scol.on) applyScolSoon(0);
        viewer.redraw();
      },
      get finish() { return {codes: st.resMat ? Array.from(st.resMat) : null, map: st.mapMat || null, surface: st.smat ? Array.from(st.smat.codes) : null, grid: st.smat ? st.smat.stats || null : null}; },
      mapMaterial(rf) { const m = rf ? [Math.max(0.04, +rf[0]), +rf[1]] : null; if (String(m) !== String(st.mapMat || null)) { st.mapMat = m; viewer.redraw(); } },
      hideMap(on) { st.mapHidden = !!on; viewer.redraw(); },
      get mapHidden() { return st.mapHidden; },
      marks(list) { st.marks = list || []; viewer.redraw(); },
      // {cross, status, dashes: [{a, b (atoms), color (or a function of the length in A), label, dash, width}], ghosts: [{xyz, pairs, color, alpha}]}
      overlay(o) { st.ov = Object.assign(st.ov || {}, o || {}); viewer.redraw(); },
      get overlays() { return st.ov || {}; },
      get labelBoxes() { return (st.labelBoxes || []).map(b => Object.assign({}, b)); },   // (the dash labels drawn: CSS px)
      tugLine(o) { st.tug = o || null; if (o && viewer.busy) viewer.busy(); viewer.redraw(); },
      // the atom drawn nearest to a pointer (client px): among the residues in sticks (the zone, the edited ones) or all atoms;
      // only (a Uint8Array per atom): those atoms alone, drawn as sticks or not (a live zone: pickLimit). Within ON_PX of
      // the pointer the atom nearest the eye wins - the one drawn there (by screen distance alone an atom behind it, or of
      // another residue in front of the zone, a pixel nearer on screen took the pick) -, else the nearest on screen
      atomNear(cx, cy, maxPx = 16, only = null) {
        const rc = mapCanvas.getBoundingClientRect(), x = cx - rc.left, y = cy - rc.top;
        let best = -1, bd = maxPx * maxPx, bz = Infinity, front = -1, fz = Infinity;
        const any = st.mode === 'sticks', on2 = Math.min(ON_PX, maxPx) ** 2, clip = !!clipBand();
        for (let i = 0; i < n; i++) {
          if (only) { if (!only[i]) continue; }
          else { const r = res[i]; if (!any && !st.edit[r] && !(st.sel >= 0 && st.resMask[r])) continue; }
          if (clip && clippedAtom(i)) continue;       // (the clip took it away: not drawn, not picked)
          const p = project(X[3 * i], X[3 * i + 1], X[3 * i + 2]); if (!p) continue;
          const d = (p.x - x) ** 2 + (p.y - y) ** 2;
          if (d <= on2 && p.z < fz) { front = i; fz = p.z; }
          if (d < bd - 4 || (Math.abs(d - bd) <= 4 && p.z < bz)) { best = i; bd = d; bz = p.z; }
        }
        if (front >= 0) return {atom: front, depth: fz, residue: res[front]};
        return best < 0 ? null : {atom: best, depth: bz, residue: res[best]};
      },
      // a live zone (modeledit.js): clicks, double-clicks and middle-clicks on the view pick only these atoms (the zone atom
      // nearest the pointer within LIM_PX); one anywhere else is refused - o.refuse(event, the residue under it or -1) -
      // and chooses, centres or resets nothing. null: every atom again. The same list (by identity) keeps its mask
      pickLimit(o) {
        if (!o || !o.atoms) { st.lim = null; return; }
        if (st.lim && st.lim.src === o.atoms && st.lim.n === n) { st.lim.refuse = o.refuse || null; return; }
        const m = new Uint8Array(n); for (const a of o.atoms) if (a >= 0 && a < n) m[a] = 1;
        st.lim = {src: o.atoms, n, mask: m, refuse: o.refuse || null};
      },
      get pickLimited() { return st.lim && st.lim.n === n ? st.lim.mask : null; },
      // the atom of the residue under the pointer (as drawn: ribbon, trace or sticks) nearest to it, within maxPx (within
      // ON_PX the one nearest the eye, as atomNear)
      atomAt(cx, cy, maxPx = 30) {
        const r = pickAt(cx, cy); if (r < 0) return null;
        const rc = mapCanvas.getBoundingClientRect(), x = cx - rc.left, y = cy - rc.top;
        let best = -1, bd = maxPx * maxPx, bz = 0, front = -1, fz = Infinity;
        const on2 = Math.min(ON_PX, maxPx) ** 2, clip = !!clipBand();
        for (let i = 0; i < n; i++) {
          if (res[i] !== r) continue;
          if (clip && clippedAtom(i)) continue;       // (a residue the plane cuts: only its atoms still drawn)
          const p = project(X[3 * i], X[3 * i + 1], X[3 * i + 2]); if (!p) continue;
          const d = (p.x - x) ** 2 + (p.y - y) ** 2;
          if (d <= on2 && p.z < fz) { front = i; fz = p.z; }
          if (d < bd) { best = i; bd = d; bz = p.z; }
        }
        if (front >= 0) return {atom: front, depth: fz, residue: r};
        return best < 0 ? null : {atom: best, depth: bz, residue: r};
      },
      // centre the view on a residue, keeping the zoom (double-click / middle-click)
      centre(r) { const c = residueBox(r); if (!c) return; if (r === st.sel && st.area) { selectResidue(r); rebuildCaps(); } flyTo(c, vst.dist, [0, 0], true); },
      // a pointer (client px) at a view depth -> voxel coordinates of the map file (project's inverse)
      unproject(cx, cy, depth) {
        const hd = viewer.head, cam = viewer.camera(); if (!hd || !cam) return null;
        const rc = mapCanvas.getBoundingClientRect(), W = cv.clientWidth, H = cv.clientHeight, tw = st.clip === 'beside' ? W / 2 : W, asp = tw / Math.max(H, 1);
        const ux = 2 * (cx - rc.left) / tw - 1, uy = 1 - 2 * (cy - rc.top) / H;
        const F = cam.focal || 1.8, c0 = ux * depth * asp / F - cam.pan[0], c1 = uy * depth / F - cam.pan[1], c2 = cam.dist - depth, r = cam.rot;
        const p = [r[0] * c0 + r[3] * c1 + r[6] * c2 + cam.ctr[0], r[1] * c0 + r[4] * c1 + r[7] * c2 + cam.ctr[1], r[2] * c0 + r[5] * c1 + r[8] * c2 + cam.ctr[2]];
        const {s, o} = G.voxToBox(hd);
        return [(p[0] - o[0]) / s[0], (p[1] - o[1]) / s[1], (p[2] - o[2]) / s[2]];
      },
      atomResidue(i) { return res[i]; },
      // the residue nearest the view's centre of rotation (Coot's R: refine at the centre); protein / nucleic first
      centreResidue(maxA = 8) {
        const hd = viewer.head; if (!hd || !n) return -1;
        const {s, o} = G.voxToBox(hd), c = vst.ctr, v = [0, 1, 2].map(k => (c[k] - o[k]) / s[k]), ap = T.apix || 1;
        let best = -1, bd = (maxA / ap) ** 2;
        for (let i = 0; i < n; i++) {
          const k = kinds[res[i]]; if (k === G.WATER) continue;
          const d = (X[3 * i] - v[0]) ** 2 + (X[3 * i + 1] - v[1]) ** 2 + (X[3 * i + 2] - v[2]) ** 2;
          if (d < bd) { bd = d; best = i; }
        }
        return best < 0 ? -1 : res[best];
      },
      // the map voxel at the view's centre of rotation (a water / ion placed there)
      centreVox() { const hd = viewer.head; if (!hd) return null; const {s, o} = G.voxToBox(hd); return [0, 1, 2].map(k => (vst.ctr[k] - o[k]) / s[k]); },
      // a new model (the edits added or removed atoms): every buffer made again from it; the camera stays
      // (cartoon {shape, set, key}: the page's cartoon for the new trace - its ribbon made once, in it)
      setTrace(t, cartoon = null) {
        if (cartoon && cartoon.key != null) { cartoonShape = cartoon.shape || null; ssSet = cartoon.set || null; st.cartoonKey = cartoon.key; cartoonLod = null; st.stats.cartoon_preview = false; }
        T = t; n = T.n_atoms; res = T.res; X = T.xyz; R = T.residues || {}; nres = (R.key || []).length; st.xyzRev++; kf = null; kfList = null; kfStale = false; ribSides = null;
        st.lim = null;                                // (a zone limit names atoms of the trace before: its editor sets it again)
        kinds = G.kinds(T); by = G.atomsByResidue(T); ss = ssOf();
        instInit();                                   // (a new trace: its own copies, if any)
        st.resMask = new Uint8Array(nres); st.lig = new Uint8Array(nres); st.edit = new Uint8Array(nres); st.rep = new Uint8Array(nres); st.cart = st.cart ? new Uint8Array(nres).fill(1) : null; st.pick = new Uint8Array(nres); st.pickRev++; st.colKey = ''; st.zoneKey = ''; st.hover = -1; st.marks = [];
        if (st.sel >= nres) st.sel = -1;
        if (st.focused >= nres) st.focused = -1;
        if (st.zone.around >= nres) st.zone.around = -1;
        api.residues = nres;
        if (st.sel >= 0) { if (st.area) setArea(st.area); else selectResidue(st.sel); }
        rebuildRibbon(); rebuildCaps(); setFog();
        if (st.zone.on) applyZoneSoon(0);
        viewer.redraw();
      },
      get trace() { return T; },
      // the drawing's revisions (coordinates, shapes - the occlusion's key -, anything drawn - the ray tracer's): checks
      // that an edit moves them (scripts/modeledit_check.py)
      get revs() { return {xyz: st.xyzRev, shape: st.shapeRev, geo: st.geoRev}; },
      // the cartoon: shape (modelgeom.ribbon's: one for all or {styles, of}) and set (Uint8Array per residue: 0 coil,
      // 1 helix, 2 strand, 255 computed); null: the default. key: names shape and set (the page's own: no pass over the
      // residues to compare); the ribbon is made again only when it changes. preview (a slider dragged): a coarser ribbon
      // (PREVIEW_LOD by size), the full one when the same key comes without it. Only the ribbon is made again (its colours,
      // the caps at its cuts; the sticks only where a bridge ends on it: showRibbon); a motion's frames are marked and made
      // again when next shown (blendFrames)
      setCartoon(shape, set, {key = null, preview = false} = {}) {
        if (key == null) key = JSON.stringify(shape || null) + '|' + (set ? set.length + ':' + set.reduce((h, v, i) => (h * 31 + v * (i + 1)) >>> 0, 7) : '');
        const k2 = key + (preview ? '|p' : '');
        if (k2 === st.cartoonKey) return false;
        st.cartoonKey = k2; cartoonShape = shape || null; ssSet = set || null; ss = ssOf();
        cartoonLod = preview ? previewLod() : null; st.stats.cartoon_preview = !!preview;
        rebuildRibbon();
        if (nuc) buildNuc(ctxFlags());                // (the tubes to the bases: the nucleic tube's diameter)
        if (kf) kfStale = true;
        viewer.redraw();
        return true;
      },
      get secondary() { return ss; },
      // the ribbon's point and frame at residue r (modelgeom ribbonAnchor: p in the trace's voxels, unit t, side, n), or
      // null off the ribbon - where a tether from a side chain meets the cartoon (the ribbon as last made: a motion's
      // blended frames move its vertices, not this)
      ribbonAnchor(r) { return G.ribbonAnchor(rib, r); },
      frame() {
        const m = modelCentre(); if (!m) return 0;
        const L = Math.hypot(...m.c);
        if (L > 1e-3) {
          const u = m.c.map(x => x / L), ax = [-u[1], u[0], 0], s_ = Math.hypot(ax[0], ax[1]);
          const ang = Math.acos(Math.max(-1, Math.min(1, u[2]))), k = s_ > 1e-9 ? ax.map(x => x / s_) : [1, 0, 0], h = Math.sin(ang / 2);
          vst.q = [k[0] * h, k[1] * h, k[2] * h, Math.cos(ang / 2)];
        }
        viewer.setCenter([0, 0, 0], 0.3); viewer.setPan(0, 0); viewer.setDist(Math.max(0.3, L + 2.6 * m.rad));
        return m.rad;
      },
      // the whole model in view, at the turn it has: centre of the box, about 85 % of the height
      home() {
        const m = modelCentre(); if (!m) return;
        viewer.setCenter([0, 0, 0], 0.3); viewer.setPan(0, 0); viewer.setDist(Math.max(0.3, Math.hypot(...m.c) + 2.1 * m.rad));
      },
      dispose() {
        if (st.dead) return;
        st.dead = true; clearTimeout(st.zoneTimer); cancelAnimationFrame(view.fly);
        viewer.sceneTracer = null; viewer.scenePass = null; vst.sceneAuxWanted = false; viewer.onFrame = null; vst.pointAt = null; vst.pointAtOwnsClicks = false; vst.releaseExportTargets = null; vst.lineTex = null; vst.lineDepth = null; cv.remove(); clearTimeout(view.pendTimer);
        vst.surfaceNow = () => vst.surfaceMode;
        // (issued ahead and never taken - the kept-pixel composite, the selection outline: prewarm's)
        if (warm) { for (const p of warm.values()) gl.deleteProgram(p); warm.clear(); WARM.delete(gl); }
        for (const t of [view.texBN, view.texBP, st.smat && st.smat.tex, st.sop && st.sop.tex, ovs.tex]) if (t) gl.deleteTexture(t);
        for (const [ev, f] of [['pointerdown', onDown], ['pointerup', onUp], ['pointermove', onMove], ['pointerleave', onLeave], ['pointerdown', onMidDown], ['pointerup', onMidUp]]) mapCanvas.removeEventListener(ev, f);
        dblHost.removeEventListener('dblclick', onDbl, true);
        for (const [ev, f] of [['pointerdown', onCDown], ['pointermove', onCMove], ['pointerup', onCUp], ['pointercancel', onCUp], ['contextmenu', onCtx]]) dblHost.removeEventListener(ev, f, true);
        dblHost.removeEventListener('wheel', onCWheel, {capture: true});
        for (const g of ['gesturestart', 'gesturechange', 'gestureend']) dblHost.removeEventListener(g, onGesture, {capture: true});
        for (const t of targets.values()) freeTarget(t); targets.clear();
        msFree(); for (const p of [pCapSh, pMeshSh, pMsl]) if (p) gl.deleteProgram(p);
        if (view.texZ) gl.deleteTexture(view.texZ);
        gl.deleteTexture(dummyZ); gl.deleteTexture(dummyT2); gl.deleteTexture(dummyS); if (view.texS) gl.deleteTexture(view.texS);
        for (const b of [bBoxV, bBoxI, bGeo, bCol, bGeoAll, bColAll, bPos, bNrm, bRes, bIdx, bRibCol, bGeoEx, bColEx, bLineQ, bLineS, bAutoS, bRibCap, bShP, bShN, bShC, bShR, bNuP, bNuN, bNuC, bNuR, bNuI, bGeoNu, bColNu]) gl.deleteBuffer(b);
        for (const v of [vaoCap, vaoCapAll, vaoMesh, vaoEx, vaoLine, vaoAuto, vaoRibCap, vaoShape, vaoNuc, vaoNuCap]) gl.deleteVertexArray(v);
        for (const L of meshLayers.values()) { gl.deleteVertexArray(L.vao); gl.deleteBuffer(L.buf); }
        for (const b of [bOtP, bOtN, bOtC, bOtR, bGeoOt, bColOt]) gl.deleteBuffer(b);
        gl.deleteVertexArray(vaoOt); gl.deleteVertexArray(vaoOtCap);
        for (const p of [pCap, pMesh, pComp, pAA, pLine, pCopy]) gl.deleteProgram(p);
        if (pSelOut) gl.deleteProgram(pSelOut); gl.deleteTexture(texSel);
        if (pCompK) gl.deleteProgram(pCompK);
        if (view.pCompKSoon) { gl.deleteProgram(view.pCompKSoon); view.pCompKSoon = null; }
        instFree();
        if (texRC) gl.deleteTexture(texRC);
        for (const p of [pMeshI, pMeshShI]) if (p) gl.deleteProgram(p);
      },
    };
    function selectResidue(r) {
      st.sel = r; st.area = null;
      if (r < 0) { st.resMask.fill(0); return; }
      st.resMask = G.nearResidues(T, r, st.nbr_a, 1, by);
    }
    // the active area follows the view's centre when it moves off the chosen residue (a middle-drag, a touchpad move,
    // centreAt, Back): the residues within nbr_a + 2 A of the centre in sticks, the rest context - what a click there shows,
    // the chosen residue kept. A residue chosen or centred makes its own area again (selectResidue).
    function setArea(p) { st.area = p; st.resMask = G.nearPoint(T, p, st.nbr_a + 2); }
    let areaT = 0, areaT0 = 0, areaMs = 0;
    function areaNow(ctr) {                          // ctr: box units (default the view's centre)
      clearTimeout(areaT); areaT = 0;
      const hd = viewer.head; if (st.dead || st.sel < 0 || !hd) return;
      const t0 = performance.now(), {s, o} = G.voxToBox(hd), c = ctr || vst.ctr, was = st.resMask;
      setArea([0, 1, 2].map(k => (c[k] - o[k]) / s[k]));
      if (was.length !== st.resMask.length || was.some((v, k) => v !== st.resMask[k])) rebuildCaps();
      areaT0 = performance.now(); areaMs = areaT0 - t0;
      viewer.redraw();
    }
    // while the centre moves: at most every 120 ms (or 4 rebuilds' time on a large model), the last position always
    const areaSoon = () => { if (st.sel >= 0 && !areaT) areaT = setTimeout(() => areaNow(), Math.max(0, Math.max(120, 4 * areaMs) - (performance.now() - areaT0))); };
    setFog(); rebuildCaps();
    vst.sceneAuxWanted = true;                       // (the scene target's aux texture for the composite's fades: scene())
    viewer.scenePass = scene;
    vst.surfaceNow = () => (st.mapHidden ? 'mesh' : st.surface);     // (volume.js: a lost context while solid / transparent)
    viewer.sceneTracer = tracer;
    // the focus of depth of field (volume.js focusAt): the drawn atom under the pointer, in box units
    vst.pointAtOwnsClicks = true;
    // an export's retry at 1x (volume.js): the targets only exports used freed first (the 2x ones held 150 MB at 900 x 900)
    vst.releaseExportTargets = () => { for (const [key, t] of [...targets]) if (!t.usedLive) { freeTarget(t); targets.delete(key); } };
    vst.pointAt = (cx, cy) => {
      const a = st.dead || !vst.head ? null : api.atomAt(cx, cy, 24); if (!a) return null;
      const {s, o} = G.voxToBox(vst.head), i = a.atom;
      return [X[3 * i] * s[0] + o[0], X[3 * i + 1] * s[1] + o[1], X[3 * i + 2] * s[2] + o[2]];
    };
    viewer.onFrame = labels;
    viewer.redraw();
    Object.assign(view, {api, areaSoon});
    return api;
  }
  // the atoms a molecular surface's finish volume is made of (buildSmat): a residue with a surface's code (codes per
  // residue, 0: none), no water (the surface leaves waters out: studio.py; one beside another surface took its cells) and
  // no hydrogen (colourZone skips those itself)
  function surfaceAtomKeep(T, codes) {
    const kinds = G.kinds(T), res = T.res;
    return a => codes[res[a]] > 0 && kinds[res[a]] !== G.WATER;
  }
  const M = {attach, prewarm, warmSources, surfaceAtomKeep, traceSource: o => FS_TRACE(!!(o && o.volumetric), !!(o && o.specks)), compSource: () => FS_COMP()};        // (traceSource, compSource: the tests read them)
  if (window.CelerisModelGeom) Object.assign(M, {CHAIN: G.CHAIN, ELEM: G.ELEM, RANGE: G.RANGE, RAMP: G.RAMP});
  window.CelerisModelView = M;
  Object.assign(MP, {surfaceAtomKeep});
  delete window.CelerisModelViewParts;
})();
