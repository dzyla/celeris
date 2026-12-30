// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map + model view, part 4 of modelview.js: a view's frame (viewFrame(view), called by attach()) - the model
// pass, the map's lines, the composite, the model lighting and scene(), the page scene volume.js draws.
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts;          // this script's parts so far (modelview.js: the list)
  const {G, depthRange, LOOKS, MATERIALS} = MP;
  function viewFrame(view) {
    const {viewer, mapCanvas, gl, vst, software, pCap, pMesh, pComp, pAA, pLine, pCopy, selOutlineOn, selOutlinePass,
      lightSw, instOn, drawInstances, st, vaoCap, vaoCapAll, vaoMesh, vaoShape, vaoNuc, vaoRibCap, vaoEx, vaoNuCap,
      vaoOt, vaoOtCap, vaoLine, vaoAuto, bAutoS, meshLayers, layersN, tracedNow, buildAll, targets, target,
      freeTarget, keptTargets, recorder, sopUniforms, scolUniforms, dummyT2, dummyZ} = view;
    // ------------------------------------------------------------------ the frame
    // the lens (volume.js fov / projection): the eye's distance and the focal length every pass draws with
    const eyeD = () => viewer.lens ? viewer.lens.eye : vst.dist, focalF = () => viewer.lens ? viewer.lens.focal : 1.8;
    const mat3 = q => { const [x, y, z, w] = q; return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]; };
    const boxA = hd => { const {cz, sh} = G.gridOf(hd), m = Math.max(...sh); return (hd.apix_file || view.T.apix || 1) * Math.max(...cz); };
    // how far behind a near plane the ribbon's inside counts as its cut face (box units): its widest cross-section (a
    // strand's arrow head ~3 A) and a margin - a face turned away further back is not one the plane cut (a silhouette's)
    const ribCapR = hd => 4 * Math.max(1, st.width || 1) * Math.max(...G.gridOf(hd).ext) / boxA(hd);
    function modelPass(t, tile, near, far, section) {
      const hd = vst.head, {s, o} = G.voxToBox(hd), r = mat3(vst.q);
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(tile.x, tile.y, tile.w, tile.h);
      const U = (p) => {
        gl.useProgram(p); const u = p.U;
        gl.uniformMatrix3fv(u('rot'), false, r); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o);
        gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]); gl.uniform1f(u('dist'), eyeD()); gl.uniform1f(u('focal'), focalF()); gl.uniform1f(u('aspect'), tile.w / tile.h);
        gl.uniform1f(u('zA'), MP.ZA); gl.uniform1f(u('zB'), MP.ZB); gl.uniform1f(u('cnear'), near); gl.uniform1f(u('cfar'), far);
        const [l1, l2] = light(); gl.uniform4f(u('lk'), ...l1); gl.uniform2f(u('lk2'), ...l2);
        gl.uniform3f(u('fogz'), ...fogRange());
        window.CelerisVolume.graphicsUniforms(gl, u, vst.graphics, window.CelerisVolume.graphicsBudget(vst.graphics, !!vst.coarse, software, !!vst.reduce));
      };
      const cx = G.contextOf(st.context);
      // a near plane (a slab, a focus): the ribbon's cut faces (FS_MESH capR: their reach behind the plane; 0 none) - the
      // instances' program too (the same FS_MESH): a copy is cut as the ribbon is
      const capR = near < 1e5 ? ribCapR(hd) : 0;
      gl.useProgram(pMesh); gl.uniform1f(pMesh.U('capR'), capR);
      if (view.pMeshI) { gl.useProgram(view.pMeshI); gl.uniform1f(view.pMeshI.U('capR'), capR); }
      if (!section && (st.mode === 'ribbon') && (view.rib.ni || instOn()) && !(st.sel >= 0 && !cx.show)) {
        // a residue chosen: the ribbon is all context (its zone is sticks) - greyed by FS_COMP, or (normal) dimmed by the look
        U(pMesh); gl.uniform1f(pMesh.U('dim'), st.sel >= 0 && cx.dim ? look().dim : 1); gl.uniform1f(pMesh.U('ctxa'), st.sel >= 0 ? 0.75 : 1.0);
        gl.bindVertexArray(vaoMesh);
        gl.drawElements(gl.TRIANGLES, view.rib.ni, gl.UNSIGNED_INT, 0);
        if (st.ribCapN) { gl.bindVertexArray(vaoRibCap); gl.drawElements(gl.TRIANGLES, st.ribCapN, gl.UNSIGNED_INT, 0); }
        if (instOn()) {                                // (the copies drawn as instances of their set's template)
          U(view.pMeshI); gl.uniform1f(view.pMeshI.U('dim'), st.sel >= 0 && cx.dim ? look().dim : 1); gl.uniform1f(view.pMeshI.U('ctxa'), st.sel >= 0 ? 0.75 : 1.0);
          drawInstances(view.pMeshI);
        }
      }
      pmark('model_ribbon');
      if (!section && view.shapes.n) {                     // the page's shapes (SNFG symbols): lit as the ribbon, picked as their residue
        U(pMesh); gl.uniform1f(pMesh.U('dim'), 1); gl.uniform1f(pMesh.U('ctxa'), 1.0);
        gl.bindVertexArray(vaoShape); gl.drawArrays(gl.TRIANGLES, 0, view.shapes.n);
      }
      if (!section && view.others.n) {                     // other structures' ribbons (setOthers)
        U(pMesh); gl.uniform1f(pMesh.U('dim'), 1); gl.uniform1f(pMesh.U('ctxa'), 1.0);
        const loNow = view.others.loN && (vst.moving || vst.coarse);   // (a moving frame: the coarse ribbon, if given)
        gl.bindVertexArray(vaoOt); gl.drawArrays(gl.TRIANGLES, loNow ? view.others.n : 0, loNow ? view.others.loN : view.others.n);
      }
      const nucOn = !section && st.mode === 'ribbon' && view.nuc && !(st.sel >= 0 && !cx.show);
      if (nucOn && view.nuc.mesh.ni) {                     // the nucleotides' slabs and filled rings: as the ribbon (its context's grey)
        U(pMesh); gl.uniform1f(pMesh.U('dim'), st.sel >= 0 && cx.dim ? look().dim : 1); gl.uniform1f(pMesh.U('ctxa'), st.sel >= 0 ? 0.75 : 1.0);
        gl.bindVertexArray(vaoNuc); gl.drawElements(gl.TRIANGLES, view.nuc.mesh.ni, gl.UNSIGNED_INT, 0);
      }
      pmark('model_shapes_nucleic');
      const rk = (1 / boxA(hd)) * Math.max(...G.gridOf(hd).ext);
      U(pCap); gl.uniform1f(pCap.U('rk'), rk * st.width * look().width);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.FRONT);
      if (section) {
        if (!view.capsAll) buildAll();
        if (view.capsAll.n) { gl.bindVertexArray(vaoCapAll); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.capsAll.n); }
      } else if (view.caps.n) { gl.bindVertexArray(vaoCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.caps.n); }
      if (nucOn && view.nucCaps.n) { gl.bindVertexArray(vaoNuCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.nucCaps.n); }   // (the sticks' radius scale)
      if (view.extraCaps.n) { gl.uniform1f(pCap.U('rk'), rk); gl.bindVertexArray(vaoEx); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.extraCaps.n); }
      if (!section && view.otherCaps.n) { gl.uniform1f(pCap.U('rk'), rk); gl.bindVertexArray(vaoOtCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.otherCaps.n); }
      gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST);
      gl.bindVertexArray(null);
      pmark('model_sticks');
    }
    // Coot's mesh drawn (instead of the raymarched one): mesh look, a map radius, segments ready, not the section's tile
    // (the shown map's own lines - autoLines - when the page gives none: every mesh is lines, as the map
    // view's; the ray-marched mesh on voxel planes drew smeared straight segments where a plane lay along the view)
    // the page's lines (setMeshLines; modelmap.js about the centre) when it gives them, else the shown map's own (autoLines);
    // a hidden map: none
    const linesOn = clipm => st.surface === 'mesh' && !st.mapHidden && clipm !== 2 && st.lineTarget !== false && (st.lines.ok || (autoOk() && st.auto.ok && autoNow()));
    // the shown map's own lines are the map shown now (its data, level and grid): another's never stand for it (a
    // map switched while the page's lines were on their way kept the old map's lines, and nomap hid the new one)
    // (and in the style the page's setting gives this map now: volume.js meshStyleFor, Automatic by the grid's cells; the
    // lines say the setting they were made under - st.auto.set)
    const autoStyle = () => window.CelerisVolume.meshStyleFor ? window.CelerisVolume.meshStyleFor(vst.head.shape) : {};
    const autoNow = () => { const a = autoStyle(); return window.CelerisVolume.meshFor(st.auto, vst.data, vst.iso, vst.head.shape, a.style, a.setting); };
    const autoOk = () => !vst.fr && !!vst.data && !!vst.head && !!window.CelerisVolume.meshLinesOf;
    // the shown map's mesh lines (volume.js meshLinesOf: the mesh style's lines on the shown grid at the view's level, box
    // units) when the page gives none (modelmap.js gives the map's own voxels about the view's centre)
    // (made again only when the shown data, level, grid or budget change; frames: none - their
    // CPU bytes are not what is drawn; over the budget - lower on a low-end GPU: none, the ray-marched mesh)
    // Not made when they could not be drawn: the page's lines given or on their way (linesComing: modelmap.js fetching its
    // box about the centre - the whole map's were made meanwhile and kept, 1.4 M segments / 34 MB for 44 k drawn),
    // no line target at this size, a section alone (its tile draws no lines)
    function autoLines(tiles) {
      if (st.auto.src && autoOk() && !autoNow()) autoRelease();     // (another map / level / grid / style: released, not kept while none are made)
      if (st.surface !== 'mesh' || st.mapHidden || st.lines.ok || st.lines.coming || st.lineTarget === false || !autoOk()) return;
      if (!tiles.some(tl => tl.clipm !== 2)) return;
      const V = window.CelerisVolume, A = st.auto, shp = String(vst.head.shape), cap = V.meshBudget(!!vst.strips);
      const a = V.meshStyleFor(vst.head.shape), sty = a.style;
      const k = V.meshFor(A, vst.data, vst.iso, vst.head.shape, sty, a.setting) ? V.meshKeep(A, cap) : 'again';   // (volume.js meshFor / meshKeep)
      if (k === 'same') return;
      if (k === 'over') { autoRelease(); Object.assign(A, {src: vst.data, iso: vst.iso, shp, cap, over: true, sty, set: a.setting}); return; }
      // (a level being dragged: the ray-marched mesh until it rests, then the lines once - volume.js meshSettle)
      const wait = V.meshSettle ? V.meshSettle(vst.levelLive || 0, performance.now()) : 0;
      if (wait > 0) { clearTimeout(st.settleT); st.settleT = setTimeout(() => { st.settleT = 0; if (!st.dead) viewer.redraw(); }, wait + 10); return; }
      const why = {}, r = V.meshLinesOf(vst.data, vst.head.shape, vst.iso, cap, why, sty);
      // (an allocation or upload that failed: ok false, kept for this data / level / grid - the ray-marched mesh)
      const up = !!r && V.uploadSegments(gl, bAutoS, r.seg, r.n);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      Object.assign(A, {ok: up, n: up ? r.n : 0, over: !!why.over, src: vst.data, iso: vst.iso, shp, cap, ms: r ? r.ms : 0, box: r ? {vs: r.vs, vo: r.vo} : null, made: A.made + 1, sty, set: a.setting});
    }
    // a buffer's size on the GPU (autoBytes(): tests - a GL query, a stall: not in meshLines, which modelmap.js reads every tick)
    function bytesOf(b) {
      const was = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); const n = gl.getBufferParameter(gl.ARRAY_BUFFER, gl.BUFFER_SIZE); gl.bindBuffer(gl.ARRAY_BUFFER, was);
      return n;
    }
    // the shown map's own lines released (the page's replace them): the buffer emptied, made again if the page's go
    function autoRelease() {
      if (!st.auto.src) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, bAutoS); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      Object.assign(st.auto, {ok: false, n: 0, over: false, src: null, iso: null, shp: '', cap: 0, box: null});
    }
    const layersOn = clipm => st.mapRadius > 0 && clipm !== 2 && layersN() > 0;          // (in any surface style)
    // the map radius' centre: the point at the view's centre (rotation centre less the pan), box units
    function sphereCentre() {
      const R3 = mat3(vst.q);
      return [0, 1, 2].map(k => vst.ctr[k] - R3[k] * vst.pan[0] - R3[3 + k] * vst.pan[1]);
    }
    // the map's nearest surface for the mesh's front layer (volume.js surfaceDepth with this view's zone and map radius'
    // sphere); null: every layer (graphics meshLayers 'all', the side-by-side view, no float targets)
    function frontDepth(w, h, tile) {
      if (vst.graphics.meshLayers !== 'front' || st.clip === 'beside' || !viewer.surfaceDepth) return null;
      // the depths the lines are drawn within (linePass: the raster near plane, the slab / section / focus cut): a surface
      // cut away there hides nothing
      const E = eyeD(), dn = Math.max(MP.ZN, E - tile.near), df = Math.max(dn, E - tile.far);
      const hd = vst.head, m = Math.max(...hd.shape);
      const R = (st.surface === 'mesh' || st.centreSphere) && st.mapRadius > 0 ? st.mapRadius / (hd.apix || hd.apix_file || 1) / m : 0;
      return viewer.surfaceDepth(w, h, (pr, U) => {
        gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, (st.zoneOn && view.texZ) || dummyZ); gl.uniform1i(U('zw'), 11);
        gl.uniform1i(U('useZone'), st.zoneOn && !!view.texZ); gl.uniform1f(U('zero'), Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min))));
        gl.uniform4f(U('msph'), ...sphereCentre(), R); gl.uniform2f(U('dbounds'), dn, df);
      });
    }
    function linePass(tg, tile, near, far) {
      const hd = vst.head, lk = vst.look, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      const {s, o} = G.voxToBox(hd);
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(tile.x, tile.y, tile.w, tile.h);
      gl.useProgram(pLine); const u = pLine.U;
      gl.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o);
      gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]); gl.uniform1f(u('dist'), eyeD()); gl.uniform1f(u('focal'), focalF()); gl.uniform1f(u('aspect'), tile.w / tile.h);
      gl.uniform1f(u('zA'), MP.ZA); gl.uniform1f(u('zB'), MP.ZB); gl.uniform1f(u('cnear'), near); gl.uniform1f(u('cfar'), far);
      gl.uniform2f(u('vpx'), tile.w, tile.h); gl.uniform1f(u('zn'), MP.ZN);
      const px = tg.w / Math.max(mapCanvas.clientWidth || tg.w, 1);       // device pixels per CSS pixel (half while it turns)
      gl.uniform1f(u('hw'), 0.5 * Math.max(1, st.lines.width * px) + 0.5);
      gl.uniform1i(u('mdep'), 10); gl.uniform1i(u('zw'), 11); gl.uniform1i(u('useZone'), st.zoneOn && !!view.texZ); gl.uniform3f(u('ext'), ...ext);
      gl.uniform4f(u('msph'), ...sphereCentre(), st.mapRadius / (hd.apix || hd.apix_file || 1) / m);
      const own = vst.over && vst.over.base;                             // the Map colour picker, else Coot's blue
      const mainCol = own ? lk.base : st.lines.coot;
      gl.uniform3f(u('col'), ...mainCol); gl.uniform3f(u('bg'), ...bgOf(lk, false));     // (the lines: no display gamma)
      gl.uniform1f(u('cue'), st.lines.cue); gl.uniform3f(u('fogz'), ...fogRange());
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.dep);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, view.texZ || dummyZ);
      scolUniforms(u);
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, tg.front || dummyT2); gl.uniform1i(u('surfZ'), 14);
      gl.uniform1f(u('zbias'), 1.5 / Math.max(...hd.shape));          // (a voxel and a half of the shown grid)
      gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);   // (into tg.fboL)
      // the order (meshOrder: the Maps panel's list from the bottom up; '__main' = the view's own mesh) decides which
      // colour shows where two meshes' lines coincide (LEQUAL: the later one); elsewhere the depth test decides
      // (a buffer made under another mesh style setting than the page's now - lines on their way after a change - is not
      // drawn; drawn: what this pass drew, linesDrawn)
      const fresh = set => set === undefined || !window.CelerisMapMesh || !window.CelerisMapMesh.style || set === window.CelerisMapMesh.style();
      const drawn = st.linesDrawn = [];
      const ord = st.meshOrder ? st.meshOrder.concat(['__main', ...meshLayers.keys()].filter(k => !st.meshOrder.includes(k))) : ['__main', ...meshLayers.keys()];
      for (const k of ord) {
        gl.uniform1i(u('meshFront'), k === '__main' && !!tg.front);       // (the shown map's own mesh: its front layer)
        if (k === '__main') {
          if (linesOn(tile.clipm) && st.lines.ok && st.lines.n) {
            if (fresh(st.lines.set)) { gl.uniform3f(u('col'), ...mainCol); gl.bindVertexArray(vaoLine); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, st.lines.n); drawn.push({id: k, n: st.lines.n, setting: st.lines.set}); }
          } else if (linesOn(tile.clipm) && !st.lines.ok && st.auto.n && fresh(st.auto.set)) {      // (shown voxels to box units: meshBoxOf)
            drawn.push({id: k, n: st.auto.n, style: st.auto.sty, setting: st.auto.set, auto: true});
            gl.uniform3f(u('vs'), ...st.auto.box.vs); gl.uniform3f(u('vo'), ...st.auto.box.vo);
            gl.uniform3f(u('col'), ...mainCol); gl.bindVertexArray(vaoAuto); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, st.auto.n);
            gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o);
          }
          continue;
        }
        const L = meshLayers.get(k);
        if (L && L.n && (L.traced || !tracedNow()) && fresh(L.set)) { gl.uniform3f(u('col'), ...L.col); gl.bindVertexArray(L.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, L.n); drawn.push({id: k, n: L.n, setting: L.set}); }
      }
      gl.bindVertexArray(null); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST);
    }
    // K: every uniform value the pass sets, in order (scene(): a frame whose values and 3D textures are the frame before's may keep pixels)
    function compositePass(tg, tile, clipm, near, far, plane, K, keep, wkeys) {
      const g = recorder(K), pr = wkeys ? view.pCompK : pComp;
      const hd = vst.head, lk = vst.look, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.useProgram(pr); const u = pr.U;
      g.uniform1i(u('vol'), 0); g.uniform1i(u('occ'), 3); g.uniform1i(u('zw'), 11); g.uniform1i(u('mcol'), 9); g.uniform1i(u('mdep'), 10);
      g.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); g.uniform3f(u('ctr'), ...vst.ctr); g.uniform2f(u('pan'), vst.pan[0], vst.pan[1]);
      g.uniform1f(u('dist'), eyeD()); g.uniform1f(u('focal'), focalF()); g.uniform1f(u('aspect'), tile.w / tile.h); g.uniform4f(u('tile'), tile.x, tile.y, tile.w, tile.h);
      g.uniform3f(u('ext'), ...ext); g.uniform3f(u('base'), ...lk.base); g.uniform3f(u('bg'), ...bgOf(lk));
      const ccOn = !!(vst.useCol && vst.texC);         // (the viewer's colour volume: local resolution, another map's values)
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_3D, ccOn ? vst.texC : dummyZ);
      g.uniform1i(u('ccol'), 4); g.uniform1i(u('useCcol'), ccOn); g.uniform2f(u('crange'), ...(vst.crange || [0, 1])); g.uniform1i(u('cmap'), vst.cmap || 0);
      g.uniform1f(u('iso'), vst.iso); g.uniform1f(u('zero'), Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min))));
      // (coarse: volume.js draw's motion ladder; the march's step 1.5 x longer at level 1, 2 x at fewer pixels)
      // (a low-end GPU - volume.js st.lowEnd - always the 2 x step and the lighter shading)
      const moving = !!vst.coarse, steps = Math.min(900, 3 * m) / (software ? 2 : 1) / Math.max(vst.lowEnd ? 2 : 1, [1, 1.5, 2, 2][vst.motionLevel || 0]);
      g.uniform1f(u('dt'), Math.hypot(...ext) / steps);
      g.uniform1i(u('smode'), st.surface === 'mesh' ? 2 : st.surface === 'transparent' ? 1 : 0);
      g.uniform1i(u('aoLayers'), moving ? 1 : 1024);   // (transparent: occlusion traced at every boundary when still)
      g.uniform1i(u('mFront'), vst.graphics.meshLayers === 'front' && st.clip !== 'beside'); g.uniform1f(u('mFrontB'), 1.5 / Math.max(...vst.head.shape));
      g.uniform1f(u('salpha'), Math.max(0.1, 1 - st.transparency));
      g.uniform1i(u('useZone'), st.zoneOn && !!view.texZ); g.uniform3f(u('zlo'), ...st.zlo); g.uniform3f(u('zhi'), ...st.zhi);
      {                                              // the mesh's map radius (Coot's; Å -> world units of the view, 1 / m per voxel)
        const R = (st.surface === 'mesh' || st.centreSphere) && st.mapRadius > 0 && clipm !== 2 ? st.mapRadius / (hd.apix || hd.apix_file || 1) / m : 0;
        const R3 = mat3(vst.q), cx = [0, 1, 2].map(k => vst.ctr[k] - R3[k] * vst.pan[0] - R3[3 + k] * vst.pan[1]);
        g.uniform4f(u('msph'), cx[0], cx[1], cx[2], R);
      }
      g.uniform2f(u('gray'), ...grayRange());
      g.uniform1i(u('nomap'), linesOn(clipm) || !!st.mapHidden);
      g.uniform1i(u('clipm'), clipm); g.uniform1f(u('cnear'), near); g.uniform1f(u('cfar'), far); g.uniform1f(u('cplane'), plane);
      g.uniform3f(u('fogz'), ...fogRange()); g.uniform3f(u('fogm'), ...fogRange()); g.uniform1f(u('zA'), MP.ZA); g.uniform1f(u('zB'), MP.ZB);
      { const cx = G.contextOf(st.context), on = st.sel >= 0;
        g.uniform3f(u('ctxs'), on ? cx.desat : 0, on ? cx.bg : 0, 0); g.uniform3f(u('fogc'), ...(on ? contextFog(cx) : [0, 0, 0])); }
      {                                              // the model's ambient occlusion (material full): 3 A, not on software renderers
        // (the model lighting pass ran: its occlusion instead of the screen's)
        const aoK = software || tg.litNow ? 0 : Math.min(1, material().ao * vst.graphics.ao), ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        g.uniform1f(u('aoK'), aoK); g.uniform1f(u('aoR'), 3.0 * ka * vst.graphics.radius);
      }
      const occOn = !!vst.texO && vst.oIso >= 0;
      // no skipping on software renderers: SwiftShader's mip of a few filled voxels reads 0, and small blobs (a ligand's) vanished
      g.uniform1i(u('occOn'), occOn); g.uniform1i(u('skip'), occOn && vst.iso >= vst.oIso && !vst.noSkip && !!vst.skipChecked && !software);
      g.uniform1f(u('skipLod'), Math.log2(16 / vst.of)); g.uniform1f(u('skipD'), 7 / m);
      g.uniform1f(u('ovox'), vst.of / m);
      const Rk = 0.5 * (hd.extent || 0.8);
      g.uniform1f(u('reach'), vst.graphics.radius * Math.max(0.9 * Rk, 12 * vst.of / m));
      const budget = window.CelerisVolume.graphicsBudget(vst.graphics, moving, software, !!vst.reduce);   // (Ultra as High: volume.js's contention gate)
      window.CelerisVolume.graphicsUniforms(g, u, vst.graphics, budget);
      g.uniform1i(u('modelSamples'), budget.modelSamples); g.uniform1i(u('mnorm'), 13); g.uniform1i(u('modelLit'), !!tg.litNow);
      g.uniform1f(u('contactRadius'), vst.graphics.radius * 3 / boxA(hd) * Math.max(...G.gridOf(hd).ext));
      g.uniform1i(u('light'), {simple: 0, soft: 1, full: 2}[vst.light] || 0);
      // a mesh line about every Angstrom, at least every voxel; further apart only when they would come closer than 4.5 pixels
      const vox = (hd.apix || hd.apix_file || 1), cellPx = tile.h * focalF() / (2 * Math.max(eyeD(), 1e-3) * m);
      g.uniform1f(u('meshStep'), Math.max(1, Math.round(1.0 / vox)) * Math.pow(2, Math.max(0, Math.ceil(Math.log2(4.5 / Math.max(cellPx, 1e-3))))));
      g.uniform1f(u('pxk'), 2 / (focalF() * tile.h));
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, tg.litNow ? tg.lit : tg.col);
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.dep);
      gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, tg.norm || tg.col);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, view.texZ || dummyZ);
      scolUniforms(u, g); sopUniforms(u, g);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, vst.texV);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, vst.texO || dummyZ);
      const kept = !!(keep && keep());
      if (wkeys) { gl.uniform1i(u('keep'), kept); gl.uniform1i(u('pcol'), 14); gl.uniform1i(u('pkey'), 15); }
      // (a low-end GPU: the tile in strips sized by their measured time, each flushed - volume.js drawStrips)
      if (vst.strips && viewer.drawStrips) viewer.drawStrips(tile.x, tile.y, tile.w, tile.h, 'comp'); else gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    // the section's greys: black a little below the solvent's level, white at the strongest 0.2 % of the shown cube
    function grayRange() {
      const hd = vst.head, d = vst.data0 || vst.data;
      if (st.grayHead === hd && st.gray) return st.gray;
      const zero = Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min)));
      let hi = 1;
      if (d) {
        const h = new Float64Array(256), stp = Math.max(1, Math.floor(d.length / 2e6));
        for (let i = 0; i < d.length; i += stp) h[d[i]]++;
        let c = 0, tot = 0; for (let k = 0; k < 256; k++) tot += h[k];
        for (let k = 255; k >= 0; k--) { c += h[k]; if (c >= 0.002 * tot) { hi = k / 255; break; } }
      }
      st.gray = [zero, Math.max(hi, zero + 0.02)]; st.grayHead = hd;
      return st.gray;
    }
    // view depths where the fog starts and ends, and its strength there (G.fogRange; model, map and mesh share it, every
    // look). A residue in focus: nothing in front of the centre and depth_from_a behind it is fogged (what you look at keeps
    // its colour), then a smooth fade over depth_len_a to the background colour (the Fog slider: how much of it at the end;
    // at 100 % what lies beyond is not drawn at all). The whole model: the fade from the centre over 1.5 x its radius.
    function fogRange() {
      const hd = vst.head, bA = boxA(hd), ka = Math.max(...G.gridOf(hd).ext) / bA;    // box units per A
      return G.fogRange({fog: st.fog, focused: st.focused >= 0, dist: eyeD(), ka, from_a: st.depth_from_a, len_a: st.depth_len_a, radius: st.fogR || 0.4});
    }
    // the context's fade with depth (modelgeom contextFog): from the centre to where the focus's fog ends
    function contextFog(cx) {
      const hd = vst.head, ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      return G.contextFog({fog: st.fog, focused: st.focused >= 0, dist: eyeD(), ka, from_a: st.depth_from_a, len_a: st.depth_len_a, radius: st.fogR || 0.4}, cx);
    }
    function look() { return LOOKS[st.look] || LOOKS.bright; }
    // the slab's depth in front of the centre (A): its own, or its anchor's along the view axis now
    function slabDepthA() {
      if (!st.clip_anchor) return st.clip_depth_a;
      const cam = viewer.camera(), hd = viewer.head; if (!cam || !hd) return st.clip_depth_a;
      const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), r = cam.rot, P = st.clip_anchor;
      return ((P[0] - cam.ctr[0]) * r[6] + (P[1] - cam.ctr[1]) * r[7] + (P[2] - cam.ctr[2]) * r[8]) / k;
    }
    // what the clip keeps along the view (A from the centre, positive toward the viewer): {hi, lo} (+-Infinity: no plane
    // on that side), null: no clip of this kind. A slab = its two planes; planes (ChimeraX's
    // front and back clip): the front plane at -clip_front_a, the back one at -clip_back_a, each on or off. Every
    // consumer - the tiles, the lighting maps' cut, the tracer's clip, picking, labels - reads this one band
    function clipBand() {
      if (st.clip === 'slab') { const d = slabDepthA(), th = st.clip_thick_a; return {hi: d + th / 2, lo: d - th / 2}; }
      if (st.clip !== 'planes') return null;
      const f = st.clip_front_a, b = st.clip_back_a, on = v => v !== null && v !== undefined && isFinite(v);
      if (!on(f) && !on(b)) return null;
      return {hi: on(f) ? -f : Infinity, lo: on(b) ? -b : -Infinity};
    }
    // an atom (its index) the clip removes: not drawn, so never picked (atomAt / atomNear / pointAt)
    function clippedAtom(i) {
      const B = clipBand(); if (!B) return false;
      const hd = vst.head; if (!hd) return false;
      const {s, o} = G.voxToBox(hd), k = Math.max(...G.gridOf(hd).ext) / boxA(hd), m = mat3(vst.q);
      let z = 0; for (let j = 0; j < 3; j++) z += (view.X[3 * i + j] * s[j] + o[j] - vst.ctr[j]) * m[6 + j];
      z /= k;
      return z > B.hi || z < B.lo;
    }
    function material() { return MATERIALS[st.material] || MATERIALS.standard; }
    // the look's light under the material: (ambient, key, head, specular), (rim, exponent)
    // (the material's lit balance while the model lighting pass runs this frame: st.msOn, set by msPrepare before the passes)
    // (with the key light's shadow on - 'full' lighting - the ambient x 0.8: the shadowed key carries more of the shape, and
    // the open faces stay as bright as before: 3J5P under Studio's soft studio, the 90th percentile of the model's pixels 171
    // before the lighting pass, 194 with it at the full ambient, 171 at 0.8)
    function light() { const L = look(), M0 = material(), M = st.msOn && M0.lit ? (st.keyOn ? Object.assign({}, M0.lit, {amb: 0.8 * M0.lit.amb}) : M0.lit) : M0; return [[L.lk[0] * M.amb, L.lk[1] * M.key, L.lk[2] * M.head, L.lk[3] * M.spec], [L.lk2[0] * M.rim, L.lk2[1]]]; }
    // the background: white for a saved image that asks for it, black under the Coot look, else the viewer's
    // the background as the scene's shaders take it: their output is raised to 1/1.1 (FS_COMP's display gamma), so the
    // colour given to them is bg^1.1 and the background drawn is the chosen colour exactly (volume.js sceneBg the same)
    function bgOf(lk, gamma = true) { return (vst.bgOut === 'white' ? [1, 1, 1] : look().bg || lk.bg).map(x => gamma ? Math.pow(Math.max(0, x), 1.1) : x); }
    // ------------------------------------------------------------------ the model lighting (FS_MSL; see VS_CAP_SH)
    // msOn: an enhanced target (quality auto / high / ultra), a GPU, a material with occlusion; the atlas of MS_N
    // directions (tiles of msTile px: 512, 256 on a low-end GPU) made again only when the model's shape changes; the key
    // light's map (keyTile px) when the lighting is 'full' with shadows, made again when the view turns. While the view
    // moves slowly (vst.coarse: the frame-time ladder) 16 of the directions and no key shadow.
    const MS_N = 64, MS_DIRS = G.shadowDirections(MS_N), MS_FLAT = new Float32Array(MS_DIRS.flat());
    const ms = {tex: null, fbo: null, S: 0, G: 8, key: '', lc: [0, 0, 0], lk: 1, ms: 0, at: -1e9, timer: 0, kTex: null, kFbo: null, kS: 0, kKey: '', kB: null, kMs: 0, builds: 0, keyBuilds: 0};
    // a low-end GPU: the viewer's own finding (volume.js lowEndHw / lowEnd: the frame-time ladder, exemplar-map-speed),
    // else the renderer's name (an integrated GPU, as volume.js tells it); the GPU's texture and renderbuffer limits
    const RENDERER = (() => { try { const e = gl.getExtension('WEBGL_debug_renderer_info'); return String(e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)); } catch (e) { return ''; } })();
    const lowEndName = /intel|iris|uhd graphics|hd graphics|integrated|mali|adreno|powervr/i.test(RENDERER);
    const lowEnd = () => !!(vst.lowEndHw || vst.lowEnd || (vst.lowEndHw === undefined && lowEndName));
    let texLim = 0;                                   // (read once: a round trip in Firefox)
    const texLimit = () => texLim || (texLim = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)));
    function msWanted() {
      return !!view.pMsl && lightSw && vst.graphics.quality !== 'fast' && material().ao > 0 && vst.graphics.ao > 0;
    }
    const keyWanted = () => !!view.pMsl && lightSw && vst.graphics.quality !== 'fast' && vst.light === 'full' && vst.graphics.shadow > 0;
    function depthAtlas(size) {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
      const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t, 0);
      gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!ok) { gl.deleteTexture(t); gl.deleteFramebuffer(f); return null; }
      return {t, f};
    }
    // the near cut of a residue in focus (scene(): focusNear) or a slab's two planes, in box units [n, w, lo]: a point p
    // is hidden when n . p > w or n . p < lo (-1e30: no far plane); null without one. The occlusion then depends on the
    // view: made again (throttled) as it turns. (The slab since rt-clip: before, its view kept the screen-space
    // occlusion - dotted contact-shadow arcs on cut sheets - while the traced picture removes what the slab cuts away)
    function msCut() {
      if (!vst.head) return null;
      const k = Math.max(...G.gridOf(vst.head).ext) / boxA(vst.head), m = mat3(vst.q), nrm = [m[6], m[7], m[8]];
      const nc = nrm[0] * vst.ctr[0] + nrm[1] * vst.ctr[1] + nrm[2] * vst.ctr[2];
      const B = clipBand(), focus = st.focused >= 0 && st.front_a < 40;
      // (a back plane alone keeps a focus's near cut, as the tiles and the tracer do)
      if (B) return [nrm[0], nrm[1], nrm[2], B.hi < Infinity ? B.hi * k + nc : focus ? st.front_a * k + nc : 1e9, B.lo > -Infinity ? B.lo * k + nc : -1e30];
      if (!focus) return null;
      return [nrm[0], nrm[1], nrm[2], st.front_a * k + nc, -1e30];
    }
    // the model's bounding sphere (box units) and what the occlusion depends on (the cut rounded: 0.02 in its normal,
    // half an A in its place)
    function msShape() {
      const hd = vst.head, c = msCut(), k = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      const cut = c ? c.slice(0, 3).map(x => Math.round(x / 0.02)).join(',') + ':' + Math.round(c[3] / (0.5 * k)) + ':' + (c[4] > -1e29 ? Math.round(c[4] / (0.5 * k)) : '-') : '-';
      // (shapeRev, not geoRev: new colours cast the same shadows. A selection with its context hidden leaves the ribbon and
      // the nucleotides out of msDraw; the instances are drawn apart)
      const hideRib = st.sel >= 0 && !G.contextOf(st.context).show ? 1 : 0;
      return [st.shapeRev, st.width, look().width, st.mode, st.xyzRev, String(hd.shape), hd.apix_file, hd.crop_start ? String(hd.crop_start) : '', cut, hideRib, instOn() ? view.instBuilt : '-'].join('|');
    }
    function msBounds() {
      const hd = vst.head, {s, o} = G.voxToBox(hd), lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < view.n; i++) for (let k = 0; k < 3; k++) { const v = view.X[3 * i + k] * s[k] + o[k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
      if (!(lo[0] <= hi[0])) return null;
      const c = [0, 1, 2].map(k => 0.5 * (lo[k] + hi[k])), ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      let r = 0;
      for (let i = 0; i < view.n; i++) { let d = 0; for (let k = 0; k < 3; k++) d += (view.X[3 * i + k] * s[k] + o[k] - c[k]) ** 2; if (d > r) r = d; }
      return {c, r: Math.sqrt(r) + 4 * ka};                // (+ 4 A: radii, a ball's vdW radius, the ribbon's width)
    }
    // the drawn model's depth in light space (the bound target and viewport): ribbon, capsules, extra traces
    function msDraw(B, lc, lk) {
      const hd = vst.head, {s, o} = G.voxToBox(hd), rk = (1 / boxA(hd)) * Math.max(...G.gridOf(hd).ext), cx = G.contextOf(st.context);
      const cut = msCut() || [0, 0, 1, 1e9, -1e30];
      if (st.mode === 'ribbon' && (view.rib.ni || instOn()) && !(st.sel >= 0 && !cx.show)) {
        gl.useProgram(view.pMeshSh); const u = view.pMeshSh.U;
        gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o); gl.uniformMatrix3fv(u('lb'), false, B); gl.uniform3f(u('lc'), ...lc); gl.uniform1f(u('lk'), lk);
        gl.uniform4f(u('cut'), ...cut.slice(0, 4)); gl.uniform1f(u('cutLo'), cut[4]);
        gl.bindVertexArray(vaoMesh); gl.drawElements(gl.TRIANGLES, view.rib.ni, gl.UNSIGNED_INT, 0);
        if (st.ribCapN) { gl.bindVertexArray(vaoRibCap); gl.drawElements(gl.TRIANGLES, st.ribCapN, gl.UNSIGNED_INT, 0); }
        if (view.nuc && view.nuc.mesh.ni) { gl.bindVertexArray(vaoNuc); gl.drawElements(gl.TRIANGLES, view.nuc.mesh.ni, gl.UNSIGNED_INT, 0); }
        if (instOn() && view.pMeshShI) {                    // (the instances' depth in light space too)
          gl.useProgram(view.pMeshShI); const ui = view.pMeshShI.U;
          gl.uniform3f(ui('vs'), ...s); gl.uniform3f(ui('vo'), ...o); gl.uniformMatrix3fv(ui('lb'), false, B); gl.uniform3f(ui('lc'), ...lc); gl.uniform1f(ui('lk'), lk);
          gl.uniform4f(ui('cut'), ...cut.slice(0, 4)); gl.uniform1f(ui('cutLo'), cut[4]);
          drawInstances(view.pMeshShI);
        }
      }
      gl.useProgram(view.pCapSh); const u = view.pCapSh.U;
      gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o); gl.uniformMatrix3fv(u('lb'), false, B); gl.uniform3f(u('lc'), ...lc); gl.uniform1f(u('lk'), lk);
      gl.uniform1f(u('rk'), rk * st.width * look().width); gl.uniform4f(u('cut'), ...cut.slice(0, 4)); gl.uniform1f(u('cutLo'), cut[4]);
      if (view.caps.n) { gl.bindVertexArray(vaoCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.caps.n); }
      if (st.mode === 'ribbon' && view.nuc && view.nucCaps.n && !(st.sel >= 0 && !cx.show)) { gl.bindVertexArray(vaoNuCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.nucCaps.n); }
      if (view.extraCaps.n) { gl.uniform1f(u('rk'), rk); gl.bindVertexArray(vaoEx); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.extraCaps.n); }
      if (view.otherCaps.n) { gl.uniform1f(u('rk'), rk); gl.bindVertexArray(vaoOtCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, view.otherCaps.n); }
      if (view.others.n && view.pMeshSh) {                       // (other structures' ribbons in light space too)
        gl.useProgram(view.pMeshSh); const um = view.pMeshSh.U;
        gl.uniform3f(um('vs'), ...s); gl.uniform3f(um('vo'), ...o); gl.uniformMatrix3fv(um('lb'), false, B); gl.uniform3f(um('lc'), ...lc); gl.uniform1f(um('lk'), lk);
        gl.uniform4f(um('cut'), ...cut.slice(0, 4)); gl.uniform1f(um('cutLo'), cut[4]);
        gl.bindVertexArray(vaoOt); gl.drawArrays(gl.TRIANGLES, 0, view.others.n);
      }
      gl.bindVertexArray(null);
    }
    function msState(on) {
      gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST);
      if (on) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true); gl.clearDepth(1); }
    }
    // the occlusion atlas for the present shape (true: ready)
    function msBuild() {
      let S = lowEnd() ? 256 : 512;
      while (S > 64 && S * ms.G > texLimit()) S >>= 1;   // (the atlas within the GPU's texture / renderbuffer size)
      const key = msShape() + '|' + S;
      if (ms.tex && ms.key === key) return true;
      // a model that keeps changing (a refinement's stream, a pull, a morph) keeps the occlusion made at most 400 ms ago
      // (atoms move a little between updates) and gets its own once it rests or 400 ms have passed
      const t0 = performance.now();
      const exporting = !!vst.scale || !!vst.videoFrame || !!(viewer.raytrace && viewer.raytrace.exporting);
      if (ms.tex && ms.S === S && t0 - ms.at < 400 && !exporting) {   // (an export - a still, a movie's frame, a traced export -: exact)
        // (the redraw that makes the rest; never during a traced export - a redraw restarts its samples - and cleared by
        // any exact rebuild before it)
        clearTimeout(ms.timer); ms.timer = setTimeout(() => { ms.timer = 0; if (!st.dead && !(viewer.raytrace && viewer.raytrace.exporting)) viewer.redraw(); }, 420 - (t0 - ms.at));
        return true;
      }
      const b = msBounds(); if (!b) return false;
      if (!ms.tex || ms.S !== S) {
        if (ms.tex) { gl.deleteTexture(ms.tex); gl.deleteFramebuffer(ms.fbo); ms.tex = null; }
        const a = depthAtlas(S * ms.G); if (!a) return false;
        ms.tex = a.t; ms.fbo = a.f; ms.S = S;
      }
      ms.lc = b.c; ms.lk = 1 / b.r;
      gl.bindFramebuffer(gl.FRAMEBUFFER, ms.fbo); msState(true);
      gl.viewport(0, 0, S * ms.G, S * ms.G); gl.clear(gl.DEPTH_BUFFER_BIT);
      for (let k = 0; k < MS_N; k++) {
        gl.viewport((k % ms.G) * S, Math.floor(k / ms.G) * S, S, S);
        msDraw(G.lightBasis(MS_DIRS[k]), ms.lc, ms.lk);
      }
      ms.key = key; ms.ms = performance.now() - t0; ms.builds++; ms.at = performance.now();
      clearTimeout(ms.timer); ms.timer = 0;            // (made exactly: a rebuild still pending would only redraw)
      return true;
    }
    // the key light's shadow map for this turn of the view (world direction = the view's rotation x keyDir)
    function keyBuild() {
      let S = lowEnd() ? 1024 : 2048; const g = vst.graphics, q = vst.q;
      while (S > 256 && S > texLimit()) S >>= 1;
      const key = [ms.key, S, g.azimuth, g.elevation, q.map(x => x.toFixed(6))].join('|');
      if (ms.kTex && ms.kKey === key) return true;
      const t0 = performance.now();
      if (!ms.kTex || ms.kS !== S) {
        if (ms.kTex) { gl.deleteTexture(ms.kTex); gl.deleteFramebuffer(ms.kFbo); ms.kTex = null; }
        const a = depthAtlas(S); if (!a) return false;
        ms.kTex = a.t; ms.kFbo = a.f; ms.kS = S;
      }
      const az = g.azimuth * Math.PI / 180, el = g.elevation * Math.PI / 180, e = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
      const m = mat3(q), d = [0, 1, 2].map(i => m[i] * e[0] + m[3 + i] * e[1] + m[6 + i] * e[2]), L = Math.hypot(...d);
      ms.kB = G.lightBasis(d.map(x => x / L));
      gl.bindFramebuffer(gl.FRAMEBUFFER, ms.kFbo); msState(true);
      gl.viewport(0, 0, S, S); gl.clear(gl.DEPTH_BUFFER_BIT);
      msDraw(ms.kB, ms.lc, ms.lk);
      ms.kKey = key; ms.kMs = performance.now() - t0; ms.keyBuilds++;
      return true;
    }
    // before the frame's passes: the maps this frame needs (false: the lighting pass is off this frame)
    function msPrepare() {
      st.msOn = false; st.keyOn = false;
      if (!msWanted() && !keyWanted()) return false;
      // section, side by side: the screen-space occlusion of before (the section's tile draws every atom); a residue in
      // focus, a slab (rt-clip): their cut is in the maps (msCut)
      if (st.clip !== 'off' && st.clip !== 'slab' && st.clip !== 'planes') return false;
      try {
        if (!msBuild()) return false;
        st.msOn = msWanted();
        st.keyOn = keyWanted() && !vst.coarse && keyBuild();
      } catch (e) { console.warn('model lighting', e); view.pMsl = null; return false; }
      return st.msOn || st.keyOn;
    }
    // the lighting pass of one tile: the model target's colour -> tg.lit
    function msPass(tg, tile) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboLit);
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(tile.x, tile.y, tile.w, tile.h);
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
      gl.useProgram(view.pMsl); const u = view.pMsl.U;
      const units = [[16, tg.col, 'mcol'], [17, tg.dep, 'mdep'], [18, tg.norm, 'mnorm'], [19, tg.share, 'mshare'], [20, ms.tex, 'msTex'], [21, st.keyOn ? ms.kTex : ms.tex, 'keyTex']];
      for (const [k, t, name] of units) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u(name), k); }
      gl.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]);
      gl.uniform1f(u('dist'), eyeD()); gl.uniform1f(u('focal'), focalF()); gl.uniform1f(u('aspect'), tile.w / tile.h); gl.uniform4f(u('tile'), tile.x, tile.y, tile.w, tile.h);
      gl.uniform1f(u('zA'), MP.ZA); gl.uniform1f(u('zB'), MP.ZB);
      gl.uniform3fv(u('msDir'), MS_FLAT); gl.uniform1i(u('msG'), ms.G); gl.uniform1f(u('msS'), ms.S);
      gl.uniform1i(u('msN'), st.msOn ? (vst.coarse ? 16 : lowEnd() ? 32 : MS_N) : 0);   // (low-end: 32 of the 64)
      gl.uniform1i(u('msTaps'), vst.coarse || lowEnd() ? 1 : 2); gl.uniform1f(u('msBlur'), st.msBlur || 2.0);
      gl.uniform3f(u('lc'), ...ms.lc); gl.uniform1f(u('lk'), ms.lk);
      gl.uniform1f(u('msK'), Math.min(1, material().ao * vst.graphics.ao));
      gl.uniform1i(u('keyOn'), !!st.keyOn); gl.uniformMatrix3fv(u('keyB'), false, ms.kB || [1, 0, 0, 0, 1, 0, 0, 0, 1]);
      gl.uniform1f(u('keyS'), ms.kS || 1); gl.uniform1f(u('keyK'), Math.min(1, vst.graphics.shadow)); gl.uniform1i(u('msDebug'), st.msDebug | 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      for (const [k] of units) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, null); }
      gl.disable(gl.SCISSOR_TEST);
    }
    function msFree() {
      clearTimeout(ms.timer);
      for (const t of [ms.tex, ms.kTex]) if (t) gl.deleteTexture(t);
      for (const f of [ms.fbo, ms.kFbo]) if (f) gl.deleteFramebuffer(f);
      ms.tex = ms.kTex = ms.fbo = ms.kFbo = null; ms.key = ms.kKey = '';
    }
    // per-pass times for profiling (window.celerisPassTimes = true, read with volume.js's st.passMs: gl.finish() after each
    // pass, ms in st.stats.passMs; off: prof stays null and nothing is waited for; scripts/studio_looks.py --passes).
    // SwiftShader, 6CVM (37k atoms) in EMD-7770 at 800 x 709 px: composite 8 - 14 s a whole frame (0.4 - 0.7 s with its
    // tiles kept), ribbon / sticks / lighting maps / lines < 1 ms each
    let prof = null;
    const pmark = k => { if (!prof) return; gl.finish(); const t = performance.now(); prof[k] = +((prof[k] || 0) + t - prof._t).toFixed(2); prof._t = t; };
    function scene(w, h) {
      if (st.dead || !vst.head || !vst.texV) return;
      prof = window.celerisPassTimes ? (gl.finish(), {_t: performance.now()}) : null;
      depthRange(eyeD());
      // a frame of the view's own size frees a target an export left that is larger (an export's 2x targets: ~40 bytes a
      // pixel, 320 MB at 8 M pixels - they stayed until a third size came)
      // (only a target no live frame ever used - an export's own size -, and larger than this frame's: never one the view
      // itself turns between, as the moving frames' smaller sizes)
      const exportFrame = !!vst.scale || !!vst.videoFrame;
      if (!exportFrame) for (const [key, t] of [...targets]) if (!t.usedLive && t.w * t.h > w * h) { freeTarget(t); targets.delete(key); }
      const target0 = gl.getParameter(gl.FRAMEBUFFER_BINDING), tg = target(w, h);    // (making a target changes the binding)
      if (!exportFrame) tg.usedLive = true;
      st.lineTarget = !!tg.fboL;                     // (a line layer could not be made at this size: no lines)
      if (!tg.fboL) st.lineTargetFail = w + 'x' + h;
      const hd = vst.head, bA = boxA(hd), k = Math.max(...G.gridOf(hd).ext) / bA;   // box units per A
      const d = (st.clip_anchor ? slabDepthA() : st.clip_depth_a) * k, th = st.clip_thick_a * k;
      const focusNear = st.focused >= 0 && st.front_a < 40 ? st.front_a * k : 1e6;    // a focused view: what is close to the eye out of the way
      let tiles;
      const full = {x: 0, y: 0, w, h};
      if (st.clip === 'beside') {
        const w1 = Math.floor(w / 2);
        tiles = [{x: 0, y: 0, w: w1, h, clipm: 1, near: d, far: -1e6, plane: 0},
                 {x: w1, y: 0, w: w - w1, h, clipm: 2, near: d + th / 2, far: d, plane: d, section: true}];
      } else if (st.clip === 'slab' || st.clip === 'planes') {
        // (the band's planes; an open side as no clip there - planes with only a back one: no cut face, a focus's near cut)
        const B = clipBand() || {hi: Infinity, lo: -Infinity}, open = !(B.hi < Infinity);
        tiles = [Object.assign({clipm: open ? (st.focused >= 0 ? 3 : 0) : 1, near: open ? focusNear : B.hi * k, far: B.lo > -Infinity ? B.lo * k : -1e6, plane: 0}, full)];
      }
      else if (st.clip === 'section') tiles = [Object.assign({clipm: 2, near: d + th / 2, far: d, plane: d, section: true}, full)];
      else tiles = [Object.assign({clipm: st.focused >= 0 ? 3 : 0, near: focusNear, far: -1e6, plane: 0}, full)];
      st.tiles = tiles;
      pmark('targets');
      const lightOn = !!tg.fboLit && msPrepare();      // (the model lighting's maps first: they bind their own targets)
      if (!lightOn) st.msOn = st.keyOn = false;
      pmark('lighting_maps');
      autoLines(tiles);                              // (after the line target and the tiles: made only when drawn)
      pmark('auto_lines');
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
      gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const tl of tiles) modelPass(tg, tl, tl.near, tl.far, !!tl.section);
      gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
      if (lightOn) for (const tl of tiles) msPass(tg, tl);
      pmark('model_lighting');
      tg.litNow = lightOn;
      const aa = !software && vst.graphics.quality === 'fast';    // FXAA still and moving (other qualities: the screen pass's)
      // the composite: into the kept-pixel targets once a target has them (then copied / smoothed onto the picture), else
      // as before. A tile keeps the pixels of the frame before when its key (the uniforms, the 3D textures' writes, the
      // tile) is that frame's; not for a solid map under full lighting (its contact shadows read the model's depth at
      // other pixels). Only while frames repeat the one before (the extra outputs and the copy cost 15 - 20 % of a frame
      // that marches the map: ANGLE on an RTX 5080), never while the view turns
      const kp = !vst.moving && tg.lastSame && tg.kp, cur = kp && kp[tg.kpi], prev = kp && kp[1 - tg.kpi], keys = [];
      // (vst.wantFull: volume.js asks for a whole frame now and then while a stream is reduced - its time lets the ladder climb back)
      const keepOk = !!kp && tg.kpOk && !(vst.light === 'full' && st.surface === 'solid') && !st.noKeep && !vst.wantFull;
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, prev ? prev.col : tg.col);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, prev ? prev.key : null);
      const fbComp = kp ? cur.fbo : aa ? tg.fboC : target0;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbComp);
      // the composite's fades (FS_COMP oaux) into the scene target's aux texture (volume.js sceneAux; FS_POST fadeOutline:
      // an outline fades as the surface it outlines) - only while something can be faded (the depth cue, or a residue in
      // focus with a context that fades): else no extra output, the picture as before
      const cxF = G.contextOf(st.context);
      const fadeOn = !!vst.sceneAux && (fbComp !== target0 || target0 === vst.fbo)
        && (fogRange()[2] > 0 || (st.sel >= 0 && (cxF.desat > 0 || cxF.bg > 0 || contextFog(cxF)[2] > 0)));
      const slot = kp ? 2 : 1, CA = gl.COLOR_ATTACHMENT0;
      if (fbComp !== target0) {                      // (a target of ours: the aux attached while wanted, detached after)
        const want = fadeOn ? vst.sceneAux : null;
        if (fbComp.celerisAux !== want) { gl.framebufferTexture2D(gl.FRAMEBUFFER, CA + slot, gl.TEXTURE_2D, want, 0); fbComp.celerisAux = want; }
      }
      if (fadeOn) gl.drawBuffers(kp ? [CA, CA + 1, CA + 2] : [CA, CA + 1]);
      else if (kp) gl.drawBuffers([CA, CA + 1]);
      st.keptTiles = 0;
      tiles.forEach((tl, i) => {
        const K = [gl.celerisTex3d, tl.x, tl.y, tl.w, tl.h];
        compositePass(tg, tl, tl.clipm, tl.near, tl.far, tl.plane, K, () => {
          keys[i] = K.join(',');
          const keep = keepOk && keys[i] === (tg.lastKeys || [])[i];
          if (keep) st.keptTiles++;
          return keep;
        }, !!kp);
      });
      if (fadeOn) gl.drawBuffers(kp ? [CA, CA + 1] : [CA]);   // (volume.js's target: its own passes write colour only)
      vst.sceneAuxOn = fadeOn;
      pmark('composite');
      if (kp || aa) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, target0);
        gl.viewport(0, 0, w, h);
        const pr = aa ? pAA : pCopy;
        gl.useProgram(pr); gl.uniform1i(pr.U('src'), 9);
        gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, kp ? cur.col : tg.comp);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      for (const u of [14, 15]) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, null); }
      const same = !!tg.lastKeys && tg.lastKeys.length === keys.length && keys.every((k, i) => k === tg.lastKeys[i]);
      if (kp) { tg.kpi = 1 - tg.kpi; tg.kpOk = true; } else if (tg.kp) tg.kpOk = false; else if (same && !vst.rtWaiting) keptTargets(tg);   // (none for the frames that wait for the tracer: volume.js)
      tg.lastKeys = keys; tg.lastSame = same;
      vst.partialFrame = st.keptTiles > 0;           // (volume.js motionStep: a kept frame's time is not a whole frame's)
      // (no line target at this size: no layer at all - its passes would draw into the default framebuffer)
      const selOn = selOutlineOn(exportFrame);
      if (tg.fboL && (selOn || tiles.some(tl => linesOn(tl.clipm) || layersOn(tl.clipm)))) {   // Coot's mesh over the picture, occluded by the model's depth
        const lt = tiles.find(tl => linesOn(tl.clipm));
        tg.front = lt ? frontDepth(w, h, lt) : null;
        gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboL);                   // its own layer, nearest line on top ...
        gl.viewport(0, 0, w, h); gl.depthMask(true);
        gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [1, 1, 1, 1]); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
        for (const tl of tiles) if (linesOn(tl.clipm) || layersOn(tl.clipm)) linePass(tg, tl, tl.near, tl.far);
        if (selOn) selOutlinePass(tg);
        gl.bindFramebuffer(gl.FRAMEBUFFER, target0);                   // ... laid over the picture by the screen pass
        gl.viewport(0, 0, w, h);                                       // (volume.js FS_POST: regular or traced alike)
        vst.lineTex = tg.lcol; vst.lineDepth = tg.lz;
      } else { vst.lineTex = null; vst.lineDepth = null; st.linesDrawn = []; }
      // (a frame that should show the map's lines - the mesh surface, not hidden, a tile that draws lines, the page's lines
      // not on their way nor held back by a level drag - volume.js meshSettle -, the lines possible: not over the budget in
      // the grid contours - but drew none made under the page's setting now: the ray-marched mesh instead; counted, never
      // expected - autoRejected)
      if (st.surface === 'mesh' && !st.mapHidden && st.lineTarget !== false && !st.lines.coming && autoOk() && tiles.some(tl => tl.clipm !== 2)
        && !(window.CelerisVolume.meshSettle && window.CelerisVolume.meshSettle(vst.levelLive || 0, performance.now()) > 0 && !st.lines.ok)
        && !(st.auto.over && st.auto.sty === 'grid' && !st.lines.ok)) {
        const set = window.CelerisMapMesh && window.CelerisMapMesh.style ? window.CelerisMapMesh.style() : undefined;
        if (!(st.linesDrawn || []).some(d => d.id === '__main' && (set === undefined || d.setting === undefined || d.setting === set))) st.autoRejected = (st.autoRejected || 0) + 1;
      }
      gl.depthMask(true);
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, null);
      st.lastTarget = tg;
      if (prof) { pmark('copy_and_lines'); delete prof._t; st.stats.passMs = prof; prof = null; }
    }
    Object.assign(view, {boxA, ribCapR, linesOn, bytesOf, autoRelease, sphereCentre, fogRange, look, slabDepthA,
      clipBand, clippedAtom, MS_N, ms, RENDERER, lowEnd, msFree, scene});
  }
  Object.assign(MP, {viewFrame});
})();
