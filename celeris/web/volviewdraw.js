// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 9 of volume.js: a view's frame and input (viewDraw(view), called by create()) - draw() and
// the redraws, the notes of a software renderer and of a lost graphics context, the pointer, wheel and touch
// handlers, the home view and the resize observer.
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {MIN_DIST, TONES, lensOf, MOTION_LEVELS, SURFACE_LOST_KEY, readJSON, SESSION_FALLBACK, SESSION_RELOADED,
    SESSION_NOTED, sessionGet, sessionSet, surfacePref, graphicsBudget, graphicsUniforms, BLOOM_K, MAPCOLORS,
    DIFFCOLORS, mat3FromQuat, ROT9, qmul, qaxis, hexrgb, MASK_STYLES, maskRGB, hexrgbC} = VP;
  function viewDraw(view) {
    const {canvas, opts, gl, rtShown, rtFinish, texMax, prog, progPost, MLN, dummyR, bindAll, renderer, software, st,
      surfCtx, ray, sceneTr, postOnly, rayTarget, volNow, rayReason, screenOff, AUX_N, dropRay, bloomPass, bgLater,
      bgQuiet, rtLost, traceSample, fieldUniforms, occKey, checkSkip, gpuTimer, drawStrips, motionFrame, motionEnd,
      fences, frameDone, pollFences, reducedNote, meshOwn, meshTarget, meshLayer, migrateFocus, focusLens} = view;
    // again === true: a settle frame (below), the same view drawn once more - the scene target is kept from the last full
    // frame when nothing asked for a redraw since (st.rev) and its size is the same, and only the screen pass runs again
    // (an Exemplar page: every change - a refinement's coordinates, the end of a drag - drew the whole map twice back to back)
    function draw(again) {
      if(st.raf) cancelAnimationFrame(st.raf);
      st.raf = 0;
      // (the tracer compiling in the background without the extension - bgReady: nothing drawn until its estimate is up;
      // a snapshot, a still or a video frame draws - and may wait for the compile)
      if (bgQuiet() && !ray.exporting && !st.scale && !st.videoFrame && !st.forceStill) { bgLater(); return; }
      if (!st.skipChecked && !st.skipTest) checkSkip();
      if (st.dead || st.lost || gl.isContextLost()) return;
      const t0 = performance.now();
      // per-pass times for profiling (window.celerisPassTimes = true: gl.finish() after each pass, ms in st.passMs with the
      // page scene's own - modelview.js stats.passMs; off: nothing is waited for)
      const prof = window.celerisPassTimes ? (gl.finish(), {t: performance.now(), ms: {}}) : null;
      const pm = k => { if (!prof) return; gl.finish(); const t = performance.now(); prof.ms[k] = +((prof.ms[k] || 0) + t - prof.t).toFixed(2); prof.t = t; };
      if (st.head && st.graphics.focus) migrateFocus();
      clearTimeout(st.rtPause); st.rtPause = 0;
      // (a saved image, a video frame or a still() frame - snapshots - is never reduced)
      const mv = !!st.moving && !st.scale && !st.videoFrame && !st.forceStill;
      const act = (mv || st.busy) && !st.scale && !st.videoFrame && !st.forceStill;   // turning, or the scene streaming (busy())
      if (act) motionFrame(t0, mv); else if (st.mDrag) motionEnd();
      st.backlog = false;
      const lvl = st.forceCoarse ? 3 : act ? st.mLevel : 0, ML = MOTION_LEVELS[lvl];
      // (low end: bounded only in interactive frames - a snapshot, still(), saved image, video frame or export keeps the
      // full march and shading; the strips always)
      const full = !!(st.forceStill || st.scale || st.videoFrame || ray.exporting);
      st.strips = st.lowEndHw || st.lowEndSlow;
      st.lowEnd = st.strips && !full;
      // a reduced stream (level > 0, busy) draws a whole frame (no kept pixels: modelview) now and then: its time is what
      // lets the ladder climb back (kept frames' times never do). One at a time, only with no frame of ours still on the
      // GPU, and the next not before max(0.5 s, 4 x the last one's time) after it finished (probes every 0.5 s
      // whatever they cost backed a cheap stream up by seconds when a whole frame took 0.6 s)
      if (act && st.busy && lvl > 0 && fences.length) { clearTimeout(view.fencePoll); pollFences(); }   // (fences done but not yet polled: else no probe ever)
      const wantProbe = act && st.busy && lvl > 0 && !st.probeOut && fences.length === 0
        && t0 - (st.probeDone || 0) > Math.max(500, 4 * (st.probeCost || 0));
      st.wantFull = false;                          // (set below, when this frame draws the scene)
      st.motionLevel = lvl; st.coarse = ML.lite || st.lowEnd; st.act = act;
      // (Ultra draws as High only under contention - a reduced level or a low-end GPU: on an idle GPU every frame of
      // a drag or a stream is the still one)
      st.reduce = (act && lvl > 0) || st.lowEnd;          // (modelview.js reads it for its own budget)
      const budget = graphicsBudget(st.graphics, st.coarse, software, st.reduce);
      st.budget = budget;                                  // (the frame's: tests read it)
      st.rtScreenOff = st.graphics.raytrace==='progressive' && screenOff();   // (placescene.js: no traced still's geometry)
      const canTrace=st.graphics.raytrace==='progressive' && !st.rtScreenOff && !rayReason();
      if((st.graphics.raytrace==='off' || st.rtScreenOff) && ray.textures.length && !ray.exporting) dropRay();   // (a software renderer: the export's targets freed after it)
      const requested = st.scale || Math.min(window.devicePixelRatio || 1, st.lowEnd ? 1 : 2) * budget.scale * ML.scale;   // (level 0: the still frame's)
      const limit = Math.min(texMax, 8192);
      const scale = Math.min(requested, limit / Math.max(canvas.clientWidth, canvas.clientHeight, 1),
        Math.sqrt((canTrace&&!ray.exporting?4000000:16000000) / Math.max(1, canvas.clientWidth * canvas.clientHeight)));
      const w = Math.max(1, Math.round(canvas.clientWidth * scale)), h = Math.max(1, Math.round(canvas.clientHeight * scale));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      const lk = st.look;
      if (!st.head) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h); gl.clearColor(...lk.bg, 1); gl.clear(gl.COLOR_BUFFER_BIT); return; }
      if (!st.scene || st.sw !== w || st.shh !== h) {        // the scene target: colour + depth code in alpha
        if (st.scene) gl.deleteTexture(st.scene);
        st.drawnRev = -1;
        st.scene = gl.createTexture();
        gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, st.scene);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, st.scene, 0);
        st.sw = w; st.shh = h;
        if (st.sceneAux) { gl.deleteTexture(st.sceneAux); st.sceneAux = null; }
      }
      // a page scene's fades (modelview.js FS_COMP oaux: how far each pixel's surface went toward the background - depth
      // cue, the focus's context; st.sceneAuxWanted), COLOR_ATTACHMENT1 of the scene target; written by the page scene only (draw buffers:
      // [0] for every other pass), read by the screen pass's outlines (fadeOutline)
      if (st.scenePass && st.sceneAuxWanted && !st.sceneAux) {
        st.sceneAux = gl.createTexture();
        gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, st.sceneAux);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, st.sceneAux, 0);
        st.sceneAuxOn = false;
      }
      st.meshNow = meshOwn() && meshTarget(w, h);           // (lines, or the ray-marched mesh when they cannot be made)
      const tracing=canTrace&&!st.moving&&!st.busy&&!st.videoFrame;   // (never while the user turns the view or atoms stream)
      // what the samples depend on (the screen pass's settings, the sample count and the denoiser do not: changing them
      // keeps the samples; the shown picture is resolved again)
      const po=postOnly(),gk=Object.fromEntries(Object.entries(st.graphics).filter(([k])=>!po.includes(k)));
      const traceKey=JSON.stringify([w,h,st.q,st.dist,st.pan,st.ctr,st.focusPt,st.iso,st.style,st.over,gk,st.mesh,st.meshNow]);
      if(ray.key!==traceKey){ray.count=0;ray.key=traceKey;}
      const postKey=JSON.stringify([st.graphics.rtDenoise,st.graphics.rtSamples]);
      if(ray.postKey!==postKey){ray.postKey=postKey;ray.dirty=ray.count>0&&ray.blend;}
      const kept = again === true && !tracing && st.drawnRev === st.rev && !!st.scene && st.sw === w && st.shh === h && !st.moving;
      // a still frame's GPU time (scene and screen pass; motionFirst): one query at a time, read back frames later
      const timed = !kept && !tracing && !mv && !st.scale && !st.videoFrame && gpuTimer.start();
      if (wantProbe && !kept && !tracing) { st.wantFull = true; st.probeOut = true; }
      if(!kept && (!tracing || ray.count===0)) {
      st.drawnRev = st.rev;
      gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo);
      gl.viewport(0, 0, w, h);
      st.partialFrame = false;                             // (a page scene that kept most pixels says so: motionStep)
      st.sceneAuxOn = false;                                 // (set by a page scene that wrote its fades: modelview.js)
      if (st.scenePass) {                                    // a page's own scene (modelview.js): map and model together
        pm('before_scene'); st.scenePass(w, h); pm('scene');
        gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, st.scene);
      } else {
      gl.useProgram(prog);
      bindAll();
      const U = prog.U;
      const sh = st.head.shape, m = Math.max(...sh);
      gl.uniform3f(U('ext'), sh[2] / m, sh[1] / m, sh[0] / m);
      gl.uniformMatrix3fv(U('rot'), false, mat3FromQuat(st.q, ROT9));
      const lens = lensOf(st.graphics);
      gl.uniform1f(U('dist'), st.dist * lens.k); gl.uniform1f(U('iso'), st.iso); gl.uniform1f(U('aspect'), w / h);
      gl.uniform2f(U('pan'), st.pan[0], st.pan[1]); gl.uniform1i(U('cut'), st.cut); gl.uniform1f(U('depth'), st.depth);
      gl.uniform3f(U('ctr'), ...st.ctr); gl.uniform1f(U('pxk'), 2 / (lens.focal * h)); gl.uniform1f(U('focal'), lens.focal); gl.uniform1i(U('mesh'), st.mesh); gl.uniform1f(U('salpha'), st.salpha);
      gl.uniform1i(U('mFront'), st.graphics.meshLayers === 'front'); gl.uniform1f(U('mFrontB'), 1.5 / Math.max(...st.head.shape));
      if (st.meshNow) { gl.uniform1i(U('mesh'), 0); gl.uniform1f(U('iso'), 2.0); }    // (its lines instead: meshLayer)
      gl.uniform1f(U('zero'), Math.min(1, Math.max(0, -st.head.min / (st.head.max - st.head.min))));
      gl.uniform1i(U('msk'), 2); gl.uniform1i(U('useMask'), st.useMask && !!st.texM);
      gl.uniform1f(U('steps'), Math.min(900, 3 * m) / (st.lowEnd ? 2 : 1));
      gl.uniform3f(U('base'), ...lk.base); gl.uniform3f(U('bg'), ...lk.bg);
      gl.uniform1i(U('vol'), 0); gl.uniform1i(U('col'), 1); gl.uniform1i(U('useCol'), st.useCol && !!st.texC);
      gl.uniform2f(U('crange'), st.crange[0], st.crange[1]); gl.uniform1i(U('cmap'), st.cmap);
      // the occupancy is trusted for the skip only after checkSkip (one map); a comparison is never checked, so its
      // lighting uses the occupancy once made (an unfilled texture would only lighten the occlusion) - before, a
      // browser without a stored verdict drew every comparison with the plain lighting, dim under Soft occlusion (key 0)
      const occMade = !!st.texO && st.oIso >= 0 && !st.noSkip, occChecked = occMade && (st.skipChecked || st.skipTest);   // (not before checkSkip)
      const occOn = occChecked || (occMade && !!st.multi);
      gl.uniform1i(U('occ'), 3); gl.uniform1i(U('occOn'), occOn);
      gl.uniform1i(U('skip'), occChecked && (st.multi ? st.oKey === occKey() : st.iso >= st.oIso) && !st.noSkip);
      gl.uniform1f(U('skipLod'), Math.log2(16 / st.of)); gl.uniform1f(U('skipD'), 7 / m);
      gl.uniform1f(U('ovox'), st.of / m);
      const R = 0.5 * (st.head.extent || 0.8);              // the particle's radius in the box's units
      gl.uniform1f(U('reach'), st.graphics.radius * Math.max(0.9 * R, 12 * st.of / m));
      gl.uniform1i(U('light'), {simple: 0, soft: 1, full: 2}[st.light] || 0);
      graphicsUniforms(gl, U, st.graphics, budget);
      gl.uniform1f(U('specK'), lk.spec); gl.uniform1f(U('rimK'), lk.rim); gl.uniform1i(U('colorBy'), lk.colorBy);
      gl.uniform3f(U('front'), ...lk.front); gl.uniform3f(U('back'), ...lk.back);
      const pz = st.dist * lens.k;                          // depth colours over the particle: nearest .. farthest point
      gl.uniform2f(U('dspan'), pz - R, 2 * R); gl.uniform1i(U('dbg'), st.dbg);
      const mm = st.multi, mc = mm ? (mm.mode === 'diff' ? DIFFCOLORS : mm.colors) : MAPCOLORS;
      gl.uniform3fv(U('mcol'), Array.from({length: 8}, (_, i) => hexrgb(mc[i] || '#ffffff')).flat());
      if (mm) { gl.uniform3f(U('colA'), ...hexrgb(mm.colors[mm.a])); gl.uniform3f(U('colB'), ...hexrgb(mm.colors[mm.b])); }
      {                                                     // the mask's look (a difference: map A's shell, as it was)
        const md = !!(mm && mm.mode === 'diff'), ms = st.maskStyle;
        gl.uniform3f(U('shellCol'), ...(md ? hexrgb(DIFFCOLORS[0]) : maskRGB(ms.color)));
        gl.uniform1f(U('mskLv'), md ? 0.5 : ms.level); gl.uniform1i(U('mskSty'), md ? 0 : MASK_STYLES.indexOf(ms.style));
        gl.uniform1f(U('mskOp'), md ? 0.5 : ms.opacity);
      }
      if (mm && mm.mode === 'diff') { gl.uniform1i(U('useMask'), true); gl.uniform1f(U('iso'), 0.5); }
      else if (mm) gl.uniform1f(U('iso'), 0.5);
      st.tileRects = [];
      if (mm && mm.tiles && mm.mode === 'all') {   // side by side: one map per tile, all turned together
        const shown = mm.on.map((v, i) => v ? i : -1).filter(i => i >= 0);
        const nt = Math.max(1, shown.length);
        let cols = 1, best = 1e9;                 // the grid whose tiles are closest to square
        for (let c = 1; c <= nt; c++) { const r = Math.ceil(nt / c), d = Math.abs(Math.log((w / c) / (h / r))); if (d < best - 1e-9) { best = d; cols = c; } }
        const rows = Math.ceil(nt / cols), tw = Math.floor(w / cols), th = Math.floor(h / rows);
        gl.clearColor(...lk.bg, 1); gl.clear(gl.COLOR_BUFFER_BIT);
        shown.forEach((k, i) => {
          const x = (i % cols) * tw, y = h - (Math.floor(i / cols) + 1) * th;
          gl.viewport(x, y, tw, th); gl.uniform1f(U('aspect'), tw / th);
          fieldUniforms(prog, k); gl.uniform1i(U('skip'), false);
          const tex = st.texOt[k];                // this map's own occupancy (none yet: no occlusion in this tile)
          gl.uniform1i(U('occOn'), occOn && !!tex);
          gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, tex || st.texO || dummyR);
          drawStrips(x, y, tw, th);
          st.tileRects.push({map: k, x: x / w, y: 1 - (y + th) / h, w: tw / w, h: th / h});
        });
        gl.viewport(0, 0, w, h);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, st.texO || dummyR);
      } else {
        fieldUniforms(prog);
        drawStrips(0, 0, w, h);
      }
      }
      }
      const traced=tracing && traceSample(w,h);
      // (the tracer loading: the frames repeat only to look at its compile again - modelview.js makes no kept pixels for
      // them, whose program's first draw compiles another output layout on Direct3D: 1.4 s without a frame in Edge)
      st.rtWaiting=tracing&&!traced&&!!ray.preparing;
      const mlTex = st.scenePass ? st.lineTex : st.meshNow ? meshLayer(w, h) : null;
      const mlZ = st.scenePass ? st.lineDepth : st.meshNow ? MLN.ztex : null;
      gl.activeTexture(gl.TEXTURE4);gl.bindTexture(gl.TEXTURE_2D,st.scene);
      // the screen pass (its uniforms: postU, for FS_POST and the bloom's source pass alike)
      // the traced picture fades in over samples 4 .. 12 (all of them for a short run): the first are noise, and a
      // still view that flashed grain after every move was distracting
      const fadeFrom=Math.min(4,rayTarget()-1),fadeTo=Math.min(12,rayTarget());
      const traceMix=ray.exporting?1:Math.max(0,Math.min(1,(ray.count-fadeFrom)/Math.max(1,fadeTo-fadeFrom)));
      if(traced&&traceMix>0) { rtShown(); if(ray.count>=Math.min(rayTarget(),AUX_N+1)) rtFinish(); }
      // (the traced depth gives antialiased outlines; a see-through surface's stochastic first hits would outline its noise:
      // then the regular picture's depth, as before rt-quality)
      const trS=sceneTr(),stoch=trS ? !!(trS.stochastic&&trS.stochastic()) : st.salpha<1||!!st.mesh;
      const auxOn=traced&&ray.blend&&!!ray.sum&&!stoch;gl.activeTexture(gl.TEXTURE11);gl.bindTexture(gl.TEXTURE_2D,auxOn?ray.sum[1]:st.scene);
      // A sampler must be complete even when the branch is disabled.
      if(!traced){gl.activeTexture(gl.TEXTURE10);gl.bindTexture(gl.TEXTURE_2D,st.scene);}
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, mlTex || st.scene);
      gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, mlZ || st.scene);
      const auxNow = !!st.scenePass && !!st.sceneAux && !!st.sceneAuxOn;
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, auxNow ? st.sceneAux : st.scene);
      const px = w / Math.max(canvas.clientWidth, 1);       // device pixels per CSS pixel: lines keep their width
      const bgm = st.bgOut === 'transparent' ? 2 : st.bgOut === 'white' ? 1 : 0;
      const g = st.graphics;
      const FL = focusLens(g);
      // the background as chosen, in every scene: the model scene's display gamma (1/1.1 over its image) is compensated
      // where its shaders take the background (modelview.js bgOf), so its background pixels are this colour too
      const shownBg = lk.bg;
      // the Studio's fog (setFog, box units) and the screen's effects: off unless set (the pass is the same as before)
      const F = st.post || {}, fd = F.depth, ff = F.focus, Lp = lensOf(g), Rp = mat3FromQuat(st.q, ROT9);
      const postU = pr => {
      const P = pr.U;
      gl.uniform1i(P('traced'),traced);gl.uniform1i(P('traceOver'),traced&&!sceneTr()&&!!st.traceScene&&!!st.traceScene.over);
      gl.uniform1f(P('traceMix'),traceMix);gl.uniform1i(P('tracedImage'),10);gl.uniform1f(P('traceExposure'),st.graphics.exposure);gl.uniform1i(P('toneMode'),TONES[st.graphics.rtTone]??1);
      gl.uniform1i(P('dither'),traced&&!!volNow());
      gl.uniform1i(P('tracedAux'),11);gl.uniform1f(P('auxN'),auxOn?Math.min(ray.count,AUX_N):0);gl.uniform1f(P('surfaceOpacity'),st.scenePass?1:st.salpha);
      gl.uniform1i(P('scene'), 4); gl.uniform1i(P('outline'), !!st.outline);
      gl.uniform1i(P('meshLines'), 12); gl.uniform1i(P('useMesh'), !!(mlTex && mlZ));
      gl.uniform1i(P('meshDepth'), 13);
      gl.uniform1i(P('sceneAux'), 14); gl.uniform1i(P('useAux'), auxNow);
      gl.uniform1f(P('ow'), Math.max(0.5, Math.min(12, st.graphics.outlineWidth * px)));
      gl.uniform1f(P('jump'), st.graphics.outlineSensitivity); gl.uniform3f(P('ocol'), ...hexrgb(st.graphics.outlineColor)); gl.uniform1f(P('otint'), st.graphics.outlineTint);
      gl.uniform1i(P('antialias'), st.graphics.quality !== 'fast' && !(software && st.coarse));
      gl.uniform1i(P('bgMode'), bgm); gl.uniform3f(P('bgOut'), 1, 1, 1);
      gl.uniform4f(P('lens'), traced&&(sceneTr()||!st.traceScene)?0:g.dof, FL.y, FL.z, g.blur);   // (a scene's lens: here)
      gl.uniform1f(P('lensRamp'), FL.ramp);
      { const L = lensOf(st.graphics); gl.uniform3f(P('lensCam'), L.focal, w / Math.max(h, 1), st.dist * L.k); }
      gl.uniform4f(P('grade'), g.fog, g.fogStart, traced?0:g.exposure, g.contrast);
      gl.uniform1f(P('saturation'), g.saturation); gl.uniform3f(P('sceneBg'), ...shownBg);
      gl.uniform1i(P('fogOn'), !!(fd || ff));
      gl.uniform4f(P('fogD'), fd ? fd.start : 0, fd ? fd.end : 1, fd ? fd.density : 0, fd ? fd.falloff : 1);
      gl.uniform3f(P('fogDC'), ...(fd && fd.color ? fd.color : shownBg)); gl.uniform1i(P('fogDBack'), !!(fd && !fd.color && !fd.flat));   // (flat: the flat background, a scene from before version 5)
      gl.uniform4f(P('fogF'), ...(ff ? ff.centre : [0, 0, 0]), ff ? ff.radius : 0);
      gl.uniform4f(P('fogF2'), ff ? ff.softness : 1, ff ? ff.strength : 0, ff ? ff.fade : 0, 0);
      gl.uniform3f(P('fogFC'), ...(ff && ff.color ? ff.color : shownBg));
      gl.uniformMatrix3fv(P('prot'), false, Rp); gl.uniform3f(P('pctr'), ...st.ctr); gl.uniform2f(P('ppan'), st.pan[0], st.pan[1]);
      gl.uniform3f(P('pcam'), st.dist * Lp.k, Lp.focal, w / Math.max(h, 1));
      gl.uniform1f(P('bloom'), g.bloom || 0);
      gl.uniform1i(P('bgGrad'), !!g.bgGradient && bgm === 0); gl.uniform3f(P('bgBot'), ...(g.bgGradient ? hexrgbC(g.bgGradient) : shownBg));
      gl.uniform1f(P('pixelScale'), px); gl.uniform1i(P('lensSamples'), st.moving ? 8 : 32);
      };
      const bloomT = g.bloom > 0 ? bloomPass(w, h, px, postU) : null;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      gl.useProgram(progPost);
      postU(progPost);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, bloomT ? bloomT.top : st.scene);
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, bloomT ? bloomT.src : st.scene);
      gl.uniform1i(progPost.U('bloomTex'), 15); gl.uniform1i(progPost.U('bloomSrc'), 9); gl.uniform1i(progPost.U('bloomOn'), !!bloomT);
      gl.uniform1f(progPost.U('bloomGain'), BLOOM_K * (g.bloom || 0)); gl.uniform2f(progPost.U('bloomW'), ...(bloomT ? bloomT.w : [0, 0]));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      // (units 9 and 15 left empty: st.scene, the fallback, is the scene target's attachment in the next frame)
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, null);
      if (prof) { pm('screen_pass'); prof.ms.total = +(performance.now() - t0).toFixed(2); st.passMs = prof.ms; }
      if (timed) gpuTimer.end();
      { const red = act && lvl > 0 && !st.forceCoarse, prep = !red && !!ray.preparing && st.graphics.raytrace === 'progressive' && !ray.exporting && !screenOff() && !rayReason();
        reducedNote(red || prep, prep ? 'Preparing the ray tracer…' : undefined); }
      frameDone(t0, act ? 'act' : st.scale || st.videoFrame || kept ? 'other' : 'still', lvl);
      // the next sample right away, or - after a frame that took over 100 ms (the GPU shared with a job) - after a pause
      if(traced && ray.count<rayTarget() && !ray.exporting) {
        if (st.lastMs > 100) st.rtPause = setTimeout(() => { st.rtPause = 0; if (!st.dead && !st.raf) st.raf = requestAnimationFrame(draw); }, Math.min(1000, 2 * st.lastMs));
        else st.raf=requestAnimationFrame(draw);
      }
      // A still frame of the plain view is drawn once and kept (preserveDrawingBuffer). A frame the compositor dropped
      // (a GPU busy with other work: the 3D view then stayed empty while the ray-traced one, which keeps drawing,
      // showed) is not drawn again by anything: the same frame once more right away and once after SETTLE_MS.
      else if (!traced && st.settle > 0 && !st.moving && !st.scale && !st.videoFrame) {
        st.settle--;
        if (st.settle) st.raf = requestAnimationFrame(drawAgain);
        else { clearTimeout(st.settleTimer); st.settleTimer = setTimeout(() => { if (!st.dead && !st.raf && !st.moving) drawAgain(); }, SETTLE_MS); }
      }
      if (st.onFrame) { try { st.onFrame(); } catch (e) { console.warn(e); } }   // an overlay (modeloverlay.js)
      for (const fn of st.frameFns) { try { fn(); } catch (e) { console.warn(e); } }   // more overlays (v3tools.js: measurements)
    }
    const SETTLE_MS = 500;
    const drawAgain = () => draw(true);
    const redraw = () => { ray.count=0;ray.key='';ray.epoch++;st.rev++;st.settle=2;if (st.raf) st.backlog = true; else st.raf = requestAnimationFrame(draw); };
    // the view's own background work done (the occupancy made, the low-end budget switched): drawn again, but a traced
    // export running meanwhile goes on - neither changes the traced picture, and redraw()'s new epoch cancelled the
    // export (a solid map's occupancy finished during its first export: "Ray-traced export cancelled").
    // The export draws its own frames; the view is drawn again when it ends
    const refresh = () => { if (ray.exporting) { st.rev++; st.settle = 2; return; } redraw(); };
    // The browser can take the WebGL context away (the GPU reset, or out of memory beside other GPU work): every
    // texture and program is gone and the canvas stays empty. Nothing is rebuilt here - the notice says what happened
    // and reloads the page; preventDefault lets the browser hand the context back, which the notice then reports.
    // drawn without a GPU (llvmpipe, SwiftShader, Windows' WARP): said once per page under the first view, not only in the
    // console - turning a map is slow there whatever the settings (a WSL2 Firefox has no GPU; the Windows browser does)
    if (software && !VP.create.softTold && canvas.parentElement && typeof document !== 'undefined' && !opts.quiet) {
      VP.create.softTold = true;
      const n = document.createElement('div');
      n.className = 'v3-soft'; n.setAttribute('role', 'note');
      n.style.cssText = 'margin:6px 0;padding:7px 10px;border:1px solid var(--line,#444);border-radius:6px;font-size:13px;'
        + 'background:var(--well,#1d2029);color:var(--ink2,#cccccc)';
      const t = document.createElement('span');
      t.textContent = `This browser draws 3D without a graphics card (${renderer.split('(')[0].trim()}), so views turn slowly. `
        + 'Open the dashboard in a browser that uses the GPU' + (/llvmpipe|softpipe/i.test(renderer)
          ? ' (with WSL: the Windows browser, at the same address)' : ' (its hardware acceleration on)') + '.';
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = '✕'; b.setAttribute('aria-label', 'close'); b.style.marginLeft = '8px';
      b.addEventListener('click', () => n.remove());
      n.append(t, b); canvas.insertAdjacentElement('afterend', n);
    }
    view.lostNote = null;
    const SURFACE_NOTE = 'The graphics card stopped drawing the solid surface; showing the mesh. Solid and transparent can be chosen again in Graphics.';
    // after such a loss, once: the note over the view (this page opened in the mesh because of it)
    const lostMark = readJSON(SURFACE_LOST_KEY), fellBack = sessionGet(SESSION_FALLBACK) === '1' && sessionGet(SESSION_NOTED) !== '1';
    // (a loss marker not yet acted on: this page - the reload after it, with or without sessionStorage - draws every style
    // a page sets as the mesh until the user picks one)
    const freshLoss = !!lostMark && !lostMark.shown && !opts.warmup;   // (the warm-up's hidden view leaves it to a real one)
    if (freshLoss) {
      if (!(VP.pickedAt > +lostMark.t)) VP.fellBackAt = Math.max(VP.fellBackAt, Date.now());
      try { localStorage.setItem(SURFACE_LOST_KEY, JSON.stringify({...lostMark, shown: true})); } catch (e) { /* no storage */ }
    }
    if ((freshLoss || fellBack) && !surfacePref(surfCtx).chosen && canvas.parentElement && typeof document !== 'undefined' && !opts.quiet) {
      sessionSet(SESSION_NOTED, '1');
      const n = document.createElement('div');
      n.className = 'v3-lostnote'; n.setAttribute('role', 'status');
      n.style.cssText = 'position:absolute;z-index:7;left:10px;top:10px;max-width:min(520px,80%);padding:6px 10px;border-radius:8px;font:12.5px/1.45 system-ui,sans-serif;'
        + 'background:rgba(0,0,0,0.72);color:#f0f3f7;box-shadow:0 4px 14px rgba(0,0,0,0.35)';
      const t = document.createElement('span'), b = document.createElement('button');
      t.textContent = SURFACE_NOTE; b.type = 'button'; b.textContent = '✕'; b.setAttribute('aria-label', 'close');
      b.style.cssText = 'margin-left:8px;background:none;border:0;color:inherit;cursor:pointer';
      b.addEventListener('click', () => n.remove());
      n.append(t, b); canvas.parentElement.appendChild(n);
      n.style.left = canvas.offsetLeft + 10 + 'px'; n.style.top = canvas.offsetTop + 10 + 'px';
      setTimeout(() => n.remove(), 30000);
      st.lostNoteEl = n;
    }
    const lostText = back => (back ? 'The graphics card is available again. ' : 'The browser lost its 3D graphics context '
      + '(the graphics card was reset or is out of memory, often while other GPU work runs on this machine). ') + 'Reload the page to draw the view again.';
    // lost while the map was solid or transparent (the ray march: a weak GPU's watchdog, an Intel GPU): remembered
    // (surfacePref opens in the mesh from now on), and when the browser hands the context back the page is loaded again -
    // in the mesh, with surfaceNote saying why - instead of staying empty
    let lostSurface = false, autoReload = false, lossAt = 0, marked = false;
    const onLost = e => {
      e.preventDefault(); st.lost = true; cancelAnimationFrame(st.raf); st.raf = 0; clearTimeout(st.settleTimer);
      rtLost();
      lostSurface = !!st.head && st.surfaceNow() !== 'mesh';
      if (lostSurface) {
        lossAt = Date.now(); VP.fellBackAt = lossAt;
        try { localStorage.setItem(SURFACE_LOST_KEY, JSON.stringify({t: lossAt, shown: false})); } catch (x) { /* no storage */ }
        marked = (readJSON(SURFACE_LOST_KEY) || {}).t === lossAt;
        // reload by itself only when this session will open in the mesh (its fallback written) and has not reloaded
        // for this already; otherwise the note with its Reload button
        const fb = sessionSet(SESSION_FALLBACK, '1');
        autoReload = fb && sessionGet(SESSION_RELOADED) !== '1';
        marked = marked || fb;
      }
      if (!view.lostNote && canvas.parentElement && typeof document !== 'undefined') {
        view.lostNote = document.createElement('div');
        view.lostNote.className = 'v3-lost'; view.lostNote.setAttribute('role', 'alert');
        view.lostNote.style.cssText = 'margin:6px 0;padding:8px 10px;border:1px solid currentColor;border-radius:6px;font-size:14px;'
          + 'background:var(--plane,#1b1b1b);color:var(--ink,#eeeeee)';
        const t = document.createElement('span'), b = document.createElement('button');
        b.type = 'button'; b.textContent = 'Reload'; b.style.marginLeft = '8px';
        b.addEventListener('click', () => location.reload());
        view.lostNote.append(t, b); canvas.insertAdjacentElement('afterend', view.lostNote);
      }
      if (view.lostNote) view.lostNote.firstChild.textContent = lostText(false);
      canvas.dispatchEvent(new CustomEvent('v3-context', {detail: {lost: true}}));
    };
    // (a style the user picked after the loss - before the context came back or in the second before the reload -
    // stands: no reload)
    const pickedSinceLoss = () => VP.pickedAt > lossAt;
    const onRestored = () => {
      const auto = lostSurface && autoReload && !pickedSinceLoss() && !opts.noReload && typeof location !== 'undefined' && sessionSet(SESSION_RELOADED, '1');
      if (view.lostNote) view.lostNote.firstChild.textContent = auto ? SURFACE_NOTE
        : !lostSurface ? lostText(true)
        : pickedSinceLoss() ? 'The graphics card is available again. Reload the page to draw the view again.'
        : marked ? 'The graphics card stopped drawing the solid surface. Reload the page to show the mesh.'
        : 'The graphics card stopped drawing the solid surface. Reload the page; if it stops again, choose Mesh in Graphics.';
      canvas.dispatchEvent(new CustomEvent('v3-context', {detail: {lost: false}}));
      if (auto) setTimeout(() => { if (!pickedSinceLoss() && !st.dead) location.reload(); }, 1200);
    };
    canvas.addEventListener('webglcontextlost', onLost);
    canvas.addEventListener('webglcontextrestored', onRestored);
    const onVisible = () => { if (!document.hidden && !st.dead && !st.lost) refresh(); };   // (refresh: a tab switch is no change of the picture, so an export in progress goes on)   // (a frame drawn while hidden is not kept by every compositor)
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisible);
    view.still = 0;
    const moving = () => {                        // rotate / zoom (draw: the motion ladder), then one still frame
      st.moving = true; clearTimeout(view.still);
      view.still = setTimeout(() => { st.moving = false; redraw(); }, 160);
    };
    let drag = null;
    // two fingers on a touch screen: a pinch zooms (the distance between them), no turn; one finger turns as the mouse
    const touches = new Map(); let pinch = null;
    const spread = () => { const [a, b] = [...touches.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
    if (canvas.style && !canvas.style.touchAction) canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', e => {
      if (e.pointerType === 'touch') {
        touches.set(e.pointerId, [e.clientX, e.clientY]);
        if (touches.size === 2) { pinch = {d0: Math.max(spread(), 1), dist0: st.dist}; drag = null; }
        if (touches.size >= 2) { try { canvas.setPointerCapture(e.pointerId); } catch (x) { /* a synthetic event */ } return; }
      }
      drag = [e.clientX, e.clientY, e.shiftKey || e.button === 2];
      try { canvas.setPointerCapture(e.pointerId); } catch (x) { /* a synthetic event: no active pointer */ }
    });
    const untouch = e => { if (touches.delete(e.pointerId) && touches.size < 2) { if (pinch) drag = null; pinch = null; } };
    canvas.addEventListener('pointerup', untouch);
    canvas.addEventListener('pointercancel', untouch);
    canvas.addEventListener('pointermove', e => {
      if (pinch && touches.has(e.pointerId)) {
        touches.set(e.pointerId, [e.clientX, e.clientY]);
        st.dist = Math.min(6, Math.max(MIN_DIST, pinch.dist0 * pinch.d0 / Math.max(spread(), 1))); st.zoomed = true;
        moving(); redraw(); return;
      }
      if (!drag) return;
      const dx = e.clientX - drag[0], dy = e.clientY - drag[1];
      drag = [e.clientX, e.clientY, drag[2]];
      if (drag[2]) {                              // move: the map follows the pointer at the depth of its centre
        const k = 2 * st.dist / 1.8 / Math.max(canvas.clientHeight, 1);
        st.pan = [st.pan[0] + dx * k, st.pan[1] - dy * k];
      } else {
        const s = 3.0 / Math.max(canvas.clientWidth, 1);
        st.q = qmul(st.q, qmul(qaxis([0, 1, 0], -dx * s), qaxis([1, 0, 0], -dy * s)));
      }
      moving(); redraw();
    });
    let downAt = null;
    canvas.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
    canvas.addEventListener('pointerup', e => {
      drag = null;
      // a click with Ctrl / Cmd, or with the Focus here tool armed: the focus of depth of field there (a model view takes
      // these clicks itself: st.pointAt, its atoms first)
      const click = downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) <= 4; downAt = null;
      if (click && (st.focusPick || e.ctrlKey || e.metaKey) && !st.pointAtOwnsClicks) view.api.focusAt(e.clientX, e.clientY);
    });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('wheel', e => { e.preventDefault(); st.dist = Math.min(6, Math.max(MIN_DIST, st.dist * Math.exp(e.deltaY * 0.001))); st.zoomed = true; moving(); redraw(); }, {passive: false});
    // A frame switch refits the camera. A reload (e.g. changing the level or detail) keeps a manual zoom.
    function frameHome(head) {
      const rule = head.frame?.rule;
      if (st.head && st.head.frame?.rule === rule && !st.head.preview) return;
      if (st.head && st.head.frame?.rule !== rule) st.zoomed = false;
      st.home = rule === 'box' || !head.extent ? 1.9 : Math.min(1.9, Math.max(0.6, 1.25 * head.extent));
    }
    // the home distance: a view (side by side: a tile, as the draw lays them out) narrower than tall framed by its width
    const homeDist = () => {
      const w = Math.max(1, canvas.clientWidth || 1), h = Math.max(1, canvas.clientHeight || 1), m = st.multi;
      let aspect = w / h;
      if (m && m.tiles && m.mode === 'all') {
        const nt = Math.max(1, m.on.filter(Boolean).length);
        let cols = 1, best = 1e9;
        for (let c = 1; c <= nt; c++) { const r = Math.ceil(nt / c), d = Math.abs(Math.log((w / c) / (h / r))); if (d < best - 1e-9) { best = d; cols = c; } }
        aspect = (w / cols) / (h / Math.ceil(nt / cols));
      }
      return Math.min(6, (st.home || 1.9) * Math.max(1, 1 / aspect));
    };
    canvas.addEventListener('dblclick', () => { st.q = qaxis([1, 0, 0], -0.35); st.dist = homeDist(); st.zoomed = false; st.pan = [0, 0]; st.ctr = [0, 0, 0]; st.focusPt = null; st.minDist = 0.6; redraw(); });
    // the keyboard (WCAG 2.1.1): the view takes focus; arrows turn it as a drag would, Shift + arrows move it, + / -
    // zoom, 0 or Home resets it (as a double-click). A page that gave the canvas its own tabindex keeps it.
    if (!canvas.hasAttribute('tabindex')) canvas.tabIndex = 0;
    canvas.addEventListener('keydown', e => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
      const k = e.key, arrow = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[k];
      if (arrow && e.shiftKey) { const d = 0.04 * st.dist; st.pan = [st.pan[0] + arrow[0] * d, st.pan[1] - arrow[1] * d]; }
      else if (arrow) st.q = qmul(st.q, arrow[0] ? qaxis([0, 1, 0], -0.12 * arrow[0]) : qaxis([1, 0, 0], -0.12 * arrow[1]));
      else if (k === '+' || k === '=') { st.dist = Math.max(MIN_DIST, st.dist / 1.12); st.zoomed = true; }
      else if (k === '-' || k === '_') { st.dist = Math.min(6, st.dist * 1.12); st.zoomed = true; }
      else if (k === '0' || k === 'Home') { e.preventDefault(); canvas.dispatchEvent(new MouseEvent('dblclick')); return; }
      else return;
      e.preventDefault(); moving(); redraw();
    });
    const ro = new ResizeObserver(() => { if (st.home && !st.zoomed) st.dist = homeDist(); redraw(); });   // (not zoomed: framed again)
    ro.observe(canvas);
    // the shown voxels with the page's hidden regions pulled to density 0 (setRegionMask)
    function regionMasked(src) {
      const R = st.rmask; if (!R || R.length !== src.length) return src;
      const z = Math.round(255 * Math.min(1, Math.max(0, -st.head.min / (st.head.max - st.head.min)))), out = new Uint8Array(src.length);
      for (let i = 0; i < src.length; i++) out[i] = R[i] ? src[i] : Math.min(src[i], z);
      return out;
    }
    Object.assign(view, {draw, drawAgain, redraw, refresh, onLost, onRestored, onVisible, moving, frameHome, homeDist,
      ro, regionMasked});
  }
  Object.assign(VP, {viewDraw});
})();
