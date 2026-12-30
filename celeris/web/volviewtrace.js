// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 6 of volume.js: a view's path tracer (viewTrace(view), called by create()) - its targets, the
// bloom pass, the tracer's uniforms and programs, the loading note, compiling in the background, a sample (rayPass,
// traceSample) and the denoised picture (resolveRay).
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {POST_ONLY, TONES, RT_ENVS, rtLightSet, volumetricOf, volVariant, SPECK_N, lensOf, raytraceSupport,
    graphicsBudget, graphicsUniforms, FS_BLOOM_SRC, FS_BLOOM_DOWN, FS_BLOOM_UP, BLOOM_T, bloomLevels, FS_RAY,
    FS_RAY_MAP, FS_RAY_MAP_V, FS_RAY_MAP_VS, rtOut, FS_SPLIT, RT_LOAD_MAX_MS, rtLoadText, FS_ACCUM, FS_RESOLVE,
    FS_ATROUS, mat3FromQuat, ROT9, hexrgb} = VP;
  function viewTrace(view) {
    const {canvas, opts, gl, rtT, rtMark, rtStart, rtFence, parallelRT, rtp, programLater, tex, dummyR, dummyRGBA,
      dummy2, bindAll, renderer, software, st, ray} = view;
    let progRay=null, progRayMap=null, progAccum=null, progResolve=null, progAtrous=null, progSplit=null;   // (progRay: with a page scene's inputs; progRayMap: the map alone)
    // Direct3D (ANGLE): the tracer as three programs of one output each (RAY_GLSL RT_OUT, FS_SPLIT): every program then
    // compiles on the driver's threads at link time - three outputs at once compiled again at the first draw, on the GPU
    // process's main thread (the browser froze). opts.rtSplit / window.celerisRTSplit force it either way (tests)
    const rtSplit = (() => { if (opts.rtSplit != null) return !!opts.rtSplit;
      try { if (window.celerisRTSplit != null) return !!window.celerisRTSplit; } catch (e) { /* no window */ }
      return /direct3d|d3d1[01]/i.test(renderer); })();
    // the page's scene tracer in use: none while it defers (placescene.js's triangle tracer gives the slab view, or a
    // scene it could not trace, to the scene's own state.traceScene)
    const sceneTr=()=>st.tracer&&!(st.tracer.defer&&st.tracer.defer())?st.tracer:null;
    // the screen-pass-only settings now: a traced scene that writes display colours through the tone map's inverse (a
    // slice: placescene's tracer, the voxel-proxy scene) depends on the tone and the exposure - they restart its samples
    const postOnly=()=>{const tr=sceneTr();return tr ? (tr.displayColours ? POST_ONLY.filter(k=>k!=='rtTone'&&k!=='exposure') : POST_ONLY) : st.traceScene ? POST_ONLY.filter(k=>k!=='rtTone'&&k!=='exposure') : POST_ONLY;};
    // the samples to accumulate: an export's own count (ray.target), else the setting, capped by a scene tracer's
    // maxSamples(software) (placescene.js: a software renderer's budget)
    const rayTarget=()=>{const tr=sceneTr();return ray.target||Math.min(st.graphics.rtSamples,(tr&&tr.maxSamples&&tr.maxSamples(software))||Infinity);};
    // the volumetric media this view traces (volumetricOf; none for a page scene whose tracer has no VOLUMETRIC variant)
    const volNow=()=>{const tr=sceneTr(),V=volumetricOf(st.graphics),ok=tr?!!tr.volumetric:!st.traceScene;return ok&&volVariant(V)?V:null;};
    // the cloud's majorants (VOL_GLSL vMaj): the map's largest byte in each 16-voxel block and the voxel about it (the
    // trilinear lookups reach it), from the map's bytes on the CPU (three separable passes, ~1/4000 of the map) once per map
    view.majTex=null; view.majOf=null;
    function cloudMajorants() {
      if(view.majTex&&view.majOf===st.data) return view.majTex;
      const d=st.data,[Z,Y,X]=st.head.shape,B=16,bx=Math.ceil(X/B),by=Math.ceil(Y/B),bz=Math.ceil(Z/B);
      const span=(b,n)=>[Math.max(0,b*B-1),Math.min(n-1,b*B+B)];
      const A=new Uint8Array(Z*Y*bx);
      for(let r=0;r<Z*Y;r++){const o=r*X;for(let b=0;b<bx;b++){const [lo,hi]=span(b,X);let m=0;for(let x=lo;x<=hi;x++){const v=d[o+x];if(v>m)m=v;}A[r*bx+b]=m;}}
      const Bm=new Uint8Array(Z*by*bx);
      for(let z=0;z<Z;z++)for(let b=0;b<by;b++){const [lo,hi]=span(b,Y),o=(z*by+b)*bx;for(let y=lo;y<=hi;y++){const r=(z*Y+y)*bx;for(let x=0;x<bx;x++)if(A[r+x]>Bm[o+x])Bm[o+x]=A[r+x];}}
      const C=new Uint8Array(bz*by*bx);
      for(let b=0;b<bz;b++){const [lo,hi]=span(b,Z),o=b*by*bx;for(let z=lo;z<=hi;z++){const r=z*by*bx;for(let k=0;k<by*bx;k++)if(Bm[r+k]>C[o+k])C[o+k]=Bm[r+k];}}
      if(view.majTex) gl.deleteTexture(view.majTex);
      view.majTex=tex(9,C,[bz,by,bx]);view.majOf=st.data;
      for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D,p,gl.NEAREST);
      return view.majTex;
    }
    // a page's scene tracer (sceneTracer: modelview.js's map + model) takes the combined scene and its own surface rule
    // (an opaque map: it says so in note()); its reason() names what it cannot trace (slab, section, a residue in focus)
    function rayReason() {
      if(!st.head) return 'Load a map to use ray tracing.';
      const tr=sceneTr(), ts=tr ? null : st.traceScene;   // a page scene that traces says its own reason (modelview / placescene)
      return ray.error || (tr && (tr.failed || tr.reason())) || raytraceSupport({floatTargets:ray.floatTargets, combined:!tr&&!ts&&(!!st.scenePass||!!st.onFrame),
        scene:ts?ts.reason():'', comparison:!!st.multi, surface:tr||ts ? 'solid' : st.mesh ? 'mesh' : st.salpha<1 ? 'transparent' : 'solid', cut:st.cut, mask:st.useMask, frames:!!st.fr});
    }
    // a software renderer (SwiftShader, llvmpipe: no GPU) traces exports only, and the view is drawn by the interactive
    // renderer: a sample there took ~5 s, and every change restarted the trace (the Studio panels check on SwiftShader:
    // 5 - 9 s frames after each control with a path-traced look on). rayReason stays the export's: snapshotAsync,
    // view.js and studioscene.js trace as before. Tests that trace on screen on SwiftShader set
    // window.celerisTraceSoftware = 'on' (or opts.traceSoftware)
    const SOFT_TRACE_NOTE = 'Traced on export: no GPU. The view is drawn by the interactive renderer.';
    const screenOff = () => software && !ray.exporting && opts.traceSoftware !== true && window.celerisTraceSoftware !== 'on';
    // the trace's targets. Sum mode (float blending): sum0 RGBA32F (colour x coverage, coverage), sum1 RGBA16F (first
    // hit's normal + depth code: the first AUX_N samples only, so half floats keep their precision), sum2 RGBA32F (albedo
    // + squared luminance, every sample), den A / B RGBA16F (the denoiser's ping-pong; the shown picture is one of them: ray.out). Else
    // (no EXT_float_blend) FS_ACCUM's running mean in three RGBA32F textures (before rt-quality: RGBA16F, whose mean
    // stopped moving after ~1000 samples), no denoiser
    const AUX_N = 64;
    function dropRay() {
      ray.textures.forEach(t=>gl.deleteTexture(t)); ray.textures=[];
      for(const k of ['fbo','fboD','fboT','fbo0','fbo1','fbo2']) { if(ray[k]) gl.deleteFramebuffer(ray[k]); ray[k]=null; }
      ray.temp=null;
      ray.width=0; ray.height=0; ray.count=0; ray.key=''; ray.out=null; ray.dirty=false;
    }
    function rayTex(fmt,w,h) {
      const t=gl.createTexture(); ray.textures.push(t); gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D,t);
      gl.texStorage2D(gl.TEXTURE_2D,1,fmt,w,h);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      return t;
    }
    function rayTargets(w,h) {
      if(ray.textures.length && ray.width===w && ray.height===h) return true;
      const key=ray.key;dropRay();ray.key=key;
      while(gl.getError()!==gl.NO_ERROR) { /* earlier errors are not this allocation's */ }
      const fail=()=>{ray.error='Ray-tracing buffers could not be allocated ('+w+' x '+h+'); using the regular renderer.';dropRay();gl.bindFramebuffer(gl.FRAMEBUFFER,null);return false;};
      ray.fbo=gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER,ray.fbo);
      if(ray.blend) {
        ray.sum=[rayTex(gl.RGBA32F,w,h),rayTex(gl.RGBA16F,w,h),rayTex(gl.RGBA32F,w,h)];
        ray.sum.forEach((t,i)=>gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0+i,gl.TEXTURE_2D,t,0));
        gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1,gl.COLOR_ATTACHMENT2]);
        if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) return fail();
        if(rtSplit) {                             // one target a program: the colour sample (no blend), then each sum alone
          ray.temp=rayTex(gl.RGBA32F,w,h);
          for(const [k,t] of [['fboT',ray.temp],['fbo0',ray.sum[0]],['fbo1',ray.sum[1]],['fbo2',ray.sum[2]]]) {
            ray[k]=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,ray[k]);
            gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);
            if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) return fail();
          }
          gl.bindFramebuffer(gl.FRAMEBUFFER,ray.fbo);
        }
        ray.den=[rayTex(gl.RGBA16F,w,h),rayTex(gl.RGBA16F,w,h)];
        ray.fboD=gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER,ray.fboD);
        for(const t of ray.den) {                 // (each ping-pong target: one that failed to allocate made an export "succeed")
          gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);
          if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) return fail();
        }
      } else {
        for(let i=0;i<3;i++) {
          const t=rayTex(gl.RGBA32F,w,h);
          gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);
          if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) return fail();
        }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      if(gl.getError()===gl.OUT_OF_MEMORY) return fail();
      ray.width=w;ray.height=h;return true;
    }
    // The bloom (FS_BLOOM_*, bloomLevels). Its programs compile on the driver's threads where it can (rtPrograms): until
    // they are made the view shows no glow and is drawn again shortly (a still, snapshot, export or movie frame waits for
    // them). Its targets: the source at the picture's size and the levels, RGBA16F where float targets render (HDR),
    // else RGBA8. bloomPass returns the half-size level (the glow's light), or null - no glow this frame.
    const BL = {pr: null, tex: [], fbo: [], w: 0, h: 0, n: 0, fmt: 0, poll: 0, failed: false};
    function bloomDrop() {
      BL.tex.forEach(t => gl.deleteTexture(t)); BL.fbo.forEach(f => gl.deleteFramebuffer(f));
      BL.tex = []; BL.fbo = []; BL.w = BL.h = BL.n = 0;
    }
    function bloomTarget(w, h) {
      const t = gl.createTexture(), f = gl.createFramebuffer(); BL.tex.push(t); BL.fbo.push(f);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, BL.fmt, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    }
    function bloomPass(w, h, ps, postU) {
      if (BL.failed) return null;
      const L = bloomLevels(w, h, ps);
      if (!L.length) return null;
      if (!BL.pr) BL.pr = [rtp.get(FS_BLOOM_SRC, 'bloom source'), rtp.get(FS_BLOOM_DOWN, 'bloom down'), rtp.get(FS_BLOOM_UP, 'bloom up')];
      const wait = !!(st.scale || st.forceStill || ray.exporting || st.videoFrame);
      let made;
      try { made = BL.pr.map(pr => rtp.state(pr, wait)).every(x => x !== 'compiling'); }
      catch (e) { console.warn('bloom: its programs failed; no glow', e); BL.failed = true; BL.pr = null; return null; }
      if (!made) {
        if (!BL.poll) BL.poll = setTimeout(() => { BL.poll = 0; if (!st.dead && !st.lost && !st.raf) st.raf = requestAnimationFrame(view.drawAgain); }, 30);
        return null;
      }
      // targets: tex[0] the source, tex[i] level i's own light (i = 1 .. n - 1), up[i] level i with those below (i = 1 .. n - 2)
      const n = L.length;
      if (BL.w !== w || BL.h !== h || BL.n !== n) {
        bloomDrop();
        for (const fmt of ray.floatTargets ? [gl.RGBA16F, gl.RGBA8] : [gl.RGBA8]) {
          BL.fmt = fmt;
          let good = true;
          for (const l of L) good = bloomTarget(l.w, l.h) && good;
          for (let i = 1; i < n - 1; i++) good = bloomTarget(L[i].w, L[i].h) && good;
          if (good) break;
          bloomDrop();
        }
        if (!BL.tex.length) { BL.failed = true; console.warn('bloom: its targets could not be made; no glow'); return null; }
        BL.w = w; BL.h = h; BL.n = n;
      }
      const up = i => n + i - 1;                            // (up[i]'s index in tex / fbo)
      const [pS, pD, pU] = BL.pr, quad = () => gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      const had = [gl.BLEND, gl.SCISSOR_TEST, gl.DEPTH_TEST].map(k => gl.isEnabled(k));
      gl.disable(gl.BLEND); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, null);     // (no target is read while drawn into)
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, BL.fbo[0]); gl.viewport(0, 0, w, h);
      gl.useProgram(pS); postU(pS); gl.uniform1f(pS.U('bloomT'), BLOOM_T);
      quad();
      gl.useProgram(pD); gl.uniform1i(pD.U('src'), 15); gl.activeTexture(gl.TEXTURE15);
      for (let i = 1; i < n; i++) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, BL.fbo[i]); gl.viewport(0, 0, L[i].w, L[i].h); gl.bindTexture(gl.TEXTURE_2D, BL.tex[i - 1]);
        gl.uniform2f(pD.U('dst'), L[i].w, L[i].h); gl.uniform1i(pD.U('karis'), i === 1); quad();
      }
      gl.useProgram(pU); gl.uniform1i(pU.U('src'), 15); gl.uniform1i(pU.U('own'), 9);
      for (let i = n - 2; i >= 1; i--) {                    // level i = its own light x its weight + the tent of level i + 1
        const below = i === n - 2 ? BL.tex[n - 1] : BL.tex[up(i + 1)];
        gl.bindFramebuffer(gl.FRAMEBUFFER, BL.fbo[up(i)]); gl.viewport(0, 0, L[i].w, L[i].h);
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, below);
        gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, BL.tex[i]);
        gl.uniform2f(pU.U('dst'), L[i].w, L[i].h); gl.uniform1f(pU.U('gain'), i === n - 2 ? L[n - 1].wt : 1); gl.uniform1f(pU.U('wOwn'), L[i].wt);
        quad();
      }
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, null);
      [gl.BLEND, gl.SCISSOR_TEST, gl.DEPTH_TEST].forEach((k, i) => { if (had[i]) gl.enable(k); else gl.disable(k); });
      // FS_POST: source x w0 + half-size x (its weight when it is the smallest level, else 1)
      return {src: BL.tex[0], top: n > 2 ? BL.tex[up(1)] : BL.tex[1], w: [L[0].wt, n > 2 ? 1 : L[1].wt]};
    }
    // one full-screen draw in bands of at most ~1 M pixels (256 k on a software renderer), each flushed: one long draw
    // of a heavy scene at 8 - 16 M pixels ran into the GPU's watchdog (a lost context: black or hung exports)
    function bandedDraw(w,h) {
      if(st.strips) { view.drawStrips(0,0,w,h,'ray'); return; }     // (a low-end GPU: bands sized by their measured time)
      const rows=Math.max(1,Math.floor((software?262144:1048576)/Math.max(1,w)));
      if(rows>=h) { gl.drawArrays(gl.TRIANGLE_STRIP,0,4); return; }
      gl.enable(gl.SCISSOR_TEST);
      for(let y=0;y<h;y+=rows) { gl.scissor(0,y,w,Math.min(rows,h-y)); gl.drawArrays(gl.TRIANGLE_STRIP,0,4); gl.flush(); }
      gl.disable(gl.SCISSOR_TEST);
    }
    // the clip of the traced scene: {m (RAY_GLSL rtClipM bits), n (unit, box units, towards the viewer), d: [lo, hi] of
    // dot(p - ctr, n)} or null; R: the view's rotation (its third column: towards the viewer)
    function rayClip(R) {
      const tr=sceneTr();
      if(tr) return tr.clip?tr.clip(R):null;
      if(st.traceScene||st.cut!==1) return null;
      return {m:3,n:[R[6],R[7],R[8]],d:[-1e30,st.depth]};    // (FS's cut 1: kept dot(p - ctr, towards the viewer) <= depth)
    }
    // the path tracers' common uniforms (RAY_GLSL): lens, lights, ambient occlusion's reach, the numbers
    function rayUniforms(U,g,w,h) {
      const L=Object.assign(rtLightSet(g,!!sceneTr()),st.rtLightsTune||{}), lens=lensOf(g);   // (st.rtLightsTune: tuning a rig by hand)
      gl.uniform1f(U('focal'),lens.focal);gl.uniform1f(U('pxk'),2/(lens.focal*h));gl.uniform1f(U('dist'),st.dist*lens.k);
      gl.uniform1i(U('rtQmc'),g.rtQmc?1:0);gl.uniform1i(U('rtLightMode'),L.mode);
      gl.uniform1i(U('rtTone'),TONES[g.rtTone]??1);gl.uniform1f(U('rtExpo'),g.exposure||0);
      gl.uniform4f(U('lightParams'),g.ambient*(L.mode?L.env:1),g.key*L.key,g.specular,g.quality==='fast'?0:1);
      const a=g.azimuth*Math.PI/180;    // fill: the other side, low and in front; rim: behind, above, the other side
      gl.uniform4f(U('rtFill'),-Math.sin(a)*0.8,0.12,0.6,g.key*L.fill*(g.rtFill??1));gl.uniform4f(U('rtRim'),-Math.sin(a)*0.55,0.6,-0.6,g.key*L.rim*(g.rtRim??1));
      gl.uniform4f(U('rtSizes'),L.fillSize,L.rimSize,L.unshadowed,L.floor);
      const hd=st.head,cz=hd&&(hd.crop_size||[hd.crop,hd.crop,hd.crop]),boxA=hd&&hd.apix_file&&cz&&cz[0]?hd.apix_file*Math.max(...cz):0;
      gl.uniform2f(U('rtAO'),g.rtAoRadius>0?g.rtAoRadius/(boxA||100):0,g.rtAoStrength);
      // the studio dome's gradient (RT_ENVS; 'dome': the rig's own floor to 1, as before) x its strength
      const ev=RT_ENVS[g.rtEnv]||null, es=g.rtEnvStrength??1, lo=ev?ev.lo:[L.floor,L.floor,L.floor], hi=ev?ev.hi:[1,1,1];
      gl.uniform3f(U('rtEnvLo'),lo[0]*es,lo[1]*es,lo[2]*es);gl.uniform3f(U('rtEnvHi'),hi[0]*es,hi[1]*es,hi[2]*es);
      // the floor across the camera's up, rtFloorY scene radii below the centre of rotation (the particle's radius)
      const R=mat3FromQuat(st.q),up=[R[3],R[4],R[5]],rad=0.5*Math.max(0.2,(st.head&&st.head.extent)||1);
      gl.uniform4f(U('rtFloorP'),up[0],up[1],up[2],(g.rtFloorY??-1)*rad+up[0]*st.ctr[0]+up[1]*st.ctr[1]+up[2]*st.ctr[2]);
      gl.uniform1i(U('rtFloorMode'),g.rtFloor==='catcher'?1:g.rtFloor==='floor'?2:0);gl.uniform2f(U('rtFloorR'),1.2*rad,3.2*rad);
      // the clip (RAY_GLSL rtClip*, rt-clip): the page tracer's (modelview: its slab / a focus's near plane), else the map
      // cut open (setCut 'cut': what lies in front of depth gone, the cut face closed); none - every clip test a no-op
      const cl=rayClip(R);
      gl.uniform1i(U('rtClipM'),cl?cl.m:0);gl.uniform3f(U('rtClipN'),...(cl?cl.n:[0,0,1]));gl.uniform2f(U('rtClipD'),...(cl?cl.d:[-1e30,1e30]));
      // the scene's own lights (setLights: already in box units / camera space)
      const SL=(st.rtLights||[]).slice(0,8),n=SL.length,fl=k=>{const a=new Float32Array(32);SL.forEach((x,i)=>a.set(x[k],4*i));return a;};
      gl.uniform1i(U('rtNL'),n);
      if(n){gl.uniform4fv(U('rtLP[0]'),fl('P'));gl.uniform4fv(U('rtLC[0]'),fl('C'));gl.uniform4fv(U('rtLD[0]'),fl('D'));gl.uniform4fv(U('rtLE[0]'),fl('E'));}
      // the volumetric media (VOL_GLSL; a tracer without them has none of these uniforms): the cloud's range as map
      // bytes (lo / hi: fractions of the contour level above the map's zero), its extinction per box unit (density: the
      // optical depth of 10 A at the top), colour (w 1: the map's own) and anisotropy; the haze's extinction per box unit
      // (density: across the particle), anisotropy and slab (2 particle radii either side of the centre, along the view)
      const V=volNow();
      if(V) {
        const zt=hd&&hd.max>hd.min?Math.min(1,Math.max(0,-hd.min/(hd.max-hd.min))):0, lv=st.iso-zt;
        gl.uniform1i(U('vCloud'),V.cloud?(g.rtCloud==='alone'?2:1):0);
        gl.uniform4f(U('vCloudP'),zt+g.rtCloudLo*lv,zt+g.rtCloudHi*lv,g.rtCloudDensity*(boxA||100)/10,g.rtCloudG);
        const cc=g.rtCloudColor?hexrgb(g.rtCloudColor).map(x=>Math.pow(x,2.2)):[0,0,0];
        gl.uniform4f(U('vCloudC'),cc[0],cc[1],cc[2],g.rtCloudColor?0:1);
        if(V.cloud){cloudMajorants();gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_3D,view.majTex);gl.uniform1i(U('vMaj'),9);}
        else{gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_3D,dummyR);gl.uniform1i(U('vMaj'),9);}
        const hc=hexrgb(g.rtHazeColor||'#ffffff').map(x=>Math.pow(x,2.2));
        gl.uniform1i(U('vHaze'),V.haze?1:0);const hz=(st.hazeSlab||1.2)*rad;gl.uniform4f(U('vHazeP'),g.rtHazeDensity/(2*rad),g.rtHazeG,-hz,hz);gl.uniform3f(U('vHazeC'),hc[0],hc[1],hc[2]);gl.uniform1i(U('vHazeDim'),st.hazeDim!==false);gl.uniform1f(U('vHazeW'),(st.hazeWidth??1.6)*rad);
        if(V.specks) {
          // the specks (VOL_GLSL SPECKS): the region (the haze's slab and sideways fade whether the haze is on or not, or a
          // shell of 0.7 - 1.2 box radii), its volume -> the cell giving rtSpeckAmount x SPECK_N specks at half the cells
          // taken; radius in box units (px: CSS pixels of the view at its distance - an export the size of the view)
          const shell=g.rtSpeckSpread==='shell', zh=(st.hazeSlab||1.2)*rad, sw=(st.hazeWidth??1.6)*rad, ri=0.7*rad, ro=1.2*rad;
          // taken. r: the glow's reach (speckAlpha), twice the size's radius - the glow is at half its peak about the size's
          // radius and covers as much as a disc that size (as the hard specks before: the same look when small, the same
          // light). A speck stays within 0.3 of its cell (speckAt; its centre within the rest): specks too big for the cell
          // grow it (the largest, 1.5 x the mean, at the centre's distance: the same cell in perspective and orthographic;
          // beyond the centre a perspective view's largest may meet the cap) - fewer of them, not all capped to one size
          const vol=shell?4/3*Math.PI*(ro**3-ri**3):2*Math.PI*sw*sw*2*zh, occ=0.5;
          const px=g.rtSpeckUnit==='px', r=g.rtSpeckSize/(px?1:(boxA||100)), pxk=px?2/(lens.focal*Math.max(1,canvas.clientHeight)):0;
          const rmax=1.5*r*(px?st.dist*lens.k*pxk:1);
          const cell=Math.max(Math.cbrt(occ*vol/Math.max(1,g.rtSpeckAmount*SPECK_N)),rmax/0.3);
          gl.uniform4f(U('vSpkP'),cell,occ,r,pxk);
          gl.uniform4f(U('vSpkR'),shell?1:0,shell?ri:0,shell?ro:zh,sw);
          const glowC=hexrgb(g.rtSpeckColor||g.rtHazeColor||'#ffffff').map(x=>Math.pow(x,2.2)*4*g.rtSpeckBright);
          const refl=hexrgb(g.rtSpeckColor||'#ffffff').map(x=>Math.min(1,Math.pow(x,2.2)*g.rtSpeckBright));
          gl.uniform4f(U('vSpkC'),glowC[0],glowC[1],glowC[2],g.rtSpeckGlow);gl.uniform4f(U('vSpkA'),refl[0],refl[1],refl[2],0.6);
          gl.uniform1ui(U('vSpkSeed'),(Math.imul(g.rtSpeckSeed>>>0,0x9e3779b1)^0x5bd1e995)>>>0);gl.uniform1f(U('vSpkL'),g.rtSpeckLight??0);
        }
      }
    }
    // the programs a trace needs: [the tracer] (its three outputs at once), or on Direct3D (rtSplit) [colour, normal +
    // depth, albedo] - each with one output, compiled by the driver's own threads (RAY_GLSL RT_OUT)
    // the tracer's programs: [the tracer] (its three outputs at once), or on Direct3D (rtSplit) [colour, normal +
    // depth, albedo] - each with one output, compiled by the driver's own threads (RAY_GLSL RT_OUT)
    // vol (volNow): the VOLUMETRIC variant (a scene tracer's source({volumetric: true}), kept as tr.srcV) - in the same
    // cache by its text, so turning a medium on compiles and warms it in the background as any other program
    // (vol 2: the specks too - source({volumetric: true, specks: true}), tr.srcVS; FS_RAY_MAP_VS)
    function raySpecs(tr,plain,vol=0) {
      vol=+vol||0;const sk=['src','srcV','srcVS'][vol],tag=['',' + media',' + media + specks'][vol];
      if(tr&&!tr[sk]) {const t=performance.now();tr[sk]=vol?tr.source(vol===2?{volumetric:true,specks:true}:{volumetric:true}):tr.source();rtMark('source '+(tr.label||'scene tracer')+tag,performance.now()-t,{chars:tr[sk].length});}
      const base=tr?tr[sk]:plain?[FS_RAY_MAP,FS_RAY_MAP_V,FS_RAY_MAP_VS][vol]:FS_RAY, name=(tr?(tr.label||'scene tracer'):plain?'ray (map)':'ray (page scene)')+tag;
      return rtSplit ? (ray.blend?[0,1,2]:[0]).map(k=>[rtOut(base,k),name+' '+['colour','normal + depth','albedo'][k]]) : [[base,name]];   // (no float blending: no denoiser inputs)
    }
    function rayPrograms(tr,plain,vol=0) { return raySpecs(tr,plain,vol).map(([src,n])=>programLater(src,n)); }
    // the programs beside the tracer: the running mean, the denoiser's, the split tracer's adder
    function rtSupport() {
      if(!progAccum) progAccum=programLater(FS_ACCUM,'accumulate');
      if(ray.blend&&!progResolve){progResolve=programLater(FS_RESOLVE,'resolve');progAtrous=programLater(FS_ATROUS,'a-trous');}
      if(ray.blend&&rtSplit&&!progSplit) progSplit=programLater(FS_SPLIT,'split');
      return [progAccum].concat(ray.blend?[progResolve,progAtrous]:[],ray.blend&&rtSplit?[progSplit]:[]);
    }
    const rtSupportSpecs=()=>[[FS_ACCUM,'accumulate']].concat(ray.blend?[[FS_RESOLVE,'resolve'],[FS_ATROUS,'a-trous']]:[],ray.blend&&rtSplit?[[FS_SPLIT,'split']]:[]);
    // The note over the view while the tracer loads (rtLoadText; reducedNote's 'Preparing the ray tracer…' shows it):
    // a spinning ring and the seconds since the first frame that waited (its own timer), gone with the first sample; a
    // give-up (rtGiveUp, past loadMax()) or a failure is said there for 8 s and in the panels' status (raytrace.reason).
    // Without KHR_parallel_shader_compile the note is on the screen before anything compiles (bgReady)
    const rl = {t0: 0, el: null, timer: 0, hide: 0, phase: '', shown: false};
    const loadMax = () => opts.rtLoadMaxMs > 0 ? opts.rtLoadMaxMs : RT_LOAD_MAX_MS;
    function rtLoadNote(phase, why) {
      clearTimeout(rl.hide); rl.hide = 0;
      if (!phase) { clearInterval(rl.timer); rl.timer = 0; rl.phase = ''; if (rl.el) rl.el.style.display = 'none'; return; }
      if (phase === 'loading' && !rl.t0) rl.t0 = performance.now();
      rl.phase = phase;
      if (!rl.el && !opts.quiet && canvas.parentElement && typeof document !== 'undefined') {
        view.spinStyle();
        const n = rl.el = document.createElement('div');
        n.className = 'v3-rtload'; n.setAttribute('role', 'status'); n.setAttribute('aria-live', 'polite');
        // (the page's theme: --glass / --ink / --ink2 / --line / --font, the dashboard's dark values where a page has none)
        n.style.cssText = 'position:absolute;z-index:7;pointer-events:none;transform:translate(-50%,-50%);box-sizing:border-box;max-width:min(400px,88%);'
          + 'padding:10px 14px;border-radius:10px;text-align:center;font:13px/1.45 var(--font,system-ui,sans-serif);background:var(--glass,rgba(22,25,32,.86));'
          + 'color:var(--ink,#ECEEF1);border:1px solid var(--line,#272C36);box-shadow:0 4px 14px rgba(0,0,0,.35);display:none';
        const t = document.createElement('div'), s = document.createElement('div');
        t.className = 'v3-rtload-t'; t.style.fontWeight = '600';
        s.className = 'v3-rtload-s'; s.style.cssText = 'color:var(--ink2,#A3A9B5);font-size:12px;margin-top:2px';
        n.append(t, s); canvas.parentElement.appendChild(n);
      }
      const n = rl.el;
      const show = () => {
        if (st.dead || !rl.phase) { clearInterval(rl.timer); rl.timer = 0; return; }
        const T = rtLoadText(rl.phase, performance.now() - rl.t0, !!parallelRT, loadMax(), why);
        if (!n || !T) return;
        const t = n.firstChild;
        if (T.spin && !t.querySelector('.v3-spin')) { t.textContent = ''; const sp = document.createElement('span'); sp.className = 'v3-spin'; t.append(sp, document.createTextNode('')); }
        if (!T.spin && t.querySelector('.v3-spin')) t.textContent = '';
        if (T.spin) t.lastChild.textContent = T.title; else if (t.textContent !== T.title) t.textContent = T.title;
        if (n.lastChild.textContent !== T.sub) n.lastChild.textContent = T.sub;
        n.style.left = (canvas.offsetLeft + canvas.offsetWidth / 2) + 'px'; n.style.top = (canvas.offsetTop + canvas.offsetHeight / 2) + 'px';
        n.style.display = '';
      };
      clearInterval(rl.timer); rl.timer = 0;
      show();
      if (phase === 'loading') {
        rl.timer = setInterval(show, 500);
        if (!rl.shown) { rl.shown = true; rtMark('loading note shown'); }
      } else rl.hide = setTimeout(() => rtLoadNote(''), 8000);
    }
    // compiling took over loadMax(): the regular renderer, the note and the status say so; turning ray tracing off and
    // on tries again (the programs stay in the cache, so a compile that finished meanwhile starts at once)
    function rtGiveUp() {
      const T = rtLoadText('slow', 0, true, loadMax());
      ray.error = T.reason; ray.errorSlow = true; ray.preparing = false; rl.t0 = 0; rl.shown = false;
      rtMark('gave up loading', loadMax()); dropRay(); rtLoadNote('slow');
      return false;
    }
    function rtLoadFailed(why) { ray.preparing = false; rl.t0 = 0; rl.shown = false; rtLoadNote('failed', why); }
    function rlReset() {
      if (ray.errorSlow) { ray.error = ''; ray.errorSlow = false; }
      rl.t0 = 0; rl.shown = false; rtLoadNote('');
      BG.t = 0; BG.queued = 0; BG.src.clear(); st.rtBgUntil = 0; clearTimeout(ray.wait); ray.wait = 0;
    }
    // Without KHR_parallel_shader_compile (Firefox) the first look at a program waits for its compile, and so does any
    // call that reads from this context after it (a fence, a pixel, a limit) - but the browser compiles in its GPU
    // process meanwhile: issued and left alone for the compile's time, the read is immediate (Firefox, Windows, the
    // map tracer's colour program: read at once 7.5 s, after 4 s 4.3 s, after 15 s 0 ms). A frame drawn meanwhile also
    // waits there, and the page's paints with it (no animation frame for the compile's time). So: the note shown and
    // painted, every program issued in a task of its own after that frame, then nothing drawn or read on this context
    // (st.rtBgUntil: draw, fences, timers, strips) until the estimate - 1.5 x this browser's last measured time for the
    // same programs (localStorage celeris-v3-rt-compile-ms; the same programs took 12.9 s, then 18.4 s after a reload
    // there), else RT_BG_FIRST_MS - then read: the page waits only for what the estimate missed, and learns the time
    const BG = {t: 0, est: 0, key: '', queued: 0, req: 0, src: new Set()};   // (queued: the request id waiting for its paint)
    const RT_BG_FIRST_MS = 10000, BG_STORE = 'celeris-v3-rt-compile-ms';
    st.rtBgUntil = 0;
    function bgTimes() { try { const o = JSON.parse(localStorage.getItem(BG_STORE) || '{}'); return o && typeof o === 'object' ? o : {}; } catch (e) { return {}; } }
    // (the first time: RT_BG_FIRST_MS; 0 on a software renderer, whose links are quick - SwiftShader builds its pipeline
    // at the first draw; opts.rtBgFirstMs for tests and measurements)
    function bgEstimate(key) { const v = +bgTimes()[key]; return v > 0 && v < 600000 ? v : opts.rtBgFirstMs >= 0 ? +opts.rtBgFirstMs : software ? 0 : RT_BG_FIRST_MS; }
    function bgStore(key, ms) {
      try { const o = bgTimes(); delete o[key]; o[key] = Math.round(ms); const k = Object.keys(o); for (const x of k.slice(0, Math.max(0, k.length - 24))) delete o[x];
        localStorage.setItem(BG_STORE, JSON.stringify(o)); } catch (e) { /* no storage: the first-time estimate each time */ }
    }
    const bgSpecs = () => { const tr = sceneTr(); return rtSupportSpecs().concat(raySpecs(tr, !tr && !st.traceScene, volVariant(volNow()))); };
    // a draw when the estimate is up (frames asked for meanwhile wait for it: draw)
    function bgLater() {
      if (!ray.wait) ray.wait = setTimeout(() => { ray.wait = 0; if (!st.dead && !st.raf) st.raf = requestAnimationFrame(view.draw); }, Math.max(0, st.rtBgUntil - performance.now()) + 5);
    }
    function bgIssue(req) {
      if (BG.queued !== req) return;                 // (cancelled - ray tracing off, a give-up, a lost context - or a newer request)
      BG.queued = 0;
      if (st.dead || st.lost || BG.t || st.graphics.raytrace !== 'progressive' || ray.exporting) return;
      const specs = bgSpecs();
      if (specs.every(([s]) => rtp.made(s))) return;
      specs.forEach(([s, n]) => { programLater(s, n); BG.src.add(s); });
      BG.key = renderer + '|' + specs.map(([, n]) => n).join(', ');
      BG.est = Math.min(bgEstimate(BG.key), loadMax()); BG.t = performance.now(); st.rtBgUntil = BG.t + BG.est;
      rtMark('issued, read after the estimate', null, {estimateMs: Math.round(BG.est)});
      bgLater();
    }
    // (traceSample, no extension, not an export) true: every program compiled and read
    function bgReady(tr, plain, vol) {
      if (ray.count > 0 && !BG.t && !BG.queued) return true;   // (samples drawn: this trace's programs are made)
      const specs = rtSupportSpecs().concat(raySpecs(tr, plain, vol));
      if (specs.every(([s]) => rtp.made(s))) { BG.t = 0; BG.src.clear(); st.rtBgUntil = 0; return true; }
      const now = performance.now();
      if (!rl.t0) rl.t0 = now;
      // (once issued, the batch is read at its estimate, capped at loadMax(), even past the limit: Firefox cannot cancel a
      // compile, and any call on this context - the regular renderer's too - would wait for it all the same)
      if (!BG.t && now - rl.t0 > loadMax()) { BG.queued = 0; st.rtBgUntil = 0; rtGiveUp(); return false; }
      ray.preparing = true;
      if (!BG.t) {                                   // (issued once this frame, with the note, is on the screen)
        if (!BG.queued) {
          const req = BG.queued = ++BG.req; rtLoadNote('loading');
          const t0 = performance.now();
          requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(() => { if (BG.queued !== req) return; if (rl.phase) rtMark('loading note painted'); bgIssue(req); }, Math.max(0, 40 - (performance.now() - t0)))));
        }
        return false;
      }
      if (performance.now() < st.rtBgUntil) { bgLater(); return false; }
      // (a program this batch did not issue - a medium turned on meanwhile: issued in a batch of its own, not read now)
      if (specs.some(([s]) => !BG.src.has(s) && !rtp.made(s))) { BG.t = 0; BG.src.clear(); st.rtBgUntil = 0; bgLater(); return false; }
      const t = performance.now();
      try { specs.forEach(([s, n]) => rtp.state(programLater(s, n))); }
      finally {
        const end = performance.now(), waited = end - t, total = end - BG.t;
        // (a read that waited: the compile's time exactly, 50 % added; one that did not: 5 % less next time)
        bgStore(BG.key, waited > 30 ? 1.5 * total : 0.95 * Math.min(BG.est, total));
        rtMark('read after the background compile', waited, {totalMs: Math.round(total), estimateMs: Math.round(BG.est)});
        BG.t = 0; BG.src.clear(); st.rtBgUntil = 0;
      }
      return true;
    }
    const bgQuiet = () => st.rtBgUntil > performance.now();   // (nothing read from the context: bgReady)
    // Pre-warm (rt-startup): once a map (or a page's scene tracer) is shown and the page is idle, the programs its trace
    // would need start compiling on the driver's threads, so that turning ray tracing on finds them made (ANGLE D3D11:
    // ~8 s for the colour tracer). Only where it costs the page nothing - KHR_parallel_shader_compile, a GPU that is not
    // software or low end (opts.rtPrewarm true / false overrides) - and in every browser: it used to wait for one that
    // had used ray tracing before (localStorage celeris-v3-rt-used), so the first switch of a profile, and of every
    // private window, paid the whole compile. Compiling only: the warming draw waits for the first trace (it needs the
    // trace's targets and uniforms)
    let prewarmTimer = 0;
    // a lost context: every program, target and fence of the tracer belonged to it - forgotten, never
    // reused (a restored context would compile them again; the view reloads or stays empty until then)
    function rtLost() {
      rtp.forget(); progRay = progRayMap = progAccum = progResolve = progAtrous = progSplit = null;
      BL.pr = null; BL.tex = []; BL.fbo = []; BL.w = BL.h = BL.n = 0; clearTimeout(BL.poll); BL.poll = 0;   // (the bloom's: the lost context's too)
      if (st.tracer) st.tracer.prog = null;
      view.majTex = null; view.majOf = null;                 // (the cloud's majorants: a texture of the lost context too)
      ray.textures = []; for (const k of ['fbo', 'fboD', 'fboT', 'fbo0', 'fbo1', 'fbo2']) ray[k] = null;
      ray.temp = ray.out = ray.sum = ray.den = null; ray.width = ray.height = ray.count = 0; ray.key = ''; ray.dirty = false; ray.preparing = false;
      clearTimeout(ray.wait); ray.wait = 0; clearTimeout(rtT.poll); rtT.poll = 0; rtT.fences = []; rtT.t0 = 0;
      if (prewarmTimer) { if (typeof cancelIdleCallback === 'function') cancelIdleCallback(prewarmTimer); clearTimeout(prewarmTimer); prewarmTimer = 0; }
      view.reducedNote(false); rlReset();               // (the loading note: its ticker stops)
    }
    function rtPrewarm(why) {
      if (st.dead || !parallelRT || !ray.floatTargets || prewarmTimer || opts.rtPrewarm === false) return;
      if ((software || st.lowEndHw) && opts.rtPrewarm !== true) return;      // (true: tests, measurements)
      const go = () => {
        prewarmTimer = 0;
        if (st.dead || st.lost || !st.head || st.multi || rayReason()) return;
        // (a hidden page compiles nothing - the idle callback's timeout runs it there too: asked again once shown)
        if (typeof document !== 'undefined' && document.hidden) { prewarmTimer = setTimeout(go, 3000); return; }
        try { const tr = sceneTr(); rtSupport(); rayPrograms(tr, !tr && !st.traceScene, volVariant(volNow())); st.rtPrewarmed = why; }
        catch (e) { console.warn(e); }
      };
      prewarmTimer = typeof requestIdleCallback === 'function' ? requestIdleCallback(go, {timeout: 4000}) : setTimeout(go, 1500);
    }
    // one tracer program's uniforms and textures for this sample (false: a page scene not ready - nothing to draw)
    function rayPass(pr,tr,ts,w,h) {
      const g=st.graphics,U=pr.U,sh=st.head.shape,m=Math.max(...sh),lens=lensOf(g);
      gl.useProgram(pr);bindAll();
      gl.uniform1i(U('vol'),0);gl.uniform1i(U('col'),1);gl.uniform1i(U('useCol'),st.useCol&&!!st.texC);
      gl.uniform3f(U('ext'),sh[2]/m,sh[1]/m,sh[0]/m);gl.uniformMatrix3fv(U('rot'),false,mat3FromQuat(st.q,ROT9));
      gl.uniform1f(U('iso'),st.iso);gl.uniform1f(U('aspect'),w/h);gl.uniform2f(U('pan'),...st.pan);gl.uniform3f(U('ctr'),...st.ctr);
      gl.uniform3f(U('base'),...st.look.base);gl.uniform2f(U('crange'),...st.crange);gl.uniform1i(U('cmap'),st.cmap);
      gl.uniform1i(U('colorBy'),st.look.colorBy);gl.uniform3f(U('front'),...st.look.front);gl.uniform3f(U('back'),...st.look.back);
      const R=0.5*(st.head.extent||0.8),E=st.dist*lens.k;gl.uniform2f(U('dspan'),E-R,2*R);
      graphicsUniforms(gl,U,g,graphicsBudget(g,false,software));
      gl.uniform1i(U('sampleIndex'),ray.count);gl.uniform1i(U('bounceCount'),g.rtBounces);gl.uniform2f(U('resolution'),w,h);
      gl.uniform4f(U('material'),g.rtRoughness,g.rtReflectivity,g.rtLightSize,g.rtEnvironment);
      // the lens (so that with path tracing the depth of field and the focus work together): a look
      // with its sharp depth in A sets the aperture so that the blur at the edge of the regular picture's ramp (sharp
      // depth + ramp from the focus plane) is the regular picture's full blur (12 x dof CSS px, its radius): a thin lens's
      // blur radius there is aperture x d0 x focal x h / (2 f (f + d0)) device px, h / px the picture's CSS height - so
      // 'depth of field' sets how much and 'sharp depth' where, as in the regular picture; an older look (sharp depth in
      // box units) keeps its aperture of dof x 0.035
      {const FL=view.focusLens(g),fd=Math.max(0.02,E+FL.y);let ap=g.dof*0.035;
       if(g.dof>0&&g.focusRangeA>0){const d0=Math.max(1e-4,FL.z+FL.ramp),hc=Math.max(1,h*Math.max(canvas.clientWidth,1)/Math.max(w,1));ap=24*g.dof*fd*(fd+d0)/(d0*lens.focal*hc);}
       gl.uniform1f(U('aperture'),ap);gl.uniform1f(U('focusDistance'),fd);}
      gl.uniform1i(U('mesh'),st.mesh);
      gl.uniform1i(U('mFront'),g.meshLayers==='front');gl.uniform1f(U('mFrontB'),1.5/Math.max(...st.head.shape));
      gl.uniform1i(U('rtAuxOff'),ray.count>=AUX_N);
      rayUniforms(U,g,w,h);
      if(tr) {                                   // its own textures and uniforms; false: not ready (nothing drawn)
        let ok=false;
        const tb=performance.now(),first=!tr.boundOnce;
        try {ok=tr.bind(pr,{w,h,software});if(first&&ok){tr.boundOnce=true;const S=typeof tr.stats==='function'?tr.stats():null;rtMark('scene bind',performance.now()-tb,S?{stats:S}:null);}} catch(e){tr.failed=(tr.label||'The model scene')+' could not be ray traced ('+(e.message||e)+'); using the regular renderer.';console.warn(e);rtLoadFailed(tr.failed);}
        if(!ok) return false;
        gl.useProgram(pr);
      } else {
        // the scene's inputs (units 11 - 15, and 4: the regular picture); dummies keep every sampler complete
        gl.activeTexture(gl.TEXTURE11);gl.bindTexture(gl.TEXTURE_3D,dummyR);gl.uniform1i(U('rtZw'),11);
        for(const [unit,name] of [[12,'rtCol'],[13,'rtDep'],[14,'rtNorm']]){gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,dummy2);gl.uniform1i(U(name),unit);}
        gl.activeTexture(gl.TEXTURE15);gl.bindTexture(gl.TEXTURE_3D,dummyRGBA);gl.uniform1i(U('rtVox'),15);
        gl.activeTexture(gl.TEXTURE7);gl.bindTexture(gl.TEXTURE_3D,dummyRGBA);gl.uniform1i(U('rtScolT'),7);
        gl.activeTexture(gl.TEXTURE4);gl.bindTexture(gl.TEXTURE_2D,st.scene);gl.uniform1i(U('rtScene'),4);
        gl.uniform1i(U('hasScene'),!!ts);gl.uniform1i(U('useMap'),!st.meshNow&&!(volNow()&&st.graphics.rtCloud==='alone'));gl.uniform1i(U('rtOver'),false);gl.uniform1i(U('useVox'),false);gl.uniform1f(U('voxSkip'),0);gl.uniform1i(U('rtDebug'),st.rtDebug|0);
        gl.uniform1f(U('rtZA'),-1);gl.uniform1f(U('rtZB'),0);gl.uniform1f(U('mapAlpha'),st.salpha);gl.uniform1i(U('rtZone'),false);gl.uniform1f(U('rtZero'),0);
        gl.uniform1f(U('rtNear'),1e6);gl.uniform3f(U('rtFog'),0,1,0);gl.uniform1f(U('rtCtx'),0);gl.uniform1i(U('rtScol'),false);gl.uniform3f(U('rtSq'),1,1,1);
        gl.uniform1i(U('rtPlane'),-1);gl.uniform1f(U('rtPlaneK'),0);gl.uniform1f(U('rtOccR'),0);gl.uniform3f(U('rtVoxLo'),-sh[2]/m/2,-sh[1]/m/2,-sh[0]/m/2);gl.uniform3f(U('rtVoxSz'),sh[2]/m,sh[1]/m,sh[0]/m);gl.uniform1f(U('rtExp'),st.graphics.exposure||0);
        if(ts) ts.bind(U);
        gl.useProgram(pr);
      }
      return true;
    }
    // a 1 x 1 draw (warming a program: whatever the driver compiles at a first draw) or the whole target in bands
    function rayDraw(w,h,warmOnly) {
      if(!warmOnly) { bandedDraw(w,h); return; }
      gl.enable(gl.SCISSOR_TEST);gl.scissor(0,0,1,1);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);gl.disable(gl.SCISSOR_TEST);
    }
    function traceSample(w,h) {
      const tr=sceneTr(), vol=volVariant(volNow());   // (vol: the tracer's VOLUMETRIC (+ SPECKS) variant - rayPrograms)
      // the tracers compile in the background (rtPrograms): until they are compiled and warm the regular picture stays,
      // the canvas says "Preparing the ray tracer", and the frame is looked at again (200 ms while compiling, 30 ms while
      // the warming draw runs); an export waits for the compiler (and does not warm)
      const plain=!tr&&!st.traceScene;
      if(!rtT.t0) rtStart('first traced frame');
      let progs,need,states;
      const later=ms=>{if(!ray.exporting&&!ray.wait) ray.wait=setTimeout(()=>{ray.wait=0;if(!st.dead&&!st.raf) st.raf=requestAnimationFrame(view.draw);},ms);};
      // still compiling: looked at again after ms, or past loadMax() since the first wait the regular renderer for good
      const compiling=ms=>{if(!ray.exporting){const t=performance.now();if(!rl.t0) rl.t0=t;else if(t-rl.t0>loadMax()) return rtGiveUp();}ray.preparing=true;later(ms);return false;};
      const failed=(e,scene)=>{
        if(scene&&tr) tr.failed=(tr.label||'The model scene')+'\'s ray tracer did not compile on this GPU; using the regular renderer.';
        else {ray.error='Ray tracing is unavailable on this GPU; using the regular renderer.';dropRay();}
        console.warn(e);rtLoadFailed(scene&&tr?tr.failed:ray.error);return false;
      };
      // without KHR_parallel_shader_compile: compiled in the background first (bgReady), read only after
      if(!parallelRT&&!ray.exporting) { let ok=false; try {ok=bgReady(tr,plain,vol);} catch(e){return failed(e,true);} if(!ok) return false; }
      try {if(rtSupport().map(p=>rtp.state(p,ray.exporting)).includes('compiling')) return compiling(200);}
      catch(e){return failed(e,false);}
      try {progs=rayPrograms(tr,plain,vol);
        if(tr) tr.prog=progs[0];
        need=ray.blend?progs:[progs[0]];             // (no float blending: the colour only, no denoiser)
        states=need.map(p=>rtp.state(p,ray.exporting));}
      catch(e){return failed(e,true);}
      if(states.includes('compiling')) return compiling(200);
      if(states.includes('warming')) {ray.preparing=true;later(30);return false;}
      const warmOnly=states.includes('linked');
      {const t=performance.now(),had=ray.textures.length&&ray.width===w&&ray.height===h;if(!rayTargets(w,h)) return false;if(!had) rtMark('targets '+w+' x '+h,performance.now()-t);}
      const ts=tr ? null : st.traceScene;
      // the scene's G-buffer and voxel proxy, once per accumulation (the camera is fixed until the next redraw resets it)
      if(ts && ray.count===0 && !warmOnly) { try { ts.prepare(w,h); } catch(e) { ray.error='Ray tracing of this scene failed; using the regular renderer.'; console.warn(e); dropRay(); return false; } }
      if(warmOnly || ray.count<rayTarget()) {
        const tSub=performance.now();
        const fail=()=>{gl.bindFramebuffer(gl.FRAMEBUFFER,null);return false;};
        const into=fbo=>{gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);gl.viewport(0,0,w,h);};
        const blendOn=()=>{gl.enable(gl.BLEND);gl.blendEquation(gl.FUNC_ADD);gl.blendFunc(gl.ONE,gl.ONE);};
        if(ray.blend&&ray.count===0) {
          into(ray.fbo);gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1,gl.COLOR_ATTACHMENT2]);
          for(let i=0;i<3;i++) gl.clearBufferfv(gl.COLOR,i,[0,0,0,0]);
        }
        let tU=0;
        if(ray.blend&&!rtSplit) {                  // the three sums at once (past AUX_N samples rtAux adds zeros)
          into(ray.fbo);if(!rayPass(progs[0],tr,ts,w,h)) return fail();tU=performance.now();into(ray.fbo);
          blendOn();rayDraw(w,h,warmOnly);gl.disable(gl.BLEND);
        } else if(ray.blend) {                     // Direct3D: one output a program (see RAY_GLSL RT_OUT)
          into(ray.fboT);if(!rayPass(progs[0],tr,ts,w,h)) return fail();tU=performance.now();into(ray.fboT);
          rayDraw(w,h,warmOnly);
          if(!warmOnly) {
            gl.useProgram(progSplit);gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D,ray.temp);gl.uniform1i(progSplit.U('smp'),8);
            blendOn();
            into(ray.fbo0);gl.uniform1i(progSplit.U('part'),0);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
            into(ray.fbo2);gl.uniform1i(progSplit.U('part'),1);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
            gl.disable(gl.BLEND);
          }
          if(warmOnly||ray.count<AUX_N) for(const [k,fbo] of [[1,ray.fbo1],[2,ray.fbo2]]) {
            into(fbo);if(!rayPass(progs[k],tr,ts,w,h)) return fail();into(fbo);
            blendOn();rayDraw(w,h,warmOnly);gl.disable(gl.BLEND);
          }
        } else {
          into(ray.fbo);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,ray.textures[0],0);
          if(!rayPass(progs[0],tr,ts,w,h)) return fail();tU=performance.now();into(ray.fbo);
          rayDraw(w,h,warmOnly);
          if(!warmOnly) {
            const previous=1+(ray.count%2),next=1+((ray.count+1)%2);
            gl.useProgram(progAccum);gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D,ray.textures[0]);
            gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_2D,ray.textures[previous]);
            gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,ray.textures[next],0);
            gl.uniform1i(progAccum.U('fresh'),8);gl.uniform1i(progAccum.U('history'),9);gl.uniform1i(progAccum.U('count'),ray.count);
            gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
            ray.out=ray.textures[next];
          }
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        if(warmOnly) {                             // drawn once (1 x 1): the samples start when the fence says it ran
          rtp.warm(need);rtMark('warming draw submitted',performance.now()-tSub);
          ray.preparing=true;later(30);return false;
        }
        ray.count++;if(ray.blend) ray.dirty=true;
        // (the first samples, and the first after the denoiser's normal / depth inputs stop)
        if(rtT.t0&&!rtT.done&&(ray.count<=3||ray.count===AUX_N+1)) {
          rtMark('sample '+ray.count+' submitted',performance.now()-tSub,{w,h,uniformsMs:Math.round((tU-tSub)*10)/10});rtFence('sample '+ray.count+' on the GPU',tSub);
        }
      }
      ray.preparing=false;
      if(rl.t0||rl.shown) {rl.t0=0;rl.shown=false;if(rl.phase==='loading') rtLoadNote('');}   // (a sample drawn: loaded)
      // the picture shown: the sums resolved (and denoised) - for an export only once, after its last sample
      const last=ray.count>=rayTarget();
      if(ray.blend && ray.dirty && (!ray.exporting||last) && (!software||last||ray.count%8===1)) resolveRay(w,h);
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      if(!ray.out) return false;
      gl.activeTexture(gl.TEXTURE10);gl.bindTexture(gl.TEXTURE_2D,ray.out);
      return true;
    }
    // the sums -> the mean or the denoised mean (FS_RESOLVE, then FS_ATROUS at 1, 2, 4, 8 px), into ray.out
    function resolveRay(w,h) {
      const n=ray.count, auxN=Math.min(n,AUX_N), den=st.graphics.rtDenoise>0;
      gl.bindFramebuffer(gl.FRAMEBUFFER,ray.fboD);gl.viewport(0,0,w,h);gl.disable(gl.BLEND);
      ray.sum.forEach((t,i)=>{gl.activeTexture(gl.TEXTURE8+i);gl.bindTexture(gl.TEXTURE_2D,t);});
      const common=pr=>{gl.useProgram(pr);gl.uniform1i(pr.U('sum0'),8);gl.uniform1i(pr.U('sum1'),9);gl.uniform1i(pr.U('sum2'),10);
        gl.uniform1f(pr.U('count'),n);gl.uniform1f(pr.U('auxN'),Math.max(1,auxN));gl.uniform1f(pr.U('albN'),rtSplit?Math.max(1,auxN):n);};
      const into=t=>{gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);};
      common(progResolve);gl.uniform1i(progResolve.U('den'),den?1:0);into(ray.den[0]);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
      let k=0;
      // 4 levels (1 - 8 px); the luminance stop at 4 standard deviations for the first ~16 samples, 2 from 64 on: tuned on
      // scenes A and C against 4096-sample references (a wider stop or 5 levels blurred the PlaceMolecules copies)
      const T=st.rtDenoiseTune||{}, levels=T.levels||4, sigL=T.sigL||2+2*Math.max(0,Math.min(1,(64-n)/48));
      if(den) for(let i=0;i<levels;i++) {
        common(progAtrous);gl.activeTexture(gl.TEXTURE11);gl.bindTexture(gl.TEXTURE_2D,ray.den[k]);gl.uniform1i(progAtrous.U('cur'),11);
        gl.uniform1i(progAtrous.U('stepPx'),1<<i);gl.uniform1f(progAtrous.U('sigL'),sigL);gl.uniform1i(progAtrous.U('last'),i===levels-1);gl.uniform1f(progAtrous.U('strength'),st.graphics.rtDenoise);
        into(ray.den[1-k]);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);k=1-k;
      }
      into(null);ray.out=ray.den[k];ray.dirty=false;
    }
    Object.assign(view, {rtSplit, sceneTr, postOnly, rayTarget, volNow, rayReason, SOFT_TRACE_NOTE, screenOff, AUX_N,
      dropRay, BL, bloomDrop, bloomPass, raySpecs, rtSupportSpecs, rl, rtLoadNote, rlReset, BG, bgLater, bgQuiet,
      rtLost, rtPrewarm, traceSample});
  }
  Object.assign(VP, {viewTrace});
})();
