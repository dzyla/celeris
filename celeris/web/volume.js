// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer: the map as an 8-bit 3D texture (gallery.volume_payload), its isosurface found by raymarching on the
// GPU (WebGL2) - no surface mesh, so the threshold slider is instant. Lit by the density gradient; optionally coloured
// by a second volume (local resolution); a third (the solvent mask) as a see-through shell. Cut open at a plane
// across the view, or only that plane as a section (grey density, the surface's and the mask's outlines).
// Drag to rotate, shift- or right-drag to move, wheel to zoom, double-click to reset.
//
// Lighting: 'simple' (one key light, fill, specular), 'soft' (ambient occlusion, as UCSF ChimeraX's `lighting soft`: light
// from every direction, grooves and pockets darker, a mild key light) and 'full' (soft plus the key light's shadows,
// like `lighting full`). Both come from one occupancy volume per threshold: the fraction of voxels at or above the
// level in each 2^3 block, computed on the GPU in one pass (a layer at a time) and mip-mapped, so a cone of any width is
// one trilinear lookup at the matching mip level (voxel cone tracing). Ambient occlusion = 7 cones over the hemisphere
// about the normal (one along it, six at 50 degrees); the shadow = one narrow cone toward the key light, which is
// fixed to the camera (upper right, in front; ChimeraX's is fixed to the camera too, upper left), so nothing is
// precomputed per light direction and rotating costs no recompute. The occupancy is remade only after the threshold
// settles (the old one is used meanwhile; on the CPU for software renderers, where that is faster), and also lets the
// ray skip empty space (16-voxel blocks with nothing at the level): every mode is faster than the plain march.
// A second pass draws silhouette edges (where the depth steps, as ChimeraX's `graphics silhouettes`) and swaps the
// background (white or transparent images for papers).
// window.CelerisVolume.create(canvas) -> viewer {load(url or ArrayBuffer), setLevel(v), setColor(on), setMask(on),
// setMaskStyle({level, color, style: 'shell' | 'outline' | 'surface', opacity}) + maskStyle, maskData (the mask's bytes),
// setCut(mode, depth), view(axis), setLighting(mode), setStyle(name), setColors({base, bg}), colors, setOutlines(on),
// snapshot({background, scale}), timing(n), pick(clientX, clientY), setCenter(c, minDist) (turn about a point),
// setSurface('solid' | 'mesh' | 'transparent'), setZone(weights) (the density outside a zone pulled to 0),
// setColorField(data, shape, o) + updateColorField(data, box) (a page's colour volume; a sub-box of it again), dispose(),
// scenePass = fn(w, h) (a page's own scene instead of the surface pass: modelview.js), gl, software,
// loadFrames(url) + setFrame(a, b, t) (a motion's frames crossfaded into the one map: morphview.js), frames};
// CelerisVolume.STYLES: the looks (colour, background, lighting, outlines); CelerisVolume.PALETTES: map / background
// colour pairs a page offers over any style (setColors).
//
// The viewer is one script in eleven files that share window.CelerisVolumeParts while they load (removed at the
// end of this file, the last one). A page lists them in this order (webfiles.VOLUME_JS; tests/test_volume_parts.py):
//   volsettings.js   settings, presets, the motion ladder's rules, looks and palettes (no WebGL)
//   volshaders.js    the interactive renderer's shaders, mesh lines, colour maps, occupancy
//   volpost.js       the screen pass and the bloom
//   voltracelib.js   the path tracer's shared GLSL and the volumetric media
//   voltrace.js      the path tracer's programs: main shader, compile queue, accumulation, denoiser
//   volviewtrace.js  a view's path tracer                      viewTrace(view)
//   volviewocc.js    a view's look, occupancy, pace             viewOcc(view)
//   volviewmesh.js   a view's mesh lines, focus, labels         viewMesh(view)
//   volviewdraw.js   a view's frame (draw) and input            viewDraw(view)
//   volviewapi.js    a view's methods                           viewApi(view)
//   volume.js        create() (the context, programs, textures and state, then the parts above), prewarm, the export
// A file takes what it needs from the earlier ones in its first lines (const {...} = VP) and gives what later ones
// use in its last (Object.assign(VP, {...})). create() does the same with `view`, the one object a view's parts
// share: a part's first line takes the earlier parts' names, its last gives its own; a name of a LATER part, and
// a variable that several parts set, is written view.name where it is used (view.redraw(), view.MOTION).
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {FOV0, GRAPHICS_DEFAULTS, GRAPHICS_RANGES, GRAPHICS_CHOICES, RT_QUALITY, RT_LIGHTS, rtLightSet,
    migrateGraphics, RT_LOOKS, graphicsSettings, volumetricOf, volVariant, SPECK_N, lensOf, RENDER_MODES,
    LIGHT_PRESETS, renderMode, raytraceSupport, MOTION_LEVELS, motionTop, motionNext, motionAdjust, motionStart,
    motionFirst, surfaceAllowed, surfacePref, surfacePicked, rememberSurface, graphicsBudget, LIGHT_GLSL,
    graphicsUniforms, VS, LINE_QUAD_GLSL, MESH_FRONT_GLSL, FS_SURFZ, VS_MLINE, FS_MLINE, meshBoxOf, MESH_MAX_SEGMENTS,
    MESH_MAX_SEGMENTS_LOW, meshBudget, lineLayerDepths, glError, uploadSegments, meshLinesOf, meshStyleFor,
    meshSettle, meshFor, meshKeep, AO_GLSL, CMAPS, cmapIndex, RAMPS, FS, FS_OCC, FS_OMIP, FS_POST, FS_BLOOM_SRC,
    FS_BLOOM_DOWN, FS_BLOOM_UP, BLOOM_MU, BLOOM_OCT, BLOOM_T, BLOOM_K, bloomLevels, RAY_GLSL, VOL_GLSL, FS_RAY_OF,
    FS_RAY_MAP, rtOut, FS_SPLIT, WARM_MAX_MS, RT_LOAD_MAX_MS, rtLoadText, rtPrograms, FS_RESOLVE, FS_ATROUS, STYLES,
    PALETTES, MAPCOLORS, DIFFCOLORS, qaxis, MASK_STYLES, MASK_DEFAULT, LIVE} = VP;
  function create(canvas, opts = {}) {
    const view = {canvas, opts};                  // what this view's parts share (the header: how)
    // high-performance: on a computer with two GPUs (a display card and a fast one) the browser's default may be the
    // slower one - Firefox on Windows drew a 3D view with a GTX 980 beside an RTX 5080
    const gl = canvas.getContext('webgl2', {antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
    if (!gl) throw new Error('this browser has no WebGL2: the 3D view needs it');
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { const log = gl.getShaderInfoLog(s); gl.deleteShader(s); throw new Error(log); }
      return s; };
    const vs = sh(gl.VERTEX_SHADER, VS);
    // A program is issued (compiled and linked without a question) and checked on its own: the link status read waits
    // for the compiler, so reading it right after each link compiled the view's programs one after another on the
    // page's thread (create() took 3.3 s for the five, Chrome / Direct3D 11). issue() asks nothing; check() reads the
    // status once (throws the log; the program and its shaders deleted) and runs before the program's first uniform
    // (U), so a program used early is as checked as before. program() = both, for one made when it is needed.
    const issue = (fsSrc, vsSrc = null, attrib = true) => {
      const pr = gl.createProgram(), shs = [];
      const mk = (type, src) => { const x = gl.createShader(type); gl.shaderSource(x, src); gl.compileShader(x); shs.push(x); return x; };
      gl.attachShader(pr, vsSrc ? mk(gl.VERTEX_SHADER, vsSrc) : vs); gl.attachShader(pr, mk(gl.FRAGMENT_SHADER, fsSrc));
      if (attrib) gl.bindAttribLocation(pr, 0, 'p');
      gl.linkProgram(pr);
      let ok = false;
      pr.check = () => {
        if (ok) return pr;
        if (gl.isContextLost()) return pr;           // (a lost context says nothing about the program: asked again)
        // (the link first - it waits for the compiler once; a shader that did not compile fails it, and is asked too)
        const linked = gl.getProgramParameter(pr, gl.LINK_STATUS), bad = shs.filter(x => !gl.getShaderParameter(x, gl.COMPILE_STATUS));
        if (!linked || bad.length) {
          const log = bad.map(x => gl.getShaderInfoLog(x)).find(Boolean) || gl.getProgramInfoLog(pr);
          gl.deleteProgram(pr); shs.forEach(x => gl.deleteShader(x));
          throw new Error(log);
        }
        ok = true; shs.forEach(x => gl.deleteShader(x));   // (flagged: freed with the program)
        return pr;
      };
      const locs = new Map();
      pr.U = n => { if (!ok) pr.check(); if (!locs.has(n)) locs.set(n, gl.getUniformLocation(pr, n)); return locs.get(n); };
      return pr;
    };
    const program = fs => issue(fs).check();
    // The ray tracers' programs compile without waiting for them (rtPrograms: on a Direct3D driver ~8 - 19 s each). With
    // KHR_parallel_shader_compile the driver compiles on its own threads and ready() polls; without it ready() waits, as
    // program() does. ready(pr, true) always waits (an export) and needs no warming draw.
    const parallel = gl.getExtension('KHR_parallel_shader_compile');
    // The path tracer's start-up timeline (loading the tracer must not freeze the page): ms from the request (setGraphics raytrace on, or the first traced frame) for each step - a program's compile +
    // link calls (issue), its wait (ready: polls of COMPLETION_STATUS, the LINK_STATUS read), the targets, a page scene's
    // bind (BVH), each early sample's submission and its GPU time (a fence). Kept always (a few marks per start:
    // viewer.raytrace.timeline); logged to the console with window.celerisDebugRT = true or ?rtdebug=1
    const rtT = {t0: 0, marks: [], fences: [], done: false, poll: 0};
    const rtDebug = () => { try { return !!(window.celerisDebugRT || /[?&]rtdebug=1\b/.test(location.search)); } catch (e) { return false; } };
    function rtMark(step, ms, extra) {
      if (!rtT.t0 || rtT.done) return;
      const m = Object.assign({step, at: Math.round((performance.now() - rtT.t0) * 10) / 10}, ms == null ? {} : {ms: Math.round(ms * 10) / 10}, extra || {});
      rtT.marks.push(m);
      if (rtDebug()) console.log('[rt] ' + step + ' at ' + m.at + ' ms' + (ms == null ? '' : ' (' + m.ms + ' ms)') + (extra ? ' ' + JSON.stringify(extra) : ''));
    }
    function rtStart(why) {
      for (const x of rtT.fences.splice(0)) gl.deleteSync(x.f);
      rtT.t0 = performance.now(); rtT.marks = []; rtT.done = false; rtT.shown = false; rtT.finishing = false;
      rtMark('request', null, {why, renderer, parallel: !!parallel, software, split: view.rtSplit, prewarmed: st.rtPrewarmed || false});
    }
    function rtShown() { if (rtT.t0 && !rtT.done && !rtT.shown) { rtT.shown = true; rtMark('first traced picture shown'); } }
    function rtFinish() {                             // (after the first AUX_N + 1 samples, or all of a shorter run)
      if (!rtT.t0 || rtT.done || rtT.finishing) return;
      rtMark('timeline ends', null, {samples: ray.count});
      if (rtDebug()) { try { console.table(rtT.marks); } catch (e) { /* no console.table */ } }
      if (!rtT.fences.length) rtT.done = true; else rtT.finishing = true;
    }
    // a sample's GPU time: a fence after its draws, polled every 4 ms (its time from the submission to the signal)
    function rtFence(step, t) {
      if (!rtT.t0 || rtT.done || typeof gl.fenceSync !== 'function') return;
      const f = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); if (!f) return;
      gl.flush(); rtT.fences.push({f, step, t});
      if (!rtT.poll) rtT.poll = setTimeout(rtPoll, 4);
    }
    function rtPoll() {
      rtT.poll = 0;
      // (RT off, a lost context or no timeline any more - its fences go; one that failed - WAIT_FAILED - or waited
      // over WARM_MAX_MS is dropped with a mark: before, a failed fence stayed first and a 4 ms timer spun for ever)
      if (st.dead || st.lost || !rtT.t0 || st.graphics.raytrace !== 'progressive') { for (const x of rtT.fences.splice(0)) gl.deleteSync(x.f); rtT.finishing = false; return; }
      if (view.bgQuiet()) { rtT.poll = setTimeout(rtPoll, 50); return; }
      while (rtT.fences.length) {
        const x = rtT.fences[0], r = gl.clientWaitSync(x.f, x.polled ? 0 : gl.SYNC_FLUSH_COMMANDS_BIT, 0), age = performance.now() - x.t; x.polled = true;
        const ok = r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED, failed = r === gl.WAIT_FAILED;
        if (!ok && !failed && age < WARM_MAX_MS) break;
        rtT.fences.shift(); gl.deleteSync(x.f);
        const was = rtT.done; rtT.done = false; rtMark(x.step + (ok ? '' : failed ? ' (fence failed)' : ' (no signal)'), age); rtT.done = was;
      }
      if (rtT.fences.length) rtT.poll = setTimeout(rtPoll, 4);
      else if (rtT.finishing) { rtT.finishing = false; rtT.done = true; if (rtDebug()) console.log('[rt] timeline', JSON.stringify(rtT.marks)); }
    }
    // the tracer's compiles as without the extension (Firefox's path) when opts.rtParallel or window.celerisRTParallel is
    // false (tests, measurements)
    const parallelRT = opts.rtParallel === false || (typeof window !== 'undefined' && window.celerisRTParallel === false) ? null : parallel;
    const rtp = rtPrograms(gl, vs, {parallel: parallelRT, mark: (...a) => rtMark(...a)});
    // the context's texture / renderbuffer size limit, read once (each frame's read was a round trip in Firefox: while
    // the tracer compiled there, it waited for the compile - bgReady)
    const texMax = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), gl.getParameter(gl.MAX_RENDERBUFFER_SIZE));
    const programLater = (fs, name) => rtp.get(fs, name);
    const ready = (pr, wait) => rtp.state(pr, wait) === 'ready';
    // the view's five programs, all issued before any is asked about: the driver compiles them together on its own
    // threads while the map is fetched, and a load waits for them without holding the page (viewPrograms: polls of
    // COMPLETION_STATUS where the browser has KHR_parallel_shader_compile; elsewhere the status reads, as before)
    const prog = issue(FS), progOcc = issue(FS_OCC), progOmip = issue(FS_OMIP), progPost = issue(FS_POST);
    view.progMix = null;                          // FS_MIX, made with the first frames
    // the mesh's lines (VS_MLINE): a corner quad, the segments per instance, a layer (colour + depth) of their own
    const progLine = issue(FS_MLINE, VS_MLINE, false);
    const firstPrograms = [prog, progOcc, progOmip, progPost, progLine];
    // disposed, or the context lost (a GPU reset; the view says so and asks for a reload: volviewdraw onLost)
    view.gone = () => { try { return !!(st.dead || st.lost || gl.isContextLost()); } catch (e) { return true; } };
    // (programs that have not reported complete within PROGRAMS_WAIT_MS - opts.programsWaitMs - end the load with an
    // error its caller says - the map page: over the view; the next load waits again. No status is read before they report complete: such a read holds
    // the page until the compiler is done. These programs took 3.3 s together on Chrome / Direct3D 11, the far larger
    // tracer's link 19 s on WARP; without a bound a status that never comes - a driver whose COMPLETION_STATUS stays
    // false - kept the load, and the view, pending for ever. 60 s, as the tracer's give-up RT_LOAD_MAX_MS)
    const PROGRAMS_WAIT_MS = opts.programsWaitMs > 0 ? +opts.programsWaitMs : 60000;
    let firstWait = null;
    view.viewPrograms = () => {
      if (!firstWait) firstWait = new Promise((resolve, reject) => {
        const done = () => { try { if (!view.gone()) firstPrograms.forEach(p => p.check()); resolve(); } catch (e) { reject(e); } };
        if (!parallel) return done();
        // (a view disposed or a context lost meanwhile - a GPU reset - ends the wait: a lost context never reports a
        // program complete, and the load stayed pending for ever; the loaders then make nothing: view.gone. A link
        // status is read only once the program reports complete - read earlier it holds the page until the compiler
        // is done, however long that is - so a slow compiler is asked again, less and less often, up to the bound)
        const t0 = performance.now();
        let every = 16;
        const poll = () => {
          let all = true;
          try { all = view.gone() || firstPrograms.every(p => gl.getProgramParameter(p, parallel.COMPLETION_STATUS_KHR)); } catch (e) { /* asked below */ }
          if (all) return done();
          if (performance.now() - t0 > PROGRAMS_WAIT_MS) {
            firstWait = null;
            return reject(new Error(`The 3D view did not load within ${Math.round(PROGRAMS_WAIT_MS / 1000)} s on this computer; open the map again to try again.`));
          }
          setTimeout(poll, every); every = Math.min(250, every * 1.25);
        };
        poll();
      });
      return firstWait;
    };
    const MLN = {vao: gl.createVertexArray(), seg: gl.createBuffer(), corner: gl.createBuffer(), n: 0, key: '', ms: 0, tex: null, depth: null, fbo: gl.createFramebuffer(), w: 0, h: 0};
    gl.bindVertexArray(MLN.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, MLN.corner); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, MLN.seg);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 0); gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 24, 12); gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const tex = (unit, data, shape) => {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, t);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, shape[2], shape[1], shape[0], 0, gl.RED, gl.UNSIGNED_BYTE, data);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      return t;
    };
    const texRGBA = (unit, data, shape) => {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, shape[2], shape[1], shape[0], 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      return t;
    };
    const dummyR = tex(7, new Uint8Array(1), [1, 1, 1]), dummyRGBA = texRGBA(7, new Uint8Array(4), [1, 1, 1]);
    const dummy2 = gl.createTexture();           // a 2D sampler's stand-in (the path tracer's scene inputs without a scene)
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, dummy2);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    const bindAll = () => {                     // every sampler unit holds a texture (a 1-voxel one when unused)
      [[0, st.texV, dummyR], [1, st.texC, dummyR], [2, st.texM, dummyR], [5, st.mv[0], dummyRGBA], [6, st.mv[1], dummyRGBA]]
        .forEach(([u, t, d]) => { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_3D, t || d); });
    };
    // software renderers (SwiftShader, llvmpipe) make the occupancy faster on the CPU; GPUs in a pass of their own
    // (Windows' own software renderer, which a browser falls back to after its GPU process failed, is "Microsoft Basic
    // Render Driver" / WARP: ray tracing on it takes seconds per sample and its compilation tens of seconds). RENDERER
    // names the GPU in Firefox (its WEBGL_debug_renderer_info is deprecated); Chromium's is generic, then the extension
    const renderer = (() => {
      const r = String(gl.getParameter(gl.RENDERER) || '');
      if (r && !/^(webkit webgl|mozilla|generic)/i.test(r)) return r;
      const ri = /firefox/i.test(navigator.userAgent) ? null : gl.getExtension('WEBGL_debug_renderer_info');
      return ri ? String(gl.getParameter(ri.UNMASKED_RENDERER_WEBGL)) : r;
    })();
    const software = /swiftshader|llvmpipe|softpipe|software|basic render|warp/i.test(renderer);
    if (!create.told) { create.told = true; console.info('3D view: drawn by ' + renderer + (software ? ' (a software renderer: no GPU)' : '')
      + (gl.getExtension('KHR_parallel_shader_compile') ? '' : '; shaders compile while the page waits')); }
    // While turning: 'sharp' never draws fewer pixels - slow frames get lighter shading only, and stay slow; 'auto' (the
    // default) also steps to 0.75 and half of the pixels when frames stay slow; 'coarse' always half. 'auto' is
    // the default: with 'sharp', Exemplar was unusable beside GPU jobs, and on an idle GPU frames stay at level 0, so the
    // picture is the still one.
    const MOTION_MODES = ['sharp', 'auto', 'coarse'];
    view.MOTION = 'auto';
    // checkSkip's verdict on this graphics driver, kept in the browser ('gpu': its occupancy is right; 'cpu': it hid the
    // map, made on the CPU instead): a view after the first starts on that path and skips the check - three full frames
    // read back and, on a driver like ANGLE on a GTX 980, a CPU occupancy after a wasted GPU one, before its first move
    const OCC_KEY = 'celeris-v3-occ1:' + renderer;
    let occVerdict = null;
    try { occVerdict = localStorage.getItem(OCC_KEY); } catch (e) { /* no storage */ }
    if (!['gpu', 'cpu'].includes(occVerdict) || opts.occupancy) occVerdict = null;
    try { const m = localStorage.getItem('celeris-v3-motion'); if (MOTION_MODES.includes(m)) view.MOTION = m; } catch (e) { /* no storage */ }
    const st = {q: qaxis([1, 0, 0], -0.35), dist: 1.9, iso: 0.5, useCol: false, crange: [0, 1], cmap: 0, head: null, texV: null, texC: null,
                texM: null, useMask: false, maskStyle: Object.assign({}, MASK_DEFAULT), maskData: null, pan: [0, 0], cut: 0, depth: 0, raf: 0, ctr: [0, 0, 0], mesh: 0, salpha: 1, minDist: 0.6, surfaceMode: 'solid',
                // occupancy (ambient occlusion, shadows, empty-space skipping): its texture, block factor, shape, level
                texO: null, texOt: [], oKeyT: [], of: 2, oshape: null, oIso: -1, oTimer: 0, oPath: opts.occupancy || occVerdict || (software ? 'cpu' : 'gpu'), oMs: 0,
                oCpuMips: occVerdict === 'cpu', skipChecked: !!occVerdict,
                // motion (MOTION_LEVELS): the level now, the next drag's first, this drag's frame intervals, when its last
                // frame started, their median; coarse = shading lightened (level > 0)
                coarse: false, mLevel: 0, mStart: view.MOTION === 'coarse' ? 3 : software ? motionTop(view.MOTION) : 0, mDrag: false, mIv: [], mLast: 0, mMs: 0,
                motionLevel: 0, forceCoarse: false, traceScene: null,
                light: 'simple', outline: false, dbg: 0, style: 'default', look: null, mv: [], multi: null, oKey: '',
                graphics: graphicsSettings(), graphicsFns: [],
                fbo: gl.createFramebuffer(), scene: null, sw: 0, shh: 0, fboOcc: gl.createFramebuffer(), frameFns: [],
                rev: 0, drawnRev: -1, stillMs: 0, stillLate: 0, lastMs: 0, mLat: [], mFull: [], busy: false, act: false, rtPause: 0};   // redraws asked for / the one the scene target shows (draw: a settle frame keeps it)
    const surfCtx = opts.surfaceContext === 'model' ? 'model' : 'map';
    {                                                // the opening style (surfacePref: the page kind's own default unless the user chose)
      const sp = surfacePref(surfCtx);
      st.surfaceMode = sp.mode; st.mesh = sp.mode === 'mesh' ? 1 : 0;
      st.salpha = sp.mode === 'transparent' ? 1 - (sp.transparency || 0.65) : 1;
    }
    // what the view draws the map as now (a page scene - modelview.js - sets its own): a lost context while it was
    // solid / transparent is remembered (surfacePref) and the page comes back in the mesh
    st.surfaceNow = () => st.surfaceMode;
    // a low-end GPU: an integrated one by its name (lowEndHw, for good) or still frames that took over 200 ms
    // (lowEndSlow: measured, so it includes queue delay behind other GPU work - it ends after 3 bounded still frames under
    // 25 ms). Then the ray march is drawn in strips, each flushed on its own, so no single submission runs long enough for
    // the GPU's watchdog (a TDR: the context is lost) - always; and, in interactive frames (st.lowEnd, set per frame: not
    // in a snapshot, still(), saved image, video frame or export, which keep the full march and shading), it is bounded:
    // half the steps, lighter shading, no supersampling, at most the CSS pixels
    st.lowEndHw = /intel|iris|uhd graphics|hd graphics|integrated/i.test(renderer) && !software;
    st.lowEndSlow = false; st.lowEnd = st.lowEndHw; st.strips = st.lowEndHw;
    const ray = {floatTargets:!!gl.getExtension('EXT_color_buffer_float'), count:0, out:null, dirty:false, sum:null, den:null, fboD:null, key:'', textures:[], fbo:null, width:0, height:0, error:'', exporting:false, epoch:0, target:0};
    ray.blend=ray.floatTargets&&!!gl.getExtension('EXT_float_blend')&&!opts.noFloatBlend;   // (sums by blending: the denoiser's inputs)
    Object.assign(view, {gl, program, issue, rtT, rtMark, rtStart, rtShown, rtFinish, rtFence, parallelRT, rtp, texMax,
      programLater, prog, progOcc, progOmip, progPost, progLine, MLN, buf, tex, texRGBA, dummyR, dummyRGBA, dummy2,
      bindAll, renderer, software, MOTION_MODES, OCC_KEY, st, surfCtx, ray});
    VP.viewTrace(view); VP.viewOcc(view); VP.viewMesh(view); VP.viewDraw(view); VP.viewApi(view);
    const {api} = view;
    if (typeof WeakRef === 'function' && !opts.warmup) LIVE.add(new WeakRef(api));   // (CelerisVolume.viewers(): the console snippet that reports the tracer's start)
    return api;
  }
  // the colour maps of a colour volume (rdylbu, turbo, ramp: uniforms crange, cmap), for a page scene's own shader
  const RAMP_GLSL = FS.slice(FS.indexOf('  vec3 rdylbu(float t)'), FS.indexOf('  float d(vec3 q)'));
  // Warm-up: the browser's GPU process keeps the programs it compiled for the rest of its session, for every page and
  // context (Chrome, Direct3D 11, RTX 5080, measured: the first 3D view of a session waited 3.3 s in create() for its
  // programs and the first switch to ray tracing 10.3 s - the map tracer's colour program 9-10 s; the same after a
  // reload 32 ms and 0.3 s). prewarm() compiles them while the page is idle, so the first view and the first switch find
  // them made: the view's programs issued without a status read (KHR_parallel_shader_compile, polled - the page never
  // waits) with the model view's where the page has it, then the ray tracers' (warmPlan: the map's, the model view's
  // scene tracer's, a placement scene's) as a hidden view on this GPU makes them (raySources), compiled and polled,
  // nothing drawn. Model page (Exemplar, same GPU): first view 6.1 s -> 0.72 s, first ray-traced picture 18.6 s ->
  // 0.65 s (the scene tracer's colour program 18 s). The tracers were warmed only for a browser that had used ray
  // tracing (localStorage celeris-v3-rt-used), so a new profile, a private window or cleared site data paid the whole
  // compile at the first switch; now every browser warms them, at low priority: one tracer at a time (the driver's
  // threads are not all taken), each started in an idle period, none started while the page is hidden, everything
  // dropped when the page is left. Nothing on a software renderer or without parallel compiling (Firefox: a status
  // read waits for the compile); o.force (tests, measurements) warms on a software renderer too. Once per page;
  // resolves {why, ms, programs (issued), tracers (warmPlan's entries done)}.
  let warming = null;
  const busyViews = () => { let n = 0; for (const r of LIVE) if (r.deref()) n++; return n >= 8; };
  // the tracer variants (volVariant: 1 media, 2 media + specks) of the graphics this browser remembers (v3tools.js
  // keeps a page kind's under celeris-v3-...graphics): a remembered look with a cloud, haze or specks traces with that
  // program, not the plain one
  function rememberedVariants(store) {
    const out = new Set();
    try {
      for (let i = 0; i < store.length; i++) {
        const k = store.key(i);
        if (!/^celeris-v3-.*graphics$/.test(k || '')) continue;
        try { const v = volVariant(volumetricOf(graphicsSettings(migrateGraphics(JSON.parse(store.getItem(k)))))); if (v) out.add(v); }
        catch (e) { /* not graphics */ }
      }
    } catch (e) { /* no storage */ }
    return [...out].sort();
  }
  // which tracers the warm-up compiles, in order: [{scene: 'map' | 'model' | 'place', vol}] - per scene the remembered
  // variants first (what a first switch on this browser needs), then the plain one
  function warmPlan({variants = [], model = false, place = false} = {}) {
    const vols = [...new Set(variants.filter(v => v === 1 || v === 2))].concat(0), out = [];
    for (const vol of vols) out.push({scene: 'map', vol});
    if (model) for (const vol of vols) out.push({scene: 'model', vol});
    if (place) out.push({scene: 'place', vol: 0});
    return out;
  }
  function prewarm(o = {}) {
    if (warming) return warming;
    warming = new Promise(resolve => {
      const t0 = performance.now(), count = {programs: 0, tracers: 0};
      let left = false, gone = () => {};
      const res = why => { try { window.removeEventListener('pagehide', onLeave); } catch (e) { /* no window events */ } resolve(Object.assign({why, ms: Math.round(performance.now() - t0)}, count)); };
      const onLeave = () => { left = true; gone(); };
      const hidden = () => { try { return !!document.hidden; } catch (e) { return false; } };
      const idle = fn => typeof requestIdleCallback === 'function' ? requestIdleCallback(fn, {timeout: 3000}) : setTimeout(fn, 200);
      // (a hidden page compiles nothing: the whole warm-up starts when the page is first shown - the caller's idle
      // callback runs in a background tab too, by its timeout)
      if (hidden()) {
        const shown = () => { if (hidden()) return; document.removeEventListener('visibilitychange', shown); warming = null; prewarm(o).then(resolve); };
        try { document.addEventListener('visibilitychange', shown); } catch (e) { return res('page hidden'); }
        return;
      }
      let cv0 = null, gl = null;
      try {
        cv0 = document.createElement('canvas'); cv0.width = cv0.height = 1; cv0.className = 'v3-warmup';   // (outside the document)
        gl = cv0.getContext('webgl2', {antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
      } catch (e) { return res('no WebGL2'); }
      if (!gl) return res('no WebGL2');
      const par = gl.getExtension('KHR_parallel_shader_compile'), dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const rend = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : '';
      const lose = g => { try { const x = g && g.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); } catch (e) { /* gone */ } };
      if (!par || (!o.force && /swiftshader|llvmpipe|software|basic render/i.test(rend))) { lose(gl); return res(!par ? 'no parallel compiling' : 'software renderer'); }
      // (many views open: no context more - a browser holds ~16 and takes the oldest page's away past that)
      if (busyViews()) { lose(gl); return res('views open'); }
      const progs = [];
      const sh = (t, src) => { const x = gl.createShader(t); gl.shaderSource(x, src); gl.compileShader(x); return x; };
      try {
        const vs = sh(gl.VERTEX_SHADER, VS);
        for (const fs of [FS, FS_OCC, FS_OMIP, FS_POST]) {
          const pr = gl.createProgram(); gl.attachShader(pr, vs); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
          gl.bindAttribLocation(pr, 0, 'p'); gl.linkProgram(pr); progs.push(pr);
        }
        { const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS_MLINE)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS_MLINE)); gl.linkProgram(pr); progs.push(pr); }
      } catch (e) { lose(gl); return res('failed: ' + e.message); }
      // the model view's (modelview.js warmSources: sticks, ribbon, composite, ...), where the page has it
      const MV = window.CelerisModelView, PS = window.CelerisPlaceScene;
      try {
        if (MV && MV.warmSources) for (const [v, fs] of MV.warmSources(gl)) {
          const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, v)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
          gl.bindAttribLocation(pr, 0, 'p'); gl.linkProgram(pr); progs.push(pr);
        }
      } catch (e) { /* the model view compiles its own */ }
      count.programs = progs.length;
      const tracer = o.tracer == null ? true : !!o.tracer;
      const limit = o.limitMs || 90000;
      let until = performance.now() + limit;
      gone = () => { lose(gl); res('page left'); };
      try { window.addEventListener('pagehide', onLeave); } catch (e) { /* no window events */ }
      const poll = () => {
        if (left) return;
        if (performance.now() > until) { lose(gl); return res('too slow'); }
        if (!progs.every(p => gl.getProgramParameter(p, par.COMPLETION_STATUS_KHR))) return setTimeout(poll, 100);
        lose(gl);
        if (!tracer) return res('view');
        traceOnce();
      };
      // the ray tracers' programs (warmPlan) as a real view on this GPU makes them (raySources: its float targets and
      // split decide the variants), compiled in a hidden view's context and polled - nothing drawn. One tracer at a
      // time, the next when the last is compiled, the page is shown and idle
      function traceOnce() {
        let cv = null, v = null, g2 = null;
        // (create() failing after its context was made: the canvas still holds it - released through the canvas)
        const done = why => { gone = () => {}; try { if (v) v.dispose(); } catch (e) { /* gone */ } lose(g2 || (cv && cv.getContext('webgl2'))); res(why); };
        if (busyViews()) return res('view (views open)');
        try {
          cv = document.createElement('canvas'); cv.width = cv.height = 16; cv.className = 'v3-warmup';
          v = create(cv, {bg: '#000000', warmup: true, quiet: true, rtPrewarm: false});
          g2 = v.gl;
          const p2 = g2 && g2.getExtension('KHR_parallel_shader_compile');
          if (!g2 || !p2) return done('no parallel compiling');
          gone = () => done('page left');
          let variants = [];
          try { variants = rememberedVariants(localStorage); } catch (e) { /* no storage */ }
          const plan = warmPlan({variants, model: !!(MV && MV.traceSource), place: !!(PS && PS.traceSource)});
          const vsh = g2.createShader(g2.VERTEX_SHADER); g2.shaderSource(vsh, VS); g2.compileShader(vsh);
          const seen = new Set();
          let k = 0, ps = [];
          const issue = () => {
            if (left) return;
            // (hidden since it was scheduled - the idle callback ran by its timeout: back to the wait)
            if (hidden()) { until = performance.now() + limit; setTimeout(wait, 1000); return; }
            const e = plan[k++];
            const source = e.scene === 'model' ? (q => MV.traceSource(q)) : e.scene === 'place' ? (() => PS.traceSource()) : null;
            ps = [];
            for (const sp of v.raySources(source, e.vol)) {
              if (seen.has(sp.src)) continue;        // (the running mean, the denoiser's: every tracer's)
              seen.add(sp.src);
              const f = g2.createShader(g2.FRAGMENT_SHADER); g2.shaderSource(f, sp.src); g2.compileShader(f);
              const pr = g2.createProgram(); g2.attachShader(pr, vsh); g2.attachShader(pr, f); g2.bindAttribLocation(pr, 0, 'p'); g2.linkProgram(pr);
              ps.push(pr); count.programs++;
            }
            until = performance.now() + limit;
            setTimeout(wait, 150);
          };
          const wait = () => {
            if (left) return;
            try {
              if (performance.now() > until) return done('too slow');
              if (!ps.every(p => g2.getProgramParameter(p, p2.COMPLETION_STATUS_KHR))) return setTimeout(wait, 150);
              if (k) count.tracers = k;
              if (k >= plan.length) return done('view and ray tracer' + (MV && MV.traceSource ? ' (map and model)' : ''));
              if (hidden()) { until = performance.now() + limit; return setTimeout(wait, 1000); }   // (a hidden page starts nothing)
              idle(() => { try { issue(); } catch (e) { done('failed: ' + e.message); } });
            } catch (e) { done('failed: ' + e.message); }
          };
          wait();
        } catch (e) { done('failed: ' + e.message); }
      }
      setTimeout(poll, 100);
    });
    return warming;
  }
  window.CelerisVolume = {create, prewarm, warmPlan, rememberedVariants, viewers: () => [...LIVE].map(r => r.deref()).filter(Boolean), RAMP_GLSL, RAMPS, CMAPS, cmapIndex, lineLayerDepths, MESH_FRONT_GLSL, FS_SURFZ, meshLinesOf, meshSettle, meshBoxOf, uploadSegments, glError, MESH_MAX_SEGMENTS, MASK_DEFAULT, MASK_STYLES, meshMaxSegments: MESH_MAX_SEGMENTS,
    MESH_MAX_SEGMENTS_LOW, meshMaxSegmentsLowEnd: MESH_MAX_SEGMENTS_LOW, meshBudget, meshKeep, meshFor, meshStyleFor, LINE_QUAD_GLSL, VS_MLINE, FS_MLINE, STYLES, PALETTES, MAPCOLORS, DIFFCOLORS, AO_GLSL, LIGHT_GLSL, VS, RAY_GLSL,
    graphicsSettings, graphicsBudget, raytraceSupport, renderMode, bloomLevels, BLOOM: {src: FS_BLOOM_SRC, down: FS_BLOOM_DOWN, up: FS_BLOOM_UP, T: BLOOM_T, K: BLOOM_K, MU: BLOOM_MU, OCT: BLOOM_OCT}, VOL_GLSL, volumetricOf, volVariant, SPECK_N, FS_RAY_OF, RENDER_MODES, graphicsUniforms,
    MOTION_LEVELS, motionNext, motionAdjust, motionStart, motionFirst, surfacePref, rememberSurface, surfacePicked, surfaceAllowed, rtLightSet, migrateGraphics, RT_SHADERS: {resolve: FS_RESOLVE, atrous: FS_ATROUS, split: FS_SPLIT, mapRay: FS_RAY_MAP}, rtPrograms, rtOut, rtLoadText, RT_LOAD_MAX_MS, RT_QUALITY, RT_LIGHTS, RT_LOOKS, LIGHT_PRESETS, GRAPHICS_DEFAULTS, GRAPHICS_RANGES, GRAPHICS_CHOICES, lensOf, FOV0};
  Object.assign(VP, {create});
  delete window.CelerisVolumeParts;                // (the parts hold what they took: nothing reads it after loading)
})();
