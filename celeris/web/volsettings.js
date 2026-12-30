// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 1 of volume.js (the list of parts and the viewer's description are there): the settings.
// Graphics settings (defaults, ranges, choices, the path tracer's presets and lights), the render modes, the motion
// ladder's rules, the map's opening style and its memory, the per-frame budget; then the looks (STYLES), palettes and
// map colours, the quaternion helpers and the mask's style. No WebGL here: all of it runs without a context.
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts = {};        // what the files of the 3D map viewer share (volume.js: the list)
  // several maps at once (a comparison): up to 8, as the channels of two RGBA textures (mv0: maps 1-4, mv1: 5-8),
  // each with its own level (0..1 of the common range) and shown or not. The surface is where any shown map is above
  // its level (fieldv > 0.5); morph: one density crossfaded between maps A and B (one-hot weights wa / wb) at mt;
  // difference: channel 1 = A (drawn as a see-through shell), 2 = A - B, 3 = B - A as surfaces; linear (a latent
  // model, web/latent.js): one map made of the channels, sum_c lw_c x channel_c + lc (0.5 = the level), coloured plain
  // or by the change from channel 1 (dw: the same sum without channel 1)
  // closest zoom (camera distance, box units): 0.01 shows ~1 % of the box's height - a few A on a big map, the camera inside it
  const MIN_DIST = 0.01;
  // One bounded configuration for both renderers. Defaults preserve the original fast path.
  // Path tracing: rtSamples any count 1 - 16384; rtQuality a preset
  // (RT_QUALITY: samples, bounces, denoiser); rtLights studio (key + fill + rim, a neutral dome) / soft / sun / classic
  // (the one key light and sky before); rtTone filmic (hue-kept shoulder: a lit colour shows as itself) / exponential (before);
  // rtDenoise 0..1 (the edge-aware filter's share); rtAoRadius A (0: unlimited) and rtAoStrength; rtQmc (Sobol numbers);
  // matte by default (rtReflectivity 0: pure Lambert; before 0.55 / 0.04, "shiny"). fov (degrees) / projection: the
  // camera of both renderers (orthographic = a 1 degree lens from far away; the framing at the centre is kept).
  // settings only the screen pass (or the sample count) reads: changing one keeps the traced samples
  const POST_ONLY = ['rtSamples', 'rtQuality', 'rtDenoise', 'rtTone', 'exposure', 'contrast', 'saturation', 'outlineWidth', 'outlineSensitivity', 'outlineColor', 'outlineTint', 'blur', 'quality', 'bloom', 'bgGradient'];
  const TONES = {exponential: 0, filmic: 1, agx: 2, neutral: 3};    // rtTone -> the screen pass's toneMode
  const FOV0 = 2 * Math.atan(1 / 1.8) * 180 / Math.PI;      // 58.1 deg: the focal length 1.8 every page drew with
  const GRAPHICS_DEFAULTS = Object.freeze({quality: 'fast', ao: 1, radius: 1, shadow: 1, softness: 1,
    azimuth: 35, elevation: 38, ambient: 1, key: 1, specular: 1, outlineWidth: 1.5,
    outlineSensitivity: 0.012, outlineColor: '#000000', outlineTint: 0, dof: 0, focus: 0, focusRange: 0.2, focusA: 0, focusRangeA: 10, blur: 0, fog: 0, fogStart: -0.5, exposure: 0, contrast: 1, saturation: 1,
    fov: +FOV0.toFixed(2), projection: 'perspective',
    raytrace: 'off', rtSamples: 32, rtBounces: 1, rtRoughness: 0.8, rtReflectivity: 0, rtLightSize: 0.12, rtEnvironment: 1,
    rtQuality: 'custom', rtLights: 'studio', rtTone: 'filmic', rtDenoise: 1, rtAoRadius: 0, rtAoStrength: 1, rtQmc: true,
    rtFill: 1, rtRim: 1,     // rtFill / rtRim: the rig's fill and rim (back) lights x this (lighting presets, LIGHT_PRESETS)
    // effects (the Studio's lights): the environment's gradient (RT_ENVS) and strength, a floor or a shadow
    // catcher below the scene (rtFloorY: scene radii below the centre, camera-fixed), a glow about
    // highlights (bloom, the screen pass) and a background gradient (bgGradient: the colour at the bottom, '' none)
    rtEnv: 'dome', rtEnvStrength: 1, rtFloor: 'off', rtFloorY: -1, bloom: 0, bgGradient: '',
    meshLayers: 'all',
    // volumetric media (the path tracer only, VOL_GLSL): the map's density as a scattering
    // cloud (rtCloud 'surface': about the contour surface, 'alone': the cloud without it) - extinction = density x
    // clamp((v - lo) / (hi - lo)), lo / hi as fractions of the contour level above the map's zero, rtCloudDensity the
    // optical depth of 10 A at the top of the range, colour '' the map's own (or its colouring), rtCloudG the Henyey-
    // Greenstein anisotropy; a haze about the scene lit by the lights (rtHaze: light shafts where the scene shadows it),
    // rtHazeDensity its optical depth across the particle. Off by default: every scene before draws as it did
    rtCloud: 'off', rtCloudDensity: 1, rtCloudLo: 0.4, rtCloudHi: 1, rtCloudColor: '', rtCloudG: 0,
    rtHaze: 'off', rtHazeDensity: 0.4, rtHazeColor: '#ffffff', rtHazeG: 0.4,
    // specks (small light particles that emit or reflect light; the path tracer only, VOL_GLSL
    // SPECKS): tiny spheres floating about the scene, fixed to the camera - rtSpeckAmount x
    // SPECK_N of them in the region (rtSpeckSpread: the haze's slab and sideways fade, or a shell about the centre),
    // rtSpeckSize their mean diameter (a soft glow at half its peak, speckAlpha) in CSS pixels of the view (rtSpeckUnit
    // 'A': in A), rtSpeckGlow the share that glow (the others reflect the lights), rtSpeckBright the glow's strength (and the reflecting ones' albedo up to 1), rtSpeckColor
    // '' the light's (glowing: the haze's colour, reflecting: white), rtSpeckSeed their arrangement. Off by default
    rtSpecks: 'off', rtSpeckAmount: 0.5, rtSpeckSize: 2, rtSpeckUnit: 'px', rtSpeckGlow: 0.5, rtSpeckBright: 1,
    rtSpeckColor: '', rtSpeckSpread: 'haze', rtSpeckSeed: 1,
    // rtSpeckLight: the light the glowing specks cast on the scene, x their own glow (1: as much as specks that bright
    // would cast - little, they are small; 20 by default, so it shows (10 barely lit the molecule); 0 none - a Studio
    // scene of viewspec version < 14 says 0, its earlier look)
    rtSpeckLight: 20});
  const GRAPHICS_RANGES = {ao: [0, 2], radius: [0.25, 3], shadow: [0, 1], softness: [0.25, 3],
    azimuth: [-180, 180], elevation: [5, 85], ambient: [0.25, 2], key: [0, 2], specular: [0, 2],
    outlineWidth: [0.5, 4], outlineSensitivity: [0.002, 0.05], outlineTint: [0, 1], dof: [0, 1], focus: [-1, 1], focusRange: [0.02, 1], focusA: [-1000, 1000], focusRangeA: [0, 200], blur: [0, 12], fog: [0, 1], fogStart: [-1, 1], exposure: [-2, 2], contrast: [0.5, 2], saturation: [0, 2], rtRoughness: [0.04, 1], rtReflectivity: [0, 1], rtLightSize: [0, 0.5], rtEnvironment: [0, 2],
    fov: [5, 100], rtDenoise: [0, 1], rtAoRadius: [0, 500], rtAoStrength: [0, 1], rtFill: [0, 4], rtRim: [0, 4],
    rtEnvStrength: [0, 4], rtFloorY: [-3, 0], bloom: [0, 1],
    rtCloudDensity: [0, 10], rtCloudLo: [0, 2], rtCloudHi: [0.05, 4], rtCloudG: [-0.9, 0.9], rtHazeDensity: [0, 4], rtHazeG: [-0.9, 0.9],
    rtSpeckAmount: [0, 4], rtSpeckSize: [0.1, 40], rtSpeckGlow: [0, 1], rtSpeckBright: [0, 20], rtSpeckLight: [0, 50]};
  const GRAPHICS_CHOICES = {quality: ['auto', 'fast', 'high', 'ultra'], raytrace: ['off', 'progressive'], rtBounces: [1, 2],
    projection: ['perspective', 'orthographic'], rtQuality: ['custom', 'preview', 'figure', 'poster'],
    rtLights: ['studio', 'soft', 'sun', 'key_dome'], rtTone: ['filmic', 'exponential', 'agx', 'neutral'],
    rtEnv: ['dome', 'studio', 'sunset', 'cool', 'overcast', 'dark'], rtFloor: ['off', 'catcher', 'floor'],
    meshLayers: ['all', 'front'], rtCloud: ['off', 'surface', 'alone'], rtHaze: ['off', 'on'],
    rtSpecks: ['off', 'on'], rtSpeckUnit: ['A', 'px'], rtSpeckSpread: ['haze', 'shell']};
  // renamed choices (viewspec.py CHOICE_ALIASES): a stored look with the old name reads as the new one
  const GRAPHICS_ALIASES = {rtLights: {classic: 'key_dome'}};
  const choiceOf = (k, v) => (GRAPHICS_ALIASES[k] && Object.hasOwn(GRAPHICS_ALIASES[k], v) ? GRAPHICS_ALIASES[k][v] : v);
  // a use's samples, bounces and denoiser (the Rendering panel's Quality; render.py / view specs: raytrace.quality).
  // Measured on 3 reference scenes: 'figure' at 128 samples matches the noise of ~1000 undenoised samples of the
  // tracer without these changes (white-noise sampling, no denoiser)
  const RT_QUALITY = Object.freeze({preview: {rtSamples: 32, rtBounces: 1, rtDenoise: 1}, figure: {rtSamples: 128, rtBounces: 2, rtDenoise: 1},
    poster: {rtSamples: 1024, rtBounces: 2, rtDenoise: 0.5}});
  // light rigs (camera-fixed; the key from azimuth / elevation): strengths of key / fill / rim, the fill's and rim's
  // angular radius, the dome's scale and floor, the unshadowed fill. A matte surface facing the key comes out at about its
  // own colour under 'filmic' (key x cos + dome ~ 0.9, under the shoulder); the dome is kept low so the key's soft shadows
  // and the crevices give the shape (tuned on reference scenes A and C: a dome of 0.42 under a key of 0.72 read flat, a
  // dome of 0.28 under 0.7 left PlaceMolecules' copies dark)
  const RT_LIGHTS = Object.freeze({
    key_dome: {mode: 0, key: 1, fill: 0, rim: 0, fillSize: 0, rimSize: 0, env: 1, floor: 0, unshadowed: 0.12},
    studio: {mode: 1, key: 0.85, fill: 0.12, rim: 0.3, fillSize: 0.5, rimSize: 0.15, env: 0.36, floor: 0.15, unshadowed: 0.03},
    soft: {mode: 1, key: 0.3, fill: 0.1, rim: 0, fillSize: 0.6, rimSize: 0, env: 0.6, floor: 0.3, unshadowed: 0.04},
    sun: {mode: 1, key: 0.85, fill: 0.06, rim: 0, fillSize: 0.5, rimSize: 0, env: 0.22, floor: 0.1, unshadowed: 0.02}});
  // the studio environment's gradients (rtEnv; its colours at the dome's floor and top, before rtEnvStrength): dome is
  // the rig's own (a neutral grey floor to 1)
  const RT_ENVS = Object.freeze({studio: {lo: [0.1, 0.1, 0.11], hi: [1.15, 1.12, 1.08]}, sunset: {lo: [0.55, 0.3, 0.15], hi: [0.42, 0.55, 0.95]},
    cool: {lo: [0.12, 0.16, 0.22], hi: [0.75, 0.88, 1.1]}, overcast: {lo: [0.55, 0.55, 0.56], hi: [0.95, 0.95, 0.97]},
    dark: {lo: [0.02, 0.02, 0.025], hi: [0.25, 0.26, 0.3]}});
  // the rig a tracer uses: key_dome is each tracer's first estimator - the map tracer's 0.12 unshadowed fill, none in the
  // page scene tracers (model, PlaceMolecules), which had none (sceneTracer: a page's own tracer)
  function rtLightSet(g, sceneTracer) {
    const L = {...(RT_LIGHTS[choiceOf('rtLights', g.rtLights)] || RT_LIGHTS.studio)};
    if (L.mode === 0 && sceneTracer) L.unshadowed = 0;
    return L;
  }
  // a stored look from before rt-quality (appearance version 1, saved looks, graphics preferences: no rtLights) -> the
  // tracer it was made with (key_dome lights, exponential tone, xorshift, no denoiser), its own values kept
  function migrateGraphics(g) {
    if (!g || typeof g !== 'object' || 'rtLights' in g) return g;
    return {...g, rtLights: 'key_dome', rtTone: 'exponential', rtQmc: false, rtDenoise: 0};
  }
  // a look (render.py / viewspec raytrace.look): 'classic' is the tracer as it was before rt-quality
  const RT_LOOKS = Object.freeze({classic: {rtLights: 'key_dome', rtTone: 'exponential', rtQmc: false, rtDenoise: 0, rtRoughness: 0.55, rtReflectivity: 0.04},
    matte: {rtRoughness: 1, rtReflectivity: 0}, satin: {rtRoughness: 0.5, rtReflectivity: 0.04}, glossy: {rtRoughness: 0.25, rtReflectivity: 0.08}});
  function graphicsSettings(patch = {}, previous = GRAPHICS_DEFAULTS) {
    const out = {...GRAPHICS_DEFAULTS};
    for (const src of [previous, patch]) {
      if (!src || typeof src !== 'object') continue;
      if (typeof src.rtQuality === 'string' && Object.hasOwn(RT_QUALITY, src.rtQuality)) Object.assign(out, RT_QUALITY[src.rtQuality]);
      for (const [k, ch] of Object.entries(GRAPHICS_CHOICES)) { const v = choiceOf(k, src[k]); if (ch.includes(v)) out[k] = v; }
      if (Number.isInteger(src.rtSamples) && src.rtSamples >= 1 && src.rtSamples <= 16384) out.rtSamples = src.rtSamples;
      if (typeof src.rtQmc === 'boolean') out.rtQmc = src.rtQmc;
      for (const [k, [lo, hi]] of Object.entries(GRAPHICS_RANGES)) {
        if (typeof src[k] === 'number' && Number.isFinite(src[k])) out[k] = Math.max(lo, Math.min(hi, src[k]));
      }
      if (typeof src.outlineColor === 'string' && /^#[0-9a-f]{6}$/i.test(src.outlineColor)) out.outlineColor = src.outlineColor;
      if (typeof src.bgGradient === 'string' && /^(#[0-9a-f]{6})?$/i.test(src.bgGradient)) out.bgGradient = src.bgGradient.toLowerCase();
      if (typeof src.rtCloudColor === 'string' && /^(#[0-9a-f]{6})?$/i.test(src.rtCloudColor)) out.rtCloudColor = src.rtCloudColor.toLowerCase();
      if (typeof src.rtHazeColor === 'string' && /^#[0-9a-f]{6}$/i.test(src.rtHazeColor)) out.rtHazeColor = src.rtHazeColor.toLowerCase();
      if (typeof src.rtSpeckColor === 'string' && /^(#[0-9a-f]{6})?$/i.test(src.rtSpeckColor)) out.rtSpeckColor = src.rtSpeckColor.toLowerCase();
      if (Number.isInteger(src.rtSpeckSeed) && src.rtSpeckSeed >= 0 && src.rtSpeckSeed <= 99999) out.rtSpeckSeed = src.rtSpeckSeed;
      // a look saved before the focus in A (no focusRangeA) keeps its sharp depth in box units (focusRangeA 0
      // = use focusRange) until the A slider is moved; focus (box units) is still added to focusA - both offsets from the
      // focus point, which by default is the centre of rotation, the depth the old focus was relative to
      if (src !== GRAPHICS_DEFAULTS && 'focusRange' in src && !('focusRangeA' in src)) out.focusRangeA = 0;
      // a sample count, bounces or denoiser set by hand (not with a quality): the quality is the user's own
      if (src === patch && !('rtQuality' in src) && ['rtSamples', 'rtBounces', 'rtDenoise'].some(k => k in src)) out.rtQuality = 'custom';
    }
    return out;
  }
  // the volumetric media a traced view draws ({cloud, haze, specks}; none: the tracers without VOL_GLSL - the programs of
  // before; specks: the variant with SPECKS too)
  function volumetricOf(g) {
    return {cloud: g.rtCloud !== 'off' && (g.rtCloudDensity > 0 || g.rtCloud === 'alone'), haze: g.rtHaze === 'on' && g.rtHazeDensity > 0,
      specks: g.rtSpecks === 'on' && g.rtSpeckAmount > 0};
  }
  // which tracer a view's media need (rayPrograms): 0 none (the programs of before), 1 VOLUMETRIC, 2 VOLUMETRIC + SPECKS
  const volVariant = V => !V || !(V.cloud || V.haze || V.specks) ? 0 : V.specks ? 2 : 1;
  const SPECK_N = 3000;          // specks in the region at rtSpeckAmount 1
  // the camera's focal length (screen half height at distance 1 = 1 / focal) and the eye's distance over the framing
  // distance (st.dist): a narrower field of view moves the eye back so the centre keeps its size
  function lensOf(g) {
    const f = g.projection === 'orthographic' ? 1.8 * 60 : 1 / Math.tan(Math.max(5, Math.min(100, g.fov || FOV0)) * Math.PI / 360);
    return {focal: f, k: f / 1.8};
  }
  const RENDER_MODES = {
    simple:{label:'Fast: one light',description:'Fast viewing: one light, no occlusion or path tracing.',style:'studio',light:'simple',outline:false,colors:{bg:''},model:{look:'bright',material:'matte'},graphics:{quality:'fast',ao:0,shadow:0,key:0.8,specular:0.3}},
    high:{label:'Soft occlusion',description:'Soft light from all around with ambient occlusion.',style:'studio',light:'soft',outline:false,colors:{bg:''},model:{look:'bright',material:'soft'},graphics:{quality:'auto',ao:1,shadow:0,key:0,ambient:1.2,specular:0}},
    // (the model pages' first look) occlusion from 64 directions at full strength, a
    // shadowed key light, a mild highlight, thin outlines in each surface's own darker colour at real silhouettes only
    crisp:{label:'Crisp',description:'Occlusion from all around, a shadowed key light and thin outlines in each surface\'s own darker colour.',style:'studio',light:'full',outline:true,colors:{bg:''},model:{look:'bright',material:'full'},graphics:{quality:'auto',ao:1,shadow:0.75,softness:1,key:1,ambient:1,specular:0.5,outlineWidth:1,outlineSensitivity:0.02,outlineTint:0.85,outlineColor:'#000000',exposure:0.25,saturation:0.92,contrast:1.06}},
    manuscript:{label:'Manuscript: soft, outlines on white',description:'Soft shading and restrained outlines on white.',style:'paper',light:'soft',outline:true,colors:{bg:'#ffffff'},model:{look:'bright',material:'soft'},graphics:{quality:'high',ao:0.85,shadow:0,key:0,ambient:1.15,outlineWidth:1,outlineColor:'#35404b',specular:0}},
    fancy:{label:'Path traced: studio lights',description:'Progressive path tracing under key, fill and rim lights, denoised.',style:'studio',light:'soft',outline:false,colors:{bg:''},model:{look:'bright',material:'soft'},graphics:{quality:'high',ao:1,shadow:0,raytrace:'progressive',rtQuality:'figure',rtSamples:128,rtLights:'studio',rtRoughness:0.5,rtReflectivity:0.04}},
    build:{label:'Model building (dark)',description:'Bright soft shading and subtle depth cues on a dark background.',style:'studio',light:'soft',outline:false,colors:{bg:'#202b36'},model:{look:'bright',material:'matte'},graphics:{quality:'auto',ao:0.25,shadow:0,key:0,ambient:1.3,specular:0}},
    coot:{label:'Coot',description:'Coot\'s colours (Emsley et al. 2010) and clear density for model building.',style:'studio',light:'soft',outline:false,colors:{base:'#619eff',bg:'#000000'},model:{look:'coot',material:'matte',colorBy:'chain'},graphics:{quality:'auto',ao:0.15,shadow:0,key:0,ambient:1.3,specular:0}},
    cootchain:{label:'Coot, by chain',description:'Coot as above with carbons in each chain\'s colour.',style:'studio',light:'soft',outline:false,colors:{base:'#619eff',bg:'#000000'},model:{look:'cootchain',material:'matte',colorBy:'chain'},graphics:{quality:'auto',ao:0.15,shadow:0,key:0,ambient:1.3,specular:0}}
  };
  // lighting presets (Studio's Graphics panel, the viewer's Rendering panel): the key light's direction and strength,
  // ambient, occlusion and shadows for the regular renderer, the tracer's rig (fill and rim relative to the key, light
  // size, environment) for the path tracer - one click, then adjustable. Only lighting keys: colours and the look stay.
  const LIGHT_PRESETS = Object.freeze({
    studio_soft: {label: 'Soft key light', light: 'soft', graphics: {azimuth: 35, elevation: 38, key: 0.8, ambient: 1.05, ao: 1, shadow: 0.4, softness: 1.5, specular: 0.2, rtLights: 'studio', rtFill: 1, rtRim: 1, rtLightSize: 0.2, rtEnvironment: 1}},
    three_point: {label: 'Three-point', light: 'full', graphics: {azimuth: 45, elevation: 35, key: 1, ambient: 0.9, ao: 1, shadow: 0.6, softness: 1.2, specular: 0.4, rtLights: 'studio', rtFill: 2.2, rtRim: 2, rtLightSize: 0.12, rtEnvironment: 0.8}},
    top: {label: 'Top light', light: 'full', graphics: {azimuth: 0, elevation: 78, key: 1.1, ambient: 0.8, ao: 1, shadow: 0.7, softness: 1, specular: 0.3, rtLights: 'sun', rtFill: 1, rtRim: 1, rtLightSize: 0.08, rtEnvironment: 0.8}},
    rim: {label: 'Dramatic rim', light: 'full', graphics: {azimuth: 115, elevation: 28, key: 1.3, ambient: 0.55, ao: 1.2, shadow: 0.9, softness: 0.8, specular: 0.5, rtLights: 'studio', rtFill: 0.3, rtRim: 3.5, rtLightSize: 0.05, rtEnvironment: 0.45}},
    flat: {label: 'Flat for figures', light: 'soft', graphics: {azimuth: 20, elevation: 45, key: 0.25, ambient: 1.4, ao: 0.6, shadow: 0, softness: 1, specular: 0, rtLights: 'soft', rtFill: 1, rtRim: 0, rtLightSize: 0.4, rtEnvironment: 1.3}},
  });
  function renderMode(name) {
    const p=RENDER_MODES[Object.hasOwn(RENDER_MODES,name)?name:'high'];
    return {...p,colors:{...p.colors},model:{...p.model},graphics:graphicsSettings(p.graphics)};
  }
  // why the path tracer cannot draw this view ('' = it can). combined: a page's overlay or scene that cannot be traced
  // (a scene that can - modelview.js's sceneTracer, placescene.js's state.traceScene - says its own reason);
  // surface: 'solid', 'transparent' (stochastic opacity per crossing) and, since rt-quality, 'mesh' (its lines) trace
  function raytraceSupport(o = {}) {
    if (!o.floatTargets) return 'Ray tracing needs floating-point render targets; using the regular renderer.';
    if (o.combined) return 'This model overlay uses the regular renderer.';
    if (o.scene) return o.scene;
    if (o.comparison) return 'Map comparisons use the regular renderer.';
    if (o.frames) return 'Frame series use the regular renderer.';
    if (o.cut === 2) return 'Section views use the regular renderer.';   // (a map cut open traces: rt-clip, RAY_GLSL rtClip*)
    if (o.mask) return 'Mask overlays use the regular renderer.';
    return '';
  }
  // While the view moves (a drag, the wheel, a fly to a residue) or the scene changes under a stream (a page's busy():
  // a refinement's coordinates) it keeps the still look as long as frames come fast enough, then gives up the cheapest
  // thing to lose first. MOTION_LEVELS: [0] the still frame itself (same pixels, shading and supersampling: nothing
  // changes when the drag ends; on an idle GPU every frame stays here), [1] lighter shading (graphicsBudget moving: fewer
  // AO cones / samples, a longer step) when 3 frames take over 40 ms (< 25 fps), [2] that at 0.75 of the pixels when
  // they are still over 40 ms, [3] half over 50 ms; over 2.5 x a step's limit it takes two steps at once. A frame's time:
  // the interval between frames drawn back to back while the pointer moves, or the time from its start until the GPU
  // finished it (a fence) - with the GPU shared by a job (Exemplar was unusable on Windows while
  // Celeris jobs ran) requestAnimationFrame kept a 22 ms pace while frames finished 100 - 700 ms late. The still frame
  // after the movement is full quality again. Edges keep their antialiasing on a GPU.
  // Within a drag the level only rises (motionNext); the next drag starts where this one ended, one step lower when its
  // frames were fast (motionStart), so a view that turned slow once does not stay coarse. Before: half
  // resolution without antialiasing for the whole drag whenever the last still frame took > 25 ms, measured by a 1-pixel
  // read right after the canvas grew back from half size - the reallocation counted as a slow frame, so a model page that
  // went coarse once stayed coarse (the model stayed pixelated for a while).
  // localStorage celeris-v3-motion: "sharp" never fewer pixels (level <= 1), "coarse" always level 3; default 'auto'.
  const MOTION_LEVELS = Object.freeze([{lite: false, scale: 1}, {lite: true, scale: 1}, {lite: true, scale: 0.75}, {lite: true, scale: 0.5}]);
  const MOTION_SLOW_MS = [40, 40, 50], MOTION_FAST_MS = 22;     // (the frame time that raises level 0, 1, 2)
  const MOTION_N = 3, MOTION_UP = 3;                            // frames per decision: down, back up (whole frames)
  const motionTop = mode => mode === 'sharp' ? 1 : 3;
  function motionNext(level, ms, mode = 'auto') {
    if (mode === 'coarse') return 3;
    if (level >= 3 || !(ms > MOTION_SLOW_MS[level])) return Math.min(motionTop(mode), level);
    return Math.min(motionTop(mode), 3, level + (ms > 2.5 * MOTION_SLOW_MS[level] ? 2 : 1));
  }
  // one step of the ladder on fresh measurements (ms: their median; fast: their largest): lower quality as motionNext,
  // or one level back up when all of them took under half the limit of the level above (hysteresis: 40 ms down,
  // 20 ms up) - a stream or drag that met a busy GPU recovers when the GPU is free again
  function motionAdjust(level, ms, fast, mode = 'auto') {
    if (mode === 'coarse') return 3;
    const down = motionNext(level, ms, mode);
    if (down !== Math.min(motionTop(mode), level)) return down;
    return level > 0 && fast < MOTION_SLOW_MS[level - 1] / 2 ? level - 1 : Math.min(motionTop(mode), level);
  }
  function motionStart(level, ms, mode = 'auto') {
    if (mode === 'coarse') return 3;
    return Math.min(motionTop(mode), ms > 0 && ms < MOTION_FAST_MS ? Math.max(0, level - 1) : level);
  }
  // a drag's first level: the one motionStart left, or the one the last still frame's time (level 0: what the drag would
  // draw first; its GPU time or how late it finished, 0 = not measured) asks for (motionNext from 0) - the drag no longer
  // opens with slow frames before the ladder steps, and a fast lighter drag that stepped back down does not make the
  // next one start slow again
  function motionFirst(start, stillMs, mode = 'auto') {
    if (mode === 'coarse') return 3;
    return Math.max(start, motionNext(0, stillMs, mode));
  }
  const median = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0; };
  // The map's opening style (every viewer: volume.js's own default, the Graphics panel's restore, model pages and
  // Exemplar): the mesh, unless the user chose a style themselves (rememberSurface: the style controls write
  // celeris-v3-surface) - and never solid / transparent again on its own after they lost the graphics context in this
  // browser (celeris-v3-surface-lost; a choice made after that loss counts). An Intel GPU lost the context when the map
  // opened solid or transparent and was fast in mesh mode, hence the mesh default there.
  // the opening style, per kind of page (the mesh only where a model is shown; a map from a refinement or any other
  // job opens solid): 'model' pages (the model page, Exemplar) and 'map' pages keep their own
  // remembered choice (the one shared key before made a mesh picked in Exemplar the style of every map)
  const SURFACE_LOST_KEY = 'celeris-v3-surface-lost';
  const surfaceKey = ctx => 'celeris-v3-surface-' + (ctx === 'model' ? 'model' : 'map');
  const surfaceDefault = ctx => ctx === 'model' ? 'mesh' : 'solid';
  const readJSON = k => { try { return JSON.parse(localStorage.getItem(k) || 'null'); } catch (e) { return null; } };
  // this tab's session (sessionStorage): FALLBACK = a lost context sent it to the mesh - every style set by a page (a
  // /view or Studio spec too) is drawn as the mesh until the user picks one (rememberSurface); RELOADED = it reloaded
  // itself once for that (never twice: a page that set solid again reloaded at every loss); NOTED = the
  // note was shown
  const SESSION_FALLBACK = 'celeris-v3-surface-fallback', SESSION_RELOADED = 'celeris-v3-surface-reloaded', SESSION_NOTED = 'celeris-v3-surface-noted';
  const sessionGet = k => { try { return sessionStorage.getItem(k); } catch (e) { return null; } };
  const sessionSet = (k, v) => { try { sessionStorage.setItem(k, v); return sessionStorage.getItem(k) === v; } catch (e) { return false; } };
  // the page's own memory (no storage needed): fellBackAt - a loss in this page, or a loss marker not yet acted on when
  // it opened (the reload after a loss, also without sessionStorage); pickedAt - the user's last pick in this page
  VP.fellBackAt = 0; VP.pickedAt = 0;
  const surfaceAllowed = mode => mode !== 'mesh' && (sessionGet(SESSION_FALLBACK) === '1' || VP.fellBackAt > VP.pickedAt) ? 'mesh' : mode;
  function surfacePref(ctx = 'map') {
    if (sessionGet(SESSION_FALLBACK) === '1') return {mode: 'mesh', transparency: 0, chosen: false};
    const c = readJSON(surfaceKey(ctx)), lost = readJSON(SURFACE_LOST_KEY);
    if (c && ['solid', 'transparent', 'mesh'].includes(c.mode) && (c.mode === 'mesh' || !lost || +c.t > +lost.t))
      return {mode: c.mode, transparency: Math.max(0, Math.min(0.9, +c.transparency || 0)), chosen: true};
    if (lost) return {mode: 'mesh', transparency: 0, chosen: false};   // (a lost context since the last choice: the mesh)
    return {mode: surfaceDefault(ctx), transparency: 0, chosen: false};
  }
  // a style the user picked (not kept as the opening style: Studio's objects): ends the fallback to the mesh
  function surfacePicked() {
    VP.pickedAt = Date.now();
    try { sessionStorage.removeItem(SESSION_FALLBACK); } catch (e) { /* no storage */ }
  }
  // the user's own choice (call it before setting the style: it also ends this session's fallback to the mesh)
  function rememberSurface(mode, transparency = 0, ctx = 'map') {
    if (!['solid', 'transparent', 'mesh'].includes(mode)) return;
    surfacePicked();
    try { localStorage.setItem(surfaceKey(ctx), JSON.stringify({mode, transparency: +transparency || 0, t: Date.now()})); } catch (e) { /* no storage */ }
  }
  // act: the view moves or the scene streams - Ultra draws as High then (its supersampling and cones only when still);
  // a software renderer (SwiftShader, llvmpipe: no GPU) draws Ultra as Auto always (12 cones, no supersampling): on
  // SwiftShader a map's still frame 1.0 -> 0.8 s. A map with a 37k-atom model (6CVM in EMD-7770, 800 x 709 px) takes
  // 8 - 14 s a whole frame whatever the quality or shading: per-pass times (window.celerisPassTimes) put all of it in
  // modelview.js's composite (the map marched against the model's depth); the model's own passes take < 1 ms, the
  // screen pass 0.1 ms, a frame that keeps its tiles 0.4 - 0.7 s (open)
  function graphicsBudget(g, moving, software = false, act = false) {
    const q = g.quality === 'ultra' && !act && !software ? 2 : ['auto', 'high', 'ultra'].includes(g.quality) ? 1 : 0;
    return {cones: moving ? 4 : [7, 12, 24][q], aoSteps: moving ? 7 : [7, 10, 14][q],
      shadowSteps: moving ? 10 : [22, 28, 36][q], modelSamples: q ? (moving ? 4 : [0, 12, 24][q]) : 0,
      scale: q === 2 && !moving && !software ? 1.5 : 1};
  }
  // the looks: surface colour, background, lighting, outlines, specular, rim light; colorBy 'depth' ramps front -> back
  const STYLES = {
    studio: {label: 'Studio', title: 'satin density, soft directional shadows and a slate background',
             base: '#d2deeb', bg: '#303947', light: 'full', outline: false, spec: 0.45, rim: 0.06},
    sculpture: {label: 'Sculpture', title: 'matte ivory with soft cavity shading',
                base: '#e4ded1', bg: '#353b43', light: 'soft', outline: false, spec: 0, rim: 0},
    cinematic: {label: 'Cinematic', title: 'cool density, a deep background and a restrained rim light',
                base: '#79c8da', bg: '#101923', light: 'full', outline: false, spec: 0.65, rim: 0.16},
    model: {label: 'Density + model', title: 'a faint cool shell around a bright chain-coloured model',
            base: '#8db5dc', bg: '#202b38', light: 'soft', outline: false, spec: 0.25, rim: 0},
    inspect: {label: 'Inspect', title: 'bright atoms and fine blue density mesh when a model is present',
              base: '#619cff', bg: '#161d29', light: 'simple', outline: false, spec: 0.25, rim: 0},
    default: {label: 'Default', title: 'one light on black', base: '#b9c7dc', bg: '#000000',
              light: 'simple', outline: false, spec: 1.0, rim: 0},
    clay: {label: 'Clay', title: 'matte, light from all around: the shape reads at a glance',
           base: '#cfcac3', bg: '#20232a', light: 'soft', outline: false, spec: 0.0, rim: 0},
    paper: {label: 'Paper', title: 'white background, soft shadows and outlines: for figures', base: '#a9bfdc', bg: '#ffffff',
            light: 'soft', outline: true, spec: 0.5, rim: 0},
    depth: {label: 'Depth', title: 'coloured by distance: near parts bright cyan, far parts deep blue, with a rim light',
            base: '#7fd8e6', bg: '#05070b', light: 'soft', outline: false, spec: 0.6, rim: 0.22, colorBy: 'depth',
            front: '#9cf1ff', back: '#2a3a8f'},
    localres: {label: 'Local resolution', title: 'coloured by local resolution, soft light', base: '#b9c7dc', bg: '#000000',
               light: 'soft', outline: false, spec: 0.4, rim: 0, needs: 'color'},
  };

  // colour pairs over any style (lighting and outlines stay the style's): the first is the default look's own
  const PALETTES = [
    {name: 'Ice', base: '#b9c7dc', bg: '#000000'}, {name: 'Gold', base: '#e3bf78', bg: '#15120d'},
    {name: 'Mint', base: '#8fd9bf', bg: '#0b1412'}, {name: 'Coral', base: '#ee9f88', bg: '#151012'},
    {name: 'Lilac', base: '#c4b5ec', bg: '#110f18'}, {name: 'Studio', base: '#e4e2de', bg: '#454a52'},
    {name: 'Navy on white', base: '#4f6d99', bg: '#ffffff'}, {name: 'Sand on cream', base: '#c9a46e', bg: '#f5f1e8'},
  ];

  // a comparison's map colours, class k in the same colour as in the figures (plotstyle.py series); a difference: A - B warm, B - A cool
  const MAPCOLORS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767'];
  const DIFFCOLORS = ['#c8cdd6', '#ff6b4a', '#3d9bff'];

  // out: a 9-number buffer to fill (a draw's uniforms: ROT9, no array per frame), else a new array
  function mat3FromQuat(q, out) {
    const x = q[0], y = q[1], z = q[2], w = q[3], R = out || new Array(9);
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y + z * w); R[2] = 2 * (x * z - y * w);
    R[3] = 2 * (x * y - z * w); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z + x * w);
    R[6] = 2 * (x * z + y * w); R[7] = 2 * (y * z - x * w); R[8] = 1 - 2 * (x * x + y * y);
    return R;
  }
  const ROT9 = new Float32Array(9);              // (filled and handed to uniformMatrix3fv at once: one buffer is enough)
  function qmul(a, b) {
    return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  }
  function qaxis(ax, ang) { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; }
  function hexrgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]; }
  // the solvent mask's look (setMaskStyle): level in the mask's units, colour, style, strength. The defaults are the
  // shell as it was before these could be set (its orange exactly: #ffc759 is drawn as [1, 0.78, 0.35]); the parsing is
  // v3geom.js's maskStyle when loaded (node-tested), else this copy of its rule
  const MASK_STYLES = ['shell', 'outline', 'surface'];
  const MASK_DEFAULT = Object.freeze({level: 0.5, color: '#ffc759', style: 'shell', opacity: 0.5});
  function maskStyleOf(o, base) {
    const G = typeof window !== 'undefined' && window.CelerisV3Geom;
    if (G && G.maskStyle) return G.maskStyle(o, base);
    const b = base || MASK_DEFAULT, x = o || {}, num = (v, d) => (v === '' || v == null || !isFinite(+v) ? d : +v);
    return {level: Math.min(0.99, Math.max(0.01, num(x.level, b.level))),
            color: /^#[0-9a-f]{6}$/i.test(String(x.color || '')) ? String(x.color).toLowerCase() : b.color,
            style: MASK_STYLES.includes(x.style) ? x.style : b.style,
            opacity: Math.min(1, Math.max(0, num(x.opacity, b.opacity)))};
  }
  const maskRGB = c => (c === MASK_DEFAULT.color ? [1.0, 0.78, 0.35] : hexrgb(c));
  const HEXRGB = new Map();                      // a draw's colours by their text (no array per frame)
  const hexrgbC = h => { let v = HEXRGB.get(h); if (!v) { if (HEXRGB.size > 64) HEXRGB.clear(); v = hexrgb(h); HEXRGB.set(h, v); } return v; };

  const LIVE = new Set();                         // the views made on the page, weakly held (viewers(): a console snippet)
  Object.assign(VP, {MIN_DIST, POST_ONLY, TONES, FOV0, GRAPHICS_DEFAULTS, GRAPHICS_RANGES, GRAPHICS_CHOICES,
    RT_QUALITY, RT_LIGHTS, RT_ENVS, rtLightSet, migrateGraphics, RT_LOOKS, graphicsSettings, volumetricOf, volVariant,
    SPECK_N, lensOf, RENDER_MODES, LIGHT_PRESETS, renderMode, raytraceSupport, MOTION_LEVELS, MOTION_SLOW_MS,
    MOTION_N, MOTION_UP, motionTop, motionNext, motionAdjust, motionStart, motionFirst, median, SURFACE_LOST_KEY,
    readJSON, SESSION_FALLBACK, SESSION_RELOADED, SESSION_NOTED, sessionGet, sessionSet, surfaceAllowed, surfacePref,
    surfacePicked, rememberSurface, graphicsBudget, STYLES, PALETTES, MAPCOLORS, DIFFCOLORS, mat3FromQuat, ROT9, qmul,
    qaxis, hexrgb, MASK_STYLES, MASK_DEFAULT, maskStyleOf, maskRGB, hexrgbC, LIVE});
})();
