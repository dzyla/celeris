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
(function () {
  'use strict';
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
  let fellBackAt = 0, pickedAt = 0;
  const surfaceAllowed = mode => mode !== 'mesh' && (sessionGet(SESSION_FALLBACK) === '1' || fellBackAt > pickedAt) ? 'mesh' : mode;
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
    pickedAt = Date.now();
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
  const LIGHT_GLSL = `
  uniform vec3 keyDir; uniform vec4 lightParams; uniform float aoStrength; uniform float shadowStrength;
  uniform float shadowSoftness; uniform int aoSteps; uniform bool customLight;
  `;
  function graphicsUniforms(gl, U, g, budget) {
    const a = g.azimuth * Math.PI / 180, e = g.elevation * Math.PI / 180;
    gl.uniform3f(U('keyDir'), Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e));
    gl.uniform4f(U('lightParams'), g.ambient, g.key, g.specular, g.quality === 'fast' ? 0 : 1);
    gl.uniform1f(U('aoStrength'), g.ao); gl.uniform1f(U('shadowStrength'), g.shadow);
    gl.uniform1f(U('shadowSoftness'), g.softness); gl.uniform1i(U('aoSteps'), budget.aoSteps);
    gl.uniform1i(U('customLight'), g.azimuth !== GRAPHICS_DEFAULTS.azimuth || g.elevation !== GRAPHICS_DEFAULTS.elevation);
    gl.uniform1i(U('cones'), budget.cones); gl.uniform1i(U('shSteps'), budget.shadowSteps);
  }
  const FIELD = `
  uniform int nmap; uniform int mmode;          // nmap 0: one map (vol); mmode 0 the maps' union, 1 morph, 2 difference
  uniform vec4 lv0; uniform vec4 lv1; uniform vec4 on0; uniform vec4 on1;
  uniform vec4 wa0; uniform vec4 wa1; uniform vec4 wb0; uniform vec4 wb1; uniform float mt;
  uniform vec4 lw0; uniform vec4 lw1; uniform float lc;   // mmode 3 (linear): density = channels . weights + constant
  float fieldv(vec4 a, vec4 b) {
    if (mmode == 3) return 0.5 + dot(a, lw0) + dot(b, lw1) + lc;
    if (mmode == 1) {
      float va = dot(a, wa0) + dot(b, wa1), vb = dot(a, wb0) + dot(b, wb1);
      float la = dot(lv0, wa0) + dot(lv1, wa1), lb = dot(lv0, wb0) + dot(lv1, wb1);
      return 0.5 + mix(va, vb, mt) - mix(la, lb, mt);
    }
    vec4 ea = a - lv0 - (1.0 - on0) * 2.0, eb = b - lv1 - (1.0 - on1) * 2.0;
    if (mmode == 2) ea.x = -2.0;
    return 0.5 + max(max(max(ea.x, ea.y), max(ea.z, ea.w)), max(max(eb.x, eb.y), max(eb.z, eb.w)));
  }
  int fieldc(vec4 a, vec4 b) {                  // the map most above its level
    if (mmode == 3) return 0;
    vec4 ea = a - lv0 - (1.0 - on0) * 2.0, eb = b - lv1 - (1.0 - on1) * 2.0;
    if (mmode == 2) ea.x = -2.0;
    int k = 0; float m = ea.x;
    if (ea.y > m) { m = ea.y; k = 1; } if (ea.z > m) { m = ea.z; k = 2; } if (ea.w > m) { m = ea.w; k = 3; }
    if (eb.x > m) { m = eb.x; k = 4; } if (eb.y > m) { m = eb.y; k = 5; } if (eb.z > m) { m = eb.z; k = 6; }
    if (eb.w > m) { k = 7; }
    return k;
  }`;
  // a nonlinear latent model's map (manifold.browser_payload, setNonlinear): one layer of map(z) baked into the R8 map
  // texture. Output voxel j -> working-box voxel i = (j + 0.5) bb / S - 0.5, p = i - bb // 2; warp: q = p + u(p), u
  // trilinear on the n^3 control grid spanning +-L/2 (grid_sample align_corners, border); value = c0 + sum_k w_k
  // channel_k(q) (zero outside the box, as grid_sample's zeros), stored as (value - omin) / (omax - omin)
  const FS_BAKE = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D b0; uniform sampler3D b1; uniform sampler3D b2; uniform sampler3D b3; uniform sampler3D b4;
  uniform sampler3D b5; uniform sampler3D b6; uniform sampler3D uf;
  uniform vec4 bw[7]; uniform float c0; uniform float omin; uniform float omax;
  uniform int layer; uniform float bb; uniform float S; uniform float L; uniform int nc; uniform int warp;
  out vec4 o;
  vec3 uAt(ivec3 i) { return texelFetch(uf, i, 0).xyz; }
  vec3 disp(vec3 p) {
    float m = float(nc - 1);
    vec3 s = clamp((p / (0.5 * L) + 1.0) * 0.5 * m, 0.0, m);
    ivec3 a = ivec3(floor(s)), e = min(a + 1, ivec3(nc - 1));
    vec3 f = s - vec3(a);
    vec3 x00 = mix(uAt(a), uAt(ivec3(e.x, a.y, a.z)), f.x), x10 = mix(uAt(ivec3(a.x, e.y, a.z)), uAt(ivec3(e.x, e.y, a.z)), f.x);
    vec3 x01 = mix(uAt(ivec3(a.x, a.y, e.z)), uAt(ivec3(e.x, a.y, e.z)), f.x), x11 = mix(uAt(ivec3(a.x, e.y, e.z)), uAt(e), f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
  }
  void main() {
    vec3 j = vec3(floor(gl_FragCoord.xy), float(layer));
    float h = floor(0.5 * bb);
    vec3 p = (j + 0.5) * bb / S - 0.5 - h;
    vec3 X = (warp == 1 ? p + disp(p) : p) + h;
    float v = 0.0;
    if (all(greaterThanEqual(X, vec3(-0.5))) && all(lessThanEqual(X, vec3(bb - 0.5)))) {
      vec3 t = (X + 0.5) / bb;
      v = c0 + dot(texture(b0, t), bw[0]) + dot(texture(b1, t), bw[1]) + dot(texture(b2, t), bw[2]) + dot(texture(b3, t), bw[3])
        + dot(texture(b4, t), bw[4]) + dot(texture(b5, t), bw[5]) + dot(texture(b6, t), bw[6]);
    }
    o = vec4(clamp((v - omin) / (omax - omin), 0.0, 1.0), 0.0, 0.0, 1.0);
  }`;
  // a motion's frames (loadFrames / setFrame): one layer of (1 - t) frame a + t frame b (channels ca, cb of two RGBA
  // textures of the frames payload, one quantisation for all) into the R8 map texture
  const FS_MIX = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D fa; uniform sampler3D fb; uniform vec4 ca; uniform vec4 cb; uniform float t; uniform int layer;
  out vec4 o;
  void main() {
    ivec3 p = ivec3(ivec2(gl_FragCoord.xy), layer);
    o = vec4(mix(dot(texelFetch(fa, p, 0), ca), dot(texelFetch(fb, p, 0), cb), t), 0.0, 0.0, 1.0);
  }`;
  const VS = `#version 300 es
  in vec2 p; out vec2 uv; void main() { uv = p; gl_Position = vec4(p, 0.0, 1.0); }`;
  // The map's mesh as lines: the edges of its isosurface's triangles or its contours on the grid planes (mapmesh.js
  // extract on the shown grid at the level, in the page's mesh style - meshStyleFor), each a screen-space quad of ~1.4 px with a soft edge, nearest line
  // on top, into a layer of its own that the screen pass lays over the picture - regular or path traced alike (the tracer draws no map then). Lines
  // on the voxel planes crossed by the ray (the mesh before) drew smeared straight segments wherever a plane lay along
  // the line of sight, and leaving those planes out left holes; the extracted lines have neither: a
  // line is a line in 3D, ~1.4 px wide from every direction. modelview.js draws its model scenes' mesh the same way.
  // a segment in eye space (a, b: z < 0 in front) clipped to the near plane z = -zn and extruded to a screen quad of
  // half width hw px (corner: x 0 / 1 along it, y -1 / 1 across); a segment wholly behind: off screen. Shared by
  // VS_MLINE and modelview.js VS_LINE (a segment with one end behind the eye was dropped whole: close views inside a map)
  const LINE_QUAD_GLSL = `
  vec4 lineQuad(vec3 a, vec3 b, vec2 corner, float zn, float focal, float aspect, float zA, float zB, vec2 vpx, float hw, out float vzOut) {
    if (a.z > -zn && b.z > -zn) { vzOut = 0.0; return vec4(2.0, 2.0, 2.0, 1.0); }
    if (a.z > -zn) a = mix(a, b, (a.z + zn) / (a.z - b.z));
    else if (b.z > -zn) b = mix(b, a, (b.z + zn) / (b.z - a.z));
    vec4 ca = vec4(a.x * focal / aspect, a.y * focal, zA * a.z + zB, -a.z), cb = vec4(b.x * focal / aspect, b.y * focal, zA * b.z + zB, -b.z);
    vec2 sa = ca.xy / ca.w * vpx * 0.5, sb = cb.xy / cb.w * vpx * 0.5, d = sb - sa;
    float L = length(d); vec2 dir = L > 1e-6 ? d / L : vec2(1.0, 0.0), nrm = vec2(-dir.y, dir.x);
    vec4 c = mix(ca, cb, corner.x);
    // (each end carried on by the half width less the soft edge: the segments of a contour join without notches)
    c.xy += (nrm * corner.y * hw + dir * (corner.x * 2.0 - 1.0) * max(0.5, hw - 0.5)) / (vpx * 0.5) * c.w;
    vzOut = mix(a.z, b.z, corner.x);
    return c;
  }`;
  // the mesh's front layer only (graphics meshLayers 'front'): a line fragment farther than the map's own nearest
  // surface along its pixel (surfZ: its view depth, FS_SURFZ) by more than zbias is behind that surface - the back
  // layers of a mesh drawn whole (as Coot draws it), which a figure may leave out. Lines on the visible surface pass (they lie on it, up to
  // the marching cubes' linear interpolation: zbias is a voxel and a half). Shared by FS_MLINE and modelview.js FS_LINE
  const MESH_FRONT_GLSL = `
  uniform bool meshFront; uniform highp sampler2D surfZ; uniform float zbias;
  bool behindSurface(float depth) { return meshFront && depth > texelFetch(surfZ, ivec2(gl_FragCoord.xy), 0).r + zbias; }`;
  // the map's nearest surface per pixel as a view depth (a float target; 1e9: none): the ray march's camera, field and
  // level (one map: vol at its iso), a model view's zone (zw, as its densZ) and map radius' sphere (msph)
  const FS_SURFZ = `#version 300 es
  precision highp float; precision highp sampler3D;
  in vec2 uv; out vec4 o;
  uniform sampler3D vol; uniform sampler3D zw; uniform bool useZone; uniform float zero; uniform vec4 msph;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float focal; uniform float aspect;
  uniform vec3 ext; uniform float iso; uniform float steps;
  uniform vec2 dbounds;          // the view depths the lines are drawn within: the raster near plane, a slab / focus cut
  float dens(vec3 p) { vec3 q = p / ext + 0.5; float v = textureLod(vol, q, 0.0).r; if (useZone && v > zero) v = zero + (v - zero) * textureLod(zw, q, 0.0).r; return v; }
  // the first crossing of the level (in or out: a ray that starts inside the density sees the surface it leaves by)
  // within the bounds; a crossing outside the map radius' sphere is no surface (its lines are not drawn either)
  void main() {
    vec3 ro = ctr + rot * vec3(-pan.x, -pan.y, dist);
    vec3 rd = normalize(rot * vec3(uv.x * aspect, uv.y, -focal)), fwd = rot * vec3(0.0, 0.0, -1.0);
    vec3 sd = mix(rd, vec3(1e-8), lessThan(abs(rd), vec3(1e-8)));
    vec3 a = (-ext * 0.5 - ro) / sd, b = (ext * 0.5 - ro) / sd, lo = min(a, b), hi = max(a, b);
    float cf = max(dot(rd, fwd), 1e-4);
    float t0 = max(max(max(lo.x, lo.y), lo.z), dbounds.x / cf), t1 = min(min(min(hi.x, hi.y), hi.z), dbounds.y / cf);
    o = vec4(1e9);
    if (t1 <= t0) return;
    float dt = length(ext) / steps, t = t0;
    bool was = dens(ro + rd * t) >= iso;
    for (int i = 0; i < 8192; i++) {
      float tn = min(t + dt, t1);
      bool now = dens(ro + rd * tn) >= iso;
      if (now != was) {
        float l = t, r = tn;
        for (int k = 0; k < 8; k++) { float m = 0.5 * (l + r); if ((dens(ro + rd * m) >= iso) == was) l = m; else r = m; }
        vec3 p = ro + rd * r;
        if (msph.w <= 0.0 || distance(p, msph.xyz) <= msph.w) { o = vec4(dot(rd * r, fwd)); return; }
        was = now;
      }
      t = tn; if (t >= t1) break;
    }
  }`;
  // p0 / p1: voxels of the shown grid (mapmesh.js extract as it is: no copy), to box units by p * vs + vo; the camera as
  // the ray march's: eye = rot^T (p - ctr) + (pan, -dist)
  const VS_MLINE = `#version 300 es
  precision highp float;
  layout(location = 0) in vec2 corner; layout(location = 1) in vec3 p0; layout(location = 2) in vec3 p1;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float focal; uniform float aspect;
  uniform vec2 vpx; uniform float hw; uniform float zA; uniform float zB; uniform float zn; uniform vec3 vs; uniform vec3 vo;
  out float vz; out float ex;
  ${LINE_QUAD_GLSL}
  vec3 cam(vec3 v) { vec3 c = transpose(rot) * (v * vs + vo - ctr); return vec3(c.x + pan.x, c.y + pan.y, c.z - dist); }
  void main() {
    gl_Position = lineQuad(cam(p0), cam(p1), corner, zn, focal, aspect, zA, zB, vpx, hw, vz);
    ex = corner.y * hw;
  }`;
  const FS_MLINE = `#version 300 es
  precision highp float;
  in float vz; in float ex;
  uniform vec3 col; uniform vec3 bg; uniform float hw; uniform vec2 dspan; uniform float eyeE;
  ${MESH_FRONT_GLSL}
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oz;   // oz: the depth code (as the scene's alpha)
  void main() {
    float a = clamp(hw - abs(ex), 0.0, 1.0);
    if (a <= 0.0) discard;
    if (behindSurface(-vz)) discard;
    float k = clamp((-vz - dspan.x) / max(dspan.y, 1e-4), 0.0, 1.0);     // a depth cue: the far side 40 % toward the
    o = vec4(mix(col, bg, 0.4 * k) * a, a);                              // background (the front layer reads on top)
    oz = vec4(clamp((-vz - eyeE + 1.0) * 0.5, 0.0, 0.99));
    gl_FragDepth = a < 0.5 ? 1.0 : gl_FragCoord.z;     // a line's soft edge never hides another line's core
  }`;
  // the map's lines (mapmesh.js extract, voxels of the shown grid) to box units: p * vs + vo, per axis x, y, z
  function meshBoxOf(shape) {
    const m = Math.max(...shape), N = [shape[2], shape[1], shape[0]];
    return {vs: [1 / m, 1 / m, 1 / m], vo: N.map(n => (0.5 - n / 2) / m)};
  }
  // the most segments a mesh of lines may have (24 bytes each on the CPU and the GPU: 48 MB); more (a whole large map
  // at a low level - 13 M segments, ~1 GB of JS arrays, for a busy 256^3 map): null, the ray-marched mesh draws it
  const MESH_MAX_SEGMENTS = 2000000;
  // a low-end GPU (strips: an Intel renderer, or slow still frames measured): 500 k (12 MB of segments; one Exemplar
  // map's whole-map lines were 1.4 M = 34 MB uploaded on an Arc 140V) - over it, the ray-marched mesh
  const MESH_MAX_SEGMENTS_LOW = 500000;
  // the segment budget in use (window.CelerisVolume.meshMaxSegments / meshMaxSegmentsLowEnd: a page or a test may lower them)
  function meshBudget(low) {
    const C = typeof window !== 'undefined' && window.CelerisVolume, n = (C && C.meshMaxSegments) || MESH_MAX_SEGMENTS;
    return low ? Math.min(n, (C && C.meshMaxSegmentsLowEnd) || MESH_MAX_SEGMENTS_LOW) : n;
  }
  // a line layer's pixels (alpha > 0.5) and of them those whose depth code is beyond `mid` (0.5: the view's centre): the
  // mesh's front layer has none behind a sphere's centre (tests; reads the layer back)
  function lineLayerDepths(gl, fbo, w, h, mid = 0.5) {
    const c = new Uint8Array(4 * w * h), z = new Uint8Array(4 * w * h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, c);
    gl.readBuffer(gl.COLOR_ATTACHMENT1); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, z);
    gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    let lines = 0, behind = 0;
    for (let i = 0; i < w * h; i++) if (c[4 * i + 3] > 127) { lines++; if (z[4 * i] / 255 > mid + 0.02) behind++; }
    return {lines, behind};
  }
  // the GL errors pending, cleared: the last one (NO_ERROR: none)
  function glError(gl) { let e, last = gl.NO_ERROR; while ((e = gl.getError()) !== gl.NO_ERROR) last = e; return last; }
  // segments into an array buffer, checked: false (and the buffer emptied) when the GPU refused them (out of memory)
  function uploadSegments(gl, b, seg, n) {
    glError(gl);
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, n ? seg.subarray(0, 6 * n) : new Float32Array(6), gl.STATIC_DRAW);
    if (glError(gl) === gl.NO_ERROR) return true;
    gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW); glError(gl);
    return false;
  }
  // the shown map's mesh lines: data (shown grid, bytes), shape [z, y, x], iso 0..1 of the byte range -> {seg (shown
  // voxels), n, ms, vs, vo}, or null (no mapmesh.js, no data, over the budget - why.over set -, an allocation failed)
  // (window.CelerisVolume.meshMaxSegments: the budget in use - a page or a test may lower it)
  // style: 'triangles' (the default) | 'grid' (meshStyleFor: the page's setting resolved for this map)
  function meshLinesOf(data, shape, iso, maxSegments = (typeof window !== 'undefined' && window.CelerisVolume && window.CelerisVolume.meshMaxSegments) || MESH_MAX_SEGMENTS, why = {}, style = 'triangles') {
    const M = typeof window !== 'undefined' && window.CelerisMapMesh;
    if (!M || !data) return null;
    let r;
    try { r = M.extract(data, shape, [0, 0, 0], iso * 255, {maxSegments, style}); }
    catch (e) { if (e instanceof RangeError) return null; throw e; }     // (arrays the browser could not allocate)
    if (r.over) { why.over = true; return null; }
    return Object.assign({seg: r.seg, n: r.n, ms: r.ms, style: r.style}, meshBoxOf(shape));
  }
  // the style a viewer's own lines of the whole shown grid are drawn in: the page's setting (mapmesh.js style(), the
  // model pages' Display > Density control), Automatic by the grid's cells (mapmesh.js autoStyle) - a whole map is a
  // large region (more than AUTO.cells: the grid contours) unless it is small. -> {style, setting}; a viewer without
  // mapmesh.js: triangles
  function meshStyleFor(shape) {
    const M = typeof window !== 'undefined' && window.CelerisMapMesh;
    if (!M || !M.autoStyle) return {style: 'triangles', setting: 'triangles'};
    const set = M.style();
    return {style: M.autoStyle(set, shape[0] * shape[1] * shape[2]), setting: M.styleOf(set)};
  }
  // lines made for the same data, level and grid ({cap, ok, n, over}) under a budget now cap: 'same' - kept as they are (a
  // failure: one try; over a budget: over a lower one too; made lines that fit), 'over' - made lines more than cap
  // (released, not made again), 'again' - over a lower budget than cap (made again). A low-end GPU measured (slow stills,
  // the budget lowered) and back does not extract the map again
  // lines made ({src | data, iso, shp | shape}) for the data, level and grid shown now: false - another map, level or grid
  // the threshold being dragged (state.levelLive: when the panel's slider or histogram last moved it; 0: not) -> ms to
  // wait before the map's mesh lines are made again (0: now). An extraction of a 256^3 map took ~0.2 s: made at every
  // step of a drag it held the view near 5 frames a second. Meanwhile the ray-marched mesh is drawn (as over the budget);
  // a level set any other way (typed, a command, undo, a script) and every export get the lines at once
  const MESH_SETTLE_MS = 250;
  function meshSettle(liveAt, now, quiet = MESH_SETTLE_MS) {
    return liveAt > 0 && now - liveAt < quiet ? quiet - (now - liveAt) : 0;
  }
  // (style given: the lines were made in it too - prev.sty; setting given: under that mesh style setting - prev.set)
  function meshFor(prev, data, iso, shape, style, setting) {
    return !!prev && !!data && (prev.src || prev.data) === data && prev.iso === iso && (prev.shp ?? prev.shape) === String(shape)
      && (style === undefined || prev.sty === style) && (setting === undefined || prev.set === setting);
  }
  function meshKeep(prev, cap) {
    if (prev.ok) return prev.n <= cap ? 'same' : 'over';
    return prev.over && cap > prev.cap ? 'again' : 'same';
  }
  // ambient occlusion and shadows by cone tracing the occupancy volume (also modelview.js's); needs occ, ext, ovox, reach,
  // cones, cut, depth, fwd
  const AO_GLSL = `
  ${LIGHT_GLSL}
  float occAt(vec3 p, float lod) {                // filled fraction about p (box units) at a cone width; cut away = empty
    vec3 q = p / ext + 0.5;
    if (any(lessThan(q, vec3(0.0))) || any(greaterThan(q, vec3(1.0)))) return 0.0;
    if (cut == 1 && dot(p, fwd) > depth) return 0.0;
    #ifdef CELERIS_OCC_MASK
    float mask = visibleOccupancy(p);
    if (mask <= 0.0) return 0.0;
    return mask * textureLod(occ, q, lod).r;
    #else
    return textureLod(occ, q, lod).r;
    #endif
  }
  float cone(vec3 p, vec3 dir, float tanA, float d0, float dmax, int n, float stepK) {   // how much a cone from p is blocked
    float a = 0.0, dd = d0;
    for (int i = 0; i < 40; i++) {
      if (i >= n || dd > dmax || a > 0.97) break;
      float w = max(2.0 * tanA * dd, ovox);
      a += (1.0 - a) * occAt(p + dir * dd, log2(w / ovox));
      dd += max(stepK * w, 0.5 * ovox);
    }
    return a;
  }
  float ambient(vec3 p, vec3 n) {                 // 1 = open sky, 0 = buried; cones at 0 and 50 degrees from n
    float s = n.z >= 0.0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), b = n.x * n.y * a;
    vec3 b1 = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), b2 = vec3(b, s + n.y * n.y * a, -n.y);
    if (aoStrength <= 0.0) return 1.0;
    float occl = cone(p, n, 0.42, 2.0 * ovox, reach, aoSteps, 0.75), wsum = 1.0;
    for (int k = 1; k < 24; k++) {
      if (k >= cones) break;
      float ph = cones <= 7 ? 6.2831853 * float(k - 1) / float(cones - 1) : 2.39996323 * float(k);
      float ct = cones <= 7 ? 0.643 : sqrt(1.0 - (float(k) - 0.5) / float(cones));
      vec3 dir = ct * n + sqrt(1.0 - ct * ct) * (cos(ph) * b1 + sin(ph) * b2);
      float weight = cones <= 7 ? 0.64 : 1.0;
      occl += weight * cone(p, dir, cones <= 7 ? 0.42 : 0.28, 2.0 * ovox, reach, aoSteps, 0.75); wsum += weight;
    }
    float ao = 1.0 - occl / wsum;
    return pow(max(ao * ao * (3.0 - 2.0 * ao), 0.02), aoStrength);
  }`;
  // colour maps of a colour volume (ramp below; cmap index, + 32 reversed): rdylbu and turbo (local resolution) and the
  // Studio's map colourings (studiomaps.js: radial, cylindrical, height, electrostatic - ChimeraX's palettes), each a
  // list of stops, low to high; 'regions': categories (a segmentation's region k = 8-bit value k: a hue per region, not
  // ranged). RAMPS = the stops for colour keys (turbo sampled from its polynomial)
  const PAL_STOPS = {rainbow: ['#ff0000', '#ffff00', '#00ff00', '#00ffff', '#0000ff'],
    redwhiteblue: ['#ff0000', '#ffffff', '#0000ff'], cyanmaroon: ['#008b8b', '#f2f2f2', '#800000'],
    viridis: ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725'],
    magma: ['#000004', '#1c1044', '#4f127b', '#812581', '#b5367a', '#e55964', '#fb8761', '#fec287', '#fcfdbf'],
    greys: ['#202020', '#f0f0f0']};
  const CMAPS = ['rdylbu', 'turbo', 'rainbow', 'redwhiteblue', 'viridis', 'magma', 'cyanmaroon', 'greys', 'regions'];
  const PAL_GLSL = Object.entries(PAL_STOPS).map(([name, st]) => {
    const v = c => `vec3(${[1, 3, 5].map(i => (parseInt(c.slice(i, i + 2), 16) / 255).toFixed(4)).join(', ')})`, n = st.length - 1;
    let b = `  vec3 pal_${name}(float t) { float x = t * ${n}.0;\n`;
    for (let i = 0; i < n; i++) b += i < n - 1 ? `    if (x < ${i + 1}.0) return mix(${v(st[i])}, ${v(st[i + 1])}, x - ${i}.0);\n` : `    return mix(${v(st[i])}, ${v(st[i + 1])}, clamp(x - ${i}.0, 0.0, 1.0));\n`;
    return b + '  }\n';
  }).join('');
  // a colour map's number for the shaders' cmap (name, name_r: reversed); unknown names: rdylbu
  function cmapIndex(name) {
    const s = String(name || 'rdylbu').toLowerCase(), rev = s.endsWith('_r'), k = CMAPS.indexOf(rev ? s.slice(0, -2) : s);
    return Math.max(0, k) + (rev && k >= 0 ? 32 : 0);
  }
  function turboRGB(x) {
    const r = [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943], g = [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
      b = [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973];
    const p = c => Math.max(0, Math.min(1, c.reduce((s, k, i) => s + k * x ** i, 0)));
    return '#' + [r, g, b].map(c => Math.round(255 * p(c)).toString(16).padStart(2, '0')).join('');
  }
  const RAMPS = Object.assign({rdylbu: ['#313695', '#4575b4', '#abd9e9', '#ffffbf', '#fdae61', '#d73027', '#a50026'],
    turbo: Array.from({length: 9}, (_, i) => turboRGB(i / 8))}, PAL_STOPS);
  const FS = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp sampler2D;
  in vec2 uv; out vec4 o;
  uniform sampler3D vol; uniform sampler3D col; uniform bool useCol; uniform sampler3D msk; uniform bool useMask;
  uniform sampler3D occ;
  uniform mat3 rot; uniform float dist; uniform float iso; uniform vec3 ext; uniform float aspect; uniform vec2 pan;
  uniform vec3 base; uniform vec3 bg; uniform float steps; uniform vec2 crange; uniform int cmap;
  uniform int cut; uniform float depth; uniform float zero;   // cut: 0 none, 1 cut open, 2 section; zero: density 0
  uniform int light;              // 0 simple, 1 soft (ambient occlusion), 2 full (+ the key light's shadows)
  uniform bool occOn;             // the occupancy volume exists (of this or an earlier level)
  uniform bool skip;              // ... and it was made at or below this level: empty blocks may be skipped
  uniform float skipLod; uniform float skipD;   // its mip level of 16-voxel blocks, the distance that is safe to skip
  uniform float ovox;             // one occupancy texel (level 0), in the box's units
  uniform float reach;            // how far the ambient cones look (about the particle's radius)
  uniform int cones; uniform int shSteps;       // fewer while the view moves
  uniform float specK; uniform float rimK; uniform int colorBy;   // style: specular, rim light, 0 colour / 1 by depth
  uniform vec3 front; uniform vec3 back; uniform vec2 dspan;      // depth colours, the particle's nearest depth, depth range
  uniform int dbg;                // 1: the ambient occlusion alone, in grey (tuning)
  uniform sampler3D mv0; uniform sampler3D mv1; uniform vec3 mcol[8]; uniform vec3 colA; uniform vec3 colB;
  uniform vec3 shellCol;          // the mask's shell (orange), or map A's in a difference
  uniform float mskLv;            // the mask's level (setMaskStyle; 0.5 in a difference: mk() is relative to A's level)
  uniform int mskSty;             // the mask drawn as 0 shell (see-through, stronger at grazing angles), 1 outline, 2 surface
  uniform float mskOp;            // its strength 0..1 (0.5: the shell as it always was)
  uniform vec3 ctr;               // the centre of rotation (box units; 0: the box's centre)
  uniform int mesh;               // 1: the surface as a mesh (where it crosses the voxel planes), see-through
  uniform bool mFront; uniform float mFrontB;   // the mesh's front layer only (meshLayers 'front'): lines within mFrontB of the first crossing
  uniform float salpha;           // the surface's opacity over the background (1: opaque)
  uniform float pxk;              // one screen pixel at distance 1 from the eye (box units)
  uniform float focal;            // the lens: the screen's half height at distance 1 is 1 / focal (1.8: 58 deg; fov)
  uniform vec4 dw0; uniform vec4 dw1; uniform float dc; uniform int lcol;   // linear: the change from channel 1, colour by it
  uniform vec3 warmC; uniform vec3 coolC;
  ${FIELD}
  vec3 fwd;
  ${AO_GLSL}
  vec4 mB(vec3 q) { return nmap > 4 ? textureLod(mv1, q, 0.0) : vec4(0.0); }
  vec3 mapCol(vec3 q, vec3 surf) {
    if (mmode == 3) {                             // linear: the surface colour, or by how the density changed here
      if (lcol == 0) return surf;
      float dv = dot(texture(mv0, q), dw0) + dot(mB(q), dw1) + dc;
      return dv >= 0.0 ? mix(surf, warmC, clamp(dv, 0.0, 1.0)) : mix(surf, coolC, clamp(-dv, 0.0, 1.0));
    }
    return mmode == 1 ? mix(colA, colB, mt) : mcol[fieldc(texture(mv0, q), mB(q))];
  }
  vec3 rdylbu(float t) {          // RdYlBu reversed: blue (finer) - yellow - red (coarser)
    const vec3 c0 = vec3(0.192, 0.212, 0.584), c1 = vec3(0.271, 0.459, 0.706), c2 = vec3(0.671, 0.851, 0.914);
    const vec3 c3 = vec3(1.0, 1.0, 0.749), c4 = vec3(0.992, 0.682, 0.380), c5 = vec3(0.843, 0.188, 0.153);
    const vec3 c6 = vec3(0.647, 0.0, 0.149);
    float x = t * 6.0;
    if (x < 1.0) return mix(c0, c1, x); if (x < 2.0) return mix(c1, c2, x - 1.0);
    if (x < 3.0) return mix(c2, c3, x - 2.0); if (x < 4.0) return mix(c3, c4, x - 3.0);
    if (x < 5.0) return mix(c4, c5, x - 4.0); return mix(c5, c6, x - 5.0);
  }
  vec3 turbo(float x) {           // Turbo (Mikhailov 2019, polynomial fit)
    const vec4 kr4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kg4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kb4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kr2 = vec2(-152.94239396, 59.28637943), kg2 = vec2(4.27729857, 2.82956604);
    const vec2 kb2 = vec2(-89.90310912, 27.34824973);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
    return vec3(dot(v4, kr4) + dot(v2, kr2), dot(v4, kg4) + dot(v2, kg2), dot(v4, kb4) + dot(v2, kb2));
  }
${PAL_GLSL}  vec3 regionHue(float c) {      // a region's colour (8-bit value k: golden-angle hues, two lightnesses)
    float k = floor(c * 255.0 + 0.5); if (k < 0.5) return vec3(0.75); if (k > 254.5) return vec3(0.32, 0.88, 0.30);   // (255: selected)
    vec3 p = abs(fract(fract(k * 0.618034) + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    float v = mod(k, 2.0) < 0.5 ? 0.93 : 0.78;
    return v * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), 0.58);
  }
  vec3 ramp(float c) {            // c: the colour volume (0..1 of its range) -> the shown range -> the colour map
    int k = cmap >= 32 ? cmap - 32 : cmap;
    if (k == 8) return regionHue(c);
    float w = crange.y - crange.x;                // (a range given high to low: the colours run the other way)
    float t = clamp((c - crange.x) / (abs(w) < 1e-4 ? (w < 0.0 ? -1e-4 : 1e-4) : w), 0.0, 1.0);
    if (cmap >= 32) t = 1.0 - t;
    if (k == 1) return turbo(t); if (k == 2) return pal_rainbow(t); if (k == 3) return pal_redwhiteblue(t);
    if (k == 4) return pal_viridis(t); if (k == 5) return pal_magma(t); if (k == 6) return pal_cyanmaroon(t);
    if (k == 7) return pal_greys(t);
    return rdylbu(t);
  }
  float d(vec3 q) { return nmap > 0 ? fieldv(textureLod(mv0, q, 0.0), mB(q)) : textureLod(vol, q, 0.0).r; }
  float mk(vec3 q) { return nmap > 0 ? 0.5 + textureLod(mv0, q, 0.0).x - lv0.x : textureLod(msk, q, 0.0).r; }
  vec3 mkGrad(vec3 q, vec3 e) {   // the mask's gradient, per box unit
    return vec3(mk(q + vec3(e.x, 0, 0)) - mk(q - vec3(e.x, 0, 0)), mk(q + vec3(0, e.y, 0)) - mk(q - vec3(0, e.y, 0)),
                mk(q + vec3(0, 0, e.z)) - mk(q - vec3(0, 0, e.z))) / (2.0 * e * ext);
  }
  vec3 shellOver(vec3 rgb, vec3 q, vec3 rd, vec3 e) {   // the mask's surface over what lies behind it, see-through
    vec3 g = vec3(mk(q + vec3(e.x, 0, 0)) - mk(q - vec3(e.x, 0, 0)), mk(q + vec3(0, e.y, 0)) - mk(q - vec3(0, e.y, 0)),
                  mk(q + vec3(0, 0, e.z)) - mk(q - vec3(0, 0, e.z)));
    vec3 n = normalize(g / ext + 1e-9);
    if (mskSty == 2) {                               // surface: one opacity, lit from the front so its shape reads
      vec3 L = normalize(rot * vec3(0.4, 0.6, 1.0));
      return mix(rgb, shellCol * (0.62 + 0.38 * abs(dot(n, L))), mskOp);
    }
    float f = 1.0 - abs(dot(n, rd));
    return mix(rgb, shellCol, min((0.12 + 0.55 * f * f) * (2.0 * mskOp), 1.0));
  }
  // outline: the ray's largest mask value (refined between the samples either side of the largest sample). Its level
  // contour across the screen is the silhouette of the mask's level surface, so the line is where it is within about
  // a pixel of the level (in screen pixels by fwidth, as the section's lines). An earlier rule - (level - m) / |grad m|
  // at the refined point - filled the inside of a hard-edged mask: the refinement settled on its edge, where m is near
  // any level
  float maskMax(vec3 ro, vec3 rd, float mx, float tx, float dt) {
    float a = tx - dt, b = tx + dt;
    for (int k = 0; k < 6; k++) {
      float m1 = a + (b - a) / 3.0, m2 = b - (b - a) / 3.0;
      if (mk((ro + rd * m1) / ext + 0.5) < mk((ro + rd * m2) / ext + 0.5)) a = m1; else b = m2;
    }
    return max(mx, mk((ro + rd * (0.5 * (a + b))) / ext + 0.5));
  }
  void main() {
    vec3 ro = ctr + rot * vec3(-pan.x, -pan.y, dist);
    vec3 rd = normalize(rot * vec3(uv.x * aspect, uv.y, -focal));
    fwd = rot * vec3(0.0, 0.0, 1.0);                // towards the viewer: the cut keeps what lies behind depth
    vec3 lo = -ext * 0.5, hi = ext * 0.5;
    vec3 inv = 1.0 / rd;
    vec3 t0 = (lo - ro) * inv, t1 = (hi - ro) * inv;
    vec3 tmin = min(t0, t1), tmax = max(t0, t1);
    float tn = max(max(tmin.x, tmin.y), tmin.z), tf = min(min(tmax.x, tmax.y), tmax.z);
    if (tf < max(tn, 0.0)) { o = vec4(bg, 1.0); return; }
    tn = max(tn, 0.0);
    vec3 e = 1.0 / vec3(nmap > 0 ? textureSize(mv0, 0) : textureSize(vol, 0));
    const float zd = 0.5;                           // depth code: (t - dist + 1) / 2, 1 = nothing (the background)
    bool capped = false;
    if (cut > 0) {
      float tc = (depth + dot(ctr, fwd) - dot(ro, fwd)) / dot(rd, fwd);
      if (cut == 2) {                                  // the section: density in grey, outlines of surface and mask
        if (tc < tn || tc > tf) { o = vec4(bg, 1.0); return; }
        vec3 q = (ro + rd * tc) / ext + 0.5;
        float v = d(q);
        vec3 rgb = vec3(clamp((v - zero) / max(1.6 * (iso - zero), 1e-4), 0.0, 1.0));
        if (useCol && v >= iso) rgb = mix(rgb, ramp(texture(col, q).r), 0.55);
        float w = abs(v - iso) / max(fwidth(v), 1e-6);
        rgb = mix(vec3(0.33, 0.62, 1.0), rgb, clamp(w - 0.5, 0.0, 1.0));
        if (useMask) { float m = mk(q); rgb = mix(shellCol, rgb, clamp(abs(m - mskLv) / max(fwidth(m), 1e-6) - 0.5, 0.0, 1.0)); }
        o = vec4(pow(rgb, vec3(1.0 / 1.1)), clamp((tc - dist + 1.0) * zd, 0.0, 0.99)); return;
      }
      if (tc > tn) { tn = tc; capped = true; }         // cut open: start at the plane
      if (tn > tf) { o = vec4(bg, 1.0); return; }
    }
    float dt = length(ext) / steps;
    float t = tn; bool hit = false; float tm = -1.0, tf0 = -1.0;
    float pm = capped ? mk((ro + rd * tn) / ext + 0.5) : 0.0;     // cut inside the mask: its next crossing only
    bool sk = skip && !useMask;
    bool mLine = useMask && mskSty == 1; float mx = -1.0, tx = 0.0;   // outline: the largest mask value along the ray
    bool inside = false, mhit = false;
    vec3 gsz = vec3(nmap > 0 ? textureSize(mv0, 0) : textureSize(vol, 0));
    for (int i = 0; i < 2048; i++) {
      if (t > tf) break;
      vec3 q = (ro + rd * t) / ext + 0.5;
      if (sk && !inside && textureLod(occ, q, skipLod).g == 0.0) { t += skipD; continue; }   // nothing at the level near here
      if (mLine) { float m = mk(q); if (m > mx) { mx = m; tx = t; } }
      else if (useMask && tm < 0.0) { float m = mk(q); if (m >= mskLv && pm < mskLv) tm = t; pm = m; }
      bool above = d(q) >= iso;
      if (above && mesh == 0) { hit = true; break; }
      if (mesh == 1 && above != inside && i > 0) {  // a crossing (in or out): on a voxel plane, a mesh line
        float a = t - dt, b = t;
        for (int k = 0; k < 6; k++) { float m = 0.5 * (a + b); if ((d((ro + rd * m) / ext + 0.5) >= iso) == above) b = m; else a = m; }
        if (mFront) { if (tf0 < 0.0) tf0 = b; else if (b - tf0 > mFrontB) break; }   // past the front layer: nothing more
        vec3 gq = abs(fract(((ro + rd * b) / ext + 0.5) * gsz) - 0.5);   // 0.5 on the planes between voxels
        float lw = clamp(0.7 * b * pxk * max(max(gsz.x, gsz.y), gsz.z), 0.012, 0.08);   // about 1.4 px wide
        if (max(max(gq.x, gq.y), gq.z) > 0.5 - lw) { hit = true; mhit = true; t = b; break; }
      }
      inside = above;
      t += dt;
    }
    // the outline's line strength: the largest value's level contour on the screen
    // (fwidth outside any branch: every pixel of the quad has its value; a ray without mask keeps 0)
    float mxr = mLine && mx > 0.0 ? maskMax(ro, rd, mx, tx, dt) : max(mx, 0.0);
    float lr = mLine ? 1.0 - smoothstep(0.6, 1.6, abs(mxr - mskLv) / max(fwidth(mxr), 1e-6)) : 0.0;
    float mk2 = min(2.0 * mskOp, 1.0), ml = lr * mk2;
    if (!hit) {
      vec3 rgb = bg; float z = 1.0;
      if (tm >= 0.0) { rgb = shellOver(rgb, (ro + rd * tm) / ext + 0.5, rd, e); z = clamp((tm - dist + 1.0) * zd, 0.0, 0.99); }
      // the line over the background: its core (lr > 0.5) covered, at the mesh lines' far code 0.992 (no silhouette
      // step: no black edges with outlines on) and in its own colour; the faint tail only blended into the shown background, so
      // white / transparent images get a clean line, not a halo of the view's background
      // (below 50 % opacity the covered core is narrower, never darkened: a saved image composites it opaque, so a core
      // mixed with the view's background came out olive on white)
      if (lr > 1.0 - 0.5 * mk2) { rgb = shellCol; z = 0.992; } else if (ml > 0.0) rgb = mix(rgb, shellCol, ml);
      o = vec4(rgb, z); return;
    }
    vec3 L = normalize(rot * (customLight || lightParams.w > 0.5 ? keyDir : vec3(0.4, 0.6, 1.0)));
    vec3 V = -rd;
    vec3 rgb;
    float dc = clamp((t - dspan.x) / max(dspan.y, 1e-4), 0.0, 1.0);
    vec3 surf = colorBy == 1 ? mix(front, back, dc * dc * (3.0 - 2.0 * dc)) : base;
    if (mhit) {                                        // a mesh line: flat colour, lit from the front either side
      vec3 q = (ro + rd * t) / ext + 0.5;
      vec3 g = vec3(d(q + vec3(e.x, 0, 0)) - d(q - vec3(e.x, 0, 0)), d(q + vec3(0, e.y, 0)) - d(q - vec3(0, e.y, 0)),
                    d(q + vec3(0, 0, e.z)) - d(q - vec3(0, 0, e.z)));
      vec3 n = normalize(g / ext + 1e-9);
      vec3 c = useCol ? ramp(texture(col, q).r) : nmap > 0 ? mapCol(q, surf) : mix(surf, vec3(0.30, 0.56, 1.0), 0.6);   // bluer
      rgb = c * (0.55 + 0.5 * abs(dot(n, V)));
    } else if (capped && t == tn) {                    // inside the density at the plane: the cut face, flat
      vec3 q = (ro + rd * t) / ext + 0.5;
      vec3 c = useCol ? ramp(texture(col, q).r) : nmap > 0 ? mapCol(q, surf) : surf;
      rgb = c * (light == 0 ? 0.30 + 0.45 * max(dot(fwd, L), 0.0) : 0.42 + 0.40 * max(dot(fwd, L), 0.0));
    } else {
      float a = t - dt, b = t;                     // refine the crossing
      for (int k = 0; k < 6; k++) { float m = 0.5 * (a + b); if (d((ro + rd * m) / ext + 0.5) >= iso) b = m; else a = m; }
      t = b;
      vec3 q = (ro + rd * b) / ext + 0.5;
      vec3 g = vec3(d(q + vec3(e.x, 0, 0)) - d(q - vec3(e.x, 0, 0)), d(q + vec3(0, e.y, 0)) - d(q - vec3(0, e.y, 0)),
                    d(q + vec3(0, 0, e.z)) - d(q - vec3(0, 0, e.z)));
      vec3 n = -normalize(g / ext + 1e-9);
      float diff = max(dot(n, L), 0.0), fill = max(dot(n, V), 0.0);
      float spec = pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
      vec3 qi = clamp(q + n * e * 1.2 * -1.0, 0.0, 1.0);    // just inside the density
      vec3 c = useCol ? ramp(texture(col, qi).r) : nmap > 0 ? mapCol(qi, surf) : surf;
      if (light == 0 || !occOn) {
        rgb = c * (0.22 * lightParams.x + 0.62 * lightParams.y * diff + 0.22 * fill) + vec3(0.35 * specK * lightParams.z) * spec;
      } else {
        vec3 p = ro + rd * b;
        float ao = ambient(p, n);
        vec3 K = normalize(rot * keyDir);   // camera-relative key light
        float kd = max(dot(n, K), 0.0);                   // is upper left), so its shadows show
        float ks = pow(max(dot(n, normalize(K + V)), 0.0), 40.0);
        float sh = 1.0;
        if (light == 1) {                          // soft: mostly ambient, a mild key light
          rgb = c * (lightParams.x * (0.10 + 0.78 * ao) + lightParams.y * 0.30 * kd * (0.4 + 0.6 * ao)) + vec3(0.16 * specK * lightParams.z) * ks * ao;
        } else {                                   // full: the key light casts shadows
          sh = kd > 0.0 && shadowStrength > 0.0 ? 1.0 - shadowStrength * cone(p + n * ovox, K, 0.1 * shadowSoftness, 1.5 * ovox, 2.0, shSteps, 1.0) : 1.0;
          rgb = c * (lightParams.x * (0.08 + 0.50 * ao) + lightParams.y * 0.80 * kd * sh) + vec3(0.32 * specK * lightParams.z) * ks * sh;
        }
        if (dbg == 1) rgb = vec3(ao);
        if (dbg == 2) rgb = vec3(sh);
      }
      rgb += rimK * pow(1.0 - fill, 3.0) * mix(vec3(1.0), front, 0.5);
    }
    if (tm >= 0.0 && tm < t) rgb = shellOver(rgb, (ro + rd * tm) / ext + 0.5, rd, e);
    if (ml > 0.0) rgb = mix(rgb, shellCol, ml);
    // (a mesh line keeps the far depth code MESH_CODE: covered, yet no step against the background or the lines behind
    // it, so the screen pass draws no outline around every line)
    o = vec4(pow(max(rgb, 0.0), vec3(1.0 / 1.1)), mhit ? 0.992 : clamp((t - dist + 1.0) * zd, 0.0, 0.99));
  }`;
  // occupancy: one layer of the 2^3-block filled fraction in R (f = 1: the voxel itself, small maps) and in G whether any
  // voxel of the block is filled (the empty-space skip reads G: a max, never averaged away)
  const FS_OCC = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D vol; uniform int layer; uniform int f; uniform float iso;
  uniform sampler3D mv0; uniform sampler3D mv1;
  ${FIELD}
  out vec4 o;
  bool inside(ivec3 c) {
    return nmap > 0 ? fieldv(texelFetch(mv0, c, 0), nmap > 4 ? texelFetch(mv1, c, 0) : vec4(0.0)) >= 0.5 : texelFetch(vol, c, 0).r >= iso;
  }
  void main() {
    ivec3 n = (nmap > 0 ? textureSize(mv0, 0) : textureSize(vol, 0)) - 1;
    ivec3 b = ivec3(ivec2(gl_FragCoord.xy), layer) * f;
    float s = 0.0;
    for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++)
      if (x < f && y < f && z < f) s += inside(min(b + ivec3(x, y, z), n)) ? 1.0 : 0.0;
    o = vec4(s / float(f * f * f), s > 0.0 ? 1.0 : 0.0, 0.0, 1.0);
  }`;
  // the occupancy's mip levels, one layer of level L + 1 from level L (the texture's base level while drawn): R the mean fill,
  // G the max. Every source texel counts (the last texel of an odd size joins the last block): generateMipmap's box filter
  // dropped them on NVIDIA through ANGLE Vulkan (a 92-voxel map's 11 -> 5 level read 0 everywhere) and the skip then passed
  // over small blobs - a fragment's map, ions, waters - as empty.
  const FS_OMIP = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D src; uniform int layer;
  out vec4 o;
  void main() {
    ivec3 ns = textureSize(src, 0), nd = max(ns / 2, ivec3(1));
    ivec3 c = ivec3(ivec2(gl_FragCoord.xy), layer);
    ivec3 lo = min(c * 2, ns - 1), hi = lo + 2;
    if (c.x == nd.x - 1) hi.x = ns.x;
    if (c.y == nd.y - 1) hi.y = ns.y;
    if (c.z == nd.z - 1) hi.z = ns.z;
    hi = min(hi, ns);
    float s = 0.0, m = 0.0, k = 0.0;
    for (int z = 0; z < 3; z++) for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) {
      ivec3 q = lo + ivec3(x, y, z);
      if (any(greaterThanEqual(q, hi))) continue;
      vec2 v = texelFetch(src, q, 0).rg;
      s += v.r; m = max(m, v.g); k += 1.0;
    }
    o = vec4(s / max(k, 1.0), m, 0.0, 1.0);
  }`;
  // the screen pass: silhouette edges where the depth steps, the background swapped or made transparent
  const FS_POST = `#version 300 es
  precision highp float; precision highp sampler2D;   // (float reads at full precision: lowp is the sampler default)
  uniform sampler2D scene; uniform bool outline; uniform float ow; uniform float jump; uniform vec3 ocol; uniform float otint;
  uniform int bgMode; uniform vec3 bgOut; uniform bool antialias;  // 0 as drawn, 1 this colour, 2 transparent
  // the Studio's fog (both renderers alike: per pixel from its depth code, so a traced picture fades as the regular one
  // and gains no noise): depth fog fogD (start, end: depth behind the centre of rotation, box units; density; falloff 0
  // linear, 1 smooth, 2 exp) toward fogDC; focus fog fogF (centre, box units; radius) fogF2 (softness, strength, fade 0
  // background 1 desaturate 2 transparent) toward fogFC. pcam: the camera (rot, centre, pan, eye distance, focal, aspect).
  // bloom: a glow about highlights; bgGrad: the background from bgBot (bottom) to sceneBg (top)
  uniform bool fogOn; uniform vec4 fogD; uniform vec3 fogDC; uniform vec4 fogF; uniform vec4 fogF2; uniform vec3 fogFC;
  uniform bool fogDBack;   // depth fog without a colour of its own: toward the backdrop as drawn (a gradient's at that height)
  uniform mat3 prot; uniform vec3 pctr; uniform vec2 ppan; uniform vec3 pcam;
  uniform float bloom; uniform bool bgGrad; uniform vec3 bgBot;
  // the bloom's light (FS_BLOOM_*, bloomPass), linear: the source at the picture's size x
  // bloomW.x + the half-size level (bloomTex, read with a 3 x 3 tent) x bloomW.y; bloomOn false (its programs still
  // compiling) - no glow yet
  uniform sampler2D bloomTex; uniform sampler2D bloomSrc; uniform bool bloomOn; uniform float bloomGain; uniform vec2 bloomW;
  uniform vec4 lens; // strength, focus depth, sharp range, uniform blur (CSS pixels)
  uniform float lensRamp; // depth over which the blur grows to its full size beyond the sharp range (focusLens)
  uniform vec3 lensCam;   // focal length, aspect, the eye's distance: the depth code (distance along the pixel's ray) -> axial depth
  uniform vec4 grade; // fog, fog start, exposure, contrast
  uniform float saturation; uniform vec3 sceneBg; uniform float pixelScale; uniform int lensSamples;
  uniform sampler2D tracedImage; uniform bool traced; uniform float traceExposure; uniform float surfaceOpacity;
  uniform bool traceOver;   // the traced image over the regular picture by its coverage (Place molecules), not instead of it
  uniform float traceMix;   // 0 the regular picture .. 1 the traced one: the first samples are noise, so it fades in
  uniform int toneMode;     // the traced radiance to the screen: 0 exponential (1 - e^-x, before rt-quality), 1 filmic, 2 agx, 3 neutral
  uniform sampler2D tracedAux; uniform float auxN;   // the traced first hits' depth code (sum over auxN samples; 0: none)
  uniform sampler2D meshLines; uniform bool useMesh; // the mesh's lines (premultiplied), over the picture shown
  uniform sampler2D meshDepth;                       // their depth code (R; 1: none)
  uniform sampler2D sceneAux; uniform bool useAux;   // a page scene's fades per pixel (modelview.js FS_COMP oaux; fadeOutline)
  out vec4 o;
  // dither (a traced view with the volumetric media): +-1 of 255 triangular noise per pixel before the 8-bit picture -
  // a haze's smooth gradients came out in visible steps (contours); off, the picture is as before
  uniform bool dither;
  vec4 dithered(vec4 c) {
    if (!dither) return c;
    uvec2 q = uvec2(gl_FragCoord.xy); uint h = q.x * 0x8da6b343u ^ q.y * 0xd8163841u; h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    float n = (float(h & 0xffffu) + float(h >> 16)) / 65535.0 - 1.0;
    c.rgb = max(c.rgb + n / 255.0 * c.a, 0.0);
    return c;
  }
  // filmic: linear up to 0.8, then a soft shoulder to 1 applied to the largest channel and the colour scaled with it, so
  // hue and saturation stay (a matte surface lit at about 1 shows its own colour); gamma 2.2 as the colours were decoded
  // agx (soft highlights): the luminance rolled off smoothly (extended Reinhard, white at 2) and the highlights going to white;
  // neutral: no curve (clipped at 1)
  vec3 toneMap(vec3 x) {
    if (toneMode == 0) return pow(vec3(1.0)-exp(-x),vec3(1.0/2.2));
    if (toneMode == 3) return pow(clamp(x, 0.0, 1.0), vec3(1.0/2.2));
    if (toneMode == 2) {
      float l = max(dot(x, vec3(0.2126, 0.7152, 0.0722)), 1e-6), m = l * (1.0 + l / 4.0) / (1.0 + l);
      vec3 c = x * (m / l);
      c = mix(c, vec3(m), smoothstep(0.55, 1.0, m) * 0.6);
      return pow(clamp(c, 0.0, 1.0), vec3(1.0/2.2));
    }
    float m = max(max(x.r, x.g), x.b);
    if (m > 0.8) x *= (0.8 + 0.2 * (1.0 - exp(-(m - 0.8) / 0.2))) / m;
    return pow(clamp(x, 0.0, 1.0), vec3(1.0/2.2));
  }
  // the depth code under a pixel: the traced picture's own (antialiased, the samples' mean) when it is shown
  float depthAt(ivec2 p) {
    float d = texelFetch(scene,p,0).a;
    return traced && !traceOver && auxN > 0.0 ? mix(d, texelFetch(tracedAux,p,0).w/auxN, traceMix) : d;
  }
  // the surfaces' coverage of a pixel (the regular picture's by its depth code, the traced one's own)
  float baseCover(ivec2 p) {
    float own=depthAt(p)>0.995 ? 0.0 : surfaceOpacity;
    return traced && !traceOver ? mix(own,texelFetch(tracedImage,p,0).a,traceMix) : own;
  }
  vec4 lineAt(ivec2 p) { return texelFetch(meshLines,p,0); }
  // one depth code in the screen pass: the distance along the pixel's ray less the eye's distance (the surfaces' - ray
  // march, model composite, tracer). The mesh's lines are rasterised and store their axial depth: taken to the ray's
  // here, where the two are combined (sceneAt), so the lens (axialOf), fog and outlines read one code. axialK: the axial
  // depth per unit of ray distance at pixel p (1 on the view's axis)
  float axialK(ivec2 p) {
    vec2 uv = (vec2(p) + 0.5) / vec2(textureSize(scene, 0)) * 2.0 - 1.0;
    float f = lensCam.x; return f / length(vec3(uv.x * lensCam.y, uv.y, f));
  }
  float lineCode(ivec2 p) {
    float a = texelFetch(meshDepth,p,0).r; if (a >= 0.99) return a;
    return clamp(((2.0 * a - 1.0 + lensCam.z) / axialK(p) - lensCam.z + 1.0) * 0.5, 0.0, 0.99);
  }
  vec4 sceneAt(ivec2 p) {
    vec4 s=texelFetch(scene,p,0);
    if(traced){vec4 t=texelFetch(tracedImage,p,0);vec3 linear=t.rgb/max(t.a,0.0001);
      vec3 tone=toneMap(linear*exp2(traceExposure));
      float k=traceOver ? clamp(t.a,0.0,1.0)*traceMix : traceMix;
      s.rgb=mix(s.rgb,tone,k); s.a=depthAt(p);}
    // the mesh's lines over it, before grading and the lens (they are part of the picture): the colour of the two by
    // their coverages (un-premultiplied: coverageAt gives the sum), a line's own depth where its core is (fog, depth of
    // field); outlines read depthAt - the surfaces' alone
    if(useMesh){vec4 l=lineAt(p);
      if(traced) l.rgb*=exp2(traceExposure);          // (traced: the screen pass's exposure is off - the tone map has it)
      if(l.a>0.0){float c0=baseCover(p),C=l.a+c0*(1.0-l.a);
        s.rgb=(l.rgb+s.rgb*c0*(1.0-l.a))/max(C,0.0001);
        s.a=min(lineCode(p), c0>0.5 ? s.a : 1.0);}}       // (a soft edge too: else fogged as the background)
    return s;
  }
  float coverageAt(ivec2 p, float depth) {
    float c=baseCover(p);
    return useMesh ? c+lineAt(p).a*(1.0-c) : c;
  }
  float luminance(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
  vec3 smoothEdge(vec2 uv, vec3 centre) {
    vec2 px = 1.0 / vec2(textureSize(scene, 0));
    float nw = luminance(texture(scene, uv + vec2(-1,1)*px).rgb), ne = luminance(texture(scene, uv + vec2(1,1)*px).rgb);
    float sw = luminance(texture(scene, uv + vec2(-1,-1)*px).rgb), se = luminance(texture(scene, uv + vec2(1,-1)*px).rgb);
    float lm = luminance(centre), mn = min(lm,min(min(nw,ne),min(sw,se))), mx = max(lm,max(max(nw,ne),max(sw,se)));
    if (mx-mn < max(0.04,0.12*mx)) return centre;
    vec2 d = vec2(-((nw+ne)-(sw+se)),(nw+sw)-(ne+se));
    float reduction = max((nw+ne+sw+se)*0.03125,1.0/128.0);
    d = clamp(d/(min(abs(d.x),abs(d.y))+reduction),vec2(-8),vec2(8))*px;
    vec3 a = 0.5*(texture(scene,uv+d*(1.0/3.0-0.5)).rgb+texture(scene,uv+d*(2.0/3.0-0.5)).rgb);
    vec3 b = a*0.5+0.25*(texture(scene,uv-d*0.5).rgb+texture(scene,uv+d*0.5).rgb);
    float lb = luminance(b);
    return lb < mn || lb > mx ? a : b;
  }
  const ivec2 D[8] = ivec2[8](ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1), ivec2(-1, 0), ivec2(1, 0), ivec2(-1, 1), ivec2(0, 1), ivec2(1, 1));
  // An outline where the depth steps: a pixel lies behind its neighbour by more than the surface's own slope explains
  // (the depth's second difference across the pixel - a steep but continuous surface, a map's flank seen at a grazing
  // angle, drew a second line inside every silhouette with the first difference) and the nearer part is at least ~3 px
  // across (the lines of a mesh, and specks, are not outlined: they drew a black grid over Studio's map meshes). A true
  // step of Δ gives Δ / 2 here: the same strength as the first difference's Δ against jump .. 2 jump before.
  // the far code 0.992 of a mesh line (FS, modelview FS_COMP: 253 / 255; real surfaces end at 0.99) is never a step:
  // a line's pixel draws no outline and counts as the background for its neighbours, at any sensitivity
  bool meshCode(float d) { return abs(d - 0.99216) < 0.0015; }
  float depthAtO(ivec2 p) { float d = depthAt(p); return meshCode(d) ? 1.0 : d; }
  float edgeAt(ivec2 c, float depth) {
    float e = 0.0;
    ivec2 mx = textureSize(scene, 0) - 1;
    if (meshCode(depth)) return 0.0;
    int wide = int(ceil(2.0 * max(1.0, pixelScale)));
    if (outline) {
      for (int k = 1; k <= 12; k++) {
        float wk = clamp(ow - float(k) + 1.0, 0.0, 1.0);
        if (wk <= 0.0) break;
        for (int j = 0; j < 8; j++) {
          float dn = depthAtO(clamp(c + D[j] * k, ivec2(0), mx)), dw = depthAtO(clamp(c + D[j] * (k + wide), ivec2(0), mx));
          float dm = depthAtO(clamp(c - D[j] * k, ivec2(0), mx));
          float s2 = depth - 0.5 * (max(dn, dw) + dm);
          e = max(e, wk * smoothstep(0.5 * jump, jump, s2));
        }
      }
    }
    return e;
  }
  vec3 bgAt(float y) { return bgGrad ? mix(bgBot, sceneBg, clamp(y, 0.0, 1.0)) : sceneBg; }
  // the fog at pixel q with depth code a: depth fog toward fogDC (rgb) and its amount (w) in dfog; focus fog's amount
  // returned (its colour and fade: fogged)
  vec4 dfog;
  float fogAt(ivec2 q, float a) {
    dfog = vec4(0.0);
    if (a >= 0.999) return 0.0;
    vec2 sz = vec2(textureSize(scene, 0)), uv = (vec2(q) + 0.5) / sz * 2.0 - 1.0;
    vec3 dir = normalize(prot * vec3(uv.x * pcam.z, uv.y, -pcam.y));
    vec3 eye = pctr + prot * vec3(-ppan.x, -ppan.y, pcam.x);
    vec3 P = eye + dir * (2.0 * a - 1.0 + pcam.x);
    if (fogD.z > 0.0) {
      float depth = -dot(P - pctr, prot * vec3(0, 0, 1));
      float t = clamp((depth - fogD.x) / max(fogD.y - fogD.x, 1e-5), 0.0, 1.0);
      float f = fogD.w < 0.5 ? t : fogD.w < 1.5 ? t * t * (3.0 - 2.0 * t) : (1.0 - exp(-3.0 * t)) / (1.0 - exp(-3.0));
      dfog = vec4(fogDC, fogD.z * f);
    }
    if (fogF2.y <= 0.0) return 0.0;
    return fogF2.y * smoothstep(fogF.w, fogF.w + fogF2.x, length(P - fogF.xyz));
  }
  // exposure, contrast, saturation and the depth haze of a colour at depth code a (the screen pass's grading)
  vec3 graded(vec3 col, float a, vec3 backdrop) {
    col *= exp2(grade.z);
    col = (col-0.5)*grade.w+0.5;
    col = mix(vec3(luminance(col)), col, saturation);
    float haze = grade.x * smoothstep(0.0, 1.0, clamp((2.0*a-1.0-grade.y)/max(1.0-grade.y,0.0001),0.0,1.0));
    return mix(clamp(col,0.0,1.0), backdrop, haze);
  }
  // the nearest depth within the outline's width about c: the surface an outline there belongs to
  float nearDepth(ivec2 c) {
    ivec2 mx = textureSize(scene, 0) - 1;
    float best = 2.0; int r = int(ceil(max(1.0, ow)));
    for (int k = 1; k <= 4; k++) {
      if (k > r) break;
      for (int j = 0; j < 8; j++) best = min(best, depthAtO(clamp(c + D[j] * k, ivec2(0), mx)));
    }
    return best;
  }
  vec3 fogged(vec3 col, float ff) {
    col = mix(col, dfog.rgb, dfog.w);
    if (ff <= 0.0) return col;
    if (fogF2.z > 0.5 && fogF2.z < 1.5) { float l = dot(col, vec3(0.2126, 0.7152, 0.0722)); return mix(col, mix(mix(vec3(l), col, 0.3), fogFC, 0.35), ff); }   // (greyer and lighter, a trace of its colour kept)
    return mix(col, fogFC, ff);
  }
  // an outline faded as the surface it outlines (useAux: a page scene - modelview.js - faded that surface toward the
  // background in its own pass, by its depth cue or as the context about a residue in focus; otherwise
  // faded residues keep full black outlines). f at the surface's pixel: x depth cue, y the context's share of the background,
  // z its grey, w its own depth fade - the scene's colour = mix(grey(c, z), bg, 1 - (1 - y)(1 - max(x, w))). A traced
  // picture greys and tints its context in the albedo (y, z) and fogs by coverage (x; no w): its colour near holds y only.
  // The line (set colour O0, tinted toward 0.38 x the surface's unfaded colour by otint) goes the same way:
  // mix(mix(grey(O0), 0.38 grey(near unfaded), otint), bg, F)
  vec3 fadeOutline(vec3 near, ivec2 q) {
    vec4 f = texelFetch(sceneAux, q, 0);
    float k = traced && !traceOver ? traceMix : 0.0;
    float F = 1.0 - (1.0 - f.y) * (1.0 - max(f.x, f.w * (1.0 - k)));      // the line's fade
    float Fn = mix(F, f.y, k);                                              // the fade already in near's colour
    vec3 B = sceneBg, O0 = mix(ocol, vec3(dot(ocol, vec3(0.299, 0.587, 0.114))), f.z);
    vec3 nu = Fn < 0.999 ? max((near - Fn * B) / (1.0 - Fn), 0.0) : B;   // near's colour before the fade (greyed)
    return clamp(mix(mix(O0, 0.38 * nu, otint), B, F), 0.0, 1.0);
  }
  // the outline's colour: the set one, or (otint > 0, outlineTint) toward the darkened colour of the nearest surface beside
  // the pixel - the one whose silhouette it is - so a line reads as the object's own edge, not a black stroke
  vec3 outlineColour(ivec2 c) {
    if (otint <= 0.0 && !useAux) return ocol;
    ivec2 mx = textureSize(scene, 0) - 1;
    float best = 2.0; vec3 near = ocol; ivec2 qn = c;
    int r = int(ceil(max(1.0, ow)));
    for (int k = 1; k <= 4; k++) {
      if (k > r) break;
      for (int j = 0; j < 8; j++) { ivec2 q = clamp(c + D[j] * k, ivec2(0), mx); float d = depthAtO(q); if (d < best) { best = d; qn = q; } }
    }
    if (best < 2.0) near = sceneAt(qn).rgb;
    if (useAux) return fadeOutline(near, qn);
    return mix(ocol, near * 0.38, otint);
  }
  // the blur's radius (CSS px) of a pixel at depth code a: none within the sharp depth about the focus plane, growing over
  // lensRamp beyond it (focusLens), at least the uniform blur
  // the depth code holds the distance along the pixel's ray less the eye's distance; the focus plane (focusLens) is a
  // plane across the view: compared in axial depth (a picked point off the axis was 26 A off its own plane before)
  float axialOf(float a, ivec2 p) { return (2.0 * a - 1.0 + lensCam.z) * axialK(p) - lensCam.z; }
  float cocOf(float a, ivec2 p) { return max(lens.w, lens.x * 12.0 * smoothstep(lens.z, lens.z + lensRamp, abs(axialOf(a, p) - lens.y))); }
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy), mx = textureSize(scene, 0) - 1;
    vec4 s = sceneAt(c);
    float coverCentre=coverageAt(c,s.a);
    float e = edgeAt(c, s.a);
    vec3 ocolC = e > 0.0 ? outlineColour(c) : ocol;
    bool bgpx = coverCentre < 0.0001;
    float gy = gl_FragCoord.y / float(textureSize(scene, 0).y);
    vec3 rgb = bgpx && bgMode == 1 ? bgOut : bgpx && bgGrad && bgMode == 0 ? bgAt(gy) : s.rgb;
    float lineA = useMesh ? lineAt(c).a : 0.0;
    if (antialias && (!traced || traceMix<=0.0) && surfaceOpacity==1.0 && !bgpx && lineA < 0.02) rgb = smoothEdge(gl_FragCoord.xy / vec2(textureSize(scene, 0)), rgb);
    vec3 rgb0 = rgb;                                  // (before its outline: fogged apart from it, below)
    rgb = mix(rgb, ocolC, e);
    float a = bgMode == 2 ? max(coverCentre,e) : 1.0;
    // Depth is encoded as (eye distance - camera distance + 1) / 2.
    // Gather coverage and premultiplied colour together: background never leaks into PNG edges.
    float radius = cocOf(s.a, c);
    vec3 backdrop = bgMode == 1 ? bgOut : bgAt(gy);
    vec3 sum = vec3(0.0); float coverage = 0.0;
    if (radius > 0.01 || grade.x > 0.0 || grade.z != 0.0 || grade.w != 1.0 || saturation != 1.0 || fogOn || bloom > 0.0) {
      int count = radius > 0.01 ? lensSamples : 1;
      float wsum = 0.0;
      for (int i = 0; i < 32; i++) {
        if (i >= count) break;
        float angle = float(i) * 2.39996323;
        float r = i == 0 ? 0.0 : sqrt(float(i) / float(max(count-1,1)));
        ivec2 pos = clamp(c + ivec2(vec2(cos(angle),sin(angle))*r*radius*pixelScale), ivec2(0), mx);
        vec4 v = sceneAt(pos);
        // a sample counts as far as its own blur reaches this pixel: a sharp surface does not spread its colour into the
        // blurred background around it (otherwise a coloured haze shows about every sharp atom)
        float w = i == 0 ? 1.0 : clamp(cocOf(v.a, pos) * pixelScale + 1.0 - r * radius * pixelScale, 0.0, 1.0);
        if (w <= 0.0) continue;
        float edge = i == 0 ? e : edgeAt(pos, v.a);
        float cover = max(coverageAt(pos,v.a),edge);
        vec3 col;
        if (fogOn && edge > 0.0) {
          // an outline belongs to the nearer surface at its depth step (else black outlines are not dimmed by the
          // focus fog - an outline pixel on the background side takes the background's fog, none): the surface
          // part fogged at its own depth, the outline at its surface's depth, then blended by the outline's softness
          vec3 base = i == 0 ? rgb0 : v.rgb, oc = i == 0 ? ocolC : outlineColour(pos);
          float aO = min(v.a, nearDepth(pos));
          vec3 cs = graded(base, v.a, backdrop), co = graded(oc, aO, backdrop);
          float fS = fogAt(pos, v.a); if (fogDBack) dfog.rgb = backdrop; cs = fogged(cs, fogF2.z > 1.5 ? 0.0 : fS);
          float fO = fogAt(pos, aO); if (fogDBack) dfog.rgb = backdrop; co = fogged(co, fogF2.z > 1.5 ? 0.0 : fO);
          col = mix(cs, co, edge);
          if (fogF2.z > 1.5) { float ff = mix(fS, fO, edge); if (bgMode == 2) cover *= 1.0 - ff; else col = mix(col, backdrop, ff); }
        } else {
          col = i == 0 ? rgb : mix(v.rgb, edge > 0.0 ? outlineColour(pos) : ocol, edge);
          col = graded(col, v.a, backdrop);
          if (fogOn) {
            float ff = fogAt(pos, v.a);
            if (fogDBack) dfog.rgb = backdrop;
            col = fogged(col, fogF2.z > 1.5 ? 0.0 : ff);
            if (fogF2.z > 1.5) { if (bgMode == 2) cover *= 1.0 - ff; else col = mix(col, backdrop, ff); }   // (transparent: into the image's alpha)
          }
        }
        sum += col * cover * w; coverage += cover * w; wsum += w;
      }
      coverage /= wsum; sum /= wsum;
      // the glow: linear light added by a screen blend in linear light, 1 - (1 - c)(1 - g): never past white, nothing over
      // a white backdrop (g = 1 - e^-x of the bloom's light x: an HDR highlight saturates smoothly).
      // Opaque: onto the finished picture, backdrop included. Transparent (premultiplied): a layer whose alpha is its
      // largest channel (display values), screened over colour and alpha alike - colour <= alpha stays true
      vec3 glow = vec3(0.0);
      if (bloom > 0.0 && bloomOn) {
        vec2 bt = 1.0 / vec2(textureSize(bloomTex, 0)), bu = gl_FragCoord.xy / vec2(textureSize(scene, 0));
        vec3 x = 4.0 * texture(bloomTex, bu).rgb
          + 2.0 * (texture(bloomTex, bu + vec2(bt.x, 0)).rgb + texture(bloomTex, bu - vec2(bt.x, 0)).rgb
                 + texture(bloomTex, bu + vec2(0, bt.y)).rgb + texture(bloomTex, bu - vec2(0, bt.y)).rgb)
          + texture(bloomTex, bu + bt).rgb + texture(bloomTex, bu - bt).rgb
          + texture(bloomTex, bu + vec2(bt.x, -bt.y)).rgb + texture(bloomTex, bu + vec2(-bt.x, bt.y)).rgb;
        x = bloomW.x * texelFetch(bloomSrc, c, 0).rgb + bloomW.y * x / 16.0;
        glow = 1.0 - exp(-max(bloomGain * x, 0.0));
      }
      if (bgMode == 2) {
        vec3 gd = bloom > 0.0 ? pow(max(glow, vec3(1e-12)), vec3(1.0 / 2.2)) : vec3(0.0);
        float ga = max(gd.r, max(gd.g, gd.b));
        float a2 = coverage + ga - coverage * ga;
        o = dithered(vec4(min(sum + gd - sum * gd, vec3(a2)), a2));
      } else {
        vec3 base = clamp(sum + backdrop*(1.0-coverage), 0.0, 1.0);
        if (bloom > 0.0) { vec3 bl = pow(max(base, vec3(1e-12)), vec3(2.2)); base = pow(max(bl + glow - bl * glow, vec3(1e-12)), vec3(1.0 / 2.2)); }
        o = dithered(vec4(base, 1.0));
      }
      return;
    }
    if((traced || surfaceOpacity<1.0 || lineA>0.0) && bgMode!=2) rgb=rgb*max(coverCentre,e)+backdrop*(1.0-max(coverCentre,e));
    o = dithered(vec4(rgb * a, a));
  }`;
  // Bloom (16 taps on a ring 4 - 14 px about the pixel drew a faint ring about every small bright point - path-traced
  // specks). A chain of half-size levels as in
  // Jimenez 2014 (Call of Duty: Advanced Warfare): FS_BLOOM_SRC - the picture's light in linear values (the traced
  // radiance before its tone map: HDR; the regular picture's colour decoded, gamma 2.2) of the covered pixels, fogged as
  // shown, past a soft threshold (knee); FS_BLOOM_DOWN - 13 bilinear taps a level (the first with Karis' average, its
  // weight 1 / (1 + luminance / 4): a firefly of the accumulated trace is damped, a speck nearly kept); FS_BLOOM_UP - each
  // level from the smallest up: its own light x its weight + a 3 x 3 tent of the level below, into a target of its own
  // (no blending: Mesa's d3d12 driver under ANGLE's GL backend dropped the CONSTANT_ALPHA factor on the colour - the
  // glow came out ~0). The weights (bloomLevels) sum to 1 (energy kept) and are a function of the level's texel in CSS
  // px, so the glow has one size at any device pixel ratio, window or export size. FS_POST adds the source x its weight
  // and the half-size level read with a tent.
  const FS_BLOOM_SRC = FS_POST.slice(0, FS_POST.indexOf('  void main()')) + `
  uniform float bloomT;
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec4 s = sceneAt(c);
    float cov = coverageAt(c, s.a);
    vec3 lin = pow(max(s.rgb, vec3(0.0)), vec3(2.2)) * exp2(2.2 * grade.z);
    if (traced && !(useMesh && lineAt(c).a > 0.0)) {
      vec4 t = texelFetch(tracedImage, c, 0);
      float k = traceOver ? clamp(t.a, 0.0, 1.0) * traceMix : traceMix;
      vec3 reg = pow(max(texelFetch(scene, c, 0).rgb, vec3(0.0)), vec3(2.2));
      lin = mix(reg, t.rgb / max(t.a, 0.0001) * exp2(traceExposure), k);
    }
    float haze = grade.x * smoothstep(0.0, 1.0, clamp((2.0*s.a-1.0-grade.y)/max(1.0-grade.y,0.0001),0.0,1.0));
    cov *= 1.0 - haze;
    if (fogOn) { float ff = fogAt(c, s.a); cov *= (1.0 - dfog.w) * (1.0 - ff); }
    float br = max(lin.r, max(lin.g, lin.b)), kn = max(0.5 * bloomT, 1e-5);
    float rq = clamp(br - bloomT + kn, 0.0, 2.0 * kn); rq = rq * rq / (4.0 * kn);
    lin *= max(rq, br - bloomT) / max(br, 1e-5) * cov;
    float l = dot(lin, vec3(0.2126, 0.7152, 0.0722));
    if (l > 64.0) lin *= 64.0 / l;
    if (any(isnan(lin)) || any(isinf(lin))) lin = vec3(0.0);
    o = vec4(max(lin, vec3(0.0)), 1.0);
  }`;
  const FS_BLOOM_DOWN = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D src; uniform vec2 dst; uniform bool karis; out vec4 o;
  vec2 uv, ts;
  vec3 T(float x, float y) { return texture(src, uv + vec2(x, y) * ts).rgb; }
  float kw(vec3 c) { return 1.0 / (1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722)) * 0.25); }
  void main() {
    uv = gl_FragCoord.xy / dst; ts = 1.0 / vec2(textureSize(src, 0));
    vec3 a = T(-2.0, 2.0), b = T(0.0, 2.0), c = T(2.0, 2.0), d = T(-2.0, 0.0), e = T(0.0, 0.0), f = T(2.0, 0.0);
    vec3 g = T(-2.0, -2.0), h = T(0.0, -2.0), i = T(2.0, -2.0), j = T(-1.0, 1.0), k = T(1.0, 1.0), l = T(-1.0, -1.0), m = T(1.0, -1.0);
    vec3 g0 = (j + k + l + m) * 0.25, g1 = (a + b + d + e) * 0.25, g2 = (b + c + e + f) * 0.25, g3 = (d + e + g + h) * 0.25, g4 = (e + f + h + i) * 0.25;
    vec4 w = vec4(0.125);
    float w0 = 0.5;
    if (karis) { w0 *= kw(g0); w *= vec4(kw(g1), kw(g2), kw(g3), kw(g4)); }
    o = vec4((g0 * w0 + g1 * w.x + g2 * w.y + g3 * w.z + g4 * w.w) / (w0 + w.x + w.y + w.z + w.w), 1.0);
  }`;
  const FS_BLOOM_UP = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D src; uniform sampler2D own; uniform vec2 dst; uniform float gain; uniform float wOwn; out vec4 o;
  void main() {
    vec2 uv = gl_FragCoord.xy / dst, t = 1.0 / vec2(textureSize(src, 0));
    vec3 x = 4.0 * texture(src, uv).rgb
      + 2.0 * (texture(src, uv + vec2(t.x, 0)).rgb + texture(src, uv - vec2(t.x, 0)).rgb + texture(src, uv + vec2(0, t.y)).rgb + texture(src, uv - vec2(0, t.y)).rgb)
      + texture(src, uv + t).rgb + texture(src, uv - t).rgb + texture(src, uv + vec2(t.x, -t.y)).rgb + texture(src, uv + vec2(-t.x, t.y)).rgb;
    o = vec4(wOwn * texelFetch(own, ivec2(gl_FragCoord.xy), 0).rgb + gain * x / 16.0, 1.0);
  }`;
  // the bloom's levels for a w x h picture at ps device px per CSS px: each level's size and weight - a bell over the
  // level's texel size in CSS px on a log scale (BLOOM_MU: its centre, log2 CSS px; BLOOM_OCT: its width in octaves),
  // the levels that fit (at least 2 x 2) normalised to sum 1. BLOOM_T: the threshold, linear (0.73 displayed: the ring's
  // was 0.72), its knee half of it; BLOOM_K: the light added per unit of the bloom setting - side by side with the ring
  // at bloom 0.56, an EMD-7770 specks scene (traced, HDR specks) wanted ~0.5 and a lit regular surface ~0.25
  // (the ring drew any bright pixel's light as far as 14 px whatever its size; light spread conserving its energy shows
  // small points less and large areas more): 0.35 between them
  const BLOOM_MU = 1.25, BLOOM_OCT = 0.9, BLOOM_T = 0.5, BLOOM_K = 0.35;
  function bloomLevels(w, h, ps) {
    const L = []; let lw = w, lh = h;
    for (let i = 0; i <= 14; i++) {
      if (i) { lw = Math.max(1, lw >> 1); lh = Math.max(1, lh >> 1); }
      if (lw < 2 || lh < 2) break;
      const s = 2 ** i / Math.max(ps, 1e-3), bell = j => Math.exp(-0.5 * ((Math.log2(s) - j - BLOOM_MU) / BLOOM_OCT) ** 2);
      if (i && (Math.log2(s) - BLOOM_MU) / BLOOM_OCT > 4) break;
      // (the picture's own pixels, level 0, take the weight of every finer level too: the light kept in place is the
      // same at every pixel ratio)
      L.push({w: lw, h: lh, s, wt: i ? bell(0) : [0, 1, 2, 3, 4, 5, 6, 7].reduce((a, j) => a + bell(j), 0)});
    }
    if (L.length < 2) return [];
    const sum = L.reduce((a, x) => a + x.wt, 0);
    L.forEach(x => { x.wt /= sum; });
    return L;
  }
  // Path tracing (progressive: one sample per pixel per frame, averaged by FS_ACCUM). RAY_GLSL (the shared part: FS's
  // declarations, the random numbers, the material, the environment) is also the head of a page's own scene tracer
  // (state.tracer, modelview.js: map and model through a BVH). FS_RAY marches the map's isosurface; a page scene without its
  // own tracer (state.traceScene: placescene.js's molecules) gives its first hits exactly from its raster G-buffer (rtCol
  // albedo, rtDep depth, rtNorm view-space normal, read at the sample's jittered pixel, which antialiases its edges) and a
  // voxel proxy for the rays after them (rtVox: RGB albedo premultiplied by A, A the occupancy, 0.5 at the surface). A
  // transparent map surface is kept at each crossing with its opacity (stochastic transparency: the average over samples is
  // the layered look of the regular renderer). rtOver: the scene's first hit is traced only where it is the front-most
  // thing of the regular picture (the scene texture's depth code); elsewhere the regular picture shows (Place molecules:
  // tomogram slices and slabs are not surfaces). Linear radiance / coverage are accumulated separately from surface depth.
  // (highp int: FS leaves ints at the fragment default, mediump; NVIDIA's Vulkan driver then runs the xorshift in 16 bits and
  // the bounce directions repeat - crevices came out black on an RTX 5090, not on SwiftShader)
  // Random numbers from an Owen-scrambled Sobol sequence (rtQmc; hash-based scrambling,
  // Burley 2020: 2D Sobol points per pair of dimensions, each pair's order shuffled and its values scrambled by a hash of
  // the pixel and the pair), so a pixel's samples are stratified (jitter, the light's disc, the bounce) - the xorshift's
  // white noise is the fallback (rtQmc 0, the classic look). Studio lights (rtLights): the key plus a fill and a rim light,
  // one picked per hit by strength (one shadow ray), a soft dome fixed to the camera; ambient occlusion's reach
  // (rtAO: a bounce ray that meets nothing within the reach sees the environment) and strength. A tracer's main calls
  // rtBegin() first and rtEnd(radiance, coverage) last (rtFirst at its first hit): besides the colour it writes the
  // first hit's normal / depth code (rtAux) and albedo + the sample's squared luminance (rtAlb) for the denoiser.
  const RAY_GLSL = FS.slice(0, FS.indexOf('  void main()')).replace('in vec2 uv; out vec4 o;', 'in vec2 uv; layout(location = 0) out vec4 o;') + `
  precision highp int;
  // RT_OUT: unset, the tracer writes its three outputs at once (o, rtAux, rtAlb); 0 / 1 / 2, one
  // output each - the colour (+ coverage), the first hit's normal + depth code, its albedo x coverage - with 1 and 2
  // ending the path at its first hit (rtFirstOnly; the same numbers up to it, so the same first hit). ANGLE's Direct3D
  // backend compiles a program for one output at link time (its worker threads: KHR_parallel_shader_compile) and every
  // other output layout at the first draw that uses it, on the GPU process's main thread: the three outputs drawn at once
  // froze the browser for the whole compile (WARP, FS_RAY_MAP: 19 s at link, then 18 s at the first sample)
#ifndef RT_OUT
#define RT_OUT -1
#endif
  const bool rtFirstOnly = RT_OUT > 0;
#if RT_OUT >= 0
  vec4 rtAux; vec4 rtAlb;
#else
  layout(location = 1) out vec4 rtAux; layout(location = 2) out vec4 rtAlb;
#endif
  uniform bool rtAuxOff;          // past the first AUX_N samples: rtAux adds nothing (the targets stay; a new layout = a compile)
  uniform int sampleIndex; uniform int bounceCount; uniform vec2 resolution;
  uniform vec4 material; // roughness, dielectric reflectivity, light angular radius, environment
  uniform float aperture; uniform float focusDistance;
  uniform int rtQmc;              // 1: Owen-scrambled Sobol numbers, 0: xorshift (classic)
  uniform int rtLightMode;        // 0 classic (key + sky + a 0.12 unshadowed fill), 1 the studio lights and dome
  uniform vec4 rtFill; uniform vec4 rtRim;    // camera-space directions, w: strength
  uniform vec4 rtSizes;           // angular radius of the fill, the rim; the unshadowed fill share; the dome's floor
  uniform vec2 rtAO;              // ambient occlusion: reach (box units; <= 0 unlimited), strength 0..1
  uniform int rtTone; uniform float rtExpo;      // the screen pass's tone map (0 exponential, 1 filmic, 2 agx, 3 neutral) and exposure
  // the scene's own lights (Studio lights, rtLightsOf): kind in rtLP.w - 0 sun (rtLP.xyz its camera-space direction, rtLC.w
  // its disc's angular radius), 1 point, 2 spot, 3 area (rtLP.xyz the position in box units); rtLC.rgb colour x intensity
  // x the key's unit; rtLC.w the ball's radius (box units); rtLD.xyz the axis toward what it lights, rtLD.w the spot's
  // cos(outer) / the area's half width; rtLE.x the spot's cos(inner) / the area's half height, rtLE.y the area's shape
  // (0 rect, 1 disk), rtLE.z the distance at which the intensity holds (its target's)
  uniform int rtNL; uniform vec4 rtLP[8]; uniform vec4 rtLC[8]; uniform vec4 rtLD[8]; uniform vec4 rtLE[8];
  uniform vec3 rtEnvLo; uniform vec3 rtEnvHi;    // the studio dome's colours at its floor and top (rtEnv x its strength)
  uniform vec4 rtFloorP; uniform int rtFloorMode;   // a floor across the camera's up (xyz, world), at w along it; 1 shadow catcher, 2 floor
  uniform vec2 rtFloorR;          // the floor fades out between these distances from the centre of rotation (along it)
  vec3 rtHitP = vec3(0.0);        // the point a directLight call lights (set by the caller)
  float rtLightT = 1e9;           // how far its shadow ray looks (a light's distance; 1e9 for the sun-like ones)
  // The clip: what the regular picture cuts away is not in the
  // traced scene for any ray - camera, shadow, bounce, the cloud's walks - as ChimeraX's clip planes remove it. Kept:
  // rtClipD.x <= dot(p - ctr, rtClipN) <= rtClipD.y (rtClipN unit, box units; +-1e30: no plane on that side). rtClipM
  // bits: 1 on (0: every clip function a no-op - the programs' pictures of before), 2 a solid map's cut face closed
  // (cap: the plane where a ray enters the slab inside the density), 4 the sticks' (a capsule entered before the slab).
  // A surface left open is seen through the cut from inside, as the regular picture shows it. Uniforms, no variant.
  uniform int rtClipM; uniform vec3 rtClipN; uniform vec2 rtClipD;
  // the ray o + t d narrowed to the slab: [t0, t1] -> its part inside (false: none); entered: t0 moved onto a plane
  bool clipRay(vec3 o, vec3 d, inout float t0, inout float t1, out bool entered) {
    entered = false;
    if (rtClipM == 0) return true;
    float s = dot(o - ctr, rtClipN), v = dot(d, rtClipN);
    if (abs(v) < 1e-12) return s >= rtClipD.x && s <= rtClipD.y;
    float a = (rtClipD.x - s) / v, b = (rtClipD.y - s) / v, ta = min(a, b), tb = max(a, b);
    if (ta > t0) { t0 = ta; entered = true; }
    t1 = min(t1, tb);
    return t1 >= t0;
  }
  // a cap's normal at the plane a ray entered the slab through (facing the ray)
  vec3 clipCapN(vec3 d) { return dot(d, rtClipN) < 0.0 ? rtClipN : -rtClipN; }
  uint rng; uint qSeed; int qDim; float qSpare; bool qHas;
  uint hashU(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
  uint revBits(uint v) {
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1); v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4); v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);
    return (v >> 16) | (v << 16);
  }
  uint owen(uint x, uint seed) {                   // nested uniform scramble (Laine-Karras permutation on reversed bits)
    x = revBits(x); x += seed; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u;
    return revBits(x);
  }
  // Sobol's second dimension (the Pascal matrix mod 2: bit j of the result's reverse is the parity of i's bits k whose
  // index is a superset of j's - Lucas), five shift-xor steps instead of a loop of up to 32 (rt-startup; the same numbers
  // as the loop, tests/test_viewer_graphics.py; ANGLE D3D11's compile of the colour tracer 8.2 -> 8.0 s: not the cost)
  uint sobol1(uint i) {
    i ^= (i >> 1) & 0x55555555u; i ^= (i >> 2) & 0x33333333u; i ^= (i >> 4) & 0x0F0F0F0Fu; i ^= (i >> 8) & 0x00FF00FFu; i ^= (i >> 16) & 0x0000FFFFu;
    return revBits(i);
  }
  // sample "index" of a 2D Owen-scrambled Sobol sequence (scramble "s"): the first two Sobol dimensions of the shuffled index
  vec2 sobolPair(uint index, uint s) {
    uint i = owen(index, s);
    return vec2(float(owen(revBits(i), hashU(s ^ 0xa511e9b3u))), float(owen(sobol1(i), hashU(s ^ 0x63d83595u)))) * (1.0 / 4294967296.0);
  }
  vec2 random2() {
    if (rtQmc == 0) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; float a = float(rng) * (1.0 / 4294967296.0);
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return vec2(a, float(rng) * (1.0 / 4294967296.0)); }
    uint s = hashU(qSeed ^ (uint(qDim) * 0x9E3779B9u)); qDim++; qHas = false;
    return sobolPair(uint(sampleIndex), s);
  }
  float randomFloat() {
    if (rtQmc == 0) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return float(rng) * (1.0 / 4294967296.0); }
    if (qHas) { qHas = false; return qSpare; }
    vec2 r = random2(); qSpare = r.y; qHas = true; return r.x;
  }
  vec2 rtJitter; vec3 rtN; float rtZ; vec3 rtA;
  void rtBegin() {
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    rng = (pixel.x * 1973u + pixel.y * 9277u + uint(sampleIndex + 1) * 26699u) | 1u;
    if (rtQmc == 0) { randomFloat(); randomFloat(); }
    qSeed = hashU(pixel.x * 0x8da6b343u ^ hashU(pixel.y + 0x68e31da4u)); qDim = 0; qHas = false;
    rtJitter = random2() - 0.5; rtN = vec3(0.0); rtZ = 1.0; rtA = vec3(0.0);
    rtAux = vec4(0.0, 0.0, 0.0, 1.0); rtAlb = vec4(0.0);
  }
  // the first hit of the camera ray: normal, distance along the ray (-> the depth code (t - dist + 1) / 2), albedo (linear)
  void rtFirst(vec3 n, float t, vec3 albedo) { rtN = n; rtZ = clamp((t - dist + 1.0) * 0.5, 0.0, 0.999); rtA = albedo; }
  void rtEnd(vec3 radiance, float coverage) {
    vec3 c = min(radiance, vec3(32.0)) * coverage;
    o = vec4(c, coverage);
    rtAux = rtAuxOff ? vec4(0.0) : vec4(rtN, rtZ);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    rtAlb = vec4(rtA * coverage, l * l);
#if RT_OUT == 1
    o = vec4(rtN, rtZ);
#elif RT_OUT == 2
    o = vec4(rtA * coverage, 0.0);                // (the squared luminance: FS_SPLIT from the colour pass)
#endif
  }
  // the camera ray through this sample's point of the pixel (the eye, its origin on the lens with an aperture, direction)
  void cameraRay(bool lens, out vec3 eye, out vec3 origin, out vec3 direction) {
    eye = ctr + rot * vec3(-pan.x, -pan.y, dist); origin = eye;
    direction = normalize(rot * vec3((uv.x + 2.0 * rtJitter.x / resolution.x) * aspect, uv.y + 2.0 * rtJitter.y / resolution.y, -focal));
    if (!lens || (aperture <= 0.0 && rtQmc != 0)) return;    // (xorshift: the lens's numbers drawn anyway, as before)
    vec3 forward = rot * vec3(0, 0, -1);
    vec3 focalPoint = origin + direction * focusDistance / max(dot(direction, forward), 0.05);
    vec2 r = random2(); if (aperture <= 0.0) return;
    float phi = 6.2831853 * r.x, lensR = aperture * sqrt(r.y);
    origin += rot * vec3(lensR * cos(phi), lensR * sin(phi), 0);
    direction = normalize(focalPoint - origin);
  }
  mat3 basis(vec3 n) {
    vec3 a = normalize(cross(abs(n.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0), n));
    return mat3(a, cross(n,a), n);
  }
  vec3 cosineDirection(vec3 n) {
    vec2 r = random2(); float phi = 6.2831853*r.x, u = r.y;
    return basis(n)*vec3(sqrt(u)*cos(phi),sqrt(u)*sin(phi),sqrt(1.0-u));
  }
  float distribution(float nh, float alpha2) {
    float denom=(1.0-nh*nh)+alpha2*nh*nh;
    return alpha2 / max(3.14159265*denom*denom,1e-20);
  }
  float smith(float nd, float alpha2) {
    return 2.0*nd/max(nd+sqrt(alpha2+(1.0-alpha2)*nd*nd),1e-6);
  }
  // the finish of the surface hit last (roughness, reflectivity): a scene tracer sets hitMat per hit (the Studio's
  // per-object finish, modelview.js); x < 0: the view's own (material.xy)
  vec2 hitMat = vec2(-1.0);
  vec2 surfMat() { return hitMat.x >= 0.0 ? hitMat : material.xy; }
  // the specular lobe's share of the bounces: none for a matte surface (reflectivity 0 since rt-quality: pure Lambert)
  float specShare() { float r = surfMat().y; return r <= 0.0 ? 0.0 : clamp(r, 0.1, 0.9); }
  vec3 bsdf(vec3 n, vec3 v, vec3 l, vec3 c, out float pdf) {
    float nl=max(dot(n,l),0.0), nv=max(dot(n,v),0.0001);
    if (nl<=0.0) {pdf=1.0;return vec3(0);}
    float ps=specShare();
    if (ps<=0.0) {pdf=nl/3.14159265;return c/3.14159265;}
    vec3 h=normalize(v+l);
    float nh=max(dot(n,h),0.0), vh=max(dot(v,h),0.0001);
    vec2 m=surfMat(); float a2=pow(m.x,4.0), D=distribution(nh,a2);
    float F=m.y+(1.0-m.y)*pow(1.0-vh,5.0);
    pdf=(1.0-ps)*nl/3.14159265+ps*D*nh/(4.0*vh);
    return c*((1.0-F)/3.14159265)+vec3(D*smith(nv,a2)*smith(nl,a2)*F/max(4.0*nv*nl,1e-6));
  }
  vec3 nextDirection(vec3 n, vec3 v) {
    float ps=specShare();
    if (ps<=0.0 || randomFloat()>=ps) return cosineDirection(n);
    vec2 r=random2(); float phi=6.2831853*r.x, u=r.y, a2=pow(surfMat().x,4.0);
    float ct=sqrt((1.0-u)/max((1.0-u)+a2*u,1e-8));
    vec3 h=basis(n)*vec3(sqrt(max(0.0,1.0-ct*ct))*cos(phi),sqrt(max(0.0,1.0-ct*ct))*sin(phi),ct);
    return reflect(-v,h);
  }
  // classic: a sky over the box's y; studio: a neutral dome over the camera's up, rtSizes.w at its floor (colours stay true)
  vec3 environment(vec3 direction) {
    if (rtLightMode == 0) return material.w*lightParams.x*mix(vec3(0.16,0.17,0.19),vec3(1.0,1.04,1.12),smoothstep(-0.5,1.0,direction.y));
    float up = dot(direction, rot * vec3(0, 1, 0));
    return material.w*lightParams.x*mix(rtEnvLo, rtEnvHi, smoothstep(-0.7, 0.8, up));
  }
  // the floor (rtFloorMode): where the ray meets the plane across the camera's up, -1 if it does not (going up or away)
  float floorT(vec3 o, vec3 d) {
    if (rtFloorMode == 0) return -1.0;
    float dn = dot(d, rtFloorP.xyz); if (dn >= -1e-5) return -1.0;
    float t = (rtFloorP.w - dot(o, rtFloorP.xyz)) / dn;
    return t > 0.0 ? t : -1.0;
  }
  // the floor's fade with the distance from the centre of rotation along it: no edge, no floor where nothing stands
  float floorFade(vec3 fp) { vec3 d = fp - ctr; d -= rtFloorP.xyz * dot(d, rtFloorP.xyz); return 1.0 - smoothstep(rtFloorR.x, rtFloorR.y, length(d)); }
  // the shadow catcher's shadow ray: toward a point of the key light's disc (soft edges that converge; the fill, rim and
  // scene lights picked at random made a noisy grey patch); 0 where the key lies below the floor
  float catcherRay(out vec3 L) {
    vec3 K = normalize(rot * keyDir); vec2 q = random2(); float ph = 6.2831853 * q.x, lr = material.z * sqrt(q.y);
    L = normalize(K + basis(K) * vec3(lr * cos(ph), lr * sin(ph), 0)); rtLightT = 1e9;
    return dot(L, rtFloorP.xyz);
  }
  // light k (rtNL) seen from rtHitP: the direction to a point of it in L (soft shadows: a point of its ball / disc /
  // rectangle), its radiance there (falling as the square of the distance, the spot's cone, the area's facing) and the
  // shadow ray's reach in rtLightT
  vec3 sceneLight(int k, out vec3 L) {
    vec4 P = rtLP[k], C = rtLC[k], D = rtLD[k], E = rtLE[k];
    vec2 q = random2();
    if (P.w < 0.5) {                               // a sun: a direction, its disc
      vec3 S = normalize(rot * P.xyz); float ph = 6.2831853 * q.x, lr = C.w * sqrt(q.y);
      L = normalize(S + basis(S) * vec3(lr * cos(ph), lr * sin(ph), 0)); rtLightT = 1e9; return C.rgb;
    }
    vec3 Q = P.xyz;
    if (P.w < 2.5) {                               // a point or a spot: a point of its ball's disc facing the hit
      vec3 a = normalize(rtHitP - P.xyz); float ph = 6.2831853 * q.x, lr = C.w * sqrt(q.y);
      Q += basis(a) * vec3(lr * cos(ph), lr * sin(ph), 0);
    } else {                                       // an area: a point of its rectangle or disc
      mat3 B = basis(normalize(D.xyz));
      vec2 u = E.y > 0.5 ? sqrt(q.y) * vec2(cos(6.2831853 * q.x), sin(6.2831853 * q.x)) : 2.0 * q - 1.0;
      Q += B * vec3(u.x * D.w, u.y * E.x, 0.0);
    }
    vec3 v = Q - rtHitP; float d = max(length(v), 1e-5); L = v / d; rtLightT = d * 0.999;
    float f = E.z * E.z / (d * d);
    if (P.w > 1.5 && P.w < 2.5) f *= smoothstep(D.w, max(E.x, D.w + 1e-4), dot(-L, normalize(D.xyz)));
    else if (P.w > 2.5) f *= max(dot(-L, normalize(D.xyz)), 0.0);
    return C.rgb * f;
  }
  // the unshadowed fill (Ambient light x Environment x rtSizes.z): deep inside a model the sky is all but hidden, and an
  // environment-lit view went black there where the regular renderer shows the chain
  vec3 ambientFill(vec3 n, vec3 c) { return c * environment(n) * rtSizes.z; }
  // the direct light at a hit, its shadow ray's direction in L: the key (lightParams.y), else one of key, fill and rim picked
  // by strength (one shadow ray a hit) - weighted back by the sum. (0: nothing to check)
  vec3 directLight(vec3 n, vec3 v, vec3 c, out vec3 L) {
    vec3 K = normalize(rot * keyDir);
    float wk = lightParams.y, wf = rtLightMode == 1 ? rtFill.w : 0.0, wr = rtLightMode == 1 ? rtRim.w : 0.0, sum = wk + wf + wr;
    L = K; rtLightT = 1e9;
    if (rtNL > 0) {                                // the scene's lights too: one of all picked by strength
      float wl = 0.0;
      for (int i = 0; i < 8; i++) { if (i >= rtNL) break; wl += dot(rtLC[i].rgb, vec3(0.3333)); }
      float all = sum + wl;
      if (all <= 0.0) return vec3(0.0);
      float u = randomFloat() * all;
      if (u >= sum) {
        u -= sum; int k = rtNL - 1; float wk2 = 1.0;
        for (int i = 0; i < 8; i++) { if (i >= rtNL) break; float w = dot(rtLC[i].rgb, vec3(0.3333)); if (u < w) { k = i; wk2 = w; break; } u -= w; }
        if (k == rtNL - 1) wk2 = dot(rtLC[k].rgb, vec3(0.3333));
        vec3 E = sceneLight(k, L);
        float nl = dot(n, L);
        if (nl <= 0.0 || wk2 <= 0.0) return vec3(0.0);
        float pdf;
        return bsdf(n, v, L, c, pdf) * nl * E * (all / wk2) * 3.0;
      }
      // (the key, fill or rim: as below, weighted by all instead of sum)
      vec3 D = K; float r = material.z;
      if (u >= wk && u < wk + wf) { D = normalize(rot * rtFill.xyz); r = rtSizes.x; }
      else if (u >= wk + wf) { D = normalize(rot * rtRim.xyz); r = rtSizes.y; }
      vec2 q = random2(); float ph = 6.2831853 * q.x, lr = r * sqrt(q.y);
      L = normalize(D + basis(D) * vec3(lr * cos(ph), lr * sin(ph), 0));
      float nl = dot(n, L);
      if (nl <= 0.0) return vec3(0.0);
      float pdf;
      return bsdf(n, v, L, c, pdf) * nl * all * 3.0;
    }
    if (sum <= 0.0) return vec3(0.0);
    vec3 D = K; float r = material.z;
    if (wf + wr > 0.0) {
      float u = randomFloat() * sum;
      if (u >= wk && u < wk + wf) { D = normalize(rot * rtFill.xyz); r = rtSizes.x; }
      else if (u >= wk + wf) { D = normalize(rot * rtRim.xyz); r = rtSizes.y; }
    }
    vec2 q = random2(); float ph = 6.2831853 * q.x, lr = r * sqrt(q.y);
    L = normalize(D + basis(D) * vec3(lr * cos(ph), lr * sin(ph), 0));
    float nl = dot(n, L);
    if (nl <= 0.0) return vec3(0.0);
    float pdf;
    return bsdf(n, v, L, c, pdf) * nl * sum * 3.0;
  }
  // a mesh surface: is this crossing (q in texture units, t along the ray) on a line where it meets the planes between
  // voxels (every stepVox voxels)? As FS draws them: about 1.4 px wide - the samples antialias them. Seen by camera rays only
  bool onMeshLine(vec3 q, float t, float stepVox) {
    vec3 gsz = vec3(textureSize(vol, 0)) / stepVox, gq = abs(fract(q * gsz) - 0.5);
    float lw = clamp(0.7 * t * pxk * max(max(gsz.x, gsz.y), gsz.z), 0.012, 0.08);
    return max(max(gq.x, gq.y), gq.z) > 0.5 - lw;
  }
  // the radiance the screen pass shows as display colour c (its tone map inverted, exposure included): a slice or an
  // edge drawn "as is" in the traced picture (before rt-quality only the exponential's inverse: under filmic the
  // tomogram's greys came out with a harder contrast)
  vec3 displayToRadiance(vec3 c) {
    c = clamp(c, 0.0, 0.995);
    vec3 x;
    if (rtTone == 0) x = -log(vec3(1.0) - pow(c, vec3(2.2)));
    else if (rtTone == 3) x = pow(c, vec3(2.2));
    else if (rtTone == 2) { x = pow(c, vec3(2.2)); x = x / max(vec3(1.0) - x, vec3(0.005)); }
    else {
      x = pow(c, vec3(2.2)); float m = max(max(x.r, x.g), x.b);
      if (m > 0.8) x *= (0.8 - 0.2 * log(max(1.0 - (m - 0.8) / 0.2, 1e-4))) / m;
    }
    return x / exp2(rtExpo);
  }
  // how far a bounce ray looks for what hides the environment (ambient occlusion's reach)
  float aoReach() { return rtAO.x > 0.0 ? rtAO.x : 1e9; }
  `;
  // Volumetric media: in a tracer compiled with VOLUMETRIC 1 only (a view with the cloud or
  // the haze on; volumetricOf) - with both off the tracers are the programs of before, so every scene draws as it did.
  // The tracer defines volD(q) (its density at texture point q: the zone's too) and volAlbedo(q) (the surface's colour
  // there, linear) before this part. Units: box units along the rays (t), map values 0..1 as in the texture.
  //  Cloud (vCloud 1 about the surface, 2 alone): a heterogeneous medium, extinction = vCloudP.z x clamp((v - lo) / (hi -
  //   lo)), single-scattering albedo its colour; free paths by delta (Woodcock) tracking and shadow rays' transmittance by
  //   ratio tracking, both against a majorant per 16-voxel block (vMaj: the block's largest value with a voxel about it -
  //   the iso level's skip grid cannot serve: the cloud lives below the level), walked block by block (a 3D DDA). A
  //   scattering event: the lights as directLight (one picked by strength, a shadow ray against the surfaces and the
  //   cloud) through the Henyey-Greenstein phase function (anisotropy vCloudP.w), then the path goes on in a direction
  //   drawn from the phase function (a bounce: the environment and the rest of the scene light the cloud).
  //  Haze (vHaze): a homogeneous medium in a slab across the view about the centre of rotation (vHazeP.zw: its near and
  //   far depth), lit by the same lights with their shadows - light shafts where the scene shadows it - and by the
  //   environment without them. Camera rays only, one in-scatter sample per path (its distance drawn analytically in
  //   proportion to sigma x transmittance over the segment before the first event); it dims shadow rays (hazeTr), not bounces.
  // The tracking's own random numbers are a hashed per-sample stream (vRand), not the Sobol dimensions: their count varies.
  const VOL_GLSL = `
  uniform int vCloud; uniform vec4 vCloudP; uniform vec4 vCloudC; uniform highp sampler3D vMaj;
  uniform int vHaze; uniform vec4 vHazeP; uniform vec3 vHazeC; uniform float vHazeW;
  // the haze's density at a lateral distance r from the view's axis through the centre: it fades out sideways (vHazeW:
  // the Gaussian's width; 0 none), so the background keeps its colour away from the particle
  float hazeSigma(float r) { return vHazeW > 0.0 ? vHazeP.x * exp(-0.5 * r * r / (vHazeW * vHazeW)) : vHazeP.x; }
  float hazeR(vec3 x) { vec3 f = rot * vec3(0.0, 0.0, -1.0), q = x - ctr; return length(q - f * dot(q, f)); }
  uint vrng;
  void vBegin() { vrng = hashU(qSeed ^ hashU(uint(sampleIndex) * 0x9E3779B9u + 0x7f4a7c15u)); }
  float vRand() {                                  // PCG
    vrng = vrng * 747796405u + 2891336453u;
    uint w = ((vrng >> ((vrng >> 28u) + 4u)) ^ vrng) * 277803737u;
    return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
  }
  float cloudSigma(float v) { return vCloudP.z * clamp((v - vCloudP.x) / max(vCloudP.y - vCloudP.x, 1e-5), 0.0, 1.0); }
  // the single-scattering albedo that makes a deep cloud look the colour asked for (van de Hulst's inversion for a
  // semi-infinite isotropic medium: R = (1 - s) / (1 + s), s = sqrt(1 - albedo)) - the colour itself as the albedo drew
  // a cloud far darker than a surface of that colour
  vec3 cloudAlbedo(vec3 q) { vec3 R = clamp(vCloudC.w > 0.5 ? volAlbedo(q) : vCloudC.rgb, 0.0, 0.999), s = (1.0 - R) / (1.0 + R); return 1.0 - s * s; }
  // the cloud along o + t d, t in [t0, t1]: delta tracking (ratio false) -> the first collision's t, -1 none; ratio
  // tracking (true) -> the transmittance (Russian roulette below 0.02)
  float cloudWalk(vec3 o, vec3 d, float t0, float t1, bool ratio) {
    vec3 vs = vec3(textureSize(vol, 0)), nb = vec3(textureSize(vMaj, 0)), hb = vs / 16.0;
    vec3 go = (o / ext + 0.5) * hb, gd = d / ext * hb;
    vec3 sd = mix(gd, vec3(1e-9), lessThan(abs(gd), vec3(1e-9)));
    vec3 a = -go / sd, b = (hb - go) / sd, lo = min(a, b), hi = max(a, b);
    float t = max(max(max(lo.x, lo.y), lo.z), t0), tEnd = min(min(min(hi.x, hi.y), hi.z), t1);
    bool cin;                                        // (the clip: the cloud only in the slab)
    if (tEnd <= t || !clipRay(o, d, t, tEnd, cin) || tEnd <= t) return ratio ? 1.0 : -1.0;
    vec3 g = go + gd * t;
    ivec3 cell = ivec3(clamp(floor(g), vec3(0.0), nb - 1.0)), stp = ivec3(sign(sd)), top = ivec3(nb);
    vec3 tDelta = abs(1.0 / sd), nxt = (vec3(cell) + max(sign(sd), 0.0) - go) / sd;
    float T = 1.0;
    for (int i = 0; i < 400; i++) {
      float tb = min(min(min(nxt.x, nxt.y), nxt.z), tEnd);
      float mu = cloudSigma(texelFetch(vMaj, cell, 0).r);
      if (mu > 0.0) {
        for (int j = 0; j < 256; j++) {
          t -= log(1.0 - vRand()) / mu;
          if (t >= tb) break;
          float s = cloudSigma(volD((o + d * t) / ext + 0.5));
          if (ratio) { T *= 1.0 - s / mu; if (T < 0.02) { if (vRand() < 0.5) return 0.0; T *= 2.0; } }
          else if (vRand() * mu < s) return t;
        }
      }
      t = tb;
      if (t >= tEnd) break;
      if (nxt.x <= nxt.y && nxt.x <= nxt.z) { cell.x += stp.x; nxt.x += tDelta.x; }
      else if (nxt.y <= nxt.z) { cell.y += stp.y; nxt.y += tDelta.y; }
      else { cell.z += stp.z; nxt.z += tDelta.z; }
      if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, top))) break;
    }
    return ratio ? T : -1.0;
  }
  // the haze's transmittance along o + t d, t in [0, t1] (its slab's part of it, analytic): the light it scatters dims
  // the light behind it (single scattering's attenuation; vHazeDim)
  uniform bool vHazeDim;
  float hazeTr(vec3 o, vec3 d, float t1) {
    if (vHaze != 1 || !vHazeDim) return 1.0;
    vec3 f = rot * vec3(0.0, 0.0, -1.0); float s0 = dot(o - ctr, f), sd = dot(d, f), a = 0.0, b = t1;
    if (abs(sd) > 1e-6) { float ta = (vHazeP.z - s0) / sd, tb = (vHazeP.w - s0) / sd; a = max(min(ta, tb), 0.0); b = min(max(ta, tb), t1); }
    else if (s0 < vHazeP.z || s0 > vHazeP.w) return 1.0;
    else b = min(t1, 4.0 * (vHazeP.w - vHazeP.z));      // (along the slab: its depth x 4 at most)
    return exp(-hazeSigma(hazeR(o)) * max(b - a, 0.0));
  }
  // the media's transmittance to a light (shadow rays): the cloud's by ratio tracking, the haze's analytic
  float cloudTr(vec3 o, vec3 d, float t1) { return (vCloud > 0 ? cloudWalk(o, d, 0.0, t1, true) : 1.0) * hazeTr(o, d, t1); }
  // c: the cosine between the light's direction of travel (-L) and the scattered light's toward the eye (-d) = dot(L, d);
  // g > 0 scatters forward (a light behind the medium shines through it)
  float hgPhase(float c, float g) { float k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (12.5663706 * k * sqrt(k)); }
  // a direction after scattering (w: the direction of travel before), drawn from the phase function
  vec3 hgSample(vec3 w, float g) {
    vec2 r = random2(); float ct;
    if (abs(g) < 1e-3) ct = 1.0 - 2.0 * r.x;
    else { float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * r.x); ct = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0); }
    float sn = sqrt(max(0.0, 1.0 - ct * ct)), ph = 6.2831853 * r.y;
    return basis(w) * vec3(sn * cos(ph), sn * sin(ph), ct);
  }
  // the light a medium at rtHitP (colour c, anisotropy g) scatters back along the ray travelling in direction d: as
  // directLight (the key, fill, rim and the scene's lights, one picked by strength), the phase function for the BSDF
  // x cosine; the shadow ray's direction in L, its reach in rtLightT
  vec3 mediumLight(vec3 d, vec3 c, float g, out vec3 L) {
    vec3 K = normalize(rot * keyDir);
    float wk = lightParams.y, wf = rtLightMode == 1 ? rtFill.w : 0.0, wr = rtLightMode == 1 ? rtRim.w : 0.0, sum = wk + wf + wr, wl = 0.0;
    for (int i = 0; i < 8; i++) { if (i >= rtNL) break; wl += dot(rtLC[i].rgb, vec3(0.3333)); }
    float all = sum + wl; L = K; rtLightT = 1e9;
    if (all <= 0.0) return vec3(0.0);
    float u = randomFloat() * all;
    if (u >= sum) {
      u -= sum; int k = rtNL - 1; float wk2 = 1.0;
      for (int i = 0; i < 8; i++) { if (i >= rtNL) break; float w = dot(rtLC[i].rgb, vec3(0.3333)); if (u < w) { k = i; wk2 = w; break; } u -= w; }
      if (k == rtNL - 1) wk2 = dot(rtLC[k].rgb, vec3(0.3333));
      if (wk2 <= 0.0) return vec3(0.0);
      vec3 E = sceneLight(k, L);
      return c * hgPhase(dot(L, d), g) * E * (all / wk2) * 3.0;
    }
    vec3 D = K; float r = material.z;
    if (u >= wk && u < wk + wf) { D = normalize(rot * rtFill.xyz); r = rtSizes.x; }
    else if (u >= wk + wf) { D = normalize(rot * rtRim.xyz); r = rtSizes.y; }
    vec2 q = random2(); float ph = 6.2831853 * q.x, lr = r * sqrt(q.y);
    L = normalize(D + basis(D) * vec3(lr * cos(ph), lr * sin(ph), 0));
    return c * hgPhase(dot(L, d), g) * all * 3.0;
  }
  // the environment's light on a medium, from every direction alike (no shadows): the dome's mean
  vec3 mediumAmbient() { vec3 up = rot * vec3(0.0, 1.0, 0.0); return 0.5 * (environment(up) + environment(-up)); }
  // the haze before tE along a camera ray: its transmittance to tE (returned), an in-scatter sample at x with weight w
  // (1 - the transmittance of its part before tE; 0: none)
  float hazeAt(vec3 o, vec3 d, float tE, out vec3 x, out float w) {
    vec3 f = rot * vec3(0.0, 0.0, -1.0); float s0 = dot(o - ctr, f), sd = dot(d, f);
    float a = 0.0, b = 1e9;
    if (abs(sd) > 1e-6) { float ta = (vHazeP.z - s0) / sd, tb = (vHazeP.w - s0) / sd; a = max(min(ta, tb), 0.0); b = max(ta, tb); }
    else if (s0 < vHazeP.z || s0 > vHazeP.w) b = -1.0;
    b = min(b, tE); x = o; w = 0.0;
    // (the ray's density: the haze's at its crossing of the centre's plane - a ray through the slab barely moves sideways)
    float sg = hazeSigma(hazeR(o + d * (abs(sd) > 1e-6 ? -s0 / sd : 0.0)));
    if (b <= a || sg <= 0.0) return 1.0;
    float T = exp(-sg * (b - a)); w = 1.0 - T;
    float t = a - log(1.0 - randomFloat() * w) / sg;
    x = o + d * min(t, b);
    return T;
  }
#ifdef SPECKS
  // Specks: tiny spheres about the scene, at most one in each cell of a grid fixed to the
  // camera about the centre of rotation, everything about one from a hash of its cell and the seed (no geometry, no
  // random numbers drawn). vSpkP: the cell's size (box units), the share of cells with one, the mean radius - the glow's
  // reach, speckAlpha (box units; px: x the distance from the eye x vSpkP.w), px factor.
  // vSpkR: the region (x 0 the haze's slab |z| <= z with its sideways Gaussian of width w, 1 a shell y <= r <= z).
  // vSpkC: the glow's radiance at brightness 1 (rgb), the glowing share (w); vSpkA: the reflecting ones' albedo, their
  // phase function's anisotropy (forward: they sparkle when lit from behind). vSpkL (speck light): the
  // light the glowing ones cast, x their glow (0: none - camera rays alone see them, as before)
  uniform vec4 vSpkP; uniform vec4 vSpkR; uniform vec4 vSpkC; uniform vec4 vSpkA; uniform uint vSpkSeed; uniform float vSpkL;
  float u01(uint h) { return float(h) * (1.0 / 4294967296.0); }
  // the grid's frame: the camera's turned 0.9 rad about (1, 2, 3) (specks-fireflies; g = SPECK_G q). The camera's own
  // axes lined the cells' columns up along the view: specks large for their cell keep to its middle (their centres within
  // h - 2r), and a view showed the lattice (EMD-7770, size 10.5 px, amount 0.2: rows of blobs)
  const mat3 SPECK_G = mat3(0.648638, 0.682114, -0.337622, -0.574003, 0.729721, 0.371520, 0.499789, -0.047186, 0.864861);
  // the speck of a cell (false: none, or out of the region): its centre c (the grid's frame), radius r, glow, kc its
  // glow (radiance) or albedo; qe: the eye in that frame (px sizes)
  bool speckAt(ivec3 cell, vec3 qe, out vec3 c, out float r, out bool glow, out vec3 kc) {
    float h = vSpkP.x;
    uvec3 u = uvec3(cell + 1048576);
    uint hs = hashU(u.x * 0x8da6b343u ^ hashU(u.y * 0xd8163841u ^ hashU(u.z * 0xcb1ab31fu ^ vSpkSeed)));
    if (u01(hs) >= vSpkP.y) return false;
    uint h1 = hashU(hs ^ 0x68bc21ebu), h2 = hashU(h1), h3 = hashU(h2), h4 = hashU(h3), h5 = hashU(h4), h6 = hashU(h5);
    vec3 c0 = (vec3(cell) + 0.5) * h;
    r = vSpkP.z * (0.5 + u01(h4)) * (vSpkP.w > 0.0 ? length(c0 - qe) * vSpkP.w : 1.0);
    r = min(r, 0.3 * h);                       // (inside its cell: the cells in the ray's order are the specks' order)
    c = c0 + (vec3(u01(h1), u01(h2), u01(h3)) - 0.5) * (h - 2.0 * r);
    vec3 cv = c * SPECK_G;                     // (the camera's frame: the region)
    float rc = length(cv), keep = vSpkR.x < 0.5 ? (abs(cv.z) <= vSpkR.z ? exp(-0.5 * dot(cv.xy, cv.xy) / (vSpkR.w * vSpkR.w)) : 0.0)
      : (rc >= vSpkR.y && rc <= vSpkR.z ? 1.0 : 0.0);
    if (u01(h5) >= keep) return false;
    float f = float(h6 >> 16u) / 65535.0;    // (its brightness: 0.2 - 1, most of them dim)
    f = 0.2 + 0.8 * f * f;
    glow = float(h6 & 0xffffu) / 65536.0 < vSpkC.w;
    kc = glow ? vSpkC.rgb * f : min(vSpkA.rgb * f, vec3(0.999));
    return true;
  }
  // how much of a camera ray a speck takes, by s2 = (the ray's distance from its centre / its radius)^2 (they
  // should read as small fireflies, not large blurry square tiles): a glow that falls off smoothly from a
  // bright core to nothing at the radius, half of it at 0.45 of the radius - the ray meets the speck with this chance
  // (seen: its colour x this over what lies behind; before, a hard uniform disc of half this radius: the same coverage
  // and light, as the radius is twice the size's). SPECK_K: its mean over the speck's disc (the share of a uniform disc's
  // light it casts - speckLight, speckGlow)
  float speckAlpha(float s2) { float u = max(1.0 - s2, 0.0); return u * u * u; }
  const float SPECK_K = 0.25;
  // the first speck along o + t d in (t0, t1) (a camera ray: o the eye): its t (-1 none), kc its glow (glow true:
  // radiance) or its albedo. A speck in the ray's way is met with the chance speckAlpha (its own stratified number a
  // sample: the pixel's Owen-scrambled sequence over the samples, scrambled by the speck's cell - nothing drawn from the
  // tracer's streams), else the walk goes on behind it. The walk and the sphere tests are relative to the ray's entry into
  // the region (an orthographic view's eye is ~60 view distances away: |o - c|^2 - (d.(o - c))^2 from there lost the
  // radius^2 to float rounding - every cell's test passed or failed by its rounding, square striped tiles)
  float speckHit(vec3 o, vec3 d, float t0, float t1, out vec3 kc, out bool glow) {
    kc = vec3(0.0); glow = false;
    mat3 ti = transpose(rot); vec3 q = ti * (o - ctr), w = ti * d;     // (the camera's frame about the centre)
    float a = t0, b = t1;
    if (vSpkR.x < 0.5) {
      if (abs(w.z) > 1e-6) { float ta = (-vSpkR.z - q.z) / w.z, tb = (vSpkR.z - q.z) / w.z; a = max(a, min(ta, tb)); b = min(b, max(ta, tb)); }
      else if (abs(q.z) > vSpkR.z) return -1.0;
    } else {
      float bq = dot(q, w), D = bq * bq - dot(q, q) + vSpkR.z * vSpkR.z;
      if (D <= 0.0) return -1.0;
      float sD = sqrt(D); a = max(a, -bq - sD); b = min(b, -bq + sD);
    }
    if (b <= a) return -1.0;
    float h = vSpkP.x;
    q = SPECK_G * q; w = SPECK_G * w;                                   // (the grid's frame)
    vec3 q0 = q + w * a, sw = mix(w, vec3(1e-9), lessThan(abs(w), vec3(1e-9)));   // (q0: the entry; t from it)
    ivec3 cell = ivec3(floor(q0 / h)), stp = ivec3(sign(sw));
    vec3 tDelta = abs(h / sw), nxt = ((vec3(cell) + max(sign(sw), 0.0)) * h - q0) / sw;
    for (int i = 0; i < 128; i++) {
      vec3 c, kk; float r; bool gl;
      if (speckAt(cell, q, c, r, gl, kk)) {
        vec3 oc = q0 - c; float tc = -dot(oc, w); vec3 pv = oc + w * tc; float b2 = dot(pv, pv), r2 = r * r;
        if (b2 < r2) {
          float t = a + tc - sqrt(r2 - b2);
          uvec3 u = uvec3(cell + 1048576);
          float x = sobolPair(uint(sampleIndex), hashU(qSeed ^ hashU(u.x * 0x9e3779b1u ^ hashU(u.y * 0x85ebca77u ^ hashU(u.z * 0xc2b2ae3du))))).x;
          if (t > t0 && t < t1 && x < speckAlpha(b2 / r2)) { kc = kk; glow = gl; return t; }
        }
      }
      float tb = min(min(nxt.x, nxt.y), nxt.z);
      if (tb >= b - a) break;
      if (nxt.x <= nxt.y && nxt.x <= nxt.z) { cell.x += stp.x; nxt.x += tDelta.x; }
      else if (nxt.y <= nxt.z) { cell.y += stp.y; nxt.y += tDelta.y; }
      else { cell.z += stp.z; nxt.z += tDelta.z; }
    }
    return -1.0;
  }
  // Speck light (the glowing specks light the molecule and that light bounces on), in two parts that
  // add up to every speck's light once. Near: next-event estimation toward the glowing specks of the 27 cells about a
  // surface point p (world), one picked in proportion to its unshadowed light (luminance x solid angle x the cosine at n x
  // its near weight; one random number, reservoir sampling), its shadow ray the hit's one (the scene's light or it, by
  // their light). Returns that light / its probability (radiance x solid angle x SPECK_K; the BSDF's to come), L toward
  // it, dl the distance to its near side. Nothing (0): no glowing speck there in front of n.
  // Far: the specks of every other cell, too small for a bounce ray to meet but many - together most of the light (each
  // shell of cells about p lights it as much as the next) - as their mean glow along the ray (speckGlow: the expected
  // emission per length, integrated): the light of a fixed arrangement is the mean over arrangements, without the
  // fireflies of rays that meet a speck now and then (tried first: grain at 256 samples).
  // The split: by the speck's distance from p, smoothly - near weight speckNear(d) 1 within
  // half a cell, 0 from a cell on (all such specks are in the 27 cells), the far part the rest (1 - it) along the ray. It
  // was the 27 cells' cube itself: a speck went from near to far where p crossed a cell's face - the light stepped there,
  // in squares a cell wide
  float speckNear(float d) { return 1.0 - smoothstep(0.5 * vSpkP.x, vSpkP.x, d); }
  vec3 speckLight(vec3 p, vec3 n, vec3 e, out vec3 L, out float dl) {
    mat3 ti = SPECK_G * transpose(rot); vec3 q = ti * (p - ctr), nq = ti * n, qe = ti * (e - ctr);   // (the grid's frame)
    float h = vSpkP.x, u = min(vRand(), 0.99999988), ws = 0.0, wk = 0.0; vec3 Lk = vec3(0.0), best = vec3(0.0); float dk = 0.0;   // (vRand can round to 1)
    ivec3 c0 = ivec3(floor(q / h)); L = vec3(0.0); dl = 0.0;   // (none found: written anyway)
    for (int k = 0; k < 27; k++) {
      ivec3 cell = c0 + ivec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
      vec3 c, kc; float r; bool gl;
      if (!speckAt(cell, qe, c, r, gl, kc) || !gl) continue;
      vec3 v = c - q; float d = length(v); if (d <= r * 1.001) continue;
      float wn = speckNear(d); if (wn <= 0.0) continue;
      v /= d; float cs = dot(nq, v); if (cs <= 0.0) continue;
      float s = r / d, om = wn * 6.2831853 * (1.0 - sqrt(max(0.0, 1.0 - s * s))), w = dot(kc, vec3(0.2126, 0.7152, 0.0722)) * om * cs;
      if (w <= 0.0) continue;
      ws += w;
      float pk = w / ws;                       // (one number for the whole reservoir: rescaled after each choice)
      if (u < pk) { u /= pk; wk = w; best = kc * om; Lk = v; dk = d - r; } else u = min((u - pk) / max(1.0 - pk, 1e-7), 0.99999988);
    }
    if (wk <= 0.0) return vec3(0.0);
    L = rot * (Lk * SPECK_G); dl = dk;
    return vSpkL * SPECK_K * best * ws / wk;
  }
  // the glowing specks' mean emission along o + t d over (0, t1), weighted 1 - speckNear(t) when the hit at o took the
  // near specks' light (excl; t: the distance from o, the hit) - 8 midpoints over the region's span past a cell from o, 2
  // over the ramp from half a cell to a cell. Per length: (specks per volume = vSpkP.y / h^3 x their region's keep x the
  // glowing share) x pi E[r^2] (13/12 of the mean's square; px sizes: from the eye e) x SPECK_K x their mean glow
  // (E[0.2 + 0.8 u^2] = 7/15)
  vec3 speckGlow(vec3 o, vec3 d, float t1, vec3 e, bool excl) {
    mat3 ti = transpose(rot); vec3 q = ti * (o - ctr), w = ti * d, qe = ti * (e - ctr);
    float a = 0.0, b = t1, h = vSpkP.x;
    if (vSpkR.x < 0.5) {
      if (abs(w.z) > 1e-6) { float ta = (-vSpkR.z - q.z) / w.z, tb = (vSpkR.z - q.z) / w.z; a = max(a, min(ta, tb)); b = min(b, max(ta, tb)); }
      else if (abs(q.z) > vSpkR.z) return vec3(0.0);
      // (and to 4 sideways widths of the view axis: a ray along the slab or leaving the scene - t1 1e9 - kept its 8
      // samples where the specks are, not spread over its whole length past the Gaussian)
      float A = dot(w.xy, w.xy), B = dot(q.xy, w.xy), C = dot(q.xy, q.xy) - 16.0 * vSpkR.w * vSpkR.w;
      if (A > 1e-12) { float D = B * B - A * C; if (D <= 0.0) return vec3(0.0); float sD = sqrt(D); a = max(a, (-B - sD) / A); b = min(b, (-B + sD) / A); }
      else if (C > 0.0) return vec3(0.0);
    } else {
      float bq = dot(q, w), D = bq * bq - dot(q, q) + vSpkR.z * vSpkR.z;
      if (D <= 0.0) return vec3(0.0);
      float sD = sqrt(D); a = max(a, -bq - sD); b = min(b, -bq + sD);
    }
    if (b <= a) return vec3(0.0);
    float ra = excl ? max(a, 0.5 * h) : a, rb = excl ? min(b, h) : a, fa = excl ? max(a, h) : a;   // (the ramp; the rest)
    float s = 0.0;
    for (int i = 0; i < 10; i++) {
      bool nr = i >= 8; float lo2 = nr ? ra : fa, len = nr ? rb - ra : b - fa;
      if (len <= 0.0) continue;
      float t = lo2 + len * ((nr ? float(i - 8) : float(i)) + 0.5) / (nr ? 2.0 : 8.0);
      vec3 x = q + w * t;
      float rc = length(x), keep = vSpkR.x < 0.5 ? exp(-0.5 * dot(x.xy, x.xy) / (vSpkR.w * vSpkR.w)) : (rc >= vSpkR.y && rc <= vSpkR.z ? 1.0 : 0.0);
      float r = min(vSpkP.z * (vSpkP.w > 0.0 ? length(x - qe) * vSpkP.w : 1.0), 0.3 * h);
      s += keep * r * r * len / (nr ? 2.0 : 8.0) * (nr ? 1.0 - speckNear(t) : 1.0);
    }
    return s * vSpkL * SPECK_K * vSpkP.y / (h * h * h) * vSpkC.w * 3.14159265 * (13.0 / 12.0) * (7.0 / 15.0) * vSpkC.rgb;
  }
#endif
  `;
  // Two programs from one source: SCENE 1 with a page scene's inputs (traceScene), SCENE 0 the map alone - without the
  // proxy, the G-buffer and the slice shading, and with one traceHit per bounce. (The scene's parts made the program
  // of a plain map 2.3 times longer; a Direct3D driver inlines traceHit at every call, and the plain view's switch to
  // ray tracing went from immediate to ~20 s of compilation.)
  // vol: the VOLUMETRIC variant (VOL_GLSL; without it the programs of before)
  // specks: SPECKS defined too (VOL_GLSL's specks; undefined, the text the preprocessor passes is that of before)
  const FS_RAY_OF = (scene, vol = false, specks = false) => RAY_GLSL + '\n#define SCENE ' + (scene ? 1 : 0) + '\n#define VOLUMETRIC ' + (vol ? 1 : 0) + '\n' + (vol && specks ? '#define SPECKS 1\n' : '') + `
  uniform bool hasScene; uniform bool useMap; uniform bool rtOver; uniform sampler2D rtCol; uniform sampler2D rtDep; uniform sampler2D rtNorm;
  uniform sampler2D rtScene; uniform sampler3D rtVox; uniform bool useVox; uniform vec3 rtVoxLo; uniform vec3 rtVoxSz; uniform float voxSkip; uniform float rtZA; uniform float rtZB;
  uniform float mapAlpha; uniform bool rtZone; uniform sampler3D rtZw; uniform float rtZero; uniform float rtNear;
  uniform vec3 rtFog; uniform float rtCtx; uniform bool rtScol; uniform sampler3D rtScolT; uniform vec3 rtSq;
  uniform int rtDebug;            // 1: the voxel proxy as seen (its colour x its normal's light), for checking its fit
  uniform int rtPlane; uniform float rtPlaneK; uniform float rtOccR; uniform float rtExp;   // over: the slice's axis (-1 a slab / none), occlusion reach, exposure
  float skipNow;                  // the proxy's skip near a ray's start (voxSkip; 0 for rays off the slice, which is not in it)
  float dz(vec3 q) {                               // the map's density, pulled to 0 outside a zone (modelview's dens)
    float v = d(q);
#if SCENE
    if (rtZone && v > rtZero) v = rtZero + (v - rtZero) * textureLod(rtZw, q, 0.0).r;
#endif
    return v;
  }
  bool mapIn(vec3 q) { return useMap && all(greaterThanEqual(q, vec3(0))) && all(lessThanEqual(q, vec3(1))) && dz(q) >= iso; }
  // the proxy has its own box (rtVoxLo, rtVoxSz in box units: Place molecules' copies stand out of a flat micrograph's box)
  vec3 vq(vec3 q) { return ((q - 0.5) * ext - rtVoxLo) / rtVoxSz; }
  float vx(vec3 q) { vec3 u = vq(q); return any(lessThan(u, vec3(0))) || any(greaterThan(u, vec3(1))) ? 0.0 : textureLod(rtVox, u, 0.0).a; }
  vec3 mapGrad(vec3 q, vec3 e) {
    return vec3(dz(q+vec3(e.x,0,0))-dz(q-vec3(e.x,0,0)),dz(q+vec3(0,e.y,0))-dz(q-vec3(0,e.y,0)),dz(q+vec3(0,0,e.z))-dz(q-vec3(0,0,e.z)))/(e*ext);
  }
  float fogAt(float z) {                           // the page's depth cue (modelview FOG_GLSL): 0 none .. 1 the background
    if (rtFog.z <= 0.0) return 0.0;
    float t = clamp((z - rtFog.x) / max(rtFog.y - rtFog.x, 1e-5), 0.0, 1.0);
    return rtFog.z * t * t * (3.0 - 2.0 * t);
  }
#if VOLUMETRIC
  float volD(vec3 q) { return dz(q); }
  vec3 volAlbedo(vec3 q) {
    vec3 c = useCol ? ramp(textureLod(col, q, 0.0).r) : base;
#if SCENE
    if (rtScol) { vec4 sc = textureLod(rtScolT, q * rtSq, 0.0); c = mix(c, sc.rgb, sc.a); }
#endif
    return pow(max(c, vec3(0)), vec3(2.2));
  }
` + VOL_GLSL + `
#endif
  // the first surface from origin along direction in [minT, maxT]: 0 none, 1 the map, 2 the scene's voxel proxy (withVox:
  // the rays after the first hit). A ray that starts inside the proxy (just off a model surface) leaves it before it can
  // hit it, and the proxy is not looked at within voxSkip (2.5 of its voxels) of the start: a ray off a ribbon's face
  // re-entered the fat proxy of its own strand, and the model came out black. A transparent map is seen but casts no shadow and stops no bounce (as in the
  // regular renderer: a model inside a 65 % transparent shell came out black when the shell absorbed its light)
  // a mesh surface (mesh 1): a crossing counts only where it meets the voxel planes (onMeshLine); meshHit: the last hit was one
  bool meshHit;
  int traceHit(vec3 origin, vec3 direction, float minT, float maxT, bool withVox, out vec3 p, out vec3 n, out vec3 colour) {
    bool mapOn = !withVox || (mapAlpha >= 1.0 && mesh == 0);
    meshHit = false;
    vec3 safeDir = mix(direction, vec3(1e-8), lessThan(abs(direction),vec3(1e-8)));
    vec3 bl = -ext*0.5, bh = ext*0.5;                // the map's box, with the proxy's when the ray looks at it
#if SCENE
    if (withVox && useVox) { bl = useMap ? min(bl, rtVoxLo) : rtVoxLo; bh = useMap ? max(bh, rtVoxLo + rtVoxSz) : rtVoxLo + rtVoxSz; }
#endif
    vec3 a = (bl-origin)/safeDir, b = (bh-origin)/safeDir;
    vec3 lo = min(a,b), hi = max(a,b);
    float nearT = max(max(lo.x,lo.y),lo.z), farT = min(min(hi.x,hi.y),hi.z);
    float t = max(max(nearT,0.0), minT);
    farT = min(farT, maxT);
    if (farT < t) return 0;
    bool capIn;                                      // (the clip: the ray's part in the slab; capIn - it starts on a plane)
    if (!clipRay(origin, direction, t, farT, capIn)) return 0;
    capIn = capIn && (rtClipM & 2) != 0;
    vec3 sz = vec3(textureSize(vol,0)), e = 1.0/sz;
    float dt = 0.65 / max(max(sz.x,sz.y),sz.z);
    float previousT = t, tf0 = -1.0;
    vec3 q0 = (origin+direction*t)/ext+0.5;
    bool previousInside = mapOn && mapIn(q0);
#if SCENE
    bool wv = withVox && useVox;
    bool previousVox = wv && vx(q0) >= 0.5;
#endif
    int kind = previousInside && ((nearT > 0.0 && nearT >= minT) || capIn) && mesh == 0 && (mapAlpha >= 1.0 || randomFloat() < mapAlpha) ? 1 : 0;
    bool capHit = kind == 1 && capIn;                // (entered the slab inside the density: the cut face)
    for (int i=0;i<2048;i++) {
      if (kind != 0 || t >= farT) break;
      previousT = t; t = min(t + dt, farT);
      vec3 q = (origin+direction*t)/ext+0.5;
      bool inside = mapOn && mapIn(q);
      if (inside != previousInside) {
        float left = previousT, right = t;
        for (int j=0;j<6;j++) {
          float mid = (left+right)*0.5;
          if (mapIn((origin+direction*mid)/ext+0.5)==previousInside) left=mid; else right=mid;
        }
        float th = (left+right)*0.5, keep = mapAlpha;
        if (mesh == 1) {
          bool fr = !mFront || tf0 < 0.0 || th - tf0 <= mFrontB;   // (the front layer only: the first crossing's)
          if (tf0 < 0.0) tf0 = th;
          if (fr && onMeshLine((origin+direction*th)/ext+0.5, th, 1.0)) { t = th; kind = 1; meshHit = true; break; }
          keep = 0.0;
        } else if (keep < 1.0) {                   // a transparent surface: kept with its opacity, the way out fainter
          vec3 g = mapGrad((origin+direction*th)/ext+0.5, e);
          float nv = dot(g,g) > 1e-10 ? abs(dot(normalize(g), direction)) : 1.0;
          keep = (previousInside ? 0.4 : 1.0) * (mapAlpha + (1.0 - mapAlpha) * 0.75 * pow(1.0 - nv, 2.0));
        }
        if (keep >= 1.0 || (keep > 0.0 && randomFloat() < keep)) { t = th; kind = 1; break; }
      }
      previousInside = inside;
#if SCENE
      if (wv) {
        bool iv = t - minT > skipNow && vx(q) >= 0.5;
        if (iv && !previousVox) {
          float left = previousT, right = t;
          for (int j=0;j<6;j++) { float mid = (left+right)*0.5; if (vx((origin+direction*mid)/ext+0.5) >= 0.5) right=mid; else left=mid; }
          t = (left+right)*0.5; kind = 2; break;
        }
        previousVox = iv;
      }
#endif
    }
    if (kind == 0) return 0;
    p=origin+direction*t;
    vec3 q=p/ext+0.5;
#if SCENE
    if (kind == 2) {
      vec3 ev = rtVoxSz/vec3(textureSize(rtVox,0))/ext;   // a proxy voxel in the map's texture units
      vec3 g = vec3(vx(q+vec3(ev.x,0,0))-vx(q-vec3(ev.x,0,0)),vx(q+vec3(0,ev.y,0))-vx(q-vec3(0,ev.y,0)),vx(q+vec3(0,0,ev.z))-vx(q-vec3(0,0,ev.z)))/(ev*ext);
      n = dot(g,g)>1e-10 ? -normalize(g) : -direction;
      if (dot(n,direction)>0.0) n=-n;
      vec4 s = textureLod(rtVox, vq(q), 0.0);
      colour = pow(clamp(s.rgb / max(s.a, 1e-3), 0.0, 1.0), vec3(2.2));
      return 2;
    }
#endif
    vec3 grad = mapGrad(q, e);
    n=dot(grad,grad)>1e-10 ? -normalize(grad) : -direction;
    if (capHit) n=clipCapN(direction);
    if (dot(n,direction)>0.0) n=-n;
    vec3 c=useCol ? ramp(textureLod(col,clamp(q-n*e,0.0,1.0), 0.0).r) : base;
#if SCENE
    if (rtScol) { vec4 sc = textureLod(rtScolT, q * rtSq, 0.0); c = mix(c, sc.rgb, sc.a); }
#endif
    if (colorBy==1) {float eyeDistance=length(p-(ctr+rot*vec3(-pan.x,-pan.y,dist)));float depthT=clamp((eyeDistance-dspan.x)/max(dspan.y,1e-4),0.0,1.0);c=mix(front,back,smoothstep(0.0,1.0,depthT));}
    if (meshHit) { n=-direction; if (!useCol) c=mix(c,vec3(0.30,0.56,1.0),0.6); }   // (as FS's mesh: bluer, facing the eye)
    colour=pow(max(c,vec3(0)),vec3(2.2));
    return 1;
  }
  void main() {
    rtBegin();
#if VOLUMETRIC
    vBegin();
#endif
    vec2 jitter=rtJitter;
    vec3 eye, origin, direction;
    cameraRay(!hasScene, eye, origin, direction);   // (a scene's depth of field is the screen pass's: its G-buffer is a pinhole's)
    vec3 forward=rot*vec3(0,0,-1);
    float cosF=max(dot(direction,forward),1e-4);
    // the scene's first hit at the sample's pixel: its distance along the ray, normal and albedo
    float tScene=1e9; vec3 sN=vec3(0.0,0.0,1.0), sC=vec3(0.0);
#if SCENE
    if (hasScene) {
      ivec2 tp=clamp(ivec2(gl_FragCoord.xy+jitter),ivec2(0),textureSize(rtCol,0)-1);
      vec4 mc=texelFetch(rtCol,tp,0);
      float dp=texelFetch(rtDep,tp,0).r;
      if (mc.a>0.5 && dp<1.0) {
        float zm=rtZB/(2.0*dp-1.0+rtZA);
        tScene=zm/cosF;
        sN=normalize(rot*(texelFetch(rtNorm,tp,0).xyz*2.0-1.0));
        vec3 c=mc.rgb;
        if (mc.a<0.875) c=mix(c,vec3(dot(c,vec3(0.299,0.587,0.114))),rtCtx);   // a focus's context: greyer
        sC=pow(clamp(c,0.0,1.0),vec3(2.2));
        if (rtOver) {                              // behind a slice / slab / box edge of the regular picture: not traced
          float code=texelFetch(rtScene,tp,0).a, own=clamp((tScene-dist+1.0)*0.5,0.0,0.99);
          if (code<own-0.004) tScene=1e9;
        }
      }
    }
    skipNow=voxSkip;
    if (rtOver) {
      // the regular picture's own front-most thing (a tomogram slice or slab, the box edges; no molecule in front of it): its
      // colour as drawn, times the share of its light the molecules leave it - the key light (a shadow ray) and the
      // environment (an occlusion ray of rtOccR) against the proxy, 1 where nothing is near, so an open slice is unchanged.
      // Written as the radiance the screen pass tone-maps back to that colour (rtExp: its exposure)
      ivec2 tq=clamp(ivec2(gl_FragCoord.xy+jitter),ivec2(0),textureSize(rtScene,0)-1);
      vec4 sc=texelFetch(rtScene,tq,0);
      if (tScene>1e8) {
        if (sc.a>=0.995 || !useVox) { rtEnd(vec3(0.0),0.0); return; }
        // where: the slice plane itself (rtPlaneK along its axis) - the depth code is 8 bits, its steps drew contour arcs
        // in the shadows - unless the code says something else is there (a box edge); a slab: the code's depth
        float tc=sc.a*2.0+dist-1.0, tp=tc;
        if (rtPlane>=0) { float dk=direction[rtPlane]; if (abs(dk)>1e-6) { float t=(rtPlaneK-origin[rtPlane])/dk; if (t>0.0 && abs(t-tc)<0.02) tp=t; } }
        vec3 p=origin+direction*tp;
        vec3 n=rtPlane==0 ? vec3(1,0,0) : rtPlane==1 ? vec3(0,1,0) : rtPlane==2 ? vec3(0,0,1) : -direction;
        if (dot(n,direction)>0.0) n=-n;
        skipNow=0.0;
        vec3 hp,hn,hc; float eps=0.5*rtVoxSz.x/float(textureSize(rtVox,0).x);
        vec3 K=normalize(rot*keyDir); mat3 lb=basis(K);
        float ph=6.2831853*randomFloat(), lr=material.z*sqrt(randomFloat());
        vec3 L=normalize(K+lb*vec3(lr*cos(ph),lr*sin(ph),0));
        float kw=lightParams.y*max(dot(n,L),0.0)*1.5, aw=material.w*lightParams.x;
        // (a point inside the proxy's edge - a copy's foot on the slice - is under it: shaded; a ray from inside would
        // leave the proxy unseen, and a bright rim ringed every copy)
        // (a contact shadow, not black: the proxy's edge is a voxel wider than the copy)
        bool under=vx((p+n*eps)/ext+0.5)>=0.5;
        float vis=kw>0.0 && traceHit(p+n*eps,L,0.0,1e9,true,hp,hn,hc)!=0 ? 0.0 : 1.0;
        float occ=1.0;                   // fading with the hit's distance (a cut at rtOccR drew arcs round the copies)
        if (traceHit(p+n*eps,cosineDirection(n),0.0,rtOccR,true,hp,hn,hc)!=0) { float u=length(hp-p)/max(rtOccR,1e-6); occ=u*u; }
        float f=under ? 0.45 : aw+kw>1e-4 ? (aw*occ+kw*vis)/(aw+kw) : 1.0;
        vec3 c=sc.rgb*f;
        rtEnd(displayToRadiance(c),1.0);
        return;
      }
    }
#endif
    float tStart=0.0, tMax=rtFog.z>=0.999 ? rtFog.y/cosF : 1e9;
    { vec3 fw=rot*vec3(0,0,1); float sd=dot(direction,fw);
      if (sd<-1e-6) tStart=max(0.0,(rtNear-dot(origin-ctr,fw))/sd); }        // a focus's near plane (modelview clipm 3)
    vec3 throughput=vec3(1),radiance=vec3(0); float coverage=0.0;
    float epsilon=0.9/max(max(float(textureSize(vol,0).x),float(textureSize(vol,0).y)),float(textureSize(vol,0).z));
    // One traceHit in the loop (rt-startup, as modelview's FS_TRACE): the path's rays and their shadow rays take turns, a
    // shadow ray being the step after the hit that asked for it. A Direct3D compiler inlines every call: with a call per
    // ray kind the map's march was compiled three times (ANGLE D3D11 on WARP: 18.3 s for the colour program). The numbers
    // are drawn in the same order as before (a shadow ray draws none: an opaque map, or no map for a see-through one)
    int bounce=0; bool shadow=false, catcher=false, done=false; vec3 so=vec3(0.0), sd=vec3(0.0,0.0,1.0), lit=vec3(0.0); float sl=1e9, catFade=0.0;
#if VOLUMETRIC
    // the haze's transmittance to the camera ray's first event and its in-scatter before it (premultiplied); vZ: the
    // surface behind a cloud event (the depth code of the denoiser and the outlines); dir0: the camera ray's direction.
    // The haze's in-scatter sample asks for a shadow ray of its own (hz*): it is traced first, the one the hit asked for
    // waits (ev*) - the cloud's tracking draws its numbers in the order of before. One traceHit and one cloudWalk a step
    float vT=1.0, vZ=1e9, hzL=1e9, evL=1e9; vec3 vPre=vec3(0.0), dir0=direction, hzO=vec3(0.0), hzD=vec3(0.0,0.0,1.0), hzLit=vec3(0.0), evO=vec3(0.0), evD=vec3(0.0,0.0,1.0), evLit=vec3(0.0);
    bool hzWait=false, hzNow=false, evWait=false;
#ifdef SPECKS
    bool kNee=false;                               // (the last hit took the near specks' light: speckLight)
#endif
    for (int step=0;step<8;step++) {
      if (hzWait) { hzWait=false; hzNow=true; evWait=shadow; evO=so; evD=sd; evL=sl; evLit=lit; shadow=true; so=hzO; sd=hzD; sl=hzL; lit=hzLit; }
#else
    for (int step=0;step<6;step++) {
#endif
      if (!shadow && (done || bounce>bounceCount || bounce>=3)) break;
      vec3 p,n,c; int kind;
      bool cam=!shadow && bounce==0;
      // the bounces look as far as ambient occlusion's reach: what lies beyond does not hide the environment
      float t0=cam ? tStart : 0.0, t1=shadow ? sl : cam ? tMax : aoReach();
      bool vox=!cam, skip=false;
#if SCENE
      bool dbg=cam && rtDebug==1;
      if (cam) t1=min(tScene,tMax);
      if (dbg) { t0=0.0; t1=1e9; vox=true; }
      skip=cam && rtOver && !dbg;
#endif
      kind=skip ? 0 : traceHit(shadow ? so : origin,shadow ? sd : direction,t0,t1,vox,p,n,c);
#if VOLUMETRIC
      // the cloud along this step's ray: a path ray's first collision before what it met (delta tracking; tS: that
      // surface, the floor or the ray's reach), or a shadow ray's transmittance to its light when nothing blocks it (ratio
      // tracking; the shadow catcher's ray: none)
      float tS=kind!=0 ? length(p-origin) : cam ? 1e9 : aoReach();
#if SCENE
      if (cam && kind==0 && tScene<min(tMax,1e8)) tS=tScene;
#endif
      if (!shadow && rtFloorMode==2) { float tq=floorT(origin,direction); if (tq>0.0 && tq<tS && floorFade(origin+direction*tq)>0.0) tS=tq; }
      bool walk=vCloud>0 && (!shadow || (kind==0 && (hzNow || !catcher)));
      float wv=walk ? cloudWalk(shadow ? so : origin,shadow ? sd : direction,shadow ? 0.0 : t0,shadow ? sl : tS,shadow) : shadow ? 1.0 : -1.0;
#endif
      if (shadow) {
        shadow=false;
#if VOLUMETRIC
        if (hzNow) {                             // the haze's shadow ray: its light through the media; then the hit's own
          if (kind==0) vPre+=lit*wv*hazeTr(so,sd,sl);
          hzNow=false;
          if (evWait) { evWait=false; shadow=true; so=evO; sd=evD; sl=evL; lit=evLit; }
          continue;
        }
#endif
        if (catcher) { coverage=kind!=0 ? 0.65*catFade : 0.0; break; }   // (no first hit: the background's depth - no outlines on it)
#if VOLUMETRIC
        if (kind==0) radiance+=lit*wv*hazeTr(so,sd,sl);   // (through the cloud and the haze too)
#else
        if (kind==0) radiance+=lit;
#endif
        continue;
      }
#if SCENE
      if (dbg) { if (kind==2) { radiance=c*(0.3+0.7*max(dot(n,-direction),0.0)); coverage=1.0; } break; }
      if (cam) {
        if (kind==0 && tScene<min(tMax,1e8)) { kind=2; p=origin+direction*tScene; n=dot(sN,direction)>0.0 ? -sN : sN; c=sC; }
        if (kind!=0) coverage=1.0-fogAt(length(p-origin)*cosF);
      }
#else
      if (cam && kind!=0) coverage=1.0-fogAt(length(p-origin)*cosF);
#endif
#if VOLUMETRIC
      // the media before the surface (or the floor) the ray meets: a cloud event (kind 4) and, on the camera ray, the haze
      bool med=false;
#ifdef SPECKS
      float tk=-1.0; vec3 kc=vec3(0.0); bool kGlow=false;
#endif
      {
        float tc=wv;
#ifdef SPECKS
        // a speck before the cloud's event and what the camera ray met (not beyond a shadow catcher): the event instead
        if (bounce==0) { float lim=tc>0.0 ? tc : tS, tq=floorT(origin,direction); if (rtFloorMode==1 && tq>0.0) lim=min(lim,tq); tk=speckHit(origin,direction,t0,lim,kc,kGlow); }
        // a bounce ray (speck light on): the far specks' glow before what it met (the reach: to the region's end when it
        // met nothing - the occlusion's is the environment's; the floor stops it)
        else if (vSpkL>0.0) {
          float tq=floorT(origin,direction), lim=tc>0.0 ? tc : kind==0 ? 1e9 : tS;
          if (rtFloorMode==2 && tq>0.0 && tq<lim && floorFade(origin+direction*tq)>0.0) lim=tq;
          radiance+=throughput*speckGlow(origin,direction,lim,eye,kNee);
        }
        if (tk>0.0) tc=tk;
#endif
        if (bounce==0 && vHaze==1) {
          vec3 xh; float wh; vT=hazeAt(origin,direction,tc>0.0 ? tc : tS,xh,wh);
          if (wh>0.0) {
            vPre+=wh*vHazeC*mediumAmbient()*rtSizes.z;
            rtHitP=xh; vec3 Lh; vec3 lh=mediumLight(direction,vHazeC,vHazeP.y,Lh);
            if (dot(lh,lh)>0.0) { hzWait=true; hzO=xh; hzD=Lh; hzL=rtLightT; hzLit=wh*lh; }   // (its shadow ray: the next step)
          }
        }
        if (tc>0.0) {
          med=true; kind=4; p=origin+direction*tc; n=-direction; c=cloudAlbedo(p/ext+0.5);
          if (bounce==0) { coverage=1.0-fogAt(tc*cosF); vZ=tS; }
        }
#ifdef SPECKS
        if (tk>0.0) { med=false; kind=5; c=kGlow ? min(kc,vec3(1.0)) : kc; }   // (the denoiser's depth: the speck's own)
#endif
      }
#endif
      // the floor: a surface of the scene (rtFloorMode 2), or a shadow catcher seen by the camera's rays (1): the
      // background, its coverage the share of the light the scene takes from it there
      hitMat=vec2(-1.0);
      float tf=floorT(origin,direction);
      if (tf>0.0 && (kind==0 || tf<length(p-origin)) && (rtFloorMode==2 || bounce==0)) {
        vec3 fp=origin+direction*tf, fn=rtFloorP.xyz;
        float fade=floorFade(fp);
        if (rtFloorMode==1) {                    // the background, darkened where the key light's shadow falls
          vec3 L; float up=catcherRay(L);
          if (up>0.0) { shadow=true; catcher=true; so=fp+fn*epsilon; sd=L; sl=rtLightT; catFade=fade; continue; }
          coverage=0.0;
#if VOLUMETRIC
          if (hzWait) { done=true; continue; }   // (the haze's shadow ray first: the path ends after it)
#endif
          break;
        }
        if (fade<=0.0 && kind==0) {
          if (bounce>0) radiance+=throughput*environment(direction);
#if VOLUMETRIC
          if (hzWait) { done=true; continue; }   // (the haze's shadow ray first: the path ends after it)
#endif
          break;
        }
        if (fade>0.0) {
          kind=3; p=fp; n=fn; c=vec3(0.8); hitMat=vec2(0.9,0.0);
          if (bounce==0) coverage=(1.0-fogAt(tf*cosF))*fade;
        }
      }
      if (kind==0) {
        if (bounce>0) radiance+=throughput*environment(direction);
#if VOLUMETRIC
        if (hzWait) { done=true; continue; }   // (the haze's shadow ray first: the path ends after it)
#endif
        break;
      }
      if (bounce==0) { rtFirst(n,length(p-eye),c); if (kind==3) rtZ=1.0; }    // (the floor: the background's depth code)
      else if (rtAO.y<1.0) { radiance+=throughput*(1.0-rtAO.y)*environment(direction); throughput*=rtAO.y; }   // occlusion's strength
#if VOLUMETRIC
      if (med && bounce==0) rtZ=vZ<1e8 ? clamp((length(origin+direction*vZ-eye)-dist+1.0)*0.5,0.0,0.999) : 1.0;
#endif
      if (rtFirstOnly) break;
#ifdef SPECKS
      // a speck: its glow (emitted: the path ends), or the lights it reflects - a medium's event with its own phase
      // function (the light picked as mediumLight, a shadow ray through the media the next step), then scattered on
      if (kind==5) {
        if (kGlow) { radiance+=throughput*kc; if (hzWait) { done=true; continue; } break; }
        radiance+=throughput*c*mediumAmbient()*rtSizes.z; rtHitP=p; vec3 Lk; vec3 lk=mediumLight(direction,c,vSpkA.w,Lk);
        if (dot(lk,lk)>0.0) { lit=throughput*lk; shadow=true; so=p; sd=Lk; sl=rtLightT; }
        throughput*=c; origin=p; direction=hgSample(direction,vSpkA.w); bounce++; continue;
      }
#endif
#if VOLUMETRIC
      // one shadow ray for a medium's or a surface's light (the next step: through the cloud and the haze too)
      vec3 view=-direction, L, l;
      if (med) { radiance+=throughput*c*mediumAmbient()*rtSizes.z; rtHitP=p; l=mediumLight(direction,c,vCloudP.w,L); }
      else { radiance+=throughput*ambientFill(n,c); rtHitP=p; l=directLight(n,view,c,L); }
      float lT=rtLightT;
#ifdef SPECKS
      // speck light at a surface: the shadow ray goes to the scene's light or to a glowing speck near it (speckLight),
      // picked by their unshadowed light, each divided by its chance (one shadow ray, one random number for the pick)
      kNee=!med && vSpkL>0.0;
      if (kNee) {
        vec3 Ls; float dls; vec3 ls=speckLight(p,n,eye,Ls,dls);
        if (dot(ls,ls)>0.0) {
          float pf; ls*=bsdf(n,view,Ls,c,pf)*max(dot(n,Ls),0.0);
          float a=dot(ls,vec3(0.2126,0.7152,0.0722)), b=dot(l,vec3(0.2126,0.7152,0.0722)), P=a/max(a+b,1e-20);
          if (P>0.0) { if (P>=1.0 || vRand()<P) { l=ls/P; L=Ls; lT=dls; } else l/=1.0-P; }
        }
      }
#endif
      if (dot(l,l)>0.0) { lit=throughput*l; shadow=true; so=med ? p : p+n*epsilon; sd=L; sl=lT; }
      if (med) { throughput*=c; origin=p; direction=hgSample(direction,vCloudP.w); bounce++; continue; }
#else
      vec3 view=-direction;
      radiance+=throughput*ambientFill(n,c);
      rtHitP=p;
      vec3 L; vec3 l=directLight(n,view,c,L);
      if (dot(l,l)>0.0) { lit=throughput*l; shadow=true; so=p+n*epsilon; sd=L; sl=rtLightT; }
#endif
      vec3 next=nextDirection(n,view); float pdf;
      vec3 f=bsdf(n,view,next,c,pdf);
      throughput*=f*max(dot(n,next),0.0)/max(pdf,1e-6);
      if (max(max(throughput.x,throughput.y),throughput.z)<0.0001) done=true;
      origin=p+n*epsilon; direction=next; bounce++;
    }
#if VOLUMETRIC
    if (vHaze==1) {                                // the haze over what the camera ray met (premultiplied by the coverages)
      if (coverage<=0.0 && vT<1.0) { rtN=-dir0; rtZ=1.0; rtA=vHazeC; }   // (the haze alone: the denoiser's guide)
      float C=(1.0-vT)+vT*coverage; vec3 P=vPre+vT*coverage*radiance;
      radiance=C>1e-6 ? P/C : vec3(0.0); coverage=C;
    }
#endif
    rtEnd(radiance,coverage);
  }`;
  const FS_RAY = FS_RAY_OF(true), FS_RAY_MAP = FS_RAY_OF(false), FS_RAY_MAP_V = FS_RAY_OF(false, true);   // (_V: the map alone with the volumetric media)
  const FS_RAY_MAP_VS = FS_RAY_OF(false, true, true);           // (and the specks)
  // a tracer's source with one output (RAY_GLSL RT_OUT k: 0 the colour, 1 the first hit's normal + depth, 2 its albedo)
  const rtOut = (src, k) => src.replace(/^(\s*#version[^\n]*\n)/, `$1#define RT_OUT ${k}\n`);
  // the split tracer's colour sample (one output, an RGBA32F target of its own) added to the sums: part 0 colour x
  // coverage + coverage into sum0, part 1 the squared luminance into sum2's alpha (rtEnd's, from the same numbers)
  const FS_SPLIT = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D smp; uniform int part; out vec4 o;
  void main() { vec4 s = texelFetch(smp, ivec2(gl_FragCoord.xy), 0);
    if (part == 0) { o = s; return; }
    float l = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722)); o = vec4(0.0, 0.0, 0.0, l * l); }`;
  // The path tracer's programs by their source text: one per text for the context's life (ray
  // tracing off and on, a setting changed, a page's scene tracer set again: no compile); made without waiting for the
  // compiler (KHR_parallel_shader_compile: COMPLETION_STATUS polled, the page answers meanwhile), then drawn once into a
  // 1 x 1 scissor and fenced before the first sample ('warm': a driver that compiles more at a program's first draw - a
  // Vulkan pipeline, a Direct3D output layout - does it while the regular picture stays and nothing waits for it).
  // state(pr, wait): 'compiling' -> 'linked' (draw it once and warm()) -> 'warming' -> 'ready'; throws when the link
  // failed. Without the extension, or wait (an export), the link is read at once (the read waits for the compiler).
  const WARM_MAX_MS = 10000;
  // Loading the path tracer: the note over the view while its programs compile (the viewer's rtLoadNote), and how long
  // the view waits for them before it keeps the regular renderer (RT_LOAD_MAX_MS; opts.rtLoadMaxMs). Windows, RTX 5080,
  // ANGLE Direct3D 11, fancy look: the map tracer's programs 8.4 s, the map + model tracer's 13.8 s on the driver's
  // threads (Edge, Chrome: KHR_parallel_shader_compile); Firefox has no such extension and each program's first look
  // waits for its compile on the page's thread (map 7.7 + 2.1 + 2.4 s, map + model 14.7 + 4.9 + 6.8 s).
  // phase 'loading' | 'slow' (gave up) | 'failed' -> {spin, title, sub, reason} (reason: the panels' status line)
  const RT_LOAD_MAX_MS = 60000;
  function rtLoadText(phase, ms = 0, parallel = true, limitMs = RT_LOAD_MAX_MS, why = '') {
    if (phase === 'loading') return {spin: true, title: `Loading the ray tracer… ${Math.max(0, Math.floor(ms / 1000))} s`,
      sub: parallel ? 'The regular picture is shown until it is ready.'
        : 'The view stays still until it is ready; this browser may pause the page for a few seconds at the end.'};
    if (phase === 'slow') {
      const reason = `The ray tracer did not load within ${Math.round(limitMs / 1000)} s on this computer; using the regular renderer. Turn ray tracing off and on to try again.`;
      return {spin: false, title: 'The ray tracer did not load', sub: `It took over ${Math.round(limitMs / 1000)} s on this computer. The regular renderer is shown; turn ray tracing off and on to try again.`, reason};
    }
    if (phase === 'failed') return {spin: false, title: 'The ray tracer could not be loaded', sub: why || 'Using the regular renderer.', reason: why};
    return null;
  }
  function rtPrograms(gl, vs, {parallel = null, mark = () => {}} = {}) {
    const cache = new Map();
    function make(fs, name) {
      const t = performance.now();
      const pr = gl.createProgram(), f = gl.createShader(gl.FRAGMENT_SHADER);
      gl.shaderSource(f, fs); gl.compileShader(f);
      gl.attachShader(pr, vs); gl.attachShader(pr, f);
      gl.bindAttribLocation(pr, 0, 'p');
      gl.linkProgram(pr);
      const locs = new Map();
      pr.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(pr, n)); return locs.get(n); };
      pr.pending = true; pr.frag = f; pr.t0 = performance.now(); pr.label = name; pr.polls = 0; pr.pollMax = 0; pr.warm = false; pr.fence = null;
      mark('issue ' + name, pr.t0 - t, {chars: fs.length});
      return pr;
    }
    function state(pr, wait) {
      if (pr.lost) throw new Error('the WebGL context was lost');   // (forget(): never drawn again)
      if (pr.pending) {
        if (parallel && !wait) {
          const t = performance.now(), done = gl.getProgramParameter(pr, parallel.COMPLETION_STATUS_KHR), dt = performance.now() - t;
          pr.polls++; pr.pollMax = Math.max(pr.pollMax, dt);
          if (!done) return 'compiling';
        }
        const t = performance.now(), ok = gl.getProgramParameter(pr, gl.LINK_STATUS), dt = performance.now() - t;
        if (!ok) { const log = gl.getShaderInfoLog(pr.frag) || gl.getProgramInfoLog(pr); cache.forEach((v, k) => { if (v === pr) cache.delete(k); }); throw new Error(log || 'link failed'); }
        pr.pending = false; pr.ms = performance.now() - pr.t0;
        mark('ready ' + pr.label, pr.ms, {linkStatusMs: Math.round(dt * 10) / 10, polls: pr.polls, pollMaxMs: Math.round(pr.pollMax * 10) / 10, waited: !!wait || !parallel});
      }
      if (pr.warm || wait) return 'ready';
      if (!pr.fence) return 'linked';
      const F = pr.fence;
      if (!F.done) {
        // (a fence that failed - WAIT_FAILED - or has not signalled within WARM_MAX_MS ends the warming all the same:
        // the samples start, and wait for the GPU as any draw does; otherwise "Preparing the ray tracer" would poll
        // every 30 ms for ever)
        const r = gl.clientWaitSync(F.f, F.polled ? 0 : gl.SYNC_FLUSH_COMMANDS_BIT, 0), age = performance.now() - F.t; F.polled = true;
        const ok = r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED, failed = r === gl.WAIT_FAILED;
        if (!ok && !failed && age < WARM_MAX_MS) return 'warming';
        F.done = true; gl.deleteSync(F.f);
        mark((ok ? 'warm ' : failed ? 'warm fence failed ' : 'warm timed out ') + F.names.join(', '), age);
      }
      pr.warm = true; pr.fence = null;
      return 'ready';
    }
    // after one draw of each of these programs (the caller's, 1 x 1): a fence they share; ready when it signals
    function warm(prs) {
      const list = prs.filter(pr => !pr.pending && !pr.warm && !pr.fence);
      if (!list.length) return;
      const f = typeof gl.fenceSync === 'function' ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
      if (!f) { list.forEach(pr => { pr.warm = true; }); return; }
      gl.flush();
      const F = {f, polled: false, done: false, t: performance.now(), names: list.map(pr => pr.label)};
      list.forEach(pr => { pr.fence = F; });
    }
    function drop() {
      for (const pr of new Set(cache.values())) { if (pr.fence && !pr.fence.done) { pr.fence.done = true; gl.deleteSync(pr.fence.f); } gl.deleteProgram(pr); }
      cache.clear();
    }
    // a lost context: its programs and fences are gone with it - none is kept or used again (state() throws for one a
    // caller still holds), the next get() makes a new one
    function forget() {
      for (const pr of cache.values()) { pr.lost = true; pr.fence = null; }
      cache.clear();
    }
    return {
      get(fs, name = 'program') { let pr = cache.get(fs); if (!pr) { pr = make(fs, name); cache.set(fs, pr); } return pr; },
      has: fs => cache.has(fs), state, warm, drop, forget, get size() { return cache.size; },
      made: fs => { const pr = cache.get(fs); return !!pr && !pr.pending; },   // (compiled and its link read: no wait)
    };
  }
  const FS_ACCUM = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D fresh; uniform sampler2D history; uniform int count;
  out vec4 o;
  void main(){ivec2 p=ivec2(gl_FragCoord.xy);vec4 s=texelFetch(fresh,p,0);
    o=count==0 ? s : mix(texelFetch(history,p,0),s,1.0/float(count+1));}`;
  // The sums (rt-quality: samples added by blending into float targets; a GPU without float blending keeps FS_ACCUM's
  // running mean and no denoiser): sum0 = colour x coverage + coverage and sum2 = albedo x coverage + squared luminance
  // (both RGBA32F, every sample: the variance's moments over the colour's samples - a squared luminance that stops
  // at 64 samples while the mean goes on reads a changing mean as no variance), sum1 =
  // first-hit normal + depth code over the first auxN samples (RGBA16F). FS_RESOLVE: the mean (den 0), or the
  // denoiser's input - the illumination (colour / albedo) and its variance (the mean's: the samples' variance / count;
  // from the 3 x 3 neighbourhood for the first 4 samples). FS_ATROUS: one level of the edge-aware a-trous wavelet filter
  // (5 x 5 B3 spline at a step of 1, 2, 4, 8 px; weights from the normal, the depth over its local slope and the
  // luminance over 2 - 4 x its standard deviation - SVGF's edge stops, Schied et al. 2017; Dammertz et al. 2010), the last level
  // multiplied by the albedo again and mixed with the mean by the denoiser's strength. As samples gather, the variance and
  // so the filter shrink: the image converges to the plain mean.
  const ATROUS_HEAD = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D sum0; uniform sampler2D sum1; uniform sampler2D sum2; uniform float count; uniform float auxN;
  uniform float albN;             // the albedo's samples (0: count; the split tracer of Direct3D: the first auxN)
  const float EPS_A = 0.02;
  vec4 S0(ivec2 p) { return texelFetch(sum0, p, 0) / count; }
  vec4 S1(ivec2 p) { return texelFetch(sum1, p, 0) / auxN; }
  vec4 S2(ivec2 p) { vec4 s = texelFetch(sum2, p, 0); return vec4(s.rgb / (albN > 0.0 ? albN : count), s.a / count); }   // (squared luminance: every sample, as the colour)
  float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
  vec3 albedoAt(ivec2 p) { return max(S2(p).rgb, vec3(EPS_A)); }
  `;
  const FS_RESOLVE = ATROUS_HEAD + `
  uniform int den; out vec4 o;
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(sum0, 0) - 1;
    vec4 c = S0(p);
    if (den == 0) { o = c; return; }
    // nothing to take the albedo off (background, a slice drawn as is): variance -1, the filter leaves it out (its colour
    // over the floor albedo, a huge "illumination", had blown up its neighbours' variance and blurred PlaceMolecules'
    // copies against the micrograph)
    if (S2(p).r + S2(p).g + S2(p).b < 3.0 * EPS_A * c.a || c.a < 1e-4) { o = vec4(c.rgb, -1.0); return; }
    vec3 il = c.rgb / albedoAt(p);
    float v;
    if (auxN >= 4.0) v = max(0.0, S2(p).a - lum(c.rgb) * lum(c.rgb)) / count / max(lum(albedoAt(p)) * lum(albedoAt(p)), 1e-4);
    else {                                          // the first samples: the spread of the illumination about this pixel
      float s = 0.0, s2 = 0.0, k = 0.0;
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        ivec2 q = clamp(p + ivec2(x, y), ivec2(0), mx);
        vec4 cq = S0(q);
        if (S2(q).r + S2(q).g + S2(q).b < 3.0 * EPS_A * cq.a || cq.a < 1e-4) continue;
        float l = lum(cq.rgb / albedoAt(q)); s += l; s2 += l * l; k += 1.0;
      }
      s /= max(k, 1.0); v = max(0.0, s2 / max(k, 1.0) - s * s);
    }
    o = vec4(il, v);
  }`;
  const FS_ATROUS = ATROUS_HEAD + `
  uniform sampler2D cur; uniform int stepPx; uniform bool last; uniform float strength; uniform float sigL; out vec4 o;
  const float H[3] = float[3](0.375, 0.25, 0.0625);
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(sum0, 0) - 1;
    vec4 c0 = texelFetch(cur, p, 0), a0 = S1(p), m0 = S0(p);
    vec3 alb = albedoAt(p);
    if (c0.a < 0.0) { o = last ? m0 : c0; return; }            // (FS_RESOLVE: not filtered)
    vec3 n0 = a0.xyz / max(length(a0.xyz), 1e-4);
    float gz = 0.5 * max(abs(S1(min(p + ivec2(1, 0), mx)).w - S1(max(p - ivec2(1, 0), ivec2(0))).w),
                         abs(S1(min(p + ivec2(0, 1), mx)).w - S1(max(p - ivec2(0, 1), ivec2(0))).w));
    float vb = 0.0, wb = 0.0;                      // the variance blurred 3 x 3 (SVGF: a steadier edge stop)
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      float k = (x == 0 ? 0.5 : 0.25) * (y == 0 ? 0.5 : 0.25), vq = texelFetch(cur, clamp(p + ivec2(x, y), ivec2(0), mx), 0).a;
      if (vq >= 0.0) { vb += k * vq; wb += k; }
    }
    float l0 = lum(c0.rgb), sd = sqrt(max(vb / wb, 0.0));
    vec3 sum = vec3(0.0); float wsum = 0.0, vsum = 0.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
      ivec2 q = p + ivec2(x, y) * stepPx;
      if (any(lessThan(q, ivec2(0))) || any(greaterThan(q, mx))) continue;
      vec4 c = texelFetch(cur, q, 0), a = S1(q);
      float h = H[abs(x)] * H[abs(y)], w = h;
      if (x != 0 || y != 0) {
        if (c.a < 0.0) continue;
        float nl = length(a.xyz);
        w *= nl > 1e-4 ? pow(max(dot(n0, a.xyz / nl), 0.0), 64.0) : 0.0;
        w *= exp(-abs(a.w - a0.w) / (gz * float(stepPx) * length(vec2(x, y)) + 2e-4));
        w *= exp(-abs(lum(c.rgb) - l0) / (sigL * sd + 1e-4));
      }
      sum += c.rgb * w; vsum += c.a * w * w; wsum += w;
    }
    vec3 il = sum / wsum; float v = vsum / (wsum * wsum);
    if (!last) { o = vec4(il, v); return; }
    o = vec4(mix(m0.rgb, il * alb, strength), m0.a);
  }`;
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
  function create(canvas, opts = {}) {
    // high-performance: on a computer with two GPUs (a display card and a fast one) the browser's default may be the
    // slower one - Firefox on Windows drew a 3D view with a GTX 980 beside an RTX 5080
    const gl = canvas.getContext('webgl2', {antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
    if (!gl) throw new Error('this browser has no WebGL2: the 3D view needs it');
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { const log = gl.getShaderInfoLog(s); gl.deleteShader(s); throw new Error(log); }
      return s; };
    const vs = sh(gl.VERTEX_SHADER, VS);
    const program = fs => {
      const pr = gl.createProgram(); let f = null;
      try {                                         // (a failure leaves nothing: the program and its shader deleted)
        f = sh(gl.FRAGMENT_SHADER, fs);
        gl.attachShader(pr, vs); gl.attachShader(pr, f);
        gl.bindAttribLocation(pr, 0, 'p');
        gl.linkProgram(pr);
        if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
      } catch (e) { gl.deleteProgram(pr); if (f) gl.deleteShader(f); throw e; }
      gl.deleteShader(f);                           // (flagged: freed with the program)
      const locs = new Map();
      pr.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(pr, n)); return locs.get(n); };
      return pr;
    };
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
      rtMark('request', null, {why, renderer, parallel: !!parallel, software, split: rtSplit, prewarmed: st.rtPrewarmed || false});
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
      if (bgQuiet()) { rtT.poll = setTimeout(rtPoll, 50); return; }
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
    const prog = program(FS), progOcc = program(FS_OCC), progOmip = program(FS_OMIP), progPost = program(FS_POST);
    let progBake = null;                         // FS_BAKE, made with the first nonlinear model
    let progMix = null;                          // FS_MIX, made with the first frames
    // the mesh's lines (VS_MLINE): a corner quad, the segments per instance, a layer (colour + depth) of their own
    const progLine = (() => {
      const pr = gl.createProgram();
      gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS_MLINE)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS_MLINE));
      gl.linkProgram(pr);
      if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
      const locs = new Map(); pr.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(pr, n)); return locs.get(n); };
      return pr;
    })();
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
    let MOTION = 'auto';
    // checkSkip's verdict on this graphics driver, kept in the browser ('gpu': its occupancy is right; 'cpu': it hid the
    // map, made on the CPU instead): a view after the first starts on that path and skips the check - three full frames
    // read back and, on a driver like ANGLE on a GTX 980, a CPU occupancy after a wasted GPU one, before its first move
    const OCC_KEY = 'celeris-v3-occ1:' + renderer;
    let occVerdict = null;
    try { occVerdict = localStorage.getItem(OCC_KEY); } catch (e) { /* no storage */ }
    if (!['gpu', 'cpu'].includes(occVerdict) || opts.occupancy) occVerdict = null;
    try { const m = localStorage.getItem('celeris-v3-motion'); if (MOTION_MODES.includes(m)) MOTION = m; } catch (e) { /* no storage */ }
    const st = {q: qaxis([1, 0, 0], -0.35), dist: 1.9, iso: 0.5, useCol: false, crange: [0, 1], cmap: 0, head: null, texV: null, texC: null,
                texM: null, useMask: false, maskStyle: Object.assign({}, MASK_DEFAULT), maskData: null, pan: [0, 0], cut: 0, depth: 0, raf: 0, ctr: [0, 0, 0], mesh: 0, salpha: 1, minDist: 0.6, surfaceMode: 'solid',
                // occupancy (ambient occlusion, shadows, empty-space skipping): its texture, block factor, shape, level
                texO: null, texOt: [], oKeyT: [], of: 2, oshape: null, oIso: -1, oTimer: 0, oPath: opts.occupancy || occVerdict || (software ? 'cpu' : 'gpu'), oMs: 0,
                oCpuMips: occVerdict === 'cpu', skipChecked: !!occVerdict,
                // motion (MOTION_LEVELS): the level now, the next drag's first, this drag's frame intervals, when its last
                // frame started, their median; coarse = shading lightened (level > 0)
                coarse: false, mLevel: 0, mStart: MOTION === 'coarse' ? 3 : software ? motionTop(MOTION) : 0, mDrag: false, mIv: [], mLast: 0, mMs: 0,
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
    let majTex=null, majOf=null;
    function cloudMajorants() {
      if(majTex&&majOf===st.data) return majTex;
      const d=st.data,[Z,Y,X]=st.head.shape,B=16,bx=Math.ceil(X/B),by=Math.ceil(Y/B),bz=Math.ceil(Z/B);
      const span=(b,n)=>[Math.max(0,b*B-1),Math.min(n-1,b*B+B)];
      const A=new Uint8Array(Z*Y*bx);
      for(let r=0;r<Z*Y;r++){const o=r*X;for(let b=0;b<bx;b++){const [lo,hi]=span(b,X);let m=0;for(let x=lo;x<=hi;x++){const v=d[o+x];if(v>m)m=v;}A[r*bx+b]=m;}}
      const Bm=new Uint8Array(Z*by*bx);
      for(let z=0;z<Z;z++)for(let b=0;b<by;b++){const [lo,hi]=span(b,Y),o=(z*by+b)*bx;for(let y=lo;y<=hi;y++){const r=(z*Y+y)*bx;for(let x=0;x<bx;x++)if(A[r+x]>Bm[o+x])Bm[o+x]=A[r+x];}}
      const C=new Uint8Array(bz*by*bx);
      for(let b=0;b<bz;b++){const [lo,hi]=span(b,Z),o=b*by*bx;for(let z=lo;z<=hi;z++){const r=z*by*bx;for(let k=0;k<by*bx;k++)if(Bm[r+k]>C[o+k])C[o+k]=Bm[r+k];}}
      if(majTex) gl.deleteTexture(majTex);
      majTex=tex(9,C,[bz,by,bx]);majOf=st.data;
      for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D,p,gl.NEAREST);
      return majTex;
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
        if (!BL.poll) BL.poll = setTimeout(() => { BL.poll = 0; if (!st.dead && !st.lost && !st.raf) st.raf = requestAnimationFrame(drawAgain); }, 30);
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
      if(st.strips) { drawStrips(0,0,w,h,'ray'); return; }     // (a low-end GPU: bands sized by their measured time)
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
        if(V.cloud){cloudMajorants();gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_3D,majTex);gl.uniform1i(U('vMaj'),9);}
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
        spinStyle();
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
      if (!ray.wait) ray.wait = setTimeout(() => { ray.wait = 0; if (!st.dead && !st.raf) st.raf = requestAnimationFrame(draw); }, Math.max(0, st.rtBgUntil - performance.now()) + 5);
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
    // software or low end - and only for a browser that has used ray tracing before (localStorage celeris-v3-rt-used,
    // set when it is turned on; opts.rtPrewarm true / false overrides). Compiling only: the warming draw waits for the
    // first trace (it needs the trace's targets and uniforms)
    let prewarmTimer = 0;
    // a lost context: every program, target and fence of the tracer belonged to it - forgotten, never
    // reused (a restored context would compile them again; the view reloads or stays empty until then)
    function rtLost() {
      rtp.forget(); progRay = progRayMap = progAccum = progResolve = progAtrous = progSplit = null;
      BL.pr = null; BL.tex = []; BL.fbo = []; BL.w = BL.h = BL.n = 0; clearTimeout(BL.poll); BL.poll = 0;   // (the bloom's: the lost context's too)
      if (st.tracer) st.tracer.prog = null;
      majTex = null; majOf = null;                 // (the cloud's majorants: a texture of the lost context too)
      ray.textures = []; for (const k of ['fbo', 'fboD', 'fboT', 'fbo0', 'fbo1', 'fbo2']) ray[k] = null;
      ray.temp = ray.out = ray.sum = ray.den = null; ray.width = ray.height = ray.count = 0; ray.key = ''; ray.dirty = false; ray.preparing = false;
      clearTimeout(ray.wait); ray.wait = 0; clearTimeout(rtT.poll); rtT.poll = 0; rtT.fences = []; rtT.t0 = 0;
      if (prewarmTimer) { if (typeof cancelIdleCallback === 'function') cancelIdleCallback(prewarmTimer); clearTimeout(prewarmTimer); prewarmTimer = 0; }
      reducedNote(false); rlReset();               // (the loading note: its ticker stops)
    }
    function rtPrewarm(why) {
      if (st.dead || !parallelRT || !ray.floatTargets || prewarmTimer || opts.rtPrewarm === false) return;
      if ((software || st.lowEndHw) && opts.rtPrewarm !== true) return;      // (true: tests, measurements)
      let wanted = opts.rtPrewarm === true;
      if (!wanted) { try { wanted = localStorage.getItem('celeris-v3-rt-used') === '1'; } catch (e) { /* no storage */ } }
      if (!wanted) return;
      const go = () => {
        prewarmTimer = 0;
        if (st.dead || st.lost || !st.head || st.multi || rayReason()) return;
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
      {const FL=focusLens(g),fd=Math.max(0.02,E+FL.y);let ap=g.dof*0.035;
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
      const later=ms=>{if(!ray.exporting&&!ray.wait) ray.wait=setTimeout(()=>{ray.wait=0;if(!st.dead&&!st.raf) st.raf=requestAnimationFrame(draw);},ms);};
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
      refresh();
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
        draw();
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
    // the same into the map texture on the GPU: one draw per layer (as setNonlinear)
    function bakeFrames() {
      const F = st.fr, sh = st.head.shape, P = progMix || (progMix = program(FS_MIX));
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
      if (stripFences.length && !fencePoll) fencePoll = setTimeout(pollFences, 4);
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
        if (t0 - st.mLast > 400) { st.mLevel = motionFirst(st.mStart, Math.max(st.stillMs, st.stillLate), MOTION); st.mIv = []; st.mLat = []; st.mLast = 0; }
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
      const next = motionAdjust(st.mLevel, st.mMs, fast, MOTION);
      if (next !== st.mLevel) { st.mLevel = next; st.mIv = []; st.mLat = []; st.mFull = []; }
    }
    function motionEnd() {
      st.mDrag = false;                            // (st.mLevel is kept: motionFrame goes on with it if the drag resumes)
      const ms = Math.max(st.mIv.length >= MOTION_N ? median(st.mIv) : 0, st.mLat.length >= 2 ? median(st.mLat.map(x => x.ms)) : 0);
      st.mStart = motionStart(st.mLevel, ms, MOTION);
    }
    // when each frame finished on the GPU (a fence, polled every few ms; any WebGL2): ms from the frame's start. A
    // moving / streaming frame's time feeds the ladder (motionStep, MOTION_N of them at the level they were drawn at),
    // a still frame's is st.stillLate (motionFirst), every frame's st.lastMs (the path tracer waits after a slow one)
    const fences = [];
    let fencePoll = 0;
    function frameDone(t0, kind, level) {
      const probe = !!st.wantFull; st.wantFull = false;
      const f = fences.length > 16 || typeof gl.fenceSync !== 'function' || bgQuiet() ? null : gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!f) { if (probe) { st.probeOut = false; st.probeDone = performance.now(); } return; }
      gl.flush();
      fences.push({f, t0, kind, level, p: !!st.partialFrame, b: !!st.lowEnd, probe});   // (p: kept pixels; b: a bounded low-end frame)
      if (!fencePoll) fencePoll = setTimeout(pollFences, 4);
    }
    function pollFences() {
      fencePoll = 0;
      if (st.dead || st.lost) { for (const x of fences.splice(0).concat(stripFences.splice(0))) gl.deleteSync(x.f); return; }
      if (bgQuiet()) { fencePoll = setTimeout(pollFences, 50); return; }   // (a poll would wait for the tracer's compile)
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
            if (st.slowStills >= 2 && !st.lowEndSlow) { st.lowEndSlow = true; st.fastStills = 0; refresh(); }
            if (st.lowEndSlow && !st.lowEndHw && x.b) {
              st.fastStills = t < 25 ? (st.fastStills || 0) + 1 : 0;
              if (st.fastStills >= 3) { st.lowEndSlow = false; st.slowStills = 0; refresh(); }
            }
          }
        }
        else if (x.kind === 'act' && st.mDrag && x.level === st.mLevel) {
          st.mLat.push({ms, p: x.p}); if (st.mLat.length > 7) st.mLat.shift();
          if (!x.p) wholeSample(ms);
          if (st.mLat.length >= MOTION_N) motionStep(st.mLat);
        }
      }
      if (fences.length || stripFences.length) fencePoll = setTimeout(pollFences, 4);
    }
    // a small note over the view while it draws with less detail than when still (levels >= 1)
    let reducedEl = null;
    // the canvas's note: 'Reduced detail while moving'. 'Preparing the ray tracer…' (the tracer's programs compile and
    // warm; the regular picture meanwhile) is the loading note over the view instead (rtLoadNote)
    function reducedNote(on, text = 'Reduced detail while moving') {
      const prep = on && /^Preparing/.test(text);
      if (prep) { if (rl.phase !== 'loading') rtLoadNote('loading'); on = false; }
      else if (rl.phase === 'loading' && !BG.queued) rtLoadNote('');
      if (!on && !reducedEl) return;
      if (!reducedEl) {
        if (opts.quiet || !canvas.parentElement || typeof document === 'undefined') return;
        reducedEl = document.createElement('div');
        reducedEl.className = 'v3-reduced'; reducedEl.setAttribute('aria-hidden', 'true');
        reducedEl.textContent = 'Reduced detail while moving';
        reducedEl.style.cssText = 'position:absolute;z-index:6;pointer-events:none;padding:2px 8px;border-radius:9px;font:11px/1.5 system-ui,sans-serif;'
          + 'background:rgba(0,0,0,0.55);color:#e8eef5;opacity:0.85;display:none';
        canvas.parentElement.appendChild(reducedEl);
      }
      if (on) {                                      // the canvas's bottom right (a page may move it: .v3-reduced)
        const par = reducedEl.offsetParent || canvas.parentElement;
        reducedEl.style.right = Math.max(0, (par.clientWidth || 0) - canvas.offsetLeft - canvas.offsetWidth + 10) + 'px';
        reducedEl.style.bottom = Math.max(0, (par.clientHeight || 0) - canvas.offsetTop - canvas.offsetHeight + 10) + 'px';
      }
      if (on && reducedEl.textContent !== text) reducedEl.textContent = text;
      reducedEl.style.display = on ? '' : 'none';
    }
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
      if (!(st.mesh && !st.scenePass && !st.multi && !st.cut && !(st.useCol && st.texC) && !(st.useMask && st.texM) && !st.fr && !st.nl
        && st.data && st.head && typeof window !== 'undefined' && window.CelerisMapMesh)) return false;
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
      redraw();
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
      if (act && st.busy && lvl > 0 && fences.length) { clearTimeout(fencePoll); pollFences(); }   // (fences done but not yet polled: else no probe ever)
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
    if (software && !create.softTold && canvas.parentElement && typeof document !== 'undefined' && !opts.quiet) {
      create.softTold = true;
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
    let lostNote = null;
    const SURFACE_NOTE = 'The graphics card stopped drawing the solid surface; showing the mesh. Solid and transparent can be chosen again in Graphics.';
    // after such a loss, once: the note over the view (this page opened in the mesh because of it)
    const lostMark = readJSON(SURFACE_LOST_KEY), fellBack = sessionGet(SESSION_FALLBACK) === '1' && sessionGet(SESSION_NOTED) !== '1';
    // (a loss marker not yet acted on: this page - the reload after it, with or without sessionStorage - draws every style
    // a page sets as the mesh until the user picks one)
    const freshLoss = !!lostMark && !lostMark.shown;
    if (freshLoss) {
      if (!(pickedAt > +lostMark.t)) fellBackAt = Math.max(fellBackAt, Date.now());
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
        lossAt = Date.now(); fellBackAt = lossAt;
        try { localStorage.setItem(SURFACE_LOST_KEY, JSON.stringify({t: lossAt, shown: false})); } catch (x) { /* no storage */ }
        marked = (readJSON(SURFACE_LOST_KEY) || {}).t === lossAt;
        // reload by itself only when this session will open in the mesh (its fallback written) and has not reloaded
        // for this already; otherwise the note with its Reload button
        const fb = sessionSet(SESSION_FALLBACK, '1');
        autoReload = fb && sessionGet(SESSION_RELOADED) !== '1';
        marked = marked || fb;
      }
      if (!lostNote && canvas.parentElement && typeof document !== 'undefined') {
        lostNote = document.createElement('div');
        lostNote.className = 'v3-lost'; lostNote.setAttribute('role', 'alert');
        lostNote.style.cssText = 'margin:6px 0;padding:8px 10px;border:1px solid currentColor;border-radius:6px;font-size:14px;'
          + 'background:var(--plane,#1b1b1b);color:var(--ink,#eeeeee)';
        const t = document.createElement('span'), b = document.createElement('button');
        b.type = 'button'; b.textContent = 'Reload'; b.style.marginLeft = '8px';
        b.addEventListener('click', () => location.reload());
        lostNote.append(t, b); canvas.insertAdjacentElement('afterend', lostNote);
      }
      if (lostNote) lostNote.firstChild.textContent = lostText(false);
      canvas.dispatchEvent(new CustomEvent('v3-context', {detail: {lost: true}}));
    };
    // (a style the user picked after the loss - before the context came back or in the second before the reload -
    // stands: no reload)
    const pickedSinceLoss = () => pickedAt > lossAt;
    const onRestored = () => {
      const auto = lostSurface && autoReload && !pickedSinceLoss() && !opts.noReload && typeof location !== 'undefined' && sessionSet(SESSION_RELOADED, '1');
      if (lostNote) lostNote.firstChild.textContent = auto ? SURFACE_NOTE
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
    let still = 0;
    const moving = () => {                        // rotate / zoom (draw: the motion ladder), then one still frame
      st.moving = true; clearTimeout(still);
      still = setTimeout(() => { st.moving = false; redraw(); }, 160);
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
      if (click && (st.focusPick || e.ctrlKey || e.metaKey) && !st.pointAtOwnsClicks) api.focusAt(e.clientX, e.clientY);
    });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('wheel', e => { e.preventDefault(); st.dist = Math.min(6, Math.max(MIN_DIST, st.dist * Math.exp(e.deltaY * 0.001))); st.zoomed = true; moving(); redraw(); }, {passive: false});
    // the home distance for the view's shape: the particle framed by the view's height, or by its width when the view is
    // narrower than tall (a side panel and the Rendering drawer beside it: the map was cut at both sides)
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
    const api = {
      // url: the payload's address, or the payload itself (an ArrayBuffer): a coarse preview first, then the full one
      async load(url) {
        let ab = url;
        if (!(url instanceof ArrayBuffer)) {
          const r = await fetch(url);
          if (!r.ok) throw new Error((await r.text()) || r.statusText);
          ab = await r.arrayBuffer();
        }
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const size = head.shape[0] * head.shape[1] * head.shape[2];
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) gl.deleteTexture(st[k]);
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.multi = null; st.mdata = null; dropFrames();
        st.data = new Uint8Array(ab, 4 + n, size); st.data0 = null; st.rmask = null; st.zoneW = null;
        st.texV = tex(0, st.data, head.shape);
        st.texC = head.color ? tex(1, new Uint8Array(ab, 4 + n + size, size), head.shape) : null;
        st.maskData = head.mask ? new Uint8Array(ab, 4 + n + size * (head.color ? 2 : 1), size) : null;
        st.texM = st.maskData ? tex(2, st.maskData, head.shape) : null;
        if (!st.head && head.extent) st.home = Math.min(1.9, Math.max(0.6, 1.25 * head.extent));   // frame the particle
        st.head = head; st.oIso = -1;               // the old occupancy belongs to another map
        if (head.color) this.setColorRange(head.color.min, head.color.max);
        if (st.home && !st.zoomed) st.dist = homeDist();
        redraw(); rtPrewarm('map');
        return head;
      },
      // several maps (gallery.compare_payload: url or ArrayBuffer): shown together, each in its colour, at its level
      async loadMulti(url) {
        let ab = url;
        if (!(url instanceof ArrayBuffer)) {
          const r = await fetch(url);
          if (!r.ok) throw new Error((await r.text()) || r.statusText);
          ab = await r.arrayBuffer();
        }
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const size = head.shape[0] * head.shape[1] * head.shape[2], groups = Math.ceil(head.n / 4);
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) { gl.deleteTexture(st[k]); st[k] = null; }
        st.maskData = null;
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.mdata = []; st.data = null; st.useCol = false; dropFrames();
        for (let g = 0; g < groups; g++) {
          const d = new Uint8Array(ab, 4 + n + g * size * 4, size * 4);
          st.mdata.push(d); st.mv.push(texRGBA(5 + g, d, head.shape));
        }
        const hist = [];                          // per map: voxels at each 8-bit value (levels by enclosed volume)
        for (let k = 0; k < head.n; k++) {
          const h = new Uint32Array(256), d = st.mdata[k >> 2], c = k & 3;
          for (let i = c; i < d.length; i += 4) h[d[i]]++;
          hist.push(h);
        }
        const old = st.multi;
        st.multi = {n: head.n, head, hist, mode: old ? old.mode : 'all', tiles: old ? old.tiles : false,
                    on: Array.from({length: head.n}, () => true), a: 0, b: Math.min(1, head.n - 1), t: 0,
                    colors: head.kind === 'diff' ? DIFFCOLORS.slice() : MAPCOLORS.slice(0, head.n),
                    lv: head.levels.map((L, i) => Math.min(1, Math.max(0, (L - head.lo[i]) / Math.max(head.hi[i] - head.lo[i], 1e-12))))};
        if (head.kind === 'diff') st.multi.mode = 'diff';
        else if (head.kind === 'linear') st.multi.mode = 'linear';
        else if (st.multi.mode === 'diff' || st.multi.mode === 'linear') st.multi.mode = 'all';
        if (!st.head && head.extent) st.home = Math.min(1.9, Math.max(0.6, 1.25 * head.extent));
        st.head = Object.assign({}, head, {min: 0, max: 1, level: 0.5}); st.oIso = -1; st.oKey = '';
        dropTileOcc();                            // (other maps: per-tile occupancies of the last comparison are stale)
        if (st.home && !st.zoomed) st.dist = homeDist();
        occLater(0); redraw();
        return head;
      },
      // a motion's frames (gallery.compare_payload: one grid, every frame scaled to the first, one 8-bit range; url or
      // ArrayBuffer), kept on the GPU; setFrame(a, b, t) shows (1 - t) frame a + t frame b as the viewer's one map, so a
      // page plays a series at the display's rate with one threshold for every frame (the range never changes), and what
      // reads the one map (modelview.js's scene, pick, cut, zone, the histogram) works as with any map. Returns the head
      // (min / max = the range, levels = the first frame's clean level, frames = n, frame_levels / frame_names)
      async loadFrames(url) {
        let ab = url;
        if (!(url instanceof ArrayBuffer)) {
          const r = await fetch(url);
          if (!r.ok) throw new Error((await r.text()) || r.statusText);
          ab = await r.arrayBuffer();
        }
        if (st.dead) return null;
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const sh = head.shape, size = sh[0] * sh[1] * sh[2], groups = Math.ceil(head.n / 4);
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) { gl.deleteTexture(st[k]); st[k] = null; }
        st.maskData = null;
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.multi = null; st.mdata = null; st.useCol = false; dropFrames();
        const data = [], tx = [];
        for (let g = 0; g < groups; g++) {
          const d = new Uint8Array(ab, 4 + n + g * size * 4, size * 4);
          data.push(d); tx.push(texRGBA(12, d, sh));
        }
        st.fr = {head, n: head.n, data, tex: tx, a: 0, b: 0, t: 0, sync: 0, stale: false};
        st.data = new Uint8Array(size); st.data0 = null;
        mixFrames();
        st.texV = tex(0, st.data, sh);
        if (!st.head && head.extent) st.home = Math.min(1.9, Math.max(0.6, 1.25 * head.extent));
        st.head = Object.assign({}, head, {min: head.lo[0], max: head.hi[0], level: head.levels[0], levels: {clean: head.levels[0]},
                                           name: `${head.n} frames`, frames: head.n, frame_levels: head.levels, frame_names: head.names});
        st.oIso = -1; st.oKey = '';
        if (st.home && !st.zoomed) st.dist = homeDist();
        occLater(0); redraw();
        return st.head;
      },
      // the frames' mix shown: a, b frame indices, t 0..1 from a to b (a GPU pass and the occupancy at once; the bytes on
      // the CPU follow when it rests. Software renderers: on the CPU, the occupancy when it rests)
      setFrame(a, b = a, t = 0) {
        const F = st.fr; if (!F || st.dead) return;
        const c = k => Math.max(0, Math.min(F.n - 1, k | 0));
        a = c(a); b = c(b); t = Math.min(1, Math.max(0, +t || 0));
        if (t >= 1) { a = b; t = 0; }
        if (a === b || t <= 0) { b = a; t = 0; }
        if (a === F.a && b === F.b && Math.abs(t - F.t) < 1e-3) return;
        F.a = a; F.b = b; F.t = t; st.data0 = null;
        moving();                                 // drawn as while turning (coarse only where a still frame is slow)
        if (!software) {
          bakeFrames(); makeOcc();
          clearTimeout(F.sync); F.sync = setTimeout(() => { if (st.fr === F && F.stale) mixFrames(); }, 250);
        } else {
          mixFrames();
          const sh = st.head.shape;
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
          gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, sh[2], sh[1], sh[0], gl.RED, gl.UNSIGNED_BYTE, st.data);
          st.oIso = -1; occLater(140);
        }
        redraw();
      },
      get frames() { const F = st.fr; return F && {n: F.n, a: F.a, b: F.b, t: F.t, head: F.head}; },
      // a nonlinear latent model (manifold.browser_payload as an ArrayBuffer): its channels as RGBA textures (units 8-14);
      // the map itself comes with setNonlinear(z's weights). Returns the header; its tensors start at head.tensorsAt
      loadNonlinear(ab) {
        const n = new DataView(ab).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
        const sh = head.shape, size = sh[0] * sh[1] * sh[2], groups = Math.ceil(head.n / 4);
        if (groups > 7) throw new Error(`${head.n} channels: the browser takes 28`);
        for (const k of ['texV', 'texC', 'texM']) if (st[k]) { gl.deleteTexture(st[k]); st[k] = null; }
        st.maskData = null;
        st.mv.forEach(t => gl.deleteTexture(t)); st.mv = []; st.multi = null; st.mdata = null; st.useCol = false; dropFrames();
        if (st.nl) { st.nl.tex.forEach(t => gl.deleteTexture(t)); if (st.nl.uf) gl.deleteTexture(st.nl.uf); }
        const tx = [];
        for (let g = 0; g < groups; g++) tx.push(texRGBA(8 + g, new Uint8Array(ab, 4 + n + g * size * 4, size * 4), sh));
        if (!progBake) progBake = program(FS_BAKE);
        st.nl = {head, tex: tx, uf: null, nc: head.config.n_ctrl || 1};
        head.tensorsAt = 4 + n + groups * size * 4;
        st.data = new Uint8Array(size); st.data0 = null;
        st.texV = tex(0, st.data, sh);
        if (!st.head && head.extent) st.home = Math.min(1.9, Math.max(0.6, 1.25 * head.extent));
        st.head = {shape: sh, apix: head.apix, apix_file: head.apix_file, box: head.box, min: head.min, max: head.max,
                   level: head.level, levels: head.levels, extent: head.extent, name: head.name, crop: sh[0]};
        st.oIso = -1;
        if (st.home && !st.zoomed) st.dist = homeDist();
        return head;
      },
      // map(z) into the viewer's map: w (the channels' weights, value = c0 + w . channels(0..1)), c0, u (Float32Array
      // n^3 x 4 control-point displacements, working-box voxels, x fastest; null: no warp). One GPU pass, then the
      // occupancy at once (a GPU pass of its own); on software renderers the map is read back for the CPU occupancy
      nlData() { return st.nl ? st.data : null; },   // the baked map's bytes (read back only on the CPU-occupancy path)
      setNonlinear(o) {
        const N = st.nl; if (!N || st.dead) return;
        const H = N.head, sh = H.shape;
        if (o.u) {
          if (!N.uf) {
            N.uf = gl.createTexture();
            gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, N.uf);
            gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA32F, N.nc, N.nc, N.nc);
            for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
          }
          gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, N.uf);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
          gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, N.nc, N.nc, N.nc, gl.RGBA, gl.FLOAT, o.u);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        }
        for (let g = 0; g < 7; g++) { gl.activeTexture(gl.TEXTURE8 + g); gl.bindTexture(gl.TEXTURE_3D, N.tex[g] || dummyRGBA); }
        if (!o.u) { gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, N.uf || dummyRGBA); }
        const P = progBake; gl.useProgram(P);
        for (let g = 0; g < 7; g++) gl.uniform1i(P.U('b' + g), 8 + g);
        gl.uniform1i(P.U('uf'), 15);
        const bw = new Float32Array(28); o.w.forEach((x, k) => { if (k < 28) bw[k] = x; });
        gl.uniform4fv(P.U('bw'), bw); gl.uniform1f(P.U('c0'), o.c0);
        gl.uniform1f(P.U('omin'), H.min); gl.uniform1f(P.U('omax'), H.max);
        gl.uniform1f(P.U('bb'), H.bb); gl.uniform1f(P.U('S'), sh[2]); gl.uniform1f(P.U('L'), H.L);
        gl.uniform1i(P.U('nc'), N.nc); gl.uniform1i(P.U('warp'), o.u && H.warp ? 1 : 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, st.fboOcc);
        gl.viewport(0, 0, sh[2], sh[1]);
        const back = st.oPath !== 'gpu', row = back ? new Uint8Array(sh[2] * sh[1] * 4) : null;
        for (let z = 0; z < sh[0]; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, st.texV, 0, z);
          gl.uniform1i(P.U('layer'), z);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          if (back) {
            gl.readPixels(0, 0, sh[2], sh[1], gl.RGBA, gl.UNSIGNED_BYTE, row);
            const off = z * sh[1] * sh[2];
            for (let i = 0; i < sh[1] * sh[2]; i++) st.data[off + i] = row[4 * i];
          }
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        st.oIso = -1;
        if (st.oPath === 'gpu') makeOcc(); else occLater(140);
        redraw();
      },
      // the comparison's state: {on: [bool], levels: [in the maps' units], colors: ['#rrggbb'], mode: 'all' | 'morph' |
      // 'diff' | 'linear', tiles: bool (side by side), a, b, t (morph: A, B, 0..1), lin (linear: {w: [8], c, dw: [8], dc,
      // color: 0 plain / 1 by the change}: the field 0.5 + w . channels(0..1) + c, latentgeom.weights)}; any subset.
      // A linear field changing (a latent point moving) remakes the occupancy once it settles; meanwhile no empty-space skip
      setMulti(o = {}) {
        const m = st.multi; if (!m) return;
        if (o.lin) m.lin = Object.assign({w: [0, 0, 0, 0, 0, 0, 0, 0], c: 0, dw: [0, 0, 0, 0, 0, 0, 0, 0], dc: 0, color: 0}, m.lin || {}, o.lin);
        if (o.on) m.on = m.on.map((v, i) => o.on[i] ?? v);
        if (o.levels) m.lv = m.lv.map((v, i) => o.levels[i] == null ? v : Math.min(1, Math.max(0, (o.levels[i] - m.head.lo[i]) / Math.max(m.head.hi[i] - m.head.lo[i], 1e-12))));
        if (o.colors) m.colors = m.colors.map((v, i) => o.colors[i] || v);
        for (const k of ['mode', 'tiles', 'a', 'b', 't']) if (o[k] !== undefined) m[k] = o[k];
        if (st.home && !st.zoomed) st.dist = homeDist();   // (tiles or the maps shown changed: framed again)
        if (occKey() !== st.oKey) occLater(m.mode === 'morph' ? 220 : 140);
        redraw();
      },
      get multi() { const m = st.multi; return m && {n: m.n, head: m.head, on: m.on.slice(), colors: m.colors.slice(), mode: m.mode, tiles: m.tiles, a: m.a, b: m.b, t: m.t,
        levels: m.lv.map((x, i) => m.head.lo[i] + x * (m.head.hi[i] - m.head.lo[i]))}; },
      // map k's voxels at or above a level (its units), and the level that encloses that many voxels in map i
      voxelsAbove(k, L) { const m = st.multi, h = m.hist[k], b = Math.ceil(255 * (L - m.head.lo[k]) / Math.max(m.head.hi[k] - m.head.lo[k], 1e-12)); let s = 0; for (let v = Math.max(1, b); v < 256; v++) s += h[v]; return s; },
      levelFor(i, count) { const m = st.multi, h = m.hist[i]; let s = 0, v = 255; for (; v > 1; v--) { s += h[v]; if (s >= count) break; } return m.head.lo[i] + v / 255 * (m.head.hi[i] - m.head.lo[i]); },
      // side by side: where each map's tile is (fractions of the canvas, from the top left)
      get tiles() { return (st.tileRects || []).slice(); },
      // the map is changing under the user's hand (a latent point moving): draw coarse until it settles, as while turning
      scrub() { moving(); redraw(); },
      // a page scene's full-screen pass (modelview.js composite): in measured strips on a low-end GPU, one draw elsewhere
      drawStrips(x, y, w, h, key = 'scene') { drawStrips(x, y, w, h, key); },
      // the scene changes in a stream (a refinement's coordinates, a pulled atom): its frames follow the motion ladder as
      // a drag's do (fewer pixels / lighter shading when they finish late, never the path tracer or Ultra), and 250 ms
      // after the last call the still frame is drawn at full quality
      busy() {
        if (ray.exporting) return;                  // (an export draws the scene as it is; a change still ends it by redraw)
        st.busy = true; clearTimeout(st.busyTimer);
        st.busyTimer = setTimeout(() => { st.busy = false; if (!st.dead) redraw(); }, 250);
      },
      setLevel(v) {
        if (!st.head) return;
        // a level at or above the map's top is just above 1: nothing is inside. (Clamped to 1, the voxels at the top byte
        // stayed "inside", and where two of them touch, trilinear filtering's rounding drew a thin hatched line - an
        // RNA close-up showed one beside a sugar at any high level; rt-quality)
        const x = (v - st.head.min) / (st.head.max - st.head.min);
        st.iso = x >= 1 ? 1 + 1 / 512 : Math.max(0, x);
        // after the slider settles; the first once the first frame is on the screen (it held the first picture of a
        // 256^3 map back by 1.3 s on a 5080), and none for a coarse preview (the full map replaces it in seconds)
        if (st.iso !== st.oIso && !(st.head && st.head.preview)) {
          if (st.oIso >= 0) occLater(140);
          else { clearTimeout(st.oTimer); st.oTimer = -1; requestAnimationFrame(() => requestAnimationFrame(() => { if (st.oTimer === -1 && !st.dead) makeOcc(); })); }
        }
        redraw();
      },
      setColor(on) { st.useCol = !!on; redraw(); },
      setMask(on) { st.useMask = !!on; redraw(); },
      // the mask's look: {level (the mask's units, 0.01 - 0.99; 0.5), color ('#rrggbb'), style ('shell': see-through,
      // stronger at grazing angles; 'outline': its silhouette only; 'surface': one opacity), opacity (0 - 1; 0.5 = the
      // shell as it always was)}; fields not given keep their values, null: the defaults. Returns the look now. A
      // difference of two maps keeps its own shell (map A's colour, at A's level). The section's outline uses it too
      setMaskStyle(o) { st.maskStyle = maskStyleOf(o, o === null ? MASK_DEFAULT : st.maskStyle); redraw(); return Object.assign({}, st.maskStyle); },
      get maskStyle() { return Object.assign({}, st.maskStyle); },
      // the shown mask's bytes (0..255 = 0..1 on the map's shown grid, z y x), null without a mask (volume at a level:
      // v3geom.maskVolume)
      get maskData() { return st.maskData; },
      // mode 'surface' | 'cut' (cut open at a plane across the view) | 'section' (only that plane); depth -1 (back) .. 1
      // (front) of the map's half diagonal
      setCut(mode, depth) { st.cut = {cut: 1, section: 2}[mode] || 0; st.depth = depth * 0.5 * Math.sqrt(3); redraw(); },
      setColorRange(a, b) {                     // in the colour volume's units (A): its lo..hi were mapped to 0..1
        const c = st.head && st.head.color; if (!c) return;
        const f = x => (x - c.lo) / Math.max(c.hi - c.lo, 1e-9);
        st.crange = [f(a), f(b)]; redraw();
      },
      setColormap(name) { st.cmap = cmapIndex(name); redraw(); },
      // a colour volume made by the page (studiomaps.js: radial, cylindrical, height, electrostatic, regions) instead of
      // the payload's: data Uint8 (z, y, x; any shape - it spans the shown box), 0..255 = lo..hi; nearest: no blending
      // between voxels (regions). null: none (a payload's own colour volume is never replaced: it comes back on load)
      setColorField(data, shape, o = {}) {
        if (!st.head) return false;
        if (st.texC && st.head.color && st.head.color.field) { gl.deleteTexture(st.texC); st.texC = null; st.head.color = null; }
        if (!data) { st.useCol = false; redraw(); return true; }
        if (st.head.color) return false;
        st.texC = tex(1, data, shape);
        if (o.nearest) for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
        st.head.color = {lo: o.lo ?? 0, hi: o.hi ?? 1, min: o.lo ?? 0, max: o.hi ?? 1, field: o.kind || 'field', shape: shape.slice()};
        this.setColorRange(o.lo ?? 0, o.hi ?? 1);
        return true;
      },
      // a part of a page's colour field changed (setColorField's data, the same shape, edited in place): only the
      // sub-box [z0, y0, x0, z1, y1, x1) (ends exclusive) uploaded again - the mask editor's eraser preview, per frame;
      // o.moving: drawn as while turning (a drag of the page's own: coarse only where a still frame is slow)
      updateColorField(data, box, o = {}) {
        const c = st.head && st.head.color, sh = c && c.shape;
        if (!st.texC || !c || !c.field || !sh || !data || data.length !== sh[0] * sh[1] * sh[2]) return false;
        const b = box || [0, 0, 0, sh[0], sh[1], sh[2]];
        const lo = [0, 1, 2].map(k => Math.max(0, Math.min(sh[k], Math.floor(b[k])))), hi = [0, 1, 2].map(k => Math.max(lo[k], Math.min(sh[k], Math.ceil(b[k + 3]))));
        if (hi.some((v, k) => v <= lo[k])) return true;
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, st.texC);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, sh[2]); gl.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, sh[1]);
        gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, lo[2]); gl.pixelStorei(gl.UNPACK_SKIP_ROWS, lo[1]); gl.pixelStorei(gl.UNPACK_SKIP_IMAGES, lo[0]);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, lo[2], lo[1], lo[0], hi[2] - lo[2], hi[1] - lo[1], hi[0] - lo[0], gl.RED, gl.UNSIGNED_BYTE, data);
        for (const p of [gl.UNPACK_ROW_LENGTH, gl.UNPACK_IMAGE_HEIGHT, gl.UNPACK_SKIP_PIXELS, gl.UNPACK_SKIP_ROWS, gl.UNPACK_SKIP_IMAGES]) gl.pixelStorei(p, 0);
        gl.activeTexture(gl.TEXTURE0);
        if (o.moving) moving();
        redraw();
        return true;
      },
      // the shown map's voxels replaced (the same shape; the Studio's live sharpen / blur preview): data Uint8, the
      // header's min / max of the new values; the threshold is the caller's (setLevel after)
      setData(data, o = {}) {
        if (!st.head || st.multi || !data || data.length !== st.data.length) return false;
        st.data = data; st.data0 = null;
        if (o.min != null) st.head.min = o.min;
        if (o.max != null) st.head.max = o.max;
        const sh = st.head.shape, w = st.rmask ? regionMasked(data) : data;
        if (w !== data) { st.data0 = data; st.data = w; }
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, sh[2], sh[1], sh[0], gl.RED, gl.UNSIGNED_BYTE, st.data);
        st.oIso = -1; occLater(0); redraw();
        return true;
      },
      // voxels hidden by the page (a segmentation's hidden regions: Uint8 on the shown grid, 0 = hidden), on top of a
      // zone's weights (setZone); null: none
      setRegionMask(m) {
        if (!st.head || !st.data || st.multi) return false;
        st.rmask = m && m.length === (st.data0 || st.data).length ? m : null;
        return this.setZone(st.zoneW || null);
      },
      setLighting(mode) { st.light = ['simple', 'soft', 'full'].includes(mode) ? mode : 'simple'; for (const fn of st.graphicsFns) fn({...st.graphics}); redraw(); },
      setGraphics(patch) {
        const before = st.graphics; st.graphics = graphicsSettings(patch, before);
        if (st.graphics.raytrace !== before.raytrace) {
          if (st.graphics.raytrace !== 'progressive') rtT.t0 = 0;
          else { rtStart('raytrace on'); try { localStorage.setItem('celeris-v3-rt-used', '1'); } catch (e) { /* no storage */ } }
          rlReset();                                 // (the loading note and a give-up: off and on tries again)
        } else if (st.graphics.raytrace === 'progressive') {
          // (a medium turned on or off: the tracer's other variant - VOLUMETRIC 1 / 0, rayPrograms - starts as the tracer
          // does, in the background with its warming draw; the timeline records it)
          // (the specks the same: VOLUMETRIC + SPECKS)
          const vb = volVariant(volumetricOf(before)), va = volVariant(volumetricOf(st.graphics));
          if (vb !== va) { rtStart(va === 2 ? 'specks on' : vb === 2 && va ? 'specks off' : va ? 'media on' : 'media off'); if (!BG.t && !BG.queued) rl.t0 = 0; }
        }
        for (const fn of st.graphicsFns) fn({...st.graphics});
        const changed = Object.keys(st.graphics).filter(k => st.graphics[k] !== before[k]);
        const po = postOnly();
        if (changed.length && ray.count > 0 && !ray.exporting && changed.every(k => po.includes(k))) {   // the samples stay
          ray.dirty = ray.blend; st.rev++; st.settle = 2; if (!st.raf) st.raf = requestAnimationFrame(draw);
        } else redraw();
      },
      get graphics() { return {...st.graphics}; },
      // the scene's own lights for the path tracer (RAY_GLSL rtLP / rtLC / rtLD / rtLE, at most 8): each {P, C, D, E} as
      // four numbers (studioscene.js lightsOf converts the Studio's lights); a change starts the samples again
      setLights(list) {
        const L = (list || []).slice(0, 8).map(x => ({P: x.P.slice(0, 4), C: x.C.slice(0, 4), D: x.D.slice(0, 4), E: x.E.slice(0, 4)}));
        if (JSON.stringify(L) === JSON.stringify(st.rtLights || [])) return;
        st.rtLights = L; redraw();
      },
      get lights() { return (st.rtLights || []).map(x => ({...x})); },
      // the Studio's fog, drawn by the screen pass (both renderers alike): {depth: {start, end (depth behind the centre of
      // rotation, box units), density, falloff 0 linear | 1 smooth | 2 exp, color [r, g, b] | null (the background)},
      // focus: {centre [x, y, z] (box units), radius, softness, strength, fade 0 background | 1 desaturate | 2 transparent,
      // color}} or null; the traced samples stay
      setFog(o) {
        const v = o && (o.depth || o.focus) ? {depth: o.depth || null, focus: o.focus || null} : null;
        if (JSON.stringify(v) === JSON.stringify(st.post || null)) return;
        st.post = v;
        if (ray.count > 0 && !ray.exporting) { ray.dirty = ray.blend; st.settle = 2; if (!st.raf) st.raf = requestAnimationFrame(draw); } else redraw();
      },
      get fog() { return st.post ? JSON.parse(JSON.stringify(st.post)) : null; },
      get raytrace() {
        const reason=rayReason(),requested=st.graphics.raytrace==='progressive',off=screenOff();
        // screen: whether the view itself is traced (false on a software renderer: exports only, screenNote says so)
        return {lastExport:ray.lastExport||null,exporting:!!ray.exporting,sums:!!ray.blend,supported:ray.floatTargets&&!ray.error,active:requested&&!reason&&!off&&!st.moving&&!ray.preparing,samples:ray.count,target:rayTarget(),
          screen:!off,screenNote:requested&&!reason&&off ? SOFT_TRACE_NOTE : '',
          preparing:requested&&!reason&&!off&&!!ray.preparing,timeline:rtT.marks.slice(),programs:rtp.size,
          note:requested&&!reason ? [sceneTr()&&sceneTr().note ? sceneTr().note() : '',(()=>{const V=volumetricOf(st.graphics);return volVariant(V)&&!volNow() ? 'The density cloud, the haze and the specks are not traced in this scene.' : '';})()].filter(Boolean).join(' ') : '',
          reason:requested ? (reason || (st.moving?'Paused during interaction.':ray.preparing?'Preparing the ray tracer on this GPU; the regular picture is shown until it is ready.':'')) : 'Ray tracing is off.'};
      },
      onGraphics(fn) { st.graphicsFns.push(fn); return () => { st.graphicsFns = st.graphicsFns.filter(f => f !== fn); }; },
      setOutlines(on) { st.outline = !!on; for (const fn of st.graphicsFns) fn({...st.graphics}); redraw(); },
      // a look from STYLES (colour, background, specular, rim, depth colours); lighting and outlines are set apart, so
      // a page can keep the user's own choice of those
      setStyle(name) { st.style = STYLES[name] ? name : 'default'; setLook(STYLES[st.style]); redraw(); },
      // the user's own colours over the style: {base, bg} as '#rrggbb', '' or null = the style's own
      setColors({base = st.over.base, bg = st.over.bg} = {}) { st.over = {base: base || '', bg: bg || ''}; setLook(st.styleDef); redraw(); },
      get colors() { return {base: st.look.baseHex, bg: st.look.bgHex, own: Object.assign({}, st.over)}; },
      get background() { return st.look.bgHex; },
      view(axis) {
        // 'side': from the side with z up, turned a little about z so x and y both show (the shift preview, mapshift.js)
        st.q = axis === 'z' ? [0, 0, 0, 1] : axis === 'y' ? qaxis([1, 0, 0], -Math.PI / 2)
          : axis === 'side' ? qmul(qaxis([1, 0, 0], Math.PI / 2), qaxis([0, 1, 0], 0.5)) : qaxis([0, 1, 0], Math.PI / 2);
        redraw();
      },
      // the view as a PNG data URL in the present look; background 'shown' | 'white' | 'transparent'; scale: device
      // pixels per CSS pixel (2: a sharper picture for papers)
      // supersample: the picture drawn at k x its size and averaged down (default 2 on a GPU, when it fits the size
      // limits; 1 = as before): edges and outlines come out smooth, as a figure needs (at
      // 1, a saved picture has the screen's stair-stepped edges and 2 px outlines)
      snapshot({background = 'shown', scale = 0, supersample = 0} = {}) {
        if (st.oTimer) makeOcc();                   // a level still settling: its own shading
        st.moving = false; st.bgOut = background;
        st.forceStill = true;                       // (full quality, also within a stream's busy() time)
        const s0 = scale || Math.min(window.devicePixelRatio || 1, 2) * graphicsBudget(st.graphics, false, software).scale;
        const W = Math.max(1, Math.round(canvas.clientWidth * s0)), H = Math.max(1, Math.round(canvas.clientHeight * s0));
        const k = ssFactor(W, H, supersample, false);
        let url = null;
        try {
          if (k > 1) {                              // (an allocation that fails - GL_OUT_OF_MEMORY, an incomplete target,
            try {                                   // a canvas the browser keeps smaller, a lost context: the 1x picture)
              glErrors(); st.scale = s0 * k; draw();
              url = drawnAt(W * k, H * k) ? downsampled(W, H) : null;
            } catch (e) { console.warn('the supersampled picture failed; drawn at 1x', e); url = null; }
            if (!url) { st.ssFailed = (st.ssFailed || 0) + 1; if (st.releaseExportTargets) st.releaseExportTargets(); }
            st.lastSupersample = url ? k : 1;
          } else st.lastSupersample = 1;
          if (!url) { st.scale = scale || 0; draw(); url = canvas.toDataURL('image/png'); }
          return url;
        } finally { st.forceStill = false; st.bgOut = null; st.scale = 0; if (!st.dead && !gl.isContextLost()) draw(); }
      },
      // a full-quality frame drawn now, in this task (level 0, no stream reduction): a page's own screenshot reads the
      // canvas right after (modelview.js snapshot)
      still() { st.forceStill = true; try { draw(); } finally { st.forceStill = false; } },
      // samples: this export's own count (a movie's frames); capture(canvas): called right after the last sample, in the same
      // task (the drawing buffer is still there), its result returned instead of the PNG
      // supersample (still pictures, not a movie's capture): traced at 2 x the size and averaged down when that stays
      // within 8 M pixels (the edges' and outlines' stair steps and the speckle along outlines - the outline read from a
      // partly covered pixel's mean depth - go; ~4 x the time: 1BRS 900 x 700, 256 samples, RTX 5080 1.3 -> 4.4 s)
      async snapshotAsync({background='shown',scale=0,signal,onProgress,samples=0,capture=null,supersample=0}={}) {
        if(signal?.aborted || st.dead) throw new DOMException('Export cancelled.','AbortError');
        if(st.graphics.raytrace!=='progressive' || rayReason()) return api.snapshot({background,scale,supersample});
        if(ray.exporting) throw new Error('A ray-traced export is already running.');
        if(st.oTimer) makeOcc();
        clearTimeout(still); // Settle the transient motion timer before yielding between samples.
        // (and a stream's: a ray-traced export just after an atom update was blocked by busy and then cancelled by the
        // busy timer's redraw)
        clearTimeout(st.busyTimer); st.busy = false;
        const old={background:st.bgOut,scale:st.scale,moving:false},epoch=ray.epoch;
        const s0=scale||Math.min(window.devicePixelRatio||1,2)*graphicsBudget(st.graphics,false,software).scale;
        const W0=Math.max(1,Math.round(canvas.clientWidth*s0)),H0=Math.max(1,Math.round(canvas.clientHeight*s0));
        const ssk0=capture?1:ssFactor(W0,H0,supersample,true);
        // the samples asked for are per output pixel: supersampled k x k, each sub-pixel gets N / k^2 (at least 1) - the
        // same samples per output pixel, the same noise and about the same time as the 1x export (N per
        // sub-pixel would be 4N per output pixel, 4x the time)
        const N=samples>0?Math.round(samples):rayTarget(),err0=ray.error;
        let ssk=ssk0;
        ray.exporting=true;st.moving=false;st.bgOut=background;ray.count=0;ray.key='';
        const abort=()=>{if(signal?.aborted || st.dead || ray.epoch!==epoch) throw new DOMException('Ray-traced export cancelled.','AbortError');};
        // each sample waits for the GPU (a fence) before the next is queued: hundreds of samples queued at once held the
        // GPU past its watchdog - a lost context gave a black picture, or the page hung (exports above 256 samples)
        // (a queue of fences: the GPU keeps up to 3 samples in hand; yields through a MessageChannel, which a browser does
        // not clamp to 4 ms as it does nested setTimeout(0) - that cost ~4 ms a sample)
        const fences=[];
        const yieldNow=()=>new Promise(resolve=>{const ch=new MessageChannel();ch.port1.onmessage=()=>resolve();ch.port2.postMessage(0);});
        const idle=async(depth)=>{
          fences.push(gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0));gl.flush();
          while(fences.length>depth) {
            const f=fences[0];
            for(let i=0;;i++) { const r=gl.clientWaitSync(f,0,0);
              if(r===gl.ALREADY_SIGNALED||r===gl.CONDITION_SATISFIED||r===gl.WAIT_FAILED||gl.isContextLost()) break;
              await (i<200?yieldNow():new Promise(resolve=>setTimeout(resolve,2))); }
            gl.deleteSync(fences.shift());
          }
          if(performance.now()-lastYield>50) { lastYield=performance.now(); await new Promise(resolve=>setTimeout(resolve,0)); }   // (the page stays responsive)
        };
        let lastYield=performance.now();
        const lost=()=>{if(gl.isContextLost()) throw new Error('The browser lost the WebGL context during the ray-traced export (the GPU was reset); try fewer pixels.');};
        const t0=performance.now();
        // one export at k x k (k 1: as asked)
        const run=async k=>{
          ssk=k;st.scale=k>1?s0*k:(scale||0);ray.count=0;ray.key='';
          ray.target=k>1?Math.max(1,Math.ceil(N/(k*k))):(samples>0?Math.round(samples):0);
          if(k>1) glErrors();
          for(let first=true;;first=false) {
            abort();draw();lost();if(rayReason()) throw new Error(rayReason());
            if(first && st.scale>0) {                // the size asked for, or an explicit refusal (it was cut silently)
              const W=Math.round(canvas.clientWidth*st.scale),H=Math.round(canvas.clientHeight*st.scale);
              if(Math.abs(canvas.width-W)>1||Math.abs(canvas.height-H)>1||gl.drawingBufferWidth<canvas.width||gl.drawingBufferHeight<canvas.height||(k>1&&!drawnAt(W,H)))
                throw new Error(`A ray-traced export is limited to ${Math.min(canvas.width,gl.drawingBufferWidth)} x ${Math.min(canvas.height,gl.drawingBufferHeight)} px here (16 M pixels, the GPU's texture size, the browser's canvas); ${W} x ${H} px were asked for.`);
            }
            onProgress?.(k>1?{samples:Math.min(N,ray.count*k*k),target:N}:{samples:ray.count,target:rayTarget()});
            if(ray.count>=rayTarget()) break;
            await idle(3);lost();
          }
          abort();lost();                          // (no await before the capture: the drawing buffer is this task's)
          const out=capture ? capture(canvas) : k>1 ? downsampled(W0,H0) : canvas.toDataURL('image/png');
          if(!out) throw new Error('the supersampled picture could not be read');
          ray.lastExport={samples:ray.count*k*k,subSamples:ray.count,ms:Math.round(performance.now()-t0),w:k>1?W0:canvas.width,h:k>1?H0:canvas.height,denoised:ray.blend&&st.graphics.rtDenoise>0,supersample:k};
          return out;
        };
        try {
          abort();
          try { return await run(ssk0); }
          catch(e) {
            // supersampled and failed (an allocation, the browser's canvas, the GPU): the export at 1x, as asked
            if(ssk0<=1||e.name==='AbortError'||st.dead||gl.isContextLost()) throw e;
            console.warn('the supersampled ray-traced export failed; traced at 1x',e);st.ssFailed=(st.ssFailed||0)+1;
            fences.forEach(f=>gl.deleteSync(f));fences.length=0;
            if(ray.error!==err0){ray.error=err0;dropRay();}   // (the 2x buffers that could not be allocated: not this view's fault)
            dropRay();if(st.releaseExportTargets) st.releaseExportTargets();   // (the 2x buffers and a page's 2x targets freed before the 1x try)
            return await run(1);
          }
        } finally {
          fences.forEach(f=>gl.deleteSync(f));
          ray.exporting=false;ray.target=0;st.bgOut=old.background;st.scale=old.scale;if(ray.epoch===epoch)st.moving=old.moving;
          ray.count=0;ray.key='';if(!st.dead) redraw();
        }
      },
      // ms per frame (sharp and while moving) over n frames, the GPU waited for each time; and the occupancy's ms
      timing(n = 20) {
        const one = () => { draw(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); };
        const run = mv => { st.moving = mv; st.forceCoarse = mv; one(); const t0 = performance.now(); for (let i = 0; i < n; i++) one(); return (performance.now() - t0) / n; };
        const out = {sharp: run(false), w: canvas.width, h: canvas.height};
        out.moving = run(true);
        st.moving = false; st.forceCoarse = false;
        st.timeOcc = true; makeOcc(); st.timeOcc = false; out.occupancy = st.oMs; out.path = st.oPath;
        draw();
        return out;
      },
      // the surface point under a pointer position (client px), as the shader finds it (the same ray, cut and level; the
      // crossing refined on the trilinear density, as the shader does): {q: [x, y, z] 0..1 of the shown cube, vox: [x, y,
      // z] voxel of the map file (voxel i at i), apix, tile} or null. Several maps: the surface of the shown field (the
      // union, morph, difference, linear); side by side: the map of the tile under the pointer (tile = its map's index)
      pick(cx, cy) {
        const hd = st.head; if (!hd || (!st.data && !st.mdata)) return null;
        const rc = canvas.getBoundingClientRect(), m = st.multi;
        let fx = (cx - rc.left) / Math.max(rc.width, 1), fy = (cy - rc.top) / Math.max(rc.height, 1), W = rc.width, H = rc.height, tile = -1;
        if (m && m.tiles && m.mode === 'all') {
          const t = (st.tileRects || []).find(r => fx >= r.x && fx < r.x + r.w && fy >= r.y && fy < r.y + r.h);
          if (!t) return null;
          tile = t.map; fx = (fx - t.x) / t.w; fy = (fy - t.y) / t.h; W *= t.w; H *= t.h;
        }
        const ux = fx * 2 - 1, uy = 1 - fy * 2;
        const R = mat3FromQuat(st.q);                 // column-major, as uniformMatrix3fv reads it
        const mv = v => [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2], R[2] * v[0] + R[5] * v[1] + R[8] * v[2]];
        const sh = hd.shape, mx = Math.max(...sh), ext = [sh[2] / mx, sh[1] / mx, sh[0] / mx];
        const lens = lensOf(st.graphics);
        const ro = mv([-st.pan[0], -st.pan[1], st.dist * lens.k]).map((x, k) => x + st.ctr[k]);
        let rd = mv([ux * W / Math.max(H, 1), uy, -lens.focal]);
        const L = Math.hypot(...rd); rd = rd.map(x => x / L);
        let tn = -Infinity, tf = Infinity;
        for (let k = 0; k < 3; k++) {
          const a = (-ext[k] / 2 - ro[k]) / rd[k], b = (ext[k] / 2 - ro[k]) / rd[k];
          tn = Math.max(tn, Math.min(a, b)); tf = Math.min(tf, Math.max(a, b));
        }
        if (tf < Math.max(tn, 0)) return null;
        tn = Math.max(tn, 0);
        const fwd = mv([0, 0, 1]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        const at = t => [0, 1, 2].map(k => (ro[k] + rd[k] * t) / ext[k] + 0.5);
        // trilinear byte values (0..1) of channel c of an interleaved array (stride 1 or 4), as LINEAR filtering reads them
        const tri = (arr, stride, c, q) => {
          const p = [q[0] * sh[2] - 0.5, q[1] * sh[1] - 0.5, q[2] * sh[0] - 0.5], n = [sh[2], sh[1], sh[0]];
          const i0 = p.map((x, k) => Math.min(n[k] - 1, Math.max(0, Math.floor(x)))), i1 = i0.map((x, k) => Math.min(n[k] - 1, x + 1));
          const f = p.map((x, k) => Math.min(1, Math.max(0, x - i0[k])));
          const g = (x, y, z) => arr[((z * sh[1] + y) * sh[2] + x) * stride + c];
          const l = (y, z) => g(i0[0], y, z) * (1 - f[0]) + g(i1[0], y, z) * f[0];
          return ((l(i0[1], i0[2]) * (1 - f[1]) + l(i1[1], i0[2]) * f[1]) * (1 - f[2]) + (l(i0[1], i1[2]) * (1 - f[1]) + l(i1[1], i1[2]) * f[1]) * f[2]) / 255;
        };
        // the field above its level (>= 0: inside), as the shader's d(q) >= iso / fieldv >= 0.5
        const ch = (k, q) => tri(st.mdata[k >> 2], 4, k & 3, q);
        const field = q => {
          if (!m) return tri(st.data, 1, 0, q) - st.iso;
          if (tile >= 0) return ch(tile, q) - m.lv[tile];
          if (m.mode === 'linear') { const Lw = m.lin || {w: [], c: -1}; let v = Lw.c; for (let k = 0; k < m.n; k++) v += (Lw.w[k] || 0) * ch(k, q); return v; }
          if (m.mode === 'morph') return (1 - m.t) * (ch(m.a, q) - m.lv[m.a]) + m.t * (ch(m.b, q) - m.lv[m.b]);
          let best = -2;
          for (let k = 0; k < m.n; k++) if (m.on[k] && !(m.mode === 'diff' && k === 0)) best = Math.max(best, ch(k, q) - m.lv[k]);
          return best;
        };
        let hit = null;
        if (st.cut > 0) {
          const tc = (st.depth + dot(st.ctr, fwd) - dot(ro, fwd)) / dot(rd, fwd);
          if (st.cut === 2) { if (tc >= tn && tc <= tf) hit = at(tc); }
          else if (tc > tn) tn = tc;
        }
        if (!hit) {
          const dt = Math.hypot(...ext) / Math.min(900, 3 * mx);
          for (let t = tn; t <= tf; t += dt) {
            if (field(at(t)) < 0) continue;
            let a = Math.max(tn, t - dt), b = t;      // refine the crossing, as the shader does
            if (t > tn) for (let k = 0; k < 8; k++) { const c = 0.5 * (a + b); if (field(at(c)) >= 0) b = c; else a = c; }
            hit = at(b); break;
          }
        }
        if (!hit) return null;
        const cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || [hd.crop, hd.crop, hd.crop];
        return {q: hit, vox: [cs[2] + hit[0] * cz[2] - 0.5, cs[1] + hit[1] * cz[1] - 0.5, cs[0] + hit[2] * cz[0] - 0.5],
                apix: hd.apix_file, tile};
      },
      // more overlays drawn after every frame (besides onFrame): addFrame(fn) -> a function that removes it
      addFrame(fn) { st.frameFns.push(fn); return () => { st.frameFns = st.frameFns.filter(f => f !== fn); }; },
      // the view's turn as a quaternion [x, y, z, w]; turn(rad): about the view's vertical axis (as a sideways drag)
      get orientation() { return st.q.slice(); },
      set orientation(q) { st.q = q.slice(0, 4); redraw(); },
      turn(rad, axis = [0, 1, 0]) { st.q = qmul(st.q, qaxis(axis, rad)); redraw(); },
      // one sharp frame now, at `scale` device pixels per CSS pixel and with this background ('shown' | 'white' |
      // 'transparent'), for a video's frames (v3tools.js); frames(null) puts the screen's back
      frame(o) {
        if (!o) { st.bgOut = null; st.scale = 0; st.moving = false; redraw(); return; }
        if (st.oTimer) makeOcc();
        clearTimeout(still); st.moving = false; st.bgOut = o.background || 'shown'; st.scale = o.scale || 0;
        cancelAnimationFrame(st.raf); st.raf = 0;
        clearTimeout(ray.wait); ray.wait = 0;
        st.videoFrame=true;try{draw();}finally{st.videoFrame=false;}
      },
      get head() { return st.head; },
      get state() { return st; },
      // hooks for overlays drawn over the map (modeloverlay.js): called after every frame; the camera of that frame
      // (rot: column-major, as the shader's rot; a box point p is at rot^T p in the camera frame, the eye at
      // (-pan, dist), the screen at z = -1.8 in front of it); the scene's depth code per device pixel ((t - dist + 1)
      // / 2 in alpha, 255 = nothing; row 0 at the bottom); moving the view
      set onFrame(fn) { st.onFrame = fn || null; redraw(); },
      // a page's own scene pass (w, h): called with the scene target bound instead of the surface program, it writes colour
      // + depth code in alpha there and leaves the GL state as it found it. this.gl, state.software / texV / texO: what it needs
      set scenePass(fn) { st.scenePass = fn || null; redraw(); },
      // a page's own path tracer for its scene (modelview.js): {source() -> GLSL (RAY_GLSL + its own main), bind(program,
      // {w, h, software}) -> true when it set its textures / uniforms (false: not ready, nothing drawn), reason() -> '' or
      // why its scene now keeps the interactive renderer, note() -> what the traced picture leaves out}. volume.js compiles
      // source() once (prog), sets the common ray uniforms, accumulates the samples and keeps the export / progress as for a map
      set sceneTracer(t) {
        // (its programs stay in the cache by their source: rtPrograms; set again, the same scene compiles nothing)
        st.tracer = t || null; redraw(); if (t && st.head) rtPrewarm('scene tracer');
      },
      get gl() { return gl; },
      get software() { return software; },
      get renderer() { return renderer; },
      // dist: the eye's distance (the framing distance st.dist x the lens's k), focal: the lens (1.8 unless fov / projection)
      camera() { const L = lensOf(st.graphics); return {rot: Array.from(mat3FromQuat(st.q)), dist: st.dist * L.k, focal: L.focal, frame: st.dist, pan: st.pan.slice(), ctr: st.ctr.slice(), w: st.sw, h: st.shh, moving: !!st.moving}; },
      // the lens of both renderers: {focal, k (eye distance / framing distance), eye (the eye's distance now)}
      get lens() { const L = lensOf(st.graphics); return {...L, eye: st.dist * L.k}; },
      readDepth() {
        if (!st.scene || !st.sw) return null;
        const d = new Uint8Array(st.sw * st.shh * 4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo); gl.readPixels(0, 0, st.sw, st.shh, gl.RGBA, gl.UNSIGNED_BYTE, d);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return {w: st.sw, h: st.shh, data: d};
      },
      setPan(x, y) { st.pan = [x, y]; redraw(); },
      setDist(d) { st.dist = Math.min(6, Math.max(MIN_DIST, d)); st.zoomed = true; redraw(); },
      // the centre of rotation (box units about the box's centre; [0, 0, 0] the box's centre) and the nearest zoom:
      // focus on a part (a residue) and turn about it
      setCenter(c, minDist) { st.ctr = (c || [0, 0, 0]).slice(0, 3); st.focusPt = null; if (minDist) st.minDist = minDist; redraw(); },
      // the focus of depth of field: a point (box units) or null (the centre of rotation); focusAt(clientX, clientY) puts it
      // on what is under the pointer (st.pointAt - a model view's atom -, else the map's surface) and returns it or null;
      // pickFocus(on): the next click sets it (the Focus here tool)
      setFocusPoint(p) { st.focusPt = p ? [+p[0], +p[1], +p[2]] : null; for (const fn of st.graphicsFns) fn({...st.graphics}); redraw(); },
      get focusPoint() { return st.focusPt ? st.focusPt.slice() : null; },
      get focusLens() { return st.head ? focusLens(st.graphics) : null; },
      // an older look's focus offset (box units) as A in this view's box, clamped as focusA (null: no map yet) - Studio
      // moves its scene's own graphics with it (migrateFocus does the view's)
      legacyFocusA(focus, focusA = 0) { if (!st.head) return null; const r = GRAPHICS_RANGES.focusA; return Math.max(r[0], Math.min(r[1], (+focusA || 0) + (+focus || 0) * boxAOf(st.head))); },
      focusAt(cx, cy) {
        let p = st.pointAt ? st.pointAt(cx, cy) : null;
        if (!p) { const h = api.pick(cx, cy), sh = st.head && st.head.shape; if (h && sh) { const m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m]; p = h.q.map((x, k) => (x - 0.5) * ext[k]); } }
        st.focusPick = false; canvas.style.cursor = '';
        if (p) api.setFocusPoint(p); else for (const fn of st.graphicsFns) fn({...st.graphics});
        return p;
      },
      pickFocus(on = true) { st.focusPick = !!on; canvas.style.cursor = on ? 'crosshair' : ''; for (const fn of st.graphicsFns) fn({...st.graphics}); },
      get focusPicking() { return !!st.focusPick; },
      // labels (residue labels, measurement labels, the overlays' text): shown or not, in the page and in exports
      setLabels, get labelsShown() { return !st.hideLabels; }, onLabels(fn) { st.labelFns.push(fn); return () => { st.labelFns = st.labelFns.filter(f => f !== fn); }; },
      // surface: 'solid' | 'mesh' (the isosurface's triangle edges or grid-plane contours as lines, VS_MLINE; see-through) | 'transparent' (faint
      // over the background, so what is drawn over it reads)
      setSurface(mode, transparency) {
        mode = surfaceAllowed(mode);                // (this session fell back to the mesh after a lost context)
        st.surfaceMode=['solid','transparent','mesh'].includes(mode)?mode:'solid';st.mesh=st.surfaceMode==='mesh'?1:0;
        const value=typeof transparency==='number'&&Number.isFinite(transparency)?Math.max(0,Math.min(0.9,transparency)):st.surfaceMode==='transparent'?0.65:0;
        st.salpha=st.surfaceMode==='solid'?1:1-value;for(const fn of st.graphicsFns)fn({...st.graphics});redraw();
      },
      get surfaceContext(){return surfCtx;},
      get surface(){return {mode:st.surfaceMode||(st.mesh?'mesh':st.salpha<1?'transparent':'solid'),transparency:1-st.salpha};},
      // a zone: each voxel's density pulled to 0 by a weight (Uint8Array on the shown grid, 255 = kept as it is;
      // null: the whole map again). The threshold is untouched; the occupancy is remade
      setZone(w) {
        if (!st.head || !st.data || st.multi) return false;
        if (!st.data0) st.data0 = st.data;
        const src = st.data0;
        let out = src;
        st.zoneW = w && w.length === src.length ? w : null;
        if (w && w.length === src.length) {
          const z = Math.round(255 * Math.min(1, Math.max(0, -st.head.min / (st.head.max - st.head.min)))), R = st.rmask;
          out = new Uint8Array(src.length);
          for (let i = 0; i < src.length; i++) { const v = src[i]; out[i] = R && !R[i] ? Math.min(v, z) : v > z ? z + (((v - z) * w[i] + 127) / 255 | 0) : v; }
        } else if (st.rmask) out = regionMasked(src);
        st.data = out;
        const sh = st.head.shape;
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, sh[2], sh[1], sh[0], gl.RED, gl.UNSIGNED_BYTE, out);
        st.oIso = -1; occLater(0); redraw();
        return true;
      },
      redraw() { redraw(); },
      surfaceDepth,                                 // (modelview.js: the mesh's front layer in a model view)
      meshLayerDepths: () => (MLN.tex ? lineLayerDepths(gl, MLN.fbo, MLN.w, MLN.h) : null),
      // the mesh's lines drawn now: {own: this view's (a map alone), n segments, ms to extract them}
      get meshLines() { const own = meshOwn() && !!st.meshNow; return {own, n: own ? MLN.n : 0, ms: MLN.ms, made: MLN.made || 0, over: !!(st.mesh && MLN.data === st.data && !MLN.ok), fbFail: MLN.fbFail || '', style: MLN.sty || null}; },
      get motion() { return MOTION; },
      setMotion(mode) {                             // 'sharp' | 'auto' | 'coarse' while turning; remembered per browser
        if (!MOTION_MODES.includes(mode)) return;
        MOTION = mode; st.mLevel = st.mStart = mode === 'coarse' ? 3 : 0; st.mIv = []; st.mDrag = false;
        try { localStorage.setItem('celeris-v3-motion', mode); } catch (e) { /* no storage: this view only */ }
        redraw();
      },
      dispose() {
        for (const r of LIVE) if (r.deref() === api) LIVE.delete(r);
        if (typeof window !== 'undefined') window.removeEventListener('keydown', onLabelKey);
        st.dead = true;clearTimeout(still);clearTimeout(st.settleTimer);canvas.removeEventListener('webglcontextlost', onLost);canvas.removeEventListener('webglcontextrestored', onRestored);if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);if (lostNote) lostNote.remove();dropRay();rtp.drop();bloomDrop();clearTimeout(BL.poll);if(majTex)gl.deleteTexture(majTex); ro.disconnect(); clearTimeout(st.oTimer); cancelAnimationFrame(st.raf); dropFrames(); gpuTimer.dispose();
        clearTimeout(st.rtPause); clearTimeout(st.busyTimer); clearTimeout(fencePoll); for (const x of fences.splice(0).concat(stripFences.splice(0))) gl.deleteSync(x.f); if (reducedEl) { reducedNote(false); reducedEl.remove(); } rtLoadNote(''); if (rl.el) rl.el.remove(); if (st.lostNoteEl) st.lostNoteEl.remove();
        for (const k of ['texV', 'texC', 'texM', 'texO', 'texOs', 'scene', 'sceneAux']) if (st[k]) gl.deleteTexture(st[k]);
        dropTileOcc();
        for (const t of [MLN.tex, MLN.ztex]) if (t) gl.deleteTexture(t); if (MLN.depth) gl.deleteRenderbuffer(MLN.depth); gl.deleteFramebuffer(MLN.fbo);
        dropSZ();
        gl.deleteBuffer(MLN.seg); gl.deleteBuffer(MLN.corner); gl.deleteVertexArray(MLN.vao); gl.deleteProgram(progLine);
        st.mv.forEach(t => gl.deleteTexture(t)); gl.deleteTexture(dummyR); gl.deleteTexture(dummyRGBA); gl.deleteTexture(dummy2);
        for (const p of [prog, progOcc, progOmip, progPost]) gl.deleteProgram(p);
        gl.deleteFramebuffer(st.fbo); gl.deleteFramebuffer(st.fboOcc);
      },
    };
    if (typeof WeakRef === 'function') LIVE.add(new WeakRef(api));   // (CelerisVolume.viewers(): the console snippet that reports the tracer's start)
    return api;
  }
  // the colour maps of a colour volume (rdylbu, turbo, ramp: uniforms crange, cmap), for a page scene's own shader
  const RAMP_GLSL = FS.slice(FS.indexOf('  vec3 rdylbu(float t)'), FS.indexOf('  float d(vec3 q)'));
  window.CelerisVolume = {create, viewers: () => [...LIVE].map(r => r.deref()).filter(Boolean), RAMP_GLSL, RAMPS, CMAPS, cmapIndex, lineLayerDepths, MESH_FRONT_GLSL, FS_SURFZ, meshLinesOf, meshSettle, meshBoxOf, uploadSegments, glError, MESH_MAX_SEGMENTS, MASK_DEFAULT, MASK_STYLES, meshMaxSegments: MESH_MAX_SEGMENTS,
    MESH_MAX_SEGMENTS_LOW, meshMaxSegmentsLowEnd: MESH_MAX_SEGMENTS_LOW, meshBudget, meshKeep, meshFor, meshStyleFor, LINE_QUAD_GLSL, VS_MLINE, FS_MLINE, STYLES, PALETTES, MAPCOLORS, DIFFCOLORS, AO_GLSL, LIGHT_GLSL, VS, RAY_GLSL,
    graphicsSettings, graphicsBudget, raytraceSupport, renderMode, bloomLevels, BLOOM: {src: FS_BLOOM_SRC, down: FS_BLOOM_DOWN, up: FS_BLOOM_UP, T: BLOOM_T, K: BLOOM_K, MU: BLOOM_MU, OCT: BLOOM_OCT}, VOL_GLSL, volumetricOf, volVariant, SPECK_N, FS_RAY_OF, RENDER_MODES, graphicsUniforms,
    MOTION_LEVELS, motionNext, motionAdjust, motionStart, motionFirst, surfacePref, rememberSurface, surfacePicked, surfaceAllowed, rtLightSet, migrateGraphics, RT_SHADERS: {resolve: FS_RESOLVE, atrous: FS_ATROUS, split: FS_SPLIT, mapRay: FS_RAY_MAP}, rtPrograms, rtOut, rtLoadText, RT_LOAD_MAX_MS, RT_QUALITY, RT_LIGHTS, RT_LOOKS, LIGHT_PRESETS, GRAPHICS_DEFAULTS, GRAPHICS_RANGES, GRAPHICS_CHOICES, lensOf, FOV0};
})();
