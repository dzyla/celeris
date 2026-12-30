// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 5 of studio.js: the Graphics panel (pageGraphics(page), run by studio.js) - the table of
// render settings (RG), each control's value and setter, looks and presets, the ray tracer's badge.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageGraphics = function (page) {
  'use strict';
  const {$, esc, hex6, SC, CMD, V, status, themeBg, S, resolved, undoStack, redoStack, snap, syncUndo, draw,
    SCol} = page;
  // ---------------------------------------------------------------- the graphics panel
  // A preset (a complete look, studioscene.js STUDIO_MODES) and every setting of the renderers over it, grouped, with
  // lighting presets and the key light's dome (lightpad.js). A setting the scene sets itself is marked (●: click to give
  // it back to the preset); "Reset to preset" drops them all. Settings of the screen and the lights apply at once
  // (S.regraph: the path tracer keeps its samples when only its screen pass reads them), the others redraw the scene.
  // Everything is in the spec (graphics, lighting, outlines, material, look, fog, chain_colors, colors): saved scenes and
  // celeris render draw the same picture. Each change can be undone.
  const opt = (v, t) => [v, t];
  const RG = [
    ['Lighting', [
      {k: 'lightpreset', w: 'special', t: 'presets', l: 'presets', tip: 'a lighting set-up: one click, then adjust (both renderers)'},
      {k: 'lightpad', w: 'special', t: 'pad', l: 'key light', tip: 'drag the dot: the centre is straight above the scene, the bottom edge toward you'},
      {k: 'lighting', w: 'top', t: 'select', l: 'lighting', o: [opt('simple', 'simple: one light'), opt('soft', 'soft: occlusion'), opt('full', 'full: occlusion, shadows')], tip: 'the interactive renderer\'s light: one light, soft (ambient occlusion, a mild key light) or full (occlusion and the key light\'s shadows)'},
      {k: 'azimuth', l: 'key direction', min: -180, max: 180, step: 1, u: '°', tip: 'where the key light comes from, around the view (degrees; 0 = from the viewer)'},
      {k: 'elevation', l: 'key height', min: 5, max: 85, step: 1, u: '°', tip: 'how high the key light stands above the view\'s horizon (degrees)'},
      {k: 'key', l: 'key light', min: 0, max: 2, step: 0.05, tip: 'the key light\'s strength (0: ambient light alone)'},
      {k: 'ambient', l: 'ambient light', min: 0.25, max: 2, step: 0.05, tip: 'light from all around (the path tracer: the environment dome\'s share)'},
      {k: 'specular', l: 'highlights', min: 0, max: 2, step: 0.05, tip: 'the interactive renderer\'s highlights (the path tracer: Reflectivity)'},
      {k: 'rtLights', rt: 1, t: 'select', l: 'light rig', o: [opt('studio', 'Key, fill and rim (default)'), opt('soft', 'Overcast: few shadows'), opt('sun', 'Sun: one hard light'), opt('key_dome', 'One key light and a sky dome')], tip: 'the path tracer\'s lights: a key, a fill and a rim light under a neutral dome; an overcast sky (few shadows); one strong light (crisp shadows); or one key light with a sky dome (the tracer\'s first estimator)'},
      {k: 'rtFill', rt: 1, l: 'fill light', min: 0, max: 4, step: 0.05, tip: 'the rig\'s fill light (opposite the key, low) relative to the key'},
      {k: 'rtRim', rt: 1, l: 'rim light', min: 0, max: 4, step: 0.05, tip: 'the rig\'s rim light (behind the scene) relative to the key'},
      {k: 'rtLightSize', rt: 1, l: 'light size', min: 0, max: 0.5, step: 0.01, tip: 'the key light\'s angular radius: larger, softer shadow edges'},
      {k: 'rtEnvironment', rt: 1, l: 'environment', min: 0, max: 2, step: 0.05, tip: 'the dome\'s brightness: light reaching into crevices and shadows'}]],
    ['Material', [
      {k: 'material', w: 'top', t: 'select', l: 'model shading', o: [opt('flat', 'Flat: no shading'), opt('matte', 'Matte'), opt('soft', 'Soft: matte with occlusion'), opt('standard', 'Plastic: highlights, no occlusion'), opt('full', 'Shiny with occlusion')], tip: 'how the interactive renderer shades models: flat colour, matte, matte with occlusion, plastic with highlights, or shiny with occlusion'},
      {k: 'look', w: 'top', t: 'select', l: 'model look', o: [opt('bright', 'Bright (default)'), opt('dim_rim', 'Dim, strong rim light'), opt('coot', 'Coot'), opt('cootchain', 'Coot, by chain')], tip: 'the model\'s light balance in the interactive renderer (Coot: Coot\'s colours, Emsley et al. 2010)'},
      {k: 'finish', w: 'finish', rt: 1, t: 'select', l: 'finish', o: [opt('custom', 'custom'), opt('soft_satin', 'Soft satin'), opt('matte', 'Matte'), opt('satin', 'Satin'), opt('glossy', 'Glossy')], tip: 'the path tracer\'s surface: soft satin, matte (no highlights), satin, glossy (sharp highlights); sets roughness and reflectivity'},
      {k: 'rtRoughness', rt: 1, l: 'roughness', min: 0.04, max: 1, step: 0.01, tip: 'micro-roughness: 1 is chalk, 0.2 polished plastic (path tracer; an object can have its own: its settings on the left)'},
      {k: 'rtReflectivity', rt: 1, l: 'reflectivity', min: 0, max: 1, step: 0.01, tip: 'how much light the surface mirrors (0: none; plastics about 0.04 - 0.1)'}]],
    ['Ambient occlusion & shadows', [
      {k: 'aoon', w: 'aoon', t: 'check', l: 'occlusion on', tip: 'darken crevices and contacts (interactive renderer; switches lighting to soft when it is simple)'},
      {k: 'ao', l: 'occlusion', min: 0, max: 2, step: 0.05, tip: 'how dark crevices and buried parts get (interactive renderer, lighting soft / full; 0: off)'},
      {k: 'radius', l: 'occlusion reach', min: 0.25, max: 3, step: 0.05, tip: 'how far the occlusion looks (interactive renderer): small, fine creases; large, whole grooves'},
      {k: 'shadow', l: 'shadows', min: 0, max: 1, step: 0.05, tip: 'the key light\'s shadows (interactive renderer, lighting full)'},
      {k: 'softness', l: 'shadow softness', min: 0.25, max: 3, step: 0.05, tip: 'the shadows\' soft edge (interactive renderer)'},
      {k: 'rtAoRadius', rt: 1, t: 'number', l: 'occlusion reach Å', min: 0, max: 500, step: 1, tip: 'the path tracer\'s occlusion: light from the dome is blocked only by what lies within this distance (Å; 0 = any distance: deep pockets go dark)'},
      {k: 'rtAoStrength', rt: 1, l: 'occlusion', min: 0, max: 1, step: 0.05, tip: 'the path tracer\'s occlusion strength (1: physical)'}]],
    ['Outlines', [
      {k: 'outlines', w: 'top', t: 'check', l: 'outlines', tip: 'silhouette lines where the depth steps (both renderers)'},
      {k: 'outlineWidth', l: 'width', min: 0.5, max: 4, step: 0.1, u: ' px', tip: 'line width (pixels at the view\'s size; exports keep the look)'},
      {k: 'outlineSensitivity', l: 'sensitivity', min: 0.002, max: 0.05, step: 0.001, tip: 'the smallest depth step drawn: lower, more inner lines'},
      {k: 'outlineColor', t: 'color', l: 'colour', tip: 'the lines\' colour'},
      {k: 'outlineTint', l: 'own colour', min: 0, max: 1, step: 0.05, tip: 'toward each surface\'s own darker colour instead of the line colour (1: the surface\'s own)'}]],
    ['Camera', [
      {k: 'projection', t: 'select', l: 'projection', o: [opt('perspective', 'perspective'), opt('orthographic', 'orthographic')], tip: 'perspective, or orthographic (no foreshortening: sizes comparable across the picture)'},
      {k: 'fov', l: 'field of view', min: 5, max: 100, step: 1, u: '°', tip: 'the lens: narrow (20 - 35°) flattens perspective as figures do; the centre keeps its size'},
      {k: 'dof', l: 'depth of field', min: 0, max: 1, step: 0.02, tip: 'the lens\'s aperture: parts away from the focus blur (0: all sharp)'},
      {k: 'focusA', l: 'focus offset Å', min: -100, max: 100, step: 0.5, tip: 'where the picture is sharp: Å from the focus point (the centre of rotation, or a point picked with Ctrl / Cmd + click); negative toward you'},
      {k: 'pickfocus', w: 'special', t: 'pickfocus', l: 'focus', tip: 'click a point in the view: the lens focuses there (the focus offset above: graphics focusA)'},
      {k: 'focusRangeA', l: 'sharp depth Å', min: 0, max: 100, step: 0.5, tip: 'how deep the sharp zone is, in Å (0: an older scene\'s own focus range, relative to the box)'},
      {k: 'blur', l: 'blur', min: 0, max: 12, step: 0.5, tip: 'the interactive renderer\'s blur outside the focus (pixels)'}]],
    ['Atmosphere', [
      {k: 'fog', w: 'top', l: 'depth cue', min: 0, max: 1, step: 0.05, tip: 'models: far parts fade into the background (0: none; 1: the far side gone)'},
      {k: 'fog', l: 'fog', min: 0, max: 1, step: 0.05, tip: 'haze over the whole picture with depth (screen pass)'},
      {k: 'fogStart', l: 'fog start', min: -1, max: 1, step: 0.05, tip: 'where the haze begins: -1 front .. 1 back'}]],
    ['Colour', [
      {k: 'bg', w: 'colors', t: 'color', l: 'background', tip: 'the background colour (the export can make it white or transparent)'},
      {k: 'base', w: 'colors', t: 'color', l: 'map colour', tip: 'the colour of maps without their own (an object\'s colour comes first)'},
      {k: 'chain_colors', w: 'top', t: 'select', l: 'chain colours', o: (SCol ? SCol.LIBRARY : [['studio', 'Studio bright']]).map(([n, l, note]) => opt(n, note ? `${l} (${note})` : l)), tip: 'the colours of chains, entities and models (objects coloured by chain, entity or one colour without their own); the same list as the Colours tab'},
      {k: 'exposure', l: 'exposure', min: -2, max: 2, step: 0.05, u: ' EV', tip: 'brightness in stops (both renderers)'},
      {k: 'contrast', l: 'contrast', min: 0.5, max: 2, step: 0.01, tip: 'contrast about the middle grey'},
      {k: 'saturation', l: 'saturation', min: 0, max: 2, step: 0.01, tip: 'colour strength (0: greys)'},
      {k: 'rtTone', rt: 1, t: 'select', l: 'tone', o: [opt('filmic', 'Filmic'), opt('agx', 'Soft highlights (AgX)'), opt('neutral', 'Neutral: clips at white'), opt('exponential', 'Exponential: flattened highlights')], tip: 'how traced light becomes screen colour: filmic keeps a lit colour as itself, AgX rolls highlights off softly toward white, neutral clips at white, exponential flattens highlights'}]],
    ['Effects', [
      {k: 'rtEnv', rt: 1, t: 'select', l: 'environment', o: [opt('dome', 'Neutral dome'), opt('studio', 'Bright top'), opt('sunset', 'Sunset: warm low, blue high'), opt('cool', 'Cool'), opt('overcast', 'Overcast: even'), opt('dark', 'Dark')], tip: 'the light from all around (path tracing): a gradient from below to above'},
      {k: 'rtEnvStrength', rt: 1, l: 'environment strength', min: 0, max: 4, step: 0.05, tip: 'how bright the surroundings are'},
      {k: 'rtFloor', rt: 1, t: 'select', l: 'floor', o: [opt('off', 'none'), opt('catcher', 'shadow catcher'), opt('floor', 'floor')], tip: 'a floor under the scene (path tracing): a shadow catcher keeps the background and adds the scene\'s shadow; a floor is a pale surface'},
      {k: 'rtFloorY', rt: 1, l: 'floor height', min: -3, max: 0, step: 0.05, tip: 'how far below the centre (in the scene\'s radius)'},
      {k: 'bloom', l: 'bloom', min: 0, max: 1, step: 0.02, tip: 'a soft glow about the brightest parts (both renderers)'},
      {k: 'bgGradient', t: 'colornone', l: 'background gradient', tip: 'the background fades from this colour at the bottom to the background colour at the top'}]],
    // volumetric media (path tracing only): shown while the path tracer is on, each medium's
    // settings while it is on (dep: the v3tools rule - a control is shown only when it acts)
    ['Volumetric', [
      {k: 'rtCloud', rt: 1, t: 'select', l: 'density cloud', o: [opt('off', 'off'), opt('surface', 'about the surface'), opt('alone', 'cloud alone')], dep: g => g.raytrace === 'progressive', tip: 'the map\'s density as a glowing cloud: about the contour surface (the weaker density around it), or the cloud alone without the surface'},
      {k: 'rtCloudDensity', rt: 1, l: 'cloud density', min: 0, max: 10, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'how opaque the cloud is: the optical depth of 10 Å of density at the top of its range'},
      {k: 'rtCloudLo', rt: 1, l: 'cloud from', min: 0, max: 2, step: 0.01, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'the density where the cloud begins, as a fraction of the contour level (0.4: 40 % of it)'},
      {k: 'rtCloudHi', rt: 1, l: 'cloud full at', min: 0.05, max: 4, step: 0.01, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'the density where the cloud is thickest, as a fraction of the contour level (1: at the surface)'},
      {k: 'rtCloudColor', rt: 1, t: 'colornone', l: 'cloud colour', dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'the cloud\'s colour; unticked, the map\'s own colour (or its colouring, such as local resolution)'},
      {k: 'rtCloudG', rt: 1, l: 'cloud anisotropy', min: -0.9, max: 0.9, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtCloud !== 'off', tip: 'how the cloud scatters light: 0 evenly, above 0 forward (glows when lit from behind), below 0 back toward the light'},
      {k: 'rtHaze', rt: 1, t: 'select', l: 'light shafts', o: [opt('off', 'off'), opt('on', 'on: haze')], dep: g => g.raytrace === 'progressive', tip: 'a thin haze around the scene lit by the lights: the scene\'s shadows in it show as light shafts (clearest with the sun rig and a small light behind the scene)'},
      {k: 'rtHazeDensity', rt: 1, l: 'haze density', min: 0, max: 4, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtHaze === 'on', tip: 'how thick the haze is: its optical depth across the particle'},
      {k: 'rtHazeColor', rt: 1, t: 'color', l: 'haze colour', dep: g => g.raytrace === 'progressive' && g.rtHaze === 'on', tip: 'the haze\'s colour'},
      {k: 'rtHazeG', rt: 1, l: 'haze anisotropy', min: -0.9, max: 0.9, step: 0.05, dep: g => g.raytrace === 'progressive' && g.rtHaze === 'on', tip: 'how the haze scatters light: above 0 forward (bright toward a light behind the scene), 0 evenly'},
      // specks: tiny particles floating about the scene, glowing or reflecting the lights
      {k: 'rtSpecks', rt: 1, t: 'select', l: 'specks', o: [opt('off', 'off'), opt('on', 'on: floating specks')], dep: g => g.raytrace === 'progressive', tip: 'tiny particles floating about the scene, like dust in a light beam: some glow, the others catch the lights (they sparkle when lit from behind); out of focus with depth of field they become soft discs'},
      ...[['rtSpeckAmount', 'speck amount', 0, 4, 0.05, 'how many: 1 is about 3000 in the region'],
        ['rtSpeckSize', 'speck size', 0.1, 40, 0.1, 'their mean diameter, a soft glow at half its peak (in Å, or in pixels of the view - unit below); each is 0.5 - 1.5 times it'],
        ['rtSpeckGlow', 'speck glow', 0, 1, 0.05, 'the share that glow (0: all reflect the lights, 1: all glow)'],
        ['rtSpeckBright', 'speck brightness', 0, 20, 0.1, 'how bright the glowing ones are (the reflecting ones: up to white) - and the light they cast'],
        ['rtSpeckLight', 'speck light', 0, 50, 0.5, 'the light the glowing specks cast on the scene, times their glow: 0 none, 1 as much as specks that bright would cast (little: they are small), 10 by default']].map(([k, l, min, max, step, tip]) =>
        ({k, rt: 1, l, min, max, step, dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip})),
      {k: 'rtSpeckUnit', rt: 1, t: 'select', l: 'speck size in', o: [opt('px', 'pixels of the view'), opt('A', 'Å')], dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'Å: specks nearer the camera look larger; pixels: the same size on screen at any depth'},
      {k: 'rtSpeckColor', rt: 1, t: 'colornone', l: 'speck colour', dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'the specks\' colour; unticked, the light\'s (glowing ones the haze\'s colour, reflecting ones white)'},
      {k: 'rtSpeckSpread', rt: 1, t: 'select', l: 'speck spread', o: [opt('haze', 'in the haze'), opt('shell', 'shell about the molecule')], dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'where they float: through the haze\'s layer across the view (fading sideways), or in a shell around the molecule'},
      {k: 'rtSpeckSeed', rt: 1, t: 'number', l: 'speck seed', min: 0, max: 99999, step: 1, dep: g => g.raytrace === 'progressive' && g.rtSpecks === 'on', tip: 'another arrangement of the specks (the same seed: the same specks)'}]],
    ['Mesh', [
      {k: 'meshLayers', t: 'select', l: 'mesh layers', o: [opt('all', 'all layers'), opt('front', 'front layer only')], tip: 'a map drawn as a mesh: every layer of its lines, front and back (Coot\'s, Emsley et al. 2010), or only those on the surface you see - the near layer, for figures'}]],
    ['Path tracing', [
      {k: 'raytrace', t: 'select', l: 'path tracing', o: [opt('off', 'off: interactive'), opt('progressive', 'on: progressive')], tip: 'trace light physically (shadows, occlusion and light between objects); the view refines while it rests'},
      {k: 'rtQuality', rt: 1, t: 'select', l: 'quality', o: [opt('custom', 'custom'), opt('preview', 'preview: 32 samples'), opt('figure', 'figure: 128, denoised'), opt('poster', 'poster: 1024')], tip: 'samples, bounces and denoiser together'},
      {k: 'rtSamples', rt: 1, t: 'number', l: 'samples', min: 1, max: 16384, step: 1, tip: 'samples per pixel (the view and exports; the export can ask for its own)'},
      {k: 'rtDenoise', rt: 1, l: 'denoise', min: 0, max: 1, step: 0.05, tip: 'the edge-aware denoiser\'s share (0: the raw samples)'},
      {k: 'rtBounces', rt: 1, t: 'select', l: 'bounces', o: [opt(1, '1'), opt(2, '2')], tip: 'light bounces: 2 lets light reflect between surfaces'},
      {k: 'rtQmc', rt: 1, t: 'check', l: 'stratified', tip: 'Sobol sample points (less noise for the same samples)'},
      {k: 'quality', t: 'select', l: 'interactive', o: [opt('fast', 'fast'), opt('auto', 'auto'), opt('high', 'high'), opt('ultra', 'ultra')], tip: 'the interactive renderer\'s occlusion and shadow samples (ultra: also supersampled)'}]],
  ];
  const FINISH = {soft_satin: [0.55, 0.04], matte: [1, 0], satin: [0.5, 0.04], glossy: [0.25, 0.08]};
  const finishName = (r, f) => Object.keys(FINISH).find(k => Math.abs(FINISH[k][0] - r) < 1e-6 && Math.abs(FINISH[k][1] - f) < 1e-6) || 'custom';
  const frameObj = () => { const r = resolved(); return r && r.frame && r.frame.kind === 'map' ? page.spec.objects[r.frame.object] : null; };
  const eff = () => SC.effective(page.spec, frameObj());
  // a control's value (effective) and whether the scene sets it itself
  function ctlGet(c, E) {
    if (c.w === 'top') return c.k === 'fog' ? E.fog : E[c.k];
    if (c.w === 'colors') return E[c.k];
    if (c.w === 'finish') return finishName(E.graphics.rtRoughness, E.graphics.rtReflectivity);
    if (c.w === 'aoon') return E.graphics.ao > 0 && E.lighting !== 'simple';
    return E.graphics[c.k];
  }
  // the spec's raytrace layer (over graphics: a scene from render.py or a file); the panel's own keys are in graphics
  const rtLayer = () => (page.spec.raytrace && typeof page.spec.raytrace === 'object' ? page.spec.raytrace : {});
  function ctlOwn(c) {
    const g = Object.assign({}, page.spec.graphics || {}, rtLayer());
    if (c.w === 'top') return page.spec[c.k] != null;
    if (c.w === 'colors') return !!(page.spec.colors && page.spec.colors[c.k]);
    if (c.w === 'finish') return 'rtRoughness' in g || 'rtReflectivity' in g;
    if (c.w === 'aoon') return 'ao' in g;
    return c.k in g;
  }
  // a control's name in the command line (graphics <name> <value>: studiocmd.js panelKeys)
  const TOP_NAME = {fog: 'depthCue', chain_colors: 'chainColors'}, COLOR_NAME = {bg: 'background', base: 'mapColor'};
  const panelKey = c => (c.w === 'top' ? TOP_NAME[c.k] || c.k : c.w === 'colors' ? COLOR_NAME[c.k] : c.w === 'aoon' ? 'aoOn' : c.k);
  // the panel's change of one setting (studiocmd.js panelSet: the command graphics <name> <value> does the same)
  function ctlSet(c, v) { CMD.panelSet(page.spec, panelKey(c), v, eff()); }
  // the command that does what the control did (a change in a side panel shows its command in the log): the
  // control's change runs it, so the log shows it and typing it again does the same
  const ctlLine = (c, v) => CMD.panelLine(panelKey(c), v);
  const layerRules = (sp, g0, touched) => CMD.layerRules(sp, g0, touched);   // (studiocmd.js: the command line's rule)
  const LIVE = c => !c.w || c.w === 'colors' || c.w === 'finish' || c.w === 'aoon' || (c.w === 'top' && ['lighting', 'outlines'].includes(c.k));
  const fmt = (c, v) => typeof v !== 'number' ? '' : (Math.abs(v) >= 100 || c.step >= 1 ? String(Math.round(v)) : c.step < 0.01 ? v.toFixed(3) : v.toFixed(2)) + (c.u || '');
  // undo: the scene before the first change of an edit (a slider's drag is one change)
  let editFrom = null;
  const editStart = () => { if (!editFrom) editFrom = snap(); };
  function editEnd() {
    if (editFrom && editFrom !== snap()) { undoStack.push(editFrom); if (undoStack.length > 60) undoStack.shift(); redoStack.length = 0; syncUndo(); }
    editFrom = null;
  }
  // a panel's change through the command line: logged ('› line') and run as if typed. quiet: the
  // screen's and the lights' settings alone (S.quiet: no restyle - the path tracer keeps its samples when only its
  // screen pass reads them). from: a drag's scene before it - the live preview is set back first, so the command's
  // change is the drag's one undo step (a drag that ends where it began runs nothing)
  function panelRun(line, {quiet = false, from = null} = {}) {
    editFrom = null;
    if (from) { if (from === snap()) return Promise.resolve(''); page.spec = JSON.parse(from); }
    return page.command(line, {quiet}).catch(() => '');
  }
  // a change of panel settings: the viewer at once when only the screen and the lights change, else a redraw
  function applyEdit(live, redraw) {
    if (!redraw) { S.regraph(page.spec); S.drawKey(); if (!live) syncGraphics(); }
    else if (!live) draw().then(syncGraphics);
  }
  let pad = null;
  function applyLightPreset(k) {
    const p = (V.LIGHT_PRESETS || {})[k]; if (!p) return '';
    editStart();
    ctlSet({w: 'top', k: 'lighting'}, p.light);
    for (const [key, v] of Object.entries(p.graphics)) ctlSet({k: key}, v);
    editEnd(); applyEdit(false, false);
    return `lighting: ${p.label}`;
  }
  function buildRender() {
    const opened = new Set([...document.querySelectorAll('#rctl details[open]')].map(d => d.dataset.g));
    if (!document.querySelector('#rctl details')) { opened.add('Lighting'); opened.add('Ambient occlusion & shadows'); }
    $('#rctl').innerHTML = RG.map(([g, list], gi) => `<details class="rg" data-g="${esc(g)}" ${opened.has(g) ? 'open' : ''}><summary>${esc(g)} <span class="own" data-own="${gi}"></span></summary>${list.map((c, ci) => {
      const id = `rc_${gi}_${ci}`, lab = `<label for="${id}" title="${esc(c.tip)}">${esc(c.l)}${c.rt ? '<span class="rt" title="path tracing">RT</span>' : ''}</label>`;
      if (c.t === 'presets') return `<div class="rc wide" data-c="${gi}:${ci}" data-k="${c.k}"><span class="btns" style="grid-column:1/5">${Object.entries(V.LIGHT_PRESETS || {}).map(([k, p]) => `<button type="button" data-lp="${k}" title="${esc(c.tip)}">${esc(p.label)}</button>`).join('')}</span></div>`;
      if (c.t === 'pickfocus') return `<div class="rc wide" data-c="${gi}:${ci}" data-k="${c.k}"><label title="${esc(c.tip)}">${esc(c.l)}</label><span style="grid-column:2/5"><button type="button" id="pickfocus" title="${esc(c.tip)}">Focus at a click</button></span></div>`;
      if (c.t === 'pad') return `<div class="rc wide" data-c="${gi}:${ci}" data-k="${c.k}"><label title="${esc(c.tip)}">${esc(c.l)}<br><button type="button" class="quiet" id="lpview" style="padding:2px 0;font-size:11.5px" title="put the key light at the viewer">from the viewer</button></label><span id="lpad" style="grid-column:2/5"></span></div>`;
      let inp;
      if (c.t === 'select') inp = `<select id="${id}" title="${esc(c.tip)}">${c.o.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('')}</select>`;
      else if (c.t === 'check') inp = `<span><input type="checkbox" id="${id}" title="${esc(c.tip)}"></span>`;
      else if (c.t === 'color') inp = `<span><input type="color" id="${id}" title="${esc(c.tip)}"></span>`;
      else if (c.t === 'colornone') inp = `<span><input type="checkbox" id="${id}_on" title="${esc(c.tip)}" aria-label="${esc(c.l)} on"> <input type="color" id="${id}" title="${esc(c.tip)}"></span>`;
      else if (c.t === 'number') inp = `<input type="number" id="${id}" min="${c.min}" max="${c.max}" step="${c.step}" title="${esc(c.tip)}">`;
      else inp = `<input type="range" id="${id}" min="${c.min}" max="${c.max}" step="${c.step}" title="${esc(c.tip)}">`;
      return `<div class="rc" data-c="${gi}:${ci}" data-k="${esc((c.w ? c.w + ':' : '') + c.k)}">${lab}${inp}<span class="v"></span><button class="ov" title="your own value: click to use the preset's" aria-label="use the preset's ${esc(c.l)}">●</button></div>`;
    }).join('')}</details>`).join('');
    $('#rctl').querySelectorAll('.rc:not(.wide)').forEach(row => {
      const [gi, ci] = row.dataset.c.split(':').map(Number), c = RG[gi][1][ci], el = row.querySelector(c.t === 'colornone' ? 'input[type=color]' : 'input, select');
      const read = () => c.t === 'check' ? el.checked : c.t === 'select' ? (c.k === 'rtBounces' ? +el.value : el.value) : c.t === 'color' ? el.value
        : c.t === 'colornone' ? (row.querySelector('input[type=checkbox]').checked ? el.value : '') : +el.value;
      if (c.t === 'colornone') {
        // (the swatch always opens its picker: a colour picked while unticked ticks it - a disabled swatch would open none)
        const on = row.querySelector('input[type=checkbox]');
        on.addEventListener('change', () => commit(false));
        for (const ev of ['input', 'change']) el.addEventListener(ev, () => { on.checked = true; el.classList.remove('unset'); });
      }
      // a drag previews live; its end (change) runs the command that sets the value - one log line, one undo step
      const commit = live => {
        if (live) { editStart(); ctlSet(c, read()); applyEdit(true, !LIVE(c)); }
        else panelRun(ctlLine(c, read()), {quiet: LIVE(c), from: editFrom});
        row.querySelector('.v').textContent = fmt(c, read());
      };
      el.addEventListener('input', () => { if (c.t !== 'select' && c.t !== 'check' && c.t !== 'number') commit(true); });
      el.addEventListener('change', () => commit(false));
      row.querySelector('.ov').onclick = () => panelRun(ctlLine(c, null), {quiet: LIVE(c)});
    });
    // a lighting preset through the command line (the log shows lighting rim ...)
    const LP_WORD = {studio_soft: 'key-light', three_point: 'three-point', top: 'top', rim: 'rim', flat: 'figure'};
    $('#rctl').querySelectorAll('[data-lp]').forEach(b => { b.onclick = () => {
      const w = LP_WORD[b.dataset.lp];
      if (w) page.command(`lighting ${w}`).then(m => status(m || '')).catch(e => status(e.message, true)); else status(applyLightPreset(b.dataset.lp));
    }; });
    if (window.CelerisLightPad && $('#lpad')) {
      pad = window.CelerisLightPad.create($('#lpad'), {
        onInput: (a, e) => { editStart(); ctlSet({k: 'azimuth'}, a); ctlSet({k: 'elevation'}, e); applyEdit(true, false); },
        onChange: (a, e) => panelRun(`lighting azimuth ${a} elevation ${e}`, {quiet: true, from: editFrom})});
    }
    if ($('#pickfocus')) $('#pickfocus').onclick = () => page.arm(page.armed === 'focus' ? null : 'focus');
    $('#lpview').onclick = () => panelRun('lighting azimuth 0 elevation 8', {quiet: true});
  }
  function renderLooks() {
    const E = eff(), m = SC.modeOf(page.spec.render_mode);
    $('#rmode').value = SC.presetKey(page.spec.render_mode) || '';
    $('#rdesc').textContent = m ? (m.description || '') : 'No preset: the viewer\'s own look.';
    let own = 0;
    RG.forEach(([g, list], gi) => {
      let k = 0;
      list.forEach((c, ci) => {
        if (c.w === 'special') return;
        const row = $(`#rctl .rc[data-c="${gi}:${ci}"]`); if (!row) return;
        const el = row.querySelector('input, select'), v = ctlGet(c, E), o = ctlOwn(c);
        if (document.activeElement !== el) {
          if (c.t === 'colornone') { el.checked = !!v; const ci = row.querySelector('input[type=color]'); ci.value = hex6(v, '#202838'); ci.classList.toggle('unset', !v); }
          else if (c.t === 'check') el.checked = !!v; else if (c.t === 'color') el.value = hex6(v, '#000000'); else el.value = String(v);
        }
        row.querySelector('.v').textContent = c.t ? '' : fmt(c, v);
        row.classList.toggle('own', o); if (o) k++;
        row.style.opacity = c.rt && E.graphics.raytrace !== 'progressive' ? 0.55 : '';
        if (c.dep) row.hidden = !c.dep(E.graphics);      // (shown only when it acts: the volumetric media's)
      });
      const sp_ = $(`#rctl [data-own="${gi}"]`); if (sp_) sp_.textContent = k ? `· ${k} own` : '';
      if (list.every(c => c.dep)) $(`#rctl details[data-g="${g}"]`).hidden = list.every(c => !c.dep(E.graphics));   // (a group of such controls: none acts, none shown)
      own += k;
    });
    if (page.spec.depth_fog) own++;                       // (a depth fog of the scene's own: Reset to preset clears it too)
    $('#rown').textContent = own ? `${own} setting${own > 1 ? 's' : ''} of your own over the preset (●).` : '';
    $('#rreset').disabled = !own;
    $('#rsampnote').textContent = E.graphics.raytrace === 'progressive' ? `(the look: ${E.graphics.rtSamples})` : '(path tracing off)';
    if (pad) pad.set(E.graphics.azimuth, E.graphics.elevation);
    $('#vproj').setAttribute('aria-pressed', String(E.graphics.projection === 'orthographic'));
    { const on = E.graphics.raytrace === 'progressive';   // the path-tracing switches (Look's and the view's Trace)
      $('#rtsw').checked = on; $('#vtrace').setAttribute('aria-pressed', String(on));
      const soft = on && S.viewer && S.viewer.raytrace && S.viewer.raytrace.screen === false;   // (a software renderer: exports only)
      $('#rtswnote').textContent = soft ? 'traced on export: no GPU' : on ? `${E.graphics.rtSamples || ''} samples · Path tracing below` : 'off: the interactive renderer'; }
    page.sizeNote();
  }
  const syncGraphics = () => { renderLooks(); page.lightsBox(); page.syncHandles(); };
  // one setting by its key (the view's toolbar): as the panel's control does
  function setGraphic(k, v) {
    const c = RG.flatMap(([, l]) => l).find(x => !x.w && x.k === k) || {k};
    return panelRun(ctlLine(c, v), {quiet: LIVE(c)});
  }
  const current = k => eff().graphics[k];
  const groups = {};
  for (const p of SC.presets()) (groups[p.group] = groups[p.group] || []).push(p);
  $('#rmode').innerHTML = '<option value="">none (the viewer\'s own)</option>' + Object.entries(groups).map(([g, list]) => `<optgroup label="${esc(g)}">${list.map(p => `<option value="${esc(p.name)}" title="${esc(p.description)}">${esc(p.label)}</option>`).join('')}</optgroup>`).join('');
  // a new preset: the scene's own render settings are dropped (the preset is a complete look); the objects keep theirs
  // (the page's background stays when it followed the page: a new scene's)
  function resetLook(sp = page.spec) {
    const m = SC.modeOf(sp.render_mode), keepBg = sp.colors && sp.colors.bg === themeBg() && !(m && m.colors && m.colors.bg);
    for (const k of ['lighting', 'outlines', 'material', 'look', 'fog', 'chain_colors', 'palette', 'depth_fog']) delete sp[k];   // (depth_fog: a preset sets one)
    sp.colors = keepBg ? {bg: themeBg()} : {}; sp.graphics = {}; sp.style = 'default'; sp.raytrace = false;
  }
  // every graphics setting as a new scene has it: its preset (Crisp; placed molecules: Cellular), no
  // lights of the scene's own, no media, no path tracing, the page's background; the objects keep their styles and colours
  function resetAllLook(sp) {
    const placed = (sp.objects || []).some(o => o.placement);
    sp.render_mode = placed ? 'cellular' : 'crisp';
    resetLook(sp);
    delete sp.lights; delete sp.focus_fog; delete sp.depth_fog;      // (the soft focus about a site too)
    sp.colors = placed ? {} : {bg: themeBg()};
  }
  $('#rmode').onchange = e => panelRun(`graphics preset ${e.target.value || 'none'}`);
  $('#rreset').onclick = () => page.command('graphics reset').catch(() => {});
  $('#rresetall').onclick = () => page.command('graphics reset all').catch(() => {});
  // the path tracer's progress in the view: a spinning ring and the seconds so far while it prepares (compiling - the
  // volumetric programs take seconds), traces or exports, and the time left once samples come in
  const rtClock = {}, rtBadge = (phase, n, target) => window.CelerisV3Geom.traceBadge(rtClock, phase, n, target, performance.now());
  S.rtExport = null;                               // the export's progress ({samples, target}: exportPng's onProgress)
  setInterval(() => {
    const v = S.viewer, b = $('#rtbadge');
    let st = null;
    if (page.exporting && S.rtExport && S.rtExport.target) st = rtBadge('export', S.rtExport.samples || 0, S.rtExport.target);
    else if (page.exporting) st = (v && v.graphics.raytrace === 'progressive') || S.rtExport ? rtBadge('export-prep', 0, 1) : null;
    else if (v && v.graphics.raytrace === 'progressive') {
      const r = v.raytrace;
      st = r.preparing ? rtBadge('prep', 0, 1) : r.active ? rtBadge('trace', r.samples, r.target) : {spin: false, text: r.reason || r.screenNote || ''};
    }
    if (!st || !st.text) { b.hidden = true; rtClock.phase = ''; return; }
    b.hidden = false;
    const html = (st.spin ? '<span class="rtspin"></span>' : '') + esc(st.text);
    if (b.innerHTML !== html) b.innerHTML = html;
  }, 250);

  Object.assign(page, {eff, ctlSet, ctlLine, layerRules, editStart, editEnd, panelRun, applyEdit, buildRender,
    renderLooks, syncGraphics, setGraphic, current, resetLook, resetAllLook});
  Object.defineProperties(page, {
    editFrom: {get: () => editFrom, set: v_ => { editFrom = v_; }},
  });
};
