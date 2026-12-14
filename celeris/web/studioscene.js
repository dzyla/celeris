// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A Studio scene drawn in the dashboard's viewer (volume.js + modelview.js): several models joined into one trace on the
// frame's grid (studio.py resolve), each object's style and colours as per-residue representations / colours over
// modelview's ribbon (modelview reps / customColors), one volume (the first visible map, else the models' molecular
// surface coloured by the model), labels, distances and an interface's bonds on the labels layer. Used by the Studio
// page (studio.js) and by the standalone view (view.js) for a spec with `objects`, so cel.render renders saved scenes.
//   s = CelerisStudioScene.create(host, {api(path, body) -> Promise of JSON, url(path) -> URL with the project, onPick(info),
//       onStatus(text)})
//   s.apply(spec) -> Promise of {ok, warnings, resolved}; s.restyle(spec) (no server round trip when the objects, their
//   visibility, surfaces and the interface are unchanged); s.camera(); s.spec(); s.snapshot({scale, background, samples,
//   width, height, onProgress}) -> Promise of a PNG data URL (ray traced when graphics.raytrace is 'progressive', with
//   the labels layer); s.select(text, object) -> Uint8Array per residue; s.residueOf(spec) / s.atomOf(spec); s.focusResidue(r)
//   CelerisStudioScene.CHAIN: the scene's chain colours (the dashboard's accent cyan, amber, the job-kind colours)
(function () {
  'use strict';
  const V = window.CelerisVolume, G = window.CelerisModelGeom;
  const SYM = () => window.CelerisStudioSym || null;           // (studiosym.js: assemblies, symmetry, the unit cell)
  const ATTR = () => window.CelerisStudioAttr || null;         // (studioattr.js: loaded after this file on the Studio page)
  const SCOL = () => window.CelerisStudioColour || null;       // (studiocolour.js: the colour model's schemes, palettes, atoms)
  const CHAIN = ['#3CCFE0', '#F2B33D', '#DE6FB6', '#A2C548', '#4D8FF0', '#9D7FF2', '#2FB8A8', '#EC835A', '#3FB37F', '#EE6267', '#C9D1DB', '#E8D44D'];
  const SS = {0: '#C9D1DB', 1: '#DE6FB6', 2: '#F2B33D'};          // coil, helix, strand
  const CARBON = '#9AA3AF', GREY = '#8A919E', MAP_BASE = '#3CCFE0';
  const BOND = {hbond: '#3CCFE0', salt_bridge: '#F2B33D', disulfide: '#E8D44D', distance: '#FFFFFF'};
  const REP = {cartoon: 0, sticks: 1, ball: 2, spheres: 3, hidden: 4, surface: 4};
  // chain / model colour schemes (spec chain_colors; a preset names its own): studio = the dashboard's; pastel and goodsell
  // (soft, light: flat illustrations and matte figures), muted (Tol's muted scheme), okabe_ito (Okabe & Ito 2008, told
  // apart with colour-vision deficiencies), vivid (saturated, for glossy pictures)
  const SCHEMES = {
    studio: CHAIN,
    pastel: ['#8DB6E0', '#F2B880', '#E79BB0', '#A6D49A', '#C3A8E3', '#F2D57E', '#86CFC4', '#E8A17E', '#B5C5D8', '#D9C38E', '#9FB8F0', '#E5A6C9'],
    goodsell: ['#F49A88', '#8EC0E4', '#F6D27A', '#A3D39C', '#CFA6E0', '#F6B26B', '#8FD3C9', '#E3E09A', '#F0A3B6', '#B3C2F2', '#C6DE96', '#E6B88C'],
    muted: ['#6699CC', '#CC6677', '#DDCC77', '#44AA99', '#AA4499', '#88CCEE', '#999933', '#882255', '#117733', '#332288', '#661100', '#888888'],
    okabe_ito: ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#999999'],
    vivid: ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD', '#17BECF', '#E377C2', '#8C564B', '#BCBD22', '#7F7F7F'],
    // colour-blind safe: Tol's bright set, IBM's design set (both told apart under deuteranopia and protanopia)
    tol_bright: ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB'],
    ibm: ['#648FFF', '#DC267F', '#FFB000', '#785EF0', '#FE6100', '#2A9D8F', '#9A9A9A'],
    // illustrative: soft but clear colours of one family (teal, blue, green, lavender) for protein chains; nucleic-acid
    // chains take NA_SCHEMES' (magenta and purple), so DNA and RNA stand apart from the proteins they bind
    illustrative: ['#8FD3C1', '#9DBCE6', '#B3D9A0', '#A3D3E6', '#BDB4E6', '#93C6D6', '#CFDDA3', '#AFBDEB', '#9FD6B4', '#A9C7E3'],
  };
  // a scheme's own colours for nucleic-acid chains (counted apart from the protein chains)
  const NA_SCHEMES = {illustrative: ['#E3A4C4', '#C6ABE2', '#ECB9CF', '#B7A0DA']};
  // sequential palettes (perceptually uniform, colour-blind safe): the chains (or entities) along the ramp in their order
  const SEQ = {
    viridis: ['#440154', '#482878', '#3E4A89', '#31688E', '#26828E', '#1F9E89', '#35B779', '#6DCD59', '#B4DE2C', '#FDE725'],
    cividis: ['#00224E', '#123570', '#3B496C', '#575D6D', '#707173', '#8A8779', '#A69D75', '#C4B56C', '#E4CF5B', '#FEE838'],
  };
  // a sequential palette's n colours, evenly along it
  const seqOf = name => SEQ[name] || (SCOL() && SCOL().SEQ[name]) || null;    // (studiocolour.js adds magma, plasma)
  function seqColours(name, n) {
    const st = seqOf(name), out = [];
    for (let i = 0; i < n; i++) {
      const t = n > 1 ? i / (n - 1) : 0.5, x = t * (st.length - 1), a = Math.floor(x), b = Math.min(st.length - 1, a + 1), f = x - a;
      const A = G.hex(st[a]), B = G.hex(st[b]);
      out.push('#' + A.map((v, k) => Math.round(v + (B[k] - v) * f).toString(16).padStart(2, '0')).join(''));
    }
    return out;
  }
  // the Studio's presets: each a complete look (every setting the Render tab shows), the scene's own settings over it.
  // A released preset keeps its values (saved scenes name it): a new look is a new name. Tuned on three scenes (a map
  // surface, a model's cartoon with ligand sticks, a map mesh about a model close up) at 100 %:
  //   soft_outline - the interactive renderer with occlusion and outlines (below)
  //   matte - path traced, studio lights, matte, soft shadows and short-range occlusion, pastel chains, white
  //   publication - path traced, overcast light, occlusion and thin dark outlines, muted chains, white (journals' common look)
  //   flat_outline - flat colours and black outlines, no shading (an illustration; the interactive renderer, instant)
  //   satin_grey - path traced, satin under studio lights on a pale grey
  //   dark - path traced, satin with a rim light on near-black, a mild depth cue
  //   glossy - path traced, glossy plastic under studio lights, vivid chains
  //   volumetric - path traced, the sun from behind through a warm haze (light shafts), the map's density as a cloud
  //     (decorative: covers and talks)
  //   manuscript_traced - the viewer's Manuscript look, path traced
  // Renamed presets keep their old names as aliases (PRESET_ALIASES; viewspec.py PRESET_ALIASES): saved scenes, scripts
  // and commands with an old name draw as before
  const RT = (o = {}) => Object.assign({raytrace: 'progressive', rtQuality: 'figure', rtSamples: 128, rtBounces: 2, rtDenoise: 1, rtQmc: true, rtTone: 'filmic'}, o);
  const STUDIO_MODES = {
    // soft_outline (the interactive renderer, instant): soft light from every direction with ambient
    //   occlusion, a gentle key light from the upper right, outlines; the background is the page's (set by the page)
    soft_outline: {label: 'Soft with outlines', description: 'Ambient occlusion, a soft key light and dark outlines on the page\'s background; drawn at once, no path tracing.',
      style: 'studio', light: 'soft', outline: true, colors: {bg: '', base: MAP_BASE}, model: {material: 'soft', look: 'bright'},
      fog: 1, chain_colors: 'studio', background: 'shown',
      graphics: {raytrace: 'off', quality: 'high', ao: 1, radius: 1, shadow: 0, softness: 1, azimuth: 35, elevation: 38, ambient: 1.05, key: 0.55, specular: 0.2,
        outlineWidth: 1.25, outlineSensitivity: 0.012, outlineColor: '#1a1f26', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0, contrast: 1, saturation: 1}},
    matte: {label: 'Matte', description: 'Path traced: matte surfaces, soft shadows and occlusion, pastel chains on white.',
      style: 'sculpture', light: 'soft', outline: false, colors: {bg: '#ffffff', base: '#8EAED6'}, model: {material: 'soft', look: 'bright'},
      fog: 0, chain_colors: 'pastel', background: 'white',
      graphics: RT({quality: 'high', ao: 1, radius: 1, shadow: 0.5, softness: 1.5, azimuth: 30, elevation: 42, ambient: 1.1, key: 0.95, specular: 0,
        outlineWidth: 1, outlineSensitivity: 0.012, outlineColor: '#2a2f36', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.1, contrast: 1.08, saturation: 1.05, fov: 30, projection: 'perspective',
        rtLights: 'studio', rtRoughness: 1, rtReflectivity: 0, rtLightSize: 0.2, rtEnvironment: 0.9, rtAoRadius: 14, rtAoStrength: 0.85})},
    publication: {label: 'Publication: even light, thin outlines', description: 'Path traced: even overcast light, occlusion and thin outlines, muted chains on white.',
      style: 'sculpture', light: 'soft', outline: true, colors: {bg: '#ffffff', base: '#7FA6CF'}, model: {material: 'soft', look: 'bright'},
      fog: 0, chain_colors: 'muted', background: 'white',
      graphics: RT({quality: 'high', ao: 1, radius: 1, shadow: 0, softness: 1, azimuth: 30, elevation: 50, ambient: 1.2, key: 0.7, specular: 0,
        outlineWidth: 1.6, outlineSensitivity: 0.01, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.35, contrast: 1.05, saturation: 1, fov: 30, projection: 'perspective',
        rtLights: 'soft', rtRoughness: 1, rtReflectivity: 0, rtLightSize: 0.25, rtEnvironment: 1.2, rtAoRadius: 10, rtAoStrength: 1})},
    flat_outline: {label: 'Flat colours, black outlines', description: 'Flat colours with black outlines and no shading (an illustration in the manner of D. S. Goodsell); instant.',
      style: 'sculpture', light: 'soft', outline: true, colors: {bg: '#ffffff', base: '#F2B880'}, model: {material: 'flat', look: 'bright'},
      fog: 0, chain_colors: 'goodsell', background: 'white',
      graphics: {raytrace: 'off', quality: 'ultra', ao: 0, radius: 1, shadow: 0, softness: 1, azimuth: 35, elevation: 38, ambient: 1, key: 0, specular: 0,
        outlineWidth: 2.4, outlineSensitivity: 0.012, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0, contrast: 1, saturation: 1, fov: 30, projection: 'perspective',
        rtQuality: 'figure', rtSamples: 128, rtBounces: 2, rtDenoise: 1, rtLights: 'studio', rtTone: 'filmic', rtRoughness: 1, rtReflectivity: 0,
        rtLightSize: 0.12, rtEnvironment: 1, rtAoRadius: 0, rtAoStrength: 1, rtQmc: true}},
    satin_grey: {label: 'Satin on grey', description: 'Path traced: satin surfaces under large studio lights on a pale grey.',
      style: 'studio', light: 'full', outline: false, colors: {bg: '#e4e7eb', base: '#A9C0DD'}, model: {material: 'soft', look: 'bright'},
      fog: 0, chain_colors: 'pastel', background: 'shown',
      graphics: RT({quality: 'high', ao: 1, radius: 1, shadow: 0.6, softness: 2, azimuth: 40, elevation: 40, ambient: 1, key: 1, specular: 0.3,
        outlineWidth: 1, outlineSensitivity: 0.012, outlineColor: '#2a2f36', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.05, contrast: 1.05, saturation: 1.05, fov: 30, projection: 'perspective',
        rtLights: 'studio', rtRoughness: 0.5, rtReflectivity: 0.04, rtLightSize: 0.35, rtEnvironment: 1, rtAoRadius: 16, rtAoStrength: 0.8})},
    dark: {label: 'Dark background', description: 'Path traced: satin surfaces, a rim light and a mild depth cue on near-black.',
      style: 'cinematic', light: 'full', outline: false, colors: {bg: '#0d1117', base: '#79C8DA'}, model: {material: 'soft', look: 'bright'},
      fog: 0.35, chain_colors: 'studio', background: 'shown',
      graphics: RT({quality: 'high', ao: 1, radius: 1, shadow: 0.7, softness: 1.2, azimuth: 35, elevation: 38, ambient: 0.9, key: 1.1, specular: 0.4,
        outlineWidth: 1, outlineSensitivity: 0.012, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.3, contrast: 1.08, saturation: 1.05, fov: 30, projection: 'perspective',
        rtLights: 'studio', rtRoughness: 0.45, rtReflectivity: 0.05, rtLightSize: 0.15, rtEnvironment: 0.7, rtAoRadius: 16, rtAoStrength: 0.9})},
    glossy: {label: 'Glossy', description: 'Path traced: glossy plastic with sharp highlights, vivid chains on white.',
      style: 'studio', light: 'full', outline: false, colors: {bg: '#ffffff', base: '#4E8FD0'}, model: {material: 'full', look: 'bright'},
      fog: 0, chain_colors: 'vivid', background: 'white',
      graphics: RT({quality: 'high', ao: 1, radius: 1, shadow: 0.7, softness: 1, azimuth: 35, elevation: 45, ambient: 1, key: 1.1, specular: 1.2,
        outlineWidth: 1, outlineSensitivity: 0.012, outlineColor: '#2a2f36', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.4, contrast: 1.08, saturation: 1.05, fov: 30, projection: 'perspective',
        rtLights: 'studio', rtRoughness: 0.22, rtReflectivity: 0.1, rtLightSize: 0.1, rtEnvironment: 1, rtAoRadius: 16, rtAoStrength: 0.8})},
    // crisp (new scenes start in it): the interactive renderer at its best - occlusion
    // from 64 directions (1.2), a lighter shadowed key light (0.45), a mild highlight, thin outlines in each surface's own
    // darker colour (tint 0.7) at real silhouettes, pastel chains; path traced (Render tab) with the studio rig, satin and
    // short-range occlusion. Chosen from a survey of five scenes (β-galactosidase map + model, a membrane protein, a
    // protease with its ligand, a nucleosome, a map alone) against the studio chain colours, Tol muted and Okabe-Ito: the
    // closest instant look to the path-traced Matte preset, at the same cost (GPU still frame within 1 %)
    crisp: {label: 'Crisp (default)', description: 'Pastel chains, occlusion from all around, a soft shadowed key light and thin outlines in each surface\'s own darker colour, on white; instant (path tracing optional).',
      style: 'studio', light: 'full', outline: true, colors: {bg: '#ffffff', base: '#8FB3DA'}, model: {material: 'full', look: 'bright'},
      fog: 0.6, chain_colors: 'pastel', background: 'white',
      graphics: {raytrace: 'off', quality: 'ultra', ao: 1.2, radius: 1, shadow: 0.45, softness: 1, azimuth: 35, elevation: 42, ambient: 1, key: 1, specular: 0.25,
        outlineWidth: 1, outlineSensitivity: 0.02, outlineTint: 0.7, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, focusA: 0, focusRangeA: 10, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.3, contrast: 1.06, saturation: 0.92, fov: 30, projection: 'perspective',
        rtQuality: 'figure', rtSamples: 128, rtBounces: 2, rtDenoise: 1, rtLights: 'studio', rtTone: 'filmic', rtRoughness: 0.55, rtReflectivity: 0.03,
        rtLightSize: 0.15, rtEnvironment: 1, rtAoRadius: 16, rtAoStrength: 0.9, rtQmc: true}},
    // illustrative (tuned on 1BRS, 3AVE and a protein - DNA complex against an illustration): matte, rounded
    // forms - the model's occlusion from 64 directions at full strength (soft contact shading), a key light from the upper
    // left without cast shadows (the shadow map's hard edges showed on pale colours), enough ambient that nothing goes
    // black; thicker oval ribbons (they turn in the light, not flat bands); the illustrative pastel chains, nucleic acids
    // rose and lilac with their bases as one rung each (a ladder), glycans as SNFG symbols, sticks 1.6 x thicker; thin
    // outlines in each object's own darker tone (they kept overlapping chains apart: tried with and without); a light
    // depth fog (the back third, at most 35 %) into a near-white gradient; the interactive renderer
    illustrative: {label: 'Illustrative', description: 'Pastel colours per chain (nucleic acids rose and lilac, bases as a ladder), matte rounded forms with soft contact shading and thin outlines in their own tone, a light touch of depth fog into a near-white gradient; instant.',
      style: 'studio', light: 'full', outline: true, colors: {bg: '#f7f8fa', base: '#8FD3C1'},
      model: {material: 'soft', look: 'bright', atoms: 'residue', naBases: 'ladder', stickScale: 1.6},
      cartoon: {width: 2.7, thickness: 0.95, coil: 0.75, nucleic: 2.0, tube: 4.4, xsection: 'oval'},
      glycans: 'snfg',
      fog: 0, chain_colors: 'illustrative', background: 'shown',
      depth_fog: {unit: 'fraction', start: 0.3, end: 1.0, density: 0.35, falloff: 'smooth'},
      graphics: {raytrace: 'off', quality: 'ultra', ao: 1.7, radius: 1.4, shadow: 0, softness: 2, azimuth: -45, elevation: 50, ambient: 1.05, key: 0.9, specular: 0.12,
        outlineWidth: 0.8, outlineSensitivity: 0.02, outlineTint: 1, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, focusA: 0, focusRangeA: 10, blur: 0,
        fog: 0, fogStart: -0.5, exposure: 0.3, contrast: 1.03, saturation: 1.05, fov: 30, projection: 'perspective', bgGradient: '#e6e9ee',
        rtQuality: 'figure', rtSamples: 128, rtBounces: 2, rtDenoise: 1, rtLights: 'soft', rtTone: 'filmic', rtRoughness: 0.85, rtReflectivity: 0,
        rtLightSize: 0.2, rtEnvironment: 1, rtAoRadius: 16, rtAoStrength: 0.85, rtQmc: true}},
    // volumetric (decorative - covers, talks; not data figures): backlit - a narrow sun just
    // behind the particle (~10 degrees off the view axis: its forward-scattered glow sits behind the particle, whose
    // shadow cuts dark lanes through it; at 20 - 40 degrees the glow fell at the frame's edge, away from the lanes, and the
    // shafts were faint) through a warm haze scattering forward, the map's weaker density as a cloud with silver edges (a
    // model-only scene: the haze alone), a dark gradient behind; 256 samples (the media converge slower)
    volumetric: {label: 'Backlit haze and cloud (decorative)', description: 'Path traced, backlit: a narrow sun just behind the scene shining through a warm haze (light shafts where the scene shadows it) and the map\'s weaker density as a cloud about its surface, on a dark gradient. For covers and talks, not data figures.',
      style: 'cinematic', light: 'full', outline: false, colors: {bg: '#101318', base: '#9DBBE0'}, model: {material: 'soft', look: 'bright'},
      fog: 0, chain_colors: 'studio', background: 'shown',
      graphics: RT({quality: 'high', ao: 1, radius: 1, shadow: 0.7, softness: 1.2, azimuth: 175, elevation: 8, ambient: 1, key: 1.1, specular: 0.3,
        outlineWidth: 1, outlineSensitivity: 0.012, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.3, contrast: 1.05, saturation: 1.05, fov: 30, projection: 'perspective', rtQuality: 'custom', rtSamples: 256,
        rtLights: 'sun', rtRoughness: 0.6, rtReflectivity: 0.03, rtLightSize: 0.015, rtEnvironment: 1.5, rtAoRadius: 16, rtAoStrength: 0.9,
        bgGradient: '#1e242d',
        rtCloud: 'surface', rtCloudDensity: 0.5, rtCloudLo: 0.3, rtCloudHi: 0.95, rtCloudG: 0.5,
        rtHaze: 'on', rtHazeDensity: 0.6, rtHazeColor: '#fff0dc', rtHazeG: 0.8})},
    // cellular (a slab through a cellular tomogram as an illustration): placed molecules
    // (a placement) in flat colours per type, soft occlusion from the molecules around them (path traced, a reach of
    // about half a ribosome), a soft key light from the upper left without hard shadows, thin outlines in each molecule's
    // own darker colour, on white; membranes in the palette's cream (studioplace.js MEMBRANE). 128 samples (a figure's export: 256)
    cellular: {label: 'Cellular (illustration)', description: 'Placed molecules as a cellular landscape: a flat colour per type, soft occlusion and a soft key light, thin outlines in each molecule\'s own darker colour, membranes in cream, on white; path traced.',
      style: 'studio', light: 'soft', outline: true, colors: {bg: '#ffffff', base: '#8E6BBF'}, model: {material: 'soft', look: 'bright'},
      fog: 0, chain_colors: 'illustrative', background: 'white',
      graphics: RT({quality: 'high', ao: 1.2, radius: 1, shadow: 0, softness: 2, azimuth: -40, elevation: 55, ambient: 1.05, key: 0.85, specular: 0.04,
        outlineWidth: 1, outlineSensitivity: 0.02, outlineTint: 1, outlineColor: '#000000', dof: 0, focus: 0, focusRange: 0.2, blur: 0, fog: 0, fogStart: -0.5,
        exposure: 0.3, contrast: 1.04, saturation: 1.05, fov: 20, projection: 'perspective', rtQuality: 'figure', rtSamples: 128,
        rtLights: 'soft', rtRoughness: 0.9, rtReflectivity: 0, rtLightSize: 0.3, rtEnvironment: 1.1, rtAoRadius: 120, rtAoStrength: 0.9})},
    manuscript_traced: {label: 'Manuscript, path traced', description: 'The viewer\'s Manuscript look (soft shading, restrained outlines), path traced at 128 samples on white.',
      base: 'manuscript', graphics: {raytrace: 'progressive', rtSamples: 128}, background: 'white'},
  };
  // the presets' old names (viewspec.py PRESET_ALIASES)
  const PRESET_ALIASES = Object.freeze({studio: 'soft_outline', cartoon: 'flat_outline', soft_studio: 'satin_grey', figure: 'manuscript_traced'});
  const presetKey = name => (name && Object.hasOwn(PRESET_ALIASES, name) ? PRESET_ALIASES[name] : name);
  // the viewer's looks not listed among the Studio's presets (the same look as a Studio preset: crisp; still a name)
  const VIEWER_HIDDEN = new Set(['crisp']);
  // colour ramps of the schemes with a range: [colour at the low end, middle, high end]; units and default ranges
  const RAMPS = {
    b: {title: 'B-factor', unit: 'Å²', stops: ['#4D8FF0', '#F4F6F8', '#EE6267']},
    q: {title: 'Q-score', unit: '', stops: ['#EE6267', '#F4F6F8', '#4D8FF0'], range: [0.1, 0.8]},
    cc: {title: 'CC', unit: '', stops: ['#EE6267', '#F4F6F8', '#4D8FF0'], range: [0.2, 0.9]},
    hydrophobicity: {title: 'Hydrophobicity (Kyte-Doolittle)', unit: '', stops: ['#1F8F94', '#F4F6F8', '#C98A1B'], range: [-4.5, 4.5]},
    coulombic: {title: 'Coulombic potential', unit: 'kT/e', stops: ['#D62728', '#F7F7F7', '#1F5FD6'], range: [-10, 10]},
    conservation: {title: 'Conservation', unit: '', stops: ['#F4F6F8', '#C7A3E8', '#6A2C9E'], range: [0, 1]}};
  // N -> C terminus: blue at the first residue, red at the last, per chain or over the whole model
  const RAINBOW = ['#2C5BD8', '#1FA3C4', '#3CB371', '#E3C93B', '#EE8A2E', '#D63A2F'];
  const hex = h => G.hex(h);
  function rainbowColour(t) {
    t = Math.max(0, Math.min(1, isFinite(t) ? t : 0)) * (RAINBOW.length - 1);
    const k = Math.min(RAINBOW.length - 2, Math.floor(t)), u = t - k, a = hex(RAINBOW[k]), b = hex(RAINBOW[k + 1]);
    return a.map((x, i) => Math.round(x + (b[i] - x) * u));
  }
  function rampColour(stops, t) {
    t = Math.max(0, Math.min(1, isFinite(t) ? t : 0.5));
    const k = t < 0.5 ? 0 : 1, u = t < 0.5 ? t * 2 : (t - 0.5) * 2, a = hex(stops[k]), b = hex(stops[k + 1]);
    return a.map((x, i) => Math.round(x + (b[i] - x) * u));
  }
  // the colour key: one bar per scheme with a range, its title, ends and unit; drawn at the picture's own resolution
  function drawLegend(g, W, H, items, place = 'bottom-right', scale = 1, dark = true) {
    if (!items || !items.length || !place) return;
    const s = scale, pad = 12 * s, bw = 150 * s, bh = 10 * s, rowH = 46 * s, font = `${12 * s}px "Atkinson Hyperlegible Next", system-ui, sans-serif`;
    // an item's height: a ramp's row, or the SNFG symbols' title and their rows (two to a row)
    const hOf = it => it.kind === 'snfg' || it.kind === 'swatches' ? 22 * s + Math.ceil(it.entries.length / (it.kind === 'swatches' ? 1 : 2)) * 18 * s : rowH;
    const tops = []; let acc = 0; for (const it of items) { tops.push(acc); acc += hOf(it); }
    const boxW = bw + 2 * pad, boxH = acc + pad;
    const x0 = place.endsWith('left') ? 12 * s : W - boxW - 12 * s, y0 = place.startsWith('top') ? 12 * s : H - boxH - 12 * s;
    g.save();
    g.fillStyle = dark ? 'rgba(14,16,20,0.72)' : 'rgba(255,255,255,0.82)';
    g.strokeStyle = dark ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.12)'; g.lineWidth = s;
    if (g.roundRect) { g.beginPath(); g.roundRect(x0, y0, boxW, boxH, 8 * s); g.fill(); g.stroke(); } else { g.fillRect(x0, y0, boxW, boxH); }
    g.font = font; g.textBaseline = 'alphabetic';
    items.forEach((it, k) => {
      const y = y0 + pad + tops[k], ink = dark ? '#ECEEF1' : '#161A20', ink2 = dark ? '#A3A9B5' : '#4A5260';
      g.fillStyle = ink; g.textAlign = 'left';
      g.fillText(it.title + (it.unit ? ` (${it.unit})` : ''), x0 + pad, y + 12 * s, bw);
      if (it.kind === 'swatches') {                 // (bins / categories: studioattr.js legendItem)
        it.entries.forEach((e, i) => {
          const cy = y + 26 * s + i * 18 * s;
          g.fillStyle = e.color; g.fillRect(x0 + pad, cy - 6 * s, 12 * s, 12 * s);
          g.strokeStyle = dark ? 'rgba(255,255,255,0.25)' : 'rgba(0,0,0,0.25)'; g.strokeRect(x0 + pad, cy - 6 * s, 12 * s, 12 * s);
          g.fillStyle = ink2; g.textAlign = 'left'; g.fillText(e.label, x0 + pad + 18 * s, cy + 4 * s, bw - 18 * s);
        });
        return;
      }
      if (it.kind === 'snfg') {
        it.entries.forEach((e, i) => {
          const cx = x0 + pad + (i % 2) * (bw / 2) + 7 * s, cy = y + 26 * s + Math.floor(i / 2) * 18 * s;
          snfgGlyph(g, e, cx, cy, 6.5 * s, dark);
          g.fillStyle = ink2; g.textAlign = 'left'; g.fillText(e.name, cx + 11 * s, cy + 4 * s, bw / 2 - 20 * s);
        });
        return;
      }
      const CSk = window.CelerisColourScale;
      if (CSk) {                                    // (as the exports draw it: the renderer's colours, the same values)
        const sc = CSk.item(it), f = CSk.sampler(sc), n = Math.max(1, Math.round(bw));
        for (let i = 0; i < n; i++) { const c = f((i + 0.5) / n); g.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; g.fillRect(x0 + pad + i * bw / n, y + 18 * s, bw / n + 0.5, bh); }
        g.strokeStyle = dark ? 'rgba(255,255,255,0.25)' : 'rgba(0,0,0,0.25)'; g.strokeRect(x0 + pad, y + 18 * s, bw, bh);
        g.fillStyle = ink2;
        for (const l of CSk.labels(sc, bw, t => g.measureText(t).width)) { g.textAlign = l.anchor; g.fillText(l.text, x0 + pad + l.x, y + 18 * s + bh + 12 * s); }
        return;
      }
      const grad = g.createLinearGradient(x0 + pad, 0, x0 + pad + bw, 0);
      it.stops.forEach((c, i) => grad.addColorStop(i / (it.stops.length - 1), c));
      g.fillStyle = grad; g.fillRect(x0 + pad, y + 18 * s, bw, bh);
      g.strokeStyle = dark ? 'rgba(255,255,255,0.25)' : 'rgba(0,0,0,0.25)'; g.strokeRect(x0 + pad, y + 18 * s, bw, bh);
      g.fillStyle = ink2;
      const f = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2).replace(/\.?0+$/, '') || '0';
      g.fillText(it.ends ? it.ends[0] : f(it.range[0]), x0 + pad, y + 18 * s + bh + 12 * s);
      g.textAlign = 'right'; g.fillText(it.ends ? it.ends[1] : f(it.range[1]), x0 + pad + bw, y + 18 * s + bh + 12 * s);
      if (!it.ends && it.range[0] < 0 && it.range[1] > 0) { g.textAlign = 'center'; g.fillText('0', x0 + pad + bw * (-it.range[0]) / (it.range[1] - it.range[0]), y + 18 * s + bh + 12 * s); }
    });
    g.restore();
  }
  // an SNFG symbol in 2D (the key): the class's shape in its colour, a divided one half white, a thin outline
  function snfgGlyph(g, e, x, y, r, dark) {
    const path = () => {
      g.beginPath();
      const poly = P => { P.forEach(([a, b], i) => (i ? g.lineTo(x + a * r, y + b * r) : g.moveTo(x + a * r, y + b * r))); g.closePath(); };
      if (e.shape === 'sphere') g.arc(x, y, r, 0, 2 * Math.PI);
      else if (e.shape === 'cube') poly([[-0.85, -0.85], [0.85, -0.85], [0.85, 0.85], [-0.85, 0.85]]);
      else if (e.shape === 'diamond') poly([[0, -1.05], [1.05, 0], [0, 1.05], [-1.05, 0]]);
      else if (e.shape === 'flatdiamond') poly([[0, -0.6], [1.15, 0], [0, 0.6], [-1.15, 0]]);
      else if (e.shape === 'cone') poly([[0, -1], [1, 0.8], [-1, 0.8]]);
      else if (e.shape === 'flatbox') poly([[-1.1, -0.5], [1.1, -0.5], [1.1, 0.5], [-1.1, 0.5]]);
      else if (e.shape === 'star') poly(Array.from({length: 10}, (_, i) => { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? 0.45 : 1.1; return [q * Math.cos(a), q * Math.sin(a)]; }));
      else { const m = e.shape === 'pentagon' ? 5 : 6; poly(Array.from({length: m}, (_, i) => { const a = -Math.PI / 2 + i * 2 * Math.PI / m; return [Math.cos(a), Math.sin(a)]; })); }
    };
    g.save(); path(); g.fillStyle = e.half ? '#FFFFFF' : e.color; g.fill();
    if (e.half) {                                    // the coloured half: the crossed square's, the diamond's top, the triangle's left
      g.save(); path(); g.clip(); g.beginPath();
      if (e.shape === 'cube') { g.moveTo(x - r, y - r); g.lineTo(x + r, y + r); g.lineTo(x - r, y + r); }
      else if (e.shape === 'diamond') g.rect(x - 2 * r, y - 2 * r, 4 * r, 2 * r);
      else g.rect(x - 2 * r, y - 2 * r, 2 * r, 4 * r);
      g.closePath(); g.fillStyle = e.color; g.fill(); g.restore();
    }
    path(); g.lineWidth = Math.max(1, r / 6); g.strokeStyle = dark ? 'rgba(255,255,255,0.7)' : 'rgba(0,0,0,0.75)'; g.stroke(); g.restore();
  }
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  // the largest f(x) of a list by a loop (Math.max(...list) runs out of arguments past ~100k: a large trace's residues)
  // a short hash of a JSON value (FNV-1a over its text): the resolve key of an attribute file's rows, memoised per array
  const ROWS_HASH = new WeakMap();
  const rowsHash = rows => {
    if (!rows || typeof rows !== 'object') return String(rows);
    if (ROWS_HASH.has(rows)) return ROWS_HASH.get(rows);
    const t = JSON.stringify(rows); let h = 0x811c9dc5;
    for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 0x01000193); }
    const out = (h >>> 0).toString(36) + ':' + t.length; ROWS_HASH.set(rows, out); return out;
  };
  const maxOf = (list, f = x => x) => { let m = -Infinity; for (const x of list) { const v = f(x); if (v > m) m = v; } return m; };
  // a spec's clip as its front / back planes (A from the centre of rotation along the view, negative toward the viewer;
  // null: that plane off) - planes as they are, a slab (viewspec clip_of: any version) as its two; null: none (off, a
  // section). Every reader of the planes - the model view, the Graphics panel, the commands - goes through this one rule
  function planesOf(c) {
    if (!c || typeof c !== 'object') return null;
    const on = v => v !== null && v !== undefined && v !== '' && isFinite(+v);
    if (c.mode === 'planes' || (!c.mode && (on(c.front_a) || on(c.back_a)))) {
      const f = on(c.front_a) ? +c.front_a : null, b = on(c.back_a) ? +c.back_a : null;
      return f === null && b === null ? null : {front: f, back: b};
    }
    if (c.mode === 'slab' || (!c.mode && c.thick_a != null)) {
      const d = +c.depth_a || 0, t = +c.thick_a || 20;
      return {front: -d - t / 2, back: -d + t / 2};
    }
    return null;
  }
  const frames = n => new Promise(r => { const f = k => k <= 0 ? r() : requestAnimationFrame(() => f(k - 1)); f(n); });

  function modeOf(name) {
    if (!name) return null;
    name = presetKey(name);
    const s = Object.hasOwn(STUDIO_MODES, name) ? STUDIO_MODES[name] : null;
    if (s && !s.base) {
      const p = JSON.parse(JSON.stringify(s));
      p.graphics = V.graphicsSettings(s.graphics);
      return p;
    }
    if (!s && !Object.hasOwn(V.RENDER_MODES || {}, name)) return null;
    const p = V.renderMode(s ? s.base : name);
    if (s) { p.graphics = V.graphicsSettings(s.graphics, p.graphics); p.background = s.background; p.label = s.label; p.description = s.description; }
    return p;
  }
  // {name, label, description, group}: the Studio's presets first (drawn at once, then path traced), then the viewer's
  // looks; all: also the hidden viewer looks (names a command takes)
  function presets(all = false) {
    const traced = v => (v.graphics || {}).raytrace === 'progressive';
    const own = Object.entries(STUDIO_MODES).map(([k, v]) => ({name: k, label: v.label, description: v.description, group: traced(v) ? 'Path traced' : 'Drawn at once'}));
    return [...own.filter(p => p.group === 'Drawn at once'), ...own.filter(p => p.group === 'Path traced'),
            ...Object.entries(V.RENDER_MODES || {}).filter(([k]) => all || (!VIEWER_HIDDEN.has(k) && !Object.hasOwn(STUDIO_MODES, k)))
              .map(([k, v]) => ({name: k, label: v.label || k, description: v.description || '', group: 'Dashboard viewer looks'}))];
  }
  // a spec's raytrace (viewspec raytrace_of: setGraphics keys, or false) as a graphics patch
  const rtPatch = rt => rt && typeof rt === 'object' ? rt : {};
  // everything the scene is drawn with: the preset's values with the spec's own over them (the Render tab shows these)
  function effective(sp, frameObject = null) {
    sp = sp || {};
    const m = modeOf(sp.render_mode), S = V.STYLES;
    let style = sp.style && sp.style !== 'default' ? sp.style : (m && m.style) || 'default';
    if (!S[style]) style = 'default';
    const pal = sp.palette ? V.PALETTES.find(p => p.name === sp.palette) : null, mc = (m && m.colors) || {}, own = sp.colors || {};
    // in layers: the preset's, the scene's graphics over it, the spec's raytrace over those (a quality chosen in a layer
    // brings its samples / bounces / denoiser over the layers under it; graphicsSettings(patch, previous))
    let g = V.graphicsSettings({}, Object.assign({raytrace: 'off'}, m ? m.graphics : {}));
    g = V.graphicsSettings(sp.graphics || {}, g);
    g = V.graphicsSettings(rtPatch(sp.raytrace), g);
    const fo = frameObject || {};
    return {
      preset: m ? presetKey(sp.render_mode) : null, style,
      lighting: sp.lighting || (m && m.light) || S[style].light,
      outlines: sp.outlines != null ? !!sp.outlines : m ? !!m.outline : !!S[style].outline,
      material: sp.material || (m && m.model && m.model.material) || 'soft',
      look: sp.look || (m && m.model && m.model.look) || 'bright',
      // (atoms, naBases, stickScale and the preset's glycans are a preset's own, not scene keys: a look's parts that a
      // scene changes by choosing another preset; the scene's own styles, layers and cartoon go over them)
      atoms: (m && m.model && m.model.atoms) || 'element',     // (a preset's: 'residue' - atoms in their residue's colour)
      naBases: (m && m.model && m.model.naBases) || 'sticks',   // (a preset's: 'ladder' - one rung per nucleotide)
      // the nucleotides' style (spec nucleotide_style; viewspec NUC_STYLES): slab, or a preset's ladder; classic - a scene
      // saved before version 9 - the look it was drawn with (naBases: sticks, the Illustrative preset's rungs)
      nucleotides: sp.nucleotide_style || (m && m.model && m.model.naBases === 'ladder' ? 'ladder' : 'slab'),
      stickScale: (m && m.model && m.model.stickScale) || 1,    // (a preset's: sticks this much thicker)
      fog: sp.fog != null ? sp.fog : m && m.fog != null ? m.fog : 1,
      chain_colors: sp.chain_colors || (m && m.chain_colors) || 'studio',
      bg: own.bg || (pal ? pal.bg : '') || mc.bg || S[style].bg,
      base: fo.color || own.base || (pal ? pal.base : '') || mc.base || MAP_BASE,
      background: (sp.export && sp.export.background) || (sp.background && sp.background !== 'shown' ? sp.background : (m && m.background) || 'shown'),
      graphics: g,
    };
  }
  const scheme = name => SCHEMES[name] || (SCOL() && SCOL().PALETTES[name]) || CHAIN;   // (studiocolour.js: Tol light / vibrant, named - or classic -, primary, greys, cellular)
  // a spec's nucleotide style onto modelview's (modelgeom NA_STYLE names): slab with shape ring - rings; classic - the look
  // of before version 9 (sticks, or the Illustrative preset's rungs from P to N1 / N3)
  const naView = (style, shape, E) => (style === 'classic' ? (E.naBases === 'ladder' ? 'rungs' : 'sticks') : style === 'slab' && shape === 'ring' ? 'rings' : style);
  // a PNG data URL with its print resolution: every pHYs chunk dropped, one (pixels per metre) put after IHDR
  // (render.py png_dpi writes the same)
  const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
  const crc32 = b => { let c = 0xFFFFFFFF; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; };
  function pngDpi(url, dpi) {
    const head = 'data:image/png;base64,';
    if (!dpi || !String(url).startsWith(head)) return url;
    const bin = atob(url.slice(head.length)), raw = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i);
    const ppm = Math.round(dpi / 0.0254), ch = new Uint8Array(21), dv = new DataView(ch.buffer);
    dv.setUint32(0, 9); ch.set([112, 72, 89, 115], 4); dv.setUint32(8, ppm); dv.setUint32(12, ppm); ch[16] = 1;
    dv.setUint32(17, crc32(ch.subarray(4, 17)));
    const rd = new DataView(raw.buffer), parts = [raw.subarray(0, 8)];
    for (let i = 8; i + 12 <= raw.length;) {
      const n = rd.getUint32(i), end = i + 12 + n, typ = String.fromCharCode(...raw.subarray(i + 4, i + 8));
      if (typ !== 'pHYs') parts.push(raw.subarray(i, end));
      if (typ === 'IHDR') parts.push(ch);
      i = end;
    }
    const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
    let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    let t = ''; for (let i = 0; i < out.length; i += 32768) t += String.fromCharCode.apply(null, out.subarray(i, i + 32768));
    return head + btoa(t);
  }

  // a PNG data URL with a tEXt chunk (key, Latin-1 text) after its IHDR: the picture's own record (Studio: the maps
  // shown with a display-only filter say so in the file)
  function pngText(url, key, text) {
    const head = 'data:image/png;base64,';
    if (!String(url).startsWith(head) || !text) return url;
    const bin = atob(url.slice(head.length)), raw = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i);
    const body = String(key).slice(0, 79) + '\0' + String(text).replace(/[^\x20-\x7e\xa0-\xff\n]/g, '?').slice(0, 2000);
    const ch = new Uint8Array(12 + body.length), dv = new DataView(ch.buffer);
    dv.setUint32(0, body.length); ch.set([116, 69, 88, 116], 4);
    for (let i = 0; i < body.length; i++) ch[8 + i] = body.charCodeAt(i);
    dv.setUint32(8 + body.length, crc32(ch.subarray(4, 8 + body.length)));
    const rd = new DataView(raw.buffer), parts = [raw.subarray(0, 8)];
    for (let i = 8; i + 12 <= raw.length;) {
      const n = rd.getUint32(i), end = i + 12 + n, typ = String.fromCharCode(...raw.subarray(i + 4, i + 8));
      parts.push(raw.subarray(i, end));
      if (typ === 'IHDR') parts.push(ch);
      i = end;
    }
    const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
    let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    let t = ''; for (let i = 0; i < out.length; i += 32768) t += String.fromCharCode.apply(null, out.subarray(i, i + 32768));
    return head + btoa(t);
  }
  // the maps a scene shows through a display-only filter (sharpen / lowpass): what an export's record says
  function displayFilters(sp) {
    return (sp && sp.objects || []).map((o, k) => [o, k]).filter(([o]) => o.type === 'map' && o.visible !== false && (o.sharpen || o.lowpass || o.blur))
      .map(([o, k]) => Object.assign({object: k + 1, name: o.name || (o.source && (o.source.path || o.source.job || o.source.emdb)) || '', bfactor: o.sharpen || 0, lowpass_a: o.lowpass || 0},
        o.blur ? {blur_a: o.blur} : {}));
  }
  const filterText = F => F.map(f => `map #${f.object}${f.name ? ' (' + String(f.name).split('/').pop() + ')' : ''} shown ${[f.bfactor ? `with B ${f.bfactor} A^2` : '', f.blur_a ? `blurred by a ${f.blur_a} A Gaussian` : '', f.lowpass_a ? `low-passed at ${f.lowpass_a} A` : ''].filter(Boolean).join(' and ')}`).join('; ')
    + ' - for display only; the map files are unchanged.';

  // a map's 8-bit values counted (256 bins), kept per array: the map panel asks at every draw of the scene, and a scan of
  // the 256^3 map took ~45 ms (two per panel: ~90 ms of every change while a map was in the scene). A sampled fingerprint
  // catches an array changed in place (volume.js mixFrames: a series' frames); a new array is a new key. Read-only.
  const HISTS = new WeakMap();
  function printOf(d) {
    const n = d.length, s = Math.max(1, Math.floor(n / 4096)); let f = n | 0;
    for (let i = 0; i < n; i += s) f = (Math.imul(f, 31) + d[i]) | 0;
    return f;
  }
  function histOf(d) {
    const fp = printOf(d), c = HISTS.get(d);
    if (c && c.fp === fp) return c.h;
    const h = new Float64Array(256); for (let i = 0; i < d.length; i++) h[d[i]]++;
    HISTS.set(d, {fp, h});
    return h;
  }
  // a level of the spec ('default' | number | {sigma}) -> map units
  function rmsOf(d, lo, hi) {
    const h = histOf(d);
    let n = 0, m = 0, v = 0;
    for (let k = 0; k < 256; k++) { n += h[k]; m += h[k] * k; }
    m /= Math.max(n, 1);
    for (let k = 0; k < 256; k++) v += h[k] * (k - m) * (k - m);
    return Math.sqrt(v / Math.max(n, 1)) / 255 * (hi - lo);
  }

  // residues with an atom within d A of an atom of the residues in `mask`. The atoms outside the mask's box (grown by d)
  // are passed over before any cell is looked up, and cells are numbered in that box (a ligand's site in 6CVM, 33k
  // atoms: ~100 ms with a string key per atom and neighbour cell, a few ms this way)
  function within(T, mask, d) {
    const R = T.residues, n = R.key.length, out = new Uint8Array(n), X = T.xyz, ap = T.apix || 1, dv = d / ap, cell = Math.max(dv, 1e-3);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], M = [];
    for (let i = 0; i < T.n_atoms; i++) if (mask[T.res[i]]) {
      M.push(i);
      for (let a = 0; a < 3; a++) { const v = X[3 * i + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
    }
    if (!M.length) return out;
    for (let a = 0; a < 3; a++) { lo[a] -= dv; hi[a] += dv; }
    const nx = Math.floor((hi[0] - lo[0]) / cell) + 1, ny = Math.floor((hi[1] - lo[1]) / cell) + 1, nz = Math.floor((hi[2] - lo[2]) / cell) + 1;
    const cx = v => Math.floor((v - lo[0]) / cell), cy = v => Math.floor((v - lo[1]) / cell), cz = v => Math.floor((v - lo[2]) / cell);
    const grid = new Map(), key = (x, y, z) => (x * ny + y) * nz + z;
    for (const i of M) {
      const c = key(cx(X[3 * i]), cy(X[3 * i + 1]), cz(X[3 * i + 2]));
      const L = grid.get(c); if (L) L.push(i); else grid.set(c, [i]);
    }
    const d2 = dv * dv;
    for (let i = 0; i < T.n_atoms; i++) {
      const r = T.res[i]; if (out[r]) continue;
      const x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
      if (x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
      const gx = cx(x), gy = cy(y), gz = cz(z);
      search: for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
        const u = gx + a, v = gy + b, w = gz + c;
        if (u < 0 || v < 0 || w < 0 || u >= nx || v >= ny || w >= nz) continue;
        const L = grid.get(key(u, v, w)); if (!L) continue;
        for (const j of L) { const dx = x - X[3 * j], dy = y - X[3 * j + 1], dz = z - X[3 * j + 2]; if (dx * dx + dy * dy + dz * dz <= d2) { out[r] = 1; break search; } }
      }
    }
    return out;
  }
  // a map zone's revision (modelview zone rev): it moves only when the zone's residues, its trace or a morph's frame
  // changed, so a restyle for a label or a map level keeps the zone's texture (a new revision is atom and voxel work
  // and an upload); prev = the last {rev, sig, T} or null
  function zoneStep(prev, list, kind, T, moving) {
    let h = 2166136261;
    for (let i = 0; i < list.length; i++) if (list[i]) h = Math.imul(h ^ i, 16777619);
    const sig = `${kind}|${list.length}|${h >>> 0}`, rev = prev ? prev.rev : 0;
    return prev && prev.T === T && prev.sig === sig && !moving ? prev : {rev: rev + 1, sig, T};
  }
  // a residue number range of a selection (A:100, A:100A, A:98-102B) -> a test of a residue's number ('100', '100A'):
  // an insertion code given is that residue alone; a number without one is it with its insertions; ends as given
  function numRange(a, ac, b, bc) {
    const up = x => String(x || '').toUpperCase(), TOP = '\uffff';
    const lo = [+a, up(ac)], hi = b != null ? [+b, up(bc) || TOP] : [+a, up(ac) || TOP];
    const le = (x, y) => x[0] < y[0] || (x[0] === y[0] && x[1] <= y[1]);
    const [A, B] = le(lo, hi) ? [lo, hi] : [[hi[0], hi[1] === TOP ? '' : hi[1]], [lo[0], lo[1] || TOP]];
    return num => {
      const t = /^\s*(-?\d+)\s*([A-Za-z]?)/.exec(String(num)); if (!t) return false;
      const k = [+t[1], up(t[2])];
      return le(A, k) && le(k, B);
    };
  }
  function create(host, opt = {}) {
    let viewer = null, mv = null, canvas = null, rs = null, sp = null, frameUrl = '', frameBase = '', traceKey = '', serverKey = '';
    let place = null;                                // (a placement: studioplace.js on the viewer, no model view)
    const placementNow = () => place;                // (snapshot has a 'place' of its own: the colour key's)
    let resIdx = null, caOf = null, homeDist = 1.9;
    let zoneSig = null;
    const zoneRevOf = (list, kind, T) => (zoneSig = zoneStep(zoneSig, list, kind, T, !!morphNow)).rev;
    const status = t => { if (opt.onStatus) opt.onStatus(t); };
    // a morph's drawn state (web/studiomorph.js hook: spec.morph's position on the atoms) and objects fading (fade #N:
    // object -> 0..1, a movie's transient state, not in the spec)
    let morphNow = null, morphHook = null, framesOf = '', overlayN = 1;
    const MH = () => morphHook || (window.CelerisStudioMorph ? (morphHook = window.CelerisStudioMorph.hook()) : null);
    const fades = new Map();

    function freshCanvas() {
      if (place) { try { place.dispose(); } catch (e) { /* gone */ } place = null; }
      if (mv) { try { mv.dispose(); } catch (e) { /* gone */ } mv = null; }
      if (viewer) { try { viewer.dispose(); } catch (e) { /* gone */ } viewer = null; }
      host.querySelectorAll('canvas').forEach(c => c.remove());
      canvas = document.createElement('canvas');
      canvas.setAttribute('aria-label', 'Studio scene');
      canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block';
      host.appendChild(canvas);
      frameUrl = ''; traceKey = '';
      for (const e of ovl.values()) e.drawn = '';   // (the new model view has no overlay meshes: drawn again from the data kept)
      return canvas;
    }
    // (a multi-model object's state: the page moves its atoms itself - studiostates.js -; the server only for all states
    // overlaid, a molecular surface drawn of it, or its interface)
    const surfObjs = s => new Set((s.reps || []).filter(e => e.style === 'surface' || e.surface === true).map(e => e.object ?? -1));
    const keyOfServer = s => { const so = surfObjs(s); return JSON.stringify([s.objects.map((o, i) => [o.type, o.source, o.visible, o.type === 'model' && o.style === 'surface', o.alignment || o.tomogram || null,
      o.type === 'map' && o.color_by === 'map' ? o.color_map || null : null, o.transform || null,
      o.type === 'model' && (o.assembly || o.symmetry || o.mates || o.cell) ? [o.assembly || null, o.symmetry || null, o.mates || null, !!o.cell] : null,   // (copies: studio_symmetry)
      o.state === 'all' ? 'all' : o.state > 1 && (o.style === 'surface' || so.has(i) || so.has(-1) || (s.interface && s.interface.object === i)) ? o.state : null]),
      s.interface ? [s.interface.object, s.interface.a, s.interface.b, s.interface.groups || null] : null, s.molecular_surface || null,   // (an interface's look and labels: no new answer)
      (s.reps || []).filter(e => e.style === 'surface' || e.surface === true).map(e => e.object ?? null), s.comparisons || null,   // (moves, alignments and attribute files: studio_align / studio_attr)
      (s.attributes || []).map(a => [a.name, a.object, a.rows.length, rowsHash(a.rows)]),     // (every row: a value edited in the middle is a new answer)
      s.morph && s.morph.maps ? s.morph.maps : null]); };        // (a morph's maps: loaded together as frames - load)

    // ---------------------------------------------------------------- residues, selections, atoms
    function indexTrace(T) {
      const R = T.residues, n = R.key.length;
      resIdx = new Map();
      for (let r = 0; r < n; r++) resIdx.set(R.obj[r] + '|' + R.key[r], r);
      caOf = new Int32Array(n).fill(-1);
      for (const a of T.ca || []) caOf[T.res[a]] = a;
    }
    // a selection (comma-separated): all, protein, nucleic, ligands, waters, a chain (A), a range (A:30-40), a residue
    // (A:161), a residue name in a chain (A:ATP); '#N/' before an item: the scene's model N (1, 2 ... as listed)
    // the residues' own kinds with the SNFG table's sugars (glycans) and short protein chains (peptides: < PEPTIDE)
    const PEPTIDE = 30;
    let kindCache = null;
    function kindsOf(T) {
      if (kindCache && kindCache.T === T) return kindCache;
      const R = T.residues, n = R.key.length, k = G.kinds(T), sugar = new Uint8Array(n), SN = window.CelerisSNFG;
      for (let r = 0; r < n; r++) {
        const nm = String(R.key[r]).split(':').pop().trim();
        if (k[r] === G.SUGAR || (SN && SN.isSugar(nm) && k[r] !== G.PROTEIN && k[r] !== G.NUCLEIC)) sugar[r] = 1;
      }
      const len = new Map();
      for (let r = 0; r < n; r++) if (k[r] === G.PROTEIN) { const c = R.obj[r] + '/' + R.chain0[r]; len.set(c, (len.get(c) || 0) + 1); }
      const peptide = new Uint8Array(n);
      for (let r = 0; r < n; r++) if (k[r] === G.PROTEIN && len.get(R.obj[r] + '/' + R.chain0[r]) < PEPTIDE) peptide[r] = 1;
      // glycosylation sites: protein residues bonded to a sugar (Asn ND2 - C1: N-linked; Ser / Thr OG - C1: O-linked)
      const site = new Uint8Array(n), B = T.bonds || [];
      for (let i = 0; i + 1 < B.length; i += 2) {
        const a = T.res[B[i]], b = T.res[B[i + 1]];
        if (sugar[a] && k[b] === G.PROTEIN) site[b] = 1; else if (sugar[b] && k[a] === G.PROTEIN) site[a] = 1;
      }
      return (kindCache = {T, k, sugar, peptide, site});
    }
    const firstAtoms = new WeakMap();                // trace -> each residue's first atom (residueScreens)
    // each model's cartoon (objects[i].cartoon: modelgeom.ribbon's shape per residue) and its secondary structure set by
    // hand (objects[i].ss: later items over earlier ones); the model view makes its ribbon again only when they change
    // (the hand-set secondary structure per residue: made again only when a model's ss list or the trace changes)
    const traceIds = new WeakMap(); let traceN = 0, ssMemo = {key: null, set: null};
    function cartoon(T, sp, preview = false) {
      if (!mv.setCartoon) return;
      const R = T.residues, n = R.key.length, objs = sp.objects;
      if (!traceIds.has(T)) traceIds.set(T, ++traceN);
      const pc = (STUDIO_MODES[presetKey(sp.render_mode)] || {}).cartoon || null;   // (a preset's cartoon: each model's own over it)
      // (the scene's cartoon_style under both: modern by default, classic - a scene of before version 13 - the old ribbon)
      const cs = sp.cartoon_style ? {style: sp.cartoon_style} : null;
      const shapes = objs.map(o => (o.type === 'model' && (o.cartoon || pc || cs) ? Object.assign({}, cs, pc, o.cartoon) : null));
      let shape = null;
      if (shapes.some(x => x)) {
        const styles = [{}], idx = shapes.map(x => { if (!x) return 0; styles.push(x); return styles.length - 1; });
        const of = new Uint8Array(n); for (let r = 0; r < n; r++) of[r] = idx[R.obj ? R.obj[r] : 0] || 0;
        shape = styles.length === 2 && objs.length === 1 ? styles[1] : {styles, of};
      }
      const ssKey = traceIds.get(T) + '|' + JSON.stringify(objs.map(o => (o.type === 'model' && o.ss && o.ss.length ? o.ss : null)));
      if (ssKey !== ssMemo.key) {
        let set = null;
        objs.forEach((o, i) => {
          if (o.type !== 'model' || !o.ss || !o.ss.length) return;
          if (!set) set = new Uint8Array(n).fill(255);
          for (const e of o.ss) { const m = select(e.select, i), t = {coil: 0, helix: 1, strand: 2}[e.type]; for (let r = 0; r < n; r++) if (m[r]) set[r] = t; }
        });
        ssMemo = {key: ssKey, set};
      }
      // a model sized by an attribute as a tube (studioattr.js cartoonSizes: size_by target cartoon): its residues in
      // styles of their own, drawn as coil
      const W = ATTR() && rs ? ATTR().cartoonSizes(sp, rs, n, R.obj) : null;
      let set = ssMemo.set, wkey = '';
      if (W) {
        const styles = shape && shape.styles ? shape.styles.slice() : [{}].concat(shape ? [shape] : []), base = styles.length;
        const of0 = shape && shape.of ? shape.of : null, single = shape && !shape.styles;
        const of = new Uint8Array(n);
        for (let r = 0; r < n; r++) of[r] = W.idx[r] >= 0 ? base + W.idx[r] : of0 ? of0[r] : single ? 1 : 0;
        shape = {styles: styles.concat(W.styles), of};
        set = set ? set.slice() : new Uint8Array(n).fill(255);
        for (let r = 0; r < n; r++) if (W.coil[r]) set[r] = 0;
        wkey = '|' + JSON.stringify(W.styles) + '|' + Array.from(W.idx).join(',');
      }
      mv.setCartoon(shape, set, {key: JSON.stringify(shapes) + '|' + ssKey + wkey, preview});
    }
    // roving detail (spec roving): the residues with an atom within radius of the view's centre of rotation in the style
    // asked, over the scene's own (a residue already in atoms or hidden keeps its style; waters and hidden models stay
    // out), made again when the centre has moved 0.5 A and 100 ms have passed since the last (one pass over the atoms:
    // modelgeom nearPoint), only when the residues change; map: the map shown only within the radius
    // (the map radius before roving's map took it: given back when it ends; mapOverlays leaves roving's radius alone - the
    // overlays are drawn within it too. A move inside the 100 ms window leaves one trailing tick at its end, so the set
    // never stays where the view last paused. While an export draws (rovHold) the set stays the one at the user's
    // centre: the export's framing does not move it. A change of the set is a change of styles: styledAt, so a traced
    // export lets the model view rebuild its scene first)
    let rov = null, rovAt = null, rovT = 0, rovKey = '', rovRadiusSet = 0, rovPrevRadius = 0, rovHook = null, rovN = 0, rovTrail = 0, rovHold = false;
    function rovingSet(o, f) {
      rov = o && mv && mv.trace && mv.trace.n_atoms ? o : null; rovAt = null; rovKey = '';
      const mapOn = !!(rov && rov.map && f && f.kind === 'map');
      if (mv && mv.centreSphere) {
        if (mapOn) {
          if (!rovRadiusSet) rovPrevRadius = mv.mapRadius;
          mv.centreSphere(true); mv.setMapRadius(rov.radius); rovRadiusSet = rov.radius;
        } else if (rovRadiusSet) { mv.centreSphere(false); mv.setMapRadius(rovPrevRadius); rovRadiusSet = 0; }
      }
      if (!rov) {
        rovN = 0; clearTimeout(rovTrail); rovTrail = 0;
        if (rovHook) { rovHook(); rovHook = null; }
        return;
      }
      if (!rovHook && viewer && viewer.addFrame) rovHook = viewer.addFrame(() => rovingTick(false));
      rovingTick(true);
    }
    function rovingTick(force) {
      if (!rov || !mv || !mv.trace || !lastRep || (rovHold && !force)) return;
      const c = mv.centreVox(); if (!c) return;
      const T = mv.trace, ap = T.apix || 1, now = performance.now();
      if (!force) {
        if (rovAt && Math.hypot(c[0] - rovAt[0], c[1] - rovAt[1], c[2] - rovAt[2]) * ap < 0.5) return;
        if (now - rovT < 100) {
          if (!rovTrail) rovTrail = setTimeout(() => { rovTrail = 0; rovingTick(false); }, 100 - (now - rovT) + 5);
          return;
        }
      }
      clearTimeout(rovTrail); rovTrail = 0;
      rovAt = c; rovT = now;
      const near = G.nearPoint(T, c, rov.radius), K = kindsOf(T).k, out = lastRep.atoms.slice(), v = REP[rov.style] || 1;
      let key = '', k = 0;
      for (let r = 0; r < out.length; r++) if (near[r] && out[r] === 0 && K[r] !== G.WATER) { out[r] = v; key += r + ','; k++; }
      if (key === rovKey && !force) return;
      if (key !== rovKey) styledAt = performance.now();
      rovKey = key; rovN = k;
      mv.display({atoms: out, cartoon: lastRep.cart, keep: lastRep.keep});   // (the cartoon kept: the residues about the centre show their side chains)
    }
    // the roving detail (studio.js `roving detail ...`): page state, never the scene's. The
    // residues within radius of the view's centre (a middle click centres on one; then wherever the centre goes,
    // 0.5 A and 250 ms apart) drawn in atoms over the cartoon, their hydrogen bonds, salt bridges (and contacts when
    // asked) - the server's rules (studio_analysis) - as dashed lines with lengths, the bonded residues labelled, the
    // rest faded when asked. Off: the scene's own display again (nothing of it is in the spec: undo, save and export
    // of the scene know nothing of it; 'roving detail keep' writes it into the scene as an analysis)
    let det = null, detRes = null, detPairs = [], detAt = null, detT = 0, detTrail = 0, detHook = null, detSeq = 0, detKey = '', detCentre = -1;
    function detailSet(o, at) {
      det = o && mv && mv.trace && mv.trace.n_atoms ? Object.assign({radius: 8, interactions: ['hbonds', 'salt'], fade: false, style: 'res3', which: 'bonded', atoms: true, lengths: true}, o) : null;
      detAt = null; detKey = ''; clearTimeout(detTrail); detTrail = 0;
      if (!det) {
        detRes = null; detPairs = []; detCentre = -1; detSeq++;
        if (detHook) { detHook(); detHook = null; }
        if (rs && mv && rs.frame.kind !== 'placement') { style(rs, false); viewer.redraw(); }
        return;
      }
      let c0 = null;
      if (at != null && at >= 0) {                     // (the residue's centre now: the view's flight there takes a while)
        detCentre = at; mv.centre(at);
        const T = mv.trace, ids = []; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === at) ids.push(i);
        if (ids.length) c0 = [0, 1, 2].map(k => ids.reduce((a, i) => a + T.xyz[3 * i + k], 0) / ids.length);
      }
      if (!detHook && viewer && viewer.addFrame) detHook = viewer.addFrame(() => detailTick(false));
      detailTick(true, c0);
    }
    function detailTick(force, at = null) {
      if (!det || !mv || !mv.trace || !lastRep || (rovHold && !force)) return;     // (an export's framing moves nothing)
      const c = at || mv.centreVox(); if (!c) return;
      const T = mv.trace, ap = T.apix || 1, now = performance.now();
      if (!force) {
        if (detAt && Math.hypot(c[0] - detAt[0], c[1] - detAt[1], c[2] - detAt[2]) * ap < 0.5) return;
        if (now - detT < 250) { if (!detTrail) detTrail = setTimeout(() => { detTrail = 0; detailTick(false); }, 250 - (now - detT) + 5); return; }
      }
      detAt = c; detT = now;
      const near = G.nearPoint(T, c, det.radius), K = kindsOf(T).k, R = T.residues, objs = sp.objects;
      const res = new Set(); for (let r = 0; r < near.length; r++) if (near[r] && K[r] !== G.WATER && (objs[R.obj[r]] || {}).visible !== false) res.add(r);
      const runs = []; let s0 = -1;
      for (let i = 0; i <= T.n_atoms; i++) { const on = i < T.n_atoms && res.has(T.res[i]); if (on && s0 < 0) s0 = i; else if (!on && s0 >= 0) { runs.push([s0, i]); s0 = -1; } }
      const key = JSON.stringify(runs) + '|' + det.interactions.join(',') + '|' + objs.map(o => o.state || 1).join(',');   // (another state: other places)
      if (key === detKey) { if (force) detailApply(); return; }      // (the same site: a label option drawn again)
      detKey = key;
      const seq = ++detSeq, want = det.interactions;
      if (!runs.length || !opt.api) { detRes = res; detPairs = []; detailApply(); return; }
      const body = k => ({spec: {objects: objs.map(o => Object.assign({type: o.type, source: o.source}, o.transform ? {transform: o.transform} : {}, o.state && o.state !== 1 ? {state: o.state} : {}))}, n_atoms: T.n_atoms, kind: k, a: runs,
        options: k === 'hbonds' ? {salt: want.includes('salt'), disulfides: true} : {}});
      const asks = [];
      if (want.includes('hbonds') || want.includes('salt')) asks.push(opt.api('/api/project/studio/analysis', body('hbonds')));
      if (want.includes('contacts')) asks.push(opt.api('/api/project/studio/analysis', body('contacts')));
      Promise.all(asks).then(rr => {
        if (seq !== detSeq || !det) return;
        const pairs = [];
        for (const r of rr) for (const p of r.pairs) if (p.kind !== 'hbond' || want.includes('hbonds')) pairs.push(p);
        detRes = res; detPairs = pairs; detailApply();
      }, e => { if (seq === detSeq && opt.onStatus) opt.onStatus('roving detail: ' + (e.message || e)); });
    }
    function detailApply() {
      if (!mv || !rs || !sp || rs.frame.kind === 'placement') return;
      styledAt = performance.now();
      lastRep = reps(mv.trace);
      mv.display({atoms: lastRep.atoms, cartoon: lastRep.cart, keep: lastRep.keep});
      if (lastCols) mv.customColors(detailColours(lastCols));
      overlays(new Set());
      if (rov) rovingTick(true);
      viewer.redraw();
      if (opt.onDetail) opt.onDetail();             // (the page's table of the site's bonds)
    }
    // (the residues about the centre shown in atoms: one atom of each - reps() shows the residue - and the bonds' ends)
    function detailAtoms() {
      if (!det || !detRes || !mv) return [];
      const T = mv.trace, first = new Map(); for (let i = 0; i < T.n_atoms; i++) if (detRes.has(T.res[i]) && !first.has(T.res[i])) first.set(T.res[i], i);
      return [...first.values()].concat(detPairs.flatMap(p => [p.a1, p.a2]));
    }
    // the rest faded toward the background (fade on)
    function detailColours(cols) {
      if (!det || !det.fade || !detRes) return cols;
      // (the colour fade's own function - studiocolour fadeColour, as coloring.fade draws it - at the interface's 0.62)
      const out = Uint8Array.from(cols), bg = hex((viewer && viewer.background) || '#ffffff'), SC0 = SCOL(), FC = SC0 && SC0.fadeColour;
      for (let r = 0; 3 * r + 2 < out.length; r++) if (!detRes.has(r)) {
        const c = [out[3 * r], out[3 * r + 1], out[3 * r + 2]], t = FC ? FC(c, bg, 0.62) : c.map((x, k) => Math.round(x + (bg[k] - x) * 0.62));
        out[3 * r] = t[0]; out[3 * r + 1] = t[1]; out[3 * r + 2] = t[2];
      }
      return out;
    }
    // the site's bonds in the interface's form (kind, t1, t2, r1, r2 residue keys, n1, n2 atom names, d)
    function detailBonds() {
      if (!det || !mv) return [];
      const T = mv.trace;
      return detPairs.map(p => bondOf(T, p));
    }
    function detailInfo() {
      return {on: !!det, radius: det ? det.radius : null, interactions: det ? det.interactions.slice() : [], fade: !!(det && det.fade),
        style: det ? det.style : null, which: det ? det.which : null, atoms: !!(det && det.atoms), lengths: !!(det && det.lengths),
        residues: detRes ? [...detRes].sort((a, b) => a - b) : [], pairs: detPairs.slice(), bonds: detailBonds(), centre: detCentre,
        labelled: bondLab ? bondLab.items.filter(x => x.from === 'detail').map(x => x.text) : []};
    }

    // ---------------------------------------------------------------- bonds and labels in the interface view's form
    // The analyses' bonds (spec analysis: hbonds, contacts, clashes) and the roving detail's drawn as the chosen
    // interface's are (web/studioiflabels.js): each H-bond / salt bridge / disulfide in its BOND colour, width 3, dashed,
    // its length; residue labels in the interface label forms (Arg256, R256 ...) and the bonded atoms' names; all of it
    // in one overlap-free layout (FL.paint) at the picture's print size in exports. Contacts and clashes: plain lines.
    const PAIR_KIND = {hbond: 'hbond', salt_bridge: 'salt_bridge', disulfide: 'disulfide', contact: 'contact', clash: 'clash'};
    const PAIR_RANK = {contact: 0, clash: 1, hbond: 2, disulfide: 3, salt_bridge: 4};   // (one line per atom pair: the highest)
    function bondOf(T, p) {
      const R = T.residues, a = p.a1, b = p.a2;
      return {kind: PAIR_KIND[p.kind] || p.kind, t1: a, t2: b, r1: R.key[T.res[a]], r2: R.key[T.res[b]], n1: String((T.name && T.name[a]) || ''), n2: String((T.name && T.name[b]) || ''), d: p.d};
    }
    // a bond as drawn: o {lengths, color (the analysis' own, H-bonds and lines), lsize}
    function bondDraw(b, o = {}) {
      const ifc = b.kind === 'hbond' || b.kind === 'salt_bridge' || b.kind === 'disulfide';
      const color = ifc ? (b.kind === 'hbond' && o.color ? o.color : BOND[b.kind]) : (o.color || (b.kind === 'clash' ? '#e8553f' : '#6cc070'));
      return {t1: b.t1, t2: b.t2, kind: b.kind, color, dash: b.kind === 'salt_bridge' ? [7, 4] : ifc ? [4, 3] : [], width: ifc ? 3 : b.kind === 'clash' ? 2.4 : 1.2,
        text: o.lengths && b.d != null ? b.d.toFixed(1) + ' Å' : '', size: o.lsize || 9.35};
    }
    // the labelled residues and atoms of an interface-like {residues [{key, side, bsa}], bonds} (FL.items) with their
    // anchors: a residue at its side chain's centre when drawn in atoms (else its C-alpha), an atom at itself
    function labItems(T, f, L, resOf, sideColors) {
      const FL = window.CelerisStudioIfLabels, list = FL.items(f, L), R = T.residues;
      const want = new Map(); for (const it of list) if (!it.atom) { const r = resOf(it.res); if (r != null) want.set(r, []); }
      for (let i = 0; i < T.n_atoms; i++) { const a = want.get(T.res[i]); if (a) a.push(i); }
      const ctr = ids => { if (!ids.length) return null; const c = [0, 0, 0]; for (const i of ids) for (let k = 0; k < 3; k++) c[k] += T.xyz[3 * i + k]; return c.map(v => v / ids.length); };
      const items = [];
      for (const it of list) {
        if (it.hidden) continue;
        let p = null; const r = resOf(it.res);
        if (r == null || !(sp.objects[R.obj[r]] || {}).visible) continue;
        if (it.atom) { if (it.t < 0 || it.t >= T.n_atoms) continue; p = [T.xyz[3 * it.t], T.xyz[3 * it.t + 1], T.xyz[3 * it.t + 2]]; }
        else {
          const ids = want.get(r) || [], atoms = lastRep && lastRep[r] >= 1 && lastRep[r] <= 3;
          const sc = ids.filter(i => !BACKBONE.has(String(T.name[i] || '')));
          p = atoms && sc.length ? ctr(sc) : caOf[r] >= 0 ? [T.xyz[3 * caOf[r]], T.xyz[3 * caOf[r] + 1], T.xyz[3 * caOf[r] + 2]] : ctr(ids);
        }
        if (!p) continue;
        const e = it.edit || {}, side = it.side || 1;
        const base = L.color === 'side' ? (sideColors || IF_SIDES)[side - 1] : L.color === 'chain' ? null : L.color;
        const size = (e.size || L.size) * (it.atom ? 0.82 : 1);
        items.push({key: it.key, r, p, text: it.text, color: e.color || base, size, bold: e.bold != null ? e.bold : (it.atom ? false : L.bold),
          box: e.box != null ? e.box : L.box, dx: e.dx, dy: e.dy});
      }
      return items;
    }
    // the analyses' and the roving detail's layer (overlays(): made with the styles; paintLab draws it)
    let bondLab = null;
    function buildBondLab(T) {
      const FL = window.CelerisStudioIfLabels; if (!FL) return null;
      const items = [], bonds = [], ends = new Set();
      const keyRes = new Map(), resOf = k => keyRes.get(k);
      const note = b => { keyRes.set(b.r1, T.res[b.t1]); keyRes.set(b.r2, T.res[b.t2]); ends.add(b.t1); ends.add(b.t2); };
      for (const g of anl ? anl.results() : []) {
        const e = g.entry, f = {residues: [], bonds: g.result.pairs.slice(0, 6000).map(p => bondOf(T, p))};
        for (const b of f.bonds) { note(b); bonds.push(bondDraw(b, {lengths: !!e.lengths, color: e.color})); }
        if (e.labels) for (const it of labItems(T, f, Object.assign({}, FL.DEFAULTS, {format: e.label_style || 'res3', which: 'bonded', atoms: !!e.label_atoms}), resOf)) items.push(Object.assign(it, {from: e.id}));
      }
      if (det && detRes) {
        const R = T.residues, f = {residues: [...detRes].map(r => ({key: R.key[r], side: 1, bsa: 0})), bonds: detailBonds()};
        for (const r of detRes) if (!keyRes.has(R.key[r])) keyRes.set(R.key[r], r);
        for (const b of f.bonds) { note(b); bonds.push(bondDraw(b, {lengths: det.lengths !== false})); }
        if (det.which !== 'off') {
          const L = Object.assign({}, FL.DEFAULTS, {format: det.style || 'res3', which: det.which === 'all' ? 'all' : 'bonded', atoms: det.atoms !== false});
          for (const it of labItems(T, f, L, resOf)) items.push(Object.assign(it, {from: 'detail'}));
        }
      }
      if (!items.length && !bonds.length) return null;
      const atoms = [...ends];
      const step = Math.max(1, Math.ceil(atoms.length / 1500));
      return {items, bonds, atoms: atoms.filter((_, k) => k % step === 0), leaders: true};
    }
    // a layer of bonds and labels painted at W x H px (scale: px per view px - an export's; tscale: the text's) - the
    // interface's (ifLab) and the analyses' / roving detail's (bondLab) alike; move: a label being dragged
    function paintLab(lab, g, W, H, scale = 1, tscale = 1, move = null) {
      const FL = window.CelerisStudioIfLabels;
      if (!FL || !lab || !mv || !viewer || !viewer.head) return null;
      const T = mv.trace, VG = window.CelerisV3Geom, cam = viewer.camera(), rect = {x: 0, y: 0, w: W, h: H}, {s: vs, o: vo} = G.voxToBox(viewer.head);
      const band = mv.clipBand, kA = perA();          // (labels of what the clip planes remove: hidden with it)
      const at = p => { const q = VG.project(cam, [0, 1, 2].map(k => p[k] * vs[k] + vo[k]), rect);
        if (!q.front) return null;
        if (band) { const d = (cam.dist - q.z) / kA; if (d > band.hi || d < band.lo) return null; }
        return q; };
      const atom = i => [T.xyz[3 * i], T.xyz[3 * i + 1], T.xyz[3 * i + 2]];
      const dashes = [], pairs = new Map();             // (one line per atom pair: a salt bridge over its H-bond)
      for (const b of lab.bonds || []) { const k = Math.min(b.t1, b.t2) + '-' + Math.max(b.t1, b.t2), was = pairs.get(k); if (!was || (PAIR_RANK[b.kind] || 0) > (PAIR_RANK[was.kind] || 0)) pairs.set(k, b); }
      for (const b of pairs.values()) {
        if (b.t1 >= T.n_atoms || b.t2 >= T.n_atoms) continue;
        const P = at(atom(b.t1)), Q = at(atom(b.t2)); if (!P || !Q) continue;
        dashes.push({x0: P.x, y0: P.y, x1: Q.x, y1: Q.y, color: b.color, dash: b.dash, width: b.width, text: b.text, size: b.size});
      }
      const labels = [];
      for (const it of lab.items) {
        const q = at(it.p); if (!q) continue;
        const mvd = move && move.key === it.key ? move : null;
        labels.push({key: it.key, text: it.text, ax: q.x, ay: q.y, color: it.color || residueColour(it.r), size: it.size, bold: it.bold, box: it.box,
          dx: mvd ? mvd.dx : it.dx, dy: mvd ? mvd.dy : it.dy});
      }
      const atomsXY = []; for (const i of lab.atoms || []) { const q = at(atom(i)); if (q) atomsXY.push([q.x, q.y]); }
      return FL.paint(g, {labels, dashes, atoms: atomsXY}, {scale, tscale, W, H, dark: bgDark(), leaders: lab.leaders !== false});
    }
    const paintResLabels = (g, W, H, scale = 1, tscale = 1) => paintLab(bondLab, g, W, H, scale, tscale);
    function select(text, object = null) {
      const T = mv && mv.trace; if (!T) return new Uint8Array(0);
      const R = T.residues, n = R.key.length, out = new Uint8Array(n), K = kindsOf(T), kinds = K.k;
      const ng = /^\s*~\s*([^]*)$/.exec(String(text || ''));             // '~A, B': everything but those (studiocmd ~/A,B)
      if (ng) { const s = select(ng[1], object); for (let r = 0; r < n; r++) out[r] = !s[r] && (object == null || R.obj[r] === object) ? 1 : 0; return out; }
      for (let item of String(text || '').split(',')) {
        item = item.trim(); if (!item) continue;
        let obj = object;
        const mw = /^(?:within|near)\s+([\d.]+)\s+(?:of\s+)?(.+)$/i.exec(item);     // 'within 5 of A:ATP': residues near those
        if (mw) { const near = within(T, select(mw[2], object), +mw[1]); for (let r = 0; r < n; r++) if (near[r]) out[r] = 1; continue; }
        const m0 = /^#(\d+)(?:\/(.*))?$/.exec(item);
        if (m0) { obj = +m0[1] - 1; item = (m0[2] ?? 'all').trim(); }
        const inObj = r => obj == null || R.obj[r] === obj;
        const low = item.toLowerCase();
        let test = null;
        if (low === 'all' || low === '*' || low === '') test = () => true;
        else if (low === 'protein') test = r => kinds[r] === G.PROTEIN;
        else if (low === 'nucleic') test = r => kinds[r] === G.NUCLEIC;
        else if (low === 'ligands' || low === 'ligand') test = r => kinds[r] === G.LIGAND || kinds[r] === G.ION || kinds[r] === G.SUGAR || K.sugar[r];
        else if (low === 'waters' || low === 'water') test = r => kinds[r] === G.WATER;
        else if (low === 'ions' || low === 'ion') test = r => kinds[r] === G.ION;
        else if (low === 'glycans' || low === 'glycan' || low === 'sugars' || low === 'sugar') test = r => !!K.sugar[r];
        else if (low === 'glycosites' || low === 'glycosylation') test = r => !!K.site[r];
        else if (low === 'peptides' || low === 'peptide') test = r => !!K.peptide[r];
        // (the chosen interface's residues, both sides - as resolved: fade interface, fog focus interface, view interface)
        else if (low === 'interface') { const ir = ifaceRes(T); test = r => !!(ir && ir.inIf[r]); }
        else {
          // a chain or '*' (any chain), then a number, a range or a residue name
          // (a chain may carry a copy's suffix: A-11 - an assembly's or a symmetry expansion's copy)
          const m = /^([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?|\*)(?::(-?\d+)([A-Za-z]?)(?:\s*-\s*(-?\d+)([A-Za-z]?))?)?$/.exec(item);
          const mn = /^([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?|\*):([A-Za-z][A-Za-z0-9]{0,3})$/.exec(item);
          if (m) {
            // (insertion codes: A:100A is that residue alone; A:100 is 100 with its insertions; a range's ends as given)
            const ch = m[1], inRange = m[2] == null ? null : numRange(m[2], m[3], m[4], m[5]);
            test = r => (ch === '*' || R.chain0[r] === ch) && (!inRange || inRange(R.num[r]));
          } else if (mn) test = r => (mn[1] === '*' || R.chain0[r] === mn[1]) && String(R.name[r]).toUpperCase() === mn[2].toUpperCase();
        }
        if (!test) continue;
        for (let r = 0; r < n; r++) if (inObj(r) && test(r)) out[r] = 1;
      }
      return out;
    }
    // '[#N/]A:161[:NZ]' -> residue (and atom) indices
    function residueOf(text) {
      const T = mv && mv.trace; if (!T) return -1;
      const m = /^(?:#(\d+)\/)?([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?):(-?\d+[A-Za-z]?)/.exec(String(text).trim()); if (!m) return -1;
      const R = T.residues, obj = m[1] ? +m[1] - 1 : null;
      for (let r = 0; r < R.key.length; r++) if ((obj == null || R.obj[r] === obj) && R.chain0[r] === m[2] && String(R.num[r]) === m[3]) return r;
      return -1;
    }
    function atomOf(text) {
      const T = mv && mv.trace; if (!T) return -1;
      const r = residueOf(text), nm = String(text).trim().split(':')[2];
      if (r < 0 || !nm) return -1;
      for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r && T.name && T.name[i] === nm) return i;
      return -1;
    }
    function atomText(i) {
      const T = mv.trace, r = T.res[i], R = T.residues;
      return `${R.obj[r] ? '#' + (R.obj[r] + 1) + '/' : ''}${R.chain0[r]}:${R.num[r]}:${T.name ? T.name[i] : '?'}`;
    }
    const centroid = list => {
      const T = mv.trace, c = [0, 0, 0]; let k = 0;
      for (const i of list) { c[0] += T.xyz[3 * i]; c[1] += T.xyz[3 * i + 1]; c[2] += T.xyz[3 * i + 2]; k++; }
      return k ? c.map(v => v / k) : null;
    };

    // ---------------------------------------------------------------- colours and representations
    function residueColours(T, warn) {
      const R = T.residues, n = R.key.length, out = new Uint8Array(3 * n), objs = sp.objects, cs = effective(sp).chain_colors;
      const SCo = SCOL(), col = sp.coloring || {}, KK = kindsOf(T).k;
      // (a sequential palette: as many colours as there are chains, or entities, along it; the scene's order - coloring
      // order: reversed or shuffled - and a model's own palette, chain_colors in its palette_order: studiocolour.js)
      const paletteOf = (name, order) => { const L = seqOf(name) ? seqColours(name, Math.max(new Set(R.chain).size, maxOf(R.entity || [], e => e || 1), objs.length, 2)) : scheme(name); return order && SCo ? SCo.orderList(L, order) : L; };
      const CH = paletteOf(cs, col.order), CHo = objs.map(o => (o.type === 'model' && (o.chain_colors || o.palette_order) ? paletteOf(o.chain_colors || cs, o.palette_order) : null)), chIdxO = objs.map(() => new Map());
      // each chain's colour by its first appearance (the contact and alternate schemes: a partner chain's colour)
      let chainMap = null;
      // (all states overlaid: chain A of every state one colour - its A-s2 ... named apart for the ribbon's breaks)
      const chOf = R.state ? q => (R.state[q] > 1 ? String(R.chain[q]).replace(/-s\d+$/, '') : R.chain[q]) : q => R.chain[q];
      const chainColour = r => {
        if (!chainMap) { chainMap = {g: new Map(), o: objs.map(() => new Map())}; for (let q = 0; q < n; q++) { const M = CHo[R.obj[q]] ? chainMap.o[R.obj[q]] : chainMap.g; if (!M.has(chOf(q))) M.set(chOf(q), M.size); } }
        const kk = R.obj[r], L = CHo[kk] || CH, M = CHo[kk] ? chainMap.o[kk] : chainMap.g;
        return hex(L[M.get(chOf(r)) % L.length]);
      };
      const ownMemo = new Map();
      const wc = col.waters && /^#[0-9a-f]{6}$/i.test(col.waters.color || '') ? hex(col.waters.color) : null, ic = col.ions && /^#[0-9a-f]{6}$/i.test(col.ions.color || '') ? hex(col.ions.color) : null;
      const ss = G.secondary(T), chIdx = new Map(), naIdx = new Map(), NA = NA_SCHEMES[cs] || null, Kc = NA ? kindsOf(T).k : null;
      // (a chain is nucleic when its polymer residues are: its waters, ions and ligands go with it, and never move the
      // protein chains' colours along)
      const naChain = new Set();
      if (NA) { const seen = new Map(); for (let r = 0; r < n; r++) { const k = Kc[r]; if ((k === G.NUCLEIC || k === G.PROTEIN) && !seen.has(chOf(r))) seen.set(chOf(r), k); }
        for (const [ch, k] of seen) if (k === G.NUCLEIC) naChain.add(ch); }
      const put = (r, c) => { out[3 * r] = c[0]; out[3 * r + 1] = c[1]; out[3 * r + 2] = c[2]; };
      // a scheme with a range: the object's color_range, else the scheme's own (B-factor: the object's 5th - 95th
      // percentile); the colour key lists each (scheme, range) once
      const ranges = {}, key = new Map();
      const field = {b: 'b', q: 'q', cc: 'cc', hydrophobicity: 'hydro', coulombic: 'charge', conservation: 'cons'};
      const rangeFor = (by, k, o) => {
        const id = by + '|' + k; if (ranges[id]) return ranges[id];
        let range = o.color_range || RAMPS[by].range;
        if (!range) {
          const v = []; for (let r = 0; r < n; r++) if (R.obj[r] === k && R.b && R.b[r] != null) v.push(R.b[r]);
          v.sort((a, b) => a - b);
          range = v.length ? [v[Math.floor(0.05 * (v.length - 1))], v[Math.floor(0.95 * (v.length - 1))]] : [0, 1];
          if (range[1] - range[0] < 1e-6) range = [range[0] - 1, range[0] + 1];
        }
        const sc = RAMPS[by], atoms = by === 'coulombic' && o.style !== 'surface';      // (atoms / cartoon: formal charges)
        const shown = atoms ? [-1, 1] : range, kk = `${by}|${atoms}|${shown[0]}|${shown[1]}`;
        // (a Coulombic surface over a range across 0 is white at 0, not at the range's middle: its key the same)
        const zero = by === 'coulombic' && !atoms && shown[0] < 0 && shown[1] > 0 && shown[0] !== -shown[1], [z0, z1] = shown;
        if (!key.has(kk)) key.set(kk, Object.assign({title: atoms ? 'Residue charge' : sc.title, unit: atoms ? 'e' : sc.unit, stops: sc.stops, range: shown, by},
          zero ? {colourAt: t => { const v = z0 + t * (z1 - z0); return rampColour(sc.stops, v < 0 ? 0.5 * (1 - v / z0) : 0.5 + 0.5 * v / z1); }} : {}));
        return (ranges[id] = range);
      };
      // a scene saved before version 3 (viewspec color_ramps legacy): B-factor, Q, CC and hydrophobicity in the ramps it was made with
      const legacy = sp.color_ramps === 'legacy', lramps = {};
      const legacyRamp = (by, k, o) => {
        const id = by + '|' + k; if (lramps[id]) return lramps[id];
        let range;
        if (o.color_range) range = o.color_range;          // (a range given: honoured, in the old palette)
        else if (by === 'q' || by === 'cc') range = G.RANGE[by];
        else { const v = []; for (let r = 0; r < n; r++) if (R.obj[r] === k && R[by] && R[by][r] != null) v.push(R[by][r]);
          v.sort((a, b) => a - b); range = v.length ? [v[Math.floor(0.95 * (v.length - 1))], v[Math.floor(0.05 * (v.length - 1))]] : [1, 0]; }
        const kk = `legacy|${by}|${range[0]}|${range[1]}`;
        if (!key.has(kk)) key.set(kk, {title: RAMPS[by].title, unit: RAMPS[by].unit, stops: G.RAMP, range, by, colourAt: G.scoreRamp});
        return (lramps[id] = G.residueColors(T, by, null, range));
      };
      const lerp = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
      // N -> C: each polymer residue's place along its chain (rainbow) or along its model's polymer residues in file order
      // (rainbow_model); ligands, ions and waters are grey
      let along = null;
      const alongOf = () => {
        if (along) return along;
        const K = kindsOf(T).k, poly = r => K[r] === G.PROTEIN || K[r] === G.NUCLEIC, perC = new Map(), perM = new Map();
        for (let r = 0; r < n; r++) if (poly(r)) {
          const c = R.obj[r] + '/' + R.chain0[r]; perC.set(c, (perC.get(c) || 0) + 1); perM.set(R.obj[r], (perM.get(R.obj[r]) || 0) + 1);
        }
        const chain = new Float32Array(n).fill(NaN), model = new Float32Array(n).fill(NaN), iC = new Map(), iM = new Map();
        for (let r = 0; r < n; r++) if (poly(r)) {
          const c = R.obj[r] + '/' + R.chain0[r], a = iC.get(c) || 0, b = iM.get(R.obj[r]) || 0;
          chain[r] = perC.get(c) > 1 ? a / (perC.get(c) - 1) : 0; model[r] = perM.get(R.obj[r]) > 1 ? b / (perM.get(R.obj[r]) - 1) : 0;
          iC.set(c, a + 1); iM.set(R.obj[r], b + 1);
        }
        return (along = {chain, model});
      };
      // a layer's scheme (reps color_by: color /B byhydrophobicity) over its residues; a single colour given later lies over it
      const L0 = sp.reps || [], repBy = L0.some(e => e.color_by) ? new Array(n).fill(null) : null, repAt = repBy ? new Int32Array(n).fill(-1) : null;
      if (repBy) L0.forEach((e, i) => { if (!e.color_by) return; const s = select(e.select, e.object); for (let r = 0; r < n; r++) if (s[r]) { repBy[r] = e.color_by; repAt[r] = i; } });
      for (let r = 0; r < n; r++) {
        const k = R.obj[r], o = objs[k] || {}, by = (repBy && repBy[r]) || o.color_by || 'chain';
        let c;
        if (legacy && by === 'hydrophobicity') {
          const h = R.hydro ? R.hydro[r] : null, rg = o.color_range || [-4.5, 4.5], kk = `legacy|hydro|${rg[0]}|${rg[1]}`;
          if (!key.has(kk)) key.set(kk, {title: RAMPS.hydrophobicity.title, unit: '', stops: ['#4D8FF0', '#F4F6F8', '#F2B33D'], range: rg, by});
          if (h == null) c = hex(GREY);
          else if (!o.color_range) c = h < 0 ? lerp(hex('#F4F6F8'), hex('#4D8FF0'), Math.min(1, -h / 4.5)) : lerp(hex('#F4F6F8'), hex('#F2B33D'), Math.min(1, h / 4.5));
          else c = rampColour(['#4D8FF0', '#F4F6F8', '#F2B33D'], (h - rg[0]) / (rg[1] - rg[0]));   // (a range given: the old palette across it)
          put(r, c); continue;
        }
        if (legacy && (by === 'b' || by === 'q' || by === 'cc') && R[by]) {
          const a = legacyRamp(by, k, o); put(r, [a[3 * r], a[3 * r + 1], a[3 * r + 2]]); continue;
        }
        if (by === 'rainbow' || by === 'rainbow_model') {
          const v = alongOf()[by === 'rainbow' ? 'chain' : 'model'][r];
          c = isNaN(v) ? hex(GREY) : rainbowColour(v);
          const kk = 'rainbow|' + by;
          if (!key.has(kk)) key.set(kk, {title: by === 'rainbow' ? 'Each chain, N to C' : 'Whole model, N to C', unit: '', stops: RAINBOW, range: [0, 1], ends: ['N', 'C'], by});
        }
        else if (by === 'single') c = hex(o.color || CH[k % CH.length]);
        else if (by === 'element') c = hex(CARBON);
        else if (by === 'ss') c = hex(SS[ss[r]] || SS[0]);
        else if (by === 'entity') c = CHo[k] ? hex(CHo[k][((R.entity[r] || 1) - 1) % CHo[k].length]) : hex(CH[((R.entity[r] || 1) - 1 + 3 * k) % CH.length]);
        else if (by === 'copy') {                         // (studio-assembly: each copy its own colour - the chain palette in copy order)
          const L = CHo[k] || CH, q = R.copy ? R.copy[r] : null;
          c = hex(L[((q || 1) - 1) % L.length]);
          const kk = 'copy|' + k;
          if (!key.has(kk) && SYM()) { const it = SYM().copyLegend(Object.assign({name: o.name || '#' + (k + 1)}, (rs && rs.objects && rs.objects[k]) || {}), L); if (it) key.set(kk, it); }
          if (!R.copy || (rs && rs.objects && rs.objects[k] && !rs.objects[k].copies)) warn.add(`colour by copy: ${o.name || 'this model'} has no copies (assembly, symmetry or symmetry mates)`);
        }
        else if (SCo && SCo.OWN.has(by)) {               // (studiocolour.js: residue type, Clustal X, by name, contacts, burial, distance, depth, alternate)
          const src = (repBy && repBy[r] && repAt[r] >= 0 ? L0[repAt[r]] : null) || o;
          const mk = by + '|' + k + '|' + (src.color_from || '') + '|' + JSON.stringify(src.color_range || null);
          let m = ownMemo.get(mk);
          if (!m) {
            m = SCo.scheme(by, T, {kinds: KK, select, chainColour, table: col.residue_colors || null, from: src.color_from || '', range: src.color_range || null, object: k}) || {at: () => null};
            ownMemo.set(mk, m);
            if (m.warn) warn.add(m.warn);
            if (m.legend) key.set('own|' + JSON.stringify(m.legend), m.legend);
          }
          c = m.at(r) || hex(GREY);
        }
        else if (by === 'attribute' && ATTR()) {         // (studioattr.js: a per-residue value of the server's, a palette, a key)
          const A = rs.attributes || {defs: {}, values: {}, of: []}, def = A.defs[o.attribute], vals = A.values[o.attribute];
          if (!vals || !(A.of[k] || []).includes(o.attribute)) { warn.add(`colour by attribute: ${o.name || 'this model'} has no ${o.attribute}`); c = hex(GREY); }
          else {
            c = ATTR().colourOf(vals[r], def, o.palette, o.color_range);
            const kk = `attr|${o.attribute}|${o.palette || ''}|${JSON.stringify(o.color_range || null)}`;
            if (!key.has(kk)) key.set(kk, ATTR().legendItem(o.attribute, def, o.palette, o.color_range));
          }
        }
        else if (RAMPS[by]) {
          const vals = R[field[by]];
          if (!vals) {
            const why = {b: 'B-factors', q: 'Q-scores (a Model validation job\'s model has them)', cc: 'CCs (a Model validation job\'s model has them)',
              conservation: 'conservation values (choose an alignment that matches its chains)'}[by] || by;
            warn.add(`colour by ${RAMPS[by].title.toLowerCase()}: ${o.name || 'this model'} has no ${why}`); c = hex(GREY);
          } else {
            const v = vals[r], range = rangeFor(by, k, o);
            if (v == null) c = hex(GREY);
            else if (by === 'coulombic') c = rampColour(RAMPS.coulombic.stops, 0.5 + 0.5 * Math.max(-1, Math.min(1, v)));   // (cartoon / atoms: the residue's formal charge)
            else c = rampColour(RAMPS[by].stops, (v - range[0]) / (range[1] - range[0]));
          }
        } else if (CHo[k]) {                             // (a model's own palette: its chains in their order)
          const M = chIdxO[k], ch = chOf(r); if (!M.has(ch)) M.set(ch, M.size);
          c = hex(CHo[k][M.get(ch) % CHo[k].length]);
        } else if (NA && naChain.has(chOf(r))) {     // (a scheme with nucleic-acid colours of its own: the chain's type)
          const ch = chOf(r); if (!naIdx.has(ch)) naIdx.set(ch, naIdx.size);
          c = hex(NA[naIdx.get(ch) % NA.length]);
        } else {
          const ch = chOf(r); if (!chIdx.has(ch)) chIdx.set(ch, chIdx.size);
          c = hex(CH[chIdx.get(ch) % CH.length]);
        }
        if (wc && KK[r] === G.WATER) c = wc;              // (the scene's waters' and ions' own colours: coloring waters / ions)
        if (ic && KK[r] === G.ION) c = ic;
        put(r, c);
      }
      // the layers in order: a colour, then lighten / darken ... and carbons over what is there, unless a later layer's
      // colour or scheme covers the residue (lastSet: the last colour layer per residue)
      const lastSet = repAt ? Int32Array.from(repAt) : new Int32Array(n).fill(-1);
      const soloLayer = new Set();                       // (colour layers of waters and ions alone: their atoms take the colour)
      L0.forEach((e, i) => { if (!e.color) return;
        const s = select(e.select, e.object), c = hex(e.color);
        let only = true, any = false;
        for (let r = 0; r < n; r++) if (s[r]) { any = true; if (KK[r] !== G.WATER && KK[r] !== G.ION) { only = false; } if (!(repAt && repAt[r] > i)) { put(r, c); if (i > lastSet[r]) lastSet[r] = i; } }
        if (any && only) soloLayer.add(i);
      });
      let carbon = null;
      if (SCo) L0.forEach((e, i) => { if (!e.adjust && !e.carbon) return;
        const s = select(e.select, e.object), h = e.carbon ? hex(e.carbon) : null;
        for (let r = 0; r < n; r++) if (s[r] && lastSet[r] <= i) {     // (<=: a layer's own colour, then its carbons / adjustment)
          if (e.adjust) { const a = SCo.adjust([out[3 * r], out[3 * r + 1], out[3 * r + 2]], e.adjust.op, e.adjust.amount); put(r, a); }
          if (h) { carbon = carbon || new Int32Array(n); carbon[r] = 1 + ((h[0] << 16) | (h[1] << 8) | h[2]); }
        }
      });
      ifaceColours(T, out);
      // the modifier: everything but a part faded toward the background (grey, white); atoms too (atomColours)
      const pre = out.slice();
      lastPre = pre;
      let fade = null;
      if (SCo && col.fade) {
        const f = col.fade, keep = select(f.select, f.object ?? null), bg = effective(sp).bg;
        const vb = viewer && viewer.background, HX = /^#[0-9a-f]{6}$/i;
        const to = f.to === 'white' ? [255, 255, 255] : f.to === 'grey' ? [154, 160, 170] : f.to === 'desaturate' ? 'desaturate'
          : HX.test(bg || '') ? hex(bg) : HX.test(vb || '') ? hex(vb) : [255, 255, 255];
        if (!keep.some(v => v)) warn.add(`fade: ${f.select} names no residue`);
        for (let r = 0; r < n; r++) if (!keep[r]) put(r, SCo.fadeColour([out[3 * r], out[3 * r + 1], out[3 * r + 2]], to, f.amount));
        fade = {keep, amount: f.amount, to};
      }
      // (waters and ions coloured by a layer of waters and ions alone - color solvent blue, color :ZN grey: their atoms
      // take its colour, as they have no carbons to show it; a chain's colour leaves its waters' and ions' by element)
      let solo = null;
      for (let r = 0; r < n; r++) if (soloLayer.has(lastSet[r])) { solo = solo || new Uint8Array(n); solo[r] = 1; }
      lastAtomCols = SCo ? SCo.atomColours(T, {res: pre, coloring: col, carbon, fade, solo, kinds: KK, residueMode: effective(sp).atoms === 'residue'}) : null;
      legendItems = [...key.values()];
      if (naKey) legendItems.push(naKey);                // (the bases' colours: nucleotides coloured by base)
      if (snfgBuilt && snfgBuilt.symbols.length && window.CelerisSNFG)      // the sugars drawn as symbols: their types
        legendItems.push({kind: 'snfg', title: 'Glycans (SNFG)', entries: window.CelerisSNFG.legend(snfgBuilt.symbols.map(x => x.name))});
      return out;
    }
    // the molecular surface's look per residue (per-chain surface controls): its
    // transparency where the surface's residues differ (one value for all: the one transparency of before, the programs'
    // pixels unchanged) and a surface colour of a layer's own (surface_color: the surface alone, the cartoon keeps its
    // colour). Not per chain: the probe, the kind and the grid - one surface map for the scene (studio.py).
    function surfaceLook(f, t0) {
      const L = surfLook, on = f.kind === 'surface' && L;
      let ops = null;
      if (on) {
        let first = null, same = true, tMax = 0;
        for (let r = 0; r < L.on.length; r++) if (L.on[r]) {
          const v = Number.isNaN(L.tr[r]) ? 0 : L.tr[r];
          if (first == null) first = v; else if (v !== first) same = false;
          if (v > tMax) tMax = v;
        }
        if (same && first > 0 && t0 == null) mv.set({surface: 'transparent', transparency: first});   // (a chain's own layer over every surface residue)
        if (!same) {
          ops = new Float32Array(L.on.length).fill(-1);
          for (let r = 0; r < L.on.length; r++) if (L.on[r]) ops[r] = Math.max(0.1, 1 - (Number.isNaN(L.tr[r]) ? 0 : L.tr[r]));
          if (t0 == null || t0 <= 0) mv.set({surface: 'transparent', transparency: tMax});    // (the per-residue opacity is read in the transparent look)
        }
      }
      if (mv.surfaceOpacity) mv.surfaceOpacity(ops);
      if (mv.surfaceColors) mv.surfaceColors(on && L.col ? L.col : null);
    }
    let legendItems = [], lastAtomCols = null, lastPre = null;   // (lastPre: the residues' colours before the fade)        // (lastAtomCols: each atom's colour when the scene sets element / carbon / water colours or a fade)
    // each residue's display (ChimeraX's model, viewspec LAYERED_SINCE, version 10): its cartoon, its atoms (in a style) and its surface,
    // each on or off apart - the object's style gives the start (cartoon: the cartoon, the atoms of ligands, ions and
    // glycans; sticks / ball / spheres: the atoms alone; surface: the surface alone), the layers in order over it:
    // style cartoon = the cartoon with the atoms as the cartoon style's, sticks / ball / spheres = the atoms shown in
    // that style (the cartoon kept: a residue on it shows its side chain, modelview display), hidden = nothing, and a
    // layer's cartoon / atoms / surface true | false each display alone. -> {atoms: modelview codes (0 the cartoon
    // style's own, 1 - 3 the atoms in a style, 4 none), cart: 1 = cartoon drawn}
    let wiScale = null;                               // (the waters' and ions' radius factors: radiusScale)
    function reps(T) {
      const R = T.residues, n = R.key.length, out = new Uint8Array(n), cart = new Uint8Array(n), astyle = new Uint8Array(n).fill(1), objs = sp.objects;
      for (let r = 0; r < n; r++) {
        const o = objs[R.obj[r]] || {}, st = o.style || 'cartoon';
        if (!o.visible) { out[r] = 4; continue; }
        if (st === 'cartoon') { cart[r] = 1; continue; }
        out[r] = REP[st] || 4;
        if (out[r] < 4) astyle[r] = out[r];
      }
      const hiddenObj = r => !(objs[R.obj[r]] || {}).visible, off = new Uint8Array(n), noSurf = new Uint8Array(n);
      const surfRep = new Uint8Array(n);                 // residues a surface layer covers
      // (each residue's surface transparency: its surface-style object's, then the layers'; NaN = none of its own)
      const sTr = new Float32Array(n).fill(NaN); let sCol = null;
      for (let r = 0; r < n; r++) { const o = objs[R.obj[r]] || {}; if (o.style === 'surface' && o.transparency != null) sTr[r] = o.transparency; }
      snfgOn = new Uint8Array(n);                         // sugars drawn as symbols: 1 alone (linked by sticks), 2 in their sticks
      if ((STUDIO_MODES[presetKey(sp.render_mode)] || {}).glycans === 'snfg') {   // (a preset's: its glycans as symbols, the scene's layers over it)
        const K = kindsOf(T);
        for (let r = 0; r < n; r++) {           // (a model drawn in a style of its own - sticks, spheres, surface - keeps it)
          const o = objs[R.obj[r]] || {};
          if (K.sugar[r] && !hiddenObj(r) && (o.style || 'cartoon') === 'cartoon') { snfgOn[r] = 1; out[r] = 4; }
        }
      }
      // the scene's waters and ions (coloring waters / ions, studiocolour.js): shown, hidden, near a part, in a style -
      // before the layers, which go over them
      const WI = SCOL() ? SCOL().waterIonDisplay(T, sp.coloring, kindsOf(T).k, select, within) : null;
      wiScale = WI ? WI.scale : null;
      if (WI) for (let r = 0; r < n; r++) if (WI.code[r] >= 0 && !hiddenObj(r)) { out[r] = WI.code[r]; if (WI.code[r] > 0 && WI.code[r] < 4) astyle[r] = WI.code[r]; }
      for (const e of sp.reps || []) {
        if (e.style === 'keep' && e.cartoon == null && e.atoms == null && e.surface == null && e.transparency == null && !e.surface_color) continue;   // (a colour alone: the style stays)
        const s = select(e.select, e.object), each = fn => { for (let r = 0; r < n; r++) if (s[r] && !hiddenObj(r)) fn(r); };
        if (e.style === 'surface') each(r => { surfRep[r] = 1; noSurf[r] = 0; });
        else if (e.style === 'snfg' || e.style === 'snfg_sticks') {
          const K = kindsOf(T);
          each(r => { if (K.sugar[r]) { snfgOn[r] = e.style === 'snfg' ? 1 : 2; out[r] = e.style === 'snfg' ? 4 : 1; off[r] = 0; } });
        } else if (e.style === 'hidden') each(r => { out[r] = 4; cart[r] = 0; off[r] = 1; snfgOn[r] = 0; });
        else if (e.style === 'cartoon') each(r => { cart[r] = 1; out[r] = 0; off[r] = 0; snfgOn[r] = 0; });
        else if (e.style && e.style !== 'keep') { const v = REP[e.style] ?? 1; each(r => { out[r] = v; astyle[r] = v; off[r] = 0; snfgOn[r] = 0; }); }
        if (e.cartoon != null) each(r => { cart[r] = e.cartoon ? 1 : 0; if (e.cartoon) off[r] = 0; });
        if (e.atoms != null) each(r => { out[r] = e.atoms ? astyle[r] : 4; if (e.atoms) { off[r] = 0; snfgOn[r] = 0; } });
        // (a hidden layer's own surface key does not show it: a chain row's shown false hides its surface too, and shown
        // true brings it back - no layer before studio-surf had both)
        if (e.surface != null && e.style !== 'hidden') each(r => { surfRep[r] = e.surface ? 1 : 0; noSurf[r] = e.surface ? 0 : 1; if (e.surface) off[r] = 0; });
        // the surface's look per residue (studio-surf): a layer's transparency (a surface layer's, or one that draws no
        // atoms in a style: a chain's own layer) and its surface colour, the later layer over the earlier
        if (e.transparency != null && (!e.style || e.style === 'keep' || e.style === 'surface' || e.surface === true)) each(r => { sTr[r] = e.transparency; });
        if (e.surface_color) { const c = hex(e.surface_color); each(r => { sCol = sCol || new Int32Array(n); sCol[r] = 1 + ((c[0] << 16) | (c[1] << 8) | c[2]); }); }
      }
      ifaceContext(T, out, off, cart);
      // what is drawn at all (framing): atoms in a style, a polymer's cartoon, or under a visible molecular surface; the
      // surface's residues (a surface-style object less its hidden selections: the surface is cut to them by a zone)
      seen = new Uint8Array(n); surfaceOf = new Uint8Array(n);
      let cut = false;
      const K = kindsOf(T).k, poly = r => K[r] === G.PROTEIN || K[r] === G.NUCLEIC;
      const anySurfObj = objs.some(o => o.type === 'model' && o.visible && o.style === 'surface'), anyRep = surfRep.some(x => x);
      // (a surface layer later hidden on all its residues: the server still makes the surface - studio.py surf_rep - so it
      // is cut to none, not drawn whole)
      const anyLayer = (sp.reps || []).some(e => e.style === 'surface' || e.surface === true);
      for (let r = 0; r < n; r++) {
        const o = objs[R.obj[r]] || {}, surf = o.visible && o.style === 'surface' && !noSurf[r];
        if ((surf || surfRep[r]) && !off[r]) surfaceOf[r] = 1;
        if (o.visible && o.style === 'surface' && (off[r] || noSurf[r])) cut = true;
        seen[r] = o.visible && !off[r] && (out[r] !== 4 || (cart[r] && poly(r)) || surf || surfRep[r] || snfgOn[r]) ? 1 : 0;
      }
      if ((anyRep || anyLayer) && (!anySurfObj || surfaceOf.some((x, r) => !x && objs[R.obj[r]] && objs[R.obj[r]].visible))) cut = true;   // (the surface cut to its layers)
      // the surface's residues (cut or not) with their transparency and own colour: surfaceLook
      surfLook = {tr: sTr, col: sCol, on: Uint8Array.from(surfaceOf)};
      if (!cut) surfaceOf = null;
      const f = rs.interface, fi = sp.interface;
      let keep = null;
      if (f && fi && fi.residues) for (const x of f.residues) {
        const r = resIdx.get(f.object + '|' + x.key);
        if (r != null && out[r] === 0) { out[r] = astyle[r]; if (fi.full_residues) cart[r] = 0; }   // (full_residues: a scene before version 12, the cartoon cut there)
      }
      // an interface bond to a backbone atom (an H-bond of a main-chain N or O): that residue's backbone drawn over the
      // cartoon, and the residue shown, so the bond's line ends on a drawn atom (not inside the tube)
      if (f && fi && (fi.bonds !== false) && f.bonds && T.name) {
        const BB = new Set(['N', 'CA', 'C', 'O', 'OXT']);
        for (const b of f.bonds) for (const a of [b.t1, b.t2]) {
          if (a == null || a < 0 || a >= T.n_atoms) continue;
          const r = T.res[a]; if (r == null || r < 0) continue;
          if (out[r] === 0) out[r] = astyle[r];
          if (BB.has(String(T.name[a]).trim().toUpperCase())) { keep = keep || new Uint8Array(n); keep[r] = 1; }
        }
      }
      // the atoms of the analyses' bonds and contacts (reveal) and of the roving detail: their residues drawn in atoms
      const anAt = (anl ? anl.reveal() : []).concat(detailAtoms());
      if (anAt.length && T.name) {
        const BB = new Set(['N', 'CA', 'C', 'O', 'OXT']);
        for (const a of anAt) {
          if (a == null || a < 0 || a >= T.n_atoms) continue;
          const r = T.res[a]; if (r == null || r < 0 || hiddenObj(r)) continue;
          if (out[r] === 0) out[r] = astyle[r];
          if (BB.has(String(T.name[a]).trim().toUpperCase())) { keep = keep || new Uint8Array(n); keep[r] = 1; }
        }
      }
      return {atoms: out, cart, keep};
    }

    // the nucleotides (modelview nucleotides): per residue its style, shape, colour and slab thickness - the scene's
    // (nucleotide_style), a model's own (objects[i].nucleotides), then the layers (spec nucleotides, later over earlier);
    // colour base: by its base (modelgeom BASE_COLORS, in the colour key), model: the residue's own, or a colour
    let naKey = null;
    function nucleotideStyles(T, E) {
      const R = T.residues, n = R.key.length, objs = sp.objects, K = kindsOf(T);
      if (!K.k.some(k => k === G.NUCLEIC)) { naKey = null; return null; }
      const style = new Array(n), shape = new Array(n), color = new Array(n), thick = new Float32Array(n);
      for (let r = 0; r < n; r++) {
        const d = (objs[R.obj[r]] || {}).nucleotides || {};
        style[r] = d.style || E.nucleotides; shape[r] = d.shape || 'box'; color[r] = d.color || 'model'; thick[r] = d.thickness || 1.0;
      }
      for (const e of sp.nucleotides || []) {
        const s = select(e.select, e.object);
        for (let r = 0; r < n; r++) if (s[r]) {
          if (e.style) style[r] = e.style; if (e.shape) shape[r] = e.shape; if (e.color) color[r] = e.color; if (e.thickness) thick[r] = e.thickness;
        }
      }
      const codes = new Uint8Array(n), cols = new Uint8Array(4 * n), NT = G.nucleotides(T, K.k), BC = G.baseColours(T, NT), used = new Set();
      for (let r = 0; r < n; r++) {
        if (K.k[r] !== G.NUCLEIC) continue;
        codes[r] = G.NA_STYLE[naView(style[r], shape[r], E)] || 0;
        const c = color[r];
        if (c === 'base' && BC[4 * r + 3]) { cols.set(BC.subarray(4 * r, 4 * r + 4), 4 * r); const k = NT.of[r]; if (k >= 0) used.add(NT.base[k]); }
        else if (/^#[0-9a-fA-F]{6}$/.test(c)) { const h = hex(c); cols[4 * r] = h[0]; cols[4 * r + 1] = h[1]; cols[4 * r + 2] = h[2]; cols[4 * r + 3] = 255; }
      }
      const shown = codes.some((c, r) => K.k[r] === G.NUCLEIC && ![G.NA_STYLE.sticks, G.NA_STYLE.rungs, G.NA_STYLE.off].includes(c));
      naKey = used.size && shown ? {kind: 'snfg', title: 'Bases', entries: [...used].sort((a, b) => a - b).map(b => ({name: G.BASE[b] === 'R' ? 'purine' : G.BASE[b] === 'Y' ? 'pyrimidine' : G.BASE[b], color: G.BASE_COLORS[G.BASE[b]], shape: 'cube'}))} : null;
      return {styles: codes, colors: cols, thick};
    }

    // the sugars drawn as 3D-SNFG symbols (snfg layers): the shapes, their links (overlays: sticks between the symbols and
    // to the protein) and the colour key's sugar types
    let snfgOn = null, snfgBuilt = null, lastCols = null;     // (lastCols: each residue's colour as drawn, 3 bytes)
    // the model view's one list of shapes: the SNFG symbols and the annotations' (web/studioannot.js), joined
    let snfgMesh = null, annMesh = null, cellMeshes = null, cellKey = '';
    function pushShapes() {
      const parts = [snfgMesh, annMesh, cellMeshes].filter(m => m && m.pos && m.pos.length);
      if (!parts.length) { mv.setShapes(null); return; }
      if (parts.length === 1) { mv.setShapes(parts[0]); return; }
      const cat = (k, C) => { const o = new C(parts.reduce((n, m) => n + m[k].length, 0)); let at = 0; for (const m of parts) { o.set(m[k], at); at += m[k].length; } return o; };
      mv.setShapes({pos: cat('pos', Float32Array), nrm: cat('nrm', Float32Array), col: cat('col', Uint8Array), res: cat('res', Float32Array)});
    }
    // annotations and measurements (spec annotations: web/studioannot.js): resolved against the trace at each restyle,
    // their shapes made again only when their definitions or the atoms change; values and dashed lines over the view
    let annRes = null, annKey = '', annMv = null;
    // hydrogen bonds, contacts, clashes and areas (spec analysis: web/studioanalysis.js asks the server for each at a
    // restyle - answered requests are not sent again - and a result draws the scene again): lines in overlays(), their
    // residues' atoms in reps()
    let anl = null, anlSoon = 0;
    function analysisRunner() {
      const N = window.CelerisStudioAnalysis; if (!N || !opt.api) return null;
      if (!anl) anl = N.runner({api: opt.api, spec: () => sp, trace: () => mv && mv.trace, select: t => select(t),
        changed: () => { if (anlSoon) return; anlSoon = setTimeout(() => { anlSoon = 0; if (rs && mv && sp && rs.frame.kind !== 'placement') { style(rs, false); viewer.redraw(); } if (opt.onAnalysis) opt.onAnalysis(); }, 0); }});
      return anl;
    }
    function annotations(T, warn) {
      const A = window.CelerisStudioAnnot, list = sp.annotations || [];
      if (!A || !mv.setShapes) { annRes = null; return; }
      if (!traceIds.has(T)) traceIds.set(T, ++traceN);
      annRes = list.length ? A.resolve(list, {T, select, atomOf}) : null;
      for (const w of (annRes && annRes.warnings) || []) warn.add(w);
      const key = traceIds.get(T) + '|' + (T.xyzRev || 0) + '|' + JSON.stringify(list);
      if (key === annKey && annMv === mv) return;
      annKey = key; annMv = mv;
      annMesh = annRes ? A.mesh(annRes, {T}) : null;
      pushShapes();
    }
    // the unit cells shown (objects[i].cell: the resolved crystal's corners, A) as thin edges among the shapes
    function cellShapes(T) {
      const Y = SYM(); if (!Y || !mv.setShapes) return;
      const list = sp.objects.map((o, k) => (o.type === 'model' && o.cell && o.visible !== false && rs && rs.objects && rs.objects[k]
        && rs.objects[k].crystal && rs.objects[k].crystal.corners ? rs.objects[k].crystal.corners : null)).filter(Boolean);
      if (!traceIds.has(T)) traceIds.set(T, ++traceN);
      const key = traceIds.get(T) + '|' + JSON.stringify(list);
      if (key === cellKey) return;
      cellKey = key;
      const ms = list.map(c => Y.cellMesh(c, T)).filter(Boolean);
      const cat = (k, C) => { const o = new C(ms.reduce((n, m) => n + m[k].length, 0)); let at = 0; for (const m of ms) { o.set(m[k], at); at += m[k].length; } return o; };
      cellMeshes = ms.length ? {pos: cat('pos', Float32Array), nrm: cat('nrm', Float32Array), col: cat('col', Uint8Array), res: cat('res', Float32Array)} : null;
      pushShapes();
    }
    function paintAnnotations(g, W, H, scale = 1) {
      const A = window.CelerisStudioAnnot;
      if (!A || !annRes || !mv || !viewer || !viewer.head) return 0;
      const T = mv.trace, ap = T.apix || 1, o = T.origin || [0, 0, 0], {s: vs, o: vo} = G.voxToBox(viewer.head);
      const VG = window.CelerisV3Geom, cam = viewer.camera(), rect = {x: 0, y: 0, w: W, h: H};
      return A.paint(g, annRes, p => VG.project(cam, [0, 1, 2].map(k => (p[k] - o[k]) / ap * vs[k] + vo[k]), rect), scale, W, H);
    }
    function glycanSymbols(T) {
      const SN = window.CelerisSNFG;
      if (!SN || !mv.setShapes) return;
      const list = []; if (snfgOn) for (let r = 0; r < snfgOn.length; r++) if (snfgOn[r]) list.push(r);
      const key = list.join(',') + '|' + (snfgOn ? [...snfgOn].filter(x => x === 2).length : 0) + '|' + (T.xyzRev || 0);
      if (snfgBuilt && snfgBuilt.key === key && snfgBuilt.T === T) return;
      if (!list.length) { snfgMesh = null; pushShapes(); snfgBuilt = {key, T, symbols: [], links: []}; return; }
      // in their sticks the symbols are smaller (the ring and its bonds stay readable)
      const alone = list.filter(r => snfgOn[r] === 1), inSticks = list.filter(r => snfgOn[r] === 2);
      const a = SN.build(T, alone, {size: 1.75}), b = SN.build(T, inSticks, {size: 1.05});
      const cat = (x, y, C) => { const o = new C(x.length + y.length); o.set(x, 0); o.set(y, x.length); return o; };
      snfgMesh = {pos: cat(a.pos, b.pos, Float32Array), nrm: cat(a.nrm, b.nrm, Float32Array), col: cat(a.col, b.col, Uint8Array), res: cat(a.res, b.res, Float32Array)};
      pushShapes();
      const centre = new Map([...a.symbols, ...b.symbols].map(x => [x.r, x.centre]));
      snfgBuilt = {key, T, symbols: [...a.symbols, ...b.symbols], links: alone.length ? SN.links(T, alone).filter(([r1, r2]) => snfgOn[r1] === 1 || snfgOn[r2] === 1)
        .map(([r1, r2, a1, a2]) => [centre.get(r1) || [T.xyz[3 * a1], T.xyz[3 * a1 + 1], T.xyz[3 * a1 + 2]], centre.get(r2) || [T.xyz[3 * a2], T.xyz[3 * a2 + 1], T.xyz[3 * a2 + 2]]]) : []};
    }

    // ---------------------------------------------------------------- the chosen interface: its sides, context, labels
    // (spec interface: context, side_colors, labels - web/studioiflabels.js). Its residues by the server's keys in its
    // object; each side's molecules from the interface's labels (a chain id, joined chains 'H+L', a ligand '[ATP]A:401')
    let ifMemo = null;
    function ifaceRes(T) {
      const f = rs && rs.interface, fi = sp && sp.interface; if (!f || !fi || !resIdx) return null;
      if (ifMemo && ifMemo.f === f && ifMemo.T === T && ifMemo.a === fi.a && ifMemo.b === fi.b) return ifMemo;
      const R = T.residues, n = R.key.length, inIf = new Uint8Array(n), side = new Uint8Array(n), mol = new Uint8Array(n);
      for (const x of f.residues || []) { const r = resIdx.get(f.object + '|' + x.key); if (r != null) { inIf[r] = 1; side[r] = x.side; } }
      for (const b of f.bonds || []) for (const t of [b.t1, b.t2]) if (t >= 0 && t < T.n_atoms) inIf[T.res[t]] = 1;
      const sideDef = lab => { const m = /^\[([^\]]+)\]([^:]+):(.+)$/.exec(String(lab)); return m ? {key: `${m[2]}:${m[3]}:${m[1]}`} : {chains: new Set(String(lab).split('+').map(c => c.trim()))}; };
      const S = [sideDef(fi.a), sideDef(fi.b)], ch0 = R.chain0 || R.chain;
      for (let r = 0; r < n; r++) {
        if (R.obj[r] !== f.object) continue;
        let k = S.findIndex(d => d.key && d.key === R.key[r]);
        if (k < 0) k = S.findIndex(d => d.chains && d.chains.has(ch0[r]));
        mol[r] = k + 1;
      }
      ifMemo = {f, T, a: fi.a, b: fi.b, inIf, side, mol};
      return ifMemo;
    }
    // the rest of the model about the interface: hidden or as cartoon (its residues stay in sticks)
    function ifaceContext(T, out, off, cart) {
      const fc = sp.interface && sp.interface.context;
      if (fc !== 'hide' && fc !== 'cartoon') return;
      const ir = ifaceRes(T); if (!ir) return;
      const R = T.residues, objs = sp.objects;
      for (let r = 0; r < R.key.length; r++) {
        if (R.obj[r] !== ir.f.object || ir.inIf[r] || !(objs[R.obj[r]] || {}).visible) continue;
        // (the layered display: the cartoon apart from the atoms - hide: neither; cartoon: the cartoon alone)
        if (fc === 'hide') { out[r] = 4; off[r] = 1; if (cart) cart[r] = 0; } else { out[r] = 0; if (cart) cart[r] = 1; }
        if (snfgOn) snfgOn[r] = 0;
      }
    }
    // each side's molecules in their colour (the rest faded or greyed: the colour fade, coloring.fade select interface -
    // viewspec reads an interface.context fade | grey as it)
    function ifaceColours(T, out) {
      const fi = sp.interface; if (!fi || !fi.side_colors) return;
      const ir = ifaceRes(T); if (!ir) return;
      const n = T.residues.key.length, sc = fi.side_colors.map(hex);
      for (let r = 0; r < n; r++) {
        if (T.residues.obj[r] !== ir.f.object || !ir.mol[r]) continue;
        const c = sc[ir.mol[r] - 1]; out[3 * r] = c[0]; out[3 * r + 1] = c[1]; out[3 * r + 2] = c[2];
      }
    }
    // the labels' anchors (trace voxels): a residue's side chain's centre when it is drawn in atoms (else its C-alpha),
    // an atom itself; with each label's look resolved (studioiflabels items + the labels' settings + its edits)
    let ifLab = null, ifBoxes = [], ifMove = null;
    const IF_SIDES = ['#2f6fd6', '#d9622b'];        // (labels coloured by side without side colours of the scene)
    const BACKBONE = new Set(['N', 'CA', 'C', 'O', 'OXT']);
    function ifaceLabels(T, warn) {
      ifLab = null;
      const FL = window.CelerisStudioIfLabels, fi = sp.interface, f = rs && rs.interface;
      if (!FL || !fi || !f || !fi.labels || fi.labels.on === false || !resIdx) return;
      const L = Object.assign({}, FL.DEFAULTS, fi.labels), list = FL.items(f, L);
      const items = labItems(T, f, L, k => resIdx.get(f.object + '|' + k), fi.side_colors);
      // (the interface's atoms: labels keep off them where they can - out of a dense site, with leaders)
      const ir = ifaceRes(T), atoms = [];
      if (ir) for (let i = 0; i < T.n_atoms; i++) if (ir.inIf[T.res[i]] && lastRep && lastRep[T.res[i]] >= 1 && lastRep[T.res[i]] <= 3) atoms.push(i);
      const stepA = Math.max(1, Math.ceil(atoms.length / 1500));
      const lengths = fi.lengths !== false && sp.distance_labels !== false;
      ifLab = {items, atoms: atoms.filter((_, k) => k % stepA === 0), leaders: L.leaders !== false,
        bonds: (fi.bonds !== false ? f.bonds : []).map(bb => bondDraw(bb, {lengths, lsize: 0.85 * L.size}))};
      if (list.length && !items.length) warn.add('interface labels: none of the residues is drawn');
    }
    // the labels painted at W x H px (scale: px per view px - an export's), the interface's bonds and lengths with them
    const paintIfLabels = (g, W, H, scale = 1, tscale = 1) => paintLab(ifLab, g, W, H, scale, tscale, ifMove);
    const vstHidden = () => !!(viewer && viewer.state && viewer.state.hideLabels);   // (labels hidden: Shift + V)
    function residueColour(r) { if (!lastCols || r < 0 || 3 * r + 2 >= lastCols.length) return null; return '#' + [0, 1, 2].map(i => lastCols[3 * r + i].toString(16).padStart(2, '0')).join(''); }

    // ---------------------------------------------------------------- labels, distances, the interface's bonds
    function overlays(warn) {
      const T = mv.trace, R = T.residues, extra = [], dashes = [];
      for (const e of sp.labels || []) {
        const s = select(e.select, e.object), col = e.color || '#FFFFFF';
        const rr = []; for (let r = 0; r < s.length; r++) if (s[r]) rr.push(r);
        if (!rr.length) { warn.add(`label ${e.select}: nothing selected`); continue; }
        const chainOnly = /^(#\d+\/)?[A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?$/.test(String(e.select).trim()) && !/^(all|protein|nucleic|ligands?|waters?)$/i.test(String(e.select).trim());
        if (chainOnly || rr.length > 200) {
          const atoms = []; for (let i = 0; i < T.n_atoms; i++) if (s[T.res[i]]) atoms.push(i);
          extra.push({xyz: centroid(atoms), color: col, label: e.text || (chainOnly ? R.chain[rr[0]] : e.select)});
          continue;
        }
        for (const r of rr) {
          const a = caOf[r] >= 0 ? caOf[r] : -1;
          let p = a >= 0 ? [T.xyz[3 * a], T.xyz[3 * a + 1], T.xyz[3 * a + 2]] : null;
          if (!p) { const at = []; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r) at.push(i); p = centroid(at); }
          const nm = String(R.name[r] || ''), lab = e.text || `${nm.charAt(0)}${nm.slice(1).toLowerCase()} ${R.num[r]}`;
          if (p) extra.push({xyz: p, color: col, label: lab});
        }
      }
      for (const d of sp.distances || []) {
        const a = atomOf(d.a), b = atomOf(d.b);
        if (a < 0 || b < 0) { warn.add(`distance ${d.a} - ${d.b}: no such atom${a < 0 && b < 0 ? 's' : ''}`); continue; }
        dashes.push({a, b, color: d.color || BOND.distance, dash: [5, 4], label: dist(a, b).toFixed(1) + ' Å'});
      }
      const f = rs.interface, fi = sp.interface;
      ifaceLabels(T, warn);
      if (f && fi && fi.bonds && !ifLab) {                // (with labels: the bonds are drawn on the labels' layer)
        const pairs = new Map();
        for (const b of f.bonds) {
          const k = Math.min(b.t1, b.t2) + '-' + Math.max(b.t1, b.t2), was = pairs.get(k);
          if (!was || b.kind === 'salt_bridge') pairs.set(k, b);
        }
        for (const b of pairs.values()) dashes.push({a: b.t1, b: b.t2, color: BOND[b.kind] || '#FFFFFF', dash: b.kind === 'salt_bridge' ? [6, 3] : [3, 3], width: 2,
          label: fi.lengths === false ? false : b.d.toFixed(1) + ' Å'});
      }
      // the analyses' lines (web/studioanalysis.js) and the roving detail's; the residues they label (paintResLabels)
      // (drawn with the residue labels in one overlap-free layout: paintResLabels, as the interface's)
      bondLab = buildBondLab(T);
      if (snfgBuilt) for (const [p, q] of snfgBuilt.links) extra.push({xyz: [...p, ...q], color: '#8a8f99'});   // (glycan links: sticks between symbols)
      mv.extra(extra);
      mv.overlay({dashes, labels: sp.distance_labels !== false});
      overlayN = extra.length + dashes.length;          // (snapshot: the labels' layer composited only when it has any)
    }
    function dist(a, b) {
      const T = mv.trace, X = T.xyz;
      return Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]) * (T.apix || 1);
    }

    // ---------------------------------------------------------------- the frame (volume) and the trace
    // the map tools' fields and regions (studiomaps.js) in: up to 60 s (a scene's apply and restyle wait, so an export
    // or cel.render has the colours)
    // (a draw is ready when the map tools' fields and segmentation and the other maps' meshes have come: an export or a
    // movie frame taken before held the first map alone)
    async function mapsReady() {
      const MP = window.CelerisStudioMaps;
      if (MP && MP.pending && viewer) for (let k = 0; k < 600 && MP.pending(viewer); k++) await sleep(100);
      for (let k = 0; k < 600 && [...ovl.values()].some(e => e.pending); k++) await sleep(100);
    }
    // a map's display filter as one B (A^2): its sharpen plus its blur's Gaussian (sigma s: B = 8 pi^2 s^2)
    const bfacOf = fo => +(((fo && fo.sharpen) || 0) + 8 * Math.PI * Math.PI * (((fo && fo.blur) || 0) ** 2)).toFixed(2);
    // the colour key's items of the drawn map's colouring (studiomaps.js keyItems: by 'map-...', or its regions) in place
    function mapKey(fo) {
      const MP = window.CelerisStudioMaps; if (!MP || !viewer) return;
      legendItems = legendItems.filter(it => !String(it.by || '').startsWith('map-') && !it.mapRegions).concat(MP.keyItems({viewer, sp, fo}).map(it => (it.kind === 'swatches' ? Object.assign({mapRegions: true}, it) : it)));
    }
    // the drawn map's own settings over the scene's (viewspec MAP_OWN: size, dust, smooth, its colouring, mask, filter)
    function mapOpts(f, fo) {
      fo = fo || {};
      const own = (k, d) => fo[k] != null ? fo[k] : sp[k] != null ? sp[k] : d;
      const by = fo.color_by || (sp.localres || sp.style === 'localres' ? 'localres' : 'single');
      const color = by === 'localres' ? f.localres || '' : by === 'map' ? f.color_map || '' : '';
      return {size: own('size', 256), dust: own('dust', true), smooth: own('smooth', 'auto'), by, color,
              mask: fo.mask && f.mask ? f.mask : '', bfac: bfacOf(fo), lowpass: fo.lowpass || 0};
    }
    // a placement (studio.py resolve_placement): the viewer with its tomogram and placescene.js (studioplace.js), alone
    async function loadPlacement(r) {
      const f = r.frame;
      if (!viewer || !place) {
        freshCanvas();
        viewer = V.create(canvas, {bg: (sp.colors && sp.colors.bg) || '#ffffff'});
        gizHook = null; rovHook = null; detHook = null; hookOver();
        place = window.CelerisStudioPlace.create(viewer, canvas, {url: opt.url, onStatus: status});
        canvas.addEventListener('pointerdown', e => { placeDown = [e.clientX, e.clientY]; });
        canvas.addEventListener('pointerup', e => {
          if (!placeDown || Math.hypot(e.clientX - placeDown[0], e.clientY - placeDown[1]) > 4 || !place) return;
          const hit = place.pick(e.clientX, e.clientY);
          if (opt.onPick) opt.onPick({placement: hit, event: e});
        });
      }
      const fresh = await place.load(f, sp.objects[f.object]);
      frameUrl = 'placement:' + f.job + '|' + f.unit;
      return fresh;
    }
    let placeDown = null;
    // the drawn volume's payload address: a map with its own settings (load size, dust, smoothing, colouring, mask,
    // display filter), or the models' molecular surface; with dust hidden, judged at the level drawn (dustPart)
    function volumeUrl(r) { const b = volumeBase(r); return b + dustPart(r, b); }
    // A map's dust was hidden as at its clean level whatever level was drawn: drawn lower, the surface was cut where
    // that level's body ended (straight faces); drawn higher, the specks that come apart from the body stayed. Once the
    // map's payload at the clean level is known (baseInfo: its level, range and rms), a level drawn elsewhere asks for
    // the payload with dust judged at that level (gallery.volume_payload dust_level). A {sigma} level stays the rms
    // of that first payload (sigmaRms), so it means what it did and the second payload does not move it.
    const baseInfo = new Map();
    function drawnLevelOf(f, fo, B) {
      const L = fo && fo.level, dflt = f.contour != null ? f.contour : B.level;
      return L === 'default' || L == null ? dflt : typeof L === 'number' ? L : L.sigma != null ? L.sigma * B.rms : dflt;
    }
    function dustPart(r, base) {
      const f = r.frame, fo = f.kind === 'map' ? sp.objects[f.object] : null, B = baseInfo.get(base);
      if (!fo || !B || !mapOpts(f, fo).dust) return '';
      const lv = drawnLevelOf(f, fo, B);
      if (!Number.isFinite(lv) || Math.abs(lv - B.level) <= 0.4 * (B.max - B.min) / 255) return '';   // (< half a byte step)
      return '&dust_level=' + Number(lv.toPrecision(6));
    }
    function sigmaRms() {
      const hd = viewer.head, B = frameBase && baseInfo.get(frameBase);
      return B ? B.rms : rmsOf(viewer.state.data0 || viewer.state.data, hd.min, hd.max);
    }
    function volumeBase(r) {
      const f = r.frame, size = sp.size || 256, mo = f.kind === 'map' ? mapOpts(f, sp.objects[f.object]) : null;
      return f.kind === 'map'
        ? opt.url(`/api/project/volume?path=${encodeURIComponent(f.path)}&size=${mo.size}&dust=${mo.dust ? 1 : 0}&smooth=${mo.smooth === 'auto' ? -1 : mo.smooth ? 1 : 0}`
          + (mo.color ? '&color=' + encodeURIComponent(mo.color) : '') + (mo.mask ? '&mask=' + encodeURIComponent(mo.mask) : '')
          + (mo.bfac ? '&bfac=' + mo.bfac : '') + (mo.lowpass ? '&lowpass=' + mo.lowpass : ''))
        : opt.url(`/api/project/studio/volume?key=${encodeURIComponent(f.key)}&size=${f.size || Math.min(size, 256)}`);
    }
    async function load(r) {
      if (r.frame.kind === 'placement') return loadPlacement(r);
      if (place) freshCanvas();                       // (a scene of models and maps after a placement: a new viewer)
      const f = r.frame;
      // maps alone, several shown: a model view with no atoms draws the others as meshes over the first (mapOverlays)
      if (!r.trace && f.kind === 'map' && (f.overlays || []).length) {
        const per = ['key', 'chain', 'name', 'num', 'b', 'entity', 'hydro', 'charge', 'cons', 'q', 'cc', 'chain0', 'obj'];
        r.trace = {map: f.path, apix: f.apix, origin: f.origin, n_atoms: 0, xyz: [], element: [], name: [], res: [], ca: [], bonds: [],
                   residues: Object.fromEntries(per.map(k => [k, []])), empty: true};
      }
      const url = volumeUrl(r);
      // (a model's copies: their key - another centre or operator set is another trace with the same counts)
      const tkey = r.trace ? JSON.stringify([r.ranges, f.apix, f.origin, r.objects.filter(o => o.type === 'model').map(o => o.path + (o.copies ? '|' + o.copies.key : ''))]) : '';
      // a morph's maps (spec.morph.maps, the drawn map among them): every one on the drawn map's grid as a motion's frames
      // (/api/project/compare frames=1, volume.js loadFrames), crossfaded with the morph's position (morphFrame)
      const mm = f.kind === 'map' && sp.morph && (sp.morph.maps || []).length >= 2 && sp.morph.maps.includes(f.object)
        ? sp.morph.maps.map(k => (r.objects[k] && r.objects[k].type === 'map' ? r.objects[k].path : null)) : null;
      const mo = mm ? mapOpts(f, sp.objects[f.object]) : null;     // (the drawn map's load size and dust, as volumeUrl)
      const furl = mm && mm.every(Boolean) ? opt.url(`/api/project/compare?paths=${encodeURIComponent(mm.join('\n'))}&frames=1&size=${mo.size}&dust=${mo.dust ? 1 : 0}`) : '';
      let fresh = false;
      if (!viewer || url !== frameUrl || furl !== framesOf) {
        if (!viewer || !r.trace !== !mv) {
          freshCanvas();
          viewer = V.create(canvas, {bg: (sp.colors && sp.colors.bg) || '#000000'});   // (the scene's background while it loads)
          gizHook = null; rovHook = null; detHook = null; hookOver();
        }
        status('loading the volume…');
        if (furl) { try { await viewer.loadFrames(furl); } catch (e) { status(`the morph's maps: ${e.message}`); await viewer.load(url); } }
        else await viewer.load(url);
        frameUrl = url; framesOf = furl; fresh = true;
        const base = volumeBase(r);
        frameBase = f.kind === 'map' ? base : '';
        if (f.kind === 'map' && !furl && url === base && viewer.head) {      // (each plain load: the map file may be new)
          const hd = viewer.head;
          baseInfo.set(base, {level: hd.level, min: hd.min, max: hd.max, rms: rmsOf(viewer.state.data, hd.min, hd.max)});
          const u2 = volumeUrl(r);                     // (dust judged at the level drawn, when it is not the clean one)
          if (u2 !== url) { await viewer.load(u2); frameUrl = u2; }
        }
      }
      if (r.trace && (!mv || tkey !== traceKey)) {
        if (r.trace.residues && r.trace.residues.b && !r.trace.residues.b.some(x => x != null)) delete r.trace.residues.b;
        if (!mv) mv = window.CelerisModelView.attach(viewer, canvas, r.trace, {
          onPick: (res, e) => opt.onPick && opt.onPick({residue: res, atom: mv.atomAt(e.clientX, e.clientY), event: e}),
          // a double-click: the page's (the Studio selects the residue's chain); a middle click centres (and the page's
          // onCentred: a focus fog follows it)
          onCentre: (res, e) => {
            if (e && e.type === 'dblclick' && opt.onDouble) return opt.onDouble(res, e);
            if (det && opt.onMiddle && opt.onMiddle(res, e)) return null;
            mv.centre(res);
            if (opt.onCentred && res != null && res >= 0) opt.onCentred(res);
            return null;
          }});
        else mv.setTrace(r.trace);
        traceKey = tkey; fresh = true;
        if (det) { det = null; detRes = null; detPairs = []; detCentre = -1; detSeq++; if (detHook) { detHook(); detHook = null; } }   // (new atoms: the roving detail ends)
      } else if (r.trace && mv) {                  // the same atoms: per-residue values may be new (an alignment's conservation)
        const R0 = mv.trace.residues, R1 = r.trace.residues;
        for (const x of ['cons', 'charge', 'hydro', 'q', 'cc']) { if (R1[x]) R0[x] = R1[x]; else delete R0[x]; }
        // ... and their places (a model object's transform: align, move #N / turn #N, fitmap) - before, a transform
        // changed the server's trace only, and the atoms stayed where they were drawn
        const X0 = mv.trace.xyz, X1 = r.trace.xyz, n = mv.trace.n_atoms;
        if (X1 && X1.length === 3 * n) {
          let same = true; for (let i = 0; i < X1.length; i++) if (Math.abs(X0[i] - X1[i]) > 1e-3) { same = false; break; }
          if (!same) {
            if (mv.rigidMove) mv.rigidMove(null);
            mv.moveAtoms(Int32Array.from({length: n}, (_, i) => i), X1, {ribbon: true});
            mv.trace.xyzRev = (mv.trace.xyzRev || 0) + 1;      // (annotations and glycan symbols key on it)
            const H = MH(); if (H && H.rebase) H.rebase(mv.trace, X1);    // (a morph starts from the places drawn now)
          }
        }
      }
      if (mv) statesPlaced.set(mv.trace, shownStates(r));   // (the server's trace: each object at the state it was asked for)
      if (!r.trace && mv) {                          // the models gone, the volume the same: the model view goes too
        try { mv.dispose(); } catch (e) { /* gone */ }
        mv = null; traceKey = ''; resIdx = null;
        viewer.redraw();
      }
      if (mv) indexTrace(mv.trace);
      return fresh;
    }

    // ---------------------------------------------------------------- morphs and fades (web/studiomorph.js, studiomovie.js)
    // ---------------------------------------------------------------- states (multi-model files: web/studiostates.js)
    // rs.states {object: [per state its atoms' places, flat, the trace's units]} (studio.py resolve); the spec's state of
    // each object put on its atoms before the morph, labels and analyses (statePlace), the server asked again only for
    // all states overlaid, a surface or an interface of it (keyOfServer)
    const statesPlaced = new WeakMap();              // trace -> {object: the state its atoms are at}
    const shownStates = r => { const o = {}; (r.objects || []).forEach((e, k) => { if (e.states && e.states.shown !== 'all') o[k] = e.states.shown; }); return o; };
    const stateCount = k => (rs && rs.objects && rs.objects[k] && rs.objects[k].states ? rs.objects[k].states.n : 1);
    function stateWanted(k) {
      const o = sp && sp.objects[k], n = stateCount(k), v = o && o.state;
      return Number.isInteger(v) && v >= 1 ? Math.min(v, n) : 1;
    }
    const stateXyz = (k, s) => { const L = rs && rs.states && rs.states[k]; return L && L[s - 1] ? L[s - 1] : null; };
    function statePlace(T) {
      if (!rs || !rs.states || !mv) return false;
      let at = statesPlaced.get(T); if (!at) statesPlaced.set(T, at = {});
      let moved = false;
      for (const key of Object.keys(rs.states)) {
        const k = +key, g = (rs.ranges || [])[k], s = stateWanted(k), X = stateXyz(k, s);
        if (!g || !X || at[k] === s || X.length !== 3 * g.n_atoms) continue;
        if (mv.rigidMove) mv.rigidMove(null);
        mv.moveAtoms(Int32Array.from({length: g.n_atoms}, (_, i) => g.atom0 + i), Float32Array.from(X), {ribbon: true});
        const H = MH(); if (H && H.rebase) H.rebase(T, X, g.atom0);
        at[k] = s; moved = true;
      }
      if (moved) { T.xyzRev = (T.xyzRev || 0) + 1; if (det) { detAt = null; detKey = ''; setTimeout(() => detailTick(false), 0); } }   // (the roving detail of the state shown: throttled as a moving centre is - 4 a second while states play)
      return moved;
    }
    // a state shown now without a change of the spec (the panel's slider while it is dragged; a live state play draws
    // through stateShow): its atoms moved, the look made again only when something follows the atoms
    function stateShow(k, s) {
      if (!sp || !sp.objects[k] || !mv) return false;
      sp.objects[k].state = s;
      const follows = !!((sp.labels || []).length || (sp.distances || []).length || (sp.annotations || []).length || sp.interface || fades.size || sp.morph || (sp.analysis || []).length || det);
      if (follows) style(rs, false); else statePlace(mv.trace);
      viewer.redraw();
      return true;
    }
    function morphPlace(T, warn) {
      const H = MH(); if (!H || !mv) return null;
      if (H.states) H.states(stateXyz);
      try { return H.place(mv, T, rs.ranges || [], sp.morph || null); }
      catch (e) { warn.add(`morph: ${e.message}`); return null; }
    }
    const fadeOf = (T, r) => (fades.size && fades.has(T.residues.obj[r]) ? fades.get(T.residues.obj[r]) : 1);
    function morphDisplay(rep, T) {
      const H = MH(); if (morphNow && H) rep = H.display(rep, morphNow, T);
      if (fades.size) for (let r = 0; r < rep.atoms.length; r++) if (fadeOf(T, r) < 0.02) { rep.atoms[r] = 4; rep.cart[r] = 0; }
      // (what is drawn, for framing: a hidden target residue or a faded one is not - a morph's second model lies
      // elsewhere until the morph moves it)
      if (seen) for (let r = 0; r < rep.atoms.length && r < seen.length; r++) if (rep.atoms[r] === 4 && !rep.cart[r] && (!surfaceOf || !surfaceOf[r])) seen[r] = 0;
      return rep;
    }
    // the fading residues' colours toward the background: the residues' (carbons and the cartoon) and every other atom's
    // own (its element's, or the scene's atom colour) - lastAtomCols then holds them
    function morphColours(cols, T) {
      const H = MH(), bg = G.hex(viewer.colors.bg || '#000000');
      let out = morphNow && H ? H.colours(cols, morphNow, bg) : cols;
      const alphaOf = r => (morphNow && (morphNow.mine.has(r) || morphNow.ext.has(r)) ? morphNow.alpha[r] : 1) * fadeOf(T, r);
      if (fades.size) {
        out = Uint8Array.from(out);
        for (let r = 0; r < out.length / 3; r++) { const a = fadeOf(T, r); if (a < 0.999) for (let c = 0; c < 3; c++) out[3 * r + c] = Math.round(a * out[3 * r + c] + (1 - a) * bg[c]); }
      }
      let A = null;
      for (let i = 0; i < T.n_atoms; i++) {
        const r = T.res[i], a = alphaOf(r); if (a >= 0.999) continue;
        if (!A) A = lastAtomCols && lastAtomCols.length === 4 * T.n_atoms ? Uint8Array.from(lastAtomCols) : new Uint8Array(4 * T.n_atoms);
        const el = String((T.element && T.element[i]) || 'C').trim().toUpperCase(), own = lastAtomCols && lastAtomCols[4 * i + 3];
        if (!own && (el === 'C' || !G.ELEM[el])) { for (let c = 0; c < 3; c++) A[4 * i + c] = out[3 * r + c]; A[4 * i + 3] = 255; continue; }
        const base = own ? [lastAtomCols[4 * i], lastAtomCols[4 * i + 1], lastAtomCols[4 * i + 2]] : G.hex(G.ELEM[el]);
        for (let c = 0; c < 3; c++) A[4 * i + c] = Math.round(a * base[c] + (1 - a) * bg[c]);
        A[4 * i + 3] = 255;
      }
      if (A) lastAtomCols = A;
      return out;
    }
    // the morph's maps crossfaded with its position (frames loaded together: load)
    function morphFrame(r) {
      const m = sp && sp.morph, F = viewer && viewer.frames;
      if (!m || !F || !framesOf || !(m.maps || []).length) return;
      const x = Math.max(0, Math.min(1, +m.position || 0)) * (F.n - 1), a = Math.min(F.n - 1, Math.floor(x));
      viewer.setFrame(a, Math.min(F.n - 1, a + 1), x - a);
    }
    // the morph at position s (0..1) now: the atoms put there (and the maps); the whole look made again only when
    // something follows the atoms (fading residues, labels, distances, annotations, an interface)
    async function morphAt(s) {
      if (!sp || !sp.morph || !rs) return null;
      sp.morph.position = Math.max(0, Math.min(1, +s || 0));
      const T = mv && mv.trace, H = MH();
      const follows = !!((sp.labels || []).length || (sp.distances || []).length || (sp.annotations || []).length || sp.interface || fades.size);
      if (!T || !H) { morphFrame(rs); return null; }
      const warn = new Set();
      const st = morphPlace(T, warn), was = morphNow;
      morphNow = st;
      if (follows || (st && H.fading(st)) || (was && H.fading(was)) || !st !== !was) style(rs, false);
      else morphFrame(rs);
      viewer.redraw();
      return st;
    }
    function fade(k, alpha) {
      if (alpha == null || alpha >= 1) fades.delete(k); else fades.set(k, Math.max(0, +alpha));
      if (rs) style(rs, false);
      if (viewer) viewer.redraw();
    }

    // the drawn models framed as they are turned (hidden objects and waters left out): the view centred on their extent
    // across the screen and as close as it can be with every atom inside (in perspective: the near ones count more), 8 %
    // margins (refined on the projected box); no model drawn: the volume as the map viewer frames it
    let lastRep = null, seen = null, surfaceOf = null, surfLook = null;
    // (a molecular surface reaches past the atoms' centres: more margin)
    const margin = () => sp && sp.objects.some(o => o.type === 'model' && o.visible && o.style === 'surface') ? 0.84 : 0.92;
    function frameView(m = margin()) {              // m: the share of the half height / width the atoms may take
      viewer.setCenter([0, 0, 0], 0.03); viewer.setPan(0, 0);
      let P = [];
      if (place) {                                   // a placement: the drawn copies' centres and the membranes in the slab
        P = place.points(20000);
        if (!P.length) return false;
        m = Math.min(m, 0.86);
      } else {
      if (!mv) return false;
      const T = mv.trace, hd = viewer.head, {s, o} = G.voxToBox(hd), X = T.xyz, kinds = G.kinds(T);
      // (an interface labelled: its residues are the picture, with the labels' margin about them)
      const ir = ifLab && sp && sp.interface ? ifaceRes(T) : null;
      if (ir) m = Math.min(m, 0.72);
      const on = ir ? i => ir.inIf[T.res[i]] === 1 : i => (!seen || seen[T.res[i]]) && kinds[T.res[i]] !== G.WATER;      // (waters are not drawn)
      const step = Math.max(1, Math.floor(T.n_atoms / 20000));
      for (let i = 0; i < T.n_atoms; i += step) if (on(i)) P.push([0, 1, 2].map(a => X[3 * i + a] * s[a] + o[a]));
      if (annRes && window.CelerisStudioAnnot) {          // (the annotations' shapes and values are framed too)
        const ap = T.apix || 1, oa = T.origin || [0, 0, 0];
        for (const p of window.CelerisStudioAnnot.extent(annRes)) P.push([0, 1, 2].map(a => (p[a] - oa[a]) / ap * s[a] + o[a]));
      }
      if (!ir && sp && rs && rs.objects) {                // (a unit cell shown: its corners framed too - studiosym.js)
        const ap = T.apix || 1, oa = T.origin || [0, 0, 0];
        sp.objects.forEach((ob, k) => { const c = ob.type === 'model' && ob.cell && ob.visible !== false && rs.objects[k] && rs.objects[k].crystal && rs.objects[k].crystal.corners;
          if (c) for (const p of c) P.push([0, 1, 2].map(a => (p[a] - oa[a]) / ap * s[a] + o[a])); });
      }
      if (!P.length) return false;
      }
      const cam = viewer.camera(), r = cam.rot, view = p => [0, 3, 6].map(k => r[k] * p[0] + r[k + 1] * p[1] + r[k + 2] * p[2]);
      const V_ = P.map(view), q = (arr, f) => { const v = arr.slice().sort((x, y) => x - y); return v[Math.min(v.length - 1, Math.max(0, Math.round(f * (v.length - 1))))]; };
      const mid = [0, 1, 2].map(k => 0.5 * (q(V_.map(v => v[k]), 0) + q(V_.map(v => v[k]), 1)));
      const c = [0, 1, 2].map(k => r[k] * mid[0] + r[3 + k] * mid[1] + r[6 + k] * mid[2]);    // (the view's centre in box units)
      const W = canvas.clientWidth || 1, H = canvas.clientHeight || 1, asp = W / H;
      // (a placement: the lens as drawn - a long lens keeps the framing at the centre's depth, eye = dist x focal / 1.8 -
      // a tilted slab spans much depth, and 1.8 put it low in the frame; models keep the framing of before)
      const LN = place && viewer.lens && viewer.lens.focal ? viewer.lens : null, FL = LN ? LN.focal : 1.8, KL = LN ? LN.k : 1;
      const need = V_.map(v => Math.max(v[2] - mid[2] + 1.8 * Math.abs(v[1] - mid[1]) / m, v[2] - mid[2] + 1.8 * Math.abs(v[0] - mid[0]) / (m * asp)));
      // then on the screen itself (perspective: near atoms spread wider): the projected box centred and scaled to m, a few rounds
      // damped steps; the framing kept is the one that fills most with every atom inside (a close camera on a large
      // model made the undamped steps oscillate and end with atoms off the screen)
      let ctr = c, dist = Math.max(0.05, q(need, 1)), best = null;
      for (let it = 0; it < 14; it++) {
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        for (const p of P) {
          const d = [p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]], v = [0, 3, 6].map(k => r[k] * d[0] + r[k + 1] * d[1] + r[k + 2] * d[2]);
          const dz = Math.max(1e-3, dist * KL - v[2]), ux = v[0] * FL / (dz * asp), uy = v[1] * FL / dz;
          x0 = Math.min(x0, ux); x1 = Math.max(x1, ux); y0 = Math.min(y0, uy); y1 = Math.max(y1, uy);
        }
        const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, ext = Math.max((x1 - x0) / 2, (y1 - y0) / 2);
        const worst = Math.max(-x0, x1, -y0, y1);
        if (worst <= m * 1.005 && (!best || ext > best.ext)) best = {ctr: ctr.slice(), dist, ext};
        if (Math.abs(ext / m - 1) < 0.005 && Math.abs(mx) + Math.abs(my) < 0.005) break;
        const sx = 0.6 * mx * dist * asp / 1.8, sy = 0.6 * my * dist / 1.8;     // (the screen's offset at the centre's depth)
        ctr = [0, 1, 2].map(k => ctr[k] + r[k] * sx + r[3 + k] * sy);
        dist = Math.max(0.05, dist * Math.pow(Math.max(ext, worst) / m, 0.5));
      }
      if (best) { ctr = best.ctr; dist = best.dist; }
      viewer.setCenter(ctr, 0.03);
      viewer.setDist(dist);
      return true;
    }

    // ---------------------------------------------------------------- the look
    // an object's own finish when path traced: [roughness, reflectivity] (the scene's for the one not given), else null
    function finishOf(o, g) {
      if (!o || (o.roughness == null && o.reflectivity == null)) return null;
      return [Math.max(0.04, Math.min(1, o.roughness != null ? o.roughness : g.rtRoughness)), Math.max(0, Math.min(1, o.reflectivity != null ? o.reflectivity : g.rtReflectivity))];
    }
    // the tracer's finishes: the frame map's, each object's (their inherited part is the scene's now: style and regraph
    // both call this, so a scene-level change reaches them) and, for a molecular surface of several models, each
    // surface's own (surfaceMaterials: per model under each point). A map alone: its finish is the view's (g)
    function finishes(f, fo, g, model = true) {
      const own = finishOf(f.kind === 'map' ? fo : null, g);
      if (!mv) { if (own) { g.rtRoughness = own[0]; g.rtReflectivity = own[1]; } return; }
      if (!mv.materials || !model) return;
      const R = mv.trace.residues, n = R.key.length, codes = new Float32Array(n), surf = new Float32Array(n);
      const code = x => 1 + Math.round(255 * x[0]) + 256 * Math.round(255 * x[1]);
      const fins = sp.objects.map(o => finishOf(o, g)), isSurf = o => !!o && o.type === 'model' && o.visible && o.style === 'surface';
      const surfOwn = f.kind === 'surface' && sp.objects.some((o, k) => isSurf(o) && fins[k]);
      for (let r = 0; r < n; r++) {
        const k = R.obj[r], x = fins[k];
        if (x) codes[r] = code(x);
        if (surfOwn && isSurf(sp.objects[k]) && (!surfaceOf || surfaceOf[r])) surf[r] = code(x || [g.rtRoughness, g.rtReflectivity]);   // (the surface's residues: none hidden by a selection)
      }
      mv.materials(codes); mv.mapMaterial(own);
      if (mv.surfaceMaterials) mv.surfaceMaterials(surfOwn ? surf : null);
    }
    let styledAt = 0;
    function stylePlacement(r) {
      const warn = new Set(r.warnings || []), f = r.frame, E = effective(sp, null);
      viewer.setStyle(E.style);
      viewer.setColors({bg: E.bg});
      viewer.setLighting(E.lighting);
      viewer.setGraphics(Object.assign({}, E.graphics));
      place.style(sp.objects[f.object], E, warn);
      lightsFog(warn);
      legendItems = place.legend();
      drawKey();
      return [...warn];
    }
    function style(r, fresh) {
      styledAt = performance.now();
      if (r.frame.kind === 'placement') return stylePlacement(r);
      const warn = new Set(r.warnings || []), f = r.frame;
      const fo = f.kind === 'map' ? sp.objects[f.object] : null;
      const E = effective(sp, fo);
      let st = E.style;
      if (st === 'localres' && !(viewer.head && viewer.head.color)) st = 'default';
      viewer.setStyle(st);
      const mc = (modeOf(sp.render_mode) || {}).colors || {}, pal = sp.palette ? V.PALETTES.find(p => p.name === sp.palette) : null;
      const base = f.kind === 'map' ? E.base : ((sp.colors && sp.colors.base) || (pal ? pal.base : '') || mc.base || '');
      viewer.setColors({base, bg: E.bg});
      viewer.setLighting(E.lighting);
      viewer.setOutlines(E.outlines);
      const g = Object.assign({}, E.graphics);
      finishes(f, fo, g, false);                    // (the map alone; the models' after their styles: reps())
      viewer.setGraphics(g);
      // the drawn map's colouring by a second volume (its local resolution or another map's values), mask and cut
      const mo = f.kind === 'map' ? mapOpts(f, fo) : null;
      const MP = window.CelerisStudioMaps, mapsOwn = !!(MP && mo && fo && (fo.segment || MP.owns(fo.color_by)));   // (studiomaps.js: its colourings, regions)
      if (mapsOwn) { /* (apply below, once the level is set) */ }
      else if (viewer.head && viewer.head.color && !viewer.head.color.field) {
        viewer.setColor(!!mo && (mo.by === 'localres' || mo.by === 'map'));
        const cr = (fo && fo.color_range) || (mo && mo.by === 'localres' && sp.localres_range) || null, hc = viewer.head.color;
        if (cr) viewer.setColorRange(cr[0], cr[1]); else viewer.setColorRange(hc.min, hc.max);
        viewer.setColormap((fo && fo.colormap) || sp.colormap || 'rdylbu');
      } else if (mo && mo.color === '' && (mo.by === 'localres' || mo.by === 'map')) {
        warn.add(mo.by === 'localres' ? 'colour by local resolution: this map has no local-resolution map beside it' : 'colour by map: no second map chosen');
      } else if (mo && mo.color && !(viewer.head && viewer.head.color)) warn.add('colour by map: the two maps\' boxes differ (the colouring map must have the same box and pixel size)');
      viewer.setMask(!!(mo && mo.mask && viewer.head && viewer.head.mask));
      if (mo && mo.mask === '' && fo && fo.mask) warn.add('mask: this map\'s job has no solvent mask beside it');
      const cut = fo && fo.cut ? fo.cut : sp.cut && f.kind === 'map' ? sp.cut : null;
      // the level
      const hd = viewer.head;
      let level;
      if (f.kind === 'surface') level = f.contour || 1;
      else {
        const L = fo.level, dflt = f.contour != null ? f.contour : hd.level;
        level = L === 'default' || L == null ? dflt : typeof L === 'number' ? L : L.sigma * sigmaRms();
      }
      viewer.setLevel(level);
      // the drawn map's colourings of studiomaps.js (radial, cylindrical, height, electrostatic, regions) - or none left
      if (MP && f.kind === 'map' && viewer.setColorField)
        MP.apply({viewer, mv, sp, rs: r, f, fo, select: (q, o) => select(q, o), warn, url: opt.url, level, status, redrawKey: () => { mapKey(fo); drawKey(); },
          onSegment: () => { if (opt.onSegment) opt.onSegment(); }});
      // the model
      let surface = 'solid', transparency = null;
      if (f.kind === 'map') { surface = fo.surface || 'solid'; transparency = fo.transparency; }
      else {
        const so = sp.objects.filter(o => o.type === 'model' && o.visible && o.style === 'surface' && o.transparency != null);
        const sr = (sp.reps || []).filter(e => (e.style === 'surface' || e.surface === true) && e.transparency != null);
        if (so.length) { surface = 'transparent'; transparency = so[0].transparency; }
        else if (sr.length) { surface = 'transparent'; transparency = sr[sr.length - 1].transparency; }
      }
      if (f.kind === 'map' && fades.has(f.object)) {     // (fade #N of the drawn map: see-through toward nothing)
        const a = fades.get(f.object), t0 = surface === 'transparent' && transparency != null ? transparency : 0;
        surface = a >= 0.999 && fo.surface !== 'transparent' ? surface : 'transparent'; transparency = Math.min(0.97, 1 - a * (1 - t0));
      }
      morphFrame(r);
      if (mv) {
        const T = mv.trace;
        // the cut with a model: the model view's slab (cut open: everything behind the plane) or section
        const bA = (viewer.head.crop || Math.max(...viewer.head.shape)) * (viewer.head.apix_file || 1), dA = cut ? cut.depth * 0.5 * Math.sqrt(3) * bA : 0;
        const clip = sceneClip();
        const cl = clip ? clip : cut && cut.mode === 'cut' ? {clip: 'slab', clip_depth_a: dA - bA, clip_thick_a: 2 * bA}
          : cut && cut.mode === 'section' ? {clip: 'section', clip_depth_a: dA, clip_thick_a: 4} : {clip: 'off'};
        mv.set(Object.assign({mode: 'ribbon', ligands: true, waters: false, surface, material: E.material, look: E.look, fog: E.fog, atoms: E.atoms,
          selectionMark: 'outline',      // (the selection outlined, its colours kept - ChimeraX's; none in exports)
          naBases: naView(E.nucleotides, 'box', E), stickScale: E.stickScale}, cl,
          transparency != null ? {transparency} : {}));
        if (mv.nucleotides) mv.nucleotides(nucleotideStyles(T, E) || {}, {rebuild: false});
        statePlace(T);                               // (each multi-model object at its state: web/studiostates.js)
        morphNow = morphPlace(T, warn);              // (spec.morph's position on the atoms, before the cartoon, labels and analyses)
        if (analysisRunner()) anl.update();
        lastRep = reps(T);
        if (morphNow || fades.size) lastRep = morphDisplay(lastRep, T);
        surfaceLook(f, transparency);
        glycanSymbols(T);
        cartoon(T, sp);
        finishes(f, fo, g);
        mv.display({atoms: lastRep.atoms, cartoon: lastRep.cart, keep: lastRep.keep});
        if (mv.radiusScale) {                            // (size byattribute; the waters' and ions' sizes: coloring waters / ions)
          let f = ATTR() ? ATTR().radiusScale(sp, rs, T.residues.key.length, T.residues.obj) : null;
          if (wiScale) f = f ? Float32Array.from(f, (v, r) => v * wiScale[r]) : wiScale;
          mv.radiusScale(f);
        }
        rovingSet(sp.roving || null, f);
        lastCols = residueColours(T, warn);
        if (morphNow || fades.size) lastCols = morphColours(lastCols, T);
        if (mv.atomColors) mv.atomColors(lastAtomCols, false);    // (each atom's own colour; customColors rebuilds)
        mv.customColors(detailColours(lastCols));
        mv.hideMap(!!f.hidden || (f.kind === 'surface' && !!surfaceOf && !surfaceOf.some(x => x)));   // (a surface cut to no residue)
        mv.mapByModel(f.kind === 'surface' ? {on: true, radius: 5, keep: null} : mo && mo.by === 'model' && !(fo && fo.segment) ? {on: true, radius: fo.model_radius || 5,
          keep: fo.model_select ? select(fo.model_select) : null}      // (a colour zone: those atoms alone - volume #N color zone #1)
          : sp.map_by_model ? {on: true, radius: sp.map_by_model.radius, keep: null} : {on: false, keep: null});
        if (fo && fo.model_select && mo && mo.by === 'model' && !select(fo.model_select).some(v => v)) warn.add(`colour zone ${fo.model_select}: nothing selected`);
        if (mo && mo.by === 'model' && !T.n_atoms) warn.add('colour by model: the scene has no model');
        // a map's zone about a selection
        const z = fo && fo.zone;
        if (z) {
          const list = select(z.select, z.object);
          if (!list.some(v => v)) warn.add(`zone ${z.select}: nothing selected`);
          mv.zone({on: true, scope: 'list', list, radius_a: z.radius, own: false, rev: zoneRevOf(list, 'zone', T)});
        } else if (f.kind === 'surface' && surfaceOf) mv.zone({on: true, scope: 'list', list: surfaceOf, radius_a: 3.0, own: true, rev: zoneRevOf(surfaceOf, 'surface', T)});   // (own: the layer's residues' surface, not a neighbour's beside it)
        else mv.zone({on: false});
        overlays(warn);
        annotations(T, warn);
        cellShapes(T);
      } else {
        viewer.setSurface(surface, transparency != null ? transparency : undefined);
        if (f.hidden) viewer.setLevel(hd.max + Math.abs(hd.max - hd.min));
        if (cut) viewer.setCut(cut.mode, cut.depth || 0); else viewer.setCut('surface', 0);
        
      }
      mapOverlays(r, warn);
      lightsFog(warn);
      if (!mv) { legendItems = []; annRes = null; }
      if (MP && f.kind === 'map') mapKey(fo);
      drawKey();
      return [...warn];
    }

    // ---------------------------------------------------------------- the other visible maps (overlays)
    // Each visible map after the drawn one is a mesh of its own (modelview.js setMeshLayer 'ov:<object>'), on the drawn
    // map's shown grid (/api/project/studio/overlay samples it there in A), with its own level and colour. A level change
    // only extracts the mesh again (mapmesh.js, a few ms; in the page's mesh style); a new grid or filter fetches it again.
    const ovl = new Map();                         // object -> {key, head, data, drawn: level|colour|grid, pending}
    function overlayLevel(o, h) {
      const L = o.level;
      if (L === 'default' || L == null) return h.contour != null ? h.contour : h.level;
      return typeof L === 'number' ? L : L.sigma * h.rms;
    }
    const OVERLAY_MAX = 256 ** 3;                   // (studio.py OVERLAY_MAX: an overlay's samples at most)
    // A map being faded (fade #N, a movie's crossfade) that is not drawn as a mesh is traced as a surface that grows
    // see-through with the fade, as the drawn map's fade does (modelview.js setMapSurfaces); its lines are drawn only
    // in the regular picture, their colour toward the background. Before, it stayed a mesh of lines at full strength
    // over the traced picture while the drawn map faded.
    function overlayMesh(k, e, live = null) {     // (live: a level being dragged, not in the spec yet)
      const o = sp.objects[k], h = e.head, hd = viewer.head, sh = h.shape;
      const lv = overlayLevel(live ? {level: live} : o, Object.assign({contour: e.contour}, h));
      const col = hex(o.color || ['#f0a030', '#e04080', '#40c060', '#a070f0'][k % 4]).map(x => x / 255);
      // (the mesh style: the page's setting - mapmesh.js style(), the model pages' control -, Automatic by the overlay
      // map's grid cells - mapmesh.js autoStyle)
      const MM = window.CelerisMapMesh, set = MM.style ? MM.style() : 'triangles';
      const sty = MM.autoStyle ? MM.autoStyle(set, sh[0] * sh[1] * sh[2]) : 'triangles';
      const sig = [lv, o.color, e.key, o.surface, sty, set].join('|'), geo = [lv, e.key, o.surface, sty].join('|');
      const fresh = e.drawn !== sig;
      const L8 = (lv - h.min) / Math.max(h.max - h.min, 1e-12) * 255;
      let made = false;
      if (fresh && (e.geo !== geo || !e.seg)) {    // (a colour alone: the same lines)
        const r = MM.extract(e.data, sh, [0, 0, 0], L8, {maxSegments: 3e6, style: sty});
        const cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || [hd.crop, hd.crop, hd.crop], seg = r.seg;
        const f = [2, 1, 0].map(a => cz[a] / sh[a]), off = [2, 1, 0].map((a, i) => cs[a] + 0.5 * f[i] - 0.5);
        for (let i = 0; i < 6 * r.n; i++) { const a = i % 3; seg[i] = off[a] + seg[i] * f[a]; }
        e.geo = geo; e.seg = seg; e.n = r.n; e.level = lv; made = true;
      }
      e.drawn = sig;
      const a = fades.has(k) ? fades.get(k) : 1, surf = a < 1 && o.surface !== 'mesh';
      const bg = hex(viewer.colors.bg || '#000000').map(x => x / 255), shown = a < 1 ? col.map((c, i) => a * c + (1 - a) * bg[i]) : col;
      const look = shown.join(',') + '|' + surf;
      if (made || fresh || e.look !== look) { mv.setMeshLayer('ov:' + k, e.seg, e.n, shown, {traced: !surf, setting: set}); e.look = look; }
      e.surf = surf ? {data: e.data, level: L8, alpha: a, colour: col} : null;
    }
    function overlaySurfaces() {
      if (!mv || !mv.setMapSurfaces) return;
      const L = [...ovl.values()].filter(e => e.surf && e.data).map(e => e.surf);
      const was = mv.mapSurfaces;
      if (!L.length && !was.n) return;
      mv.setMapSurfaces(L);
    }
    function mapOverlays(r, warn) {
      const want = (r.frame.overlays || []).filter(x => sp.objects[x.object] && sp.objects[x.object].visible !== false);
      const ids = new Set(want.map(x => x.object));
      for (const [k] of ovl) if (!ids.has(k)) { if (mv && mv.setMeshLayer) mv.setMeshLayer('ov:' + k, null, 0); ovl.delete(k); }   // (null: its GPU buffer freed)
      if (!want.length) { overlaySurfaces(); if (mv && mv.setMapRadius && mv.mapRadius >= 1e5) mv.setMapRadius(0); return; }
      if (!mv || !mv.setMeshLayer || !window.CelerisMapMesh) { warn.add(`${want.length} more map${want.length > 1 ? 's' : ''} shown: this browser cannot draw them as meshes over the first`); return; }
      if (mv.mapRadius < 1e5 && !rovRadiusSet) mv.setMapRadius(1e6);   // (the layers are drawn within the map radius: everywhere, roving's map aside)
      const hd = viewer.head, fpath = r.frame.path;
      // (the overlay's grid: the drawn map's, coarser where that has more samples than the server gives - studio.py
      // OVERLAY_MAX 256^3: Detail full (384) on a large box; overlayMesh scales any grid onto the drawn box)
      const nsh = hd.shape.reduce((a, b) => a * b, 1), shr = nsh > OVERLAY_MAX ? Math.cbrt(OVERLAY_MAX / nsh) : 1;
      const osh = hd.shape.map(n => Math.max(2, Math.floor(n * shr)));
      for (const x of want) {
        const o = sp.objects[x.object];
        const key = [x.path, fpath, (hd.crop_start || []).join(','), (hd.crop_size || []).join(','), osh.join(','), bfacOf(o), o.lowpass || 0].join('|');
        let e = ovl.get(x.object);
        if (e && e.key === key && e.data) { overlayMesh(x.object, e); continue; }
        if (e && e.pending === key) continue;
        e = {key: '', pending: key, contour: x.contour}; ovl.set(x.object, e);
        const url = opt.url(`/api/project/studio/overlay?path=${encodeURIComponent(x.path)}&frame=${encodeURIComponent(fpath)}`
          + `&cs=${(hd.crop_start || [0, 0, 0]).join(',')}&cz=${(hd.crop_size || [hd.crop, hd.crop, hd.crop]).join(',')}&shape=${osh.join(',')}`
          + (bfacOf(o) ? '&bfac=' + bfacOf(o) : '') + (o.lowpass ? '&lowpass=' + o.lowpass : ''));
        fetch(url, {credentials: 'same-origin'}).then(async res => {
          if (!res.ok) throw new Error((await res.text()).slice(0, 200) || res.statusText);
          const buf = await res.arrayBuffer(), n = new DataView(buf).getUint32(0, true);
          const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
          if (ovl.get(x.object) !== e || !mv) return;
          Object.assign(e, {key, pending: '', head, data: new Uint8Array(buf, 4 + n)});
          if (!head.inside) status(`${x.name}: no part of it lies in the drawn map's box`);
          overlayMesh(x.object, e); overlaySurfaces(); viewer.redraw();
        }).catch(err => { if (ovl.get(x.object) === e) { e.pending = ''; status(`${x.name}: ${err.message}`); } });
      }
      overlaySurfaces();
    }
    // a map's level while its slider is dragged: the drawn map's (viewer) or an overlay's mesh; nothing else redrawn
    function liveLevel(k, level) {                  // (the spec is the page's to change: one step when the drag ends)
      if (!sp || !sp.objects[k]) return false;
      if (rs && rs.frame.kind === 'map' && rs.frame.object === k) {
        const hd = viewer.head;
        viewer.state.levelLive = performance.now();   // (the mesh's lines wait until the drag rests: volume.js meshSettle)
        viewer.setLevel(typeof level === 'number' ? level : level === 'default' || level == null ? (rs.frame.contour != null ? rs.frame.contour : hd.level)
          : level.sigma * sigmaRms());
        return true;
      }
      const e = ovl.get(k);
      // (a drag: one extraction per frame at most, the last level asked)
      if (e && e.data) { e.liveWant = level; if (!e.liveRaf) e.liveRaf = requestAnimationFrame(() => { e.liveRaf = 0; if (ovl.get(k) === e && mv) overlayMesh(k, e, e.liveWant); }); return true; }
      return false;
    }
    // the drawn map's histogram (256 bins of its 8-bit values over [min, max]), its rmsd and levels, for the panel
    function mapStats(k) {
      if (rs && rs.frame.kind === 'map' && rs.frame.object === k && viewer && viewer.head) {
        const hd = viewer.head, d = viewer.state.data0 || viewer.state.data, h = histOf(d);
        return {min: hd.min, max: hd.max, rms: sigmaRms(), hist: h, level: viewer.state.iso * (hd.max - hd.min) + hd.min,
                levels: hd.levels || {}, contour: rs.frame.contour, noise: hd.noise || null, filter: hd.filter || null, drawn: true};
      }
      const e = ovl.get(k);
      if (e && e.data) {
        const h = histOf(e.data);
        return {min: e.head.min, max: e.head.max, rms: e.head.rms, hist: h, level: e.level, levels: e.head.levels || {}, contour: e.contour, filter: e.head.filter || null, drawn: false, mesh: true};
      }
      return null;
    }
    // the scene's clip (spec clip: the front / back planes - a slab is its two -, or a section) as the model view takes it
    // - null: none
    function clipOpts(c) {
      const P = planesOf(c);
      if (P) return {clip: 'planes', clip_front_a: P.front, clip_back_a: P.back};
      if (c && c.mode === 'section') return {clip: 'section', clip_depth_a: c.depth_a || 0, clip_thick_a: c.thick_a || 20};
      return null;
    }
    function sceneClip(c = sp && sp.clip) {
      return clipOpts(c);
    }

    // ---------------------------------------------------------------- lights and fog (viewspec lights / depth_fog / focus_fog)
    // The spec's A (the models' coordinates) -> the viewer's box units: A -> the frame's file voxels (its origin, pixel size)
    // -> modelgeom voxToBox. Intensity 1 = the default key light (the studio rig's key, 0.85) where the light points.
    const KEY_UNIT = 0.85;
    function boxOfA(a) {
      const hd = viewer.head, ap = hd.apix_file || 1, org = hd.origin || [0, 0, 0], {s: k, o} = G.voxToBox(hd);
      return [0, 1, 2].map(i => ((a[i] - org[i]) / ap) * k[i] + o[i]);
    }
    function aOfBox(b) {
      const hd = viewer.head, ap = hd.apix_file || 1, org = hd.origin || [0, 0, 0], {s: k, o} = G.voxToBox(hd);
      return [0, 1, 2].map(i => org[i] + ap * (b[i] - o[i]) / k[i]);
    }
    const perA = () => { const hd = viewer.head, {s: k} = G.voxToBox(hd); return k[0] / (hd.apix_file || 1); };   // box units per A
    // a colour temperature (K) as linear RGB of luminance 1 (Planck's locus, Helland's fit)
    function kelvin(K) {
      const t = K / 100, c = x => Math.max(0, Math.min(255, x)) / 255;
      const r = t <= 66 ? 1 : c(329.698727446 * Math.pow(t - 60, -0.1332047592));
      const g = t <= 66 ? c(99.4708025861 * Math.log(t) - 161.1195681661) : c(288.1221695283 * Math.pow(t - 60, -0.0755148492));
      const b = t >= 66 ? 1 : t <= 19 ? 0 : c(138.5177312231 * Math.log(t - 10) - 305.0447927307);
      const lin = [r, g, b].map(x => Math.pow(x, 2.2)), l = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
      return lin.map(x => x / Math.max(l, 1e-6));
    }
    const lightRgb = L => L.temperature ? kelvin(L.temperature) : hex(L.color || '#ffffff').map(x => Math.pow(x / 255, 2.2));
    const lightName = (L, i) => L.name || `${L.kind} ${i + 1}`;
    const LIGHT_REF_A = 4;                         // (Å) the nearest distance a light's intensity is defined at
    function lightsOf(list) {
      if (!viewer || !viewer.head) return [];
      const out = [], k = perA();
      for (const L of list || []) {
        if (L.on === false) continue;
        const rgb = lightRgb(L).map(x => x * (L.intensity ?? 1) * KEY_UNIT);
        if (L.kind === 'sun') {
          const a = (L.azimuth ?? -60) * Math.PI / 180, e = (L.elevation ?? 30) * Math.PI / 180;
          out.push({P: [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e), 0], C: [...rgb, (L.angle ?? 3) * Math.PI / 180], D: [0, 0, 1, 0], E: [0, 0, 0, 0]});
          continue;
        }
        // d: the distance at which the intensity holds (its target's: f = d^2 / r^2 in the tracer), at least LIGHT_REF_A - a
        // light put at its target (distance 0) would give d = 0 and no light at all; its axis then the view's
        const P = boxOfA(L.position), T = boxOfA(L.target), v = [0, 1, 2].map(i => T[i] - P[i]), d0 = Math.hypot(...v);
        const ax = d0 > 1e-6 ? v.map(x => x / d0) : [0, 0, -1], d = Math.max(d0, LIGHT_REF_A * k);
        const kind = {point: 1, spot: 2, area: 3}[L.kind];
        const half = (L.cone ?? 30) / 2 * Math.PI / 180;
        const D = L.kind === 'area' ? [...ax, (L.size ? L.size[0] : 20) / 2 * k] : [...ax, Math.cos(half)];
        const E = L.kind === 'area' ? [(L.size ? L.size[1] : 20) / 2 * k, L.shape === 'disk' ? 1 : 0, d, 0]
          : [Math.cos(half * (1 - (L.blend ?? 0.3))), 0, d, 0];
        out.push({P: [...P, kind], C: [...rgb, (L.radius ?? 2) * k], D, E});
      }
      return out;
    }
    // the fog's settings in box units (null: none); a focus on a selection: the centre of its atoms
    function fogOf() {
      if (!viewer || !viewer.head || !sp) return null;
      const k = perA(), out = {};
      const rad = () => {                            // the drawn scene's radius about the centre of rotation (box units)
        if (mv && mv.trace && mv.trace.n_atoms) {
          const T = mv.trace, {s: vs, o} = G.voxToBox(viewer.head), c = viewer.state.ctr; let r = 0;
          for (let i = 0; i < T.n_atoms; i += Math.max(1, Math.floor(T.n_atoms / 4000)))
            r = Math.max(r, Math.hypot(...[0, 1, 2].map(a => T.xyz[3 * i + a] * vs[a] + o[a] - c[a])));
          return r || 0.5;
        }
        return 0.5 * Math.max(0.2, viewer.head.extent || 1);
      };
      // (the scene's depth fog, else its preset's: an illustration's haze into the background)
      const pm = STUDIO_MODES[presetKey(sp.render_mode)], df = sp.depth_fog || (pm && pm.depth_fog) || null;
      if (df) {
        const u = df.unit === 'a' ? k : rad();
        out.depth = {start: df.start * u, end: df.end * u, density: df.density, falloff: {linear: 0, smooth: 1, exp: 2}[df.falloff] ?? 1,
                     color: df.color ? hex(df.color).map(x => x / 255) : null, flat: !!df.flat};   // (flat: a scene from before version 5)
      }
      const ff = sp.focus_fog;
      if (ff) {
        let c = null;
        if (ff.select && mv && mv.trace) {
          const list = select(ff.select, ff.object ?? null), T = mv.trace, at = [];
          for (let i = 0; i < T.n_atoms; i++) if (list[T.res[i]]) at.push(i);
          const v = centroid(at);
          if (v) { const {s: vs, o} = G.voxToBox(viewer.head); c = [0, 1, 2].map(a => v[a] * vs[a] + o[a]); }
        } else if (ff.center) c = boxOfA(ff.center);
        if (c) out.focus = {centre: c, radius: ff.radius * k, softness: Math.max(0.5, ff.softness) * k, strength: ff.strength,
                            fade: {background: 0, desaturate: 1, transparent: 2}[ff.fade] ?? 0, color: ff.color ? hex(ff.color).map(x => x / 255) : null};
      }
      return out.depth || out.focus ? out : null;
    }
    function lightsFog(warn) {
      if (!viewer || !viewer.setLights) return;
      viewer.setLights(lightsOf(sp.lights));
      viewer.setFog(fogOf());
      if (warn && sp.focus_fog && sp.focus_fog.select && !(fogOf() || {}).focus) warn.add(`focus fog ${sp.focus_fog.select}: nothing selected`);
      drawOver();
    }
    // the lights' handles over the view (never in a picture): a disc for a point / spot / area at its place with a line to
    // what it lights, an arrow from the edge for a sun; the selected one ringed
    let handles = {on: false, sel: -1};
    // each light's handle position on the screen (CSS px), by light index: kept here, never on the spec (the spec goes to
    // the server, whose check refuses keys it does not know)
    let lightScreen = [];
    function drawLightHandles(g, W, H) {
      lightScreen = [];
      if (!handles.on || !sp || !sp.lights || !sp.lights.length || !viewer || !viewer.head) return;
      const VG = window.CelerisV3Geom, cam = viewer.camera(), rect = {x: 0, y: 0, w: W, h: H};
      sp.lights.forEach((L, i) => {
        const rgb = L.temperature ? kelvin(L.temperature).map(x => Math.round(255 * Math.min(1, Math.pow(x / Math.max(...kelvin(L.temperature)), 1 / 2.2)))) : hex(L.color || '#ffffff');
        const col = `rgb(${rgb.join(',')})`, on = L.on !== false, sel = i === handles.sel;
        g.save(); g.globalAlpha = on ? 1 : 0.45; g.lineWidth = sel ? 2.5 : 1.5;
        if (L.kind === 'sun') {
          const a = (L.azimuth ?? -60) * Math.PI / 180, e = (L.elevation ?? 30) * Math.PI / 180;
          const dx = Math.sin(a) * Math.cos(e), dy = Math.sin(e), len = Math.hypot(dx, dy) || 1, x = W / 2 + dx / len * (Math.min(W, H) * 0.42), y = H / 2 - dy / len * (Math.min(W, H) * 0.42);
          g.strokeStyle = '#00000088'; g.fillStyle = col; g.beginPath(); g.arc(x, y, sel ? 11 : 9, 0, 6.2832); g.fill(); g.stroke();
          for (let r = 0; r < 8; r++) { const t = r * Math.PI / 4; g.beginPath(); g.moveTo(x + 13 * Math.cos(t), y + 13 * Math.sin(t)); g.lineTo(x + 18 * Math.cos(t), y + 18 * Math.sin(t)); g.strokeStyle = col; g.stroke(); }
          lightScreen[i] = {x, y};
        } else {
          const P = VG.project(cam, boxOfA(L.position), rect), T = VG.project(cam, boxOfA(L.target), rect);
          if (!P.front) { lightScreen[i] = null; g.restore(); return; }
          if (T.front) { g.setLineDash([4, 4]); g.strokeStyle = col; g.beginPath(); g.moveTo(P.x, P.y); g.lineTo(T.x, T.y); g.stroke(); g.setLineDash([]); }
          g.fillStyle = col; g.strokeStyle = sel ? '#1e90ff' : '#000000aa'; g.beginPath();
          if (L.kind === 'area') g.rect(P.x - 9, P.y - 9, 18, 18); else g.arc(P.x, P.y, 9, 0, 6.2832);
          g.fill(); g.stroke();
          if (L.kind === 'spot') { g.beginPath(); g.moveTo(P.x - 6, P.y + 12); g.lineTo(P.x, P.y + 4); g.lineTo(P.x + 6, P.y + 12); g.stroke(); }
          lightScreen[i] = {x: P.x, y: P.y};
        }
        if (sel) { g.font = '12px sans-serif'; g.fillStyle = bgDark() ? '#fff' : '#111'; g.fillText(lightName(L, i), lightScreen[i].x + 14, lightScreen[i].y - 10); }
        g.restore();
      });
    }

    // ---------------------------------------------------------------- drawn over the view each frame
    // the maps' box outlines (box: true; in exports too) and the lights' handles (gizmos: never in a picture)
    let gizCanvas = null, gizHook = null, gizmoFn = null;
    function boxEdges(hd) {                          // the map file's whole box, in the viewer's box units
      const VG = window.CelerisV3Geom; if (!VG || !hd) return [];
      const n = hd.box || Math.max(...hd.shape), lo = -0.5, hi = n - 0.5;
      const c = [];
      for (let i = 0; i < 8; i++) c.push(VG.voxToBox([i & 1 ? hi : lo, i & 2 ? hi : lo, i & 4 ? hi : lo], hd));
      const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
      return E.map(([a, b]) => [c[a], c[b]]);
    }
    function drawBoxes(g, W, H, scale = 1) {
      if (!sp || !rs || rs.frame.kind !== 'map' || !viewer || !viewer.head) return false;
      const fo = sp.objects[rs.frame.object];
      if (!fo || !fo.box || fo.visible === false) return false;
      const VG = window.CelerisV3Geom, cam = viewer.camera(), rect = {x: 0, y: 0, w: W, h: H};
      g.save(); g.lineWidth = 1.25 * scale; g.strokeStyle = bgDark() ? 'rgba(235,240,248,0.75)' : 'rgba(30,36,46,0.7)';
      g.beginPath();
      for (const [a, b] of boxEdges(viewer.head)) {
        const P = VG.project(cam, a, rect), Q = VG.project(cam, b, rect);
        if (!P.front || !Q.front) continue;
        g.moveTo(P.x, P.y); g.lineTo(Q.x, Q.y);
      }
      g.stroke(); g.restore();
      return true;
    }
    let overDrawn = false;                         // (nothing over the view: no work per frame)
    function drawOver() {
      if (!host || !viewer) return;
      const fo = sp && rs && rs.frame && rs.frame.kind === 'map' ? sp.objects[rs.frame.object] : null;
      const any = !!(fo && fo.box) || !!(handles.on && sp && sp.lights && sp.lights.length) || !!gizmoFn || !!(annRes && mv) || !!(ifLab && mv) || !!(bondLab && mv);
      if (!any && !overDrawn) return;
      overDrawn = any;
      if (!gizCanvas || !gizCanvas.isConnected) {
        gizCanvas = document.createElement('canvas'); gizCanvas.className = 'st-giz';
        gizCanvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2';
        host.appendChild(gizCanvas);
      }
      const W = host.clientWidth || 1, H = host.clientHeight || 1, dpr = window.devicePixelRatio || 1;
      if (gizCanvas.width !== Math.round(W * dpr) || gizCanvas.height !== Math.round(H * dpr)) { gizCanvas.width = Math.round(W * dpr); gizCanvas.height = Math.round(H * dpr); }
      const g = gizCanvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      drawBoxes(g, W, H);
      paintAnnotations(g, W, H);
      ifBoxes = (!vstHidden() && paintIfLabels(g, W, H)) || [];
      if (!vstHidden()) paintResLabels(g, W, H);
      drawLightHandles(g, W, H);
      if (gizmoFn) gizmoFn(g, W, H);
    }
    function hookOver() {
      if (gizHook || !viewer || !viewer.addFrame) return;
      gizHook = viewer.addFrame(() => drawOver());
    }

    // ---------------------------------------------------------------- the colour key on the view
    let keyCanvas = null;
    const bgDark = () => { const c = hex((viewer && viewer.background) || '#000000'); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 128; };
    function drawKey() {
      if (!keyCanvas || !keyCanvas.isConnected) {
        keyCanvas = document.createElement('canvas'); keyCanvas.className = 'st-key';
        keyCanvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2';
        host.appendChild(keyCanvas);
      }
      const dpr = window.devicePixelRatio || 1, W = host.clientWidth || 1, H = host.clientHeight || 1;
      if (keyCanvas.width !== Math.round(W * dpr) || keyCanvas.height !== Math.round(H * dpr)) { keyCanvas.width = Math.round(W * dpr); keyCanvas.height = Math.round(H * dpr); }
      const g = keyCanvas.getContext('2d'); g.clearRect(0, 0, keyCanvas.width, keyCanvas.height);
      const place = sp && sp.legend === false ? null : (sp && sp.legend) || 'bottom-right';
      drawLegend(g, keyCanvas.width, keyCanvas.height, legendItems, place, dpr, bgDark());
    }
    if (window.ResizeObserver) new ResizeObserver(() => { if (sp) drawKey(); }).observe(host);

    // ---------------------------------------------------------------- the Coulombic potential over the molecular surface
    const fields = new Map();                      // surface key -> {values, size, lo, hi}
    let fieldSig = '';
    // per residue: 1 where the last colour layer over it colours by the Coulombic potential (lay: the colour layers)
    function coulLayers(lay) {
      const T = mv.trace, n = T.residues.key.length, out = new Uint8Array(n);
      for (const e of lay) { const s = select(e.select, e.object); for (let r = 0; r < n; r++) if (s[r]) out[r] = e.color_by === 'coulombic' ? 1 : 0; }
      return out.some(Boolean) ? out : null;
    }
    async function updateField(r) {
      if (!mv) return;
      const f = r.frame, objs = sp.objects;
      const on = objs.map(o => o.type === 'model' && o.visible && o.style === 'surface' && o.color_by === 'coulombic');
      // (a part coloured coulombic - a colour layer, color /A:30-40 coulombic: its residues' surface by the potential;
      // the last colour layer over a residue decides, as residueColours)
      const L0 = (sp.reps || []).filter(e => e.color_by || e.color), lay = L0.some(e => e.color_by === 'coulombic') ? coulLayers(L0) : null;
      if (f.kind !== 'surface' || f.hidden || !(on.some(Boolean) || lay)) { if (fieldSig) { mv.surfaceField(null); fieldSig = ''; } return; }
      const ranges = objs.map(o => o.color_range || RAMPS.coulombic.range);     // (each model its own range)
      const sig = JSON.stringify([f.key, on, ranges.filter((_, i) => on[i]), lay ? L0.map(e => [e.select, e.object ?? null, e.color_by || '']) : null]);
      if (sig === fieldSig) return;
      let d = fields.get(f.key);
      if (!d) {
        status('computing the Coulombic potential…');
        const j = await opt.api('/api/project/studio/coulombic', {key: f.key});
        const bin = atob(j.data), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
        for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
        const i16 = new Int16Array(buf), values = new Float32Array(i16.length);
        for (let i = 0; i < i16.length; i++) values[i] = i16[i] * j.scale;
        d = {values, size: j.size, lo: j.lo, hi: j.hi, charges: j.charges, net: j.net};
        fields.set(f.key, d);
        status('');
      }
      if (!mv || !rs || rs.frame.key !== f.key) return;
      const T = mv.trace, R = T.residues, atoms = new Uint8Array(T.n_atoms);
      for (let i = 0; i < T.n_atoms; i++) atoms[i] = on[R.obj[T.res[i]]] || (lay && lay[T.res[i]]) ? 1 : 0;
      const stops = RAMPS.coulombic.stops;
      // (a range across 0: white at 0; otherwise the ramp across lo .. hi)
      const t = (v, lo, hi) => lo < 0 && hi > 0 ? (v < 0 ? 0.5 * (1 - v / lo) : 0.5 + 0.5 * v / hi) : (v - lo) / (hi - lo);
      mv.surfaceField({values: d.values, size: d.size, atoms, colour: (v, a) => {
        const rg = ranges[R.obj[T.res[a]]] || RAMPS.coulombic.range;
        return rampColour(stops, t(v, rg[0], rg[1]));
      }});
      fieldSig = sig;
      viewer.redraw();
    }

    function applyCamera(fresh) {
      const cam = sp.camera || {};
      if (fresh) { frameView(); homeDist = viewer.state.dist; }
      else if (cam.quat || cam.axis || cam.dist || cam.zoom) { viewer.setCenter([0, 0, 0], 0.03); viewer.setPan(0, 0); viewer.setDist(homeDist); }
      if (cam.quat) viewer.orientation = cam.quat;
      else if (cam.axis) viewer.view(cam.axis);
      if (cam.turn_deg) [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((ax, k) => { if (cam.turn_deg[k]) viewer.turn(cam.turn_deg[k] * Math.PI / 180, ax); });
      if (cam.residue && mv) {
        const r = residueOf(cam.residue);
        if (r >= 0) focusResidue(r, cam.span_a || 18, false);
      }
      if (cam.center) viewer.setCenter(cam.center, 0.01);
      if (cam.pan) viewer.setPan(cam.pan[0], cam.pan[1]);
      if (cam.dist) viewer.setDist(cam.dist);
      else if (cam.zoom) viewer.setDist(viewer.state.dist / cam.zoom);
    }

    function focusResidue(r, span = 18, animate = true) {
      if (!mv) return;
      const T = mv.trace, at = []; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r) at.push(i);
      const c = centroid(at); if (c) mv.centreAt(c, {span_a: span, animate});
    }
    function focusAtoms(list, span = 14) { if (mv) { const c = centroid(list); if (c) mv.centreAt(c, {span_a: span}); } }

    // updates one at a time, in the order asked: one superseded by a newer request before it got its answer is dropped
    // (an older answer never overwrites a newer scene); restyle goes through the same queue
    let gen = 0, queue = Promise.resolve(), lastExport = null;
    const stale = () => ({ok: false, stale: true, warnings: [], resolved: rs});
    function enqueue(fn) { const g = ++gen, p = queue.then(() => fn(g)); queue = p.catch(() => {}); return p; }
    // (a scene opened: no fade of the one before carries over to its objects)
    const apply = (spec, o = {}) => { fades.clear(); return enqueue(g => applyNow(spec, o, g)); };
    async function applyNow(spec, {resolved = null, keepCamera = false} = {}, g = gen) {
      if (g !== gen) return stale();
      status('preparing the scene…');
      let r = resolved;
      if (!r) r = await opt.api('/api/project/studio/resolve', {spec});
      if (g !== gen) return stale();
      rs = r; sp = r.spec; serverKey = keyOfServer(sp);
      const fresh = await load(r);
      if (fresh) fieldSig = '';
      const warnings = style(r, fresh);
      try { await updateField(r); } catch (e) { warnings.push('Coulombic potential: ' + e.message); }
      if (!keepCamera || fresh) applyCamera(fresh && !keepCamera ? true : fresh);
      rovingTick(true);                              // (roving about the scene's camera, not the one before it)
      if (mv && mv.mapByModelState && mv.mapByModelState.on) for (let k = 0; k < 60 && !(mv.mapByModelState.ms > 0); k++) await sleep(50);
      await mapsReady();
      viewer.redraw();
      await frames(2);
      status('');
      return {ok: true, warnings, resolved: r, renderer: viewer.software ? 'software' : 'gpu', residues: mv ? mv.residues : 0, frame: r.frame};
    }
    // a change of looks only (no new objects, visibility, surfaces or interface): no server round trip
    const restyle = spec => enqueue(g => restyleNow(spec, g));
    async function restyleNow(spec, g) {
      if (g !== gen) return stale();
      if (!rs || keyOfServer(spec) !== serverKey) return applyNow(Object.assign({}, spec, {camera: camera()}), {keepCamera: true}, g);
      sp = spec; rs.spec = spec;
      // (a map setting its payload holds - load size, dust, smoothing, colouring, mask, sharpen / blur / low-pass: the
      // map loaded again; before, these waited for the next change that asked the server)
      let fresh = false;
      if (rs.frame.kind !== 'placement' && volumeUrl(rs) !== frameUrl) { fresh = await load(rs); if (g !== gen) return stale(); if (fresh) fieldSig = ''; }
      const warnings = style(rs, fresh);
      try { await updateField(rs); } catch (e) { warnings.push('Coulombic potential: ' + e.message); }
      await mapsReady();
      viewer.redraw();
      return {ok: true, warnings, resolved: rs};
    }

    // the screen's and the lights' settings alone (graphics, lighting, outlines, background and map colours): applied at
    // once, the model untouched (the path tracer keeps its samples when only its screen pass reads the change). false:
    // anything else changed - restyle it
    function regraph(spec) {
      if (!rs || !viewer || keyOfServer(spec) !== serverKey) return false;
      sp = spec; rs.spec = spec;
      if (place && rs.frame.kind === 'placement') {      // (the look only: lights, outlines, background - the placement's own)
        const E = effective(sp, null);
        if ((viewer.colors.own.bg || '') !== (E.bg || '')) viewer.setColors({bg: E.bg});
        if (viewer.state.light !== E.lighting) viewer.setLighting(E.lighting);
        viewer.setGraphics(Object.assign({}, E.graphics));
        place.style(sp.objects[rs.frame.object], E, null);
        lightsFog(null);
        return true;
      }
      const f = rs.frame, fo = f.kind === 'map' ? sp.objects[f.object] : null, E = effective(sp, fo);
      const mc = (modeOf(sp.render_mode) || {}).colors || {}, pal = sp.palette ? V.PALETTES.find(p => p.name === sp.palette) : null;
      const base = f.kind === 'map' ? E.base : ((sp.colors && sp.colors.base) || (pal ? pal.base : '') || mc.base || ''), own = viewer.colors.own;
      if ((own.base || '') !== (base || '') || (own.bg || '') !== (E.bg || '')) viewer.setColors({base, bg: E.bg});
      if (viewer.state.light !== E.lighting) viewer.setLighting(E.lighting);
      if (viewer.state.outline !== E.outlines) viewer.setOutlines(E.outlines);
      const g = Object.assign({}, E.graphics);
      finishes(f, fo, g);
      viewer.setGraphics(g);
      lightsFog(null);
      return true;
    }

    function camera() {
      if (!viewer) return {};
      const s = viewer.state, r = a => a.map(x => +x.toFixed(6));
      return {quat: r(viewer.orientation), dist: +s.dist.toFixed(6), pan: r(s.pan), center: r(s.ctr)};
    }
    function specNow() {
      if (!sp) return null;
      const out = JSON.parse(JSON.stringify(sp));
      out.camera = camera();
      return out;
    }

    // fit: the drawn models framed for the picture's own shape (5 % margins, the view's direction kept; the view is put
    // back after), else the view exactly as it is
    // rest: let a model restyled just before rest first (its tracer scene built: a still); supersample: snapshotAsync's
    // (0: its default; 1: none - a movie's frames)
    async function snapshot({scale = 2, background = null, samples = 0, width = 0, height = 0, onProgress = null, signal = null, fit = false, rest = true, supersample = 0, frame = false} = {}) {
      if (viewer && viewer.state) viewer.state.levelLive = 0;      // (an export draws the mesh's lines, never the drag's stand-in)
      if (!viewer || !viewer.head) throw new Error('nothing loaded');
      const bg = background || effective(sp).background || 'shown';
      const old = {w: host.style.width, h: host.style.height}, st0 = viewer.state, cam0 = {ctr: st0.ctr.slice(), dist: st0.dist, pan: st0.pan.slice()};
      const v0 = viewer;                               // (another scene opened meanwhile has its own viewer: its view is left alone)
      let fitted = false;
      try {
        if (width && height) {                         // the output's shape: the view resized for the export
          const W = host.clientWidth || 800, H = host.clientHeight || 600, k = Math.min(W / width, H / height);
          host.style.width = Math.max(16, Math.round(width * k)) + 'px'; host.style.height = Math.max(16, Math.round(height * k)) + 'px';
          await frames(3);
          scale = width / Math.max(16, Math.round(width * k));
        } else if (width) scale = width / Math.max(16, host.clientWidth);
        rovingTick(true); rovHold = true;            // (roving: the user's centre, not the export's framing)
        if (placementNow()) await placementNow().settle(120000);   // (a placement: every surface the picture's size wants, loaded)
        if (fit && (mv || placementNow())) { fitted = frameView(margin() - 0.02); if (!fitted) { viewer.setCenter(cam0.ctr, 0.03); viewer.setPan(...cam0.pan); viewer.setDist(cam0.dist); } await frames(2); }
        canvas.dispatchEvent(new PointerEvent('pointerleave'));       // (no hover label in the picture)
        const asked = viewer.graphics.raytrace === 'progressive', t0 = performance.now();   // (snapshotAsync draws the regular picture when it cannot trace)
        // the tracer compiles and builds its scene first (the regular picture meanwhile): waited for, as view.js does
        if (asked) for (let k = 0; k < 2400 && viewer.raytrace.preparing; k++) { if (signal && signal.aborted) break; await sleep(100); }
        const before = viewer.raytrace.lastExport, why = asked ? viewer.raytrace.reason : '';
        let url = null;
        const camAt = viewer.camera();                // (the camera of the picture: its record says where things land)
        if (asked && viewer.snapshotAsync) {
          // a model changed just before (colours, styles) is built into the tracer's scene once it rests 250 ms
          // (modelview ensureBvh), and that rebuild's redraw cancels an export under way: the scene is let rest first,
          // and an export cancelled by the view itself (not by the page) is run again
          const wait = rest ? 320 - (performance.now() - styledAt) : 0;
          if (wait > 0 && mv) { await sleep(wait); viewer.redraw(); await frames(3); await sleep(300); }
          for (let k = 0; ; k++) {
            try { url = await viewer.snapshotAsync({background: bg, scale, samples, onProgress, signal, supersample}); break; }
            catch (err) { if (err.name !== 'AbortError' || (signal && signal.aborted) || k >= 3) throw err; await sleep(350); }
          }
        } else url = viewer.snapshot({background: bg, scale, supersample});
        // verified: the tracer itself says it ran this export to its sample count (its lastExport is new and complete)
        const e = viewer.raytrace.lastExport, target = samples > 0 ? Math.round(samples) : viewer.graphics.rtSamples;
        const traced = asked && !!e && e !== before && e.samples >= target;
        const ex = lastExport = {camera: {rot: camAt.rot, ctr: camAt.ctr, pan: camAt.pan, dist: camAt.dist, focal: camAt.focal},
          asked, traced, samples: traced ? e.samples : 0, target: asked ? target : 0, denoised: traced && !!e.denoised,
          trace_ms: traced ? e.ms : 0, ms: 0, w: 0, h: 0, renderer: viewer.software ? 'software' : 'gpu',
          reason: asked && !traced ? (why || viewer.raytrace.reason || 'the tracer did not finish this picture') : ''};
        const gl = viewer.gl;
        if (gl && (gl.drawingBufferWidth < viewer.state.sw || gl.drawingBufferHeight < viewer.state.shh))
          throw new Error(`the browser limits the image to ${gl.drawingBufferWidth} x ${gl.drawingBufferHeight} px: ask for a smaller one`);
        // (the labels' layer only when the scene puts anything there - labels, distances, an interface's bonds: a movie's
        // frames skipped a PNG decode and encode each, ~0.3 s at 1280 x 720)
        const labelled = overlayN > 0;
        const lab = labelled ? host.querySelector('canvas.mv-labels') : null;
        const place = sp && sp.legend === false ? null : (sp && sp.legend) || 'bottom-right';
        // the key's ramps (numeric colourings: B-factor, Q, local resolution, a map's distance colouring ...) drawn by
        // colourscale.js as every other export draws them - never over the picture (a free corner, the key's own corner
        // first, else a band below); its other entries (swatches, glycan symbols) as before, in the key's corner. A
        // movie's frame (frame): the whole key in its corner, as on screen - every frame the same size
        const CS = window.CelerisColourScale;
        const ramps = CS && place && !frame ? legendItems.filter(it => !it.kind && Array.isArray(it.stops) && Array.isArray(it.range)) : [];
        const others = legendItems.filter(it => !ramps.includes(it));
        const withKey = !!(place && others.length), fo0 = rs && rs.frame.kind === 'map' ? sp.objects[rs.frame.object] : null;
        const withBox = !!(fo0 && fo0.box && fo0.visible !== false), withAnn = !!(annRes && mv), withIf = !!(ifLab && mv) && !vstHidden();
        const withRes = !!(bondLab && mv) && !vstHidden();     // (the analyses' and the roving detail's residue labels)
        if ((lab && lab.width && mv) || withKey || withBox || withAnn || withIf || withRes) {
          if (mv) { mv.redraw(); await frames(1); }
          const img = new Image(); img.src = url; await img.decode();
          const out = document.createElement('canvas'); out.width = img.naturalWidth; out.height = img.naturalHeight;
          const g = out.getContext('2d'); g.drawImage(img, 0, 0);
          if (lab && lab.width && mv) g.drawImage(lab, 0, 0, out.width, out.height);
          if (withBox) drawBoxes(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1));
          if (withAnn) paintAnnotations(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1));
          if (withIf) paintIfLabels(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1), Math.max(0.8, out.width / 7 / 72 * 6.5 / 11));
          if (withRes) paintResLabels(g, out.width, out.height, out.width / Math.max(16, host.clientWidth || 1), Math.max(0.8, out.width / 7 / 72 * 6.5 / 11));   // (text for print: size 11 = 6.5 pt when the picture is printed 7 in wide - 21 px at 1600 px; lengths 85 %)
          // the key drawn at the picture's resolution (its size follows the view's: CSS px x the export's scale)
          if (withKey) {
            const dark = bg === 'white' ? false : bg === 'transparent' ? bgDark() : bgDark();
            drawLegend(g, out.width, out.height, others, place, out.width / Math.max(16, host.clientWidth || 1), dark);
          }
          url = out.toDataURL('image/png');
        }
        if (ramps.length) {
          const r = await CS.compose(url, ramps.map(it => CS.item(it)), {background: bg, bg: bg === 'white' ? '#ffffff' : viewer.background,
            bgBottom: bg === 'shown' && viewer.graphics ? viewer.graphics.bgGradient || null : null, prefer: place, forbid: withKey ? [place] : []});
          url = r.url; ex.colour_scale = r.placement;
        }
        const ihdr = u => { const hb = atob(u.slice(22, 22 + 44)), u32 = k => ((hb.charCodeAt(k) << 24) | (hb.charCodeAt(k + 1) << 16) | (hb.charCodeAt(k + 2) << 8) | hb.charCodeAt(k + 3)) >>> 0; return [u32(16), u32(20)]; };
        // the size asked exactly: the view's CSS size is rounded to whole pixels before the scale, so a shape that does
        // not divide evenly came out a pixel off (2400 x 1598 asked, 2400 x 1599 written); resampled by at most 2 px
        let [pw, ph] = ihdr(url);
        const want = [Math.round(width || 0), Math.round(height || 0)];   // (volume.js supersample averages down to this size)
        if (want[0] && want[1] && (pw !== want[0] || ph !== want[1]) && Math.abs(pw - want[0]) <= 2 && Math.abs(ph - want[1]) <= 2) {
          const img = new Image(); img.src = url; await img.decode();
          const c = document.createElement('canvas'); c.width = want[0]; c.height = want[1];
          const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, c.width, c.height);
          url = c.toDataURL('image/png'); [pw, ph] = want;
        }
        Object.assign(ex, {ms: Math.round(performance.now() - t0), w: pw, h: ph});    // (the PNG's IHDR)
        const F = displayFilters(sp);
        ex.display_filters = F;
        lastExport = ex;                               // (this picture's record, also when another export ran meanwhile)
        if (F.length) url = pngText(url, 'Comment', 'Celeris Studio: ' + filterText(F));
        return url;
      } finally {
        host.style.width = old.w; host.style.height = old.h;
        if (fitted && viewer && viewer === v0) { viewer.setCenter(cam0.ctr, 0.03); viewer.setPan(cam0.pan[0], cam0.pan[1]); viewer.setDist(cam0.dist); }
        rovHold = false;
        if (viewer) viewer.redraw();
      }
    }

    return {apply, restyle, regraph: spec => regraph(spec) || (restyle(spec), false), camera, spec: specNow, snapshot, morphAt, fade,
      stateShow, stateCount, stateXyz,
      morphInfo: () => { const H = MH(); return H ? H.info() : null; }, get morphState() { return morphNow; }, get fades() { return new Map(fades); },
      frame: () => { frameView(); viewer.redraw(); }, select, residueOf, atomOf, atomText, focusResidue, focusAtoms, unfocus: () => { if (mv && mv.chosen >= 0) { mv.unfocus(); return true; } return false; },
      get focused() { return mv ? mv.chosen : -1; }, dist,
      get viewer() { return viewer; }, get model() { return mv; }, get resolved() { return rs; }, get trace() { return mv && mv.trace; },
      get lastExport() { return lastExport; }, effective: () => effective(sp, rs && rs.frame && rs.frame.kind === 'map' ? sp.objects[rs.frame.object] : null),
      // the server's answer out of date (an alignment saved again under its name): the next update resolves again
      invalidate() { serverKey = ''; },
      get fieldSig() { return fieldSig; },
      // a change of the screen's and the lights' settings alone (regraph), with the colour key redrawn (its background);
      // false: anything else changed (the caller draws the scene)
      quiet(spec) { const ok = regraph(spec); if (ok) drawKey(); return ok; },
      liveLevel, mapStats,
      // the residues as drawn (styles, hidden objects and selections; those under a molecular surface count), 1: shown
      shownResidues: () => (seen ? seen.slice() : null),
      // each residue's place on the screen (CSS px in the view; NaN behind the eye): its C-alpha (P), else its first atom
      residueScreens() {
        const T = mv && mv.trace; if (!T) return null;
        const n = T.residues.key.length, out = new Float32Array(2 * n).fill(NaN);
        let first = firstAtoms.get(T);                 // (each residue's first atom: once per trace)
        if (!first) { first = new Int32Array(n).fill(-1); for (let i = 0; i < T.n_atoms; i++) if (first[T.res[i]] < 0) first[T.res[i]] = i; firstAtoms.set(T, first); }
        for (let r = 0; r < n; r++) {
          const a = caOf && caOf[r] >= 0 ? caOf[r] : first[r]; if (a < 0) continue;
          const q = mv.screenOf(a); if (q && isFinite(q.x)) { out[2 * r] = q.x; out[2 * r + 1] = q.y; }
        }
        return out;
      },
      // secondary structure per residue (modelgeom: 0 coil, 1 helix, 2 strand) and the residues' kinds
      secondary: () => (mv && mv.trace ? (mv.secondary || G.secondary(mv.trace)) : null),
      // a cartoon's shape while a slider is dragged (the scene's spec unchanged until it is let go)
      cartoonPreview: (sp, preview = true) => { if (mv && mv.trace) cartoon(mv.trace, sp, preview); },
      // roving detail: the residues it draws now (0: off) and where it last looked (the trace's voxels)
      get roving() { return {on: !!rov, residues: rovN, at: rovAt, hooked: !!rovHook}; },
      get styledAt() { return styledAt; },          // (the last change of styles: a traced export rests after it)
      kinds: () => (mv && mv.trace ? kindsOf(mv.trace) : null),
      // where residues landed in the last export (its camera, its size): their atoms' centroid and extent as shares of
      // the picture ({cx, cy} 0..1 from the top left; {fw, fh} the extent's share of the width / height)
      exportPlace(residues) {
        const e = lastExport, T = mv && mv.trace, VG = window.CelerisV3Geom;
        if (!e || !e.camera || !e.w || !T || !VG) return null;
        const on = new Set(residues), {s: vs, o} = G.voxToBox(viewer.head), rect = {x: 0, y: 0, w: e.w, h: e.h};
        const P = []; for (let i = 0; i < T.n_atoms; i++) if (on.has(T.res[i])) P.push([0, 1, 2].map(a => T.xyz[3 * i + a] * vs[a] + o[a]));
        if (!P.length) return null;
        const c = [0, 1, 2].map(a => P.reduce((s0, p) => s0 + p[a], 0) / P.length), q = VG.project(e.camera, c, rect);
        const pts = P.map(p => VG.project(e.camera, p, rect)).filter(p => p.front);
        const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
        return {cx: q.x / e.w, cy: q.y / e.h, fw: (maxOf(xs) + maxOf(xs, x => -x)) / e.w, fh: (maxOf(ys) + maxOf(ys, y => -y)) / e.h, atoms: P.length};
      },
      // residue r's colour as drawn ('#rrggbb'), null before a model is drawn
      residueColour(r) { if (!lastCols || r < 0 || 3 * r + 2 >= lastCols.length) return null; return '#' + [0, 1, 2].map(i => lastCols[3 * r + i].toString(16).padStart(2, '0')).join(''); },
      // (a residue's colour before the fade: color /B like /A copies it)
      residueBase(r) { const L = lastPre || lastCols; if (!L || r < 0 || 3 * r + 2 >= L.length) return null; return '#' + [0, 1, 2].map(i => L[3 * r + i].toString(16).padStart(2, '0')).join(''); },
      get atomColours() { return lastAtomCols; }, lightsOf: () => lightsOf(sp && sp.lights), fogOf,
      set handles(o) { handles = Object.assign({on: false, sel: -1}, o || {}); drawOver(); }, get handles() { return Object.assign({}, handles); },
      // the light whose handle is under (x, y) (CSS px in the view), -1: none
      lightAt(x, y) {
        const b = host.getBoundingClientRect(), L = (sp && sp.lights) || [];
        for (let i = L.length - 1; i >= 0; i--) { const s0 = lightScreen[i]; if (s0 && Math.hypot(s0.x - (x - b.left), s0.y - (y - b.top)) < 13) return i; }
        return -1;
      },
      // a surface point under (x, y): its place (A) and the outward normal there (the density's gradient of the drawn
      // volume - map or molecular surface - else from the models' centre), null where nothing is drawn
      surfaceAt(x, y) {
        if (!viewer || !viewer.head) return null;
        // the drawn atom under the pointer first (modelview's pointAt, as the viewer's own Ctrl-click focus takes it), then a
        // shown map's surface; never the model's own hidden map (a focus click off the atoms
        // would take that map's surface - 40 Å in front of the molecule - and blur the whole picture)
        let box = viewer.state && viewer.state.pointAt ? viewer.state.pointAt(x, y) : null;
        // (a residue drawn under the pointer whose nearest atom lies past pointAt's 24 px - a ribbon's edge, a close
        // view: its nearest atom all the same; 'Nothing there' only where nothing is drawn - the click focus's browser
        // test took such a pixel about one run in three)
        if (!box && mv && mv.atomAt) { const a = mv.atomAt(x, y, 1e5); if (a) { const T = mv.trace, {s: vs, o} = G.voxToBox(viewer.head); box = [0, 1, 2].map(i => T.xyz[3 * a.atom + i] * vs[i] + o[i]); } }
        const mapShown = (sp && sp.objects || []).some(o => o.type === 'map' && o.visible !== false);
        if (!box && (!mv || mapShown)) {
          const hit = viewer.pick(x, y);
          if (hit && hit.box) box = hit.box;
          else if (hit && hit.vox) box = window.CelerisV3Geom.voxToBox(hit.vox, viewer.head);
        }
        if (!box) return null;
        const hd = viewer.head, d = viewer.state.data0 || viewer.state.data, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
        const at = q => { const v = [0, 1, 2].map(i => Math.round((q[i] / ext[i] + 0.5) * sh[2 - i] - 0.5)); if (v.some((x, i) => x < 0 || x >= sh[2 - i])) return 0; return d[(v[2] * sh[1] + v[1]) * sh[2] + v[0]]; };
        const e = 1.5 / m;
        let n = [0, 1, 2].map(i => { const a = box.slice(), c = box.slice(); a[i] += e; c[i] -= e; return at(c) - at(a); });   // (toward lower density: outward)
        let ln = Math.hypot(...n);
        if (!(ln > 0)) { const c = viewer.state.ctr; n = [0, 1, 2].map(i => box[i] - c[i]); ln = Math.hypot(...n) || 1; }
        n = n.map(x => x / ln);
        const cam = viewer.camera(), R = cam.rot, toEye = [R[6], R[7], R[8]];          // (the normal on the viewer's side)
        if (n[0] * toEye[0] + n[1] * toEye[1] + n[2] * toEye[2] < -0.2) n = n.map(x => -x);
        const pa = aOfBox(box), k = perA();
        return {position: pa.map(v => +v.toFixed(2)), normal: n, box, aPerBox: 1 / k};
      },
      boxOfA: a => boxOfA(a), aOfBox: b => aOfBox(b), redrawOver: drawOver, set gizmos(fn) { gizmoFn = fn; drawOver(); },
      // the clip shown at once while a control or the wheel moves it (no restyle, no undo step: the command at the end
      // makes the step; the scene's spec untouched - the next restyle draws its own clip); c: a spec clip or null
      liveClip(c) {
        if (!mv || !sp) return false;
        mv.set(Object.assign({clip: 'off'}, clipOpts(c) || {}));
        return true;
      },
      // the depth extent along the view of the visible atoms (text: of a selection's), A from the centre of rotation
      // along the view, negative toward the viewer - as the clip planes: {front (nearest the viewer), back}; null: none
      clipExtent(text = null) {
        if (!mv || !viewer || !viewer.head) return null;
        const T = mv.trace, hd = viewer.head, {s, o} = G.voxToBox(hd), X = T.xyz, kinds = G.kinds(T), k = perA();
        const cam = viewer.camera(), r = cam.rot, c = cam.ctr;
        const m = text ? select(text) : null;
        if (m && !m.some(Boolean)) return null;
        const on = m ? i => m[T.res[i]] === 1 : i => (!seen || seen[T.res[i]]) && kinds[T.res[i]] !== G.WATER;
        const step = m ? 1 : Math.max(1, Math.floor(T.n_atoms / 50000));
        let lo = Infinity, hi = -Infinity;
        for (let i = 0; i < T.n_atoms; i += step) {
          if (!on(i)) continue;
          let z = 0; for (let a = 0; a < 3; a++) z += (X[3 * i + a] * s[a] + o[a] - c[a]) * r[6 + a];
          z = -z / k; if (z < lo) lo = z; if (z > hi) hi = z;
        }
        return lo <= hi ? {front: lo, back: hi} : null;
      },
      liveCut(k, depth) { if (!rs || rs.frame.kind !== 'map' || rs.frame.object !== k || mv || !sp.objects[k].cut) return false; viewer.setCut(sp.objects[k].cut.mode, depth); return true; }, get overlays() { return [...ovl].map(([k, e]) => ({object: k, segments: e.n || 0, level: e.level, ready: !!e.data})); },
      get legend() { return legendItems.slice(); },
      // the annotations as resolved at the last restyle (studioannot resolve: byId, values, warnings), null: none
      get annotations() { return annRes; },
      // the analyses (web/studioanalysis.js runner: get, wait, all) and the roving detail (a transient overlay)
      get analysis() { return analysisRunner(); }, analysisWait: id => (analysisRunner() ? anl.wait(id) : Promise.resolve(null)),
      detail: (o, at) => detailSet(o, at), get detailState() { return detailInfo(); }, displayFilters: () => displayFilters(sp), get field() { return rs && rs.frame && fieldSig ? fields.get(rs.frame.key) || null : null; },
      drawKey,
      residueIndex: (obj, key) => resIdx ? resIdx.get(obj + '|' + key) : undefined,
      // the interface's labels as drawn in the view (CSS px: key, box, anchor), the one under a point, and a label moved
      // while it is dragged (dx, dy: its box's centre from its anchor, view px; null: as in the spec)
      get ifLabelBoxes() { return ifBoxes.slice(); }, ifLabelAt: (x, y) => { const FL = window.CelerisStudioIfLabels; return FL ? FL.hit(ifBoxes, x, y) : null; },
      ifLabelMove(m) { ifMove = m || null; drawOver(); }, get ifLabels() { return ifLab; },
      get placement() { return place; },
      // (an empty scene: a draw still waiting for its answer is dropped - it would make a viewer again and hand back the
      // scene before - and the next scene loads its map and overlays afresh)
      dispose() {
        gen++;
        if (place) place.dispose(); if (mv) mv.dispose(); if (viewer) viewer.dispose(); mv = viewer = place = null;
        rs = null; frameUrl = ''; framesOf = ''; traceKey = ''; serverKey = ''; ovl.clear();
      }};
  }
  window.CelerisStudioScene = {create, numRange, zoneStep, histOf, rmsOf, within, planesOf, SEQ, seqColours, pngText, filterText, CHAIN, BOND, SCHEMES, scheme, presets, modeOf, presetKey, PRESET_ALIASES, effective, pngDpi, STUDIO_MODES, RAMPS, rampColour, drawLegend};
})();
