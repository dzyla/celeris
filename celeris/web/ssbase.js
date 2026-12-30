// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio scene, part 1 of studioscene.js: what needs no scene - the chain / element / scheme colours, the Studio's
// looks (STUDIO_MODES) and their names, ramps, the legend and SNFG glyphs on a 2D canvas, clip planes, the effective
// settings of a spec, PNG chunks (print size, text), a map's histogram and rms, atoms within a distance, zones.
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts = {};  // what this script's files share while they load (studioscene.js: the list)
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
  // a level of the scene's form -> map units: a number as it is; {sigma: k} = the map file's mean + k sd (ChimeraX's
  // sdLevel), {rms: k} = k x the file's root-mean-square value about zero (ChimeraX's rmsLevel); sd and mean from the
  // payload's header (gallery.map_sd); null when the map's sd is not known yet
  function levelValue(L, sd, mean) {
    if (typeof L === 'number') return L;
    if (!L || !(sd > 0)) return null;
    const mu = Number.isFinite(+mean) ? +mean : 0;
    if (L.rms != null) return L.rms * Math.sqrt(mu * mu + sd * sd);
    return L.sigma != null ? mu + L.sigma * sd : null;
  }
  Object.assign(SSP, {V, G, SYM, ATTR, SCOL, CHAIN, SS, CARBON, GREY, BOND, REP, SCHEMES, NA_SCHEMES, SEQ, seqOf,
    seqColours, STUDIO_MODES, PRESET_ALIASES, presetKey, RAMPS, RAINBOW, hex, rainbowColour, rampColour, drawLegend,
    sleep, rowsHash, maxOf, planesOf, frames, modeOf, presets, effective, scheme, naView, pngDpi, pngText,
    displayFilters, filterText, histOf, rmsOf, within, zoneStep, numRange, levelValue});
})();
