// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's colour model (flexible colouring of chains, waters, elements; docs/studio.md "Colours"): one model
// for every model object -
//   base   each model's scheme (color_by: chain - its palette, chain_colors, in palette_order -, entity, a residue scheme
//          below, a value ramp, one colour) and the scene's element table, carbons, waters and ions (spec coloring);
//   layers the scene's colour layers in order (reps with style keep: a colour, a scheme, carbons, lighten / darken ...);
//   modifiers fade (everything but a selection toward the background).
// Pure parts (palettes, tables, the residue schemes on a trace, atom colours, themes, the readable stack, commands) run
// in node (tests/test_studio_colours.py on a stand-in trace); studioscene.js calls scheme / atomColours / water and ion
// displays; studiocmd.js gets the commands (register): color ... carbons | like | lighten | palette | resname | delete |
// clear, palette, elements, waters, ions, fade, theme; studio.js mounts panel() as the Colours tab.
//   CelerisStudioColour.scheme(by, T, env) -> {at(r) -> [r, g, b] | null, legend, warn}; .atomColours(T, o) -> Uint8Array
//   (4 per atom; alpha 0: modelview's own colour) | null; .waterIonDisplay(T, coloring, kinds, select, within) ->
//   {code, scale} per residue | null; .themeOf(spec), .applyTheme(spec, theme); .stack(spec, names); .register(C, SUG)
(function (root) {
  'use strict';
  const NODE = typeof module !== 'undefined' && !!module.exports;
  const MG = () => (NODE ? require('./modelgeom.js') : root.CelerisModelGeom);
  const own = (o, k) => !!o && Object.prototype.hasOwnProperty.call(o, k);
  const hexOf = h => [1, 3, 5].map(i => parseInt(String(h).slice(i, i + 2), 16));
  const toHex = c => '#' + c.map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('');
  const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
  // THE fade (one implementation: the colour fade - coloring.fade, `fade`, the Colours tab -, the interface's
  // faded / greyed rest - coloring.fade select interface - and roving detail's 'fade the rest'): a colour toward an rgb
  // target by amount, or toward its own grey, lightened (to 'desaturate': 0.55 x its luminance + 0.45 x 190 - the
  // interface's greyed rest at amount 1, pixel for pixel)
  const fadeColour = (c, to, amount) => {
    if (to === 'desaturate') { const l = 0.55 * (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) + 0.45 * 190; return mix(c, [l, l, l], amount); }
    return mix(c, to, amount);
  };
  const HEX = /^#[0-9a-f]{6}$/i;

  // ------------------------------------------------------------------ palettes (chain_colors; studioscene SCHEMES / SEQ take them)
  // Tol light / vibrant (Paul Tol's qualitative schemes, colour-blind safe), named (CSS named colours: tan, sky blue,
  // plum, light green, salmon ...), primary (saturated, distinct), greys (publication figures in grey: dark and light in
  // turn), cellular (an illustration's flat colours: studioplace.js PALETTES.cellular)
  const PALETTES = {
    tol_light: ['#77AADD', '#EE8866', '#EEDD88', '#FFAABB', '#99DDFF', '#44BB99', '#BBCC33', '#AAAA00', '#DDDDDD'],
    tol_vibrant: ['#0077BB', '#33BBEE', '#009988', '#EE7733', '#CC3311', '#EE3377', '#BBBBBB'],
    named: ['#D2B48C', '#87CEEB', '#DDA0DD', '#90EE90', '#FA8072', '#D3D3D3', '#FF69B4', '#FFD700', '#1E90FF', '#9370DB', '#40E0D0', '#F4A460'],
    primary: ['#2FB84F', '#2CC5D3', '#D64FD6', '#E8D23A', '#F07E6E', '#6F86F2', '#F2992E', '#A8A8A8', '#3DA3E8', '#C2E04A'],
    greys: ['#4D4D4D', '#B3B3B3', '#7A7A7A', '#D6D6D6', '#606060', '#C4C4C4', '#8F8F8F', '#E3E3E3'],
    cellular: ['#8E6BBF', '#E3A33B', '#3FA9A0', '#4E8A55', '#E88FB2', '#6A97D6', '#D9714A', '#A7B85A', '#C77DCB', '#7FB8D9'],
  };
  // a palette's old name (viewspec.py CHOICE_ALIASES: classic is named); not listed (enumerable false)
  const PAL_ALIASES = Object.freeze({classic: 'named'});
  for (const [a, n] of Object.entries(PAL_ALIASES)) Object.defineProperty(PALETTES, a, {value: PALETTES[n], enumerable: false});
  const palKey = n => (Object.hasOwn(PAL_ALIASES, n) ? PAL_ALIASES[n] : n);
  // sequential (matplotlib's perceptually uniform maps): the chains along the ramp in their order
  const SEQ = {
    magma: ['#000004', '#180F3D', '#440F76', '#721F81', '#9E2F7F', '#CD4071', '#F1605D', '#FD9668', '#FEC98D', '#FCFDBF'],
    plasma: ['#0D0887', '#47039F', '#7301A8', '#9C179E', '#BD3786', '#D8576B', '#ED7953', '#FA9E3B', '#FDC926', '#F0F921'],
  };
  // the panel's library [name, label, note]; every name is a chain_colors value (viewspec CHAIN_COLORS)
  // (the Graphics panel's chain colours list the same names and labels: studio.js RG)
  const LIBRARY = [['studio', 'Studio bright'], ['okabe_ito', 'Okabe-Ito', 'colour-blind safe'], ['tol_bright', 'Tol bright', 'colour-blind safe'],
    ['muted', 'Tol muted', 'colour-blind safe'], ['tol_light', 'Tol light', 'colour-blind safe'], ['tol_vibrant', 'Tol vibrant', 'colour-blind safe'],
    ['ibm', 'IBM', 'colour-blind safe'], ['pastel', 'Pastel'], ['goodsell', 'Goodsell pastel'], ['illustrative', 'Illustrative', 'nucleic acids rose'],
    ['cellular', 'Cellular'], ['named', 'Named colours'], ['primary', 'Primary'], ['vivid', 'Vivid'], ['greys', 'Greys'],
    ['viridis', 'Viridis', 'sequential'], ['cividis', 'Cividis', 'sequential'], ['magma', 'Magma', 'sequential'], ['plasma', 'Plasma', 'sequential']];
  const NAMES = LIBRARY.map(x => x[0]);
  // a palette's order (spec coloring.order / an object's palette_order): reverse, or shuffled by a seed (mulberry32)
  function orderList(list, order) {
    if (!order || !list) return list;
    if (order === 'reverse') return list.slice().reverse();
    const m = /^shuffle:(\d+)$/.exec(order); if (!m) return list;
    let a = (+m[1] >>> 0) || 1;
    const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const out = list.slice();
    for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
    return out;
  }

  // ------------------------------------------------------------------ element colours (spec coloring.elements)
  // studio: the viewer's own (modelgeom ELEM); cpk: RasMol's CPK colours; jmol: Jmol's table; soft: muted tones for figures
  const ELEMENT_TABLES = {
    studio: null,
    cpk: {C: '#C8C8C8', O: '#F00000', N: '#8F8FFF', S: '#FFC832', H: '#FFFFFF', P: '#FFA500', CL: '#00FF00', B: '#00FF00', BR: '#A52A2A',
      I: '#A020F0', F: '#DAA520', SI: '#DAA520', AU: '#DAA520', FE: '#FFA500', BA: '#FFA500', NA: '#0000FF', MG: '#228B22', ZN: '#A52A2A',
      CU: '#A52A2A', NI: '#A52A2A', CA: '#808090', MN: '#808090', TI: '#808090', CR: '#808090', AG: '#808090', LI: '#B22222', HE: '#FFC0CB',
      K: '#FF1493', SE: '#FFA500', CO: '#FF1493', CD: '#FF1493', HG: '#FF1493'},
    jmol: {C: '#909090', N: '#3050F8', O: '#FF0D0D', S: '#FFFF30', P: '#FF8000', H: '#FFFFFF', F: '#90E050', CL: '#1FF01F', BR: '#A62929',
      I: '#940094', FE: '#E06633', ZN: '#7D80B0', MG: '#8AFF00', CA: '#3DFF00', NA: '#AB5CF2', K: '#8F40D4', MN: '#9C7AC7', CU: '#C88033',
      CO: '#F090A0', NI: '#50D050', SE: '#FFA100', CD: '#FFD98F', HG: '#B8B8D0', LI: '#CC80FF', B: '#FFB5B5', SI: '#F0C8A0'},
    soft: {C: '#B4B9C0', N: '#6F8FD8', O: '#D9706B', S: '#E3C25E', P: '#E59A5C', SE: '#E5A25C', H: '#F2F2F2', F: '#9CCF8A', CL: '#8CC78A',
      BR: '#B07A63', I: '#9B7BB8', FE: '#C98A5E', ZN: '#8E93C4', MG: '#8CC98C', CA: '#9FC79F', NA: '#A992D6', K: '#A992D6', MN: '#B092C0',
      CU: '#C9966B', CO: '#D79BB0', NI: '#8FC48F'},
  };
  const TABLE_NAMES = {studio: 'Studio', cpk: 'CPK (RasMol)', jmol: 'Jmol', soft: 'Soft'};
  // the elements the panel shows (each editable): common heteroatoms, metals, halogens
  const PANEL_ELEMENTS = ['N', 'O', 'S', 'P', 'SE', 'FE', 'ZN', 'MG', 'CA', 'MN', 'CU', 'NA', 'K', 'F', 'CL', 'BR', 'I'];
  const ELEMENT_SYMBOL = /^[A-Za-z]{1,2}$/;
  function elementHex(e, table) {
    const k = String(e).toUpperCase(), T = ELEMENT_TABLES[table] || null, base = (MG() && MG().ELEM) || {};
    return (T && T[k]) || base[k] || '#d080d0';
  }
  // the van der Waals radii modelview draws balls and spheres with (modelview.js VDW_R: tests check they agree) and the
  // ions' radii (Shannon 1976, six-coordinate; Fe 2+ and Mn 2+ high spin)
  const VDW_R = {H: 1.1, C: 1.7, N: 1.55, O: 1.52, S: 1.8, P: 1.8, SE: 1.9, F: 1.47, CL: 1.75, BR: 1.85, I: 1.98, MG: 1.73, ZN: 1.39, FE: 1.94, CA: 2.31, NA: 2.27, K: 2.75, MN: 1.97};
  const IONIC = {LI: 0.76, NA: 1.02, K: 1.38, RB: 1.52, CS: 1.67, MG: 0.72, CA: 1.00, SR: 1.18, BA: 1.35, MN: 0.83, FE: 0.78, CO: 0.745,
    NI: 0.69, CU: 0.73, ZN: 0.74, CD: 0.95, HG: 1.02, AL: 0.535, F: 1.33, CL: 1.81, BR: 1.96, I: 2.20};

  // ------------------------------------------------------------------ residue tables
  const ALIAS = {MSE: 'MET', HIE: 'HIS', HID: 'HIS', HIP: 'HIS', HSD: 'HIS', HSE: 'HIS', CYX: 'CYS', SEP: 'SER', TPO: 'THR', PTR: 'TYR', MLY: 'LYS', CSO: 'CYS'};
  const resOf = nm => { const s = String(nm || '').trim().toUpperCase(); return ALIAS[s] || s; };
  // residue type: [key, label, colour, residues]
  const RESTYPE = [['positive', 'Positive (K, R, H)', '#3B6FD8', ['LYS', 'ARG', 'HIS']], ['negative', 'Negative (D, E)', '#D64541', ['ASP', 'GLU']],
    ['polar', 'Polar (S, T, N, Q)', '#3FA65A', ['SER', 'THR', 'ASN', 'GLN']], ['hydrophobic', 'Hydrophobic (A, V, L, I, M)', '#C9CDD3', ['ALA', 'VAL', 'LEU', 'ILE', 'MET']],
    ['aromatic', 'Aromatic (F, W, Y)', '#9B6BC9', ['PHE', 'TRP', 'TYR']], ['special', 'Special (G, P, C)', '#E89A3C', ['GLY', 'PRO', 'CYS']]];
  // Clustal X's residue colours (Thompson et al. 1997), per residue - without the alignment's conservation rule
  const CLUSTAL = [['hydrophobic', 'Hydrophobic (A, I, L, M, F, W, V)', '#80A0F0', ['ALA', 'ILE', 'LEU', 'MET', 'PHE', 'TRP', 'VAL']],
    ['positive', 'Positive (K, R)', '#F01505', ['LYS', 'ARG']], ['negative', 'Negative (D, E)', '#C048C0', ['ASP', 'GLU']],
    ['polar', 'Polar (N, Q, S, T)', '#15C015', ['ASN', 'GLN', 'SER', 'THR']], ['cys', 'Cysteine', '#F08080', ['CYS']],
    ['gly', 'Glycine', '#F09048', ['GLY']], ['pro', 'Proline', '#C0C000', ['PRO']], ['aromatic', 'Aromatic (H, Y)', '#15A4A4', ['HIS', 'TYR']]];
  const classOf = list => { const m = {}; for (const [k, , c, rs] of list) for (const r of rs) m[r] = {k, c}; return m; };
  const RESTYPE_OF = classOf(RESTYPE), CLUSTAL_OF = classOf(CLUSTAL);
  // by residue name (RasMol's 'shapely' colours; the scene's residue_colors over them)
  const SHAPELY = {ALA: '#8CFF8C', GLY: '#FFFFFF', LEU: '#455E45', SER: '#FF7042', VAL: '#FF8CFF', THR: '#B84C00', LYS: '#4747B8',
    ASP: '#A00042', ILE: '#004C00', ASN: '#FF7C70', GLU: '#660000', PRO: '#525252', ARG: '#00007C', PHE: '#534C42', GLN: '#FF4C4C',
    TYR: '#8C704C', HIS: '#7070FF', CYS: '#FFFF70', MET: '#B8A042', TRP: '#4F4600',
    A: '#A0A0FF', C: '#FF8C4B', G: '#FF7070', T: '#A0FFA0', U: '#FF8080', DA: '#A0A0FF', DC: '#FF8C4B', DG: '#FF7070', DT: '#A0FFA0'};
  // the largest solvent-accessible area of each residue (Tien et al. 2013, theoretical; Å²): relative SASA's denominator
  const MAX_ASA = {ALA: 129, ARG: 274, ASN: 195, ASP: 193, CYS: 167, GLN: 225, GLU: 223, GLY: 104, HIS: 224, ILE: 197, LEU: 201, LYS: 236,
    MET: 224, PHE: 240, PRO: 159, SER: 155, THR: 172, TRP: 285, TYR: 263, VAL: 174};
  // ramps (low -> high)
  const RAMPS = {
    burial: {title: 'Burial (1 − relative SASA)', unit: '', stops: ['#F3F6F9', '#A9C8E2', '#4F86BF', '#1D3F73'], range: [0, 1]},
    distance: {title: 'Distance', unit: 'Å', stops: ['#C9362B', '#F08A4B', '#F7D58B', '#F4F6F8', '#9DBAD8', '#4A6FA8'], range: [0, 20]},
    depth: {title: 'Distance from the centre', unit: 'Å', stops: ['#3B0F70', '#5B3C9B', '#2C728E', '#28AE80', '#B5DE2B', '#FDE725'], range: null},
  };
  function ramp(stops, t) {
    t = Math.max(0, Math.min(1, isFinite(t) ? t : 0.5));
    const n = stops.length - 1, k = Math.min(n - 1, Math.floor(t * n)), u = t * n - k;
    return mix(hexOf(stops[k]), hexOf(stops[k + 1]), u);
  }
  // the schemes this module computes (viewspec RES_SCHEMES)
  const OWN = new Set(['restype', 'clustal', 'resname', 'contact', 'burial', 'distance', 'depth', 'alternate']);
  const SCHEME_LABEL = {restype: 'residue type', clustal: 'Clustal X colours', resname: 'residue name', contact: 'the partner chain in contact',
    burial: 'burial', distance: 'distance', depth: 'distance from the centre', alternate: 'alternating residues'};

  // ------------------------------------------------------------------ colour operations
  function rgb2hsl([r, g, b]) {
    r /= 255; g /= 255; b /= 255;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2;
    if (mx === mn) return [0, 0, l];
    const d = mx - mn, s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
    const h = mx === r ? (g - b) / d + (g < b ? 6 : 0) : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return [h / 6, s, l];
  }
  function hsl2rgb([h, s, l]) {
    if (!s) return [l, l, l].map(v => Math.round(255 * v));
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
    const f = t => { t = (t + 1) % 1; return t < 1 / 6 ? p + (q - p) * 6 * t : t < 0.5 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p; };
    return [f(h + 1 / 3), f(h), f(h - 1 / 3)].map(v => Math.round(255 * v));
  }
  const ADJUST = ['lighten', 'darken', 'desaturate', 'saturate'];
  function adjust(c, op, a) {
    a = Math.max(0, Math.min(1, +a));
    if (op === 'lighten') return mix(c, [255, 255, 255], a);
    if (op === 'darken') return mix(c, [0, 0, 0], a);
    const [h, s, l] = rgb2hsl(c);
    if (op === 'desaturate') return hsl2rgb([h, s * (1 - a), l]);
    if (op === 'saturate') return hsl2rgb([h, s + (1 - s) * a, l]);
    return c.slice();
  }
  const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  const shade = c => (lum(c) > 0.45 ? adjust(c, 'darken', 0.28) : adjust(c, 'lighten', 0.35));   // (alternate: the odd residues)

  // ------------------------------------------------------------------ per-trace values (cached)
  const memo = new WeakMap();
  function cached(T, key, make) {
    let m = memo.get(T); if (!m) memo.set(T, (m = new Map()));
    if (!m.has(key)) m.set(key, make());
    return m.get(key);
  }
  const ap = T => T.apix || 1;
  function byResidue(T) {
    return cached(T, 'byres', () => {
      const n = T.residues.key.length, cnt = new Int32Array(n + 1);
      for (let i = 0; i < T.n_atoms; i++) cnt[T.res[i] + 1]++;
      for (let r = 0; r < n; r++) cnt[r + 1] += cnt[r];
      const order = new Int32Array(T.n_atoms), at = cnt.slice(0, n);
      for (let i = 0; i < T.n_atoms; i++) order[at[T.res[i]]++] = i;
      return {start: cnt, order};
    });
  }
  function gridOf(T, take, cell) {
    const X = T.xyz, s = ap(T) / cell, g = new Map();
    for (let i = 0; i < T.n_atoms; i++) if (take(i)) {
      const k = Math.floor(X[3 * i] * s) + ',' + Math.floor(X[3 * i + 1] * s) + ',' + Math.floor(X[3 * i + 2] * s);
      let L = g.get(k); if (!L) g.set(k, (L = [])); L.push(i);
    }
    return g;
  }
  // each residue's nearest residue of another chain within 4 A (heavy atoms; waters neither side) -> residue | -1
  const CONTACT_A = 4.0;
  function contacts(T, kinds, W) {
    return cached(T, 'contact', () => {
      const R = T.residues, n = R.key.length, X = T.xyz, a = ap(T), out = new Int32Array(n).fill(-1), best = new Float32Array(n).fill(Infinity);
      const wet = i => kinds[T.res[i]] === W, g = gridOf(T, i => !wet(i), CONTACT_A), s = a / CONTACT_A, ch = r => R.obj[r] + '|' + R.chain[r];
      for (let i = 0; i < T.n_atoms; i++) {
        const r = T.res[i]; if (kinds[r] === W) continue;
        const gx = Math.floor(X[3 * i] * s), gy = Math.floor(X[3 * i + 1] * s), gz = Math.floor(X[3 * i + 2] * s), c0 = ch(r);
        for (let p = -1; p <= 1; p++) for (let q = -1; q <= 1; q++) for (let w = -1; w <= 1; w++) {
          const L = g.get((gx + p) + ',' + (gy + q) + ',' + (gz + w)); if (!L) continue;
          for (const j of L) {
            const rj = T.res[j]; if (rj === r || ch(rj) === c0) continue;
            const dx = X[3 * i] - X[3 * j], dy = X[3 * i + 1] - X[3 * j + 1], dz = X[3 * i + 2] - X[3 * j + 2], d = Math.sqrt(dx * dx + dy * dy + dz * dz) * a;
            if (d <= CONTACT_A && d < best[r]) { best[r] = d; out[r] = rj; }
          }
        }
      }
      return out;
    });
  }
  // relative burial per residue: 1 - SASA / max (Shrake & Rupley 1973: points on spheres of van der Waals + 1.4 A;
  // Tien et al. 2013's maxima); each model alone (other models in the scene do not bury it), waters out; NaN: no maximum
  function burial(T, kinds, W) {
    return cached(T, 'burial', () => {
      const R = T.residues, n = R.key.length, X = T.xyz, a = ap(T), P = 1.4, VDW = (MG() && MG().VDW) || {};
      const N = T.n_atoms > 400000 ? 12 : T.n_atoms > 100000 ? 24 : 48, pts = [];
      for (let k = 0; k < N; k++) {                 // (a golden-section spiral of unit vectors)
        const z = 1 - (2 * k + 1) / N, rr = Math.sqrt(1 - z * z), ph = k * Math.PI * (3 - Math.sqrt(5));
        pts.push([rr * Math.cos(ph), rr * Math.sin(ph), z]);
      }
      const rad = new Float32Array(T.n_atoms), take = i => kinds[T.res[i]] !== W;
      for (let i = 0; i < T.n_atoms; i++) rad[i] = (VDW[String(T.element[i]).toUpperCase()] || 1.8) + P;
      const cell = 2 * (2.0 + P), g = gridOf(T, take, cell), s = a / cell, area = new Float64Array(n);
      const pos = i => [X[3 * i] * a, X[3 * i + 1] * a, X[3 * i + 2] * a];
      for (let i = 0; i < T.n_atoms; i++) {
        if (!take(i)) continue;
        const r = T.res[i], ob = R.obj[r], xi = pos(i), ri = rad[i];
        const gx = Math.floor(X[3 * i] * s), gy = Math.floor(X[3 * i + 1] * s), gz = Math.floor(X[3 * i + 2] * s), nb = [];
        for (let p = -1; p <= 1; p++) for (let q = -1; q <= 1; q++) for (let w = -1; w <= 1; w++) {
          const L = g.get((gx + p) + ',' + (gy + q) + ',' + (gz + w)); if (!L) continue;
          for (const j of L) {
            if (j === i || R.obj[T.res[j]] !== ob) continue;
            const xj = pos(j), d2 = (xi[0] - xj[0]) ** 2 + (xi[1] - xj[1]) ** 2 + (xi[2] - xj[2]) ** 2, lim = ri + rad[j];
            if (d2 < lim * lim) nb.push(j);
          }
        }
        let free = 0;
        for (const u of pts) {
          const px = xi[0] + ri * u[0], py = xi[1] + ri * u[1], pz = xi[2] + ri * u[2];
          let ok = true;
          for (const j of nb) { const rj = rad[j], dx = px - X[3 * j] * a, dy = py - X[3 * j + 1] * a, dz = pz - X[3 * j + 2] * a; if (dx * dx + dy * dy + dz * dz < rj * rj) { ok = false; break; } }
          if (ok) free++;
        }
        area[r] += 4 * Math.PI * ri * ri * free / N;
      }
      const out = new Float32Array(n).fill(NaN);
      for (let r = 0; r < n; r++) { const m = MAX_ASA[resOf(R.name[r])]; if (m) out[r] = Math.max(0, Math.min(1, 1 - area[r] / m)); }
      return {burial: out, sasa: Float32Array.from(area), points: N};
    });
  }
  // each residue's nearest distance (A) to the atoms of the residues in mask, up to cap (farther: cap): the selected
  // atoms binned in cells, each atom checked against the occupied cells nearer than its residue's best so far
  function distances(T, mask, cap = 60) {
    const n = T.residues.key.length, X = T.xyz, a = ap(T), out = new Float32Array(n).fill(cap);
    let ns = 0; for (let i = 0; i < T.n_atoms; i++) if (mask[T.res[i]]) ns++;
    if (!ns) return null;
    // (cells of 4 A; coarser when the selection is large, so cells x atoms stays bounded)
    let cell = 4, g;
    for (;;) { g = gridOf(T, i => !!mask[T.res[i]], cell); if (g.size * T.n_atoms < 2e8 || cell >= 32) break; cell *= 2; }
    const cells = [...g.entries()].map(([k, L]) => { const [x, y, z] = k.split(',').map(Number); return {lo: [x * cell, y * cell, z * cell], L}; });
    for (let i = 0; i < T.n_atoms; i++) {
      const r = T.res[i];
      if (mask[r]) { out[r] = 0; continue; }
      const px = X[3 * i] * a, py = X[3 * i + 1] * a, pz = X[3 * i + 2] * a;
      let best = out[r];
      for (const c of cells) {
        const dx = Math.max(c.lo[0] - px, 0, px - c.lo[0] - cell), dy = Math.max(c.lo[1] - py, 0, py - c.lo[1] - cell), dz = Math.max(c.lo[2] - pz, 0, pz - c.lo[2] - cell);
        if (dx * dx + dy * dy + dz * dz >= best * best) continue;
        for (const j of c.L) { const ex = px - X[3 * j] * a, ey = py - X[3 * j + 1] * a, ez = pz - X[3 * j + 2] * a, d2 = ex * ex + ey * ey + ez * ez; if (d2 < best * best) best = Math.sqrt(d2); }
      }
      out[r] = best;
    }
    return out;
  }
  // each residue's distance (A, its atoms' centre) from its model's centre (the model's atoms but waters)
  function depths(T, kinds, W) {
    return cached(T, 'depth', () => {
      const R = T.residues, n = R.key.length, X = T.xyz, a = ap(T), cm = new Map(), rc = new Float64Array(3 * n), rn = new Int32Array(n);
      for (let i = 0; i < T.n_atoms; i++) {
        const r = T.res[i]; rc[3 * r] += X[3 * i]; rc[3 * r + 1] += X[3 * i + 1]; rc[3 * r + 2] += X[3 * i + 2]; rn[r]++;
        if (kinds[r] === W) continue;
        const o = R.obj[r]; let c = cm.get(o); if (!c) cm.set(o, (c = [0, 0, 0, 0]));
        c[0] += X[3 * i]; c[1] += X[3 * i + 1]; c[2] += X[3 * i + 2]; c[3]++;
      }
      const out = new Float32Array(n).fill(NaN), max = new Map();
      for (let r = 0; r < n; r++) {
        const c = cm.get(R.obj[r]); if (!c || !rn[r]) continue;
        const d = Math.hypot(rc[3 * r] / rn[r] - c[0] / c[3], rc[3 * r + 1] / rn[r] - c[1] / c[3], rc[3 * r + 2] / rn[r] - c[2] / c[3]) * a;
        out[r] = d; if (kinds[r] !== W) max.set(R.obj[r], Math.max(max.get(R.obj[r]) || 0, d));
      }
      return {depth: out, max};
    });
  }

  // ------------------------------------------------------------------ a residue scheme on a trace
  // env: {kinds (per residue: modelgeom kinds), select(text, object) -> mask, chainColour(r) -> [r, g, b], table (the
  // scene's residue_colors), from (distance: a selection), range, object (the model's number)}
  // -> {at(r) -> [r, g, b] | null (grey), legend, warn}
  function scheme(by, T, env) {
    const G = MG(), R = T.residues, kinds = env.kinds, P = G.PROTEIN, NA = G.NUCLEIC, W = G.WATER;
    const swatches = (title, list, used) => ({kind: 'swatches', title, unit: '', entries: list.filter(x => used.has(x[0])).map(([, l, c]) => ({color: c, label: l})), by});
    if (by === 'restype' || by === 'clustal') {
      const OF = by === 'restype' ? RESTYPE_OF : CLUSTAL_OF, used = new Set();
      for (let r = 0; r < R.key.length; r++) if (kinds[r] === P && OF[resOf(R.name[r])] && R.obj[r] === env.object) used.add(OF[resOf(R.name[r])].k);
      return {at: r => { const c = kinds[r] === P ? OF[resOf(R.name[r])] : null; return c ? hexOf(c.c) : null; },
        legend: swatches(by === 'restype' ? 'Residue type' : 'Clustal X colours', by === 'restype' ? RESTYPE : CLUSTAL, used)};
    }
    if (by === 'resname') {
      const tab = env.table || {};
      return {at: r => { if (kinds[r] !== P && kinds[r] !== NA) { const t = tab[resOf(R.name[r])]; return t ? hexOf(t) : null; }
        const raw = String(R.name[r] || '').trim().toUpperCase(), nm = resOf(raw), c = tab[raw] || tab[nm] || SHAPELY[nm]; return c ? hexOf(c) : null; }, legend: null};   // (a modified residue's own entry first: MSE, then MET's)
    }
    if (by === 'contact') {
      const part = contacts(T, kinds, W), seen = new Map();
      for (let r = 0; r < R.key.length; r++) if (R.obj[r] === env.object && part[r] >= 0) { const p = part[r], k = R.obj[p] + '|' + R.chain[p]; if (!seen.has(k)) seen.set(k, p); }
      const entries = [...seen.values()].sort((a, b) => R.obj[a] - R.obj[b] || String(R.chain0[a]).localeCompare(String(R.chain0[b]))).slice(0, 10).map(p => ({color: toHex(env.chainColour(p)), label: `touching chain ${R.chain0[p]}${R.obj[p] !== env.object ? ' (#' + (R.obj[p] + 1) + ')' : ''}`}));
      entries.push({color: toHex(mix([120, 126, 136], [232, 234, 237], 0.7)), label: `no contact within ${CONTACT_A} Å (paler)`});
      return {at: r => { if (kinds[r] === W) return null; const p = part[r]; return p >= 0 ? env.chainColour(p) : mix(env.chainColour(r), [232, 234, 237], 0.7); },
        legend: {kind: 'swatches', title: 'Contacts, by the partner chain', unit: '', entries, by}};
    }
    if (by === 'burial') {
      const B = burial(T, kinds, W).burial, rg = env.range || RAMPS.burial.range, S = RAMPS.burial.stops;
      return {at: r => (isNaN(B[r]) ? null : ramp(S, (B[r] - rg[0]) / (rg[1] - rg[0]))), legend: {title: RAMPS.burial.title, unit: '', stops: S, range: rg, by}};
    }
    if (by === 'distance') {
      const from = env.from || '', mask = from ? env.select(from, null) : null;
      if (!mask || !mask.some(v => v)) return {at: () => null, legend: null, warn: `colour by distance: ${from || 'no selection given'} names no residue`};
      const rg = env.range || RAMPS.distance.range, cap = Math.max(rg[0], rg[1]) * 1.5 + 4, D = cached(T, `dist|${cap}|${from}`, () => distances(T, mask, cap)), S = RAMPS.distance.stops;   // (the cap in the key: a wider range is not read from distances cut for a narrower one), S = RAMPS.distance.stops;
      return {at: r => (kinds[r] === W ? null : ramp(S, (D[r] - rg[0]) / (rg[1] - rg[0]))),
        legend: {title: `Distance from ${from}`, unit: 'Å', stops: S, range: rg, by}};
    }
    if (by === 'depth') {
      const Dp = depths(T, kinds, W), rg = env.range || [0, Math.max(1, Math.ceil(Dp.max.get(env.object) || 1))], S = RAMPS.depth.stops;
      return {at: r => (isNaN(Dp.depth[r]) || kinds[r] === W ? null : ramp(S, (Dp.depth[r] - rg[0]) / (rg[1] - rg[0]))), legend: {title: RAMPS.depth.title, unit: 'Å', stops: S, range: rg, by}};
    }
    if (by === 'alternate') {
      const alt = cached(T, 'alt', () => {
        const o = new Uint8Array(R.key.length), seen = new Map();
        for (let r = 0; r < R.key.length; r++) { if (kinds[r] !== P && kinds[r] !== NA) continue; const c = R.obj[r] + '|' + R.chain[r], k = seen.get(c) || 0; o[r] = k & 1; seen.set(c, k + 1); }
        return o;
      });
      return {at: r => { const c = env.chainColour(r); return alt[r] ? shade(c) : c; }, legend: null};
    }
    return null;
  }

  // ------------------------------------------------------------------ waters, ions (spec coloring.waters / ions)
  const WATER_STYLES = {spheres: [3, 0.35], ball: [2, 1], dots: [2, 0.45], sticks: [1, 1]};   // modelview rep code, radius factor
  const WATER_SHOW = ['layers', 'all', 'none', 'near'];
  const ION_SIZES = ['default', 'ionic', 'vdw', 'ball'];
  // the waters' and ions' display before the layers: per residue a modelview rep code (0: as the style, 4: none) and a
  // radius factor; null when the scene sets none
  function waterIonDisplay(T, col, kinds, select, within) {
    const W = col && col.waters, I = col && col.ions, G = MG();
    if (!(W && W.show && W.show !== 'layers') && !(W && (W.style || W.size != null)) && !(I && I.size && I.size !== 'default')) return null;
    const n = T.residues.key.length, code = new Int8Array(n).fill(-1), scale = new Float32Array(n).fill(1);
    if (W) {
      const show = W.show || 'layers', st = WATER_STYLES[W.style || 'spheres'], f = (W.size != null ? W.size : 1) * st[1];
      const near = show === 'near' ? within(T, select(W.near || 'ligands', null), W.within || 5) : null;
      for (let r = 0; r < n; r++) {
        if (kinds[r] !== G.WATER) continue;
        if (show === 'none') { code[r] = 4; continue; }
        if (show === 'near' && !near[r]) { code[r] = 4; continue; }
        if (show === 'all' || show === 'near' || W.style || W.size != null) { if (show !== 'layers') code[r] = st[0]; scale[r] = f; }
      }
    }
    if (I && I.size && I.size !== 'default') {
      const by = byResidue(T);
      for (let r = 0; r < n; r++) {
        if (kinds[r] !== G.ION) continue;
        const a = by.order[by.start[r]], e = String(T.element[a]).toUpperCase();
        if (I.size === 'ball') { code[r] = 2; continue; }
        code[r] = 3;
        if (I.size === 'ionic' && IONIC[e]) scale[r] = IONIC[e] / (VDW_R[e] || 1.7);
      }
    }
    return {code, scale};
  }

  // ------------------------------------------------------------------ atom colours
  // o: {res: each residue's colour (3 bytes, as drawn), coloring, carbon (per residue packed 0xRRGGBB + 1 from carbon
  // layers, 0 none), solo (per residue: a water or ion a colour layer covers - its atom takes the residue's colour), fade: {keep: per residue, amount, to: [r, g, b]} | null, kinds, residueMode (a preset's atoms in
  // their residue's colour)} -> per atom [r, g, b, 255] | null when nothing differs from modelview's own rule (heteroatoms
  // by modelgeom ELEM, carbons in the residue's colour)
  function atomColours(T, o) {
    const col = o.coloring || {}, E = col.elements || null, W = col.waters || {}, I = col.ions || {}, G = MG();
    const anyCarbon = (o.carbon && o.carbon.some(v => v)) || (o.solo && o.solo.some(v => v));
    const active = !!(E && ((E.table && E.table !== 'studio') || (E.colors && Object.keys(E.colors).length) || (E.carbon && E.carbon !== 'model')))
      || anyCarbon || !!o.fade || HEX.test(W.color || '') || HEX.test(I.color || '');
    if (!active) return null;
    const n = T.n_atoms, out = new Uint8Array(4 * n), res = o.res, by = byResidue(T), kinds = o.kinds;
    const table = (E && E.table) || 'studio', own = (E && E.colors) || {}, cache = {};
    const elem = e => cache[e] || (cache[e] = hexOf(own[e] || elementHex(e, table)));
    const explicit = !!(E && ((E.table && E.table !== 'studio') || Object.keys(own).length));
    const cmode = (E && E.carbon) || 'model', cfix = HEX.test(cmode) ? hexOf(cmode) : null;
    const wc = HEX.test(W.color || '') ? hexOf(W.color) : null, ic = HEX.test(I.color || '') ? hexOf(I.color) : null;
    const F = o.fade;
    for (let i = 0; i < n; i++) {
      const r = T.res[i], e = String(T.element[i]).toUpperCase(), rc = [res[3 * r], res[3 * r + 1], res[3 * r + 2]];
      const many = by.start[r + 1] - by.start[r] > 1;
      let c;
      if (e === 'C') {
        const lc = o.carbon ? o.carbon[r] : 0;
        c = lc ? [(lc - 1) >> 16 & 255, (lc - 1) >> 8 & 255, (lc - 1) & 255] : cfix ? cfix : cmode === 'element' ? elem('C') : rc;
      } else if (o.residueMode && many && !explicit) c = rc;
      else c = elem(e);
      if (wc && kinds[r] === G.WATER) c = wc;
      if (ic && kinds[r] === G.ION) c = ic;
      if (o.solo && o.solo[r]) c = rc;                 // (a water or ion a colour layer covers: that colour)
      if (F && !F.keep[r]) c = fadeColour(c, F.to, F.amount);
      out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255;
    }
    return out;
  }
  // (a colour layer: style keep, no display of its own; it carries a colour, a scheme, carbons or an adjustment)
  const isColourLayer = e => !!e && e.style === 'keep' && e.cartoon == null && e.atoms == null && e.surface == null && e.transparency == null
    && (e.color != null || e.color_by != null || e.carbon != null || e.adjust != null);

  // ------------------------------------------------------------------ themes (spec themes; the user's in studio_colour.py)
  const MODEL_KEYS = ['color_by', 'color', 'chain_colors', 'palette_order', 'color_from', 'color_range', 'attribute', 'palette'];
  const clone = x => JSON.parse(JSON.stringify(x));
  function themeOf(sp) {
    const c = clone(sp.coloring || {}); delete c.fade;
    return {version: 1, chain_colors: sp.chain_colors || null, coloring: Object.keys(c).length ? c : null,
      models: (sp.objects || []).filter(o => o.type === 'model').map(o => Object.fromEntries(MODEL_KEYS.filter(k => o[k] != null).map(k => [k, clone(o[k])]))),
      layers: (sp.reps || []).filter(isColourLayer).map(e => { const x = clone(e); delete x.object; return x; })};
  }
  // a theme onto a scene: the scene's colour settings and each model's base by order (model i takes the theme's model i;
  // a scheme the model cannot take - conservation without an alignment, an attribute it lacks - is left as it was), its
  // colour layers replaced by the theme's; the fade stays the scene's
  function applyTheme(sp, th) {
    sp.chain_colors = th.chain_colors || null;
    const fade = sp.coloring && sp.coloring.fade;
    sp.coloring = th.coloring ? clone(th.coloring) : null;
    if (fade) sp.coloring = Object.assign(sp.coloring || {}, {fade});
    const models = (sp.objects || []).filter(o => o.type === 'model');
    models.forEach((o, i) => {
      const m = (th.models || [])[i]; if (!m) return;
      if (m.color_by === 'conservation' && !o.alignment) return;
      if (m.color_by === 'attribute') return;
      for (const k of MODEL_KEYS) { if (k === 'attribute' || k === 'palette') continue; if (m[k] != null) o[k] = clone(m[k]); else delete o[k]; }
    });
    sp.reps = (sp.reps || []).filter(e => !isColourLayer(e)).concat((th.layers || []).map(clone));
    return sp;
  }

  // ------------------------------------------------------------------ the colour model as text (the Colours tab's stack)
  const BYNAME = {chain: 'by chain', entity: 'by entity', ss: 'by secondary structure', element: 'carbons grey, by element', b: 'by B-factor',
    q: 'by Q-score', cc: 'by CC', hydrophobicity: 'by hydrophobicity', coulombic: 'by Coulombic potential', conservation: 'by conservation',
    attribute: 'by attribute', rainbow: 'rainbow, N to C per chain', rainbow_model: 'rainbow, N to C over the model', single: 'one colour',
    restype: 'by residue type', clustal: 'Clustal X colours', resname: 'by residue name', contact: 'by contact (the partner chain)',
    burial: 'by burial', distance: 'by distance', depth: 'by distance from the centre', alternate: 'alternating residues', copy: 'by copy'};
  const palName = n => (LIBRARY.find(x => x[0] === palKey(n)) || [n, n])[1];
  const orderText = o => (!o ? '' : o === 'reverse' ? ', reversed' : ', shuffled');
  function layerText(e) {
    const what = e.select || 'all', bits = [];
    if (e.color) bits.push(e.color);
    if (e.color_by) bits.push(BYNAME[e.color_by] || e.color_by);
    if (e.color_from) bits.push('from ' + e.color_from);
    if (e.carbon) bits.push('carbons ' + e.carbon);
    if (e.adjust) bits.push(`${e.adjust.op} ${Math.round(100 * e.adjust.amount)} %`);
    return `${e.name ? e.name.replace(/^chain /, '') : what}: ${bits.join(', ')}`;
  }
  // -> [{kind: base | scene | layer | modifier, text, del: the command that removes it, n}]
  function stack(sp, nameOf = i => `object ${i + 1}`) {
    const out = [], col = sp.coloring || {};
    (sp.objects || []).forEach((o, i) => {
      if (o.type !== 'model') return;
      const by = o.color_by || 'chain';
      let t = BYNAME[by] || by;
      if (by === 'single' && o.color) t = o.color;
      if (by === 'chain' || by === 'entity' || by === 'alternate' || by === 'contact') t += ` · ${palName(o.chain_colors || sp.chain_colors || 'studio')}${orderText(o.palette_order || (!o.chain_colors && col.order))}`;
      if (by === 'distance' && o.color_from) t += ' from ' + o.color_from;
      if (by === 'attribute' && o.attribute) t += ' ' + o.attribute;
      out.push({kind: 'base', text: `#${i + 1} ${nameOf(i)}: ${t}`});
    });
    const E = col.elements;
    if (E) {
      const bits = [];
      if (E.table && E.table !== 'studio') bits.push(TABLE_NAMES[E.table] || E.table);
      if (E.carbon && E.carbon !== 'model') bits.push('carbons ' + (E.carbon === 'element' ? 'by element' : E.carbon));
      for (const [k, v] of Object.entries(E.colors || {})) bits.push(`${k[0] + k.slice(1).toLowerCase()} ${v}`);
      if (bits.length) out.push({kind: 'scene', text: 'Elements: ' + bits.join(', '), del: 'elements reset'});
    }
    const W = col.waters;
    if (W) {
      const sh = W.show === 'near' ? `within ${W.within || 5} Å of ${W.near || 'ligands'}` : W.show === 'all' ? 'all shown' : W.show === 'none' ? 'hidden' : 'as the layers';
      out.push({kind: 'scene', text: `Waters: ${sh}${W.style ? ', ' + W.style : ''}${W.size != null ? ' ×' + W.size : ''}${W.color ? ', ' + W.color : ''}`, del: 'waters reset'});
    }
    const I = col.ions;
    if (I && ((I.size && I.size !== 'default') || I.color)) out.push({kind: 'scene', text: `Ions: ${I.size === 'ionic' ? 'ionic radii' : I.size === 'vdw' ? 'van der Waals spheres' : I.size === 'ball' ? 'small balls' : 'as drawn'}${I.color ? ', ' + I.color : ', by element'}`, del: 'ions reset'});
    if (col.residue_colors && Object.keys(col.residue_colors).length) out.push({kind: 'scene', text: 'Residue names: ' + Object.entries(col.residue_colors).map(([k, v]) => `${k} ${v}`).join(', '), del: 'color resname reset'});
    let k = 0;
    (sp.reps || []).forEach(e => { if (!isColourLayer(e)) return; k++; out.push({kind: 'layer', n: k, text: `${k}. ${layerText(e)}`, del: `color delete ${k}`}); });
    if (col.fade) out.push({kind: 'modifier', text: `Fade: all but ${col.fade.select} (${Math.round(100 * col.fade.amount)} %, to ${col.fade.to || 'background'})`, del: 'fade off'});
    return out;
  }

  // ------------------------------------------------------------------ commands (studiocmd.js extend)
  const FADE_TO = ['background', 'grey', 'white', 'desaturate'];
  function register(C, SUG) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'elements')) return;      // (once)
    const colOf = (sp) => (sp.coloring = Object.assign({}, sp.coloring || {}));
    const tidy = sp => { const c = sp.coloring; if (!c) return; for (const k of Object.keys(c)) if (c[k] == null || (typeof c[k] === 'object' && !Object.keys(c[k]).length)) delete c[k]; if (!Object.keys(c).length) sp.coloring = null; };
    const colourArg = (H, ctx, v, what) => { const c = H.colourOf(v, ctx); if (!c) throw new Error(`${what}: '${v}' is not a colour (a name or #rrggbb)`); return c; };
    const amountOf = (H, v, dflt) => { if (v == null) return dflt; const x = H.num(String(v).replace(/%$/, ''), 'amount', 0, 100); return x > 1 ? x / 100 : x; };
    // color ... forms: carbons, like, lighten / darken / desaturate / saturate, palette, resname, delete, clear
    const FORM = /^(carbons?|like|lighten|darken|desaturate|saturate|palette|resname|delete|clear)$/i;
    C.extend('color forms', {
      hidden: true,
      claims: args => args.some(a => FORM.test(a)),
      run: (args, ctx, H) => {
        const low = args.map(a => String(a).toLowerCase()), at = low.findIndex(a => FORM.test(a)), form = low[at].replace(/^carbon$/, 'carbons');
        const before = args.slice(0, at), after = args.slice(at + 1);
        const [spec, rest] = H.split(before);
        if (rest.length) throw new Error(`color: '${rest.join(' ')}' before ${form} is not understood`);
        const whole = H.objsOf(spec, ctx, 'model'), sel = H.selText(spec, ctx);
        if (form === 'carbons') {
          if (after.length !== 1) throw new Error('color carbons: one colour, grey, model (the residue\'s colour) or element (the table\'s): color ligand carbons yellow');
          const w = after[0].toLowerCase(), v = w === 'model' || w === 'residue' || w === 'chain' ? 'model' : w === 'element' ? 'element' : colourArg(H, ctx, after[0], 'carbons');
          return ctx.change(sp => {
            if (!sel) {                              // (everything: the scene's carbons)
              const c = colOf(sp); c.elements = Object.assign({}, c.elements); c.elements.carbon = v; if (v === 'model') delete c.elements.carbon; tidy(sp);
              return `carbons: ${v === 'model' ? 'in their residue\'s colour' : v === 'element' ? 'by the element table' : v}`;
            }
            const s = sel || 'all';
            sp.reps = (sp.reps || []).filter(e => !(isColourLayer(e) && e.carbon && !e.color && !e.color_by && e.select === s));
            if (v !== 'model') sp.reps.push({select: s, style: 'keep', carbon: v === 'element' ? hexToElementC(sp) : v});
            return `${s}: carbons ${v}`;
          }, 'colour');
        }
        if (form === 'like') {
          if (!spec) throw new Error('color like: name what to colour (color /B like /A)');
          if (after.length !== 1) throw new Error('color like: one specification to copy the colour of (color /B like /A)');
          const src = H.selText(H.parseSpec(after[0]), ctx);
          const c = ctx.colourAt ? ctx.colourAt(src) : null;
          if (!c) throw new Error(`color like: ${after[0]} has no colour drawn${ctx.colourAt ? ' (nothing matches it)' : ' here (the page reads the colour from the view)'}`);
          return ctx.change(sp => { sp.reps = (sp.reps || []).concat([{select: sel || 'all', style: 'keep', color: c}]); return `${sel || 'all'} coloured ${c} (as ${after[0]})`; }, 'colour');
        }
        if (ADJUST.includes(form)) {
          const [opt, w] = H.options(after, ['amount'], 'color');
          const a = amountOf(H, opt.amount ?? w[0], 0.3);
          if (w.length > (opt.amount != null ? 0 : 1)) throw new Error(`color ${form}: [amount 0 - 1 or a percentage]`);
          return ctx.change(sp => { sp.reps = (sp.reps || []).concat([{select: sel || 'all', style: 'keep', adjust: {op: form, amount: +a.toFixed(3)}}]); return `${sel || 'all'}: ${form} ${Math.round(100 * a)} %`; }, 'colour');
        }
        if (form === 'palette') {
          if (spec && !whole) throw new Error('color palette: whole models (color #1 palette tol_bright), none for all');
          const name = palKey(String(after[0] || '').toLowerCase().replace(/-/g, '_'));
          if (!NAMES.includes(name)) throw new Error('color palette: ' + NAMES.join(', '));
          const order = orderWords(H, after.slice(1), 'color palette');
          const ks = whole || ctx.objects().map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
          if (!ks.length) throw new Error('color palette: no model in the scene');
          return ctx.change(sp => {
            for (const k of ks) { const o = sp.objects[k]; o.chain_colors = name; if (order) o.palette_order = order; else delete o.palette_order; if (!['chain', 'entity', 'alternate', 'contact'].includes(o.color_by)) o.color_by = 'chain'; }
            // (the models' own chain colours give way to the palette)
            sp.reps = (sp.reps || []).filter(e => !(e.name && ks.some(k => e.name.startsWith(`chain #${k + 1}/`)) && isColourLayer(e)));
            return `${ks.map(k => '#' + (k + 1)).join(', ')}: chains in ${palName(name)}${orderText(order)}`;
          }, 'palette');
        }
        if (form === 'resname') {
          if (spec) throw new Error('color resname: the scene\'s table (color resname ARG blue); a part: color :ARG blue');
          if (after.length === 1 && after[0].toLowerCase() === 'reset') return ctx.change(sp => { const c = colOf(sp); delete c.residue_colors; tidy(sp); return 'residue names: the default table'; }, 'colour');
          if (after.length < 2 || after.length % 2) throw new Error('color resname: NAME colour [NAME colour ...] (color resname ARG blue LYS #3050f8) or reset');
          const pairs = [];
          for (let i = 0; i < after.length; i += 2) { const nm = after[i].toUpperCase(); if (!/^[A-Z0-9]{1,3}$/.test(nm)) throw new Error(`color resname: '${after[i]}' is not a residue name`); pairs.push([nm, colourArg(H, ctx, after[i + 1], 'resname')]); }
          return ctx.change(sp => { const c = colOf(sp); c.residue_colors = Object.assign({}, c.residue_colors); for (const [k, v] of pairs) c.residue_colors[k] = v; return `residue names: ${pairs.map(p => p.join(' ')).join(', ')} (color byresname shows them)`; }, 'colour');
        }
        if (form === 'delete') {
          if (spec) throw new Error('color delete N: the colour layer N of the Colours tab\'s list');
          const k = Math.round(H.num(after[0], 'color delete', 1, 10000));
          return ctx.change(sp => {
            let i = 0, gone = null; sp.reps = (sp.reps || []).filter(e => { if (!isColourLayer(e)) return true; i++; if (i === k) { gone = e; return false; } return true; });
            if (!gone) throw new Error(`color delete: there are ${i} colour layer${i === 1 ? '' : 's'}`);
            return `colour layer ${k} removed (${layerText(gone)})`;
          }, 'colour');
        }
        if (form === 'clear') {
          H.unknown('color clear', after);
          return ctx.change(sp => {
            const before = (sp.reps || []).length;
            sp.reps = (sp.reps || []).filter(e => !(isColourLayer(e) && (!sel || e.select === sel)));
            if (!sel && sp.coloring) { delete sp.coloring.fade; tidy(sp); }
            return `${before - sp.reps.length} colour layer${before - sp.reps.length === 1 ? '' : 's'} removed${sel ? ' on ' + sel : ''}`;
          }, 'colour');
        }
        throw new Error('color: carbons, like, lighten, darken, desaturate, saturate, palette, resname, delete or clear');
      }});
    // (a carbon layer 'element': the scene table's carbon colour)
    function hexToElementC(sp) { const E = (sp.coloring && sp.coloring.elements) || {}; return ((E.colors || {}).C || elementHex('C', E.table || 'studio')).toLowerCase(); }
    function orderWords(H, w, cmd) {
      if (!w.length) return null;
      const a = w[0].toLowerCase();
      if (a === 'reverse' || a === 'reversed') { H.unknown(cmd, w.slice(1)); return 'reverse'; }
      if (a === 'shuffle' || a === 'shuffled') {
        if (w.length > 2) H.unknown(cmd, w.slice(2));
        const seed = w[1] != null ? Math.round(H.num(w[1], 'shuffle', 1, 999999999)) : 1 + Math.floor(Math.random() * 99999);
        return 'shuffle:' + seed;
      }
      if (a === 'listed' || a === 'order') { H.unknown(cmd, w.slice(1)); return null; }
      H.unknown(cmd, w);
      return null;
    }
    // palette NAME [reverse | shuffle [seed] | listed]: the scene's chain colours (studiocmd's own, with the library)
    C.extend('palette', {
      usage: `palette ${NAMES.join(' | ')} [reverse | shuffle [seed] | listed] | palette reverse | shuffle | listed`,
      help: 'The colours of chains, entities and models (okabe_ito, tol_bright, muted, tol_light, tol_vibrant, ibm, viridis, cividis, magma and plasma are colour-blind safe; the sequential ones run along the chains in order; greys for figures in grey); reverse or shuffle its order (a seed repeats a shuffle). A model\'s own: color #1 palette NAME.',
      words: NAMES.concat(['reverse', 'shuffle', 'listed']),
      run: (args, ctx, H) => {
        const a = palKey((args[0] || '').toLowerCase().replace(/-/g, '_'));
        const name = NAMES.includes(a) ? a : null, w = name ? args.slice(1) : args;
        if (!name && !['reverse', 'reversed', 'shuffle', 'shuffled', 'listed', 'order'].includes(a)) throw new Error('palette: ' + NAMES.join(', ') + ' [reverse | shuffle]');
        const order = orderWords(H, w, 'palette');
        return ctx.change(sp => {
          if (name) sp.chain_colors = name;
          const c = colOf(sp); if (order) c.order = order; else delete c.order; tidy(sp);
          return `chain colours: ${name || sp.chain_colors || 'the preset\'s'}${orderText(order)}`;
        }, 'palette');
      }});
    C.extend('elements', {
      usage: 'elements table studio | cpk | jmol | soft | elements color <element> <colour> [<element> <colour> ...] | elements carbon model | element | <colour> | elements reset [element]',
      help: 'The heteroatoms\' colours: a table (studio, CPK as RasMol, Jmol, soft), each element\'s own colour (N, O, S, P, metals, halogens), the carbons (in their residue\'s colour, by the table, or one colour); reset: the default table (or one element\'s). The Studio\'s models carry no hydrogens.',
      words: ['table', 'studio', 'cpk', 'jmol', 'soft', 'color', 'carbon', 'model', 'element', 'reset', ...PANEL_ELEMENTS],
      run: (args, ctx, H) => {
        const sub = (args[0] || '').toLowerCase(), w = args.slice(1);
        const E = sp => { const c = colOf(sp); c.elements = Object.assign({}, c.elements); return c.elements; };
        if (sub === 'table') {
          const t = (w[0] || '').toLowerCase(); if (!own(ELEMENT_TABLES, t) || w.length !== 1) throw new Error('elements table: studio, cpk, jmol or soft');
          return ctx.change(sp => { const e = E(sp); if (t === 'studio') delete e.table; else e.table = t; tidy(sp); return `element colours: ${TABLE_NAMES[t]}`; }, 'elements');
        }
        if (sub === 'color' || sub === 'colour') {
          if (!w.length || w.length % 2) throw new Error('elements color: <element> <colour> pairs (elements color N blue O #ff3030)');
          const pairs = [];
          for (let i = 0; i < w.length; i += 2) {
            if (!ELEMENT_SYMBOL.test(w[i])) throw new Error(`elements color: '${w[i]}' is not an element (N, O, FE ...)`);
            pairs.push([w[i].toUpperCase(), colourArg(H, ctx, w[i + 1], 'elements color')]);
          }
          return ctx.change(sp => { const e = E(sp); e.colors = Object.assign({}, e.colors); for (const [k, v] of pairs) e.colors[k] = v; return `elements: ${pairs.map(p => p.join(' ')).join(', ')}`; }, 'elements');
        }
        if (sub === 'carbon' || sub === 'carbons') return C.run('color carbons ' + w.join(' '), ctx);
        if (sub === 'reset') {
          if (w.length > 1) H.unknown('elements reset', w.slice(1));
          const one = w[0] ? w[0].toUpperCase() : null;
          return ctx.change(sp => { const c = colOf(sp); if (one) { if (c.elements && c.elements.colors) { c.elements = Object.assign({}, c.elements); c.elements.colors = Object.assign({}, c.elements.colors); delete c.elements.colors[one]; } } else delete c.elements; tidy(sp); return one ? `${one}: the table's colour` : 'element colours: the default'; }, 'elements');
        }
        throw new Error('elements: table, color, carbon or reset. Type help elements.');
      }});
    C.extend('waters', {
      usage: 'waters all | none | layers | waters near <spec> [within d] | waters [style spheres | ball | dots | sticks] [size f] [color c | element] | waters reset',
      help: 'The waters: all shown, none, as the layers say (show / hide solvent), or only those within d Å (default 5) of a part (waters near ligand within 4); drawn as small spheres, ball, dots or sticks, a size factor, one colour or by element.',
      words: ['all', 'none', 'layers', 'near', 'within', 'style', 'spheres', 'ball', 'dots', 'sticks', 'size', 'color', 'element', 'reset', 'ligand'],
      run: (args, ctx, H) => {
        const [opt, w] = H.options(args, ['within', 'style', 'size', 'color', 'colour'], 'waters');
        if (w.length === 1 && w[0].toLowerCase() === 'reset' && !Object.keys(opt).length) return ctx.change(sp => { const c = colOf(sp); delete c.waters; tidy(sp); return 'waters: as the layers say'; }, 'waters');
        let show = null, near = null;
        const lw = w.map(x => x.toLowerCase());
        if (lw[0] === 'near' || lw[0] === 'around') {
          if (!w[1]) throw new Error('waters near: what? (waters near ligand within 5)');
          if (w.length > 2) H.unknown('waters', w.slice(2));
          show = 'near'; near = H.selText(H.parseSpec(w[1]), ctx) || 'all';
        } else if (lw.length === 1 && ['all', 'none', 'layers', 'show', 'hide'].includes(lw[0])) show = {show: 'all', hide: 'none'}[lw[0]] || lw[0];
        else H.unknown('waters', w, 'all, none, layers, near <spec>, within, style, size, color');
        if (opt.within != null && show !== 'near') throw new Error('within: with near (waters near ligand within 5)');
        const st = opt.style != null ? String(opt.style).toLowerCase() : null;
        if (st && !own(WATER_STYLES, st)) throw new Error('waters style: spheres, ball, dots or sticks');
        const size = opt.size != null ? H.num(opt.size, 'size', 0.1, 4) : null, cv = opt.color ?? opt.colour;
        const colour = cv == null ? null : String(cv).toLowerCase() === 'element' ? 'element' : colourArg(H, ctx, cv, 'waters color');
        const d = opt.within != null ? H.num(opt.within, 'within', 0.5, 30) : null;
        if (!show && !st && size == null && !colour) throw new Error('waters: all, none, layers, near <spec>, or style / size / color');
        return ctx.change(sp => {
          const c = colOf(sp), x = c.waters = Object.assign({}, c.waters);
          if (show) { x.show = show; if (show === 'near') { x.near = near; x.within = d ?? x.within ?? 5; } else { delete x.near; delete x.within; } }
          if (st) x.style = st; if (size != null) x.size = size;
          if (!x.show && (st || size != null)) x.show = 'all';         // (a style for the waters: they are shown in it)
          if (colour === 'element') delete x.color; else if (colour) x.color = colour;
          // (the waters' own setting from now on: earlier display layers of the waters alone give way)
          if (show) sp.reps = (sp.reps || []).filter(e => !(['waters', 'solvent', 'water'].includes(String(e.select).toLowerCase()) && !isColourLayer(e)));
          return `waters: ${x.show === 'near' ? `within ${x.within} Å of ${x.near}` : x.show || 'as the layers say'}${x.style ? ', ' + x.style : ''}${x.size != null ? ' ×' + x.size : ''}${x.color ? ', ' + x.color : ''}`;
        }, 'waters');
      }});
    C.extend('ions', {
      usage: 'ions [size ionic | vdw | ball | default] [color c | element] | ions reset',
      help: 'The ions: spheres of their ionic radius (Shannon 1976; Na, K, Mg, Ca, Mn, Fe, Co, Ni, Cu, Zn, Cd, Cl, Br, I ...), van der Waals spheres, small balls or as the style draws them; one colour or by element (elements color ZN ... per element).',
      words: ['size', 'ionic', 'vdw', 'ball', 'default', 'color', 'element', 'reset'],
      run: (args, ctx, H) => {
        const [opt, w] = H.options(args, ['size', 'color', 'colour'], 'ions');
        if (w.length === 1 && w[0].toLowerCase() === 'reset' && !Object.keys(opt).length) return ctx.change(sp => { const c = colOf(sp); delete c.ions; tidy(sp); return 'ions: as drawn, by element'; }, 'ions');
        let size = opt.size != null ? String(opt.size).toLowerCase() : null;
        if (!size && w.length === 1 && ION_SIZES.includes(w[0].toLowerCase())) size = w[0].toLowerCase(); else H.unknown('ions', w, 'size, color, reset');
        if (size && !ION_SIZES.includes(size)) throw new Error('ions size: ionic, vdw, ball or default');
        const cv = opt.color ?? opt.colour, colour = cv == null ? null : String(cv).toLowerCase() === 'element' ? 'element' : colourArg(H, ctx, cv, 'ions color');
        if (!size && !colour) throw new Error('ions: size ionic | vdw | ball | default, color c | element, or reset');
        return ctx.change(sp => {
          const c = colOf(sp), x = c.ions = Object.assign({}, c.ions);
          if (size) { if (size === 'default') delete x.size; else x.size = size; }
          if (colour === 'element') delete x.color; else if (colour) x.color = colour;
          tidy(sp);
          return `ions: ${x.size === 'ionic' ? 'ionic radii' : x.size || 'as drawn'}, ${x.color || 'by element'}`;
        }, 'ions');
      }});
    C.extend('fade', {
      usage: 'fade [spec] [amount 0-1 | %] [to background | grey | white | desaturate] | fade off',
      help: 'Fade everything but a part (default: the selection; interface: the chosen interface\'s residues) toward the background, grey or white, or greyed and lightened (desaturate) - the part keeps its colours (atoms too). The one fade of the Studio: the Interfaces tab\'s faded / greyed rest is fade interface.',
      words: ['off', 'amount', 'to', 'background', 'grey', 'white', 'desaturate', 'sel', 'interface'],
      run: (args, ctx, H) => {
        if (args.length === 1 && ['off', 'none', 'false'].includes(args[0].toLowerCase())) return ctx.change(sp => { const c = colOf(sp); delete c.fade; tidy(sp); return 'no fade'; }, 'fade');
        const [opt, w] = H.options(args, ['amount', 'to'], 'fade');
        const [spec, rest] = H.split(w);
        let a = opt.amount != null ? amountOf(H, opt.amount, 0.7) : null;
        if (rest.length === 1 && a == null && /^[\d.]+%?$/.test(rest[0])) a = amountOf(H, rest[0], 0.7); else H.unknown('fade', rest, 'amount, to');
        const to = opt.to != null ? String(opt.to).toLowerCase().replace('gray', 'grey') : 'background';
        if (!FADE_TO.includes(to)) throw new Error('fade to: background, grey, white or desaturate');
        const keep = spec ? H.selText(spec, ctx) : (ctx.selection ? ctx.selection() : '');
        if (!keep) throw new Error('fade: keep what? (fade /A, fade ligand; with residues selected: fade)');
        return ctx.change(sp => { const c = colOf(sp); c.fade = {select: keep, amount: +(a ?? 0.7).toFixed(3), to}; return `everything but ${keep} faded ${Math.round(100 * c.fade.amount)} % toward the ${to}`; }, 'fade');
      }});
    C.extend('theme', {
      usage: 'theme save NAME | theme apply NAME | theme list | theme delete NAME',
      help: 'Colour themes: the scene\'s colours (palette and order, element table, carbons, waters, ions, residue names, each model\'s scheme, the colour layers) saved under a name - in the scene and in your themes (the Celeris folder), applied to another scene.',
      words: ['save', 'apply', 'list', 'delete'],
      run: async (args, ctx, H) => {
        const sub = (args[0] || 'list').toLowerCase(), name = args[1];
        if (args.length > 2) H.unknown('theme', args.slice(2));
        const NAME = /^[\w][\w .-]{0,39}$/;
        const mine = async () => { try { return ctx.themes ? (await ctx.themes()) || {} : {}; } catch (e) { return {}; } };
        if (sub === 'list') {
          const sc = Object.keys(ctx.spec().themes || {}), u = Object.keys(await mine());
          return `themes: ${sc.length ? 'in the scene ' + sc.join(', ') : 'none in the scene'}; ${u.length ? 'yours ' + u.join(', ') : 'none of yours'}`;
        }
        if (!name || !NAME.test(name)) throw new Error(`theme ${sub}: a name (letters, digits, space, . - _; at most 40)`);
        if (sub === 'save') {
          const have = ctx.spec().themes || {};
          if (!Object.hasOwn(have, name) && Object.keys(have).length >= 20) throw new Error('theme save: a scene keeps at most 20 themes (theme delete NAME first)');
          const th = themeOf(ctx.spec());
          const m = await ctx.change(sp => { sp.themes = Object.assign({}, sp.themes, {[name]: th}); return `theme ${name} saved in the scene`; }, 'theme');
          if (!ctx.saveTheme) return m;
          try { await ctx.saveTheme(name, th); return `${m} and in your themes`; } catch (e) { return `${m} (your themes: ${e.message})`; }
        }
        if (sub === 'apply') {
          const th = (ctx.spec().themes || {})[name] || (await mine())[name];
          if (!th) throw new Error(`no theme '${name}' (theme list names them)`);
          return ctx.change(sp => { applyTheme(sp, th); return `theme ${name} applied`; }, 'theme');
        }
        if (sub === 'delete') {
          const inScene = !!(ctx.spec().themes || {})[name];
          let m = '';
          if (inScene) m = await ctx.change(sp => { sp.themes = Object.assign({}, sp.themes); delete sp.themes[name]; return `theme ${name} removed from the scene`; }, 'theme');
          let gone = false;
          if (ctx.deleteTheme) { try { gone = await ctx.deleteTheme(name); } catch (e) { gone = false; } }
          if (!inScene && !gone) throw new Error(`no theme '${name}'`);
          return [m, gone ? `theme ${name} removed from your themes` : ''].filter(Boolean).join('; ');
        }
        throw new Error('theme: save, apply, list or delete');
      }});
    if (!SUG && NODE) { try { SUG = require('./studiosuggest.js'); } catch (e) { SUG = null; } }   // (node: the tests load studiocmd.js alone)
    if (SUG && SUG.extend) SUG.extend({verbs: ['elements', 'waters', 'ions', 'fade', 'theme', 'palette'], recipes: RECIPES, examples: EXAMPLES});
  }
  // suggestions (studiosuggest.js): each runs in tests/test_studiosuggest.py
  const RECIPES = [
    {line: 'color byrestype', when: ['model'], words: 'color residue type charged polar hydrophobic aromatic amino acid'},
    {line: 'color clustal', when: ['model'], words: 'color clustal residue colours alignment colours'},
    {line: 'color bycontact', when: ['model'], words: 'color interface contacts partner chain touching'},
    {line: 'color byburial', when: ['model'], words: 'color burial buried exposed solvent accessibility sasa core surface'},
    {line: 'color bydistance from ligand', when: ['ligand'], words: 'color distance from ligand gradient near far'},
    {line: 'color bydepth', when: ['model'], words: 'color depth core centre radial distance'},
    {line: 'color alternate', when: ['model'], words: 'color alternate alternating register every other residue'},
    {line: 'color carbons grey', when: ['model'], words: 'carbons grey carbon gray atoms'},
    {line: 'color ligand carbons yellow', when: ['ligand'], words: 'ligand carbons yellow carbon colour ligand'},
    {line: 'elements table cpk', when: ['model'], words: 'element colours table cpk heteroatoms'},
    {line: 'elements table jmol', when: ['model'], words: 'element colours table jmol'},
    {line: 'waters near ligand within 5', when: ['water'], words: 'waters near ligand within binding site water'},
    {line: 'waters style dots', when: ['water'], words: 'waters dots small water style'},
    {line: 'waters none', when: ['water'], words: 'hide waters no water'},
    {line: 'ions size ionic', when: ['ion'], words: 'ions ionic radii metal spheres size'},
    {line: 'fade sel', when: ['sel'], words: 'fade rest everything else pale focus selection'},
    {line: 'fade off', words: 'fade off no fade'},
    {line: 'palette tol_bright shuffle', when: ['model'], words: 'shuffle palette chain colours random order'},
    {line: 'palette greys', when: ['model'], words: 'grey greys publication grayscale chains'},
    {line: 'color sel lighten', when: ['sel'], words: 'lighten lighter paler selection'},
    {line: 'color sel darken', when: ['sel'], words: 'darken darker selection'},
    {line: 'theme list', words: 'theme themes colour themes list saved'},
  ];
  const EXAMPLES = {
    color: ['color byrestype', 'color #1 clustal', 'color bycontact', 'color byburial', 'color bydistance from ligand range 0,15', 'color /A alternate',
      'color carbons grey', 'color ligand carbons yellow', 'color /B like /A', 'color sel lighten 0.3', 'color #1 palette tol_vibrant reverse', 'color resname ARG blue', 'color clear'],
    palette: ['palette tol_light', 'palette okabe_ito reverse', 'palette shuffle 7', 'palette greys'],
    elements: ['elements table cpk', 'elements color N #3050f8 O #ff3030', 'elements carbon grey', 'elements reset'],
    waters: ['waters near ligand within 5', 'waters style dots size 0.8', 'waters color #7fb2e5', 'waters none', 'waters reset'],
    ions: ['ions size ionic', 'ions color #8a8ad0', 'ions reset'],
    fade: ['fade /A', 'fade ligand amount 0.8 to grey', 'fade off'],
    theme: ['theme save figure', 'theme list'],
  };

  // ------------------------------------------------------------------ the Colours tab (studio.js mounts it)
  // host: {spec(), run(line) -> Promise (the command line: logged), selection() -> selection text or '', selSpec() -> a
  // command's specification of it, objects(), nameOf(i), chains(k) -> [{id, kind, n, entity, colour}], themes() -> Promise
  // {name: theme}, tool(name) (eyedropper: 'take' | 'paint' | ''), toolNow(), status(text, bad), current (the panel's
  // colour, kept across redraws)}
  let current = '#e8a33b', curModel = 0, onlySel = false;
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[c]);
  const swatchesOf = name => {
    const SC = root.CelerisStudioScene, seq = SEQ[name] || (SC && SC.SEQ && SC.SEQ[name]);
    if (seq) return [0, 2, 4, 6, 8, 9].map(i => seq[Math.min(seq.length - 1, Math.round(i * (seq.length - 1) / 9))]);   // (along the ramp)
    return ((SC && SC.SCHEMES && SC.SCHEMES[name]) || PALETTES[name] || []).slice(0, 7);
  };
  function panel(box, host) {
    if (!box) return;
    const sp = host.spec(), col = sp.coloring || {}, models = sp.objects.map((o, i) => [o, i]).filter(([o]) => o.type === 'model');
    if (!models.length) { box.innerHTML = '<div class="note">Open a model to colour it.</div>'; return; }
    if (!models.some(([, i]) => i === curModel)) curModel = models[0][1];
    const k = curModel, o = sp.objects[k], spk = `#${k + 1}`, chains = host.chains(k) || [];
    const E = col.elements || {}, W = col.waters || {}, I = col.ions || {}, tab = E.table || 'studio';
    const st = stack(sp, host.nameOf);
    const opt = (v, t, cur) => `<option value="${esc(v)}"${v === cur ? ' selected' : ''}>${esc(t)}</option>`;
    const target = () => (onlySel && host.selection() ? host.selSpec() : spk);
    const cur = o.chain_colors || sp.chain_colors || '';
    box.innerHTML =
      '<h2>Colour model</h2><div class="note">Each model\'s base, then the colour layers in order, then the fade. Every change here runs a command (the log shows it); undo takes it back.</div>' +
      `<ol class="colstack" id="colstack">${st.map(x => `<li class="cs-${x.kind}"><span>${esc(x.text)}</span>${x.del ? `<button class="quiet" data-cdel="${esc(x.del)}" title="${esc(x.del)}" aria-label="remove">×</button>` : ''}</li>`).join('')}</ol>` +
      (st.some(x => x.kind === 'layer') ? '<div class="row"><button id="colclear" title="color clear">Remove all colour layers</button></div>' : '') +
      `<h2>Chains</h2><div class="row"><label for="colmodel">Model</label><select id="colmodel">${models.map(([m, i]) => opt(String(i), `#${i + 1} ${host.nameOf(i)}`, String(k))).join('')}</select></div>` +
      `<div class="row seg" role="group" aria-label="colour the model by"><button data-cby="bychain" aria-pressed="${o.color_by === 'chain'}">By chain</button><button data-cby="bypolymer" aria-pressed="${o.color_by === 'entity'}">By entity</button><button data-cby="rainbow" aria-pressed="${o.color_by === 'rainbow'}">N to C</button><button data-cby="bysecondary" aria-pressed="${o.color_by === 'ss'}">Secondary</button></div>` +
      `<table class="colchains" id="colchains"><tbody>${chains.map(c => `<tr data-ch="${esc(c.id)}"><td><input type="color" data-chc="${esc(c.id)}" value="${esc(c.colour || '#888888')}" aria-label="chain ${esc(c.id)} colour" draggable="true" title="click: pick; drag onto another chain: copy"></td><td><b>${esc(c.id)}</b></td><td class="muted">${esc(c.kind)}${c.entity ? ' · e' + esc(c.entity) : ''} · ${c.n}</td></tr>`).join('')}</tbody></table>` +
      '<div class="note">Click a swatch to pick a colour; drag one swatch onto another chain to copy it; drag a palette onto the table for this model, or click it for the whole scene.</div>' +
      `<div class="pals" id="colpals">${LIBRARY.map(([n, l, note]) => `<button class="cpal${n === cur ? ' on' : ''}" data-pal="${n}" draggable="true" title="${esc(l)}${note ? ' (' + note + ')' : ''}: click - the scene's chains; drag onto the chains - this model's"><span class="strip">${swatchesOf(n).map(c => `<i style="background:${esc(c)}"></i>`).join('')}</span><span>${esc(l)}</span></button>`).join('')}</div>` +
      '<div class="row"><button id="palrev" title="palette reverse">Reverse</button><button id="palshuf" title="palette shuffle">Shuffle</button><button id="pallist" title="palette listed">As listed</button></div>' +
      '<h2>Elements</h2>' +
      `<div class="row"><label for="eltab">Table</label><select id="eltab">${Object.keys(ELEMENT_TABLES).map(t => opt(t, TABLE_NAMES[t], tab)).join('')}</select></div>` +
      `<div class="row"><label for="elcarb">Carbons</label><select id="elcarb">${[['model', 'the residue\'s colour'], ['element', 'the table\'s'], ['grey', 'grey'], ['white', 'white'], ['own', 'one colour …']].map(([v, t]) => opt(v, t, E.carbon == null ? 'model' : E.carbon === 'element' ? 'element' : E.carbon === '#808080' ? 'grey' : E.carbon === '#ffffff' ? 'white' : 'own')).join('')}</select><input type="color" id="elcarbc" value="${esc(HEX.test(E.carbon || '') ? E.carbon : '#9aa3af')}" aria-label="carbons' colour"></div>` +
      `<div class="elgrid" id="elgrid">${PANEL_ELEMENTS.map(e => { const v = ((E.colors || {})[e] || elementHex(e, tab)).toLowerCase(); return `<label title="${e}"><input type="color" data-el="${e}" value="${esc(v)}" aria-label="${e} colour"><span>${e[0] + e.slice(1).toLowerCase()}</span></label>`; }).join('')}</div>` +
      '<div class="row"><button id="elreset" title="elements reset">Reset elements</button></div><div class="note">The Studio draws its models without hydrogens.</div>' +
      '<h2>Waters and ions</h2>' +
      `<div class="row"><label for="wshow">Waters</label><select id="wshow">${[['layers', 'as the layers say'], ['all', 'all'], ['none', 'none'], ['near', 'near a part …']].map(([v, t]) => opt(v, t, W.show || 'layers')).join('')}</select></div>` +
      `<div class="row" id="wnearrow" ${W.show === 'near' ? '' : 'hidden'}><input id="wsel" value="${esc(W.near || 'ligand')}" aria-label="near what" style="max-width:110px"><span class="muted">within</span><input id="wd" type="number" min="0.5" max="30" step="0.5" value="${esc(W.within || 5)}" style="width:56px;flex:none" aria-label="distance"><span class="muted">Å</span><button id="wgo">Show</button></div>` +
      `<div class="row"><label for="wstyle">Style</label><select id="wstyle">${[['spheres', 'small spheres'], ['ball', 'balls'], ['dots', 'dots'], ['sticks', 'sticks']].map(([v, t]) => opt(v, t, W.style || 'spheres')).join('')}</select><input type="range" id="wsize" min="0.2" max="2.5" step="0.1" value="${esc(W.size ?? 1)}" aria-label="waters' size" style="flex:1"></div>` +
      `<div class="row"><label for="wcol">Colour</label><input type="color" id="wcol" value="${esc(W.color || elementHex('O', tab).toLowerCase())}"><button id="wcolx" title="waters color element" ${W.color ? '' : 'disabled'}>by element</button></div>` +
      `<div class="row"><label for="isize">Ions</label><select id="isize">${[['default', 'as drawn'], ['ionic', 'ionic radii'], ['vdw', 'van der Waals spheres'], ['ball', 'small balls']].map(([v, t]) => opt(v, t, I.size || 'default')).join('')}</select><input type="color" id="icol" value="${esc(I.color || '#8a8ad0')}" aria-label="ions' colour"><button id="icolx" ${I.color ? '' : 'disabled'}>by element</button></div>` +
      '<h2>Ligands and glycans</h2>' +
      `<div class="row"><label for="ligc">Ligands</label><input type="color" id="ligc" value="${esc(current)}"><button id="ligcarb" title="color ligand carbons …">Carbons</button><button id="ligall" title="color ligand …">Whole ligand</button></div>` +
      '<div class="row"><label>Glycans</label><button id="glysnfg" title="style glycans snfg">SNFG symbols</button><button id="glychain" title="style glycans stick; color glycans bychain">By chain, sticks</button></div>' +
      '<h2>Residue schemes</h2>' +
      `<div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="colonly" ${onlySel ? 'checked' : ''}> only the selection (a layer), else ${esc(spk)}</label></div>` +
      '<div class="btns" id="colschemes">' + [['byrestype', 'Residue type'], ['clustal', 'Clustal X'], ['byresname', 'By name'], ['bycontact', 'Contacts'], ['byburial', 'Burial'], ['bydepth', 'Depth'], ['alternate', 'Alternate'], ['byhydrophobicity', 'Hydrophobicity']].map(([v, t]) => `<button data-sch="${v}">${t}</button>`).join('') + '</div>' +
      '<div class="row"><span class="muted">Distance from</span><input id="distfrom" value="ligand" aria-label="distance from" style="max-width:110px"><button id="distgo">Colour</button></div>' +
      '<h2>Selection</h2>' +
      `<div class="row"><input type="color" id="colcur" value="${esc(current)}" aria-label="the colour"><button id="colsel" class="go" title="color sel …">Colour it</button><button id="eyetake" aria-pressed="${host.toolNow() === 'take'}" title="click a residue in the view: take its colour">Take colour</button><button id="eyepaint" aria-pressed="${host.toolNow() === 'paint'}" title="click residues in the view to give them this colour">Paint</button></div>` +
      '<div class="btns" id="coladj">' + ADJUST.map(a => `<button data-adj="${a}">${a[0].toUpperCase() + a.slice(1)}</button>`).join('') + '<button id="fadeo" title="fade sel">Fade the rest</button><button id="fadeoff" title="fade off">No fade</button></div>' +
      '<h2>Themes</h2><div class="row"><input id="thname" placeholder="a theme\'s name" aria-label="theme name" style="max-width:140px"><button id="thsave">Save</button></div>' +
      '<div class="row"><select id="thlist" aria-label="themes"><option value="">…</option></select><button id="thapply">Apply</button><button id="thdel" class="quiet">Delete</button></div>';
    const $ = q => box.querySelector(q), run = l => host.run(l).catch(() => {});
    box.querySelectorAll('[data-cdel]').forEach(b => b.onclick = () => run(b.dataset.cdel));
    if ($('#colclear')) $('#colclear').onclick = () => run('color clear');
    $('#colmodel').onchange = e => { curModel = +e.target.value; panel(box, host); };
    box.querySelectorAll('[data-cby]').forEach(b => b.onclick = () => run(`color ${spk} ${b.dataset.cby}`));
    // chains: pick, copy by dragging one swatch onto another, a palette dropped on the table
    box.querySelectorAll('[data-chc]').forEach(x => {
      x.onchange = () => run(`color ${spk}/${x.dataset.chc} ${x.value.toLowerCase()}`);
      x.ondragstart = ev => { ev.dataTransfer.setData('text/x-celeris-chain', x.dataset.chc); ev.dataTransfer.effectAllowed = 'copy'; };
    });
    const tb = $('#colchains');
    tb.ondragover = ev => { ev.preventDefault(); };
    tb.ondrop = ev => {
      ev.preventDefault();
      const pal = ev.dataTransfer.getData('text/x-celeris-palette'), from = ev.dataTransfer.getData('text/x-celeris-chain');
      const tr = ev.target.closest && ev.target.closest('tr[data-ch]');
      if (pal) run(`color ${spk} palette ${pal}`);
      else if (from && tr && tr.dataset.ch !== from) run(`color ${spk}/${tr.dataset.ch} like ${spk}/${from}`);
    };
    box.querySelectorAll('[data-pal]').forEach(b => {
      b.onclick = () => run(`palette ${b.dataset.pal}`);
      b.ondragstart = ev => { ev.dataTransfer.setData('text/x-celeris-palette', b.dataset.pal); ev.dataTransfer.effectAllowed = 'copy'; };
    });
    $('#palrev').onclick = () => run(o.chain_colors ? `color ${spk} palette ${o.chain_colors} reverse` : 'palette reverse');
    $('#palshuf').onclick = () => run(o.chain_colors ? `color ${spk} palette ${o.chain_colors} shuffle` : 'palette shuffle');
    $('#pallist').onclick = () => run(o.chain_colors ? `color ${spk} palette ${o.chain_colors}` : 'palette listed');
    // elements
    $('#eltab').onchange = e => run(`elements table ${e.target.value}`);
    $('#elcarb').onchange = e => { const v = e.target.value; run(`color carbons ${v === 'own' ? $('#elcarbc').value.toLowerCase() : v}`); };
    $('#elcarbc').onchange = e => run(`color carbons ${e.target.value.toLowerCase()}`);
    box.querySelectorAll('[data-el]').forEach(x => x.onchange = () => run(`elements color ${x.dataset.el} ${x.value.toLowerCase()}`));
    $('#elreset').onclick = () => run('elements reset');
    // waters and ions
    $('#wshow').onchange = e => { const v = e.target.value; if (v === 'near') { $('#wnearrow').hidden = false; $('#wsel').focus(); } else run(`waters ${v}`); };
    $('#wgo').onclick = () => { const s = $('#wsel').value.trim() || 'ligand', d = +$('#wd').value || 5; run(`waters near ${/\s/.test(s) ? '"' + s + '"' : s} within ${d}`); };
    $('#wstyle').onchange = e => run(`waters style ${e.target.value}`);
    $('#wsize').onchange = e => run(`waters size ${e.target.value}`);
    $('#wcol').onchange = e => run(`waters color ${e.target.value.toLowerCase()}`);
    $('#wcolx').onclick = () => run('waters color element');
    $('#isize').onchange = e => run(`ions size ${e.target.value}`);
    $('#icol').onchange = e => run(`ions color ${e.target.value.toLowerCase()}`);
    $('#icolx').onclick = () => run('ions color element');
    // ligands, glycans
    const setCur = v => { current = v.toLowerCase(); };
    $('#ligc').onchange = e => setCur(e.target.value);
    $('#ligcarb').onclick = () => run(`color ligand carbons ${$('#ligc').value.toLowerCase()}`);
    $('#ligall').onclick = () => run(`color ligand ${$('#ligc').value.toLowerCase()}`);
    $('#glysnfg').onclick = () => run('style glycans snfg');
    $('#glychain').onclick = () => run('style glycans stick').then(() => run('color glycans bychain'));   // (the button says both)
    // residue schemes: the model, or the selection as a layer
    $('#colonly').onchange = e => { onlySel = e.target.checked; };
    box.querySelectorAll('[data-sch]').forEach(b => b.onclick = () => {
      if (onlySel && !host.selection()) { host.status('select residues first (or untick "only the selection")', true); return; }
      run(`color ${target()} ${b.dataset.sch}`);
    });
    $('#distgo').onclick = () => { const s = $('#distfrom').value.trim() || 'ligand'; run(`color ${target()} bydistance from ${/\s/.test(s) ? '"' + s + '"' : s}`); };
    // the selection: a colour, the eyedropper, lighten / darken, fade
    $('#colcur').onchange = e => setCur(e.target.value);
    const needSel = () => { if (host.selection()) return true; host.status('select residues first (click, Ctrl-drag, or Select by text)', true); return false; };
    $('#colsel').onclick = () => { if (needSel()) run(`color ${host.selSpec()} ${$('#colcur').value.toLowerCase()}`); };
    $('#eyetake').onclick = () => host.tool('take');
    $('#eyepaint').onclick = () => host.tool('paint');
    box.querySelectorAll('[data-adj]').forEach(b => b.onclick = () => { if (needSel()) run(`color ${host.selSpec()} ${b.dataset.adj} 0.3`); });
    $('#fadeo').onclick = () => { if (needSel()) run(`fade ${host.selSpec()}`); };
    $('#fadeoff').onclick = () => run('fade off');
    // themes: the scene's and the user's
    const names = new Set(Object.keys(sp.themes || {}));
    const fill = extra => { const L = [...new Set([...names, ...extra])].sort(); $('#thlist').innerHTML = L.length ? L.map(n => opt(n, n + (names.has(n) ? ' (scene)' : ''), '')).join('') : '<option value="">no themes yet</option>'; };
    fill([]);
    Promise.resolve(host.themes ? host.themes() : {}).then(t => { if (box.isConnected !== false) fill(Object.keys(t || {})); }).catch(() => {});
    const q = s => (/\s/.test(s) ? `"${s}"` : s);
    $('#thsave').onclick = () => { const n = $('#thname').value.trim(); if (!n) { host.status('give the theme a name', true); return; } run(`theme save ${q(n)}`); };
    $('#thapply').onclick = () => { const n = $('#thlist').value; if (n) run(`theme apply ${q(n)}`); };
    $('#thdel').onclick = () => { const n = $('#thlist').value; if (n) run(`theme delete ${q(n)}`); };
  }
  const setCurrent = c => { if (HEX.test(c || '')) current = c.toLowerCase(); };
  const api = {PALETTES, PAL_ALIASES, palKey, SEQ, LIBRARY, NAMES, ELEMENT_TABLES, TABLE_NAMES, PANEL_ELEMENTS, VDW_R, IONIC, RESTYPE, CLUSTAL, SHAPELY, MAX_ASA, RAMPS,
    OWN, SCHEME_LABEL, ADJUST, WATER_STYLES, WATER_SHOW, ION_SIZES, FADE_TO, RECIPES, EXAMPLES,
    orderList, elementHex, adjust, mix, fadeColour, hexOf, toHex, ramp, scheme, burial, contacts, distances, depths, waterIonDisplay, atomColours,
    isColourLayer, themeOf, applyTheme, stack, layerText, register, panel, get current() { return current; }, setCurrent};
  if (NODE) module.exports = api;
  else { root.CelerisStudioColour = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
