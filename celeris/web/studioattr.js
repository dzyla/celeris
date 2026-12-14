// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Colour and size by attribute in the Studio (studio_attr.py computes the values; docs/studio.md "Colour and size by
// attribute"): a per-residue value of the resolved scene (rs.attributes {defs, values, of}) drawn through a palette
// with a key, on whole models (object color_by 'attribute' + attribute + palette + color_range; size_by {attribute,
// range, scale, target atoms | cartoon}). studioscene.js calls colourOf / legendItem / radiusScale / cartoonSizes; the
// commands (color byattribute, size byattribute, attribute list) register into web/studiocmd.js; studio.js shows
// rows() in a model's colour settings.
//   CelerisStudioAttr.colourOf(value, def, palette, range) -> [r, g, b] | null; .legendItem(name, def, palette, range)
//   .PALETTES; .plddtColour(v); .register(CelerisStudioCmd, CelerisStudioSuggest?)
(function (root) {
  'use strict';
  // palettes: stops low -> high (evenly spaced), bins (the AlphaFold DB's pLDDT colours: >= 90, 70 - 90, 50 - 70, < 50)
  // or categories (a domain per colour). studio_attr.PALETTES lists the same names.
  const PALETTES = {
    alphafold: {title: 'AlphaFold', bins: [[90, '#0053D6', 'Very high (≥ 90)'], [70, '#65CBF3', 'Confident (70 – 90)'],
      [50, '#FFDB13', 'Low (50 – 70)'], [-Infinity, '#FF7D45', 'Very low (< 50)']]},
    bfactor: {title: 'blue - white - red', stops: ['#4D8FF0', '#F4F6F8', '#EE6267']},
    q: {title: 'red - white - blue', stops: ['#EE6267', '#F4F6F8', '#4D8FF0']},
    deviation: {title: 'blue - white - red (deviation)', stops: ['#2F6EBA', '#F4F6F8', '#C0392B']},
    localres: {title: 'local resolution', stops: ['#2C7BB6', '#ABD9E9', '#FFFFBF', '#FDAE61', '#D7191C']},
    viridis: {title: 'viridis', stops: ['#440154', '#3B528B', '#21918C', '#5EC962', '#FDE725']},
    cividis: {title: 'cividis', stops: ['#00224E', '#434E6C', '#7D7C78', '#BCAF6F', '#FEE838']},
    magma: {title: 'magma', stops: ['#000004', '#51127C', '#B63679', '#FB8861', '#FCFDBF']},
    bluered: {title: 'blue - white - red', stops: ['#2166AC', '#F7F7F7', '#B2182B']},
    redblue: {title: 'red - white - blue', stops: ['#B2182B', '#F7F7F7', '#2166AC']},
    rainbow: {title: 'rainbow (turbo)', stops: ['#30123B', '#4686FB', '#1BE5B5', '#A2FC3C', '#FABA39', '#E4460A', '#7A0403']},
    grey: {title: 'light - dark grey', stops: ['#F0F0F0', '#202020']},
    domains: {title: 'domains', categories: ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#999999',
      '#3CCFE0', '#DE6FB6', '#A2C548', '#9D7FF2']},
  };
  const NONE = [138, 145, 158];                      // a residue without a value: grey (studioscene GREY)
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  function ramp(stops, t) {
    t = Math.max(0, Math.min(1, isFinite(t) ? t : 0.5));
    const n = stops.length - 1, k = Math.min(n - 1, Math.floor(t * n)), u = t * n - k, a = hex(stops[k]), b = hex(stops[k + 1]);
    return a.map((x, i) => Math.round(x + (b[i] - x) * u));
  }
  const plddtColour = v => { for (const [lo, c] of PALETTES.alphafold.bins) if (v >= lo) return c; return PALETTES.alphafold.bins[3][1]; };
  const paletteOf = (def, palette) => PALETTES[palette] || PALETTES[(def && def.palette) || 'viridis'] || PALETTES.viridis;
  const rangeOf = (def, range) => (range && range.length === 2 && range[0] !== range[1] ? range : (def && def.range) || [def ? def.min : 0, def ? def.max : 1]);
  // one value's colour ([r, g, b]); null value -> grey
  function colourOf(v, def, palette, range) {
    if (v == null || !isFinite(v)) return NONE.slice();
    const P = paletteOf(def, palette);
    if (P.bins) return hex(plddtColour(v));
    if (P.categories) return hex(P.categories[(Math.round(v) - 1 + 1200) % P.categories.length]);
    if (def && def.kind === 'categorical') return hex(PALETTES.domains.categories[(Math.round(v) - 1 + 1200) % 12]);
    const r = rangeOf(def, range);
    return ramp(P.stops, (v - r[0]) / (r[1] - r[0]));
  }
  // the colour key's entry: a bar (title, unit, stops, range) or swatches (bins, categories)
  function legendItem(name, def, palette, range) {
    const P = paletteOf(def, palette), title = (def && def.title) || name, unit = (def && def.unit) || '';
    if (P.bins) return {kind: 'swatches', title, unit, entries: P.bins.map(([, c, l]) => ({color: c, label: l})), by: 'attribute:' + name};
    if (P.categories || (def && def.kind === 'categorical')) {
      const cats = (def && def.categories) || [1, 2, 3], C = (P.categories || PALETTES.domains.categories);
      return {kind: 'swatches', title, unit, entries: cats.slice(0, 12).map(k => ({color: C[(k - 1 + 1200) % C.length], label: `${title.replace(/^Rigid |^PAE /, '')} ${k}`})), by: 'attribute:' + name};
    }
    return {title, unit, stops: P.stops, range: rangeOf(def, range), by: 'attribute:' + name};
  }
  // per residue a size factor (size_by: the value's place in its range between scale[0] and scale[1]; no value: 1)
  function sizeFactors(values, def, s) {
    const n = values.length, out = new Float32Array(n).fill(1), r = rangeOf(def, s.range), sc = s.scale || [0.5, 2];
    for (let i = 0; i < n; i++) {
      const v = values[i]; if (v == null || !isFinite(v)) continue;
      const t = Math.max(0, Math.min(1, (v - r[0]) / (r[1] - r[0])));
      out[i] = sc[0] + (sc[1] - sc[0]) * t;
    }
    return out;
  }
  // the scene's per-residue radius factors for atoms (balls / spheres), or null when no model sizes its atoms
  function radiusScale(sp, rs, nres, obj) {
    const A = rs && rs.attributes; if (!A) return null;
    let out = null;
    sp.objects.forEach((o, k) => {
      const s = o.type === 'model' && o.size_by; if (!s || s.target !== 'atoms') return;
      const v = A.values[s.attribute]; if (!v) return;
      const f = sizeFactors(v, A.defs[s.attribute], s);
      if (!out) out = new Float32Array(nres).fill(1);
      for (let r = 0; r < nres; r++) if (obj[r] === k) out[r] = f[r];
    });
    return out;
  }
  // the cartoon as a worm (size_by target cartoon): the residues of such a model drawn as a tube whose diameter follows
  // the value - nbin cartoon styles (modelgeom.ribbon interpolates between residues) and the residues set to coil.
  // -> {styles: extra cartoon styles, styleOf(r) -> index into them or -1, coil: Uint8Array (1: drawn as coil)} | null
  const NBIN = 12, WORM = 1.4, TUBE_RADIUS = 0.8;       // tube diameter (A) at factor 1; the tube look's radius (modelgeom CARTOON_TUBE)
  function cartoonSizes(sp, rs, nres, obj) {
    const A = rs && rs.attributes; if (!A) return null;
    const objs = sp.objects.map((o, k) => (o.type === 'model' && o.size_by && o.size_by.target === 'cartoon' && A.values[o.size_by.attribute] ? k : -1)).filter(k => k >= 0);
    if (!objs.length) return null;
    const styles = [], idx = new Int16Array(nres).fill(-1), coil = new Uint8Array(nres);
    for (const k of objs) {
      const s = sp.objects[k].size_by, v = A.values[s.attribute], f = sizeFactors(v, A.defs[s.attribute], s), sc = s.scale || [0.5, 2];
      const base = styles.length;
      // (factor 1: the tube look's own diameter, 2 x its radius, when the model is in it - the worm and the tube agree;
      // else WORM, as before)
      const c = sp.objects[k].cartoon || {}, tube = (c.style || sp.cartoon_style) === 'tube', d0 = tube ? 2 * (+c.radius || TUBE_RADIUS) : WORM, n0 = tube ? d0 : 1.4;
      for (let b = 0; b < NBIN; b++) styles.push({coil: +(d0 * (sc[0] + (sc[1] - sc[0]) * b / (NBIN - 1))).toFixed(3), nucleic: +(n0 * (sc[0] + (sc[1] - sc[0]) * b / (NBIN - 1))).toFixed(3)});
      for (let r = 0; r < nres; r++) if (obj[r] === k) {
        const t = sc[1] === sc[0] ? 0 : (f[r] - sc[0]) / (sc[1] - sc[0]);
        idx[r] = base + Math.max(0, Math.min(NBIN - 1, Math.round(t * (NBIN - 1)))); coil[r] = 1;
      }
    }
    return {styles, idx, coil};
  }

  // ------------------------------------------------------------------ a model's colour settings (studio.js)
  function rows(o, k, rs, esc) {
    if (o.color_by !== 'attribute') return '';
    const A = rs && rs.attributes, names = (A && A.of && A.of[k]) || [], def = A && A.defs[o.attribute];
    const list = names.includes(o.attribute) || !o.attribute ? names : names.concat([o.attribute]);
    const r = o.color_range || (def && rangeOf(def, null)) || null, P = paletteOf(def, o.palette);
    const opt = (v, t, cur) => `<option value="${esc(v)}" ${v === cur ? 'selected' : ''}>${esc(t)}</option>`;
    return `<div class="row"><label for="oattr">Attribute</label><select id="oattr">${list.map(n => opt(n, (A && A.defs[n] ? A.defs[n].title : n) + (n !== ((A && A.defs[n]) || {}).title ? ` (${n})` : ''), o.attribute)).join('') || '<option value="">none</option>'}</select></div>
      <div class="row"><label for="opal">Palette</label><select id="opal">${opt('', 'the attribute\'s own', o.palette || '')}${Object.keys(PALETTES).map(n => opt(n, n + ' – ' + PALETTES[n].title, o.palette || '')).join('')}</select></div>
      <div class="row stack" ${P.bins || P.categories || (def && def.kind === 'categorical') ? 'hidden' : ''}><label title="the palette's ends">Range${def && def.unit ? ` (${esc(def.unit)})` : ''}</label>
        <input id="oalo" type="number" step="any" value="${r ? r[0] : ''}" placeholder="auto" style="width:66px;flex:none" aria-label="low end"><span class="muted">to</span>
        <input id="oahi" type="number" step="any" value="${r ? r[1] : ''}" placeholder="auto" style="width:66px;flex:none" aria-label="high end">
        <button class="quiet" id="oarng" ${o.color_range ? '' : 'disabled'}>auto</button></div>
      <div class="note">${def ? `${esc(def.title)}: ${def.min} to ${def.max}${def.unit ? ' ' + esc(def.unit) : ''} over the residues that have it; residues without a value are grey.` : `No values of ${esc(o.attribute || 'this attribute')} on this model.`}</div>
      <div class="row"><button id="oattrfile" title="CSV (chain, residue, value) or a file in ChimeraX's defattr format">Load attribute file…</button><input type="file" id="oattrin" accept=".csv,.tsv,.txt,.defattr" hidden></div>`;
  }
  // run (the page's command line): each change runs its command - color #N byattribute NAME, set #N palette / range (the log
  // shows it); without one the scene is changed as before
  function wire(k, change, $, load, run = null) {
    const sel = $('#oattr'); if (!sel) return;
    const R = (line, fn, what) => (run ? run(line).catch(() => {}) : change(fn, what)), N = `#${k + 1}`;
    sel.onchange = e => R(`color ${N} byattribute ${e.target.value}`, sp => { const x = sp.objects[k]; x.attribute = e.target.value; delete x.color_range; delete x.palette; }, 'attribute');
    $('#opal').onchange = e => R(`set ${N} palette ${e.target.value || 'default'}`, sp => { const x = sp.objects[k]; if (e.target.value) x.palette = e.target.value; else delete x.palette; }, 'palette');
    const setR = () => { const a = parseFloat($('#oalo').value), b = parseFloat($('#oahi').value); if (isFinite(a) && isFinite(b) && a !== b) R(`set ${N} range ${a},${b}`, sp => { sp.objects[k].color_range = [a, b]; }, 'range'); };
    $('#oalo').onchange = setR; $('#oahi').onchange = setR;
    $('#oarng').onclick = () => R(`set ${N} range auto`, sp => { delete sp.objects[k].color_range; }, 'range');
    $('#oattrfile').onclick = () => $('#oattrin').click();
    $('#oattrin').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) load(f, k); };
  }
  // the attribute a model is coloured by when 'attribute' is chosen: pLDDT, else an alignment's deviation, else B
  function defaultAttribute(rs, k) {
    const names = (rs && rs.attributes && rs.attributes.of[k]) || [];
    return ['plddt', 'deviation', 'q', 'localres', 'bfactor'].find(n => names.includes(n)) || names[0] || 'bfactor';
  }

  // ------------------------------------------------------------------ commands (web/studiocmd.js extend)
  // the command line's suggestions (web/studiosuggest.js extend; each runs in tests/test_studio_align.py)
  const RECIPES = [
    {line: 'color byattribute bfactor', when: ['model'], words: 'color attribute bfactor b factor value per residue'},
    {line: 'color byattribute plddt', when: ['model'], words: 'color plddt confidence alphafold prediction predicted model'},
    {line: 'size byattribute bfactor target cartoon', when: ['model'], words: 'size worm putty tube thickness radius attribute bfactor'},
    {line: 'attribute list', when: ['model'], words: 'attribute attributes list values per residue'}];
  function register(C, SUG) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'attribute')) return;      // (once)
    C.extend('color byattribute', {
      usage: 'color [#N] byattribute <name> [palette alphafold | bfactor | q | deviation | localres | viridis | cividis | magma | bluered | redblue | rainbow | grey | domains] [range lo,hi]',
      help: 'Colour whole models by a per-residue attribute: bfactor, occupancy, plddt (predicted models; the AlphaFold palette), pae_domain, q, cc, localres, deviation, lddt, domain (after align) or a file\'s (Load attribute file). attribute list names them.',
      run: (args, ctx, H) => {
        const [opt, words] = H.options(args, ['palette', 'range'], 'color');
        const [spec, rest] = H.split(words.filter(w => !/^byattr(ibute)?$/i.test(w)));
        if (rest.length !== 1) throw new Error('color byattribute: give one attribute (color #1 byattribute plddt); attribute list names them');
        const name = rest[0], whole = spec ? H.objsOf(spec, ctx, 'model') : ctx.objects().map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
        if (!whole) throw new Error('color byattribute colours whole models: color #1 byattribute bfactor');
        if (!whole.length) throw new Error('color byattribute: no model in the scene');
        const have = ctx.attributes ? ctx.attributes() : null;
        let objs = whole;
        if (have) {
          objs = whole.filter(k => (have.of[k] || []).includes(name));
          if (!objs.length) {
            const all = [...new Set(whole.flatMap(k => have.of[k] || []))];
            throw new Error(`no attribute '${name}' on ${whole.map(k => '#' + (k + 1)).join(', ')}${all.length ? ` (attributes: ${all.join(', ')})` : ''}`);
          }
        }
        let pal = null, range = null;
        if (opt.palette != null) { pal = String(opt.palette).toLowerCase(); if (!PALETTES[pal]) throw new Error(`palette: one of ${Object.keys(PALETTES).join(', ')}`); }
        if (opt.range != null) {
          const p = String(opt.range).split(',');
          if (p.length !== 2) throw new Error('range: two numbers, low,high (e.g. 0,5)');
          range = [H.num(p[0], 'range'), H.num(p[1], 'range')]; if (range[0] === range[1]) throw new Error('range: the two ends are equal');
        }
        return ctx.change(sp => {
          for (const k of objs) { const o = sp.objects[k]; o.color_by = 'attribute'; o.attribute = name; if (pal) o.palette = pal; else delete o.palette; if (range) o.color_range = range; else delete o.color_range; }
          return `${objs.map(k => '#' + (k + 1)).join(', ')} coloured by ${name}${pal ? ' (' + pal + ')' : ''}`;
        }, 'colour');
      }});
    C.extend('size', {
      usage: 'size [#N] byattribute <name> [range lo,hi] [scale min,max] [target atoms | cartoon] | size [#N] reset',
      help: 'Size whole models by a per-residue attribute: atoms (balls or spheres; the model is drawn as spheres when it is not) or the cartoon as a tube (a worm) whose diameter follows the value. scale: the sizes at the ends of the range, times the usual (default 0.5,2).',
      words: ['byattribute', 'range', 'scale', 'target', 'atoms', 'cartoon', 'reset'],
      run: (args, ctx, H) => {
        const [opt, words] = H.options(args, ['range', 'scale', 'target'], 'size');
        const [spec, rest] = H.split(words);
        const whole = spec ? H.objsOf(spec, ctx, 'model') : ctx.objects().map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
        if (!whole || !whole.length) throw new Error('size: name whole models (#1), or none for all');
        if (rest.length === 1 && rest[0].toLowerCase() === 'reset') return ctx.change(sp => { for (const k of whole) delete sp.objects[k].size_by; return `${whole.map(k => '#' + (k + 1)).join(', ')}: sizes as usual`; }, 'size');
        const w = rest.filter(x => !/^byattr(ibute)?$/i.test(x));
        if (w.length !== 1 || rest.length !== 2) throw new Error('size: size #1 byattribute bfactor [target atoms | cartoon], or size #1 reset');
        const name = w[0], target = String(opt.target || 'atoms').toLowerCase();
        if (!['atoms', 'cartoon'].includes(target)) throw new Error('size: target atoms or cartoon');
        const pair = (v, k, lo, hi) => { const p = String(v).split(','); if (p.length !== 2) throw new Error(`${k}: two numbers, a,b`); const x = [H.num(p[0], k, lo, hi), H.num(p[1], k, lo, hi)]; return x; };
        const s = {attribute: name, target};
        if (opt.range != null) { s.range = pair(opt.range, 'range'); if (s.range[0] === s.range[1]) throw new Error('range: the two ends are equal'); }
        if (opt.scale != null) s.scale = pair(opt.scale, 'scale', 0.1, 6);
        const have = ctx.attributes ? ctx.attributes() : null;
        if (have && !whole.some(k => (have.of[k] || []).includes(name))) throw new Error(`no attribute '${name}' on ${whole.map(k => '#' + (k + 1)).join(', ')}`);
        return ctx.change(sp => {
          const restyled = [];
          for (const k of whole) {
            const o = sp.objects[k]; o.size_by = Object.assign({}, s);
            if (target === 'atoms' && !['ball', 'spheres'].includes(o.style)) { o.style = 'spheres'; restyled.push(k); }
          }
          return `${whole.map(k => '#' + (k + 1)).join(', ')}: ${target === 'atoms' ? 'atoms' : 'the cartoon (a tube)'} sized by ${name}` + (restyled.length ? ` (${restyled.map(k => '#' + (k + 1)).join(', ')} drawn as spheres)` : '');
        }, 'size');
      }});
    C.extend('attribute', {
      usage: 'attribute list',
      help: 'List the per-residue attributes of the scene\'s models, with their range (color byattribute and size byattribute take them).',
      words: ['list'],
      run: (args, ctx) => {
        if ((args[0] || 'list').toLowerCase() !== 'list' || args.length > 1) throw new Error('attribute list');
        const have = ctx.attributes ? ctx.attributes() : null;
        if (!have) throw new Error('attribute list: nothing drawn yet');
        const objs = ctx.objects(), out = [];
        objs.forEach((o, k) => { if (o.type === 'model') out.push(`#${k + 1}: ` + ((have.of[k] || []).map(n => { const d = have.defs[n]; return !d ? n : d.kind === 'categorical' ? `${n} (${d.categories.length})` : `${n} (${d.min} – ${d.max}${d.unit ? ' ' + d.unit : ''})`; }).join(', ') || 'none')); });
        return out.join(' · ') || 'no models';
      }});
    if (SUG && SUG.extend) SUG.extend({verbs: ['size', 'attribute'], recipes: RECIPES,
      examples: {color: ['color #1 byattribute plddt', 'color #2 byattribute deviation range 0,5'],
        size: ['size #1 byattribute bfactor target cartoon', 'size #1 byattribute plddt scale 2,0.5', 'size #1 reset'], attribute: ['attribute list']}});
  }
  const api = {RECIPES, PALETTES, colourOf, legendItem, plddtColour, radiusScale, cartoonSizes, sizeFactors, rows, wire, defaultAttribute, register};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioAttr = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
