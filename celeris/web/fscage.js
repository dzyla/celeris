// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A refinement's FSC curves by age (dash.js liveFsc, the finished FSC card's "earlier iterations"), with no DOM so node
// runs it too (tests/test_fscage.py):
//   ageColors(base, bg, n)          n colours, oldest first: the newest is `base` itself (a theme token: --data, a class's
//                                   colour), each older one a step darker / less saturated, towards the background `bg`
//                                   (OKLCH: lightness moves FADE_L of the way to bg's, chroma falls by FADE_C, at the
//                                   oldest), so the ramp works on a dark and on a light page alike
//   historyTraces(hist, o)          Plotly traces of a live fsc_history (live.py: [{it, stage, box_a, step, curves}]):
//                                   the entries of the newest one's stage and model count, each model's curves in its
//                                   colour o.colors[m] faded by age, the newest last (on top) and widest; name / hover say
//                                   the iteration. o: {colors, bg, models (K: classes named), legend (one entry for the
//                                   earlier iterations, legendgroup 'earlier'), visible (theirs: true / 'legendonly'),
//                                   last (include the newest: default true)}
//   maskEdge(s)                     the mask-edge check of a summary or class row (fscset.mask_edge_check: s.mask_edge,
//                                   resolution_mask_core_a / _edge_a) for the key numbers: {value, title, warn}; null
//                                   when the summary has none (jobs from before the check)
//   maskEdgeWarns(s, name)          whether the mask-edge check behind an FSC file warned: the summary's own record, or
//                                   for a classNN_ / bodyNN_ file that class's / body's row in any of the summary's
//                                   lists (class_table, class_fsc, body_fsc) - never a sibling's
//   crossing(y, step, boxA)         the 0.143 crossing of a curve (1/A, interpolated), null when it never falls below
//   cutShort(d, main)               an FSC file (fsc.json) whose main curve stops - no value past a shell - at least
//                                   CUT_SHELLS shells before the 0.143 crossing it reports: {end_a, resolution_a,
//                                   last}; null otherwise. Jobs of earlier versions (sharpen.content_end misread the
//                                   end of the half maps' data); python -m celeris.refreshdiag --fsc redraws them
//   refreshNote(d, job, path, main, skipped) which note an FSC card shows under its plot: {kind: 'cut',
//                                   ...cutShort} for a finished job of a type refreshdiag handles (handled) whose own
//                                   fsc.json is cut short; {kind: 'skipped', reason} instead when refreshdiag left it
//                                   alone (skipped = its .fsc_refresh_skipped.json beside fsc.json); {kind:
//                                   'redrawn', rec: summary fsc_refreshed} for one it redrew; else null
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisFscAge = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const FADE_L = 0.72, FADE_C = 0.85;     // the oldest curve: 72 % of the way to the background's lightness, 15 % of the chroma

  const hexRgb = h => {
    let s = String(h || '').trim().replace(/^#/, '');
    if (s.length === 3) s = s.split('').map(c => c + c).join('');
    const m = String(h || '').match(/^rgba?\(([^)]+)\)/);
    if (m) return m[1].split(',').slice(0, 3).map(v => +v / 255);
    return [0, 2, 4].map(i => parseInt(s.slice(i, i + 2), 16) / 255);
  };
  const toLin = c => c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  const toSrgb = c => { c = Math.min(1, Math.max(0, c)); return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055; };
  function oklab(rgb) {
    const [r, g, b] = rgb.map(toLin);
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s];
  }
  function fromOklab([L, a, b]) {
    const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3), m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3),
      s = Math.pow(L - 0.0894841775 * a - 1.2914855480 * b, 3);
    return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s].map(toSrgb);
  }
  const hex = rgb => '#' + rgb.map(c => Math.round(c * 255).toString(16).padStart(2, '0')).join('');
  const lch = c => { const [L, a, b] = oklab(hexRgb(c)); return [L, Math.hypot(a, b), Math.atan2(b, a)]; };

  function ageColors(base, bg, n) {
    n = Math.max(1, n | 0);
    const [L0, C0, h] = lch(base), Lb = lch(bg)[0];
    return Array.from({length: n}, (_, i) => {
      const t = n > 1 ? (n - 1 - i) / (n - 1) : 0;          // 0 newest .. 1 oldest
      const L = L0 + (Lb - L0) * FADE_L * t, C = C0 * (1 - FADE_C * t);
      return hex(fromOklab([L, C * Math.cos(h), C * Math.sin(h)]));
    });
  }

  function crossing(y, step, boxA) {
    for (let k = 1; k < y.length; k++) {
      if (y[k] != null && y[k] < 0.143) {
        const a = y[k - 1], b = y[k], f = a > b ? (a - 0.143) / (a - b) : 0;
        return (k - 1 + f) * step / boxA;
      }
    }
    return null;
  }

  function historyTraces(hist, o = {}) {
    const H = (hist || []).filter(e => e && Array.isArray(e.curves) && e.box_a > 0);
    if (!H.length) return [];
    const last = H[H.length - 1], K = last.curves.length;
    const keep = H.filter(e => e.stage === last.stage && e.curves.length === K);
    const use = o.last === false ? keep.slice(0, -1) : keep;
    const n = keep.length, cols = Array.from({length: K}, (_, m) => ageColors((o.colors || [])[m % Math.max(1, (o.colors || []).length)] || '#3ccfe0', o.bg || '#161920', n));
    const tr = [];
    let shown = false;
    use.forEach((e, i) => {
      const newest = i === n - 1, step = e.step || 1;
      e.curves.forEach((c, m) => {
        if (!c) return;
        const who = (K > 1 ? `class ${m + 1}, ` : '') + `iteration ${e.it}`;
        const t = {type: 'scatter', mode: 'lines', x: c.map((_, k) => k * step / e.box_a), y: c, name: newest ? who + ' (now)' : who,
          line: {color: cols[m][i], width: newest ? 2.2 : 1.1}, showlegend: false,
          customdata: c.map((_, k) => k ? (e.box_a / (k * step)).toFixed(2) : '∞'),
          hovertemplate: `%{customdata} Å: %{y:.3f}<extra>${who}</extra>`, meta: {it: e.it, model: m, newest}};
        if (!newest && o.legend) {
          t.legendgroup = 'earlier';
          if (!shown) { t.showlegend = true; t.name = `earlier iterations (${n - 1})`; shown = true; }
        }
        if (!newest && o.visible != null) t.visible = o.visible;
        tr.push(t);
      });
    });
    return tr;
  }

  // fscset.mask_edge_check's record as one key-numbers row: the corrected FSC 0.143 in the tight mask's core and in its
  // edge shell, or "not measured" and why; warn when the edge shell holds the resolution the core does not reach
  function maskEdge(s) {
    const r = s && s.mask_edge;
    if (!r || typeof r !== 'object') return null;
    const A = v => typeof v === 'number' && isFinite(v) ? v.toFixed(2) + ' Å' : '–';
    const from = typeof r.depth_a === 'number' ? ` the core from ${r.depth_a.toFixed(0)} Å inside the mask's half-height surface,` : '';
    if (!r.measured)
      return {value: 'not measured', title: 'mask-edge check:' + (r.reason ? ' ' + r.reason : ' no core to measure'), warn: false};
    const core = r.resolution_core_a ?? s.resolution_mask_core_a, edge = r.resolution_edge_a ?? s.resolution_mask_edge_a;
    // band z: the edge shell's FSC above the core's between the two crossings, in standard errors of the half maps'
    // own noise (a warning needs z >= 3 with the other conditions); none when the edge shell is not the finer one
    // band_floor: the share of those shells whose noise the white-noise floor set rather than the half maps' own
    const fl = typeof r.band_floor === 'number' && r.band_floor >= 0.5 ? ' (floor: white-noise null)' : '';
    const z = typeof r.band_z === 'number' && isFinite(r.band_z)
      ? ` Band z ${r.band_z.toFixed(1)}: the edge shell's FSC above the core's between the two crossings, in standard errors of the half maps' own noise${fl} (a warning needs at least 3).` : '';
    return {value: `core ${A(core)} · edge ${A(edge)}`, warn: !!r.warn, z: typeof r.band_z === 'number' ? r.band_z : null,
      title: 'mask-edge check: the corrected FSC 0.143 in the core of the tight mask and in its edge shell (the mask minus the core;' + from +
        ' a 5 Å soft edge). The edge shell finer than the core means the resolution comes from the mask\'s edge, where both half maps can share the mask\'s imprint.' + z};
  }

  function maskEdgeWarns(s, name) {
    if (!s || typeof s !== 'object') return false;
    const m = String(name || '').split(/[\\/]/).pop().match(/(class|body)(\d+)_/);
    if (!m) return !!(s.mask_edge && s.mask_edge.warn);
    const key = m[1] === 'body' ? 'body' : 'cls', n = +m[2];
    for (const v of Object.values(s)) {
      if (!Array.isArray(v)) continue;
      for (const r of v)
        if (r && typeof r === 'object' && r[key] === n && r.mask_edge && r.mask_edge.warn) return true;
    }
    return false;
  }

  const CUT_SHELLS = 2;

  function cutShort(d, main = 'corrected') {
    const y = d && d.curves && d.curves[main], r = d && d.resolution_a, boxA = d && d.box_a;
    if (!Array.isArray(y) || !(r > 0) || !(boxA > 0)) return null;
    let last = -1;
    for (let i = 0; i < y.length; i++) if (typeof y[i] === 'number' && isFinite(y[i])) last = i;
    if (last < 1 || last >= y.length - 1) return null;          // (reaches Nyquist, or nothing to judge)
    return Math.round(boxA / r) - last >= CUT_SHELLS ? {end_a: boxA / last, resolution_a: r, last} : null;
  }

  // job types refreshdiag.refresh_fsc does not handle: refreshdiag.handled (project.has_classes) - the same list
  // as project.CLASS_JOBS + TomoClass3D; tests/test_refreshdiag.py checks that both agree
  const CLASS_TYPES = ['HeteroRefine', 'Class3D', 'ModeMaps', 'Manifold3D', 'StatePathway', 'SubtomoRefine', 'TomoClass3D'];
  function handled(job) {
    const p = (job && job.params) || {}, t = job && job.type;
    if (t === 'SubtomoRefine') return !(parseInt(p.nref || 1, 10) > 1);
    if (t === 'InitialModel') return !(parseInt(p.n_models || 1, 10) > 1);
    return !CLASS_TYPES.includes(t);
  }

  function refreshNote(d, job, path, main = 'corrected', skipped = null) {
    const s = (job && job.summary) || {};
    if (!job || !handled(job) || /(class|body)\d+_/.test(String(path || '').split('/').pop())) return null;
    if (Array.isArray(s.class_table) && s.class_table.length > 1 || s.classes > 1) return null;
    const cut = main === 'corrected' && d && d.curves && d.curves.loose ? cutShort(d, main) : null;
    if (cut) {
      if (job.status !== 'finished') return null;
      return skipped && skipped.reason ? Object.assign({kind: 'skipped', reason: skipped.reason}, cut) : Object.assign({kind: 'cut'}, cut);
    }
    return s.fsc_refreshed ? {kind: 'redrawn', rec: s.fsc_refreshed} : null;
  }
  return {ageColors, historyTraces, crossing, maskEdge, maskEdgeWarns, cutShort, refreshNote, handled, CLASS_TYPES, lch, FADE_L, FADE_C, CUT_SHELLS};
});
