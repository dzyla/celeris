// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's interface labels and the Interfaces tab's commands (spec interface.labels / context / side_colors;
// docs/studio.md "Interface figures"). A chosen interface's residues (and optionally its bonded atoms) labelled in a
// form picked from presets ('Arg256', 'R256', 'B 256 ARG', 'Arg256 (B)', 'B:R256'), each label editable (text, offset,
// colour, size, bold, box, hidden: interface.labels.edits by residue key 'B:256:ARG', an atom 'B:256:ARG@NZ'), placed
// off its atom without overlaps (a leader line when it is moved away), drawn on a 2D layer over the view and into
// exports at the picture's resolution with the interface's bonds and their lengths. Pure functions (node tests:
// tests/test_studio_iflabels.py); studioscene.js computes the anchors and paints, studio.js runs the panel through the
// commands below, studiocmd.js hands `interface ...` lines to command().
//   L = CelerisStudioIfLabels
//   L.text(key, format) -> the residue's label; L.formatOf(name) -> a FORMATS key (aliases: the examples' own text)
//   L.items(iface, labels) -> [{key, res, atom, side, text, auto, bsa, bonded, t (atom of a bond), edit, hidden}]
//   L.paint(g, scene, opts) -> boxes [{key, x, y, w, h, ax, ay}] (g's pixels); L.hit(boxes, x, y) -> key or null
//   L.command(args, ctx) -> message (Promise); L.USAGE, L.DEFAULTS
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisStudioIfLabels = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const AA1 = {ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I', LEU: 'L',
    LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V', SEC: 'U', PYL: 'O', MSE: 'M'};
  const NA1 = {DA: 'A', DC: 'C', DG: 'G', DT: 'T', DU: 'U', A: 'A', C: 'C', G: 'G', U: 'U', T: 'T'};
  // the label forms (key: what the spec stores; label: how it reads for B:256:ARG)
  const FORMATS = {
    res3: {label: 'Arg256', f: (c, n, r) => `${three(r)}${n}`},
    res1: {label: 'R256', f: (c, n, r) => `${one(r)}${n}`},
    'chain-num-res': {label: 'B 256 ARG', f: (c, n, r) => `${c} ${n} ${r}`},
    'res3-chain': {label: 'Arg256 (B)', f: (c, n, r) => `${three(r)}${n} (${c})`},
    'chain-res1': {label: 'B:R256', f: (c, n, r) => `${c}:${one(r)}${n}`},
  };
  const three = r => (AA1[r] ? r.charAt(0) + r.slice(1).toLowerCase() : r);
  const one = r => AA1[r] || NA1[r] || r;
  const squash = s => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const ALIAS = Object.fromEntries(Object.entries(FORMATS).flatMap(([k, v]) => [[squash(k), k], [squash(v.label), k]]));
  function formatOf(name) {
    const k = ALIAS[squash(name)];
    if (!k) throw new Error(`label style '${name}': one of ${Object.values(FORMATS).map(v => v.label).join(', ')}`);
    return k;
  }
  const parseKey = k => { const p = String(k).split(':'); return {chain: p[0] || '', seq: p[1] || '', name: p.slice(2).join(':')}; };
  function text(key, format = 'res3') {
    const {chain, seq, name} = parseKey(key);
    return (FORMATS[format] || FORMATS.res3).f(chain, seq, name);
  }
  // what the spec's labels default to (viewspec _iface_labels keeps the same)
  const DEFAULTS = {on: true, which: 'bonded', min_bsa: 20, format: 'res3', sides: 'both', atoms: false, color: 'chain',
    size: 11, bold: true, box: false, leaders: true, edits: {}};
  const WHICH = ['bonded', 'all', 'bsa'], SIDES = ['both', '1', '2'], CONTEXT = ['keep', 'fade', 'grey', 'hide', 'cartoon'];
  const MAX = 400;
  const opts = labels => Object.assign({}, DEFAULTS, labels || {});

  // ------------------------------------------------------------------ which residues and atoms are labelled
  function items(f, labels) {
    const L = opts(labels), out = [];
    if (!f || !L.on) return out;
    const res = new Map((f.residues || []).map(x => [x.key, x]));
    const bonded = new Set(), atoms = new Map();         // (residue -> its bonded atoms: name -> trace atom)
    for (const b of f.bonds || []) {
      for (const [r, n, t] of [[b.r1, b.n1, b.t1], [b.r2, b.n2, b.t2]]) {
        bonded.add(r);
        if (!atoms.has(r)) atoms.set(r, new Map());
        atoms.get(r).set(n, t);
      }
    }
    // a bonded residue the residue list lacks (a ligand's atom): its side from the residues of its chain
    const chainSide = new Map(); for (const x of f.residues || []) chainSide.set(parseKey(x.key).chain, x.side);
    const sideOf = k => (res.has(k) ? res.get(k).side : chainSide.get(parseKey(k).chain) || 1);
    const keys = new Set();
    if (L.which === 'bonded') for (const k of bonded) keys.add(k);
    else for (const x of f.residues || []) if (L.which === 'all' || (x.bsa || 0) >= L.min_bsa) keys.add(x.key);
    if (L.which !== 'bonded') for (const k of bonded) if (L.which === 'all') keys.add(k);
    const edits = L.edits || {};
    const list = [...keys].filter(k => L.sides === 'both' || String(sideOf(k)) === L.sides);
    // bonded residues first, then by buried area: the order labels are placed in (the first ones keep their places)
    list.sort((a, b) => (bonded.has(b) - bonded.has(a)) || ((res.get(b) || {}).bsa || 0) - ((res.get(a) || {}).bsa || 0) || (a < b ? -1 : 1));
    for (const k of list.slice(0, MAX)) {
      const e = edits[k] || null, auto = text(k, L.format);
      out.push({key: k, res: k, atom: null, side: sideOf(k), auto, text: e && e.text != null ? e.text : auto, bsa: (res.get(k) || {}).bsa || 0,
        bonded: bonded.has(k), t: -1, edit: e, hidden: !!(e && e.hidden)});
      if (L.atoms && atoms.has(k)) for (const [n, t] of atoms.get(k)) {
        const ak = k + '@' + n, ea = edits[ak] || null;
        out.push({key: ak, res: k, atom: n, side: sideOf(k), auto: n, text: ea && ea.text != null ? ea.text : n, bsa: 0, bonded: true, t, edit: ea, hidden: !!(ea && ea.hidden)});
      }
    }
    return out;
  }

  // ------------------------------------------------------------------ colours that read on the background
  const hex = h => { const s = String(h || '').replace('#', ''); return [0, 2, 4].map(i => parseInt(s.slice(i, i + 2), 16) || 0); };
  const css = c => '#' + c.map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('');
  const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  // a colour moved toward black (light backdrop) or white (dark) until it stands out (luminance 0.5 / 0.6 apart)
  function readable(col, dark, to = 0.45) {
    let c = hex(col);
    for (let k = 0; k < 16; k++) {
      const l = lum(c);
      if (dark ? l >= 1 - to + 0.1 : l <= to) break;
      c = dark ? c.map(v => v + (255 - v) * 0.2) : c.map(v => v * 0.8);
    }
    return css(c);
  }

  // ------------------------------------------------------------------ placement without overlaps
  const area = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  // a segment crosses a box (Liang-Barsky clip)
  function crosses(x0, y0, x1, y1, b) {
    let t0 = 0, t1 = 1; const dx = x1 - x0, dy = y1 - y0;
    for (const [p, q] of [[-dx, x0 - b.x], [dx, b.x + b.w - x0], [-dy, y0 - b.y], [dy, b.y + b.h - y0]]) {
      if (p === 0) { if (q < 0) return false; continue; }
      const r = q / p;
      if (p < 0) { if (r > t1) return false; if (r > t0) t0 = r; } else { if (r < t0) return false; if (r < t1) t1 = r; }
    }
    return t1 - t0 > 1e-6;
  }
  // the box's nearest point to the anchor (where a leader line meets it)
  const nearest = (b, x, y) => [Math.max(b.x, Math.min(b.x + b.w, x)), Math.max(b.y, Math.min(b.y + b.h, y))];
  // each label's box off its anchor: a fixed offset (dx, dy: the box's centre from the anchor) where the user put it,
  // else the place on rings about the anchor that covers no box, anchor, obstacle or leader line already there and whose
  // own leader crosses no box - outward from the labels' centre first (dense sites: labels pushed to the outside with
  // leaders, as in an interaction diagram); rings go outward until such a place is found
  function layout(list, {W, H, obstacles = [], gap = 5, centre = null, atoms = [], pad = 1.5} = {}) {
    const placed = obstacles.slice(), anchors = list.map(L => ({x: L.ax - 3, y: L.ay - 3, w: 6, h: 6})), leaders = [];
    const out = new Array(list.length);
    const cx = centre ? centre[0] : list.reduce((t, L) => t + L.ax, 0) / Math.max(1, list.length);
    const cy = centre ? centre[1] : list.reduce((t, L) => t + L.ay, 0) / Math.max(1, list.length);
    const order = list.map((L, i) => i).sort((a, b) => (list[b].dx != null) - (list[a].dx != null) || a - b);
    for (const i of order) {
      const L = list[i];
      let best = null, clearAt = true;
      if (L.dx != null) best = {x: L.ax + L.dx - L.w / 2, y: L.ay + L.dy - L.h / 2, w: L.w, h: L.h, moved: true};
      else {
        const ox = L.ax - cx, oy = L.ay - cy, on = Math.hypot(ox, oy), out0 = on > 1e-6 ? [ox / on, oy / on] : [0.7071, -0.7071];
        let bs = Infinity; clearAt = false;
        const rings = [0, 0.8, 1.8, 3, 4.5, 6.5, 9, 12, 16, 21].map(k => gap + k * L.h);
        for (let ri = 0; ri < rings.length; ri++) {
          const r = rings[ri], nA = ri < 2 ? 12 : ri < 5 ? 16 : 24;
          let clear = false;
          for (let k = 0; k < nA; k++) {
            const a = 2 * Math.PI * k / nA, ux = Math.cos(a), uy = -Math.sin(a);
            const bx = L.ax + ux * (r + L.w / 2), by = L.ay + uy * (r + L.h / 2);
            const b = {x: bx - L.w / 2, y: by - L.h / 2, w: L.w, h: L.h};
            let cover = 0;
            const bp = {x: b.x - pad, y: b.y - pad, w: b.w + 2 * pad, h: b.h + 2 * pad};   // (a little air between labels)
            for (const p of placed) cover += area(bp, p);
            let nAt = 0;                                 // (drawn atoms under the box: soft, so labels leave a dense site)
            const ex = 0.35 * L.h;                         // (an atom's sticks reach about this far about it)
            for (const q of atoms) if (q[0] > b.x - ex && q[0] < b.x + b.w + ex && q[1] > b.y - ex && q[1] < b.y + b.h + ex) nAt++;
            const outside = b.x < 1 || b.y < 1 || b.x + b.w > W - 1 || b.y + b.h > H - 1;
            const [px, py] = nearest(b, L.ax, L.ay), lead = Math.hypot(px - L.ax, py - L.ay) > 3;
            let cut = 0;
            for (const sg of leaders) if (crosses(sg[0], sg[1], sg[2], sg[3], b)) cut++;
            if (lead) for (const p of placed) if (p.label && crosses(L.ax, L.ay, px, py, {x: p.x + 1, y: p.y + 1, w: p.w - 2, h: p.h - 2})) cut++;
            let s = ri * 0.35 * L.h * L.h + (1 - (ux * out0[0] + uy * out0[1])) * 0.45 * L.h * L.h
              + (cover > 0 ? 10 * L.w * L.h + 3 * cover : 0) + (outside ? 40 * L.w * L.h : 0) + cut * 6 * L.w * L.h + nAt * 1.2 * L.h * L.h;
            let onAtom = 0;                              // (another label's atom under this box: its leader could not get out)
            anchors.forEach((p, j) => { if (j !== i) onAtom += area(b, p); });
            if (onAtom > 0) s += 8 * L.w * L.h + 2 * onAtom;
            if (s < bs) { bs = s; best = Object.assign(b, {moved: ri >= 2}); clear = cover === 0 && !outside && cut === 0 && onAtom === 0 && (nAt === 0 || ri >= 8); }
          }
          if (clear) { clearAt = true; break; }
        }
      }
      best.label = true; best.clear = !!clearAt;
      placed.push(best); out[i] = best;
      const [px, py] = nearest(best, L.ax, L.ay);
      if (Math.hypot(px - L.ax, py - L.ay) > 3) leaders.push([L.ax, L.ay, px, py]);
    }
    return out;
  }

  // ------------------------------------------------------------------ painting (the view's layer and exports)
  // scene: {labels: [{key, text, ax, ay, color, size, bold, box, dx, dy}], dashes: [{x0, y0, x1, y1, color, dash, width, text}]}
  // opts: {scale (px per view px: offsets), tscale (text, lines and gaps: 1 in the view, an export's height / 1000), W, H,
  // dark (the background), leaders, font}
  function paint(g, scene, o) {
    const s = o.scale || 1, t = o.tscale || s, dark = !!o.dark, font = o.font || 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif';
    const boxes = [], obstacles = [];
    g.save();
    g.textBaseline = 'middle'; g.lineJoin = 'round'; g.lineCap = 'round';
    // the bonds, dashed (darker than the chains' colours, so they read over a faded model)
    for (const d of scene.dashes || []) {
      g.strokeStyle = readable(d.color, dark, 0.36); g.lineWidth = (d.width || 3) * t; g.setLineDash((d.dash || [4, 3]).map(v => v * t));
      g.beginPath(); g.moveTo(d.x0, d.y0); g.lineTo(d.x1, d.y1); g.stroke();
    }
    g.setLineDash([]);
    // (the dashes as small obstacles along them: a label does not cover a bond)
    const lines = [];
    for (const d of scene.dashes || []) {
      const n = Math.max(1, Math.ceil(Math.hypot(d.x1 - d.x0, d.y1 - d.y0) / (6 * t)));
      for (let k = 0; k <= n; k++) { const x = d.x0 + (d.x1 - d.x0) * k / n, y = d.y0 + (d.y1 - d.y0) * k / n; lines.push({x: x - 2 * t, y: y - 2 * t, w: 4 * t, h: 4 * t}); }
    }
    // the labels' anchors (a length is not put over an atom that carries a label)
    const anch = (scene.labels || []).map(e => ({x: e.ax - 3 * t, y: e.ay - 3 * t, w: 6 * t, h: 6 * t}));
    // the lengths: at the bond's middle, off it across, where they cover no other length or labelled atom; else left out
    for (const d of scene.dashes || []) {
      if (!d.text) continue;
      const fs = (d.size || 9.5) * t; g.font = `500 ${fs}px ${font}`;
      const w = g.measureText(d.text).width + 3 * t, h = fs * 1.2, mx = (d.x0 + d.x1) / 2, my = (d.y0 + d.y1) / 2;
      const len = Math.hypot(d.x1 - d.x0, d.y1 - d.y0) || 1, nx = -(d.y1 - d.y0) / len, ny = (d.x1 - d.x0) / len;
      let put = null;
      for (const k of [0.75, -0.75, 1.4, -1.4]) {
        const b = {x: mx + nx * k * h - w / 2, y: my + ny * k * h - h / 2, w, h};
        if (!obstacles.some(p => area(b, p) > 0) && !anch.some(p => area(b, p) > 0)) { put = b; break; }
      }
      if (!put) continue;
      put.label = true;                                 // (a leader does not run through a length either)
      obstacles.push(put);
      halo(g, d.text, put.x + 1.5 * t, put.y + h / 2, dark ? '#d8dde6' : '#3a3f47', dark, t, false);   // (lengths in a neutral grey: not a chain's colour)
    }
    // the labels: measured, laid out, leaders, boxes, text
    const L = [];
    // (a label whose atom is outside the picture is left out: laid out, it was pushed to the nearest free place and the
    // labels of a site seen up close piled up along the picture's edge)
    const inside = e => e.ax >= -2 && e.ay >= -2 && e.ax <= (o.W || Infinity) + 2 && e.ay <= (o.H || Infinity) + 2;
    for (const e of scene.labels || []) {
      if (!inside(e)) continue;
      const fs = (e.size || 11) * t, f = `${e.bold ? 700 : 500} ${fs}px ${font}`; g.font = f;
      const pad = e.box ? 3.5 * t : 1.5 * t;
      L.push(Object.assign({}, e, {f, fs, w: g.measureText(e.text).width + 2 * pad, h: fs * 1.35, pad,
        dx: e.dx != null ? e.dx * s : null, dy: e.dy != null ? e.dy * s : null}));
    }
    const B = layout(L, {W: o.W, H: o.H, obstacles: obstacles.concat(lines), gap: 4 * t, atoms: scene.atoms || [], pad: 1.5 * t});
    L.forEach((e, i) => {
      const b = B[i], col = e.color || (dark ? '#ffffff' : '#111111');
      const far = Math.hypot(...nearest(b, e.ax, e.ay).map((v, k) => v - (k ? e.ay : e.ax))) > 3.5 * t;
      if (o.leaders !== false && far) {
        const [px, py] = nearest(b, e.ax, e.ay);
        g.strokeStyle = readable(col, dark); g.globalAlpha = 0.8; g.lineWidth = 1.1 * t;
        g.beginPath(); g.moveTo(e.ax, e.ay); g.lineTo(px, py); g.stroke();
        g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(e.ax, e.ay, 1.8 * t, 0, 2 * Math.PI); g.fill(); g.globalAlpha = 1;
      }
      g.font = e.f;
      if (e.box) {
        g.fillStyle = dark ? 'rgba(18,22,28,0.82)' : 'rgba(255,255,255,0.9)';
        g.strokeStyle = readable(col, dark); g.lineWidth = 1 * t;
        rounded(g, b.x, b.y, b.w, b.h, 3 * t); g.fill(); g.stroke();
        g.fillStyle = readable(col, dark); g.fillText(e.text, b.x + e.pad, b.y + b.h / 2);
      } else halo(g, e.text, b.x + e.pad, b.y + b.h / 2, readable(col, dark), dark, t, true);
      boxes.push({key: e.key, x: b.x, y: b.y, w: b.w, h: b.h, ax: e.ax, ay: e.ay});
    });
    g.restore();
    return boxes;
  }
  function halo(g, t, x, y, col, dark, s, strong) {    // text with an outline in the background's colour (reads over atoms)
    g.strokeStyle = dark ? 'rgba(10,12,16,0.85)' : 'rgba(255,255,255,0.92)'; g.lineWidth = (strong ? 3.2 : 2.6) * s;
    g.strokeText(t, x, y); g.fillStyle = col; g.fillText(t, x, y);
  }
  function rounded(g, x, y, w, h, r) {
    g.beginPath(); g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.arcTo(x + w, y, x + w, y + r, r); g.lineTo(x + w, y + h - r);
    g.arcTo(x + w, y + h, x + w - r, y + h, r); g.lineTo(x + r, y + h); g.arcTo(x, y + h, x, y + h - r, r); g.lineTo(x, y + r); g.arcTo(x, y, x + r, y, r); g.closePath();
  }
  function hit(boxes, x, y, pad = 2) {
    for (let i = (boxes || []).length - 1; i >= 0; i--) { const b = boxes[i]; if (x >= b.x - pad && x <= b.x + b.w + pad && y >= b.y - pad && y <= b.y + b.h + pad) return b.key; }
    return null;
  }

  // ------------------------------------------------------------------ the commands (studiocmd.js: interface ...)
  const USAGE = 'interface show [#N] <a> <b> [groups "H+L, A+B+C"] | interface off | interface residues | bonds | lengths true|false | ' +
    'interface label on|off | interface label [style Arg256 | R256 | "B 256 ARG" | "Arg256 (B)" | B:R256] [sides both|1|2] [which bonded|all|bsa] [bsa Å²] [atoms true|false] [color chain|side|c] [size px] [bold true|false] [box true|false] [leaders true|false] | ' +
    'interface label <residue[@atom]> [text "words"] [offset dx,dy] [color c|auto] [size px] [bold true|false] [box true|false] [hide | show | reset] | interface label reset | ' +
    'interface view edge | face | interface focus | interface clip <thickness Å> [depth d] | interface clip off | ' +
    'interface fog <strength 0-1> [radius r] [softness s] [fade background|desaturate|transparent] | interface fog depth [density d] | interface fog off | ' +
    'interface context keep | fade | grey | hide | cartoon | interface colors <c1> <c2> | interface colors off';
  const ABOUT = 'The chosen interface (Interfaces tab): which one, its labels - the form, which residues and sides, colour, size, bold, box, leader lines; ' +
    'one label\'s text, place, colour or visibility (a residue /B:256, an atom /B:256@NZ) -, a view edge-on or face-on centred on it, a slab through it, fog about it, ' +
    'the rest of the model faded, greyed, hidden or as cartoon, and a colour for each side. The view, focus, clip, fog and faded / greyed rest are ' +
    'recipes of the Graphics settings\' own commands (view camera, view center, clip front / back, fog focus, fog depth, graphics focusA, fade interface, export fit), ' +
    'which the log shows and one undo takes back; interface off puts the view back as it was before them.';
  const bool = (v, name) => {
    const s = String(v).toLowerCase();
    if (['true', 'on', '1', 'yes'].includes(s)) return true;
    if (['false', 'off', '0', 'no'].includes(s)) return false;
    throw new Error(`interface: ${name}: true or false, not '${v}'`);
  };
  const number = (v, name, lo, hi) => {
    const x = parseFloat(v);
    if (!isFinite(x) || String(v ?? '').trim() === '') throw new Error(`interface: ${name}: a number expected, not '${v ?? ''}'`);
    if (x < lo || x > hi) throw new Error(`interface: ${name}: ${x} is outside ${lo} .. ${hi}`);
    return x;
  };
  function pairs(args, allowed, flags = []) {           // name value pairs and bare flags, names without case
    const names = Object.fromEntries(allowed.map(a => [a.toLowerCase(), a])), fl = new Set(flags), out = {}, rest = [];
    for (let i = 0; i < args.length; i++) {
      const w = String(args[i]).toLowerCase();
      if (fl.has(w)) out[w] = true;
      else if (names[w]) { if (i + 1 >= args.length) throw new Error(`interface: '${args[i]}' needs a value`); out[names[w]] = args[++i]; }
      else rest.push(args[i]);
    }
    return [out, rest];
  }
  const colourOr = (v, ctx, words) => {
    const s = String(v).toLowerCase();
    if (words.includes(s)) return s;
    const c = ctx.colourOf ? ctx.colourOf(v) : (/^#[0-9a-f]{6}$/i.test(v) ? String(v).toLowerCase() : null);
    if (!c) throw new Error(`interface: '${v}' is not a colour (a name, #rrggbb${words.length ? ' or ' + words.join(', ') : ''})`);
    return c;
  };
  // a residue named on the line (/B:256, B:256, #1/B:256, the key B:256:ARG; @NZ: its atom) -> its label key
  function keyOf(word, f) {
    const s = String(word).trim(), m = /^(?:#\d+\/?)?\/?([A-Za-z0-9]{1,4}):(-?\d+[A-Za-z]?)(?::([A-Za-z0-9]{1,5}))?(?:@([A-Za-z0-9'"*]{1,4}))?$/.exec(s);
    if (!m) return null;
    const hit = (f.residues || []).map(x => x.key).concat((f.bonds || []).flatMap(b => [b.r1, b.r2]))
      .find(k => { const p = parseKey(k); return p.chain === m[1] && p.seq === m[2] && (!m[3] || p.name.toUpperCase() === m[3].toUpperCase()); });
    if (!hit) throw new Error(`interface label: ${s} is not a residue of the interface`);
    return m[4] ? hit + '@' + m[4] : hit;
  }
  const isResidue = w => /^(?:#\d+\/?)?\/?[A-Za-z0-9]{1,4}:-?\d+/.test(String(w));
  const need = ctx => { const sp = ctx.spec(); if (!sp.interface) throw new Error('interface: choose an interface first (Interfaces tab, or interface show A B)'); return sp; };
  const geom = ctx => { const g = ctx.ifaceGeom && ctx.ifaceGeom(); if (!g) throw new Error('interface: its atoms are not drawn yet (wait for the scene)'); return g; };
  // the recipes' numbers (one implementation per concept - these only choose the Graphics commands' arguments)
  const r2 = v => +(+v).toFixed(2), r1 = v => +(+v).toFixed(1);
  const centreLine = (ctx, g) => `view center ${((ctx.ifaceCentre && ctx.ifaceCentre()) || g.center).map(r2).join(',')}`;
  const fogLine = (g, o = {}) => `fog focus center ${g.center.map(r2).join(',')} radius ${o.radius ?? r1(g.reach + 4)} softness ${o.softness ?? r1(Math.max(8, 0.9 * g.reach))} strength ${o.strength ?? 0.8} fade ${o.fade || 'background'}`;
  const slabOf = g => r1(2 * g.reach + 8);
  // (a slab t A thick about a middle d A toward the viewer: the clip's front and back planes - one clipping, studiocmd clip)
  const clipLine = (t, d = 0) => `clip front ${r2(-d - t / 2)} back ${r2(-d + t / 2)}`;
  const FADE = {fade: 'fade interface amount 0.62 to background', grey: 'fade interface amount 1 to desaturate'};   // (= viewspec IFACE_FADE)
  const fadeIsOurs = sp => !!(sp.coloring && sp.coloring.fade && sp.coloring.fade.select === 'interface');
  // the view before an interface view or focus, kept as a saved view (studiomovie.js view name / view NAME / view
  // delete: lines logged with the recipe's) - 'before-interface' with what the recipes changed that interface off puts
  // back: '.fit' (the export framed the scene before: export fit true again), '.clip' (no clip planes before interface
  // focus: clip off), '.fog' (no focus fog before it: fog off focus). Without the named views (no studiomovie.js) nothing kept
  const VIEW = 'before-interface', FLAGS = ['fit', 'clip', 'fog'];
  // (not while a movie plays or renders: its own camera moves then; a scene keeps at most 64 views - viewspec)
  const named = () => { const g = typeof self !== 'undefined' ? self : globalThis, M = g.CelerisStudioMovie; return !!M && (M.mode == null || M.mode === 'idle'); };
  const savedView = sp => Object.keys((sp && sp.views) || {}).find(k => /^before-interface(\.fit)?(\.clip)?(\.fog)?$/.test(k));
  const flagsOf = name => String(name).split('.').slice(1);
  const viewName = fl => [VIEW].concat(FLAGS.filter(f => fl.includes(f))).join('.');
  function keepView(sp, focus) {
    if (!named()) return [];
    const now = focus ? [].concat(sp.clip ? [] : ['clip'], sp.focus_fog ? [] : ['fog']) : [], cur = savedView(sp);
    if (!cur) return Object.keys(sp.views || {}).length < 64 ? [`view name ${viewName((sp.export && sp.export.fit === false ? [] : ['fit']).concat(now))}`] : [];
    const have = flagsOf(cur), more = now.filter(f => !have.includes(f));
    // (a focus after a view: the view kept is the first one - back to it a moment, kept again under its new name)
    return more.length ? [`view ${cur}`, `view name ${viewName(have.concat(more))}`, `view delete ${cur}`] : [];
  }
  function backLines(sp) {
    const cur = named() ? savedView(sp) : null; if (!cur) return [];
    const fl = flagsOf(cur);
    return [fl.includes('clip') && sp.clip ? 'clip off' : '', fl.includes('fog') && sp.focus_fog ? 'fog off focus' : '', `view ${cur}`, `view delete ${cur}`,
      fl.includes('fit') ? 'export fit true' : ''].filter(Boolean);
  }
  // the view edge-on / face-on (studio.js ifaceCamera: the camera as one absolute view camera line, nothing moved yet)
  const cameraOf = (ctx, mode) => {
    if (!ctx.ifaceCamera) throw new Error(`interface ${mode === 'face' ? 'view face' : 'view'}: nothing open`);
    const c = ctx.ifaceCamera(mode); if (!c) throw new Error('interface view: the interface has no residues drawn');
    return c;
  };

  async function command(args, ctx) {
    const sub = String(args[0] || '').toLowerCase(), a = args.slice(1);
    switch (sub) {
      case 'show': {
        let obj = null; const w = a.slice();
        if (w[0] && /^#\d+$/.test(w[0])) obj = +w.shift().slice(1) - 1;
        const [o, rest] = pairs(w, ['groups']);
        if (rest.length !== 2) throw new Error('interface show: name its two sides, e.g. interface show A B (joined chains: H+L A)');
        const objs = ctx.objects(), models = objs.map((x, i) => x.type === 'model' ? i : -1).filter(i => i >= 0);
        if (obj == null) obj = (ctx.spec().interface || {}).object ?? models[0];
        if (obj == null || !objs[obj] || objs[obj].type !== 'model') throw new Error(`interface show: #${(obj ?? 0) + 1} is not a model of the scene`);
        let groups = o.groups ? String(o.groups).split(/[,;]/).map(g => g.split('+').map(c => c.trim()).filter(Boolean)).filter(g => g.length > 1) : null;
        if (!groups) { groups = rest.filter(x => x.includes('+')).map(x => x.split('+')); if (!groups.length) groups = null; }
        return ctx.change(sp => {
          const was = sp.interface || {};
          sp.interface = Object.assign({object: obj, a: rest[0], b: rest[1], residues: was.residues ?? true, bonds: was.bonds ?? true, lengths: was.lengths ?? true},
            groups ? {groups} : {}, was.labels ? {labels: was.labels} : {}, was.context ? {context: was.context} : {}, was.side_colors ? {side_colors: was.side_colors} : {});
          if (was.labels && (was.a !== rest[0] || was.b !== rest[1])) sp.interface.labels = Object.assign({}, was.labels, {edits: {}});   // (another interface: its own labels' edits)
          return `interface ${rest[0]} – ${rest[1]} of #${obj + 1}`;
        }, 'interface');
      }
      case 'off': case 'none': {
        const back = backLines(ctx.spec());          // (the view as it was before interface view / focus, then off)
        if (back.length && ctx.run) return ctx.run(back.concat(['interface off']));
        return ctx.change(sp => { sp.interface = null; return 'no interface shown'; }, 'interface');
      }
      case 'residues': case 'bonds': case 'lengths': {
        need(ctx); const v = bool(a[0], sub);
        return ctx.change(sp => { sp.interface[sub] = v; return `interface ${sub} ${v ? 'shown' : 'hidden'}`; }, 'interface');
      }
      case 'label': case 'labels': return labelCmd(a, ctx);
      case 'context': {
        // (the rest as it is | hidden | as cartoon: the interface's own display; faded | greyed: the colour fade of all but
        // the interface - fade interface; choosing one leaves the other)
        const sp0 = need(ctx), v = String(a[0] || '').toLowerCase().replace('gray', 'grey');
        if (!CONTEXT.includes(v)) throw new Error(`interface context: ${CONTEXT.join(', ')} (the rest of the model: as it is, faded, greyed, hidden or as cartoon)`);
        if (FADE[v]) return ctx.run([sp0.interface.context ? 'interface context keep' : '', FADE[v]]);
        if (fadeIsOurs(sp0)) return ctx.run(['fade off', `interface context ${v}`]);
        return ctx.change(sp => { if (v === 'keep') delete sp.interface.context; else sp.interface.context = v; return `the rest of the model: ${v === 'keep' ? 'as it is' : v}`; }, 'interface');
      }
      case 'colors': case 'colours': case 'color': case 'colour': {
        need(ctx);
        if (/^(off|none|false)$/i.test(a[0] || '')) return ctx.change(sp => { delete sp.interface.side_colors; return 'the sides in their own colours'; }, 'interface');
        if (a.length !== 2) throw new Error('interface colors: two colours (side 1, side 2), e.g. interface colors #4d8ff0 #f2b33d, or off');
        const c = a.map(x => colourOr(x, ctx, []));
        return ctx.change(sp => { sp.interface.side_colors = c; return `side 1 ${c[0]}, side 2 ${c[1]}`; }, 'interface');
      }
      case 'view': {
        need(ctx); const v = String(a[0] || 'edge').toLowerCase();
        if (!['edge', 'face'].includes(v)) throw new Error('interface view: edge (the interface plane seen edge-on, the sides left and right) or face (looking through it)');
        // (the camera: one absolute view camera line; exported as framed - a set view's rule)
        const c = cameraOf(ctx, v);
        return ctx.run(keepView(ctx.spec(), false).concat([c.line, 'export fit false']));
      }
      case 'focus': {
        // edge-on and framed, a slab through its centre, focus fog about it, the lens's focus at the centre
        const sp0 = need(ctx), g = geom(ctx), c = cameraOf(ctx, 'edge'), gr = sp0.graphics || {};
        return ctx.run(keepView(sp0, true).concat([c.line, clipLine(slabOf(g)), fogLine(g),
          (+gr.dof > 0 || +gr.focusA) ? 'graphics focusA 0' : '', 'export fit false']));
      }
      case 'clip': {
        need(ctx);
        if (/^(off|none|false)$/i.test(a[0] || '')) return ctx.run(['clip off']);
        const [o, rest] = pairs(a, ['thickness', 'depth']);
        const t = number(o.thickness ?? rest[0] ?? 0, 'thickness', 1, 500), d = o.depth != null ? number(o.depth, 'depth', -500, 500) : 0;
        const g = geom(ctx);
        // (the slab's depth is from the centre of rotation: the view centred on the interface first)
        return ctx.run([centreLine(ctx, g), clipLine(t, d)]);
      }
      case 'fog': {
        need(ctx);
        const w0 = String(a[0] || '').toLowerCase();
        if (/^(off|none|false)$/.test(w0)) return ctx.run(['fog off']);
        const g = geom(ctx);
        if (w0 === 'depth') {
          const [o, rest] = pairs(a.slice(1), ['density']); if (rest.length) throw new Error(`interface fog depth: '${rest.join(' ')}' is not understood`);
          const den = o.density != null ? number(o.density, 'density', 0, 1) : 0.8;
          return ctx.run([centreLine(ctx, g), `fog depth unit A start ${r1(-0.25 * g.reach)} end ${r1(g.reach + 25)} density ${den} falloff smooth`]);
        }
        const [o, rest] = pairs(a, ['strength', 'radius', 'softness', 'fade']);
        const k = number(o.strength ?? rest[0] ?? 0.8, 'strength', 0, 1);
        const r = o.radius != null ? number(o.radius, 'radius', 0, 1000) : null;
        const soft = o.softness != null ? number(o.softness, 'softness', 0.5, 1000) : null;
        const fade = String(o.fade || 'background').toLowerCase();
        if (!['background', 'desaturate', 'transparent'].includes(fade)) throw new Error('interface fog: fade background, desaturate or transparent');
        return ctx.run([fogLine(g, {strength: k, radius: r ?? undefined, softness: soft ?? undefined, fade})]);
      }
      default:
        throw new Error(`interface: ${sub ? `'${args[0]}' is not understood` : 'what?'} (${USAGE.split(' | ').slice(0, 6).join(' | ')} ...). Type 'help interface'.`);
    }
  }
  const LABEL_KEYS = ['style', 'sides', 'which', 'bsa', 'atoms', 'color', 'colour', 'size', 'bold', 'box', 'leaders'];
  function labelCmd(a, ctx) {
    const sp0 = need(ctx), w0 = String(a[0] || '').toLowerCase();
    if (w0 === 'on' || w0 === 'off') {
      const on = w0 === 'on';
      return ctx.change(sp => { sp.interface.labels = Object.assign({}, sp.interface.labels || {}, {on}); return on ? 'interface labels shown' : 'interface labels hidden'; }, 'labels');
    }
    if (w0 === 'reset' && a.length === 1)
      return ctx.change(sp => { sp.interface.labels = Object.assign({}, sp.interface.labels || {}, {edits: {}}); return 'every interface label as made: texts, places and styles'; }, 'labels');
    if (isResidue(a[0])) {                             // one label
      const f = ctx.iface && ctx.iface(); if (!f) throw new Error('interface label: the interface is not resolved yet');
      const key = keyOf(a[0], f);
      if (!key) throw new Error(`interface label: '${a[0]}' is not one residue (B:256, /B:256, /B:256@NZ) - a range or a list labels nothing`);
      const [o, rest] = pairs(a.slice(1), ['text', 'offset', 'color', 'colour', 'size', 'bold', 'box'], ['hide', 'show', 'reset']);
      if (rest.length) throw new Error(`interface label: '${rest.join(' ')}' is not understood (text, offset, color, size, bold, box, hide, show, reset)`);
      const e = {}, clearText = o.text != null && !String(o.text).trim();     // (no words: the text as made)
      if (o.text != null && !clearText) e.text = String(o.text).slice(0, 60);
      if (o.offset != null) {
        const v = String(o.offset).split(',').map(Number);
        if (v.length !== 2 || !v.every(isFinite) || v.some(x => Math.abs(x) > 2000)) throw new Error('interface label: offset dx,dy (view pixels from the atom, e.g. 30,-20)');
        e.dx = Math.round(v[0]); e.dy = Math.round(v[1]);
      }
      const c = o.color ?? o.colour;
      if (c != null) e.color = colourOr(c, ctx, ['auto']);
      if (o.size != null) e.size = number(o.size, 'size', 6, 72);
      if (o.bold != null) e.bold = bool(o.bold, 'bold');
      if (o.box != null) e.box = bool(o.box, 'box');
      return ctx.change(sp => {
        const L = sp.interface.labels = Object.assign({}, DEFAULTS, {edits: {}}, sp.interface.labels || {});
        const ed = L.edits = Object.assign({}, L.edits);
        if (o.reset) { delete ed[key]; return `label ${key}: as made`; }
        const cur = Object.assign({}, ed[key] || {}, e);
        if (cur.color === 'auto') delete cur.color;
        if (clearText) delete cur.text;
        if (o.hide) cur.hidden = true;
        if (o.show) delete cur.hidden;
        if (Object.keys(cur).length) ed[key] = cur; else delete ed[key];
        const said = [clearText ? 'text as made' : o.text != null ? `text "${e.text}"` : '', e.dx != null ? `offset ${e.dx},${e.dy}` : '', o.hide ? 'hidden' : '', o.show ? 'shown' : '',
          c != null ? `colour ${e.color}` : '', e.size ? `size ${e.size}` : '', e.bold != null ? `bold ${e.bold}` : '', e.box != null ? `box ${e.box}` : ''].filter(Boolean).join(', ');
        return `label ${key}: ${said || 'unchanged'}`;
      }, 'labels');
    }
    // the labels' style for all
    const [o, rest] = pairs(a, LABEL_KEYS);
    if (rest.length) throw new Error(`interface label: '${rest.join(' ')}' is not understood (${LABEL_KEYS.filter(k => k !== 'colour').join(', ')}, on, off, reset, or a residue /B:256)`);
    const set = {};
    if (o.style != null) set.format = formatOf(o.style);
    if (o.sides != null) { const v = String(o.sides).toLowerCase(); if (!SIDES.includes(v)) throw new Error('interface label: sides both, 1 or 2'); set.sides = v; }
    if (o.which != null) { const v = String(o.which).toLowerCase(); if (!WHICH.includes(v)) throw new Error('interface label: which bonded (residues with an H-bond or salt bridge), all or bsa (buried area of at least bsa Å²)'); set.which = v; }
    if (o.bsa != null) { set.min_bsa = number(o.bsa, 'bsa', 0, 1000); if (o.which == null) set.which = 'bsa'; }
    if (o.atoms != null) set.atoms = bool(o.atoms, 'atoms');
    const c = o.color ?? o.colour; if (c != null) set.color = colourOr(c, ctx, ['chain', 'side']);
    if (o.size != null) set.size = number(o.size, 'size', 6, 72);
    for (const k of ['bold', 'box', 'leaders']) if (o[k] != null) set[k] = bool(o[k], k);
    void sp0;
    return ctx.change(sp => {
      sp.interface.labels = Object.assign({}, DEFAULTS, {edits: {}}, sp.interface.labels || {}, set, {on: true});
      const L = sp.interface.labels;
      return `interface labels: ${FORMATS[L.format].label}, ${L.which === 'bsa' ? `buried area ≥ ${L.min_bsa} Å²` : L.which === 'all' ? 'all residues' : 'residues with bonds'}${L.sides !== 'both' ? ', side ' + L.sides : ''}${L.atoms ? ', bonded atoms' : ''}, ${L.color}, ${L.size} px${L.bold ? ' bold' : ''}${L.box ? ', boxed' : ''}`;
    }, 'labels');
  }

  return {FORMATS, DEFAULTS, WHICH, SIDES, CONTEXT, USAGE, ABOUT, text, formatOf, parseKey, items, layout, paint, hit, readable, command, keyOf};
});
