// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio scene, part 3 of studioscene.js: a scene's colours and representations (sceneColours(scene), called by
// create()) - colours per residue and atom, surfaces, styles per residue, nucleotides, glycans, the chosen
// interface and the labels, distances and bonds drawn over the view.
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts;       // this script's parts so far (studioscene.js: the list)
  const {G, SYM, ATTR, SCOL, SS, CARBON, GREY, BOND, REP, NA_SCHEMES, seqOf, seqColours, STUDIO_MODES, presetKey,
    RAMPS, RAINBOW, hex, rainbowColour, rampColour, maxOf, effective, scheme, naView, within} = SSP;
  function sceneColours(scene) {
    const {opt, kindsOf, traceIds, detailAtoms, bondDraw, labItems, buildBondLab, paintLab, select, atomOf,
      centroid} = scene;
    // ---------------------------------------------------------------- colours and representations
    function residueColours(T, warn) {
      const R = T.residues, n = R.key.length, out = new Uint8Array(3 * n), objs = scene.sp.objects, cs = effective(scene.sp).chain_colors;
      const SCo = SCOL(), col = scene.sp.coloring || {}, KK = kindsOf(T).k;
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
      const legacy = scene.sp.color_ramps === 'legacy', lramps = {};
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
      const L0 = scene.sp.reps || [], repBy = L0.some(e => e.color_by) ? new Array(n).fill(null) : null, repAt = repBy ? new Int32Array(n).fill(-1) : null;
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
          if (!key.has(kk) && SYM()) { const it = SYM().copyLegend(Object.assign({name: o.name || '#' + (k + 1)}, (scene.rs && scene.rs.objects && scene.rs.objects[k]) || {}), L); if (it) key.set(kk, it); }
          if (!R.copy || (scene.rs && scene.rs.objects && scene.rs.objects[k] && !scene.rs.objects[k].copies)) warn.add(`colour by copy: ${o.name || 'this model'} has no copies (assembly, symmetry or symmetry mates)`);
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
          const A = scene.rs.attributes || {defs: {}, values: {}, of: []}, def = A.defs[o.attribute], vals = A.values[o.attribute];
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
      // (a layer naming atoms - color /A:161@NZ red, color element N blue: the residues it takes whole get the colour, the
      // atoms of the residues it takes in part get it alone, applied to the atoms below - atomPart)
      const atomPart = [];
      L0.forEach((e, i) => { if (!e.color) return;
        const c = hex(e.color), A = scene.selectAtoms ? scene.selectAtoms(e.select, e.object) : null, M = A ? scene.selModel(T) : null;
        const s = A ? A.residues(M, true) : select(e.select, e.object);
        if (A) { const part = A.copy(); part.andNot(window.CelerisStudioSel.fromResidues(M, s)); if (!part.empty()) atomPart.push({i, c, atoms: part}); }
        let only = true, any = false;
        for (let r = 0; r < n; r++) if (s[r]) { any = true; if (KK[r] !== G.WATER && KK[r] !== G.ION) { only = false; } if (!(repAt && repAt[r] > i)) { put(r, c); if (i > lastSet[r]) lastSet[r] = i; } }
        if (any && only) soloLayer.add(i);
      });
      let carbon = null, carbonAt = null;            // (carbonAt: the last carbon layer per residue - over earlier atoms' colours)
      if (SCo) L0.forEach((e, i) => { if (!e.adjust && !e.carbon) return;
        const s = select(e.select, e.object), h = e.carbon ? hex(e.carbon) : null;
        for (let r = 0; r < n; r++) if (s[r] && lastSet[r] <= i) {     // (<=: a layer's own colour, then its carbons / adjustment)
          if (e.adjust) { const a = SCo.adjust([out[3 * r], out[3 * r + 1], out[3 * r + 2]], e.adjust.op, e.adjust.amount); put(r, a); }
          if (h) { carbon = carbon || new Int32Array(n); carbon[r] = 1 + ((h[0] << 16) | (h[1] << 8) | h[2]); carbonAt = carbonAt || new Int32Array(n).fill(-1); carbonAt[r] = i; }
        }
      });
      ifaceColours(T, out);
      // the modifier: everything but a part faded toward the background (grey, white); atoms too (atomColours)
      const pre = out.slice();
      lastPre = pre;
      let fade = null;
      if (SCo && col.fade) {
        const f = col.fade, keep = select(f.select, f.object ?? null), bg = effective(scene.sp).bg;
        const vb = scene.viewer && scene.viewer.background, HX = /^#[0-9a-f]{6}$/i;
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
      lastAtomCols = SCo ? SCo.atomColours(T, {res: pre, coloring: col, carbon, fade, solo, kinds: KK, residueMode: effective(scene.sp).atoms === 'residue'}) : null;
      // atoms coloured alone (atomPart): over each atom's colour, unless a later layer coloured its whole residue (alpha 0
      // elsewhere: the model view's own rule)
      if (atomPart.length) {
        const A = lastAtomCols && lastAtomCols.length === 4 * T.n_atoms ? lastAtomCols : new Uint8Array(4 * T.n_atoms);
        for (const {i, c, atoms} of atomPart) atoms.forEach(a => {
          const r = T.res[a]; if (lastSet[r] > i || (repAt && repAt[r] > i)) return;
          if (carbonAt && carbonAt[r] > i && String(T.element[a] || '').toUpperCase() === 'C') return;
          const v = fade && !fade.keep[r] && SCo ? SCo.fadeColour(c, fade.to, fade.amount) : c;
          A[4 * a] = v[0]; A[4 * a + 1] = v[1]; A[4 * a + 2] = v[2]; A[4 * a + 3] = 255;
        });
        lastAtomCols = A;
      }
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
      const L = scene.surfLook, on = f.kind === 'surface' && L;
      let ops = null;
      if (on) {
        let first = null, same = true, tMax = 0;
        for (let r = 0; r < L.on.length; r++) if (L.on[r]) {
          const v = Number.isNaN(L.tr[r]) ? 0 : L.tr[r];
          if (first == null) first = v; else if (v !== first) same = false;
          if (v > tMax) tMax = v;
        }
        if (same && first > 0 && t0 == null) scene.mv.set({surface: 'transparent', transparency: first});   // (a chain's own layer over every surface residue)
        if (!same) {
          ops = new Float32Array(L.on.length).fill(-1);
          for (let r = 0; r < L.on.length; r++) if (L.on[r]) ops[r] = Math.max(0.1, 1 - (Number.isNaN(L.tr[r]) ? 0 : L.tr[r]));
          if (t0 == null || t0 <= 0) scene.mv.set({surface: 'transparent', transparency: tMax});    // (the per-residue opacity is read in the transparent look)
        }
      }
      if (scene.mv.surfaceOpacity) scene.mv.surfaceOpacity(ops);
      if (scene.mv.surfaceColors) scene.mv.surfaceColors(on && L.col ? L.col : null);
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
      const R = T.residues, n = R.key.length, out = new Uint8Array(n), cart = new Uint8Array(n), astyle = new Uint8Array(n).fill(1), objs = scene.sp.objects;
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
      if ((STUDIO_MODES[presetKey(scene.sp.render_mode)] || {}).glycans === 'snfg') {   // (a preset's: its glycans as symbols, the scene's layers over it)
        const K = kindsOf(T);
        for (let r = 0; r < n; r++) {           // (a model drawn in a style of its own - sticks, spheres, surface - keeps it)
          const o = objs[R.obj[r]] || {};
          if (K.sugar[r] && !hiddenObj(r) && (o.style || 'cartoon') === 'cartoon') { snfgOn[r] = 1; out[r] = 4; }
        }
      }
      // the scene's waters and ions (coloring waters / ions, studiocolour.js): shown, hidden, near a part, in a style -
      // before the layers, which go over them
      const WI = SCOL() ? SCOL().waterIonDisplay(T, scene.sp.coloring, kindsOf(T).k, select, within) : null;
      wiScale = WI ? WI.scale : null;
      if (WI) for (let r = 0; r < n; r++) if (WI.code[r] >= 0 && !hiddenObj(r)) { out[r] = WI.code[r]; if (WI.code[r] > 0 && WI.code[r] < 4) astyle[r] = WI.code[r]; }
      for (const e of scene.sp.reps || []) {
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
      scene.seen = new Uint8Array(n); scene.surfaceOf = new Uint8Array(n);
      let cut = false;
      const K = kindsOf(T).k, poly = r => K[r] === G.PROTEIN || K[r] === G.NUCLEIC;
      const anySurfObj = objs.some(o => o.type === 'model' && o.visible && o.style === 'surface'), anyRep = surfRep.some(x => x);
      // (a surface layer later hidden on all its residues: the server still makes the surface - studio.py surf_rep - so it
      // is cut to none, not drawn whole)
      const anyLayer = (scene.sp.reps || []).some(e => e.style === 'surface' || e.surface === true);
      for (let r = 0; r < n; r++) {
        const o = objs[R.obj[r]] || {}, surf = o.visible && o.style === 'surface' && !noSurf[r];
        if ((surf || surfRep[r]) && !off[r]) scene.surfaceOf[r] = 1;
        if (o.visible && o.style === 'surface' && (off[r] || noSurf[r])) cut = true;
        scene.seen[r] = o.visible && !off[r] && (out[r] !== 4 || (cart[r] && poly(r)) || surf || surfRep[r] || snfgOn[r]) ? 1 : 0;
      }
      if ((anyRep || anyLayer) && (!anySurfObj || scene.surfaceOf.some((x, r) => !x && objs[R.obj[r]] && objs[R.obj[r]].visible))) cut = true;   // (the surface cut to its layers)
      // the surface's residues (cut or not) with their transparency and own colour: surfaceLook
      scene.surfLook = {tr: sTr, col: sCol, on: Uint8Array.from(scene.surfaceOf)};
      if (!cut) scene.surfaceOf = null;
      const f = scene.rs.interface, fi = scene.sp.interface;
      let keep = null;
      if (f && fi && fi.residues) for (const x of f.residues) {
        const r = scene.resIdx.get(f.object + '|' + x.key);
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
      const R = T.residues, n = R.key.length, objs = scene.sp.objects, K = kindsOf(T);
      if (!K.k.some(k => k === G.NUCLEIC)) { naKey = null; return null; }
      const style = new Array(n), shape = new Array(n), color = new Array(n), thick = new Float32Array(n);
      for (let r = 0; r < n; r++) {
        const d = (objs[R.obj[r]] || {}).nucleotides || {};
        style[r] = d.style || E.nucleotides; shape[r] = d.shape || 'box'; color[r] = d.color || 'model'; thick[r] = d.thickness || 1.0;
      }
      for (const e of scene.sp.nucleotides || []) {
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
      if (!parts.length) { scene.mv.setShapes(null); return; }
      if (parts.length === 1) { scene.mv.setShapes(parts[0]); return; }
      const cat = (k, C) => { const o = new C(parts.reduce((n, m) => n + m[k].length, 0)); let at = 0; for (const m of parts) { o.set(m[k], at); at += m[k].length; } return o; };
      scene.mv.setShapes({pos: cat('pos', Float32Array), nrm: cat('nrm', Float32Array), col: cat('col', Uint8Array), res: cat('res', Float32Array)});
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
      if (!anl) anl = N.runner({api: opt.api, spec: () => scene.sp, trace: () => scene.mv && scene.mv.trace, select: t => select(t),
        changed: () => { if (anlSoon) return; anlSoon = setTimeout(() => { anlSoon = 0; if (scene.rs && scene.mv && scene.sp && scene.rs.frame.kind !== 'placement') { scene.style(scene.rs, false); scene.viewer.redraw(); } if (opt.onAnalysis) opt.onAnalysis(); }, 0); }});
      return anl;
    }
    function annotations(T, warn) {
      const A = window.CelerisStudioAnnot, list = scene.sp.annotations || [];
      if (!A || !scene.mv.setShapes) { annRes = null; return; }
      if (!traceIds.has(T)) traceIds.set(T, ++scene.traceN);
      annRes = list.length ? A.resolve(list, {T, select, atomOf}) : null;
      for (const w of (annRes && annRes.warnings) || []) warn.add(w);
      const key = traceIds.get(T) + '|' + (T.xyzRev || 0) + '|' + JSON.stringify(list);
      if (key === annKey && annMv === scene.mv) return;
      annKey = key; annMv = scene.mv;
      annMesh = annRes ? A.mesh(annRes, {T}) : null;
      pushShapes();
    }
    // the unit cells shown (objects[i].cell: the resolved crystal's corners, A) as thin edges among the shapes
    function cellShapes(T) {
      const Y = SYM(); if (!Y || !scene.mv.setShapes) return;
      const list = scene.sp.objects.map((o, k) => (o.type === 'model' && o.cell && o.visible !== false && scene.rs && scene.rs.objects && scene.rs.objects[k]
        && scene.rs.objects[k].crystal && scene.rs.objects[k].crystal.corners ? scene.rs.objects[k].crystal.corners : null)).filter(Boolean);
      if (!traceIds.has(T)) traceIds.set(T, ++scene.traceN);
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
      if (!A || !annRes || !scene.mv || !scene.viewer || !scene.viewer.head) return 0;
      const T = scene.mv.trace, ap = T.apix || 1, o = T.origin || [0, 0, 0], {s: vs, o: vo} = G.voxToBox(scene.viewer.head);
      const VG = window.CelerisV3Geom, cam = scene.viewer.camera(), rect = {x: 0, y: 0, w: W, h: H};
      return A.paint(g, annRes, p => VG.project(cam, [0, 1, 2].map(k => (p[k] - o[k]) / ap * vs[k] + vo[k]), rect), scale, W, H);
    }
    function glycanSymbols(T) {
      const SN = window.CelerisSNFG;
      if (!SN || !scene.mv.setShapes) return;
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
      const f = scene.rs && scene.rs.interface, fi = scene.sp && scene.sp.interface; if (!f || !fi || !scene.resIdx) return null;
      if (ifMemo && ifMemo.f === f && ifMemo.T === T && ifMemo.a === fi.a && ifMemo.b === fi.b) return ifMemo;
      const R = T.residues, n = R.key.length, inIf = new Uint8Array(n), side = new Uint8Array(n), mol = new Uint8Array(n);
      for (const x of f.residues || []) { const r = scene.resIdx.get(f.object + '|' + x.key); if (r != null) { inIf[r] = 1; side[r] = x.side; } }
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
      const fc = scene.sp.interface && scene.sp.interface.context;
      if (fc !== 'hide' && fc !== 'cartoon') return;
      const ir = ifaceRes(T); if (!ir) return;
      const R = T.residues, objs = scene.sp.objects;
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
      const fi = scene.sp.interface; if (!fi || !fi.side_colors) return;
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
      const FL = window.CelerisStudioIfLabels, fi = scene.sp.interface, f = scene.rs && scene.rs.interface;
      if (!FL || !fi || !f || !fi.labels || fi.labels.on === false || !scene.resIdx) return;
      const L = Object.assign({}, FL.DEFAULTS, fi.labels), list = FL.items(f, L);
      const items = labItems(T, f, L, k => scene.resIdx.get(f.object + '|' + k), fi.side_colors);
      // (the interface's atoms: labels keep off them where they can - out of a dense site, with leaders)
      const ir = ifaceRes(T), atoms = [];
      if (ir) for (let i = 0; i < T.n_atoms; i++) if (ir.inIf[T.res[i]] && scene.lastRep && scene.lastRep[T.res[i]] >= 1 && scene.lastRep[T.res[i]] <= 3) atoms.push(i);
      const stepA = Math.max(1, Math.ceil(atoms.length / 1500));
      const lengths = fi.lengths !== false && scene.sp.distance_labels !== false;
      ifLab = {items, atoms: atoms.filter((_, k) => k % stepA === 0), leaders: L.leaders !== false,
        bonds: (fi.bonds !== false ? f.bonds : []).map(bb => bondDraw(bb, {lengths, lsize: 0.85 * L.size}))};
      if (list.length && !items.length) warn.add('interface labels: none of the residues is drawn');
    }
    // the labels painted at W x H px (scale: px per view px - an export's), the interface's bonds and lengths with them
    const paintIfLabels = (g, W, H, scale = 1, tscale = 1) => paintLab(ifLab, g, W, H, scale, tscale, ifMove);
    const vstHidden = () => !!(scene.viewer && scene.viewer.state && scene.viewer.state.hideLabels);   // (labels hidden: Shift + V)
    function residueColour(r) { if (!lastCols || r < 0 || 3 * r + 2 >= lastCols.length) return null; return '#' + [0, 1, 2].map(i => lastCols[3 * r + i].toString(16).padStart(2, '0')).join(''); }

    // ---------------------------------------------------------------- labels, distances, the interface's bonds
    function overlays(warn) {
      const T = scene.mv.trace, R = T.residues, extra = [], dashes = [];
      for (const e of scene.sp.labels || []) {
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
          const a = scene.caOf[r] >= 0 ? scene.caOf[r] : -1;
          let p = a >= 0 ? [T.xyz[3 * a], T.xyz[3 * a + 1], T.xyz[3 * a + 2]] : null;
          if (!p) { const at = []; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r) at.push(i); p = centroid(at); }
          const nm = String(R.name[r] || ''), lab = e.text || `${nm.charAt(0)}${nm.slice(1).toLowerCase()} ${R.num[r]}`;
          if (p) extra.push({xyz: p, color: col, label: lab});
        }
      }
      for (const d of scene.sp.distances || []) {
        const a = atomOf(d.a), b = atomOf(d.b);
        if (a < 0 || b < 0) { warn.add(`distance ${d.a} - ${d.b}: no such atom${a < 0 && b < 0 ? 's' : ''}`); continue; }
        dashes.push({a, b, color: d.color || BOND.distance, dash: [5, 4], label: dist(a, b).toFixed(1) + ' Å'});
      }
      const f = scene.rs.interface, fi = scene.sp.interface;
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
      scene.bondLab = buildBondLab(T);
      if (snfgBuilt) for (const [p, q] of snfgBuilt.links) extra.push({xyz: [...p, ...q], color: '#8a8f99'});   // (glycan links: sticks between symbols)
      scene.mv.extra(extra);
      scene.mv.overlay({dashes, labels: scene.sp.distance_labels !== false});
      scene.overlayN = extra.length + dashes.length;          // (snapshot: the labels' layer composited only when it has any)
    }
    function dist(a, b) {
      const T = scene.mv.trace, X = T.xyz;
      return Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]) * (T.apix || 1);
    }

    Object.assign(scene, {residueColours, surfaceLook, reps, nucleotideStyles, analysisRunner, annotations,
      cellShapes, paintAnnotations, glycanSymbols, ifaceRes, IF_SIDES, BACKBONE, paintIfLabels, vstHidden,
      residueColour, overlays, dist});
    Object.defineProperties(scene, {
      legendItems: {get: () => legendItems, set: v_ => { legendItems = v_; }},
      lastAtomCols: {get: () => lastAtomCols, set: v_ => { lastAtomCols = v_; }},
      lastPre: {get: () => lastPre, set: v_ => { lastPre = v_; }},
      wiScale: {get: () => wiScale, set: v_ => { wiScale = v_; }},
      lastCols: {get: () => lastCols, set: v_ => { lastCols = v_; }},
      annRes: {get: () => annRes, set: v_ => { annRes = v_; }}, anl: {get: () => anl, set: v_ => { anl = v_; }},
      ifLab: {get: () => ifLab, set: v_ => { ifLab = v_; }},
      ifBoxes: {get: () => ifBoxes, set: v_ => { ifBoxes = v_; }},
      ifMove: {get: () => ifMove, set: v_ => { ifMove = v_; }},
    });
  }
  Object.assign(SSP, {sceneColours});
})();
