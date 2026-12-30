// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio scene, part 2 of studioscene.js: a scene's residues and selections (sceneSel(scene), called by create()) -
// residue kinds, the cartoon's settings, the roving display and detail, the layout of bond and interface labels,
// select() and the atoms / residues of a selection.
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts;       // this script's parts so far (studioscene.js: the list)
  const {G, ATTR, SCOL, BOND, REP, STUDIO_MODES, presetKey, hex} = SSP;
  function sceneSel(scene) {
    const {opt} = scene;
    // ---------------------------------------------------------------- residues, selections, atoms
    function indexTrace(T) {
      const R = T.residues, n = R.key.length;
      scene.resIdx = new Map();
      for (let r = 0; r < n; r++) scene.resIdx.set(R.obj[r] + '|' + R.key[r], r);
      scene.caOf = new Int32Array(n).fill(-1);
      for (const a of T.ca || []) scene.caOf[T.res[a]] = a;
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
    const traceIds = new WeakMap(); let traceN = 0, ssMemo = {key: null, set: null}, ssBusy = false;
    // the secondary structure set by hand (each model's ss entries: 255 = as found) into ssMemo, worked out again when
    // the entries change; its key. Selections read it too (helix, strand, coil), before or after the cartoon is set.
    function handSs(T, objs) {
      if (!traceIds.has(T)) traceIds.set(T, ++traceN);
      const n = T.residues.key.length;
      const ssKey = traceIds.get(T) + '|' + JSON.stringify(objs.map(o => (o.type === 'model' && o.ss && o.ss.length ? o.ss : null)));
      if (ssKey !== ssMemo.key && !ssBusy) {
        ssBusy = true;                               // (an entry's text that reads helix: the entries before it)
        try {
          let set = null;
          objs.forEach((o, i) => {
            if (o.type !== 'model' || !o.ss || !o.ss.length) return;
            if (!set) set = new Uint8Array(n).fill(255);
            for (const e of o.ss) { const m = select(e.select, i), t = {coil: 0, helix: 1, strand: 2}[e.type]; for (let r = 0; r < n; r++) if (m[r]) set[r] = t; }
          });
          ssMemo = {key: ssKey, set};
        } finally { ssBusy = false; }
      }
      return ssKey;
    }
    function cartoon(T, sp, preview = false) {
      if (!scene.mv.setCartoon) return;
      const c = cartoonArgs(T, sp);
      scene.mv.setCartoon(c.shape, c.set, {key: c.key, preview});
    }
    // the cartoon of the scene's models: {shape, set, key} for setCartoon - or for the model view's first ribbon
    // (sceneLoad: modelview attach / setTrace {cartoon}, so the ribbon is made once at an open, not twice); early (the
    // trace not indexed yet): null when a model's secondary structure set by hand needs its selections
    function cartoonArgs(T, sp, early = false) {
      const R = T.residues, n = R.key.length, objs = sp.objects;
      if (early && objs.some(o => o.type === 'model' && o.ss && o.ss.length)) return null;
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
      const ssKey = handSs(T, objs);
      // a model sized by an attribute as a tube (studioattr.js cartoonSizes: size_by target cartoon): its residues in
      // styles of their own, drawn as coil
      const W = ATTR() && scene.rs ? ATTR().cartoonSizes(sp, scene.rs, n, R.obj) : null;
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
      return {shape, set, key: JSON.stringify(shapes) + '|' + ssKey + wkey};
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
      rov = o && scene.mv && scene.mv.trace && scene.mv.trace.n_atoms ? o : null; rovAt = null; rovKey = '';
      const mapOn = !!(rov && rov.map && f && f.kind === 'map');
      if (scene.mv && scene.mv.centreSphere) {
        if (mapOn) {
          if (!rovRadiusSet) rovPrevRadius = scene.mv.mapRadius;
          scene.mv.centreSphere(true); scene.mv.setMapRadius(rov.radius); rovRadiusSet = rov.radius;
        } else if (rovRadiusSet) { scene.mv.centreSphere(false); scene.mv.setMapRadius(rovPrevRadius); rovRadiusSet = 0; }
      }
      if (!rov) {
        rovN = 0; clearTimeout(rovTrail); rovTrail = 0;
        if (rovHook) { rovHook(); rovHook = null; }
        return;
      }
      if (!rovHook && scene.viewer && scene.viewer.addFrame) rovHook = scene.viewer.addFrame(() => rovingTick(false));
      rovingTick(true);
    }
    function rovingTick(force) {
      if (!rov || !scene.mv || !scene.mv.trace || !scene.lastRep || (rovHold && !force)) return;
      const c = scene.mv.centreVox(); if (!c) return;
      const T = scene.mv.trace, ap = T.apix || 1, now = performance.now();
      if (!force) {
        if (rovAt && Math.hypot(c[0] - rovAt[0], c[1] - rovAt[1], c[2] - rovAt[2]) * ap < 0.5) return;
        if (now - rovT < 100) {
          if (!rovTrail) rovTrail = setTimeout(() => { rovTrail = 0; rovingTick(false); }, 100 - (now - rovT) + 5);
          return;
        }
      }
      clearTimeout(rovTrail); rovTrail = 0;
      rovAt = c; rovT = now;
      const near = G.nearPoint(T, c, rov.radius), K = kindsOf(T).k, out = scene.lastRep.atoms.slice(), v = REP[rov.style] || 1;
      let key = '', k = 0;
      for (let r = 0; r < out.length; r++) if (near[r] && out[r] === 0 && K[r] !== G.WATER) { out[r] = v; key += r + ','; k++; }
      if (key === rovKey && !force) return;
      if (key !== rovKey) scene.styledAt = performance.now();
      rovKey = key; rovN = k;
      scene.mv.display({atoms: out, cartoon: scene.lastRep.cart, keep: scene.lastRep.keep});   // (the cartoon kept: the residues about the centre show their side chains)
    }
    // the roving detail (studio.js `roving detail ...`): page state, never the scene's. The
    // residues within radius of the view's centre (a middle click centres on one; then wherever the centre goes,
    // 0.5 A and 250 ms apart) drawn in atoms over the cartoon, their hydrogen bonds, salt bridges (and contacts when
    // asked) - the server's rules (studio_analysis) - as dashed lines with lengths, the bonded residues labelled, the
    // rest faded when asked. Off: the scene's own display again (nothing of it is in the spec: undo, save and export
    // of the scene know nothing of it; 'roving detail keep' writes it into the scene as an analysis)
    let det = null, detRes = null, detPairs = [], detAt = null, detT = 0, detTrail = 0, detHook = null, detSeq = 0, detKey = '', detCentre = -1;
    function detailSet(o, at) {
      det = o && scene.mv && scene.mv.trace && scene.mv.trace.n_atoms ? Object.assign({radius: 8, interactions: ['hbonds', 'salt'], fade: false, style: 'res3', which: 'bonded', atoms: true, lengths: true}, o) : null;
      detAt = null; detKey = ''; clearTimeout(detTrail); detTrail = 0;
      if (!det) {
        detRes = null; detPairs = []; detCentre = -1; detSeq++;
        if (detHook) { detHook(); detHook = null; }
        if (scene.rs && scene.mv && scene.rs.frame.kind !== 'placement') { scene.style(scene.rs, false); scene.viewer.redraw(); }
        return;
      }
      let c0 = null;
      if (at != null && at >= 0) {                     // (the residue's centre now: the view's flight there takes a while)
        detCentre = at; scene.mv.centre(at);
        const T = scene.mv.trace, ids = []; for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === at) ids.push(i);
        if (ids.length) c0 = [0, 1, 2].map(k => ids.reduce((a, i) => a + T.xyz[3 * i + k], 0) / ids.length);
      }
      if (!detHook && scene.viewer && scene.viewer.addFrame) detHook = scene.viewer.addFrame(() => detailTick(false));
      detailTick(true, c0);
    }
    function detailTick(force, at = null) {
      if (!det || !scene.mv || !scene.mv.trace || !scene.lastRep || (rovHold && !force)) return;     // (an export's framing moves nothing)
      const c = at || scene.mv.centreVox(); if (!c) return;
      const T = scene.mv.trace, ap = T.apix || 1, now = performance.now();
      if (!force) {
        if (detAt && Math.hypot(c[0] - detAt[0], c[1] - detAt[1], c[2] - detAt[2]) * ap < 0.5) return;
        if (now - detT < 250) { if (!detTrail) detTrail = setTimeout(() => { detTrail = 0; detailTick(false); }, 250 - (now - detT) + 5); return; }
      }
      detAt = c; detT = now;
      const near = G.nearPoint(T, c, det.radius), K = kindsOf(T).k, R = T.residues, objs = scene.sp.objects;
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
      if (!scene.mv || !scene.rs || !scene.sp || scene.rs.frame.kind === 'placement') return;
      scene.styledAt = performance.now();
      scene.lastRep = scene.reps(scene.mv.trace);
      scene.mv.display({atoms: scene.lastRep.atoms, cartoon: scene.lastRep.cart, keep: scene.lastRep.keep});
      if (scene.lastCols) scene.mv.customColors(detailColours(scene.lastCols));
      scene.overlays(new Set());
      if (rov) rovingTick(true);
      scene.viewer.redraw();
      if (opt.onDetail) opt.onDetail();             // (the page's table of the site's bonds)
    }
    // (the residues about the centre shown in atoms: one atom of each - reps() shows the residue - and the bonds' ends)
    function detailAtoms() {
      if (!det || !detRes || !scene.mv) return [];
      const T = scene.mv.trace, first = new Map(); for (let i = 0; i < T.n_atoms; i++) if (detRes.has(T.res[i]) && !first.has(T.res[i])) first.set(T.res[i], i);
      return [...first.values()].concat(detPairs.flatMap(p => [p.a1, p.a2]));
    }
    // the rest faded toward the background (fade on)
    function detailColours(cols) {
      if (!det || !det.fade || !detRes) return cols;
      // (the colour fade's own function - studiocolour fadeColour, as coloring.fade draws it - at the interface's 0.62)
      const out = Uint8Array.from(cols), bg = hex((scene.viewer && scene.viewer.background) || '#ffffff'), SC0 = SCOL(), FC = SC0 && SC0.fadeColour;
      for (let r = 0; 3 * r + 2 < out.length; r++) if (!detRes.has(r)) {
        const c = [out[3 * r], out[3 * r + 1], out[3 * r + 2]], t = FC ? FC(c, bg, 0.62) : c.map((x, k) => Math.round(x + (bg[k] - x) * 0.62));
        out[3 * r] = t[0]; out[3 * r + 1] = t[1]; out[3 * r + 2] = t[2];
      }
      return out;
    }
    // the site's bonds in the interface's form (kind, t1, t2, r1, r2 residue keys, n1, n2 atom names, d)
    function detailBonds() {
      if (!det || !scene.mv) return [];
      const T = scene.mv.trace;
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
        if (r == null || !(scene.sp.objects[R.obj[r]] || {}).visible) continue;
        if (it.atom) { if (it.t < 0 || it.t >= T.n_atoms) continue; p = [T.xyz[3 * it.t], T.xyz[3 * it.t + 1], T.xyz[3 * it.t + 2]]; }
        else {
          const ids = want.get(r) || [], atoms = scene.lastRep && scene.lastRep[r] >= 1 && scene.lastRep[r] <= 3;
          const sc = ids.filter(i => !scene.BACKBONE.has(String(T.name[i] || '')));
          p = atoms && sc.length ? ctr(sc) : scene.caOf[r] >= 0 ? [T.xyz[3 * scene.caOf[r]], T.xyz[3 * scene.caOf[r] + 1], T.xyz[3 * scene.caOf[r] + 2]] : ctr(ids);
        }
        if (!p) continue;
        const e = it.edit || {}, side = it.side || 1;
        const base = L.color === 'side' ? (sideColors || scene.IF_SIDES)[side - 1] : L.color === 'chain' ? null : L.color;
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
      for (const g of scene.anl ? scene.anl.results() : []) {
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
      if (!FL || !lab || !scene.mv || !scene.viewer || !scene.viewer.head) return null;
      const T = scene.mv.trace, VG = window.CelerisV3Geom, cam = scene.viewer.camera(), rect = {x: 0, y: 0, w: W, h: H}, {s: vs, o: vo} = G.voxToBox(scene.viewer.head);
      const band = scene.mv.clipBand, kA = scene.perA();          // (labels of what the clip planes remove: hidden with it)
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
        labels.push({key: it.key, text: it.text, ax: q.x, ay: q.y, color: it.color || scene.residueColour(it.r), size: it.size, bold: it.bold, box: it.box,
          dx: mvd ? mvd.dx : it.dx, dy: mvd ? mvd.dy : it.dy});
      }
      const atomsXY = []; for (const i of lab.atoms || []) { const q = at(atom(i)); if (q) atomsXY.push([q.x, q.y]); }
      return FL.paint(g, {labels, dashes, atoms: atomsXY}, {scale, tscale, W, H, dark: scene.bgDark(), leaders: lab.leaders !== false});
    }
    const paintResLabels = (g, W, H, scale = 1, tscale = 1) => paintLab(bondLab, g, W, H, scale, tscale);
    // ---------------------------------------------------------------- selections (web/studiosel.js: the one grammar)
    // the scene's atoms as the selection language reads them: one per trace; the hand-set secondary structure, the
    // interface, the attributes, the saved selections and the selection now are read when asked (they change without a
    // new trace)
    const SEL = () => window.CelerisStudioSel;
    const selModels = new WeakMap(), ssFound = new WeakMap();
    function selModel(T) {
      let M = selModels.get(T);
      if (M) return M;
      const K = kindsOf(T);
      M = SEL().fromTrace(T, {kinds: K.k, flags: {sugar: K.sugar, peptide: K.peptide, site: K.site},
        objects: scene.sp ? scene.sp.objects.length : undefined,
        ss: () => {
          // (as computed - not the drawn one, which holds the hand-set entries of its last draw - with today's entries over it)
          if (scene.sp && scene.sp.objects) handSs(T, scene.sp.objects);
          let base = ssFound.get(T); if (!base) { base = G.secondary(T); ssFound.set(T, base); }
          const set = ssMemo.set;
          if (!set || set.length !== base.length) return base;
          const out = Uint8Array.from(base); for (let r = 0; r < out.length; r++) if (set[r] !== 255) out[r] = set[r];
          return out;
        },
        iface: () => { const ir = scene.ifaceRes ? scene.ifaceRes(T) : null; return ir ? ir.inIf : null; },
        attr: name => {
          const A = scene.rs && scene.rs.attributes; if (!A || !A.values) return null;
          const key = Object.hasOwn(A.values, name) ? name : Object.keys(A.values).find(k => k.toLowerCase() === name);
          return key ? {level: 'residue', values: A.values[key]} : null;
        },
        named: name => { const S0 = (scene.sp && scene.sp.selections) || {}; return Object.hasOwn(S0, name) ? S0[name] : null; },
        current: () => (scene.selNow != null ? scene.selNow : (scene.sp && scene.sp.selection) || '')});
      selModels.set(T, M);
      return M;
    }
    // a selection's atoms (CelerisStudioSel.AtomSet over the trace's atoms); object: the model the text's parts without #N
    // belong to (a layer's own object). A text that does not read selects nothing (selectError says why).
    function selectAtoms(text, object = null) {
      const T = scene.mv && scene.mv.trace; if (!T || !SEL()) return null;
      const M = selModel(T);
      try { return SEL().evaluate(String(text || ''), M, {object}); } catch (e) { return SEL().AtomSet.none(M.nAtoms); }
    }
    function selectError(text) {
      const T = scene.mv && scene.mv.trace; if (!T || !SEL()) return null;
      try { SEL().evaluate(String(text || ''), selModel(T)); return null; } catch (e) { return e.message; }
    }
    // a selection's residues (1: at least one of its atoms selected), as every residue-level part of the scene reads it
    function select(text, object = null) {
      const T = scene.mv && scene.mv.trace; if (!T) return new Uint8Array(0);
      if (!SEL()) return new Uint8Array(T.residues.key.length);
      try { return SEL().residuesOf(String(text || ''), selModel(T), {object}); } catch (e) { return new Uint8Array(T.residues.key.length); }
    }
    // '[#N/]A:161[:NZ]' -> residue (and atom) indices
    function residueOf(text) {
      const T = scene.mv && scene.mv.trace; if (!T) return -1;
      const m = /^(?:#(\d+)\/)?([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?):(-?\d+[A-Za-z]?)/.exec(String(text).trim()); if (!m) return -1;
      const R = T.residues, obj = m[1] ? +m[1] - 1 : null;
      for (let r = 0; r < R.key.length; r++) if ((obj == null || R.obj[r] === obj) && R.chain0[r] === m[2] && String(R.num[r]) === m[3]) return r;
      return -1;
    }
    function atomOf(text) {
      const T = scene.mv && scene.mv.trace; if (!T) return -1;
      const r = residueOf(text), nm = String(text).trim().split(':')[2];
      if (r < 0 || !nm) return -1;
      for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === r && T.name && T.name[i] === nm) return i;
      return -1;
    }
    function atomText(i) {
      const T = scene.mv.trace, r = T.res[i], R = T.residues;
      return `${R.obj[r] ? '#' + (R.obj[r] + 1) + '/' : ''}${R.chain0[r]}:${R.num[r]}:${T.name ? T.name[i] : '?'}`;
    }
    const centroid = list => {
      const T = scene.mv.trace, c = [0, 0, 0]; let k = 0;
      for (const i of list) { c[0] += T.xyz[3 * i]; c[1] += T.xyz[3 * i + 1]; c[2] += T.xyz[3 * i + 2]; k++; }
      return k ? c.map(v => v / k) : null;
    };

    Object.assign(scene, {selNow: null, indexTrace, kindsOf, firstAtoms, traceIds, cartoon, cartoonArgs, rovingSet, rovingTick, detailSet,
      detailTick, detailAtoms, detailColours, detailInfo, bondDraw, labItems, buildBondLab, paintLab, paintResLabels,
      select, selectAtoms, selectError, selModel, residueOf, atomOf, atomText, centroid});
    Object.defineProperties(scene, {
      traceN: {get: () => traceN, set: v_ => { traceN = v_; }}, rov: {get: () => rov, set: v_ => { rov = v_; }},
      rovAt: {get: () => rovAt, set: v_ => { rovAt = v_; }},
      rovRadiusSet: {get: () => rovRadiusSet, set: v_ => { rovRadiusSet = v_; }},
      rovHook: {get: () => rovHook, set: v_ => { rovHook = v_; }}, rovN: {get: () => rovN, set: v_ => { rovN = v_; }},
      rovHold: {get: () => rovHold, set: v_ => { rovHold = v_; }}, det: {get: () => det, set: v_ => { det = v_; }},
      detRes: {get: () => detRes, set: v_ => { detRes = v_; }},
      detPairs: {get: () => detPairs, set: v_ => { detPairs = v_; }},
      detAt: {get: () => detAt, set: v_ => { detAt = v_; }},
      detHook: {get: () => detHook, set: v_ => { detHook = v_; }},
      detSeq: {get: () => detSeq, set: v_ => { detSeq = v_; }},
      detKey: {get: () => detKey, set: v_ => { detKey = v_; }},
      detCentre: {get: () => detCentre, set: v_ => { detCentre = v_; }},
      bondLab: {get: () => bondLab, set: v_ => { bondLab = v_; }},
    });
  }
  Object.assign(SSP, {sceneSel});
})();
