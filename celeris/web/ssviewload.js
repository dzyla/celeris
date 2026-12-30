// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio scene, part 4 of studioscene.js: a scene's frame and trace (sceneLoad(scene), called by create()) - the
// volume and the joined trace loaded, a placement, a multi-model file's states, morphs and fades, the view's frame.
(function () {
  'use strict';
  const SSP = window.CelerisStudioSceneParts;       // this script's parts so far (studioscene.js: the list)
  const {V, G, sleep, levelValue} = SSP;
  // ---------------------------------------------------------------- object traces (studio.py pack_trace)
  // A binary resolve gives each model object's trace by key (in A, its file's frame): fetched once, kept here for every
  // scene of the page (at most TRACE_KEEP atoms, the oldest dropped), joined on the frame's grid by joinTraces.
  const TRACE_KEEP = 8e6, traceStore = new Map(), traceWait = new Map();
  const PER_RES = ['key', 'chain', 'name', 'num', 'b', 'entity', 'hydro', 'charge', 'cons', 'q', 'cc', 'copy', 'state'];
  // the bytes -> {n_atoms, xyz (Float32Array, A), res / ca / bonds (Int32Array), element / name (arrays), residues
  // {key, chain, ... as arrays, nulls kept}, instances}
  function unpackTrace(buf) {
    const u8 = new Uint8Array(buf);
    if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'CTR1') throw new Error('not a packed trace');
    const n = new DataView(buf).getUint32(4, true), head = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + n))), base = 8 + n;
    const out = {n_atoms: head.n_atoms, residues: {}};
    const put = (name, v) => { if (name.startsWith('residues.')) out.residues[name.slice(9)] = v; else out[name] = v; };
    for (const [name, kind, cnt, off] of head.columns) {
      const at = base + off, perRes = name.startsWith('residues.');
      let v;
      if (kind === 'f4' || kind === 'fn' || kind === 'fn8') {
        const a = kind === 'fn8' ? new Float64Array(buf, at, cnt) : new Float32Array(buf, at, cnt);
        v = kind !== 'f4' ? Array.from(a, x => (x === x ? x : null)) : perRes ? Array.from(a) : a;
      } else if (kind === 'i4') { const a = new Int32Array(buf, at, cnt); v = perRes ? Array.from(a) : a; }
      else if (kind === 'u2') { const a = new Uint16Array(buf, at, cnt), d = head.dicts[name]; v = new Array(cnt); for (let i = 0; i < cnt; i++) v[i] = d[a[i]]; }
      else throw new Error(`a packed trace's column of kind ${kind}`);
      put(name, v);
    }
    for (const [name, v] of Object.entries(head.lists || {})) put(name, v);
    if (head.instances) out.instances = head.instances;
    return out;
  }
  async function traceOf(url, key) {
    if (traceStore.has(key)) { const t = traceStore.get(key); traceStore.delete(key); traceStore.set(key, t); return t; }
    if (!traceWait.has(key)) traceWait.set(key, (async () => {
      const r = await fetch(url(`/api/project/studio/trace?key=${encodeURIComponent(key)}`));
      if (!r.ok) throw new Error(`a model's atoms could not be read (${r.status})`);
      const t = unpackTrace(await r.arrayBuffer());
      traceStore.set(key, t);
      let all = 0; for (const x of traceStore.values()) all += x.n_atoms;
      for (const [k, x] of traceStore) { if (all <= TRACE_KEEP || traceStore.size <= 1) break; if (k !== key) { traceStore.delete(k); all -= x.n_atoms; } }
      return t;
    })().finally(() => traceWait.delete(key)));
    return traceWait.get(key);
  }
  // an object's 12 numbers (3 x 4 row-major R | t, A) -> {R, t}; null: none
  const matOf = T => (T && T.length === 12 && !T.every((v, i) => Math.abs(v - [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0][i]) < 1e-12)
    ? {R: [[T[0], T[1], T[2]], [T[4], T[5], T[6]], [T[8], T[9], T[10]]], t: [T[3], T[7], T[11]]} : null);
  // the objects' traces joined on the frame's grid (studio.py join_traces: a chain id an earlier object used gets the
  // object's number, A then A2) in its voxels (x - origin) / apix to 0.01 as the server rounds; an object whose
  // trace is not `moved` gets its spec transform here. r.trace set; also the transform each object is drawn with.
  function joinTraces(r, list) {
    const f = r.frame, ap = f.apix, org = f.origin, objs = (r.spec && r.spec.objects) || [];
    let NA = 0, NC = 0, NB = 0;
    for (const t of list) if (t) { NA += t.n_atoms; NC += t.ca.length; NB += t.bonds.length; }
    const xyz = new Float32Array(3 * NA), res = new Int32Array(NA), ca = new Int32Array(NC), bonds = new Int32Array(NB);
    const element = new Array(NA), name = new Array(NA), R0 = {}, chain0 = [], obj = [], used = new Set(), placed = {};
    for (const x of PER_RES) R0[x] = [];
    let a0 = 0, c0 = 0, b0 = 0, r0 = 0, inst = null;
    list.forEach((t, k) => {
      if (!t) return;
      const info = r.traces[k], R = t.residues, nres = R.key.length;
      let chains = R.chain;
      if (k && chains.some(c => used.has(c))) chains = chains.map(c => (used.has(c) ? c + String(k + 1) : c));
      for (const c of chains) used.add(c);
      // (an object at one of its states: the places the answer's states give for it, in the frame's voxels as they are)
      const SX = info.state && r.states && r.states[String(k)] ? r.states[String(k)][info.state - 1] : null;
      const T = info.moved ? null : matOf((objs[k] || {}).transform), X = t.xyz;
      placed[k] = info.moved ? null : JSON.stringify((objs[k] || {}).transform || null);
      for (let i = 0; i < t.n_atoms; i++) {
        let x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
        if (T) { const {R: M, t: d} = T; const x1 = M[0][0] * x + M[0][1] * y + M[0][2] * z + d[0], y1 = M[1][0] * x + M[1][1] * y + M[1][2] * z + d[1]; z = M[2][0] * x + M[2][1] * y + M[2][2] * z + d[2]; x = x1; y = y1; }
        const o = 3 * (a0 + i);
        xyz[o] = Math.round((x - org[0]) / ap * 100) / 100; xyz[o + 1] = Math.round((y - org[1]) / ap * 100) / 100; xyz[o + 2] = Math.round((z - org[2]) / ap * 100) / 100;
        if (SX && SX.length === 3 * t.n_atoms) { xyz[o] = SX[3 * i]; xyz[o + 1] = SX[3 * i + 1]; xyz[o + 2] = SX[3 * i + 2]; }
        res[a0 + i] = t.res[i] + r0; element[a0 + i] = t.element[i]; name[a0 + i] = t.name ? t.name[i] : '';
      }
      for (let i = 0; i < t.ca.length; i++) ca[c0 + i] = t.ca[i] + a0;
      for (let i = 0; i < t.bonds.length; i++) bonds[b0 + i] = t.bonds[i] + a0;
      for (const x of PER_RES) {
        const v = x === 'chain' ? chains : x === 'cons' ? (info.cons || R.cons) : R[x], dst = R0[x];
        for (let j = 0; j < nres; j++) dst.push(v ? (v[j] === undefined ? null : v[j]) : null);
      }
      const c0s = R.chain0 || R.chain; for (let j = 0; j < nres; j++) { chain0.push(c0s[j]); obj.push(k); }
      for (const g of t.instances || []) {         // (a model's copies: their sets at the joined trace's places, in voxels)
        const copies = g.copies.map(c => {
          const m = c.m, A = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], b = [m[3], m[7], m[11]];
          const tv = [0, 1, 2].map(i => (A[i][0] * org[0] + A[i][1] * org[1] + A[i][2] * org[2] + b[i] - org[i]) / ap);
          return Object.assign({}, c, {m: [m[0], m[1], m[2], tv[0], m[4], m[5], m[6], tv[1], m[8], m[9], m[10], tv[2]].map(v => Math.round(v * 1e7) / 1e7)});
        });
        (inst = inst || []).push(Object.assign({}, g, {res0: g.res0 + r0, atom0: g.atom0 + a0, object: k, copies}));
      }
      a0 += t.n_atoms; c0 += t.ca.length; b0 += t.bonds.length; r0 += nres;
    });
    const mapRel = f.kind === 'map' ? f.path : `studio/cache/${f.key}/surface.mrc`;
    const out = {map: mapRel, apix: ap, origin: org, n_atoms: NA, xyz, element, name, res, ca, bonds, residues: Object.assign(R0, {chain0, obj})};
    for (const x of ['q', 'cc', 'cons', 'copy', 'state']) if (!out.residues[x].some(v => v != null)) delete out.residues[x];
    if (inst) out.instances = inst;
    r.trace = NA || list.some(Boolean) ? out : null;
    r.placed = placed; r.tlist = list;
    return r;
  }
  async function fetchTraces(r, url) {
    const list = await Promise.all((r.traces || []).map(e => (e ? traceOf(url, e.key) : null)));
    return list.some(Boolean) ? joinTraces(r, list) : Object.assign(r, {trace: null, placed: {}, tlist: list});
  }
  // ---------------------------------------------------------------- an empty frame's occluder
  // A scene of models alone has an empty frame (studio.py empty_grid / empty_payload): its volume, filled here with the
  // Gaussian surface of the atoms drawn (interfacejob.surface_map's), gives the view its occlusion and shadows - made
  // again when a model moves (the hidden surface the server made before did not follow a move made in the page).
  // interfaces.surface_radius (tests/test_studio_traces.py checks the two agree)
  const SURF_R = {C: 1.87, N: 1.65, O: 1.40, S: 1.85, P: 1.90, SE: 1.90, MG: 1.39, ZN: 1.39, CA: 1.20, NA: 1.75, K: 2.75,
    CL: 1.75, BR: 1.85, I: 1.98, MN: 1.73, FE: 1.90, CO: 1.90, NI: 1.63, CU: 1.75, CD: 1.58, HG: 1.90, GD: 2.75};
  const VDW_R = [['H', 1.20], ['C', 1.70], ['N', 1.55], ['O', 1.52], ['S', 1.80], ['P', 1.80], ['F', 1.47], ['CL', 1.75],
    ['BR', 1.85], ['I', 1.98], ['FE', 1.80], ['ZN', 1.80], ['MG', 1.70], ['CA', 1.70], ['CU', 1.80], ['NA', 1.80],
    ['PB', 1.80], ['CO', 1.80], ['NI', 1.80], ['MO', 1.80], ['W', 1.80]];
  const SP2_C = 1.76, SP2_SC = new Set(['ASP|CG', 'GLU|CD', 'ASN|CG', 'GLN|CD', 'ARG|CZ', 'HIS|CG', 'HIS|CD2', 'HIS|CE1',
    ...['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'].flatMap(a => ['PHE|' + a, 'TYR|' + a]),
    ...['CG', 'CD1', 'CD2', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'].map(a => 'TRP|' + a)]);
  const NUC_R = new Set(['A', 'G', 'C', 'U', 'DA', 'DG', 'DC', 'DT', 'DU', 'RA', 'RG', 'RC', 'RT', 'RU']);
  const WATER = new Set(['HOH', 'WAT', 'OH2', 'DOD', 'TP3', 'TIP', 'SOL']);
  function surfaceRadius(el, name, res) {
    el = String(el || '').trim().toUpperCase(); name = String(name || '').trim().toUpperCase(); res = String(res || '').trim().toUpperCase();
    if (el === 'C') return name === 'C' || SP2_SC.has(res + '|' + name) || (NUC_R.has(res) && !name.endsWith("'")) ? SP2_C : SURF_R.C;
    if (SURF_R[el] !== undefined) return SURF_R[el];
    const v = VDW_R.find(([k]) => k === el) || VDW_R.find(([k]) => el && el[0] === k[0]);
    return v ? v[1] : 1.70;
  }
  // per atom its radius (A; 0: water and hydrogens, not in the surface), once per trace
  const RADII = new WeakMap();
  function radiiOf(T) {
    let out = RADII.get(T);
    if (out && out.length === T.n_atoms) return out;
    out = new Float32Array(T.n_atoms);
    const rn = (T.residues && T.residues.name) || [], nm = T.name || [], el = T.element || [], memo = new Map();
    let cur = -1, seen = new Set();                 // (one atom of a name per residue: one conformer, as the server's)
    for (let i = 0; i < T.n_atoms; i++) {
      const r = rn[T.res[i]] || '', e = String(el[i] || '').trim().toUpperCase();
      if (WATER.has(String(r).trim().toUpperCase()) || e === 'H' || e === 'D') continue;
      if (T.res[i] !== cur) { cur = T.res[i]; seen = new Set(); }
      if (seen.has(nm[i])) continue;
      seen.add(nm[i]);
      const key = e + '|' + nm[i] + '|' + r;
      let v = memo.get(key); if (v === undefined) memo.set(key, v = surfaceRadius(e, nm[i], r));
      out[i] = v;
    }
    RADII.set(T, out);
    return out;
  }
  // the Gaussian surface (rho = sum exp(-k ((d / R)^2 - 1)), k = 2, nothing past 2.2 R) of the atoms on the viewer's
  // grid (hd: shape z, y, x, its crop in the file's voxels; a shown voxel's centre as modelgeom zoneWeights puts it);
  // ap: A per file voxel. -> Float32Array (z, y, x)
  function occluderField(T, hd, ap, radii) {
    const sh = hd.shape, NZ = sh[0], NY = sh[1], NX = sh[2], cs = hd.crop_start || [0, 0, 0];
    const cz = hd.crop_size || [hd.crop || NZ, hd.crop || NY, hd.crop || NX];
    const f = [cz[2] / NX, cz[1] / NY, cz[0] / NZ], va = [f[0] * ap, f[1] * ap, f[2] * ap];
    const F = new Float32Array(NX * NY * NZ), X = T.xyz, R = radii || radiiOf(T), K = 2.0, EK = Math.exp(K), REACH = 2.2;
    const ex = new Float64Array(256), ey = new Float64Array(256), ez = new Float64Array(256);
    const dx2 = new Float64Array(256), dy2 = new Float64Array(256), dz2 = new Float64Array(256);
    for (let i = 0; i < T.n_atoms; i++) {
      const r = R[i]; if (!(r > 0)) continue;
      const px = (X[3 * i] + 0.5 - cs[2]) / f[0] - 0.5, py = (X[3 * i + 1] + 0.5 - cs[1]) / f[1] - 0.5, pz = (X[3 * i + 2] + 0.5 - cs[0]) / f[2] - 0.5;
      const L = REACH * r, L2 = L * L, q = K / (r * r);
      const x0 = Math.max(0, Math.ceil(px - L / va[0])), x1 = Math.min(NX - 1, Math.floor(px + L / va[0]));
      const y0 = Math.max(0, Math.ceil(py - L / va[1])), y1 = Math.min(NY - 1, Math.floor(py + L / va[1]));
      const z0 = Math.max(0, Math.ceil(pz - L / va[2])), z1 = Math.min(NZ - 1, Math.floor(pz + L / va[2]));
      if (x1 < x0 || y1 < y0 || z1 < z0 || x1 - x0 > 255 || y1 - y0 > 255 || z1 - z0 > 255) continue;
      for (let x = x0; x <= x1; x++) { const d = (x - px) * va[0]; dx2[x - x0] = d * d; ex[x - x0] = Math.exp(-q * d * d); }
      for (let y = y0; y <= y1; y++) { const d = (y - py) * va[1]; dy2[y - y0] = d * d; ey[y - y0] = Math.exp(-q * d * d); }
      for (let z = z0; z <= z1; z++) { const d = (z - pz) * va[2]; dz2[z - z0] = d * d; ez[z - z0] = EK * Math.exp(-q * d * d); }
      for (let z = z0; z <= z1; z++) {
        const a = dz2[z - z0], cz_ = ez[z - z0];
        for (let y = y0; y <= y1; y++) {
          const b = a + dy2[y - y0]; if (b > L2) continue;
          const czy = cz_ * ey[y - y0], row = (z * NY + y) * NX;
          for (let x = x0; x <= x1; x++) if (b + dx2[x - x0] <= L2) F[row + x] += czy * ex[x - x0];
        }
      }
    }
    return F;
  }

  function sceneLoad(scene) {
    const {opt, status, MH, fades, freshCanvas, indexTrace, detailTick, ifaceRes} = scene;
    // ---------------------------------------------------------------- the frame (volume) and the trace
    // the map tools' fields and regions (studiomaps.js) in: up to 60 s (a scene's apply and restyle wait, so an export
    // or cel.render has the colours)
    // (a draw is ready when the map tools' fields and segmentation and the other maps' meshes have come: an export or a
    // movie frame taken before held the first map alone)
    async function mapsReady() {
      const MP = window.CelerisStudioMaps;
      if (MP && MP.pending && scene.viewer) for (let k = 0; k < 600 && MP.pending(scene.viewer); k++) await sleep(100);
      for (let k = 0; k < 600 && [...scene.ovl.values()].some(e => e.pending); k++) await sleep(100);
    }
    // a map's display filter as one B (A^2): its sharpen plus its blur's Gaussian (sigma s: B = 8 pi^2 s^2)
    const bfacOf = fo => +(((fo && fo.sharpen) || 0) + 8 * Math.PI * Math.PI * (((fo && fo.blur) || 0) ** 2)).toFixed(2);
    // the colour key's items of the drawn map's colouring (studiomaps.js keyItems: by 'map-...', or its regions) in place
    function mapKey(fo) {
      const MP = window.CelerisStudioMaps; if (!MP || !scene.viewer) return;
      scene.legendItems = scene.legendItems.filter(it => !String(it.by || '').startsWith('map-') && !it.mapRegions).concat(MP.keyItems({viewer: scene.viewer, sp: scene.sp, fo}).map(it => (it.kind === 'swatches' ? Object.assign({mapRegions: true}, it) : it)));
    }
    // the drawn map's own settings over the scene's (viewspec MAP_OWN: size, dust, smooth, its colouring, mask, filter)
    function mapOpts(f, fo) {
      fo = fo || {};
      const own = (k, d) => fo[k] != null ? fo[k] : scene.sp[k] != null ? scene.sp[k] : d;
      const by = fo.color_by || (scene.sp.localres || scene.sp.style === 'localres' ? 'localres' : 'single');
      const color = by === 'localres' ? f.localres || '' : by === 'map' ? f.color_map || '' : '';
      return {size: own('size', 256), dust: own('dust', true), smooth: own('smooth', 'auto'), by, color,
              mask: fo.mask && f.mask ? f.mask : '', bfac: bfacOf(fo), lowpass: fo.lowpass || 0};
    }
    // a placement (studio.py resolve_placement): the viewer with its tomogram and placescene.js (studioplace.js), alone
    async function loadPlacement(r) {
      const f = r.frame;
      if (!scene.viewer || !scene.place) {
        freshCanvas();
        scene.viewer = V.create(scene.canvas, {bg: (scene.sp.colors && scene.sp.colors.bg) || '#ffffff'});
        scene.gizHook = null; scene.rovHook = null; scene.detHook = null; scene.hookOver();
        scene.place = window.CelerisStudioPlace.create(scene.viewer, scene.canvas, {url: opt.url, onStatus: status});
        scene.canvas.addEventListener('pointerdown', e => { placeDown = [e.clientX, e.clientY]; });
        scene.canvas.addEventListener('pointerup', e => {
          if (!placeDown || Math.hypot(e.clientX - placeDown[0], e.clientY - placeDown[1]) > 4 || !scene.place) return;
          const hit = scene.place.pick(e.clientX, e.clientY);
          if (opt.onPick) opt.onPick({placement: hit, event: e});
        });
      }
      const fresh = await scene.place.load(f, scene.sp.objects[f.object]);
      scene.frameUrl = 'placement:' + f.job + '|' + f.unit;
      return fresh;
    }
    let placeDown = null;
    // the drawn volume's payload address: a map with its own settings (load size, dust, smoothing, colouring, mask,
    // display filter), or the models' molecular surface; with dust hidden, judged at the level drawn (dustPart)
    function volumeUrl(r) { const b = volumeBase(r); return b + dustPart(r, b); }
    // A map's dust was hidden as at its clean level whatever level was drawn: drawn lower, the surface was cut where
    // that level's body ended (straight faces); drawn higher, the specks that come apart from the body stayed. Once the
    // map's payload at the clean level is known (baseInfo: its level, range and rms), a level drawn elsewhere asks for
    // the payload with dust judged at that level (gallery.volume_payload dust_level). A {sigma} level is the map file's
    // mean + k standard deviations and an {rms} level k x its rms about zero (ChimeraX's sdLevel and rmsLevel; the
    // header's sd and mean: sigmaRms, sigmaMean), which no payload of the map changes.
    const baseInfo = new Map();
    function drawnLevelOf(f, fo, B) {
      const L = fo && fo.level, dflt = f.contour != null ? f.contour : B.level;
      const v = L === 'default' || L == null ? dflt : levelValue(L, B.rms, B.mean);
      return v == null ? dflt : v;
    }
    function dustPart(r, base) {
      const f = r.frame, fo = f.kind === 'map' ? scene.sp.objects[f.object] : null, B = baseInfo.get(base);
      if (!fo || !B || !mapOpts(f, fo).dust) return '';
      const lv = drawnLevelOf(f, fo, B);
      if (!Number.isFinite(lv) || Math.abs(lv - B.level) <= 0.4 * (B.max - B.min) / 255) return '';   // (< half a byte step)
      return '&dust_level=' + Number(lv.toPrecision(6));
    }
    function sigmaRms() {
      const hd = scene.viewer.head;             // (the map file's standard deviation: the same in every payload of it;
      const sd = hd && (Array.isArray(hd.sd) ? hd.sd[0] : hd.sd);   //  a morph's frames: the first map's, the others scaled to it)
      return sd > 0 ? sd : 0;
    }
    function sigmaMean() {                      // (the map file's mean: the origin of a {sigma} level)
      const hd = scene.viewer.head, mu = hd && (Array.isArray(hd.mean) ? hd.mean[0] : hd.mean);
      return Number.isFinite(+mu) ? +mu : 0;
    }
    function volumeBase(r) {
      const f = r.frame, size = scene.sp.size || 256, mo = f.kind === 'map' ? mapOpts(f, scene.sp.objects[f.object]) : null;
      return f.kind === 'map'
        ? opt.url(`/api/project/volume?path=${encodeURIComponent(f.path)}&size=${mo.size}&dust=${mo.dust ? 1 : 0}&smooth=${mo.smooth === 'auto' ? -1 : mo.smooth ? 1 : 0}`
          + (mo.color ? '&color=' + encodeURIComponent(mo.color) : '') + (mo.mask ? '&mask=' + encodeURIComponent(mo.mask) : '')
          + (mo.bfac ? '&bfac=' + mo.bfac : '') + (mo.lowpass ? '&lowpass=' + mo.lowpass : ''))
        : opt.url(`/api/project/studio/volume?key=${encodeURIComponent(f.key)}&size=${f.size || Math.min(size, 256)}`);
    }
    async function load(r) {
      if (r.frame.kind === 'placement') return loadPlacement(r);
      if (scene.place) freshCanvas();                       // (a scene of models and maps after a placement: a new viewer)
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
      const mm = f.kind === 'map' && scene.sp.morph && (scene.sp.morph.maps || []).length >= 2 && scene.sp.morph.maps.includes(f.object)
        ? scene.sp.morph.maps.map(k => (r.objects[k] && r.objects[k].type === 'map' ? r.objects[k].path : null)) : null;
      const mo = mm ? mapOpts(f, scene.sp.objects[f.object]) : null;     // (the drawn map's load size and dust, as volumeUrl)
      const furl = mm && mm.every(Boolean) ? opt.url(`/api/project/compare?paths=${encodeURIComponent(mm.join('\n'))}&frames=1&size=${mo.size}&dust=${mo.dust ? 1 : 0}`) : '';
      let fresh = false;
      if (!scene.viewer || url !== scene.frameUrl || furl !== scene.framesOf) {
        if (!scene.viewer || !r.trace !== !scene.mv) {
          freshCanvas();
          scene.viewer = V.create(scene.canvas, {bg: (scene.sp.colors && scene.sp.colors.bg) || '#000000'});   // (the scene's background while it loads)
          scene.gizHook = null; scene.rovHook = null; scene.detHook = null; scene.hookOver();
          // (a model's programs compile on the driver's threads while the volume loads: modelview prewarm)
          try { if (r.trace && window.CelerisModelView.prewarm) window.CelerisModelView.prewarm(scene.viewer); } catch (e) { /* attach compiles them */ }
        }
        status('loading the volume…');
        if (furl) { try { await scene.viewer.loadFrames(furl); } catch (e) { status(`the morph's maps: ${e.message}`); await scene.viewer.load(url); } }
        else await scene.viewer.load(url);
        scene.frameUrl = url; scene.framesOf = furl; fresh = true;
        const base = volumeBase(r);
        scene.frameBase = f.kind === 'map' ? base : '';
        if (f.kind === 'map' && !furl && url === base && scene.viewer.head) {      // (each plain load: the map file may be new)
          const hd = scene.viewer.head;
          baseInfo.set(base, {level: hd.level, min: hd.min, max: hd.max, rms: hd.sd || 0, mean: sigmaMean()});
          const u2 = volumeUrl(r);                     // (dust judged at the level drawn, when it is not the clean one)
          if (u2 !== url) { await scene.viewer.load(u2); scene.frameUrl = u2; }
        }
      }
      if (r.trace && (!scene.mv || tkey !== scene.traceKey)) {
        if (r.trace.residues && r.trace.residues.b && !r.trace.residues.b.some(x => x != null)) delete r.trace.residues.b;
        // (the scene's cartoon given at the start: the ribbon made once, not again by style's setCartoon)
        const cart = scene.cartoonArgs && r.spec && !r.spec.morph ? scene.cartoonArgs(r.trace, r.spec, true) : null;   // (a morph moves the atoms first: its own cartoon after)
        if (!scene.mv) scene.mv = window.CelerisModelView.attach(scene.viewer, scene.canvas, r.trace, {cartoon: cart,
          onPick: (res, e) => opt.onPick && opt.onPick({residue: res, atom: scene.mv.atomAt(e.clientX, e.clientY), event: e}),
          // a double-click: the page's (the Studio selects the residue's chain); a middle click centres (and the page's
          // onCentred: a focus fog follows it)
          onCentre: (res, e) => {
            if (e && e.type === 'dblclick' && opt.onDouble) return opt.onDouble(res, e);
            if (scene.det && opt.onMiddle && opt.onMiddle(res, e)) return null;
            scene.mv.centre(res);
            if (opt.onCentred && res != null && res >= 0) opt.onCentred(res);
            return null;
          }});
        else scene.mv.setTrace(r.trace, cart);
        scene.traceKey = tkey; fresh = true;
        if (scene.det) { scene.det = null; scene.detRes = null; scene.detPairs = []; scene.detCentre = -1; scene.detSeq++; if (scene.detHook) { scene.detHook(); scene.detHook = null; } }   // (new atoms: the roving detail ends)
      } else if (r.trace && scene.mv) {                  // the same atoms: per-residue values may be new (an alignment's conservation)
        const R0 = scene.mv.trace.residues, R1 = r.trace.residues;
        for (const x of ['cons', 'charge', 'hydro', 'q', 'cc']) { if (R1[x]) R0[x] = R1[x]; else delete R0[x]; }
        // ... and their places (a model object's transform: align, move #N / turn #N, fitmap) - before, a transform
        // changed the server's trace only, and the atoms stayed where they were drawn
        const X0 = scene.mv.trace.xyz, X1 = r.trace.xyz, n = scene.mv.trace.n_atoms;
        if (X1 && X1.length === 3 * n) {
          let same = true; for (let i = 0; i < X1.length; i++) if (Math.abs(X0[i] - X1[i]) > 1e-3) { same = false; break; }
          if (!same) {
            if (scene.mv.rigidMove) scene.mv.rigidMove(null);
            scene.mv.moveAtoms(Int32Array.from({length: n}, (_, i) => i), X1, {ribbon: true});
            scene.mv.trace.xyzRev = (scene.mv.trace.xyzRev || 0) + 1;      // (annotations and glycan symbols key on it)
            occluderSoon();
            const H = MH(); if (H && H.rebase) H.rebase(scene.mv.trace, X1);    // (a morph starts from the places drawn now)
          }
        }
      }
      if (scene.mv) statesPlaced.set(scene.mv.trace, shownStates(r));   // (the server's trace: each object at the state it was asked for)
      if (!r.trace && scene.mv) {                          // the models gone, the volume the same: the model view goes too
        try { scene.mv.dispose(); } catch (e) { /* gone */ }
        scene.mv = null; scene.traceKey = ''; scene.resIdx = null;
        scene.viewer.redraw();
      }
      if (scene.mv) indexTrace(scene.mv.trace);
      if (r.frame && r.frame.empty) occluderSoon(0, fresh);     // (a task of its own, after this one's drawing; made again only when what it shows changed)
      return fresh;
    }

    // ---------------------------------------------------------------- morphs and fades (web/studiomorph.js, studiomovie.js)
    // ---------------------------------------------------------------- states (multi-model files: web/studiostates.js)
    // rs.states {object: [per state its atoms' places, flat, the trace's units]} (studio.py resolve); the spec's state of
    // each object put on its atoms before the morph, labels and analyses (statePlace), the server asked again only for
    // all states overlaid, a surface or an interface of it (keyOfServer)
    const statesPlaced = new WeakMap();              // trace -> {object: the state its atoms are at}
    const shownStates = r => { const o = {}; (r.objects || []).forEach((e, k) => { if (e.states && e.states.shown !== 'all') o[k] = e.states.shown; }); return o; };
    const stateCount = k => (scene.rs && scene.rs.objects && scene.rs.objects[k] && scene.rs.objects[k].states ? scene.rs.objects[k].states.n : 1);
    function stateWanted(k) {
      const o = scene.sp && scene.sp.objects[k], n = stateCount(k), v = o && o.state;
      return Number.isInteger(v) && v >= 1 ? Math.min(v, n) : 1;
    }
    const stateXyz = (k, s) => { const L = scene.rs && scene.rs.states && scene.rs.states[k]; return L && L[s - 1] ? L[s - 1] : null; };
    function statePlace(T) {
      if (!scene.rs || !scene.rs.states || !scene.mv) return false;
      let at = statesPlaced.get(T); if (!at) statesPlaced.set(T, at = {});
      let moved = false;
      for (const key of Object.keys(scene.rs.states)) {
        const k = +key, g = (scene.rs.ranges || [])[k], s = stateWanted(k), X = stateXyz(k, s);
        if (!g || !X || at[k] === s || X.length !== 3 * g.n_atoms) continue;
        if (scene.mv.rigidMove) scene.mv.rigidMove(null);
        scene.mv.moveAtoms(Int32Array.from({length: g.n_atoms}, (_, i) => g.atom0 + i), Float32Array.from(X), {ribbon: true});
        const H = MH(); if (H && H.rebase) H.rebase(T, X, g.atom0);
        at[k] = s; moved = true;
      }
      if (moved) { T.xyzRev = (T.xyzRev || 0) + 1; occluderSoon(); if (scene.det) { scene.detAt = null; scene.detKey = ''; setTimeout(() => detailTick(false), 0); } }   // (the roving detail of the state shown: throttled as a moving centre is - 4 a second while states play)
      return moved;
    }
    // a state shown now without a change of the spec (the panel's slider while it is dragged; a live state play draws
    // through stateShow): its atoms moved, the look made again only when something follows the atoms
    function stateShow(k, s) {
      if (!scene.sp || !scene.sp.objects[k] || !scene.mv) return false;
      scene.sp.objects[k].state = s;
      const follows = !!((scene.sp.labels || []).length || (scene.sp.distances || []).length || (scene.sp.annotations || []).length || scene.sp.interface || fades.size || scene.sp.morph || (scene.sp.analysis || []).length || scene.det);
      if (follows) scene.style(scene.rs, false); else statePlace(scene.mv.trace);
      scene.viewer.redraw();
      return true;
    }
    function morphPlace(T, warn) {
      const H = MH(); if (!H || !scene.mv) return null;
      if (H.states) H.states(stateXyz);
      try { return H.place(scene.mv, T, scene.rs.ranges || [], scene.sp.morph || null); }
      catch (e) { warn.add(`morph: ${e.message}`); return null; }
      finally { occluderSoon(); }                   // (the morph's places: the occluder follows them)
    }
    const fadeOf = (T, r) => (fades.size && fades.has(T.residues.obj[r]) ? fades.get(T.residues.obj[r]) : 1);
    function morphDisplay(rep, T) {
      const H = MH(); if (scene.morphNow && H) rep = H.display(rep, scene.morphNow, T);
      if (fades.size) for (let r = 0; r < rep.atoms.length; r++) if (fadeOf(T, r) < 0.02) { rep.atoms[r] = 4; rep.cart[r] = 0; }
      // (what is drawn, for framing: a hidden target residue or a faded one is not - a morph's second model lies
      // elsewhere until the morph moves it)
      if (seen) for (let r = 0; r < rep.atoms.length && r < seen.length; r++) if (rep.atoms[r] === 4 && !rep.cart[r] && (!surfaceOf || !surfaceOf[r])) seen[r] = 0;
      return rep;
    }
    // the fading residues' colours toward the background: the residues' (carbons and the cartoon) and every other atom's
    // own (its element's, or the scene's atom colour) - lastAtomCols then holds them
    function morphColours(cols, T) {
      const H = MH(), bg = G.hex(scene.viewer.colors.bg || '#000000');
      let out = scene.morphNow && H ? H.colours(cols, scene.morphNow, bg) : cols;
      const alphaOf = r => (scene.morphNow && (scene.morphNow.mine.has(r) || scene.morphNow.ext.has(r)) ? scene.morphNow.alpha[r] : 1) * fadeOf(T, r);
      if (fades.size) {
        out = Uint8Array.from(out);
        for (let r = 0; r < out.length / 3; r++) { const a = fadeOf(T, r); if (a < 0.999) for (let c = 0; c < 3; c++) out[3 * r + c] = Math.round(a * out[3 * r + c] + (1 - a) * bg[c]); }
      }
      let A = null;
      for (let i = 0; i < T.n_atoms; i++) {
        const r = T.res[i], a = alphaOf(r); if (a >= 0.999) continue;
        if (!A) A = scene.lastAtomCols && scene.lastAtomCols.length === 4 * T.n_atoms ? Uint8Array.from(scene.lastAtomCols) : new Uint8Array(4 * T.n_atoms);
        const el = String((T.element && T.element[i]) || 'C').trim().toUpperCase(), own = scene.lastAtomCols && scene.lastAtomCols[4 * i + 3];
        if (!own && (el === 'C' || !G.ELEM[el])) { for (let c = 0; c < 3; c++) A[4 * i + c] = out[3 * r + c]; A[4 * i + 3] = 255; continue; }
        const base = own ? [scene.lastAtomCols[4 * i], scene.lastAtomCols[4 * i + 1], scene.lastAtomCols[4 * i + 2]] : G.hex(G.ELEM[el]);
        for (let c = 0; c < 3; c++) A[4 * i + c] = Math.round(a * base[c] + (1 - a) * bg[c]);
        A[4 * i + 3] = 255;
      }
      if (A) scene.lastAtomCols = A;
      return out;
    }
    // the morph's maps crossfaded with its position (frames loaded together: load)
    function morphFrame(r) {
      const m = scene.sp && scene.sp.morph, F = scene.viewer && scene.viewer.frames;
      if (!m || !F || !scene.framesOf || !(m.maps || []).length) return;
      const x = Math.max(0, Math.min(1, +m.position || 0)) * (F.n - 1), a = Math.min(F.n - 1, Math.floor(x));
      scene.viewer.setFrame(a, Math.min(F.n - 1, a + 1), x - a);
    }
    // the morph at position s (0..1) now: the atoms put there (and the maps); the whole look made again only when
    // something follows the atoms (fading residues, labels, distances, annotations, an interface)
    async function morphAt(s) {
      if (!scene.sp || !scene.sp.morph || !scene.rs) return null;
      scene.sp.morph.position = Math.max(0, Math.min(1, +s || 0));
      const T = scene.mv && scene.mv.trace, H = MH();
      const follows = !!((scene.sp.labels || []).length || (scene.sp.distances || []).length || (scene.sp.annotations || []).length || scene.sp.interface || fades.size);
      if (!T || !H) { morphFrame(scene.rs); return null; }
      const warn = new Set();
      const st = morphPlace(T, warn), was = scene.morphNow;
      scene.morphNow = st;
      if (follows || (st && H.fading(st)) || (was && H.fading(was)) || !st !== !was) scene.style(scene.rs, false);
      else morphFrame(scene.rs);
      scene.viewer.redraw();
      return st;
    }
    function fade(k, alpha) {
      if (alpha == null || alpha >= 1) fades.delete(k); else fades.set(k, Math.max(0, +alpha));
      if (scene.rs) scene.style(scene.rs, false);
      if (scene.viewer) scene.viewer.redraw();
    }

    // the drawn models framed as they are turned (hidden objects and waters left out): the view centred on their extent
    // across the screen and as close as it can be with every atom inside (in perspective: the near ones count more), 8 %
    // margins (refined on the projected box); no model drawn: the volume as the map viewer frames it
    let lastRep = null, seen = null, surfaceOf = null, surfLook = null;
    // (a molecular surface reaches past the atoms' centres: more margin)
    const margin = () => scene.sp && scene.sp.objects.some(o => o.type === 'model' && o.visible && o.style === 'surface') ? 0.84 : 0.92;
    function frameView(m = margin()) {              // m: the share of the half height / width the atoms may take
      scene.viewer.setCenter([0, 0, 0], 0.03); scene.viewer.setPan(0, 0);
      let P = [];
      if (scene.place) {                                   // a placement: the drawn copies' centres and the membranes in the slab
        P = scene.place.points(20000);
        if (!P.length) return false;
        m = Math.min(m, 0.86);
      } else {
      if (!scene.mv) return false;
      const T = scene.mv.trace, hd = scene.viewer.head, {s, o} = G.voxToBox(hd), X = T.xyz, kinds = G.kinds(T);
      // (an interface labelled: its residues are the picture, with the labels' margin about them)
      const ir = scene.ifLab && scene.sp && scene.sp.interface ? ifaceRes(T) : null;
      if (ir) m = Math.min(m, 0.72);
      const on = ir ? i => ir.inIf[T.res[i]] === 1 : i => (!seen || seen[T.res[i]]) && kinds[T.res[i]] !== G.WATER;      // (waters are not drawn)
      const step = Math.max(1, Math.floor(T.n_atoms / 20000));
      for (let i = 0; i < T.n_atoms; i += step) if (on(i)) P.push([0, 1, 2].map(a => X[3 * i + a] * s[a] + o[a]));
      if (scene.annRes && window.CelerisStudioAnnot) {          // (the annotations' shapes and values are framed too)
        const ap = T.apix || 1, oa = T.origin || [0, 0, 0];
        for (const p of window.CelerisStudioAnnot.extent(scene.annRes)) P.push([0, 1, 2].map(a => (p[a] - oa[a]) / ap * s[a] + o[a]));
      }
      if (!ir && scene.sp && scene.rs && scene.rs.objects) {                // (a unit cell shown: its corners framed too - studiosym.js)
        const ap = T.apix || 1, oa = T.origin || [0, 0, 0];
        scene.sp.objects.forEach((ob, k) => { const c = ob.type === 'model' && ob.cell && ob.visible !== false && scene.rs.objects[k] && scene.rs.objects[k].crystal && scene.rs.objects[k].crystal.corners;
          if (c) for (const p of c) P.push([0, 1, 2].map(a => (p[a] - oa[a]) / ap * s[a] + o[a])); });
      }
      if (!P.length) return false;
      }
      const cam = scene.viewer.camera(), r = cam.rot, view = p => [0, 3, 6].map(k => r[k] * p[0] + r[k + 1] * p[1] + r[k + 2] * p[2]);
      const V_ = P.map(view), q = (arr, f) => { const v = arr.slice().sort((x, y) => x - y); return v[Math.min(v.length - 1, Math.max(0, Math.round(f * (v.length - 1))))]; };
      const mid = [0, 1, 2].map(k => 0.5 * (q(V_.map(v => v[k]), 0) + q(V_.map(v => v[k]), 1)));
      const c = [0, 1, 2].map(k => r[k] * mid[0] + r[3 + k] * mid[1] + r[6 + k] * mid[2]);    // (the view's centre in box units)
      const W = scene.canvas.clientWidth || 1, H = scene.canvas.clientHeight || 1, asp = W / H;
      // (a placement: the lens as drawn - a long lens keeps the framing at the centre's depth, eye = dist x focal / 1.8 -
      // a tilted slab spans much depth, and 1.8 put it low in the frame; models keep the framing of before)
      const LN = scene.place && scene.viewer.lens && scene.viewer.lens.focal ? scene.viewer.lens : null, FL = LN ? LN.focal : 1.8, KL = LN ? LN.k : 1;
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
      scene.viewer.setCenter(ctr, 0.03);
      scene.viewer.setDist(dist);
      return true;
    }

    // ---------------------------------------------------------------- objects the page places itself
    // a model object whose trace is in its file's frame (not `moved`): a new transform puts its atoms and cartoon where
    // the transform takes its trace (r.tlist, A) - from where they are drawn now (a live move by the mouse included) by
    // one rigid move (modelview rigidMove: no ribbon made again), or every atom put in place when what is drawn is not
    // a rigid copy of the trace (a morph shown); no server answer. r.placed: the transform (JSON) each object has
    const ID3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    // the rigid move (R, t) taking points P (3 of them, not on a line) onto Q: frames of the two triangles
    function rigidOf(P, Q) {
      const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const unit = a => { const l = Math.hypot(a[0], a[1], a[2]); return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : null; };
      const frame = X => { const e1 = unit(sub(X[1], X[0])), u = sub(X[2], X[0]); if (!e1) return null;
        const e2 = unit(sub(u, e1.map(v => v * dot(u, e1)))); if (!e2) return null; return [e1, e2, cross(e1, e2)]; };
      const F = frame(P), G2 = frame(Q); if (!F || !G2) return null;
      const R = [0, 1, 2].map(i => [0, 1, 2].map(j => G2[0][i] * F[0][j] + G2[1][i] * F[1][j] + G2[2][i] * F[2][j]));
      const t = [0, 1, 2].map(i => Q[0][i] - (R[i][0] * P[0][0] + R[i][1] * P[0][1] + R[i][2] * P[0][2]));
      return {R, t};
    }
    // three atoms of the object far apart and off one line (a, the farthest from a, the farthest from that line)
    function spread(X, n) {
      const step = Math.max(1, Math.floor(n / 4000)), at = i => [X[3 * i], X[3 * i + 1], X[3 * i + 2]];
      const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
      let a = 0, b = 0, c = 0, best = -1;
      for (let i = 0; i < n; i += step) { const v = d2(at(i), at(0)); if (v > best) { best = v; b = i; } }
      best = -1; for (let i = 0; i < n; i += step) { const v = d2(at(i), at(b)); if (v > best) { best = v; a = i; } }
      const A = at(a), B = at(b), L = d2(A, B) || 1;
      best = -1;
      for (let i = 0; i < n; i += step) {
        const p = at(i), u = [(B[0] - A[0]), (B[1] - A[1]), (B[2] - A[2])], w = [p[0] - A[0], p[1] - A[1], p[2] - A[2]];
        const s_ = (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / L, v = d2(p, [A[0] + s_ * u[0], A[1] + s_ * u[1], A[2] + s_ * u[2]]);
        if (v > best) { best = v; c = i; }
      }
      return [a, b, c];
    }
    function placeOwn(spec) {
      const r = scene.rs, mv = scene.mv;
      if (!r || !r.traces || !r.placed || !r.tlist || !mv || !r.ranges) return false;
      let moved = false;
      const T = mv.trace, X = T.xyz, ap = r.frame.apix, og = r.frame.origin;
      if (!X || !X.subarray) return false;            // (joinTraces' Float32Array)
      (spec.objects || []).forEach((o, k) => {
        const info = r.traces[k], g = r.ranges[k], src = r.tlist[k];
        if (!info || info.moved || !g || !src || !(k in r.placed) || src.n_atoms !== g.n_atoms || !g.n_atoms) return;
        const now = JSON.stringify(o.transform || null);
        if (now === r.placed[k]) return;
        // where the transform puts the trace, in the frame's voxels
        const M = matOf(o.transform), R0 = M ? M.R : ID3, t0 = M ? M.t : [0, 0, 0], S = src.xyz, n = g.n_atoms;
        const Xt = new Float32Array(3 * n);
        for (let j = 0; j < n; j++) {
          const x = S[3 * j], y = S[3 * j + 1], z = S[3 * j + 2];
          for (let i = 0; i < 3; i++) Xt[3 * j + i] = (R0[i][0] * x + R0[i][1] * y + R0[i][2] * z + t0[i] - og[i]) / ap;
        }
        const cur = X.subarray(3 * g.atom0, 3 * (g.atom0 + n)), ix = spread(Xt, n);
        const pt = (A, j) => [A[3 * j], A[3 * j + 1], A[3 * j + 2]];
        const fit = rigidOf(ix.map(j => pt(cur, j)), ix.map(j => pt(Xt, j)));
        // (the fit checked on every atom: what is drawn is a rigid copy of the trace - a few ms for a ribosome)
        let ok = !!fit && !!mv.rigidMove;
        if (ok) {
          for (let j = 0; j < n && ok; j++) {
            const p = pt(cur, j);
            for (let i = 0; i < 3; i++) if (Math.abs(fit.R[i][0] * p[0] + fit.R[i][1] * p[1] + fit.R[i][2] * p[2] + fit.t[i] - Xt[3 * j + i]) > 0.05) { ok = false; break; }
          }
        }
        let still = true;                              // (drawn there already: a move by the mouse ended where the transform is)
        for (let j = 0; j < n && still; j++) for (let i = 0; i < 3; i++) if (Math.abs(cur[3 * j + i] - Xt[3 * j + i]) > 1e-3) { still = false; break; }
        if (still) { /* nothing to draw */ }
        else if (ok) {
          const sel = new Uint8Array(T.residues.key.length); sel.fill(1, g.res0, g.res0 + g.n_res);
          mv.rigidMove(null); mv.rigidMove(sel, fit.R, fit.t); mv.rigidMove(null);
          X.set(Xt, 3 * g.atom0);                      // (the atoms exactly where the transform puts them)
        } else {
          if (mv.rigidMove) mv.rigidMove(null);
          mv.moveAtoms(Int32Array.from({length: n}, (_, j) => g.atom0 + j), Xt, {ribbon: true});
        }
        const H = MH(); if (H && H.rebase) H.rebase(T, Xt, g.atom0);    // (a morph starts from the places drawn now)
        r.placed[k] = now; moved = true;
      });
      if (moved) T.xyzRev = (T.xyzRev || 0) + 1;      // (annotations and glycan symbols key on it)
      occluderSoon();                                  // (an object moved, hidden or shown)
      return moved;
    }

    // an empty frame's volume filled with the surface of the atoms of the objects shown (its occlusion and shadows),
    // the level put back on it; made again when the atoms move or an object is hidden or shown (occluderSoon after
    // each change of the page: nothing done when neither changed)
    let occTimer = 0, occKey = null;
    function occluder(force = false) {
      const r = scene.rs, v = scene.viewer, mv = scene.mv;
      if (!r || !r.frame || !r.frame.empty || !v || !v.head || !v.head.empty || !mv || !v.setData) return false;
      const T = mv.trace, objs = (scene.sp && scene.sp.objects) || [];
      const hid = objs.map((o, k) => (o && o.visible === false && (r.ranges || [])[k] ? k : -1)).filter(k => k >= 0);
      // (the coordinates' sample: a move, a state or a morph's places, whoever made them)
      const X = T.xyz, step = Math.max(1, Math.floor(T.n_atoms / 16384));
      let sig = 0; for (let j = 0; j < T.n_atoms; j += step) sig += X[3 * j] + 3 * X[3 * j + 1] + 7 * X[3 * j + 2] + j * 1e-3 * X[3 * j];
      const key = [v.head, T, sig, hid.join(',')];
      if (!force && occKey && key.every((x, i) => x === occKey[i])) return false;
      occKey = key;
      let radii = radiiOf(T);
      if (hid.length) {
        radii = Float32Array.from(radii);
        for (const k of hid) { const g = r.ranges[k]; radii.fill(0, g.atom0, Math.min(T.n_atoms, g.atom0 + g.n_atoms)); }
      }
      const F = occluderField(T, v.head, v.head.apix_file || r.frame.apix, radii);
      const lv = r.frame.contour || 1;
      let mx = 0; for (let j = 0; j < F.length; j++) if (F[j] > mx) mx = F[j];
      const hi = Math.max(mx, 2 * lv), u8 = new Uint8Array(F.length), k = 255 / hi;
      for (let j = 0; j < F.length; j++) u8[j] = Math.min(255, Math.round(F[j] * k));
      if (!v.setData(u8, {min: 0, max: hi})) return false;
      v.setLevel(lv);
      return true;
    }
    // (one pending at a time: a later ask does not put it off - a movie's frames would - only forces it)
    let occForce = false;
    const occluderSoon = (ms = 150, force = false) => {
      occForce = occForce || force;
      if (occTimer) return;
      occTimer = setTimeout(() => { const f = occForce; occForce = false; occTimer = 0; occluder(f); }, ms);
    };
    // (a picture about to be taken: a pending occluder made now)
    const occluderNow = () => { if (occTimer) { const f = occForce; occForce = false; clearTimeout(occTimer); occTimer = 0; occluder(f); } };

    Object.assign(scene, {mapsReady, bfacOf, mapKey, mapOpts, volumeUrl, sigmaRms, sigmaMean, load, stateCount, stateXyz, placeOwn, occluder, occluderSoon, occluderNow,
      fetchTraces: r => fetchTraces(r, opt.url),
      statePlace, stateShow, morphPlace, morphDisplay, morphColours, morphFrame, morphAt, fade, margin, frameView});
    Object.defineProperties(scene, {
      lastRep: {get: () => lastRep, set: v_ => { lastRep = v_; }}, seen: {get: () => seen, set: v_ => { seen = v_; }},
      surfaceOf: {get: () => surfaceOf, set: v_ => { surfaceOf = v_; }},
      surfLook: {get: () => surfLook, set: v_ => { surfLook = v_; }},
    });
  }
  Object.assign(SSP, {sceneLoad, unpackTrace, joinTraces, surfaceRadius, occluderField});      // (all but sceneLoad: tests/test_studio_traces.py)
})();
