// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's map tools (studio_maps.py on the server; docs/studio.md "Maps"):
//   colourings  a map's surface coloured by the distance from a centre (radial), from an axis (cylindrical), the
//               height along an axis, the models' Coulombic potential (electrostatic), or the colour of the nearest
//               atom of some models within a reach (zone) - ChimeraX's palettes, a range and a colour key each;
//   filter      the sharpen (B) and blur (Gaussian) sliders, live: the shown grid filtered again on the server
//               (studio_maps.preview, ~0.2 - 0.4 s at 256^3) while a slider is dragged, the map's payload when let go;
//   new maps    subtract (scaled), add, maximum, minimum of two maps, a copy within a zone of atoms (studio/maps/);
//   segments    a watershed segmentation of the drawn map into regions (studio_maps.segment), coloured; regions
//               selected (a click on the surface or the list), hidden and shown, exported as a mask (studio/masks/).
// Every control runs its command (volume #N color radial ..., volume subtract #2 #3, segment #2 regions 12, ...).
// Pure parts (fields on the shown grid, ranges, region colours, the commands' parsing) run in node
// (tests/test_studio_mapcolor.py). studioscene.js calls apply() at each restyle (after the level is set) and keyItems()
// for the colour key; studio.js mounts the panel rows (colourRows, filterRows, toolRows) and the page's handles.
//   CelerisStudioMaps.field(kind, hd, o) -> {data, shape, lo, hi}; .surfaceRange(kind, field, hd, data, iso8);
//   .regionColour(k) -> '#rrggbb'; .register(CelerisStudioCmd, CelerisStudioSuggest); .mount(page)
(function (root) {
  'use strict';
  const NODE = typeof module !== 'undefined' && !!module.exports;
  const GEOM = ['radial', 'cylindrical', 'height'];
  const FIELDS = GEOM.concat(['electrostatic']);
  const OWNS = new Set(FIELDS);
  const FIELD_CLIP = 30;                         // kT/e: the 8-bit potential's ends (studio_maps.FIELD_CLIP)
  const FIELD_MAX = 128;                         // a geometric field's grid across the box at most (it is smooth)
  const DEFAULT_PAL = {radial: 'rainbow', cylindrical: 'rainbow', height: 'rainbow', electrostatic: 'redwhiteblue'};
  const TITLES = {radial: 'Distance from the centre', cylindrical: 'Distance from the axis', height: 'Height along the axis',
    electrostatic: 'Coulombic potential', localres: 'Local resolution', map: 'Map values'};
  const UNITS = {radial: 'Å', cylindrical: 'Å', height: 'Å', electrostatic: 'kT/e', localres: 'Å', map: ''};
  const PALS = ['rainbow', 'redwhiteblue', 'cyanmaroon', 'viridis', 'magma', 'turbo', 'rdylbu', 'greys'];
  const PAL_NAMES = {rainbow: 'rainbow', redwhiteblue: 'red-white-blue', cyanmaroon: 'cyan-maroon', viridis: 'viridis', magma: 'magma',
    turbo: 'turbo', rdylbu: 'red-yellow-blue', greys: 'greys'};
  const ARITH = ['subtract', 'add', 'maximum', 'minimum', 'multiply'];
  const AXES = {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1]};
  const VOL = () => (NODE ? null : root.CelerisVolume);

  // ------------------------------------------------------------------ the shown grid in A
  // a grid of m voxels across axis a (z, y, x) of the shown box: voxel k's centre in A along x, y, z = 2 - a
  function axisA(hd, a, m) {
    const cs = (hd.crop_start || [0, 0, 0])[a], cz = (hd.crop_size || [hd.crop, hd.crop, hd.crop])[a], ap = hd.apix_file || hd.apix || 1;
    const org = (hd.origin || [0, 0, 0])[2 - a], out = new Float64Array(m);
    for (let k = 0; k < m; k++) out[k] = org + ap * (cs + (k + 0.5) * cz / m - 0.5);
    return out;
  }
  const unit = v => { const n = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / n, v[1] / n, v[2] / n]; };
  // a geometric field's value at a point (A): distance from c, from the axis through c, or along it
  function valueAt(kind, p, c, ax) {
    const d0 = p[0] - c[0], d1 = p[1] - c[1], d2 = p[2] - c[2];
    if (kind === 'radial') return Math.hypot(d0, d1, d2);
    const h = d0 * ax[0] + d1 * ax[1] + d2 * ax[2];
    if (kind === 'height') return h;
    return Math.hypot(d0 - h * ax[0], d1 - h * ax[1], d2 - h * ax[2]);
  }
  // the field on a grid of at most FIELD_MAX across the shown box (it spans the box: the shaders sample it there),
  // 0 .. 255 over its own [lo, hi]. o: {center [x, y, z] A, axis [x, y, z]}
  function field(kind, hd, o) {
    if (!GEOM.includes(kind)) throw new Error(`no geometric colouring ${kind}`);
    const sh = hd.shape, k = Math.min(1, FIELD_MAX / Math.max(...sh)), m = sh.map(n => Math.max(2, Math.round(n * k)));
    const Az = axisA(hd, 0, m[0]), Ay = axisA(hd, 1, m[1]), Ax = axisA(hd, 2, m[2]), c = o.center, ax = unit(o.axis || [0, 0, 1]);
    const F = new Float32Array(m[0] * m[1] * m[2]); let lo = Infinity, hi = -Infinity, i = 0;
    for (let z = 0; z < m[0]; z++) for (let y = 0; y < m[1]; y++) for (let x = 0; x < m[2]; x++, i++) {
      const v = valueAt(kind, [Ax[x], Ay[y], Az[z]], c, ax); F[i] = v; if (v < lo) lo = v; if (v > hi) hi = v;
    }
    if (!(hi > lo)) hi = lo + 1;
    const data = new Uint8Array(F.length), s = 255 / (hi - lo);
    for (let j = 0; j < F.length; j++) data[j] = Math.round((F[j] - lo) * s);
    return {data, shape: m, lo, hi};
  }
  // the colours' automatic range: the field's values over the drawn surface (shown voxels at or above the level with a
  // 6-neighbour below it; every second voxel each way), as ChimeraX ranges a surface colouring over its vertices
  function surfaceRange(kind, o, hd, data, iso8) {
    const sh = hd.shape, [Z, Y, X] = sh, Az = axisA(hd, 0, Z), Ay = axisA(hd, 1, Y), Ax = axisA(hd, 2, X), c = o.center, ax = unit(o.axis || [0, 0, 1]);
    let lo = Infinity, hi = -Infinity, n = 0;
    for (let z = 1; z < Z - 1; z += 2) for (let y = 1; y < Y - 1; y += 2) {
      const row = (z * Y + y) * X;
      for (let x = 1; x < X - 1; x += 2) {
        const i = row + x; if (data[i] < iso8) continue;
        if (data[i - 1] >= iso8 && data[i + 1] >= iso8 && data[i - X] >= iso8 && data[i + X] >= iso8 && data[i - X * Y] >= iso8 && data[i + X * Y] >= iso8) continue;
        const v = valueAt(kind, [Ax[x], Ay[y], Az[z]], c, ax); if (v < lo) lo = v; if (v > hi) hi = v; n++;
      }
    }
    return n ? [lo, hi] : null;
  }
  // the potential (studio_maps.potential_field: int16, 0.01 kT/e) as the colour volume: 0 .. 255 over +-FIELD_CLIP
  function potentialBytes(vals) {
    const out = new Uint8Array(vals.length), s = 255 / (2 * FIELD_CLIP);
    for (let i = 0; i < vals.length; i++) out[i] = Math.max(0, Math.min(255, Math.round((vals[i] * 0.01 + FIELD_CLIP) * s)));
    return out;
  }

  // ------------------------------------------------------------------ regions (segmentation)
  // region k's colour: volume.js regionHue (8-bit value ((k - 1) mod 254) + 1; golden-angle hues, two lightnesses)
  function regionCode(k) { return k > 0 ? ((k - 1) % 254) + 1 : 0; }
  function regionColour(k) {
    const c = regionCode(k); if (!c) return '#bfbfbf';
    const h = (c * 0.618034) % 1, v = c % 2 < 1 ? 0.93 : 0.78, f = t => { const p = Math.abs(((h + t) % 1) * 6 - 3); return Math.max(0, Math.min(1, p - 1)); };
    const rgb = [f(1), f(2 / 3), f(1 / 3)].map(p => v * (1 + (p - 1) * 0.58));
    return '#' + rgb.map(x => Math.round(255 * Math.max(0, Math.min(1, x))).toString(16).padStart(2, '0')).join('');
  }
  const SELECTED = 255;                          // (the 8-bit value of a selected region: volume.js regionHue draws it green)
  // the labels the colours are drawn from: each region grown by two voxels into the unlabelled ones about it (the drawn
  // surface lies between a labelled voxel and an unlabelled one; nearest sampling read the unlabelled one's grey there:
  // speckles along every region's edge). shape: z, y, x
  function grownLabels(labels, shape) {
    const [Z, Y, X] = shape, a = labels.constructor === Uint32Array ? new Uint32Array(labels) : new Uint16Array(labels);
    for (let pass = 0; pass < 2; pass++) {
      const src = a.slice();
      for (let z = 0; z < Z; z++) for (let y = 0; y < Y; y++) {
        const row = (z * Y + y) * X;
        for (let x = 0; x < X; x++) {
          const i = row + x; if (src[i]) continue;
          const k = (x > 0 && src[i - 1]) || (x < X - 1 && src[i + 1]) || (y > 0 && src[i - X]) || (y < Y - 1 && src[i + X])
            || (z > 0 && src[i - X * Y]) || (z < Z - 1 && src[i + X * Y]) || 0;
          if (k) a[i] = k;
        }
      }
    }
    return a;
  }
  function regionBytes(labels, selected) {
    const out = new Uint8Array(labels.length), sel = selected && selected.size ? selected : null;
    for (let i = 0; i < labels.length; i++) { const k = labels[i]; out[i] = k && sel && sel.has(k) ? SELECTED : regionCode(k); }
    return out;
  }
  function hiddenMask(labels, hidden) {
    if (!hidden || !hidden.size) return null;
    const out = new Uint8Array(labels.length);
    for (let i = 0; i < labels.length; i++) out[i] = hidden.has(labels[i]) ? 0 : 1;
    return out;
  }
  const list = v => String(v).split(',').map(x => x.trim()).filter(Boolean).map(Number);

  // ------------------------------------------------------------------ the scene (studioscene.js apply / keyItems)
  // per viewer: the field drawn now ({sig, kind, lo, hi, range}), pending fetches, the segmentation ({sig, labels,
  // regions, selected}), the colour key's items
  const states = new WeakMap();
  const stateOf = v => { let s = states.get(v); if (!s) { s = {sig: '', pend: '', seg: null, segPend: '', key: [], selected: new Set()}; states.set(v, s); } return s; };
  // the centre of a colouring (A): the map's box centre, the models' (or a selection's) atoms' centre, or a point
  function centreOf(c, e) {
    const hd = e.viewer.head;
    if (Array.isArray(c)) return c.map(Number);
    if (c && c !== 'map' && c !== 'models' && e.mv && e.select) {
      const p = atomsCentre(e, e.select(c)); if (p) return p;
      e.warn.add(`colour centre ${c}: nothing selected (the map's centre is used)`);
    } else if (c === 'models' && e.mv) { const p = atomsCentre(e, null); if (p) return p; }
    const n = hd.box || Math.max(...hd.shape), ap = hd.apix_file || 1, o = hd.origin || [0, 0, 0];
    const b = hd.box_shape || [n, n, n];             // (z, y, x when the header gives it)
    return [0, 1, 2].map(i => o[i] + ap * ((b[2 - i] || n) - 1) / 2);
  }
  function atomsCentre(e, sel) {
    const T = e.mv.trace; if (!T || !T.n_atoms) return null;
    const hd = e.viewer.head, ap = hd.apix_file || T.apix || 1, o = hd.origin || [0, 0, 0], X = T.xyz, R = T.res;
    let s0 = 0, s1 = 0, s2 = 0, n = 0;
    for (let i = 0; i < T.n_atoms; i++) { if (sel && !sel[R[i]]) continue; s0 += X[3 * i]; s1 += X[3 * i + 1]; s2 += X[3 * i + 2]; n++; }
    return n ? [o[0] + ap * s0 / n, o[1] + ap * s1 / n, o[2] + ap * s2 / n] : null;
  }
  const axisOf = a => (Array.isArray(a) ? unit(a.map(Number)) : AXES[a || 'z'] || AXES.z);
  const palOf = (fo, kind) => fo.colormap || DEFAULT_PAL[kind] || 'rdylbu';
  // e: {viewer, mv, sp, rs (resolved), f (frame), fo (its object), select(text) -> per residue, warn (Set), url(path),
  //     redraw(), status(text), level (map units)}; true when this module colours the map (the caller leaves it)
  function apply(e) {
    const v = e.viewer, hd = v && v.head, st = stateOf(v), fo = e.fo || {};
    if (!hd || !v.setColorField) return false;
    const seg = fo.segment || null, kind = fo.color_by;
    if (seg) return applySegment(e, st, seg);
    if (st.seg) { st.seg = null; if (v.setRegionMask) v.setRegionMask(null); }
    if (!OWNS.has(kind)) {
      if (hd.color && hd.color.field) { v.setColorField(null); st.sig = ''; }
      st.key = []; return false;
    }
    const filt = filterOf(fo);
    if (GEOM.includes(kind)) {
      const c = centreOf(fo.color_center, e), ax = axisOf(fo.color_axis);
      const sig = JSON.stringify([kind, c.map(x => +x.toFixed(3)), ax, hd.shape, hd.crop_start, hd.crop_size, hd.origin]);
      if (st.sig !== sig || !(hd.color && hd.color.field === kind)) {
        const F = field(kind, hd, {center: c, axis: ax});
        v.setColorField(F.data, F.shape, {lo: F.lo, hi: F.hi, kind});
        st.sig = sig; st.auto = null; st.geo = {center: c, axis: ax};
      }
      // the automatic range: over the drawn surface at this level (made again when the level moves)
      const iso8 = Math.round(v.state.iso * 255), d = v.state.data0 || v.state.data;
      if (!st.auto || st.auto.iso8 !== iso8 || st.auto.sig !== sig) st.auto = {iso8, sig, r: surfaceRange(kind, st.geo, hd, d, iso8)};
      finish(e, st, kind, fo, fo.color_range || (st.auto.r && st.auto.r[0] < st.auto.r[1] ? st.auto.r : [hd.color.lo, hd.color.hi]));
      return true;
    }
    // electrostatic: the server's potential at the surface (made again at another level, models or filter)
    // (every model of the scene, shown or hidden: the map is coloured by their charges - hiding them shows the map)
    const models = (e.rs.objects || []).filter(o => o.type === 'model' && o.path).map(o => [o.path, (e.sp.objects[o.index] || {}).transform || null]);
    if (!models.length) { e.warn.add('colour by electrostatics: the scene has no model'); v.setColorField(null); st.sig = ''; st.key = []; return true; }
    const lvl = +e.level.toPrecision(6);
    const body = {map: e.f.path, crop: {crop_start: hd.crop_start, crop_size: hd.crop_size, shape: hd.shape}, level: lvl, models, filt};
    const sig = JSON.stringify(body);
    if (st.sig === sig && hd.color && hd.color.field === 'electrostatic') { finish(e, st, kind, fo, fo.color_range || [-10, 10]); return true; }
    if (st.pend === sig) return true;
    st.pend = sig;
    if (!(hd.color && hd.color.field === 'electrostatic')) v.setColor(false);
    e.status && e.status('computing the potential at the map\'s surface…');
    fetchBin(e.url('/api/project/studio/mapfield'), body).then(([h, buf]) => {
      if (st.pend !== sig) return;
      st.pend = '';                              // (another payload meanwhile: its own restyle asks again - never left pending)
      if (v.head !== hd) return;
      const vals = new Int16Array(buf.slice(0));
      v.setColorField(potentialBytes(vals), [h.size[2], h.size[1], h.size[0]], {lo: -FIELD_CLIP, hi: FIELD_CLIP, kind: 'electrostatic'});
      st.sig = sig; st.meta = h;
      finish(e, st, kind, fo, fo.color_range || [-10, 10]);
      e.status && e.status(`potential: ${h.charges} charged atoms (net ${h.net > 0 ? '+' : ''}${h.net} e), ${h.points.toLocaleString()} surface points, ${h.seconds} s`);
      if (e.redrawKey) e.redrawKey();
    }).catch(err => { if (st.pend === sig) { st.pend = ''; e.status && e.status('electrostatics: ' + err.message, true); } });
    return true;
  }
  function finish(e, st, kind, fo, range) {
    const v = e.viewer, pal = palOf(fo, kind);
    v.setColor(true); v.setColorRange(range[0], range[1]); v.setColormap(pal);
    st.key = [keyItem(kind, pal, range)];
  }
  function keyItem(kind, pal, range, title) {
    const V = VOL(), base = String(pal).replace(/_r$/, ''), stops = ((V && V.RAMPS && V.RAMPS[base]) || ['#000000', '#ffffff']).slice();
    if (String(pal).endsWith('_r')) stops.reverse();
    return {title: title || TITLES[kind] || kind, unit: UNITS[kind] || '', stops, range: [range[0], range[1]], by: 'map-' + kind, cmap: String(pal)};
  }
  const filterOf = fo => (fo.sharpen || fo.lowpass || fo.blur ? [bfacOf(fo), fo.lowpass || 0] : null);
  const bfacOf = fo => +((fo.sharpen || 0) + 8 * Math.PI * Math.PI * (fo.blur || 0) ** 2).toFixed(2);
  // the colour key's items of the drawn map (its field, its regions; local resolution and another map's values too)
  function keyItems(e) {
    const v = e.viewer, st = v ? states.get(v) : null, fo = e.fo || {}, hd = v && v.head;
    if (st && st.seg && st.seg.regions && st.segOn) {
      const N = st.seg.regions.length, R = st.seg.regions.slice(0, N > 10 ? 8 : 10);
      const E = R.map(r => ({color: regionColour(r.id), label: `${r.id}: ${Math.round(r.volume_a3).toLocaleString()} Å³`}));
      if (N > R.length) E.push({color: 'rgba(0,0,0,0)', label: `… ${N - R.length} more`});
      return [{kind: 'swatches', title: `Regions (${N}, largest first)`, entries: E}];
    }
    if (st && st.key && st.key.length && OWNS.has(fo.color_by)) return st.key;
    // (the map's colouring, or the scene's - localres true / style localres - as studioscene mapOpts reads it)
    const sp = e.sp || {}, by = fo.color_by || (sp.localres || sp.style === 'localres' ? 'localres' : '');
    if (hd && hd.color && !hd.color.field && fo.visible !== false && (by === 'localres' || by === 'map')) {   // (a hidden map: no key)
      const r = fo.color_range || (by === 'localres' && sp.localres_range) || [hd.color.min, hd.color.max];
      return [keyItem(by, fo.colormap || sp.colormap || 'rdylbu', r)];
    }
    return [];
  }
  function applySegment(e, st, seg) {
    const v = e.viewer, hd = v.head, fo = e.fo;
    const body = {map: e.f.path, crop: {crop_start: hd.crop_start, crop_size: hd.crop_size, shape: hd.shape}, level: seg.level,
      regions: seg.regions || 0, smooth: seg.smooth || 0, filt: filterOf(fo), shown_smooth: !!hd.smooth_a};
    const sig = JSON.stringify(body), hidden = new Set(seg.hidden || []);
    const show = () => {
      const S0 = st.seg, selected = new Set([...st.selected].filter(k => k <= S0.regions.length));
      st.selected = selected;
      const ck = JSON.stringify([...selected]);
      if (st.segDrawn !== sig + ck || !(hd.color && hd.color.field === 'regions')) {
        if (!S0.grown) S0.grown = grownLabels(S0.labels, hd.shape);
        // (a map coloured by local resolution or by another map has its colour volume from the server: the viewer
        // keeps it - the regions are not drawn, and the palette and key stay the map's own)
        if (!v.setColorField(regionBytes(S0.grown, selected), hd.shape, {lo: 0, hi: 1, kind: 'regions', nearest: true})) {
          st.segOn = false; st.segDrawn = '';
          e.status && e.status('segment: the map is coloured by its local resolution or another map - its regions are drawn when it is one colour (Colour by: one colour)', true);
          return false;
        }
        st.segDrawn = sig + ck;
      }
      v.setColor(true); v.setColormap('regions');
      const hk = JSON.stringify([...hidden].sort((a, b) => a - b));
      // (hidden by the grown labels: the surface between a hidden region's voxels and the unlabelled ones about it goes too)
      if (st.segHidden !== sig + hk) { v.setRegionMask(hiddenMask(S0.grown, hidden)); st.segHidden = sig + hk; }
      st.segOn = true; st.key = [];
    };
    if (st.seg && st.seg.sig === sig && v.head === st.seg.head) return show() !== false;
    if (st.segPend === sig) return true;
    st.segPend = sig; st.segOn = false;
    e.status && e.status('segmenting the map…');
    const t0 = performance.now();
    fetchBin(e.url('/api/project/studio/segment'), body).then(([h, buf]) => {
      if (st.segPend !== sig) return;
      st.segPend = '';
      if (v.head !== hd) return;
      st.seg = {sig, head: hd, labels: h.dtype === 'uint32' ? new Uint32Array(buf.slice(0)) : new Uint16Array(buf.slice(0)), regions: h.regions, meta: h};
      st.segDrawn = ''; st.segHidden = '';
      const shown = show() !== false; v.redraw();
      if (shown) e.status && e.status(`${h.regions.length} regions from ${h.n_maxima.toLocaleString()} maxima (${h.seconds} s on the server, ${Math.round(performance.now() - t0)} ms in all)`);
      if (e.redrawKey) e.redrawKey();
      if (e.onSegment) e.onSegment();
    }).catch(err => { if (st.segPend === sig) { st.segPend = ''; e.status && e.status('segment: ' + err.message, true); } });
    return true;
  }
  // a binary answer: uint32 header length, JSON header, the data
  async function fetchBin(url, body) {
    const r = await fetch(url, body === undefined ? {credentials: 'same-origin'}
      : {method: 'POST', credentials: 'same-origin', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    if (!r.ok) { let t = await r.text(); try { t = JSON.parse(t).detail || t; } catch (x) { /* plain */ } throw new Error(String(t).slice(0, 300)); }
    const buf = await r.arrayBuffer(), n = new DataView(buf).getUint32(0, true);
    const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    const off = 4 + n, pad = (8 - off % 8) % 8;                     // (the server pads the data to 8 bytes)
    return [h, buf.slice(off + pad)];
  }

  // ------------------------------------------------------------------ live sharpen / blur (the page's sliders)
  let live = null;                               // {k, from: {data, rms, level, mode}, want, busy}
  function liveFilter(S, k, o) {
    const v = S.viewer, rs = S.resolved, hd = v && v.head;
    if (!rs || rs.frame.kind !== 'map' || rs.frame.object !== k || !hd || !v.setData) return false;
    if (!live || live.k !== k || live.head !== hd) {
      const d = v.state.data0 || v.state.data, iso = v.state.iso * (hd.max - hd.min) + hd.min;
      live = {k, head: hd, base: d, rms: rmsOf(d, hd.min, hd.max), level: iso, want: null, busy: false, sp: S.spec ? null : null};
    }
    live.want = o; if (!live.busy) pump(S);
    return true;
  }
  async function pump(S) {
    const L = live; if (!L || !L.want) return;
    const o = L.want; L.want = null; L.busy = true;
    const hd = L.head, bf = +(o.sharpen || 0) + 8 * Math.PI * Math.PI * (o.blur || 0) ** 2;
    const url = S.url(`/api/project/studio/preview?path=${encodeURIComponent(S.resolved.frame.path)}&cs=${hd.crop_start.join(',')}&cz=${hd.crop_size.join(',')}`
      + `&shape=${hd.shape.join(',')}&bfac=${bf.toFixed(2)}&lowpass=${o.lowpass || 0}&smooth=${hd.smooth_a ? 1 : 0}`);
    try {
      const [h, buf] = await fetchBin(url);
      if (live !== L || S.viewer.head !== hd) return;
      const q = new Uint8Array(buf), base = L.base;
      if (hd.dust) for (let i = 0; i < q.length; i++) if (!base[i]) q[i] = 0;      // (the dust hidden at the start stays hidden)
      S.viewer.setData(q, {min: h.min, max: h.max});
      const rms = rmsOf(q, h.min, h.max), lv = o.levelMode === 'abs' ? L.level : L.level / Math.max(L.rms, 1e-12) * rms;
      S.viewer.setLevel(lv);
      L.last = {ms: h.preview_s, bfac: bf};
      if (S.onLive) S.onLive(h);
    } catch (err) { if (S.status) S.status('preview: ' + err.message, true); }
    finally { L.busy = false; if (live === L && L.want) pump(S); }
  }
  function liveEnd() { live = null; }
  function rmsOf(d, lo, hi) {
    const h = new Float64Array(256); for (let i = 0; i < d.length; i += 3) h[d[i]]++;
    let n = 0, s = 0; for (let k = 0; k < 256; k++) { const x = lo + (hi - lo) * k / 255; n += h[k]; s += h[k] * x * x; }
    return Math.sqrt(s / Math.max(n, 1));
  }

  // ------------------------------------------------------------------ commands
  let P = null;                                  // the page (mount): {api, change, spec(), objects, S, status, resolved}
  const need = what => { if (!P) throw new Error(`${what}: not available here (the Studio page does it)`); };
  const mapIndex = (w, ctx, what) => {
    const m = /^#(\d+)$/.exec(String(w || '')), all = ctx.objects();
    if (!m || !all[+m[1] - 1] || all[+m[1] - 1].type !== 'map') throw new Error(`${what}: name a map of the scene (#2), not '${w}'`);
    return +m[1] - 1;
  };
  const num = (H, v, w, lo, hi) => H.num(v, w, lo, hi);
  const VOLUME_USAGE = 'volume #N color radial | cylindrical | height [center map | models | x,y,z | spec] [axis x | y | z | x,y,z] [palette p] [range lo,hi | auto] [reverse] | volume #N color zone spec [radius r] | volume #N color electrostatic [range lo,hi] [palette p] | volume #N palette p | volume #N blur s | volume subtract | add | maximum | minimum | multiply #A #B [scale auto | s] [name n] | volume copy #N zone spec [radius r] [invert true] [name n]';
  // the forms of `volume` this module reads (studiocmd 'volume forms')
  function claims(args) {
    const a = args.map(x => String(x).toLowerCase());
    if (ARITH.includes(a[0]) || a[0] === 'copy') return true;
    for (const w of ['color', 'colour', 'colorby', 'colourby']) {
      const ci = a.indexOf(w);
      if (ci >= 0 && ['radial', 'cylindrical', 'height', 'zone', 'electrostatic', 'coulombic', 'byradial', 'bycylindrical', 'byheight', 'byelectrostatic'].includes(a[ci + 1])) return true;
    }
    if (a.includes('palette') || a.includes('blur') || a.includes('reverse')) return true;
    const cm = a.indexOf('colormap');
    return cm >= 0 && a[cm + 1] != null && !['rdylbu', 'turbo'].includes(a[cm + 1]);
  }
  function palName(p, rev) {
    let s = String(p).toLowerCase().replace(/-/g, ''), r = !!rev;
    if (s.endsWith('_r')) { s = s.slice(0, -2); r = !r; }
    if (s === 'bluewhitered') { s = 'redwhiteblue'; r = !r; }
    if (s === 'grey' || s === 'gray' || s === 'grays') s = 'greys';
    if (!PALS.includes(s)) throw new Error(`palette ${p}: ${PALS.join(', ')} (add _r or reverse for the reversed order)`);
    return r ? s + '_r' : s;
  }
  async function volumeForm(args, ctx, H) {
    const a0 = String(args[0]).toLowerCase();
    if (ARITH.includes(a0)) {
      const [opt, words] = H.options(args.slice(1), ['scale', 'name'], 'volume ' + a0);
      if (words.length !== 2) throw new Error(`volume ${a0} #A #B: two maps of the scene`);
      const A = mapIndex(words[0], ctx, 'volume ' + a0), B = mapIndex(words[1], ctx, 'volume ' + a0);
      if (A === B) throw new Error(`volume ${a0}: two different maps`);
      if (opt.scale != null && a0 !== 'subtract') throw new Error('volume: scale goes with subtract');
      const scale = opt.scale == null ? 'auto' : String(opt.scale).toLowerCase() === 'auto' ? 'auto' : num(H, opt.scale, 'scale', -1e6, 1e6);
      need('volume ' + a0);
      return newMap(ctx, '/api/project/studio/maparith', {op: a0, a: A, b: B, scale, name: opt.name || ''}, [A, B],
        r => `#${A + 1} ${a0} #${B + 1}${a0 === 'subtract' ? ` (scale ${r.scale})` : ''}: ${r.path} (${r.seconds} s${r.same_grid ? '' : ', resampled on #' + (A + 1) + '\'s grid'})`);
    }
    if (a0 === 'copy') {
      const [opt, words] = H.options(args.slice(1), ['zone', 'radius', 'invert', 'name'], 'volume copy');
      if (words.length !== 1 || opt.zone == null) throw new Error('volume copy #N zone spec [radius r]: the map within r Å of atoms');
      const k = mapIndex(words[0], ctx, 'volume copy'), r = opt.radius != null ? num(H, opt.radius, 'radius', 0.5, 50) : 3;
      const sel = H.toSelect(H.parseSpec(opt.zone)) || opt.zone;
      need('volume copy');
      const X = P.atomsA(sel); if (!X.length) throw new Error(`volume copy: ${opt.zone}: no atoms`);
      return newMap(ctx, '/api/project/studio/mapzone', {map: k, atoms: X, radius: r, invert: opt.invert != null && H.truthy(opt.invert, 'invert'), name: opt.name || ''}, [k],
        x => `#${k + 1} within ${r} Å of ${opt.zone}: ${x.path} (${x.seconds} s)`);
    }
    const [opt, words] = H.options(args, ['color', 'colour', 'colorBy', 'colourBy', 'center', 'centre', 'axis', 'palette', 'colormap', 'range', 'radius', 'blur', 'sharpen'], 'volume');
    if (opt.color == null) opt.color = opt.colour ?? opt.colorBy ?? opt.colourBy;
    if (opt.color != null) opt.color = String(opt.color).replace(/^by/i, '');
    const [spec, rest] = H.split(words);
    const flags = rest.map(w => String(w).toLowerCase());
    const cw = opt.color != null ? String(opt.color).toLowerCase() : null, kind = cw === 'coulombic' ? 'electrostatic' : cw;
    let zoneSel = null;
    if (kind === 'zone') {                       // volume #2 color zone #1 radius 3: the zone's atoms are the next word
      const z = rest.findIndex(w => H.isSpec(w)); if (z < 0 && !spec) throw new Error('volume #N color zone spec [radius r]');
      zoneSel = z >= 0 ? rest.splice(z, 1)[0] : null; flags.splice(0, flags.length, ...rest.map(w => String(w).toLowerCase()));
    }
    for (const f of flags) if (f !== 'reverse') throw new Error(`volume: '${f}' is not understood here (${VOLUME_USAGE})`);
    const all = ctx.objects(), maps = all.map((o, i) => (o.type === 'map' ? i : -1)).filter(i => i >= 0);
    const whole = spec ? (spec.objects || []).filter(k => all[k] && all[k].type === 'map') : [];
    if (!whole.length) throw new Error(`volume: name a map of the scene (${maps.map(i => '#' + (i + 1)).join(', ') || 'none open'})`);
    if (kind === 'zone' && !zoneSel) throw new Error('volume #N color zone spec: the atoms whose colours colour the map (#1, /A)');
    let centre = null;
    const cv = opt.center ?? opt.centre;
    if (cv != null) {
      const s = String(cv), lo = s.toLowerCase();
      if (lo === 'map' || lo === 'models') centre = lo;
      else if (/^-?[\d.]+,-?[\d.]+,-?[\d.]+$/.test(s)) centre = s.split(',').map(Number);
      else centre = H.toSelect(H.parseSpec(s)) || s;
    }
    let axis = null;
    if (opt.axis != null) {
      const s = String(opt.axis).toLowerCase();
      if (AXES[s]) axis = s;
      else { const v = s.split(',').map(Number); if (v.length !== 3 || !v.every(isFinite) || !v.some(x => x)) throw new Error('axis: x, y, z or x,y,z'); axis = v; }
    }
    const pal = (opt.palette ?? opt.colormap) != null ? palName(opt.palette ?? opt.colormap, flags.includes('reverse')) : null;
    let range = null;
    if (opt.range != null) {
      if (String(opt.range).toLowerCase() === 'auto') range = 'auto';
      else { const r = String(opt.range).split(',').map(Number); if (r.length !== 2 || !r.every(isFinite) || r[0] === r[1]) throw new Error('range: lo,hi or auto'); range = r; }
    }
    const blur = opt.blur != null ? num(H, opt.blur, 'blur', 0, 20) : null;
    if (blur != null && blur > 0 && blur < 0.1) throw new Error('blur: 0 (none) or 0.1 .. 20 Å');
    const sharpen = opt.sharpen != null ? num(H, opt.sharpen, 'sharpen', -1000, 1000) : null;
    if (kind && !['radial', 'cylindrical', 'height', 'zone', 'electrostatic'].includes(kind)) throw new Error(`volume color ${opt.color}: radial, cylindrical, height, zone or electrostatic here`);
    const zr = opt.radius != null ? num(H, opt.radius, 'radius', 0.5, 20) : null;
    return ctx.change(sp => {
      for (const k of whole) {
        const o = sp.objects[k];
        if (kind === 'zone') { o.color_by = 'model'; o.model_select = H.toSelect(H.parseSpec(zoneSel)) || zoneSel; if (zr != null) o.model_radius = zr; delete o.color_range; }
        else if (kind) {
          if (o.color_by !== kind) { delete o.color_range; delete o.colormap; }       // (a new colouring: its own range and palette unless given)
          o.color_by = kind; delete o.model_select;
          if (GEOM.includes(kind) && centre == null && o.color_center == null) o.color_center = 'map';
        }
        if (centre != null) o.color_center = centre;
        if (axis != null) o.color_axis = axis;
        if (pal) o.colormap = pal;
        else if (flags.includes('reverse')) o.colormap = palName(o.colormap || DEFAULT_PAL[o.color_by] || 'rdylbu', true);
        if (range === 'auto') delete o.color_range; else if (range) o.color_range = range;
        if (blur != null) { if (blur) o.blur = blur; else delete o.blur; }
        if (sharpen != null) { if (sharpen) o.sharpen = sharpen; else delete o.sharpen; }
        if (!kind && zr != null) o.model_radius = zr;
      }
      const w = whole.map(k => '#' + (k + 1)).join(', ');
      return kind === 'zone' ? `map ${w} coloured by the atoms of ${zoneSel} within ${zr ?? 5} Å` : kind ? `map ${w} coloured by ${TITLES[kind].toLowerCase()}` : `map ${w} updated`;
    }, 'map');
  }
  // a map the server made (studio/maps/...): a new object, drawn as the scene's map (the maps it came from hidden)
  async function newMap(ctx, url, body, from, msg) {
    const sp = P.spec(), rs = P.resolved();
    const path = k => { const r = rs && rs.objects[k]; if (!r || !r.path) throw new Error(`#${k + 1}: its file is not known yet (wait for the scene)`); return r.path; };
    const b = Object.assign({}, body);
    if (b.a != null) { b.a = path(body.a); b.b = path(body.b); }
    if (b.map != null) b.map = path(body.map);
    P.status && P.status('making the map…');
    const r = await P.api(url, b);
    const name = (r.path.split('/').pop() || 'map').replace(/\.mrc$/, '');
    await ctx.change(s => {
      for (const k of from) if (s.objects[k]) s.objects[k].visible = false;
      s.objects.push({type: 'map', source: {path: r.path}, name, visible: true, color: null, transparency: null, level: 'default', surface: 'solid', zone: null});
      return msg(r);
    }, 'map');
    void sp;
    return msg(r);
  }
  // segment #N [regions n] [smooth s] | segment #N off | hide | show k,.. | all | select k,.. | none | mask [k,..] [name n]
  async function segmentCmd(args, ctx, H) {
    const [opt, words] = H.options(args, ['regions', 'smooth', 'name'], 'segment');
    if (!words.length) throw new Error('segment #N [regions n] [smooth s] | segment #N off | hide | show | select | mask k,...');
    const k = mapIndex(words[0], ctx, 'segment'), verb = String(words[1] || '').toLowerCase(), arg = words[2];
    const sp0 = ctx.spec(), o0 = sp0.objects[k], seg0 = o0.segment;
    const ids = v => { const L = list(v); if (!L.length || !L.every(x => Number.isInteger(x) && x > 0)) throw new Error(`segment: region numbers (1, 2, 3), not '${v}'`); return L; };
    if (!verb) {
      const level = P ? P.levelOf(k) : null;
      if (level == null) throw new Error('segment: the map must be the drawn one (the first visible map)');
      const regions = opt.regions != null ? num(H, opt.regions, 'regions', 0, 1000) : 0, smooth = opt.smooth != null ? num(H, opt.smooth, 'smooth', 0, 20) : 0;
      if (!Number.isInteger(regions)) throw new Error('segment regions: a whole number');
      return ctx.change(sp => { sp.objects[k].segment = Object.assign({level: +level.toPrecision(6)}, regions ? {regions} : {}, smooth ? {smooth} : {}); return `map #${k + 1} segmented at level ${+level.toPrecision(4)}${regions ? `, ${regions} regions` : ''}`; }, 'segment');
    }
    if (!seg0) throw new Error(`segment: map #${k + 1} is not segmented (segment #${k + 1} first)`);
    if (verb === 'off') return ctx.change(sp => { delete sp.objects[k].segment; return `map #${k + 1}: segmentation off`; }, 'segment');
    if (verb === 'hide' || verb === 'show' || verb === 'only') {
      const st = P && P.segState ? P.segState() : null;
      const L = arg == null ? (st ? [...st.selected] : []) : String(arg).toLowerCase() === 'all' ? null : ids(arg);
      if (L && !L.length) throw new Error(`segment ${verb}: region numbers, or select some first`);
      if (verb === 'only' && (L == null || !st)) throw new Error('segment only: region numbers (segment #1 only 2,3)');
      return ctx.change(sp => {
        const s = sp.objects[k].segment, h = new Set(s.hidden || []);
        if (verb === 'only') {                      // (only these shown: every other region hidden, these shown again)
          h.clear(); const keep = new Set(L);
          for (let i = 1; i <= st.regions; i++) if (!keep.has(i)) h.add(i);
          if (h.size) s.hidden = [...h].sort((a, b) => a - b); else delete s.hidden;
          return `regions ${L.join(', ')} alone shown`;
        }
        if (L == null) { if (verb === 'show') h.clear(); else for (let i = 1; i <= (st ? st.regions : 0); i++) h.add(i); }
        else for (const x of L) if (verb === 'hide') h.add(x); else h.delete(x);
        if (h.size) s.hidden = [...h].sort((a, b) => a - b); else delete s.hidden;
        return `regions ${L ? L.join(', ') : 'all'} ${verb === 'hide' ? 'hidden' : 'shown'}`;
      }, 'segment');
    }
    if (verb === 'select') {
      need('segment select');
      const L = arg == null || String(arg).toLowerCase() === 'none' ? [] : ids(arg);
      return P.selectRegions(k, L);
    }
    if (verb === 'mask') {
      need('segment mask');
      const st = P.segState(), L = arg == null ? (st ? [...st.selected] : []) : ids(arg);
      if (!L.length) throw new Error('segment mask: region numbers (segment #2 mask 1,3), or select some first');
      return P.regionMask(k, L, opt.name || '');
    }
    throw new Error(`segment: '${verb}' is not understood (off, hide, show, only, select, mask)`);
  }

  const RECIPES = [
    {line: 'volume {map} color radial center map palette rainbow', when: ['map'], words: 'colour color map radial distance centre center rainbow radius'},
    {line: 'volume {map} color cylindrical axis z', when: ['map'], words: 'colour color map cylindrical cylinder axis radius'},
    {line: 'volume {map} color height axis z', when: ['map'], words: 'colour color map height axis along'},
    {line: 'volume {map} color electrostatic', when: ['map', 'models'], words: 'colour color map electrostatic potential coulombic charge'},
    {line: 'volume {map} color zone #1 radius 3', when: ['map', 'models'], words: 'colour color map zone model near atoms chains'},
    {line: 'volume {map} blur 1.5', when: ['map'], words: 'blur smooth map gaussian soften'},
    {line: 'segment {map} regions 12', when: ['map'], words: 'segment segmentation watershed regions segger domains'}];
  function register(C, SUG) {
    if (!C || !C.extend || C.COMMANDS.segment) return;
    C.extend('volume forms', {hidden: true, claims, run: (args, ctx, H) => volumeForm(args, ctx, H)});
    C.COMMANDS.volume[0] += ' | ' + VOLUME_USAGE;
    C.COMMANDS.volume[1] += ' Colourings: the distance from a centre (radial), from an axis (cylindrical), the height along an axis, the colour of the nearest atom of some models (zone) or the models\' Coulombic potential at the surface (electrostatic), each with a palette (rainbow, redwhiteblue, cyanmaroon, viridis, magma, turbo, rdylbu, greys; reverse) and a range; blur: a Gaussian (Å) for the view only; subtract, add, maximum, minimum, multiply: a new map of two (subtract scale auto: the scale that leaves the least); copy: the map within a zone of atoms.';
    C.extend('segment', {usage: 'segment #N [regions n] [smooth s] | segment #N off | segment #N hide | show | only k,... | all | segment #N select k,... | none | segment #N mask [k,...] [name n]',
      help: 'Cut the drawn map at its level into regions (a watershed: each voxel climbs to its density\'s peak, regions joined across their saddles; regions n: that many; smooth s: a Gaussian of s Å first, fewer regions), each in a colour; hide or show regions, select them (a click on the surface too) and save them as a mask (studio/masks/).',
      words: ['regions', 'smooth', 'off', 'hide', 'show', 'only', 'all', 'select', 'none', 'mask', 'name'], run: (args, ctx, H) => segmentCmd(args, ctx, H)});
    if (SUG && SUG.extend) SUG.extend({verbs: ['segment'], recipes: RECIPES,
      examples: {segment: ['segment #2', 'segment #2 regions 12', 'segment #2 hide 3,4', 'segment #2 mask 1,2']}});
  }

  // ------------------------------------------------------------------ the page (studio.js): panel rows and handles
  function mount(page) { P = page; }
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const opt = (v, t, cur) => `<option value="${esc(v)}" ${v === cur ? 'selected' : ''}>${esc(t)}</option>`;
  // the colouring's own rows (after Colour by): centre, axis, the zone's atoms; the palette row (all colourings)
  function colourRows(o) {
    const by = o.color_by || 'single', geo = GEOM.includes(by), c = o.color_center, ax = o.color_axis;
    const cTxt = Array.isArray(c) ? c.join(',') : c && c !== 'map' && c !== 'models' ? c : '';
    const pal = String(o.colormap || DEFAULT_PAL[by] || 'rdylbu'), base = pal.replace(/_r$/, '');
    return `<div ${geo ? '' : 'hidden'}>
        <div class="row"><label for="mfcen" title="the point the distances are measured from">Centre</label><select id="mfcen">${opt('map', 'the map\'s centre', c == null || c === 'map' ? 'map' : '')}${opt('models', 'the models\' centre', c === 'models' ? 'models' : '')}${opt('custom', 'atoms or a point…', cTxt ? 'custom' : '')}</select></div>
        <div class="row" ${cTxt ? '' : 'hidden'} id="mfcenrow"><input id="mfcenv" placeholder="#1/A or x,y,z (Å)" value="${esc(cTxt)}"><button id="mfcenset">Apply</button></div>
        <div class="row" ${by === 'radial' ? 'hidden' : ''}><label for="mfax">Axis</label><select id="mfax">${['x', 'y', 'z'].map(a => opt(a, a, ax == null ? 'z' : ax)).join('')}${Array.isArray(ax) ? opt('v', ax.join(','), 'v') : ''}</select></div></div>
      <div class="row" ${by === 'model' ? '' : 'hidden'}><label for="mfzone" title="only these atoms colour the map (a zone); empty: every atom">Atoms of</label><input id="mfzone" placeholder="every model (#1, /A)" value="${esc(o.model_select || '')}"></div>
      <div class="row" ${['localres', 'map'].concat(FIELDS).includes(by) ? '' : 'hidden'}><label for="mfpal">Palette</label><select id="mfpal">${PALS.map(p => opt(p, PAL_NAMES[p], base)).join('')}</select>
        <label class="muted" style="min-width:0"><input type="checkbox" id="mfrev" ${pal.endsWith('_r') ? 'checked' : ''}> reversed</label></div>`;
  }
  function wireColour(k, o, run, $) {
    const V = `volume #${k + 1}`;
    const cen = $('#mfcen'); if (!cen) return;
    cen.onchange = e => { const v = e.target.value; if (v === 'custom') { $('#mfcenrow').hidden = false; $('#mfcenv').focus(); } else run(`${V} color ${o.color_by} center ${v}`); };
    $('#mfcenset').onclick = () => { const v = $('#mfcenv').value.trim().replace(/\s+/g, ''); if (v) run(`${V} color ${o.color_by} center ${/^[-\d.,]+$/.test(v) ? v : JSON.stringify(v).slice(1, -1)}`); };
    $('#mfax').onchange = e => { if (e.target.value !== 'v') run(`${V} color ${o.color_by} axis ${e.target.value}`); };
    $('#mfzone').onchange = e => { const v = e.target.value.trim(); run(v ? `${V} color zone ${v} radius ${o.model_radius || 5}` : `${V} colorBy model`); };
    $('#mfpal').onchange = () => run(`${V} palette ${$('#mfpal').value}${$('#mfrev').checked ? '_r' : ''}`);
    $('#mfrev').onchange = () => run(`${V} palette ${$('#mfpal').value}${$('#mfrev').checked ? '_r' : ''}`);
  }
  // the display filter: sharpen (B) and blur (Gaussian) sliders, live while dragged; the low-pass
  function filterRows(o) {
    return `<div class="row"><label for="mshpr" title="B-factor applied to the shown map (Å²): negative sharpens, positive blurs">Sharpen B</label><input type="range" id="mshpr" min="-300" max="300" step="5" value="${o.sharpen || 0}" style="flex:1" aria-label="B-factor (live)">
        <input id="mshp" type="number" step="5" min="-1000" max="1000" value="${o.sharpen || ''}" placeholder="0" style="max-width:62px;flex:none"><span class="muted">Å²</span></div>
      <div class="row"><label for="mblurr" title="a Gaussian of this width (σ, Å) applied to the shown map">Blur σ</label><input type="range" id="mblurr" min="0" max="5" step="0.1" value="${o.blur || 0}" style="flex:1" aria-label="Gaussian blur (live)">
        <input id="mblur" type="number" step="0.1" min="0" max="20" value="${o.blur || ''}" placeholder="0" style="max-width:62px;flex:none"><span class="muted">Å</span></div>
      <div class="row"><label for="mlp" title="low-pass filter of the shown map at this resolution">Low-pass</label><input id="mlp" type="number" step="0.5" min="1" max="100" value="${o.lowpass || ''}" placeholder="none" style="max-width:76px"><span class="muted">Å</span></div>
      <div class="note" id="mfiltnote"></div>`;
  }
  function wireFilter(k, o, run, $, S) {
    const V = `volume #${k + 1}`, mode = typeof o.level === 'number' ? 'abs' : 'rel';
    const cur = () => ({sharpen: +$('#mshpr').value, blur: +$('#mblurr').value, lowpass: o.lowpass || 0, levelMode: mode});
    S.onLive = h => { const n = $('#mfiltnote'); if (n) n.textContent = `Preview: filtered on the server in ${Math.round(1000 * h.preview_s)} ms; the map follows when the slider is let go.`; };
    const go = () => { if (!liveFilter(S, k, cur())) { const n = $('#mfiltnote'); if (n) n.textContent = 'Live preview: only the drawn map (the first visible one).'; } };
    $('#mshpr').oninput = () => { $('#mshp').value = $('#mshpr').value; go(); };
    $('#mblurr').oninput = () => { $('#mblur').value = $('#mblurr').value; go(); };
    $('#mshpr').onchange = () => { liveEnd(); run(`${V} sharpen ${+$('#mshpr').value}`); };
    $('#mblurr').onchange = () => { liveEnd(); run(`${V} blur ${+$('#mblurr').value}`); };
    $('#mshp').onchange = e => { const v = parseFloat(e.target.value); run(`${V} sharpen ${isFinite(v) && Math.abs(v) <= 1000 ? v : 0}`); };
    $('#mblur').onchange = e => { const v = parseFloat(e.target.value); run(`${V} blur ${isFinite(v) && v >= 0.1 && v <= 20 ? v : 0}`); };
    $('#mlp').onchange = e => { const v = parseFloat(e.target.value); run(`${V} lowpass ${isFinite(v) && v >= 1 && v <= 100 ? v : 0}`); };
  }
  // new maps and the segmentation
  function toolRows(o, k, maps, nameOf, segInfo) {
    const others = maps.filter(i => i !== k), seg = o.segment || null;
    const R = segInfo && segInfo.list ? segInfo.list : [], hid = new Set((seg && seg.hidden) || []), sel = segInfo ? segInfo.selected : new Set();
    const rows = R.slice(0, 200).map(r => `<tr data-r="${r.id}" class="${sel.has(r.id) ? 'sel' : ''}"><td><input type="checkbox" data-rv="${r.id}" ${hid.has(r.id) ? '' : 'checked'} aria-label="show region ${r.id}"></td>
      <td><span class="swatch" style="background:${regionColour(r.id)}"></span></td><td><a href="#" data-rs="${r.id}">${r.id}</a></td><td>${Math.round(r.volume_a3).toLocaleString()}</td></tr>`).join('');
    return `<h3 class="sub">Segments</h3>
      <div class="row"><label for="msegn" title="regions to cut the map into (0: by the density's own peaks)">Regions</label><input id="msegn" type="number" min="0" max="1000" step="1" value="${seg && seg.regions || ''}" placeholder="auto" style="max-width:60px">
        <label for="msegs" style="min-width:0" title="a Gaussian (Å) before the cut: fewer, larger regions">smooth</label><input id="msegs" type="number" min="0" max="20" step="0.5" value="${seg && seg.smooth || ''}" placeholder="0" style="max-width:52px"><span class="muted">Å</span></div>
      <div class="row"><button id="msegrun">${seg ? 'Segment again' : 'Segment'}</button><button id="msegoff" ${seg ? '' : 'disabled'}>Off</button></div>
      ${seg ? `<div class="note">${R.length ? `${R.length} regions at level ${+(+seg.level).toPrecision(4)}. Click a region on the surface or its number to select it.` : 'Segmenting…'}</div>
      ${R.length ? `<div class="tbl" style="max-height:14em;overflow-y:auto"><table class="msegt"><thead><tr><th title="shown">●</th><th></th><th>Region</th><th>Å³</th></tr></thead><tbody>${rows}</tbody></table></div>
      <div class="row"><button id="msegh" ${sel.size ? '' : 'disabled'}>Hide selected</button><button id="msegonly" ${sel.size ? '' : 'disabled'}>Only selected</button><button id="msega">Show all</button></div>
      <div class="row"><button id="msegm" ${sel.size ? '' : 'disabled'} title="the selected regions as a mask on the map's own grid (studio/masks/)">Save mask</button></div>` : ''}` : ''}
      <h3 class="sub">New map</h3>
      <div class="row"><select id="marop">${ARITH.map(a => opt(a, a === 'subtract' ? 'this − another' : a === 'add' ? 'this + another' : a, 'subtract')).join('')}</select>
        <select id="marb">${others.length ? others.map(i => opt(String(i), `#${i + 1} ${nameOf(i)}`, '')).join('') : '<option value="">another map first</option>'}</select></div>
      <div class="row"><label class="muted" style="min-width:0" title="subtract: the second map scaled to leave the least (minimum rms)"><input type="checkbox" id="marsc" checked> scale automatically</label><button id="margo" ${others.length ? '' : 'disabled'}>Make</button></div>
      <div class="row"><label for="mzc" title="a copy of this map with the density beyond the radius of these atoms set to 0">Copy within</label><input id="mzc" placeholder="#1/A" style="max-width:90px"><input id="mzcr" type="number" min="0.5" max="50" step="0.5" value="3" style="max-width:52px" aria-label="radius (Å)"><span class="muted">Å</span><button id="mzcgo">Make</button></div>`;
  }
  function wireTools(k, o, run, $) {
    if (!$('#msegrun')) return;
    $('#msegrun').onclick = () => { const n = parseInt($('#msegn').value, 10), s = parseFloat($('#msegs').value); run(`segment #${k + 1}${n > 0 ? ' regions ' + n : ''}${s > 0 ? ' smooth ' + s : ''}`); };
    $('#msegoff').onclick = () => run(`segment #${k + 1} off`);
    const tb = document.querySelector('.msegt');
    if (tb) {
      tb.querySelectorAll('input[data-rv]').forEach(c => { c.onchange = () => run(`segment #${k + 1} ${c.checked ? 'show' : 'hide'} ${c.dataset.rv}`); });
      tb.querySelectorAll('a[data-rs]').forEach(a => { a.onclick = e => { e.preventDefault(); const st = P.segState(), id = +a.dataset.rs, s = new Set(st ? st.selected : []);
        if (e.shiftKey || e.ctrlKey || e.metaKey) { if (s.has(id)) s.delete(id); else s.add(id); } else { s.clear(); s.add(id); }
        run(`segment #${k + 1} select ${s.size ? [...s].join(',') : 'none'}`); }; });
    }
    const selList = () => { const st = P.segState(); return st ? [...st.selected].join(',') : ''; };
    if ($('#msegh')) $('#msegh').onclick = () => run(`segment #${k + 1} hide ${selList()}`);
    if ($('#msegonly')) $('#msegonly').onclick = () => run(`segment #${k + 1} only ${selList()}`);
    if ($('#msega')) $('#msega').onclick = () => run(`segment #${k + 1} show all`);
    if ($('#msegm')) $('#msegm').onclick = () => run(`segment #${k + 1} mask ${selList()}`);
    $('#margo').onclick = () => { const b = $('#marb').value, op = $('#marop').value; if (b !== '') run(`volume ${op} #${k + 1} #${+b + 1}${op === 'subtract' && !$('#marsc').checked ? ' scale 1' : ''}`); };
    $('#mzcgo').onclick = () => { const z = $('#mzc').value.trim(), r = +$('#mzcr').value || 3; if (z) run(`volume copy #${k + 1} zone ${z} radius ${r}`); };
  }
  // a field or a segmentation of this viewer still on its way from the server (the scene's apply waits for it: an
  // export, cel.render, gets the colours)
  function pending(viewer) { const st = viewer ? states.get(viewer) : null; return !!(st && (st.pend || st.segPend)); }
  // the segmentation's state for the page: {regions (count), list, selected (Set)} of the drawn map, or null
  // (a segmentation of another payload - the map loaded again on another grid - is none: its labels are of that grid)
  const segOf = viewer => { const st = viewer ? states.get(viewer) : null; return st && st.seg && st.seg.head === viewer.head ? st : null; };
  function segInfo(viewer) { const st = segOf(viewer); return st ? {regions: st.seg.regions.length, list: st.seg.regions, selected: st.selected, meta: st.seg.meta, labels: st.seg.labels} : null; }
  // the regions selected (the page's 'segment #N select'): redrawn in the selection's colour
  function selectRegions(viewer, ids) {
    const st = segOf(viewer); if (!st) throw new Error('segment select: the map is not segmented (yet)');
    const n = st.seg.regions.length, bad = ids.filter(x => x > n); if (bad.length) throw new Error(`segment select: ${n} regions (no ${bad.join(', ')})`);
    st.selected = new Set(ids); st.segDrawn = '';
    const hd = viewer.head; if (!st.seg.grown) st.seg.grown = grownLabels(st.seg.labels, hd.shape);
    viewer.setColorField(regionBytes(st.seg.grown, st.selected), hd.shape, {lo: 0, hi: 1, kind: 'regions', nearest: true}); viewer.setColor(true); viewer.setColormap('regions');
    st.segDrawn = st.seg.sig + JSON.stringify([...st.selected]);
    return ids.length ? `regions ${ids.join(', ')} selected (${ids.reduce((s, i) => s + st.seg.regions[i - 1].volume_a3, 0).toLocaleString(undefined, {maximumFractionDigits: 0})} Å³)` : 'no region selected';
  }
  // the region under a point of the surface (box units, studioscene surfaceAt's box): 0 none (the nearest labelled
  // shown voxel within two, the surface lying between voxels)
  function regionAt(viewer, box) {
    const st = segOf(viewer), G = root.CelerisModelGeom; if (!st || !G) return 0;
    const hd = viewer.head, sh = hd.shape, cs = hd.crop_start || [0, 0, 0], cz = hd.crop_size || [hd.crop, hd.crop, hd.crop], {s, o} = G.voxToBox(hd);
    // box (x, y, z) -> file voxel f = (b - o) / s -> shown voxel j = (f - cs + 0.5) sh / cz - 0.5 (axis a: z, y, x)
    const j = [0, 1, 2].map(i => { const a = 2 - i, f = (box[i] - o[i]) / s[i]; return Math.round((f - cs[a] + 0.5) * sh[a] / cz[a] - 0.5); });
    const L = st.seg.labels, at = (x, y, z) => (x >= 0 && y >= 0 && z >= 0 && x < sh[2] && y < sh[1] && z < sh[0] ? L[(z * sh[1] + y) * sh[2] + x] : 0);
    let k = at(j[0], j[1], j[2]);
    for (let r = 1; !k && r <= 2; r++) for (let dz = -r; dz <= r && !k; dz++) for (let dy = -r; dy <= r && !k; dy++) for (let dx = -r; dx <= r && !k; dx++) k = at(j[0] + dx, j[1] + dy, j[2] + dz);
    return k;
  }

  const api = {FIELDS, GEOM, PALS, PAL_NAMES, DEFAULT_PAL, ARITH, RECIPES, VOLUME_USAGE, owns: k => OWNS.has(k), field, surfaceRange, valueAt, axisA, potentialBytes,
    regionColour, regionCode, regionBytes, grownLabels, hiddenMask, claims, palName, keyItem, apply, keyItems, register, mount, colourRows, wireColour,
    filterRows, wireFilter, toolRows, wireTools, segInfo, pending, selectRegions, regionAt, liveFilter, liveEnd, bfacOf, rmsOf};
  if (NODE) module.exports = api;
  else { root.CelerisStudioMaps = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
