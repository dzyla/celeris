// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The view as one line of text: Copy view / Set view in Exemplar (web/exemplar.js) and Studio (web/studio.js). A view
// string fixes the picture's geometry for the same structure on any computer and window size; node runs the arithmetic
// (tests/test_view_matrix.py), the page part (bind) needs a volume.js viewer.
//
//   celeris view 1 camera r11,r12,r13,tx,r21,r22,r23,ty,r31,r32,r33,tz fov 58.11 center x,y,z [slab d,t] [near a]
//                [atoms N] [map box,apix]
//
//   camera   3 x 4 row-major, camera to scene (ChimeraX's "view matrix camera" convention): the rotation's columns are
//            the camera's x (right), y (up) and z (towards the viewer; it looks along -z) axes in the structure's frame,
//            the fourth column the eye's position. The structure's frame = the model file's coordinates in Å (the map's
//            physical frame: voxel i at origin + i x pixel size, the MRC header's origin or n?start)
//   fov D    perspective, D = the VERTICAL field of view in degrees; or ortho H: orthographic, H = the picture's height
//            in Å. The vertical extent is kept: a wider window shows more at the sides, a taller one the same height
//   center   the centre of rotation in Å (the eye looks at it, or past it when the view was panned)
//   slab d,t / section d,t / beside d,t   the cross view (Display > Cross view): the slab's middle d Å in front of the
//            centre along the view, t Å thick; absent = none. near a: a residue in focus hides what is more than a Å in
//            front of the centre
//   front a / back b   the Studio's clip planes (studio-front-back-clip): a Å from the centre along the view, negative
//            toward the viewer; either alone. A page without such planes (Exemplar) shows both as the slab they make and
//            says it cannot show one alone
//   atoms N, map box,apix   what the view was made on (a check only: a different structure is warned about, the view
//            still applied). Per-object placement: none - neither page moves a map or model away from its file's frame
//
// ChimeraX (docs/user/commands/view.html "view matrix", camera.html): "view matrix camera a,b,...,l" = 12 numbers, row
// by row, the translation the 4th, 8th and 12th; the camera's position (camera-to-scene: axes in scene coordinates, the
// camera's own -z the view direction) in the scene's Å. That line carries no field of view: Set view keeps the page's
// own and says so; "camera mono fieldOfView F" after it (F: ChimeraX's HORIZONTAL angle) is read with this window's
// aspect. Copy for ChimeraX writes "view matrix camera ...; camera mono fieldOfView F" with F for this window's aspect
// (the same picture in a ChimeraX window of the same shape), or "camera ortho" (ChimeraX sets its own width).
// "view matrix ... models #1,m" with a model moved off its file position is reported and not applied.
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisViewMatrix = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const VERSION = 1;
  const FOV0 = 2 * Math.atan(1 / 1.8) * 180 / Math.PI;     // volume.js FOV0: 58.1 deg
  const MIN_DIST = 0.01, MAX_DIST = 6;                     // volume.js setDist's range (box units)
  const CLIPS = ['slab', 'section', 'beside'];

  // ------------------------------------------------------------------ small vector helpers
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const col = (R, j) => [R[j], R[3 + j], R[6 + j]];              // R row-major: column j
  const mulT = (R, v) => [0, 1, 2].map(j => R[j] * v[0] + R[3 + j] * v[1] + R[6 + j] * v[2]);   // R^T v
  const mul = (R, v) => [0, 1, 2].map(i => R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2]);

  // volume.js lensOf: focal length (half height at distance 1 = 1 / focal), eye distance over the framing distance
  function lens(projection, fov) {
    const f = projection === 'orthographic' ? 1.8 * 60 : 1 / Math.tan(Math.max(5, Math.min(100, fov || FOV0)) * Math.PI / 360);
    return {focal: f, k: f / 1.8};
  }
  // a quaternion [x, y, z, w] (volume.js's st.q) <-> a rotation (row-major 3 x 3; volume.js mat3FromQuat is its
  // column-major form, the same matrix)
  function matOfQuat(q) {
    const [x, y, z, w] = q;
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  }
  function quatOfMat(R) {
    const [a, b, c, d, e, f, g, h, i] = R, tr = a + e + i;
    let q;
    if (tr > 0) { const S = 2 * Math.sqrt(tr + 1); q = [(h - f) / S, (c - g) / S, (d - b) / S, S / 4]; }
    else if (a > e && a > i) { const S = 2 * Math.sqrt(1 + a - e - i); q = [S / 4, (b + d) / S, (c + g) / S, (h - f) / S]; }
    else if (e > i) { const S = 2 * Math.sqrt(1 + e - a - i); q = [(b + d) / S, S / 4, (f + h) / S, (c - g) / S]; }
    else { const S = 2 * Math.sqrt(1 + i - a - e); q = [(c + g) / S, (f + h) / S, S / 4, (d - b) / S]; }
    const n = Math.hypot(...q);
    return q.map(x => x / n);
  }
  // a rotation as given (ChimeraX prints 6 - 8 digits): refused when it is not one (a mirror, a scale, a shear)
  function rotation(R) {
    const det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
    let off = 0;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) off = Math.max(off, Math.abs(dot(col(R, a), col(R, b)) - (a === b ? 1 : 0)));
    if (!(det > 0) || off > 2e-3) throw new Error('the camera\'s 3 x 3 part is not a rotation (a mirror, a scale or a typo?)');
    return off < 1e-6 ? R.slice() : matOfQuat(quatOfMat(R));     // (as written when it is one: parse -> format is the identity)
  }

  // ------------------------------------------------------------------ the structure's frame
  // box units (volume.js: the shown cube centred on 0, its longest side 1) <-> Å of the structure: Å = c0 + s p. head: the
  // map payload's header (shape, crop_start / crop_size in file voxels, z y x; apix_file); origin: Å of file voxel 0
  // (a model trace's origin, else the map's own); apix: Å per file voxel (the trace's, else the map's)
  function frameOf(head, origin, apix) {
    const sh = head.shape, m = Math.max(...sh), e = [sh[2] / m, sh[1] / m, sh[0] / m];
    const cs = head.crop_start || [0, 0, 0], cz = head.crop_size || (head.crop ? [head.crop, head.crop, head.crop] : sh);
    const ap = apix || head.apix_file || head.apix || 1, o = origin || [0, 0, 0];
    const c0 = [0, 1, 2].map(k => o[k] + ap * (cs[2 - k] + 0.5 * cz[2 - k] - 0.5));
    return {s: ap * Math.max(...cz), c0};                  // (the longest side; a cube payload: every side)
  }

  // ------------------------------------------------------------------ viewer <-> view
  // cam: viewer.camera() ({rot column-major, frame = st.dist, pan, ctr, dist = eye distance}); g: {projection, fov};
  // extra: {clip: {mode, depth, thick} | null, near, atoms, map: {box, apix}}
  function fromCamera(cam, frame, g, extra = {}) {
    const R = [0, 1, 2].flatMap(i => [cam.rot[i], cam.rot[3 + i], cam.rot[6 + i]]);   // row-major R_ij = rot[3j + i]
    // the eye: where volume.js puts it; orthographic: where the default lens would stand for the same framing (its
    // real eye is 60 x farther, which only rounding would notice; ChimeraX gets a usable position)
    const L = lens(g.projection === 'orthographic' ? 'perspective' : g.projection, g.projection === 'orthographic' ? FOV0 : g.fov), eyeD = cam.frame * L.k;
    const eb = mul(R, [-cam.pan[0], -cam.pan[1], eyeD]).map((x, k) => x + cam.ctr[k]);
    const toA = p => p.map((x, k) => frame.c0[k] + frame.s * x);
    const v = {R, eye: toA(eb), center: toA(cam.ctr), projection: g.projection === 'orthographic' ? 'orthographic' : 'perspective'};
    if (v.projection === 'orthographic') v.height = 2 * cam.frame / 1.8 * frame.s; else v.fov = g.fov || FOV0;
    return Object.assign(v, extra);
  }
  // a view -> the viewer's camera {q, ctr, pan, dist} in this frame (dist clamped to the viewer's range: clamped true)
  function toCamera(view, frame) {
    const ctr = view.center.map((x, k) => (x - frame.c0[k]) / frame.s);
    const v = mulT(view.R, sub(view.eye, view.center)).map(x => x / frame.s);
    let dist = view.projection === 'orthographic' ? 0.9 * view.height / frame.s : v[2] / lens('perspective', view.fov).k;
    const raw = dist, q = quatOfMat(view.R);
    // finite numbers can still overflow (an eye at 1e308 Å): nothing reaches the viewer unless every value is a number
    if (![...ctr, ...v, raw, ...q].every(Number.isFinite)) throw new Error('the view\'s numbers are out of range (positions far beyond any structure)');
    dist = Math.min(MAX_DIST, Math.max(MIN_DIST, dist));
    return {q, ctr, pan: [-v[0], -v[1]], dist, clamped: Math.abs(raw - dist) > 1e-9 * Math.max(1, raw)};
  }

  // ------------------------------------------------------------------ text
  const num = (x, d) => { const s = (+x).toFixed(d).replace(/\.?0+$/, ''); return s === '-0' ? '0' : s; };
  const list = (a, d) => a.map(x => num(x, d)).join(',');
  const m34 = v => [0, 1, 2].flatMap(i => [num(v.R[3 * i], 7), num(v.R[3 * i + 1], 7), num(v.R[3 * i + 2], 7), num(v.eye[i], 4)]).join(',');
  function format(v) {
    let s = `celeris view ${VERSION} camera ${m34(v)}`;
    s += v.projection === 'orthographic' ? ` ortho ${num(v.height, 4)}` : ` fov ${num(v.fov, 4)}`;
    s += ` center ${list(v.center, 4)}`;
    if (v.clip && CLIPS.includes(v.clip.mode)) s += ` ${v.clip.mode} ${num(v.clip.depth, 3)},${num(v.clip.thick, 3)}`;
    if (v.clip && v.clip.mode === 'planes') for (const k of ['front', 'back']) if (v.clip[k] != null) s += ` ${k} ${num(v.clip[k], 3)}`;
    if (v.near != null) s += ` near ${num(v.near, 3)}`;
    if (v.atoms) s += ` atoms ${Math.round(v.atoms)}`;
    if (v.map && v.map.box) s += ` map ${Math.round(v.map.box)},${num(v.map.apix, 4)}`;
    return s;
  }
  // ChimeraX's form; aspect: this window's width / height (ChimeraX's field of view is the horizontal one)
  function chimerax(v, aspect) {
    const s = `view matrix camera ${m34(v)}`;
    if (v.projection === 'orthographic') return s + '; camera ortho';
    const h = 2 * Math.atan((aspect || 1) * Math.tan(v.fov * Math.PI / 360)) * 180 / Math.PI;
    return s + `; camera mono fieldOfView ${num(h, 4)}`;
  }
  const hfovToV = (h, aspect) => 2 * Math.atan(Math.tan(h * Math.PI / 360) / (aspect || 1)) * 180 / Math.PI;

  const FAR_A = 1e7;                                       // positions beyond 10^7 Å (1 mm) are typos, not views
  function numbers(text, n, what) {
    const a = String(text || '').split(',').filter(x => x !== '').map(Number);
    if (a.length !== n || a.some(x => !Number.isFinite(x))) throw new Error(`${what}: ${n} numbers separated by commas expected, got "${text || ''}"`);
    if (a.some(x => Math.abs(x) > FAR_A)) throw new Error(`${what}: a number beyond ${FAR_A.toExponential(0)} Å`);
    return a;
  }
  // text -> {view, notes}; view.source 'celeris' | 'chimerax'. A ChimeraX view has no centre / projection unless its
  // camera command gave one (resolve() fills them from the page's view). Throws Error with a plain message.
  function parse(text) {
    // (line breaks kept for ChimeraX: its log prints "view matrix camera ..." and "view matrix models ..." as two lines)
    const raw = String(text || '').trim().replace(/^[`'"]+|[`'"]+$/g, '').trim(), t = raw.replace(/\s+/g, ' ');
    if (!t) throw new Error('nothing to set: paste a view first');
    if (/^celeris view\b/i.test(t)) return parseCeleris(t);
    if (/\bview matrix\b/i.test(t) || /^camera\b/i.test(t)) return parseChimeraX(raw);
    throw new Error('not a view: paste a line that starts with "celeris view" (Copy view) or ChimeraX\'s "view matrix camera …"');
  }
  function parseCeleris(t) {
    const tok = t.split(' ').slice(2), notes = [];
    const ver = tok.shift();
    if (!/^\d+$/.test(ver || '')) throw new Error('the view has no format number after "celeris view"');
    if (+ver > VERSION) throw new Error(`this view was made by a newer Celeris (view format ${ver}); this page reads format ${VERSION}`);
    const v = {source: 'celeris', clip: null, near: null};
    const ignored = [];
    for (let i = 0; i < tok.length; i += 2) {
      const k = tok[i].toLowerCase(), x = tok[i + 1];
      if (x === undefined) throw new Error(`"${tok[i]}" has no value`);
      if (k === 'camera') { const a = numbers(x, 12, 'camera'); v.R = rotation([a[0], a[1], a[2], a[4], a[5], a[6], a[8], a[9], a[10]]); v.eye = [a[3], a[7], a[11]]; }
      else if (k === 'fov') { const f = numbers(x, 1, 'fov')[0]; if (!(f >= 5 && f <= 100)) throw new Error(`fov: ${f}° is outside 5 - 100°`); v.projection = 'perspective'; v.fov = f; }
      else if (k === 'ortho') { const h = numbers(x, 1, 'ortho')[0]; if (!(h > 0)) throw new Error('ortho: the height in Å must be above 0'); v.projection = 'orthographic'; v.height = h; }
      else if (k === 'center' || k === 'centre') v.center = numbers(x, 3, 'center');
      else if (CLIPS.includes(k)) { const a = numbers(x, 2, k); if (!(a[1] >= 0)) throw new Error(`${k}: the thickness must be 0 or more`); v.clip = {mode: k, depth: a[0], thick: a[1]}; }
      else if (k === 'front' || k === 'back') {
        if (v.clip && v.clip.mode !== 'planes') throw new Error(`${k}: a view has clip planes or a ${v.clip.mode}, not both`);
        v.clip = Object.assign({mode: 'planes', front: null, back: null}, v.clip, {[k]: numbers(x, 1, k)[0]});
        if (v.clip.front != null && v.clip.back != null && !(v.clip.back - v.clip.front >= 1 - 1e-9)) throw new Error('front / back: the front plane must lie at least 1 Å in front of the back one');
      }
      else if (k === 'near') v.near = numbers(x, 1, 'near')[0];
      else if (k === 'atoms') v.atoms = numbers(x, 1, 'atoms')[0];
      else if (k === 'map') { const a = numbers(x, 2, 'map'); v.map = {box: a[0], apix: a[1]}; }
      else ignored.push(tok[i]);
    }
    if (!v.R) throw new Error('the view has no camera');
    if (!v.center) throw new Error('the view has no center');
    if (!v.projection) throw new Error('the view has neither fov nor ortho');
    if (v.projection === 'perspective' && dot(sub(v.center, v.eye), col(v.R, 2)) >= 0)
      throw new Error('the centre is behind the camera: not a view this page can show');
    if (ignored.length) notes.push(`not read (a newer Celeris?): ${ignored.join(', ')}`);
    return {view: v, notes};
  }
  function parseChimeraX(t) {
    const v = {source: 'chimerax'}, notes = [];
    for (const cmd of t.split(/[;\r\n]+/).map(s => s.replace(/[ \t]+/g, ' ').trim()).filter(Boolean)) {
      const tok = cmd.split(' ');
      if (/^view$/i.test(tok[0]) && /^matrix$/i.test(tok[1] || '')) {
        for (let i = 2; i < tok.length; i += 2) {
          const k = tok[i].toLowerCase(), x = tok[i + 1];
          if (k === 'camera') { const a = numbers(x, 12, 'camera'); v.R = rotation([a[0], a[1], a[2], a[4], a[5], a[6], a[8], a[9], a[10]]); v.eye = [a[3], a[7], a[11]]; }
          else if (k === 'models') {
            const moved = [];
            for (const part of String(x || '').split(/(?=#)/).filter(Boolean)) {
              const p = part.replace(/,$/, '').split(','), id = p.shift(), a = p.map(Number);
              if (a.length !== 12 || a.some(z => !Number.isFinite(z))) throw new Error(`models: ${id} needs 12 numbers`);
              const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
              if (a.some((z, j) => Math.abs(z - I[j]) > ([3, 7, 11].includes(j) ? 0.01 : 1e-4))) moved.push(id);
            }
            if (moved.length) notes.push(`ChimeraX had ${moved.join(', ')} moved off the file's position: not applied here (every structure stays at its file's coordinates)`);
          } else throw new Error(`ChimeraX "view matrix": "${tok[i]}" is not camera or models`);
        }
      } else if (/^camera$/i.test(tok[0])) {
        for (let i = 1; i < tok.length; i++) {
          const k = tok[i].toLowerCase();
          if (k === 'ortho') v.projection = 'orthographic';
          else if (k === 'mono') v.projection = 'perspective';
          else if (k === 'fieldofview' || k === 'fov') { const f = +tok[++i]; if (!(f > 0 && f < 180)) throw new Error('camera fieldOfView: an angle in degrees expected'); v.fovH = f; }
        }
      } else throw new Error(`a ChimeraX command this page does not read: "${tok[0]}" (only view matrix and camera)`);
    }
    if (!v.R) throw new Error('no "view matrix camera" with 12 numbers in the ChimeraX text');
    return {view: v, notes};
  }

  // the view as this page will show it: a ChimeraX view gets the page's centre of rotation (moved onto the line of
  // sight when it would be behind the camera), projection and field of view unless it gave them; now: the page's view
  // (fromCamera), aspect: width / height. Returns {view, notes}
  function resolve(view, now, aspect) {
    const v = Object.assign({}, view), notes = [];
    if (v.source !== 'chimerax') return {view: v, notes};
    const fwd = col(v.R, 2).map(x => -x);
    if (!v.projection) v.projection = now.projection;
    if (v.projection === 'perspective') {
      if (v.fovH) {
        const f = hfovToV(v.fovH, aspect);
        v.fov = Math.max(5, Math.min(100, f));
        if (v.fov !== f) notes.push(`ChimeraX's field of view of ${num(v.fovH, 1)}° across is ${num(f, 1)}° high in this window, beyond this page's 5 - 100°: shown at ${num(v.fov, 1)}° (the picture differs)`);
      }
      else { v.fov = now.projection === 'perspective' ? now.fov : FOV0; notes.push(`a ChimeraX camera carries no field of view: this page's ${num(v.fov, 1)}° (vertical) is kept`); }
    } else {
      v.height = now.height || 2 * Math.hypot(...sub(now.eye, now.center)) * Math.tan(FOV0 * Math.PI / 360);
      notes.push(`ChimeraX's orthographic width is not in its text: this page's height of ${num(v.height, 1)} Å is kept`);
    }
    const depth = dot(sub(now.center, v.eye), fwd);
    if (depth > 1e-3) v.center = now.center.slice();
    else v.center = v.eye.map((x, k) => x + fwd[k] * Math.max(1, Math.hypot(...sub(now.eye, now.center))));
    if (v.clip === undefined) v.clip = now.clip; if (v.near === undefined) v.near = now.near;
    return {view: v, notes};
  }

  // what differs between the structure a view was made on and the page's (a warning or '')
  function compare(view, fp) {
    const out = [];
    if (view.atoms && fp.atoms && Math.round(view.atoms) !== Math.round(fp.atoms))
      out.push(`${Math.round(view.atoms).toLocaleString('en-US')} atoms in the view's structure, ${Math.round(fp.atoms).toLocaleString('en-US')} here`);
    if (view.map && fp.map && (Math.round(view.map.box) !== Math.round(fp.map.box) || Math.abs(view.map.apix - fp.map.apix) > 0.002 * fp.map.apix))
      out.push(`its map ${Math.round(view.map.box)} px at ${num(view.map.apix, 3)} Å/px, here ${Math.round(fp.map.box)} px at ${num(fp.map.apix, 3)} Å/px`);
    return out.length ? `a different structure? ${out.join('; ')}. The view is applied as given.` : '';
  }

  // Studio's Copy link: the page's address with the scene's files as ?load= (the scene as shown, whatever the address
  // opened; styles and visibility are not in it - a saved scene keeps them) and the view; '' when a file cannot go in
  // the address (not a model or map file of the project)
  function sceneLink(href, paths, text) {
    const u = new URL(href);
    if (!paths.length || paths.some(p => !p || !/\.(cif|mmcif|pdb|ent|mrc|map|ccp4)$/i.test(p) || p.includes(','))) return '';
    for (const k of ['load', 'job', 'scene', 'map', 'view']) u.searchParams.delete(k);
    u.searchParams.set('load', paths.join(','));
    u.searchParams.set('view', text); u.hash = '';
    return u.toString();
  }

  // ------------------------------------------------------------------ the page part
  // o: {viewer() -> volume.js viewer, model() -> modelview or null, frame() -> {origin, apix} (Å of file voxel 0 and Å per
  // file voxel of the shown grid; null: the map's own header), fingerprint() -> {atoms, map: {box, apix}}, setClip(clip),
  // setNear(a | null) (optional: the page's own controls, else the model view's), applied(view) (optional)}
  function bind(o) {
    function frame() {
      const vw = o.viewer(), hd = vw && vw.head; if (!hd) return null;
      const f = (o.frame && o.frame()) || {};
      return frameOf(hd, f.origin || hd.origin, f.apix || hd.apix_file);
    }
    function current() {
      const vw = o.viewer(), F = frame(); if (!F) return null;
      const g = vw.graphics || {}, mv = o.model && o.model(), s = mv && mv.state;
      const extra = Object.assign({clip: null, near: null}, o.fingerprint ? o.fingerprint() : {});
      if (s && CLIPS.includes(s.clip)) extra.clip = {mode: s.clip, depth: mv.slabDepth !== undefined ? mv.slabDepth : s.clip_depth_a, thick: s.clip_thick_a};
      if (s && s.clip === 'planes' && (s.clip_front_a != null || s.clip_back_a != null)) extra.clip = {mode: 'planes', front: s.clip_front_a ?? null, back: s.clip_back_a ?? null};
      if (s && s.focused >= 0 && s.front_a < 40) extra.near = s.front_a;
      return fromCamera(vw.camera(), F, g, extra);
    }
    function aspect() { const vw = o.viewer(), c = vw && vw.gl && vw.gl.canvas; return c && c.clientHeight ? c.clientWidth / c.clientHeight : 1; }
    // the nearest atom's residue to a point in Å (a focus for a view's near cut)
    function residueAt(mv, F, pA) {
      const T = mv.trace, vw = o.viewer(), hd = vw.head; if (!T || !T.xyz) return -1;
      const f = (o.frame && o.frame()) || {}, org = f.origin || T.origin || [0, 0, 0], ap = f.apix || T.apix || hd.apix_file || 1;
      let best = -1, bd = Infinity;
      for (let i = 0; i < T.n_atoms; i++) {
        const d = (org[0] + ap * T.xyz[3 * i] - pA[0]) ** 2 + (org[1] + ap * T.xyz[3 * i + 1] - pA[1]) ** 2 + (org[2] + ap * T.xyz[3 * i + 2] - pA[2]) ** 2;
        if (d < bd) { bd = d; best = T.res ? T.res[i] : -1; }
      }
      return best;
    }
    function apply(text) {
      const vw = o.viewer(), F = frame();
      if (!F) throw new Error('nothing is shown yet');
      const p = parse(text), now = current(), r = resolve(p.view, now, aspect()), v = r.view, notes = p.notes.concat(r.notes);
      const warn = compare(v, o.fingerprint ? o.fingerprint() : {});
      const mv = o.model && o.model();
      const c = toCamera(v, F);                      // (refuses before anything of the page changes)
      // the focus first (unfocus moves the camera), then the camera
      if (mv && v.source === 'celeris') {
        const s = mv.state;
        if (v.near != null) {
          if (!(s.focused >= 0)) { const r_ = residueAt(mv, F, v.center); if (r_ >= 0) mv.focus(r_, {fly: false}); }
          if (o.setNear) o.setNear(v.near); else mv.set({front_a: v.near});
        } else if (s.focused >= 0 && s.front_a < 40) { if (o.setNear) o.setNear(null); else mv.set({front_a: 40}); }
      }
      const g = vw.graphics || {}, patch = {};
      if (v.projection !== g.projection) patch.projection = v.projection;
      if (v.projection === 'perspective' && Math.abs((g.fov || FOV0) - v.fov) > 1e-9) patch.fov = v.fov;
      if (Object.keys(patch).length) vw.setGraphics(patch);
      vw.orientation = c.q; vw.setCenter(c.ctr); vw.setPan(c.pan[0], c.pan[1]); vw.setDist(c.dist);
      if (c.clamped) notes.push('the view is farther out than this page zooms: shown as far as it goes');
      if (mv && v.clip !== undefined) {
        let cl = v.clip;
        if (cl && cl.mode === 'planes' && !o.planes) {   // (a page without clip planes: both as their slab; one alone not shown)
          if (cl.front != null && cl.back != null) cl = {mode: 'slab', depth: -(cl.front + cl.back) / 2, thick: cl.back - cl.front};
          else { notes.push(`a ${cl.front != null ? 'front' : 'back'} clip plane alone: not shown on this page`); cl = null; }
        }
        if (o.setClip) o.setClip(cl);
        else if (cl && cl.mode === 'planes') mv.set({clip: 'planes', clip_front_a: cl.front, clip_back_a: cl.back});
        else mv.set(cl ? {clip: cl.mode, clip_depth_a: cl.depth, clip_thick_a: cl.thick} : {clip: 'off'});
      }
      if (o.applied) o.applied(v);
      return {view: v, warning: warn, notes};
    }
    function link(text) {
      if (o.link) return o.link(text);
      const u = new URL(location.href); u.searchParams.set('view', text); return u.toString();
    }
    // the URL's view (?view=... or #...view=...), applied once the page is ready (ready() true), up to 60 s
    function fromUrl(ready, onDone) {
      let s = '';
      try { s = new URLSearchParams(location.search).get('view') || new URLSearchParams(location.hash.replace(/^#[^?&=]*[?&]?/, '')).get('view') || ''; } catch (e) { s = ''; }
      if (!s) return;
      const t0 = Date.now();
      const tick = () => {
        if (!ready()) { if (Date.now() - t0 < 60000) setTimeout(tick, 250); return; }
        let out; try { out = apply(s); } catch (e) { out = {error: e.message}; }
        if (onDone) onDone(out, s);
      };
      setTimeout(tick, 250);
    }
    // the controls: a text box, Copy view, Copy for ChimeraX, Copy link, Set view; msg: one line under them
    function panel(el, opts = {}) {
      el.classList.add('cvm');
      el.innerHTML = `<textarea class="cvm-t" rows="3" spellcheck="false" aria-label="view" placeholder="Copy view puts the view here. Paste a view (Celeris, or ChimeraX's view matrix camera …) and press Set view."></textarea>
        <div class="cvm-b"><button type="button" data-v="copy" title="the view as one line (camera, field of view, centre, slab) on the clipboard: Set view on another computer with the same structure shows the same picture">Copy view</button><button type="button" data-v="cx" title="as ChimeraX's command: view matrix camera …; camera mono fieldOfView … (the field of view for this window's shape)">Copy for ChimeraX</button>${opts.link === false ? '' : '<button type="button" data-v="link" title="a link that opens this page with this view">Copy link</button>'}<button type="button" data-v="set" class="go" title="show the view pasted in the box (Celeris or ChimeraX)">Set view</button></div>
        <div class="cvm-m" role="status" aria-live="polite"></div>`;
      if (!document.getElementById('cvm-style')) {
        const st = document.createElement('style'); st.id = 'cvm-style';
        st.textContent = `.cvm{display:flex;flex-direction:column;gap:6px;min-width:0}.cvm-t{width:100%;box-sizing:border-box;font:11.5px var(--mono,ui-monospace,monospace);resize:vertical;min-height:3.6em;word-break:break-all}
          .cvm-b{display:flex;flex-wrap:wrap;gap:4px}.cvm-m{font-size:12px;color:var(--ink2,#9aa4b2);min-height:1em}.cvm-m.err{color:var(--bad,#e05a5f)}.cvm-m.warn{color:var(--you,#d0a040)}`;
        document.head.appendChild(st);
      }
      const ta = el.querySelector('.cvm-t'), m = el.querySelector('.cvm-m');
      const say = (t, kind) => { m.textContent = t || ''; m.className = 'cvm-m' + (kind ? ' ' + kind : ''); };
      const copy = async (text, what) => {
        ta.value = text;
        let ok = false;
        try { if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); ok = true; } } catch (e) { ok = false; }
        if (!ok) { ta.focus(); ta.select(); try { ok = document.execCommand('copy'); } catch (e) { ok = false; } }
        say(ok ? `${what} copied` : `${what} in the box: select it and copy`);
      };
      el.querySelector('[data-v="copy"]').onclick = () => { const v = current(); if (!v) return say('nothing is shown yet', 'err'); copy(format(v), 'View'); };
      el.querySelector('[data-v="cx"]').onclick = () => { const v = current(); if (!v) return say('nothing is shown yet', 'err'); copy(chimerax(v, aspect()), 'ChimeraX view'); };
      const lb = el.querySelector('[data-v="link"]');
      if (lb) lb.onclick = () => { const v = current(); if (!v) return say('nothing is shown yet', 'err'); const u = link(format(v)); if (!u) return say('a file of this scene cannot go in a link: save the scene (Scenes, Save) and send its name with the view', 'err'); copy(u, 'Link'); };
      const set = () => {
        try {
          const out = apply(ta.value);
          const t = [out.warning, ...out.notes].filter(Boolean).join(' ');
          say(t || 'View set', out.warning ? 'warn' : '');
        } catch (e) { say(e.message, 'err'); }
      };
      el.querySelector('[data-v="set"]').onclick = set;
      ta.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); set(); } });
      return {say};
    }
    return {current, apply, panel, fromUrl, string: () => { const v = current(); return v ? format(v) : ''; }, chimerax: () => { const v = current(); return v ? chimerax(v, aspect()) : ''; }};
  }

  return {VERSION, FOV0, lens, matOfQuat, quatOfMat, frameOf, fromCamera, toCamera, format, chimerax, parse, resolve, compare, bind, hfovToV, sceneLink};
});
