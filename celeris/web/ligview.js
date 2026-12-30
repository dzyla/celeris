// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// A small molecule in 3D, ball and stick, in its own WebGL2 context: the Ligand restraints page's restraint conformer
// (conformers.json of the job; nothing is computed on the page beyond the drawing). Atoms are lit sphere meshes and bonds
// lit cylinders (a double bond two, a triple bond three, an aromatic bond one and a thin one), both with real depth; element colours (C grey, N blue, O red,
// S yellow, P orange, halogens green, H white and smaller). Rotate with the left button, pan with the right button or
// Shift, zoom with the wheel; hovering names the atom; the Hydrogens / Labels / Restraints buttons switch the hydrogens,
// the atom names and the highlight of the restrained torsion bonds and the stereocentres.
//   v = CelerisLigView.mount(host, {atoms: [{name, el, xyz}], bonds: [[i, j, order]], torsions: [{atoms: [i, j, k, l], deg}],
//                                  chiral: [i]}) -> {dispose, state}; throws when WebGL2 is not available.
// `host` is in the page when the view is made; a view whose host has left the page disposes itself.
(function () {
'use strict';
const COL = {C: [0.62, 0.64, 0.68], N: [0.27, 0.42, 1.0], O: [0.93, 0.25, 0.22], S: [0.95, 0.80, 0.20], P: [1.0, 0.55, 0.15],
  F: [0.45, 0.85, 0.40], CL: [0.25, 0.80, 0.30], BR: [0.65, 0.25, 0.15], I: [0.55, 0.20, 0.70], H: [0.94, 0.94, 0.94]};
const RAD = {H: 0.20, C: 0.32, N: 0.31, O: 0.30, S: 0.38, P: 0.38, CL: 0.38, BR: 0.42, I: 0.46, F: 0.28};
const colOf = e => COL[String(e).toUpperCase()] || [0.85, 0.45, 0.80];
const radOf = e => RAD[String(e).toUpperCase()] || 0.34;
const HILITE = [1.0, 0.62, 0.10], CHIRAL = [0.90, 0.30, 0.75];
const BOND_R = 0.10;

function icosphere(n) {                     // unit sphere: vertices (= normals) and triangle indices
  const t = (1 + Math.sqrt(5)) / 2;
  let v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    .map(p => { const l = Math.hypot(...p); return p.map(x => x / l); });
  let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let s = 0; s < n; s++) {
    const cache = new Map(), nf = [];
    const mid = (a, b) => { const k = a < b ? a + '_' + b : b + '_' + a; if (cache.has(k)) return cache.get(k);
      const m = v[a].map((x, i) => (x + v[b][i]) / 2), l = Math.hypot(...m); v.push(m.map(x => x / l)); cache.set(k, v.length - 1); return v.length - 1; };
    for (const [a, b, c] of f) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
    f = nf;
  }
  return {v: new Float32Array(v.flat()), i: new Uint16Array(f.flat())};
}
function cylinder(n) {                      // (cos, sin, t) per vertex, t along the bond 0..1
  const v = [], idx = [];
  for (let k = 0; k < n; k++) { const a = 2 * Math.PI * k / n; v.push(Math.cos(a), Math.sin(a), 0, Math.cos(a), Math.sin(a), 1); }
  for (let k = 0; k < n; k++) { const a = 2 * k, b = 2 * ((k + 1) % n); idx.push(a, b, a + 1, b, b + 1, a + 1); }
  return {v: new Float32Array(v), i: new Uint16Array(idx)};
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };

function principal(X) {                     // the axes of a point set by Jacobi sweeps: a rotation (rows = axes), longest first
  const n = X.length, m = [0, 1, 2].map(() => [0, 0, 0]);
  for (const p of X) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) m[i][j] += p[i] * p[j] / n;
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 20; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(m[p][q]) < 1e-12) continue;
      const th = 0.5 * Math.atan2(2 * m[p][q], m[q][q] - m[p][p]), c = Math.cos(th), s = Math.sin(th);
      for (let k = 0; k < 3; k++) { const a = m[k][p], b = m[k][q]; m[k][p] = c * a - s * b; m[k][q] = s * a + c * b; }
      for (let k = 0; k < 3; k++) { const a = m[p][k], b = m[q][k]; m[p][k] = c * a - s * b; m[q][k] = s * a + c * b; }
      for (let k = 0; k < 3; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  const ax = [0, 1, 2].sort((a, b) => m[b][b] - m[a][a]).map(i => [V[0][i], V[1][i], V[2][i]]);
  const z = cross(ax[0], ax[1]);
  return [ax[0], ax[1], z];                 // x: the longest, y: the next, z: the thinnest (towards the viewer)
}

const VS_ATOM = `#version 300 es
in vec3 pos; in vec4 ctr; in vec3 col;
uniform mat3 R; uniform vec3 T; uniform mat4 P;
out vec3 vN; out vec3 vC; out float vZ;
void main() { vec3 e = R * (ctr.xyz + pos * ctr.w) + T; vN = R * pos; vC = col; vZ = -e.z; gl_Position = P * vec4(e, 1.0); }`;
const VS_BOND = `#version 300 es
in vec3 cp; in vec3 a; in vec3 b; in vec4 rc; in vec3 col;
uniform mat3 R; uniform vec3 T; uniform mat4 P;
out vec3 vN; out vec3 vC; out float vZ;
void main() { vec3 d = b - a; float L = max(length(d), 1e-6); vec3 z = d / L;
  vec3 up = abs(z.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0); vec3 x = normalize(cross(up, z)); vec3 y = cross(z, x);
  vec3 n = x * cp.x + y * cp.y; vec3 w = a + z * (cp.z * L) + n * rc.x; vec3 e = R * w + T;
  vN = R * n; vC = col; vZ = -e.z; gl_Position = P * vec4(e, 1.0); }`;
const FS = `#version 300 es
precision highp float;
in vec3 vN; in vec3 vC; in float vZ; uniform vec2 dz; out vec4 o;
void main() { vec3 n = normalize(vN);
  float key = max(dot(n, normalize(vec3(-0.45, 0.6, 0.65))), 0.0), head = max(n.z, 0.0);
  vec3 h = normalize(normalize(vec3(-0.45, 0.6, 0.65)) + vec3(0.0, 0.0, 1.0));
  float spec = pow(max(dot(n, h), 0.0), 40.0) * 0.35, rim = pow(1.0 - head, 3.0) * 0.18;
  float cue = mix(1.0, 0.62, clamp((vZ - dz.x) / max(dz.y - dz.x, 1e-3), 0.0, 1.0));
  vec3 c = vC * (0.30 + 0.45 * key + 0.35 * head) * cue + spec - rim * 0.3;
  o = vec4(c, 1.0); }`;

function mount(host, data, opts = {}) {
  const A = data.atoms || [];
  if (!A.length) throw new Error('no atoms');
  const canvas = document.createElement('canvas'), over = document.createElement('canvas');
  canvas.className = 'lv-gl'; over.className = 'lv-over';
  const gl = canvas.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: false});
  if (!gl) throw new Error('WebGL2 is not available');
  host.classList.add('lv-host');
  const bar = document.createElement('div'); bar.className = 'ligv-bar';
  host.append(canvas, over, bar);
  const state = {h: false, labels: false, marks: true, rx: 0, ry: 0, zoom: 1, px: 0, py: 0, frames: 0};
  // the shown atoms and the geometry in the model frame (centre of the heavy atoms at the origin)
  const X = A.map(a => a.xyz.slice());
  const heavy = A.map((a, i) => String(a.el).toUpperCase() !== 'H' ? i : -1).filter(i => i >= 0);
  const c0 = [0, 1, 2].map(k => (heavy.length ? heavy : A.map((_, i) => i)).reduce((s, i) => s + X[i][k], 0) / Math.max(1, heavy.length || A.length));
  X.forEach(p => { p[0] -= c0[0]; p[1] -= c0[1]; p[2] -= c0[2]; });
  const AX = principal(X);                  // the molecule laid flat: longest axis across, thinnest towards the viewer
  const Y = X.map(p => AX.map(a => a[0] * p[0] + a[1] * p[1] + a[2] * p[2]));
  const radius = Math.max(2, ...Y.map((p, i) => Math.hypot(...p) + radOf(A[i].el)));
  const torsionBonds = new Set((data.torsions || []).map(t => { const [, j, k] = t.atoms; return j < k ? j + '_' + k : k + '_' + j; }));
  const chiral = new Set(data.chiral || []);
  const hidden = i => !state.h && String(A[i].el).toUpperCase() === 'H';

  function program(vs) {
    const mk = (t, s) => { const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh)); return sh; };
    const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  const sph = icosphere(3), cyl = cylinder(18);
  let pa, pb, aB, bB, vaoA, vaoB;
  function setup() {                        // programs, meshes and instance buffers: made again in a restored context
    pa = program(VS_ATOM); pb = program(VS_BOND);
    const buf = (data_, target = gl.ARRAY_BUFFER, use = gl.STATIC_DRAW) => { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data_, use); return b; };
    const sV = buf(sph.v), sI = buf(sph.i, gl.ELEMENT_ARRAY_BUFFER), cV = buf(cyl.v), cI = buf(cyl.i, gl.ELEMENT_ARRAY_BUFFER);
    aB = gl.createBuffer(); bB = gl.createBuffer();
    vaoA = gl.createVertexArray(); vaoB = gl.createVertexArray();
    const loc = (p, n) => gl.getAttribLocation(p, n);
    gl.bindVertexArray(vaoA);
    gl.bindBuffer(gl.ARRAY_BUFFER, sV); gl.enableVertexAttribArray(loc(pa, 'pos')); gl.vertexAttribPointer(loc(pa, 'pos'), 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, aB);
    for (const [n, sz, off] of [['ctr', 4, 0], ['col', 3, 16]]) { const l = loc(pa, n); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sz, gl.FLOAT, false, 28, off); gl.vertexAttribDivisor(l, 1); }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sI);
    gl.bindVertexArray(vaoB);
    gl.bindBuffer(gl.ARRAY_BUFFER, cV); gl.enableVertexAttribArray(loc(pb, 'cp')); gl.vertexAttribPointer(loc(pb, 'cp'), 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bB);
    for (const [n, sz, off] of [['a', 3, 0], ['b', 3, 12], ['rc', 4, 24], ['col', 3, 40]]) { const l = loc(pb, n); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sz, gl.FLOAT, false, 52, off); gl.vertexAttribDivisor(l, 1); }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, cI);
    gl.bindVertexArray(null);
  }
  setup();

  let nA = 0, nB = 0;
  function rebuild() {                      // the instances of the atoms and bonds shown
    const at = [], bd = [];
    A.forEach((a, i) => { if (hidden(i)) return;
      const c = state.marks && chiral.has(i) ? CHIRAL : colOf(a.el); at.push(...Y[i], radOf(a.el), ...c); });
    const bond = (p, q, r, c) => bd.push(...p, ...q, r, 0, 0, 0, ...c);
    for (const [i, j, order] of data.bonds || []) {
      if (hidden(i) || hidden(j)) continue;
      const mark = state.marks && torsionBonds.has(i < j ? i + '_' + j : j + '_' + i);
      const d = norm(sub(Y[j], Y[i])), up = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], s = norm(cross(up, d));
      const arom = order > 1 && order < 2;                 // aromatic / delocalised (1.5): a full strand and a thin one
      const n = order >= 3 ? 3 : order > 1 ? 2 : 1, step = n === 1 ? 0 : 0.17, r0 = n === 1 ? BOND_R : BOND_R * 0.72;
      for (let k = 0; k < n; k++) {
        const o = (k - (n - 1) / 2) * step, p = Y[i].map((x, m) => x + s[m] * o), q = Y[j].map((x, m) => x + s[m] * o);
        const r = arom && k === 1 ? r0 * 0.45 : r0;
        if (mark) bond(p, q, r * 1.45, HILITE);
        else { const mid = p.map((x, m) => (x + q[m]) / 2); bond(p, mid, r, colOf(A[i].el)); bond(mid, q, r, colOf(A[j].el)); }
      }
    }
    nA = at.length / 7; nB = bd.length / 13;
    gl.bindBuffer(gl.ARRAY_BUFFER, aB); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(at), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, bB); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bd), gl.DYNAMIC_DRAW);
  }

  const FOV = 32 * Math.PI / 180;
  let W = 1, H = 1, dpr = 1, dirty = true, raf = 0, dead = false, lost = false;
  const rot = () => {                       // the view's rotation (column-major 3x3): about y by ry, then about x by rx
    const cx = Math.cos(state.rx), sx = Math.sin(state.rx), cy = Math.cos(state.ry), sy = Math.sin(state.ry);
    return new Float32Array([cy, sx * sy, -cx * sy, 0, cx, sx, sy, -sx * cy, cx * cy]);
  };
  const dist = () => radius / Math.sin(FOV / 2) * 0.9 / state.zoom;
  const proj = () => { const f = 1 / Math.tan(FOV / 2), asp = W / H, n = 0.5, fa = 200;
    return new Float32Array([f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]); };
  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = canvas.getBoundingClientRect(); W = Math.max(2, Math.round(r.width * dpr)); H = Math.max(2, Math.round(r.height * dpr));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = over.width = W; canvas.height = over.height = H; }
    dirty = true; schedule();
  }
  function project(i) {                     // the atom's position on the overlay (device px) and its depth
    const R = rot(), p = Y[i], d = dist(), e = [R[0] * p[0] + R[3] * p[1] + R[6] * p[2] + state.px, R[1] * p[0] + R[4] * p[1] + R[7] * p[2] + state.py, R[2] * p[0] + R[5] * p[1] + R[8] * p[2] - d];
    const f = 1 / Math.tan(FOV / 2);
    return [(e[0] * f / (W / H) / -e[2] * 0.5 + 0.5) * W, (0.5 - e[1] * f / -e[2] * 0.5) * H, -e[2]];
  }
  function draw() {
    raf = 0; if (dead || lost) return;
    if (!host.isConnected) { dispose(); return; }      // the page left the job: its context goes now (a browser keeps few)
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    const R = rot(), P = proj(), d = dist();
    for (const [p, vao, n, nInst, cnt] of [[pa, vaoA, sph.i.length, nA], [pb, vaoB, cyl.i.length, nB]]) {
      if (!nInst) continue;
      gl.useProgram(p); gl.uniformMatrix3fv(gl.getUniformLocation(p, 'R'), false, R); gl.uniform3f(gl.getUniformLocation(p, 'T'), state.px, state.py, -d);
      gl.uniformMatrix4fv(gl.getUniformLocation(p, 'P'), false, P); gl.uniform2f(gl.getUniformLocation(p, 'dz'), d - radius, d + radius);
      gl.bindVertexArray(vao); gl.drawElementsInstanced(gl.TRIANGLES, n, gl.UNSIGNED_SHORT, 0, nInst);
    }
    gl.bindVertexArray(null);
    state.frames++;
    label();
  }
  const schedule = () => { if (!raf && !dead && !lost) raf = requestAnimationFrame(draw); };
  // a lost context (too many open, a driver reset): asked back (preventDefault), and everything made again when the
  // browser restores it - else the view stayed blank until the compound was chosen again
  const onLost = e => { if (dead) return; e.preventDefault(); lost = true; cancelAnimationFrame(raf); raf = 0; };
  const onRestored = () => { if (dead) return; lost = false; setup(); rebuild(); dirty = true; schedule(); };
  canvas.addEventListener('webglcontextlost', onLost);
  canvas.addEventListener('webglcontextrestored', onRestored);
  const ctx = over.getContext('2d');
  let hover = -1;
  function label() {
    ctx.clearRect(0, 0, W, H);
    const css = getComputedStyle(host), ink = css.color || '#ddd';
    ctx.font = `${Math.round(12 * dpr)}px sans-serif`; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round'; ctx.lineWidth = 3 * dpr;
    const one = (i, big) => { const [x, y] = project(i); const t = A[i].name;
      ctx.strokeStyle = 'rgba(0,0,0,0.65)'; ctx.fillStyle = big ? '#fff' : ink; ctx.strokeText(t, x + 9 * dpr, y - 9 * dpr); ctx.fillText(t, x + 9 * dpr, y - 9 * dpr); };
    if (state.labels) A.forEach((_, i) => { if (!hidden(i)) one(i, false); });
    if (hover >= 0 && !hidden(hover)) one(hover, true);
  }
  function atomAt(cx, cy) {                 // the nearest shown atom to a pointer (CSS px) within its radius or 12 px; the front one on a tie
    let best = -1, bd = 1e9;
    A.forEach((a, i) => { if (hidden(i)) return; const [x, y, z] = project(i), dd = Math.hypot(x / dpr - cx, y / dpr - cy);
      const lim = Math.max(12, radOf(a.el) * (H / dpr) / (2 * Math.tan(FOV / 2) * z) * 1.1);
      if (dd <= lim && z + dd * 0.05 < bd) { bd = z + dd * 0.05; best = i; } });
    return best;
  }
  let drag = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); drag = {x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey}; });
  canvas.addEventListener('pointerup', e => { drag = null; try { canvas.releasePointerCapture(e.pointerId); } catch (_) {} });
  canvas.addEventListener('pointermove', e => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) { const k = 2 * dist() * Math.tan(FOV / 2) / Math.max(1, canvas.getBoundingClientRect().height); state.px += dx * k; state.py -= dy * k; }
      else { state.ry += dx * 0.01; state.rx += dy * 0.01; }
      dirty = true; schedule(); return;
    }
    const r = canvas.getBoundingClientRect(), h = atomAt(e.clientX - r.left, e.clientY - r.top);
    if (h !== hover) { hover = h; canvas.style.cursor = h >= 0 ? 'pointer' : 'grab'; label(); }
  });
  canvas.addEventListener('pointerleave', () => { if (hover >= 0) { hover = -1; label(); } });
  canvas.addEventListener('wheel', e => { e.preventDefault(); state.zoom = Math.max(0.3, Math.min(8, state.zoom * Math.exp(-e.deltaY * 0.0012))); dirty = true; schedule(); }, {passive: false});
  canvas.addEventListener('dblclick', () => reset());
  function reset() { Object.assign(state, {rx: 0, ry: 0, zoom: 1, px: 0, py: 0}); dirty = true; schedule(); }
  const btn = (label_, key, title) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = label_; b.title = title; b.dataset.lv = key;
    b.className = 'ligv-b' + (state[key] ? ' on' : ''); b.onclick = () => { state[key] = !state[key]; b.classList.toggle('on', state[key]); rebuild(); dirty = true; schedule(); }; return b; };
  const rb = document.createElement('button'); rb.type = 'button'; rb.textContent = 'Reset view'; rb.className = 'ligv-b'; rb.dataset.lv = 'reset'; rb.title = 'the view as it opened (double-click the molecule too)'; rb.onclick = reset;
  bar.append(btn('Hydrogens', 'h', 'show the hydrogens'), btn('Atom names', 'labels', 'write every atom\'s name (hovering an atom names it anyway)'),
    btn('Restraints', 'marks', 'orange: the bonds a torsion restraint turns about; magenta: a centre whose hand the dictionary restrains'), rb);
  const ro = new ResizeObserver(resize); ro.observe(canvas);
  rebuild(); resize();
  host._lv = {state, atomCount: () => nA, bondCount: () => nB, frames: () => state.frames, hover: i => { hover = i; label(); }, atomAt,
    redrawNow: () => { cancelAnimationFrame(raf); draw(); }};
  function dispose() { if (dead) return; dead = true; canvas.removeEventListener('webglcontextlost', onLost); canvas.removeEventListener('webglcontextrestored', onRestored); ro.disconnect(); cancelAnimationFrame(raf); const x = gl.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); }
  return {state, dispose};
}
window.CelerisLigView = {mount};
})();
