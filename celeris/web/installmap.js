// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"use strict";
// The installer's picture (install.js): the potassium channel KcsA (PDB 1BL8) drawn as a density map computed here, at
// load, from its atoms (installmap.bin, written by scripts/make_installer_map.py). The map is made at four resolutions;
// the page blends from the coarsest to the finest as the installation goes on, and the mouse turns it. The parts without
// a page (read, build, rotation, drag) are exported for tests in node.
const InstallMap = (() => {
  const LEVELS = [[0.6, 1.0], [1.2, 2.6], [2.4, 4.8], [4.8, 9.0]];     // voxel (Å) and Gaussian sigma (Å) of each level
  const MARGIN = 9;                                                    // Å of empty map around the atoms
  const LOWEST = 0.7;                                                  // the lowest contour drawn (1 = the shared level)
  const VOLUME = 11;                                                   // Å^3 per atom inside the shared level
  const PARTS = 4;                                                     // chains, one colour each

  // ------------------------------------------------------------------------------------------- the atoms
  // installmap.bin: the number of atoms (uint16), x, y, z of each (int16, 1/50 Å), one byte each: chain * 16 + how far
  // from the main chain (0 main chain, 1 CB, 2 CG ...). Side chains weigh less, more so further out, as in a real map.
  function read(bytes) {
    const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), n = v.getUint16(0, true), out = new Float32Array(5 * n);
    if (bytes.byteLength !== 2 + 7 * n) throw new Error("installmap.bin: " + bytes.byteLength + " bytes for " + n + " atoms");
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < 3; a++) out[5 * i + a] = v.getInt16(2 + 6 * i + 2 * a, true) / 50;
      const f = bytes[2 + 6 * n + i], depth = f & 15;
      out[5 * i + 3] = Math.min(PARTS - 1, f >> 4);
      out[5 * i + 4] = depth ? Math.max(.4, .95 - .12 * depth) : 1;
    }
    return out;                                                       // x, y, z, chain, weight
  }

  // ------------------------------------------------------------------------------------------- the maps
  // Each level is the atoms' Gaussians at its sigma, scaled so that 1 encloses the same volume in every level: one
  // contour shows a blob that turns into helices. near: how far the nearest atom is (Å, 2.4 Å cells), for skipping
  // empty space; hue: each chain's share (1.2 Å cells), for colour.
  function build(atoms) {
    const xyz = Float32Array.from(atoms), n = xyz.length / 5, lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], xyz[5 * i + a]); hi[a] = Math.max(hi[a], xyz[5 * i + a]); }
    const coarse = LEVELS[LEVELS.length - 1][0];
    const dims0 = [0, 1, 2].map(a => Math.ceil((hi[a] - lo[a] + 2 * MARGIN) / coarse) * Math.round(coarse / LEVELS[0][0]));
    const box = dims0.map(d => d * LEVELS[0][0]), mid = [0, 1, 2].map(a => (lo[a] + hi[a]) / 2);
    for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) xyz[5 * i + a] -= mid[a];
    const extent = [0, 0];                                           // how far atoms reach from the vertical axis, and up or down
    for (let i = 0; i < n; i++) { extent[0] = Math.max(extent[0], Math.hypot(xyz[5 * i], xyz[5 * i + 2])); extent[1] = Math.max(extent[1], Math.abs(xyz[5 * i + 1])); }
    // splat(v, dims, vox, sigma, cut, chain): each atom's Gaussian added to the voxels within cut sigmas
    function splat(dims, vox, sigma, cut, only) {
      const v = new Float32Array(dims[0] * dims[1] * dims[2]), r = Math.ceil(cut * sigma / vox), g = [[], [], []], i0 = [0, 0, 0];
      for (let i = 0; i < n; i++) {
        if (only !== undefined && xyz[5 * i + 3] !== only) continue;
        for (let a = 0; a < 3; a++) {
          const f = (xyz[5 * i + a] + box[a] / 2) / vox - .5;
          i0[a] = Math.round(f) - r;
          for (let k = 0; k <= 2 * r; k++) { const d = (i0[a] + k - f) * vox; g[a][k] = Math.exp(-d * d / (2 * sigma * sigma)); }
        }
        for (let z = Math.max(0, i0[2]); z <= Math.min(dims[2] - 1, i0[2] + 2 * r); z++)
          for (let y = Math.max(0, i0[1]); y <= Math.min(dims[1] - 1, i0[1] + 2 * r); y++) {
            const w = xyz[5 * i + 4] * g[2][z - i0[2]] * g[1][y - i0[1]], row = (z * dims[1] + y) * dims[0];
            for (let x = Math.max(0, i0[0]); x <= Math.min(dims[0] - 1, i0[0] + 2 * r); x++) v[row + x] += w * g[0][x - i0[0]];
          }
      }
      return v;
    }
    function above(v, count) {                                       // the value with count voxels above it
      let max = 0;
      for (const x of v) max = Math.max(max, x);
      const bins = new Uint32Array(4096);
      for (const x of v) bins[Math.min(4095, Math.floor(x / max * 4096))]++;
      let s = 0, b = 4095;
      for (; b > 0 && s + bins[b] < count; b--) s += bins[b];
      return (b + 1 - (count - s) / Math.max(1, bins[b])) / 4096 * max;
    }
    const levels = LEVELS.map(([vox, sigma], l) => {
      const dims = dims0.map(d => Math.round(d * LEVELS[0][0] / vox)), v = splat(dims, vox, sigma, 3.2);
      const t = above(v, VOLUME * n / vox ** 3);
      for (let i = 0; i < v.length; i++) v[i] /= t;
      return { dims, vox, sigma, data: v };
    });
    // near: the distance to the nearest atom, at the cells' centres (at most 24 Å)
    const nd = levels[2].dims, nv = levels[2].vox, near = new Float32Array(nd[0] * nd[1] * nd[2]).fill(24), r = Math.ceil(24 / nv);
    for (let i = 0; i < n; i++) {
      const f = [0, 1, 2].map(a => (xyz[5 * i + a] + box[a] / 2) / nv - .5), c = f.map(Math.round);
      for (let z = Math.max(0, c[2] - r); z <= Math.min(nd[2] - 1, c[2] + r); z++)
        for (let y = Math.max(0, c[1] - r); y <= Math.min(nd[1] - 1, c[1] + r); y++)
          for (let x = Math.max(0, c[0] - r); x <= Math.min(nd[0] - 1, c[0] + r); x++) {
            const d = nv * Math.sqrt((x - f[0]) ** 2 + (y - f[1]) ** 2 + (z - f[2]) ** 2), k = (z * nd[1] + y) * nd[0] + x;
            if (d < near[k]) near[k] = d;
          }
    }
    // reach: per level, how far from an atom its lowest contour can lie, as the shader sees both grids: a voxel's value
    // and a cell's distance are exact at their centres; between them, each may be off by a voxel's or a cell's diagonal
    const reach = levels.map(({ dims, vox, data }) => {
      let m = 0;
      for (let z = 0, i = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++, i++) {
        if (data[i] < LOWEST) continue;
        const px = (x + .5) * vox, py = (y + .5) * vox, pz = (z + .5) * vox;
        const cx = Math.min(nd[0] - 1, Math.floor(px / nv)), cy = Math.min(nd[1] - 1, Math.floor(py / nv)), cz = Math.min(nd[2] - 1, Math.floor(pz / nv));
        m = Math.max(m, near[(cz * nd[1] + cy) * nd[0] + cx] + Math.sqrt((px - (cx + .5) * nv) ** 2 + (py - (cy + .5) * nv) ** 2 + (pz - (cz + .5) * nv) ** 2));
      }
      return m + Math.sqrt(3) * (vox + nv) + .05;
    });
    const hd = levels[1].dims, parts = [0, 1, 2, 3].map(k => splat(hd, levels[1].vox, 2.0, 4, k)), hue = new Uint8Array(hd[0] * hd[1] * hd[2] * 4);
    for (let i = 0; i < hue.length / 4; i++) {
      const s = parts[0][i] + parts[1][i] + parts[2][i] + parts[3][i];
      for (let k = 0; k < 4; k++) hue[4 * i + k] = s > 1e-12 ? Math.round(255 * parts[k][i] / s) : k ? 0 : 255;
    }
    // edge: the largest value on the box's faces (no contour drawn may reach them)
    const edge = levels.map(({ dims, data }) => {
      let m = 0;
      for (let z = 0, i = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++, i++)
        if (!x || !y || !z || x === dims[0] - 1 || y === dims[1] - 1 || z === dims[2] - 1) m = Math.max(m, data[i]);
      return m;
    });
    return { atoms: n, box, levels, near: { dims: nd, data: near }, hue: { dims: hd, data: hue }, reach, edge, extent };
  }

  // ------------------------------------------------------------------------------------------- turning
  // The view turns the object about its own vertical axis (yaw), then tips it toward the viewer (pitch). rotation() maps
  // the object into the view: x right, y up, z toward the viewer. A drag moves the near surface with the hand.
  function rotation(yaw, pitch) {                                     // 3 x 3, row by row
    const c = Math.cos(yaw), s = Math.sin(yaw), cb = Math.cos(pitch), sb = Math.sin(pitch);
    return [c, 0, s, sb * s, cb, -sb * c, -cb * s, sb, cb * c];
  }
  const TURN = .009;                                                  // radians per pixel of drag
  function drag(view, dx, dy) {                                       // dx right, dy down (screen pixels)
    view.yaw += dx * TURN;
    view.pitch = Math.max(-1.35, Math.min(1.35, view.pitch + dy * TURN));
  }

  // ------------------------------------------------------------------------------------------- drawing
  const FRAG = `#version 300 es
precision highp float; precision highp sampler3D;
uniform sampler3D m0, m1, m2, m3, near; uniform mediump sampler3D hue;
uniform mat3 toObj; uniform vec2 res, jit; uniform vec3 box, C0, C1, C2, C3, bg; uniform vec4 reach;
uniform float zoom, lod, ISO, seed;
out vec4 c;
const float D = 220.;                                     // the eye, Å from the centre
float at(vec3 p) {
  vec3 u = p / box + .5;
  if (lod < 1.) return mix(textureLod(m0, u, 0.).r, textureLod(m1, u, 0.).r, lod);
  if (lod < 2.) return mix(textureLod(m1, u, 0.).r, textureLod(m2, u, 0.).r, lod - 1.);
  return mix(textureLod(m2, u, 0.).r, textureLod(m3, u, 0.).r, lod - 2.);
}
void main() {
  vec2 s = (gl_FragCoord.xy + jit - .5 * res) * zoom;
  vec3 ro = toObj * vec3(0., 0., D), rd = toObj * normalize(vec3(s, -D));
  vec3 inv = 1. / (rd + 1e-7), t0 = (-.5 * box - ro) * inv, t1 = (.5 * box - ro) * inv, lo = min(t0, t1), hi = max(t0, t1);
  float t = max(max(lo.x, lo.y), lo.z), end = min(min(hi.x, hi.y), hi.z);
  c = vec4(0.);
  if (t >= end) return;
  float dt = mix(.28, .9, lod / 3.);
  float r = lod < 1. ? max(reach.x, reach.y) : lod < 2. ? max(reach.y, reach.z) : max(reach.z, reach.w);
  t += dt * fract(52.9829189 * fract(dot(gl_FragCoord.xy + seed * vec2(5.588, 3.31), vec2(.06711056, .00583715))));
  float before = t;
  bool hit = false;
  for (int i = 0; i < 260 && t < end; i++) {
    vec3 p = ro + rd * t;
    float free = textureLod(near, p / box + .5, 0.).r - r;            // no contour nearer than this
    if (free > dt) { before = t; t += free; continue; }
    if (at(p) > ISO) { hit = true; break; }
    before = t; t += dt;
  }
  if (!hit) return;
  float a = before, z = t;
  for (int i = 0; i < 7; i++) { float m = .5 * (a + z); if (at(ro + rd * m) > ISO) z = m; else a = m; }
  vec3 p = ro + rd * z;
  float e = mix(.6, 3.2, lod / 3.);
  vec3 n = -normalize(vec3(at(p + vec3(e, 0, 0)) - at(p - vec3(e, 0, 0)), at(p + vec3(0, e, 0)) - at(p - vec3(0, e, 0)),
                           at(p + vec3(0, 0, e)) - at(p - vec3(0, 0, e))) + 1e-7);
  vec3 v = -rd, key = toObj * normalize(vec3(-.45, .8, .55)), fill = toObj * normalize(vec3(.75, -.3, .5));
  // soft shadow: the map between this place and the key light
  float sh = 1., st = mix(.7, 2.2, lod / 3.);
  for (int i = 1; i <= 12; i++) {
    float q = at(p + n * .35 + key * (st * float(i)));
    sh = min(sh, 1. - smoothstep(ISO * .55, ISO * 1.05, q) * (1. - .045 * float(i)));
  }
  // ambient occlusion: how much map is around this place, at two widths
  vec3 u = p / box + .5;
  float ao = textureLod(m2, (p + n * 2.4) / box + .5, 0.).r * .55 + textureLod(m3, (p + n * 5.5) / box + .5, 0.).r * .45;
  ao = 1. - smoothstep(.25, 1.25, ao);
  ao *= mix(.4, 1., smoothstep(ISO * .4, ISO * 1.1, ISO * 2. - at(p + n * 1.1)));     // a crevice
  vec4 w = pow(textureLod(hue, u, 0.), vec4(3.));
  vec3 base = (w.r * C0 + w.g * C1 + w.b * C2 + w.a * C3) / max(w.r + w.g + w.b + w.a, 1e-3);
  base = mix(base, mix(C0, vec3(.55), .35), smoothstep(.6, 2.4, lod));                  // one colour while it is a blob
  float kd = max(dot(n, key), 0.) * mix(.18, 1., sh), fd = max(dot(n, fill), 0.) * .28, rim = pow(1. - max(dot(n, v), 0.), 3.);
  base = mix(base, vec3(1.), .12);
  vec3 col = base * (kd * 1.1 + fd * .8 + .16 * (.5 + .5 * n.y) + .06) * mix(.25, 1., ao)
           + vec3(.9, .97, 1.) * pow(max(dot(n, normalize(key + v)), 0.), 36.) * .22 * sh
           + base * rim * .35 * ao;
  col = mix(bg, col, exp(-max(0., z - D + 8.) * .028));                                // the far side sinks into the dark
  c = vec4(pow(clamp(col, 0., 1.), vec3(1. / 2.2)), 1.);
}`;
  const SHOW = `#version 300 es
precision highp float; uniform sampler2D img; uniform vec2 size; out vec4 c;
void main() { c = texture(img, gl_FragCoord.xy / size); }`;
  const VERT = "#version 300 es\nvoid main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0., 1.); }";
  const COLOURS = ["#3CCFE0", "#c39bea", "#d9c47a", "#ee9cb6"];                  // the dashboard's data colour and chain colours
  const linear = h => [1, 3, 5].map(i => Math.pow(parseInt(h.slice(i, i + 2), 16) / 255, 2.2));

  // start(canvas, the bytes of installmap.bin, map): draws until the page goes; map.target: 0 a blob ... 1 sharp
  function start(cv, bytes, map = { target: 0 }) {
    const gl = cv.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: true, powerPreference: "low-power" });
    if (!gl) return null;
    let M = build(read(bytes));
    const program = frag => {
      const p = gl.createProgram();
      for (const [kind, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, frag]]) {
        const s = gl.createShader(kind);
        gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    };
    const march = program(FRAG), show = program(SHOW);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.useProgram(march);
    const tex3 = (unit, name, dims, fmt, type, data) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_3D, gl.createTexture());
      gl.texImage3D(gl.TEXTURE_3D, 0, fmt, dims[0], dims[1], dims[2], 0, fmt === gl.RGBA8 ? gl.RGBA : gl.RED, type, data);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
        [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_3D, k, v);
      gl.uniform1i(gl.getUniformLocation(march, name), unit);
    };
    M.levels.forEach((l, i) => tex3(i, "m" + i, l.dims, gl.R16F, gl.FLOAT, l.data));
    tex3(4, "near", M.near.dims, gl.R16F, gl.FLOAT, M.near.data);
    tex3(5, "hue", M.hue.dims, gl.RGBA8, gl.UNSIGNED_BYTE, M.hue.data);
    const u = (p, k) => gl.getUniformLocation(p, k);
    gl.uniform3fv(u(march, "box"), M.box);
    gl.uniform4fv(u(march, "reach"), M.reach);
    COLOURS.forEach((h, i) => gl.uniform3fv(u(march, "C" + i), linear(h)));
    gl.uniform3fv(u(march, "bg"), linear("#0E1014"));
    gl.useProgram(show);
    gl.uniform1i(u(show, "img"), 6);
    gl.bindVertexArray(gl.createVertexArray());
    // the picture is drawn into a larger image, which is averaged down: smooth outlines (and, while the view stands
    // still, eight more pictures each a fraction of a pixel aside are averaged in)
    let half = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
    const img = gl.createTexture(), fb = gl.createFramebuffer();
    gl.activeTexture(gl.TEXTURE6);
    gl.bindTexture(gl.TEXTURE_2D, img);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);

    map.now = 0;
    const extent = M.extent;
    M = null;                                                         // (the grids are on the graphics chip now)
    const view = { yaw: .6, pitch: .32 }, spin = { yaw: .14, pitch: 0 };
    const still = matchMedia("(prefers-reduced-motion: reduce)");
    let held = null, before = 0, slow = 0, scale = 1, drawn = "", frames = 0, iw = 0, ih = 0, running = false;
    const next = () => { running = true; requestAnimationFrame(frame); };
    const wake = () => { if (!running) { before = 0; next(); } };
    const stop = () => { spin.yaw = spin.pitch = 0; };
    cv.onpointerdown = e => {
      if (held) return;                                               // (one hand at a time)
      held = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now() };
      stop(); cv.setPointerCapture(e.pointerId); wake();
    };
    cv.onpointermove = e => {
      if (!held || e.pointerId !== held.id) return;
      const dx = e.clientX - held.x, dy = e.clientY - held.y, now = performance.now(), dt = Math.max(8, now - held.t) / 1000, k = Math.min(1, dt / .05);
      drag(view, dx, dy);
      spin.yaw += (dx * TURN / dt - spin.yaw) * k;                    // the hand's speed, smoothed over about 50 ms
      spin.pitch += (dy * TURN / dt - spin.pitch) * k;
      held = { id: held.id, x: e.clientX, y: e.clientY, t: now };
      wake();
    };
    cv.onpointerup = e => {
      if (!held || e.pointerId !== held.id) return;
      if (still.matches || performance.now() - held.t > 90) stop();  // let go still (or no motion wanted): it stays
      held = null;
    };
    cv.onpointercancel = cv.onlostpointercapture = e => { if (held && e.pointerId === held.id) { stop(); held = null; } };
    // drawing resumes on anything that changes the picture
    map.wake = wake;
    new ResizeObserver(wake).observe(cv);
    document.addEventListener("visibilitychange", wake);
    still.addEventListener("change", wake);
    function frame(t) {
      running = false;
      if (document.hidden) return;                                    // (a hidden page draws nothing; shown again, it wakes)
      const dt = before ? Math.min(.1, (t - before) / 1000) : .033;
      if (dt < .03) return next();                                    // about 30 pictures a second: this computer is busy installing
      slow = dt > .075 ? slow + 1 : Math.max(0, slow - 1);
      if (slow > 12 && scale > .3) { scale *= .75; slow = 0; }        // a slow graphics chip draws fewer pixels
      before = t;
      if (still.matches && !held) stop();                             // no motion wanted: it turns only while dragged
      if (!held) {                                                    // thrown: slows down to the gentle turn (none if still)
        const auto = still.matches ? 0 : .14 * (spin.yaw < 0 ? -1 : 1);
        view.yaw += spin.yaw * dt;
        view.pitch = Math.max(-1.35, Math.min(1.35, view.pitch + spin.pitch * dt));
        spin.yaw = auto + (spin.yaw - auto) * Math.exp(-dt / .9);
        spin.pitch *= Math.exp(-dt / .5);
        if (!still.matches) view.pitch += (.32 - view.pitch) * (1 - Math.exp(-dt / 5));      // and slowly levels out again
      }
      map.now += (map.target - map.now) * (still.matches ? 1 : 1 - Math.exp(-dt * 1.6));
      if (Math.abs(map.target - map.now) < 1e-4) map.now = map.target;
      const dpr = devicePixelRatio || 1, w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
      if (!w || !h) return next();
      const most = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      const q = Math.min(Math.min(2, Math.max(1, 2 / dpr)) * scale, most / w, most / h), W = Math.round(w * q), H = Math.round(h * q);
      const key = [W, H, view.yaw.toFixed(4), view.pitch.toFixed(4), map.now.toFixed(4)].join();
      if (key !== drawn) { drawn = key; frames = 0; }
      else if (frames >= 9) return;                                  // still: done after nine pictures, until something changes
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      if (iw !== W || ih !== H) {
        gl.activeTexture(gl.TEXTURE6);
        gl.texImage2D(gl.TEXTURE_2D, 0, half ? gl.RGBA16F : gl.RGBA8, W, H, 0, gl.RGBA, half ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, img, 0);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          if (half) half = null;                                       // (no half-float image here: 8 bits next time)
          else scale *= .5;                                            // (too large: smaller next time)
          return next();
        }
        iw = W; ih = H;
      }
      gl.useProgram(march);
      gl.viewport(0, 0, W, H);
      const R = rotation(view.yaw, view.pitch);
      gl.uniformMatrix3fv(u(march, "toObj"), false, R);                // (rows of R as columns: its transpose, view to object)
      gl.uniform2f(u(march, "res"), W, H);
      const j = frames ? [(frames * .7548777) % 1 - .5, (frames * .5698403) % 1 - .5] : [0, 0];
      gl.uniform2f(u(march, "jit"), j[0], j[1]);
      gl.uniform1f(u(march, "seed"), frames);
      // the whole molecule in view whatever the turn: Å per pixel from its largest width and the image's shape
      const rx = extent[0] + 3, ry = extent[1] + 3;
      gl.uniform1f(u(march, "zoom"), Math.max(rx / (.47 * W), Math.hypot(ry, rx * Math.abs(Math.sin(view.pitch))) / (.45 * H)));
      gl.uniform1f(u(march, "lod"), 2.7 * Math.pow(1 - map.now, 1.2));
      gl.uniform1f(u(march, "ISO"), .92 + 1.1 * map.now * map.now);   // the sharp map is contoured higher: side chains stand out
      if (frames) { gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, 1 / (frames + 1)); gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA); }
      else gl.disable(gl.BLEND);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.disable(gl.BLEND);
      frames++;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(show);
      gl.viewport(0, 0, w, h);
      gl.uniform2f(u(show, "size"), w, h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      next();
    }
    wake();
    return map;
  }
  return { read, build, rotation, drag, start, LEVELS, LOWEST };
})();
if (typeof module !== "undefined") module.exports = InstallMap;
