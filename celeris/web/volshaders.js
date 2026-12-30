// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 2 of volume.js: the interactive renderer's shaders and what is made with them.
// The lights' uniforms, the field of several maps (FIELD), the vertex shader, the mesh lines (their shaders, the
// marching-cubes lines of a map and their budget), ambient occlusion (AO_GLSL), the colour maps (PAL_STOPS, RAMPS),
// the surface's ray-march shader (FS) and the occupancy volume's (FS_OCC, FS_OMIP).
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {GRAPHICS_DEFAULTS} = VP;
  const LIGHT_GLSL = `
  uniform vec3 keyDir; uniform vec4 lightParams; uniform float aoStrength; uniform float shadowStrength;
  uniform float shadowSoftness; uniform int aoSteps; uniform bool customLight;
  `;
  function graphicsUniforms(gl, U, g, budget) {
    const a = g.azimuth * Math.PI / 180, e = g.elevation * Math.PI / 180;
    gl.uniform3f(U('keyDir'), Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e));
    gl.uniform4f(U('lightParams'), g.ambient, g.key, g.specular, g.quality === 'fast' ? 0 : 1);
    gl.uniform1f(U('aoStrength'), g.ao); gl.uniform1f(U('shadowStrength'), g.shadow);
    gl.uniform1f(U('shadowSoftness'), g.softness); gl.uniform1i(U('aoSteps'), budget.aoSteps);
    gl.uniform1i(U('customLight'), g.azimuth !== GRAPHICS_DEFAULTS.azimuth || g.elevation !== GRAPHICS_DEFAULTS.elevation);
    gl.uniform1i(U('cones'), budget.cones); gl.uniform1i(U('shSteps'), budget.shadowSteps);
  }
  const FIELD = `
  uniform int nmap; uniform int mmode;          // nmap 0: one map (vol); mmode 0 the maps' union, 1 morph, 2 difference
  uniform vec4 lv0; uniform vec4 lv1; uniform vec4 on0; uniform vec4 on1;
  uniform vec4 wa0; uniform vec4 wa1; uniform vec4 wb0; uniform vec4 wb1; uniform float mt;
  uniform vec4 lw0; uniform vec4 lw1; uniform float lc;   // mmode 3 (linear): density = channels . weights + constant
  float fieldv(vec4 a, vec4 b) {
    if (mmode == 3) return 0.5 + dot(a, lw0) + dot(b, lw1) + lc;
    if (mmode == 1) {
      float va = dot(a, wa0) + dot(b, wa1), vb = dot(a, wb0) + dot(b, wb1);
      float la = dot(lv0, wa0) + dot(lv1, wa1), lb = dot(lv0, wb0) + dot(lv1, wb1);
      return 0.5 + mix(va, vb, mt) - mix(la, lb, mt);
    }
    vec4 ea = a - lv0 - (1.0 - on0) * 2.0, eb = b - lv1 - (1.0 - on1) * 2.0;
    if (mmode == 2) ea.x = -2.0;
    return 0.5 + max(max(max(ea.x, ea.y), max(ea.z, ea.w)), max(max(eb.x, eb.y), max(eb.z, eb.w)));
  }
  int fieldc(vec4 a, vec4 b) {                  // the map most above its level
    if (mmode == 3) return 0;
    vec4 ea = a - lv0 - (1.0 - on0) * 2.0, eb = b - lv1 - (1.0 - on1) * 2.0;
    if (mmode == 2) ea.x = -2.0;
    int k = 0; float m = ea.x;
    if (ea.y > m) { m = ea.y; k = 1; } if (ea.z > m) { m = ea.z; k = 2; } if (ea.w > m) { m = ea.w; k = 3; }
    if (eb.x > m) { m = eb.x; k = 4; } if (eb.y > m) { m = eb.y; k = 5; } if (eb.z > m) { m = eb.z; k = 6; }
    if (eb.w > m) { k = 7; }
    return k;
  }`;
  // a motion's frames (loadFrames / setFrame): one layer of (1 - t) frame a + t frame b (channels ca, cb of two RGBA
  // textures of the frames payload, one quantisation for all) into the R8 map texture
  const FS_MIX = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D fa; uniform sampler3D fb; uniform vec4 ca; uniform vec4 cb; uniform float t; uniform int layer;
  out vec4 o;
  void main() {
    ivec3 p = ivec3(ivec2(gl_FragCoord.xy), layer);
    o = vec4(mix(dot(texelFetch(fa, p, 0), ca), dot(texelFetch(fb, p, 0), cb), t), 0.0, 0.0, 1.0);
  }`;
  const VS = `#version 300 es
  in vec2 p; out vec2 uv; void main() { uv = p; gl_Position = vec4(p, 0.0, 1.0); }`;
  // The map's mesh as lines: the edges of its isosurface's triangles or its contours on the grid planes (mapmesh.js
  // extract on the shown grid at the level, in the page's mesh style - meshStyleFor), each a screen-space quad of ~1.4 px with a soft edge, nearest line
  // on top, into a layer of its own that the screen pass lays over the picture - regular or path traced alike (the tracer draws no map then). Lines
  // on the voxel planes crossed by the ray (the mesh before) drew smeared straight segments wherever a plane lay along
  // the line of sight, and leaving those planes out left holes; the extracted lines have neither: a
  // line is a line in 3D, ~1.4 px wide from every direction. modelview.js draws its model scenes' mesh the same way.
  // a segment in eye space (a, b: z < 0 in front) clipped to the near plane z = -zn and extruded to a screen quad of
  // half width hw px (corner: x 0 / 1 along it, y -1 / 1 across); a segment wholly behind: off screen. Shared by
  // VS_MLINE and modelview.js VS_LINE (a segment with one end behind the eye was dropped whole: close views inside a map)
  const LINE_QUAD_GLSL = `
  vec4 lineQuad(vec3 a, vec3 b, vec2 corner, float zn, float focal, float aspect, float zA, float zB, vec2 vpx, float hw, out float vzOut) {
    if (a.z > -zn && b.z > -zn) { vzOut = 0.0; return vec4(2.0, 2.0, 2.0, 1.0); }
    if (a.z > -zn) a = mix(a, b, (a.z + zn) / (a.z - b.z));
    else if (b.z > -zn) b = mix(b, a, (b.z + zn) / (b.z - a.z));
    vec4 ca = vec4(a.x * focal / aspect, a.y * focal, zA * a.z + zB, -a.z), cb = vec4(b.x * focal / aspect, b.y * focal, zA * b.z + zB, -b.z);
    vec2 sa = ca.xy / ca.w * vpx * 0.5, sb = cb.xy / cb.w * vpx * 0.5, d = sb - sa;
    float L = length(d); vec2 dir = L > 1e-6 ? d / L : vec2(1.0, 0.0), nrm = vec2(-dir.y, dir.x);
    vec4 c = mix(ca, cb, corner.x);
    // (each end carried on by the half width less the soft edge: the segments of a contour join without notches)
    c.xy += (nrm * corner.y * hw + dir * (corner.x * 2.0 - 1.0) * max(0.5, hw - 0.5)) / (vpx * 0.5) * c.w;
    vzOut = mix(a.z, b.z, corner.x);
    return c;
  }`;
  // the mesh's front layer only (graphics meshLayers 'front'): a line fragment farther than the map's own nearest
  // surface along its pixel (surfZ: its view depth, FS_SURFZ) by more than zbias is behind that surface - the back
  // layers of a mesh drawn whole (as Coot draws it), which a figure may leave out. Lines on the visible surface pass (they lie on it, up to
  // the marching cubes' linear interpolation: zbias is a voxel and a half). Shared by FS_MLINE and modelview.js FS_LINE
  const MESH_FRONT_GLSL = `
  uniform bool meshFront; uniform highp sampler2D surfZ; uniform float zbias;
  bool behindSurface(float depth) { return meshFront && depth > texelFetch(surfZ, ivec2(gl_FragCoord.xy), 0).r + zbias; }`;
  // the map's nearest surface per pixel as a view depth (a float target; 1e9: none): the ray march's camera, field and
  // level (one map: vol at its iso), a model view's zone (zw, as its densZ) and map radius' sphere (msph)
  const FS_SURFZ = `#version 300 es
  precision highp float; precision highp sampler3D;
  in vec2 uv; out vec4 o;
  uniform sampler3D vol; uniform sampler3D zw; uniform bool useZone; uniform float zero; uniform vec4 msph;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float focal; uniform float aspect;
  uniform vec3 ext; uniform float iso; uniform float steps;
  uniform vec2 dbounds;          // the view depths the lines are drawn within: the raster near plane, a slab / focus cut
  float dens(vec3 p) { vec3 q = p / ext + 0.5; float v = textureLod(vol, q, 0.0).r; if (useZone && v > zero) v = zero + (v - zero) * textureLod(zw, q, 0.0).r; return v; }
  // the first crossing of the level (in or out: a ray that starts inside the density sees the surface it leaves by)
  // within the bounds; a crossing outside the map radius' sphere is no surface (its lines are not drawn either)
  void main() {
    vec3 ro = ctr + rot * vec3(-pan.x, -pan.y, dist);
    vec3 rd = normalize(rot * vec3(uv.x * aspect, uv.y, -focal)), fwd = rot * vec3(0.0, 0.0, -1.0);
    vec3 sd = mix(rd, vec3(1e-8), lessThan(abs(rd), vec3(1e-8)));
    vec3 a = (-ext * 0.5 - ro) / sd, b = (ext * 0.5 - ro) / sd, lo = min(a, b), hi = max(a, b);
    float cf = max(dot(rd, fwd), 1e-4);
    float t0 = max(max(max(lo.x, lo.y), lo.z), dbounds.x / cf), t1 = min(min(min(hi.x, hi.y), hi.z), dbounds.y / cf);
    o = vec4(1e9);
    if (t1 <= t0) return;
    float dt = length(ext) / steps, t = t0;
    bool was = dens(ro + rd * t) >= iso;
    for (int i = 0; i < 8192; i++) {
      float tn = min(t + dt, t1);
      bool now = dens(ro + rd * tn) >= iso;
      if (now != was) {
        float l = t, r = tn;
        for (int k = 0; k < 8; k++) { float m = 0.5 * (l + r); if ((dens(ro + rd * m) >= iso) == was) l = m; else r = m; }
        vec3 p = ro + rd * r;
        if (msph.w <= 0.0 || distance(p, msph.xyz) <= msph.w) { o = vec4(dot(rd * r, fwd)); return; }
        was = now;
      }
      t = tn; if (t >= t1) break;
    }
  }`;
  // p0 / p1: voxels of the shown grid (mapmesh.js extract as it is: no copy), to box units by p * vs + vo; the camera as
  // the ray march's: eye = rot^T (p - ctr) + (pan, -dist)
  const VS_MLINE = `#version 300 es
  precision highp float;
  layout(location = 0) in vec2 corner; layout(location = 1) in vec3 p0; layout(location = 2) in vec3 p1;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float focal; uniform float aspect;
  uniform vec2 vpx; uniform float hw; uniform float zA; uniform float zB; uniform float zn; uniform vec3 vs; uniform vec3 vo;
  out float vz; out float ex;
  ${LINE_QUAD_GLSL}
  vec3 cam(vec3 v) { vec3 c = transpose(rot) * (v * vs + vo - ctr); return vec3(c.x + pan.x, c.y + pan.y, c.z - dist); }
  void main() {
    gl_Position = lineQuad(cam(p0), cam(p1), corner, zn, focal, aspect, zA, zB, vpx, hw, vz);
    ex = corner.y * hw;
  }`;
  const FS_MLINE = `#version 300 es
  precision highp float;
  in float vz; in float ex;
  uniform vec3 col; uniform vec3 bg; uniform float hw; uniform vec2 dspan; uniform float eyeE;
  ${MESH_FRONT_GLSL}
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oz;   // oz: the depth code (as the scene's alpha)
  void main() {
    float a = clamp(hw - abs(ex), 0.0, 1.0);
    if (a <= 0.0) discard;
    if (behindSurface(-vz)) discard;
    float k = clamp((-vz - dspan.x) / max(dspan.y, 1e-4), 0.0, 1.0);     // a depth cue: the far side 40 % toward the
    o = vec4(mix(col, bg, 0.4 * k) * a, a);                              // background (the front layer reads on top)
    oz = vec4(clamp((-vz - eyeE + 1.0) * 0.5, 0.0, 0.99));
    gl_FragDepth = a < 0.5 ? 1.0 : gl_FragCoord.z;     // a line's soft edge never hides another line's core
  }`;
  // the map's lines (mapmesh.js extract, voxels of the shown grid) to box units: p * vs + vo, per axis x, y, z
  function meshBoxOf(shape) {
    const m = Math.max(...shape), N = [shape[2], shape[1], shape[0]];
    return {vs: [1 / m, 1 / m, 1 / m], vo: N.map(n => (0.5 - n / 2) / m)};
  }
  // the most segments a mesh of lines may have (24 bytes each on the CPU and the GPU: 48 MB); more (a whole large map
  // at a low level - 13 M segments, ~1 GB of JS arrays, for a busy 256^3 map): null, the ray-marched mesh draws it
  const MESH_MAX_SEGMENTS = 2000000;
  // a low-end GPU (strips: an Intel renderer, or slow still frames measured): 500 k (12 MB of segments; one Exemplar
  // map's whole-map lines were 1.4 M = 34 MB uploaded on an Arc 140V) - over it, the ray-marched mesh
  const MESH_MAX_SEGMENTS_LOW = 500000;
  // the segment budget in use (window.CelerisVolume.meshMaxSegments / meshMaxSegmentsLowEnd: a page or a test may lower them)
  function meshBudget(low) {
    const C = typeof window !== 'undefined' && window.CelerisVolume, n = (C && C.meshMaxSegments) || MESH_MAX_SEGMENTS;
    return low ? Math.min(n, (C && C.meshMaxSegmentsLowEnd) || MESH_MAX_SEGMENTS_LOW) : n;
  }
  // a line layer's pixels (alpha > 0.5) and of them those whose depth code is beyond `mid` (0.5: the view's centre): the
  // mesh's front layer has none behind a sphere's centre (tests; reads the layer back)
  function lineLayerDepths(gl, fbo, w, h, mid = 0.5) {
    const c = new Uint8Array(4 * w * h), z = new Uint8Array(4 * w * h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, c);
    gl.readBuffer(gl.COLOR_ATTACHMENT1); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, z);
    gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    let lines = 0, behind = 0;
    for (let i = 0; i < w * h; i++) if (c[4 * i + 3] > 127) { lines++; if (z[4 * i] / 255 > mid + 0.02) behind++; }
    return {lines, behind};
  }
  // the GL errors pending, cleared: the last one (NO_ERROR: none)
  function glError(gl) { let e, last = gl.NO_ERROR; while ((e = gl.getError()) !== gl.NO_ERROR) last = e; return last; }
  // segments into an array buffer, checked: false (and the buffer emptied) when the GPU refused them (out of memory)
  function uploadSegments(gl, b, seg, n) {
    glError(gl);
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, n ? seg.subarray(0, 6 * n) : new Float32Array(6), gl.STATIC_DRAW);
    if (glError(gl) === gl.NO_ERROR) return true;
    gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW); glError(gl);
    return false;
  }
  // the shown map's mesh lines: data (shown grid, bytes), shape [z, y, x], iso 0..1 of the byte range -> {seg (shown
  // voxels), n, ms, vs, vo}, or null (no mapmesh.js, no data, over the budget - why.over set -, an allocation failed)
  // (window.CelerisVolume.meshMaxSegments: the budget in use - a page or a test may lower it)
  // style: 'triangles' (the default) | 'grid' (meshStyleFor: the page's setting resolved for this map)
  function meshLinesOf(data, shape, iso, maxSegments = (typeof window !== 'undefined' && window.CelerisVolume && window.CelerisVolume.meshMaxSegments) || MESH_MAX_SEGMENTS, why = {}, style = 'triangles') {
    const M = typeof window !== 'undefined' && window.CelerisMapMesh;
    if (!M || !data) return null;
    let r;
    try { r = M.extract(data, shape, [0, 0, 0], iso * 255, {maxSegments, style}); }
    catch (e) { if (e instanceof RangeError) return null; throw e; }     // (arrays the browser could not allocate)
    if (r.over) { why.over = true; return null; }
    return Object.assign({seg: r.seg, n: r.n, ms: r.ms, style: r.style}, meshBoxOf(shape));
  }
  // the style a viewer's own lines of the whole shown grid are drawn in: the page's setting (mapmesh.js style(), the
  // model pages' Display > Density control), Automatic by the grid's cells (mapmesh.js autoStyle) - a whole map is a
  // large region (more than AUTO.cells: the grid contours) unless it is small. -> {style, setting}; a viewer without
  // mapmesh.js: triangles
  function meshStyleFor(shape) {
    const M = typeof window !== 'undefined' && window.CelerisMapMesh;
    if (!M || !M.autoStyle) return {style: 'triangles', setting: 'triangles'};
    const set = M.style();
    return {style: M.autoStyle(set, shape[0] * shape[1] * shape[2]), setting: M.styleOf(set)};
  }
  // lines made for the same data, level and grid ({cap, ok, n, over}) under a budget now cap: 'same' - kept as they are (a
  // failure: one try; over a budget: over a lower one too; made lines that fit), 'over' - made lines more than cap
  // (released, not made again), 'again' - over a lower budget than cap (made again). A low-end GPU measured (slow stills,
  // the budget lowered) and back does not extract the map again
  // lines made ({src | data, iso, shp | shape}) for the data, level and grid shown now: false - another map, level or grid
  // the threshold being dragged (state.levelLive: when the panel's slider or histogram last moved it; 0: not) -> ms to
  // wait before the map's mesh lines are made again (0: now). An extraction of a 256^3 map took ~0.2 s: made at every
  // step of a drag it held the view near 5 frames a second. Meanwhile the ray-marched mesh is drawn (as over the budget);
  // a level set any other way (typed, a command, undo, a script) and every export get the lines at once
  const MESH_SETTLE_MS = 250;
  function meshSettle(liveAt, now, quiet = MESH_SETTLE_MS) {
    return liveAt > 0 && now - liveAt < quiet ? quiet - (now - liveAt) : 0;
  }
  // (style given: the lines were made in it too - prev.sty; setting given: under that mesh style setting - prev.set)
  function meshFor(prev, data, iso, shape, style, setting) {
    return !!prev && !!data && (prev.src || prev.data) === data && prev.iso === iso && (prev.shp ?? prev.shape) === String(shape)
      && (style === undefined || prev.sty === style) && (setting === undefined || prev.set === setting);
  }
  function meshKeep(prev, cap) {
    if (prev.ok) return prev.n <= cap ? 'same' : 'over';
    return prev.over && cap > prev.cap ? 'again' : 'same';
  }
  // ambient occlusion and shadows by cone tracing the occupancy volume (also modelview.js's); needs occ, ext, ovox, reach,
  // cones, cut, depth, fwd
  const AO_GLSL = `
  ${LIGHT_GLSL}
  float occAt(vec3 p, float lod) {                // filled fraction about p (box units) at a cone width; cut away = empty
    vec3 q = p / ext + 0.5;
    if (any(lessThan(q, vec3(0.0))) || any(greaterThan(q, vec3(1.0)))) return 0.0;
    if (cut == 1 && dot(p, fwd) > depth) return 0.0;
    #ifdef CELERIS_OCC_MASK
    float mask = visibleOccupancy(p);
    if (mask <= 0.0) return 0.0;
    return mask * textureLod(occ, q, lod).r;
    #else
    return textureLod(occ, q, lod).r;
    #endif
  }
  float cone(vec3 p, vec3 dir, float tanA, float d0, float dmax, int n, float stepK) {   // how much a cone from p is blocked
    float a = 0.0, dd = d0;
    for (int i = 0; i < 40; i++) {
      if (i >= n || dd > dmax || a > 0.97) break;
      float w = max(2.0 * tanA * dd, ovox);
      a += (1.0 - a) * occAt(p + dir * dd, log2(w / ovox));
      dd += max(stepK * w, 0.5 * ovox);
    }
    return a;
  }
  float ambient(vec3 p, vec3 n) {                 // 1 = open sky, 0 = buried; cones at 0 and 50 degrees from n
    float s = n.z >= 0.0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), b = n.x * n.y * a;
    vec3 b1 = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), b2 = vec3(b, s + n.y * n.y * a, -n.y);
    if (aoStrength <= 0.0) return 1.0;
    float occl = cone(p, n, 0.42, 2.0 * ovox, reach, aoSteps, 0.75), wsum = 1.0;
    for (int k = 1; k < 24; k++) {
      if (k >= cones) break;
      float ph = cones <= 7 ? 6.2831853 * float(k - 1) / float(cones - 1) : 2.39996323 * float(k);
      float ct = cones <= 7 ? 0.643 : sqrt(1.0 - (float(k) - 0.5) / float(cones));
      vec3 dir = ct * n + sqrt(1.0 - ct * ct) * (cos(ph) * b1 + sin(ph) * b2);
      float weight = cones <= 7 ? 0.64 : 1.0;
      occl += weight * cone(p, dir, cones <= 7 ? 0.42 : 0.28, 2.0 * ovox, reach, aoSteps, 0.75); wsum += weight;
    }
    float ao = 1.0 - occl / wsum;
    return pow(max(ao * ao * (3.0 - 2.0 * ao), 0.02), aoStrength);
  }`;
  // colour maps of a colour volume (ramp below; cmap index, + 32 reversed): rdylbu and turbo (local resolution) and the
  // Studio's map colourings (studiomaps.js: radial, cylindrical, height, electrostatic - ChimeraX's palettes), each a
  // list of stops, low to high; 'regions': categories (a segmentation's region k = 8-bit value k: a hue per region, not
  // ranged). RAMPS = the stops for colour keys (turbo sampled from its polynomial)
  const PAL_STOPS = {rainbow: ['#ff0000', '#ffff00', '#00ff00', '#00ffff', '#0000ff'],
    redwhiteblue: ['#ff0000', '#ffffff', '#0000ff'], cyanmaroon: ['#008b8b', '#f2f2f2', '#800000'],
    viridis: ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725'],
    magma: ['#000004', '#1c1044', '#4f127b', '#812581', '#b5367a', '#e55964', '#fb8761', '#fec287', '#fcfdbf'],
    greys: ['#202020', '#f0f0f0']};
  const CMAPS = ['rdylbu', 'turbo', 'rainbow', 'redwhiteblue', 'viridis', 'magma', 'cyanmaroon', 'greys', 'regions'];
  const PAL_GLSL = Object.entries(PAL_STOPS).map(([name, st]) => {
    const v = c => `vec3(${[1, 3, 5].map(i => (parseInt(c.slice(i, i + 2), 16) / 255).toFixed(4)).join(', ')})`, n = st.length - 1;
    let b = `  vec3 pal_${name}(float t) { float x = t * ${n}.0;\n`;
    for (let i = 0; i < n; i++) b += i < n - 1 ? `    if (x < ${i + 1}.0) return mix(${v(st[i])}, ${v(st[i + 1])}, x - ${i}.0);\n` : `    return mix(${v(st[i])}, ${v(st[i + 1])}, clamp(x - ${i}.0, 0.0, 1.0));\n`;
    return b + '  }\n';
  }).join('');
  // a colour map's number for the shaders' cmap (name, name_r: reversed); unknown names: rdylbu
  function cmapIndex(name) {
    const s = String(name || 'rdylbu').toLowerCase(), rev = s.endsWith('_r'), k = CMAPS.indexOf(rev ? s.slice(0, -2) : s);
    return Math.max(0, k) + (rev && k >= 0 ? 32 : 0);
  }
  function turboRGB(x) {
    const r = [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943], g = [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
      b = [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973];
    const p = c => Math.max(0, Math.min(1, c.reduce((s, k, i) => s + k * x ** i, 0)));
    return '#' + [r, g, b].map(c => Math.round(255 * p(c)).toString(16).padStart(2, '0')).join('');
  }
  const RAMPS = Object.assign({rdylbu: ['#313695', '#4575b4', '#abd9e9', '#ffffbf', '#fdae61', '#d73027', '#a50026'],
    turbo: Array.from({length: 9}, (_, i) => turboRGB(i / 8))}, PAL_STOPS);
  const FS = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp sampler2D;
  in vec2 uv; out vec4 o;
  uniform sampler3D vol; uniform sampler3D col; uniform bool useCol; uniform sampler3D msk; uniform bool useMask;
  uniform sampler3D occ;
  uniform mat3 rot; uniform float dist; uniform float iso; uniform vec3 ext; uniform float aspect; uniform vec2 pan;
  uniform vec3 base; uniform vec3 bg; uniform float steps; uniform vec2 crange; uniform int cmap;
  uniform int cut; uniform float depth; uniform float zero;   // cut: 0 none, 1 cut open, 2 section; zero: density 0
  uniform int light;              // 0 simple, 1 soft (ambient occlusion), 2 full (+ the key light's shadows)
  uniform bool occOn;             // the occupancy volume exists (of this or an earlier level)
  uniform bool skip;              // ... and it was made at or below this level: empty blocks may be skipped
  uniform float skipLod; uniform float skipD;   // its mip level of 16-voxel blocks, the distance that is safe to skip
  uniform float ovox;             // one occupancy texel (level 0), in the box's units
  uniform float reach;            // how far the ambient cones look (about the particle's radius)
  uniform int cones; uniform int shSteps;       // fewer while the view moves
  uniform float specK; uniform float rimK; uniform int colorBy;   // style: specular, rim light, 0 colour / 1 by depth
  uniform vec3 front; uniform vec3 back; uniform vec2 dspan;      // depth colours, the particle's nearest depth, depth range
  uniform int dbg;                // 1: the ambient occlusion alone, in grey (tuning)
  uniform sampler3D mv0; uniform sampler3D mv1; uniform vec3 mcol[8]; uniform vec3 colA; uniform vec3 colB;
  uniform vec3 shellCol;          // the mask's shell (orange), or map A's in a difference
  uniform float mskLv;            // the mask's level (setMaskStyle; 0.5 in a difference: mk() is relative to A's level)
  uniform int mskSty;             // the mask drawn as 0 shell (see-through, stronger at grazing angles), 1 outline, 2 surface
  uniform float mskOp;            // its strength 0..1 (0.5: the shell as it always was)
  uniform vec3 ctr;               // the centre of rotation (box units; 0: the box's centre)
  uniform int mesh;               // 1: the surface as a mesh (where it crosses the voxel planes), see-through
  uniform bool mFront; uniform float mFrontB;   // the mesh's front layer only (meshLayers 'front'): lines within mFrontB of the first crossing
  uniform float salpha;           // the surface's opacity over the background (1: opaque)
  uniform float pxk;              // one screen pixel at distance 1 from the eye (box units)
  uniform float focal;            // the lens: the screen's half height at distance 1 is 1 / focal (1.8: 58 deg; fov)
  uniform vec4 dw0; uniform vec4 dw1; uniform float dc; uniform int lcol;   // linear: the change from channel 1, colour by it
  uniform vec3 warmC; uniform vec3 coolC;
  ${FIELD}
  vec3 fwd;
  ${AO_GLSL}
  vec4 mB(vec3 q) { return nmap > 4 ? textureLod(mv1, q, 0.0) : vec4(0.0); }
  vec3 mapCol(vec3 q, vec3 surf) {
    if (mmode == 3) {                             // linear: the surface colour, or by how the density changed here
      if (lcol == 0) return surf;
      float dv = dot(texture(mv0, q), dw0) + dot(mB(q), dw1) + dc;
      return dv >= 0.0 ? mix(surf, warmC, clamp(dv, 0.0, 1.0)) : mix(surf, coolC, clamp(-dv, 0.0, 1.0));
    }
    return mmode == 1 ? mix(colA, colB, mt) : mcol[fieldc(texture(mv0, q), mB(q))];
  }
  vec3 rdylbu(float t) {          // RdYlBu reversed: blue (finer) - yellow - red (coarser)
    const vec3 c0 = vec3(0.192, 0.212, 0.584), c1 = vec3(0.271, 0.459, 0.706), c2 = vec3(0.671, 0.851, 0.914);
    const vec3 c3 = vec3(1.0, 1.0, 0.749), c4 = vec3(0.992, 0.682, 0.380), c5 = vec3(0.843, 0.188, 0.153);
    const vec3 c6 = vec3(0.647, 0.0, 0.149);
    float x = t * 6.0;
    if (x < 1.0) return mix(c0, c1, x); if (x < 2.0) return mix(c1, c2, x - 1.0);
    if (x < 3.0) return mix(c2, c3, x - 2.0); if (x < 4.0) return mix(c3, c4, x - 3.0);
    if (x < 5.0) return mix(c4, c5, x - 4.0); return mix(c5, c6, x - 5.0);
  }
  vec3 turbo(float x) {           // Turbo (Mikhailov 2019, polynomial fit)
    const vec4 kr4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kg4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kb4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kr2 = vec2(-152.94239396, 59.28637943), kg2 = vec2(4.27729857, 2.82956604);
    const vec2 kb2 = vec2(-89.90310912, 27.34824973);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
    return vec3(dot(v4, kr4) + dot(v2, kr2), dot(v4, kg4) + dot(v2, kg2), dot(v4, kb4) + dot(v2, kb2));
  }
${PAL_GLSL}  vec3 regionHue(float c) {      // a region's colour (8-bit value k: golden-angle hues, two lightnesses)
    float k = floor(c * 255.0 + 0.5); if (k < 0.5) return vec3(0.75); if (k > 254.5) return vec3(0.32, 0.88, 0.30);   // (255: selected)
    vec3 p = abs(fract(fract(k * 0.618034) + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    float v = mod(k, 2.0) < 0.5 ? 0.93 : 0.78;
    return v * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), 0.58);
  }
  vec3 ramp(float c) {            // c: the colour volume (0..1 of its range) -> the shown range -> the colour map
    int k = cmap >= 32 ? cmap - 32 : cmap;
    if (k == 8) return regionHue(c);
    float w = crange.y - crange.x;                // (a range given high to low: the colours run the other way)
    float t = clamp((c - crange.x) / (abs(w) < 1e-4 ? (w < 0.0 ? -1e-4 : 1e-4) : w), 0.0, 1.0);
    if (cmap >= 32) t = 1.0 - t;
    if (k == 1) return turbo(t); if (k == 2) return pal_rainbow(t); if (k == 3) return pal_redwhiteblue(t);
    if (k == 4) return pal_viridis(t); if (k == 5) return pal_magma(t); if (k == 6) return pal_cyanmaroon(t);
    if (k == 7) return pal_greys(t);
    return rdylbu(t);
  }
  float d(vec3 q) { return nmap > 0 ? fieldv(textureLod(mv0, q, 0.0), mB(q)) : textureLod(vol, q, 0.0).r; }
  float mk(vec3 q) { return nmap > 0 ? 0.5 + textureLod(mv0, q, 0.0).x - lv0.x : textureLod(msk, q, 0.0).r; }
  vec3 mkGrad(vec3 q, vec3 e) {   // the mask's gradient, per box unit
    return vec3(mk(q + vec3(e.x, 0, 0)) - mk(q - vec3(e.x, 0, 0)), mk(q + vec3(0, e.y, 0)) - mk(q - vec3(0, e.y, 0)),
                mk(q + vec3(0, 0, e.z)) - mk(q - vec3(0, 0, e.z))) / (2.0 * e * ext);
  }
  vec3 shellOver(vec3 rgb, vec3 q, vec3 rd, vec3 e) {   // the mask's surface over what lies behind it, see-through
    vec3 g = vec3(mk(q + vec3(e.x, 0, 0)) - mk(q - vec3(e.x, 0, 0)), mk(q + vec3(0, e.y, 0)) - mk(q - vec3(0, e.y, 0)),
                  mk(q + vec3(0, 0, e.z)) - mk(q - vec3(0, 0, e.z)));
    vec3 n = normalize(g / ext + 1e-9);
    if (mskSty == 2) {                               // surface: one opacity, lit from the front so its shape reads
      vec3 L = normalize(rot * vec3(0.4, 0.6, 1.0));
      return mix(rgb, shellCol * (0.62 + 0.38 * abs(dot(n, L))), mskOp);
    }
    float f = 1.0 - abs(dot(n, rd));
    return mix(rgb, shellCol, min((0.12 + 0.55 * f * f) * (2.0 * mskOp), 1.0));
  }
  // outline: the ray's largest mask value (refined between the samples either side of the largest sample). Its level
  // contour across the screen is the silhouette of the mask's level surface, so the line is where it is within about
  // a pixel of the level (in screen pixels by fwidth, as the section's lines). An earlier rule - (level - m) / |grad m|
  // at the refined point - filled the inside of a hard-edged mask: the refinement settled on its edge, where m is near
  // any level
  float maskMax(vec3 ro, vec3 rd, float mx, float tx, float dt) {
    float a = tx - dt, b = tx + dt;
    for (int k = 0; k < 6; k++) {
      float m1 = a + (b - a) / 3.0, m2 = b - (b - a) / 3.0;
      if (mk((ro + rd * m1) / ext + 0.5) < mk((ro + rd * m2) / ext + 0.5)) a = m1; else b = m2;
    }
    return max(mx, mk((ro + rd * (0.5 * (a + b))) / ext + 0.5));
  }
  void main() {
    vec3 ro = ctr + rot * vec3(-pan.x, -pan.y, dist);
    vec3 rd = normalize(rot * vec3(uv.x * aspect, uv.y, -focal));
    fwd = rot * vec3(0.0, 0.0, 1.0);                // towards the viewer: the cut keeps what lies behind depth
    vec3 lo = -ext * 0.5, hi = ext * 0.5;
    vec3 inv = 1.0 / rd;
    vec3 t0 = (lo - ro) * inv, t1 = (hi - ro) * inv;
    vec3 tmin = min(t0, t1), tmax = max(t0, t1);
    float tn = max(max(tmin.x, tmin.y), tmin.z), tf = min(min(tmax.x, tmax.y), tmax.z);
    if (tf < max(tn, 0.0)) { o = vec4(bg, 1.0); return; }
    tn = max(tn, 0.0);
    vec3 e = 1.0 / vec3(nmap > 0 ? textureSize(mv0, 0) : textureSize(vol, 0));
    const float zd = 0.5;                           // depth code: (t - dist + 1) / 2, 1 = nothing (the background)
    bool capped = false;
    if (cut > 0) {
      float tc = (depth + dot(ctr, fwd) - dot(ro, fwd)) / dot(rd, fwd);
      if (cut == 2) {                                  // the section: density in grey, outlines of surface and mask
        if (tc < tn || tc > tf) { o = vec4(bg, 1.0); return; }
        vec3 q = (ro + rd * tc) / ext + 0.5;
        float v = d(q);
        vec3 rgb = vec3(clamp((v - zero) / max(1.6 * (iso - zero), 1e-4), 0.0, 1.0));
        if (useCol && v >= iso) rgb = mix(rgb, ramp(texture(col, q).r), 0.55);
        float w = abs(v - iso) / max(fwidth(v), 1e-6);
        rgb = mix(vec3(0.33, 0.62, 1.0), rgb, clamp(w - 0.5, 0.0, 1.0));
        if (useMask) { float m = mk(q); rgb = mix(shellCol, rgb, clamp(abs(m - mskLv) / max(fwidth(m), 1e-6) - 0.5, 0.0, 1.0)); }
        o = vec4(pow(rgb, vec3(1.0 / 1.1)), clamp((tc - dist + 1.0) * zd, 0.0, 0.99)); return;
      }
      if (tc > tn) { tn = tc; capped = true; }         // cut open: start at the plane
      if (tn > tf) { o = vec4(bg, 1.0); return; }
    }
    float dt = length(ext) / steps;
    float t = tn; bool hit = false; float tm = -1.0, tf0 = -1.0;
    float pm = capped ? mk((ro + rd * tn) / ext + 0.5) : 0.0;     // cut inside the mask: its next crossing only
    bool sk = skip && !useMask;
    bool mLine = useMask && mskSty == 1; float mx = -1.0, tx = 0.0;   // outline: the largest mask value along the ray
    bool inside = false, mhit = false;
    vec3 gsz = vec3(nmap > 0 ? textureSize(mv0, 0) : textureSize(vol, 0));
    for (int i = 0; i < 2048; i++) {
      if (t > tf) break;
      vec3 q = (ro + rd * t) / ext + 0.5;
      if (sk && !inside && textureLod(occ, q, skipLod).g == 0.0) { t += skipD; continue; }   // nothing at the level near here
      if (mLine) { float m = mk(q); if (m > mx) { mx = m; tx = t; } }
      else if (useMask && tm < 0.0) { float m = mk(q); if (m >= mskLv && pm < mskLv) tm = t; pm = m; }
      bool above = d(q) >= iso;
      if (above && mesh == 0) { hit = true; break; }
      if (mesh == 1 && above != inside && i > 0) {  // a crossing (in or out): on a voxel plane, a mesh line
        float a = t - dt, b = t;
        for (int k = 0; k < 6; k++) { float m = 0.5 * (a + b); if ((d((ro + rd * m) / ext + 0.5) >= iso) == above) b = m; else a = m; }
        if (mFront) { if (tf0 < 0.0) tf0 = b; else if (b - tf0 > mFrontB) break; }   // past the front layer: nothing more
        vec3 gq = abs(fract(((ro + rd * b) / ext + 0.5) * gsz) - 0.5);   // 0.5 on the planes between voxels
        float lw = clamp(0.7 * b * pxk * max(max(gsz.x, gsz.y), gsz.z), 0.012, 0.08);   // about 1.4 px wide
        if (max(max(gq.x, gq.y), gq.z) > 0.5 - lw) { hit = true; mhit = true; t = b; break; }
      }
      inside = above;
      t += dt;
    }
    // the outline's line strength: the largest value's level contour on the screen
    // (fwidth outside any branch: every pixel of the quad has its value; a ray without mask keeps 0)
    float mxr = mLine && mx > 0.0 ? maskMax(ro, rd, mx, tx, dt) : max(mx, 0.0);
    float lr = mLine ? 1.0 - smoothstep(0.6, 1.6, abs(mxr - mskLv) / max(fwidth(mxr), 1e-6)) : 0.0;
    float mk2 = min(2.0 * mskOp, 1.0), ml = lr * mk2;
    if (!hit) {
      vec3 rgb = bg; float z = 1.0;
      if (tm >= 0.0) { rgb = shellOver(rgb, (ro + rd * tm) / ext + 0.5, rd, e); z = clamp((tm - dist + 1.0) * zd, 0.0, 0.99); }
      // the line over the background: its core (lr > 0.5) covered, at the mesh lines' far code 0.992 (no silhouette
      // step: no black edges with outlines on) and in its own colour; the faint tail only blended into the shown background, so
      // white / transparent images get a clean line, not a halo of the view's background
      // (below 50 % opacity the covered core is narrower, never darkened: a saved image composites it opaque, so a core
      // mixed with the view's background came out olive on white)
      if (lr > 1.0 - 0.5 * mk2) { rgb = shellCol; z = 0.992; } else if (ml > 0.0) rgb = mix(rgb, shellCol, ml);
      o = vec4(rgb, z); return;
    }
    vec3 L = normalize(rot * (customLight || lightParams.w > 0.5 ? keyDir : vec3(0.4, 0.6, 1.0)));
    vec3 V = -rd;
    vec3 rgb;
    float dc = clamp((t - dspan.x) / max(dspan.y, 1e-4), 0.0, 1.0);
    vec3 surf = colorBy == 1 ? mix(front, back, dc * dc * (3.0 - 2.0 * dc)) : base;
    if (mhit) {                                        // a mesh line: flat colour, lit from the front either side
      vec3 q = (ro + rd * t) / ext + 0.5;
      vec3 g = vec3(d(q + vec3(e.x, 0, 0)) - d(q - vec3(e.x, 0, 0)), d(q + vec3(0, e.y, 0)) - d(q - vec3(0, e.y, 0)),
                    d(q + vec3(0, 0, e.z)) - d(q - vec3(0, 0, e.z)));
      vec3 n = normalize(g / ext + 1e-9);
      vec3 c = useCol ? ramp(texture(col, q).r) : nmap > 0 ? mapCol(q, surf) : mix(surf, vec3(0.30, 0.56, 1.0), 0.6);   // bluer
      rgb = c * (0.55 + 0.5 * abs(dot(n, V)));
    } else if (capped && t == tn) {                    // inside the density at the plane: the cut face, flat
      vec3 q = (ro + rd * t) / ext + 0.5;
      vec3 c = useCol ? ramp(texture(col, q).r) : nmap > 0 ? mapCol(q, surf) : surf;
      rgb = c * (light == 0 ? 0.30 + 0.45 * max(dot(fwd, L), 0.0) : 0.42 + 0.40 * max(dot(fwd, L), 0.0));
    } else {
      float a = t - dt, b = t;                     // refine the crossing
      for (int k = 0; k < 6; k++) { float m = 0.5 * (a + b); if (d((ro + rd * m) / ext + 0.5) >= iso) b = m; else a = m; }
      t = b;
      vec3 q = (ro + rd * b) / ext + 0.5;
      vec3 g = vec3(d(q + vec3(e.x, 0, 0)) - d(q - vec3(e.x, 0, 0)), d(q + vec3(0, e.y, 0)) - d(q - vec3(0, e.y, 0)),
                    d(q + vec3(0, 0, e.z)) - d(q - vec3(0, 0, e.z)));
      vec3 n = -normalize(g / ext + 1e-9);
      float diff = max(dot(n, L), 0.0), fill = max(dot(n, V), 0.0);
      float spec = pow(max(dot(n, normalize(L + V)), 0.0), 40.0);
      vec3 qi = clamp(q + n * e * 1.2 * -1.0, 0.0, 1.0);    // just inside the density
      vec3 c = useCol ? ramp(texture(col, qi).r) : nmap > 0 ? mapCol(qi, surf) : surf;
      if (light == 0 || !occOn) {
        rgb = c * (0.22 * lightParams.x + 0.62 * lightParams.y * diff + 0.22 * fill) + vec3(0.35 * specK * lightParams.z) * spec;
      } else {
        vec3 p = ro + rd * b;
        float ao = ambient(p, n);
        vec3 K = normalize(rot * keyDir);   // camera-relative key light
        float kd = max(dot(n, K), 0.0);                   // is upper left), so its shadows show
        float ks = pow(max(dot(n, normalize(K + V)), 0.0), 40.0);
        float sh = 1.0;
        if (light == 1) {                          // soft: mostly ambient, a mild key light
          rgb = c * (lightParams.x * (0.10 + 0.78 * ao) + lightParams.y * 0.30 * kd * (0.4 + 0.6 * ao)) + vec3(0.16 * specK * lightParams.z) * ks * ao;
        } else {                                   // full: the key light casts shadows
          sh = kd > 0.0 && shadowStrength > 0.0 ? 1.0 - shadowStrength * cone(p + n * ovox, K, 0.1 * shadowSoftness, 1.5 * ovox, 2.0, shSteps, 1.0) : 1.0;
          rgb = c * (lightParams.x * (0.08 + 0.50 * ao) + lightParams.y * 0.80 * kd * sh) + vec3(0.32 * specK * lightParams.z) * ks * sh;
        }
        if (dbg == 1) rgb = vec3(ao);
        if (dbg == 2) rgb = vec3(sh);
      }
      rgb += rimK * pow(1.0 - fill, 3.0) * mix(vec3(1.0), front, 0.5);
    }
    if (tm >= 0.0 && tm < t) rgb = shellOver(rgb, (ro + rd * tm) / ext + 0.5, rd, e);
    if (ml > 0.0) rgb = mix(rgb, shellCol, ml);
    // (a mesh line keeps the far depth code MESH_CODE: covered, yet no step against the background or the lines behind
    // it, so the screen pass draws no outline around every line)
    o = vec4(pow(max(rgb, 0.0), vec3(1.0 / 1.1)), mhit ? 0.992 : clamp((t - dist + 1.0) * zd, 0.0, 0.99));
  }`;
  // occupancy: one layer of the 2^3-block filled fraction in R (f = 1: the voxel itself, small maps) and in G whether any
  // voxel of the block is filled (the empty-space skip reads G: a max, never averaged away)
  const FS_OCC = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D vol; uniform int layer; uniform int f; uniform float iso;
  uniform sampler3D mv0; uniform sampler3D mv1;
  ${FIELD}
  out vec4 o;
  bool inside(ivec3 c) {
    return nmap > 0 ? fieldv(texelFetch(mv0, c, 0), nmap > 4 ? texelFetch(mv1, c, 0) : vec4(0.0)) >= 0.5 : texelFetch(vol, c, 0).r >= iso;
  }
  void main() {
    ivec3 n = (nmap > 0 ? textureSize(mv0, 0) : textureSize(vol, 0)) - 1;
    ivec3 b = ivec3(ivec2(gl_FragCoord.xy), layer) * f;
    float s = 0.0;
    for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++)
      if (x < f && y < f && z < f) s += inside(min(b + ivec3(x, y, z), n)) ? 1.0 : 0.0;
    o = vec4(s / float(f * f * f), s > 0.0 ? 1.0 : 0.0, 0.0, 1.0);
  }`;
  // the occupancy's mip levels, one layer of level L + 1 from level L (the texture's base level while drawn): R the mean fill,
  // G the max. Every source texel counts (the last texel of an odd size joins the last block): generateMipmap's box filter
  // dropped them on NVIDIA through ANGLE Vulkan (a 92-voxel map's 11 -> 5 level read 0 everywhere) and the skip then passed
  // over small blobs - a fragment's map, ions, waters - as empty.
  const FS_OMIP = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp int;
  uniform sampler3D src; uniform int layer;
  out vec4 o;
  void main() {
    ivec3 ns = textureSize(src, 0), nd = max(ns / 2, ivec3(1));
    ivec3 c = ivec3(ivec2(gl_FragCoord.xy), layer);
    ivec3 lo = min(c * 2, ns - 1), hi = lo + 2;
    if (c.x == nd.x - 1) hi.x = ns.x;
    if (c.y == nd.y - 1) hi.y = ns.y;
    if (c.z == nd.z - 1) hi.z = ns.z;
    hi = min(hi, ns);
    float s = 0.0, m = 0.0, k = 0.0;
    for (int z = 0; z < 3; z++) for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) {
      ivec3 q = lo + ivec3(x, y, z);
      if (any(greaterThanEqual(q, hi))) continue;
      vec2 v = texelFetch(src, q, 0).rg;
      s += v.r; m = max(m, v.g); k += 1.0;
    }
    o = vec4(s / max(k, 1.0), m, 0.0, 1.0);
  }`;
  Object.assign(VP, {LIGHT_GLSL, graphicsUniforms, FS_MIX, VS, LINE_QUAD_GLSL, MESH_FRONT_GLSL, FS_SURFZ, VS_MLINE,
    FS_MLINE, meshBoxOf, MESH_MAX_SEGMENTS, MESH_MAX_SEGMENTS_LOW, meshBudget, lineLayerDepths, glError,
    uploadSegments, meshLinesOf, meshStyleFor, meshSettle, meshFor, meshKeep, AO_GLSL, CMAPS, cmapIndex, RAMPS, FS,
    FS_OCC, FS_OMIP});
})();
