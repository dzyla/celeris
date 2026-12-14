// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Place molecules scene in the 3D viewer's own WebGL2 context (volume.js: its camera, canvas, saved images and
// screen pass), as modelview.js attaches a model: molecules are instanced triangle meshes (one mesh per type and level
// of detail, every copy an instance: 12 floats, its position and rotation), the tomogram the viewer's 3D texture.
// Passes per frame:
//   1. geometry  every copy into a G-buffer: colour, view-space normal, copy id (picking, outlines), depth
//   2. shadow    the copies' depth from the key light (fixed to the camera, upper left, in front), orthographic,
//                fitted to the part of the scene in view; a coarser level of detail than the screen's
//   3. occlusion screen-space ambient occlusion from the G-buffer's depth and normals (a hemisphere of samples per
//                pixel, turned per pixel; fewer samples on software renderers)
//   3b. see-through types with an opacity between 0 and 1 (none drawn in 1 - 3): weighted blended order-independent
//                transparency (McGuire & Bavoil 2013), one instanced draw per type as the opaque ones, depth-tested
//                against the opaque copies, no depth writes; each copy shows only its surfaces that face the viewer (its
//                outward normals: its own far side never shows through it), lit as in 4 (shadows received, not cast).
//                Additive targets (RGBA16F): premultiplied colour x weight and weight, -ln(1 - alpha) (exact coverage
//                in any order) and weight x distance (the layer's depth), kept apart in front of and behind the slice
//                plane so a plane between copies covers the ones behind it; a slab takes the layer at its mean depth.
//                Sorting instead (copies back to front per frame, or a draw per copy with a depth pre-pass) needs
//                thousands of draw calls or a re-upload per turn, and still cannot order a membrane that spans the
//                whole tomogram against the copies on it; depth peeling costs a geometry pass per layer.
//   4. composite one ray per pixel: the tomogram as orthoslices (a plane of any axis, mean of a thickness) or a slab
//                (front to back emission / absorption in a z range), each stopped at the molecules' depth, so planes
//                cut through copies and copies stand on them; the molecules lit by ambient x occlusion + key light x
//                shadow + a highlight, outlines where the copy id or the depth steps (Amira / ChimeraX silhouettes),
//                the see-through layers of 3b over them in depth order with the plane, the tomogram's own opacity,
//                the depth code in alpha for the viewer's screen pass (saved images: white / transparent)
// Coordinates: box units of the tomogram's payload (placegeom.voxToBox); a copy's vertex r (Å) is at
// X + c0 r.x + c1 r.y + c2 r.z (placegeom.instanceBuffer).
//   s = CelerisPlaceScene.attach(viewer, canvas, opts)            viewer: CelerisVolume.create(...) with the tomogram loaded
//   s.setType(key, {mesh lods: [{triangles}], radius_a, color, segment, byLabel}) (segment: one copy at the tomogram's
//   frame, not cut by the slab; byLabel: a hue per label of its mesh); s.setMesh(key, lod, ArrayBuffer of placemol.mesh_bytes)
//   s.setInstances(key, Float32Array (instanceBuffer), Uint8Array rgba, ids Int32Array); s.setVisible(key, on)
//   s.setOpacity(key, a) (0: hidden, not drawn; 1: opaque, the passes 1 - 3; between: 3b)
//   s.set({tomo: 'slice' | 'slab' | 'off', axis: 'z' | 'y' | 'x', pos (0..1), thick_a, slab_a, contrast: [lo, hi] (0..1),
//          invert, alpha (the tomogram's opacity), ao, shadows, outlines, outline_px, light, clip (molecules only in
//          the slab), box, budget})
//   s.pick(clientX, clientY) -> {type, index} | null; s.stats -> {triangles, ms, lods}; s.dispose()
(function () {
  'use strict';
  const P = window.CelerisPlaceGeom;
  const SOFT_SAMPLES = 16;                  // a software renderer's (SwiftShader) ray-traced samples at most
  // the depth buffer's range about the eye (set per frame by depthRange: a long lens puts the eye far back)
  let ZA = 0, ZB = 0;
  const depthRange = E => { const NEAR = Math.max(0.002, E - 6), FAR = 40.0 + E; ZA = -(FAR + NEAR) / (FAR - NEAR); ZB = -2 * FAR * NEAR / (FAR - NEAR); };
  depthRange(1.9);
  const CAM = `
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float aspect; uniform float zA; uniform float zB; uniform float focal;
  vec3 cam(vec3 p) { vec3 c = transpose(rot) * (p - ctr); return vec3(c.x + pan.x, c.y + pan.y, c.z - dist); }
  vec4 clip(vec3 c) { return vec4(c.x * focal / aspect, c.y * focal, zA * c.z + zB, -c.z); }`;
  const VS_GEO = `#version 300 es
  precision highp float; precision highp sampler2D;
  layout(location = 0) in vec3 p; layout(location = 1) in vec3 nr; layout(location = 2) in float alr;
  layout(location = 3) in vec3 ip; layout(location = 4) in vec3 c0; layout(location = 5) in vec3 c1; layout(location = 6) in vec3 c2;
  layout(location = 7) in vec4 icol; layout(location = 8) in float iid;
  ${CAM}
  uniform vec2 zclip; uniform int useClip; uniform vec3 clipAx;
  out vec3 vn; out vec4 vc; flat out float vid; out float vlr; out vec3 vw; out vec3 vv;
  void main() {
    vw = vec3(0.0); vv = vec3(0.0); vn = vec3(0.0, 0.0, 1.0); vc = icol; vid = iid; vlr = alr;
    if (useClip == 1) { float z = dot(ip, clipAx); if (z < zclip.x || z > zclip.y) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; } }
    vec3 w = ip + c0 * p.x + c1 * p.y + c2 * p.z;
    vec3 nb = normalize(mat3(c0, c1, c2) * nr);
    vn = transpose(rot) * nb; vw = w; vv = cam(w);
    gl_Position = clip(vv);
  }`;
  const RAMP = `vec3 ramp(float t) {        // turbo-like, local resolution: red fine .. blue coarse
    t = clamp(t, 0.0, 1.0);
    vec3 a = vec3(0.87, 0.18, 0.15), b = vec3(0.98, 0.78, 0.25), c = vec3(0.55, 0.85, 0.45), d = vec3(0.25, 0.55, 0.95);
    return t < 0.33 ? mix(a, b, t / 0.33) : t < 0.66 ? mix(b, c, (t - 0.33) / 0.33) : mix(c, d, (t - 0.66) / 0.34);
  }`;
  const BASECOL = `${RAMP}
  uniform int lrMode; uniform float hiId;
  vec3 baseColor(vec4 vc, float vlr, float vid) {
    vec3 c = lrMode == 1 ? ramp(vlr) : vc.rgb;
    if (lrMode == 2) {                                  // a segmentation's label: a hue per piece (golden-ratio steps)
      float k = floor(vlr * 255.0 + 0.5);
      if (k > 0.5) { float h = fract(k * 0.618034 + 0.08); c = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
                     c = mix(vec3(0.9), c, 0.45) * 0.95; }
    }
    if (abs(vid - hiId) < 0.5) c = mix(c, vec3(1.0, 1.0, 0.6), 0.55);
    return c;
  }`;
  // the slab's cut of a segmentation (CUT 1): its fragments outside the slab (cutR along cutN, box units) discarded, and
  // where its inside shows (a back face: the membrane's solid cut open) the face is closed on the plane the view's ray
  // enters the slab by - normal the plane's, depth the plane's (gl_FragDepth): the cut face of a solid, drawn flat
  // (back-face capping; exact for a closed surface, which surface nets of a padded label map are)
  // (the nearest crossing decides: a pre-pass keeps each pixel's nearest fragment of the cut segmentations in sdep - a
  // back face drawn at its plane would otherwise cover the front face of the same membrane before it)
  const CUTGLSL = `
  uniform vec3 cutN; uniform vec2 cutR; uniform vec3 eyeW; uniform int caps; uniform float capShade;
  uniform int prePass; uniform highp sampler2D sdep;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float zA; uniform float zB;
  bool capAt(vec3 w, out vec3 nv, out float depth) {
    vec3 rd = normalize(w - eyeW); float rn = dot(rd, cutN), ze = dot(eyeW, cutN);
    if (abs(rn) < 1e-6 || (ze >= cutR.x && ze <= cutR.y)) return false;      // (the eye inside the slab: no face before it)
    float tE = ((rn > 0.0 ? cutR.x : cutR.y) - ze) / rn;
    if (tE <= 0.0) return false;
    vec3 P = eyeW + rd * tE, c = transpose(rot) * (P - ctr) + vec3(pan, -dist);
    nv = transpose(rot) * (rn > 0.0 ? -cutN : cutN);
    depth = clamp(((zA * c.z + zB) / -c.z) * 0.5 + 0.5, 0.0, 1.0);
    return true;
  }`;
  const FS_GEO_OF = cut => `#version 300 es
  precision highp float; precision highp sampler2D;
  in vec3 vn; in vec4 vc; flat in float vid; in float vlr; in vec3 vw; in vec3 vv;
  uniform float olk;                                   // (1: this type is outlined, 0.5: not - the id's alpha)
  layout(location = 0) out vec4 oc; layout(location = 1) out vec4 on; layout(location = 2) out vec4 oi;
  ${BASECOL}
  ${cut ? CUTGLSL : ''}
  void main() {
    vec3 n = normalize(vn); if (!gl_FrontFacing) n = -n;
    vec3 c = baseColor(vc, vlr, vid);
    ${cut ? `gl_FragDepth = gl_FragCoord.z;
    { // before the slab (the eye's side): gone; in it: drawn; beyond it: only as the cap of a solid entered inside (the
      // nearest crossing past the entry plane is a back face - a ray can cross the slab inside a membrane's wall)
      float z = dot(vw, cutN), ze = dot(eyeW, cutN);
      bool above = ze > cutR.y, below = ze < cutR.x;
      bool before = above ? z > cutR.y : below ? z < cutR.x : false;
      bool beyond = above ? z < cutR.x : below ? z > cutR.y : (z < cutR.x || z > cutR.y);
      if (before || (beyond && (caps == 0 || !(above || below)))) discard;
      if (prePass == 0 && gl_FragCoord.z > texelFetch(sdep, ivec2(gl_FragCoord.xy), 0).r + 1e-7) discard;   // (not the nearest)
      // inside: a back face (setMesh winds a segmentation's triangles outward, so the rasteriser's own facing is exact;
      // interpolated or screen-derivative normals misjudged grazing facets: speckled caps)
      vec3 nv0 = normalize(vn);
      bool inside = !gl_FrontFacing;
      n = inside ? -nv0 : nv0;
      vec3 nc; float dc;
      if (prePass == 0) {
        if (inside && caps == 1 && capAt(vw, nc, dc)) { n = nc; gl_FragDepth = dc; c *= capShade; }
        else if (beyond) discard;
      } }` : ''}
    oc = vec4(c, 1.0); on = vec4(n * 0.5 + 0.5, 1.0);
    float k = vid + 1.0;
    oi = vec4(mod(k, 256.0), mod(floor(k / 256.0), 256.0), mod(floor(k / 65536.0), 256.0), olk * 255.0) / 255.0;
  }`;
  const FS_GEO = FS_GEO_OF(false);
  const VS_SH = `#version 300 es
  precision highp float; precision highp sampler2D;
  layout(location = 0) in vec3 p; layout(location = 3) in vec3 ip; layout(location = 4) in vec3 c0; layout(location = 5) in vec3 c1; layout(location = 6) in vec3 c2;
  uniform vec3 lx; uniform vec3 ly; uniform vec3 lz; uniform vec3 lc; uniform float lr;
  uniform vec2 zclip; uniform int useClip; uniform vec3 clipAx;
  out vec3 vw;
  void main() {
    vw = vec3(0.0);
    if (useClip == 1) { float z = dot(ip, clipAx); if (z < zclip.x || z > zclip.y) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; } }
    vw = ip + c0 * p.x + c1 * p.y + c2 * p.z; vec3 w = vw - lc;
    gl_Position = vec4(dot(w, lx) / lr, dot(w, ly) / lr, -dot(w, lz) / lr, 1.0);
  }`;
  const FS_SH = `#version 300 es
  precision highp float; precision highp sampler2D; in vec3 vw; out vec4 o; void main() { o = vec4(1.0); }`;
  const FS_SH_CUT = `#version 300 es
  precision highp float; precision highp sampler2D; in vec3 vw; uniform vec3 cutN; uniform vec2 cutR; out vec4 o;
  void main() { float z = dot(vw, cutN); if (z < cutR.x || z > cutR.y) discard; o = vec4(1.0); }`;
  // view-space position of a pixel from the depth buffer
  const UNPROJ = `
  uniform float zA; uniform float zB; uniform float aspect; uniform vec4 tile; uniform float focal;
  vec3 viewPos(vec2 fc, float d) {
    float nz = 2.0 * d - 1.0, z = zB / (-nz - zA);
    vec2 ndc = (fc - tile.xy) / tile.zw * 2.0 - 1.0;
    return vec3(ndc.x * aspect / focal * (-z), ndc.y / focal * (-z), z);
  }`;
  const FS_AO = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D dep; uniform sampler2D nrm; uniform float radius; uniform int ns; uniform float strength;
  ${UNPROJ}
  out vec4 o;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    float d = texelFetch(dep, c, 0).r;
    if (d >= 1.0) { o = vec4(1.0); return; }
    vec3 P0 = viewPos(gl_FragCoord.xy, d), n = normalize(texelFetch(nrm, c, 0).xyz * 2.0 - 1.0);
    float a0 = 6.2831853 * hash(gl_FragCoord.xy);
    vec3 t = normalize(abs(n.x) < 0.9 ? cross(n, vec3(1, 0, 0)) : cross(n, vec3(0, 1, 0))), b = cross(n, t);
    float occ = 0.0;
    for (int i = 0; i < 24; i++) {
      if (i >= ns) break;
      float fi = float(i) + 0.5, r = sqrt(fi / float(ns)), ph = a0 + fi * 2.39996;
      float h = sqrt(max(0.0, 1.0 - r * r));
      float s = mix(0.15, 1.0, fract(fi * 0.618034)); s *= s;
      vec3 q = P0 + radius * s * (t * (r * cos(ph)) + b * (r * sin(ph)) + n * h);
      vec4 cl = vec4(q.x * focal / aspect, q.y * focal, zA * q.z + zB, -q.z);
      vec2 uv = cl.xy / cl.w * 0.5 + 0.5;
      if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
      float ds = texelFetch(dep, ivec2(tile.xy + uv * tile.zw), 0).r;
      if (ds >= 1.0) continue;
      vec3 S = viewPos(tile.xy + uv * tile.zw, ds);
      float range = smoothstep(0.0, 1.0, radius / max(abs(P0.z - S.z), 1e-6));
      occ += (S.z >= q.z + 0.02 * radius ? 1.0 : 0.0) * range;
    }
    o = vec4(vec3(1.0 - strength * occ / float(ns)), 1.0);
  }`;
  const SHADOW = `
  uniform vec3 lx; uniform vec3 ly; uniform vec3 lz; uniform vec3 lc; uniform float lr; uniform sampler2D shm;
  float shadowAt(vec3 w) {
    vec3 q = w - lc;
    vec3 s = vec3(dot(q, lx), dot(q, ly), -dot(q, lz)) / lr;
    vec2 uv = s.xy * 0.5 + 0.5; float z = s.z * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
    vec2 px = 1.0 / vec2(textureSize(shm, 0));
    float lit = 0.0;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
      lit += z - 0.0015 <= textureLod(shm, uv + vec2(float(i), float(j)) * px * 1.2, 0.0).r ? 1.0 : 0.0;
    return lit / 9.0;
  }
`;
  // 3b. a see-through copy's surfaces facing the viewer into the order-independent layers (front of / behind the slice)
  const FS_OIT = `#version 300 es
  precision highp float; precision highp sampler2D;
  in vec3 vn; in vec4 vc; flat in float vid; in float vlr; in vec3 vw; in vec3 vv;
  uniform float opa; uniform vec3 Lv; uniform vec4 lk; uniform int useSh;
  uniform int split; uniform int axis; uniform float pk; uniform vec3 eye; uniform vec2 drange;
  uniform int segCut; uniform vec3 cutN; uniform vec2 cutR;
  layout(location = 0) out vec4 oF; layout(location = 1) out vec4 oB; layout(location = 2) out vec4 oM;
  ${BASECOL}
  ${SHADOW}
  void main() {
    if (segCut == 1) { float z = dot(vw, cutN); if (z < cutR.x || z > cutR.y) discard; }
    vec3 n = normalize(vn), V = normalize(-vv);
    float nv = dot(n, V);
    if (nv < 0.0) discard;                       // the copy's own far side (outward normals away from the viewer)
    vec3 base = baseColor(vc, vlr, vid);
    float sh = useSh == 1 ? shadowAt(vw) : 1.0;
    float dif = max(dot(n, Lv), 0.0), hl = pow(max(dot(n, normalize(Lv + V)), 0.0), 40.0);
    vec3 c = base * (lk.x + lk.y * dif * mix(0.35, 1.0, sh) + lk.z * nv) + vec3(lk.w * hl * sh);
    float t = length(vv), dn = clamp((t - drange.x) / max(drange.y, 1e-6), 0.0, 1.0);
    float a = clamp(opa, 0.0, 0.995);
    float w = a * clamp(0.01 + 30.0 * pow(1.0 - dn, 3.0), 0.01, 30.0);   // nearer layers weigh more (colour only)
    float ra = -log(1.0 - a);                    // coverage: exp(-sum) = prod(1 - a), in any order
    bool front = true;
    if (split == 1) { float wk = axis == 0 ? vw.x : axis == 1 ? vw.y : vw.z, ek = axis == 0 ? eye.x : axis == 1 ? eye.y : eye.z;
                      front = (wk - pk) * (ek - pk) >= 0.0; }
    vec4 acc = vec4(c * a * w, a * w);
    oF = front ? acc : vec4(0.0); oB = front ? vec4(0.0) : acc;
    oM = front ? vec4(ra, 0.0, a * w * t, 0.0) : vec4(0.0, ra, 0.0, a * w * t);
  }`;
  const FS_COMP = `#version 300 es
  precision highp float; precision highp sampler2D; precision highp sampler3D;
  uniform sampler2D mcol; uniform sampler2D mnrm; uniform sampler2D mid; uniform sampler2D dep; uniform sampler2D aot;
  uniform sampler3D vol;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform vec3 ext;
  uniform vec3 bg; uniform int tomo; uniform int axis; uniform float spos; uniform float sthick; uniform float slab;
  uniform vec2 contrast; uniform int invert; uniform float talpha; uniform float sdens;
  uniform int useAO; uniform int useSh; uniform int outline; uniform float ow; uniform vec3 ocol; uniform int drawBox;
  uniform vec3 Lv; uniform vec4 lk;
  uniform float boxW; uniform float fog;
  uniform int useT; uniform sampler2D tF; uniform sampler2D tB; uniform sampler2D tM;
  ${UNPROJ}
  out vec4 o;
  float gray(vec3 p) {                                  // the tomogram at a box point: contrast, dense dark unless inverted
    float v = textureLod(vol, p / ext + 0.5, 0.0).r;
    float g = clamp((v - contrast.x) / max(contrast.y - contrast.x, 1e-4), 0.0, 1.0);
    return invert == 1 ? g : 1.0 - g;
  }
  vec2 boxHit(vec3 ro, vec3 rd) {
    vec3 inv = 1.0 / rd, t0 = (-0.5 * ext - ro) * inv, t1 = (0.5 * ext - ro) * inv;
    vec3 a = min(t0, t1), b = max(t0, t1);
    return vec2(max(max(a.x, a.y), max(a.z, 0.0)), min(min(b.x, b.y), b.z));
  }
  ${SHADOW}
  float aoBlur(ivec2 c, float d0) {
    float s = 0.0, w = 0.0; ivec2 mx = textureSize(aot, 0) - 1;
    for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) {
      ivec2 q = clamp(c + ivec2(i, j), ivec2(0), mx);
      float d = texelFetch(dep, q, 0).r, wt = abs(d - d0) < 0.002 ? 1.0 : 0.0;
      s += wt * texelFetch(aot, q, 0).r; w += wt;
    }
    return w > 0.0 ? s / w : 1.0;
  }
  vec3 fogged(vec3 c, float t) { return fog > 0.0 ? mix(c, bg, fog * clamp((t - dist + 0.6) / 1.6, 0.0, 1.0)) : c; }
  void over(inout vec3 col, inout float a, inout float tHit, vec4 L, float tL) {   // L premultiplied, over col
    col = L.rgb + (1.0 - L.a) * col; a = 1.0 - (1.0 - a) * (1.0 - L.a);
    if (L.a > 0.3) tHit = min(tHit, tL);
  }
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec2 ndc = (gl_FragCoord.xy - tile.xy) / tile.zw * 2.0 - 1.0;
    vec3 rdc = normalize(vec3(ndc.x * aspect / focal, ndc.y / focal, -1.0));
    vec3 ro = rot * vec3(-pan.x, -pan.y, dist) + ctr, rd = rot * rdc;
    float d = texelFetch(dep, c, 0).r;
    float tm = 1e9; vec3 molc = vec3(0.0); bool mol = d < 1.0;
    if (mol) {                                           // the molecule's light
      vec3 Pv = viewPos(gl_FragCoord.xy, d); tm = length(Pv);
      vec3 base = texelFetch(mcol, c, 0).rgb, n = normalize(texelFetch(mnrm, c, 0).xyz * 2.0 - 1.0);
      vec3 V = normalize(-Pv);
      float ao = useAO == 1 ? aoBlur(c, d) : 1.0;
      float sh = useSh == 1 ? shadowAt(ro + rd * tm) : 1.0;
      float dif = max(dot(n, Lv), 0.0), hl = pow(max(dot(n, normalize(Lv + V)), 0.0), 40.0);
      float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
      molc = base * (lk.x * ao + lk.y * dif * mix(0.35, 1.0, sh) + lk.z * max(dot(n, V), 0.0) * ao) + vec3(lk.w * hl * sh) - 0.12 * rim * base;
    }
    if (mol && outline == 1 && texelFetch(mid, c, 0).a > 0.75) {   // outlines: the copy id or the depth steps (types outlined)
      ivec2 mx = textureSize(mid, 0) - 1; vec4 id0 = texelFetch(mid, c, 0); float e = 0.0;
      for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) {
        if (abs(float(i)) > ow || abs(float(j)) > ow || (i == 0 && j == 0)) continue;
        ivec2 q = clamp(c + ivec2(i, j), ivec2(0), mx);
        vec4 id1 = texelFetch(mid, q, 0);
        if (any(greaterThan(abs(id1.rgb - id0.rgb), vec3(0.5 / 255.0)))) {
          float d1 = texelFetch(dep, q, 0).r;
          e = max(e, d1 > d + 1e-5 ? 1.0 : 0.0);
        }
      }
      molc = mix(molc, ocol, e * 0.85);
    }
    if (mol) molc = fogged(molc, tm);
    // the see-through copies (3b): a layer in front of the slice plane and one behind it, premultiplied, with coverage
    vec4 LF = vec4(0.0), LB = vec4(0.0); float tLF = 1e9, tLB = 1e9;
    if (useT == 1) {
      vec4 aF = texelFetch(tF, c, 0), aB = texelFetch(tB, c, 0), mm = texelFetch(tM, c, 0);
      if (aF.a > 1e-7) { tLF = mm.z / aF.a; float al = 1.0 - exp(-mm.x); LF = vec4(fogged(aF.rgb / aF.a, tLF) * al, al); }
      if (aB.a > 1e-7) { tLB = mm.w / aB.a; float al = 1.0 - exp(-mm.y); LB = vec4(fogged(aB.rgb / aB.a, tLB) * al, al); }
    }
    vec3 col = mol ? molc : bg; float a = mol ? 1.0 : 0.0; float tHit = mol ? tm : 1e9;   // back to front from here
    vec2 bh = boxHit(ro, rd);
    bool done = false;
    if (tomo == 1 && bh.x < bh.y) {                      // an orthoslice: the plane at spos of the axis, a mean over sthick
      int k = axis; float rdk = k == 0 ? rd.x : k == 1 ? rd.y : rd.z, rok = k == 0 ? ro.x : k == 1 ? ro.y : ro.z;
      float pk = (spos - 0.5) * (k == 0 ? ext.x : k == 1 ? ext.y : ext.z);
      float tp = abs(rdk) > 1e-6 ? (pk - rok) / rdk : -1.0;
      if (tp > bh.x - 1e-5 && tp < bh.y + 1e-5 && tp < tm) {
        vec3 hp = ro + rd * tp, nk = k == 0 ? vec3(1, 0, 0) : k == 1 ? vec3(0, 1, 0) : vec3(0, 0, 1);
        float g = 0.0; int m = int(clamp(sthick / max(boxW, 1e-6), 1.0, 15.0));
        for (int i = 0; i < 15; i++) { if (i >= m) break; float u = m == 1 ? 0.0 : (float(i) / float(m - 1) - 0.5) * sthick; g += gray(hp + nk * u); }
        g /= float(m);
        over(col, a, tHit, LB, tLB);                    // behind the plane, the plane at its opacity, in front of it
        over(col, a, tHit, vec4(vec3(g) * talpha, talpha), tp);
        over(col, a, tHit, LF, tLF);
        done = true;
      }
    } else if (tomo == 2 && bh.x < bh.y) {               // a slab: emission / absorption of the density in z range
      float z0 = (spos - 0.5) * ext.z - 0.5 * slab, z1 = z0 + slab;
      float t0 = bh.x, t1 = min(bh.y, tm);
      if (abs(rd.z) > 1e-6) { float ta = (z0 - ro.z) / rd.z, tb = (z1 - ro.z) / rd.z; t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb)); }
      else if (ro.z < z0 || ro.z > z1) t1 = t0 - 1.0;
      if (t1 > t0) {
        // the see-through copies as one layer at their mean depth among the density
        vec4 L = vec4(LF.rgb + (1.0 - LF.a) * LB.rgb, 1.0 - (1.0 - LF.a) * (1.0 - LB.a));
        float tL = LF.a + LB.a > 0.0 ? (tLF * LF.a + tLB * LB.a) / (LF.a + LB.a) : 1e9;
        bool ins = L.a <= 0.0; float tS = 1e9;
        float dt = max(boxW * 0.7, (t1 - t0) / 400.0); vec3 acc = vec3(0.0); float tr = 1.0;
        for (int i = 0; i < 400; i++) {
          float t = t0 + (float(i) + 0.5) * dt; if (t > t1 || tr < 0.02) break;
          if (!ins && t > tL) { acc += tr * L.rgb; tr *= 1.0 - L.a; ins = true; if (L.a > 0.3 && tS > 1e8) tS = tL; }
          float g = gray(ro + rd * t), dens = invert == 1 ? g : 1.0 - g;
          float al = (1.0 - exp(-sdens * dens * dens * dt / boxW)) * talpha;
          acc += tr * al * vec3(0.2 + 0.8 * dens); tr *= 1.0 - al;
          if (tS > 1e8 && tr < 0.6) tS = t;
        }
        if (mol && tm <= tS) { over(col, a, tHit, L, tL); }   // a copy before the density turns dense stays crisp (as before)
        else {
          if (!ins) { acc += tr * L.rgb; tr *= 1.0 - L.a; if (L.a > 0.3) tS = min(tS, tL); }
          col = acc + tr * col; a = 1.0 - tr * (1.0 - a); tHit = min(tHit, tS);
        }
        done = true;
      }
    }
    if (!done) { over(col, a, tHit, LB, tLB); over(col, a, tHit, LF, tLF); }
    if (drawBox == 1 && bh.x < bh.y) {                   // the tomogram's box edges
      vec3 e0 = ro + rd * bh.x, q = abs(e0) / (0.5 * ext);
      vec3 s = step(vec3(1.0 - 2.5 * boxW / ext), q);
      if (s.x + s.y + s.z >= 2.0 && bh.x < tHit) { col = mix(col, ocol * 0.5 + 0.5 * vec3(0.55), 0.6); a = max(a, 0.6); tHit = min(tHit, bh.x); }
    }
    float code = a > 0.0 ? clamp((tHit - dist + 1.0) / 2.0, 0.0, 0.99) : 1.0;
    o = vec4(col, code);
  }`;

  // The outlines as a layer of their own (opts.outlineLayer: the Studio): the copy id or the depth steps, as FS_COMP's, at
  // a width in px with an antialiased edge (coverage by the distance to the step), in each copy's own darker colour
  // (tint 1) or ocol, premultiplied; the screen pass lays it over the picture, regular or path traced (volume.js
  // lineTex / lineDepth: the mesh lines' hook - sceneAt, before grading and the lens), so a traced figure keeps the
  // outlines the tracer cannot draw. Layer 1 = the depth code 'none' (the surface's own depth stays)
  const FS_EDGE = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D mcol; uniform sampler2D mid; uniform sampler2D dep; uniform float ow; uniform vec3 ocol; uniform float tint;
  uniform float dark;
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oz;
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy), mx = textureSize(mid, 0) - 1;
    oz = vec4(1.0);
    float d = texelFetch(dep, c, 0).r; vec4 id0 = texelFetch(mid, c, 0);
    if (d >= 1.0 || id0.a < 0.75) { o = vec4(0.0); return; }
    int same = 0;                                       // (a speck of a copy - a few pixels through a membrane: no ring)
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
      if ((i != 0 || j != 0) && all(lessThan(abs(texelFetch(mid, clamp(c + ivec2(i, j), ivec2(0), mx), 0).rgb - id0.rgb), vec3(0.5 / 255.0)))) same++;
    if (same < 4) { o = vec4(0.0); return; }
    float e = 0.0; int r = int(ceil(ow + 0.5));
    for (int i = -4; i <= 4; i++) for (int j = -4; j <= 4; j++) {
      if (abs(i) > r || abs(j) > r || (i == 0 && j == 0)) continue;
      float dd = length(vec2(float(i), float(j))), w = clamp(ow + 0.5 - dd, 0.0, 1.0);
      if (w <= e) continue;
      ivec2 q = clamp(c + ivec2(i, j), ivec2(0), mx);
      vec4 id1 = texelFetch(mid, q, 0);
      if (any(greaterThan(abs(id1.rgb - id0.rgb), vec3(0.5 / 255.0))) && texelFetch(dep, q, 0).r > d + 1e-5) e = w;
    }
    vec3 col = mix(ocol, texelFetch(mcol, c, 0).rgb * dark, tint);
    o = vec4(col * e, e);
  }`;

  // The scene path traced (volume.js's progressive ray tracer through viewer.sceneTracer: RAY_GLSL's random numbers,
  // material, BSDF, environment, lens). Molecules and segmentations are triangles in a two-level BVH (placegeom
  // meshBlas / sceneTlas: one tree per mesh in its own Å, one over the copies with each copy's inverse transform, four
  // float textures): a ray is carried into each copy's frame it may meet, so 10k copies cost one tree, not 10k meshes.
  // Every ray - from the eye, toward the key light, the indirect bounces - meets the nearest copy, membrane or slice, so
  // copies shadow each other, the membranes and the slice, and light bounces between them. See-through types and
  // segmentations (opacity between 0 and 1): stochastic transparency - a ray passes a surface with probability 1 - a,
  // each sample anew, so the average is the opacity's alpha blend in depth order; only the surfaces facing the ray
  // (a copy's far side is culled, as the interactive layers do); shadow rays pass them the same way (a 40 % membrane
  // casts 40 % of a shadow). The slice: the tomogram's grey at its opacity (stochastic too), lit by the key light's
  // visibility (copies' shadows land on it) but not blocking light itself: a plane across the tomogram would otherwise
  // shadow every copy on its far side. The slab view, outlines and the fog's depth fade stay interactive / are
  // approximated (fog: as coverage, as the map tracer's).
  const FS_TRACE = () => window.CelerisVolume.RAY_GLSL + `
  uniform highp sampler2D tlN; uniform highp sampler2D tlI; uniform highp sampler2D blN; uniform highp sampler2D blP;
  uniform int nInst; uniform float epsW; uniform float hiId;
  uniform int pTomo; uniform int pAxis; uniform float pPos; uniform float pThick; uniform float pBoxW; uniform vec2 pContrast;
  uniform int pInvert; uniform float pAlpha; uniform int pBox; uniform vec3 pEdge; uniform float pFog;
  // the slab's cut (mode + 4 in a copy's flags: a segmentation cut at the slab's faces, FS_GEO_OF(true) traced): cutN,
  // cutR (box units along it); pCaps: its inside closed on the plane a ray enters the slab by
  uniform vec3 cutN; uniform vec2 cutR; uniform int pCaps; uniform float capShade;
  bool pmCap = false; vec3 pmCapN = vec3(0.0);           // (the nearest hit is a cap: its plane's normal)
  ivec2 tx(int i) { return ivec2(i & 4095, i >> 12); }
  ${RAMP.replace('vec3 ramp(', 'vec3 pmRamp(')}
  // (0xRRGGBB is a whole number already: round(), not floor(f + 0.5) - above 2^23 a float holds no halves, so f + 0.5
  // rounded up to the next even number: white 0xFFFFFF traced red, pale blue yellow-green)
  vec3 unpackColour(float f) { highp uint v = uint(round(abs(f))); return vec3(float(v >> 16u), float((v >> 8u) & 255u), float(v & 255u)) / 255.0; }
  vec3 octN(float f) {
    vec2 e = vec2(floor(f / 4096.0), mod(f, 4096.0)) / 4095.0 * 2.0 - 1.0;
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return normalize(v);
  }
  vec3 safeInv(vec3 d) { return 1.0 / mix(d, vec3(1e-12) * sign(d + vec3(1e-30)), lessThan(abs(d), vec3(1e-12))); }
  float nodeT(highp sampler2D N, int node, vec3 o, vec3 inv, float tmax) {
    vec3 lo = texelFetch(N, tx(2 * node), 0).xyz, hi = texelFetch(N, tx(2 * node + 1), 0).xyz;
    vec3 t1 = (lo - o) * inv, t2 = (hi - o) * inv, a = min(t1, t2), b = max(t1, t2);
    float tn = max(max(a.x, a.y), max(a.z, 0.0)), tf = min(min(b.x, b.y), min(b.z, tmax));
    return tn <= tf ? tn : 1e30;
  }
  // a copy's mesh (its BLAS from node root) along the ray in the copy's frame: the nearest triangle before tbest. cull: only
  // triangles facing the ray (outward winding); anyAlpha > 0: a shadow ray - the first triangle hit, passed with
  // probability 1 - anyAlpha
  int blasHit(int root, vec3 o, vec3 d, bool cull, float anyAlpha, float tmin, inout float tbest, out vec2 bc) {
    vec3 inv = safeInv(d);
    int stk[48]; float stt[48]; int sp = 0, node = root, hit = -1;
    bc = vec2(0.0);
    if (nodeT(blN, root, o, inv, tbest) >= 1e29) return -1;
    for (int it = 0; it < 4096; it++) {
      vec4 n0 = texelFetch(blN, tx(2 * node), 0), n1 = texelFetch(blN, tx(2 * node + 1), 0);
      bool descend = false;
      if (n1.w > 0.5) {
        int first = int(n0.w + 0.5), cnt = int(n1.w + 0.5);
        for (int j = 0; j < 8; j++) {
          if (j >= cnt) break;
          int k = 4 * (first + j);
          vec3 v0 = texelFetch(blP, tx(k), 0).xyz, e1 = texelFetch(blP, tx(k + 1), 0).xyz - v0, e2 = texelFetch(blP, tx(k + 2), 0).xyz - v0;
          vec3 pv = cross(d, e2); float det = dot(e1, pv);
          if (abs(det) < 1e-24 || (cull && det <= 0.0)) continue;
          vec3 s = o - v0; float u = dot(s, pv) / det; if (u < 0.0 || u > 1.0) continue;
          vec3 qv = cross(s, e1); float v = dot(d, qv) / det; if (v < 0.0 || u + v > 1.0) continue;
          float t = dot(e2, qv) / det;
          if (t > tmin && t < tbest) {
            if (anyAlpha > 0.0) { if (anyAlpha >= 0.999 || randomFloat() < anyAlpha) { tbest = t; return first + j; } continue; }
            tbest = t; hit = first + j; bc = vec2(u, v);
          }
        }
      } else {
        int l = node + 1, r = int(n0.w + 0.5);
        float tl = nodeT(blN, l, o, inv, tbest), tr = nodeT(blN, r, o, inv, tbest);
        if (tl > tr) { int x = l; l = r; r = x; float y = tl; tl = tr; tr = y; }
        if (tl < 1e29) { if (tr < 1e29 && sp < 48) { stk[sp] = r; stt[sp] = tr; sp++; } node = l; descend = true; }
      }
      if (!descend) {
        bool found = false;
        while (sp > 0) { sp--; if (stt[sp] < tbest) { node = stk[sp]; found = true; break; } }
        if (!found) break;
      }
    }
    return hit;
  }
  // every copy: the nearest triangle (shadow: any that blocks) before tbest -> its copy (texture index), primitive, barycentrics
  int copiesHit(vec3 o, vec3 d, bool shadow, inout float tbest, out int prim, out vec2 bc) {
    prim = -1; bc = vec2(0.0);
    if (nInst <= 0) return -1;
    vec3 inv = safeInv(d);
    int stk[48]; float stt[48]; int sp = 0, node = 0, copy = -1;
    if (nodeT(tlN, 0, o, inv, tbest) >= 1e29) return -1;
    for (int it = 0; it < 4096; it++) {
      vec4 n0 = texelFetch(tlN, tx(2 * node), 0), n1 = texelFetch(tlN, tx(2 * node + 1), 0);
      bool descend = false;
      if (n1.w > 0.5) {
        int first = int(n0.w + 0.5), cnt = int(n1.w + 0.5);
        for (int j = 0; j < 8; j++) {
          if (j >= cnt) break;
          int c = first + j;
          vec4 r0 = texelFetch(tlI, tx(4 * c), 0), r1 = texelFetch(tlI, tx(4 * c + 1), 0), r2 = texelFetch(tlI, tx(4 * c + 2), 0), m = texelFetch(tlI, tx(4 * c + 3), 0);
          float opa = mod(m.w, 256.0) / 255.0;
          vec3 rel = o - vec3(r0.w, r1.w, r2.w);
          vec3 ol = vec3(dot(r0.xyz, rel), dot(r1.xyz, rel), dot(r2.xyz, rel)), dl = vec3(dot(r0.xyz, d), dot(r1.xyz, d), dot(r2.xyz, d));
          vec2 uv; float t = tbest, tmin = 0.0;
          bool cut = m.w >= 1023.5;                        // (mode >= 4: cut at the slab's faces)
          if (cut) {
            // the nearest crossing past the ray's entry into the slab (same t in the copy's frame), wherever it is: in the
            // slab it is drawn - a back face as the cap at the entry; past the slab only a back face counts (the ray
            // crossed the slab inside the solid: the cap)
            float on = dot(o, cutN), dn = dot(d, cutN), tfar = 1e30;
            if (abs(dn) < 1e-12) { if (on < cutR.x || on > cutR.y) continue; }
            else { float ta = (cutR.x - on) / dn, tb = (cutR.y - on) / dn; tmin = max(0.0, min(ta, tb)); tfar = max(ta, tb); }
            if (tfar <= tmin || tmin >= tbest) continue;
            float tt = 1e30;
            int p = blasHit(int(m.x + 0.5), ol, dl, false, 0.0, tmin, tt, uv);
            if (p < 0) continue;
            int k = 4 * p;
            vec3 v0 = texelFetch(blP, tx(k), 0).xyz, ng = cross(texelFetch(blP, tx(k + 1), 0).xyz - v0, texelFetch(blP, tx(k + 2), 0).xyz - v0);
            bool back = dot(ng, dl) > 0.0, capHit = back && pCaps == 1 && tmin > 0.0;
            if (tt > tfar && !capHit) continue;
            float tc = capHit ? tmin : tt;
            if (tc >= tbest) continue;
            if (shadow && opa < 0.999 && randomFloat() >= opa) continue;
            tbest = tc; prim = p; bc = uv; copy = c; pmCap = capHit;
            if (capHit) pmCapN = dn > 0.0 ? -cutN : cutN;
            if (shadow) return copy;
            continue;
          }
          int p = blasHit(int(m.x + 0.5), ol, dl, opa < 0.999, shadow ? max(opa, 0.001) : 0.0, tmin, t, uv);
          if (p >= 0 && t < tbest) {
            tbest = t; prim = p; bc = uv; copy = c; pmCap = false;
            if (shadow) return copy;
          }
        }
      } else {
        int l = node + 1, r = int(n0.w + 0.5);
        float tl = nodeT(tlN, l, o, inv, tbest), tr = nodeT(tlN, r, o, inv, tbest);
        if (tl > tr) { int x = l; l = r; r = x; float y = tl; tl = tr; tr = y; }
        if (tl < 1e29) { if (tr < 1e29 && sp < 48) { stk[sp] = r; stt[sp] = tr; sp++; } node = l; descend = true; }
      }
      if (!descend) {
        bool found = false;
        while (sp > 0) { sp--; if (stt[sp] < tbest) { node = stk[sp]; found = true; break; } }
        if (!found) break;
      }
    }
    return copy;
  }
  // the surface of a copy hit: world point, normal (toward the ray), linear colour, opacity
  void copySurface(int copy, int prim, vec2 bc, vec3 o, vec3 d, float t, out vec3 p, out vec3 n, out vec3 colour, out float opa) {
    vec4 r0 = texelFetch(tlI, tx(4 * copy), 0), r1 = texelFetch(tlI, tx(4 * copy + 1), 0), r2 = texelFetch(tlI, tx(4 * copy + 2), 0), m = texelFetch(tlI, tx(4 * copy + 3), 0);
    int k = 4 * prim;
    vec4 a = texelFetch(blP, tx(k), 0), b = texelFetch(blP, tx(k + 1), 0), c = texelFetch(blP, tx(k + 2), 0), e = texelFetch(blP, tx(k + 3), 0);
    float w = 1.0 - bc.x - bc.y;
    vec3 nl = w * octN(a.w) + bc.x * octN(b.w) + bc.y * octN(c.w);
    n = normalize(r0.xyz * nl.x + r1.xyz * nl.y + r2.xyz * nl.z);       // the inverse transform's transpose
    if (dot(n, d) > 0.0) n = -n;
    p = o + d * t;
    int mode = int(floor(m.w / 256.0 + 0.001)); mode = mode >= 4 ? mode - 4 : mode;
    opa = mod(m.w, 256.0) / 255.0;
    vec3 col = unpackColour(m.y);
    if (mode == 1) col = pmRamp(e.x);
    else if (mode == 2) {                                 // a segmentation's label: placescene BASECOL's hue per piece
      float kk = floor(e.x * 255.0 + 0.5);
      if (kk > 0.5) { float h = fract(kk * 0.618034 + 0.08); col = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
                      col = mix(vec3(0.9), col, 0.45) * 0.95; }
    }
    if (abs(m.z - hiId) < 0.5) col = mix(col, vec3(1.0, 1.0, 0.6), 0.55);
    if (pmCap) { n = pmCapN; col *= capShade; }         // (a cap: flat on its plane, the piece's colour a shade darker)
    colour = pow(max(col, vec3(0.0)), vec3(2.2));
  }
  vec2 boxHit(vec3 ro, vec3 rd) {
    vec3 inv = safeInv(rd), t0 = (-0.5 * ext - ro) * inv, t1 = (0.5 * ext - ro) * inv;
    vec3 a = min(t0, t1), b = max(t0, t1);
    return vec2(max(max(a.x, a.y), max(a.z, 0.0)), min(min(b.x, b.y), b.z));
  }
  float grayAt(vec3 p) {
    float v = textureLod(vol, p / ext + 0.5, 0.0).r;
    float g = clamp((v - pContrast.x) / max(pContrast.y - pContrast.x, 1e-4), 0.0, 1.0);
    return pInvert == 1 ? g : 1.0 - g;
  }
  // the slice plane along the ray before tmax: its t (1e30: none) and grey (FS_COMP's mean over the thickness)
  float sliceHit(vec3 ro, vec3 rd, float tmax, out float g) {
    g = 0.0;
    if (pTomo != 1) return 1e30;
    vec2 bh = boxHit(ro, rd);
    if (!(bh.x < bh.y)) return 1e30;
    float rdk = pAxis == 0 ? rd.x : pAxis == 1 ? rd.y : rd.z, rok = pAxis == 0 ? ro.x : pAxis == 1 ? ro.y : ro.z;
    float pk = (pPos - 0.5) * (pAxis == 0 ? ext.x : pAxis == 1 ? ext.y : ext.z);
    float tp = abs(rdk) > 1e-9 ? (pk - rok) / rdk : -1.0;
    if (!(tp > max(bh.x, 1e-7) - 1e-5 && tp < bh.y + 1e-5 && tp < tmax)) return 1e30;
    vec3 hp = ro + rd * tp, nk = pAxis == 0 ? vec3(1, 0, 0) : pAxis == 1 ? vec3(0, 1, 0) : vec3(0, 0, 1);
    int m = int(clamp(pThick / max(pBoxW, 1e-6), 1.0, 15.0));
    for (int i = 0; i < 15; i++) { if (i >= m) break; float u = m == 1 ? 0.0 : (float(i) / float(m - 1) - 0.5) * pThick; g += grayAt(hp + nk * u); }
    g /= float(m);
    return tp;
  }
  // a display grey -> the linear radiance the screen pass shows as that grey (its 1 - exp(-x), gamma 2.2)
  float toRadiance(float g) { return displayToRadiance(vec3(min(g, 0.985))).r; }   // (RAY_GLSL: the screen pass's tone map inverted)
  // the nearest surface along the ray: 0 none, 1 a copy / segmentation, 2 the slice. See-through surfaces and the slice
  // are passed with probability 1 - their opacity (a new draw for each)
  int sceneHit(vec3 o, vec3 d, float tmax, out vec3 p, out vec3 n, out vec3 c, out float tAll, out float g) {
    tAll = 0.0; g = 0.0;
    bool slice = pTomo == 1 && pAlpha > 0.0 && randomFloat() < pAlpha;
    for (int layer = 0; layer < 8; layer++) {
      float t = max(tmax - tAll, 1e-6); int prim; vec2 bc;
      pmCap = false;
      int copy = copiesHit(o, d, false, t, prim, bc);
      float gs, ts = slice ? sliceHit(o, d, t, gs) : 1e30;   // (t: the nearer copy or the ray's remaining reach - occlusion's)
      if (ts < 1e29) { p = o + d * ts; n = -d; c = vec3(gs); g = gs; tAll += ts; return 2; }
      if (copy < 0) return 0;
      float opa;
      copySurface(copy, prim, bc, o, d, t, p, n, c, opa);
      tAll += t;
      if (opa >= 0.999 || randomFloat() < opa) return 1;
      o = p + d * epsW; tAll += epsW;                  // (the slice keeps this ray's draw)
    }
    return 0;
  }
  bool shadowed(vec3 o, vec3 d) { float t = rtLightT; int prim; vec2 bc; return copiesHit(o, d, true, t, prim, bc) >= 0; }
  void main() {
    rtBegin();
    vec3 eye, origin, direction;
    cameraRay(true, eye, origin, direction);
    vec3 primary = normalize(rot * vec3((uv.x + 2.0 * rtJitter.x / resolution.x) * aspect, uv.y + 2.0 * rtJitter.y / resolution.y, -focal));
    vec3 throughput = vec3(1), radiance = vec3(0); float coverage = 0.0, tFirst = 1e9;
    vec3 K = normalize(rot * keyDir); mat3 lightBasis = basis(K);
    for (int bounce = 0; bounce < 3; bounce++) {
      if (bounce > bounceCount) break;
      vec3 p, n, c; float tr, g;
      int kind = sceneHit(origin, direction, bounce == 0 ? 1e9 : aoReach(), p, n, c, tr, g);
      if (kind == 0) { if (bounce > 0) radiance += throughput * environment(direction); break; }
      if (bounce == 0) { tFirst = tr; coverage = 1.0 - pFog * clamp((tr - dist + 0.6) / 1.6, 0.0, 1.0); rtFirst(n, tr, kind == 2 ? vec3(0.0) : c); }
      else if (rtAO.y < 1.0) { radiance += throughput * (1.0 - rtAO.y) * environment(direction); throughput *= rtAO.y; }
      if (rtFirstOnly) break;                              // (volume.js RT_OUT 1 / 2: the first hit's normal, depth, albedo)
      if (kind == 2) {                                     // the slice: its grey, darker in the copies' shadows; it ends the path
        vec3 L = K;
        if (material.z > 0.0) { vec2 q = random2(); float ph = 6.2831853 * q.x, lr = material.z * sqrt(q.y); L = normalize(K + lightBasis * vec3(lr * cos(ph), lr * sin(ph), 0)); }
        float lit = lightParams.y > 0.0 && shadowed(p + K * epsW, L) ? 0.55 : 1.0;
        radiance += throughput * toRadiance(g) * lit;
        break;
      }
      vec3 view = -direction;
      radiance += throughput * ambientFill(n, c);
      rtHitP = p;
      vec3 L; vec3 l = directLight(n, view, c, L);
      if (dot(l, l) > 0.0 && !shadowed(p + n * epsW, L)) radiance += throughput * l;
      vec3 next = nextDirection(n, view); float pdf;
      vec3 f = bsdf(n, view, next, c, pdf);
      throughput *= f * max(dot(n, next), 0.0) / max(pdf, 1e-6);
      if (max(max(throughput.x, throughput.y), throughput.z) < 0.0001) break;
      origin = p + n * epsW; direction = next;
    }
    rtEnd(radiance, coverage);
    vec4 res = o;
    if (pBox == 1 && RT_OUT <= 0) {                        // the tomogram's box edges, as FS_COMP draws them
      vec2 bh = boxHit(eye, primary);
      if (bh.x < bh.y && bh.x < tFirst) {
        vec3 q = abs(eye + primary * bh.x) / (0.5 * ext), s = step(vec3(1.0 - 2.5 * pBoxW / ext), q);
        if (s.x + s.y + s.z >= 2.0) res = vec4(mix(res.rgb, displayToRadiance(pEdge), 0.6), max(res.a, 0.6));   // (premultiplied; pEdge: a display colour)
      }
    }
    o = res;
  }`;

  function attach(viewer, canvas, opts = {}) {
    if (!P || !window.CelerisVolume || !viewer.gl) throw new Error('no scene renderer');
    const gl = viewer.gl, vst = viewer.state, software = !!viewer.software;
    // (depth textures need no extension: DEPTH_COMPONENT32F is core); the see-through layers need RGBA16F targets -
    // without them a see-through type is drawn opaque
    const oitOK = !!gl.getExtension('EXT_color_buffer_float');
    const compile = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader'); return s; };
    const program = (vs, fs) => {
      const p = gl.createProgram(); gl.attachShader(p, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link');
      const locs = new Map(); p.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(p, n)); return locs.get(n); };
      return p;
    };
    const VSQ = window.CelerisVolume.VS;
    const pGeo = program(VS_GEO, FS_GEO), pSh = program(VS_SH, FS_SH), pAO = program(VSQ, FS_AO), pComp = program(VSQ, FS_COMP);
    const pOIT = oitOK ? program(VS_GEO, FS_OIT) : null;
    // (made at their first use: a cut segmentation's G-buffer / shadow programs, the outline layer's)
    let pGeoC = null, pShC = null, pEdge = null;
    const st = {types: new Map(), order: [], tomo: 'slice', axis: 'z', pos: 0.5, thick_a: 30, slab_a: 600, contrast: [0.25, 0.85], invert: false,
                alpha: 1, ao: !software, shadows: !software, outlines: true, outline_px: 1, light: 1, clip: false, box: true, detail: 1,
                budget: software ? 4e6 : 6e7, fog: 0, hi: -1, dead: false, geomRev: 0, vox: null, stats: {triangles: 0, ms: 0, lods: {}}, unit: null, shadowRes: software ? 1024 : 2048,
                // the Studio's: cut = {n: [x, y, z] (box axes, unit), lo, hi (box units along n), caps} - the copies whose
                // centre lies in the slab and the segmentations cut at its faces, whatever the tomogram shows (null: the
                // tomogram's own clip, above); outline layer settings (opts.outlineLayer): width (CSS px), colour, tint
                cut: null, capShade: 1.0, edge: {px: 1, color: [0.1, 0.1, 0.12], tint: 1, dark: 0.42}, traceView: !!opts.outlineLayer};
    // ------------------------------------------------------------------ targets
    const targets = new Map();
    function tex2(w, h, ifmt, fmt, ty, filt) {
      const x = gl.createTexture(); gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, x);
      gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, ty, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filt || gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filt || gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return x;
    }
    function target(w, h) {
      const key = w + 'x' + h; let t = targets.get(key); if (t) return t;
      for (const [k, o] of targets) { [o.col, o.nrm, o.id, o.dep, o.ao, o.tF, o.tB, o.tM, o.sd].forEach(x => x && gl.deleteTexture(x));
        [o.fbo, o.fboA, o.fboT, o.fboS].forEach(x => x && gl.deleteFramebuffer(x)); targets.delete(k); }
      const col = tex2(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), nrm = tex2(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), id = tex2(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      const dep = tex2(w, h, gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT), ao = tex2(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, col, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, nrm, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, id, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, dep, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('the scene target is incomplete');
      const fboA = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboA);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ao, 0);
      t = {col, nrm, id, dep, ao, fbo, fboA, w, h};
      t.sd = tex2(w, h, gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT); t.fboS = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, t.fboS);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t.sd, 0); gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
      if (oitOK) {                                     // 3b's layers, depth-tested against the opaque copies' depth
        t.tF = tex2(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT); t.tB = tex2(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT); t.tM = tex2(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
        t.fboT = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, t.fboT);
        [t.tF, t.tB, t.tM].forEach((x, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, x, 0));
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, dep, 0);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { [t.tF, t.tB, t.tM].forEach(x => gl.deleteTexture(x)); gl.deleteFramebuffer(t.fboT); t.fboT = null; }
      }
      targets.set(key, t); return t;
    }
    let shadow = null;
    function shadowTarget() {
      const n = st.shadowRes;
      if (shadow && shadow.n === n) return shadow;
      if (shadow) { gl.deleteTexture(shadow.dep); gl.deleteFramebuffer(shadow.fbo); }
      const dep = tex2(n, n, gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT, gl.NEAREST);
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, dep, 0);
      gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
      shadow = {dep, fbo, n}; return shadow;
    }
    // ------------------------------------------------------------------ types: meshes (per level of detail) and copies
    function typeOf(key) {
      let T = st.types.get(key);
      if (!T) {
        T = {key, lods: [], meshes: [], radius_a: 50, color: '#cccccc', visible: true, opacity: 1, outline: true, n: 0, ibuf: gl.createBuffer(), cbuf: gl.createBuffer(),
             idbuf: gl.createBuffer(), base: st.order.length * 1048576, lr: false};
        st.types.set(key, T); st.order.push(key);
      }
      return T;
    }
    function setMesh(key, lod, ab) {
      const T = typeOf(key), n = new DataView(ab).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, n)));
      let off = 4 + n;
      const V = new Float32Array(ab, off, 3 * head.nv); off += 12 * head.nv;
      const I = new Uint32Array(ab, off, 3 * head.nt); off += 12 * head.nt;
      const N = new Int8Array(ab, off, 3 * head.nv); off += Math.ceil(3 * head.nv / 4) * 4;
      const L = head.lr_range || head.labels ? new Uint8Array(ab, off, head.nv) : null;
      if (T.segment) outwardWinding(V, I, N);         // (gl_FrontFacing then tells a membrane's inside: the slab's caps)
      const old = T.meshes[lod]; if (old) { [old.vb, old.nb, old.ib, old.lb].forEach(b => b && gl.deleteBuffer(b)); gl.deleteVertexArray(old.vao); }
      const m = {V, nt: head.nt, nv: head.nv, vao: gl.createVertexArray(), vb: gl.createBuffer(), nb: gl.createBuffer(), ib: gl.createBuffer(), lb: L ? gl.createBuffer() : null, lr: head.lr_range || null, labels: !!head.labels, level: head.level,
                 cpu: {V, I, N, L}};                // (the ray tracer's BVH is built from these)
      gl.bindVertexArray(m.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.vb); gl.bufferData(gl.ARRAY_BUFFER, V, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.nb); gl.bufferData(gl.ARRAY_BUFFER, N, gl.STATIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.BYTE, true, 0, 0);
      if (L) { gl.bindBuffer(gl.ARRAY_BUFFER, m.lb); gl.bufferData(gl.ARRAY_BUFFER, L, gl.STATIC_DRAW); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, true, 0, 0); }
      else { gl.disableVertexAttribArray(2); gl.vertexAttrib1f(2, 0.5); }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW);
      bindInstances(T, m);
      gl.bindVertexArray(null);
      T.meshes[lod] = m; if (L && !head.labels) T.lr = true;
      st.geomRev++; viewer.redraw();
      return head;
    }
    // each triangle wound to agree with its vertices' outward normals (as placegeom.meshBlas does for the tracer): a
    // segmentation's surface nets are not, and the cut's caps take a back face as the membrane's inside
    function outwardWinding(V, I, N) {
      for (let k = 0; k < I.length; k += 3) {
        const a = 3 * I[k], b = 3 * I[k + 1], c = 3 * I[k + 2];
        const e1x = V[b] - V[a], e1y = V[b + 1] - V[a + 1], e1z = V[b + 2] - V[a + 2], e2x = V[c] - V[a], e2y = V[c + 1] - V[a + 1], e2z = V[c + 2] - V[a + 2];
        const gx = e1y * e2z - e1z * e2y, gy = e1z * e2x - e1x * e2z, gz = e1x * e2y - e1y * e2x;
        const s = gx * (N[a] + N[b] + N[c]) + gy * (N[a + 1] + N[b + 1] + N[c + 1]) + gz * (N[a + 2] + N[b + 2] + N[c + 2]);
        if (s < 0) { const t = I[k + 1]; I[k + 1] = I[k + 2]; I[k + 2] = t; }
      }
    }
    function bindInstances(T, m) {
      gl.bindVertexArray(m.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, T.ibuf);
      [[3, 0], [4, 12], [5, 24], [6, 36]].forEach(([loc, o]) => { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 48, o); gl.vertexAttribDivisor(loc, 1); });
      gl.bindBuffer(gl.ARRAY_BUFFER, T.cbuf); gl.enableVertexAttribArray(7); gl.vertexAttribPointer(7, 4, gl.UNSIGNED_BYTE, true, 0, 0); gl.vertexAttribDivisor(7, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, T.idbuf); gl.enableVertexAttribArray(8); gl.vertexAttribPointer(8, 1, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(8, 1);
      gl.bindVertexArray(null);
    }
    function setInstances(key, buf, rgba, index) {
      const T = typeOf(key);
      T.n = buf.length / 12; T.index = index; T.inst = buf; T.buf = buf; T.rgba = rgba; st.geomRev++; T.rev = (T.rev || 0) + 1;
      gl.bindBuffer(gl.ARRAY_BUFFER, T.ibuf); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, T.cbuf); gl.bufferData(gl.ARRAY_BUFFER, rgba, gl.DYNAMIC_DRAW);
      const ids = new Float32Array(T.n); for (let i = 0; i < T.n; i++) ids[i] = T.base + i;
      gl.bindBuffer(gl.ARRAY_BUFFER, T.idbuf); gl.bufferData(gl.ARRAY_BUFFER, ids, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      T.meshes.forEach(m => m && bindInstances(T, m));
      viewer.redraw();
    }
    function setColours(key, rgba) { const T = typeOf(key); T.rgba = rgba; st.geomRev++; T.rev = (T.rev || 0) + 1; gl.bindBuffer(gl.ARRAY_BUFFER, T.cbuf); gl.bufferData(gl.ARRAY_BUFFER, rgba, gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null); viewer.redraw(); }
    // ------------------------------------------------------------------ frame
    const mat3 = q => { const [x, y, z, w] = q; return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]; };
    const norm = v => { const n = Math.hypot(...v) || 1; return v.map(x => x / n); };
    const mulR = (R, v) => [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2], R[2] * v[0] + R[5] * v[1] + R[8] * v[2]];   // column-major R v
    function pxPerA(h) {
      const hd = vst.head, u = st.unit; if (!hd || !u) return 1;
      const k = P.boxPerA(hd, u)[0];
      return h / (2 * vst.dist / 1.8) * k;
    }
    // the copies a type draws: all, or those whose centre lies in the slab (cached per copies and clip)
    function drawnCount(T) {
      if (T.segment || !clipOn() || !T.buf) return T.n;
      const C = clipRange(), key = [T.rev, C.n, C.lo, C.hi].join('|');
      if (T.inKey !== key) {
        let k = 0; const B = T.buf, n = C.n;
        for (let i = 0; i < T.n; i++) { const q = 12 * i, z = B[q] * n[0] + B[q + 1] * n[1] + B[q + 2] * n[2]; if (z >= C.lo && z <= C.hi) k++; }
        T.inKey = key; T.nIn = k;
      }
      return T.nIn;
    }
    function lodOf(T, h, budget, keepWant = false) {
      const avail = T.lods.map((l, i) => T.meshes[i] ? l : {triangles: Infinity});
      const pa = pxPerA(h) * (st.detail || 1), n = drawnCount(T);   // detail > 1: finer surfaces than the screen needs (figures)
      let k = P.lodFor(T.lods, pa, T.radius_a, n, budget);
      while (k < T.lods.length - 1 && !T.meshes[k]) k++;
      if (!T.meshes[k]) k = T.meshes.findIndex(m => !!m);
      if (!keepWant) T.want = P.lodFor(T.lods, pa, T.radius_a, n, budget);   // (the shadow pass's coarser choice is not the view's)
      return k >= 0 && avail ? k : -1;
    }
    function setCam(p, w, h) {
      const u = p.U;
      gl.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]);
      const L = viewer.lens || {eye: vst.dist, focal: 1.8};
      depthRange(L.eye);
      gl.uniform1f(u('dist'), L.eye); gl.uniform1f(u('focal'), L.focal); gl.uniform1f(u('aspect'), w / h); gl.uniform1f(u('zA'), ZA); gl.uniform1f(u('zB'), ZB);
    }
    // the copies kept by "molecules only near the slice": their centre's coordinate along the axis within lo .. hi (box
    // units); the Studio's slab (st.cut): along any direction n, whatever the tomogram shows
    function clipRange() {
      if (st.cut) return {on: true, n: st.cut.n, lo: st.cut.lo, hi: st.cut.hi};
      const hd = vst.head, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      const ax = {x: 0, y: 1, z: 2}[st.axis] ?? 2;
      const kz = P.boxPerA(hd, st.unit)[ax], c = (st.pos - 0.5) * ext[ax], hw = st.tomo === 'slab' ? 0.5 * st.slab_a * kz : (0.5 * st.thick_a + clipPad()) * kz;
      return {on: !!st.clip && st.tomo !== 'off', n: [ax === 0 ? 1 : 0, ax === 1 ? 1 : 0, ax === 2 ? 1 : 0], lo: c - hw, hi: c + hw};
    }
    const clipOn = () => !!st.cut || (!!st.clip && st.tomo !== 'off');
    const cutSeg = T => !!st.cut && !!T.segment;       // (a segmentation cut at the slab's faces, per fragment)
    function clipUniforms(p) {
      const C = clipRange();
      gl.uniform1i(p.U('useClip'), C.on ? 1 : 0);
      gl.uniform3f(p.U('clipAx'), ...C.n);
      gl.uniform2f(p.U('zclip'), C.lo, C.hi);
    }
    function eyeWorld() {
      const L = viewer.lens || {eye: vst.dist};
      return mulR(mat3(vst.q), [-vst.pan[0], -vst.pan[1], L.eye]).map((v, k) => v + vst.ctr[k]);
    }
    function cutUniforms(p, withCaps) {
      const c = st.cut || {n: [0, 0, 1], lo: -1e9, hi: 1e9, caps: false};
      gl.uniform3f(p.U('cutN'), ...c.n); gl.uniform2f(p.U('cutR'), c.lo, c.hi);
      if (withCaps) { gl.uniform3f(p.U('eyeW'), ...eyeWorld()); gl.uniform1i(p.U('caps'), c.caps !== false ? 1 : 0); gl.uniform1f(p.U('capShade'), st.capShade); }
    }
    const clipPad = () => Math.max(...[...st.types.values()].filter(T => !T.segment).map(T => T.radius_a), 0);
    function lightFrame() {
      const R = mat3(vst.q),g=vst.graphics,a=g.azimuth*Math.PI/180,e=g.elevation*Math.PI/180;
      const Lv=st.graphicsLight?norm([Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e)]):norm([-0.45,0.6,0.66]),L=norm(mulR(R,Lv));
      const up = Math.abs(L[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      const lx = norm([up[1] * L[2] - up[2] * L[1], up[2] * L[0] - up[0] * L[2], up[0] * L[1] - up[1] * L[0]]);
      const ly = [L[1] * lx[2] - L[2] * lx[1], L[2] * lx[0] - L[0] * lx[2], L[0] * lx[1] - L[1] * lx[0]];
      const sh = vst.head.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      const Rs = 0.5 * Math.hypot(...ext) + 0.05;
      const view = Math.min(Rs, 1.25 * vst.dist / 1.8 * Math.max(1, canvas.clientWidth / Math.max(canvas.clientHeight, 1)));
      const c = mulR(R, [-vst.pan[0], -vst.pan[1], 0]).map((v, k) => v + vst.ctr[k]);
      return {L, lx, ly, lz: L, lc: c, lr: Math.max(view, 0.05), Lv};
    }
    // which copies a pass draws: 'opaque' (passes 1 - 3), 'trans' (3b: opacity between 0 and 1) or 'pick' (the opaque
    // ones and the see-through molecules, not see-through segmentations: a click through a faded membrane names the copy
    // behind it); opacity 0 is never drawn
    const seeThrough = T => st.oitLive && T.opacity > 0 && T.opacity < 0.999;
    function drawCopies(p, h, budget, coarser, which = 'opaque', only = null) {
      let tri = 0; const clip1 = clipOn() ? 1 : 0, uc = p.U('useClip'), uo = p.U('olk'), us = p.U('segCut');
      for (const key of st.order) {
        const T = st.types.get(key); if (!T.visible || !T.n || !(T.opacity > 0)) continue;
        if (only && !only(T)) continue;
        const tr = seeThrough(T);
        if (which === 'opaque' ? tr : which === 'trans' ? !tr : tr && T.segment) continue;
        if (uc) gl.uniform1i(uc, T.segment ? 0 : clip1);          // (a segmentation is not dropped by its centre: cut per fragment)
        if (uo) gl.uniform1f(uo, T.outline === false ? 0.5 : 1.0);
        if (us) gl.uniform1i(us, cutSeg(T) ? 1 : 0);
        let k = lodOf(T, h, budget, coarser); if (k < 0) continue;
        if (coarser) { k = Math.min(T.lods.length - 1, k + 1); while (k > 0 && !T.meshes[k]) k--; if (!T.meshes[k]) continue; }
        const m = T.meshes[k];
        if (p === pGeo || p === pOIT) gl.uniform1i(p.U('lrMode'), m.labels ? (T.byLabel === false ? 0 : 2) : st.colorLR && m.lr ? 1 : 0);
        if (p === pOIT) gl.uniform1f(p.U('opa'), T.opacity);
        gl.bindVertexArray(m.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, 3 * m.nt, gl.UNSIGNED_INT, 0, T.n);
        tri += m.nt * T.n; if (!coarser) st.stats.lods[key] = k;
      }
      gl.bindVertexArray(null);
      return tri;
    }
    function lightK() {                                // ambient, key, fill, highlight
      const L = st.light === 0 ? [0.55, 0.45, 0.25, 0.15] : [0.42, 0.62, 0.12, 0.22], g = vst.graphics, on = !!st.graphicsLight;
      return [L[0] * (on ? g.ambient : 1), L[1] * (on ? g.key : 1), L[2], L[3] * (on ? g.specular : 1)];
    }
    function geometry(tg, w, h, budget, which) {      // pass 1 into the G-buffer: colour, normal, copy id, depth
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo); gl.viewport(0, 0, w, h);
      gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
      gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(pGeo); setCam(pGeo, w, h); clipUniforms(pGeo); gl.uniform1f(pGeo.U('hiId'), st.hi);
      let tri = drawCopies(pGeo, h, budget, false, which, st.cut ? T => !T.segment : null);
      if (st.cut && [...st.types.values()].some(T => T.segment && T.visible && T.n)) {   // the cut segmentations, capped
        if (!pGeoC) pGeoC = program(VS_GEO, FS_GEO_OF(true));
        const lods = Object.assign({}, st.stats.lods);
        // 1. their nearest fragment per pixel (true depth) into tg.sd; 2. only that one into the G-buffer, a back face
        // as the cap on the plane the ray entered the slab by
        gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboS); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.useProgram(pGeoC); setCam(pGeoC, w, h); clipUniforms(pGeoC); gl.uniform1f(pGeoC.U('hiId'), st.hi); cutUniforms(pGeoC, true);
        gl.uniform1i(pGeoC.U('prePass'), 1);
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, tg.ao); gl.uniform1i(pGeoC.U('sdep'), 15);   // (unread in the pre-pass)
        drawCopies(pGeoC, h, budget, false, which, T => !!T.segment);
        gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo);
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, tg.sd); gl.uniform1i(pGeoC.U('prePass'), 0);
        tri += drawCopies(pGeoC, h, budget, false, which, T => !!T.segment);
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
        st.stats.lods = Object.assign(lods, st.stats.lods);
      }
      return tri;
    }
    function scene(w, h) {
      if (st.dead || !vst.head || !st.unit) return;
      const t0 = performance.now();
      const target0 = gl.getParameter(gl.FRAMEBUFFER_BINDING), tg = target(w, h);
      const hd = vst.head, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      // (path traced at the view's levels - st.traceView, the outline layer's - and still: the levels the pixels want,
      // whatever their triangles; the raster draws them once per traced picture)
      const tracedStill = st.traceView && vst.graphics && vst.graphics.raytrace === 'progressive' && !vst.rtScreenOff && !vst.moving && !vst.coarse;
      const budget = vst.coarse ? st.budget / 4 : tracedStill ? Infinity : st.budget;
      st.oitLive = !!tg.fboT;
      // 1. geometry
      st.stats.lods = {};
      const tri = geometry(tg, w, h, budget, 'opaque');
      // 2. shadow map
      const LF = lightFrame(), useSh = st.shadows && st.light > 0 && !vst.coarse && tri > 0;
      if (useSh) {
        const S = shadowTarget();
        gl.bindFramebuffer(gl.FRAMEBUFFER, S.fbo); gl.viewport(0, 0, S.n, S.n); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
        const shadowWith = (p, only) => {
          gl.useProgram(p); clipUniforms(p);
          gl.uniform3f(p.U('lx'), ...LF.lx); gl.uniform3f(p.U('ly'), ...LF.ly); gl.uniform3f(p.U('lz'), ...LF.lz); gl.uniform3f(p.U('lc'), ...LF.lc); gl.uniform1f(p.U('lr'), LF.lr);
          drawCopies(p, h, budget / 2, true, 'opaque', only);
        };
        shadowWith(pSh, st.cut ? T => !T.segment : null);
        if (st.cut && [...st.types.values()].some(T => T.segment && T.visible && T.n)) {
          if (!pShC) pShC = program(VS_SH, FS_SH_CUT);
          gl.useProgram(pShC); cutUniforms(pShC, false); shadowWith(pShC, T => !!T.segment);
        }
      }
      gl.disable(gl.DEPTH_TEST);
      // 3. ambient occlusion
      const useAO = st.ao && !vst.coarse && tri > 0;
      if (useAO) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboA); gl.viewport(0, 0, w, h);
        gl.useProgram(pAO); const u = pAO.U;
        gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, tg.dep); gl.uniform1i(u('dep'), 9);
        gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.nrm); gl.uniform1i(u('nrm'), 10);
        const rA = Math.max(...[...st.types.values()].filter(T => T.visible && T.n).map(T => T.radius_a), 20);
        gl.uniform1f(u('radius'), 0.45 * rA * P.boxPerA(hd, st.unit)[0]); gl.uniform1i(u('ns'), software ? 8 : 16); gl.uniform1f(u('strength'), 1.15*(st.graphicsLight?vst.graphics.ao:1));
        gl.uniform1f(u('zA'), ZA); gl.uniform1f(u('zB'), ZB); gl.uniform1f(u('aspect'), w / h); gl.uniform4f(u('tile'), 0, 0, w, h); gl.uniform1f(u('focal'), (viewer.lens || {focal: 1.8}).focal);
        gl.bindVertexArray(null); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      // 3b. the see-through copies: order-independent layers over the opaque copies' depth
      let triT = 0;
      if (st.oitLive && [...st.types.values()].some(T => T.visible && T.n && seeThrough(T))) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboT); gl.viewport(0, 0, w, h);
        for (let i = 0; i < 3; i++) gl.clearBufferfv(gl.COLOR, i, [0, 0, 0, 0]);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(false);
        gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE);
        gl.useProgram(pOIT); const u = pOIT.U;
        setCam(pOIT, w, h); clipUniforms(pOIT); cutUniforms(pOIT, false); gl.uniform1f(u('hiId'), st.hi);
        gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, useSh ? shadow.dep : tg.ao); gl.uniform1i(u('shm'), 14);
        gl.uniform1i(u('useSh'), useSh ? 1 : 0);
        gl.uniform3f(u('lx'), ...LF.lx); gl.uniform3f(u('ly'), ...LF.ly); gl.uniform3f(u('lz'), ...LF.lz); gl.uniform3f(u('lc'), ...LF.lc); gl.uniform1f(u('lr'), LF.lr);
        gl.uniform3f(u('Lv'), ...LF.Lv); gl.uniform4f(u('lk'), ...lightK());
        const R = mat3(vst.q), eye = mulR(R, [-vst.pan[0], -vst.pan[1], vst.dist]).map((v, k) => v + vst.ctr[k]);
        const ax = {x: 0, y: 1, z: 2}[st.axis] ?? 2, Rs = 0.5 * Math.hypot(...ext) + 0.05;
        gl.uniform1i(u('split'), st.tomo === 'slice' ? 1 : 0); gl.uniform1i(u('axis'), ax); gl.uniform1f(u('pk'), (st.pos - 0.5) * ext[ax]);
        gl.uniform3f(u('eye'), ...eye); gl.uniform2f(u('drange'), Math.max(0, Math.hypot(...eye) - Rs), 2 * Rs);
        triT = drawCopies(pOIT, h, budget, false, 'trans');
        gl.disable(gl.BLEND); gl.depthMask(true); gl.disable(gl.DEPTH_TEST);
        gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, null);
      }
      // 4. composite into the viewer's scene target
      gl.bindFramebuffer(gl.FRAMEBUFFER, target0); gl.viewport(0, 0, w, h);
      gl.useProgram(pComp); const u = pComp.U;
      setCam(pComp, w, h); gl.uniform4f(u('tile'), 0, 0, w, h); gl.uniform3f(u('ext'), ...ext);
      [[tg.col, 9, 'mcol'], [tg.nrm, 10, 'mnrm'], [tg.id, 11, 'mid'], [tg.dep, 12, 'dep'], [tg.ao, 13, 'aot'], [(shadow || {}).dep || tg.ao, 14, 'shm']].forEach(([t, k, nm]) => {
        gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u(nm), k); });
      [[tg.tF, 16, 'tF'], [tg.tB, 17, 'tB'], [tg.tM, 18, 'tM']].forEach(([t, k, nm]) => {
        gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, triT > 0 && t ? t : tg.ao); gl.uniform1i(u(nm), k); });
      gl.uniform1i(u('useT'), triT > 0 ? 1 : 0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, vst.texV); gl.uniform1i(u('vol'), 0);
      const lk = vst.look, bg = vst.bgOut === 'white' ? [1, 1, 1] : lk.bg;
      gl.uniform3f(u('bg'), ...bg);
      gl.uniform1i(u('tomo'), {slice: 1, slab: 2}[st.tomo] || 0); gl.uniform1i(u('axis'), {x: 0, y: 1, z: 2}[st.axis] ?? 2);
      gl.uniform1f(u('spos'), st.pos);
      const kA = P.boxPerA(hd, st.unit)[2], boxW = 1 / m;
      gl.uniform1f(u('sthick'), Math.max(st.thick_a * kA, 0)); gl.uniform1f(u('slab'), st.slab_a * kA); gl.uniform1f(u('boxW'), boxW);
      gl.uniform2f(u('contrast'), st.contrast[0], st.contrast[1]); gl.uniform1i(u('invert'), st.invert ? 1 : 0);
      gl.uniform1f(u('talpha'), st.alpha); gl.uniform1f(u('sdens'), st.slabDensity || 0.6);
      gl.uniform1i(u('useAO'), useAO ? 1 : 0); gl.uniform1i(u('useSh'), useSh ? 1 : 0);
      gl.uniform1i(u('outline'), st.outlines && !opts.outlineLayer ? 1 : 0); gl.uniform1f(u('ow'), Math.max(1, Math.round(st.outline_px * w / Math.max(canvas.clientWidth, 1))));
      gl.uniform3f(u('ocol'), ...(vst.bgOut === 'white' || (bg[0] + bg[1] + bg[2]) > 1.5 ? [0.1, 0.1, 0.12] : [0.02, 0.02, 0.03]));
      gl.uniform1i(u('drawBox'), st.box ? 1 : 0); gl.uniform1f(u('fog'), st.fog);
      gl.uniform3f(u('lx'), ...LF.lx); gl.uniform3f(u('ly'), ...LF.ly); gl.uniform3f(u('lz'), ...LF.lz); gl.uniform3f(u('lc'), ...LF.lc); gl.uniform1f(u('lr'), LF.lr);
      gl.uniform3f(u('Lv'), ...LF.Lv);
      gl.uniform4f(u('lk'), ...lightK());
      gl.bindVertexArray(null); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      for (let k = 9; k <= 18; k++) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, null); }
      gl.activeTexture(gl.TEXTURE0);
      if (opts.outlineLayer) edgeLayer(tg, w, h, target0);
      st.stats.triangles = tri + triT; st.stats.see_through = triT; st.stats.ms = performance.now() - t0; st.lastTarget = tg;
      if (opts.onFrame) try { opts.onFrame(st.stats); } catch (e) { /* the page's */ }
    }
    // the outline layer (opts.outlineLayer): FS_EDGE into a colour + 'depth' pair of the frame's size, given to the screen
    // pass as volume.js's line layer (vst.lineTex / lineDepth), so the same outlines lie over the traced picture
    let edgeT = null;
    function edgeLayer(tg, w, h, back) {
      if (!st.outlines || !(tri0(tg))) { vst.lineTex = null; vst.lineDepth = null; return; }
      if (!edgeT || edgeT.w !== w || edgeT.h !== h) {
        if (edgeT) { gl.deleteTexture(edgeT.col); gl.deleteTexture(edgeT.z); gl.deleteFramebuffer(edgeT.fbo); }
        const col = tex2(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST), z = tex2(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST);
        const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, col, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, z, 0);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        edgeT = {col, z, fbo, w, h, ok: gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE};
      }
      if (!edgeT.ok) { gl.bindFramebuffer(gl.FRAMEBUFFER, back); vst.lineTex = null; vst.lineDepth = null; return; }
      if (!pEdge) pEdge = program(VSQ, FS_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, edgeT.fbo); gl.viewport(0, 0, w, h); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
      gl.useProgram(pEdge); const u = pEdge.U, E = st.edge;
      [[tg.col, 9, 'mcol'], [tg.id, 11, 'mid'], [tg.dep, 12, 'dep']].forEach(([t, k, nm]) => { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u(nm), k); });
      gl.uniform1f(u('ow'), Math.max(0.35, Math.min(4, E.px * w / Math.max(canvas.clientWidth, 1))));
      gl.uniform3f(u('ocol'), ...E.color); gl.uniform1f(u('tint'), E.tint); gl.uniform1f(u('dark'), E.dark);
      gl.bindVertexArray(null); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      for (const k of [9, 11, 12]) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, null); }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, back); gl.viewport(0, 0, w, h);
      vst.lineTex = edgeT.col; vst.lineDepth = edgeT.z; st.stats.edge = [w, h];
    }
    const tri0 = () => [...st.types.values()].some(T => T.visible && T.n && T.opacity > 0);
    function pick(cx, cy) {
      const tg = st.lastTarget; if (!tg) return null;
      const r = canvas.getBoundingClientRect(), x = Math.floor((cx - r.left) / r.width * tg.w), y = Math.floor((1 - (cy - r.top) / r.height) * tg.h);
      if (x < 0 || y < 0 || x >= tg.w || y >= tg.h) return null;
      const keep = gl.getParameter(gl.FRAMEBUFFER_BINDING), px = new Uint8Array(4);
      const see = [...st.types.values()].some(T => T.visible && T.n && seeThrough(T));
      if (see) { const lods = st.stats.lods; geometry(tg, tg.w, tg.h, st.budget, 'pick'); st.stats.lods = lods; gl.disable(gl.DEPTH_TEST); }
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo); gl.readBuffer(gl.COLOR_ATTACHMENT2);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.bindFramebuffer(gl.FRAMEBUFFER, keep);
      if (see) viewer.redraw();                        // (the G-buffer of the frame again: opaque copies only)
      const k = px[0] + 256 * px[1] + 65536 * px[2] - 1;
      if (k < 0) return null;
      const ti = Math.floor(k / 1048576), key = st.order[ti]; if (!key) return null;
      const T = st.types.get(key), i = k - T.base;
      return {type: key, index: T.index ? T.index[i] : i, id: k};
    }
    // ------------------------------------------------------------------ the path tracer (volume.js FS_RAY, state.traceScene)
    // The molecules' first hits from this pass's own G-buffer (its colour is unlit); the rays after them see a voxel proxy
    // of every shown copy (the coarsest mesh's vertices of each, splatted over the tomogram's box at <= 192 voxels a
    // side, at most ~4 M points: a shell, which is what a shadow ray needs). The tomogram is no surface: where a slice,
    // slab or box edge lies in front of a molecule the regular picture shows (over: traced only where the molecule is the
    // front-most thing, blended by coverage elsewhere).
    function sceneVoxels() {
      const hd = vst.head, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m], C = clipRange();
      const key = [st.geomRev, String(sh), C.on ? [...C.n, C.lo, C.hi].join(',') : '', [...st.types.values()].map(T => T.visible && T.opacity > 0 ? 1 : 0).join('')].join('|');
      const along = (B, b) => B[b] * C.n[0] + B[b + 1] * C.n[1] + B[b + 2] * C.n[2];
      if (st.vox && st.vox.key === key && st.vox.head === hd) return st.vox;
      const t0 = performance.now(), budget = software ? 2e6 : 16e6;     // voxels (RGBA8: 8 / 64 MB)
      const jobs = [];
      let total = 0;
      for (const T of st.types.values()) {
        if (!T.visible || !T.n || !T.inst || !(T.opacity > 0)) continue;
        let mesh = null; for (let k = T.meshes.length - 1; k >= 0 && !mesh; k--) if (T.meshes[k] && T.meshes[k].V) mesh = T.meshes[k];
        if (!mesh) continue;
        jobs.push([T, mesh]); total += T.n * mesh.nv;
      }
      // the proxy's own box: around the shown copies (a micrograph's box is flat and its copies stand out of it), cubic voxels
      // as fine as the budget allows (at most 1024 a side): a 4,700 A micrograph field with copies 400 A deep got 7 A voxels
      // (49 A at 96 a side: a 137 A channel was 3 voxels, its shadow a block)
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], kA = P.boxPerA(hd, st.unit)[0];
      for (const [T, mesh] of jobs) {
        const B = T.inst, r = T.segment ? 0 : T.radius_a * kA * 1.1;
        if (T.segment) {                               // a segmentation: its own vertices (one copy at the tomogram)
          const V = mesh.V, b = 0;
          for (let v = 0; v < mesh.nv; v += 7) for (let a = 0; a < 3; a++) {
            const w = B[b + a] + B[b + 3 + a] * V[3 * v] + B[b + 6 + a] * V[3 * v + 1] + B[b + 9 + a] * V[3 * v + 2];
            lo[a] = Math.min(lo[a], w); hi[a] = Math.max(hi[a], w);
          }
          continue;
        }
        for (let i = 0; i < T.n; i++) {
          const b = 12 * i;
          if (C.on) { const z = along(B, b); if (z < C.lo || z > C.hi) continue; }
          for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], B[b + a] - r); hi[a] = Math.max(hi[a], B[b + a] + r); }
        }
      }
      if (!(lo[0] < hi[0])) for (let a = 0; a < 3; a++) { lo[a] = -ext[a] / 2; hi[a] = ext[a] / 2; }
      const span = [0, 1, 2].map(a => Math.max(hi[a] - lo[a], 1e-6));
      const vs = Math.max(Math.cbrt(span[0] * span[1] * span[2] / budget), Math.max(...span) / 1020);
      for (let a = 0; a < 3; a++) { lo[a] -= 2 * vs; hi[a] += 2 * vs; }
      const dims = lo.map((l, a) => Math.max(4, Math.ceil((hi[a] - l) / vs))), size = dims.map(d => d * vs);
      const [nx, ny, nz] = dims, data = new Uint8Array(nx * ny * nz * 4);
      const stride = Math.max(1, Math.ceil(total / 4e6));
      for (const [T, mesh] of jobs) {
        // a ball per vertex, wide enough to close the shell between the coarse mesh's vertices (spacing ~ sqrt(4 pi r^2 / nv))
        const sp = T.segment ? 0 : Math.sqrt(4 * Math.PI / Math.max(mesh.nv, 1)) * T.radius_a * kA;
        const R = Math.max(0.75, 0.6 * sp / vs), Rc = Math.ceil(R + 0.5);
        const B = T.inst, V = mesh.V, col = T.rgba || new Uint8Array(4), oneCol = col.length < 4 * T.n;
        for (let i = 0; i < T.n; i++) {
          const b = 12 * i;
          if (C.on && !T.segment) { const z = along(B, b); if (z < C.lo || z > C.hi) continue; }
          const c = oneCol ? 0 : 4 * i, r = col[c] || 200, g = col[c + 1] || 200, bl = col[c + 2] || 200;
          for (let v = (i % stride); v < mesh.nv; v += stride) {
            const x = V[3 * v], y = V[3 * v + 1], z = V[3 * v + 2];
            const wx = B[b] + B[b + 3] * x + B[b + 6] * y + B[b + 9] * z, wy = B[b + 1] + B[b + 4] * x + B[b + 7] * y + B[b + 10] * z, wz = B[b + 2] + B[b + 5] * x + B[b + 8] * y + B[b + 11] * z;
            const gx = (wx - lo[0]) / vs - 0.5, gy = (wy - lo[1]) / vs - 0.5, gz = (wz - lo[2]) / vs - 0.5;
            const x0 = Math.max(0, Math.floor(gx - Rc)), x1 = Math.min(nx - 1, Math.ceil(gx + Rc)), y0 = Math.max(0, Math.floor(gy - Rc)), y1 = Math.min(ny - 1, Math.ceil(gy + Rc));
            const z0 = Math.max(0, Math.floor(gz - Rc)), z1 = Math.min(nz - 1, Math.ceil(gz + Rc));
            for (let kz = z0; kz <= z1; kz++) for (let ky = y0; ky <= y1; ky++) {
              const dyz = (ky - gy) * (ky - gy) + (kz - gz) * (kz - gz), row = (kz * ny + ky) * nx;
              for (let kx = x0; kx <= x1; kx++) {
                const val = 0.5 + R - Math.sqrt(dyz + (kx - gx) * (kx - gx));
                if (val <= 0) continue;
                const a = Math.min(255, Math.round(255 * Math.min(1, val))), q = 4 * (row + kx);
                if (a <= data[q + 3]) continue;
                data[q] = Math.round(r * a / 255); data[q + 1] = Math.round(g * a / 255); data[q + 2] = Math.round(bl * a / 255); data[q + 3] = a;
              }
            }
          }
        }
      }
      if (!st.vox) st.vox = {tex: gl.createTexture()};
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, st.vox.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, nx, ny, nz, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      Object.assign(st.vox, {key, head: hd, dims, lo, size, ms: performance.now() - t0, stride});
      st.stats.voxel_ms = st.vox.ms;
      return st.vox;
    }
    function traceReason() {
      const shown = [...st.types.values()].filter(T => T.visible && T.n && T.opacity > 0);
      if (!shown.length) return 'Show a molecule type to ray-trace it.';
      // (a see-through copy is not in the G-buffer: traced, the opaque copies behind it would cover it)
      if (shown.some(seeThrough)) return 'See-through molecule types and segmentations use the regular renderer; set their opacity to 100 % to ray-trace.';
      return '';
    }
    vst.traceScene = {over: true, plainBg: true, reason: traceReason,      // (plainBg: the composite's lk.bg, as is)
      prepare(w, h) { sceneVoxels(); },
      bind(U) {
        const tg = st.lastTarget; if (!tg) return;
        for (const [unit, t, name] of [[12, tg.col, 'rtCol'], [13, tg.dep, 'rtDep'], [14, tg.nrm, 'rtNorm']]) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(U(name), unit); }
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, st.vox ? st.vox.tex : null); gl.uniform1i(U('rtVox'), 15);
        gl.uniform1i(U('useVox'), !!st.vox); gl.uniform1i(U('useMap'), false); gl.uniform1i(U('rtOver'), true);
        if (st.vox) { gl.uniform1f(U('voxSkip'), 2.5 * Math.max(...st.vox.size) / Math.max(...st.vox.dims)); gl.uniform3f(U('rtVoxLo'), ...st.vox.lo); gl.uniform3f(U('rtVoxSz'), ...st.vox.size); }
        gl.uniform1f(U('rtZA'), ZA); gl.uniform1f(U('rtZB'), ZB);
        // the slice receives the molecules' shadows and occlusion (FS_RAY's over branch): its axis, and an occlusion reach of
        // 1.5 radii of the largest shown type (the regular picture's AO reaches 0.45)
        const ax = {x: 0, y: 1, z: 2}[st.axis] ?? 2, sh = vst.head.shape, mx = Math.max(...sh), ext = [sh[2] / mx, sh[1] / mx, sh[0] / mx];
        gl.uniform1i(U('rtPlane'), st.tomo === 'slice' ? ax : -1); gl.uniform1f(U('rtPlaneK'), (st.pos - 0.5) * ext[ax]);
        const rA = Math.max(...[...st.types.values()].filter(T => T.visible && T.n).map(T => T.radius_a), 20);
        gl.uniform1f(U('rtOccR'), 1.5 * rA * P.boxPerA(vst.head, st.unit)[0]);
      },
      get info() { return st.vox ? {dims: st.vox.dims, ms: Math.round(st.vox.ms), stride: st.vox.stride} : null; }};
    // ------------------------------------------------------------------ ray tracing (FS_TRACE through viewer.sceneTracer)
    // BLASes per (type, level of detail) built from the meshes as loaded (placegeom traceLod: the 64 grid, the finest when a
    // copy fills the screen), the TLAS over the copies drawn now (visible, opacity > 0, inside the slab clip), both rebuilt
    // only when what they hold changes; four RGBA32F textures (units 11 - 14)
    const blasCache = new Map(), traceStats = {blas_ms: 0, tlas_ms: 0, upload_ms: 0, triangles: 0, copies: 0, nodes: 0, depth: 0, lods: {}, missing: []};
    let texTN = null, texTI = null, texBN = null, texBP = null, packKey = '', tlasKey = '', packed = null, tlasN = 0;
    function traceTexture(t, data, rows, unit) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      if (!t) {
        t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST);
        for (const q of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, q, gl.CLAMP_TO_EDGE);
      } else gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, P.TRACE_W, rows, 0, gl.RGBA, gl.FLOAT, data);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      return t;
    }
    // the level of detail each type is traced at, and the finest one loaded meanwhile
    function traceLods(h) {
      const out = new Map(), missing = [];
      for (const key of st.order) {
        const T = st.types.get(key);
        if (!T.visible || !T.n || !(T.opacity > 0) || !T.meshes.some(m => m && m.cpu)) continue;
        // (st.traceView: the levels the interactive view draws - scripts/placemol_raytrace_check.py's like-for-like masks)
        const want = st.traceView && T.want >= 0 ? T.want : P.traceLod(T.lods, pxPerA(h) * (st.detail || 1), T.radius_a);
        let k = want;
        if (!(T.meshes[k] && T.meshes[k].cpu)) {        // not loaded yet: the nearest finer, else coarser, one that is
          missing.push(key);
          k = -1;
          for (let i = want; i >= 0; i--) if (T.meshes[i] && T.meshes[i].cpu) { k = i; break; }
          if (k < 0) for (let i = want + 1; i < T.meshes.length; i++) if (T.meshes[i] && T.meshes[i].cpu) { k = i; break; }
        }
        T.traceWant = want;
        if (k >= 0) out.set(key, k);
      }
      return {lods: out, missing};
    }
    function clipKeep(T) {
      if (T.segment || !clipOn()) return null;
      const C = clipRange(), n = C.n, b = T.buf;
      return i => { const q = 12 * i, z = b[q] * n[0] + b[q + 1] * n[1] + b[q + 2] * n[2]; return z >= C.lo && z <= C.hi; };
    }
    function ensureTrace(h) {
      const L = traceLods(h);
      traceStats.missing = L.missing;
      // the BLASes: one per (type, level of detail), rebuilt when the mesh object changes (a new level, a new load)
      const list = [], idx = new Map(); let built = 0;
      const t0 = performance.now();
      for (const [key, k] of L.lods) {
        const T = st.types.get(key), m = T.meshes[k], ck = key + ':' + k;
        let c = blasCache.get(ck);
        if (!c || c.mesh !== m) { c = {mesh: m, blas: P.meshBlas(m.cpu.V, m.cpu.I, m.cpu.N, m.cpu.L, !!m.labels)}; blasCache.set(ck, c); built++; }
        idx.set(key, list.length); list.push(c);
        traceStats.lods[key] = k;
      }
      // trees of meshes no longer loaded go; others are kept (zooming in and out again rebuilds nothing) up to 12
      for (const [ck, c] of blasCache) {
        const [key, k] = ck.split(':'), T = st.types.get(key);
        if (!T || T.meshes[+k] !== c.mesh || (blasCache.size > 12 && !list.includes(c))) blasCache.delete(ck);
      }
      const t1 = performance.now();
      const pk = list.map(c => c.mesh.nt + '/' + c.blas.m).join(',') + '|' + [...L.lods].join(',');
      const maxRows = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      if (pk !== packKey || built || !texBN) {
        packed = P.packBlas(list.map(c => c.blas));
        if (packed.rowsN > maxRows || packed.rowsP > maxRows) throw new Error(`the meshes are too large for ray tracing (${packed.n} triangles)`);
        texBN = traceTexture(texBN, packed.nodes, packed.rowsN, 13); texBP = traceTexture(texBP, packed.prims, packed.rowsP, 14);
        packKey = pk; tlasKey = '';
        Object.assign(traceStats, {blas_ms: t1 - t0, triangles: packed.n, nodes: packed.m});
      }
      // the TLAS: the copies drawn now, their colours / modes / opacities
      const groups = [], tk = [];
      for (const [key, k] of L.lods) {
        const T = st.types.get(key), m = T.meshes[k];
        const mode = m.labels ? (T.byLabel === false ? 0 : 2) : st.colorLR && m.lr ? 1 : 0;
        const keep = clipKeep(T), m4 = mode + (cutSeg(T) ? 4 : 0);
        groups.push({buf: T.buf, n: T.n, rgba: T.rgba, base: T.base, blas: idx.get(key), opacity: T.opacity, mode: m4, keep});
        tk.push([key, T.rev, T.n, T.opacity, m4, idx.get(key)]);
      }
      const ck = JSON.stringify([tk, clipOn() ? clipRange() : 0, packKey]);
      if (ck !== tlasKey || !texTN) {
        const t2 = performance.now(), S = P.sceneTlas(groups, list.map(c => c.blas), packed.roots), t3 = performance.now();
        if (S.rowsN > maxRows || S.rowsI > maxRows) throw new Error(`too many copies for ray tracing (${S.n})`);
        texTN = traceTexture(texTN, S.nodes, S.rowsN, 11); texTI = traceTexture(texTI, S.inst, S.rowsI, 12);
        tlasKey = ck; tlasN = S.n;
        Object.assign(traceStats, {tlas_ms: t3 - t2, upload_ms: performance.now() - t3, copies: S.n, depth: S.depth});
      }
      return true;
    }
    const tracer = {
      prog: null, failed: '', plainBg: true, label: 'The placed-molecule scene',
      source: () => FS_TRACE(),
      reason() { return st.dead ? 'The scene is closed.' : ''; },
      // what this tracer gives to the voxel-proxy tracer (vst.traceScene, below: first hits from the raster G-buffer, so the
      // slab's emission / absorption stays the regular picture's): the slab view, and a scene it failed on (shader or
      // texture limits); volume.js then traces as if no scene tracer were set
      // (st.traceProxy: the voxel proxy everywhere - scripts/placemol_raytrace_check.py compares the two)
      defer() { return !!this.failed || st.tomo === 'slab' || !!st.traceProxy; },
      note() {
        const notes = [];
        if (st.outlines) notes.push('outlines are drawn by the interactive renderer only');
        if ([...st.types.values()].some(T => T.visible && T.n && T.opacity > 0 && T.opacity < 0.999))
          notes.push('see-through types and segmentations are traced by stochastic transparency (they also cast shadows by their opacity)');
        if (traceStats.missing.length) notes.push('finer surfaces are still loading');
        if (software) notes.push(`software renderer: ${SOFT_SAMPLES} samples at most`);
        return notes.length ? notes.join('; ').replace(/^./, c => c.toUpperCase()) + '.' : '';
      },
      maxSamples: sw => sw ? SOFT_SAMPLES : 0,
      displayColours: true,                            // (the slice and box edges: tone / exposure restart the samples)
      stochastic: () => [...st.types.values()].some(T => T.visible && T.n && T.opacity > 0 && T.opacity < 0.999) || (st.tomo === 'slice' && (st.alpha ?? 1) < 1),
      bind(pr, {h}) {
        if (!vst.head || !st.unit || !vst.texV) return false;
        ensureTrace(h);
        const u = pr.U, hd = vst.head, sh = hd.shape, m = Math.max(...sh);
        [[texTN, 11, 'tlN'], [texTI, 12, 'tlI'], [texBN, 13, 'blN'], [texBP, 14, 'blP']].forEach(([t, k, nm]) => {
          gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u(nm), k); });
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(u('nInst'), tlasN); gl.uniform1f(u('hiId'), st.hi);
        const kA = P.boxPerA(hd, st.unit);
        gl.uniform1f(u('epsW'), 0.3 * kA[0]);
        gl.uniform1i(u('pTomo'), st.tomo === 'slice' ? 1 : 0); gl.uniform1i(u('pAxis'), {x: 0, y: 1, z: 2}[st.axis] ?? 2);
        gl.uniform1f(u('pPos'), st.pos); gl.uniform1f(u('pThick'), Math.max(st.thick_a * kA[2], 0)); gl.uniform1f(u('pBoxW'), 1 / m);
        gl.uniform2f(u('pContrast'), st.contrast[0], st.contrast[1]); gl.uniform1i(u('pInvert'), st.invert ? 1 : 0);
        gl.uniform1f(u('pAlpha'), Math.min(1, Math.max(0, st.alpha ?? 1))); gl.uniform1i(u('pBox'), st.box ? 1 : 0); gl.uniform1f(u('pFog'), st.fog || 0);
        const bg = vst.bgOut === 'white' ? [1, 1, 1] : vst.look.bg, oc = (vst.bgOut === 'white' || (bg[0] + bg[1] + bg[2]) > 1.5) ? [0.1, 0.1, 0.12] : [0.02, 0.02, 0.03];
        gl.uniform3f(u('pEdge'), ...oc.map(c => Math.min(0.985, c * 0.5 + 0.5 * 0.55)));
        const cu = st.cut || {n: [0, 0, 1], lo: -1e9, hi: 1e9, caps: false};
        gl.uniform3f(u('cutN'), ...cu.n); gl.uniform2f(u('cutR'), cu.lo, cu.hi); gl.uniform1i(u('pCaps'), cu.caps !== false ? 1 : 0); gl.uniform1f(u('capShade'), st.capShade);
        return true;
      },
      get stats() { return Object.assign({}, traceStats); },
    };
    viewer.scenePass = scene;
    viewer.sceneTracer = tracer;
    return {
      setUnit(u) { st.unit = u; viewer.redraw(); },
      setType(key, o) { const T = typeOf(key); Object.assign(T, {lods: o.lods || T.lods, radius_a: o.radius_a || T.radius_a, color: o.color || T.color});
        if ('segment' in o) T.segment = !!o.segment; if ('byLabel' in o) T.byLabel = !!o.byLabel; if ('outline' in o) T.outline = o.outline !== false;
        if ('opacity' in o) T.opacity = Math.min(1, Math.max(0, +o.opacity)); viewer.redraw(); },
      setMesh, setInstances, setColours,
      clearMeshes(key) { const T = st.types.get(key); if (!T) return; T.meshes.forEach(m => { if (m) { [m.vb, m.nb, m.ib, m.lb].forEach(b => b && gl.deleteBuffer(b)); gl.deleteVertexArray(m.vao); } }); T.meshes = []; },
      setVisible(key, on) { typeOf(key).visible = !!on; viewer.redraw(); },
      setOpacity(key, a) { const v = +a; typeOf(key).opacity = isFinite(v) ? Math.min(1, Math.max(0, v)) : 1; viewer.redraw(); },
      seeThrough: oitOK,
      set(o) { Object.assign(st, o); viewer.redraw(); },
      highlight(id) { st.hi = id == null ? -1 : id; viewer.redraw(); },
      // the level of detail each type wants: the interactive view's, or finer while ray tracing wants it
      wanted() { const out = {}, tr = vst.graphics && vst.graphics.raytrace === 'progressive';
        for (const [k, T] of st.types) out[k] = tr && T.traceWant >= 0 && T.traceWant < (T.want ?? Infinity) ? T.traceWant : T.want; return out; },
      tracer,
      pick, get stats() { return Object.assign({}, st.stats); }, get state() { return st; },
      dispose() { st.dead = true; viewer.scenePass = null; viewer.sceneTracer = null; vst.lineTex = null; vst.lineDepth = null;
        if (edgeT) { gl.deleteTexture(edgeT.col); gl.deleteTexture(edgeT.z); gl.deleteFramebuffer(edgeT.fbo); edgeT = null; } [texTN, texTI, texBN, texBP].forEach(t => t && gl.deleteTexture(t)); if (vst.traceScene && vst.traceScene.over) vst.traceScene = null; if (st.vox) gl.deleteTexture(st.vox.tex); for (const T of st.types.values()) { T.meshes.forEach(m => m && gl.deleteVertexArray(m.vao)); } },
    };
  }
  window.CelerisPlaceScene = {attach, traceSource: () => FS_TRACE()};    // (traceSource: the tests compile it)
})();
