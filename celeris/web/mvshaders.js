// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map + model view, part 1 of modelview.js: the model's shaders (no view yet) - shading and looks, materials, the
// capsule impostors, the ribbon mesh (plain and instanced), the map + model composite, the line pass, antialiasing, the
// selection outline and the copy.
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts = {};     // what this script's files share while they load (modelview.js: the list)
  const G = window.CelerisModelGeom;
  const ON_PX = 5;                  // atomNear: a pointer this close to an atom (CSS px) is on it - the nearest to the eye of those wins
  // eye space: x right, y up, the eye at 0 looking along -z, the screen at z = -1.8 (the viewer's camera)
  // the depth buffer's range: 0.002 .. 40 about the eye; a long lens (fov / orthographic: the eye far back) moves the near
  // plane up to 4 box units in front of the centre and the far one with it (set per frame by depthRange)
  let ZA = 0, ZB = 0, ZN = 0.002;
  const depthRange = E => { const NEAR = Math.max(0.002, E - 6), FAR = 40.0 + E; ZA = -(FAR + NEAR) / (FAR - NEAR); ZB = -2 * FAR * NEAR / (FAR - NEAR); ZN = NEAR; };
  depthRange(1.9);
  // the model's light (LOOKS): ambient + a soft key light from the upper left + a headlight, a modest highlight, the silhouette
  // darkened by rim; lk = (ambient, key, head, specular), lk2 = (rim, highlight exponent)
  const SHADE = `
  ${window.CelerisVolume.LIGHT_GLSL}
  uniform vec4 lk; uniform vec2 lk2;
  // shA, shK: the ambient's and the key light's (with its highlight) shares of the last shade()'s brightness, written
  // beside the colour (oshare) for the model lighting pass (FS_MSL), which darkens only those by occlusion and shadow
  float shA = 0.0, shK = 0.0;
  vec3 shade(vec3 c, vec3 n, vec3 v) {
    vec3 L = customLight || lightParams.w > 0.5 ? keyDir : normalize(vec3(-0.45, 0.65, 0.9));
    float d = max(dot(n, L), 0.0), f = max(dot(n, v), 0.0);
    float sp = pow(max(dot(n, normalize(L + v)), 0.0), lk2.y), rim = pow(1.0 - f, 2.5);
    float k = 1.0 - lk2.x * rim, A = lightParams.x * lk.x * k, K = lightParams.y * lk.y * d * k, H = lk.z * f * k;
    float S = lightParams.z * lk.w * sp, y = max(dot(c, vec3(0.299, 0.587, 0.114)), 0.02), tot = max(A + K + H + S / y, 1e-4);
    shA = A / tot; shK = (K + S / y) / tot;
    return c * (A + K + H) + vec3(S);
  }
  vec4 idOf(float r) { float k = r + 1.0; return vec4(mod(k, 256.0), mod(floor(k / 256.0), 256.0), floor(k / 65536.0), 255.0) / 255.0; }`;
  const CAM = `
  uniform mat3 rot; uniform vec3 ctr; uniform vec3 vs; uniform vec3 vo; uniform vec2 pan; uniform float dist; uniform float aspect;
  uniform float zA; uniform float zB; uniform float focal;
  vec3 cam(vec3 v) { vec3 c = transpose(rot) * (v * vs + vo - ctr); return vec3(c.x + pan.x, c.y + pan.y, c.z - dist); }
  vec4 clip(vec3 p) { return vec4(p.x * focal / aspect, p.y * focal, zA * p.z + zB, -p.z); }`;
  // the depth cue of model, map and mesh alike: f = (start, end, strength) in view depth; a smooth rise (no visible
  // edge where it starts) to the background colour itself at the end, so the far side goes away instead of going dark
  // grey (the old fog only dimmed: it stopped at 70-80 % of the background for the model)
  const FOG_GLSL = `float fogOf(vec3 f, float z) {
    if (f.z <= 0.0) return 0.0;
    float t = clamp((z - f.x) / max(f.y - f.x, 1e-5), 0.0, 1.0);
    return f.z * t * t * (3.0 - 2.0 * t);
  }`;
  // looks: bright (the default: colours read at full strength in the middle of the view), coot (flat,
  // thin bonds, yellow carbons), dim_rim (dim, a strong rim light; classic is read as it); dim = the ribbon behind a zone
  // (coot: a black background whatever the viewer's palette, as Coot's own, not grey)
  const LOOKS = {
    bright: {lk: [0.50, 0.42, 0.22, 0.22], lk2: [0.22, 32], dim: 0.85, width: 1},
    coot: {lk: [0.62, 0.30, 0.16, 0.30], lk2: [0.08, 24], dim: 0.9, width: 0.6, carbon: [235, 220, 70], bg: [0, 0, 0]},
    // Coot's colour-by-chain: the same look, carbons in their chain's colour (all-yellow tells chains apart only by place)
    cootchain: {lk: [0.62, 0.30, 0.16, 0.30], lk2: [0.08, 24], dim: 0.9, width: 0.6, bg: [0, 0, 0]},
    dim_rim: {lk: [0.32, 0.60, 0.16, 0.28], lk2: [0.55, 48], dim: 0.62, width: 1},
  };
  LOOKS.classic = LOOKS.dim_rim;               // (the old name of dim_rim: saved scenes and preferences)
  // the model's material over any look (Display > Model > Material): standard = the look's own light; matte = no highlight,
  // a softer key light, more ambient and less rim (chalk rather than plastic); soft = matte with the occlusion below; full = a stronger key light and ambient
  // occlusion from the model's own depth (screen space, FS_COMP: creases and buried side chains darker)
  const MATERIALS = {
    standard: {amb: 1, key: 1, head: 1, spec: 1, rim: 1, ao: 0},
    matte: {amb: 1.35, key: 0.6, head: 1.0, spec: 0, rim: 0.3, ao: 0},
    // lit: the balance while the model lighting pass runs (FS_MSL: occlusion from 64 directions, the key light's shadow):
    // the ambient carries most of the light, so the occlusion shapes the model (open faces about as bright as before,
    // buried ones down to half); the screen-space occlusion before could only take a little off (model-render-quality)
    soft: {amb: 1.25, key: 0.7, head: 0.95, spec: 0, rim: 0.25, ao: 0.8,      // matte + occlusion (ambient-led, soft light): the page's default
      lit: {amb: 1.75, key: 0.45, head: 0.45, spec: 0, rim: 0.12}},
    full: {amb: 0.72, key: 1.35, head: 0.9, spec: 0.55, rim: 0.6, ao: 0.75,
      lit: {amb: 1.05, key: 1.45, head: 0.45, spec: 0.55, rim: 0.3}},
    // flat colour (an illustration: the colour itself at Ambient light 1 under the bright look, no key, highlight, rim
    // or occlusion; the outlines give the shape)
    flat: {amb: 2.0, key: 0, head: 0, spec: 0, rim: 0, ao: 0},
  };
  const VS_CAP = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 corner;
  layout(location = 1) in vec3 p0; layout(location = 2) in vec3 p1; layout(location = 3) in vec3 rr;
  layout(location = 4) in vec4 c0; layout(location = 5) in vec4 c1;
  ${CAM}
  uniform float rk; uniform float cnear; uniform float cfar;
  out vec3 vp; flat out vec3 pa; flat out vec3 pb; flat out float rad; flat out vec4 ca; flat out vec4 cb; flat out vec2 rs;
  void main() {
    pa = cam(p0); pb = cam(p1); rad = rr.x * rk; ca = c0; cb = c1; rs = rr.yz;
    vec3 ax = pb - pa; float L = length(ax); vec3 u = L > 1e-7 ? ax / L : vec3(0.0, 0.0, 1.0);
    vec3 a = abs(u.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 v = normalize(cross(u, a)), w = cross(u, v), mid = 0.5 * (pa + pb);
    float zt = dist + min(pa.z, pb.z) - rad, zh = dist + max(pa.z, pb.z) + rad;
    if (zt > cnear || zh < cfar) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }   // outside the slab
    vp = mid + u * corner.z * (0.5 * L + rad) + v * corner.x * rad + w * corner.y * rad;
    gl_Position = clip(vp);
  }`;
  const FS_CAP = `#version 300 es
  precision highp float;
  in vec3 vp; flat in vec3 pa; flat in vec3 pb; flat in float rad; flat in vec4 ca; flat in vec4 cb; flat in vec2 rs;
  uniform float zA; uniform float zB; uniform float dist; uniform float cnear; uniform float cfar; uniform vec3 fogz;
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oid;
  layout(location = 2) out vec4 onorm; layout(location = 3) out vec4 oshare;
  ${SHADE}
  float sph(vec3 oc, vec3 rd) { float b = dot(rd, oc), h = b * b - dot(oc, oc) + 1.0; return h > 0.0 ? -b - sqrt(h) : -1e9; }
  // capsule (Quilez), a sphere when a = b; a, b, o in radii about the point nearest the ray, for float precision
  float hitL(vec3 o, vec3 rd, vec3 a, vec3 b) {
    vec3 ba = b - a, oa = o - a;
    float baba = dot(ba, ba);
    if (baba < 1e-6) return sph(oa, rd);
    float bard = dot(ba, rd), baoa = dot(ba, oa), A = baba - bard * bard;
    if (A < 1e-5 * baba) { float t1 = sph(oa, rd), t2 = sph(o - b, rd); return t1 < -1e8 ? t2 : t2 < -1e8 ? t1 : min(t1, t2); }
    float B = baba * dot(rd, oa) - baoa * bard, C = baba * dot(oa, oa) - baoa * baoa - baba, h = B * B - A * C;
    if (h < 0.0) return -1e9;
    float t = (-B - sqrt(h)) / A, y = baoa + t * bard;
    if (y > 0.0 && y < baba) return t;
    return sph(y <= 0.0 ? oa : o - b, rd);
  }
  void main() {
    vec3 rd = normalize(vp);
    vec3 mid = 0.5 * (pa + pb);
    float t0 = dot(mid, rd);                     // work near the capsule, in units of its radius
    vec3 oc = rd * t0;
    float tl = hitL(vec3(0.0), rd, (pa - oc) / rad, (pb - oc) / rad);
    if (tl < -1e8) discard;
    float t = t0 + rad * tl;
    if (t <= 0.0) discard;
    vec3 p = rd * t;
    vec3 ba = pb - pa; float baba = dot(ba, ba);
    float h = baba > 1e-12 ? clamp(dot(p - pa, ba) / baba, 0.0, 1.0) : 0.0;
    vec3 n = (p - pa - h * ba) / rad;
    bool capped = false;
    if (p.z + dist > cnear) {                    // cut by the near plane: the flat face where the plane is still inside
      float tc = (cnear - dist) / rd.z;
      vec3 q = rd * tc;
      float hq = baba > 1e-12 ? clamp(dot(q - pa, ba) / baba, 0.0, 1.0) : 0.0;
      if (length(q - pa - hq * ba) > rad) discard;
      p = q; t = tc; h = hq; capped = true;
    }
    if (p.z + dist < cfar) discard;
    if (fogz.z >= 0.999 && -p.z > fogz.y) discard;    // past the fog's end at full strength: gone, not a dark shape
    vec4 c = h < 0.5 ? ca : cb;
    bool cx = c.a < 0.375;                        // the context around a residue in focus (alpha 64): greyed by FS_COMP
    vec3 v = -rd, rgb;
    if (capped) rgb = c.rgb * 0.95 + 0.05;
    else {
      rgb = shade(c.rgb, n, v);
      if (!cx && c.a < 0.9) rgb = mix(rgb, vec3(1.0, 0.86, 0.3), 0.55 * pow(1.0 - max(dot(n, v), 0.0), 1.5));   // the chosen residue's rim
    }
    o = vec4(rgb, cx ? 0.75 : 1.0);
    oshare = capped ? vec4(0.0, 0.0, 0.0, 1.0) : vec4(shA, shK, 0.0, 1.0);
    onorm = vec4(normalize(capped ? vec3(0.0, 0.0, 1.0) : n) * 0.5 + 0.5, 1.0);
    oid = idOf(h < 0.5 ? rs.x : rs.y);
    float zc = zA * p.z + zB, wc = -p.z;
    gl_FragDepth = 0.5 * zc / wc + 0.5;
  }`;
  const VS_MESH = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 pos; layout(location = 1) in vec3 nrm; layout(location = 2) in vec4 col; layout(location = 3) in float res;
  ${CAM}
  out vec3 vp; out vec3 vn; out vec4 vc; flat out float vr; flat out float vh;
  void main() { vp = cam(pos); vn = transpose(rot) * nrm; vc = col; vr = res; vh = col.a; gl_Position = clip(vp); }`;
  // a set's copies drawn from its first copy's cartoon (studio-instancing): the copy's move (rows m0 - m2: R | t in the
  // trace's voxels) and residue offset per instance; colour, shown flag (alpha) and the blended neighbour's colour from the
  // per-residue texture rcol (the ordinary ribbon bakes them per vertex) - the same outputs as VS_MESH
  const INST_GLSL = `
  layout(location = 4) in vec2 mixdw; layout(location = 5) in vec4 m0; layout(location = 6) in vec4 m1; layout(location = 7) in vec4 m2;
  layout(location = 8) in float dres;
  uniform highp sampler2D rcol; uniform int rcolW;
  vec4 rcAt(float r) { int i = int(r + 0.5); return texelFetch(rcol, ivec2(i % rcolW, i / rcolW), 0); }
  vec3 mvP(vec3 p) { return vec3(dot(m0.xyz, p) + m0.w, dot(m1.xyz, p) + m1.w, dot(m2.xyz, p) + m2.w); }
  vec3 mvN(vec3 v) { return vec3(dot(m0.xyz, v), dot(m1.xyz, v), dot(m2.xyz, v)); }
  vec4 instCol(float r) { vec4 c = rcAt(r); if (mixdw.y > 0.0) c.rgb = mix(c.rgb, rcAt(r + mixdw.x).rgb, mixdw.y); return c; }`;
  const VS_MESH_I = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 pos; layout(location = 1) in vec3 nrm; layout(location = 3) in float res;
  ${INST_GLSL}
  ${CAM}
  out vec3 vp; out vec3 vn; out vec4 vc; flat out float vr; flat out float vh;
  void main() { float r = res + dres; vec4 c = instCol(r); vp = cam(mvP(pos)); vn = transpose(rot) * mvN(nrm); vc = c; vr = r; vh = c.a; gl_Position = clip(vp); }`;
  // The ribbon's cut faces: the ribbon is a closed tube (its ends and the rings where a residue in
  // sticks cuts it capped: ribCap), so a fragment of it that faces away (its outward normal) within capR behind the near
  // plane is its inside seen through the cut: drawn as the cut face - the colour of a face turned to the eye, one normal
  // (no outline inside it), at its own depth (whatever lies in front of it still hides it). Before, the inside's facets
  // were shaded with their normals turned to the eye: light and dark stripes along every cut strand and helix (the
  // regular picture's stripes; the tracer, now cut too, saw a dark hollow tube). capR 0: none (no near plane)
  const FS_MESH = `#version 300 es
  precision highp float;
  in vec3 vp; in vec3 vn; in vec4 vc; flat in float vr; flat in float vh;
  uniform float dist; uniform float cnear; uniform float cfar; uniform float dim; uniform vec3 fogz; uniform float ctxa;
  uniform float capR;
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oid;
  layout(location = 2) out vec4 onorm; layout(location = 3) out vec4 oshare;
  ${SHADE}
  void main() {
    if (vh < 0.5) discard;                         // a residue in sticks: its piece of ribbon cut at the ring between them
    float s = vp.z + dist;
    if (s > cnear || s < cfar) discard;
    if (fogz.z >= 0.999 && -vp.z > fogz.y) discard;
    vec3 v = normalize(-vp), n = normalize(vn);
    bool cap = capR > 0.0 && dot(n, v) < 0.0 && s > cnear - capR;
    if (cap) n = vec3(0.0, 0.0, 1.0);              // (the cut face: towards the eye)
    if (dot(n, v) < 0.0) n = -n;
    o = vec4(shade(vc.rgb, n, v) * dim, ctxa);
    // (a cut face's light is not the lighting pass's to shade: its depth is the inside's, under the tube - as FS_CAP's)
    oshare = cap ? vec4(0.0, 0.0, 0.0, 1.0) : vec4(shA, shK, 0.0, 1.0);
    onorm = vec4(n * 0.5 + 0.5, 1.0);
    oid = idOf(vr);
  }`;
  // the map marched front to back, stopped at the model's depth. (highp sampler2D: a fragment shader's samplers default to
  // lowp, and NVIDIA's Vulkan driver then reads the model's depth in 16 bits - on an RTX 5090 the model showed through the
  // map wherever it lies within ~1 A under the surface; SwiftShader and GL drivers ignore it)
  // Kept pixels (keep, the frame before's pcol / pkey): a pixel whose model colour under the map (after its occlusion and
  // fog) and depth are the frame before's to the bit (the floats' bits: what the march composites with), with every uniform
  // and 3D texture the same (scene()), gets the frame before's colour without marching the map again - while a refinement
  // moves atoms only their pixels are drawn anew. okey: what the next frame compares (RGBA32UI).
  // FS_COMP(true): the program with them (the kept-pixel targets), FS_COMP(): without (the outputs and the check cost frames)
  const FS_COMP = (keys = false) => `#version 300 es
  ${keys ? '#define KEYS' : ''}
  precision highp float; precision highp sampler3D; precision highp sampler2D; precision highp int;
  #ifdef KEYS
  layout(location = 0) out vec4 o; layout(location = 1) out uvec4 okey; layout(location = 2) out vec4 oaux;
  uniform bool keep; uniform sampler2D pcol; uniform highp usampler2D pkey;
  #else
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oaux;
  #endif
  uniform int aoLayers;
  uniform sampler3D vol; uniform sampler3D occ; uniform sampler3D zw; uniform sampler2D mcol; uniform sampler2D mdep;
  uniform sampler2D mnorm; uniform int modelSamples; uniform float contactRadius; uniform int shSteps; uniform bool modelLit;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float aspect; uniform vec4 tile; uniform float focal;
  uniform vec3 ext; uniform vec3 base; uniform vec3 bg; uniform float iso; uniform float zero; uniform float dt;
  uniform int smode; uniform float salpha; uniform bool useZone; uniform vec3 zlo; uniform vec3 zhi; uniform vec4 msph;
  uniform bool mFront; uniform float mFrontB;      // the mesh's front layer only (smode 2): lines within mFrontB of the first crossing
  uniform vec2 gray; uniform int clipm; uniform float cnear; uniform float cfar; uniform float cplane; uniform vec3 fogz; uniform vec3 fogm; uniform float zA; uniform float zB;
  uniform bool skip; uniform float skipLod; uniform float skipD; uniform bool occOn;
  uniform float ovox; uniform float reach; uniform int cones; uniform int light; uniform float meshStep; uniform float pxk; uniform bool nomap;
  uniform float aoR; uniform float aoK; uniform vec3 ctxs; uniform vec3 fogc;
  uniform sampler3D scol; uniform bool useScol; uniform vec3 sq;
  uniform sampler3D sop; uniform bool useSop; uniform vec3 soq;     // the surface's opacity per residue (surfaceOpacity; off: salpha)
  uniform sampler3D ccol; uniform bool useCcol; uniform vec2 crange; uniform int cmap;   // the map coloured by a second volume (local resolution, another map)
${window.CelerisVolume.RAMP_GLSL || ''}
  const int cut = 0; const float depth = 0.0;
  vec3 fwd;
  #define CELERIS_OCC_MASK
  float visibleOccupancy(vec3 p) {
    float s = dot(p - ctr, fwd);
    if (s > cnear || s < cfar) return 0.0;
    if (msph.w > 0.0 && distance(p, msph.xyz) > msph.w) return 0.0;
    return useZone ? textureLod(zw, p / ext + 0.5, 0.0).r : 1.0;
  }
  ${window.CelerisVolume.AO_GLSL}
  // the map's colour at q: its own, or the model's nearest atom's within the zone (colour by the model, modelgeom colourZone)
  vec3 baseAt(vec3 q) {
    vec3 b0 = useCcol ? ramp(textureLod(ccol, q, 0.0).r) : base;     // (the map's colour volume, as volume.js FS)
    if (!useScol) return b0; vec4 c = textureLod(scol, q * sq, 0.0); return mix(b0, c.rgb, c.a);
  }
  float dens(vec3 q) {
    float v = textureLod(vol, q, 0.0).r;
    if (useZone && v > zero) v = zero + (v - zero) * textureLod(zw, q, 0.0).r;
    return v;
  }
  // depth cue: none up to f.x, rising smoothly to f.z of the background colour at f.y (FOG_GLSL)
  ${FOG_GLSL}
  float fog(float z) { return fogOf(fogz, z); }
  // the model's ambient occlusion (material full): of 16 points on a disc of aoR (box units) around the pixel, those in
  // front of the pixel's own tangent plane (its depth slope from the neighbouring pixels, the flatter side: a sloped ribbon
  // does not shade itself; a curved one bends away within half aoR) by more than half aoR and less than 3 aoR (the model's own depth target)
  float viewZ(ivec2 p) { float d = texelFetch(mdep, p, 0).r; return d >= 1.0 ? 1e9 : zB / ((2.0 * d - 1.0) + zA); }
  float modelAO(ivec2 px, float zm) {
    float rpx = aoR * 0.9 * tile.w / (aspect * zm), occ = 0.0;
    if (rpx < 1.5) return 1.0;
    ivec2 lo = ivec2(tile.xy), hi = ivec2(tile.xy + tile.zw) - 1;
    float zr = viewZ(min(px + ivec2(1, 0), hi)), zl = viewZ(max(px - ivec2(1, 0), lo));
    float zu = viewZ(min(px + ivec2(0, 1), hi)), zd = viewZ(max(px - ivec2(0, 1), lo));
    float gx = abs(zr - zm) < abs(zm - zl) ? zr - zm : zm - zl, gy = abs(zu - zm) < abs(zm - zd) ? zu - zm : zm - zd;
    float gmax = 0.5 * aoR; gx = clamp(gx, -gmax, gmax); gy = clamp(gy, -gmax, gmax);
    // one fixed spiral for every pixel: a per-pixel rotation without a blur pass left speckle on the inner faces of helices
    for (int k = 0; k < 16; k++) {
      float a = float(k) * 2.3999632, r = rpx * sqrt((float(k) + 0.5) / 16.0);
      vec2 off = round(vec2(cos(a), sin(a)) * r);
      ivec2 q = clamp(px + ivec2(off), lo, hi);
      float dz = zm + gx * off.x + gy * off.y - viewZ(q);
      occ += smoothstep(0.5 * aoR, 0.8 * aoR, dz) * (1.0 - smoothstep(1.5 * aoR, 3.0 * aoR, dz));
    }
    return 1.0 - aoK * occ / 16.0;
  }
  bool modelPixel(vec2 p) { return all(greaterThanEqual(p, tile.xy)) && all(lessThan(p, tile.xy + tile.zw)); }
  float modelDepth(vec2 p) {
    if (!modelPixel(p)) return 1e9;
    float d = texelFetch(mdep, ivec2(p), 0).r;
    return d >= 1.0 ? 1e9 : zB / (2.0 * d - 1.0 + zA);
  }
  // a kept pixel's key: the bits of the model's colour under the map and of its depth (1.0 where no model is drawn)
  uvec4 keyOf(vec3 under, float d) { return uvec4(floatBitsToUint(under), floatBitsToUint(d)); }
  void outKeys(vec3 under, ivec2 px) {
    #ifdef KEYS
    okey = keyOf(under, texelFetch(mdep, px, 0).r);
    #endif
  }
  vec2 projectEye(vec3 p) { return tile.xy + (vec2(p.x / aspect, p.y) * focal / -p.z * 0.5 + 0.5) * tile.zw; }
  float modelAO(vec3 p, vec3 n) {
    if (modelSamples == 0 || aoStrength <= 0.0) return 1.0;
    vec3 tangent = normalize(cross(abs(n.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0), n));
    vec3 bitangent = cross(n, tangent);
    float blocked = 0.0, bias = contactRadius * 0.04;
    for (int i = 0; i < 24; i++) {
      if (i >= modelSamples) break;
      float u = (float(i) + 0.5) / float(modelSamples), phi = float(i) * 2.39996323;
      vec3 dir = tangent * cos(phi) * sqrt(u) + bitangent * sin(phi) * sqrt(u) + n * sqrt(1.0 - u);
      vec3 q = p + n * bias + dir * contactRadius * (0.25 + 0.75 * sqrt(u));
      if (q.z >= -0.002) continue;
      float dz = -q.z - modelDepth(projectEye(q));
      blocked += dz > bias ? 1.0 - smoothstep(contactRadius * 0.25, contactRadius, dz) : 0.0;
    }
    return pow(max(0.25, 1.0 - blocked / float(modelSamples)), aoStrength);
  }
  // Screen-space contact shadows: visible model geometry only; map shadows use the 3D occupancy.
  float modelShadow(vec3 p) {
    if (modelSamples == 0 || light != 2 || shadowStrength <= 0.0) return 1.0;
    float blocked = 0.0;
    for (int i = 1; i <= 24; i++) {
      if (i > modelSamples) break;
      vec3 q = p + keyDir * contactRadius * (0.15 + 3.0 * float(i) / float(modelSamples));
      if (q.z >= -0.002) break;
      float dz = -q.z - modelDepth(projectEye(q));
      if (dz > contactRadius * 0.035 && dz < contactRadius * 0.7) {
        blocked = max(blocked, 1.0 - smoothstep(contactRadius * 0.15, contactRadius * 0.7, dz));
      }
    }
    return 1.0 - shadowStrength * blocked * 0.65;
  }
  void main() {
    vec2 uv = (gl_FragCoord.xy - tile.xy) / tile.zw * 2.0 - 1.0;
    vec3 dc = vec3(uv.x * aspect, uv.y, -focal);
    float len = length(dc), zk = focal / len;            // view depth per unit along the ray
    vec3 ro = ctr + rot * vec3(-pan.x, -pan.y, dist), rd = rot * (dc / len);
    fwd = rot * vec3(0.0, 0.0, 1.0);
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 mc = texelFetch(mcol, px, 0);
    float dp = texelFetch(mdep, px, 0).r, zm = 1e9;
    if (mc.a > 0.5) { float nd = 2.0 * dp - 1.0; zm = zB / (nd + zA); }   // nd = (zA z + zB) / -z with z < 0: the view depth -z
    float tm = zm / zk;
    if (mc.a > 0.5 && modelSamples > 0 && clipm != 2) {
      vec3 ep = dc / len * tm;
      vec3 normal = normalize(texelFetch(mnorm, px, 0).xyz * 2.0 - 1.0);
      if (!modelLit) {                                 // (modelLit: the lighting pass did the model's own; the map's below)
        float ao = modelAO(ep, normal), sh = modelShadow(ep + normal * contactRadius * 0.04);
        // Occlude ambient light; retain highlights and enough fill to keep atom colours legible.
        mc.rgb *= (0.35 + 0.65 * ao) * sh;
      }
      if (light == 2 && occOn && smode == 0 && shadowStrength > 0.0) {
        vec3 wp = ro + rd * tm, wn = rot * normal;
        float ms = 1.0 - shadowStrength * cone(wp + wn * ovox, rot * keyDir, 0.1 * shadowSoftness, 1.5 * ovox, 2.0, shSteps, 1.0);
        mc.rgb *= 0.4 + 0.6 * ms;
      }
    }
    vec3 under = bg; float firstT = -1.0; bool meshSeen = false;
    // how far the model's pixel went toward the background (oaux, for the screen pass's outlines: volume.js FS_POST
    // fadeOutline): its depth cue, and for the context the grey (z), the background's share (y) and its own depth fade (w)
    vec4 mfade = vec4(0.0);
    if (mc.a > 0.5) {
      vec3 mrgb = aoK > 0.0 && modelSamples == 0 ? mc.rgb * modelAO(px, zm) : mc.rgb;
      float fz = fogOf(fogm, zm);
      mfade.x = fz;
      if (mc.a < 0.875) {                              // the context (alpha 0.75): toward grey, toward the background, dimmer with depth
        mrgb = mix(mrgb, vec3(dot(mrgb, vec3(0.299, 0.587, 0.114))), ctxs.x);
        mrgb = mix(mrgb, bg, ctxs.y);
        mfade.yzw = vec3(ctxs.y, ctxs.x, fogOf(fogc, zm));
        fz = max(fz, mfade.w);
      }
      under = mix(mrgb, bg, fz); firstT = tm;
    }
    oaux = mfade;
    #ifdef KEYS
    if (keep) {
      uvec4 k = keyOf(under, dp);
      if (all(equal(texelFetch(pkey, px, 0), k))) {
        o = texelFetch(pcol, px, 0); okey = k;
        // (the frame before's first surface: the model's when its depth code is the model's, else the map's depth cue there)
        float tc = 2.0 * o.a - 1.0 + dist;
        if (o.a < 0.99 && (mc.a < 0.5 || abs(tc - tm) > 3.0 / 255.0)) oaux = vec4(fog(tc * zk), 0.0, 0.0, 0.0);
        return;
      }
    }
    #endif
    // the box, the zone's box, the slab, the fog's end
    vec3 lo = useZone ? zlo : -ext * 0.5, hi = useZone ? zhi : ext * 0.5;
    vec3 inv = 1.0 / rd, t0 = (lo - ro) * inv, t1 = (hi - ro) * inv, a0 = min(t0, t1), a1 = max(t0, t1);
    float tn = max(max(a0.x, a0.y), a0.z), tf = min(min(a1.x, a1.y), a1.z);
    float s0 = dot(ro - ctr, fwd), sd = dot(rd, fwd);
    bool capped = false;
    if (tn < 0.0) tn = 0.0;
    float tcn = (cnear - s0) / sd, tcf = (cfar - s0) / sd;
    if (clipm != 2 && tcn > tn) { tn = tcn; capped = clipm == 1; }   // 3: near plane only, no cut face
    if (clipm != 2) tf = min(tf, tcf);
    if (fogz.z >= 0.999) tf = min(tf, fogz.y / zk);
    if (msph.w > 0.0) {                                // Coot's map radius: the density only within it of the view's centre
      vec3 dm = ro - msph.xyz; float bq = dot(dm, rd), cq = dot(dm, dm) - msph.w * msph.w, dq = bq * bq - cq;
      if (dq < 0.0) tf = tn - 1.0; else { float sq = sqrt(dq); tn = max(tn, -bq - sq); tf = min(tf, -bq + sq); }
    }
    if (nomap) tf = tn - 1.0;                          // the map drawn as Coot's line mesh instead (the line pass)
    vec3 acc = vec3(0.0); float a = 0.0;
    int nao = 0; float ao0 = 1.0;                      // transparent: boundaries given their own occlusion, the first one's
    if (clipm == 2) {                                  // the section: the plane in greys, the model in front of it
      vec3 B = ext * 0.5;
      vec3 b0 = (-B - ro) * inv, b1 = (B - ro) * inv, c0 = min(b0, b1), c1 = max(b0, b1);
      float bn = max(max(c0.x, c0.y), c0.z), bf = min(min(c1.x, c1.y), c1.z);
      float tc = (cplane - s0) / sd;
      if (tc >= bn && tc <= bf && tc >= 0.0 && (mc.a < 0.5 || tm > tc + 1e-4)) {
        vec3 q = (ro + rd * tc) / ext + 0.5;
        float v = texture(vol, q).r;
        vec3 g = vec3(clamp((v - gray.x) / max(gray.y - gray.x, 1e-4), 0.0, 1.0));
        float w = abs(v - iso) / max(fwidth(v), 1e-6);
        g = mix(vec3(0.33, 0.62, 1.0), g, clamp(w - 0.5, 0.0, 1.0));
        o = vec4(pow(g, vec3(1.0 / 1.1)), clamp((tc - dist + 1.0) * 0.5, 0.0, 0.99)); oaux = vec4(0.0);
        outKeys(under, px);
        return;
      }
      o = vec4(pow(max(under, 0.0), vec3(1.0 / 1.1)), firstT >= 0.0 ? clamp((firstT - dist + 1.0) * 0.5, 0.0, 0.99) : 1.0);
      outKeys(under, px);
      return;
    }
    if (mc.a > 0.5) tf = min(tf, tm);
    vec3 e = 1.0 / vec3(textureSize(vol, 0));
    vec3 gsz = vec3(textureSize(vol, 0));
    if (tf > tn) {
      float t = tn, tf0 = -1.0;
      bool inside = dens((ro + rd * t) / ext + 0.5) >= iso;
      if (inside && capped && smode == 0) {            // cut open by the slab: the cut face, flat
        vec3 L = normalize(rot * vec3(0.4, 0.6, 1.0));
        // (the colour there: a molecular surface's chain / residue colour, a colour ramp - as the traced cut face; the
        // flat base colour before rt-clip, grey-blue across every chain's section)
        vec3 rgb = baseAt((ro + rd * t) / ext + 0.5) * (0.30 + 0.45 * max(dot(fwd, L), 0.0));
        acc = mix(rgb, bg, fog(t * zk)); a = 1.0; firstT = t;
      } else for (int i = 0; i < 2048; i++) {
        t += dt;
        if (t > tf) {
          if (t - dt >= tf) break;
          t = tf;
        }
        vec3 q = (ro + rd * t) / ext + 0.5;
        if (skip && !inside && textureLod(occ, q, skipLod).g == 0.0) { t += skipD - dt; continue; }
        bool above = dens(q) >= iso;
        if (above != inside) {
          float ta = t - dt, tb = t;
          for (int k = 0; k < 5; k++) { float m = 0.5 * (ta + tb); if ((dens((ro + rd * m) / ext + 0.5) >= iso) == above) tb = m; else ta = m; }
          if (smode == 2 && mFront) { if (tf0 < 0.0) tf0 = tb; else if (tb - tf0 > mFrontB) break; }   // past the front layer: nothing more
          vec3 qh = (ro + rd * tb) / ext + 0.5;
          vec3 gr = vec3(dens(qh + vec3(e.x, 0, 0)) - dens(qh - vec3(e.x, 0, 0)), dens(qh + vec3(0, e.y, 0)) - dens(qh - vec3(0, e.y, 0)),
                         dens(qh + vec3(0, 0, e.z)) - dens(qh - vec3(0, 0, e.z)));
          vec3 n = -normalize(gr / ext + 1e-9);        // outward
          float nv = abs(dot(n, rd));
          float z = tb * zk, fg = fog(z);
          vec3 rgb; float al = 0.0; vec3 base = baseAt(qh);
          // (per-residue opacity: an opaque part drawn as the solid look, the others as the transparent one's)
          float sa = salpha;
          if (useSop && smode == 1) { vec4 so = textureLod(sop, qh * soq, 0.0); sa = max(0.1, mix(1.0, so.r, so.a)); }
          // (an opaque part met from inside - the way out of a see-through chain fused with it - is drawn below as the
          // transparent look's back face, opaque; else an opaque chain behind a see-through one vanished where they join)
          if (smode == 0 || (useSop && smode == 1 && sa > 0.995 && above)) {   // solid: the first surface entered
            if (above) {
              vec3 L = normalize(rot * (light == 0 && !customLight && lightParams.w < 0.5 ? vec3(0.4, 0.6, 1.0) : keyDir));
              float diff = max(dot(n, L), 0.0), fill = max(dot(n, -rd), 0.0);
              float spec = pow(max(dot(n, normalize(L - rd)), 0.0), 40.0);
              if (light == 0 || !occOn) rgb = base * (0.22 * lightParams.x + 0.62 * lightParams.y * diff + 0.22 * fill) + vec3(0.35 * lightParams.z) * spec;
              else {
                float ao = ambient(ro + rd * tb, n);
                if (light == 2) {
                  vec3 wp = ro + rd * tb;
                  float sh = shadowStrength > 0.0 ? 1.0 - shadowStrength * cone(wp + n * ovox, L, 0.1 * shadowSoftness, 1.5 * ovox, 2.0, shSteps, 1.0) : 1.0;
                  sh *= modelShadow(transpose(rot) * (wp - ro));
                  rgb = base * (lightParams.x * (0.08 + 0.50 * ao) + lightParams.y * 0.80 * diff * sh) + vec3(0.32 * lightParams.z) * spec * sh;
                } else rgb = base * (lightParams.x * (0.10 + 0.78 * ao) + lightParams.y * 0.30 * diff * (0.4 + 0.6 * ao)) + vec3(0.16 * lightParams.z) * spec * ao;
              }
              al = 1.0;
            }
          } else if (smode == 1) {                     // transparent: every surface, its edge more opaque (glass)
            vec3 L = normalize(rot * (customLight || lightParams.w > 0.5 ? keyDir : vec3(0.4, 0.6, 1.0)));
            float diff = max(dot(n * (above ? 1.0 : -1.0), L), 0.0);
            rgb = base * (0.45 * lightParams.x + 0.60 * lightParams.y * diff) + vec3(0.25 * lightParams.z) * pow(max(dot(n * (above ? 1.0 : -1.0), normalize(L - rd)), 0.0), 40.0);
            if (lightParams.w > 0.5 && light > 0 && occOn && above) {
              // Shade the outer boundary only, keeping interior transparent layers readable. While the view moves (aoLayers 1)
              // only the first boundary met traces its cones; the ones behind it take its occlusion (they are seen through it)
              vec3 wp = ro + rd * tb;
              float ao = nao < aoLayers ? ambient(wp, n) : ao0, sh = 1.0;
              if (nao == 0) ao0 = ao;
              nao++;
              if (light == 2 && shadowStrength > 0.0) sh = 1.0 - shadowStrength * cone(wp + n * ovox, L, 0.1 * shadowSoftness, 1.5 * ovox, 2.0, shSteps, 1.0);
              rgb *= (0.45 + 0.55 * ao) * (0.4 + 0.6 * sh);
            }
            al = useSop && sa > 0.995 ? 1.0 : (above ? 1.0 : 0.4) * (sa + (1.0 - sa) * 0.75 * pow(1.0 - nv, 2.0));
          } else {                                     // mesh: where the surface crosses the voxel planes
            // the Coot look (the earlier mesh was poorly visible next to Coot's): bright-blue lines ~1 px wide at 0.85 opacity; the
            // transparent look's opacity (0.3 by default) no longer applies to the mesh (fully opaque made a wall when zoomed out), and it is not darkened by angle
            vec3 gq = qh * gsz / meshStep;
            vec3 dl = (0.5 - abs(fract(gq) - 0.5)) / max(sqrt(max(1.0 - n * n, 0.0)), vec3(0.2));
            float lw = 1.05 * tb * pxk * max(max(gsz.x, gsz.y), gsz.z) / meshStep;
            float c = 1.0 - smoothstep(0.45 * lw, 1.15 * lw, min(min(dl.x, dl.y), dl.z));
            rgb = base * (1.0 + 0.15 * nv);            // the page's map colour (Coot blue by default: modelreport.js)
            al = c * min(0.85, 0.6 + salpha);
          }
          if (al > 0.0) {
            // the depth code: solid and see-through surfaces; a mesh line keeps what lies behind it (else the far code
            // 0.992: covered, but no step for the screen pass to outline - it drew a black grid over every mesh)
            if (smode == 2) meshSeen = true;
            else if (firstT < 0.0 || tb < firstT) firstT = tb;
            rgb = mix(rgb, bg, fg);
            acc += (1.0 - a) * al * rgb; a += (1.0 - a) * al;
            if (a > 0.985) break;
          }
        }
        inside = above;
        if (t >= tf) break;
      }
    }
    vec3 c = acc + (1.0 - a) * under;
    if (firstT >= 0.0 && (mc.a < 0.5 || firstT < tm)) oaux = vec4(fog(firstT * zk), 0.0, 0.0, 0.0);   // the map's surface in front: its depth cue
    o = vec4(pow(max(c, 0.0), vec3(1.0 / 1.1)), firstT >= 0.0 ? clamp((firstT - dist + 1.0) * 0.5, 0.0, 0.99) : meshSeen && a > 0.01 ? 0.992 : 1.0);
    outKeys(under, px);
  }`;
  // Coot's mesh: the isosurface's triangle edges or the map's contours on the grid planes (mapmesh.js styles, from the map at its own voxel size around the view's
  // centre), each segment a screen-space quad of the line's width (CSS pixels x devicePixelRatio) with an antialiased
  // edge, drawn over the finished picture: occluded by the model (its depth target, read per pixel), cut by the map
  // radius' sphere, the zone and the slab, faded toward the background with depth (the depth cue: across the visible
  // slab - the sphere within the slab / section cuts - front at full colour, back at cue of the way to the background;
  // and the scene's fog)
  const VS_LINE = `#version 300 es
  precision highp float;
  layout(location = 0) in vec2 corner; layout(location = 1) in vec3 p0; layout(location = 2) in vec3 p1;
  ${CAM}
  uniform vec2 vpx; uniform float hw; uniform float zn;
  out vec3 vb; out float vz; out float ex;
  ${window.CelerisVolume.LINE_QUAD_GLSL}
  void main() {
    // (clipped to the near plane: a segment with one end behind the eye is drawn up to it - volume.js lineQuad)
    vec3 a = cam(p0), b = cam(p1);
    gl_Position = lineQuad(a, b, corner, zn, focal, aspect, zA, zB, vpx, hw, vz);
    float t = abs(b.z - a.z) > 1e-9 ? clamp((vz - a.z) / (b.z - a.z), 0.0, 1.0) : corner.x;
    vb = mix(p0 * vs + vo, p1 * vs + vo, t); ex = corner.y * hw;
  }`;
  const FS_LINE = `#version 300 es
  precision highp float; precision highp sampler3D; precision highp sampler2D;
  in vec3 vb; in float vz; in float ex;
  uniform sampler2D mdep; uniform sampler3D zw; uniform bool useZone; uniform vec3 ext; uniform vec4 msph;
  uniform float dist; uniform float cnear; uniform float cfar; uniform float zA; uniform float zB; uniform float hw;
  uniform vec3 col; uniform vec3 bg; uniform float cue; uniform vec3 fogz;
  uniform sampler3D scol; uniform bool useScol; uniform vec3 sq;
  layout(location = 0) out vec4 o; layout(location = 1) out vec4 oz;   // oz: the line's depth code (the screen pass's fog / lens)
  ${window.CelerisVolume.MESH_FRONT_GLSL}
  ${FOG_GLSL}
  float fog(float z) { return fogOf(fogz, z); }
  void main() {
    float s = vz + dist;
    if (fogz.z >= 0.999 && -vz > fogz.y) discard;
    if (s > cnear || s < cfar) discard;
    if (msph.w > 0.0 && distance(vb, msph.xyz) > msph.w) discard;
    if (useZone && texture(zw, vb / ext + 0.5).r < 0.02) discard;
    float nd = 2.0 * texelFetch(mdep, ivec2(gl_FragCoord.xy), 0).r - 1.0;
    if (-vz > zB / (nd + zA) + 2e-4) discard;          // behind an atom / the ribbon
    float a = clamp(hw - abs(ex), 0.0, 1.0);
    if (a <= 0.0) discard;
    if (behindSurface(-vz)) discard;               // (the front layer only: graphics meshLayers 'front')
    // the depth cue over the visible slab: its front (the sphere's or the near cut, whichever is nearer the centre) at
    // full colour, its back at cue toward the background, a gentle curve between (the centre's lines stay bright)
    float fr = msph.w > 0.0 ? min(msph.w, cnear) : cnear, bk = msph.w > 0.0 ? max(-msph.w, cfar) : cfar;
    float k = fr - bk > 1e-6 && fr < 1e5 && bk > -1e5 ? clamp((fr - s) / (fr - bk), 0.0, 1.0) : 0.0;   // (no sphere, no cuts: 1e6)
    k = k * k * (2.0 - k);
    vec3 c0 = col;
    if (useScol) { vec4 m = texture(scol, (vb / ext + 0.5) * sq); c0 = mix(col, m.rgb, m.a); }   // coloured by the model
    vec3 c = mix(c0, bg, cue * k);
    c = mix(c, bg, fog(-vz));
    o = vec4(c * a, a);
    oz = vec4(clamp((-vz - dist + 1.0) * 0.5, 0.0, 0.99));
    gl_FragDepth = a < 0.5 ? 1.0 : gl_FragCoord.z;     // a line's soft edge never hides another line's core
  }`;
  // edges smoothed (FXAA, the simple form) when the view is still; alpha (the depth code) kept
  const FS_AA = `#version 300 es
  precision highp float;
  uniform sampler2D src; out vec4 o;
  float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(src, 0) - 1;
    vec2 px = 1.0 / vec2(textureSize(src, 0)), uv = (gl_FragCoord.xy) * px;
    vec4 m = texelFetch(src, p, 0);
    float lm = lum(m.rgb);
    float nw = lum(texture(src, uv + vec2(-1, 1) * px).rgb), ne = lum(texture(src, uv + vec2(1, 1) * px).rgb);
    float sw = lum(texture(src, uv + vec2(-1, -1) * px).rgb), se = lum(texture(src, uv + vec2(1, -1) * px).rgb);
    float mn = min(lm, min(min(nw, ne), min(sw, se))), mxl = max(lm, max(max(nw, ne), max(sw, se)));
    if (mxl - mn < max(0.04, 0.12 * mxl)) { o = m; return; }
    vec2 d = vec2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    float rd = max((nw + ne + sw + se) * 0.03125, 1.0 / 128.0);
    d = clamp(d / (min(abs(d.x), abs(d.y)) + rd), vec2(-8.0), vec2(8.0)) * px;
    vec3 a = 0.5 * (texture(src, uv + d * (1.0 / 3.0 - 0.5)).rgb + texture(src, uv + d * (2.0 / 3.0 - 0.5)).rgb);
    vec3 b = a * 0.5 + 0.25 * (texture(src, uv - d * 0.5).rgb + texture(src, uv + d * 0.5).rgb);
    float lb = lum(b);
    o = vec4(lb < mn || lb > mxl ? a : b, m.a);
  }`;
  // the mesh layer over the picture (premultiplied; blended by the caller)
  // the selection's outline (selectionMark 'outline'): a pixel not of a marked residue within
  // rad pixels of one (the residue ids of the model's target; a flag per residue in selT) gets the outline's colour, its
  // edge antialiased by the distance; into the line layer, which the screen pass lays over the picture, traced or not
  const FS_SELOUT = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D ids; uniform sampler2D selT; uniform int selW; uniform float rad; uniform vec3 col;
  layout(location = 0) out vec4 o;
  bool marked(ivec2 p) {
    vec4 c = texelFetch(ids, p, 0);
    int k = int(c.r * 255.0 + 0.5) + 256 * int(c.g * 255.0 + 0.5) + 65536 * int(c.b * 255.0 + 0.5) - 1;
    if (k < 0) return false;
    return texelFetch(selT, ivec2(k % selW, k / selW), 0).r > 0.5;
  }
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), sz = textureSize(ids, 0);
    if (marked(p)) discard;
    float best = 1e9; int R = int(ceil(rad));
    for (int y = -4; y <= 4; y++) for (int x = -4; x <= 4; x++) {
      if (abs(x) > R || abs(y) > R) continue;
      float d = length(vec2(x, y));
      if (d >= best || d > rad + 0.5) continue;
      ivec2 q = clamp(p + ivec2(x, y), ivec2(0), sz - 1);
      if (marked(q)) best = d;
    }
    if (best > rad + 0.5) discard;
    float a = clamp(rad + 0.5 - best, 0.0, 1.0);
    o = vec4(col * a, a);
  }`;
  const FS_COPY = `#version 300 es
  precision highp float;
  uniform sampler2D src; out vec4 o;
  void main() { o = texelFetch(src, ivec2(gl_FragCoord.xy), 0); }`;
  Object.assign(MP, {G, ON_PX, depthRange, FOG_GLSL, LOOKS, MATERIALS, VS_CAP, FS_CAP, VS_MESH, INST_GLSL, VS_MESH_I,
    FS_MESH, FS_COMP, VS_LINE, FS_LINE, FS_AA, FS_SELOUT, FS_COPY});
  Object.defineProperties(MP, {
    ZA: {get: () => ZA, set: v_ => { ZA = v_; }}, ZB: {get: () => ZB, set: v_ => { ZB = v_; }},
    ZN: {get: () => ZN, set: v_ => { ZN = v_; }},
  });
})();
