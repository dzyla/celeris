// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// An atomic model and its map as one 3D scene in the viewer's own WebGL2 context (volume.js), for the Fit model and Map vs
// model pages. The model is real geometry: instanced capsule impostors (bonds; lone atoms as spheres), solved per pixel with
// a real depth, and a triangle mesh (ribbon, modelgeom.js). It is drawn first into a colour + depth target; then a ray from
// the eye through each pixel marches the map front to back and stops at the model's depth: surfaces, atoms and ribbon occlude
// each other correctly, and transparency is order-correct by construction (each surface met is composited over what is behind
// it, the model last), with no sorting and no surface mesh, so the threshold stays instant. Why not a triangle mesh of the map:
// marching cubes of a 256^3 map at a low level is millions of triangles per threshold change; the ray costs the same at any
// level. The mesh look is the isosurface's triangle edges or the map's contours on the grid planes as lines (mapmesh.js
// styles; autoLines / the page's modelmap.js lines;
// the crossings with the voxel planes remain for the cut / section views and when no lines are made).
// Depth cue: fog toward the background. Slab, section (the map in greys with atoms cut flat on the plane) and both side by
// side. Zone: weights on the map's grid (only the part that changes is uploaded) multiply the density in the shader, and rays are
// limited to its bounding box: stepping along residues costs a few ms. Labels stay on a 2D canvas over the view. No WebGL2
// or a shader that does not compile: attach throws and the page falls back to modeloverlay.js.
//   v = CelerisModelView.attach(viewer, canvas, trace, {onPick, onHover, onFrame})
//   v.set({mode: 'ribbon' | 'sticks' | 'trace' | 'off', colorBy: 'chain' | 'element' | 'q' | 'cc' | 'b', look: 'bright' | 'coot' | 'cootchain' | 'dim_rim', width, ligands, waters,
//          surface: 'solid' | 'transparent' | 'mesh', transparency (0..0.9), fog (0..1), clip: 'off' | 'slab' | 'section' | 'beside' | 'planes',
//          clip_depth_a, clip_thick_a, clip_front_a, clip_back_a (planes: A from the centre along the view, negative toward
//          the viewer, null off - the Studio's front / back clip), nbr_a})
//   v.focus(residue, {span_a, animate, fly}), v.centreAt([x, y, z] voxels, {span_a}), v.centre(residue), v.atomAt(x, y), v.unfocus(), v.highlight(residue, centre), v.frame(); v.extra([{xyz, color, label}])
//   v.zone({on, radius_a, scope: 'model' | 'chain' | 'near', chain, around, n})
//   v.pickAt(clientX, clientY) -> residue or -1; v.screenOf(i), v.residueScreen(r); v.state, v.stats; v.dispose()
//   v.atomNear(x, y, maxPx, only) -> {atom, depth, residue}; v.pickLimit({atoms, refuse(e, r)} | null): clicks pick only those atoms
//   v.customColors(rgb): a colour per residue (Uint8Array, 3 per residue; colorBy 'custom'), v.atomColors(rgba): per atom over
//   it (alpha 0: the rule's), v.overlay({dashes}), v.editResidues(list), v.reveal(r): a ligand / sugar / ion gone to, drawn
//   v.selection(list): the residues a tool will take, tinted; v.slabAnchor(on): the slab fixed in the model / on the centre
//   v.reps(codes): a representation per residue over the mode (Uint8Array, 1 sticks, 2 ball-and-stick, 3 spheres, 4 hidden;
//   0 the mode's own: the Studio's styles per object / selection); v.hideMap(on): the map not drawn (nor traced)
//   v.display({atoms, cartoon}): the layered display (atoms, cartoon and surface per residue; the Studio): per residue its atoms (codes as reps,
//   4 = atoms hidden) and, apart from them, its cartoon (1 drawn); atoms shown on a drawn cartoon leave their backbone to it
//   (modelgeom backboneLeft: the side chain from CA, tethered to the ribbon), the cartoon never cut by them; reps() again:
//   the editor's rule (a residue in sticks cuts its piece of ribbon - its zone editing needs the backbone)
//   set({selectionMark: 'outline'}): the selection and the chosen residue marked by an outline around them (the line
//   layer, regular and traced alike; none in exports), their colours kept - 'tint' (the default): recoloured / a rim
(function () {
  'use strict';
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
  // ------------------------------------------------------------------ the model lighting
  // Occlusion as light from many directions (the regular renderer; the path tracer has its own): the model's depth seen
  // along MS_DIRS directions spread over the sphere (orthographic, one tile of a depth atlas each), made once per model
  // shape and kept while the view turns; a pixel's ambient light is the share of the directions on its side of the
  // surface that reach it unblocked (cosine weighted), so a crevice, a buried strand or the inner face of a helix bundle
  // darkens at the scale of the whole molecule - the screen-space occlusion before saw only what the picture showed, a few
  // Angstroms around each pixel. The key light ('full' lighting) casts real shadows: one more depth map along it, made
  // again when the view turns. Only the ambient's and the key light's shares of each pixel's brightness (FS_CAP / FS_MESH
  // oshare) are darkened. (Shadow maps: Williams 1978; occlusion as the average of many directional shadow maps is the
  // common multi-shadow ambient occlusion of molecular viewers.)
  // light space: l = transpose(lb) (w - lc) lk, w in box units, lb's columns the light's x, y and its direction (toward
  // the light), lk = 1 / the model's bounding radius: the model within [-1, 1]; depth 0.5 - 0.5 l.z (nearest the light 0)
  const VS_CAP_SH = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 corner;
  layout(location = 1) in vec3 p0; layout(location = 2) in vec3 p1; layout(location = 3) in vec3 rr;
  uniform vec3 vs; uniform vec3 vo; uniform mat3 lb; uniform vec3 lc; uniform float lk; uniform float rk;
  out vec2 vp; flat out vec3 pa; flat out vec3 pb; flat out float rad;
  vec3 L(vec3 v) { return transpose(lb) * (v * vs + vo - lc) * lk; }
  void main() {
    pa = L(p0); pb = L(p1); rad = rr.x * rk * lk;
    vec3 ax = pb - pa; float len = length(ax); vec3 u = len > 1e-7 ? ax / len : vec3(0.0, 0.0, 1.0);
    vec3 a = abs(u.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 v = normalize(cross(u, a)), w = cross(u, v), q = 0.5 * (pa + pb) + u * corner.z * (0.5 * len + rad) + v * corner.x * rad + w * corner.y * rad;
    vp = q.xy;
    gl_Position = vec4(q.xy, -q.z, 1.0);
  }`;
  const FS_CAP_SH = `#version 300 es
  precision highp float;
  in vec2 vp; flat in vec3 pa; flat in vec3 pb; flat in float rad;
  uniform mat3 lb; uniform vec3 lc; uniform float lk; uniform vec4 cut; uniform float cutLo;
  // a ray along -z through the pixel, started just above the capsule (precision: units of the molecule's radius)
  void main() {
    vec3 ro = vec3(vp, max(pa.z, pb.z) + rad + 1e-4), rd = vec3(0.0, 0.0, -1.0);
    vec3 ba = pb - pa, oa = ro - pa;
    float baba = dot(ba, ba), bard = dot(ba, rd), baoa = dot(ba, oa), rdoa = dot(rd, oa), oaoa = dot(oa, oa);
    float t = -1.0;
    if (baba > 1e-12) {
      float a = baba - bard * bard, b = baba * rdoa - baoa * bard, c = baba * oaoa - baoa * baoa - rad * rad * baba, h = b * b - a * c;
      if (h >= 0.0 && a > 1e-12) { float tt = (-b - sqrt(h)) / a, y = baoa + tt * bard; if (y > 0.0 && y < baba) t = tt; }
    }
    if (t < 0.0) {                                   // the end spheres (a lone atom: both)
      float best = 1e9;
      for (int e = 0; e < 2; e++) {
        vec3 oc = ro - (e == 0 ? pa : pb); float b = dot(rd, oc), c = dot(oc, oc) - rad * rad, h = b * b - c;
        if (h >= 0.0) best = min(best, -b - sqrt(h));
      }
      if (best > 1e8) discard;
      t = best;
    }
    // a residue in focus / a slab: what its cut hides casts no shadow (the hit back in box units: lc + lb (l / lk))
    float cs = dot(cut.xyz, lc + lb * (vec3(vp, ro.z - t) / lk));
    if ((cut.w < 1e5 && cs > cut.w) || cs < cutLo) discard;
    gl_FragDepth = clamp(0.5 - 0.5 * (ro.z - t), 0.0, 1.0);
  }`;
  const VS_MESH_SH = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 pos; layout(location = 2) in vec4 col;
  uniform vec3 vs; uniform vec3 vo; uniform mat3 lb; uniform vec3 lc; uniform float lk;
  flat out float vh; out vec3 vw;
  void main() { vw = pos * vs + vo; vec3 q = transpose(lb) * (vw - lc) * lk; vh = col.a; gl_Position = vec4(q.xy, -q.z, 1.0); }`;
  const VS_MESH_SH_I = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 pos; layout(location = 3) in float res;
  ${INST_GLSL}
  uniform vec3 vs; uniform vec3 vo; uniform mat3 lb; uniform vec3 lc; uniform float lk;
  flat out float vh; out vec3 vw;
  void main() { vw = mvP(pos) * vs + vo; vec3 q = transpose(lb) * (vw - lc) * lk; vh = rcAt(res + dres).a; gl_Position = vec4(q.xy, -q.z, 1.0); }`;
  const FS_MESH_SH = `#version 300 es
  precision highp float;
  flat in float vh; in vec3 vw; uniform vec4 cut; uniform float cutLo;
  void main() { float cs = dot(cut.xyz, vw); if (vh < 0.5 || (cut.w < 1e5 && cs > cut.w) || cs < cutLo) discard; }`;
  // the lighting pass: the model's colour (before the map's march) with its ambient share darkened by the occlusion and
  // its key share by the key light's shadow; alpha kept (the context's flag)
  const FS_MSL = `#version 300 es
  precision highp float; precision highp sampler2D; precision highp sampler2DShadow; precision highp int;
  out vec4 o;
  uniform sampler2D mcol; uniform sampler2D mdep; uniform sampler2D mnorm; uniform sampler2D mshare;
  uniform sampler2DShadow msTex; uniform sampler2DShadow keyTex;
  uniform mat3 rot; uniform vec3 ctr; uniform vec2 pan; uniform float dist; uniform float aspect; uniform vec4 tile; uniform float focal;
  uniform float zA; uniform float zB;
  uniform vec3 msDir[64]; uniform int msN; uniform int msG; uniform float msS; uniform vec3 lc; uniform float lk; uniform float msK;
  uniform bool keyOn; uniform mat3 keyB; uniform float keyS; uniform float keyK;
  uniform int msDebug;                                   // (st.msDebug: 1 the occlusion, 2 the key's shadow, 3 the shares)
  uniform int msTaps; uniform float msBlur;              // reads per direction (2: either side of the point) and their offset (texels)
  vec3 basisU(vec3 d) { return normalize(cross(abs(d.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), d)); }
  void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 mc = texelFetch(mcol, px, 0);
    if (mc.a < 0.5) { o = mc; return; }
    vec4 sh = texelFetch(mshare, px, 0);
    if (sh.r + sh.g < 0.002) { o = mc; return; }        // flat cut faces, a flat material: nothing to darken
    vec2 uv = (gl_FragCoord.xy - tile.xy) / tile.zw * 2.0 - 1.0;
    vec3 dc = vec3(uv.x * aspect, uv.y, -focal);
    float len = length(dc), zk = focal / len, d = texelFetch(mdep, px, 0).r;
    float zm = zB / ((2.0 * d - 1.0) + zA), tm = zm / zk;
    vec3 w = ctr + rot * (vec3(-pan.x, -pan.y, dist) + dc / len * tm);
    vec3 n = normalize(rot * (texelFetch(mnorm, px, 0).xyz * 2.0 - 1.0));
    float ao = 1.0;
    if (msN > 0 && msK > 0.0) {
      float texel = 2.0 / msS;                           // one texel of a tile, light units
      vec3 q = (w - lc) * lk + n * 1.5 * texel;            // (the normal's offset: no self-shadowing acne)
      float lit = 0.0, all_ = 0.0;
      for (int k = 0; k < 64; k++) {
        if (k >= msN) break;
        vec3 dk = msDir[k]; float c = dot(n, dk);
        if (c <= 0.0) continue;
        vec3 u = basisU(dk), v = cross(dk, u);
        vec3 l = vec3(dot(u, q), dot(v, q), dot(dk, q));
        // (each direction's map read 1.5 texels off the point, the offset turning with the direction: the 64 shadow edges
        // blur into a gradient instead of 64 steps; the same offsets at every pixel, so no noise)
        float ga = float(k) * 2.3999632;
        vec2 jit = vec2(cos(ga), sin(ga)) * msBlur / msS, o0 = vec2(float(k % msG), float(k / msG));
        float ref = 0.5 - 0.5 * l.z - 0.75 * texel;
        vec2 t = (o0 + clamp(l.xy * 0.5 + 0.5 + jit, 0.5 / msS, 1.0 - 0.5 / msS)) / float(msG);
        float s = textureLod(msTex, vec3(t, ref), 0.0);   // (explicit LOD in the loop: no derivatives in non-uniform flow)
        if (msTaps > 1) { t = (o0 + clamp(l.xy * 0.5 + 0.5 - jit, 0.5 / msS, 1.0 - 0.5 / msS)) / float(msG); s = 0.5 * (s + textureLod(msTex, vec3(t, ref), 0.0)); }
        lit += c * s;
        all_ += c;
      }
      // the share of the light reaching the point, made steeper (x^1.5: an open face stays 1, a crevice's 0.4 becomes 0.25)
      ao = mix(1.0, all_ > 0.0 ? pow(lit / all_, 1.5) : 1.0, msK);
    }
    float ks = 1.0;
    if (keyOn && keyK > 0.0) {
      float texel = 2.0 / keyS;
      vec3 q = transpose(keyB) * ((w - lc) * lk + n * 1.5 * texel);
      vec2 t = clamp(q.xy * 0.5 + 0.5, 0.0, 1.0);
      float s = 0.0;                                     // 3 x 3 bilinear comparisons: a soft edge
      for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) s += textureLod(keyTex, vec3(t + vec2(i, j) / keyS, 0.5 - 0.5 * q.z - 0.75 * texel), 0.0);
      ks = mix(1.0, s / 9.0, keyK);
    }
    o = vec4(mc.rgb * max(0.0, 1.0 - sh.r * (1.0 - ao) - sh.g * (1.0 - ks)), mc.a);
    if (msDebug == 1) o.rgb = vec3(ao); else if (msDebug == 2) o.rgb = vec3(ks); else if (msDebug == 3) o.rgb = vec3(sh.rg, 0.0);
  }`;
  // The map and the model path traced together (volume.js's progressive ray tracer, sceneTracer): every ray - from the eye,
  // toward the key light, the indirect bounce - meets the nearest of the model (a BVH over its capsules and ribbon
  // triangles, modelgeom traceScene, in two float textures) and the map's surface (the volume's march, stopped at the model's
  // distance), so the model shades the map and the map the model: shadows, occlusion and light between them by the same
  // rays. The map's surface solid, transparent (stochastic, camera rays only) or a mesh (its lines, camera rays only); the
  // zone, the map radius' sphere, the colour by the model and the depth cue (as the fog's share of the background:
  // coverage) are the interactive view's.
  // vol: the VOLUMETRIC variant (volume.js VOL_GLSL: the map's density as a cloud, the haze with light shafts); without
  // it the program of before
  // specks: VOL_GLSL's specks too (SPECKS; volume.js rtSpecks)
  const FS_TRACE = (vol = false, specks = false) => window.CelerisVolume.RAY_GLSL + '\n#define VOLUMETRIC ' + (vol ? 1 : 0) + '\n' + (vol && specks ? '#define SPECKS 1\n' : '') + `
  uniform highp sampler2D bvhN; uniform highp sampler2D bvhP; uniform bool modelOn;
  uniform highp sampler3D zw; uniform bool useZone; uniform highp sampler3D scol; uniform bool useScol; uniform vec3 sq;
  uniform vec4 msph; uniform vec3 fogz; uniform float epsM;
  uniform float mapAlphaM; uniform float meshStepT;
  uniform vec2 mapMat;                             // the map's finish (roughness, reflectivity; x < 0: the view's): Studio
  // a molecular surface of several models: the finish of the model under each point (r, f, own flag in b; a: its weight)
  uniform highp sampler3D smat; uniform bool useSmat; uniform vec3 smq;
  uniform highp sampler3D sop; uniform bool useSop; uniform vec3 soq;   // the surface's opacity per residue (studio-surf; off: mapAlphaM)
  float sopAt(vec3 q) { vec4 m = textureLod(sop, q * soq, 0.0); return max(0.1, mix(1.0, m.r, m.a)); }
  // other maps' surfaces on the drawn map's grid (setMapSurfaces: up to 4, one a channel): each its level, opacity and
  // colour - the Studio's fading maps, traced as surfaces that grow see-through as the drawn map's own fade does
  uniform highp sampler3D ovs; uniform int ovN; uniform vec4 ovIso; uniform vec4 ovA; uniform vec3 ovCol[4];
  bvec4 ovIn(vec3 q) { return bvec4(greaterThanEqual(textureLod(ovs, q, 0.0), ovIso)) ; }
  bool rtCam;                                      // the ray now traced is the camera's: a transparent or mesh map is seen
  ${FOG_GLSL}
  ivec2 tx(int i) { return ivec2(i & 4095, i >> 12); }
  float densZ(vec3 q) { float v = textureLod(vol, q, 0.0).r; if (useZone && v > zero) v = zero + (v - zero) * textureLod(zw, q, 0.0).r; return v; }
  bool inMap(vec3 q) { return densZ(q) >= iso && (msph.w <= 0.0 || distance((q - 0.5) * ext, msph.xyz) <= msph.w); }
#if VOLUMETRIC
  uniform vec4 vSph;                               // the cloud's map radius (w > 0: the density beyond it is not there)
  float volD(vec3 q) { return vSph.w > 0.0 && distance((q - 0.5) * ext, vSph.xyz) > vSph.w ? 0.0 : densZ(q); }
  vec3 volAlbedo(vec3 q) {
    vec3 c = useCol ? ramp(textureLod(col, q, 0.0).r) : base;
    if (useScol) { vec4 m = textureLod(scol, q * sq, 0.0); c = mix(c, m.rgb, m.a); }
    return pow(max(c, vec3(0)), vec3(2.2));
  }
` + window.CelerisVolume.VOL_GLSL + `
#endif
  // the map's surface along the ray before tmax (the map tracer's march with the zone, the sphere and empty-space skipping)
  // A transparent surface (since rt-quality) is kept at each crossing with its opacity (stochastic, as FS_RAY), a mesh only
  // on its lines; either is seen by the camera's rays only - no shadow, no bounce stopped (a model inside a shell came out
  // black when the shell absorbed its light). Before, the map was opaque while tracing
  bool mapHit(vec3 origin, vec3 direction, float tmax, out vec3 p, out vec3 n, out vec3 colour) {
#if VOLUMETRIC
    if (vCloud == 2) return false;                 // (the cloud alone: no surface)
#endif
    bool solid = mesh == 0 && mapAlphaM >= 1.0;
    bool perRes = useSop && !solid && mesh == 0;     // (opaque parts stop every ray, see-through ones the camera's only)
    bool drawnOn = solid || rtCam || perRes;        // (the drawn map can stop this ray)
    bool ovOn = ovN > 0 && (rtCam || any(greaterThanEqual(ovA, vec4(1.0))));   // (another map's surface can)
    if (!drawnOn && !ovOn) return false;
    vec3 safeDir = mix(direction, vec3(1e-8), lessThan(abs(direction), vec3(1e-8)));
    vec3 a = (-ext * 0.5 - origin) / safeDir, b = (ext * 0.5 - origin) / safeDir;
    vec3 lo = min(a, b), hi = max(a, b);
    float nearT = max(max(lo.x, lo.y), lo.z), farT = min(min(min(hi.x, hi.y), hi.z), tmax);
    float t = max(nearT, 0.0);
    if (farT < t) return false;
    bool capIn;                                      // (the clip, volume.js RAY_GLSL: the slab's part; a solid's cut face)
    if (!clipRay(origin, direction, t, farT, capIn)) return false;
    capIn = capIn && (rtClipM & 2) != 0 && solid;     // (as FS_COMP: the solid look's cut face; see-through and mesh open)
    vec3 sz = vec3(textureSize(vol, 0));
    float dt = 0.65 / max(max(sz.x, sz.y), sz.z);
    float previousT = t, tf0 = -1.0;
    bool previousInside = inMap((origin + direction * t) / ext + 0.5);
    bool hit = drawnOn && previousInside && (nearT > 0.0 || capIn) && mesh == 0 && (solid || (perRes ? (sopAt((origin + direction * t) / ext + 0.5) > 0.995 || (rtCam && randomFloat() < sopAt((origin + direction * t) / ext + 0.5))) : randomFloat() < mapAlphaM)), lineHit = false, capHit = hit && capIn;
    int ovHit = -1;
    bvec4 ovPrev = ovOn ? ovIn((origin + direction * t) / ext + 0.5) : bvec4(false);
    for (int i = 0; i < 4096; i++) {
      if (hit || t > farT) break;
      vec3 q = (origin + direction * t) / ext + 0.5;
      // (the occupancy is the drawn map's: no skipping past another map's surface)
      if (skip && !ovOn && !previousInside && t + skipD < farT && textureLod(occ, q, skipLod).g == 0.0) { previousT = t; t += skipD; continue; }   // (not past the model: its surface is the end)
      previousT = t; t += dt;
      bool inside = inMap((origin + direction * min(t, farT)) / ext + 0.5);
      float ovT = 1e30; int ovC = -1;                // (the nearest other map's surface kept in this step)
      if (ovOn) {                                    // another map's surface crossed in this step
        bvec4 ovNow = ovIn((origin + direction * min(t, farT)) / ext + 0.5);
        for (int c = 0; c < 4; c++) {
          if (c >= ovN || ovNow[c] == ovPrev[c]) continue;
          float left = previousT, right = min(t, farT);
          for (int j = 0; j < 6; j++) {
            float mid = (left + right) * 0.5;
            if (ovIn((origin + direction * mid) / ext + 0.5)[c] == ovPrev[c]) left = mid; else right = mid;
          }
          float th = (left + right) * 0.5, a = ovA[c];
          vec3 qh = (origin + direction * th) / ext + 0.5, eh = 1.0 / sz;
          vec3 g = vec3(textureLod(ovs, qh + vec3(eh.x, 0, 0), 0.0)[c] - textureLod(ovs, qh - vec3(eh.x, 0, 0), 0.0)[c],
                        textureLod(ovs, qh + vec3(0, eh.y, 0), 0.0)[c] - textureLod(ovs, qh - vec3(0, eh.y, 0), 0.0)[c],
                        textureLod(ovs, qh + vec3(0, 0, eh.z), 0.0)[c] - textureLod(ovs, qh - vec3(0, 0, eh.z), 0.0)[c]);
          float nv = dot(g, g) > 1e-12 ? abs(dot(normalize(g / ext), direction)) : 1.0;
          // (as the drawn map's see-through surface, its rim too - all of it going to nothing with the fade)
          if (th < ovT && (a >= 1.0 || (rtCam && randomFloat() < (ovPrev[c] ? 0.4 : 1.0) * a * (1.0 + (1.0 - a) * 0.75 * pow(1.0 - nv, 2.0))))) { ovT = th; ovC = c; }
        }
        ovPrev = ovNow;
      }
      if (!drawnOn) { if (ovC >= 0) { t = ovT; hit = true; ovHit = ovC; break; } previousInside = inside; continue; }
      if (inside != previousInside) {
        float left = previousT, right = min(t, farT);
        for (int j = 0; j < 6; j++) {
          float mid = (left + right) * 0.5;
          if (inMap((origin + direction * mid) / ext + 0.5) == previousInside) left = mid; else right = mid;
        }
        float th = (left + right) * 0.5;
        if (solid) { t = th; hit = true; }
        else if (mesh == 1) {
          // the front layer only: lines within mFrontB of the first density crossing (the radius' sphere is none)
          bool real = !mFront || (densZ((origin + direction * left) / ext + 0.5) >= iso) != (densZ((origin + direction * right) / ext + 0.5) >= iso);
          bool fr = !mFront || (real && (tf0 < 0.0 || th - tf0 <= mFrontB));
          if (real && tf0 < 0.0) tf0 = th;
          if (fr && onMeshLine((origin + direction * th) / ext + 0.5, th, meshStepT)) { t = th; hit = true; lineHit = true; }
        }
        else {
          vec3 qh = (origin + direction * th) / ext + 0.5, eh = 1.0 / sz;
          vec3 g = vec3(densZ(qh + vec3(eh.x, 0, 0)) - densZ(qh - vec3(eh.x, 0, 0)), densZ(qh + vec3(0, eh.y, 0)) - densZ(qh - vec3(0, eh.y, 0)),
                        densZ(qh + vec3(0, 0, eh.z)) - densZ(qh - vec3(0, 0, eh.z)));
          float nv = dot(g, g) > 1e-12 ? abs(dot(normalize(g / ext), direction)) : 1.0;
          if (perRes) {
            float sa = sopAt(qh);
            if (sa > 0.995) { t = th; hit = true; }            // (opaque: in or out - out of a see-through chain fused with it)
            else if (rtCam && randomFloat() < (previousInside ? 0.4 : 1.0) * (sa + (1.0 - sa) * 0.75 * pow(1.0 - nv, 2.0))) { t = th; hit = true; }
          } else {
          float keep = (previousInside ? 0.4 : 1.0) * (mapAlphaM + (1.0 - mapAlphaM) * 0.75 * pow(1.0 - nv, 2.0));
          if (randomFloat() < keep) { t = th; hit = true; }
          }
        }
      }
      if (ovC >= 0 && (!hit || ovT < t)) { t = ovT; hit = true; ovHit = ovC; lineHit = false; capHit = false; }   // (the nearer of the two)
      previousInside = inside;
    }
    if (!hit) return false;
    p = origin + direction * t;
    vec3 q = p / ext + 0.5, e = 1.0 / sz;
    if (ovHit >= 0) {                              // another map's surface: its own normal and colour
      vec3 gr = vec3(textureLod(ovs, q + vec3(e.x, 0, 0), 0.0)[ovHit] - textureLod(ovs, q - vec3(e.x, 0, 0), 0.0)[ovHit],
                     textureLod(ovs, q + vec3(0, e.y, 0), 0.0)[ovHit] - textureLod(ovs, q - vec3(0, e.y, 0), 0.0)[ovHit],
                     textureLod(ovs, q + vec3(0, 0, e.z), 0.0)[ovHit] - textureLod(ovs, q - vec3(0, 0, e.z), 0.0)[ovHit]) / (e * ext);
      n = dot(gr, gr) > 1e-10 ? -normalize(gr) : -direction;
      if (dot(n, direction) > 0.0) n = -n;
      colour = pow(max(ovCol[ovHit], vec3(0)), vec3(2.2));
      return true;
    }
    vec3 grad = vec3(densZ(q + vec3(e.x, 0, 0)) - densZ(q - vec3(e.x, 0, 0)), densZ(q + vec3(0, e.y, 0)) - densZ(q - vec3(0, e.y, 0)),
                     densZ(q + vec3(0, 0, e.z)) - densZ(q - vec3(0, 0, e.z))) / (e * ext);
    n = dot(grad, grad) > 1e-10 ? -normalize(grad) : -direction;
    if (capHit) n = clipCapN(direction);
    if (dot(n, direction) > 0.0) n = -n;
    vec3 qi = clamp(q - n * e, 0.0, 1.0);
    vec3 c = useCol ? ramp(textureLod(col, qi, 0.0).r) : base;
    if (useScol) { vec4 m = textureLod(scol, qi * sq, 0.0); c = mix(c, m.rgb, m.a); }
    if (lineHit) n = -direction;                   // a mesh line: lit facing the eye
    if (colorBy == 1) { float eyeDistance = length(p - (ctr + rot * vec3(-pan.x, -pan.y, dist))); float depthT = clamp((eyeDistance - dspan.x) / max(dspan.y, 1e-4), 0.0, 1.0); c = mix(front, back, smoothstep(0.0, 1.0, depthT)); }
    colour = pow(max(c, vec3(0)), vec3(2.2));
    return true;
  }
  // the model: modelgeom traceScene's primitives (rayCapsule, rayTriangle and traceRay are the same tests in JS)
  // (0xRRGGBB is a whole number already: round(), not floor(f + 0.5) - above 2^23 a float holds no halves, so f + 0.5
  // rounded up to the next even number: white 0xFFFFFF traced red, pale blue yellow-green)
  vec3 unpackColour(float f) { highp uint v = uint(round(abs(f))); return vec3(float(v >> 16u), float((v >> 8u) & 255u), float(v & 255u)) / 255.0; }
  vec3 octN(float f) {
    vec2 e = vec2(floor(f / 4096.0), mod(f, 4096.0)) / 4095.0 * 2.0 - 1.0;
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return normalize(v);
  }
  float sphT(vec3 oc, vec3 rd) { float b = dot(rd, oc), h = b * b - dot(oc, oc) + 1.0; return h > 0.0 ? -b - sqrt(h) : -1e9; }
  float capT(vec3 o, vec3 d, vec3 a, vec3 b, float r) {
    float t0 = dot(0.5 * (a + b) - o, d);
    vec3 base0 = o + d * t0, A = (a - base0) / r, B = (b - base0) / r;
    vec3 ba = B - A, oa = -A; float baba = dot(ba, ba), tl;
    if (baba < 1e-6) tl = sphT(oa, d);
    else {
      float bard = dot(ba, d), baoa = dot(ba, oa), Aq = baba - bard * bard;
      if (Aq < 1e-5 * baba) { float t1 = sphT(oa, d), t2 = sphT(-B, d); tl = t1 < -1e8 ? t2 : t2 < -1e8 ? t1 : min(t1, t2); }
      else {
        float Bq = baba * dot(d, oa) - baoa * bard, Cq = baba * dot(oa, oa) - baoa * baoa - baba, h = Bq * Bq - Aq * Cq;
        if (h < 0.0) tl = -1e9;
        else { float t = (-Bq - sqrt(h)) / Aq, y = baoa + t * bard; tl = y > 0.0 && y < baba ? t : sphT(y <= 0.0 ? oa : -B, d); }
      }
    }
    return tl < -1e8 ? -1e30 : t0 + r * tl;           // (a miss: -1e30, never an entry behind the ray's start)
  }
  float triT(vec3 o, vec3 d, vec3 v0, vec3 v1, vec3 v2, out vec2 bc) {
    vec3 e1 = v1 - v0, e2 = v2 - v0, pv = cross(d, e2); float det = dot(e1, pv);
    bc = vec2(0.0);
    if (abs(det) < 1e-20) return -1.0;
    vec3 s = o - v0; float u = dot(s, pv) / det; if (u < 0.0 || u > 1.0) return -1.0;
    vec3 qv = cross(s, e1); float v = dot(d, qv) / det; if (v < 0.0 || u + v > 1.0) return -1.0;
    bc = vec2(u, v);
    return dot(e2, qv) / det;
  }
  float boxT(int node, vec3 o, vec3 inv, float tmin, float tmax) {
    vec3 lo = texelFetch(bvhN, tx(2 * node), 0).xyz, hi = texelFetch(bvhN, tx(2 * node + 1), 0).xyz;
    vec3 t1 = (lo - o) * inv, t2 = (hi - o) * inv, a = min(t1, t2), b = max(t1, t2);
    float tn = max(max(a.x, a.y), max(a.z, tmin)), tf = min(min(b.x, b.y), min(b.z, tmax));
    return tn <= tf ? tn : 1e30;
  }
  // the nearest primitive in (tmin, tbest) (any: the first one, for shadow rays): its index, t in tbest, barycentrics in
  // bc. The clip (tmin > 0: the ray enters the slab there, tbest its end): a capsule entered before tmin and still around
  // the ray at tmin is cut there - its cap (modelCap) with the sticks' caps on (rtClipM 4), as FS_CAP's near plane
  bool modelCap; bool capsCut;                     // (capsCut: sceneHit's ray entered the slab at tmin, sticks' caps on)
  int modelHit(vec3 o, vec3 d, float tmin, inout float tbest, out vec2 bc, bool any) {
    bc = vec2(0.0); modelCap = false;
    if (!modelOn) return -1;
    vec3 inv = 1.0 / mix(d, vec3(1e-12), lessThan(abs(d), vec3(1e-12)));
    int stk[64]; float stt[64]; int sp = 0, node = 0, hitPrim = -1;
    bool capOn = capsCut;
    if (boxT(0, o, inv, tmin, tbest) >= 1e29) return -1;
    for (int it = 0; it < 8192; it++) {
      vec4 n0 = texelFetch(bvhN, tx(2 * node), 0), n1 = texelFetch(bvhN, tx(2 * node + 1), 0);
      bool descend = false;
      if (n1.w > 0.5) {
        int first = int(n0.w + 0.5), cnt = int(n1.w + 0.5);
        for (int j = 0; j < 8; j++) {
          if (j >= cnt) break;
          int k = 4 * (first + j);
          vec4 p0 = texelFetch(bvhP, tx(k), 0), p1 = texelFetch(bvhP, tx(k + 1), 0);
          float t; vec2 uv = vec2(0.0); bool cap = false;
          if (p0.w > 0.0) {
            t = capT(o, d, p0.xyz, p1.xyz, p0.w);
            if (capOn && t > -1e29 && t <= tmin) {         // (entered before the slab: inside it at tmin - cut there)
              vec3 q = o + d * tmin, ba = p1.xyz - p0.xyz; float bb = dot(ba, ba);
              float h = bb > 1e-14 ? clamp(dot(q - p0.xyz, ba) / bb, 0.0, 1.0) : 0.0;
              if (length(q - p0.xyz - h * ba) < p0.w) { t = tmin + 1e-7; cap = true; }
            }
          }
          else t = triT(o, d, p0.xyz, p1.xyz, texelFetch(bvhP, tx(k + 2), 0).xyz, uv);
          if (t > tmin && t < tbest) { tbest = t; hitPrim = first + j; bc = uv; modelCap = cap; if (any) return hitPrim; }
        }
      } else {
        int l = node + 1, r = int(n0.w + 0.5);
        float tl = boxT(l, o, inv, tmin, tbest), tr = boxT(r, o, inv, tmin, tbest);
        if (tl > tr) { int x = l; l = r; r = x; float y = tl; tl = tr; tr = y; }
        if (tl < 1e29) {
          if (tr < 1e29 && sp < 64) { stk[sp] = r; stt[sp] = tr; sp++; }
          node = l; descend = true;
        }
      }
      if (!descend) {
        bool found = false;
        while (sp > 0) { sp--; if (stt[sp] < tbest) { node = stk[sp]; found = true; break; } }
        if (!found) break;
      }
    }
    return hitPrim;
  }
  // a triangle seen from inside (its outward normal along the ray): with the ribbon's cut faces on (rtClipM 8), the first
  // one met within ribCapT of the slab's plane is the inside of the closed ribbon the plane cut (FS_MESH's capR rule)
  uniform float ribCapT;
  bool triBack(int prim, vec2 bc, vec3 d) {
    int k = 4 * prim; vec4 p0 = texelFetch(bvhP, tx(k), 0);
    if (p0.w > 0.0) return false;
    vec4 p3 = texelFetch(bvhP, tx(k + 3), 0); float w = 1.0 - bc.x - bc.y;
    return dot(w * octN(p3.x) + bc.x * octN(p3.y) + bc.y * octN(p3.z), d) > 0.0;
  }
  // a primitive's finish code (modelgeom traceScene: 0 the view's, else 1 + roughness 0..255 + 256 x reflectivity 0..255)
  void matOf(float code) {
    if (code < 0.5) { hitMat = vec2(-1.0); return; }
    float c = floor(code + 0.5) - 1.0;
    hitMat = vec2(max(mod(c, 256.0) / 255.0, 0.04), floor(c / 256.0) / 255.0);
  }
  // the point, normal and colour (linear) of a model hit
  void modelSurface(int prim, vec3 o, vec3 d, float t, vec2 bc, out vec3 p, out vec3 n, out vec3 colour) {
    int k = 4 * prim;
    vec4 p0 = texelFetch(bvhP, tx(k), 0), p1 = texelFetch(bvhP, tx(k + 1), 0), p2 = texelFetch(bvhP, tx(k + 2), 0);
    p = o + d * t;
    vec3 c;
    if (p0.w > 0.0) {
      vec3 ba = p1.xyz - p0.xyz; float baba = dot(ba, ba);
      float h = baba > 1e-14 ? clamp(dot(p - p0.xyz, ba) / baba, 0.0, 1.0) : 0.0;
      n = normalize(p - p0.xyz - h * ba);
      c = unpackColour(h < 0.5 ? p1.w : p2.x);
      matOf(texelFetch(bvhP, tx(k + 3), 0).w);
    } else {
      vec4 p3 = texelFetch(bvhP, tx(k + 3), 0);
      matOf(p3.w);
      float w = 1.0 - bc.x - bc.y;
      n = normalize(w * octN(p3.x) + bc.x * octN(p3.y) + bc.y * octN(p3.z));
      c = w * unpackColour(-p0.w - 1.0) + bc.x * unpackColour(p1.w) + bc.y * unpackColour(p2.w);
    }
    if (modelCap) n = clipCapN(d);                 // (a stick cut by the clip: its flat face)
    if (dot(n, d) > 0.0) n = -n;
    colour = pow(max(c, vec3(0)), vec3(2.2));
  }
  // the nearest surface of either: 0 none, 1 the map, 2 the model; eps: how far to start the next ray off it
  // (any: a shadow ray - the first model primitive is enough, and only "something" is asked)
  int sceneHit(vec3 o, vec3 d, bool any, float tmax, out vec3 p, out vec3 n, out vec3 c, out float eps) {
    float tm = tmax; vec2 bc;
    float tf = rtFloorMode == 2 ? floorT(o, d) : -1.0;    // the floor (rtFloorMode 2): a surface of the scene
    if (tf > 0.0 && tf < tm) tm = tf; else tf = -1.0;
    // the clip (volume.js RAY_GLSL): the model only within the slab (the floor is the stage's: not cut; mapHit cuts the map)
    float tc0 = 0.0, tc1 = tm; bool cin;
    bool inSlab = clipRay(o, d, tc0, tc1, cin);
    capsCut = cin && (rtClipM & 4) != 0;
    int prim = -1;
    if (inSlab) {
      float tmc = tc1; prim = modelHit(o, d, tc0, tmc, bc, any);
      if (prim >= 0) {
        tm = tmc;
        if (cin && !any && !modelCap && (rtClipM & 8) != 0 && tmc - tc0 < ribCapT && triBack(prim, bc, d)) { tm = tc0 + 1e-7; modelCap = true; }
      }
    }
    else modelCap = false;
    if (any && prim >= 0) { p = o; n = -d; c = vec3(0.0); eps = epsM; return 2; }
    if (mapHit(o, d, tm, p, n, c)) {
      hitMat = mapMat;
      if (useSmat) { vec4 m = textureLod(smat, (p / ext + 0.5) * smq, 0.0); if (m.a > 0.02 && m.b > 0.5) hitMat = vec2(max(m.r, 0.04), m.g); }
      eps = 0.9 / max(max(float(textureSize(vol, 0).x), float(textureSize(vol, 0).y)), float(textureSize(vol, 0).z)); return 1; }
    if (prim < 0) {
      if (tf > 0.0 && floorFade(o + d * tf) > 0.0) { p = o + d * tf; n = rtFloorP.xyz; c = vec3(0.8); eps = epsM; hitMat = vec2(0.9, 0.0); return 3; }
      return 0;
    }
    modelSurface(prim, o, d, tm, bc, p, n, c); eps = epsM;
    return 2;
  }
` + (vol ? FS_TRACE_MAIN_V : FS_TRACE_MAIN);
  // the tracer's main without the media (the program of before) and with them
  const FS_TRACE_MAIN = `
  void main() {
    rtBegin();
    vec3 eye, origin, direction;
    cameraRay(true, eye, origin, direction);
    vec3 forward = rot * vec3(0, 0, -1);
    // a residue in focus: its near plane is the clip's (rt-clip: tracer.clip(); before, the camera's rays only started
    // there - what lay in front still cast its shadows, where the regular picture's lighting pass cuts it too, msCut)
    vec3 throughput = vec3(1), radiance = vec3(0); float coverage = 0.0;
    // One sceneHit in the program: the path's rays and their shadow rays take turns in one loop (a shadow ray is the
    // step after the hit that asked for it). A Direct3D driver inlines every call - with a call per bounce and one
    // per shadow, the BVH walk and the map's march were compiled six times, and the page waited for it.
    int bounce = 0; bool shadow = false, done = false, catcher = false; vec3 so = vec3(0.0), sd = vec3(0.0, 0.0, 1.0), lit = vec3(0.0); float sl = 1e9;
    for (int step = 0; step < 6; step++) {
      if (!shadow && (done || bounce > bounceCount)) break;
      vec3 p, n, c; float eps;
      rtCam = !shadow && bounce == 0;
      int kind = sceneHit(shadow ? so : origin, shadow ? sd : direction, shadow, shadow ? sl : bounce == 0 ? 1e9 : aoReach(), p, n, c, eps);
      if (shadow) {
        if (catcher) { coverage = kind != 0 ? 0.65 * floorFade(so) : 0.0; catcher = false; shadow = false; done = true; bounce = bounceCount + 1; continue; }
        if (kind == 0) radiance += lit; shadow = false; continue;
      }
      if (kind == 0 && bounce == 0 && rtFloorMode == 1) {    // a shadow catcher under the scene: the background, shaded
        float tf = floorT(origin, direction);
        if (tf > 0.0) {
          vec3 fp = origin + direction * tf; vec3 L; float up = catcherRay(L);     // (the key light's shadow alone: volume.js)
          if (up > 0.0 && floorFade(fp) > 0.0) { shadow = true; catcher = true; so = fp + rtFloorP.xyz * epsM; sd = L; sl = 1e9; continue; }
        }
      }
      if (kind == 0) {
        if (bounce > 0) radiance += throughput * environment(direction);
        break;
      }
      if (bounce == 0) { coverage = (1.0 - fogOf(fogz, dot(p - eye, forward))) * (kind == 3 ? floorFade(p) : 1.0); rtFirst(n, length(p - eye), c); if (kind == 3) rtZ = 1.0; }
      else if (rtAO.y < 1.0) { radiance += throughput * (1.0 - rtAO.y) * environment(direction); throughput *= rtAO.y; }
      if (rtFirstOnly) break;                         // (volume.js RT_OUT 1 / 2: the first hit's normal, depth, albedo)
      vec3 view = -direction;
      radiance += throughput * ambientFill(n, c);
      rtHitP = p;
      vec3 L; vec3 l = directLight(n, view, c, L);
      if (dot(l, l) > 0.0) { lit = throughput * l; shadow = true; so = p + n * eps; sd = L; sl = rtLightT; }
      vec3 next = nextDirection(n, view); float pdf;
      vec3 f = bsdf(n, view, next, c, pdf);
      throughput *= f * max(dot(n, next), 0.0) / max(pdf, 1e-6);
      if (max(max(throughput.x, throughput.y), throughput.z) < 0.0001) done = true;
      origin = p + n * eps; direction = next; bounce++;
    }
    rtEnd(radiance, coverage);
  }`;
  const FS_TRACE_MAIN_V = `
  void main() {
    rtBegin(); vBegin();
    vec3 eye, origin, direction;
    cameraRay(true, eye, origin, direction);
    vec3 forward = rot * vec3(0, 0, -1);
    vec3 throughput = vec3(1), radiance = vec3(0); float coverage = 0.0;
    int bounce = 0; bool shadow = false, done = false, catcher = false; vec3 so = vec3(0.0), sd = vec3(0.0, 0.0, 1.0), lit = vec3(0.0); float sl = 1e9;
    // the media (VOL_GLSL): the haze's transmittance to the camera ray's first event and its in-scatter before it
    // (premultiplied); its shadow ray waits (hz*) until the step after the surface's own; vZ: the surface behind a cloud
    // event (the depth code of the denoiser and the outlines); dir0: the camera ray's direction. One sceneHit as before
    float vT = 1.0, vZ = 1e9, hzL = 1e9; vec3 vPre = vec3(0.0), dir0 = direction, hzO = vec3(0.0), hzD = vec3(0.0, 0.0, 1.0), hzLit = vec3(0.0);
    bool hzWait = false, hzNow = false;
#ifdef SPECKS
    bool kNee = false;                                // (the last hit took the near specks' light: speckLight)
#endif
    for (int step = 0; step < 8; step++) {
      if (!shadow && hzWait) { shadow = true; hzNow = true; hzWait = false; so = hzO; sd = hzD; sl = hzL; lit = hzLit; }
      if (!shadow && (done || bounce > bounceCount)) break;
      vec3 p, n, c; float eps;
      rtCam = !shadow && bounce == 0;
      int kind = sceneHit(shadow ? so : origin, shadow ? sd : direction, shadow, shadow ? sl : bounce == 0 ? 1e9 : aoReach(), p, n, c, eps);
      if (shadow) {
        if (catcher) { coverage = kind != 0 ? 0.65 * floorFade(so) : 0.0; catcher = false; shadow = false; done = true; bounce = bounceCount + 1; continue; }
        if (kind == 0) { vec3 add = lit * cloudTr(so, sd, sl); if (hzNow) vPre += add; else radiance += add; }
        shadow = false; hzNow = false; continue;
      }
      // the media before what the ray met: a cloud event (kind 4) and, on the camera ray, the haze's in-scatter
      bool med = false;
#ifdef SPECKS
      float tk = -1.0; vec3 kc = vec3(0.0); bool kGlow = false;   // (a speck: kind 5)
#endif
      {
        float tS = kind != 0 ? length(p - origin) : bounce == 0 ? 1e9 : aoReach();
        float tc = vCloud > 0 ? cloudWalk(origin, direction, 0.0, tS, false) : -1.0;
#ifdef SPECKS
        if (bounce == 0) { float lim = tc > 0.0 ? tc : tS, tq = floorT(origin, direction); if (rtFloorMode == 1 && tq > 0.0) lim = min(lim, tq); tk = speckHit(origin, direction, 0.0, lim, kc, kGlow); }
        // (a bounce ray, speck light on: the far specks' glow before what it met - volume.js speckGlow)
        else if (vSpkL > 0.0) radiance += throughput * speckGlow(origin, direction, tc > 0.0 ? tc : kind == 0 ? 1e9 : tS, eye, kNee);
        if (tk > 0.0) tc = tk;                     // (a speck before the cloud's event and what the ray met: volume.js)
#endif
        if (bounce == 0 && vHaze == 1) {
          vec3 xh; float wh; vT = hazeAt(origin, direction, tc > 0.0 ? tc : tS, xh, wh);
          if (wh > 0.0) {
            vPre += wh * vHazeC * mediumAmbient() * rtSizes.z;
            rtHitP = xh; vec3 Lh; vec3 lh = mediumLight(direction, vHazeC, vHazeP.y, Lh);
            if (dot(lh, lh) > 0.0) { hzWait = true; hzO = xh; hzD = Lh; hzL = rtLightT; hzLit = wh * lh; }
          }
        }
        if (tc > 0.0) { med = true; kind = 4; p = origin + direction * tc; n = -direction; c = cloudAlbedo(p / ext + 0.5); eps = 0.0; hitMat = vec2(-1.0); if (bounce == 0) vZ = tS; }
#ifdef SPECKS
        if (tk > 0.0) { med = false; kind = 5; c = kGlow ? min(kc, vec3(1.0)) : kc; }
#endif
      }
      if (kind == 0 && bounce == 0 && rtFloorMode == 1) {    // a shadow catcher under the scene: the background, shaded
        float tf = floorT(origin, direction);
        if (tf > 0.0) {
          vec3 fp = origin + direction * tf; vec3 L; float up = catcherRay(L);
          if (up > 0.0 && floorFade(fp) > 0.0) { shadow = true; catcher = true; so = fp + rtFloorP.xyz * epsM; sd = L; sl = 1e9; continue; }
        }
      }
      if (kind == 0) {
        if (bounce > 0) radiance += throughput * environment(direction);
        done = true; continue;                     // (not break: the haze's shadow ray may wait)
      }
      if (bounce == 0) {
        coverage = (1.0 - fogOf(fogz, dot(p - eye, forward))) * (kind == 3 ? floorFade(p) : 1.0); rtFirst(n, length(p - eye), c); if (kind == 3) rtZ = 1.0;
        if (med) rtZ = vZ < 1e8 ? clamp((length(origin + direction * vZ - eye) - dist + 1.0) * 0.5, 0.0, 0.999) : 1.0;
      }
      else if (rtAO.y < 1.0) { radiance += throughput * (1.0 - rtAO.y) * environment(direction); throughput *= rtAO.y; }
      if (rtFirstOnly) break;                         // (volume.js RT_OUT 1 / 2: the first hit's normal, depth, albedo)
#ifdef SPECKS
      if (kind == 5) {                               // a speck: its glow, or the lights it reflects (volume.js)
        if (kGlow) { radiance += throughput * kc; done = true; continue; }
        radiance += throughput * c * mediumAmbient() * rtSizes.z; rtHitP = p; vec3 Lk; vec3 lk = mediumLight(direction, c, vSpkA.w, Lk);
        if (dot(lk, lk) > 0.0) { lit = throughput * lk; shadow = true; so = p; sd = Lk; sl = rtLightT; }
        throughput *= c; origin = p; direction = hgSample(direction, vSpkA.w); bounce++; continue;
      }
#endif
      vec3 view = -direction, L, l;
      if (med) { radiance += throughput * c * mediumAmbient() * rtSizes.z; rtHitP = p; l = mediumLight(direction, c, vCloudP.w, L); }
      else { radiance += throughput * ambientFill(n, c); rtHitP = p; l = directLight(n, view, c, L); }
      float lT = rtLightT;
#ifdef SPECKS
      kNee = !med && vSpkL > 0.0;                    // (speck light: the shadow ray to the light or to a speck near - volume.js)
      if (kNee) {
        vec3 Ls; float dls; vec3 ls = speckLight(p, n, eye, Ls, dls);
        if (dot(ls, ls) > 0.0) {
          float pf; ls *= bsdf(n, view, Ls, c, pf) * max(dot(n, Ls), 0.0);
          float a = dot(ls, vec3(0.2126, 0.7152, 0.0722)), b = dot(l, vec3(0.2126, 0.7152, 0.0722)), P = a / max(a + b, 1e-20);
          if (P > 0.0) { if (P >= 1.0 || vRand() < P) { l = ls / P; L = Ls; lT = dls; } else l /= 1.0 - P; }
        }
      }
#endif
      if (dot(l, l) > 0.0) { lit = throughput * l; shadow = true; so = p + n * eps; sd = L; sl = lT; }
      if (med) { throughput *= c; origin = p; direction = hgSample(direction, vCloudP.w); bounce++; continue; }
      vec3 next = nextDirection(n, view); float pdf;
      vec3 f = bsdf(n, view, next, c, pdf);
      throughput *= f * max(dot(n, next), 0.0) / max(pdf, 1e-6);
      if (max(max(throughput.x, throughput.y), throughput.z) < 0.0001) done = true;
      origin = p + n * eps; direction = next; bounce++;
    }
    if (vHaze == 1) {                              // the haze over what the camera ray met (premultiplied by the coverages)
      if (coverage <= 0.0 && vT < 1.0) { rtN = -dir0; rtZ = 1.0; rtA = vHazeC; }   // (the haze alone: the denoiser's guide)
      float C = (1.0 - vT) + vT * coverage; vec3 P = vPre + vT * coverage * radiance;
      radiance = C > 1e-6 ? P / C : vec3(0.0); coverage = C;
    }
    rtEnd(radiance, coverage);
  }`;
  // a box around each capsule: 8 corners, the 12 triangles outward counter-clockwise
  const BOX_V = new Float32Array([-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1]);
  const BOX_I = new Uint16Array([0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]);

  // the programs a view's first frames need, compiled and linked ahead (prewarm) without asking for their status: the
  // GPU process compiles them while the page waits for its map, where attach compiled them one by one on the main thread
  // (1.0 s of a model page's start on a 5080, the composite with kept pixels 0.6 s more at the first still frame).
  // attach takes them by their source (WARM: gl -> source -> program) and checks them then; a failed one is made again
  // the usual way (its error message)
  const WARM = new WeakMap();
  const warmSources = () => [[VS_CAP, FS_CAP], [VS_MESH, FS_MESH], [window.CelerisVolume.VS, FS_COMP()], [window.CelerisVolume.VS, FS_AA],
    [VS_LINE, FS_LINE], [window.CelerisVolume.VS, FS_COPY], [window.CelerisVolume.VS, FS_COMP(true)]];
  function prewarm(viewer) {
    if (!G || !window.CelerisVolume || !viewer || !viewer.gl || WARM.has(viewer.gl)) return;
    const gl = viewer.gl, m = new Map();
    try { gl.getExtension('KHR_parallel_shader_compile'); } catch (e) { /* compiled in order then */ }
    for (const [vs, fs] of warmSources()) {
      const p = gl.createProgram();
      for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const sh = gl.createShader(t); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(p, sh); }
      gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      m.set(vs + '\u0000' + fs, p);
    }
    WARM.set(gl, m);
  }

  function attach(viewer, mapCanvas, trace, opts = {}) {
    if (!G || !window.CelerisVolume || !viewer.gl) throw new Error('no model renderer');
    const gl = viewer.gl, vst = viewer.state, software = !!viewer.software;
    const compile = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader'); return s; };
    const warm = WARM.get(gl);
    const program = (vs, fs) => {
      const key = vs + '\u0000' + fs, w = warm && warm.get(key);
      if (w) {
        warm.delete(key);
        if (gl.getProgramParameter(w, gl.LINK_STATUS)) {
          const locs = new Map(); w.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(w, n)); return locs.get(n); };
          return w;
        }
        gl.deleteProgram(w);
      }
      const p = gl.createProgram(); gl.attachShader(p, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link');
      const locs = new Map(); p.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(p, n)); return locs.get(n); };
      return p;
    };
    const pCap = program(VS_CAP, FS_CAP), pMesh = program(VS_MESH, FS_MESH);
    let pCompK = null;                                // (FS_COMP(true): made when a target first gets kept pixels)
    const pComp = program(window.CelerisVolume.VS, FS_COMP()), pAA = program(window.CelerisVolume.VS, FS_AA), pLine = program(VS_LINE, FS_LINE);
    const pCopy = program(window.CelerisVolume.VS, FS_COPY);
    let pSelOut = null;                               // (FS_SELOUT: made when an outline is first drawn)
    const texSel = gl.createTexture(), SEL_W = 2048;
    // the residues the outline marks: the selection and the chosen residue (selectionMark 'outline'), none in exports
    const selOutlineOn = exportFrame => st.selectionMark === 'outline' && !exportFrame && (st.sel >= 0 || st.pick.some(v => v));
    function selOutlinePass(tg) {
      if (!pSelOut) { try { pSelOut = program(window.CelerisVolume.VS, FS_SELOUT); } catch (e) { console.warn('selection outline: the program did not compile', e); pSelOut = false; } }
      if (!pSelOut) return;
      const key = st.pickRev + ':' + st.sel + ':' + nres;
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, texSel);
      if (st.selRev !== key) {
        const rows = Math.max(1, Math.ceil((nres + 1) / SEL_W)), f = new Uint8Array(SEL_W * rows);
        for (let r = 0; r < nres; r++) if (st.pick[r] || r === st.sel) f[r] = 255;
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SEL_W, rows, 0, gl.RED, gl.UNSIGNED_BYTE, f);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST);
        for (const q of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, q, gl.CLAMP_TO_EDGE);
        st.selRev = key;
      }
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.id);
      gl.useProgram(pSelOut); const u = pSelOut.U;
      const px = tg.w / Math.max(mapCanvas.clientWidth || tg.w, 1);
      gl.uniform1i(u('ids'), 10); gl.uniform1i(u('selT'), 9); gl.uniform1i(u('selW'), SEL_W);
      gl.uniform1f(u('rad'), Math.min(4, Math.max(1.5, 2.4 * px))); gl.uniform3f(u('col'), ...st.selOutline);
      gl.viewport(0, 0, tg.w, tg.h); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.NONE]);            // (the line layer's colour; its depth code kept)
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disable(gl.BLEND); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      st.stats.selection_outline = (st.stats.selection_outline || 0) + 1;
    }
    // the model lighting's programs (a driver that refuses them: the occlusion before, nothing else changes)
    let pCapSh = null, pMeshSh = null, pMsl = null, pMeshShI = null;
    // (a software renderer: off - 64 depth maps a model change and 128 reads a pixel cost seconds there - unless
    // window.celerisModelLighting is 'on': the tests, on SwiftShader)
    const lightSw = !software || window.celerisModelLighting === 'on';
    if (lightSw && gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) >= 22) {     // (its textures on units 16 - 21)
      try { pCapSh = program(VS_CAP_SH, FS_CAP_SH); pMeshSh = program(VS_MESH_SH, FS_MESH_SH); pMsl = program(window.CelerisVolume.VS, FS_MSL); }
      catch (e) { console.warn('model lighting: not on this GPU', e); pCapSh = pMeshSh = pMsl = null; }

    }
    // a style a page sets: the mesh while this tab fell back to it after a lost context (volume.js surfaceAllowed)
    const allowed = v => window.CelerisVolume.surfaceAllowed ? window.CelerisVolume.surfaceAllowed(v) : v;
    let T = trace, n = T.n_atoms, res = T.res, X = T.xyz, R = T.residues || {}, nres = (R.key || []).length;
    // the cartoon's form (setCartoon: modelgeom.ribbon's shape) and secondary structure set by hand (per residue: 0 coil,
    // 1 helix, 2 strand; 255 the computed one)
    let cartoonShape = null, ssSet = null, kfList = null, kfStale = false;
    // the shown ribbon's sides (modelgeom.ribbon's sides): the next ribbon of the same residues keeps their signs (an edit,
    // atoms moved: the band does not turn over); null after a new trace
    let ribSides = null;
    // (a model's copies - T.instances - take their set's first copy's computed secondary structure: the copies' rounded
    // C-alphas would otherwise flip a borderline residue here and there; set by hand: each residue its own)
    const ssOf = () => {
      const s = G.secondary(T);
      for (const g of T.instances || []) for (const c of g.copies) if (c.dres) for (let k = 0; k < g.nres; k++) s[g.res0 + c.dres + k] = s[g.res0 + k];
      if (ssSet) for (let r = 0; r < s.length && r < ssSet.length; r++) if (ssSet[r] <= 2) s[r] = ssSet[r];
      return s;
    };
    let kinds = G.kinds(T), by = G.atomsByResidue(T), ss = ssOf();
    const lod = G.ribbonLod((T.ca || []).length, software);
    // ------------------------------------------------------------------ instances
    // T.instances (celeris/studio.py copies_trace: a model's copies as their set's first copy moved, R | t in voxels):
    // each set's cartoon is made once from its first copy (the template) and drawn per copy with its move
    // (drawElementsInstanced; the vertex's residue + the copy's offset gives its colour, shown flag and pick id - rcol, a
    // per-residue texture). A copy drawn otherwise than the template - a residue in sticks or with atoms on its cartoon
    // (tethers, bridges), a cut inside a chain, another secondary structure or cartoon shape - stays in the ordinary
    // ribbon (explicit), which holds every residue that no instance draws. The occlusion / shadow maps draw the instances
    // too; the path tracer takes them expanded (traceInput). Off for a motion's frames (setFrames) and edited atoms.
    // (window.celerisNoInstances: the tests' expanded drawing)
    let INST = null, SEG = null, segRes = null, instSet = null, instCopy = null, instUse = null, tmpl = null, pMeshI = null;
    let instBuilt = '', instReady = false, instXyz = 0, texRC = null, rcData = null, instRebuilding = false;
    const RC_W = 2048;
    function instFree() {
      if (tmpl) for (const t of tmpl) if (t) { gl.deleteVertexArray(t.vao); for (const b of [t.bP, t.bN, t.bR, t.bM, t.bI, t.bX]) gl.deleteBuffer(b); }
      tmpl = null;
    }
    // the trace's sets of copies (attach, setTrace): per residue its set and copy, every copy an instance at first
    function instInit() {
      instFree(); instBuilt = '';
      INST = T.instances && T.instances.length && !opts.noInstances && !window.celerisNoInstances ? T.instances : null;
      if (INST && !pMeshI) { try { pMeshI = program(VS_MESH_I, FS_MESH); } catch (e) { console.warn('instances: not on this GPU', e); pMeshI = false; } }
      if (INST && pMeshSh && !pMeshShI) { try { pMeshShI = program(VS_MESH_SH_I, FS_MESH_SH); } catch (e) { console.warn('instanced shadows: not on this GPU', e); pMeshShI = null; } }
      SEG = INST && pMeshI ? G.segments(T) : null;
      segRes = SEG ? SEG.map(sg => res[sg[0]]) : null;              // (a segment's first residue: segments never span copies)
      instSet = SEG ? new Int32Array(nres).fill(-1) : null; instCopy = SEG ? new Int32Array(nres).fill(-1) : null;
      if (SEG) INST.forEach((g, gi) => g.copies.forEach((c, ci) => { for (let k = 0; k < g.nres; k++) { instSet[g.res0 + c.dres + k] = gi; instCopy[g.res0 + c.dres + k] = ci; } }));
      instUse = SEG ? INST.map(g => g.copies.map(() => 1)) : null;   // per set and copy: 1 drawn as an instance
      tmpl = SEG ? INST.map(() => null) : null;
      instXyz = instReady ? st.moved || 0 : 0;
    }
    instInit();
    // (off: a motion's frames - setFrames with frames -, atoms moved by an edit since the trace came: st.moved)
    const instOff = () => !SEG || !!(kfList && kfList.length) || (instReady && (st.moved || 0) !== instXyz);
    const instKey = u => (u ? u.map(x => x.join('')).join('|') : '');
    // a set's template: its first copy's cartoon (vertices, normals, residues, the blended colours' neighbour and weight),
    // its own buffers and a vertex array with the copies' moves as instanced attributes
    function buildTemplate(gi, L) {
      const g = INST[gi], lo = g.res0, hi = g.res0 + g.nres;
      const Tt = Object.assign({}, T, {segments: SEG.filter((sg, i) => segRes[i] >= lo && segRes[i] < hi)});
      const r = G.ribbon(Tt, ss, L, cartoonShape);
      const md = new Float32Array(2 * r.nv), X_ = r.mix;
      if (X_ && X_.length) for (let k = 0; k + 2 < X_.length; k += 3) { const v = X_[k]; md[2 * v] = X_[k + 1] - r.res[v]; md[2 * v + 1] = X_[k + 2]; }
      let t = tmpl[gi];
      if (!t) {
        t = {vao: gl.createVertexArray(), bP: gl.createBuffer(), bN: gl.createBuffer(), bR: gl.createBuffer(), bM: gl.createBuffer(), bI: gl.createBuffer(), bX: gl.createBuffer()};
        gl.bindVertexArray(t.vao);
        for (const [loc, b, k] of [[0, t.bP, 3], [1, t.bN, 3], [3, t.bR, 1], [4, t.bM, 2]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, gl.FLOAT, false, 0, 0); }
        gl.bindBuffer(gl.ARRAY_BUFFER, t.bX);
        for (const [loc, k, off] of [[5, 4, 0], [6, 4, 16], [7, 4, 32], [8, 1, 48]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, gl.FLOAT, false, 52, off); gl.vertexAttribDivisor(loc, 1); }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.bI);
        gl.bindVertexArray(null);
        tmpl[gi] = t;
      }
      for (const [b, a] of [[t.bP, r.pos], [t.bN, r.nrm], [t.bR, r.res], [t.bM, md]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); }
      gl.bindVertexArray(t.vao); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, t.bI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, r.idx, gl.STATIC_DRAW); gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      t.rib = r; t.md = md; t.ni = r.ni;
      return t;
    }
    // the copies drawn as instances: each set's moves and residue offsets (13 floats a copy)
    function instanceBuffers() {
      for (let gi = 0; gi < INST.length; gi++) {
        const t = tmpl[gi]; if (!t) continue;
        const cs = INST[gi].copies.filter((c, ci) => instUse[gi][ci]), a = new Float32Array(13 * Math.max(1, cs.length));
        cs.forEach((c, k) => { a.set(c.m, 13 * k); a[13 * k + 12] = c.dres; });
        gl.bindBuffer(gl.ARRAY_BUFFER, t.bX); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        t.count = cs.length; t.copies = cs;
      }
    }
    // the ribbon: without instances the whole model's; with them every residue no instance draws (and the templates)
    function buildRib(L) {
      if (instOff()) { instBuilt = ''; if (tmpl) tmpl.forEach(t => { if (t) t.count = 0; }); return G.ribbon(T, ss, L, cartoonShape, ribSides); }
      const tk = JSON.stringify([L, instReady ? st.cartoonKey || '' : '']);
      for (let gi = 0; gi < INST.length; gi++) if (!tmpl[gi] || tmpl[gi].key !== tk) buildTemplate(gi, L).key = tk;
      instanceBuffers();
      instBuilt = instKey(instUse);
      const on = r => instSet[r] >= 0 && instUse[instSet[r]][instCopy[r]];
      return G.ribbon(Object.assign({}, T, {segments: SEG.filter((sg, i) => !on(segRes[i]))}), ss, L, cartoonShape, ribSides);
    }
    // which copies are drawn as instances now (shown: each residue on the ribbon or not, ribbonColours; F: ctxFlags)
    function instPlan(shown, F) {
      if (instOff()) return null;
      const of = cartoonShape && cartoonShape.of, bad = INST.map(g => g.copies.map(() => 0));
      INST.forEach((g, gi) => g.copies.forEach((c, ci) => {
        for (let k = 0; k < g.nres; k++) {
          const r0 = g.res0 + k, r = r0 + c.dres;
          if (ss[r] !== ss[r0] || (of && of[r] !== of[r0]) || F.stick[r] || (st.rep[r] && st.rep[r] < 4 && (st.cart ? st.cart[r] : 1))) { bad[gi][ci] = 1; return; }
        }
      }));
      for (let i = 0; i < SEG.length; i++) {          // (a cut inside a chain: caps and bridges the template has not)
        const r0 = segRes[i]; if (instSet[r0] < 0) continue;
        const v = shown[r0], sg = SEG[i];
        for (let k = 1; k < sg.length; k++) if (shown[res[sg[k]]] !== v) { bad[instSet[r0]][instCopy[r0]] = 1; break; }
      }
      return bad.map(b => b.map(x => (x ? 0 : 1)));
    }
    // each residue's colour and shown flag for the instances (rcol)
    function instColours(shown) {
      const rows = Math.max(1, Math.ceil(nres / RC_W));
      if (!rcData || rcData.length !== 4 * RC_W * rows) rcData = new Uint8Array(4 * RC_W * rows);
      for (let r = 0; r < nres; r++) { rcData[4 * r] = resCol[3 * r]; rcData[4 * r + 1] = resCol[3 * r + 1]; rcData[4 * r + 2] = resCol[3 * r + 2]; rcData[4 * r + 3] = shown[r] ? 255 : 0; }
      if (!texRC) {
        texRC = gl.createTexture(); gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, texRC);
        for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST);
        for (const q of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, q, gl.CLAMP_TO_EDGE);
      } else { gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, texRC); }
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, RC_W, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, rcData);
      gl.activeTexture(gl.TEXTURE0);
    }
    const instOn = () => !instOff() && instBuilt && !!rcData && !!texRC && tmpl && tmpl.some(t => t && t.count);
    // the instances' draw with program p (its camera / light uniforms set): every set's template once per copy
    function drawInstances(p) {
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, texRC);
      gl.uniform1i(p.U('rcol'), 6); gl.uniform1i(p.U('rcolW'), RC_W);
      for (const t of tmpl) if (t && t.count && t.ni) { gl.bindVertexArray(t.vao); gl.drawElementsInstanced(gl.TRIANGLES, t.ni, gl.UNSIGNED_INT, 0, t.count); }
      gl.bindVertexArray(null); gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0);
    }
    const t00 = performance.now();
    let rib = buildRib(lod); ribSides = rib.sides || null;
    let kf = null, kfMix = null, kfShown = null, kfMesh = -1;    // a motion's frames (setFrames / blendFrames)
    const buildMs = performance.now() - t00;
    const st = {vmarks: null, vshow: {cis: false, rama: false, allowed: false, rot: false}, scol: {on: false, radius: 4, key: '', sq: null}, scolOn: false, xyzRev: 0, mode: 'ribbon', colorBy: 'chain', look: 'bright', material: 'standard', width: 1, ligands: false, waters: false, surface: window.CelerisVolume.surfacePref ? window.CelerisVolume.surfacePref('model').mode : 'mesh', transparency: 0.7, fog: 1,
                depth_from_a: 3, depth_len_a: 16, front_a: 11,     // depth (a residue in focus): fade from this far behind the centre over this length, cut this far in front
                context: 'faint',      // the model around a residue in focus: off / faint / normal (modelgeom CONTEXT)
                naBases: 'slab',       // the nucleotides' style (modelgeom NA_STYLE's names; nucleotides(): per residue)
                ribShown: null, ribCapN: 0, ribPos: null,    // the residues on the ribbon, its caps at the cuts, the ribbon's positions as drawn
                clip: 'off', clip_depth_a: 0, clip_thick_a: 10, clip_front_a: null, clip_back_a: null, nbr_a: 6, sel: -1, focused: -1, hover: -1, hoverXY: [0, 0], dead: false, extra: [],
                zone: {on: false, radius_a: 3, scope: 'model', chain: '', around: -1, n: 1}, mapRadius: opts.coot ? 15 : 0, centreSphere: false, back: [], zoneKey: '', zoneHead: null, zoneOn: false, zlo: [0, 0, 0], zhi: [0, 0, 0], prevBox: null, zoneMs: 0,
                resMask: new Uint8Array(nres), lig: new Uint8Array(nres), stats: {}, built: '', colKey: '', fogR: 0,
                edit: new Uint8Array(nres), rep: new Uint8Array(nres), mapHidden: false, marks: [], tug: null, pick: new Uint8Array(nres), pickRev: 0, pickCol: [255, 92, 205],   // pick: the selection's tint
                cart: null, selectionMark: 'tint', selOutline: [0.1, 1.0, 0.18], selRev: -1,   // layered display (display()), the selection's mark
                clip_anchor: null,       // a slab that stays where it is in the model (box units), not on the centre    // model editing (modeledit.js): residues in sticks, pins, the tug's line
                lines: {n: 0, ok: false, coming: false, width: 1.25, cue: 0.85, coot: [0.38, 0.62, 1.0], ms: 0},   // coming: the page's are on their way (linesComing)
                auto: {ok: false, n: 0, src: null, iso: null, shp: '', cap: 0, made: 0, box: null}};   // Coot's mesh (modelmap.js gives the segments)
    instReady = true;
    // ------------------------------------------------------------------ buffers
    const vaoCap = gl.createVertexArray(), vaoCapAll = gl.createVertexArray(), vaoMesh = gl.createVertexArray();
    const bBoxV = gl.createBuffer(), bBoxI = gl.createBuffer();
    const bGeo = gl.createBuffer(), bCol = gl.createBuffer(), bGeoAll = gl.createBuffer(), bColAll = gl.createBuffer();
    const bPos = gl.createBuffer(), bNrm = gl.createBuffer(), bRes = gl.createBuffer(), bIdx = gl.createBuffer(), bRibCol = gl.createBuffer();
    const setCapVao = (vao, geo, col) => {
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, bBoxV); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bBoxI);
      gl.bindBuffer(gl.ARRAY_BUFFER, geo);
      for (const [loc, size, off] of [[1, 3, 0], [2, 3, 12], [3, 3, 24]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 36, off); gl.vertexAttribDivisor(loc, 1); }
      gl.bindBuffer(gl.ARRAY_BUFFER, col);
      for (const [loc, off] of [[4, 0], [5, 4]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 4, gl.UNSIGNED_BYTE, true, 8, off); gl.vertexAttribDivisor(loc, 1); }
      gl.bindVertexArray(null);
    };
    gl.bindBuffer(gl.ARRAY_BUFFER, bBoxV); gl.bufferData(gl.ARRAY_BUFFER, BOX_V, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bBoxI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, BOX_I, gl.STATIC_DRAW);
    setCapVao(vaoCap, bGeo, bCol); setCapVao(vaoCapAll, bGeoAll, bColAll);
    gl.bindVertexArray(vaoMesh);
    gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferData(gl.ARRAY_BUFFER, rib.pos, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferData(gl.ARRAY_BUFFER, rib.nrm, gl.STATIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bRibCol); gl.bufferData(gl.ARRAY_BUFFER, rib.nv * 4, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bRes); gl.bufferData(gl.ARRAY_BUFFER, rib.res, gl.STATIC_DRAW); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, rib.idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    // shapes of the page's own (setShapes: the Studio's SNFG symbols): a triangle soup in the trace's voxels with its
    // normals, colours (RGBA bytes) and residues, drawn by the ribbon's program and traced with the ribbon's triangles
    const vaoShape = gl.createVertexArray(), bShP = gl.createBuffer(), bShN = gl.createBuffer(), bShC = gl.createBuffer(), bShR = gl.createBuffer();
    let shapes = {n: 0, pos: null, nrm: null, col: null, res: null};
    gl.bindVertexArray(vaoShape);
    for (const [loc, b, k, type, norm] of [[0, bShP, 3, gl.FLOAT, false], [1, bShN, 3, gl.FLOAT, false], [2, bShC, 4, gl.UNSIGNED_BYTE, true], [3, bShR, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 16, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, type, norm, 0, 0);
    }
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
    // the nucleotides' shapes (modelgeom nucleicGeometry: slabs, filled rings - a mesh drawn as the ribbon; tubes, rungs and
    // stubs - capsules of their own colours, drawn as the extra traces): made again when the atoms, the styles or the
    // cartoon change; shown residues and colours by their alpha / per draw (buildNuc)
    const vaoNuc = gl.createVertexArray(), bNuP = gl.createBuffer(), bNuN = gl.createBuffer(), bNuC = gl.createBuffer(), bNuR = gl.createBuffer(), bNuI = gl.createBuffer();
    gl.bindVertexArray(vaoNuc);
    for (const [loc, b, k, type, nm] of [[0, bNuP, 3, gl.FLOAT, false], [1, bNuN, 3, gl.FLOAT, false], [2, bNuC, 4, gl.UNSIGNED_BYTE, true], [3, bNuR, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 16, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, type, nm, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bNuI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, 12, gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    // the ribbon's caps where a residue in sticks cuts it (modelgeom ribbonCaps: made per focus, a few triangles)
    const vaoRibCap = gl.createVertexArray(), bRibCap = gl.createBuffer();
    gl.bindVertexArray(vaoRibCap);
    for (const [loc, b, size, ty, nm] of [[0, bPos, 3, gl.FLOAT, false], [1, bNrm, 3, gl.FLOAT, false], [2, bRibCol, 4, gl.UNSIGNED_BYTE, true], [3, bRes, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, ty, nm, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bRibCap); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, 12, gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    st.ribPos = rib.pos; st.ribNrm = rib.nrm; st.geoRev = 0; st.shapeRev = 0;
    // two revisions of what is drawn: geoRev - anything (shapes, colours, what is shown: the ray tracer's input), shapeRev -
    // the shapes alone (what casts the occlusion and the key light's shadow: positions, radii, what is shown). A rebuild
    // that gives the same arrays back (a change of the lights or the look restyles the scene: rebuildCaps, ribbonColours,
    // buildNuc again) moves neither, so the occlusion maps and the tracer's BVH are not made again for nothing; new
    // colours alone move geoRev (the tracer recolours its primitives: ensureBvh), not shapeRev (the occlusion stays)
    const shapeChanged = () => { st.shapeRev++; st.geoRev++; };
    const sameArr = G.sameArray;
    // a residue's point on the ribbon's centre line (voxels; null off the ribbon) - a tether's end: the cartoon's
    // anchor (rib.anchor, 9 per residue: point, tangent, side - studio-cartoon's ribbonAnchor) where the ribbon has
    // one, else its centre (rib.centre, 3 per residue)
    const pointOn = (R, r) => {
      if (G.ribbonAnchor && R.anchor) { const a = G.ribbonAnchor(R, r); return a && a.p && Number.isFinite(a.p[0]) ? a.p : null; }
      const A = R.anchor, C = R.centre;
      if (A && A.length >= 9 * (r + 1)) return Number.isFinite(A[9 * r]) ? [A[9 * r], A[9 * r + 1], A[9 * r + 2]] : null;
      return C && C.length >= 3 * (r + 1) && Number.isFinite(C[3 * r]) ? [C[3 * r], C[3 * r + 1], C[3 * r + 2]] : null;
    };
    // (between two frames of a motion - blendFrames mixing their ribbons - the point mixed as the ribbon is: on the last
    // made ribbon alone a tether's end stayed at that frame while its side chain moved on, by the whole motion)
    let ribMix = null;
    const ribPoint = r => {
      if (!ribMix) return pointOn(rib, r);
      const a = pointOn(ribMix.a, r), b = pointOn(ribMix.b, r), t = ribMix.t;
      return a && b ? [0, 1, 2].map(j => (1 - t) * a[j] + t * b[j]) : a || b;
    };
    let caps = {n: 0}, capsAll = null, extraCaps = {n: 0};
    const vaoEx = gl.createVertexArray(), bGeoEx = gl.createBuffer(), bColEx = gl.createBuffer(); setCapVao(vaoEx, bGeoEx, bColEx);
    const vaoNuCap = gl.createVertexArray(), bGeoNu = gl.createBuffer(), bColNu = gl.createBuffer(); setCapVao(vaoNuCap, bGeoNu, bColNu);
    // other structures (setOthers: the Structures panel, web/modelstructs.js + structpanel.js): a triangle soup (their ribbons;
    // as setShapes') and capsules (their sticks / C-alpha traces; radius in A) of their own, residue ids -1 (never picked),
    // drawn in every style of the page's own model, in its light and shadow, traced with it; not in the section view
    const vaoOt = gl.createVertexArray(), bOtP = gl.createBuffer(), bOtN = gl.createBuffer(), bOtC = gl.createBuffer(), bOtR = gl.createBuffer();
    gl.bindVertexArray(vaoOt);
    for (const [loc, b, k, type, nm] of [[0, bOtP, 3, gl.FLOAT, false], [1, bOtN, 3, gl.FLOAT, false], [2, bOtC, 4, gl.UNSIGNED_BYTE, true], [3, bOtR, 1, gl.FLOAT, false]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 16, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, k, type, nm, 0, 0);
    }
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
    const vaoOtCap = gl.createVertexArray(), bGeoOt = gl.createBuffer(), bColOt = gl.createBuffer(); setCapVao(vaoOtCap, bGeoOt, bColOt);
    let others = {n: 0, pos: null, nrm: null, col: null}, otherCaps = {n: 0, geo: null, col: null};
    let nuc = null, nucKey = '', nucCaps = {n: 0, geo: null, col: null}, nucT = null;
    // Coot's mesh: one quad per segment (instanced): corner (t along, side)
    const vaoLine = gl.createVertexArray(), bLineQ = gl.createBuffer(), bLineS = gl.createBuffer();
    const vaoAuto = gl.createVertexArray(), bAutoS = gl.createBuffer();     // (the shown map's own lines: autoLines)
    gl.bindVertexArray(vaoLine);
    gl.bindBuffer(gl.ARRAY_BUFFER, bLineQ); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 0, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bLineS); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.DYNAMIC_DRAW);
    for (const [loc, off] of [[1, 0], [2, 12]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, off); gl.vertexAttribDivisor(loc, 1); }
    gl.bindVertexArray(vaoAuto);
    gl.bindBuffer(gl.ARRAY_BUFFER, bLineQ); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bAutoS); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW);
    for (const [loc, off] of [[1, 0], [2, 12]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, off); gl.vertexAttribDivisor(loc, 1); }
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
    // more meshes over the view (modelmap.js: a second map, the difference map's + / - levels): each its own segments and
    // colour, drawn in the main mesh's pass (the map radius' sphere, occluded by the model)
    const meshLayers = new Map();                      // id -> {vao, buf, n, col}
    const layerOf = id => {
      let L = meshLayers.get(id); if (L) return L;
      L = {vao: gl.createVertexArray(), buf: gl.createBuffer(), n: 0, col: [1, 1, 1], traced: true};
      gl.bindVertexArray(L.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, bLineQ); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, L.buf); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.DYNAMIC_DRAW);
      for (const [loc, off] of [[1, 0], [2, 12]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, off); gl.vertexAttribDivisor(loc, 1); }
      gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      meshLayers.set(id, L); return L;
    };
    const layersN = () => { let k = 0; for (const L of meshLayers.values()) k += L.n; return k; };
    // the picture shown is the path tracer's (a layer whose map it traces as a surface is not drawn over it)
    const tracedNow = () => { const R = viewer.raytrace; return !!(R && R.active); };

    // ------------------------------------------------------------------ colours
    let resCol = null;
    const elemCol = {};
    const elemRGB = e => { const k = String(e).toUpperCase(); return elemCol[k] || (elemCol[k] = G.hex(G.ELEM[k] || '#d080d0')); };
    function colours() {
      const own = st.colorBy === 'custom' && st.custom && st.custom.length === 3 * nres;      // customColors (interfaces.js)
      const key = (own ? `custom:${st.customRev}` : st.colorBy) + `|${st.pickRev}`;
      if (st.colKey !== key) {
        resCol = own ? st.custom : G.residueColors(T, st.colorBy, null, G.rangeOf(R, st.colorBy)); st.colKey = key;
        // the selection: its residues mostly the selection's colour - not by chain / element (otherwise the chosen
        // range turned pink, no longer its chain's colour): there it keeps its colours and is drawn with the rim instead
        if (st.selectionMark !== 'outline' && st.pick.some(v => v) && !['chain', 'element'].includes(st.colorBy)) {
          resCol = Uint8Array.from(resCol); const c = st.pickCol;
          for (let r = 0; r < nres; r++) if (st.pick[r]) for (let k = 0; k < 3; k++) resCol[3 * r + k] = Math.round(0.25 * resCol[3 * r + k] + 0.75 * c[k]);
        }
      }
    }
    // the model around a residue in focus: the residues in sticks (the zone around the chosen residue, the ones being edited),
    // per atom 1 = context (drawn greyed, thinner, by the strength chosen: modelgeom CONTEXT)
    function ctxFlags() {
      const c = G.contextOf(st.context), on = st.sel >= 0, stick = new Uint8Array(nres), cx = new Uint8Array(n);
      for (let r = 0; r < nres; r++) stick[r] = (on && st.resMask[r]) || st.edit[r] || (!st.cart && st.rep[r] && st.rep[r] < 4) ? 1 : 0;   // (layered: atoms never cut the cartoon)
      if (on) for (let i = 0; i < n; i++) cx[i] = stick[res[i]] ? 0 : 1;
      return {c, on, stick, cx, hide: on && !c.show};
    }
    // each end: its atom's element, carbons the residue's colour; alpha 255, 128 the chosen residue (its rim), 64 the context.
    // part 4 (a bridge's ribbon half, modelgeom bridges): the ribbon's residue colour at both ends
    function fillCapColours(list, F) {
      const out = new Uint8Array(8 * list.n), elementMode = st.colorBy === 'element', P = list.part, g = list.geo;
      // (atoms 'residue', set: every atom of a residue of more than one atom in its residue's colour - an illustration's
      // sticks in their chain's colour; ions keep their element's)
      const own = st.atoms === 'residue' && !elementMode;
      const AC = st.atomCol && st.atomCol.length === 4 * n ? st.atomCol : null;   // (atomColors: the page's own per atom)
      const colOf = a => {
        if (AC && AC[4 * a + 3]) return [AC[4 * a], AC[4 * a + 1], AC[4 * a + 2]];
        const e = String(T.element[a]).toUpperCase(), r = res[a];
        if (own && by.start[r + 1] - by.start[r] > 1) return [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]];
        if (e === 'C') return look().carbon && st.colorBy === 'chain' ? look().carbon : elementMode ? elemRGB('C') : [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]];
        return elemRGB(e);
      };
      const rimPick = ['chain', 'element'].includes(st.colorBy);      // (a selection by chain / element: the rim, not a tint)
      const mark = st.selectionMark !== 'outline';     // (outline: the selection keeps its colours, marked around it)
      const flag = a => mark && (res[a] === st.sel || (rimPick && st.pick[res[a]])) ? 128 : F && F.cx[a] ? 64 : 255;
      const put = (o, c, f) => { out[o] = c[0]; out[o + 1] = c[1]; out[o + 2] = c[2]; out[o + 3] = f; };
      for (let k = 0; k < list.n; k++) {
        const pk = P ? P[k] : 0, a = list.a0[k], b = list.a1[k];
        if (pk === 4) {
          const r = g[9 * k + 7], c = [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]], f = F && F.on ? 64 : 255;
          put(8 * k, c, f); put(8 * k + 4, c, f); continue;
        }
        const e0 = pk === 2 ? b : a, e1 = pk === 1 || pk === 3 ? a : b;
        put(8 * k, colOf(e0), flag(e0)); put(8 * k + 4, colOf(e1), flag(e1));
      }
      return out;
    }
    // capsules' ends from the atoms as they are (and the ribbon as drawn: a bridge's end, parts 3 / 4)
    function capGeo(c) {
      const g = c.geo, a0 = c.a0, a1 = c.a1, P = c.part, RP = st.ribPos;
      for (let k = 0; k < c.n; k++) {
        const o = 9 * k, pk = P ? P[k] : 0, p = 3 * a0[k];
        if (pk === 5) {                              // (a tether: the C-alpha to its residue's point on the ribbon)
          const e = ribPoint(res[a0[k]]);
          for (let j = 0; j < 3; j++) { g[o + j] = X[p + j]; g[o + 3 + j] = e ? e[j] : X[p + j]; }
          continue;
        }
        const q = 3 * a1[k], B = pk >= 3 ? RP : X;
        for (let j = 0; j < 3; j++) {
          const xa = X[p + j], xb = B[q + j], m = 0.5 * (xa + xb);
          g[o + j] = pk === 2 || pk === 4 ? m : xa; g[o + 3 + j] = pk === 1 || pk === 3 ? m : xb;
        }
      }
    }
    function joinCaps(list) {
      const N = list.reduce((s_, c) => s_ + c.n, 0), out = {n: N, geo: new Float32Array(9 * N), a0: new Int32Array(N), a1: new Int32Array(N), part: new Int8Array(N)};
      let k = 0;
      for (const c of list) { out.geo.set(c.geo.subarray(0, 9 * c.n), 9 * k); out.a0.set(c.a0, k); out.a1.set(c.a1, k); if (c.part) out.part.set(c.part, k); k += c.n; }
      return out;
    }
    let ribColsFor = null, ribAll = -1, ribResCol = null;   // (the last ribbonColours' ribbon, its all-shown flag and colours)
    function ribbonColours() {
      const out = new Uint8Array(rib.nv * 4), F = ctxFlags(), shown = new Uint8Array(nres);
      const greyCtx = F.on && F.c.sticks;           // (context grey sticks: no ribbon at all while a residue is in focus)
      for (let r = 0; r < nres; r++) shown[r] = st.mode === 'ribbon' && !F.stick[r] && !F.hide && !greyCtx && (st.cart ? st.cart[r] : st.rep[r] !== 4) ? 1 : 0;   // the residues in sticks are off the ribbon (layered: its own cartoon flag)
      if (SEG && !kfList) {                         // (instances: the copies drawn so now, else the ribbon made again for them)
        const plan = instPlan(shown, F);
        if (instKey(plan) !== instBuilt && !instRebuilding) {
          if (plan) instUse = plan;
          instRebuilding = true; try { rebuildRibbon(); } finally { instRebuilding = false; }
          return;
        }
        if (instBuilt) instColours(shown);
      }
      const rr = rib.res;
      for (let v = 0; v < rib.nv; v++) {
        const r = rr[v];
        out[4 * v] = resCol[3 * r]; out[4 * v + 1] = resCol[3 * r + 1]; out[4 * v + 2] = resCol[3 * r + 2];
        out[4 * v + 3] = (st.mode !== 'ribbon' && !greyCtx) || shown[r] ? 255 : 0;
      }
      // (the modern cartoon's blended colours, modelgeom ribbon mix: a vertex's colour that far toward a neighbour's)
      const X = rib.mix;
      if (X && X.length) for (let k = 0; k + 2 < X.length; k += 3) {
        const v = X[k], r2 = X[k + 1], w = X[k + 2];
        for (let c = 0; c < 3; c++) out[4 * v + c] = Math.round(out[4 * v + c] + (resCol[3 * r2 + c] - out[4 * v + c]) * w);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, bRibCol); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      const capIdx = st.mode === 'ribbon' ? G.ribbonCaps(rib, shown) : new Uint32Array(0);
      gl.bindVertexArray(vaoRibCap); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bRibCap);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, capIdx.length ? capIdx : new Uint32Array(3), gl.DYNAMIC_DRAW);
      gl.bindVertexArray(null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      // (the ribbon's alpha - what the occlusion's ribbon pass draws - follows from the ribbon, shown and the all-shown
      // flag; its colours and the instances' from resCol)
      const all = (st.mode !== 'ribbon' && !greyCtx) ? 1 : 0;
      const shapeSame = ribColsFor === rib && ribAll === all && sameArr(st.ribShown, shown);
      const colSame = shapeSame && sameArr(st.ribCol, out) && sameArr(ribResCol, resCol);
      ribColsFor = rib; ribAll = all; ribResCol = colSame ? ribResCol : Uint8Array.from(resCol);
      st.ribCapN = capIdx.length; st.ribShown = shown; st.ribCol = out; st.ribCapIdx = capIdx;
      if (!shapeSame) shapeChanged(); else if (!colSame) st.geoRev++;
    }
    // what is drawn as capsules for the present state
    function atomMask(F) {
      const m = new Uint8Array(n), NR = st.mode === 'ribbon' ? naRung() : null;
      // layered (display()): the residues whose atoms are shown on a drawn cartoon leave their backbone to it
      let BL = null;
      if (st.cart && st.ribShown) {
        const show = new Uint8Array(nres); for (let r = 0; r < nres; r++) show[r] = st.rep[r] && st.rep[r] < 4 && !st.edit[r] ? 1 : 0;
        BL = G.backboneLeft(T, kinds, show, st.ribShown, by, st.keepBB);
      }
      st.bbLeft = BL;
      for (let i = 0; i < n; i++) {
        const r = res[i], k = kinds[r];
        if (F.hide && F.cx[i]) continue;              // context off: the focus alone
        if (st.rep[r] === 4 && !st.edit[r]) continue;   // (reps: hidden; layered: the atoms alone)
        if (st.rep[r]) { m[i] = BL && BL.hide[i] ? 0 : 1; continue; }
        if (k === G.WATER) { m[i] = st.waters ? 1 : 0; continue; }
        if (F.stick[r]) { m[i] = 1; continue; }
        if (k === G.ION || k === G.LIGAND || k === G.SUGAR) { m[i] = st.ligands || st.lig[r] ? 1 : 0; continue; }   // (st.lig: gone to - reveal())
        if (st.mode === 'sticks' || (F.on && F.c.sticks)) m[i] = 1;    // (context grey sticks: every residue's atoms)
        else if (st.mode === 'ribbon' && k === G.NUCLEIC) {
          // the bases on the tube: none of a nucleotide's atoms in a shape's style (slab, ladder ...: buildNuc draws it);
          // else its sugar and base (sticks, fill), or the rung where one was made (the old Illustrative rungs)
          const c = naCode(r), NT = NR ? naInfo() : null, q = NT ? NT.of[r] : -1;
          if (q >= 0 && NT.ok[q] && NA_ATOMLESS.has(c)) continue;
          m[i] = NR && (NR.bb[i] || (c === G.NA_STYLE.rungs && NR.rung[r])) ? 0 : 1;
        }
      }
      return m;
    }
    // a nucleotide's style (modelgeom NA_STYLE): the page's per residue (nucleotides(): Studio's spec), else the view's
    // (naBases: slab by default - sticks in earlier versions; Studio scenes saved then keep theirs)
    const NA_ATOMLESS = new Set([G.NA_STYLE.slab, G.NA_STYLE.rings, G.NA_STYLE.ladder, G.NA_STYLE.stubs, G.NA_STYLE.off]);
    const naCode = r => (st.naStyle && st.naStyle[r]) || G.NA_STYLE[st.naBases] || G.NA_STYLE.sticks;
    const naInfo = () => (kinds.some(k => k === G.NUCLEIC) ? G.nucleotides(T, kinds) : null);
    // a nucleotide on the tube (atom names known: Studio, the editor): its sugar and base as sticks, the phosphate and
    // the backbone the tube already draws left out, and one rung from the tube's point (the P) to the sugar's C4' - the
    // tube and its bases read as a ladder; before (and without names) every atom of the backbone was drawn beside the
    // tube, a thicket of thin sticks with an outline each
    const NA_BB = new Set(['P', 'OP1', 'OP2', 'OP3', 'O1P', 'O2P', 'O3P', "O5'", "C5'", "O3'"]);
    // a page's stick thickness (stickScale: 0 .. 4, 1 the default; 0 no sticks)
    const stickK = () => (Number.isFinite(st.stickScale) ? Math.max(0, Math.min(4, st.stickScale)) : 1);
    let naKey = null, naVal = null;
    const naRung = () => {                         // (made again for a new trace, or once its names arrive)
      const key = G.atomNames(T) || T;
      if (key !== naKey) { naKey = key; naVal = naRungOf(); }
      return naVal;
    };
    function naRungOf() {
      const names = G.atomNames(T);
      if (!names || !kinds.some(k => k === G.NUCLEIC)) return null;
      // (a purine by its atoms, not its name - modified ones too: N9 with N7 or C8; its rung to N1, the pairing face;
      // a pyrimidine's to N3. Each residue's atoms read once)
      const bb = new Uint8Array(n), pairs = [], P = new Map(), C4 = new Map(), N1 = new Map(), N3 = new Map(), ladder = [];
      const nres0 = ((T.residues || {}).key || []).length, flags = new Uint8Array(nres0), rung = new Uint8Array(nres0);   // flags: 1 N9, 2 N7 / C8
      for (let i = 0; i < n; i++) {
        const r = res[i];
        if (kinds[r] !== G.NUCLEIC) continue;
        const nm = String(names[i]).trim().replace(/\*/g, "'").toUpperCase();
        if (NA_BB.has(nm)) bb[i] = 1;
        if (nm === 'P') P.set(r, i); else if (nm === "C4'") C4.set(r, i);
        else if (nm === 'N1') N1.set(r, i); else if (nm === 'N3') N3.set(r, i);
        else if (nm === 'N9') flags[r] |= 1; else if (nm === 'N7' || nm === 'C8') flags[r] |= 2;
      }
      for (const [r, p] of P) if (C4.has(r)) pairs.push(p, C4.get(r));
      const tips = new Set([...N1.keys(), ...N3.keys()]);
      for (const r of tips) {
        const b = flags[r] === 3 ? N1.get(r) : N3.get(r), a = P.has(r) ? P.get(r) : C4.get(r);
        if (a != null && b != null) { ladder.push(a, b); rung[r] = 1; }
      }
      return pairs.length || ladder.length ? {bb, pairs, ladder, rung} : null;
    }
    // the capsules for the present state. With a residue in focus the residues around it are sticks at full colour and the
    // rest is context in the mode's own representation (sticks, ribbon, C-alpha trace), greyed / thinner by the strength
    // (CONTEXT); a bond from the focus to the context is two halves, each in its own atom's style; the ribbon runs into the
    // zone's sticks by a bridge (modelgeom bridges) to its cap; nothing is drawn twice (the trace leaves out the pairs
    // inside the zone, whose own backbone joins them)
    function rebuildCaps() {
      const prev = caps;                            // (the capsules before: the same ones again move no revision)
      colours();
      ribbonColours();                              // (first: the layered display's atoms follow the cartoon as drawn)
      const F = ctxFlags(), m = atomMask(F), sR = 0.17 * stickK(), k = F.on ? F.c.scale : 1;
      const side = {side: F.cx, sideR: [sR, sR * k], soloK: [1, k]};
      if (st.mode === 'trace') {                    // the C-alpha / P trace as thin sticks
        const pairs = [], stk = F.stick;
        for (const seg of G.segments(T)) for (let j = 1; j < seg.length; j++) {
          const a = seg[j - 1], b = seg[j], sa = stk[res[a]], sb = stk[res[b]];
          if (sa && sb) continue;                   // both in sticks: their own backbone joins them
          if (F.hide) continue;                     // context off
          pairs.push(a, b);
        }
        const a = G.sticks(T, m, kinds, side);
        const tr = new Uint8Array(n), lone = new Uint8Array(n), tside = new Uint8Array(n);
        for (const i of T.ca || []) { tr[i] = 1; lone[i] = stk[res[i]] || F.hide ? 0 : 1; tside[i] = stk[res[i]] ? 0 : 1; }
        const parts = [a];
        if (pairs.length || lone.some(v => v)) parts.push(G.sticks(T, tr, kinds, {bonds: pairs.length ? pairs : [-1, -1], stickR: 0.35, soloR: 0.35, side: tside, sideR: [sR, 0.35 * k], soloK: [1, k], lone}));
        caps = parts.length > 1 ? joinCaps(parts) : a; caps.tracePairs = pairs.length / 2;
      } else if (st.mode === 'off') caps = {n: 0, geo: new Float32Array(0), a0: new Int32Array(0), a1: new Int32Array(0), part: new Int8Array(0)};
      else {
        caps = G.sticks(T, m, kinds, side);
        const NR = st.mode === 'ribbon' ? naRung() : null;
        if (NR) {                                    // the rungs: the tube's P to the drawn sugar's C4' (naRung)
          const pr = [], mk = new Uint8Array(n);
          for (let j = 0; j + 1 < NR.pairs.length; j += 2) {
            const p = NR.pairs[j], c = NR.pairs[j + 1];
            if (m[c] && !m[p] && st.ribShown && st.ribShown[res[p]]) { pr.push(p, c); mk[p] = mk[c] = 1; }
          }
          if (pr.length) caps = joinCaps([caps, G.sticks(T, mk, kinds, Object.assign({bonds: pr, lone: new Uint8Array(n)}, side))]);
          // style rungs (the earlier Illustrative preset's): one rung per nucleotide, the tube's P to the base's inner N (N1 of a purine, N3
          // of a pyrimidine), thicker than a stick - the bases read as a ladder, not a thicket of rings
          if (NR.ladder.length && (st.naStyle || st.naBases === 'rungs')) {
            const lr = [], lk = new Uint8Array(n);
            for (let j = 0; j + 1 < NR.ladder.length; j += 2) {
              const p = NR.ladder[j], b = NR.ladder[j + 1];
              if (naCode(res[p]) !== G.NA_STYLE.rungs || st.rep[res[p]] || (st.ribShown && !st.ribShown[res[p]])) continue;
              lr.push(p, b); lk[p] = lk[b] = 1;
            }
            const rr = 0.42 * stickK();
            if (lr.length) caps = joinCaps([caps, G.sticks(T, lk, kinds, Object.assign({}, side, {bonds: lr, lone: new Uint8Array(n), stickR: rr, sideR: [rr, rr * k]}))]);
            st.stats.ladder_rungs = lr.length / 2;
            let kept = 0; for (let r = 0; r < nres; r++) if (kinds[r] === G.NUCLEIC && naCode(r) === G.NA_STYLE.rungs && !NR.rung[r] && !st.rep[r]) kept++;
            st.stats.ladder_kept = kept;                 // (nucleotides without a rung: in their sticks)
          }
        }
        // layered: each side chain left on the cartoon tethered to its residue's point on the ribbon (a stick from the
        // centre line to the C-alpha, where smoothing moved the ribbon off it: strands, tube helices)
        const BL = st.bbLeft;
        if (BL && BL.tethers.length) {
          const tt = [], ap = T.apix || 1;
          for (let j = 0; j + 1 < BL.tethers.length; j += 2) {
            const a = BL.tethers[j], r = BL.tethers[j + 1];
            const e = m[a] ? ribPoint(r) : null;
            if (!e) continue;
            const d = Math.hypot(X[3 * a] - e[0], X[3 * a + 1] - e[1], X[3 * a + 2] - e[2]) * ap;
            if (d > 0.05) tt.push(a);
          }
          if (tt.length) {
            const tq = {n: tt.length, geo: new Float32Array(9 * tt.length), a0: Int32Array.from(tt), a1: Int32Array.from(tt), part: new Int8Array(tt.length).fill(5)};
            tt.forEach((a, j) => { tq.geo[9 * j + 6] = F.cx[a] ? sR * k : sR; tq.geo[9 * j + 7] = tq.geo[9 * j + 8] = res[a]; });
            capGeo(tq); caps = joinCaps([caps, tq]);
          }
          st.stats.tethers = tt.length;
        } else st.stats.tethers = 0;
        if (st.mode === 'ribbon' && st.ribShown) {   // the ribbon into the zone's sticks: half a stick each side of the cap's centre
          // (layered: the residues whose cartoon is hidden and atoms shown - their full backbone - join it too)
          let SB = F.stick;
          if (st.cart) { SB = Uint8Array.from(F.stick); for (let r = 0; r < nres; r++) if (!st.ribShown[r] && st.rep[r] && st.rep[r] < 4) SB[r] = 1; }
          const B = G.bridges(T, rib, st.ribShown, SB);
          if (B.length) {
            const nb = B.length / 3, br = {n: 2 * nb, geo: new Float32Array(18 * nb), a0: new Int32Array(2 * nb), a1: new Int32Array(2 * nb), part: new Int8Array(2 * nb)};
            for (let j = 0; j < nb; j++) {
              const at = B[3 * j], v = B[3 * j + 1], rr = B[3 * j + 2];
              for (let h = 0; h < 2; h++) {
                const q = 2 * j + h; br.a0[q] = at; br.a1[q] = v; br.part[q] = 3 + h;
                br.geo[9 * q + 6] = h ? sR * k : sR; br.geo[9 * q + 7] = br.geo[9 * q + 8] = h ? rr : res[at];
              }
            }
            capGeo(br); caps = joinCaps([caps, br]); caps.bridges = nb;
          }
        }
      }
      if (st.mode !== 'off' && st.mode !== 'trace') caps = repCaps(caps, m);
      if (st.sel >= 0 && st.selectionMark !== 'outline') for (let j = 0; j < caps.n; j++) if (res[caps.a0[j]] === st.sel && caps.part[j] !== 4) caps.geo[9 * j + 6] *= 1.35;
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeo); gl.bufferData(gl.ARRAY_BUFFER, caps.geo, gl.DYNAMIC_DRAW);
      caps.col = fillCapColours(caps, F);
      const capShape = prev && prev.n === caps.n && sameArr(prev.geo, caps.geo);
      if (!capShape) shapeChanged(); else if (!sameArr(prev.col, caps.col)) st.geoRev++;
      gl.bindBuffer(gl.ARRAY_BUFFER, bCol); gl.bufferData(gl.ARRAY_BUFFER, caps.col, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      buildNuc(F);
      if (capsAll) buildAll();
      st.stats.capsules = caps.n; st.stats.bridges = caps.bridges || 0; st.stats.ribbon_caps = st.ribCapN / 3; st.stats.trace_pairs = caps.tracePairs || 0;
    }
    // reps 2 / 3 (ball-and-stick, spheres): a ball on every atom drawn (0.25 x / 1 x its van der Waals radius); spheres
    // keep no bonds of their own
    const VDW_R = {H: 1.1, C: 1.7, N: 1.55, O: 1.52, S: 1.8, P: 1.8, SE: 1.9, F: 1.47, CL: 1.75, BR: 1.85, I: 1.98, MG: 1.73, ZN: 1.39, FE: 1.94, CA: 2.31, NA: 2.27, K: 2.75, MN: 1.97};
    function repCaps(c, m) {
      let any = false;
      for (let r = 0; r < nres && !any; r++) any = st.rep[r] === 2 || st.rep[r] === 3;
      if (!any) return c;
      const keep = [];
      for (let j = 0; j < c.n; j++) {
        const pk = c.part[j];
        if (pk < 3 && (st.rep[res[c.a0[j]]] === 3 || st.rep[res[c.a1[j]]] === 3)) continue;
        if (pk < 3 && c.a0[j] === c.a1[j] && st.rep[res[c.a0[j]]] === 2) continue;      // (its ball below)
        keep.push(j);
      }
      const balls = [];
      for (let i = 0; i < n; i++) { const q = st.rep[res[i]]; if ((q === 2 || q === 3) && m[i]) balls.push(i); }
      const N = keep.length + balls.length, out = {n: N, geo: new Float32Array(9 * N), a0: new Int32Array(N), a1: new Int32Array(N), part: new Int8Array(N), bridges: c.bridges, tracePairs: c.tracePairs};
      keep.forEach((j, k) => { out.geo.set(c.geo.subarray(9 * j, 9 * j + 9), 9 * k); out.a0[k] = c.a0[j]; out.a1[k] = c.a1[j]; out.part[k] = c.part[j]; });
      balls.forEach((i, b) => {
        const k = keep.length + b, o = 9 * k, v = VDW_R[String(T.element[i]).toUpperCase()] || 1.7;
        for (let a = 0; a < 3; a++) out.geo[o + a] = out.geo[o + 3 + a] = X[3 * i + a];
        out.geo[o + 6] = (st.rep[res[i]] === 3 ? v : 0.25 * v) * (st.radScale ? st.radScale[res[i]] : 1); out.geo[o + 7] = out.geo[o + 8] = res[i];
        out.a0[k] = out.a1[k] = i;
      });
      return out;
    }
    // the section's atoms: every one but waters (unless asked), whatever the mode; culled to the slab in the vertex shader
    function buildAll() {
      colours();
      const m = new Uint8Array(n), F = ctxFlags(), k_ = F.on ? F.c.scale : 1;
      for (let i = 0; i < n; i++) { const k = kinds[res[i]]; m[i] = F.hide && F.cx[i] ? 0 : k === G.WATER ? (st.waters ? 1 : 0) : (k === G.PROTEIN || k === G.NUCLEIC || st.ligands || st.lig[res[i]] || st.resMask[res[i]] || st.edit[res[i]]) ? 1 : 0; }
      const side = {side: F.cx, sideR: [0.17, 0.17 * k_], soloK: [1, k_]};
      capsAll = T.bonds && T.bonds.length ? G.sticks(T, m, kinds, side) : G.sticks(T, m, kinds, Object.assign(side, {bonds: [-1, -1], soloR: 0.45}));   // no bonds over 120k atoms: atoms as spheres
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeoAll); gl.bufferData(gl.ARRAY_BUFFER, capsAll.geo, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bColAll); gl.bufferData(gl.ARRAY_BUFFER, fillCapColours(capsAll, F), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
    function rebuildExtra() {
      const list = st.extra || [], geo = [], col = [];
      for (const e of list) {
        const P = e.xyz || [], c = G.hex(e.color || '#ffffff');
        let last = null;
        for (let k = 0; k + 2 < P.length; k += 3) {
          if (P[k] == null) { last = null; continue; }
          if (last) { geo.push(last[0], last[1], last[2], P[k], P[k + 1], P[k + 2], 0.6, -1, -1); col.push(c[0], c[1], c[2], 255, c[0], c[1], c[2], 255); }
          last = [P[k], P[k + 1], P[k + 2]];
        }
      }
      const prev = extraCaps;
      extraCaps = {n: geo.length / 9, geo: new Float32Array(geo), col: new Uint8Array(col)};
      if (!sameArr(prev && prev.geo, extraCaps.geo)) shapeChanged(); else if (!sameArr(prev.col, extraCaps.col)) st.geoRev++;
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeoEx); gl.bufferData(gl.ARRAY_BUFFER, extraCaps.geo, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bColEx); gl.bufferData(gl.ARRAY_BUFFER, extraCaps.col, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
    // the nucleotides' shapes (modelgeom nucleicGeometry) for the present state: the mesh and capsules made again when the
    // atoms, the styles, the cartoon's tube or the trace change (a 70S ribosome's 4,600 nucleotides: stats.nucleic.ms);
    // then each residue shown or not (on the ribbon, not in sticks or another representation), its colour (the page's
    // nucleotide colour - by base - or the residue's) and the context's alpha
    const tubeOf = r => {
      const sh = cartoonShape;
      if (!sh) return G.CARTOON.nucleic;
      const q = sh.styles ? sh.styles[sh.of ? sh.of[r] || 0 : 0] || sh.styles[0] : sh;
      return (q && q.nucleic) || G.CARTOON.nucleic;
    };
    function buildNuc(F) {
      const NT = st.mode === 'ribbon' ? naInfo() : null;
      const any = NT && NT.n && NT.ok.some(v => v);
      if (!any) {
        if (nuc) { nuc = null; nucKey = ''; nucCaps = {n: 0, geo: null, col: null}; st.stats.nucleic = null; shapeChanged(); }
        return;
      }
      if (nucT !== T) { nucT = T; nucKey = ''; }
      const thickK = st.naThick && typeof st.naThick !== 'number' ? k => st.naThick[NT.res[k]] : st.naThick || 1.0;   // (per residue: naRev keys it)
      const key = [st.xyzRev, st.naRev || 0, st.naBases, typeof thickK === 'number' ? thickK : 'r', st.cartoonKey || '', software].join('|');
      const prevNuc = nuc, prevCol = st.nucCol, prevCaps = nucCaps;
      if (key !== nucKey) {
        const t0 = performance.now();
        nuc = G.nucleicGeometry(T, NT, k => naCode(NT.res[k]), {tube: tubeOf, thick: thickK, software});
        const M = nuc.mesh;
        if (M.ni) {
          for (const [b, a] of [[bNuP, M.pos], [bNuN, M.nrm], [bNuR, M.res]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); }
          gl.bindBuffer(gl.ARRAY_BUFFER, bNuC); gl.bufferData(gl.ARRAY_BUFFER, 4 * M.nv, gl.DYNAMIC_DRAW);
          gl.bindVertexArray(vaoNuc); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bNuI); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, M.idx, gl.DYNAMIC_DRAW); gl.bindVertexArray(null);
          gl.bindBuffer(gl.ARRAY_BUFFER, null); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
        }
        nucKey = key; nuc.buildMs = performance.now() - t0; st.stats.nucleic_builds = (st.stats.nucleic_builds || 0) + 1;
      }
      // shown: on the ribbon (not in sticks, not hidden, not in focus's zone) and no representation of the page's own
      const shown = r => !!(st.ribShown && st.ribShown[r]) && !st.rep[r];
      const NC = st.naCol && st.naCol.length === 4 * nres ? st.naCol : null;
      const colOf = r => (NC && NC[4 * r + 3] ? [NC[4 * r], NC[4 * r + 1], NC[4 * r + 2]] : [resCol[3 * r], resCol[3 * r + 1], resCol[3 * r + 2]]);
      const M = nuc.mesh;
      if (M.ni) {
        const out = new Uint8Array(4 * M.nv); let lastR = -1, c = null, a = 0;
        for (let v = 0; v < M.nv; v++) {
          const r = M.res[v];
          if (r !== lastR) { lastR = r; c = colOf(r); a = shown(r) ? 255 : 0; }
          out[4 * v] = c[0]; out[4 * v + 1] = c[1]; out[4 * v + 2] = c[2]; out[4 * v + 3] = a;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, bNuC); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        st.nucCol = out;
      }
      const rimPick = ['chain', 'element'].includes(st.colorBy), C = nuc.caps, keep = [];
      for (let j = 0; j < C.n; j++) if (shown(C.geo[9 * j + 7])) keep.push(j);
      const geo = new Float32Array(9 * keep.length), col = new Uint8Array(8 * keep.length);
      keep.forEach((j, q) => {
        geo.set(C.geo.subarray(9 * j, 9 * j + 9), 9 * q);
        const r = C.geo[9 * j + 7], c = colOf(r), f = rimPick && st.pick[r] ? 128 : F && F.on ? 64 : 255;
        col[8 * q] = col[8 * q + 4] = c[0]; col[8 * q + 1] = col[8 * q + 5] = c[1]; col[8 * q + 2] = col[8 * q + 6] = c[2]; col[8 * q + 3] = col[8 * q + 7] = f;
      });
      nucCaps = {n: keep.length, geo, col};
      gl.bindBuffer(gl.ARRAY_BUFFER, bGeoNu); gl.bufferData(gl.ARRAY_BUFFER, geo.length ? geo : new Float32Array(9), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bColNu); gl.bufferData(gl.ARRAY_BUFFER, col.length ? col : new Uint8Array(8), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      // (the slabs' alpha is what the occlusion's pass draws of them; a mesh made again is new shapes)
      const nucShape = nuc === prevNuc && sameArr(prevCaps && prevCaps.geo, geo) && (!M.ni || G.sameAlpha(prevCol, st.nucCol));
      if (!nucShape) shapeChanged(); else if (!(sameArr(prevCaps.col, col) && (!M.ni || sameArr(prevCol, st.nucCol)))) st.geoRev++;
      st.stats.nucleic = Object.assign({}, nuc.stats, {ms: +(nuc.buildMs || 0).toFixed(1), geometry_ms: +nuc.stats.ms.toFixed(1), capsules_shown: keep.length});
    }
    // a cartoon's preview while a slider is dragged: as fine as a ribbon can be made in about a frame (1BRS-sized: the
    // full ribbon; 110,000 residues, node: the full ribbon 542 ms, sub 2 x ring 8 247 ms, sub 1 x ring 4 115 ms)
    let cartoonLod = null;
    const previewLod = () => (nres > 30000 ? {sub: 1, ring: 4, preview: true} : nres > 3000 ? {sub: 2, ring: 8, preview: true} : null);
    function rebuildRibbon() {                      // atoms moved (an accepted edit): the ribbon made again
      ribMix = null; kfShown = null; kfMesh = -1; st.stats.ribbon_builds = (st.stats.ribbon_builds || 0) + 1;
      const t0 = performance.now(), r = buildRib(cartoonLod || lod);
      st.stats.ribbon_rebuild_ms = +(performance.now() - t0).toFixed(1); st.stats.ribbon_rebuild_triangles = r.ni / 3;
      showRibbon(r);
    }
    function showRibbon(r) {                        // a ribbon into the buffers (blendFrames: one made before)
      rib = r; ribSides = r.sides || null; st.ribPos = rib.pos; st.ribNrm = rib.nrm; shapeChanged();
      gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferData(gl.ARRAY_BUFFER, rib.pos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferData(gl.ARRAY_BUFFER, rib.nrm, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bRes); gl.bufferData(gl.ARRAY_BUFFER, rib.res, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bRibCol); gl.bufferData(gl.ARRAY_BUFFER, rib.nv * 4, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindVertexArray(vaoMesh); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, rib.idx, gl.STATIC_DRAW); gl.bindVertexArray(null);
      ribbonColours();
      if (caps.bridges || st.cart) rebuildCaps();   // (a bridge ends on a vertex of the ribbon it was made for; a tether on its centre)
    }
    // ------------------------------------------------------------------ targets: the model's colour, residue id, depth
    const targets = new Map();
    function target(w, h) {
      const enhanced = vst.graphics.quality !== 'fast';
      const key = w + 'x' + h + (enhanced ? 'hq' : '');
      let t = targets.get(key);
      if (t) return t;
      while (targets.size >= 2) { const [k, o] = targets.entries().next().value; freeTarget(o); targets.delete(k); }
      const tex = (fmt, f, ty) => {
        const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
        gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, f, ty, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return x;
      };
      gl.activeTexture(gl.TEXTURE8);
      const col = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), id = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), dep = tex(gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT);
      const norm = enhanced ? tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null;
      // the model lighting (FS_MSL): the shares of each pixel's light, and the lit colour the composite reads instead
      const lightOk = enhanced && !!pMsl;
      const share = lightOk ? tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null, lit = lightOk ? tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE) : null;
      const comp = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const fbo = gl.createFramebuffer(), fboC = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, col, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, id, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, dep, 0);
      if (norm) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, norm, 0);
      if (share) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT3, gl.TEXTURE_2D, share, 0);
      gl.drawBuffers(share ? [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2, gl.COLOR_ATTACHMENT3]
        : norm ? [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2] : [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {    // (out of memory at an export's size: freed)
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        for (const x of [col, id, dep, norm, comp, share, lit]) if (x) gl.deleteTexture(x);
        gl.deleteFramebuffer(fbo); gl.deleteFramebuffer(fboC);
        throw new Error('the model target is incomplete');
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboC);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, comp, 0);
      // the mesh drawn on its own with a depth buffer: where lines cross the nearest one shows (blended one over the
      // other, a far line faded toward the background by the depth cue / fog drew dark strokes across nearer ones)
      const lcol = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), lz = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE), ldep = gl.createRenderbuffer(), fboL = gl.createFramebuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, ldep); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboL);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, lcol, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, lz, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, ldep);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
      // the line layer checked complete: else freed and none for this size (linesOn: the ray-marched mesh draws the map)
      // (vst.failTargetTest: a test's own failure of this target, named - the order of the framebuffer checks changes)
      const lineOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE && !(vst.failTargetTest && vst.failTargetTest('modelLines', w, h));
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!lineOk) { gl.deleteTexture(lcol); gl.deleteTexture(lz); gl.deleteRenderbuffer(ldep); gl.deleteFramebuffer(fboL); }
      // the lit colour's target (FS_MSL), checked after the line layer (the model's, the lines', then this one)
      let fboLit = null;
      if (lit) {
        fboLit = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboLit);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, lit, 0);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { gl.deleteFramebuffer(fboLit); fboLit = null; }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      t = lineOk ? {col, id, dep, norm, comp, fbo, fboC, lcol, lz, ldep, fboL, w, h} : {col, id, dep, norm, comp, fbo, fboC, lcol: null, lz: null, ldep: null, fboL: null, w, h};
      Object.assign(t, {share, lit, fboLit});
      targets.set(key, t);
      return t;
    }
    function freeTarget(t) {
      if (t.fboLit) gl.deleteFramebuffer(t.fboLit);
      for (const x of [t.col, t.id, t.dep, t.norm, t.comp, t.lcol, t.lz, t.share, t.lit]) if (x) gl.deleteTexture(x);
      gl.deleteFramebuffer(t.fbo); gl.deleteFramebuffer(t.fboC); if (t.fboL) gl.deleteFramebuffer(t.fboL); if (t.ldep) gl.deleteRenderbuffer(t.ldep);
      for (const k of t.kp || []) { for (const x of [k.col, k.key]) gl.deleteTexture(x); gl.deleteFramebuffer(k.fbo); }
    }
    // kept pixels (FS_COMP keep): two sets of the composite and what it was made from (this frame's, the frame before's),
    // made for a target the first time two frames in a row had the same uniforms and 3D textures - while atoms move (a
    // refinement's stream, a pull, an edit) and the view stands still; a view that only turns never makes them
    // The kept-pixel program compiles without holding the page: with KHR_parallel_shader_compile it is issued here and
    // taken once the driver's threads have it (null until then: those frames draw whole). A path-traced look starts a
    // run of identical frames while its tracer compiles; on Windows (Edge / Chrome, RTX 5080, ANGLE Direct3D 11) this
    // compile then held the page for 1.2 - 1.5 s. Without the extension, or prewarmed (WARM), as program()
    let pCompKSoon = null, fsKept = '';
    function keptProgram() {
      const vs = window.CelerisVolume.VS, fs = fsKept || (fsKept = FS_COMP(true)), par = gl.getExtension('KHR_parallel_shader_compile');
      const w = warm && warm.get(vs + '\u0000' + fs);
      if (!par) return program(vs, fs);
      if (w && !gl.getProgramParameter(w, par.COMPLETION_STATUS_KHR)) return null;   // (pre-warmed, still compiling)
      if (w) return program(vs, fs);
      if (!pCompKSoon) {
        const p = gl.createProgram(), shs = [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].map(([ty, src]) => {
          const sh = gl.createShader(ty); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(p, sh); return sh; });
        gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p); shs.forEach(sh => gl.deleteShader(sh)); pCompKSoon = p;   // (flagged: freed with the program)
      }
      if (!gl.getProgramParameter(pCompKSoon, par.COMPLETION_STATUS_KHR)) return null;
      const p = pCompKSoon; pCompKSoon = null;
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { const log = gl.getProgramInfoLog(p) || 'link'; gl.deleteProgram(p); throw new Error(log); }
      const locs = new Map(); p.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(p, n)); return locs.get(n); };
      return p;
    }
    function keptTargets(t) {
      if (t.kp) return t.kp;
      if (!pCompK) {
        if (pCompK === false) return null;
        try { pCompK = keptProgram(); if (!pCompK) return null; }
        catch (e) { console.warn('kept pixels: the program did not compile', e); pCompK = false; return null; }
      }
      gl.activeTexture(gl.TEXTURE8);
      const tex = lin => {
        const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
        gl.texStorage2D(gl.TEXTURE_2D, 1, lin ? gl.RGBA8 : gl.RGBA32UI, t.w, t.h);
        for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, lin ? gl.LINEAR : gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return x;
      };
      t.kp = [0, 1].map(() => {
        const k = {col: tex(true), key: tex(false), fbo: gl.createFramebuffer()};
        gl.bindFramebuffer(gl.FRAMEBUFFER, k.fbo);
        [k.col, k.key].forEach((x, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, x, 0));
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        return k;
      });
      t.kpi = 0; t.kpOk = false;
      return t.kp;
    }
    // every write to a 3D texture (the map, its occupancy, the zone's weights, the colours by the model: all the composite
    // samples besides the model's own targets) is counted, so a kept pixel is never one of a map that changed (whatever
    // wrote it: volume.js's loads, frames, occupancy; this file's zone and colours)
    if (!gl.celerisTex3d) {
      gl.celerisTex3d = 1;
      for (const f of ['texImage3D', 'texSubImage3D', 'texStorage3D', 'copyTexSubImage3D', 'framebufferTextureLayer', 'generateMipmap']) {
        const f0 = gl[f];
        gl[f] = function () { gl.celerisTex3d++; return f0.apply(gl, arguments); };
      }
    }
    // the uniform calls of a pass, their values recorded in K as they are set
    const recorder = K => ({
      uniform1f(l, a) { K.push(a); gl.uniform1f(l, a); }, uniform1i(l, a) { K.push(+a); gl.uniform1i(l, a); },
      uniform2f(l, a, b) { K.push(a, b); gl.uniform2f(l, a, b); }, uniform3f(l, a, b, c) { K.push(a, b, c); gl.uniform3f(l, a, b, c); },
      uniform4f(l, a, b, c, d) { K.push(a, b, c, d); gl.uniform4f(l, a, b, c, d); },
      uniformMatrix3fv(l, tr, v) { K.push(...v); gl.uniformMatrix3fv(l, tr, v); },
      uniform3fv(l, v) { K.push(...v); gl.uniform3fv(l, v); }, uniform4fv(l, v) { K.push(...v); gl.uniform4fv(l, v); },
    });
    // ------------------------------------------------------------------ the map coloured by the model (modelgeom colourZone)
    let texS = null;
    const dummyS = gl.createTexture();
    gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, dummyS);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA8, 1, 1, 1);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, 1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));   // (filled: no lazy init)
    let scolTimer = 0, rigid = null;                // (rigid: rigidMove's start - the residues' atoms and ribbon vertices)
    // (a zone of its own residues - zone own, the Studio's surface layers: the surface coloured by those residues alone)
    // (keep: the Studio's colour zone - only these residues' atoms colour the map, mapByModel({keep}))
    const scolOwn = () => (st.scol.keep ? st.scol.keep : st.zone.on && st.zone.own && st.zone.scope === 'list' && st.zone.list ? st.zone.list : null);
    function scolKey() { const o = scolOwn(); return JSON.stringify([st.scol.radius, st.colorBy, st.customRev || 0, st.xyzRev, n, String(vst.head && vst.head.shape), vst.head && vst.head.apix_file, st.fieldRev || 0, o ? (st.scol.keep ? 'k' + (st.scol.keepRev || 0) : st.zone.rev || 0) : -1, st.surfColRev || 0]); }
    // a field over the surface (the Studio's Coulombic potential): {values (x fastest, then y, z), size [x, y, z] over
    // the volume's whole box, colour(v) -> [r, g, b], atoms: Uint8Array (1: the cells nearest to this atom take the
    // field's colour)}; the other cells keep the nearest atom's colour
    function fieldColours(r) {
      const f = st.field; if (!f || !r.owner) return;
      const [fx, fy, fz] = f.size, N = r.size, k = r.k, sh = r.sh, C = r.rgba, O = r.owner;
      for (let z = 0; z < N[2]; z++) {
        const iz = Math.min(fz - 1, Math.floor(Math.min(1, (z + 0.5) * k / sh[0]) * fz));
        for (let y = 0; y < N[1]; y++) {
          const iy = Math.min(fy - 1, Math.floor(Math.min(1, (y + 0.5) * k / sh[1]) * fy));
          for (let x = 0; x < N[0]; x++) {
            const c = (z * N[1] + y) * N[0] + x, a = O[c];
            if (a < 0 || !f.atoms[a]) continue;
            const ix = Math.min(fx - 1, Math.floor(Math.min(1, (x + 0.5) * k / sh[2]) * fx));
            const rgb = f.colour(f.values[(iz * fy + iy) * fx + ix], a);   // (the nearest atom: its model's range)
            C[4 * c] = rgb[0]; C[4 * c + 1] = rgb[1]; C[4 * c + 2] = rgb[2];
          }
        }
      }
    }
    function applyScol() {
      const hd = vst.head;
      if (!st.scol.on || !hd) { st.scolOn = false; viewer.redraw(); return; }
      const key = scolKey();
      if (key === st.scol.key) { st.scolOn = true; viewer.redraw(); return; }
      colours();
      const t0 = performance.now();
      const own = scolOwn();
      const sc = st.surfCols;                         // (a surface colour of a residue's own: surfaceColors, 1 + rgb)
      const r = G.colourZone(T, a => { if (sc && sc[res[a]]) { const v = sc[res[a]] - 1; return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; } const q = 3 * res[a]; return [resCol[q], resCol[q + 1], resCol[q + 2]]; },
                             Math.max(0.5, +st.scol.radius || 4), hd, hd.apix_file || T.apix, own ? (a => own[res[a]]) : null, !!st.field);
      fieldColours(r);
      if (texS) gl.deleteTexture(texS);
      texS = gl.createTexture();
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, texS);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, r.size[0], r.size[1], r.size[2], 0, gl.RGBA, gl.UNSIGNED_BYTE, r.rgba);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      st.scol.sq = r.sq; st.scol.key = key; st.scolOn = true; st.scolMs = performance.now() - t0;
      viewer.redraw();
    }
    function smatKey() { return JSON.stringify([st.scol.radius, st.xyzRev, n, String(vst.head && vst.head.shape), vst.head && vst.head.apix_file]); }
    function buildSmat() {
      const hd = vst.head, S = st.smat; if (!hd || !S) return;
      const dec = c => { const k = Math.round(c) - 1; return k < 0 ? [0, 0, 0] : [k % 256, Math.floor(k / 256), 255]; };
      // (only the surface's own atoms: one of a hidden or another-style model nearer a point does not take it - codes 0)
      const r = G.colourZone(T, a => dec(S.codes[res[a]] || 0), Math.max(0.5, +st.scol.radius || 4), hd, hd.apix_file || T.apix, surfaceAtomKeep(T, S.codes));
      if (S.tex) gl.deleteTexture(S.tex);
      S.tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, S.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, r.size[0], r.size[1], r.size[2], 0, gl.RGBA, gl.UNSIGNED_BYTE, r.rgba);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      S.sq = r.sq; S.key = smatKey();
      let w = 0, z = 0; for (let i = 0; i < r.rgba.length; i += 4) if (r.rgba[i + 3] > 0) { w++; if (r.rgba[i + 2] < 128) z++; }
      S.stats = {cells: w, inherited: z};         // (cells taken, of them by an atom of no surface: 0)
    }
    // the surface's opacity per residue (surfaceOpacity, studio-surf): the nearest surface atom's residue's opacity in
    // R (A: its weight, colourZone's), unit 16, read by FS_COMP (smode 1) and FS_TRACE's mapHit; -1 = not the surface's
    function sopKey() { return JSON.stringify([st.scol.radius, st.xyzRev, n, String(vst.head && vst.head.shape), vst.head && vst.head.apix_file]); }
    function buildSop() {
      const hd = vst.head, S = st.sop; if (!hd || !S) return;
      const kinds = G.kinds(T);
      const r = G.colourZone(T, a => [Math.round(255 * S.ops[res[a]]), 0, 0], Math.max(0.5, +st.scol.radius || 4), hd, hd.apix_file || T.apix,
                             a => S.ops[res[a]] >= 0 && kinds[res[a]] !== G.WATER);
      if (S.tex) gl.deleteTexture(S.tex);
      S.tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE16); gl.bindTexture(gl.TEXTURE_3D, S.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, r.size[0], r.size[1], r.size[2], 0, gl.RGBA, gl.UNSIGNED_BYTE, r.rgba);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      S.sq = r.sq; S.key = sopKey();
    }
    // other maps' surfaces for the tracer (setMapSurfaces): one RGBA8 texture on the drawn map's shown grid, a map a channel
    const ovs = {tex: null, n: 0, iso: [2, 2, 2, 2], a: [0, 0, 0, 0], col: new Float32Array(12), data: [], shape: ''};
    function ovsUniforms(u, g = gl) {
      const on = ovs.n > 0 && !!ovs.tex && !!vst.head && ovs.shape === vst.head.shape.join(',');
      gl.activeTexture(gl.TEXTURE17); gl.bindTexture(gl.TEXTURE_3D, on ? ovs.tex : dummyS);
      g.uniform1i(u('ovs'), 17); g.uniform1i(u('ovN'), on ? ovs.n : 0);
      g.uniform4f(u('ovIso'), ...ovs.iso); g.uniform4f(u('ovA'), ...ovs.a); g.uniform3fv(u('ovCol'), ovs.col);
    }
    function sopUniforms(u, g = gl) {
      const on = !!(st.sop && vst.head);
      if (on && st.sop.key !== sopKey()) buildSop();
      gl.activeTexture(gl.TEXTURE16); gl.bindTexture(gl.TEXTURE_3D, (on && st.sop.tex) || dummyS);
      g.uniform1i(u('sop'), 16); g.uniform1i(u('useSop'), on && !!st.sop.tex); g.uniform3f(u('soq'), ...((on && st.sop.sq) || [1, 1, 1]));
    }
    const applyScolSoon = (ms = 120) => { clearTimeout(scolTimer); scolTimer = setTimeout(applyScol, ms); };
    function scolUniforms(u, g = gl) {
      g.uniform1i(u('scol'), 12); g.uniform1i(u('useScol'), !!st.scolOn && !!texS); g.uniform3f(u('sq'), ...(st.scol.sq || [1, 1, 1]));
      gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_3D, (st.scolOn && texS) || dummyS);
      if (st.scolOn && st.scol.key !== scolKey()) applyScolSoon();      // colours or atoms changed: made again shortly
    }
    // ------------------------------------------------------------------ the zone's weights: one texture, the map's shape
    let texZ = null, zShape = '';
    const dummyT2 = gl.createTexture();             // (a 2D one: the front layer's surface depth when there is none)
    gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, dummyT2);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 1, 1); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    const dummyZ = gl.createTexture();              // a sampler always has a texture
    gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, dummyZ);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R8, 1, 1, 1);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, 1, 1, 1, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(1));
    function zoneTexture(hd) {
      const key = String(hd.shape);
      if (texZ && zShape === key) return;
      if (texZ) gl.deleteTexture(texZ);
      texZ = gl.createTexture(); zShape = key;
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, texZ);
      gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R8, hd.shape[2], hd.shape[1], hd.shape[0]);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, hd.shape[2], hd.shape[1], hd.shape[0], gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(hd.shape[0] * hd.shape[1] * hd.shape[2]));
      st.prevBox = null;
    }
    function zoneSelection() {                      // per atom: 1 in the zone
      const z = st.zone, sel = new Uint8Array(n), rc = R.chain || [];
      if (z.scope === 'near' && z.around >= 0) {
        const near = G.nearResidues(T, z.around, st.nbr_a, Math.max(0, z.n | 0), by);
        for (let i = 0; i < n; i++) if (near[res[i]] && kinds[res[i]] !== G.WATER) sel[i] = 1;
      } else if (z.scope === 'chain' && z.chain) {
        for (let i = 0; i < n; i++) if (rc[res[i]] === z.chain) sel[i] = 1;
      } else if (z.scope === 'list' && z.list) {      // (residues given: a Uint8Array per residue; z.rev when it changes)
        for (let i = 0; i < n; i++) if (z.list[res[i]] && kinds[res[i]] !== G.WATER) sel[i] = 1;
      } else sel.fill(1);
      return sel;
    }
    function applyZone() {
      st.zoneTimer = 0;
      if (st.dead || !viewer.head) return;
      const hd = viewer.head;
      if (!st.zone.on) { st.zoneOn = false; st.zoneKey = ''; viewer.redraw(); return; }
      const key = JSON.stringify([st.zone.radius_a, st.zone.scope, st.zone.chain, st.zone.around, st.zone.n, st.nbr_a, st.zone.rev || 0, !!st.zone.own]);
      if (key === st.zoneKey && hd === st.zoneHead) { st.zoneOn = true; viewer.redraw(); return; }
      const t0 = performance.now();
      zoneTexture(hd);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, texZ);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      if (st.prevBox) { const b = st.prevBox; gl.texSubImage3D(gl.TEXTURE_3D, 0, b.start[2], b.start[1], b.start[0], b.size[2], b.size[1], b.size[0], gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(b.size[0] * b.size[1] * b.size[2])); }
      // (zone own: none where another atom is nearer - a chain's surface layer without its neighbour's beside it)
      let others = null;
      if (st.zone.own) { others = new Uint8Array(n); for (let i = 0; i < n; i++) others[i] = kinds[res[i]] !== G.WATER ? 1 : 0; }
      const r = G.zoneWeights(T, zoneSelection(), Math.max(0.5, +st.zone.radius_a || 3), hd, hd.apix_file || T.apix, others);
      if (r) {
        gl.texSubImage3D(gl.TEXTURE_3D, 0, r.start[2], r.start[1], r.start[0], r.size[2], r.size[1], r.size[0], gl.RED, gl.UNSIGNED_BYTE, r.w);
        const {sh, ext} = G.gridOf(hd);
        st.zlo = [0, 1, 2].map(k => ((r.start[2 - k]) / sh[2 - k] - 0.5) * ext[k]);
        st.zhi = [0, 1, 2].map(k => ((r.start[2 - k] + r.size[2 - k]) / sh[2 - k] - 0.5) * ext[k]);
        st.prevBox = {start: r.start, size: r.size};
      } else { st.zlo = [0, 0, 0]; st.zhi = [0, 0, 0]; st.prevBox = null; }
      st.zoneOn = true; st.zoneKey = key; st.zoneHead = hd;
      st.zoneMs = performance.now() - t0;
      viewer.redraw();
    }
    const applyZoneSoon = (ms = 0) => { clearTimeout(st.zoneTimer); st.zoneTimer = setTimeout(applyZone, ms); };
    // ------------------------------------------------------------------ the frame
    // the lens (volume.js fov / projection): the eye's distance and the focal length every pass draws with
    const eyeD = () => viewer.lens ? viewer.lens.eye : vst.dist, focalF = () => viewer.lens ? viewer.lens.focal : 1.8;
    const mat3 = q => { const [x, y, z, w] = q; return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]; };
    const boxA = hd => { const {cz, sh} = G.gridOf(hd), m = Math.max(...sh); return (hd.apix_file || T.apix || 1) * Math.max(...cz); };
    // how far behind a near plane the ribbon's inside counts as its cut face (box units): its widest cross-section (a
    // strand's arrow head ~3 A) and a margin - a face turned away further back is not one the plane cut (a silhouette's)
    const ribCapR = hd => 4 * Math.max(1, st.width || 1) * Math.max(...G.gridOf(hd).ext) / boxA(hd);
    function modelPass(t, tile, near, far, section) {
      const hd = vst.head, {s, o} = G.voxToBox(hd), r = mat3(vst.q);
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(tile.x, tile.y, tile.w, tile.h);
      const U = (p) => {
        gl.useProgram(p); const u = p.U;
        gl.uniformMatrix3fv(u('rot'), false, r); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o);
        gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]); gl.uniform1f(u('dist'), eyeD()); gl.uniform1f(u('focal'), focalF()); gl.uniform1f(u('aspect'), tile.w / tile.h);
        gl.uniform1f(u('zA'), ZA); gl.uniform1f(u('zB'), ZB); gl.uniform1f(u('cnear'), near); gl.uniform1f(u('cfar'), far);
        const [l1, l2] = light(); gl.uniform4f(u('lk'), ...l1); gl.uniform2f(u('lk2'), ...l2);
        gl.uniform3f(u('fogz'), ...fogRange());
        window.CelerisVolume.graphicsUniforms(gl, u, vst.graphics, window.CelerisVolume.graphicsBudget(vst.graphics, !!vst.coarse, software, !!vst.reduce));
      };
      const cx = G.contextOf(st.context);
      // a near plane (a slab, a focus): the ribbon's cut faces (FS_MESH capR: their reach behind the plane; 0 none) - the
      // instances' program too (the same FS_MESH): a copy is cut as the ribbon is
      const capR = near < 1e5 ? ribCapR(hd) : 0;
      gl.useProgram(pMesh); gl.uniform1f(pMesh.U('capR'), capR);
      if (pMeshI) { gl.useProgram(pMeshI); gl.uniform1f(pMeshI.U('capR'), capR); }
      if (!section && (st.mode === 'ribbon') && (rib.ni || instOn()) && !(st.sel >= 0 && !cx.show)) {
        // a residue chosen: the ribbon is all context (its zone is sticks) - greyed by FS_COMP, or (normal) dimmed by the look
        U(pMesh); gl.uniform1f(pMesh.U('dim'), st.sel >= 0 && cx.dim ? look().dim : 1); gl.uniform1f(pMesh.U('ctxa'), st.sel >= 0 ? 0.75 : 1.0);
        gl.bindVertexArray(vaoMesh);
        gl.drawElements(gl.TRIANGLES, rib.ni, gl.UNSIGNED_INT, 0);
        if (st.ribCapN) { gl.bindVertexArray(vaoRibCap); gl.drawElements(gl.TRIANGLES, st.ribCapN, gl.UNSIGNED_INT, 0); }
        if (instOn()) {                                // (the copies drawn as instances of their set's template)
          U(pMeshI); gl.uniform1f(pMeshI.U('dim'), st.sel >= 0 && cx.dim ? look().dim : 1); gl.uniform1f(pMeshI.U('ctxa'), st.sel >= 0 ? 0.75 : 1.0);
          drawInstances(pMeshI);
        }
      }
      pmark('model_ribbon');
      if (!section && shapes.n) {                     // the page's shapes (SNFG symbols): lit as the ribbon, picked as their residue
        U(pMesh); gl.uniform1f(pMesh.U('dim'), 1); gl.uniform1f(pMesh.U('ctxa'), 1.0);
        gl.bindVertexArray(vaoShape); gl.drawArrays(gl.TRIANGLES, 0, shapes.n);
      }
      if (!section && others.n) {                     // other structures' ribbons (setOthers)
        U(pMesh); gl.uniform1f(pMesh.U('dim'), 1); gl.uniform1f(pMesh.U('ctxa'), 1.0);
        const loNow = others.loN && (vst.moving || vst.coarse);   // (a moving frame: the coarse ribbon, if given)
        gl.bindVertexArray(vaoOt); gl.drawArrays(gl.TRIANGLES, loNow ? others.n : 0, loNow ? others.loN : others.n);
      }
      const nucOn = !section && st.mode === 'ribbon' && nuc && !(st.sel >= 0 && !cx.show);
      if (nucOn && nuc.mesh.ni) {                     // the nucleotides' slabs and filled rings: as the ribbon (its context's grey)
        U(pMesh); gl.uniform1f(pMesh.U('dim'), st.sel >= 0 && cx.dim ? look().dim : 1); gl.uniform1f(pMesh.U('ctxa'), st.sel >= 0 ? 0.75 : 1.0);
        gl.bindVertexArray(vaoNuc); gl.drawElements(gl.TRIANGLES, nuc.mesh.ni, gl.UNSIGNED_INT, 0);
      }
      pmark('model_shapes_nucleic');
      const rk = (1 / boxA(hd)) * Math.max(...G.gridOf(hd).ext);
      U(pCap); gl.uniform1f(pCap.U('rk'), rk * st.width * look().width);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.FRONT);
      if (section) {
        if (!capsAll) buildAll();
        if (capsAll.n) { gl.bindVertexArray(vaoCapAll); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, capsAll.n); }
      } else if (caps.n) { gl.bindVertexArray(vaoCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, caps.n); }
      if (nucOn && nucCaps.n) { gl.bindVertexArray(vaoNuCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, nucCaps.n); }   // (the sticks' radius scale)
      if (extraCaps.n) { gl.uniform1f(pCap.U('rk'), rk); gl.bindVertexArray(vaoEx); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, extraCaps.n); }
      if (!section && otherCaps.n) { gl.uniform1f(pCap.U('rk'), rk); gl.bindVertexArray(vaoOtCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, otherCaps.n); }
      gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST);
      gl.bindVertexArray(null);
      pmark('model_sticks');
    }
    // Coot's mesh drawn (instead of the raymarched one): mesh look, a map radius, segments ready, not the section's tile
    // (the shown map's own lines - autoLines - when the page gives none: every mesh is lines, as the map
    // view's; the ray-marched mesh on voxel planes drew smeared straight segments where a plane lay along the view)
    // the page's lines (setMeshLines; modelmap.js about the centre) when it gives them, else the shown map's own (autoLines);
    // a hidden map: none
    const linesOn = clipm => st.surface === 'mesh' && !st.mapHidden && clipm !== 2 && st.lineTarget !== false && (st.lines.ok || (autoOk() && st.auto.ok && autoNow()));
    // the shown map's own lines are the map shown now (its data, level and grid): another's never stand for it (a
    // map switched while the page's lines were on their way kept the old map's lines, and nomap hid the new one)
    // (and in the style the page's setting gives this map now: volume.js meshStyleFor, Automatic by the grid's cells; the
    // lines say the setting they were made under - st.auto.set)
    const autoStyle = () => window.CelerisVolume.meshStyleFor ? window.CelerisVolume.meshStyleFor(vst.head.shape) : {};
    const autoNow = () => { const a = autoStyle(); return window.CelerisVolume.meshFor(st.auto, vst.data, vst.iso, vst.head.shape, a.style, a.setting); };
    const autoOk = () => !vst.fr && !!vst.data && !!vst.head && !!window.CelerisVolume.meshLinesOf;
    // the shown map's mesh lines (volume.js meshLinesOf: the mesh style's lines on the shown grid at the view's level, box
    // units) when the page gives none (modelmap.js gives the map's own voxels about the view's centre)
    // (made again only when the shown data, level, grid or budget change; frames: none - their
    // CPU bytes are not what is drawn; over the budget - lower on a low-end GPU: none, the ray-marched mesh)
    // Not made when they could not be drawn: the page's lines given or on their way (linesComing: modelmap.js fetching its
    // box about the centre - the whole map's were made meanwhile and kept, 1.4 M segments / 34 MB for 44 k drawn),
    // no line target at this size, a section alone (its tile draws no lines)
    function autoLines(tiles) {
      if (st.auto.src && autoOk() && !autoNow()) autoRelease();     // (another map / level / grid / style: released, not kept while none are made)
      if (st.surface !== 'mesh' || st.mapHidden || st.lines.ok || st.lines.coming || st.lineTarget === false || !autoOk()) return;
      if (!tiles.some(tl => tl.clipm !== 2)) return;
      const V = window.CelerisVolume, A = st.auto, shp = String(vst.head.shape), cap = V.meshBudget(!!vst.strips);
      const a = V.meshStyleFor(vst.head.shape), sty = a.style;
      const k = V.meshFor(A, vst.data, vst.iso, vst.head.shape, sty, a.setting) ? V.meshKeep(A, cap) : 'again';   // (volume.js meshFor / meshKeep)
      if (k === 'same') return;
      if (k === 'over') { autoRelease(); Object.assign(A, {src: vst.data, iso: vst.iso, shp, cap, over: true, sty, set: a.setting}); return; }
      // (a level being dragged: the ray-marched mesh until it rests, then the lines once - volume.js meshSettle)
      const wait = V.meshSettle ? V.meshSettle(vst.levelLive || 0, performance.now()) : 0;
      if (wait > 0) { clearTimeout(st.settleT); st.settleT = setTimeout(() => { st.settleT = 0; if (!st.dead) viewer.redraw(); }, wait + 10); return; }
      const why = {}, r = V.meshLinesOf(vst.data, vst.head.shape, vst.iso, cap, why, sty);
      // (an allocation or upload that failed: ok false, kept for this data / level / grid - the ray-marched mesh)
      const up = !!r && V.uploadSegments(gl, bAutoS, r.seg, r.n);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      Object.assign(A, {ok: up, n: up ? r.n : 0, over: !!why.over, src: vst.data, iso: vst.iso, shp, cap, ms: r ? r.ms : 0, box: r ? {vs: r.vs, vo: r.vo} : null, made: A.made + 1, sty, set: a.setting});
    }
    // a buffer's size on the GPU (autoBytes(): tests - a GL query, a stall: not in meshLines, which modelmap.js reads every tick)
    function bytesOf(b) {
      const was = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); const n = gl.getBufferParameter(gl.ARRAY_BUFFER, gl.BUFFER_SIZE); gl.bindBuffer(gl.ARRAY_BUFFER, was);
      return n;
    }
    // the shown map's own lines released (the page's replace them): the buffer emptied, made again if the page's go
    function autoRelease() {
      if (!st.auto.src) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, bAutoS); gl.bufferData(gl.ARRAY_BUFFER, 24, gl.STATIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null);
      Object.assign(st.auto, {ok: false, n: 0, over: false, src: null, iso: null, shp: '', cap: 0, box: null});
    }
    const layersOn = clipm => st.mapRadius > 0 && clipm !== 2 && layersN() > 0;          // (in any surface style)
    // the map radius' centre: the point at the view's centre (rotation centre less the pan), box units
    function sphereCentre() {
      const R3 = mat3(vst.q);
      return [0, 1, 2].map(k => vst.ctr[k] - R3[k] * vst.pan[0] - R3[3 + k] * vst.pan[1]);
    }
    // the map's nearest surface for the mesh's front layer (volume.js surfaceDepth with this view's zone and map radius'
    // sphere); null: every layer (graphics meshLayers 'all', the side-by-side view, no float targets)
    function frontDepth(w, h, tile) {
      if (vst.graphics.meshLayers !== 'front' || st.clip === 'beside' || !viewer.surfaceDepth) return null;
      // the depths the lines are drawn within (linePass: the raster near plane, the slab / section / focus cut): a surface
      // cut away there hides nothing
      const E = eyeD(), dn = Math.max(ZN, E - tile.near), df = Math.max(dn, E - tile.far);
      const hd = vst.head, m = Math.max(...hd.shape);
      const R = (st.surface === 'mesh' || st.centreSphere) && st.mapRadius > 0 ? st.mapRadius / (hd.apix || hd.apix_file || 1) / m : 0;
      return viewer.surfaceDepth(w, h, (pr, U) => {
        gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, (st.zoneOn && texZ) || dummyZ); gl.uniform1i(U('zw'), 11);
        gl.uniform1i(U('useZone'), st.zoneOn && !!texZ); gl.uniform1f(U('zero'), Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min))));
        gl.uniform4f(U('msph'), ...sphereCentre(), R); gl.uniform2f(U('dbounds'), dn, df);
      });
    }
    function linePass(tg, tile, near, far) {
      const hd = vst.head, lk = vst.look, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      const {s, o} = G.voxToBox(hd);
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(tile.x, tile.y, tile.w, tile.h);
      gl.useProgram(pLine); const u = pLine.U;
      gl.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o);
      gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]); gl.uniform1f(u('dist'), eyeD()); gl.uniform1f(u('focal'), focalF()); gl.uniform1f(u('aspect'), tile.w / tile.h);
      gl.uniform1f(u('zA'), ZA); gl.uniform1f(u('zB'), ZB); gl.uniform1f(u('cnear'), near); gl.uniform1f(u('cfar'), far);
      gl.uniform2f(u('vpx'), tile.w, tile.h); gl.uniform1f(u('zn'), ZN);
      const px = tg.w / Math.max(mapCanvas.clientWidth || tg.w, 1);       // device pixels per CSS pixel (half while it turns)
      gl.uniform1f(u('hw'), 0.5 * Math.max(1, st.lines.width * px) + 0.5);
      gl.uniform1i(u('mdep'), 10); gl.uniform1i(u('zw'), 11); gl.uniform1i(u('useZone'), st.zoneOn && !!texZ); gl.uniform3f(u('ext'), ...ext);
      gl.uniform4f(u('msph'), ...sphereCentre(), st.mapRadius / (hd.apix || hd.apix_file || 1) / m);
      const own = vst.over && vst.over.base;                             // the Map colour picker, else Coot's blue
      const mainCol = own ? lk.base : st.lines.coot;
      gl.uniform3f(u('col'), ...mainCol); gl.uniform3f(u('bg'), ...bgOf(lk, false));     // (the lines: no display gamma)
      gl.uniform1f(u('cue'), st.lines.cue); gl.uniform3f(u('fogz'), ...fogRange());
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.dep);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, texZ || dummyZ);
      scolUniforms(u);
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, tg.front || dummyT2); gl.uniform1i(u('surfZ'), 14);
      gl.uniform1f(u('zbias'), 1.5 / Math.max(...hd.shape));          // (a voxel and a half of the shown grid)
      gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);   // (into tg.fboL)
      // the order (meshOrder: the Maps panel's list from the bottom up; '__main' = the view's own mesh) decides which
      // colour shows where two meshes' lines coincide (LEQUAL: the later one); elsewhere the depth test decides
      // (a buffer made under another mesh style setting than the page's now - lines on their way after a change - is not
      // drawn; drawn: what this pass drew, linesDrawn)
      const fresh = set => set === undefined || !window.CelerisMapMesh || !window.CelerisMapMesh.style || set === window.CelerisMapMesh.style();
      const drawn = st.linesDrawn = [];
      const ord = st.meshOrder ? st.meshOrder.concat(['__main', ...meshLayers.keys()].filter(k => !st.meshOrder.includes(k))) : ['__main', ...meshLayers.keys()];
      for (const k of ord) {
        gl.uniform1i(u('meshFront'), k === '__main' && !!tg.front);       // (the shown map's own mesh: its front layer)
        if (k === '__main') {
          if (linesOn(tile.clipm) && st.lines.ok && st.lines.n) {
            if (fresh(st.lines.set)) { gl.uniform3f(u('col'), ...mainCol); gl.bindVertexArray(vaoLine); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, st.lines.n); drawn.push({id: k, n: st.lines.n, setting: st.lines.set}); }
          } else if (linesOn(tile.clipm) && !st.lines.ok && st.auto.n && fresh(st.auto.set)) {      // (shown voxels to box units: meshBoxOf)
            drawn.push({id: k, n: st.auto.n, style: st.auto.sty, setting: st.auto.set, auto: true});
            gl.uniform3f(u('vs'), ...st.auto.box.vs); gl.uniform3f(u('vo'), ...st.auto.box.vo);
            gl.uniform3f(u('col'), ...mainCol); gl.bindVertexArray(vaoAuto); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, st.auto.n);
            gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o);
          }
          continue;
        }
        const L = meshLayers.get(k);
        if (L && L.n && (L.traced || !tracedNow()) && fresh(L.set)) { gl.uniform3f(u('col'), ...L.col); gl.bindVertexArray(L.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, L.n); drawn.push({id: k, n: L.n, setting: L.set}); }
      }
      gl.bindVertexArray(null); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST);
    }
    // K: every uniform value the pass sets, in order (scene(): a frame whose values and 3D textures are the frame before's may keep pixels)
    function compositePass(tg, tile, clipm, near, far, plane, K, keep, wkeys) {
      const g = recorder(K), pr = wkeys ? pCompK : pComp;
      const hd = vst.head, lk = vst.look, sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m];
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.useProgram(pr); const u = pr.U;
      g.uniform1i(u('vol'), 0); g.uniform1i(u('occ'), 3); g.uniform1i(u('zw'), 11); g.uniform1i(u('mcol'), 9); g.uniform1i(u('mdep'), 10);
      g.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); g.uniform3f(u('ctr'), ...vst.ctr); g.uniform2f(u('pan'), vst.pan[0], vst.pan[1]);
      g.uniform1f(u('dist'), eyeD()); g.uniform1f(u('focal'), focalF()); g.uniform1f(u('aspect'), tile.w / tile.h); g.uniform4f(u('tile'), tile.x, tile.y, tile.w, tile.h);
      g.uniform3f(u('ext'), ...ext); g.uniform3f(u('base'), ...lk.base); g.uniform3f(u('bg'), ...bgOf(lk));
      const ccOn = !!(vst.useCol && vst.texC);         // (the viewer's colour volume: local resolution, another map's values)
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_3D, ccOn ? vst.texC : dummyZ);
      g.uniform1i(u('ccol'), 4); g.uniform1i(u('useCcol'), ccOn); g.uniform2f(u('crange'), ...(vst.crange || [0, 1])); g.uniform1i(u('cmap'), vst.cmap || 0);
      g.uniform1f(u('iso'), vst.iso); g.uniform1f(u('zero'), Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min))));
      // (coarse: volume.js draw's motion ladder; the march's step 1.5 x longer at level 1, 2 x at fewer pixels)
      // (a low-end GPU - volume.js st.lowEnd - always the 2 x step and the lighter shading)
      const moving = !!vst.coarse, steps = Math.min(900, 3 * m) / (software ? 2 : 1) / Math.max(vst.lowEnd ? 2 : 1, [1, 1.5, 2, 2][vst.motionLevel || 0]);
      g.uniform1f(u('dt'), Math.hypot(...ext) / steps);
      g.uniform1i(u('smode'), st.surface === 'mesh' ? 2 : st.surface === 'transparent' ? 1 : 0);
      g.uniform1i(u('aoLayers'), moving ? 1 : 1024);   // (transparent: occlusion traced at every boundary when still)
      g.uniform1i(u('mFront'), vst.graphics.meshLayers === 'front' && st.clip !== 'beside'); g.uniform1f(u('mFrontB'), 1.5 / Math.max(...vst.head.shape));
      g.uniform1f(u('salpha'), Math.max(0.1, 1 - st.transparency));
      g.uniform1i(u('useZone'), st.zoneOn && !!texZ); g.uniform3f(u('zlo'), ...st.zlo); g.uniform3f(u('zhi'), ...st.zhi);
      {                                              // the mesh's map radius (Coot's; Å -> world units of the view, 1 / m per voxel)
        const R = (st.surface === 'mesh' || st.centreSphere) && st.mapRadius > 0 && clipm !== 2 ? st.mapRadius / (hd.apix || hd.apix_file || 1) / m : 0;
        const R3 = mat3(vst.q), cx = [0, 1, 2].map(k => vst.ctr[k] - R3[k] * vst.pan[0] - R3[3 + k] * vst.pan[1]);
        g.uniform4f(u('msph'), cx[0], cx[1], cx[2], R);
      }
      g.uniform2f(u('gray'), ...grayRange());
      g.uniform1i(u('nomap'), linesOn(clipm) || !!st.mapHidden);
      g.uniform1i(u('clipm'), clipm); g.uniform1f(u('cnear'), near); g.uniform1f(u('cfar'), far); g.uniform1f(u('cplane'), plane);
      g.uniform3f(u('fogz'), ...fogRange()); g.uniform3f(u('fogm'), ...fogRange()); g.uniform1f(u('zA'), ZA); g.uniform1f(u('zB'), ZB);
      { const cx = G.contextOf(st.context), on = st.sel >= 0;
        g.uniform3f(u('ctxs'), on ? cx.desat : 0, on ? cx.bg : 0, 0); g.uniform3f(u('fogc'), ...(on ? contextFog(cx) : [0, 0, 0])); }
      {                                              // the model's ambient occlusion (material full): 3 A, not on software renderers
        // (the model lighting pass ran: its occlusion instead of the screen's)
        const aoK = software || tg.litNow ? 0 : Math.min(1, material().ao * vst.graphics.ao), ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        g.uniform1f(u('aoK'), aoK); g.uniform1f(u('aoR'), 3.0 * ka * vst.graphics.radius);
      }
      const occOn = !!vst.texO && vst.oIso >= 0;
      // no skipping on software renderers: SwiftShader's mip of a few filled voxels reads 0, and small blobs (a ligand's) vanished
      g.uniform1i(u('occOn'), occOn); g.uniform1i(u('skip'), occOn && vst.iso >= vst.oIso && !vst.noSkip && !!vst.skipChecked && !software);
      g.uniform1f(u('skipLod'), Math.log2(16 / vst.of)); g.uniform1f(u('skipD'), 7 / m);
      g.uniform1f(u('ovox'), vst.of / m);
      const Rk = 0.5 * (hd.extent || 0.8);
      g.uniform1f(u('reach'), vst.graphics.radius * Math.max(0.9 * Rk, 12 * vst.of / m));
      const budget = window.CelerisVolume.graphicsBudget(vst.graphics, moving, software, !!vst.reduce);   // (Ultra as High: volume.js's contention gate)
      window.CelerisVolume.graphicsUniforms(g, u, vst.graphics, budget);
      g.uniform1i(u('modelSamples'), budget.modelSamples); g.uniform1i(u('mnorm'), 13); g.uniform1i(u('modelLit'), !!tg.litNow);
      g.uniform1f(u('contactRadius'), vst.graphics.radius * 3 / boxA(hd) * Math.max(...G.gridOf(hd).ext));
      g.uniform1i(u('light'), {simple: 0, soft: 1, full: 2}[vst.light] || 0);
      // a mesh line about every Angstrom, at least every voxel; further apart only when they would come closer than 4.5 pixels
      const vox = (hd.apix || hd.apix_file || 1), cellPx = tile.h * focalF() / (2 * Math.max(eyeD(), 1e-3) * m);
      g.uniform1f(u('meshStep'), Math.max(1, Math.round(1.0 / vox)) * Math.pow(2, Math.max(0, Math.ceil(Math.log2(4.5 / Math.max(cellPx, 1e-3))))));
      g.uniform1f(u('pxk'), 2 / (focalF() * tile.h));
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, tg.litNow ? tg.lit : tg.col);
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, tg.dep);
      gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, tg.norm || tg.col);
      gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, texZ || dummyZ);
      scolUniforms(u, g); sopUniforms(u, g);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, vst.texV);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, vst.texO || dummyZ);
      const kept = !!(keep && keep());
      if (wkeys) { gl.uniform1i(u('keep'), kept); gl.uniform1i(u('pcol'), 14); gl.uniform1i(u('pkey'), 15); }
      // (a low-end GPU: the tile in strips sized by their measured time, each flushed - volume.js drawStrips)
      if (vst.strips && viewer.drawStrips) viewer.drawStrips(tile.x, tile.y, tile.w, tile.h, 'comp'); else gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    // the section's greys: black a little below the solvent's level, white at the strongest 0.2 % of the shown cube
    function grayRange() {
      const hd = vst.head, d = vst.data0 || vst.data;
      if (st.grayHead === hd && st.gray) return st.gray;
      const zero = Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min)));
      let hi = 1;
      if (d) {
        const h = new Float64Array(256), stp = Math.max(1, Math.floor(d.length / 2e6));
        for (let i = 0; i < d.length; i += stp) h[d[i]]++;
        let c = 0, tot = 0; for (let k = 0; k < 256; k++) tot += h[k];
        for (let k = 255; k >= 0; k--) { c += h[k]; if (c >= 0.002 * tot) { hi = k / 255; break; } }
      }
      st.gray = [zero, Math.max(hi, zero + 0.02)]; st.grayHead = hd;
      return st.gray;
    }
    // view depths where the fog starts and ends, and its strength there (G.fogRange; model, map and mesh share it, every
    // look). A residue in focus: nothing in front of the centre and depth_from_a behind it is fogged (what you look at keeps
    // its colour), then a smooth fade over depth_len_a to the background colour (the Fog slider: how much of it at the end;
    // at 100 % what lies beyond is not drawn at all). The whole model: the fade from the centre over 1.5 x its radius.
    function fogRange() {
      const hd = vst.head, bA = boxA(hd), ka = Math.max(...G.gridOf(hd).ext) / bA;    // box units per A
      return G.fogRange({fog: st.fog, focused: st.focused >= 0, dist: eyeD(), ka, from_a: st.depth_from_a, len_a: st.depth_len_a, radius: st.fogR || 0.4});
    }
    // the context's fade with depth (modelgeom contextFog): from the centre to where the focus's fog ends
    function contextFog(cx) {
      const hd = vst.head, ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      return G.contextFog({fog: st.fog, focused: st.focused >= 0, dist: eyeD(), ka, from_a: st.depth_from_a, len_a: st.depth_len_a, radius: st.fogR || 0.4}, cx);
    }
    function look() { return LOOKS[st.look] || LOOKS.bright; }
    // the slab's depth in front of the centre (A): its own, or its anchor's along the view axis now
    function slabDepthA() {
      if (!st.clip_anchor) return st.clip_depth_a;
      const cam = viewer.camera(), hd = viewer.head; if (!cam || !hd) return st.clip_depth_a;
      const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), r = cam.rot, P = st.clip_anchor;
      return ((P[0] - cam.ctr[0]) * r[6] + (P[1] - cam.ctr[1]) * r[7] + (P[2] - cam.ctr[2]) * r[8]) / k;
    }
    // what the clip keeps along the view (A from the centre, positive toward the viewer): {hi, lo} (+-Infinity: no plane
    // on that side), null: no clip of this kind. A slab = its two planes; planes (ChimeraX's
    // front and back clip): the front plane at -clip_front_a, the back one at -clip_back_a, each on or off. Every
    // consumer - the tiles, the lighting maps' cut, the tracer's clip, picking, labels - reads this one band
    function clipBand() {
      if (st.clip === 'slab') { const d = slabDepthA(), th = st.clip_thick_a; return {hi: d + th / 2, lo: d - th / 2}; }
      if (st.clip !== 'planes') return null;
      const f = st.clip_front_a, b = st.clip_back_a, on = v => v !== null && v !== undefined && isFinite(v);
      if (!on(f) && !on(b)) return null;
      return {hi: on(f) ? -f : Infinity, lo: on(b) ? -b : -Infinity};
    }
    // an atom (its index) the clip removes: not drawn, so never picked (atomAt / atomNear / pointAt)
    function clippedAtom(i) {
      const B = clipBand(); if (!B) return false;
      const hd = vst.head; if (!hd) return false;
      const {s, o} = G.voxToBox(hd), k = Math.max(...G.gridOf(hd).ext) / boxA(hd), m = mat3(vst.q);
      let z = 0; for (let j = 0; j < 3; j++) z += (X[3 * i + j] * s[j] + o[j] - vst.ctr[j]) * m[6 + j];
      z /= k;
      return z > B.hi || z < B.lo;
    }
    function material() { return MATERIALS[st.material] || MATERIALS.standard; }
    // the look's light under the material: (ambient, key, head, specular), (rim, exponent)
    // (the material's lit balance while the model lighting pass runs this frame: st.msOn, set by msPrepare before the passes)
    // (with the key light's shadow on - 'full' lighting - the ambient x 0.8: the shadowed key carries more of the shape, and
    // the open faces stay as bright as before: 3J5P under Studio's soft studio, the 90th percentile of the model's pixels 171
    // before the lighting pass, 194 with it at the full ambient, 171 at 0.8)
    function light() { const L = look(), M0 = material(), M = st.msOn && M0.lit ? (st.keyOn ? Object.assign({}, M0.lit, {amb: 0.8 * M0.lit.amb}) : M0.lit) : M0; return [[L.lk[0] * M.amb, L.lk[1] * M.key, L.lk[2] * M.head, L.lk[3] * M.spec], [L.lk2[0] * M.rim, L.lk2[1]]]; }
    // the background: white for a saved image that asks for it, black under the Coot look, else the viewer's
    // the background as the scene's shaders take it: their output is raised to 1/1.1 (FS_COMP's display gamma), so the
    // colour given to them is bg^1.1 and the background drawn is the chosen colour exactly (volume.js sceneBg the same)
    function bgOf(lk, gamma = true) { return (vst.bgOut === 'white' ? [1, 1, 1] : look().bg || lk.bg).map(x => gamma ? Math.pow(Math.max(0, x), 1.1) : x); }
    // ------------------------------------------------------------------ the model lighting (FS_MSL; see VS_CAP_SH)
    // msOn: an enhanced target (quality auto / high / ultra), a GPU, a material with occlusion; the atlas of MS_N
    // directions (tiles of msTile px: 512, 256 on a low-end GPU) made again only when the model's shape changes; the key
    // light's map (keyTile px) when the lighting is 'full' with shadows, made again when the view turns. While the view
    // moves slowly (vst.coarse: the frame-time ladder) 16 of the directions and no key shadow.
    const MS_N = 64, MS_DIRS = G.shadowDirections(MS_N), MS_FLAT = new Float32Array(MS_DIRS.flat());
    const ms = {tex: null, fbo: null, S: 0, G: 8, key: '', lc: [0, 0, 0], lk: 1, ms: 0, at: -1e9, timer: 0, kTex: null, kFbo: null, kS: 0, kKey: '', kB: null, kMs: 0, builds: 0, keyBuilds: 0};
    // a low-end GPU: the viewer's own finding (volume.js lowEndHw / lowEnd: the frame-time ladder, exemplar-map-speed),
    // else the renderer's name (an integrated GPU, as volume.js tells it); the GPU's texture and renderbuffer limits
    const RENDERER = (() => { try { const e = gl.getExtension('WEBGL_debug_renderer_info'); return String(e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)); } catch (e) { return ''; } })();
    const lowEndName = /intel|iris|uhd graphics|hd graphics|integrated|mali|adreno|powervr/i.test(RENDERER);
    const lowEnd = () => !!(vst.lowEndHw || vst.lowEnd || (vst.lowEndHw === undefined && lowEndName));
    let texLim = 0;                                   // (read once: a round trip in Firefox)
    const texLimit = () => texLim || (texLim = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)));
    function msWanted() {
      return !!pMsl && lightSw && vst.graphics.quality !== 'fast' && material().ao > 0 && vst.graphics.ao > 0;
    }
    const keyWanted = () => !!pMsl && lightSw && vst.graphics.quality !== 'fast' && vst.light === 'full' && vst.graphics.shadow > 0;
    function depthAtlas(size) {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
      const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t, 0);
      gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!ok) { gl.deleteTexture(t); gl.deleteFramebuffer(f); return null; }
      return {t, f};
    }
    // the near cut of a residue in focus (scene(): focusNear) or a slab's two planes, in box units [n, w, lo]: a point p
    // is hidden when n . p > w or n . p < lo (-1e30: no far plane); null without one. The occlusion then depends on the
    // view: made again (throttled) as it turns. (The slab since rt-clip: before, its view kept the screen-space
    // occlusion - dotted contact-shadow arcs on cut sheets - while the traced picture removes what the slab cuts away)
    function msCut() {
      if (!vst.head) return null;
      const k = Math.max(...G.gridOf(vst.head).ext) / boxA(vst.head), m = mat3(vst.q), nrm = [m[6], m[7], m[8]];
      const nc = nrm[0] * vst.ctr[0] + nrm[1] * vst.ctr[1] + nrm[2] * vst.ctr[2];
      const B = clipBand(), focus = st.focused >= 0 && st.front_a < 40;
      // (a back plane alone keeps a focus's near cut, as the tiles and the tracer do)
      if (B) return [nrm[0], nrm[1], nrm[2], B.hi < Infinity ? B.hi * k + nc : focus ? st.front_a * k + nc : 1e9, B.lo > -Infinity ? B.lo * k + nc : -1e30];
      if (!focus) return null;
      return [nrm[0], nrm[1], nrm[2], st.front_a * k + nc, -1e30];
    }
    // the model's bounding sphere (box units) and what the occlusion depends on (the cut rounded: 0.02 in its normal,
    // half an A in its place)
    function msShape() {
      const hd = vst.head, c = msCut(), k = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      const cut = c ? c.slice(0, 3).map(x => Math.round(x / 0.02)).join(',') + ':' + Math.round(c[3] / (0.5 * k)) + ':' + (c[4] > -1e29 ? Math.round(c[4] / (0.5 * k)) : '-') : '-';
      // (shapeRev, not geoRev: new colours cast the same shadows. A selection with its context hidden leaves the ribbon and
      // the nucleotides out of msDraw; the instances are drawn apart)
      const hideRib = st.sel >= 0 && !G.contextOf(st.context).show ? 1 : 0;
      return [st.shapeRev, st.width, look().width, st.mode, st.xyzRev, String(hd.shape), hd.apix_file, hd.crop_start ? String(hd.crop_start) : '', cut, hideRib, instOn() ? instBuilt : '-'].join('|');
    }
    function msBounds() {
      const hd = vst.head, {s, o} = G.voxToBox(hd), lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = X[3 * i + k] * s[k] + o[k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
      if (!(lo[0] <= hi[0])) return null;
      const c = [0, 1, 2].map(k => 0.5 * (lo[k] + hi[k])), ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      let r = 0;
      for (let i = 0; i < n; i++) { let d = 0; for (let k = 0; k < 3; k++) d += (X[3 * i + k] * s[k] + o[k] - c[k]) ** 2; if (d > r) r = d; }
      return {c, r: Math.sqrt(r) + 4 * ka};                // (+ 4 A: radii, a ball's vdW radius, the ribbon's width)
    }
    // the drawn model's depth in light space (the bound target and viewport): ribbon, capsules, extra traces
    function msDraw(B, lc, lk) {
      const hd = vst.head, {s, o} = G.voxToBox(hd), rk = (1 / boxA(hd)) * Math.max(...G.gridOf(hd).ext), cx = G.contextOf(st.context);
      const cut = msCut() || [0, 0, 1, 1e9, -1e30];
      if (st.mode === 'ribbon' && (rib.ni || instOn()) && !(st.sel >= 0 && !cx.show)) {
        gl.useProgram(pMeshSh); const u = pMeshSh.U;
        gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o); gl.uniformMatrix3fv(u('lb'), false, B); gl.uniform3f(u('lc'), ...lc); gl.uniform1f(u('lk'), lk);
        gl.uniform4f(u('cut'), ...cut.slice(0, 4)); gl.uniform1f(u('cutLo'), cut[4]);
        gl.bindVertexArray(vaoMesh); gl.drawElements(gl.TRIANGLES, rib.ni, gl.UNSIGNED_INT, 0);
        if (st.ribCapN) { gl.bindVertexArray(vaoRibCap); gl.drawElements(gl.TRIANGLES, st.ribCapN, gl.UNSIGNED_INT, 0); }
        if (nuc && nuc.mesh.ni) { gl.bindVertexArray(vaoNuc); gl.drawElements(gl.TRIANGLES, nuc.mesh.ni, gl.UNSIGNED_INT, 0); }
        if (instOn() && pMeshShI) {                    // (the instances' depth in light space too)
          gl.useProgram(pMeshShI); const ui = pMeshShI.U;
          gl.uniform3f(ui('vs'), ...s); gl.uniform3f(ui('vo'), ...o); gl.uniformMatrix3fv(ui('lb'), false, B); gl.uniform3f(ui('lc'), ...lc); gl.uniform1f(ui('lk'), lk);
          gl.uniform4f(ui('cut'), ...cut.slice(0, 4)); gl.uniform1f(ui('cutLo'), cut[4]);
          drawInstances(pMeshShI);
        }
      }
      gl.useProgram(pCapSh); const u = pCapSh.U;
      gl.uniform3f(u('vs'), ...s); gl.uniform3f(u('vo'), ...o); gl.uniformMatrix3fv(u('lb'), false, B); gl.uniform3f(u('lc'), ...lc); gl.uniform1f(u('lk'), lk);
      gl.uniform1f(u('rk'), rk * st.width * look().width); gl.uniform4f(u('cut'), ...cut.slice(0, 4)); gl.uniform1f(u('cutLo'), cut[4]);
      if (caps.n) { gl.bindVertexArray(vaoCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, caps.n); }
      if (st.mode === 'ribbon' && nuc && nucCaps.n && !(st.sel >= 0 && !cx.show)) { gl.bindVertexArray(vaoNuCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, nucCaps.n); }
      if (extraCaps.n) { gl.uniform1f(u('rk'), rk); gl.bindVertexArray(vaoEx); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, extraCaps.n); }
      if (otherCaps.n) { gl.uniform1f(u('rk'), rk); gl.bindVertexArray(vaoOtCap); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, otherCaps.n); }
      if (others.n && pMeshSh) {                       // (other structures' ribbons in light space too)
        gl.useProgram(pMeshSh); const um = pMeshSh.U;
        gl.uniform3f(um('vs'), ...s); gl.uniform3f(um('vo'), ...o); gl.uniformMatrix3fv(um('lb'), false, B); gl.uniform3f(um('lc'), ...lc); gl.uniform1f(um('lk'), lk);
        gl.uniform4f(um('cut'), ...cut.slice(0, 4)); gl.uniform1f(um('cutLo'), cut[4]);
        gl.bindVertexArray(vaoOt); gl.drawArrays(gl.TRIANGLES, 0, others.n);
      }
      gl.bindVertexArray(null);
    }
    function msState(on) {
      gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST);
      if (on) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true); gl.clearDepth(1); }
    }
    // the occlusion atlas for the present shape (true: ready)
    function msBuild() {
      let S = lowEnd() ? 256 : 512;
      while (S > 64 && S * ms.G > texLimit()) S >>= 1;   // (the atlas within the GPU's texture / renderbuffer size)
      const key = msShape() + '|' + S;
      if (ms.tex && ms.key === key) return true;
      // a model that keeps changing (a refinement's stream, a pull, a morph) keeps the occlusion made at most 400 ms ago
      // (atoms move a little between updates) and gets its own once it rests or 400 ms have passed
      const t0 = performance.now();
      const exporting = !!vst.scale || !!vst.videoFrame || !!(viewer.raytrace && viewer.raytrace.exporting);
      if (ms.tex && ms.S === S && t0 - ms.at < 400 && !exporting) {   // (an export - a still, a movie's frame, a traced export -: exact)
        // (the redraw that makes the rest; never during a traced export - a redraw restarts its samples - and cleared by
        // any exact rebuild before it)
        clearTimeout(ms.timer); ms.timer = setTimeout(() => { ms.timer = 0; if (!st.dead && !(viewer.raytrace && viewer.raytrace.exporting)) viewer.redraw(); }, 420 - (t0 - ms.at));
        return true;
      }
      const b = msBounds(); if (!b) return false;
      if (!ms.tex || ms.S !== S) {
        if (ms.tex) { gl.deleteTexture(ms.tex); gl.deleteFramebuffer(ms.fbo); ms.tex = null; }
        const a = depthAtlas(S * ms.G); if (!a) return false;
        ms.tex = a.t; ms.fbo = a.f; ms.S = S;
      }
      ms.lc = b.c; ms.lk = 1 / b.r;
      gl.bindFramebuffer(gl.FRAMEBUFFER, ms.fbo); msState(true);
      gl.viewport(0, 0, S * ms.G, S * ms.G); gl.clear(gl.DEPTH_BUFFER_BIT);
      for (let k = 0; k < MS_N; k++) {
        gl.viewport((k % ms.G) * S, Math.floor(k / ms.G) * S, S, S);
        msDraw(G.lightBasis(MS_DIRS[k]), ms.lc, ms.lk);
      }
      ms.key = key; ms.ms = performance.now() - t0; ms.builds++; ms.at = performance.now();
      clearTimeout(ms.timer); ms.timer = 0;            // (made exactly: a rebuild still pending would only redraw)
      return true;
    }
    // the key light's shadow map for this turn of the view (world direction = the view's rotation x keyDir)
    function keyBuild() {
      let S = lowEnd() ? 1024 : 2048; const g = vst.graphics, q = vst.q;
      while (S > 256 && S > texLimit()) S >>= 1;
      const key = [ms.key, S, g.azimuth, g.elevation, q.map(x => x.toFixed(6))].join('|');
      if (ms.kTex && ms.kKey === key) return true;
      const t0 = performance.now();
      if (!ms.kTex || ms.kS !== S) {
        if (ms.kTex) { gl.deleteTexture(ms.kTex); gl.deleteFramebuffer(ms.kFbo); ms.kTex = null; }
        const a = depthAtlas(S); if (!a) return false;
        ms.kTex = a.t; ms.kFbo = a.f; ms.kS = S;
      }
      const az = g.azimuth * Math.PI / 180, el = g.elevation * Math.PI / 180, e = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
      const m = mat3(q), d = [0, 1, 2].map(i => m[i] * e[0] + m[3 + i] * e[1] + m[6 + i] * e[2]), L = Math.hypot(...d);
      ms.kB = G.lightBasis(d.map(x => x / L));
      gl.bindFramebuffer(gl.FRAMEBUFFER, ms.kFbo); msState(true);
      gl.viewport(0, 0, S, S); gl.clear(gl.DEPTH_BUFFER_BIT);
      msDraw(ms.kB, ms.lc, ms.lk);
      ms.kKey = key; ms.kMs = performance.now() - t0; ms.keyBuilds++;
      return true;
    }
    // before the frame's passes: the maps this frame needs (false: the lighting pass is off this frame)
    function msPrepare() {
      st.msOn = false; st.keyOn = false;
      if (!msWanted() && !keyWanted()) return false;
      // section, side by side: the screen-space occlusion of before (the section's tile draws every atom); a residue in
      // focus, a slab (rt-clip): their cut is in the maps (msCut)
      if (st.clip !== 'off' && st.clip !== 'slab' && st.clip !== 'planes') return false;
      try {
        if (!msBuild()) return false;
        st.msOn = msWanted();
        st.keyOn = keyWanted() && !vst.coarse && keyBuild();
      } catch (e) { console.warn('model lighting', e); pMsl = null; return false; }
      return st.msOn || st.keyOn;
    }
    // the lighting pass of one tile: the model target's colour -> tg.lit
    function msPass(tg, tile) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboLit);
      gl.viewport(tile.x, tile.y, tile.w, tile.h);
      gl.enable(gl.SCISSOR_TEST); gl.scissor(tile.x, tile.y, tile.w, tile.h);
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
      gl.useProgram(pMsl); const u = pMsl.U;
      const units = [[16, tg.col, 'mcol'], [17, tg.dep, 'mdep'], [18, tg.norm, 'mnorm'], [19, tg.share, 'mshare'], [20, ms.tex, 'msTex'], [21, st.keyOn ? ms.kTex : ms.tex, 'keyTex']];
      for (const [k, t, name] of units) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u(name), k); }
      gl.uniformMatrix3fv(u('rot'), false, mat3(vst.q)); gl.uniform3f(u('ctr'), ...vst.ctr); gl.uniform2f(u('pan'), vst.pan[0], vst.pan[1]);
      gl.uniform1f(u('dist'), eyeD()); gl.uniform1f(u('focal'), focalF()); gl.uniform1f(u('aspect'), tile.w / tile.h); gl.uniform4f(u('tile'), tile.x, tile.y, tile.w, tile.h);
      gl.uniform1f(u('zA'), ZA); gl.uniform1f(u('zB'), ZB);
      gl.uniform3fv(u('msDir'), MS_FLAT); gl.uniform1i(u('msG'), ms.G); gl.uniform1f(u('msS'), ms.S);
      gl.uniform1i(u('msN'), st.msOn ? (vst.coarse ? 16 : lowEnd() ? 32 : MS_N) : 0);   // (low-end: 32 of the 64)
      gl.uniform1i(u('msTaps'), vst.coarse || lowEnd() ? 1 : 2); gl.uniform1f(u('msBlur'), st.msBlur || 2.0);
      gl.uniform3f(u('lc'), ...ms.lc); gl.uniform1f(u('lk'), ms.lk);
      gl.uniform1f(u('msK'), Math.min(1, material().ao * vst.graphics.ao));
      gl.uniform1i(u('keyOn'), !!st.keyOn); gl.uniformMatrix3fv(u('keyB'), false, ms.kB || [1, 0, 0, 0, 1, 0, 0, 0, 1]);
      gl.uniform1f(u('keyS'), ms.kS || 1); gl.uniform1f(u('keyK'), Math.min(1, vst.graphics.shadow)); gl.uniform1i(u('msDebug'), st.msDebug | 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      for (const [k] of units) { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, null); }
      gl.disable(gl.SCISSOR_TEST);
    }
    function msFree() {
      clearTimeout(ms.timer);
      for (const t of [ms.tex, ms.kTex]) if (t) gl.deleteTexture(t);
      for (const f of [ms.fbo, ms.kFbo]) if (f) gl.deleteFramebuffer(f);
      ms.tex = ms.kTex = ms.fbo = ms.kFbo = null; ms.key = ms.kKey = '';
    }
    // per-pass times for profiling (window.celerisPassTimes = true, read with volume.js's st.passMs: gl.finish() after each
    // pass, ms in st.stats.passMs; off: prof stays null and nothing is waited for; scripts/studio_looks.py --passes).
    // SwiftShader, 6CVM (37k atoms) in EMD-7770 at 800 x 709 px: composite 8 - 14 s a whole frame (0.4 - 0.7 s with its
    // tiles kept), ribbon / sticks / lighting maps / lines < 1 ms each
    let prof = null;
    const pmark = k => { if (!prof) return; gl.finish(); const t = performance.now(); prof[k] = +((prof[k] || 0) + t - prof._t).toFixed(2); prof._t = t; };
    function scene(w, h) {
      if (st.dead || !vst.head || !vst.texV) return;
      prof = window.celerisPassTimes ? (gl.finish(), {_t: performance.now()}) : null;
      depthRange(eyeD());
      // a frame of the view's own size frees a target an export left that is larger (an export's 2x targets: ~40 bytes a
      // pixel, 320 MB at 8 M pixels - they stayed until a third size came)
      // (only a target no live frame ever used - an export's own size -, and larger than this frame's: never one the view
      // itself turns between, as the moving frames' smaller sizes)
      const exportFrame = !!vst.scale || !!vst.videoFrame;
      if (!exportFrame) for (const [key, t] of [...targets]) if (!t.usedLive && t.w * t.h > w * h) { freeTarget(t); targets.delete(key); }
      const target0 = gl.getParameter(gl.FRAMEBUFFER_BINDING), tg = target(w, h);    // (making a target changes the binding)
      if (!exportFrame) tg.usedLive = true;
      st.lineTarget = !!tg.fboL;                     // (a line layer could not be made at this size: no lines)
      if (!tg.fboL) st.lineTargetFail = w + 'x' + h;
      const hd = vst.head, bA = boxA(hd), k = Math.max(...G.gridOf(hd).ext) / bA;   // box units per A
      const d = (st.clip_anchor ? slabDepthA() : st.clip_depth_a) * k, th = st.clip_thick_a * k;
      const focusNear = st.focused >= 0 && st.front_a < 40 ? st.front_a * k : 1e6;    // a focused view: what is close to the eye out of the way
      let tiles;
      const full = {x: 0, y: 0, w, h};
      if (st.clip === 'beside') {
        const w1 = Math.floor(w / 2);
        tiles = [{x: 0, y: 0, w: w1, h, clipm: 1, near: d, far: -1e6, plane: 0},
                 {x: w1, y: 0, w: w - w1, h, clipm: 2, near: d + th / 2, far: d, plane: d, section: true}];
      } else if (st.clip === 'slab' || st.clip === 'planes') {
        // (the band's planes; an open side as no clip there - planes with only a back one: no cut face, a focus's near cut)
        const B = clipBand() || {hi: Infinity, lo: -Infinity}, open = !(B.hi < Infinity);
        tiles = [Object.assign({clipm: open ? (st.focused >= 0 ? 3 : 0) : 1, near: open ? focusNear : B.hi * k, far: B.lo > -Infinity ? B.lo * k : -1e6, plane: 0}, full)];
      }
      else if (st.clip === 'section') tiles = [Object.assign({clipm: 2, near: d + th / 2, far: d, plane: d, section: true}, full)];
      else tiles = [Object.assign({clipm: st.focused >= 0 ? 3 : 0, near: focusNear, far: -1e6, plane: 0}, full)];
      st.tiles = tiles;
      pmark('targets');
      const lightOn = !!tg.fboLit && msPrepare();      // (the model lighting's maps first: they bind their own targets)
      if (!lightOn) st.msOn = st.keyOn = false;
      pmark('lighting_maps');
      autoLines(tiles);                              // (after the line target and the tiles: made only when drawn)
      pmark('auto_lines');
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
      gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const tl of tiles) modelPass(tg, tl, tl.near, tl.far, !!tl.section);
      gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
      if (lightOn) for (const tl of tiles) msPass(tg, tl);
      pmark('model_lighting');
      tg.litNow = lightOn;
      const aa = !software && vst.graphics.quality === 'fast';    // FXAA still and moving (other qualities: the screen pass's)
      // the composite: into the kept-pixel targets once a target has them (then copied / smoothed onto the picture), else
      // as before. A tile keeps the pixels of the frame before when its key (the uniforms, the 3D textures' writes, the
      // tile) is that frame's; not for a solid map under full lighting (its contact shadows read the model's depth at
      // other pixels). Only while frames repeat the one before (the extra outputs and the copy cost 15 - 20 % of a frame
      // that marches the map: ANGLE on an RTX 5080), never while the view turns
      const kp = !vst.moving && tg.lastSame && tg.kp, cur = kp && kp[tg.kpi], prev = kp && kp[1 - tg.kpi], keys = [];
      // (vst.wantFull: volume.js asks for a whole frame now and then while a stream is reduced - its time lets the ladder climb back)
      const keepOk = !!kp && tg.kpOk && !(vst.light === 'full' && st.surface === 'solid') && !st.noKeep && !vst.wantFull;
      gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, prev ? prev.col : tg.col);
      gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_2D, prev ? prev.key : null);
      const fbComp = kp ? cur.fbo : aa ? tg.fboC : target0;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbComp);
      // the composite's fades (FS_COMP oaux) into the scene target's aux texture (volume.js sceneAux; FS_POST fadeOutline:
      // an outline fades as the surface it outlines) - only while something can be faded (the depth cue, or a residue in
      // focus with a context that fades): else no extra output, the picture as before
      const cxF = G.contextOf(st.context);
      const fadeOn = !!vst.sceneAux && (fbComp !== target0 || target0 === vst.fbo)
        && (fogRange()[2] > 0 || (st.sel >= 0 && (cxF.desat > 0 || cxF.bg > 0 || contextFog(cxF)[2] > 0)));
      const slot = kp ? 2 : 1, CA = gl.COLOR_ATTACHMENT0;
      if (fbComp !== target0) {                      // (a target of ours: the aux attached while wanted, detached after)
        const want = fadeOn ? vst.sceneAux : null;
        if (fbComp.celerisAux !== want) { gl.framebufferTexture2D(gl.FRAMEBUFFER, CA + slot, gl.TEXTURE_2D, want, 0); fbComp.celerisAux = want; }
      }
      if (fadeOn) gl.drawBuffers(kp ? [CA, CA + 1, CA + 2] : [CA, CA + 1]);
      else if (kp) gl.drawBuffers([CA, CA + 1]);
      st.keptTiles = 0;
      tiles.forEach((tl, i) => {
        const K = [gl.celerisTex3d, tl.x, tl.y, tl.w, tl.h];
        compositePass(tg, tl, tl.clipm, tl.near, tl.far, tl.plane, K, () => {
          keys[i] = K.join(',');
          const keep = keepOk && keys[i] === (tg.lastKeys || [])[i];
          if (keep) st.keptTiles++;
          return keep;
        }, !!kp);
      });
      if (fadeOn) gl.drawBuffers(kp ? [CA, CA + 1] : [CA]);   // (volume.js's target: its own passes write colour only)
      vst.sceneAuxOn = fadeOn;
      pmark('composite');
      if (kp || aa) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, target0);
        gl.viewport(0, 0, w, h);
        const pr = aa ? pAA : pCopy;
        gl.useProgram(pr); gl.uniform1i(pr.U('src'), 9);
        gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, kp ? cur.col : tg.comp);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      for (const u of [14, 15]) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, null); }
      const same = !!tg.lastKeys && tg.lastKeys.length === keys.length && keys.every((k, i) => k === tg.lastKeys[i]);
      if (kp) { tg.kpi = 1 - tg.kpi; tg.kpOk = true; } else if (tg.kp) tg.kpOk = false; else if (same && !vst.rtWaiting) keptTargets(tg);   // (none for the frames that wait for the tracer: volume.js)
      tg.lastKeys = keys; tg.lastSame = same;
      vst.partialFrame = st.keptTiles > 0;           // (volume.js motionStep: a kept frame's time is not a whole frame's)
      // (no line target at this size: no layer at all - its passes would draw into the default framebuffer)
      const selOn = selOutlineOn(exportFrame);
      if (tg.fboL && (selOn || tiles.some(tl => linesOn(tl.clipm) || layersOn(tl.clipm)))) {   // Coot's mesh over the picture, occluded by the model's depth
        const lt = tiles.find(tl => linesOn(tl.clipm));
        tg.front = lt ? frontDepth(w, h, lt) : null;
        gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fboL);                   // its own layer, nearest line on top ...
        gl.viewport(0, 0, w, h); gl.depthMask(true);
        gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); gl.clearBufferfv(gl.COLOR, 1, [1, 1, 1, 1]); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
        for (const tl of tiles) if (linesOn(tl.clipm) || layersOn(tl.clipm)) linePass(tg, tl, tl.near, tl.far);
        if (selOn) selOutlinePass(tg);
        gl.bindFramebuffer(gl.FRAMEBUFFER, target0);                   // ... laid over the picture by the screen pass
        gl.viewport(0, 0, w, h);                                       // (volume.js FS_POST: regular or traced alike)
        vst.lineTex = tg.lcol; vst.lineDepth = tg.lz;
      } else { vst.lineTex = null; vst.lineDepth = null; st.linesDrawn = []; }
      // (a frame that should show the map's lines - the mesh surface, not hidden, a tile that draws lines, the page's lines
      // not on their way nor held back by a level drag - volume.js meshSettle -, the lines possible: not over the budget in
      // the grid contours - but drew none made under the page's setting now: the ray-marched mesh instead; counted, never
      // expected - autoRejected)
      if (st.surface === 'mesh' && !st.mapHidden && st.lineTarget !== false && !st.lines.coming && autoOk() && tiles.some(tl => tl.clipm !== 2)
        && !(window.CelerisVolume.meshSettle && window.CelerisVolume.meshSettle(vst.levelLive || 0, performance.now()) > 0 && !st.lines.ok)
        && !(st.auto.over && st.auto.sty === 'grid' && !st.lines.ok)) {
        const set = window.CelerisMapMesh && window.CelerisMapMesh.style ? window.CelerisMapMesh.style() : undefined;
        if (!(st.linesDrawn || []).some(d => d.id === '__main' && (set === undefined || d.setting === undefined || d.setting === set))) st.autoRejected = (st.autoRejected || 0) + 1;
      }
      gl.depthMask(true);
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE10); gl.bindTexture(gl.TEXTURE_2D, null);
      st.lastTarget = tg;
      if (prof) { pmark('copy_and_lines'); delete prof._t; st.stats.passMs = prof; prof = null; }
    }
    // ------------------------------------------------------------------ ray tracing: the map and the model as one scene
    // (volume.js's progressive ray tracer through viewer.sceneTracer; FS_TRACE). The model as drawn now - capsules (sticks,
    // trace, lone atoms as spheres, the extra traces), the ribbon's triangles and its caps, the colours with the context's
    // grey - goes into a BVH (modelgeom traceScene) when a traced frame first needs it after a change; two float textures.
    let texBN = null, texBP = null, bvhKey = '', bvhHead = null, bvh = null;
    const traceStats = {build_ms: 0, upload_ms: 0, primitives: 0, nodes: 0, depth: 0, capsules: 0, triangles: 0};
    function traceInput() {
      const hd = vst.head, {s, o} = G.voxToBox(hd), rk = Math.max(...G.gridOf(hd).ext) / boxA(hd);
      const cx = G.contextOf(st.context), on = st.sel >= 0, bg = (look().bg ? look().bg.map(x => x / 255) : vst.look.bg);
      const pack = (r, g, b) => (r << 16) | (g << 8) | b;
      const tint = (r, g, b, ctx) => {                 // the context's grey and its share of the background (FS_COMP's ctxs)
        if (!ctx || !on) return pack(r, g, b);
        const y = 0.299 * r + 0.587 * g + 0.114 * b, k = cx.desat, kb = cx.bg;
        const f = (c, B) => Math.max(0, Math.min(255, Math.round(((1 - k) * c + k * y) * (1 - kb) + kb * 255 * B)));
        return pack(f(r, bg[0]), f(g, bg[1]), f(b, bg[2]));
      };
      const nucOn = st.mode === 'ribbon' && nuc && !(on && !cx.show);
      const lists = [[caps, rk * st.width * look().width], [nucOn ? nucCaps : null, rk * st.width * look().width], [extraCaps, rk], [otherCaps, rk]].filter(([c]) => c && c.n && c.geo && c.col);
      const nc = lists.reduce((a, [c]) => a + c.n, 0), capsBox = new Float32Array(7 * nc), capCol = new Uint32Array(2 * nc);
      const M = st.resMat, capMat = M ? new Float32Array(nc) : null, mOf = r => (r >= 0 && r < M.length ? M[r] : 0);
      let k = 0;
      for (const [c, K] of lists) for (let j = 0; j < c.n; j++, k++) {
        const g = c.geo, q = 9 * j;
        if (M && (c === caps || c === nucCaps)) capMat[k] = mOf(Math.round(g[q + 7]));
        for (let a = 0; a < 3; a++) { capsBox[7 * k + a] = g[q + a] * s[a] + o[a]; capsBox[7 * k + 3 + a] = g[q + 3 + a] * s[a] + o[a]; }
        capsBox[7 * k + 6] = g[q + 6] * K;
        const C = c.col, e = 8 * j;
        capCol[2 * k] = tint(C[e], C[e + 1], C[e + 2], C[e + 3] < 96); capCol[2 * k + 1] = tint(C[e + 4], C[e + 5], C[e + 6], C[e + 7] < 96);
      }
      // the ribbon: its triangles whose last vertex is shown (FS_MESH's flat vh), and the caps at the cuts
      const tri = [];
      if (st.mode === 'ribbon' && rib.ni && st.ribCol && !(on && !cx.show)) {
        const A = st.ribCol, I = rib.idx;
        for (let i = 0; i + 2 < rib.ni; i += 3) if (A[4 * I[i + 2] + 3] >= 128) tri.push(I[i], I[i + 1], I[i + 2]);
        const Ic = st.ribCapIdx || [];
        for (let i = 0; i + 2 < st.ribCapN; i += 3) if (A[4 * Ic[i + 2] + 3] >= 128) tri.push(Ic[i], Ic[i + 1], Ic[i + 2]);
      }
      // the nucleotides' mesh: its shown triangles (alpha of their last vertex, as drawn)
      const ntri = [], NM = nucOn && nuc.mesh.ni && st.nucCol ? nuc.mesh : null, NA = st.nucCol;
      if (NM) for (let i = 0; i + 2 < NM.ni; i += 3) if (NA[4 * NM.idx[i + 2] + 3] >= 128) ntri.push(NM.idx[i], NM.idx[i + 1], NM.idx[i + 2]);
      const nn = ntri.length / 3, no = others.n / 3;
      const nr = tri.length / 3, ns = shapes.n / 3, nt = nr + ns + nn + no, P = st.ribPos || rib.pos, Nn = st.ribNrm || rib.nrm, A = st.ribCol;
      const tris = new Float32Array(9 * nt), triNrm = new Float32Array(9 * nt), triCol = new Uint32Array(3 * nt);
      const triMat = M ? new Float32Array(nt) : null;
      if (M) for (let t = 0; t < nr; t++) triMat[t] = mOf(Math.round(rib.res[tri[3 * t + 2]]));
      if (M) for (let t = 0; t < ns; t++) triMat[nr + t] = mOf(Math.round(shapes.res[3 * t]));
      const dim = on && cx.dim ? look().dim : 1;
      for (let i = 0; i < 3 * nr; i++) {
        const v = tri[i];
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = P[3 * v + a] * s[a] + o[a]; triNrm[3 * i + a] = Nn[3 * v + a] / s[a]; }
        triCol[i] = tint(Math.round(A[4 * v] * dim), Math.round(A[4 * v + 1] * dim), Math.round(A[4 * v + 2] * dim), on);
      }
      for (let k = 0; k < 3 * ns; k++) {               // (the page's shapes, as the ribbon's triangles)
        const i = 3 * nr + k, SP = shapes.pos, SN = shapes.nrm, SC = shapes.col;
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = SP[3 * k + a] * s[a] + o[a]; triNrm[3 * i + a] = SN[3 * k + a] / s[a]; }
        triCol[i] = tint(SC[4 * k], SC[4 * k + 1], SC[4 * k + 2], false);
      }
      for (let k = 0; k < 3 * nn; k++) {               // (the nucleotides' slabs, as the ribbon's triangles: the context's grey too)
        const i = 3 * (nr + ns) + k, v = ntri[k], NP = NM.pos, NN = NM.nrm;
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = NP[3 * v + a] * s[a] + o[a]; triNrm[3 * i + a] = NN[3 * v + a] / s[a]; }
        triCol[i] = tint(Math.round(NA[4 * v] * dim), Math.round(NA[4 * v + 1] * dim), Math.round(NA[4 * v + 2] * dim), on);
      }
      if (M) for (let t = 0; t < nn; t++) triMat[nr + ns + t] = mOf(Math.round(NM.res[ntri[3 * t + 2]]));
      for (let k = 0; k < 3 * no; k++) {               // (other structures' ribbons: setOthers)
        const i = 3 * (nr + ns + nn) + k, OP = others.pos, ON = others.nrm, OC = others.col;
        for (let a = 0; a < 3; a++) { tris[3 * i + a] = OP[3 * k + a] * s[a] + o[a]; triNrm[3 * i + a] = ON[3 * k + a] / s[a]; }
        triCol[i] = tint(OC[4 * k], OC[4 * k + 1], OC[4 * k + 2], false);
      }
      traceStats.capsules = nc; traceStats.triangles = nt;
      // the instances: traced expanded (every copy's triangles moved; the tracer's BVH has no instance level)
      if (instOn() && st.mode === 'ribbon' && !(on && !cx.show)) {
        const t0 = performance.now(), RC = rcData;
        let ni = 0;
        for (const t of tmpl) if (t && t.count) for (const c of t.copies) for (let i = 0; i + 2 < t.ni; i += 3) if (RC[4 * (Math.round(t.rib.res[t.rib.idx[i + 2]]) + c.dres) + 3] >= 128) ni++;
        const T2 = new Float32Array(9 * (nt + ni)), N2 = new Float32Array(9 * (nt + ni)), C2 = new Uint32Array(3 * (nt + ni)), M2 = M ? new Float32Array(nt + ni) : null;
        T2.set(tris); N2.set(triNrm); C2.set(triCol); if (M2) M2.set(triMat);
        let q = nt;
        const colAt = (r, v, t) => { let c0 = RC[4 * r], c1 = RC[4 * r + 1], c2 = RC[4 * r + 2]; const w = t.md[2 * v + 1];
          if (w > 0) { const r2 = r + Math.round(t.md[2 * v]); c0 = Math.round(c0 + (RC[4 * r2] - c0) * w); c1 = Math.round(c1 + (RC[4 * r2 + 1] - c1) * w); c2 = Math.round(c2 + (RC[4 * r2 + 2] - c2) * w); }
          return tint(Math.round(c0 * dim), Math.round(c1 * dim), Math.round(c2 * dim), on); };
        for (const t of tmpl) if (t && t.count) {
          const P_ = t.rib.pos, N_ = t.rib.nrm, I_ = t.rib.idx, Rr = t.rib.res;
          for (const c of t.copies) {
            const m = c.m;
            for (let i = 0; i + 2 < t.ni; i += 3) {
              const rl = Math.round(Rr[I_[i + 2]]) + c.dres; if (RC[4 * rl + 3] < 128) continue;
              for (let j = 0; j < 3; j++) {
                const v = I_[i + j], x = P_[3 * v], y = P_[3 * v + 1], z = P_[3 * v + 2], nx = N_[3 * v], ny = N_[3 * v + 1], nz = N_[3 * v + 2], e = 3 * q + j;
                const px = m[0] * x + m[1] * y + m[2] * z + m[3], py = m[4] * x + m[5] * y + m[6] * z + m[7], pz = m[8] * x + m[9] * y + m[10] * z + m[11];
                T2[3 * e] = px * s[0] + o[0]; T2[3 * e + 1] = py * s[1] + o[1]; T2[3 * e + 2] = pz * s[2] + o[2];
                N2[3 * e] = (m[0] * nx + m[1] * ny + m[2] * nz) / s[0]; N2[3 * e + 1] = (m[4] * nx + m[5] * ny + m[6] * nz) / s[1]; N2[3 * e + 2] = (m[8] * nx + m[9] * ny + m[10] * nz) / s[2];
                C2[e] = colAt(Math.round(Rr[v]) + c.dres, v, t);
              }
              if (M2) M2[q] = mOf(rl);
              q++;
            }
          }
        }
        traceStats.triangles = nt + ni; traceStats.instances_expanded = ni; traceStats.instances_ms = +(performance.now() - t0).toFixed(1);
        return {caps: capsBox, capCol, tris: T2, triNrm: N2, triCol: C2, capMat, triMat: M2};
      }
      return {caps: capsBox, capCol, tris, triNrm, triCol, capMat, triMat};
    }
    function traceTexture(t, data, rows) {
      gl.activeTexture(gl.TEXTURE14);
      if (!t) {
        t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
        for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
        for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      } else gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, G.TRACE_W, rows, 0, gl.RGBA, gl.FLOAT, data);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      return t;
    }
    let pendKey = '', pendAt = 0, pendTimer = 0;
    function ensureBvh() {
      // (the tracer's colours also hold the selection's context - its grey and share of the background: traceInput's tint)
      const lk = look(), bg = lk.bg || vst.look.bg;
      const key = [st.geoRev, st.width, st.look, st.matRev || 0, st.sel >= 0 ? 1 : 0, st.context || '', bg ? String(bg) : '', instOn() ? instBuilt : '-'].join('|');
      if (texBN && key === bvhKey && bvhHead === vst.head) return true;
      // a model that keeps changing (a morph playing, a live refinement) is built once it rests for 250 ms: meanwhile the
      // regular renderer draws it
      const now = performance.now();
      if (key !== pendKey) { pendKey = key; pendAt = now; }
      if (texBN && now - pendAt < 250 && !st.eagerBvh) {      // (eagerTrace: a movie's frames - each built at once)
        clearTimeout(pendTimer); pendTimer = setTimeout(() => { if (!st.dead) viewer.redraw(); }, 260);
        return false;
      }
      const t0 = performance.now(), inp = traceInput(), shape = G.traceShapeKey(inp);
      // the same shapes in other colours (a colour scheme, a selection's grey, a material): the BVH of before, its
      // primitives packed again in its leaf order (a ribosome's 1.03 M primitives: the build ~0.9 s, a repack ~0.1 s)
      if (texBN && bvh && bvh.shape === shape && bvhHead === vst.head) {
        const prims = G.tracePack(inp, bvh.order), t1 = performance.now();
        texBP = traceTexture(texBP, prims, bvh.rowsP);
        Object.assign(traceStats, {build_ms: t1 - t0, bvh_ms: 0, upload_ms: performance.now() - t1, recoloured: (traceStats.recoloured || 0) + 1});
        bvhKey = key;
        return true;
      }
      const S = G.traceScene(inp), t1 = performance.now();
      const maxRows = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      if (S.rowsP > maxRows || S.rowsN > maxRows) throw new Error(`the model is too large for ray tracing (${S.n} primitives)`);
      texBN = traceTexture(texBN, S.nodes, S.rowsN); texBP = traceTexture(texBP, S.prims, S.rowsP);
      Object.assign(traceStats, {build_ms: t1 - t0, bvh_ms: S.ms, upload_ms: performance.now() - t1, primitives: S.n, nodes: S.m, depth: S.depth, builds: (traceStats.builds || 0) + 1});
      bvh = {shape, order: S.order, rowsP: S.rowsP};
      bvhKey = key; bvhHead = vst.head;
      return true;
    }
    const tracer = {
      prog: null, failed: '',
      source: o => FS_TRACE(!!(o && o.volumetric), !!(o && o.specks)),
      volumetric: true,                                // (a VOLUMETRIC variant: volume.js compiles it when a medium is on)
      // what keeps the interactive renderer: the section and side-by-side views (a plane of greys, two tiles). The slab
      // and a residue in focus are traced (otherwise the view would stay with the regular renderer without saying so)
      reason() {
        if (st.dead) return 'The model view is closed.';
        if (st.clip === 'section' || st.clip === 'beside') return 'Section and side-by-side views use the regular renderer.';
        return '';
      },
      // the clip of the traced scene (volume.js rayClip, RAY_GLSL rtClip*), the regular picture's (scene(): tiles): the
      // slab - only what lies between its planes, for every ray; the cut faces of a solid map (FS_COMP clipm 1), the
      // sticks (FS_CAP) and the ribbon (FS_MESH capR) closed - or a residue in focus: its near plane (clipm 3: the map left
      // open, as FS_COMP; sticks and ribbon closed). R: the view's rotation; depths along its third column (to the viewer)
      clip(R) {
        const hd = vst.head; if (!hd) return null;
        const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), n = [R[6], R[7], R[8]];
        const B = clipBand(), focus = st.focused >= 0 && st.front_a < 40;
        if (B && B.hi < Infinity) return {m: 15, n, d: [B.lo > -Infinity ? B.lo * k : -1e30, B.hi * k]};
        // (a back plane alone: no cap is entered through it; a focus's near plane with it, as the regular tiles)
        if (B) return {m: focus ? 13 : 1, n, d: [B.lo * k, focus ? st.front_a * k : 1e30]};
        if ((st.clip === 'off' || st.clip === 'planes') && focus) return {m: 13, n, d: [-1e30, st.front_a * k]};
        return null;
      },
      stochastic: () => st.surface !== 'solid' && !['key_dome', 'classic'].includes(vst.graphics.rtLights),        // (see-through surfaces: outlines from the regular picture's depth)
      stats: () => ({...traceStats}),                // (volume.js's start-up timeline: the BVH build and upload)
      note() {
        const notes = [];
        if (st.mode === 'off') notes.push('the model is hidden');
        return notes.length ? notes.join('; ').replace(/^./, c => c.toUpperCase()) + '.' : '';
      },
      bind(pr, {software: sw}) {
        if (!vst.head || !vst.texV || !ensureBvh()) return false;
        const u = pr.U, hd = vst.head, m = Math.max(...hd.shape);
        gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, texBN);
        gl.activeTexture(gl.TEXTURE14); gl.bindTexture(gl.TEXTURE_2D, texBP);
        gl.uniform1i(u('bvhN'), 13); gl.uniform1i(u('bvhP'), 14); gl.uniform1i(u('modelOn'), traceStats.primitives > 0);
        gl.activeTexture(gl.TEXTURE11); gl.bindTexture(gl.TEXTURE_3D, (st.zoneOn && texZ) || dummyZ);
        gl.uniform1i(u('zw'), 11); gl.uniform1i(u('useZone'), st.zoneOn && !!texZ);
        scolUniforms(u);                               // (unit 12)
        sopUniforms(u);                                // (unit 16)
        ovsUniforms(u);                                // (unit 17)
        gl.uniform1f(u('zero'), Math.min(1, Math.max(0, -hd.min / (hd.max - hd.min))));
        const R = (st.surface === 'mesh' || st.centreSphere) && st.mapRadius > 0 ? st.mapRadius / (hd.apix || hd.apix_file || 1) / m : 0;
        gl.uniform4f(u('msph'), ...sphereCentre(), st.mapHidden || linesOn(0) ? 1e-9 : R);     // (hidden or a mesh of lines - laid over the traced picture: not traced)
        gl.uniform4f(u('vSph'), ...sphereCentre(), R);                // (the volumetric variant's cloud: the map radius too; no uniform otherwise)
        if (st.mapHidden) gl.uniform1i(u('vCloud'), 0);              // (a hidden map - a model-only scene's - makes no cloud)
        gl.uniform3f(u('fogz'), ...fogRange());
        gl.uniform2f(u('mapMat'), ...(st.mapMat || [-1, -1]));
        if (st.smat && st.smat.key !== smatKey()) buildSmat();       // (the atoms or the volume changed)
        gl.activeTexture(gl.TEXTURE15); gl.bindTexture(gl.TEXTURE_3D, (st.smat && st.smat.tex) || dummyS);
        gl.uniform1i(u('smat'), 15); gl.uniform1i(u('useSmat'), !!(st.smat && st.smat.tex)); gl.uniform3f(u('smq'), ...((st.smat && st.smat.sq) || [1, 1, 1]));
        // (the classic look is the tracer as it was: the map opaque at its level)
        const classic = ['key_dome', 'classic'].includes(vst.graphics.rtLights);
        gl.uniform1i(u('mesh'), st.surface === 'mesh' && !classic ? 1 : 0);
        gl.uniform1i(u('mFront'), vst.graphics.meshLayers === 'front' && st.clip !== 'beside'); gl.uniform1f(u('mFrontB'), 1.5 / m); gl.uniform1f(u('mapAlphaM'), st.surface === 'transparent' && !classic ? Math.max(0.1, 1 - st.transparency) : 1);
        { const vox = hd.apix || hd.apix_file || 1; gl.uniform1f(u('meshStepT'), Math.max(1, Math.round(1.0 / vox))); }   // (a line about every A, as FS_COMP)
        const rk = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        gl.uniform1f(u('epsM'), Math.max(1e-6, 0.03 * rk * st.width * look().width));
        gl.uniform1f(u('ribCapT'), ribCapR(hd));                       // (the ribbon's cut faces: FS_MESH's capR)
        const occOn = !!vst.texO && vst.oIso >= 0;
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_3D, vst.texO || dummyZ);
        gl.uniform1i(u('occ'), 3);
        gl.uniform1i(u('skip'), occOn && vst.iso >= vst.oIso && !vst.noSkip && !!vst.skipChecked && !sw);   // (checked: volume.js checkSkip)
        gl.uniform1f(u('skipLod'), Math.log2(16 / vst.of)); gl.uniform1f(u('skipD'), 7 / m);
        return true;
      },
    };
    // ------------------------------------------------------------------ labels (a 2D canvas over the view)
    const host = mapCanvas.parentElement;
    const cv = document.createElement('canvas');
    cv.className = 'mv-labels'; cv.setAttribute('aria-hidden', 'true'); cv.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
    host.appendChild(cv);
    const ctx = cv.getContext('2d');
    function project(x, y, z) {                     // map-file voxel -> CSS px in the first tile, view depth
      const hd = viewer.head, cam = viewer.camera(); if (!hd || !cam) return null;
      const {s, o} = G.voxToBox(hd), r = cam.rot, c = cam.ctr;
      const px = x * s[0] + o[0] - c[0], py = y * s[1] + o[1] - c[1], pz = z * s[2] + o[2] - c[2];
      const c0 = r[0] * px + r[1] * py + r[2] * pz, c1 = r[3] * px + r[4] * py + r[5] * pz, c2 = r[6] * px + r[7] * py + r[8] * pz;
      const dz = cam.dist - c2; if (dz <= 1e-4) return null;
      const W = cv.clientWidth, H = cv.clientHeight, tw = st.clip === 'beside' ? W / 2 : W, asp = tw / Math.max(H, 1);
      const F = cam.focal || 1.8, ux = (c0 + cam.pan[0]) * F / (dz * asp), uy = (c1 + cam.pan[1]) * F / dz;
      return {x: (ux + 1) / 2 * tw, y: (1 - uy) / 2 * H, z: dz};
    }
    const residueAt = r => { const c = [0, 0, 0]; let k = 0; for (let a = by.start[r]; a < by.start[r + 1]; a++) { const i = by.order[a]; c[0] += X[3 * i]; c[1] += X[3 * i + 1]; c[2] += X[3 * i + 2]; k++; } return k ? c.map(v => v / k) : null; };
    const pill = (txt, x, y, col = '#ffffff') => {
      if (vst.hideLabels) return;                    // (labels hidden: Shift + V, volume.js setLabels - in exports too)
      ctx.font = '600 12px system-ui, sans-serif'; ctx.textBaseline = 'middle';
      const w = ctx.measureText(txt).width + 10, W = cv.clientWidth, H = cv.clientHeight;
      const lx = Math.max(2, Math.min(W - w - 2, x)), ly = Math.max(12, Math.min(H - 12, y));
      ctx.fillStyle = 'rgba(0,0,0,0.65)'; ctx.fillRect(lx, ly - 10, w, 20);
      ctx.fillStyle = col; ctx.fillText(txt, lx + 5, ly);
    };
    function labels() {
      if (st.dead) return;
      if (!document.contains(cv)) { api.dispose(); return; }
      const dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
      if (st.zone.on && viewer.head !== st.zoneHead) applyZoneSoon();    // a new payload (dust, load size)
      if (st.sel >= 0) {
        const c = residueAt(st.sel), p = c && project(c[0], c[1], c[2]);
        if (p) pill(String((R.key || [])[st.sel] || '').replace(/:/g, ' '), p.x + 14, p.y - 14);
      }
      if ((st.marks || []).length) {               // pinned atoms, water sites (modeledit.js): a ring - faded by the view's fog
        const fr = fogRange(), cam = viewer.camera(), hd = viewer.head;   // like the atoms, smaller further away, dimmed
        const cxm = G.contextOf(st.context), dimF = st.sel >= 0 && cxm.dim ? look().dim : 1;   // outside the map sphere
        const vb = hd ? G.voxToBox(hd) : null, ka = hd ? Math.max(...G.gridOf(hd).ext) / boxA(hd) : 1;
        const sc = st.mapRadius > 0 && dimF < 1 && hd ? sphereCentre() : null;
        for (const mk of st.marks) {
          const P = mk.xyz || (mk.atom < n ? [X[3 * mk.atom], X[3 * mk.atom + 1], X[3 * mk.atom + 2]] : null), p = P && project(P[0], P[1], P[2]); if (!p) continue;
          let a = 1 - G.fogAt(fr, p.z);
          if (sc && vb) { const d = Math.hypot(...[0, 1, 2].map(k => P[k] * vb.s[k] + vb.o[k] - sc[k])) / ka; if (d > st.mapRadius) a *= dimF; }
          if (mk.on) a = Math.max(a, 0.9);                              // (the one being looked at)
          if (a < 0.06) continue;
          const rr = (mk.on ? 9 : 6) * Math.max(0.45, Math.min(1.8, cam ? cam.dist / p.z : 1));
          ctx.globalAlpha = a; ctx.strokeStyle = mk.color || '#ffd23f'; ctx.lineWidth = mk.on ? 3 : 2;
          ctx.beginPath(); ctx.arc(p.x, p.y, rr, 0, 2 * Math.PI); ctx.stroke();
          if (mk.label) pill(mk.label, p.x + 8, p.y - 8, mk.color || '#ffd23f');
        }
        ctx.globalAlpha = 1;
      }
      validationMarkers();
      if (st.tug) {                                 // the tug: the atom to the pointer
        const a = st.tug.atom, p = project(X[3 * a], X[3 * a + 1], X[3 * a + 2]);
        if (p) { ctx.strokeStyle = '#ff5ad1'; ctx.lineWidth = 2; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(st.tug.x, st.tug.y); ctx.stroke(); ctx.setLineDash([]);
          ctx.fillStyle = '#ff5ad1'; ctx.beginPath(); ctx.arc(st.tug.x, st.tug.y, 4, 0, 2 * Math.PI); ctx.fill(); }
      }
      if (st.hover >= 0 && st.hover !== st.sel) pill(String((R.key || [])[st.hover] || '').replace(/:/g, ' '), st.hoverXY[0] + 12, st.hoverXY[1] - 12, '#ffe9a8');
      for (const e of st.extra || []) {
        const P = e.xyz || [];
        if (e.label && P.length >= 3 && P[0] != null) { const p = project(P[0], P[1], P[2]); if (p) pill(e.label, p.x + 6, p.y, e.color || '#ffffff'); }
      }
      overlays();
      if (opts.onFrame) opts.onFrame();
    }
    // validation markers (modelmarkers.py via the page, the kinds of Croll 2018 and Emsley et al. 2010; each kind switched by the page: keys 1 2 3):
    // cis peptides as their filled peptide plane (red, green before a proline, orange twisted), Ramachandran outliers as a
    // red disc at the CA and allowed residues as a small yellow ring, rotamer outliers as a magenta ring at the side chain's
    // centre; faded by the view's fog like the atoms, at the atoms as drawn (they follow a live refinement)
    const MK = {cis: '#ff4040', cisPro: '#3fd16b', twisted: '#ff9b3d', ramaOut: '#ff3b3b', ramaAllowed: '#ffd23f', rot: '#ff4fd8'};
    function validationMarkers() {
      const M = st.vmarks, on = st.vshow; if (!M || M.n_atoms !== n) return;
      const fr = fogRange(), at = a => project(X[3 * a], X[3 * a + 1], X[3 * a + 2]);
      const alpha = z => 1 - G.fogAt(fr, z);
      if (on.cis) for (const c of M.cis || []) {
        const P = c.atoms.map(at); if (P.some(p => !p)) continue;
        const a = alpha(P.reduce((s_, p) => s_ + p.z, 0) / 4); if (a < 0.08) continue;
        ctx.globalAlpha = 0.55 * a; ctx.fillStyle = c.twisted ? MK.twisted : c.pro ? MK.cisPro : MK.cis;
        ctx.beginPath(); P.forEach((p, k) => k ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.closePath(); ctx.fill();
        ctx.globalAlpha = a; ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = 1.5; ctx.stroke();
      }
      if (on.rama) for (const r of M.rama || []) {
        if (r.cls === 1 && !on.allowed) continue;
        const p = at(r.atom); if (!p) continue;
        const a = alpha(p.z); if (a < 0.08) continue;
        ctx.globalAlpha = a;
        if (r.cls === 0) { ctx.fillStyle = MK.ramaOut; ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, 2 * Math.PI); ctx.fill(); }
        else { ctx.strokeStyle = MK.ramaAllowed; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI); ctx.stroke(); }
      }
      if (on.rot) for (const r of M.rotamer || []) {
        let x = 0, y = 0, z = 0, k = 0;
        for (const a_ of r.atoms) { const p = at(a_); if (p) { x += p.x; y += p.y; z += p.z; k++; } }
        if (!k) continue;
        const a = alpha(z / k); if (a < 0.08) continue;
        ctx.globalAlpha = a; ctx.strokeStyle = MK.rot; ctx.fillStyle = MK.rot; ctx.lineWidth = 2.5; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.arc(x / k, y / k, 11, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(x / k, y / k, 2.5, 0, 2 * Math.PI); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    // the editor's overlays (modeledit.js, v.overlay): NCS ghosts (other copies' bonds put over this one, thin), dashed
    // distances between atoms (H-bonds, clashes, restraints: their length read from the atoms as drawn, so they follow a live
    // refinement), the crosshair at the rotation centre and a status line
    const CROSS_TICKS = [[3.0, 4, '3 H-bond'], [4.0, 4, '4 salt'], [5.0, 6, '5 Å']];   // A, half length px, label
    function overlays() {
      const O = st.ov; if (!O) return;
      const ap = T.apix || 1;
      for (const g of O.ghosts || []) {
        const P = g.xyz, pp = g.pairs, m = P.length / 3, sc = new Float32Array(2 * m), ok = new Uint8Array(m);
        for (let i = 0; i < m; i++) { const q = project(P[3 * i], P[3 * i + 1], P[3 * i + 2]); if (q) { sc[2 * i] = q.x; sc[2 * i + 1] = q.y; ok[i] = 1; } }
        ctx.strokeStyle = g.color || '#c9d1d9'; ctx.globalAlpha = g.alpha || 0.5; ctx.lineWidth = g.width || 1.4; ctx.setLineDash(g.dash || []); ctx.beginPath();
        for (let k = 0; k + 1 < pp.length; k += 2) { const a = pp[k], b = pp[k + 1]; if (!ok[a] || !ok[b]) continue; ctx.moveTo(sc[2 * a], sc[2 * a + 1]); ctx.lineTo(sc[2 * b], sc[2 * b + 1]); }
        ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      }
      ctx.font = '600 11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
      // the dashes, then their labels without overlaps (G.placeLabels: off the line along its normal; one that would cover
      // another is left out and shown while the pointer is on its line); O.labels false: no labels at all
      const lab = [];
      for (const d of O.dashes || []) {
        if (d.a >= n || d.b >= n) continue;
        const A = [X[3 * d.a], X[3 * d.a + 1], X[3 * d.a + 2]], B = [X[3 * d.b], X[3 * d.b + 1], X[3 * d.b + 2]];
        const p = project(...A), q = project(...B); if (!p || !q) continue;
        const len = Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]) * ap;
        const col = typeof d.color === 'function' ? d.color(len) : d.color || '#9be7ff';
        ctx.strokeStyle = col; ctx.lineWidth = d.width || 1.6; ctx.setLineDash(d.dash || [4, 3]);
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke(); ctx.setLineDash([]);
        if (d.label !== false && O.labels !== false) {
          const t = d.label || len.toFixed(2);
          lab.push({x0: p.x, y0: p.y, x1: q.x, y1: q.y, w: ctx.measureText(t).width + 6, h: 14, t, col, z: Math.min(p.z, q.z)});
        }
      }
      lab.sort((a, b) => a.z - b.z);                 // (the nearest lines keep their labels)
      const boxes = G.placeLabels(lab), hv = st.hoverXY;
      st.labelBoxes = [];
      boxes.forEach((b, k) => {
        const L = lab[k], near = !b.shown && hv && st.pointerIn && G.segDist(hv[0], hv[1], L.x0, L.y0, L.x1, L.y1) < 8;
        if ((!b.shown && !near) || vst.hideLabels) return;               // (labels hidden: Shift + V, volume.js setLabels)
        if (b.shown) st.labelBoxes.push({x: b.x, y: b.y, w: b.w, h: b.h});
        ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(b.x, b.y, b.w, b.h); ctx.fillStyle = L.col; ctx.fillText(L.t, b.x + 3, b.y + b.h / 2);
      });
      if (O.cross) {
        const c = api.centreVox(), p = c && project(c[0], c[1], c[2]);
        if (p) {
          // a ruler (Coot's crosshair): arms of 5 A on screen with ticks at an H-bond (3 A), a salt bridge (4 A) and a contact
          // (5 A, the arm's end); px per A from three axes' projections (sum of their squares = 2 s^2 for any rotation)
          const k = 1 / ap, l2 = [[k, 0, 0], [0, k, 0], [0, 0, k]].reduce((acc, u) => {
            const q = project(c[0] + u[0], c[1] + u[1], c[2] + u[2]); return q ? acc + (q.x - p.x) ** 2 + (q.y - p.y) ** 2 : acc; }, 0);
          const s = Math.sqrt(l2 / 2), arm = 5 * s;
          ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = 1.5; ctx.beginPath();
          if (!(arm > 16)) {                         // zoomed far out: the plain cross
            ctx.moveTo(p.x - 11, p.y); ctx.lineTo(p.x - 3, p.y); ctx.moveTo(p.x + 3, p.y); ctx.lineTo(p.x + 11, p.y);
            ctx.moveTo(p.x, p.y - 11); ctx.lineTo(p.x, p.y - 3); ctx.moveTo(p.x, p.y + 3); ctx.lineTo(p.x, p.y + 11); ctx.stroke();
          } else {
            const g = 3;
            for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(p.x + dx * g, p.y + dy * g); ctx.lineTo(p.x + dx * arm, p.y + dy * arm); }
            for (const [d, h] of CROSS_TICKS) {
              const r = d * s, t = h;
              for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
                ctx.moveTo(p.x + dx * r - dy * t, p.y + dy * r - dx * t); ctx.lineTo(p.x + dx * r + dy * t, p.y + dy * r + dx * t);
              }
            }
            ctx.stroke();
            if (s >= 12) {                           // the ticks named beside the lower arm (the residue's label sits up and right)
              ctx.font = '10px system-ui, sans-serif'; ctx.fillStyle = 'rgba(255,255,255,0.75)'; ctx.textBaseline = 'middle';
              for (const [d, h, name] of CROSS_TICKS) ctx.fillText(name, p.x + h + 4, p.y + d * s);
            }
          }
        }
      }
      if (O.status) {
        ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'; ctx.textBaseline = 'middle';
        const w = ctx.measureText(O.status).width + 12, y0 = isFinite(O.status_y) ? O.status_y : 8;     // (status_y: a page's own top bar over the view)
        ctx.fillStyle = 'rgba(0,0,0,0.62)'; ctx.fillRect(8, y0, w, 20); ctx.fillStyle = '#e8eef5'; ctx.fillText(O.status, 14, y0 + 10);
      }
    }
    // ------------------------------------------------------------------ picking: the residue id target, as drawn
    function pickAt(cx, cy) {
      const tg = st.lastTarget; if (!tg) return -1;
      const rc = mapCanvas.getBoundingClientRect();
      const x = Math.floor((cx - rc.left) / Math.max(rc.width, 1) * tg.w), y = tg.h - 1 - Math.floor((cy - rc.top) / Math.max(rc.height, 1) * tg.h);
      if (x < 0 || y < 0 || x >= tg.w || y >= tg.h) return -1;
      const px = new Uint8Array(4), keep = gl.getParameter(gl.FRAMEBUFFER_BINDING);
      gl.bindFramebuffer(gl.FRAMEBUFFER, tg.fbo);
      gl.readBuffer(gl.COLOR_ATTACHMENT1);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, keep);
      if (!px[3]) return -1;
      const r = px[0] + 256 * px[1] + 65536 * px[2] - 1;
      return r >= 0 && r < nres ? r : -1;
    }
    // a click's residue: under a zone limit (pickLimit) the zone atom nearest the pointer, else -2 - refused (said only for a
    // click on the model: one on empty space does nothing anyway, unless always: a double / middle click's reset)
    const LIM_PX = 16;
    const clickPick = (cx, cy, e, always) => {
      if (!(st.lim && st.lim.n === n)) return pickAt(cx, cy);
      const a = api.atomNear(cx, cy, LIM_PX, st.lim.mask);
      if (a) return a.residue;
      const r = pickAt(cx, cy);
      if ((r >= 0 || always) && st.lim.refuse) st.lim.refuse(e, r);
      return -2;
    };
    let down = null, hoverT = 0, dragging = false;
    const onDown = e => { down = [e.clientX, e.clientY, performance.now()]; dragging = true; st.hover = -1; };
    const onUp = e => {
      dragging = false;
      if (!down) return;
      const [x0, y0, t0] = down; down = null;
      if (Math.hypot(e.clientX - x0, e.clientY - y0) > 4 || performance.now() - t0 > 600) return;
      // Ctrl / Cmd + click, or the Focus here tool: the focus of depth of field on the atom there (else the map's surface:
      // volume.js focusAt), no pick
      if (e.ctrlKey || e.metaKey || vst.focusPick) { viewer.focusAt(e.clientX, e.clientY); return; }
      const r = clickPick(e.clientX, e.clientY, e);
      if (r >= 0 && opts.onPick) opts.onPick(r, e);
    };
    const onMove = e => {
      if (dragging || st.dead) return;
      const now = performance.now();
      if (now - hoverT < 70) return;
      // (no hover pick while the tracer compiles in the background: its read would wait for the compile - volume.js
      // bgReady; a click still picks, and may wait)
      if (vst.rtBgUntil > now) return;
      hoverT = now;
      const r = pickAt(e.clientX, e.clientY), rc = mapCanvas.getBoundingClientRect();
      st.hoverXY = [e.clientX - rc.left, e.clientY - rc.top];
      st.pointerIn = true;
      if (r !== st.hover || r >= 0 || (st.ov && (st.ov.dashes || []).length)) { st.hover = r; if (opts.onHover) opts.onHover(r); labels(); }   // (dashes: a hidden label shows on its line)
    };
    const onLeave = () => { const was = st.pointerIn; st.pointerIn = false; if (st.hover >= 0 || was) { st.hover = -1; labels(); } };
    // double-click: on a residue, centre on it (opts.onCentre), on empty space the whole view (opts.onReset); caught on the
    // canvas's parent in the capture phase so volume.js's own double-click (its camera reset) does not run as well
    const onDbl = e => {
      const r = opts.onCentre ? clickPick(e.clientX, e.clientY, e, true) : st.lim ? -2 : -1;
      if (opts.onCentre || opts.onReset) { e.stopPropagation(); e.preventDefault(); }
      if (r >= 0) opts.onCentre(r, e); else if (r === -1 && opts.onReset) opts.onReset(e);   // (the event: a page tells a double-click from a middle click)
    };
    // middle click (no drag): centre on the residue under the pointer
    let mid = null;
    const onMidDown = e => { if (e.button === 1) { mid = [e.clientX, e.clientY]; e.preventDefault(); } };
    const onMidUp = e => {
      if (e.button !== 1 || !mid) return;
      const far = Math.hypot(e.clientX - mid[0], e.clientY - mid[1]) > 4; mid = null;
      if (far || !opts.onCentre) return;
      const r = clickPick(e.clientX, e.clientY, e); if (r >= 0) { e.preventDefault(); opts.onCentre(r, e); }
    };
    const dblHost = mapCanvas.parentElement || mapCanvas;
    // Coot's mouse (opts.coot, the model pages): wheel = the map's contour level (opts.onLevelWheel), Shift / Ctrl + wheel
    // zooms, right-drag down / up zooms in / out (Coot's direction), middle-drag moves (a middle click without a drag centres), left-drag turns (volume.js).
    // Caught on the canvas's parent in the capture phase, so volume.js's own wheel zoom and right / middle drags do not run.
    let cdrag = null, wacc = 0, cacc = 0, still = 0;
    const moving = () => { vst.moving = true; clearTimeout(still); still = setTimeout(() => { vst.moving = false; viewer.redraw(); }, 160); };
    // moving the view (middle-drag, a touchpad's two-finger scroll) moves the centre of rotation with it, as Coot does: the
    // view keeps turning about the middle of the screen and the crosshair stays there. (A screen offset - setPan - left the
    // rotation centre behind: after a move the view orbited a point off to the side.) dx, dy: CSS px, content follows.
    const moveCentre = (dx, dy) => {
      const cam = viewer.camera(); if (!cam) return;
      const k = 2 * cam.dist / (cam.focal || 1.8) / Math.max(mapCanvas.clientHeight, 1), r = cam.rot, a = dx * k, b = -dy * k;
      viewer.setCenter([0, 1, 2].map(i => cam.ctr[i] - a * r[i] - b * r[3 + i]));
      areaSoon();
    };
    const onCDown = e => {
      if (!opts.coot || e.target !== mapCanvas || (e.button !== 1 && e.button !== 2)) return;
      e.stopPropagation(); e.preventDefault();
      cdrag = {b: e.button, x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, id: e.pointerId, moved: false, t0: performance.now(), ctr0: vst.ctr.slice()};
      try { mapCanvas.setPointerCapture(e.pointerId); } catch (x) { /* a synthetic event */ }
    };
    const onCMove = e => {
      if (!cdrag || e.pointerId !== cdrag.id) return;
      e.stopPropagation(); e.preventDefault();
      const dx = e.clientX - cdrag.x, dy = e.clientY - cdrag.y;
      cdrag.x = e.clientX; cdrag.y = e.clientY;
      if (Math.hypot(e.clientX - cdrag.x0, e.clientY - cdrag.y0) > 4) cdrag.moved = true;
      if (!cdrag.moved) return;
      if (cdrag.b === 1 && !cdrag.panned) { cdrag.panned = true; pushSpot(); if (opts.onPan) opts.onPan(); }
      if (cdrag.b === 2) viewer.setDist(vst.dist * Math.exp(-dy * 0.006));             // down: nearer (zoom in), as Coot
      else moveCentre(dx, dy);
      moving();
    };
    const onCUp = e => {
      if (!cdrag || e.pointerId !== cdrag.id) return;
      e.stopPropagation(); e.preventDefault();
      const c = cdrag; cdrag = null;
      // a middle click centres on the residue under it (Coot); a wheel button rarely clicks without moving a few pixels, so a
      // short press that moved < 12 px is a click too, its small pan undone (it used to pan instead)
      const click = c.b === 1 && (!c.moved || (Math.hypot(e.clientX - c.x0, e.clientY - c.y0) < 12 && performance.now() - c.t0 < 400));
      if (click && opts.onCentre) {
        const r = clickPick(c.x0, c.y0, e);
        if (r >= 0) { if (c.moved) viewer.setCenter(c.ctr0); opts.onCentre(r); }
      }
    };
    // Touchpad mode (opts.touchpad() true; a laptop's touchpad has no middle or right drag): two-finger scroll moves,
    // pinch (the browsers' wheel + ctrlKey; Safari's gesture events) zooms, Alt + two-finger scroll is the map level, with a
    // slab on Shift + scroll moves it and Shift + pinch its thickness; one-finger drag turns, a tap chooses, a double tap
    // centres (as with the mouse).
    let tpPan = 0;
    const touchpadWheel = (e, d) => {
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1, pinch = e.ctrlKey && !e.metaKey;
      if (e.shiftKey && st.clip !== 'off' && opts.onClipWheel) {
        cacc += d;
        while (Math.abs(cacc) >= 50) { const s_ = cacc > 0 ? -1 : 1; cacc -= -s_ * 50; opts.onClipWheel(pinch ? 'thick' : 'depth', s_, e); }
        return;
      }
      if (pinch) { viewer.setDist(Math.min(6, vst.dist * Math.exp(d * 0.01))); moving(); return; }
      if (e.altKey && opts.onLevelWheel) {
        wacc += d;
        while (Math.abs(wacc) >= 50) { const s_ = wacc > 0 ? -1 : 1; wacc -= -s_ * 50; opts.onLevelWheel(s_, e); }
        return;
      }
      if (!tpPan) { pushSpot(); if (opts.onPan) opts.onPan(); }        // one gesture = one spot to go back to
      clearTimeout(tpPan); tpPan = setTimeout(() => { tpPan = 0; }, 300);
      moveCentre(-e.deltaX * unit, -e.deltaY * unit);              // the content follows the fingers
      moving();
    };
    let gest = null;                                  // Safari: a pinch is gesturestart / change / end (scale), not a wheel
    const onGesture = e => {
      if (!opts.coot || !(opts.touchpad && opts.touchpad())) return;
      e.preventDefault(); e.stopPropagation();
      if (e.type === 'gesturestart') gest = vst.dist;
      else if (e.type === 'gesturechange' && gest && e.scale > 0) { viewer.setDist(Math.min(6, gest / e.scale)); moving(); }
      else gest = null;
    };
    const onCWheel = e => {
      if (!opts.coot || e.target !== mapCanvas) return;
      e.stopPropagation(); e.preventDefault();
      const d = (e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
      if (opts.touchpad && opts.touchpad()) { touchpadWheel(e, d); return; }
      if ((e.ctrlKey || e.shiftKey || e.metaKey) && st.clip !== 'off' && opts.onClipWheel) {
        // a slab or section on: Shift + wheel moves it through the map, Ctrl + wheel its thickness (zoom: right-drag)
        cacc += d;
        while (Math.abs(cacc) >= 50) { const s_ = cacc > 0 ? -1 : 1; cacc -= -s_ * 50; opts.onClipWheel(e.shiftKey ? 'depth' : 'thick', s_, e); }
        return;
      }
      if (e.ctrlKey || e.shiftKey || e.metaKey || !opts.onLevelWheel) {
        viewer.setDist(Math.min(6, vst.dist * Math.exp(d * 0.001))); moving(); return;
      }
      wacc += d;                                     // a mouse notch is ~100 px; a touchpad sends many small ones
      while (Math.abs(wacc) >= 50) { const s_ = wacc > 0 ? -1 : 1; wacc -= -s_ * 50; opts.onLevelWheel(s_, e); }
    };
    const onCtx = e => { if (opts.coot && e.target === mapCanvas) e.preventDefault(); };
    dblHost.addEventListener('pointerdown', onCDown, true);
    dblHost.addEventListener('pointermove', onCMove, true);
    dblHost.addEventListener('pointerup', onCUp, true);
    dblHost.addEventListener('pointercancel', onCUp, true);
    dblHost.addEventListener('wheel', onCWheel, {capture: true, passive: false});
    for (const g of ['gesturestart', 'gesturechange', 'gestureend']) dblHost.addEventListener(g, onGesture, {capture: true, passive: false});
    dblHost.addEventListener('contextmenu', onCtx, true);
    dblHost.addEventListener('dblclick', onDbl, true);
    mapCanvas.addEventListener('pointerdown', onMidDown);
    mapCanvas.addEventListener('pointerup', onMidUp);
    mapCanvas.addEventListener('pointerdown', onDown);
    mapCanvas.addEventListener('pointerup', onUp);
    mapCanvas.addEventListener('pointermove', onMove);
    mapCanvas.addEventListener('pointerleave', onLeave);
    // ------------------------------------------------------------------ the camera
    const residueBox = r => {                       // a residue's centre (box units about the box's centre)
      const hd = viewer.head; if (!hd) return null;
      const c = residueAt(r); if (!c) return null;
      const {s, o} = G.voxToBox(hd);
      return [c[0] * s[0] + o[0], c[1] * s[1] + o[1], c[2] * s[2] + o[2]];
    };
    let fly = 0;
    // the spots the view left (a jump to a residue, a centring, a middle-drag): back() returns to the last one
    function pushSpot() {
      const s_ = {ctr: vst.ctr.slice(), dist: vst.dist, pan: vst.pan.slice(), r: st.camR ?? -1}, b = st.back[st.back.length - 1];
      if (b && Math.hypot(...b.ctr.map((v, k) => v - s_.ctr[k])) < 1e-4 && Math.hypot(b.pan[0] - s_.pan[0], b.pan[1] - s_.pan[1]) < 1e-4) return;
      st.back.push(s_); if (st.back.length > 50) st.back.shift();
      if (opts.onBack) opts.onBack(st.back.length);
    }
    function flyTo(ctr, dist, pan, animate, push = true) {
      cancelAnimationFrame(fly);
      const c0 = vst.ctr.slice(), d0 = vst.dist, p0 = vst.pan.slice();
      if (push && Math.hypot(...ctr.map((v, k) => v - c0[k])) + Math.hypot(pan[0] - p0[0], pan[1] - p0[1]) > 1e-3) pushSpot();
      st.camR = st.focused;                          // the residue this spot shows (back() chooses it again)
      viewer.setCenter(c0, 0.03);
      if (!animate || software) { viewer.setCenter(ctr, 0.03); viewer.setDist(dist); viewer.setPan(pan[0], pan[1]); return; }
      const t0 = performance.now(), T_ = 280;
      const tick = now => {
        if (st.dead) return;
        const u = Math.min(1, (now - t0) / T_), e = u * u * (3 - 2 * u);
        vst.moving = u < 1;
        viewer.setCenter(c0.map((v, k) => v + (ctr[k] - v) * e));
        viewer.setDist(d0 * Math.pow(dist / d0, e));
        viewer.setPan(p0[0] + (pan[0] - p0[0]) * e, p0[1] + (pan[1] - p0[1]) * e);
        if (u < 1) fly = requestAnimationFrame(tick);
      };
      fly = requestAnimationFrame(tick);
    }
    function modelCentre() {
      const hd = viewer.head; if (!hd || !n) return null;
      const {s, o} = G.voxToBox(hd);
      const c = [0, 0, 0]; let k = 0, step = Math.max(1, Math.floor(n / 8000));
      for (let i = 0; i < n; i += step) { c[0] += X[3 * i] * s[0] + o[0]; c[1] += X[3 * i + 1] * s[1] + o[1]; c[2] += X[3 * i + 2] * s[2] + o[2]; k++; }
      const m = c.map(v => v / k); let rad = 0;
      for (let i = 0; i < n; i += step) rad = Math.max(rad, Math.hypot(X[3 * i] * s[0] + o[0] - m[0], X[3 * i + 1] * s[1] + o[1] - m[1], X[3 * i + 2] * s[2] + o[2] - m[2]));
      return {c: m, rad};
    }
    const setFog = () => { const m = modelCentre(); if (m) st.fogR = m.rad; };
    // ------------------------------------------------------------------ the API
    const api = {
      caps: {geometry: true, ribbon: true, clip: true, software},
      set(o = {}) {
        if (o.clip === 'off') st.clip_anchor = null;              // (a fixed slab ends with the slab)
        if (o.clip_depth_a !== undefined && st.clip_anchor) {     // a fixed slab moved (wheel, Cross view depth, Centre): fixed there
          const cam = viewer.camera(), hd = viewer.head;
          if (cam && hd) { const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), r = cam.rot, d = +o.clip_depth_a * k;
            st.clip_anchor = [0, 1, 2].map(i => cam.ctr[i] + d * r[6 + i]); }
        }
        const rebuild = ['mode', 'colorBy', 'ligands', 'waters', 'look', 'context', 'atoms', 'naBases', 'naThick', 'stickScale', 'selectionMark'].some(k => o[k] !== undefined && o[k] !== st[k]);
        if (o.selectionMark !== undefined && o.selectionMark !== st.selectionMark) st.colKey = '';
        if (o.ligands === false && st.ligands) st.lig.fill(0);     // (the box unticked: the ligands gone to are hidden too)
        const near = o.nbr_a !== undefined && o.nbr_a !== st.nbr_a;
        if (o.surface !== undefined) o = {...o, surface: allowed(o.surface)};
        Object.assign(st, o);
        if (near && st.sel >= 0) { if (st.area) setArea(st.area); else selectResidue(st.sel); applyZoneSoon(60); }
        if (rebuild || near) rebuildCaps();
        viewer.redraw();
      },
      get state() { return {mode: st.mode, colorBy: st.colorBy, look: st.look, material: st.material, width: st.width, ligands: st.ligands, waters: st.waters, surface: st.surface, transparency: st.transparency, fog: st.fog,
        depth_from_a: st.depth_from_a, depth_len_a: st.depth_len_a, front_a: st.front_a, context: st.context, clip: st.clip, clip_depth_a: st.clip_depth_a, clip_thick_a: st.clip_thick_a, clip_front_a: st.clip_front_a, clip_back_a: st.clip_back_a, nbr_a: st.nbr_a, hi: st.sel, focused: st.focused, area: st.area ? st.area.slice() : null, zone: Object.assign({}, st.zone), zoneMs: st.zoneMs, fade: false}; },
      get traceStats() { return Object.assign({}, traceStats); },
      // the nucleotides' rungs (style rungs): [atom index of the tube's end, atom index of the base's N] pairs
      get naLadder() { const N = naRung(); return N ? Array.from(N.ladder) : []; },
      get stats() { return Object.assign({residues: nres, atoms: n, ribbon_triangles: rib.ni / 3 + (instOn() ? tmpl.reduce((a, t) => a + (t && t.count ? t.ni / 3 * t.count : 0), 0) : 0),
        instances: SEG ? {on: !!instOn(), sets: INST.length, copies: tmpl.reduce((a, t) => a + (t && t.count ? t.count : 0), 0), of: INST.reduce((a, g) => a + g.copies.length, 0),
          template_triangles: tmpl.reduce((a, t) => a + (t ? t.ni / 3 : 0), 0), explicit_triangles: rib.ni / 3} : null, ribbon_ms: buildMs, helix: ss.filter(x => x === 1).length, strand: ss.filter(x => x === 2).length, lod, software, kept_tiles: st.keptTiles || 0,
        targets: [...targets.values()].map(t => [t.w, t.h, !!t.usedLive]),
        lighting: {on: !!st.msOn, key: !!st.keyOn, available: !!pMsl, tile: ms.S, key_size: ms.kS, pending: !!ms.timer, low_end: lowEnd(), renderer: RENDERER, directions: MS_N, build_ms: +ms.ms.toFixed(1), builds: ms.builds, key_ms: +ms.kMs.toFixed(1), key_builds: ms.keyBuilds}}, st.stats); },
      // the path tracer's input made now (its triangles and the instances expanded into them, the time that took): tests
      traceInputStats() { traceInput(); return Object.assign({}, traceStats); },
      // kept pixels (FS_COMP keep) off / on again: a check draws the same view both ways
      set keepPixels(on) { st.noKeep = !on; viewer.redraw(); },
      setSurface(v) { st.surface = allowed(v); viewer.redraw(); },
      lightingDebug(k) { st.msDebug = k | 0; viewer.redraw(); },      // (checks: 1 the occlusion, 2 the key's shadow, 3 the shares)
      setMapRadius(a) { st.mapRadius = Math.max(0, +a || 0); viewer.redraw(); },
      // Coot's mesh (modelmap.js): segments x0 y0 z0 x1 y1 z1 in voxels of the map file (n of them; 0: the level has no
      // surface there); null: none yet, the raymarched mesh is drawn. o.setting: the mesh style setting they were made
      // under (mapmesh.js style()) - lines made under another than the page's now are not drawn
      setMeshLines(seg, n, o = {}) {
        st.lines.ok = !!seg; st.lines.n = seg ? n : 0; st.lines.set = seg ? o.setting : undefined;   // (null: the page's lines released; the shown map's own stay made)
        if (seg) autoRelease();                                 // (the page's replace the shown map's own: their buffer freed)
        if (seg && n) { gl.bindBuffer(gl.ARRAY_BUFFER, bLineS); gl.bufferData(gl.ARRAY_BUFFER, seg.subarray(0, 6 * n), gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null); }
        viewer.redraw();
      },
      // the page's lines are on their way (modelmap.js fetching its box): the shown map's own are not made meanwhile (the
      // ray-marched mesh draws the map until they come); false: the page gives none
      autoBytes() { return bytesOf(bAutoS); },
      linesComing(on) { const v = !!on; if (st.lines.coming !== v) { st.lines.coming = v; viewer.redraw(); } },
      // another mesh (id): segments as setMeshLines', its colour (rgb 0..1); 0 segments: none drawn; null: the layer
      // removed, its GPU buffer freed (a removed Studio overlay kept its buffer until the view closed). o.traced false:
      // not drawn over a traced picture (its map is traced as a surface there: setMapSurfaces); o.setting as setMeshLines'
      setMeshLayer(id, seg, n, col, o = {}) {
        if (seg === null || seg === undefined) {
          const D = meshLayers.get(id);
          if (D) { gl.deleteVertexArray(D.vao); gl.deleteBuffer(D.buf); meshLayers.delete(id); viewer.redraw(); }
          return;
        }
        const L = layerOf(id);
        L.n = n ? n : 0; if (col) L.col = col; L.traced = o.traced !== false; L.set = o.setting;
        if (L.n) { gl.bindBuffer(gl.ARRAY_BUFFER, L.buf); gl.bufferData(gl.ARRAY_BUFFER, seg.subarray(0, 6 * n), gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, null); }
        viewer.redraw();
      },
      // other maps traced as surfaces (the Studio's fading maps): [{data (Uint8Array on the drawn map's shown grid), level
      // (0..255 of its values), alpha (0..1), colour (rgb 0..1)}], at most 4; null / []: none. Traced pictures only
      setMapSurfaces(list) {
        const L = (list || []).filter(x => x && x.data && vst.head && x.data.length === vst.head.shape.reduce((a, b) => a * b, 1)).slice(0, 4);
        const sh = vst.head ? vst.head.shape : [0, 0, 0], same = L.length === ovs.data.length && L.every((x, i) => x.data === ovs.data[i]) && ovs.shape === sh.join(',');
        if (!same) {
          if (ovs.tex) { gl.deleteTexture(ovs.tex); ovs.tex = null; }
          if (L.length) {
            const nv = L[0].data.length, rgba = new Uint8Array(4 * nv);
            L.forEach((x, c) => { const d = x.data; for (let i = 0; i < nv; i++) rgba[4 * i + c] = d[i]; });
            ovs.tex = gl.createTexture();
            gl.activeTexture(gl.TEXTURE17); gl.bindTexture(gl.TEXTURE_3D, ovs.tex);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
            gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, sh[2], sh[1], sh[0], 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
            for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
            for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
          }
          ovs.data = L.map(x => x.data); ovs.shape = sh.join(',');
        }
        ovs.n = L.length;
        for (let c = 0; c < 4; c++) {
          const x = L[c];
          ovs.iso[c] = x ? (+x.level > 255 ? 2 : Math.max(0, +x.level) / 255) : 2;   // (above every value: no surface)
          ovs.a[c] = x ? Math.max(0, Math.min(1, +x.alpha)) : 0;                      // (an unused channel: never opaque)
          for (let k = 0; k < 3; k++) ovs.col[3 * c + k] = x ? +x.colour[k] : 0;
        }
        viewer.redraw();
      },
      get mapSurfaces() { return {n: ovs.n, alpha: ovs.a.slice(0, ovs.n), level: ovs.iso.slice(0, ovs.n).map(v => v * 255)}; },
      lineLayerDepths() { const t = st.lastTarget; return t && t.fboL ? window.CelerisVolume.lineLayerDepths(gl, t.fboL, t.w, t.h) : null; },
      get meshLayers() { return Object.fromEntries([...meshLayers].map(([k, L]) => [k, {n: L.n, col: L.col.slice(), setting: L.set}])); },
      // the line buffers the last line pass drew: [{id ('__main' or a layer's), n, setting (made under), auto, style}]
      get linesDrawn() { return (st.linesDrawn || []).map(x => Object.assign({}, x)); },
      // the meshes' draw order (ids of setMeshLayer, '__main' for the view's own mesh; others after, as added); null: as added
      meshOrder(ids) { st.meshOrder = Array.isArray(ids) ? ids.slice() : null; viewer.redraw(); },
      meshStyle(o = {}) { for (const k of ['width', 'cue']) if (o[k] !== undefined) st.lines[k] = +o[k]; if (o.coot) st.lines.coot = o.coot; viewer.redraw(); },
      // ok / n: the page's lines; auto: the shown map's own drawn (autoN segments, autoMade extractions so far)
      get meshLines() { return {n: st.lines.n, ok: st.lines.ok, coming: st.lines.coming, on: linesOn(0), auto: !st.lines.ok && linesOn(0), autoN: st.auto.n, autoMade: st.auto.made, autoCap: st.auto.cap, style: st.lines.ok ? undefined : st.auto.sty || null, setting: st.lines.ok ? st.lines.set : st.auto.set, autoRejected: st.autoRejected || 0, targetFail: st.lineTargetFail || '',
        width: st.lines.width, cue: st.lines.cue, coot: st.lines.coot.slice()}; },
      get surface() { return st.surface; },
      // the map radius' centre (the point in the middle of the view) in voxels of the map file
      sphereCentreVox() { const hd = viewer.head; if (!hd) return null; const {s, o} = G.voxToBox(hd), c = sphereCentre(); return [0, 1, 2].map(k => (c[k] - o[k]) / s[k]); },
      get mapRadius() { return st.mapRadius; },
      zone(o = {}) { Object.assign(st.zone, o); applyZoneSoon(o.radius_a !== undefined ? 60 : 0); },
      // the map radius' sphere about the view's centre for every surface (Mesh always has it): the density near where you are
      centreSphere(on) { st.centreSphere = !!on; viewer.redraw(); },
      // back to the spot the view was at before the last jump / centring / middle-drag; returns it ({r: the residue chosen then}) or null
      back() { const s_ = st.back.pop(); if (opts.onBack) opts.onBack(st.back.length); if (!s_) return null; flyTo(s_.ctr, s_.dist, s_.pan, true, false); if (st.area) areaNow(s_.ctr); return s_; },
      peekBack() { return st.back[st.back.length - 1] || null; },
      // the view as it is now, with the residue in focus, put on the back stack (Show all: a double-click returns there)
      markSpot() { st.camR = st.focused; pushSpot(); },
      extra(list) { st.extra = list || []; rebuildExtra(); viewer.redraw(); },
      // the page's own shapes: {pos, nrm (Float32Array, 3 per vertex, the trace's voxels), col (Uint8Array RGBA), res
      // (Float32Array: the residue each vertex belongs to)}, three vertices a triangle; null: none
      setShapes(m) {
        const n = m && m.pos ? Math.floor(m.pos.length / 9) * 3 : 0;
        // (the Studio sends its shapes at every restyle, mostly the same ones - or none again: nothing to upload or
        // trace again; the shapes cast no occlusion - msDraw - so they move geoRev alone)
        const prev = shapes;
        if (prev.n === n && (!n || (sameArr(prev.pos, m.pos) && sameArr(prev.nrm, m.nrm) && sameArr(prev.col, m.col) && sameArr(prev.res, m.res)))) return;
        shapes = n ? {n, pos: m.pos, nrm: m.nrm, col: m.col, res: m.res} : {n: 0, pos: null, nrm: null, col: null, res: null};
        if (n) for (const [b, a] of [[bShP, m.pos], [bShN, m.nrm], [bShC, m.col], [bShR, m.res]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); }
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        st.geoRev++; viewer.redraw();
      },
      get shapes() { return shapes.n / 3; },
      // other structures (the Structures panel): {tris: {pos, nrm (3 per vertex, the trace's voxels), col (RGBA bytes)}, three
      // vertices a triangle; caps: {n, geo (9 per capsule: p0, p1 in voxels, radius A, two residue ids -1), col (8 bytes:
      // RGBA at either end)}}; null: none. Drawn beside the page's model whatever its mode, never picked
      setOthers(m) {
        const t = m && m.tris, c = m && m.caps;
        const n = t && t.pos ? Math.floor(t.pos.length / 9) * 3 : 0;
        // m.lo: coarser triangles drawn instead while the view moves (kept after the fine ones in the same buffers)
        const lo = m && m.lo && m.lo.pos && n ? m.lo : null, nl = lo ? Math.floor(lo.pos.length / 9) * 3 : 0;
        others = n ? {n, loN: nl, pos: t.pos, nrm: t.nrm, col: t.col} : {n: 0, loN: 0, pos: null, nrm: null, col: null};
        if (n) {
          const res = t.res && t.res.length >= n ? t.res : new Float32Array(n).fill(-1);
          const cat = (A, B, C) => { if (!B) return A; const o = new C(A.length + B.length); o.set(A); o.set(B, A.length); return o; };
          const both = nl ? [cat(t.pos, lo.pos, Float32Array), cat(t.nrm, lo.nrm, Float32Array), cat(t.col, lo.col, Uint8Array), cat(res.subarray(0, n), new Float32Array(nl).fill(-1), Float32Array)]
            : [t.pos, t.nrm, t.col, res];
          [bOtP, bOtN, bOtC, bOtR].forEach((b, k) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, both[k], gl.DYNAMIC_DRAW); });
        }
        otherCaps = c && c.n ? {n: c.n, geo: c.geo, col: c.col} : {n: 0, geo: null, col: null};
        if (otherCaps.n) for (const [b, a] of [[bGeoOt, c.geo], [bColOt, c.col]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); }
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        shapeChanged(); viewer.redraw();
      },
      get others() { return {triangles: others.n / 3, capsules: otherCaps.n, coarse_triangles: (others.loN || 0) / 3}; },
      // the nucleotides: style per residue (Uint8Array of modelgeom NA_STYLE codes, 0 the view's naBases; null: all the
      // view's), colour per residue (Uint8Array RGBA, alpha 0: the residue's own colour; null: all their own), thick (a
      // slab's thickness, A: one number, or one per residue - the Studio's). rebuild false: the page draws next (Studio:
      // reps follow)
      nucleotides({styles = null, colors = null, thick = null} = {}, {rebuild = true} = {}) {
        const was = [st.naStyle, st.naThick];
        st.naStyle = styles && styles.length === nres ? Uint8Array.from(styles) : null;
        st.naCol = colors && colors.length === 4 * nres ? Uint8Array.from(colors) : null;
        const th = x => Math.max(0.2, Math.min(4, +x || 1));
        if (thick != null) st.naThick = typeof thick === 'number' ? th(thick) : thick.length === nres ? Float32Array.from(thick, th) : null;
        // (naRev keys the nucleotides' geometry: styles and thickness make it, colours only paint it - buildNuc paints every
        // time. The Studio sends all three on every restyle: a ribosome's 23 ms of geometry made again for nothing)
        const same = (x, y) => (typeof x === 'number' || x == null || typeof y === 'number' || y == null) ? x === y : sameArr(x, y);
        if (!same(was[0], st.naStyle) || !same(was[1], st.naThick)) st.naRev = (st.naRev || 0) + 1;
        if (rebuild) { rebuildCaps(); viewer.redraw(); }
      },
      // the nucleotides as drawn: per nucleotide its residue, base (modelgeom BASE), style code, partner (-1) and the
      // shapes' numbers; null without nucleotides
      get nucleic() {
        const NT = naInfo(); if (!NT || !NT.n) return null;
        const P = nuc && nuc.pairs ? nuc.pairs : G.basePairs(T, NT);
        return {n: NT.n, ok: NT.ok.reduce((a, b) => a + b, 0), res: Array.from(NT.res), base: Array.from(NT.base, b => G.BASE[b] || ''),
          codes: Array.from(NT.res, r => naCode(r)), partner: Array.from(P.partner), pairs: P.pairs.length / 4,
          stats: st.stats.nucleic ? Object.assign({}, st.stats.nucleic) : null};
      },
      focus(r, {span_a = 18, animate = true, fly = true} = {}) {   // fly false: the residue chosen, the camera stays (the Edit tab)
        if (fly || r !== st.sel || !st.area) selectResidue(r);   // (the chosen one again, the camera staying: the area stays)
        st.focused = r;
        rebuildCaps();
        if (!fly) { if (st.zone.on && st.zone.scope === 'near') api.zone({around: r}); viewer.redraw(); return; }
        const c = residueBox(r); if (!c) return;
        const hd = viewer.head, ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        flyTo(c, Math.max(0.03, 1.1 * span_a * ka), [0, 0], animate);
        if (st.zone.on && st.zone.scope === 'near') api.zone({around: r});
      },
      // the view's centre to a point given in voxels of the map file (x, y, z), framed span_a wide
      centreAt(vox, {span_a = 24, animate = true} = {}) {
        const hd = viewer.head; if (!hd || !vox) return;
        const {s, o} = G.voxToBox(hd), ka = Math.max(...G.gridOf(hd).ext) / boxA(hd);
        const c = [0, 1, 2].map(k => vox[k] * s[k] + o[k]);
        flyTo(c, Math.max(0.03, 1.1 * span_a * ka), [0, 0], animate);
        areaNow(c); if (opts.onPan) opts.onPan();
      },
      unfocus() { cancelAnimationFrame(fly); pushSpot(); st.camR = -1; st.focused = -1; selectResidue(-1); viewer.setCenter([0, 0, 0], 0.3); viewer.setPan(0, 0); rebuildCaps(); viewer.redraw(); },
      highlight(r, centre = false) {
        selectResidue(r); rebuildCaps();
        if (centre && r >= 0) { const c = residueBox(r); if (c) flyTo(c, vst.dist, [0, 0], true); }
        viewer.redraw();
      },
      residues: nres,
      redraw() { viewer.redraw(); },
      pickAt,
      screenOf(i) { const p = project(X[3 * i], X[3 * i + 1], X[3 * i + 2]); return p ? {x: p.x, y: p.y, depth: p.z} : {x: NaN, y: NaN, depth: NaN}; },
      // the view as one image (a canvas): the 3D frame (the WebGL canvas keeps its drawing buffer) under the labels layer,
      // on the view's background colour, at the device's pixels
      snapshot() {
        // a full-quality frame drawn now (viewer.still: not a stream's reduced one, and not merely asked for - the
        // canvas is read right below)
        if (viewer.still) viewer.still(); else viewer.redraw();
        const W = mapCanvas.width, H = mapCanvas.height, out = document.createElement('canvas');
        out.width = W; out.height = H;
        const g = out.getContext('2d');
        let bg = '';
        for (let el = host; el && (!bg || bg === 'rgba(0, 0, 0, 0)' || bg === 'transparent'); el = el.parentElement) bg = getComputedStyle(el).backgroundColor;
        g.fillStyle = bg && bg !== 'rgba(0, 0, 0, 0)' ? bg : '#000'; g.fillRect(0, 0, W, H);
        g.drawImage(mapCanvas, 0, 0, W, H);
        if (cv.width && cv.height) g.drawImage(cv, 0, 0, W, H);
        return out;
      },
      // the view as a PNG Blob, encoded now (toDataURL, in this task): canvas.toBlob's encoding waited behind every frame
      // the page kept drawing - the WebGL copy in the 2D canvas is read lazily - so a view that keeps redrawing (an
      // Exemplar page: refinement streams, settle frames) gave no picture for seconds: 21 s at 1174 x 915 on SwiftShader,
      // past the page check's 15 s; 4.5 s against 0.75 s here with a view redrawn every frame (a probe, 1200 x 900)
      snapshotPng() {
        const c = this.snapshot(), u = c.toDataURL('image/png'), bin = atob(u.slice(u.indexOf(',') + 1)), b = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i);
        return {blob: new Blob([b], {type: 'image/png'}), width: c.width, height: c.height};
      },
      residueScreen(r) { const c = residueAt(r), p = c && project(c[0], c[1], c[2]); return p ? {x: p.x, y: p.y} : null; },
      // the tracer's scene built for every change at once (a movie's frames: web/studiomovie.js), not once the model rests
      eagerTrace(on) { st.eagerBvh = !!on; },
      // model editing (modeledit.js): atoms moved in place (voxel coordinates of the map file), the ribbon made again on request
      moveAtoms(idx, xyz, {ribbon = false} = {}) {
        for (let k = 0; k < idx.length; k++) { const a = idx[k]; X[3 * a] = xyz[3 * k]; X[3 * a + 1] = xyz[3 * k + 1]; X[3 * a + 2] = xyz[3 * k + 2]; }
        st.xyzRev++; st.moved = (st.moved || 0) + 1; rebuildCaps(); if (ribbon) rebuildRibbon(); if (viewer.busy) viewer.busy(); viewer.redraw();
      },
      // a rigid move of some residues - their atoms and their cartoon - live (the Studio's move mode, studiofit.js):
      // x = R x0 + t (the map file's voxels) from where they were when it began; no ribbon made again (a 37k-atom model:
      // moveAtoms with the ribbon 270 - 390 ms a frame). sel: Uint8Array per residue; null: ends it (the caller's next
      // trace or moveAtoms draws it as it is)
      rigidMove(sel, R, t) {
        if (!sel) { rigid = null; return; }
        if (!rigid || rigid.sel !== sel || rigid.T !== T || rigid.rib !== rib) {
          const pick = (m, on) => { let c = 0; for (let i = 0; i < m; i++) if (on(i)) c++; const out = new Int32Array(c); c = 0; for (let i = 0; i < m; i++) if (on(i)) out[c++] = i; return out; };
          const idx = pick(n, a => !!sel[res[a]]), vi = rib && rib.res ? pick(rib.nv, v => !!sel[rib.res[v] | 0]) : new Int32Array(0);
          const ri = pick(sel.length, r => !!sel[r]);      // (the residues: their ribbon anchors and centres, which tethers end on)
          const X0 = new Float32Array(3 * idx.length), P0 = new Float32Array(3 * vi.length), N0 = new Float32Array(3 * vi.length);
          for (let k = 0; k < idx.length; k++) for (let j = 0; j < 3; j++) X0[3 * k + j] = X[3 * idx[k] + j];
          for (let k = 0; k < vi.length; k++) for (let j = 0; j < 3; j++) { P0[3 * k + j] = rib.pos[3 * vi[k] + j]; N0[3 * k + j] = rib.nrm[3 * vi[k] + j]; }
          const A0 = rib && rib.anchor ? Float32Array.from(rib.anchor) : null, C0 = rib && rib.centre ? Float32Array.from(rib.centre) : null;
          rigid = {sel, T, rib, idx, vi, ri, X0, P0, N0, A0, C0};
        }
        const g = rigid, m = (src, k, dst, d, shift) => {
          const x = src[3 * k], y = src[3 * k + 1], z = src[3 * k + 2];
          for (let i = 0; i < 3; i++) dst[3 * d + i] = R[i][0] * x + R[i][1] * y + R[i][2] * z + (shift ? t[i] : 0);
        };
        for (let k = 0; k < g.idx.length; k++) m(g.X0, k, X, g.idx[k], true);
        for (const r of g.ri) {                      // (anchor: point, tangent, side - 9 a residue; centre: 3)
          if (g.A0 && 9 * r + 8 < g.A0.length && g.A0[9 * r] === g.A0[9 * r]) { m(g.A0, 3 * r, rib.anchor, 3 * r, true); m(g.A0, 3 * r + 1, rib.anchor, 3 * r + 1, false); m(g.A0, 3 * r + 2, rib.anchor, 3 * r + 2, false); }
          if (g.C0 && 3 * r + 2 < g.C0.length && g.C0[3 * r] === g.C0[3 * r]) m(g.C0, r, rib.centre, r, true);
        }
        if (g.vi.length) {
          for (let k = 0; k < g.vi.length; k++) { m(g.P0, k, rib.pos, g.vi[k], true); m(g.N0, k, rib.nrm, g.vi[k], false); }
          gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, rib.pos);
          gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferSubData(gl.ARRAY_BUFFER, 0, rib.nrm); gl.bindBuffer(gl.ARRAY_BUFFER, null);
          st.ribPos = rib.pos; st.ribNrm = rib.nrm;
        }
        for (const [c, buf] of [[caps, bGeo], [capsAll, bGeoAll]]) {
          if (!c || !c.n) continue;
          capGeo(c);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, c.geo); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        }
        st.xyzRev++; shapeChanged();
        if (nuc) buildNuc(ctxFlags());                // (the nucleotides' shapes on the moved atoms, as blendFrames)
        viewer.redraw();
      },
      // a motion's frames (morphview.js): every atom's coordinates per frame (same order as moveAtoms' whole model). Each
      // frame's ribbon is made once here; blendFrames(a, b, t) then puts the atoms and the ribbon at (1 - t) a + t b
      // without making the ribbon again (a ribosome's backbone: ~100 ms a ribbon), or shows the nearer frame's ribbon
      // where the two frames' ribbons differ in shape (a chain break in one)
      setFrames(list) {
        const xs = (list || []).map(xyz => Float32Array.from(xyz)), F = Object.assign({}, T, {segments: null});
        kfList = xs; kfStale = false;
        if (instBuilt) { instBuilt = ''; tmpl.forEach(t => { if (t) t.count = 0; }); }   // (a motion: every frame's whole ribbon)
        const starts = new Set();                         // the chain breaks of every frame: one mesh for all
        for (const x of xs) { F.xyz = x; for (const s of G.segments(F)) starts.add(s[0]); }
        const segs = []; let cur = [];
        for (const a of T.ca || []) { if (cur.length && starts.has(a)) { segs.push(cur); cur = []; } cur.push(a); }
        if (cur.length) segs.push(cur);
        F.segments = segs;
        // (each frame's band on the previous frame's sides, the first on the shown ribbon's: a side's sign is free, and
        // frames that took opposite ones from some residue on were blended through a band of no width)
        let ref = ribSides;
        if (!ref && xs.length) { F.xyz = xs[0]; ref = G.ribbon(F, ss, lod, cartoonShape).sides; }
        kf = xs.map(x => { F.xyz = x; const r = G.ribbon(F, ss, lod, cartoonShape, ref); ref = r.sides; return {xyz: x, rib: r}; });
        const sameMesh = (p, q) => { if (p.nv !== q.nv || p.ni !== q.ni) return false; for (let i = 0; i < p.ni; i++) if (p.idx[i] !== q.idx[i]) return false; return true; };
        kf.forEach((f, i) => { f.mesh = i; for (let k = 0; k < i; k++) if (kf[k].mesh === k && sameMesh(kf[k].rib, f.rib)) { f.mesh = k; break; } });
        kfShown = null; kfMesh = -1;
        return kf.length;
      },
      blendFrames(a, b, t) {
        if (kfStale && kfList) api.setFrames(kfList);   // (the cartoon changed since the frames' ribbons were made)
        if (!kf || !kf[a]) return;
        const A = kf[a], B = kf[b] || A, s = 1 - t, xa = A.xyz, xb = B.xyz;
        for (let i = 0; i < xa.length; i++) X[i] = s * xa[i] + t * xb[i];
        if (A !== B && t > 0 && A.mesh === B.mesh) {      // the ribbon's vertices and normals mixed (the shader normalises)
          const ra = A.rib, rb = B.rib;
          if (!kfMix || kfMix.pos.length !== ra.pos.length) kfMix = {pos: new Float32Array(ra.pos.length), nrm: new Float32Array(ra.nrm.length)};
          const P = kfMix.pos, N = kfMix.nrm, pa = ra.pos, pb = rb.pos, na = ra.nrm, nb = rb.nrm;
          for (let i = 0; i < P.length; i++) { P[i] = s * pa[i] + t * pb[i]; N[i] = s * na[i] + t * nb[i]; }
          if (kfMesh !== A.mesh) { showRibbon(ra); kfMesh = A.mesh; }
          ribMix = {a: ra, b: rb, t};
          gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, P);
          gl.bindBuffer(gl.ARRAY_BUFFER, bNrm); gl.bufferSubData(gl.ARRAY_BUFFER, 0, N); gl.bindBuffer(gl.ARRAY_BUFFER, null);
          kfShown = null; st.ribPos = P; st.ribNrm = N; shapeChanged();
        } else {
          const f = t < 0.5 ? A : B;
          ribMix = null;
          if (kfShown !== f) { showRibbon(f.rib); kfShown = f; kfMesh = f.mesh; }
        }
        // the capsules' ends follow their atoms (the same bonds: a model without bonds finds them by distance, 145 ms
        // for a ribosome's 219k atoms - every frame of the motion it was the cost)
        for (const [c, buf] of [[caps, bGeo], [capsAll, bGeoAll]]) {
          if (!c || !c.n) continue;
          capGeo(c);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, c.geo); gl.bindBuffer(gl.ARRAY_BUFFER, null);
        }
        st.xyzRev++; shapeChanged();
        if (nuc) buildNuc(ctxFlags());                // (the nucleotides' shapes made again on the frame's atoms)
        viewer.redraw();
      },
      // the map coloured by the model: {on, radius (A)}; follows the model's colouring (colorBy) and its atoms as they move
      surfaceField(f) { st.field = f || null; st.fieldRev = (st.fieldRev || 0) + 1; if (st.scol.on) applyScolSoon(0); },
      mapByModel(o = {}) {
        if (o.on !== undefined) st.scol.on = !!o.on; if (o.radius !== undefined) st.scol.radius = +o.radius;
        if (o.keep !== undefined) { const k = o.keep ? Array.from(o.keep).join('') : ''; if (k !== (st.scol.keepSig || '')) { st.scol.keep = o.keep || null; st.scol.keepSig = k; st.scol.keepRev = (st.scol.keepRev || 0) + 1; } }
        applyScolSoon(0);
      },
      // validation markers: data = modelmarkers.py's JSON (atom indices of this trace), show = {cis, rama, allowed, rot}
      setMarkers(data) { st.vmarks = data || null; viewer.redraw(); },
      showMarkers(o = {}) { Object.assign(st.vshow, o); viewer.redraw(); },
      get markerState() { return Object.assign({}, st.vshow, {loaded: !!st.vmarks, n: st.vmarks ? {cis: (st.vmarks.cis || []).length, rama: (st.vmarks.rama || []).filter(r => r.cls === 0).length, allowed: (st.vmarks.rama || []).filter(r => r.cls === 1).length, rot: (st.vmarks.rotamer || []).length} : null}); },
      get mapByModelState() { return {on: st.scol.on, radius: st.scol.radius, ms: st.scolMs || 0}; },
      recolor() { st.colKey = ''; st.xyzRev++; rebuildCaps(); ribbonColours(); viewer.redraw(); },
      // the page's own colour per residue (RGB, 3 x residues, Uint8Array): colorBy 'custom' until another colorBy is set
      // (the map coloured by the model follows it too)
      // a colour per atom over the rule above (Uint8Array, 4 per atom: alpha 0 keeps the rule's; null: none) - the
      // Studio's element tables, carbons, waters' and ions' colours and its fade (studiocolour.js atomColours)
      atomColors(rgba, rebuild = true) {
        const A = rgba && rgba.length === 4 * n ? rgba : null, same = (a, b) => a === b || (a && b && a.length === b.length && a.every((v, i) => v === b[i]));
        if (same(A, st.atomCol || null)) return;
        st.atomCol = A;
        if (rebuild) { rebuildCaps(); viewer.redraw(); }
      },
      customColors(rgb) { st.custom = rgb; st.customRev = (st.customRev || 0) + 1; st.colorBy = 'custom'; st.colKey = ''; rebuildCaps(); ribbonColours(); if (st.scol.on) applyScolSoon(0); viewer.redraw(); },   // per-residue values changed in place (morphview.js: a new frame)
      // the residues a tool will take, tinted (list of residues; [] none); returns how many
      selection(list) {
        if (!(list && list.length) && !st.pick.some(v => v)) return 0;   // (nothing before, nothing now)
        st.pick.fill(0); let k = 0;
        for (const r of list || []) if (r >= 0 && r < nres && !st.pick[r]) { st.pick[r] = 1; k++; }
        st.pickRev++; st.colKey = ''; colours(); rebuildCaps(); ribbonColours(); if (st.scol.on) applyScolSoon(0); viewer.redraw(); return k;
      },
      get selected() { const L = []; for (let r = 0; r < nres; r++) if (st.pick[r]) L.push(r); return L; },
      get chosen() { return st.sel; },             // the residue in focus (its neighbours in sticks, the rest context), -1: none
      // a slab fixed in the model (on) or on the view's centre (off: its depth from the centre as it is now)
      slabAnchor(on) {
        const cam = viewer.camera(), hd = viewer.head; if (!cam || !hd) return;
        const k = Math.max(...G.gridOf(hd).ext) / boxA(hd), r = cam.rot;
        if (on) { const d = st.clip_depth_a * k; st.clip_anchor = [0, 1, 2].map(i => cam.ctr[i] + d * r[6 + i]); }
        else if (st.clip_anchor) { st.clip_depth_a = slabDepthA(); st.clip_anchor = null; }
        viewer.redraw();
      },
      get slabDepth() { return slabDepthA(); },
      // the clip's kept band along the view (A from the centre, positive toward the viewer; +-Infinity open) or null; an
      // atom the clip removes (tests, the Studio's labels and picks)
      get clipBand() { const B = clipBand(); return B ? Object.assign({}, B) : null; },
      clipped(i) { return i >= 0 && i < n && clippedAtom(i); },
      // a ligand, sugar or ion gone to (Go to, the sequence, a list): drawn from now on whatever the Ligands box says,
      // until that box is unticked; returns whether r is one (other residues: nothing changes)
      reveal(r) {
        if (!(r >= 0 && r < nres) || !G.isLigandKind(kinds[r])) return false;
        if (!st.lig[r]) { st.lig[r] = 1; if (!st.ligands) rebuildCaps(); viewer.redraw(); }
        return true;
      },
      editResidues(list) { st.edit.fill(0); for (const r of list || []) if (r >= 0 && r < nres) st.edit[r] = 1; rebuildCaps(); viewer.redraw(); },
      reps(codes) { st.rep = codes && codes.length === nres ? Uint8Array.from(codes) : new Uint8Array(nres); st.cart = null; rebuildCaps(); viewer.redraw(); },
      display({atoms = null, cartoon = null, keep = null} = {}) {
        st.rep = atoms && atoms.length === nres ? Uint8Array.from(atoms) : new Uint8Array(nres);
        st.cart = cartoon && cartoon.length === nres ? Uint8Array.from(cartoon) : new Uint8Array(nres).fill(1);
        st.keepBB = keep && keep.length === nres ? Uint8Array.from(keep) : null;   // (residues whose backbone is drawn over the cartoon)
        rebuildCaps(); viewer.redraw();
      },
      get displayState() { return {layered: !!st.cart, ribShown: st.ribShown ? Array.from(st.ribShown) : null, tethers: st.bbLeft ? Array.from(st.bbLeft.tethers) : [], caps: {n: caps.n, a0: Array.from(caps.a0), a1: Array.from(caps.a1), part: Array.from(caps.part)}, ribCapN: st.ribCapN}; },
      // a factor per residue on its balls' / spheres' radii (Studio size byattribute: studioattr.js), null: none
      radiusScale(f) {
        const F = f && f.length === nres ? Float32Array.from(f) : null, same = (a, b) => a === b || (a && b && a.every((v, i) => v === b[i]));
        if (!same(F, st.radScale || null)) { st.radScale = F; rebuildCaps(); viewer.redraw(); }
      },
      // the path tracer's finish per residue (Float32Array of modelgeom traceScene codes, 0: the view's; null: none) and
      // the map's ([roughness, reflectivity] or null): the Studio's per-object roughness / reflectivity
      materials(codes) {
        const M = codes && codes.length === nres && codes.some(v => v > 0) ? Float32Array.from(codes) : null;
        const same = (a, b) => a === b || (a && b && a.length === b.length && a.every((v, i) => v === b[i]));
        if (!same(M, st.resMat)) { st.resMat = M; st.matRev = (st.matRev || 0) + 1; viewer.redraw(); }
      },
      // a molecular surface's finish per model (the frame drawn from several models in surface style, each its own):
      // per-residue codes as materials() takes them, made into a volume of the nearest atom's finish (colourZone, the
      // radius of the colours by the model); null: none
      surfaceMaterials(codes) {
        const M = codes && codes.length === nres && codes.some(v => v > 0) ? Float32Array.from(codes) : null;
        const was = st.smat ? st.smat.codes : null;
        if (M === was || (M && was && M.length === was.length && M.every((v, i) => v === was[i]))) return;
        if (st.smat && st.smat.tex) gl.deleteTexture(st.smat.tex);
        st.smat = M ? {codes: M, key: '', tex: null, sq: null} : null;
        if (M) buildSmat();
        viewer.redraw();
      },
      // the molecular surface's opacity per residue (0.1 .. 1; -1: not the surface's) - one transparency no longer (Studio's
      // per-chain surfaces: a layer's transparency); null: the one opacity of the transparent look (salpha), as before
      surfaceOpacity(ops) {
        const M = ops && ops.length === nres && ops.some(v => v >= 0) ? Float32Array.from(ops) : null;
        const was = st.sop ? st.sop.ops : null;
        if (M === was || (M && was && M.length === was.length && M.every((v, i) => v === was[i]))) return;
        if (st.sop && st.sop.tex) gl.deleteTexture(st.sop.tex);
        st.sop = M ? {ops: M, key: '', tex: null, sq: null} : null;
        viewer.redraw();
      },
      get surfaceOpacityState() { return st.sop ? {ops: Array.from(st.sop.ops), built: !!st.sop.tex} : null; },
      // a colour of the surface alone per residue (Int32: 1 + 0xRRGGBB, 0 = the residue's colour); null: none
      surfaceColors(cols) {
        const M = cols && cols.length === nres && cols.some(v => v > 0) ? Int32Array.from(cols) : null, was = st.surfCols || null;
        if (M === was || (M && was && M.length === was.length && M.every((v, i) => v === was[i]))) return;
        st.surfCols = M; st.surfColRev = (st.surfColRev || 0) + 1;
        if (st.scol.on) applyScolSoon(0);
        viewer.redraw();
      },
      get finish() { return {codes: st.resMat ? Array.from(st.resMat) : null, map: st.mapMat || null, surface: st.smat ? Array.from(st.smat.codes) : null, grid: st.smat ? st.smat.stats || null : null}; },
      mapMaterial(rf) { const m = rf ? [Math.max(0.04, +rf[0]), +rf[1]] : null; if (String(m) !== String(st.mapMat || null)) { st.mapMat = m; viewer.redraw(); } },
      hideMap(on) { st.mapHidden = !!on; viewer.redraw(); },
      get mapHidden() { return st.mapHidden; },
      marks(list) { st.marks = list || []; viewer.redraw(); },
      // {cross, status, dashes: [{a, b (atoms), color (or a function of the length in A), label, dash, width}], ghosts: [{xyz, pairs, color, alpha}]}
      overlay(o) { st.ov = Object.assign(st.ov || {}, o || {}); viewer.redraw(); },
      get overlays() { return st.ov || {}; },
      get labelBoxes() { return (st.labelBoxes || []).map(b => Object.assign({}, b)); },   // (the dash labels drawn: CSS px)
      tugLine(o) { st.tug = o || null; if (o && viewer.busy) viewer.busy(); viewer.redraw(); },
      // the atom drawn nearest to a pointer (client px): among the residues in sticks (the zone, the edited ones) or all atoms;
      // only (a Uint8Array per atom): those atoms alone, drawn as sticks or not (a live zone: pickLimit). Within ON_PX of
      // the pointer the atom nearest the eye wins - the one drawn there (by screen distance alone an atom behind it, or of
      // another residue in front of the zone, a pixel nearer on screen took the pick) -, else the nearest on screen
      atomNear(cx, cy, maxPx = 16, only = null) {
        const rc = mapCanvas.getBoundingClientRect(), x = cx - rc.left, y = cy - rc.top;
        let best = -1, bd = maxPx * maxPx, bz = Infinity, front = -1, fz = Infinity;
        const any = st.mode === 'sticks', on2 = Math.min(ON_PX, maxPx) ** 2, clip = !!clipBand();
        for (let i = 0; i < n; i++) {
          if (only) { if (!only[i]) continue; }
          else { const r = res[i]; if (!any && !st.edit[r] && !(st.sel >= 0 && st.resMask[r])) continue; }
          if (clip && clippedAtom(i)) continue;       // (the clip took it away: not drawn, not picked)
          const p = project(X[3 * i], X[3 * i + 1], X[3 * i + 2]); if (!p) continue;
          const d = (p.x - x) ** 2 + (p.y - y) ** 2;
          if (d <= on2 && p.z < fz) { front = i; fz = p.z; }
          if (d < bd - 4 || (Math.abs(d - bd) <= 4 && p.z < bz)) { best = i; bd = d; bz = p.z; }
        }
        if (front >= 0) return {atom: front, depth: fz, residue: res[front]};
        return best < 0 ? null : {atom: best, depth: bz, residue: res[best]};
      },
      // a live zone (modeledit.js): clicks, double-clicks and middle-clicks on the view pick only these atoms (the zone atom
      // nearest the pointer within LIM_PX); one anywhere else is refused - o.refuse(event, the residue under it or -1) -
      // and chooses, centres or resets nothing. null: every atom again. The same list (by identity) keeps its mask
      pickLimit(o) {
        if (!o || !o.atoms) { st.lim = null; return; }
        if (st.lim && st.lim.src === o.atoms && st.lim.n === n) { st.lim.refuse = o.refuse || null; return; }
        const m = new Uint8Array(n); for (const a of o.atoms) if (a >= 0 && a < n) m[a] = 1;
        st.lim = {src: o.atoms, n, mask: m, refuse: o.refuse || null};
      },
      get pickLimited() { return st.lim && st.lim.n === n ? st.lim.mask : null; },
      // the atom of the residue under the pointer (as drawn: ribbon, trace or sticks) nearest to it, within maxPx (within
      // ON_PX the one nearest the eye, as atomNear)
      atomAt(cx, cy, maxPx = 30) {
        const r = pickAt(cx, cy); if (r < 0) return null;
        const rc = mapCanvas.getBoundingClientRect(), x = cx - rc.left, y = cy - rc.top;
        let best = -1, bd = maxPx * maxPx, bz = 0, front = -1, fz = Infinity;
        const on2 = Math.min(ON_PX, maxPx) ** 2, clip = !!clipBand();
        for (let i = 0; i < n; i++) {
          if (res[i] !== r) continue;
          if (clip && clippedAtom(i)) continue;       // (a residue the plane cuts: only its atoms still drawn)
          const p = project(X[3 * i], X[3 * i + 1], X[3 * i + 2]); if (!p) continue;
          const d = (p.x - x) ** 2 + (p.y - y) ** 2;
          if (d <= on2 && p.z < fz) { front = i; fz = p.z; }
          if (d < bd) { best = i; bd = d; bz = p.z; }
        }
        if (front >= 0) return {atom: front, depth: fz, residue: r};
        return best < 0 ? null : {atom: best, depth: bz, residue: r};
      },
      // centre the view on a residue, keeping the zoom (double-click / middle-click)
      centre(r) { const c = residueBox(r); if (!c) return; if (r === st.sel && st.area) { selectResidue(r); rebuildCaps(); } flyTo(c, vst.dist, [0, 0], true); },
      // a pointer (client px) at a view depth -> voxel coordinates of the map file (project's inverse)
      unproject(cx, cy, depth) {
        const hd = viewer.head, cam = viewer.camera(); if (!hd || !cam) return null;
        const rc = mapCanvas.getBoundingClientRect(), W = cv.clientWidth, H = cv.clientHeight, tw = st.clip === 'beside' ? W / 2 : W, asp = tw / Math.max(H, 1);
        const ux = 2 * (cx - rc.left) / tw - 1, uy = 1 - 2 * (cy - rc.top) / H;
        const F = cam.focal || 1.8, c0 = ux * depth * asp / F - cam.pan[0], c1 = uy * depth / F - cam.pan[1], c2 = cam.dist - depth, r = cam.rot;
        const p = [r[0] * c0 + r[3] * c1 + r[6] * c2 + cam.ctr[0], r[1] * c0 + r[4] * c1 + r[7] * c2 + cam.ctr[1], r[2] * c0 + r[5] * c1 + r[8] * c2 + cam.ctr[2]];
        const {s, o} = G.voxToBox(hd);
        return [(p[0] - o[0]) / s[0], (p[1] - o[1]) / s[1], (p[2] - o[2]) / s[2]];
      },
      atomResidue(i) { return res[i]; },
      // the residue nearest the view's centre of rotation (Coot's R: refine at the centre); protein / nucleic first
      centreResidue(maxA = 8) {
        const hd = viewer.head; if (!hd || !n) return -1;
        const {s, o} = G.voxToBox(hd), c = vst.ctr, v = [0, 1, 2].map(k => (c[k] - o[k]) / s[k]), ap = T.apix || 1;
        let best = -1, bd = (maxA / ap) ** 2;
        for (let i = 0; i < n; i++) {
          const k = kinds[res[i]]; if (k === G.WATER) continue;
          const d = (X[3 * i] - v[0]) ** 2 + (X[3 * i + 1] - v[1]) ** 2 + (X[3 * i + 2] - v[2]) ** 2;
          if (d < bd) { bd = d; best = i; }
        }
        return best < 0 ? -1 : res[best];
      },
      // the map voxel at the view's centre of rotation (a water / ion placed there)
      centreVox() { const hd = viewer.head; if (!hd) return null; const {s, o} = G.voxToBox(hd); return [0, 1, 2].map(k => (vst.ctr[k] - o[k]) / s[k]); },
      // a new model (the edits added or removed atoms): every buffer made again from it; the camera stays
      setTrace(t) {
        T = t; n = T.n_atoms; res = T.res; X = T.xyz; R = T.residues || {}; nres = (R.key || []).length; st.xyzRev++; kf = null; kfList = null; kfStale = false; ribSides = null;
        st.lim = null;                                // (a zone limit names atoms of the trace before: its editor sets it again)
        kinds = G.kinds(T); by = G.atomsByResidue(T); ss = ssOf();
        instInit();                                   // (a new trace: its own copies, if any)
        st.resMask = new Uint8Array(nres); st.lig = new Uint8Array(nres); st.edit = new Uint8Array(nres); st.rep = new Uint8Array(nres); st.cart = st.cart ? new Uint8Array(nres).fill(1) : null; st.pick = new Uint8Array(nres); st.pickRev++; st.colKey = ''; st.zoneKey = ''; st.hover = -1; st.marks = [];
        if (st.sel >= nres) st.sel = -1;
        if (st.focused >= nres) st.focused = -1;
        if (st.zone.around >= nres) st.zone.around = -1;
        api.residues = nres;
        if (st.sel >= 0) { if (st.area) setArea(st.area); else selectResidue(st.sel); }
        rebuildRibbon(); rebuildCaps(); setFog();
        if (st.zone.on) applyZoneSoon(0);
        viewer.redraw();
      },
      get trace() { return T; },
      // the drawing's revisions (coordinates, shapes - the occlusion's key -, anything drawn - the ray tracer's): checks
      // that an edit moves them (scripts/modeledit_check.py)
      get revs() { return {xyz: st.xyzRev, shape: st.shapeRev, geo: st.geoRev}; },
      // the cartoon: shape (modelgeom.ribbon's: one for all or {styles, of}) and set (Uint8Array per residue: 0 coil,
      // 1 helix, 2 strand, 255 computed); null: the default. key: names shape and set (the page's own: no pass over the
      // residues to compare); the ribbon is made again only when it changes. preview (a slider dragged): a coarser ribbon
      // (PREVIEW_LOD by size), the full one when the same key comes without it. Only the ribbon is made again (its colours,
      // the caps at its cuts; the sticks only where a bridge ends on it: showRibbon); a motion's frames are marked and made
      // again when next shown (blendFrames)
      setCartoon(shape, set, {key = null, preview = false} = {}) {
        if (key == null) key = JSON.stringify(shape || null) + '|' + (set ? set.length + ':' + set.reduce((h, v, i) => (h * 31 + v * (i + 1)) >>> 0, 7) : '');
        const k2 = key + (preview ? '|p' : '');
        if (k2 === st.cartoonKey) return false;
        st.cartoonKey = k2; cartoonShape = shape || null; ssSet = set || null; ss = ssOf();
        cartoonLod = preview ? previewLod() : null; st.stats.cartoon_preview = !!preview;
        rebuildRibbon();
        if (nuc) buildNuc(ctxFlags());                // (the tubes to the bases: the nucleic tube's diameter)
        if (kf) kfStale = true;
        viewer.redraw();
        return true;
      },
      get secondary() { return ss; },
      // the ribbon's point and frame at residue r (modelgeom ribbonAnchor: p in the trace's voxels, unit t, side, n), or
      // null off the ribbon - where a tether from a side chain meets the cartoon (the ribbon as last made: a motion's
      // blended frames move its vertices, not this)
      ribbonAnchor(r) { return G.ribbonAnchor(rib, r); },
      frame() {
        const m = modelCentre(); if (!m) return 0;
        const L = Math.hypot(...m.c);
        if (L > 1e-3) {
          const u = m.c.map(x => x / L), ax = [-u[1], u[0], 0], s_ = Math.hypot(ax[0], ax[1]);
          const ang = Math.acos(Math.max(-1, Math.min(1, u[2]))), k = s_ > 1e-9 ? ax.map(x => x / s_) : [1, 0, 0], h = Math.sin(ang / 2);
          vst.q = [k[0] * h, k[1] * h, k[2] * h, Math.cos(ang / 2)];
        }
        viewer.setCenter([0, 0, 0], 0.3); viewer.setPan(0, 0); viewer.setDist(Math.max(0.3, L + 2.6 * m.rad));
        return m.rad;
      },
      // the whole model in view, at the turn it has: centre of the box, about 85 % of the height
      home() {
        const m = modelCentre(); if (!m) return;
        viewer.setCenter([0, 0, 0], 0.3); viewer.setPan(0, 0); viewer.setDist(Math.max(0.3, Math.hypot(...m.c) + 2.1 * m.rad));
      },
      dispose() {
        if (st.dead) return;
        st.dead = true; clearTimeout(st.zoneTimer); cancelAnimationFrame(fly);
        viewer.sceneTracer = null; viewer.scenePass = null; vst.sceneAuxWanted = false; viewer.onFrame = null; vst.pointAt = null; vst.pointAtOwnsClicks = false; vst.releaseExportTargets = null; vst.lineTex = null; vst.lineDepth = null; cv.remove(); clearTimeout(pendTimer);
        vst.surfaceNow = () => vst.surfaceMode;
        for (const t of [texBN, texBP, st.smat && st.smat.tex, st.sop && st.sop.tex, ovs.tex]) if (t) gl.deleteTexture(t);
        for (const [ev, f] of [['pointerdown', onDown], ['pointerup', onUp], ['pointermove', onMove], ['pointerleave', onLeave], ['pointerdown', onMidDown], ['pointerup', onMidUp]]) mapCanvas.removeEventListener(ev, f);
        dblHost.removeEventListener('dblclick', onDbl, true);
        for (const [ev, f] of [['pointerdown', onCDown], ['pointermove', onCMove], ['pointerup', onCUp], ['pointercancel', onCUp], ['contextmenu', onCtx]]) dblHost.removeEventListener(ev, f, true);
        dblHost.removeEventListener('wheel', onCWheel, {capture: true});
        for (const t of targets.values()) freeTarget(t); targets.clear();
        msFree(); for (const p of [pCapSh, pMeshSh, pMsl]) if (p) gl.deleteProgram(p);
        if (texZ) gl.deleteTexture(texZ);
        gl.deleteTexture(dummyZ); gl.deleteTexture(dummyT2); gl.deleteTexture(dummyS); if (texS) gl.deleteTexture(texS);
        for (const b of [bBoxV, bBoxI, bGeo, bCol, bGeoAll, bColAll, bPos, bNrm, bRes, bIdx, bRibCol, bGeoEx, bColEx, bLineQ, bLineS, bAutoS, bRibCap, bShP, bShN, bShC, bShR, bNuP, bNuN, bNuC, bNuR, bNuI, bGeoNu, bColNu]) gl.deleteBuffer(b);
        for (const v of [vaoCap, vaoCapAll, vaoMesh, vaoEx, vaoLine, vaoAuto, vaoRibCap, vaoShape, vaoNuc, vaoNuCap]) gl.deleteVertexArray(v);
        for (const L of meshLayers.values()) { gl.deleteVertexArray(L.vao); gl.deleteBuffer(L.buf); }
        for (const b of [bOtP, bOtN, bOtC, bOtR, bGeoOt, bColOt]) gl.deleteBuffer(b);
        gl.deleteVertexArray(vaoOt); gl.deleteVertexArray(vaoOtCap);
        for (const p of [pCap, pMesh, pComp, pAA, pLine, pCopy]) gl.deleteProgram(p);
        if (pSelOut) gl.deleteProgram(pSelOut); gl.deleteTexture(texSel);
        if (pCompK) gl.deleteProgram(pCompK);
        if (pCompKSoon) { gl.deleteProgram(pCompKSoon); pCompKSoon = null; }
        instFree();
        if (texRC) gl.deleteTexture(texRC);
        for (const p of [pMeshI, pMeshShI]) if (p) gl.deleteProgram(p);
      },
    };
    function selectResidue(r) {
      st.sel = r; st.area = null;
      if (r < 0) { st.resMask.fill(0); return; }
      st.resMask = G.nearResidues(T, r, st.nbr_a, 1, by);
    }
    // the active area follows the view's centre when it moves off the chosen residue (a middle-drag, a touchpad move,
    // centreAt, Back): the residues within nbr_a + 2 A of the centre in sticks, the rest context - what a click there shows,
    // the chosen residue kept. A residue chosen or centred makes its own area again (selectResidue).
    function setArea(p) { st.area = p; st.resMask = G.nearPoint(T, p, st.nbr_a + 2); }
    let areaT = 0, areaT0 = 0, areaMs = 0;
    function areaNow(ctr) {                          // ctr: box units (default the view's centre)
      clearTimeout(areaT); areaT = 0;
      const hd = viewer.head; if (st.dead || st.sel < 0 || !hd) return;
      const t0 = performance.now(), {s, o} = G.voxToBox(hd), c = ctr || vst.ctr, was = st.resMask;
      setArea([0, 1, 2].map(k => (c[k] - o[k]) / s[k]));
      if (was.length !== st.resMask.length || was.some((v, k) => v !== st.resMask[k])) rebuildCaps();
      areaT0 = performance.now(); areaMs = areaT0 - t0;
      viewer.redraw();
    }
    // while the centre moves: at most every 120 ms (or 4 rebuilds' time on a large model), the last position always
    const areaSoon = () => { if (st.sel >= 0 && !areaT) areaT = setTimeout(() => areaNow(), Math.max(0, Math.max(120, 4 * areaMs) - (performance.now() - areaT0))); };
    setFog(); rebuildCaps();
    vst.sceneAuxWanted = true;                       // (the scene target's aux texture for the composite's fades: scene())
    viewer.scenePass = scene;
    vst.surfaceNow = () => (st.mapHidden ? 'mesh' : st.surface);     // (volume.js: a lost context while solid / transparent)
    viewer.sceneTracer = tracer;
    // the focus of depth of field (volume.js focusAt): the drawn atom under the pointer, in box units
    vst.pointAtOwnsClicks = true;
    // an export's retry at 1x (volume.js): the targets only exports used freed first (the 2x ones held 150 MB at 900 x 900)
    vst.releaseExportTargets = () => { for (const [key, t] of [...targets]) if (!t.usedLive) { freeTarget(t); targets.delete(key); } };
    vst.pointAt = (cx, cy) => {
      const a = st.dead || !vst.head ? null : api.atomAt(cx, cy, 24); if (!a) return null;
      const {s, o} = G.voxToBox(vst.head), i = a.atom;
      return [X[3 * i] * s[0] + o[0], X[3 * i + 1] * s[1] + o[1], X[3 * i + 2] * s[2] + o[2]];
    };
    viewer.onFrame = labels;
    viewer.redraw();
    return api;
  }
  // the atoms a molecular surface's finish volume is made of (buildSmat): a residue with a surface's code (codes per
  // residue, 0: none), no water (the surface leaves waters out: studio.py; one beside another surface took its cells) and
  // no hydrogen (colourZone skips those itself)
  function surfaceAtomKeep(T, codes) {
    const kinds = G.kinds(T), res = T.res;
    return a => codes[res[a]] > 0 && kinds[res[a]] !== G.WATER;
  }
  const M = {attach, prewarm, surfaceAtomKeep, traceSource: o => FS_TRACE(!!(o && o.volumetric), !!(o && o.specks)), compSource: () => FS_COMP()};        // (traceSource, compSource: the tests read them)
  if (window.CelerisModelGeom) Object.assign(M, {CHAIN: G.CHAIN, ELEM: G.ELEM, RANGE: G.RANGE, RAMP: G.RAMP});
  window.CelerisModelView = M;
})();
