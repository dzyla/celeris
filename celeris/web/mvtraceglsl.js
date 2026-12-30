// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Map + model view, part 2 of modelview.js: the model lighting's shaders (depth maps, FS_MSL) and the path
// tracer of the map and the model as one scene (FS_TRACE: the BVH walk, surfaces, the main shaders).
(function () {
  'use strict';
  const MP = window.CelerisModelViewParts;          // this script's parts so far (modelview.js: the list)
  const {FOG_GLSL, INST_GLSL} = MP;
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
  Object.assign(MP, {VS_CAP_SH, FS_CAP_SH, VS_MESH_SH, VS_MESH_SH_I, FS_MESH_SH, FS_MSL, FS_TRACE});
})();
