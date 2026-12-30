// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 4 of volume.js: the path tracer's shared GLSL - RAY_GLSL (random numbers, lights, environment,
// the outputs every tracer writes) and VOL_GLSL (the volumetric media: cloud, haze, specks).
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {FS} = VP;
  // Path tracing (progressive: one sample per pixel per frame, averaged by FS_ACCUM). RAY_GLSL (the shared part: FS's
  // declarations, the random numbers, the material, the environment) is also the head of a page's own scene tracer
  // (state.tracer, modelview.js: map and model through a BVH). FS_RAY marches the map's isosurface; a page scene without its
  // own tracer (state.traceScene: placescene.js's molecules) gives its first hits exactly from its raster G-buffer (rtCol
  // albedo, rtDep depth, rtNorm view-space normal, read at the sample's jittered pixel, which antialiases its edges) and a
  // voxel proxy for the rays after them (rtVox: RGB albedo premultiplied by A, A the occupancy, 0.5 at the surface). A
  // transparent map surface is kept at each crossing with its opacity (stochastic transparency: the average over samples is
  // the layered look of the regular renderer). rtOver: the scene's first hit is traced only where it is the front-most
  // thing of the regular picture (the scene texture's depth code); elsewhere the regular picture shows (Place molecules:
  // tomogram slices and slabs are not surfaces). Linear radiance / coverage are accumulated separately from surface depth.
  // (highp int: FS leaves ints at the fragment default, mediump; NVIDIA's Vulkan driver then runs the xorshift in 16 bits and
  // the bounce directions repeat - crevices came out black on an RTX 5090, not on SwiftShader)
  // Random numbers from an Owen-scrambled Sobol sequence (rtQmc; hash-based scrambling,
  // Burley 2020: 2D Sobol points per pair of dimensions, each pair's order shuffled and its values scrambled by a hash of
  // the pixel and the pair), so a pixel's samples are stratified (jitter, the light's disc, the bounce) - the xorshift's
  // white noise is the fallback (rtQmc 0, the classic look). Studio lights (rtLights): the key plus a fill and a rim light,
  // one picked per hit by strength (one shadow ray), a soft dome fixed to the camera; ambient occlusion's reach
  // (rtAO: a bounce ray that meets nothing within the reach sees the environment) and strength. A tracer's main calls
  // rtBegin() first and rtEnd(radiance, coverage) last (rtFirst at its first hit): besides the colour it writes the
  // first hit's normal / depth code (rtAux) and albedo + the sample's squared luminance (rtAlb) for the denoiser.
  const RAY_GLSL = FS.slice(0, FS.indexOf('  void main()')).replace('in vec2 uv; out vec4 o;', 'in vec2 uv; layout(location = 0) out vec4 o;') + `
  precision highp int;
  // RT_OUT: unset, the tracer writes its three outputs at once (o, rtAux, rtAlb); 0 / 1 / 2, one
  // output each - the colour (+ coverage), the first hit's normal + depth code, its albedo x coverage - with 1 and 2
  // ending the path at its first hit (rtFirstOnly; the same numbers up to it, so the same first hit). ANGLE's Direct3D
  // backend compiles a program for one output at link time (its worker threads: KHR_parallel_shader_compile) and every
  // other output layout at the first draw that uses it, on the GPU process's main thread: the three outputs drawn at once
  // froze the browser for the whole compile (WARP, FS_RAY_MAP: 19 s at link, then 18 s at the first sample)
#ifndef RT_OUT
#define RT_OUT -1
#endif
  const bool rtFirstOnly = RT_OUT > 0;
#if RT_OUT >= 0
  vec4 rtAux; vec4 rtAlb;
#else
  layout(location = 1) out vec4 rtAux; layout(location = 2) out vec4 rtAlb;
#endif
  uniform bool rtAuxOff;          // past the first AUX_N samples: rtAux adds nothing (the targets stay; a new layout = a compile)
  uniform int sampleIndex; uniform int bounceCount; uniform vec2 resolution;
  uniform vec4 material; // roughness, dielectric reflectivity, light angular radius, environment
  uniform float aperture; uniform float focusDistance;
  uniform int rtQmc;              // 1: Owen-scrambled Sobol numbers, 0: xorshift (classic)
  uniform int rtLightMode;        // 0 classic (key + sky + a 0.12 unshadowed fill), 1 the studio lights and dome
  uniform vec4 rtFill; uniform vec4 rtRim;    // camera-space directions, w: strength
  uniform vec4 rtSizes;           // angular radius of the fill, the rim; the unshadowed fill share; the dome's floor
  uniform vec2 rtAO;              // ambient occlusion: reach (box units; <= 0 unlimited), strength 0..1
  uniform int rtTone; uniform float rtExpo;      // the screen pass's tone map (0 exponential, 1 filmic, 2 agx, 3 neutral) and exposure
  // the scene's own lights (Studio lights, rtLightsOf): kind in rtLP.w - 0 sun (rtLP.xyz its camera-space direction, rtLC.w
  // its disc's angular radius), 1 point, 2 spot, 3 area (rtLP.xyz the position in box units); rtLC.rgb colour x intensity
  // x the key's unit; rtLC.w the ball's radius (box units); rtLD.xyz the axis toward what it lights, rtLD.w the spot's
  // cos(outer) / the area's half width; rtLE.x the spot's cos(inner) / the area's half height, rtLE.y the area's shape
  // (0 rect, 1 disk), rtLE.z the distance at which the intensity holds (its target's)
  uniform int rtNL; uniform vec4 rtLP[8]; uniform vec4 rtLC[8]; uniform vec4 rtLD[8]; uniform vec4 rtLE[8];
  uniform vec3 rtEnvLo; uniform vec3 rtEnvHi;    // the studio dome's colours at its floor and top (rtEnv x its strength)
  uniform vec4 rtFloorP; uniform int rtFloorMode;   // a floor across the camera's up (xyz, world), at w along it; 1 shadow catcher, 2 floor
  uniform vec2 rtFloorR;          // the floor fades out between these distances from the centre of rotation (along it)
  vec3 rtHitP = vec3(0.0);        // the point a directLight call lights (set by the caller)
  float rtLightT = 1e9;           // how far its shadow ray looks (a light's distance; 1e9 for the sun-like ones)
  // The clip: what the regular picture cuts away is not in the
  // traced scene for any ray - camera, shadow, bounce, the cloud's walks - as ChimeraX's clip planes remove it. Kept:
  // rtClipD.x <= dot(p - ctr, rtClipN) <= rtClipD.y (rtClipN unit, box units; +-1e30: no plane on that side). rtClipM
  // bits: 1 on (0: every clip function a no-op - the programs' pictures of before), 2 a solid map's cut face closed
  // (cap: the plane where a ray enters the slab inside the density), 4 the sticks' (a capsule entered before the slab).
  // A surface left open is seen through the cut from inside, as the regular picture shows it. Uniforms, no variant.
  uniform int rtClipM; uniform vec3 rtClipN; uniform vec2 rtClipD;
  // the ray o + t d narrowed to the slab: [t0, t1] -> its part inside (false: none); entered: t0 moved onto a plane
  bool clipRay(vec3 o, vec3 d, inout float t0, inout float t1, out bool entered) {
    entered = false;
    if (rtClipM == 0) return true;
    float s = dot(o - ctr, rtClipN), v = dot(d, rtClipN);
    if (abs(v) < 1e-12) return s >= rtClipD.x && s <= rtClipD.y;
    float a = (rtClipD.x - s) / v, b = (rtClipD.y - s) / v, ta = min(a, b), tb = max(a, b);
    if (ta > t0) { t0 = ta; entered = true; }
    t1 = min(t1, tb);
    return t1 >= t0;
  }
  // a cap's normal at the plane a ray entered the slab through (facing the ray)
  vec3 clipCapN(vec3 d) { return dot(d, rtClipN) < 0.0 ? rtClipN : -rtClipN; }
  uint rng; uint qSeed; int qDim; float qSpare; bool qHas;
  uint hashU(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
  uint revBits(uint v) {
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1); v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4); v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);
    return (v >> 16) | (v << 16);
  }
  uint owen(uint x, uint seed) {                   // nested uniform scramble (Laine-Karras permutation on reversed bits)
    x = revBits(x); x += seed; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u;
    return revBits(x);
  }
  // Sobol's second dimension (the Pascal matrix mod 2: bit j of the result's reverse is the parity of i's bits k whose
  // index is a superset of j's - Lucas), five shift-xor steps instead of a loop of up to 32 (rt-startup; the same numbers
  // as the loop, tests/test_viewer_graphics.py; ANGLE D3D11's compile of the colour tracer 8.2 -> 8.0 s: not the cost)
  uint sobol1(uint i) {
    i ^= (i >> 1) & 0x55555555u; i ^= (i >> 2) & 0x33333333u; i ^= (i >> 4) & 0x0F0F0F0Fu; i ^= (i >> 8) & 0x00FF00FFu; i ^= (i >> 16) & 0x0000FFFFu;
    return revBits(i);
  }
  // sample "index" of a 2D Owen-scrambled Sobol sequence (scramble "s"): the first two Sobol dimensions of the shuffled index
  vec2 sobolPair(uint index, uint s) {
    uint i = owen(index, s);
    return vec2(float(owen(revBits(i), hashU(s ^ 0xa511e9b3u))), float(owen(sobol1(i), hashU(s ^ 0x63d83595u)))) * (1.0 / 4294967296.0);
  }
  vec2 random2() {
    if (rtQmc == 0) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; float a = float(rng) * (1.0 / 4294967296.0);
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return vec2(a, float(rng) * (1.0 / 4294967296.0)); }
    uint s = hashU(qSeed ^ (uint(qDim) * 0x9E3779B9u)); qDim++; qHas = false;
    return sobolPair(uint(sampleIndex), s);
  }
  float randomFloat() {
    if (rtQmc == 0) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return float(rng) * (1.0 / 4294967296.0); }
    if (qHas) { qHas = false; return qSpare; }
    vec2 r = random2(); qSpare = r.y; qHas = true; return r.x;
  }
  vec2 rtJitter; vec3 rtN; float rtZ; vec3 rtA;
  void rtBegin() {
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    rng = (pixel.x * 1973u + pixel.y * 9277u + uint(sampleIndex + 1) * 26699u) | 1u;
    if (rtQmc == 0) { randomFloat(); randomFloat(); }
    qSeed = hashU(pixel.x * 0x8da6b343u ^ hashU(pixel.y + 0x68e31da4u)); qDim = 0; qHas = false;
    rtJitter = random2() - 0.5; rtN = vec3(0.0); rtZ = 1.0; rtA = vec3(0.0);
    rtAux = vec4(0.0, 0.0, 0.0, 1.0); rtAlb = vec4(0.0);
  }
  // the first hit of the camera ray: normal, distance along the ray (-> the depth code (t - dist + 1) / 2), albedo (linear)
  void rtFirst(vec3 n, float t, vec3 albedo) { rtN = n; rtZ = clamp((t - dist + 1.0) * 0.5, 0.0, 0.999); rtA = albedo; }
  void rtEnd(vec3 radiance, float coverage) {
    vec3 c = min(radiance, vec3(32.0)) * coverage;
    o = vec4(c, coverage);
    rtAux = rtAuxOff ? vec4(0.0) : vec4(rtN, rtZ);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    rtAlb = vec4(rtA * coverage, l * l);
#if RT_OUT == 1
    o = vec4(rtN, rtZ);
#elif RT_OUT == 2
    o = vec4(rtA * coverage, 0.0);                // (the squared luminance: FS_SPLIT from the colour pass)
#endif
  }
  // the camera ray through this sample's point of the pixel (the eye, its origin on the lens with an aperture, direction)
  void cameraRay(bool lens, out vec3 eye, out vec3 origin, out vec3 direction) {
    eye = ctr + rot * vec3(-pan.x, -pan.y, dist); origin = eye;
    direction = normalize(rot * vec3((uv.x + 2.0 * rtJitter.x / resolution.x) * aspect, uv.y + 2.0 * rtJitter.y / resolution.y, -focal));
    if (!lens || (aperture <= 0.0 && rtQmc != 0)) return;    // (xorshift: the lens's numbers drawn anyway, as before)
    vec3 forward = rot * vec3(0, 0, -1);
    vec3 focalPoint = origin + direction * focusDistance / max(dot(direction, forward), 0.05);
    vec2 r = random2(); if (aperture <= 0.0) return;
    float phi = 6.2831853 * r.x, lensR = aperture * sqrt(r.y);
    origin += rot * vec3(lensR * cos(phi), lensR * sin(phi), 0);
    direction = normalize(focalPoint - origin);
  }
  mat3 basis(vec3 n) {
    vec3 a = normalize(cross(abs(n.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0), n));
    return mat3(a, cross(n,a), n);
  }
  vec3 cosineDirection(vec3 n) {
    vec2 r = random2(); float phi = 6.2831853*r.x, u = r.y;
    return basis(n)*vec3(sqrt(u)*cos(phi),sqrt(u)*sin(phi),sqrt(1.0-u));
  }
  float distribution(float nh, float alpha2) {
    float denom=(1.0-nh*nh)+alpha2*nh*nh;
    return alpha2 / max(3.14159265*denom*denom,1e-20);
  }
  float smith(float nd, float alpha2) {
    return 2.0*nd/max(nd+sqrt(alpha2+(1.0-alpha2)*nd*nd),1e-6);
  }
  // the finish of the surface hit last (roughness, reflectivity): a scene tracer sets hitMat per hit (the Studio's
  // per-object finish, modelview.js); x < 0: the view's own (material.xy)
  vec2 hitMat = vec2(-1.0);
  vec2 surfMat() { return hitMat.x >= 0.0 ? hitMat : material.xy; }
  // the specular lobe's share of the bounces: none for a matte surface (reflectivity 0 since rt-quality: pure Lambert)
  float specShare() { float r = surfMat().y; return r <= 0.0 ? 0.0 : clamp(r, 0.1, 0.9); }
  vec3 bsdf(vec3 n, vec3 v, vec3 l, vec3 c, out float pdf) {
    float nl=max(dot(n,l),0.0), nv=max(dot(n,v),0.0001);
    if (nl<=0.0) {pdf=1.0;return vec3(0);}
    float ps=specShare();
    if (ps<=0.0) {pdf=nl/3.14159265;return c/3.14159265;}
    vec3 h=normalize(v+l);
    float nh=max(dot(n,h),0.0), vh=max(dot(v,h),0.0001);
    vec2 m=surfMat(); float a2=pow(m.x,4.0), D=distribution(nh,a2);
    float F=m.y+(1.0-m.y)*pow(1.0-vh,5.0);
    pdf=(1.0-ps)*nl/3.14159265+ps*D*nh/(4.0*vh);
    return c*((1.0-F)/3.14159265)+vec3(D*smith(nv,a2)*smith(nl,a2)*F/max(4.0*nv*nl,1e-6));
  }
  vec3 nextDirection(vec3 n, vec3 v) {
    float ps=specShare();
    if (ps<=0.0 || randomFloat()>=ps) return cosineDirection(n);
    vec2 r=random2(); float phi=6.2831853*r.x, u=r.y, a2=pow(surfMat().x,4.0);
    float ct=sqrt((1.0-u)/max((1.0-u)+a2*u,1e-8));
    vec3 h=basis(n)*vec3(sqrt(max(0.0,1.0-ct*ct))*cos(phi),sqrt(max(0.0,1.0-ct*ct))*sin(phi),ct);
    return reflect(-v,h);
  }
  // classic: a sky over the box's y; studio: a neutral dome over the camera's up, rtSizes.w at its floor (colours stay true)
  vec3 environment(vec3 direction) {
    if (rtLightMode == 0) return material.w*lightParams.x*mix(vec3(0.16,0.17,0.19),vec3(1.0,1.04,1.12),smoothstep(-0.5,1.0,direction.y));
    float up = dot(direction, rot * vec3(0, 1, 0));
    return material.w*lightParams.x*mix(rtEnvLo, rtEnvHi, smoothstep(-0.7, 0.8, up));
  }
  // the floor (rtFloorMode): where the ray meets the plane across the camera's up, -1 if it does not (going up or away)
  float floorT(vec3 o, vec3 d) {
    if (rtFloorMode == 0) return -1.0;
    float dn = dot(d, rtFloorP.xyz); if (dn >= -1e-5) return -1.0;
    float t = (rtFloorP.w - dot(o, rtFloorP.xyz)) / dn;
    return t > 0.0 ? t : -1.0;
  }
  // the floor's fade with the distance from the centre of rotation along it: no edge, no floor where nothing stands
  float floorFade(vec3 fp) { vec3 d = fp - ctr; d -= rtFloorP.xyz * dot(d, rtFloorP.xyz); return 1.0 - smoothstep(rtFloorR.x, rtFloorR.y, length(d)); }
  // the shadow catcher's shadow ray: toward a point of the key light's disc (soft edges that converge; the fill, rim and
  // scene lights picked at random made a noisy grey patch); 0 where the key lies below the floor
  float catcherRay(out vec3 L) {
    vec3 K = normalize(rot * keyDir); vec2 q = random2(); float ph = 6.2831853 * q.x, lr = material.z * sqrt(q.y);
    L = normalize(K + basis(K) * vec3(lr * cos(ph), lr * sin(ph), 0)); rtLightT = 1e9;
    return dot(L, rtFloorP.xyz);
  }
  // light k (rtNL) seen from rtHitP: the direction to a point of it in L (soft shadows: a point of its ball / disc /
  // rectangle), its radiance there (falling as the square of the distance, the spot's cone, the area's facing) and the
  // shadow ray's reach in rtLightT
  vec3 sceneLight(int k, out vec3 L) {
    vec4 P = rtLP[k], C = rtLC[k], D = rtLD[k], E = rtLE[k];
    vec2 q = random2();
    if (P.w < 0.5) {                               // a sun: a direction, its disc
      vec3 S = normalize(rot * P.xyz); float ph = 6.2831853 * q.x, lr = C.w * sqrt(q.y);
      L = normalize(S + basis(S) * vec3(lr * cos(ph), lr * sin(ph), 0)); rtLightT = 1e9; return C.rgb;
    }
    vec3 Q = P.xyz;
    if (P.w < 2.5) {                               // a point or a spot: a point of its ball's disc facing the hit
      vec3 a = normalize(rtHitP - P.xyz); float ph = 6.2831853 * q.x, lr = C.w * sqrt(q.y);
      Q += basis(a) * vec3(lr * cos(ph), lr * sin(ph), 0);
    } else {                                       // an area: a point of its rectangle or disc
      mat3 B = basis(normalize(D.xyz));
      vec2 u = E.y > 0.5 ? sqrt(q.y) * vec2(cos(6.2831853 * q.x), sin(6.2831853 * q.x)) : 2.0 * q - 1.0;
      Q += B * vec3(u.x * D.w, u.y * E.x, 0.0);
    }
    vec3 v = Q - rtHitP; float d = max(length(v), 1e-5); L = v / d; rtLightT = d * 0.999;
    float f = E.z * E.z / (d * d);
    if (P.w > 1.5 && P.w < 2.5) f *= smoothstep(D.w, max(E.x, D.w + 1e-4), dot(-L, normalize(D.xyz)));
    else if (P.w > 2.5) f *= max(dot(-L, normalize(D.xyz)), 0.0);
    return C.rgb * f;
  }
  // the unshadowed fill (Ambient light x Environment x rtSizes.z): deep inside a model the sky is all but hidden, and an
  // environment-lit view went black there where the regular renderer shows the chain
  vec3 ambientFill(vec3 n, vec3 c) { return c * environment(n) * rtSizes.z; }
  // the direct light at a hit, its shadow ray's direction in L: the key (lightParams.y), else one of key, fill and rim picked
  // by strength (one shadow ray a hit) - weighted back by the sum. (0: nothing to check)
  vec3 directLight(vec3 n, vec3 v, vec3 c, out vec3 L) {
    vec3 K = normalize(rot * keyDir);
    float wk = lightParams.y, wf = rtLightMode == 1 ? rtFill.w : 0.0, wr = rtLightMode == 1 ? rtRim.w : 0.0, sum = wk + wf + wr;
    L = K; rtLightT = 1e9;
    if (rtNL > 0) {                                // the scene's lights too: one of all picked by strength
      float wl = 0.0;
      for (int i = 0; i < 8; i++) { if (i >= rtNL) break; wl += dot(rtLC[i].rgb, vec3(0.3333)); }
      float all = sum + wl;
      if (all <= 0.0) return vec3(0.0);
      float u = randomFloat() * all;
      if (u >= sum) {
        u -= sum; int k = rtNL - 1; float wk2 = 1.0;
        for (int i = 0; i < 8; i++) { if (i >= rtNL) break; float w = dot(rtLC[i].rgb, vec3(0.3333)); if (u < w) { k = i; wk2 = w; break; } u -= w; }
        if (k == rtNL - 1) wk2 = dot(rtLC[k].rgb, vec3(0.3333));
        vec3 E = sceneLight(k, L);
        float nl = dot(n, L);
        if (nl <= 0.0 || wk2 <= 0.0) return vec3(0.0);
        float pdf;
        return bsdf(n, v, L, c, pdf) * nl * E * (all / wk2) * 3.0;
      }
      // (the key, fill or rim: as below, weighted by all instead of sum)
      vec3 D = K; float r = material.z;
      if (u >= wk && u < wk + wf) { D = normalize(rot * rtFill.xyz); r = rtSizes.x; }
      else if (u >= wk + wf) { D = normalize(rot * rtRim.xyz); r = rtSizes.y; }
      vec2 q = random2(); float ph = 6.2831853 * q.x, lr = r * sqrt(q.y);
      L = normalize(D + basis(D) * vec3(lr * cos(ph), lr * sin(ph), 0));
      float nl = dot(n, L);
      if (nl <= 0.0) return vec3(0.0);
      float pdf;
      return bsdf(n, v, L, c, pdf) * nl * all * 3.0;
    }
    if (sum <= 0.0) return vec3(0.0);
    vec3 D = K; float r = material.z;
    if (wf + wr > 0.0) {
      float u = randomFloat() * sum;
      if (u >= wk && u < wk + wf) { D = normalize(rot * rtFill.xyz); r = rtSizes.x; }
      else if (u >= wk + wf) { D = normalize(rot * rtRim.xyz); r = rtSizes.y; }
    }
    vec2 q = random2(); float ph = 6.2831853 * q.x, lr = r * sqrt(q.y);
    L = normalize(D + basis(D) * vec3(lr * cos(ph), lr * sin(ph), 0));
    float nl = dot(n, L);
    if (nl <= 0.0) return vec3(0.0);
    float pdf;
    return bsdf(n, v, L, c, pdf) * nl * sum * 3.0;
  }
  // a mesh surface: is this crossing (q in texture units, t along the ray) on a line where it meets the planes between
  // voxels (every stepVox voxels)? As FS draws them: about 1.4 px wide - the samples antialias them. Seen by camera rays only
  bool onMeshLine(vec3 q, float t, float stepVox) {
    vec3 gsz = vec3(textureSize(vol, 0)) / stepVox, gq = abs(fract(q * gsz) - 0.5);
    float lw = clamp(0.7 * t * pxk * max(max(gsz.x, gsz.y), gsz.z), 0.012, 0.08);
    return max(max(gq.x, gq.y), gq.z) > 0.5 - lw;
  }
  // the radiance the screen pass shows as display colour c (its tone map inverted, exposure included): a slice or an
  // edge drawn "as is" in the traced picture (before rt-quality only the exponential's inverse: under filmic the
  // tomogram's greys came out with a harder contrast)
  vec3 displayToRadiance(vec3 c) {
    c = clamp(c, 0.0, 0.995);
    vec3 x;
    if (rtTone == 0) x = -log(vec3(1.0) - pow(c, vec3(2.2)));
    else if (rtTone == 3) x = pow(c, vec3(2.2));
    else if (rtTone == 2) { x = pow(c, vec3(2.2)); x = x / max(vec3(1.0) - x, vec3(0.005)); }
    else {
      x = pow(c, vec3(2.2)); float m = max(max(x.r, x.g), x.b);
      if (m > 0.8) x *= (0.8 - 0.2 * log(max(1.0 - (m - 0.8) / 0.2, 1e-4))) / m;
    }
    return x / exp2(rtExpo);
  }
  // how far a bounce ray looks for what hides the environment (ambient occlusion's reach)
  float aoReach() { return rtAO.x > 0.0 ? rtAO.x : 1e9; }
  `;
  // Volumetric media: in a tracer compiled with VOLUMETRIC 1 only (a view with the cloud or
  // the haze on; volumetricOf) - with both off the tracers are the programs of before, so every scene draws as it did.
  // The tracer defines volD(q) (its density at texture point q: the zone's too) and volAlbedo(q) (the surface's colour
  // there, linear) before this part. Units: box units along the rays (t), map values 0..1 as in the texture.
  //  Cloud (vCloud 1 about the surface, 2 alone): a heterogeneous medium, extinction = vCloudP.z x clamp((v - lo) / (hi -
  //   lo)), single-scattering albedo its colour; free paths by delta (Woodcock) tracking and shadow rays' transmittance by
  //   ratio tracking, both against a majorant per 16-voxel block (vMaj: the block's largest value with a voxel about it -
  //   the iso level's skip grid cannot serve: the cloud lives below the level), walked block by block (a 3D DDA). A
  //   scattering event: the lights as directLight (one picked by strength, a shadow ray against the surfaces and the
  //   cloud) through the Henyey-Greenstein phase function (anisotropy vCloudP.w), then the path goes on in a direction
  //   drawn from the phase function (a bounce: the environment and the rest of the scene light the cloud).
  //  Haze (vHaze): a homogeneous medium in a slab across the view about the centre of rotation (vHazeP.zw: its near and
  //   far depth), lit by the same lights with their shadows - light shafts where the scene shadows it - and by the
  //   environment without them. Camera rays only, one in-scatter sample per path (its distance drawn analytically in
  //   proportion to sigma x transmittance over the segment before the first event); it dims shadow rays (hazeTr), not bounces.
  // The tracking's own random numbers are a hashed per-sample stream (vRand), not the Sobol dimensions: their count varies.
  const VOL_GLSL = `
  uniform int vCloud; uniform vec4 vCloudP; uniform vec4 vCloudC; uniform highp sampler3D vMaj;
  uniform int vHaze; uniform vec4 vHazeP; uniform vec3 vHazeC; uniform float vHazeW;
  // the haze's density at a lateral distance r from the view's axis through the centre: it fades out sideways (vHazeW:
  // the Gaussian's width; 0 none), so the background keeps its colour away from the particle
  float hazeSigma(float r) { return vHazeW > 0.0 ? vHazeP.x * exp(-0.5 * r * r / (vHazeW * vHazeW)) : vHazeP.x; }
  float hazeR(vec3 x) { vec3 f = rot * vec3(0.0, 0.0, -1.0), q = x - ctr; return length(q - f * dot(q, f)); }
  uint vrng;
  void vBegin() { vrng = hashU(qSeed ^ hashU(uint(sampleIndex) * 0x9E3779B9u + 0x7f4a7c15u)); }
  float vRand() {                                  // PCG
    vrng = vrng * 747796405u + 2891336453u;
    uint w = ((vrng >> ((vrng >> 28u) + 4u)) ^ vrng) * 277803737u;
    return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
  }
  float cloudSigma(float v) { return vCloudP.z * clamp((v - vCloudP.x) / max(vCloudP.y - vCloudP.x, 1e-5), 0.0, 1.0); }
  // the single-scattering albedo that makes a deep cloud look the colour asked for (van de Hulst's inversion for a
  // semi-infinite isotropic medium: R = (1 - s) / (1 + s), s = sqrt(1 - albedo)) - the colour itself as the albedo drew
  // a cloud far darker than a surface of that colour
  vec3 cloudAlbedo(vec3 q) { vec3 R = clamp(vCloudC.w > 0.5 ? volAlbedo(q) : vCloudC.rgb, 0.0, 0.999), s = (1.0 - R) / (1.0 + R); return 1.0 - s * s; }
  // the cloud along o + t d, t in [t0, t1]: delta tracking (ratio false) -> the first collision's t, -1 none; ratio
  // tracking (true) -> the transmittance (Russian roulette below 0.02)
  float cloudWalk(vec3 o, vec3 d, float t0, float t1, bool ratio) {
    vec3 vs = vec3(textureSize(vol, 0)), nb = vec3(textureSize(vMaj, 0)), hb = vs / 16.0;
    vec3 go = (o / ext + 0.5) * hb, gd = d / ext * hb;
    vec3 sd = mix(gd, vec3(1e-9), lessThan(abs(gd), vec3(1e-9)));
    vec3 a = -go / sd, b = (hb - go) / sd, lo = min(a, b), hi = max(a, b);
    float t = max(max(max(lo.x, lo.y), lo.z), t0), tEnd = min(min(min(hi.x, hi.y), hi.z), t1);
    bool cin;                                        // (the clip: the cloud only in the slab)
    if (tEnd <= t || !clipRay(o, d, t, tEnd, cin) || tEnd <= t) return ratio ? 1.0 : -1.0;
    vec3 g = go + gd * t;
    ivec3 cell = ivec3(clamp(floor(g), vec3(0.0), nb - 1.0)), stp = ivec3(sign(sd)), top = ivec3(nb);
    vec3 tDelta = abs(1.0 / sd), nxt = (vec3(cell) + max(sign(sd), 0.0) - go) / sd;
    float T = 1.0;
    for (int i = 0; i < 400; i++) {
      float tb = min(min(min(nxt.x, nxt.y), nxt.z), tEnd);
      float mu = cloudSigma(texelFetch(vMaj, cell, 0).r);
      if (mu > 0.0) {
        for (int j = 0; j < 256; j++) {
          t -= log(1.0 - vRand()) / mu;
          if (t >= tb) break;
          float s = cloudSigma(volD((o + d * t) / ext + 0.5));
          if (ratio) { T *= 1.0 - s / mu; if (T < 0.02) { if (vRand() < 0.5) return 0.0; T *= 2.0; } }
          else if (vRand() * mu < s) return t;
        }
      }
      t = tb;
      if (t >= tEnd) break;
      if (nxt.x <= nxt.y && nxt.x <= nxt.z) { cell.x += stp.x; nxt.x += tDelta.x; }
      else if (nxt.y <= nxt.z) { cell.y += stp.y; nxt.y += tDelta.y; }
      else { cell.z += stp.z; nxt.z += tDelta.z; }
      if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, top))) break;
    }
    return ratio ? T : -1.0;
  }
  // the haze's transmittance along o + t d, t in [0, t1] (its slab's part of it, analytic): the light it scatters dims
  // the light behind it (single scattering's attenuation; vHazeDim)
  uniform bool vHazeDim;
  float hazeTr(vec3 o, vec3 d, float t1) {
    if (vHaze != 1 || !vHazeDim) return 1.0;
    vec3 f = rot * vec3(0.0, 0.0, -1.0); float s0 = dot(o - ctr, f), sd = dot(d, f), a = 0.0, b = t1;
    if (abs(sd) > 1e-6) { float ta = (vHazeP.z - s0) / sd, tb = (vHazeP.w - s0) / sd; a = max(min(ta, tb), 0.0); b = min(max(ta, tb), t1); }
    else if (s0 < vHazeP.z || s0 > vHazeP.w) return 1.0;
    else b = min(t1, 4.0 * (vHazeP.w - vHazeP.z));      // (along the slab: its depth x 4 at most)
    return exp(-hazeSigma(hazeR(o)) * max(b - a, 0.0));
  }
  // the media's transmittance to a light (shadow rays): the cloud's by ratio tracking, the haze's analytic
  float cloudTr(vec3 o, vec3 d, float t1) { return (vCloud > 0 ? cloudWalk(o, d, 0.0, t1, true) : 1.0) * hazeTr(o, d, t1); }
  // c: the cosine between the light's direction of travel (-L) and the scattered light's toward the eye (-d) = dot(L, d);
  // g > 0 scatters forward (a light behind the medium shines through it)
  float hgPhase(float c, float g) { float k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (12.5663706 * k * sqrt(k)); }
  // a direction after scattering (w: the direction of travel before), drawn from the phase function
  vec3 hgSample(vec3 w, float g) {
    vec2 r = random2(); float ct;
    if (abs(g) < 1e-3) ct = 1.0 - 2.0 * r.x;
    else { float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * r.x); ct = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0); }
    float sn = sqrt(max(0.0, 1.0 - ct * ct)), ph = 6.2831853 * r.y;
    return basis(w) * vec3(sn * cos(ph), sn * sin(ph), ct);
  }
  // the light a medium at rtHitP (colour c, anisotropy g) scatters back along the ray travelling in direction d: as
  // directLight (the key, fill, rim and the scene's lights, one picked by strength), the phase function for the BSDF
  // x cosine; the shadow ray's direction in L, its reach in rtLightT
  vec3 mediumLight(vec3 d, vec3 c, float g, out vec3 L) {
    vec3 K = normalize(rot * keyDir);
    float wk = lightParams.y, wf = rtLightMode == 1 ? rtFill.w : 0.0, wr = rtLightMode == 1 ? rtRim.w : 0.0, sum = wk + wf + wr, wl = 0.0;
    for (int i = 0; i < 8; i++) { if (i >= rtNL) break; wl += dot(rtLC[i].rgb, vec3(0.3333)); }
    float all = sum + wl; L = K; rtLightT = 1e9;
    if (all <= 0.0) return vec3(0.0);
    float u = randomFloat() * all;
    if (u >= sum) {
      u -= sum; int k = rtNL - 1; float wk2 = 1.0;
      for (int i = 0; i < 8; i++) { if (i >= rtNL) break; float w = dot(rtLC[i].rgb, vec3(0.3333)); if (u < w) { k = i; wk2 = w; break; } u -= w; }
      if (k == rtNL - 1) wk2 = dot(rtLC[k].rgb, vec3(0.3333));
      if (wk2 <= 0.0) return vec3(0.0);
      vec3 E = sceneLight(k, L);
      return c * hgPhase(dot(L, d), g) * E * (all / wk2) * 3.0;
    }
    vec3 D = K; float r = material.z;
    if (u >= wk && u < wk + wf) { D = normalize(rot * rtFill.xyz); r = rtSizes.x; }
    else if (u >= wk + wf) { D = normalize(rot * rtRim.xyz); r = rtSizes.y; }
    vec2 q = random2(); float ph = 6.2831853 * q.x, lr = r * sqrt(q.y);
    L = normalize(D + basis(D) * vec3(lr * cos(ph), lr * sin(ph), 0));
    return c * hgPhase(dot(L, d), g) * all * 3.0;
  }
  // the environment's light on a medium, from every direction alike (no shadows): the dome's mean
  vec3 mediumAmbient() { vec3 up = rot * vec3(0.0, 1.0, 0.0); return 0.5 * (environment(up) + environment(-up)); }
  // the haze before tE along a camera ray: its transmittance to tE (returned), an in-scatter sample at x with weight w
  // (1 - the transmittance of its part before tE; 0: none)
  float hazeAt(vec3 o, vec3 d, float tE, out vec3 x, out float w) {
    vec3 f = rot * vec3(0.0, 0.0, -1.0); float s0 = dot(o - ctr, f), sd = dot(d, f);
    float a = 0.0, b = 1e9;
    if (abs(sd) > 1e-6) { float ta = (vHazeP.z - s0) / sd, tb = (vHazeP.w - s0) / sd; a = max(min(ta, tb), 0.0); b = max(ta, tb); }
    else if (s0 < vHazeP.z || s0 > vHazeP.w) b = -1.0;
    b = min(b, tE); x = o; w = 0.0;
    // (the ray's density: the haze's at its crossing of the centre's plane - a ray through the slab barely moves sideways)
    float sg = hazeSigma(hazeR(o + d * (abs(sd) > 1e-6 ? -s0 / sd : 0.0)));
    if (b <= a || sg <= 0.0) return 1.0;
    float T = exp(-sg * (b - a)); w = 1.0 - T;
    float t = a - log(1.0 - randomFloat() * w) / sg;
    x = o + d * min(t, b);
    return T;
  }
#ifdef SPECKS
  // Specks: tiny spheres about the scene, at most one in each cell of a grid fixed to the
  // camera about the centre of rotation, everything about one from a hash of its cell and the seed (no geometry, no
  // random numbers drawn). vSpkP: the cell's size (box units), the share of cells with one, the mean radius - the glow's
  // reach, speckAlpha (box units; px: x the distance from the eye x vSpkP.w), px factor.
  // vSpkR: the region (x 0 the haze's slab |z| <= z with its sideways Gaussian of width w, 1 a shell y <= r <= z).
  // vSpkC: the glow's radiance at brightness 1 (rgb), the glowing share (w); vSpkA: the reflecting ones' albedo, their
  // phase function's anisotropy (forward: they sparkle when lit from behind). vSpkL (speck light): the
  // light the glowing ones cast, x their glow (0: none - camera rays alone see them, as before)
  uniform vec4 vSpkP; uniform vec4 vSpkR; uniform vec4 vSpkC; uniform vec4 vSpkA; uniform uint vSpkSeed; uniform float vSpkL;
  float u01(uint h) { return float(h) * (1.0 / 4294967296.0); }
  // the grid's frame: the camera's turned 0.9 rad about (1, 2, 3) (specks-fireflies; g = SPECK_G q). The camera's own
  // axes lined the cells' columns up along the view: specks large for their cell keep to its middle (their centres within
  // h - 2r), and a view showed the lattice (EMD-7770, size 10.5 px, amount 0.2: rows of blobs)
  const mat3 SPECK_G = mat3(0.648638, 0.682114, -0.337622, -0.574003, 0.729721, 0.371520, 0.499789, -0.047186, 0.864861);
  // the speck of a cell (false: none, or out of the region): its centre c (the grid's frame), radius r, glow, kc its
  // glow (radiance) or albedo; qe: the eye in that frame (px sizes)
  bool speckAt(ivec3 cell, vec3 qe, out vec3 c, out float r, out bool glow, out vec3 kc) {
    float h = vSpkP.x;
    uvec3 u = uvec3(cell + 1048576);
    uint hs = hashU(u.x * 0x8da6b343u ^ hashU(u.y * 0xd8163841u ^ hashU(u.z * 0xcb1ab31fu ^ vSpkSeed)));
    if (u01(hs) >= vSpkP.y) return false;
    uint h1 = hashU(hs ^ 0x68bc21ebu), h2 = hashU(h1), h3 = hashU(h2), h4 = hashU(h3), h5 = hashU(h4), h6 = hashU(h5);
    vec3 c0 = (vec3(cell) + 0.5) * h;
    r = vSpkP.z * (0.5 + u01(h4)) * (vSpkP.w > 0.0 ? length(c0 - qe) * vSpkP.w : 1.0);
    r = min(r, 0.3 * h);                       // (inside its cell: the cells in the ray's order are the specks' order)
    c = c0 + (vec3(u01(h1), u01(h2), u01(h3)) - 0.5) * (h - 2.0 * r);
    vec3 cv = c * SPECK_G;                     // (the camera's frame: the region)
    float rc = length(cv), keep = vSpkR.x < 0.5 ? (abs(cv.z) <= vSpkR.z ? exp(-0.5 * dot(cv.xy, cv.xy) / (vSpkR.w * vSpkR.w)) : 0.0)
      : (rc >= vSpkR.y && rc <= vSpkR.z ? 1.0 : 0.0);
    if (u01(h5) >= keep) return false;
    float f = float(h6 >> 16u) / 65535.0;    // (its brightness: 0.2 - 1, most of them dim)
    f = 0.2 + 0.8 * f * f;
    glow = float(h6 & 0xffffu) / 65536.0 < vSpkC.w;
    kc = glow ? vSpkC.rgb * f : min(vSpkA.rgb * f, vec3(0.999));
    return true;
  }
  // how much of a camera ray a speck takes, by s2 = (the ray's distance from its centre / its radius)^2 (they
  // should read as small fireflies, not large blurry square tiles): a glow that falls off smoothly from a
  // bright core to nothing at the radius, half of it at 0.45 of the radius - the ray meets the speck with this chance
  // (seen: its colour x this over what lies behind; before, a hard uniform disc of half this radius: the same coverage
  // and light, as the radius is twice the size's). SPECK_K: its mean over the speck's disc (the share of a uniform disc's
  // light it casts - speckLight, speckGlow)
  float speckAlpha(float s2) { float u = max(1.0 - s2, 0.0); return u * u * u; }
  const float SPECK_K = 0.25;
  // the first speck along o + t d in (t0, t1) (a camera ray: o the eye): its t (-1 none), kc its glow (glow true:
  // radiance) or its albedo. A speck in the ray's way is met with the chance speckAlpha (its own stratified number a
  // sample: the pixel's Owen-scrambled sequence over the samples, scrambled by the speck's cell - nothing drawn from the
  // tracer's streams), else the walk goes on behind it. The walk and the sphere tests are relative to the ray's entry into
  // the region (an orthographic view's eye is ~60 view distances away: |o - c|^2 - (d.(o - c))^2 from there lost the
  // radius^2 to float rounding - every cell's test passed or failed by its rounding, square striped tiles)
  float speckHit(vec3 o, vec3 d, float t0, float t1, out vec3 kc, out bool glow) {
    kc = vec3(0.0); glow = false;
    mat3 ti = transpose(rot); vec3 q = ti * (o - ctr), w = ti * d;     // (the camera's frame about the centre)
    float a = t0, b = t1;
    if (vSpkR.x < 0.5) {
      if (abs(w.z) > 1e-6) { float ta = (-vSpkR.z - q.z) / w.z, tb = (vSpkR.z - q.z) / w.z; a = max(a, min(ta, tb)); b = min(b, max(ta, tb)); }
      else if (abs(q.z) > vSpkR.z) return -1.0;
    } else {
      float bq = dot(q, w), D = bq * bq - dot(q, q) + vSpkR.z * vSpkR.z;
      if (D <= 0.0) return -1.0;
      float sD = sqrt(D); a = max(a, -bq - sD); b = min(b, -bq + sD);
    }
    if (b <= a) return -1.0;
    float h = vSpkP.x;
    q = SPECK_G * q; w = SPECK_G * w;                                   // (the grid's frame)
    vec3 q0 = q + w * a, sw = mix(w, vec3(1e-9), lessThan(abs(w), vec3(1e-9)));   // (q0: the entry; t from it)
    ivec3 cell = ivec3(floor(q0 / h)), stp = ivec3(sign(sw));
    vec3 tDelta = abs(h / sw), nxt = ((vec3(cell) + max(sign(sw), 0.0)) * h - q0) / sw;
    for (int i = 0; i < 128; i++) {
      vec3 c, kk; float r; bool gl;
      if (speckAt(cell, q, c, r, gl, kk)) {
        vec3 oc = q0 - c; float tc = -dot(oc, w); vec3 pv = oc + w * tc; float b2 = dot(pv, pv), r2 = r * r;
        if (b2 < r2) {
          float t = a + tc - sqrt(r2 - b2);
          uvec3 u = uvec3(cell + 1048576);
          float x = sobolPair(uint(sampleIndex), hashU(qSeed ^ hashU(u.x * 0x9e3779b1u ^ hashU(u.y * 0x85ebca77u ^ hashU(u.z * 0xc2b2ae3du))))).x;
          if (t > t0 && t < t1 && x < speckAlpha(b2 / r2)) { kc = kk; glow = gl; return t; }
        }
      }
      float tb = min(min(nxt.x, nxt.y), nxt.z);
      if (tb >= b - a) break;
      if (nxt.x <= nxt.y && nxt.x <= nxt.z) { cell.x += stp.x; nxt.x += tDelta.x; }
      else if (nxt.y <= nxt.z) { cell.y += stp.y; nxt.y += tDelta.y; }
      else { cell.z += stp.z; nxt.z += tDelta.z; }
    }
    return -1.0;
  }
  // Speck light (the glowing specks light the molecule and that light bounces on), in two parts that
  // add up to every speck's light once. Near: next-event estimation toward the glowing specks of the 27 cells about a
  // surface point p (world), one picked in proportion to its unshadowed light (luminance x solid angle x the cosine at n x
  // its near weight; one random number, reservoir sampling), its shadow ray the hit's one (the scene's light or it, by
  // their light). Returns that light / its probability (radiance x solid angle x SPECK_K; the BSDF's to come), L toward
  // it, dl the distance to its near side. Nothing (0): no glowing speck there in front of n.
  // Far: the specks of every other cell, too small for a bounce ray to meet but many - together most of the light (each
  // shell of cells about p lights it as much as the next) - as their mean glow along the ray (speckGlow: the expected
  // emission per length, integrated): the light of a fixed arrangement is the mean over arrangements, without the
  // fireflies of rays that meet a speck now and then (tried first: grain at 256 samples).
  // The split: by the speck's distance from p, smoothly - near weight speckNear(d) 1 within
  // half a cell, 0 from a cell on (all such specks are in the 27 cells), the far part the rest (1 - it) along the ray. It
  // was the 27 cells' cube itself: a speck went from near to far where p crossed a cell's face - the light stepped there,
  // in squares a cell wide
  float speckNear(float d) { return 1.0 - smoothstep(0.5 * vSpkP.x, vSpkP.x, d); }
  vec3 speckLight(vec3 p, vec3 n, vec3 e, out vec3 L, out float dl) {
    mat3 ti = SPECK_G * transpose(rot); vec3 q = ti * (p - ctr), nq = ti * n, qe = ti * (e - ctr);   // (the grid's frame)
    float h = vSpkP.x, u = min(vRand(), 0.99999988), ws = 0.0, wk = 0.0; vec3 Lk = vec3(0.0), best = vec3(0.0); float dk = 0.0;   // (vRand can round to 1)
    ivec3 c0 = ivec3(floor(q / h)); L = vec3(0.0); dl = 0.0;   // (none found: written anyway)
    for (int k = 0; k < 27; k++) {
      ivec3 cell = c0 + ivec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
      vec3 c, kc; float r; bool gl;
      if (!speckAt(cell, qe, c, r, gl, kc) || !gl) continue;
      vec3 v = c - q; float d = length(v); if (d <= r * 1.001) continue;
      float wn = speckNear(d); if (wn <= 0.0) continue;
      v /= d; float cs = dot(nq, v); if (cs <= 0.0) continue;
      float s = r / d, om = wn * 6.2831853 * (1.0 - sqrt(max(0.0, 1.0 - s * s))), w = dot(kc, vec3(0.2126, 0.7152, 0.0722)) * om * cs;
      if (w <= 0.0) continue;
      ws += w;
      float pk = w / ws;                       // (one number for the whole reservoir: rescaled after each choice)
      if (u < pk) { u /= pk; wk = w; best = kc * om; Lk = v; dk = d - r; } else u = min((u - pk) / max(1.0 - pk, 1e-7), 0.99999988);
    }
    if (wk <= 0.0) return vec3(0.0);
    L = rot * (Lk * SPECK_G); dl = dk;
    return vSpkL * SPECK_K * best * ws / wk;
  }
  // the glowing specks' mean emission along o + t d over (0, t1), weighted 1 - speckNear(t) when the hit at o took the
  // near specks' light (excl; t: the distance from o, the hit) - 8 midpoints over the region's span past a cell from o, 2
  // over the ramp from half a cell to a cell. Per length: (specks per volume = vSpkP.y / h^3 x their region's keep x the
  // glowing share) x pi E[r^2] (13/12 of the mean's square; px sizes: from the eye e) x SPECK_K x their mean glow
  // (E[0.2 + 0.8 u^2] = 7/15)
  vec3 speckGlow(vec3 o, vec3 d, float t1, vec3 e, bool excl) {
    mat3 ti = transpose(rot); vec3 q = ti * (o - ctr), w = ti * d, qe = ti * (e - ctr);
    float a = 0.0, b = t1, h = vSpkP.x;
    if (vSpkR.x < 0.5) {
      if (abs(w.z) > 1e-6) { float ta = (-vSpkR.z - q.z) / w.z, tb = (vSpkR.z - q.z) / w.z; a = max(a, min(ta, tb)); b = min(b, max(ta, tb)); }
      else if (abs(q.z) > vSpkR.z) return vec3(0.0);
      // (and to 4 sideways widths of the view axis: a ray along the slab or leaving the scene - t1 1e9 - kept its 8
      // samples where the specks are, not spread over its whole length past the Gaussian)
      float A = dot(w.xy, w.xy), B = dot(q.xy, w.xy), C = dot(q.xy, q.xy) - 16.0 * vSpkR.w * vSpkR.w;
      if (A > 1e-12) { float D = B * B - A * C; if (D <= 0.0) return vec3(0.0); float sD = sqrt(D); a = max(a, (-B - sD) / A); b = min(b, (-B + sD) / A); }
      else if (C > 0.0) return vec3(0.0);
    } else {
      float bq = dot(q, w), D = bq * bq - dot(q, q) + vSpkR.z * vSpkR.z;
      if (D <= 0.0) return vec3(0.0);
      float sD = sqrt(D); a = max(a, -bq - sD); b = min(b, -bq + sD);
    }
    if (b <= a) return vec3(0.0);
    float ra = excl ? max(a, 0.5 * h) : a, rb = excl ? min(b, h) : a, fa = excl ? max(a, h) : a;   // (the ramp; the rest)
    float s = 0.0;
    for (int i = 0; i < 10; i++) {
      bool nr = i >= 8; float lo2 = nr ? ra : fa, len = nr ? rb - ra : b - fa;
      if (len <= 0.0) continue;
      float t = lo2 + len * ((nr ? float(i - 8) : float(i)) + 0.5) / (nr ? 2.0 : 8.0);
      vec3 x = q + w * t;
      float rc = length(x), keep = vSpkR.x < 0.5 ? exp(-0.5 * dot(x.xy, x.xy) / (vSpkR.w * vSpkR.w)) : (rc >= vSpkR.y && rc <= vSpkR.z ? 1.0 : 0.0);
      float r = min(vSpkP.z * (vSpkP.w > 0.0 ? length(x - qe) * vSpkP.w : 1.0), 0.3 * h);
      s += keep * r * r * len / (nr ? 2.0 : 8.0) * (nr ? 1.0 - speckNear(t) : 1.0);
    }
    return s * vSpkL * SPECK_K * vSpkP.y / (h * h * h) * vSpkC.w * 3.14159265 * (13.0 / 12.0) * (7.0 / 15.0) * vSpkC.rgb;
  }
#endif
  `;
  Object.assign(VP, {RAY_GLSL, VOL_GLSL});
})();
