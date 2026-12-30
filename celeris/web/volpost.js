// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 3 of volume.js: the screen pass (FS_POST: outlines, background, depth of field, fog, tone,
// the layers of a page's scene) and the bloom (its shaders and levels).
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  // the screen pass: silhouette edges where the depth steps, the background swapped or made transparent
  const FS_POST = `#version 300 es
  precision highp float; precision highp sampler2D;   // (float reads at full precision: lowp is the sampler default)
  uniform sampler2D scene; uniform bool outline; uniform float ow; uniform float jump; uniform vec3 ocol; uniform float otint;
  uniform int bgMode; uniform vec3 bgOut; uniform bool antialias;  // 0 as drawn, 1 this colour, 2 transparent
  // the Studio's fog (both renderers alike: per pixel from its depth code, so a traced picture fades as the regular one
  // and gains no noise): depth fog fogD (start, end: depth behind the centre of rotation, box units; density; falloff 0
  // linear, 1 smooth, 2 exp) toward fogDC; focus fog fogF (centre, box units; radius) fogF2 (softness, strength, fade 0
  // background 1 desaturate 2 transparent) toward fogFC. pcam: the camera (rot, centre, pan, eye distance, focal, aspect).
  // bloom: a glow about highlights; bgGrad: the background from bgBot (bottom) to sceneBg (top)
  uniform bool fogOn; uniform vec4 fogD; uniform vec3 fogDC; uniform vec4 fogF; uniform vec4 fogF2; uniform vec3 fogFC;
  uniform bool fogDBack;   // depth fog without a colour of its own: toward the backdrop as drawn (a gradient's at that height)
  uniform mat3 prot; uniform vec3 pctr; uniform vec2 ppan; uniform vec3 pcam;
  uniform float bloom; uniform bool bgGrad; uniform vec3 bgBot;
  // the bloom's light (FS_BLOOM_*, bloomPass), linear: the source at the picture's size x
  // bloomW.x + the half-size level (bloomTex, read with a 3 x 3 tent) x bloomW.y; bloomOn false (its programs still
  // compiling) - no glow yet
  uniform sampler2D bloomTex; uniform sampler2D bloomSrc; uniform bool bloomOn; uniform float bloomGain; uniform vec2 bloomW;
  uniform vec4 lens; // strength, focus depth, sharp range, uniform blur (CSS pixels)
  uniform float lensRamp; // depth over which the blur grows to its full size beyond the sharp range (focusLens)
  uniform vec3 lensCam;   // focal length, aspect, the eye's distance: the depth code (distance along the pixel's ray) -> axial depth
  uniform vec4 grade; // fog, fog start, exposure, contrast
  uniform float saturation; uniform vec3 sceneBg; uniform float pixelScale; uniform int lensSamples;
  uniform sampler2D tracedImage; uniform bool traced; uniform float traceExposure; uniform float surfaceOpacity;
  uniform bool traceOver;   // the traced image over the regular picture by its coverage (Place molecules), not instead of it
  uniform float traceMix;   // 0 the regular picture .. 1 the traced one: the first samples are noise, so it fades in
  uniform int toneMode;     // the traced radiance to the screen: 0 exponential (1 - e^-x, before rt-quality), 1 filmic, 2 agx, 3 neutral
  uniform sampler2D tracedAux; uniform float auxN;   // the traced first hits' depth code (sum over auxN samples; 0: none)
  uniform sampler2D meshLines; uniform bool useMesh; // the mesh's lines (premultiplied), over the picture shown
  uniform sampler2D meshDepth;                       // their depth code (R; 1: none)
  uniform sampler2D sceneAux; uniform bool useAux;   // a page scene's fades per pixel (modelview.js FS_COMP oaux; fadeOutline)
  out vec4 o;
  // dither (a traced view with the volumetric media): +-1 of 255 triangular noise per pixel before the 8-bit picture -
  // a haze's smooth gradients came out in visible steps (contours); off, the picture is as before
  uniform bool dither;
  vec4 dithered(vec4 c) {
    if (!dither) return c;
    uvec2 q = uvec2(gl_FragCoord.xy); uint h = q.x * 0x8da6b343u ^ q.y * 0xd8163841u; h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    float n = (float(h & 0xffffu) + float(h >> 16)) / 65535.0 - 1.0;
    c.rgb = max(c.rgb + n / 255.0 * c.a, 0.0);
    return c;
  }
  // filmic: linear up to 0.8, then a soft shoulder to 1 applied to the largest channel and the colour scaled with it, so
  // hue and saturation stay (a matte surface lit at about 1 shows its own colour); gamma 2.2 as the colours were decoded
  // agx (soft highlights): the luminance rolled off smoothly (extended Reinhard, white at 2) and the highlights going to white;
  // neutral: no curve (clipped at 1)
  vec3 toneMap(vec3 x) {
    if (toneMode == 0) return pow(vec3(1.0)-exp(-x),vec3(1.0/2.2));
    if (toneMode == 3) return pow(clamp(x, 0.0, 1.0), vec3(1.0/2.2));
    if (toneMode == 2) {
      float l = max(dot(x, vec3(0.2126, 0.7152, 0.0722)), 1e-6), m = l * (1.0 + l / 4.0) / (1.0 + l);
      vec3 c = x * (m / l);
      c = mix(c, vec3(m), smoothstep(0.55, 1.0, m) * 0.6);
      return pow(clamp(c, 0.0, 1.0), vec3(1.0/2.2));
    }
    float m = max(max(x.r, x.g), x.b);
    if (m > 0.8) x *= (0.8 + 0.2 * (1.0 - exp(-(m - 0.8) / 0.2))) / m;
    return pow(clamp(x, 0.0, 1.0), vec3(1.0/2.2));
  }
  // the depth code under a pixel: the traced picture's own (antialiased, the samples' mean) when it is shown
  float depthAt(ivec2 p) {
    float d = texelFetch(scene,p,0).a;
    return traced && !traceOver && auxN > 0.0 ? mix(d, texelFetch(tracedAux,p,0).w/auxN, traceMix) : d;
  }
  // the surfaces' coverage of a pixel (the regular picture's by its depth code, the traced one's own)
  float baseCover(ivec2 p) {
    float own=depthAt(p)>0.995 ? 0.0 : surfaceOpacity;
    return traced && !traceOver ? mix(own,texelFetch(tracedImage,p,0).a,traceMix) : own;
  }
  vec4 lineAt(ivec2 p) { return texelFetch(meshLines,p,0); }
  // one depth code in the screen pass: the distance along the pixel's ray less the eye's distance (the surfaces' - ray
  // march, model composite, tracer). The mesh's lines are rasterised and store their axial depth: taken to the ray's
  // here, where the two are combined (sceneAt), so the lens (axialOf), fog and outlines read one code. axialK: the axial
  // depth per unit of ray distance at pixel p (1 on the view's axis)
  float axialK(ivec2 p) {
    vec2 uv = (vec2(p) + 0.5) / vec2(textureSize(scene, 0)) * 2.0 - 1.0;
    float f = lensCam.x; return f / length(vec3(uv.x * lensCam.y, uv.y, f));
  }
  float lineCode(ivec2 p) {
    float a = texelFetch(meshDepth,p,0).r; if (a >= 0.99) return a;
    return clamp(((2.0 * a - 1.0 + lensCam.z) / axialK(p) - lensCam.z + 1.0) * 0.5, 0.0, 0.99);
  }
  vec4 sceneAt(ivec2 p) {
    vec4 s=texelFetch(scene,p,0);
    if(traced){vec4 t=texelFetch(tracedImage,p,0);vec3 linear=t.rgb/max(t.a,0.0001);
      vec3 tone=toneMap(linear*exp2(traceExposure));
      float k=traceOver ? clamp(t.a,0.0,1.0)*traceMix : traceMix;
      s.rgb=mix(s.rgb,tone,k); s.a=depthAt(p);}
    // the mesh's lines over it, before grading and the lens (they are part of the picture): the colour of the two by
    // their coverages (un-premultiplied: coverageAt gives the sum), a line's own depth where its core is (fog, depth of
    // field); outlines read depthAt - the surfaces' alone
    if(useMesh){vec4 l=lineAt(p);
      if(traced) l.rgb*=exp2(traceExposure);          // (traced: the screen pass's exposure is off - the tone map has it)
      if(l.a>0.0){float c0=baseCover(p),C=l.a+c0*(1.0-l.a);
        s.rgb=(l.rgb+s.rgb*c0*(1.0-l.a))/max(C,0.0001);
        s.a=min(lineCode(p), c0>0.5 ? s.a : 1.0);}}       // (a soft edge too: else fogged as the background)
    return s;
  }
  float coverageAt(ivec2 p, float depth) {
    float c=baseCover(p);
    return useMesh ? c+lineAt(p).a*(1.0-c) : c;
  }
  float luminance(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
  vec3 smoothEdge(vec2 uv, vec3 centre) {
    vec2 px = 1.0 / vec2(textureSize(scene, 0));
    float nw = luminance(texture(scene, uv + vec2(-1,1)*px).rgb), ne = luminance(texture(scene, uv + vec2(1,1)*px).rgb);
    float sw = luminance(texture(scene, uv + vec2(-1,-1)*px).rgb), se = luminance(texture(scene, uv + vec2(1,-1)*px).rgb);
    float lm = luminance(centre), mn = min(lm,min(min(nw,ne),min(sw,se))), mx = max(lm,max(max(nw,ne),max(sw,se)));
    if (mx-mn < max(0.04,0.12*mx)) return centre;
    vec2 d = vec2(-((nw+ne)-(sw+se)),(nw+sw)-(ne+se));
    float reduction = max((nw+ne+sw+se)*0.03125,1.0/128.0);
    d = clamp(d/(min(abs(d.x),abs(d.y))+reduction),vec2(-8),vec2(8))*px;
    vec3 a = 0.5*(texture(scene,uv+d*(1.0/3.0-0.5)).rgb+texture(scene,uv+d*(2.0/3.0-0.5)).rgb);
    vec3 b = a*0.5+0.25*(texture(scene,uv-d*0.5).rgb+texture(scene,uv+d*0.5).rgb);
    float lb = luminance(b);
    return lb < mn || lb > mx ? a : b;
  }
  const ivec2 D[8] = ivec2[8](ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1), ivec2(-1, 0), ivec2(1, 0), ivec2(-1, 1), ivec2(0, 1), ivec2(1, 1));
  // An outline where the depth steps: a pixel lies behind its neighbour by more than the surface's own slope explains
  // (the depth's second difference across the pixel - a steep but continuous surface, a map's flank seen at a grazing
  // angle, drew a second line inside every silhouette with the first difference) and the nearer part is at least ~3 px
  // across (the lines of a mesh, and specks, are not outlined: they drew a black grid over Studio's map meshes). A true
  // step of Δ gives Δ / 2 here: the same strength as the first difference's Δ against jump .. 2 jump before.
  // the far code 0.992 of a mesh line (FS, modelview FS_COMP: 253 / 255; real surfaces end at 0.99) is never a step:
  // a line's pixel draws no outline and counts as the background for its neighbours, at any sensitivity
  bool meshCode(float d) { return abs(d - 0.99216) < 0.0015; }
  float depthAtO(ivec2 p) { float d = depthAt(p); return meshCode(d) ? 1.0 : d; }
  float edgeAt(ivec2 c, float depth) {
    float e = 0.0;
    ivec2 mx = textureSize(scene, 0) - 1;
    if (meshCode(depth)) return 0.0;
    int wide = int(ceil(2.0 * max(1.0, pixelScale)));
    if (outline) {
      for (int k = 1; k <= 12; k++) {
        float wk = clamp(ow - float(k) + 1.0, 0.0, 1.0);
        if (wk <= 0.0) break;
        for (int j = 0; j < 8; j++) {
          float dn = depthAtO(clamp(c + D[j] * k, ivec2(0), mx)), dw = depthAtO(clamp(c + D[j] * (k + wide), ivec2(0), mx));
          float dm = depthAtO(clamp(c - D[j] * k, ivec2(0), mx));
          float s2 = depth - 0.5 * (max(dn, dw) + dm);
          e = max(e, wk * smoothstep(0.5 * jump, jump, s2));
        }
      }
    }
    return e;
  }
  vec3 bgAt(float y) { return bgGrad ? mix(bgBot, sceneBg, clamp(y, 0.0, 1.0)) : sceneBg; }
  // the fog at pixel q with depth code a: depth fog toward fogDC (rgb) and its amount (w) in dfog; focus fog's amount
  // returned (its colour and fade: fogged)
  vec4 dfog;
  float fogAt(ivec2 q, float a) {
    dfog = vec4(0.0);
    if (a >= 0.999) return 0.0;
    vec2 sz = vec2(textureSize(scene, 0)), uv = (vec2(q) + 0.5) / sz * 2.0 - 1.0;
    vec3 dir = normalize(prot * vec3(uv.x * pcam.z, uv.y, -pcam.y));
    vec3 eye = pctr + prot * vec3(-ppan.x, -ppan.y, pcam.x);
    vec3 P = eye + dir * (2.0 * a - 1.0 + pcam.x);
    if (fogD.z > 0.0) {
      float depth = -dot(P - pctr, prot * vec3(0, 0, 1));
      float t = clamp((depth - fogD.x) / max(fogD.y - fogD.x, 1e-5), 0.0, 1.0);
      float f = fogD.w < 0.5 ? t : fogD.w < 1.5 ? t * t * (3.0 - 2.0 * t) : (1.0 - exp(-3.0 * t)) / (1.0 - exp(-3.0));
      dfog = vec4(fogDC, fogD.z * f);
    }
    if (fogF2.y <= 0.0) return 0.0;
    return fogF2.y * smoothstep(fogF.w, fogF.w + fogF2.x, length(P - fogF.xyz));
  }
  // exposure, contrast, saturation and the depth haze of a colour at depth code a (the screen pass's grading)
  vec3 graded(vec3 col, float a, vec3 backdrop) {
    col *= exp2(grade.z);
    col = (col-0.5)*grade.w+0.5;
    col = mix(vec3(luminance(col)), col, saturation);
    float haze = grade.x * smoothstep(0.0, 1.0, clamp((2.0*a-1.0-grade.y)/max(1.0-grade.y,0.0001),0.0,1.0));
    return mix(clamp(col,0.0,1.0), backdrop, haze);
  }
  // the nearest depth within the outline's width about c: the surface an outline there belongs to
  float nearDepth(ivec2 c) {
    ivec2 mx = textureSize(scene, 0) - 1;
    float best = 2.0; int r = int(ceil(max(1.0, ow)));
    for (int k = 1; k <= 4; k++) {
      if (k > r) break;
      for (int j = 0; j < 8; j++) best = min(best, depthAtO(clamp(c + D[j] * k, ivec2(0), mx)));
    }
    return best;
  }
  vec3 fogged(vec3 col, float ff) {
    col = mix(col, dfog.rgb, dfog.w);
    if (ff <= 0.0) return col;
    if (fogF2.z > 0.5 && fogF2.z < 1.5) { float l = dot(col, vec3(0.2126, 0.7152, 0.0722)); return mix(col, mix(mix(vec3(l), col, 0.3), fogFC, 0.35), ff); }   // (greyer and lighter, a trace of its colour kept)
    return mix(col, fogFC, ff);
  }
  // an outline faded as the surface it outlines (useAux: a page scene - modelview.js - faded that surface toward the
  // background in its own pass, by its depth cue or as the context about a residue in focus; otherwise
  // faded residues keep full black outlines). f at the surface's pixel: x depth cue, y the context's share of the background,
  // z its grey, w its own depth fade - the scene's colour = mix(grey(c, z), bg, 1 - (1 - y)(1 - max(x, w))). A traced
  // picture greys and tints its context in the albedo (y, z) and fogs by coverage (x; no w): its colour near holds y only.
  // The line (set colour O0, tinted toward 0.38 x the surface's unfaded colour by otint) goes the same way:
  // mix(mix(grey(O0), 0.38 grey(near unfaded), otint), bg, F)
  vec3 fadeOutline(vec3 near, ivec2 q) {
    vec4 f = texelFetch(sceneAux, q, 0);
    float k = traced && !traceOver ? traceMix : 0.0;
    float F = 1.0 - (1.0 - f.y) * (1.0 - max(f.x, f.w * (1.0 - k)));      // the line's fade
    float Fn = mix(F, f.y, k);                                              // the fade already in near's colour
    vec3 B = sceneBg, O0 = mix(ocol, vec3(dot(ocol, vec3(0.299, 0.587, 0.114))), f.z);
    vec3 nu = Fn < 0.999 ? max((near - Fn * B) / (1.0 - Fn), 0.0) : B;   // near's colour before the fade (greyed)
    return clamp(mix(mix(O0, 0.38 * nu, otint), B, F), 0.0, 1.0);
  }
  // the outline's colour: the set one, or (otint > 0, outlineTint) toward the darkened colour of the nearest surface beside
  // the pixel - the one whose silhouette it is - so a line reads as the object's own edge, not a black stroke
  vec3 outlineColour(ivec2 c) {
    if (otint <= 0.0 && !useAux) return ocol;
    ivec2 mx = textureSize(scene, 0) - 1;
    float best = 2.0; vec3 near = ocol; ivec2 qn = c;
    int r = int(ceil(max(1.0, ow)));
    for (int k = 1; k <= 4; k++) {
      if (k > r) break;
      for (int j = 0; j < 8; j++) { ivec2 q = clamp(c + D[j] * k, ivec2(0), mx); float d = depthAtO(q); if (d < best) { best = d; qn = q; } }
    }
    if (best < 2.0) near = sceneAt(qn).rgb;
    if (useAux) return fadeOutline(near, qn);
    return mix(ocol, near * 0.38, otint);
  }
  // the blur's radius (CSS px) of a pixel at depth code a: none within the sharp depth about the focus plane, growing over
  // lensRamp beyond it (focusLens), at least the uniform blur
  // the depth code holds the distance along the pixel's ray less the eye's distance; the focus plane (focusLens) is a
  // plane across the view: compared in axial depth (a picked point off the axis was 26 A off its own plane before)
  float axialOf(float a, ivec2 p) { return (2.0 * a - 1.0 + lensCam.z) * axialK(p) - lensCam.z; }
  float cocOf(float a, ivec2 p) { return max(lens.w, lens.x * 12.0 * smoothstep(lens.z, lens.z + lensRamp, abs(axialOf(a, p) - lens.y))); }
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy), mx = textureSize(scene, 0) - 1;
    vec4 s = sceneAt(c);
    float coverCentre=coverageAt(c,s.a);
    float e = edgeAt(c, s.a);
    vec3 ocolC = e > 0.0 ? outlineColour(c) : ocol;
    bool bgpx = coverCentre < 0.0001;
    float gy = gl_FragCoord.y / float(textureSize(scene, 0).y);
    vec3 rgb = bgpx && bgMode == 1 ? bgOut : bgpx && bgGrad && bgMode == 0 ? bgAt(gy) : s.rgb;
    float lineA = useMesh ? lineAt(c).a : 0.0;
    if (antialias && (!traced || traceMix<=0.0) && surfaceOpacity==1.0 && !bgpx && lineA < 0.02) rgb = smoothEdge(gl_FragCoord.xy / vec2(textureSize(scene, 0)), rgb);
    vec3 rgb0 = rgb;                                  // (before its outline: fogged apart from it, below)
    rgb = mix(rgb, ocolC, e);
    float a = bgMode == 2 ? max(coverCentre,e) : 1.0;
    // Depth is encoded as (eye distance - camera distance + 1) / 2.
    // Gather coverage and premultiplied colour together: background never leaks into PNG edges.
    float radius = cocOf(s.a, c);
    vec3 backdrop = bgMode == 1 ? bgOut : bgAt(gy);
    vec3 sum = vec3(0.0); float coverage = 0.0;
    if (radius > 0.01 || grade.x > 0.0 || grade.z != 0.0 || grade.w != 1.0 || saturation != 1.0 || fogOn || bloom > 0.0) {
      int count = radius > 0.01 ? lensSamples : 1;
      float wsum = 0.0;
      for (int i = 0; i < 32; i++) {
        if (i >= count) break;
        float angle = float(i) * 2.39996323;
        float r = i == 0 ? 0.0 : sqrt(float(i) / float(max(count-1,1)));
        ivec2 pos = clamp(c + ivec2(vec2(cos(angle),sin(angle))*r*radius*pixelScale), ivec2(0), mx);
        vec4 v = sceneAt(pos);
        // a sample counts as far as its own blur reaches this pixel: a sharp surface does not spread its colour into the
        // blurred background around it (otherwise a coloured haze shows about every sharp atom)
        float w = i == 0 ? 1.0 : clamp(cocOf(v.a, pos) * pixelScale + 1.0 - r * radius * pixelScale, 0.0, 1.0);
        if (w <= 0.0) continue;
        float edge = i == 0 ? e : edgeAt(pos, v.a);
        float cover = max(coverageAt(pos,v.a),edge);
        vec3 col;
        if (fogOn && edge > 0.0) {
          // an outline belongs to the nearer surface at its depth step (else black outlines are not dimmed by the
          // focus fog - an outline pixel on the background side takes the background's fog, none): the surface
          // part fogged at its own depth, the outline at its surface's depth, then blended by the outline's softness
          vec3 base = i == 0 ? rgb0 : v.rgb, oc = i == 0 ? ocolC : outlineColour(pos);
          float aO = min(v.a, nearDepth(pos));
          vec3 cs = graded(base, v.a, backdrop), co = graded(oc, aO, backdrop);
          float fS = fogAt(pos, v.a); if (fogDBack) dfog.rgb = backdrop; cs = fogged(cs, fogF2.z > 1.5 ? 0.0 : fS);
          float fO = fogAt(pos, aO); if (fogDBack) dfog.rgb = backdrop; co = fogged(co, fogF2.z > 1.5 ? 0.0 : fO);
          col = mix(cs, co, edge);
          if (fogF2.z > 1.5) { float ff = mix(fS, fO, edge); if (bgMode == 2) cover *= 1.0 - ff; else col = mix(col, backdrop, ff); }
        } else {
          col = i == 0 ? rgb : mix(v.rgb, edge > 0.0 ? outlineColour(pos) : ocol, edge);
          col = graded(col, v.a, backdrop);
          if (fogOn) {
            float ff = fogAt(pos, v.a);
            if (fogDBack) dfog.rgb = backdrop;
            col = fogged(col, fogF2.z > 1.5 ? 0.0 : ff);
            if (fogF2.z > 1.5) { if (bgMode == 2) cover *= 1.0 - ff; else col = mix(col, backdrop, ff); }   // (transparent: into the image's alpha)
          }
        }
        sum += col * cover * w; coverage += cover * w; wsum += w;
      }
      coverage /= wsum; sum /= wsum;
      // the glow: linear light added by a screen blend in linear light, 1 - (1 - c)(1 - g): never past white, nothing over
      // a white backdrop (g = 1 - e^-x of the bloom's light x: an HDR highlight saturates smoothly).
      // Opaque: onto the finished picture, backdrop included. Transparent (premultiplied): a layer whose alpha is its
      // largest channel (display values), screened over colour and alpha alike - colour <= alpha stays true
      vec3 glow = vec3(0.0);
      if (bloom > 0.0 && bloomOn) {
        vec2 bt = 1.0 / vec2(textureSize(bloomTex, 0)), bu = gl_FragCoord.xy / vec2(textureSize(scene, 0));
        vec3 x = 4.0 * texture(bloomTex, bu).rgb
          + 2.0 * (texture(bloomTex, bu + vec2(bt.x, 0)).rgb + texture(bloomTex, bu - vec2(bt.x, 0)).rgb
                 + texture(bloomTex, bu + vec2(0, bt.y)).rgb + texture(bloomTex, bu - vec2(0, bt.y)).rgb)
          + texture(bloomTex, bu + bt).rgb + texture(bloomTex, bu - bt).rgb
          + texture(bloomTex, bu + vec2(bt.x, -bt.y)).rgb + texture(bloomTex, bu + vec2(-bt.x, bt.y)).rgb;
        x = bloomW.x * texelFetch(bloomSrc, c, 0).rgb + bloomW.y * x / 16.0;
        glow = 1.0 - exp(-max(bloomGain * x, 0.0));
      }
      if (bgMode == 2) {
        vec3 gd = bloom > 0.0 ? pow(max(glow, vec3(1e-12)), vec3(1.0 / 2.2)) : vec3(0.0);
        float ga = max(gd.r, max(gd.g, gd.b));
        float a2 = coverage + ga - coverage * ga;
        o = dithered(vec4(min(sum + gd - sum * gd, vec3(a2)), a2));
      } else {
        vec3 base = clamp(sum + backdrop*(1.0-coverage), 0.0, 1.0);
        if (bloom > 0.0) { vec3 bl = pow(max(base, vec3(1e-12)), vec3(2.2)); base = pow(max(bl + glow - bl * glow, vec3(1e-12)), vec3(1.0 / 2.2)); }
        o = dithered(vec4(base, 1.0));
      }
      return;
    }
    if((traced || surfaceOpacity<1.0 || lineA>0.0) && bgMode!=2) rgb=rgb*max(coverCentre,e)+backdrop*(1.0-max(coverCentre,e));
    o = dithered(vec4(rgb * a, a));
  }`;
  // Bloom (16 taps on a ring 4 - 14 px about the pixel drew a faint ring about every small bright point - path-traced
  // specks). A chain of half-size levels as in
  // Jimenez 2014 (Call of Duty: Advanced Warfare): FS_BLOOM_SRC - the picture's light in linear values (the traced
  // radiance before its tone map: HDR; the regular picture's colour decoded, gamma 2.2) of the covered pixels, fogged as
  // shown, past a soft threshold (knee); FS_BLOOM_DOWN - 13 bilinear taps a level (the first with Karis' average, its
  // weight 1 / (1 + luminance / 4): a firefly of the accumulated trace is damped, a speck nearly kept); FS_BLOOM_UP - each
  // level from the smallest up: its own light x its weight + a 3 x 3 tent of the level below, into a target of its own
  // (no blending: Mesa's d3d12 driver under ANGLE's GL backend dropped the CONSTANT_ALPHA factor on the colour - the
  // glow came out ~0). The weights (bloomLevels) sum to 1 (energy kept) and are a function of the level's texel in CSS
  // px, so the glow has one size at any device pixel ratio, window or export size. FS_POST adds the source x its weight
  // and the half-size level read with a tent.
  const FS_BLOOM_SRC = FS_POST.slice(0, FS_POST.indexOf('  void main()')) + `
  uniform float bloomT;
  void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec4 s = sceneAt(c);
    float cov = coverageAt(c, s.a);
    vec3 lin = pow(max(s.rgb, vec3(0.0)), vec3(2.2)) * exp2(2.2 * grade.z);
    if (traced && !(useMesh && lineAt(c).a > 0.0)) {
      vec4 t = texelFetch(tracedImage, c, 0);
      float k = traceOver ? clamp(t.a, 0.0, 1.0) * traceMix : traceMix;
      vec3 reg = pow(max(texelFetch(scene, c, 0).rgb, vec3(0.0)), vec3(2.2));
      lin = mix(reg, t.rgb / max(t.a, 0.0001) * exp2(traceExposure), k);
    }
    float haze = grade.x * smoothstep(0.0, 1.0, clamp((2.0*s.a-1.0-grade.y)/max(1.0-grade.y,0.0001),0.0,1.0));
    cov *= 1.0 - haze;
    if (fogOn) { float ff = fogAt(c, s.a); cov *= (1.0 - dfog.w) * (1.0 - ff); }
    float br = max(lin.r, max(lin.g, lin.b)), kn = max(0.5 * bloomT, 1e-5);
    float rq = clamp(br - bloomT + kn, 0.0, 2.0 * kn); rq = rq * rq / (4.0 * kn);
    lin *= max(rq, br - bloomT) / max(br, 1e-5) * cov;
    float l = dot(lin, vec3(0.2126, 0.7152, 0.0722));
    if (l > 64.0) lin *= 64.0 / l;
    if (any(isnan(lin)) || any(isinf(lin))) lin = vec3(0.0);
    o = vec4(max(lin, vec3(0.0)), 1.0);
  }`;
  const FS_BLOOM_DOWN = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D src; uniform vec2 dst; uniform bool karis; out vec4 o;
  vec2 uv, ts;
  vec3 T(float x, float y) { return texture(src, uv + vec2(x, y) * ts).rgb; }
  float kw(vec3 c) { return 1.0 / (1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722)) * 0.25); }
  void main() {
    uv = gl_FragCoord.xy / dst; ts = 1.0 / vec2(textureSize(src, 0));
    vec3 a = T(-2.0, 2.0), b = T(0.0, 2.0), c = T(2.0, 2.0), d = T(-2.0, 0.0), e = T(0.0, 0.0), f = T(2.0, 0.0);
    vec3 g = T(-2.0, -2.0), h = T(0.0, -2.0), i = T(2.0, -2.0), j = T(-1.0, 1.0), k = T(1.0, 1.0), l = T(-1.0, -1.0), m = T(1.0, -1.0);
    vec3 g0 = (j + k + l + m) * 0.25, g1 = (a + b + d + e) * 0.25, g2 = (b + c + e + f) * 0.25, g3 = (d + e + g + h) * 0.25, g4 = (e + f + h + i) * 0.25;
    vec4 w = vec4(0.125);
    float w0 = 0.5;
    if (karis) { w0 *= kw(g0); w *= vec4(kw(g1), kw(g2), kw(g3), kw(g4)); }
    o = vec4((g0 * w0 + g1 * w.x + g2 * w.y + g3 * w.z + g4 * w.w) / (w0 + w.x + w.y + w.z + w.w), 1.0);
  }`;
  const FS_BLOOM_UP = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D src; uniform sampler2D own; uniform vec2 dst; uniform float gain; uniform float wOwn; out vec4 o;
  void main() {
    vec2 uv = gl_FragCoord.xy / dst, t = 1.0 / vec2(textureSize(src, 0));
    vec3 x = 4.0 * texture(src, uv).rgb
      + 2.0 * (texture(src, uv + vec2(t.x, 0)).rgb + texture(src, uv - vec2(t.x, 0)).rgb + texture(src, uv + vec2(0, t.y)).rgb + texture(src, uv - vec2(0, t.y)).rgb)
      + texture(src, uv + t).rgb + texture(src, uv - t).rgb + texture(src, uv + vec2(t.x, -t.y)).rgb + texture(src, uv + vec2(-t.x, t.y)).rgb;
    o = vec4(wOwn * texelFetch(own, ivec2(gl_FragCoord.xy), 0).rgb + gain * x / 16.0, 1.0);
  }`;
  // the bloom's levels for a w x h picture at ps device px per CSS px: each level's size and weight - a bell over the
  // level's texel size in CSS px on a log scale (BLOOM_MU: its centre, log2 CSS px; BLOOM_OCT: its width in octaves),
  // the levels that fit (at least 2 x 2) normalised to sum 1. BLOOM_T: the threshold, linear (0.73 displayed: the ring's
  // was 0.72), its knee half of it; BLOOM_K: the light added per unit of the bloom setting - side by side with the ring
  // at bloom 0.56, an EMD-7770 specks scene (traced, HDR specks) wanted ~0.5 and a lit regular surface ~0.25
  // (the ring drew any bright pixel's light as far as 14 px whatever its size; light spread conserving its energy shows
  // small points less and large areas more): 0.35 between them
  const BLOOM_MU = 1.25, BLOOM_OCT = 0.9, BLOOM_T = 0.5, BLOOM_K = 0.35;
  function bloomLevels(w, h, ps) {
    const L = []; let lw = w, lh = h;
    for (let i = 0; i <= 14; i++) {
      if (i) { lw = Math.max(1, lw >> 1); lh = Math.max(1, lh >> 1); }
      if (lw < 2 || lh < 2) break;
      const s = 2 ** i / Math.max(ps, 1e-3), bell = j => Math.exp(-0.5 * ((Math.log2(s) - j - BLOOM_MU) / BLOOM_OCT) ** 2);
      if (i && (Math.log2(s) - BLOOM_MU) / BLOOM_OCT > 4) break;
      // (the picture's own pixels, level 0, take the weight of every finer level too: the light kept in place is the
      // same at every pixel ratio)
      L.push({w: lw, h: lh, s, wt: i ? bell(0) : [0, 1, 2, 3, 4, 5, 6, 7].reduce((a, j) => a + bell(j), 0)});
    }
    if (L.length < 2) return [];
    const sum = L.reduce((a, x) => a + x.wt, 0);
    L.forEach(x => { x.wt /= sum; });
    return L;
  }
  Object.assign(VP, {FS_POST, FS_BLOOM_SRC, FS_BLOOM_DOWN, FS_BLOOM_UP, BLOOM_MU, BLOOM_OCT, BLOOM_T, BLOOM_K,
    bloomLevels});
})();
