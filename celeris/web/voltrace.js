// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// 3D map viewer, part 5 of volume.js: the path tracer's programs - the tracer's main shader and its variants
// (FS_RAY_OF), the split outputs, the compile queue (rtPrograms) and its loading note's text, the accumulation and
// the denoiser's shaders.
(function () {
  'use strict';
  const VP = window.CelerisVolumeParts;             // the viewer's parts so far (volume.js: the list)
  const {RAY_GLSL, VOL_GLSL} = VP;
  // Two programs from one source: SCENE 1 with a page scene's inputs (traceScene), SCENE 0 the map alone - without the
  // proxy, the G-buffer and the slice shading, and with one traceHit per bounce. (The scene's parts made the program
  // of a plain map 2.3 times longer; a Direct3D driver inlines traceHit at every call, and the plain view's switch to
  // ray tracing went from immediate to ~20 s of compilation.)
  // vol: the VOLUMETRIC variant (VOL_GLSL; without it the programs of before)
  // specks: SPECKS defined too (VOL_GLSL's specks; undefined, the text the preprocessor passes is that of before)
  const FS_RAY_OF = (scene, vol = false, specks = false) => RAY_GLSL + '\n#define SCENE ' + (scene ? 1 : 0) + '\n#define VOLUMETRIC ' + (vol ? 1 : 0) + '\n' + (vol && specks ? '#define SPECKS 1\n' : '') + `
  uniform bool hasScene; uniform bool useMap; uniform bool rtOver; uniform sampler2D rtCol; uniform sampler2D rtDep; uniform sampler2D rtNorm;
  uniform sampler2D rtScene; uniform sampler3D rtVox; uniform bool useVox; uniform vec3 rtVoxLo; uniform vec3 rtVoxSz; uniform float voxSkip; uniform float rtZA; uniform float rtZB;
  uniform float mapAlpha; uniform bool rtZone; uniform sampler3D rtZw; uniform float rtZero; uniform float rtNear;
  uniform vec3 rtFog; uniform float rtCtx; uniform bool rtScol; uniform sampler3D rtScolT; uniform vec3 rtSq;
  uniform int rtDebug;            // 1: the voxel proxy as seen (its colour x its normal's light), for checking its fit
  uniform int rtPlane; uniform float rtPlaneK; uniform float rtOccR; uniform float rtExp;   // over: the slice's axis (-1 a slab / none), occlusion reach, exposure
  float skipNow;                  // the proxy's skip near a ray's start (voxSkip; 0 for rays off the slice, which is not in it)
  float dz(vec3 q) {                               // the map's density, pulled to 0 outside a zone (modelview's dens)
    float v = d(q);
#if SCENE
    if (rtZone && v > rtZero) v = rtZero + (v - rtZero) * textureLod(rtZw, q, 0.0).r;
#endif
    return v;
  }
  bool mapIn(vec3 q) { return useMap && all(greaterThanEqual(q, vec3(0))) && all(lessThanEqual(q, vec3(1))) && dz(q) >= iso; }
  // the proxy has its own box (rtVoxLo, rtVoxSz in box units: Place molecules' copies stand out of a flat micrograph's box)
  vec3 vq(vec3 q) { return ((q - 0.5) * ext - rtVoxLo) / rtVoxSz; }
  float vx(vec3 q) { vec3 u = vq(q); return any(lessThan(u, vec3(0))) || any(greaterThan(u, vec3(1))) ? 0.0 : textureLod(rtVox, u, 0.0).a; }
  vec3 mapGrad(vec3 q, vec3 e) {
    return vec3(dz(q+vec3(e.x,0,0))-dz(q-vec3(e.x,0,0)),dz(q+vec3(0,e.y,0))-dz(q-vec3(0,e.y,0)),dz(q+vec3(0,0,e.z))-dz(q-vec3(0,0,e.z)))/(e*ext);
  }
  float fogAt(float z) {                           // the page's depth cue (modelview FOG_GLSL): 0 none .. 1 the background
    if (rtFog.z <= 0.0) return 0.0;
    float t = clamp((z - rtFog.x) / max(rtFog.y - rtFog.x, 1e-5), 0.0, 1.0);
    return rtFog.z * t * t * (3.0 - 2.0 * t);
  }
#if VOLUMETRIC
  float volD(vec3 q) { return dz(q); }
  vec3 volAlbedo(vec3 q) {
    vec3 c = useCol ? ramp(textureLod(col, q, 0.0).r) : base;
#if SCENE
    if (rtScol) { vec4 sc = textureLod(rtScolT, q * rtSq, 0.0); c = mix(c, sc.rgb, sc.a); }
#endif
    return pow(max(c, vec3(0)), vec3(2.2));
  }
` + VOL_GLSL + `
#endif
  // the first surface from origin along direction in [minT, maxT]: 0 none, 1 the map, 2 the scene's voxel proxy (withVox:
  // the rays after the first hit). A ray that starts inside the proxy (just off a model surface) leaves it before it can
  // hit it, and the proxy is not looked at within voxSkip (2.5 of its voxels) of the start: a ray off a ribbon's face
  // re-entered the fat proxy of its own strand, and the model came out black. A transparent map is seen but casts no shadow and stops no bounce (as in the
  // regular renderer: a model inside a 65 % transparent shell came out black when the shell absorbed its light)
  // a mesh surface (mesh 1): a crossing counts only where it meets the voxel planes (onMeshLine); meshHit: the last hit was one
  bool meshHit;
  int traceHit(vec3 origin, vec3 direction, float minT, float maxT, bool withVox, out vec3 p, out vec3 n, out vec3 colour) {
    bool mapOn = !withVox || (mapAlpha >= 1.0 && mesh == 0);
    meshHit = false;
    vec3 safeDir = mix(direction, vec3(1e-8), lessThan(abs(direction),vec3(1e-8)));
    vec3 bl = -ext*0.5, bh = ext*0.5;                // the map's box, with the proxy's when the ray looks at it
#if SCENE
    if (withVox && useVox) { bl = useMap ? min(bl, rtVoxLo) : rtVoxLo; bh = useMap ? max(bh, rtVoxLo + rtVoxSz) : rtVoxLo + rtVoxSz; }
#endif
    vec3 a = (bl-origin)/safeDir, b = (bh-origin)/safeDir;
    vec3 lo = min(a,b), hi = max(a,b);
    float nearT = max(max(lo.x,lo.y),lo.z), farT = min(min(hi.x,hi.y),hi.z);
    float t = max(max(nearT,0.0), minT);
    farT = min(farT, maxT);
    if (farT < t) return 0;
    bool capIn;                                      // (the clip: the ray's part in the slab; capIn - it starts on a plane)
    if (!clipRay(origin, direction, t, farT, capIn)) return 0;
    capIn = capIn && (rtClipM & 2) != 0;
    vec3 sz = vec3(textureSize(vol,0)), e = 1.0/sz;
    float dt = 0.65 / max(max(sz.x,sz.y),sz.z);
    float previousT = t, tf0 = -1.0;
    vec3 q0 = (origin+direction*t)/ext+0.5;
    bool previousInside = mapOn && mapIn(q0);
#if SCENE
    bool wv = withVox && useVox;
    bool previousVox = wv && vx(q0) >= 0.5;
#endif
    int kind = previousInside && ((nearT > 0.0 && nearT >= minT) || capIn) && mesh == 0 && (mapAlpha >= 1.0 || randomFloat() < mapAlpha) ? 1 : 0;
    bool capHit = kind == 1 && capIn;                // (entered the slab inside the density: the cut face)
    for (int i=0;i<2048;i++) {
      if (kind != 0 || t >= farT) break;
      previousT = t; t = min(t + dt, farT);
      vec3 q = (origin+direction*t)/ext+0.5;
      bool inside = mapOn && mapIn(q);
      if (inside != previousInside) {
        float left = previousT, right = t;
        for (int j=0;j<6;j++) {
          float mid = (left+right)*0.5;
          if (mapIn((origin+direction*mid)/ext+0.5)==previousInside) left=mid; else right=mid;
        }
        float th = (left+right)*0.5, keep = mapAlpha;
        if (mesh == 1) {
          bool fr = !mFront || tf0 < 0.0 || th - tf0 <= mFrontB;   // (the front layer only: the first crossing's)
          if (tf0 < 0.0) tf0 = th;
          if (fr && onMeshLine((origin+direction*th)/ext+0.5, th, 1.0)) { t = th; kind = 1; meshHit = true; break; }
          keep = 0.0;
        } else if (keep < 1.0) {                   // a transparent surface: kept with its opacity, the way out fainter
          vec3 g = mapGrad((origin+direction*th)/ext+0.5, e);
          float nv = dot(g,g) > 1e-10 ? abs(dot(normalize(g), direction)) : 1.0;
          keep = (previousInside ? 0.4 : 1.0) * (mapAlpha + (1.0 - mapAlpha) * 0.75 * pow(1.0 - nv, 2.0));
        }
        if (keep >= 1.0 || (keep > 0.0 && randomFloat() < keep)) { t = th; kind = 1; break; }
      }
      previousInside = inside;
#if SCENE
      if (wv) {
        bool iv = t - minT > skipNow && vx(q) >= 0.5;
        if (iv && !previousVox) {
          float left = previousT, right = t;
          for (int j=0;j<6;j++) { float mid = (left+right)*0.5; if (vx((origin+direction*mid)/ext+0.5) >= 0.5) right=mid; else left=mid; }
          t = (left+right)*0.5; kind = 2; break;
        }
        previousVox = iv;
      }
#endif
    }
    if (kind == 0) return 0;
    p=origin+direction*t;
    vec3 q=p/ext+0.5;
#if SCENE
    if (kind == 2) {
      vec3 ev = rtVoxSz/vec3(textureSize(rtVox,0))/ext;   // a proxy voxel in the map's texture units
      vec3 g = vec3(vx(q+vec3(ev.x,0,0))-vx(q-vec3(ev.x,0,0)),vx(q+vec3(0,ev.y,0))-vx(q-vec3(0,ev.y,0)),vx(q+vec3(0,0,ev.z))-vx(q-vec3(0,0,ev.z)))/(ev*ext);
      n = dot(g,g)>1e-10 ? -normalize(g) : -direction;
      if (dot(n,direction)>0.0) n=-n;
      vec4 s = textureLod(rtVox, vq(q), 0.0);
      colour = pow(clamp(s.rgb / max(s.a, 1e-3), 0.0, 1.0), vec3(2.2));
      return 2;
    }
#endif
    vec3 grad = mapGrad(q, e);
    n=dot(grad,grad)>1e-10 ? -normalize(grad) : -direction;
    if (capHit) n=clipCapN(direction);
    if (dot(n,direction)>0.0) n=-n;
    vec3 c=useCol ? ramp(textureLod(col,clamp(q-n*e,0.0,1.0), 0.0).r) : base;
#if SCENE
    if (rtScol) { vec4 sc = textureLod(rtScolT, q * rtSq, 0.0); c = mix(c, sc.rgb, sc.a); }
#endif
    if (colorBy==1) {float eyeDistance=length(p-(ctr+rot*vec3(-pan.x,-pan.y,dist)));float depthT=clamp((eyeDistance-dspan.x)/max(dspan.y,1e-4),0.0,1.0);c=mix(front,back,smoothstep(0.0,1.0,depthT));}
    if (meshHit) { n=-direction; if (!useCol) c=mix(c,vec3(0.30,0.56,1.0),0.6); }   // (as FS's mesh: bluer, facing the eye)
    colour=pow(max(c,vec3(0)),vec3(2.2));
    return 1;
  }
  void main() {
    rtBegin();
#if VOLUMETRIC
    vBegin();
#endif
    vec2 jitter=rtJitter;
    vec3 eye, origin, direction;
    cameraRay(!hasScene, eye, origin, direction);   // (a scene's depth of field is the screen pass's: its G-buffer is a pinhole's)
    vec3 forward=rot*vec3(0,0,-1);
    float cosF=max(dot(direction,forward),1e-4);
    // the scene's first hit at the sample's pixel: its distance along the ray, normal and albedo
    float tScene=1e9; vec3 sN=vec3(0.0,0.0,1.0), sC=vec3(0.0);
#if SCENE
    if (hasScene) {
      ivec2 tp=clamp(ivec2(gl_FragCoord.xy+jitter),ivec2(0),textureSize(rtCol,0)-1);
      vec4 mc=texelFetch(rtCol,tp,0);
      float dp=texelFetch(rtDep,tp,0).r;
      if (mc.a>0.5 && dp<1.0) {
        float zm=rtZB/(2.0*dp-1.0+rtZA);
        tScene=zm/cosF;
        sN=normalize(rot*(texelFetch(rtNorm,tp,0).xyz*2.0-1.0));
        vec3 c=mc.rgb;
        if (mc.a<0.875) c=mix(c,vec3(dot(c,vec3(0.299,0.587,0.114))),rtCtx);   // a focus's context: greyer
        sC=pow(clamp(c,0.0,1.0),vec3(2.2));
        if (rtOver) {                              // behind a slice / slab / box edge of the regular picture: not traced
          float code=texelFetch(rtScene,tp,0).a, own=clamp((tScene-dist+1.0)*0.5,0.0,0.99);
          if (code<own-0.004) tScene=1e9;
        }
      }
    }
    skipNow=voxSkip;
    if (rtOver) {
      // the regular picture's own front-most thing (a tomogram slice or slab, the box edges; no molecule in front of it): its
      // colour as drawn, times the share of its light the molecules leave it - the key light (a shadow ray) and the
      // environment (an occlusion ray of rtOccR) against the proxy, 1 where nothing is near, so an open slice is unchanged.
      // Written as the radiance the screen pass tone-maps back to that colour (rtExp: its exposure)
      ivec2 tq=clamp(ivec2(gl_FragCoord.xy+jitter),ivec2(0),textureSize(rtScene,0)-1);
      vec4 sc=texelFetch(rtScene,tq,0);
      if (tScene>1e8) {
        if (sc.a>=0.995 || !useVox) { rtEnd(vec3(0.0),0.0); return; }
        // where: the slice plane itself (rtPlaneK along its axis) - the depth code is 8 bits, its steps drew contour arcs
        // in the shadows - unless the code says something else is there (a box edge); a slab: the code's depth
        float tc=sc.a*2.0+dist-1.0, tp=tc;
        if (rtPlane>=0) { float dk=direction[rtPlane]; if (abs(dk)>1e-6) { float t=(rtPlaneK-origin[rtPlane])/dk; if (t>0.0 && abs(t-tc)<0.02) tp=t; } }
        vec3 p=origin+direction*tp;
        vec3 n=rtPlane==0 ? vec3(1,0,0) : rtPlane==1 ? vec3(0,1,0) : rtPlane==2 ? vec3(0,0,1) : -direction;
        if (dot(n,direction)>0.0) n=-n;
        skipNow=0.0;
        vec3 hp,hn,hc; float eps=0.5*rtVoxSz.x/float(textureSize(rtVox,0).x);
        vec3 K=normalize(rot*keyDir); mat3 lb=basis(K);
        float ph=6.2831853*randomFloat(), lr=material.z*sqrt(randomFloat());
        vec3 L=normalize(K+lb*vec3(lr*cos(ph),lr*sin(ph),0));
        float kw=lightParams.y*max(dot(n,L),0.0)*1.5, aw=material.w*lightParams.x;
        // (a point inside the proxy's edge - a copy's foot on the slice - is under it: shaded; a ray from inside would
        // leave the proxy unseen, and a bright rim ringed every copy)
        // (a contact shadow, not black: the proxy's edge is a voxel wider than the copy)
        bool under=vx((p+n*eps)/ext+0.5)>=0.5;
        float vis=kw>0.0 && traceHit(p+n*eps,L,0.0,1e9,true,hp,hn,hc)!=0 ? 0.0 : 1.0;
        float occ=1.0;                   // fading with the hit's distance (a cut at rtOccR drew arcs round the copies)
        if (traceHit(p+n*eps,cosineDirection(n),0.0,rtOccR,true,hp,hn,hc)!=0) { float u=length(hp-p)/max(rtOccR,1e-6); occ=u*u; }
        float f=under ? 0.45 : aw+kw>1e-4 ? (aw*occ+kw*vis)/(aw+kw) : 1.0;
        vec3 c=sc.rgb*f;
        rtEnd(displayToRadiance(c),1.0);
        return;
      }
    }
#endif
    float tStart=0.0, tMax=rtFog.z>=0.999 ? rtFog.y/cosF : 1e9;
    { vec3 fw=rot*vec3(0,0,1); float sd=dot(direction,fw);
      if (sd<-1e-6) tStart=max(0.0,(rtNear-dot(origin-ctr,fw))/sd); }        // a focus's near plane (modelview clipm 3)
    vec3 throughput=vec3(1),radiance=vec3(0); float coverage=0.0;
    float epsilon=0.9/max(max(float(textureSize(vol,0).x),float(textureSize(vol,0).y)),float(textureSize(vol,0).z));
    // One traceHit in the loop (rt-startup, as modelview's FS_TRACE): the path's rays and their shadow rays take turns, a
    // shadow ray being the step after the hit that asked for it. A Direct3D compiler inlines every call: with a call per
    // ray kind the map's march was compiled three times (ANGLE D3D11 on WARP: 18.3 s for the colour program). The numbers
    // are drawn in the same order as before (a shadow ray draws none: an opaque map, or no map for a see-through one)
    int bounce=0; bool shadow=false, catcher=false, done=false; vec3 so=vec3(0.0), sd=vec3(0.0,0.0,1.0), lit=vec3(0.0); float sl=1e9, catFade=0.0;
#if VOLUMETRIC
    // the haze's transmittance to the camera ray's first event and its in-scatter before it (premultiplied); vZ: the
    // surface behind a cloud event (the depth code of the denoiser and the outlines); dir0: the camera ray's direction.
    // The haze's in-scatter sample asks for a shadow ray of its own (hz*): it is traced first, the one the hit asked for
    // waits (ev*) - the cloud's tracking draws its numbers in the order of before. One traceHit and one cloudWalk a step
    float vT=1.0, vZ=1e9, hzL=1e9, evL=1e9; vec3 vPre=vec3(0.0), dir0=direction, hzO=vec3(0.0), hzD=vec3(0.0,0.0,1.0), hzLit=vec3(0.0), evO=vec3(0.0), evD=vec3(0.0,0.0,1.0), evLit=vec3(0.0);
    bool hzWait=false, hzNow=false, evWait=false;
#ifdef SPECKS
    bool kNee=false;                               // (the last hit took the near specks' light: speckLight)
#endif
    for (int step=0;step<8;step++) {
      if (hzWait) { hzWait=false; hzNow=true; evWait=shadow; evO=so; evD=sd; evL=sl; evLit=lit; shadow=true; so=hzO; sd=hzD; sl=hzL; lit=hzLit; }
#else
    for (int step=0;step<6;step++) {
#endif
      if (!shadow && (done || bounce>bounceCount || bounce>=3)) break;
      vec3 p,n,c; int kind;
      bool cam=!shadow && bounce==0;
      // the bounces look as far as ambient occlusion's reach: what lies beyond does not hide the environment
      float t0=cam ? tStart : 0.0, t1=shadow ? sl : cam ? tMax : aoReach();
      bool vox=!cam, skip=false;
#if SCENE
      bool dbg=cam && rtDebug==1;
      if (cam) t1=min(tScene,tMax);
      if (dbg) { t0=0.0; t1=1e9; vox=true; }
      skip=cam && rtOver && !dbg;
#endif
      kind=skip ? 0 : traceHit(shadow ? so : origin,shadow ? sd : direction,t0,t1,vox,p,n,c);
#if VOLUMETRIC
      // the cloud along this step's ray: a path ray's first collision before what it met (delta tracking; tS: that
      // surface, the floor or the ray's reach), or a shadow ray's transmittance to its light when nothing blocks it (ratio
      // tracking; the shadow catcher's ray: none)
      float tS=kind!=0 ? length(p-origin) : cam ? 1e9 : aoReach();
#if SCENE
      if (cam && kind==0 && tScene<min(tMax,1e8)) tS=tScene;
#endif
      if (!shadow && rtFloorMode==2) { float tq=floorT(origin,direction); if (tq>0.0 && tq<tS && floorFade(origin+direction*tq)>0.0) tS=tq; }
      bool walk=vCloud>0 && (!shadow || (kind==0 && (hzNow || !catcher)));
      float wv=walk ? cloudWalk(shadow ? so : origin,shadow ? sd : direction,shadow ? 0.0 : t0,shadow ? sl : tS,shadow) : shadow ? 1.0 : -1.0;
#endif
      if (shadow) {
        shadow=false;
#if VOLUMETRIC
        if (hzNow) {                             // the haze's shadow ray: its light through the media; then the hit's own
          if (kind==0) vPre+=lit*wv*hazeTr(so,sd,sl);
          hzNow=false;
          if (evWait) { evWait=false; shadow=true; so=evO; sd=evD; sl=evL; lit=evLit; }
          continue;
        }
#endif
        if (catcher) { coverage=kind!=0 ? 0.65*catFade : 0.0; break; }   // (no first hit: the background's depth - no outlines on it)
#if VOLUMETRIC
        if (kind==0) radiance+=lit*wv*hazeTr(so,sd,sl);   // (through the cloud and the haze too)
#else
        if (kind==0) radiance+=lit;
#endif
        continue;
      }
#if SCENE
      if (dbg) { if (kind==2) { radiance=c*(0.3+0.7*max(dot(n,-direction),0.0)); coverage=1.0; } break; }
      if (cam) {
        if (kind==0 && tScene<min(tMax,1e8)) { kind=2; p=origin+direction*tScene; n=dot(sN,direction)>0.0 ? -sN : sN; c=sC; }
        if (kind!=0) coverage=1.0-fogAt(length(p-origin)*cosF);
      }
#else
      if (cam && kind!=0) coverage=1.0-fogAt(length(p-origin)*cosF);
#endif
#if VOLUMETRIC
      // the media before the surface (or the floor) the ray meets: a cloud event (kind 4) and, on the camera ray, the haze
      bool med=false;
#ifdef SPECKS
      float tk=-1.0; vec3 kc=vec3(0.0); bool kGlow=false;
#endif
      {
        float tc=wv;
#ifdef SPECKS
        // a speck before the cloud's event and what the camera ray met (not beyond a shadow catcher): the event instead
        if (bounce==0) { float lim=tc>0.0 ? tc : tS, tq=floorT(origin,direction); if (rtFloorMode==1 && tq>0.0) lim=min(lim,tq); tk=speckHit(origin,direction,t0,lim,kc,kGlow); }
        // a bounce ray (speck light on): the far specks' glow before what it met (the reach: to the region's end when it
        // met nothing - the occlusion's is the environment's; the floor stops it)
        else if (vSpkL>0.0) {
          float tq=floorT(origin,direction), lim=tc>0.0 ? tc : kind==0 ? 1e9 : tS;
          if (rtFloorMode==2 && tq>0.0 && tq<lim && floorFade(origin+direction*tq)>0.0) lim=tq;
          radiance+=throughput*speckGlow(origin,direction,lim,eye,kNee);
        }
        if (tk>0.0) tc=tk;
#endif
        if (bounce==0 && vHaze==1) {
          vec3 xh; float wh; vT=hazeAt(origin,direction,tc>0.0 ? tc : tS,xh,wh);
          if (wh>0.0) {
            vPre+=wh*vHazeC*mediumAmbient()*rtSizes.z;
            rtHitP=xh; vec3 Lh; vec3 lh=mediumLight(direction,vHazeC,vHazeP.y,Lh);
            if (dot(lh,lh)>0.0) { hzWait=true; hzO=xh; hzD=Lh; hzL=rtLightT; hzLit=wh*lh; }   // (its shadow ray: the next step)
          }
        }
        if (tc>0.0) {
          med=true; kind=4; p=origin+direction*tc; n=-direction; c=cloudAlbedo(p/ext+0.5);
          if (bounce==0) { coverage=1.0-fogAt(tc*cosF); vZ=tS; }
        }
#ifdef SPECKS
        if (tk>0.0) { med=false; kind=5; c=kGlow ? min(kc,vec3(1.0)) : kc; }   // (the denoiser's depth: the speck's own)
#endif
      }
#endif
      // the floor: a surface of the scene (rtFloorMode 2), or a shadow catcher seen by the camera's rays (1): the
      // background, its coverage the share of the light the scene takes from it there
      hitMat=vec2(-1.0);
      float tf=floorT(origin,direction);
      if (tf>0.0 && (kind==0 || tf<length(p-origin)) && (rtFloorMode==2 || bounce==0)) {
        vec3 fp=origin+direction*tf, fn=rtFloorP.xyz;
        float fade=floorFade(fp);
        if (rtFloorMode==1) {                    // the background, darkened where the key light's shadow falls
          vec3 L; float up=catcherRay(L);
          if (up>0.0) { shadow=true; catcher=true; so=fp+fn*epsilon; sd=L; sl=rtLightT; catFade=fade; continue; }
          coverage=0.0;
#if VOLUMETRIC
          if (hzWait) { done=true; continue; }   // (the haze's shadow ray first: the path ends after it)
#endif
          break;
        }
        if (fade<=0.0 && kind==0) {
          if (bounce>0) radiance+=throughput*environment(direction);
#if VOLUMETRIC
          if (hzWait) { done=true; continue; }   // (the haze's shadow ray first: the path ends after it)
#endif
          break;
        }
        if (fade>0.0) {
          kind=3; p=fp; n=fn; c=vec3(0.8); hitMat=vec2(0.9,0.0);
          if (bounce==0) coverage=(1.0-fogAt(tf*cosF))*fade;
        }
      }
      if (kind==0) {
        if (bounce>0) radiance+=throughput*environment(direction);
#if VOLUMETRIC
        if (hzWait) { done=true; continue; }   // (the haze's shadow ray first: the path ends after it)
#endif
        break;
      }
      if (bounce==0) { rtFirst(n,length(p-eye),c); if (kind==3) rtZ=1.0; }    // (the floor: the background's depth code)
      else if (rtAO.y<1.0) { radiance+=throughput*(1.0-rtAO.y)*environment(direction); throughput*=rtAO.y; }   // occlusion's strength
#if VOLUMETRIC
      if (med && bounce==0) rtZ=vZ<1e8 ? clamp((length(origin+direction*vZ-eye)-dist+1.0)*0.5,0.0,0.999) : 1.0;
#endif
      if (rtFirstOnly) break;
#ifdef SPECKS
      // a speck: its glow (emitted: the path ends), or the lights it reflects - a medium's event with its own phase
      // function (the light picked as mediumLight, a shadow ray through the media the next step), then scattered on
      if (kind==5) {
        if (kGlow) { radiance+=throughput*kc; if (hzWait) { done=true; continue; } break; }
        radiance+=throughput*c*mediumAmbient()*rtSizes.z; rtHitP=p; vec3 Lk; vec3 lk=mediumLight(direction,c,vSpkA.w,Lk);
        if (dot(lk,lk)>0.0) { lit=throughput*lk; shadow=true; so=p; sd=Lk; sl=rtLightT; }
        throughput*=c; origin=p; direction=hgSample(direction,vSpkA.w); bounce++; continue;
      }
#endif
#if VOLUMETRIC
      // one shadow ray for a medium's or a surface's light (the next step: through the cloud and the haze too)
      vec3 view=-direction, L, l;
      if (med) { radiance+=throughput*c*mediumAmbient()*rtSizes.z; rtHitP=p; l=mediumLight(direction,c,vCloudP.w,L); }
      else { radiance+=throughput*ambientFill(n,c); rtHitP=p; l=directLight(n,view,c,L); }
      float lT=rtLightT;
#ifdef SPECKS
      // speck light at a surface: the shadow ray goes to the scene's light or to a glowing speck near it (speckLight),
      // picked by their unshadowed light, each divided by its chance (one shadow ray, one random number for the pick)
      kNee=!med && vSpkL>0.0;
      if (kNee) {
        vec3 Ls; float dls; vec3 ls=speckLight(p,n,eye,Ls,dls);
        if (dot(ls,ls)>0.0) {
          float pf; ls*=bsdf(n,view,Ls,c,pf)*max(dot(n,Ls),0.0);
          float a=dot(ls,vec3(0.2126,0.7152,0.0722)), b=dot(l,vec3(0.2126,0.7152,0.0722)), P=a/max(a+b,1e-20);
          if (P>0.0) { if (P>=1.0 || vRand()<P) { l=ls/P; L=Ls; lT=dls; } else l/=1.0-P; }
        }
      }
#endif
      if (dot(l,l)>0.0) { lit=throughput*l; shadow=true; so=med ? p : p+n*epsilon; sd=L; sl=lT; }
      if (med) { throughput*=c; origin=p; direction=hgSample(direction,vCloudP.w); bounce++; continue; }
#else
      vec3 view=-direction;
      radiance+=throughput*ambientFill(n,c);
      rtHitP=p;
      vec3 L; vec3 l=directLight(n,view,c,L);
      if (dot(l,l)>0.0) { lit=throughput*l; shadow=true; so=p+n*epsilon; sd=L; sl=rtLightT; }
#endif
      vec3 next=nextDirection(n,view); float pdf;
      vec3 f=bsdf(n,view,next,c,pdf);
      throughput*=f*max(dot(n,next),0.0)/max(pdf,1e-6);
      if (max(max(throughput.x,throughput.y),throughput.z)<0.0001) done=true;
      origin=p+n*epsilon; direction=next; bounce++;
    }
#if VOLUMETRIC
    if (vHaze==1) {                                // the haze over what the camera ray met (premultiplied by the coverages)
      if (coverage<=0.0 && vT<1.0) { rtN=-dir0; rtZ=1.0; rtA=vHazeC; }   // (the haze alone: the denoiser's guide)
      float C=(1.0-vT)+vT*coverage; vec3 P=vPre+vT*coverage*radiance;
      radiance=C>1e-6 ? P/C : vec3(0.0); coverage=C;
    }
#endif
    rtEnd(radiance,coverage);
  }`;
  const FS_RAY = FS_RAY_OF(true), FS_RAY_MAP = FS_RAY_OF(false), FS_RAY_MAP_V = FS_RAY_OF(false, true);   // (_V: the map alone with the volumetric media)
  const FS_RAY_MAP_VS = FS_RAY_OF(false, true, true);           // (and the specks)
  // a tracer's source with one output (RAY_GLSL RT_OUT k: 0 the colour, 1 the first hit's normal + depth, 2 its albedo)
  const rtOut = (src, k) => src.replace(/^(\s*#version[^\n]*\n)/, `$1#define RT_OUT ${k}\n`);
  // the split tracer's colour sample (one output, an RGBA32F target of its own) added to the sums: part 0 colour x
  // coverage + coverage into sum0, part 1 the squared luminance into sum2's alpha (rtEnd's, from the same numbers)
  const FS_SPLIT = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D smp; uniform int part; out vec4 o;
  void main() { vec4 s = texelFetch(smp, ivec2(gl_FragCoord.xy), 0);
    if (part == 0) { o = s; return; }
    float l = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722)); o = vec4(0.0, 0.0, 0.0, l * l); }`;
  // The path tracer's programs by their source text: one per text for the context's life (ray
  // tracing off and on, a setting changed, a page's scene tracer set again: no compile); made without waiting for the
  // compiler (KHR_parallel_shader_compile: COMPLETION_STATUS polled, the page answers meanwhile), then drawn once into a
  // 1 x 1 scissor and fenced before the first sample ('warm': a driver that compiles more at a program's first draw - a
  // Vulkan pipeline, a Direct3D output layout - does it while the regular picture stays and nothing waits for it).
  // state(pr, wait): 'compiling' -> 'linked' (draw it once and warm()) -> 'warming' -> 'ready'; throws when the link
  // failed. Without the extension, or wait (an export), the link is read at once (the read waits for the compiler).
  const WARM_MAX_MS = 10000;
  // Loading the path tracer: the note over the view while its programs compile (the viewer's rtLoadNote), and how long
  // the view waits for them before it keeps the regular renderer (RT_LOAD_MAX_MS; opts.rtLoadMaxMs). Windows, RTX 5080,
  // ANGLE Direct3D 11, fancy look: the map tracer's programs 8.4 s, the map + model tracer's 13.8 s on the driver's
  // threads (Edge, Chrome: KHR_parallel_shader_compile); Firefox has no such extension and each program's first look
  // waits for its compile on the page's thread (map 7.7 + 2.1 + 2.4 s, map + model 14.7 + 4.9 + 6.8 s).
  // phase 'loading' | 'slow' (gave up) | 'failed' -> {spin, title, sub, reason} (reason: the panels' status line)
  const RT_LOAD_MAX_MS = 60000;
  function rtLoadText(phase, ms = 0, parallel = true, limitMs = RT_LOAD_MAX_MS, why = '') {
    if (phase === 'loading') return {spin: true, title: `Loading the ray tracer… ${Math.max(0, Math.floor(ms / 1000))} s`,
      sub: parallel ? 'The regular picture is shown until it is ready.'
        : 'The view stays still until it is ready; this browser may pause the page for a few seconds at the end.'};
    if (phase === 'slow') {
      const reason = `The ray tracer did not load within ${Math.round(limitMs / 1000)} s on this computer; using the regular renderer. Turn ray tracing off and on to try again.`;
      return {spin: false, title: 'The ray tracer did not load', sub: `It took over ${Math.round(limitMs / 1000)} s on this computer. The regular renderer is shown; turn ray tracing off and on to try again.`, reason};
    }
    if (phase === 'failed') return {spin: false, title: 'The ray tracer could not be loaded', sub: why || 'Using the regular renderer.', reason: why};
    return null;
  }
  function rtPrograms(gl, vs, {parallel = null, mark = () => {}} = {}) {
    const cache = new Map();
    function make(fs, name) {
      const t = performance.now();
      const pr = gl.createProgram(), f = gl.createShader(gl.FRAGMENT_SHADER);
      gl.shaderSource(f, fs); gl.compileShader(f);
      gl.attachShader(pr, vs); gl.attachShader(pr, f);
      gl.bindAttribLocation(pr, 0, 'p');
      gl.linkProgram(pr);
      const locs = new Map();
      pr.U = n => { if (!locs.has(n)) locs.set(n, gl.getUniformLocation(pr, n)); return locs.get(n); };
      pr.pending = true; pr.frag = f; pr.t0 = performance.now(); pr.label = name; pr.polls = 0; pr.pollMax = 0; pr.warm = false; pr.fence = null;
      mark('issue ' + name, pr.t0 - t, {chars: fs.length});
      return pr;
    }
    function state(pr, wait) {
      if (pr.lost) throw new Error('the WebGL context was lost');   // (forget(): never drawn again)
      if (pr.pending) {
        if (parallel && !wait) {
          const t = performance.now(), done = gl.getProgramParameter(pr, parallel.COMPLETION_STATUS_KHR), dt = performance.now() - t;
          pr.polls++; pr.pollMax = Math.max(pr.pollMax, dt);
          if (!done) return 'compiling';
        }
        const t = performance.now(), ok = gl.getProgramParameter(pr, gl.LINK_STATUS), dt = performance.now() - t;
        if (!ok) { const log = gl.getShaderInfoLog(pr.frag) || gl.getProgramInfoLog(pr); cache.forEach((v, k) => { if (v === pr) cache.delete(k); }); throw new Error(log || 'link failed'); }
        pr.pending = false; pr.ms = performance.now() - pr.t0;
        mark('ready ' + pr.label, pr.ms, {linkStatusMs: Math.round(dt * 10) / 10, polls: pr.polls, pollMaxMs: Math.round(pr.pollMax * 10) / 10, waited: !!wait || !parallel});
      }
      if (pr.warm || wait) return 'ready';
      if (!pr.fence) return 'linked';
      const F = pr.fence;
      if (!F.done) {
        // (a fence that failed - WAIT_FAILED - or has not signalled within WARM_MAX_MS ends the warming all the same:
        // the samples start, and wait for the GPU as any draw does; otherwise "Preparing the ray tracer" would poll
        // every 30 ms for ever)
        const r = gl.clientWaitSync(F.f, F.polled ? 0 : gl.SYNC_FLUSH_COMMANDS_BIT, 0), age = performance.now() - F.t; F.polled = true;
        const ok = r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED, failed = r === gl.WAIT_FAILED;
        if (!ok && !failed && age < WARM_MAX_MS) return 'warming';
        F.done = true; gl.deleteSync(F.f);
        mark((ok ? 'warm ' : failed ? 'warm fence failed ' : 'warm timed out ') + F.names.join(', '), age);
      }
      pr.warm = true; pr.fence = null;
      return 'ready';
    }
    // after one draw of each of these programs (the caller's, 1 x 1): a fence they share; ready when it signals
    function warm(prs) {
      const list = prs.filter(pr => !pr.pending && !pr.warm && !pr.fence);
      if (!list.length) return;
      const f = typeof gl.fenceSync === 'function' ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
      if (!f) { list.forEach(pr => { pr.warm = true; }); return; }
      gl.flush();
      const F = {f, polled: false, done: false, t: performance.now(), names: list.map(pr => pr.label)};
      list.forEach(pr => { pr.fence = F; });
    }
    function drop() {
      for (const pr of new Set(cache.values())) { if (pr.fence && !pr.fence.done) { pr.fence.done = true; gl.deleteSync(pr.fence.f); } gl.deleteProgram(pr); }
      cache.clear();
    }
    // a lost context: its programs and fences are gone with it - none is kept or used again (state() throws for one a
    // caller still holds), the next get() makes a new one
    function forget() {
      for (const pr of cache.values()) { pr.lost = true; pr.fence = null; }
      cache.clear();
    }
    return {
      get(fs, name = 'program') { let pr = cache.get(fs); if (!pr) { pr = make(fs, name); cache.set(fs, pr); } return pr; },
      has: fs => cache.has(fs), state, warm, drop, forget, get size() { return cache.size; },
      made: fs => { const pr = cache.get(fs); return !!pr && !pr.pending; },   // (compiled and its link read: no wait)
    };
  }
  const FS_ACCUM = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D fresh; uniform sampler2D history; uniform int count;
  out vec4 o;
  void main(){ivec2 p=ivec2(gl_FragCoord.xy);vec4 s=texelFetch(fresh,p,0);
    o=count==0 ? s : mix(texelFetch(history,p,0),s,1.0/float(count+1));}`;
  // The sums (rt-quality: samples added by blending into float targets; a GPU without float blending keeps FS_ACCUM's
  // running mean and no denoiser): sum0 = colour x coverage + coverage and sum2 = albedo x coverage + squared luminance
  // (both RGBA32F, every sample: the variance's moments over the colour's samples - a squared luminance that stops
  // at 64 samples while the mean goes on reads a changing mean as no variance), sum1 =
  // first-hit normal + depth code over the first auxN samples (RGBA16F). FS_RESOLVE: the mean (den 0), or the
  // denoiser's input - the illumination (colour / albedo) and its variance (the mean's: the samples' variance / count;
  // from the 3 x 3 neighbourhood for the first 4 samples). FS_ATROUS: one level of the edge-aware a-trous wavelet filter
  // (5 x 5 B3 spline at a step of 1, 2, 4, 8 px; weights from the normal, the depth over its local slope and the
  // luminance over 2 - 4 x its standard deviation - SVGF's edge stops, Schied et al. 2017; Dammertz et al. 2010), the last level
  // multiplied by the albedo again and mixed with the mean by the denoiser's strength. As samples gather, the variance and
  // so the filter shrink: the image converges to the plain mean.
  const ATROUS_HEAD = `#version 300 es
  precision highp float; precision highp sampler2D;
  uniform sampler2D sum0; uniform sampler2D sum1; uniform sampler2D sum2; uniform float count; uniform float auxN;
  uniform float albN;             // the albedo's samples (0: count; the split tracer of Direct3D: the first auxN)
  const float EPS_A = 0.02;
  vec4 S0(ivec2 p) { return texelFetch(sum0, p, 0) / count; }
  vec4 S1(ivec2 p) { return texelFetch(sum1, p, 0) / auxN; }
  vec4 S2(ivec2 p) { vec4 s = texelFetch(sum2, p, 0); return vec4(s.rgb / (albN > 0.0 ? albN : count), s.a / count); }   // (squared luminance: every sample, as the colour)
  float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
  vec3 albedoAt(ivec2 p) { return max(S2(p).rgb, vec3(EPS_A)); }
  `;
  const FS_RESOLVE = ATROUS_HEAD + `
  uniform int den; out vec4 o;
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(sum0, 0) - 1;
    vec4 c = S0(p);
    if (den == 0) { o = c; return; }
    // nothing to take the albedo off (background, a slice drawn as is): variance -1, the filter leaves it out (its colour
    // over the floor albedo, a huge "illumination", had blown up its neighbours' variance and blurred PlaceMolecules'
    // copies against the micrograph)
    if (S2(p).r + S2(p).g + S2(p).b < 3.0 * EPS_A * c.a || c.a < 1e-4) { o = vec4(c.rgb, -1.0); return; }
    vec3 il = c.rgb / albedoAt(p);
    float v;
    if (auxN >= 4.0) v = max(0.0, S2(p).a - lum(c.rgb) * lum(c.rgb)) / count / max(lum(albedoAt(p)) * lum(albedoAt(p)), 1e-4);
    else {                                          // the first samples: the spread of the illumination about this pixel
      float s = 0.0, s2 = 0.0, k = 0.0;
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        ivec2 q = clamp(p + ivec2(x, y), ivec2(0), mx);
        vec4 cq = S0(q);
        if (S2(q).r + S2(q).g + S2(q).b < 3.0 * EPS_A * cq.a || cq.a < 1e-4) continue;
        float l = lum(cq.rgb / albedoAt(q)); s += l; s2 += l * l; k += 1.0;
      }
      s /= max(k, 1.0); v = max(0.0, s2 / max(k, 1.0) - s * s);
    }
    o = vec4(il, v);
  }`;
  const FS_ATROUS = ATROUS_HEAD + `
  uniform sampler2D cur; uniform int stepPx; uniform bool last; uniform float strength; uniform float sigL; out vec4 o;
  const float H[3] = float[3](0.375, 0.25, 0.0625);
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(sum0, 0) - 1;
    vec4 c0 = texelFetch(cur, p, 0), a0 = S1(p), m0 = S0(p);
    vec3 alb = albedoAt(p);
    if (c0.a < 0.0) { o = last ? m0 : c0; return; }            // (FS_RESOLVE: not filtered)
    vec3 n0 = a0.xyz / max(length(a0.xyz), 1e-4);
    float gz = 0.5 * max(abs(S1(min(p + ivec2(1, 0), mx)).w - S1(max(p - ivec2(1, 0), ivec2(0))).w),
                         abs(S1(min(p + ivec2(0, 1), mx)).w - S1(max(p - ivec2(0, 1), ivec2(0))).w));
    float vb = 0.0, wb = 0.0;                      // the variance blurred 3 x 3 (SVGF: a steadier edge stop)
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      float k = (x == 0 ? 0.5 : 0.25) * (y == 0 ? 0.5 : 0.25), vq = texelFetch(cur, clamp(p + ivec2(x, y), ivec2(0), mx), 0).a;
      if (vq >= 0.0) { vb += k * vq; wb += k; }
    }
    float l0 = lum(c0.rgb), sd = sqrt(max(vb / wb, 0.0));
    vec3 sum = vec3(0.0); float wsum = 0.0, vsum = 0.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
      ivec2 q = p + ivec2(x, y) * stepPx;
      if (any(lessThan(q, ivec2(0))) || any(greaterThan(q, mx))) continue;
      vec4 c = texelFetch(cur, q, 0), a = S1(q);
      float h = H[abs(x)] * H[abs(y)], w = h;
      if (x != 0 || y != 0) {
        if (c.a < 0.0) continue;
        float nl = length(a.xyz);
        w *= nl > 1e-4 ? pow(max(dot(n0, a.xyz / nl), 0.0), 64.0) : 0.0;
        w *= exp(-abs(a.w - a0.w) / (gz * float(stepPx) * length(vec2(x, y)) + 2e-4));
        w *= exp(-abs(lum(c.rgb) - l0) / (sigL * sd + 1e-4));
      }
      sum += c.rgb * w; vsum += c.a * w * w; wsum += w;
    }
    vec3 il = sum / wsum; float v = vsum / (wsum * wsum);
    if (!last) { o = vec4(il, v); return; }
    o = vec4(mix(m0.rgb, il * alb, strength), m0.a);
  }`;
  Object.assign(VP, {FS_RAY_OF, FS_RAY, FS_RAY_MAP, FS_RAY_MAP_V, FS_RAY_MAP_VS, rtOut, FS_SPLIT, WARM_MAX_MS,
    RT_LOAD_MAX_MS, rtLoadText, rtPrograms, FS_ACCUM, FS_RESOLVE, FS_ATROUS});
})();
