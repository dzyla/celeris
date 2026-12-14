# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One close-up of bgal_detail.png, path traced in the style of tmv_detail.png (NOTES_bgal2.md, NOTES_tmv.md): the
dashboard's standalone 3D view (web/view.html) in headless Chromium, the viewer's progressive path tracer, matte.
Three kinds of render with one camera:
  pass 1 (default): the map as a transparent surface zoned around the shown residues, with the model in sticks;
  pass 2 (--empty, with a spec whose model sits on an empty map of the same box): the sticks alone on a transparent
         background, laid over pass 1 so the carbons keep their full colour (compose_bgal2_detail.py --tmv);
  locator (--locate): the regular renderer, each shown residue in its own flat colour, for label positions.
Set for this page only (init-script hooks; no code default changes): the element colours (modelgeom.js ELEM; carbons
amber), the residues in sticks and in the map zone = exactly the --res list (modelgeom.js nearResidues answers with
that list), and the model view's trace kept (CelerisModelView.attach) for the orientation search.

    python bgal2_site.py PROJECT SPEC.json OUT.png --res A:58,A:59,A:60,A:123,A:124,A:125 --focus A:59
        [--orient ring|spread|none] [--tilt 35] [--replay ax,ay,roll] [--span 16] [--zone 2.2] [--rt 256]
        [--post ax,ay,az] [--dust 0.05] [--empty] [--locate] [--width 1000 --height 1000 --scale 2] [--angle gl-egl]

--orient: ring = the focus residue's aromatic ring --tilt deg from face-on, the shown atoms spread widest; spread = the
shown atoms spread widest with the fewest overlaps; strands = two strands (the first and second half of --res) both in
the screen plane and horizontal; helix = the stretch's ends (first and last quarter of its CAs) farthest apart, horizontal. The search turns about x then y in 10 deg steps, then rolls the
view about z (ring above its CA; for spread, the focus residue's CA->CB up). Prints the turn as "replay" so the other
passes use exactly the same camera (--replay ax,ay,roll skips the search)."""
import argparse, base64, json, os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
from celeris import render

# matte under the rt-quality tracer's studio lights (2026-11-17); before: rtLightSize 0.35, rtEnvironment 1.3, 2 bounces
MATTE = {"rtRoughness": 1.0, "rtReflectivity": 0.0, "specular": 0}
ap = argparse.ArgumentParser()
ap.add_argument("project"); ap.add_argument("spec"); ap.add_argument("out")
ap.add_argument("--res", required=True); ap.add_argument("--focus", required=True)
ap.add_argument("--orient", default="none"); ap.add_argument("--tilt", type=float, default=35)
ap.add_argument("--replay", default=""); ap.add_argument("--span", type=float, default=16)
ap.add_argument("--post", default="", help="turns after the replay / search, degrees about the screen's x,y,z: 'ax,ay,az'")
ap.add_argument("--dust", type=float, default=0, help="hide surface pieces inside the zone smaller than this share of "
                                                      "the zone's largest piece (0: none)")
ap.add_argument("--dust-a3", type=float, default=0, help="with --dust: hide the pieces inside the zone smaller than this "
                                                           "volume (A^3) instead of a share of the largest (one value for every panel)")
ap.add_argument("--carbons", default="", help="carbon colours by residue index: END:#rrggbb,END:#rrggbb (residues < END; "
                                              "TMV: protein / RNA), as tmv_site.py")
ap.add_argument("--zone", type=float, default=2.2); ap.add_argument("--rt", type=int, default=256)
ap.add_argument("--empty", action="store_true"); ap.add_argument("--locate", action="store_true")
ap.add_argument("--width", type=int, default=1000); ap.add_argument("--height", type=int, default=1000)
ap.add_argument("--scale", type=float, default=2)
ap.add_argument("--elem", default="C=#f2b33d,N=#4d8ff0,O=#ee6267,S=#e8d44d")
ap.add_argument("--graphics", default="", help="viewer.setGraphics patch over the matte one (JSON), e.g. exposure")
ap.add_argument("--rt-graphics", default="", help="tracer settings with the trace's start (JSON, over the poster preset)")
ap.add_argument("--angle", default="gl-egl"); ap.add_argument("--retries", type=int, default=6)
a = ap.parse_args()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]
LOCATE = ["#ff0000", "#00c000", "#0000ff", "#ff00ff", "#00c0c0", "#c0c000", "#800000", "#008080"]

HOOK = r"""([elem]) => {
  let g; Object.defineProperty(window, 'CelerisModelGeom', {configurable: true, get() { return g; }, set(v) {
    if (v && v.ELEM) Object.assign(v.ELEM, elem);
    if (v && v.nearResidues && !v.__list) { const nr = v.nearResidues; v.nearResidues = (T, r, rad, n, by) => {
      const L = window.__list; if (!L) return nr(T, r, rad, n, by);
      const o = new Uint8Array((T.residues.key || []).length); for (const k of L) o[k] = 1; return o; }; v.__list = true; }
    g = v; }});
  let M; Object.defineProperty(window, 'CelerisModelView', {configurable: true, get() { return M; }, set(v) {
    if (v && v.attach && !v.__kept) { const at = v.attach; v.attach = (vw, cv, trace, o) => { window.__trace = trace; return at(vw, cv, trace, o); }; v.__kept = true; }
    M = v; }});
}"""

SITE = r"""async ([res, focus, span, zone, orient, tilt, replay, locate, cols, post, dust, dustA3]) => {
  const cv = window.celerisView, m = cv.model, v = cv.viewer, T = window.__trace;
  const keys = T.residues.key || [], idx = s => keys.findIndex(k => k.startsWith(s + ':'));
  const L = res.map(idx);
  let r = idx(focus);
  if (focus === 'centre' && L.every(i => i >= 0)) {     // the residue whose CA is nearest the shown CAs' centroid (the view's centre)
    const caOf = q => { for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === q) return i + 1; return 0; };   // atoms N, CA, ...
    const P = L.map(q => caOf(q)).map(i => [T.xyz[3 * i], T.xyz[3 * i + 1], T.xyz[3 * i + 2]]);
    const c = [0, 1, 2].map(k => P.reduce((s, p) => s + p[k], 0) / P.length);
    let bd = 1e9; P.forEach((p, k) => { const d = Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]); if (d < bd) { bd = d; r = L[k]; } });
  }
  if (L.some(i => i < 0) || r < 0) return {error: 'residue not found', L, r};
  window.__list = L;
  m.set({mode: 'sticks', context: 'off', nbr_a: 0});
  if (m.editResidues) m.editResidues(L);
  m.focus(r, {span_a: span, animate: false});
  m.zone({on: true, scope: 'near', around: r, radius_a: zone, n: 0});
  m.set({front_a: 60, depth_from_a: 60, depth_len_a: 40});
  if (locate) { const n = keys.length, c = new Uint8Array(3 * n).fill(255);
    L.forEach((q, k) => { const h = cols[k % cols.length]; c.set([1, 3, 5].map(j => parseInt(h.slice(j, j + 2), 16)), 3 * q); });
    m.customColors(c); }
  // atoms in the model file's order (N, CA, C, O, CB, CG, ...): ring and CA found by their place in the residue
  const atoms = []; for (let i = 0; i < T.n_atoms; i++) if (L.includes(T.res[i])) atoms.push(i);
  const own = q => atoms.filter(i => T.res[i] === q), rname = q => (keys[q] || '').split(':').pop();
  const RINGPOS = {TRP: [7, 9, 10, 11, 12, 13], TYR: [5, 6, 7, 8, 9, 10], PHE: [5, 6, 7, 8, 9, 10], HIS: [5, 6, 7, 8, 9]};
  const ring = (RINGPOS[rname(r)] || []).map(k => own(r)[k]).filter(i => i !== undefined);
  const scr = ids => ids.map(i => m.screenOf(i));
  const area = P => { let s = 0; for (let k = 0; k < P.length; k++) { const p = P[k], q = P[(k + 1) % P.length]; s += p.x * q.y - q.x * p.y; } return Math.abs(s) / 2; };
  const cen = P => P.reduce((o, p) => ({x: o.x + p.x / P.length, y: o.y + p.y / P.length}), {x: 0, y: 0});
  const hull = P => { const Q = P.slice().sort((p, q) => p.x - q.x || p.y - q.y), cr = (o, p, q) => (p.x - o.x) * (q.y - o.y) - (p.y - o.y) * (q.x - o.x);
    const lo = [], up = []; for (const p of Q) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (const p of Q.slice().reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); } return lo.slice(0, -1).concat(up.slice(0, -1)); };
  const bonded = new Set(); if (T.bonds) for (let k = 0; k < T.bonds.length; k += 2) bonded.add(T.bonds[k] + ',' + T.bonds[k + 1]);
  const q0 = v.orientation; let best = null;
  const set = (ax, ay) => { v.orientation = q0; v.turn(ax * Math.PI / 180, [1, 0, 0]); v.turn(ay * Math.PI / 180, [0, 1, 0]); };
  if (replay) best = {ax: replay[0], ay: replay[1], roll: replay[2]};
  else if (orient !== 'none') {
    const C = []; let kmax = 0, smax = 0;
    for (let ax = 0; ax < 360; ax += 10) for (let ay = 0; ay < 360; ay += 10) {
      set(ax, ay); const S = scr(atoms), spread = area(hull(S));
      let close = 0; for (let p = 0; p < S.length; p++) for (let q = p + 1; q < S.length; q++) {
        const d = Math.hypot(S[p].x - S[q].x, S[p].y - S[q].y); if (d < 14 && !bonded.has(atoms[p] + ',' + atoms[q]) && !bonded.has(atoms[q] + ',' + atoms[p])) close++; }
      let key = ring.length >= 3 ? area(hull(scr(ring))) : 0;
      if (orient === 'strands') {             // both strands in the screen plane: strand length x their separation
        const h = L.length / 2, s1 = L.slice(0, h).map(q => own(q)[1]), s2 = L.slice(h).map(q => own(q)[1]);
        const A = scr(s1), B = scr(s2), ca = cen(A), cb = cen(B);
        key = Math.hypot(A[A.length - 1].x - A[0].x, A[A.length - 1].y - A[0].y) * Math.hypot(ca.x - cb.x, ca.y - cb.y);
      }
      if (orient === 'helix') {               // a helix (or any stretch) lying in the screen plane: its end-to-end length
        const A = scr(L.map(q => own(q)[1])), m = Math.max(1, Math.floor(A.length / 4)), c1 = cen(A.slice(0, m)), c2 = cen(A.slice(-m));
        key = Math.hypot(c2.x - c1.x, c2.y - c1.y);
      }
      kmax = Math.max(kmax, key); smax = Math.max(smax, spread); C.push({ax, ay, spread, key, close});
    }
    const cmax = Math.max(1, ...C.map(c => c.close));
    for (const c of C) {
      c.ratio = kmax ? c.key / kmax : 0;
      c.score = c.spread / smax - 0.6 * c.close / cmax - (orient === 'ring' ? 4 * Math.abs(c.ratio - Math.cos(tilt * Math.PI / 180)) : 0)
              + (orient === 'strands' ? 2 * c.ratio : 0) + (orient === 'helix' ? 6 * c.ratio : 0);
      if (!best || c.score > best.score) best = c;
    }
    set(best.ax, best.ay);
    const ca = own(r)[1], up = orient === 'ring' && ring.length ? cen(scr(ring)) : m.screenOf(own(r)[4] !== undefined ? own(r)[4] : own(r)[1]);
    const c0 = m.screenOf(ca); best.roll = Math.atan2(up.x - c0.x, -(up.y - c0.y));
    if (orient === 'helix') { const A = scr(L.map(q => own(q)[1])), m = Math.max(1, Math.floor(A.length / 4)), c1 = cen(A.slice(0, m)), c2 = cen(A.slice(-m));
      best.roll = -Math.atan2(c2.y - c1.y, c2.x - c1.x); }
    if (orient === 'strands') { const s1 = L.slice(0, L.length / 2).map(q => own(q)[1]), A = scr(s1);    // strands horizontal
      best.roll = Math.atan2(A[A.length - 1].y - A[0].y, A[A.length - 1].x - A[0].x) * -1; }
  }
  if (best) { set(best.ax, best.ay); v.turn(best.roll, [0, 0, 1]); }
  if (post) [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((axis, k) => { if (post[k]) v.turn(post[k] * Math.PI / 180, axis); });
  // dust inside the zone: the density as the zone shows it (zero + (v - zero) x weight, modelview.js densZ) split into
  // 6-connected pieces above the level; pieces below dust x the largest are set to the map's zero in the page's copy
  let dustInfo = null;
  if (dust > 0) {
    const G = window.CelerisModelGeom, st = v.state, hd = v.head, d = st.data, [nz, ny, nx] = hd.shape;
    const mask = new Uint8Array(T.n_atoms); for (let i = 0; i < T.n_atoms; i++) if (L.includes(T.res[i])) mask[i] = 1;
    const zw = G.zoneWeights(T, mask, zone, hd, hd.apix_file || T.apix);
    const zero = Math.round(255 * (0 - hd.min) / (hd.max - hd.min)), thr = st.iso * 255;
    const [Z0, Y0, X0] = zw.start, [SZ, SY, SX] = zw.size, n = SZ * SY * SX;
    const val = j => { const z = (j / (SY * SX)) | 0, y = ((j / SX) | 0) % SY, x = j % SX;
      const raw = d[((z + Z0) * ny + (y + Y0)) * nx + (x + X0)]; return raw > zero ? zero + (raw - zero) * zw.w[j] / 255 : raw; };
    const lab = new Int32Array(n), sizes = [0], stack = new Int32Array(n);
    for (let i0 = 0; i0 < n; i0++) {
      if (lab[i0] || val(i0) <= thr) continue;
      const id = sizes.length; let top = 0, cnt = 0; stack[top++] = i0; lab[i0] = id;
      while (top) { const i = stack[--top]; cnt++;
        const z = (i / (SY * SX)) | 0, y = ((i / SX) | 0) % SY, x = i % SX;
        for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
          const xx = x + dx, yy = y + dy, zz = z + dz; if (xx < 0 || xx >= SX || yy < 0 || yy >= SY || zz < 0 || zz >= SZ) continue;
          const j = (zz * SY + yy) * SX + xx; if (!lab[j] && val(j) > thr) { lab[j] = id; stack[top++] = j; } } }
      sizes.push(cnt);
    }
    const {sh: gsh, cz: gcz} = G.gridOf(hd), gap = hd.apix_file || T.apix || 1;
    const voxA3 = [0, 1, 2].map(k => gcz[k] / gsh[k] * gap).reduce((a_, b_) => a_ * b_, 1);   // one shown voxel, A^3
    const big = Math.max(...sizes), lim = dustA3 > 0 ? dustA3 / voxA3 : dust * big; let rm = 0, pieces = 0;
    for (let j = 0; j < n; j++) if (lab[j] && sizes[lab[j]] < lim) { const z = (j / (SY * SX)) | 0, y = ((j / SX) | 0) % SY, x = j % SX;
      d[((z + Z0) * ny + (y + Y0)) * nx + (x + X0)] = zero; rm++; }
    for (let k = 1; k < sizes.length; k++) if (sizes[k] < lim) pieces++;
    // the shown surface is the product of two interpolated textures (density x zone weight), so a voxel next to a kept
    // piece's edge can still make a detached speck between samples: inside the zone's box every density voxel above
    // the map's zero that is not within one voxel of a kept piece is set to zero as well (same rule in every panel)
    let shell = 0;
    for (let j = 0; j < n; j++) {
      if (lab[j] && sizes[lab[j]] >= lim) continue;
      const z = (j / (SY * SX)) | 0, y = ((j / SX) | 0) % SY, x = j % SX, gi = ((z + Z0) * ny + (y + Y0)) * nx + (x + X0);
      if (d[gi] <= zero) continue;
      let near = false;
      for (let dz = -1; dz <= 1 && !near; dz++) for (let dy = -1; dy <= 1 && !near; dy++) for (let dx = -1; dx <= 1 && !near; dx++) {
        const xx = x + dx, yy = y + dy, zz = z + dz; if (xx < 0 || xx >= SX || yy < 0 || yy >= SY || zz < 0 || zz >= SZ) continue;
        const k = (zz * SY + yy) * SX + xx; if (lab[k] && sizes[lab[k]] >= lim) near = true; }
      if (!near) { d[gi] = zero; shell++; }
    }
    const gl = v.gl; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl.RED, gl.UNSIGNED_BYTE, d);
    st.oIso = -1; v.setLevel(hd.min + st.iso * (hd.max - hd.min));
    dustInfo = {voxel_a3: +voxA3.toFixed(3), limit_voxels: +lim.toFixed(1), pieces: sizes.length - 1, removed_pieces: pieces, removed_voxels: rm, cleared_outside: shell, largest: big, sizes: sizes.slice(1).sort((a, b) => b - a).slice(0, 8)};
  }
  v.redraw(); await new Promise(res => setTimeout(res, 1200));
  return {L, r, keys: L.map(q => keys[q]), replay: best ? [best.ax, best.ay, best.roll] : null,
          ratio: best && best.ratio !== undefined ? +best.ratio.toFixed(3) : null, close: best ? best.close : null, dust: dustInfo};
}"""

spec = render.spec_of(a.spec)
root = render._root(a.project)
url = render._page_url(render.serve(root), root, bare=True)
from playwright.sync_api import sync_playwright
replay = [float(x) for x in a.replay.split(",")] if a.replay else None
elem = dict(kv.split("=") for kv in a.elem.split(","))
for attempt in range(a.retries):
    with sync_playwright() as p:
        b = p.chromium.launch(args=FLAGS)
        pg = b.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
        pg.set_default_timeout(1800 * 1000)
        pg.add_init_script(f"({HOOK})({json.dumps([elem])})")
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(url)
        info = pg.evaluate("async s => await window.celerisView.apply(s)", spec)
        post = [float(x) for x in a.post.split(",")] if a.post else None
        site = pg.evaluate(SITE, [a.res.split(","), a.focus, a.span, a.zone, a.orient, a.tilt, replay, a.locate, LOCATE, post, a.dust, a.dust_a3])
        info["site"] = site
        if a.carbons and not a.locate:      # (tmv_site.py's carbon colours per residue range)
            rngs = [(int(k), v) for k, v in (x.split(":") for x in a.carbons.split(","))]
            pg.evaluate("""rngs => { const m = window.celerisView.model, n = m.residues, c = new Uint8Array(3 * n);
                for (let i = 0; i < n; i++) { const h = (rngs.find(r => i < r[0]) || rngs[rngs.length - 1])[1];
                  c.set([1, 3, 5].map(j => parseInt(h.slice(j, j + 2), 16)), 3 * i); } m.customColors(c); }""", rngs)
            time.sleep(0.5)
        bg = spec.get("background") or "shown"
        if a.locate or not a.rt:
            time.sleep(1.5)
            data = pg.evaluate("([sc, bg]) => window.celerisView.snapshot({scale: sc, background: bg})", [a.scale, bg])
            rt = {}
        else:
            g = dict(MATTE); g.update(json.loads(a.graphics) if a.graphics else {})
            pg.evaluate("g => window.celerisView.viewer.setGraphics(g)", g); time.sleep(0.5)
            pg.evaluate("([n, x]) => window.celerisView.viewer.setGraphics(Object.assign({raytrace: 'progressive', rtQuality: 'poster', rtSamples: n}, x))",
                        [a.rt, json.loads(a.rt_graphics) if a.rt_graphics else {}])
            for _ in range(1200):
                st = pg.evaluate("() => window.celerisView.viewer.raytrace")
                if not st.get("preparing"):
                    break
                time.sleep(0.5)
            data = pg.evaluate("async ([n, bg, sc]) => await window.celerisView.viewer.snapshotAsync({background: bg, scale: sc, samples: n})",
                               [a.rt, bg, a.scale])
            rt = pg.evaluate("() => window.celerisView.viewer.raytrace")
            rt["export"] = rt.get("lastExport") or {}
        info["raytrace"] = rt
        info["smooth_a"] = pg.evaluate("() => { const h = window.celerisView.viewer.head; return h ? [h.smooth_a, h.smooth, h.name] : null; }")
        info["page_errors"] = errs[:10]
        b.close()
    if not rt.get("reason"):
        break
    time.sleep(5)
with open(a.out, "wb") as fh:
    fh.write(base64.b64decode(data.split(",", 1)[1]))
info.pop("head", None)
print(json.dumps({k: info.get(k) for k in ("site", "raytrace", "level", "smooth_a", "warnings", "page_errors")}, default=str))
render.close()
if rt.get("reason"):
    sys.exit(3)
if a.rt and not a.locate:     # traced: every sample exported, no fallback to the regular renderer
    n = (rt.get("export") or {}).get("samples") or 0
    print(f"{'TRACED' if n >= a.rt else 'NOT TRACED'}: {n} of {a.rt} samples, denoised {(rt.get('export') or {}).get('denoised')}", file=sys.stderr)
    if n < a.rt:
        sys.exit(3)
