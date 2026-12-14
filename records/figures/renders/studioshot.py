# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fig. 4 (viewer_light.png, 2026-11-17 re-capture): the Studio page (web/studio.html + studio.js) with a scene applied, in
its light page theme, the 3D view path traced in the page, captured as a screenshot. Served read-only by
celeris.render's view-only server (URL: its address); nothing is written to the project (the scene is applied through
window.celerisStudio.apply, not saved).
    python studioshot.py URL PROJECT_ROOT SCENE.json OUT.png [--rt 512] [--width 1500 --height 1000 --scale 2]
        [--turn '[x, y, z]'] [--angle gl-egl] [--tab Selection]
Prints the page's raytrace state; "TRACED" when the view reached all its samples with no fallback reason."""
import argparse, json, sys, time
from urllib.parse import quote
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("root"); ap.add_argument("scene"); ap.add_argument("out")
ap.add_argument("--rt", type=int, default=512); ap.add_argument("--width", type=int, default=1500)
ap.add_argument("--height", type=int, default=1000); ap.add_argument("--scale", type=float, default=2)
ap.add_argument("--turn", default=""); ap.add_argument("--angle", default="gl-egl")
ap.add_argument("--tab", default="", help="the side panel's tab to show (its button text)")
ap.add_argument("--js", action="append", default=[])
ap.add_argument("--dust-a3", type=float, default=0, help="hide zone pieces smaller than this volume (A^3), the rule of "
                                                           "bgal2_site.py --dust-a3 (with --dust-select / --dust-radius)")
ap.add_argument("--dust-select", default=""); ap.add_argument("--dust-radius", type=float, default=2.5)
a = ap.parse_args()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]
spec = json.load(open(a.scene))
# bgal2_site.py's dust rule on the Studio's map zone: the zoned density (zero + (v - zero) x zone weight, as modelview.js
# densZ) split into 6-connected pieces above the level on the viewer's grid; pieces under dustA3 and every density voxel
# of the zone's box not within one voxel of a kept piece are set to the map's zero in the page's copy (no pixel edits)
DUST = r"""([sel, radius, dustA3]) => {
  const sc = window.celerisStudio.scene, v = sc.viewer, T = sc.trace, G = window.CelerisModelGeom;
  const st = v.state, hd = v.head, d = st.data, [nz, ny, nx] = hd.shape, rsel = sc.select(sel);
  const mask = new Uint8Array(T.n_atoms); for (let i = 0; i < T.n_atoms; i++) if (rsel[T.res[i]]) mask[i] = 1;
  const zw = G.zoneWeights(T, mask, radius, hd, hd.apix_file || T.apix);
  const zero = Math.round(255 * (0 - hd.min) / (hd.max - hd.min)), thr = st.iso * 255;
  const [Z0, Y0, X0] = zw.start, [SZ, SY, SX] = zw.size, n = SZ * SY * SX;
  const gi = j => { const z = (j / (SY * SX)) | 0, y = ((j / SX) | 0) % SY, x = j % SX; return ((z + Z0) * ny + (y + Y0)) * nx + (x + X0); };
  const val = j => { const raw = d[gi(j)]; return raw > zero ? zero + (raw - zero) * zw.w[j] / 255 : raw; };
  const lab = new Int32Array(n), sizes = [0], stack = new Int32Array(n);
  for (let i0 = 0; i0 < n; i0++) {
    if (lab[i0] || val(i0) <= thr) continue;
    const id = sizes.length; let top = 0, cnt = 0; stack[top++] = i0; lab[i0] = id;
    while (top) { const i = stack[--top]; cnt++;
      const z = (i / (SY * SX)) | 0, y = ((i / SX) | 0) % SY, x = i % SX;
      for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
        const xx = x + dx, yy = y + dy, zz = z + dz; if (xx < 0 || xx >= SX || yy < 0 || yy >= SY || zz < 0 || zz >= SZ) continue;
        const k = (zz * SY + yy) * SX + xx; if (!lab[k] && val(k) > thr) { lab[k] = id; stack[top++] = k; } } }
    sizes.push(cnt);
  }
  const {sh, cz} = G.gridOf(hd), ap = hd.apix_file || T.apix || 1;
  const voxA3 = [0, 1, 2].map(k => cz[k] / sh[k] * ap).reduce((p, q) => p * q, 1), lim = dustA3 / voxA3;
  const keep = j => lab[j] && sizes[lab[j]] >= lim;
  let removed = 0;
  for (let j = 0; j < n; j++) {
    if (keep(j) || d[gi(j)] <= zero) continue;
    const z = (j / (SY * SX)) | 0, y = ((j / SX) | 0) % SY, x = j % SX; let near = false;
    if (!lab[j]) for (let dz = -1; dz <= 1 && !near; dz++) for (let dy = -1; dy <= 1 && !near; dy++) for (let dx = -1; dx <= 1 && !near; dx++) {
      const xx = x + dx, yy = y + dy, zz = z + dz; if (xx < 0 || xx >= SX || yy < 0 || yy >= SY || zz < 0 || zz >= SZ) continue;
      if (keep((zz * SY + yy) * SX + xx)) near = true; }
    if (!near) { d[gi(j)] = zero; removed++; }
  }
  const gl = v.gl; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
  gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl.RED, gl.UNSIGNED_BYTE, d);
  st.oIso = -1; v.setLevel(hd.min + st.iso * (hd.max - hd.min));
  return {voxel_a3: +voxA3.toFixed(3), limit_voxels: +lim.toFixed(1), pieces: sizes.length - 1,
          removed_pieces: sizes.slice(1).filter(c => c < lim).length, cleared_voxels: removed, sizes: sizes.slice(1).sort((p, q) => q - p).slice(0, 6)};
}"""
with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale, color_scheme="light")
    ctx.add_init_script("try { localStorage.setItem('celeris-studio-theme', 'light'); } catch (e) {}")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(f"{a.url.rstrip('/')}/studio?project={quote(a.root)}")
    pg.wait_for_function("() => window.celerisStudio", timeout=60000)
    time.sleep(2)
    pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
    for _ in range(240):
        if not pg.evaluate("() => window.celerisStudio.busy"):
            break
        time.sleep(0.5)
    time.sleep(2)
    if a.turn:
        pg.evaluate("t => { const v = window.celerisStudio.scene.viewer; [[1,0,0],[0,1,0],[0,0,1]].forEach((ax, k) => { if (t[k]) v.turn(t[k] * Math.PI / 180, ax); }); v.redraw(); }", json.loads(a.turn))
    if a.tab:
        pg.evaluate("t => { const b = [...document.querySelectorAll('button, [role=tab]')].find(x => x.textContent.trim() === t); if (b) b.click(); return !!b; }", a.tab)
    for js in a.js:
        r = pg.evaluate(js); time.sleep(1)
        if r is not None:
            print("js", json.dumps(r)[:1500])
    if a.dust_a3:
        print("dust", json.dumps(pg.evaluate(DUST, [a.dust_select, a.dust_radius, a.dust_a3])))
        time.sleep(1)
    pg.mouse.move(2, 2)
    st = {}
    if a.rt:
        pg.evaluate("n => window.celerisStudio.scene.viewer.setGraphics({raytrace: 'progressive', rtQuality: 'poster', rtSamples: n, rtRoughness: 1, rtReflectivity: 0, specular: 0})", a.rt)
        t0 = time.time()
        while time.time() - t0 < 900:
            st = pg.evaluate("() => window.celerisStudio.scene.viewer.raytrace")
            if st.get("samples", 0) >= a.rt and not st.get("preparing"):
                break
            time.sleep(1)
        st.pop("lastExport", None)
        print("rt", json.dumps(st), round(time.time() - t0, 1), "s")
        ok = st.get("samples", 0) >= a.rt and st.get("active") and not st.get("reason")
        print("TRACED" if ok else "NOT TRACED", st.get("samples"), "samples", file=sys.stderr)
    time.sleep(1)
    pg.screenshot(path=a.out)
    print("camera", json.dumps(pg.evaluate("() => window.celerisStudio.scene.camera()")))
    print("errors", errs[:10])
    b.close()
    if a.rt and not ok:
        sys.exit(3)
