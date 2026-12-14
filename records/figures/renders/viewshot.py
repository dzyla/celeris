# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Render a Celeris view spec through the dashboard's standalone 3D view (web/view.html) in headless Chromium on the GPU,
optionally path traced (volume.js progressive ray tracer; with a model, modelview.js's sceneTracer = map + model as one
scene). Read-only on the project: the page is served by celeris.render's temporary view-only server.

    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python viewshot.py PROJECT SPEC.json OUT.png \
        [--width 1600 --height 1200 --scale 2] [--rt SAMPLES] [--graphics JSON] [--rt-timeout 900] [--angle gl-egl]
        [--ramp '#3ccfe0,#f2b33d,#ee6267'] [--hide-dust 0.002] [--rt-quality preview|figure|poster] [--rt-look classic]
        [--chain-colors '#rrggbb,...'] [--elem C=#f2b33d,...]

(GALLIUM_DRIVER=d3d12: WSL's Mesa reaches the NVIDIA GPU only through its D3D12 driver; without it Chromium falls back to
llvmpipe; on a Linux workstation with a driver, `--angle gl-egl`.) `--ramp` replaces the local-resolution colours
(the shader's rdylbu ramp, finest first) in this page only, through a WebGL shaderSource hook: no code default changes.
Prints the page's report (renderer, level, warnings, ray-trace state) as JSON."""
import argparse, base64, json, os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
from celeris import render

RAMP_JS = r"""(stops) => {           // stops: [[r, g, b] 0..1, ...], finest first -> the body of the shader's rdylbu(t)
  const n = stops.length - 1, f = x => x.toFixed(4), v = c => `vec3(${f(c[0])}, ${f(c[1])}, ${f(c[2])})`;
  let body = `vec3 rdylbu(float t) { float x = clamp(t, 0.0, 1.0) * ${n}.0;\n`;
  for (let i = 0; i < n; i++) body += `    if (x <= ${i + 1}.0) return mix(${v(stops[i])}, ${v(stops[i + 1])}, x - ${i}.0);\n`;
  body += `    return ${v(stops[n])};\n  }`;
  const re = /vec3 rdylbu\(float t\) \{[\s\S]*?return mix\(c5, c6, x - 5\.0\);\s*\}/;
  const orig = WebGL2RenderingContext.prototype.shaderSource;
  WebGL2RenderingContext.prototype.shaderSource = function (sh, src) { return orig.call(this, sh, src.replace(re, body)); };
}"""

# the chain colours (modelgeom.js CHAIN, chains in order of appearance) and element colours (ELEM) replaced in this page
# only, as the module loads (as bgal2_shot.py)
GEOM_HOOK = r"""([cols, elem]) => { let g; Object.defineProperty(window, 'CelerisModelGeom', {configurable: true,
  get() { return g; }, set(v) { if (v && v.CHAIN && cols.length) v.CHAIN.splice(0, cols.length, ...cols);
                                if (v && v.ELEM) Object.assign(v.ELEM, elem); g = v; }}); }"""

# pieces of the surface at the shown level smaller than frac x the largest (6-connected voxels above the level) are
# removed from this page's copy of the map (the server hides dust only at the map's clean level)
DUST_JS = r"""(frac) => {
  const v = window.celerisView.viewer, st = v.state, gl = v.gl, d = st.data, [nz, ny, nx] = st.head.shape;
  const n = d.length, thr = st.iso * 255, lab = new Int32Array(n), sizes = [0], stack = new Int32Array(n);
  const NB = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  let nl = 0;
  for (let i0 = 0; i0 < n; i0++) {
    if (lab[i0] || d[i0] <= thr) continue;
    nl++; let top = 0, cnt = 0; stack[top++] = i0; lab[i0] = nl;
    while (top) {
      const i = stack[--top]; cnt++;
      const x = i % nx, y = ((i / nx) | 0) % ny, z = (i / (nx * ny)) | 0;
      for (const [dx, dy, dz] of NB) {
        const xx = x + dx, yy = y + dy, zz = z + dz;
        if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || zz < 0 || zz >= nz) continue;
        const j = (zz * ny + yy) * nx + xx; if (!lab[j] && d[j] > thr) { lab[j] = nl; stack[top++] = j; }
      }
    }
    sizes.push(cnt);
  }
  const big = Math.max(...sizes), lim = frac * big; let removed = 0, pieces = 0;
  for (let i = 0; i < n; i++) if (lab[i] && sizes[lab[i]] < lim) { d[i] = 0; removed++; }
  for (let k = 1; k <= nl; k++) if (sizes[k] < lim) pieces++;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, st.texV);
  gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl.RED, gl.UNSIGNED_BYTE, d);
  st.oIso = -1; v.setLevel(st.head.min + st.iso * (st.head.max - st.head.min));      // remakes the occupancy
  return {pieces: nl, removed_pieces: pieces, removed_voxels: removed, largest: big};
}"""

ap = argparse.ArgumentParser()
ap.add_argument("project"); ap.add_argument("spec"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=1600); ap.add_argument("--height", type=int, default=1200)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--rt", type=int, default=0, help="path-traced samples (0: the regular renderer; with --rt-quality: its count)")
ap.add_argument("--rt-quality", default="", choices=["", "preview", "figure", "poster"],
                help="the tracer's quality preset (volume.js RT_QUALITY: samples, bounces, denoiser)")
ap.add_argument("--rt-look", default="", choices=["", "classic"], help="classic: the tracer as it was before 2026-11-17")
ap.add_argument("--graphics", default="", help="extra viewer.setGraphics patch (JSON)")
ap.add_argument("--model-set", default="", help="extra model view set() patch (JSON)")
ap.add_argument("--rt-timeout", type=float, default=1200)
ap.add_argument("--turns", default="", help="JSON list of [x, y, z] turns (deg): one picture each, OUT_<i>.png (contact sheets)")
ap.add_argument("--angle", default="gl", help="ANGLE backend: gl (WSL, with GALLIUM_DRIVER=d3d12) or gl-egl (Linux)")
ap.add_argument("--ramp", default="", help="local-resolution colours, finest first: '#rrggbb,#rrggbb,...'")
ap.add_argument("--hide-dust", type=float, default=0, help="remove pieces below this fraction of the largest at the shown level")
ap.add_argument("--chain-colors", default="", help="#rrggbb,...: model chains in order of appearance (map_by_model too)")
ap.add_argument("--elem", default="", help="element colours of sticks: C=#rrggbb,N=#rrggbb,...")
ap.add_argument("--js", default="", help="JS run after the spec is applied: an async arrow (cv) => ... on window.celerisView")
a = ap.parse_args()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]

spec = render.spec_of(a.spec)
root = render._root(a.project)
url = render._page_url(render.serve(root), root)
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    pg = b.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
    pg.set_default_timeout(a.rt_timeout * 1000)
    if a.ramp:
        stops = [[int(c.strip().lstrip("#")[k:k + 2], 16) / 255 for k in (0, 2, 4)] for c in a.ramp.split(",")]
        pg.add_init_script(f"({RAMP_JS})({json.dumps(stops)})")
    if a.chain_colors or a.elem:
        elem = dict(kv.split("=") for kv in a.elem.split(",")) if a.elem else {}
        pg.add_init_script(f"({GEOM_HOOK})({json.dumps([a.chain_colors.split(',') if a.chain_colors else [], elem])})")
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append("console " + m.type + ": " + m.text) if m.type in ("error", "warning") else None)
    pg.goto(url)
    info = pg.evaluate("async s => await window.celerisView.apply(s)", spec)
    info["gl"] = pg.evaluate("""() => { const g = window.celerisView.viewer.gl; const e = g.getExtension('WEBGL_debug_renderer_info');
        return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); }""")
    if a.model_set:
        pg.evaluate("p => window.celerisView.model.set(p)", json.loads(a.model_set))
    if a.js:
        info["js"] = pg.evaluate("async src => { const f = eval(src); const r = await f(window.celerisView); await new Promise(res => setTimeout(res, 300)); return r === undefined ? null : r; }", a.js)
    if a.hide_dust:
        info["dust"] = pg.evaluate(f"({DUST_JS})({a.hide_dust})")
        time.sleep(0.5)
    if a.graphics:
        pg.evaluate("g => window.celerisView.viewer.setGraphics(g)", json.loads(a.graphics))
    t0 = time.perf_counter()
    if a.rt_quality and not a.rt:
        a.rt = {"preview": 32, "figure": 128, "poster": 1024}[a.rt_quality]
    if a.rt:
        rtg = {"raytrace": "progressive", "rtSamples": a.rt}
        if a.rt_quality:
            rtg["rtQuality"] = a.rt_quality
        if a.rt_look:
            rtg.update(pg.evaluate("k => window.CelerisVolume.RT_LOOKS[k]", a.rt_look))
        pg.evaluate("g => window.celerisView.viewer.setGraphics(g)", rtg)
        # wait until the tracer is ready (it compiles / builds the BVH), then export a fixed number of samples
        for _ in range(600):
            st = pg.evaluate("() => window.celerisView.viewer.raytrace")
            if not st.get("preparing"):
                break
            time.sleep(0.5)
        info["raytrace_before"] = st
        bg = spec.get("background") or "shown"
        # (celerisView.snapshotAsync: says why when the view cannot be traced - a residue in focus could not before
        # 2026-11-17, and the export then silently came from the regular renderer)
        rt = pg.evaluate("""async ([n, bg, sc]) => await window.celerisView.snapshotAsync({background: bg, scale: sc, samples: n})""",
                         [a.rt, bg, a.scale])
        data = rt.pop("url")
        info["raytrace_after"] = rt
    elif a.turns:
        q0 = pg.evaluate("() => window.celerisView.viewer.orientation")
        for i, t in enumerate(json.loads(a.turns)):
            pg.evaluate("([q, t]) => { const v = window.celerisView.viewer; v.orientation = q; [[1,0,0],[0,1,0],[0,0,1]].forEach((ax, k) => { if (t[k]) v.turn(t[k] * Math.PI / 180, ax); }); v.redraw(); }", [q0, t])
            time.sleep(0.6)
            d = pg.evaluate("([sc, bg]) => window.celerisView.snapshot({scale: sc, background: bg})", [a.scale, spec.get("background") or "shown"])
            with open(a.out.replace(".png", f"_{i}.png"), "wb") as fh:
                fh.write(base64.b64decode(d.split(",", 1)[1]))
        data = d
    else:
        data = pg.evaluate("([sc, bg]) => window.celerisView.snapshot({scale: sc, background: bg})", [a.scale, spec.get("background") or "shown"])
    info["draw_s"] = round(time.perf_counter() - t0, 1)
    info["camera"] = pg.evaluate("() => window.celerisView.camera()")
    info["smooth_a"] = pg.evaluate("() => { const h = window.celerisView.viewer.head; return h ? [h.smooth_a, h.smooth, h.name] : null; }")
    info["page_errors"] = errs[:20]
    b.close()
with open(a.out, "wb") as fh:
    fh.write(base64.b64decode(data.split(",", 1)[1]))
info.pop("head", None)
print(json.dumps(info, indent=1)[:4000])
render.close()
if a.rt:      # the export must be traced: all samples, no fallback to the regular renderer
    r = info.get("raytrace_after") or {}
    if r.get("reason") or (r.get("samples") or 0) < a.rt:
        print(f"NOT TRACED: samples {r.get('samples')} of {a.rt}, reason {r.get('reason')!r}", file=sys.stderr)
        sys.exit(3)
    print(f"TRACED: {r.get('samples')} samples, denoised {r.get('denoised')}, {r.get('ms')} ms", file=sys.stderr)
