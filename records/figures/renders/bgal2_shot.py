# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Path-traced view of a Celeris project's map / model for the preprint (beta-gal figures, NOTES_bgal2.md): the dashboard's
standalone 3D view (web/view.html) in headless Chromium, the viewer's progressive path tracer (volume.js; with a model,
modelview.js's sceneTracer: map + model as one scene), a matte material and Celeris colours set for this page only
(spec, viewer.setGraphics and model calls; no code default changes). Read-only on the project: the page is served by
celeris.render's temporary view-only server.

    python bgal2_shot.py PROJECT SPEC.json OUT.png [--rt 512] [--width 1600 --height 1200 --scale 2]
        [--graphics JSON] [--chain-colors '#2fb8a8,#a2c548,...'] [--elem C=#f2b33d,N=#4d8ff0,...] [--js "async cv => ..."] [--angle gl-egl]
        [--ramp '#0b6f7a,#3ccfe0,#f2b33d,#ee6267']   (the tracer renders at most 4 Mpx: the canvas size sets the output)

--angle: ANGLE backend, gl-egl on a Linux workstation with a driver, gl on WSL (with GALLIUM_DRIVER=d3d12
MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA). --chain-colors: one colour per chain, in order of appearance
(modelgeom.js CHAIN replaced in the page as it loads; with map_by_model the map takes them too). --rt 0: the regular renderer. Prints the page's report as JSON."""
import argparse, base64, json, os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
from celeris import render

MATTE = {"rtRoughness": 1.0, "rtReflectivity": 0.0, "specular": 0, "rtLightSize": 0.35, "rtEnvironment": 1.15,
         "rtBounces": 2}

ap = argparse.ArgumentParser()
ap.add_argument("project"); ap.add_argument("spec"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=1600); ap.add_argument("--height", type=int, default=1200)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--rt", type=int, default=512, help="path-traced samples (0: the regular renderer)")
ap.add_argument("--graphics", default="", help="viewer.setGraphics patch over the matte one (JSON)")
ap.add_argument("--chain-colors", default="", help="#rrggbb,#rrggbb,...: the chains in order of appearance")
ap.add_argument("--elem", default="", help="element colours of sticks: C=#rrggbb,N=#rrggbb,...")
ap.add_argument("--model-set", default="", help="model view set() patch (JSON)")
ap.add_argument("--js", action="append", default=[], help="async (cv) => ... on window.celerisView, after the spec")
ap.add_argument("--angle", default="gl-egl")
ap.add_argument("--ramp", default="", help="local-resolution colours, finest first: '#rrggbb,#rrggbb,...'")
ap.add_argument("--rt-timeout", type=float, default=1800)
a = ap.parse_args()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]

# the chain colours (modelgeom.js CHAIN, chains in order of appearance) replaced in this page only, as the module loads
# and the element colours (modelgeom.js ELEM; --elem C=#f2b33d,...)
GEOM_HOOK = r"""([cols, elem]) => { let g; Object.defineProperty(window, 'CelerisModelGeom', {configurable: true,
  get() { return g; }, set(v) { if (v && v.CHAIN && cols.length) v.CHAIN.splice(0, cols.length, ...cols);
                                if (v && v.ELEM) Object.assign(v.ELEM, elem); g = v; }}); }"""

# the local-resolution colours (volume.js shader rdylbu(t), finest first) replaced in this page only, as the shader is
# compiled (the same hook as viewshot.py --ramp)
RAMP_HOOK = r"""(stops) => {
  const n = stops.length - 1, f = x => x.toFixed(4), v = c => `vec3(${f(c[0])}, ${f(c[1])}, ${f(c[2])})`;
  let body = `vec3 rdylbu(float t) { float x = clamp(t, 0.0, 1.0) * ${n}.0;\n`;
  for (let i = 0; i < n; i++) body += `    if (x <= ${i + 1}.0) return mix(${v(stops[i])}, ${v(stops[i + 1])}, x - ${i}.0);\n`;
  body += `    return ${v(stops[n])};\n  }`;
  const re = /vec3 rdylbu\(float t\) \{[\s\S]*?return mix\(c5, c6, x - 5\.0\);\s*\}/;
  const orig = WebGL2RenderingContext.prototype.shaderSource;
  WebGL2RenderingContext.prototype.shaderSource = function (sh, src) { return orig.call(this, sh, src.replace(re, body)); };
}"""

spec = render.spec_of(a.spec)
root = render._root(a.project)
url = render._page_url(render.serve(root), root, bare=True)
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    pg = b.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
    pg.set_default_timeout(a.rt_timeout * 1000)
    if a.chain_colors or a.elem:
        elem = dict(kv.split("=") for kv in a.elem.split(",")) if a.elem else {}
        cols = a.chain_colors.split(",") if a.chain_colors else []
        pg.add_init_script(f"({GEOM_HOOK})({json.dumps([cols, elem])})")
    if a.ramp:
        stops = [[int(c.strip().lstrip("#")[k:k + 2], 16) / 255 for k in (0, 2, 4)] for c in a.ramp.split(",")]
        pg.add_init_script(f"({RAMP_HOOK})({json.dumps(stops)})")
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append("console " + m.type + ": " + m.text) if m.type in ("error", "warning") else None)
    pg.goto(url)
    info = pg.evaluate("async s => await window.celerisView.apply(s)", spec)
    info["gl"] = pg.evaluate("""() => { const g = window.celerisView.viewer.gl; const e = g.getExtension('WEBGL_debug_renderer_info');
        return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); }""")
    if a.model_set:
        pg.evaluate("p => window.celerisView.model.set(p)", json.loads(a.model_set))
    for js in a.js:
        r = pg.evaluate("async src => { const f = eval(src); const r = await f(window.celerisView); await new Promise(res => setTimeout(res, 300)); return r === undefined ? null : r; }", js)
        info.setdefault("js", []).append(r)
    g = dict(MATTE); g.update(json.loads(a.graphics) if a.graphics else {})
    pg.evaluate("g => window.celerisView.viewer.setGraphics(g)", g)
    time.sleep(1.0)
    t0 = time.perf_counter()
    bg = spec.get("background") or "shown"
    if a.rt:
        pg.evaluate("n => window.celerisView.viewer.setGraphics({raytrace: 'progressive', rtSamples: n})", min(a.rt, 512))
        for _ in range(1200):
            st = pg.evaluate("() => window.celerisView.viewer.raytrace")
            if not st.get("preparing"):
                break
            time.sleep(0.5)
        info["raytrace_before"] = st
        data = pg.evaluate("async ([n, bg, sc]) => await window.celerisView.viewer.snapshotAsync({background: bg, scale: sc, samples: n})",
                           [a.rt, bg, a.scale])
        info["raytrace_after"] = pg.evaluate("() => window.celerisView.viewer.raytrace")
    else:
        time.sleep(2.0)
        data = pg.evaluate("([sc, bg]) => window.celerisView.snapshot({scale: sc, background: bg})", [a.scale, bg])
    info["draw_s"] = round(time.perf_counter() - t0, 1)
    info["camera"] = pg.evaluate("() => window.celerisView.camera()")
    info["page_errors"] = errs[:20]
    b.close()
with open(a.out, "wb") as fh:
    fh.write(base64.b64decode(data.split(",", 1)[1]))
info.pop("head", None)
print(json.dumps(info, indent=1, default=str)[:4000])
render.close()
if a.rt and (info.get("raytrace_after") or {}).get("reason"):
    sys.exit(3)      # the tracer fell back (e.g. its buffers not allocated on a busy GPU): the image is not traced
