# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Several pictures of the dashboard's model page viewer (modelview.js on volume.js) in one page session: for each pose
(residue in focus, turns about the view's axes, distance), the 3D view's canvas alone (with its label layer), the page's
buttons over it hidden. Reads a JSON list of poses:
    [{"name": "w696_a", "residue": "A 696", "turn": [0, 60, 0], "dist": 0.1, "sigma": "8", "radius": 9,
      "density": "mesh", "model": "ribbon", "color": "q", "rt": 0}]
Runs on a dashboard of a scratch copy of the project (never the original).
    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python model_sheet.py URL POSES.json OUTDIR [--theme light]"""
import argparse, json, os, time
from playwright.sync_api import sync_playwright
FLAGS = ["--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"]
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("poses"); ap.add_argument("outdir")
ap.add_argument("--width", type=int, default=1800); ap.add_argument("--height", type=int, default=1100)
ap.add_argument("--scale", type=float, default=2); ap.add_argument("--theme", default="")
ap.add_argument("--maximize", action="store_true")
a = ap.parse_args()
poses = json.load(open(a.poses))
os.makedirs(a.outdir, exist_ok=True)
HIDE = """() => { const c = viewer.gl.canvas, host = c.parentElement;
  for (const el of host.querySelectorAll('*')) if (el.tagName !== 'CANVAS' && !el.querySelector('canvas')) el.style.visibility = 'hidden';
  const r = c.getBoundingClientRect(); return {x: r.x, y: r.y, width: r.width, height: r.height}; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale,
                        color_scheme=a.theme or "no-preference")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url)
    time.sleep(6)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count():
        ack.first.click(); time.sleep(1)
    pg.wait_for_selector("#mgoto", timeout=60000)
    time.sleep(4)
    if a.maximize:
        pg.get_by_text("Maximize").first.click(); time.sleep(2)
    for P in poses:
        if P.get("model"):
            pg.locator(f'[data-mo="{P["model"]}"]').first.click(); time.sleep(0.3)
        if P.get("density"):
            pg.locator(f'[data-ms="{P["density"]}"]').first.click(); time.sleep(0.3)
        if P.get("radius") is not None:
            pg.fill("#mmrad", str(P["radius"])); pg.press("#mmrad", "Enter"); time.sleep(0.3)
        if P.get("color"):
            pg.evaluate("v => { const s = document.querySelector('#mocol'); s.value = v; s.dispatchEvent(new Event('change', {bubbles: true})); }", P["color"])
        if P.get("sigma"):
            pg.locator("button", has_text=f"{P['sigma']}σ").last.click(); time.sleep(0.5)
        if P.get("level") is not None:
            pg.evaluate("l => viewer.setLevel(l)", P["level"])
        if P.get("residue"):
            pg.fill("#mgoto", P["residue"]); pg.press("#mgoto", "Enter"); time.sleep(2.5)
        if P.get("quat"):
            pg.evaluate("q => { viewer.orientation = q; }", P["quat"])
        for k, ang in enumerate(P.get("turn", [0, 0, 0])):
            if ang:
                pg.evaluate("([a, k]) => viewer.turn(a * Math.PI / 180, [[1,0,0],[0,1,0],[0,0,1]][k])", [ang, k])
        if P.get("dist"):
            pg.evaluate("d => viewer.setDist(d)", P["dist"])
        for js in P.get("js", []):
            pg.evaluate(js)
        if P.get("graphics"):
            pg.evaluate("g => viewer.setGraphics(g)", P["graphics"])
        pg.evaluate("() => viewer.redraw()")
        time.sleep(P.get("wait", 2.5))
        clip = pg.evaluate(HIDE)
        pg.mouse.move(2, 2)
        out = os.path.join(a.outdir, P["name"] + ".png")
        if P.get("rt"):
            pg.evaluate("n => viewer.setGraphics({raytrace: 'progressive', rtSamples: n})", P["rt"])
            t0 = time.time()
            while time.time() - t0 < P.get("rt_timeout", 900):
                st = pg.evaluate("() => viewer.raytrace")
                if st["samples"] >= P["rt"] and not st["preparing"]:
                    break
                if st["reason"] and not st["preparing"] and not st["active"]:
                    print("rt not active:", st); break
                time.sleep(1)
            print(P["name"], "raytrace", pg.evaluate("() => viewer.raytrace"), round(time.time() - t0, 1), "s")
        pg.screenshot(path=out, clip=clip)
        cam = pg.evaluate("() => viewer.camera ? (typeof viewer.camera === 'function' ? null : null) : null")
        print(P["name"], "->", out, json.dumps(pg.evaluate("() => ({q: viewer.orientation, dist: viewer.state.dist, ctr: viewer.state.ctr, level: viewer.state.iso})")))
        if P.get("rt"):
            pg.evaluate("() => viewer.setGraphics({raytrace: 'off'})")
        pg.evaluate("""() => { const c = viewer.gl.canvas; for (const el of c.parentElement.querySelectorAll('*')) el.style.visibility = ''; }""")
    print("errors:", errs[:10])
    b.close()
