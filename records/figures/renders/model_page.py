# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's model page (Fit model into map, modelreport.js + modelview.js) of a scratch copy of the project, posed
for the preprint: ribbon coloured by per-residue Q, one residue in focus (its zone in sticks inside the map's mesh (Coot look) at the
given level), the per-residue strip and the Numbers panel. Optionally path traced (Rendering > ray tracing).

    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python model_page.py URL OUT.png [--residue "A 696"]
        [--sigma 5] [--density mesh] [--model ribbon] [--color q] [--crop page|stage|canvas] [--rt N]"""
import argparse, json, time
from playwright.sync_api import sync_playwright
FLAGS = ["--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"]
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=1800); ap.add_argument("--height", type=int, default=1100)
ap.add_argument("--scale", type=float, default=2)
ap.add_argument("--residue", default="A 696"); ap.add_argument("--sigma", default="5")
ap.add_argument("--density", default="mesh"); ap.add_argument("--model", default="ribbon")
ap.add_argument("--color", default="q"); ap.add_argument("--radius", default="")
ap.add_argument("--crop", default="page"); ap.add_argument("--rt", type=int, default=0)
ap.add_argument("--js", action="append", default=[])
ap.add_argument("--theme", default="")
a = ap.parse_args()


def sleep(s):
    time.sleep(s)


with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale,
                        color_scheme=a.theme or "no-preference")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url)
    sleep(6)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count():
        ack.first.click(); sleep(1)
    pg.wait_for_selector("#mgoto", timeout=60000)
    sleep(4)
    if a.model:
        pg.locator(f'[data-mo="{a.model}"]').first.click(); sleep(0.5)
    if a.density:
        pg.locator(f'[data-ms="{a.density}"]').first.click(); sleep(0.5)
    if a.radius:
        pg.fill("#mmrad", a.radius); pg.press("#mmrad", "Enter"); sleep(0.5)
    if a.color:
        pg.evaluate("v => { const s = document.querySelector('#mocol'); s.value = v; s.dispatchEvent(new Event('change', {bubbles: true})); }", a.color)
        sleep(0.5)
    if a.sigma:      # "2" -> the page's sigma row (data-sg: k x the map's rmsd over the shown cube); else a button's text ("clean")
        sel = f'[data-sg="{a.sigma}"]' if a.sigma[0].isdigit() else None
        btn = pg.locator(sel) if sel else pg.locator("button", has_text=a.sigma)
        print("sigma buttons", btn.count())
        btn.last.click(); sleep(1)
    if a.residue:
        pg.fill("#mgoto", a.residue); pg.press("#mgoto", "Enter"); sleep(3)
    for js in a.js:
        r = pg.evaluate(js); sleep(1.5)
        if r is not None:
            print(json.dumps(r)[:2000])
    pg.mouse.move(5, a.height - 5)
    sleep(2)
    if a.rt:
        # Rendering menu: the viewer's progressive ray tracer (volume.js graphics.raytrace; with a model, sceneTracer)
        r = pg.evaluate("""async n => { const cvs = [...document.querySelectorAll('canvas')];
            const v = window.__celerisViewers ? window.__celerisViewers[0] : null; return {canvases: cvs.length, v: !!v}; }""", a.rt)
        print(r)
    sel = {"page": None, "stage": ".mrws, .jpage", "canvas": "canvas"}.get(a.crop, a.crop)
    if sel:
        pg.locator(sel).first.screenshot(path=a.out)
    else:
        pg.screenshot(path=a.out)
    print("errors:", errs[:10])
    b.close()
