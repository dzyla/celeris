# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's Fit model page of a project (view-only server; modelreport.js + modelview.js) in a light theme, posed
for the preprint (NOTES_bgal2.md, viewer_light.png). The dashboard has only its dark theme: the light one is the
dashboard's own CSS tokens (web/project.html :root) set to plotstyle.py's light theme in this page only (an injected
style sheet added as the page loads), the 3D view's background set to white through the viewer, the per-residue strip's
chain colours swapped for the map figure's in the traces given to Plotly, and the mesh colour chosen through the page's own
stored setting. Nothing is written to the project.

    python bgal2_page.py URL OUT.png [--job 017] [--residue "A 552"] [--sigma 2] [--density mesh] [--model ribbon]
        [--color q] [--numbers "Fit to the map"] [--width 1400 --height 1000 --scale 2] [--crop x,y,w,h (CSS px)] [--js "() => ..."] [--angle gl-egl]

URL: the address of a view-only dashboard of the project (celeris.render.serve(root)). Prints the page's boxes
(CSS px) of the parts named in BOXES, for choosing --crop."""
import argparse, json, time
from playwright.sync_api import sync_playwright

LIGHT_CSS = """:root {
  --plane: #f4f4f1; --surface: #ffffff; --well: #f0efec; --raise: #f7f7f4; --line: #dcdbd4; --axis: #c3c2b7;
  --ink: #0b0b0b; --ink2: #52514e; --ink3: #6c6b66;
  --data: #0e8b99; --data-dim: #dff4f7; --you: #b86e00; --you-dim: #fbf0dc;
  --good: #1f8a5a; --bad: #c93b3e; --bad-solid: #c53035; --serious: #c4622f;
  --k-mic: #12867a; --k-ptc: #5f8a0e; --k-d2: #2563d0; --k-d3: #6d4bd4; --k-map: #b83f8b; --k-x: #6b707c;
  color-scheme: light; }
button.go { color: #ffffff; } button.you { color: #ffffff; }
.v3frl { color: #52514e; text-shadow: none; } .v3frl .muted { color: #6c6b66; }
.v3smooth { background: rgba(255, 255, 255, .85); color: #52514e; border-color: #c3c2b7; } .v3smooth u { color: #0e8b99; }
"""
# the per-residue strip's chain colours (modelreport.js SER, plotstyle's dark series) -> the chain colours of the map
# figure (Celeris job-kind colours), in the traces Plotly is given on this page only
SER_MAP = {"#3987e5": "#2fb8a8", "#d95926": "#a2c548", "#199e70": "#4d8ff0", "#c98500": "#9d7ff2"}
INIT_JS = r"""([css, serMap, mesh]) => {
  try { const k = 'celeris-mr-mesh'; const o = JSON.parse(localStorage.getItem(k) || '{}'); localStorage.setItem(k, JSON.stringify(Object.assign(o, mesh))); } catch (e) {}
  if (css) document.addEventListener('DOMContentLoaded', () => { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); });
  const swap = c => typeof c === 'string' && serMap[c.toLowerCase()] ? serMap[c.toLowerCase()] : c;
  const fix = data => { for (const t of data || []) { if (t.line) t.line.color = swap(t.line.color); if (t.marker) t.marker.color = swap(t.marker.color); } return data; };
  let P; Object.defineProperty(window, 'Plotly', {configurable: true, get() { return P; }, set(v) {
    if (v && !v.__bgal2) { for (const f of ['newPlot', 'react']) { const o = v[f]; if (o) v[f] = (el, data, ...r) => o.call(v, el, fix(data), ...r); } v.__bgal2 = true; }
    P = v; }});
}"""
BOXES = ["#stage", ".mr-below", ".mr-strip", ".mr-qbar", ".jhead", ".mr-side", "#mrws", ".jpage"]

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--job", default="017"); ap.add_argument("--residue", default="A 552")
ap.add_argument("--sigma", default="2"); ap.add_argument("--density", default="mesh")
ap.add_argument("--model", default="ribbon"); ap.add_argument("--color", default="q")
ap.add_argument("--radius", default="")
ap.add_argument("--width", type=int, default=1400); ap.add_argument("--height", type=int, default=1000)
ap.add_argument("--scale", type=float, default=2); ap.add_argument("--crop", default="")
ap.add_argument("--js", action="append", default=[]); ap.add_argument("--angle", default="gl-egl")
ap.add_argument("--mesh-color", default="cyan", help="the page's mesh colour choice (MESH_COLS: coot, light, cyan, ...)")
ap.add_argument("--mesh-width", type=float, default=1.5)
ap.add_argument("--numbers", default="", help="the Numbers panel given the whole side column (the tabs under it hidden) and "
                                           "scrolled to this heading, e.g. 'Fit to the map'")
ap.add_argument("--dark", action="store_true", help="keep the dashboard's own dark theme")
a = ap.parse_args()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]

with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale,
                        color_scheme="dark" if a.dark else "light")
    mesh = {"c": a.mesh_color, "w": a.mesh_width}
    ctx.add_init_script(f"({INIT_JS})({json.dumps(['' if a.dark else LIGHT_CSS, SER_MAP, mesh])})")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url.rstrip("/") + "/project#" + a.job)
    time.sleep(6)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count() and ack.first.is_visible():
        ack.first.click(); time.sleep(1)
    pg.wait_for_selector("#mgoto", timeout=90000)
    time.sleep(4)
    if a.model:
        pg.locator(f'[data-mo="{a.model}"]').first.click(); time.sleep(0.5)
    if a.density:
        pg.locator(f'[data-ms="{a.density}"]').first.click(); time.sleep(0.5)
    if a.radius:
        pg.fill("#mmrad", a.radius); pg.press("#mmrad", "Enter"); time.sleep(0.5)
    if a.color:
        pg.evaluate("v => { const s = document.querySelector('#mocol'); if (s) { s.value = v; s.dispatchEvent(new Event('change', {bubbles: true})); } }", a.color)
        time.sleep(0.5)
    if a.sigma:
        btn = pg.locator(f'[data-sg="{a.sigma}"]')
        if btn.count():
            btn.last.click(); time.sleep(1)
    if a.residue:
        pg.fill("#mgoto", a.residue); pg.press("#mgoto", "Enter"); time.sleep(3)
    if not a.dark:      # the 3D view's own background: white (the viewer's colours, as its colour input would set)
        print("bg", pg.evaluate("""() => { const v = typeof viewer !== 'undefined' ? viewer : null;
            if (v && v.setColors) { v.setColors({bg: '#ffffff'}); v.redraw(); return 'viewer'; }
            const i = document.querySelector('#v3g-bg, [id$="-bg"][type=color]');
            if (i) { i.value = '#ffffff'; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true})); return 'input'; }
            return 'none'; }"""))
    if a.numbers:
        print("numbers", pg.evaluate("""h => { const s = document.querySelector('#mrnum'); s.style.flex = '1 1 auto'; s.style.maxHeight = 'none';
            for (let n = s.nextElementSibling; n; n = n.nextElementSibling) n.style.display = 'none';
            const nb = document.querySelector('.mr-numb'); nb.style.maxHeight = 'none'; nb.style.flex = '1 1 auto';
            const e = [...document.querySelectorAll('.mr-side h5')].find(x => x.textContent.trim() === h);
            if (e) nb.scrollTop += e.getBoundingClientRect().top - nb.getBoundingClientRect().top - 6;
            return Math.round(nb.getBoundingClientRect().height); }""", a.numbers)); time.sleep(1)
    for js in a.js:
        r = pg.evaluate(js); time.sleep(1.5)
        if r is not None:
            print("js", json.dumps(r)[:1500])
    pg.mouse.move(5, a.height - 5); time.sleep(2)
    boxes = pg.evaluate("sels => Object.fromEntries(sels.map(s => { const e = document.querySelector(s); if (!e) return [s, null]; const r = e.getBoundingClientRect(); return [s, [r.x, r.y, r.width, r.height].map(Math.round)]; }))", BOXES)
    print("boxes", json.dumps(boxes))
    clip = None
    if a.crop:
        x, y, w, h = map(float, a.crop.split(",")); clip = dict(x=x, y=y, width=w, height=h)
    pg.screenshot(path=a.out, clip=clip)
    print("errors", errs[:10])
    b.close()
