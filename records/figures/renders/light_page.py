# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A dashboard page in the light theme of bgal2_page.py (the dashboard's CSS tokens set to plotstyle's light theme in this
page only), the licence notice acknowledged, extra CSS / JS applied, captured whole or clipped (CSS px).
    python light_page.py URL OUT.png [--width 1100 --height 900 --scale 3] [--css "..."] [--js "() => ..."]
        [--clip x,y,w,h] [--boxes ".sel1,.sel2"] [--wait 8]"""
import argparse, json, os, re, time
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__))
_pg = open(os.path.join(HERE, "bgal2_page.py")).read()
LIGHT_CSS = re.search(r'LIGHT_CSS = """(.*?)"""', _pg, re.S).group(1)
SER_MAP = json.loads(re.search(r"SER_MAP = (\{.*?\})", _pg).group(1).replace("'", '"'))
INIT_JS = re.search(r'INIT_JS = r"""(.*?)"""', _pg, re.S).group(1)
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=1100); ap.add_argument("--height", type=int, default=900)
ap.add_argument("--scale", type=float, default=3); ap.add_argument("--css", default="")
ap.add_argument("--js", action="append", default=[]); ap.add_argument("--clip", default="")
ap.add_argument("--boxes", default=""); ap.add_argument("--wait", type=float, default=8)
ap.add_argument("--angle", default="gl-egl")
a = ap.parse_args()
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"])
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale, color_scheme="light")
    ctx.add_init_script(f"({INIT_JS})({json.dumps([LIGHT_CSS + a.css, SER_MAP, {'c': 'coot', 'w': 1.5}])})")
    pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url); time.sleep(a.wait)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count() and ack.first.is_visible():
        ack.first.click(); time.sleep(1.5)
    for js in a.js:
        r = pg.evaluate(js); time.sleep(1.5)
        if r is not None:
            print("js", json.dumps(r)[:1500])
    if a.boxes:
        print("boxes", json.dumps(pg.evaluate("sels => Object.fromEntries(sels.map(s => { const e = document.querySelector(s); if (!e) return [s, null]; const r = e.getBoundingClientRect(); return [s, [r.x, r.y, r.width, r.height].map(Math.round)]; }))", a.boxes.split(","))))
    pg.mouse.move(2, a.height - 2); time.sleep(1)
    clip = None
    if a.clip:
        x, y, w, h = map(float, a.clip.split(",")); clip = dict(x=x, y=y, width=w, height=h)
    pg.screenshot(path=a.out, clip=clip)
    print("errors", errs[:10])
    b.close()
