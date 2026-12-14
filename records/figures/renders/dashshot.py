# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Screenshot a page of a running Celeris dashboard (a scratch copy of the project, never the original) in headless
Chromium on the GPU, after running optional JS on the page.

    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python dashshot.py URL OUT.png [--width 1800 --height 1100]
        [--wait 8] [--js "async () => ..."] [--selector CSS] [--scale 2] [--theme light|dark]"""
import argparse, json, time
from playwright.sync_api import sync_playwright
FLAGS = ["--use-gl=angle", "--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"]
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=1800); ap.add_argument("--height", type=int, default=1100)
ap.add_argument("--scale", type=float, default=2); ap.add_argument("--wait", type=float, default=8)
ap.add_argument("--js", action="append", default=[]); ap.add_argument("--selector", default="")
ap.add_argument("--theme", default="")
ap.add_argument("--js-wait", type=float, default=2)
a = ap.parse_args()
with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale,
                        color_scheme=a.theme or "no-preference")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url)
    time.sleep(a.wait)
    for js in a.js:
        r = pg.evaluate(js)
        if r is not None:
            print(json.dumps(r)[:3000])
        time.sleep(a.js_wait)
    if a.selector:
        pg.locator(a.selector).first.screenshot(path=a.out)
    else:
        pg.screenshot(path=a.out)
    print("errors:", errs[:10])
    b.close()
