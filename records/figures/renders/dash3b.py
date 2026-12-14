# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figure 3b: the dashboard's Refine3D job page (view-only server on a scratch copy), the 3D view path traced on black.
DIR holds url.txt: the address of a view-only dashboard of the scratch copy (celeris.render.serve(root), kept running).
Every setting goes through the page (map menu, Smooth, threshold slider, colour inputs, Rendering button) or the viewer's
setGraphics / state (camera); nothing is written to the project. See NOTES_dash3b.md for the call that made the figure.
    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python dash3b.py DIR OUT.png [--map j094_sharpened.mrc]
        [--level 0.036] [--smooth 0|1] [--rt 512] [--base #3ccfe0] [--dust 0.002] [--turn '[x,y,z]'] [--zoom 1]"""
import argparse, json, time
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("out")
ap.add_argument("--job", default="094"); ap.add_argument("--map", default="j094_sharpened.mrc")
ap.add_argument("--level", type=float, default=0); ap.add_argument("--smooth", type=int, default=-1)
ap.add_argument("--rt", type=int, default=0); ap.add_argument("--base", default="#3ccfe0"); ap.add_argument("--bg", default="#000000")
ap.add_argument("--dust", type=float, default=0); ap.add_argument("--turn", default=""); ap.add_argument("--zoom", type=float, default=0)
ap.add_argument("--load", default="256"); ap.add_argument("--graphics", default="{}"); ap.add_argument("--pan", default="")
ap.add_argument("--width", type=int, default=1400); ap.add_argument("--height", type=int, default=1500)
ap.add_argument("--scale", type=float, default=2); ap.add_argument("--clip", default="")
ap.add_argument("--angle", default="gl", help="ANGLE backend: gl (WSL) or gl-egl (Linux workstation)")
ap.add_argument("--rt-quality", default="", help="the tracer's quality preset with --rt (poster: 2 bounces, denoiser 0.5)")
ap.add_argument("--js", action="append", default=[]); ap.add_argument("--close-panel", type=int, default=1)
a = ap.parse_args()
U = open(a.dir + "/url.txt").read().strip()
FLAGS = ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]
import os, re
_vs = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewshot.py")).read()   # viewshot.py's dust filter on this page's viewer
DUST_JS = re.search(r'DUST_JS = r"""(.*?)"""', _vs, re.S).group(1).replace("window.celerisView.viewer", "viewer")

def ev(pg, js, arg=None):
    return pg.evaluate(js, arg)

def change(pg, sel, val, evt="change"):
    ev(pg, "([s, v, e]) => { const x = document.querySelector(s); x.value = v; x.dispatchEvent(new Event('input', {bubbles: true})); x.dispatchEvent(new Event(e, {bubbles: true})); }", [sel, val, evt])

def wait_loaded(pg, t=60):
    t0 = time.time()
    while time.time() - t0 < t:
        s = ev(pg, "() => { const i = document.querySelector('#v3i'); return i ? i.innerText : ''; }")
        if s and "loading" not in s and "preview" not in s:
            return s
        time.sleep(0.5)
    return "timeout"

with sync_playwright() as p:
    b = p.chromium.launch(args=FLAGS)
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.scale, color_scheme="dark")
    ctx.add_init_script(f"try {{ localStorage.setItem('celeris-v3-detail', '{a.load}'); }} catch (e) {{}}")
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(U + "/project#" + a.job); time.sleep(8)
    ack = pg.get_by_text("I acknowledge these terms")
    if ack.count() and ack.first.is_visible(): ack.first.click(); time.sleep(1)
    pg.click("#v3open"); time.sleep(3); wait_loaded(pg)
    full = ev(pg, "n => [...document.querySelectorAll('#v3m option')].map(o => o.value).find(v => v.endsWith('/' + n))", a.map)
    change(pg, "#v3m", full); time.sleep(2); print("map", wait_loaded(pg))
    if a.smooth >= 0 and ev(pg, "() => document.querySelector('#v3g').checked") != bool(a.smooth):
        ev(pg, "() => document.querySelector('#v3g').click()"); time.sleep(2); print("smooth", wait_loaded(pg))
    info = ev(pg, """() => ({levels: [...document.querySelectorAll('[data-lv]')].map(b => [b.textContent, +b.dataset.lv]),
        lv: document.querySelector('#v3lv').textContent, head: (({min, max, level, smooth_a, apix, shape, name}) => ({min, max, level, smooth_a, apix, shape, name}))(viewer.state.head)})""")
    print(json.dumps(info))
    if a.level:
        h = info["head"]
        change(pg, "#v3l", str(round(1000 * (a.level - h["min"]) / (h["max"] - h["min"]))), "input"); time.sleep(1)
    if a.dust:
        print("dust", ev(pg, f"({DUST_JS})({a.dust})")); time.sleep(0.5)
    for sel, v in (("#v3g-base", a.base), ("#v3g-bg", a.bg)):
        if ev(pg, "s => !!document.querySelector(s)", sel):
            change(pg, sel, v)
    time.sleep(0.5)
    if a.turn:
        ev(pg, "t => { [[1,0,0],[0,1,0],[0,0,1]].forEach((ax, k) => { if (t[k]) viewer.turn(t[k] * Math.PI / 180, ax); }); viewer.redraw(); }", json.loads(a.turn))
    if a.zoom:
        print("dist", ev(pg, "z => { const st = viewer.state; st.dist *= z; st.zoomed = true; viewer.redraw(); return st.dist; }", a.zoom))
    if a.close_panel:
        ev(pg, "() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.trim() === 'Rendering'); b.click(); }"); time.sleep(1)
    for js in a.js:
        r = ev(pg, js); time.sleep(1)
        if r is not None: print("js", json.dumps(r)[:1500])
    ev(pg, "g => viewer.setGraphics(Object.assign({specular: 0, rtRoughness: 1, rtReflectivity: 0}, g))", json.loads(a.graphics))
    if a.pan:
        print("pan", ev(pg, "p => { viewer.state.pan = p; viewer.redraw(); return viewer.state.pan; }", json.loads(a.pan)))
    if a.rt:
        n = a.rt if a.rt_quality else 512 if a.rt >= 512 else 128 if a.rt >= 128 else 32
        ev(pg, "([n, q]) => viewer.setGraphics(Object.assign({raytrace: 'progressive'}, q ? {rtQuality: q} : {}, {rtSamples: n}))", [n, a.rt_quality])
        pg.mouse.move(5, a.height - 5)
        t0 = time.time()
        while time.time() - t0 < 900:
            r = ev(pg, "() => viewer.raytrace")
            if r.get("samples", 0) >= a.rt and not r.get("preparing"): break
            time.sleep(1)
        print("rt", r, round(time.time() - t0, 1), "s")
        print("TRACED" if r.get("samples", 0) >= a.rt and r.get("active") and not r.get("reason") else "NOT TRACED", r.get("samples"), "samples")
    print("colors", ev(pg, "() => viewer.colors"), "level", ev(pg, "() => document.querySelector('#v3lv').textContent"))
    print("graphics", ev(pg, "() => viewer.graphics"))
    pg.mouse.move(5, a.height - 5); time.sleep(0.5)
    clip = None
    if a.clip:
        x, y, w, h = map(float, a.clip.split(",")); clip = dict(x=x, y=y, width=w, height=h)
    pg.screenshot(path=a.out, clip=clip)
    print("errors", errs[:10])
    b.close()
