# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Front and back clip planes (studio-front-back-clip; for showing an antibody binding interface without what lies in
front of and behind it): spec clip {mode:
planes, front_a, back_a} (A from the centre of rotation along the view, negative toward the viewer; None = off), a slab
of any version read as its two planes; the `clip front | back | around | slab | section | off` commands (node); the view
string's front / back; and in headless Chromium on SwiftShader (skipped without playwright and its Chromium): two helices
one behind the other - the front plane removes the front one (pixels, picks), the back plane the back one, both make the
slab's picture to the bit (an old slab scene opens unchanged), the path tracer cuts the same, a map's solid surface and
mesh are cut too; the Studio page's Front / Back controls and Shift + wheel run the commands (logged, one undo step)."""
import json
import os
import subprocess

import numpy as np
import pytest

from celeris import studio, viewspec
from test_model_lighting import _chromium, _helices_pdb
from test_rt_clip import _iou, _mask, _png
from test_studiocmd import CTX, NODE, WEB

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

needs_node = pytest.mark.skipif(NODE is None, reason="needs node")
needs_browser = pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")


def test_spec_planes_and_old_slabs():
    one = {"objects": [{"model": {"pdb": "1ABC"}}]}
    # a slab of any version: its two planes (the same picture: kept depth -+ thick / 2 toward the viewer)
    for v in (None, 3, 15, viewspec.SPEC_VERSION):
        sp = viewspec.normalize(dict(one, clip={"mode": "slab", "depth_a": 4.5, "thick_a": 7}, **({"version": v} if v else {})))
        assert sp["clip"] == {"mode": "planes", "front_a": -8.0, "back_a": -1.0}, (v, sp["clip"])
        assert viewspec.normalize(sp) == sp and viewspec.normalize(studio.compact(sp)) == sp
    sp = viewspec.normalize(dict(one, clip={"mode": "slab"}))                  # (the old defaults: depth 0, 20 A)
    assert sp["clip"] == {"mode": "planes", "front_a": -10.0, "back_a": 10.0}
    for c, want in (({"mode": "planes", "front_a": -8}, {"mode": "planes", "front_a": -8.0, "back_a": None}),
                    ({"front_a": None, "back_a": 0}, {"mode": "planes", "front_a": None, "back_a": 0.0}),
                    ({"mode": "planes", "front_a": "off", "back_a": 25}, {"mode": "planes", "front_a": None, "back_a": 25.0}),
                    ({"mode": "planes"}, None), ({"mode": "planes", "front_a": None, "back_a": None}, None),
                    ({"mode": "section", "depth_a": 2, "thick_a": 4}, {"mode": "section", "depth_a": 2.0, "thick_a": 4.0})):
        sp = viewspec.normalize(dict(one, clip=c))
        assert sp["clip"] == want, (c, sp["clip"])
        assert viewspec.normalize(studio.compact(sp)) == sp
    for c, msg in (({"mode": "planes", "front_a": 3, "back_a": 3.5}, "in front of the back plane"),
                   ({"mode": "planes", "front_a": 3, "depth_a": 1}, "front_a / back_a"),
                   ({"mode": "section", "front_a": 1}, "depth_a / thick_a"), ({"mode": "near"}, "clip.mode"),
                   ({"mode": "planes", "front_a": "x"}, "clip.front_a"), ({"mode": "planes", "back_a": 2e4}, "clip.back_a")):
        with pytest.raises(ValueError, match=msg):
            viewspec.normalize(dict(one, clip=c))


def _node(body, data=None):
    src = CTX + f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
        "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js"),
                        os.path.join(WEB, "studioiflabels.js")], input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_clip_commands():
    lines = ["clip front -8", "clip back 25", "clip front off", "clip near -3 far 4", "clip front 4", "clip off",
             "clip slab thickness 10 depth 2", "clip around interface pad 3", "clip around :999", "clip section depth 1",
             "clip front 2", "clip far 0.3", "clip far off near off", "clip slab", "clip wobble", "clip front",
             "clip front 1 front 2", "clip around", "help clip"]
    got = _node("""const r = await runAll(D.lines); return {out: r.out, calls: r.calls};""", dict(lines=lines))
    o = dict(zip(lines, got["out"]))
    ok = {k: v[1] for k, v in o.items() if v[0] == "ok"}
    err = {k: v[1] for k, v in o.items() if v[0] == "err"}
    assert set(err) == {"clip front 4", "clip around :999", "clip wobble", "clip front", "clip front 1 front 2", "clip around",
                        "clip far 0.3"}, err
    assert ok["clip front -8"] == "clip planes: front -8 Å" and ok["clip back 25"] == "clip planes: front -8 Å, back 25 Å"
    assert ok["clip front off"] == "clip planes: back 25 Å" and ok["clip near -3 far 4"] == "clip planes: front -3 Å, back 4 Å"
    assert "at least 1 Å in front of the back plane" in err["clip front 4"] and "nothing of" in err["clip around :999"]
    assert ok["clip slab thickness 10 depth 2"] == "clip planes: front -7 Å, back 3 Å"        # (a slab: its two planes)
    assert ok["clip around interface pad 3"] == "clip planes: front -15.4 Å, back 12.6 Å"     # (the extent -12.4 .. 9.6, 3 A out)
    assert ok["clip front 2"] == "clip planes: front 2 Å"            # (a section replaced: planes alone)
    assert "at least 1 Å in front of the back plane (0.3 Å)" in err["clip far 0.3"]
    assert ok["clip far off near off"] == "clipping off" and ok["clip slab"] == "clip planes: front -10 Å, back 10 Å"
    assert ["clipExtent", "interface"] in got["calls"]
    assert ok["help clip"].startswith("clip front <d | off> | clip back <d | off>")
    # the spec each writes (the scene after a line), normalised by viewspec as written
    sp = _node("""const sp = scene(), c = ctxOf(sp, []), out = [];
      for (const l of D.lines) { await C.run(l, c); out.push(JSON.parse(JSON.stringify(sp.clip || null))); }
      return out;""", dict(lines=["clip front -8", "clip back 25", "clip front off", "clip slab thickness 7 depth 4.5",
                                  "clip section", "clip off"]))
    assert sp == [{"mode": "planes", "front_a": -8, "back_a": None}, {"mode": "planes", "front_a": -8, "back_a": 25},
                  {"mode": "planes", "front_a": None, "back_a": 25}, {"mode": "planes", "front_a": -8, "back_a": -1},
                  {"mode": "section", "depth_a": 0, "thick_a": 20}, None]
    one = {"objects": [{"model": {"pdb": "1ABC"}}]}
    for c in sp:
        n = viewspec.normalize(dict(one, clip=c))["clip"]
        assert n == (None if c is None else {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in c.items()})


@needs_node
def test_view_string_carries_the_planes():
    js = os.path.join(WEB, "viewmatrix.js")
    src = """const M = require(process.argv[1]);
      const v = {R: [1, 0, 0, 0, 1, 0, 0, 0, 1], eye: [0, 0, 100], projection: 'perspective', fov: 30, center: [0, 0, 0]};
      const a = M.format(Object.assign({}, v, {clip: {mode: 'planes', front: -8, back: 25.5}}));
      const b = M.format(Object.assign({}, v, {clip: {mode: 'planes', front: null, back: 3}}));
      const pa = M.parse(a).view.clip, pb = M.parse(b).view.clip;
      let bad = ''; try { M.parse(a.replace('back 25.5', 'back -9')); } catch (e) { bad = e.message; }
      let mix = ''; try { M.parse(a + ' slab 1,2'); } catch (e) { mix = e.message; }
      process.stdout.write(JSON.stringify({a, b, pa, pb, bad, mix}));"""
    r = subprocess.run([NODE, "-e", src, js], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["a"].endswith(" front -8 back 25.5") and got["b"].endswith(" back 3") and " front" not in got["b"]
    assert got["pa"] == {"mode": "planes", "front": -8, "back": 25.5} and got["pb"] == {"mode": "planes", "front": None, "back": 3}
    assert "in front of the back one" in got["bad"]
    assert got["mix"] == "" or "not both" not in got["mix"]          # (a slab after the planes: the last clip given, as before)


def _rods(path):
    """Two density rods along z under the helices (x -4.5 and +4.5), A's 21 A long, B's 10 A: seen along x one covers the
    other, and which is cut away shows in the area left."""
    from celeris.importmap import _write
    z, y, x = np.mgrid[:48, :48, :48].astype(np.float32)
    x, y, z = x - 24.0, y - 24.0, z - 13.0
    def rod(x0, z1):
        r = np.hypot(x - x0, y)
        ends = np.maximum(-z, z - z1)                     # (outside the rod's length: > 0)
        return np.minimum(3.0 - r, -ends)
    d = np.clip(np.maximum(rod(-4.5, 21.0), rod(4.5, 10.0)), -3, 3).astype(np.float32)
    _write(path, d, 1.0, (-24.0, -24.0, -13.0))


@needs_browser
def test_front_and_back_planes_in_a_browser(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    from celeris.viewspec import SPEC_VERSION
    prj = Project(str(tmp_path / "p"))
    for d in ("models", "uploads"):
        os.makedirs(os.path.join(prj.root, d))
    _helices_pdb(os.path.join(prj.root, "models", "helices.pdb"))
    _rods(os.path.join(prj.root, "uploads", "rods.mrc"))
    base = rd.serve(prj.root)
    out, maps = {}, {}
    side = """async () => { const v = window.celerisView, vw = v.viewer; vw.orientation = [0, Math.SQRT1_2, 0, Math.SQRT1_2];
      await new Promise(r => setTimeout(r, 300)); }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 200, "height": 150})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(rd._page_url(base, prj.root, bare=True))

            def scene(clip, version=SPEC_VERSION, rt=True):
                sp = {"version": version, "objects": [{"model": {"path": "models/helices.pdb"}, "style": "cartoon"}],
                      "graphics": {"raytrace": "progressive", "rtSamples": 4} if rt else {}, "background": "white"}
                if clip is not None:
                    sp["clip"] = clip
                pg.evaluate("async s => await window.celerisView.apply(s)", sp)
                pg.evaluate(side)

            def shots(traced=True):
                # (the raster with ray tracing off: with it on, a snapshot shows the on-screen tracer's samples once it
                # has drawn enough, the regular renderer before - which one depended on how soon the tracer compiled)
                return pg.evaluate("""async t => { const v = window.celerisView, vw = v.viewer, mv = v.model, rt = vw.graphics.raytrace;
                  if (rt === 'progressive') vw.setGraphics({raytrace: 'off'});
                  const raster = vw.snapshot({background: 'white', scale: 1, supersample: 1});
                  if (rt === 'progressive') vw.setGraphics({raytrace: rt});
                  const r = t ? await v.snapshotAsync({scale: 1, background: 'white', samples: 4}) : {};
                  return {raster, traced: r.url || null, reason: r.reason || '', done: !!r.traced, clip: mv.state.clip, band: mv.clipBand}; }""", traced)

            # chain A's atoms come first (helices.pdb: 14 residues x 4 atoms each); which helix is in front: the clipped one
            scene({"mode": "planes", "front_a": 0})
            front = pg.evaluate("""() => { const mv = window.celerisView.model; let a = 0, b = 0;
              for (let i = 0; i < 56; i++) a += mv.clipped(i); for (let i = 56; i < 112; i++) b += mv.clipped(i); return [a, b]; }""")
            assert sorted(front) == [0, 56], front                # (one helix wholly in front of the centre, the other behind)
            fa = front[0] == 56                                   # (chain A in front)
            for name, clip in (("off", None), ("front", {"mode": "planes", "front_a": 0}), ("back", {"mode": "planes", "back_a": 0})):
                scene(clip)
                out[name] = shots()
            # picks: with the front plane at the centre no atom of the front helix is picked where it would be drawn
            scene({"mode": "planes", "front_a": 0})
            picks = pg.evaluate("""fa => { const mv = window.celerisView.model, rc = mv.trace && document.querySelector('canvas').getBoundingClientRect();
              const lo = fa ? 0 : 56, hi = lo + 56, only = new Uint8Array(112); for (let i = lo; i < hi; i++) only[i] = 1;
              let front = 0, other = 0, none = 0, near = 0;
              for (let i = lo; i < hi; i++) { const s = mv.screenOf(i); if (!(s.x >= 0)) continue;
                const a = mv.atomAt(rc.left + s.x, rc.top + s.y, 30);
                if (!a) none++; else if (a.atom >= lo && a.atom < hi) front++; else other++;
                if (mv.atomNear(rc.left + s.x, rc.top + s.y, 16, only)) near++; }
              mv.set({clip: 'off'});
              let before = 0; for (let i = lo; i < hi; i++) { const s = mv.screenOf(i); const a = mv.atomNear(rc.left + s.x, rc.top + s.y, 16, only); if (a) before++; }
              return {front, other, none, near, before}; }""", fa)
            # (the residue drawn there is the back helix's, or none: the pick goes to what is drawn)
            assert picks["front"] == 0 and picks["near"] == 0 and picks["other"] > 5 and picks["before"] > 50, picks
            # both planes = the slab's picture to the bit: the old slab path of the model view (mv slab), a version-15 slab
            # scene (read as its planes) and the planes themselves; raster and traced
            same = {}
            scene({"mode": "planes", "front_a": -8.0, "back_a": -1.0})
            same["planes"] = shots()
            scene({"mode": "slab", "depth_a": 4.5, "thick_a": 7}, version=15)
            same["v15"] = shots()
            pg.evaluate("() => window.celerisView.model.set({clip: 'slab', clip_depth_a: 4.5, clip_thick_a: 7})")
            same["mvslab"] = shots()
            # a map's solid surface and mesh (the model hidden: the model view draws the map): each plane cuts its rod away
            for surf in ("solid", "mesh"):
                for name, clip in (("off", None), ("front", {"mode": "planes", "front_a": 0}), ("back", {"mode": "planes", "back_a": 0})):
                    sp = {"version": SPEC_VERSION, "background": "white",
                          "objects": [{"model": {"path": "models/helices.pdb"}, "visible": False},
                                      {"map": {"path": "uploads/rods.mrc"}, "level": 0.0, "surface": surf, "color": "#3060c0"}]}
                    if clip:
                        sp["clip"] = clip
                    # (orthographic: the short rod's outline inside the long one's, whichever is nearer)
                    sp["graphics"] = dict({"projection": "orthographic"}, **({"raytrace": "progressive", "rtSamples": 4} if surf == "solid" else {}))
                    pg.evaluate("async s => await window.celerisView.apply(s)", sp)
                    pg.evaluate(side)
                    maps[surf, name] = shots(surf == "solid")
            b.close()
    finally:
        rd.close()
    assert not errs, errs
    for k, v in out.items():
        assert v["done"] and not v["reason"], (k, v["reason"])         # (traced: no fallback to the regular renderer)
    assert out["front"]["clip"] == "planes" and out["front"]["band"] == {"hi": 0, "lo": -np.inf}, out["front"]["band"]
    assert out["back"]["band"] == {"hi": np.inf, "lo": 0} and out["off"]["band"] is None
    m = {k: (_mask(_png(v["raster"])), _mask(_png(v["traced"]))) for k, v in out.items()}
    c = {k: (_png(v["raster"])[m[k][0]].mean(0), _png(v["traced"])[m[k][1]].mean(0)) for k, v in out.items()}
    for k, (r, t) in m.items():
        assert r.sum() > 300 and t.sum() > 300, (k, r.sum(), t.sum())
        assert _iou(r, t) > 0.8, (k, _iou(r, t))                     # (the traced cut covers what the regular one covers)
    # the front plane leaves the back helix, the back plane the front one: their colours differ, each traced as drawn;
    # the whole scene shows the front helix (as the back plane's)
    for i in (0, 1):
        assert np.abs(c["front"][i] - c["back"][i]).sum() > 60, (c["front"][i], c["back"][i])
        assert np.abs(c["off"][i] - c["back"][i]).sum() < np.abs(c["off"][i] - c["front"][i]).sum(), c
    for k, o in (("front", "back"), ("back", "front")):
        assert np.abs(c[k][1] - c[k][0]).sum() < np.abs(c[k][1] - c[o][0]).sum(), (k, c)
    # both planes = the slab, to the bit (raster); traced: the same samples, the same picture
    for k in ("v15", "mvslab"):
        assert same[k]["done"] and same["planes"]["done"]
        assert np.abs(_png(same[k]["raster"]) - _png(same["planes"]["raster"])).max() == 0, k
        assert np.abs(_png(same[k]["traced"]) - _png(same["planes"]["traced"])).max() <= 2, k
    assert same["v15"]["clip"] == "planes" and same["mvslab"]["clip"] == "slab"
    assert same["planes"]["band"] == same["mvslab"]["band"] == {"hi": 8.0, "lo": 1.0}
    # maps: the rods seen along x, one covering the other: a plane through the centre leaves the other rod's area (A's rod
    # 21 A long, B's 10 A - chain A's helix in front means A's rod in front)
    for surf in ("solid", "mesh"):
        area = {k: _mask(_png(maps[surf, k]["raster"])).sum() for k in ("off", "front", "back")}
        keep_front = area["back"] / area["off"]                          # (the back plane: the front rod left)
        keep_back = area["front"] / area["off"]
        long_front = fa                                                  # (A, the long rod, in front)
        lo_, hi_ = (keep_back, keep_front) if long_front else (keep_front, keep_back)
        assert area["off"] > 300 and 0.3 < lo_ < 0.75 and hi_ > 0.85, (surf, area, fa)
    for k in ("off", "front", "back"):
        t = maps["solid", k]
        assert t["done"] and not t["reason"], (k, t["reason"])
        assert _iou(_mask(_png(t["raster"])), _mask(_png(t["traced"]))) > 0.75, k


@needs_browser
def test_studio_controls_run_the_clip_commands(tmp_path):
    """The Graphics panel's Front / Back boxes and numbers, Shift + wheel (front) and Ctrl + Shift + wheel (back), and the
    Interfaces-style `clip around`: each a logged command, one undo step, the depth gauge shown while the wheel turns."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    _helices_pdb(os.path.join(prj.root, "models", "helices.pdb"))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    st = "window.celerisStudio"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1100, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(120000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg.wait_for_function("() => window.celerisStudio")
            pg.evaluate(f"async s => {{ await {st}.apply(s); }}", {"objects": [{"model": {"path": "models/helices.pdb"}, "style": "cartoon"}],
                                                                   "colors": {"bg": "#ffffff"}})
            pg.wait_for_function(f"() => !{st}.busy && {st}.drawn > 0", timeout=60000)
            idle = f"() => !{st}.busy"
            logged = "() => [...document.querySelectorAll('#cmdlog .in')].map(e => e.textContent.replace(/^› /, ''))"
            clear = "() => { document.getElementById('cmdlog').innerHTML = ''; }"
            pg.click('[data-t="gfx"]')
            pg.evaluate(clear)
            # Front on: a logged `clip front d` at the drawn atoms' near side (nothing cut yet); then a number typed
            pg.check("#clfon")
            pg.wait_for_function(f"() => {st}.spec().clip && {st}.spec().clip.front_a !== null")
            pg.wait_for_function(idle)
            sp1 = pg.evaluate(f"() => {st}.spec()")
            ext = pg.evaluate(f"() => {st}.scene.clipExtent()")
            assert abs(sp1["clip"]["front_a"] - round(ext["front"], 1)) < 0.06 and sp1["clip"]["back_a"] is None, (sp1["clip"], ext)
            pg.fill("#clfn", "-1.5")
            pg.press("#clfn", "Enter")
            pg.wait_for_function(f"() => {st}.spec().clip.front_a === -1.5")
            pg.wait_for_function(idle)
            assert pg.evaluate(f"() => {st}.scene.model.state.clip_front_a") == -1.5
            # Shift + wheel over the view: the front plane, previewed, then ONE logged command when the wheel rests
            box = pg.locator("#vp canvas").first.bounding_box()
            pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            dist0 = pg.evaluate(f"() => {st}.scene.viewer.state.dist")
            pg.evaluate(clear)
            pg.keyboard.down("Shift")
            # (the three notches are ONE burst: sent by the page itself, as the 350 ms rest between real wheel events is
            # shorter than a slow machine's gap between separate input round trips, which split the burst into two commands;
            # 40 ms apart, each in a turn of its own, so a rest shorter than a wheel's notches still fails here - the next
            # notch's timer is due before the rest's, however late the page runs them)
            gauge, live = pg.evaluate("""async ([x, y]) => { const c = document.querySelector('#vp canvas');
                for (let i = 0; i < 3; i++) { if (i) await new Promise(r => setTimeout(r, 40));
                  c.dispatchEvent(new WheelEvent('wheel', {deltaY: 100, shiftKey: true, bubbles: true,
                                                           cancelable: true, clientX: x, clientY: y})); }
                const g = document.getElementById('clgauge');      // (read in the last notch's turn: the gauge goes when the wheel rests)
                return [!!g && !g.hidden, window.celerisStudio.scene.model.state.clip_front_a]; }""",
                                      [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
            pg.keyboard.up("Shift")
            pg.wait_for_function(f"() => {st}.spec().clip.front_a !== -1.5", timeout=10000)
            pg.wait_for_function(idle)
            lines = pg.evaluate(logged)
            assert gauge and abs(live - 1.5) < 1e-6, (gauge, live)
            assert lines == ["clip front 1.5"], lines
            assert pg.evaluate(f"() => {st}.scene.viewer.state.dist") == dist0          # (no zoom)
            # Ctrl + Shift + wheel: the back plane (off: it starts at the atoms' far side), one command
            pg.evaluate(clear)
            pg.keyboard.down("Control")
            pg.keyboard.down("Shift")
            pg.mouse.wheel(0, -200)
            pg.keyboard.up("Shift")
            pg.keyboard.up("Control")
            pg.wait_for_function(f"() => {st}.spec().clip.back_a !== null", timeout=10000)
            pg.wait_for_function(idle)
            lines = pg.evaluate(logged)
            sp2 = pg.evaluate(f"() => {st}.spec()")
            assert lines == [f"clip back {sp2['clip']['back_a']:g}"] and abs(sp2["clip"]["back_a"] - (round(ext["back"] - 2, 1))) < 0.11, (lines, sp2["clip"], ext)
            # one undo step per gesture: back off again, front kept
            pg.evaluate(f"async () => {st}.command('undo')")
            pg.wait_for_function(idle)
            assert pg.evaluate(f"() => {st}.spec().clip") == {"mode": "planes", "front_a": 1.5, "back_a": None}
            # the panel shows the planes; Back's box on runs its command 20 A behind the front one
            pg.wait_for_function("() => document.getElementById('clfn') && document.getElementById('clfn').value === '1.5'")
            pg.check("#clbon")
            pg.wait_for_function(f"() => {st}.spec().clip.back_a === 21.5")
            pg.wait_for_function(idle)
            # clip around a chain: its extent along the view, pad outside it
            pg.evaluate(f"async () => {st}.command('clip around /B pad 1')")
            pg.wait_for_function(idle)
            eb = pg.evaluate(f"() => {st}.scene.clipExtent('B')")          # (studiocmd's /B as the scene's selection text)
            c3 = pg.evaluate(f"() => {st}.spec().clip")
            assert abs(c3["front_a"] - (eb["front"] - 1)) < 0.002 and abs(c3["back_a"] - (eb["back"] + 1)) < 0.002, (c3, eb)
            pg.evaluate(f"async () => {st}.command('clip off')")
            pg.wait_for_function(idle)
            assert pg.evaluate(f"() => {st}.scene.model.state.clip") == "off" and pg.input_value("#clm") == "off"
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
    assert not errs, errs
