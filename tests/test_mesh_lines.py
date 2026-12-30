# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The map's mesh as the edges of its marching-cubes triangles (volume.js meshLinesOf / VS_MLINE, modelview.js
autoLines), the same in the map view, the path tracers and the model view: the segments land where the
shader's box puts the shown voxels (node), and rendered (Chromium, SwiftShader, the Studio page) a sphere and a slanted
plate are covered by lines without holes or smears from axial, grazing and oblique directions, in perspective and
orthographic, at two zooms - the regular picture, the traced one and the model view's alike. (The mesh on voxel planes
crossed by the ray drew smeared straight segments where a plane lay along the view; leaving those planes out left holes
of ~3 voxels in an axial view of a sphere.)"""
import base64
import io
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import jsparts
import volumejs

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")


def test_model_view_frees_its_buffers():
    """Every buffer modelview.js makes is deleted by dispose (the whole map's lines, bAutoS - up to 2 M segments, 48 MB -
    were left to the garbage collector)."""
    import re
    src = jsparts.source("modelview.js")
    made = set(re.findall(r"(\w+) = gl\.createBuffer\(\)", src))
    disp = src[src.index("      dispose() {"):]
    disp = disp[:disp.index("\n      },\n")]
    assert len(made) > 10 and "bAutoS" in made
    assert not [b for b in made if not re.search(r"\b%s\b" % b, disp)]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_segments_land_on_the_shown_grid():
    """A sphere's mesh (radius 6 voxels about voxel 8, a 17 x 18 x 19 grid): every segment end lies on the level (within
    the linear interpolation's error) and maps to box units (p vs + vo, in the vertex shader) as the ray march's texture
    coordinate (i + 0.5) / N does; over a segment budget: none; the edge cache: two z-slices."""
    src = ("global.window = {CelerisMapMesh: require(process.argv[2])}; require(process.argv[1]); const V = window.CelerisVolume;"
           "const sh = [17, 18, 19], d = new Uint8Array(sh[0] * sh[1] * sh[2]); let i = 0;"
           "for (let z = 0; z < sh[0]; z++) for (let y = 0; y < sh[1]; y++) for (let x = 0; x < sh[2]; x++, i++)"
           "  d[i] = Math.max(0, Math.min(255, Math.round(128 + 20 * (6 - Math.hypot(x - 8, y - 8, z - 8)))));"
           "const r = V.meshLinesOf(d, sh, 128 / 255), m = Math.max(...sh), N = [sh[2], sh[1], sh[0]];"
           "let bad = 0, rad = []; for (let k = 0; k < 6 * r.n; k++) { const a = k % 3; if (Math.abs(r.seg[k] * r.vs[a] + r.vo[a] - (r.seg[k] + 0.5 - N[a] / 2) / m) > 1e-7) bad++; }"
           "for (let k = 0; k < 2 * r.n; k++) rad.push(Math.hypot(r.seg[3 * k] - 8, r.seg[3 * k + 1] - 8, r.seg[3 * k + 2] - 8));"
           "const why = {}, over = V.meshLinesOf(d, sh, 128 / 255, 100, why), M = window.CelerisMapMesh.extract(d, sh, [0, 0, 0], 128, {maxSegments: 100});"
           "const K = V.meshKeep, keep = [K({ok: true, n: 300, cap: 2e6}, 5e5), K({ok: true, n: 6e5, cap: 2e6}, 5e5), K({ok: false, over: true, cap: 2e6}, 5e5),"
           "  K({ok: false, over: true, cap: 5e5}, 2e6), K({ok: false, over: false, cap: 5e5}, 2e6), K({ok: true, n: 300, cap: 5e5}, 2e6)];"
           "process.stdout.write(JSON.stringify({n: r.n, bad, lo: Math.min(...rad), hi: Math.max(...rad), over, why, keep, mover: M.over, mn: M.n, cache: M.cacheBytes,"
           "  budget: [V.meshBudget(false), V.meshBudget(true)],"
           "  mfor: [V.meshFor({src: d, iso: 0.5, shp: String(sh)}, d, 0.5, sh), V.meshFor({src: d, iso: 0.5, shp: String(sh)}, d.slice(), 0.5, sh),"
           "    V.meshFor({src: d, iso: 0.5, shp: String(sh)}, d, 0.6, sh), V.meshFor({src: d, iso: 0.5, shp: String(sh)}, d, 0.5, [19, 18, 17]),"
           "    V.meshFor({data: d, iso: 0.5, shape: String(sh)}, d, 0.5, sh), V.meshFor({src: null, iso: 0.5, shp: String(sh)}, d, 0.5, sh)]}));")
    p = subprocess.run(["node", "-e", src, volumejs.bundle(), os.path.join(WEB, "mapmesh.js")],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["n"] > 500 and out["bad"] == 0
    # over the budget: no lines (the ray-marched mesh), nothing kept; the edge cache two z-slices (6 x 18 x 19 ints)
    assert out["over"] is None and out["why"] == {"over": True} and out["mover"] is True and out["mn"] == 0 and out["cache"] == 4 * 6 * 18 * 19
    # the budget: 2 M segments, 500 k on a low-end GPU; lines made stand when the budget changes unless they no longer fit
    # (released) or were over a lower one (made again); a failure (an allocation) is not tried again
    assert out["budget"] == [2000000, 500000]
    assert out["keep"] == ["same", "over", "same", "again", "same", "same"], out["keep"]
    # lines stand only for the data, level and grid they were made from (another map's never)
    assert out["mfor"] == [True, False, False, False, True, False], out["mfor"]
    assert 5.6 < out["lo"] <= out["hi"] < 6.2, out          # (on the 6-voxel sphere: chords cut inside by < 0.4 voxel)


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def _project(tmp_path):
    """A sphere (radius 14 voxels) and a plate (a disc of radius 18 voxels, 8 thick, tilted 17 deg about x) in 48^3 maps
    centred on the origin, and the two-chain pair model at the origin."""
    from celeris.importmap import _write
    from celeris.modelval import write_pdb
    from celeris.project import Project
    from test_interfaces import _pair
    prj = Project(str(tmp_path / "p"))
    for d in ("models", "uploads"):
        os.makedirs(os.path.join(prj.root, d))
    write_pdb(os.path.join(prj.root, "models", "pair.pdb"), _pair())
    z, y, x = np.mgrid[:48, :48, :48] - 23.5
    o = (-24.0, -24.0, -24.0)
    _write(os.path.join(prj.root, "uploads", "sphere.mrc"), np.clip(14.0 - np.sqrt(x * x + y * y + z * z), -3, 3).astype(np.float32), 1.0, o)
    _write(os.path.join(prj.root, "uploads", "plate.mrc"),          # (a closed slab: a disc of radius 18, 8 thick)
           np.clip(np.minimum(4.0 - np.abs(z + 0.3 * y), 18.0 - np.hypot(x, y)), -3, 3).astype(np.float32), 1.0, o)
    return prj


def _png(url):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)


def _mesh_ok(lines, solid, vox):
    """A mesh's line pixels against the solid surface's disc (a reference render, same camera): its extent, its cover
    inside the disc, the largest gap there and the cover of each of 8 sectors about the centre -> list of problems."""
    from scipy import ndimage
    bad = []
    ys, xs = np.nonzero(solid)
    R = np.sqrt(solid.sum() / np.pi)
    inner = ndimage.binary_erosion(solid, iterations=max(2, int(0.08 * R)))
    ly, lx = np.nonzero(lines & ndimage.binary_dilation(solid, iterations=3))
    if not len(ly):
        return ["no lines"]
    for lo, hi, a, b in ((ly.min(), ly.max(), ys.min(), ys.max()), (lx.min(), lx.max(), xs.min(), xs.max())):
        if hi - lo < 0.9 * (b - a):
            bad.append(f"extent {hi - lo} of {b - a}")
    cover = lines[inner].mean()
    if not 0.1 < cover < 0.8:
        bad.append(f"cover {cover:.3f}")
    gap = ndimage.distance_transform_edt(~lines)[inner].max()
    # (1.1 voxels: the grid-plane cage has no triangle diagonals - a cell cut obliquely on the near cap of a close
    # perspective view leaves an empty disc of 0.95 voxel, the triangle edges 0.9; a hole of 1.3 voxels still fails)
    if gap >= max(2.5, 1.1 * vox):
        bad.append(f"gap {gap:.2f} px (a voxel: {vox:.2f} px)")
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.nonzero(inner)
    sec = ((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    cov = np.array([lines[yy[sec == k], xx[sec == k]].mean() for k in range(8)])
    if cov.min() < 0.5 * np.median(cov):
        bad.append(f"sector covers {np.round(cov, 2)}")
    return bad


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_mesh_lines_render_everywhere(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from scipy import ndimage
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    W = 360
    from scipy import ndimage
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 900, "height": 700})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg.wait_for_function("() => window.celerisStudio")

            def shot(mp, turn, proj, dist, model, rt, surface="mesh", raw=False):
                objs = [{"map": {"path": f"uploads/{mp}.mrc"}, "level": 0.0, "surface": surface, "color": "#3060c0"}]
                if model:                                   # (the model view - modelview.js - draws the lines; the model hidden)
                    objs = [{"model": {"path": "models/pair.pdb"}, "visible": False}] + objs
                spec = {"objects": objs, "colors": {"bg": "#ffffff"}, "graphics": {"raytrace": rt, "projection": proj},
                        "camera": {"axis": "z", "turn_deg": turn, "center": [0.0, 0.0, 0.0], "pan": [0.0, 0.0], "dist": dist}}
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                url = pg.evaluate(f"async () => await window.celerisStudio.exportPng({{width: {W}, height: {W}, samples: 1, download: false, fit: false, background: 'white'}})")
                if surface == "mesh" and not raw:
                    lines = pg.evaluate("() => { const s = window.celerisStudio.scene; return s.model ? s.model.meshLines : s.viewer.meshLines; }")
                    assert (lines.get("auto") and lines["autoN"] > 1000) or (lines.get("own") and lines["n"] > 1000), lines
                im = _png(url).mean(-1)
                return im if raw else (im < 175 if surface == "mesh" else im < 250)    # line cores / the solid's disc

            for turn in ([0, 0, 0], [11.5, 11.5, 0], [35, 50, 0]):          # axial, grazing to two axes, oblique
                for proj, dists in (("perspective", (1.6, 0.7)), ("orthographic", (1.6,))):
                    for dist in dists:
                        solid = shot("sphere", turn, proj, dist, False, "off", surface="solid")
                        vox = np.sqrt(solid.sum() / np.pi) / 14.0       # one voxel in pixels (the sphere: 14 voxels)
                        ref = None
                        for model, rt in ((False, "off"), (False, "progressive"), (True, "off"), (True, "progressive")):
                            m = shot("sphere", turn, proj, dist, model, rt)
                            assert not _mesh_ok(m, solid, vox), (turn, proj, dist, model, rt, _mesh_ok(m, solid, vox))
                            if ref is None:
                                ref = m
                                # negative controls: the measure fails a half disc, a wedge and a hole of 2.5 voxels
                                yy, xx = np.mgrid[:W, :W]
                                ys, xs = np.nonzero(solid)
                                cy, cx = ys.mean(), xs.mean()
                                for cut in (xx < cx, np.abs(np.arctan2(yy - cy, xx - cx)) < np.pi / 6, np.hypot(yy - cy - 4, xx - cx + 3) < 2.5 * vox):
                                    assert _mesh_ok(m & ~cut, solid, vox), (turn, proj, dist)
                            else:                           # the same lines in every renderer
                                iou = (ref & m).sum() / max(1, (ref | m).sum())
                                assert iou > (0.9 if not model else 0.6), (turn, proj, dist, model, rt, iou)
            # the plate at a grazing angle (70 deg from its face): covered evenly, its rim drawn, no holes, no smear
            solid = shot("plate", [70, 0, 0], "perspective", 1.6, False, "off", surface="solid")
            m = shot("plate", [70, 0, 0], "perspective", 1.6, False, "off")
            face = ndimage.binary_erosion(solid, iterations=3)
            vox = 360 / 2 / 48 * 1.8 / 1.6 * 1.3       # (about: the box's 48 voxels across the view at distance 1.6)
            cover, gap = m[face].mean(), ndimage.distance_transform_edt(~m)[face].max()
            assert face.sum() > 2000 and 0.1 < cover < 0.85 and gap < max(2.5, 0.9 * vox), (face.sum(), cover, gap, vox)
            # over the budget: the ray-marched mesh draws it (still lines, none of the extraction kept)
            pg.evaluate("() => { window.CelerisVolume.meshMaxSegments = 100; }")
            m = shot("sphere", [0, 0, 0], "perspective", 1.6, False, "off", raw=True)
            st = pg.evaluate("() => window.celerisStudio.scene.viewer.meshLines")
            assert not st["own"] and st["over"] and (m < 175).mean() > 0.05, st
            pg.evaluate("() => { window.CelerisVolume.meshMaxSegments = window.CelerisVolume.MESH_MAX_SEGMENTS; }")
            # a low-end GPU (strips): the lower budget, over it the ray-marched mesh - the map view's lines and the model
            # view's (below) alike; back to the full budget, the lines again
            LOW = """async w => { const S = window.celerisStudio.scene, v = S.viewer, C = window.CelerisVolume, L = () => w ? S.model.meshLines : v.meshLines;
                // (frames drawn until the change shows, 10 s at most: a loaded machine's SwiftShader frame can take seconds)
                const until = async f => { for (let i = 0; i < 50 && !f(); i++) { v.redraw(); await new Promise(r => setTimeout(r, 200)); } };
                C.meshMaxSegmentsLowEnd = 100; v.state.lowEndHw = true; await until(() => (w ? L().autoCap : v.meshLines.over) === (w ? 100 : true)); const low = L();
                v.state.lowEndHw = false; C.meshMaxSegmentsLowEnd = C.MESH_MAX_SEGMENTS_LOW; await until(() => w ? L().autoCap !== 100 : L().own);
                return [low, L(), C.meshBudget(true), C.meshBudget(!!v.state.strips)]; }"""     # (SwiftShader: slow stills - low end measured)
            shot("sphere", [0, 0, 0], "perspective", 1.6, False, "off")
            low, back, b_low, b_now = pg.evaluate(LOW, False)
            assert b_low == 500000 and b_now in (500000, 2000000)
            assert low["over"] and not low["own"] and back["own"] and back["n"] > 1000, (low, back)
            # the model view: the page's lines released (modelmap.js at radius 0, every 120 ms) keep the shown map's own,
            # not made again; a hidden map has none; frames: none
            shot("sphere", [0, 0, 0], "perspective", 1.6, True, "off")
            made = pg.evaluate("() => window.celerisStudio.scene.model.meshLines.autoMade")
            for _ in range(4):
                pg.evaluate("() => { window.celerisStudio.scene.model.setMeshLines(null, 0); window.celerisStudio.scene.viewer.redraw(); }")
                pg.wait_for_timeout(150)
            ml = pg.evaluate("() => window.celerisStudio.scene.model.meshLines")
            assert ml["autoMade"] == made and ml["on"] and ml["auto"], ml
            low, back, _, b_now = pg.evaluate(LOW, True)
            assert low["autoCap"] == 100 and low["autoN"] == 0 and not low["on"], low
            assert back["autoCap"] == b_now and back["autoN"] > 1000 and back["on"] and back["auto"], back
            # the page's lines given: the shown map's own released (their buffer emptied on the GPU). On their way
            # (linesComing: modelmap.js fetching its box about the centre): the shown map's own not made meanwhile, the
            # ray-marched mesh draws the map; none coming: made again (otherwise the whole map's 1.4 M
            # segments would be made and kept while the page's 44 k come and are drawn)
            M = "window.celerisStudio.scene.model"
            tick = lambda: pg.wait_for_timeout(300)
            assert pg.evaluate(f"() => {M}.autoBytes()") > 24 * 1000
            pg.evaluate(f"() => {{ {M}.setMeshLines(new Float32Array(6), 1); window.celerisStudio.scene.viewer.redraw(); }}")
            tick()
            ml = pg.evaluate(f"() => Object.assign({M}.meshLines, {{autoBytes: {M}.autoBytes()}})")
            assert ml["ok"] and ml["autoN"] == 0 and ml["autoBytes"] == 24, ml
            made = ml["autoMade"]
            pg.evaluate(f"() => {{ {M}.linesComing(true); {M}.setMeshLines(null, 0); window.celerisStudio.scene.viewer.redraw(); }}")
            tick()
            ml = pg.evaluate(f"() => Object.assign({M}.meshLines, {{autoBytes: {M}.autoBytes()}})")
            assert ml["coming"] and ml["autoMade"] == made and ml["autoN"] == 0 and ml["autoBytes"] == 24 and not ml["on"], ml
            pg.evaluate(f"() => {M}.linesComing(false)")
            tick()
            ml = pg.evaluate(f"() => {M}.meshLines")
            assert not ml["coming"] and ml["autoMade"] == made + 1 and ml["on"] and ml["auto"], ml
            # another map shown while the page's lines are on their way (its fetch delayed): the old map's lines released,
            # never drawn for the new one - the ray-marched mesh shows it; none coming: the new map's own lines
            pg.evaluate(f"() => {M}.linesComing(true)")
            im = shot("plate", [0, 0, 0], "perspective", 1.6, True, "off", raw=True)
            ml = pg.evaluate(f"() => Object.assign({M}.meshLines, {{autoBytes: {M}.autoBytes()}})")
            assert ml["coming"] and not ml["on"] and ml["autoN"] == 0 and ml["autoBytes"] == 24 and ml["autoMade"] == made + 1, ml
            assert (im < 175).mean() > 0.02, (im < 175).mean()       # (the plate, ray marched)
            pg.evaluate(f"() => {{ {M}.linesComing(false); window.celerisStudio.scene.viewer.redraw(); }}")
            tick()
            ml = pg.evaluate(f"() => {M}.meshLines")
            assert ml["on"] and ml["auto"] and ml["autoN"] > 1000 and ml["autoMade"] == made + 2, ml
            assert pg.evaluate("() => { const v = window.celerisStudio.scene.viewer; v.state.fr = {}; const on = window.celerisStudio.scene.model.meshLines.on; v.state.fr = null; return on; }") is False
            pg.evaluate("""async () => { const s = window.celerisStudio.spec(); s.objects[1].visible = false; await window.celerisStudio.apply(s); }""")
            pg.wait_for_function("() => !window.celerisStudio.busy")
            assert pg.evaluate("() => window.celerisStudio.scene.model.meshLines.on") is False
            hidden = _png(pg.evaluate(f"async () => await window.celerisStudio.exportPng({{width: {W}, height: {W}, download: false, fit: false, background: 'white'}})")).mean(-1)
            assert (hidden < 175).mean() < 0.002
            # a segment from in front of the eye to behind it: drawn up to the near plane (it was dropped whole)
            shot("sphere", [0, 0, 0], "perspective", 0.4, True, "off")
            n = pg.evaluate("""async () => { const S = window.celerisStudio.scene, v = S.viewer, cam = v.camera(), r = cam.rot, G = window.CelerisModelGeom;
                const {s, o} = G.voxToBox(v.head), E = v.state.dist * window.CelerisVolume.lensOf(v.graphics).k;
                const eye = [0, 1, 2].map(k => cam.ctr[k] + r[6 + k] * E), fwd = [0, 1, 2].map(k => -r[6 + k]), up = [0, 1, 2].map(k => r[3 + k]);
                const P = (d, u) => [0, 1, 2].map(k => (eye[k] + fwd[k] * d + up[k] * u - o[k]) / s[k]);
                S.model.setMeshLines(new Float32Array([...P(0.5, -0.05), ...P(-0.2, -0.05)]), 1); v.redraw();
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                const url = await window.celerisStudio.exportPng({width: 240, height: 240, download: false, fit: false, background: 'white'});
                S.model.setMeshLines(null, 0); return url; }""")
            assert (_png(n).mean(-1) < 200).sum() > 30
            # a line off the view's axis on the lens's own plane stays sharp (the lines' depth code is axial, the
            # surfaces' a distance along the ray - combined unconverted, a line at 0.7 of the half width was ~9 % of the
            # eye's distance off its plane and blurred): one vertical segment, the focus point on it, a wide lens
            seg = pg.evaluate("""async () => { const S = window.celerisStudio.scene, v = S.viewer, G = window.CelerisModelGeom;
                const d0 = v.state.dist; v.setDist(3);           // (far: the off-axis error grows with the eye distance)
                v.setGraphics({fov: 60, projection: 'perspective', dof: 0, blur: 0, focusA: 0, focusRangeA: 0.5});
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                const cam = v.camera(), r = cam.rot, {s, o} = G.voxToBox(v.head), L = window.CelerisVolume.lensOf(v.graphics), E = v.state.dist * L.k;
                const eye = [0, 1, 2].map(k => cam.ctr[k] + r[6 + k] * E), half = E / L.focal, asp = v.gl.canvas.clientWidth / v.gl.canvas.clientHeight;
                const B = (x, u) => [0, 1, 2].map(k => eye[k] - r[6 + k] * E + r[k] * x * asp * half + r[3 + k] * u * half);
                const V = p => p.map((x, k) => (x - o[k]) / s[k]);
                S.model.setMeshLines(new Float32Array([...V(B(0.7, 0.45)), ...V(B(0.7, 0.85))]), 1); v.setFocusPoint(B(0.7, 0.65)); v.redraw();
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                const out = [];
                for (const dof of [0, 1]) { v.setGraphics({dof}); await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                    out.push(v.snapshot({background: 'white', scale: 1, supersample: 1})); }      // (the view's own lens: the page's export restyles to the spec)
                v.setGraphics({dof: 0, fov: 30}); v.setFocusPoint(null); S.model.setMeshLines(null, 0); v.setDist(d0); return out; }""")
            def crop(u):                                          # the segment: x 0.7 of the half width, y 0.6 .. 0.7 of the half height
                im = _png(u).mean(-1); h, w = im.shape; cx = int(round(0.85 * w))
                return im[int(0.15 * h):int(0.2 * h), cx - 8:cx + 9]
            sharp, lens = (crop(u) for u in seg)
            dark = lambda im: 255.0 - im.min(axis=1)                 # each row's line core: its darkness
            assert dark(sharp).mean() > 40, sharp.min(axis=1)
            assert dark(lens).mean() > 0.75 * dark(sharp).mean(), (dark(lens).mean(), dark(sharp).mean())   # (blurred: < 0.4)
            # failures leave the ray-marched mesh: an extraction the browser cannot allocate (RangeError), an upload the GPU
            # refuses (OUT_OF_MEMORY), a line target that is not complete - in the map view; the first in the model view.
            # Each failure is kept for its data / level (one try), and the picture still shows the mesh
            def mesh_spec(level, model=False):
                objs = [{"map": {"path": "uploads/sphere.mrc"}, "level": level, "surface": "mesh", "color": "#3060c0"}]
                if model:
                    objs = [{"model": {"path": "models/pair.pdb"}, "visible": False}] + objs
                return {"objects": objs, "colors": {"bg": "#ffffff"}, "camera": {"axis": "z", "center": [0.0, 0.0, 0.0], "pan": [0.0, 0.0], "dist": 1.6}}

            def fallback(level, patch, model=False, size=W):
                pg.evaluate(patch)
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", mesh_spec(level, model))
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                im = _png(pg.evaluate(f"async () => await window.celerisStudio.exportPng({{width: {size}, height: {size}, download: false, fit: false, background: 'white'}})")).mean(-1)
                st = pg.evaluate("() => { const s = window.celerisStudio.scene; return s.model ? s.model.meshLines : s.viewer.meshLines; }")
                pg.evaluate("() => { window._undo && window._undo(); window._undo = null; }")
                return st, (im < 175).mean()
            throw = """() => { const M = window.CelerisMapMesh, x = M.extract; window._tries = 0;
                M.extract = (...a) => { window._tries++; throw new RangeError('Array buffer allocation failed'); }; window._undo = () => { M.extract = x; }; }"""
            st, cov = fallback(0.4, throw)
            assert not st["own"] and cov > 0.05 and pg.evaluate("() => window._tries") == 1, (st, cov)
            oom = """() => { const gl = window.celerisStudio.scene.viewer.gl, bd = gl.bufferData, ge = gl.getError; let fail = false;
                gl.bufferData = function (...a) { bd.apply(gl, a); if (a[1] && a[1].length > 6) fail = true; };
                gl.getError = function () { if (fail) { fail = false; return gl.OUT_OF_MEMORY; } return ge.apply(gl); };
                window._undo = () => { gl.bufferData = bd; gl.getError = ge; }; }"""
            st, cov = fallback(0.6, oom)
            assert not st["own"] and cov > 0.05, (st, cov)
            fb = """() => { const gl = window.celerisStudio.scene.viewer.gl, ck = gl.checkFramebufferStatus;
                gl.checkFramebufferStatus = function () { return 0; }; window._undo = () => { gl.checkFramebufferStatus = ck; }; }"""
            st, cov = fallback(0.8, fb, size=W - 40)
            assert not st["own"] and st["fbFail"] and cov > 0.05, (st, cov)
            st, cov = fallback(0.3, throw, model=True)
            assert not st["on"] and cov > 0.05, (st, cov)
            # the model view's line target incomplete at the export's size (named by the view's test hook: the order of the
            # framebuffer checks changes with the model lighting's targets, and a size the view has drawn before is
            # cached): no lines, the ray-marched mesh, the failure kept for that size; the view's own size works
            fbl = """() => { const st = window.celerisStudio.scene.viewer.state;
                st.failTargetTest = (what, w, h) => what === 'modelLines' && w === %d && h === %d; window._undo = () => { st.failTargetTest = null; }; }""" % (W + 40, W + 40)
            st, cov = fallback(0.45, fbl, model=True, size=W + 40)
            assert st["targetFail"] and cov > 0.05, (st, cov)          # (the export's size failed; the view's own works)
            # an incomplete line target with another mesh layer present (modelmap.js's second map: layersOn): nothing is
            # drawn into the default framebuffer, the map's mesh still shows (ray marched)
            st = pg.evaluate("""async () => {
                const S = window.celerisStudio.scene, gl = S.viewer.gl, mv = S.model;
                mv.setMapRadius(30); mv.setMeshLayer('t', new Float32Array([0, 0, 0, 30, 30, 30]), 1, [1, 0, 0]);
                const ck = gl.checkFramebufferStatus, di = gl.drawArraysInstanced, cb = gl.clearBufferfv; let n = 0, stray = 0;
                const onDefault = () => gl.getParameter(gl.FRAMEBUFFER_BINDING) === null && window._inScene;
                gl.checkFramebufferStatus = function (t) { n++; return n === 2 ? 0 : ck.call(gl, t); };
                gl.drawArraysInstanced = function (...a) { if (onDefault()) stray++; return di.apply(gl, a); };
                gl.clearBufferfv = function (...a) { if (onDefault()) stray++; return cb.apply(gl, a); };
                const sp = S.viewer.state.scenePass; S.viewer.state.scenePass = (w, h) => { window._inScene = true; try { sp(w, h); } finally { window._inScene = false; } };
                const url = await window.celerisStudio.exportPng({width: 236, height: 236, download: false, fit: false, background: 'white'});
                gl.checkFramebufferStatus = ck; gl.drawArraysInstanced = di; gl.clearBufferfv = cb; S.viewer.state.scenePass = sp;
                mv.setMeshLayer('t', null, 0); mv.setMapRadius(0);
                return {stray, fail: mv.meshLines.targetFail, url}; }""")
            assert st["stray"] == 0 and st["fail"] and (_png(st["url"]).mean(-1) < 175).mean() > 0.05, {k: v for k, v in st.items() if k != "url"}
            # path traced: the lines take the exposure (the traced picture's is applied in its tone map, the screen pass's
            # is off) - exposure -2 and +2 give different lines
            ims = []
            for ex in (-2.0, 2.0):
                spec = dict(mesh_spec(0.0), graphics={"raytrace": "progressive", "exposure": ex})
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                im = _png(pg.evaluate(f"async () => await window.celerisStudio.exportPng({{width: {W}, height: {W}, samples: 1, download: false, fit: false, background: 'white'}})"))
                ims.append(im[..., :3].mean(-1))
            line = ims[0] < 200                                   # (the lines at -2; at +2 the same pixels much brighter)
            assert line.mean() > 0.03 and ims[1][line].mean() - ims[0][line].mean() > 40, (line.mean(), ims[0][line].mean(), ims[1][line].mean())
            # fog: a line's soft edge has the line's depth (it had the background's: fully fogged, the edge gone)
            counts = []
            for fog in (0.0, 1.0):
                spec = dict(mesh_spec(0.0), graphics={"fog": fog, "fogStart": -0.2})
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                im = _png(pg.evaluate(f"async () => await window.celerisStudio.exportPng({{width: {W}, height: {W}, download: false, fit: false, background: 'white'}})")).mean(-1)
                counts.append(((im < 250) & (im > 175)).sum())     # (soft edges: neither background nor a line's core)
            # (soft-edge pixels with fog / without: 1.01 now; 0.947 when the edges took the background's depth - fully fogged)
            assert counts[1] > 0.98 * counts[0], counts
            # the lines are part of the picture: graded with it (saturation 0: grey lines), in the map and the model view
            for model in (False, True):
                spec = dict(mesh_spec(0.0, model), graphics={"saturation": 0.0})
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                im = _png(pg.evaluate(f"async () => await window.celerisStudio.exportPng({{width: {W}, height: {W}, download: false, fit: false, background: 'white'}})"))
                line = im.mean(-1) < 175
                assert line.mean() > 0.05 and np.abs(im[line][:, 2] - im[line][:, 0]).max() < 6, (model, line.mean())
            # the front layer only (graphics meshLayers 'front'): a sphere seen from one side keeps the lines of its near
            # hemisphere - the disc covered, no hole as wide as a cell - and has none behind its centre; 'all' keeps both
            # layers; the same lines traced and in the model view; over the budget the ray-marched mesh still draws it
            # the export and its line layer's depths read together: after the screen's pending frame, before the next
            # (the layer is the last drawn target's - a screen frame in between made the counts the screen's)
            def export_depths(page=None, samples=1):
                return (page or pg).evaluate("""async n => { const S = window.celerisStudio.scene;
                    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                    const url = await window.celerisStudio.exportPng({width: n[0], height: n[0], samples: n[1], download: false, fit: false, background: 'white'});
                    return [url, S.model ? S.model.lineLayerDepths() : S.viewer.meshLayerDepths()]; }""", [W, samples])

            def layers(mode, model=False, rt="off", raw=False, level=0.0):
                spec = dict(mesh_spec(level, model), graphics={"meshLayers": mode, "raytrace": rt})
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                url, d = export_depths()
                im = _png(url).mean(-1)
                return (im if raw else im < 175), d
            solid = shot("sphere", [0, 0, 0], "perspective", 1.6, False, "off", surface="solid")
            vox = np.sqrt(solid.sum() / np.pi) / 14.0
            front, d = layers("front")
            assert d["lines"] > 1000 and d["behind"] < 0.02 * d["lines"], d
            inner = ndimage.binary_erosion(solid, iterations=max(2, int(0.15 * np.sqrt(solid.sum() / np.pi))))
            cover, gap = front[inner].mean(), ndimage.distance_transform_edt(~front)[inner].max()
            assert 0.05 < cover and gap < max(2.5, 1.2 * vox), (cover, gap, vox)
            every, d_all = layers("all")
            # (all: a fifth of its line pixels behind the centre - the back layer, seen between the front's lines)
            assert d_all["behind"] > 0.1 * d_all["lines"] and d_all["lines"] > 1.1 * d["lines"], (d_all, d)
            traced, _ = layers("front", rt="progressive")
            assert (traced & front).sum() / max(1, (traced | front).sum()) > 0.9
            mfront, md = layers("front", model=True)
            assert md and md["lines"] > 1000 and md["behind"] < 0.02 * md["lines"], md
            pg.evaluate("() => { window.CelerisVolume.meshMaxSegments = 100; }")
            im, _ = layers("front", raw=True, level=0.15)         # (a new level: made again, over the budget)
            st = pg.evaluate("() => window.celerisStudio.scene.viewer.meshLines")
            pg.evaluate("() => { window.CelerisVolume.meshMaxSegments = window.CelerisVolume.MESH_MAX_SEGMENTS; }")
            assert not st["own"] and st["over"] and (im < 175).mean() > 0.05, st
            # ... and keeps only the front layer there too (it showed both): the ray-marched mesh, both tracers, the model
            # view's composite - fewer line pixels than every layer at the same level (back lines: fainter, so any not white)
            for i, (model, rt) in enumerate(((False, "off"), (False, "progressive"), (True, "off"), (True, "progressive"))):
                pg.evaluate("() => { window.CelerisVolume.meshMaxSegments = 100; }")
                lv = 0.2 + 0.05 * i                                   # (a new level each: made again, over the budget)
                f_im, _ = layers("front", model, rt, raw=True, level=lv)
                a_im, _ = layers("all", model, rt, raw=True, level=lv)
                st = pg.evaluate("() => { const s = window.celerisStudio.scene; return s.model ? s.model.meshLines : s.viewer.meshLines; }")
                pg.evaluate("() => { window.CelerisVolume.meshMaxSegments = window.CelerisVolume.MESH_MAX_SEGMENTS; }")
                nf, na = (f_im < 235).sum(), (a_im < 235).sum()
                assert not st.get("own") and nf > 0.02 * W * W and na > 1.2 * nf, (model, rt, st, nf, na)
            # the model view traced: the same front-layer lines as drawn regularly
            mtr, mtd = layers("front", model=True, rt="progressive")
            assert mtd and mtd["behind"] < 0.02 * mtd["lines"] and (mtr & mfront).sum() / max(1, (mtr | mfront).sum()) > 0.9, mtd
            # a view from inside the density: the surface it leaves by is the front layer (it was depth 0: every line hidden)
            spec = dict(mesh_spec(0.0), graphics={"meshLayers": "front"})
            spec["camera"] = dict(spec["camera"], dist=0.12)
            for mode in ("front", "all"):
                spec["graphics"]["meshLayers"] = mode
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                n_in = export_depths()[1]["lines"]
                if mode == "front":
                    n_front = n_in
            assert pg.evaluate("() => window.celerisStudio.scene.viewer.state.dist") < 0.2 and n_front > 1000 and n_front > 0.5 * n_in, (n_front, n_in)

            # the model view's map radius' sphere: entering it inside the density is no surface (it hid the lines of the
            # sphere's cap within it); a slab with the near hemisphere cut away keeps the far one's lines (the removed
            # surface hid them). Each a single layer: front as many lines as all
            def model_lines(mode, centre=None, radius=0.0, clip=None):
                spec = dict(mesh_spec(0.0, True), graphics={"meshLayers": mode})
                if centre is not None:
                    spec["camera"] = dict(spec["camera"], center=centre)
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                pg.evaluate("([r, c]) => { const m = window.celerisStudio.scene.model; m.setMapRadius(r); if (c) m.set(c); }", [radius, clip])
                d = export_depths()[1]
                pg.evaluate("() => { const m = window.celerisStudio.scene.model; m.setMapRadius(0); m.set({clip: 'off'}); }")
                return d["lines"]
            for z in (-0.2, 0.2):
                nf, na = model_lines("front", [0.0, 0.0, z], 8.0), model_lines("all", [0.0, 0.0, z], 8.0)
                assert na > 300 and nf > 0.8 * na, ("radius", z, nf, na)
            for dz in (-9.0, 9.0):
                clip = {"clip": "slab", "clip_depth_a": dz, "clip_thick_a": 12.0}
                nf, na = model_lines("front", clip=clip), model_lines("all", clip=clip)
                assert na > 300 and nf > 0.8 * na, ("slab", dz, nf, na)
            assert not errs, errs

            # dispose frees the front layer's resources (its depth target, framebuffer and program; the model view's
            # stand-in texture; and the views' other stand-ins and programs): every texture, framebuffer and program made by
            # the views is deleted
            pg2 = b.new_page(viewport={"width": 900, "height": 700})
            pg2.add_init_script(TRACE_ON_SCREEN)
            pg2.add_init_script("""(() => { const P = WebGL2RenderingContext.prototype; window._live = new Map();
                for (const [mk, rm] of [['createTexture', 'deleteTexture'], ['createFramebuffer', 'deleteFramebuffer'], ['createProgram', 'deleteProgram']]) {
                  const c = P[mk], d = P[rm];
                  P[mk] = function (...a) { const o = c.apply(this, a); window._live.set(o, mk + ' ' + (new Error().stack || '').split('\\n').slice(2, 4).join(' | ')); return o; };
                  P[rm] = function (o) { window._live.delete(o); return d.call(this, o); }; } })();""")
            pg2.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg2.wait_for_function("() => window.celerisStudio")
            pg2.evaluate("async s => { await window.celerisStudio.apply(s); }", dict(mesh_spec(0.0, True), graphics={"meshLayers": "front"}))
            pg2.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
            assert export_depths(pg2)[1]["lines"] > 1000
            left = pg2.evaluate("() => { const S = window.celerisStudio.scene, gl = S.viewer.gl; S.dispose(); return [...window._live.values()].filter(v => /surfaceDepth|dummyT2|modelview|volume/.test(v)); }")
            assert not left, left
            pg2.close()
            # a front-layer program that does not compile or link leaves no program or shader behind (its build failed
            # between being made and being kept: dropSZ could not see it)
            for fail in ("getShaderParameter", "getProgramParameter"):
                pg3 = b.new_page(viewport={"width": 900, "height": 700})
                pg3.add_init_script(TRACE_ON_SCREEN)
                pg3.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
                pg3.wait_for_function("() => window.celerisStudio")
                pg3.evaluate("async s => { await window.celerisStudio.apply(s); }", dict(mesh_spec(0.0), graphics={"meshLayers": "all"}))
                pg3.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)
                got = pg3.evaluate("""fail => { const v = window.celerisStudio.scene.viewer, gl = v.gl, live = new Set(), W = console.warn;
                    const P = {cp: gl.createProgram, dp: gl.deleteProgram, cs: gl.createShader, ds: gl.deleteShader, q: gl[fail]};
                    gl.createProgram = function () { const o = P.cp.call(gl); live.add(o); return o; };
                    gl.createShader = function (t) { const o = P.cs.call(gl, t); live.add(o); return o; };
                    gl.deleteProgram = function (o) { live.delete(o); return P.dp.call(gl, o); };
                    gl.deleteShader = function (o) { live.delete(o); return P.ds.call(gl, o); };
                    gl[fail] = function (o, k) { return k === gl.COMPILE_STATUS || k === gl.LINK_STATUS ? false : P.q.call(gl, o, k); };
                    console.warn = () => {};
                    let r;
                    try { r = v.surfaceDepth(64, 64); } finally {
                      gl.createProgram = P.cp; gl.deleteProgram = P.dp; gl.createShader = P.cs; gl.deleteShader = P.ds; gl[fail] = P.q; console.warn = W; }
                    return {made: r !== null, live: [...live].filter(o => o instanceof WebGLProgram ? gl.isProgram(o) : gl.isShader(o)).length}; }""", fail)
                assert got == {"made": False, "live": 0}, (fail, got)
                pg3.close()
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_mesh_style_switch_and_automatic_in_a_browser(tmp_path):
    """The mesh style setting in the model view (Studio, modelview.js; SwiftShader): (1) Automatic on a whole map whose
    grid (24^3, a jittered checkerboard) is below the region limit draws its triangles - no frame drew the ray-marched
    mesh meanwhile; mapmesh.js adds no document-level listener; the counter of such frames counts every frame drawn
    without lines made under the page's setting (lines that cannot be made: one a frame); the same map as an overlay is
    made and uploaded once, not again at the next scene update; (2) a line buffer
    made under another setting is never drawn: an overlay map's layer made under Automatic is left out of the frames
    after the setting changes, until the overlay is made again in it, while the view's own lines are drawn in the new
    style at once; (3) a removed overlay's layer is freed - gl.deleteBuffer called for it (its GPU buffer was kept
    until the view closed)."""
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from celeris.importmap import _write
    prj = _project(tmp_path)
    g = np.random.default_rng(3)
    z, y, x = np.mgrid[:24, :24, :24]
    _write(os.path.join(prj.root, "uploads", "chk.mrc"),
           (np.where((x + y + z) % 2, 1.0, -1.0) * (0.5 + g.random((24, 24, 24)))).astype(np.float32), 1.0, (-12.0, -12.0, -12.0))
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    port = sock.getsockname()[1]
    M = "window.celerisStudio.scene.model"
    FRAMES = "async () => { for (let k = 0; k < 4; k++) await new Promise(r => requestAnimationFrame(r)); }"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 700, "height": 600})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            # (every gl.deleteBuffer call counted - the removed overlay's buffer freed)
            pg.add_init_script("(() => { const P = WebGL2RenderingContext.prototype, d = P.deleteBuffer; window.__delBuf = 0;"
                               " P.deleteBuffer = function (b) { if (b) window.__delBuf++; return d.call(this, b); }; })();")
            # (document- and window-level listeners added by mapmesh.js: none)
            pg.add_init_script("(() => { const E = EventTarget.prototype, a = E.addEventListener; window.__meshListeners = [];"
                               " E.addEventListener = function (t, ...r) { if ((this === document || this === window) && /mapmesh\\.js/.test(new Error().stack || ''))"
                               " window.__meshListeners.push(t); return a.call(this, t, ...r); }; })();")
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg.wait_for_function("() => window.celerisStudio")

            def apply(maps):
                objs = [{"model": {"path": "models/pair.pdb"}, "visible": False}]
                # (the checkerboard as it is: not smoothed as a rough map, its specks not dusted away)
                objs += [dict({"map": {"path": f"uploads/{m}.mrc"}, "level": 0.0, "surface": "mesh", "color": c},
                              **({"smooth": False, "dust": False} if m == "chk" else {})) for m, c in maps]
                spec = {"objects": objs, "colors": {"bg": "#000000"}, "graphics": {"raytrace": "off"},
                        "camera": {"axis": "z", "turn_deg": [0, 0, 0], "center": [0.0, 0.0, 0.0], "pan": [0.0, 0.0], "dist": 1.6}}
                pg.evaluate("async s => { await window.celerisStudio.apply(s); }", spec)
                pg.wait_for_function("() => !window.celerisStudio.busy", timeout=60000)

            assert pg.evaluate("() => window.CelerisMapMesh.style()") == "auto"
            apply([("chk", "#3060c0")])
            # (1) a small whole map (13.8 k cells): triangles, drawn from the first frame on
            pg.wait_for_function(f"() => {M}.meshLines.on && {M}.meshLines.style === 'triangles' && {M}.meshLines.autoN > 0", timeout=30000)
            ml = pg.evaluate(f"() => {M}.meshLines")
            assert ml["autoMade"] >= 1 and ml["autoRejected"] == 0, ml
            assert pg.evaluate("() => window.__meshListeners") == []
            # (the counter: lines that cannot be made at a new level - every frame drawn meanwhile counted, one a frame)
            cnt = pg.evaluate(f"""async () => {{ const V = window.CelerisVolume, f = V.meshLinesOf, m = {M}, v = window.celerisStudio.scene.viewer, out = [];
                V.meshLinesOf = () => null; v.setLevel(v.state.level !== undefined ? v.state.level + 1e-3 : 1e-3);
                try {{ for (let k = 0; k < 4; k++) {{ v.redraw(); await new Promise(r => requestAnimationFrame(r)); out.push(m.meshLines.autoRejected); }} }}
                finally {{ V.meshLinesOf = f; v.setLevel(0.0); }}
                for (let k = 0; k < 4; k++) {{ v.redraw(); await new Promise(r => requestAnimationFrame(r)); }}
                return {{out, after: m.meshLines.autoRejected, style: m.meshLines.style}}; }}""")
            assert cnt["out"][0] >= 1 and all(b - a >= 1 for a, b in zip(cnt["out"], cnt["out"][1:])), cnt
            assert cnt["after"] == cnt["out"][-1] and cnt["style"] == "triangles", cnt  # (lines again: no more counted)
            # (the checkerboard as an overlay: made and uploaded once, not again at the next scene update)
            pg.evaluate(f"""() => {{ const m = {M}, f = m.setMeshLayer; window.__ovUp = [];
                m.setMeshLayer = (id, seg, n, ...a) => {{ if (String(id).startsWith('ov:')) window.__ovUp.push([id, n]); return f.call(m, id, seg, n, ...a); }}; }}""")
            apply([("sphere", "#3060c0"), ("chk", "#e04080")])
            pg.wait_for_function(f"() => Object.entries({M}.meshLayers).some(([k, L]) => k.startsWith('ov:') && L.n > 0)", timeout=30000)
            up1 = pg.evaluate("() => window.__ovUp.slice()")
            apply([("sphere", "#3060c0"), ("chk", "#e04080")])
            up2 = pg.evaluate("() => window.__ovUp.slice()")
            assert len(up1) == 1 and up1[0][1] > 0, up1
            assert up2 == up1, (up1, up2)                              # (nothing made again at the next scene update)
            # (2) an overlay layer: drawn, tagged with the setting it was made under
            apply([("sphere", "#3060c0"), ("plate", "#e04080")])
            pg.wait_for_function(f"() => Object.entries({M}.meshLayers).some(([k, L]) => k.startsWith('ov:') && L.n > 0)", timeout=30000)
            pg.evaluate(FRAMES)
            d0 = pg.evaluate(f"() => {M}.linesDrawn")
            assert any(x["id"].startswith("ov:") and x["setting"] == "auto" for x in d0), d0
            d1 = pg.evaluate("async () => { window.CelerisMapMesh.setStyle('triangles'); window.celerisStudio.scene.viewer.redraw();"
                             f" await ({FRAMES})(); return {{drawn: {M}.linesDrawn, lines: {M}.meshLines}}; }}")
            assert not any(x["id"].startswith("ov:") for x in d1["drawn"]), d1      # (made under Automatic: not drawn)
            assert all(x.get("setting") in (None, "triangles") for x in d1["drawn"]), d1
            main = [x for x in d1["drawn"] if x["id"] == "__main"]
            assert main and main[0]["style"] == "triangles" and d1["lines"]["style"] == "triangles", d1
            apply([("sphere", "#3060c0"), ("plate", "#e04080")])
            pg.evaluate(FRAMES)
            d2 = pg.evaluate(f"() => {M}.linesDrawn")
            assert any(x["id"].startswith("ov:") and x["setting"] == "triangles" for x in d2), d2
            # (3) the overlay removed: its layer gone, its buffer freed (gl.deleteBuffer called), not an empty one kept
            del0 = pg.evaluate("() => window.__delBuf")
            apply([("sphere", "#3060c0")])
            assert not [k for k in pg.evaluate(f"() => Object.keys({M}.meshLayers)") if k.startswith("ov:")]
            assert pg.evaluate("() => window.__delBuf") > del0
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_mesh_automatic_by_cells_on_the_model_page(tmp_path):
    """Automatic on the model page (Exemplar, modelmap.js; SwiftShader) is a pure function of the drawn region's cells
    (mapmesh.js autoStyle, AUTO.cells): (a) a radius swept from 18 to 25 A by input events draws triangles while the
    region's cells are at most the limit and the grid contours above, switching exactly where they cross it; (b) a level
    dragged in steps at a radius just under the limit never changes the style; (c) keyups and changes in an input
    elsewhere on the page make no lines (no global listener: the lines are made only when the map, level, radius, Fine
    or style change)."""
    import sys
    import time
    import urllib.request
    from playwright.sync_api import sync_playwright
    from celeris import modelval as mv
    from celeris import webauth
    from celeris.maputil import write_mrc
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_model_page import _free_port
    from test_modelrefine import APIX, frag, synth
    m = frag("protein")
    v, o = synth(m, dev="cpu")
    write_mrc(str(tmp_path / "map.mrc"), v, APIX)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(str(tmp_path / "frag.cif"), y)
    port, repo = _free_port(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_CONFIG_DIR=str(tmp_path / "config"), PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "exemplar.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.exemplar", str(tmp_path / "map.mrc"), str(tmp_path / "frag.cif"), "-r", "3",
                            "--port", str(port), "--no-browser", "--dir", str(tmp_path / "sessions")],
                           cwd=str(tmp_path), env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    ST = "document.querySelector('#stage')"
    MC = ST + "._mapctl"
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            pytest.fail("Exemplar did not start: " + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-2000:])
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            ctx = b.new_context(viewport={"width": 1400, "height": 950})
            webauth.browser_login(ctx, url)
            pg = ctx.new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("dialog", lambda d: d.accept(d.default_value or "check"))
            pg.goto(url + "/project", wait_until="domcontentloaded")
            pg.wait_for_timeout(1500)
            pg.evaluate("() => { location.hash = '002/exemplar'; }")
            pg.wait_for_selector("#mrlex", timeout=120000)
            if pg.query_selector("#terms-ok"):
                pg.click("#terms-ok")
            pg.click("#mrlex")
            pg.wait_for_function(f"() => {ST} && {ST}._overlay && {ST}._viewer && {ST}._viewer.head && {ST}._ex", timeout=120000)
            if pg.query_selector("#terms-ok"):
                pg.click("#terms-ok")
            try:
                # (the Maps panel is ready after the server lists the page's maps; the browser's software GL and the server share
                # a hosted runner's two cores, as the waits above, so this one has their room too)
                pg.wait_for_function(f"() => !!{MC} && {MC}.loaded", timeout=180000)
            except Exception as e:                      # noqa: BLE001 - say what the page and the server did
                pytest.fail(f"the Maps panel never loaded: {e}; page errors {errs}; server log "
                            + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-1500:])

            def setv(sel, val, ev):
                pg.evaluate("([s, v, e]) => { const el = document.querySelector(s); if (el.type === 'checkbox') el.checked = v; else el.value = v;"
                            " el.dispatchEvent(new Event(e, {bubbles: true})); }", [sel, val, ev])

            setv("#mmst", "auto", "change")
            pg.click('[data-ms="mesh"]')
            setv("#mmrad", "18", "input")
            pg.wait_for_function(f"() => {MC}.stats.segments > 0 && {ST}._overlay.meshLines.on && {MC}.stats.style === 'triangles'", timeout=60000)
            # (a) the radius swept across the limit
            a = pg.evaluate(f"""async () => {{ const mc = {MC}, el = document.querySelector('#mmrad'), lim = window.CelerisMapMesh.AUTO.cells, seen = [];
                const sl = ms => new Promise(r => setTimeout(r, ms));
                for (let r = 18; r <= 25; r++) {{ el.value = String(r); el.dispatchEvent(new Event('input', {{bubbles: true}})); await sl(400);
                  seen.push([r, mc.stats.style, Math.round(mc.stats.cells)]); }}
                return {{seen, lim}}; }}""")
            for r, sty, cells in a["seen"]:
                assert sty == ("triangles" if cells <= a["lim"] else "grid"), a
            assert {x[1] for x in a["seen"]} == {"triangles", "grid"}, a
            # (b) a level dragged at 21 A (just under the limit at 0.9 A/px): the style never changes
            setv("#mmrad", "21", "input")
            pg.wait_for_function(f"() => {MC}.stats.style === 'triangles'", timeout=30000)
            b2 = pg.evaluate(f"""async () => {{ const mc = {MC}, seen = [], sl = ms => new Promise(r => setTimeout(r, ms));
                for (let k = 0; k <= 16; k++) {{ mc.setLevel(mc.panel.view, 0.6 + 0.1 * k); await sl(150); seen.push([mc.stats.style, mc.stats.level]); }}
                return seen; }}""")
            assert {x[0] for x in b2} == {"triangles"} and len({x[1] for x in b2}) > 3, b2
            # (c) keyups and changes in an input elsewhere: no extraction
            pg.wait_for_timeout(1500)
            c = pg.evaluate(f"""async () => {{ const M = window.CelerisMapMesh, f = M.extract; let n = 0;
                M.extract = (...a) => {{ n++; return f(...a); }};
                const inp = document.createElement('input'); document.body.appendChild(inp); inp.focus();
                const sl = ms => new Promise(r => setTimeout(r, ms));
                try {{ for (let k = 0; k < 10; k++) {{ inp.value += 'x'; for (const t of ['keyup', 'change', 'pointerup'])
                         inp.dispatchEvent(new Event(t, {{bubbles: true}})); await sl(60); }}
                       await sl(800); }} finally {{ M.extract = f; inp.remove(); }}
                return n; }}""")
            assert c == 0, c
            assert not errs, errs
            b.close()
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
