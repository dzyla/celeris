# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model lighting of the regular renderer (modelview.js FS_MSL, model-render-quality): occlusion from 64 directional
depth maps and the key light's shadow, run in headless Chromium on SwiftShader (forced on: window.celerisModelLighting).
Two ideal helices side by side and a two-chain pair in sticks: the pass runs (stats.lighting), its occlusion darkens the
faces that look at the other helix and leaves the open ones at 1, the key shadow appears under 'full' lighting, and the
lit picture is darker where the helices face each other than the same view without the pass. Skipped without playwright
and its Chromium."""
import base64
import io
import math
import os
import shutil

import numpy as np
import pytest

import jsparts
import volumejs

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def _helices_pdb(path, n=14, gap=9.0):
    """Two ideal alpha helices along z, gap A apart along x (chains A, B): N, CA, C, O per residue."""
    lines, k = [], 1
    for ch, x0 in (("A", -gap / 2), ("B", gap / 2)):
        for i in range(n):
            a = math.radians(100.0 * i)
            for name, r, da, dz, el in (("N", 1.55, -28, -0.9, "N"), ("CA", 2.3, 0, 0.0, "C"), ("C", 1.65, 28, 0.9, "C"),
                                         ("O", 2.6, 40, 2.0, "O")):
                aa = a + math.radians(da)
                x, y, z = x0 + r * math.cos(aa), r * math.sin(aa), 1.5 * i + dz
                lines.append(f"ATOM  {k:5d}  {name:<3s} ALA {ch}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {el}")
                k += 1
    open(path, "w", encoding="utf-8").write("\n".join(lines + ["END"]) + "\n")


def _png(url):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_model_lighting_in_a_browser(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.modelval import write_pdb
    from celeris.project import Project
    from test_interfaces import _pair
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    _helices_pdb(os.path.join(prj.root, "models", "helices.pdb"))
    write_pdb(os.path.join(prj.root, "models", "pair.pdb"), _pair())
    base = rd.serve(prj.root)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 420, "height": 320})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.add_init_script("window.celerisModelLighting = 'on';")
            pg.goto(rd._page_url(base, prj.root, bare=True))

            def view(model, style, mode, debug=0, off=False):
                sp = {"version": 2, "objects": [{"model": {"path": f"models/{model}.pdb"}, "style": style}], "render_mode": mode,
                      "graphics": {"raytrace": "off"}, "background": "white"}
                pg.evaluate("async s => await window.celerisView.apply(s)", sp)
                # looking down z (the helices' axes): the faces where they meet, side by side
                return pg.evaluate("""async ([d, off]) => { const v = window.celerisView, mv = v.model, vw = v.viewer;
                  vw.orientation = [0, 0, 0, 1]; mv.home(); if (off) vw.setGraphics({ao: 0}); mv.lightingDebug(d);
                  await new Promise(r => setTimeout(r, 300));
                  const url = vw.snapshot({background: 'white', scale: 1, supersample: 1}); mv.lightingDebug(0);
                  return {url, stats: mv.stats.lighting}; }""", [debug, off])

            ao = view("helices", "cartoon", "high", debug=1)
            st = ao["stats"]
            assert st["available"] and st["on"] and not st["key"] and st["builds"] >= 1 and st["tile"] in (256, 512), st
            g = _png(ao["url"])[..., 0]
            model = np.abs(_png(view("helices", "cartoon", "high")["url"]) - 255).sum(2) > 30
            vals = g[model]
            assert model.sum() > 2000 and vals.min() < 160 and np.percentile(vals, 90) > 240, (model.sum(), vals.min(), np.percentile(vals, 90))
            # each helix seen end-on: its inner faces (looking into the tube, the light blocked by the other turns) darker
            # than its outer rim
            from scipy import ndimage
            lab, nb = ndimage.label(ndimage.binary_closing(model, iterations=3))
            sizes = ndimage.sum(model, lab, range(1, nb + 1))
            inner, outer = [], []
            for k in np.argsort(sizes)[-2:] + 1:
                ys, xs = np.nonzero((lab == k) & model)
                r = np.hypot(ys - ys.mean(), xs - xs.mean())
                inner += list(g[ys[r < 0.45 * r.max()], xs[r < 0.45 * r.max()]]); outer += list(g[ys[r > 0.75 * r.max()], xs[r > 0.75 * r.max()]])
            assert np.mean(inner) < np.mean(outer) - 15, (np.mean(inner), np.mean(outer))
            # the lit colour against the same view with the occlusion off: darker overall, never brighter by much
            lit, flat = _png(view("helices", "cartoon", "high")["url"]), _png(view("helices", "cartoon", "high", off=True)["url"])
            both = model & (np.abs(flat - 255).sum(2) > 30)
            assert lit[both].mean() < flat[both].mean() - 3, (lit[both].mean(), flat[both].mean())
            # 'full' lighting: the key light's shadow map is made and used
            ks = view("helices", "cartoon", "soft_studio", debug=2)
            assert ks["stats"]["key"] and ks["stats"]["key_builds"] >= 1, ks["stats"]
            # sticks (capsules in the depth maps): the pass runs and darkens where the chains meet
            sa = view("pair", "sticks", "high", debug=1)
            gs = _png(sa["url"])[..., 0]
            assert sa["stats"]["on"] and gs[gs < 254.5].min() < 200, (sa["stats"], gs.min())
            b.close()
    finally:
        rd.close()
    assert not errs, errs


def test_map_shadow_on_the_model_kept_under_the_lighting_pass():
    """The lighting pass replaces only the model's own screen-space occlusion (modelLit); the map's
    occupancy shadow on the model (light 'full', a solid map) stays outside that gate."""
    import subprocess
    web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
    js = ("global.window = global; global.self = global; window.CelerisVolume = require(process.argv[1]);"
          "window.CelerisModelGeom = require(process.argv[2]); require(process.argv[3]);"
          "process.stdout.write(window.CelerisModelView.compSource());")
    if shutil.which("node") is None:
        pytest.skip("needs node")
    src = subprocess.run(["node", "-e", js, volumejs.bundle(), os.path.join(web, "modelgeom.js"),
                          jsparts.bundle("modelview.js")], capture_output=True, text=True, timeout=60, encoding="utf-8")
    if src.returncode or not src.stdout:
        pytest.skip("modelview.js does not load in node here: " + src.stderr[-300:])
    body = src.stdout
    i = body.index("if (!modelLit) {")
    j = body.index("}", body.index("mc.rgb *= (0.35 + 0.65 * ao) * sh;", i))       # the end of the gated block
    cone = body.index("cone(wp + wn * ovox, rot * keyDir", i)
    assert cone > j, "the map's shadow on the model is inside the modelLit gate"


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_lighting_review_fixes_in_a_browser(tmp_path):
    """Lighting checks (SwiftShader, the pass forced on):
    - progressive tracing that is not an export keeps the 400 ms rebuild throttle (a model changing 3 times within it:
      at most one new atlas); an exact rebuild clears a pending throttle redraw;
    - section / side by side: no lighting pass; a slab (rt-clip: its two planes in the maps, as the path
      tracer removes what it cuts) and a residue in focus: their cut is in the maps - a helix hidden in front of the
      focus does not darken it;
    - a supersampled export whose 2x draw fails (an injected out-of-memory, an injected incomplete model target) comes out
      at 1x, the right size, with the viewer's scale restored; a traced one too, and a traced export at 2x gives each
      sub-pixel N / 4 samples (N per output pixel);
    - the atlas and key map within the GPU's limits; low-end by the renderer's name when the viewer has no finding."""
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    from test_viewer_focus_labels import _helices_pdb as upright
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    upright(os.path.join(prj.root, "models", "up.pdb"))
    base = rd.serve(prj.root)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 400, "height": 300})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(300000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.add_init_script("window.celerisModelLighting = 'on';")
            pg.goto(rd._page_url(base, prj.root, bare=True))
            sp = {"version": 2, "objects": [{"model": {"path": "models/up.pdb"}, "style": "cartoon"}], "render_mode": "high",
                  "graphics": {"raytrace": "off"}, "background": "white"}
            pg.evaluate("async s => await window.celerisView.apply(s)", sp)
            pg.evaluate("async () => { const v = window.celerisView.viewer, mv = window.celerisView.model; v.orientation = [0, 0, 0, 1]; mv.home(); await new Promise(r => setTimeout(r, 400)); }")
            stats = "() => window.celerisView.model.stats.lighting"
            L = pg.evaluate(stats)
            lim = pg.evaluate("() => { const g = window.celerisView.viewer.gl; return Math.min(g.getParameter(g.MAX_TEXTURE_SIZE), g.getParameter(g.MAX_RENDERBUFFER_SIZE)); }")
            assert L["on"] and L["tile"] * 8 <= lim, (L, lim)
            assert L["low_end"] is False and "SwiftShader" in L["renderer"], L       # (no viewer finding: by name)
            # 1. the throttle while progressive tracing is on (not an export)
            pg.evaluate("() => window.celerisView.viewer.setGraphics({raytrace: 'progressive', rtSamples: 4})")
            pg.wait_for_function("() => !window.celerisView.viewer.raytrace.preparing && (window.celerisView.viewer.raytrace.active || window.celerisView.viewer.raytrace.samples > 0)", timeout=240000)
            pg.wait_for_timeout(600)
            n0 = pg.evaluate(stats)["builds"]
            took = pg.evaluate("""async () => { const mv = window.celerisView.model, v = window.celerisView.viewer, t0 = performance.now();
                const f = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                for (const w of [1.1, 1.2, 1.3]) { mv.set({width: w}); v.redraw(); await f(); } return performance.now() - t0; }""")
            n1 = pg.evaluate(stats)["builds"]
            # (one rebuild per 420 ms at most: a slow software frame stretches the three changes over more windows)
            assert n1 - n0 <= 1 + int(took // 420), (n0, n1, took)
            assert pg.evaluate("() => window.celerisView.viewer.raytrace.exporting") is False
            pg.evaluate("() => { window.celerisView.viewer.setGraphics({raytrace: 'off'}); window.celerisView.model.set({width: 1}); }")
            pg.wait_for_timeout(700)
            # a throttled change leaves a redraw pending; an exact rebuild (an export) clears it
            # (changes until one is drawn within 400 ms of the last atlas, each drawn in the next frame and the pending redraw
            # read in that frame, after the viewer's draw: two frames per change, as before, passed the 400 ms on a software
            # renderer, and a throttled redraw read a frame later had often run already - eight changes, none pending. The
            # page's clock is held meanwhile, so the second change is within the window however long a software frame takes;
            # the throttle's redraw is a timer, which runs on the real clock)
            pend = pg.evaluate("""async () => { const mv = window.celerisView.model, v = window.celerisView.viewer;
                const drawn = () => new Promise(r => requestAnimationFrame(() => r()));
                const now = performance.now, held = now.call(performance);
                let before = false;
                performance.now = () => held;
                try {
                  for (let k = 0; k < 24 && !before; k++) { mv.set({width: 1.02 + 0.02 * k}); v.redraw(); await drawn(); before = mv.stats.lighting.pending; }
                } finally { delete performance.now; if (performance.now !== now) performance.now = now; }
                v.snapshot({background: 'white', scale: 1, supersample: 1});
                return [before, mv.stats.lighting.pending, mv.stats.lighting, v.raytrace.reason, v.state.scale]; }""")
            assert pend[:2] == [True, False], pend
            pg.evaluate("() => window.celerisView.model.set({width: 1})")
            pg.wait_for_timeout(700)
            # 2. cut views: no pass for section / beside; the slab's planes are in the maps (msCut)
            for clip in ("slab", "section", "beside"):
                on = pg.evaluate("""async (c) => { const mv = window.celerisView.model; mv.set({clip: c}); window.celerisView.viewer.redraw();
                    await Promise.all([new Promise(r => requestAnimationFrame(() => r())), new Promise(r => setTimeout(r, 400))]);
                    return mv.stats.lighting.on; }""", clip)   # (read after the change's own frame was drawn: a slow frame)
                assert on is (clip == "slab"), clip
            pg.evaluate("() => window.celerisView.model.set({clip: 'off'})")
            # a residue of B in focus (B is 12 A behind A): with a near cut of 3 A, A is hidden and no longer occludes B

            def b_ao(front):
                return pg.evaluate("""async (front) => { const v = window.celerisView.viewer, mv = window.celerisView.model, T = mv.trace, R = T.residues;
                    let r = -1; for (let k = 0; k < R.key.length; k++) if (R.chain[k] === 'B' && String(R.key[k]).split(':')[1] === '7') r = k;
                    mv.focus(r, {animate: false, fly: false}); v.orientation = [0, 0, 0, 1]; mv.set({front_a: front});
                    await new Promise(r_ => setTimeout(r_, 900)); mv.lightingDebug(1);
                    const url = v.snapshot({background: 'white', scale: 1, supersample: 1}); mv.lightingDebug(0);
                    const col = v.snapshot({background: 'white', scale: 1, supersample: 1});
                    return {url, col, builds: mv.stats.lighting.builds}; }""", front)
            cut, nocut = b_ao(3), b_ao(39.5)
            ca = _png(cut["col"])
            g_cut, g_no = _png(cut["url"])[..., 0], _png(nocut["url"])[..., 0]
            amber = (ca[..., 0] - ca[..., 2] > 50)              # B's pixels (the dashboard's chain colours: B amber)
            assert amber.sum() > 100 and g_cut[amber].mean() > g_no[amber].mean() + 2, (int(amber.sum()), g_cut[amber].mean(), g_no[amber].mean())
            pg.evaluate("() => { const mv = window.celerisView.model; mv.unfocus(); mv.set({front_a: 11}); }")
            # 3. a supersampled export that fails at 2x: injected out-of-memory, then an injected incomplete target
            for inject in ("oom", "incomplete"):
                out = pg.evaluate("""(inject) => { const v = window.celerisView.viewer, gl = v.gl, W = gl.canvas.clientWidth, H = gl.canvas.clientHeight;
                    const ge = gl.getError, cs = gl.checkFramebufferStatus;
                    if (inject === 'oom') gl.getError = function () { return gl.canvas.width > 1.5 * W ? gl.OUT_OF_MEMORY : ge.call(gl); };
                    else gl.checkFramebufferStatus = function (t) { return gl.canvas.width > 1.5 * W ? 0 : cs.call(gl, t); };
                    let url = null, err = null;
                    try { url = v.snapshot({background: 'white', scale: 1, supersample: 2}); } catch (e) { err = String(e); }
                    gl.getError = ge; gl.checkFramebufferStatus = cs;
                    return {url, err, W, H, scale: v.state.scale, ss: v.state.lastSupersample, failed: v.state.ssFailed || 0, cw: gl.canvas.width}; }""", inject)
                assert out["err"] is None and out["url"], out
                im = _png(out["url"])
                assert im.shape[:2] == (out["H"], out["W"]) and out["scale"] == 0 and out["ss"] == 1 and out["failed"] >= 1, (inject, out["scale"], out["ss"], im.shape)
                assert out["cw"] <= 1.5 * out["W"], out["cw"]            # (the canvas back at the view's size)
            ok = pg.evaluate("() => { const v = window.celerisView.viewer; const url = v.snapshot({background: 'white', scale: 1, supersample: 2}); return [v.state.lastSupersample, url.length > 100]; }")
            assert ok == [2, True], ok                                  # (no failure: 2x)
            # the 1x retry runs without the 2x model targets: freed before it (otherwise 150 MB held at 900 x 900)
            kept = pg.evaluate("""() => { const v = window.celerisView.viewer, mv = window.celerisView.model, gl = v.gl, W = gl.canvas.clientWidth, ge = gl.getError;
                const rel = v.state.releaseExportTargets; let seen = null;
                v.state.releaseExportTargets = () => { rel(); seen = mv.stats.targets; };
                gl.getError = function () { return gl.canvas.width > 1.5 * W ? gl.OUT_OF_MEMORY : ge.call(gl); };
                try { v.snapshot({background: 'white', scale: 1, supersample: 2}); } finally { gl.getError = ge; v.state.releaseExportTargets = rel; }
                return {seen, W}; }""")
            assert kept["seen"] is not None and all(t[0] <= 1.5 * kept["W"] for t in kept["seen"]), kept
            # traced: 2x with N / 4 samples a sub-pixel; then an injected failure -> 1x, N samples
            pg.evaluate("() => window.celerisView.viewer.setGraphics({raytrace: 'progressive', rtSamples: 8})")
            pg.wait_for_function("() => !window.celerisView.viewer.raytrace.preparing", timeout=240000)
            pg.wait_for_timeout(1500)        # (the model's BVH is made once it rests 250 ms: its redraw would cancel an export)
            tr = pg.evaluate("""async () => { const v = window.celerisView.viewer; const url = await v.snapshotAsync({background: 'white', scale: 1, samples: 8, supersample: 2});
                return {e: v.raytrace.lastExport, W: v.gl.canvas.clientWidth, H: v.gl.canvas.clientHeight, url, scale: v.state.scale}; }""")
            assert tr["e"]["supersample"] == 2 and tr["e"]["subSamples"] == 2 and tr["e"]["samples"] == 8 and tr["scale"] == 0, tr["e"]
            assert _png(tr["url"]).shape[:2] == (tr["H"], tr["W"])
            # (an allocation that fails: the 2x buffers - the tracer's sums, the model's targets - incomplete)
            tf = pg.evaluate("""async () => { const v = window.celerisView.viewer, gl = v.gl, W = gl.canvas.clientWidth, cs = gl.checkFramebufferStatus;
                gl.checkFramebufferStatus = function (t) { return gl.canvas.width > 1.5 * W ? 0 : cs.call(gl, t); };
                let url = null, err = null; try { url = await v.snapshotAsync({background: 'white', scale: 1, samples: 4, supersample: 2}); } catch (e) { err = String(e); }
                gl.checkFramebufferStatus = cs; return {url, err, e: v.raytrace.lastExport, scale: v.state.scale, W, H: gl.canvas.clientHeight, reason: v.raytrace.reason}; }""")
            assert tf["err"] is None and tf["e"]["supersample"] == 1 and tf["e"]["samples"] == 4 and tf["scale"] == 0, (tf["err"], tf["e"], tf["scale"])
            assert "could not be allocated" not in (tf["reason"] or ""), tf["reason"]      # (tracing still on for the view)
            assert _png(tf["url"]).shape[:2] == (tf["H"], tf["W"])
            b.close()
    finally:
        rd.close()
    assert not errs, errs


def test_label_key_is_free_in_the_model_editor():
    """The Labels key is Shift + V - Shift + L is the model editor's Build tree (glycans), which it takes in the
    capture phase; the editor's Shift actions and Exemplar's keys leave V free, and the key card lists it."""
    web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
    vol = volumejs.source()
    assert "e.key !== 'V' && e.key !== 'v'" in vol
    ed = open(os.path.join(web, "modeledit.js"), encoding="utf-8").read()
    i = ed.index("return S ? {"); j = ed.index(": {r: () => refineAt(0)", i)
    shift_actions = ed[i:j]
    import re
    keys = set(re.findall(r"[{,\s]([a-zA-Z]):\s*\(", shift_actions))
    assert "v" not in keys and "l" in keys, keys
    assert "['Shift+V', 'labels shown / hidden" in ed
    ex = open(os.path.join(web, "exemplar.js"), encoding="utf-8").read()
    assert "e.key === 'V'" not in ex and "e.shiftKey && e.key === 'V'" not in ex


def test_lighting_loop_reads_have_explicit_lod():
    """The lighting pass's shadow reads sit in loops (64 directions, a 3 x 3 filter): explicit LOD (textureLod),
    never an implicit-derivative texture() - D3D11 back ends unroll or refuse those (the Edge freeze)."""
    web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
    src = jsparts.source("modelview.js")
    i = src.index("const FS_MSL = `"); j = src.index("`;", i)
    body = src[i:j]
    assert "texture(" not in body and body.count("textureLod(") >= 3


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_view_image_encoded_at_once_while_the_view_redraws(tmp_path):
    """Exemplar's Image (Shift+P, modeledit #mzimg -> modelview snapshotPng): the PNG is encoded in the click's own task.
    Before, canvas.toBlob's encoding waited behind every frame the page kept drawing (the WebGL copy in the 2D canvas is
    read lazily): an Exemplar page that keeps redrawing gave no download for 21 s at 1174 x 915 on SwiftShader (the page
    check's 15 s timeout). Here, with the view redrawn every frame, snapshotPng returns the PNG in the same task (no
    callback a later frame can hold up), a picture of the drawn model; and the bar's handler uses it, not toBlob."""
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    from test_viewer_focus_labels import _helices_pdb as upright
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    upright(os.path.join(prj.root, "models", "up.pdb"))
    base = rd.serve(prj.root)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 1000, "height": 750})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(300000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.add_init_script("window.celerisModelLighting = 'on';")
            pg.goto(rd._page_url(base, prj.root, bare=True))
            sp = {"version": 2, "objects": [{"model": {"path": "models/up.pdb"}, "style": "cartoon"}], "render_mode": "crisp",
                  "graphics": {"raytrace": "off"}, "background": "white"}
            pg.evaluate("async s => await window.celerisView.apply(s)", sp)
            r = pg.evaluate("""async () => { const v = window.celerisView.viewer, mv = window.celerisView.model, wait = ms => new Promise(r => setTimeout(r, ms));
                await wait(1000); let on = true; const loop = () => { if (!on) return; v.redraw(); requestAnimationFrame(loop); }; loop(); await wait(500);
                const out = {};
                const t0 = performance.now(), im = mv.snapshotPng();       // (synchronous: the Blob is there in this task)
                out.sync = im.blob instanceof Blob && im.blob.size > 0; out.ms = performance.now() - t0;
                on = false;
                out.sig = Array.from(new Uint8Array(await im.blob.slice(0, 8).arrayBuffer())); out.size = [im.width, im.height, im.blob.size];
                const bm = await createImageBitmap(im.blob), c = document.createElement('canvas'); c.width = bm.width; c.height = bm.height;
                const g = c.getContext('2d'); g.drawImage(bm, 0, 0); const d = g.getImageData(0, 0, c.width, c.height).data;
                let ink = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] < 600) ink++;
                out.ink = ink / (d.length / 4); return out; }""")
            b.close()
    finally:
        rd.close()
    assert not errs, errs
    assert r["sync"] and r["sig"] == [137, 80, 78, 71, 13, 10, 26, 10] and r["size"][0] > 500 and r["size"][2] > 5000, r
    assert r["ink"] > 0.01, r                                  # (the model, not an empty frame)
    ed = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web", "modeledit.js"), encoding="utf-8").read()
    i = ed.index("Q('#mzimg').onclick"); j = ed.index("};", i)
    assert "ov.snapshotPng()" in ed[i:j] and ".toBlob(" not in ed[i:j]
