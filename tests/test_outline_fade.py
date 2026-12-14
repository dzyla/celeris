# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Outlines fade as the surface they outline (volume.js FS_POST fadeOutline, modelview.js FS_COMP oaux): a model in
sticks with a residue in focus draws the residues about it as context, faded toward the background - their outlines go
the same way (otherwise faded residues keep full-strength dark lines and look like line drawings). With nothing faded (no focus, no depth cue) the composite writes no fades and the screen
pass is the one of before (sceneAuxOn false). In headless Chromium on SwiftShader through the standalone view page (a
Studio scene, Crisp). Skipped without playwright and its Chromium."""
import base64
import io
import os
import shutil

import numpy as np
import pytest

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

HERE = os.path.dirname(os.path.abspath(__file__))


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def _png(url):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)


def _grow(m, r):
    """The mask grown by r pixels (a square)."""
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _edges(on, off):
    """Outline pixels (where the picture with outlines differs from the one without) beside the focus's coloured
    sticks and beside the context's grey ones only, from the picture without outlines; their mean grey in the
    picture with outlines."""
    line = np.abs(on - off).sum(2) > 60
    sat = off.max(2) - off.min(2)
    lum = off.mean(2)
    focus = _grow(sat > 60, 4)
    context = _grow((sat < 25) & (lum < 240), 4)
    grey = on.mean(2)
    f, c = line & focus & ~context, line & context & ~focus
    return grey[f], grey[c], int(line.sum())


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_outlines_fade_with_the_context(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    shutil.copy(os.path.join(HERE, "data", "frag_bpti.pdb"), os.path.join(prj.root, "models", "m.pdb"))
    base = rd.serve(prj.root)
    W, H = 640, 480
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": W, "height": H})
            pg.add_init_script(TRACE_ON_SCREEN)
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(rd._page_url(base, prj.root, bare=True))
            sp = {"version": 2, "objects": [{"model": {"path": "models/m.pdb"}, "style": "sticks"}], "render_mode": "crisp",
                  "graphics": {"raytrace": "off", "outlineWidth": 2.8, "fog": 0}, "background": "white", "fog": 0,
                  "outlines": True}
            pg.evaluate("async s => await window.celerisView.apply(s)", sp)
            # the model in sticks (no per-residue representations: the residues about the focus in sticks, the rest context)
            pg.evaluate("""async () => { const v = window.celerisView, mv = v.model; v.viewer.orientation = [0, 0, 0, 1];
                mv.reps(null); mv.set({mode: 'sticks'}); await new Promise(r => setTimeout(r, 200)); }""")
            shot = "async () => (await window.celerisView.snapshotAsync({scale: 1, background: 'white', samples: 0, fit: false})).url"

            def pair():
                pg.evaluate("() => window.celerisView.viewer.setOutlines(true)")
                on = _png(pg.evaluate(shot))
                aux = pg.evaluate("() => window.celerisView.viewer.state.sceneAuxOn")
                pg.evaluate("() => window.celerisView.viewer.setOutlines(false)")
                off = _png(pg.evaluate(shot))
                pg.evaluate("() => window.celerisView.viewer.setOutlines(true)")
                return on, off, aux

            # 1. nothing faded: no fades written - the screen pass of before; outlines dark everywhere
            on0, off0, aux0 = pair()
            assert aux0 is False, aux0
            line0 = np.abs(on0 - off0).sum(2) > 60
            assert line0.sum() > 2000 and on0.mean(2)[line0].mean() < 110, (int(line0.sum()), on0.mean(2)[line0].mean())
            # 2. a residue in focus: the context's outlines lighter (toward the white background) than the focus's
            r = pg.evaluate("""async () => { const mv = window.celerisView.model, K = mv.trace.residues.key;
                const r = K.findIndex(k => String(k).startsWith('A:20:')); mv.focus(r, {span_a: 26, animate: false});
                await new Promise(q => setTimeout(q, 300)); return r; }""")
            assert r >= 0
            on1, off1, aux1 = pair()
            assert aux1 is True, aux1
            fg, cg, n = _edges(on1, off1)
            if os.environ.get("MQ_SAVE"):
                from PIL import Image
                for k, im in (("on", on1), ("off", off1), ("nofocus", on0)):
                    Image.fromarray(im.astype(np.uint8)).save(os.environ["MQ_SAVE"] + f"_{k}.png")
            assert len(fg) > 300 and len(cg) > 300, (len(fg), len(cg), n)
            assert cg.mean() > fg.mean() + 50 and cg.mean() > 150, (fg.mean(), cg.mean())
            # kept pixels (modelview FS_COMP(true), not under full lighting: a still view drawn again keeps the frame
            # before's pixels) keep their fades too: the scene's fades as those of a frame drawn in full
            aux = pg.evaluate("""async () => { const v = window.celerisView, gl = v.viewer.gl, st = v.viewer.state;
                const frame = () => new Promise(q => requestAnimationFrame(() => q()));
                const read = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo); gl.readBuffer(gl.COLOR_ATTACHMENT1);
                  const d = new Uint8Array(st.sw * st.shh * 4); gl.readPixels(0, 0, st.sw, st.shh, gl.RGBA, gl.UNSIGNED_BYTE, d);
                  gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.bindFramebuffer(gl.FRAMEBUFFER, null); return d; };
                v.viewer.setLighting('soft'); let k = 0;
                for (let i = 0; i < 8 && !k; i++) { v.model.redraw(); await frame(); await frame(); k = v.model.stats.kept_tiles; }
                // (cleared first: the kept frame writes every pixel's fade again)
                gl.bindFramebuffer(gl.FRAMEBUFFER, st.fbo); gl.drawBuffers([gl.NONE, gl.COLOR_ATTACHMENT1]);
                gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]); gl.drawBuffers([gl.COLOR_ATTACHMENT0]); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                v.model.redraw(); await frame(); await frame(); k = Math.min(k, v.model.stats.kept_tiles);
                const kept = read(), on = st.sceneAuxOn;
                v.model.keepPixels = false; await frame(); await frame();
                const full = read(), k2 = v.model.stats.kept_tiles; v.model.keepPixels = true;
                let diff = 0, faded = 0; for (let i = 0; i < full.length; i++) { diff = Math.max(diff, Math.abs(full[i] - kept[i])); if (full[i] > 0) faded++; }
                return {k, k2, on, diff, faded}; }""")
            assert aux["k"] > 0 and aux["k2"] == 0 and aux["on"] is True and aux["faded"] > 10000 and aux["diff"] <= 1, aux
            # 3. focus left: no fades again
            pg.evaluate("async () => { window.celerisView.model.unfocus(); await new Promise(q => setTimeout(q, 300)); }")
            on2, _, aux2 = pair()
            assert aux2 is False, aux2
            # 4. the focus fog (the screen pass's, about a residue): an outline takes the fog of the surface it outlines -
            # beside strongly fogged sticks the lines are light, not black
            pg.evaluate("async s => await window.celerisView.apply(s)", dict(sp, focus_fog={"select": "A:20", "radius": 3, "softness": 2, "strength": 0.95}))
            pg.evaluate("async () => { const v = window.celerisView, mv = v.model; v.viewer.orientation = [0, 0, 0, 1]; mv.reps(null); mv.set({mode: 'sticks'}); await new Promise(r => setTimeout(r, 300)); }")
            on3, off3, _ = pair()
            lum = off3.mean(2)
            line = np.abs(on3 - off3).sum(2) > 30
            fogged = _grow((lum > 200) & (lum < 250), 3) & ~_grow(lum < 170, 3)
            g = on3.mean(2)[line & fogged]
            if os.environ.get("MQ_SAVE"):
                from PIL import Image
                for k, im in (("fog_on", on3), ("fog_off", off3)):
                    Image.fromarray(im.astype(np.uint8)).save(os.environ["MQ_SAVE"] + f"_{k}.png")
            assert len(g) > 200 and g.mean() > 170, (len(g), g.mean() if len(g) else None)
            b.close()
    finally:
        rd.close()
    assert not errs, errs
