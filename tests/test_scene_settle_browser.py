# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A page's own scene (modelview.js: the Studio, the standalone view, model pages) stays its own picture after the
map viewer's empty-space check (volume.js checkSkip), in headless Chromium on SwiftShader through the standalone view
page (a Studio scene of a model drawn as a cartoon, no map: its frame is a hidden molecular surface).

checkSkip draws the map alone, twice, to compare the frames with and without empty-space skipping. Run at the start of a
settle frame (draw(true): the same view once more), those test frames left the map alone in the scene target marked as
drawn at the current revision, and the settle frame kept it: the Studio showed its hidden molecular surface as a solid
blob in the map's colour instead of the chosen cartoon until the next change (on a software renderer and a GPU
alike). Skipped without playwright and its Chromium."""
import io
import math
import os

import numpy as np
import pytest


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def _helices_pdb(path, n=14):
    """Two ideal alpha helices along y (chains A, B) side by side, N, CA, C, O per residue."""
    lines, k = [], 1
    for ch, x0, z0 in (("A", -6.0, 6.0), ("B", 6.0, -6.0)):
        for i in range(n):
            a = math.radians(100.0 * i)
            for name, r, da, dz, el in (("N", 1.55, -28, -0.9, "N"), ("CA", 2.3, 0, 0.0, "C"), ("C", 1.65, 28, 0.9, "C"),
                                         ("O", 2.6, 40, 2.0, "O")):
                aa = a + math.radians(da)
                x, y, z = x0 + r * math.cos(aa), 1.5 * i + dz, z0 + r * math.sin(aa)
                lines.append(f"ATOM  {k:5d}  {name:<3s} ALA {ch}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {el}")
                k += 1
    open(path, "w", encoding="utf-8").write("\n".join(lines + ["END"]) + "\n")


def _shot(pg):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB"), float)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_settle_frame_after_the_skip_check_keeps_the_cartoon(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "models"))
    _helices_pdb(os.path.join(prj.root, "models", "helices.pdb"))
    base = rd.serve(prj.root)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 420, "height": 340})
        pg.set_default_timeout(240000)
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(rd._page_url(base, prj.root, bare=True))
        sp = {"version": 2, "objects": [{"model": {"path": "models/helices.pdb"}, "style": "cartoon", "color_by": "chain"}],
              "render_mode": "crisp", "graphics": {"raytrace": "off"}, "background": "white"}
        pg.evaluate("async s => await window.celerisView.apply(s)", sp)
        # a scene of the model alone: its frame is the hidden molecular surface; the view settled (its occupancy made)
        pg.wait_for_function("() => { const v = window.celerisView.viewer; return v && v.state.head && !v.state.oTimer"
                             " && v.state.oIso >= 0 && !v.state.raf; }")
        pg.wait_for_timeout(1500)
        hidden = pg.evaluate("() => window.celerisView.model.mapHidden")
        assert hidden is True
        before = _shot(pg)
        # the check once more, at the start of a settle frame: the full frame of a redraw passes it by (skipTest), the
        # settle frame after it (the next animation frame: drawAgain) runs it
        pg.evaluate("""() => new Promise(done => {
          const st = window.celerisView.viewer.state;
          st.skipTest = true; window.celerisView.viewer.redraw();
          requestAnimationFrame(() => { st.skipTest = false; st.skipChecked = false; st.skipTry = null;
            requestAnimationFrame(() => requestAnimationFrame(done)); });
        })""")
        pg.wait_for_timeout(1500)
        checked = pg.evaluate("() => window.celerisView.viewer.state.skipChecked")
        after = _shot(pg)
        b.close()
    assert checked is True                               # (the check ran)
    assert not errs, errs
    # the cartoon's chain colours on white, before and after: the picture did not turn into the surface's one colour
    chain = lambda im: int((np.abs(im[..., 0] - im[..., 2]) > 50).sum())     # noqa: E731
    assert chain(before) > 500, chain(before)
    assert chain(after) > 0.8 * chain(before), (chain(before), chain(after))
    assert np.abs(after - before).mean() < 3.0, np.abs(after - before).mean()
