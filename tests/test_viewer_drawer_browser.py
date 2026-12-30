# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D viewer's Rendering drawer and its one image export, in headless Chromium on SwiftShader (web/v3tools.js attach
on a page built like dash.js openViewer: the view, the side panel with the scientific controls and its Save image row).

- The drawer docks as a column between the view and the side panel: the view narrows, nothing of the drawer lies over
  the map, and the view is framed by its width when it is narrower than tall (volume.js homeDist), so the whole map
  stays in view; closed, the view has its width back. The drawer is at least 380 px wide; a viewer with less than 560 px
  of view left beside drawer and panel: the drawer takes the panel's place while open. Below 650 px of window the drawer is a row under the view. Dispose leaves the panel as it was.
- One export: the panel's Save image (no Export PNG in the drawer); its row stays at the panel's bottom edge while the
  panel (taller than the view) scrolls, the panel does not hand its scroll on to the page, and the button saves a PNG.
Skipped without playwright and its Chromium."""
import os

import numpy as np
import pytest

import volumejs

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def _payload(tmp_path):
    """A ball of 13 voxels' radius in a 64^3 box: the viewer's payload (gallery.volume_payload)."""
    from celeris import gallery
    from celeris.maputil import write_mrc
    n = 64
    z, y, x = np.indices((n, n, n), dtype=np.float32) - n // 2
    v = np.clip(13.0 - np.sqrt(x * x + y * y + z * z), 0, 1.5) / 1.5
    p = str(tmp_path / "ball.mrc")
    write_mrc(p, v.astype(np.float32), 1.0)
    return gallery.volume_payload(p, dust=False)


# the side panel as dash.js openViewer writes it (its rows, the tools' box and the Save image row), with filler rows so
# that it is taller than the view
PAGE = """<!doctype html><meta charset="utf-8"><style>{css}</style><body style="margin:0"><div id="main" style="padding:8px">
<div class="v3"><div style="position:relative"><canvas id="v3c"></canvas></div>
<div class="ctl"><div class="v3one"><label for="v3l">Threshold</label><input type="range" id="v3l"></div>
{filler}<div id="v3tools" class="v3tools"></div>
<div class="row" style="flex-wrap:nowrap"><button id="v3s">Save image</button><select id="v3sb"><option value="shown">as shown</option>
<option value="white">white</option><option value="transparent">transparent</option></select></div></div></div></div></body>"""


def _box(pg, sel):
    return pg.evaluate("s => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect();"
                       " return {x: r.left, y: r.top, w: r.width, h: r.height, r: r.right, b: r.bottom}; }", sel)


def framed_again(pg, home):
    """The view framed by its height (dist = home). The view's resize observer frames it when its size changes, and a
    browser delivers that at its next rendering step: on a hosted runner (software GL, a frame in flight) that is later than
    the layout the test has already measured, so the framing is waited for, then asserted exactly."""
    try:
        pg.wait_for_function("([h]) => Math.abs(V.state.dist - h) < 1e-6", arg=[home], timeout=10000)
    except Exception:                                   # noqa: BLE001 - say what the view looked like
        pass
    got = pg.evaluate("() => { const c = document.querySelector('#v3c'); return {dist: V.state.dist, zoomed: V.state.zoomed,"
                      " w: c.clientWidth, h: c.clientHeight}; }")
    assert abs(got["dist"] - home) < 1e-6, (got, home)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_drawer_docks_beside_the_view_and_one_save_image(tmp_path):
    from playwright.sync_api import sync_playwright
    css = open(os.path.join(WEB, "project.html"), encoding="utf-8").read().split("<style>", 1)[1].split("</style>", 1)[0]
    filler = "".join(f'<div class="v3one"><label>row {i}</label><select><option>a</option></select></div>' for i in range(14))
    html = PAGE.format(css=css, filler=filler)
    pay = _payload(tmp_path)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 1400, "height": 900}, accept_downloads=True)
        pg.set_default_timeout(120000)
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.route("http://drawer.test/", lambda r: r.fulfill(status=200, content_type="text/html", body=html))
        pg.route("http://drawer.test/ball.pay", lambda r: r.fulfill(status=200, content_type="application/octet-stream", body=pay))
        pg.goto("http://drawer.test/")
        for name in (*volumejs.PARTS, "v3geom.js", "v3tools.js"):
            pg.add_script_tag(content=open(os.path.join(WEB, name), encoding="utf-8").read())
        pg.evaluate("""async () => {
          window.V = CelerisVolume.create(document.querySelector('#v3c'));
          window.Tools = CelerisV3Tools.attach(V, {wrap: document.querySelector('#v3c').parentNode, panel: document.querySelector('#v3tools'),
            name: 'job_map', saveBg: () => document.querySelector('#v3sb').value});
          document.querySelector('#v3s').onclick = () => Tools.saveImage(document.querySelector('#v3sb').value, 'job_3d.png', document.querySelector('#v3s'));
          await V.load('http://drawer.test/ball.pay');
        }""")
        pg.wait_for_function("() => V.state.home > 0 && !V.state.raf")
        # one export: the panel's Save image; the drawer has none
        exports = pg.evaluate("() => [...document.querySelectorAll('button')].filter(x => /export png|save image/i.test(x.textContent)).map(x => x.id)")
        assert exports == ["v3s"], exports
        assert pg.locator("#v3figure-save").count() == 0
        assert pg.evaluate("() => !!document.querySelector('.ctl > .v3save #v3s')")
        wide, home = _box(pg, "#v3c"), pg.evaluate("() => V.state.home")
        framed_again(pg, home)                          # (a view wider than tall: framed by its height)
        drawer = pg.locator(".v3drawer")
        assert drawer.count() == 1 and not drawer.is_visible()
        # open: a column between the view and the panel, the view narrower, nothing over the map
        pg.locator(".v3visual-toggle").click()
        pg.wait_for_timeout(400)
        assert drawer.is_visible() and pg.evaluate("() => document.querySelector('.v3drawer').parentNode.classList.contains('v3')")
        cv, dr, ctl = _box(pg, "#v3c"), _box(pg, ".v3drawer"), _box(pg, ".v3 > .ctl")
        assert cv["r"] <= dr["x"] + 1 and dr["r"] <= ctl["x"] + 1, (cv, dr, ctl)
        assert cv["w"] < wide["w"] - 200 and dr["w"] >= 379 and cv["w"] >= 559, (cv, dr)
        assert abs(dr["h"] - cv["h"]) < 2 and abs(dr["y"] - cv["y"]) < 2
        hit = pg.evaluate("([x, y]) => !!document.elementFromPoint(x, y).closest('.v3drawer')", [cv["x"] + cv["w"] - 20, cv["y"] + cv["h"] / 2])
        assert not hit
        # a view narrower than tall: framed by its width (the map whole), until it is wider again
        assert cv["h"] > cv["w"]
        dist = pg.evaluate("() => V.state.dist")
        assert abs(dist - home * cv["h"] / cv["w"]) < 0.02 * dist, (dist, home, cv)
        # the panel: taller than the view, scrolls on its own; its Save image row at its bottom edge at any scroll
        sc = pg.evaluate("() => { const c = document.querySelector('.v3 > .ctl'); return {sh: c.scrollHeight, ch: c.clientHeight,"
                         " over: getComputedStyle(c).overscrollBehaviorY}; }")
        assert sc["sh"] > sc["ch"] + 100 and sc["over"] == "contain", sc
        for top in (0, 10 ** 6):
            pg.evaluate("t => { document.querySelector('.v3 > .ctl').scrollTop = t; }", top)
            pg.wait_for_timeout(100)
            row, ctl = _box(pg, ".v3save"), _box(pg, ".v3 > .ctl")
            assert abs(row["b"] - ctl["b"]) < 2 and row["y"] > ctl["y"], (top, row, ctl)
        # Save image saves a PNG, the note under it says so
        with pg.expect_download() as dl:
            pg.locator("#v3s").click()
        assert dl.value.suggested_filename == "job_3d.png"
        pg.wait_for_function("() => /saved/.test(document.querySelector('.v3save p').textContent)")
        # closed (Escape): the view's width back, framed by its height again
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(400)
        assert not drawer.is_visible() and abs(_box(pg, "#v3c")["w"] - wide["w"]) < 2
        framed_again(pg, home)
        # a viewer too narrow for the three side by side (under 560 px of view left): the drawer in the panel's place
        pg.set_viewport_size({"width": 900, "height": 900})
        pg.wait_for_timeout(300)
        pg.locator(".v3visual-toggle").click()
        pg.wait_for_timeout(400)
        cv, dr = _box(pg, "#v3c"), _box(pg, ".v3drawer")
        assert pg.evaluate("() => document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        assert not pg.locator(".v3 > .ctl").is_visible() and cv["w"] >= 300 and cv["r"] <= dr["x"] + 1, (cv, dr)
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(300)
        assert pg.locator(".v3 > .ctl").is_visible()
        # a narrow window: the drawer is a row under the view
        pg.set_viewport_size({"width": 600, "height": 900})
        pg.locator(".v3visual-toggle").click()
        pg.wait_for_timeout(400)
        cv, dr = _box(pg, "#v3c"), _box(pg, ".v3drawer")
        assert dr["y"] >= cv["b"] - 1 and abs(dr["w"] - cv["w"]) < 2, (cv, dr)
        # dispose: the panel's row as it was, no drawer, no classes left on the viewer
        left = pg.evaluate("() => { Tools.dispose(); const v = document.querySelector('.v3'); return {save: !!v.querySelector('.v3save'),"
                           " row: document.querySelector('#v3s').parentNode.parentNode.classList.contains('ctl'), drawer: !!v.querySelector('.v3drawer'),"
                           " cls: [...v.classList].filter(c => /rendering/.test(c))}; }")
        assert left == {"save": False, "row": True, "drawer": False, "cls": []}, left
        b.close()
    assert not errs, errs
