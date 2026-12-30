# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio page's handling (web/studio.html + studio.js; docs/studio.md), in a browser with SwiftShader: the keyboard
focus kept on a panel's control through the change it makes (the panels are drawn again from the scene) and the side
columns' scroll kept; the ten tool tabs in two rows; an export at twice the view from the view's Save PNG; the
Interfaces tab finding the interfaces when it opens; the ligand site's list following the selected ligand.
The session these come from: scripts/studio_session.py."""
import os
import shutil
import socket
import threading
import time

import pytest

DATA = os.path.join(os.path.dirname(__file__), "data")
IDLE = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"


def _chromium():
    from test_studio import _chromium as ok
    return ok()


pytestmark = pytest.mark.skipif(shutil.which("node") is None or not _chromium(), reason="needs node, playwright and its Chromium")


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """(page, open(model path), project root) on a view-only server of a project with a two-chain model and a map."""
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    tmp = tmp_path_factory.mktemp("ux")
    prj = _project(tmp)
    app = webapp.create(str(tmp / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1280, "height": 800}, accept_downloads=True)
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))

        def open_(path):
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load={path}")
            settle(pg)
        open_("models/pair.pdb")
        yield pg, open_, prj.root
        assert not errs, errs
        b.close()
    srv.should_exit = True
    th.join(timeout=10)


def settle(pg):
    pg.wait_for_timeout(150)
    pg.wait_for_function(IDLE, timeout=180000)


def test_panel_control_keeps_focus_and_scroll(studio):
    """A panel's control keeps the keyboard through the change it makes (the model's style chosen from its menu), and
    the left column keeps its scroll through a change made further down it."""
    pg, _, _ = studio
    pg.click('#objs li[data-i="0"] .nm')
    pg.focus("#ostyle")
    pg.select_option("#ostyle", "sticks")
    settle(pg)
    assert pg.evaluate("() => window.celerisStudio.spec().objects[0].style") == "sticks"
    assert pg.evaluate("() => document.activeElement && document.activeElement.id") == "ostyle"
    pg.set_viewport_size({"width": 1280, "height": 420})
    pg.evaluate("() => { const s = document.querySelector('.side'); s.scrollTop = s.scrollHeight; }")
    top = pg.evaluate("() => document.querySelector('.side').scrollTop")
    assert top > 50
    pg.evaluate("() => window.celerisStudio.command('color #1 bychain')")
    settle(pg)
    assert abs(pg.evaluate("() => document.querySelector('.side').scrollTop") - top) <= 1
    pg.set_viewport_size({"width": 1280, "height": 800})


def test_tool_tabs_in_two_rows(studio):
    """The ten tool tabs fit in two rows of the right column (three before: four columns), each name whole."""
    pg, _, _ = studio
    pg.set_viewport_size({"width": 1280, "height": 800})
    tops = pg.evaluate("() => [...document.querySelectorAll('.tabs button')].map(b => Math.round(b.getBoundingClientRect().top))")
    assert len(tops) == 10 and len(set(tops)) == 2, tops
    assert pg.evaluate("() => [...document.querySelectorAll('.tabs button')].every(b => b.scrollWidth <= b.clientWidth + 1)")
    assert pg.evaluate("() => document.querySelector('.tabs button[data-t=\"scn\"]').textContent") == "Scenes"


def test_export_twice_the_view_from_the_toolbar(studio):
    """The Export panel's "2 x the view" gives twice the view's pixels, and the view's Save PNG downloads a PNG of that
    size without the panel open."""
    import struct
    pg, _, _ = studio
    pg.click('[data-t="exp"]')
    pg.select_option("#rsize", "view:2")
    vw, vh = pg.evaluate("() => { const v = document.querySelector('#vp'); return [v.clientWidth, v.clientHeight]; }")
    assert (int(pg.input_value("#rw")), int(pg.input_value("#rh"))) == (2 * vw, 2 * vh)
    pg.click('[data-t="gfx"]')
    with pg.expect_download(timeout=180000) as dl:
        pg.click("#vsave")
    with open(dl.value.path(), "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", head[16:24]) == (2 * vw, 2 * vh)
    settle(pg)


def test_interfaces_found_when_the_tab_opens(studio):
    """The Interfaces tab finds the model's interfaces when it opens (no Find click): the A - B interface listed."""
    pg, _, _ = studio
    pg.click('[data-t="ifc"]')
    pg.wait_for_selector("#iflist tr.click", timeout=180000)
    rows = pg.inner_text("#iflist")
    assert "A" in rows and "B" in rows


def test_ligand_list_follows_the_selection(studio):
    """With two ligands of one size, the ligand site's list shows the larger-or-first one until a ligand is selected;
    then it shows the selected one (Show the ligand site draws that)."""
    pg, open_, root = studio
    with open(os.path.join(DATA, "frag_atp_site.pdb"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    atp = [ln for ln in lines if ln.startswith("HETATM") and ln[17:20] == "ATP"]
    copy = [ln[:22] + "%4d" % 900 + ln[26:30] + "%8.3f" % (float(ln[30:38]) + 40.0) + ln[38:] for ln in atp]
    body = [ln for ln in lines if not ln.startswith(("END", "MASTER", "CONECT"))]
    with open(os.path.join(root, "models", "two_atp.pdb"), "w", encoding="utf-8") as f:
        f.write("\n".join(body + copy + ["END"]) + "\n")
    open_("models/two_atp.pdb")
    pg.click('[data-t="sel"]')
    opts = pg.evaluate("() => [...document.querySelectorAll('#lslig option')].map(o => o.value)")
    assert opts == ["/E:355", "/E:900"], opts
    assert pg.input_value("#lslig") == "/E:355"
    pg.evaluate("() => window.celerisStudio.command('select /E:900')")
    settle(pg)
    assert pg.input_value("#lslig") == "/E:900"



def test_an_export_keeps_the_view_by_default(studio):
    """A new scene's export is the view as shown (Fit the models to the picture off); fitting is asked for (fit true).
    Before, the panel's default framed every drawn model, so a close-up made in the view was lost in the export."""
    import base64
    import io
    import numpy as np
    from PIL import Image
    pg, open_, _ = studio
    open_("models/pair.pdb")
    assert pg.evaluate("() => document.querySelector('#rfit').checked") is False
    pg.evaluate("() => window.celerisStudio.scene.viewer.setDist(window.celerisStudio.scene.viewer.state.dist * 2.5)")
    settle(pg)

    def width(url):
        im = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA"))
        xs = np.nonzero(im[..., 3] > 0)[1]
        return (xs.max() - xs.min() + 1) / im.shape[1]
    pg.evaluate("() => { const e = document.querySelector('#rexbg'); e.value = 'transparent'; }")
    shown = width(pg.evaluate("async () => await window.celerisStudio.exportTab({download: false})"))
    fitted = width(pg.evaluate("async () => await window.celerisStudio.exportPng({width: 600, height: 400, background: 'transparent', download: false, fit: true})"))
    assert pg.evaluate("() => !window.celerisStudio.spec().export.fit")
    assert shown < 0.7 * fitted, (shown, fitted)
