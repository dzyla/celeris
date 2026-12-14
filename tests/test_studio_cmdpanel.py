# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's command panel (web/studio.js cmdPanel, studio.html #cmdpanel) and the Open card's EMDB maps, on the page
(SwiftShader): the log has a fixed height from the start - lines coming in scroll inside it and never change the view's
size -, its top edge drags its height (kept in this browser), L collapses it to the input line, Shift+L makes it large
(half the page), × closes it and the view's Log button or / bring it back. An EMDB id typed lists the entry's maps (the
route mocked: no network) and the ones ticked are fetched with `open EMD-N map ...`."""
import json

import pytest


def test_command_panel_and_emdb_maps(tmp_path):
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    view_h = "() => document.querySelector('.view').getBoundingClientRect().height"
    log_h = "() => document.getElementById('cmdlog').getBoundingClientRect().height"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            # a fixed size from the start: many lines later the log and the view have the sizes they had
            v0, l0 = pg.evaluate(view_h), pg.evaluate(log_h)
            assert 60 < l0 < 140, l0
            for k in range(25):
                pg.evaluate(f"() => window.celerisStudio.command('help').catch(() => {{}})")
            pg.evaluate("() => new Promise(r => setTimeout(r, 200))")
            assert abs(pg.evaluate(view_h) - v0) < 1 and abs(pg.evaluate(log_h) - l0) < 1
            sc = pg.evaluate("() => { const L = document.getElementById('cmdlog'); return [L.scrollHeight > L.clientHeight + 50, Math.abs(L.scrollTop + L.clientHeight - L.scrollHeight) < 4]; }")
            assert sc == [True, True], sc                      # (it scrolls inside its box, the last line in sight)
            # the top edge dragged 80 px up: the log 80 px taller, the view 80 px shorter; kept on reload
            z = pg.locator("#cmdpanel .cmdsizer").bounding_box()
            x, y = z["x"] + 200, z["y"] + z["height"] / 2
            pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x, y - 40); pg.mouse.move(x, y - 80); pg.mouse.up()
            l1, v1 = pg.evaluate(log_h), pg.evaluate(view_h)
            assert abs(l1 - l0 - 80) < 3 and abs(v0 - v1 - 80) < 3, (l0, l1, v0, v1)
            pg.reload(); pg.wait_for_function(idle, timeout=120000)
            assert abs(pg.evaluate(log_h) - l1) < 2
            # L: the input line alone (the view taller); L again: the log back; Shift+L: large, about half the page
            pg.locator("body").press("l")
            assert pg.get_attribute("#cmdpanel", "data-mode") == "collapsed" and pg.evaluate(log_h) == 0
            assert pg.evaluate(view_h) > v1 + 60 and pg.is_visible("#cmd")
            pg.locator("body").press("l")
            assert pg.get_attribute("#cmdpanel", "data-mode") == "normal" and abs(pg.evaluate(log_h) - l1) < 2
            pg.locator("body").press("Shift+L")
            big = pg.evaluate(log_h)
            assert pg.get_attribute("#cmdpanel", "data-mode") == "large" and 0.35 * 760 < big < 0.55 * 760, big
            pg.click("#cmdbig")
            assert pg.get_attribute("#cmdpanel", "data-mode") == "normal"
            # closed: none of it; the view's Log button brings it back; '/' too (the input line, focused)
            pg.click("#cmdx")
            assert not pg.is_visible("#cmdpanel") and pg.get_attribute("#vcmd", "aria-pressed") == "false"
            pg.click("#vcmd")
            assert pg.is_visible("#cmd") and pg.get_attribute("#vcmd", "aria-pressed") == "true"
            pg.click("#cmdx")
            pg.locator("body").press("/")                     # (the log with it: what runs is seen)
            assert pg.is_visible("#cmd") and pg.evaluate("() => document.activeElement.id") == "cmd"
            assert pg.get_attribute("#cmdpanel", "data-mode") == "normal"
            pg.evaluate("() => document.activeElement.blur()")
            # Shift+L from collapsed: large, then collapsed again (as before)
            pg.locator("body").press("l"); pg.locator("body").press("Shift+L")
            assert pg.get_attribute("#cmdpanel", "data-mode") == "large"
            pg.locator("body").press("Shift+L")
            assert pg.get_attribute("#cmdpanel", "data-mode") == "collapsed"
            pg.locator("body").press("l")
            assert pg.get_attribute("#cmdpanel", "data-mode") == "normal"
            pg.dblclick("#cmdpanel .cmdsizer")
            assert abs(pg.evaluate(log_h) - l0) < 2           # (double-click: the default height)
            # the Open card: an EMDB id lists its maps (mocked), the ticked ones are fetched by one command
            listing = {"emdb_id": "7770", "title": "beta-galactosidase", "files": [
                {"key": "primary", "kind": "primary", "n": 1, "name": "emd_7770.map.gz", "bytes": 73400320, "label": "the map"},
                {"key": "half1", "kind": "half", "n": 1, "name": "emd_7770_half_map_1.map.gz", "bytes": 74448896, "label": "half map #1"},
                {"key": "half2", "kind": "half", "n": 2, "name": "emd_7770_half_map_2.map.gz", "bytes": 74448896, "label": "half map #2"},
                {"key": "additional1", "kind": "additional", "n": 1, "name": "emd_7770_additional.map.gz", "bytes": 55574528, "label": "sharpened"},
                {"key": "mask1", "kind": "mask", "n": 1, "name": "emd_7770_msk_1.map", "bytes": 154140672, "label": ""}]}
            asked, fetched = [], []
            pg.route("**/api/project/studio/emdb_files*", lambda r: (asked.append(r.request.post_data_json), r.fulfill(status=200, content_type="application/json", body=json.dumps(listing)))[1])
            pg.route("**/api/project/studio/fetch*", lambda r: (fetched.append(r.request.post_data_json), r.fulfill(status=200, content_type="application/json", body=json.dumps({"objects": [], "notes": []})))[1])
            pg.fill("#fid", "EMD-7770")
            pg.wait_for_function("() => document.querySelectorAll('#femdb [data-k]').length === 5")
            rows = pg.evaluate("() => [...document.querySelectorAll('#femdb .emf')].map(e => [...e.querySelectorAll('span')].map(x => x.textContent.trim()).join('|'))")
            assert rows[0] == "Primary map|73 MB|the map" and rows[2] == "Half map 2|74 MB|half map #2" and rows[4] == "Mask 1|154 MB|", rows
            assert asked == [{"emdb": "7770"}] and pg.is_hidden("#fmaprow")
            assert pg.is_checked('#femdb [data-k="primary"]') and not pg.is_checked('#femdb [data-k="half1"]')
            pg.uncheck('#femdb [data-k="primary"]'); pg.check('#femdb [data-k="half2"]'); pg.check('#femdb [data-k="additional1"]')
            pg.click("#fetch")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .in')].some(e => e.textContent.includes('open EMD-7770 map half2 additional 1'))")
            try:
                pg.wait_for_function("() => document.getElementById('femdb').hidden", timeout=20000)
            except Exception:
                raise AssertionError(pg.evaluate("() => [document.getElementById('status').textContent, [...document.querySelectorAll('#cmdlog > *')].map(e => e.textContent).slice(-4), document.getElementById('femdb').innerHTML.slice(0, 200)]"))
            assert [(f.get("emdb"), f.get("emdb_file")) for f in fetched] == [("7770", "half2"), ("7770", "additional1")], fetched
            # the command alone does the same
            fetched.clear()
            pg.evaluate("() => window.celerisStudio.command('open EMD-7770 map mask 1')")
            assert [(f.get("emdb"), f.get("emdb_file")) for f in fetched] == [("7770", "mask1")], fetched
            # a PDB id: no list, the 'with the entry's map' box again
            pg.fill("#fid", "1BRS")
            assert pg.is_visible("#fmaprow") and pg.is_hidden("#femdb")
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
