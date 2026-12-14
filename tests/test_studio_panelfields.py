# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Studio's colour fields and label columns (every colour control opens a colour picker, e.g. 'background gradient'
under Effects; widened side panels show labels untruncated, not 'background gra…').
Browser (SwiftShader): every colour field shown in every tab - with a light, the depth and focus fog open - is an
enabled, visible input[type=color] with a #rrggbb value that a click at its centre reaches; one picked while its
setting is off (background gradient, a fog's own colour, a light by temperature) turns the setting on through its
command. Labels of the Graphics panel are never cut off: at the default width they wrap, with the right panel widened
by its handle they stand on one line, and the controls stay inside their rows at both widths."""
import pytest

from test_studio import _chromium
from test_studio_panelcmd import _server, IDLE, LOG, SPEC  # noqa: F401  (SPEC: the scene without the camera)

HEX = r"/^#[0-9a-f]{6}$/i"
# every shown colour field: scrolled to, then what a click at its centre would reach
FIELDS = """() => [...document.querySelectorAll('input[type=color]')].filter(e => e.offsetParent !== null).map(e => {
  e.scrollIntoView({block: 'center'});
  const r = e.getBoundingClientRect(), at = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
  return {name: e.id || e.getAttribute('aria-label') || e.className || e.outerHTML.slice(0, 80), w: r.width, h: r.height,
          disabled: e.disabled, value: e.value, attr: e.getAttribute('value'), reached: at === e}; })"""
PICK = """([sel, v]) => { const e = document.querySelector(sel); e.value = v;
  e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true})); }"""


def _check_fields(pg, where, seen):
    for f in pg.evaluate(FIELDS):
        assert f["w"] >= 10 and f["h"] >= 10, (where, f)
        assert not f["disabled"], (where, f)
        assert f["reached"], (where, f)
        assert pg.evaluate(f"(v) => {HEX}.test(v)", f["value"]), (where, f)
        if f["attr"] is not None:                   # (a value written into the page: one the field takes as it is)
            assert pg.evaluate(f"(v) => {HEX}.test(v)", f["attr"]), (where, f)
        seen.add(f["name"])


def _wait(pg):
    pg.wait_for_timeout(150)
    pg.wait_for_function(IDLE, timeout=180000)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_every_colour_field_opens_and_an_unset_one_sets_its_setting(tmp_path):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    prj, app, srv, th, port = _server(tmp_path)
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}"
    base = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp",
            "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}, {"map": {"path": "maps/blob.mrc"}, "level": 0.3}]}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1400, "height": 900})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(url)
            pg.wait_for_function("() => window.celerisStudio", timeout=60000)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", base)
            pg.wait_for_function(IDLE, timeout=180000)
            # a light, both fogs: their colour fields shown
            pg.evaluate("() => document.querySelector('.tabs button[data-t=\"gfx\"]').click()")
            pg.evaluate("() => document.querySelectorAll('#rctl details, #lightsbox details').forEach(d => d.open = true)")
            pg.evaluate("() => document.querySelector('#ladd').click()")
            _wait(pg)
            for line in ("fog depth", "fog focus /A:10-20"):
                pg.evaluate("async (l) => { await window.celerisStudio.command(l); }", line)
                _wait(pg)
            seen = set()
            for t in pg.evaluate("() => [...document.querySelectorAll('.tabs button')].map(b => b.dataset.t)"):
                pg.evaluate("(t) => document.querySelector('.tabs button[data-t=\"' + t + '\"]').click()", t)
                pg.evaluate("() => document.querySelectorAll('aside details').forEach(d => d.open = true)")
                pg.wait_for_timeout(300)
                _check_fields(pg, t, seen)
            for x in ("rc_", "lcol", "dfc", "ffc", "elcarbc", "selcol", "labc"):    # (the walk saw the fields of each kind)
                assert any(n.startswith(x) for n in seen), (x, sorted(seen))

            pg.evaluate("() => document.querySelector('.tabs button[data-t=\"gfx\"]').click()")
            pg.evaluate("() => document.querySelectorAll('#rctl details, #lightsbox details').forEach(d => d.open = true)")
            # background gradient off: its swatch picks a colour, and that turns the gradient on (one command)
            row = '#rctl .rc[data-k="bgGradient"]'
            assert not pg.evaluate(f"() => document.querySelector('{row} input[type=checkbox]').checked")
            n0 = len(pg.evaluate(LOG))
            pg.evaluate(PICK, [f"{row} input[type=color]", "#336699"])
            _wait(pg)
            assert pg.evaluate(LOG)[n0:] == ["graphics gradient #336699"]
            assert pg.evaluate("() => window.celerisStudio.spec().graphics.bgGradient") == "#336699"
            assert pg.evaluate(f"() => document.querySelector('{row} input[type=checkbox]').checked")
            # a fog's own colour, unset: picked = set
            n0 = len(pg.evaluate(LOG))
            pg.evaluate(PICK, ["#dfc", "#aabbcc"])
            _wait(pg)
            assert pg.evaluate(LOG)[n0:] == ["fog depth color #aabbcc"]
            assert pg.evaluate("() => window.celerisStudio.spec().depth_fog.color") == "#aabbcc"
            # a light by temperature: a colour picked replaces the temperature
            pg.evaluate("() => { const e = document.querySelector('#ltemp'); e.checked = true; e.dispatchEvent(new Event('change', {bubbles: true})); }")
            _wait(pg)
            lights = pg.evaluate("() => window.celerisStudio.spec().lights")
            assert lights[-1].get("temperature")
            assert not pg.evaluate("() => document.querySelector('#lcol').disabled")
            n0 = len(pg.evaluate(LOG))
            pg.evaluate(PICK, ["#lcol", "#ff8800"])
            _wait(pg)
            lines = pg.evaluate(LOG)[n0:]
            assert len(lines) == 1 and lines[0].endswith("color #ff8800"), lines
            L = pg.evaluate("() => window.celerisStudio.spec().lights")[-1]
            assert L["color"] == "#ff8800" and not L.get("temperature"), L
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


# the Graphics panel's labels: none cut off (overflow), and one line each where the panel is wide; controls inside rows
LABELS = """() => [...document.querySelectorAll('#rctl .rc:not(.wide)')].filter(r => r.offsetParent !== null).map(r => {
  const l = r.querySelector(':scope > label'), lr = l.getBoundingClientRect(), rr = r.getBoundingClientRect();
  const lines = (() => { const g = document.createRange(); g.selectNodeContents(l.firstChild); return new Set([...g.getClientRects()].map(x => Math.round(x.top))).size; })();
  const inner = [...r.children].map(c => c.getBoundingClientRect()).filter(b => b.width > 0);
  return {k: r.dataset.k, text: l.textContent, clipped: l.scrollWidth > l.clientWidth + 1 || getComputedStyle(l).textOverflow === 'ellipsis', lines,
          inside: inner.every(b => b.left >= rr.left - 1 && b.right <= rr.right + 1), lw: lr.width}; })"""


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_graphics_labels_use_the_panel_width(tmp_path):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    prj, app, srv, th, port = _server(tmp_path)
    url = f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}"
    base = {"version": viewspec.SPEC_VERSION, "render_mode": "crisp", "objects": [{"model": {"path": "models/bpti.pdb"}, "style": "cartoon"}]}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1400, "height": 900})
            pg.goto(url)
            pg.wait_for_function("() => window.celerisStudio", timeout=60000)
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }", base)
            pg.wait_for_function(IDLE, timeout=180000)
            pg.evaluate("() => document.querySelector('.tabs button[data-t=\"gfx\"]').click()")
            pg.evaluate("() => document.querySelectorAll('#rctl details').forEach(d => d.open = true)")
            pg.wait_for_timeout(200)
            right = "() => document.querySelector('aside.side.right').getBoundingClientRect().width"
            narrow = pg.evaluate(LABELS)
            w0 = pg.evaluate(right)
            assert narrow and w0 < 400
            for r in narrow:                              # (narrow: wrapped where needed, never cut off)
                assert not r["clipped"] and r["inside"], r
            assert any(r["lines"] > 1 for r in narrow)    # (the default width wraps some, e.g. environment strength)
            # the handle dragged: the panel 560 px wide
            z = pg.locator('.sizer[data-side="right"]').bounding_box()
            y = z["y"] + 200
            pg.mouse.move(z["x"] + z["width"] / 2, y)
            pg.mouse.down()
            pg.mouse.move(1400 - 560, y, steps=8)
            pg.mouse.up()
            pg.wait_for_timeout(400)
            assert pg.evaluate(right) > 500
            wide = pg.evaluate(LABELS)
            by = {r["k"]: r for r in wide}
            for r in wide:
                assert not r["clipped"] and r["inside"] and r["lines"] == 1, r
            g = by["bgGradient"]
            assert g["text"] == "background gradient" and g["lw"] > {r["k"]: r for r in narrow}["bgGradient"]["lw"]
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)
