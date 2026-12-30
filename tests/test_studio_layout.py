# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio page's layout (web/studio.html): at 1024, 1600 and 2560 px no control lies over the picture (the view's
buttons and the selection / focus read-outs sit in a bar above it, the suggestions in one line under the command
input), every view button is on screen (the bar wraps, none is dropped), nothing in the side panels, the view's bar or
the command panel runs past its box, and the selection reads as a summary that opens to its residues."""
import pytest

pytest.importorskip("playwright.sync_api")

# What lies over the picture and what is cut off: controls (buttons, fields, menus, suggestion items) whose box meets the
# view's box; elements of a side panel / the view's bar / the command panel past their box's left or right edge, or
# past the edge of a box between them that cuts its content (overflow hidden: a box that scrolls sideways is not a cut);
# a panel that scrolls sideways; view buttons off the window. Notices (role note / status / alert: the software-renderer
# note, the toast) are messages with a dismiss button, not controls of the view, and are left out. Kept in step with the review harness's play (p0e).
LAYOUT = r"""() => {
  const R = e => e.getBoundingClientRect();
  const vis = e => { if (!e.isConnected || e.closest('[hidden]')) return false; const r = R(e); if (r.width < 1 || r.height < 1) return false;
    const cs = getComputedStyle(e); return cs.visibility !== 'hidden' && cs.display !== 'none'; };
  const name = e => e.id ? '#' + e.id : (e.tagName.toLowerCase() + (e.className && typeof e.className === 'string' ? '.' + e.className.trim().split(/\s+/).join('.') : '')) + (e.textContent ? ' "' + e.textContent.trim().slice(0, 24) + '"' : '');
  const view = R(document.querySelector('.view'));
  const over = [];
  for (const e of document.querySelectorAll('button, input, select, textarea, a[href], [role=option], [role=button]')) {
    if (!vis(e) || e.closest('.modal, [role=note], [role=status], [role=alert]')) continue;   // (notices: a message and its dismiss button)
    const r = R(e), ix = Math.min(r.right, view.right) - Math.max(r.left, view.left), iy = Math.min(r.bottom, view.bottom) - Math.max(r.top, view.top);
    if (ix > 0.5 && iy > 0.5) over.push(name(e));
  }
  const clipped = [], scrollx = [];
  for (const box of document.querySelectorAll('.side, .vbar, .cmd')) {
    if (!vis(box)) continue;
    if (box.scrollWidth > box.clientWidth + 1) scrollx.push(name(box) + ' ' + box.scrollWidth + '>' + box.clientWidth);
    for (const e of box.querySelectorAll('*')) {
      if (!vis(e) || e.tagName === 'OPTION' || e.tagName === 'CANVAS') continue;
      let cut = box, scrolls = false;
      for (let a = e.parentElement; a && a !== box; a = a.parentElement) {
        const ox = getComputedStyle(a).overflowX;
        if (ox === 'auto' || ox === 'scroll') { scrolls = true; break; }
        if ((ox === 'hidden' || ox === 'clip') && cut === box) cut = a;
      }
      if (scrolls) continue;
      const b = R(cut), l = b.left + cut.clientLeft, rr = l + cut.clientWidth, r = R(e);
      if (r.right > rr + 1 || r.left < l - 1) clipped.push(name(e) + ' in ' + name(cut) + ' ' + Math.round(r.left) + '-' + Math.round(r.right) + ' / ' + Math.round(l) + '-' + Math.round(rr));
    }
  }
  const tools = [...document.querySelectorAll('.vtools button')];
  const offscreen = tools.filter(e => { const r = R(e); return !vis(e) || r.right > innerWidth + 0.5 || r.left < -0.5 || r.bottom > innerHeight + 0.5; }).map(name);
  const sug = document.querySelector('#cmdsug'), sr = vis(sug) ? R(sug) : null, inp = R(document.querySelector('#cmd'));
  return {width: innerWidth, view: [Math.round(view.width), Math.round(view.height)], over, clipped: clipped.slice(0, 40), nclipped: clipped.length,
    scrollx, ntools: tools.length, offscreen, sug: sr ? {top: Math.round(sr.top), height: Math.round(sr.height), below_view: sr.top >= view.bottom - 0.5, below_input: sr.top >= inp.bottom - 0.5} : null};
}"""


def _serve(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from celeris import webapp
    from test_studio import _project
    prj = _project(tmp_path)
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    return prj, sock.getsockname()[1], srv


def test_nothing_over_the_picture_and_nothing_cut_off(tmp_path):
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    prj, port, srv = _serve(tmp_path)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1600, "height": 1000})
            pg.set_default_timeout(120000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            # the model's settings (its chain list) open in the left panel; a selection in chain A
            pg.click('#objs li[data-i="0"] .nm')
            pg.wait_for_selector('.stchains tr[data-ch="A"]')
            pg.evaluate("async () => { await window.celerisStudio.command('select /A'); }")
            pg.wait_for_function("() => !document.getElementById('selbar').hidden")
            n_a = pg.evaluate("() => window.celerisStudio.scene.trace.residues.chain0.filter(c => c === 'A').length")
            assert pg.text_content("#seltext") == f"{n_a} residues in chain A"
            # the suggestions: not opened by the focus (after a command), opened by typing and by Tab on an empty line
            pg.click("#cmd")
            assert pg.evaluate("() => document.getElementById('cmdsug').hidden")
            pg.keyboard.press("Tab")
            pg.wait_for_function("() => !document.getElementById('cmdsug').hidden")
            pg.keyboard.press("Escape")
            assert pg.evaluate("() => document.getElementById('cmdsug').hidden")
            pg.keyboard.type("color ")
            pg.wait_for_function("() => !document.getElementById('cmdsug').hidden")
            for w, h in ((1024, 700), (1600, 1000), (2560, 1440)):
                pg.set_viewport_size({"width": w, "height": h})
                pg.wait_for_timeout(300)
                for tab in pg.evaluate("() => [...document.querySelectorAll('.tabs button')].map(b => b.dataset.t)"):
                    pg.click(f'.tabs button[data-t="{tab}"]')
                    pg.focus("#cmd")                  # (the line opens again on typing: the click on a tab closed it)
                    pg.keyboard.type(" ")
                    pg.keyboard.press("Backspace")
                    pg.wait_for_function("() => !document.getElementById('cmdsug').hidden")
                    got = pg.evaluate(LAYOUT)
                    assert not got["over"], (w, tab, got)
                    assert not got["nclipped"] and not got["scrollx"], (w, tab, got)
                    assert got["ntools"] == 10 and not got["offscreen"], (w, tab, got)
                    assert got["sug"] and got["sug"]["height"] <= 26 and got["sug"]["below_view"] and got["sug"]["below_input"], (w, tab, got)
            # the selection tab's read-out: a summary line that opens to the counts and the residues; the bar's read-out
            # goes there
            pg.set_viewport_size({"width": 1600, "height": 1000})
            pg.click('.tabs button[data-t="gfx"]')
            pg.click("#seltext")
            assert pg.evaluate("() => document.querySelector('.tabs button[data-t=\"sel\"]').classList.contains('on')")
            pg.wait_for_function("() => document.getElementById('seldet').open && document.getElementById('sellist').textContent.length > 0")
            assert pg.text_content("#sellist").startswith("A:")
            assert pg.text_content("#selsum").startswith(f"{n_a} residues in chain A")
            pg.click("#selclr")
            pg.wait_for_function("() => document.getElementById('selbar').hidden && !document.getElementById('seldet').open")
            # a selection or a focus coming and going never changes the picture's size (the bar's height is the buttons')
            size = "() => { const r = document.querySelector('.view').getBoundingClientRect(); return [r.width, r.height]; }"
            for w, h in ((1024, 700), (1100, 760), (1600, 1000)):
                pg.set_viewport_size({"width": w, "height": h})
                pg.wait_for_timeout(200)
                s0 = pg.evaluate(size)
                pg.evaluate("async () => { await window.celerisStudio.command('select /A'); }")
                pg.wait_for_function("() => !document.getElementById('selbar').hidden")
                pg.evaluate("() => window.celerisStudio.scene.model.focus(0, {animate: false})")
                pg.wait_for_function("() => !document.getElementById('focuschip').hidden")
                assert pg.evaluate(size) == s0, (w, s0, pg.evaluate(size))
                pg.evaluate("async () => { await window.celerisStudio.command('focus off'); await window.celerisStudio.command('select clear'); }")
                pg.wait_for_function("() => document.getElementById('selbar').hidden && document.getElementById('focuschip').hidden")
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
