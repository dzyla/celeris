# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The map viewer on a 3D refinement's job page, its side panel (the map controls) and its Rendering drawer, in headless
Chromium on SwiftShader against a dashboard on a temporary project (CPU, ~2-3 min). Every view starts with the map loaded
(framed, no failed map request).

- 1366 x 768 and 1920 x 1080: no button or select in the drawer (also its rows shown only while another setting is on)
  or the panel is cut - scrollWidth <= clientWidth, and a select as wide as its longest option -, nothing outside its
  column, the columns scroll, the panel's last row clear of its sticky Save image row; the drawer >= 380 px and in the
  panel's place (a job page with its Checks column).
- Rendering open through 2560 -> 1600 -> 950 (Learn open, a 320 px job list) -> 1920, Maximize / Restore, the panel's
  separator moved with the keyboard, and Esc: the Rendering button, the drawer's x and the panel's controls stay whole
  in the window and in every ancestor that clips (a viewer too narrow for view and drawer stacks them); the separator
  re-runs the rule; a panel control with the keyboard focus hands it to the drawer while the panel is away, and gets it
  back after Esc. Each of these alone too (the sequence stops at the first): 950 px with Learn stacked, the separator's
  End, a grip height (420 px) with stacked rows at 950 and 600 px, the focus at 2560 -> 1600; focus typed into Find a
  job stays there; End with Rendering closed never stacks the separator away; a classification's height and a 375 px
  window yield to stacked rows. No page error, console error or ResizeObserver loop anywhere. Every page waits for
  the dashboard's start (job types, value sources, the first page) before it opens a job.

    CELERIS_DEVICE=cpu pytest -q tests/test_render_panel_layout_browser.py
Skipped without playwright and its Chromium."""
import os
import socket
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]

# every visible button / select of the drawer and the panel that is cut, and every control outside its column
MEASURE = """() => {
  const vis = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden'; };
  const name = e => (e.id || e.getAttribute('aria-label') || (e.textContent || '').trim().slice(0, 40));
  const cut = [], out = [], cols = {};
  for (const sel of ['.v3drawer-body', '.v3 > .ctl']) for (const root of document.querySelectorAll(sel)) {
    if (!vis(root)) continue;
    const cs = getComputedStyle(root), rr = root.getBoundingClientRect();
    cols[sel] = {w: rr.width, sh: root.scrollHeight, ch: root.clientHeight, oy: cs.overflowY};
    for (const e of root.querySelectorAll('button, select')) {
      if (!vis(e)) continue;
      if (e.scrollWidth > e.clientWidth + 1) cut.push([sel, name(e), e.scrollWidth, e.clientWidth]);
      if (e.tagName === 'SELECT') {          // (a select's scrollWidth never says that its text is cut: its own width
        const c = e.cloneNode(true);         //  at width auto, that of its longest option, does)
        c.removeAttribute('id');
        c.style.cssText = 'position:absolute;visibility:hidden;left:0;top:0;width:auto;min-width:0;max-width:none;flex:none';
        e.parentNode.appendChild(c);
        const need = c.getBoundingClientRect().width; c.remove();
        if (need > e.getBoundingClientRect().width + 1) cut.push([sel, name(e), Math.round(need), Math.round(e.getBoundingClientRect().width)]);
      }
    }
    for (const e of root.querySelectorAll('button, select, input, label, output')) {
      if (!vis(e)) continue;
      const r = e.getBoundingClientRect();
      if (r.right > rr.right + 1 || r.left < rr.left - 1) out.push([sel, name(e), Math.round(r.left), Math.round(r.right), Math.round(rr.left), Math.round(rr.right)]);
    }
  }
  return {cut, out, cols};
}"""

# what cuts an element: brought into view (every scroller), then its box against the window and against every ancestor
# that clips it (overflow other than visible; an absolute box only from its containing block up, a fixed one by none)
WHOLE = """sel => {
  const e = document.querySelector(sel);
  if (!e) return ['missing'];
  e.scrollIntoView({block: 'center', inline: 'nearest', behavior: 'instant'});   // (centre: clear of sticky headers)
  const r = e.getBoundingClientRect(), bad = [];
  if (r.width < 4 || r.height < 4) bad.push(['empty', r.width, r.height]);
  if (r.left < -0.5 || r.top < -0.5 || r.right > innerWidth + 0.5 || r.bottom > innerHeight + 0.5)
    bad.push(['window', Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom), innerWidth, innerHeight]);
  const t = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);   // (not under another element)
  if (!t || !(t === e || e.contains(t))) bad.push(['covered by', t ? t.tagName + '.' + String(t.className).slice(0, 60) : 'nothing']);
  let pos = getComputedStyle(e).position;
  for (let a = e.parentElement; a && a !== document.documentElement && pos !== 'fixed'; a = a.parentElement) {
    const cs = getComputedStyle(a), block = cs.position !== 'static';
    const skip = pos === 'absolute' && !block;          // (between an absolute box and its containing block: no clip)
    if (block || pos !== 'absolute') pos = cs.position === 'fixed' ? 'fixed' : cs.position === 'absolute' ? 'absolute' : 'static';
    if (skip || (cs.overflowX === 'visible' && cs.overflowY === 'visible')) continue;
    const q = a.getBoundingClientRect();
    if (r.left < q.left - 0.5 || r.right > q.right + 0.5 || r.top < q.top - 0.5 || r.bottom > q.bottom + 0.5)
      bad.push(['clipped by', String(a.className || a.tagName), Math.round(q.left), Math.round(q.top), Math.round(q.right), Math.round(q.bottom),
                Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)]);
  }
  return bad;
}"""

# the map loaded and framed in the viewer, its panel and drawer made
LOADED = ("() => !!document.querySelector('.v3 > .ctl .v3save') && !!document.querySelector('.v3drawer')"
          " && !!document.querySelector('#v3c') && CelerisVolume.viewers().some(v => v.state && v.state.home > 0)")


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=ARGS).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.fixture(scope="module")
def dash(tmp_path_factory):
    if not _chromium():
        pytest.skip("needs playwright and its Chromium")
    from playwright.sync_api import sync_playwright
    from test_dashboard_nav import _project
    tmp = tmp_path_factory.mktemp("renderui")
    root = str(tmp / "prj")
    _project(root)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                             "--workdir", str(tmp / "w")], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Celeris dashboard on" in line:
            break
    time.sleep(1.0)
    pw = sync_playwright().start()
    b = pw.chromium.launch(args=ARGS)
    try:
        yield dict(browser=b, port=port, root=root)
    finally:
        b.close(); pw.stop(); proc.terminate()


def _page(dash, w, h):
    """The dashboard at w x h, its start over: jobs, job types and value sources in, the first page drawn (a job page
    opened before that is drawn again by it, its 3D view back to the picture: a known
    issue of the first page's redraw)."""
    from urllib.parse import quote
    pg = dash["browser"].new_page(viewport={"width": w, "height": h})
    pg.set_default_timeout(240000)                      # (SwiftShader: the first view's shaders take a while)
    errs, failed = [], []
    # every page error, console error and error event without an error object ("ResizeObserver loop completed with
    # undelivered notifications" is one) fails the test
    pg.add_init_script("addEventListener('error', e => { if (!e.error) console.error('window error: ' + e.message); })")
    pg.on("pageerror", lambda e: errs.append(f"{e}\n{e.stack or ''}"))
    pg.on("console", lambda m: errs.append(f"console {m.type}: {m.text}")
          if m.type == "error" or "ResizeObserver" in m.text else None)
    pg.on("response", lambda r: failed.append((r.status, r.url)) if "/api/project/volume" in r.url and r.status >= 400 else None)
    pg.on("requestfailed", lambda r: failed.append(("failed", r.url)) if "/api/project/volume" in r.url else None)
    with pg.expect_response(lambda r: "/api/project/value_sources" in r.url):
        pg.goto(f"http://127.0.0.1:{dash['port']}/project?project={quote(dash['root'])}", wait_until="domcontentloaded")
    pg.wait_for_function("typeof jobs !== 'undefined' && jobs.length > 0 && PROJECT && Object.keys(types).length > 0"
                         " && !!document.querySelector('#homeoverview')")   # (the first page: the project's home)
    pg.evaluate("clearTimeout(pollTimer)")              # (no list poll drawing the job page again under the test)
    return pg, errs, failed


def _viewer(pg, failed):
    """The newest refinement's page with its map loaded in the 3D viewer."""
    from playwright.sync_api import TimeoutError as Late
    job = pg.evaluate("() => jobs.filter(j => j.type === 'Refine3D').map(j => j.name).sort().pop()")
    # (under 900 px of window the job list is folded away: the page opened as its rows open it)
    click = (lambda: pg.click(f'.rail [data-n="{job}"]')) if pg.viewport_size["width"] > 900 else \
        (lambda: pg.evaluate("n => showJob(n)", job))
    click()
    try:
        pg.wait_for_selector("#v3open", timeout=60000)
    except Late:                                        # (the job list's click, once more: said in the log)
        print(f"the job page of {job} did not open in 60 s: the job list's click again", flush=True)
        click()
        pg.wait_for_selector("#v3open")
    pg.click("#v3open")
    pg.wait_for_function(LOADED)
    assert not failed, failed
    pg.evaluate("() => { window.__v3c = document.querySelector('#v3c'); }")


def _whole(pg, *sels):
    for sel in sels:
        bad = pg.evaluate(WHOLE, sel)
        assert not bad, f"{sel} at {pg.viewport_size}: {bad}"


def _rows_in_box(pg, h):
    """The view's row `h` px high, the drawer (when shown) and the panel inside the viewer's box, below the view."""
    g = pg.evaluate("""() => { const b = e => e && e.getBoundingClientRect(), v3 = document.querySelector('.v3');
      const view = b(v3.firstElementChild), dr = document.querySelector('.v3drawer'), ctl = b(v3.querySelector(':scope > .ctl'));
      const d = dr && !dr.hidden ? b(dr) : null;
      return {box: b(v3).bottom, view: view.height, viewBottom: view.bottom, drTop: d && d.top, drBottom: d && d.bottom,
              ctlTop: ctl.top, ctlBottom: ctl.bottom}; }""")
    assert h is None or abs(g["view"] - h) < 2, g
    assert g["ctlTop"] >= g["viewBottom"] - 1 and g["ctlBottom"] <= g["box"] + 1, g
    if g["drTop"] is not None:
        assert g["drTop"] >= g["viewBottom"] - 1 and g["drBottom"] <= g["box"] + 1, g


def _wait_cls(pg, c, on=True):
    """The layout class on (off) - decided in the frame after a resize: waited for, 15 s at most."""
    pg.wait_for_function("([c, on]) => document.querySelector('.v3').classList.contains(c) === on", arg=[c, on], timeout=15000)
    pg.wait_for_timeout(200)


def _cls(pg):
    return pg.evaluate("() => [...document.querySelector('.v3').classList].filter(c => /rendering|maxim|stacked/.test(c))")


def _check(pg, where):
    m = pg.evaluate(MEASURE)
    assert not m["cut"], (where, m["cut"])
    assert not m["out"], (where, m["out"])
    for sel, c in m["cols"].items():
        assert c["oy"] in ("auto", "scroll"), (where, sel, c)  # a column longer than the view scrolls
    return m


@pytest.mark.parametrize("w,h", [(1366, 768), (1920, 1080)])
def test_render_panel_and_map_controls_are_not_cut(dash, w, h):
    pg, errs, failed = _page(dash, w, h)
    try:
        _viewer(pg, failed)
        # the panel alone (drawer closed): nothing cut; scrolled to its end, its last row clear of the Save image row
        m = _check(pg, "panel")
        assert ".v3 > .ctl" in m["cols"]
        pg.evaluate("() => { const c = document.querySelector('.v3 > .ctl'); c.scrollTop = c.scrollHeight; }")
        pg.wait_for_timeout(200)
        last = pg.evaluate("""() => { const c = document.querySelector('.v3 > .ctl'), save = c.querySelector(':scope > .v3save');
          const rows = [...c.querySelectorAll('button, select, input')].filter(e => !save.contains(e) && e.getBoundingClientRect().height > 0);
          return {bottom: Math.max(...rows.map(e => e.getBoundingClientRect().bottom)), save: save.getBoundingClientRect().top}; }""")
        assert last["bottom"] <= last["save"] + 1, last
        # the drawer open, every section shown (its pane drawn): nothing cut, the drawer wide enough
        pg.click(".v3visual-toggle")
        pg.wait_for_selector(".v3drawer", state="visible")
        tabs = pg.evaluate("() => [...document.querySelectorAll('.v3drawer [data-render-tab]')].filter(b => b.offsetWidth).map(b => b.dataset.renderTab)")
        assert set(tabs) == {"appearance", "depth", "rendering"}, tabs
        for t in tabs:
            pg.click(f".v3drawer [data-render-tab='{t}']")
            pg.wait_for_selector(f".v3drawer [data-render-pane='{t}']", state="visible")
            assert pg.evaluate("t => document.querySelector(`.v3drawer [data-render-pane='${t}']`).getBoundingClientRect().height", t) > 40
            m = _check(pg, f"drawer {t}")
            assert m["cols"][".v3drawer-body"]["w"] >= 379, m["cols"]
            # the rows shown only while another setting is on (ray tracing's, the cloud's, the haze's, outlines', ...)
            n = pg.evaluate("() => { const d = [...document.querySelectorAll('.v3drawer .v3dep[hidden]')]; d.forEach(e => { e.hidden = false; e.dataset.shown = '1'; }); return d.length; }")
            _check(pg, f"drawer {t}, every row shown ({n})")
            pg.evaluate("() => document.querySelectorAll('.v3drawer .v3dep[data-shown]').forEach(e => { e.hidden = true; delete e.dataset.shown; })")
        # a job page with its Checks column: the drawer in the panel's place at both widths (four columns were cramped)
        _wait_cls(pg, "v3-rendering-narrow")
        _whole(pg, ".v3visual-toggle", ".v3drawer-close")
        assert pg.evaluate("() => document.querySelector('#v3c').getBoundingClientRect().width") >= 300
        assert pg.evaluate("() => window.__v3c.isConnected")
        assert not errs, errs
    finally:
        pg.close()


def test_rendering_open_through_resizes_maximize_separator_and_esc(dash):
    pg, errs, failed = _page(dash, 2560, 1300)
    try:
        _viewer(pg, failed)
        pg.click(".v3visual-toggle")
        pg.wait_for_selector(".v3drawer", state="visible")
        # 2560: view, drawer and panel side by side
        assert not {"v3-rendering-narrow", "v3-stacked"} & set(_cls(pg)), _cls(pg)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        # 1600 with the threshold focused: the panel goes, the focus to the drawer; Esc: the panel back, the focus too
        pg.focus("#v3l")
        pg.set_viewport_size({"width": 1600, "height": 900})
        pg.wait_for_function("() => document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => !!document.activeElement.closest('.v3drawer')"), \
            pg.evaluate("() => document.activeElement.outerHTML.slice(0, 80)")
        _whole(pg, ".v3visual-toggle", ".v3drawer-close")
        pg.keyboard.press("Escape")
        pg.wait_for_selector(".v3drawer", state="hidden")
        assert pg.evaluate("() => document.activeElement.id") == "v3l"
        _whole(pg, ".v3visual-toggle", "#v3l", "#v3s")
        # 950 with Learn open and a 320 px job list (a viewer of about 335 px): view, drawer and panel stacked, all whole
        pg.click(".v3visual-toggle")
        pg.wait_for_selector(".v3drawer", state="visible")
        pg.evaluate("""async () => { railUser = 320; applyRail(); await api('/api/project/learn', {on: true, folded: false});
          await CelerisLearn.refresh(); }""")
        pg.set_viewport_size({"width": 950, "height": 900})
        pg.wait_for_function("() => document.querySelector('.wrap').classList.contains('learnon')"
                             " && document.querySelector('.v3').classList.contains('v3-stacked')")
        pg.wait_for_timeout(400)
        geo = pg.evaluate("""() => { const b = s => document.querySelector(s).getBoundingClientRect();
          return {v3: b('.v3').width, view: b('#v3c').width, drawer: b('.v3drawer').width, learn: b('.learn').width,
                  rail: b('.rail').width}; }""")
        assert geo["view"] >= geo["v3"] - 2 and abs(geo["drawer"] - geo["v3"]) < 3 and geo["learn"] > 200, geo
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        # a height set with the view's grip (420 px): the view's row when the rows stack, the drawer and the panel below
        # it inside the viewer's box (a box of that height cut both off)
        pg.evaluate("() => { const g = document.querySelector('.v3'); g.style.setProperty('--v3-user-h', '420px'); g.classList.add('v3sized'); }")
        pg.wait_for_timeout(300)
        _rows_in_box(pg, 420)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        pg.evaluate("""async () => { await api('/api/project/learn', {on: false}); await CelerisLearn.refresh();
          railUser = 0; try { localStorage.removeItem('celeris-rail-w'); } catch (e) {} applyRail(); }""")
        # the same under 650 px of window (the rows stack there by the window's width), drawer open and closed
        pg.set_viewport_size({"width": 600, "height": 900})
        # (under 900 px the job list is a drawer of its own that slides away: waited until it is off the page)
        pg.wait_for_function("""() => { const r = document.querySelector('.rail'); const b = r.getBoundingClientRect();
          return b.right <= 1 || getComputedStyle(r).visibility === 'hidden'; }""", timeout=15000)
        pg.wait_for_timeout(300)
        _rows_in_box(pg, 420)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        pg.click(".v3drawer-close")
        pg.wait_for_selector(".v3drawer", state="hidden")
        assert pg.evaluate("() => document.activeElement.classList.contains('v3visual-toggle')")
        pg.wait_for_timeout(300)
        _rows_in_box(pg, 420)
        _whole(pg, ".v3visual-toggle", "#v3l", "#v3s")
        pg.evaluate("() => { const g = document.querySelector('.v3'); g.style.removeProperty('--v3-user-h'); g.classList.remove('v3sized'); }")
        pg.click(".v3visual-toggle")
        pg.wait_for_selector(".v3drawer", state="visible")
        # 1920: the drawer in the panel's place
        pg.set_viewport_size({"width": 1920, "height": 1080})
        pg.wait_for_function("() => !document.querySelector('.wrap').classList.contains('learnon')"
                             " && document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close")
        # Maximize (the whole window: side by side again) and Restore
        pg.click(".v3maximize")
        pg.wait_for_function("() => document.querySelector('.v3').classList.contains('v3maximized')"
                             " && !document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s", ".v3maximize")
        pg.click(".v3maximize")
        pg.wait_for_function("() => !document.querySelector('.v3').classList.contains('v3maximized')"
                             " && document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close")
        # the panel's separator with the keyboard (2300: side by side; End widens the panel to 600 px): the rule runs
        # again - the drawer in the panel's place, the separator's focus to the drawer, back on Esc
        pg.set_viewport_size({"width": 2300, "height": 1200})
        pg.wait_for_function("() => !document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        pg.focus(".v3 > .v3resizer")
        pg.keyboard.press("End")
        pg.wait_for_function("() => document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => !!document.activeElement.closest('.v3drawer')")
        view = pg.evaluate("() => document.querySelector('#v3c').getBoundingClientRect().width")
        assert view >= 560, view
        _whole(pg, ".v3visual-toggle", ".v3drawer-close")
        pg.keyboard.press("Escape")
        pg.wait_for_selector(".v3drawer", state="hidden")
        assert pg.evaluate("() => document.activeElement.classList.contains('v3resizer')")
        pg.keyboard.press("Home")                       # (the panel's width as it was, for the next tests)
        _whole(pg, ".v3visual-toggle", "#v3l", "#v3s")
        assert pg.evaluate("() => window.__v3c.isConnected") and not failed, failed
        assert not errs, errs
    finally:
        _learn(pg, False)                               # (kept by the project: never left to the next tests)
        pg.close()


def _drawer_open(pg):
    pg.click(".v3visual-toggle")
    pg.wait_for_selector(".v3drawer", state="visible")
    pg.wait_for_timeout(300)


def _learn(pg, on):
    """Learn open with a 320 px job list, or closed with the list's own width."""
    if on:
        pg.evaluate("""async () => { railUser = 320; applyRail(); await api('/api/project/learn', {on: true, folded: false});
          await CelerisLearn.refresh(); }""")
    else:
        pg.evaluate("""async () => { await api('/api/project/learn', {on: false}); await CelerisLearn.refresh();
          railUser = 0; try { localStorage.removeItem('celeris-rail-w'); } catch (e) {} applyRail(); }""")


# each finding alone (the sequence above stops at the first)

def test_a_viewer_too_narrow_for_view_and_drawer_stacks_them(dash):
    pg, errs, failed = _page(dash, 950, 900)
    try:
        _learn(pg, True)
        _viewer(pg, failed)
        # drawer closed: the view above the panel (the panel's 340 px left the view 0 of 335 px, Rendering under the list)
        _wait_cls(pg, "v3-stacked")
        _whole(pg, ".v3visual-toggle", "#v3l", "#v3s")
        _check(pg, "950 stacked, panel")
        _drawer_open(pg)
        pg.wait_for_timeout(400)
        _wait_cls(pg, "v3-stacked")
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        for t in ("appearance", "depth", "rendering"):  # (nothing cut in a drawer as narrow as the viewer)
            pg.click(f".v3drawer [data-render-tab='{t}']")
            pg.wait_for_selector(f".v3drawer [data-render-pane='{t}']", state="visible")
            pg.evaluate("() => document.querySelectorAll('.v3drawer .v3dep[hidden]').forEach(e => { e.hidden = false; e.dataset.shown = '1'; })")
            _check(pg, f"950 stacked, drawer {t}")
            pg.evaluate("() => document.querySelectorAll('.v3drawer .v3dep[data-shown]').forEach(e => { e.hidden = true; delete e.dataset.shown; })")
        assert pg.evaluate("() => document.querySelector('#v3c').getBoundingClientRect().width") >= 300
        pg.keyboard.press("Escape")                     # (Esc closes it from the view)
        pg.wait_for_selector(".v3drawer", state="hidden")
        assert not errs, errs
    finally:
        _learn(pg, False)
        pg.close()


def test_the_separator_runs_the_rule_again(dash):
    pg, errs, failed = _page(dash, 2300, 1200)
    try:
        _viewer(pg, failed)
        _drawer_open(pg)
        assert "v3-rendering-narrow" not in _cls(pg), _cls(pg)
        pg.focus(".v3 > .v3resizer")
        pg.keyboard.press("End")                        # (the panel 600 px: under 560 px of view left)
        _wait_cls(pg, "v3-rendering-narrow")
        assert pg.evaluate("() => document.querySelector('#v3c').getBoundingClientRect().width") >= 560
        pg.keyboard.press("Escape")
        pg.wait_for_selector(".v3drawer", state="hidden")
        pg.focus(".v3 > .v3resizer")
        pg.keyboard.press("Home")
        assert not errs, errs
    finally:
        pg.close()


@pytest.mark.parametrize("w", [950, 600])
def test_a_set_height_with_stacked_rows_keeps_drawer_and_panel_in_the_box(dash, w):
    pg, errs, failed = _page(dash, w, 900)
    try:
        if w == 950:
            _learn(pg, True)
        _viewer(pg, failed)
        pg.evaluate("() => { const g = document.querySelector('.v3'); g.style.setProperty('--v3-user-h', '420px'); g.classList.add('v3sized'); }")
        _drawer_open(pg)
        _rows_in_box(pg, 420)
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        assert not errs, errs
    finally:
        if w == 950:
            _learn(pg, False)
        pg.close()


def test_the_focus_of_a_hidden_panel_control_goes_to_the_drawer_and_back(dash):
    pg, errs, failed = _page(dash, 2560, 1300)
    try:
        _viewer(pg, failed)
        _drawer_open(pg)
        pg.focus("#v3l")
        pg.set_viewport_size({"width": 1600, "height": 900})
        pg.wait_for_function("() => document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => !!document.activeElement.closest('.v3drawer')")
        pg.keyboard.press("Escape")
        pg.wait_for_selector(".v3drawer", state="hidden")
        assert pg.evaluate("() => document.activeElement.id") == "v3l"
        assert not errs, errs
    finally:
        pg.close()


def test_focus_typed_elsewhere_is_never_taken_back(dash):
    pg, errs, failed = _page(dash, 2560, 1300)
    try:
        _viewer(pg, failed)
        _drawer_open(pg)
        pg.focus("#v3l")
        pg.set_viewport_size({"width": 1600, "height": 900})
        pg.wait_for_function("() => document.querySelector('.v3').classList.contains('v3-rendering-narrow')")
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => !!document.activeElement.closest('.v3drawer')")
        pg.click("#q")
        pg.keyboard.type("ref")
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => document.activeElement.id") == "q", pg.evaluate("() => document.activeElement.outerHTML.slice(0, 80)")
        assert not errs, errs
    finally:
        pg.close()


def test_the_separator_never_stacks_away_its_own_focus(dash):
    pg, errs, failed = _page(dash, 1366, 900)
    try:
        _learn(pg, True)                                # (a viewer of about 780 px)
        _viewer(pg, failed)                             # (Rendering closed)
        assert "v3-stacked" not in _cls(pg), _cls(pg)
        assert pg.evaluate("() => document.querySelector('.v3').clientWidth") < 900
        pg.focus(".v3 > .v3resizer")
        pg.keyboard.press("End")
        pg.wait_for_timeout(800)
        assert "v3-stacked" not in _cls(pg), _cls(pg)
        assert pg.evaluate("() => document.activeElement.classList.contains('v3resizer')"), \
            pg.evaluate("() => [document.activeElement.outerHTML.slice(0, 120), document.querySelector('.v3').className, document.querySelector('.v3').clientWidth, getComputedStyle(document.querySelector('.v3 > .v3resizer')).display]")
        _whole(pg, ".v3 > .v3resizer", ".v3visual-toggle", "#v3l")
        pg.keyboard.press("Home")
        pg.wait_for_timeout(300)
        assert pg.evaluate("() => document.querySelector('.v3 > .v3resizer').getAttribute('aria-valuenow')") == "320"
        assert not errs, errs
    finally:
        _learn(pg, False)
        pg.close()


def test_a_classification_height_yields_to_stacked_rows(dash):
    pg, errs, failed = _page(dash, 950, 900)
    try:
        _learn(pg, True)
        _viewer(pg, failed)
        pg.evaluate("() => document.querySelector('.v3').classList.add('classes')")   # (a multi-class map's view)
        _drawer_open(pg)
        pg.wait_for_timeout(300)
        _wait_cls(pg, "v3-stacked")
        _rows_in_box(pg, None)
        # drawer and panel each as tall as their own rules let them (60 / 72 % of the window, or their content), not
        # squeezed into the classification's fixed height under the view
        sq = pg.evaluate("""() => ['.v3 > .v3drawer', '.v3 > .ctl'].map(s => { const e = document.querySelector(s);
          const cap = parseFloat(getComputedStyle(e).maxHeight) || 1e9; const kids = [...e.children].filter(c => !c.hidden).reduce((t, c) => t + c.scrollHeight, 0);
          return [s, e.offsetHeight, Math.min(Math.max(e.scrollHeight, kids), cap)]; })""")
        for sel, h, want in sq:
            assert h >= want - 2, sq
        _whole(pg, ".v3visual-toggle", ".v3drawer-close", "#v3l", "#v3s")
        assert not errs, errs
    finally:
        _learn(pg, False)
        pg.close()


def test_a_phone_width_drawer_cuts_no_select(dash):
    pg, errs, failed = _page(dash, 375, 800)
    try:
        _viewer(pg, failed)
        _drawer_open(pg)
        for t in ("appearance", "depth", "rendering"):
            pg.click(f".v3drawer [data-render-tab='{t}']")
            pg.wait_for_selector(f".v3drawer [data-render-pane='{t}']", state="visible")
            _check(pg, f"375 drawer {t}")
        _whole(pg, ".v3visual-toggle", ".v3drawer-close")
        assert not errs, errs
    finally:
        pg.close()
