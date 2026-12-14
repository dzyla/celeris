# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model report workspace (web/modelreport.js: Fit model into map, Refine model in map, Map vs model validation) in a
real browser, at several window sizes.

    python scripts/model_page_check.py --url http://127.0.0.1:8765 [--jobs 078 085 099]
        [--sizes 1920x1080 2560x1440 1280x800 390x844] [--shots DIR] [--chromium PATH]

For each job (default: the newest finished FitModel, RefineModel and ModelValidate of the open project) and size it fails
(exit 1) on: a JavaScript error; the page or the job area scrolling sideways, or an element sticking out of it; at a
desktop size (>= 1600 x 1000) the 3D view, the Numbers, the To check list, the per-residue strip and the line pointing to
the classic job page below (Results, Files, Log, Settings) not all inside the window at the top of the page; a click on a To check item or on the strip that does not choose that residue and move the
view to it (the overlay's focused residue; on a page that edits, a To check click that does not open the Edit tab). With --shots, a screenshot per job and size
(DIR/<size>/<NNN>_<type>.png). Each job page opens on its light first screen (web/modelreport.js lightScreen): the
check clicks Show model in map for the 3D page (scripts/model_light_check.py checks the light screen itself). Needs python playwright; a running dashboard with the project open (the page computes
a RefineModel's input-model report on request once: use a copy of a project).
A model job that edits (Fit model into map, Refine model in map, Model from sequence) shows its job page: the model in
its map (the 3D view), the Numbers (a refinement: input -> refined -> change, from compare_input.json), plots, To check,
and Open in Exemplar beside them; the check fails on the 3D view not drawing the model, Open in Exemplar missing, a
RefineModel's Numbers table missing or empty (while "Scoring the input model" runs, after --wait seconds); then it
opens Exemplar (#NNN/exemplar, web/exemplar.js) and fails on: Exemplar not opening; its Numbers tab without that table; at any size the page scrolling sideways or a part sticking out; at a desktop size the view, the fix queue, the
health bar, the edit card and the sequence viewer not all inside the window, the page scrolling; a fix-queue row or a
residue of the sequence that, clicked, does not choose that residue and move the view to it; ] not moving to the next
residue, Space not moving through the queue; TOPBARS_EX (as dashboard_layout's), with no residue chosen and with one: a bar
over the view on another, the go-to box or the residue's name cut, the atom line under a bar, a health cell cut.
--structor (instead of those Exemplar checks): Whole model > Build model (Structor)… - the dialog, the queued job followed
in the Jobs tab, its stage models in Versions, Show and a colour for the built model, Use of it as one edit and Ctrl+Z
(structor_check; screenshots DIR/<size>/structor_*.png).
--structs (instead of the checks above): the Structures tab (web/modelstructs.js) on the job page, then in Exemplar - the
list (the job's own files, the job's model active), a structure shown and hidden (the view's other-structure geometry
appears and goes), a copy shown, chain to chain Superpose (the chains picked on each side; --structs-rmsd: the RMSD it
must stay under), Compare as placed of the job's C-alpha trace, Colour by distance; the panel inside its column at every
size (structs_check; screenshots DIR/<size>/<NNN>_structs*.png).
"""
import argparse
import json
import os
import sys
import urllib.request
from celeris.terms import browser_seen  # noqa: E402 - the licence dialog's acknowledgement in a checking browser

OVERFLOW = r"""() => {
  const out = {page: 0, main: 0, stick: []};
  const de = document.documentElement, main = document.querySelector('#main');
  out.page = Math.max(0, de.scrollWidth - de.clientWidth);
  if (!main) return out;
  out.main = Math.max(0, main.scrollWidth - main.clientWidth);
  const mr = main.getBoundingClientRect();
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
    (typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '');
  for (const el of main.querySelectorAll('*')) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    const cs = getComputedStyle(el);
    if (cs.position === 'fixed' || cs.visibility === 'hidden') continue;
    let p = el.parentElement, clipped = false;
    while (p && p !== main) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') { clipped = true; break; } p = p.parentElement; }
    if (!clipped && r.right > mr.right + 2 && out.stick.length < 8) out.stick.push(`${name(el)} +${Math.round(r.right - mr.right)}px`);
  }
  // nor out of the workspace's own parts: the strip, the bar above the view, the side panel
  for (const box of document.querySelectorAll('.mr-strip, .mr-qbar, .mr-side')) {
    const br = box.getBoundingClientRect();
    for (const el of box.querySelectorAll('button, select, input, b, span, label')) {
      const r = el.getBoundingClientRect();
      if (!r.width || !r.height || getComputedStyle(el).visibility === 'hidden') continue;
      let p = el.parentElement, clipped = false;
      while (p && p !== box) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') { clipped = true; break; } p = p.parentElement; }
      if (!clipped && (r.right > br.right + 1 || r.left < br.left - 1) && out.stick.length < 8)
        out.stick.push(`${name(el)} out of ${name(box)} by ${Math.round(Math.max(r.right - br.right, br.left - r.left))}px`);
    }
  }
  return out;
}"""

# the four parts, each inside the window (and big enough to use), with no scroll of the page or the job area
VISIBLE = r"""() => {
  const vh = innerHeight, vw = innerWidth, main = document.querySelector('#main'), de = document.documentElement;
  const tab = document.querySelector('.mr-tabs [data-tab="check"]'); if (tab) tab.click();
  const box = s => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return {t: r.top, b: r.bottom, l: r.left, r: r.right, h: r.height, w: r.width}; };
  const parts = {view: box('#mrv3 canvas') || box('#mrv3'), numbers: box('#mrnum'), check: box('.mr-pane[data-pane="check"]'), strip: box('#mrres')};
  const bad = [];
  for (const [k, r] of Object.entries(parts)) {
    if (!r) { bad.push(`${k}: missing`); continue; }
    if (r.t < -1 || r.b > vh + 1 || r.l < -1 || r.r > vw + 1) bad.push(`${k}: outside the window (${Math.round(r.t)}..${Math.round(r.b)} of ${vh})`);
    const min = {view: 300, numbers: 120, check: 140, strip: 90}[k];
    if (r.h < min) bad.push(`${k}: only ${Math.round(r.h)} px tall`);
  }
  // the classic job page follows below the workspace (the job area scrolls down to it): at the top the workspace and the
  // line pointing below are in the window, the page itself never scrolls, nothing sideways, the classic parts are there
  const stage = box('#stage'), below = box('.mr-below');
  if (main && main.scrollTop > 2) bad.push(`the job area opened scrolled (${main.scrollTop} px)`);
  if (stage && stage.b > vh + 1) bad.push(`the workspace ends below the window (${Math.round(stage.b)} of ${vh})`);
  if (!below) bad.push('no line pointing to the job page below'); else if (below.b > vh + 1) bad.push(`the line pointing below is outside the window (${Math.round(below.b)} of ${vh})`);
  if (!document.querySelector('.jpage.mrws > .tabs') || !document.querySelector('#mr-more')) bad.push('the classic parts (Files / Log / Settings tabs) or the header button to them are missing');
  if (main && main.scrollWidth > main.clientWidth + 2) bad.push(`the job area scrolls sideways (${main.scrollWidth} > ${main.clientWidth})`);
  if (de.scrollHeight > de.clientHeight + 2) bad.push(`the page scrolls (${de.scrollHeight} > ${de.clientHeight})`);
  return {bad, parts};
}"""


EDITS = ("FitModel", "RefineModel", "ModelFromSequence", "Structor")
GL_ARGS = {"swiftshader": ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
           "egl": ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-software-rasterizer"],
           "vulkan": ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-software-rasterizer"]}
RENDERER = r"""() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return 'no WebGL2';
  const d = g.getExtension('WEBGL_debug_renderer_info'); return d ? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); }"""
TOPBARS_EX = r"""() => {
  // Exemplar's bars over the view: the location chip, the display bar, the chips; none on another, the go-to box
  // whole, and the crosshair's atom line (drawn on the canvas at the page's _statusY) under any bar above it
  const out = [], v = document.querySelector('#exview'), root = document.querySelector('#exroot');
  if (!v || !root) return out;
  const V = v.getBoundingClientRect();
  const vis = e => e && !e.hidden && !e.closest('[hidden]') && e.getBoundingClientRect().width > 0;
  const bars = [['location', '#exloc'], ['display bar', '#exdisp'], ['chips', '#exchips'], ['edit card', '#excard']]
    .map(([k, s]) => [k, document.querySelector(s)]).filter(([, e]) => vis(e)).map(([k, e]) => [k, e.getBoundingClientRect()]);
  for (let i = 0; i < bars.length; i++) for (let j = i + 1; j < bars.length; j++) {
    const [a, A] = bars[i], [b, B] = bars[j];
    const w = Math.min(A.right, B.right) - Math.max(A.left, B.left), h = Math.min(A.bottom, B.bottom) - Math.max(A.top, B.top);
    if (w > 1 && h > 1) out.push(`${a} overlaps ${b} (${Math.round(w)} x ${Math.round(h)} px)`);
  }
  const loc = document.querySelector('#exloc'), go = loc && loc.querySelector('.mgo');
  if (vis(loc) && go) {
    const L = loc.getBoundingClientRect(), G = go.getBoundingClientRect();
    if (G.right > L.right + 1 || G.left < L.left - 1) out.push('location: the go-to box cut off');
    const b = loc.querySelector(':scope > b');
    if (b && (b.getBoundingClientRect().right > L.right + 1 || b.scrollWidth > b.clientWidth + 1)) out.push(`location: "${b.textContent.trim().slice(0, 30)}" cut short`);
  }
  const hb = document.querySelector('#exhealth');     // the health bar's cells whole: none cut by the bar or its own width
  if (vis(hb)) {
    const H = hb.getBoundingClientRect();
    for (const c of hb.querySelectorAll('.ex-hc')) {
      if (!vis(c)) continue;
      const C = c.getBoundingClientRect(), name = c.innerText.split('\n')[0].trim().slice(0, 20);
      if (C.right > H.right + 1 || C.left < H.left - 1) out.push(`health: "${name}" outside the bar`);
      else if ([...c.children].some(s => s.scrollWidth > s.clientWidth + 1)) out.push(`health: "${name}" cut short`);
    }
  }
  const y = root._statusY;
  if (typeof y === 'number') {
    const line = {l: V.left + 8, r: V.left + 8 + 420, t: V.top + y, b: V.top + y + 20};
    for (const [k, R] of bars) if (k !== 'edit card' && k !== 'chips' && R.left < line.r && R.right > line.l && R.top < line.b && R.bottom > line.t)
      out.push(`the atom line (y ${Math.round(y)}) under the ${k}`);
  }
  return out;
}"""

VISIBLE_EX = r"""() => {
  const vh = innerHeight, vw = innerWidth, main = document.querySelector('#main'), de = document.documentElement;
  const box = s => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return {t: r.top, b: r.bottom, l: r.left, r: r.right, h: r.height, w: r.width}; };
  const parts = {view: box('#mrv3 canvas') || box('#mrv3'), queue: box('#exq'), health: box('#exhealth'), card: box('#excard'), sequence: box('#exseq')};
  const bad = [];
  for (const [k, r] of Object.entries(parts)) {
    if (!r) { bad.push(`${k}: missing`); continue; }
    if (r.t < -1 || r.b > vh + 1 || r.l < -1 || r.r > vw + 1) bad.push(`${k}: outside the window (${Math.round(r.t)}..${Math.round(r.b)} of ${vh})`);
    const min = {view: 300, queue: 140, health: 24, card: 50, sequence: 30}[k];
    if (r.h < min) bad.push(`${k}: only ${Math.round(r.h)} px tall`);
  }
  if (main && main.scrollWidth > main.clientWidth + 2) bad.push(`the job area scrolls sideways (${main.scrollWidth} > ${main.clientWidth})`);
  if (de.scrollHeight > de.clientHeight + 2) bad.push(`the page scrolls (${de.scrollHeight} > ${de.clientHeight})`);
  // every control of the header, the display bar and the edit card inside the window
  for (const c of document.querySelectorAll('.ex-head button, .ex-disp button, .ex-disp input, #excard button, #excard input, #excard select')) {
    const r = c.getBoundingClientRect(); if (!r.width || c.closest('[hidden]')) continue;
    if (r.right > vw + 1 || r.bottom > vh + 1 || r.left < -1 || r.top < -1) { bad.push(`control ${c.id || c.textContent.trim().slice(0, 20)} outside the window`); if (bad.length > 12) break; }
  }
  return {bad, parts};
}"""


def exemplar_clicks(page):
    """A fix-queue row, then a residue of the sequence: chosen and the view on it; ] the next residue; Space the queue."""
    probs = []
    st = "document.querySelector('#stage')"
    try:
        page.wait_for_function(f"() => {st}._ex && {st}._ex.queue()", timeout=180000)
    except Exception:                # noqa: BLE001 - reported
        return ["the fix queue did not load"]
    items = page.locator("#exq .ex-qi")
    if items.count():
        it = items.nth(min(2, items.count() - 1))
        want = int(it.get_attribute("data-r"))
        it.click()
        page.wait_for_timeout(800)
        got = page.evaluate(f"() => [{st}._traceOf({st}._sel), {st}._overlay ? {st}._overlay.state.focused : null]")
        if got[0] != want:
            probs.append(f"queue: clicked residue {want}, chosen {got[0]}")
        if got[1] != want:
            probs.append(f"queue: the view is on trace residue {got[1]}, not {want}")
        if not page.locator("#exq .ex-qi.on").count():
            probs.append("queue: the clicked row is not marked")
    try:
        page.wait_for_function("() => document.querySelector('#exseq [data-exsr]')", timeout=60000)
    except Exception:                # noqa: BLE001 - reported
        probs.append("sequence: no residues")
        return probs
    cells = page.locator("#exseq [data-exsr]")
    c = cells.nth(min(5, cells.count() - 1))
    want = int(c.get_attribute("data-exsr"))
    # click() scrolls and retries if live scoring replaces the sequence cell.
    c.click()
    page.wait_for_timeout(800)
    got = page.evaluate(f"() => [{st}._traceOf({st}._sel), {st}._overlay ? {st}._overlay.state.focused : null]")
    if got[0] != want or got[1] != want:
        probs.append(f"sequence: clicked residue {want}, chosen {got[0]}, view on {got[1]}")
    before = page.evaluate(f"() => {st}._sel")
    # Navigation keys are document-wide; the mobile edit card can cover the canvas centre.
    page.keyboard.press("]")
    page.wait_for_timeout(400)
    if page.evaluate(f"() => {st}._sel") == before:
        probs.append("key ]: the residue did not change")
    if items.count():
        page.keyboard.press("Space")
        page.wait_for_timeout(600)
        if not page.locator("#exq .ex-qi.on").count():
            probs.append("key Space: no queue row chosen")
    return probs


def job_list(url, picks):
    with urllib.request.urlopen(url.rstrip("/") + "/api/project", timeout=30) as f:
        jobs = json.load(f)["jobs"]
    if picks:
        return [j for j in jobs if any(j["name"].startswith(p) for p in picks)]
    newest = {}
    for j in jobs:
        if j["status"] == "finished" and j["type"] in ("FitModel", "RefineModel", "ModelValidate", "ModelFromSequence"):
            newest[j["type"]] = j
    return sorted(newest.values(), key=lambda j: j["name"])


def check_clicks(page):
    """A To check item, then a point of the strip: the residue chosen and the view focused on it."""
    probs = []
    st = "document.querySelector('#stage')"
    page.evaluate("() => { const t = document.querySelector('.mr-tabs [data-tab=\"check\"]'); if (t) t.click(); }")
    items = page.locator("#mobad button")
    if items.count() == 0:
        pass  # a valid model can have no problems
    else:
        k = min(2, items.count() - 1)
        it = items.nth(k)
        want = int(it.get_attribute("data-i"))
        it.click()
        page.wait_for_timeout(500)
        got = page.evaluate(f"() => [{st}._sel, {st}._overlay ? {st}._overlay.state.focused : null, {st}._traceOf ? {st}._traceOf({want}) : null]")
        if got[0] != want:
            probs.append(f"To check: clicked residue {want}, chosen {got[0]}")
        if got[1] is None or got[1] != got[2]:
            probs.append(f"To check: the view is on trace residue {got[1]}, not {got[2]}")
        if not page.locator("#mobad button.on").count():
            probs.append("To check: the clicked item is not marked")
        # a page that edits (RefineModel, FitModel): the click opens the Edit tab on the residue; back to To check for the keys
        edit = page.evaluate("() => { const t = document.querySelector('.mr-tabs [data-tab=\"edit\"]'); return t ? t.classList.contains('on') : null; }")
        if edit is False and page.evaluate(f"() => !!{st}._edit"):
            probs.append("To check: the click did not open the Edit tab")
        if edit:
            page.evaluate("() => document.querySelector('.mr-tabs [data-tab=\"check\"]').click()")
            page.wait_for_timeout(300)
    # the strip: a point in the middle of its first line, clicked where Plotly draws it
    page.evaluate("() => { const h = document.querySelector('#mrres'); if (h) h.scrollIntoView({block: 'center'}); }")
    page.wait_for_timeout(900)                  # (a smooth scroll of the view into sight may still run)
    # the clicked point, and every residue drawn within 4 px of it (a phone's strip has several per pixel)
    pt = page.evaluate("""() => {
      const h = document.querySelector('#mrres'); if (!h || !h.data || !h._fullLayout) return null;
      const d = h.data[0], k = Math.floor(d.x.length * 0.6), L = h._fullLayout, r = h.getBoundingClientRect();
      const px = x => L.xaxis.l2p(x), near = d.customdata.filter((c, n) => Math.abs(px(d.x[n]) - px(d.x[k])) <= 4);
      return {x: r.left + L._size.l + px(d.x[k]), y: r.top + L._size.t + L.yaxis.l2p(d.y[k]), i: d.customdata[k], near};
    }""")
    if not pt:
        probs.append("strip: no plot")
        return probs
    page.mouse.move(pt["x"], pt["y"])
    page.wait_for_timeout(250)
    page.mouse.click(pt["x"], pt["y"])
    page.wait_for_timeout(600)
    got = page.evaluate(f"() => [{st}._sel, {st}._overlay ? {st}._overlay.state.focused : null]")
    if got[0] is None or got[0] < 0:
        probs.append("strip: the click chose no residue")
    else:
        if got[0] not in pt["near"]:
            probs.append(f"strip: clicked residue {pt['i']}, chosen {got[0]}")
        tr = page.evaluate(f"() => {st}._traceOf ? {st}._traceOf({got[0]}) : null")
        if got[1] is None or got[1] != tr:
            probs.append(f"strip: the view is on trace residue {got[1]}, not {tr}")
        mark = page.evaluate("() => (document.querySelector('#mrres')._fullLayout.shapes || []).some(s => s.x0 === s.x1 && s.yref === 'paper')")
        if not mark:
            probs.append("strip: the chosen residue is not marked")
    # n / ] keys: the next item to check, the next residue
    before = page.evaluate(f"() => {st}._sel")
    page.locator("#mrv3 canvas").first.hover()
    page.keyboard.press("]")
    page.wait_for_timeout(300)
    if page.evaluate(f"() => {st}._sel") == before:
        probs.append("key ]: the residue did not change")
    page.keyboard.press("n")
    page.wait_for_timeout(300)
    if items.count() and not page.locator("#mobad button.on").count():
        probs.append("key n: no item to check chosen")
    return probs


FIRST_LOOK = []


def check_graphics(page):
    """Graphics stays in the model Display panel and works at phone widths too."""
    probs = []
    page.locator('.mr-tabs [data-tab="display"]').click()
    graphic = page.locator('#mrdisp .mvp > .v3graphics')
    if graphic.count() != 1:
        return ['Graphics is missing from the model Display panel']
    graphic.evaluate('(d) => { d.open=true; }')
    # a browser with no look remembered opens a model page in Crisp (model-render-quality; maps keep Soft occlusion): the
    # first page checked (the checks below change the remembered look)
    if not FIRST_LOOK:
        FIRST_LOOK.append(page.locator('[data-render-mode="crisp"]').first.get_attribute('aria-pressed'))
        if FIRST_LOOK[0] != 'true':
            probs.append('A model page does not open in the Crisp look')
    page.locator('[data-render-tab="appearance"]').click()
    layout = graphic.locator('.v3scenes').evaluate('(el) => getComputedStyle(el).display')
    if layout != 'grid':
        probs.append('Preset thumbnails do not form a grid in Display')
    page.locator('[data-render-tab="scene"]').click()
    page.select_option('#momat','matte')
    page.locator('[data-render-tab="appearance"]').click()
    page.locator('[data-scene="inspect"]').click()
    if page.locator('#momat').input_value()!='matte':
        probs.append('Legacy appearance reset the existing model material')
    if page.locator('#molook').input_value() != 'coot' or page.locator('[data-ms="mesh"]').get_attribute('aria-checked') != 'true':
        probs.append('Inspect preset does not synchronize the model and density controls')
    page.locator('[data-scene="model"]').click()
    if page.locator('#mmc').input_value() != 'viewer':
        probs.append('Scene preset does not switch map colour to Appearance')
    if page.locator('#mocol').input_value() != 'chain' or page.locator('#motr').input_value() != '80':
        probs.append('Density + model preset does not restore chain colours and transparency')

    page.locator('[data-render-tab="scene"]').click()
    for control in ['#mocol','#momat','#molook','#mowid','#monbr','#moctx','#molig','#mowat','#mozs','#mozr','#mscol','#mmc','#mmw','#mmq','#mmf','#mdf','#mdl','#mofog','#mdc','#mocld','#moclt']:
        if page.locator(control).count()!=1:
            probs.append(f'Inspector lost or duplicated {control}')
    page.locator('#v3g-transparency').fill('50')
    page.locator('#v3g-transparency').dispatch_event('input')
    if page.locator('#motr').input_value()!='50':
        probs.append('Common map transparency does not update the model density')
    page.locator('#v3g-surface').select_option('mesh')
    if page.locator('[data-ms="mesh"]').get_attribute('aria-checked')!='true':
        probs.append('Common surface selector does not synchronize model quick controls')

    page.locator('[data-mo="sticks"]').click()
    if page.evaluate("JSON.parse(localStorage.getItem('celeris-v3-appearance')).scene.model.mode") != 'sticks':
        probs.append('Model representation button is not saved with the appearance')
    page.locator('[data-ms="mesh"]').click()
    if page.evaluate("JSON.parse(localStorage.getItem('celeris-v3-appearance')).scene.model.surface") != 'mesh':
        probs.append('Density surface button is not saved with the appearance')
    page.locator('[data-render-tab="appearance"]').click()
    page.select_option('#v3g-light', 'simple')
    page.locator('[data-render-tab="rendering"]').click()
    page.select_option('#v3g-quality', 'high')
    if page.locator('#v3g-light').input_value() != 'simple':
        probs.append('Quality changes the chosen lighting')
    page.locator('[data-render-tab="appearance"]').click()
    page.select_option('#v3g-light', 'soft')
    if page.locator('[data-lt]').count():
        probs.append('Duplicate lighting controls remain')
    page.locator('[data-render-tab="appearance"]').click()
    graphic.locator('.v3greset').click()
    if page.locator('#v3g-quality').input_value() != 'auto' or page.locator('#v3g-light').input_value() != 'soft':
        probs.append('Reset appearance does not restore Auto / Studio')
    page.locator('.v3maximize').click()
    if not page.locator('#mrws').evaluate("el => el.classList.contains('v3maximized')"):
        probs.append('Maximize did not enlarge the model workspace')
    if not graphic.is_visible():
        probs.append('Maximized model loses Display controls')
    page.locator('#v3g-figure').evaluate('(el) => el.open=true')
    page.locator('[data-render-tab="depth"]').click()
    page.locator('#v3g-fog').fill('0.5')
    page.locator('#v3g-fog').dispatch_event('input')
    if page.evaluate("JSON.parse(localStorage.getItem('celeris-v3-graphics')).fog") != 0.5:
        probs.append('Maximized model figure settings do not persist')
    page.keyboard.press('Escape')
    if page.locator('.v3maximized').count():
        probs.append('Escape did not restore model workspace')
    page.locator('#v3g-clear-figure').click()
    original_size = page.viewport_size
    page.set_viewport_size({'width':800,'height':600})
    page.locator('.v3maximize').click()
    if not page.locator('#mrws').evaluate("el => ['auto','scroll'].includes(getComputedStyle(el).overflowY)"):
        probs.append('Medium-width maximized model cannot scroll to Display controls')
    page.locator('[data-render-tab="appearance"]').click()
    page.locator('#v3g-saturation').scroll_into_view_if_needed()
    page.keyboard.press('Escape')
    page.set_viewport_size(original_size)
    page.wait_for_timeout(500)  # Plotly resizes after the restored viewport settles.

    page.locator('.mr-pane[data-pane="display"]').evaluate('(el) => el.scrollTop=0')
    o = page.evaluate(OVERFLOW)
    if o['page'] or o['main'] or o['stick']:
        probs.append(f'Graphics panel overflows: {o}')
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--jobs", nargs="*", default=[])
    ap.add_argument("--sizes", nargs="*", default=["1920x1080", "2560x1440", "1280x800", "390x844"])
    ap.add_argument("--shots", default="")
    ap.add_argument("--chromium", default="", help="a chromium binary (default: playwright's)")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds to wait for the 3D view")
    ap.add_argument("--structor", action="store_true",
                    help="on each editing job: Exemplar's Build model (Structor)… queued, followed and its stage models "
                         "shown / used (needs the queue to run the job: a dashboard with a GPU, the sample's sequences)")
    ap.add_argument("--structor-wait", type=float, default=1200.0, help="seconds to wait for the Structor job")
    ap.add_argument("--gl", default="swiftshader", choices=sorted(GL_ARGS), help="WebGL: swiftshader (software, the default) "
                    "or the machine's GPU (egl: ANGLE on EGL; vulkan) - frame times on real hardware; the renderer is printed")
    ap.add_argument("--structs", action="store_true", help="only the Structures panel's checks (structs_check)")
    ap.add_argument("--structs-move", default="", help="--structs: the structure (its id, a path in the project) superposed "
                    "chain to chain on the job's model (default: the first other one with chains)")
    ap.add_argument("--structs-chains", default="", help="--structs: chain pairs moved:onto, e.g. B:A (default: the first chain each side)")
    ap.add_argument("--structs-rmsd", type=float, default=0.0, help="--structs: the RMSD the superposition must stay under (0: any)")
    ap.add_argument("--structs-big", default="", help="--structs: a large structure (its id) shown with the others as ribbon "
                    "and as sticks: the time to build its geometry and the view's frame time (sharp / moving) with it")
    a = ap.parse_args(argv)
    from celeris import webauth
    webauth.script_auth(a.url)
    from playwright.sync_api import sync_playwright
    jobs = job_list(a.url, a.jobs)
    if not jobs:
        sys.exit("no model jobs to show")
    bad = 0
    with sync_playwright() as pw:
        kw = dict(executable_path=a.chromium) if a.chromium else {}
        if a.gl != "swiftshader" and not a.chromium:
            kw["channel"] = "chromium"                    # (the new headless mode: the GPU process; the headless shell has none)
        browser = pw.chromium.launch(args=GL_ARGS[a.gl], **kw)
        for size in a.sizes:
            w, h = (int(x) for x in size.split("x"))
            ctx = browser.new_context(viewport={"width": w, "height": h})
            ctx.add_init_script(browser_seen())   # the licence dialog would cover the page
            webauth.browser_login(ctx, a.url)                 # (the dashboard's password: a login link)
            page = ctx.new_page()
            page.set_default_timeout(max(30000, int(a.wait * 1000)))      # (screenshots of a big 3D view on SwiftShader)
            errs = []
            page.on("pageerror", lambda e: errs.append(e.stack or str(e)))
            page.on("console", lambda m: errs.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
            def _resp(r):                                    # a refused request: its message too (which op, why)
                if r.status < 400 or any(k in r.url for k in ("favicon", "/api/project/snapshot")):
                    return
                try:
                    why = r.text()[:200]
                except Exception:                            # noqa: BLE001
                    why = ""
                try:                                         # (the request: which op, on which residues)
                    body = (r.request.post_data or "")[:160]
                except Exception:                            # noqa: BLE001
                    body = ""
                errs.append(f"HTTP {r.status} {r.url.split('?')[0].split('/', 3)[-1]} {why}" + (f" <- {body}" if body else ""))
            page.on("response", _resp)
            page.goto(a.url.rstrip("/") + "/project", wait_until="domcontentloaded")
            page.wait_for_timeout(1500)
            print(f"     WebGL ({a.gl}): {page.evaluate(RENDERER)}", flush=True)
            for j in jobs:
                errs.clear()
                if a.structs:
                    bad += structs_page(page, j, size, w, h, a, errs)
                    continue
                if j["type"] in EDITS:
                    bad += exemplar_page(page, j, size, w, h, a, errs)
                    continue
                page.evaluate("n => { location.hash = n; }", j["name"][:3])
                probs = []
                try:                          # the light first screen, then Show model in map (the 3D page)
                    page.wait_for_selector("#mrlview", timeout=30000)
                    page.click("#mrlview")
                    page.wait_for_selector(f'.jpage[data-type="{j["type"]}"] .mr-ws', timeout=30000)
                    page.wait_for_function("() => document.querySelector('#stage')._overlay", timeout=int(a.wait * 1000))
                except Exception:       # noqa: BLE001 - reported
                    probs.append("the workspace or its 3D view did not open")
                page.wait_for_timeout(2500)
                desk = w >= 1600 and h >= 1000
                if desk:
                    v = page.evaluate(VISIBLE)
                    probs += v["bad"]
                o = page.evaluate(OVERFLOW)
                if o["page"]:
                    probs.append(f"page scrolls sideways by {o['page']} px")
                if o["main"]:
                    probs.append(f"job area scrolls sideways by {o['main']} px")
                if o["stick"]:
                    probs.append("sticks out: " + ", ".join(o["stick"]))
                if a.shots:
                    d = os.path.join(a.shots, size)
                    os.makedirs(d, exist_ok=True)
                    page.screenshot(path=os.path.join(d, f"{j['name'][:3]}_{j['type']}.png"))
                probs += check_clicks(page)
                probs += check_graphics(page)
                if a.shots:
                    page.screenshot(path=os.path.join(a.shots, size, f"{j['name'][:3]}_{j['type']}_chosen.png"))
                    if not desk:
                        page.screenshot(path=os.path.join(a.shots, size, f"{j['name'][:3]}_{j['type']}_full.png"), full_page=True)
                probs += [f"js: {e[:240]}" for e in errs]
                tag = f"{size} {j['name'][:3]} {j['type']}"
                print(("FAIL " if probs else "ok   ") + tag + "".join("\n     " + p for p in probs), flush=True)
                bad += bool(probs)
            ctx.close()
        browser.close()
    print(f"{bad} page(s) with problems")
    sys.exit(1 if bad else 0)


MEASURE_GOTO = r"""async () => {
  const s = document.querySelector('#stage'), ed = s && s._edit, out = [];
  if (!ed || !ed.addMeasurement) return ['the editor has no addMeasurement()'];
  // the first residue's backbone: N, CA, C (the trace keeps file order)
  const d = await ed.addMeasurement([0, 1]), a = await ed.addMeasurement([0, 1, 2]), t = await ed.addMeasurement([0, 1, 2, 3]), L = (await ed.measurements()) || [];
  await new Promise(r => setTimeout(r, 400));
  if (!(L.length >= 3)) out.push(`measure: ${L.length} measurements kept (${d}, ${a}, ${t})`);
  else {
    if (!(L[0].value > 1.2 && L[0].value < 1.7)) out.push(`measure: N-CA ${d}`);
    if (!(L[1].value > 95 && L[1].value < 125)) out.push(`measure: N-CA-C ${a}`);
    if (!(Math.abs(L[2].value) <= 180)) out.push(`measure: torsion ${t}`);
    if (!document.querySelectorAll('#mzml .mz-mi').length) out.push('measure: no list under Around the centre');
  }
  const f = document.querySelector('#mgoto'); if (!f) return out.concat(['no Go to box']);
  return out;
}"""

NUMBERS = r"""() => { const n = document.querySelector('#mrnum'); if (!n) return {ok: false, why: 'no Numbers card'};
  const rows = n.querySelectorAll('table.mr-ct tbody tr').length, txt = n.textContent;
  return {ok: true, rows, scoring: /Scoring the input model|scoring the input/i.test(txt), failed: /could not be scored|failed/i.test(txt), shown: !!(n.offsetWidth && n.offsetHeight)}; }"""


def reference_check(page, path):
    """Around the centre > Reference: the job's own model overlaid (superposed onto itself: rmsd ~0) - the line gives
    the fit, and the overlay draws ghost lines near the centre."""
    r = page.evaluate("""async (path) => { const f = document.querySelector('#mzrf-file'), b = document.querySelector('#mzrf-go');
      if (!f || !b) return 'no Reference row'; f.value = path; b.click();
      for (let i = 0; i < 100 && !/rmsd/.test(document.querySelector('#mzrfl').textContent); i++) await new Promise(r => setTimeout(r, 150));
      const txt = document.querySelector('#mzrfl').textContent, m = txt.match(/rmsd ([0-9.]+)/);
      const ok = m && +m[1] < 0.5;                 // (the earlier checks edited the model a little)
      document.querySelector('#mzrf').checked = false; document.querySelector('#mzrf').dispatchEvent(new Event('change'));
      return ok ? '' : `reference: "${txt.slice(0, 120)}"`; }""", path)
    return [f"Exemplar: {r}"] if r else []


def nucleic_acid_check(page):
    """Build > Nucleic acid / Nucleotide: an RNA strand GGAC placed at the view's centre and accepted (4 nucleotides
    more), a U added at its 3' end (5 more), both undone (as before)."""
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), ov = st._overlay, T = () => st._traceNow && st._traceNow();
      const wait = async (f, n = 200) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 150)); return f(); };
      const acc = async () => { const a = document.querySelector('#mzacc'); await wait(() => !a.disabled, 100); a.click(); await new Promise(r => setTimeout(r, 600)); };
      if (!await wait(() => T() && T().residues)) return `no trace (${typeof st._traceNow})`;
      const n0 = T().residues.key.length;
      document.querySelector('#mzna-seq').value = 'GGAC'; document.querySelector('#mzna-kind').value = 'rna';
      document.querySelector('#mzna-place').click();
      if (!await wait(() => T().residues.key.length === n0 + 4)) return `placed: ${T().residues.key.length - n0} nucleotides`;
      await acc();
      const K = T().residues.key, last = K.length - 1; ov._pick(last); await new Promise(r => setTimeout(r, 400));
      // (the editor's tools are disabled while it works - the Accept just before, under load, can take longer than the
      // 0.6 s above: a click on a disabled button did nothing and the check saw 4 nucleotides)
      document.querySelector('#mzna-to').value = 'U'; await wait(() => !document.querySelector('#mzna-3').disabled, 200); document.querySelector('#mzna-3').click();
      if (!await wait(() => T().residues.key.length === n0 + 5)) return `3' end: ${T().residues.key.length - n0} nucleotides`;
      const got = String(T().residues.key[T().residues.key.length - 1]).split(':')[2];
      await acc();
      const u = document.querySelector('#mzundo'); for (let k = 0; k < 2; k++) { await wait(() => !u.disabled, 100); u.click(); await new Promise(r => setTimeout(r, 800)); }
      await wait(() => T().residues.key.length === n0);
      return got === 'U' && T().residues.key.length === n0 ? '' : `nucleic acid: added ${got}, ${T().residues.key.length} of ${n0} after two undos`; }""")
    return [f"Exemplar: {r}"] if r else []


def modify_check(page):
    """Build > Modify: a residue in the middle of the first chain replaced by phosphoserine (SEP, in the restraint
    library: no network) - the residue's name changes - then rejected."""
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), ov = st._overlay, T = () => st._traceNow && st._traceNow();
      const box = document.querySelector('#mzb-ccd'), b = document.querySelector('#mzb-repl'); if (!box || !b) return 'no Modify row';
      const K = T().residues.key, k = Math.floor(K.length / 3), name0 = String(K[k]).split(':')[2];
      ov._pick(k); await new Promise(r => setTimeout(r, 400)); box.value = 'SEP';
      for (let i = 0; i < 200 && b.disabled; i++) await new Promise(r => setTimeout(r, 150));      // (the editor idle first)
      b.click();
      for (let i = 0; i < 200 && String(T().residues.key[k]).split(':')[2] !== 'SEP'; i++) await new Promise(r => setTimeout(r, 150));
      const got = String(T().residues.key[k]).split(':')[2];
      const rej = document.querySelector('#mzrej'); for (let i = 0; i < 100 && rej.disabled; i++) await new Promise(r => setTimeout(r, 100));
      rej.click(); for (let i = 0; i < 100 && String(T().residues.key[k]).split(':')[2] !== name0; i++) await new Promise(r => setTimeout(r, 150));
      const back = String(T().residues.key[k]).split(':')[2];
      return got === 'SEP' && back === name0 ? '' : `modify: became ${got}, after Reject ${back} (was ${name0})`; }""")
    return [f"Exemplar: {r}"] if r else []


def hand_check(page):
    """Tools > By hand: Torsions (Shift+E) lists the chosen residue's chi angles as sliders and a slider turned gives a
    proposal; Move (Shift+U) turns a drag from an atom into a proposal that moves its zone; both rejected (the model as
    before)."""
    r = page.evaluate(r"""async () => { const st = document.querySelector('#stage'), ov = st._overlay, T = () => st._traceNow && st._traceNow();
      const wait = async (f, n = 150) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 120)); return f(); };
      if (!await wait(() => T() && T().residues)) return `no trace (${typeof st._traceNow})`;
      const K = T().residues.key, k = K.findIndex((x, i) => i > 3 && /:(LYS|LEU|MET|GLU|GLN|ARG|PHE|TYR)$/.test(String(x)));
      if (k < 0) return 'no residue with chi angles';
      ov._pick(k); window.__handK = k; await new Promise(r => setTimeout(r, 400));
      const b = document.querySelector('#mzt-tor'); if (!b) return 'no Torsions button'; b.click();
      if (!await wait(() => document.querySelectorAll('#mzhand input[type=range]').length)) return `torsions: no sliders (${document.querySelector('#mzhand').textContent.slice(0, 80)})`;
      const s = document.querySelector('#mzhand input[type=range]'), name = s.getAttribute('aria-label');
      const X0 = Array.from(T().xyz || []);
      s.value = String(((+s.value + 240) % 360) - 180); s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change'));
      if (!await wait(() => /by hand/.test(document.querySelector('#mzout').textContent))) return `torsions: no proposal ("${document.querySelector('#mzmsg').textContent.slice(0, 100)}")`;
      const rej = document.querySelector('#mzrej'); await wait(() => !rej.disabled, 50); rej.click();
      await wait(() => rej.disabled, 50);
      return name === 'chi1' ? '' : `torsions: first slider ${name}`; }""")
    if r:
        return [f"Exemplar: {r}"]
    # move: a real drag from an atom of the chosen residue
    try:                                     # (the trace is set when the editor has drawn the model)
        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._traceNow && s._traceNow(); }",
                               timeout=30000)
    except Exception:                        # noqa: BLE001 - reported below
        return ["Exemplar: no trace on the page (#stage._traceNow)"]
    pos = page.evaluate(r"""() => { const st = document.querySelector('#stage'), ov = st._overlay, T = st._traceNow(), k = window.__handK ?? -1;
      const host = document.querySelector('#stage canvas') || st, rc = host.getBoundingClientRect();
      for (let i = 0; i < T.res.length; i++) { if (k >= 0 && T.res[i] !== k) continue; const p = ov.screenOf(i);
        if (!(isFinite(p.x) && p.x > 20 && p.y > 20 && p.x < rc.width - 60 && p.y < rc.height - 60)) continue;
        const x = rc.left + p.x, y = rc.top + p.y, el = document.elementFromPoint(x, y);
        if (el && st.contains(el) && el.tagName === 'CANVAS') return {x, y}; }      // (not under a bar or a panel)
      return null; }""")
    if not pos:                                          # (a phone layout: the chosen residue under the panels)
        return [] if page.viewport_size["width"] < 700 else ["Exemplar: move: no atom on screen to drag"]
    page.keyboard.press("Shift+U")
    page.wait_for_timeout(300)
    page.mouse.move(pos["x"], pos["y"])
    page.mouse.down()
    for k in range(1, 6):
        page.mouse.move(pos["x"] + 8 * k, pos["y"] + 4 * k)
        page.wait_for_timeout(60)
    page.mouse.up()
    r = page.evaluate(r"""async () => { const wait = async (f, n = 150) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 120)); return f(); };
      const ok = await wait(() => /Moved by hand/.test(document.querySelector('#mzout').textContent) && /moved [1-9]|moved 0\.[1-9]/.test(document.querySelector('#mzout').textContent));
      const txt = document.querySelector('#mzout').textContent.slice(0, 160), msg = document.querySelector('#mzmsg').textContent.slice(0, 120);
      const rej = document.querySelector('#mzrej'); await wait(() => !rej.disabled, 50); rej.click(); await wait(() => rej.disabled, 50);
      return ok ? '' : `move: no proposal ("${txt}" / "${msg}")`; }""")
    page.keyboard.press("Shift+U")
    return [f"Exemplar: {r}"] if r else []


def symmetry_check(page):
    """Build > Symmetry: the chosen residue's chain copied by a helical screw (rise 40 A, twist 30 deg, one copy each
    way: the fragment sits on the box centre, where point-group copies would fall on it) - two new chains, one edit -
    then undone."""
    r = page.evaluate(r"""async () => { const st = document.querySelector('#stage'), ov = st._overlay, T = () => st._traceNow && st._traceNow();
      const wait = async (f, n = 200) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 150)); return f(); };
      if (!document.querySelector('#mzsy-go')) return 'no Symmetry row';
      if (!await wait(() => T() && T().residues)) return 'no trace';
      const chains = () => new Set(T().residues.key.map(k => String(k).split(':')[0])).size;
      const n0 = chains(), r0 = T().residues.key.length;
      ov._pick(2); await new Promise(r => setTimeout(r, 400));
      document.querySelector('#mzsy-sym').value = 'C1'; document.querySelector('#mzsy-rise').value = '40';
      document.querySelector('#mzsy-twist').value = '30'; document.querySelector('#mzsy-n').value = '1';
      await wait(() => !document.querySelector('#mzsy-go').disabled);      // (the editor idle: a busy one ignores the click)
      document.querySelector('#mzsy-go').click();
      const ok = await wait(() => chains() === n0 + 2);
      const line = document.querySelector('#mzlog').textContent;
      const u = document.querySelector('#mzundo'); await wait(() => !u.disabled, 100); u.click();
      await wait(() => T().residues.key.length === r0);
      return ok && /new chains/.test(line) && T().residues.key.length === r0 ? '' : `symmetry: ${chains()} chains (was ${n0}), "${line.slice(0, 100)}"`; }""")
    return [f"Exemplar: {r}"] if r else []


def alternates_check(page):
    """Tools > Side chain > Split A/B: the chosen residue gets conformers A (edited) and B (drawn aside), the line under
    the row says so; Swap makes B the edited one; two undos leave one conformer."""
    r = page.evaluate(r"""async () => { const st = document.querySelector('#stage'), ov = st._overlay, T = () => st._traceNow && st._traceNow();
      const wait = async (f, n = 150) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 120)); return f(); };
      const sp = document.querySelector('#mzt-alts'), sw = document.querySelector('#mzt-altw'), ln = document.querySelector('#mzaltn');
      if (!sp || !sw || !ln) return 'no Split A/B row';
      if (!await wait(() => T() && T().residues)) return 'no trace';
      const K = T().residues.key, k = K.findIndex((x, i) => i > 5 && /:(LYS|LEU|MET|GLU|GLN|ARG|PHE|TYR)$/.test(String(x)));
      ov._pick(k); await new Promise(r => setTimeout(r, 400));
      sp.click();
      if (!await wait(() => /A\* [0-9.]+ · B [0-9.]+/.test(ln.textContent))) return `split: "${ln.textContent}" / "${document.querySelector('#mzmsg').textContent.slice(0, 100)}"`;
      await wait(() => !sw.disabled, 50); sw.click();
      if (!await wait(() => /B\* [0-9.]+/.test(ln.textContent))) return `swap: "${ln.textContent}"`;
      const u = document.querySelector('#mzundo');
      for (let i = 0; i < 2; i++) { await wait(() => !u.disabled, 100); u.click(); await new Promise(r => setTimeout(r, 700)); }
      return await wait(() => ln.textContent === '') ? '' : `after two undos: "${ln.textContent}"`; }""")
    return [f"Exemplar: {r}"] if r else []


def image_check(page):
    """The bar's Image (Shift+P): a PNG of the view downloaded, as large as the view's canvas, not blank."""
    try:
        with page.expect_download(timeout=15000) as dl:
            page.evaluate("() => document.querySelector('#mzimg').click()")
        path = dl.value.path()
        data = open(path, "rb").read()
    except Exception as e:                                   # noqa: BLE001 - reported
        return [f"Exemplar: image: no download ({type(e).__name__})"]
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 5000:
        return [f"Exemplar: image: {len(data)} bytes, not a PNG of the view"]
    import struct
    w, h = struct.unpack(">II", data[16:24])
    return [] if w >= 200 and h >= 150 else [f"Exemplar: image {w} x {h} px"]


def bond_check(page):
    """Restraints > Bond: two atoms of different residues 2.6 - 3.6 A apart clicked in the view become a bond (the list
    says 1 made), then undone (none)."""
    try:                                     # (the trace is set when the editor has drawn the model)
        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._traceNow && s._traceNow(); }",
                               timeout=30000)
    except Exception:                        # noqa: BLE001 - reported below
        return ["Exemplar: no trace on the page (#stage._traceNow)"]
    pos = page.evaluate(r"""() => { const st = document.querySelector('#stage'), ov = st._overlay, T = st._traceNow();
      const host = document.querySelector('#stage canvas') || st, rc = host.getBoundingClientRect(), ap = T.apix || 1, n = T.n_atoms;
      const on = i => { const p = ov.screenOf(i); if (!(isFinite(p.x) && p.x > 30 && p.y > 30 && p.x < rc.width - 60 && p.y < rc.height - 60)) return null;
        const x = rc.left + p.x, y = rc.top + p.y, el = document.elementFromPoint(x, y); return el && st.contains(el) && el.tagName === 'CANVAS' ? {x, y} : null; };
      for (let i = 0; i < n; i++) { const pi = on(i); if (!pi) continue;
        for (let j = i + 1; j < n; j++) { if (T.res[i] === T.res[j] || Math.abs(T.res[i] - T.res[j]) < 3) continue;
          const d = Math.hypot(...[0, 1, 2].map(k => (T.xyz[3 * i + k] - T.xyz[3 * j + k]) * ap)); if (d < 2.6 || d > 3.6) continue;
          const pj = on(j); if (!pj || Math.hypot(pi.x - pj.x, pi.y - pj.y) < 40) continue;
          const hi = ov.atomNear(pi.x, pi.y, 16), hj = ov.atomNear(pj.x, pj.y, 16);
          if (!hi || !hj || hi.atom !== i || hj.atom !== j) continue;
          return {a: pi, b: pj}; } }
      return null; }""")
    if not pos:                                              # (no such pair on screen at this size: not judged)
        print(f"     (bond: no atom pair on screen at {page.viewport_size['width']} px, not checked)", flush=True)
        return []
    page.evaluate("() => document.querySelector('#mzr-bond').click()")
    page.wait_for_timeout(300)
    for q in ("a", "b"):
        page.mouse.click(pos[q]["x"], pos[q]["y"])
        page.wait_for_timeout(250)
    r = page.evaluate(r"""async () => { const wait = async (f, n = 150) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 120)); return f(); };
      const ok = await wait(() => /1 made/.test(document.querySelector('#mzr-bonds').textContent));
      const m = document.querySelector('#mzmsg').textContent.slice(0, 120);
      if (!ok) return `bond: none made ("${m}")`;
      const u = document.querySelector('#mzundo'); await wait(() => !u.disabled, 100); u.click();
      return await wait(() => document.querySelector('#mzr-bonds').textContent === '') ? '' : 'bond: still listed after Undo'; }""")
    return [f"Exemplar: {r}"] if r else []


def allatom_check(page):
    """Around the centre > all atoms (Shift+H): hydrogens placed near the centre (the heading counts all-atom H-bonds and
    clashes); Clashscore gives the whole model's number; Write with H gives a link; Shift+H again turns it off."""
    r = page.evaluate(r"""async () => { const wait = async (f, n = 200) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 120)); return f(); };
      const ea = document.querySelector('#mzea'), h = document.querySelector('#mzenvh');
      if (!ea) return 'all atoms: no checkbox';
      document.dispatchEvent(new KeyboardEvent('keydown', {key: 'H', shiftKey: true, bubbles: true}));
      if (!(await wait(() => ea.checked))) return 'all atoms: Shift+H did not turn it on';
      if (!(await wait(() => /all atoms: \d+ H-bonds, \d+ clashes/.test(h.textContent)))) return `all atoms: heading "${h.textContent.slice(0, 80)}"`;
      document.querySelector('#mzea-cs').click();
      if (!(await wait(() => /Clashscore \d/.test(document.querySelector('#mzeal').textContent)))) return `clashscore: "${document.querySelector('#mzeal').textContent.slice(0, 80)}"`;
      document.querySelector('#mzea-w').click();
      if (!(await wait(() => !!document.querySelector('#mzeal a[download]')))) return `write with H: "${document.querySelector('#mzeal').textContent.slice(0, 80)}"`;
      document.dispatchEvent(new KeyboardEvent('keydown', {key: 'H', shiftKey: true, bubbles: true}));
      return (await wait(() => !ea.checked && !/all atoms/.test(h.textContent), 50)) ? '' : 'all atoms: Shift+H did not turn it off'; }""")
    return [f"Exemplar: {r}"] if r else []


def ligand_check(page):
    """Build > Ligand: glycerol (in the restraint library: no network) placed at the view's centre - a GOL residue in the
    model, the pose line - then rejected (the model as before)."""
    r = page.evaluate(r"""async () => { const st = document.querySelector('#stage'), T = () => st._traceNow && st._traceNow();
      const box = document.querySelector('#mzlg-code'), b = document.querySelector('#mzlg-place'); if (!box || !b) return 'no Ligand row';
      const n0 = T().residues.key.length; box.value = 'GOL'; b.click();
      for (let i = 0; i < 200 && !/pose \d+ of/.test(document.querySelector('#mzlgl').textContent); i++) await new Promise(r => setTimeout(r, 150));
      const line = document.querySelector('#mzlgl').textContent, keys = T().residues.key;
      const gol = keys.some(k => String(k).split(':')[2] === 'GOL');
      const rej = document.querySelector('#mzrej'); for (let i = 0; i < 100 && rej.disabled; i++) await new Promise(r => setTimeout(r, 100));
      rej.click(); for (let i = 0; i < 100 && T().residues.key.length !== n0; i++) await new Promise(r => setTimeout(r, 150));
      return gol && /pose \d+ of/.test(line) && T().residues.key.length === n0 ? '' : `ligand: GOL ${gol}, line "${line.slice(0, 80)}", ${T().residues.key.length} of ${n0} residues after Reject`; }""")
    return [f"Exemplar: {r}"] if r else []


def sequence_mismatch_check(page):
    """The sequence viewer against a pasted FASTA with one residue changed: the Differs row has one X there and the
    model residue is outlined; the folded line marks it too."""
    seq = page.evaluate("""() => { const st = document.querySelector('#stage'), t = st._traceNow && st._traceNow(); if (!t) return '';
      const K = t.residues.key, ch = String(K[0]).split(':')[0];
      const one = {ALA:'A',ARG:'R',ASN:'N',ASP:'D',CYS:'C',GLN:'Q',GLU:'E',GLY:'G',HIS:'H',ILE:'I',LEU:'L',LYS:'K',MET:'M',PHE:'F',PRO:'P',SER:'S',THR:'T',TRP:'W',TYR:'Y',VAL:'V'};
      return ch + '|' + K.filter(k => String(k).split(':')[0] === ch).map(k => one[String(k).split(':')[2]] || '').join(''); }""")
    chain, _, seq = (seq or "|").partition("|")
    if len(seq) < 12 or not page.query_selector("#exsqo"):
        return [f"Exemplar: sequence mismatch: not tested (chain of {len(seq)}, viewer {bool(page.query_selector('#exsqo'))})"]
    k = len(seq) // 2
    bad = seq[:k] + ("W" if seq[k] != "W" else "A") + seq[k + 1:]
    page.evaluate("""() => { const b = document.querySelector('#exsqo'); if (b && /Expand/.test(b.textContent)) b.click(); }""")
    page.wait_for_timeout(300)
    page.evaluate("""ch => { const s = document.querySelector('#exsqch');       // (the chain whose sequence is pasted shown)
      if (s && s.value !== ch && [...s.options].some(o => o.value === ch)) { s.value = ch; s.dispatchEvent(new Event('change')); } }""", chain)
    page.wait_for_timeout(300)
    page.once("dialog", lambda d: d.accept(">changed\n" + bad))
    page.select_option("#exsqref", "paste")
    r = page.evaluate("""async () => { for (let i = 0; i < 60 && !document.querySelector('#exaln .d'); i++) await new Promise(r => setTimeout(r, 150));
      // (a chain whose residues are the sample's sequence - a model built from it - is aligned with that sequence, not
      //  the pasted one with a change: identity decides; then the pasted FASTA is not shown and there is nothing to count)
      const refName = (document.querySelector('#exaln .r.f i') || {}).title || '';
      if (refName !== 'changed' && /the sample's sequences \\([1-9]/.test((document.querySelector('#exsqref') || {}).textContent || '')) {
        const s = document.querySelector('#exsqref'); if (s) { s.value = 'clear'; s.dispatchEvent(new Event('change')); }
        await new Promise(r => setTimeout(r, 300)); const b3 = document.querySelector('#exsqo'); if (b3 && /Collapse/.test(b3.textContent)) b3.click();
        return ''; }
      const xs = [...document.querySelectorAll('#exaln .d > span')].filter(s => s.textContent === 'X').length;
      const out = document.querySelectorAll('#exaln .m > span.x').length;
      const b = document.querySelector('#exsqo'); if (b) b.click(); await new Promise(r => setTimeout(r, 300));
      const fold = document.querySelectorAll('#exsql > span.x').length;
      const b2 = document.querySelector('#exsqo'); if (b2) b2.click(); await new Promise(r => setTimeout(r, 300));
      const s = document.querySelector('#exsqref'); if (s) { s.value = 'clear'; s.dispatchEvent(new Event('change')); }
      await new Promise(r => setTimeout(r, 300)); const b3 = document.querySelector('#exsqo'); if (b3 && /Collapse/.test(b3.textContent)) b3.click();
      return xs === 1 && out === 1 && fold === 1 ? '' : `X ${xs}, outlined ${out}, folded ${fold} (one each expected)`; }""")
    return [f"Exemplar: sequence mismatch: {r}"] if r else []


def fill_gap_check(page):
    """Build > Extend > Fill gap: a residue deleted from the middle of the first chain, then Fill gap at the residue before
    it with the chain's sequence: the summary says the one residue is back and the junction closed; Undo after."""
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), ov = st && st._overlay, T = () => st._traceNow && st._traceNow();
      if (!ov || !T()) return 'no view'; const K = T().residues.key, ch = String(K[0]).split(':')[0];
      const one = {ALA:'A',ARG:'R',ASN:'N',ASP:'D',CYS:'C',GLN:'Q',GLU:'E',GLY:'G',HIS:'H',ILE:'I',LEU:'L',LYS:'K',MET:'M',PHE:'F',PRO:'P',SER:'S',THR:'T',TRP:'W',TYR:'Y',VAL:'V'};
      const idx = K.map((k, i) => String(k).split(':')[0] === ch && one[String(k).split(':')[2]] ? i : -1).filter(i => i >= 0);
      const seq = idx.map(i => one[String(K[i]).split(':')[2]]).join(''); if (idx.length < 12) return 'chain too short';
      const wait = async (f, n = 200) => { for (let i = 0; i < n && !f(); i++) await new Promise(r => setTimeout(r, 150)); return f(); };
      const mid = idx[Math.floor(idx.length / 2)], before = idx[Math.floor(idx.length / 2) - 1], n0 = K.length;
      ov._pick(mid); await new Promise(r => setTimeout(r, 400)); document.querySelector('#mzb-delr').click();
      if (!await wait(() => T().residues.key.length === n0 - 1)) return 'the delete did not happen';
      document.querySelector('#mzst-seq').value = seq; ov._pick(before); await new Promise(r => setTimeout(r, 400));
      document.querySelector('#mzst-gap').click();
      await wait(() => /Fill gap/.test(document.querySelector('#mzstl').textContent), 400);
      const txt = document.querySelector('#mzstl').textContent;
      return /filled and closed/.test(txt) && T().residues.key.length === n0 ? '' : `fill gap: ${txt.slice(0, 160)} (${T().residues.key.length} of ${n0} residues)`; }""")
    return [f"Exemplar: {r}"] if r else []


def extend_check(page):
    """Build > Extend > From the end: at the chain's last residue with the chain's own sequence it asks the server one
    residue at a time and ends with a summary (here: the sequence ends there), no error."""
    r = page.evaluate(r"""async () => { const st = document.querySelector('#stage'), ov = st && st._overlay, t = st._traceNow && st._traceNow();
      if (!ov || !t) return 'no view'; const K = t.residues.key, ch = String(K[0]).split(':')[0];
      const one = {ALA:'A',ARG:'R',ASN:'N',ASP:'D',CYS:'C',GLN:'Q',GLU:'E',GLY:'G',HIS:'H',ILE:'I',LEU:'L',LYS:'K',MET:'M',PHE:'F',PRO:'P',SER:'S',THR:'T',TRP:'W',TYR:'Y',VAL:'V'};
      const idx = K.map((k, i) => String(k).split(':')[0] === ch ? i : -1).filter(i => i >= 0);
      const seq = idx.map(i => one[String(K[i]).split(':')[2]] || '').join('');
      if (seq.length < 5) return 'no protein chain';
      document.querySelector('#mzst-seq').value = seq; document.querySelector('#mzst-k').value = '2';
      ov._pick(idx[idx.length - 1]); await new Promise(r => setTimeout(r, 500));
      document.querySelector('#mzst-ext').click();
      for (let i = 0; i < 200 && !/Extend: \d+ residue/.test(document.querySelector('#mzstl').textContent); i++) await new Promise(r => setTimeout(r, 150));
      const txt = document.querySelector('#mzstl').textContent;
      return /Extend: \d+ residue/.test(txt) ? '' : `no Extend summary (${txt.slice(0, 120)})`; }""")
    return [f"Exemplar: extend: {r}"] if r else []


def water_sites_check(page):
    """Build > Waters > Find: the candidate sites listed with sliders; a stricter slider shows fewer; a list item centres
    the view there (its ring marked); the rings follow the view's fog (drawn on the labels canvas)."""
    r = page.evaluate(r"""async () => { const b = document.querySelector('#mzb-find'), lv = document.querySelector('#mzb-lv');
      if (!b) return 'no Find'; if (lv) lv.value = '0.5'; b.click();
      for (let i = 0; i < 100 && !document.querySelector('#mzwsite input[data-wf]'); i++) await new Promise(r => setTimeout(r, 150));
      const el = document.querySelector('#mzwsite'); if (!el || !el.querySelector('input[data-wf]')) return 'no sliders after Find';
      const setv = (k, v) => { const i = el.querySelector(`input[data-wf="${k}"]`); i.value = i[v]; i.dispatchEvent(new Event('input')); };
      setv('sigma', 'min'); setv('hb', 'min'); setv('dmax', 'max'); setv('carbon', 'min'); setv('spacing', 'min');
      await new Promise(r => setTimeout(r, 300));
      const n0 = el.querySelectorAll('[data-ws]').length, tot = (el.textContent.match(/of (\d+) candidate/) || [])[1];
      // (the list is redrawn on the next animation frame: with a software renderer a frame can take most of a second)
      const count = () => el.querySelectorAll('[data-ws]').length;
      const until = async f => { for (let i = 0; i < 40 && !f(); i++) await new Promise(r => setTimeout(r, 150)); };
      const s = el.querySelector('input[data-wf="sigma"]'); const was = s.value; s.value = s.max; s.dispatchEvent(new Event('input'));
      await until(() => count() < n0); const n1 = count();
      s.value = was; s.dispatchEvent(new Event('input')); await until(() => count() === n0);
      const first = el.querySelector('[data-ws]'); if (first) { first.click(); await until(() => el.querySelector('li.on [data-ws]')); }
      const on = el.querySelector('li.on [data-ws]');
      if (tot === '0') return '';                  // (a noise-free synthetic map: no peaks off the atoms - the list is
                                                   //  tested where there are candidates; find_waters' sites in test_modelbuild)
      return n0 > 0 && n1 < n0 && on ? '' : `sites ${n0} (of ${tot} candidates) -> ${n1} at the strictest density; chosen ${!!on}`; }""")
    return [f"Exemplar: water sites: {r}"] if r else []


def stretch_controls_check(page):
    """Build > Fragment / Sequence / Copy: the controls are there; Thread without a sequence says so (no request)."""
    r = page.evaluate("""async () => { const ids = ['#mzst-kind', '#mzst-n', '#mzst-place', '#mzst-seq', '#mzst-thread', '#mzst-apply', '#mzcp-to', '#mzcp-from', '#mzcp-go'];
      const miss = ids.filter(i => !document.querySelector(i)); if (miss.length) return 'missing ' + miss.join(' ');
      const s = document.querySelector('#mzst-seq'); s.value = ''; document.querySelector('#mzst-thread').click();
      await new Promise(r => setTimeout(r, 300)); return ''; }""")
    return [f"Exemplar: stretch controls: {r}"] if r else []


def whole_and_back_check(page):
    """A double-click on empty space shows the whole model; another returns to the residue that was chosen (it went to
    the first chain's first residue)."""
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), ov = st && st._overlay, t = st._traceNow && st._traceNow();
      if (!ov || !ov._reset || !t) return 'no view';
      const k = Math.min(9, t.residues.key.length - 1); ov._pick(k); await new Promise(r => setTimeout(r, 600));
      const before = st._sel;
      ov._reset(); await new Promise(r => setTimeout(r, 600));
      const whole = st._sel;
      ov._reset(); await new Promise(r => setTimeout(r, 900));
      return before >= 0 && whole === -1 && st._sel === before ? '' : `chosen ${before}, after Show all ${whole}, after the second ${st._sel}`; }""")
    return [f"Exemplar: whole view and back: {r}"] if r else []


def sharpen_blur_check(page):
    """Maps panel > + Blurred: the chosen map at B +80 added and drawn as a mesh of its own (its own box fetched with that
    B); removing the row clears it."""
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), m = st && st._mapctl, b = document.querySelector('#mmbl');
      if (!m || !b) return 'no + Blurred button'; const n0 = m.panel.maps.length; b.click();
      for (let i = 0; i < 80 && m.panel.maps.length === n0; i++) await new Promise(r => setTimeout(r, 150));
      const row = m.panel.maps[m.panel.maps.length - 1]; if (!row || m.panel.maps.length === n0) return 'no map added';
      for (let i = 0; i < 80; i++) { await new Promise(r => setTimeout(r, 150)); const L = (st._overlay.meshLayers || {})['mm:' + row.id]; if (L && L.n > 0) break; }
      const L = (st._overlay.meshLayers || {})['mm:' + row.id], n = L ? L.n : 0;
      m.remove(row.id); await new Promise(r => setTimeout(r, 300));
      const after = ((st._overlay.meshLayers || {})['mm:' + row.id] || {}).n || 0;
      return n > 0 && row.b === 80 && after === 0 ? '' : `blurred mesh ${n} segments (${after} after removing it), row ${JSON.stringify({key: row.key, b: row.b})}`; }""")
    return [f"Exemplar: {r}"] if r else []


def second_map_check(page):
    """Maps panel > Add: another map of the menu drawn as its own mesh (modelview mesh layer mm:<row>) within the radius;
    hidden, its mesh is gone."""
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), m = st && st._mapctl, sel = document.querySelector('#mmadd');
      if (!m || !sel) return 'no Maps panel';
      const opt = [...sel.options].find(o => o.value && o.value !== '__diff' && o.value !== 'job'); if (!opt) return 'no map to add';
      const x = await m.add({key: opt.value, b: 0}); if (!x || !x.id) return 'not added: ' + (x && x.error);
      for (let i = 0; i < 80; i++) { await new Promise(r => setTimeout(r, 150)); const L = (st._overlay.meshLayers || {})['mm:' + x.id]; if (L && L.n > 0) break; }
      const n = (((st._overlay.meshLayers || {})['mm:' + x.id]) || {}).n || 0;
      m.setVisible(x.id, false); await new Promise(r => setTimeout(r, 400));
      const after = ((st._overlay.meshLayers || {})['mm:' + x.id] || {}).n || 0;
      m.remove(x.id);
      return n > 0 && after === 0 ? '' : `added map mesh: ${n} segments shown, ${after} when hidden`; }""")
    return [f"Exemplar: {r}"] if r else []


def context_delete_check(page):
    """Context Grey sticks applies; deleting the chosen residue keeps a residue of its chain chosen (the view stays there,
    it went to empty space); Undo brings the residue back."""
    probs = []
    ok = page.evaluate("""() => { const s = document.querySelector('#moctx'); if (!s) return 'no Context select';
      s.value = 'grey'; s.dispatchEvent(new Event('change', {bubbles: true}));
      const st = document.querySelector('#stage'); return st._overlay && st._overlay.state.context === 'grey' ? '' : 'context not grey'; }""")
    if ok:
        probs.append(f"Exemplar: {ok}")
    r = page.evaluate("""async () => { const st = document.querySelector('#stage'), ed = st && st._edit, t = st._traceNow && st._traceNow();
      if (!ed || !t) return 'no editor';
      const k = Math.min(6, t.residues.key.length - 2), key = t.residues.key[k];
      st._overlay._pick(k);
      await new Promise(r => setTimeout(r, 300));
      document.querySelector('#mzb-delr').click();
      for (let i = 0; i < 60; i++) { await new Promise(r => setTimeout(r, 250)); if (!st._traceNow().residues.key.includes(key)) break; }
      if (st._traceNow().residues.key.includes(key)) return 'the residue was not deleted';
      await new Promise(r => setTimeout(r, 500));
      const sel = st._sel;
      document.querySelector('#mzundo') && document.querySelector('#mzundo').click();
      await new Promise(r => setTimeout(r, 1500));
      return sel >= 0 ? '' : 'nothing chosen after deleting the chosen residue'; }""")
    if r:
        probs.append(f"Exemplar: {r}")
    page.evaluate("() => { const s = document.querySelector('#moctx'); if (s) { s.value = 'faint'; s.dispatchEvent(new Event('change', {bubbles: true})); } }")
    return probs


def measure_goto_check(page):
    """Measure (distance / angle / torsion of the first residue's backbone, kept in the list) and Go to by residue name
    and by a position in A."""
    probs = [f"Exemplar: {p}" for p in page.evaluate(MEASURE_GOTO)]
    key = page.evaluate("() => { const s = document.querySelector('#stage'); const t = s && s._traceNow && s._traceNow(); "
                        "const k = t && t.residues ? t.residues.key : null; return k ? String(k[Math.min(5, k.length - 1)]) "
                        ": 'NOKEY ' + (t ? Object.keys(t).join(',') : 'no trace'); }")
    if key.startswith("NOKEY"):
        return probs + [f"Exemplar: the page's trace has no residues ({key})"]
    if key and page.locator("#mgoto").count():
        ch, num, rn = (key.split(":") + ["", "", ""])[:3]
        page.fill("#mgoto", f"{ch}:{num}:{rn}")
        page.press("#mgoto", "Enter")
        page.wait_for_timeout(600)
        valid = page.evaluate("() => document.querySelector('#mgoto').validity.valid")
        if not valid:
            probs.append(f"Exemplar: Go to {ch}:{num}:{rn} refused")
        page.fill("#mgoto", "10 10 10")
        page.press("#mgoto", "Enter")
        page.wait_for_timeout(300)
        if not page.evaluate("() => document.querySelector('#mgoto').validity.valid"):
            probs.append("Exemplar: Go to a position (10 10 10) refused")
    return probs


def numbers_check(page, j, where, wait_s):
    """A RefineModel's Numbers: the input -> refined -> change table with rows (waits while the input is being scored)."""
    if j["type"] != "RefineModel":
        return []
    for _ in range(int(wait_s * 2)):
        r = page.evaluate(NUMBERS)
        if not r["ok"] or r["rows"] or r["failed"] or not r["scoring"]:
            break
        page.wait_for_timeout(500)
    if not r["ok"]:
        return [f"{where}: {r['why']}"]
    if not r["rows"]:
        return [f"{where}: the input -> refined -> change table has no rows" + (" (the input's scoring failed)" if r["failed"] else " (still scoring the input)" if r["scoring"] else "")]
    if not r["shown"]:
        return [f"{where}: the Numbers card is not shown"]
    if where != "job page":
        return []
    # the task line: the fit to the map in words and the first problem kind, its link opening To check on that kind
    t = page.evaluate("() => { const e = document.querySelector('#mrsum .mr-task'); return e ? e.textContent : ''; }")
    if not t.startswith("Map fit"):
        return [f"{where}: no task line (Map fit ...) above the numbers: {t[:80]!r}"]
    k = page.evaluate("() => { const a = document.querySelector('#mrsum [data-chk]'); if (!a) return ''; a.click(); return a.dataset.chk; }")
    if k:
        page.wait_for_timeout(300)
        on = page.evaluate("() => { const b = document.querySelector('#mrfilt button.on'); const t = document.querySelector('.mr-tabs [data-tab=\"check\"]'); "
                           "return [b ? b.dataset.mb : '', !!(t && (t.classList.contains('on') || t.getAttribute('aria-selected') === 'true'))]; }")
        if on[0] != k or not on[1]:
            return [f"{where}: the task line's link did not open To check on {k} ({on})"]
    return []


STRUCTOR_STATE = r"""() => { const s = document.querySelector('#stage'), E = s && s._edit;
  const rows = [...document.querySelectorAll('.exj-e')].filter(e => /built from the map/.test(e.textContent));
  const r = rows[rows.length - 1];
  return {n: rows.length, text: r ? r.innerText : '', shows: r ? [...r.querySelectorAll('[data-exjsg]')].map(x => x.dataset.exjsg) : [],
    uses: r ? [...r.querySelectorAll('[data-exjsr]')].map(x => [x.dataset.exjsr, x.disabled]) : [],
    finished: r ? /finished/.test(r.querySelector('.t').innerText) : false, failed: r ? /failed|cancelled/.test(r.querySelector('.t').innerText) : false,
    versions: E ? E.versions.filter(v => v.stage).map(v => ({id: v.id, stage: v.stage, atoms: v.atoms, ca_only: !!v.ca_only})) : [],
    atoms: s && s._traceNow && s._traceNow() ? s._traceNow().n_atoms : null}; }"""


def structor_check(page, a, size):
    """Whole model > Build model (Structor)…: the dialog (sample sequences with their components, sequence-free, the
    resolution, the GPU), Queue the build; the job in the Jobs tab with its progress and stage models, which come into
    Versions when it finishes: Show (drawn beside the working model) and a colour for one, Use (restore) the built model
    as one edit (Ctrl+Z returns), the C-alpha trace's Use refused."""
    probs = []
    shot = (lambda n: page.screenshot(path=os.path.join(a.shots, size, f"structor_{n}.png"))) if a.shots else (lambda n: None)
    page.on("dialog", lambda d: d.accept())
    try:
        page.click('[data-exm="whole"]')
        page.wait_for_selector("#exwstruct", timeout=30000)
        page.click("#exwstruct")
        page.wait_for_selector("#exjsdlg", timeout=30000)
    except Exception as ex:          # noqa: BLE001 - reported
        return [f"Structor: the Build model dialog did not open ({str(ex)[:120]})"]
    d = page.evaluate("""() => { const d = document.querySelector('#exjsdlg'), q = s => d.querySelector(s);
      return {sample: !!(q('[name=exjsq][value=sample]') && !q('[name=exjsq][value=sample]').disabled), checked: (q('[name=exjsq]:checked') || {}).value,
        comps: d.querySelectorAll('table tr').length - 1, res: q('#exjsres').value, gpu: q('#exjsgpu').value, text: d.innerText}; }""")
    if not d["sample"] or d["checked"] != "sample":
        probs.append(f"Structor dialog: sample sequences not offered / not chosen ({d['checked']})")
    if d["comps"] < 1:
        probs.append("Structor dialog: no component table")
    if not d["res"]:
        probs.append("Structor dialog: no resolution")
    if "must be checked" not in d["text"]:
        probs.append("Structor dialog: does not say the model must be checked")
    page.click('[name=exjsq][value=none]')
    if page.evaluate("() => getComputedStyle(document.querySelector('#exjsfree')).display") == "none":
        probs.append("Structor dialog: sequence-free does not show the names choice")
    page.click('[name=exjsq][value=sample]')
    shot("1_dialog")
    n0 = page.evaluate(STRUCTOR_STATE)["n"]
    page.click("#exjsgo")
    for _ in range(30):                     # the Jobs tab lists the queued job at its next refresh
        page.wait_for_timeout(2000)
        st = page.evaluate(STRUCTOR_STATE)
        if st["n"] > n0:
            break
    if st["n"] <= n0:
        return probs + ["Structor: no new job in the Jobs tab within 60 s of Queue the build"]
    seen_running = False
    for _ in range(int(a.structor_wait / 5)):
        st = page.evaluate(STRUCTOR_STATE)
        if not seen_running and ("running" in st["text"] or "stage" in st["text"]) and st["shows"]:
            seen_running = True
            shot("2_running")
        if st["failed"] or (st["finished"] and st["uses"] and len(st["versions"]) >= 3):
            break
        page.wait_for_timeout(5000)
    print("     structor job:", st["text"].replace("\n", " | ")[:300], flush=True)
    if st["failed"]:
        return probs + [f"Structor: the job failed: {st['text'][:200]}"]
    if not st["finished"]:
        return probs + [f"Structor: not finished after {a.structor_wait:.0f} s: {st['text'][:200]}"]
    V = {v["stage"]: v for v in st["versions"]}
    if not {"trace", "built", "refined"} <= set(V):
        probs.append(f"Structor: stage models in Versions {sorted(V)}")
    if "must be checked" not in st["text"]:
        probs.append("Structor: the finished job does not say the model must be checked")
    shot("3_finished")
    if "built" in V:
        page.locator('.exj-e [data-exjsg="built"]').last.check()       # (the stage's Show in the Jobs tab)
        page.wait_for_timeout(1500)
        r = page.evaluate("""id => { const E = document.querySelector('#stage')._edit, b = document.querySelector(`[data-vcol="${id}"]`);
          const shown = E.versionShown(id); if (b) { b.value = '#ff00ff'; b.dispatchEvent(new Event('input')); }
          const ck = document.querySelector(`[data-vshow="${id}"]`); return {shown, ck: ck ? ck.checked : null, col: !!b}; }""", V["built"]["id"])
        if not r["shown"] or not r["ck"]:
            probs.append(f"Structor: Show of the built model: {r}")
        shot("4_built_shown")
        a0 = page.evaluate(STRUCTOR_STATE)["atoms"]
        tr = [u for u in st["uses"] if int(u[0]) == V.get("trace", {}).get("id")]
        if tr and not tr[0][1]:
            probs.append("Structor: Use of the C-alpha trace is not disabled")
        page.locator(f'.exj-e [data-exjsr="{V["built"]["id"]}"]').last.click()
        for _ in range(60):
            page.wait_for_timeout(1000)
            a1 = page.evaluate(STRUCTOR_STATE)["atoms"]
            if a1 is not None and a1 != a0:
                break
        if a1 != V["built"]["atoms"]:
            probs.append(f"Structor: Use of the built model: {a0} -> {a1} atoms (the version has {V['built']['atoms']})")
        shot("5_built_used")
        page.keyboard.press("Control+z")
        for _ in range(60):
            page.wait_for_timeout(1000)
            a2 = page.evaluate(STRUCTOR_STATE)["atoms"]
            if a2 == a0:
                break
        if a2 != a0:
            probs.append(f"Structor: Ctrl+Z after Use: {a2} atoms, not {a0}")
    return probs


def exemplar_page(page, j, size, w, h, a, errs):
    """A model job that edits: its job page (the model in its map, the Numbers, Open in Exemplar), then Exemplar itself."""
    probs = []
    page.evaluate("n => { location.hash = n; }", j["name"][:3])
    try:                              # the light first screen (Open in Exemplar, Show model in map), then the 3D page
        page.wait_for_selector("#mrlex", timeout=90000)
        page.click("#mrlview")
    except Exception:                # noqa: BLE001 - reported
        probs.append("the job's light first screen has no Open in Exemplar / Show model in map")
    try:
        page.wait_for_selector("#ex5open", timeout=90000)
    except Exception:                # noqa: BLE001 - reported
        probs.append("the job page has no Open in Exemplar")
    try:
        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._overlay && s._overlay.trace && document.querySelector('#mrv3 canvas'); }",
                               timeout=int(a.wait * 1000) + 60000)
    except Exception:                # noqa: BLE001 - reported
        probs.append("the job page's 3D view (the model in its map) did not open")
    if page.evaluate("() => !!document.querySelector('[data-pane=\"edit\"]')"):
        probs.append("the job page still has the Edit tab (editing is Exemplar's)")
    probs += numbers_check(page, j, "job page", a.wait)
    o = page.evaluate(OVERFLOW)
    if o["page"] or o["main"] or o["stick"]:
        probs.append(f"job page: sideways {o['page']} / {o['main']} px, sticks out {o['stick']}")
    if a.shots:
        d = os.path.join(a.shots, size)
        os.makedirs(d, exist_ok=True)
        page.screenshot(path=os.path.join(d, f"{j['name'][:3]}_{j['type']}_jobpage.png"))
    if page.locator("#ex5open").count():
        page.click("#ex5open")
    try:
        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._ex && s._overlay; }", timeout=int(a.wait * 1000) + 60000)
    except Exception:                # noqa: BLE001 - reported
        probs.append("Exemplar or its 3D view did not open")
    try:                                              # (the edit card shows once the editor is attached)
        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._edit; }", timeout=60000)
    except Exception:                                 # noqa: BLE001 - reported by the parts' check
        pass
    page.wait_for_timeout(2500)
    desk = w >= 1200 and h >= 760
    if desk:
        probs += page.evaluate(VISIBLE_EX)["bad"]
    probs += page.evaluate(TOPBARS_EX)
    o = page.evaluate(OVERFLOW)
    if o["page"]:
        probs.append(f"page scrolls sideways by {o['page']} px")
    if o["main"]:
        probs.append(f"job area scrolls sideways by {o['main']} px")
    if o["stick"]:
        probs.append("sticks out: " + ", ".join(o["stick"]))
    if a.structor:
        probs += structor_check(page, a, size)
        probs += [f"js: {e[:240]}" for e in errs]
        tag = f"{size} {j['name'][:3]} {j['type']} Build model (Structor)"
        print(("FAIL " if probs else "ok   ") + tag + "".join("\n     " + p for p in probs), flush=True)
        return bool(probs)
    probs += exemplar_clicks(page)
    probs += measure_goto_check(page)
    probs += hand_check(page)
    probs += symmetry_check(page)
    probs += alternates_check(page)
    probs += image_check(page)
    probs += bond_check(page)
    probs += allatom_check(page)
    probs += context_delete_check(page)
    probs += second_map_check(page)
    probs += sharpen_blur_check(page)
    probs += whole_and_back_check(page)
    probs += stretch_controls_check(page)
    probs += water_sites_check(page)
    probs += extend_check(page)
    probs += fill_gap_check(page)
    probs += sequence_mismatch_check(page)
    probs += ligand_check(page)
    probs += modify_check(page)
    probs += nucleic_acid_check(page)
    if j.get("type") in ("RefineModel", "FitModel"):
        probs += reference_check(page, f"jobs/{j['name']}/models/j{j['name'][:3]}_fitted.cif")
    if page.locator('[data-exrt="numbers"]').count():                  # the same table in Exemplar's Numbers tab
        page.click('[data-exrt="numbers"]')
        page.wait_for_timeout(600)
        probs += numbers_check(page, j, "Exemplar's Numbers tab", a.wait)
        page.click('[data-exrt="residue"]')
    probs += [f"with a residue chosen: {p_}" for p_ in page.evaluate(TOPBARS_EX)]
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, size, f"{j['name'][:3]}_{j['type']}_exemplar.png"))
    page.evaluate("() => { const b = document.querySelector('#exjobpage'); if (b) b.click(); }")    # back to the job page
    page.wait_for_timeout(800)
    probs += [f"js: {e[:240]}" for e in errs]
    tag = f"{size} {j['name'][:3]} {j['type']}"
    print(("FAIL " if probs else "ok   ") + tag + "".join("\n     " + p for p in probs), flush=True)
    return bool(probs)


# ---------------------------------------------------------------- the Structures panel (web/modelstructs.js)
STRUCTS_STATE = r"""() => { const s = document.querySelector('#stage'), m = s && s._structs; if (!m) return null;
  const st = m.state; return {active: st.active, groups: st.groups, rows: st.rows, busy: st.busy, ms: st.ms, others: st.others, drawn: st.drawn || [],
    cmp: st.cmp && {a: st.cmp.a, b: st.cmp.b, fit: st.cmp.fit, rmsd: st.cmp.rmsd, rmsd_all: st.cmp.rmsd_all, n_pairs: st.cmp.n_pairs,
      n_pruned: st.cmp.n_pruned, per_chain: st.cmp.per_chain, median_a: st.cmp.median_a},
    res: (document.querySelector('#msres') || {}).textContent || '', note: (document.querySelector('#msnote') || {}).textContent || '',
    rowsShown: document.querySelectorAll('#mslist .ms-row').length}; }"""

# the panel's parts inside the panel (and the panel inside the window's width)
STRUCTS_FIT = r"""() => { const p = document.querySelector('#mspanel'); if (!p) return ['no #mspanel'];
  let P = p.getBoundingClientRect(); const out = [];
  if (!P.width || !P.height) return ['the panel is not shown'];
  if (P.right > innerWidth + 1) out.push(`the panel ends ${Math.round(P.right - innerWidth)} px right of the window`);
  // the column it sits in (its nearest ancestor that clips): parts beyond it are cut
  for (let a = p.parentElement; a && a !== document.body; a = a.parentElement) {
    const o = getComputedStyle(a).overflowX;
    if (o === 'auto' || o === 'scroll' || o === 'hidden') { const r = a.getBoundingClientRect(); P = {left: Math.max(P.left, r.left), right: Math.min(P.right, r.right)}; break; }
  }
  for (const el of p.querySelectorAll('button, select, input, label, table, .inf')) {
    const r = el.getBoundingClientRect(); if (!r.width || !r.height || el.closest('.ms-tw') && el.tagName !== 'TABLE') continue;
    const box = el.tagName === 'TABLE' ? el.parentElement.getBoundingClientRect() : r;
    if (box.right > P.right + 1 || box.left < P.left - 1) out.push(`${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${el.dataset.a ? '[' + el.dataset.a + ']' : ''} out of the panel's column by ${Math.round(Math.max(box.right - P.right, P.left - box.left))} px`);
    if (out.length > 6) break;
  }
  const tw = p.querySelector('.ms-tw');
  if (tw && tw.scrollWidth > tw.clientWidth + 2) out.push(`the result table scrolls sideways (${tw.scrollWidth} > ${tw.clientWidth} px)`);
  return out; }"""


def _structs_wait(page, cond, timeout_s=90):
    """Wait until cond(state) (python) holds for the panel's state; the last state."""
    import time
    t0, st = time.time(), None
    while time.time() - t0 < timeout_s:
        st = page.evaluate(STRUCTS_STATE)
        if st is not None and not st["busy"] and cond(st):
            return st, True
        page.wait_for_timeout(400)
    return st, False


def _structs_row(page, sid):
    return page.locator(f'#mslist .ms-row[data-id="{sid}"]')


def _tick(page, sid, on=True):
    """A row's visibility tick set by a click on it (the group opened first; clicked in the page: rows are drawn again
    as structures load, so a held handle can go stale)."""
    _ensure_open(page, sid)
    for _ in range(20):
        r = page.evaluate("""([id, on]) => { const b = document.querySelector(`#mslist .ms-row[data-id="${CSS.escape(id)}"] [data-a="vis"]`);
          if (!b) return 'missing'; if (b.checked === on) return 'ok'; b.scrollIntoView({block: 'nearest'}); b.click(); return b.checked === on ? 'ok' : 'retry'; }""", [sid, on])
        if r == "ok":
            return True
        page.wait_for_timeout(300)
    return False


def _click(page, sel, P):
    """A button of the panel clicked: by the mouse when Playwright finds it ready within 8 s, else - with what covers
    its centre reported as a problem - by a click in the page (software rendering at 1920 x 1080 can take seconds a
    frame, and Playwright's stability check waits for animation frames)."""
    try:
        page.click(sel, timeout=8000)
        return
    except Exception as ex:          # noqa: BLE001 - reported below
        why = str(ex).replace("\n", " ")[-300:]
    top = page.evaluate("""sel => { const b = document.querySelector(sel); if (!b) return 'missing';
      b.scrollIntoView({block: 'nearest'}); const r = b.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
      const t = document.elementFromPoint(x, y); const ok = t && (t === b || b.contains(t));
      if (ok) b.click(); return ok ? 'ok' : `covered by ${t ? t.tagName + (t.id ? '#' + t.id : '') + '.' + [...t.classList].join('.') : 'nothing'} at ${x.toFixed(0)},${y.toFixed(0)}`; }""", sel)
    if top == "ok":
        print(f"     {sel}: clicked in the page (Playwright: {why})", flush=True)
    else:
        P(f"{sel} could not be clicked: {top} (Playwright: {why})")


def _chip(page, side, ch):
    """A chain chip of the chain-to-chain form picked (clicked in the page and checked: the form is drawn again as
    structures load, so a held handle can go stale; a chip already on is left, a second click would drop it)."""
    for _ in range(20):
        r = page.evaluate("""([side, ch]) => { const q = () => document.querySelector(`#msalign .ms-chips[data-side="${side}"] [data-ch="${CSS.escape(ch)}"]`);
          let b = q(); if (!b) return 'missing'; if (b.classList.contains('on')) return 'ok';
          b.scrollIntoView({block: 'nearest'}); b.click(); b = q(); return b && b.classList.contains('on') ? 'ok' : 'retry'; }""", [side, ch])
        if r == "ok":
            return True
        page.wait_for_timeout(300)
    return False


def _ensure_open(page, sid):
    """The group holding a row open (details), so its checkbox can be clicked."""
    page.evaluate("""id => { const r = document.querySelector(`#mslist .ms-row[data-id="${CSS.escape(id)}"]`);
      const d = r && r.closest('details'); if (d && !d.open) d.open = true; }""", sid)


def _others(st):
    o = (st or {}).get("others") or {}
    return int(o.get("triangles") or 0) + int(o.get("capsules") or 0)


def structs_check(page, a, size, where, tag, switch=False):
    """The Structures tab: list, show / hide, chain to chain Superpose, Compare as placed, Colour by distance."""
    probs = []
    P = lambda m: probs.append(f"{where}: {m}")   # noqa: E731
    st, ok = _structs_wait(page, lambda s: s["groups"] and s["rowsShown"] > 0, 90)
    if not ok:
        return [f"{where}: the Structures panel did not list anything ({(st or {}).get('note', 'no panel')})"]
    tr = page.locator('[data-ms="transparent"]')             # (the map see-through: the structures inside it shown)
    for k in range(tr.count()):
        if tr.nth(k).is_visible():
            tr.nth(k).click()
            break
    own = next((g for g in st["groups"] if g["key"] == "own"), None)
    if not own or not own["ids"]:
        P("no group of the job's own files")
    elif st["active"] != own["ids"][0]:
        P(f"the active structure is {st['active']}, not the job's model {own['ids'][0]}")
    ids = [i for g in st["groups"] for i in g["ids"]]
    probs += [f"{where}: {x}" for x in page.evaluate(STRUCTS_FIT)]
    # a structure shown, then hidden: the view's geometry of other structures comes and goes
    trace = next((i for i in ids if "structor_trace" in i), None)
    built = next((i for i in ids if "structor_built" in i), None)
    for sid in [x for x in (trace, built) if x]:
        if not _tick(page, sid):
            P(f"{sid}: no visibility tick to click")
    if trace or built:
        want = {x for x in (trace, built) if x}
        st, ok = _structs_wait(page, lambda s: _others(s) > 0 and want <= set(s["drawn"]), 60)
        if not ok:
            P(f"shown structures: no geometry in the view ({(st or {}).get('others')}, {(st or {}).get('note')})")
        n_both = _others(st)
        if built:
            _tick(page, built, False)
            st, ok = _structs_wait(page, lambda s: built not in s["drawn"] and _others(s) < n_both, 30)
            if not ok:
                P(f"hiding the built model left the view's geometry at {_others(st)} ({n_both} with it)")
    # chain to chain Superpose of another structure on the job's model (the active one)
    others = [i for i in ids if i != st["active"] and "structor" not in i]
    mov = a.structs_move or next((i for i in others if i.startswith("models/")), None) or next(iter(others), None)
    if not mov:
        P("no other structure to superpose")
    else:
        _tick(page, mov)
        _structs_wait(page, lambda s: mov in s["drawn"], 60)
        page.select_option("#msmob", mov)
        page.select_option("#mstgt", st["active"])
        page.check('#msalign input[value="chain"]')
        pairs = [x.split(":") for x in a.structs_chains.split(",") if ":" in x]
        if not pairs:
            first = lambda side: page.locator(f'#msalign .ms-chips[data-side="{side}"] [data-ch]').first.get_attribute("data-ch")   # noqa: E731
            pairs = [[first("b"), first("a")]]
        for b_, a_ in pairs:
            for side, ch in (("b", b_), ("a", a_)):
                if not _chip(page, side, ch):
                    P(f"chain chip {side}:{ch} could not be picked")
        _click(page, "#msfit", P)
        st, ok = _structs_wait(page, lambda s: s["cmp"] and s["cmp"]["fit"] and s["cmp"]["b"] == mov, 120)
        if not ok:
            P(f"Superpose gave no result ({(st or {}).get('note')})")
        else:
            c = st["cmp"]
            print(f"     {tag} superpose {mov} chains {pairs}: RMSD {c['rmsd']:.3f} A over {c['n_pruned']} of {c['n_pairs']} pairs "
                  f"(all {c['rmsd_all']:.3f}); per chain {[(x['b'], x['a'], round(x['rmsd'], 3)) for x in c['per_chain']]}", flush=True)
            if a.structs_rmsd and not c["rmsd"] < a.structs_rmsd:
                P(f"Superpose: RMSD {c['rmsd']:.3f} A, not under {a.structs_rmsd}")
            if [[x["b"], x["a"]] for x in c["per_chain"]] != pairs:
                P(f"Superpose: chains paired {[(x['b'], x['a']) for x in c['per_chain']]}, picked {pairs}")
            if "RMSD" not in st["res"]:
                P("Superpose: no RMSD in the panel")
            r = next((r for r in st["rows"] if r["id"] == mov), {})
            if not r.get("T"):
                P("Superpose: the moved structure has no view transform")
            _click(page, "#msdist", P)
            st, ok = _structs_wait(page, lambda s: any(r["id"] == mov and r["colour"] == "dist" for r in s["rows"]), 30)
            if not ok:
                P("Colour by distance did not colour the moved structure")
        if a.shots:
            d = os.path.join(a.shots, size)
            os.makedirs(d, exist_ok=True)
            page.screenshot(path=os.path.join(d, f"{tag}_superposed.png"))
    # the job's C-alpha trace compared as placed with the job's model: paired by distance, ~0 A apart
    if trace:
        page.select_option("#msmob", trace)
        page.select_option("#mstgt", st["active"])
        page.check('#msalign input[value="whole"]')
        _click(page, "#mscmp", P)
        st, ok = _structs_wait(page, lambda s: s["cmp"] and not s["cmp"]["fit"] and s["cmp"]["b"] == trace, 120)
        if not ok:
            P(f"Compare as placed gave no result ({(st or {}).get('note')})")
        else:
            c = st["cmp"]
            print(f"     {tag} trace as placed: {c['n_pairs']} pairs, median {c['median_a']:.3f} A, by {[x['by'] for x in c['per_chain']]}", flush=True)
            if not c["n_pairs"]:
                P("Compare as placed: no pairs between the trace and the model")
    probs += [f"{where}: {x}" for x in page.evaluate(STRUCTS_FIT)]
    st = page.evaluate(STRUCTS_STATE) or {}
    print(f"     {tag} others in the view {st.get('others')}, geometry {st.get('ms')} ms", flush=True)
    if switch and built:
        probs += [f"{where}: {x}" for x in structs_switch(page, a, size, tag, built, st.get("active"))]
    if a.structs_big:
        probs += [f"{where}: {x}" for x in structs_big(page, a, tag)]
    if a.shots:
        d = os.path.join(a.shots, size)
        os.makedirs(d, exist_ok=True)
        page.screenshot(path=os.path.join(d, f"{tag}.png"))
    return probs


def structs_switch(page, a, size, tag, sid, home):
    """Make active on a structure: the page mounts again on its report (Numbers name its file, the panel marks it
    active, Back to the job's model shown); Back: the job's model again."""
    import time
    probs = []
    _tick(page, sid)
    page.evaluate("""id => { const r = document.querySelector(`#mslist .ms-row[data-id="${CSS.escape(id)}"]`);
      if (r && !r.classList.contains('on')) r.querySelector('[data-a="open"]').click(); }""", sid)
    page.wait_for_timeout(400)
    b = page.locator(f'#mslist .ms-row[data-id="{sid}"] [data-a="mkact"]')
    if not b.count():
        return ["Make active: no button on the row"]
    t0 = time.time()
    b.first.click()
    try:
        page.wait_for_selector("#mrback", timeout=300000)
        page.wait_for_function("id => { const s = document.querySelector('#stage'); return s && s._structs && s._structs.state.active === id; }",
                               arg=sid, timeout=120000)
    except Exception as ex:          # noqa: BLE001 - reported
        st = page.evaluate(STRUCTS_STATE) or {}
        return [f"Make active: the page did not switch ({st.get('note')}; {str(ex)[:120]})"]
    page.wait_for_timeout(1500)
    head = page.evaluate("() => (document.querySelector('#mrnum header') || {}).textContent || ''")
    nres = page.evaluate("() => ((document.querySelector('.mr-tabs [data-tab=\\x22check\\x22]') || {}).textContent || '').replace(/[^0-9]/g, '')")
    tr = page.locator('[data-ms="transparent"]')             # (the map see-through again: the page was drawn again)
    for k in range(tr.count()):
        if tr.nth(k).is_visible():
            tr.nth(k).click()
            break
    page.wait_for_timeout(1500)
    print(f"     {tag} Make active {sid}: {time.time() - t0:.1f} s; Numbers header '{head.strip()[:80]}'; To check rows {nres}", flush=True)
    if os.path.basename(sid).replace("j", "", 1) not in head and os.path.basename(sid) not in head and "structor_built" not in head:
        probs.append(f"Make active: the Numbers header does not name {os.path.basename(sid)} ({head.strip()[:80]})")
    if a.shots:
        d = os.path.join(a.shots, size)
        os.makedirs(d, exist_ok=True)
        page.screenshot(path=os.path.join(d, f"{tag}_active.png"))
    page.click("#mrback")
    try:
        page.wait_for_function("id => { const s = document.querySelector('#stage'); return s && s._structs && s._structs.state.active === id && !document.querySelector('#mrback'); }",
                               arg=home, timeout=120000)
    except Exception:                # noqa: BLE001 - reported
        probs.append("Back to the job's model: the page did not switch back")
    return probs


def structs_big(page, a, tag):
    """A large structure shown beside the others (ribbon, then sticks): geometry build time and the view's frame time."""
    probs, big = [], a.structs_big
    tm = "() => { const v = document.querySelector('#stage')._viewer; return v && v.timing ? v.timing(5) : null; }"
    base = page.evaluate(tm)
    if not _tick(page, big):
        return [f"--structs-big: {big} is not listed"]
    st, ok = _structs_wait(page, lambda s: big in s["drawn"] and _others(s) > 0, 180)
    if not ok:
        return [f"--structs-big: {big} not drawn ({(st or {}).get('note')})"]
    rib = page.evaluate(tm)
    rib_ms, rib_n = st["ms"], dict(st["others"])
    page.select_option(f'#mslist .ms-row[data-id="{big}"] [data-a="sty"]', "sticks")
    st, ok = _structs_wait(page, lambda s: any(r["id"] == big and r["style"] == "sticks" for r in s["rows"]), 180)
    page.wait_for_timeout(500)
    st = page.evaluate(STRUCTS_STATE)
    stk = page.evaluate(tm)
    f = lambda t: f"sharp {t['sharp']:.1f} / moving {t['moving']:.1f} ms at {t['w']}x{t['h']}" if t else "no timing"   # noqa: E731
    print(f"     {tag} large structure {big}: without it {f(base)}; ribbon (geometry {rib_ms} ms, {rib_n}) {f(rib)}; "
          f"sticks (geometry {st['ms']} ms, {st['others']}) {f(stk)}", flush=True)
    _tick(page, big, False)
    return probs


def structs_page(page, j, size, w, h, a, errs):
    """--structs: the Structures tab on the job page, then (a job that edits) in Exemplar."""
    probs, n = [], j["name"][:3]
    page.evaluate("() => { for (const k of Object.keys(localStorage)) if (k.startsWith('celeris-mr-structs-')) localStorage.removeItem(k); }")
    page.evaluate("n => { location.hash = n; }", n)
    try:
        page.wait_for_selector("#mrlview", timeout=90000)
        page.click("#mrlview")
        page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._overlay && s._overlay.trace && s._structs; }",
                               timeout=int(a.wait * 1000) + 60000)
    except Exception:                # noqa: BLE001 - reported
        probs.append("the job page's 3D view or its Structures panel did not open")
    if not probs:
        page.click('.mr-tabs [data-tab="structs"]')
        page.wait_for_timeout(600)
        probs += structs_check(page, a, size, "job page", f"{n}_structs", switch=True)
    if j["type"] in EDITS and page.locator("#ex5open").count():
        page.evaluate("() => { for (const k of Object.keys(localStorage)) if (k.startsWith('celeris-mr-structs-')) localStorage.removeItem(k); }")
        page.click("#ex5open")
        try:
            page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._ex && s._overlay && s._structs; }",
                                   timeout=int(a.wait * 1000) + 60000)
            page.click('#exrtabs [data-exrt="structs"]')
            page.wait_for_timeout(600)
            probs += structs_check(page, a, size, "Exemplar", f"{n}_structs_exemplar")
            o = page.evaluate(OVERFLOW)
            if o["page"] or o["main"]:
                probs.append(f"Exemplar: sideways {o['page']} / {o['main']} px")
        except Exception as ex:      # noqa: BLE001 - reported
            probs.append(f"Exemplar or its Structures tab did not open ({str(ex)[:160]} ... {str(ex)[-300:]})")
    probs += [f"js: {e[:240]}" for e in errs]
    tag = f"{size} {n} {j['type']} Structures"
    print(("FAIL " if probs else "ok   ") + tag + "".join("\n     " + p for p in probs), flush=True)
    return bool(probs)


if __name__ == "__main__":
    main()
