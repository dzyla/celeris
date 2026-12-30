# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Ligand restraints form path and page in a real browser on the CPU: a job made through the dashboard's own route with a
bare SMILES (no code, no model) runs to its end, names the compound LG1 and writes its restraint CIF under that code; its
page shows the 2D drawing and the 3D conformer (web/ligview.js) side by side at one size, drawn (not blank), with a selector for
the second compound, the Hydrogens button changing the atoms drawn, and the figure instead of the 3D view without WebGL2.
Set CELERIS_TEST_SHOTS=DIR to keep a screenshot of the panel."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytest.importorskip("rdkit")
IBU = "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"
# a browser without WebGL2 (the browser's own getContext kept first, then replaced: every other context still works)
NO_WEBGL2 = ("HTMLCanvasElement.prototype.__g = HTMLCanvasElement.prototype.getContext;"
             "HTMLCanvasElement.prototype.getContext = function (t, ...a) { return t === 'webgl2' ? null : HTMLCanvasElement.prototype.__g.call(this, t, ...a); };")
GL = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
XHTML = "http://www.w3.org/1999/xhtml"
ATOMS = dict(atoms=[dict(name="C1", el="C", xyz=[0, 0, 0]), dict(name="O1", el="O", xyz=[1.4, 0, 0])], bonds=[[0, 1, 1]], torsions=[], chiral=[])


def _panel(browser, svg, files=True):
    """A page holding only the panel's two scripts and a job whose conformers.json is one compound with this drawing: the
    page, and what mount answered."""
    pg = browser.new_page(viewport={"width": 1000, "height": 700})
    pg.set_default_timeout(20000)
    conf = json.dumps(dict(compounds=[dict(ATOMS, code="LG1", svg=svg)]))

    def serve(route):
        u = route.request.url.split("?")[0]
        if u.endswith("/conformers.json"):
            route.fulfill(status=200, content_type="application/json", body=conf)
        elif u.endswith(".js"):
            with open(os.path.join(WEB, u.rsplit("/", 1)[1]), encoding="utf-8") as f:
                route.fulfill(status=200, content_type="text/javascript", body=f.read())
        elif u.endswith("/gone"):
            route.fulfill(status=200, content_type="text/html", body="<body>gone</body>")
        else:
            route.fulfill(status=200, content_type="text/html", body='<body><p id="other">page</p><div id="box"></div>'
                          '<script src="/ligview.js"></script><script src="/ligrestr.js"></script></body>')
    pg.route("**/*", lambda route: serve(route))
    pg.goto("http://panel.test/")
    job = dict(files=[dict(path="jobs/001/j001_conformers.json")] if files else [dict(path="jobs/001/j001_compound_LG1.png")])
    ok = pg.evaluate("job => CelerisLigRestr.mount(document.getElementById('box'), {job, file: p => '/conformers.json'})", job)
    return pg, ok


def _chromium(pw):
    try:
        return pw.chromium.launch(args=GL)
    except Exception as ex:                              # noqa: BLE001 - no browser installed
        if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
            pytest.skip("needs playwright's Chromium")
        raise


def test_the_drawing_of_a_project_file_is_shown_inert():
    """conformers.json is a file of the project: whatever its `svg` holds, the page shows shapes only. An HTML element
    inside the SVG (an iframe with a script address or a document, a style sheet, a redirect, a form) is live once it is in
    the page, as are scripts, event attributes and links; RDKit's own drawing keeps every bond."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    from rdkit import Chem
    from celeris import ligandrestraints as lr
    svg = lambda body, attr="": f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"{attr}>{body}<path d="M 1,1 L 9,9" style="stroke:currentColor"/></svg>'
    bad = {
        "iframe address": svg(f'<h:iframe xmlns:h="{XHTML}" src="javascript:parent.__ran=1"/>'),
        "iframe document": svg(f'<h:iframe xmlns:h="{XHTML}" srcdoc="&lt;script&gt;parent.__ran=1&lt;/script&gt;"/>'),
        "html image": svg(f'<h:img xmlns:h="{XHTML}" src="/none.png" onerror="window.__ran=1"/>'),
        "html style": svg(f'<h:style xmlns:h="{XHTML}">#other{{display:none}}</h:style>'),
        "svg style": svg('<style>#other{display:none}</style>'),
        "redirect": svg(f'<h:meta xmlns:h="{XHTML}" http-equiv="refresh" content="0;url=http://panel.test/gone"/>'),
        "form": svg(f'<h:form xmlns:h="{XHTML}" action="/gone"><h:button>x</h:button></h:form>'),
        "script": svg('<script>window.__ran=1</script>'),
        "event": svg('<rect width="5" height="5" onclick="window.__ran=1"/>', ' onload="window.__ran=1"'),
        "link": svg('<a href="javascript:window.__ran=1"><text y="5">x</text></a>'),
        "use": svg('<use href="http://panel.test/gone#x"/><image href="http://panel.test/gone"/>'),
        "foreign": svg('<foreignObject width="10" height="10"><body xmlns="http://www.w3.org/1999/xhtml"><iframe src="javascript:parent.__ran=1"></iframe></body></foreignObject>'),
        "paint address": svg('<rect width="5" height="5" style="fill:url(http://panel.test/gone#p)" id="other" class="lr-cell"/>'),
    }
    real = lr._svg_2d(Chem.AddHs(Chem.MolFromSmiles(IBU)))
    assert real.count("<path") > 10
    seen = {}
    with sync_playwright() as pw:
        b = _chromium(pw)
        for name, text in bad.items():
            pg, ok = _panel(b, text)
            pg.wait_for_function("() => document.querySelector('#lr3d')._lv && document.querySelector('#lr3d')._lv.frames() > 0")
            pg.wait_for_timeout(400)                    # (a redirect or a frame's script would have run by now)
            seen[name] = dict(ok=ok, url=pg.url) if "gone" in pg.url else dict(ok=ok, url=pg.url, **pg.evaluate("""() => {
                const all = [...document.querySelectorAll('.lr-svg *')];
                return {ran: window.__ran || 0, shown: getComputedStyle(document.getElementById('other')).display,
                        others: document.querySelectorAll('#other').length,
                        tags: [...new Set(all.map(e => (e.namespaceURI === 'http://www.w3.org/2000/svg' ? '' : 'html:') + e.localName))].sort().join(' '),
                        attrs: [...new Set(all.flatMap(e => [...e.attributes].map(a => a.name)))].sort().join(' '),
                        paths: document.querySelectorAll('.lr-svg svg > path').length}; }"""))
            pg.close()
        pg, ok = _panel(b, real)
        drawn = pg.evaluate("""() => { const p = [...document.querySelectorAll('.lr-svg svg path')];
            return {n: p.length, stroked: p.filter(x => /stroke/.test(x.getAttribute('style') || '') || x.getAttribute('fill')).length, box: document.querySelector('.lr-svg svg').getAttribute('viewBox')}; }""")
        pg.close()
        pg, none = _panel(b, real, files=False)          # a job made before the file was written: the caller shows its figure
        untouched = pg.evaluate("document.getElementById('box').innerHTML")
        b.close()
    for name, r in seen.items():
        assert r["ok"] and r["url"] == "http://panel.test/" and not r["ran"] and r["shown"] == "block" and r["others"] == 1, (name, r)
        assert set(r["tags"].split()) <= {"svg", "path", "rect", "text"} and r["paths"] == 1, (name, r)
        assert not set(r["attrs"].split()) - {"viewBox", "d", "style", "width", "height", "y"}, (name, r)
    assert seen["paint address"]["attrs"] == "d height style viewBox width"           # (the rect's url paint, id and class went; the path's style stays)
    # every path of the drawing is kept with its paint (bonds by their style, letters by their fill)
    assert drawn["n"] == real.count("<path") and drawn["stroked"] == drawn["n"] and drawn["box"] == "0 0 520 440", drawn
    assert none is False and untouched == ""


def test_a_drawings_style_keeps_paint_only():
    """A style of the drawing keeps its paint declarations and nothing else: image-set() with a quoted address fetched
    it without url() (a request to any host when the page opens a project's file), and position / size / z-index laid the
    drawing over the whole dashboard. RDKit's own styles stay as they are."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    svg = lambda body, attr="": f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"{attr}>{body}<path d="M 1,1 L 9,9" style="fill:none;fill-rule:evenodd;stroke:currentColor;stroke-width:2.0px;stroke-linecap:butt;stroke-linejoin:miter;stroke-miterlimit:10;stroke-opacity:1;"/></svg>'
    bad = {
        "image-set": svg("", """ style="background-image:image-set('http://panel.test/beacon1.png' 1x)\""""),
        "old image-set": svg("", """ style="background-image:-webkit-image-set('http://panel.test/beacon2.png' 1x)\""""),
        "shape": svg("""<rect width="5" height="5" style="fill:#FF0000;cursor:image-set('http://panel.test/beacon3.png' 1x), auto"/>"""),
        "paint attribute": svg("""<rect width="5" height="5" fill="image-set('http://panel.test/beacon4.png' 1x)"/>"""),
        "cover": svg('<text y="5">x</text>', ' style="position:fixed;left:0;top:0;width:100vw;height:100vh;z-index:99999;background:red;stroke:rgb(255, 0, 0)"'),
    }
    seen = {}
    with sync_playwright() as pw:
        b = _chromium(pw)
        for name, text in bad.items():
            pg, ok = _panel(b, text)
            pg.wait_for_function("() => document.querySelector('#lr3d')._lv && document.querySelector('#lr3d')._lv.frames() > 0")
            pg.wait_for_timeout(300)
            seen[name] = dict(ok=ok, **pg.evaluate("""() => { const s = document.querySelector('.lr-svg svg'), r = s.getBoundingClientRect(), top = document.elementFromPoint(5, 5);
                return {asked: performance.getEntriesByType('resource').map(e => e.name).filter(n => n.includes('beacon')), position: getComputedStyle(s).position,
                        width: r.width, top: top ? top.localName : '', style: s.getAttribute('style'),
                        rect: (document.querySelector('.lr-svg rect') || {getAttribute: () => null}).getAttribute('style'),
                        fill: (document.querySelector('.lr-svg rect') || {getAttribute: () => null}).getAttribute('fill'),
                        path: document.querySelector('.lr-svg path').getAttribute('style')}; }"""))
            pg.close()
        b.close()
    for name, r in seen.items():
        assert r["ok"] and r["asked"] == [] and r["position"] == "static" and r["width"] < 600 and r["top"] != "svg", (name, r)
        assert r["path"] == "fill:none;fill-rule:evenodd;stroke:currentColor;stroke-width:2.0px;stroke-linecap:butt;stroke-linejoin:miter;stroke-miterlimit:10;stroke-opacity:1", (name, r)
    assert seen["shape"]["rect"] == "fill:#FF0000" and seen["paint attribute"]["fill"] is None
    assert seen["cover"]["style"] == "stroke:rgb(255, 0, 0)" and seen["image-set"]["style"] is None


def test_aromatic_bonds_are_not_drawn_as_single_bonds():
    """conformers.json gives an aromatic bond the order 1.5 (ligandrestraints.ORDERS): the 3D view drew it as a single
    bond, so a benzene ring read as cyclohexane beside a 2D drawing with its double bonds. It has two strands, the
    second thin; single, double and triple bonds keep one, two and three."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import math
    ring = [dict(name=f"C{k}", el="C", xyz=[1.39 * math.cos(k * math.pi / 3), 1.39 * math.sin(k * math.pi / 3), 0]) for k in range(6)]
    count = """order => { const d = document.createElement('div'); d.style.cssText = 'position:relative;width:300px;height:300px'; document.body.append(d);
        const v = CelerisLigView.mount(d, {atoms: %s, bonds: [0, 1, 2, 3, 4, 5].map(k => [k, (k + 1) %% 6, order]), torsions: [], chiral: []});
        const n = d._lv.bondCount(); v.dispose(); d.remove(); return n; }""" % json.dumps(ring)
    with sync_playwright() as pw:
        b = _chromium(pw)
        pg, _ = _panel(b, "")
        n = {o: pg.evaluate(count, o) for o in (1, 1.5, 2, 3)}
        b.close()
    assert n == {1: 12, 1.5: 24, 2: 24, 3: 36}, n       # (each strand is two half cylinders in its atoms' colours)


def test_the_3d_view_gives_its_context_back_when_the_page_leaves():
    """Opening another job removes the panel from the page: its WebGL context is released then (a browser keeps only a
    few, and drops the oldest - which may be a view still shown)."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    with sync_playwright() as pw:
        b = _chromium(pw)
        pg, ok = _panel(b, "")
        pg.wait_for_function("() => document.querySelector('#lr3d')._lv && document.querySelector('#lr3d')._lv.frames() > 0")
        pg.evaluate("() => { window.__gl = document.querySelector('#lr3d canvas.lv-gl').getContext('webgl2'); return window.__gl.isContextLost(); }")
        live = pg.evaluate("!window.__gl.isContextLost()")
        pg.evaluate("document.getElementById('box').innerHTML = ''")       # (what showing another job does to the stage)
        try:
            pg.wait_for_function("() => window.__gl.isContextLost()", timeout=5000)
            released = True
        except Exception:                               # noqa: BLE001 - the assertion below says it
            released = False
        b.close()
    assert ok and live and released


def test_the_3d_view_draws_again_after_its_context_was_lost_and_restored():
    """A lost WebGL context (the browser takes the oldest when too many are open, a driver reset) that the browser gives
    back: the molecule is drawn again in the restored context (no listener: the view stayed blank until the compound was
    chosen again)."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    # (the canvas keeps no drawing buffer between frames: a frame drawn and read in one task)
    lit = """() => { const v = document.querySelector('#lr3d')._lv; if (v.redrawNow) v.redrawNow();
        const c = document.querySelector('#lr3d canvas.lv-gl'), g = c.getContext('webgl2'), px = new Uint8Array(c.width * c.height * 4);
        g.readPixels(0, 0, c.width, c.height, g.RGBA, g.UNSIGNED_BYTE, px); let n = 0; for (let i = 3; i < px.length; i += 4) if (px[i]) n++;
        return [n, g.getError()]; }"""
    with sync_playwright() as pw:
        b = _chromium(pw)
        pg, ok = _panel(b, "")
        pg.wait_for_function("() => document.querySelector('#lr3d')._lv && document.querySelector('#lr3d')._lv.frames() > 0")
        first = pg.evaluate(lit)
        before = pg.evaluate("() => document.querySelector('#lr3d')._lv.frames()")
        pg.evaluate("""() => { const g = document.querySelector('#lr3d canvas.lv-gl').getContext('webgl2');
            window.__x = g.getExtension('WEBGL_lose_context'); window.__x.loseContext(); }""")
        pg.wait_for_timeout(300)
        pg.evaluate("() => window.__x.restoreContext()")
        try:
            pg.wait_for_function("() => document.querySelector('#lr3d')._lv.frames() > %d" % before, timeout=5000)
            redrawn = True
        except Exception:                               # noqa: BLE001 - the assertion below says it
            redrawn = False
        after = pg.evaluate(lit)
        b.close()
    assert ok and first[0] > 50 and redrawn and after[0] > 0.9 * first[0] and after[1] == 0, (first, redrawn, after)

def _post(port, root, path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                               {"content-type": "application/json", "x-celeris-project": root})
    return json.load(urllib.request.urlopen(r, timeout=60))


def test_bare_smiles_job_and_its_3d_page(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import celeris as cel
    root = str(tmp_path / "prj")
    cel.open(root, create=True)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        made = _post(port, root, "/api/project/new", dict(type="LigandRestraints", settings=dict(compounds=IBU + "\nCCO"), label="ibu"))
        name = made["job"]
        deadline = time.time() + 240                    # (the job is a process of its own: polled, never slept for a fixed time)
        st = ""
        while time.time() < deadline:
            rows = json.load(urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/api/project/job?job={name}", headers={"x-celeris-project": root}), timeout=60))
            st = rows.get("status")
            if st in ("finished", "failed", "cancelled"):
                break
            time.sleep(1.0)
        assert st == "finished", rows.get("summary") or rows
        assert rows["summary"]["codes"] == ["LG1", "LG2"] and rows["summary"]["assigned_codes"] == {"LG1": 1, "LG2": 2}
        cif = [f for f in rows["files"] if f["path"].endswith("LG1.cif")]
        assert cif
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch(args=GL)
                pg = b.new_page(viewport={"width": 1500, "height": 950})
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{port}/project#{name[:3]}", wait_until="domcontentloaded")
                pg.wait_for_selector("#lr3d canvas.lv-gl", timeout=90000)
                pg.wait_for_function("() => document.querySelector('#lr3d')._lv && document.querySelector('#lr3d')._lv.frames() > 0", timeout=90000)
                box = lambda sel: pg.evaluate(f"(() => {{ const r = document.querySelector('{sel}').getBoundingClientRect(); return [r.width, r.height]; }})()")
                two, three = box("#lr2d"), box("#lr3d")
                tabs = pg.evaluate("[...document.querySelectorAll('.lr-sel button')].map(b => b.textContent)")
                n_h0 = pg.evaluate("document.querySelector('#lr3d')._lv.atomCount()")
                pg.click('#lr3d [data-lv="h"]')
                pg.wait_for_function(f"() => document.querySelector('#lr3d')._lv.atomCount() > {n_h0}", timeout=30000)
                n_h1 = pg.evaluate("document.querySelector('#lr3d')._lv.atomCount()")
                svg = pg.evaluate("!!document.querySelector('#lr2d svg')")
                shot = pg.locator("#lr3d").screenshot()
                from PIL import Image
                import io
                im = Image.open(io.BytesIO(shot)).convert("RGB")
                colours = len({im.getpixel((x, y)) for x in range(0, im.width, 3) for y in range(0, im.height, 3)})
                keep = os.environ.get("CELERIS_TEST_SHOTS")
                if keep:
                    os.makedirs(keep, exist_ok=True)
                    pg.locator(".lr-pair").screenshot(path=os.path.join(keep, "ligand_restraints_panel.png"))
                pg.click('.lr-sel button[data-i="1"]')
                pg.wait_for_function("() => document.querySelector('#lrnote').textContent.startsWith('LG2')", timeout=30000)
                n_lg2 = pg.evaluate("document.querySelector('#lr3d')._lv.atomCount()")
                # no WebGL2: the job's figure takes the panel's place
                pg2 = b.new_page(viewport={"width": 1500, "height": 950})
                pg2.on("pageerror", lambda e: errors.append("no WebGL2: " + str(e)))
                pg2.add_init_script(NO_WEBGL2)
                pg2.goto(f"http://127.0.0.1:{port}/project#{name[:3]}", wait_until="domcontentloaded")
                pg2.wait_for_selector(".numhero .nfig img, .numhero .nfig canvas, .numhero .nfig .js-plotly-plot", timeout=90000)
                fallback = pg2.evaluate("!document.querySelector('#lr3d')")
                other = pg2.evaluate("!!document.createElement('canvas').getContext('2d')")      # (only WebGL2 is taken away)
                b.close()
        except Exception as ex:                          # noqa: BLE001 - no browser installed
            if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
                pytest.skip("needs playwright's Chromium")
            raise
    finally:
        p.terminate()
        p.wait(timeout=30)
    assert tabs == ["LG1", "LG2"]
    assert abs(two[0] - three[0]) < 2 and abs(two[1] - three[1]) < 2 and three[0] > 300, (two, three)
    assert svg and n_h1 > n_h0 and n_lg2 == 3                    # ethanol: C, C, O
    assert colours > 40, colours                                  # drawn: shaded atoms, not a blank panel
    assert fallback and other
    assert not errors, errors
