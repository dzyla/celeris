# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's working state kept safe (docs/studio.md "The working scene"), in a browser with SwiftShader: the working
scene this browser keeps of a project opened again after a reload (objects, colours, camera, selection) with Start
empty; a scene opened by the page's address keeps the one before apart; the last model closed takes its analyses,
labels, layers and atom annotations with it (the next model opened shows none); ligand site off and interface off put
the view back as it was; a label of an atom outside the view is not drawn at the view's edge; closing the scene while
a movie is rendered is refused (and while one plays, the playing stops) instead of failing inside the movie."""
import os
import shutil
import socket
import threading
import time

import pytest

DATA = os.path.join(os.path.dirname(__file__), "data")
ST = "window.celerisStudio"
IDLE = f"() => {ST} && {ST}.drawn > 0 && !{ST}.busy"


def _chromium():
    from test_studio import _chromium as ok
    return ok()


pytestmark = pytest.mark.skipif(shutil.which("node") is None or not _chromium(), reason="needs node, playwright and its Chromium")


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """(new page(), the Studio's address, project root) on a server of a project with a two-chain model, its map and a
    kinase fragment with ATP; every page its own browser context (its own storage)."""
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    tmp = tmp_path_factory.mktemp("state")
    prj = _project(tmp)
    shutil.copy(os.path.join(DATA, "frag_atp_site.pdb"), os.path.join(prj.root, "models", "site.pdb"))
    app = webapp.create(str(tmp / "web"), project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    th = threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    errs = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])

        def page():
            pg = b.new_page(viewport={"width": 1280, "height": 800})
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.set_default_timeout(180000)
            return pg
        yield page, f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}", prj.root
        b.close()
    srv.should_exit = True
    th.join(timeout=10)
    assert not errs, errs


def settle(pg):
    pg.wait_for_timeout(200)
    pg.wait_for_function(IDLE, timeout=180000)


def run(pg, line):
    return pg.evaluate(f"l => {ST}.command(l).then(m => String(m), e => 'ERR ' + e.message)", line)


def log(pg):
    return pg.evaluate("() => [...document.querySelectorAll('#cmdlog div')].map(e => e.textContent)")


def near(a, b, tol=1e-3):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(near(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(near(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a))
    return a == b


def test_reload_opens_the_working_scene_again(studio):
    """A scene made (a model, a colour, a turn, a selection) comes back after a reload of the page without an address:
    the same objects, layers, camera and selection, said in the log and a chip; Start empty closes everything (one
    undo step) and a reload after it opens an empty page."""
    page, url, _ = studio
    pg = page()
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    for line in ("color /A red", "turn y 40", "select /B:20-22"):
        assert not run(pg, line).startswith("ERR"), line
    settle(pg)
    before = pg.evaluate(f"() => ({{spec: {ST}.spec(), cam: {ST}.scene.camera(), sel: {ST}.selection}})")
    pg.goto(url)                                     # (the page left: written at once)
    settle(pg)
    after = pg.evaluate(f"() => ({{spec: {ST}.spec(), cam: {ST}.scene.camera(), sel: {ST}.selection}})")
    assert [o["source"] for o in after["spec"]["objects"]] == [o["source"] for o in before["spec"]["objects"]]
    assert after["spec"]["reps"] == before["spec"]["reps"] and any(e.get("color") == "#ff0000" for e in after["spec"]["reps"])
    assert near(after["cam"], before["cam"]), (after["cam"], before["cam"])
    assert after["sel"] == before["sel"] and after["sel"], after["sel"]
    assert any("working scene of this project opened again" in x for x in log(pg))
    assert pg.is_visible("#workingchip") and "opened again" in pg.inner_text("#workingchip")
    pg.click("#workingact")                          # Start empty: close (logged, undoable)
    pg.wait_for_function(f"() => !{ST}.busy && {ST}.spec().objects.length === 0")
    assert "› close" in log(pg)
    pg.wait_for_function("() => !Object.keys(localStorage).some(k => k.startsWith('celeris-studio-working:') && !k.endsWith(':previous'))", timeout=10000)
    pg.goto(url)
    pg.wait_for_function(f"() => {ST} && !{ST}.busy")
    pg.wait_for_timeout(1500)
    assert pg.evaluate(f"() => {ST}.spec().objects.length") == 0
    assert not pg.is_visible("#workingchip")
    pg.close()


def test_scene_opened_by_the_address_keeps_the_one_before(studio):
    """With a working scene kept, a page whose address opens another model (the dashboard's Open in Studio) shows that
    model, and its chip opens the scene from before again (an undo step back)."""
    page, url, _ = studio
    pg = page()
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    assert not run(pg, "color /B orange").startswith("ERR")
    settle(pg)
    pg.goto(url + "&load=models/site.pdb")
    settle(pg)
    assert [o["source"]["path"] for o in pg.evaluate(f"() => {ST}.spec().objects")] == ["models/site.pdb"]
    # (the chip is drawn after the load, by restoreWorking in studio.js's finally, and hides itself after 30 s: waited for)
    pg.wait_for_function("() => { const c = document.querySelector('#workingchip');"
                         " return !!c && c.offsetParent !== null && c.innerText.includes('from before'); }", timeout=20000)
    pg.click("#workingact")
    pg.wait_for_function(f"() => !{ST}.busy && {ST}.spec().objects.length === 1 && {ST}.spec().objects[0].source.path === 'models/pair.pdb'")
    assert any(e.get("color") == "#ffa500" for e in pg.evaluate(f"() => {ST}.spec().reps"))
    pg.close()


def test_last_model_closed_takes_its_analyses(studio):
    """hbonds, a label, a layer and markers on atoms of a model: closing it leaves none of them (a marker at a point
    stays); the model opened next shows no analysis (before, the closed model's H-bonds were computed on it)."""
    page, url, _ = studio
    pg = page()
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    for line in ("hbonds", "label /A:10", "marker /A:10", "marker 1,2,3 name pt", "color /A:10-12 red"):
        assert not run(pg, line).startswith("ERR"), line
    settle(pg)
    sp = pg.evaluate(f"() => {ST}.spec()")
    assert sp["analysis"] and sp["labels"] and len(sp["annotations"]) == 2 and sp["reps"]
    assert run(pg, "close #1") == "closed #1"
    pg.wait_for_function(f"() => !{ST}.busy")
    sp = pg.evaluate(f"() => {ST}.spec()")
    assert not sp.get("analysis") and not sp.get("labels") and not sp.get("reps")
    assert [a["id"] for a in sp["annotations"]] == ["pt"]
    assert not run(pg, "open models/site.pdb").startswith("ERR")
    settle(pg)
    pg.wait_for_timeout(1500)
    assert pg.evaluate(f"() => {ST}.spec().analysis || []") == []
    assert pg.evaluate(f"() => {ST}.scene.analysis.all().length") == 0
    assert run(pg, "analysis list").startswith("no analyses")
    pg.close()


def test_site_and_interface_off_put_the_view_back(studio):
    """ligand site turns, centres and clips the view; ligand site off puts the camera back as it was and the export
    framing too. interface view edge turns the view; interface off puts it back."""
    page, url, _ = studio
    pg = page()
    pg.goto(url + "&load=models/site.pdb")
    settle(pg)
    pg.wait_for_timeout(600)
    cam0 = pg.evaluate(f"() => {ST}.scene.camera()")
    assert run(pg, "ligand site").startswith("ligand site of ATP")
    settle(pg)
    assert not near(pg.evaluate(f"() => {ST}.scene.camera()"), cam0)
    assert pg.evaluate(f"() => {ST}.spec().export.fit") is False
    pg.wait_for_timeout(800)                         # (view sel's flight to the site over)
    assert not run(pg, "ligand site off").startswith("ERR")
    settle(pg)
    assert near(pg.evaluate(f"() => {ST}.scene.camera()"), cam0), (pg.evaluate(f"() => {ST}.scene.camera()"), cam0)
    sp = pg.evaluate(f"() => {ST}.spec()")
    assert sp["export"]["fit"] is True and not sp.get("views") and not sp.get("clip")
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    assert not run(pg, "interface show A B").startswith("ERR")
    settle(pg)
    pg.wait_for_timeout(600)
    cam1 = pg.evaluate(f"() => {ST}.scene.camera()")
    assert not run(pg, "interface view edge").startswith("ERR")
    settle(pg)
    assert not near(pg.evaluate(f"() => {ST}.scene.camera()"), cam1)
    assert not run(pg, "interface off").startswith("ERR")
    settle(pg)
    assert near(pg.evaluate(f"() => {ST}.scene.camera()"), cam1)
    sp = pg.evaluate(f"() => {ST}.spec()")
    assert sp["interface"] is None and not sp.get("views") and sp["export"]["fit"] is True
    pg.close()


def test_label_outside_the_view_is_not_drawn_at_its_edge(studio):
    """A residue's label is drawn while its residue is in the view; with the view centred far from it, the label is
    left out (before, it was pinned to the view's edge)."""
    page, url, _ = studio
    pg = page()
    pg.add_init_script("""(() => { window._ft = []; const f = CanvasRenderingContext2D.prototype.fillText;
      CanvasRenderingContext2D.prototype.fillText = function (t, ...a) { if (String(t).includes('ZZQ')) window._ft.push(String(t)); return f.call(this, t, ...a); }; })();""")
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    assert not run(pg, 'label /A:10 text "ZZQ here"').startswith("ERR")
    settle(pg)
    shown = "() => { window._ft = []; " + ST + ".scene.viewer.redraw(); return new Promise(r => setTimeout(() => r(window._ft.length), 600)); }"
    assert pg.evaluate(shown) > 0
    assert not run(pg, "view center 600,600,0").startswith("ERR")
    settle(pg)
    assert pg.evaluate(shown) == 0
    pg.close()


def test_close_while_a_movie_renders_or_plays(studio):
    """close while a movie is being rendered: refused with what to do (movie stop), the movie goes on; stopped, the
    close runs. close while one plays (started from the Movie panel): the playing stops and the scene closes. No page error either
    way."""
    page, url, _ = studio
    pg = page()
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    for line in ("movie record", "turn y 2 90", "movie stop"):
        assert not run(pg, line).startswith("ERR"), line
    pg.evaluate(f"() => {{ window._enc = {ST}.command('movie encode safety.mp4 width 96 height 64').then(m => String(m), e => 'ERR ' + e.message); }}")
    pg.wait_for_function(f"() => {ST}.movie.mode === 'render'")
    r = run(pg, "close #1")
    assert r.startswith("ERR") and "movie stop" in r, r
    assert pg.evaluate(f"() => {ST}.spec().objects.length") == 1
    run(pg, "movie stop")
    pg.wait_for_function(f"() => {ST}.movie.mode === 'idle'")
    assert pg.evaluate("() => window._enc") == "movie rendering stopped"
    assert run(pg, "close").startswith("closed")
    pg.wait_for_function(f"() => !{ST}.busy && {ST}.spec().objects.length === 0")
    pg.goto(url + "&load=models/pair.pdb")
    settle(pg)
    for line in ("movie record", "turn y 2 150", "movie stop"):
        assert not run(pg, line).startswith("ERR"), line
    pg.click('.tabs button[data-t="mov"]')            # (played from the Movie panel: its own line, not the movie's)
    pg.click("#mvplay")
    pg.wait_for_function(f"() => {ST}.movie.mode === 'play'")
    assert run(pg, "close").startswith("closed")
    pg.wait_for_function(f"() => {ST}.movie.mode === 'idle' && !{ST}.busy")
    assert pg.evaluate(f"() => {ST}.spec().objects.length") == 0
    assert not [x for x in log(pg) if "Cannot read" in x], log(pg)
    pg.close()
