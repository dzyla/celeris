# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's selections in a browser with SwiftShader (web/studiosel.js through the page; docs/studio.md
"Selections as text"): one atom coloured alone, the selection as a set of atoms kept in the scene and undone without
drawing the scene again, the level keys, a saved scene's selection restored, and the older selection texts of a scene
selecting what they did. The two-chain model of tests/test_studio.py: A:10 LYS (9 atoms, NZ among them), A:11 LEU,
B:20 ASP (OD1 2.9 A from A:10 NZ), B:21 LEU."""
import os
import shutil
import socket
import threading
import time

import pytest

IDLE = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"


def _chromium():
    from test_studio import _chromium as ok
    return ok()


pytestmark = pytest.mark.skipif(shutil.which("node") is None or not _chromium(), reason="needs node, playwright and its Chromium")


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """(page, open(model path)) on a view-only server of a project with a two-chain model and a map."""
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    tmp = tmp_path_factory.mktemp("sel")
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
        pg = b.new_page(viewport={"width": 1280, "height": 800})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))

        def open_(path):
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load={path}")
            settle(pg)
        open_("models/pair.pdb")
        yield pg, open_
        assert not errs, errs
        b.close()
    srv.should_exit = True
    th.join(timeout=10)


def settle(pg):
    pg.wait_for_timeout(150)
    pg.wait_for_function(IDLE, timeout=180000)


def run(pg, line):
    pg.evaluate("(l) => window.celerisStudio.command(l)", line)
    settle(pg)


def test_one_atom_coloured_alone(studio):
    """color /A:10@NZ red: the lysine's NZ red, its other eight atoms and its residue colour (the cartoon's) as they
    were; the layer keeps the atom's text."""
    pg, open_ = studio
    open_("models/pair.pdb")
    run(pg, "style /A:10 stick")
    before = pg.evaluate("() => window.celerisStudio.scene.residueColour(0)")
    run(pg, "color /A:10@NZ red")
    got = pg.evaluate("""() => { const S = window.celerisStudio.scene, T = S.trace, A = S.atomColours, out = [];
      for (let i = 0; i < T.n_atoms; i++) if (T.res[i] === 0) out.push([T.name[i], A ? Array.from(A.slice(4 * i, 4 * i + 4)) : null]);
      return {atoms: out, res: S.residueColour(0), reps: window.celerisStudio.spec().reps}; }""")
    red = [n for n, c in got["atoms"] if c and c == [255, 0, 0, 255]]
    assert red == ["NZ"], got["atoms"]
    assert len(got["atoms"]) == 9
    assert got["res"] == before and got["res"] != "#ff0000"
    assert {"select": "/A:10@NZ", "style": "keep", "color": "#ff0000"} in got["reps"]


def test_selection_is_atoms_kept_in_the_scene_and_undone(studio):
    """select /A:10@NZ selects one atom (its residue is the one residue tools take); each selection is an undo step that
    restores the selection without drawing the scene again; the scene's spec holds it."""
    pg, open_ = studio
    open_("models/pair.pdb")
    run(pg, "select /A:10")
    assert pg.evaluate("() => window.celerisStudio.selected") == [0]
    assert pg.evaluate("() => window.celerisStudio.spec().selection") == "/A:10"
    run(pg, "select /B:20")
    assert pg.evaluate("() => window.celerisStudio.selected") == [2]
    drawn = pg.evaluate("() => window.celerisStudio.drawn")
    run(pg, "undo")
    assert pg.evaluate("() => window.celerisStudio.selected") == [0]
    assert pg.evaluate("() => window.celerisStudio.spec().selection") == "/A:10"
    assert pg.evaluate("() => window.celerisStudio.drawn") == drawn          # (no new draw for a selection's step)
    run(pg, "redo")
    assert pg.evaluate("() => window.celerisStudio.selected") == [2]
    run(pg, "select /A:10@NZ")
    sel = pg.evaluate("""() => { const p = window.celerisStudio; return {res: p.selected, spec: p.spec().selection,
      text: document.querySelector('#seltext').textContent}; }""")
    assert sel["res"] == [0] and sel["spec"] == "/A:10@NZ" and "1 atom" in sel["text"], sel
    # a text that does not read is refused with its reason, the selection kept
    pg.evaluate("() => window.celerisStudio.command('select /A and').catch(() => {})")
    settle(pg)
    assert pg.evaluate("() => window.celerisStudio.spec().selection") == "/A:10@NZ"


def test_level_keys_widen_and_narrow(studio):
    """With the pointer over the view: Up widens the selection one level (an atom -> its residue -> chain A -> the
    model, here every atom), Down goes back step by step."""
    pg, open_ = studio
    open_("models/pair.pdb")
    run(pg, "select /A:10@NZ")
    pg.evaluate("() => document.activeElement && document.activeElement.blur()")
    seen = []
    for _ in range(3):
        pg.keyboard.press("ArrowUp")
        settle(pg)
        seen.append(pg.evaluate("() => [window.celerisStudio.selected, window.celerisStudio.spec().selection]"))
    assert seen[0][0] == [0] and seen[0][1] == "A:10"
    assert seen[1][0] == [0, 1] and seen[1][1] == "A:10-11"
    assert seen[2][0] == [0, 1, 2, 3] and seen[2][1] == "all"
    pg.keyboard.press("ArrowDown")
    settle(pg)
    assert pg.evaluate("() => window.celerisStudio.spec().selection") == "A:10-11"
    pg.keyboard.press("ArrowDown")
    pg.keyboard.press("ArrowDown")
    settle(pg)
    assert pg.evaluate("() => window.celerisStudio.spec().selection") == "/A:10@NZ"


def test_saved_scene_restores_its_selection(studio):
    """A scene saved with a selection opens with it selected again."""
    pg, open_ = studio
    open_("models/pair.pdb")
    run(pg, "select /B:20,21 and backbone")
    sp = pg.evaluate("() => window.celerisStudio.spec()")
    assert sp["selection"] == "/B:20,21 and backbone"
    run(pg, "select clear")
    assert pg.evaluate("() => window.celerisStudio.selected") == []
    pg.evaluate("(s) => window.celerisStudio.apply(s)", sp)
    settle(pg)
    assert pg.evaluate("() => window.celerisStudio.selected") == [2, 3]
    assert pg.evaluate("() => window.celerisStudio.spec().selection") == "/B:20,21 and backbone"


def test_older_selection_texts_select_what_they_did(studio):
    """The scene's earlier selection forms, as layers, zones and saved selections hold them, select the same residues;
    the new forms read in the same places."""
    pg, open_ = studio
    open_("models/pair.pdb")
    texts = {"A": [0, 1], "A:10": [0], "~A": [2, 3], "within 3.5 of A:10": [0, 2], "#1/protein": [0, 1, 2, 3],
             "B:20, A": [0, 1, 2], "*:LEU": [1, 3], "~A, B": [], "#1/A:10-11": [0, 1], "near 3.5 A:10": [0, 2],
             "/A and not :LEU": [0], "atoms within 3 of #1/A:10@NZ": [0, 2], "protein and not (/A or :LEU)": [2]}
    got = pg.evaluate("""(T) => { const S = window.celerisStudio.scene, out = {};
      for (const t of T) { const m = S.select(t), l = []; for (let r = 0; r < m.length; r++) if (m[r]) l.push(r); out[t] = l; }
      return out; }""", list(texts))
    assert got == texts
