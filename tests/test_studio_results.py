# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every Studio command ends done, warning or refused, and the command log says which (web/stpcommand.js
commandResult, web/studiocmd.js result; docs/studio.md "The command line"). In a browser with SwiftShader, on a project
with a two-chain model and a map: lines that the log used to answer as done while nothing was drawn - a molecular
surface while a map is shown, colour by a local-resolution map that is not there, transparency on a cartoon, a surface
style asked of a map drawn as a mesh, no such interface, no such atom, @atom where a command acts on whole residues
(ss, label), a part or an atom that matches nothing, a zone of an empty selection, plain words and command names the Studio does not have, delete sel -
each now prints a refusal or a warning with the reason, and the header mirrors it."""
import shutil
import socket
import threading
import time

import pytest

IDLE = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
# the log's lines since the last input line: [class, text]
TAIL = """() => { const L = [...document.querySelectorAll('#cmdlog > div')]; let k = L.length - 1;
  while (k >= 0 && !L[k].classList.contains('in')) k--; return L.slice(k).map(d => [d.className, d.textContent]); }"""


def _chromium():
    from test_studio import _chromium as ok
    return ok()


pytestmark = pytest.mark.skipif(shutil.which("node") is None or not _chromium(), reason="needs node, playwright and its Chromium")


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import webapp
    from test_studio import _project
    tmp = tmp_path_factory.mktemp("results")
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
        pg.set_default_timeout(120000)
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
        settle(pg)
        yield pg
        assert not errs, errs
        b.close()
    srv.should_exit = True
    th.join(timeout=10)


def settle(pg):
    pg.wait_for_timeout(150)
    pg.wait_for_function(IDLE, timeout=180000)


def run(pg, line):
    """The line through the page's command(): its result, the log's lines for it, the header."""
    res = pg.evaluate("(l) => window.celerisStudio.result(l)", line)
    settle(pg)
    return res, pg.evaluate(TAIL), pg.evaluate("() => [document.getElementById('status').className, document.getElementById('status').textContent]")


def typed(pg, line):
    """The line typed into the command line and Enter pressed."""
    pg.fill("#cmd", "")
    pg.click("#cmd")
    pg.keyboard.type(line)
    pg.keyboard.press("Enter")
    pg.wait_for_function("(l) => { const r = window.celerisStudio.lastResult; return r && r.line === l; }", arg=line)
    settle(pg)
    return pg.evaluate("() => window.celerisStudio.lastResult"), pg.evaluate(TAIL)


def test_failing_lines_print_refusals_and_warnings(studio):
    pg = studio
    # a cartoon first: transparency on it draws nothing see-through; style cartoon after trace is the cartoon again
    res, tail, _ = run(pg, "transparency #1 50")
    assert res["status"] == "warning" and "no molecular surface" in res["warnings"][0], res
    run(pg, "transparency #1 0")
    run(pg, "style #1 trace")
    res, _, _ = run(pg, "style #1 cartoon")
    c = pg.evaluate("() => window.celerisStudio.spec().objects[0].cartoon || {}")
    assert res["status"] == "done" and c.get("style") is None and c.get("radius") is None, (res, c)
    # a map by its path: named by its file (before, its name in the scene was empty)
    res, _, _ = run(pg, "open uploads/pair_map.mrc")
    assert res["status"] == "done" and pg.evaluate("() => window.celerisStudio.spec().objects[1].name") == "pair_map.mrc"
    refused = ["ss /A:10@NZ helix", "distance /A:11@NZ /B:20@OD1", "volume #2 zone sel radius 4"]
    warned = ["color /A:11@NZ red", "color /Q red", "surface #1", "volume #2 colorBy localres", "interface show #1 /A /Q"]
    out = {}
    for line in refused + warned:
        out[line] = run(pg, line)
    # a second map: drawn as a mesh over the first; style solid asked of it is said
    run(pg, "open uploads/pair_map.mrc")
    out["volume #3 style solid"] = run(pg, "volume #3 style solid")
    warned.append("volume #3 style solid")
    for line in refused:
        res, tail, head = out[line]
        assert res["status"] == "refused", (line, res)
        assert tail[-1][0] == "bad" and tail[-1][1] == res["message"] and not any(c == "ok" for c, _ in tail), (line, tail)
        assert "err" in head[0] and head[1] == res["message"], (line, head)
    for line in warned:
        res, tail, head = out[line]
        assert res["status"] in ("warning", "refused") and (res["warnings"] or res["status"] == "refused"), (line, res)
        assert not any(c == "ok" for c, _ in tail), (line, tail)            # (no plain 'done' line)
        assert any(c in ("warn", "bad") for c, _ in tail), (line, tail)
    assert "no atom A:11:NZ" in out["distance /A:11@NZ /B:20@OD1"][0]["message"]
    assert "names atoms" in out["ss /A:10@NZ helix"][0]["message"]
    assert any("matches no atom" in w for w in out["color /A:11@NZ red"][0]["warnings"]), out["color /A:11@NZ red"]
    assert "nothing is selected" in out["volume #2 zone sel radius 4"][0]["message"]
    assert any("molecular surface" in w for w in out["surface #1"][0]["warnings"]), out["surface #1"]
    assert any("local-resolution" in w for w in out["volume #2 colorBy localres"][0]["warnings"])
    assert any("mesh over #2" in w for w in out["volume #3 style solid"][0]["warnings"])
    assert "warn" in out["color /Q red"][2][0]                                # (the header: the warning's colour)
    # the zone of the selection as it is now (before, the word sel was kept and matched nothing)
    run(pg, "select /A")
    sel = pg.evaluate("() => window.celerisStudio.selection")
    res, _, _ = run(pg, "volume #2 zone sel radius 4")
    assert sel and res["status"] == "done" and pg.evaluate("() => window.celerisStudio.spec().objects[1].zone.select") == sel, (res, sel)
    # the same unsatisfied request asked again is warned again (the molecular surface still waits for the map)
    res, _, _ = run(pg, "surface #1")
    assert res["status"] == "warning" and any("molecular surface" in w for w in res["warnings"]), res


def test_typed_lines_that_are_no_command_are_refused(studio):
    """Enter runs the line typed: plain words and command names the Studio does not have are refused (before, Enter
    staged a suggestion and a second Enter ran it); delete sel is refused, not read as clearing the selection."""
    pg = studio
    for line in ["what is the resolution", "sculpt #1 barnase", "alias x color red", "rmsd #1 to #2", "delete sel"]:
        res, tail = typed(pg, line)
        assert res["status"] == "refused", (line, res)
        assert tail[-1][0] == "bad" and not any(c == "ok" for c, _ in tail), (line, tail)
        assert pg.input_value("#cmd") == "", line                              # (no suggestion staged in the line)
    assert "does not delete atoms" in pg.evaluate("() => window.celerisStudio.lastResult.message")
