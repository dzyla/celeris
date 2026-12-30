# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio command line's sentences (web/studiosentence.js, run with node): each sentence of a list from use
translates to the expected precise commands and those run through web/studiocmd.js (test_studiocmd's stand-in for
the page); ambiguous or unknown sentences are refused with what was understood; precise commands still run as they
are; the words that can come next inside a sentence; usage examples as sentences. The page is checked in a browser
(test_sentence_on_the_page)."""
import json
import os
import subprocess

import pytest

from test_studiocmd import CTX, NODE, WEB

# the path tracer on screen on SwiftShader (a software renderer traces exports only unless a page opts in: volume.js screenOff)
TRACE_ON_SCREEN = "window.celerisTraceSoftware = 'on';"

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

# the scene: two models (#2 with an alignment), a map (#3), one point light; the page's extra ctx functions recorded
EXTRA = """
const S = require(process.argv[3]), G = require(process.argv[4]);
const info = (o) => Object.assign({objects: [{type: 'model'}, {type: 'model', alignment: 'kin'}, {type: 'map'}],
  kinds: new Set(['protein', 'ligand', 'water', 'sugar', 'ion']), chains: ['A', 'B'], selection: true,
  lights: [{kind: 'point', intensity: 1}], key: 1, colour: n => ({lightblue: '#add8e6'})[n] || null}, o || {});
const lit = () => { const sp = scene(); sp.lights = [{kind: 'point', on: true, intensity: 1, color: '#ffffff', position: [0, 0, 10], target: [0, 0, 0]}]; return sp; };
function ctx2(sp, calls) {
  const c = ctxOf(sp, calls);
  c.selectOp = (op, a) => { calls.push(['selectOp', op, a]); return 'selection ' + op; };
  c.nameSelection = async (n, t) => 'selection ' + n; c.newLight = (kind) => ({kind, position: [0, 0, 10], target: [0, 0, 0], intensity: 1, on: true});
  c.colour = n => ({lightblue: '#add8e6'})[n] || null; c.orient = side => calls.push(['orient', side]); c.screenAxes = () => [[0, 0, -1], [0, 1, 0], [1, 0, 0]];
  c.pointOf = sel => { calls.push(['pointOf', sel]); return [1, 2, 3]; };
  return c;
}
"""


def node(body, data=None):
    src = CTX + EXTRA + f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
                        "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js"),
                        os.path.join(WEB, "studiosentence.js"), os.path.join(WEB, "studiosuggest.js")],
                       input=json.dumps(data or {}), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# sentences from use and more in their spirit -> the precise commands
OWNER = {
    "show chain A as cartoon": ["show /A cartoons"],
    "show the ligand as sticks": ["style ligand stick"],
    "hide waters": ["hide solvent"],
    "hide everything except chain A": ["hide ~/A"],
    "color chain B by hydrophobicity": ["color /B byhydrophobicity"],
    "colour residues 100 to 120 of chain A orange": ["color /A:100-120 orange"],
    "color everything by chain": ["color bychain"],
    "make chain A's surface 50% transparent": ["transparency /A 50"],
    "make the background white": ["set bgColor white"],
    "zoom to the ligand": ["view ligand"],
    "center on residue 161 of chain A": ["view /A:161"],
    "turn 90 degrees around y": ["turn y 90"],
    "label residues 396 to 405 of chain A": ["label /A:396-405"],
    "select residues within 5 Å of the ligand": ["select ligand", "select within 5"],
    "measure the distance from A:161 NZ to B:22 OD1": ["distance /A:161@NZ /B:22@OD1"],
    "show the surface of chain A": ["surface /A"],
    "use soft lighting": ["lighting soft"],
    "use soft key lighting": ["lighting key-light"],
    "use studio soft lighting": ["lighting studio-soft"],
    "turn shadows on": ["lighting shadows true"],
    "turn ray tracing on": ["raytrace on"],
    "save the image as figure.png at 3000 pixels": ["save figure.png width 3000"],
    "open 7A4M": ["open 7A4M"],
    # standard views and lights
    "view from the top": ["view top"],
    "look from the left": ["view left"],
    "turn upside down": ["turn z 180"],
    "move light 1 10 Å along x": ["light 1 move 10,0,0"],
    "move light 1 up 20 Å": ["light 1 move 0,20,0 screen true"],
    "move the key light to the left": ["lighting azimuth -60"],
    "point light 1 at the ligand": ["light 1 at ligand"],
    "make light 1 brighter": ["light 1 intensity 1.5"],
    "make light 1 dimmer": ["light 1 intensity 0.67"],
    "turn light 1 off": ["light 1 off"],
    # more in the same spirit
    "please show chain A as cartoon for me": ["show /A cartoons"],
    "Colour the background grey": ["set bgColor gray"],
    "color chain A red and chain B blue": ["color /A red", "color /B blue"],
    "show chain A and the ligand as sticks": ["style /A stick", "style ligand stick"],
    "show the ligand as sticks and chain A as cartoon": ["style ligand stick", "show /A cartoons"],
    "show only chain A": ["hide ~/A", "show /A cartoons"],
    "color #1/A:100-120 red": ["color #1/A:100-120 red"],
    "color lysine 161 of chain A yellow": ["color /A:161 yellow"],
    "color chain A light blue": ["color /A lightblue"],
    "select chain A and the ligand": ["select /A", "select add ligand"],
    "add chain B to the selection": ["select add /B"],
    "remove chain B from the selection": ["select subtract /B"],
    "clear the selection": ["select clear"],
    "delete the labels": ["label delete"],
    "label residue 161 of chain A \"active site\"": ['label /A:161 text "active site"'],
    "show the map at 3 sigma": ["volume #3 sdLevel 3"],
    "show the map as mesh": ["volume #3 style mesh"],
    "color the map by local resolution": ["volume #3 colorBy localres"],
    "make the map 50% transparent": ["transparency #3 50"],
    "use the okabe ito palette": ["palette okabe_ito"],
    "use an orthographic camera": ["camera ortho"],
    "show helices as tubes": ["cartoon style helix tube"],
    "save the scene as figure1": ["save figure1.json"],
    "save the scene as tube": ["save tube.json"],               # (a file's name, not a style)
    "save the image with a transparent background": ["save figure.png transparentBackground true"],
    "select residues with b-factor above 60": ["select bfactor > 60"],
    "show the ligand as sticks, then zoom to the ligand": ["style ligand stick", "view ligand"],
    "color the surface by electrostatics": ["coulombic"],
    "turn fog off": ["fog off"],
    "clip a 10 Å slab": ["clip slab thickness 10"],
    "open 7A4M and 1BRS": ["open 7A4M 1BRS"],
    "close model 2": ["close #2"],
    "hide the model": ["hide #1,2"],
    "rotate 45 degrees about the x axis": ["turn x 45"],
    "color everything except the ligand gray": ["color ~ligand gray"],
    # (reset the view; an atom of a residue of a chain; angles and dihedrals by studioannot.js measure)
    "reset the view": ["view"],
    "add glowing specks": ["graphics specks on glow 1"],          # (studio-specks)
    "turn specks off": ["graphics specks off"],
    "color chain B by rainbow": ["color /B rainbow"],              # (rainbow N -> C)
    "colour everything by N to C": ["color rainbow"],
    "measure the angle of A:10 CA, A:11 CA and A:12 CA": ["measure angle /A:10@CA /A:11@CA /A:12@CA"],
    "measure the dihedral of A:10 N, A:10 CA, A:10 C and A:11 N": ["measure dihedral /A:10@N /A:10@CA /A:10@C /A:11@N"],
}


def test_sentences_translate_and_run():
    got = node("""const out = [];
      for (const [s, want] of Object.entries(D.cases)) {
        const p = S.parse(s, info()), sp = lit(), calls = [];
        let run = null;
        if (p.commands) for (const c of p.commands) { try { await C.run(c, ctx2(sp, calls)); } catch (e) { run = c + ': ' + e.message; break; } }
        out.push([s, p.commands || p.error, run]);
      }
      return out;""", dict(cases=OWNER))
    bad = [(s, c, r) for s, c, r in got if c != OWNER[s] or r]
    assert not bad, bad


def test_effects_on_the_scene():
    """What the sentences that needed new precise forms do: ~ (everything but), a part by a scheme, a part's surface
    see-through, lights moved and aimed, the key light's place, standard views."""
    got = node("""const sp = lit(), calls = [], c = ctx2(sp, calls), I = info();
      for (const s of D.lines) await S.runLine(s, c, I, null);
      return {sp, calls};""", dict(lines=["hide everything except chain A", "color chain B by hydrophobicity",
                                         "make chain A's surface 50% transparent", "move light 1 10 Å along x",
                                         "move light 1 up 20 Å", "point light 1 at the ligand", "make light 1 brighter",
                                         "move the key light to the left", "view from the top", "turn light 1 off"]))
    sp, calls = got["sp"], got["calls"]
    assert {"select": "~A", "style": "hidden"} in sp["reps"]
    assert {"select": "B", "style": "keep", "color_by": "hydrophobicity"} in sp["reps"]
    assert {"select": "A", "style": "surface", "transparency": 0.5} in sp["reps"]
    L = sp["lights"][0]
    assert L["position"] == [10, 20, 10]          # (+10 along the scene's x, then 20 up the screen: its y here)
    assert L["target"] == [1, 2, 3] and ["pointOf", "ligands"] in calls
    assert L["intensity"] == 1.5 and L["on"] is False
    assert sp["graphics"]["azimuth"] == -60 and ["orient", "top"] in calls


def test_refusals_say_what_was_understood():
    got = node("""return D.lines.map(s => S.parse(s, info()));""", dict(lines=[
        "color chain A", "show the ligand as sticks and spheres", "frobnicate the ligand", "color chain A wobbly",
        "zoom in", "delete chain B", "look down the symmetry axis", "make light 4 brighter", "hide chain A except residues 5 to 9",
        "show the map as mesh and chain A as mesh", "zoom on", "save the image as figure.tif",
        "make the background white and chain A red"]))
    for g in got:
        assert "error" in g and "commands" not in g, g
    assert "which colour" in got[0]["error"] and got[0]["read"] == "color chain A"
    assert "of what" in got[1]["error"]
    assert "a sentence starts with what to do" in got[2]["error"] and got[2]["unknown"]
    assert "'wobbly' is not understood" in got[3]["error"]
    assert "scroll" in got[4]["error"] and "does not delete atoms" in got[5]["error"]
    assert "symmetry" in got[6]["error"] and "light 4" in got[7]["error"]
    assert "everything only" in got[8]["error"] and "mesh" in got[9]["error"] and "what?" in got[10]["error"]
    assert ".png" in got[11]["error"] and "one at a time" in got[12]["error"]


def test_delete_and_atom_labels_are_refused_not_reread():
    """'delete sel' deletes atoms in the command language: refused (before, it was read as clearing the selection);
    'label atom NZ of ...' translates to label /A:161@NZ, which the label command refuses (labels are per residue -
    before, the atom was dropped and the residue labelled)."""
    got = node("""const sp = lit(), calls = [], c = ctx2(sp, calls), I = info(), out = [];
      for (const s of D.lines) { try { out.push(['ok', (await S.runLine(s, c, I, null)).commands]); } catch (e) { out.push(['err', e.message]); } }
      return {out, label: S.parse('label atom NZ of residue 161 of chain A', I).commands};""",
               dict(lines=["delete sel", "delete the selection", "clear the selection", "delete the labels", "label atom NZ of residue 161 of chain A"]))
    out = got["out"]
    assert out[0][0] == out[1][0] == "err" and all("does not delete atoms" in o[1] for o in out[:2]), out
    assert out[2] == ["ok", ["select clear"]] and out[3] == ["ok", ["label delete"]]
    assert got["label"] == ["label /A:161@NZ"] and out[4][0] == "err" and "names atoms" in out[4][1]


def test_precise_commands_stay_and_fall_back():
    """A precise command runs as it is (not translated); a line starting with a command's name that the command refuses
    runs as a sentence when it reads as one ("turn shadows on"); the log is told the translation."""
    got = node("""const sp = lit(), calls = [], said = [], c = ctx2(sp, calls), I = info(), out = [];
      for (const s of D.lines) { try { const r = await S.runLine(s, c, I, t => said.push(t)); out.push(['ok', r.commands]); } catch (e) { out.push(['err', e.message]); } }
      return {out, said, sentence: D.lines.map(s => S.isSentence(s))};""",
               dict(lines=["hide waters", "turn y 45", "show /A:30-40 atoms", "turn shadows on", "color chain A by", "view top",
                           "light 1 intensity 2", "light 1 move 0,0,5 screen true"]))
    out = got["out"]
    assert out[0] == ["ok", ["hide waters"]] and out[1] == ["ok", ["turn y 45"]] and out[2] == ["ok", ["show /A:30-40 atoms"]]
    assert out[3] == ["ok", ["lighting shadows true"]] and got["said"] == ["→ lighting shadows true"]
    assert out[4][0] == "err" and "understood" in out[4][1]
    assert out[5] == ["ok", ["view top"]] and out[6] == ["ok", ["light 1 intensity 2"]] and out[7][0] == "ok"
    assert got["sentence"][:4] == [False, False, False, False] and got["sentence"][4]


def test_next_words_inside_sentences():
    got = node("""const I = info(), nx = q => S.next(q, I, 8).map(s => s.line);
      return {col: nx('color chain A '), as: nx('show the ligand as '), sti: nx('show the ligand as s'), turn: nx('turn '),
        mk: nx('make the background '), mv: nx('move light 1 '), done: nx('show the ligand as sticks'), open: nx('open '),
        precise: nx('surface #1/A probeRadius 8 '), why: S.next('show the ligand as ', I, 3)[0].why,
        sug: G.suggest('color chain A ', G.empty(), Object.assign(I, {commands: C.COMMANDS}), 5).map(s => s.line)};""")
    assert "color chain A red" in got["col"] and any("by hydrophobicity" in x for x in got["col"])
    assert {"show the ligand as sticks", "show the ligand as spheres", "show the ligand as surface", "show the ligand as balls"} \
        & set(got["as"]) and not any(" as as " in x for x in got["as"])
    assert got["sti"][:2] == ["show the ligand as sticks", "show the ligand as spheres"]
    assert "turn 90 degrees around y" in got["turn"] and "turn shadows on" in got["turn"]
    assert got["mk"][0] == "make the background red" and all(x.startswith("make the background ") for x in got["mk"])
    assert "move light 1 up 20 Å" in got["mv"]
    assert got["done"] == [] and got["open"] == [] and got["precise"] == []
    assert got["why"].startswith("→ ")
    assert got["sug"][0] == "color chain A red"


def test_usage_leads_with_sentences_and_every_example_runs():
    got = node("""const I = info(), out = [];
      for (const [cmd, list] of Object.entries(S.EXAMPLES)) for (const s of list) {
        const p = S.parse(s, I);
        if (!p.commands) { out.push([cmd, s, 'ERR ' + p.error]); continue; }
        const first = p.commands[0].split(' ')[0], sp = lit(), calls = [];
        let err = null;
        if (!p.commands[0].startsWith('open')) for (const c of p.commands) { try { await C.run(c, ctx2(sp, calls)); } catch (e) { err = c + ': ' + e.message; break; } }
        out.push([cmd, s, first, err]);
      }
      const u = q => G.usage(q, C.COMMANDS, I);
      return {out, missing: Object.keys(C.COMMANDS).filter(k => !S.EXAMPLES[k] && !S.NO_SENTENCE.includes(k)), color: u('color '), make: u('make the background white'),
        bad: u('color chain A'), prec: u('surface #1 ')};""")
    bad = [x for x in got["out"] if x[2].startswith("ERR") or x[3]]        # (each translates and its commands run)
    assert not bad, bad
    assert not got["missing"], got["missing"]
    assert got["color"]["sentences"][0] == ["color chain B by hydrophobicity", "color /B byhydrophobicity"]
    assert got["make"]["sentence"] and got["make"]["short"] == "set bgColor white" and got["make"]["what"]
    assert got["bad"]["error"] and got["bad"]["read"] == "color chain A"
    assert got["prec"]["syntax"].startswith("surface [spec]") and got["prec"]["sentences"]


def test_sentence_on_the_page(tmp_path):
    """The Studio page: a sentence typed in the command line runs with Enter, the log shows it and its translation, the
    scene changes; a sentence that does not read is refused with what was understood; the usage box shows the
    translation while typing; view top orients the camera from the top."""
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
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root, view_only=True)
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
    log = "() => [...document.querySelectorAll('#cmdlog > div')].map(e => [e.className, e.textContent])"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            pg.add_init_script(TRACE_ON_SCREEN)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            pg.wait_for_function(idle, timeout=120000)
            pg.click("#cmd")
            pg.keyboard.type("make the background white")
            pg.wait_for_function("() => document.querySelector('#cmdsug .ugt')")
            assert "set bgColor white" in pg.evaluate("() => document.querySelector('#cmdsug .ugt').textContent")
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => document.querySelector('#cmdlog .tr')")
            L = pg.evaluate(log)
            assert ["in", "› make the background white"] in L and ["tr", "→ set bgColor white"] in L, L
            assert pg.evaluate("() => window.celerisStudio.spec().colors.bg") == "#ffffff"
            pg.fill("#cmd", "")
            pg.keyboard.type("hide everything except chain A")
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .tr')].some(e => e.textContent === '→ hide ~/A')")
            reps = pg.evaluate("() => window.celerisStudio.spec().reps")
            assert {"select": "~A", "style": "hidden"} in reps
            shown = pg.evaluate("() => { const S = window.celerisStudio.scene, s = S.select('~A'), R = S.trace.residues;"
                                " return [s.length, [...s].filter(x => x).length, R.chain0.filter(c => c !== 'A').length]; }")
            assert shown[1] == shown[2] > 0
            pg.fill("#cmd", "")
            pg.keyboard.type("color chain A wobbly")
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .bad')].some(e => e.textContent.includes('wobbly'))")
            assert "understood: color chain A" in pg.evaluate("() => [...document.querySelectorAll('#cmdlog .bad')].pop().textContent")
            pg.fill("#cmd", "")
            pg.keyboard.type("view from the top")
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .tr')].some(e => e.textContent === '→ view top')")
            rot = pg.evaluate("() => window.celerisStudio.scene.viewer.camera().rot")
            assert abs(rot[7] - 1) < 1e-6 and abs(rot[6]) < 1e-6 and abs(rot[8]) < 1e-6, rot     # (the viewer on the +y side)
            pg.fill("#cmd", "")
            pg.keyboard.type("view right")
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => [...document.querySelectorAll('#cmdlog .ok')].some(e => e.textContent === 'view from the right')")
            rot = pg.evaluate("() => window.celerisStudio.scene.viewer.camera().rot")
            assert abs(rot[6] - 1) < 1e-6, rot
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(10)
        app.state.stop_loops(5.0)
        if app.state.stop_loops in webapp._running:
            webapp._running.remove(app.state.stop_loops)


def test_scene_keeps_the_new_layers():
    """A saved scene keeps what the sentences make (viewspec): a ~ selection, a part's colour scheme, a surface layer's
    transparency; a scheme a part cannot take is refused."""
    from celeris import viewspec
    reps = [{"select": "~A", "style": "hidden"}, {"select": "B", "style": "keep", "color_by": "hydrophobicity"},
            {"select": "A", "style": "surface", "transparency": 0.5}]
    sp = viewspec.normalize({"objects": [{"model": {"pdb": "7a4m"}}], "reps": reps})
    assert sp["reps"] == reps
    with pytest.raises(ValueError):
        viewspec.normalize({"objects": [{"model": {"pdb": "7a4m"}}], "reps": [{"select": "B", "style": "keep", "color_by": "conservation"}]})
