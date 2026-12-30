# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's interface labels and view commands (web/studioiflabels.js, run with node; the page in a browser):
the label forms, which residues are labelled, placement without overlaps, the `interface ...` commands through
studiocmd.js on a stand-in for the page, viewspec's interface.labels / context / side_colors round trip, and on a
real page (SwiftShader) a two-chain model's interface labelled, one label edited and moved (spec updated, export
includes it), the slab and the fog changing the picture."""
import base64
import io
import json
import os
import subprocess

import numpy as np
import pytest

from celeris import studio, viewspec
from test_studiocmd import CTX, NODE, WEB

needs_node = pytest.mark.skipif(NODE is None, reason="needs node")


def node(body, data=None):
    src = CTX + "const F = require(process.argv[3]);\n" \
        f"const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n(async () => {{ const out = await (async () => {{ {body} }})(); " \
        "process.stdout.write(JSON.stringify(out)); })();"
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "studiocmd.js"), os.path.join(WEB, "lightpad.js"),
                        os.path.join(WEB, "studioiflabels.js")], input=json.dumps(data or {}), capture_output=True,
                       text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_label_forms_and_items():
    got = node("""
      const forms = Object.keys(F.FORMATS).map(k => [k, F.text('B:256:ARG', k), F.text('A:401:NAG', k)]);
      const alias = ['Arg256', 'R256', 'B 256 ARG', 'Arg256 (B)', 'B:R256', 'res1', 'chain-res1'].map(F.formatOf);
      let bad = ''; try { F.formatOf('Arginine-256'); } catch (e) { bad = e.message; }
      const keys = o => F.items(IFACE, o).map(x => x.key);
      return {forms, alias, bad, bonded: keys({}), all: keys({which: 'all'}), bsa: keys({which: 'bsa', min_bsa: 50}),
        side2: keys({which: 'all', sides: '2'}), atoms: keys({atoms: true}), off: keys({on: false}),
        edited: F.items(IFACE, {edits: {'A:12:LYS': {text: 'K12*', dx: 10, dy: -5}, 'B:22:ASP': {hidden: true}}}).map(x => [x.key, x.text, x.hidden])};""")
    assert got["forms"] == [["res3", "Arg256", "NAG401"], ["res1", "R256", "NAG401"], ["chain-num-res", "B 256 ARG", "A 401 NAG"],
                            ["res3-chain", "Arg256 (B)", "NAG401 (A)"], ["chain-res1", "B:R256", "A:NAG401"]]
    assert got["alias"] == ["res3", "res1", "chain-num-res", "res3-chain", "chain-res1", "res1", "chain-res1"]
    assert "Arg256, R256" in got["bad"]
    assert got["bonded"] == ["A:12:LYS", "B:22:ASP"]                       # (bonded first, by buried area)
    assert got["all"] == ["A:12:LYS", "B:22:ASP", "A:13:GLY"] and got["bsa"] == ["A:12:LYS", "B:22:ASP"]
    assert got["side2"] == ["B:22:ASP"] and got["off"] == []
    assert got["atoms"] == ["A:12:LYS", "A:12:LYS@NZ", "B:22:ASP", "B:22:ASP@OD1"]
    assert got["edited"] == [["A:12:LYS", "K12*", False], ["B:22:ASP", "Asp22", True]]


@needs_node
def test_layout_keeps_labels_apart():
    """40 labels on 40 anchors crowded in a 120 px square: no two boxes overlap, every box stays in the picture, a fixed
    offset is kept exactly, and a label moved off its ring is marked (its leader line)."""
    got = node("""
      const L = [];
      for (let k = 0; k < 40; k++) L.push({ax: 300 + 120 * ((k * 0.618) % 1), ay: 200 + 120 * ((k * 0.381) % 1), w: 48, h: 16});
      L[5].dx = 80; L[5].dy = -60;
      const B = F.layout(L, {W: 800, H: 600, gap: 5});
      let over = 0; for (let i = 0; i < B.length; i++) for (let j = i + 1; j < B.length; j++) {
        const a = B[i], b = B[j]; if (!(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y)) over++; }
      const inside = B.every(b => b.x >= 0 && b.y >= 0 && b.x + b.w <= 800 && b.y + b.h <= 600);
      // no leader (anchor -> its box's nearest point) runs through another label (sampled every 0.5 px, 1 px inside):
      // 12 labels in a 140 px square (an interface's bonded residues; 40 in 120 px is past what a leader can get out of)
      let crossed = 0;
      const L2 = []; for (let k = 0; k < 12; k++) L2.push({ax: 300 + 140 * ((k * 0.618) % 1), ay: 200 + 140 * ((k * 0.381) % 1), w: 48, h: 16});
      const B2 = F.layout(L2, {W: 800, H: 600, gap: 5});
      // the export's print size (labels ~20 px in a 1600 px picture: 6.5 pt at 7 in) on the same site drawn at that scale
      const L3 = L2.map(x => ({ax: 2 * x.ax + 100, ay: 2 * x.ay, w: 96, h: 28})), B3 = F.layout(L3, {W: 1600, H: 1100, gap: 8});
      ((B, L) => B.forEach((b, i) => { const px = Math.max(b.x, Math.min(b.x + b.w, L[i].ax)), py = Math.max(b.y, Math.min(b.y + b.h, L[i].ay));
        const n = Math.ceil(Math.hypot(px - L[i].ax, py - L[i].ay) * 2);
        B.forEach((c, j) => { if (j === i || n < 6) return;
          for (let k = 0; k <= n; k++) { const x = L[i].ax + (px - L[i].ax) * k / n, y = L[i].ay + (py - L[i].ay) * k / n;
            if (x > c.x + 1 && x < c.x + c.w - 1 && y > c.y + 1 && y < c.y + c.h - 1) { crossed++; break; } } }); }))(B2, L2);
      const over3 = B3.filter((a, i) => B3.some((b, j) => j !== i && !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y))).length;
      return {over, inside, crossed, over3, fixed: [B[5].x + B[5].w / 2 - L[5].ax, B[5].y + B[5].h / 2 - L[5].ay], moved: B.filter(b => b.moved).length,
        near: Math.hypot(Math.max(B[0].x, Math.min(B[0].x + B[0].w, L[0].ax)) - L[0].ax, Math.max(B[0].y, Math.min(B[0].y + B[0].h, L[0].ay)) - L[0].ay) < 12,
        // (outward: the label of an anchor at the cluster's edge sits on the far side of it from the cluster's centre)
        cx: L.reduce((t, x) => t + x.ax, 0) / L.length, cy: L.reduce((t, x) => t + x.ay, 0) / L.length};""")
    assert got["over"] == 0 and got["inside"] and got["crossed"] == 0 and got["over3"] == 0, got
    assert [round(v, 6) for v in got["fixed"]] == [80, -60]
    assert got["moved"] >= 2 and got["near"]                              # (the first label sits by its atom)


@needs_node
def test_interface_commands():
    got = node("""
      const sp = scene(), calls = [], c = ctxOf(sp, calls), out = [];
      for (const l of D.lines) { try { out.push(['ok', await C.run(l, c)]); } catch (e) { out.push(['err', e.message]); } }
      return {out, f: sp.interface, clip: sp.clip, fog: sp.focus_fog, depth: sp.depth_fog, coloring: sp.coloring, calls};""", dict(lines=[
        "interface label style R256 sides 2 atoms true size 15 bold false box true",
        "interface label /A:12 text \"K12 (heavy)\" offset 30,-20 color red",
        "interface label /B:22@OD1 hide",
        "interface label /B:22 size 18",
        "interface label /A:12 text \"\"",
        "interface label /C:5 text x",
        "interface label style Arginine", "interface label /A:12-20 hide",
        "interface context grey", "interface colors #4d8ff0 orange",
        "interface view face", "interface focus", "interface clip 14", "interface fog 0.6 fade desaturate",
        "interface fog depth density 0.5", "interface residues false", "interface wobble",
        "help interface"]))
    o, f = got["out"], got["f"]
    assert [x[0] for x in o] == ["ok"] * 5 + ["err", "err", "err"] + ["ok"] * 8 + ["err", "ok"], o
    assert "not a residue of the interface" in o[5][1] and "Arg256, R256" in o[6][1] and "not understood" in o[16][1]
    assert "is not one residue" in o[7][1]                     # (a range: refused - it saved an edit 'null')
    L = f["labels"]
    assert (L["format"], L["sides"], L["atoms"], L["size"], L["bold"], L["box"], L["on"]) == ("res1", "2", True, 15, False, True, True)
    assert L["edits"] == {"A:12:LYS": {"dx": 30, "dy": -20, "color": "#ff0000"}, "B:22:ASP@OD1": {"hidden": True}, "B:22:ASP": {"size": 18}}
    # (the greyed rest: the colour fade of all but the interface, not a key of the interface's)
    assert "context" not in f and got["coloring"]["fade"] == {"select": "interface", "amount": 1, "to": "desaturate"}
    assert f["side_colors"] == ["#4d8ff0", "#ffa500"] and f["residues"] is False
    assert got["clip"] == {"mode": "planes", "front_a": -7, "back_a": 7}       # (the interface's slab: front and back planes)
    assert got["fog"] == {"center": [10, 20, 30], "radius": 16, "softness": 10.8, "strength": 0.6, "fade": "desaturate"}
    assert got["depth"]["unit"] == "a" and got["depth"]["density"] == 0.5 and got["depth"]["start"] < 0 < got["depth"]["end"]
    said = [c[1] for c in got["calls"] if c[0] == "say"]
    cam = "view camera rotation 0,0,0,1 center 10,20,30 shift 0,0 distance 100"
    # each recipe: the Graphics settings' own commands, in order (view, focus, clip, fog, fog depth)
    assert said == ["fade interface amount 1 to desaturate",
                    cam, "export fit false",
                    cam, "clip front -16 back 16", "fog focus center 10,20,30 radius 16 softness 10.8 strength 0.8 fade background", "export fit false",
                    "view center 10,20,30", "clip front -7 back 7",
                    "fog focus center 10,20,30 radius 16 softness 10.8 strength 0.6 fade desaturate",
                    "view center 10,20,30", "fog depth unit A start -3 end 37 density 0.5 falloff smooth"], said
    assert ["ifaceCamera", "face"] in got["calls"] and ["ifaceCamera", "edge"] in got["calls"] and ["centre", [10, 20, 30]] in got["calls"]
    assert o[-1][1].startswith("interface show [#N] <a> <b>")


@needs_node
def test_interface_show_and_off():
    got = node("""
      const sp = scene(), c = ctxOf(sp, []), out = [];
      sp.interface.labels = {on: true, format: 'res1', edits: {'A:12:LYS': {text: 'x'}}};
      out.push(await C.run('interface show #1 A+B C', c)); const a = JSON.parse(JSON.stringify(sp.interface));
      out.push(await C.run('interface show H+L "[NAG]A:401" groups "H+L, A+B"', c)); const b = JSON.parse(JSON.stringify(sp.interface));
      let e = ''; try { await C.run('interface show #3 A B', c); } catch (er) { e = er.message; }
      out.push(await C.run('interface off', c));
      return {out, a, b, e, f: sp.interface};""")
    assert got["a"]["a"] == "A+B" and got["a"]["b"] == "C" and got["a"]["groups"] == [["A", "B"]]
    assert got["a"]["labels"]["format"] == "res1" and got["a"]["labels"]["edits"] == {}       # (another interface: its own edits)
    assert got["b"]["b"] == "[NAG]A:401" and got["b"]["groups"] == [["H", "L"], ["A", "B"]]
    assert "not a model" in got["e"] and got["f"] is None


# a stand-in for the named views of studiomovie.js (view name N / view delete N / view N): the scene's views, a view
# gone back to recorded
NAMED = """
globalThis.CelerisStudioMovie = {};
const named = (sp, calls) => C.extend('view named', {of: 'view', hidden: true,
  claims: a => ['name', 'delete'].includes(String(a[0])) || Object.hasOwn(sp.views || {}, a[0]),
  run: async (a, cx) => {
    if (a[0] === 'name') return cx.change(s => { s.views = Object.assign({}, s.views, {[a[1]]: {distance: 1}}); return 'view saved'; });
    if (a[0] === 'delete') return cx.change(s => { const v = Object.assign({}, s.views); delete v[a[1]]; s.views = v; return 'view deleted'; });
    calls.push(['back', a[0]]); return 'view ' + a[0]; }});
"""


@needs_node
def test_interface_off_puts_the_view_back():
    """With the named views (studiomovie.js on the page): interface view keeps the view before it ('.fit': the export
    framed the scene); interface focus after it adds what it changes (no clip planes, no focus fog before it) to the
    view kept - back to it a moment, kept again under the new name -; interface off goes back: clip off, fog off focus,
    the view, export fit true, then off. An interface off with no view kept moves nothing."""
    got = node(NAMED + """
      const sp = scene(), calls = [], c = ctxOf(sp, calls);
      named(sp, calls);
      const said = () => { const s = calls.filter(x => x[0] === 'say').map(x => x[1]); const b = calls.filter(x => x[0] === 'back').map(x => x[1]); calls.length = 0; return [s, b]; };
      await C.run('interface view face', c); const a = said(), v1 = Object.keys(sp.views);
      await C.run('interface focus', c); const b = said(), v2 = Object.keys(sp.views);
      await C.run('interface off', c); const d = said();
      const after = {views: sp.views, clip: sp.clip || null, fog: sp.focus_fog || null, f: sp.interface};
      sp.interface = {object: 0, a: 'A', b: 'B'};
      await C.run('interface off', c); const e = said();
      return {a, b, d, e, v1, v2, after, f2: sp.interface};""")
    cam = "view camera rotation 0,0,0,1 center 10,20,30 shift 0,0 distance 100"
    assert got["a"][0] == ["view name before-interface.fit", cam, "export fit false"] and got["v1"] == ["before-interface.fit"]
    assert got["b"][0][:4] == ["view before-interface.fit", "view name before-interface.fit.clip.fog", "view delete before-interface.fit", cam], got["b"]
    assert got["b"][0][-1] == "export fit false" and got["b"][1] == ["before-interface.fit"] and got["v2"] == ["before-interface.fit.clip.fog"]
    assert got["d"][0] == ["clip off", "fog off focus", "view before-interface.fit.clip.fog", "view delete before-interface.fit.clip.fog",
                           "export fit true", "interface off"], got["d"]
    assert got["d"][1] == ["before-interface.fit.clip.fog"]
    assert got["after"] == {"views": {}, "clip": None, "fog": None, "f": None}
    assert got["e"] == [[], []] and got["f2"] is None


@needs_node
def test_labels_of_atoms_outside_the_picture_left_out():
    """A label whose atom is outside the picture is not drawn (before, the layout pushed it inside: the labels of a site
    seen up close piled up along the picture's edge); one inside is laid out as before."""
    got = node("""
      const g = {save() {}, restore() {}, measureText: t => ({width: 6 * t.length}), fillText() {}, strokeText() {}, beginPath() {}, moveTo() {},
        lineTo() {}, stroke() {}, fill() {}, arc() {}, setLineDash() {}, arcTo() {}, closePath() {}};
      const lab = (key, ax, ay) => ({key, text: key, ax, ay});
      const boxes = F.paint(g, {labels: [lab('in', 200, 150), lab('left', -40, 150), lab('below', 200, 420), lab('edge', 399, 1)]}, {W: 400, H: 300});
      return boxes.map(b => [b.key, b.x >= 0 && b.y >= 0 && b.x + b.w <= 400 && b.y + b.h <= 300]);""")
    assert got == [["in", True], ["edge", True]], got


def test_viewspec_interface_labels_round_trip():
    src = {"objects": [{"model": "models/pair.pdb"}],
           "interface": {"object": 0, "a": "A", "b": "B", "context": "hide", "side_colors": ["#4D8FF0", "#f2b33d"],
                         "labels": {"format": "chain-res1", "which": "bsa", "min_bsa": 35, "atoms": True, "color": "side",
                                    "edits": {"A:10:LYS": {"text": "K10", "dx": 12, "dy": -30, "bold": False},
                                              "B:20:ASP@OD1": {"hidden": True}}}}}
    sp = viewspec.normalize(src)
    f = sp["interface"]
    assert f["context"] == "hide" and f["side_colors"] == ["#4d8ff0", "#f2b33d"]
    assert f["labels"]["format"] == "chain-res1" and f["labels"]["min_bsa"] == 35 and f["labels"]["size"] == 11
    assert f["labels"]["edits"] == {"A:10:LYS": {"text": "K10", "dx": 12, "dy": -30, "bold": False}, "B:20:ASP@OD1": {"hidden": True}}
    assert viewspec.normalize(sp) == sp
    assert viewspec.normalize(json.loads(json.dumps(studio.compact(sp)))) == sp
    # an interface without labels stays as it was (no new keys: older scenes unchanged)
    assert viewspec.normalize({"objects": [{"model": "m.pdb"}], "interface": {"a": "A", "b": "B"}, "version": viewspec.SPEC_VERSION})["interface"] == \
        {"object": 0, "a": "A", "b": "B", "residues": True, "bonds": True, "lengths": True}      # (a scene of now: studio-display's
    # migration gives an older one full_residues)
    for bad, msg in ((dict(labels={"format": "long"}), "interface.labels.format"),
                     (dict(labels={"edits": {"A10": {}}}), "not a label key"),
                     (dict(labels={"edits": {"A:10:LYS": {"dx": 3}}}), "dx and dy go together"),
                     (dict(context="blur"), "interface.context"), (dict(side_colors=["#fff"]), "side_colors")):
        with pytest.raises(ValueError, match=msg):
            viewspec.normalize({"objects": [{"model": "m.pdb"}], "interface": dict({"a": "A", "b": "B"}, **bad)})


# ---------------------------------------------------------------------------------------------- the page
def _chromium():
    from test_studio import _chromium as ok
    return ok()


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_interface_labels_in_a_browser(tmp_path):
    import socket
    import threading
    import time
    import uvicorn
    from PIL import Image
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

    def img(url):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"), float)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1200, "height": 760})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}&load=models/pair.pdb")
            idle = "() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy && window.celerisStudio.scene.model"
            pg.wait_for_function(idle, timeout=120000)
            # find the interfaces and choose the one (the table's click runs its command)
            pg.click('[data-t="ifc"]')
            pg.click("#iffind")
            pg.wait_for_selector('#iflist tr[data-k="0"]', timeout=120000)
            pg.click('#iflist tr[data-k="0"]')
            pg.wait_for_function("() => !window.celerisStudio.busy && window.celerisStudio.scene.resolved.interface", timeout=60000)
            st = "window.celerisStudio"
            pg.evaluate(f"async () => {{ await {st}.command('interface label style \"B 256 ARG\" which all'); await {st}.command('interface view edge'); }}")
            pg.wait_for_function(f"() => !{st}.busy && {st}.scene.ifLabelBoxes.length >= 2", timeout=60000)
            time.sleep(0.5)
            boxes = pg.evaluate(f"() => {st}.scene.ifLabelBoxes")
            keys = sorted(x["key"] for x in boxes)
            assert "A:10:LYS" in keys and "B:20:ASP" in keys, keys
            log = pg.inner_text("#cmdlog")
            assert "interface show #1 A B" in log and 'interface label style "B 256 ARG" which all' in log   # (the panel's commands shown)
            texts = pg.evaluate(f"() => {st}.scene.ifLabels.items.map(x => x.text)")
            assert "A 10 LYS" in texts and "B 20 ASP" in texts
            # the interface's residues in sticks over the cartoon (studio-display's layered model): their side chains drawn
            caps = pg.evaluate("""() => { const m = window.celerisStudio.scene.model, T = m.trace, R = T.residues, d = m.displayState, got = {};
              for (let j = 0; j < d.caps.n; j++) for (const a of [d.caps.a0[j], d.caps.a1[j]]) { const k = R.key[T.res[a]]; (got[k] = got[k] || []).push(T.name[a]); }
              return got; }""")
            assert "NZ" in caps.get("A:10:LYS", []) and "OD1" in caps.get("B:20:ASP", []), sorted(caps)[:8]
            # no two labels overlap
            for i, x in enumerate(boxes):
                for y in boxes[i + 1:]:
                    assert x["x"] + x["w"] <= y["x"] or y["x"] + y["w"] <= x["x"] or x["y"] + x["h"] <= y["y"] or y["y"] + y["h"] <= x["y"]
            # a click on a label edits its text in place; Enter keeps it (through the command line)
            bx = next(x for x in boxes if x["key"] == "A:10:LYS")
            cv = pg.evaluate("() => { const r = window.celerisStudio.scene.viewer.gl.canvas.getBoundingClientRect(); return [r.left, r.top]; }")
            cx, cy = cv[0] + bx["x"] + bx["w"] / 2, cv[1] + bx["y"] + bx["h"] / 2
            pg.mouse.click(cx, cy)
            pg.wait_for_selector("input.iflabedit", timeout=5000)
            pg.fill("input.iflabedit", "K10 (heavy)")
            pg.keyboard.press("Enter")
            pg.wait_for_function(f"() => !{st}.busy && (({st}.spec().interface.labels.edits || {{}})['A:10:LYS'] || {{}}).text === 'K10 (heavy)'", timeout=30000)
            # a drag moves it: its offset from the atom kept in the scene
            time.sleep(0.4)
            bx = next(x for x in pg.evaluate(f"() => {st}.scene.ifLabelBoxes") if x["key"] == "A:10:LYS")
            cx, cy = cv[0] + bx["x"] + bx["w"] / 2, cv[1] + bx["y"] + bx["h"] / 2
            pg.mouse.move(cx, cy)
            pg.mouse.down()
            for k in range(1, 9):
                pg.mouse.move(cx + 8 * k, cy - 5 * k)
            pg.mouse.up()
            pg.wait_for_function(f"() => !{st}.busy && 'dx' in ({st}.spec().interface.labels.edits['A:10:LYS'] || {{}})", timeout=30000)
            e = pg.evaluate(f"() => {st}.spec().interface.labels.edits['A:10:LYS']")
            want = (bx["x"] + bx["w"] / 2 + 64 - bx["ax"], bx["y"] + bx["h"] / 2 - 40 - bx["ay"])
            assert e["text"] == "K10 (heavy)" and abs(e["dx"] - want[0]) <= 2 and abs(e["dy"] - want[1]) <= 2, (e, want)
            time.sleep(0.4)
            bx2 = next(x for x in pg.evaluate(f"() => {st}.scene.ifLabelBoxes") if x["key"] == "A:10:LYS")
            assert abs(bx2["x"] - (bx["x"] + 64)) <= 2.5 and abs(bx2["y"] - (bx["y"] - 40)) <= 2.5
            # the export draws the labels (at the picture's resolution): with them vs without them
            pg.evaluate(f"async () => {st}.command('interface fog off')")
            ex = "async () => await window.celerisStudio.exportPng({width: 600, height: 400, download: false, fit: false, background: 'white'})"
            with_lab = img(pg.evaluate(ex))
            pg.evaluate(f"async () => {st}.command('interface label off')")
            pg.wait_for_function(f"() => !{st}.busy && !{st}.scene.ifLabels", timeout=30000)
            without = img(pg.evaluate(ex))
            diff = np.abs(with_lab - without).max(-1) > 60
            assert with_lab.shape == (400, 600, 3) and diff.mean() > 0.002, diff.mean()
            pg.evaluate(f"async () => {st}.command('interface label on')")
            # the slab and the fog change the picture
            base = img(pg.evaluate(ex))
            pg.evaluate(f"async () => {st}.command('interface clip 3 depth 9')")      # (a slab in front of the atoms: all cut)
            pg.wait_for_function(f"() => !{st}.busy && {st}.scene.model.state.clip === 'planes'", timeout=30000)
            clipped = img(pg.evaluate(ex))
            pg.evaluate(f"async () => {{ await {st}.command('interface clip off'); await {st}.command('interface fog 1 radius 0 softness 1'); }}")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            fogged = img(pg.evaluate(ex))
            assert (np.abs(clipped - base).max(-1) > 40).mean() > 0.003
            assert (np.abs(fogged - base).max(-1) > 40).mean() > 0.003
            # one implementation per concept: interface focus runs the Graphics settings' commands - logged
            # under it, one undo step, the Graphics panel showing what they set, typed again they give the same scene
            pg.evaluate(f"async () => {{ await {st}.command('interface fog off'); await {st}.command('clip off'); }}")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            pg.evaluate("() => { document.getElementById('cmdlog').innerHTML = ''; }")
            sp0 = pg.evaluate(f"() => {st}.spec()")
            pg.evaluate(f"async () => {st}.command('interface focus')")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            lines = pg.evaluate("() => [...document.querySelectorAll('#cmdlog .tr')].map(e => e.textContent.replace(/^→ /, ''))")
            # (the view before interface view kept, now with the clip and the fog focus adds: interface off goes back to it)
            assert lines[:3] == ["view before-interface.fit", "view name before-interface.fit.clip.fog", "view delete before-interface.fit"], lines
            assert [x.split(" ")[0] + " " + x.split(" ")[1] for x in lines[3:]] == ["view camera", "clip front", "fog focus", "export fit"], lines
            sp1 = pg.evaluate(f"() => {st}.spec()")
            assert sp1["clip"]["mode"] == "planes" and sp1["focus_fog"]["center"] and sp1["export"]["fit"] is False
            pg.click('[data-t="gfx"]')
            assert pg.input_value("#clm") == "planes" and float(pg.input_value("#clt")) == sp1["clip"]["back_a"] - sp1["clip"]["front_a"]
            assert float(pg.input_value("#clfn")) == sp1["clip"]["front_a"] and float(pg.input_value("#clbn")) == sp1["clip"]["back_a"]
            pg.click('[data-t="ifc"]')
            pg.evaluate(f"async () => {st}.command('undo')")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            sp2 = pg.evaluate(f"() => {st}.spec()")
            assert not sp2.get("clip") and not sp2.get("focus_fog"), (sp2.get("clip"), sp2.get("focus_fog"))
            for x in lines:
                pg.evaluate(f"async () => {st}.command({json.dumps(x)})")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            sp3 = pg.evaluate(f"() => {st}.spec()")
            assert (sp3["clip"], sp3["focus_fog"], sp3["export"]["fit"]) == (sp1["clip"], sp1["focus_fog"], False)
            # the faded rest: the colour fade of all but the interface (fade interface); hidden: the fade gone again
            far = pg.evaluate(f"() => {{ const S = {st}.scene, R = S.trace.residues, f = S.resolved.interface, inIf = new Set(f.residues.map(x => S.residueIndex(f.object, x.key)));"
                              " for (const b of f.bonds) for (const t of [b.t1, b.t2]) inIf.add(S.trace.res[t]); for (let r = 0; r < R.key.length; r++) if (!inIf.has(r)) return r; return -1; }")
            # (the pair model: every residue at the interface - its colours kept; a residue away from it, where there is one, faded)
            c0 = pg.evaluate(f"() => {st}.scene.residueColour({max(far, 0)})")
            pg.evaluate(f"async () => {st}.command('interface context fade')")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            fd = pg.evaluate(f"() => {st}.spec().coloring.fade")
            assert fd == {"select": "interface", "amount": 0.62, "to": "background"}, fd
            assert pg.input_value("#ifv-ctx") == "fade"
            assert (pg.evaluate(f"() => {st}.scene.residueColour({max(far, 0)})") != c0) == (far >= 0)
            # (an older scene's interface context grey opens as that fade, greyed)
            old = dict(pg.evaluate(f"() => {st}.spec()"), coloring=None)
            old["interface"] = dict(old["interface"], context="grey")
            n0 = viewspec.normalize(old)
            assert n0["coloring"]["fade"] == {"select": "interface", "amount": 1.0, "to": "desaturate"} and "context" not in n0["interface"]
            # the rest of the model hidden: the interface residues stay; the context and side colours in the spec
            pg.evaluate(f"async () => {{ await {st}.command('interface fog off'); await {st}.command('interface context hide'); await {st}.command('interface colors #ff0000 #0000ff'); }}")
            pg.wait_for_function(f"() => !{st}.busy", timeout=30000)
            f = pg.evaluate(f"() => {st}.spec().interface")
            assert f["context"] == "hide" and f["side_colors"] == ["#ff0000", "#0000ff"]
            assert not (pg.evaluate(f"() => {st}.spec().coloring") or {}).get("fade")        # (hidden: the fade of the rest left)
            assert pg.evaluate(f"() => {st}.scene.residueColour(0)") in ("#ff0000", "#0000ff")
            # the scene round trip: the page's spec normalises to itself
            sp = pg.evaluate(f"() => {st}.spec()")
            n = viewspec.normalize(sp)
            assert viewspec.normalize(n) == n and n["interface"]["labels"]["edits"]["A:10:LYS"]["text"] == "K10 (heavy)"
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)


@needs_node
def test_one_fade_draws_the_old_context():
    """The colour fade (studiocolour fadeColour) draws an older scene's interface context as it was drawn: fade = 62 %
    toward the background, grey = greyed and lightened (0.55 x luminance + 0.45 x 190), pixel for pixel on 4096
    colours."""
    src = f"""const SC = require({json.dumps(os.path.join(WEB, 'studiocolour.js'))});
      const out = []; let bad = 0;
      for (let k = 0; k < 4096; k++) {{ const c = [(k * 37) % 256, (k * 101) % 256, (k * 13) % 256], bg = [250, 247, 240];
        const oldF = bg.map((b, i) => Math.round(c[i] + (b - c[i]) * 0.62)), l = 0.55 * (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) + 0.45 * 190;
        const oldG = [l, l, l].map(Math.round);
        if (JSON.stringify(SC.fadeColour(c, bg, 0.62)) !== JSON.stringify(oldF) || JSON.stringify(SC.fadeColour(c, 'desaturate', 1)) !== JSON.stringify(oldG)) bad++; }}
      process.stdout.write(JSON.stringify({{bad, to: SC.FADE_TO}}));"""
    r = subprocess.run([NODE, "-e", src], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["bad"] == 0 and "desaturate" in got["to"], got
